import os
import sys
import argparse
from contextlib import ExitStack
from cli_utils import help_requested

if sys.platform.startswith("win"):
    # ==== BEGIN fcntl stub for Windows ====
    try:
        import fcntl
    except ImportError:
        # create a fake module so later `import fcntl` works without error
        class _FcntlStub:
            LOCK_EX = None
            LOCK_SH = None
            LOCK_UN = None

            def lockf(self, *args, **kwargs):
                pass

            def ioctl(self, *args, **kwargs):
                pass

        sys.modules["fcntl"] = _FcntlStub()
        fcntl = sys.modules["fcntl"]
    # ==== END fcntl stub for Windows ====

# Rust extension check before importing compiled module
from rust_utils import check_and_maybe_compile, verify_loaded_runtime_extension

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
sys.argv = [sys.argv[0]] + _rust_remaining

import passivbot_rust as pbr

verify_loaded_runtime_extension()
from backtest import (
    prepare_hlcvs_mss,
    build_backtest_payload,
    execute_backtest,
    get_backtest_execution_settings,
)
from passivbot_exceptions import SimulationConfigError
import asyncio
import multiprocessing
import random
import time
from collections import Counter, defaultdict
from cli_utils import (
    add_help_all_argument,
    build_command_parser,
    expand_help_all_argv,
    get_cli_prog,
    help_all_requested,
)
from config import (
    compile_runtime_config,
    load_input_config,
    load_prepared_config,
    prepare_config,
)
from config.overrides import parse_overrides
from config.access import get_optional_config_value, require_config_value
from config.gpu import GPU_TUNING_DEFAULT, resolve_gpu_search_cohort_size, resolve_gpu_tuning_mode
from config.universe import require_side_universe_sources, set_side_universe_sources
from config.limits import normalize_limit_entries, parse_limit_cli_entries, parse_limit_cli_payload
from config.param_paths import resolve_bound_selectors, require_existing_config_path
from config.shared_bot import (
    flatten_shared_bot_side,
    get_bot_group,
    get_grouped_bot_value,
)
from config.optimize_bounds import flatten_optimize_bounds, set_flat_optimize_bound
from config.metrics import resolve_metric_value, metric_base_name, metric_stat_key, CORE_METRIC_DEFINITION_VERSION, validate_core_metric_requests
from config.scoring import (
    ObjectiveSpec,
    default_scoring_weights,
    extract_objective_specs,
    objective_index_map,
    objective_metric_names,
    resolve_objective_basis,
    to_engine_value,
)
from config.reducers import REDUCER_ALIASES, canonicalize_reducer_mapping
from config.parse import load_raw_config as load_hjson_config
from config.result_records import (
    RESULT_VERSION_KEY, extract_result_config, result_config_view, result_provenance_view,
)
from config.schema import get_template_config
from warmup_utils import compute_backtest_warmup_minutes
from config_utils import (
    format_bot_config,
    add_config_arguments,
    project_template_config_for_cli,
    update_config_with_args,
    effective_config_payload,
    recursive_config_update,
    merge_negative_cli_values,
)
from pure_funcs import (
    denumpyize,
    sort_dict_keys,
    calc_hash,
    str2bool,
)
from utils import (
    date_to_ts,
    ts_to_date,
    utc_ms,
    make_get_filepath,
    format_approved_ignored_coins,
    load_markets,
)
from logging_setup import configure_logging, resolve_log_level
from materialized_cache import release_materialized_payload
from copy import deepcopy
from dataclasses import replace
import gc
import numpy as np
from session_artifacts import (
    create_session_dir,
    date_span,
    effective_setup_config,
    snapshot_starting_configs,
    iter_starting_snapshot,
    resolve_optimizer_seed,
)
import logging
import traceback
import json
import pprint

import math
import fcntl
from optimizer_overrides import (
    optimizer_overrides,
    validate_optimizer_overrides,
    unstuck_ema_spans_coupled,
    materialize_coupled_scenario_spans,
)
from opt_utils import (
    apply_result_delta,
    deep_updated,
    generate_incremental_diff,
    make_json_serializable,
    quantize_floats,
    round_floats,
)
from limit_utils import expand_limit_checks, compute_limit_violation
from pareto_store import ParetoStore
import msgpack
from typing import Sequence, Tuple, List, Dict, Any, Mapping, Optional
from shared_arrays import SharedArrayManager, attach_shared_array
from ohlcv_utils import align_and_aggregate_hlcvs
from optimize_suite import (
    ScenarioEvalContext,
    prepare_suite_contexts,
)
from suite_runner import (
    SuiteScenario,
    ScenarioResult,
    extract_suite_config,
    filter_scenarios_by_label,
    load_suite_override_config,
    reduce_metrics,
    build_scenarios,
    build_suite_metrics_payload,
)
from metrics_schema import (
    MetricAggregationError,
    encode_metric_values,
    build_scenario_metrics,
    validate_required_core_metrics,
    flatten_metric_stats,
)
from optimization.bounds import (
    Bound,
    enforce_bounds,
    round_to_sig_digits,
)
from optimization.fine_tune_anchors import (
    ANCHOR_GENE_KEY,
    ANCHOR_PLAN_KEY,
    get_anchor_plan,
)
from optimization.interrupts import OptimizerInterruptLatch
from optimization.backends import get_backend_runner
from optimization.random_seed import seed_rngs
from optimization.starting_config_selection import select_starting_config_artifacts
from optimization.config_adapter import (
    extract_bounds_tuple_list_from_config,
    get_optimization_key_paths,
    resolve_optimization_bound_path,
)
from optimization.evaluation_payload import (
    build_evaluation_payload,
)
from optimization.callback import build_pymoo_record_entry
from config.prefilter import prefilter_enabled
from optimization.prefilter import prefilter_candidate, build_prefilter_payload, prefilter_config_for_exchange
from optimization.prepared_dataset_identity import (
    PREPARED_DATASET_KEY,
    build_prepared_dataset_identity,
)
from optimization.evaluation_contract import (
    CONTRACT_KEY,
    CONTRACT_VERSION,
    CONTRACT_CACHE_KEY,
    build_evaluation_contract,
    has_unresolved_override_files,
)
from optimization.warmup import (
    build_optimizer_data_config,
    build_optimizer_vector_config,
    compute_optimizer_per_coin_warmup_minutes,
    stamp_warmup_metadata,
    validate_optimizer_effective_configs,
    validate_optimizer_dataset_intervals,
    refresh_optimizer_source_bindings,
)
from optimization.shape import OptimizationShape, build_optimization_shape
from config.strategy import normalize_strategy_kind, sync_canonical_strategy_config
from multiprocessing_utils import ignore_sigint_in_worker


def _apply_config_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> None:
    from config.bot_inheritance import get_bot_policy
    if get_bot_policy(config) is not None:
        from optimization.warmup import _apply_config_overrides as apply_owned_overrides
        apply_owned_overrides(config, overrides)
        return
    from config.universe import restore_universe_sources, universe_sources_affected
    if universe_sources_affected(overrides):
        restore_universe_sources(config)
    if not overrides:
        return
    for dotted_path, value in overrides.items():
        if not isinstance(dotted_path, str):
            raise ValueError("Override keys must be dotted strings")
        resolved_path = require_existing_config_path(config, dotted_path)
        parts = list(resolved_path)
        target = config
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
    # These overrides edit canonical candidates and scenario policies. Runtime
    # aliases are produced once by compile_runtime_config after overrides.


_BOOL_LITERALS = {"1", "0", "true", "false", "t", "f", "yes", "no", "y", "n"}


def _looks_like_bool_token(value: str) -> bool:
    return value.lower() in _BOOL_LITERALS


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


def _maybe_aggregate_backtest_data(
    hlcvs,
    timestamps,
    btc_usd_prices,
    mss,
    config,
    *,
    preserve_internal_nan_gaps: bool = False,
):
    candle_interval = int(
        config.get("backtest", {}).get("candle_interval_minutes", 1) or 1
    )
    if candle_interval <= 1:
        return hlcvs, timestamps, btc_usd_prices
    n_before = hlcvs.shape[0]
    hlcvs, timestamps, btc_usd_prices, offset_bars = align_and_aggregate_hlcvs(
        hlcvs,
        timestamps,
        btc_usd_prices,
        candle_interval,
        preserve_internal_nan_gaps=preserve_internal_nan_gaps,
    )
    logging.debug(
        "[optimize] aggregated %dm candles: %d bars -> %d bars (trimmed %d for alignment)",
        candle_interval,
        n_before,
        hlcvs.shape[0],
        offset_bars,
    )
    meta = mss.setdefault("__meta__", {})
    meta["data_interval_minutes"] = candle_interval
    meta["candle_interval_offset_bars"] = int(offset_bars)
    if timestamps is not None and len(timestamps) > 0:
        meta["effective_start_ts"] = int(timestamps[0])
        meta["effective_start_date"] = ts_to_date(int(timestamps[0]))
    return hlcvs, timestamps, btc_usd_prices


def _stamp_optimizer_warmup(config: dict, mss: dict, coins: list[str]) -> None:
    """
    Overwrite ``mss[coin]["warmup_minutes"]`` and ``["trade_start_index"]``
    with the worst-case warmup the optimizer's search space can actually
    produce, computed from ``optimize.bounds`` rather than the template bot
    values.

    ``prepare_hlcvs_mss`` stamps those fields from
    ``compute_per_coin_warmup_minutes(config)``, which reads ``bot.*``
    directly and knows nothing about bounds. When a user's template bot has
    large decorative values (e.g. ``entry_log_range_ema_span_1h_candles=1690``)
    but the bounds pin those fields low, every optimizer backtest ends up
    trading on a window sized for the template — not for the search space.
    This helper corrects the stamping by synthesizing a max-bounds
    individual, running it through ``individual_to_config``, and recomputing
    warmup from the resulting config.

    RMS history is loaded separately. Its activation delay is candidate-specific
    and enforced by Rust, so it must not enter this shared metadata.

    Must be called *after* ``prepare_hlcvs_mss`` and *before* the Evaluator
    reads ``mss``.
    """
    warmup_map = compute_optimizer_per_coin_warmup_minutes(config, for_trade_activation=True)
    stamped = stamp_warmup_metadata(mss, coins, warmup_map)
    if stamped:
        summary = ", ".join(
            f"{count}x(warmup={w},start={s})" for (w, s), count in stamped.items()
        )
        logging.info(
            "Optimizer warmup stamped from bounds | %d coins | %s",
            sum(stamped.values()),
            summary,
        )


def _propagate_optimizer_dataset_override(
    config: dict,
    exchange: str,
    coins: list[str],
    cache_dir,
    mss: dict,
) -> None:
    """Apply a prepared dataset override's replay policy to the evaluator config.

    Optimizer data preparation uses a bounds-derived config copy so every
    reachable side is loaded. Dataset-mode overrides also mutate that copy
    with the manifest's replay policy. Copy only those override-owned values
    back here; optimizer-reachable bot side gates remain owned by ``config``.
    """
    meta = mss.get("__meta__")
    if not isinstance(meta, dict) or not meta.get("dataset_override"):
        return
    side_membership = meta.get("effective_side_membership")
    if not isinstance(side_membership, dict):
        raise ValueError(
            "HLCV dataset override metadata missing effective_side_membership"
        )
    missing_sides = [
        pside
        for pside in ("long", "short")
        if not isinstance(side_membership.get(pside), list)
    ]
    if missing_sides:
        raise ValueError(
            "HLCV dataset override metadata has invalid side membership for: "
            + ", ".join(missing_sides)
        )
    if cache_dir is None:
        raise ValueError("HLCV dataset override result missing cache directory")
    try:
        effective_start_ts = int(meta["effective_requested_start_ts"])
        effective_end_ts = int(meta["effective_end_ts"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "HLCV dataset override metadata missing effective date range"
        ) from exc

    from config.universe import materialize_side_universe_sources
    materialize_side_universe_sources(config, "approved_coins", side_membership)
    backtest = config.setdefault("backtest", {})
    backtest["start_date"] = ts_to_date(effective_start_ts)
    backtest["end_date"] = ts_to_date(effective_end_ts)
    backtest.setdefault("cache_dir", {})[exchange] = str(cache_dir)
    backtest.setdefault("coins", {})[exchange] = list(coins)
    config["_hlcvs_dataset_override_meta"] = deepcopy(meta)


def _register_exchange_data(
    exchange: str,
    prepare_result: tuple,
    config: dict,
    *,
    msss: dict,
    hlcvs_specs: dict,
    btc_usd_specs: dict,
    timestamps_dict: dict,
    array_manager: SharedArrayManager,
    preserve_internal_nan_gaps: bool = False,
    preparation_report: dict | None = None,
) -> tuple[list[str], dict]:
    """
    Register one exchange's prepared data into the optimizer's shared-memory
    pools and preserve any dataset replay policy on the evaluator config.
    """
    coins, hlcvs, mss, _results_path, cache_dir, btc_usd_prices, timestamps = (
        prepare_result
    )
    if preparation_report is not None:
        from simulation_preparation import dataset_summary
        preparation_report["datasets"].append(
            dataset_summary(exchange, cache_dir, coins, len(timestamps))
        )
    _propagate_optimizer_dataset_override(config, exchange, coins, cache_dir, mss)
    config["backtest"]["coins"][exchange] = coins
    validate_optimizer_dataset_intervals(config, mss, exchange)
    prepared_hlcvs = hlcvs
    hlcvs, timestamps, btc_usd_prices = _maybe_aggregate_backtest_data(
        hlcvs,
        timestamps,
        btc_usd_prices,
        mss,
        config,
        preserve_internal_nan_gaps=preserve_internal_nan_gaps,
    )
    _stamp_optimizer_warmup(config, mss, coins)
    timestamps_dict[exchange] = (
        None
        if timestamps is None
        else np.array(timestamps, dtype=np.int64, copy=True, order="C")
    )
    config["backtest"]["coins"][exchange] = coins
    msss[exchange] = mss
    validate_array(hlcvs, "hlcvs")
    hlcvs_array = np.asarray(hlcvs, dtype=np.float64, order="C")
    hlcvs_spec, _ = array_manager.create_from(hlcvs_array)
    hlcvs_specs[exchange] = hlcvs_spec
    btc_usd_array = np.asarray(btc_usd_prices, dtype=np.float64, order="C")
    validate_array(btc_usd_array, f"btc_usd_data for {exchange}", allow_nan=False)
    btc_usd_spec, _ = array_manager.create_from(btc_usd_array)
    btc_usd_specs[exchange] = btc_usd_spec
    release_materialized_payload(prepared_hlcvs)
    release_materialized_payload(hlcvs)
    return coins, mss


def _propagate_prepared_optimizer_universe(config: dict, data_config: dict) -> None:
    """Carry prepared source policy/membership without copying widened numeric gates."""
    if config.get("_hlcvs_dataset_override_meta"):
        return  # The verified dataset manifest already supplied its replay membership.
    from config.universe import materialize_side_universe_sources, raw_side_universe_sources, copy_universe_source_policy
    copy_universe_source_policy(config, data_config)
    for field in ("approved_coins", "ignored_coins"):
        materialize_side_universe_sources(
            config, field, require_side_universe_sources(data_config, field),
            sources=raw_side_universe_sources(data_config, field),
        )


class ResultRecorder:
    def __init__(
        self,
        *,
        results_dir: str,
        sig_digits: int,
        flush_interval: int,
        scoring_keys: Sequence[str],
        compress: bool,
        write_all_results: bool,
        pareto_max_size: int = 1000,
        bounds: Optional[Sequence[Bound]] = None,
        starting_iters: int = 0,
        previous_data: dict | None = None,
    ):
        self.scoring_specs = extract_objective_specs(scoring_keys)
        self.scoring_keys = [spec.metric for spec in self.scoring_specs]
        self.store = ParetoStore(
            directory=results_dir,
            sig_digits=sig_digits,
            flush_interval=flush_interval,
            log_name="optimizer.pareto",
            max_size=pareto_max_size,
        )
        self.store.scoring_specs = self.scoring_specs
        self.store.scoring_keys = self.scoring_keys
        self.store.n_iters = starting_iters
        self.write_all = write_all_results
        self.compress = compress
        self.results_file = None
        self.packer = None
        if self.write_all:
            filename = os.path.join(results_dir, "all_results.bin")
            self.results_file = open(filename, "ab")
            self.packer = msgpack.Packer(use_bin_type=True)
        self.prev_data = previous_data

    def record(self, data: dict) -> None:
        if self.write_all and self.results_file:
            if self.compress:
                # A versioned full record starts a fresh overlay. Between
                # boundaries, diffs explicitly delete absent fields.
                if (
                    self.prev_data is None
                    or data.get(RESULT_VERSION_KEY) != self.prev_data.get(RESULT_VERSION_KEY)
                ):
                    output_data = make_json_serializable(data)
                else:
                    diff = generate_incremental_diff(self.prev_data, data)
                    output_data = make_json_serializable(diff)
                self.prev_data = data
            else:
                output_data = data
            try:
                self.results_file.write(self.packer.pack(output_data))
                self.results_file.flush()
            except Exception as exc:
                raise RuntimeError("Error writing all_results.bin") from exc
        metrics_block = data.get("metrics", {}) or {}
        violation = metrics_block.get("constraint_violation")
        try:
            updated = self.store.add_entry(data)
        except Exception as exc:
            raise RuntimeError("Error updating Pareto store") from exc
        else:
            if updated:
                objectives_block = metrics_block.get("objectives", {})
                violation_str = (
                    f" | constraint={pbr.round_dynamic(violation, 3)}"
                    if isinstance(violation, (int, float))
                    else ""
                )
                logging.debug(
                    "Pareto update | eval=%d | front=%d | objectives=%s%s",
                    self.store.n_iters,
                    len(self.store._front),
                    _format_objectives(
                        objectives_block, scoring_keys=self.scoring_keys
                    ),
                    violation_str,
                )

    def flush(self) -> None:
        self.store.flush_now()

    def close(self) -> None:
        if self.results_file:
            self.results_file.close()


logging.basicConfig(
    format="%(asctime)s %(processName)-12s %(levelname)-8s %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%dT%H:%M:%S",
)


INVALID_BACKTEST_CANDIDATE_PENALTY = 1e18
DEFAULT_PARETO_MAX_SIZE = 1000
OPTIMIZE_PROFILE_ENV = "PASSIVBOT_OPTIMIZE_PROFILE"


def _optimize_profile_enabled() -> bool:
    return os.environ.get(OPTIMIZE_PROFILE_ENV, "").strip().lower() in {
        "1",
        "true",
        "t",
        "yes",
        "y",
    }


def _profile_start(enabled: bool) -> float:
    return time.perf_counter() if enabled else 0.0


def _profile_add(timings: Dict[str, float] | None, key: str, started: float) -> None:
    if timings is not None:
        timings[key] = timings.get(key, 0.0) + (time.perf_counter() - started) * 1000.0


def _format_objectives(
    values: Sequence[float] | dict[str, Any],
    *,
    scoring_keys: Sequence[str] | None = None,
) -> str:
    if isinstance(values, dict):
        parts = []
        if scoring_keys:
            for idx, key in enumerate(scoring_keys):
                value = resolve_metric_value(values, key)
                if value is None:
                    continue
                parts.append(f"{key}={float(value):.3g}")
            if parts:
                return "[" + ", ".join(parts) + "]"
        for key in values:
            if key == "metric_status":
                continue
            value = resolve_metric_value(values, key)
            if value is not None:
                parts.append(f"{key}={float(value):.3g}")
        return "[" + ", ".join(parts) + "]" if parts else "[]"
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if not values:
        return "[]"
    return "[" + ", ".join(f"{float(v):.3g}" for v in values) + "]"




def _format_available_metric_keys(metrics: dict[str, Any], *, limit: int = 20) -> str:
    keys = sorted(str(key) for key in metrics)
    if not keys:
        return "<none>"
    rendered = ", ".join(keys[:limit])
    if len(keys) > limit:
        rendered += f", ... ({len(keys) - limit} more)"
    return rendered


def _optimizer_exit_code(*, interrupted: bool, failed: bool) -> int:
    if interrupted:
        return 130
    if failed:
        return 1
    return 0


def _terminate_optimizer_pool(pool, pool_terminated: bool) -> bool:
    if pool is None or pool_terminated:
        return pool_terminated
    logging.info("Terminating worker pool...")
    pool.terminate()
    return True


def _close_evaluator_for_pool(evaluator_for_pool) -> bool:
    close = getattr(evaluator_for_pool, "close", None)
    if not callable(close):
        return False
    logging.info("Closing evaluator resources...")
    try:
        close()
    except Exception:
        logging.exception("Failed to close evaluator resources")
        return False
    return True


def _suite_config_implies_suite_mode(args) -> bool:
    return (
        bool(getattr(args, "suite_config", None))
        and getattr(args, "suite", None) is None
    )


def _requested_metric_reducers(specs, checks, *, suite=False):
    requests = {}
    for spec in specs:
        base = metric_base_name(spec.metric)
        requests.setdefault(base, set()).add("mean" if suite else metric_stat_key(spec.metric, spec.reducer or "mean")[len(base)+1:])
        if suite and spec.metric != base:
            requests[base].add(metric_stat_key(spec.metric)[len(base)+1:])
    for check in checks:
        base = metric_base_name(check["metric"])
        requests.setdefault(base, set()).add("mean" if suite else check["metric_key"][len(base)+1:])
        if suite and check.get("scenario") is not None:
            requests[base].add(check["metric_key"][len(base)+1:])
    return requests


def _build_invalid_candidate_metrics(
    scoring_keys: Sequence[str],
    error: str,
    *,
    include_stats: bool = True,
    include_suite_metrics: bool = False,
) -> tuple[tuple[float, ...], float, dict]:
    specs = extract_objective_specs(scoring_keys)
    raw_objectives = {}
    objectives = tuple(to_engine_value(spec, 0.0) for spec in specs)
    metrics_payload = {
        "definition_version": CORE_METRIC_DEFINITION_VERSION,
        "fitness_status": "invalid",
        "objectives": raw_objectives,
        "constraint_violation": INVALID_BACKTEST_CANDIDATE_PENALTY,
        "error": error,
    }
    if include_stats:
        metrics_payload["stats"] = {}
    if include_suite_metrics:
        metrics_payload["suite_metrics"] = {}
    return objectives, INVALID_BACKTEST_CANDIDATE_PENALTY, metrics_payload


def _analysis_indicates_liquidation(analysis: dict | None, config: dict) -> bool:
    del config
    if not isinstance(analysis, dict) or not isinstance(analysis.get("liquidated"), bool):
        raise ValueError("authoritative backtest analysis requires actual boolean liquidation status")
    return analysis["liquidated"]


def _set_candidate_metrics(individual, metrics_payload) -> None:
    if hasattr(individual, "__dict__"):
        individual.evaluation_metrics = metrics_payload


def _clear_candidate_metrics(individual) -> None:
    if hasattr(individual, "evaluation_metrics"):
        delattr(individual, "evaluation_metrics")


def _record_individual_result(individual, evaluator_config, overrides_list, recorder):
    metrics = dict(getattr(individual, "evaluation_metrics", {}) or {})
    config = individual_to_config(
        individual, optimizer_overrides, overrides_list, evaluator_config
    )
    if "constraint_violation" not in metrics and metrics.keys() - {"suite_metrics"}:
        violation = getattr(individual, "constraint_violation", None)
        if violation is not None:
            metrics["constraint_violation"] = violation
    recorder.record(build_pymoo_record_entry(
        vector=individual,
        metrics=metrics,
        template=evaluator_config,
        build_config_fn=individual_to_config,
        overrides_fn=optimizer_overrides,
        overrides_list=overrides_list,
        prepared_config=config,
    ))
    _clear_candidate_metrics(individual)


def _resume_config_mismatches(entry: dict, config: dict) -> list[str]:
    from config.inherited_bounds import optimize_bounds_source_view
    from config.bot_inheritance import get_side_field_catalog, resolve_bot_policy, reconciled_bot_policy
    from config.migrations.additive_volatility import reject_pre_additive_volatility_fields

    reject_pre_additive_volatility_fields(entry, additional_inputs=(entry.get("config"),), resume=True)
    provenance = result_provenance_view(entry)
    is_suite_result = entry.get("suite_metrics") is not None
    entry = result_config_view(entry)
    old_source = optimize_bounds_source_view(entry)
    new_source = optimize_bounds_source_view(config)
    old_bt = deepcopy(entry.get("backtest") or {})
    if "backtest_coins" in provenance:
        old_bt["coins"] = deepcopy(provenance["backtest_coins"])
    new_bt = deepcopy(config.get("backtest") or {})
    for section, path in ((old_bt, "resume.backtest"), (new_bt, "config.backtest")):
        if any(alias in section for alias in REDUCER_ALIASES):
            canonicalize_reducer_mapping(section, path=path)

    # Released configurations without this setting used strict crossing at zero.
    old_bt.setdefault("limit_order_fill_buffer_fraction", 0.0)
    new_bt.setdefault("limit_order_fill_buffer_fraction", 0.0)
    from config.ew import validate_ew_half_life_days
    old_bt["ew_half_life_days"] = validate_ew_half_life_days(old_bt.get("ew_half_life_days"))
    new_bt["ew_half_life_days"] = validate_ew_half_life_days(new_bt.get("ew_half_life_days"))
    old_opt = _canonicalize_resume_optimize(old_source.get("optimize") or {})
    new_opt = _canonicalize_resume_optimize(new_source.get("optimize") or {})
    old_bot = entry.get("bot", entry) or {}
    new_bot = config.get("bot", config) or {}

    mismatches = []
    backtest_keys = {
        "reducer",
        "balance_sample_divider",
        "btc_collateral_target_ratio",
        "max_usd_debt_to_wallet_value_ratio",
        "candle_interval_minutes",
        "coins",
        "coin_sources",
        "dynamic_wel_by_tradability",
        "ew_half_life_days",
        "end_date",
        "exchanges",
        "filter_by_min_effective_cost",
        "gap_tolerance_ohlcvs_minutes",
        "hlcvs_data_override_mode",
        "equity_floor_fraction",
        "maker_fee_override_fraction",
        "market_order_slippage_fraction",
        "limit_order_fill_buffer_fraction",
        "market_settings",
        "market_settings_sources",
        "ohlcv_source_dir",
        "hlcvs_data_dir",
        "scenarios",
        "start_date",
        "starting_balance",
        "suite_enabled",
        "taker_fee_override_fraction",
        "volume_normalization",
    }
    old_bt_compare = _resume_subset(old_bt, backtest_keys)
    new_bt_compare = _resume_subset(new_bt, backtest_keys)
    if is_suite_result:
        # Suite result entries omit top-level backtest.coins because the
        # scenario list is the source of truth for per-scenario coins.
        if old_bt_compare.get("coins") is None:
            new_bt_compare.pop("coins", None)
        if unstuck_ema_spans_coupled(entry) and unstuck_ema_spans_coupled(config):
            # Saved suites contain explicit candidate-dependent spans for plain
            # backtest replay. Compare incoming recipes after materializing them
            # against this saved candidate, not against the current seed values.
            # All other scenario inputs remain in the comparison, and corrupted
            # stored spans still fail because only the incoming view is rebuilt.
            # Result metadata is not authored configuration for the dependency fold.
            # Keep the stored candidate values while projecting its config sections.
            expected = {key: deepcopy(entry[key]) for key in get_template_config() if key in entry}
            expected["backtest"]["scenarios"] = deepcopy(new_bt.get("scenarios", []))
            materialize_coupled_scenario_spans(expected)
            new_bt_compare["scenarios"] = expected["backtest"]["scenarios"]
    _append_resume_section_mismatches(
        mismatches, "backtest", old_bt_compare, new_bt_compare
    )

    optimize_keys = {
        "backend",
        "bounds",
        "compress_results_file",
        "enable_overrides",
        "fixed_params",
        "fixed_runtime_overrides",
        "limits",
        "prefilter",
        "objective_scenario",
        "population_size",
        "gpu",
        "pymoo",
        "round_to_n_significant_digits",
        "scoring",
    }
    old_opt_compare = _resume_subset(old_opt, optimize_keys)
    # Objective source changes invalidate checkpoint fitness, including resumes
    # from artifacts written before objective_scenario existed.
    old_opt_compare.setdefault("objective_scenario", None)
    new_opt_compare = _resume_subset(new_opt, optimize_keys)
    _append_resume_section_mismatches(
        mismatches, "optimize", old_opt_compare, new_opt_compare
    )

    # Sparse inherited flags are permissions, not legacy truthy omissions.
    def activation_view(value, bot):
        if value.get("config_version") != "v9.0.0":
            return bot
        policy = reconciled_bot_policy(value)
        if policy is None:
            policy = resolve_bot_policy(bot, get_side_field_catalog())
        return policy.effective_view()
    old_activation = activation_view(entry, old_bot)
    new_activation = activation_view(config, new_bot)
    for side in ["long", "short"]:
        old_en = old_activation.get(side, {}).get("enabled", True)
        new_en = new_activation.get(side, {}).get("enabled", True)
        if old_en != new_en:
            mismatches.append(f"  - {side}.enabled: '{old_en}' -> '{new_en}'")

    stored_contract = provenance.get(CONTRACT_KEY)
    if stored_contract is not None and (
        not isinstance(stored_contract, dict)
        or stored_contract.get("version") != CONTRACT_VERSION
    ):
        mismatches.append(
            "  - optimizer_evaluation_contract: unsupported or malformed snapshot"
        )
        return mismatches
    if stored_contract is None and has_unresolved_override_files(entry):
        mismatches.append(
            "  - optimizer_evaluation_contract: legacy results reference unresolved coin "
            "override files and lack historical policy evidence; start a fresh run"
        )
        return mismatches
    if stored_contract is None or not stored_contract.get("implementation"):
        mismatches.append(
            "  - optimizer_evaluation_contract: historical evaluator implementation "
            "cannot be proven; start a fresh run to record its identity"
        )
    if stored_contract is None and (
        provenance.get("optimizer_anchor") is not None or get_anchor_plan(config)
    ):
        mismatches.append(
            "  - optimizer_evaluation_contract: legacy anchored results lack fixed-anchor "
            "policy evidence; start a fresh run to record a verifiable evaluation contract"
        )
    if stored_contract is not None:
        new_contract = config.get(CONTRACT_CACHE_KEY) or build_evaluation_contract(
            config
        )
        _append_resume_section_mismatches(
            mismatches, "evaluation", stored_contract, new_contract
        )

    return mismatches


def _canonicalize_resume_optimize(section: dict) -> dict:
    normalized = deepcopy(section)
    gpu = normalized.get("gpu")
    if isinstance(gpu, dict) and "tuning_mode" in gpu:
        gpu["tuning_mode"] = resolve_gpu_tuning_mode(gpu["tuning_mode"])
    if isinstance(gpu, dict) and "search_cohort_size" in gpu:
        cohort_size = resolve_gpu_search_cohort_size(
            gpu.pop("search_cohort_size"), tuning_mode=gpu.get("tuning_mode", GPU_TUNING_DEFAULT),
        )
        if cohort_size is not None:
            gpu["search_cohort_size"] = cohort_size
    if "scoring" in normalized:
        normalized["scoring"] = [
            spec.to_config() for spec in extract_objective_specs(normalized["scoring"])
        ]
    if "limits" in normalized:
        normalized["limits"] = normalize_limit_entries(normalized["limits"])
    return normalized


def _resume_subset(section: dict, keys) -> dict:
    return {key: deepcopy(section.get(key)) for key in keys if key in section}


def _append_resume_section_mismatches(
    mismatches: list[str], section_name: str, old_section: dict, new_section: dict
) -> None:
    keys = sorted(set(old_section) | set(new_section))
    for key in keys:
        old_value = old_section.get(key)
        new_value = new_section.get(key)
        if old_value != new_value:
            mismatches.append(
                f"  - {section_name}.{key}: '{old_value}' -> '{new_value}'"
            )


def _resolve_resume_results_dir(resume_path: str) -> str:
    results_dir = os.path.abspath(os.path.expanduser(resume_path))
    if not os.path.isdir(results_dir):
        raise ValueError(f"Resume directory not found: {results_dir}")
    return results_dir


def _require_resume_checkpoint(results_dir: str) -> str:
    checkpoint_path = os.path.join(results_dir, "checkpoint.pkl")
    if not os.path.isfile(checkpoint_path):
        raise ValueError(f"Cannot resume: checkpoint not found: {checkpoint_path}")
    if os.path.getsize(checkpoint_path) <= 0:
        raise ValueError(f"Cannot resume: checkpoint is empty: {checkpoint_path}")
    try:
        with open(checkpoint_path, "rb") as f:
            f.read(1)
    except OSError as exc:
        raise ValueError(
            f"Cannot resume: checkpoint is not readable: {checkpoint_path}"
        ) from exc
    return checkpoint_path


def _restore_gpu_resume_anchor_plan(config: dict, checkpoint_path: str) -> bool:
    """Restore checkpoint-owned fine-tune anchors before building optimizer shape."""

    if config.get("optimize", {}).get("backend") != "gpu":
        return False
    try:
        import pickle

        with open(checkpoint_path, "rb") as file:
            checkpoint = pickle.load(file)
    except Exception as exc:
        raise ValueError(
            f"Cannot resume: failed to read checkpoint: {checkpoint_path}"
        ) from exc
    from config.migrations.additive_volatility import reject_pre_additive_volatility_fields

    reject_pre_additive_volatility_fields(checkpoint.get("resume_config"), resume=True)
    anchor_plan = checkpoint.get("anchor_plan")
    if anchor_plan is None:
        return False
    if not isinstance(anchor_plan, dict) or not anchor_plan.get("anchors"):
        raise ValueError("Cannot resume: GPU checkpoint has an invalid anchor plan")
    checkpoint_strategy = normalize_strategy_kind(anchor_plan.get("strategy_kind"))
    config_strategy = normalize_strategy_kind(
        get_optional_config_value(config, 'bot.portfolio.strategy_kind')
    )
    if checkpoint_strategy != config_strategy:
        raise ValueError(
            "Cannot resume: GPU checkpoint anchor strategy does not match config"
        )
    config[ANCHOR_PLAN_KEY] = deepcopy(anchor_plan)
    logging.info(
        "Restored %d checkpoint-owned fine-tune anchors",
        len(anchor_plan["anchors"]),
    )
    return True


def _should_apply_fine_tune_bounds(
    *, restored_resume_anchor_plan: bool, installing_anchor_plan: bool
) -> bool:
    """Keep a checkpoint-owned optimizer shape stable across GPU resume."""

    return not restored_resume_anchor_plan and not installing_anchor_plan


def _gpu_checkpoint_allows_empty_results(
    checkpoint_path: str | None,
    config: dict,
) -> bool:
    """Permit the durable pre-result checkpoint of a GPU seed bootstrap."""

    if config.get("optimize", {}).get("backend") != "gpu":
        return False
    from optimization.native_checkpoint import load_checkpoint

    checkpoint = load_checkpoint(checkpoint_path, config)
    return checkpoint["completed"] == 0


def _validate_resume_results(
    results_dir: str,
    config: dict,
    *,
    checkpoint_path: str | None = None,
    resume_state: dict | None = None,
) -> int:
    results_filename = os.path.join(results_dir, "all_results.bin")
    if not os.path.isfile(results_filename):
        raise ValueError(
            f"Cannot resume: all_results.bin not found: {results_filename}"
        )
    if os.path.getsize(results_filename) <= 0:
        if _gpu_checkpoint_allows_empty_results(checkpoint_path, config):
            if resume_state is not None:
                resume_state["previous_data"] = None
            logging.info(
                "Resuming GPU seed bootstrap before its first durable GPU result"
            )
            return 0
        raise ValueError(f"Cannot resume: all_results.bin is empty: {results_filename}")

    config = {**config, CONTRACT_CACHE_KEY: build_evaluation_contract(config)}
    previous_evals = 0
    previous_data = {}
    try:
        with open(results_filename, "rb") as f:
            for entry in _iter_strict_msgpack_objects(
                f, results_filename, os.path.getsize(results_filename)
            ):
                previous_evals += 1
                if not isinstance(entry, dict):
                    if previous_evals == 1:
                        raise ValueError(
                            f"Cannot resume: first all_results.bin entry is not a config object: "
                            f"{results_filename}"
                        )
                    raise ValueError(
                        f"Cannot resume: all_results.bin entry {previous_evals} is not a result object: "
                        f"{results_filename}"
                    )
                previous_data = apply_result_delta(previous_data, entry)
                mismatches = _resume_config_mismatches(previous_data, config)
                if mismatches:
                    mismatch_str = "\n".join(mismatches)
                    raise ValueError(
                        f"\n\nERROR: Cannot resume because critical parameters have changed!\n"
                        f"Mismatches detected at result {previous_evals}:\n{mismatch_str}\n\n"
                        f"Resuming with a changed configuration would corrupt optimization scores.\n"
                        f"Please restore the original config or start a fresh run.\n"
                    )
    except msgpack.exceptions.UnpackException as exc:
        raise ValueError(
            f"Cannot resume: failed to read all_results.bin: {results_filename}"
        ) from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"Cannot resume: failed to read all_results.bin: {results_filename}"
        ) from exc

    if previous_evals <= 0:
        raise ValueError(
            f"Cannot resume: all_results.bin contains no entries: {results_filename}"
        )
    if resume_state is not None:
        resume_state["previous_data"] = previous_data
    logging.info(
        "Resuming with %d previous evaluations from all_results.bin", previous_evals
    )
    return previous_evals


def _iter_strict_msgpack_objects(file_obj, filename: str, file_size: int):
    unpacker = msgpack.Unpacker(file_obj, raw=False, strict_map_key=False)
    last_successful_offset = 0
    while True:
        try:
            entry = unpacker.unpack()
        except msgpack.exceptions.OutOfData as exc:
            if last_successful_offset != file_size:
                raise ValueError(
                    f"Cannot resume: all_results.bin has truncated msgpack data: {filename}"
                ) from exc
            return
        except msgpack.exceptions.FormatError as exc:
            raise ValueError(
                f"Cannot resume: all_results.bin contains invalid msgpack marker: {filename}"
            ) from exc
        except Exception as exc:
            raise ValueError(
                f"Cannot resume: failed to decode all_results.bin: {filename}"
            ) from exc
        last_successful_offset = unpacker.tell()
        yield entry


def _get_path_value(config: dict, path) -> object:
    target = config
    for part in path:
        target = target[part]
    return target


def _format_bound_for_log(bound: Bound) -> str:
    if bound.step is None:
        return f"[{bound.low}, {bound.high}]"
    return f"[{bound.low}, {bound.high}, step={bound.step}]"


def _clamp_seed_value(value, bound: Bound, sig_digits: int | None):
    if bound.is_stepped:
        return bound.quantize(float(value))
    rounded = (
        float(value)
        if sig_digits is None
        else round_to_sig_digits(float(value), sig_digits)
    )
    return (
        bound.high
        if rounded > bound.high
        else bound.low if rounded < bound.low else rounded
    )


def _format_clamp_samples(counter: Counter, *, limit: int = 3) -> str:
    parts = []
    for value, count in counter.most_common(limit):
        parts.append(f"{value} ({count}x)" if count > 1 else str(value))
    remaining = sum(counter.values()) - sum(
        count for _value, count in counter.most_common(limit)
    )
    if remaining > 0:
        parts.append(f"+{remaining} more")
    return ", ".join(parts)


def _record_seed_bounds_adjustment(
    *,
    source: str,
    bound_key: str,
    path,
    original,
    adjusted,
    bound: Bound,
    context: str,
    collector: dict | None = None,
) -> None:
    try:
        original_float = float(original)
        adjusted_float = float(adjusted)
    except (TypeError, ValueError):
        if original == adjusted:
            return
    else:
        if bound.low <= original_float <= bound.high:
            return
        if math.isclose(original_float, adjusted_float, rel_tol=0.0, abs_tol=1e-12):
            return
    bounds_repr = _format_bound_for_log(bound)
    path_repr = ".".join(path)
    key = (context, bound_key, path_repr, bounds_repr, str(adjusted))
    if collector is None:
        collector = {}
        emit_now = True
    else:
        emit_now = False
    bucket = collector.setdefault(
        key,
        {
            "count": 0,
            "values": Counter(),
            "sources": [],
            "source_set": set(),
        },
    )
    bucket["count"] += 1
    bucket["values"][str(original)] += 1
    if source not in bucket["source_set"]:
        bucket["source_set"].add(source)
        if len(bucket["sources"]) < 3:
            bucket["sources"].append(source)
    if emit_now:
        _flush_seed_bounds_adjustments(collector)


def _flush_seed_bounds_adjustments(collector: dict | None) -> None:
    if not collector:
        return
    contexts = sorted({key[0] for key in collector})
    for context in contexts:
        buckets = [(key, bucket) for key, bucket in sorted(collector.items()) if key[0] == context]
        keys = list(dict.fromkeys(key[1] for key, _ in buckets))
        samples = ",".join(key[:32] for key in keys[:3])
        if len(keys) > 3:
            samples += f",+{len(keys) - 3} more"
        logging.warning(
            "optimizer %s clamped to bounds | adjustments=%d keys=%d samples=%s | details at DEBUG",
            context, sum(bucket["count"] for _, bucket in buckets), len(keys), samples,
        )
    for (context, bound_key, path_repr, bounds_repr, adjusted), bucket in sorted(collector.items()):
        count = int(bucket["count"])
        source_examples = ", ".join(bucket["sources"])
        source_count = len(bucket["source_set"])
        if source_count > len(bucket["sources"]):
            source_examples = (
                f"{source_examples}, +{source_count - len(bucket['sources'])} more"
            )
        values = _format_clamp_samples(bucket["values"])
        plural = "values" if count != 1 else "value"
        source_label = "sources" if source_count != 1 else "source"
        logging.debug(
            "optimizer %s %s clamped to optimize bounds | count=%d | key=%s | path=%s | "
            "values=%s | bounds=%s | clamped=%s | %s=%s",
            context,
            plural,
            count,
            bound_key,
            path_repr,
            values,
            bounds_repr,
            adjusted,
            source_label,
            source_examples,
        )


def individual_to_config(
    individual, optimizer_overrides, overrides_list, template, key_paths=None
):
    """
    assume individual is already bound enforced (or will be after)
    """
    return build_optimizer_vector_config(
        individual,
        template,
        key_paths=key_paths,
        overrides_list=overrides_list,
    )


def config_to_individual(
    config,
    bounds,
    sig_digits=None,
    key_paths=None,
    optimization_shape: OptimizationShape | None = None,
    anchor_id: int | None = None,
    clamp_context: str | None = None,
    source: str = "<memory>",
    clamp_collector: dict | None = None,
):
    if optimization_shape is not None:
        bounds = optimization_shape.bounds
        if sig_digits is None:
            sig_digits = optimization_shape.sig_digits
        if key_paths is None:
            key_paths = optimization_shape.key_paths
    values = []
    key_paths = key_paths or get_optimization_key_paths(config)
    binding_targets = optimization_shape.binding_targets if optimization_shape is not None else ()
    for index, (_, path) in enumerate(key_paths):
        if path == (ANCHOR_GENE_KEY,) or path == [ANCHOR_GENE_KEY]:
            values.append(0 if anchor_id is None else int(anchor_id))
            continue
        target = _optimizer_binding_seed_value(
            config, path, binding_targets[index] if binding_targets else (),
        )
        values.append(target)
    enforced = enforce_bounds(
        [
            # An unbounded fixed ceiling projects to the highest allowed search
            # ceiling when importing a seed into a finite optimizer dimension.
            bound.high
            if value is None and tuple(path[-2:]) == ("entry_cooldown", "max_duration_minutes")
            else value
            for value, bound, (_, path) in zip(values, bounds, key_paths, strict=True)
        ],
        bounds,
        sig_digits,
    )
    if clamp_context:
        adjustments = clamp_collector if clamp_collector is not None else {}
        for original, adjusted, bound, key_path in zip(values, enforced, bounds, key_paths):
            bound_key, path = key_path
            if path == (ANCHOR_GENE_KEY,) or path == [ANCHOR_GENE_KEY]:
                continue
            _record_seed_bounds_adjustment(
                source=source,
                bound_key=bound_key,
                path=path,
                original=original,
                adjusted=adjusted,
                bound=bound,
                context=clamp_context,
                collector=adjustments,
            )
        if clamp_collector is None:
            _flush_seed_bounds_adjustments(adjustments)
    return enforced


def _optimizer_binding_seed_value(config, path, targets=()):
    """A shared coordinate can represent only one effective anchor/seed value."""
    values = [_get_path_value(config, target) for target in targets] if targets else [_get_path_value(config, path)]
    if any(value != values[0] for value in values[1:]):
        raise ValueError(
            f"starting config has different effective values for shared coordinate {'.'.join(path)}; "
            "declare explicit side bounds to tune those values independently"
        )
    return values[0]


def _optimizer_anchor_id(config: dict) -> int | None:
    anchor_meta = config.get("_optimizer_anchor")
    if not isinstance(anchor_meta, dict):
        anchor_meta = config.get("optimizer_anchor")
    if not isinstance(anchor_meta, dict):
        return None
    anchor_id = anchor_meta.get("id")
    if isinstance(anchor_id, bool) or not isinstance(anchor_id, int):
        return None
    return anchor_id


def _canonicalize_optimizer_individual(
    individual,
    template: dict,
    bounds,
    sig_digits,
    key_paths,
    overrides_list,
):
    # Repair finite excursions before the strict binding write. Leave valid
    # raw values unsnapped until the existing post-transform canonicalization;
    # the anchor selector is not a numeric strategy coordinate.
    offset = 1 if get_anchor_plan(template) is not None else 0
    for index in range(offset, min(len(individual), len(bounds))):
        value = individual[index]
        if (not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value)):
            bound = bounds[index]
            if value < bound.low or value > bound.high:
                individual[index] = max(bound.low, min(bound.high, value))
    config = individual_to_config(
        individual,
        optimizer_overrides,
        overrides_list,
        template,
        key_paths=key_paths,
    )
    canonical = config_to_individual(
        config,
        bounds,
        sig_digits,
        key_paths=key_paths,
        anchor_id=_optimizer_anchor_id(config),
    )
    if len(individual) == len(canonical) and all(
        float(current) == float(new) for current, new in zip(individual, canonical)
    ):
        return config
    individual[:] = canonical
    return individual_to_config(
        individual,
        optimizer_overrides,
        overrides_list,
        template,
        key_paths=key_paths,
    )


def validate_array(arr, name, allow_nan=True):
    # NumPy masks can otherwise be as large as the entire candle history.
    any_nan, any_inf, all_nan = False, False, True
    values = np.asarray(arr)
    for chunk in np.nditer(values, flags=["external_loop", "buffered", "zerosize_ok"],
                           op_flags=["readonly"], buffersize=max(1, 8 * 2**20 // values.dtype.itemsize)):
        nan = np.isnan(chunk)
        any_nan |= bool(nan.any())
        all_nan &= bool(nan.all())
        any_inf |= bool(np.isinf(chunk).any())
    if not allow_nan and any_nan:
        raise ValueError(f"{name} contains NaN values")
    if any_inf:
        raise ValueError(f"{name} contains inf values")
    if allow_nan and all_nan:
        raise ValueError(f"{name} is entirely NaN")


class Evaluator:
    def __init__(
        self,
        hlcvs_specs,
        btc_usd_specs,
        msss,
        config,
        seen_hashes=None,
        duplicate_counter=None,
        timestamps=None,
        shared_array_manager: SharedArrayManager | None = None,
    ):
        logging.debug("Initializing Evaluator...")
        self.hlcvs_specs = hlcvs_specs
        self.btc_usd_specs = btc_usd_specs
        self.msss = msss
        self.timestamps = timestamps or {}
        self.exchanges = list(hlcvs_specs.keys())
        self.shared_array_manager = shared_array_manager
        self.shared_hlcvs_np = {}
        self.shared_btc_np = {}
        self._attachments = {"hlcvs": {}, "btc": {}}

        for exchange in self.exchanges:
            logging.debug("Preparing cached parameters for %s...", exchange)
            if self.shared_array_manager is not None:
                self.shared_hlcvs_np[exchange] = self.shared_array_manager.view(
                    self.hlcvs_specs[exchange]
                )
                btc_spec = self.btc_usd_specs.get(exchange)
                if btc_spec is not None:
                    self.shared_btc_np[exchange] = self.shared_array_manager.view(
                        btc_spec
                    )

        self.selection_specs = {}
        if config["backtest"].get("organillo_csv") is not None and shared_array_manager is not None:
            from organillo import share_selection
            for exchange in self.exchanges:
                self.selection_specs[exchange] = share_selection(config,
                    config["backtest"]["coins"][exchange], self.timestamps[exchange], shared_array_manager)
        self.config = config
        logging.debug("Evaluator initialization complete.")
        logging.info("Evaluator ready | exchanges=%d", len(self.exchanges))
        self.seen_hashes = seen_hashes if seen_hashes is not None else {}
        self.duplicate_counter = (
            duplicate_counter if duplicate_counter is not None else {"count": 0}
        )
        self.optimization_shape = build_optimization_shape(self.config)
        self.bounds = list(self.optimization_shape.bounds)
        self.key_paths = list(self.optimization_shape.key_paths)
        self.sig_digits = self.optimization_shape.sig_digits
        self.use_duplicate_guard = True
        self.scoring_specs = extract_objective_specs(self.config)
        self.scoring_weights = default_scoring_weights()

        self.build_limit_checks()
        validate_core_metric_requests(self.config, [spec.metric for spec in self.scoring_specs] + [check["metric"] for check in self.limit_checks])

    def prepared_selection(self, exchange):
        specs = self.selection_specs.get(exchange)
        if specs is None:
            return None
        from organillo import borrow_selection
        return borrow_selection(specs, self._attachments.setdefault("organillo", {}))

    def prefilter_payload(self, individual, configs, *, suite=False, markets_by_scenario=None):
        params = self.config["optimize"].get("prefilter")
        if not prefilter_enabled(params):
            return None
        views = {}
        for label, config in configs.items():
            markets = self.msss if markets_by_scenario is None else markets_by_scenario[label]
            for exchange in markets:
                views.setdefault(label, []).append(
                    prefilter_config_for_exchange(config, markets[exchange], exchange))
        constraint, findings = prefilter_candidate(views, params)
        if constraint == 0.0:
            return None
        payload = build_prefilter_payload(self, individual, constraint, findings, suite=suite,
                                          scenario_labels=tuple(configs) if suite else ())
        _set_candidate_metrics(individual, payload["metrics"])
        if self.use_duplicate_guard:
            self.seen_hashes[calc_hash(individual)] = (payload["fitness"], constraint)
        return payload

    def _ensure_attached(self, exchange: str) -> None:
        if exchange not in self.shared_hlcvs_np:
            spec = self.hlcvs_specs[exchange]
            attachment = attach_shared_array(spec)
            self._attachments["hlcvs"][exchange] = attachment
            self.shared_hlcvs_np[exchange] = attachment.array
        if exchange not in self.shared_btc_np:
            btc_spec = self.btc_usd_specs.get(exchange)
            if btc_spec is not None:
                attachment = attach_shared_array(btc_spec)
                self._attachments["btc"][exchange] = attachment
                self.shared_btc_np[exchange] = attachment.array

    def perturb_step_digits(self, individual, keep_value_probability=0.5):
        perturbed = []
        for i, val in enumerate(individual):
            # Preserve the existing probability of retaining this parameter unchanged.
            if np.random.random() < keep_value_probability:
                perturbed.append(val)
                continue
            bound = self.bounds[i]
            if bound.high == bound.low:
                perturbed.append(val)
                continue

            # For stepped parameters, move by the defined step
            if bound.is_stepped:
                step = bound.step
            elif val != 0.0:
                exponent = math.floor(math.log10(abs(val))) - (self.sig_digits - 1)
                step = 10**exponent
            else:
                step = (bound.high - bound.low) * 10 ** -(self.sig_digits - 1)

            direction = np.random.choice([-1.0, 1.0])
            new_val = val + step * direction
            # For stepped params, don't round_dynamic; quantization will happen in enforce_bounds
            if bound.is_stepped:
                perturbed.append(new_val)
            else:
                perturbed.append(pbr.round_dynamic(new_val, self.sig_digits))

        return perturbed

    def perturb_relative_fraction(self, individual, magnitude_fraction=0.01):
        perturbed = []
        for i, val in enumerate(individual):
            bound = self.bounds[i]
            if bound.high == bound.low:
                perturbed.append(val)
                continue
            new_val = val * (
                1 + np.random.uniform(-magnitude_fraction, magnitude_fraction)
            )
            # For stepped params, don't round_dynamic; quantization will happen in enforce_bounds
            if bound.is_stepped:
                perturbed.append(new_val)
            else:
                perturbed.append(pbr.round_dynamic(new_val, self.sig_digits))
        return perturbed

    def perturb_random_subset(self, individual, frac=0.2):
        perturbed = list(individual)
        n = len(individual)
        indices = np.random.choice(n, max(1, int(frac * n)), replace=False)
        for i in indices:
            bound = self.bounds[i]
            if bound.low != bound.high:
                if bound.is_stepped:
                    # For stepped params, move by +/- step
                    direction = np.random.choice([-1.0, 1.0])
                    perturbed[i] = individual[i] + bound.step * direction
                else:
                    delta = (bound.high - bound.low) * 0.01
                    perturbed[i] = individual[i] + delta * np.random.uniform(-1.0, 1.0)
        return perturbed

    def perturb_sample_some(self, individual, frac=0.2):
        perturbed = list(individual)
        n = len(individual)
        indices = np.random.choice(n, max(1, int(frac * n)), replace=False)
        for i in indices:
            bound = self.bounds[i]
            if bound.low != bound.high:
                perturbed[i] = bound.random_on_grid()
        return perturbed

    def perturb_gaussian(self, individual, scale=0.01):
        perturbed = []
        for i, val in enumerate(individual):
            bound = self.bounds[i]
            if bound.high == bound.low:
                perturbed.append(val)
                continue
            if bound.is_stepped:
                # For stepped params, generate gaussian number of steps to move
                max_steps = (bound.high - bound.low) / bound.step
                n_steps = int(np.random.normal(0, scale * max_steps) + 0.5)
                perturbed.append(val + n_steps * bound.step)
            else:
                noise = np.random.normal(0, scale * (bound.high - bound.low))
                perturbed.append(val + noise)
        return perturbed

    def perturb_large_uniform(self, individual):
        perturbed = []
        for i in range(len(individual)):
            bound = self.bounds[i]
            if bound.low == bound.high:
                perturbed.append(bound.low)
            else:
                perturbed.append(bound.random_on_grid())
        return perturbed

    def evaluate(self, individual, overrides_list):
        individual[:] = enforce_bounds(individual, self.bounds, self.sig_digits)
        config = _canonicalize_optimizer_individual(
            individual,
            self.config,
            self.bounds,
            self.sig_digits,
            self.key_paths,
            overrides_list,
        )
        from config.hsl import validate_optimizer_metrics

        validate_optimizer_metrics(
            config,
            [
                *(spec.metric for spec in self.scoring_specs),
                *(check["metric"] for check in self.limit_checks),
            ],
            markets_by_exchange=self.msss,
        )
        individual_hash = calc_hash(individual)
        if self.use_duplicate_guard:
            if individual_hash in self.seen_hashes:
                existing_entry = self.seen_hashes[individual_hash]
                existing_score = None
                existing_penalty = 0.0
                if existing_entry is not None:
                    existing_score, existing_penalty = existing_entry
                self.duplicate_counter["total"] += 1
                perturbation_funcs = [
                    self.perturb_relative_fraction,
                    self.perturb_step_digits,
                    self.perturb_gaussian,
                    self.perturb_random_subset,
                    self.perturb_sample_some,
                    self.perturb_large_uniform,
                ]
                for perturb_fn in perturbation_funcs:
                    perturbed = perturb_fn(individual)
                    perturbed = enforce_bounds(perturbed, self.bounds, self.sig_digits)
                    perturbed_config = _canonicalize_optimizer_individual(
                        perturbed,
                        self.config,
                        self.bounds,
                        self.sig_digits,
                        self.key_paths,
                        overrides_list,
                    )
                    new_hash = calc_hash(perturbed)
                    if new_hash not in self.seen_hashes:
                        individual[:] = perturbed
                        self.seen_hashes[new_hash] = None
                        config = perturbed_config
                        self.duplicate_counter["resolved"] += 1
                        break
                else:
                    if existing_score is not None:
                        self.duplicate_counter["reused"] += 1
                        rejected = self.prefilter_payload(individual, {"base": config})
                        if rejected is not None:
                            return rejected
                        return build_evaluation_payload(
                            existing_score,
                            existing_penalty,
                            None,
                            individual,
                        )
            else:
                self.seen_hashes[individual_hash] = None
        rejected = self.prefilter_payload(individual, {"base": config})
        if rejected is not None:
            return rejected
        required_metrics = [
            *(spec.metric for spec in self.scoring_specs),
            *(check["metric"] for check in self.limit_checks),
        ]
        analyses = {}
        liquidated = False
        for exchange in self.exchanges:
            self._ensure_attached(exchange)
            payload = build_backtest_payload(
                self.shared_hlcvs_np[exchange],
                self.msss[exchange],
                config,
                exchange,
                self.shared_btc_np[exchange],
                self.timestamps.get(exchange),
                metrics_only=True,
                metric_requests=sorted({metric_base_name(name) for name in required_metrics}),
                selection=self.prepared_selection(exchange) if self.selection_specs else None,

            )
            try:
                fills, equities_array, analysis = execute_backtest(payload, config)
            except pbr.NoEvaluatedIntervalError as exc:
                error = f"{exc.__class__.__name__}: {exc}"
                logging.debug(
                    "Optimizer candidate invalid due to recoverable backtest failure | hash=%s | exchange=%s | error=%s",
                    individual_hash[:12],
                    exchange,
                    error,
                )
                objectives, total_penalty, metrics_payload = (
                    _build_invalid_candidate_metrics(
                        self.config["optimize"]["scoring"],
                        error,
                        include_stats=True,
                    )
                )
                _set_candidate_metrics(individual, metrics_payload)
                actual_hash = calc_hash(individual)
                self.seen_hashes[actual_hash] = (tuple(objectives), total_penalty)
                return build_evaluation_payload(
                    objectives,
                    total_penalty,
                    metrics_payload,
                    individual,
                )
            analyses[exchange] = analysis
            liquidated = liquidated or _analysis_indicates_liquidation(analysis, config)

            # Explicitly drop large intermediate arrays to keep worker RSS low.
            del fills
            del equities_array
        try:
            validate_required_core_metrics(analyses, required_metrics)
            scenario_metrics = build_scenario_metrics(analyses, required_metrics=required_metrics,
                reducers=_requested_metric_reducers(self.scoring_specs, self.limit_checks))
            aggregate_stats = scenario_metrics.get("stats", {})
            flat_stats = flatten_metric_stats(aggregate_stats)
            objectives, total_penalty, raw_objectives = self.calc_fitness(
                flat_stats, return_raw_objectives=True
            )
        except MetricAggregationError as exc:
            error = f"{exc.__class__.__name__}: {exc}"
            logging.debug(
                "Optimizer candidate invalid due to metric aggregation failure | hash=%s | error=%s",
                individual_hash[:12],
                error,
            )
            objectives, total_penalty, metrics_payload = (
                _build_invalid_candidate_metrics(
                    self.config["optimize"]["scoring"],
                    error,
                    include_stats=True,
                )
            )
            metrics_payload["liquidated"] = liquidated
            _set_candidate_metrics(individual, metrics_payload)
            actual_hash = calc_hash(individual)
            if self.use_duplicate_guard:
                self.seen_hashes[actual_hash] = (tuple(objectives), total_penalty)
            return build_evaluation_payload(
                objectives,
                total_penalty,
                metrics_payload,
                individual,
            )
        metrics_payload = {
            **scenario_metrics,
            "definition_version": CORE_METRIC_DEFINITION_VERSION,
            "objectives": encode_metric_values(raw_objectives),
            "unpenalized_objectives": tuple(
                to_engine_value(spec, raw_objectives[spec.metric])
                for spec in self.scoring_specs
            ),
            "constraint_violation": total_penalty,
            "liquidated": liquidated,
        }
        _set_candidate_metrics(individual, metrics_payload)
        actual_hash = calc_hash(individual)
        if self.use_duplicate_guard:
            self.seen_hashes[actual_hash] = (tuple(objectives), total_penalty)
        return build_evaluation_payload(
            objectives, total_penalty, metrics_payload, individual
        )

    def build_limit_checks(self, reducer_cfg: Dict[str, Any] | None = None):
        limits = self.config["optimize"].get("limits", [])
        self.limit_checks = expand_limit_checks(
            limits,
            self.scoring_weights,
            penalty_weight=1e6,
            objective_index_map=objective_index_map(self.scoring_specs),
            reducer_cfg=reducer_cfg,
        )

    def calc_fitness(
        self,
        analyses_combined,
        *,
        limit_metrics=None,
        scenario_limit_metrics: Mapping[str, Mapping[str, float]] | None = None,
        objective_values: Sequence[float] | None = None,
        return_raw_objectives: bool = False,
    ):
        limit_metrics = analyses_combined if limit_metrics is None else limit_metrics
        if objective_values is not None and len(objective_values) != len(
            self.scoring_specs
        ):
            raise ValueError(
                "optimizer objective value count does not match optimize.scoring: "
                f"{len(objective_values)} != {len(self.scoring_specs)}"
            )
        per_objective_modifier = [0.0] * len(self.scoring_specs)
        global_modifier = 0.0
        for check in self.limit_checks:
            scenario = check.get("scenario")
            check_metrics = limit_metrics
            if scenario is not None:
                if scenario_limit_metrics is None:
                    raise ValueError(
                        f"scenario-specific optimizer limit on {check['metric']!r} "
                        f"requires suite mode (scenario {scenario!r})"
                    )
                check_metrics = scenario_limit_metrics.get(scenario)
                if check_metrics is None:
                    available = ", ".join(sorted(scenario_limit_metrics)) or "<none>"
                    raise ValueError(
                        f"optimizer limit on {check['metric']!r} selects unknown scenario "
                        f"{scenario!r}; available labels: {available}"
                    )
            val = resolve_metric_value(check_metrics, check["metric_key"])
            if val is None:
                basis = (
                    f"scenario {scenario!r}"
                    if scenario is not None
                    else f"suite reducer {check['reducer']!r}"
                )
                raise MetricAggregationError(
                    "missing optimizer limit metric "
                    f"{check['metric_key']!r} for limit on {check['metric']!r} "
                    f"from {basis}; "
                    f"available metrics: {_format_available_metric_keys(check_metrics)}"
                )
            penalty = compute_limit_violation(check, val)
            if not math.isfinite(penalty):
                raise MetricAggregationError("selected limit has an infinite violation")
            if not penalty:
                continue
            targets = check.get("objective_indexes") or []
            if targets:
                for idx in targets:
                    if 0 <= idx < len(per_objective_modifier):
                        per_objective_modifier[idx] += penalty
            else:
                global_modifier += penalty

        total_penalty = global_modifier + sum(per_objective_modifier)
        if not math.isfinite(total_penalty):
            raise MetricAggregationError("optimizer limit penalty overflow")
        engine_scores = []
        raw_objectives: Dict[str, float] = {}
        for idx, spec in enumerate(self.scoring_specs):
            if objective_values is None:
                val = resolve_metric_value(analyses_combined, metric_stat_key(spec.metric, spec.reducer or "mean"))
            else:
                val = objective_values[idx]

            if val is None:
                raise MetricAggregationError(
                    "missing optimizer scoring metric "
                    f"{spec.metric!r} (expected {spec.metric}_mean); "
                    f"available metrics: {_format_available_metric_keys(analyses_combined)}"
                )
            raw_value = float(val)
            if math.isnan(raw_value):
                raise MetricAggregationError("undefined selected objective")
            raw_objectives[spec.metric] = raw_value
            penalty_total = global_modifier + per_objective_modifier[idx]
            if penalty_total:
                engine_scores.append(penalty_total)
            else:
                engine_scores.append(to_engine_value(spec, raw_value))
        if return_raw_objectives:
            return tuple(engine_scores), total_penalty, raw_objectives
        return tuple(engine_scores), total_penalty

    def __del__(self):
        for attachment_map in self._attachments.values():
            for attachment in attachment_map.values():
                attachment.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("shared_hlcvs_np", None)
        state.pop("shared_btc_np", None)
        state.pop("_attachments", None)
        state.pop("shared_array_manager", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.shared_array_manager = None
        self.shared_hlcvs_np = {}
        self.shared_btc_np = {}
        self._attachments = {"hlcvs": {}, "btc": {}}
        for exchange in self.exchanges:
            self._ensure_attached(exchange)


class SuiteEvaluator:
    def __init__(
        self,
        base_evaluator: Evaluator,
        scenario_contexts: List[ScenarioEvalContext],
        reducer_cfg: Dict[str, Any],
    ) -> None:
        self.base = base_evaluator
        self.contexts = scenario_contexts
        self.reducer_cfg = reducer_cfg
        if base_evaluator.shared_array_manager is not None and any(
            ctx.config["backtest"].get("organillo_csv") is not None for ctx in self.contexts
        ):
            from organillo import share_selection
            for ctx in self.contexts:
                if ctx.config["backtest"].get("organillo_csv") is not None:
                    ctx.selection_specs = {ex: share_selection(ctx.config,
                        ctx.config["backtest"]["coins"][ex], ctx.timestamps[ex],
                        base_evaluator.shared_array_manager) for ex in ctx.exchanges}

        objective_scenario = self.base.config["optimize"].get("objective_scenario")
        self.objective_scenario = (
            str(objective_scenario).strip() if objective_scenario is not None else None
        )
        if not self.objective_scenario:
            self.objective_scenario = None
        labels = [ctx.label for ctx in self.contexts]
        self.objective_bases = [
            resolve_objective_basis(
                spec,
                default_scenario=self.objective_scenario,
                reducer_cfg=self.reducer_cfg,
            )
            for spec in self.base.scoring_specs
        ]
        for spec, basis in zip(self.base.scoring_specs, self.objective_bases):
            if basis.scenario is not None and basis.scenario not in labels:
                raise ValueError(
                    f"scoring objective {spec.metric!r} selects scenario "
                    f"{basis.scenario!r}, which is not present in backtest.scenarios; "
                    f"available labels: {', '.join(labels)}"
                )
        self.base.build_limit_checks(self.reducer_cfg)
        for check in self.base.limit_checks:
            scenario = check.get("scenario")
            if scenario is not None and scenario not in labels:
                raise ValueError(
                    f"optimizer limit on {check['metric']!r} selects scenario "
                    f"{scenario!r}, which is not present in backtest.scenarios; "
                    f"available labels: {', '.join(labels)}"
                )
        # Cache for master dataset attachments (shared across scenarios)
        self._master_attachments: Dict[str, Dict[str, Any]] = {"hlcvs": {}, "btc": {}}
        self._master_arrays: Dict[str, Dict[str, np.ndarray]] = {"hlcvs": {}, "btc": {}}

    def _ensure_master_attachment(
        self, spec, cache_key: str, array_type: str
    ) -> np.ndarray:
        """Attach to master SharedMemory if not already attached."""
        if cache_key not in self._master_arrays[array_type]:
            attachment = attach_shared_array(spec)
            self._master_attachments[array_type][cache_key] = attachment
            self._master_arrays[array_type][cache_key] = attachment.array
        return self._master_arrays[array_type][cache_key]

    def _get_lazy_slice_data(
        self, ctx: ScenarioEvalContext, exchange: str
    ) -> tuple[np.ndarray, np.ndarray | None, list[int] | None]:
        """
        Get data for lazy slicing mode.
        Returns (hlcvs_view, btc_view, coin_indices).

        Only applies TIME slicing here (creates views, O(1) memory).
        Coin subsetting is passed through as active indices for Rust.
        """
        master_spec = ctx.master_hlcvs_specs[exchange]
        master_array = self._ensure_master_attachment(
            master_spec, master_spec.name, "hlcvs"
        )

        time_slice = ctx.time_slice.get(exchange) if ctx.time_slice else None
        coin_indices = (
            ctx.coin_slice_indices.get(exchange) if ctx.coin_slice_indices else None
        )

        # Time slicing creates a VIEW (no copy, O(1) memory)
        if time_slice is not None:
            start_idx, end_idx = time_slice
            hlcvs_view = master_array[start_idx:end_idx]
        else:
            hlcvs_view = master_array

        # BTC slice (time-only slicing creates a view)
        btc_view = None
        master_btc_spec = (
            ctx.master_btc_specs.get(exchange) if ctx.master_btc_specs else None
        )
        if master_btc_spec is not None:
            master_btc = self._ensure_master_attachment(
                master_btc_spec, master_btc_spec.name, "btc"
            )
            if time_slice is not None:
                start_idx, end_idx = time_slice
                btc_view = master_btc[start_idx:end_idx]
            else:
                btc_view = master_btc

        # Return coin_indices so Rust can address the active columns without a Python copy.
        return hlcvs_view, btc_view, coin_indices

    def _uses_lazy_slicing(self, ctx: ScenarioEvalContext, exchange: str) -> bool:
        """Check if context uses lazy slicing for the given exchange."""
        return (
            ctx.master_hlcvs_specs is not None
            and exchange in ctx.master_hlcvs_specs
            and ctx.master_hlcvs_specs[exchange] is not None
        )

    def _ensure_context_attachment(
        self, ctx: ScenarioEvalContext, exchange: str
    ) -> None:
        """Attach to SharedMemory for non-lazy-slicing contexts only."""
        # Skip if using lazy slicing - slices are computed on-demand in evaluate()
        if self._uses_lazy_slicing(ctx, exchange):
            return

        # Original flow: per-scenario SharedMemory
        if exchange not in ctx.shared_hlcvs_np:
            if exchange in ctx.hlcvs_specs and ctx.hlcvs_specs[exchange] is not None:
                attachment = attach_shared_array(ctx.hlcvs_specs[exchange])
                ctx.attachments["hlcvs"][exchange] = attachment
                ctx.shared_hlcvs_np[exchange] = attachment.array
        if exchange not in ctx.shared_btc_np and exchange in ctx.btc_usd_specs:
            if ctx.btc_usd_specs[exchange] is not None:
                attachment = attach_shared_array(ctx.btc_usd_specs[exchange])
                ctx.attachments["btc"][exchange] = attachment
                ctx.shared_btc_np[exchange] = attachment.array

    def get_prepared_context_data(
        self, ctx: ScenarioEvalContext, exchange: str
    ) -> tuple[np.ndarray, np.ndarray | None, list[int] | None]:
        """Return the exact prepared arrays and active coin indices for a scenario."""

        if self._uses_lazy_slicing(ctx, exchange):
            return self._get_lazy_slice_data(ctx, exchange)
        self._ensure_context_attachment(ctx, exchange)
        return (
            ctx.shared_hlcvs_np[exchange],
            ctx.shared_btc_np.get(exchange),
            ctx.coin_indices.get(exchange),
        )

    def build_scenario_candidate_config(
        self, config: Dict[str, Any], ctx: ScenarioEvalContext
    ):
        scenario_config = dict(config)
        scenario_backtest = ctx.config.get("backtest", {})
        backtest_cfg = dict(config.get("backtest", {}))
        backtest_cfg["start_date"] = scenario_backtest["start_date"]
        backtest_cfg["end_date"] = scenario_backtest["end_date"]
        backtest_cfg["coins"] = deepcopy(scenario_backtest.get("coins", {}))
        backtest_cfg["cache_dir"] = deepcopy(scenario_backtest.get("cache_dir", {}))
        scenario_config["backtest"] = backtest_cfg

        scenario_config["bot"] = deepcopy(config["bot"])
        from config.universe import copy_universe_source_policy
        copy_universe_source_policy(scenario_config, ctx.config)
        scenario_config["disable_plotting"] = True

        if ctx.overrides:
            scenario_config = deepcopy(scenario_config)
            _apply_config_overrides(scenario_config, ctx.overrides)
        # A portfolio cap gene varies the cap of each enabled scenario.
        # The scenario's policy stays authoritative for permission and dormant caps.
        from config.inherited_bounds import get_bound_plan
        from config.risk_memory import (LOSS_GATE_CAP_PATH, optimizer_loss_gate_policy,
                                        require_loss_realization_policy)

        plan = get_bound_plan(config)
        if plan is not None and any(binding.authoring_path == LOSS_GATE_CAP_PATH for binding in plan.bindings):
            gate = optimizer_loss_gate_policy(self.base.config, ctx.overrides)
            if gate["enabled"]:
                _, _, candidate_cap = require_loss_realization_policy(config)
                gate[LOSS_GATE_CAP_PATH[-1]] = candidate_cap
            _apply_config_overrides(scenario_config, {".".join(LOSS_GATE_CAP_PATH[:-1]): gate})
        # Context creation already resolved authority and prepared membership.
        # Candidate replay keeps that immutable view without re-reading files.
        from config.universe import materialize_side_universe_sources
        for field in ("approved_coins", "ignored_coins"):
            materialize_side_universe_sources(
                scenario_config, field, require_side_universe_sources(ctx.config, field),
            )
        from optimizer_overrides import (
            apply_coupled_unstuck_ema_spans,
            unstuck_ema_spans_coupled,
        )

        if unstuck_ema_spans_coupled(scenario_config):
            scenario_config = apply_coupled_unstuck_ema_spans(deepcopy(scenario_config))
        from config.bot_inheritance import get_bot_policy
        if get_bot_policy(scenario_config) is not None:
            from config.inherited_bounds import prepare_bound_plan
            # The scenario now owns its final source and frozen membership.
            # Bind that exact context before registry deduplication, without
            # changing the candidate's shared optimizer container.
            scenario_config["optimize"] = dict(scenario_config["optimize"])
            prepare_bound_plan(scenario_config)
        from config.hsl import validate_optimizer_metrics

        validate_optimizer_metrics(
            scenario_config,
            [
                *(
                    spec.metric
                    for spec, basis in zip(
                        self.base.scoring_specs, self.objective_bases
                    )
                    if basis.scenario is None or basis.scenario == ctx.label
                ),
                *(
                    check["metric"]
                    for check in self.base.limit_checks
                    if check.get("scenario") is None or check["scenario"] == ctx.label
                ),
            ],
            markets_by_exchange=ctx.msss,
        )
        return scenario_config

    def _build_scenario_candidate_config(
        self, config: Dict[str, Any], ctx: ScenarioEvalContext
    ):
        """Compatibility wrapper for callers predating the public suite helper."""

        return self.build_scenario_candidate_config(config, ctx)

    def required_metrics_for_scenario(self, label):
        return [
            *(
                spec.metric
                for spec, basis in zip(self.base.scoring_specs, self.objective_bases)
                if basis.scenario is None or basis.scenario == label
            ),
            *(
                check["metric"]
                for check in self.base.limit_checks
                if check.get("scenario") is None or check["scenario"] == label
            ),
        ]

    def score_scenario_results(self, scenario_results, *, stage="full"):
        from metrics_schema import require_metric_definition, encode_metric_values, decode_metric_value
        labels = [row.scenario.label for row in scenario_results]
        expected = {ctx.label for ctx in getattr(self, "contexts", [])}
        if stage not in {"full", "screening"} or len(set(labels)) != len(labels):
            raise MetricAggregationError("invalid scenario evaluation coverage")
        if expected and (set(labels) - expected or (stage == "full" and set(labels) != expected)):
            raise MetricAggregationError("missing required scenario observations")
        scenario_flat = {}
        for result in scenario_results:
            require_metric_definition(result.metrics)
            flat = flatten_metric_stats(result.metrics.get("stats", {}))
            for name in self.required_metrics_for_scenario(result.scenario.label):
                if resolve_metric_value(flat, metric_stat_key(name)) is None:
                    raise MetricAggregationError(f"missing selected metric {name!r}")
            scenario_flat[result.scenario.label] = flat
        requested, required = {}, set()
        for spec, basis in zip(self.base.scoring_specs, self.objective_bases):
            if basis.scenario is None:
                base = metric_base_name(spec.metric)
                requested.setdefault(base, set()).add(metric_stat_key(spec.metric, basis.reducer or "mean")[len(base)+1:])
                required.add(base)
            elif basis.scenario not in scenario_flat:
                raise MetricAggregationError(f"missing objective scenario {basis.scenario!r}")
        for check in self.base.limit_checks:
            if check.get("scenario") is None:
                base = metric_base_name(check["metric"])
                requested.setdefault(base, set()).add(check["metric_key"][len(base)+1:])
                required.add(base)
            elif check["scenario"] not in scenario_flat:
                raise MetricAggregationError(f"missing limit scenario {check['scenario']!r}")
        summary = reduce_metrics(scenario_results, self.reducer_cfg,
                                 requested_reducers=requested, required_metrics=required) if required else {"stats": {}, "aggregated": {}}
        flat = flatten_metric_stats(summary["stats"])
        values = []
        for spec, basis in zip(self.base.scoring_specs, self.objective_bases):
            source = scenario_flat[basis.scenario] if basis.scenario is not None else flat
            key = metric_stat_key(spec.metric, "mean" if basis.scenario is not None else basis.reducer or "mean")
            value = resolve_metric_value(source, key)
            if value is None:
                raise MetricAggregationError(f"missing objective metric {key!r}")
            values.append(value)
        objectives, penalty = self.base.calc_fitness(flat, limit_metrics=flat,
            scenario_limit_metrics=scenario_flat, objective_values=values)
        return {"definition_version": CORE_METRIC_DEFINITION_VERSION,
                "objectives": tuple(objectives),
                "raw_objectives": encode_metric_values({spec.metric: value for spec, value in zip(self.base.scoring_specs, values)}),
                "unpenalized_objectives": tuple(to_engine_value(spec, value) for spec, value in zip(self.base.scoring_specs, values)),
                "constraint_violation": penalty,
                "suite_metrics": build_suite_metrics_payload(scenario_results, summary),
                "reduce_metrics_ms": 0.0, "fitness_payload_ms": 0.0}

    def evaluate(self, individual, overrides_list):
        profile_enabled = _optimize_profile_enabled()
        timings: Dict[str, float] | None = {} if profile_enabled else None
        profile_total_start = _profile_start(profile_enabled)
        individual[:] = enforce_bounds(
            individual, self.base.bounds, self.base.sig_digits
        )
        config = _canonicalize_optimizer_individual(
            individual,
            self.base.config,
            self.base.bounds,
            self.base.sig_digits,
            self.base.key_paths,
            overrides_list,
        )
        individual_hash = calc_hash(individual)
        seen_hashes = self.base.seen_hashes
        duplicate_counter = self.base.duplicate_counter

        if self.base.use_duplicate_guard:
            if individual_hash in seen_hashes:
                existing_entry = seen_hashes[individual_hash]
                existing_score = None
                existing_penalty = 0.0
                if existing_entry is not None:
                    existing_score, existing_penalty = existing_entry
                duplicate_counter["total"] += 1
                perturbation_funcs = [
                    self.base.perturb_relative_fraction,
                    self.base.perturb_step_digits,
                    self.base.perturb_gaussian,
                    self.base.perturb_random_subset,
                    self.base.perturb_sample_some,
                    self.base.perturb_large_uniform,
                ]
                for perturb_fn in perturbation_funcs:
                    perturbed = perturb_fn(individual)
                    perturbed = enforce_bounds(
                        perturbed, self.base.bounds, self.base.sig_digits
                    )
                    perturbed_config = _canonicalize_optimizer_individual(
                        perturbed,
                        self.base.config,
                        self.base.bounds,
                        self.base.sig_digits,
                        self.base.key_paths,
                        overrides_list,
                    )
                    new_hash = calc_hash(perturbed)
                    if new_hash not in seen_hashes:
                        individual[:] = perturbed
                        seen_hashes[new_hash] = None
                        config = perturbed_config
                        duplicate_counter["resolved"] += 1
                        break
                else:
                    if existing_score is not None:
                        duplicate_counter["reused"] += 1
                        if prefilter_enabled(self.base.config["optimize"].get("prefilter")):
                            configs = {ctx.label: self.build_scenario_candidate_config(config, ctx)
                                       for ctx in self.contexts}
                            rejected = self.base.prefilter_payload(individual, configs, suite=True,
                                markets_by_scenario={ctx.label: ctx.msss for ctx in self.contexts})
                            if rejected is not None:
                                return rejected
                        return build_evaluation_payload(
                            existing_score,
                            existing_penalty,
                            None,
                            individual,
                        )
            else:
                seen_hashes[individual_hash] = None

        if prefilter_enabled(self.base.config["optimize"].get("prefilter")):
            configs = {ctx.label: self.build_scenario_candidate_config(config, ctx)
                       for ctx in self.contexts}
            rejected = self.base.prefilter_payload(individual, configs, suite=True,
                markets_by_scenario={ctx.label: ctx.msss for ctx in self.contexts})
            if rejected is not None:
                return rejected
        scenario_results: List[ScenarioResult] = []
        liquidated = False

        from tools.iterative_backtester import combine_analyses as combine

        for ctx in self.contexts:
            phase_start = _profile_start(profile_enabled)
            scenario_config = self.build_scenario_candidate_config(config, ctx)
            _profile_add(timings, "scenario_config_ms", phase_start)
            logging.debug(
                "Optimizer scenario %s | start=%s end=%s coins=%s",
                ctx.label,
                scenario_config["backtest"].get("start_date"),
                scenario_config["backtest"].get("end_date"),
                list(scenario_config["backtest"]["coins"].keys()),
            )
            phase_start = _profile_start(profile_enabled)
            runtime_config = compile_runtime_config(
                scenario_config,
                runtime="backtest",
                record_step=False,
            )
            execution_settings = get_backtest_execution_settings(
                runtime_config,
                is_runtime_compiled=True,
            )
            _profile_add(timings, "runtime_compile_ms", phase_start)

            analyses = {}
            for exchange in ctx.exchanges:
                hlcvs_data, btc_data, coin_indices = self.get_prepared_context_data(
                    ctx, exchange
                )

                phase_start = _profile_start(profile_enabled)
                selection = None
                if (getattr(ctx, "selection_specs", None) or {}).get(exchange) is not None:
                    from organillo import borrow_selection
                    selection = borrow_selection(ctx.selection_specs[exchange],
                        ctx.attachments.setdefault("organillo", {}))
                payload = build_backtest_payload(
                    hlcvs_data,
                    ctx.msss[exchange],
                    scenario_config,
                    exchange,
                    btc_data,
                    ctx.timestamps.get(exchange),
                    coin_indices=coin_indices,
                    metrics_only=True,
                    metric_requests=sorted({metric_base_name(name) for name in self.required_metrics_for_scenario(ctx.label)}),
                    selection=selection,

                    runtime_config=runtime_config,
                    execution_settings=execution_settings,
                )
                _profile_add(timings, "payload_build_ms", phase_start)
                try:
                    phase_start = _profile_start(profile_enabled)
                    fills, equities_array, analysis = execute_backtest(
                        payload, scenario_config
                    )
                    _profile_add(timings, "rust_backtest_ms", phase_start)
                    if timings is not None and isinstance(
                        getattr(payload, "rust_profile", None), dict
                    ):
                        for key, value in payload.rust_profile.items():
                            if not isinstance(key, str) or not key.startswith("rust_"):
                                continue
                            try:
                                timings[key] = timings.get(key, 0.0) + float(value)
                            except (TypeError, ValueError):
                                continue
                except pbr.NoEvaluatedIntervalError as exc:
                    error = f"{exc.__class__.__name__}: {exc}"
                    logging.debug(
                        "Optimizer suite candidate invalid due to recoverable backtest failure | label=%s | exchange=%s | error=%s",
                        ctx.label,
                        exchange,
                        error,
                    )
                    objectives, total_penalty, metrics_payload = (
                        _build_invalid_candidate_metrics(
                            self.base.config["optimize"]["scoring"],
                            error,
                            include_stats=False,
                            include_suite_metrics=True,
                        )
                    )
                    _set_candidate_metrics(individual, metrics_payload)
                    actual_hash = calc_hash(individual)
                    self.base.seen_hashes[actual_hash] = (
                        tuple(objectives),
                        total_penalty,
                    )
                    return build_evaluation_payload(
                        objectives,
                        total_penalty,
                        metrics_payload,
                        individual,
                    )
                analyses[exchange] = analysis
                liquidated = liquidated or _analysis_indicates_liquidation(
                    analysis, scenario_config
                )

                # Free backtest results to allow memory reuse
                del fills
                del equities_array
                del payload

            phase_start = _profile_start(profile_enabled)
            try:
                validate_required_core_metrics(
                    analyses, self.required_metrics_for_scenario(ctx.label)
                )
                combined_metrics = build_scenario_metrics(analyses,
                    required_metrics=self.required_metrics_for_scenario(ctx.label),
                    reducers=_requested_metric_reducers(self.base.scoring_specs, self.base.limit_checks, suite=True))
            except MetricAggregationError as exc:
                error = f"{exc.__class__.__name__}: {exc}"
                logging.debug(
                    "Optimizer suite candidate invalid due to metric aggregation failure | label=%s | error=%s",
                    ctx.label,
                    error,
                )
                objectives, total_penalty, metrics_payload = (
                    _build_invalid_candidate_metrics(
                        self.base.config["optimize"]["scoring"],
                        error,
                        include_stats=False,
                        include_suite_metrics=True,
                    )
                )
                metrics_payload["liquidated"] = liquidated
                _set_candidate_metrics(individual, metrics_payload)
                actual_hash = calc_hash(individual)
                self.base.seen_hashes[actual_hash] = (tuple(objectives), total_penalty)
                return build_evaluation_payload(
                    objectives,
                    total_penalty,
                    metrics_payload,
                    individual,
                )
            _profile_add(timings, "combine_metrics_ms", phase_start)
            scenario_results.append(
                ScenarioResult(
                    scenario=SuiteScenario(
                        label=ctx.label,
                        start_date=None,
                        end_date=None,
                        coins=None,
                        ignored_coins=None,
                    ),
                    per_exchange={},
                    metrics=combined_metrics,
                    elapsed_seconds=0.0,
                    output_path=None,
                )
            )

        try:
            suite_fitness = self.score_scenario_results(scenario_results)
        except MetricAggregationError as error:
            objectives, penalty, metrics = _build_invalid_candidate_metrics(self.base.config["optimize"]["scoring"], str(error), include_stats=False, include_suite_metrics=True)
            metrics["liquidated"] = liquidated
            _set_candidate_metrics(individual, metrics)
            return build_evaluation_payload(objectives, penalty, metrics, individual)
        objectives = suite_fitness["objectives"]
        total_penalty = suite_fitness["constraint_violation"]
        suite_payload = suite_fitness["suite_metrics"]
        if timings is not None:
            timings["reduce_metrics_ms"] = suite_fitness["reduce_metrics_ms"]
            timings["fitness_payload_ms"] = suite_fitness["fitness_payload_ms"]
        objectives_map = suite_fitness["raw_objectives"]

        metrics_payload = {
            "definition_version": CORE_METRIC_DEFINITION_VERSION,
            "objectives": objectives_map,
            "unpenalized_objectives": suite_fitness["unpenalized_objectives"],
            "suite_metrics": suite_payload,
            "constraint_violation": total_penalty,
            "liquidated": liquidated,
        }
        if self.objective_scenario is not None:
            metrics_payload["objective_scenario"] = self.objective_scenario
        if timings is not None:
            timings["total_ms"] = (time.perf_counter() - profile_total_start) * 1000.0
            profile_payload = {
                key: round(value, 3) for key, value in sorted(timings.items())
            }
            profile_payload["scenarios"] = len(self.contexts)
            profile_payload["exchange_evals"] = sum(
                len(ctx.exchanges) for ctx in self.contexts
            )
            metrics_payload["profile"] = profile_payload
            rust_detail = " ".join(
                f"{key}={profile_payload[key]:.3f}"
                for key in sorted(profile_payload)
                if key.startswith("rust_") and key != "rust_backtest_ms"
            )
            logging.info(
                "[opt-profile] suite_eval total_ms=%.3f scenario_config_ms=%.3f runtime_compile_ms=%.3f payload_build_ms=%.3f rust_backtest_ms=%.3f combine_metrics_ms=%.3f reduce_metrics_ms=%.3f fitness_payload_ms=%.3f scenarios=%d exchange_evals=%d rust_detail=%s",
                profile_payload.get("total_ms", 0.0),
                profile_payload.get("scenario_config_ms", 0.0),
                profile_payload.get("runtime_compile_ms", 0.0),
                profile_payload.get("payload_build_ms", 0.0),
                profile_payload.get("rust_backtest_ms", 0.0),
                profile_payload.get("combine_metrics_ms", 0.0),
                profile_payload.get("reduce_metrics_ms", 0.0),
                profile_payload.get("fitness_payload_ms", 0.0),
                profile_payload["scenarios"],
                profile_payload["exchange_evals"],
                rust_detail,
            )

        _set_candidate_metrics(individual, metrics_payload)
        actual_hash = calc_hash(individual)
        if self.base.use_duplicate_guard:
            self.base.seen_hashes[actual_hash] = (tuple(objectives), total_penalty)
        return build_evaluation_payload(
            objectives, total_penalty, metrics_payload, individual
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["contexts"] = [
            replace(
                ctx,
                shared_hlcvs_np={},
                shared_btc_np={},
                attachments={"hlcvs": {}, "btc": {}},
            )
            for ctx in self.contexts
        ]
        state["_master_attachments"] = {"hlcvs": {}, "btc": {}}
        state["_master_arrays"] = {"hlcvs": {}, "btc": {}}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._master_attachments = {"hlcvs": {}, "btc": {}}
        self._master_arrays = {"hlcvs": {}, "btc": {}}

    def __del__(self):
        self.close()

    def close(self):
        for ctx in getattr(self, "contexts", []):
            attachments = getattr(ctx, "attachments", {}) or {}
            for attachment_map in attachments.values():
                for attachment in attachment_map.values():
                    try:
                        attachment.close()
                    except Exception:
                        pass
                attachment_map.clear()
        for attachment_map in getattr(self, "_master_attachments", {}).values():
            for attachment in attachment_map.values():
                try:
                    attachment.close()
                except Exception:
                    pass
            attachment_map.clear()
        for array_map in getattr(self, "_master_arrays", {}).values():
            array_map.clear()


def add_extra_options(parser, *, help_all: bool):
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to an existing optimize_results directory to resume exact optimizer state",
    )
    parser.add_argument(
        "-t",
        "--start",
        type=str,
        required=False,
        dest="starting_configs",
        default=None,
        help=(
            "Start with configs or Pareto artifacts from a JSON file or directory. "
            "With --fine-tune-params, these configs are fixed-param anchors."
        ),
    )
    parser.add_argument(
        "-ft",
        "--fine_tune_params",
        "--fine-tune-params",
        type=str,
        default="",
        dest="fine_tune_params",
        help=(
            "Comma-separated dotted config-path selectors to tune; other parameters are fixed to their current config values"
            if help_all
            else argparse.SUPPRESS
        ),
    )
    parser.add_argument(
        "--polish-bounds-fraction",
        type=float,
        default=None,
        dest="polish_bounds_fraction",
        help=(
            "Narrow each optimize bound around the current bot value by this relative half-width "
            "(0.1 means plus/minus 10 percent), "
            "constrained to the existing bounds; fixed bounds stay fixed"
            if help_all
            else argparse.SUPPRESS
        ),
    )
    parser.add_argument(
        "--polish-bounds-mode",
        choices=("clamp", "override-tunable", "override-all"),
        default="clamp",
        dest="polish_bounds_mode",
        help=(
            "How --polish-bounds-fraction treats existing optimize bounds: clamp keeps current behavior, "
            "override-tunable lets tunable bounds escape the existing bounds, and override-all "
            "also expands fixed bounds"
            if help_all
            else argparse.SUPPRESS
        ),
    )


def add_starting_config_selection_options(parser) -> None:
    parser.add_argument(
        "--filter-starting-configs",
        action="store_true",
        dest="filter_starting_configs",
        help=(
            "Before optimization, filter metric-bearing -t/--start Pareto artifacts using "
            "the final effective optimize limits. Stored metrics are not revalidated."
        ),
    )
    parser.add_argument(
        "--compress-starting-configs",
        type=int,
        default=None,
        metavar="N",
        dest="starting_configs_max",
        help=(
            "Select at most N metric-bearing -t/--start artifacts with the same "
            "anchors-farthest method as pareto-compress."
        ),
    )


def _resolve_cli_limits_override(args, existing_limits=None) -> list[dict] | None:
    raw_limits_payload = getattr(args, "optimize.limits", None)
    raw_limit_entries = list(getattr(args, "limit_entries", []) or [])
    clear_limits = bool(getattr(args, "clear_limits", False))

    if raw_limits_payload is None and not raw_limit_entries and not clear_limits:
        return None

    replacement: list[dict] = []
    if not clear_limits and raw_limits_payload is None and existing_limits is not None:
        replacement.extend(normalize_limit_entries(existing_limits))
    if raw_limits_payload is not None:
        replacement.extend(parse_limit_cli_payload(raw_limits_payload))
    if raw_limit_entries:
        replacement.extend(parse_limit_cli_entries(raw_limit_entries))
    return normalize_limit_entries(replacement)


def _validate_starting_config_selection_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    filter_starting_configs = bool(getattr(args, "filter_starting_configs", False))
    starting_configs_max = getattr(args, "starting_configs_max", None)
    selection_requested = filter_starting_configs or starting_configs_max is not None
    if not selection_requested:
        return
    if not getattr(args, "starting_configs", None):
        parser.error(
            "--filter-starting-configs and --compress-starting-configs require -t/--start"
        )
    if getattr(args, "resume", None):
        parser.error(
            "--filter-starting-configs and --compress-starting-configs cannot be used with --resume"
        )
    if starting_configs_max is not None and int(starting_configs_max) <= 0:
        parser.error("--compress-starting-configs must be a positive integer")


def _flat_optimize_bounds_for_config(config: dict) -> tuple[dict, bool]:
    from config.inherited_bounds import get_bound_plan
    plan = get_bound_plan(config)
    if plan is not None:
        return {binding.key: [binding.bound.low, binding.bound.high,
                              *([] if binding.bound.step is None else [binding.bound.step])]
                for binding in plan.bindings}, False
    bounds = config.get("optimize", {}).get("bounds", {})
    strategy_kind = normalize_strategy_kind(get_optional_config_value(config, 'bot.portfolio.strategy_kind'))
    flat_bounds = flatten_optimize_bounds(bounds, strategy_kind=strategy_kind)
    use_flat_bounds = isinstance(bounds, dict) and any(
        isinstance(key, str) and (key.startswith("long_") or key.startswith("short_"))
        for key in bounds
    )
    return flat_bounds, use_flat_bounds


def _set_optimize_bound(config: dict, bound_key: str, value) -> None:
    from config.inherited_bounds import get_bound_plan, optimize_bounds_source_view, prepare_bound_plan
    plan = get_bound_plan(config)
    if plan is not None:
        binding = next((item for item in plan.bindings if bound_key == item.key or bound_key in item.native_ids), None)
        if binding is None:
            raise KeyError(f"unknown optimizer binding {bound_key}")
        raw = optimize_bounds_source_view(config)["optimize"]["bounds"]
        target = raw
        for part in binding.bound_path[2:-1]:
            target = target.setdefault(part, {})
        target[binding.bound_path[-1]] = deepcopy(value)
        prepare_bound_plan(config, authored_bounds=raw)
        return
    bounds = config.get("optimize", {}).get("bounds", {})
    strategy_kind = normalize_strategy_kind(get_optional_config_value(config, 'bot.portfolio.strategy_kind'))
    _, use_flat_bounds = _flat_optimize_bounds_for_config(config)
    if use_flat_bounds:
        bounds[bound_key] = value
    else:
        set_flat_optimize_bound(bounds, strategy_kind, bound_key, value)


def _get_config_value_at_path(config: dict, path) -> Any:
    current = config
    for part in path:
        if not isinstance(current, dict) or part not in current:
            raise KeyError(path)
        current = current[part]
    return current


def _existing_positive_step(raw_bound) -> Any | None:
    if not isinstance(raw_bound, (list, tuple)) or len(raw_bound) < 3:
        return None
    step = raw_bound[2]
    if step is None:
        return None
    try:
        if float(step) <= 0.0:
            return None
    except (TypeError, ValueError):
        return None
    return step


def _step_supported_by_range(step: Any, low: float, high: float) -> bool:
    try:
        return float(step) <= high - low
    except (TypeError, ValueError):
        return False


def apply_polish_bounds(
    config: dict, half_width_fraction: float, *, bounds_mode: str = "clamp"
) -> None:
    if (
        not isinstance(half_width_fraction, (int, float))
        or not math.isfinite(float(half_width_fraction))
        or float(half_width_fraction) < 0.0
    ):
        raise ValueError(
            "polish bounds fraction must be a finite non-negative number"
        )
    if bounds_mode not in ("clamp", "override-tunable", "override-all"):
        raise ValueError(
            "polish bounds mode must be one of: clamp, override-tunable, override-all"
        )
    half_width_fraction = float(half_width_fraction)
    override_bounds = bounds_mode in ("override-tunable", "override-all")
    expand_fixed_bounds = bounds_mode == "override-all"
    flat_bounds, _ = _flat_optimize_bounds_for_config(config)
    if not flat_bounds:
        logging.info("polish bounds: no optimize bounds to narrow")
        return
    narrowed = 0
    for bound_key, raw_bound in sorted(flat_bounds.items()):
        path = resolve_optimization_bound_path(config, bound_key)
        if path is None:
            raise KeyError(
                f"polish bounds: optimize bound {bound_key!r} does not map to a bot parameter"
            )
        try:
            value = _get_config_value_at_path(config, path)
        except KeyError as exc:
            raise KeyError(
                f"polish bounds: missing current config value for {bound_key!r} at {'.'.join(path)}"
            ) from exc
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"polish bounds: {bound_key!r} must map to a numeric bot value, "
                f"got {type(value).__name__}"
            )
        existing_bound = Bound.from_config(bound_key, raw_bound)
        if existing_bound.low == existing_bound.high and not expand_fixed_bounds:
            continue
        if override_bounds:
            center = float(value)
        else:
            center = max(existing_bound.low, min(existing_bound.high, float(value)))
        low, high = sorted([center * (1.0 - half_width_fraction), center * (1.0 + half_width_fraction)])
        if not override_bounds:
            low = max(existing_bound.low, low)
            high = min(existing_bound.high, high)
        polished_bound = [low, high]
        step = _existing_positive_step(raw_bound)
        if step is not None and _step_supported_by_range(step, low, high):
            polished_bound.append(step)
        _set_optimize_bound(config, bound_key, polished_bound)
        narrowed += 1
    logging.info(
        "polish bounds narrowed %d optimize bounds with half_width_fraction=%s mode=%s",
        narrowed,
        half_width_fraction,
        bounds_mode,
    )


def _format_bound_path_for_log(path) -> str:
    if (
        len(path) >= 5
        and path[0] == "bot"
        and path[1] in ("long", "short")
        and path[2] == "strategy"
    ):
        return ".".join((path[1], *path[4:]))
    if len(path) >= 3 and path[0] == "bot" and path[1] in ("long", "short"):
        return ".".join(path[1:])
    return ".".join(path)


def _format_bound_key_for_log(config: dict, bound_key: str, path=None) -> str:
    resolved_path = (
        path if path is not None else resolve_optimization_bound_path(config, bound_key)
    )
    if resolved_path is None:
        return bound_key
    return _format_bound_path_for_log(resolved_path)


def _resolve_bound_selectors_for_config(
    config: dict, selectors, label: str
) -> set[str]:
    from config.inherited_bounds import get_bound_plan, resolve_plan_selectors
    plan = get_bound_plan(config)
    if plan is not None:
        selected = resolve_plan_selectors(config, selectors)
        for key, path in selected.items():
            logging.info("%s selector binding: %s (%s)", label, key, ".".join(path))
        return set(selected)
    flat_bounds, _ = _flat_optimize_bounds_for_config(config)
    resolved: set[str] = set()
    selectors_sorted = sorted(
        {str(selector).strip() for selector in selectors if str(selector).strip()}
    )
    if not selectors_sorted:
        return resolved
    logging.info("%s selectors:", label)
    for selector in selectors_sorted:
        selector_matches = resolve_bound_selectors(config, [selector], flat_bounds)
        matches = sorted(selector_matches)
        if not matches:
            logging.warning(
                "%s selector matched no optimize bounds: %s", label, selector
            )
            continue
        logging.info("  %s ->", selector)
        for match in sorted(
            matches,
            key=lambda key: _format_bound_key_for_log(
                config, key, selector_matches[key]
            ),
        ):
            logging.info(
                "    %s (%s)",
                _format_bound_key_for_log(config, match, selector_matches[match]),
                ".".join(selector_matches[match]),
            )
        resolved.update(matches)
    return resolved


def _log_bound_set(config: dict, header: str, keys: set[str]) -> None:
    if not keys:
        logging.info("%s: none", header)
        return
    logging.info("%s:", header)
    for key in sorted(keys, key=lambda item: _format_bound_key_for_log(config, item)):
        logging.info("  %s", _format_bound_key_for_log(config, key))


def _resolve_fine_tune_key_sets(
    config: dict,
    fine_tune_params: list[str],
) -> tuple[dict, set[str], set[str], set[str]]:
    flat_bounds, _ = _flat_optimize_bounds_for_config(config)
    fine_tune_set = _resolve_bound_selectors_for_config(
        config,
        fine_tune_params,
        "fine-tune",
    )
    config_fixed_params = _resolve_bound_selectors_for_config(
        config,
        config.get("optimize", {}).get("fixed_params", []) or [],
        "optimize.fixed_params",
    )
    effective_fixed_params = set(config_fixed_params)
    if fine_tune_params:
        effective_fixed_params.update(
            key for key in flat_bounds if key not in fine_tune_set
        )
    return flat_bounds, fine_tune_set, config_fixed_params, effective_fixed_params


def _fix_bound_to_current_value(config: dict, bound_key: str) -> bool:
    path = resolve_optimization_bound_path(config, bound_key)
    if path is None:
        logging.warning(
            "fine-tune bounds: unable to resolve key '%s', skipping", bound_key
        )
        return False
    target = config
    try:
        for part in path:
            target = target[part]
    except (KeyError, TypeError):
        try:
            pside, key = bound_key.split("_", 1)
        except ValueError:
            logging.warning(
                "fine-tune bounds: missing current config value for '%s', leaving bounds unchanged",
                bound_key,
            )
            return False
        target = config
        try:
            for part in ("bot", pside, key):
                target = target[part]
        except (KeyError, TypeError):
            logging.warning(
                "fine-tune bounds: missing current config value for '%s', leaving bounds unchanged",
                bound_key,
            )
            return False
    try:
        value_float = float(target)
        _set_optimize_bound(config, bound_key, [value_float, value_float])
    except (TypeError, ValueError):
        _set_optimize_bound(config, bound_key, [target, target])
    return True


def apply_fine_tune_bounds(
    config: dict,
    fine_tune_params: list[str],
    cli_overridden_bounds: set[str],
) -> None:
    flat_bounds, _ = _flat_optimize_bounds_for_config(config)

    # First, normalize any CLI overrides such that single values mean fixed bounds
    for key in cli_overridden_bounds:
        if key not in flat_bounds:
            continue
        raw_val = flat_bounds[key]
        if isinstance(raw_val, (list, tuple)):
            if len(raw_val) == 1:
                _set_optimize_bound(config, key, [float(raw_val[0]), float(raw_val[0])])
        else:
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            _set_optimize_bound(config, key, [val, val])

    _, fine_tune_set, _, effective_fixed_params = _resolve_fine_tune_key_sets(
        config,
        fine_tune_params,
    )

    if not effective_fixed_params:
        return

    if fine_tune_set:
        _log_bound_set(config, "fine-tune tunable bounds", fine_tune_set)
    _log_bound_set(config, "fixed optimize bounds", effective_fixed_params)

    for key in sorted(effective_fixed_params):
        if key not in flat_bounds:
            continue
        _fix_bound_to_current_value(config, key)
    from optimization.config_adapter import validate_forager_weight_search

    validate_forager_weight_search(config)


def install_anchored_fine_tune_plan(
    config: dict,
    fine_tune_params: list[str],
    starting_configs_path: str,
    *,
    starting_configs_override: Sequence[dict] | None = None,
) -> None:
    flat_bounds, fine_tune_set, config_fixed_params, effective_fixed_params = (
        _resolve_fine_tune_key_sets(config, fine_tune_params)
    )
    tunable_keys = sorted(
        key
        for key in fine_tune_set
        if key in flat_bounds and key not in config_fixed_params
    )
    fixed_keys = sorted(key for key in flat_bounds if key not in tunable_keys)
    if fine_tune_set:
        _log_bound_set(config, "fine-tune tunable bounds", set(tunable_keys))
    _log_bound_set(config, "anchored fixed optimize bounds", set(fixed_keys))
    if effective_fixed_params != set(fixed_keys):
        # Keep this relationship explicit for future selector changes; fixed_params must win over -ft.
        logging.info(
            "anchored fine-tune fixed %d bounds across starting-config anchors",
            len(fixed_keys),
        )

    anchors = []
    base_strategy_kind = normalize_strategy_kind(
        get_optional_config_value(config, 'bot.portfolio.strategy_kind')
    )
    base_key_paths = get_optimization_key_paths(config)
    key_path_by_key = {key: path for key, path in base_key_paths}
    bound_by_key = {
        key: bound
        for (key, _path), bound in zip(
            base_key_paths, extract_bounds_tuple_list_from_config(config)
        )
    }
    from config.inherited_bounds import get_bound_plan
    binding_plan = get_bound_plan(config)
    binding_by_key = {binding.key: binding for binding in binding_plan.bindings} if binding_plan is not None else {}
    sig_digits = config.get("optimize", {}).get("round_to_n_significant_digits", 6)
    clamp_collector = {}
    starting_configs = (
        iter(starting_configs_override)
        if starting_configs_override is not None
        else iter_starting_configs(starting_configs_path)
    )
    for raw_anchor in starting_configs:
        try:
            anchor_cfg = _build_starting_seed_config(raw_anchor)
            anchor_strategy_kind = normalize_strategy_kind(
                get_optional_config_value(anchor_cfg, 'bot.portfolio.strategy_kind')
            )
            if anchor_strategy_kind != base_strategy_kind:
                raise ValueError(
                    "starting config strategy_kind "
                    f"{anchor_strategy_kind!r} does not match base {base_strategy_kind!r}"
                )
            source = (
                raw_anchor.get("_starting_config_source", "<memory>")
                if isinstance(raw_anchor, dict)
                else "<memory>"
            )
            fixed_values = []
            for key in fixed_keys:
                path = key_path_by_key.get(key)
                bound = bound_by_key.get(key)
                if path is None or bound is None:
                    continue
                anchor_path = resolve_optimization_bound_path(anchor_cfg, key) or path
                original = _optimizer_binding_seed_value(
                    anchor_cfg, anchor_path,
                    binding_by_key[key].effective_targets if key in binding_by_key else (),
                )
                adjusted = _clamp_seed_value(original, bound, sig_digits)
                _record_seed_bounds_adjustment(
                    source=source,
                    bound_key=key,
                    path=path,
                    original=original,
                    adjusted=adjusted,
                    bound=bound,
                    context="anchor fixed",
                    collector=clamp_collector,
                )
                fixed_values.append({"key": key, "path": list(path), "value": adjusted})
            anchors.append(
                {
                    "source": source,
                    "seed_bot": deepcopy(anchor_cfg["bot"]),
                    "seed_live": _starting_live_numeric_seed(anchor_cfg.get("live")),
                    "fixed_values": fixed_values,
                }
            )
        except StartingConfigSchemaError:
            raise
        except Exception as exc:
            logging.warning(
                "failed to use starting config as fine-tune anchor: %s", exc
            )
    _flush_seed_bounds_adjustments(clamp_collector)
    if not anchors:
        raise ValueError(
            "anchored fine-tune requires at least one valid starting config from "
            f"{starting_configs_path!r}"
        )
    from optimization.config_adapter import validate_forager_weight_search

    for anchor in anchors:
        effective = deepcopy(config)
        for item in anchor["fixed_values"]:
            target = effective
            for part in item["path"][:-1]:
                target = target[part]
            target[item["path"][-1]] = item["value"]
        validate_forager_weight_search(effective, tunable_keys=set(tunable_keys))
    key_paths = [path for key, path in base_key_paths if key in tunable_keys]
    config[ANCHOR_PLAN_KEY] = {
        "anchors": anchors,
        "fixed_keys": fixed_keys,
        "key_paths": [list(path) for path in key_paths],
        "strategy_kind": base_strategy_kind,
        "tunable_keys": tunable_keys,
    }
    logging.info(
        "Anchored fine-tune enabled | anchors=%d | tunable_bounds=%d | fixed_bounds=%d",
        len(anchors),
        len(tunable_keys),
        len(fixed_keys),
    )


class StartingConfigSchemaError(ValueError):
    """A seed's old risk policy requires explicit migration before extraction."""


def extract_configs(path):
    return list(iter_extract_configs(path))


def iter_extract_configs(path):
    if not os.path.exists(path):
        return
    if path.endswith(".json"):
        try:
            raw = load_hjson_config(path, log_errors=False)
            if (
                os.path.basename(path) == "index.json"
                and isinstance(raw, dict)
                and raw.get("tool") == "passivbot tool merge-paretos"
                and isinstance(raw.get("files"), list)
                and {"bot", "config", "config_version"}.isdisjoint(raw)
            ):
                return
            yield _extract_starting_config(raw, source=path)
        except StartingConfigSchemaError:
            raise
        except Exception as e:
            logging.warning(
                f"failed to extract bot config from starting config {path}: {e}"
            )
        return
    if path.endswith("_pareto.txt"):
        with open(path) as f:
            for line in f:
                try:
                    cfg = json.loads(line)
                    yield _extract_starting_config(cfg, source=path)
                except StartingConfigSchemaError:
                    raise
                except Exception as e:
                    logging.warning(
                        f"failed to extract bot config from starting config {path}: {e}"
                    )


def _format_starting_seed_bot(bot, live=None):
    """Normalize numeric seed parameters without inheriting HSL activation policy.

    Fresh searches evaluate every seed under the main config's current policy;
    seed enablement and old fitness are never runtime authority.
    """
    from config.authored import validate_authored_config
    from config.bot_inheritance import get_side_field_catalog, resolve_bot_policy
    from config.migrations.v9 import reject_retired_v9_fields
    from config.schema import get_expanded_config_prototype

    bot = deepcopy(bot)
    source_bot = deepcopy(bot)
    live = deepcopy(live) if isinstance(live, dict) else {}
    template = get_template_config()
    try:
        reject_retired_v9_fields({"bot": bot, "live": live})
        validate_authored_config({"bot": bot, "live": live}, template)
    except (ValueError, TypeError) as exc:
        raise StartingConfigSchemaError(str(exc)) from exc
    # Current finite numeric suggestions are clamped against the main search
    # bounds later. Bot-layout normalization must not validate them as a live
    # runtime policy first, or replace an invalid suggestion with a default.
    for field in _starting_live_numeric_seed(live):
        live[field] = deepcopy(template["live"][field])
    defaults = get_expanded_config_prototype()["bot"]["long"]["risk"]["hsl"]
    numeric_fields = (
        "drawdown_threshold_fraction", "memory_ema_span_minutes",
        "drawdown_fraction_ema_span_minutes", "cooldown_after_red_minutes",
    )
    numeric_seeds = {}

    def remember(block, fields, path):
        for key in fields:
            if key not in block:
                continue
            value = block[key]
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"invalid risk optimizer seed value: {'.'.join((*path, key))}") from exc
            if isinstance(value, bool) or not math.isfinite(number):
                raise ValueError(f"non-finite or non-numeric risk optimizer seed value: {'.'.join((*path, key))}")
            numeric_seeds[(*path, key)] = number

    for scope, path in (
        ("global", ("global", "risk", "hsl")),
        ("long", ("long", "risk", "hsl")),
        ("short", ("short", "risk", "hsl")),
        ("portfolio", ("portfolio", "risk", "hsl")),
    ):
        parent = bot
        for key in path[:-1]:
            parent = parent.get(key, {})
        block = parent.get(path[-1])
        if not isinstance(block, dict) or (scope == "portfolio" and str(block.get("scope")).strip().lower() != "portfolio"):
            continue
        remember(block, numeric_fields, path)
        # Runtime policy belongs to the main search; only finite numeric
        # suggestions survive here for later normal bounds clamping.
        block.clear()
        block.update(deepcopy(defaults), enabled=False)
        if scope == "portfolio":
            block["scope"] = "portfolio"
    from config.risk_memory import LOSS_GATE_CAP_PATH, LOSS_REALIZATION_PATH

    path = LOSS_REALIZATION_PATH[1:]
    policy = bot.get("portfolio", {}).get("risk", {}).get("loss_realization", {})
    remember(policy, ("memory_ema_span_minutes",), path)
    remember(policy.get("loss_gate", {}), (LOSS_GATE_CAP_PATH[-1],), (*path, "loss_gate"))
    if policy:
        policy.clear()
        policy.update(deepcopy(template["bot"]["portfolio"]["risk"]["loss_realization"]))
    effective = resolve_bot_policy(bot, get_side_field_catalog()).effective_view()
    formatted = format_bot_config(effective, live_cfg=live, verbose=False, warn_deprecations=False)
    for path, value in numeric_seeds.items():
        block = formatted
        for key in path[:-1]:
            block = block.setdefault(key, {})
        block[path[-1]] = value
        if path[0] == "global":
            from config.shared_bot import get_grouped_path

            for side in ("long", "short"):
                if get_grouped_path(source_bot.get(side, {}), path[1:]) is None:
                    get_grouped_path(formatted[side], path[1:-1])[path[-1]] = value
    return formatted


def _starting_live_numeric_seed(live):
    """Keep declared live optimizer genes without importing runtime policy."""
    from config.param_paths import OPTIMIZABLE_BOT_KEY_PATHS

    if not isinstance(live, dict):
        return {}
    result = {}
    for path in set(OPTIMIZABLE_BOT_KEY_PATHS.values()):
        if len(path) != 2 or path[0] != "live" or path[1] not in live:
            continue
        value = live[path[1]]
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"invalid live optimizer seed value: live.{path[1]}") from exc
        if isinstance(value, bool) or not math.isfinite(number):
            raise ValueError(f"non-finite or non-numeric live optimizer seed value: live.{path[1]}")
        result[path[1]] = number
    return result


def _extract_starting_config(raw_config, *, source: str = "<memory>"):
    if not isinstance(raw_config, dict):
        raise TypeError(f"expected dict, got {type(raw_config).__name__}")
    current = extract_result_config(raw_config, allow_unmarked_wrapper=True)
    bot_cfg = current.get("bot")
    if not isinstance(bot_cfg, dict):
        raise KeyError("missing bot config")
    from config.migrations.v9 import require_v9_runtime_config

    try:
        require_v9_runtime_config(current)
    except ValueError as exc:
        raise StartingConfigSchemaError(f"starting config {source}: {exc}") from exc
    extracted = {"config_version": current["config_version"],
                 "bot": _format_starting_seed_bot(bot_cfg, current.get("live"))}
    live_cfg = current.get("live")
    if isinstance(live_cfg, dict):
        numeric_live = _starting_live_numeric_seed(live_cfg)
        if numeric_live:
            extracted["live"] = numeric_live
    optimize_cfg = current.get("optimize")
    if isinstance(optimize_cfg, dict) and isinstance(optimize_cfg.get("bounds"), dict):
        extracted["optimize"] = {"bounds": deepcopy(optimize_cfg["bounds"])}
    record_source = source or "<memory>"
    extracted["_starting_config_source"] = record_source
    return extracted


def _build_starting_seed_config(cfg):
    if not isinstance(cfg, dict):
        raise TypeError(f"expected dict, got {type(cfg).__name__}")
    if all(
        pside in cfg and isinstance(cfg.get(pside), dict) for pside in ("long", "short")
    ):
        extracted = {
            "bot": _format_starting_seed_bot(cfg)
        }
    elif "bot" in cfg and isinstance(cfg.get("bot"), dict):
        if "config_version" in cfg:
            from config.migrations.v9 import require_v9_runtime_config

            try:
                require_v9_runtime_config(cfg)
            except ValueError as exc:
                raise StartingConfigSchemaError(str(exc)) from exc
        else:
            # In-memory numeric suggestions have no runtime schema authority;
            # removed v8 policy must still pass through explicit migration.
            from config.migrations.v9 import reject_retired_v9_fields

            try:
                reject_retired_v9_fields(cfg)
            except ValueError as exc:
                raise StartingConfigSchemaError(str(exc)) from exc
        extracted = {**cfg, "bot": _format_starting_seed_bot(cfg["bot"], cfg.get("live"))}
    else:
        extracted = _extract_starting_config(cfg)
    from config.schema import get_expanded_config_prototype

    seed = get_expanded_config_prototype()
    seed["bot"] = deep_updated(seed["bot"], deepcopy(extracted["bot"]))
    if isinstance(extracted.get("live"), dict):
        seed["live"] = deep_updated(seed["live"], deepcopy(extracted["live"]))
    optimize_cfg = extracted.get("optimize")
    if isinstance(optimize_cfg, dict) and isinstance(optimize_cfg.get("bounds"), dict):
        seed["optimize"]["bounds"] = deep_updated(
            seed["optimize"]["bounds"], deepcopy(optimize_cfg["bounds"])
        )
    return seed


def get_starting_configs(starting_configs: str):
    return list(iter_starting_configs(starting_configs))


def iter_starting_configs(starting_configs: str):
    if starting_configs is None:
        return
    if os.path.isdir(starting_configs):
        with os.scandir(starting_configs) as entries:
            for entry in sorted(entries, key=lambda item: item.name):
                yield from iter_starting_configs(entry.path)
        return
    yield from iter_extract_configs(starting_configs)


def preselect_starting_configs(
    starting_configs_path: str,
    config: Mapping[str, Any],
    *,
    filter_by_limits: bool,
    max_count: int | None,
    reducer_cfg: Mapping[str, Any] | None,
    scenario_labels: Sequence[str] | None = None,
) -> list[dict]:
    optimize_cfg = config.get("optimize")
    limits = optimize_cfg.get("limits", []) if isinstance(optimize_cfg, Mapping) else []
    effective_reducer_cfg = (
        reducer_cfg if isinstance(reducer_cfg, Mapping) else {"default": "mean"}
    )
    selection = select_starting_config_artifacts(
        starting_configs_path,
        limits=limits,
        reducer_cfg=effective_reducer_cfg,
        scenario_labels=scenario_labels,
        filter_by_limits=filter_by_limits,
        max_count=max_count,
    )
    current_specs = extract_objective_specs(config)
    if selection.selected_count < selection.filtered_count and current_specs != list(
        selection.scoring_specs
    ):
        logging.warning(
            "Stored starting-config optimize.scoring differs from this optimization run; "
            "anchors-farthest compression used the stored objectives."
        )
    return [
        _extract_starting_config(candidate.entry, source=str(candidate.path))
        for candidate in selection.candidates
    ]


def _active_suite_scenario_labels(suite_cfg: Mapping[str, Any]) -> list[str] | None:
    if not suite_cfg.get("enabled"):
        return None
    scenarios, _reducer_cfg = build_scenarios(dict(suite_cfg))
    return [scenario.label for scenario in scenarios]


def _materialize_suite_run_contract(
    config: Dict[str, Any], suite_cfg: Mapping[str, Any]
) -> None:
    """Persist the effective external/filterable suite for every optimizer backend."""

    backtest = config.setdefault("backtest", {})
    backtest["suite_enabled"] = bool(suite_cfg.get("enabled"))
    if backtest["suite_enabled"]:
        for key in ("scenarios", "reducer", "exchanges", "volume_normalization"):
            if key in suite_cfg:
                backtest[key] = deepcopy(suite_cfg[key])
    from config.bot_inheritance import get_bot_policy
    from config.inherited_bounds import prepare_bound_plan
    from optimization.config_adapter import validate_forager_weight_search

    if get_bot_policy(config) is not None:
        prepare_bound_plan(config)
    if backtest["suite_enabled"]:
        validate_forager_weight_search(config)


def _run_gpu_preparation_preflight(
    config: Dict[str, Any], suite_cfg: Mapping[str, Any], *, target_vendor: str | None = None
) -> None:
    from simulation_preparation import validate_optimizer_preparation
    validate_optimizer_preparation(config, suite_cfg, target_vendor=target_vendor)


def _gpu_cached_input_preflight(path, shape, dtype, *, strategy_kind=None, input_memory_budget=None):
    """Reject an exact cached candle payload before decoding its history."""
    if len(shape) != 3 or shape[2] != 4:
        return
    import torch
    from optimization.gpu.runtime import gpu_device
    from optimization.gpu.residency import (
        CudaReplayMemoryPressure, check_cuda_invariant_memory, check_mps_invariant_memory, multicoin_resident_bytes,
        prefer_streamed_ticks, supports_streamed_ticks,
    )
    device = gpu_device(torch)
    can_stream = supports_streamed_ticks(strategy_kind, device)
    stream_tick_inputs = (
        input_memory_budget is not None and can_stream
        and prefer_streamed_ticks(shape[0], shape[1], input_memory_budget,
                                  interval_ms=60_000, device=device)
    )
    required = multicoin_resident_bytes(shape[0], shape[1], device=device,
        stream_tick_inputs=stream_tick_inputs,
        compact_hourly_ranges=stream_tick_inputs)
    if device == "mps":
        if input_memory_budget is not None and input_memory_budget.max_throughput:
            check_mps_invariant_memory(
                torch, required, input_memory_budget=input_memory_budget, require_free=False,
            )
        else:
            check_mps_invariant_memory(torch, required)
        return
    try:
        check_cuda_invariant_memory(torch, required, input_memory_budget=input_memory_budget)
    except CudaReplayMemoryPressure:
        if stream_tick_inputs or not can_stream:
            raise
        streamed = multicoin_resident_bytes(shape[0], shape[1], device=device, stream_tick_inputs=True)
        if streamed >= required:
            raise
        # Only the replay owner can choose transport after releasing old inputs.
        check_cuda_invariant_memory(torch, streamed, input_memory_budget=input_memory_budget)


def _materialize_resolved_suite_dates(
    config: Dict[str, Any], scenario_contexts: Sequence[ScenarioEvalContext]
) -> None:
    """Persist concrete dates and the resolved policy used by prepared scenarios."""

    if not config.get("backtest", {}).get("suite_enabled"):
        return
    scenarios = config["backtest"].get("scenarios") or []
    if len(scenarios) != len(scenario_contexts):
        raise RuntimeError(
            "Optimizer suite run contract does not match prepared scenario count: "
            f"{len(scenarios)} != {len(scenario_contexts)}"
        )
    resolved_scenarios = []
    for scenario, ctx in zip(scenarios, scenario_contexts):
        resolved = deepcopy(scenario)
        resolved["label"] = ctx.label
        if scenario.get("overrides"):
            resolved["overrides"] = deepcopy(ctx.overrides)
        for key in ("start_date", "end_date"):
            meta_key = f"requested_{key}"
            prepared_values = {
                str(mss.get("__meta__", {}).get(meta_key))
                for mss in ctx.msss.values()
                if mss.get("__meta__", {}).get(meta_key) is not None
            }
            if not prepared_values:
                raise RuntimeError(
                    f"Optimizer suite scenario {ctx.label!r} has no prepared {meta_key}"
                )
            if len(prepared_values) != 1:
                raise RuntimeError(
                    f"Optimizer suite scenario {ctx.label!r} has inconsistent prepared "
                    f"{meta_key} values: {sorted(prepared_values)}"
                )
            resolved[key] = prepared_values.pop()
        resolved_scenarios.append(resolved)
    config["backtest"]["scenarios"] = resolved_scenarios


def _validate_optimizer_limit_suite_mode(
    config: Mapping[str, Any],
    *,
    suite_enabled: bool,
    scenario_labels: Sequence[str] | None = None,
) -> None:
    optimize_cfg = config.get("optimize")
    limits = optimize_cfg.get("limits", []) if isinstance(optimize_cfg, Mapping) else []
    available_labels = (
        {str(label).strip() for label in scenario_labels}
        if scenario_labels is not None
        else None
    )
    for entry in limits:
        if not isinstance(entry, Mapping) or not bool(entry.get("enabled", True)):
            continue
        scenario = entry.get("scenario")
        if scenario is None:
            continue
        metric = str(entry.get("metric", "")).strip() or "<missing>"
        normalized_scenario = str(scenario).strip()
        if not suite_enabled:
            raise ValueError(
                f"scenario-specific optimizer limit on {metric!r} requires suite mode "
                f"(scenario {scenario!r}); enable the optimizer suite or remove the scenario selector."
            )
        if available_labels is not None and normalized_scenario not in available_labels:
            available = ", ".join(sorted(available_labels)) or "<none>"
            raise ValueError(
                f"optimizer limit on {metric!r} selects unknown scenario "
                f"{normalized_scenario!r}; available labels: {available}"
            )


def iter_anchored_fine_tune_seed_configs(config: dict):
    anchor_plan = get_anchor_plan(config)
    if anchor_plan is None:
        return
    for anchor in anchor_plan.get("anchors") or []:
        bot_seed = deepcopy(anchor.get("seed_bot") or {})
        if anchor_plan.get("strategy_kind"):
            bot_seed.setdefault("portfolio", {})["strategy_kind"] = anchor_plan["strategy_kind"]
        yield {
            "bot": bot_seed,
            "live": deepcopy(anchor.get("seed_live") or {}),
            "_starting_config_source": anchor.get("source", "<memory>"),
        }


def configs_to_individuals(
    cfgs,
    bounds,
    sig_digits=0,
    key_paths=None,
    optimization_shape: OptimizationShape | None = None,
):
    inds, _ = configs_to_individuals_streaming(
        cfgs,
        bounds,
        sig_digits=sig_digits,
        key_paths=key_paths,
        optimization_shape=optimization_shape,
    )
    return inds


def configs_to_individuals_streaming(
    cfgs,
    bounds,
    sig_digits=0,
    key_paths=None,
    optimization_shape: OptimizationShape | None = None,
):
    inds = set()
    raw_count = 0
    anchored_shape = bool(
        optimization_shape is not None
        and optimization_shape.key_paths
        and optimization_shape.key_paths[0][0] == ANCHOR_GENE_KEY
    )
    clamp_collector = {}
    for anchor_idx, cfg in enumerate(cfgs):
        raw_count += 1
        try:
            seed_shape = optimization_shape
            if seed_shape is None and key_paths is None:
                from config.inherited_bounds import get_bound_plan

                if get_bound_plan(cfg) is not None:
                    prepared_shape = build_optimization_shape(cfg)
                    if len(prepared_shape.bounds) != len(bounds):
                        raise ValueError("seed bounds do not match its prepared binding plan")
                    seed_shape = OptimizationShape(
                        bounds=tuple(bounds), key_paths=prepared_shape.key_paths,
                        sig_digits=sig_digits, binding_targets=prepared_shape.binding_targets,
                    )
            fcfg = _build_starting_seed_config(cfg)
            resolved_anchor_id = None
            if anchored_shape:
                anchor_source = (
                    result_provenance_view(cfg)
                    if isinstance(cfg, dict) and RESULT_VERSION_KEY in cfg else cfg
                )
                has_persisted_anchor = isinstance(anchor_source, dict) and any(
                    key in anchor_source for key in ("_optimizer_anchor", "optimizer_anchor")
                )
                resolved_anchor_id = (
                    _optimizer_anchor_id(anchor_source) if has_persisted_anchor else anchor_idx
                )
                if resolved_anchor_id is None:
                    raise ValueError("invalid persisted optimizer anchor id")
                anchor_high = int(bounds[0].high)
                if not 0 <= resolved_anchor_id <= anchor_high:
                    raise ValueError(
                        "persisted optimizer anchor id is outside the optimization "
                        f"shape: id={resolved_anchor_id}, allowed=0..{anchor_high}"
                    )
            individual = config_to_individual(
                fcfg,
                bounds,
                sig_digits,
                key_paths=key_paths,
                optimization_shape=seed_shape,
                anchor_id=resolved_anchor_id,
                clamp_context="starting config",
                source=(
                    cfg.get("_starting_config_source", "<memory>")
                    if isinstance(cfg, dict)
                    else "<memory>"
                ),
                clamp_collector=clamp_collector,
            )
            inds.add(tuple(individual))
        except StartingConfigSchemaError:
            raise
        except Exception as e:
            logging.warning(f"failed to use starting config as optimizer seed: {e}")
    _flush_seed_bounds_adjustments(clamp_collector)
    return list(inds), raw_count


async def main():
    raw_argv = sys.argv[1:]
    help_all = help_all_requested(raw_argv)
    parser = build_command_parser(
        prog=get_cli_prog("optimize"),
        description="run optimizer",
        usage="%(prog)s [config_path] [options]",
        epilog=(
            "Examples:\n"
            "  passivbot optimize configs/examples/default_trailing_martingale_long.json -s XMR -sd 2025 -c 4 --suite n\n"
            "  passivbot optimize --bot.long.enabled y -e bybit -s BTC,ETH -ltwel 0.5,1.0 -i 10000 -ps 200\n"
            "\n"
            "Use --help-all to show every config override flag, including optimize bounds."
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
        help_text="Show all optimizer override flags, including advanced bounds and backend options.",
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
        help="Enable or disable suite mode for optimizer run (omit to use config's suite_enabled setting).",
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
        help="Optional config file providing backtest.scenarios overrides.",
    )

    group_map = {
        "Coin Selection": parser.add_argument_group("Coin Selection"),
        "Date Range": parser.add_argument_group("Date Range"),
        "Optimizer": parser.add_argument_group("Optimizer"),
        "Suite": suite_group,
        "Logging": logging_group,
        "Backtest Runtime": parser.add_argument_group("Backtest Runtime"),
        "Optimize Common": parser.add_argument_group("Optimize Common"),
        "Optimize Bounds": parser.add_argument_group("Optimize Bounds"),
        "Optimize Pymoo": parser.add_argument_group("Optimize Pymoo"),
        "Advanced Overrides": parser.add_argument_group("Advanced Overrides"),
    }

    template_config = project_template_config_for_cli(get_template_config(), "optimize")
    allowed_config_keys = add_config_arguments(
        parser,
        template_config,
        command="optimize",
        help_all=help_all,
        group_map=group_map,
    )
    optimize_common_group = group_map["Optimize Common"]
    optimize_common_group.add_argument(
        "-l",
        "--limit",
        action="append",
        dest="limit_entries",
        default=None,
        metavar="SPEC",
        help=(
            "Repeatable optimize limit override. Example: "
            '"drawdown_max_fraction > 0.35" or '
            '"drawdown_max_fraction_strategy_equity <= 0.5 scenario=base". '
            "Suite limits may use reducer=min|max|mean|std|median."
        ),
    )
    optimize_common_group.add_argument(
        "--clear-limits",
        action="store_true",
        dest="clear_limits",
        help="Replace optimize.limits with an empty list before applying any --limits/--limit entries.",
    )
    add_starting_config_selection_options(optimize_common_group)
    optimize_common_group.add_argument(
        "--preparation-manifest", type=str, default=None, metavar="PATH",
        help="Require a completed download --for-optimize manifest to match owner-prepared inputs before evaluation.",
    )
    add_extra_options(group_map["Advanced Overrides"], help_all=help_all)
    raw_args = merge_negative_cli_values(expand_help_all_argv(raw_argv))
    raw_args = _normalize_optional_bool_flag(raw_args, "--suite")
    args = parser.parse_args(raw_args)
    from preparation_provenance import load_preparation_reference, preparation_metadata
    preparation_reference = load_preparation_reference(args.preparation_manifest)
    _validate_starting_config_selection_args(parser, args)
    polish_bounds_fraction = getattr(args, "polish_bounds_fraction", None)
    polish_bounds_mode = getattr(args, "polish_bounds_mode", "clamp")
    if polish_bounds_fraction is not None and (
        not math.isfinite(float(polish_bounds_fraction)) or float(polish_bounds_fraction) < 0.0
    ):
        parser.error("--polish-bounds-fraction must be a finite non-negative number")
    if polish_bounds_fraction is None and polish_bounds_mode != "clamp":
        parser.error("--polish-bounds-mode requires --polish-bounds-fraction")
    initial_log_level = resolve_log_level(args.log_level, None, fallback=1)
    configure_logging(debug=initial_log_level)
    source_config, base_config_path, raw_snapshot = load_input_config(
        args.config_path, allow_result_records=True, use_starter=True,
    )
    existing_limits = deepcopy(
        effective_config_payload(source_config).get("optimize", {}).get("limits")
    )
    update_config_with_args(
        source_config, args, verbose=True, allowed_keys=allowed_config_keys
    )
    cli_limits_override = _resolve_cli_limits_override(
        args, existing_limits=existing_limits
    )
    if cli_limits_override is not None:
        update_config_with_args(
            source_config,
            argparse.Namespace(**{"optimize.limits": cli_limits_override}),
            verbose=True,
            allowed_keys={"optimize.limits"},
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
    from config.universe import raw_side_universe_sources, universe_sources_affected
    from optimization.warmup import apply_optimizer_universe_sources
    fixed_sources = source_config.get("optimize", {}).get("fixed_runtime_overrides", {})
    authored_effective = deepcopy(source_config.get("_raw_effective", source_config))
    if universe_sources_affected(fixed_sources):
        staged = prepare_config(
            source_config, base_config_path=base_config_path, live_only=True,
            verbose=False, raw_snapshot=raw_snapshot, effective_snapshot=authored_effective,
        )
        apply_optimizer_universe_sources(staged)
        # Only source policy crosses staging. Hydrated numeric values, bounds
        # and limits must not acquire authored authority in normal preparation.
        source_config = deepcopy(source_config)
        from config.universe import copy_universe_source_policy
        copy_universe_source_policy(source_config, staged)
        for selector in fixed_sources:
            if universe_sources_affected({selector: fixed_sources[selector]}):
                source_config["optimize"]["fixed_runtime_overrides"][selector] = deepcopy(
                    staged["optimize"]["fixed_runtime_overrides"][selector]
                )
    config = prepare_config(
        source_config,
        base_config_path=base_config_path,
        verbose=False,
        raw_snapshot=raw_snapshot,
        effective_snapshot=authored_effective,
    )
    from config.hsl import require_runtime_support

    require_runtime_support(config, supported_modes=("coin", "position_side", "portfolio"))
    config = parse_overrides(config, verbose=False)
    validate_optimizer_overrides(config.get("optimize", {}).get("enable_overrides", []))
    if "couple_unstuck_ema_spans" in (
        config.get("optimize", {}).get("enable_overrides") or []
    ):
        logging.info(
            "Coupled unstuck EMA search: effective strategy spans own unstuck horizons; independent unstuck span bounds and pins are ignored. Saved candidates retain explicit spans."
        )
    config_logging_value = get_optional_config_value(config, "logging.level", None)
    effective_log_level = resolve_log_level(
        args.log_level, config_logging_value, fallback=1
    )
    if effective_log_level != initial_log_level:
        configure_logging(debug=effective_log_level)
    logging.info(
        "Config normalized for optimization | schema=%s | scoring=%s",
        config["config_version"],
        ",".join(objective_metric_names(config)),
    )
    if _suite_config_implies_suite_mode(args):
        recursive_config_update(
            config, "backtest.suite_enabled", True, verbose=True
        )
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

    _materialize_suite_run_contract(config, suite_cfg)
    active_suite_scenario_labels = _active_suite_scenario_labels(suite_cfg)
    _validate_optimizer_limit_suite_mode(
        config,
        suite_enabled=bool(suite_cfg.get("enabled")),
        scenario_labels=active_suite_scenario_labels,
    )

    # Record the actual seed before hashing a new search. Legacy resumes retain
    # their original seed policy; new sessions restore the seed from metadata.
    resume_results_dir = None
    resume_checkpoint_path = None
    restored_resume_anchor_plan = False
    if args.resume:
        resume_results_dir = _resolve_resume_results_dir(args.resume)
        resume_checkpoint_path = _require_resume_checkpoint(resume_results_dir)
        resolve_optimizer_seed(config["optimize"], resume_results_dir)
        if get_anchor_plan(config) is None:
            restored_resume_anchor_plan = _restore_gpu_resume_anchor_plan(
                config, resume_checkpoint_path
            )
        else:
            restored_resume_anchor_plan = True

    if not args.resume:
        resolve_optimizer_seed(config["optimize"])

    preselected_starting_configs = None
    if args.filter_starting_configs or args.starting_configs_max is not None:
        preselected_starting_configs = preselect_starting_configs(
            args.starting_configs,
            config,
            filter_by_limits=bool(args.filter_starting_configs),
            max_count=args.starting_configs_max,
            reducer_cfg=(
                suite_cfg.get("reducer") if suite_cfg.get("enabled") else None
            ),
            scenario_labels=active_suite_scenario_labels,
        )
    fine_tune_params = (
        [p.strip() for p in (args.fine_tune_params or "").split(",") if p.strip()]
        if getattr(args, "fine_tune_params", "")
        else []
    )
    cli_bounds_overrides = {
        key.split("optimize.bounds.", 1)[1]
        for key, value in vars(args).items()
        if key.startswith("optimize.bounds.") and value is not None
    }
    if polish_bounds_fraction is not None:
        apply_polish_bounds(config, polish_bounds_fraction, bounds_mode=polish_bounds_mode)
    installing_anchor_plan = bool(fine_tune_params and args.starting_configs)
    if installing_anchor_plan:
        install_anchored_fine_tune_plan(
            config,
            fine_tune_params,
            args.starting_configs,
            starting_configs_override=preselected_starting_configs,
        )
    elif _should_apply_fine_tune_bounds(
        restored_resume_anchor_plan=restored_resume_anchor_plan,
        installing_anchor_plan=installing_anchor_plan,
    ):
        apply_fine_tune_bounds(config, fine_tune_params, cli_bounds_overrides)
    validate_optimizer_effective_configs(config)
    from simulation_validation import validate_simulation_config
    from optimization.warmup import validate_optimizer_simulation_config

    validate_optimizer_simulation_config(config, suite_cfg=suite_cfg)
    backtest_exchanges = require_config_value(config, "backtest.exchanges")
    # Freeze routing facts only after required metadata is available, including
    # cached-data runs. Resume must not depend on a previously warmed alias map.
    identity_exchanges = dict.fromkeys([
        *backtest_exchanges, *(config["backtest"].get("coin_sources") or {}).values(),
    ])
    for exchange in identity_exchanges:
        if str(exchange).lower() != "fake":
            await load_markets(exchange, offline=config["backtest"].get("offline", False))
    await format_approved_ignored_coins(
        config, backtest_exchanges, prefer_backtest_coin_source_keys=True
    )
    refresh_optimizer_source_bindings(config)
    if config["backtest"].get("organillo_csv") is not None:
        from organillo import freeze_config
        freeze_config(config)
    from simulation_preparation import optimizer_data_config
    data_config = optimizer_data_config(config)
    if not suite_cfg.get("enabled"):
        validate_simulation_config(data_config, resolved=True)
    allow_internal_nan_gaps = (
        str(config.get("optimize", {}).get("backend", "")).strip().lower() == "gpu"
    )
    interrupted = False
    failed = False
    configuration_error = None
    starting_snapshot = None
    pool = None
    manager = None
    pool_terminated = False
    artifact_loaders = ExitStack()
    try:
        _run_gpu_preparation_preflight(config, suite_cfg)
        is_gpu = str(config["optimize"].get("backend", "")).strip().lower() == "gpu"
        gpu_input_memory_budget = None
        if is_gpu:
            import torch
            from optimization.gpu.runtime import gpu_device, gpu_vendor
            from optimization.gpu.residency import (
                capture_mps_input_memory_budget, capture_cuda_input_memory_budget,
            )
            gpu_target_vendor = gpu_vendor(torch)
            _run_gpu_preparation_preflight(config, suite_cfg, target_vendor=gpu_target_vendor)
            # Freeze a run-level preference before file-cache pages are read.
            tuning_mode = resolve_gpu_tuning_mode(
                config["optimize"].get("gpu", {}).get("tuning_mode", GPU_TUNING_DEFAULT)
            )
            if gpu_device(torch) == "cuda":
                gpu_input_memory_budget = capture_cuda_input_memory_budget(
                    torch, max_throughput=tuning_mode == "max",
                )
            elif tuning_mode == "max":
                gpu_input_memory_budget = capture_mps_input_memory_budget(torch, max_throughput=True)
            else:
                gpu_input_memory_budget = capture_mps_input_memory_budget(torch)

        # A header describes the actual replay only for unsliced, unaggregated
        # ordinary caches. Suites and explicit dataset overrides admit after
        # their effective subset/time range has been selected instead.
        exact_cache_shape = (
            not suite_cfg.get("enabled")
            and not data_config["backtest"].get("hlcvs_data_dir")
            and int(data_config["backtest"].get("candle_interval_minutes", 1) or 1) == 1
        )
        def cached_input_preflight(path, shape, dtype):
            _gpu_cached_input_preflight(path, shape, dtype,
                strategy_kind=config["bot"]["portfolio"]["strategy_kind"],
                input_memory_budget=gpu_input_memory_budget)
        array_manager = (SharedArrayManager(
            file_backed=True,
            file_preflight=cached_input_preflight if exact_cache_shape else None,
        ) if is_gpu else SharedArrayManager())
        if is_gpu:
            from hlcvs_manifest import numpy_artifact_loader
            artifact_loaders.enter_context(numpy_artifact_loader(array_manager.load_numpy_artifact))
        hlcvs_specs = {}
        btc_usd_specs = {}
        msss = {}
        timestamps_dict = {}
        candle_coins_dict = {}
        config["backtest"]["coins"] = {}
        reducer_cfg: Dict[str, Any] = {"default": "mean"}
        scenario_contexts: List[ScenarioEvalContext] = []
        suite_enabled = bool(suite_cfg.get("enabled"))
        from simulation_preparation import describe_prepared_inputs, case_summary
        preparation_report = describe_prepared_inputs(data_config, suite_config=suite_cfg)

        if suite_enabled:
            scenario_contexts, reducer_cfg = await prepare_suite_contexts(
                data_config,
                suite_cfg,
                shared_array_manager=array_manager,
                allow_internal_nan_gaps=allow_internal_nan_gaps,
                preparation_report=preparation_report,
            )
            if not scenario_contexts:
                raise ValueError("Suite configuration produced no scenarios.")
            preparation_report["cases"] = [case_summary(context) for context in scenario_contexts]
            preparation_report["suite"]["reducer"] = deepcopy(reducer_cfg)
            _materialize_resolved_suite_dates(config, scenario_contexts)
            logging.info(
                "Optimizer suite enabled with %d scenario(s)", len(scenario_contexts)
            )
            first_ctx = scenario_contexts[0]
            hlcvs_specs = first_ctx.hlcvs_specs
            btc_usd_specs = first_ctx.btc_usd_specs
            msss = first_ctx.msss
            timestamps_dict = first_ctx.timestamps
            config["backtest"]["coins"] = deepcopy(
                first_ctx.config["backtest"]["coins"]
            )
            backtest_exchanges = sorted(
                {ex for ctx in scenario_contexts for ex in ctx.exchanges}
            )

            # Estimate memory usage (per-scenario SharedMemory, shared by all workers)
            total_shm_bytes = 0
            seen_specs = set()
            for ctx in scenario_contexts:
                for spec_map in (
                    ctx.hlcvs_specs,
                    ctx.btc_usd_specs,
                    ctx.master_hlcvs_specs or {},
                    ctx.master_btc_specs or {},
                ):
                    for spec in spec_map.values():
                        if spec is None:
                            continue
                        if spec.name in seen_specs:
                            continue
                        seen_specs.add(spec.name)
                        total_shm_bytes += (
                            np.prod(spec.shape) * np.dtype(spec.dtype).itemsize
                        )
            if total_shm_bytes > 0:
                total_shm_gb = total_shm_bytes / (1024**3)
                try:
                    import shutil

                    if hasattr(os, "sysconf"):
                        pages = os.sysconf("SC_PHYS_PAGES")
                        page_size = os.sysconf("SC_PAGE_SIZE")
                        available_gb = (pages * page_size) / (1024**3)
                    else:
                        available_gb = None
                    shm_gb = None
                    if os.path.exists("/dev/shm"):
                        usage = shutil.disk_usage("/dev/shm")
                        shm_gb = usage.total / (1024**3)
                except Exception:
                    available_gb = None
                    shm_gb = None
                logging.info(
                    "Memory estimate | scenarios=%d | shared_memory=%.1fGB%s",
                    len(scenario_contexts),
                    total_shm_gb,
                    f" | system={available_gb:.1f}GB" if available_gb else "",
                )
                if shm_gb is not None:
                    logging.info(
                        "Shared memory filesystem size | /dev/shm=%.1fGB", shm_gb
                    )
                if available_gb and total_shm_gb > available_gb * 0.7:
                    logging.warning(
                        "Shared memory for scenarios (%.1fGB) is high relative to RAM (%.1fGB). "
                        "Consider using fewer/smaller scenarios.",
                        total_shm_gb,
                        available_gb,
                    )
        else:
            # New behavior: derive data strategy from exchange count
            # - Single exchange = use that exchange's data only
            # - Multiple exchanges = best-per-coin combination (combined)
            use_combined = len(backtest_exchanges) > 1

            if use_combined:
                exchange = "combined"
                coins, mss = _register_exchange_data(
                    exchange,
                    await prepare_hlcvs_mss(
                        data_config,
                        exchange,
                        allow_internal_nan_gaps=allow_internal_nan_gaps,
                    ),
                    config,
                    msss=msss,
                    hlcvs_specs=hlcvs_specs,
                    btc_usd_specs=btc_usd_specs,
                    timestamps_dict=timestamps_dict,
                    array_manager=array_manager,
                    preserve_internal_nan_gaps=allow_internal_nan_gaps,
                    preparation_report=preparation_report,
                )
                candle_coins_dict[exchange] = tuple(coins)
                exchange_preference = defaultdict(list)
                for coin in coins:
                    exchange_preference[mss[coin]["exchange"]].append(coin)
                for ex in exchange_preference:
                    logging.info(f"chose {ex} for {','.join(exchange_preference[ex])}")
            else:
                tasks = {
                    exchange: asyncio.create_task(
                        prepare_hlcvs_mss(
                            data_config,
                            exchange,
                            allow_internal_nan_gaps=allow_internal_nan_gaps,
                        )
                    )
                    for exchange in backtest_exchanges
                }
                for exchange, task in tasks.items():
                    source_coins, _mss = _register_exchange_data(
                        exchange,
                        await task,
                        config,
                        msss=msss,
                        hlcvs_specs=hlcvs_specs,
                        btc_usd_specs=btc_usd_specs,
                        timestamps_dict=timestamps_dict,
                        array_manager=array_manager,
                        preserve_internal_nan_gaps=allow_internal_nan_gaps,
                        preparation_report=preparation_report,
                    )
                    candle_coins_dict[exchange] = tuple(source_coins)
        if not suite_enabled:
            _propagate_prepared_optimizer_universe(config, data_config)
            preparation_report = describe_prepared_inputs(
                data_config, datasets=preparation_report["datasets"], suite_config=suite_cfg
            )
        prepared_input_metadata = preparation_metadata(preparation_report, preparation_reference)
        refresh_optimizer_source_bindings(config)
        config[PREPARED_DATASET_KEY] = build_prepared_dataset_identity(
            config=config,
            hlcvs_specs=hlcvs_specs,
            btc_usd_specs=btc_usd_specs,
            msss=msss,
            timestamps=timestamps_dict,
            scenario_contexts=scenario_contexts,
        )
        if is_gpu:
            config["_optimizer_gpu_vendor"] = gpu_target_vendor
        config[CONTRACT_CACHE_KEY] = build_evaluation_contract(config)
        starting_config_iter = iter_starting_configs
        if preselected_starting_configs is not None:
            starting_config_iter = lambda _path: iter(preselected_starting_configs)
        if get_anchor_plan(config) is not None:
            starting_config_iter = lambda _path: iter_anchored_fine_tune_seed_configs(
                config
            )
        seed_identity = None
        if not args.resume:
            starting_snapshot, seed_identity = snapshot_starting_configs(
                starting_config_iter(args.starting_configs)
            )
            starting_config_iter = lambda _path: iter_starting_snapshot(
                starting_snapshot
            )
        run_configs = [ctx.config for ctx in scenario_contexts] or [config]
        coins = sorted(
            {
                coin
                for cfg in run_configs
                for values in cfg["backtest"]["coins"].values()
                for coin in values
            }
        )
        source = "combined" if len(backtest_exchanges) > 1 else backtest_exchanges[0]
        span, span_metadata = date_span(run_configs)
        previous_evals = 0
        resume_recorder_state = {}
        checkpoint_path = None
        if args.resume:
            if not config["optimize"].get("write_all_results", True):
                raise ValueError("Cannot resume with optimize.write_all_results=false")
            results_dir = resume_results_dir
            checkpoint_path = resume_checkpoint_path
            previous_evals = _validate_resume_results(
                results_dir,
                config,
                checkpoint_path=checkpoint_path,
                resume_state=resume_recorder_state,
            )
        else:
            directory, session_metadata = create_session_dir(
                "optimize_results",
                coins=coins,
                source=source,
                span=span,
                scenarios=len(scenario_contexts),
                setup={
                    "version": 1,
                    "config": effective_setup_config(config, optimize=True),
                    "evaluation_contract": config[CONTRACT_CACHE_KEY],
                    "starting_configs": seed_identity,
                },
                metadata={
                    "kind": "optimize",
                    "seed": config["optimize"]["seed"],
                    "coins": coins,
                    "data_source": source,
                    **span_metadata,
                    "starting_configs": seed_identity,
                    "preparation": prepared_input_metadata,
                },
            )
            results_dir = str(directory)

        config["results_dir"] = results_dir
        results_filename = os.path.join(results_dir, "all_results.bin")
        config["results_filename"] = results_filename
        if checkpoint_path is None:
            checkpoint_path = os.path.join(results_dir, "checkpoint.pkl")
        overrides_list = config.get("optimize", {}).get("enable_overrides", [])
        seed_rngs(config.get("optimize", {}).get("seed"), context="optimizer")

        # Shared state used by workers for duplicate detection
        if config["optimize"]["backend"] == "gpu":
            seen_hashes = {}
            duplicate_counter = {}
        else:
            manager = multiprocessing.Manager()
            seen_hashes = manager.dict()
            duplicate_counter = manager.dict()
        duplicate_counter["total"] = 0
        duplicate_counter["resolved"] = 0
        duplicate_counter["reused"] = 0

        # Initialize evaluator with shared memory references
        evaluator = Evaluator(
            hlcvs_specs=hlcvs_specs,
            btc_usd_specs=btc_usd_specs,
            msss=msss,
            config=config,
            seen_hashes=seen_hashes,
            duplicate_counter=duplicate_counter,
            timestamps=timestamps_dict,
            shared_array_manager=array_manager,
        )

        if suite_enabled:
            evaluator_for_pool = SuiteEvaluator(
                evaluator, scenario_contexts, reducer_cfg
            )
        else:
            evaluator_for_pool = evaluator

        if is_gpu:
            evaluator_for_pool._gpu_input_memory_budget = gpu_input_memory_budget
            evaluator_for_pool._gpu_target_vendor = gpu_target_vendor

        logging.info(f"Finished initializing evaluator...")
        flush_interval = 60  # or read from your config
        sig_digits = config["optimize"]["round_to_n_significant_digits"]
        pareto_max = config["optimize"].get("pareto_max_size", DEFAULT_PARETO_MAX_SIZE)
        recorder = ResultRecorder(
            results_dir=results_dir,
            sig_digits=sig_digits,
            flush_interval=flush_interval,
            scoring_keys=config["optimize"]["scoring"],
            compress=config["optimize"]["compress_results_file"],
            write_all_results=config["optimize"].get("write_all_results", True),
            pareto_max_size=pareto_max,
            bounds=evaluator.bounds,
            starting_iters=previous_evals,
            previous_data=resume_recorder_state.get("previous_data"),
        )
        backend_name = config["optimize"]["backend"]
        logging.info("Selected optimizer backend: %s", backend_name)
        backend_runner = get_backend_runner(backend_name)
        backend_kwargs = dict(
            config=config,
            evaluator=evaluator,
            evaluator_for_pool=evaluator_for_pool,
            recorder=recorder,
            overrides_list=overrides_list,
            duplicate_counter=duplicate_counter,
            starting_configs_path=args.starting_configs,
            checkpoint_path=checkpoint_path,
            resume=bool(args.resume),
            ignore_sigint_in_worker=ignore_sigint_in_worker,
            get_starting_configs=get_starting_configs,
            configs_to_individuals=configs_to_individuals,
            iter_starting_configs=starting_config_iter,
            configs_to_individuals_streaming=configs_to_individuals_streaming,
            optimization_shape=evaluator.optimization_shape,
            build_config_fn=individual_to_config,
            overrides_fn=optimizer_overrides,
        )
        if backend_name == "gpu":
            backend_kwargs["standalone_candle_coins"] = candle_coins_dict
        if backend_name == "gpu":
            interrupt_latch = OptimizerInterruptLatch()
            backend_kwargs["interrupt_check"] = interrupt_latch.raise_if_requested
            with interrupt_latch:
                backend_result = backend_runner(**backend_kwargs)
        else:
            backend_result = backend_runner(**backend_kwargs)
        pool = backend_result.get("pool")
        pool_terminated = backend_result.get("pool_terminated", False)

    except KeyboardInterrupt as exc:
        interrupted = True
        logging.info("SIGINT received; starting graceful shutdown")
        pool = getattr(exc, "pool", pool)
        pool_terminated = bool(getattr(exc, "pool_terminated", pool_terminated))
        pool_terminated = _terminate_optimizer_pool(pool, pool_terminated)
    except SimulationConfigError as exc:
        failed = True
        configuration_error = exc
    except Exception as e:
        failed = True
        logging.error(f"An error occurred: {e}")
        traceback.print_exc()
    finally:
        if starting_snapshot is not None:
            starting_snapshot.close()
        if "recorder" in locals():
            logging.info("Flushing Pareto/results recorder...")
            try:
                recorder.flush()
            except Exception:
                logging.exception("Failed to flush recorder")
            logging.info("Closing results recorder...")
            recorder.close()
        if "pool" in locals() and pool is not None:
            if interrupted and not pool_terminated:
                pool_terminated = _terminate_optimizer_pool(pool, pool_terminated)
            if pool_terminated or interrupted:
                logging.info("Joining terminated worker pool...")
            else:
                logging.info("Closing worker pool...")
                pool.close()
            try:
                pool.join()
            except KeyboardInterrupt:
                logging.info(
                    "Additional SIGINT received during pool join; continuing shutdown"
                )
        if manager is not None:
            logging.info("Shutting down multiprocessing manager...")
            try:
                manager.shutdown()
            except Exception:
                logging.exception("Failed to shut down multiprocessing manager")
        if "evaluator_for_pool" in locals():
            _close_evaluator_for_pool(evaluator_for_pool)
        artifact_loaders.close()
        if "array_manager" in locals():
            logging.info("Releasing optimizer input arrays...")
            try:
                array_manager.cleanup()
            except Exception:
                logging.exception("Failed to release shared memory")

        logging.info("Shutdown complete.")
        if configuration_error is not None:
            raise configuration_error
        sys.exit(_optimizer_exit_code(interrupted=interrupted, failed=failed))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except SimulationConfigError as exc:
        from simulation_validation import simulation_config_error_message

        print(simulation_config_error_message(exc, get_cli_prog("optimize")), file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
