"""Resume compatibility rules for optimizer results and checkpoints."""

from copy import deepcopy

from config.gpu import GPU_TUNING_DEFAULT, resolve_gpu_search_cohort_size, resolve_gpu_tuning_mode
from config.limits import normalize_limit_entries
from config.reducers import REDUCER_ALIASES, canonicalize_reducer_mapping
from config.result_records import result_config_view, result_provenance_view
from config.schema import get_template_config
from config.scoring import extract_objective_specs
from optimization.evaluation_contract import (
    CONTRACT_CACHE_KEY,
    CONTRACT_KEY,
    CONTRACT_VERSION,
    build_evaluation_contract,
    has_unresolved_override_files,
)
from optimization.fine_tune_anchors import get_anchor_plan
from optimizer_overrides import materialize_coupled_scenario_spans, unstuck_ema_spans_coupled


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
    from config.ew import median_window_days, validate_ew_half_life_days
    old_bt["median_window_days"] = median_window_days(old_bt)
    new_bt["median_window_days"] = median_window_days(new_bt)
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
        "median_window_days",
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
