"""Machine-independent fixed simulation inputs used to validate saved fitness."""

from copy import deepcopy
import platform
import sys

from config.ew import EW_DEFINITION_VERSION, median_window_days, validate_ew_half_life_days
from config.overrides import parse_overrides
from config.policy import effective_minimum_cost_filters
from config.param_paths import resolve_optimizer_key_path
from config_utils import clean_config
from optimization.config_adapter import _flatten_bounds_for_config
from optimization.fine_tune_anchors import get_anchor_plan
from optimization.evaluation_implementation import evaluation_implementation_identity
from optimization.warmup import _apply_config_overrides
from optimizer_overrides import optimizer_overrides, unstuck_ema_spans_coupled
from config.prefilter import PREFILTER_VERSION, prefilter_enabled, resolve_prefilter
from config.metrics import CORE_METRIC_DEFINITION_VERSION

CONTRACT_VERSION = 15
CONTRACT_KEY = "optimizer_evaluation_contract"
CONTRACT_CACHE_KEY = "_optimizer_evaluation_contract"



def _remove_path(config, path):
    node = config
    for part in path[:-1]:
        if not isinstance(node, dict) or part not in node:
            return
        node = node[part]
    if isinstance(node, dict) and path:
        node.pop(path[-1], None)


def has_unresolved_override_files(config: dict) -> bool:
    """Legacy file references cannot establish the policy used for saved fitness."""

    def contains_file(value):
        if isinstance(value, dict):
            return any(
                (str(key).split(".")[-1] == "override_config_path" and bool(item))
                or contains_file(item)
                for key, item in value.items()
            )
        if isinstance(value, list):
            return any(contains_file(item) for item in value)
        return False

    return contains_file(config.get("coin_overrides", {})) or contains_file(
        config.get("backtest", {}).get("scenarios", [])
    )


def build_evaluation_contract(config: dict) -> dict:
    """Retain fixed policy while excluding values owned by the candidate vector."""
    from config.universe import anchored_universe_source_view
    from config.bot_inheritance import get_bot_policy
    from config.inherited_bounds import get_bound_plan
    from config.load import prepare_config
    # Runtime owners consume resolved values; clean/source export deliberately
    # retains sparse authored pins and cannot serve as their execution tree.
    effective = (deepcopy(config) if get_bot_policy(config) is not None else
                 prepare_config(config, live_only=True, verbose=False, log_config_transforms=False))
    binding_plan = get_bound_plan(effective)
    _apply_config_overrides(
        effective, effective.get("optimize", {}).get("fixed_runtime_overrides", {})
    )
    overrides = effective.get("optimize", {}).get("enable_overrides", [])
    effective = optimizer_overrides(overrides, effective, None)
    for side in ("long", "short"):
        effective = optimizer_overrides(overrides, effective, side)
    base_config_path = config.get("live", {}).get("base_config_path")
    if base_config_path is not None:
        effective["live"]["base_config_path"] = base_config_path
    # Preparation already resolved authored aliases. Revalidate the patches without
    # letting a later symbol-map lookup rename the keys used by CPU and GPU replay.
    effective = parse_overrides(effective, verbose=False, symbol_normalizer=lambda coin: coin)

    filters = effective_minimum_cost_filters(effective)
    from config.forager_hysteresis import forager_score_hysteresis
    hysteresis = forager_score_hysteresis(effective)
    bounds = _flatten_bounds_for_config(effective, effective["optimize"]["bounds"])
    effective = clean_config(anchored_universe_source_view(effective, candidate=True))
    # Resolve before removing the base values required to validate coin patches.
    coin_overrides = deepcopy(effective.get("coin_overrides", {}))
    coupled = unstuck_ema_spans_coupled(config)
    if coupled:
        # These leaves derive from the strategy policy already recorded below;
        # candidate-dependent materialized coin values are not fixed policy.
        for bot in [
            effective.get("bot", {}),
            *(patch.get("bot", {}) for patch in coin_overrides.values()),
        ]:
            for side in ("long", "short"):
                for key in ("ema_span_0_minutes", "ema_span_1_minutes"):
                    bot.get(side, {}).get("risk", {}).get("unstuck", {}).pop(key, None)
    for key in bounds:
        path = resolve_optimizer_key_path(effective, key)
        if path is not None:
            _remove_path(effective, path)

    if binding_plan is not None:
        for binding in binding_plan.bindings:
            for path in (binding.authoring_path, *binding.effective_targets):
                _remove_path(effective, path)

    plan = get_anchor_plan(config)
    anchor_contract = None
    if plan is not None:
        anchors = []
        for anchor in plan["anchors"]:
            values = sorted(
                (
                    {"path": list(item["path"]), "value": deepcopy(item["value"])}
                    for item in anchor.get("fixed_values", [])
                ),
                key=lambda item: item["path"],
            )
            for item in values:
                _remove_path(effective, item["path"])
            anchors.append(values)
        # Anchor order is meaningful to the anchor gene; filenames and labels are not.
        anchor_contract = {
            "key_paths": [list(path) for path in plan.get("key_paths", [])],
            "anchors": anchors,
        }
    contract = {
        "version": CONTRACT_VERSION,
        "volatility_scaling": "additive_bias_corrected_v1",
        "core_metric_definition_version": CORE_METRIC_DEFINITION_VERSION,
        "objective_adapter": "two_over_pi_atan_signed_raw_after_reduction_v1",
        "limit_violation": "relative_to_threshold_v1",
        "age_admission": "side_initial_entry_v1",
        "side_activation": "explicit_side_initial_and_dca_v1",
        "forager_hysteresis": {"abi": 1, "policy": hysteresis},
        "risk_model": "v9_shared_realized_loss_memory_close_allocation_hsl_drawdown_ema",
        "coupled_unstuck_ema_spans": coupled,
        "implementation": deepcopy(evaluation_implementation_identity()),
        "prepared_data": deepcopy(config.get("_optimizer_prepared_dataset_identity")),
        "bot": effective.get("bot", {}),
        "backtest_policy": {"filter_by_min_effective_cost": filters},
        "inherited_bindings": binding_plan.identity() if binding_plan is not None else None,
        "fixed_runtime_overrides": deepcopy(config.get("optimize", {}).get("fixed_runtime_overrides", {})),
        "coin_overrides": coin_overrides,
        "anchors": anchor_contract,
    }
    if effective.get("backtest", {}).get("organillo_csv") is not None:
        digest = effective["backtest"].get("organillo_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("Organillo requires a validated SHA-256 before saving evaluation fitness")
        contract["organillo"] = {"sha256": digest, "contract": 1}
    policy = resolve_prefilter(config.get("optimize", {}).get("prefilter"))
    if prefilter_enabled(policy):
        contract["prefilter"] = {"version": PREFILTER_VERSION, "policy": policy}
    contract["backtest_policy"]["median_window_days"] = median_window_days(effective["backtest"])
    contract["exponential_weighting"] = {
        "half_life_days": validate_ew_half_life_days(
            effective["backtest"].get("ew_half_life_days")
        ),
        "definition_version": EW_DEFINITION_VERSION,
    }
    if config.get("optimize", {}).get("backend") == "gpu":
        # Authoritative GPU fitness must never inherit CPU/proxy-validation
        # compatibility. Source and dependency identities above include the
        # replay shader, CUDA lowering and host metric implementation.
        vendor = config.get("_optimizer_gpu_vendor")
        if vendor is None:
            # Direct callers may already own a runtime. CPU preparation workers
            # inherit the run vendor without importing torch or probing hardware.
            if platform.system() == "Linux" and getattr(
                getattr(sys.modules.get("torch"), "version", None), "hip", None
            ):
                vendor = "amd"
            elif platform.system() == "Darwin" and platform.machine() == "arm64":
                vendor = "apple"
        metal = vendor == "apple"
        engine = {"apple": "metal_native", "amd": "rocm_native"}.get(vendor, "cuda_native")
        contract["execution"] = {
            "engine": engine,
            "version": 2,
            "precision": ("f32_replay_integer_tick_boundaries_f32_ew_f64_compact_host"
                          if metal else "f32_replay_integer_tick_boundaries_f64_host"),
        }
        if effective["bot"]["portfolio"]["strategy_kind"] == "ema_anchor":
            from optimization.gpu.model import EMA_ANCHOR_PRICE_EMA
            contract["execution"]["price_ema"] = EMA_ANCHOR_PRICE_EMA
        if engine == "cuda_native":
            contract["execution"]["tm_passive_accounting"] = "directional_f64_costs_v1"
    return contract


def recorded_evaluation_contract(template: dict) -> dict:
    contract = template.get(CONTRACT_CACHE_KEY)
    if isinstance(contract, dict) and (
        contract.get("version") != CONTRACT_VERSION or contract.get("core_metric_definition_version") != CORE_METRIC_DEFINITION_VERSION
    ):
        raise ValueError("cached evaluation contract has stale metric semantics; re-evaluate")
    return deepcopy(
        contract if isinstance(contract, dict) else build_evaluation_contract(template)
    )
