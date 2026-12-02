"""Explicit released-v8 conversion; runtime loading requires final canonical v9."""

from copy import deepcopy
from dataclasses import dataclass
import math
import re

from config.risk_memory import normalize_lookback_ema_span_minutes


V9_SCHEMA_VERSION = "v9.0.0"

MIGRATION_COMMAND = "passivbot tool migrate-config-v9"
_VERSION = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$", re.IGNORECASE)
_RETIRED_HSL_FIELDS = frozenset({"tier_ratios", "orange_tier_mode", "no_restart_drawdown_threshold"})
_RETIRED_LIVE_FIELDS = frozenset({
    "hsl_position_during_cooldown_policy", "hsl_unavailable_grace_seconds",
    "hsl_accept_incomplete_history", "risk_input_max_attempts",
})
_RETIRED_RMS_SELECTOR_LEAVES = frozenset({
    "unilateralness", "score_weights_unilateralness", "forager_score_weights_unilateralness",
    "unilateralness_ema_span_1m", "unilateralness_ema_span_minutes",
})


def _retired_control(path, key):
    leaf = str(key).split(".")[-1]
    hsl_leaf = leaf.removeprefix("hsl_")
    return (leaf in _RETIRED_LIVE_FIELDS or
            (hsl_leaf in _RETIRED_HSL_FIELDS and
             (re.search(r"(^|[._])hsl([._]|$)", path) or leaf.startswith("hsl_"))))


@dataclass(frozen=True)
class MigrationResult:
    config: dict
    changes: list[dict]
    warnings: tuple[str, ...]


def _walk(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            if not str(key).startswith("_"):
                current = f"{path}.{key}" if path else str(key)
                yield current, key, value
                yield from _walk(value, current)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            current = f"{path}[{index}]"
            yield current, str(index), value
            yield from _walk(value, current)


def _semantic_hsl_path(path):
    parts = tuple(part.strip() for part in re.sub(r"\[(\d+)\]", r".\1", path).split("."))
    if parts[:1] in {("long",), ("short",), ("hsl",)}:
        parts = ("bot", *parts)
    if parts[-1] in {"hsl_enabled", "hsl_restart_after_red_policy"}:
        parts = (*parts[:-1], "hsl", parts[-1].removeprefix("hsl_"))
    return parts


def _hsl_enablement_facts(*layers):
    """Overlay explicit enablement layers without resolving same-layer aliases.

    Missing leaves inherit. An explicitly supplied later leaf replaces the
    earlier fact-set, but duplicate spellings within one layer stay visible.
    This is migration call state, never a patch to the authored configuration.
    """
    facts = {}
    for layer in layers:
        layer_facts = {}
        for path, _, value in _walk(layer):
            parts = _semantic_hsl_path(path)
            if parts[-2:] == ("hsl", "enabled"):
                layer_facts.setdefault(parts, []).append(value)
        facts.update({path: tuple(values) for path, values in layer_facts.items()})
    return facts


def require_v9_runtime_config(config, *, additional_inputs=()):
    version = config.get("config_version")
    if version != V9_SCHEMA_VERSION:
        match = _VERSION.fullmatch(version.strip()) if isinstance(version, str) else None
        if version is not None and match is None:
            raise ValueError(
                f"config.config_version must be a semantic version like {V9_SCHEMA_VERSION}; "
                f"got {version!r}. Use explicit migration for supported v8 configurations"
            )
        if match is not None and tuple(map(int, match.groups())) > (9, 0, 0):
            raise ValueError(
                f"config.config_version {version!r} is newer than supported schema {V9_SCHEMA_VERSION}; "
                "upgrade Passivbot; explicit migration cannot load a future schema"
            )
        raise ValueError(
            f"config.config_version must be {V9_SCHEMA_VERSION}; {version!r} requires "
            f"explicit migration with {MIGRATION_COMMAND} and fresh backtests"
        )
    reject_retired_v9_fields(config, additional_inputs=additional_inputs)


_RETIRED_RISK_GROUP = re.compile(
    r"(?:^|\.)(?:global|long|short|\*)\.(hsl|unstuck)(?:\.|$)"
)
_RETIRED_PORTFOLIO_RISK_GROUP = re.compile(
    r"(?:^|\.)portfolio\.(hsl|unstuck|loss_gate)(?:\.|$)"
)
_RETIRED_UNSTUCK_SIZE = re.compile(
    r"(?:^|[._])unstuck[._](?:close_fraction|close_pct)(?:[.\[]|$)"
)
_RETIRED_MEMORY_KEYS = frozenset({"unstuck_memory_ema_span_minutes", "loss_gate_memory_ema_span_minutes"})


def reject_retired_risk_path(path):
    if _RETIRED_UNSTUCK_SIZE.search(path) or path in {"close_fraction", "close_pct"}:
        raise ValueError(
            f"{path}: unstuck.close_fraction was removed. Use risk.unstuck.enabled for "
            "permission and risk.unstuck.exposure_trigger_ratio for the exposure target."
        )
    if _RETIRED_RISK_GROUP.search(path):
        raise ValueError(f"{path}: directional HSL and unstuck paths now require the risk group")
    if _RETIRED_PORTFOLIO_RISK_GROUP.search(path) or path.rsplit(".", 1)[-1] in _RETIRED_MEMORY_KEYS:
        raise ValueError(
            f"{path}: use bot.portfolio.risk.hsl for HSL and "
            "bot.portfolio.risk.loss_realization for the shared span and explicit loss gate"
        )


def reject_retired_v9_fields(config, *, additional_inputs=()):
    """Also protect sparse config exports from silently deleting old authority."""
    from .shared_policy import COIN_SOURCE_FIELDS, LIVE_POLICY_PATHS
    from config.field_registry import LIVE_OPERATIONAL_PATHS

    from .operational_live import RELEASED_V8_LIVE_OPERATIONAL_PATHS

    from .additive_volatility import reject_pre_additive_volatility_fields

    additional_inputs = tuple(additional_inputs)
    reject_pre_additive_volatility_fields(config, additional_inputs=additional_inputs)
    moved = (*LIVE_POLICY_PATHS, "filter_by_min_effective_cost", *COIN_SOURCE_FIELDS)
    moved_pattern = re.compile(
        r"(?:^|\.)live\.(?:" + "|".join(map(re.escape, moved)) + r")(?:$|\.)"
    )
    operational_pattern = re.compile(
        r"(?:^|\.)live\.(?:"
        + "|".join(map(re.escape, sorted(set(LIVE_OPERATIONAL_PATHS) | set(RELEASED_V8_LIVE_OPERATIONAL_PATHS))))
        + r")(?:$|\.)"
    )
    def moved_live_path(value):
        return moved_pattern.search(value)

    for node in (config, *additional_inputs):
        for path, key, value in _walk(node):
            name = str(key)
            reject_retired_risk_path(path)
            if isinstance(value, str) and "fixed_params" in path:
                reject_retired_risk_path(value)
            operational = operational_pattern.search(path) or (
                isinstance(value, str)
                and "fixed_params" in path
                and operational_pattern.search(value)
            )
            if operational:
                raise ValueError(
                    f"{path} uses an ungrouped live field; final canonical {V9_SCHEMA_VERSION} "
                    f"requires operational groups. Convert versioned v8 with {MIGRATION_COMMAND}"
                )
            if moved_live_path(path) or (isinstance(value, str) and "fixed_params" in path and moved_live_path(value)):
                raise ValueError(f"{path} uses retired live-owned bot policy; final canonical {V9_SCHEMA_VERSION} requires bot ownership. Convert versioned v8 with {MIGRATION_COMMAND}")
            leaf = name.split(".")[-1]
            if (leaf in {"hsl_signal_mode", "max_realized_loss_pct", "lookback_ema_span_minutes", "auto_gs", "liquidation_threshold", "n_positions", "total_exposure_entry_gate_enabled", "risk_twel_entry_gate_enabled", "forager_volume_drop_pct", "filter_volume_drop_pct"}
                    or (leaf == "ema_span_minutes" and "hsl" in path)
                    or (leaf == "volume_drop_pct" and "forager" in path)
                    or (leaf == "threshold" and "unstuck" in path)):
                raise ValueError(f"{path} is retired; final canonical {V9_SCHEMA_VERSION} requires the v9 layout. Convert versioned v8 with {MIGRATION_COMMAND}")
            if (
                "pnls_max_lookback_days" in name
                or "realized_loss_gate_lookback_minutes" in name
                or "restart_after_red_policy" in name
                or "hsl_engine" in name
                or _retired_control(path, key)
            ):
                raise ValueError(f"{path} is removed in v9; use {MIGRATION_COMMAND}")
            if isinstance(value, str) and "fixed_params" in path:
                if (
                    "pnls_max_lookback_days" in value or "restart_after_red_policy" in value
                    or "realized_loss_gate_lookback_minutes" in value
                ):
                    raise ValueError(f"{path} targets a removed v9 field; use {MIGRATION_COMMAND}")
                selected = value.rsplit(".", 1)[-1].strip().removeprefix("long_").removeprefix("short_")
                if selected in _RETIRED_RMS_SELECTOR_LEAVES:
                    raise ValueError(f"{path} targets retired selector {value!r}. Use the rms_directionality fields.")
            if name.split(".")[-1] == "hsl_signal_mode" and value == "unified":
                raise ValueError(f"{path}=unified is removed in v9; use {MIGRATION_COMMAND}")


def _validate_legacy_gate_window(value, path, *, days=False):
    """Validate retired input without interpreting it as exponential memory."""
    if days and isinstance(value, str) and value.strip().lower() == "all":
        return
    if isinstance(value, bool):
        raise ValueError(f"{path} must be a finite legacy duration")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path} must be a finite legacy duration") from exc
    milliseconds = number * (86_400_000.0 if days else 60_000.0)
    if not math.isfinite(number) or (number < 0.0 and (days or number != -1.0)):
        all_history = "'all'" if days else "-1"
        raise ValueError(f"{path} must be >= 0, or {all_history} for legacy all history")
    if not math.isfinite(milliseconds) or round(milliseconds) > (1 << 63) - 1:
        raise ValueError(f"{path} must fit in signed 64-bit milliseconds")


def _realized_gate_migration_contexts(config, *, require_span=True):
    """Inspect only global gate consumers, including dormant authored scenarios.

    Coin-file global fields are not an allowed coin patch. Their migration uses
    private caller state to skip this audit; the complete authored configuration
    is always audited separately before canonical validation.
    """
    from config.scenario_overrides import normalize_scenario_overrides

    live = config.get("live", {})
    root = (live.get("max_realized_loss_pct", 1.0), live.get("lookback_ema_span_minutes"))

    def overlay(base, overrides):
        patch = normalize_scenario_overrides(overrides)
        return (patch.get("live.max_realized_loss_pct", base[0]),
                patch.get("live.lookback_ema_span_minutes", base[1]))

    optimized = overlay(root, config.get("optimize", {}).get("fixed_runtime_overrides"))
    contexts = [("root", root), ("optimize.fixed_runtime_overrides", optimized)]
    for prefix, container in (("backtest", config.get("backtest", {})),
                              ("backtest.suite", config.get("backtest", {}).get("suite", {}))):
        if not isinstance(container, dict):
            continue
        for index, scenario in enumerate(container.get("scenarios", [])):
            for suffix, base in (("", root), (" + fixed_runtime_overrides", optimized)):
                contexts.append((f"{prefix}.scenarios[{index}]{suffix}",
                                 overlay(base, scenario.get("overrides"))))
    active = []
    for path, (raw_fraction, span) in contexts:
        if isinstance(raw_fraction, bool):
            raise ValueError(f"{path}: live.max_realized_loss_pct must be a finite number")
        try:
            fraction = float(raw_fraction)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: live.max_realized_loss_pct must be finite") from exc
        if not math.isfinite(fraction) or fraction < 0.0:
            raise ValueError(f"{path}: live.max_realized_loss_pct must be finite and >= 0")
        if fraction < 1.0:
            if span is None and require_span:
                raise ValueError(
                    f"{path}: active realized-loss gate requires an explicit "
                    "--lookback-ema-span-minutes choice or authored shared span"
                )
            if span is not None:
                span = normalize_lookback_ema_span_minutes(span)
            active.append(dict(context=path, max_realized_loss_pct=fraction,
                               lookback_ema_span_minutes=span))
    return active


def _require_gate_ack(config, acknowledge):
    contexts = _realized_gate_migration_contexts(config)
    if contexts and not acknowledge:
        raise ValueError(
            f"{contexts[0]['context']}: active max_realized_loss_pct changes from rolling "
            "history to shared decaying realized memory; requires "
            "--acknowledge-realized-loss-gate-memory-change and fresh backtests"
        )
    return contexts


def _migration_source_version(version):
    if version == V9_SCHEMA_VERSION:
        return version
    match = _VERSION.fullmatch(version.strip()) if isinstance(version, str) else None
    if match is None or int(match[1]) != 8:
        raise ValueError("migrate-config-v9 requires versioned v8 or final canonical v9")
    from .released_v8 import require_released_v8_schema_version

    return require_released_v8_schema_version(version)


def _require_v8_0_inline_coin_override(patch, path):
    """Keep v8.0's hydrated file policy and ignored inline fields explicit."""
    if not isinstance(patch, dict):
        return
    if patch.get("override_config_path"):
        raise ValueError(
            f"{path}.override_config_path uses v8.0.0 hydrated coin-file semantics. "
            "Materialize the effective inline overrides with the v8.0.0 loader "
            "or re-author them explicitly. See docs/v8_to_v9_migration.md."
        )
    bot = patch.get("bot")
    if not isinstance(bot, dict):
        return
    from .final_v9 import canonical_released_v8_path

    for side in ("long", "short"):
        for field, _, value in _walk(bot.get(side), f"bot.{side}"):
            if isinstance(value, dict) and not value:
                continue
            local = canonical_released_v8_path(tuple(field.split(".")))[2:]
            if (
                local[0] in {"hsl", "entry_cooldown"}
                or local[0].startswith("hsl_")
                or local in {
                    ("unstuck", "ema_gating_enabled"),
                    ("unstuck", "ema_span_0_minutes"), ("unstuck", "ema_span_1_minutes"),
                }
            ):
                raise ValueError(
                    f"{path}.{field} was not an effective coin override in v8.0.0. "
                    "Materialize the old effective inline policy or author this setting "
                    "deliberately in the v9 configuration."
                )


def _hsl_policy_facts(*layers):
    """Overlay explicit restart_after_red_policy layers without resolving same-layer aliases."""
    facts = {}
    for layer in layers:
        layer_facts = {}
        for path, _, value in _walk(layer):
            parts = _semantic_hsl_path(path)
            if parts[-2:] == ("hsl", "restart_after_red_policy") and "bounds" not in parts:
                layer_facts.setdefault(parts[:-1], []).append((path, value))
        facts.update({block: tuple(entries) for block, entries in layer_facts.items()})
    return facts


def _extract_hsl_layer(node, *, prefix="", skip_downstream=False):
    enabled = {}
    policies = {}
    coins = set()
    replaced_prefixes = set()
    signal_mode = None
    if not isinstance(node, dict):
        return enabled, policies, coins, replaced_prefixes, signal_mode
    if not skip_downstream:
        from config.scenario_overrides import normalize_scenario_overrides

        for key, value in normalize_scenario_overrides(node).items():
            parts = tuple(part.strip() for part in key.split("."))
            if parts[:1] in {("long",), ("short",), ("hsl",)}:
                parts = ("bot", *parts)
            if key == "live.coin_flags":
                replaced_prefixes.add(("coin_overrides",))
            if isinstance(value, dict):
                replaced_prefixes.add(parts)
    for path, _, value in _walk(node, prefix):
        parts = _semantic_hsl_path(path)
        if skip_downstream and (
            parts[:2] == ("backtest", "scenarios")
            or parts[:3] == ("backtest", "suite", "scenarios")
            or parts[:2] == ("optimize", "fixed_runtime_overrides")
        ):
            continue
        if "bounds" in parts:
            continue
        rel = parts
        if prefix:
            prefix_parts = tuple(re.sub(r"\[(\d+)\]", r".\1", prefix).split("."))
            if rel[:len(prefix_parts)] == prefix_parts:
                rel = rel[len(prefix_parts):]
        if rel[:1] in {("long",), ("short",), ("hsl",)}:
            rel = ("bot", *rel)
        if rel == ("live", "hsl_signal_mode") and isinstance(value, str):
            signal_mode = value.strip().lower()
        if rel[:1] == ("coin_overrides",) and len(rel) >= 2:
            coins.add(rel[1])
        if rel[-2:] == ("hsl", "enabled"):
            enabled.setdefault(rel[:-1], []).append(value)
        elif rel[-2:] == ("hsl", "restart_after_red_policy"):
            policies.setdefault(rel[:-1], []).append((path, value))
    return (
        {k: tuple(v) for k, v in enabled.items()},
        {k: tuple(v) for k, v in policies.items()},
        coins,
        replaced_prefixes,
        signal_mode,
    )


def _analyze_effective_hsl_policies(
    config,
    *,
    extra_enablement=None,
    extra_policies=None,
    override_policies=None,
    default_signal_mode=None,
    legacy_default_threshold=False,
    revised_hsl_engine=False,
):
    """Resolve effective (enabled, restart_after_red_policy) in every runtime context."""
    root_en, root_pol, root_coins, _, root_mode = _extract_hsl_layer(config, skip_downstream=True)
    if isinstance(default_signal_mode, str):
        root_mode = default_signal_mode.strip().lower()
    for key, values in (extra_enablement or {}).items():
        if key[-2:] == ("hsl", "enabled"):
            block = key[:-1]
            root_en[block] = tuple(values)
            if block[:1] == ("coin_overrides",) and len(block) >= 2:
                root_coins.add(block[1])
    for block, entries in (extra_policies or {}).items():
        root_pol.setdefault(block, tuple(entries))
        if block[:1] == ("coin_overrides",) and len(block) >= 2:
            root_coins.add(block[1])
    for block, entries in (override_policies or {}).items():
        root_pol[block] = tuple(entries)
        if block[:1] == ("coin_overrides",) and len(block) >= 2:
            root_coins.add(block[1])

    root_layer = (root_en, root_pol, root_coins, set(), root_mode)
    contexts = [[root_layer]]

    optimize = config.get("optimize") if isinstance(config.get("optimize"), dict) else {}
    fixed = optimize.get("fixed_runtime_overrides")
    fixed_layer = None
    if isinstance(fixed, dict) and fixed:
        fixed_layer = _extract_hsl_layer(fixed, prefix="optimize.fixed_runtime_overrides")
    enable_overrides = optimize.get("enable_overrides") or []
    mirror_short = isinstance(enable_overrides, list) and "mirror_short_from_long" in enable_overrides

    def _mirror_layer(base_layers):
        long_key = ("bot", "long", "hsl")
        short_key = ("bot", "short", "hsl")
        mirrored_en = {}
        mirrored_pol = {}
        for layer_en, _, _, replaced_prefixes, _ in reversed(base_layers):
            if long_key in layer_en:
                mirrored_en[short_key] = layer_en[long_key]
                break
            if any(long_key[:len(p)] == p for p in replaced_prefixes):
                break
        for _, layer_pol, _, replaced_prefixes, _ in reversed(base_layers):
            if long_key in layer_pol:
                mirrored_pol[short_key] = layer_pol[long_key]
                break
            if any(long_key[:len(p)] == p for p in replaced_prefixes):
                break
        return (mirrored_en, mirrored_pol, set(), {short_key}, None)

    opt_base = None
    if fixed_layer is not None or mirror_short:
        opt_base = [root_layer]
        if fixed_layer is not None:
            opt_base.append(fixed_layer)
        if mirror_short:
            opt_base.append(_mirror_layer(opt_base))
        contexts.append(opt_base)

    backtest = config.get("backtest") if isinstance(config.get("backtest"), dict) else {}
    for prefix, container in (("backtest", backtest), ("backtest.suite", backtest.get("suite"))):
        if not isinstance(container, dict):
            continue
        for index, scenario in enumerate(container.get("scenarios", [])):
            if not isinstance(scenario, dict):
                continue
            overrides = scenario.get("overrides")
            if not isinstance(overrides, dict) or not overrides:
                continue
            scen_layer = _extract_hsl_layer(overrides, prefix=f"{prefix}.scenarios[{index}].overrides")
            contexts.append([root_layer, scen_layer])
            if opt_base is not None:
                contexts.append([*opt_base, scen_layer])

    active_threshold_paths = set()
    active_invalid_revised_paths = []
    active_revised_scope_paths = set()
    inactive_revised_null_paths = set()

    for layers in contexts:
        coins = set()
        effective_mode = "coin"
        for _, _, layer_coins, replaced_prefixes, layer_mode in layers:
            if layer_mode is not None:
                effective_mode = layer_mode
            if ("coin_overrides",) in replaced_prefixes:
                coins = set(layer_coins)
            else:
                coins |= layer_coins
        portfolio_scope = effective_mode in {"unified", "portfolio"}
        targets = [("bot", "hsl"), ("bot", "long", "hsl"), ("bot", "short", "hsl")]
        for coin in sorted(coins):
            targets.append(("coin_overrides", coin, "bot", "long", "hsl"))
            targets.append(("coin_overrides", coin, "bot", "short", "hsl"))

        for target in targets:
            lookup_chain = [target]
            if target[:1] == ("coin_overrides",) and len(target) > 2:
                lookup_chain.append(target[2:])

            target_active_in_revised = (
                (target == ("bot", "hsl")) if portfolio_scope else (target != ("bot", "hsl"))
            )
            policy_entries = None
            for candidate in lookup_chain:
                for _, layer_pol, _, replaced_prefixes, _ in reversed(layers):
                    if candidate in layer_pol:
                        policy_entries = layer_pol[candidate]
                        break
                    if any(candidate[:len(p)] == p for p in replaced_prefixes):
                        break
                if policy_entries is not None:
                    break
            if revised_hsl_engine and policy_entries:
                for authored_path, val in policy_entries:
                    if target_active_in_revised:
                        active_revised_scope_paths.add(authored_path)
                    elif val is None:
                        inactive_revised_null_paths.add(authored_path)

            enabled_facts = None
            for candidate in lookup_chain:
                for layer_en, _, _, replaced_prefixes, _ in reversed(layers):
                    if candidate in layer_en:
                        enabled_facts = layer_en[candidate]
                        break
                    if any(candidate[:len(p)] == p for p in replaced_prefixes):
                        break
                if enabled_facts is not None:
                    break
            is_active = enabled_facts is not None and any(v is not False for v in enabled_facts)
            if not is_active:
                continue

            if not policy_entries:
                if revised_hsl_engine and target_active_in_revised:
                    active_invalid_revised_paths.append(".".join((*target, "restart_after_red_policy")))
                continue
            for authored_path, val in policy_entries:
                norm = val.strip().lower() if isinstance(val, str) else None
                if legacy_default_threshold and (val is None or norm == "threshold"):
                    active_threshold_paths.add(authored_path)
                if revised_hsl_engine and target_active_in_revised and (
                    val is None or norm not in {"always", "never"}
                ):
                    active_invalid_revised_paths.append(authored_path)

    return (
        active_threshold_paths,
        active_invalid_revised_paths,
        inactive_revised_null_paths - active_revised_scope_paths,
    )


def _is_revised_hsl_engine(config, schema_version):
    if schema_version not in {"v8.4.0", "v8.5.0"}:
        return False
    live = config.get("live")
    engine = live.get("hsl_engine") if isinstance(live, dict) else None
    return isinstance(engine, str) and engine.strip().lower() == "revised"


def migrate_v8_to_v9(
    source,
    *,
    memory_span_minutes=None,
    memory_span_choices=None,
    acknowledge_never_removal=False,
    acknowledge_realized_loss_gate_memory_change=False,
    acknowledge_search_backend_change=False,
    metric_replacements=None,
    acknowledge_metric_formula_change=False,
    _null_policy_enablement=None,
    _coin_patch=False,
    _revised_hsl_engine=None,
    _coin_policy_facts=None,
    _overriding_policy_facts=None,
    _hsl_signal_mode=None,
    best_effort=False,
    _guess_log_prefix="",
    base_config_path="",
):
    """Transform authored policy without importing simulation or exchange runtimes.

    The caller materializes referenced overrides first and canonically validates
    the result afterwards. Choice keys are exact authored paths from diagnostics.
    Risk-window bounds require explicit editing instead of guessed conversion.
    """
    if not isinstance(source, dict):
        raise TypeError("configuration must be a mapping")
    from config.authored import _METADATA_KEYS

    payload = source.get("config") if "bot" not in source else source
    if not isinstance(payload, dict) or not isinstance(payload.get("bot"), dict):
        raise ValueError("expected a v8 or v9 bot configuration")
    result = deepcopy(payload)
    version = result.get("config_version")
    schema_version = _migration_source_version(version)
    inferred_changes = []
    if best_effort and not _coin_patch:
        from .best_effort_v9 import record_envelope_metadata, remove_result_metadata
        from config.result_records import RESULT_METADATA_KEYS

        wrapped = payload is not source
        wrapped_result = wrapped and (
            version != V9_SCHEMA_VERSION or not RESULT_METADATA_KEYS.isdisjoint(source)
            or not RESULT_METADATA_KEYS.isdisjoint(result)
        )
        if wrapped_result:
            record_envelope_metadata(source, inferred_changes)
        remove_result_metadata(
            result, inferred_changes, wrapped=wrapped_result, path_prefix="config." if wrapped else "",
            base_config_path=base_config_path, recognized_only=version == V9_SCHEMA_VERSION,
        )
    from .additive_volatility import convert_pre_additive_volatility_config, nest_converted_volatility_bounds

    additive_warnings = []
    if version == V9_SCHEMA_VERSION:
        if _coin_patch:
            # The file extractor validates this sparse document before selection.
            # Only the assembled parent knows each coin's effective distance base.
            return MigrationResult(result, inferred_changes, ())
        result, _, _, did_convert = convert_pre_additive_volatility_config(
            result, changes=inferred_changes, warnings=additive_warnings, from_v8=False,
        )
        if did_convert:
            nest_converted_volatility_bounds(result, inferred_changes)
        require_v9_runtime_config(result)
        from config.authored import validate_authored_config
        from config.schema import get_template_config

        validate_authored_config(result, get_template_config())
        if memory_span_minutes is not None and normalize_lookback_ema_span_minutes(
            memory_span_minutes
        ) != result.get("bot", {}).get("portfolio", {}).get("risk", {}).get("loss_realization", {}).get("memory_ema_span_minutes"):
            raise ValueError("already-v9 configuration has a different memory span; edit it explicitly")
        if memory_span_choices:
            raise ValueError("memory-span choices do not apply to an already-v9 configuration")
        if metric_replacements:
            raise ValueError("metric replacements apply only to versioned v8 migration")
        return MigrationResult(result, inferred_changes, tuple(additive_warnings))
    for path, _, _ in _walk(result):
        if re.search(r"(?:^|\.)bot\.(?:global|long|short)\.enabled$", path):
            raise ValueError(f"{path} is not a released-v8 field; activation is chosen and reported by migration")
    from .final_v9 import reject_v8_alias_conflicts
    from .released_v8 import PRE_V86_SCHEMA_VERSIONS

    if schema_version == "v8.0.0" and not _coin_patch:
        coin_overrides = result.get("coin_overrides")
        live = result.get("live")
        if not coin_overrides and isinstance(live, dict) and live.get("coin_flags"):
            from .released_v8_coin_flags import parse_released_v8_coin_flags

            coin_overrides = parse_released_v8_coin_flags(result)
        if isinstance(coin_overrides, dict):
            for coin, patch in coin_overrides.items():
                _require_v8_0_inline_coin_override(patch, f"coin_overrides.{coin}")
    reject_v8_alias_conflicts(result)
    pre_v86 = schema_version in PRE_V86_SCHEMA_VERSIONS
    revised_hsl_engine = (
        bool(_revised_hsl_engine)
        if _revised_hsl_engine is not None
        else _is_revised_hsl_engine(result, schema_version)
    )
    # Default hydration cannot authorize removing an explicitly null restart
    # policy: that audit needs the original authored enablement facts.
    enablement = _hsl_enablement_facts(result)
    if not _coin_patch:
        from .released_v8 import (
            materialize_released_v8_minimum_cost_defaults,
            materialize_released_v8_bot_defaults,
        )
        from .final_v9 import replace_retired_metrics

        materialize_released_v8_minimum_cost_defaults(result, changes=inferred_changes)
        materialize_released_v8_bot_defaults(
            result,
            changes=inferred_changes,
            revised_hsl_engine=revised_hsl_engine,
        )
        metric_changes = inferred_changes
        replace_retired_metrics(result, replacements=metric_replacements,
                                acknowledge=acknowledge_metric_formula_change, changes=metric_changes,
                                best_effort=best_effort)
    else:
        metric_changes = []
    if best_effort and memory_span_minutes is None and not _coin_patch:
        requested = result.get("live", {}).get("lookback_ema_span_minutes")
        if requested is None and _realized_gate_migration_contexts(result, require_span=False):
            raise ValueError("active realized-loss gate requires an explicit --lookback-ema-span-minutes choice")
        from .best_effort_v9 import infer_memory_span

        live = result.get("live", {})
        memory_span_minutes = live.get("lookback_ema_span_minutes")
        if memory_span_minutes is None:
            memory_span_minutes = infer_memory_span(
                live.get("pnls_max_lookback_days"), "live.pnls_max_lookback_days", metric_changes,
                missing="pnls_max_lookback_days" not in live,
            )
    if memory_span_minutes is None and not _coin_patch:
        raise ValueError(
            "v8 risk memory is not equivalent to an EMA span; explicitly choose "
            "--lookback-ema-span-minutes and re-tune HSL/unstuck"
        )
    authored_span = (None if _coin_patch else
                     result.get("live", {}).get("lookback_ema_span_minutes"))
    root_span = (normalize_lookback_ema_span_minutes(memory_span_minutes)
                 if memory_span_minutes is not None else
                 normalize_lookback_ema_span_minutes(authored_span)
                 if authored_span is not None else None)
    if authored_span is not None and root_span != normalize_lookback_ema_span_minutes(authored_span):
        raise ValueError("authored live.lookback_ema_span_minutes conflicts with migration choice")
    choices = dict(memory_span_choices or {})
    independent_choices = {
        path: normalize_lookback_ema_span_minutes(value, field=path)
        for path, value in choices.items()
        if path.endswith(".memory_ema_span_minutes") and path.startswith("bot.")
    }
    choices = {path: value for path, value in choices.items() if path not in independent_choices}
    used_choices = set()
    changes = metric_changes

    # Read enablement before the visitor removes authored leaves. Keep duplicate
    # flat/grouped spellings visible: conflicting facts are ambiguous, not a
    # reason to choose whichever dictionary key happened to be visited first.
    # Referenced partial files need root -> file -> inline provenance before
    # filtering/canonicalization merges aliases. Only the tool supplies this
    # private exact-path context; no inherited leaf is added to the output.
    enablement.update(_null_policy_enablement or {})
    legacy_default_threshold = pre_v86 and not revised_hsl_engine
    active_threshold_paths, active_invalid_revised_paths, inactive_revised_null_paths = (
        _analyze_effective_hsl_policies(
            result,
            extra_enablement=_null_policy_enablement,
            extra_policies=_coin_policy_facts,
            override_policies=_overriding_policy_facts,
            default_signal_mode=_hsl_signal_mode,
            legacy_default_threshold=legacy_default_threshold,
            revised_hsl_engine=revised_hsl_engine,
        )
    )
    if active_invalid_revised_paths:
        raise ValueError(
            f"{active_invalid_revised_paths[0]} has no v9 policy equivalent; remove it explicitly"
        )

    def _split_hsl_policy_path(path):
        parts = _semantic_hsl_path(path)
        if parts[-2:] != ("hsl", "restart_after_red_policy") or "bounds" in parts:
            return None, None
        relative = (*parts[:-1], "enabled")
        context = ()
        if relative[:2] == ("backtest", "scenarios") and relative[3:4] == ("overrides",):
            context, relative = relative[:4], relative[4:]
        elif relative[:3] == ("backtest", "suite", "scenarios") and relative[4:5] == ("overrides",):
            context, relative = relative[:5], relative[5:]
        elif relative[:2] == ("optimize", "fixed_runtime_overrides"):
            context, relative = relative[:2], relative[2:]
        return context, relative

    def _enablement_candidates(context, relative):
        candidates = [(*context, *relative)]
        if relative[:1] == ("coin_overrides",) and len(relative) > 2:
            # A coin policy inherits its side's global policy. A scenario coin
            # map replaces the authored coin map, so do not revive an old coin
            # patch when resolving a new scenario-local coin map.
            side_policy = relative[2:]
            if not context:
                candidates.append(relative)
            candidates.extend([(*context, *side_policy), side_policy])
        elif context:
            candidates.append(relative)
        return candidates

    def disabled_null_policy(path):
        context, relative = _split_hsl_policy_path(path)
        if relative is None:
            return False
        for candidate in _enablement_candidates(context, relative):
            values = enablement.get(candidate)
            if values is not None:
                return bool(values) and all(value is False for value in values)
        return False

    def record(path, old, new, reason):
        # A structural conversion must not relabel an earlier inferred choice.
        if any(item.get("best_effort") and item["path"] == path for item in changes):
            return
        changes.append(dict(path=path, old=deepcopy(old), new=deepcopy(new), reason=reason))

    def visit(node, path=""):
        if isinstance(node, list):
            for index, child in enumerate(node):
                visit(child, f"{path}[{index}]")
            return
        if not isinstance(node, dict):
            return
        for key in list(node):
            if not path and key in _METADATA_KEYS:
                del node[key]
                continue
            value = node[key]
            current = f"{path}.{key}" if path else str(key)
            if (best_effort or pre_v86) and str(key).split(".")[-1] in {
                "we_excess_allowance_mode", "risk_we_excess_allowance_mode",
            }:
                if not isinstance(value, str) or value.strip().lower() != "bounded":
                    raise ValueError(f"{current}: only retired bounded allowance mode can be removed automatically")
                del node[key]
                reason = "remove retired bounded-mode selector; v9 always uses bounded excess allowance"
                if pre_v86:
                    record(current, value, None, reason)
                else:
                    from .best_effort_v9 import record_guess

                    record_guess(changes, current, value, None, reason, log_prefix=_guess_log_prefix)
                continue
            if _retired_control(current, key):
                del node[key]
                record(current, value, None, "retired HSL control; v9 uses current RED and finite cooldown")
                continue
            if key == "fixed_params" and isinstance(value, list):
                if any(isinstance(item, str) and (
                    "pnls_max_lookback_days" in item or "restart_after_red_policy" in item
                    or "realized_loss_gate_lookback_minutes" in item
                ) for item in value):
                    raise ValueError(f"{current} targets removed v8 fields; edit selectors explicitly")
            if "restart_after_red_policy" in str(key):
                parts = _semantic_hsl_path(current)
                legacy_hsl_restart = (
                    pre_v86 and not revised_hsl_engine
                    and parts[-2:] == ("hsl", "restart_after_red_policy")
                    and "bounds" not in parts
                )
                if value is None and not legacy_hsl_restart and (
                    disabled_null_policy(current) or current in inactive_revised_null_paths
                ):
                    del node[key]
                    record(current, value, None, "removed null restart field from a disabled v8 HSL policy")
                    continue
                policy = value.strip().lower() if isinstance(value, str) else None
                if legacy_hsl_restart and value is None:
                    policy = "threshold"
                threshold = legacy_hsl_restart and policy == "threshold"
                if policy not in {"always", "never"} and not threshold:
                    raise ValueError(f"{current} has no v9 policy equivalent; remove it explicitly")
                permanent_halt = policy == "never" or (threshold and current in active_threshold_paths)
                if permanent_halt and not acknowledge_never_removal:
                    raise ValueError(
                        f"{current}={policy} requires --acknowledge-permanent-stop-removal "
                        "(--acknowledge-never-removal). V9 resumes after finite cooldown "
                        "and ordinary admission gates."
                    )
                if permanent_halt:
                    record(current, value, None,
                           "explicitly acknowledged permanent stop removal; v9 resumes after finite cooldown")
                elif threshold:
                    record(current, value, None, "removed dormant legacy threshold restart policy")
                else:
                    record(current, value, None, "removed restart policy; only finite cooldown remains")
                del node[key]
                continue
            if "hsl_engine" in str(key):
                del node[key]
                record(current, value, None, "removed retired HSL engine selector")
                continue
            if "pnls_max_lookback_days" in str(key):
                if ".bounds" in current or ".fixed_params" in current or isinstance(value, (list, dict)):
                    raise ValueError(
                        f"{current} requires explicit new live.lookback_ema_span_minutes bounds; "
                        "days-to-minutes conversion is not equivalent risk policy"
                    )
                if _coin_patch:
                    _validate_legacy_gate_window(value, current, days=True)
                    del node[key]
                    record(current, value, None, "removed global memory field from a coin-only document")
                    continue
                if current == "live.pnls_max_lookback_days":
                    span = root_span
                elif current in choices:
                    span = normalize_lookback_ema_span_minutes(choices[current])
                    used_choices.add(current)
                elif best_effort and not _realized_gate_migration_contexts(result, require_span=False):
                    from .best_effort_v9 import infer_memory_span

                    span = infer_memory_span(value, current, changes)
                else:
                    raise ValueError(f"{current} requires --memory-span '{current}=MINUTES'")
                _validate_legacy_gate_window(value, current, days=True)
                new_key = str(key).replace("pnls_max_lookback_days", "lookback_ema_span_minutes")
                if new_key.startswith("live_"):
                    new_key = "live." + new_key.removeprefix("live_")
                if new_key in node:
                    raise ValueError(f"{current} conflicts with an authored v9 risk field")
                node[new_key] = span
                del node[key]
                record(current, value, {new_key: span},
                       "explicit shared decaying-memory choice; no rolling-window equivalence")
                continue
            if "realized_loss_gate_lookback_minutes" in str(key):
                if ".bounds" in current or isinstance(value, (list, dict)):
                    raise ValueError(f"{current} is retired; choose shared-span bounds explicitly")
                _validate_legacy_gate_window(value, current)
                del node[key]
                record(current, value, None,
                       "retired rolling gate window; gate shares the existing exponential span")
                continue
            if (str(key).split(".")[-1] == "hsl_signal_mode" and
                    isinstance(value, str) and value.strip().lower() == "unified"):
                node[key] = "portfolio"
                record(current, value, "portfolio", "canonical scope rename")
            else:
                visit(value, current)

    visit(result)
    unused = set(choices) - used_choices
    if unused:
        raise ValueError(f"unused memory-span choices: {', '.join(sorted(unused))}")
    live = result.setdefault("live", {})
    if (not _coin_patch and root_span is not None and "lookback_ema_span_minutes" in live
            and live["lookback_ema_span_minutes"] != root_span):
        raise ValueError("authored live.lookback_ema_span_minutes conflicts with migration choice")
    if not _coin_patch and root_span is not None and "lookback_ema_span_minutes" not in live:
        live["lookback_ema_span_minutes"] = root_span
        record("live.lookback_ema_span_minutes", None, root_span, "materialized shared v9 memory span")
    if not _coin_patch:
        active_contexts = _require_gate_ack(result, acknowledge_realized_loss_gate_memory_change)
        if active_contexts:
            record("live.max_realized_loss_pct", None, active_contexts,
                   "acknowledged shared realized-loss memory in every effective authored context")
    result["config_version"] = V9_SCHEMA_VERSION
    record("config_version", version, V9_SCHEMA_VERSION, "explicit v9 schema migration")
    from .final_v9 import finalize_v8_layout

    result = finalize_v8_layout(result, span=None if _coin_patch else root_span, changes=changes,
                                schema_version=schema_version,
                                acknowledge_search_backend_change=acknowledge_search_backend_change,
                                sparse=_coin_patch, best_effort=best_effort, base_config_path=base_config_path)
    if not _coin_patch:
        from .released_v8 import (
            materialize_released_v8_research_defaults,
            normalize_released_v8_position_counts,
        )

        materialize_released_v8_research_defaults(
            result, changes=changes, schema_version=schema_version,
        )
        normalize_released_v8_position_counts(result, changes=changes)
        # Released v8 used numeric capacity/search bounds as entry activation.
        # Preserve those values and reachability rather than infer a boolean
        # from a currently dormant side. New v9 documents default to disabled.
        for side in ("long", "short"):
            result.setdefault("bot", {}).setdefault(side, {})["enabled"] = True
            record(f"bot.{side}.enabled", None, True,
                   "released-v8 entry permission retained for numeric capacity and optimizer reachability; "
                   "zero capacity still prevents entries without suppressing existing held-position management")
        from .released_v8 import materialize_released_v8_optimizer_bounds

        materialize_released_v8_optimizer_bounds(result, changes=changes, schema_version=schema_version)
    from config.authored import validate_authored_config
    from config.schema import get_template_config

    from .released_v8_risk import finalize_released_risk, finalize_risk_report

    finalize_released_risk(result, record)
    finalize_risk_report(changes)
    for path, value in independent_choices.items():
        parts = path.split(".")
        target = result
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f"{path} is not an active canonical memory policy")
            target = target[part]
        if parts[-1] not in target:
            raise ValueError(f"{path} is not an active canonical memory policy")
        previous = target[parts[-1]]
        target[parts[-1]] = value
        record(path, previous, value, "explicit independent memory-span choice")
    if not _coin_patch:
        from config.strategy import sync_canonical_strategy_config

        result, _, _, _ = convert_pre_additive_volatility_config(
            result, changes=changes, warnings=additive_warnings, from_v8=True,
        )
        nest_converted_volatility_bounds(result, changes)
        sync_canonical_strategy_config(result)
        validate_authored_config(result, get_template_config())
        require_v9_runtime_config(result)
    return MigrationResult(
        result,
        changes,
        ("HSL ratios, drawdown memory, cooldown and unstuck replenishment changed. "
         "HSL uses equity memory and both realized-loss policies share one memory span. "
         "Re-tune spans/allowances/bounds and freshly evaluate every seed; old fitness/checkpoints are invalid.",
         *additive_warnings),
    )
