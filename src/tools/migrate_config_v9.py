"""Explicit offline v8 to final-v9 migration, with a diff and atomic private output."""

from argparse import ArgumentParser
from contextlib import contextmanager
from copy import deepcopy
import difflib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from threading import Event, Thread
from time import monotonic

from config.migrations.v9 import (
    MigrationResult, V9_SCHEMA_VERSION, _hsl_enablement_facts, _require_gate_ack,
    _realized_gate_migration_contexts,
    _migration_source_version, _require_v8_0_inline_coin_override, migrate_v8_to_v9,
)
from config.risk_memory import normalize_lookback_ema_span_minutes
from json_utils import json_dumps_streamlined


from config.access import get_optional_config_value

_PROGRESS_INTERVAL_SECONDS = 5.0


@contextmanager
def _slow_migration_progress():
    stage = "converting configuration"
    started = monotonic()
    finished = Event()

    def update(message):
        nonlocal stage
        stage = message

    def report():
        while not finished.wait(_PROGRESS_INTERVAL_SECONDS):
            sys.stderr.write(f"Migration still running ({monotonic() - started:.0f}s) — {stage}\n")
            sys.stderr.flush()

    reporter = Thread(target=report, daemon=True)
    reporter.start()
    try:
        yield update
    finally:
        finished.set()
        reporter.join()


def _released_path_context(config):
    """Resolve v8 selectors under their released active strategy, without aliases in loading."""
    bot = config.get("bot", {})
    portfolio_policy = bot.get("portfolio", {})
    kind = config.get("live", {}).get("strategy_kind", "trailing_martingale")
    return {**config, "bot": {**bot, "portfolio": {**portfolio_policy, "strategy_kind": kind}}}


def _audit_authored_patch_conflicts(config, overrides):
    """Compare released spellings before entry migrations can choose a value."""
    from config.param_paths import resolve_dotted_config_path
    from config.shared_bot import canonical_shared_bot_path_for_flat_key

    seen = {}
    path_context = _released_path_context(config)

    def visit(node, prefix=()):
        for key, value in node.items():
            parts = (*prefix, *str(key).split("."))
            if isinstance(value, dict):
                visit(value, parts)
                continue
            path = resolve_dotted_config_path(path_context, ".".join(parts))
            if path is None:
                continue
            if len(path) == 3 and path[0] == "bot" and path[1] in {"long", "short"}:
                path = canonical_shared_bot_path_for_flat_key(path[1], path[2]) or path
            if path[-2:] == ("risk", "entry_cooldown_minutes"):
                path = (*path[:-2], "entry_cooldown", "base_duration_minutes")
            if len(path) >= 2 and path[-2] == "trailing_martingale" and path[-1] in {"ema_span_0", "ema_span_1"}:
                path = (*path[:-1], "entry", path[-1])
            if path in seen and seen[path] != value:
                raise ValueError(f"override {'.'.join(parts)!r} conflicts with canonical path {'.'.join(path)}")
            seen[path] = value

    if overrides:
        visit(overrides)


def _restore_authored_export_inputs(exported, authored):
    """Keep dynamic dates, coin sources and inheritance after effective validation."""
    from config.schema import get_template_config

    defaults = get_template_config()["backtest"]
    for key in ("start_date", "end_date"):
        exported["backtest"][key] = deepcopy(authored.get("backtest", {}).get(key, defaults[key]))
    from config.universe import raw_side_universe_sources
    for key in ("approved_coins", "ignored_coins"):
        sources = raw_side_universe_sources(authored, key)
        for side, source in sources.items():
            exported["bot"][side]["universe"][key] = deepcopy(source)

    shared_universe = authored.get("bot", {}).get("global", {}).get("universe", {})
    if "approved_coins" in shared_universe:
        exported["bot"].setdefault("global", {}).setdefault("universe", {})["approved_coins"] = (
            deepcopy(shared_universe["approved_coins"]))

    if "filter_by_min_effective_cost" in authored.get("backtest", {}):
        exported["backtest"]["filter_by_min_effective_cost"] = authored["backtest"]["filter_by_min_effective_cost"]

    preserved_paths = {("backtest", "start_date"), ("backtest", "end_date"),
                       ("backtest", "filter_by_min_effective_cost"),
                       ("bot", "global", "universe", "approved_coins"),
                       *(("bot", side, "universe", key)
                         for side in ("long", "short") for key in ("approved_coins", "ignored_coins"))}

    def restore_patch(target, source, prefix=()):
        for key, value in source.items():
            parts = (*prefix, *key.split("."))
            if parts in preserved_paths:
                target[key] = deepcopy(value)
            elif isinstance(value, dict) and key in target and isinstance(target[key], dict):
                restore_patch(target[key], value, parts)

    restore_patch(exported["optimize"]["fixed_runtime_overrides"],
                  authored.get("optimize", {}).get("fixed_runtime_overrides", {}))
    for index, scenario in enumerate(authored.get("backtest", {}).get("scenarios", [])):
        target = exported["backtest"]["scenarios"][index]
        for key in ("start_date", "end_date"):
            if key in scenario:
                target[key] = deepcopy(scenario[key])
        restore_patch(target.get("overrides", {}), scenario.get("overrides", {}))


def _set_patch(config, overrides, *, authored=False, scenario=False):
    from config.param_paths import require_existing_config_path, resolve_dotted_config_path
    from config.scenario_overrides import normalize_scenario_overrides

    if authored:
        _audit_authored_patch_conflicts(config, overrides)
    if authored and scenario:
        from config.migrations.entry_cooldown import migrate_entry_cooldown
        from config.migrations.entry_ema import migrate_entry_ema_spans

        # Normalize released entry spellings only after their authored values
        # agree. Keep raw HSL facts for the separate authorization audit.
        context = deepcopy(config)
        context["backtest"] = {"scenarios": [{"overrides": deepcopy(overrides)}]}
        migrate_entry_cooldown(context)
        migrate_entry_ema_spans(context)
        overrides = context["backtest"]["scenarios"][0]["overrides"]

    seen = set()
    path_context = _released_path_context(config) if authored else config
    for selector, value in normalize_scenario_overrides(overrides).items():
        if scenario and (selector == "optimize" or selector.startswith("optimize.")):
            raise ValueError("scenario/runtime optimizer controls must be top-level optimize settings")
        path = (resolve_dotted_config_path(path_context, selector) if authored else
                require_existing_config_path(config, selector))
        if path is None:
            # Raw retired fields must survive until the explicit migration pass.
            path = tuple(selector.split("."))
        if path in seen:
            raise ValueError(f"override {selector!r} duplicates canonical path {'.'.join(path)}")
        seen.add(path)
        target = config
        for key in path[:-1]:
            target = target.setdefault(key, {})
            if not isinstance(target, dict):
                raise ValueError(f"override {selector!r} crosses a non-mapping")
        target[path[-1]] = deepcopy(value)


def _materialized_coin_patch(overrides, effective):
    """Resolve files without expanding a leaf replacement to whole-map authority.

    Scenarios run over both the ordinary and optimizer-fixed roots. Replacing
    their complete coin map with the ordinary effective map would erase fixed
    modes on unrelated coins. Preserve each authored replacement scope; a
    changed file reference necessarily replaces its materialized coin document.
    """
    roots = ("coin_overrides", "live.coin_flags")
    result = {
        key: value for key, value in overrides.items()
        if not any(key == root or key.startswith(root + ".") for root in roots)
    }
    if any(key == "live.coin_flags" or key.startswith("live.coin_flags.") for key in overrides):
        result["coin_overrides"] = deepcopy(effective["coin_overrides"])
        return result
    for key in overrides:
        parts = key.split(".")
        if parts[0] != "coin_overrides":
            continue
        if "override_config_path" in parts[2:]:
            parts = parts[:2]
        from config.migrations.final_v9 import released_runtime_selector
        from config.migrations.released_v8_risk import released_risk_path

        # A referenced coin file has already completed sparse conversion.
        # File-free released patches may still use their original spellings.
        released = released_runtime_selector(".".join(parts))
        final = released_risk_path(released)
        candidates = (parts, released.split("."), final.split("."))
        retired_size = released.endswith(".unstuck.close_fraction")
        if retired_size and overrides[key] == 0:
            candidates += (final.split(".")[:-1] + ["enabled"],)
        for candidate in candidates:
            value = effective
            for part in candidate:
                if not isinstance(value, dict) or part not in value:
                    break
                value = value[part]
            else:
                break
        else:
            if retired_size and type(overrides[key]) in (int, float) and overrides[key] > 0:
                continue  # Sparse file conversion already reported the discarded size.
            raise ValueError(f"{key} is missing after released coin-file materialization")
        destination = candidate if retired_size and candidate[-1] == "enabled" else parts
        result[".".join(destination)] = deepcopy(value)
    return result


def _restore_file_distance_pins(patch, raw, strategy_kind):
    """Retain authored pins until the root and inline coin layers supply their bases."""
    from config.migrations.additive_volatility import DISTANCES, _new
    from config.overrides import set_nested_value
    from config.shared_bot import get_grouped_path

    for side in ("long", "short"):
        for distance in DISTANCES:
            if distance.section[0] != strategy_kind:
                continue
            path = ("strategy", *distance.section)
            old_names = distance.defaults()
            fields = set(old_names) | {_new(name) for name in old_names}
            target = get_grouped_path(patch, ("bot", side, *path), default={})
            for name in fields:
                target.pop(name, None)
            for layer in ("global", side):
                authored = get_grouped_path(raw, ("bot", layer, *path), default={})
                for name in fields & authored.keys():
                    set_nested_value(patch, ["bot", side, *path, name], authored[name])
    return patch


def _iter_override_file_patches(payload):
    """Yield (prefix, container) pairs that may hold coin_overrides.<coin>.override_config_path."""
    yield "", payload
    opt = payload.get("optimize")
    if isinstance(opt, dict) and isinstance(opt.get("fixed_runtime_overrides"), dict):
        yield "optimize.fixed_runtime_overrides.", opt["fixed_runtime_overrides"]
    bt = payload.get("backtest")
    if isinstance(bt, dict):
        for prefix, section in (("backtest", bt), ("backtest.suite", bt.get("suite"))):
            if not isinstance(section, dict) or not isinstance(section.get("scenarios"), list):
                continue
            for idx, scenario in enumerate(section["scenarios"]):
                if isinstance(scenario, dict) and isinstance(scenario.get("overrides"), dict):
                    yield f"{prefix}.scenarios[{idx}].overrides.", scenario["overrides"]


def _extract_patch_coin_override_file_refs(container):
    """Return list of (coin, raw_path_value, remove_fn, merge_fn) for a patch container."""
    refs = []
    if not isinstance(container, dict):
        return refs
    coin_overrides = container.get("coin_overrides")
    if isinstance(coin_overrides, dict):
        for coin, entry in list(coin_overrides.items()):
            if isinstance(entry, dict) and entry.get("override_config_path"):
                refs.append((str(coin), entry["override_config_path"], "nested", coin))
    for key, val in list(container.items()):
        if not isinstance(key, str) or not val:
            continue
        parts = key.split(".")
        if len(parts) == 3 and parts[0] == "coin_overrides" and parts[2] == "override_config_path":
            refs.append((parts[1], val, "dotted", key))
        elif len(parts) == 2 and parts[0] == "coin_overrides" and isinstance(val, dict) and val.get("override_config_path"):
            refs.append((parts[1], val["override_config_path"], "whole_coin", key))
    return refs


def _materialize_v9_volatility_files(payload, base_config_path):
    """Inline referenced file pins before conversion evaluates the coin inheritance."""
    from config.migrations.additive_volatility import (
        convert_pre_additive_volatility_config, find_pre_additive_volatility_paths,
        nest_converted_volatility_bounds,
    )
    from config.overrides import _resolve_override_config_path, _validated_file_patch, nested_update
    from config.parse import load_raw_config

    context = deepcopy(payload)
    context.setdefault("live", {})["base_config_path"] = base_config_path
    discovered = []
    for prefix, container in _iter_override_file_patches(context):
        for coin, raw_ref, kind_tag, key_ref in _extract_patch_coin_override_file_refs(container):
            probe = {
                "live": {"base_config_path": base_config_path},
                "coin_overrides": {coin: {"override_config_path": raw_ref}},
            }
            resolved = _resolve_override_config_path(probe, coin)
            if resolved is not None:
                discovered.append((prefix, coin, kind_tag, key_ref, resolved, load_raw_config(resolved)))
    if not discovered or not find_pre_additive_volatility_paths(
        payload, additional_inputs=[raw for *_, raw in discovered],
    ):
        return payload, []
    validation_base, _, _, _ = convert_pre_additive_volatility_config(context)
    nest_converted_volatility_bounds(validation_base, [])
    kind = context.get("bot", {}).get("portfolio", {}).get("strategy_kind", "trailing_martingale")
    original_root_inline = {
        str(coin): {k: deepcopy(v) for k, v in entry.items() if k != "override_config_path"}
        for coin, entry in (payload.get("coin_overrides") or {}).items()
        if isinstance(entry, dict)
    }
    result = deepcopy(payload)
    changes = []
    patch_map = dict(_iter_override_file_patches(result))
    for prefix, coin, kind_tag, key_ref, path, raw in discovered:
        source = f"{prefix}coin_overrides.{coin}.override_config_path"
        converted, _, _, _ = convert_pre_additive_volatility_config(raw)
        nest_converted_volatility_bounds(converted, [])
        patch = _validated_file_patch(converted, config=validation_base, coin=coin,
                                      source=source, resolved_path=path)
        _restore_file_distance_pins(patch, raw, kind)
        container = patch_map[prefix]
        if kind_tag == "nested":
            inline = container["coin_overrides"][key_ref]
            old = inline.pop("override_config_path")
            container["coin_overrides"][key_ref] = nested_update(patch, inline)
        elif kind_tag == "whole_coin":
            inline = container[key_ref]
            old = inline.pop("override_config_path")
            container[key_ref] = nested_update(patch, inline)
        elif prefix == "optimize.fixed_runtime_overrides.":
            # Fixed runtime overrides require leaf selector keys, not nested mappings.
            old = container.pop(key_ref)
            def _flatten_leaves(node, parts=()):
                for k, v in node.items():
                    if isinstance(v, dict):
                        yield from _flatten_leaves(v, (*parts, k))
                    else:
                        yield ".".join((*parts, k)), v
            for leaf_path, leaf_val in _flatten_leaves(patch):
                full_key = f"coin_overrides.{coin}.{leaf_path}"
                container.setdefault(full_key, leaf_val)
        else:
            old = container.pop(key_ref)
            coin_key = f"coin_overrides.{coin}"
            merged = nested_update(patch, original_root_inline.get(coin, {}))
            if isinstance(container.get(coin_key), dict):
                merged = nested_update(merged, container.pop(coin_key))
            # Place coin_overrides.<coin> ahead of any sibling coin_overrides.<coin>.*
            # overrides so file-then-inline precedence holds without replacing other coins.
            rebuilt = {}
            inserted = False
            sibling_prefix = f"{coin_key}."
            for k, v in list(container.items()):
                if not inserted and isinstance(k, str) and k.startswith(sibling_prefix):
                    rebuilt[coin_key] = merged
                    inserted = True
                rebuilt[k] = v
            if not inserted:
                rebuilt[coin_key] = merged
            container.clear()
            container.update(rebuilt)
        changes.append(dict(path=source, old=old, new=None,
                            reason="inlined coin parameters before converting effective distances"))
    return result, changes


def _materialize_files(source, *, source_schema_version, base_config_path, span, acknowledge, changes,
                       _null_policy_enablement=None, _root_enablement=None, _root_policies=None,
                       _coin_policy_facts=None, best_effort=False, _emit_guesses=True, _change_prefix=""):
    """Use normal file resolution and file-then-inline precedence without simulation."""
    from config.overrides import (
        _extract_allowed_patch,
        _unwrap_override_document,
        load_override_config,
        nested_update,
    )
    from config.migrations.released_v8_coin_flags import parse_released_v8_coin_flags
    from config.parse import load_raw_config

    if _null_policy_enablement is None:
        _null_policy_enablement = {}
    result = deepcopy(source)
    flags = parse_released_v8_coin_flags(result)
    old_flags = result.get("live", {}).pop("coin_flags", None)
    if not result.get("coin_overrides"):
        result["coin_overrides"] = flags
    elif flags:
        # Canonical overrides already win over legacy flags in parse_overrides.
        # Still inspect every authored file before discarding dormant policy:
        # an ignored Never selector requires the same explicit acknowledgement.
        flag_context = deepcopy(result)
        flag_context["coin_overrides"] = flags
        _materialize_files(
            flag_context, source_schema_version=source_schema_version,
            base_config_path=base_config_path, span=span,
            acknowledge=acknowledge, changes=changes,
            _root_enablement=_root_enablement, best_effort=best_effort,
            _emit_guesses=_emit_guesses,
            _change_prefix=_change_prefix + ("live.coin_flags::" if best_effort else ""),
        )
    if old_flags:
        changes.append(dict(
            path=_change_prefix + "live.coin_flags", old=old_flags, new={},
            reason="materialized legacy flags; canonical coin_overrides take precedence",
        ))
    mode = result.get("live", {}).get("hsl_signal_mode", "coin")
    mode = {"unified": "portfolio", "pside": "position_side"}.get(mode, mode)
    for coin, inline in result.get("coin_overrides", {}).items():
        if not isinstance(inline, dict):
            raise ValueError(f"coin_overrides.{coin} must be a mapping")
        if source_schema_version == "v8.0.0":
            _require_v8_0_inline_coin_override(inline, f"{_change_prefix}coin_overrides.{coin}")
        inline_live = inline.get("live", {})
        if isinstance(inline_live, dict) and "minimum_coin_age_days" in inline_live:
            value = inline_live.pop("minimum_coin_age_days")
            changes.append(dict(
                path=f"{_change_prefix}coin_overrides.{coin}.live.minimum_coin_age_days",
                old=deepcopy(value), new=None,
                reason="ignored shared age policy in a released coin inline patch; side universe admission is not coin overridable",
            ))
        if not inline.get("override_config_path"):
            continue
        context = deepcopy(result)
        context.setdefault("live", {})["base_config_path"] = base_config_path
        document = load_override_config(context, coin, config_loader=load_raw_config)
        file_path = f"coin_overrides.{coin}.override_config_path"
        loaded = _unwrap_override_document(document, source=file_path, allow_legacy=True)
        if best_effort:
            from config.migrations.best_effort_v9 import remove_result_metadata
            from config.result_records import RESULT_METADATA_KEYS

            remove_result_metadata(
                loaded, changes, wrapped=isinstance(document.get("config"), dict)
                and ("bot" in document["config"] or "live" in document["config"])
                and not RESULT_METADATA_KEYS.isdisjoint(document),
                path_prefix=f"{_change_prefix}{file_path}::", recognized_only=True,
                log_prefix="" if _emit_guesses else None,
            )
        # Keep all raw aliases until authorization has been checked. Later
        # explicit file/inline enablement wins over inherited facts; conflicting
        # spellings inside the winning layer remain ambiguous.
        enablement = dict(_root_enablement if _root_enablement is not None else
                          _hsl_enablement_facts({"bot": result.get("bot", {})}))
        enablement.update(_hsl_enablement_facts(loaded, inline))
        enablement = {path: values for path, values in enablement.items()
                      if path[:1] == ("bot",)}
        _null_policy_enablement.update({
            ("coin_overrides", str(coin), *path): values
            for path, values in enablement.items()
        })
        # Migrate the raw document before filtering allowed coin leaves, so a
        # dormant Never policy cannot disappear as an unrecognized current field.
        from config.migrations.v9 import _hsl_policy_facts, _is_revised_hsl_engine

        revised_hsl_engine = _is_revised_hsl_engine(result, source_schema_version)
        root_policies = (
            dict(_root_policies)
            if _root_policies is not None
            else _hsl_policy_facts({"bot": result.get("bot", {})})
        )
        file_policies = _hsl_policy_facts(loaded)
        inline_override_policies = _hsl_policy_facts(inline)
        envelope = {"config_version": result["config_version"], "bot": {}, **loaded}
        file_result = migrate_v8_to_v9(
            envelope, memory_span_minutes=span,
            acknowledge_never_removal=acknowledge,
            _null_policy_enablement=enablement,
            _coin_patch=True, _revised_hsl_engine=revised_hsl_engine,
            _coin_policy_facts=root_policies,
            _overriding_policy_facts=inline_override_policies,
            _hsl_signal_mode=mode,
            best_effort=best_effort,
            _guess_log_prefix=(f"{_change_prefix}coin_overrides.{coin}.override_config_path::"
                               if _emit_guesses else None),
        )
        if _coin_policy_facts is not None:
            for block, entries in {**file_policies, **inline_override_policies}.items():
                if block[:1] == ("bot",):
                    _coin_policy_facts[("coin_overrides", str(coin), *block)] = entries
        # Coin-only conversion deliberately avoids hydrating a full config.
        # Validate its authored structure before allowed-leaf extraction can
        # discard unknown fields from the referenced document.
        from config.authored import validate_authored_config
        from config.overrides import OVERRIDABLE_STANDALONE_BOT_KEYS
        from config.schema import get_template_config

        file_schema = get_template_config()
        for side in ("long", "short"):
            # Explicit coin allocations are declared local leaves, rather than
            # defaults in the global bot-side schema.
            file_schema["bot"][side].update({key: None for key in OVERRIDABLE_STANDALONE_BOT_KEYS})
        from config.migrations.additive_volatility import convert_pre_additive_volatility_config

        validation_file, _, _, _ = convert_pre_additive_volatility_config(
            file_result.config, from_v8=True
        )
        validate_authored_config(validation_file, file_schema)
        # Audit inline authority in this same effective context too. Audit-only
        # scenario/optimizer calls discard the materialized result, so deferring
        # inline null validation to the final root pass would miss those modes.
        # Keep raw inline leaves for that final pass's authored change paths.
        inline_policies = {**root_policies, **file_policies}
        inline_result = migrate_v8_to_v9(
            {"config_version": result["config_version"], "bot": {}, **inline}, memory_span_minutes=span,
            acknowledge_never_removal=acknowledge,
            _null_policy_enablement=enablement,
            _coin_patch=True, _revised_hsl_engine=revised_hsl_engine,
            _coin_policy_facts=inline_policies,
            _hsl_signal_mode=mode,
            best_effort=best_effort,
            _guess_log_prefix=f"{_change_prefix}coin_overrides.{coin}." if _emit_guesses else None,
        )
        for side in ("long", "short"):
            size_path = f"bot.{side}.unstuck.close_fraction"
            file_size = next((item["old"] for item in file_result.changes if item["path"] == size_path), None)
            inline_size = next((item["old"] for item in inline_result.changes if item["path"] == size_path), None)
            inline_policy = inline_result.config.get("bot", {}).get(side, {}).get("risk", {}).get("unstuck", {})
            file_side = loaded.get("bot", {}).get(side, {})
            explicit_file_disable = file_side.get("unstuck", {}).get("enabled", file_side.get("unstuck_enabled")) is False
            if file_size == 0 and inline_size and "enabled" not in inline_policy and not explicit_file_disable:
                raise ValueError(
                    f"coin_overrides.{coin}.{size_path} overrides a disabled v8 coin-file size. "
                    "Choose the explicit unstuck.enabled policy and remove the size override."
                )
        migrated = file_result.config
        changes.extend({**item, "path": f"{_change_prefix}coin_overrides.{coin}.override_config_path::{item['path']}"}
                       for item in file_result.changes)
        patch = _extract_allowed_patch(
            validation_file, coin=coin, source=f"coin_overrides.{coin}.override_config_path",
            strict=False, strategy_kind=result.get("live", {}).get("strategy_kind", "trailing_martingale"),
            hsl_signal_mode=mode,
        )
        _restore_file_distance_pins(
            patch, migrated, result.get("live", {}).get("strategy_kind", "trailing_martingale"),
        )
        for side in ("long", "short"):
            universe = migrated.get("bot", {}).get(side, {}).get("universe", {})
            if "minimum_coin_age_days" in universe:
                changes.append(dict(
                    path=f"{_change_prefix}coin_overrides.{coin}.override_config_path::bot.{side}.universe.minimum_coin_age_days",
                    old=deepcopy(universe["minimum_coin_age_days"]), new=None,
                    reason="ignored shared age policy in a released coin file; side universe admission is not coin overridable",
                ))
        inline = {key: value for key, value in inline_result.config.items()
                  if key not in {"config_version", "override_config_path"} and value}
        changes.extend(
            {**item, "path": f"{_change_prefix}coin_overrides.{coin}.{item['path']}"}
            for item in inline_result.changes if item["path"] != "config_version"
        )
        result["coin_overrides"][coin] = nested_update(patch, inline)
    return result


def _optimizer_root_enablement(config, enable_overrides, facts):
    """Project fact-sets through the ordinary global optimizer transforms.

    The global mirror copies HSL along with the other shared groups. Carry the
    raw fact-set as its enabled value so that the actual transform preserves
    same-layer ambiguity instead of selecting a flat/grouped spelling. The
    projection is private audit state, never an effective config or export.
    """
    from optimizer_overrides import optimizer_overrides

    projection = {
        "bot": {"portfolio": {"strategy_kind": config.get("live", {}).get("strategy_kind", "trailing_martingale")},
                **{side: {"risk": {"hsl": {"enabled": facts.get(("bot", side, "hsl", "enabled"), ())}}}
                   for side in ("long", "short")}},
    }
    projection = optimizer_overrides(enable_overrides, projection, None)
    resolved = dict(facts)
    for side in ("long", "short"):
        resolved[("bot", side, "hsl", "enabled")] = projection["bot"][side]["risk"]["hsl"]["enabled"]
    return resolved


def migrate(source, *, memory_span_minutes=None, memory_span_choices=None,
            acknowledge_never_removal=False,
            acknowledge_realized_loss_gate_memory_change=False,
            acknowledge_search_backend_change=False, metric_replacements=None,
            acknowledge_metric_formula_change=False, base_config_path="", best_effort=False,
            disabled_sides="preserve", bot_layout="preserve",
            _progress=None):
    """Transform and canonically validate root, files and every effective scenario."""
    from config import prepare_config
    from config.gpu import validate_hsl_gpu_inputs
    from config.overrides import parse_overrides
    from config.scenario_overrides import normalize_scenario_overrides
    from config_utils import strip_config_metadata
    from optimizer_overrides import optimizer_overrides

    progress = _progress or (lambda _: None)
    payload = source.get("config", source) if isinstance(source, dict) else source
    if not isinstance(payload, dict):
        raise TypeError("configuration must be a mapping")
    source_schema_version = _migration_source_version(payload.get("config_version"))
    inferred_changes = []
    if best_effort and payload.get("config_version") != V9_SCHEMA_VERSION:
        from config.migrations.best_effort_v9 import record_envelope_metadata, remove_result_metadata

        wrapped = "config" in source
        if wrapped:
            record_envelope_metadata(source, inferred_changes)
        payload = deepcopy(payload)
        remove_result_metadata(payload, inferred_changes, wrapped=wrapped,
                               path_prefix="config." if wrapped else "",
                               base_config_path=base_config_path)
    if best_effort and payload.get("config_version") != V9_SCHEMA_VERSION and memory_span_minutes is None:
        from config.migrations.best_effort_v9 import infer_memory_span

        live = payload.get("live", {})
        memory_span_minutes = live.get("lookback_ema_span_minutes")
        if memory_span_minutes is None:
            if _realized_gate_migration_contexts(payload, require_span=False):
                raise ValueError("active realized-loss gate requires an explicit --lookback-ema-span-minutes choice")
            memory_span_minutes = infer_memory_span(
                live.get("pnls_max_lookback_days"), "live.pnls_max_lookback_days", inferred_changes,
                missing="pnls_max_lookback_days" not in live,
            )
    if payload.get("config_version") == V9_SCHEMA_VERSION:
        payload, file_changes = _materialize_v9_volatility_files(payload, base_config_path)
        transformed = migrate_v8_to_v9(
            {**source, "config": payload} if "bot" not in source else payload,
            base_config_path=base_config_path, memory_span_minutes=memory_span_minutes,
            memory_span_choices=memory_span_choices,
            acknowledge_realized_loss_gate_memory_change=acknowledge_realized_loss_gate_memory_change,
            acknowledge_search_backend_change=acknowledge_search_backend_change,
            metric_replacements=metric_replacements,
            acknowledge_metric_formula_change=acknowledge_metric_formula_change,
            best_effort=best_effort,
        )
        transformed.changes[:0] = file_changes
    else:
        if memory_span_minutes is None:
            # The core owns the actionable version/span error.
            return migrate_v8_to_v9(
                payload, memory_span_minutes=None, memory_span_choices=memory_span_choices,
                acknowledge_never_removal=acknowledge_never_removal,
                acknowledge_realized_loss_gate_memory_change=acknowledge_realized_loss_gate_memory_change,
                acknowledge_search_backend_change=acknowledge_search_backend_change,
                metric_replacements=metric_replacements,
                acknowledge_metric_formula_change=acknowledge_metric_formula_change,
            )
        raw_span = (memory_span_minutes if memory_span_minutes is not None else
                    payload.get("live", {}).get("lookback_ema_span_minutes"))
        span = normalize_lookback_ema_span_minutes(raw_span) if raw_span is not None else None
        file_changes = []
        null_policy_enablement = {}
        coin_policy_facts = {}
        authored = _materialize_files(
            payload, source_schema_version=source_schema_version,
            base_config_path=base_config_path, span=span,
            acknowledge=acknowledge_never_removal, changes=file_changes,
            _null_policy_enablement=null_policy_enablement,
            _coin_policy_facts=coin_policy_facts, best_effort=best_effort,
        )
        roots = ("coin_overrides", "live.coin_flags")
        root_policy = {"bot": payload.get("bot", {})}
        fixed = normalize_scenario_overrides(
            payload.get("optimize", {}).get("fixed_runtime_overrides"),
        )
        optimized_payload = deepcopy(payload)
        if fixed:
            _set_patch(optimized_payload, fixed, authored=True)
        enable_overrides = payload.get("optimize", {}).get("enable_overrides") or []
        audit_optimized = bool(fixed) or "mirror_short_from_long" in enable_overrides
        optimized_root_enablement = _hsl_enablement_facts(root_policy, fixed)
        from config.migrations.v9 import _hsl_policy_facts

        optimized_root_policies = _hsl_policy_facts(root_policy, fixed)
        if audit_optimized:
            optimized_root_enablement = _optimizer_root_enablement(
                optimized_payload, enable_overrides, optimized_root_enablement,
            )
            if "mirror_short_from_long" in enable_overrides:
                if ("bot", "long", "hsl") in optimized_root_policies:
                    optimized_root_policies[("bot", "short", "hsl")] = optimized_root_policies[
                        ("bot", "long", "hsl")
                    ]
                else:
                    optimized_root_policies.pop(("bot", "short", "hsl"), None)
            materialize_fixed_coins = any(
                key == root or key.startswith(root + ".") for key in fixed for root in roots
            )
            fixed_enablement = {}
            effective_fixed = _materialize_files(
                optimized_payload, source_schema_version=source_schema_version,
                base_config_path=base_config_path, span=span,
                acknowledge=acknowledge_never_removal,
                changes=file_changes if materialize_fixed_coins else [],
                _null_policy_enablement=fixed_enablement,
                _root_enablement=optimized_root_enablement,
                _root_policies=optimized_root_policies, best_effort=best_effort,
                _emit_guesses=materialize_fixed_coins,
                _change_prefix="optimize.fixed_runtime_overrides." if best_effort else "",
            )
            if materialize_fixed_coins:
                null_policy_enablement.update({
                    ("optimize", "fixed_runtime_overrides", *path): values
                    for path, values in fixed_enablement.items()
                })
                fixed = _materialized_coin_patch(fixed, effective_fixed)
                authored["optimize"]["fixed_runtime_overrides"] = fixed
        # Build each effective authored scenario before root flag conversion.
        # Otherwise generated root coin_overrides would hide scenario flags.
        for container_path in (("backtest",), ("backtest", "suite")):
            container = authored
            for key in container_path:
                container = container.get(key, {})
            for index, scenario in enumerate(container.get("scenarios", [])):
                overrides = normalize_scenario_overrides(scenario.get("overrides"))
                materialize_coin_patch = any(
                    key == root or key.startswith(root + ".")
                    for key in overrides for root in roots
                )
                # Even an enablement-only scenario changes whether an inherited
                # referenced null is removable. Audit untouched file authority
                # against that effective root before discarding the reference.
                effective = deepcopy(payload)
                _set_patch(effective, overrides, authored=True, scenario=True)
                scenario_enablement = {}
                effective = _materialize_files(
                    effective, source_schema_version=source_schema_version,
                    base_config_path=base_config_path, span=span,
                    acknowledge=acknowledge_never_removal,
                    changes=file_changes if materialize_coin_patch else [],
                    _null_policy_enablement=scenario_enablement,
                    _root_enablement=_hsl_enablement_facts(root_policy, overrides), best_effort=best_effort,
                    _emit_guesses=materialize_coin_patch,
                    _change_prefix=(f"{'.'.join(container_path)}.scenarios[{index}].overrides."
                                    if best_effort else ""),
                )
                if audit_optimized:
                    optimized_scenario = deepcopy(optimized_payload)
                    _set_patch(optimized_scenario, overrides, authored=True, scenario=True)
                    scenario_optimized_enablement = dict(optimized_root_enablement)
                    scenario_optimized_enablement.update(_hsl_enablement_facts(overrides))
                    scenario_optimized_policies = dict(optimized_root_policies)
                    scenario_optimized_policies.update(_hsl_policy_facts(overrides))
                    _materialize_files(
                        optimized_scenario, source_schema_version=source_schema_version,
                        base_config_path=base_config_path, span=span,
                        acknowledge=acknowledge_never_removal, changes=[],
                        _root_enablement=scenario_optimized_enablement,
                        _root_policies=scenario_optimized_policies, best_effort=best_effort,
                        _emit_guesses=False,
                    )
                if materialize_coin_patch:
                    prefix = (*container_path, "scenarios", str(index), "overrides")
                    null_policy_enablement.update({
                        (*prefix, *path): values
                        for path, values in scenario_enablement.items()
                    })
                    overrides = _materialized_coin_patch(overrides, effective)
                    scenario["overrides"] = overrides
        transformed = migrate_v8_to_v9(
            authored, base_config_path=base_config_path, memory_span_minutes=span, memory_span_choices=memory_span_choices,
            acknowledge_never_removal=acknowledge_never_removal,
            acknowledge_realized_loss_gate_memory_change=acknowledge_realized_loss_gate_memory_change,
            acknowledge_search_backend_change=acknowledge_search_backend_change,
            metric_replacements=metric_replacements,
            acknowledge_metric_formula_change=acknowledge_metric_formula_change,
            _null_policy_enablement=null_policy_enablement,
            _coin_policy_facts=coin_policy_facts, best_effort=best_effort,
        )
        inferred_paths = {item["path"] for item in inferred_changes if item.get("best_effort")}
        changes = [item for item in transformed.changes if item["path"] not in inferred_paths]
        transformed = MigrationResult(transformed.config, inferred_changes + file_changes + changes,
                                      transformed.warnings)
    from config.universe import normalize_universe_source_bindings

    def binding_change(path, old, new):
        transformed.changes.append(dict(path=".".join(map(str, path)), old=old, new=new,
            reason="anchored retained coin-list file binding before export"))

    normalize_universe_source_bindings(transformed.config, base_config_path=base_config_path,
                                       on_change=binding_change,
                                       released_wrapped_files=payload.get("config_version") != V9_SCHEMA_VERSION)
    progress("validating root config and coin overrides")
    prepared = prepare_config(
        transformed.config, verbose=False, target="canonical", runtime=None,
        base_config_path=base_config_path,
    )
    prepared = parse_overrides(prepared, verbose=False, _prepared_inline_validation=True)
    fixed = prepared["optimize"].get("fixed_runtime_overrides", {})
    overrides = prepared["optimize"].get("enable_overrides", [])
    bases = [("backtest", prepared)]
    if fixed or overrides:
        progress("validating optimizer configuration")
        optimized_base = deepcopy(prepared)
        _set_patch(optimized_base, fixed)
        optimized_base = optimizer_overrides(overrides, optimized_base, None)
        for side in ("long", "short"):
            optimized_base = optimizer_overrides(overrides, optimized_base, side)
        optimized_base = prepare_config(optimized_base, verbose=False, base_config_path=base_config_path)
        bases.append(("optimizer", optimized_base))
    effective_configs = [base for _, base in bases]
    scenarios = prepared["backtest"].get("scenarios", [])
    for index, scenario in enumerate(scenarios, 1):
        for name, base in bases:
            progress(f"validating scenario {index}/{len(scenarios)} ({name})")
            effective = deepcopy(base)
            _set_patch(effective, scenario.get("overrides"), scenario=True)
            effective_configs.append(parse_overrides(prepare_config(
                effective, verbose=False, base_config_path=base_config_path,
            ), verbose=False, _prepared_inline_validation=True))
    progress("validating GPU settings and preparing export")
    for effective in effective_configs:
        if effective["optimize"].get("backend") == "gpu":
            validate_hsl_gpu_inputs(effective)
    exported = strip_config_metadata(prepared)
    # Keep resolution context internal after referenced coin files are inlined.
    exported.get("live", {}).pop("base_config_path", None)
    _restore_authored_export_inputs(exported, transformed.config)
    if disabled_sides != "preserve" or bot_layout != "preserve":
        from config.reshape import reshape_config
        progress("refactoring directional policy")
        reshaped = reshape_config(exported, disabled_sides=disabled_sides,
                                  bot_layout=bot_layout, base_config_path=base_config_path)
        return MigrationResult(reshaped.config, [*transformed.changes, *reshaped.changes],
                               (*transformed.warnings, *reshaped.warnings))
    return MigrationResult(exported, transformed.changes, transformed.warnings)


def _atomic_write(target, data, *, replace=False, original_stat=None):
    target = Path(target)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if original_stat is not None:
            current = temporary.stat()
            if (current.st_uid, current.st_gid) != (original_stat.st_uid, original_stat.st_gid):
                os.chown(temporary, original_stat.st_uid, original_stat.st_gid)
                current = temporary.stat()
                if (current.st_uid, current.st_gid) != (original_stat.st_uid, original_stat.st_gid):
                    raise OSError("cannot preserve original configuration ownership")
            temporary.chmod(stat.S_IMODE(original_stat.st_mode))
        if replace:
            os.replace(temporary, target)
        else:
            # Atomic, exclusive publication: an existing target is never replaced.
            os.link(temporary, target)
        directory_fd = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = ArgumentParser(prog="passivbot tool migrate-config-v9", description=__doc__)
    parser.add_argument("input_config", type=Path)
    parser.add_argument("output_config", type=Path, nargs="?")
    parser.add_argument("--lookback-ema-span-minutes", type=float)
    parser.add_argument("--memory-span", action="append", default=[], metavar="PATH=MINUTES")
    parser.add_argument(
        "--acknowledge-permanent-stop-removal", "--acknowledge-never-removal",
        dest="acknowledge_never_removal", action="store_true",
        help="Explicitly adopt finite cooldown in place of v8 permanent-stop policy.",
    )
    parser.add_argument("--acknowledge-realized-loss-gate-memory-change", action="store_true",
                        help="Explicitly adopt shared decaying realized memory for every active gate context.")
    parser.add_argument("--acknowledge-search-backend-change", action="store_true")
    parser.add_argument("--metric-replacement", action="append", default=[], metavar="OLD=NEW")
    parser.add_argument("--acknowledge-metric-formula-change", action="store_true")
    parser.add_argument("--best-effort", action="store_true",
                        help="Infer metric replacements and memory policy for inactive gates. Active gates require an explicit span and acknowledgment. Review the result and backtest it.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--diff", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--in-place", action="store_true")
    parser.add_argument("--backup", type=Path)
    from tools.clean_config import add_reshape_arguments
    add_reshape_arguments(parser)
    args = parser.parse_args(argv)
    if args.in_place and args.output_config is not None:
        parser.error("--in-place cannot be combined with output_config")
    if args.backup is not None and not args.in_place:
        parser.error("--backup requires --in-place")
    try:
        from config.parse import load_raw_config

        # Resolve every destination before the first write, including reports.
        target = (args.input_config.resolve() if args.in_place else
                  args.output_config or args.input_config.with_name(
                      args.input_config.stem + ".v9" + args.input_config.suffix))
        backup = (args.backup or target.with_name(target.stem + ".pre-v9-backup" + target.suffix)
                  if args.in_place else None)
        destinations = [path for path in (target if not args.dry_run else None,
                                          backup if not args.dry_run else None,
                                          args.report) if path is not None]
        resolved = [path.resolve() for path in destinations]
        if len(resolved) != len(set(resolved)):
            raise ValueError("output, backup and report destinations must differ")
        source_path = args.input_config.resolve()
        for path in destinations:
            if args.in_place and path is target:
                continue
            if path.resolve() == source_path:
                raise ValueError("output, backup and report must differ from input")
            if path.exists() or path.is_symlink():
                raise ValueError(f"destination already exists: {path}")

        choices = {}
        for item in args.memory_span:
            path, separator, value = item.rpartition("=")
            if not separator or not path or path in choices:
                raise ValueError("supply each --memory-span once as PATH=MINUTES")
            choices[path] = float(value)
        replacements = {}
        for item in args.metric_replacement:
            old, separator, new = item.partition("=")
            if not separator or not old or not new or old in replacements:
                raise ValueError("supply each --metric-replacement once as OLD=NEW")
            replacements[old] = new
        original_bytes = args.input_config.read_bytes()
        source = load_raw_config(str(args.input_config))
        if args.input_config.resolve() != source_path or args.input_config.read_bytes() != original_bytes:
            raise ValueError("input changed while it was being read; retry migration")
        with _slow_migration_progress() as progress:
            result = migrate(
                source, memory_span_minutes=args.lookback_ema_span_minutes,
                memory_span_choices=choices, acknowledge_never_removal=args.acknowledge_never_removal,
                acknowledge_realized_loss_gate_memory_change=args.acknowledge_realized_loss_gate_memory_change,
                acknowledge_search_backend_change=args.acknowledge_search_backend_change,
                metric_replacements=replacements,
                acknowledge_metric_formula_change=args.acknowledge_metric_formula_change,
                base_config_path=str(args.input_config.resolve()), best_effort=args.best_effort,
                disabled_sides=args.disabled_sides, bot_layout=args.bot_layout,
                _progress=progress,
            )
        rendered = json_dumps_streamlined(result.config, allow_nan=False) + "\n"
        report = dict(source_version=source.get("config", source).get("config_version"),
                      target_version=V9_SCHEMA_VERSION,
                      changes=result.changes, warnings=list(result.warnings))
        report_rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.diff:
            before = json_dumps_streamlined(source, allow_nan=False) + "\n"
            print("".join(difflib.unified_diff(before.splitlines(True), rendered.splitlines(True),
                                            fromfile="migration input", tofile="v9 output")), end="")
        if not args.dry_run:
            if args.input_config.resolve() != source_path or args.input_config.read_bytes() != original_bytes:
                raise ValueError("input changed during migration; no configuration was written")
            if args.in_place:
                original_stat = target.stat()
                _atomic_write(backup, original_bytes, original_stat=original_stat)
                _atomic_write(target, rendered.encode(), replace=True, original_stat=original_stat)
            else:
                _atomic_write(target, rendered.encode())
            print(f"Wrote {target}")
        if args.report:
            _atomic_write(args.report, report_rendered.encode())
        else:
            print(report_rendered, end="")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
