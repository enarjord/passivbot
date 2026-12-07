from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
import tempfile
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# Keep sibling tool entrypoints from shadowing application modules.
if __package__ in (None, "", "src.tools"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.bot_inheritance import get_side_field_catalog, resolve_bot_policy
from config.migrations.v9 import V9_SCHEMA_VERSION
from config.result_records import build_result_record, result_config_view
from config.scoring import ObjectiveSpec, spec_objective_key
from config.strategy import normalize_strategy_kind, prune_inactive_strategy_subtrees
from pareto_explorer import (
    ParetoCandidate,
    _normalize_objective_matrix,
    _resolve_candidate_metric_value,
    load_candidates,
    select_candidate,
)
from json_utils import dump_json_streamlined

SIDES = ("long", "short")
DEFAULT_MAX_OUTPUTS = 500


@dataclass(frozen=True)
class LoadedFront:
    index: int
    input_path: Path
    pareto_dir: Path
    candidates: list[ParetoCandidate]
    scoring_specs: list[ObjectiveSpec]
    quality_by_path: dict[Path, float]


@dataclass(frozen=True)
class SideComponent:
    side: str
    side_config: dict[str, Any]
    base_bot: dict[str, Any]
    front_index: int
    pareto_dir: Path
    candidate_path: Path
    objectives: dict[str, float]
    quality: float
    config_hash: str
    current_schema: bool
    selectors: tuple[str, ...] = ()


@dataclass
class MergeStats:
    core_pair_attempts: int = 0
    core_pair_added: int = 0
    fill_pair_attempts: int = 0
    fill_pair_added: int = 0
    duplicate_pairs: int = 0
    capped: bool = False


def _json_fingerprint(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _config_bot(config: Mapping[str, Any]) -> Mapping[str, Any]:
    bot = config.get("bot")
    if not isinstance(bot, Mapping):
        raise ValueError("Pareto candidate is missing config.bot/bot")
    if config.get("config_version") == V9_SCHEMA_VERSION:
        policy = resolve_bot_policy(bot, get_side_field_catalog())
        resolved = policy.effective_view()
        resolved["global"] = policy.source_view(include_defaults=True)["global"]
        prune_inactive_strategy_subtrees({"bot": resolved})
        return resolved
    return bot


def _entry_optimize_bounds(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    config = result_config_view(entry)
    optimize = config.get("optimize")
    if not isinstance(optimize, Mapping):
        return {}
    bounds = optimize.get("bounds")
    if not isinstance(bounds, Mapping):
        return {}
    return bounds


def _side_enablement_values(side_config: Mapping[str, Any]) -> tuple[Any, Any]:
    risk = side_config.get("risk")
    if isinstance(risk, Mapping) and "max_positions" in risk:
        count = risk["max_positions"]
        exposure = risk.get("total_wallet_exposure_limit_ratio")
        # This tool also reads historical result artifacts. Their old fields
        # must not override an explicitly authored canonical policy.
        for path, alias, canonical in (
            ("n_positions", side_config.get("n_positions"), count),
            ("risk.n_positions", risk.get("n_positions"), count),
            ("total_wallet_exposure_limit", side_config.get("total_wallet_exposure_limit"), exposure),
            ("risk.total_wallet_exposure_limit", risk.get("total_wallet_exposure_limit"), exposure),
        ):
            if alias is None:
                continue
            try:
                equal = float(alias) == float(canonical)
            except (TypeError, ValueError):
                equal = alias == canonical
            if not equal:
                raise ValueError(f"Conflicting historical {path} and canonical risk policy")
        return count, exposure
    n_positions_raw = side_config.get("n_positions")
    exposure_limit_raw = side_config.get("total_wallet_exposure_limit")
    if isinstance(risk, Mapping):
        if n_positions_raw is None:
            n_positions_raw = risk.get("n_positions")
        if exposure_limit_raw is None:
            exposure_limit_raw = risk.get(
                "total_wallet_exposure_limit_ratio", risk.get("total_wallet_exposure_limit")
            )
    return n_positions_raw, exposure_limit_raw


def _side_is_enabled(side_config: Mapping[str, Any], *, current_schema=False) -> bool:
    if current_schema and side_config["enabled"] is not True:
        return False
    n_positions_raw, exposure_limit_raw = _side_enablement_values(side_config)
    try:
        if n_positions_raw is None or exposure_limit_raw is None:
            return False
        n_positions = float(n_positions_raw)
        exposure_limit = float(exposure_limit_raw)
    except (TypeError, ValueError):
        return False
    return n_positions > 0.0 and exposure_limit > 0.0


def _candidate_quality(front: LoadedFront, candidate: ParetoCandidate) -> float:
    value = front.quality_by_path.get(candidate.path)
    return 0.0 if value is None else float(value)


def _load_fronts(input_paths: Sequence[Path]) -> list[LoadedFront]:
    fronts: list[LoadedFront] = []
    for idx, input_path in enumerate(input_paths):
        pareto_dir, candidates, scoring_specs = load_candidates(input_path)
        quality_by_path: dict[Path, float] = {}
        if scoring_specs:
            utilities, _lows, _highs = _normalize_objective_matrix(candidates, scoring_specs)
            for candidate, utility_row in zip(candidates, utilities):
                quality_by_path[candidate.path] = float(utility_row.mean())
        else:
            quality_by_path = {candidate.path: 0.0 for candidate in candidates}
        fronts.append(
            LoadedFront(
                index=idx,
                input_path=input_path,
                pareto_dir=pareto_dir,
                candidates=list(candidates),
                scoring_specs=list(scoring_specs),
                quality_by_path=quality_by_path,
            )
        )
    return fronts


def _component_from_candidate(
    front: LoadedFront,
    candidate: ParetoCandidate,
    side: str,
    *,
    selector: str | None = None,
) -> SideComponent | None:
    config = result_config_view(candidate.entry)
    current_schema = config.get("config_version") == V9_SCHEMA_VERSION
    bot = _config_bot(config)
    raw_side_config = bot.get(side)
    if not isinstance(raw_side_config, Mapping):
        return None
    if not _side_is_enabled(raw_side_config, current_schema=current_schema):
        return None
    side_config = copy.deepcopy(dict(raw_side_config))
    config_hash = _json_fingerprint(side_config)
    selectors = (selector,) if selector else ()
    return SideComponent(
        side=side,
        side_config=side_config,
        base_bot=copy.deepcopy(dict(bot)),
        front_index=front.index,
        pareto_dir=front.pareto_dir,
        candidate_path=candidate.path,
        objectives=dict(candidate.objectives),
        quality=_candidate_quality(front, candidate),
        config_hash=config_hash,
        current_schema=current_schema,
        selectors=selectors,
    )


def _merge_selectors(existing: tuple[str, ...], incoming: tuple[str, ...]) -> tuple[str, ...]:
    if not incoming:
        return existing
    merged = list(existing)
    for selector in incoming:
        if selector not in merged:
            merged.append(selector)
    return tuple(merged)


def _upsert_component(
    registry: dict[str, SideComponent],
    component: SideComponent | None,
) -> None:
    if component is None:
        return
    existing = registry.get(component.config_hash)
    if existing is None:
        registry[component.config_hash] = component
        return
    selectors = _merge_selectors(existing.selectors, component.selectors)
    if selectors != existing.selectors:
        registry[component.config_hash] = replace(existing, selectors=selectors)


def _best_candidate_for_metric(
    candidates: Sequence[ParetoCandidate],
    spec: ObjectiveSpec,
) -> ParetoCandidate:
    key = spec_objective_key(spec)
    values: list[tuple[float, ParetoCandidate]] = []
    for candidate in candidates:
        value = _resolve_candidate_metric_value(candidate, key)
        if value is None:
            continue
        values.append((float(value), candidate))
    if not values:
        raise ValueError(f"No candidate has objective metric {key!r}")
    if spec.goal == "max":
        return max(values, key=lambda item: item[0])[1]
    return min(values, key=lambda item: item[0])[1]


def _collect_core_components(fronts: Sequence[LoadedFront]) -> dict[str, dict[str, SideComponent]]:
    core: dict[str, dict[str, SideComponent]] = {"long": {}, "short": {}}
    for front in fronts:
        if not front.scoring_specs:
            continue
        selected: list[tuple[str, ParetoCandidate]] = []
        for spec in front.scoring_specs:
            selected.append(
                (
                    f"front{front.index}:best:{spec_objective_key(spec)}",
                    _best_candidate_for_metric(front.candidates, spec),
                )
            )
        for method in ("ideal", "knee"):
            result = select_candidate(front.candidates, front.scoring_specs, method=method)
            selected.append((f"front{front.index}:{method}", result.candidate))
        for selector, candidate in selected:
            for side in SIDES:
                _upsert_component(
                    core[side],
                    _component_from_candidate(front, candidate, side, selector=selector),
                )
    return core


def _collect_all_components(fronts: Sequence[LoadedFront]) -> dict[str, dict[str, SideComponent]]:
    components: dict[str, dict[str, SideComponent]] = {"long": {}, "short": {}}
    for front in fronts:
        for candidate in front.candidates:
            for side in SIDES:
                _upsert_component(
                    components[side],
                    _component_from_candidate(front, candidate, side),
                )
    return components


def _round_robin_by_front(components: Iterable[SideComponent]) -> list[SideComponent]:
    buckets: dict[int, list[SideComponent]] = {}
    for component in sorted(
        components,
        key=lambda item: (
            -item.quality,
            item.front_index,
            str(item.candidate_path),
            item.config_hash,
        ),
    ):
        buckets.setdefault(component.front_index, []).append(component)

    ordered: list[SideComponent] = []
    while buckets:
        for front_index in sorted(list(buckets)):
            bucket = buckets[front_index]
            ordered.append(bucket.pop(0))
            if not bucket:
                del buckets[front_index]
    return ordered


def _clean_number(value: float) -> int | float:
    if math.isfinite(value) and value.is_integer():
        return int(value)
    return float(value)


def _parse_bound(raw: Any) -> tuple[float, float, float | None] | None:
    if isinstance(raw, (list, tuple)):
        if len(raw) < 2:
            return None
        low_raw, high_raw = raw[0], raw[1]
        step_raw = raw[2] if len(raw) >= 3 else None
    else:
        low_raw = high_raw = raw
        step_raw = None
    try:
        low = float(low_raw)
        high = float(high_raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(low) or not math.isfinite(high):
        return None
    step: float | None = None
    if step_raw is not None:
        try:
            parsed_step = float(step_raw)
        except (TypeError, ValueError):
            parsed_step = None
        if parsed_step is not None and math.isfinite(parsed_step) and parsed_step > 0.0:
            step = parsed_step
    return low, high, step


def _iter_bound_items(raw: Mapping[str, Any], prefix: tuple[str, ...] = ()):
    for key, value in raw.items():
        path = (*prefix, str(key))
        if isinstance(value, Mapping):
            yield from _iter_bound_items(value, path)
        else:
            yield path, value


def _bounds_are_nested(bounds: Mapping[str, Any]) -> bool:
    return any(isinstance(bounds.get(scope), Mapping) for scope in ("global", "portfolio", *SIDES))


def _bound_side(path: tuple[str, ...]) -> str | None:
    if not path:
        return None
    if path[0] in SIDES:
        return path[0]
    key = path[0]
    for side in SIDES:
        if key.startswith(f"{side}_"):
            return side
    return None


def _set_nested_bound(target: dict[str, Any], path: tuple[str, ...], value: list[int | float]) -> None:
    current = target
    for key in path[:-1]:
        child = current.setdefault(key, {})
        if not isinstance(child, dict):
            raise ValueError(f"Cannot merge optimize bound path through scalar key {key!r}")
        current = child
    current[path[-1]] = value


def _merge_bounds(fronts: Sequence[LoadedFront]) -> dict[str, Any]:
    observed: dict[tuple[str, ...], list[tuple[float, float, float | None]]] = {}
    use_nested_output = False
    for front in fronts:
        for candidate in front.candidates:
            config = result_config_view(candidate.entry)
            current_schema = config.get("config_version") == V9_SCHEMA_VERSION
            bot = _config_bot(config)
            enabled_sides = {
                side
                for side in SIDES
                if isinstance(bot.get(side), Mapping)
                and _side_is_enabled(bot[side], current_schema=current_schema)
            }
            if not enabled_sides:
                continue
            bounds = _entry_optimize_bounds(candidate.entry)
            use_nested_output = use_nested_output or _bounds_are_nested(bounds)
            for path, raw_bound in _iter_bound_items(bounds):
                side = _bound_side(path)
                if side is not None and side not in enabled_sides:
                    continue
                parsed = _parse_bound(raw_bound)
                if parsed is None:
                    continue
                observed.setdefault(path, []).append(parsed)

    merged: dict[str, Any] = {}
    for path in sorted(observed):
        if not path:
            continue
        values = observed[path]
        low = min(item[0] for item in values)
        high = max(item[1] for item in values)
        steps = [item[2] for item in values if item[2] is not None]
        payload: list[int | float] = [_clean_number(low), _clean_number(high)]
        if steps:
            payload.append(_clean_number(min(steps)))
        if use_nested_output:
            _set_nested_bound(merged, path, payload)
        else:
            merged[path[0]] = payload
    return merged


def _merge_bot(long_component: SideComponent, short_component: SideComponent) -> dict[str, Any]:
    bot: dict[str, Any] = {}
    for source_bot in (long_component.base_bot, short_component.base_bot):
        for key, value in source_bot.items():
            if key in SIDES or key in bot:
                continue
            bot[key] = copy.deepcopy(value)
    bot["long"] = copy.deepcopy(long_component.side_config)
    bot["short"] = copy.deepcopy(short_component.side_config)
    return bot


def _merge_metadata(
    long_component: SideComponent,
    short_component: SideComponent,
    *,
    phase: str,
) -> dict[str, Any]:
    return {
        "tool": "passivbot tool merge-paretos",
        "phase": phase,
        "long": {
            "source": str(long_component.candidate_path),
            "pareto_dir": str(long_component.pareto_dir),
            "selectors": list(long_component.selectors),
            "objectives": long_component.objectives,
        },
        "short": {
            "source": str(short_component.candidate_path),
            "pareto_dir": str(short_component.pareto_dir),
            "selectors": list(short_component.selectors),
            "objectives": short_component.objectives,
        },
    }


def _build_merged_config(
    long_component: SideComponent,
    short_component: SideComponent,
    *,
    merged_bounds: Mapping[str, Any],
    phase: str,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "bot": _merge_bot(long_component, short_component),
    }
    if merged_bounds:
        config["optimize"] = {"bounds": copy.deepcopy(dict(merged_bounds))}
    provenance = _merge_metadata(long_component, short_component, phase=phase)
    if long_component.current_schema:
        config["config_version"] = V9_SCHEMA_VERSION
        return build_result_record(config, provenance={"merge_paretos": provenance})
    config["merge_paretos"] = provenance
    return config


def _add_pair(
    outputs: list[dict[str, Any]],
    seen_pairs: set[tuple[str, str]],
    stats: MergeStats,
    long_component: SideComponent,
    short_component: SideComponent,
    *,
    max_outputs: int,
    merged_bounds: Mapping[str, Any],
    phase: str,
) -> bool:
    pair_key = (long_component.config_hash, short_component.config_hash)
    if pair_key in seen_pairs:
        stats.duplicate_pairs += 1
        return len(outputs) >= max_outputs
    seen_pairs.add(pair_key)
    outputs.append(
        _build_merged_config(
            long_component,
            short_component,
            merged_bounds=merged_bounds,
            phase=phase,
        )
    )
    if phase == "core":
        stats.core_pair_added += 1
    else:
        stats.fill_pair_added += 1
    return len(outputs) >= max_outputs


def build_merged_configs(
    fronts: Sequence[LoadedFront],
    *,
    max_outputs: int,
) -> tuple[list[dict[str, Any]], MergeStats]:
    if max_outputs < 1:
        raise ValueError("--max must be at least 1")

    configs = [result_config_view(candidate.entry) for front in fronts for candidate in front.candidates]
    versions = {config.get("config_version") for config in configs}
    if V9_SCHEMA_VERSION in versions:
        if versions != {V9_SCHEMA_VERSION}:
            raise ValueError("current v9 and historical Pareto inputs cannot be merged together")
        portfolios = [config.get("bot", {}).get("portfolio", {}) for config in configs]
        if len({normalize_strategy_kind(portfolio.get("strategy_kind")) for portfolio in portfolios}) > 1:
            raise ValueError("v9 Pareto inputs must use the same portfolio strategy_kind")
        if len({portfolio.get("risk", {}).get("hsl", {}).get("scope", "coin") for portfolio in portfolios}) > 1:
            raise ValueError("v9 Pareto inputs must use the same portfolio HSL scope")

    all_components = _collect_all_components(fronts)
    if not all_components["long"]:
        raise ValueError("No enabled long side configs found in the input Pareto dirs")
    if not all_components["short"]:
        raise ValueError("No enabled short side configs found in the input Pareto dirs")

    core_components = _collect_core_components(fronts)
    if not core_components["long"]:
        core_components["long"] = dict(all_components["long"])
    if not core_components["short"]:
        core_components["short"] = dict(all_components["short"])

    merged_bounds = _merge_bounds(fronts)
    outputs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    stats = MergeStats()

    core_longs = _round_robin_by_front(core_components["long"].values())
    core_shorts = _round_robin_by_front(core_components["short"].values())
    for long_component in core_longs:
        for short_component in core_shorts:
            stats.core_pair_attempts += 1
            if _add_pair(
                outputs,
                seen_pairs,
                stats,
                long_component,
                short_component,
                max_outputs=max_outputs,
                merged_bounds=merged_bounds,
                phase="core",
            ):
                stats.capped = True
                return outputs, stats

    fill_longs = _round_robin_by_front(all_components["long"].values())
    fill_shorts = _round_robin_by_front(all_components["short"].values())
    if not fill_longs or not fill_shorts:
        return outputs, stats

    for offset in range(len(fill_shorts)):
        for idx, long_component in enumerate(fill_longs):
            short_component = fill_shorts[(idx + offset) % len(fill_shorts)]
            stats.fill_pair_attempts += 1
            if _add_pair(
                outputs,
                seen_pairs,
                stats,
                long_component,
                short_component,
                max_outputs=max_outputs,
                merged_bounds=merged_bounds,
                phase="fill",
            ):
                stats.capped = True
                return outputs, stats
    return outputs, stats


def _validate_output_dir(path: Path, fronts: Sequence[LoadedFront]) -> Path:
    output = path.resolve()
    for front in fronts:
        for source in (front.input_path, front.pareto_dir):
            source = source.resolve()
            if output.is_relative_to(source) or source.is_relative_to(output):
                raise ValueError(f"Output directory overlaps an input: {path} and {source}")
        if any(candidate.path.resolve().is_relative_to(output) for candidate in front.candidates):
            raise ValueError(f"Output directory contains an input candidate: {path}")
    return output


def _preflight_output_dir(
    path: Path, *, overwrite: bool
) -> dict[str, tuple[int, int, int, int]] | None:
    if not path.exists():
        return None
    entries = {}
    for item in path.iterdir():
        if item.is_symlink() or not item.is_file() or (
            item.name != ".DS_Store" and item.suffix != ".json"
        ):
            raise FileExistsError(f"Refusing to overwrite output path entry: {item}")
        if item.name != ".DS_Store" and not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {path} (use --overwrite to replace JSON outputs)"
            )
        info = item.stat()
        entries[item.name] = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return entries


def write_outputs(
    output_dir: Path,
    configs: Sequence[Mapping[str, Any]],
    fronts: Sequence[LoadedFront],
    stats: MergeStats,
    *,
    max_outputs: int,
    overwrite: bool,
) -> list[Path]:
    output_dir = _validate_output_dir(output_dir, fronts)
    existing = _preflight_output_dir(output_dir, overwrite=overwrite)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    staged = workspace / "new"
    backup = workspace / "previous"
    try:
        staged.mkdir(mode=output_dir.stat().st_mode if existing is not None else 0o777)
        written = _stage_outputs(staged, configs, fronts, stats, max_outputs=max_outputs)
        if existing is not None and ".DS_Store" in existing:
            shutil.copy2(output_dir / ".DS_Store", staged / ".DS_Store")
        if (
            output_dir.is_symlink()
            or _preflight_output_dir(output_dir, overwrite=overwrite) != existing
        ):
            raise FileExistsError(f"Output directory changed while staging: {output_dir}")
        if existing is not None:
            output_dir.rename(backup)
        try:
            if backup.exists() and _preflight_output_dir(backup, overwrite=overwrite) != existing:
                raise FileExistsError(f"Output directory changed during publication: {output_dir}")
            staged.rename(output_dir)
        except OSError:
            if backup.exists():
                backup.rename(output_dir)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        # If restoring the previous output failed, leave it available for recovery.
        if not backup.exists():
            shutil.rmtree(workspace)
    return [output_dir / path.name for path in written]


def _stage_outputs(
    output_dir: Path,
    configs: Sequence[Mapping[str, Any]],
    fronts: Sequence[LoadedFront],
    stats: MergeStats,
    *,
    max_outputs: int,
) -> list[Path]:
    width = max(4, len(str(len(configs))))
    written: list[Path] = []
    for idx, config in enumerate(configs):
        path = output_dir / f"{idx:0{width}d}_{_json_fingerprint(config)}.json"
        with open(path, "w", encoding="utf-8") as f:
            dump_json_streamlined(config, f, indent=2, sort_keys=True)
            f.write("\n")
        written.append(path)

    index = {
        "tool": "passivbot tool merge-paretos",
        "inputs": [str(front.pareto_dir) for front in fronts],
        "max_outputs": max_outputs,
        "count": len(configs),
        "stats": {
            "core_pair_attempts": stats.core_pair_attempts,
            "core_pair_added": stats.core_pair_added,
            "fill_pair_attempts": stats.fill_pair_attempts,
            "fill_pair_added": stats.fill_pair_added,
            "duplicate_pairs": stats.duplicate_pairs,
            "capped": stats.capped,
        },
        "files": [path.name for path in written],
    }
    index_path = output_dir / "index.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, sort_keys=True)
        f.write("\n")
    written.append(index_path)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="passivbot tool merge-paretos",
        description=(
            "Merge two or more Pareto fronts into long/short starting configs. "
            "All positional paths except the last are input run/pareto dirs; "
            "the last path is the output dir."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Input Pareto/run dirs followed by the output directory",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=DEFAULT_MAX_OUTPUTS,
        dest="max_outputs",
        help=f"Maximum merged configs to write (default: {DEFAULT_MAX_OUTPUTS})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing JSON files in the output directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the merge summary without writing files",
    )
    return parser


def run_from_args(args: argparse.Namespace) -> int:
    if len(args.paths) < 3:
        raise SystemExit("Expected at least two input Pareto/run dirs and one output dir")
    input_paths = [Path(raw).expanduser() for raw in args.paths[:-1]]
    output_dir = Path(args.paths[-1]).expanduser()
    fronts = _load_fronts(input_paths)
    _validate_output_dir(output_dir, fronts)
    configs, stats = build_merged_configs(fronts, max_outputs=args.max_outputs)

    print(f"Loaded {len(fronts)} Pareto fronts:")
    for front in fronts:
        print(f"  [{front.index}] {front.pareto_dir} ({len(front.candidates)} candidates)")
    print(f"Generated {len(configs)} merged configs (max {args.max_outputs}).")
    print(
        "Core added {core}; fill added {fill}; duplicates skipped {duplicates}.".format(
            core=stats.core_pair_added,
            fill=stats.fill_pair_added,
            duplicates=stats.duplicate_pairs,
        )
    )

    if args.dry_run:
        print(f"Dry run: no files written. Output dir would be {output_dir}")
        return 0

    written = write_outputs(
        output_dir,
        configs,
        fronts,
        stats,
        max_outputs=args.max_outputs,
        overwrite=args.overwrite,
    )
    print(f"Wrote {len(configs)} configs plus index to {output_dir.resolve()}")
    print(f"Index: {written[-1]}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        return run_from_args(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
