from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Iterable, Sequence

from .access import require_config_dict
from .limits import resolve_reducer_mode
from .log_output import log_config_message
from .metrics import (
    canonicalize_metric_name,
    reject_retired_metric,
    CORE_METRIC_CATALOG,
    KNOWN_METRICS,
    metric_base_name,
)
from .reducers import (
    REDUCER_ALIASES,
    SUPPORTED_REDUCERS,
    normalize_reducer,
    reducer_from_aliases,
)

OBJECTIVE_GOALS = ("min", "max")
SCORING_ENTRY_FIELDS = {"metric", "goal", "scenario", *REDUCER_ALIASES}


class ScenarioSelection(Enum):
    INHERIT = "inherit"


DEFAULT_OBJECTIVE_GOALS = {
    name: {"maximize": "max", "minimize": "min"}[item["role"]]
    for name, item in CORE_METRIC_CATALOG.items()
    if item["role"] != "limit"
}


@dataclass(frozen=True)
class ObjectiveSpec:
    metric: str
    goal: str
    scenario: str | None | ScenarioSelection = ScenarioSelection.INHERIT
    reducer: str | None = None

    @property
    def engine_sign(self) -> float:
        return -1.0 if self.goal == "max" else 1.0

    def to_config(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"metric": self.metric, "goal": self.goal}
        if self.scenario is not ScenarioSelection.INHERIT:
            payload["scenario"] = self.scenario
        if self.reducer is not None:
            payload["reducer"] = self.reducer
        return payload


@dataclass(frozen=True)
class KeyedObjectiveSpec(ObjectiveSpec):
    """An objective spec carrying its canonical key within its original scoring list.

    Selection tools address objectives by key; a subset of a multi-basis scoring list keeps
    the qualified keys it had in the full list.
    """

    key: str = ""


@dataclass(frozen=True)
class ObjectiveBasis:
    scenario: str | None
    reducer: str | None


def _normalize_goal(value: Any, *, path: str) -> str:
    goal = str(value or "").strip().lower()
    if goal not in OBJECTIVE_GOALS:
        allowed = ", ".join(OBJECTIVE_GOALS)
        raise ValueError(f"{path} must be one of {{{allowed}}}, got {value!r}")
    return goal


def _normalize_scenario(value: Any, *, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"{path} must be a scenario label string or null, got {value!r}"
        )
    scenario = value.strip()
    if not scenario:
        raise ValueError(f"{path} must be a non-empty scenario label or null")
    return scenario


def default_objective_goal(metric: str) -> str | None:
    return DEFAULT_OBJECTIVE_GOALS.get(metric_base_name(metric))


def _normalize_spec(
    item: Any,
    *,
    index: int,
    unknown_goal: str,
) -> tuple[ObjectiveSpec, bool]:
    if isinstance(item, ObjectiveSpec):
        reject_retired_metric(
            item.metric, path=f"config.optimize.scoring[{index}].metric"
        )
        scenario = item.scenario
        if scenario is not ScenarioSelection.INHERIT:
            scenario = _normalize_scenario(
                scenario,
                path=f"config.optimize.scoring[{index}].scenario",
            )
        spec = ObjectiveSpec(
            metric=canonicalize_metric_name(item.metric),
            goal=_normalize_goal(
                item.goal, path=f"config.optimize.scoring[{index}].goal"
            ),
            scenario=scenario,
            reducer=normalize_reducer(
                item.reducer,
                path=f"config.optimize.scoring[{index}].reducer",
            ),
        )
        if isinstance(spec.scenario, str) and spec.reducer is not None:
            raise ValueError(
                f"config.optimize.scoring[{index}] cannot set both a named scenario "
                "and reducer"
            )
        carried_key = getattr(item, "key", "")
        if carried_key:
            # A keyed spec keeps the key it had in its original scoring list.
            spec = KeyedObjectiveSpec(
                metric=spec.metric,
                goal=spec.goal,
                scenario=spec.scenario,
                reducer=spec.reducer,
                key=canonical_objective_key(carried_key),
            )
        return spec, False

    if isinstance(item, str):
        reject_retired_metric(item, path=f"config.optimize.scoring[{index}]")
        metric = canonicalize_metric_name(item.strip())
        if not metric:
            raise ValueError(
                f"config.optimize.scoring[{index}] must be a non-empty metric name"
            )
        goal = default_objective_goal(metric)
        if goal is None:
            if unknown_goal == "error":
                raise ValueError(
                    f"config.optimize.scoring[{index}]={item!r} has no default optimization goal; "
                    "use the object form with explicit goal"
                )
            goal = unknown_goal
        return ObjectiveSpec(metric=metric, goal=goal), True

    if isinstance(item, dict):
        unknown_fields = sorted(set(item) - SCORING_ENTRY_FIELDS)
        if unknown_fields:
            raise ValueError(
                f"config.optimize.scoring[{index}] has unknown field(s): "
                f"{', '.join(unknown_fields)}"
            )
        reject_retired_metric(
            item.get("metric", ""), path=f"config.optimize.scoring[{index}].metric"
        )
        metric = canonicalize_metric_name(str(item.get("metric", "")).strip())
        if not metric:
            raise ValueError(
                f"config.optimize.scoring[{index}].metric must be a non-empty string"
            )
        raw_goal = item.get("goal")
        if raw_goal is None:
            goal = default_objective_goal(metric)
            if goal is None:
                if unknown_goal == "error":
                    raise ValueError(
                        f"config.optimize.scoring[{index}] for metric {metric!r} must set goal"
                    )
                goal = unknown_goal
        else:
            goal = _normalize_goal(
                raw_goal, path=f"config.optimize.scoring[{index}].goal"
            )
        scenario = (
            _normalize_scenario(
                item.get("scenario"),
                path=f"config.optimize.scoring[{index}].scenario",
            )
            if "scenario" in item
            else ScenarioSelection.INHERIT
        )
        reducer, _reducer_present = reducer_from_aliases(
            item,
            path=f"config.optimize.scoring[{index}]",
        )
        if isinstance(scenario, str) and reducer is not None:
            raise ValueError(
                f"config.optimize.scoring[{index}] cannot set both a named scenario "
                "and reducer"
            )
        return (
            ObjectiveSpec(
                metric=metric,
                goal=goal,
                scenario=scenario,
                reducer=reducer,
            ),
            False,
        )

    raise ValueError(
        "config.optimize.scoring entries must be strings or objects like "
        "{metric: ..., goal: min|max, scenario: label|null, reducer: mean|min|max|std|median}"
    )


def objective_identity(spec: ObjectiveSpec) -> tuple[str, str | None, str | None]:
    """Return the authored ``(metric, scenario, reducer)`` identity of an objective.

    An inherited scenario and an explicit null scenario share an identity when they use the
    same reducer: the inherited form either resolves to that same suite basis or is invalid.
    """
    scenario = spec.scenario if isinstance(spec.scenario, str) else None
    return spec.metric, scenario, spec.reducer


def _repeated_metrics(specs: Iterable[ObjectiveSpec]) -> set[str]:
    distinct: dict[str, set[ObjectiveSpec]] = {}
    for spec in specs:
        distinct.setdefault(spec.metric, set()).add(spec)
    return {metric for metric, items in distinct.items() if len(items) > 1}


def _validate_objective_bases(specs: Sequence[ObjectiveSpec]) -> None:
    """Enforce the explicit-basis rule for metrics scored from more than one basis."""

    seen: dict[tuple[str, str | None, str | None], tuple[int, ObjectiveSpec]] = {}
    for idx, spec in enumerate(specs):
        identity = objective_identity(spec)
        previous = seen.get(identity)
        if previous is not None and previous[1] != spec:
            raise ValueError(
                f"config.optimize.scoring[{idx}] conflicts with another objective for "
                f"{spec.metric!r} on the same basis (config.optimize.scoring[{previous[0]}])"
            )
        seen.setdefault(identity, (idx, spec))
    repeated = _repeated_metrics(specs)
    for idx, spec in enumerate(specs):
        if spec.metric not in repeated:
            continue
        if not isinstance(spec.scenario, str) and spec.reducer is None:
            raise ValueError(
                f"config.optimize.scoring[{idx}] conflicts with another objective for "
                f"{spec.metric!r}: it repeats the metric without an explicit basis; when a "
                "metric is scored more than once, every entry for it must set either a named "
                "scenario or a reducer"
            )
        if isinstance(spec.scenario, str) and "," in spec.scenario:
            raise ValueError(
                f"config.optimize.scoring[{idx}].scenario {spec.scenario!r} for repeated "
                f"metric {spec.metric!r} must not contain ','"
            )


def require_suite_for_scenario_objectives(
    specs: Sequence[ObjectiveSpec],
    *,
    remedy: str = "enable the optimizer suite or remove the scenario selector",
) -> None:
    """Reject objectives that select a named scenario outside suite evaluation.

    Without a suite there is one scenario-less result, so a named-scenario objective would
    silently score the exchange reduction under a scenario label.
    """

    for idx, spec in enumerate(specs):
        if isinstance(spec.scenario, str):
            raise ValueError(
                f"scenario-specific scoring objective on {spec.metric!r} requires suite "
                f"mode (config.optimize.scoring[{idx}] selects scenario "
                f"{spec.scenario!r}); {remedy}."
            )


def normalize_scoring_entries(
    scoring: Sequence[Any] | None,
    *,
    dedupe: bool = True,
    unknown_goal: str = "error",
) -> tuple[list[ObjectiveSpec], bool]:
    """Normalize scoring entries.

    The same metric may appear more than once when each entry selects a distinct explicit
    basis (a named scenario or a reducer). Exact duplicates are removed when ``dedupe`` is
    true; entries sharing a basis with a different goal are rejected.
    """
    if scoring is None:
        return [], False
    if not isinstance(scoring, (list, tuple)):
        raise ValueError(
            "config.optimize.scoring must be a list of metric names or scoring objects"
        )
    normalized: list[ObjectiveSpec] = []
    changed = False
    seen_specs: set[ObjectiveSpec] = set()
    for idx, item in enumerate(scoring):
        spec, converted_legacy = _normalize_spec(
            item, index=idx, unknown_goal=unknown_goal
        )
        changed = changed or converted_legacy or not isinstance(item, ObjectiveSpec)
        if dedupe and spec in seen_specs:
            continue
        normalized.append(spec)
        seen_specs.add(spec)
    _validate_objective_bases(normalized)
    return normalized, changed


def normalize_scoring_config(
    config: dict, *, verbose: bool = True, tracker=None
) -> None:
    optimize_cfg = require_config_dict(config, "optimize")
    before = optimize_cfg.get("scoring", [])
    normalized, changed = normalize_scoring_entries(before, unknown_goal="error")
    normalized_payload = [spec.to_config() for spec in normalized]
    optimize_cfg["scoring"] = normalized_payload
    if changed and before != normalized_payload:
        log_config_message(
            verbose,
            20,
            "normalized optimize.scoring to canonical schema (%d entries)",
            len(normalized_payload),
        )
        if tracker is not None:
            tracker.update(["optimize", "scoring"], before, normalized_payload)


def extract_objective_specs(config_or_scoring: Any) -> list[ObjectiveSpec]:
    if isinstance(config_or_scoring, dict):
        scoring = config_or_scoring.get("optimize", {}).get("scoring", [])
    else:
        scoring = config_or_scoring
    normalized, _ = normalize_scoring_entries(scoring, dedupe=False, unknown_goal="min")
    return normalized


def objective_metric_names(config_or_scoring: Any) -> list[str]:
    return [spec.metric for spec in extract_objective_specs(config_or_scoring)]


def objective_goal_map(config_or_scoring: Any) -> dict[str, str]:
    """Map canonical objective keys to goals."""

    specs = extract_objective_specs(config_or_scoring)
    return {key: spec.goal for key, spec in zip(objective_keys(specs), specs)}


def objective_index_map(config_or_scoring: Any) -> dict[str, list[int]]:
    """Map each base metric to every objective index that scores it."""

    mapping: dict[str, list[int]] = {}
    for idx, spec in enumerate(extract_objective_specs(config_or_scoring)):
        mapping.setdefault(spec.metric, []).append(idx)
    return mapping


def objective_spec_by_metric(config_or_scoring: Any) -> dict[str, ObjectiveSpec]:
    """Map metrics to specs; only valid when no metric is scored from more than one basis.

    Callers that may see multi-basis scoring use :func:`objective_spec_by_key`.
    """

    specs = extract_objective_specs(config_or_scoring)
    repeated = _repeated_metrics(specs)
    if repeated:
        raise ValueError(
            "objective_spec_by_metric is ambiguous for metrics scored from more than one "
            f"basis ({', '.join(sorted(repeated))}); use objective_spec_by_key"
        )
    return {spec.metric: spec for spec in specs}


def objective_key(spec: ObjectiveSpec, specs: Sequence[ObjectiveSpec]) -> str:
    """Return the canonical disambiguated key of ``spec`` within ``specs``.

    A metric scored once keeps its bare name. A metric scored from several bases is keyed as
    ``metric.reducer`` or ``metric@scenario``.
    """

    if getattr(spec, "key", ""):
        return spec.key
    if spec.metric not in _repeated_metrics(specs):
        return spec.metric
    if isinstance(spec.scenario, str):
        return f"{spec.metric}@{spec.scenario}"
    if spec.reducer is not None:
        return f"{spec.metric}.{spec.reducer}"
    raise ValueError(
        f"objective {spec.metric!r} is scored more than once and must set either a named "
        "scenario or a reducer"
    )


def objective_keys(specs: Sequence[ObjectiveSpec]) -> list[str]:
    """Return canonical objective keys, in scoring order."""

    specs = list(specs)
    repeated = _repeated_metrics(specs)
    keys: list[str] = []
    for spec in specs:
        carried = getattr(spec, "key", "")
        if carried:
            keys.append(carried)
        elif spec.metric not in repeated:
            keys.append(spec.metric)
        else:
            keys.append(objective_key(spec, specs))
    return keys


def objective_spec_by_key(config_or_scoring: Any) -> dict[str, ObjectiveSpec]:
    """Map canonical objective keys to their specs."""

    if isinstance(config_or_scoring, (list, tuple)) and all(
        isinstance(item, ObjectiveSpec) for item in config_or_scoring
    ):
        specs = list(config_or_scoring)
    else:
        specs = extract_objective_specs(config_or_scoring)
    return dict(zip(objective_keys(specs), specs))


def spec_objective_key(spec: ObjectiveSpec) -> str:
    """Return the carried key of a keyed spec, else the bare metric."""

    return getattr(spec, "key", "") or spec.metric


def keyed_objective_specs(specs: Sequence[ObjectiveSpec]) -> list[KeyedObjectiveSpec]:
    """Attach canonical keys to specs; specs that already carry a key keep it."""

    specs = list(specs)
    # Unkeyed specs are qualified against the full list, keyed entries included, so a
    # metric scored once by a keyed spec and once by a plain spec keys both entries.
    keyed: list[KeyedObjectiveSpec] = []
    for spec, key in zip(specs, objective_keys(specs)):
        if isinstance(spec, KeyedObjectiveSpec) and spec.key == key:
            keyed.append(spec)
        else:
            keyed.append(
                KeyedObjectiveSpec(
                    metric=spec.metric,
                    goal=spec.goal,
                    scenario=spec.scenario,
                    reducer=spec.reducer,
                    key=key,
                )
            )
    return keyed


def parse_objective_key(key: str) -> tuple[str, str | None, str | None]:
    """Split an objective key into ``(base_metric, reducer, scenario)``.

    Accepts a bare metric, ``metric.reducer`` and ``metric@scenario``. Unrecognized keys are
    returned unchanged as a bare name so callers can report them.
    """

    name = str(key).strip()
    if "@" in name:
        base, scenario = name.split("@", 1)
        base = base.strip()
        scenario = scenario.strip()
        if base in KNOWN_METRICS and scenario:
            return base, None, scenario
    if "." in name:
        base, reducer = name.rsplit(".", 1)
        base = base.strip()
        reducer = reducer.strip().lower()
        if base in KNOWN_METRICS and reducer in SUPPORTED_REDUCERS:
            return base, reducer, None
    return name, None, None


def canonical_objective_key(key: str) -> str:
    """Return the canonical spelling of an objective key (lowercase reducer suffix).

    ``metric.MIN`` and ``metric.min`` name the same objective; unrecognized keys are
    returned stripped and otherwise unchanged.
    """

    base, reducer, scenario = parse_objective_key(key)
    if scenario is not None:
        return f"{base}@{scenario}"
    if reducer is not None:
        return f"{base}.{reducer}"
    return base


def resolve_objective_basis(
    spec: ObjectiveSpec,
    *,
    default_scenario: str | None,
    reducer_cfg: dict[str, Any] | None,
) -> ObjectiveBasis:
    scenario = (
        default_scenario
        if spec.scenario is ScenarioSelection.INHERIT
        else spec.scenario
    )
    if scenario is not None:
        if spec.reducer is not None:
            raise ValueError(
                f"scoring objective {spec.metric!r} resolves to scenario {scenario!r} "
                f"and cannot also use reducer {spec.reducer!r}; set scenario to null "
                "to use suite reduction"
            )
        return ObjectiveBasis(scenario=scenario, reducer=None)
    reducer = spec.reducer or resolve_reducer_mode(spec.metric, reducer_cfg)
    return ObjectiveBasis(scenario=None, reducer=reducer)


def resolve_run_objective_bases(
    specs: Sequence[ObjectiveSpec],
    *,
    suite_enabled: bool,
    objective_scenario: Any = None,
    reducer_cfg: dict[str, Any] | None = None,
) -> list[ObjectiveBasis]:
    """Resolve each scoring objective's basis from one optimization run's configuration.

    Outside suite mode objectives reduce per exchange with their explicit reducer (or mean).
    In suite mode an inherited scenario comes from ``optimize.objective_scenario`` and an
    inherited reducer from the suite reducer configuration.
    """

    if not suite_enabled:
        return [
            ObjectiveBasis(scenario=None, reducer=spec.reducer or "mean") for spec in specs
        ]
    default_scenario = (
        str(objective_scenario).strip() or None if objective_scenario is not None else None
    )
    return [
        resolve_objective_basis(
            spec,
            default_scenario=default_scenario,
            reducer_cfg=dict(reducer_cfg) if reducer_cfg else None,
        )
        for spec in specs
    ]


def to_engine_value(spec: ObjectiveSpec, raw_value: float) -> float:
    value = float(raw_value)
    if math.isnan(value):
        raise ValueError("undefined objective cannot be adapted")
    return (2.0 / math.pi) * math.atan(value * spec.engine_sign)


def from_engine_value(spec: ObjectiveSpec, engine_value: float) -> float:
    value = float(engine_value)
    if not math.isfinite(value) or abs(value) > 1:
        raise ValueError("invalid adapted objective")
    return (
        math.copysign(math.inf, value)
        if abs(value) == 1
        else math.tan(value * math.pi / 2)
    ) * spec.engine_sign


def dominates_objectives(
    lhs: Sequence[float],
    rhs: Sequence[float],
    specs: Sequence[ObjectiveSpec],
) -> bool:
    better_in_one = False
    for a, b, spec in zip(lhs, rhs, specs):
        if spec.goal == "max":
            if a > b:
                better_in_one = True
            elif a < b:
                return False
        else:
            if a < b:
                better_in_one = True
            elif a > b:
                return False
    return better_in_one


def objective_display_name(spec: ObjectiveSpec) -> str:
    basis = ""
    if isinstance(spec.scenario, str):
        basis = f", scenario={spec.scenario}"
    elif spec.scenario is None:
        basis = ", reducer"
    if spec.reducer is not None:
        basis += f"={spec.reducer}"
    return f"{spec.metric} ({spec.goal}{basis})"


def default_scoring_weights() -> dict[str, float]:
    weights: dict[str, float] = {}
    for metric, goal in DEFAULT_OBJECTIVE_GOALS.items():
        weight = -1.0 if goal == "max" else 1.0
        weights[metric] = weight
        canonical = canonicalize_metric_name(metric)
        weights.setdefault(canonical, weight)
    return weights
