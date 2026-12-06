from __future__ import annotations

from copy import deepcopy
from difflib import get_close_matches
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from config.limits import resolve_limit_basis
from config.metrics import KNOWN_METRICS, canonical_metric_name, metric_base_name, metric_stat_key


_BOUNDARY_VIOLATION_EPSILON = 1e-12
_KNOWN_LIMIT_METRICS = KNOWN_METRICS


ObjectiveBasisTuple = Tuple[str, Optional[str], Optional[str]]


def _basis_matches(
    objective_basis: ObjectiveBasisTuple, scenario: Optional[str], reducer: Optional[str]
) -> bool:
    _metric, obj_scenario, obj_reducer = objective_basis
    return obj_scenario == scenario and (scenario is not None or obj_reducer == reducer)


def _auto_limit_goal(
    entry: Dict[str, Any],
    metric: str,
    objective_bases: Sequence[ObjectiveBasisTuple],
    objective_goals: Sequence[str],
    reducer_cfg: Optional[Dict[str, Any]],
) -> Optional[str]:
    """Return the scoring goal an ``auto`` limit inherits, or None when ``metric`` is unscored.

    Objectives on the limit's exact basis decide first; otherwise every objective scoring the
    metric must agree on one goal.
    """
    scored = [
        (basis, goal)
        for basis, goal in zip(objective_bases, objective_goals)
        if basis[0] == metric
    ]
    if not scored:
        return None
    basis = resolve_limit_basis(entry, reducer_cfg=reducer_cfg)
    exact = {
        goal for objective_basis, goal in scored
        if _basis_matches(objective_basis, basis.scenario, basis.reducer)
    }
    goals = exact or {goal for _basis, goal in scored}
    if len(goals) > 1:
        raise ValueError(
            f"limit metric {metric!r} uses penalize_if 'auto', but its scoring objectives "
            "have conflicting goals; set an explicit penalty direction"
        )
    return goals.pop()


def resolve_auto_limit_entries(
    limits: Iterable[Dict[str, Any]],
    scoring_weights: Dict[str, float],
    *,
    objective_bases: Optional[Sequence[ObjectiveBasisTuple]] = None,
    objective_goals: Optional[Sequence[str]] = None,
    reducer_cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Resolve legacy ``penalize_if=auto`` entries using optimizer scoring directions.

    When ``objective_bases`` and aligned ``objective_goals`` describe the scoring objectives,
    a scored metric inherits the goal of the objective on the limit's own basis (or the shared
    goal of all objectives scoring it). Catalog ``scoring_weights`` apply to unscored metrics.
    """
    weights = scoring_weights or {}
    if objective_bases is not None and objective_goals is not None:
        if len(objective_bases) != len(objective_goals):
            raise ValueError("objective_bases and objective_goals must align")
        scoring = (list(objective_bases), list(objective_goals))
    else:
        scoring = None
    resolved: List[Dict[str, Any]] = []
    for raw_entry in limits:
        entry = deepcopy(raw_entry)
        if not bool(entry.get("enabled", True)):
            resolved.append(entry)
            continue
        mode = entry.get("penalize_if") or "greater_than"
        if mode == "auto":
            metric = entry.get("metric")
            if not metric:
                continue
            canonical_metric = canonical_metric_name(str(metric))
            _validate_limit_metric(canonical_metric, raw_entry)
            goal = (
                _auto_limit_goal(entry, canonical_metric, *scoring, reducer_cfg)
                if scoring is not None
                else None
            )
            if goal is not None:
                entry["penalize_if"] = "less_than" if goal == "max" else "greater_than"
            else:
                weight = weights.get(canonical_metric)
                if weight is None:
                    raise ValueError(
                        f"limit metric {canonical_metric!r} requires an explicit penalty direction"
                    )
                entry["penalize_if"] = "less_than" if weight < 0 else "greater_than"
        resolved.append(entry)
    return resolved


def expand_limit_checks(
    limits: Iterable[Dict[str, Any]],
    scoring_weights: Dict[str, float],
    *,
    penalty_weight: float,
    objective_index_map: Optional[Dict[str, List[int]]] = None,
    reducer_cfg: Optional[Dict[str, Any]] = None,
    objective_bases: Optional[Sequence[Tuple[str, Optional[str], Optional[str]]]] = None,
    objective_goals: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Transform normalized limit entries into executable checks.

    ``objective_bases`` lists each scoring objective's resolved ``(metric, scenario, reducer)``
    in objective order. A violated limit targets the objectives whose basis matches its own
    exactly; without an exact match it targets every objective scoring the same metric, and a
    limit on a metric that is not scored applies globally. ``objective_goals`` (aligned with
    ``objective_bases``) lets ``penalize_if=auto`` follow the authored scoring goals.
    """
    if not limits:
        return []
    weights = scoring_weights or {}
    checks: List[Dict[str, Any]] = []
    for entry in resolve_auto_limit_entries(
        limits,
        weights,
        objective_bases=objective_bases,
        objective_goals=objective_goals,
        reducer_cfg=reducer_cfg,
    ):
        raw_entry = entry
        if isinstance(entry, dict) and not bool(entry.get("enabled", True)):
            continue
        metric = entry.get("metric")
        if not metric:
            continue
        metric = canonical_metric_name(str(metric))
        _validate_limit_metric(metric, raw_entry)
        mode = entry.get("penalize_if") or "greater_than"
        if mode in {
            "greater_than",
            "greater_than_or_equal",
            "less_than",
            "less_than_or_equal",
            "equal_to",
            "not_equal",
        }:
            check = _build_single_bound_check(
                entry,
                metric,
                mode,
                penalty_weight,
                objective_index_map,
                reducer_cfg,
                objective_bases,
            )
            if check:
                checks.append(check)
        elif mode == "outside_range":
            check = _build_range_check(
                entry,
                metric,
                penalty_weight,
                mode,
                objective_index_map,
                reducer_cfg,
                objective_bases,
            )
            if check:
                checks.append(check)
        elif mode == "inside_range":
            check = _build_range_check(
                entry,
                metric,
                penalty_weight,
                mode,
                objective_index_map,
                reducer_cfg,
                objective_bases,
            )
            if check:
                checks.append(check)
        else:
            raise ValueError(f"Unsupported penalize_if '{mode}' for limit on {metric}.")
    return checks


def _validate_limit_metric(metric: str, raw_entry: Dict[str, Any]) -> None:
    if metric in _KNOWN_LIMIT_METRICS:
        return

    suggestions = []
    mean_1pct_variant = metric.replace("_mean_", "_mean_1pct_")
    if mean_1pct_variant in _KNOWN_LIMIT_METRICS:
        suggestions.append(mean_1pct_variant)
    suggestions.extend(
        candidate
        for candidate in get_close_matches(metric, sorted(_KNOWN_LIMIT_METRICS), n=5, cutoff=0.55)
        if candidate not in suggestions
    )
    hint = ""
    if suggestions:
        hint = f" Did you mean: {', '.join(suggestions[:3])}?"
    source = ""
    if isinstance(raw_entry, dict) and raw_entry.get("metric") != metric:
        source = f" (from {raw_entry.get('metric')!r})"
    raise ValueError(f"unknown optimizer limit metric {metric!r}{source}.{hint}")


def compute_limit_violation(check: Dict[str, Any], value: Optional[float]) -> float:
    import math
    from metrics_schema import MetricAggregationError
    if value is None or isinstance(value, bool) or math.isnan(value):
        raise MetricAggregationError("selected optimizer limit metric unavailable")
    weight = check.get("penalty_weight", 1.0)
    mode = check["mode"]
    if mode == "greater_than":
        bound = check["bound"]
        if value > bound:
            return (value - bound) * weight
    elif mode == "greater_than_or_equal":
        bound = check["bound"]
        if value >= bound:
            return max(value - bound, _BOUNDARY_VIOLATION_EPSILON) * weight
    elif mode == "less_than":
        bound = check["bound"]
        if value < bound:
            return (bound - value) * weight
    elif mode == "less_than_or_equal":
        bound = check["bound"]
        if value <= bound:
            return max(bound - value, _BOUNDARY_VIOLATION_EPSILON) * weight
    elif mode == "equal_to":
        bound = check["bound"]
        if value == bound:
            return _BOUNDARY_VIOLATION_EPSILON * weight
    elif mode == "not_equal":
        bound = check["bound"]
        if value != bound:
            return max(abs(value - bound), _BOUNDARY_VIOLATION_EPSILON) * weight
    elif mode == "outside_range":
        low, high = check["range"]
        if value < low:
            return (low - value) * weight
        if value > high:
            return (value - high) * weight
    elif mode == "inside_range":
        low, high = check["range"]
        if low <= value <= high:
            distance = min(value - low, high - value)
            return distance * weight
    else:
        raise ValueError(f"Unsupported limit mode '{mode}'.")
    return 0.0


def _limit_objective_indexes(
    metric: str,
    basis: Any,
    objective_index_map: Optional[Dict[str, List[int]]],
    objective_bases: Optional[Sequence[Tuple[str, Optional[str], Optional[str]]]],
) -> List[int]:
    if objective_bases:
        exact = [
            idx
            for idx, objective_basis in enumerate(objective_bases)
            if objective_basis[0] == metric
            and _basis_matches(objective_basis, basis.scenario, basis.reducer)
        ]
        if exact:
            return exact
    return list(objective_index_map.get(metric, [])) if objective_index_map else []


def _ensure_float(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_single_bound_check(
    entry: Dict[str, Any],
    metric: str,
    mode: str,
    penalty_weight: float,
    objective_index_map: Optional[Dict[str, List[int]]],
    reducer_cfg: Optional[Dict[str, Any]],
    objective_bases: Optional[Sequence[Tuple[str, Optional[str], Optional[str]]]] = None,
) -> Optional[Dict[str, Any]]:
    bound = entry.get("value")
    numeric_bound = _ensure_float(bound)
    if numeric_bound is None:
        return None
    basis = resolve_limit_basis(entry, reducer_cfg=reducer_cfg)
    metric_key = metric_stat_key(metric, basis.reducer)
    return {
        "metric": metric,
        "metric_key": metric_key,
        "mode": mode,
        "bound": numeric_bound,
        "penalty_weight": penalty_weight,
        "reducer": basis.reducer,
        "scenario": basis.scenario,
        "objective_indexes": _limit_objective_indexes(
            metric, basis, objective_index_map, objective_bases
        ),
    }


def _build_range_check(
    entry: Dict[str, Any],
    metric: str,
    penalty_weight: float,
    mode: str,
    objective_index_map: Optional[Dict[str, List[int]]],
    reducer_cfg: Optional[Dict[str, Any]],
    objective_bases: Optional[Sequence[Tuple[str, Optional[str], Optional[str]]]] = None,
) -> Optional[Dict[str, Any]]:
    rng = entry.get("range")
    if not isinstance(rng, (list, tuple)) or len(rng) != 2:
        return None
    low = _ensure_float(rng[0])
    high = _ensure_float(rng[1])
    if low is None or high is None:
        return None
    if low > high:
        low, high = high, low
    basis = resolve_limit_basis(entry, reducer_cfg=reducer_cfg)
    metric_key = metric_stat_key(metric, basis.reducer)
    return {
        "metric": metric,
        "metric_key": metric_key,
        "mode": mode,
        "range": (low, high),
        "penalty_weight": penalty_weight,
        "reducer": basis.reducer,
        "scenario": basis.scenario,
        "objective_indexes": _limit_objective_indexes(
            metric, basis, objective_index_map, objective_bases
        ),
    }
