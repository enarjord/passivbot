"""Metric requests and invalid results shared by optimizer scorers."""

from __future__ import annotations

from typing import Any, Sequence

from config.metrics import CORE_METRIC_DEFINITION_VERSION, metric_base_name, metric_stat_key
from config.scoring import extract_objective_specs, to_engine_value


INVALID_BACKTEST_CANDIDATE_PENALTY = 1e18


def _format_available_metric_keys(metrics: dict[str, Any], *, limit: int = 20) -> str:
    keys = sorted(str(key) for key in metrics)
    if not keys:
        return "<none>"
    rendered = ", ".join(keys[:limit])
    if len(keys) > limit:
        rendered += f", ... ({len(keys) - limit} more)"
    return rendered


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
