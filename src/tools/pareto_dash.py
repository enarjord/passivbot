"""Pareto Dashboard - Interactive explorer for optimization results.

Usage:
    python src/tools/pareto_dash.py --data-root optimize_results --host 127.0.0.1 --port 8050
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from glob import glob
from typing import Any, Dict, Iterable, List, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import re

# Keep sibling tool entrypoints from shadowing application modules.
if __package__ in (None, "", "src.tools"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opt_utils import load_results
from config.limits import normalize_limit_entries
from config.result_records import extract_result_config, result_config_view
from config.scoring import (
    ObjectiveSpec,
    default_scoring_weights,
    dominates_objectives,
    extract_objective_specs,
    objective_keys,
    parse_objective_key,
)
from limit_utils import resolve_auto_limit_entries
from config.metrics import KNOWN_METRICS, STAT_SUFFIXES, displayed_stat_key, reject_retired_metric
from metrics_schema import copy_metric_value, require_metric_definition
from json_utils import json_dumps_streamlined
from pareto_explorer import default_pareto_goal


def discover_runs(root: str) -> List[str]:
    pattern = os.path.join(root, "*", "pareto")
    runs = []
    for path in glob(pattern):
        run_dir = os.path.dirname(path)
        if os.path.isdir(run_dir):
            runs.append(run_dir)
    runs.sort()
    return runs


def _flatten_numeric(source: dict, prefix: str = "") -> Dict[str, float]:
    flattened: Dict[str, float] = {}
    for key, value in source.items():
        if not key:
            continue
        path = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"
        if isinstance(value, dict):
            flattened.update(_flatten_numeric(value, path))
        elif isinstance(value, (int, float, np.number)):
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(numeric):
                flattened[path] = numeric
    return flattened


def _project_value(payload, key, column, statuses):
    """Finite chart coordinate plus separately preserved source status metadata."""
    copied = copy_metric_value(payload, key, output_name=column)
    status = copied.get("metric_status", {}).get(column)
    if status is not None:
        statuses[column] = status
    return np.nan if copied[column] is None else copied[column]


def _flatten_stats_block(stats, prefix="", *, statuses=None):
    statuses = {} if statuses is None else statuses
    flattened = {}
    for metric, fields in stats.items():
        reject_retired_metric(metric, path="dashboard statistic")
        for field in STAT_SUFFIXES:
            if field in fields:
                column = prefix + displayed_stat_key(metric, field)
                flattened[column] = _project_value(fields, field, column, statuses)
    return flattened


def _extract_single_metrics(entry, statuses):
    block = entry.get("metrics", {})
    if block.get("fitness_status") == "invalid":
        return {}
    stats = block.get("stats", {})
    if not stats:
        return {}
    require_metric_definition(block)
    values = _flatten_stats_block(stats, statuses=statuses)
    for metric, fields in stats.items():
        if "mean" in fields:
            values[metric] = _project_value(fields, "mean", metric, statuses)
    return values


def _ensure_float(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if np.isfinite(numeric):
        return numeric
    return None


def _extract_suite_metrics(entry, *, statuses=None):
    statuses = {} if statuses is None else statuses
    suite = entry.get("suite_metrics")
    metrics, scenarios, labels = {}, {}, []
    if entry.get("metrics", {}).get("fitness_status") == "invalid":
        return metrics, scenarios, labels
    if not isinstance(suite, dict):
        return metrics, scenarios, labels
    require_metric_definition(suite)
    if not isinstance(suite.get("metrics"), dict):
        raise ValueError("current dashboard suite requires named metric rows")
    for metric, payload in suite["metrics"].items():
        reject_retired_metric(metric, path="dashboard suite metric")
        if "aggregated" in payload:
            metrics[metric] = _project_value(payload, "aggregated", metric, statuses)
        metrics.update(
            _flatten_stats_block({metric: payload.get("stats", {})}, statuses=statuses)
        )
        source = payload.get("scenarios", {})
        for scenario in source:
            if scenario == "metric_status":
                continue
            column = f"{scenario}__{metric}"
            scenarios.setdefault(scenario, {})[metric] = _project_value(
                source, scenario, column, statuses
            )
    labels = suite.get("scenario_labels", list(scenarios))
    return metrics, scenarios, labels


OBJECTIVE_PREFIX = "objective."


def _extract_objectives(entry, *, statuses=None, specs=None):
    statuses = {} if statuses is None else statuses
    block = entry.get("metrics", {})
    invalid = block.get("fitness_status") == "invalid"
    objectives = block.get("objectives", {} if invalid else None)
    if objectives is None:
        return {}, {}, []
    require_metric_definition(block)
    if not isinstance(objectives, dict):
        raise ValueError("current dashboard requires named raw objectives")
    names = [name for name in objectives if name != "metric_status"]
    for name in names:
        reject_retired_metric(parse_objective_key(name)[0], path="dashboard objective")
    if specs is None:
        specs = extract_objective_specs(result_config_view(entry))
    ordered = objective_keys(specs) if specs else sorted(names)
    values, labels = {}, {}
    for name in ordered:
        column = f"{OBJECTIVE_PREFIX}{name}"
        if invalid:
            values[column] = np.nan
            statuses[column] = {
                "status": "invalid",
                "reason": (
                    "no measured objective (config_prefilter)"
                    if block.get("evaluation_origin") == "config_prefilter"
                    else block.get("error")
                    or "no measured objective (invalid evaluation)"
                ),
            }
        else:
            values[column] = _project_value(objectives, name, column, statuses)
        labels[column] = name
    return values, labels, list(values)


@dataclass
class RunData:
    dataframe: pd.DataFrame
    scenario_metrics: Dict[str, List[str]]
    scoring_metrics: List[str]
    default_limits: List[str]
    aggregated_metrics: List[str]
    param_metrics: List[str]
    raw_configs: Dict[str, dict]  # _id -> authored JSON config
    display_labels: Dict[str, str]


def _metric_label(run_data: RunData, metric: Optional[str]) -> Optional[str]:
    if metric is None:
        return None
    return run_data.display_labels.get(metric, metric)


def _metric_options(run_data: RunData, metrics: Iterable[str]) -> List[Dict[str, str]]:
    return [
        {"label": _metric_label(run_data, metric), "value": metric}
        for metric in metrics
    ]


def _plot_metric_labels(run_data: RunData, metrics: Iterable[Optional[str]]) -> Dict[str, str]:
    return {
        metric: _metric_label(run_data, metric)
        for metric in metrics
        if metric is not None and _metric_label(run_data, metric) is not None
    }


def load_pareto_dataframe(run_dir: str) -> RunData:
    pareto_dir = os.path.join(run_dir, "pareto")
    rows: List[Dict[str, float]] = []
    scenario_metric_map: Dict[str, set] = defaultdict(set)
    scoring_metrics: List[str] = []
    default_limits: List[str] = []
    aggregated_cols: set[str] = set()
    param_cols: set[str] = set()
    raw_configs: Dict[str, dict] = {}
    display_labels: Dict[str, str] = {}
    source_statuses = {}
    objective_goals = {}

    for path in sorted(glob(os.path.join(pareto_dir, "*.json"))):
        with open(path) as f:
            entry = json.load(f)
        config_id = os.path.basename(path)
        config = extract_result_config(entry)
        raw_configs[config_id] = config
        base = {"_id": config_id}
        statuses = {}
        suite_values, scenario_values, scenario_labels = _extract_suite_metrics(
            entry, statuses=statuses
        )
        if not suite_values:
            suite_values = _extract_single_metrics(entry, statuses)
        suite_aggregated_metric_names = _suite_aggregated_metric_names(entry)
        specs = extract_objective_specs(result_config_view(entry))
        objective_values, objective_labels, objective_cols = _extract_objectives(
            entry, statuses=statuses, specs=specs
        )
        for spec, key in zip(specs, objective_keys(specs)):
            column = f"{OBJECTIVE_PREFIX}{key}"
            if column in objective_values and objective_goals.setdefault(column, spec.goal) != spec.goal:
                raise ValueError(f"Inconsistent scoring goal for {key!r} in {path}")
        if statuses:
            source_statuses[config_id] = statuses
        params = _flatten_numeric(config.get("bot", {}), prefix="bot")
        row = {**base, **suite_values, **params}
        row.update(objective_values)
        for key in row:
            if key.startswith("bot."):
                param_cols.add(key)
            elif key != "_id" and not _looks_like_stat_column(
                key, suite_aggregated_metric_names
            ):
                aggregated_cols.add(key)
        for scenario, metric_values in scenario_values.items():
            for metric, value in metric_values.items():
                row[f"{scenario}__{metric}"] = value
                scenario_metric_map[scenario].add(metric)
        for label in scenario_labels:
            scenario_metric_map.setdefault(label, set())
        rows.append(row)
        display_labels.update(objective_labels)
        if not scoring_metrics:
            scoring_metrics = objective_cols.copy()
            limits_cfg = config.get("optimize", {}).get("limits", {})
            default_limits = _limits_to_exprs(limits_cfg)
    if not rows:
        return RunData(
            pd.DataFrame(),
            {},
            scoring_metrics,
            default_limits,
            [],
            [],
            {},
            display_labels,
        )
    df = pd.DataFrame(rows)
    df.attrs["metric_status"] = source_statuses
    df.attrs["objective_goals"] = objective_goals
    scenario_metrics = {
        name: sorted(metrics) for name, metrics in scenario_metric_map.items()
    }
    return RunData(
        df,
        scenario_metrics,
        scoring_metrics,
        default_limits,
        sorted(aggregated_cols),
        sorted(param_cols),
        raw_configs,
        display_labels,
    )


def _export_bot_config(config: dict) -> str:
    """Keep the bot-only export loadable as a versioned optimizer seed."""
    output = {"bot": config.get("bot", {})}
    if "config_version" in config:
        output["config_version"] = config["config_version"]
    return json_dumps_streamlined(output, indent=2)


def load_history_dataframe(run_dir: str, max_points: int = 400) -> pd.DataFrame:
    history_path = os.path.join(run_dir, "all_results.bin")
    if not os.path.exists(history_path):
        return pd.DataFrame()
    rows: List[Dict[str, float]] = []
    source_statuses = {}
    for idx, record in enumerate(load_results(history_path)):
        statuses = {}
        suite_metrics, scenario_values, _ = _extract_suite_metrics(
            record, statuses=statuses
        )
        row = {"iteration": idx}
        row.update(suite_metrics)
        if not suite_metrics:
            row.update(_extract_single_metrics(record, statuses))
        objective_values, _, _ = _extract_objectives(record, statuses=statuses)
        if statuses:
            source_statuses[idx] = statuses
        row.update(objective_values)
        for scenario, metric_values in scenario_values.items():
            for metric, value in metric_values.items():
                row[f"{scenario}__{metric}"] = value
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df.attrs["metric_status"] = source_statuses
    if len(df) > max_points:
        step = max(len(df) // max_points, 1)
        df = df.iloc[::step]
    return df


LIMIT_PATTERNS = [
    (re.compile(r"^\s*(?P<key>.+?)\s*<=\s*(?P<val>[-+eE0-9.]+)\s*$"), np.less_equal),
    (re.compile(r"^\s*(?P<key>.+?)\s*>=\s*(?P<val>[-+eE0-9.]+)\s*$"), np.greater_equal),
    (re.compile(r"^\s*(?P<key>.+?)\s*<\s*(?P<val>[-+eE0-9.]+)\s*$"), np.less),
    (re.compile(r"^\s*(?P<key>.+?)\s*>\s*(?P<val>[-+eE0-9.]+)\s*$"), np.greater),
    (re.compile(r"^\s*(?P<key>.+?)\s*!=\s*(?P<val>[-+eE0-9.]+)\s*$"), np.not_equal),
    (re.compile(r"^\s*(?P<key>.+?)\s*==?\s*(?P<val>[-+eE0-9.]+)\s*$"), np.equal),
]


def _parse_limit_term(term: str):
    for pattern, op in LIMIT_PATTERNS:
        match = pattern.match(term)
        if not match:
            continue
        try:
            value = float(match.group("val"))
        except ValueError:
            return None
        key = match.group("key").strip()
        if key.startswith('"') and key.endswith('"'):
            try:
                decoded = json.loads(key)
            except (TypeError, ValueError):
                return None
            if not isinstance(decoded, str):
                return None
            key = decoded
        return key, op, value
    return None


def _split_limit_terms(line: str) -> List[str]:
    terms: List[str] = []
    start = 0
    in_quotes = False
    escaped = False
    index = 0
    while index < len(line):
        char = line[index]
        if in_quotes and escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif not in_quotes and line.startswith("||", index):
            terms.append(line[start:index])
            index += 2
            start = index
            continue
        index += 1
    terms.append(line[start:])
    return terms


def _encode_limit_key(key: str) -> str:
    return json.dumps(key) if "||" in key or "\n" in key or "\r" in key else key


def _extract_limit_metrics(exprs: Iterable[str]) -> List[str]:
    metrics: List[str] = []
    if not exprs:
        return metrics
    for line in exprs:
        if not line:
            continue
        for term in _split_limit_terms(str(line)):
            parsed = _parse_limit_term(term.strip())
            if parsed is None:
                continue
            key, _op, _value = parsed
            if key not in metrics:
                metrics.append(key)
    return metrics


def _raw_column(df, key):
    """Restore extended-real endpoints for filters, retaining NaN for unavailable facts."""
    values = df[key].copy()
    identity = (
        df["_id"]
        if "_id" in df
        else df.get("iteration", pd.Series(df.index, index=df.index))
    )
    all_statuses = df.attrs.get("metric_status", {})
    for index, source_id in identity.items():
        tag = all_statuses.get(source_id, {}).get(key, {}).get("status")
        if tag == "positive_infinity":
            values.loc[index] = np.inf
        elif tag == "negative_infinity":
            values.loc[index] = -np.inf
    return values


def _apply_limits(df: pd.DataFrame, exprs: Optional[str]) -> pd.Series:
    if not exprs:
        return pd.Series(True, index=df.index)
    mask = pd.Series(True, index=df.index)
    for line in str(exprs).splitlines():
        if not line.strip():
            continue
        terms = [_parse_limit_term(term.strip()) for term in _split_limit_terms(line)]
        if not terms or any(term is None for term in terms):
            raise ValueError(f"invalid dashboard filter: {line!r}")
        line_mask = pd.Series(False, index=df.index)
        for key, op, val in terms:
            if key not in df:
                raise ValueError(f"dashboard filter metric {key!r} was not stored")
            raw = _raw_column(df, key)
            line_mask |= raw.notna() & op(raw, val)
        mask &= line_mask
    return mask


def _suite_aggregated_metric_names(entry: dict) -> set[str]:
    suite = entry.get("suite_metrics")
    if not isinstance(suite, dict):
        return set()
    require_metric_definition(suite)
    return {
        name
        for name, fields in suite.get("metrics", {}).items()
        if "aggregated" in fields
    }


def _projection_notice(df):
    count = sum(len(fields) for fields in df.attrs.get("metric_status", {}).values())
    return (
        (
            f"{count} metric values carry explicit statuses. Unavailable and infinite values "
            "have no chart coordinates or finite dashboard ranking; limit filters retain "
            "genuine infinities and reject unavailable values."
        )
        if count
        else ""
    )


def _looks_like_stat_column(
    name: str, aggregated_metric_names: Iterable[str] = ()
) -> bool:
    # A raw metric can itself end in a reducer suffix, even under a scenario prefix.
    metric = name.rsplit("__", 1)[-1]
    if metric in KNOWN_METRICS or name in aggregated_metric_names or name.startswith(OBJECTIVE_PREFIX):
        # Objective keys such as ``metric@bull_max`` may end in a reducer-like suffix.
        return False
    lowered = name.lower()
    return lowered.endswith(("_mean", "_min", "_max", "_std", "_median", ".median"))


def _limits_to_exprs(limits_cfg: Any) -> List[str]:
    exprs: List[str] = []
    if isinstance(limits_cfg, str):
        exprs.append(limits_cfg)
        return exprs
    normalized = resolve_auto_limit_entries(
        normalize_limit_entries(limits_cfg),
        default_scoring_weights(),
    )
    for entry in normalized:
        if not bool(entry.get("enabled", True)):
            continue
        metric = entry.get("metric")
        mode = entry.get("penalize_if")
        if not metric or not mode:
            continue
        scenario = entry.get("scenario")
        if scenario is not None:
            metric = f"{scenario}__{metric}"
        elif entry.get("reducer") is not None:
            metric = displayed_stat_key(metric, entry["reducer"])
        metric = _encode_limit_key(str(metric))
        if mode == "greater_than":
            num = _ensure_float(entry.get("value"))
            if num is not None:
                exprs.append(f"{metric}<={num}")
        elif mode == "greater_than_or_equal":
            num = _ensure_float(entry.get("value"))
            if num is not None:
                exprs.append(f"{metric}<{num}")
        elif mode == "less_than":
            num = _ensure_float(entry.get("value"))
            if num is not None:
                exprs.append(f"{metric}>={num}")
        elif mode == "less_than_or_equal":
            num = _ensure_float(entry.get("value"))
            if num is not None:
                exprs.append(f"{metric}>{num}")
        elif mode == "equal_to":
            num = _ensure_float(entry.get("value"))
            if num is not None:
                exprs.append(f"{metric}!={num}")
        elif mode == "not_equal":
            num = _ensure_float(entry.get("value"))
            if num is not None:
                exprs.append(f"{metric}=={num}")
        elif mode == "outside_range":
            rng = entry.get("range")
            if isinstance(rng, (list, tuple)) and len(rng) == 2:
                low = _ensure_float(rng[0])
                high = _ensure_float(rng[1])
                if low is not None and high is not None:
                    exprs.append(f"{metric}>={low}")
                    exprs.append(f"{metric}<={high}")
        elif mode == "inside_range":
            rng = entry.get("range")
            if isinstance(rng, (list, tuple)) and len(rng) == 2:
                low = _ensure_float(rng[0])
                high = _ensure_float(rng[1])
                if low is not None and high is not None:
                    exprs.append(f"{metric}<={low} || {metric}>={high}")
    return exprs


RUN_CACHE: dict[str, tuple[tuple, RunData]] = {}
HISTORY_CACHE: dict[str, tuple[tuple, pd.DataFrame]] = {}


def _metric_goal(df: pd.DataFrame, metric: str) -> str | None:
    goals = df.attrs.get("objective_goals", {})
    if metric in goals:
        return goals[metric]
    if metric.startswith(OBJECTIVE_PREFIX):
        base, reducer, _scenario = parse_objective_key(metric.removeprefix(OBJECTIVE_PREFIX))
        # A cross-scenario spread has no default direction.
        return None if reducer == "std" else default_pareto_goal(base)
    elif "__" in metric:
        metric = metric.rsplit("__", 1)[-1]
    return default_pareto_goal(metric)


def _ranking_spec(df: pd.DataFrame, metric: str) -> ObjectiveSpec:
    goal = _metric_goal(df, metric)
    if goal is None:
        raise ValueError(f"No ranking direction for dashboard metric {metric!r}")
    return ObjectiveSpec(metric, goal)


def compute_weighted_score(df: pd.DataFrame, weights: Dict[str, float]) -> pd.Series:
    """Compute a weighted score for each row based on normalized metrics.

    Higher weights = more important. Metrics are normalized 0-1 and summed.
    """
    if df.empty or not weights:
        return pd.Series(0.0, index=df.index)

    active = [name for name, weight in weights.items() if weight != 0]
    missing = set(active) - set(df.columns)
    if missing:
        raise ValueError(
            f"dashboard scoring metrics were not stored: {sorted(missing)}"
        )
    finite = np.isfinite(df[active]).all(axis=1)
    score = pd.Series(0.0, index=df.index)
    total_weight = 0.0

    for metric, weight in weights.items():
        if metric not in df.columns or weight == 0:
            continue
        goal = _ranking_spec(df, metric).goal
        col = df[metric]
        col_min = col.min()
        col_max = col.max()
        if pd.isna(col_min) or pd.isna(col_max) or col_max <= col_min:
            continue
        # Normalize to 0-1
        normalized = (col - col_min) / (col_max - col_min)
        if goal == "min":
            normalized = 1.0 - normalized
        score += normalized * weight
        total_weight += weight

    if total_weight > 0:
        score = score / total_weight  # Normalize by total weight
    return score.where(finite)


def compute_pareto_frontier(df: pd.DataFrame, metrics: List[str]) -> pd.Series:
    """Return frontier membership using each metric's scoring or catalog goal."""
    is_frontier = pd.Series(False, index=df.index)
    if df.empty or not metrics:
        return is_frontier

    missing = set(metrics) - set(df.columns)
    if missing:
        raise ValueError(f"dashboard frontier metrics were not stored: {sorted(missing)}")

    specs = [_ranking_spec(df, metric) for metric in metrics]
    values = df[metrics].to_numpy()
    valid = np.flatnonzero(np.isfinite(values).all(axis=1))
    for i in valid:
        is_frontier.iloc[i] = not any(
            dominates_objectives(values[j], values[i], specs) for j in valid if j != i
        )
    return is_frontier


def _file_signature(path: Path) -> tuple:
    try:
        info = path.stat()
    except FileNotFoundError:
        return ()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def get_run_data(run_dir: str) -> RunData:
    front = Path(run_dir) / "pareto"
    signature = (
        _file_signature(front),
        tuple((path.name, _file_signature(path)) for path in sorted(front.glob("*.json"))),
    )
    cached = RUN_CACHE.get(run_dir)
    if cached is None or cached[0] != signature:
        cached = (signature, load_pareto_dataframe(run_dir))
        RUN_CACHE[run_dir] = cached
    return cached[1]


def get_history_dataframe(run_dir: str) -> pd.DataFrame:
    signature = _file_signature(Path(run_dir) / "all_results.bin")
    cached = HISTORY_CACHE.get(run_dir)
    if cached is None or cached[0] != signature:
        cached = (signature, load_history_dataframe(run_dir))
        HISTORY_CACHE[run_dir] = cached
    return cached[1]


def serve_dash(data_root: str, host: str = "127.0.0.1", port: int = 8050):
    try:
        from dash import (
            Dash,
            Input,
            Output,
            State,
            dcc,
            html,
            dash_table,
            callback_context,
            no_update,
            ALL,
        )
        import dash_bootstrap_components as dbc
        import plotly.express as px
        import plotly.graph_objects as go
    except ImportError as exc:
        raise SystemExit(
            "Required packages missing. Install with:\n"
            "  pip install dash plotly dash-bootstrap-components"
        ) from exc

    run_dirs = discover_runs(data_root)
    if not run_dirs:
        raise SystemExit(f"No runs found under {data_root}")

    app = Dash(
        __name__,
        external_stylesheets=[dbc.themes.BOOTSTRAP],
        suppress_callback_exceptions=True,
    )

    # =========================================================================
    # LAYOUT
    # =========================================================================

    def make_control_card(title: str, children: list, id_prefix: str = "") -> dbc.Card:
        """Create a collapsible control card."""
        collapse_id = (
            f"{id_prefix}-collapse" if id_prefix else f"{title.lower().replace(' ', '-')}-collapse"
        )
        button_id = (
            f"{id_prefix}-toggle" if id_prefix else f"{title.lower().replace(' ', '-')}-toggle"
        )
        return dbc.Card(
            [
                dbc.CardHeader(
                    dbc.Button(
                        title,
                        id=button_id,
                        color="link",
                        className="text-start w-100",
                    ),
                ),
                dbc.Collapse(
                    dbc.CardBody(children),
                    id=collapse_id,
                    is_open=True,
                ),
            ],
            className="mb-2",
        )

    # Sidebar controls
    sidebar = html.Div(
        [
            html.H4("Pareto Explorer", className="mb-3"),
            # Run selection (always visible)
            dbc.Card(
                [
                    dbc.CardBody(
                        [
                            dbc.Label("Optimization Run"),
                            dcc.Dropdown(
                                id="run-selection",
                                options=[
                                    {"label": os.path.basename(r), "value": r}
                                    for r in run_dirs
                                ],
                                value=run_dirs[-1],
                                clearable=False,
                            ),
                        ]
                    )
                ],
                className="mb-2",
            ),
            # Filter status
            dbc.Alert(
                id="filter-status",
                color="info",
                className="mb-2 py-2",
            ),
            # Metrics section
            make_control_card(
                "Scoring Metrics",
                [
                    dbc.Label("X Axis"),
                    dcc.Dropdown(id="x-metric", placeholder="Select X metric"),
                    dbc.Label("Y Axis", className="mt-2"),
                    dcc.Dropdown(id="y-metric", placeholder="Select Y metric"),
                    dbc.Label("Color By", className="mt-2"),
                    dcc.Dropdown(id="color-metric", placeholder="Color by metric"),
                ],
                "metrics",
            ),
            # Filters section
            make_control_card(
                "Filters",
                [
                    dbc.Label("Quick Filters"),
                    html.Div(id="range-sliders-container"),
                    html.Hr(),
                    dbc.Label("Filter Presets"),
                    dbc.ButtonGroup(
                        [
                            dbc.Button(
                                "Conservative",
                                id="preset-conservative",
                                color="success",
                                size="sm",
                                outline=True,
                            ),
                            dbc.Button(
                                "Balanced",
                                id="preset-balanced",
                                color="primary",
                                size="sm",
                                outline=True,
                            ),
                            dbc.Button(
                                "Aggressive",
                                id="preset-aggressive",
                                color="danger",
                                size="sm",
                                outline=True,
                            ),
                        ],
                        className="mb-2 w-100",
                    ),
                    html.Hr(),
                    dbc.Label("Custom Expressions"),
                    dbc.Textarea(
                        id="limit-expressions",
                        placeholder="One per line, e.g.:\ncagr_fraction_strategy_equity >= 0\ndrawdown_max_fraction_strategy_equity <= 0.5",
                        style={
                            "height": "80px",
                            "fontFamily": "monospace",
                            "fontSize": "11px",
                        },
                    ),
                    dbc.Button(
                        "Clear Filters",
                        id="clear-filters",
                        color="secondary",
                        size="sm",
                        className="mt-2",
                    ),
                ],
                "filters",
            ),
            # Pareto Frontier section
            make_control_card(
                "Pareto Frontier",
                [
                    dbc.Checklist(
                        id="show-frontier-only",
                        options=[{"label": "Show frontier only", "value": "frontier"}],
                        value=[],
                        switch=True,
                    ),
                    dbc.Checklist(
                        id="highlight-frontier",
                        options=[
                            {"label": "Highlight frontier points", "value": "highlight"}
                        ],
                        value=["highlight"],
                        switch=True,
                    ),
                    dbc.Label("Frontier Metrics", className="mt-2"),
                    dcc.Dropdown(
                        id="frontier-metrics",
                        placeholder="Select metrics for frontier",
                        multi=True,
                    ),
                ],
                "frontier",
            ),
            # Scoring section
            make_control_card(
                "Weighted Scoring",
                [
                    html.Div(id="scoring-weights-container"),
                    dbc.Button(
                        "Apply Weights",
                        id="apply-weights",
                        color="primary",
                        size="sm",
                        className="mt-2",
                    ),
                ],
                "scoring",
            ),
            # Scenarios section
            make_control_card(
                "Scenarios",
                [
                    dbc.Label("Scenarios"),
                    dcc.Dropdown(
                        id="scenario-selection",
                        placeholder="Select scenarios",
                        multi=True,
                    ),
                    dbc.Label("Scenario Metric", className="mt-2"),
                    dcc.Dropdown(id="scenario-metric", placeholder="Metric to compare"),
                ],
                "scenarios",
            ),
            # Parameters section
            make_control_card(
                "Parameters",
                [
                    dbc.Label("Parameter (X)"),
                    dcc.Dropdown(id="param-x", placeholder="Parameter"),
                    dbc.Label("Metric (Y)", className="mt-2"),
                    dcc.Dropdown(id="metric-y", placeholder="Metric"),
                ],
                "parameters",
            ),
        ],
        style={"padding": "15px", "height": "100vh", "overflowY": "auto"},
    )

    # Main content with tabs
    main_content = html.Div(
        [
            dcc.Tabs(
                id="main-tabs",
                value="overview",
                children=[
                    dcc.Tab(label="Overview", value="overview"),
                    dcc.Tab(label="Explorer", value="explorer"),
                    dcc.Tab(label="Compare", value="compare"),
                    dcc.Tab(label="Export", value="export"),
                ],
            ),
            html.Div(id="tab-content", style={"padding": "15px"}),
            # Store for selected config
            dcc.Store(id="selected-config-id", data=None),
            dcc.Store(id="selected-configs-list", data=[]),
            dcc.Store(id="range-slider-values", data={}),
            dcc.Store(id="scoring-weights", data={}),
        ]
    )

    app.layout = dbc.Container(
        [
            dbc.Row(
                [
                    dbc.Col(sidebar, width=3, style={"backgroundColor": "#f8f9fa", "padding": 0}),
                    dbc.Col(main_content, width=9),
                ],
                className="g-0",
            ),
        ],
        fluid=True,
        style={"height": "100vh"},
    )

    # =========================================================================
    # TAB CONTENT RENDERING
    # =========================================================================

    @app.callback(
        Output("tab-content", "children"),
        Input("main-tabs", "value"),
        Input("run-selection", "value"),
        Input("selected-config-id", "data"),
    )
    def render_tab_content(tab, run_dir, selected_id):
        run_data = get_run_data(run_dir)
        df = run_data.dataframe

        if tab == "overview":
            return render_overview_tab(run_data, df, selected_id)
        elif tab == "explorer":
            return render_explorer_tab(run_data, df, selected_id)
        elif tab == "compare":
            return render_compare_tab(run_data, df)
        elif tab == "export":
            return render_export_tab(run_data, df, selected_id)
        return html.Div("Select a tab")

    def render_overview_tab(run_data: RunData, df: pd.DataFrame, selected_id: str):
        """Overview tab with main scatter plot and summary stats."""
        n_configs = len(df)
        n_params = len(run_data.param_metrics)
        n_metrics = len(run_data.aggregated_metrics)
        n_scenarios = len(run_data.scenario_metrics)

        summary_cards = dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        [
                            dbc.CardBody(
                                [
                                    html.H3(str(n_configs), className="text-primary"),
                                    html.P("Configs", className="mb-0"),
                                ]
                            )
                        ]
                    ),
                    width=3,
                ),
                dbc.Col(
                    dbc.Card(
                        [
                            dbc.CardBody(
                                [
                                    html.H3(str(n_params), className="text-success"),
                                    html.P("Parameters", className="mb-0"),
                                ]
                            )
                        ]
                    ),
                    width=3,
                ),
                dbc.Col(
                    dbc.Card(
                        [
                            dbc.CardBody(
                                [
                                    html.H3(str(n_metrics), className="text-info"),
                                    html.P("Metrics", className="mb-0"),
                                ]
                            )
                        ]
                    ),
                    width=3,
                ),
                dbc.Col(
                    dbc.Card(
                        [
                            dbc.CardBody(
                                [
                                    html.H3(str(n_scenarios), className="text-warning"),
                                    html.P("Scenarios", className="mb-0"),
                                ]
                            )
                        ]
                    ),
                    width=3,
                ),
            ],
            className="mb-3",
        )

        return html.Div(
            [
                summary_cards,
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dcc.Graph(id="main-scatter", style={"height": "500px"}),
                            ],
                            width=8,
                        ),
                        dbc.Col(
                            [
                                html.H5("Selected Config"),
                                html.Div(id="selected-config-summary"),
                            ],
                            width=4,
                        ),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dcc.Graph(id="histogram-plot", style={"height": "300px"}),
                            ],
                            width=6,
                        ),
                        dbc.Col(
                            [
                                dcc.Graph(id="scenario-box", style={"height": "300px"}),
                            ],
                            width=6,
                        ),
                    ]
                ),
            ]
        )

    def render_explorer_tab(run_data: RunData, df: pd.DataFrame, selected_id: str):
        """Explorer tab with detailed plots and config details."""
        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dcc.Graph(id="explorer-scatter", style={"height": "450px"}),
                            ],
                            width=6,
                        ),
                        dbc.Col(
                            [
                                dcc.Graph(id="param-scatter-plot", style={"height": "450px"}),
                            ],
                            width=6,
                        ),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dcc.Graph(id="correlation-heatmap", style={"height": "400px"}),
                            ],
                            width=6,
                        ),
                        dbc.Col(
                            [
                                html.H5("Config Details", className="mt-2"),
                                html.Div(
                                    id="config-details-panel",
                                    style={
                                        "maxHeight": "380px",
                                        "overflowY": "auto",
                                        "backgroundColor": "#f8f9fa",
                                        "padding": "10px",
                                        "borderRadius": "5px",
                                    },
                                ),
                            ],
                            width=6,
                        ),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.H5("All Configs (filtered)", className="mt-3"),
                                dash_table.DataTable(
                                    id="pareto-table",
                                    page_size=10,
                                    sort_action="native",
                                    filter_action="native",
                                    row_selectable="single",
                                    style_table={"overflowX": "auto"},
                                    style_cell={
                                        "textAlign": "left",
                                        "padding": "5px",
                                        "fontSize": "12px",
                                    },
                                    style_header={"fontWeight": "bold"},
                                ),
                            ],
                            width=12,
                        ),
                    ]
                ),
            ]
        )

    def render_compare_tab(run_data: RunData, df: pd.DataFrame):
        """Compare tab for side-by-side config comparison."""
        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dbc.Alert(
                                    "Click points in scatter plots to add configs to comparison (up to 5). "
                                    "Use Shift+Click to add multiple configs.",
                                    color="info",
                                ),
                                dbc.Label("Configs to Compare"),
                                dcc.Dropdown(
                                    id="compare-configs-dropdown",
                                    placeholder="Select configs to compare",
                                    multi=True,
                                    options=(
                                        [
                                            {"label": row["_id"][:20] + "...", "value": row["_id"]}
                                            for _, row in df.head(100).iterrows()
                                        ]
                                        if not df.empty
                                        else []
                                    ),
                                ),
                                dbc.Button(
                                    "Clear Selection",
                                    id="clear-comparison",
                                    color="secondary",
                                    size="sm",
                                    className="mt-2",
                                ),
                            ],
                            width=12,
                        ),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.H5("Radar Comparison", className="mt-3"),
                                dcc.Graph(id="radar-comparison", style={"height": "450px"}),
                            ],
                            width=6,
                        ),
                        dbc.Col(
                            [
                                html.H5("Metrics Comparison", className="mt-3"),
                                html.Div(
                                    id="comparison-table",
                                    style={"maxHeight": "450px", "overflowY": "auto"},
                                ),
                            ],
                            width=6,
                        ),
                    ]
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.H5("Parameter Differences", className="mt-3"),
                                html.Div(
                                    id="param-diff-table",
                                    style={"maxHeight": "300px", "overflowY": "auto"},
                                ),
                            ],
                            width=12,
                        ),
                    ]
                ),
            ]
        )

    def render_export_tab(run_data: RunData, df: pd.DataFrame, selected_id: str):
        """Export tab for saving configs."""
        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.H5("Export Selected Config"),
                                html.P("Click on a config in the scatter plot, then export it here."),
                                html.Div(id="export-config-id", className="mb-2"),
                                dbc.ButtonGroup(
                                    [
                                        dbc.Button("Copy JSON", id="copy-json-btn", color="primary"),
                                        dbc.Button(
                                            "Download JSON", id="download-json-btn", color="secondary"
                                        ),
                                    ]
                                ),
                                dcc.Download(id="download-config"),
                                html.Pre(
                                    id="export-json-preview",
                                    style={
                                        "backgroundColor": "#f8f9fa",
                                        "padding": "10px",
                                        "borderRadius": "5px",
                                        "maxHeight": "500px",
                                        "overflowY": "auto",
                                        "fontSize": "11px",
                                        "marginTop": "15px",
                                    },
                                ),
                            ],
                            width=12,
                        ),
                    ]
                ),
            ]
        )

    # =========================================================================
    # CALLBACKS - Metric dropdowns
    # =========================================================================

    @app.callback(
        Output("x-metric", "options"),
        Output("y-metric", "options"),
        Output("color-metric", "options"),
        Output("x-metric", "value"),
        Output("y-metric", "value"),
        Output("color-metric", "value"),
        Input("run-selection", "value"),
        Input("scoring-weights", "data"),
    )
    def update_metric_choices(run_dir, scoring_weights):
        run_data = get_run_data(run_dir)
        df = run_data.dataframe
        numeric_cols = [
            c
            for c in df.columns
            if c != "_id"
            and pd.api.types.is_numeric_dtype(df[c])
            and not _looks_like_stat_column(c)
            and not c.startswith("bot.")
        ]
        options = _metric_options(run_data, numeric_cols)
        # Add weighted score option if weights have been set
        color_options = options.copy()
        if scoring_weights:
            color_options.insert(0, {"label": "Weighted Score", "value": "_weighted_score"})
        preferred = [col for col in run_data.scoring_metrics if col in numeric_cols]
        default_x = preferred[0] if preferred else (numeric_cols[0] if numeric_cols else None)
        default_y = (
            preferred[1]
            if len(preferred) > 1
            else (numeric_cols[1] if len(numeric_cols) > 1 else default_x)
        )
        default_color = preferred[2] if len(preferred) > 2 else None
        return options, options, color_options, default_x, default_y, default_color

    @app.callback(
        Output("scenario-selection", "options"),
        Output("scenario-selection", "value"),
        Output("scenario-metric", "options"),
        Output("scenario-metric", "value"),
        Output("param-x", "options"),
        Output("param-x", "value"),
        Output("metric-y", "options"),
        Output("metric-y", "value"),
        Output("limit-expressions", "value"),
        Output("frontier-metrics", "options"),
        Output("frontier-metrics", "value"),
        Output("range-sliders-container", "children"),
        Output("scoring-weights-container", "children"),
        Input("run-selection", "value"),
    )
    def update_secondary_controls(run_dir):
        run_data = get_run_data(run_dir)
        df = run_data.dataframe

        # Scenarios
        scenario_options = [
            {"label": name, "value": name} for name in sorted(run_data.scenario_metrics)
        ]
        scenario_value = [opt["value"] for opt in scenario_options]
        scenario_metrics_set = set()
        for metrics in run_data.scenario_metrics.values():
            scenario_metrics_set.update(metrics)
        scenario_metric_options = _metric_options(run_data, sorted(scenario_metrics_set))
        scoring_metric_names = [
            parse_objective_key(_metric_label(run_data, metric))[0]
            for metric in run_data.scoring_metrics
            if metric is not None
        ]
        scenario_metric_value = next(
            (metric for metric in scoring_metric_names if metric in scenario_metrics_set),
            scenario_metric_options[0]["value"] if scenario_metric_options else None,
        )

        # Parameters
        param_cols = [
            c
            for c in run_data.param_metrics
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
        ]
        param_options = _metric_options(run_data, param_cols)
        param_value = param_cols[0] if param_cols else None

        # Metrics for Y axis
        metric_cols = [
            c
            for c in run_data.aggregated_metrics
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
        ]
        metric_options = _metric_options(run_data, metric_cols)
        metric_value = (
            run_data.scoring_metrics[0]
            if run_data.scoring_metrics and run_data.scoring_metrics[0] in metric_cols
            else (metric_cols[0] if metric_cols else None)
        )

        limits_default = "\n".join(run_data.default_limits)

        # Frontier metrics - default to scoring metrics
        frontier_cols = [
            metric for metric in metric_cols if _metric_goal(df, metric) is not None
        ]
        frontier_options = _metric_options(run_data, frontier_cols)
        frontier_default = [metric for metric in run_data.scoring_metrics if metric in frontier_cols]
        frontier_default = (frontier_default or frontier_cols)[:3]

        # Range sliders for top scoring metrics
        slider_metrics = run_data.scoring_metrics[:3] if run_data.scoring_metrics else metric_cols[:3]
        range_sliders = []
        for metric in slider_metrics:
            if metric in df.columns:
                col_min = float(df[metric].min()) if pd.notna(df[metric].min()) else 0
                col_max = float(df[metric].max()) if pd.notna(df[metric].max()) else 1
                range_sliders.append(
                    html.Div(
                        [
                            dbc.Label(_metric_label(run_data, metric), style={"fontSize": "11px"}),
                            dcc.RangeSlider(
                                id={"type": "range-slider", "metric": metric},
                                min=col_min,
                                max=col_max,
                                value=[col_min, col_max],
                                marks=None,
                                tooltip={"placement": "bottom", "always_visible": False},
                                step=(col_max - col_min) / 100 if col_max > col_min else 0.01,
                            ),
                        ],
                        className="mb-2",
                    )
                )

        # Scoring weights inputs
        weight_inputs = []
        for metric in run_data.scoring_metrics[:5]:
            weight_inputs.append(
                dbc.Row(
                    [
                        dbc.Col(dbc.Label(_metric_label(run_data, metric), style={"fontSize": "10px"}), width=8),
                        dbc.Col(
                            dbc.Input(
                                id={"type": "weight-input", "metric": metric},
                                type="number",
                                value=1.0,
                                min=0,
                                max=10,
                                step=0.1,
                                size="sm",
                                style={"fontSize": "11px"},
                            ),
                            width=4,
                        ),
                    ],
                    className="mb-1",
                )
            )

        return (
            scenario_options,
            scenario_value,
            scenario_metric_options,
            scenario_metric_value,
            param_options,
            param_value,
            metric_options,
            metric_value,
            limits_default,
            frontier_options,
            frontier_default,
            range_sliders,
            weight_inputs,
        )

    # =========================================================================
    # CALLBACKS - Filter status
    # =========================================================================

    @app.callback(
        Output("filter-status", "children"),
        Input("run-selection", "value"),
        Input("limit-expressions", "value"),
    )
    def update_filter_status(run_dir, limit_exprs):
        run_data = get_run_data(run_dir)
        df = run_data.dataframe
        if df.empty:
            return "No configs loaded"
        try:
            mask = _apply_limits(df, limit_exprs)
        except ValueError as error:
            return str(error)
        n_pass = mask.sum()
        n_total = len(df)
        pct = (n_pass / n_total * 100) if n_total > 0 else 0
        return f"{n_pass} / {n_total} configs pass filters ({pct:.1f}%). {_projection_notice(df)}"

    @app.callback(
        Output("limit-expressions", "value", allow_duplicate=True),
        Input("clear-filters", "n_clicks"),
        prevent_initial_call=True,
    )
    def clear_filters(n_clicks):
        return ""

    # =========================================================================
    # CALLBACKS - Main scatter plot with click selection
    # =========================================================================

    def _build_scatter_figure(
        run_dir,
        x_metric,
        y_metric,
        color_metric,
        limit_exprs,
        selected_id,
        show_frontier_only,
        highlight_frontier,
        frontier_metrics,
        scoring_weights,
    ):
        """Build scatter plot figure - shared logic for both tabs."""
        run_data = get_run_data(run_dir)
        df = run_data.dataframe

        if df.empty or not x_metric or not y_metric:
            return px.scatter(title="Select metrics")

        mask = _apply_limits(df, limit_exprs)
        df_filtered = df.loc[mask].copy()

        if df_filtered.empty:
            return px.scatter(title="No configs pass filters")

        # Compute weighted score if weights provided
        if scoring_weights:
            df_filtered["_weighted_score"] = compute_weighted_score(df_filtered, scoring_weights)

        # Compute Pareto frontier
        frontier_cols = [
            metric for metric in (frontier_metrics or [x_metric, y_metric])
            if metric in df_filtered and _metric_goal(df_filtered, metric) is not None
        ]
        is_frontier = compute_pareto_frontier(df_filtered, frontier_cols)
        df_filtered["_is_frontier"] = is_frontier

        # Filter to frontier only if requested
        if show_frontier_only and "frontier" in show_frontier_only:
            df_filtered = df_filtered[df_filtered["_is_frontier"]].copy()
            if df_filtered.empty:
                return px.scatter(title="No configs on frontier")

        # Add selection marker
        df_filtered["_selected"] = df_filtered["_id"] == selected_id

        # Determine color and symbol based on frontier status
        x_label = _metric_label(run_data, x_metric) or x_metric
        y_label = _metric_label(run_data, y_metric) or y_metric
        plot_labels = _plot_metric_labels(run_data, [x_metric, y_metric, color_metric])
        if highlight_frontier and "highlight" in highlight_frontier:
            # Use different colors for frontier vs non-frontier
            df_filtered["_frontier_label"] = df_filtered["_is_frontier"].map(
                {True: "Frontier", False: "Dominated"}
            )
            fig = px.scatter(
                df_filtered,
                x=x_metric,
                y=y_metric,
                color="_frontier_label",
                color_discrete_map={"Frontier": "#2ecc71", "Dominated": "#95a5a6"},
                hover_data=["_id"],
                title=f"{y_label} vs {x_label} ({is_frontier.sum()} on frontier)",
                custom_data=["_id"],
                labels={
                    x_metric: x_label,
                    y_metric: y_label,
                    "_frontier_label": "Pareto Status",
                },
            )
            # Make frontier points larger
            fig.for_each_trace(
                lambda t: (
                    t.update(marker_size=12)
                    if t.name == "Frontier"
                    else t.update(marker_size=6, opacity=0.5)
                )
            )
        else:
            # Standard scatter with optional color metric
            fig = px.scatter(
                df_filtered,
                x=x_metric,
                y=y_metric,
                color=color_metric if color_metric and color_metric in df_filtered.columns else None,
                hover_data=["_id"],
                title=f"{y_label} vs {x_label}",
                custom_data=["_id"],
                labels=plot_labels,
            )

        # Highlight selected point
        if selected_id and selected_id in df_filtered["_id"].values:
            selected_row = df_filtered[df_filtered["_id"] == selected_id].iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[selected_row[x_metric]],
                    y=[selected_row[y_metric]],
                    mode="markers",
                    marker=dict(
                        size=20, color="red", symbol="star", line=dict(width=2, color="black")
                    ),
                    name="Selected",
                    showlegend=True,
                )
            )

        fig.update_layout(clickmode="event+select")
        return fig

    @app.callback(
        Output("main-scatter", "figure"),
        Input("run-selection", "value"),
        Input("x-metric", "value"),
        Input("y-metric", "value"),
        Input("color-metric", "value"),
        Input("limit-expressions", "value"),
        Input("selected-config-id", "data"),
        Input("show-frontier-only", "value"),
        Input("highlight-frontier", "value"),
        Input("frontier-metrics", "value"),
        Input("scoring-weights", "data"),
    )
    def update_main_scatter(
        run_dir,
        x_metric,
        y_metric,
        color_metric,
        limit_exprs,
        selected_id,
        show_frontier_only,
        highlight_frontier,
        frontier_metrics,
        scoring_weights,
    ):
        return _build_scatter_figure(
            run_dir,
            x_metric,
            y_metric,
            color_metric,
            limit_exprs,
            selected_id,
            show_frontier_only,
            highlight_frontier,
            frontier_metrics,
            scoring_weights,
        )

    @app.callback(
        Output("explorer-scatter", "figure"),
        Input("run-selection", "value"),
        Input("x-metric", "value"),
        Input("y-metric", "value"),
        Input("color-metric", "value"),
        Input("limit-expressions", "value"),
        Input("selected-config-id", "data"),
        Input("show-frontier-only", "value"),
        Input("highlight-frontier", "value"),
        Input("frontier-metrics", "value"),
        Input("scoring-weights", "data"),
    )
    def update_explorer_scatter(
        run_dir,
        x_metric,
        y_metric,
        color_metric,
        limit_exprs,
        selected_id,
        show_frontier_only,
        highlight_frontier,
        frontier_metrics,
        scoring_weights,
    ):
        return _build_scatter_figure(
            run_dir,
            x_metric,
            y_metric,
            color_metric,
            limit_exprs,
            selected_id,
            show_frontier_only,
            highlight_frontier,
            frontier_metrics,
            scoring_weights,
        )

    def _extract_config_id_from_click(click_data):
        """Extract config ID from scatter plot click data."""
        if click_data and "points" in click_data and click_data["points"]:
            point = click_data["points"][0]
            if "customdata" in point and point["customdata"]:
                return point["customdata"][0]
        return no_update

    @app.callback(
        Output("selected-config-id", "data"),
        Input("main-scatter", "clickData"),
        prevent_initial_call=True,
    )
    def handle_main_scatter_click(click_data):
        return _extract_config_id_from_click(click_data)

    @app.callback(
        Output("selected-config-id", "data", allow_duplicate=True),
        Input("explorer-scatter", "clickData"),
        prevent_initial_call=True,
    )
    def handle_explorer_scatter_click(click_data):
        return _extract_config_id_from_click(click_data)

    @app.callback(
        Output("selected-config-id", "data", allow_duplicate=True),
        Input("pareto-table", "selected_rows"),
        State("run-selection", "value"),
        State("limit-expressions", "value"),
        prevent_initial_call=True,
    )
    def handle_pareto_table_selection(table_rows, run_dir, limit_exprs):
        if not table_rows:
            return no_update
        run_data = get_run_data(run_dir)
        df = run_data.dataframe
        mask = _apply_limits(df, limit_exprs)
        df_filtered = df.loc[mask]
        if table_rows[0] < len(df_filtered):
            return df_filtered.iloc[table_rows[0]]["_id"]
        return no_update

    # =========================================================================
    # CALLBACKS - Selected config display
    # =========================================================================

    @app.callback(
        Output("selected-config-summary", "children"),
        Input("selected-config-id", "data"),
        Input("run-selection", "value"),
    )
    def update_selected_config_summary(selected_id, run_dir):
        """Update config summary in Overview tab."""
        if not selected_id:
            return html.P("Click on a point to select a config", className="text-muted")

        run_data = get_run_data(run_dir)
        if selected_id not in run_data.raw_configs:
            return html.P("Config not found")

        df = run_data.dataframe
        row = df[df["_id"] == selected_id]

        summary_items = [html.Strong(f"ID: {selected_id[:16]}...")]
        if not row.empty:
            for metric in run_data.scoring_metrics[:5]:
                if metric in row.columns:
                    val = row[metric].values[0]
                    if pd.notna(val):
                        summary_items.append(
                            html.Div(f"{_metric_label(run_data, metric)}: {val:.4f}")
                        )
        return html.Div(summary_items, style={"fontSize": "12px"})

    @app.callback(
        Output("config-details-panel", "children"),
        Input("selected-config-id", "data"),
        Input("run-selection", "value"),
    )
    def update_config_details_panel(selected_id, run_dir):
        """Update config details in Explorer tab."""
        if not selected_id:
            return html.P("Click on a point to select a config", className="text-muted")

        run_data = get_run_data(run_dir)
        if selected_id not in run_data.raw_configs:
            return html.P("Config not found")

        config = run_data.raw_configs[selected_id]
        df = run_data.dataframe
        row = df[df["_id"] == selected_id]

        bot_params = config.get("bot", {})
        details_items = [html.H6("Bot Parameters")]

        def render_params(params, prefix=""):
            items = []
            for key, value in sorted(params.items()):
                full_key = f"{prefix}.{key}" if prefix else key
                if isinstance(value, dict):
                    items.append(
                        html.Div(
                            [
                                html.Strong(f"{key}:"),
                                html.Div(
                                    render_params(value, full_key), style={"marginLeft": "15px"}
                                ),
                            ]
                        )
                    )
                else:
                    items.append(html.Div(f"{key}: {value}", style={"fontSize": "11px"}))
            return items

        for scope in ("portfolio", "global", "long", "short"):
            if scope in bot_params:
                details_items.append(html.H6(scope.capitalize(), className="mt-2 text-primary"))
                details_items.extend(render_params(bot_params[scope]))

        details_items.append(html.H6("Key Metrics", className="mt-3"))
        if not row.empty:
            for metric in run_data.aggregated_metrics[:10]:
                if metric in row.columns:
                    val = row[metric].values[0]
                    if pd.notna(val):
                        details_items.append(
                            html.Div(
                                f"{_metric_label(run_data, metric)}: {val:.4f}",
                                style={"fontSize": "11px"},
                            )
                        )

        return html.Div(details_items)

    # =========================================================================
    # CALLBACKS - Other plots
    # =========================================================================

    @app.callback(
        Output("histogram-plot", "figure"),
        Input("run-selection", "value"),
        Input("x-metric", "value"),
        Input("limit-expressions", "value"),
    )
    def update_histogram(run_dir, metric, limit_exprs):
        run_data = get_run_data(run_dir)
        df = run_data.dataframe
        if df.empty or not metric or metric not in df.columns:
            return px.histogram(title="Select a metric")
        mask = _apply_limits(df, limit_exprs)
        df_filtered = df.loc[mask]
        fig = px.histogram(
            df_filtered,
            x=metric,
            title=f"Distribution of {_metric_label(run_data, metric)}",
            labels={metric: _metric_label(run_data, metric)},
        )
        return fig

    @app.callback(
        Output("scenario-box", "figure"),
        Input("run-selection", "value"),
        Input("scenario-selection", "value"),
        Input("scenario-metric", "value"),
    )
    def update_scenario_box(run_dir, selected_scenarios, metric_name):
        run_data = get_run_data(run_dir)
        df = run_data.dataframe
        if not metric_name or df.empty:
            return px.box(title="Select scenario metric")
        if not selected_scenarios:
            selected_scenarios = list(run_data.scenario_metrics.keys())
        records = []
        for scenario in selected_scenarios:
            column = f"{scenario}__{metric_name}"
            if column not in df:
                continue
            for value in df[column].dropna():
                records.append({"scenario": scenario, "value": value})
        if not records:
            return px.box(title="No scenario data")
        plot_df = pd.DataFrame(records)
        fig = px.box(
            plot_df,
            x="scenario",
            y="value",
            points="all",
            title=f"{_metric_label(run_data, metric_name)} by Scenario",
            labels={"value": _metric_label(run_data, metric_name), "scenario": "Scenario"},
        )
        return fig

    @app.callback(
        Output("param-scatter-plot", "figure"),
        Input("run-selection", "value"),
        Input("param-x", "value"),
        Input("metric-y", "value"),
        Input("limit-expressions", "value"),
        Input("selected-config-id", "data"),
    )
    def update_param_scatter(run_dir, param_col, metric_col, limit_exprs, selected_id):
        run_data = get_run_data(run_dir)
        df = run_data.dataframe
        if (
            not param_col
            or not metric_col
            or param_col not in df.columns
            or metric_col not in df.columns
        ):
            return px.scatter(title="Select parameter and metric")
        mask = _apply_limits(df, limit_exprs)
        df_filtered = df.loc[mask].dropna(subset=[param_col, metric_col])
        if df_filtered.empty:
            return px.scatter(title="No data")
        fig = px.scatter(
            df_filtered,
            x=param_col,
            y=metric_col,
            hover_data=["_id"],
            title=f"{_metric_label(run_data, metric_col)} vs {_metric_label(run_data, param_col)}",
            custom_data=["_id"],
            labels={
                param_col: _metric_label(run_data, param_col),
                metric_col: _metric_label(run_data, metric_col),
            },
        )
        # Highlight selected
        if selected_id and selected_id in df_filtered["_id"].values:
            sel = df_filtered[df_filtered["_id"] == selected_id].iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[sel[param_col]],
                    y=[sel[metric_col]],
                    mode="markers",
                    marker=dict(size=15, color="red", symbol="star"),
                    name="Selected",
                )
            )
        return fig

    @app.callback(
        Output("correlation-heatmap", "figure"),
        Input("run-selection", "value"),
    )
    def update_correlation(run_dir):
        run_data = get_run_data(run_dir)
        df = run_data.dataframe
        # Use scoring metrics + a few aggregated metrics
        metrics = run_data.scoring_metrics[:6]
        if len(metrics) < 2:
            metrics = run_data.aggregated_metrics[:6]
        available = [m for m in metrics if m in df.columns]
        if len(available) < 2:
            return px.imshow([[0]], title="Not enough metrics for correlation")
        corr_df = df[available].dropna()
        if corr_df.empty:
            return px.imshow([[0]], title="No data for correlation")
        matrix = corr_df.corr()
        display_names = [_metric_label(run_data, col) for col in matrix.columns]
        matrix.index = display_names
        matrix.columns = display_names
        fig = px.imshow(
            matrix,
            x=matrix.columns,
            y=matrix.columns,
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1,
            title="Metric Correlations",
        )
        return fig

    # =========================================================================
    # CALLBACKS - Pareto table
    # =========================================================================

    @app.callback(
        Output("pareto-table", "data"),
        Output("pareto-table", "columns"),
        Input("run-selection", "value"),
        Input("limit-expressions", "value"),
    )
    def update_pareto_table(run_dir, limit_exprs):
        run_data = get_run_data(run_dir)
        df = run_data.dataframe
        if df.empty:
            return [], []
        mask = _apply_limits(df, limit_exprs)
        df_filtered = df.loc[mask]

        # Select columns to show
        show_cols = ["_id"] + run_data.scoring_metrics[:5] + run_data.aggregated_metrics[:5]
        show_cols = [c for c in show_cols if c in df_filtered.columns]
        show_cols = list(dict.fromkeys(show_cols))  # Remove duplicates, keep order

        display_df = df_filtered[show_cols].copy()
        display_df["_id"] = display_df["_id"].str[:12] + "..."

        # Format numeric columns
        for col in display_df.columns:
            if col != "_id" and pd.api.types.is_numeric_dtype(display_df[col]):
                display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "")

        columns = [{"name": _metric_label(run_data, col), "id": col} for col in show_cols]
        data = display_df.to_dict("records")
        return data, columns

    # =========================================================================
    # CALLBACKS - Export
    # =========================================================================

    @app.callback(
        Output("export-config-id", "children"),
        Output("export-json-preview", "children"),
        Input("selected-config-id", "data"),
        Input("run-selection", "value"),
    )
    def update_export_preview(selected_id, run_dir):
        if not selected_id:
            return "No config selected", "Select a config by clicking on a point in the scatter plot"

        run_data = get_run_data(run_dir)
        if selected_id not in run_data.raw_configs:
            return "Config not found", ""

        config = run_data.raw_configs[selected_id]
        return f"Selected: {selected_id[:24]}...", _export_bot_config(config)

    @app.callback(
        Output("download-config", "data"),
        Input("download-json-btn", "n_clicks"),
        State("selected-config-id", "data"),
        State("run-selection", "value"),
        prevent_initial_call=True,
    )
    def download_config(n_clicks, selected_id, run_dir):
        if not selected_id:
            return no_update
        run_data = get_run_data(run_dir)
        if selected_id not in run_data.raw_configs:
            return no_update
        config = run_data.raw_configs[selected_id]
        filename = f"config_{selected_id[:16]}.json"
        return dict(content=_export_bot_config(config), filename=filename)

    # =========================================================================
    # CALLBACKS - Filter presets
    # =========================================================================

    @app.callback(
        Output("limit-expressions", "value", allow_duplicate=True),
        Input("preset-conservative", "n_clicks"),
        Input("preset-balanced", "n_clicks"),
        Input("preset-aggressive", "n_clicks"),
        State("run-selection", "value"),
        prevent_initial_call=True,
    )
    def apply_filter_preset(cons_clicks, bal_clicks, agg_clicks, run_dir):
        ctx = callback_context
        if not ctx.triggered:
            return no_update

        trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
        run_data = get_run_data(run_dir)

        # Build preset expressions based on typical metrics
        if trigger_id == "preset-conservative":
            # Low risk: prioritize low drawdown, longer holding allowed
            expressions = []
            if "cagr_fraction_strategy_equity" in run_data.aggregated_metrics:
                expressions.append("cagr_fraction_strategy_equity >= 0")
            if "drawdown_max_fraction_strategy_equity" in run_data.aggregated_metrics:
                expressions.append("drawdown_max_fraction_strategy_equity <= 0.3")
            if "loss_profit_ratio" in run_data.aggregated_metrics:
                expressions.append("loss_profit_ratio <= 0.5")
            return "\n".join(expressions)

        elif trigger_id == "preset-balanced":
            # Balanced: moderate constraints
            expressions = []
            if "cagr_fraction_strategy_equity" in run_data.aggregated_metrics:
                expressions.append("cagr_fraction_strategy_equity >= 0")
            if "drawdown_max_fraction_strategy_equity" in run_data.aggregated_metrics:
                expressions.append("drawdown_max_fraction_strategy_equity <= 0.5")
            return "\n".join(expressions)

        elif trigger_id == "preset-aggressive":
            # Aggressive: prioritize profit, allow higher risk
            expressions = []
            if "cagr_fraction_strategy_equity" in run_data.aggregated_metrics:
                expressions.append("cagr_fraction_strategy_equity >= 0.10")
            return "\n".join(expressions)

        return no_update

    # =========================================================================
    # CALLBACKS - Range sliders
    # =========================================================================

    @app.callback(
        Output("limit-expressions", "value", allow_duplicate=True),
        Input({"type": "range-slider", "metric": ALL}, "value"),
        State("run-selection", "value"),
        State("limit-expressions", "value"),
        prevent_initial_call=True,
    )
    def apply_range_slider_filters(slider_values, run_dir, current_exprs):
        ctx = callback_context
        if not ctx.triggered or not slider_values:
            return no_update

        run_data = get_run_data(run_dir)
        df = run_data.dataframe

        # Get the slider metrics
        slider_metrics = (
            run_data.scoring_metrics[:3]
            if run_data.scoring_metrics
            else run_data.aggregated_metrics[:3]
        )

        # Build new expressions from sliders
        slider_exprs = []
        for i, metric in enumerate(slider_metrics):
            if i < len(slider_values) and slider_values[i] and metric in df.columns:
                low, high = slider_values[i]
                col_min = float(df[metric].min()) if pd.notna(df[metric].min()) else 0
                col_max = float(df[metric].max()) if pd.notna(df[metric].max()) else 1
                # Only add if slider has been moved from defaults
                term = _encode_limit_key(metric)
                if low > col_min + 1e-9:
                    slider_exprs.append(f"{term} >= {low:.6g}")
                if high < col_max - 1e-9:
                    slider_exprs.append(f"{term} <= {high:.6g}")

        # Remove old slider-based expressions from current expressions
        if current_exprs:
            lines = [line.strip() for line in current_exprs.splitlines()]
            # Filter out lines that match slider metrics
            filtered_lines = []
            for line in lines:
                is_slider_expr = False
                for metric in slider_metrics:
                    term = _encode_limit_key(metric)
                    if line.startswith(f"{term} >=") or line.startswith(f"{term} <="):
                        is_slider_expr = True
                        break
                if not is_slider_expr and line:
                    filtered_lines.append(line)
        else:
            filtered_lines = []

        # Combine with slider expressions
        all_exprs = filtered_lines + slider_exprs
        return "\n".join(all_exprs)

    # =========================================================================
    # CALLBACKS - Weighted scoring
    # =========================================================================

    @app.callback(
        Output("scoring-weights", "data"),
        Input("apply-weights", "n_clicks"),
        Input({"type": "weight-input", "metric": ALL}, "value"),
        State("run-selection", "value"),
        prevent_initial_call=True,
    )
    def update_scoring_weights(n_clicks, weight_values, run_dir):
        ctx = callback_context
        if not ctx.triggered:
            return no_update

        run_data = get_run_data(run_dir)
        weight_metrics = run_data.scoring_metrics[:5]

        # Build weights dict
        weights = {}
        for i, metric in enumerate(weight_metrics):
            if i < len(weight_values) and weight_values[i] is not None:
                weights[metric] = float(weight_values[i])
            else:
                weights[metric] = 1.0

        return weights

    # =========================================================================
    # CALLBACKS - Comparison (radar chart, comparison table)
    # =========================================================================

    @app.callback(
        Output("radar-comparison", "figure"),
        Output("comparison-table", "children"),
        Output("param-diff-table", "children"),
        Input("compare-configs-dropdown", "value"),
        Input("run-selection", "value"),
    )
    def update_comparison(selected_configs, run_dir):
        run_data = get_run_data(run_dir)
        df = run_data.dataframe

        empty_radar = go.Figure()
        empty_radar.update_layout(title="Select configs to compare")
        empty_table = html.P("No configs selected", className="text-muted")

        if not selected_configs or len(selected_configs) < 1:
            return empty_radar, empty_table, empty_table

        # Get data for selected configs
        selected_df = df[df["_id"].isin(selected_configs)]
        if selected_df.empty:
            return empty_radar, empty_table, empty_table

        # Radar chart with scoring metrics
        metrics_for_radar = run_data.scoring_metrics[:8]
        available_metrics = [m for m in metrics_for_radar if m in selected_df.columns]

        if len(available_metrics) >= 3:
            # Normalize metrics to 0-1 for radar chart
            radar_data = []
            for _, row in selected_df.iterrows():
                values = []
                for metric in available_metrics:
                    val = row[metric]
                    if pd.notna(val):
                        col_min = df[metric].min()
                        col_max = df[metric].max()
                        if col_max > col_min:
                            normalized = (val - col_min) / (col_max - col_min)
                        else:
                            normalized = 0.5
                        values.append(normalized)
                    else:
                        values.append(0)
                values.append(values[0])  # Close the polygon
                radar_data.append(
                    {
                        "name": row["_id"][:12] + "...",
                        "values": values,
                    }
                )

            radar_fig = go.Figure()
            colors = px.colors.qualitative.Set1
            for i, data in enumerate(radar_data):
                radar_fig.add_trace(
                    go.Scatterpolar(
                        r=data["values"],
                        theta=[_metric_label(run_data, metric) for metric in available_metrics]
                        + [_metric_label(run_data, available_metrics[0])],
                        fill="toself",
                        name=data["name"],
                        line_color=colors[i % len(colors)],
                        opacity=0.6,
                    )
                )
            radar_fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                title="Metrics Comparison (normalized)",
                showlegend=True,
            )
        else:
            radar_fig = empty_radar

        # Metrics comparison table
        metrics_to_show = run_data.scoring_metrics[:10] + run_data.aggregated_metrics[:5]
        metrics_to_show = list(dict.fromkeys(metrics_to_show))
        metrics_to_show = [m for m in metrics_to_show if m in selected_df.columns]

        table_rows = []
        for metric in metrics_to_show:
            row_data = [
                html.Td(_metric_label(run_data, metric), style={"fontWeight": "bold", "fontSize": "11px"})
            ]
            for _, config_row in selected_df.iterrows():
                val = config_row[metric]
                formatted = f"{val:.4f}" if pd.notna(val) else "-"
                row_data.append(html.Td(formatted, style={"fontSize": "11px"}))
            table_rows.append(html.Tr(row_data))

        header = [html.Th("Metric")] + [
            html.Th(row["_id"][:10] + "...", style={"fontSize": "10px"})
            for _, row in selected_df.iterrows()
        ]
        metrics_table = dbc.Table(
            [
                html.Thead(html.Tr(header)),
                html.Tbody(table_rows),
            ],
            bordered=True,
            size="sm",
            striped=True,
        )

        # Parameter differences table
        param_cols = [c for c in run_data.param_metrics if c in selected_df.columns]
        param_rows = []
        for param in param_cols[:20]:  # Limit to 20 params
            values = selected_df[param].values
            # Only show if there's variation
            if len(set(values)) > 1:
                row_data = [
                    html.Td(
                        param.replace("bot.", ""), style={"fontWeight": "bold", "fontSize": "10px"}
                    )
                ]
                for val in values:
                    formatted = f"{val:.4f}" if isinstance(val, float) else str(val)
                    row_data.append(html.Td(formatted, style={"fontSize": "10px"}))
                param_rows.append(html.Tr(row_data))

        if param_rows:
            param_header = [html.Th("Parameter")] + [
                html.Th(row["_id"][:10] + "...", style={"fontSize": "9px"})
                for _, row in selected_df.iterrows()
            ]
            param_table = dbc.Table(
                [
                    html.Thead(html.Tr(param_header)),
                    html.Tbody(param_rows),
                ],
                bordered=True,
                size="sm",
                striped=True,
            )
        else:
            param_table = html.P("No parameter differences found", className="text-muted")

        return radar_fig, metrics_table, param_table

    @app.callback(
        Output("compare-configs-dropdown", "value"),
        Input("clear-comparison", "n_clicks"),
        prevent_initial_call=True,
    )
    def clear_comparison(n_clicks):
        return []

    # =========================================================================
    # CALLBACKS - Collapsible sections
    # =========================================================================

    for section in ["metrics", "filters", "frontier", "scoring", "scenarios", "parameters"]:

        @app.callback(
            Output(f"{section}-collapse", "is_open"),
            Input(f"{section}-toggle", "n_clicks"),
            State(f"{section}-collapse", "is_open"),
            prevent_initial_call=True,
        )
        def toggle_collapse(n_clicks, is_open, section=section):
            return not is_open

    # =========================================================================
    # RUN SERVER
    # =========================================================================

    print(f"Starting Pareto Explorer on http://{host}:{port}")
    app.run(debug=False, host=host, port=port)


def main():
    parser = argparse.ArgumentParser(
        description="Pareto Dashboard - Interactive optimizer results explorer"
    )
    parser.add_argument(
        "--data-root",
        default="optimize_results",
        help="Directory containing optimization runs (default: optimize_results)",
    )
    parser.add_argument(
        "--port", type=int, default=8050, help="Port to run dashboard on (default: 8050)"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1)",
    )
    args = parser.parse_args()
    serve_dash(args.data_root, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
