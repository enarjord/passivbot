"""Pareto storage and selection tools with one metric scored from several bases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from metrics_schema import encode_metric_values, raw_reduce
from pareto_core import extract_objectives
from pareto_explorer import (
    _extract_objectives,
    _resolve_candidate_metric_value,
    build_parser,
    evaluate_selection,
    load_candidates,
    project_candidates_to_scenario,
    run_from_args,
    scenario_objective_specs,
    select_candidate,
)
from pareto_store import ParetoStore

CAGR = "cagr_fraction_strategy_equity"
DD = "drawdown_max_fraction_strategy_equity"
LABELS = ("bull", "bear")

SCORING = [
    {"metric": CAGR, "goal": "max", "scenario": None, "reducer": "mean"},
    {"metric": CAGR, "goal": "max", "scenario": None, "reducer": "min"},
    {"metric": CAGR, "goal": "max", "scenario": "bull"},
    {"metric": DD, "goal": "min", "scenario": None, "reducer": "max"},
    {"metric": DD, "goal": "min", "scenario": None, "reducer": "std"},
]
KEYS = [f"{CAGR}.mean", f"{CAGR}.min", f"{CAGR}@bull", f"{DD}.max", f"{DD}.std"]

# A and B trade off; D dominates B only in some keys; C is dominated by B.
VALUES = {
    "a": {"bull": {CAGR: 0.9, DD: 0.3}, "bear": {CAGR: 0.1, DD: 0.5}},
    "b": {"bull": {CAGR: 0.7, DD: 0.2}, "bear": {CAGR: 0.4, DD: 0.25}},
    "c": {"bull": {CAGR: 0.3, DD: 0.4}, "bear": {CAGR: 0.2, DD: 0.6}},
    "d": {"bull": {CAGR: 0.6, DD: 0.1}, "bear": {CAGR: 0.6, DD: 0.1}},
}


def _objective_value(spec: dict, scenarios: dict, labels) -> float:
    if spec.get("scenario"):
        return scenarios[spec["scenario"]][spec["metric"]]
    return raw_reduce([scenarios[label][spec["metric"]] for label in labels], spec["reducer"])


def _keys(scoring):
    from config.scoring import extract_objective_specs, objective_keys

    return objective_keys(extract_objective_specs(scoring))


def make_entry(scenarios: dict, scoring=SCORING, *, drop=(), labels=LABELS) -> dict:
    keys = _keys(scoring)
    objectives = {
        key: _objective_value(spec, scenarios, labels)
        for key, spec in zip(keys, scoring)
        if key not in drop
    }
    suite_metrics = {}
    for metric in (CAGR, DD):
        population = [scenarios[label][metric] for label in labels]
        suite_metrics[metric] = {
            "stats": encode_metric_values(
                {mode: raw_reduce(population, mode) for mode in ("mean", "min", "max", "std")}
            ),
            "aggregated": raw_reduce(population, "mean"),
            "scenarios": {label: scenarios[label][metric] for label in labels},
        }
    return {
        "optimize": {"scoring": scoring, "objective_scenario": None},
        "backtest": {"reducer": {"default": "mean"}},
        "metrics": {
            "definition_version": 2,
            "objectives": encode_metric_values(objectives),
            "constraint_violation": 0.0,
        },
        "suite_metrics": {
            "definition_version": 2,
            "metrics": suite_metrics,
            "scenario_labels": list(labels),
        },
    }


def write_front(directory: Path, scoring=SCORING, values=VALUES, labels=LABELS) -> Path:
    pareto_dir = directory / "run" / "pareto"
    pareto_dir.mkdir(parents=True)
    for name, scenarios in values.items():
        entry = make_entry(scenarios, scoring, labels=labels)
        (pareto_dir / f"{name}.json").write_text(json.dumps(entry))
    return pareto_dir


@pytest.fixture()
def front(tmp_path: Path) -> Path:
    return write_front(tmp_path)


def run_json(args, capsys) -> dict:
    run_from_args(build_parser().parse_args([*args, "--json"]))
    captured = capsys.readouterr()
    return json.loads(captured.out)


# --- pareto_core / ParetoStore -------------------------------------------------------


def test_extract_objectives_orders_qualified_keys():
    values, keys = extract_objectives(make_entry(VALUES["a"]))
    assert keys == KEYS
    assert values == pytest.approx((0.5, 0.1, 0.9, 0.5, raw_reduce([0.3, 0.5], "std")))


def test_extract_objectives_rejects_missing_qualified_key():
    from metrics_schema import MetricAggregationError

    with pytest.raises(MetricAggregationError, match=f"{CAGR}.min"):
        extract_objectives(make_entry(VALUES["a"], drop={f"{CAGR}.min"}))


def test_extract_objectives_rejects_retired_qualified_key():
    entry = make_entry(VALUES["a"])
    entry["metrics"]["objectives"]["retired_metric.mean"] = 1.0
    with pytest.raises(ValueError, match="retired"):
        extract_objectives(entry)


def test_store_add_dominate_prune_and_resume(tmp_path):
    store = ParetoStore(str(tmp_path), max_size=10)
    for name in ("c", "a", "b", "d"):
        store.add_entry(make_entry(VALUES[name]))
    assert store.scoring_keys == KEYS
    front_values = {entry["metrics"]["objectives"][KEYS[2]] for entry in store.get_front()}
    assert front_values == {0.9, 0.7, 0.6}
    store.flush_now()

    resumed = ParetoStore(str(tmp_path), max_size=10)
    assert resumed.scoring_keys == KEYS
    assert len(resumed.get_front()) == 3
    # A candidate dominating everything replaces the front.
    best = {"bull": {CAGR: 1.0, DD: 0.05}, "bear": {CAGR: 1.0, DD: 0.05}}
    assert resumed.add_entry(make_entry(best))
    assert len(resumed.get_front()) == 1

    pruned = ParetoStore(str(tmp_path / "pruned"), max_size=2)
    for name in ("a", "b", "d"):
        pruned.add_entry(make_entry(VALUES[name]))
    assert len(pruned.get_front()) == 2


def test_store_keeps_bare_keys_for_single_occurrence_scoring(tmp_path):
    scoring = [
        {"metric": CAGR, "goal": "max", "scenario": None, "reducer": "min"},
        {"metric": DD, "goal": "min", "scenario": "bear"},
    ]
    store = ParetoStore(str(tmp_path))
    entry = make_entry(VALUES["a"], scoring)
    assert set(entry["metrics"]["objectives"]) == {CAGR, DD}
    assert store.add_entry(entry)
    assert store.scoring_keys == [CAGR, DD]


# --- pareto_explorer -----------------------------------------------------------------


def test_load_candidates_keys_objectives_and_specs(front):
    _, candidates, specs = load_candidates(front)
    assert [spec.key for spec in specs] == KEYS
    by_name = {candidate.filename: candidate for candidate in candidates}
    assert by_name["a.json"].objectives[f"{CAGR}.min"] == pytest.approx(0.1)
    assert by_name["a.json"].objectives[f"{CAGR}@bull"] == pytest.approx(0.9)


def test_extract_objectives_falls_back_only_to_each_basis(front):
    entry = make_entry(VALUES["a"], drop={f"{CAGR}.min", f"{CAGR}@bull", f"{DD}.std"})
    values = _extract_objectives(entry)
    assert values[f"{CAGR}.min"] == pytest.approx(0.1)  # not the suite mean 0.5
    assert values[f"{CAGR}@bull"] == pytest.approx(0.9)
    assert values[f"{DD}.std"] == pytest.approx(raw_reduce([0.3, 0.5], "std"))
    entry["suite_metrics"]["metrics"][CAGR]["stats"].pop("min")
    with pytest.raises(ValueError, match=f"{CAGR}.min"):
        _extract_objectives(entry)


def test_candidate_value_resolves_qualified_keys_from_their_basis(front):
    _, candidates, _ = load_candidates(front)
    candidate = next(item for item in candidates if item.filename == "a.json")
    assert _resolve_candidate_metric_value(candidate, f"{CAGR}.max") == pytest.approx(0.9)
    assert _resolve_candidate_metric_value(candidate, f"{CAGR}.median") == pytest.approx(0.5)
    assert _resolve_candidate_metric_value(candidate, f"{DD}@bear") == pytest.approx(0.5)
    assert _resolve_candidate_metric_value(candidate, f"{DD}@missing") is None


@pytest.mark.parametrize(
    "method, extra, expected",
    [
        ("lexicographic", ["--priority", f"{CAGR}.min,{CAGR}@bull"], "d.json"),
        ("utility", ["--objectives", f"{CAGR}@bull"], "a.json"),
        ("utility", ["--weight", f"{CAGR}@bull=100", "--weight", f"{DD}.max=0.01"], "a.json"),
        ("ideal", [], None),
        ("knee", [], None),
        ("outranking", [], None),
    ],
)
def test_cli_methods_address_qualified_keys(front, capsys, method, extra, expected):
    payload = run_json([str(front), "--method", method, *extra], capsys)
    if expected is not None:
        assert payload["selected"]["file"] == expected
    for item in payload["objectives"]:
        assert item["key"] in KEYS
        assert "metric" in item and "goal" in item
    assert set(payload["selected"]["objectives"]) <= set(KEYS)


def test_cli_reference_and_aspiration_targets_and_scales(front, capsys):
    payload = run_json(
        [
            str(front), "--method", "reference", "--objectives", f"{CAGR}.min,{DD}.max",
            "--target", f"{CAGR}.min=0.6", "--target", f"{DD}.max=0.1",
        ],
        capsys,
    )
    assert payload["selected"]["file"] == "d.json"
    payload = run_json(
        [
            str(front), "--method", "aspiration", "--objectives", f"{CAGR}.min,{CAGR}@bull",
            "--target", f"{CAGR}.min=0.6", "--target", f"{CAGR}@bull=0.9",
            "--scale", f"{CAGR}.min=0.1", "--scale", f"{CAGR}@bull=0.1",
        ],
        capsys,
    )
    assert payload["settings"]["targets"] == {f"{CAGR}.min": 0.6, f"{CAGR}@bull": 0.9}


def test_bare_repeated_metric_is_ambiguous(front, capsys):
    with pytest.raises(ValueError, match="several bases"):
        run_from_args(build_parser().parse_args([str(front), "--objectives", CAGR]))


def test_scenario_labels_with_equals_sign_parse_as_keys(tmp_path, capsys):
    scoring = [
        {"metric": CAGR, "goal": "max", "scenario": "bull=x"},
        {"metric": CAGR, "goal": "max", "scenario": None, "reducer": "min"},
    ]
    values = {
        name: {"bull=x": scen["bull"], "bear": scen["bear"]} for name, scen in VALUES.items()
    }
    pareto_dir = write_front(tmp_path, scoring, values, labels=("bull=x", "bear"))
    payload = run_json(
        [str(pareto_dir), "--method", "utility", "--weight", f"{CAGR}@bull=x=5"], capsys
    )
    assert payload["settings"]["weights"][f"{CAGR}@bull=x"] > 0.5


def test_front_and_list_metrics_views(front, capsys):
    run_from_args(build_parser().parse_args([str(front), "--front"]))
    out = capsys.readouterr().out
    for key in KEYS:
        assert key in out
    run_from_args(build_parser().parse_args([str(front), "--list-metrics"]))
    out = capsys.readouterr().out
    assert f"{CAGR}.min" in out and f"{CAGR}@bull" in out


def test_scenario_projection_collapses_and_drops_std(front, capsys):
    payload = run_json([str(front), "--scenario", "bear"], capsys)
    assert payload["objectives"] == [
        {"key": CAGR, "metric": CAGR, "goal": "max", "scenario": "bear"},
        {"key": DD, "metric": DD, "goal": "min", "scenario": "bear"},
    ]
    assert payload["selected"]["file"] == "d.json"
    _, candidates, specs = load_candidates(front)
    messages = []
    collapsed = scenario_objective_specs(specs, "bear", notify=messages.append)
    assert [(spec.key, spec.goal) for spec in collapsed] == [(CAGR, "max"), (DD, "min")]
    assert any("dropped" in message and f"{DD}.std" in message for message in messages)
    assert any("collapsed" in message and f"{CAGR}.mean" in message for message in messages)
    projected = project_candidates_to_scenario(candidates, specs, "bear")
    assert projected[0].objectives.keys() == {CAGR, DD}


def test_scenario_projection_messages_go_to_stderr(front, capsys):
    run_from_args(build_parser().parse_args([str(front), "--scenario", "bear", "--json"]))
    captured = capsys.readouterr()
    json.loads(captured.out)
    assert "dropped" in captured.err and "collapsed" in captured.err


def test_scenario_projection_rejects_conflicting_goals(tmp_path, capsys):
    scoring = [
        {"metric": CAGR, "goal": "max", "scenario": None, "reducer": "mean"},
        {"metric": CAGR, "goal": "min", "scenario": None, "reducer": "min"},
        {"metric": DD, "goal": "min", "scenario": None, "reducer": "max"},
    ]
    pareto_dir = write_front(tmp_path, scoring)
    with pytest.raises(ValueError, match="--objectives"):
        run_from_args(build_parser().parse_args([str(pareto_dir), "--scenario", "bear"]))
    payload = run_json(
        [str(pareto_dir), "--scenario", "bear", "--objectives", f"{CAGR},{DD}"], capsys
    )
    assert [item["key"] for item in payload["objectives"]] == [CAGR, DD]


def test_scenario_projection_rejects_only_std_objectives():
    from config.scoring import KeyedObjectiveSpec

    only_std = [
        KeyedObjectiveSpec(metric=DD, goal="min", scenario=None, reducer="std", key=f"{DD}.std"),
        KeyedObjectiveSpec(metric=DD, goal="max", scenario=None, reducer="std", key=f"{DD}.std2"),
    ]
    with pytest.raises(ValueError, match="--objectives"):
        scenario_objective_specs(only_std, "bear", notify=lambda _message: None)


def test_select_candidate_with_keyed_specs(front):
    _, candidates, specs = load_candidates(front)
    result = select_candidate(candidates, specs[1:2], method="ideal")
    assert result.candidate.filename == "d.json"
    assert set(result.objective_values) == {f"{CAGR}.min"}


# --- downstream tools ----------------------------------------------------------------


def test_pareto_plot_dataset_and_session_limit_basis(front, tmp_path):
    from tools import pareto_plot
    from tools.pareto_plot_session import PlotSelection

    _, candidates, specs = load_candidates(front)
    data = pareto_plot.build_dataset(candidates, specs)
    metrics = {item["key"]: item for item in data["metrics"]}
    assert [item["key"] for item in data["metrics"][: len(KEYS)]] == KEYS
    assert metrics[f"{CAGR}.min"]["label"] == f"{CAGR} [min]"
    assert metrics[f"{CAGR}@bull"]["label"] == f"{CAGR} @bull"
    assert metrics[f"{CAGR}.min"]["group"] == "Objectives"
    assert metrics[f"{DD}.std"]["goal"] == "min"
    assert metrics[f"{CAGR}@bull"]["unit"] == metrics[CAGR]["unit"]

    args = pareto_plot.build_parser().parse_args([str(front), "--method", "ideal"])
    initial = evaluate_selection(candidates, specs, args)
    session = PlotSelection(front, candidates, specs, args, initial, data["metrics"], tmp_path / "v.html")
    assert session.objective_metrics == tuple(KEYS)
    assert session.limit_basis[f"{CAGR}.min"] == {"metric": CAGR, "reducer": "min"}
    assert session.limit_basis[f"{CAGR}@bull"] == {"metric": CAGR, "scenario": "bull"}
    limits = session.limit_keys([{"key": f"{CAGR}.min", "mode": "floor", "value": 0.3}])
    result = session.result(limits, objectives=(f"{CAGR}.min", f"{DD}.max"))
    assert result["objectives"] == [f"{CAGR}.min", f"{DD}.max"]
    assert result["selected"] in {"b.json", "d.json"}


def test_pareto_plot_list_metrics_with_scenario(front, capsys):
    from tools import pareto_plot

    assert pareto_plot.main([str(front), "--list-metrics", "--scenario", "bear"]) == 0
    out = capsys.readouterr().out
    assert f"{CAGR} (max;" in out
    assert f"{CAGR}.min" not in out


def test_pareto_plot_exports_multi_basis_selection(front, tmp_path):
    from tools import pareto_plot

    output = tmp_path / "plot.html"
    assert pareto_plot.main([str(front), f"{CAGR}.min", f"{CAGR}@bull", "-o", str(output)]) == 0
    assert output.exists()


def test_pareto_compress_uses_qualified_keys(front):
    from pareto_compress import compress_candidates

    _, candidates, specs = load_candidates(front)
    members, ranges, _ = compress_candidates(candidates, specs, count=2)
    assert [item["key"] for item in ranges] == KEYS
    assert set(members[0].objectives) == set(KEYS)


def test_pareto_analyzer_reports_qualified_scoring_metrics(front):
    from pareto_analyzer import analyze_from_args, build_parser as analyzer_parser

    payload = analyze_from_args(analyzer_parser().parse_args([str(front), "--metrics", "scoring"]))
    assert [item["name"] for item in payload["metrics"]] == KEYS


def test_pareto_transform_prunes_multi_basis_front(front, capsys):
    from tools.pareto_transform import main

    assert main([str(front), "--prune", "2"]) == 0
    assert "Would remove" in capsys.readouterr().out


def test_pareto_dash_columns_use_qualified_keys(front):
    from tools.pareto_dash import load_pareto_dataframe

    run_data = load_pareto_dataframe(str(front.parent))
    for key in KEYS:
        assert f"objective.{key}" in run_data.dataframe.columns


def test_merge_paretos_anchor_selectors_use_qualified_keys(front):
    from tools.merge_paretos import _best_candidate_for_metric, _load_fronts

    loaded = _load_fronts([front])[0]
    by_key = {spec.key: spec for spec in loaded.scoring_specs}
    assert _best_candidate_for_metric(loaded.candidates, by_key[f"{CAGR}@bull"]).filename == "a.json"
    assert _best_candidate_for_metric(loaded.candidates, by_key[f"{CAGR}.min"]).filename == "d.json"
