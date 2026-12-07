from __future__ import annotations

import argparse
import json
import os
import re
import shlex
from pathlib import Path

import pytest

import pareto_explorer
from pareto_explorer import (
    build_scenario_front,
    build_parser,
    filter_candidates,
    load_candidates,
    project_candidates_to_scenario,
    run_from_args,
    select_candidate,
)


def _metric_stats(value: float) -> dict:
    return {"mean": value, "min": value, "max": value, "std": 0.0, "median": value}


def _write_candidate(
    path: Path,
    name: str,
    objectives: dict[str, float],
    *,
    extra_stats: dict[str, float] | None = None,
) -> None:
    stats = {
        "cagr_fraction_strategy_equity": _metric_stats(objectives["cagr_fraction_strategy_equity"]),
        "omega_ratio_strategy_equity": _metric_stats(objectives["omega_ratio_strategy_equity"]),
        "sortino_ratio_strategy_equity": _metric_stats(objectives["sortino_ratio_strategy_equity"]),
    }
    for metric, value in (extra_stats or {}).items():
        stats[metric] = _metric_stats(value)
    payload = {
        "optimize": {
            "scoring": [
                {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
                {"metric": "omega_ratio_strategy_equity", "goal": "max"},
                {"metric": "sortino_ratio_strategy_equity", "goal": "max"},
            ]
        },
        "metrics": {
            "definition_version": 2,
            "objectives": objectives,
            "stats": stats,
        },
    }
    with open(path / f"{name}.json", "w") as f:
        json.dump(payload, f, indent=2)


def _write_suite_candidate(
    path: Path,
    name: str,
    *,
    adg_fraction_mean: float,
    adg_fraction_min: float,
    recovery_mean: float,
    recovery_max: float,
    drawdown_mean: float,
    drawdown_max: float,
) -> None:
    payload = {
        "optimize": {
            "scoring": [
                {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
                {"metric": "peak_recovery_max_days_strategy_equity", "goal": "min"},
                {"metric": "drawdown_max_fraction_strategy_equity", "goal": "min"},
            ]
        },
        "backtest": {
            "reducer": {
                "default": "mean",
                "peak_recovery_max_days_strategy_equity": "mean",
                "drawdown_max_fraction_strategy_equity": "max",
            }
        },
        "suite_metrics": {
            "definition_version": 2,
            "aggregate": {
                "stats": {
                    "cagr_fraction_strategy_equity": {
                        "mean": adg_fraction_mean,
                        "min": adg_fraction_min,
                        "max": max(adg_fraction_mean, adg_fraction_min),
                        "std": 0.0,
                        "median": adg_fraction_mean,
                    },
                    "peak_recovery_max_days_strategy_equity": {
                        "mean": recovery_mean,
                        "min": recovery_mean,
                        "max": recovery_max,
                        "std": 0.0,
                        "median": recovery_mean,
                    },
                    "drawdown_max_fraction_strategy_equity": {
                        "mean": drawdown_mean,
                        "min": drawdown_mean,
                        "max": drawdown_max,
                        "std": 0.0,
                        "median": drawdown_mean,
                    },
                },
                "aggregated": {
                    "cagr_fraction_strategy_equity": adg_fraction_mean,
                    "peak_recovery_max_days_strategy_equity": recovery_mean,
                    "drawdown_max_fraction_strategy_equity": drawdown_max,
                },
            }
        },
    }
    aggregate = payload["suite_metrics"].pop("aggregate")
    payload["suite_metrics"]["metrics"] = {
        metric: {"stats": fields, "aggregated": aggregate["aggregated"][metric], "scenarios": {}}
        for metric, fields in aggregate["stats"].items()
    }
    with open(path / f"{name}.json", "w") as f:
        json.dump(payload, f, indent=2)


def _write_fill_suite_candidate(
    path: Path,
    name: str,
    *,
    adg_fraction: float,
    p95_gap: float,
    p99_gap: float,
) -> None:
    payload = {
        "optimize": {
            "scoring": [
                {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
                {"metric": "ulcer_index_fraction_strategy_equity", "goal": "min"},
            ]
        },
        "suite_metrics": {
            "definition_version": 2,
            "metrics": {
                "cagr_fraction_strategy_equity": {
                    "stats": _metric_stats(adg_fraction),
                    "aggregated": adg_fraction,
                    "scenarios": {},
                },
                "pain_index_fraction_strategy_equity": {
                    "stats": _metric_stats(p95_gap),
                    "aggregated": p95_gap,
                    "scenarios": {},
                },
                "ulcer_index_fraction_strategy_equity": {
                    "stats": _metric_stats(p99_gap),
                    "aggregated": p99_gap,
                    "scenarios": {},
                },
            }
        },
    }
    with open(path / f"{name}.json", "w") as f:
        json.dump(payload, f, indent=2)


def _write_scenario_candidate(
    path: Path,
    name: str,
    *,
    aggregate: dict[str, float],
    scenarios: dict[str, dict[str, float]],
) -> None:
    scoring = [
        {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
        {"metric": "omega_ratio_strategy_equity", "goal": "min"},
    ]
    metric_names = set(aggregate)
    for values in scenarios.values():
        metric_names.update(values)
    suite_metrics = {}
    for metric in sorted(metric_names):
        scenario_values = {
            label: values[metric]
            for label, values in scenarios.items()
            if metric in values
        }
        suite_metrics[metric] = {
            "stats": _metric_stats(aggregate[metric]),
            "aggregated": aggregate[metric],
            "scenarios": scenario_values,
        }
    payload = {
        "optimize": {"scoring": scoring},
        "metrics": {"definition_version": 2, "objectives": aggregate},
        "suite_metrics": {
            "definition_version": 2,
            "metrics": suite_metrics,
            "scenario_labels": list(scenarios),
        },
    }
    with open(path / f"{name}.json", "w") as f:
        json.dump(payload, f, indent=2)


@pytest.fixture()
def scenario_pareto_dir(tmp_path: Path) -> Path:
    pareto_dir = tmp_path / "suite_run" / "pareto"
    pareto_dir.mkdir(parents=True)
    values = {
        "a": {
            "bull": {"cagr_fraction_strategy_equity": 0.9, "omega_ratio_strategy_equity": 0.4, "sharpe_ratio_strategy_equity": 1.2},
            "bear": {"cagr_fraction_strategy_equity": 0.2, "omega_ratio_strategy_equity": 0.8, "sharpe_ratio_strategy_equity": 0.2},
        },
        "b": {
            "bull": {"cagr_fraction_strategy_equity": 0.8, "omega_ratio_strategy_equity": 0.3, "sharpe_ratio_strategy_equity": 1.0},
            "bear": {"cagr_fraction_strategy_equity": 0.8, "omega_ratio_strategy_equity": 0.5, "sharpe_ratio_strategy_equity": 1.5},
        },
        "c_dominated": {
            "bull": {"cagr_fraction_strategy_equity": 0.7, "omega_ratio_strategy_equity": 0.5, "sharpe_ratio_strategy_equity": 0.8},
            "bear": {"cagr_fraction_strategy_equity": 0.6, "omega_ratio_strategy_equity": 0.7, "sharpe_ratio_strategy_equity": 0.7},
        },
        "d": {
            "bull": {"cagr_fraction_strategy_equity": 0.5, "omega_ratio_strategy_equity": 0.1, "sharpe_ratio_strategy_equity": 0.5},
            "bear": {"cagr_fraction_strategy_equity": 0.9, "omega_ratio_strategy_equity": 0.9, "sharpe_ratio_strategy_equity": 1.1},
        },
    }
    for name, scenario_values in values.items():
        _write_scenario_candidate(
            pareto_dir,
            name,
            aggregate={
                "cagr_fraction_strategy_equity": 0.5,
                "omega_ratio_strategy_equity": 0.5,
                "sharpe_ratio_strategy_equity": 0.5,
            },
            scenarios={
                "bull": scenario_values["bull"],
                "bear": scenario_values["bear"],
            },
        )
    return pareto_dir


@pytest.fixture()
def sample_pareto_dir(tmp_path: Path) -> Path:
    pareto_dir = tmp_path / "run" / "pareto"
    pareto_dir.mkdir(parents=True)
    _write_candidate(
        pareto_dir,
        "a_extreme",
        {"cagr_fraction_strategy_equity": 1.0, "omega_ratio_strategy_equity": 0.0, "sortino_ratio_strategy_equity": 0.0},
    )
    _write_candidate(
        pareto_dir,
        "b_extreme",
        {"cagr_fraction_strategy_equity": 0.0, "omega_ratio_strategy_equity": 1.0, "sortino_ratio_strategy_equity": 0.0},
    )
    _write_candidate(
        pareto_dir,
        "c_extreme",
        {"cagr_fraction_strategy_equity": 0.0, "omega_ratio_strategy_equity": 0.0, "sortino_ratio_strategy_equity": 1.0},
    )
    _write_candidate(
        pareto_dir,
        "balanced",
        {"cagr_fraction_strategy_equity": 0.65, "omega_ratio_strategy_equity": 0.65, "sortino_ratio_strategy_equity": 0.65},
    )
    return pareto_dir


def test_load_candidates_accepts_run_or_pareto_dir(sample_pareto_dir: Path):
    pareto_dir, candidates, specs = load_candidates(sample_pareto_dir)
    assert pareto_dir == sample_pareto_dir.resolve()
    assert len(candidates) == 4
    assert [spec.metric for spec in specs] == ["cagr_fraction_strategy_equity", "omega_ratio_strategy_equity", "sortino_ratio_strategy_equity"]

    run_dir, candidates_from_run, specs_from_run = load_candidates(sample_pareto_dir.parent)
    assert run_dir == sample_pareto_dir.resolve()
    assert len(candidates_from_run) == 4
    assert [spec.metric for spec in specs_from_run] == ["cagr_fraction_strategy_equity", "omega_ratio_strategy_equity", "sortino_ratio_strategy_equity"]


def test_load_candidates_ignores_non_candidate_json_artifacts(sample_pareto_dir: Path):
    (sample_pareto_dir / "selection.json").write_text(
        json.dumps({"selected_count": 4, "selected": []}) + "\n",
        encoding="utf-8",
    )

    pareto_dir, candidates, specs = load_candidates(sample_pareto_dir)

    assert pareto_dir == sample_pareto_dir.resolve()
    assert len(candidates) == 4
    assert [candidate.path.name for candidate in candidates] == [
        "a_extreme.json",
        "b_extreme.json",
        "balanced.json",
        "c_extreme.json",
    ]
    assert [spec.metric for spec in specs] == ["cagr_fraction_strategy_equity", "omega_ratio_strategy_equity", "sortino_ratio_strategy_equity"]


def test_filter_candidates_with_cli_keep_condition(sample_pareto_dir: Path):
    _pareto_dir, candidates, _specs = load_candidates(sample_pareto_dir)
    filtered, limits = filter_candidates(
        candidates,
        limits_payload=None,
        limit_entries=["cagr_fraction_strategy_equity>0.6"],
    )
    assert len(limits) == 1
    assert sorted(candidate.path.stem for candidate in filtered) == ["a_extreme", "balanced"]


def test_filter_candidates_raises_when_limit_metric_is_missing(sample_pareto_dir: Path):
    _pareto_dir, candidates, _specs = load_candidates(sample_pareto_dir)
    with pytest.raises(ValueError, match="unknown or retired.*missing_metric"):
        filter_candidates(
            candidates,
            limits_payload=None,
            limit_entries=["missing_metric>0.0"],
        )


def test_filter_candidates_uses_suite_aggregate_defaults_for_omitted_stat(tmp_path: Path):
    pareto_dir = tmp_path / "run" / "pareto"
    pareto_dir.mkdir(parents=True)
    _write_suite_candidate(
        pareto_dir,
        "passes_by_aggregate_defaults",
        adg_fraction_mean=0.02,
        adg_fraction_min=-0.05,
        recovery_mean=4000.0,
        recovery_max=9000.0,
        drawdown_mean=0.4,
        drawdown_max=0.7,
    )
    _write_suite_candidate(
        pareto_dir,
        "fails_drawdown_max",
        adg_fraction_mean=0.03,
        adg_fraction_min=0.01,
        recovery_mean=3000.0,
        recovery_max=3500.0,
        drawdown_mean=0.5,
        drawdown_max=0.9,
    )
    _pareto_dir, candidates, _specs = load_candidates(pareto_dir)

    filtered, limits = filter_candidates(
        candidates,
        limits_payload=None,
        limit_entries=[
            "cagr_fraction_strategy_equity>0.0",
            "peak_recovery_max_days_strategy_equity<5000",
            "drawdown_max_fraction_strategy_equity<0.8",
        ],
    )

    assert len(limits) == 3
    assert [candidate.path.stem for candidate in filtered] == ["passes_by_aggregate_defaults"]


def test_filter_candidates_explicit_stat_overrides_suite_aggregate_defaults(tmp_path: Path):
    pareto_dir = tmp_path / "run" / "pareto"
    pareto_dir.mkdir(parents=True)
    _write_suite_candidate(
        pareto_dir,
        "strict_failure",
        adg_fraction_mean=0.02,
        adg_fraction_min=-0.05,
        recovery_mean=4000.0,
        recovery_max=9000.0,
        drawdown_mean=0.4,
        drawdown_max=0.7,
    )
    _pareto_dir, candidates, _specs = load_candidates(pareto_dir)

    filtered, _limits = filter_candidates(
        candidates,
        limits_payload=None,
        limit_entries=[
            "cagr_fraction_strategy_equity>0.0 reducer=min",
            "peak_recovery_max_days_strategy_equity<5000 reducer=max",
            "drawdown_max_fraction_strategy_equity<0.8 reducer=max",
        ],
    )

    assert filtered == []



@pytest.fixture()
def mean_only_suite_dir(tmp_path: Path) -> Path:
    pareto_dir = tmp_path / "mean_only_suite" / "pareto"
    pareto_dir.mkdir(parents=True)
    metric = "drawdown_max_fraction_strategy_equity"
    _write_scenario_candidate(
        pareto_dir,
        "candidate",
        aggregate={
            "cagr_fraction_strategy_equity": 0.3,
            "omega_ratio_strategy_equity": 1.2,
            metric: 0.6,
        },
        scenarios={
            label: {
                "cagr_fraction_strategy_equity": 0.3,
                "omega_ratio_strategy_equity": 1.2,
                metric: value,
            }
            for label, value in (("base", 0.4), ("subset_1", 0.8), ("subset_2", 0.6))
        },
    )
    candidate_path = pareto_dir / "candidate.json"
    entry = json.loads(candidate_path.read_text())
    entry["backtest"] = {"reducer": {"default": "mean"}}
    for row in entry["suite_metrics"]["metrics"].values():
        row["stats"] = {"mean": row["aggregated"]}
    candidate_path.write_text(json.dumps(entry))
    return pareto_dir


@pytest.mark.parametrize(
    "reducer,cap,passes",
    [("max", 0.7, False), ("mean", 0.7, True), ("min", 0.5, True),
     ("median", 0.7, True), ("std", 0.2, True)],
)
def test_explicit_suite_limit_reduces_saved_scenarios(mean_only_suite_dir, reducer, cap, passes):
    _, candidates, _ = load_candidates(mean_only_suite_dir)
    filtered, _ = filter_candidates(
        candidates,
        limits_payload=None,
        limit_entries=[json.dumps({
            "metric": "drawdown_max_fraction_strategy_equity",
            "penalize_if": "greater_than", "reducer": reducer, "value": cap,
        })],
    )
    assert bool(filtered) is passes


@pytest.mark.parametrize("selected,passes", [(None, False), (("base", "subset_2"), True)])
def test_explicit_suite_limit_overrides_current_reducer_and_uses_selected_scenarios(
    mean_only_suite_dir, selected, passes,
):
    _, candidates, _ = load_candidates(mean_only_suite_dir)
    filtered, _ = pareto_explorer.filter_candidates_with_limits(
        candidates,
        [{"metric": "drawdown_max_fraction_strategy_equity",
          "penalize_if": "greater_than", "reducer": "max", "value": 0.7}],
        reducer_cfg={"default": "min"},
        scenario_labels=selected,
    )
    assert bool(filtered) is passes


def test_omitted_suite_limit_reducer_preserves_saved_aggregate(mean_only_suite_dir):
    _, candidates, _ = load_candidates(mean_only_suite_dir)
    filtered, _ = filter_candidates(
        candidates, limits_payload=None,
        limit_entries=["drawdown_max_fraction_strategy_equity<0.7"],
    )
    assert filtered == candidates


@pytest.mark.parametrize("defect", ["missing", "undefined", "invalid", "nan", "bool", "empty"])
def test_explicit_suite_limit_rejects_incomplete_scenarios_without_stat_fallback(
    mean_only_suite_dir, defect,
):
    candidate_path = mean_only_suite_dir / "candidate.json"
    entry = json.loads(candidate_path.read_text())
    metric = "drawdown_max_fraction_strategy_equity"
    suite = entry["suite_metrics"]
    row = suite["metrics"][metric]
    row["stats"]["max"] = 0.1  # Must not hide unusable raw scenario support.
    if defect == "empty":
        suite["scenario_labels"] = []
    elif defect == "missing":
        del row["scenarios"]["subset_1"]
    elif defect in {"undefined", "invalid"}:
        row["scenarios"]["subset_1"] = None
        row["scenarios"]["metric_status"] = {"subset_1": {"status": defect}}
    else:
        row["scenarios"]["subset_1"] = float("nan") if defect == "nan" else True
    candidate_path.write_text(json.dumps(entry))
    _, candidates, _ = load_candidates(mean_only_suite_dir)
    with pytest.raises(ValueError, match="drawdown_max_fraction_strategy_equity.*reducer='max'.*candidate.json"):
        filter_candidates(
            candidates, limits_payload=None,
            limit_entries=[f"{metric}<0.7 reducer=max"],
        )


@pytest.mark.parametrize("selected", [(), ("missing_scenario",)])
def test_explicit_suite_limit_rejects_unavailable_selected_population(mean_only_suite_dir, selected):
    _, candidates, _ = load_candidates(mean_only_suite_dir)
    with pytest.raises(ValueError, match="reducer='max'.*scenario|reducer='max'.*missing_scenario"):
        pareto_explorer.filter_candidates_with_limits(
            candidates,
            [{"metric": "drawdown_max_fraction_strategy_equity",
              "penalize_if": "greater_than", "reducer": "max", "value": 0.7}],
            scenario_labels=selected,
        )


def test_explicit_suite_limit_preserves_infinite_endpoints(mean_only_suite_dir):
    path = mean_only_suite_dir / "candidate.json"
    entry = json.loads(path.read_text())
    metric = "drawdown_max_fraction_strategy_equity"
    scenarios = entry["suite_metrics"]["metrics"][metric]["scenarios"]
    scenarios["subset_1"] = None
    scenarios["metric_status"] = {"subset_1": {"status": "positive_infinity"}}
    path.write_text(json.dumps(entry))
    _, candidates, _ = load_candidates(mean_only_suite_dir)
    filtered, _ = filter_candidates(
        candidates, limits_payload=None, limit_entries=[f"{metric}<0.7 reducer=max"],
    )
    assert filtered == []
    with pytest.raises(ValueError, match="reducer='std'.*standard deviation.*undefined"):
        filter_candidates(
            candidates, limits_payload=None, limit_entries=[f"{metric}<0.7 reducer=std"],
        )


def test_pareto_cli_filters_mean_only_suite_with_explicit_max(mean_only_suite_dir, capsys):
    path = mean_only_suite_dir / "candidate.json"
    entry = json.loads(path.read_text())
    row = entry["suite_metrics"]["metrics"]["drawdown_max_fraction_strategy_equity"]
    row["scenarios"]["subset_1"] = 0.6
    row["stats"]["mean"] = row["aggregated"] = 0.6
    (mean_only_suite_dir / "passing.json").write_text(json.dumps(entry))
    args = build_parser().parse_args([
        str(mean_only_suite_dir), "--json", "-l", json.dumps({
            "metric": "drawdown_max_fraction_strategy_equity",
            "penalize_if": "greater_than", "reducer": "max", "value": 0.7,
        }),
    ])
    result = run_from_args(args)
    payload = json.loads(capsys.readouterr().out)
    assert result.candidate.path.stem == "passing"
    assert payload["loaded_count"] == 2
    assert payload["retained_count"] == 1


def test_missing_stat_only_suite_limit_names_requested_reducer(mean_only_suite_dir):
    path = mean_only_suite_dir / "candidate.json"
    entry = json.loads(path.read_text())
    del entry["suite_metrics"]["scenario_labels"]
    path.write_text(json.dumps(entry))
    _, candidates, _ = load_candidates(mean_only_suite_dir)
    with pytest.raises(ValueError, match="Requested reducer: 'max'"):
        filter_candidates(
            candidates, limits_payload=None,
            limit_entries=["drawdown_max_fraction_strategy_equity<0.7 reducer=max"],
        )


def test_select_candidate_knee_prefers_balanced_candidate(sample_pareto_dir: Path):
    _pareto_dir, candidates, specs = load_candidates(sample_pareto_dir)
    result = select_candidate(candidates, specs, method="knee")
    assert result.candidate.path.stem == "balanced"


def test_select_candidate_reference_prefers_target_match(sample_pareto_dir: Path):
    _pareto_dir, candidates, specs = load_candidates(sample_pareto_dir)
    result = select_candidate(
        candidates,
        specs,
        method="reference",
        target_pairs=["omega_ratio_strategy_equity=1.0", "cagr_fraction_strategy_equity=0.0", "sortino_ratio_strategy_equity=0.0"],
    )
    assert result.candidate.path.stem == "b_extreme"


def test_select_candidate_ideal_prefers_balanced_candidate(sample_pareto_dir: Path):
    _pareto_dir, candidates, specs = load_candidates(sample_pareto_dir)
    result = select_candidate(candidates, specs, method="ideal")
    assert result.candidate.path.stem == "balanced"


def test_select_candidate_utility_respects_weights(sample_pareto_dir: Path):
    _pareto_dir, candidates, specs = load_candidates(sample_pareto_dir)
    result = select_candidate(
        candidates,
        specs,
        method="utility",
        weight_pairs=["omega_ratio_strategy_equity=10", "cagr_fraction_strategy_equity=1", "sortino_ratio_strategy_equity=1"],
    )
    assert result.candidate.path.stem == "b_extreme"


def test_select_candidate_lexicographic_respects_priority(sample_pareto_dir: Path):
    _pareto_dir, candidates, specs = load_candidates(sample_pareto_dir)
    result = select_candidate(
        candidates,
        specs,
        method="lexicographic",
        priority_arg="sortino_ratio_strategy_equity,omega_ratio_strategy_equity,cagr_fraction_strategy_equity",
    )
    assert result.candidate.path.stem == "c_extreme"


def test_select_candidate_outranking_prefers_balanced_candidate(sample_pareto_dir: Path):
    _pareto_dir, candidates, specs = load_candidates(sample_pareto_dir)
    result = select_candidate(candidates, specs, method="outranking")
    assert result.candidate.path.stem == "balanced"


def test_build_parser_defaults_to_ideal_method():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.method == "ideal"


def test_build_parser_accepts_scenario():
    args = build_parser().parse_args(["--scenario", "bull"])
    assert args.scenario == "bull"


def test_build_parser_accepts_save_outputs():
    parser = build_parser()
    selected_args = parser.parse_args(["-s", "selected.json"])
    filtered_args = parser.parse_args(["-f", "filtered"])

    assert selected_args.save_selected == "selected.json"
    assert filtered_args.save_filtered == "filtered"
    with pytest.raises(SystemExit):
        parser.parse_args(["-s", "selected.json", "-f", "filtered"])
    help_text = parser.format_help()
    assert "configs/selected.local.json" in help_text
    assert "optimize_results/filtered_pareto" in help_text


def test_project_and_rebuild_scenario_front(scenario_pareto_dir: Path):
    _pareto_dir, candidates, specs = load_candidates(scenario_pareto_dir)

    bull = project_candidates_to_scenario(candidates, specs, "bull")
    bull_front = build_scenario_front(bull, specs)
    bear = project_candidates_to_scenario(candidates, specs, "bear")
    bear_front = build_scenario_front(bear, specs)

    assert [candidate.path.stem for candidate in bull_front] == ["a", "b", "d"]
    assert [candidate.path.stem for candidate in bear_front] == ["b", "d"]
    assert bull_front[0].objectives == {"cagr_fraction_strategy_equity": 0.9, "omega_ratio_strategy_equity": 0.4}


def test_scenario_front_keeps_first_exact_objective_vector(scenario_pareto_dir: Path):
    duplicate = json.loads((scenario_pareto_dir / "a.json").read_text())
    (scenario_pareto_dir / "z_duplicate.json").write_text(json.dumps(duplicate))
    _pareto_dir, candidates, specs = load_candidates(scenario_pareto_dir)

    front = build_scenario_front(
        project_candidates_to_scenario(candidates, specs, "bull"),
        specs,
    )

    assert "a" in [candidate.path.stem for candidate in front]
    assert "z_duplicate" not in [candidate.path.stem for candidate in front]


def test_scenario_projection_fails_for_non_suite_candidate(sample_pareto_dir: Path):
    _pareto_dir, candidates, specs = load_candidates(sample_pareto_dir)
    with pytest.raises(ValueError, match="requires suite Pareto artifacts"):
        project_candidates_to_scenario(candidates, specs, "bull")


def test_scenario_projection_lists_available_labels(scenario_pareto_dir: Path):
    _pareto_dir, candidates, specs = load_candidates(scenario_pareto_dir)
    with pytest.raises(ValueError, match="Available scenarios: bear, bull"):
        project_candidates_to_scenario(candidates, specs, "sideways")


def test_scenario_projection_fails_when_scoring_metric_is_missing(
    scenario_pareto_dir: Path,
):
    candidate_path = scenario_pareto_dir / "a.json"
    payload = json.loads(candidate_path.read_text())
    del payload["suite_metrics"]["metrics"]["omega_ratio_strategy_equity"]["scenarios"]["bull"]
    candidate_path.write_text(json.dumps(payload))
    _pareto_dir, candidates, specs = load_candidates(scenario_pareto_dir)

    with pytest.raises(ValueError, match="missing scoring metric.*omega_ratio_strategy_equity"):
        project_candidates_to_scenario(candidates, specs, "bull")


def test_scenario_limit_uses_scalar_and_rejects_non_mean_reducer(
    scenario_pareto_dir: Path,
):
    _pareto_dir, candidates, specs = load_candidates(scenario_pareto_dir)
    projected = project_candidates_to_scenario(candidates, specs, "bull")

    filtered, _limits = filter_candidates(
        projected,
        limits_payload=None,
        limit_entries=["cagr_fraction_strategy_equity>0.75"],
    )
    assert [candidate.path.stem for candidate in filtered] == ["a", "b"]

    with pytest.raises(ValueError, match="stores one mean value.*reducer='max'.*unavailable"):
        filter_candidates(
            projected,
            limits_payload=None,
            limit_entries=["cagr_fraction_strategy_equity>0.75 reducer=max"],
        )


def test_limit_entry_can_select_scenario_without_projecting_candidates(
    scenario_pareto_dir: Path,
):
    _pareto_dir, candidates, _specs = load_candidates(scenario_pareto_dir)

    filtered, limits = filter_candidates(
        candidates,
        limits_payload=None,
        limit_entries=["cagr_fraction_strategy_equity>0.75 scenario=bull"],
    )

    assert [candidate.path.stem for candidate in filtered] == ["a", "b"]
    assert limits[0]["scenario"] == "bull"


def test_filter_candidates_resolves_auto_limit_with_optimizer_direction(
    scenario_pareto_dir: Path,
):
    _pareto_dir, candidates, _specs = load_candidates(scenario_pareto_dir)

    filtered, limits = filter_candidates(
        candidates,
        limits_payload=json.dumps(
            [
                {
                    "metric": "sharpe_ratio_strategy_equity",
                    "penalize_if": "auto",
                    "scenario": "bull",
                    "value": 1.1,
                }
            ]
        ),
        limit_entries=None,
    )

    assert [candidate.path.stem for candidate in filtered] == ["a"]
    assert limits[0]["penalize_if"] == "less_than"


def test_ordinary_filter_uses_stored_legacy_suite_aggregate(tmp_path: Path):
    pareto_dir = tmp_path / "legacy_suite" / "pareto"
    pareto_dir.mkdir(parents=True)
    payload = {
        "optimize": {
            "scoring": [
                {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
                {"metric": "omega_ratio_strategy_equity", "goal": "min"},
            ]
        },
        "backtest": {"aggregate": {"default": "max"}},
        "suite_metrics": {
            "definition_version": 2,
            "aggregate": {
                "aggregated": {
                    "cagr_fraction_strategy_equity": 0.8,
                    "omega_ratio_strategy_equity": 0.4,
                }
            }
        },
    }
    (pareto_dir / "candidate.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="required metric|definition|suite|no current raw value"):
        load_candidates(pareto_dir)

def test_explicit_null_limit_keeps_suite_aggregate_after_scenario_projection(
    scenario_pareto_dir: Path,
):
    _pareto_dir, candidates, specs = load_candidates(scenario_pareto_dir)
    projected = project_candidates_to_scenario(candidates, specs, "bull")

    filtered, limits = filter_candidates(
        projected,
        limits_payload=None,
        limit_entries=["cagr_fraction_strategy_equity<0.6 scenario=null"],
    )

    assert [candidate.path.stem for candidate in filtered] == [
        "a",
        "b",
        "c_dominated",
        "d",
    ]
    assert "scenario" in limits[0]
    assert limits[0]["scenario"] is None

    filtered_max, max_limits = filter_candidates(
        projected,
        limits_payload=None,
        limit_entries=["cagr_fraction_strategy_equity<0.6 scenario=null reducer=max"],
    )

    # An explicit reducer uses scenario facts, not the fixture's stored aggregate.
    assert filtered_max == []
    assert max_limits[0]["reducer"] == "max"


def test_run_from_args_scenario_json_reports_scope_and_uses_scenario_metrics(
    scenario_pareto_dir: Path,
    capsys,
):
    args = build_parser().parse_args(
        [
            str(scenario_pareto_dir),
            "--scenario",
            "bear",
            "--objectives",
            "sharpe_ratio_strategy_equity",
            "--json",
        ]
    )
    result = run_from_args(args)
    payload = json.loads(capsys.readouterr().out)

    assert result.candidate.path.stem == "b"
    assert payload["scenario"] == "bear"
    assert payload["front_scope"] == "saved_aggregate_pareto_members"
    assert payload["scenario_front_complete"] is False
    assert payload["loaded_count"] == 4
    assert payload["retained_count"] == 4
    assert payload["scenario_front_count"] == 1
    assert payload["active_front_count"] == 1
    assert payload["selected"]["objectives"]["sharpe_ratio_strategy_equity"] == pytest.approx(1.5)


def test_run_from_args_scenario_text_documents_incomplete_front(
    scenario_pareto_dir: Path,
    capsys,
):
    args = build_parser().parse_args([str(scenario_pareto_dir), "--scenario", "bull"])
    run_from_args(args)
    output = capsys.readouterr().out

    assert "Scenario: bull" in output
    assert "3 ranked" in output
    assert "saved aggregate Pareto members" in output
    backtest = next(line for line in output.splitlines() if line.startswith("passivbot backtest"))
    assert shlex.split(backtest)[-2:] == ["--scenarios", "bull"]


def test_front_view_reports_filtered_scenario_extrema_without_ranking(
    scenario_pareto_dir: Path, capsys, monkeypatch,
):
    monkeypatch.setenv("COLUMNS", "100")
    args = build_parser().parse_args([
        str(scenario_pareto_dir), "--front", "--scenario", "bull",
        "-l", "cagr_fraction_strategy_equity>=0.7",
    ])
    assert run_from_args(args) is None
    output = capsys.readouterr().out
    assert "3 after limits" in output
    assert "2 on active front" in output
    assert "Scenario: bull" in output
    assert "Exclude if cagr_fraction_strategy_equity < 0.7" in output
    cagr = next(line for line in output.splitlines() if "↑ cagr_fraction_strategy_equity" in line)
    omega = next(line for line in output.splitlines() if "↓ omega_ratio_strategy_equity" in line)
    assert [cell.strip() for cell in cagr.split("|")[2:-1]] == ["0.8", "0.9", "a.json"]
    assert [cell.strip() for cell in omega.split("|")[2:-1]] == ["0.3", "0.4", "b.json"]
    assert "Selected file:" not in output
    assert "c_dominated.json" not in output


def test_selection_extrema_use_filtered_active_front(scenario_pareto_dir, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "160")
    args = build_parser().parse_args([
        str(scenario_pareto_dir), "--scenario", "bull",
        "-l", "cagr_fraction_strategy_equity>=0.7",
    ])
    run_from_args(args)
    lines = capsys.readouterr().out.splitlines()
    cagr = next(line for line in lines if line.startswith("| ↑ cagr_fraction_strategy_equity"))
    omega = next(line for line in lines if line.startswith("| ↓ omega_ratio_strategy_equity"))
    assert [float(cell) for cell in cagr.split("|")[4:6]] == [0.9, 0.8]
    assert [float(cell) for cell in omega.split("|")[4:6]] == [0.3, 0.4]


def test_metric_list_reports_raw_units_saved_goals_and_filtered_coverage(
    scenario_pareto_dir: Path, capsys, monkeypatch,
):
    monkeypatch.setenv("COLUMNS", "100")
    metric = "sharpe_ratio_strategy_equity"
    path = scenario_pareto_dir / "b.json"
    candidate = json.loads(path.read_text())
    candidate["suite_metrics"]["metrics"][metric]["scenarios"].pop("bull")
    path.write_text(json.dumps(candidate))

    args = build_parser().parse_args([
        str(scenario_pareto_dir), "--list-metrics", "--scenario", "bull",
        "-l", "cagr_fraction_strategy_equity>=0.7",
    ])
    assert run_from_args(args) is None
    output = capsys.readouterr().out
    assert "Scenario: bull" in output
    assert re.search(r"^\| cagr_fraction_strategy_equity\s*\| fraction\s*\| max\s*\|\s*3/3 \|$", output, re.MULTILINE)
    assert re.search(r"^\| omega_ratio_strategy_equity\s*\| ratio\s*\| min\s*\|\s*3/3 \|$", output, re.MULTILINE)
    assert re.search(rf"^\| {metric}\s*\| ratio\s*\| max\s*\|\s*2/3 \|$", output, re.MULTILINE)
    assert "0.05 means 5%" in output
    assert "Selected file:" not in output


def test_run_from_args_prints_bordered_raw_values(sample_pareto_dir: Path, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "160")
    args = build_parser().parse_args([str(sample_pareto_dir)])
    result = run_from_args(args)
    captured = capsys.readouterr().out

    assert result.candidate.path.stem == "balanced"
    assert f"Source: {sample_pareto_dir}" in captured
    assert "4 ranked" in captured
    assert "no CLI limits" in captured
    assert "Method: ideal" in captured
    assert "Selected file: balanced.json" in captured
    lines = captured.splitlines()
    heading = next(i for i, line in enumerate(lines) if line.startswith("| Objective"))
    assert [cell.strip() for cell in lines[heading].split("|")[1:-1]] == [
        "Objective", "Selected", "#2", "Front best", "Front worst", "Utility", "Weight",
    ]
    assert lines[heading - 1] == lines[heading + 1]
    assert lines[heading - 1].startswith("+-")
    metric = "cagr_fraction_strategy_equity"
    cagr_row = next(line for line in lines if line.startswith(f"| ↑ {metric}"))
    values = [float(cell) for cell in cagr_row.split("|")[2:-1]]
    assert values == pytest.approx([0.65, 1.0, 1.0, 0.0, result.details["selected_utilities"][metric], 1 / 3], abs=1e-6)
    assert "a_extreme.json" in captured
    assert "b_extreme.json" not in captured
    assert "Top candidates:" not in captured
    assert "Metric columns show raw changes" not in captured
    assert "passivbot backtest " in captured
    assert "passivbot tool pareto-plot " in captured


def test_narrow_report_keeps_objective_values_visible(sample_pareto_dir: Path, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")
    metric = "cagr_fraction_strategy_equity"
    value = 0.650001234567
    _write_candidate(
        sample_pareto_dir,
        "balanced",
        {metric: value, "omega_ratio_strategy_equity": 0.65, "sortino_ratio_strategy_equity": 0.65},
    )
    result = run_from_args(build_parser().parse_args([str(sample_pareto_dir)]))
    assert result.objective_values[metric] == value
    lines = capsys.readouterr().out.splitlines()

    index = next(i for i, line in enumerate(lines) if line.startswith(f"| ↑ {metric} "))
    assert lines[index - 1].startswith("+-")
    assert [
        tuple(cell.strip() for cell in row.split("|")[1:-1])
        for row in lines[index + 2 : index + 5]
    ] == [("Selected", "0.650001"), ("#2", "1"), ("Front best", "1")]


@pytest.mark.parametrize(("target", "display"), [("inf", "+inf"), ("-inf", "-inf")])
def test_reference_text_shows_infinite_target(sample_pareto_dir, capsys, monkeypatch, target, display):
    monkeypatch.setenv("COLUMNS", "160")
    metric = "omega_ratio_strategy_equity"
    args = build_parser().parse_args([
        str(sample_pareto_dir), "--method", "reference", "--target", f"{metric}={target}",
        "--show-top", "1",
    ])
    run_from_args(args)
    output = capsys.readouterr().out
    row = next(line for line in output.splitlines() if line.startswith(f"| ↑ {metric} "))
    assert row.split("|")[3].strip() == display


def test_default_json_keeps_five_ranked_members(sample_pareto_dir: Path, capsys):
    _write_candidate(
        sample_pareto_dir,
        "cagr_omega",
        {"cagr_fraction_strategy_equity": 0.8, "omega_ratio_strategy_equity": 0.8, "sortino_ratio_strategy_equity": 0.1},
    )
    _write_candidate(
        sample_pareto_dir,
        "cagr_sortino",
        {"cagr_fraction_strategy_equity": 0.8, "omega_ratio_strategy_equity": 0.1, "sortino_ratio_strategy_equity": 0.8},
    )
    run_from_args(build_parser().parse_args([str(sample_pareto_dir), "--json"]))
    record = json.loads(capsys.readouterr().out)

    assert record["active_front_count"] == 6
    assert len(record["top_candidates"]) == 5
    assert record["top_candidates"][0]["file"] == record["selected"]["file"]
    assert "objective_deltas" in record["top_candidates"][1]


def test_run_from_args_uses_latest_pareto_dir_when_path_omitted(tmp_path: Path, monkeypatch, capsys):
    root = tmp_path / "optimize_results"
    older_run = "2026-04-28T09_00_00_older"
    newer_run = "2026-04-28T10_00_00_newer"
    older = root / older_run / "pareto"
    newer = root / newer_run / "pareto"
    older.mkdir(parents=True)
    newer.mkdir(parents=True)
    _write_candidate(older, "older_balanced", {"cagr_fraction_strategy_equity": 0.6, "omega_ratio_strategy_equity": 0.6, "sortino_ratio_strategy_equity": 0.6})
    _write_candidate(newer, "newer_balanced", {"cagr_fraction_strategy_equity": 0.65, "omega_ratio_strategy_equity": 0.65, "sortino_ratio_strategy_equity": 0.65})
    os.utime(older.resolve(), (1000, 1000))
    os.utime(newer.resolve(), (2000, 2000))
    monkeypatch.chdir(tmp_path)

    args = argparse.Namespace(
        path=None,
        method="ideal",
        limit_entries=[],
        limits_payload=None,
        objectives=None,
        weight=None,
        target=None,
        priority=None,
        show_top=1,
        json_output=False,
    )
    result = run_from_args(args)
    captured = capsys.readouterr().out
    assert str(newer.resolve()) not in captured
    assert f"optimize_results/{newer_run}/pareto" in captured
    assert (
        f"passivbot backtest "
        f"optimize_results/{newer_run}/pareto/newer_balanced.json"
    ) in captured
    assert result.candidate.path.stem == "newer_balanced"


def test_run_from_args_json_output(sample_pareto_dir: Path, capsys):
    args = argparse.Namespace(
        path=str(sample_pareto_dir),
        method="utility",
        limit_entries=[],
        limits_payload=None,
        objectives=None,
        weight=["omega_ratio_strategy_equity=10", "cagr_fraction_strategy_equity=1", "sortino_ratio_strategy_equity=1"],
        target=None,
        priority=None,
        show_top=2,
        json_output=True,
    )
    result = run_from_args(args)
    payload = json.loads(capsys.readouterr().out)
    assert payload["method"] == "utility"
    assert "weighted normalized utility" in payload["method_description"].lower()
    assert payload["selected"]["file"] == "b_extreme.json"
    assert len(payload["top_candidates"]) == 2
    assert payload["top_candidates"][0]["file"] == "b_extreme.json"
    assert payload["selected"]["details"]["utility_contributions"]["omega_ratio_strategy_equity"] > 0
    assert payload["selected"]["details"]["ideal_point"]["omega_ratio_strategy_equity"] == pytest.approx(1.0)
    assert "ranking_order" not in payload["selected"]["details"]
    assert "score_vector" not in payload["selected"]["details"]
    assert result.candidate.path.stem == "b_extreme"


def test_run_from_args_saves_selected_member_exactly(
    sample_pareto_dir: Path,
    tmp_path: Path,
    capsys,
):
    output = tmp_path / "promoted" / "candidate.json"
    args = build_parser().parse_args(
        [
            str(sample_pareto_dir),
            "--method",
            "utility",
            "--weight",
            "omega_ratio_strategy_equity=10",
            "--save-selected",
            str(output),
        ]
    )

    result = run_from_args(args)

    assert result.candidate.path.name == "b_extreme.json"
    assert output.read_bytes() == result.candidate.path.read_bytes()
    assert "Saved selected member:" in capsys.readouterr().out


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode semantics")
def test_selected_member_stages_in_private_directory(
    sample_pareto_dir: Path,
    tmp_path: Path,
):
    _pareto_dir, candidates, _specs = load_candidates(sample_pareto_dir)
    stage = pareto_explorer._stage_selected(candidates[0], tmp_path / "selected.json")
    try:
        assert stage.parent.parent == tmp_path
        assert stage.parent.stat().st_mode & 0o077 == 0
        assert stage.read_bytes() == candidates[0].path.read_bytes()
    finally:
        pareto_explorer._remove_selected_stage(stage)


def test_selected_stage_cleans_directory_when_file_creation_fails(
    sample_pareto_dir: Path,
    tmp_path: Path,
    monkeypatch,
):
    _pareto_dir, candidates, _specs = load_candidates(sample_pareto_dir)
    monkeypatch.setattr(
        pareto_explorer.tempfile,
        "mkstemp",
        lambda **_kwargs: (_ for _ in ()).throw(OSError("too many open files")),
    )

    with pytest.raises(OSError, match="too many open files"):
        pareto_explorer._stage_selected(candidates[0], tmp_path / "selected.json")
    assert not list(tmp_path.glob(".pareto-selected-*"))


def test_run_from_args_saves_post_limit_members_and_manifest(
    sample_pareto_dir: Path,
    tmp_path: Path,
    capsys,
):
    output = tmp_path / "filtered"
    args = build_parser().parse_args(
        [str(sample_pareto_dir), "-l", "cagr_fraction_strategy_equity>0.6", "-f", str(output)]
    )

    result = run_from_args(args)

    assert result.candidate.path.name == "balanced.json"
    assert sorted(path.name for path in output.iterdir()) == [
        "a_extreme.json",
        "balanced.json",
        "selection.json",
    ]
    for name in ["a_extreme.json", "balanced.json"]:
        assert (output / name).read_bytes() == (sample_pareto_dir / name).read_bytes()
    manifest = json.loads((output / "selection.json").read_text())
    assert manifest["loaded_count"] == 4
    assert manifest["retained_count"] == 2
    assert manifest["selected_member"] == "balanced.json"
    assert manifest["members"] == ["a_extreme.json", "balanced.json"]
    assert manifest["applied_limits"][0]["metric"] == "cagr_fraction_strategy_equity"
    assert "Saved filtered members: 2" in capsys.readouterr().out


def test_saved_outputs_are_reported_in_json(
    sample_pareto_dir: Path,
    tmp_path: Path,
    capsys,
):
    filtered = tmp_path / "filtered"
    args = build_parser().parse_args(
        [
            str(sample_pareto_dir),
            "-l",
            "cagr_fraction_strategy_equity>0.6",
            "-f",
            str(filtered),
            "--json",
        ]
    )

    run_from_args(args)
    payload = json.loads(capsys.readouterr().out)

    assert payload["saved_filtered"] == {
        "count": 2,
        "directory": str(filtered.resolve()),
        "manifest": str((filtered / "selection.json").resolve()),
    }


def test_saved_outputs_must_not_already_exist(
    sample_pareto_dir: Path,
    tmp_path: Path,
):
    selected = tmp_path / "selected.json"
    selected.write_text('{"old": true}\n')
    args = build_parser().parse_args([str(sample_pareto_dir), "-s", str(selected)])
    with pytest.raises(FileExistsError, match="already exists"):
        run_from_args(args)
    assert json.loads(selected.read_text()) == {"old": True}

    filtered = tmp_path / "filtered"
    filtered.mkdir()
    stale = filtered / "stale.json"
    stale.write_text('{"stale": true}\n')
    args = build_parser().parse_args([str(sample_pareto_dir), "-f", str(filtered)])
    with pytest.raises(FileExistsError, match="already exists"):
        run_from_args(args)
    assert stale.exists()


def test_saved_outputs_refuse_dangling_symlinks(
    sample_pareto_dir: Path,
    tmp_path: Path,
):
    selected = tmp_path / "selected.json"
    selected.symlink_to(tmp_path / "missing-selected.json")
    with pytest.raises(FileExistsError, match="already exists"):
        run_from_args(
            build_parser().parse_args([str(sample_pareto_dir), "-s", str(selected)])
        )

    filtered = tmp_path / "filtered"
    filtered.symlink_to(tmp_path / "missing-filtered", target_is_directory=True)
    with pytest.raises(FileExistsError, match="already exists"):
        run_from_args(
            build_parser().parse_args([str(sample_pareto_dir), "-f", str(filtered)])
        )

    assert not (tmp_path / "missing-selected.json").exists()
    assert not (tmp_path / "missing-filtered").exists()


def test_save_outputs_refuse_source_overlap(
    sample_pareto_dir: Path,
):
    selected_args = build_parser().parse_args(
        [str(sample_pareto_dir), "-s", str(sample_pareto_dir / "selected.json")]
    )
    with pytest.raises(ValueError, match="must not overlap"):
        run_from_args(selected_args)

    filtered_args = build_parser().parse_args(
        [str(sample_pareto_dir), "-f", str(sample_pareto_dir.parent)]
    )
    with pytest.raises(ValueError, match="must not overlap"):
        run_from_args(filtered_args)


def test_identity_overlap_detects_existing_directory_alias(
    sample_pareto_dir: Path,
    tmp_path: Path,
):
    alias = tmp_path / "pareto_alias"
    alias.symlink_to(sample_pareto_dir, target_is_directory=True)

    assert pareto_explorer._is_within_by_identity(
        alias / "selected.json",
        sample_pareto_dir,
    )


def test_filtered_copy_failure_leaves_no_output(
    sample_pareto_dir: Path,
    tmp_path: Path,
    monkeypatch,
):
    output = tmp_path / "filtered"

    def fail_copy(_source, _destination):
        raise OSError("simulated copy failure")

    monkeypatch.setattr(pareto_explorer.shutil, "copyfile", fail_copy)
    args = build_parser().parse_args([str(sample_pareto_dir), "-f", str(output)])

    with pytest.raises(OSError, match="simulated copy failure"):
        run_from_args(args)
    assert not output.exists()
    assert not list(tmp_path.glob(".pareto-filtered-*"))


def test_no_output_is_written_when_limits_reject_every_candidate(
    sample_pareto_dir: Path,
    tmp_path: Path,
):
    selected = tmp_path / "selected.json"
    args = build_parser().parse_args(
        [
            str(sample_pareto_dir),
            "-l",
            "cagr_fraction_strategy_equity>2",
            "-s",
            str(selected),
        ]
    )

    with pytest.raises(ValueError, match="No Pareto candidates remained"):
        run_from_args(args)
    assert not selected.exists()


def test_select_candidate_accepts_non_scoring_metric_from_stats(sample_pareto_dir: Path):
    for entry_path, sharpe in {
        "a_extreme.json": 0.2,
        "b_extreme.json": 0.3,
        "c_extreme.json": 0.4,
        "balanced.json": 1.4,
    }.items():
        path = sample_pareto_dir / entry_path
        payload = json.loads(path.read_text())
        payload["metrics"]["stats"]["sharpe_ratio_strategy_equity"] = _metric_stats(sharpe)
        path.write_text(json.dumps(payload, indent=2))

    _pareto_dir, candidates, specs = load_candidates(sample_pareto_dir)
    result = select_candidate(
        candidates,
        specs,
        method="utility",
        objectives_arg="sharpe_ratio_strategy_equity,cagr_fraction_strategy_equity,omega_ratio_strategy_equity",
        weight_pairs=["sharpe_ratio_strategy_equity=5", "cagr_fraction_strategy_equity=1", "omega_ratio_strategy_equity=1"],
    )
    assert result.candidate.path.stem == "balanced"
    assert "sharpe_ratio_strategy_equity" in result.objective_values
    assert result.objective_values["sharpe_ratio_strategy_equity"] == pytest.approx(1.4)


def test_select_candidate_accepts_non_scoring_fill_metric_from_suite_metrics(tmp_path: Path):
    pareto_dir = tmp_path / "run" / "pareto"
    pareto_dir.mkdir(parents=True)
    _write_fill_suite_candidate(
        pareto_dir,
        "low_p95_gap",
        adg_fraction=0.01,
        p95_gap=12.0,
        p99_gap=80.0,
    )
    _write_fill_suite_candidate(
        pareto_dir,
        "high_p95_gap",
        adg_fraction=0.01,
        p95_gap=48.0,
        p99_gap=80.0,
    )

    _pareto_dir, candidates, specs = load_candidates(pareto_dir)
    result = select_candidate(
        candidates,
        specs,
        method="ideal",
        objectives_arg="cagr_fraction_strategy_equity,pain_index_fraction_strategy_equity",
    )

    assert result.candidate.path.stem == "low_p95_gap"
    assert result.objective_values["pain_index_fraction_strategy_equity"] == pytest.approx(12.0)


def test_run_from_args_formats_goal_for_non_scoring_metric(
    sample_pareto_dir: Path, capsys, monkeypatch
):
    monkeypatch.setenv("COLUMNS", "160")
    for entry_path, sharpe in {
        "a_extreme.json": 0.2,
        "b_extreme.json": 0.3,
        "c_extreme.json": 0.4,
        "balanced.json": 1.4,
    }.items():
        path = sample_pareto_dir / entry_path
        payload = json.loads(path.read_text())
        payload["metrics"]["stats"]["sharpe_ratio_strategy_equity"] = _metric_stats(sharpe)
        path.write_text(json.dumps(payload, indent=2))

    args = argparse.Namespace(
        path=str(sample_pareto_dir),
        method="utility",
        limit_entries=[],
        limits_payload=None,
        objectives="sharpe_ratio_strategy_equity,cagr_fraction_strategy_equity,omega_ratio_strategy_equity",
        weight=["sharpe_ratio_strategy_equity=5", "cagr_fraction_strategy_equity=1", "omega_ratio_strategy_equity=1"],
        target=None,
        priority=None,
        show_top=1,
        json_output=False,
    )
    result = run_from_args(args)
    captured = capsys.readouterr().out
    metric = "sharpe_ratio_strategy_equity"
    row = next(line for line in captured.splitlines() if line.startswith(f"| ↑ {metric} "))
    selected, best, worst, utility, weight = [float(cell) for cell in row.split("|")[2:-1]]
    assert selected == best == 1.4
    assert worst < best
    assert utility == result.details["selected_utilities"][metric] == 1.0
    assert weight == pytest.approx(5 / 7, abs=1e-6)


def test_run_from_args_show_top_one_omits_alternatives(sample_pareto_dir: Path, capsys):
    args = build_parser().parse_args([str(sample_pareto_dir), "--show-top", "1"])
    run_from_args(args)
    captured = capsys.readouterr().out

    assert "Front best" in captured
    assert "#2" not in captured
    assert "a_extreme.json" not in captured


def test_build_parser_accepts_short_objectives_alias():
    parser = build_parser()
    args = parser.parse_args(["-o", "cagr_fraction_strategy_equity,omega_ratio_strategy_equity"])
    assert args.objectives == "cagr_fraction_strategy_equity,omega_ratio_strategy_equity"


def test_scenario_selected_metrics_ignore_unrelated_undefined_quantity(tmp_path):
    cagr = "cagr_fraction_strategy_equity"
    short = "short_net_profit_contribution_fraction"
    payload = {
        "optimize": {"scoring": [cagr]},
        "metrics": {"definition_version": 2, "objectives": {cagr: 0.4}},
        "suite_metrics": {
            "definition_version": 2,
            "scenario_labels": ["base"],
            "metrics": {
                cagr: {
                    "aggregated": 0.4,
                    "stats": {"mean": 0.4},
                    "scenarios": {"base": 0.4},
                },
                short: {
                    "aggregated": None,
                    "metric_status": {"aggregated": {"status": "undefined"}},
                    "stats": {
                        "mean": None,
                        "metric_status": {"mean": {"status": "undefined"}},
                    },
                    "scenarios": {
                        "base": None,
                        "metric_status": {
                            "base": {
                                "status": "undefined",
                                "reason": "no positive combined profit",
                            }
                        },
                    },
                },
            },
        },
    }
    (tmp_path / "candidate.json").write_text(json.dumps(payload))
    _, candidates, specs = load_candidates(tmp_path)
    projected = project_candidates_to_scenario(candidates, specs, "base")
    assert projected[0].objectives == {cagr: 0.4}
    assert projected[0].aggregated_values[short] is None
    assert (
        projected[0].aggregated_values["metric_status"][short]["status"] == "undefined"
    )
    kept, _ = filter_candidates(
        candidates, limits_payload=None, limit_entries=[f"{cagr}>0.1 scenario=base"]
    )
    assert len(kept) == 1
    with pytest.raises(ValueError, match="unavailable"):
        filter_candidates(
            candidates,
            limits_payload=None,
            limit_entries=[f"{short}>0.1 scenario=base"],
        )


def test_changed_candidate_bytes_cannot_be_exported(sample_pareto_dir, tmp_path):
    _, candidates, _ = load_candidates(sample_pareto_dir)
    candidate = candidates[0]
    candidate.path.write_bytes(candidate.path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed after loading"):
        pareto_explorer._stage_selected(candidate, tmp_path / "selected.json")
    assert not list(tmp_path.glob(".pareto-selected-*"))


def test_scenario_selection_record_replaces_original_objective_basis(scenario_pareto_dir, capsys):
    metric = "cagr_fraction_strategy_equity"
    for path in scenario_pareto_dir.glob("*.json"):
        candidate = json.loads(path.read_text())
        candidate["optimize"]["scoring"] = [{"metric": metric, "goal": "max", "scenario": "bull"}]
        path.write_text(json.dumps(candidate))

    run_from_args(build_parser().parse_args([str(scenario_pareto_dir), "--scenario", "bear", "--json"]))
    payload = json.loads(capsys.readouterr().out)
    assert payload["objectives"] == [
        {"key": metric, "metric": metric, "goal": "max", "scenario": "bear"}
    ]
    assert payload["selected"]["objectives"][metric] == pytest.approx(0.9)
