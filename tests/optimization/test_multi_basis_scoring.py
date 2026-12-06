"""Optimizer scoring with one metric scored from several bases."""

from types import SimpleNamespace
import json
import math

import pytest

from config.limits import normalize_limit_entries
from config.scoring import (
    ObjectiveBasis,
    default_scoring_weights,
    normalize_scoring_entries,
    to_engine_value,
)
from limit_utils import expand_limit_checks
from metrics_schema import build_scenario_metrics, encode_metric_values
from optimize import (
    Evaluator,
    ResultRecorder,
    SuiteEvaluator,
    _validate_resolved_objective_bases,
)
from optimization.native_results import CanonicalResultScorer
from suite_runner import ScenarioResult, SuiteScenario

CAGR = "cagr_fraction_strategy_equity"
OMEGA = "omega_ratio_strategy_equity"
DRAWDOWN = "drawdown_max_fraction_strategy_equity"


def make_evaluator(scoring, limits=(), *, suite_enabled=False, objective_scenario=None):
    result = Evaluator.__new__(Evaluator)
    result._attachments = {}
    result.shared_array_manager = None
    result.scoring_specs = normalize_scoring_entries(scoring)[0]
    result.scoring_weights = default_scoring_weights()
    result.config = {
        "backtest": {"suite_enabled": suite_enabled},
        "optimize": {
            "scoring": [spec.to_config() for spec in result.scoring_specs],
            "limits": normalize_limit_entries(list(limits)),
            "objective_scenario": objective_scenario,
        },
    }
    result.exchanges = ["one", "two"]
    result.build_limit_checks()
    return result


def make_suite(base, labels=("bull", "bear"), reducer_cfg=None):
    contexts = [
        SimpleNamespace(label=label, exchanges=["venue"], config={"backtest": {}})
        for label in labels
    ]
    return SuiteEvaluator(base, contexts, reducer_cfg or {"default": "mean"})


def source(values):
    return {
        "metric_metadata": {"definition_version": 2},
        "liquidated": False,
        **encode_metric_values(values),
    }


def scenario(label, values):
    return ScenarioResult(
        scenario=SuiteScenario(label, None, None, None, None),
        per_exchange={},
        metrics=build_scenario_metrics({"venue": source(values)}, required_metrics=values),
        elapsed_seconds=0.0,
        output_path=None,
    )


MULTI_REDUCER = [
    {"metric": CAGR, "goal": "max", "reducer": "mean"},
    {"metric": CAGR, "goal": "max", "reducer": "min"},
    {"metric": OMEGA, "goal": "max"},
]


def test_multi_exchange_evaluator_keeps_distinct_raw_objectives():
    base = make_evaluator(MULTI_REDUCER)
    flat = {f"{CAGR}_mean": 0.3, f"{CAGR}_min": 0.1, f"{OMEGA}_mean": 2.0}
    fitness, penalty, raw = base.calc_fitness(flat, return_raw_objectives=True)
    assert raw == {f"{CAGR}.mean": 0.3, f"{CAGR}.min": 0.1, OMEGA: 2.0}
    specs = base.scoring_specs
    assert fitness == (
        to_engine_value(specs[0], 0.3),
        to_engine_value(specs[1], 0.1),
        to_engine_value(specs[2], 2.0),
    )
    assert fitness[0] != fitness[1]
    assert penalty == 0.0


def test_multi_exchange_evaluator_requests_each_reducer_across_exchanges():
    from optimization.candidate_scoring import _requested_metric_reducers

    base = make_evaluator(MULTI_REDUCER)
    requested = _requested_metric_reducers(base.scoring_specs, base.limit_checks)
    assert requested[CAGR] == {"mean", "min"}
    analyses = {
        "one": source({CAGR: 0.4, OMEGA: 1.0}),
        "two": source({CAGR: 0.2, OMEGA: 3.0}),
    }
    scenario_metrics = build_scenario_metrics(
        analyses, required_metrics=[CAGR, OMEGA], reducers=requested
    )
    from metrics_schema import flatten_metric_stats

    _fitness, _penalty, raw = base.calc_fitness(
        flatten_metric_stats(scenario_metrics["stats"]), return_raw_objectives=True
    )
    assert raw[f"{CAGR}.mean"] == pytest.approx(0.3)
    assert raw[f"{CAGR}.min"] == pytest.approx(0.2)


def test_missing_metric_error_names_the_reducer_key():
    base = make_evaluator(MULTI_REDUCER)
    from metrics_schema import MetricAggregationError

    with pytest.raises(MetricAggregationError, match=f"expected {CAGR}_min"):
        base.calc_fitness({f"{CAGR}_mean": 0.3, f"{OMEGA}_mean": 2.0})


def test_limit_penalty_is_counted_once_across_targeted_objectives():
    limit = {"metric": CAGR, "penalize_if": "less_than", "value": 0.5}
    base = make_evaluator(MULTI_REDUCER, [limit])
    check = base.limit_checks[0]
    # The limit resolves to the mean reducer and matches that objective exactly.
    assert check["objective_indexes"] == [0]
    flat = {f"{CAGR}_mean": 0.3, f"{CAGR}_min": 0.1, f"{OMEGA}_mean": 2.0}
    fitness, penalty = base.calc_fitness(flat)
    expected = (0.5 - 0.3) * 1e6
    assert penalty == pytest.approx(expected)
    assert fitness[0] == pytest.approx(expected)
    assert fitness[1] == to_engine_value(base.scoring_specs[1], 0.1)


def test_limit_without_exact_basis_targets_every_objective_once():
    limit = {"metric": CAGR, "penalize_if": "less_than", "value": 0.5, "reducer": "max"}
    base = make_evaluator(MULTI_REDUCER, [limit])
    assert base.limit_checks[0]["objective_indexes"] == [0, 1]
    flat = {
        f"{CAGR}_mean": 0.3,
        f"{CAGR}_min": 0.1,
        f"{CAGR}_max": 0.4,
        f"{OMEGA}_mean": 2.0,
    }
    fitness, penalty = base.calc_fitness(flat)
    expected = (0.5 - 0.4) * 1e6
    # One violated check counts once, not once per targeted objective.
    assert penalty == pytest.approx(expected)
    assert fitness[0] == pytest.approx(expected)
    assert fitness[1] == pytest.approx(expected)
    assert fitness[2] == to_engine_value(base.scoring_specs[2], 2.0)


def test_limit_on_unscored_metric_stays_global():
    limit = {"metric": DRAWDOWN, "penalize_if": "greater_than", "value": 0.2}
    base = make_evaluator(MULTI_REDUCER, [limit])
    assert base.limit_checks[0]["objective_indexes"] == []
    flat = {
        f"{CAGR}_mean": 0.3,
        f"{CAGR}_min": 0.1,
        f"{OMEGA}_mean": 2.0,
        f"{DRAWDOWN}_mean": 0.5,
    }
    fitness, penalty = base.calc_fitness(flat)
    assert penalty == pytest.approx(0.3 * 1e6)
    assert fitness == pytest.approx((0.3 * 1e6,) * 3)


def test_expand_limit_checks_prefers_exact_scenario_basis():
    checks = expand_limit_checks(
        normalize_limit_entries(
            [{"metric": CAGR, "penalize_if": "less_than", "value": 0.0, "scenario": "bear"}]
        ),
        {},
        penalty_weight=1.0,
        objective_index_map={CAGR: [0, 1]},
        objective_bases=[(CAGR, "bull", None), (CAGR, "bear", None)],
    )
    assert checks[0]["objective_indexes"] == [1]


def test_resolved_basis_collisions_are_rejected():
    specs = normalize_scoring_entries(
        [
            {"metric": CAGR, "goal": "max", "scenario": "bull"},
            {"metric": CAGR, "goal": "max", "scenario": "bear"},
        ]
    )[0]
    with pytest.raises(ValueError, match="both resolve"):
        _validate_resolved_objective_bases(
            specs,
            [ObjectiveBasis(None, "mean"), ObjectiveBasis(None, "mean")],
        )
    # Outside suite mode named scenarios have no meaning, so both collapse to one basis.
    with pytest.raises(ValueError, match="both resolve"):
        _validate_resolved_objective_bases(
            specs,
            Evaluator._default_objective_bases(SimpleNamespace(scoring_specs=specs)),
        )


def test_suite_evaluator_rejects_implicit_basis_collision():
    # reducer=mean with an inherited scenario and an explicit null scenario differ as authored
    # specs only in scenario selection; normalization already rejects the shared identity.
    with pytest.raises(ValueError, match="same basis"):
        normalize_scoring_entries(
            [
                {"metric": CAGR, "goal": "max", "reducer": "mean"},
                {"metric": CAGR, "goal": "max", "reducer": "mean", "scenario": None},
            ]
        )


def test_suite_evaluator_resolves_distinct_scenario_bases():
    base = make_evaluator(
        [
            {"metric": CAGR, "goal": "max", "scenario": "bull"},
            {"metric": CAGR, "goal": "max", "scenario": "bear"},
        ],
        suite_enabled=True,
    )
    suite = make_suite(base)
    assert [basis.scenario for basis in suite.objective_bases] == ["bull", "bear"]


SUITE_SCORING = [
    {"metric": CAGR, "goal": "max", "scenario": None, "reducer": "mean"},
    {"metric": CAGR, "goal": "max", "scenario": None, "reducer": "min"},
    {"metric": CAGR, "goal": "max", "scenario": "bull"},
]


def test_suite_scoring_persists_distinct_raw_objectives_and_scores():
    base = make_evaluator(SUITE_SCORING, suite_enabled=True)
    suite = make_suite(base)
    rows = [scenario("bull", {CAGR: 0.6}), scenario("bear", {CAGR: 0.2})]
    scored = suite.score_scenario_results(rows)
    raw = scored["raw_objectives"]
    assert raw[f"{CAGR}.mean"] == pytest.approx(0.4)
    assert raw[f"{CAGR}.min"] == pytest.approx(0.2)
    assert raw[f"{CAGR}@bull"] == pytest.approx(0.6)
    specs = base.scoring_specs
    assert scored["unpenalized_objectives"] == pytest.approx(
        (
            to_engine_value(specs[0], 0.4),
            to_engine_value(specs[1], 0.2),
            to_engine_value(specs[2], 0.6),
        )
    )
    assert len(set(scored["objectives"])) == 3
    json.dumps(scored, allow_nan=False)


def test_suite_scenario_limit_targets_matching_scenario_objective():
    limit = {"metric": CAGR, "penalize_if": "less_than", "value": 0.7, "scenario": "bull"}
    base = make_evaluator(SUITE_SCORING, [limit], suite_enabled=True)
    suite = make_suite(base)
    assert base.limit_checks[0]["objective_indexes"] == [2]
    rows = [scenario("bull", {CAGR: 0.6}), scenario("bear", {CAGR: 0.2})]
    scored = suite.score_scenario_results(rows)
    expected = (0.7 - 0.6) * 1e6
    assert scored["constraint_violation"] == pytest.approx(expected)
    assert scored["objectives"][2] == pytest.approx(expected)
    assert scored["objectives"][0] == to_engine_value(base.scoring_specs[0], 0.4)


def test_canonical_result_scorer_keys_suite_and_multi_exchange_objectives():
    base = make_evaluator(SUITE_SCORING, suite_enabled=True)
    suite = make_suite(base)
    scorer = CanonicalResultScorer(suite)
    payload = scorer.score(
        [1.0],
        {
            "bull": {"venue": source({CAGR: 0.6})},
            "bear": {"venue": source({CAGR: 0.2})},
        },
    )
    objectives = payload["metrics"]["objectives"]
    assert objectives[f"{CAGR}.mean"] == pytest.approx(0.4)
    assert objectives[f"{CAGR}.min"] == pytest.approx(0.2)
    assert objectives[f"{CAGR}@bull"] == pytest.approx(0.6)

    exchange = make_evaluator(MULTI_REDUCER)
    exchange.exchanges = ["one", "two"]
    payload = CanonicalResultScorer(exchange).score(
        [1.0],
        {
            "base": {
                "one": source({CAGR: 0.4, OMEGA: 1.0}),
                "two": source({CAGR: 0.2, OMEGA: 3.0}),
            }
        },
    )
    metrics = payload["metrics"]
    assert metrics["objectives"][f"{CAGR}.mean"] == pytest.approx(0.3)
    assert metrics["objectives"][f"{CAGR}.min"] == pytest.approx(0.2)
    assert metrics["unpenalized_objectives"] == pytest.approx(
        (
            to_engine_value(exchange.scoring_specs[0], 0.3),
            to_engine_value(exchange.scoring_specs[1], 0.2),
            to_engine_value(exchange.scoring_specs[2], 2.0),
        )
    )


def test_result_recorder_uses_qualified_scoring_keys(tmp_path):
    recorder = ResultRecorder(
        results_dir=str(tmp_path),
        sig_digits=6,
        flush_interval=1,
        scoring_keys=SUITE_SCORING,
        compress=False,
        write_all_results=False,
    )
    assert recorder.scoring_keys == [f"{CAGR}.mean", f"{CAGR}.min", f"{CAGR}@bull"]
    assert recorder.store.scoring_keys == recorder.scoring_keys


def test_single_occurrence_keys_remain_bare():
    base = make_evaluator([{"metric": CAGR, "goal": "max", "reducer": "min"}])
    _fitness, _penalty, raw = base.calc_fitness(
        {f"{CAGR}_min": 0.1}, return_raw_objectives=True
    )
    assert raw == {CAGR: 0.1}
    assert math.isfinite(_fitness[0])


def test_iterative_backtester_scores_reducers_and_counts_limit_once():
    from tools.iterative_backtester import (
        build_limit_checks,
        calc_score_vector,
        combine_analyses,
        objective_bases,
    )
    from config.scoring import objective_index_map
    from metrics_schema import flatten_metric_stats

    specs = normalize_scoring_entries(MULTI_REDUCER)[0]
    checks = build_limit_checks(
        [{"metric": CAGR, "penalize_if": "less_than", "value": 0.5, "reducer": "max"}],
        default_scoring_weights(),
        objective_index_map(specs),
        objective_bases(specs),
    )
    assert checks[0]["objective_indexes"] == [0, 1]
    combined = combine_analyses(
        {
            "one": source({CAGR: 0.4, OMEGA: 1.0}),
            "two": source({CAGR: 0.2, OMEGA: 3.0}),
        },
        objective_specs=specs,
        limit_checks=checks,
    )
    flat = flatten_metric_stats(combined["stats"])
    scores, penalty = calc_score_vector(specs, flat, default_scoring_weights(), checks)
    expected = (0.5 - 0.4) * 1e6
    assert penalty == pytest.approx(expected)
    assert scores[:2] == pytest.approx((expected, expected))
    no_limit_scores, no_penalty = calc_score_vector(specs, flat, default_scoring_weights(), [])
    assert no_penalty == 0.0
    assert math.isclose(no_limit_scores[0], to_engine_value(specs[0], 0.3))
    assert math.isclose(no_limit_scores[1], to_engine_value(specs[1], 0.2))
