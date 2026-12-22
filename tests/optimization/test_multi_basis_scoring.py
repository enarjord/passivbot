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
    expected = (0.5 - 0.3) / 0.5 * 1e6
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
    expected = (0.5 - 0.4) / 0.5 * 1e6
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
    assert penalty == pytest.approx(0.3 / 0.2 * 1e6)
    assert fitness == pytest.approx((0.3 / 0.2 * 1e6,) * 3)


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
    expected = (0.7 - 0.6) / 0.7 * 1e6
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
    expected = (0.5 - 0.4) / 0.5 * 1e6
    assert penalty == pytest.approx(expected)
    assert scores[:2] == pytest.approx((expected, expected))
    no_limit_scores, no_penalty = calc_score_vector(specs, flat, default_scoring_weights(), [])
    assert no_penalty == 0.0
    assert math.isclose(no_limit_scores[0], to_engine_value(specs[0], 0.3))
    assert math.isclose(no_limit_scores[1], to_engine_value(specs[1], 0.2))


# --- named-scenario objectives outside suite mode ---------------------------------------

NAMED_SCENARIO_SCORINGS = {
    "single": [{"metric": CAGR, "goal": "max", "scenario": "missing"}],
    "repeated": [
        {"metric": CAGR, "goal": "max", "reducer": "mean"},
        {"metric": CAGR, "goal": "max", "scenario": "missing"},
    ],
}


@pytest.mark.parametrize("scoring", NAMED_SCENARIO_SCORINGS.values(), ids=NAMED_SCENARIO_SCORINGS)
def test_non_suite_evaluator_rejects_named_scenario_objective_before_replay(scoring):
    base = make_evaluator(scoring)
    with pytest.raises(ValueError, match="requires suite mode.*'missing'"):
        base.evaluate([0.5], [])


@pytest.mark.parametrize("scoring", NAMED_SCENARIO_SCORINGS.values(), ids=NAMED_SCENARIO_SCORINGS)
def test_non_suite_canonical_scorer_rejects_named_scenario_objective(scoring):
    with pytest.raises(ValueError, match="requires suite mode.*'missing'"):
        CanonicalResultScorer(make_evaluator(scoring))


@pytest.mark.parametrize("scoring", NAMED_SCENARIO_SCORINGS.values(), ids=NAMED_SCENARIO_SCORINGS)
def test_optimizer_entrypoint_rejects_named_scenario_objective_without_suite(scoring):
    from optimize import _validate_optimizer_objective_suite_mode

    config = {"optimize": {"scoring": scoring}}
    with pytest.raises(ValueError, match="requires suite mode"):
        _validate_optimizer_objective_suite_mode(config, suite_enabled=False)
    with pytest.raises(ValueError, match="not present in backtest.scenarios"):
        _validate_optimizer_objective_suite_mode(
            config, suite_enabled=True, scenario_labels=["bull", "bear"]
        )
    _validate_optimizer_objective_suite_mode(
        config, suite_enabled=True, scenario_labels=["missing"]
    )


def test_suite_evaluator_still_wraps_base_with_named_scenario_objectives():
    # SuiteEvaluator wraps a base Evaluator constructed from the same config.
    base = make_evaluator(NAMED_SCENARIO_SCORINGS["repeated"])
    suite = make_suite(base, labels=("missing", "other"))
    scorer = CanonicalResultScorer(suite)
    payload = scorer.score(
        [1.0],
        {
            "missing": {"venue": source({CAGR: 0.6})},
            "other": {"venue": source({CAGR: 0.2})},
        },
    )
    assert payload["metrics"]["objectives"][f"{CAGR}@missing"] == pytest.approx(0.6)
    assert payload["metrics"]["objectives"][f"{CAGR}.mean"] == pytest.approx(0.4)


# --- penalize_if: auto follows the authored scoring goal ---------------------------------

OPPOSING = [
    {"metric": CAGR, "goal": "max", "reducer": "mean"},
    {"metric": CAGR, "goal": "min", "reducer": "min"},
]


def _auto(**basis):
    return {"metric": CAGR, "penalize_if": "auto", "value": 0.1, **basis}


def test_auto_limit_follows_goal_of_exact_basis_objective():
    base = make_evaluator(OPPOSING, [_auto(reducer="min"), _auto(reducer="mean")])
    assert [check["mode"] for check in base.limit_checks] == ["greater_than", "less_than"]
    assert [check["objective_indexes"] for check in base.limit_checks] == [[1], [0]]


def test_auto_limit_with_conflicting_goals_requires_explicit_direction():
    with pytest.raises(ValueError, match="conflicting goals"):
        make_evaluator(OPPOSING, [_auto(reducer="max")])


def test_auto_limit_without_exact_basis_uses_shared_goal():
    scoring = [
        {"metric": CAGR, "goal": "min", "reducer": "mean"},
        {"metric": CAGR, "goal": "min", "reducer": "min"},
    ]
    base = make_evaluator(scoring, [_auto(reducer="max")])
    assert base.limit_checks[0]["mode"] == "greater_than"


def test_auto_limit_on_unscored_metric_uses_catalog_direction():
    base = make_evaluator(OPPOSING, [{"metric": OMEGA, "penalize_if": "auto", "value": 1.5}])
    assert base.limit_checks[0]["mode"] == "less_than"
    with pytest.raises(ValueError, match="explicit penalty direction"):
        make_evaluator(OPPOSING, [{"metric": DRAWDOWN, "penalize_if": "auto", "value": 0.5}])


def test_auto_limit_follows_single_custom_goal():
    base = make_evaluator([{"metric": CAGR, "goal": "min"}], [_auto()])
    assert base.limit_checks[0]["mode"] == "greater_than"


def test_suite_auto_limit_follows_scenario_objective_goal():
    scoring = [
        {"metric": CAGR, "goal": "min", "scenario": "bull"},
        {"metric": CAGR, "goal": "max", "scenario": None, "reducer": "mean"},
    ]
    # The provisional base build must not reject a limit that the suite resolves exactly.
    base = make_evaluator(scoring, [_auto(scenario="bull")], suite_enabled=True)
    suite = make_suite(base)
    assert base.limit_checks[0]["mode"] == "greater_than"
    assert base.limit_checks[0]["objective_indexes"] == [0]
    assert suite.base is base


def test_expand_limit_checks_keeps_catalog_auto_without_goals():
    checks = expand_limit_checks(
        normalize_limit_entries([_auto(reducer="min")]),
        default_scoring_weights(),
        penalty_weight=1.0,
        objective_bases=[(CAGR, None, "mean"), (CAGR, None, "min")],
    )
    assert checks[0]["mode"] == "less_than"


def test_iterative_backtester_auto_limit_follows_scoring_goals():
    from tools.iterative_backtester import build_limit_checks, objective_bases
    from config.scoring import objective_index_map

    specs = normalize_scoring_entries(OPPOSING)[0]
    args = (
        default_scoring_weights(),
        objective_index_map(specs),
        objective_bases(specs),
        [spec.goal for spec in specs],
    )
    checks = build_limit_checks([_auto(reducer="min")], *args)
    assert checks[0]["mode"] == "greater_than"
    with pytest.raises(ValueError, match="conflicting goals"):
        build_limit_checks([_auto(reducer="max")], *args)


# --- iterative backtester: feasibility first ---------------------------------------------


def _run(index, objectives, modifier, specs):
    from tools.iterative_backtester import RunSummary

    return RunSummary(
        index=index,
        timestamp=0.0,
        score_vector=tuple(
            modifier if modifier and idx == 1 else to_engine_value(spec, value)
            for idx, (spec, value) in enumerate(zip(specs, objectives))
        ),
        modifier=modifier,
        combined_analysis={},
        analyses_per_exchange={},
        scoring_metrics={},
        limit_metrics=[],
        results_path=None,
        config_hash=str(index),
        objective_vector=tuple(objectives),
    )


def test_iterative_backtester_ranks_feasible_run_before_better_infeasible_run(tmp_path):
    from tools.iterative_backtester import IterativeBacktestSession

    specs = normalize_scoring_entries(MULTI_REDUCER[:2])[0]
    session = IterativeBacktestSession(tmp_path / "cfg.json", None, False)
    session.scoring_specs = specs
    session.scoring_keys = [f"{CAGR}.mean", f"{CAGR}.min"]
    # The limit targets CAGR.min only; the infeasible run wins CAGR.mean.
    feasible = _run(1, (0.3, 0.2), 0.0, specs)
    infeasible = _run(2, (0.9, 0.05), 5.0, specs)
    for run in (feasible, infeasible):
        session.history.append(run)
        session._update_best_run(run)
        session._update_pareto_front()
    assert session.best_run_index == 0
    assert session.pareto_front_indices == [1]
    assert session._run_dominates(feasible, infeasible)
    assert not session._run_dominates(infeasible, feasible)

    better = _run(3, (0.4, 0.25), 0.0, specs)
    session.history.append(better)
    session._update_best_run(better)
    session._update_pareto_front()
    assert session.best_run_index == 2
    assert session.pareto_front_indices == [3]


# --- the provisional limit build uses the configured suite reducer ----------------------


def _real_suite_config(scoring, limits, reducer_cfg):
    from copy import deepcopy

    from config import prepare_config
    from config_utils import get_template_config

    cfg = deepcopy(get_template_config())
    cfg["optimize"]["scoring"] = scoring
    cfg["optimize"]["limits"] = limits
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["suite_enabled"] = True
    cfg["backtest"]["reducer"] = reducer_cfg
    return cfg


@pytest.mark.parametrize(
    "scoring, objective_index",
    [
        (
            [
                {"metric": CAGR, "goal": "min", "reducer": "min"},
                {"metric": CAGR, "goal": "max", "reducer": "max"},
            ],
            0,
        ),
        (
            [
                {"metric": CAGR, "goal": "max", "scenario": "bull"},
                {"metric": CAGR, "goal": "min", "reducer": "min"},
            ],
            1,
        ),
    ],
)
def test_real_suite_evaluator_resolves_auto_limit_with_suite_reducer(scoring, objective_index):
    cfg = _real_suite_config(scoring, [_auto()], {"default": "min"})
    # Without the suite reducer the limit would resolve to mean and match neither goal.
    base = Evaluator({}, {}, {}, cfg)
    expected = {
        "mode": "greater_than",
        "reducer": "min",
        "scenario": None,
        "objective_indexes": [objective_index],
    }
    assert {key: base.limit_checks[0][key] for key in expected} == expected
    suite = make_suite(base, reducer_cfg=cfg["backtest"]["reducer"])
    assert suite.base is base
    assert {key: base.limit_checks[0][key] for key in expected} == expected
