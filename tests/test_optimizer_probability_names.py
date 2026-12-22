"""Owned optimizer quantities retain pymoo's external probability gates."""

from copy import deepcopy

import numpy as np
import pytest

from cli_utils import build_command_parser
from config import get_template_config, prepare_config
from config.authoring import compact_config, resolved_config
from config.field_registry import get_field_registry
from released_v8_fixtures import released_v8_policy
from config_utils import add_config_arguments
from optimization.backends import pymoo_backend
from optimization.bounds import Bound
from tools.clean_config import cleanup_config
from tools.migrate_config_v9 import migrate


RENAMES = [
    ("crossover_eta", "crossover_distribution_index", 31.5),
    ("crossover_prob_var", "crossover_probability_per_variable", 0.375),
    ("mutation_eta", "mutation_distribution_index", 12.75),
    ("mutation_prob", "mutation_probability", 0.125),
    ("mutation_prob_per_variable", "mutation_probability_per_variable", 0.625),
]


def source():
    config = get_template_config()
    config["optimize"]["bounds"] = {}
    return config


@pytest.mark.parametrize("old,new,value", RENAMES)
@pytest.mark.parametrize("channel", ["root", "fixed", "scenario"])
def test_old_optimizer_probability_spellings_are_rejected_without_conversion(old, new, value, channel):
    config = source()
    path = f"optimize.pymoo.shared.{old}"
    if channel == "root":
        config["optimize"]["pymoo"]["shared"][old] = value
    elif channel == "fixed":
        config["optimize"]["fixed_runtime_overrides"] = {path: value}
    else:
        config["backtest"]["scenarios"] = [{"label": "invalid", "overrides": {path: value}}]
    before = deepcopy(config)
    with pytest.raises((KeyError, TypeError, ValueError), match=old):
        prepare_config(config, verbose=False)
    assert config == before
    if channel == "root":
        with pytest.raises((KeyError, TypeError, ValueError), match=old):
            migrate(config)
        assert config == before


@pytest.mark.parametrize("old,new,value", RENAMES)
def test_optimizer_probability_values_roundtrip_and_registry_exposes_only_final_name(old, new, value):
    config = source()
    config["optimize"]["pymoo"]["shared"][new] = value
    prepared = prepare_config(config, verbose=False)
    for export in (cleanup_config, compact_config, resolved_config):
        assert prepare_config(export(prepared), verbose=False)["optimize"]["pymoo"]["shared"][new] == value
    path = ("optimize", "pymoo", "shared", new)
    field = get_field_registry().find(path)
    assert field is not None
    assert field.unit == ("distribution index" if new.endswith("_index") else "probability")
    assert get_field_registry().find(("optimize", "pymoo", "shared", old)) is None


@pytest.fixture(scope="module")
def parser():
    result = build_command_parser(prog="optimize", description="", usage="", epilog="")
    add_config_arguments(result, source(), command="optimize", help_all=True)
    return result


@pytest.mark.parametrize("old,new,value", RENAMES)
def test_cli_final_probability_paths_work_and_retired_paths_fail(parser, old, new, value):
    name = f"optimize.pymoo.shared.{new}"
    assert float(vars(parser.parse_args([f"--{name}", str(value)]))[name]) == value
    with pytest.raises(SystemExit) as error:
        parser.parse_args([f"--optimize.pymoo.shared.{old}", str(value)])
    assert error.value.code == 2


@pytest.mark.parametrize("flag", ["--optimize.pymoo.shared.mutation_prob_var", "--optimize_pymoo_shared_mutation_prob_var", "--optimize_pymoo_shared_mutation_prob"])
def test_retired_full_mutation_flag_aliases_are_not_preserved(parser, flag):
    with pytest.raises(SystemExit) as error:
        parser.parse_args([flag, "0.125"])
    assert error.value.code == 2


def test_explicit_mutation_short_alias_keeps_its_numeric_meaning(parser):
    assert float(vars(parser.parse_args(["-psmpv", "0.125"]))["optimize.pymoo.shared.mutation_probability"]) == 0.125


@pytest.mark.parametrize("n_params", [1, 2, 5])
@pytest.mark.parametrize("automatic", [False, True])
def test_owned_names_reach_real_pymoo_operators_with_exact_kwargs(monkeypatch, n_params, automatic):
    config = source()
    shared = config["optimize"]["pymoo"]["shared"]
    shared.update({new: value for old, new, value in RENAMES})
    if automatic:
        shared.update(mutation_probability="auto", mutation_probability_per_variable="auto")
    captured = {}
    for name in ("SBX", "PM"):
        original = getattr(pymoo_backend, name)
        def create(_original=original, _name=name, **kwargs):
            captured[_name] = kwargs
            return _original(**kwargs)
        monkeypatch.setattr(pymoo_backend, name, create)
    algorithm = pymoo_backend._build_algorithm(
        config=config, sampling=np.zeros((4, n_params)),
        bounds=[Bound(0.0, 1.0)] * n_params, sig_digits=3,
        population_plan={"algorithm_name": "nsga2", "requested_population_size": 4, "actual_population_size": 4},
    )
    assert algorithm is not None
    assert captured["SBX"] == {"prob_var": 0.375, "eta": 31.5}
    assert captured["PM"] == {
        "prob": 0.9 if automatic else 0.125,
        "prob_var": min(0.5, 1.0 / n_params) if automatic else 0.625,
        "eta": 12.75,
    }


def _build(bounds, algorithm_name="nsga2", sig_digits=3, **shared):
    config = source()
    config["optimize"]["pymoo"]["shared"].update(shared)
    config["optimize"]["pymoo"]["algorithm"] = algorithm_name
    config["optimize"]["population_size"] = 12
    plan = pymoo_backend._resolve_pymoo_population_plan(config, n_obj=3)
    return pymoo_backend._build_algorithm(
        config=config, sampling=np.zeros((12, len(bounds))), bounds=bounds, sig_digits=sig_digits,
        population_plan=plan,
    )


def _mutation_gates(algorithm):
    mutation = algorithm.mating.mutation
    return mutation.prob.value, mutation.prob_var.value


FIXED_BOUNDS = [
    Bound(0.3, 0.3),
    Bound(0.0, 0.0),
    Bound(2.0, 2.0, 1.0),
    # A nonzero width can still collapse to one value once rounded and clamped.
    Bound(1.0001, 1.0002),
    Bound(1.0, 1.4, 1.0),
]


@pytest.mark.parametrize("algorithm_name", ["nsga2", "nsga3"])
@pytest.mark.parametrize("n_fixed", [0, 24, 100])
def test_automatic_mutation_rate_ignores_fixed_parameters(algorithm_name, n_fixed):
    fixed = [FIXED_BOUNDS[i % len(FIXED_BOUNDS)] for i in range(n_fixed)]
    variable = [Bound(0.0, 1.0)] * 10 + [Bound(0.0, 1.0, 1.0)] * 5
    algorithm = _build(fixed[::2] + variable + fixed[1::2], algorithm_name)
    assert _mutation_gates(algorithm) == (0.9, pytest.approx(1 / 15))


@pytest.mark.parametrize("n_variable,expected", [(0, 0.5), (1, 0.5), (2, 0.5), (3, 1 / 3)])
def test_automatic_mutation_rate_handles_few_variable_parameters(n_variable, expected):
    algorithm = _build([Bound(0.3, 0.3)] * 4 + [Bound(0.0, 1.0)] * n_variable)
    assert _mutation_gates(algorithm) == (0.9, pytest.approx(expected))


@pytest.mark.parametrize("shared,expected", [
    ({"mutation_probability": 0.25, "mutation_probability_per_variable": "auto"}, (0.25, 0.1)),
    ({"mutation_probability": "auto", "mutation_probability_per_variable": 0.25}, (0.9, 0.25)),
    ({"mutation_probability": 0.0, "mutation_probability_per_variable": 0.0}, (0.0, 0.0)),
    ({"mutation_probability": 1.0, "mutation_probability_per_variable": 1.0}, (1.0, 1.0)),
])
def test_explicit_mutation_gates_are_respected_independently(shared, expected):
    algorithm = _build([Bound(0.3, 0.3)] * 20 + [Bound(0.0, 1.0)] * 10, **shared)
    assert _mutation_gates(algorithm) == pytest.approx(expected)


def test_automatic_mutation_uses_pymoo_gate_and_excludes_fixed_bounds():
    from pymoo.core.population import Population
    from pymoo.core.problem import Problem

    bounds = [Bound(0.3, 0.3)] * 24 + [Bound(0.0, 1.0)] * 15
    problem = Problem(
        n_var=len(bounds), n_obj=1,
        xl=np.array([b.low for b in bounds]), xu=np.array([b.high for b in bounds]),
    )
    before = np.tile([0.3] * 24 + [0.5] * 15, (4000, 1))
    after = _build(bounds).mating.mutation.do(
        problem, Population.new("X", before.copy()), random_state=np.random.default_rng(7)
    ).get("X")
    changed = after != before
    assert not changed[:, :24].any()
    assert changed.sum(axis=1).mean() == pytest.approx(0.9, abs=0.08)
    assert (~changed.any(axis=1)).mean() == pytest.approx(0.1 + 0.9 * (14 / 15) ** 15, abs=0.04)


@pytest.mark.parametrize("retired_mutation", [False, True])
def test_released_v8_optimizer_values_and_report_targets_remain_exact(retired_mutation):
    config = released_v8_policy()
    shared = config["optimize"]["pymoo"]["shared"]
    shared.update({old: value for old, new, value in RENAMES})
    if retired_mutation:
        shared["mutation_prob_var"] = shared.pop("mutation_prob")
    before = deepcopy(config)
    result = migrate(config, memory_span_minutes=123.5)
    assert config == before
    output = result.config["optimize"]["pymoo"]["shared"]
    for old, new, value in RENAMES:
        assert output[new] == value
        target = f"optimize.pymoo.shared.{new}"
        assert any(isinstance(row["new"], dict) and (target in row["new"] or new in row["new"]) for row in result.changes)
    assert not ({old for old, new, value in RENAMES} & output.keys())


@pytest.mark.parametrize("name", ["crossover_probability_per_variable", "mutation_probability", "mutation_probability_per_variable"])
@pytest.mark.parametrize("value", [0.0, 1.0])
def test_probability_endpoint_domains_are_unchanged(name, value):
    config = source()
    config["optimize"]["pymoo"]["shared"][name] = value
    assert prepare_config(config, verbose=False)["optimize"]["pymoo"]["shared"][name] == value


@pytest.mark.parametrize("name", ["mutation_probability", "mutation_probability_per_variable"])
@pytest.mark.parametrize("value", ["auto", " AUTO "])
def test_mutation_auto_sentinel_normalization_is_unchanged(name, value):
    config = source()
    config["optimize"]["pymoo"]["shared"][name] = value
    assert prepare_config(config, verbose=False)["optimize"]["pymoo"]["shared"][name] == "auto"


def test_cli_help_describes_the_resolved_automatic_mutation_probability(parser):
    action = next(
        action for action in parser._actions
        if "--optimize.pymoo.shared.mutation_probability" in action.option_strings
    )

    automatic = pymoo_backend._resolve_mutation_probability({"mutation_probability": "auto"})
    assert f"auto for {automatic}," in action.help
    assert "n_params" not in action.help
