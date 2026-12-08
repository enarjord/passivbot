"""
Characterization tests for src/optimize.py

These tests capture the current behavior of optimize.py functions and classes
to enable safe refactoring. They document how the code actually works today.
"""
from config.access import get_optional_config_value
from config.universe import require_side_universe_sources
from config.universe import set_side_universe_sources

import logging
import math
import os
import argparse
import builtins
import json
import logging
import pickle
from multiprocessing.reduction import ForkingPickler
import tempfile
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

import numpy as np
import pytest

import optimize
from passivbot_rust import NoEvaluatedIntervalError
from opt_utils import load_results
from optimize import (
    _apply_config_overrides,
    _analysis_indicates_liquidation,
    _canonicalize_optimizer_individual,
    _clear_candidate_metrics,
    _close_evaluator_for_pool,
    _looks_like_bool_token,
    _normalize_optional_bool_flag,
    _optimizer_exit_code,
    _record_individual_result,
    _register_exchange_data,
    _resolve_cli_limits_override,
    _validate_starting_config_selection_args,
    _set_candidate_metrics,
    _terminate_optimizer_pool,
    _suite_config_implies_suite_mode,
    _format_objectives,
    add_starting_config_selection_options,
    individual_to_config,
    config_to_individual,
    validate_array,
    apply_polish_bounds,
    apply_fine_tune_bounds,
    extract_configs,
    get_starting_configs,
    iter_starting_configs,
    iter_anchored_fine_tune_seed_configs,
    configs_to_individuals,
    configs_to_individuals_streaming,
    ResultRecorder,
    install_anchored_fine_tune_plan,
    preselect_starting_configs,
)
from multiprocessing_utils import ignore_sigint_in_worker
from optimization.bounds import Bound
from config_utils import strip_config_metadata
from optimization.callback import build_pymoo_record_entry
from optimization.config_adapter import extract_bounds_tuple_list_from_config
from optimization.config_adapter import get_optimization_key_paths
from optimization.evaluation_payload import (
    apply_evaluation_payload,
    build_evaluation_payload,
    unpack_evaluation_payload,
)
from optimization.fine_tune_anchors import ANCHOR_GENE_KEY, ANCHOR_PLAN_KEY
from optimization.native_checkpoint import CHECKPOINT_VERSION
from optimization.shape import build_optimization_shape
from optimization.warmup import build_optimizer_max_config
from optimize_suite import ScenarioEvalContext
from config import CONFIG_SCHEMA_VERSION, load_prepared_config, prepare_config
from config.parse import load_raw_config
from config.schema import get_expanded_config_prototype


def _core_analysis(values, **metadata):
    """A current native result fixture; quantities are supplied by each test."""
    return {
        **values,
        "metric_metadata": {"definition_version": 2, **metadata},
        "liquidated": False,
    }


def _bounds_from_flat(values, strategy_kind="trailing_martingale"):
    """Build canonical fixture bounds from the optimizer's internal key names."""
    from config.optimize_bounds import set_flat_optimize_bound

    bounds = {}
    for key, value in values.items():
        set_flat_optimize_bound(bounds, strategy_kind, key, value)
    return bounds


def _flat_bounds(config):
    from config.optimize_bounds import flatten_optimize_bounds

    return flatten_optimize_bounds(
        config["optimize"]["bounds"],
        strategy_kind=get_optional_config_value(config, 'bot.portfolio.strategy_kind', "trailing_martingale"),
    )


def _toy_optimize_bounds(*keys):
    return {"bounds": _bounds_from_flat({key: [0.0, 1000.0] for key in keys})}


def _ema_anchor_optimizer_config():
    bounds = {
        side: {
            "entry_cooldown": {"base_duration_minutes": [0.0, 10.0]},
            "strategy": {"ema_anchor": {"entry_qty_exposure_coefficient": [0.0, 1.0]}},
        }
        for side in ("long", "short")
    }
    sides = {
        side: {
            "enabled": True,
            "risk": {
                "max_positions": positions,
                "hsl": {"enabled": False},
                "unstuck": {"enabled": False},
            },
            "entry_cooldown": {"base_duration_minutes": 1.0},
            "strategy": {"ema_anchor": {"entry_qty_exposure_coefficient": 0.5}},
        }
        for side, positions in (("long", 2), ("short", 1))
    }
    return prepare_config(
        {
            "config_version": CONFIG_SCHEMA_VERSION,
            "bot": {
                "portfolio": {"strategy_kind": "ema_anchor"},
                **sides,
            },
            "optimize": {"bounds": bounds, "enable_overrides": ["mirror_short_from_long"]},
        },
        verbose=False,
    )


def _independent_close_fixture():
    from config_utils import clean_config
    config = load_prepared_config("configs/examples/default_trailing_martingale_long.json", verbose=False)
    source = clean_config(config)
    common = source["optimize"]["bounds"]["global"]["strategy"]["trailing_martingale"].pop("close")
    for side in ("long", "short"):
        source["bot"][side].setdefault("strategy", {}).setdefault("trailing_martingale", {})["close"] = deepcopy(config["bot"][side]["strategy"]["trailing_martingale"]["close"])
        source["optimize"]["bounds"].setdefault(side, {}).setdefault("strategy", {}).setdefault("trailing_martingale", {})["close"] = deepcopy(common)
    return source


def _shape_indices_with_native_ids(config, shape):
    from config.inherited_bounds import get_bound_plan
    result = {key: index for index, (key, _path) in enumerate(shape.key_paths)}
    for binding in get_bound_plan(config).bindings:
        if binding.key in result:
            result.update({native: result[binding.key] for native in binding.native_ids})
    return result


def test_worker_initializer_is_pickleable_for_spawn():
    ForkingPickler.dumps(ignore_sigint_in_worker)


def test_optimizer_exit_code_reports_fatal_failure():
    assert _optimizer_exit_code(interrupted=False, failed=False) == 0
    assert _optimizer_exit_code(interrupted=False, failed=True) == 1
    assert _optimizer_exit_code(interrupted=True, failed=False) == 130
    assert _optimizer_exit_code(interrupted=True, failed=True) == 130


def test_terminate_optimizer_pool_handles_missing_pool():
    assert _terminate_optimizer_pool(None, False) is False


def test_terminate_optimizer_pool_skips_already_terminated_pool():
    pool = MagicMock()

    assert _terminate_optimizer_pool(pool, True) is True
    pool.terminate.assert_not_called()


def test_terminate_optimizer_pool_terminates_active_pool():
    pool = MagicMock()

    assert _terminate_optimizer_pool(pool, False) is True
    pool.terminate.assert_called_once_with()


def test_close_evaluator_for_pool_calls_close_when_available():
    evaluator = MagicMock()

    assert _close_evaluator_for_pool(evaluator) is True
    evaluator.close.assert_called_once_with()


def test_close_evaluator_for_pool_skips_plain_evaluator():
    evaluator = object()

    assert _close_evaluator_for_pool(evaluator) is False


def test_suite_config_implies_suite_mode_when_suite_flag_omitted():
    args = argparse.Namespace(suite_config="suite.json", suite=None)

    assert _suite_config_implies_suite_mode(args) is True


@pytest.mark.parametrize("suite_value", [False, True])
def test_suite_config_does_not_override_explicit_suite_flag(suite_value):
    args = argparse.Namespace(suite_config="suite.json", suite=suite_value)

    assert _suite_config_implies_suite_mode(args) is False


def test_missing_suite_config_does_not_imply_suite_mode():
    args = argparse.Namespace(suite_config=None, suite=None)

    assert _suite_config_implies_suite_mode(args) is False


def test_suite_config_activation_enables_extracted_suite_config():
    args = argparse.Namespace(suite_config="suite.json", suite=None)
    config = get_expanded_config_prototype()
    suite_override = {"scenarios": [{"label": "stress"}]}

    if _suite_config_implies_suite_mode(args):
        optimize.recursive_config_update(
            config, "backtest.suite_enabled", True, verbose=False
        )
    suite_cfg = optimize.extract_suite_config(config, suite_override)

    assert suite_cfg["enabled"] is True
    assert suite_cfg["scenarios"] == [{"label": "stress"}]


def test_candidate_metrics_sidecars_only_attach_to_objects():
    class Candidate:
        pass

    obj = Candidate()
    _set_candidate_metrics(obj, {"foo": 1})
    assert obj.evaluation_metrics == {"foo": 1}
    _clear_candidate_metrics(obj)
    assert not hasattr(obj, "evaluation_metrics")

    plain_vector = [1.0, 2.0]
    _set_candidate_metrics(plain_vector, {"foo": 1})
    assert not hasattr(plain_vector, "evaluation_metrics")
    _clear_candidate_metrics(plain_vector)
    assert plain_vector == [1.0, 2.0]


def test_evaluation_payload_applies_evaluated_vector_to_parent_individual():
    class Fitness:
        values = ()
        constraint_violation = None

    class Candidate(list):
        def __init__(self, values):
            super().__init__(values)
            self.fitness = Fitness()

    individual = Candidate([1.0, 2.0])
    payload = build_evaluation_payload(
        (0.1, 0.2),
        3.0,
        {"liquidated": False},
        [4.0, 5.0],
    )

    metrics = apply_evaluation_payload(individual, payload)

    assert individual == [4.0, 5.0]
    assert individual.fitness.values == (0.1, 0.2)
    assert individual.fitness.constraint_violation == 3.0
    assert individual.constraint_violation == 3.0
    assert metrics == {"liquidated": False}


def test_evaluation_payload_accepts_legacy_tuple_payload_without_mutating_vector():
    class Fitness:
        values = ()
        constraint_violation = None

    class Candidate(list):
        def __init__(self, values):
            super().__init__(values)
            self.fitness = Fitness()

    individual = Candidate([1.0, 2.0])

    metrics = apply_evaluation_payload(individual, ((0.1,), 2.0, None))

    assert individual == [1.0, 2.0]
    assert individual.fitness.values == (0.1,)
    assert individual.fitness.constraint_violation == 2.0
    assert individual.constraint_violation == 2.0
    assert metrics is None




class TestApplyConfigOverrides:
    """Test _apply_config_overrides function."""

    def test_empty_overrides_does_nothing(self):
        config = {"bot": {"long": {"value": 1.0}}}
        original = deepcopy(config)
        _apply_config_overrides(config, {})
        assert config == original

    def test_none_overrides_does_nothing(self):
        config = {"bot": {"long": {"value": 1.0}}}
        original = deepcopy(config)
        _apply_config_overrides(config, None)
        assert config == original

    def test_simple_override(self):
        config = {"bot": {"long": {"value": 1.0}}}
        _apply_config_overrides(config, {"bot.long.value": 2.0})
        assert config["bot"]["long"]["value"] == 2.0

    def test_missing_intermediate_path_raises(self):
        config = {}
        with pytest.raises(KeyError, match="missing bot"):
            _apply_config_overrides(config, {"bot.long.value": 5.0})

    def test_missing_final_key_raises(self):
        config = {"bot": {}}
        with pytest.raises(KeyError, match="missing bot.short"):
            _apply_config_overrides(config, {"bot.short.param": 10})

    def test_non_string_keys_raise(self):
        config = {"bot": {}}
        with pytest.raises(ValueError, match="dotted strings"):
            _apply_config_overrides(config, {123: "value"})

    def test_empty_dotted_path_raises(self):
        config = {"bot": {}}
        with pytest.raises(ValueError, match="must not be empty"):
            _apply_config_overrides(config, {"": "value"})

    def test_non_dict_intermediate_value_raises(self):
        config = {"bot": {"long": "not_a_dict"}}
        with pytest.raises(KeyError, match="bot.long is not a mapping"):
            _apply_config_overrides(config, {"bot.long.value": 3.0})

    def test_bot_shared_paths_update_canonical_values(self):
        config = get_expanded_config_prototype()
        _apply_config_overrides(config, {
            "bot.long.risk.hsl.cooldown_after_red_minutes": 1.0,
            "bot.long.entry_cooldown.base_duration_minutes": 2.5,
        })
        assert config["bot"]["long"]["risk"]["hsl"]["cooldown_after_red_minutes"] == pytest.approx(1.0)
        assert config["bot"]["long"]["entry_cooldown"]["base_duration_minutes"] == pytest.approx(2.5)
        assert "risk_entry_cooldown_minutes" not in config["bot"]["long"]
        with pytest.raises(KeyError, match="missing"):
            _apply_config_overrides(config, {"bot.long.risk.entry_cooldown_minutes": 9.0})

    def test_strategy_override_uses_canonical_active_strategy_path(self):
        config = get_expanded_config_prototype()
        config['bot']["portfolio"]['strategy_kind'] = "trailing_martingale"
        with pytest.raises(KeyError, match="missing"):
            _apply_config_overrides(config, {"bot.long.entry_threshold_base": 0.25})
        _apply_config_overrides(config, {
            "bot.long.strategy.trailing_martingale.entry.threshold_base": 0.25,
        })
        assert config["bot"]["long"]["strategy"]["trailing_martingale"]["entry"][
            "threshold_base"
        ] == pytest.approx(0.25)

    def test_typo_override_path_raises_without_creating_key(self):
        config = get_expanded_config_prototype()

        with pytest.raises(KeyError, match="n_positons"):
            _apply_config_overrides(config, {"bot.long.risk.n_positons": 7})

        assert "n_positons" not in config["bot"]["long"]["risk"]


class TestLiquidationHelpers:
    def test_analysis_indicates_liquidation_uses_explicit_flag(self):
        from config.schema import get_expanded_config_prototype

        config = get_expanded_config_prototype()
        assert _analysis_indicates_liquidation({"liquidated": True}, config) is True
        assert _analysis_indicates_liquidation({"liquidated": False}, config) is False
        assert (
            _analysis_indicates_liquidation(
                {"drawdown_max_fraction_strategy_equity": 0.999, "liquidated": False}, config
            )
            is False
        )

    @pytest.mark.parametrize("analysis", [{}, {"liquidated": None}, {"liquidated": 0}, {"liquidated": 1}, {"liquidated": "false"}])
    def test_analysis_indicates_liquidation_rejects_missing_or_malformed_support(self, analysis):
        config = get_expanded_config_prototype()
        with pytest.raises(ValueError, match="liquidat"):
            _analysis_indicates_liquidation(analysis, config)


class TestLooksLikeBoolToken:
    """Test _looks_like_bool_token function."""

    def test_numeric_string_booleans(self):
        assert _looks_like_bool_token("1") is True
        assert _looks_like_bool_token("0") is True

    def test_text_booleans(self):
        assert _looks_like_bool_token("true") is True
        assert _looks_like_bool_token("false") is True
        assert _looks_like_bool_token("TRUE") is True
        assert _looks_like_bool_token("FALSE") is True

    def test_short_forms(self):
        assert _looks_like_bool_token("t") is True
        assert _looks_like_bool_token("f") is True
        assert _looks_like_bool_token("T") is True
        assert _looks_like_bool_token("F") is True

    def test_yes_no(self):
        assert _looks_like_bool_token("yes") is True
        assert _looks_like_bool_token("no") is True
        assert _looks_like_bool_token("y") is True
        assert _looks_like_bool_token("n") is True
        assert _looks_like_bool_token("YES") is True
        assert _looks_like_bool_token("NO") is True

    def test_non_bool_values(self):
        assert _looks_like_bool_token("maybe") is False
        assert _looks_like_bool_token("2") is False
        assert _looks_like_bool_token("hello") is False
        assert _looks_like_bool_token("") is False


class TestNormalizeOptionalBoolFlag:
    """Test _normalize_optional_bool_flag function."""

    def test_flag_without_value_at_end(self):
        # Flag at end has no next token, so not converted
        argv = ["--suite"]
        result = _normalize_optional_bool_flag(argv, "--suite")
        assert result == ["--suite"]

    def test_flag_with_following_flag(self):
        # Next token starts with -, so not converted
        argv = ["--suite", "--other-flag"]
        result = _normalize_optional_bool_flag(argv, "--suite")
        assert result == ["--suite", "--other-flag"]

    def test_flag_with_bool_token_unchanged(self):
        # Bool token, so not converted
        argv = ["--suite", "false"]
        result = _normalize_optional_bool_flag(argv, "--suite")
        assert result == ["--suite", "false"]

    def test_flag_with_bool_token_yes(self):
        # Bool token, so not converted
        argv = ["--suite", "yes"]
        result = _normalize_optional_bool_flag(argv, "--suite")
        assert result == ["--suite", "yes"]

    def test_flag_not_present(self):
        argv = ["--other", "value"]
        result = _normalize_optional_bool_flag(argv, "--suite")
        assert result == ["--other", "value"]

    def test_multiple_flags(self):
        # Both flags followed by other flags or values
        argv = ["--suite", "--suite", "value"]
        result = _normalize_optional_bool_flag(argv, "--suite")
        # First --suite followed by another flag, second --suite has "value" which is not a bool token
        assert result == ["--suite", "--suite=true", "value"]

    def test_flag_with_non_bool_value_gets_converted(self):
        # Non-bool value after flag causes conversion
        argv = ["--suite", "custom_value"]
        result = _normalize_optional_bool_flag(argv, "--suite")
        assert result == ["--suite=true", "custom_value"]


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize(
    "flags,expected",
    [
        (["--clear-limits"], []),
        (["--limit", "cagr_fraction_strategy_equity > 0.0008"], ["drawdown_max_fraction_strategy_equity", "cagr_fraction_strategy_equity"]),
        (["--clear-limits", "--limit", "cagr_fraction_strategy_equity > 0.0008"], ["cagr_fraction_strategy_equity"]),
    ],
)
async def test_optimizer_cli_applies_special_limits_before_preparation(
    tmp_path, monkeypatch, wrapped, flags, expected
):
    config = get_expanded_config_prototype()
    config["optimize"]["limits"] = [
        {"metric": "drawdown_max_fraction_strategy_equity", "penalize_if": "greater_than", "value": 0.3}
    ]
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"config": config} if wrapped else config))
    original_prepare = optimize.prepare_config

    class PreparedOnly(Exception):
        pass

    def capture_prepared(source, **kwargs):
        prepared = original_prepare(source, **kwargs)
        assert [entry["metric"] for entry in prepared["optimize"]["limits"]] == expected
        raise PreparedOnly

    monkeypatch.setattr(optimize, "prepare_config", capture_prepared)
    monkeypatch.setattr(optimize.sys, "argv", ["passivbot optimize", str(path), *flags])
    if wrapped:
        with pytest.raises(ValueError, match="config_version.*explicit migration"):
            await optimize.main()
    else:
        with pytest.raises(PreparedOnly):
            await optimize.main()


class TestResolveCliLimitsOverride:
    def test_returns_none_when_no_limit_flags_present(self):
        args = argparse.Namespace(
            **{"optimize.limits": None, "limit_entries": None, "clear_limits": False}
        )
        assert _resolve_cli_limits_override(args) is None

    def test_limit_entries_append_to_existing_config_limits_by_default(self):
        args = argparse.Namespace(
            **{
                "optimize.limits": None,
                "limit_entries": ["cagr_fraction_strategy_equity > 0.0008"],
                "clear_limits": False,
            }
        )

        result = _resolve_cli_limits_override(
            args,
            existing_limits=[
                {"metric": "drawdown_max_fraction_strategy_equity", "penalize_if": ">", "value": 0.35}
            ],
        )

        assert result == [
            {
                "metric": "drawdown_max_fraction_strategy_equity",
                "penalize_if": "greater_than",
                "value": 0.35,
            },
            {
                "metric": "cagr_fraction_strategy_equity",
                "penalize_if": "less_than_or_equal",
                "value": 0.0008,
            },
        ]

    def test_combines_limits_payload_and_repeatable_limit_entries(self):
        args = argparse.Namespace(
            **{
                "optimize.limits": '[{"metric":"drawdown_max_fraction_strategy_equity","penalize_if":">","value":0.35}]',
                "limit_entries": ["cagr_fraction_strategy_equity > 0.0008 reducer=mean"],
                "clear_limits": False,
            }
        )

        result = _resolve_cli_limits_override(args)

        assert result == [
            {
                "metric": "drawdown_max_fraction_strategy_equity",
                "penalize_if": "greater_than",
                "value": 0.35,
            },
            {
                "metric": "cagr_fraction_strategy_equity",
                "penalize_if": "less_than_or_equal",
                "value": 0.0008,
                "reducer": "mean",
            },
        ]

    def test_limit_entries_preserve_explicit_max_stat(self):
        args = argparse.Namespace(
            **{
                "optimize.limits": None,
                "limit_entries": ["fills_gap_max_days<72 reducer=max"],
                "clear_limits": False,
            }
        )

        result = _resolve_cli_limits_override(args)

        assert result == [
            {
                "metric": "fills_gap_max_days",
                "penalize_if": "greater_than_or_equal",
                "value": 72.0,
                "reducer": "max",
            }
        ]

    def test_limits_payload_replaces_existing_config_limits_before_appending(self):
        args = argparse.Namespace(
            **{
                "optimize.limits": '[{"metric":"backtest_completion_fraction","penalize_if":"<","value":1.0}]',
                "limit_entries": ["cagr_fraction_strategy_equity > 0.0008"],
                "clear_limits": False,
            }
        )

        result = _resolve_cli_limits_override(
            args,
            existing_limits=[
                {"metric": "drawdown_max_fraction_strategy_equity", "penalize_if": ">", "value": 0.35}
            ],
        )

        assert result == [
            {
                "metric": "backtest_completion_fraction",
                "penalize_if": "less_than",
                "value": 1.0,
            },
            {
                "metric": "cagr_fraction_strategy_equity",
                "penalize_if": "less_than_or_equal",
                "value": 0.0008,
            },
        ]

    def test_clear_limits_returns_empty_list(self):
        args = argparse.Namespace(
            **{"optimize.limits": None, "limit_entries": None, "clear_limits": True}
        )
        assert _resolve_cli_limits_override(args) == []

    def test_clear_limits_discards_existing_config_limits_before_appending(self):
        args = argparse.Namespace(
            **{
                "optimize.limits": None,
                "limit_entries": ["cagr_fraction_strategy_equity > 0.0008"],
                "clear_limits": True,
            }
        )

        result = _resolve_cli_limits_override(
            args,
            existing_limits=[
                {"metric": "drawdown_max_fraction_strategy_equity", "penalize_if": ">", "value": 0.35}
            ],
        )

        assert result == [
            {
                "metric": "cagr_fraction_strategy_equity",
                "penalize_if": "less_than_or_equal",
                "value": 0.0008,
            }
        ]


class TestStartingConfigSelectionArgs:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"filter_starting_configs": True, "starting_configs_max": None},
            {"filter_starting_configs": False, "starting_configs_max": 60},
        ],
    )
    def test_selection_requires_starting_configs(self, kwargs):
        parser = argparse.ArgumentParser()
        args = argparse.Namespace(starting_configs=None, resume=None, **kwargs)

        with pytest.raises(SystemExit):
            _validate_starting_config_selection_args(parser, args)

    def test_selection_is_incompatible_with_resume(self):
        parser = argparse.ArgumentParser()
        args = argparse.Namespace(
            starting_configs="pareto",
            resume="optimize_results/run",
            filter_starting_configs=True,
            starting_configs_max=None,
        )

        with pytest.raises(SystemExit):
            _validate_starting_config_selection_args(parser, args)

    @pytest.mark.parametrize("value", [0, -1])
    def test_starting_configs_max_must_be_positive(self, value):
        parser = argparse.ArgumentParser()
        args = argparse.Namespace(
            starting_configs="pareto",
            resume=None,
            filter_starting_configs=False,
            starting_configs_max=value,
        )

        with pytest.raises(SystemExit):
            _validate_starting_config_selection_args(parser, args)

    def test_valid_selection_arguments_are_accepted(self):
        parser = argparse.ArgumentParser()
        args = argparse.Namespace(
            starting_configs="pareto",
            resume=None,
            filter_starting_configs=True,
            starting_configs_max=60,
        )

        _validate_starting_config_selection_args(parser, args)


def test_preselect_starting_configs_extracts_selected_pareto_configs(tmp_path):
    config = get_expanded_config_prototype()
    config["optimize"]["scoring"] = [
        {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
        {"metric": "drawdown_max_fraction_strategy_equity", "goal": "min"},
    ]
    config["optimize"]["limits"] = [
        {
            "metric": "cagr_fraction_strategy_equity",
            "penalize_if": "less_than_or_equal",
            "value": 0.0015,
        }
    ]
    pareto_dir = tmp_path / "pareto"
    pareto_dir.mkdir()
    for idx, cagr_fraction_strategy_equity in enumerate((0.001, 0.002)):
        artifact = deepcopy(config)
        artifact["metrics"] = {
            "definition_version": 2,
            "objectives": {
                "cagr_fraction_strategy_equity": cagr_fraction_strategy_equity,
                "drawdown_max_fraction_strategy_equity": 0.3 - idx * 0.1,
            },
            "stats": {
                "cagr_fraction_strategy_equity": {
                    "mean": cagr_fraction_strategy_equity,
                    "min": cagr_fraction_strategy_equity,
                    "max": cagr_fraction_strategy_equity,
                    "std": 0.0,
                    "median": cagr_fraction_strategy_equity,
                },
                "drawdown_max_fraction_strategy_equity": {
                    "mean": 0.3 - idx * 0.1,
                    "min": 0.3 - idx * 0.1,
                    "max": 0.3 - idx * 0.1,
                    "std": 0.0,
                    "median": 0.3 - idx * 0.1,
                },
            },
        }
        artifact["bot"]["long"]["risk"]["total_wallet_exposure_limit_ratio"] = 1.0 + cagr_fraction_strategy_equity
        (pareto_dir / f"candidate_{idx}.json").write_text(
            json.dumps(artifact),
            encoding="utf-8",
        )

    selected = preselect_starting_configs(
        str(pareto_dir),
        config,
        filter_by_limits=True,
        max_count=None,
        reducer_cfg=config["backtest"]["reducer"],
    )

    assert len(selected) == 1
    assert selected[0]["_starting_config_source"].endswith("candidate_1.json")
    assert selected[0]["bot"]["long"]["risk"][
        "total_wallet_exposure_limit_ratio"
    ] == pytest.approx(1.002)


def test_preselect_starting_configs_uses_effective_reducer_basis(tmp_path):
    config = get_expanded_config_prototype()
    config["backtest"]["reducer"] = {"default": "max"}
    config["optimize"]["scoring"] = [
        {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
        {"metric": "drawdown_max_fraction_strategy_equity", "goal": "min"},
    ]
    config["optimize"]["limits"] = [
        {
            "metric": "drawdown_max_fraction_strategy_equity",
            "penalize_if": "greater_than",
            "value": 0.5,
        }
    ]
    artifact = deepcopy(config)
    artifact["metrics"] = {
        "definition_version": 2,
        "objectives": {
            "cagr_fraction_strategy_equity": 0.002,
            "drawdown_max_fraction_strategy_equity": 0.8,
        },
        "stats": {
            "cagr_fraction_strategy_equity": {
                "mean": 0.002,
                "min": 0.002,
                "max": 0.002,
                "std": 0.0,
                "median": 0.002,
            },
            "drawdown_max_fraction_strategy_equity": {
                "mean": 0.2,
                "min": 0.2,
                "max": 0.8,
                "std": 0.3,
                "median": 0.2,
            },
        },
    }
    artifact["suite_metrics"] = {
        "definition_version": 2,
        "scenario_labels": ["base", "stress"],
        "metrics": {
            "cagr_fraction_strategy_equity": {
                "aggregated": 0.002,
                "stats": artifact["metrics"]["stats"]["cagr_fraction_strategy_equity"],
                "scenarios": {"base": 0.002, "stress": 0.002},
            },
            "drawdown_max_fraction_strategy_equity": {
                "aggregated": 0.8,
                "stats": artifact["metrics"]["stats"]["drawdown_max_fraction_strategy_equity"],
                "scenarios": {"base": 0.2, "stress": 0.8},
            },
        }
    }
    artifact_path = tmp_path / "candidate.json"
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")

    selected = preselect_starting_configs(
        str(artifact_path),
        config,
        filter_by_limits=True,
        max_count=None,
        reducer_cfg={"default": "mean"},
    )

    assert len(selected) == 1
    assert selected[0]["_starting_config_source"].endswith("candidate.json")

    selected_non_suite = preselect_starting_configs(
        str(artifact_path),
        config,
        filter_by_limits=True,
        max_count=None,
        reducer_cfg=None,
    )

    assert len(selected_non_suite) == 1


def test_preselect_auto_limit_follows_run_scoring_goal_like_evaluator(tmp_path):
    from types import SimpleNamespace

    from config_utils import get_template_config

    cagr = "cagr_fraction_strategy_equity"
    drawdown = "drawdown_max_fraction_strategy_equity"
    config = deepcopy(get_template_config())
    # This run minimizes CAGR, so an auto CAGR limit penalizes values above the threshold,
    # the opposite of CAGR's catalog direction.
    config["optimize"]["scoring"] = [
        {"metric": cagr, "goal": "min"},
        {"metric": drawdown, "goal": "min"},
    ]
    config["optimize"]["limits"] = [{"metric": cagr, "penalize_if": "auto", "value": 0.3}]
    config = prepare_config(config, verbose=False)
    reducer_cfg = {"default": "mean"}
    labels = ["base", "stress"]
    pareto_dir = tmp_path / "pareto"
    pareto_dir.mkdir()
    scenario_values = {"low": (0.1, 0.2), "high": (0.5, 0.6)}
    for name, (base_cagr, stress_cagr) in scenario_values.items():
        mean_cagr = (base_cagr + stress_cagr) / 2
        stats = {
            cagr: {
                "mean": mean_cagr, "min": base_cagr, "max": stress_cagr,
                "std": 0.05, "median": mean_cagr,
            },
            drawdown: {"mean": 0.2, "min": 0.2, "max": 0.2, "std": 0.0, "median": 0.2},
        }
        artifact = deepcopy(config)
        artifact["metrics"] = {
            "definition_version": 2,
            "objectives": {cagr: mean_cagr, drawdown: 0.2},
            "stats": stats,
        }
        artifact["suite_metrics"] = {
            "definition_version": 2,
            "scenario_labels": labels,
            "metrics": {
                cagr: {
                    "aggregated": mean_cagr,
                    "stats": stats[cagr],
                    "scenarios": {"base": base_cagr, "stress": stress_cagr},
                },
                drawdown: {
                    "aggregated": 0.2,
                    "stats": stats[drawdown],
                    "scenarios": {"base": 0.2, "stress": 0.2},
                },
            },
        }
        (pareto_dir / f"{name}.json").write_text(json.dumps(artifact), encoding="utf-8")

    selected = preselect_starting_configs(
        str(pareto_dir),
        config,
        filter_by_limits=True,
        max_count=None,
        reducer_cfg=reducer_cfg,
        scenario_labels=labels,
    )
    seeded = {Path(item["_starting_config_source"]).stem for item in selected}

    suite_config = deepcopy(config)
    suite_config["backtest"]["suite_enabled"] = True
    suite_config["backtest"]["reducer"] = reducer_cfg
    base = optimize.Evaluator({}, {}, {}, suite_config)
    contexts = [
        SimpleNamespace(label=label, exchanges=["venue"], config={"backtest": {}})
        for label in labels
    ]
    optimize.SuiteEvaluator(base, contexts, reducer_cfg)
    feasible = set()
    for name, (base_cagr, stress_cagr) in scenario_values.items():
        _scores, penalty = base.calc_fitness(
            {f"{cagr}_mean": (base_cagr + stress_cagr) / 2, f"{drawdown}_mean": 0.2}
        )
        if penalty == 0.0:
            feasible.add(name)

    assert base.limit_checks[0]["mode"] == "greater_than"
    assert seeded == feasible == {"low"}


def test_active_suite_scenario_labels_use_canonical_fallbacks():
    assert optimize._active_suite_scenario_labels(
        {
            "enabled": True,
            "scenarios": [
                {},
                {"label": "named"},
                {"label": ""},
                {"label": None},
            ],
        }
    ) == ["scenario_01", "named", "scenario_03", "scenario_04"]
    assert (
        optimize._active_suite_scenario_labels({"enabled": False, "scenarios": [{}]})
        is None
    )


@pytest.mark.parametrize("backend", ["pymoo", "gpu"])
def test_materialize_suite_run_contract_persists_external_and_filtered_suite(backend):
    config = get_expanded_config_prototype()
    config["optimize"]["backend"] = backend
    config["backtest"]["suite_enabled"] = False
    suite_cfg = {
        "enabled": True,
        "scenarios": [{"label": "stress", "coins": ["ETH"]}],
        "reducer": {"default": "max"},
        "exchanges": ["bybit"],
        "volume_normalization": False,
    }

    optimize._materialize_suite_run_contract(config, suite_cfg)

    assert config["backtest"]["suite_enabled"] is True
    assert config["backtest"]["scenarios"] == suite_cfg["scenarios"]
    assert config["backtest"]["reducer"] == suite_cfg["reducer"]
    assert config["backtest"]["exchanges"] == ["bybit"]
    assert config["backtest"]["volume_normalization"] is False
    suite_cfg["scenarios"][0]["coins"] = ["BTC"]
    assert config["backtest"]["scenarios"][0]["coins"] == ["ETH"]


def test_materialize_suite_run_contract_updates_cpu_config():
    config = get_expanded_config_prototype()
    config["optimize"]["backend"] = "pymoo"
    optimize._materialize_suite_run_contract(
        config,
        {
            "enabled": True,
            "scenarios": [{"label": "stress", "coins": ["ETH"]}],
            "reducer": {"default": "max"},
            "exchanges": ["bybit"],
            "volume_normalization": False,
        },
    )

    assert config["backtest"]["suite_enabled"] is True
    assert config["backtest"]["scenarios"] == [{"label": "stress", "coins": ["ETH"]}]
    assert config["backtest"]["exchanges"] == ["bybit"]


def test_gpu_preparation_preflight_is_additive_to_cpu_backends(monkeypatch):
    config = get_expanded_config_prototype()
    config["optimize"]["backend"] = "pymoo"
    config['bot']["portfolio"]['strategy_kind'] = "trailing_grid_v7"
    config["backtest"]["btc_collateral_target_ratio"] = 1.0

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "optimization.backends.gpu_backend":
            raise AssertionError(
                "CPU optimizer must not import or probe the GPU backend"
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(
        builtins,
        "__import__",
        guarded_import,
    )

    optimize._run_gpu_preparation_preflight(config, {"enabled": False})


def test_gpu_preparation_preflight_delegates_effective_suite(monkeypatch):
    config = get_expanded_config_prototype()
    config["optimize"]["backend"] = "gpu"
    config["optimize"]["fixed_runtime_overrides"] = {
        "backtest.starting_balance": 1500.0,
    }
    suite_cfg = {
        "enabled": True,
        "scenarios": [
            {
                "label": "stress",
                "overrides": {
                    "backtest": {"starting_balance": 2_000.0},
                    "bot": {"long": {"risk": {"max_positions": 1}}},
                },
            }
        ],
    }
    calls = []

    def record_validation(actual_config, *, check_realized_close_policies=True, target_vendor=None):
        calls.append((actual_config, check_realized_close_policies, target_vendor))

    monkeypatch.setattr("config.gpu.validate_gpu_backtest_config", record_validation)

    optimize._run_gpu_preparation_preflight(config, suite_cfg, target_vendor="nvidia")

    assert len(calls) == 2
    (effective_config, check_base_policy, base_vendor), (
        scenario_config, check_scenario_policy, scenario_vendor
    ) = calls
    assert check_base_policy is False
    assert check_scenario_policy is True
    assert base_vendor == scenario_vendor == "nvidia"
    assert effective_config is not config
    assert effective_config["backtest"]["starting_balance"] == 1500.0
    assert config["backtest"]["starting_balance"] != 1500.0
    assert scenario_config["backtest"]["starting_balance"] == 2000.0
    assert scenario_config["bot"]["long"]["risk"]["max_positions"] == 1


def test_gpu_preparation_preflight_rejects_effective_fixed_runtime_limitation():
    config = get_expanded_config_prototype()
    config["optimize"]["backend"] = "gpu"
    config["optimize"]["fixed_runtime_overrides"] = {
        "backtest.btc_collateral_target_ratio": 0.5,
    }

    with pytest.raises(
        ValueError,
        match=r"btc_collateral_target_ratio=0.*CPU",
    ):
        optimize._run_gpu_preparation_preflight(config, {"enabled": False})


def test_gpu_preparation_preflight_rejects_fixed_strategy_switch():
    config = get_expanded_config_prototype()
    config["optimize"]["backend"] = "gpu"
    source_strategy = config['bot']["portfolio"]['strategy_kind']
    target_strategy = (
        "trailing_martingale" if source_strategy == "ema_anchor" else "ema_anchor"
    )
    config["optimize"]["fixed_runtime_overrides"] = {
        'bot.portfolio.strategy_kind': target_strategy,
    }

    with pytest.raises(
        ValueError,
        match=r"fixed_runtime_overrides may not change bot\.portfolio\.strategy_kind",
    ):
        optimize._run_gpu_preparation_preflight(config, {"enabled": False})


@pytest.mark.parametrize("backend", ["pymoo", "gpu"])
def test_materialize_resolved_suite_dates_replaces_dynamic_tokens(backend):
    config = get_expanded_config_prototype()
    config["optimize"]["backend"] = backend
    config["backtest"]["suite_enabled"] = True
    config["backtest"]["scenarios"] = [
        {"label": "rolling", "start_date": "2026-01-01", "end_date": "now"}
    ]
    context = Mock(
        label="rolling",
        config={
            "backtest": {
                "start_date": "now",
                "end_date": "today",
            }
        },
        msss={
            "bybit": {
                "__meta__": {
                    "requested_start_date": "2026-08-17T00:00:00",
                    "requested_end_date": "2026-08-18T00:00:00",
                }
            }
        },
    )

    optimize._materialize_resolved_suite_dates(config, [context])

    assert config["backtest"]["scenarios"] == [
        {
            "label": "rolling",
            "start_date": "2026-08-17T00:00:00",
            "end_date": "2026-08-18T00:00:00",
        }
    ]


def test_materialize_resolved_suite_dates_rejects_inconsistent_prepared_dates():
    config = get_expanded_config_prototype()
    config["optimize"]["backend"] = "gpu"
    config["backtest"]["suite_enabled"] = True
    config["backtest"]["scenarios"] = [{"label": "rolling"}]
    context = Mock(
        label="rolling",
        msss={
            "bybit": {
                "__meta__": {
                    "requested_start_date": "2026-08-16T00:00:00",
                    "requested_end_date": "2026-08-18T00:00:00",
                }
            },
            "binance": {
                "__meta__": {
                    "requested_start_date": "2026-08-17T00:00:00",
                    "requested_end_date": "2026-08-18T00:00:00",
                }
            },
        },
    )

    with pytest.raises(
        RuntimeError, match="inconsistent prepared requested_start_date"
    ):
        optimize._materialize_resolved_suite_dates(config, [context])


@pytest.mark.parametrize("backend", ["pymoo", "gpu"])
def test_materialized_suite_dates_make_rollover_resume_incompatible(backend):
    previous = get_expanded_config_prototype()
    previous["optimize"]["backend"] = backend
    previous["backtest"]["suite_enabled"] = True
    previous["backtest"]["scenarios"] = [
        {"label": "rolling", "start_date": "now", "end_date": "2026-08-20"}
    ]
    current = deepcopy(previous)

    def prepared_context(requested_start_date):
        return Mock(
            label="rolling",
            msss={
                "bybit": {
                    "__meta__": {
                        "requested_start_date": requested_start_date,
                        "requested_end_date": "2026-08-20T00:00:00",
                    }
                }
            },
        )

    optimize._materialize_resolved_suite_dates(
        previous, [prepared_context("2026-08-17T00:00:00")]
    )
    optimize._materialize_resolved_suite_dates(
        current, [prepared_context("2026-08-18T00:00:00")]
    )
    previous["suite_metrics"] = {"scenario_labels": ["rolling"]}

    mismatches = optimize._resume_config_mismatches(previous, current)

    assert any("backtest.scenarios" in mismatch for mismatch in mismatches)


def test_materialize_resolved_suite_dates_rejects_context_count_mismatch():
    config = get_expanded_config_prototype()
    config["optimize"]["backend"] = "gpu"
    config["backtest"]["suite_enabled"] = True
    config["backtest"]["scenarios"] = [{"label": "base"}]

    with pytest.raises(RuntimeError, match="prepared scenario count"):
        optimize._materialize_resolved_suite_dates(config, [])


def test_validate_optimizer_limit_suite_mode_rejects_named_scenario_early():
    config = get_expanded_config_prototype()
    config["optimize"]["limits"] = [
        {
            "metric": "drawdown_max_fraction_strategy_equity",
            "penalize_if": "greater_than",
            "scenario": "base",
            "value": 0.50,
        }
    ]

    with pytest.raises(
        ValueError,
        match="scenario-specific optimizer limit.*requires suite mode",
    ):
        optimize._validate_optimizer_limit_suite_mode(
            config,
            suite_enabled=False,
        )

    optimize._validate_optimizer_limit_suite_mode(config, suite_enabled=True)

    config["optimize"]["limits"][0]["enabled"] = False
    optimize._validate_optimizer_limit_suite_mode(config, suite_enabled=False)

    config["optimize"]["limits"][0]["enabled"] = True
    config["optimize"]["limits"][0]["scenario"] = None
    optimize._validate_optimizer_limit_suite_mode(config, suite_enabled=False)


def test_validate_optimizer_limit_suite_mode_rejects_unknown_scenario_early():
    config = get_expanded_config_prototype()
    config["optimize"]["limits"] = [
        {
            "metric": "drawdown_max_fraction_strategy_equity",
            "penalize_if": "greater_than",
            "scenario": "stres",
            "value": 0.50,
        }
    ]

    with pytest.raises(
        ValueError,
        match="selects unknown scenario 'stres'.*base, stress",
    ):
        optimize._validate_optimizer_limit_suite_mode(
            config,
            suite_enabled=True,
            scenario_labels=["base", "stress"],
        )


def test_shipped_example_configs_pass_optimizer_limit_suite_mode_validation():
    from config.load import load_prepared_config

    examples_dir = Path(__file__).resolve().parents[2] / "configs" / "examples"
    example_paths = sorted(examples_dir.glob("*.json"))
    assert example_paths
    for example_path in example_paths:
        config = load_prepared_config(str(example_path), live_only=False)
        suite_enabled = bool(config["backtest"]["suite_enabled"])
        scenario_labels = [
            sc["label"]
            for sc in config["backtest"].get("scenarios", [])
            if isinstance(sc, dict) and sc.get("label")
        ]
        optimize._validate_optimizer_limit_suite_mode(
            config,
            suite_enabled=suite_enabled,
            scenario_labels=scenario_labels or None,
        )
        if scenario_labels:
            optimize._validate_optimizer_limit_suite_mode(
                config,
                suite_enabled=True,
                scenario_labels=scenario_labels,
            )


def test_optimize_parser_accepts_short_limit_alias():
    parser = optimize.build_command_parser(
        prog="passivbot optimize",
        description="run optimizer",
        usage="%(prog)s [config_path] [options]",
        epilog="",
    )
    template_config = get_expanded_config_prototype()
    del template_config["bot"]
    keep_live_keys = {"approved_coins", "minimum_coin_age_days"}
    for key in sorted(template_config["live"]):
        if key not in keep_live_keys:
            del template_config["live"][key]
    group_map = {
        "Coin Selection": parser.add_argument_group("Coin Selection"),
        "Date Range": parser.add_argument_group("Date Range"),
        "Optimizer": parser.add_argument_group("Optimizer"),
        "Suite": parser.add_argument_group("Suite"),
        "Logging": parser.add_argument_group("Logging"),
        "Backtest Runtime": parser.add_argument_group("Backtest Runtime"),
        "Optimize Common": parser.add_argument_group("Optimize Common"),
        "Optimize Bounds": parser.add_argument_group("Optimize Bounds"),
        "Optimize Pymoo": parser.add_argument_group("Optimize Pymoo"),
        "Advanced Overrides": parser.add_argument_group("Advanced Overrides"),
    }
    optimize.add_config_arguments(
        parser,
        template_config,
        command="optimize",
        help_all=False,
        group_map=group_map,
    )
    group_map["Optimize Common"].add_argument(
        "-l",
        "--limit",
        action="append",
        dest="limit_entries",
        default=None,
        metavar="SPEC",
    )
    group_map["Optimize Common"].add_argument(
        "--clear-limits",
        action="store_true",
        dest="clear_limits",
    )

    args = parser.parse_args(["-l", "cagr_fraction_strategy_equity > 0.0"])

    assert args.limit_entries == ["cagr_fraction_strategy_equity > 0.0"]


def test_optimize_parser_accepts_starting_config_preselection_options():
    parser = argparse.ArgumentParser()
    add_starting_config_selection_options(parser)

    args = parser.parse_args(["--filter-starting-configs", "--compress-starting-configs", "60"])

    assert args.filter_starting_configs is True
    assert args.starting_configs_max == 60


def test_optimize_parser_rejects_retired_starting_config_flag(capsys):
    parser = argparse.ArgumentParser()
    add_starting_config_selection_options(parser)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--starting-configs-max", "60"])
    assert exc.value.code == 2
    assert "unrecognized arguments: --starting-configs-max" in capsys.readouterr().err


def test_optimize_parser_accepts_nested_bound_flags_alongside_limit_alias():
    parser = optimize.build_command_parser(
        prog="passivbot optimize",
        description="run optimizer",
        usage="%(prog)s [config_path] [options]",
        epilog="",
    )
    template_config = get_expanded_config_prototype()
    del template_config["bot"]
    keep_live_keys = {"approved_coins", "minimum_coin_age_days"}
    for key in sorted(template_config["live"]):
        if key not in keep_live_keys:
            del template_config["live"][key]
    group_map = {
        "Coin Selection": parser.add_argument_group("Coin Selection"),
        "Date Range": parser.add_argument_group("Date Range"),
        "Optimizer": parser.add_argument_group("Optimizer"),
        "Suite": parser.add_argument_group("Suite"),
        "Logging": parser.add_argument_group("Logging"),
        "Backtest Runtime": parser.add_argument_group("Backtest Runtime"),
        "Optimize Common": parser.add_argument_group("Optimize Common"),
        "Optimize Bounds": parser.add_argument_group("Optimize Bounds"),
        "Optimize Pymoo": parser.add_argument_group("Optimize Pymoo"),
        "Advanced Overrides": parser.add_argument_group("Advanced Overrides"),
    }
    optimize.add_config_arguments(
        parser,
        template_config,
        command="optimize",
        help_all=False,
        group_map=group_map,
    )
    group_map["Optimize Common"].add_argument(
        "-l",
        "--limit",
        action="append",
        dest="limit_entries",
        default=None,
        metavar="SPEC",
    )
    group_map["Optimize Common"].add_argument(
        "--clear-limits",
        action="store_true",
        dest="clear_limits",
    )

    args = parser.parse_args(
        [
            "--optimize.bounds.long.risk.total_wallet_exposure_limit_ratio",
            "0",
            "-l",
            "cagr_fraction_strategy_equity>0.0",
        ]
    )

    assert args.limit_entries == ["cagr_fraction_strategy_equity>0.0"]
    assert getattr(args, "optimize.bounds.long.risk.total_wallet_exposure_limit_ratio") == [
        0.0
    ]


def test_optimize_parser_candle_interval_short_flag_parses_as_int():
    parser = optimize.build_command_parser(
        prog="passivbot optimize",
        description="run optimizer",
        usage="%(prog)s [config_path] [options]",
        epilog="",
    )
    template_config = get_expanded_config_prototype()
    del template_config["bot"]
    keep_live_keys = {"approved_coins", "minimum_coin_age_days"}
    for key in sorted(template_config["live"]):
        if key not in keep_live_keys:
            del template_config["live"][key]
    group_map = {
        "Coin Selection": parser.add_argument_group("Coin Selection"),
        "Date Range": parser.add_argument_group("Date Range"),
        "Optimizer": parser.add_argument_group("Optimizer"),
        "Suite": parser.add_argument_group("Suite"),
        "Logging": parser.add_argument_group("Logging"),
        "Backtest Runtime": parser.add_argument_group("Backtest Runtime"),
        "Optimize Common": parser.add_argument_group("Optimize Common"),
        "Optimize Bounds": parser.add_argument_group("Optimize Bounds"),
        "Optimize Pymoo": parser.add_argument_group("Optimize Pymoo"),
        "Advanced Overrides": parser.add_argument_group("Advanced Overrides"),
    }
    optimize.add_config_arguments(
        parser,
        template_config,
        command="optimize",
        help_all=False,
        group_map=group_map,
    )

    args = parser.parse_args(["-cim", "2"])

    assert getattr(args, "backtest.candle_interval_minutes") == 2
    assert isinstance(getattr(args, "backtest.candle_interval_minutes"), int)


def test_optimize_parser_accepts_polish_bounds_mode():
    parser = optimize.build_command_parser(
        prog="passivbot optimize",
        description="run optimizer",
        usage="%(prog)s [config_path] [options]",
        epilog="",
    )
    advanced_group = parser.add_argument_group("Advanced Overrides")
    optimize.add_extra_options(advanced_group, help_all=True)

    args = parser.parse_args(
        ["--polish-bounds-fraction", "0.2", "--polish-bounds-mode", "override-all"]
    )

    assert args.polish_bounds_fraction == 0.2
    assert args.polish_bounds_mode == "override-all"
    assert "0.1 means plus/minus 10 percent" in " ".join(parser.format_help().split())


@pytest.mark.parametrize("retired_flag", ["--polish-pct", "--polish-bounds-pct"])
def test_optimize_parser_rejects_retired_percentage_polish_flags(retired_flag):
    parser = argparse.ArgumentParser()
    optimize.add_extra_options(parser, help_all=True)

    with pytest.raises(SystemExit):
        parser.parse_args([retired_flag, "0.2"])


def test_starting_configs_option_is_visible_in_default_help():
    parser = argparse.ArgumentParser()
    optimize.add_extra_options(parser, help_all=False)

    assert "-t STARTING_CONFIGS" in parser.format_help()
    assert "--start STARTING_CONFIGS" in parser.format_help()


class TestFormatObjectives:
    """Test _format_objectives function."""

    def test_empty_list(self):
        assert _format_objectives([]) == "[]"

    def test_single_value(self):
        result = _format_objectives([1.234567])
        assert result == "[1.23]"

    def test_multiple_values(self):
        result = _format_objectives([1.234, 5.678, 9.012])
        assert result == "[1.23, 5.68, 9.01]"

    def test_numpy_array(self):
        values = np.array([1.234, 5.678])
        result = _format_objectives(values)
        assert result == "[1.23, 5.68]"

    def test_large_numbers(self):
        result = _format_objectives([1234.5678])
        # 3 significant figures
        assert result == "[1.23e+03]"

    def test_small_numbers(self):
        result = _format_objectives([0.001234])
        assert result == "[0.00123]"

    def test_mixed_magnitude(self):
        result = _format_objectives([1000, 0.001, 10])
        assert result == "[1e+03, 0.001, 10]"

    def test_dict_displays_canonical_raw_suite_objectives(self):
        result = _format_objectives(
            {"cagr_fraction_strategy_equity": -0.00123, "peak_recovery_max_days_strategy_equity": 58.0},
            scoring_keys=["cagr_fraction_strategy_equity", "peak_recovery_max_days_strategy_equity"],
        )
        assert result == "[cagr_fraction_strategy_equity=-0.00123, peak_recovery_max_days_strategy_equity=58]"

    def test_dict_displays_only_selected_named_objectives(self):
        result = _format_objectives(
            {"cagr_fraction_strategy_equity": 0.00123, "pain_index_fraction_strategy_equity": 999.0},
            scoring_keys=["cagr_fraction_strategy_equity"],
        )
        assert result == "[cagr_fraction_strategy_equity=0.00123]"


class TestIndividualToConfig:
    """Test individual_to_config function."""

    def test_basic_conversion(self):
        individual = [1.0, 2.0, 3.0, 4.0]
        template = {
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 0.0, "threshold_exposure_ratio_slope": 0.0}},
                    },
                },
                "short": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 0.0, "threshold_exposure_ratio_slope": 0.0}},
                    },
                },
            },
            "optimize": _toy_optimize_bounds(
                "long_entry_initial_qty_fraction",
                "long_entry_threshold_exposure_ratio_slope",
                "short_entry_initial_qty_fraction",
                "short_entry_threshold_exposure_ratio_slope",
            ),
        }
        overrides_list = []
        mock_overrides = lambda x, y, z: y

        result = individual_to_config(
            individual, mock_overrides, overrides_list, template
        )

        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] == 1.0
        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["threshold_exposure_ratio_slope"] == 2.0
        assert result["bot"]["short"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] == 3.0
        assert result["bot"]["short"]["strategy"]["trailing_martingale"]["entry"]["threshold_exposure_ratio_slope"] == 4.0

    def test_sorted_keys(self):
        # Keys should be sorted alphabetically
        individual = [10.0, 20.0, 30.0, 40.0]
        template = {
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"threshold_exposure_ratio_slope": 0.0, "initial_qty_fraction": 0.0}},
                    },
                },
                "short": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"threshold_exposure_ratio_slope": 0.0, "initial_qty_fraction": 0.0}},
                    },
                },
            },
            "optimize": _toy_optimize_bounds(
                "long_entry_initial_qty_fraction",
                "long_entry_threshold_exposure_ratio_slope",
                "short_entry_initial_qty_fraction",
                "short_entry_threshold_exposure_ratio_slope",
            ),
        }
        overrides_list = []
        mock_overrides = lambda x, y, z: y

        result = individual_to_config(
            individual, mock_overrides, overrides_list, template
        )

        # sorted: long.strategy.trailing_martingale.entry.initial_qty_fraction, long.strategy.trailing_martingale.entry.threshold_exposure_ratio_slope, short.strategy.trailing_martingale.entry.initial_qty_fraction, short.strategy.trailing_martingale.entry.threshold_exposure_ratio_slope
        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] == 10.0
        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["threshold_exposure_ratio_slope"] == 20.0
        assert result["bot"]["short"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] == 30.0
        assert result["bot"]["short"]["strategy"]["trailing_martingale"]["entry"]["threshold_exposure_ratio_slope"] == 40.0

    def test_does_not_modify_template(self):
        individual = [1.0, 2.0, 3.0, 4.0]
        template = {
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 99.0, "threshold_exposure_ratio_slope": 99.0}},
                    },
                },
                "short": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 99.0, "threshold_exposure_ratio_slope": 99.0}},
                    },
                },
            },
            "optimize": _toy_optimize_bounds(
                "long_entry_initial_qty_fraction",
                "long_entry_threshold_exposure_ratio_slope",
                "short_entry_initial_qty_fraction",
                "short_entry_threshold_exposure_ratio_slope",
            ),
        }
        original_template = deepcopy(template)
        overrides_list = []
        mock_overrides = lambda x, y, z: y

        individual_to_config(individual, mock_overrides, overrides_list, template)

        # Template should be unchanged
        assert template == original_template

    def test_includes_hsl_memory_values_when_present_in_bounds(self):
        individual = [1.0, 2.0, 60.0, 3.0, 4.0, 0.22]
        template = {
            "bot": {
                "long": {
                    "risk": {"hsl": {"memory_ema_span_minutes": 120.0}},
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 0.0, "threshold_exposure_ratio_slope": 0.0}},
                    },
                },
                "short": {
                    "risk": {"hsl": {"drawdown_threshold_fraction": 0.25}},
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 0.0, "threshold_exposure_ratio_slope": 0.0}},
                    },
                },
            },
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_entry_initial_qty_fraction": [0.0, 10.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 10.0],
                        "short_entry_initial_qty_fraction": [0.0, 10.0],
                        "short_entry_threshold_exposure_ratio_slope": [0.0, 10.0],
                        "long_hsl_memory_ema_span_minutes": [30.0, 180.0, 5.0],
                        "short_hsl_drawdown_threshold_fraction": [0.15, 0.35, 0.01],
                    },
                ),
            },
        }
        overrides_list = []
        mock_overrides = lambda x, y, z: y

        result = individual_to_config(
            individual, mock_overrides, overrides_list, template
        )

        assert result["bot"]["long"]["risk"]["hsl"]["memory_ema_span_minutes"] == pytest.approx(60.0)
        assert result["bot"]["short"]["risk"]["hsl"]["drawdown_threshold_fraction"] == pytest.approx(0.22)

    def test_applies_optimize_fixed_runtime_overrides_without_mutating_template(self):
        individual = [1.0, 2.0, 0.25, 3.0, 4.0]
        template = {
            "bot": {
                "long": {
                    "risk": {"hsl": {"drawdown_threshold_fraction": 0.2, "cooldown_after_red_minutes": 0.3}},
                    "hsl_cooldown_minutes_after_red": 0.3,
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 0.0, "threshold_exposure_ratio_slope": 0.0}},
                    },
                },
                "short": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 0.0, "threshold_exposure_ratio_slope": 0.0}},
                    },
                },
            },
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_entry_initial_qty_fraction": [0.0, 10.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 10.0],
                        "short_entry_initial_qty_fraction": [0.0, 10.0],
                        "short_entry_threshold_exposure_ratio_slope": [0.0, 10.0],
                        "long_hsl_drawdown_threshold_fraction": [0.15, 0.35, 0.01],
                    },
                ),
                "fixed_runtime_overrides": {"bot.long.risk.hsl.cooldown_after_red_minutes": 1.0},
            },
        }
        original_template = deepcopy(template)
        result = individual_to_config(individual, lambda x, y, z: y, [], template)

        assert result["bot"]["long"]["risk"]["hsl"]["drawdown_threshold_fraction"] == pytest.approx(0.25)
        assert result["bot"]["long"]["risk"]["hsl"][
            "cooldown_after_red_minutes"
        ] == pytest.approx(1.0)
        assert result["bot"]["long"]["risk"]["hsl"]["drawdown_threshold_fraction"] == pytest.approx(0.25)
        assert result["bot"]["long"]["risk"]["hsl"][
            "cooldown_after_red_minutes"
        ] == pytest.approx(1.0)
        assert template == original_template

    def test_mirror_short_from_long_override(self):
        individual = [
            0.018,
            100.0,
            570.0,
            0.015,
            0.7,
            0.47,
            0.011,
            63.0,
            636.0,
            0.0095,
            0.33,
            0.19,
        ]
        template = {
            "live": {},
            "bot": {
                "long": {
                    "risk": {
                        "max_positions": 1,
                        "total_wallet_exposure_limit_ratio": 0.55,
                        "hsl": {"enabled": False, "drawdown_threshold_fraction": 0.2},
                        "unstuck": {"loss_allowance_fraction": 0.05, "ema_distance_fraction": -0.05},
                    },
                    "forager": {
                        "volume_ema_span_minutes": 520,
                        "log_range_ema_span_minutes": 225,
                        "volume_drop_pct": 0.57,
                        "score_weights": {
                            "rms_directionality": 0.0,
                            "volume": 0.0,
                            "ema_readiness": 0.0,
                            "log_range": 1.0,
                        },
                    },
                    "strategy": {
                        "ema_anchor": {
                            "base_qty_fraction": 0.012,
                            "ema_span_0_minutes": 72.0,
                            "ema_span_1_minutes": 432.0,
                            "offset_base": 0.009,
                            "inventory_offset_exposure_coefficient": 0.4,
                        }
                    },
                },
                "short": {
                    "forager_score_weights": {
                        "volume": 0.9,
                        "ema_readiness": 0.05,
                        "volatility": 0.05,
                    },
                    "risk": {
                        "max_positions": 3,
                        "total_wallet_exposure_limit_ratio": 0.25,
                        "hsl": {"enabled": True, "drawdown_threshold_fraction": 0.1},
                        "unstuck": {"loss_allowance_fraction": 0.11, "ema_distance_fraction": -0.11},
                    },
                    "forager": {
                        "volume_ema_span_minutes": 360,
                        "log_range_ema_span_minutes": 10,
                        "volume_drop_pct": 0.5,
                        "score_weights": {
                            "rms_directionality": 0.0,
                            "volume": 0.2,
                            "ema_readiness": 0.3,
                            "log_range": 0.5,
                        },
                    },
                    "strategy": {
                        "ema_anchor": {
                            "base_qty_fraction": 0.004,
                            "ema_span_0_minutes": 48.0,
                            "ema_span_1_minutes": 288.0,
                            "offset_base": 0.02,
                            "inventory_offset_exposure_coefficient": 0.2,
                        }
                    },
                },
                "portfolio": {"strategy_kind": "ema_anchor"},
            },
            "optimize": {
                "enable_overrides": ["mirror_short_from_long"],
                "bounds": {
                    "long": {
                        "risk": {"total_wallet_exposure_limit_ratio": [0.35, 0.8, 0.01]},
                        "strategy": {
                            "ema_anchor": {
                                "base_qty_fraction": [0.006, 0.03, 0.0005],
                                "ema_span_0_minutes": [48, 120, 1],
                                "ema_span_1_minutes": [288, 720, 1],
                                "offset_base": [0.006, 0.02, 0.0005],
                                "inventory_offset_exposure_coefficient": [0.2, 0.8, 0.01],
                            }
                        },
                    },
                    "short": {
                        "risk": {"total_wallet_exposure_limit_ratio": [0.15, 0.5, 0.01]},
                        "strategy": {
                            "ema_anchor": {
                                "base_qty_fraction": [0.004, 0.02, 0.0005],
                                "ema_span_0_minutes": [48, 120, 1],
                                "ema_span_1_minutes": [288, 720, 1],
                                "offset_base": [0.007, 0.02, 0.0005],
                                "inventory_offset_exposure_coefficient": [0.2, 0.8, 0.01],
                            }
                        },
                    },
                },
            },
        }
        template["bot"]["long"]["enabled"] = True
        template["bot"]["short"]["enabled"] = True

        for side in ("long", "short"):
            template["bot"][side]["risk"]["hsl"] = {
                **get_expanded_config_prototype()["bot"][side]["risk"]["hsl"],
                **template["bot"][side]["risk"]["hsl"],
            }
        result = individual_to_config(
            individual,
            optimize.optimizer_overrides,
            ["mirror_short_from_long"],
            template,
        )

        assert result["bot"]["short"]["risk"] == result["bot"]["long"]["risk"]
        assert result["bot"]["short"]["forager"] == result["bot"]["long"]["forager"]
        assert result["bot"]["short"]["risk"]["hsl"] == result["bot"]["long"]["risk"]["hsl"]
        assert result["bot"]["short"]["risk"]["unstuck"] == result["bot"]["long"]["risk"]["unstuck"]
        assert (
            result["bot"]["short"]["strategy"]["ema_anchor"]
            == result["bot"]["long"]["strategy"]["ema_anchor"]
        )
        assert (
            result["bot"]["short"]["risk"]["max_positions"]
            == result["bot"]["long"]["risk"]["max_positions"]
        )
        assert (
            result["bot"]["short"]["risk"]["total_wallet_exposure_limit_ratio"]
            == result["bot"]["long"]["risk"]["total_wallet_exposure_limit_ratio"]
        )
        assert (
            result["bot"]["short"]["forager"]["score_weights"]
            == result["bot"]["long"]["forager"]["score_weights"]
        )

    def test_mirror_short_from_long_override_supports_trailing_martingale(self):
        config = {
            "live": {},
            "bot": {
                "long": {
                    "risk": {"max_positions": 1, "total_wallet_exposure_limit_ratio": 0.9},
                    "forager": {
                        "volume_ema_span_minutes": 520,
                        "log_range_ema_span_minutes": 225,
                        "score_weights": {
                            "volume": 0.0,
                            "ema_readiness": 0.0,
                            "log_range": 1.0,
                        },
                    },
                    "strategy": {
                        "trailing_martingale": {"ema_span_0_minutes": 100.0},
                        "ema_anchor": {"ema_span_0_minutes": 999.0},
                    },
                },
                "short": {
                    "risk": {"max_positions": 2, "total_wallet_exposure_limit_ratio": 0.1},
                    "forager": {
                        "volume_ema_span_minutes": 10,
                        "log_range_ema_span_minutes": 20,
                        "score_weights": {
                            "volume": 0.1,
                            "ema_readiness": 0.2,
                            "log_range": 0.7,
                        },
                    },
                    "strategy": {
                        "trailing_martingale": {"ema_span_0_minutes": 200.0},
                        "ema_anchor": {"ema_span_0_minutes": 123.0},
                    },
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        result = optimize.optimizer_overrides(
            ["mirror_short_from_long"], deepcopy(config), None
        )

        assert result["bot"]["short"]["risk"] == result["bot"]["long"]["risk"]
        assert result["bot"]["short"]["forager"] == result["bot"]["long"]["forager"]
        assert (
            result["bot"]["short"]["strategy"]["trailing_martingale"]
            == result["bot"]["long"]["strategy"]["trailing_martingale"]
        )
        assert result["bot"]["short"]["strategy"]["ema_anchor"] == {"ema_span_0_minutes": 123.0}

    @pytest.mark.parametrize(
        ("strategy_kind", "bound_key", "expected_path", "new_value"),
        [
            (
                "trailing_martingale",
                "long_entry_threshold_base",
                (
                    "bot",
                    "long",
                    "strategy",
                    "trailing_martingale",
                    "entry",
                    "threshold_base",
                ),
                0.0123,
            ),
            (
                "ema_anchor",
                "long_offset_base",
                ("bot", "long", "strategy", "ema_anchor", "offset_base"),
                0.0045,
            ),
        ],
    )
    def test_strategy_override_survives_optimizer_round_trip_without_inactive_tree(
        self, strategy_kind, bound_key, expected_path, new_value
    ):
        template = {
            "config_version": get_expanded_config_prototype()["config_version"],
            "live": {},
            "bot": {
                "long": {
                    "risk": {"max_positions": 1, "total_wallet_exposure_limit_ratio": 1.0},
                    "strategy": {strategy_kind: {}},
                },
                "short": {
                    "risk": {"max_positions": 0, "total_wallet_exposure_limit_ratio": 0.0},
                    "strategy": {strategy_kind: {}},
                },
                "portfolio": {"strategy_kind": strategy_kind},
            },
            "optimize": {
                "bounds": _bounds_from_flat({bound_key: [new_value, new_value]}, strategy_kind)
            },
        }
        prepared = prepare_config(
            template, verbose=False, target="canonical", runtime=None
        )
        key_paths = get_optimization_key_paths(prepared)
        target_idx = next(idx for idx, (_, path) in enumerate(key_paths) if path == expected_path)
        individual = []
        for _, path in key_paths:
            target = prepared
            for part in path:
                target = target[part]
            individual.append(target)
        individual[target_idx] = new_value

        result = individual_to_config(
            individual, optimize.optimizer_overrides, [], prepared, key_paths=key_paths
        )

        target = result
        for part in expected_path:
            target = target[part]
        assert target == pytest.approx(new_value)
        assert set(result["bot"]["long"]["strategy"]) == {strategy_kind}

    def test_lossless_close_trailing_override_supports_trailing_martingale_shape(self):
        config = load_prepared_config(
            "configs/examples/default_trailing_martingale_long.json",
            verbose=False,
        )
        long_strategy = config["bot"]["long"]["strategy"]["trailing_martingale"]
        long_strategy["close"]["threshold_base"] = 0.001
        long_strategy["close"]["retracement_base"] = 0.004

        result = optimize.optimizer_overrides(
            ["lossless_close_trailing"], deepcopy(config), "long"
        )
        strategy = result["bot"]["long"]["strategy"]["trailing_martingale"]

        assert strategy["close"]["threshold_base"] == pytest.approx(0.004)
        assert strategy["close"]["retracement_base"] == pytest.approx(0.004)

    def test_optimizer_overrides_reject_unknown_names(self):
        with pytest.raises(ValueError, match="Unknown optimize.enable_overrides value"):
            optimize.validate_optimizer_overrides(
                ["mirror_short_from_long", "typo_override"]
            )

    @pytest.mark.parametrize("override", ["forward_tp_grid", "backward_tp_grid"])
    def test_removed_v7_optimizer_overrides_are_rejected(self, override):
        config = get_expanded_config_prototype()
        with pytest.raises(ValueError, match="Unknown optimize.enable_overrides value"):
            optimize.optimizer_overrides([override], config, "long")

    def test_accepts_precomputed_key_paths(self):
        individual = [10.0, 20.0, 30.0, 40.0]
        template = {
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"threshold_exposure_ratio_slope": 0.0, "initial_qty_fraction": 0.0}},
                    },
                },
                "short": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"threshold_exposure_ratio_slope": 0.0, "initial_qty_fraction": 0.0}},
                    },
                },
            },
            "optimize": _toy_optimize_bounds(
                "long_entry_initial_qty_fraction",
                "long_entry_threshold_exposure_ratio_slope",
                "short_entry_initial_qty_fraction",
                "short_entry_threshold_exposure_ratio_slope",
            ),
        }
        key_paths = get_optimization_key_paths(template)

        result = individual_to_config(
            individual,
            lambda x, y, z: y,
            [],
            template,
            key_paths=key_paths,
        )

        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] == 10.0
        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["threshold_exposure_ratio_slope"] == 20.0
        assert result["bot"]["short"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] == 30.0
        assert result["bot"]["short"]["strategy"]["trailing_martingale"]["entry"]["threshold_exposure_ratio_slope"] == 40.0

    def test_preserves_zero_base_close_retracement_params_in_config(self):
        template = _independent_close_fixture()
        template["optimize"]["bounds"]["long"]["strategy"]["trailing_martingale"][
            "close"
        ]["retracement_base"] = [0.0, 0.01, 0.00001]
        template = prepare_config(template, verbose=False)
        shape = build_optimization_shape(template)
        vector = config_to_individual(template, shape.bounds, optimization_shape=shape)
        key_to_idx = _shape_indices_with_native_ids(template, shape)

        vector[key_to_idx["long_close_retracement_base"]] = 0.0
        vector[key_to_idx["long_close_retracement_log_range_1h_slope"]] = 0.37
        vector[key_to_idx["long_close_retracement_log_range_1m_slope"]] = 0.38
        vector[key_to_idx["long_close_threshold_log_range_1h_slope"]] = 9.0

        result = individual_to_config(
            vector,
            optimize.optimizer_overrides,
            [],
            template,
            key_paths=shape.key_paths,
        )
        close = result["bot"]["long"]["strategy"]["trailing_martingale"]["close"]

        assert close["retracement_base"] == pytest.approx(0.0)
        assert close["retracement_log_range_1h_slope"] == pytest.approx(0.37)
        assert close["retracement_log_range_1m_slope"] == pytest.approx(0.38)
        assert close["threshold_log_range_1h_slope"] == pytest.approx(9.0)

    def test_preserves_zero_base_close_retracement_params_in_vector_for_dedupe(self):
        template = _independent_close_fixture()
        template["optimize"]["bounds"]["long"]["strategy"]["trailing_martingale"][
            "close"
        ]["retracement_base"] = [0.0, 0.01, 0.00001]
        template["bot"]["short"].setdefault("risk", {})["max_positions"] = 1.0
        template["bot"]["short"]["risk"]["total_wallet_exposure_limit_ratio"] = 1.0
        template["bot"]["short"]["enabled"] = True
        template["optimize"]["bounds"]["short"]["strategy"]["trailing_martingale"][
            "close"
        ]["retracement_log_range_1h_slope"] = [0.01, 70.0, 0.01]
        template["optimize"]["bounds"]["short"].setdefault("risk", {})["max_positions"] = [1.0, 1.0]
        template["optimize"]["bounds"]["short"]["risk"][
            "total_wallet_exposure_limit_ratio"
        ] = [
            1.0,
            3.0,
            0.01,
        ]
        template = prepare_config(template, verbose=False)
        shape = build_optimization_shape(template)
        vector = config_to_individual(template, shape.bounds, optimization_shape=shape)
        key_to_idx = _shape_indices_with_native_ids(template, shape)

        vector[key_to_idx["long_close_retracement_base"]] = 0.0
        vector[key_to_idx["long_close_retracement_log_range_1h_slope"]] = 0.37
        vector[key_to_idx["long_close_retracement_log_range_1m_slope"]] = 0.38
        vector[key_to_idx["short_close_retracement_base"]] = 0.002
        vector[key_to_idx["short_close_retracement_log_range_1h_slope"]] = 71.0

        config = _canonicalize_optimizer_individual(
            vector,
            template,
            shape.bounds,
            shape.sig_digits,
            shape.key_paths,
            [],
        )
        long_close = config["bot"]["long"]["strategy"]["trailing_martingale"]["close"]
        short_close = config["bot"]["short"]["strategy"]["trailing_martingale"]["close"]

        assert vector[key_to_idx["long_close_retracement_base"]] == pytest.approx(
            0.0
        )
        assert vector[
            key_to_idx["long_close_retracement_log_range_1h_slope"]
        ] == pytest.approx(0.37)
        assert vector[
            key_to_idx["long_close_retracement_log_range_1m_slope"]
        ] == pytest.approx(0.38)
        assert vector[key_to_idx["short_close_retracement_base"]] == pytest.approx(
            0.002
        )
        assert vector[
            key_to_idx["short_close_retracement_log_range_1h_slope"]
        ] == pytest.approx(70.0)
        assert long_close["retracement_base"] == pytest.approx(0.0)
        assert short_close["retracement_log_range_1h_slope"] == pytest.approx(70.0)

    def test_anchored_fine_tune_materializes_fixed_values_from_anchor(self):
        template = {
            "live": {},
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"initial_qty_fraction": 0.1, "threshold_exposure_ratio_slope": 0.2}
                        }
                    }
                },
                "short": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"initial_qty_fraction": 0.3, "threshold_exposure_ratio_slope": 0.4}
                        }
                    }
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
            "backtest": {"start_date": "2024-01-01"},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_n_positions": [1.0, 1.0],
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 1.0],
                        "long_total_wallet_exposure_limit_ratio": [1.0, 1.0],
                        "short_n_positions": [0.0, 0.0],
                        "short_total_wallet_exposure_limit_ratio": [0.0, 0.0],
                    }
                )
            },
            ANCHOR_PLAN_KEY: {
                "anchors": [
                    {
                        "source": "anchor0.json",
                        "seed_bot": {
                            "long": {
                                "strategy": {
                                    "trailing_martingale": {
                                        "entry": {
                                            "initial_qty_fraction": 0.11,
                                            "threshold_exposure_ratio_slope": 0.22,
                                        }
                                    }
                                }
                            },
                            "short": {
                                "strategy": {
                                    "trailing_martingale": {
                                        "entry": {
                                            "initial_qty_fraction": 0.33,
                                            "threshold_exposure_ratio_slope": 0.44,
                                        }
                                    }
                                }
                            },
                        },
                        "fixed_values": [
                            {
                                "key": "long_entry_threshold_exposure_ratio_slope",
                                "path": [
                                    "bot",
                                    "long",
                                    "strategy",
                                    "trailing_martingale",
                                    "entry",
                                    "threshold_exposure_ratio_slope",
                                ],
                                "value": 0.22,
                            }
                        ],
                    },
                    {
                        "source": "anchor1.json",
                        "seed_bot": {
                            "long": {
                                "strategy": {
                                    "trailing_martingale": {
                                        "entry": {
                                            "initial_qty_fraction": 0.55,
                                            "threshold_exposure_ratio_slope": 0.66,
                                        }
                                    }
                                }
                            },
                            "short": {
                                "strategy": {
                                    "trailing_martingale": {
                                        "entry": {
                                            "initial_qty_fraction": 0.77,
                                            "threshold_exposure_ratio_slope": 0.88,
                                        }
                                    }
                                }
                            },
                        },
                        "fixed_values": [
                            {
                                "key": "long_entry_threshold_exposure_ratio_slope",
                                "path": [
                                    "bot",
                                    "long",
                                    "strategy",
                                    "trailing_martingale",
                                    "entry",
                                    "threshold_exposure_ratio_slope",
                                ],
                                "value": 0.66,
                            }
                        ],
                    },
                ],
                "fixed_keys": ["long_entry_threshold_exposure_ratio_slope"],
                "key_paths": [
                    [
                        "bot",
                        "long",
                        "strategy",
                        "trailing_martingale",
                        "entry",
                        "initial_qty_fraction",
                    ]
                ],
                "tunable_keys": ["long_entry_initial_qty_fraction"],
            },
        }

        result = individual_to_config([1.0, 0.9], lambda x, y, z: y, [], template)

        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] == pytest.approx(0.9)
        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["threshold_exposure_ratio_slope"] == pytest.approx(0.66)
        assert result["bot"]["short"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] == pytest.approx(0.3)
        assert result["backtest"]["start_date"] == "2024-01-01"
        assert result["_optimizer_anchor"]["id"] == 1
        assert result["_optimizer_anchor"]["source"] == "anchor1.json"
        assert ANCHOR_PLAN_KEY not in result

    def test_anchored_build_optimizer_max_config_uses_filtered_shape(self):
        template = {
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 0.25, "threshold_exposure_ratio_slope": 0.75}},
                    },
                    "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                },
                "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
            },
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_n_positions": [1.0, 1.0],
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 1.0],
                        "long_total_wallet_exposure_limit_ratio": [1.0, 1.0],
                        "short_n_positions": [0.0, 0.0],
                        "short_total_wallet_exposure_limit_ratio": [0.0, 0.0],
                    },
                ),
            },
            ANCHOR_PLAN_KEY: {
                "anchors": [
                    {
                        "source": "anchor0.json",
                        "seed_bot": {
                            "long": {
                                "strategy": {
                                    "trailing_martingale": {"entry": {"initial_qty_fraction": 0.1, "threshold_exposure_ratio_slope": 0.2}},
                                },
                                "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                            },
                            "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                        },
                        "fixed_values": [
                            {
                                "key": "long_entry_threshold_exposure_ratio_slope",
                                "path": [
                                    "bot",
                                    "long",
                                    "strategy",
                                    "trailing_martingale",
                                    "entry",
                                    "threshold_exposure_ratio_slope",
                                ],
                                "value": 0.2,
                            },
                        ],
                    },
                    {
                        "source": "anchor1.json",
                        "seed_bot": {
                            "long": {
                                "strategy": {
                                    "trailing_martingale": {"entry": {"initial_qty_fraction": 0.3, "threshold_exposure_ratio_slope": 0.4}},
                                },
                                "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                            },
                            "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                        },
                        "fixed_values": [
                            {
                                "key": "long_entry_threshold_exposure_ratio_slope",
                                "path": [
                                    "bot",
                                    "long",
                                    "strategy",
                                    "trailing_martingale",
                                    "entry",
                                    "threshold_exposure_ratio_slope",
                                ],
                                "value": 0.4,
                            },
                        ],
                    },
                ],
                "fixed_keys": ["long_entry_threshold_exposure_ratio_slope"],
                "key_paths": [["bot", "long", "strategy", "trailing_martingale", "entry", "initial_qty_fraction"]],
                "tunable_keys": ["long_entry_initial_qty_fraction"],
            },
        }
        template["bot"]["long"]["enabled"] = True
        template["bot"]["short"]["enabled"] = True

        result = build_optimizer_max_config(template)

        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] == pytest.approx(1.0)
        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["threshold_exposure_ratio_slope"] == pytest.approx(0.4)
        assert result["_optimizer_anchor"]["id"] == 1


class TestConfigToIndividual:
    """Test config_to_individual function."""

    def test_basic_conversion(self):
        config = {
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 1.5, "threshold_exposure_ratio_slope": 2.5}},
                    },
                },
                "short": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 3.5, "threshold_exposure_ratio_slope": 4.5}},
                    },
                },
            },
            "optimize": _toy_optimize_bounds(
                "long_entry_initial_qty_fraction",
                "long_entry_threshold_exposure_ratio_slope",
                "short_entry_initial_qty_fraction",
                "short_entry_threshold_exposure_ratio_slope",
            ),
        }
        bounds = [Bound(0.0, 10.0) for _ in range(4)]
        sig_digits = 6

        result = config_to_individual(config, bounds, sig_digits)

        # Values should be extracted in sorted order
        assert len(result) == 4
        assert result[0] == pytest.approx(1.5)
        assert result[1] == pytest.approx(2.5)
        assert result[2] == pytest.approx(3.5)
        assert result[3] == pytest.approx(4.5)

    def test_sorted_key_order(self):
        config = {
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"threshold_exposure_ratio_slope": 100.0, "initial_qty_fraction": 200.0}},
                    },
                },
                "short": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"threshold_exposure_ratio_slope": 300.0, "initial_qty_fraction": 400.0}},
                    },
                },
            },
            "optimize": _toy_optimize_bounds(
                "long_entry_initial_qty_fraction",
                "long_entry_threshold_exposure_ratio_slope",
                "short_entry_initial_qty_fraction",
                "short_entry_threshold_exposure_ratio_slope",
            ),
        }
        bounds = [Bound(0.0, 1000.0)] * 4
        sig_digits = 6

        result = config_to_individual(config, bounds, sig_digits)

        # Order: long.strategy.trailing_martingale.entry.initial_qty_fraction, long.strategy.trailing_martingale.entry.threshold_exposure_ratio_slope, short.strategy.trailing_martingale.entry.initial_qty_fraction, short.strategy.trailing_martingale.entry.threshold_exposure_ratio_slope
        assert result[0] == pytest.approx(200.0)
        assert result[1] == pytest.approx(100.0)
        assert result[2] == pytest.approx(400.0)
        assert result[3] == pytest.approx(300.0)

    def test_appends_hsl_memory_values_when_present_in_bounds(self):
        config = {
            "bot": {
                "long": {
                    "risk": {"hsl": {"memory_ema_span_minutes": 60.0}},
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 1.0, "threshold_exposure_ratio_slope": 2.0}},
                    },
                },
                "short": {
                    "risk": {"hsl": {"drawdown_threshold_fraction": 0.22}},
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 3.0, "threshold_exposure_ratio_slope": 4.0}},
                    },
                },
            },
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_entry_initial_qty_fraction": [0.0, 1000.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 1000.0],
                        "short_entry_initial_qty_fraction": [0.0, 1000.0],
                        "short_entry_threshold_exposure_ratio_slope": [0.0, 1000.0],
                        "long_hsl_memory_ema_span_minutes": [30.0, 180.0, 5.0],
                        "short_hsl_drawdown_threshold_fraction": [0.15, 0.35, 0.01],
                    },
                ),
            },
        }
        bounds = [Bound(0.0, 1000.0)] * 6
        sig_digits = 6

        result = config_to_individual(config, bounds, sig_digits)

        assert result == pytest.approx([1.0, 2.0, 60.0, 3.0, 4.0, 0.22])

    def test_uses_precomputed_key_paths(self):
        config = {
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 1.5, "threshold_exposure_ratio_slope": 2.5}},
                    },
                },
                "short": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 3.5, "threshold_exposure_ratio_slope": 4.5}},
                    },
                },
            },
        }
        bounds = [Bound(0.0, 10.0) for _ in range(4)]
        key_paths = [
            (
                "long_entry_threshold_exposure_ratio_slope",
                ("bot", "long", "strategy", "trailing_martingale", "entry", "threshold_exposure_ratio_slope"),
            ),
            (
                "long_entry_initial_qty_fraction",
                ("bot", "long", "strategy", "trailing_martingale", "entry", "initial_qty_fraction"),
            ),
            (
                "short_entry_threshold_exposure_ratio_slope",
                ("bot", "short", "strategy", "trailing_martingale", "entry", "threshold_exposure_ratio_slope"),
            ),
            (
                "short_entry_initial_qty_fraction",
                ("bot", "short", "strategy", "trailing_martingale", "entry", "initial_qty_fraction"),
            ),
        ]

        result = config_to_individual(config, bounds, sig_digits=6, key_paths=key_paths)

        assert result == pytest.approx([2.5, 1.5, 4.5, 3.5])

    def test_uses_optimization_shape(self):
        config = _ema_anchor_optimizer_config()
        shape = build_optimization_shape(config)

        result = config_to_individual(config, shape.bounds, optimization_shape=shape)

        assert len(result) == len(shape.bounds)

    def test_uses_anchor_id_with_anchored_optimization_shape(self):
        config = {
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 0.25, "threshold_exposure_ratio_slope": 0.75}},
                    },
                    "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                },
                "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
            },
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_n_positions": [1.0, 1.0],
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 1.0],
                        "long_total_wallet_exposure_limit_ratio": [1.0, 1.0],
                        "short_n_positions": [0.0, 0.0],
                        "short_total_wallet_exposure_limit_ratio": [0.0, 0.0],
                    },
                ),
            },
            ANCHOR_PLAN_KEY: {
                "anchors": [
                    {
                        "bot": {
                            "long": {
                                "strategy": {
                                    "trailing_martingale": {"entry": {"initial_qty_fraction": 0.1, "threshold_exposure_ratio_slope": 0.2}},
                                },
                                "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                            },
                            "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                        },
                    },
                ],
                "fixed_keys": ["long_entry_threshold_exposure_ratio_slope"],
                "key_paths": [["bot", "long", "strategy", "trailing_martingale", "entry", "initial_qty_fraction"]],
                "tunable_keys": ["long_entry_initial_qty_fraction"],
            },
        }
        config["bot"]["long"]["enabled"] = True
        config["bot"]["short"]["enabled"] = True
        shape = build_optimization_shape(config)

        result = config_to_individual(
            config, shape.bounds, optimization_shape=shape, anchor_id=3
        )

        assert shape.key_paths[0][0] == ANCHOR_GENE_KEY
        assert [key for key, _ in shape.key_paths] == [ANCHOR_GENE_KEY, "long_entry_initial_qty_fraction"]
        assert result == pytest.approx([0.0, 0.25])


class TestValidateArray:
    """Test validate_array function."""

    def test_valid_array(self):
        arr = np.array([1.0, 2.0, 3.0])
        # Should not raise
        validate_array(arr, "test_array")

    def test_array_with_nan_allowed(self):
        arr = np.array([1.0, np.nan, 3.0])
        # Should not raise when allow_nan=True (default)
        validate_array(arr, "test_array", allow_nan=True)

    def test_array_with_nan_not_allowed(self):
        arr = np.array([1.0, np.nan, 3.0])
        with pytest.raises(ValueError, match="contains NaN values"):
            validate_array(arr, "test_array", allow_nan=False)

    def test_array_with_inf_raises(self):
        arr = np.array([1.0, np.inf, 3.0])
        with pytest.raises(ValueError, match="contains inf values"):
            validate_array(arr, "test_array")

    def test_array_with_neg_inf_raises(self):
        arr = np.array([1.0, -np.inf, 3.0])
        with pytest.raises(ValueError, match="contains inf values"):
            validate_array(arr, "test_array")

    def test_array_all_nan_raises(self):
        arr = np.array([np.nan, np.nan, np.nan])
        with pytest.raises(ValueError, match="is entirely NaN"):
            validate_array(arr, "test_array", allow_nan=True)

    def test_2d_array(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        # Should not raise
        validate_array(arr, "test_array")

    def test_empty_array_raises(self):
        # Empty array is treated as "all NaN"
        arr = np.array([])
        with pytest.raises(ValueError, match="is entirely NaN"):
            validate_array(arr, "test_array")

    def test_register_exchange_data_preserves_contiguous_arrays_before_shared_copy(
        self,
    ):
        """Registration keeps contiguous inputs and can report an uncached replay."""
        class RecordingArrayManager:
            def __init__(self):
                self.arrays = []

            def create_from(self, array):
                self.arrays.append(array)
                return object(), array

        hlcvs = np.zeros((4, 2, 5), dtype=np.float64, order="C")
        btc_usd_prices = np.ones(4, dtype=np.float64)
        timestamps = np.arange(4, dtype=np.int64)
        mss = {"BTC": {"first_valid_index": 0, "last_valid_index": 3}}
        config = {"backtest": {"coins": {}, "candle_interval_minutes": 1}}
        manager = RecordingArrayManager()
        report = {"datasets": []}

        with patch("optimize._stamp_optimizer_warmup"):
            _register_exchange_data(
                "binance",
                (["BTC"], hlcvs, mss, None, None, btc_usd_prices, timestamps),
                config,
                msss={},
                hlcvs_specs={},
                btc_usd_specs={},
                timestamps_dict={},
                array_manager=manager,
                preparation_report=report,
            )

        assert manager.arrays[0] is hlcvs
        assert manager.arrays[1] is btc_usd_prices
        assert report["datasets"][0]["cache_dir"] is None
        assert report["datasets"][0]["manifest_present"] is False
        assert report["datasets"][0]["manifest_sha256"] is None

    @pytest.mark.parametrize("prices,collateral,valid", [
        ([np.nan] * 4, 0.0, True),
        ([np.nan] * 4, -0.5, True),
        ([np.nan] * 4, 0.5, False),
        ([1.0, np.nan, 1.0, 1.0], 0.0, False),
        ([0.0] * 4, 0.0, False),
        ([np.inf] * 4, 0.0, False),
    ])
    def test_register_exchange_data_optional_btc(self, prices, collateral, valid):
        """Optimizer transport preserves optional absence and rejects invalid conversions."""
        class ArrayManager:
            def create_from(self, array):
                return object(), array

        config = {"backtest": {"coins": {}, "candle_interval_minutes": 1,
                               "btc_collateral_target_ratio": collateral}}
        prepared = (["ETH"], np.ones((4, 1, 4)), {}, None, None,
                    np.array(prices), np.arange(4, dtype=np.int64) * 60000)
        with patch("optimize._stamp_optimizer_warmup"), patch("optimize.validate_optimizer_dataset_intervals"):
            def register():
                return _register_exchange_data(
                    "binance", prepared, config, msss={}, hlcvs_specs={},
                    btc_usd_specs={}, timestamps_dict={}, array_manager=ArrayManager())
            if valid:
                assert register()[0] == ["ETH"]
            else:
                with pytest.raises(ValueError, match="btc_usd_data"):
                    register()

    def test_register_exchange_data_preserves_gpu_nan_gaps_through_aggregation(self):
        class RecordingArrayManager:
            def __init__(self):
                self.arrays = []

            def create_from(self, array):
                self.arrays.append(array)
                return object(), array

        hlcvs = np.tile(
            np.array([10.0, 8.0, 9.0, 1.0], dtype=np.float64),
            (6, 1, 1),
        )
        hlcvs[0, 0] = np.nan
        hlcvs[2:4, 0] = np.nan
        btc_usd_prices = np.ones(6, dtype=np.float64)
        timestamps = np.arange(6, dtype=np.int64) * 60_000
        mss = {"BTC": {"first_valid_index": 0, "last_valid_index": 5}}
        config = {"backtest": {"coins": {}, "candle_interval_minutes": 2}}
        manager = RecordingArrayManager()

        with patch("optimize._stamp_optimizer_warmup"), patch("optimize.validate_optimizer_dataset_intervals"):
            _register_exchange_data(
                "binance",
                (["BTC"], hlcvs, mss, None, None, btc_usd_prices, timestamps),
                config,
                msss={},
                hlcvs_specs={},
                btc_usd_specs={},
                timestamps_dict={},
                array_manager=manager,
                preserve_internal_nan_gaps=True,
            )

        aggregated = manager.arrays[0]
        np.testing.assert_allclose(aggregated[0, 0], [10.0, 8.0, 9.0, 1.0])
        assert np.isnan(aggregated[1, 0, :3]).all()
        assert aggregated[1, 0, 3] == 0.0
        np.testing.assert_allclose(aggregated[2, 0], [10.0, 8.0, 9.0, 2.0])

    def test_register_exchange_data_propagates_dataset_replay_policy_without_bot_gates(
        self,
    ):
        class RecordingArrayManager:
            def create_from(self, array):
                return object(), array

        hlcvs = np.zeros((3, 2, 5), dtype=np.float64)
        btc_usd_prices = np.ones(3, dtype=np.float64)
        timestamps = np.array(
            [1735689600000, 1735776000000, 1735862400000], dtype=np.int64
        )
        override_meta = {
            "dataset_override": True,
            "dataset_override_mode": "dataset",
            "effective_side_membership": {
                "long": ["BTC", "ETH"],
                "short": ["ETH"],
            },
            "effective_requested_start_ts": 1735776000000,
            "effective_end_ts": 1735862400000,
        }
        mss = {
            "BTC": {"first_valid_index": 0, "last_valid_index": 2},
            "ETH": {"first_valid_index": 0, "last_valid_index": 2},
            "__meta__": override_meta,
        }
        original_bot = {
            "long": {"risk": {"max_positions": 0, "total_wallet_exposure_limit_ratio": 0.0}},
            "short": {"risk": {"max_positions": 1, "total_wallet_exposure_limit_ratio": 1.0}},
        }
        config = {
            "backtest": {
                "cache_dir": {},
                "candle_interval_minutes": 1,
                "coins": {},
                "end_date": "2025-12-31",
                "start_date": "2024-01-01",
            },
            "bot": deepcopy(original_bot),
            "live": {},
        }
        cache_dir = Path("/prepared/dataset")

        with patch("optimize._stamp_optimizer_warmup"):
            _register_exchange_data(
                "binance",
                (
                    ["BTC", "ETH"],
                    hlcvs,
                    mss,
                    None,
                    cache_dir,
                    btc_usd_prices,
                    timestamps,
                ),
                config,
                msss={},
                hlcvs_specs={},
                btc_usd_specs={},
                timestamps_dict={},
                array_manager=RecordingArrayManager(),
            )

        assert (
            require_side_universe_sources(config, 'approved_coins')
            == override_meta["effective_side_membership"]
        )
        assert config["backtest"]["start_date"] == "2025-01-02T00:00:00"
        assert config["backtest"]["end_date"] == "2025-01-03T00:00:00"
        assert config["backtest"]["cache_dir"]["binance"] == str(cache_dir)
        assert config["backtest"]["coins"]["binance"] == ["BTC", "ETH"]
        assert config["_hlcvs_dataset_override_meta"] == override_meta
        assert config["_hlcvs_dataset_override_meta"] is not override_meta
        assert {side: config["bot"][side]["risk"] for side in ("long", "short")} == {
            side: original_bot[side]["risk"] for side in ("long", "short")
        }


class TestApplyPolishBounds:
    """Test apply_polish_bounds function."""

    def test_nested_bounds_center_on_current_config_values(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": {
                    "long": {
                        "strategy": {
                            "trailing_martingale": {
                                "entry": {"threshold_base": [0.01, 0.1, 0.001]},
                                "close": {"threshold_exposure_ratio_slope": [-1.0, 1.0]},
                            }
                        }
                    }
                }
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"threshold_base": 0.05},
                            "close": {"threshold_exposure_ratio_slope": -0.0796},
                        }
                    }
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_polish_bounds(config, 0.2)

        long_tm_bounds = config["optimize"]["bounds"]["long"]["strategy"][
            "trailing_martingale"
        ]
        assert long_tm_bounds["entry"]["threshold_base"] == pytest.approx(
            [0.04, 0.06, 0.001]
        )
        assert long_tm_bounds["close"]["threshold_exposure_ratio_slope"] == pytest.approx(
            [-0.09552, -0.06368]
        )

    def test_canonical_bounds_keep_shape_and_positive_step(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_entry_threshold_base": [0.01, 0.1, 0.001],
                        "long_close_threshold_exposure_ratio_slope": [-1.0, 1.0],
                    }
                )
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"threshold_base": 0.05},
                            "close": {"threshold_exposure_ratio_slope": -0.0796},
                        }
                    }
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_polish_bounds(config, 0.2)

        assert _flat_bounds(config)[
            "long_entry_threshold_base"
        ] == pytest.approx([0.04, 0.06, 0.001])
        assert _flat_bounds(config)[
            "long_close_threshold_exposure_ratio_slope"
        ] == pytest.approx([-0.09552, -0.06368])

    def test_fixed_bounds_stay_fixed(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_entry_threshold_base": 0.05,
                        "long_close_threshold_exposure_ratio_slope": [-0.07, -0.07],
                    }
                )
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"threshold_base": 0.05},
                            "close": {"threshold_exposure_ratio_slope": -0.07},
                        }
                    }
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_polish_bounds(config, 0.2)

        assert _flat_bounds(config)["long_entry_threshold_base"] == 0.05
        assert _flat_bounds(config)["long_close_threshold_exposure_ratio_slope"] == [
            -0.07,
            -0.07,
        ]

    def test_polish_bounds_stay_inside_existing_domain(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat({"long_entry_threshold_base": [0.01, 0.1]})
            },
            "bot": {
                "long": {
                    "strategy": {"trailing_martingale": {"entry": {"threshold_base": 1.0}}}
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_polish_bounds(config, 0.2)

        assert _flat_bounds(config)[
            "long_entry_threshold_base"
        ] == pytest.approx([0.08, 0.1])

    def test_override_tunable_allows_tunable_bounds_outside_existing_domain(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat({"long_entry_threshold_base": [0.01, 0.1]})
            },
            "bot": {
                "long": {
                    "strategy": {"trailing_martingale": {"entry": {"threshold_base": 0.09}}}
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_polish_bounds(config, 0.5, bounds_mode="override-tunable")

        assert _flat_bounds(config)[
            "long_entry_threshold_base"
        ] == pytest.approx([0.045, 0.135])

    def test_override_tunable_uses_current_value_outside_existing_domain(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat({"long_entry_threshold_base": [0.01, 0.1]})
            },
            "bot": {
                "long": {
                    "strategy": {"trailing_martingale": {"entry": {"threshold_base": 1.0}}}
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_polish_bounds(config, 0.2, bounds_mode="override-tunable")

        assert _flat_bounds(config)[
            "long_entry_threshold_base"
        ] == pytest.approx([0.8, 1.2])

    def test_override_tunable_keeps_fixed_bounds_fixed(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_entry_threshold_base": 0.05,
                        "long_close_threshold_exposure_ratio_slope": [-0.07, -0.07],
                    }
                )
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"threshold_base": 0.05},
                            "close": {"threshold_exposure_ratio_slope": -0.07},
                        }
                    }
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_polish_bounds(config, 0.2, bounds_mode="override-tunable")

        assert _flat_bounds(config)["long_entry_threshold_base"] == 0.05
        assert _flat_bounds(config)["long_close_threshold_exposure_ratio_slope"] == [
            -0.07,
            -0.07,
        ]

    def test_override_all_expands_fixed_bounds(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_entry_threshold_base": 0.05,
                        "long_close_threshold_exposure_ratio_slope": [-0.07, -0.07],
                    }
                )
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"threshold_base": 0.05},
                            "close": {"threshold_exposure_ratio_slope": -0.07},
                        }
                    }
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_polish_bounds(config, 0.2, bounds_mode="override-all")

        assert _flat_bounds(config)[
            "long_entry_threshold_base"
        ] == pytest.approx([0.04, 0.06])
        assert _flat_bounds(config)[
            "long_close_threshold_exposure_ratio_slope"
        ] == pytest.approx([-0.084, -0.056])

    def test_fixed_params_collapse_after_override_all_polish(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": {
                    "long": {
                        "risk": {
                            "max_positions": [1.0, 10.0, 1.0],
                            "total_wallet_exposure_limit_ratio": [0.1, 3.0, 0.1],
                        },
                        "strategy": {
                            "trailing_martingale": {
                                "entry": {"threshold_base": [0.01, 0.1, 0.001]}
                            }
                        },
                    }
                },
                "fixed_params": [
                    "bot.long.risk.max_positions",
                    "bot.long.risk.total_wallet_exposure_limit_ratio",
                ],
            },
            "bot": {
                "long": {
                    "risk": {"max_positions": 3, "total_wallet_exposure_limit_ratio": 1.5},
                    "strategy": {
                        "trailing_martingale": {"entry": {"threshold_base": 0.05}}
                    },
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_polish_bounds(config, 0.25, bounds_mode="override-all")
        apply_fine_tune_bounds(config, [], set())

        long_bounds = config["optimize"]["bounds"]["long"]
        assert long_bounds["risk"]["max_positions"] == [3.0, 3.0]
        assert long_bounds["risk"]["total_wallet_exposure_limit_ratio"] == [1.5, 1.5]
        assert long_bounds["strategy"]["trailing_martingale"]["entry"][
            "threshold_base"
        ] == pytest.approx([0.0375, 0.0625, 0.001])

    def test_step_dropped_when_polished_range_cannot_support_it(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {"long_entry_threshold_base": [0.01, 0.1, 0.05]}
                )
            },
            "bot": {
                "long": {
                    "strategy": {"trailing_martingale": {"entry": {"threshold_base": 0.05}}}
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_polish_bounds(config, 0.2)

        assert _flat_bounds(config)[
            "long_entry_threshold_base"
        ] == pytest.approx([0.04, 0.06])

    def test_invalid_fraction_raises(self):
        with pytest.raises(ValueError, match="finite non-negative"):
            apply_polish_bounds({"optimize": {"bounds": {}}}, -0.1)

    def test_invalid_bounds_mode_raises(self):
        with pytest.raises(ValueError, match="polish bounds mode"):
            apply_polish_bounds({"optimize": {"bounds": {}}}, 0.1, bounds_mode="wide")


class TestApplyFineTuneBounds:
    """Test apply_fine_tune_bounds function."""

    def test_no_fine_tune_params_no_change(self):
        config = {
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "short_entry_initial_qty_fraction": [0.0, 1.0],
                    },
                ),
            },
            "bot": {
                "long": {"strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.5}}}},
                "short": {"strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.5}}}},
            },
        }
        original = deepcopy(config)
        apply_fine_tune_bounds(config, [], set())
        assert config == original

    def test_fix_non_tuned_params(self):
        config = {
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 1.0],
                    },
                ),
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 0.5, "threshold_exposure_ratio_slope": 0.7}},
                    },
                },
            },
        }
        # Only tune param1, param2 should be fixed
        apply_fine_tune_bounds(config, ["bot.long.strategy.trailing_martingale.entry.initial_qty_fraction"], set())

        assert _flat_bounds(config)["long_entry_initial_qty_fraction"] == [0.0, 1.0]
        assert _flat_bounds(config)["long_entry_threshold_exposure_ratio_slope"] == [0.7, 0.7]

    def test_fine_tune_params_accept_dotted_path_selectors(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": {
                    "long": {
                        "risk": {"unstuck": {"exposure_trigger_ratio": [0.0, 1.0]}},
                        "strategy": {
                            "trailing_martingale": {
                                "entry": {"threshold_base": [0.0, 1.0]},
                                "close": {
                                    "qty_fraction": [0.0, 1.0],
                                    "threshold_base": [0.0, 1.0],
                                },
                            }
                        },
                    }
                }
            },
            "bot": {
                "long": {
                    "risk": {"unstuck": {"exposure_trigger_ratio": 0.44}},
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"threshold_base": 0.33},
                            "close": {"qty_fraction": 0.22, "threshold_base": 0.11},
                        }
                    },
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_fine_tune_bounds(config, ["long.strategy.close"], set())

        tm_bounds = config["optimize"]["bounds"]["long"]["strategy"][
            "trailing_martingale"
        ]
        assert tm_bounds["close"]["qty_fraction"] == [0.0, 1.0]
        assert tm_bounds["close"]["threshold_base"] == [0.0, 1.0]
        assert tm_bounds["entry"]["threshold_base"] == [0.33, 0.33]
        assert config["optimize"]["bounds"]["long"]["risk"]["unstuck"]["exposure_trigger_ratio"] == [0.44, 0.44]

    def test_fine_tune_params_accept_leaf_suffix_selectors(self, caplog):
        caplog.set_level(logging.INFO)
        config = {
            "optimize": {
                "bounds": {
                    "long": {
                        "risk": {
                            "we_excess_allowance_fraction": [0.0, 0.1],
                            "total_wallet_exposure_limit_ratio": [0.3, 0.8],
                        }
                    },
                    "short": {"risk": {"we_excess_allowance_fraction": [0.0, 0.1]}},
                }
            },
            "bot": {
                "long": {
                    "risk": {
                        "we_excess_allowance_fraction": 0.04,
                        "total_wallet_exposure_limit_ratio": 0.55,
                    }
                },
                "short": {"risk": {"we_excess_allowance_fraction": 0.05}},
            },
        }

        apply_fine_tune_bounds(config, ["we_excess_allowance_fraction"], set())

        assert config["optimize"]["bounds"]["long"]["risk"][
            "we_excess_allowance_fraction"
        ] == [
            0.0,
            0.1,
        ]
        assert config["optimize"]["bounds"]["short"]["risk"][
            "we_excess_allowance_fraction"
        ] == [
            0.0,
            0.1,
        ]
        assert config["optimize"]["bounds"]["long"]["risk"][
            "total_wallet_exposure_limit_ratio"
        ] == [
            0.55,
            0.55,
        ]
        assert (
            "    long.risk.we_excess_allowance_fraction "
            "(bot.long.risk.we_excess_allowance_fraction)"
        ) in caplog.text
        assert "  long.risk.we_excess_allowance_fraction" in caplog.text
        assert "  long.risk.total_wallet_exposure_limit_ratio" in caplog.text
        assert "long_risk_we_excess_allowance_fraction" not in caplog.text

    def test_cli_override_single_value_becomes_fixed(self):
        config = {
            "optimize": {"bounds": _bounds_from_flat({"long_entry_initial_qty_fraction": [5.0]})},
            "bot": {"long": {"strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.5}}}}},
        }
        apply_fine_tune_bounds(config, [], {"long_entry_initial_qty_fraction"})

        assert _flat_bounds(config)["long_entry_initial_qty_fraction"] == [5.0, 5.0]

    def test_cli_override_scalar_becomes_fixed(self):
        config = {
            "optimize": {"bounds": _bounds_from_flat({"long_entry_initial_qty_fraction": 5.0})},
            "bot": {"long": {"strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.5}}}}},
        }
        apply_fine_tune_bounds(config, [], {"long_entry_initial_qty_fraction"})

        assert _flat_bounds(config)["long_entry_initial_qty_fraction"] == [5.0, 5.0]

    def test_nested_bounds_fix_non_tuned_params(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": {
                    "long": {
                        "risk": {"total_wallet_exposure_limit_ratio": [0.35, 0.8, 0.01]},
                        "strategy": {
                            "ema_anchor": {
                                "base_qty_fraction": [0.006, 0.03, 0.0005],
                                "offset_base": [0.006, 0.02, 0.0005],
                            }
                        },
                    }
                }
            },
            "bot": {
                "long": {
                    "risk": {"total_wallet_exposure_limit_ratio": 0.55},
                    "strategy": {"ema_anchor": {"base_qty_fraction": 0.012, "offset_base": 0.009}},
                },
                "portfolio": {"strategy_kind": "ema_anchor"},
            },
        }

        apply_fine_tune_bounds(config, ["long.strategy.ema_anchor.offset_base"], set())

        assert config["optimize"]["bounds"]["long"]["strategy"]["ema_anchor"][
            "offset_base"
        ] == [
            0.006,
            0.02,
            0.0005,
        ]
        assert config["optimize"]["bounds"]["long"]["strategy"]["ema_anchor"][
            "base_qty_fraction"
        ] == [
            0.012,
            0.012,
        ]
        assert config["optimize"]["bounds"]["long"]["risk"][
            "total_wallet_exposure_limit_ratio"
        ] == [
            0.55,
            0.55,
        ]

    def test_missing_bot_value_logs_warning(self):
        # When bot value is missing for a non-tuned param, it should log warning
        config = {
            "optimize": {
                "bounds": _bounds_from_flat({
                    "long_entry_initial_qty_fraction": [0.0, 1.0],
                })
            },
            "bot": {
                "long": {},  # Missing param1
            },
        }
        # This should log a warning but not crash
        apply_fine_tune_bounds(config, [], set())

        # Bound should remain unchanged
        assert _flat_bounds(config)["long_entry_initial_qty_fraction"] == [0.0, 1.0]

    def test_unparseable_key_keeps_bound(self):
        # Keys without underscore can't be parsed as pside_param
        config = {
            "optimize": {
                "bounds": {
                    "invalidkey": [0.0, 1.0],
                }
            },
            "bot": {},
        }
        # This should log a warning but not crash
        apply_fine_tune_bounds(config, [], set())
        # Bound should still exist
        assert config["optimize"]["bounds"]["invalidkey"] == [0.0, 1.0]

    def test_fine_tune_missing_key_logs(self):
        config = {
            "optimize": {"bounds": _bounds_from_flat({"long_entry_initial_qty_fraction": [0.0, 1.0]})},
            "bot": {"long": {"strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.5}}}}},
        }
        apply_fine_tune_bounds(config, ["long.nonexistent"], set())

        assert _flat_bounds(config)["long_entry_initial_qty_fraction"] == [0.5, 0.5]

    def test_config_fixed_params_fix_only_listed_bounds(self):
        config = {
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 1.0],
                    },
                ),
                "fixed_params": ["bot.long.strategy.trailing_martingale.entry.threshold_exposure_ratio_slope"],
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {"entry": {"initial_qty_fraction": 0.5, "threshold_exposure_ratio_slope": 0.7}},
                    },
                },
            },
        }
        apply_fine_tune_bounds(config, [], set())

        assert _flat_bounds(config)["long_entry_initial_qty_fraction"] == [0.0, 1.0]
        assert _flat_bounds(config)["long_entry_threshold_exposure_ratio_slope"] == [0.7, 0.7]

    def test_config_fixed_params_accept_dotted_path_prefix_selectors(self, caplog):
        caplog.set_level(logging.INFO)
        config = {
            "live": {},
            "optimize": {
                "bounds": {
                    "long": {
                        "risk": {"unstuck": {"loss_allowance_fraction": [0.0, 1.0]}},
                        "strategy": {
                            "trailing_martingale": {
                                "entry": {"threshold_base": [0.0, 1.0]},
                                "close": {"qty_fraction": [0.0, 1.0]},
                            }
                        },
                    },
                    "short": {
                        "strategy": {
                            "trailing_martingale": {"entry": {"threshold_base": [0.0, 1.0]}}
                        }
                    },
                },
                "fixed_params": ["long.strategy"],
            },
            "bot": {
                "long": {
                    "risk": {"unstuck": {"loss_allowance_fraction": 0.4}},
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"threshold_base": 0.1},
                            "close": {"qty_fraction": 0.3},
                        }
                    },
                },
                "short": {
                    "strategy": {"trailing_martingale": {"entry": {"threshold_base": 0.5}}}
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_fine_tune_bounds(config, [], set())

        long_tm_bounds = config["optimize"]["bounds"]["long"]["strategy"][
            "trailing_martingale"
        ]
        short_tm_bounds = config["optimize"]["bounds"]["short"]["strategy"][
            "trailing_martingale"
        ]
        assert long_tm_bounds["entry"]["threshold_base"] == [0.1, 0.1]
        assert long_tm_bounds["close"]["qty_fraction"] == [0.3, 0.3]
        assert short_tm_bounds["entry"]["threshold_base"] == [0.0, 1.0]
        assert config["optimize"]["bounds"]["long"]["risk"]["unstuck"]["loss_allowance_fraction"] == [
            0.0,
            1.0,
        ]
        assert "  long.strategy ->" in caplog.text
        assert (
            "    long.entry.threshold_base "
            "(bot.long.strategy.trailing_martingale.entry.threshold_base)"
        ) in caplog.text
        assert (
            "    long.close.qty_fraction "
            "(bot.long.strategy.trailing_martingale.close.qty_fraction)"
        ) in caplog.text

    def test_config_fixed_params_warn_for_unmatched_selectors(self, caplog):
        config = {
            "optimize": {
                "bounds": _bounds_from_flat({"long_entry_initial_qty_fraction": [0.0, 1.0]}),
                "fixed_params": ["long.missing"],
            },
            "bot": {"long": {"strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.5}}}}},
        }

        apply_fine_tune_bounds(config, [], set())

        assert _flat_bounds(config)["long_entry_initial_qty_fraction"] == [0.0, 1.0]
        assert (
            "optimize.fixed_params selector matched no optimize bounds: long.missing"
            in caplog.text
        )

    def test_config_fixed_params_support_pside_hsl_keys(self):
        config = {
            "optimize": {
                "bounds": {
                    "long": {"risk": {"hsl": {"drawdown_threshold_fraction": [0.1, 0.3]}}},
                },
                "fixed_params": ["long.risk.hsl.drawdown_threshold_fraction"],
            },
            "bot": {
                "long": {"risk": {"hsl": {"drawdown_threshold_fraction": 0.22}}},
                "short": {},
            },
        }
        apply_fine_tune_bounds(config, [], set())

        assert config["optimize"]["bounds"]["long"]["risk"]["hsl"]["drawdown_threshold_fraction"] == [
            0.22,
            0.22,
        ]

    def test_config_fixed_params_accept_leaf_suffix_selectors(self):
        config = {
            "optimize": {
                "bounds": {
                    "long": {
                        "risk": {
                            "we_excess_allowance_fraction": [0.0, 0.1],
                            "total_wallet_exposure_limit_ratio": [0.3, 0.8],
                        }
                    },
                    "short": {"risk": {"we_excess_allowance_fraction": [0.0, 0.1]}},
                },
                "fixed_params": ["we_excess_allowance_fraction"],
            },
            "bot": {
                "long": {
                    "risk": {
                        "we_excess_allowance_fraction": 0.04,
                        "total_wallet_exposure_limit_ratio": 0.55,
                    }
                },
                "short": {"risk": {"we_excess_allowance_fraction": 0.05}},
            },
        }

        apply_fine_tune_bounds(config, [], set())

        assert config["optimize"]["bounds"]["long"]["risk"][
            "we_excess_allowance_fraction"
        ] == [
            0.04,
            0.04,
        ]
        assert config["optimize"]["bounds"]["short"]["risk"][
            "we_excess_allowance_fraction"
        ] == [
            0.05,
            0.05,
        ]
        assert config["optimize"]["bounds"]["long"]["risk"][
            "total_wallet_exposure_limit_ratio"
        ] == [
            0.3,
            0.8,
        ]

    def test_fixed_params_support_side_wildcard_path_segment(self):
        config = {
            "live": {},
            "optimize": {
                "bounds": {
                    "long": {
                        "strategy": {
                            "trailing_martingale": {
                                "entry": {"threshold_base": [0.0, 1.0]},
                                "close": {"qty_fraction": [0.0, 1.0]},
                            }
                        }
                    },
                    "short": {
                        "strategy": {
                            "trailing_martingale": {"entry": {"threshold_base": [0.0, 1.0]}}
                        }
                    },
                },
                "fixed_params": ["*.strategy.entry"],
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"threshold_base": 0.1},
                            "close": {"qty_fraction": 0.3},
                        }
                    }
                },
                "short": {
                    "strategy": {"trailing_martingale": {"entry": {"threshold_base": 0.5}}}
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_fine_tune_bounds(config, [], set())

        long_tm_bounds = config["optimize"]["bounds"]["long"]["strategy"][
            "trailing_martingale"
        ]
        short_tm_bounds = config["optimize"]["bounds"]["short"]["strategy"][
            "trailing_martingale"
        ]
        assert long_tm_bounds["entry"]["threshold_base"] == [0.1, 0.1]
        assert short_tm_bounds["entry"]["threshold_base"] == [0.5, 0.5]
        assert long_tm_bounds["close"]["qty_fraction"] == [0.0, 1.0]

    def test_dotted_selector_does_not_match_by_substring(self, caplog):
        caplog.set_level(logging.WARNING)
        config = {
            "live": {},
            "optimize": {
                "bounds": {
                    "long": {
                        "strategy": {
                            "trailing_martingale": {
                                "close": {
                                    "qty_fraction": [0.0, 1.0],
                                    "threshold_base": [0.0, 1.0],
                                }
                            }
                        }
                    }
                },
                "fixed_params": ["long.strategy.cl"],
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "close": {"qty_fraction": 0.3, "threshold_base": 0.1}
                        }
                    }
                },
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }

        apply_fine_tune_bounds(config, [], set())

        close_bounds = config["optimize"]["bounds"]["long"]["strategy"][
            "trailing_martingale"
        ]["close"]
        assert close_bounds["qty_fraction"] == [0.0, 1.0]
        assert close_bounds["threshold_base"] == [0.0, 1.0]
        assert "selector matched no optimize bounds: long.strategy.cl" in caplog.text

    def test_fine_tune_and_fixed_params_share_single_effective_fixing_path(self):
        config = {
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_n_positions": [1.0, 1.0],
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 1.0],
                        "long_close_qty_fraction": [0.0, 1.0],
                        "long_total_wallet_exposure_limit_ratio": [1.0, 1.0],
                        "short_n_positions": [0.0, 0.0],
                        "short_total_wallet_exposure_limit_ratio": [0.0, 0.0],
                    },
                ),
                "fixed_params": ["bot.long.strategy.trailing_martingale.close.qty_fraction"],
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"initial_qty_fraction": 0.5, "threshold_exposure_ratio_slope": 0.7},
                            "close": {"qty_fraction": 0.9},
                        },
                    },
                },
            },
        }
        apply_fine_tune_bounds(config, ["bot.long.strategy.trailing_martingale.entry.initial_qty_fraction", "bot.long.strategy.trailing_martingale.close.qty_fraction"], set())

        assert _flat_bounds(config)["long_entry_initial_qty_fraction"] == [0.0, 1.0]
        assert _flat_bounds(config)["long_entry_threshold_exposure_ratio_slope"] == [0.7, 0.7]
        assert _flat_bounds(config)["long_close_qty_fraction"] == [0.9, 0.9]

    def test_starting_configs_become_anchors_when_fine_tuning(self, tmp_path, caplog):
        config = {
            "config_version": get_expanded_config_prototype()["config_version"],
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_n_positions": [1.0, 1.0],
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 1.0],
                        "long_close_qty_fraction": [0.0, 1.0],
                        "long_total_wallet_exposure_limit_ratio": [1.0, 1.0],
                        "short_n_positions": [0.0, 0.0],
                        "short_total_wallet_exposure_limit_ratio": [0.0, 0.0],
                    }
                ),
                "fixed_params": ["long.strategy.trailing_martingale.close.qty_fraction"],
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"initial_qty_fraction": 0.1, "threshold_exposure_ratio_slope": 0.2},
                            "close": {"qty_fraction": 0.3},
                        }
                    },
                    "risk": {
                        "max_positions": 1.0,
                        "total_wallet_exposure_limit_ratio": 1.0,
                        "hsl": {"enabled": True, "cooldown_after_red_minutes": 3.0},
                    },
                },
                "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }
        config["bot"]["long"]["enabled"] = True
        config["bot"]["short"]["enabled"] = True
        anchors_dir = tmp_path / "anchors"
        anchors_dir.mkdir()
        for idx, values in enumerate(((0.11, 8.0, 0.33), (0.44, 9.0, 0.66))):
            (anchors_dir / f'anchor_{idx}.json').write_text(json.dumps({
                "config_version": config["config_version"],
                "live": {},
                "bot": {
                    "long": {
                        "strategy": {
                            "trailing_martingale": {
                                "entry": {
                                    "initial_qty_fraction": values[0],
                                    "threshold_exposure_ratio_slope": values[1],
                                },
                                "close": {"qty_fraction": values[2]},
                            }
                        },
                        "risk": {
                            "max_positions": 1.0,
                            "total_wallet_exposure_limit_ratio": 1.0,
                            "hsl": {"enabled": False},
                        },
                    },
                    "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                    "portfolio": {"strategy_kind": "trailing_martingale"},
                },
            }))

        caplog.set_level(logging.DEBUG)
        install_anchored_fine_tune_plan(config, ["long.strategy.trailing_martingale.entry.initial_qty_fraction", "long.strategy.trailing_martingale.close.qty_fraction"], str(anchors_dir))
        shape = build_optimization_shape(config)
        result = individual_to_config([1.0, 0.9], lambda x, y, z: y, [], config)

        assert _flat_bounds(config)["long_entry_threshold_exposure_ratio_slope"] == [0.0, 1.0]
        assert [key for key, _ in shape.key_paths] == [ANCHOR_GENE_KEY, "long_entry_initial_qty_fraction"]
        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] == pytest.approx(0.9)
        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["threshold_exposure_ratio_slope"] == pytest.approx(1.0)
        assert result["bot"]["long"]["strategy"]["trailing_martingale"]["close"]["qty_fraction"] == pytest.approx(0.66)
        assert result["bot"]["long"]["risk"]["hsl"]["enabled"] is True
        assert result["_optimizer_anchor"]["id"] == 1
        assert (
            "optimizer anchor fixed values clamped to optimize bounds | count=2"
            in caplog.text
        )
        assert "anchor_0.json" in caplog.text
        assert "anchor_1.json" in caplog.text
        assert "key=long_entry_threshold_exposure_ratio_slope" in caplog.text

    def test_anchored_seed_stream_uses_validated_anchors_only(self, tmp_path):
        config = {
            "config_version": get_expanded_config_prototype()["config_version"],
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_n_positions": [1.0, 1.0],
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_entry_threshold_exposure_ratio_slope": [0.0, 1.0],
                        "long_total_wallet_exposure_limit_ratio": [1.0, 1.0],
                        "short_n_positions": [0.0, 0.0],
                        "short_total_wallet_exposure_limit_ratio": [0.0, 0.0],
                    }
                )
            },
            "bot": {
                "long": {
                    "strategy": {
                        "trailing_martingale": {
                            "entry": {"initial_qty_fraction": 0.1, "threshold_exposure_ratio_slope": 0.2}
                        }
                    },
                    "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                },
                "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }
        config["bot"]["long"]["enabled"] = True
        config["bot"]["short"]["enabled"] = True
        anchors_dir = tmp_path / "anchors"
        anchors_dir.mkdir()
        for idx, strategy_kind in enumerate(("trailing_martingale", "ema_anchor", "trailing_martingale")):
            anchor = deepcopy(config)
            anchor['bot']["portfolio"]['strategy_kind'] = strategy_kind
            anchor["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] = 0.1 + idx * 0.1
            (anchors_dir / f'anchor_{idx}.json').write_text(json.dumps(anchor), encoding="utf-8")
        install_anchored_fine_tune_plan(config, ["long.strategy.trailing_martingale.entry.initial_qty_fraction"], str(anchors_dir))
        shape = build_optimization_shape(config)

        streamed, raw_count = configs_to_individuals_streaming(
            iter_anchored_fine_tune_seed_configs(config),
            shape.bounds,
            6,
            optimization_shape=shape,
        )

        assert raw_count == 2
        assert sorted(individual[0] for individual in streamed) == [0, 1]

    def test_anchored_seed_stream_preserves_anchor_ids_after_failed_seed(self, caplog):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_n_positions": [1.0, 1.0],
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_total_wallet_exposure_limit_ratio": [1.0, 1.0],
                        "short_n_positions": [0.0, 0.0],
                        "short_total_wallet_exposure_limit_ratio": [0.0, 0.0],
                    }
                ),
                "round_to_n_significant_digits": 6,
            },
            "bot": {
                "long": {
                    "strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.1}}},
                    "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                },
                "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
            ANCHOR_PLAN_KEY: {
                "anchors": [
                    {"source": "bad.json", "fixed_values": []},
                    {"source": "anchor_1.json", "fixed_values": []},
                    {"source": "anchor_2.json", "fixed_values": []},
                ],
                "fixed_keys": [],
                "key_paths": [
                    [
                        "bot",
                        "long",
                        "strategy",
                        "trailing_martingale",
                        "entry",
                        "initial_qty_fraction",
                    ]
                ],
                "tunable_keys": ["long_entry_initial_qty_fraction"],
            },
        }
        config["bot"]["long"]["enabled"] = True
        config["bot"]["short"]["enabled"] = True
        shape = build_optimization_shape(config)

        streamed, raw_count = configs_to_individuals_streaming(
            [
                None,
                {"bot": deepcopy(config["bot"]), "_starting_config_source": "anchor_1.json"},
                {
                    "bot": {
                        "long": {
                            "strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.3}}},
                            "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                        },
                        "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                    },
                    "_starting_config_source": "anchor_2.json",
                },
            ],
            shape.bounds,
            6,
            optimization_shape=shape,
        )

        assert raw_count == 3
        assert sorted(individual[0] for individual in streamed) == [1, 2]
        assert "failed to use starting config as optimizer seed" in caplog.text

    @pytest.mark.parametrize("versioned", [False, True])
    def test_anchored_seed_stream_preserves_persisted_result_anchor_id(self, versioned):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_n_positions": [1.0, 1.0],
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_total_wallet_exposure_limit_ratio": [1.0, 1.0],
                        "short_n_positions": [0.0, 0.0],
                        "short_total_wallet_exposure_limit_ratio": [0.0, 0.0],
                    }
                )
            },
            "bot": {
                "long": {
                    "strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.1}}},
                    "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                },
                "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
            ANCHOR_PLAN_KEY: {
                "anchors": [
                    {"source": "anchor_0.json", "fixed_values": []},
                    {"source": "anchor_1.json", "fixed_values": []},
                ],
                "fixed_keys": [],
                "key_paths": [
                    [
                        "bot",
                        "long",
                        "strategy",
                        "trailing_martingale",
                        "entry",
                        "initial_qty_fraction",
                    ]
                ],
                "tunable_keys": ["long_entry_initial_qty_fraction"],
            },
        }
        config["bot"]["long"]["enabled"] = True
        config["bot"]["short"]["enabled"] = True
        shape = build_optimization_shape(config)
        durable_result = deepcopy(config)
        durable_result.pop(ANCHOR_PLAN_KEY)
        durable_result["optimizer_anchor"] = {
            "id": 1,
            "source": "anchor_1.json",
        }
        if versioned:
            from config.result_records import build_result_record

            durable_result["config_version"] = "v9.0.0"
            anchor = durable_result.pop("optimizer_anchor")
            durable_result = build_result_record(
                durable_result, provenance={"optimizer_anchor": anchor}
            )

        streamed, raw_count = configs_to_individuals_streaming(
            [durable_result],
            shape.bounds,
            6,
            optimization_shape=shape,
        )

        assert raw_count == 1
        assert len(streamed) == 1
        assert streamed[0][0] == 1

    @pytest.mark.parametrize("anchor_id", [2, 1.9, True, "1"])
    @pytest.mark.parametrize("versioned", [False, True])
    def test_anchored_seed_stream_rejects_invalid_persisted_anchor_id(
        self, caplog, anchor_id, versioned
    ):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_n_positions": [1.0, 1.0],
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_total_wallet_exposure_limit_ratio": [1.0, 1.0],
                        "short_n_positions": [0.0, 0.0],
                        "short_total_wallet_exposure_limit_ratio": [0.0, 0.0],
                    }
                )
            },
            "bot": {
                "long": {
                    "strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.1}}},
                    "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                },
                "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
            ANCHOR_PLAN_KEY: {
                "anchors": [
                    {"source": "anchor_0.json", "fixed_values": []},
                    {"source": "anchor_1.json", "fixed_values": []},
                ],
                "fixed_keys": [],
                "key_paths": [
                    [
                        "bot",
                        "long",
                        "strategy",
                        "trailing_martingale",
                        "entry",
                        "initial_qty_fraction",
                    ]
                ],
                "tunable_keys": ["long_entry_initial_qty_fraction"],
            },
        }
        config["bot"]["long"]["enabled"] = True
        config["bot"]["short"]["enabled"] = True
        shape = build_optimization_shape(config)
        durable_result = deepcopy(config)
        durable_result.pop(ANCHOR_PLAN_KEY)
        durable_result["optimizer_anchor"] = {"id": anchor_id}
        if versioned:
            from config.result_records import build_result_record

            durable_result["config_version"] = "v9.0.0"
            anchor = durable_result.pop("optimizer_anchor")
            durable_result = build_result_record(
                durable_result, provenance={"optimizer_anchor": anchor}
            )

        caplog.set_level(logging.WARNING)
        streamed, raw_count = configs_to_individuals_streaming(
            [durable_result],
            shape.bounds,
            6,
            optimization_shape=shape,
        )

        assert raw_count == 1
        assert streamed == []
        assert "optimizer anchor id" in caplog.text

    def test_starting_seed_values_are_clamped_to_base_bounds_with_logging(self, caplog):
        config = {
            "live": {},
            "optimize": {
                "bounds": _bounds_from_flat(
                    {
                        "long_n_positions": [1.0, 1.0],
                        "long_entry_initial_qty_fraction": [0.0, 1.0],
                        "long_total_wallet_exposure_limit_ratio": [1.0, 1.0],
                        "short_n_positions": [0.0, 0.0],
                        "short_total_wallet_exposure_limit_ratio": [0.0, 0.0],
                    }
                )
            },
            "bot": {
                "long": {
                    "strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.2}}},
                    "risk": {"max_positions": 1.0, "total_wallet_exposure_limit_ratio": 1.0},
                },
                "short": {"risk": {"max_positions": 0.0, "total_wallet_exposure_limit_ratio": 0.0}},
                "portfolio": {"strategy_kind": "trailing_martingale"},
            },
        }
        config["bot"]["long"]["enabled"] = True
        config["bot"]["short"]["enabled"] = True
        seed = deepcopy(config)
        seed["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["initial_qty_fraction"] = 4.2
        seed["_starting_config_source"] = "seed.json"
        shape = build_optimization_shape(config)

        caplog.set_level(logging.DEBUG)
        individuals, raw_count = configs_to_individuals_streaming(
            [seed],
            shape.bounds,
            6,
            optimization_shape=shape,
        )

        idx = [key for key, _ in shape.key_paths].index("long_entry_initial_qty_fraction")
        assert raw_count == 1
        assert len(individuals) == 1
        assert individuals[0][idx] == pytest.approx(1.0)
        assert (
            "optimizer starting config value clamped to optimize bounds | count=1"
            in caplog.text
        )
        assert "source=seed.json" in caplog.text
        assert "key=long_entry_initial_qty_fraction" in caplog.text


class TestExtractConfigs:
    """Test extract_configs function."""

    def test_nonexistent_path(self):
        result = extract_configs("/nonexistent/path")
        assert result == []

    def test_json_file_loaded(self):
        from config.schema import get_expanded_config_prototype

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            # Write a minimal valid config
            template = get_expanded_config_prototype()
            import json

            f.write(json.dumps(template))
            path = f.name
        try:
            result = extract_configs(path)
            assert len(result) == 1
            assert "bot" in result[0]
            assert (
                result[0]["bot"]["portfolio"]["risk"]["loss_realization"]
                == template["bot"]["portfolio"]["risk"]["loss_realization"]
            )
        finally:
            os.unlink(path)

    def test_json_file_with_malformed_optimize_limits_still_loads_bot(self):
        from config.schema import get_expanded_config_prototype

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            template = get_expanded_config_prototype()
            import json

            template["optimize"]["limits"] = [
                {"metric": "drawdown_max_fraction_strategy_equity", "enabled": False}
            ]
            f.write(json.dumps(template))
            path = f.name
        try:
            result = extract_configs(path)
            assert len(result) == 1
            assert "bot" in result[0]
            weights = template["bot"]["long"]["forager"]["score_weights"]
            assert result[0]["bot"]["long"]["forager"]["score_weights"][
                "log_range"
            ] == pytest.approx(weights["log_range"] / sum(weights.values()))
        finally:
            os.unlink(path)

    def test_invalid_json_returns_empty(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("invalid json{")
            path = f.name
        try:
            result = extract_configs(path)
            assert result == []
        finally:
            os.unlink(path)

    def test_pareto_txt_file(self):
        from config.schema import get_expanded_config_prototype
        import json

        with tempfile.NamedTemporaryFile(
            mode="w", suffix="_pareto.txt", delete=False
        ) as f:
            template = get_expanded_config_prototype()
            f.write(json.dumps(template) + "\n")
            f.write(json.dumps(template) + "\n")
            path = f.name
        try:
            result = extract_configs(path)
            assert len(result) == 2
        finally:
            os.unlink(path)


class TestGetStartingConfigs:
    """Test get_starting_configs function."""

    def test_none_returns_empty(self):
        result = get_starting_configs(None)
        assert result == []

    def test_single_file(self):
        from config.schema import get_expanded_config_prototype
        import json

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            template = get_expanded_config_prototype()
            f.write(json.dumps(template))
            path = f.name
        try:
            result = get_starting_configs(path)
            assert len(result) == 1
            assert "bot" in result[0]
        finally:
            os.unlink(path)

    def test_directory(self):
        from config.schema import get_expanded_config_prototype
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create two JSON files
            template = get_expanded_config_prototype()
            with open(os.path.join(tmpdir, "config1.json"), "w") as f:
                f.write(json.dumps(template))
            with open(os.path.join(tmpdir, "config2.json"), "w") as f:
                f.write(json.dumps(template))

            result = get_starting_configs(tmpdir)
            assert len(result) == 2

    def test_iter_directory(self):
        from config.schema import get_expanded_config_prototype
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            template = get_expanded_config_prototype()
            with open(os.path.join(tmpdir, "config1.json"), "w") as f:
                f.write(json.dumps(template))
            with open(os.path.join(tmpdir, "config2.json"), "w") as f:
                f.write(json.dumps(template))

            result = list(iter_starting_configs(tmpdir))
            assert len(result) == 2


class TestConfigsToIndividuals:
    """Test configs_to_individuals function."""

    def test_empty_configs(self):
        result = configs_to_individuals([], [], 6)
        assert result == []

    def test_single_config(self):
        from config.schema import get_expanded_config_prototype

        config = get_expanded_config_prototype()
        # Use actual bounds from the template
        from optimization.config_adapter import extract_bounds_tuple_list_from_config

        bounds = extract_bounds_tuple_list_from_config(config)

        result = configs_to_individuals([config], bounds, 6)

        # Should return 2 individuals: original + one with lowered TWE
        assert len(result) >= 1
        assert len(result[0]) == len(bounds)

    def test_streaming_matches_eager(self):
        from config.schema import get_expanded_config_prototype

        config = get_expanded_config_prototype()
        bounds = extract_bounds_tuple_list_from_config(config)

        eager = configs_to_individuals([config, config], bounds, 6)
        streamed, raw_count = configs_to_individuals_streaming(
            iter([config, config]), bounds, 6
        )

        assert raw_count == 2
        assert sorted(map(tuple, streamed)) == sorted(map(tuple, eager))

    def test_bot_only_config(self):
        from config.schema import get_expanded_config_prototype

        config = get_expanded_config_prototype()
        from optimization.config_adapter import extract_bounds_tuple_list_from_config

        bounds = extract_bounds_tuple_list_from_config(config)
        result = configs_to_individuals([deepcopy(config["bot"])], bounds, 6)

        assert len(result) >= 1
        assert len(result[0]) == len(bounds)

    def test_deduplicates_quantized_seed_individuals(self):
        from config.schema import get_expanded_config_prototype

        config = get_expanded_config_prototype()
        from optimization.config_adapter import extract_bounds_tuple_list_from_config

        bounds = extract_bounds_tuple_list_from_config(config)

        result = configs_to_individuals([config, deepcopy(config)], bounds, 6)

        assert len(result) == 1

    def test_invalid_config_logged(self):
        invalid_config = {"invalid": "structure"}
        bounds = [(0.0, 10.0, 0.0)] * 4
        result = configs_to_individuals([invalid_config], bounds, 6)

        assert len(result) == 0

    def test_full_config_seed_preserves_strategy_kind(self):
        config = _ema_anchor_optimizer_config()
        from optimization.config_adapter import extract_bounds_tuple_list_from_config

        bounds = extract_bounds_tuple_list_from_config(config)

        result = configs_to_individuals([config], bounds, 6)

        assert len(result) >= 1
        assert len(result[0]) == len(bounds)

    def test_old_starting_seed_inherits_current_template_bounds_and_defaults(self):
        config = _ema_anchor_optimizer_config()
        shape = build_optimization_shape(config)

        stale_seed = deepcopy(config)
        stale_seed["optimize"]["bounds"]["long"]["entry_cooldown"].pop("base_duration_minutes")
        stale_seed["optimize"]["bounds"]["short"]["entry_cooldown"].pop("base_duration_minutes")
        stale_seed["optimize"]["bounds"]["long"]["strategy"]["ema_anchor"].pop(
            "entry_qty_exposure_coefficient"
        )
        stale_seed["optimize"]["bounds"]["short"]["strategy"]["ema_anchor"].pop(
            "entry_qty_exposure_coefficient"
        )
        stale_seed["bot"]["long"]["entry_cooldown"].pop("base_duration_minutes")
        stale_seed["bot"]["short"]["entry_cooldown"].pop("base_duration_minutes")
        stale_seed["bot"]["long"]["strategy"]["ema_anchor"].pop("entry_qty_exposure_coefficient")
        stale_seed["bot"]["short"]["strategy"]["ema_anchor"].pop("entry_qty_exposure_coefficient")

        result = configs_to_individuals(
            [stale_seed],
            shape.bounds,
            6,
            optimization_shape=shape,
        )

        assert len(result) == 1
        assert len(result[0]) == len(shape.bounds)

    def test_extract_configs_suppresses_entry_grid_inflation_warning_for_starting_seeds(
        self, caplog
    ):
        with caplog.at_level(logging.WARNING):
            result = extract_configs(
                "configs/examples/default_trailing_martingale_long.json"
            )

        assert len(result) == 1
        assert not any(
            "entry_grid_inflation_enabled" in rec.message for rec in caplog.records
        )




class TestResultRecorder:
    """Test ResultRecorder class."""

    def test_pymoo_record_entry_is_canonical_and_mirrored(self):
        template = _ema_anchor_optimizer_config()
        bounds = extract_bounds_tuple_list_from_config(template)
        vector = config_to_individual(template, bounds, sig_digits=6)

        entry = build_pymoo_record_entry(
            vector=vector,
            metrics={"definition_version": 2, "objectives": {"cagr_fraction_strategy_equity": 0.5}, "constraint_violation": 0.0},
            template=template,
            build_config_fn=individual_to_config,
            overrides_fn=optimize.optimizer_overrides,
            overrides_list=["mirror_short_from_long"],
        )
        entry = entry['config']
        strategy_kind = entry['bot']["portfolio"]['strategy_kind']

        assert entry["bot"]["long"]["risk"] == entry["bot"]["short"]["risk"]
        replay = prepare_config(entry, verbose=False)
        assert replay["bot"]["long"]["forager"] == replay["bot"]["short"]["forager"]
        assert entry["bot"]["long"]["risk"]["hsl"] == entry["bot"]["short"]["risk"]["hsl"]
        assert entry["bot"]["long"]["risk"]["unstuck"] == entry["bot"]["short"]["risk"]["unstuck"]
        assert (
            entry["bot"]["long"]["strategy"][strategy_kind]
            == entry["bot"]["short"]["strategy"][strategy_kind]
        )
        assert sorted(entry["bot"]["long"]["strategy"]) == [strategy_kind]
        assert sorted(entry["bot"]["short"]["strategy"]) == [strategy_kind]

    def test_recorded_pareto_entry_is_canonical_and_mirrored(self):
        class Candidate(list):
            pass

        config = _ema_anchor_optimizer_config()
        bounds = extract_bounds_tuple_list_from_config(config)
        individual = Candidate(config_to_individual(config, bounds, sig_digits=6))
        scoring_keys = config["optimize"]["scoring"]
        from config.scoring import extract_objective_specs, objective_keys
        objectives = {key: 0.5 for key in objective_keys(extract_objective_specs(scoring_keys))}

        individual.evaluation_metrics = {
            "definition_version": 2,
            "effective_start_date": "2024-01-02T00:00:00Z",
            "effective_end_date": "2024-01-03T00:00:00Z",
            "objectives": objectives,
            "constraint_violation": 0.0,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = ResultRecorder(
                results_dir=tmpdir,
                sig_digits=6,
                flush_interval=60,
                scoring_keys=scoring_keys,
                compress=False,
                write_all_results=False,
                bounds=None,
            )

            _record_individual_result(
                individual,
                config,
                config["optimize"]["enable_overrides"],
                recorder,
            )

            pareto_files = list((Path(tmpdir) / "pareto").glob("*.json"))
            assert len(pareto_files) == 1
            saved = json.loads(pareto_files[0].read_text())
            assert saved["metrics"]["effective_start_date"] == "2024-01-02T00:00:00Z"
            saved = saved['config']
            strategy_kind = saved['bot']["portfolio"]['strategy_kind']

            assert saved["bot"]["long"]["risk"] == saved["bot"]["short"]["risk"]
            replay = prepare_config(saved, verbose=False)
            assert replay["bot"]["long"]["forager"] == replay["bot"]["short"]["forager"]
            assert saved["bot"]["long"]["risk"]["hsl"] == saved["bot"]["short"]["risk"]["hsl"]
            assert saved["bot"]["long"]["risk"]["unstuck"] == saved["bot"]["short"]["risk"]["unstuck"]
            assert (
                saved["bot"]["long"]["strategy"][strategy_kind]
                == saved["bot"]["short"]["strategy"][strategy_kind]
            )
            assert sorted(saved["bot"]["long"]["strategy"]) == [strategy_kind]
            assert sorted(saved["bot"]["short"]["strategy"]) == [strategy_kind]

    def test_recorded_pareto_entry_with_bounds_preserves_mirror_override(self):
        template = _ema_anchor_optimizer_config()
        bounds = extract_bounds_tuple_list_from_config(template)
        vector = config_to_individual(template, bounds, sig_digits=6)
        scoring_keys = template["optimize"]["scoring"]
        from config.scoring import extract_objective_specs, objective_keys
        objectives = {key: 0.5 for key in objective_keys(extract_objective_specs(scoring_keys))}

        entry = build_pymoo_record_entry(
            vector=vector,
            metrics={"definition_version": 2, "objectives": objectives, "constraint_violation": 0.0},
            template=template,
            build_config_fn=individual_to_config,
            overrides_fn=optimize.optimizer_overrides,
            overrides_list=["mirror_short_from_long"],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = ResultRecorder(
                results_dir=tmpdir,
                sig_digits=6,
                flush_interval=60,
                scoring_keys=scoring_keys,
                compress=False,
                write_all_results=False,
                bounds=bounds,
            )
            recorder.record(entry)

            pareto_files = list((Path(tmpdir) / "pareto").glob("*.json"))
            assert len(pareto_files) == 1
            saved = json.loads(pareto_files[0].read_text())
            saved = saved['config']
            strategy_kind = saved['bot']["portfolio"]['strategy_kind']

            assert saved["bot"]["long"]["risk"] == saved["bot"]["short"]["risk"]
            replay = prepare_config(saved, verbose=False)
            assert replay["bot"]["long"]["forager"] == replay["bot"]["short"]["forager"]
            assert saved["bot"]["long"]["risk"]["hsl"] == saved["bot"]["short"]["risk"]["hsl"]
            assert saved["bot"]["long"]["risk"]["unstuck"] == saved["bot"]["short"]["risk"]["unstuck"]
            assert (
                saved["bot"]["long"]["strategy"][strategy_kind]
                == saved["bot"]["short"]["strategy"][strategy_kind]
            )

    def test_initialization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bounds = [(0.0, 1.0, 0.0)] * 4
            recorder = ResultRecorder(
                results_dir=tmpdir,
                sig_digits=6,
                flush_interval=60,
                scoring_keys=["cagr_fraction_strategy_equity", "pain_index_fraction_strategy_equity"],
                compress=False,
                write_all_results=False,
                pareto_max_size=300,
                bounds=bounds,
            )

            assert recorder.write_all is False
            assert recorder.compress is False
            assert recorder.scoring_keys == ["cagr_fraction_strategy_equity", "pain_index_fraction_strategy_equity"]
            assert recorder.results_file is None

    def test_initialization_with_write_all(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bounds = [(0.0, 1.0, 0.0)] * 4
            recorder = ResultRecorder(
                results_dir=tmpdir,
                sig_digits=6,
                flush_interval=60,
                scoring_keys=["cagr_fraction_strategy_equity"],
                compress=False,
                write_all_results=True,
                bounds=bounds,
            )

            assert recorder.write_all is True
            assert recorder.results_file is not None
            assert os.path.exists(os.path.join(tmpdir, "all_results.bin"))

            recorder.close()

    def test_record_data_without_write_all(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bounds = [(0.0, 1.0, 0.0)] * 4
            recorder = ResultRecorder(
                results_dir=tmpdir,
                sig_digits=6,
                flush_interval=60,
                scoring_keys=["cagr_fraction_strategy_equity"],
                compress=False,
                write_all_results=False,
                bounds=bounds,
            )

            data = {
                "bot": {"long": {}, "short": {}},
                "metrics": {
                    "definition_version": 2,
                    "objectives": {"cagr_fraction_strategy_equity": 0.5},
                    "constraint_violation": 0.0,
                },
            }

            # Should not raise
            recorder.record(data)
            recorder.close()

    def test_record_updates_pareto_store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bounds = [(0.0, 1.0, 0.0)] * 4
            recorder = ResultRecorder(
                results_dir=tmpdir,
                sig_digits=6,
                flush_interval=60,
                scoring_keys=["cagr_fraction_strategy_equity"],
                compress=False,
                write_all_results=False,
                bounds=bounds,
            )

            data = {
                "bot": {"long": {"param": 0.5}, "short": {"param": 0.5}},
                "metrics": {
                    "definition_version": 2,
                    "objectives": {"cagr_fraction_strategy_equity": 0.5},
                    "constraint_violation": 0.0,
                },
            }

            recorder.record(data)

            # Store should have entries
            assert recorder.store.n_iters > 0

            recorder.close()

    def test_record_raises_when_pareto_store_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = ResultRecorder(
                results_dir=tmpdir,
                sig_digits=6,
                flush_interval=60,
                scoring_keys=["cagr_fraction_strategy_equity"],
                compress=False,
                write_all_results=False,
                bounds=None,
            )
            data = {
                "bot": {"long": {}, "short": {}},
                "metrics": {
                    "definition_version": 2,
                    "objectives": {"cagr_fraction_strategy_equity": None},
                    "constraint_violation": 0.0,
                },
            }

            with pytest.raises(RuntimeError, match="Error updating Pareto store"):
                recorder.record(data)

            recorder.close()

    def test_flush_and_close(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bounds = [(0.0, 1.0, 0.0)] * 4
            recorder = ResultRecorder(
                results_dir=tmpdir,
                sig_digits=6,
                flush_interval=60,
                scoring_keys=["cagr_fraction_strategy_equity"],
                compress=False,
                write_all_results=True,
                bounds=bounds,
            )

            data = {
                "bot": {"long": {"param": 0.5}, "short": {"param": 0.5}},
                "metrics": {
                    "definition_version": 2,
                    "objectives": {"cagr_fraction_strategy_equity": 0.5},
                    "constraint_violation": 0.0,
                },
            }

            recorder.record(data)
            recorder.flush()
            recorder.close()

            # File should be closed
            assert recorder.results_file.closed


class TestEvaluator:
    """Test Evaluator class initialization and basic methods."""

    def test_perturb_step_digits(self):
        """Test perturbation with probabilities of keeping values unchanged."""
        from optimize import Evaluator
        from config.schema import get_expanded_config_prototype

        # Create minimal evaluator for testing perturbation methods
        mock_config = get_expanded_config_prototype()
        # Make sure limits is a list, not a string
        mock_config["optimize"]["limits"] = []

        evaluator = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )

        # Use a simple individual matching bounds length
        individual = [1.0] * len(evaluator.bounds)
        perturbed = evaluator.perturb_step_digits(individual, keep_value_probability=0.5)

        # Should have same length
        assert len(perturbed) == len(individual)

    def test_perturb_relative_fraction(self):
        """Test relative-fraction perturbation."""
        from optimize import Evaluator
        from config.schema import get_expanded_config_prototype

        mock_config = get_expanded_config_prototype()
        # Make sure limits is a list, not a string
        mock_config["optimize"]["limits"] = []

        evaluator = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )

        individual = [5.0] * len(evaluator.bounds)
        perturbed = evaluator.perturb_relative_fraction(individual, magnitude_fraction=0.01)

        assert len(perturbed) == len(individual)

    @pytest.mark.parametrize("keep_value_probability,expected", [(1.0, 5.0), (0.0, 6.0)])
    def test_step_perturbation_probability_describes_unchanged_values(
        self, monkeypatch, keep_value_probability, expected
    ):
        from types import SimpleNamespace

        evaluator = SimpleNamespace(
            bounds=[SimpleNamespace(low=0.0, high=10.0, is_stepped=True, step=1.0)]
        )
        monkeypatch.setattr(np.random, "random", lambda: 0.5)
        monkeypatch.setattr(np.random, "choice", lambda values: 1.0)

        assert optimize.Evaluator.perturb_step_digits(
            evaluator, [5.0], keep_value_probability=keep_value_probability
        ) == [expected]

    def test_relative_perturbation_fraction_preserves_scale_one_magnitude(self, monkeypatch):
        from types import SimpleNamespace

        evaluator = SimpleNamespace(
            bounds=[SimpleNamespace(low=0.0, high=10.0, is_stepped=True)]
        )

        def positive_edge(low, high):
            assert (low, high) == (-0.01, 0.01)
            return high

        monkeypatch.setattr(np.random, "uniform", positive_edge)
        assert optimize.Evaluator.perturb_relative_fraction(
            evaluator, [5.0], magnitude_fraction=0.01
        ) == pytest.approx([5.05])

    def test_perturb_random_subset(self):
        """Test random subset perturbation."""
        from optimize import Evaluator
        from config.schema import get_expanded_config_prototype

        mock_config = get_expanded_config_prototype()
        # Make sure limits is a list, not a string
        mock_config["optimize"]["limits"] = []

        evaluator = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )

        individual = [1.0] * len(evaluator.bounds)
        perturbed = evaluator.perturb_random_subset(individual, frac=0.4)

        assert len(perturbed) == len(individual)

    def test_build_limit_checks(self):
        """Test limit checks building."""
        from optimize import Evaluator
        from config.schema import get_expanded_config_prototype

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = [
            {
                "metric": "drawdown_max_fraction_strategy_equity",
                "penalize_if": "greater_than",
                "value": 0.3,
            }
        ]

        evaluator = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )

        assert len(evaluator.limit_checks) > 0
        # Check that metric key is created (could be max, mean, etc.)
        assert "drawdown_max_fraction_strategy_equity" in evaluator.limit_checks[0]["metric_key"]

    def test_build_limit_checks_uses_suite_aggregate_defaults(self):
        from optimize import Evaluator, SuiteEvaluator
        from config.schema import get_expanded_config_prototype

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = [
            {
                "metric": "cagr_fraction_strategy_equity",
                "penalize_if": "less_than_or_equal",
                "value": 0.0,
            },
            {
                "metric": "peak_recovery_max_days_strategy_equity",
                "penalize_if": "greater_than_or_equal",
                "value": 5000,
            },
        ]

        base = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )

        assert [check["metric_key"] for check in base.limit_checks] == [
            "cagr_fraction_strategy_equity_mean",
            "peak_recovery_max_days_strategy_equity_mean",
        ]

        _suite = SuiteEvaluator(
            base, [], {"default": "mean", "peak_recovery_max_days_strategy_equity": "mean"}
        )
        assert [check["metric_key"] for check in base.limit_checks] == [
            "cagr_fraction_strategy_equity_mean",
            "peak_recovery_max_days_strategy_equity_mean",
        ]

    def test_suite_limit_checks_keep_explicit_stat_override(self):
        from optimize import Evaluator, SuiteEvaluator
        from config.schema import get_expanded_config_prototype

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = [
            {
                "metric": "cagr_fraction_strategy_equity",
                "penalize_if": "less_than_or_equal",
                "value": 0.0,
                "reducer": "min",
            },
            {
                "metric": "drawdown_max_fraction_strategy_equity",
                "penalize_if": "greater_than",
                "value": 0.8,
            },
        ]

        base = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )
        _suite = SuiteEvaluator(
            base, [], {"default": "mean", "drawdown_max_fraction_strategy_equity": "max"}
        )

        assert [check["metric_key"] for check in base.limit_checks] == [
            "cagr_fraction_strategy_equity_min",
            "drawdown_max_fraction_strategy_equity_max",
        ]

    def test_suite_objective_scenario_must_match_context_label(self):
        from optimize import Evaluator, SuiteEvaluator
        from config.schema import get_expanded_config_prototype

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["objective_scenario"] = "base"
        mock_config["optimize"]["scoring"] = [
            {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
        ]
        base = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )

        with pytest.raises(
            ValueError,
            match="selects scenario 'base'.*not present",
        ):
            SuiteEvaluator(base, [], {"default": "mean"})

    def test_suite_limit_scenario_must_match_context_label(self):
        from optimize import Evaluator, SuiteEvaluator
        from config.schema import get_expanded_config_prototype

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = [
            {
                "metric": "drawdown_max_fraction_strategy_equity",
                "penalize_if": "greater_than",
                "scenario": "base",
                "value": 0.5,
            }
        ]
        base = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )

        with pytest.raises(
            ValueError,
            match="optimizer limit.*selects scenario 'base'.*not present",
        ):
            SuiteEvaluator(base, [], {"default": "mean"})

    def test_suite_scoring_resolves_mixed_scenario_and_aggregate_bases(self):
        from optimize import Evaluator, SuiteEvaluator
        from config.schema import get_expanded_config_prototype

        class DummyIndividual(list):
            pass

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = []
        mock_config["optimize"]["objective_scenario"] = "base"
        mock_config["optimize"]["scoring"] = [
            {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
            {
                "metric": "pain_index_fraction_strategy_equity",
                "goal": "min",
                "scenario": None,
            },
            {
                "metric": "peak_recovery_max_days_strategy_equity",
                "goal": "min",
                "scenario": None,
                "aggregate": "max",
            },
            {
                "metric": "position_held_max_days",
                "goal": "min",
                "scenario": "stress",
            },
        ]
        mock_config["backtest"]["start_date"] = "2023-01-01"
        mock_config["backtest"]["end_date"] = "2023-01-02"
        mock_config["backtest"]["coins"] = {"binance": ["BTC/USDT:USDT"]}
        set_side_universe_sources(mock_config, 'approved_coins', {"long": ["BTC"], "short": []})
        set_side_universe_sources(mock_config, 'ignored_coins', {"long": [], "short": []})

        base = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )

        def make_context(label):
            return ScenarioEvalContext(
                label=label,
                config=deepcopy(mock_config),
                exchanges=["binance"],
                hlcvs_specs={},
                btc_usd_specs={},
                msss={"binance": {}},
                timestamps={"binance": None},
                shared_hlcvs_np={"binance": np.zeros((1, 1, 5))},
                shared_btc_np={},
                attachments={"hlcvs": {}, "btc": {}},
                coin_indices={"binance": None},
                overrides={},
            )

        evaluator = SuiteEvaluator(
            base,
            [make_context("base"), make_context("stress")],
            {"default": "mean"},
        )
        individual = DummyIndividual(
            config_to_individual(mock_config, base.bounds, base.sig_digits)
        )

        scenario_analyses = [
            _core_analysis({
                "cagr_fraction_strategy_equity": 0.01,
                "pain_index_fraction_strategy_equity": 0.1,
                "peak_recovery_max_days_strategy_equity": 10.0,
                "position_held_max_days": 5.0,
            }),
            _core_analysis({
                "cagr_fraction_strategy_equity": 0.002,
                "pain_index_fraction_strategy_equity": 0.5,
                "peak_recovery_max_days_strategy_equity": 50.0,
                "position_held_max_days": 20.0,
            }),
        ]

        with patch("optimize.build_backtest_payload", return_value=object()), patch(
            "optimize.execute_backtest",
            side_effect=[(None, None, row) for row in scenario_analyses],
        ):
            objectives, penalty, metrics, _ = unpack_evaluation_payload(
                evaluator.evaluate(individual, [])
            )

        assert objectives == pytest.approx(tuple(
            2.0 / math.pi * math.atan(value)
            for value in (-0.01, 0.3, 50.0, 20.0)
        ))
        assert penalty == 0.0
        assert metrics["objectives"] == pytest.approx(
            {
                "cagr_fraction_strategy_equity": 0.01,
                "pain_index_fraction_strategy_equity": 0.3,
                "peak_recovery_max_days_strategy_equity": 50.0,
                "position_held_max_days": 20.0,
            }
        )
        # A scenario-specific objective requests only its selected population.
        assert metrics["suite_metrics"]["metrics"]["cagr_fraction_strategy_equity"]["scenarios"] == {
            "base": 0.01,
        }
        assert metrics["suite_metrics"]["metrics"]["pain_index_fraction_strategy_equity"]["scenarios"] == {
            "base": 0.1,
            "stress": 0.5,
        }

    def test_evaluate_converts_missing_evaluated_interval_to_penalty(self):
        from optimize import Evaluator, INVALID_BACKTEST_CANDIDATE_PENALTY
        from config.schema import get_expanded_config_prototype

        class DummyIndividual(list):
            pass

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = []
        mock_config["optimize"]["scoring"] = [
            {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
            {"metric": "drawdown_max_fraction_strategy_equity", "goal": "min"},
        ]

        evaluator = Evaluator(
            hlcvs_specs={"binance": object()},
            btc_usd_specs={},
            msss={"binance": {}},
            config=mock_config,
            timestamps={"binance": None},
        )
        evaluator.shared_hlcvs_np["binance"] = np.zeros((1, 1, 5))
        evaluator.shared_btc_np["binance"] = None

        individual = DummyIndividual(
            config_to_individual(mock_config, evaluator.bounds, evaluator.sig_digits)
        )

        with patch(
            "optimize.build_backtest_payload", return_value=object()
        ) as build_payload, patch(
            "optimize.execute_backtest",
            side_effect=NoEvaluatedIntervalError("no scored interval"),
        ):
            objectives, penalty, metrics, _ = unpack_evaluation_payload(
                evaluator.evaluate(individual, [])
            )

        assert objectives == (0.0, 0.0)
        assert penalty == INVALID_BACKTEST_CANDIDATE_PENALTY
        assert metrics["constraint_violation"] == INVALID_BACKTEST_CANDIDATE_PENALTY
        assert "NoEvaluatedIntervalError" in metrics["error"]
        assert metrics["stats"] == {}
        assert build_payload.call_args.kwargs["metrics_only"] is True

    class PanicException(BaseException):
        """Stand in for the PyO3 panic type without panicking in Rust."""

    @pytest.mark.parametrize(
        "error",
        [
            ValueError("optimizer scoring metric is missing"),
            ValueError("replay has no positive evaluated interval after declared warmup"),
            ValueError("hard-stop evaluation failed: equity must be finite and > 0"),
            PanicException("hard-stop evaluation failed: equity must be finite and > 0"),
        ],
    )
    def test_evaluate_propagates_unexpected_native_errors(self, error):
        from optimize import Evaluator
        from config.schema import get_expanded_config_prototype

        class DummyIndividual(list):
            pass

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = []
        mock_config["optimize"]["scoring"] = ["cagr_fraction_strategy_equity"]

        evaluator = Evaluator(
            hlcvs_specs={"binance": object()},
            btc_usd_specs={},
            msss={"binance": {}},
            config=mock_config,
            timestamps={"binance": None},
        )
        evaluator.shared_hlcvs_np["binance"] = np.zeros((1, 1, 5))
        evaluator.shared_btc_np["binance"] = None

        individual = DummyIndividual(
            config_to_individual(mock_config, evaluator.bounds, evaluator.sig_digits)
        )

        with patch("optimize.build_backtest_payload", return_value=object()), patch(
            "optimize.execute_backtest", side_effect=error
        ):
            with pytest.raises(type(error)) as exc:
                evaluator.evaluate(individual, [])
        assert exc.value is error

    def test_pymoo_async_runner_returns_penalty_for_missing_evaluated_interval(
        self,
    ):
        from optimize import Evaluator, INVALID_BACKTEST_CANDIDATE_PENALTY
        from config.schema import get_expanded_config_prototype
        from optimization.problem import PymooAsyncRecordingRunner

        class FakeAsyncResult:
            def __init__(self, value=None, exc=None):
                self._value = value
                self._exc = exc

            def ready(self):
                return True

            def get(self):
                if self._exc is not None:
                    raise self._exc
                return self._value

        class FakeAsyncPool:
            def apply_async(self, fn, args=()):
                try:
                    return FakeAsyncResult(value=fn(*args))
                except BaseException as exc:
                    return FakeAsyncResult(exc=exc)

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = []
        mock_config["optimize"]["scoring"] = [
            {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
            {"metric": "drawdown_max_fraction_strategy_equity", "goal": "min"},
        ]

        evaluator = Evaluator(
            hlcvs_specs={"binance": object()},
            btc_usd_specs={},
            msss={"binance": {}},
            config=mock_config,
            timestamps={"binance": None},
        )
        evaluator.shared_hlcvs_np["binance"] = np.zeros((1, 1, 5))
        evaluator.shared_btc_np["binance"] = None
        recorder = MagicMock()
        runner = PymooAsyncRecordingRunner(
            evaluator=evaluator,
            has_constraints=True,
            n_obj=2,
            pool=FakeAsyncPool(),
            recorder=recorder,
            template=mock_config,
            build_config_fn=individual_to_config,
            overrides_fn=optimize.optimizer_overrides,
        )
        individual = np.asarray(
            config_to_individual(mock_config, evaluator.bounds, evaluator.sig_digits),
            dtype=np.float64,
        )

        with patch("optimize.build_backtest_payload", return_value=object()), patch(
            "optimize.execute_backtest",
            side_effect=NoEvaluatedIntervalError("no scored interval"),
        ):
            results = runner(object(), [individual])

        assert len(results) == 1
        assert results[0]["F"].tolist() == [0.0, 0.0]
        assert results[0]["G"].tolist() == [INVALID_BACKTEST_CANDIDATE_PENALTY]
        assert recorder.record.call_count == 1
        recorded = recorder.record.call_args.args[0]
        assert (
            recorded["metrics"]["constraint_violation"]
            == INVALID_BACKTEST_CANDIDATE_PENALTY
        )
        assert "NoEvaluatedIntervalError" in recorded["metrics"]["error"]

    def test_suite_evaluate_converts_missing_evaluated_interval_to_penalty(self):
        from optimize import (
            Evaluator,
            SuiteEvaluator,
            INVALID_BACKTEST_CANDIDATE_PENALTY,
        )
        from config.schema import get_expanded_config_prototype

        class DummyIndividual(list):
            pass

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = []
        mock_config["optimize"]["scoring"] = ["cagr_fraction_strategy_equity"]

        base = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )
        ctx = ScenarioEvalContext(
            label="test",
            config=deepcopy(mock_config),
            exchanges=["binance"],
            hlcvs_specs={},
            btc_usd_specs={},
            msss={"binance": {}},
            timestamps={"binance": None},
            shared_hlcvs_np={"binance": np.zeros((1, 1, 5))},
            shared_btc_np={},
            attachments={"hlcvs": {}, "btc": {}},
            coin_indices={"binance": None},
            overrides={},
        )
        ctx.config["backtest"]["coins"] = {}
        evaluator = SuiteEvaluator(base, [ctx], {})
        individual = DummyIndividual(
            config_to_individual(mock_config, base.bounds, base.sig_digits)
        )

        with patch(
            "optimize.build_backtest_payload", return_value=object()
        ) as build_payload, patch(
            "optimize.execute_backtest",
            side_effect=NoEvaluatedIntervalError("no scored interval"),
        ):
            objectives, penalty, metrics, _ = unpack_evaluation_payload(
                evaluator.evaluate(individual, [])
            )

        assert objectives == (0.0,)
        assert penalty == INVALID_BACKTEST_CANDIDATE_PENALTY
        assert metrics["constraint_violation"] == INVALID_BACKTEST_CANDIDATE_PENALTY
        assert "NoEvaluatedIntervalError" in metrics["error"]
        assert metrics["suite_metrics"] == {}
        assert build_payload.call_args.kwargs["metrics_only"] is True

    def test_suite_evaluate_reuses_compiled_runtime_config_per_scenario(self):
        from optimize import Evaluator, SuiteEvaluator
        from config.schema import get_expanded_config_prototype

        class DummyIndividual(list):
            pass

        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = []
        mock_config["optimize"]["scoring"] = ["cagr_fraction_strategy_equity"]
        mock_config["backtest"]["start_date"] = "2023-01-01"
        mock_config["backtest"]["end_date"] = "2023-01-02"
        mock_config["backtest"]["coins"] = {
            "binance": ["BTC/USDT:USDT"],
            "bybit": ["BTC/USDT:USDT"],
        }
        set_side_universe_sources(mock_config, 'approved_coins', {"long": ["BTC"], "short": []})
        set_side_universe_sources(mock_config, 'ignored_coins', {"long": [], "short": []})

        base = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )
        ctx_config = deepcopy(mock_config)
        ctx = ScenarioEvalContext(
            label="test",
            config=ctx_config,
            exchanges=["binance", "bybit"],
            hlcvs_specs={},
            btc_usd_specs={},
            msss={"binance": {}, "bybit": {}},
            timestamps={"binance": None, "bybit": None},
            shared_hlcvs_np={
                "binance": np.zeros((1, 1, 5)),
                "bybit": np.zeros((1, 1, 5)),
            },
            shared_btc_np={},
            attachments={"hlcvs": {}, "btc": {}},
            coin_indices={"binance": None, "bybit": None},
            overrides={},
        )
        evaluator = SuiteEvaluator(base, [ctx], {})
        individual = DummyIndividual(
            config_to_individual(mock_config, base.bounds, base.sig_digits)
        )
        compiled_runtime = {"compiled": True}
        execution_settings = object()

        with patch(
            "optimize.compile_runtime_config", return_value=compiled_runtime
        ) as compile_cfg, patch(
            "optimize.get_backtest_execution_settings", return_value=execution_settings
        ) as get_settings, patch(
            "optimize.build_backtest_payload", return_value=object()
        ) as build_payload, patch(
            "optimize.execute_backtest",
            side_effect=[
                (None, None, _core_analysis(
                    {"cagr_fraction_strategy_equity": 0.1},
                    start_timestamp_ms=1704067200000,
                )),
                (None, None, _core_analysis(
                    {"cagr_fraction_strategy_equity": 0.1},
                    start_timestamp_ms=1704153600000,
                )),
            ],
        ):
            objectives, penalty, metrics, _ = unpack_evaluation_payload(
                evaluator.evaluate(individual, [])
            )

        assert objectives == pytest.approx((2.0 / math.pi * math.atan(-0.1),))
        assert metrics["suite_metrics"]["sources"]["test"] == {
            "binance": {"definition_version": 2, "start_timestamp_ms": 1704067200000},
            "bybit": {"definition_version": 2, "start_timestamp_ms": 1704153600000},
        }
        assert penalty == 0.0
        assert metrics["constraint_violation"] == 0.0
        assert compile_cfg.call_count == 1
        get_settings.assert_called_once_with(compiled_runtime, is_runtime_compiled=True)
        assert build_payload.call_count == 2
        for call in build_payload.call_args_list:
            assert call.kwargs["runtime_config"] is compiled_runtime
            assert call.kwargs["execution_settings"] is execution_settings
            assert call.kwargs["metrics_only"] is True

    def test_suite_evaluate_profile_payload_when_enabled(self, monkeypatch, caplog):
        from optimize import Evaluator, SuiteEvaluator
        from config.schema import get_expanded_config_prototype

        class DummyIndividual(list):
            pass

        monkeypatch.setenv("PASSIVBOT_OPTIMIZE_PROFILE", "1")
        mock_config = get_expanded_config_prototype()
        mock_config["optimize"]["limits"] = []
        mock_config["optimize"]["scoring"] = ["cagr_fraction_strategy_equity"]
        mock_config["backtest"]["start_date"] = "2023-01-01"
        mock_config["backtest"]["end_date"] = "2023-01-02"
        mock_config["backtest"]["coins"] = {"combined": ["BTC/USDT:USDT"]}
        set_side_universe_sources(mock_config, 'approved_coins', {"long": ["BTC"], "short": []})
        set_side_universe_sources(mock_config, 'ignored_coins', {"long": [], "short": []})

        base = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )
        ctx = ScenarioEvalContext(
            label="test",
            config=deepcopy(mock_config),
            exchanges=["combined"],
            hlcvs_specs={},
            btc_usd_specs={},
            msss={"combined": {}},
            timestamps={"combined": None},
            shared_hlcvs_np={"combined": np.zeros((1, 1, 5))},
            shared_btc_np={},
            attachments={"hlcvs": {}, "btc": {}},
            coin_indices={"combined": None},
            overrides={},
        )
        evaluator = SuiteEvaluator(base, [ctx], {})
        individual = DummyIndividual(
            config_to_individual(mock_config, base.bounds, base.sig_digits)
        )
        payload = type(
            "Payload",
            (),
            {
                "rust_profile": {
                    "rust_simulation_ms": 12.5,
                    "rust_core_metrics_finalize_ms": 3.25,
                }
            },
        )()

        with caplog.at_level(logging.INFO), patch(
            "optimize.build_backtest_payload", return_value=payload
        ), patch(
            "optimize.execute_backtest",
            return_value=(None, None, _core_analysis({"cagr_fraction_strategy_equity": 0.1})),
        ):
            objectives, penalty, metrics, _ = unpack_evaluation_payload(
                evaluator.evaluate(individual, [])
            )

        assert objectives == pytest.approx((2.0 / math.pi * math.atan(-0.1),))
        assert penalty == 0.0
        assert metrics["profile"]["scenarios"] == 1
        assert metrics["profile"]["exchange_evals"] == 1
        assert metrics["profile"]["total_ms"] >= 0.0
        assert "rust_backtest_ms" in metrics["profile"]
        assert metrics["profile"]["rust_simulation_ms"] == 12.5
        assert metrics["profile"]["rust_core_metrics_finalize_ms"] == 3.25
        assert any(
            "[opt-profile] suite_eval" in record.message for record in caplog.records
        )

    def test_suite_scenario_config_overrides_are_isolated_from_candidate_config(self):
        from optimize import Evaluator, SuiteEvaluator
        from config.schema import get_expanded_config_prototype

        mock_config = get_expanded_config_prototype()
        mock_config["bot"]["long"]["risk"]["max_positions"] = 2
        mock_config["backtest"]["start_date"] = "2023-01-01"
        mock_config["backtest"]["end_date"] = "2023-01-02"
        mock_config["backtest"]["coins"] = {"combined": ["BTC/USDT:USDT"]}
        set_side_universe_sources(mock_config, 'approved_coins', {"long": ["BTC"], "short": []})
        set_side_universe_sources(mock_config, 'ignored_coins', {"long": [], "short": []})

        base = Evaluator(
            hlcvs_specs={},
            btc_usd_specs={},
            msss={},
            config=mock_config,
        )
        ctx_config = deepcopy(mock_config)
        ctx_config["backtest"]["start_date"] = "2023-01-03"
        ctx_config["backtest"]["coins"] = {"combined": ["ETH/USDT:USDT"]}
        set_side_universe_sources(ctx_config, 'approved_coins', {"long": ["ETH"], "short": []})
        ctx = ScenarioEvalContext(
            label="test",
            config=ctx_config,
            exchanges=["combined"],
            hlcvs_specs={},
            btc_usd_specs={},
            msss={"combined": {}},
            timestamps={"combined": None},
            shared_hlcvs_np={"combined": np.zeros((1, 1, 5))},
            shared_btc_np={},
            attachments={"hlcvs": {}, "btc": {}},
            coin_indices={"combined": None},
            overrides={"bot.long.risk.max_positions": 7},
        )
        evaluator = SuiteEvaluator(base, [ctx], {})

        scenario_config = evaluator._build_scenario_candidate_config(mock_config, ctx)

        assert scenario_config["backtest"]["start_date"] == "2023-01-03"
        assert scenario_config["backtest"]["coins"] == {"combined": ["ETH/USDT:USDT"]}
        assert require_side_universe_sources(scenario_config, 'approved_coins') == {
            "long": ["ETH"],
            "short": [],
        }
        assert scenario_config["bot"]["long"]["risk"]["max_positions"] == 7
        assert mock_config["bot"]["long"]["risk"]["max_positions"] == 2
        assert mock_config["backtest"]["start_date"] == "2023-01-01"
        assert require_side_universe_sources(mock_config, 'approved_coins') == {"long": ["BTC"], "short": []}

    def test_suite_scenario_nested_overrides_preserve_candidate_config_sections(self):
        from optimize import Evaluator, SuiteEvaluator
        from config.schema import get_expanded_config_prototype
        from suite_runner import build_scenarios

        candidate_config = get_expanded_config_prototype()
        candidate_config["bot"]["long"]["risk"]["max_positions"] = 7
        set_side_universe_sources(candidate_config, 'approved_coins', {"long": ["ETH"], "short": ["ETH"]})
        set_side_universe_sources(candidate_config, 'ignored_coins', {"long": [], "short": []})
        scenario = build_scenarios(
            {
                "scenarios": [
                    {
                        "label": "nested",
                        "overrides": {
                            "live": {},
                            "bot": {
                                "short": {"risk": {"total_wallet_exposure_limit_ratio": 0.0}},
                                "portfolio": {"hedge_mode": True},
                            },
                        },
                    }
                ]
            },
            base_exchanges=["binance"],
        )[0][0]
        ctx_config = deepcopy(candidate_config)
        ctx = ScenarioEvalContext(
            label=scenario.label,
            config=ctx_config,
            exchanges=["binance"],
            hlcvs_specs={},
            btc_usd_specs={},
            msss={"binance": {}},
            timestamps={"binance": None},
            shared_hlcvs_np={"binance": np.zeros((1, 1, 5))},
            shared_btc_np={},
            attachments={"hlcvs": {}, "btc": {}},
            coin_indices={"binance": None},
            overrides=scenario.overrides,
        )
        evaluator = SuiteEvaluator(
            Evaluator({}, {}, {}, candidate_config),
            [ctx],
            {},
        )

        scenario_config = evaluator._build_scenario_candidate_config(
            candidate_config, ctx
        )

        assert require_side_universe_sources(scenario_config, 'approved_coins') == {
            "long": ["ETH"],
            "short": ["ETH"],
        }
        assert scenario_config['bot']["portfolio"]['hedge_mode'] is True
        assert scenario_config["bot"]["long"]["risk"]["max_positions"] == 7
        assert (
            scenario_config["bot"]["short"]["risk"]["total_wallet_exposure_limit_ratio"]
            == 0.0
        )


def _remove_nested_path(mapping, path):
    target = mapping
    for part in path[:-1]:
        target = target[part]
    target.pop(path[-1], None)


def test_config_to_individual_accepts_precomputed_optimization_shape():
    config = load_prepared_config(
        "configs/examples/default_trailing_martingale_long.json", verbose=False
    )
    shape = build_optimization_shape(config)

    result = config_to_individual(config, shape.bounds, optimization_shape=shape)

    assert len(result) == len(shape.bounds)


def test_old_starting_seed_inherits_current_template_shape_and_defaults():
    config = load_prepared_config(
        "configs/examples/default_trailing_martingale_long.json", verbose=False
    )
    shape = build_optimization_shape(config)
    stale_seed = deepcopy(config)

    bound_key, path = shape.key_paths[0]
    stale_seed["optimize"]["bounds"].pop(bound_key, None)
    _remove_nested_path(stale_seed, path)

    result = configs_to_individuals(
        [stale_seed],
        shape.bounds,
        shape.sig_digits,
        optimization_shape=shape,
    )

    assert len(result) == 1
    assert len(result[0]) == len(shape.bounds)


def test_build_pymoo_record_entry_strips_metadata():
    template = load_prepared_config(
        "configs/examples/default_trailing_martingale_long.json", verbose=False
    )
    template["_config_path"] = "artifact.json"
    bounds = extract_bounds_tuple_list_from_config(template)
    vector = config_to_individual(template, bounds, sig_digits=6)

    entry = build_pymoo_record_entry(
        vector=vector,
        metrics={"suite_metrics": {"aggregate": {"stats": {}}}},
        template=template,
        build_config_fn=individual_to_config,
        overrides_fn=optimize.optimizer_overrides,
        overrides_list=[],
    )

    assert "_config_path" not in entry["config"]
    assert "suite_metrics" in entry


def test_resume_config_mismatches_allows_suite_result_without_top_level_coins():
    entry = {
        "config_version": "v9.0.0",
        "backtest": {
            "start_date": "2024-01-01",
            "end_date": "2024-01-10",
            "exchanges": ["binance"],
            "scenarios": [{"label": "base", "coins": ["XMR"], "exchanges": ["binance"]}],
        },
        "bot": {
            "long": {
                "enabled": True,
                "universe": {"approved_coins": ["XMR"], "ignored_coins": []},
            },
            "short": {
                "enabled": False,
                "universe": {"approved_coins": [], "ignored_coins": []},
            },
        },
        "live": {},
        "optimize": {"scoring": [{"metric": "cagr_fraction_strategy_equity", "goal": "max"}]},
        "suite_metrics": {"scenario_labels": ["base"]},
    }
    metrics = entry.pop("suite_metrics")
    entry = prepare_config(entry, verbose=False)
    entry["suite_metrics"] = metrics
    entry[optimize.CONTRACT_KEY] = optimize.build_evaluation_contract(entry)
    config = deepcopy(entry)
    config["backtest"]["coins"] = {"binance": ["XMR"]}

    assert optimize._resume_config_mismatches(entry, config) == []


def test_resume_config_mismatches_treats_reducer_aliases_as_equivalent():
    entry = _resume_validation_entry()
    entry["backtest"].pop("reducer", None)
    entry["backtest"]["aggregate"] = {"default": "max"}
    entry["optimize"]["scoring"] = [
        {
            "metric": "cagr_fraction_strategy_equity",
            "goal": "max",
            "scenario": None,
            "aggregate": "max",
        }
    ]
    entry["optimize"]["limits"] = [
        {
            "metric": "peak_recovery_max_days_strategy_equity",
            "penalize_if": "greater_than",
            "stat": "max",
            "value": 100,
        }
    ]
    config = deepcopy(entry)
    config["backtest"]["reducer"] = config["backtest"].pop("aggregate")
    config["optimize"]["scoring"][0]["reducer"] = config["optimize"]["scoring"][0].pop(
        "aggregate"
    )
    config["optimize"]["limits"][0]["reducer"] = config["optimize"]["limits"][0].pop(
        "stat"
    )

    assert optimize._resume_config_mismatches(entry, config) == []


def test_resume_config_mismatches_rejects_changed_suite_scenarios():
    entry = {
        "backtest": {
            "start_date": "2024-01-01",
            "end_date": "2024-01-10",
            "exchanges": ["binance"],
            "scenarios": [{"label": "base", "coins": ["XMR"], "exchanges": ["binance"]}],
        },
        "bot": {},
        "live": {},
        "optimize": {"scoring": [{"metric": "cagr_fraction_strategy_equity", "goal": "max"}]},
        "suite_metrics": {"scenario_labels": ["base"]},
    }
    config = deepcopy(entry)
    config["backtest"]["scenarios"][0]["coins"] = ["ETH"]

    mismatches = optimize._resume_config_mismatches(entry, config)

    assert any("backtest.scenarios" in mismatch for mismatch in mismatches)


def test_resume_config_mismatches_plain_result_still_rejects_coin_change():
    entry = {
        "backtest": {
            "start_date": "2024-01-01",
            "end_date": "2024-01-10",
            "exchanges": ["binance"],
            "coins": {"binance": ["XMR"]},
        },
        "bot": {},
        "live": {},
        "optimize": {},
    }
    config = deepcopy(entry)
    config["backtest"]["coins"] = {"binance": ["ETH"]}

    mismatches = optimize._resume_config_mismatches(entry, config)

    assert any("backtest.coins" in mismatch for mismatch in mismatches)


def _resume_validation_entry():
    entry = {
        "config_version": "v9.0.0",
        "backtest": {
            "start_date": "2024-01-01",
            "end_date": "2024-01-10",
            "exchanges": ["binance"],
        },
        "bot": {
            "long": {
                "enabled": True,
                "universe": {"approved_coins": ["XMR"], "ignored_coins": []},
            },
            "short": {
                "enabled": False,
                "universe": {"approved_coins": [], "ignored_coins": []},
            },
        },
        "live": {},
        "optimize": {
            "backend": "pymoo",
            "bounds": _bounds_from_flat({"long_entry_initial_qty_fraction": [0.001, 0.01]}),
            "iters": 2,
            "population_size": 2,
            "scoring": [{"metric": "cagr_fraction_strategy_equity", "goal": "max"}],
        },
    }

    entry = prepare_config(entry, verbose=False)
    entry["backtest"]["coins"] = {"binance": ["XMR"]}
    entry[optimize.CONTRACT_KEY] = optimize.build_evaluation_contract(entry)
    return entry


def _write_msgpack_entries(path: Path, entries: list[dict]) -> None:
    from config_utils import strip_config_metadata
    packer = optimize.msgpack.Packer(use_bin_type=True)
    with open(path, "wb") as f:
        for entry in entries:
            f.write(packer.pack(strip_config_metadata(entry) if isinstance(entry, dict) else entry))


def test_resume_config_mismatches_rejects_changed_optimize_bounds():
    entry = _resume_validation_entry()
    config = deepcopy(entry)
    _apply_config_overrides(config, {"optimize.bounds.long.strategy.trailing_martingale.entry.initial_qty_fraction": [0.002, 0.02]})

    mismatches = optimize._resume_config_mismatches(entry, config)

    assert any("optimize.bounds" in mismatch for mismatch in mismatches)


def test_resume_config_mismatches_rejects_changed_backend():
    entry = _resume_validation_entry()
    config = deepcopy(entry)
    config["optimize"]["backend"] = "gpu"

    mismatches = optimize._resume_config_mismatches(entry, config)

    assert any("optimize.backend" in mismatch for mismatch in mismatches)


def test_resume_config_mismatches_treats_gpu_auto_and_conservative_as_equivalent():
    entry = _resume_validation_entry()
    entry["optimize"]["backend"] = "gpu"
    entry["optimize"]["gpu"]["tuning_mode"] = "auto"
    entry[optimize.CONTRACT_KEY] = optimize.build_evaluation_contract(entry)
    config = deepcopy(entry)
    config["optimize"]["gpu"]["tuning_mode"] = "conservative"

    assert optimize._resume_config_mismatches(entry, config) == []

    config["optimize"]["gpu"]["tuning_mode"] = "max"
    assert any("optimize.gpu" in mismatch
               for mismatch in optimize._resume_config_mismatches(entry, config))


def test_resume_config_mismatches_rejects_adding_objective_scenario_to_old_result():
    entry = _resume_validation_entry()
    config = deepcopy(entry)
    config["optimize"]["objective_scenario"] = "base"

    mismatches = optimize._resume_config_mismatches(entry, config)

    assert any(
        "optimize.objective_scenario: 'None' -> 'base'" in mismatch
        for mismatch in mismatches
    )


def test_resume_config_mismatches_allows_machine_local_optimizer_settings():
    entry = _resume_validation_entry()
    entry["optimize"]["n_cpus"] = 6
    entry["optimize"]["pareto_max_size"] = 1000
    entry["optimize"]["write_all_results"] = True
    entry["backtest"]["base_dir"] = "/old/backtests"
    entry["backtest"]["ohlcv_source_dir"] = "/input/ohlcvs"
    config = deepcopy(entry)
    config["optimize"]["n_cpus"] = 8
    config["optimize"]["pareto_max_size"] = 250
    config["optimize"]["write_all_results"] = False
    config["backtest"]["base_dir"] = "/new/backtests"
    # Input dataset selectors remain unchanged; they are validated separately.

    assert optimize._resume_config_mismatches(entry, config) == []


def test_resolve_resume_results_dir_does_not_create_missing_directory(tmp_path: Path):
    missing = tmp_path / "missing_resume_dir"

    with pytest.raises(ValueError, match="Resume directory not found"):
        optimize._resolve_resume_results_dir(str(missing))

    assert not missing.exists()


def test_require_resume_checkpoint_rejects_missing_checkpoint(tmp_path: Path):
    with pytest.raises(ValueError, match="checkpoint not found"):
        optimize._require_resume_checkpoint(str(tmp_path))


def test_require_resume_checkpoint_rejects_empty_checkpoint(tmp_path: Path):
    (tmp_path / "checkpoint.pkl").write_bytes(b"")

    with pytest.raises(ValueError, match="checkpoint is empty"):
        optimize._require_resume_checkpoint(str(tmp_path))


def test_validate_resume_results_requires_all_results(tmp_path: Path):
    config = _resume_validation_entry()

    with pytest.raises(ValueError, match="all_results.bin not found"):
        optimize._validate_resume_results(str(tmp_path), config)


def test_validate_resume_results_rejects_empty_all_results(tmp_path: Path):
    config = _resume_validation_entry()
    (tmp_path / "all_results.bin").write_bytes(b"")

    with pytest.raises(ValueError, match="all_results.bin is empty"):
        optimize._validate_resume_results(str(tmp_path), config)


def test_validate_resume_results_allows_empty_gpu_seed_bootstrap_checkpoint(
    tmp_path: Path,
):
    config = _resume_validation_entry()
    config["optimize"]["backend"] = "gpu"
    results_path = tmp_path / "all_results.bin"
    results_path.write_bytes(b"")
    checkpoint_path = tmp_path / "checkpoint.pkl"
    checkpoint = {
        optimize.CONTRACT_KEY: optimize.build_evaluation_contract(config),
        "backend": "gpu", "version": CHECKPOINT_VERSION, "completed": 0,
        "screened": 0, "sequence": 0, "phase": "idle",
        "algorithm": object(),
        "resume_config": {
            **{section: deepcopy(config[section]) for section in ("bot", "backtest", "optimize")},
            optimize.CONTRACT_KEY: optimize.build_evaluation_contract(config),
        },
    }
    with open(checkpoint_path, "wb") as file:
        pickle.dump(checkpoint, file)

    assert (
        optimize._validate_resume_results(
            str(tmp_path),
            config,
            checkpoint_path=str(checkpoint_path),
        )
        == 0
    )


def test_validate_resume_results_rejects_empty_completed_gpu_checkpoint(
    tmp_path: Path,
):
    config = _resume_validation_entry()
    config["optimize"]["backend"] = "gpu"
    (tmp_path / "all_results.bin").write_bytes(b"")
    checkpoint_path = tmp_path / "checkpoint.pkl"
    with open(checkpoint_path, "wb") as file:
        pickle.dump(
            {
                "backend": "gpu", "version": CHECKPOINT_VERSION, "completed": 1,
                "screened": 0, "sequence": 1, "phase": "idle", "algorithm": object(),
                optimize.CONTRACT_KEY: optimize.build_evaluation_contract(config),
                "resume_config": {
                    **{section: deepcopy(config[section]) for section in ("bot", "backtest", "optimize")},
                    optimize.CONTRACT_KEY: optimize.build_evaluation_contract(config),
                },
            },
            file,
        )

    with pytest.raises(ValueError, match="all_results.bin is empty"):
        optimize._validate_resume_results(
            str(tmp_path),
            config,
            checkpoint_path=str(checkpoint_path),
        )


def test_validate_resume_results_rejects_corrupt_all_results(tmp_path: Path):
    config = _resume_validation_entry()
    (tmp_path / "all_results.bin").write_bytes(b"\xc1")

    with pytest.raises(ValueError, match="invalid msgpack marker"):
        optimize._validate_resume_results(str(tmp_path), config)


def test_validate_resume_results_rejects_non_config_first_entry(tmp_path: Path):
    config = _resume_validation_entry()
    packer = optimize.msgpack.Packer(use_bin_type=True)
    (tmp_path / "all_results.bin").write_bytes(packer.pack(["not", "a", "config"]))

    with pytest.raises(
        ValueError, match="first all_results.bin entry is not a config object"
    ):
        optimize._validate_resume_results(str(tmp_path), config)


def test_validate_resume_results_rejects_non_dict_second_entry(tmp_path: Path):
    entry = _resume_validation_entry()
    packer = optimize.msgpack.Packer(use_bin_type=True)
    (tmp_path / "all_results.bin").write_bytes(
        packer.pack(strip_config_metadata(entry)) + packer.pack(1)
    )

    with pytest.raises(ValueError, match="entry 2 is not a result object"):
        optimize._validate_resume_results(str(tmp_path), deepcopy(entry))


def test_validate_resume_results_rejects_truncated_trailing_msgpack(tmp_path: Path):
    entry = _resume_validation_entry()
    packer = optimize.msgpack.Packer(use_bin_type=True)
    (tmp_path / "all_results.bin").write_bytes(packer.pack(strip_config_metadata(entry)) + b"\x81\xa1x")

    with pytest.raises(ValueError, match="truncated msgpack data"):
        optimize._validate_resume_results(str(tmp_path), deepcopy(entry))


def test_validate_resume_results_rejects_changed_search_domain(tmp_path: Path):
    entry = _resume_validation_entry()
    config = deepcopy(entry)
    _apply_config_overrides(config, {"optimize.bounds.long.strategy.trailing_martingale.entry.initial_qty_fraction": [0.002, 0.02]})
    _write_msgpack_entries(tmp_path / "all_results.bin", [entry])

    with pytest.raises(ValueError, match="critical parameters have changed"):
        optimize._validate_resume_results(str(tmp_path), config)


@pytest.mark.parametrize("compress", [False, True])
def test_validate_resume_results_preserves_auto_population_size(tmp_path: Path, compress):
    config = _resume_validation_entry()
    config["optimize"]["population_size"] = None
    config["optimize"]["compress_results_file"] = compress
    entry = build_pymoo_record_entry(
        vector=[],
        metrics={
            "definition_version": optimize.CORE_METRIC_DEFINITION_VERSION,
            "objectives": {"cagr_fraction_strategy_equity": 0.1},
        },
        template=config,
        build_config_fn=None,
        overrides_fn=None,
        prepared_config=config,
    )
    assert entry["config"]["optimize"]["population_size"] is None

    next_entry = deepcopy(entry)
    next_entry["metrics"]["objectives"]["cagr_fraction_strategy_equity"] = 0.2
    recorder = ResultRecorder(
        results_dir=str(tmp_path), sig_digits=6, flush_interval=60,
        scoring_keys=["cagr_fraction_strategy_equity"], compress=compress,
        write_all_results=True,
    )
    try:
        recorder.record(entry)
        recorder.record(next_entry)
    finally:
        recorder.close()

    assert optimize._validate_resume_results(str(tmp_path), config) == 2


@pytest.mark.parametrize("stored,current", [(128, None), (None, 128), (128, 64)])
def test_resume_config_mismatches_rejects_population_size_change(stored, current):
    entry = _resume_validation_entry()
    entry["optimize"]["population_size"] = stored
    config = deepcopy(entry)
    config["optimize"]["population_size"] = current

    assert any(
        "optimize.population_size" in diff
        for diff in optimize._resume_config_mismatches(entry, config)
    )


def test_validate_resume_results_counts_entries(tmp_path: Path):
    entry = _resume_validation_entry()
    _write_msgpack_entries(tmp_path / "all_results.bin", [entry, deepcopy(entry)])

    assert optimize._validate_resume_results(str(tmp_path), deepcopy(entry)) == 2


@pytest.mark.parametrize("compress", [False, True])
def test_resume_appends_versioned_results_without_leaking_previous_fields(tmp_path, compress):
    from config.result_records import build_result_record, extract_result_config

    legacy = _resume_validation_entry()
    metrics = {
        "definition_version": 2,
        "objectives": {"cagr_fraction_strategy_equity": 0.1},
        "gpu_seed_bootstrap": {"source_index": 0},
    }
    legacy["metrics"] = deepcopy(metrics)
    stream = tmp_path / "all_results.bin"
    _write_msgpack_entries(stream, [legacy])
    state = {}
    assert optimize._validate_resume_results(str(tmp_path), legacy, resume_state=state) == 1

    provenance = {
        "backtest_coins": legacy["backtest"]["coins"],
        optimize.CONTRACT_KEY: legacy[optimize.CONTRACT_KEY],
    }
    authored = extract_result_config(state["previous_data"])
    first = build_result_record(authored, provenance=provenance, metrics=metrics)
    second = deepcopy(first)
    second["metrics"].pop("gpu_seed_bootstrap")
    second["metrics"]["objectives"]["cagr_fraction_strategy_equity"] = 0.2
    recorder = ResultRecorder(
        results_dir=str(tmp_path), sig_digits=6, flush_interval=60,
        scoring_keys=["cagr_fraction_strategy_equity"], compress=compress,
        write_all_results=True, starting_iters=1, previous_data=state["previous_data"],
    )
    try:
        recorder.record(first)
        recorder.record(second)
    finally:
        recorder.close()

    assert list(load_results(stream)) == [state["previous_data"], first, second]
    assert optimize._validate_resume_results(str(tmp_path), legacy) == 3

    changed = deepcopy(legacy)
    changed["backtest"]["coins"]["binance"].append("BTC")
    assert any(
        "backtest.coins" in diff
        for diff in optimize._resume_config_mismatches(second, changed)
    )


def test_compressed_result_resume_clears_seed_bootstrap_metadata(tmp_path: Path):
    seed_entry = _resume_validation_entry()
    seed_entry["metrics"] = {
        "definition_version": 2,
        "objectives": {"cagr_fraction_strategy_equity": 0.1},
        "constraint_violation": 0.0,
        "gpu_seed_bootstrap": {"mode": "exact", "source_index": 0},
    }
    _write_msgpack_entries(tmp_path / "all_results.bin", [seed_entry])
    resume_state = {}
    assert (
        optimize._validate_resume_results(
            str(tmp_path),
            deepcopy(seed_entry),
            resume_state=resume_state,
        )
        == 1
    )
    recorder = ResultRecorder(
        results_dir=str(tmp_path),
        sig_digits=6,
        flush_interval=60,
        scoring_keys=["cagr_fraction_strategy_equity"],
        compress=True,
        write_all_results=True,
        starting_iters=1,
        previous_data=resume_state["previous_data"],
    )
    recorder.store.add_entry = Mock(return_value=False)
    evolution_entry = deepcopy(seed_entry)
    evolution_entry["metrics"].pop("gpu_seed_bootstrap")
    evolution_entry["metrics"]["objectives"]["cagr_fraction_strategy_equity"] = 0.2
    recorder.record(evolution_entry)
    recorder.close()

    results = list(load_results(tmp_path / "all_results.bin"))
    assert results[0]["metrics"]["gpu_seed_bootstrap"]["source_index"] == 0
    assert "gpu_seed_bootstrap" not in results[1]["metrics"]


def test_compressed_result_boundary_clears_seed_bootstrap_metadata(tmp_path: Path):
    seed_entry = _resume_validation_entry()
    seed_entry["metrics"] = {
        "definition_version": 2,
        "objectives": {"cagr_fraction_strategy_equity": 0.1},
        "constraint_violation": 0.0,
        "gpu_seed_bootstrap": {"mode": "exact", "source_index": 99},
    }
    _write_msgpack_entries(tmp_path / "all_results.bin", [seed_entry])
    recorder = ResultRecorder(
        results_dir=str(tmp_path),
        sig_digits=6,
        flush_interval=60,
        scoring_keys=["cagr_fraction_strategy_equity"],
        compress=True,
        write_all_results=True,
        starting_iters=100,
        previous_data=seed_entry,
    )
    recorder.store.add_entry = Mock(return_value=False)
    evolution_entry = deepcopy(seed_entry)
    evolution_entry["metrics"].pop("gpu_seed_bootstrap")
    evolution_entry["metrics"]["objectives"]["cagr_fraction_strategy_equity"] = 0.2
    recorder.record(evolution_entry)
    recorder.close()

    results = list(load_results(tmp_path / "all_results.bin"))
    assert results[0]["metrics"]["gpu_seed_bootstrap"]["source_index"] == 99
    assert "gpu_seed_bootstrap" not in results[1]["metrics"]


@pytest.mark.parametrize("backend", ["gpu"])
def test_restore_gpu_resume_anchor_plan_before_shape_build(tmp_path: Path, backend):
    checkpoint_path = tmp_path / "checkpoint.pkl"
    anchor_plan = {
        "anchors": [{"seed_bot": {}, "fixed_values": [], "source": "checkpoint"}],
        "fixed_keys": ["long_base_qty_fraction"],
        "key_paths": [["bot", "long", "base_qty_fraction"]],
        "strategy_kind": "trailing_martingale",
        "tunable_keys": ["long_base_qty_fraction"],
    }
    with open(checkpoint_path, "wb") as file:
        pickle.dump({"anchor_plan": anchor_plan}, file)
    config = {
        "live": {},
        "optimize": {"backend": backend},
        "bot": {"portfolio": {"strategy_kind": "trailing_martingale"}},
    }

    assert optimize._restore_gpu_resume_anchor_plan(config, str(checkpoint_path))
    assert config[optimize.ANCHOR_PLAN_KEY] == anchor_plan
    assert config[optimize.ANCHOR_PLAN_KEY] is not anchor_plan


def test_restored_gpu_anchor_plan_skips_ordinary_fine_tune_bounds():
    assert not optimize._should_apply_fine_tune_bounds(
        restored_resume_anchor_plan=True,
        installing_anchor_plan=False,
    )
    assert not optimize._should_apply_fine_tune_bounds(
        restored_resume_anchor_plan=False,
        installing_anchor_plan=True,
    )
    assert optimize._should_apply_fine_tune_bounds(
        restored_resume_anchor_plan=False,
        installing_anchor_plan=False,
    )


def test_optimizer_exit_code_is_nonzero_for_fatal_errors():
    assert optimize._optimizer_exit_code(interrupted=False, failed=True) == 1
    assert optimize._optimizer_exit_code(interrupted=True, failed=True) == 130


def test_result_recorder_all_results_write_failure_is_fatal():
    with tempfile.TemporaryDirectory() as tmpdir:
        recorder = ResultRecorder(
            results_dir=tmpdir,
            sig_digits=6,
            flush_interval=60,
            scoring_keys=["cagr_fraction_strategy_equity"],
            compress=False,
            write_all_results=True,
            bounds=[(0.0, 1.0, 0.0)] * 4,
        )
        recorder.results_file.close()

        with pytest.raises(RuntimeError, match="Error writing all_results.bin"):
            recorder.record(
                {
                    "bot": {"long": {}, "short": {}},
                    "metrics": {
                        "definition_version": 2,
                        "objectives": {"cagr_fraction_strategy_equity": 0.5},
                        "constraint_violation": 0.0,
                    },
                }
            )


def test_result_recorder_preserves_unquantized_saved_param_values():
    template = load_prepared_config(
        "configs/examples/default_trailing_martingale_long.json", verbose=False
    )
    bounds = extract_bounds_tuple_list_from_config(template)
    entry = deepcopy(template)

    _bound_key, path = get_optimization_key_paths(entry)[0]
    target = entry
    for part in path[:-1]:
        target = target[part]
    original = float(target[path[-1]])
    target[path[-1]] = original + 0.000321
    entry["metrics"] = {"definition_version": 2, "objectives": {"cagr_fraction_strategy_equity": 0.1}}
    entry["optimize"]["scoring"] = ["cagr_fraction_strategy_equity"]

    with tempfile.TemporaryDirectory() as tmpdir:
        recorder = ResultRecorder(
            results_dir=tmpdir,
            sig_digits=6,
            flush_interval=60,
            scoring_keys=["cagr_fraction_strategy_equity"],
            compress=False,
            write_all_results=False,
            bounds=bounds,
        )
        recorder.record(entry)

        pareto_files = list((Path(tmpdir) / "pareto").glob("*.json"))
        assert len(pareto_files) == 1
        saved = json.loads(pareto_files[0].read_text())
        saved_target = saved
        for part in path[:-1]:
            saved_target = saved_target[part]
        assert saved_target[path[-1]] == pytest.approx(original + 0.000321)


def test_preselect_starting_configs_treats_keyed_and_plain_specs_as_equal(
    monkeypatch, caplog
):
    import logging
    from types import SimpleNamespace

    import optimize as optimize_module
    from config.scoring import extract_objective_specs, keyed_objective_specs

    config = get_expanded_config_prototype()
    config["optimize"]["scoring"] = [
        {"metric": "cagr_fraction_strategy_equity", "goal": "max", "reducer": "mean"},
        {"metric": "cagr_fraction_strategy_equity", "goal": "max", "reducer": "min"},
    ]
    stored = keyed_objective_specs(extract_objective_specs(config))

    def fake_selection(*_args, **_kwargs):
        return SimpleNamespace(
            candidates=(), scoring_specs=tuple(stored), selected_count=1, filtered_count=2
        )

    monkeypatch.setattr(optimize_module, "select_starting_config_artifacts", fake_selection)
    with caplog.at_level(logging.WARNING):
        assert preselect_starting_configs(
            "unused", config, filter_by_limits=False, max_count=1, reducer_cfg=None
        ) == []
    assert "differs from this optimization run" not in caplog.text

    config["optimize"]["scoring"][1]["goal"] = "min"
    with caplog.at_level(logging.WARNING):
        preselect_starting_configs(
            "unused", config, filter_by_limits=False, max_count=1, reducer_cfg=None
        )
    assert "differs from this optimization run" in caplog.text
