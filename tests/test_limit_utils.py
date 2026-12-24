import itertools
import math

import pytest

from limit_utils import compute_limit_violation, expand_limit_checks, limit_violation_scale
from config.limits import resolve_aggregate_mode, resolve_limit_stat
from config.metrics import KNOWN_METRICS, resolve_metric_value


def _single_violation(entry, value, weights=None, penalty_weight=1000.0):
    checks = expand_limit_checks([entry], weights or {}, penalty_weight=penalty_weight)
    assert len(checks) == 1
    return compute_limit_violation(checks[0], value)


def test_greater_than_limit_penalizes_excess():
    entry = {"metric": "drawdown_max_fraction_strategy_equity", "penalize_if": "greater_than", "value": 0.5}
    violation = _single_violation(entry, value=0.6, penalty_weight=10)
    assert violation == pytest.approx((0.6 - 0.5) / 0.5 * 10)


def test_less_than_limit_penalizes_deficit_with_custom_stat():
    entry = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "less_than", "value": 0.001, "reducer": "min"}
    violation = _single_violation(entry, value=0.0002, penalty_weight=5)
    assert violation == pytest.approx((0.001 - 0.0002) / 0.1 * 5)


def test_greater_than_or_equal_limit_penalizes_boundary_hit():
    entry = {"metric": "drawdown_max_fraction_strategy_equity", "penalize_if": "greater_than_or_equal", "value": 0.5}
    assert _single_violation(entry, value=0.49, penalty_weight=10) == 0.0
    assert _single_violation(entry, value=0.5, penalty_weight=10) > 0.0


def test_less_than_or_equal_limit_penalizes_boundary_hit():
    entry = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "less_than_or_equal", "value": 0.001, "reducer": "min"}
    assert _single_violation(entry, value=0.0011, penalty_weight=5) == 0.0
    assert _single_violation(entry, value=0.001, penalty_weight=5) > 0.0


def test_equal_to_limit_penalizes_exact_match_only():
    entry = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "equal_to", "value": 0.001, "reducer": "mean"}
    assert _single_violation(entry, value=0.001, penalty_weight=5) > 0.0
    assert _single_violation(entry, value=0.0011, penalty_weight=5) == 0.0


def test_not_equal_limit_penalizes_non_matching_values_only():
    entry = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "not_equal", "value": 0.001, "reducer": "mean"}
    assert _single_violation(entry, value=0.001, penalty_weight=5) == 0.0
    assert _single_violation(entry, value=0.0011, penalty_weight=5) > 0.0


def test_outside_range_penalty_hits_when_value_leaves_band():
    entry = {"metric": "loss_profit_ratio", "penalize_if": "outside_range", "range": [0.2, 0.5]}
    violation_low = _single_violation(entry, value=0.1, penalty_weight=7)
    violation_high = _single_violation(entry, value=0.9, penalty_weight=7)
    assert violation_low == pytest.approx((0.2 - 0.1) / 0.2 * 7)
    assert violation_high == pytest.approx((0.9 - 0.5) / 0.5 * 7)


def test_inside_range_penalty_hits_inside_band_only():
    entry = {"metric": "omega_ratio_strategy_equity", "penalize_if": "inside_range", "range": [1.5, 2.0]}
    violation_inside = _single_violation(entry, value=1.7, penalty_weight=11)
    violation_outside = _single_violation(entry, value=2.5, penalty_weight=11)
    assert violation_inside == pytest.approx(min(1.7 - 1.5, 2.0 - 1.7) / 2.0 * 11)
    assert violation_outside == 0.0


def test_auto_penalize_if_respects_scoring_weight_sign():
    entry = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "auto", "value": 0.0005}
    weights = {"cagr_fraction_strategy_equity": -1.0}
    violation = _single_violation(entry, value=0.0001, weights=weights, penalty_weight=3)
    assert violation == pytest.approx((0.0005 - 0.0001) / 0.1 * 3)


def test_auto_limit_without_scoring_weight_requires_explicit_direction():
    entry = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "auto", "value": 0.0005}
    with pytest.raises(ValueError, match="requires an explicit penalty direction"):
        expand_limit_checks([entry], {}, penalty_weight=1000.0)


def test_unknown_auto_limit_metric_raises_before_weight_lookup():
    entry = {"metric": "adgg", "penalize_if": "auto", "value": 0.0005}

    with pytest.raises(ValueError, match="unknown optimizer limit metric 'adgg'"):
        expand_limit_checks([entry], {}, penalty_weight=1000.0)


def test_disabled_unknown_auto_limit_is_skipped():
    entry = {
        "metric": "adgg",
        "penalize_if": "auto",
        "value": 0.0005,
        "enabled": False,
    }
    assert expand_limit_checks([entry], {}, penalty_weight=1000.0) == []


def test_disabled_limit_entry_is_skipped():
    entry = {
        "metric": "drawdown_max_fraction_strategy_equity",
        "penalize_if": "greater_than",
        "value": 0.5,
        "enabled": False,
    }
    checks = expand_limit_checks([entry], {}, penalty_weight=1000.0)
    assert checks == []


def test_unknown_limit_metric_raises_with_suggestion():
    entry = {
        "metric": "drawdown_max_fraction_strategy_equiy",
        "penalize_if": "greater_than_or_equal",
        "value": 0.5,
    }

    with pytest.raises(ValueError) as exc_info:
        expand_limit_checks([entry], {}, penalty_weight=1000.0)

    message = str(exc_info.value)
    assert "unknown optimizer limit metric 'drawdown_max_fraction_strategy_equiy'" in message
    assert "Did you mean:" in message
    assert "drawdown_max_fraction_strategy_equity" in message


def test_exact_core_limit_metric_uses_separate_reducer():
    entry = {"metric": "drawdown_max_fraction_strategy_equity", "penalize_if": "greater_than", "value": 0.8}
    checks = expand_limit_checks([entry], {}, penalty_weight=1000.0)

    assert checks[0]["metric"] == "drawdown_max_fraction_strategy_equity"
    assert checks[0]["metric_key"] == "drawdown_max_fraction_strategy_equity_mean"


def test_omitted_reducer_uses_default_instead_of_operator_direction():
    entry = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "less_than_or_equal", "value": 0.001}
    checks = expand_limit_checks(
        [entry],
        {},
        penalty_weight=1000.0,
        reducer_cfg={"default": "mean"},
    )
    assert checks[0]["reducer"] == "mean"
    assert checks[0]["metric_key"] == "cagr_fraction_strategy_equity_mean"


def test_omitted_reducer_uses_metric_specific_override():
    entry = {"metric": "drawdown_max_fraction_strategy_equity", "penalize_if": "greater_than", "value": 0.8}
    checks = expand_limit_checks(
        [entry],
        {},
        penalty_weight=1000.0,
        reducer_cfg={"default": "mean", "drawdown_max_fraction_strategy_equity": "max"},
    )
    assert checks[0]["reducer"] == "max"
    assert checks[0]["metric_key"] == "drawdown_max_fraction_strategy_equity_max"


def test_metric_value_resolution_reads_exact_stored_reducer_fields():
    metrics = {
        "cagr_fraction_strategy_equity_mean": 0.001,
        "drawdown_max_fraction_strategy_equity_max": 0.42,
    }

    assert resolve_metric_value(metrics, "cagr_fraction_strategy_equity_mean") == 0.001
    assert resolve_metric_value(metrics, "drawdown_max_fraction_strategy_equity_max") == 0.42


def test_explicit_reducer_overrides_reducer_config():
    entry = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "less_than_or_equal", "value": 0.001, "reducer": "min"}
    checks = expand_limit_checks(
        [entry],
        {},
        penalty_weight=1000.0,
        reducer_cfg={"default": "mean", "cagr_fraction_strategy_equity": "max"},
    )
    assert checks[0]["reducer"] == "min"
    assert checks[0]["metric_key"] == "cagr_fraction_strategy_equity_min"


def test_legacy_reducer_helpers_accept_legacy_keyword_arguments():
    assert resolve_aggregate_mode("cagr_fraction_strategy_equity", aggregate_cfg={"default": "max"}) == "max"
    assert (
        resolve_limit_stat(
            {"metric": "cagr_fraction_strategy_equity", "reducer": "min"},
            aggregate_cfg={"default": "max"},
        )
        == "min"
    )


def test_named_scenario_limit_uses_scenario_mean():
    entry = {
        "metric": "drawdown_max_fraction_strategy_equity",
        "penalize_if": "greater_than",
        "scenario": "base",
        "value": 0.5,
    }
    checks = expand_limit_checks(
        [entry],
        {},
        penalty_weight=1000.0,
        reducer_cfg={"default": "max"},
    )

    assert checks[0]["scenario"] == "base"
    assert checks[0]["reducer"] == "mean"
    assert checks[0]["metric_key"] == "drawdown_max_fraction_strategy_equity_mean"


def test_explicit_null_scenario_uses_suite_stat():
    entry = {
        "metric": "drawdown_max_fraction_strategy_equity",
        "penalize_if": "greater_than",
        "scenario": None,
        "reducer": "max",
        "value": 0.7,
    }
    checks = expand_limit_checks(
        [entry],
        {},
        penalty_weight=1000.0,
        reducer_cfg={"default": "mean"},
    )

    assert checks[0]["scenario"] is None
    assert checks[0]["reducer"] == "max"
    assert checks[0]["metric_key"] == "drawdown_max_fraction_strategy_equity_max"


def _raw_violated(entry, value):
    """Independent feasibility reference in native metric units."""
    mode = entry["penalize_if"]
    if mode in {"outside_range", "inside_range"}:
        low, high = entry["range"]
        return not low <= value <= high if mode == "outside_range" else low < value < high
    bound = entry["value"]
    return {
        "greater_than": value > bound, "greater_than_or_equal": value >= bound,
        "less_than": value < bound, "less_than_or_equal": value <= bound,
        "equal_to": value == bound, "not_equal": value != bound,
    }[mode]


@pytest.mark.parametrize("metric", sorted(KNOWN_METRICS))
def test_scaling_never_changes_which_values_meet_a_limit(metric):
    bounds = [-2.0, -1e-9, 0.0, 5e-324, 1e-12, 0.001, 0.45, 60.0, 1e300]
    entries = [
        {"metric": metric, "penalize_if": mode, "value": bound}
        for mode in ("greater_than", "greater_than_or_equal", "less_than",
                     "less_than_or_equal", "equal_to", "not_equal")
        for bound in bounds
    ] + [
        {"metric": metric, "penalize_if": mode, "range": [low, high]}
        for mode in ("outside_range", "inside_range")
        for low, high in itertools.combinations_with_replacement(bounds, 2)
    ]
    for entry in entries:
        edges = entry.get("range", [entry.get("value")])
        values = {0.0, -1.0, 0.3, 61.0, 1e301, math.inf, -math.inf}
        for edge in edges:
            values |= {edge, math.nextafter(edge, math.inf), math.nextafter(edge, -math.inf)}
        for value in values:
            violation = _single_violation(entry, value, penalty_weight=1e6)
            assert (violation > 0) == _raw_violated(entry, value), (entry, value, violation)


def test_equal_relative_excess_weighs_the_same_across_units():
    drawdown = {"metric": "drawdown_max_fraction_strategy_equity", "penalize_if": "greater_than", "value": 0.4}
    recovery = {"metric": "peak_recovery_max_days_strategy_equity", "penalize_if": "greater_than", "value": 60}
    growth = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "less_than", "value": 0.5}
    expected = pytest.approx(_single_violation(drawdown, 0.6))
    assert _single_violation(recovery, 90) == expected
    assert _single_violation(growth, 0.25) == expected


def test_days_and_hours_limits_are_equivalent():
    for threshold_days in (0.0, 1 / 48, 0.5, 30.0):
        days = {"metric": "position_held_max_days", "penalize_if": "greater_than", "value": threshold_days}
        hours = {"metric": "position_held_time_weighted_mean_hours", "penalize_if": "greater_than",
                 "value": threshold_days * 24}
        assert _single_violation(days, 45.0) == pytest.approx(_single_violation(hours, 45.0 * 24))


def test_one_recovery_day_no_longer_outweighs_a_large_growth_shortfall():
    recovery = {"metric": "peak_recovery_max_days_strategy_equity", "penalize_if": "greater_than", "value": 60}
    growth = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "less_than", "value": 0.5}

    def total(recovery_days, cagr):
        return _single_violation(recovery, recovery_days) + _single_violation(growth, cagr)

    assert total(62, 0.45) < total(60, 0.05)


def test_rank_recovery_and_growth_shortfalls_without_relaxing_either_limit():
    """Both candidates fail, but the smaller combined relative miss should win."""
    recovery = {"metric": "peak_recovery_max_days_strategy_equity", "penalize_if": "greater_than", "value": 60}
    growth = {"metric": "cagr_fraction_strategy_equity", "penalize_if": "less_than", "value": 0.5}

    def score(days, cagr):
        return _single_violation(recovery, days, penalty_weight=1.0) + _single_violation(
            growth, cagr, penalty_weight=1.0
        )

    low_growth = score(55, 0.15)
    slow_recovery = score(72, 0.49)
    assert low_growth == pytest.approx(0.7)
    assert slow_recovery == pytest.approx(12 / 60 + 0.01 / 0.5)
    assert 0 < slow_recovery < low_growth
    assert score(60, 0.5) == 0


@pytest.mark.parametrize("metric", sorted(KNOWN_METRICS))
def test_scale_is_continuous_and_positive_around_zero(metric):
    at_zero = limit_violation_scale(metric, 0.0)
    assert at_zero > 0
    for bound in (1e-300, 1e-9, 1e-4):
        assert limit_violation_scale(metric, bound) == at_zero
        assert limit_violation_scale(metric, -bound) == at_zero
    assert limit_violation_scale(metric, 60.0) == 60.0
    assert limit_violation_scale(metric, -60.0) == 60.0


@pytest.mark.parametrize("value", [0.01, 0.9])
def test_outside_range_matches_its_two_one_sided_limits(value):
    base = {"metric": "loss_profit_ratio"}
    band = {**base, "penalize_if": "outside_range", "range": [0.05, 0.7]}
    low = {**base, "penalize_if": "less_than", "value": 0.05}
    high = {**base, "penalize_if": "greater_than", "value": 0.7}
    assert _single_violation(band, value) == pytest.approx(
        _single_violation(low, value) + _single_violation(high, value))


def test_violation_increases_with_distance():
    entry = {"metric": "drawdown_max_fraction_strategy_equity", "penalize_if": "greater_than", "value": 0.0}
    violations = [_single_violation(entry, value) for value in (0.0, 1e-6, 0.01, 0.3, 1.0, 50.0)]
    assert violations == sorted(set(violations))


def test_infinite_violation_keeps_its_weight_semantics():
    check = {"metric": "drawdown_max_fraction_strategy_equity", "mode": "greater_than", "bound": 0.4, "scale": 0.4}
    assert compute_limit_violation({**check, "penalty_weight": 1e6}, math.inf) == math.inf
    # A zero weight cannot turn an unbounded violation into a met or a ranked limit.
    assert math.isnan(compute_limit_violation({**check, "penalty_weight": 0.0}, math.inf))
    assert compute_limit_violation({**check, "penalty_weight": 0.0}, 0.3) == 0.0
