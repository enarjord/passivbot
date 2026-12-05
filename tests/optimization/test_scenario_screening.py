"""Direct contracts for optimization.scenario_screening survivor selection."""

import warnings

import numpy as np
import pytest

from optimization.scenario_screening import (
    normalized_farthest_indices,
    screening_survivor_count,
    screening_survivor_indices,
)


def _assert_survivor_ids(indices, population_size, expected):
    assert isinstance(indices, np.ndarray)
    assert indices.dtype == np.int64
    chosen = [int(index) for index in indices]
    assert chosen == expected
    assert len(chosen) == len(set(chosen))
    assert all(0 <= index < population_size for index in chosen)


@pytest.mark.parametrize(
    ("size", "min_survivors", "survival_fraction", "expected"),
    [
        # min_survivors dominates ceil(size * survival_fraction): ceil(2.0) == 2.
        (10, 5, 0.2, 5),
        # survival_fraction dominates min_survivors: ceil(3.4) == 4.
        (10, 1, 0.34, 4),
        # min_survivors above the population clamps to size.
        (3, 10, 0.1, 3),
        # An empty population contributes no survivors.
        (0, 5, 0.5, 0),
        # ceil, rather than truncation: 7 * 0.3 == 2.1.
        (7, 1, 0.3, 3),
        # int() truncates a fractional floor before comparing it with the fraction.
        (20, 4.9, 0.1, 4),
        # A full fraction keeps the whole population when the floor is smaller.
        (6, 1, 1.0, 6),
        # A zero fraction leaves the floor in force.
        (6, 2, 0.0, 2),
    ],
)
def test_screening_survivor_count_applies_floor_fraction_and_population_cap(
    size, min_survivors, survival_fraction, expected
):
    policy = {"min_survivors": min_survivors, "survival_fraction": survival_fraction}
    assert screening_survivor_count(size, policy) == expected


def test_normalized_farthest_indices_returns_empty_for_nonpositive_count_or_no_rows():
    values = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert normalized_farthest_indices(values, 0) == []
    assert normalized_farthest_indices(values, -4) == []
    assert normalized_farthest_indices(np.empty((0, 2)), 3) == []
    assert normalized_farthest_indices(np.empty((0, 1)), 0) == []


def test_normalized_farthest_indices_keeps_input_order_when_count_covers_every_row():
    values = np.array([[3.0, 9.0], [1.0, 0.0], [8.0, 2.0]])
    assert normalized_farthest_indices(values, 3) == [0, 1, 2]
    assert normalized_farthest_indices(values, 10) == [0, 1, 2]


def test_normalized_farthest_indices_starts_at_lowest_mean_then_spreads():
    # Normalized row means are 1.0, 0.0, 0.55, 0.5. The seed is index 1.
    # The farthest point from that seed is index 0. Index 3 then beats the
    # nearer remaining point at index 2.
    values = np.array(
        [
            [1.0, 1.0],
            [0.0, 0.0],
            [0.2, 0.9],
            [1.0, 0.0],
        ]
    )
    chosen = normalized_farthest_indices(values, 3)
    assert chosen == [1, 0, 3]
    assert normalized_farthest_indices(values, 3) == chosen
    assert len(chosen) == len(set(chosen))


def test_normalized_farthest_indices_is_invariant_to_objective_column_scale():
    values = np.array(
        [
            [1.0, 1.0],
            [0.0, 0.0],
            [0.2, 0.9],
            [1.0, 0.0],
        ]
    )
    scaled = values * np.array([50.0, 0.002])
    assert normalized_farthest_indices(scaled, 3) == [1, 0, 3]
    assert normalized_farthest_indices(scaled, 3) == normalized_farthest_indices(values, 3)


def test_normalized_farthest_indices_keeps_tradeoff_extremes_and_breaks_ties_by_index():
    # Equal normalized means, so the seed is the earliest index. The second
    # pick is the opposite extreme. The two interior neighbors of the center
    # are then equidistant; the earlier available index wins.
    values = np.array(
        [
            [0.0, 1.0],
            [0.2, 0.8],
            [0.5, 0.5],
            [0.8, 0.2],
            [1.0, 0.0],
        ]
    )
    assert normalized_farthest_indices(values, 1) == [0]
    assert normalized_farthest_indices(values, 2) == [0, 4]
    assert normalized_farthest_indices(values, 3) == [0, 4, 2]
    assert normalized_farthest_indices(values, 4) == [0, 4, 2, 1]
    assert len(set(normalized_farthest_indices(values, 4))) == 4


def test_normalized_farthest_indices_handles_constant_columns_without_division_warnings():
    values = np.array(
        [
            [0.0, 7.0],
            [2.0, 7.0],
            [1.0, 7.0],
            [2.0, 7.0],
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chosen = normalized_farthest_indices(values, 3)
    assert chosen == [0, 1, 2]
    assert not any(issubclass(item.category, RuntimeWarning) for item in caught)

    # A span of exactly 1e-12 uses the constant-column divisor (not full [0, 1] rescaling).
    # With a competing second objective, dividing by 1.0 selects [0, 2], whereas rescaling
    # the 1e-12 column to [0, 1] would give it full weight and select [1, 0].
    near_constant = np.array([[1.0e-12, 0.0], [0.0, 0.5], [1.0e-12, 1.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        near_chosen = normalized_farthest_indices(near_constant, 2)
    assert near_chosen == [0, 2]
    assert not any(issubclass(item.category, RuntimeWarning) for item in caught)

    constant = np.full((3, 2), 4.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        constant_chosen = normalized_farthest_indices(constant, 2)
    assert constant_chosen == [0, 1]
    assert len(constant_chosen) == len(set(constant_chosen))
    assert not any(issubclass(item.category, RuntimeWarning) for item in caught)


@pytest.mark.parametrize(
    ("objectives", "violations"),
    [
        (np.array([0.0, 1.0]), np.array([0.0, 1.0])),
        (np.zeros((2, 2, 1)), np.zeros(2)),
        (np.zeros((2, 2)), np.zeros(3)),
        (np.zeros((3, 2)), np.zeros(1)),
    ],
)
def test_screening_survivor_indices_rejects_misaligned_inputs(objectives, violations):
    with pytest.raises(ValueError, match="screening objectives and violations must align"):
        screening_survivor_indices(objectives, violations, count=1)


def test_screening_survivor_indices_returns_empty_int64_when_nothing_can_be_selected():
    objectives = np.array([[0.0, 1.0], [1.0, 0.0]])
    violations = np.zeros(2)
    for count in (0, -3):
        chosen = screening_survivor_indices(objectives, violations, count=count)
        _assert_survivor_ids(chosen, len(objectives), [])
        assert chosen.shape == (0,)

    empty = screening_survivor_indices(np.empty((0, 2)), np.empty((0,)), count=4)
    _assert_survivor_ids(empty, 0, [])
    assert empty.shape == (0,)


def test_screening_survivor_indices_prefers_feasible_rows_over_better_objectives():
    # Index 0 dominates both objectives but is infeasible. A negative finite
    # violation is feasible and outranks a zero violation on the later front.
    objectives = np.array(
        [
            [0.0, 0.0],
            [10.0, 10.0],
            [5.0, 5.0],
        ]
    )
    violations = np.array([1.0, 0.0, -0.5])
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=1), 3, [2]
    )
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=2), 3, [2, 1]
    )
    full = screening_survivor_indices(objectives, violations, count=99)
    _assert_survivor_ids(full, 3, [2, 1, 0])
    repeated = screening_survivor_indices(objectives, violations, count=99)
    assert np.array_equal(full, repeated)


def test_screening_survivor_indices_exhausts_earlier_fronts_before_later_ones():
    # Fronts are {1, 2, 5}, then {0, 3}, then {4}. A budget that covers a
    # front keeps nondominated-sort order. The first spill into {0, 3} is the
    # earlier index because those two normalized means tie.
    objectives = np.array(
        [
            [1.0, 4.0],
            [2.0, 2.0],
            [4.0, 1.0],
            [3.0, 3.0],
            [5.0, 5.0],
            [0.5, 3.0],
        ]
    )
    violations = np.zeros(len(objectives))
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=3), 6, [1, 2, 5]
    )
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=4), 6, [1, 2, 5, 0]
    )
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=5), 6, [1, 2, 5, 0, 3]
    )
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=6), 6, [1, 2, 5, 0, 3, 4]
    )


def test_screening_survivor_indices_diversifies_an_overfull_pareto_front():
    objectives = np.array(
        [
            [0.0, 1.0],
            [0.2, 0.8],
            [0.5, 0.5],
            [0.8, 0.2],
            [1.0, 0.0],
        ]
    )
    violations = np.zeros(len(objectives))
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=2), 5, [0, 4]
    )
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=3), 5, [0, 4, 2]
    )
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=4), 5, [0, 4, 2, 1]
    )
    # Covering the only front restores nondominated-sort order.
    covered = screening_survivor_indices(objectives, violations, count=5)
    _assert_survivor_ids(covered, 5, [0, 1, 2, 3, 4])
    assert np.array_equal(
        covered, screening_survivor_indices(objectives, violations, count=8)
    )


def test_screening_survivor_indices_ranks_finite_infeasible_before_nonfinite():
    # -inf, NaN, and +inf all sort after every finite positive violation.
    # Exact violation ties, and the non-finite group, break by ascending index.
    violations = np.array([5.0, 1.0, 1.0, 3.0, np.nan, np.inf, -np.inf, 0.5])
    objectives = np.arange(len(violations) * 2, dtype=float).reshape(len(violations), 2)
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=4),
        len(violations),
        [7, 1, 2, 3],
    )
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=6),
        len(violations),
        [7, 1, 2, 3, 0, 4],
    )
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=8),
        len(violations),
        [7, 1, 2, 3, 0, 4, 5, 6],
    )


def test_screening_survivor_indices_does_not_treat_nonfinite_violation_as_feasible():
    # Index 0 has the best objectives and a non-finite violation. Index 3 is
    # also better on objectives than the feasible row, but NaN stays infeasible.
    objectives = np.array(
        [
            [0.0, 0.0],
            [9.0, 9.0],
            [1.0, 1.0],
            [0.5, 0.5],
        ]
    )
    violations = np.array([-np.inf, -1.0, 2.0, np.nan])
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=1), 4, [1]
    )
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=2), 4, [1, 2]
    )
    _assert_survivor_ids(
        screening_survivor_indices(objectives, violations, count=4), 4, [1, 2, 0, 3]
    )
