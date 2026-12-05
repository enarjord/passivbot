"""Direct unit tests for the shared live/backtest strategy warmup contract."""

import dataclasses
import json
import math
from pathlib import Path

import pytest

from strategy_warmup import (
    STRATEGY_WARMUP_1M_PROBE_KEYS,
    STRATEGY_WARMUP_H1_PROBE_KEYS,
    STRATEGY_WARMUP_M1_LOG_RANGE_PROBE_KEYS,
    StrategyWarmupRequirements,
    iter_strategy_warmup_flat_bound_keys,
    positive_finite_warmup_value,
    strategy_abs_max_weight,
    strategy_warmup_requirements,
    strategy_warmup_value,
)

ROOT_DIR = Path(__file__).resolve().parents[1]

NON_NUMERIC_VALUES = [None, "", "abc", "12m", [], {}, object()]
NON_FINITE_VALUES = [math.nan, math.inf, -math.inf, "nan", "inf", "-inf"]


def _nested(path, value):
    result = value
    for part in reversed(path):
        result = {part: result}
    return result


def _requirements_tuple(requirements):
    return (
        requirements.max_1m_span_minutes,
        requirements.max_m1_log_range_span_minutes,
        requirements.max_h1_span_hours,
    )


# positive_finite_warmup_value


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 1.0),
        (1440, 1440.0),
        (0.5, 0.5),
        (844.90759, 844.90759),
        (1e-12, 1e-12),
        ("60", 60.0),
        (" 2.5 ", 2.5),
        ("1e3", 1000.0),
    ],
)
def test_positive_finite_warmup_value_returns_positive_values_as_float(value, expected):
    result = positive_finite_warmup_value(value, context="span")

    assert result == expected
    assert type(result) is float


@pytest.mark.parametrize("value", [0, 0.0, -0.0, -1, -1e-12, -1440.0, "0", "-5"])
def test_positive_finite_warmup_value_maps_non_positive_values_to_zero(value):
    result = positive_finite_warmup_value(value, context="span")

    assert result == 0.0
    assert math.copysign(1.0, result) == 1.0


@pytest.mark.parametrize("value", NON_NUMERIC_VALUES)
def test_positive_finite_warmup_value_rejects_non_numeric_values(value):
    with pytest.raises(ValueError, match="invalid warmup value for span") as excinfo:
        positive_finite_warmup_value(value, context="span")

    assert isinstance(excinfo.value.__cause__, (TypeError, ValueError))


@pytest.mark.parametrize("value", NON_FINITE_VALUES)
def test_positive_finite_warmup_value_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="invalid warmup value for span"):
        positive_finite_warmup_value(value, context="span")


@pytest.mark.parametrize("value", ["bad", math.nan])
@pytest.mark.parametrize(
    "symbol, rendered_symbol",
    [("BTC/USDT:USDT", "BTC/USDT:USDT"), (None, "unknown"), ("", "unknown")],
)
def test_positive_finite_warmup_value_error_carries_labels(value, symbol, rendered_symbol):
    with pytest.raises(ValueError) as excinfo:
        positive_finite_warmup_value(
            value,
            context="long.some_span",
            symbol=symbol,
            error_label="live warmup",
        )

    message = str(excinfo.value)
    assert "live warmup" in message
    assert "long.some_span" in message
    assert rendered_symbol in message
    assert repr(value) in message


# strategy_warmup_value


@pytest.mark.parametrize(
    "key, paths",
    [
        ("ema_span_0_minutes", [("entry", "ema_span_0_minutes"), ("ema_span_0_minutes",)]),
        ("ema_span_1_minutes", [("entry", "ema_span_1_minutes"), ("ema_span_1_minutes",)]),
        (
            "log_range_ema_span_minutes",
            [
                ("log_range_ema_span_minutes",),
                ("entry_log_range_ema_span_minutes",),
                ("offset_log_range_ema_span_minutes",),
            ],
        ),
        (
            "entry_log_range_ema_span_minutes",
            [("entry_log_range_ema_span_minutes",), ("log_range_ema_span_minutes",)],
        ),
        ("offset_log_range_ema_span_minutes", [("offset_log_range_ema_span_minutes",)]),
        (
            "log_range_ema_span_1h_candles",
            [
                ("log_range_ema_span_1h_candles",),
                ("offset_log_range_ema_span_1h_candles",),
                ("entry_log_range_ema_span_1h_candles",),
                ("entry", "volatility_ema_span_hours"),
            ],
        ),
        (
            "entry_log_range_ema_span_1h_candles",
            [
                ("entry", "volatility_ema_span_hours"),
                ("entry_log_range_ema_span_1h_candles",),
                ("log_range_ema_span_1h_candles",),
            ],
        ),
        (
            "offset_log_range_ema_span_1h_candles",
            [("offset_log_range_ema_span_1h_candles",)],
        ),
    ],
)
def test_strategy_warmup_value_takes_maximum_across_every_alias_path(key, paths):
    for winner in paths:
        params = {}
        for path in paths:
            value = 500.0 if path == winner else 10.0
            if len(path) == 2:
                params.setdefault(path[0], {})[path[1]] = value
            else:
                params[path[0]] = value

        assert strategy_warmup_value(params, key, pside="long") == 500.0
        assert strategy_warmup_value(_nested(winner, 77.0), key, pside="long") == 77.0


def test_strategy_warmup_value_falls_back_to_literal_key_for_unmapped_keys():
    params = {"custom_span": 42, "entry": {"custom_span": 9000}}

    assert strategy_warmup_value(params, "custom_span", pside="long", optional=False) == 42.0


def test_strategy_warmup_value_does_not_apply_aliases_to_narrow_keys():
    params = {"log_range_ema_span_minutes": 100.0, "log_range_ema_span_1h_candles": 200.0}

    assert strategy_warmup_value(params, "offset_log_range_ema_span_minutes", pside="long") == 0.0
    assert (
        strategy_warmup_value(params, "offset_log_range_ema_span_1h_candles", pside="long") == 0.0
    )


@pytest.mark.parametrize(
    "params",
    [{}, {"entry": {}}, {"entry": None}, {"entry": 5.0}, {"unrelated": 5.0}],
)
def test_strategy_warmup_value_missing_paths_are_zero_when_optional(params):
    assert strategy_warmup_value(params, "ema_span_0_minutes", pside="long") == 0.0
    assert strategy_warmup_value(params, "ema_span_0_minutes", pside="long", optional=True) == 0.0


@pytest.mark.parametrize(
    "params",
    [{}, {"entry": {}}, {"entry": None}, {"entry": 5.0}, {"unrelated": 5.0}],
)
def test_strategy_warmup_value_missing_required_paths_raise_key_error(params):
    with pytest.raises(KeyError) as excinfo:
        strategy_warmup_value(params, "ema_span_0_minutes", pside="short", optional=False)

    message = str(excinfo.value.args[0])
    assert "short" in message
    assert "entry.ema_span_0_minutes" in message
    assert "ema_span_0_minutes" in message


@pytest.mark.parametrize("value", [0.0, -10.0])
def test_strategy_warmup_value_present_non_positive_value_satisfies_required_path(value):
    params = {"entry": {"ema_span_0_minutes": value}}

    assert (
        strategy_warmup_value(params, "ema_span_0_minutes", pside="long", optional=False) == 0.0
    )


def test_strategy_warmup_value_ignores_non_positive_alias_when_another_is_positive():
    params = {"entry": {"ema_span_0_minutes": -100.0}, "ema_span_0_minutes": 30.0}

    assert strategy_warmup_value(params, "ema_span_0_minutes", pside="long") == 30.0


@pytest.mark.parametrize("value", ["bad", None, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("optional", [True, False])
def test_strategy_warmup_value_rejects_invalid_alias_even_with_a_valid_sibling(value, optional):
    params = {"entry": {"ema_span_0_minutes": 100.0}, "ema_span_0_minutes": value}

    with pytest.raises(ValueError) as excinfo:
        strategy_warmup_value(
            params,
            "ema_span_0_minutes",
            pside="long",
            symbol="ETH",
            optional=optional,
            error_label="live warmup",
        )

    message = str(excinfo.value)
    assert "live warmup" in message
    assert "long.ema_span_0_minutes" in message
    assert "ETH" in message
    assert repr(value) in message


def test_strategy_warmup_value_error_names_the_nested_path():
    params = {"entry": {"volatility_ema_span_hours": "bad"}}

    with pytest.raises(ValueError) as excinfo:
        strategy_warmup_value(params, "log_range_ema_span_1h_candles", pside="short")

    message = str(excinfo.value)
    assert "short.entry.volatility_ema_span_hours" in message
    assert "unknown" in message
    assert "'bad'" in message


# strategy_warmup_requirements


@pytest.mark.parametrize("params", [None, [], (), "ema_span_0_minutes", 5, 1.5])
def test_strategy_warmup_requirements_rejects_non_dict_input(params):
    with pytest.raises(TypeError) as excinfo:
        strategy_warmup_requirements(params, pside="short")

    message = str(excinfo.value)
    assert "short" in message
    assert type(params).__name__ in message


def test_strategy_warmup_requirements_of_empty_params_are_zero():
    requirements = strategy_warmup_requirements({}, pside="long")

    assert requirements == StrategyWarmupRequirements(0.0, 0.0, 0.0)


def test_strategy_warmup_requirements_are_immutable():
    requirements = strategy_warmup_requirements({}, pside="long")

    with pytest.raises(dataclasses.FrozenInstanceError):
        requirements.max_h1_span_hours = 1.0


@pytest.mark.parametrize(
    "path, expected",
    [
        (("entry", "ema_span_0_minutes"), (7.0, 0.0, 0.0)),
        (("ema_span_0_minutes",), (7.0, 0.0, 0.0)),
        (("entry", "ema_span_1_minutes"), (7.0, 0.0, 0.0)),
        (("ema_span_1_minutes",), (7.0, 0.0, 0.0)),
        (("log_range_ema_span_minutes",), (7.0, 7.0, 0.0)),
        (("entry_log_range_ema_span_minutes",), (7.0, 7.0, 0.0)),
        (("offset_log_range_ema_span_minutes",), (7.0, 7.0, 0.0)),
        (("log_range_ema_span_1h_candles",), (0.0, 0.0, 7.0)),
        (("entry_log_range_ema_span_1h_candles",), (0.0, 0.0, 7.0)),
        (("offset_log_range_ema_span_1h_candles",), (0.0, 0.0, 7.0)),
        (("entry", "volatility_ema_span_hours"), (0.0, 0.0, 7.0)),
    ],
)
def test_strategy_warmup_requirements_route_each_probe_path(path, expected):
    requirements = strategy_warmup_requirements(_nested(path, 7.0), pside="long")

    assert _requirements_tuple(requirements) == expected


@pytest.mark.parametrize(
    "params, expected",
    [
        pytest.param(
            {
                "entry": {
                    "ema_span_0_minutes": 800.0,
                    "ema_span_1_minutes": 1200.5,
                    "ema_gate_mode": "all",
                    "threshold_base": 0.03,
                },
                "close": {"qty_fraction": 0.9},
                "log_range_ema_span_minutes": 540.0,
                "log_range_ema_span_1h_candles": 950.0,
            },
            (1200.5, 540.0, 950.0),
            id="trailing_martingale-price-ema-largest",
        ),
        pytest.param(
            {
                "entry": {"ema_span_0_minutes": 20.0, "ema_span_1_minutes": 30.0},
                "log_range_ema_span_minutes": 2000.0,
                "log_range_ema_span_1h_candles": 12.0,
            },
            (2000.0, 2000.0, 12.0),
            id="trailing_martingale-log-range-largest",
        ),
        pytest.param(
            {
                "ema_span_0_minutes": 600.0,
                "ema_span_1_minutes": 190.0,
                "offset_log_range_ema_span_minutes": 128.0,
                "offset_log_range_ema_span_1h_candles": 3452.0,
                "offset_log_range_1m_slope": 0.1,
                "base_qty_fraction": 0.2,
            },
            (600.0, 128.0, 3452.0),
            id="ema_anchor-price-ema-largest",
        ),
        pytest.param(
            {
                "ema_span_0_minutes": 20.0,
                "ema_span_1_minutes": 30.0,
                "offset_log_range_ema_span_minutes": 1288.0,
                "offset_log_range_ema_span_1h_candles": 24.0,
            },
            (1288.0, 1288.0, 24.0),
            id="ema_anchor-log-range-largest",
        ),
    ],
)
@pytest.mark.parametrize("pside", ["long", "short"])
def test_strategy_warmup_requirements_for_supported_strategy_shapes(params, expected, pside):
    requirements = strategy_warmup_requirements(params, pside=pside)

    assert _requirements_tuple(requirements) == expected


def test_strategy_warmup_requirements_take_maximum_when_aliases_coexist():
    params = {
        "entry": {
            "ema_span_0_minutes": 10.0,
            "ema_span_1_minutes": 20.0,
            "volatility_ema_span_hours": 90.0,
        },
        "ema_span_0_minutes": 40.0,
        "log_range_ema_span_minutes": 15.0,
        "entry_log_range_ema_span_minutes": 35.0,
        "offset_log_range_ema_span_minutes": 25.0,
        "log_range_ema_span_1h_candles": 50.0,
        "entry_log_range_ema_span_1h_candles": 70.0,
        "offset_log_range_ema_span_1h_candles": 60.0,
    }

    requirements = strategy_warmup_requirements(params, pside="long")

    assert requirements == StrategyWarmupRequirements(40.0, 35.0, 90.0)


@pytest.mark.parametrize(
    "kind, filename, minute_paths, log_range_path, hour_path",
    [
        (
            "trailing_martingale",
            "default_trailing_martingale_long.json",
            [
                ("entry", "ema_span_0_minutes"),
                ("entry", "ema_span_1_minutes"),
                ("log_range_ema_span_minutes",),
            ],
            "log_range_ema_span_minutes",
            "log_range_ema_span_1h_candles",
        ),
        (
            "ema_anchor",
            "ema_anchor_long.json",
            [
                ("ema_span_0_minutes",),
                ("ema_span_1_minutes",),
                ("offset_log_range_ema_span_minutes",),
            ],
            "offset_log_range_ema_span_minutes",
            "offset_log_range_ema_span_1h_candles",
        ),
    ],
)
def test_strategy_warmup_requirements_read_tracked_example_strategies(
    kind, filename, minute_paths, log_range_path, hour_path
):
    config = json.loads((ROOT_DIR / "configs" / "examples" / filename).read_text())
    params = config["bot"]["global"]["strategy"][kind]
    minute_values = []
    for path in minute_paths:
        value = params
        for part in path:
            value = value[part]
        minute_values.append(float(value))

    requirements = strategy_warmup_requirements(params, pside="long")

    assert requirements == StrategyWarmupRequirements(
        max_1m_span_minutes=max(minute_values),
        max_m1_log_range_span_minutes=float(params[log_range_path]),
        max_h1_span_hours=float(params[hour_path]),
    )


@pytest.mark.parametrize(
    "path",
    [
        ("entry", "ema_span_0_minutes"),
        ("ema_span_1_minutes",),
        ("log_range_ema_span_minutes",),
        ("offset_log_range_ema_span_1h_candles",),
        ("entry", "volatility_ema_span_hours"),
    ],
)
@pytest.mark.parametrize("value", ["bad", None, math.nan, math.inf])
def test_strategy_warmup_requirements_reject_invalid_spans_with_labels(path, value):
    with pytest.raises(ValueError) as excinfo:
        strategy_warmup_requirements(
            _nested(path, value), pside="short", symbol="SOL", error_label="live warmup"
        )

    message = str(excinfo.value)
    assert "live warmup" in message
    assert f"short.{'.'.join(path)}" in message
    assert "SOL" in message
    assert repr(value) in message


def test_probe_key_groups_are_stable():
    expected_1m = {
        "ema_span_0_minutes",
        "ema_span_1_minutes",
        "log_range_ema_span_minutes",
        "offset_log_range_ema_span_minutes",
        "entry_log_range_ema_span_minutes",
    }
    expected_m1_lr = {
        "log_range_ema_span_minutes",
        "offset_log_range_ema_span_minutes",
        "entry_log_range_ema_span_minutes",
    }
    expected_h1 = {
        "log_range_ema_span_1h_candles",
        "entry_log_range_ema_span_1h_candles",
        "offset_log_range_ema_span_1h_candles",
    }
    assert len(STRATEGY_WARMUP_1M_PROBE_KEYS) == len(expected_1m)
    assert set(STRATEGY_WARMUP_1M_PROBE_KEYS) == expected_1m
    assert len(STRATEGY_WARMUP_M1_LOG_RANGE_PROBE_KEYS) == len(expected_m1_lr)
    assert set(STRATEGY_WARMUP_M1_LOG_RANGE_PROBE_KEYS) == expected_m1_lr
    assert len(STRATEGY_WARMUP_H1_PROBE_KEYS) == len(expected_h1)
    assert set(STRATEGY_WARMUP_H1_PROBE_KEYS) == expected_h1


# iter_strategy_warmup_flat_bound_keys


def test_iter_strategy_warmup_flat_bound_keys_minutes():
    keys = iter_strategy_warmup_flat_bound_keys("1m")
    expected = {
        "long_ema_span_0_minutes",
        "long_ema_span_1_minutes",
        "long_log_range_ema_span_minutes",
        "long_offset_log_range_ema_span_minutes",
        "long_entry_log_range_ema_span_minutes",
        "long_entry_ema_span_0_minutes",
        "long_entry_ema_span_1_minutes",
        "short_ema_span_0_minutes",
        "short_ema_span_1_minutes",
        "short_log_range_ema_span_minutes",
        "short_offset_log_range_ema_span_minutes",
        "short_entry_log_range_ema_span_minutes",
        "short_entry_ema_span_0_minutes",
        "short_entry_ema_span_1_minutes",
    }
    assert len(keys) == len(expected)
    assert set(keys) == expected


def test_iter_strategy_warmup_flat_bound_keys_hours():
    keys = iter_strategy_warmup_flat_bound_keys("1h")
    expected = {
        "long_log_range_ema_span_1h_candles",
        "long_entry_log_range_ema_span_1h_candles",
        "long_entry_volatility_ema_span_hours",
        "long_offset_log_range_ema_span_1h_candles",
        "short_log_range_ema_span_1h_candles",
        "short_entry_log_range_ema_span_1h_candles",
        "short_entry_volatility_ema_span_hours",
        "short_offset_log_range_ema_span_1h_candles",
    }
    assert len(keys) == len(expected)
    assert set(keys) == expected


@pytest.mark.parametrize(
    "minute_names, hour_names",
    [
        pytest.param(
            ("entry_ema_span_0_minutes", "entry_ema_span_1_minutes", "log_range_ema_span_minutes"),
            ("log_range_ema_span_1h_candles",),
            id="trailing_martingale",
        ),
        pytest.param(
            ("ema_span_0_minutes", "ema_span_1_minutes", "offset_log_range_ema_span_minutes"),
            ("offset_log_range_ema_span_1h_candles",),
            id="ema_anchor",
        ),
    ],
)
@pytest.mark.parametrize("pside", ["long", "short"])
def test_flat_bound_keys_cover_strategy_span_bounds_in_the_right_unit(
    minute_names, hour_names, pside
):
    minute_keys = set(iter_strategy_warmup_flat_bound_keys("1m"))
    hour_keys = set(iter_strategy_warmup_flat_bound_keys("1h"))
    expected_minutes = {f"{pside}_{name}" for name in minute_names}
    expected_hours = {f"{pside}_{name}" for name in hour_names}

    assert expected_minutes <= minute_keys
    assert expected_hours <= hour_keys
    assert not expected_minutes & hour_keys
    assert not expected_hours & minute_keys


# strategy_abs_max_weight


def _abs_max_weight(params, paths, **overrides):
    kwargs = {
        "paths": paths,
        "pside": "long",
        "context": "strategy long.entry 1h log-range slopes",
        "symbol": "BTC",
        "optional": True,
    }
    kwargs.update(overrides)
    return strategy_abs_max_weight(params, **kwargs)


WEIGHT_PATHS = (("entry", "slope"), ("entry_slope",), ("offset_slope",))


@pytest.mark.parametrize(
    "params, expected",
    [
        ({"entry": {"slope": 0.5}}, 0.5),
        ({"entry": {"slope": -0.5}}, 0.5),
        ({"entry": {"slope": 0.5}, "entry_slope": -2.0, "offset_slope": 1.0}, 2.0),
        ({"entry": {"slope": -3.0}, "entry_slope": 2.0}, 3.0),
        ({"entry_slope": "-1.25"}, 1.25),
        ({"offset_slope": -1e-12}, 1e-12),
    ],
)
@pytest.mark.parametrize("optional", [True, False])
def test_strategy_abs_max_weight_returns_largest_magnitude(params, expected, optional):
    result = _abs_max_weight(params, WEIGHT_PATHS, optional=optional)

    assert result == expected
    assert type(result) is float


@pytest.mark.parametrize("value", [0.0, -0.0])
def test_strategy_abs_max_weight_present_zero_satisfies_required_path(value):
    assert _abs_max_weight({"entry_slope": value}, WEIGHT_PATHS, optional=False) == 0.0


@pytest.mark.parametrize("params", [{}, {"entry": {}}, {"entry": 1.0}, {"slope": 1.0}])
def test_strategy_abs_max_weight_missing_paths_are_zero_when_optional(params):
    assert _abs_max_weight(params, WEIGHT_PATHS, optional=True) == 0.0


@pytest.mark.parametrize("params", [{}, {"entry": {}}, {"entry": 1.0}, {"slope": 1.0}])
def test_strategy_abs_max_weight_missing_required_paths_raise_key_error(params):
    with pytest.raises(KeyError) as excinfo:
        _abs_max_weight(params, WEIGHT_PATHS, optional=False)

    message = str(excinfo.value.args[0])
    assert "long.entry 1h log-range slopes" in message
    assert "entry.slope" in message
    assert "entry_slope" in message
    assert "offset_slope" in message


@pytest.mark.parametrize("value", NON_NUMERIC_VALUES + NON_FINITE_VALUES)
@pytest.mark.parametrize("optional", [True, False])
def test_strategy_abs_max_weight_rejects_invalid_values_even_with_a_valid_sibling(
    value, optional
):
    params = {"entry": {"slope": 1.0}, "offset_slope": value}

    with pytest.raises(ValueError) as excinfo:
        _abs_max_weight(params, WEIGHT_PATHS, optional=optional, error_label="live warmup")

    message = str(excinfo.value)
    assert "live warmup" in message
    assert "long.offset_slope" in message
    assert "BTC" in message
    assert repr(value) in message


def test_strategy_abs_max_weight_error_uses_default_label_and_unknown_symbol():
    with pytest.raises(ValueError) as excinfo:
        _abs_max_weight({"entry": {"slope": "bad"}}, WEIGHT_PATHS, pside="short", symbol=None)

    message = str(excinfo.value)
    assert "warmup" in message
    assert "short.entry.slope" in message
    assert "unknown" in message
    assert "'bad'" in message
