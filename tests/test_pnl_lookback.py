"""Direct unit tests for the realized-PnL lookback contract."""

import dataclasses
import math

import pytest

from config.pnl_lookback import (
    FULL_HISTORY_LOOKBACK_DAYS_SENTINEL,
    ONE_DAY_MS,
    ONE_MINUTE_MS,
    PnlsLookback,
    normalize_pnls_max_lookback_days_config_value,
    parse_pnls_max_lookback_days,
)

NOW_MS = 1_780_000_000_123
DAY_MS = 86_400_000

ALL_SPELLINGS = ["all", "ALL", "All", " all ", "\taLl\n"]

INVALID_VALUES = [
    -1,
    -0.001,
    FULL_HISTORY_LOOKBACK_DAYS_SENTINEL,
    "-1",
    " -30 ",
    math.nan,
    math.inf,
    -math.inf,
    "nan",
    "inf",
    "-inf",
    "Infinity",
    "",
    "   ",
    "al",
    "all days",
    "30d",
    "1,5",
    "none",
    None,
    [],
    {},
    object(),
]


def _window(days):
    return PnlsLookback(mode="window", days=days)


def _all():
    return PnlsLookback(mode="all", days=math.inf)


def test_module_constants():
    assert FULL_HISTORY_LOOKBACK_DAYS_SENTINEL == -1.0
    assert ONE_MINUTE_MS == 60_000
    assert ONE_DAY_MS == 86_400_000.0


# PnlsLookback


def test_pnls_lookback_is_immutable():
    lookback = _window(30.0)

    with pytest.raises(dataclasses.FrozenInstanceError):
        lookback.days = 1.0


def test_all_lookback_properties():
    lookback = _all()

    assert lookback.is_all is True
    assert lookback.display_value == "all"
    assert lookback.to_backtest_days_value() == FULL_HISTORY_LOOKBACK_DAYS_SENTINEL


@pytest.mark.parametrize("minimum_ms", [0, 1, ONE_MINUTE_MS, 10 * DAY_MS])
@pytest.mark.parametrize("now_ms", [0, 1, NOW_MS])
def test_all_lookback_has_no_window_or_start(now_ms, minimum_ms):
    lookback = _all()

    assert lookback.to_window_ms(minimum_ms=minimum_ms) is None
    assert lookback.to_start_ms(now_ms, minimum_ms=minimum_ms) is None
    assert lookback.event_history_start_ms(now_ms) is None
    assert lookback.hsl_window_ms() is None
    assert lookback.balance_history_start_ms(now_ms) is None
    assert lookback.fill_cache_age_limit_ms(now_ms) is None


@pytest.mark.parametrize("days", [0.0, 0.5, 30.0, 365.25])
def test_window_lookback_properties(days):
    lookback = _window(days)

    assert lookback.is_all is False
    assert lookback.display_value == days
    assert lookback.to_backtest_days_value() == days


@pytest.mark.parametrize(
    "days, expected_ms",
    [
        (1.0, DAY_MS),
        (30.0, 30 * DAY_MS),
        (0.5, 43_200_000),
        (1.5, 129_600_000),
        (1.0 / 24.0, 3_600_000),
        (1.0 / 1440.0, ONE_MINUTE_MS),
        (365.25, 31_557_600_000),
    ],
)
def test_window_lookback_converts_days_to_milliseconds(days, expected_ms):
    lookback = _window(days)

    for result in (
        lookback.to_window_ms(),
        lookback.to_window_ms(minimum_ms=1),
        lookback.hsl_window_ms(),
    ):
        assert result == expected_ms
        assert type(result) is int
    assert lookback.to_start_ms(NOW_MS) == NOW_MS - expected_ms
    assert lookback.event_history_start_ms(NOW_MS) == NOW_MS - expected_ms
    assert lookback.balance_history_start_ms(NOW_MS) == NOW_MS - expected_ms
    assert lookback.fill_cache_age_limit_ms(NOW_MS) == NOW_MS - expected_ms


@pytest.mark.parametrize("fraction_ms, expected_ms", [(1000.4, 1000), (1000.6, 1001)])
def test_window_lookback_rounds_to_nearest_millisecond(fraction_ms, expected_ms):
    assert _window(fraction_ms / ONE_DAY_MS).to_window_ms(minimum_ms=1) == expected_ms


@pytest.mark.parametrize("days", [0.0, 1e-12, 1.0 / DAY_MS])
def test_tiny_windows_use_each_consumers_minimum(days):
    lookback = _window(days)

    assert lookback.to_window_ms() == ONE_MINUTE_MS
    assert lookback.to_start_ms(NOW_MS) == NOW_MS - ONE_MINUTE_MS
    assert lookback.hsl_window_ms() == ONE_MINUTE_MS
    assert lookback.balance_history_start_ms(NOW_MS) == NOW_MS - ONE_MINUTE_MS
    assert lookback.event_history_start_ms(NOW_MS) == NOW_MS - 1
    assert lookback.fill_cache_age_limit_ms(NOW_MS) == NOW_MS - 1


def test_sub_minute_window_is_floored_only_for_minute_minimum_consumers():
    lookback = _window(30_000 / ONE_DAY_MS)

    assert lookback.event_history_start_ms(NOW_MS) == NOW_MS - 30_000
    assert lookback.fill_cache_age_limit_ms(NOW_MS) == NOW_MS - 30_000
    assert lookback.hsl_window_ms() == ONE_MINUTE_MS
    assert lookback.balance_history_start_ms(NOW_MS) == NOW_MS - ONE_MINUTE_MS


@pytest.mark.parametrize(
    "days, minimum_ms, expected_ms",
    [
        (0.0, 0, 0),
        (0.0, 5, 5),
        (1.0, 2 * DAY_MS, 2 * DAY_MS),
        (3.0, 2 * DAY_MS, 3 * DAY_MS),
        (0.0, 1500.9, 1500),
    ],
)
def test_window_lookback_honors_custom_minimum(days, minimum_ms, expected_ms):
    lookback = _window(days)

    assert lookback.to_window_ms(minimum_ms=minimum_ms) == expected_ms
    assert lookback.to_start_ms(NOW_MS, minimum_ms=minimum_ms) == NOW_MS - expected_ms


@pytest.mark.parametrize(
    "now_ms, expected_start_ms",
    [
        (DAY_MS + 1, 1),
        (DAY_MS, 0),
        (DAY_MS - 1, -1),
        (0, -DAY_MS),
    ],
)
def test_window_start_is_not_clamped_at_the_epoch(now_ms, expected_start_ms):
    lookback = _window(1.0)

    assert lookback.to_start_ms(now_ms) == expected_start_ms
    assert lookback.event_history_start_ms(now_ms) == expected_start_ms
    assert lookback.balance_history_start_ms(now_ms) == expected_start_ms
    assert lookback.fill_cache_age_limit_ms(now_ms) == expected_start_ms


@pytest.mark.parametrize("now_ms", [float(NOW_MS) + 0.9, str(NOW_MS)])
def test_window_start_coerces_now_to_integer_milliseconds(now_ms):
    result = _window(1.0).to_start_ms(now_ms)

    assert result == NOW_MS - DAY_MS
    assert type(result) is int


@pytest.mark.parametrize(
    "span_ms",
    [1, 999, ONE_MINUTE_MS, 90 * ONE_MINUTE_MS + 7, DAY_MS - 1, 90 * DAY_MS + 12_345, NOW_MS],
)
def test_fractional_day_window_derived_from_start_round_trips_exactly(span_ms):
    start_ms = NOW_MS - span_ms
    lookback = _window((NOW_MS - start_ms) / ONE_DAY_MS)

    assert lookback.event_history_start_ms(NOW_MS) == start_ms
    assert lookback.fill_cache_age_limit_ms(NOW_MS) == start_ms


# parse_pnls_max_lookback_days


@pytest.mark.parametrize("value", ALL_SPELLINGS)
def test_parse_accepts_all_ignoring_case_and_whitespace(value):
    lookback = parse_pnls_max_lookback_days(value)

    assert lookback == _all()
    assert lookback.is_all is True


@pytest.mark.parametrize(
    "value, expected_days",
    [
        (0, 0.0),
        (0.0, 0.0),
        ("0", 0.0),
        (1, 1.0),
        (30, 30.0),
        (0.25, 0.25),
        (1e-9, 1e-9),
        ("30", 30.0),
        (" 7.5 ", 7.5),
        ("1e2", 100.0),
        ("1E2", 100.0),
        ("+3", 3.0),
    ],
)
def test_parse_accepts_finite_non_negative_days(value, expected_days):
    lookback = parse_pnls_max_lookback_days(value)

    assert lookback == _window(expected_days)
    assert type(lookback.days) is float
    assert lookback.is_all is False


@pytest.mark.parametrize("value", INVALID_VALUES)
def test_parse_rejects_invalid_values(value):
    with pytest.raises(ValueError, match=r"^live\.pnls_max_lookback_days must be >= 0 or 'all'"):
        parse_pnls_max_lookback_days(value)


@pytest.mark.parametrize("value", [None, -1, math.nan])
def test_parse_error_reports_custom_field_name_and_value(value):
    with pytest.raises(ValueError) as excinfo:
        parse_pnls_max_lookback_days(value, field_name="backtest.some_lookback")

    assert str(excinfo.value) == f"backtest.some_lookback must be >= 0 or 'all', got {value!r}"


@pytest.mark.parametrize("value", [None, "garbage"])
def test_parse_error_chains_the_conversion_failure(value):
    with pytest.raises(ValueError) as excinfo:
        parse_pnls_max_lookback_days(value)

    assert isinstance(excinfo.value.__cause__, (TypeError, ValueError))


# normalize_pnls_max_lookback_days_config_value


@pytest.mark.parametrize("value", ALL_SPELLINGS)
def test_normalize_canonicalizes_all(value):
    assert normalize_pnls_max_lookback_days_config_value(value) == "all"


@pytest.mark.parametrize(
    "value, expected",
    [(0, 0.0), (30, 30.0), ("30", 30.0), (" 7.5 ", 7.5), (0.25, 0.25), ("1e2", 100.0)],
)
def test_normalize_returns_numeric_days_as_float(value, expected):
    result = normalize_pnls_max_lookback_days_config_value(value)

    assert result == expected
    assert type(result) is float


@pytest.mark.parametrize("value", [" ALL ", "45", 0, 12.5])
def test_normalize_is_idempotent(value):
    once = normalize_pnls_max_lookback_days_config_value(value)

    assert normalize_pnls_max_lookback_days_config_value(once) == once


@pytest.mark.parametrize("value", INVALID_VALUES)
def test_normalize_rejects_invalid_values(value):
    with pytest.raises(ValueError, match=r"^live\.pnls_max_lookback_days must be >= 0 or 'all'"):
        normalize_pnls_max_lookback_days_config_value(value)


def test_normalize_error_reports_custom_field_name():
    with pytest.raises(ValueError, match=r"^backtest\.some_lookback must be >= 0 or 'all'"):
        normalize_pnls_max_lookback_days_config_value(-5, field_name="backtest.some_lookback")
