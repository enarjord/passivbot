"""Startup banner reports effective entry activity and explains zero-capacity sides."""

import logging
from types import SimpleNamespace

import pytest

from passivbot import Passivbot


def _make_bot(
    *,
    long_enabled: bool,
    short_enabled: bool,
    long_positions: float = 2,
    short_positions: float = 2,
    long_twel: float = 1.0,
    short_twel: float = 1.0,
    bot_value=None,
):
    values = {
        ("long", "n_positions"): long_positions,
        ("short", "n_positions"): short_positions,
        ("long", "total_wallet_exposure_limit_ratio"): long_twel,
        ("short", "total_wallet_exposure_limit_ratio"): short_twel,
    }
    return SimpleNamespace(
        user="offline_fixture",
        exchange="fake",
        config={
            "bot": {
                "long": {"enabled": long_enabled},
                "short": {"enabled": short_enabled},
            }
        },
        bot_value=bot_value or (lambda side, key: values[(side, key)]),
        _live_market_orders_allowed=lambda: False,
        runtime_identity=SimpleNamespace(
            run_id="r" * 32,
            passivbot_version="9.0.0",
            python_git_dirty=False,
            python_git_commit="a" * 40,
            config_sha256="b" * 64,
            rust_source_sha256="c" * 64,
            rust_artifact_sha256="d" * 64,
        ),
    )


@pytest.mark.parametrize(
    "long_enabled,short_enabled,mode",
    [
        (True, False, "LONG only"),
        (False, True, "SHORT only"),
        (True, True, "LONG + SHORT"),
        (False, False, "DISABLED"),
    ],
)
def test_startup_banner_reports_active_and_disabled_sides(
    caplog, long_enabled, short_enabled, mode
):
    queried_sides = []

    def bot_value(side, key):
        queried_sides.append(side)
        return {"total_wallet_exposure_limit_ratio": 1.0, "n_positions": 2}[key]

    bot = _make_bot(
        long_enabled=long_enabled,
        short_enabled=short_enabled,
        bot_value=bot_value,
    )
    with caplog.at_level(logging.INFO):
        Passivbot._log_startup_banner(bot)

    assert f"Mode: {mode} " in caplog.text
    long_positions = "2" if long_enabled else "disabled"
    short_positions = "2" if short_enabled else "disabled"
    long_twel = "100%" if long_enabled else "disabled"
    short_twel = "100%" if short_enabled else "disabled"
    assert f"Max positions: L:{long_positions} S:{short_positions}" in caplog.text
    assert f"TWEL: L:{long_twel} S:{short_twel}" in caplog.text
    assert (
        f"Long: {'enabled' if long_enabled else 'disabled'}; "
        f"Short: {'enabled' if short_enabled else 'disabled'}"
    ) in caplog.text
    assert ("held-position management follows configured modes" in caplog.text) is (
        not long_enabled and not short_enabled
    )
    expected_queried = {
        side
        for side, enabled in (("long", long_enabled), ("short", short_enabled))
        if enabled
    }
    assert set(queried_sides) == expected_queried


@pytest.mark.parametrize(
    "long_enabled,short_enabled,long_pos,short_pos,long_twel,short_twel,"
    "expected_mode,expected_positions,expected_twel,expected_activation,expect_no_entries_notice",
    [
        (
            True,
            True,
            14,
            1,
            1.35,
            0.0,
            "LONG only",
            "L:14 S:inactive",
            "L:135% S:inactive",
            "Long: enabled; Short: enabled (inactive: TWEL=0%)",
            False,
        ),
        (
            True,
            True,
            0,
            2,
            1.0,
            0.5,
            "SHORT only",
            "L:inactive S:2",
            "L:inactive S:50%",
            "Long: enabled (inactive: max_positions=0); Short: enabled",
            False,
        ),
        (
            True,
            False,
            2,
            0,
            0.0,
            0.0,
            "DISABLED",
            "L:inactive S:disabled",
            "L:inactive S:disabled",
            "Long: enabled (inactive: TWEL=0%); Short: disabled",
            True,
        ),
        (
            True,
            False,
            0,
            0,
            0.0,
            0.0,
            "DISABLED",
            "L:inactive S:disabled",
            "L:inactive S:disabled",
            "Long: enabled (inactive: max_positions=0, TWEL=0%); Short: disabled",
            True,
        ),
        (
            True,
            True,
            0.4,
            1,
            1.0,
            float("nan"),
            "DISABLED",
            "L:inactive S:inactive",
            "L:inactive S:inactive",
            "Long: enabled (inactive: max_positions=0); Short: enabled (inactive: TWEL=nan)",
            True,
        ),
    ],
)
def test_startup_banner_marks_enabled_zero_capacity_sides_inactive(
    caplog,
    long_enabled,
    short_enabled,
    long_pos,
    short_pos,
    long_twel,
    short_twel,
    expected_mode,
    expected_positions,
    expected_twel,
    expected_activation,
    expect_no_entries_notice,
):
    bot = _make_bot(
        long_enabled=long_enabled,
        short_enabled=short_enabled,
        long_positions=long_pos,
        short_positions=short_pos,
        long_twel=long_twel,
        short_twel=short_twel,
    )
    with caplog.at_level(logging.INFO):
        Passivbot._log_startup_banner(bot)

    assert f"Mode: {expected_mode} " in caplog.text
    assert f"Max positions: {expected_positions}" in caplog.text
    assert f"TWEL: {expected_twel}" in caplog.text
    assert f"[boot] side activation | {expected_activation}" in caplog.text
    assert (
        "held-position management follows configured modes" in caplog.text
    ) is expect_no_entries_notice
