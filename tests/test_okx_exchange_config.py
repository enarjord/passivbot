import logging
import sys
import types
from unittest.mock import AsyncMock, Mock

import pytest


sys.modules.setdefault(
    "passivbot_rust",
    types.SimpleNamespace(
        qty_to_cost=lambda *args, **kwargs: 0.0,
        round_dynamic=lambda x, y=None: x,
        calc_order_price_gap_fraction=lambda *args, **kwargs: 0.0,
        hysteresis=lambda x, y, z: x,
    ),
)

from ccxt.base.errors import MarginModeAlreadySet

from exchanges.okx import OKXBot
from live.event_bus import EventTypes
from live.event_emitters import emit_exchange_config_refresh_event


SYMBOL = "BTC/USDT:USDT"


def _make_bot(cca, emitter=None):
    bot = OKXBot.__new__(OKXBot)
    bot.cca = cca
    bot.okx_pm_account = False
    bot._get_margin_mode_for_symbol = lambda symbol: "cross"
    bot._calc_leverage_for_symbol = lambda symbol: 5
    bot._emit_exchange_config_refresh_event = emitter or Mock()
    return bot


def _outcome_event_kwargs(bot):
    bot._emit_exchange_config_refresh_event.assert_called_once()
    return bot._emit_exchange_config_refresh_event.call_args.kwargs


@pytest.mark.asyncio
async def test_okx_margin_response_emits_confirmed_outcome_and_keeps_info_log(caplog):
    cca = types.SimpleNamespace(
        set_margin_mode=AsyncMock(return_value={"code": "0", "apiKey": "SECRET"})
    )
    bot = _make_bot(cca)

    with caplog.at_level(logging.INFO):
        await bot.update_exchange_config_by_symbols([SYMBOL])

    cca.set_margin_mode.assert_awaited_once_with("cross", symbol=SYMBOL, params={"lever": 5})
    assert _outcome_event_kwargs(bot) == {
        "context": "update_exchange_config_by_symbols",
        "operation": "set_margin_mode",
        "status": "succeeded",
        "symbol": SYMBOL,
        "outcome": "confirmed",
        "response_code": None,
        "error": None,
        "level": "info",
    }
    assert "margin=ok" in caplog.text
    assert "SECRET" not in caplog.text


@pytest.mark.asyncio
async def test_okx_59107_emits_unchanged_debug_outcome_and_demotes_legacy_log(caplog):
    cca = types.SimpleNamespace(
        set_margin_mode=AsyncMock(side_effect=RuntimeError('{"code":"59107","apiKey":"SECRET"}')),
        market=Mock(return_value={"id": "BTC-USDT-SWAP"}),
        fetch_leverage=AsyncMock(return_value={"info": [
            {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": side, "lever": "5"}
            for side in ("long", "short")
        ]}),
    )
    bot = _make_bot(cca)

    with caplog.at_level(logging.DEBUG):
        await bot.update_exchange_config_by_symbols([SYMBOL])

    assert _outcome_event_kwargs(bot) == {
        "context": "update_exchange_config_by_symbols",
        "operation": "set_margin_mode",
        "status": "succeeded",
        "symbol": SYMBOL,
        "outcome": "unchanged",
        "response_code": "59107",
        "error": None,
        "level": "debug",
    }
    record = next(record for record in caplog.records if "margin=ok (unchanged)" in record.message)
    assert record.levelno == logging.DEBUG
    cca.fetch_leverage.assert_awaited_once_with(SYMBOL, params={"marginMode": "cross"})
    assert "SECRET" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("lever_value", ["5", "5.00000000"])
async def test_okx_59107_accepts_instrument_scoped_cross_leverage_row(caplog, lever_value):
    cca = types.SimpleNamespace(
        set_margin_mode=AsyncMock(side_effect=RuntimeError('{"code":"59107","apiKey":"SECRET"}')),
        market=Mock(return_value={"id": "BTC-USDT-SWAP"}),
        fetch_leverage=AsyncMock(
            return_value={
                "info": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "mgnMode": "cross",
                        "posSide": "",
                        "lever": lever_value,
                    }
                ]
            }
        ),
    )
    bot = _make_bot(cca)

    with caplog.at_level(logging.DEBUG):
        await bot.update_exchange_config_by_symbols([SYMBOL])

    assert _outcome_event_kwargs(bot) == {
        "context": "update_exchange_config_by_symbols",
        "operation": "set_margin_mode",
        "status": "succeeded",
        "symbol": SYMBOL,
        "outcome": "unchanged",
        "response_code": "59107",
        "error": None,
        "level": "debug",
    }
    cca.fetch_leverage.assert_awaited_once_with(SYMBOL, params={"marginMode": "cross"})
    assert "margin=ok (unchanged)" in caplog.text
    assert "SECRET" not in caplog.text


@pytest.mark.asyncio
async def test_okx_59107_rejects_fractional_leverage_that_rounds_in_float():
    exc = RuntimeError('{"code":"59107"}')
    cca = types.SimpleNamespace(
        set_margin_mode=AsyncMock(side_effect=exc),
        market=Mock(return_value={"id": "BTC-USDT-SWAP"}),
        fetch_leverage=AsyncMock(
            return_value={
                "info": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "mgnMode": "cross",
                        "posSide": "",
                        "lever": "5.0000000000000001",
                    }
                ]
            }
        ),
    )
    bot = _make_bot(cca)

    with pytest.raises(RuntimeError) as failure:
        await bot.update_exchange_config_by_symbols([SYMBOL])
    assert failure.value is exc
    assert _outcome_event_kwargs(bot)["status"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("short_leverage", [None, "5.5", "6"])
async def test_okx_59107_requires_matching_leverage_on_both_sides(short_leverage):
    exc = RuntimeError('{"code":"59107"}')
    rows = [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "long", "lever": "5"}]
    if short_leverage is not None:
        rows.append({
            "instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "short",
            "lever": short_leverage,
        })
    bot = _make_bot(types.SimpleNamespace(
        set_margin_mode=AsyncMock(side_effect=exc),
        market=Mock(return_value={"id": "BTC-USDT-SWAP"}),
        fetch_leverage=AsyncMock(return_value={"info": rows}),
    ))
    with pytest.raises(RuntimeError) as failure:
        await bot.update_exchange_config_by_symbols([SYMBOL])
    assert failure.value is exc
    assert _outcome_event_kwargs(bot)["status"] == "failed"


@pytest.mark.asyncio
async def test_okx_isolated_margin_rejects_empty_pos_side_on_already_set():
    exc = MarginModeAlreadySet("already set")
    cca = types.SimpleNamespace(
        set_margin_mode=AsyncMock(side_effect=exc),
        market=Mock(return_value={"id": "BTC-USDT-SWAP"}),
        fetch_leverage=AsyncMock(
            return_value={
                "info": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "mgnMode": "isolated",
                        "posSide": "",
                        "lever": "5",
                    }
                ]
            }
        ),
    )
    bot = _make_bot(cca)
    bot._get_margin_mode_for_symbol = lambda symbol: "isolated"

    with pytest.raises(MarginModeAlreadySet) as failure:
        await bot.update_exchange_config_by_symbols([SYMBOL])
    assert failure.value is exc
    assert _outcome_event_kwargs(bot)["status"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("margin_mode", "hedge_mode", "leverage", "fetched", "expected"),
    [
        # Cross margin + hedge mode: instrument-scoped empty posSide or both long & short
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5"}]},
            True,
        ),
        (
            "cross",
            True,
            5,
            {
                "info": [
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "long", "lever": "5"},
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "short", "lever": "5"},
                ]
            },
            True,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "long", "lever": "5"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "short", "lever": "5"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "net", "lever": "5"}]},
            False,
        ),
        # Cross margin + net mode: single row with posSide "net" or ""
        (
            "cross",
            False,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5"}]},
            True,
        ),
        (
            "cross",
            False,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "net", "lever": "5"}]},
            True,
        ),
        (
            "cross",
            False,
            5,
            {
                "info": [
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "net", "lever": "5"},
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5"},
                ]
            },
            False,
        ),
        (
            "cross",
            False,
            5,
            {
                "info": [
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "long", "lever": "5"},
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "short", "lever": "5"},
                ]
            },
            False,
        ),
        # Isolated margin: strictly side-specific, never accepts empty posSide
        (
            "isolated",
            True,
            5,
            {
                "info": [
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "isolated", "posSide": "long", "lever": "5"},
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "isolated", "posSide": "short", "lever": "5"},
                ]
            },
            True,
        ),
        (
            "isolated",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "isolated", "posSide": "", "lever": "5"}]},
            False,
        ),
        (
            "isolated",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "isolated", "posSide": "net", "lever": "5"}]},
            False,
        ),
        (
            "isolated",
            False,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "isolated", "posSide": "net", "lever": "5"}]},
            True,
        ),
        (
            "isolated",
            False,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "isolated", "posSide": "", "lever": "5"}]},
            False,
        ),
        # Duplicate rows, extra rows, field mismatches, non-finite/bool lever, malformed payloads
        (
            "cross",
            True,
            5,
            {
                "info": [
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5"},
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5"},
                ]
            },
            False,
        ),
        (
            "cross",
            True,
            5,
            {
                "info": [
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "long", "lever": "5"},
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "short", "lever": "5"},
                    {"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5"},
                ]
            },
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "ETH-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "isolated", "posSide": "", "lever": "5"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5.00000000"}]},
            True,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": 5}]},
            True,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": 5.0}]},
            True,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5.0000000000000001"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": " 5"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5 "}]},
            False,
        ),
        (
            "cross",
            True,
            50,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5_0"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "5x"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": ""}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "sNaN"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": float("nan")}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "6"}]},
            False,
        ),
        (
            "cross",
            True,
            1,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": True}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "nan"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": "", "lever": "inf"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "lever": "5"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": [{"instId": "BTC-USDT-SWAP", "mgnMode": "cross", "posSide": None, "lever": "5"}]},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": []},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": "not-a-list"},
            False,
        ),
        (
            "cross",
            True,
            5,
            {"info": ["not-a-dict"]},
            False,
        ),
    ],
)
async def test_okx_configured_leverage_matches_validation(
    margin_mode, hedge_mode, leverage, fetched, expected
):
    cca = types.SimpleNamespace(
        market=Mock(return_value={"id": "BTC-USDT-SWAP"}),
        fetch_leverage=AsyncMock(return_value=fetched),
    )
    bot = _make_bot(cca)
    bot.hedge_mode = hedge_mode
    bot.okx_dual_side = hedge_mode

    assert await bot._configured_leverage_matches(SYMBOL, margin_mode, leverage) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("portfolio_margin", "margin_mode"), [(False, "cross"), (True, "isolated")]
)
async def test_okx_51039_emits_warning_failure_outcome_and_raises(
    caplog, portfolio_margin, margin_mode
):
    exc = RuntimeError('{"code":"51039","apiKey":"SECRET"}')
    cca = types.SimpleNamespace(
        set_margin_mode=AsyncMock(side_effect=exc)
    )
    bot = _make_bot(cca)
    bot.okx_pm_account = portfolio_margin
    bot._get_margin_mode_for_symbol = lambda symbol: margin_mode

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError) as failure:
            await bot.update_exchange_config_by_symbols([SYMBOL])
    assert failure.value is exc

    assert _outcome_event_kwargs(bot) == {
        "context": "update_exchange_config_by_symbols",
        "operation": "set_margin_mode",
        "status": "failed",
        "symbol": SYMBOL,
        "outcome": "failed",
        "response_code": "51039",
        "error": exc,
        "level": "warning",
    }
    assert "unable to adjust margin mode/leverage" in caplog.text
    assert "SECRET" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("account_level", ["4", "pm"])
async def test_okx_portfolio_margin_51039_completes_symbol_setup(account_level, caplog):
    cca = types.SimpleNamespace(
        private_get_account_config=AsyncMock(
            return_value={"data": [{"posMode": "long_short_mode", "acctLv": account_level}]}
        ),
        set_margin_mode=AsyncMock(side_effect=RuntimeError('{"code":"51039","apiKey":"SECRET"}')),
    )
    bot = _make_bot(cca)

    with caplog.at_level(logging.WARNING):
        await bot._detect_account_config()
        assert await bot.update_exchange_configs([SYMBOL]) == {SYMBOL}
        assert await bot.update_exchange_configs([SYMBOL]) == {SYMBOL}

    assert bot.already_updated_exchange_config_symbols == {SYMBOL}
    assert bot._last_exchange_config_failed_attempt_symbols == set()
    cca.set_margin_mode.assert_awaited_once_with("cross", symbol=SYMBOL, params={"lever": 5})
    assert _outcome_event_kwargs(bot) == {
        "context": "update_exchange_config_by_symbols",
        "operation": "set_margin_mode",
        "status": "degraded",
        "symbol": SYMBOL,
        "outcome": "portfolio_margin_noop",
        "response_code": "51039",
        "error": None,
        "level": "warning",
    }
    assert "OKX Portfolio Margin governs cross leverage" in caplog.text
    assert "SECRET" not in caplog.text


@pytest.mark.asyncio
async def test_okx_generic_failure_emits_bounded_error_outcome(caplog):
    exc = RuntimeError("https://example.invalid/api?apiKey=SECRET")
    cca = types.SimpleNamespace(
        set_margin_mode=AsyncMock(side_effect=exc)
    )
    bot = _make_bot(cca)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError) as failure:
            await bot.update_exchange_config_by_symbols([SYMBOL])
    assert failure.value is exc

    assert _outcome_event_kwargs(bot) == {
        "context": "update_exchange_config_by_symbols",
        "operation": "set_margin_mode",
        "status": "failed",
        "symbol": SYMBOL,
        "outcome": "failed",
        "response_code": None,
        "error": exc,
        "level": "error",
    }
    assert "cross-margin update failed" in caplog.text
    assert "error_type=RuntimeError" in caplog.text
    assert "SECRET" not in caplog.text


@pytest.mark.asyncio
async def test_okx_hostile_failure_event_uses_bounded_exception_projection(caplog):
    hostile_error_type = type(
        "HostileTokenClass",
        (RuntimeError,),
        {"__module__": "hostile.example.invalid"},
    )
    exc = hostile_error_type(
        "credential=supersecret token=event-token "
        "https://example.invalid/config Traceback: hostile-message"
    )
    cca = types.SimpleNamespace(set_margin_mode=AsyncMock(side_effect=exc))
    bot = _make_bot(cca)
    bot._emit_live_event = Mock()
    bot._emit_exchange_config_refresh_event = lambda **kwargs: (
        emit_exchange_config_refresh_event(bot, **kwargs)
    )

    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError) as failure:
            await bot.update_exchange_config_by_symbols([SYMBOL])
    assert failure.value is exc

    bot._emit_live_event.assert_called_once()
    event_type, = bot._emit_live_event.call_args.args
    event_kwargs = bot._emit_live_event.call_args.kwargs
    assert event_type == EventTypes.EXCHANGE_CONFIG_REFRESH
    assert event_kwargs["data"]["error_type"] == "RuntimeError"
    event_repr = repr(event_kwargs)
    for unsafe_value in (
        "HostileTokenClass",
        "hostile-message",
        "example.invalid",
        "credential",
        "supersecret",
        "event-token",
        "Traceback",
    ):
        assert unsafe_value not in event_repr
    assert "cross-margin update failed" in caplog.text


@pytest.mark.asyncio
async def test_okx_hostile_event_failure_logs_bounded_type_and_preserves_success(caplog):
    hostile_error_type = type(
        "HostileTokenClass",
        (RuntimeError,),
        {"__module__": "hostile.example.invalid"},
    )
    emitter_error = hostile_error_type(
        "credential=supersecret token=event-token "
        "https://example.invalid/config Traceback: hostile-message"
    )
    cca = types.SimpleNamespace(set_margin_mode=AsyncMock(return_value={"code": "0"}))
    bot = _make_bot(cca, emitter=Mock(side_effect=emitter_error))

    with caplog.at_level(logging.DEBUG):
        await bot.update_exchange_config_by_symbols([SYMBOL])

    assert any(
        record.getMessage()
        == "[event] failed to emit OKX exchange config-refresh outcome | "
        "error_type=RuntimeError"
        for record in caplog.records
    )
    assert "margin=ok" in caplog.text
    for unsafe_value in (
        "HostileTokenClass",
        "hostile-message",
        "example.invalid",
        "credential",
        "supersecret",
        "event-token",
        "Traceback",
    ):
        assert unsafe_value not in caplog.text


@pytest.mark.asyncio
async def test_okx_exchange_config_event_failure_does_not_change_success_control_flow(caplog):
    cca = types.SimpleNamespace(set_margin_mode=AsyncMock(return_value={"code": "0"}))
    emitter = Mock(side_effect=RuntimeError("event sink unavailable"))
    bot = _make_bot(cca, emitter=emitter)

    with caplog.at_level(logging.INFO):
        await bot.update_exchange_config_by_symbols([SYMBOL])

    emitter.assert_called_once()
    cca.set_margin_mode.assert_awaited_once_with("cross", symbol=SYMBOL, params={"lever": 5})
    assert "margin=ok" in caplog.text


@pytest.mark.asyncio
async def test_okx_invalid_leverage_propagates_before_write():
    cca = types.SimpleNamespace(set_margin_mode=AsyncMock())
    bot = _make_bot(cca)
    bot._calc_leverage_for_symbol = Mock(
        side_effect=RuntimeError("apiKey=SECRET task creation failed")
    )

    with pytest.raises(RuntimeError, match="task creation failed"):
        await bot.update_exchange_config_by_symbols([SYMBOL])

    cca.set_margin_mode.assert_not_awaited()
    bot._emit_exchange_config_refresh_event.assert_not_called()
