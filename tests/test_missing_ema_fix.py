"""Tests for MissingEma fix: EMA paths and error handling."""

import asyncio
import logging
import math
import time
import json
import pytest
import numpy as np

from candlestick_manager import (
    CandlestickManager,
    CANDLE_DTYPE,
    ONE_MIN_MS,
    _floor_minute,
)
from passivbot_exceptions import FatalBotException

ONE_HOUR_MS = 3_600_000


def _make_cm(tmp_path):
    return CandlestickManager(exchange=None, exchange_name="ex", cache_dir=str(tmp_path / "caches"))


@pytest.fixture
def live_rms_candle_manager(tmp_path):
    with _make_cm(tmp_path) as manager:
        yield manager


def _bind_live_rms_source(bot, manager, get_candles):
    # Keep the real window, memo and scope logic while stubbing other indicators.
    manager.get_candles = get_candles
    bot.cm.get_rms_emas = manager.get_rms_emas
    bot.cm.prune_rms_emas = manager.prune_rms_emas
    bot.cm.cached_rms_ema = manager.cached_rms_ema
    bot.cm.rms_unverified_gap_minutes = manager.rms_unverified_gap_minutes


# ---------------------------------------------------------------------------
# get_latest_ema_close with leading gaps → finite result
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_latest_ema_close_with_leading_gaps(tmp_path, monkeypatch):
    """When leading candles are missing, EMA should still return a finite value."""
    cm = _make_cm(tmp_path)
    fixed_now_ms = 1_725_590_400_000  # 2024-09-06 00:00:00 UTC
    monkeypatch.setattr("time.time", lambda: fixed_now_ms / 1000.0)

    span = 10
    # Create only the last 3 candles out of the 10 expected
    base = fixed_now_ms - span * ONE_MIN_MS
    arr = []
    for i in range(span - 3, span):
        ts = base + i * ONE_MIN_MS
        arr.append((ts, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 1.0))
    arr = np.array(arr, dtype=CANDLE_DTYPE)
    symbol = "SPARSE/USDT"
    cm._cache[symbol] = arr

    ema = await cm.get_latest_ema_close(symbol, float(span))
    assert math.isfinite(ema), f"EMA should be finite, got {ema}"
    assert ema > 0


@pytest.mark.asyncio
async def test_get_latest_ema_close_no_candles_returns_nan(tmp_path, monkeypatch):
    """When there are zero candles, EMA should return NaN (not crash)."""
    cm = _make_cm(tmp_path)
    fixed_now_ms = 1_725_590_400_000
    monkeypatch.setattr("time.time", lambda: fixed_now_ms / 1000.0)

    symbol = "EMPTY/USDT"
    cm._cache[symbol] = np.empty((0,), dtype=CANDLE_DTYPE)

    ema = await cm.get_latest_ema_close(symbol, 5.0)
    assert math.isnan(ema)




def _rust_bot_params(**overrides):
    params = {
        "close_grid_qty_fraction": 1.0,
        "close_trailing_retracement_base": 0.0,
        "close_trailing_qty_fraction": 0.0,
        "close_trailing_threshold_base": 0.0,
        "entry_grid_reentry_qty_multiplier": 1.0,
        "entry_log_range_1h_slope": 0.0,
        "entry_log_range_1m_slope": 0.0,
        "entry_exposure_ratio_slope": 0.0,
        "entry_grid_threshold_base": 0.02,
        "entry_log_range_ema_span_1h_candles": 0.0,
        "entry_log_range_ema_span_minutes": 60.0,
        "entry_initial_ema_distance_fraction": 0.0,
        "entry_initial_qty_fraction": 0.1,
        "entry_trailing_reentry_qty_multiplier": 0.0,
        "entry_trailing_retracement_base": 0.0,
        "entry_trailing_threshold_base": 0.0,
        "forager_log_range_ema_span_minutes": 10.0,
        "forager_volume_ema_span_minutes": 10.0,
        "ema_span_0_minutes": 10.0,
        "ema_span_1_minutes": 20.0,
        "n_positions": 1,
        "total_wallet_exposure_limit_ratio": 1.0,
        "wallet_exposure_limit_ratio": 1.0,
        "risk_wel_enforcer_threshold_ratio": 0.0,
        "risk_twel_enforcer_threshold_ratio": 0.0,
        "risk_we_excess_allowance_fraction": 0.0,
        "unstuck_ema_distance_fraction": 0.0,
        "unstuck_ema_span_0_minutes": 10.0,
        "unstuck_ema_span_1_minutes": 20.0,
        "unstuck_loss_allowance_fraction": 0.0,
        "unstuck_exposure_trigger_ratio": 0.0,
    }
    params.update(overrides)
    return params


def _rust_strategy_params(**overrides):
    params = {
        "log_range_ema_span_1h_candles": 0.0,
        "log_range_ema_span_minutes": 60.0,
        "entry": {
            "ema_span_0_minutes": 10.0,
            "ema_span_1_minutes": 20.0,
            "reentry_qty_multiplier": 1.0,
            "initial_ema_distance_fraction": 0.0,
            "initial_qty_fraction": 0.1,
            "threshold_base": 0.02,
            "threshold_exposure_ratio_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
            "threshold_log_range_1m_slope": 0.0,
            "retracement_base": 0.0,
            "retracement_exposure_ratio_slope": 0.0,
            "retracement_log_range_1h_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
        },
        "close": {
            "qty_fraction": 1.0,
            "threshold_base": 0.01,
            "threshold_exposure_ratio_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
            "threshold_log_range_1m_slope": 0.0,
            "retracement_base": 0.0,
            "retracement_log_range_1h_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
        },
    }
    legacy_map = {
        "entry_log_range_ema_span_1h_candles": ("log_range_ema_span_1h_candles",),
        "entry_log_range_1h_slope": ("entry", "threshold_log_range_1h_slope"),
    }
    for key, value in overrides.items():
        path = legacy_map.get(key)
        if path is None:
            params[key] = value
            continue
        current = params
        for part in path[:-1]:
            current = current[part]
        current[path[-1]] = value
    return params


def _make_orchestrator_payload(symbol, m1_close_pairs, m1_volume_pairs, m1_lr_pairs):
    trailing = {
        "min_since_open": 0.0,
        "max_since_min": 0.0,
        "max_since_open": 0.0,
        "min_since_max": 0.0,
    }
    return {
        "balance": 1000.0,
        "balance_raw": 1000.0,
        "global": {
            # Explicit known-empty continuous realized memory for these order fixtures.
            "side_activation": {"long": True, "short": True},
            "forager_score_hysteresis": {"long": 0.0, "short": 0.0},
            "realized_pnl_drawdown": 0.0,
            "filter_by_min_effective_cost": {"long": False, "short": False},
            "unstuck_allowance_long": 0.0,
            "unstuck_allowance_short": 0.0,
            "loss_gate_enabled": False,
            "loss_gate_max_drawdown_fraction": None,
            "limit_orders_post_only": False,
            "sort_global": True,
            "global_bot_params": {
                "long": _rust_bot_params(),
                "short": _rust_bot_params(n_positions=0, total_wallet_exposure_limit_ratio=0.0),
            },
            "hedge_mode": True,
            "strategy_kind": "trailing_martingale",
        },
        "symbols": [
            {
                "symbol_idx": 0,
                "order_book": {"bid": 30.0, "ask": 30.0},
                "exchange": {
                    "qty_step": 0.01,
                    "price_step": 0.01,
                    "min_qty": 0.0,
                    "min_cost": 0.0,
                    "c_mult": 1.0,
                    "maker_fee_fraction": 0.0002,
                    "taker_fee_fraction": 0.00055,
                },
                "tradable": True,
                "next_candle": None,
                "effective_min_cost": 1.0,
                "emas": {
                    "m1": {
                        "close": m1_close_pairs,
                        "log_range": m1_lr_pairs,
                        "volume": m1_volume_pairs,
                    },
                    "h1": {"close": [], "log_range": [], "volume": []},
                },
                "long": {"minimum_coin_age_days": 0.0,
                    "mode": "normal",
                    "position": {"size": 0.0, "price": 0.0},
                    "trailing": trailing,
                    "bot_params": _rust_bot_params(),
                    "strategy_params": _rust_strategy_params(),
                },
                "short": {"minimum_coin_age_days": 0.0,
                    "mode": "manual",
                    "position": {"size": 0.0, "price": 0.0},
                    "trailing": trailing,
                    "bot_params": _rust_bot_params(
                        n_positions=0, total_wallet_exposure_limit_ratio=0.0
                    ),
                    "strategy_params": _rust_strategy_params(),
                },
            }
        ],
        "peek_hints": None,
    }


class _BundleReproBot:
    def __init__(
        self,
        symbol,
        close_mode,
        close_value=100.0,
        h1_mode="value",
        h1_log_range_value=0.0015,
        entry_h1_span_hours=0.0,
        entry_m1_weight=0.0,
        prev_close_ema=None,
        prev_age_ms=5_000,
        project_open_tail=False,
        projected_close_ema=None,
        projected_qv_ema=None,
        projected_log_range_ema=None,
        cached_qv_ema=None,
        cached_log_range_ema=None,
        qv_mode="value",
        lr1m_mode="value",
        project_open_tail_after_health_calls=None,
        projection_error=None,
        cached_metric_error=None,
    ):
        self.symbol = symbol
        self.PB_modes = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}
        self.positions = {
            symbol: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}}
        }
        self.close_mode = close_mode
        self.close_value = float(close_value)
        self.h1_mode = h1_mode
        self.h1_log_range_value = float(h1_log_range_value)
        self.entry_h1_span_hours = float(entry_h1_span_hours)
        self.entry_m1_weight = float(entry_m1_weight)
        self.project_open_tail = bool(project_open_tail)
        self.projected_close_ema = dict(projected_close_ema or {})
        self.projected_qv_ema = None if projected_qv_ema is None else dict(projected_qv_ema)
        self.projected_log_range_ema = (
            None if projected_log_range_ema is None else dict(projected_log_range_ema)
        )
        self.cached_qv_ema = None if cached_qv_ema is None else dict(cached_qv_ema)
        self.cached_log_range_ema = (
            None if cached_log_range_ema is None else dict(cached_log_range_ema)
        )
        self.cached_metric_calls = []
        self.projection_metric_requests = []
        self.qv_provisional_flags = []
        self.lr_provisional_flags = []
        self.qv_mode = qv_mode
        self.lr1m_mode = lr1m_mode
        self.project_open_tail_after_health_calls = project_open_tail_after_health_calls
        self.projection_error = projection_error
        self.cached_metric_error = cached_metric_error
        self.completed_candle_health_calls = 0
        self._orchestrator_close_ema_fallback_counts = {}
        self.config = {
            "live": {"candles": {"max_forager_candle_staleness_minutes": 10}}
        }
        self.config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        self.exchange = "kucoin"
        now_ms = int(time.time() * 1000)
        if prev_close_ema is None:
            self._orchestrator_prev_close_ema = {}
        else:
            self._orchestrator_prev_close_ema = {
                symbol: {
                    float(span): (float(val), now_ms - int(prev_age_ms))
                    for span, val in prev_close_ema.items()
                }
            }

        class _CM:
            def __init__(self, outer):
                self.outer = outer

            async def get_latest_ema_close(
                self,
                symbol,
                span,
                max_age_ms=30_000,
                allow_remote_fetch=True,
                allow_provisional_internal_gaps=True,
            ):
                if self.outer.close_mode == "timeout":
                    raise TimeoutError("kucoinfutures GET ... RequestTimeout")
                if self.outer.close_mode == "nan":
                    return float("nan")
                if self.outer.close_mode == "inf":
                    return float("inf")
                return float(self.outer.close_value)

            async def get_latest_ema_quote_volume(
                self,
                symbol,
                span,
                max_age_ms=60_000,
                allow_remote_fetch=True,
                allow_provisional_internal_gaps=None,
            ):
                self.outer.qv_provisional_flags.append(
                    allow_provisional_internal_gaps
                )
                if self.outer.qv_mode == "timeout":
                    raise TimeoutError("quote volume timeout")
                if self.outer.qv_mode == "nan":
                    return float("nan")
                if self.outer.qv_mode == "inf":
                    return float("inf")
                return 250000.0

            async def get_latest_ema_log_range(
                self,
                symbol,
                span,
                tf=None,
                max_age_ms=60_000,
                allow_remote_fetch=True,
                allow_provisional_internal_gaps=None,
            ):
                self.outer.lr_provisional_flags.append(
                    (tf or "1m", allow_provisional_internal_gaps)
                )
                if tf == "1h":
                    if self.outer.h1_mode == "timeout":
                        raise TimeoutError("kucoinfutures GET ... RequestTimeout")
                    if self.outer.h1_mode == "nan":
                        return float("nan")
                    if self.outer.h1_mode == "inf":
                        return float("inf")
                    return float(self.outer.h1_log_range_value)
                if self.outer.lr1m_mode == "timeout":
                    raise TimeoutError("log range timeout")
                if self.outer.lr1m_mode == "nan":
                    return float("nan")
                if self.outer.lr1m_mode == "inf":
                    return float("inf")
                return 0.0015

            def get_completed_candle_health(self, symbol, windows=None, now_ms=None):
                self.outer.completed_candle_health_calls += 1
                delayed_projection = (
                    self.outer.project_open_tail_after_health_calls is not None
                    and self.outer.completed_candle_health_calls
                    > int(self.outer.project_open_tail_after_health_calls)
                )
                if not self.outer.project_open_tail and not delayed_projection:
                    return {
                        "ok": True,
                        "timeframes": {
                            "1m": {
                                "timeframe": "1m",
                                "coverage_ok": True,
                                "latest_expected_ts": 120_000,
                                "last_cached_ts": 120_000,
                            }
                        },
                    }
                return {
                    "ok": False,
                    "timeframes": {
                        "1m": {
                            "timeframe": "1m",
                            "coverage_ok": False,
                            "latest_expected_ts": 180_000,
                            "last_cached_ts": 120_000,
                            "missing_candles": 1,
                            "missing_spans": [(180_000, 180_000)],
                            "open_tail_gap": True,
                            "tail_gap_candles": 1,
                            "tail_gap_age_ms": 60_000,
                        }
                    },
                }

            async def get_projected_open_tail_ema_metrics(
                self,
                symbol,
                spans_by_metric,
                *,
                latest_expected_ts,
                last_cached_ts,
                max_tail_gap_ms,
            ):
                self.outer.projected_open_tail_called = True
                self.outer.projection_metric_requests.append(
                    {
                        key: list(value)
                        for key, value in spans_by_metric.items()
                    }
                )
                if self.outer.projection_error is not None:
                    raise self.outer.projection_error
                qv = (
                    {float(span): 250000.0 for span in spans_by_metric.get("qv", [])}
                    if self.outer.projected_qv_ema is None
                    else {
                        float(span): float(self.outer.projected_qv_ema[float(span)])
                        for span in spans_by_metric.get("qv", [])
                        if float(span) in self.outer.projected_qv_ema
                    }
                )
                log_range = (
                    {float(span): 0.0015 for span in spans_by_metric.get("log_range", [])}
                    if self.outer.projected_log_range_ema is None
                    else {
                        float(span): float(self.outer.projected_log_range_ema[float(span)])
                        for span in spans_by_metric.get("log_range", [])
                        if float(span) in self.outer.projected_log_range_ema
                    }
                )
                return {
                    "close": {
                        float(span): float(self.outer.projected_close_ema[float(span)])
                        for span in spans_by_metric.get("close", [])
                        if float(span) in self.outer.projected_close_ema
                    },
                    "qv": qv,
                    "log_range": log_range,
                }

            async def get_latest_cached_ema_metrics(
                self,
                symbol,
                spans_by_metric,
                *,
                max_staleness_ms=None,
                window_candles=None,
                timeframe="1m",
            ):
                if self.outer.cached_metric_error is not None:
                    raise self.outer.cached_metric_error
                self.outer.cached_metric_calls.append(
                    {
                        "symbol": symbol,
                        "spans_by_metric": dict(spans_by_metric),
                        "max_staleness_ms": max_staleness_ms,
                        "window_candles": window_candles,
                        "timeframe": timeframe,
                    }
                )
                out = {}
                if self.outer.cached_qv_ema is not None and "qv" in spans_by_metric:
                    span = float(spans_by_metric["qv"])
                    if span in self.outer.cached_qv_ema:
                        out["qv"] = float(self.outer.cached_qv_ema[span])
                for lr_key in ("log_range", "forager_log_range"):
                    if (
                        self.outer.cached_log_range_ema is not None
                        and lr_key in spans_by_metric
                    ):
                        span = float(spans_by_metric[lr_key])
                        if span in self.outer.cached_log_range_ema:
                            out[lr_key] = float(self.outer.cached_log_range_ema[span])
                return out

        self.cm = _CM(self)

    def _pb_mode_to_orchestrator_mode(self, mode: str) -> str:
        return (mode or "manual").strip().lower()

    def has_position(self, pside=None, symbol=None):
        if pside is None:
            return False
        return bool(self.positions.get(symbol, {}).get(pside, {}).get("size", 0.0))

    def bp(self, pside, key, symbol=None):
        if key == "entry_cooldown_weights_minutes":
            return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
        if key == "ema_span_0_minutes":
            return 10.0
        if key == "ema_span_1_minutes":
            return 20.0
        if key in {"entry_log_range_ema_span_1h_candles", "log_range_ema_span_1h_candles"}:
            return self.entry_h1_span_hours
        return 0.0

    def _strategy_params_to_rust_dict(self, pside, symbol=None):
        params = _rust_strategy_params(
            entry_log_range_ema_span_1h_candles=self.entry_h1_span_hours,
            entry_log_range_1h_slope=1.0 if self.entry_h1_span_hours > 0.0 else 0.0,
        )
        params["entry"]["threshold_log_range_1m_slope"] = self.entry_m1_weight
        return params

    def _strategy_value(self, pside, key, symbol=None):
        params = self._strategy_params_to_rust_dict(pside, symbol)
        if key == "log_range_ema_span_1h_candles":
            return params[key]
        if key == "entry_log_range_ema_span_1h_candles":
            return params["log_range_ema_span_1h_candles"]
        return params[key]

    def is_pside_enabled(self, pside):
        from passivbot import Passivbot

        return Passivbot.is_pside_enabled(self, pside)

    def bot_value(self, pside, key):
        if key == "forager_score_weights":
            return {"volume": 0.0, "ema_readiness": 0.0, "log_range": 1.0, "rms_directionality": 0.0}
        if key in (
            "filter_volume_ema_span",
            "forager_volume_ema_span_minutes",
            "forager_volume_ema_span",
            "forager_volume_ema_span_minutes",
        ):
            return 10.0
        if key in (
            "filter_volatility_ema_span",
            "forager_log_range_ema_span_minutes",
            "forager_log_range_ema_ema_span",
            "forager_log_range_ema_span_minutes",
        ):
            return 10.0
        return 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("close_mode", ["timeout", "nan"])
async def test_held_symbol_missing_ema_is_explicitly_scoped_for_rust(close_mode):
    try:
        import passivbot as pb_mod
        import passivbot_rust as pbr
    except ImportError:
        pytest.skip("passivbot or passivbot_rust module not importable in test environment")

    if getattr(pbr, "__is_stub__", False):
        pytest.skip("requires real passivbot_rust extension")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode=close_mode)
    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert m1_close_emas[symbol] == {}
    assert m1_volume_emas[symbol][10.0] == pytest.approx(250000.0)
    assert m1_log_range_emas[symbol][10.0] == pytest.approx(0.0015)
    assert h1_log_range_emas[symbol] == {}
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}
    assert bot._orchestrator_ema_unavailable_symbols == set()

    payload = _make_orchestrator_payload(
        symbol,
        m1_close_pairs=[],
        m1_volume_pairs=[[10.0, 250000.0]],
        m1_lr_pairs=[[10.0, 0.0015]],
    )

    with pytest.raises(ValueError, match=r"orchestrator compute_ideal_orders failed: MissingEma \{ symbol_idx: 0 \}"):
        pbr.compute_ideal_orders_json(json.dumps(payload))


@pytest.mark.asyncio
async def test_nan_close_ema_scopes_only_the_affected_symbol():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    unavailable_symbol = "AVAX/USDT:USDT"
    ready_symbol = "SOL/USDT:USDT"
    symbols = [unavailable_symbol, ready_symbol]
    bot = _BundleReproBot(unavailable_symbol, close_mode="value")
    bot.PB_modes = {
        "long": {symbol: "normal" for symbol in symbols},
        "short": {symbol: "manual" for symbol in symbols},
    }
    bot.positions = {
        symbol: {
            "long": {"size": 0.0, "price": 0.0},
            "short": {"size": 0.0, "price": 0.0},
        }
        for symbol in symbols
    }

    async def symbol_close(symbol, span, **_kwargs):
        del span
        return float("nan") if symbol == unavailable_symbol else 123.0

    bot.cm.get_latest_ema_close = symbol_close

    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, symbols, bot.PB_modes
    )

    assert result[0][unavailable_symbol] == {}
    assert result[0][ready_symbol]
    assert set(result[0][ready_symbol].values()) == {123.0}
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {
        unavailable_symbol
    }


@pytest.mark.asyncio
async def test_held_symbol_infinite_close_ema_remains_fatal():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="inf")

    with pytest.raises(RuntimeError, match="non-finite close EMA value"):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )


@pytest.mark.asyncio
async def test_flat_forager_universe_symbol_missing_close_ema_marks_unavailable():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "SKY/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="nan")
    bot.PB_modes = {"long": {}, "short": {}}
    bot.active_symbols = [symbol]
    bot.cm.get_last_refresh_ms = lambda _symbol: int(time.time() * 1000)
    bot.cm.get_last_final_ts = lambda _symbol: int(time.time() * 1000)
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)

    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        h1_log_range_emas,
        volumes_long,
        log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert m1_close_emas[symbol] == {}
    assert m1_volume_emas[symbol] == {}
    assert m1_log_range_emas[symbol] == {}
    assert h1_log_range_emas[symbol] == {}
    assert symbol not in volumes_long
    assert symbol not in log_ranges_long
    assert bot._orchestrator_ema_unavailable_symbols == {symbol}


@pytest.mark.asyncio
async def test_forager_eligible_flat_normal_missing_close_ema_marks_unavailable():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="nan")
    bot.PB_modes = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}
    # Rust evaluates an eligible forager candidate before it enters the active
    # set; missing required inputs remain symbol-scoped during that phase.
    bot.active_symbols = []
    bot.cm.get_last_refresh_ms = lambda _symbol: int(time.time() * 1000)
    bot.cm.get_last_final_ts = lambda _symbol: int(time.time() * 1000)
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)
    mode_overrides = {"long": {symbol: None}, "short": {symbol: None}}

    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        h1_log_range_emas,
        volumes_long,
        log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )

    assert m1_close_emas[symbol] == {}
    assert m1_volume_emas[symbol] == {}
    assert m1_log_range_emas[symbol] == {}
    assert h1_log_range_emas[symbol] == {}
    assert symbol not in volumes_long
    assert symbol not in log_ranges_long
    assert bot._orchestrator_ema_unavailable_symbols == {symbol}
    assert bot._orchestrator_candidate_ema_unavailable_symbols == set()
    assert bot._orchestrator_ema_unavailable_reasons == {
        "flat_active_required_ema_unavailable": {symbol}
    }
    assert bot._orchestrator_ema_entry_cancellation_order_keys == set()
    assert bot._forager_rank_feature_unavailable_by_side == {
        "long": {symbol},
        "short": {symbol},
    }


@pytest.mark.asyncio
async def test_mixed_forager_fixed_normal_side_missing_ema_is_scoped_in_rust():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="timeout")
    bot.PB_modes = {"long": {symbol: "normal"}, "short": {symbol: "normal"}}
    bot.active_symbols = [symbol]
    bot.open_orders = {
        symbol: [
            {
                "symbol": symbol,
                "position_side": "short",
                "side": "sell",
                "qty": 1.0,
                "price": 100.0,
                "reduce_only": False,
            }
        ]
    }
    bot.cm.get_last_refresh_ms = lambda _symbol: int(time.time() * 1000)
    bot.cm.get_last_final_ts = lambda _symbol: int(time.time() * 1000)
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)
    bot.is_forager_mode = lambda pside=None: pside in {None, "long"}
    mode_overrides = {"long": {symbol: None}, "short": {symbol: None}}

    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )

    assert result[0][symbol] == {}
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}
    assert bot._orchestrator_ema_unavailable_symbols == set()
    assert bot._orchestrator_ema_entry_cancellation_order_keys == set()


@pytest.mark.asyncio
async def test_forager_selected_flat_with_resting_entry_missing_ema_marks_unavailable():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="nan")
    bot.PB_modes = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}
    bot.active_symbols = [symbol]
    bot.open_orders = {
        symbol: [
            {
                "symbol": symbol,
                "position_side": "long",
                "side": "buy",
                "client_order_id": "forager-entry-client-1",
                "qty": 1.0,
                "price": 100.0,
                "reduce_only": False,
            }
        ]
    }
    bot.cm.get_last_refresh_ms = lambda _symbol: int(time.time() * 1000)
    bot.cm.get_last_final_ts = lambda _symbol: int(time.time() * 1000)
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)
    mode_overrides = {"long": {symbol: None}, "short": {symbol: None}}

    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        h1_log_range_emas,
        volumes_long,
        log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )

    assert m1_close_emas[symbol] == {}
    assert m1_volume_emas[symbol] == {}
    assert m1_log_range_emas[symbol] == {}
    assert h1_log_range_emas[symbol] == {}
    assert symbol not in volumes_long
    assert symbol not in log_ranges_long
    assert bot._orchestrator_ema_unavailable_symbols == {symbol}
    assert bot._orchestrator_candidate_ema_unavailable_symbols == set()
    assert bot._orchestrator_ema_unavailable_reasons == {
        "flat_active_required_ema_unavailable": {symbol}
    }
    expected_order_key = (
        symbol,
        "long",
        "client_id",
        "forager-entry-client-1",
    )
    assert bot._orchestrator_ema_entry_cancellation_order_keys == {
        expected_order_key
    }

    from live import reconciler

    bot.PB_modes["long"][symbol] = "manual"
    resting_entry = bot.open_orders[symbol][0]
    assert reconciler.apply_mode_filters(
        bot, symbol, [resting_entry], []
    ) == ([resting_entry], [])

    # If the first cancellation is rejected or ambiguous, the Rust state from
    # that degraded cycle leaves this side in manual stop mode. The next EMA
    # cycle must retain the narrow cancellation authorization while the proven
    # resting entry remains. A later exchange ID is an additional alias for the
    # same client-identified order, not a new identity.
    resting_entry["id"] = "forager-entry-exchange-1"
    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        h1_log_range_emas,
        volumes_long,
        log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )
    assert m1_close_emas[symbol] == {}
    assert m1_volume_emas[symbol] == {}
    assert m1_log_range_emas[symbol] == {}
    assert h1_log_range_emas[symbol] == {}
    assert symbol not in volumes_long
    assert symbol not in log_ranges_long
    expected_order_keys = {
        expected_order_key,
        (
            symbol,
            "long",
            "exchange_id",
            "forager-entry-exchange-1",
        ),
    }
    assert bot._orchestrator_ema_entry_cancellation_order_keys == expected_order_keys

    # Recovery must not discard a failed/ambiguous cancellation authorization:
    # Rust may leave the pair unselected/manual even though EMA inputs recovered.
    bot.close_mode = "value"
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )
    assert bot._orchestrator_ema_unavailable_reasons == {}
    assert bot._orchestrator_ema_entry_cancellation_order_keys == expected_order_keys

    # An explicit operator-owned mode transfers entry ownership and terminates
    # the degradation exception even if the same order remains visible.
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot,
        [symbol],
        {"long": {symbol: "manual"}, "short": {symbol: None}},
    )
    assert bot._orchestrator_ema_entry_cancellation_order_keys == set()


@pytest.mark.asyncio
async def test_disabled_opposite_side_does_not_block_flat_forager_degradation():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "ONDO/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        qv_mode="nan",
        lr1m_mode="nan",
    )
    bot.PB_modes = {"long": {}, "short": {}}
    bot.active_symbols = [symbol]
    bot.open_orders = {
        symbol: [
            {
                "id": "ondo-forager-entry",
                "symbol": symbol,
                "position_side": "long",
                "side": "buy",
                "qty": 9.0,
                "price": 0.4,
                "reduce_only": False,
            }
        ]
    }
    bot.get_max_n_positions = lambda pside: 3 if pside == "long" else 0
    bot.is_forager_mode = lambda pside=None: pside in (None, "long")
    original_bot_value = bot.bot_value

    def bot_value(pside, key):
        if key == "forager_score_weights":
            return {"volume": 1.0, "log_range": 1.0}
        if key == "forager_volume_drop_pct":
            return 0.0
        return original_bot_value(pside, key)

    bot.bot_value = bot_value

    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot,
        [symbol],
        {"long": {symbol: None}, "short": {symbol: None}},
    )

    assert bot._orchestrator_ema_unavailable_symbols == set()
    assert bot._orchestrator_ema_unavailable_reasons == {}
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}
    assert bot._orchestrator_ema_entry_cancellation_order_keys == {
        (symbol, "long", "exchange_id", "ondo-forager-entry")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override_mode,order_id",
    [
        ("graceful_stop", "hsl-graceful-stop-entry"),
        (
            "tp_only_with_active_entry_cancellation",
            "hsl-active-cancellation-entry",
        ),
    ],
)
async def test_forager_resting_entry_under_bot_managed_override_can_degrade_and_cancel(
    override_mode, order_id
):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="nan")
    bot.PB_modes = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}
    bot.active_symbols = [symbol]
    bot.open_orders = {
        symbol: [
            {
                "id": order_id,
                "symbol": symbol,
                "position_side": "long",
                "side": "buy",
                "qty": 1.0,
                "price": 100.0,
                "reduce_only": False,
            }
        ]
    }
    bot.cm.get_last_refresh_ms = lambda _symbol: int(time.time() * 1000)
    bot.cm.get_last_final_ts = lambda _symbol: int(time.time() * 1000)
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)
    mode_overrides = {
        "long": {symbol: override_mode},
        "short": {symbol: None},
    }

    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )

    assert all(result_map[symbol] == {} for result_map in result[:4])
    assert bot._orchestrator_ema_unavailable_reasons == {
        "flat_active_required_ema_unavailable": {symbol}
    }
    assert bot._orchestrator_ema_entry_cancellation_order_keys == {
        (
            symbol,
            "long",
            "exchange_id",
            order_id,
        )
    }


@pytest.mark.asyncio
async def test_forager_ranking_ema_degradation_authorizes_resting_entry_cancel():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        qv_mode="nan",
    )
    bot.PB_modes = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}
    bot.active_symbols = [symbol]
    bot.open_orders = {
        symbol: [
            {
                "symbol": symbol,
                "position_side": "long",
                "side": "buy",
                "id": "forager-ranking-entry-1",
                "qty": 1.0,
                "price": 100.0,
                "reduce_only": False,
            }
        ]
    }
    bot.cm.get_last_refresh_ms = lambda _symbol: int(time.time() * 1000)
    bot.cm.get_last_final_ts = lambda _symbol: int(time.time() * 1000)
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)
    mode_overrides = {"long": {symbol: None}, "short": {symbol: None}}

    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )

    assert bot._orchestrator_ema_unavailable_reasons == {}
    assert bot._orchestrator_ema_entry_cancellation_order_keys == {
        (
            symbol,
            "long",
            "exchange_id",
            "forager-ranking-entry-1",
        )
    }


@pytest.mark.asyncio
async def test_forager_ranking_degradation_authorizes_only_affected_side():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="value", qv_mode="nan")
    bot.PB_modes = {
        "long": {symbol: "normal"},
        "short": {symbol: "normal"},
    }
    bot.active_symbols = [symbol]
    bot.open_orders = {
        symbol: [
            {
                "id": "long-forager-entry",
                "symbol": symbol,
                "position_side": "long",
                "side": "buy",
                "qty": 1.0,
                "price": 100.0,
                "reduce_only": False,
            },
            {
                "id": "short-forager-entry",
                "symbol": symbol,
                "position_side": "short",
                "side": "sell",
                "qty": 1.0,
                "price": 101.0,
                "reduce_only": False,
            },
        ]
    }
    bot.cm.get_last_refresh_ms = lambda _symbol: int(time.time() * 1000)
    bot.cm.get_last_final_ts = lambda _symbol: int(time.time() * 1000)
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    bot.is_forager_mode = lambda *args, **kwargs: True
    original_bot_value = bot.bot_value

    def bot_value(pside, key):
        if key == "forager_score_weights":
            return {
                "volume": 1.0 if pside == "long" else 0.0,
                "log_range": 0.0,
            }
        if key == "forager_volume_drop_pct":
            return 0.0
        return original_bot_value(pside, key)

    bot.bot_value = bot_value

    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot,
        [symbol],
        {"long": {symbol: None}, "short": {symbol: None}},
    )

    assert bot._forager_rank_feature_unavailable_by_side == {
        "long": {symbol},
        "short": set(),
    }
    assert bot._orchestrator_ema_entry_cancellation_order_keys == {
        (symbol, "long", "exchange_id", "long-forager-entry")
    }
    assert bot._orchestrator_dynamic_forager_eligibility_psides_by_symbol == {
        symbol: {"long", "short"}
    }

    # Preserve dynamic eligibility independently of cancellation scope: the
    # remaining short entry must not become cancellable.
    bot.PB_modes = {
        "long": {symbol: "manual"},
        "short": {symbol: "manual"},
    }
    bot.open_orders[symbol] = [
        order
        for order in bot.open_orders[symbol]
        if order["position_side"] == "short"
    ]
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot,
        [symbol],
        {"long": {symbol: None}, "short": {symbol: None}},
    )
    assert bot._orchestrator_ema_unavailable_reasons == {}
    assert bot._orchestrator_ema_entry_cancellation_order_keys == set()
    assert bot._orchestrator_dynamic_forager_eligibility_psides_by_symbol == {
        symbol: {"long", "short"}
    }


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_clears_stale_rank_feature_failures():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="value")
    _enable_forager_required_ranking(bot)
    bot._forager_rank_feature_unavailable_by_side = {
        "long": {symbol},
        "short": {symbol},
    }

    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert bot._forager_rank_feature_unavailable_by_side == {
        "long": set(),
        "short": set(),
    }


def test_py_orchestrator_rejects_retired_strategy_before_indicator_planning():
    try:
        import passivbot_rust as pbr
    except ImportError:
        pytest.skip("passivbot_rust module not importable in test environment")

    if getattr(pbr, "__is_stub__", False):
        pytest.skip("requires real passivbot_rust extension")

    symbol = "BTC/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    payload = _make_orchestrator_payload(
        symbol,
        m1_close_pairs=[[span0, 30.0], [span1, 30.0], [span2, 30.0]],
        m1_volume_pairs=[],
        m1_lr_pairs=[],
    )
    payload["global"]["strategy_kind"] = "trailing_grid_v7"
    with pytest.raises(ValueError, match="unknown variant `trailing_grid_v7`"):
        pbr.compute_ideal_orders_json(json.dumps(payload))


@pytest.mark.asyncio
@pytest.mark.parametrize("close_mode", ["timeout", "nan"])
async def test_kucoin_avax_close_ema_fallback_uses_previous_ema_not_price(
    caplog, close_mode
):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    prev = {span0: 100.04, span1: 100.03, span2: 100.02}
    bot = _BundleReproBot(
        symbol,
        close_mode=close_mode,
        close_value=110.37,
        prev_close_ema=prev,
    )

    with caplog.at_level(logging.WARNING):
        (
            m1_close_emas,
            _m1_volume_emas,
            _m1_log_range_emas,
            _h1_log_range_emas,
            _volumes_long,
            _log_ranges_long,
        ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    got = m1_close_emas[symbol]
    assert got[span0] == pytest.approx(prev[span0])
    assert got[span1] == pytest.approx(prev[span1])
    assert got[span2] == pytest.approx(prev[span2])
    assert got[span0] != pytest.approx(bot.close_value)
    assert got[span1] != pytest.approx(bot.close_value)
    assert got[span2] != pytest.approx(bot.close_value)
    assert bot._orchestrator_close_ema_fallback_counts[(symbol, span0)] == 1
    assert bot._orchestrator_close_ema_fallback_counts[(symbol, span1)] == 1
    assert bot._orchestrator_close_ema_fallback_counts[(symbol, span2)] == 1
    warning_messages = [
        record.message for record in caplog.records if record.levelno >= logging.WARNING
    ]
    fallback_summaries = [
        message for message in warning_messages if "close EMA fallback summary" in message
    ]
    assert len(fallback_summaries) == 1
    assert not any("close EMA fallback AVAX" in message for message in warning_messages)


@pytest.mark.asyncio
async def test_close_ema_fallback_event_console_owns_normal_warning(caplog, monkeypatch):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    spans = (10.0, (10.0 * 20.0) ** 0.5, 20.0)
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        prev_close_ema={span: 100.0 for span in spans},
    )
    emitted = []
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = type(
        "Pipeline", (), {"console_sink": object(), "emit": lambda self, event: event}
    )()

    def emit_ema_fallback(bot_arg, **kwargs):
        emitted.append((bot_arg, kwargs))
        return True

    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_emit_ema_fallback_used_event",
        staticmethod(emit_ema_fallback),
    )
    bot._emit_ema_fallback_used_event = emit_ema_fallback

    with caplog.at_level(logging.WARNING):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    assert len(emitted) == 1
    assert emitted[0][0] is bot
    assert emitted[0][1]["close_ema_fallbacks"]
    assert not any("close EMA fallback summary" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_close_ema_fallback_event_failure_keeps_legacy_warning(caplog, monkeypatch):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    spans = (10.0, (10.0 * 20.0) ** 0.5, 20.0)
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        prev_close_ema={span: 100.0 for span in spans},
    )
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = type(
        "Pipeline", (), {"console_sink": object(), "emit": lambda self, event: event}
    )()

    def fail_ema_fallback(_bot_arg, **_kwargs):
        return False

    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_emit_ema_fallback_used_event",
        staticmethod(fail_ema_fallback),
    )
    bot._emit_ema_fallback_used_event = fail_ema_fallback

    with caplog.at_level(logging.WARNING):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )

    summaries = [
        record.message
        for record in caplog.records
        if "close EMA fallback summary" in record.message
    ]
    assert len(summaries) == 1
    assert "reason=exception" in summaries[0]
    assert "kucoinfutures GET" not in summaries[0]


@pytest.mark.asyncio
async def test_close_ema_fallback_legacy_summary_omits_raw_exception_text(caplog):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    spans = (10.0, (10.0 * 20.0) ** 0.5, 20.0)
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        prev_close_ema={span: 100.0 for span in spans},
    )
    bot.live_event_console_enabled = False
    bot._live_event_pipeline = None

    with caplog.at_level(logging.WARNING):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    summaries = [
        record.message
        for record in caplog.records
        if "close EMA fallback summary" in record.message
    ]
    assert len(summaries) == 1
    assert "reason=exception" in summaries[0]
    assert "error_type=TimeoutError" in summaries[0]
    assert "kucoinfutures GET" not in summaries[0]
    assert "RequestTimeout" not in summaries[0]


@pytest.mark.asyncio
async def test_candidate_ema_unavailable_logs_single_warning_summary(caplog):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbols = ["AVAX/USDT:USDT", "TAO/USDT:USDT"]
    bot = _BundleReproBot(symbols[0], close_mode="timeout")
    bot.PB_modes = {"long": {}, "short": {}}
    bot.positions = {
        symbol: {
            "long": {"size": 0.0, "price": 0.0},
            "short": {"size": 0.0, "price": 0.0},
        }
        for symbol in symbols
    }
    bot.cm.get_last_refresh_ms = lambda symbol: int(time.time() * 1000)
    bot._candle_staleness_ms = lambda symbol, now_ms=None: 0
    bot.is_forager_mode = lambda *args, **kwargs: True
    original_bot_value = bot.bot_value

    def bot_value(pside, key):
        if key == "forager_score_weights":
            return {"volume": 1.0, "log_range": 1.0}
        if key == "forager_volume_drop_pct":
            return 0.0
        return original_bot_value(pside, key)

    bot.bot_value = bot_value

    with caplog.at_level(logging.WARNING):
        (
            m1_close_emas,
            _m1_volume_emas,
            _m1_log_range_emas,
            _h1_log_range_emas,
            _volumes_long,
            _log_ranges_long,
        ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)

    assert m1_close_emas == {symbols[0]: {}, symbols[1]: {}}
    assert set(bot._orchestrator_ema_unavailable_symbols) == set(symbols)
    warning_messages = [
        record.message for record in caplog.records if record.levelno >= logging.WARNING
    ]
    assert any("required EMA unavailable summary" in message for message in warning_messages)
    assert not any("required EMA unavailable AVAX" in message for message in warning_messages)
    assert not any("missing required close EMA AVAX" in message for message in warning_messages)
    assert not any("required EMA unavailable TAO" in message for message in warning_messages)
    assert not any("missing required close EMA TAO" in message for message in warning_messages)
    summaries = [
        message for message in warning_messages if "required EMA unavailable summary" in message
    ]
    assert "error_types=MissingCloseEma" in summaries[0]
    assert "ema_types=m1_close" in summaries[0]
    assert "kucoinfutures GET" not in summaries[0]
    assert "RequestTimeout" not in summaries[0]


@pytest.mark.asyncio
async def test_candidate_ema_unavailable_event_console_owns_normal_warning(caplog, monkeypatch):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="nan")
    bot.PB_modes = {"long": {}, "short": {}}
    bot.positions = {
        symbol: {
            "long": {"size": 0.0, "price": 0.0},
            "short": {"size": 0.0, "price": 0.0},
        }
    }
    bot.cm.get_last_refresh_ms = lambda _symbol: int(time.time() * 1000)
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    bot.is_forager_mode = lambda *args, **kwargs: True
    original_bot_value = bot.bot_value

    def bot_value(pside, key):
        if key == "forager_score_weights":
            return {"volume": 1.0, "log_range": 1.0}
        if key == "forager_volume_drop_pct":
            return 0.0
        return original_bot_value(pside, key)

    bot.bot_value = bot_value
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = type(
        "Pipeline", (), {"console_sink": object(), "emit": lambda self, event: event}
    )()
    emitted = []

    def emit_ema_unavailable(bot_arg, **kwargs):
        emitted.append((bot_arg, kwargs))
        return True

    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_emit_ema_unavailable_event",
        staticmethod(emit_ema_unavailable),
    )
    bot._emit_ema_unavailable_event = emit_ema_unavailable

    with caplog.at_level(logging.WARNING):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    assert len(emitted) == 1
    assert emitted[0][0] is bot
    assert emitted[0][1]["candidate_ema_unavailable_details"]
    assert not any(
        "required EMA unavailable summary" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
async def test_candidate_ema_unavailable_event_failure_keeps_legacy_warning(
    caplog, monkeypatch
):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="timeout")
    bot.PB_modes = {"long": {}, "short": {}}
    bot.positions = {
        symbol: {
            "long": {"size": 0.0, "price": 0.0},
            "short": {"size": 0.0, "price": 0.0},
        }
    }
    bot.cm.get_last_refresh_ms = lambda _symbol: int(time.time() * 1000)
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = type(
        "Pipeline", (), {"console_sink": object(), "emit": lambda self, event: event}
    )()

    def fail_ema_unavailable(_bot_arg, **_kwargs):
        return False

    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_emit_ema_unavailable_event",
        staticmethod(fail_ema_unavailable),
    )
    bot._emit_ema_unavailable_event = fail_ema_unavailable

    with caplog.at_level(logging.WARNING):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )

    summaries = [
        record.message
        for record in caplog.records
        if "required EMA unavailable summary" in record.message
    ]
    assert len(summaries) == 1
    assert "error_types=MissingCloseEma" in summaries[0]
    assert "kucoinfutures GET" not in summaries[0]


def _enable_forager_required_ranking(bot):
    bot.is_forager_mode = lambda *args, **kwargs: True
    original_bot_value = bot.bot_value

    def bot_value(pside, key):
        if key == "forager_score_weights":
            return {"volume": 1.0, "log_range": 1.0}
        if key == "forager_volume_drop_pct":
            return 0.0
        return original_bot_value(pside, key)

    bot.bot_value = bot_value


@pytest.mark.asyncio
async def test_explicit_normal_missing_required_forager_features_are_scoped_to_rust():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "HYPE/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        projected_close_ema={span0: 101.0, span1: 102.0, span2: 103.0},
        qv_mode="nan",
        lr1m_mode="nan",
    )
    _enable_forager_required_ranking(bot)
    mode_overrides = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}

    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )

    assert result[0][symbol]
    assert result[1][symbol] == {}
    assert bot._orchestrator_ema_unavailable_symbols == set()
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}
    assert bot._orchestrator_candidate_ema_unavailable_symbols == set()
    assert bot._forager_rank_feature_unavailable_by_side == {
        "long": {symbol},
        "short": {symbol},
    }


@pytest.mark.asyncio
async def test_current_forager_ranking_uses_bounded_internal_gap_policy_directly():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "HYPE/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="value")
    _enable_forager_required_ranking(bot)
    bot.cm.get_last_refresh_ms = lambda _symbol: 100

    async def quote_volume(
        _symbol,
        span,
        max_age_ms=60_000,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        bot.qv_provisional_flags.append(allow_provisional_internal_gaps)
        return 250000.0 if allow_provisional_internal_gaps else float("nan")

    async def log_range(
        _symbol,
        span,
        tf=None,
        max_age_ms=60_000,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        bot.lr_provisional_flags.append((tf or "1m", allow_provisional_internal_gaps))
        return 0.0015 if allow_provisional_internal_gaps else float("nan")

    bot.cm.get_latest_ema_quote_volume = quote_volume
    bot.cm.get_latest_ema_log_range = log_range

    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert result[1][symbol][10.0] == pytest.approx(250000.0)
    assert bot._orchestrator_forager_m1_log_range_emas[symbol][10.0] == pytest.approx(
        0.0015
    )
    assert bot.qv_provisional_flags == [True]
    assert [flag for _tf, flag in bot.lr_provisional_flags if flag is not None] == [
        True
    ]


@pytest.mark.asyncio
async def test_forager_gap_consumption_logs_only_activation_and_recovery(caplog):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "HYPE/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="value")
    _enable_forager_required_ranking(bot)
    usage = {"value": True}
    bot.cm.ema_spans_use_provisional_internal_gap = (
        lambda _symbol, _spans, **_kwargs: usage["value"]
    )

    with caplog.at_level(logging.INFO):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )

    activation_logs = [
        record.message
        for record in caplog.records
        if "forager ranking input using bounded internal-gap continuity"
        in record.message
    ]
    assert len(activation_logs) == 2
    assert all(
        "source=skipped_internal_gap_continuity" in msg
        for msg in activation_logs
    )
    assert bot._orchestrator_forager_provisional_gap_inputs_active == {
        (symbol, "quote_volume"),
        (symbol, "log_range"),
    }

    usage["value"] = False
    caplog.clear()
    with caplog.at_level(logging.INFO):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )

    recovery_logs = [
        record.message
        for record in caplog.records
        if "forager ranking input resumed authoritative candles"
        in record.message
    ]
    assert len(recovery_logs) == 2
    assert bot._orchestrator_forager_provisional_gap_inputs_active == set()
    assert not hasattr(bot, "_orchestrator_forager_gap_fallback_counts")


@pytest.mark.asyncio
async def test_active_forager_required_features_use_bounded_cached_carry_forward():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AAVE/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        projected_close_ema={span0: 101.0, span1: 102.0, span2: 103.0},
        qv_mode="nan",
        lr1m_mode="nan",
        cached_qv_ema={10.0: 250000.0},
        cached_log_range_ema={10.0: 0.0015},
    )
    _enable_forager_required_ranking(bot)
    mode_overrides = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}

    (
        _m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        _h1_log_range_emas,
        volumes_long,
        log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )

    assert m1_volume_emas[symbol][10.0] == pytest.approx(250000.0)
    assert m1_log_range_emas[symbol][10.0] == pytest.approx(0.0015)
    assert volumes_long[symbol] == pytest.approx(250000.0)
    assert log_ranges_long[symbol] == pytest.approx(0.0015)
    assert bot._orchestrator_ema_unavailable_symbols == set()
    assert bot._orchestrator_ema_projection_symbols == set()
    assert {call["timeframe"] for call in bot.cached_metric_calls} == {"1m"}
    assert all(
        int(call["max_staleness_ms"]) >= 60_000
        for call in bot.cached_metric_calls
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("qv_mode", "lr1m_mode", "error_match"),
    [
        ("inf", "value", "non-finite m1_volume value"),
        ("value", "inf", "non-finite m1_log_range value"),
    ],
)
async def test_required_forager_infinity_is_fatal_before_cached_carry_forward(
    qv_mode, lr1m_mode, error_match
):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AAVE/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        qv_mode=qv_mode,
        lr1m_mode=lr1m_mode,
        cached_qv_ema={10.0: 250000.0},
        cached_log_range_ema={10.0: 0.0015},
    )
    _enable_forager_required_ranking(bot)
    mode_overrides = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}

    with pytest.raises(RuntimeError, match=error_match):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], mode_overrides
        )

    assert bot.cached_metric_calls == []


@pytest.mark.asyncio
async def test_active_forager_open_tail_uses_cached_ranking_not_projected_values():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AAVE/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        project_open_tail=True,
        projected_close_ema={span0: 101.0, span1: 102.0, span2: 103.0},
        projected_qv_ema={10.0: 999999.0},
        projected_log_range_ema={10.0: 0.0099},
        qv_mode="nan",
        lr1m_mode="nan",
        cached_qv_ema={10.0: 250000.0},
        cached_log_range_ema={10.0: 0.0015},
    )
    bot.projected_open_tail_called = False
    _enable_forager_required_ranking(bot)
    mode_overrides = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}

    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        _h1_log_range_emas,
        volumes_long,
        log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )

    assert bot.projected_open_tail_called is True
    assert m1_close_emas[symbol][span0] == pytest.approx(101.0)
    assert m1_volume_emas[symbol][10.0] == pytest.approx(250000.0)
    assert m1_log_range_emas[symbol][10.0] == pytest.approx(0.0015)
    assert volumes_long[symbol] == pytest.approx(250000.0)
    assert log_ranges_long[symbol] == pytest.approx(0.0015)
    assert volumes_long[symbol] != pytest.approx(999999.0)
    assert log_ranges_long[symbol] != pytest.approx(0.0099)
    assert bot._orchestrator_ema_unavailable_symbols == set()
    assert bot._orchestrator_ema_projection_symbols == {symbol}
    assert {call["timeframe"] for call in bot.cached_metric_calls} == {"1m"}
    assert set(bot.projection_metric_requests[0]) == {"close"}


@pytest.mark.asyncio
async def test_active_forager_open_tail_projects_strategy_required_log_range():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AAVE/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        entry_m1_weight=1.0,
        project_open_tail=True,
        projected_close_ema={span0: 101.0, span1: 102.0, span2: 103.0},
        projected_qv_ema={10.0: 999999.0},
        projected_log_range_ema={10.0: 0.0099},
        qv_mode="nan",
        lr1m_mode="nan",
        cached_qv_ema={10.0: 250000.0},
        cached_log_range_ema={10.0: 0.0015},
    )

    def colliding_strategy_params(_pside, _symbol=None):
        params = _rust_strategy_params(log_range_ema_span_minutes=10.0)
        params["entry"]["threshold_log_range_1m_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = colliding_strategy_params
    _enable_forager_required_ranking(bot)
    mode_overrides = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}

    (
        _m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        _h1_log_range_emas,
        volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], mode_overrides
    )

    assert bot.projection_metric_requests == [
        {
            "close": [span0, span2, span1],
            "log_range": [span0],
        }
    ]
    assert m1_log_range_emas[symbol][span0] == pytest.approx(0.0099)
    assert bot._orchestrator_forager_m1_log_range_emas[symbol][
        span0
    ] == pytest.approx(0.0015)
    assert m1_volume_emas[symbol][span0] == pytest.approx(250000.0)
    assert volumes_long[symbol] == pytest.approx(250000.0)
    assert _log_ranges_long[symbol] == pytest.approx(0.0015)
    assert bot.qv_provisional_flags == [True]
    assert bot.lr_provisional_flags == [("1m", True)]
    assert bot._orchestrator_ema_projection_symbols == {symbol}


@pytest.mark.asyncio
async def test_candidate_only_missing_required_forager_features_stays_conditional(caplog):
    try:
        import passivbot as pb_mod
        from live.event_bus import EventTypes
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "HYPE/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        projected_close_ema={span0: 101.0, span1: 102.0, span2: 103.0},
        qv_mode="nan",
        lr1m_mode="nan",
    )
    bot.PB_modes = {"long": {}, "short": {}}
    now_ms = int(time.time() * 1000)
    bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
    bot.cm.get_last_final_ts = lambda _symbol: now_ms
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)
    events = []

    def emit_live_event(event_type, *args, **kwargs):
        events.append((event_type, kwargs))
        return object()

    bot._emit_live_event = emit_live_event

    with caplog.at_level(logging.WARNING):
        (
            m1_close_emas,
            m1_volume_emas,
            m1_log_range_emas,
            _h1_log_range_emas,
            volumes_long,
            log_ranges_long,
        ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )

    assert m1_close_emas[symbol]
    assert m1_volume_emas[symbol] == {}
    assert m1_log_range_emas[symbol] == {}
    assert symbol not in volumes_long
    assert symbol not in log_ranges_long
    assert bot._orchestrator_ema_unavailable_symbols == set()
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}
    assert bot._orchestrator_candidate_ema_unavailable_symbols == set()
    assert bot._forager_rank_feature_unavailable_by_side == {
        "long": {symbol},
        "short": {symbol},
    }
    assert not any(
        "missing required forager EMA HYPE" in record.message
        and "action=mark_nontradable_until_fresh" in record.message
        and record.levelno >= logging.WARNING
        for record in caplog.records
    )
    unavailable_events = [
        kwargs
        for event_type, kwargs in events
        if event_type == EventTypes.EMA_UNAVAILABLE
    ]
    assert len(unavailable_events) == 1
    assert unavailable_events[0]["level"] == "debug"
    event_data = unavailable_events[0]["data"]
    assert event_data["candidate_unavailable"]["count"] == 0
    assert event_data["unavailable"]["count"] == 0


@pytest.mark.asyncio
async def test_cache_only_optional_metric_gaps_are_candidate_unavailable():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "HYPE/USDT:USDT"
    now_ms = int(time.time() * 1000)
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        projected_close_ema={
            10.0: 100.0,
            (10.0 * 20.0) ** 0.5: 100.0,
            20.0: 100.0,
        },
        qv_mode="nan",
        lr1m_mode="nan",
    )
    bot.PB_modes = {"long": {symbol: "manual"}, "short": {symbol: "manual"}}
    bot.active_symbols = []
    bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms - 60_000
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    bot.is_forager_mode = lambda *args, **kwargs: True
    original_bot_value = bot.bot_value

    def bot_value(pside, key):
        if key == "forager_score_weights":
            return {"volume": 0.0, "log_range": 0.0}
        if key == "forager_volume_drop_pct":
            return 0.0
        return original_bot_value(pside, key)

    bot.bot_value = bot_value

    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        _h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert m1_close_emas[symbol] == {}
    assert m1_volume_emas[symbol] == {}
    assert m1_log_range_emas[symbol] == {}
    assert bot._orchestrator_ema_unavailable_reasons == {
        "missing_volume+missing_log_range": {symbol}
    }
    assert bot._orchestrator_candidate_ema_unavailable_symbols == {symbol}


@pytest.mark.asyncio
async def test_new_forager_normal_symbols_are_warmed_before_planning():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    class WarmupProbe:
        def __init__(self):
            self._forager_new_normal_warmup_symbols = {
                "HYPE/USDT:USDT",
                "ENA/USDT:USDT",
            }
            self._forager_normal_warmup_attempt_ms = {}
            self.calls = []

        def is_forager_mode(self, pside=None):
            return True

        async def warmup_candles_staggered(self, **kwargs):
            self.calls.append(kwargs)

    bot = WarmupProbe()

    warmed = await pb_mod.Passivbot._warmup_new_forager_normal_symbols(
        bot, ["HYPE/USDT:USDT", "WLD/USDT:USDT"]
    )

    assert warmed == {"HYPE/USDT:USDT"}
    assert len(bot.calls) == 1
    assert bot.calls[0]["symbols_override"] == ["HYPE/USDT:USDT"]
    assert bot.calls[0]["force_1m_refresh"] is True
    assert bot.calls[0]["skip_jitter"] is True
    assert bot.calls[0]["context"] == "forager-selected warmup"
    assert bot._forager_new_normal_warmup_symbols == {
        "HYPE/USDT:USDT",
        "ENA/USDT:USDT",
    }


@pytest.mark.asyncio
async def test_open_tail_projection_precedes_previous_close_ema_fallback():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    prev = {span0: 100.04, span1: 100.03, span2: 100.02}
    projected = {span0: 201.0, span1: 202.0, span2: 203.0}
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        prev_close_ema=prev,
        project_open_tail=True,
        projected_close_ema=projected,
    )
    bot.projected_open_tail_called = False

    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        _h1_log_range_emas,
        volumes_long,
        log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    assert bot.projected_open_tail_called is True
    got = m1_close_emas[symbol]
    assert got[span0] == pytest.approx(projected[span0])
    assert got[span1] == pytest.approx(projected[span1])
    assert got[span2] == pytest.approx(projected[span2])
    assert m1_volume_emas[symbol][10.0] == pytest.approx(250000.0)
    assert m1_log_range_emas[symbol][10.0] == pytest.approx(0.0015)
    assert volumes_long[symbol] == pytest.approx(250000.0)
    assert log_ranges_long[symbol] == pytest.approx(0.0015)
    assert bot._orchestrator_close_ema_fallback_counts == {}


@pytest.mark.asyncio
async def test_late_open_tail_projection_recovers_nan_close_ema():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "ENA/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    projected = {span0: 201.0, span1: 202.0, span2: 203.0}
    bot = _BundleReproBot(
        symbol,
        close_mode="nan",
        project_open_tail_after_health_calls=1,
        projected_close_ema=projected,
    )
    bot.projected_open_tail_called = False

    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert bot.completed_candle_health_calls >= 2
    assert bot.projected_open_tail_called is True
    assert result[0][symbol] == pytest.approx(projected)
    assert bot._orchestrator_close_ema_fallback_counts == {}


@pytest.mark.asyncio
async def test_infinite_close_ema_is_fatal_before_projection_or_previous_fallback():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "ENA/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    prev = {span0: 100.04, span1: 100.03, span2: 100.02}
    bot = _BundleReproBot(
        symbol,
        close_mode="inf",
        prev_close_ema=prev,
    )
    bot.projected_open_tail_called = False

    with pytest.raises(RuntimeError, match="non-finite close EMA value"):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )

    assert bot.projected_open_tail_called is False
    assert bot._orchestrator_close_ema_fallback_counts == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_first", [False, True])
async def test_late_open_tail_projection_recovers_nan_m1_log_range(fallback_first):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "WLD/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout" if fallback_first else "value",
        prev_close_ema={span0: 101.0, span1: 102.0, span2: 103.0},
        lr1m_mode="nan",
        entry_m1_weight=1.0,
        # A close timeout checks projection once more before using the fallback.
        project_open_tail_after_health_calls=2 if fallback_first else 1,
        projected_close_ema={span0: 201.0, span1: 202.0, span2: 203.0},
        projected_log_range_ema={10.0: 0.0015, 60.0: 0.0042},
    )
    bot.projected_open_tail_called = False

    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert bot.completed_candle_health_calls >= 2
    if fallback_first:
        assert bot._orchestrator_close_ema_fallback_counts[(symbol, span0)] == 1
    assert bot.projected_open_tail_called is True
    assert result[0][symbol][span0] == pytest.approx(201.0)
    assert result[2][symbol][60.0] == pytest.approx(0.0042)
    assert bot._orchestrator_close_ema_valid_until_ms is None


@pytest.mark.asyncio
async def test_required_m1_log_range_infinite_output_remains_fatal():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "WLD/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        lr1m_mode="inf",
        entry_m1_weight=1.0,
    )

    with pytest.raises(RuntimeError, match="non-finite m1_log_range value"):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )


@pytest.mark.asyncio
async def test_open_tail_projection_missing_optional_metrics_are_diagnostic(caplog):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        project_open_tail=True,
        projected_close_ema={span0: 201.0, span1: 202.0, span2: 203.0},
        projected_qv_ema={},
        projected_log_range_ema={},
    )

    with caplog.at_level(logging.DEBUG):
        (
            _m1_close_emas,
            m1_volume_emas,
            m1_log_range_emas,
            _h1_log_range_emas,
            volumes_long,
            log_ranges_long,
        ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    assert m1_volume_emas[symbol] == {}
    assert m1_log_range_emas[symbol] == {}
    assert symbol not in volumes_long
    assert symbol not in log_ranges_long
    optional_logs = [record.message for record in caplog.records if "optional EMA drops" in record.message]
    assert optional_logs
    assert "m1_volume" in optional_logs[-1]
    assert "m1_log_range" in optional_logs[-1]
    assert "reason=projected_metric_missing" in optional_logs[-1]
    assert "error_type=MissingProjectedMetric" in optional_logs[-1]


@pytest.mark.asyncio
async def test_open_tail_projection_missing_close_span_scopes_only_its_consumers():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    span0 = 10.0
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        project_open_tail=True,
        projected_close_ema={span0: 201.0},
    )
    bot._orchestrator_candidate_ema_unavailable_symbols = {"STALE/USDT:USDT"}
    bot._orchestrator_ema_unavailable_symbols = {"STALE/USDT:USDT"}
    bot._orchestrator_ema_unavailable_reasons = {
        "candidate_required_ema_unavailable": {"STALE/USDT:USDT"}
    }
    bot._orchestrator_ema_bundle_completed = True

    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        _h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert bot._orchestrator_candidate_ema_unavailable_symbols == set()
    assert bot._orchestrator_ema_unavailable_symbols == set()
    assert bot._orchestrator_ema_unavailable_reasons == {}
    assert bot._orchestrator_ema_bundle_completed is True
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}
    assert m1_close_emas[symbol] == {}
    assert m1_volume_emas[symbol][10.0] == pytest.approx(250000.0)
    assert m1_log_range_emas[symbol][10.0] == pytest.approx(0.0015)


@pytest.mark.asyncio
async def test_open_tail_projection_nan_close_is_scoped_unavailable():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        project_open_tail=True,
        projected_close_ema={span0: float("nan"), span1: 202.0, span2: 203.0},
    )

    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert result[0][symbol] == {}
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}


@pytest.mark.asyncio
async def test_open_tail_projection_infinite_close_remains_fatal():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        project_open_tail=True,
        projected_close_ema={span0: float("inf"), span1: 202.0, span2: 203.0},
    )

    with pytest.raises(RuntimeError, match="non-finite projected open-tail close EMA"):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )


@pytest.mark.asyncio
async def test_open_tail_projection_infinite_m1_log_range_remains_fatal():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        entry_m1_weight=1.0,
        project_open_tail=True,
        projected_close_ema={span0: 201.0, span1: 202.0, span2: 203.0},
        projected_log_range_ema={10.0: 0.0015, 60.0: float("inf")},
    )

    with pytest.raises(
        RuntimeError, match="non-finite projected open-tail m1 log-range EMA"
    ):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )


@pytest.mark.asyncio
async def test_open_tail_projection_failure_log_omits_exception_text(caplog):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    secret = "https://private.example/path?api_key=projection-secret"
    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        project_open_tail=True,
        projection_error=TimeoutError(secret),
    )

    with caplog.at_level(logging.WARNING):
        result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )

    messages = [record.message for record in caplog.records]
    assert any(
        "open-tail EMA projection failed" in message
        and "error_type=TimeoutError" in message
        for message in messages
    )
    assert all(secret not in message for message in messages)
    assert all("projection-secret" not in message for message in messages)
    assert result[0][symbol] == {}
    assert result[1][symbol][10.0] == pytest.approx(250000.0)
    assert result[2][symbol][10.0] == pytest.approx(0.0015)
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}


@pytest.mark.asyncio
async def test_cached_forager_ema_failure_log_omits_exception_text(caplog):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    secret = "https://private.example/path?api_key=cached-secret"
    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        cached_metric_error=TimeoutError(secret),
    )

    with caplog.at_level(logging.DEBUG):
        result = await pb_mod.Passivbot._get_forager_cached_ema_metrics(
            bot,
            symbol,
            {"qv": 10.0},
            max_staleness_ms=60_000,
        )

    assert result == {}
    messages = [record.message for record in caplog.records]
    assert any(
        "forager cached EMA unavailable" in message
        and "error_type=TimeoutError" in message
        for message in messages
    )
    assert all(secret not in message for message in messages)
    assert all("cached-secret" not in message for message in messages)


@pytest.mark.asyncio
async def test_close_ema_fallback_scopes_symbol_when_previous_ema_is_stale(caplog):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    prev = {span0: 100.04, span1: 100.03, span2: 100.02}
    bot = _BundleReproBot(
        symbol,
        close_mode="timeout",
        prev_close_ema=prev,
        prev_age_ms=11 * 60_000,
    )
    bot.config = {"live": {"candles": {"max_forager_candle_staleness_minutes": 10}}}
    bot.config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}

    with caplog.at_level(logging.WARNING):
        result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )

    assert result[0][symbol] == {}
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}
    stale_warnings = [
        record.message
        for record in caplog.records
        if "close EMA fallback stale" in record.message
    ]
    assert len(stale_warnings) == 1
    assert "spans=10,14.142136,20" in stale_warnings[0]
    assert "last_refresh_ms=" in stale_warnings[0]
    assert "staleness_ms=" in stale_warnings[0]


@pytest.mark.asyncio
async def test_kucoin_avax_close_ema_fallback_count_resets_on_recovery(caplog):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    prev = {span0: 90.0, span1: 91.0, span2: 92.0}
    bot = _BundleReproBot(symbol, close_mode="timeout", prev_close_ema=prev)

    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)
    assert bot._orchestrator_close_ema_fallback_counts[(symbol, span0)] == 1
    assert bot._orchestrator_close_ema_fallback_counts[(symbol, span1)] == 1
    assert bot._orchestrator_close_ema_fallback_counts[(symbol, span2)] == 1

    bot.close_mode = "value"
    bot.close_value = 105.5
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        (
            m1_close_emas,
            _m1_volume_emas,
            _m1_log_range_emas,
            _h1_log_range_emas,
            _volumes_long,
            _log_ranges_long,
        ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    got = m1_close_emas[symbol]
    assert got[span0] == pytest.approx(105.5)
    assert got[span1] == pytest.approx(105.5)
    assert got[span2] == pytest.approx(105.5)
    assert bot._orchestrator_close_ema_fallback_counts[(symbol, span0)] == 0
    assert bot._orchestrator_close_ema_fallback_counts[(symbol, span1)] == 0
    assert bot._orchestrator_close_ema_fallback_counts[(symbol, span2)] == 0
    recovered_records = [
        record for record in caplog.records if "close EMA recovered" in record.message
    ]
    assert recovered_records
    assert all(record.levelno == logging.DEBUG for record in recovered_records)
    assert any("close EMA recoveries" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_batched_ema_failure_retries_each_span_before_carry_forward(monkeypatch):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    span0 = 10.0
    span1 = 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        close_value=105.5,
        prev_close_ema={span0: 90.0, span1: 91.0, span2: 92.0},
    )
    batch_requests = []
    scalar_close_spans = []

    async def fail_batch(
        _cm,
        _symbol,
        spans_by_metric,
        **kwargs,
    ):
        batch_requests.append(
            (
                dict(spans_by_metric),
                kwargs.get("allow_provisional_internal_gaps"),
            )
        )
        raise RuntimeError("widest EMA window unavailable")

    original_close = bot.cm.get_latest_ema_close

    async def counted_close(_symbol, span, **kwargs):
        scalar_close_spans.append(float(span))
        return await original_close(_symbol, span, **kwargs)

    monkeypatch.setattr(
        type(bot.cm),
        "get_latest_ema_metric_spans",
        fail_batch,
        raising=False,
    )
    monkeypatch.setattr(bot.cm, "get_latest_ema_close", counted_close)

    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        _h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert set(scalar_close_spans) == {span0, span1, span2}
    assert m1_close_emas[symbol] == pytest.approx(
        {span0: 105.5, span1: 105.5, span2: 105.5}
    )
    assert m1_volume_emas[symbol][10.0] == pytest.approx(250000.0)
    assert m1_log_range_emas[symbol][10.0] == pytest.approx(0.0015)
    assert {next(iter(request)) for request, _allow_provisional in batch_requests} >= {
        "close",
        "qv",
        "forager_log_range",
    }
    request_flags = [
        (next(iter(request)), allow_provisional)
        for request, allow_provisional in batch_requests
    ]
    assert ("close", True) in request_flags
    assert ("qv", True) in request_flags
    assert ("forager_log_range", True) in request_flags


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,expected_lr_windows",
    [
        ("complete", [(10.0, 20.0)]),
        ("partial", [(10.0, 20.0), (10.0, 20.0)]),
        ("batch_failure", [(10.0, 20.0), (10.0, 20.0)]),
        ("remote_enabled", [(10.0, 20.0), (10.0, 20.0)]),
        ("disjoint_required_strategy", [(60.0,), (10.0, 20.0)]),
        ("overlapping_required_strategy", [(60.0,), (10.0,), (10.0, 60.0)]),
    ],
)
async def test_forager_reuses_only_complete_cache_only_log_range_batch(
    case, expected_lr_windows, monkeypatch
):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AAVE/USDT:USDT"
    fixed_now = 1_725_590_400_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: fixed_now)
    requires_strategy_lr = case in {"disjoint_required_strategy", "overlapping_required_strategy"}
    short_ranking_span = 60.0 if case == "overlapping_required_strategy" else 20.0
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        entry_m1_weight=1.0 if requires_strategy_lr else 0.0,
        projected_close_ema={10.0: 100.0, (10.0 * 20.0) ** 0.5: 100.0, 20.0: 100.0},
        cached_log_range_ema={20.0: 0.003},
    )
    remote_enabled = case == "remote_enabled"
    if not remote_enabled:
        bot.PB_modes = {"long": {symbol: "manual"}, "short": {symbol: "manual"}}
    bot.active_symbols = []
    bot.cm.get_last_refresh_ms = lambda _symbol: fixed_now
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: fixed_now - ONE_MIN_MS
    bot.cm._now_ms = lambda: fixed_now
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)
    original_bot_value = bot.bot_value

    def bot_value(pside, key):
        if key == "forager_log_range_ema_span_minutes" and pside == "short":
            return short_ranking_span
        return original_bot_value(pside, key)

    bot.bot_value = bot_value
    source_lr = {10.0: 0.001, 20.0: 0.002, 60.0: 0.006}
    lr_requests = []

    async def read_batch(_cm, _symbol, spans_by_metric, **policy):
        metric, spans = next(iter(spans_by_metric.items()))
        if metric in ("log_range", "forager_log_range"):
            lr_requests.append(
                (
                    tuple(spans),
                    policy["timeframe"],
                    policy["allow_remote_fetch"],
                    policy["allow_provisional_internal_gaps"],
                )
            )
            if case == "batch_failure":
                raise TimeoutError("local widest window unavailable")
            return {
                metric: {
                    span: source_lr[span]
                    for span in spans
                    if case != "partial" or span != 20.0
                }
            }
        value = 250000.0 if metric == "qv" else 100.0
        return {metric: {span: value for span in spans}}

    monkeypatch.setattr(type(bot.cm), "get_latest_ema_metric_spans", read_batch, raising=False)

    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    assert lr_requests == [
        (window, "1m", remote_enabled, True)
        for window in expected_lr_windows
    ]
    expected_ranking = {10.0: source_lr[10.0], short_ranking_span: source_lr[short_ranking_span]}
    if case == "partial":
        expected_ranking[20.0] = 0.003
        assert [call["spans_by_metric"] for call in bot.cached_metric_calls] == [
            {"forager_log_range": 20.0},
            {"forager_log_range": 20.0},
        ]
    else:
        assert not bot.cached_metric_calls
    if case == "batch_failure":
        expected_ranking = {10.0: 0.0015, 20.0: 0.0015}
        assert bot.lr_provisional_flags == [("1m", None)] * 2 + [("1m", True)] * 2
    else:
        assert not bot.lr_provisional_flags
    assert bot._orchestrator_forager_m1_log_range_emas[symbol] == expected_ranking
    expected_strategy = dict(expected_ranking)
    if requires_strategy_lr:
        expected_strategy[60.0] = source_lr[60.0]
    assert result[2][symbol] == expected_strategy

    if case == "complete":
        # A corrected finalized source in the next bundle replaces both values.
        source_lr[20.0] = 0.004
        lr_requests.clear()
        result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)
        assert lr_requests == [((10.0, 20.0), "1m", False, True)]
        assert result[2][symbol] == {10.0: 0.001, 20.0: 0.004}
        assert bot._orchestrator_forager_m1_log_range_emas[symbol] == result[2][symbol]


@pytest.mark.asyncio
async def test_cached_forager_fallback_on_missing_batch_key_records_gap_consumption(
    monkeypatch,
):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AAVE/USDT:USDT"
    fixed_now = 1_725_590_400_000
    last_cached = fixed_now - 2 * ONE_MIN_MS
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: fixed_now)
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        projected_close_ema={10.0: 100.0, (10.0 * 20.0) ** 0.5: 100.0, 20.0: 100.0},
        cached_log_range_ema={20.0: 0.003},
    )
    bot.PB_modes = {"long": {symbol: "manual"}, "short": {symbol: "manual"}}
    bot.active_symbols = []
    bot.cm.get_last_refresh_ms = lambda _symbol: fixed_now
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: last_cached
    bot.cm._now_ms = lambda: fixed_now
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)

    original_bot_value = bot.bot_value

    def bot_value(pside, key):
        if key == "forager_log_range_ema_span_minutes" and pside == "short":
            return 20.0
        return original_bot_value(pside, key)

    bot.bot_value = bot_value

    # Primary batch omits span 20.0 (raising KeyError in fetch_map), triggering cached fallback.
    async def read_batch(_cm, _symbol, spans_by_metric, **_policy):
        metric, spans = next(iter(spans_by_metric.items()))
        if metric in ("log_range", "forager_log_range"):
            return {metric: {span: 0.001 for span in spans if span != 20.0}}
        value = 250000.0 if metric == "qv" else 100.0
        return {metric: {span: value for span in spans}}

    gap_calls = []

    def track_gap(_symbol, spans, *, timeframe="1m", end_ts=None):
        gap_calls.append((tuple(sorted(spans)), timeframe, end_ts))
        return end_ts == last_cached and 20.0 in spans

    monkeypatch.setattr(type(bot.cm), "get_latest_ema_metric_spans", read_batch, raising=False)
    bot.cm.ema_spans_use_provisional_internal_gap = track_gap

    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)
    assert ((20.0,), "1m", last_cached) in gap_calls
    assert (symbol, "log_range") in bot._orchestrator_forager_provisional_gap_inputs_active


@pytest.mark.asyncio
@pytest.mark.parametrize("h1_mode", ["timeout", "nan"])
async def test_required_h1_log_range_ema_is_scoped_when_missing(h1_mode):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        h1_mode=h1_mode,
        entry_h1_span_hours=4.0,
        entry_m1_weight=1.0,
    )
    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert result[0][symbol]
    assert result[1][symbol][10.0] == pytest.approx(250000.0)
    assert result[2][symbol][10.0] == pytest.approx(0.0015)
    assert result[3][symbol] == {}
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}


@pytest.mark.asyncio
async def test_required_h1_log_range_infinite_output_remains_fatal():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        h1_mode="inf",
        entry_h1_span_hours=4.0,
    )

    with pytest.raises(RuntimeError, match="non-finite h1_log_range value"):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )


@pytest.mark.asyncio
async def test_required_h1_log_range_ema_present_in_bundle():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        h1_mode="value",
        h1_log_range_value=0.0042,
        entry_h1_span_hours=4.0,
    )
    (
        _m1_close_emas,
        _m1_volume_emas,
        _m1_log_range_emas,
        h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    assert h1_log_range_emas[symbol][4.0] == pytest.approx(0.0042)


@pytest.mark.asyncio
async def test_cache_only_forager_uses_bounded_cached_h1_log_range(monkeypatch):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AAVE/USDT:USDT"
    hour_ms = 60 * 60_000
    fixed_now_ms = 10 * hour_ms + 5 * 60_000
    clock = {"now_ms": fixed_now_ms}
    wall_clock_ms = fixed_now_ms + 365 * 24 * hour_ms
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: wall_clock_ms)
    staleness_inputs = []

    def target_staleness(_bot, surface_count, max_calls):
        staleness_inputs.append((surface_count, max_calls))
        return 10 * 60_000

    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_forager_target_staleness_ms",
        target_staleness,
    )
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        h1_mode="nan",
        entry_h1_span_hours=4.0,
        cached_qv_ema={10.0: 250000.0},
        cached_log_range_ema={4.0: 0.0042, 10.0: 0.0015},
        projected_close_ema={
            10.0: 100.0,
            (10.0 * 20.0) ** 0.5: 100.0,
            20.0: 100.0,
        },
    )
    bot.PB_modes = {"long": {symbol: "manual"}, "short": {symbol: "manual"}}
    bot.active_symbols = []
    bot.config["live"]["candles"]["max_ohlcv_fetches_per_minute"] = 1
    bot.cm.get_last_refresh_ms = lambda _symbol: fixed_now_ms
    bot.cm.get_last_final_ts = (
        lambda _symbol, timeframe=None: 8 * hour_ms
        if timeframe == "1h"
        else fixed_now_ms - 60_000
    )
    bot.cm._now_ms = lambda: clock["now_ms"]
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)

    (
        _m1_close_emas,
        _m1_volume_emas,
        _m1_log_range_emas,
        h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert h1_log_range_emas[symbol][4.0] == pytest.approx(0.0042)
    h1_calls = [
        call for call in bot.cached_metric_calls if call["timeframe"] == "1h"
    ]
    assert len(h1_calls) == 1
    assert h1_calls[0]["spans_by_metric"] == {"log_range": 4.0}
    assert h1_calls[0]["max_staleness_ms"] >= 60 * 60_000
    assert (2, 1) in staleness_inputs

    clock["now_ms"] = 10 * hour_ms + 11 * 60_000
    (
        _m1_close_emas,
        _m1_volume_emas,
        _m1_log_range_emas,
        stale_h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )
    assert stale_h1_log_range_emas[symbol] == {}
    assert bot._orchestrator_ema_unavailable_symbols == {symbol}


@pytest.mark.asyncio
async def test_trailing_martingale_threshold_volatility_requires_h1_log_range():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        h1_mode="value",
        h1_log_range_value=0.0042,
        entry_h1_span_hours=0.0,
    )
    bot.config = {
        "live": {"candles": {"max_forager_candle_staleness_minutes": 10}},
        "bot": {"portfolio": {"strategy_kind": "trailing_martingale"}},
    }
    bot.config["bot"]["long"] = {"enabled": True}
    bot.config["bot"]["short"] = {"enabled": True}

    def trailing_martingale_params(_pside, _symbol=None):
        params = _rust_strategy_params()
        params["log_range_ema_span_1h_candles"] = 4.0
        params["entry"]["threshold_log_range_1h_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = trailing_martingale_params

    (
        _m1_close_emas,
        _m1_volume_emas,
        _m1_log_range_emas,
        h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    assert h1_log_range_emas[symbol][4.0] == pytest.approx(0.0042)


@pytest.mark.asyncio
async def test_trailing_martingale_threshold_h1_missing_is_scoped_in_rust():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        h1_mode="timeout",
        entry_h1_span_hours=0.0,
    )
    bot.config = {
        "live": {"candles": {"max_forager_candle_staleness_minutes": 10}},
        "bot": {"portfolio": {"strategy_kind": "trailing_martingale"}},
    }
    bot.config["bot"]["long"] = {"enabled": True}
    bot.config["bot"]["short"] = {"enabled": True}

    def trailing_martingale_params(_pside, _symbol=None):
        params = _rust_strategy_params()
        params["log_range_ema_span_1h_candles"] = 4.0
        params["entry"]["threshold_log_range_1h_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = trailing_martingale_params

    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], bot.PB_modes
    )

    assert result[0][symbol]
    assert result[3][symbol] == {}
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}


@pytest.mark.asyncio
async def test_trailing_martingale_present_none_threshold_weight_fails_loudly():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        h1_mode="value",
        entry_h1_span_hours=0.0,
    )
    bot.config = {
        "live": {"candles": {"max_forager_candle_staleness_minutes": 10}},
        "bot": {"portfolio": {"strategy_kind": "trailing_martingale"}},
    }
    bot.config["bot"]["long"] = {"enabled": True}
    bot.config["bot"]["short"] = {"enabled": True}

    def trailing_martingale_params(_pside, _symbol=None):
        params = _rust_strategy_params()
        params["log_range_ema_span_1h_candles"] = 4.0
        params["entry"]["threshold_log_range_1h_slope"] = None
        return params

    bot._strategy_params_to_rust_dict = trailing_martingale_params

    with pytest.raises(
        ValueError,
        match=r"entry\.threshold_log_range_1h_slope.*None",
    ):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)


@pytest.mark.asyncio
async def test_trailing_martingale_weight_group_uses_later_nonzero_path():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        entry_h1_span_hours=0.0,
    )

    def trailing_martingale_params(_pside, _symbol=None):
        return {
            "log_range_ema_span_minutes": 6.0,
            "log_range_ema_span_1h_candles": 0.0,
            "entry": {
                "ema_span_0_minutes": 10.0,
                "ema_span_1_minutes": 20.0,
                "threshold_log_range_1m_slope": 0.0,
                "retracement_log_range_1m_slope": 1.0,
                "threshold_log_range_1h_slope": 0.0,
                "retracement_log_range_1h_slope": 0.0,
            },
            "close": {
                "threshold_log_range_1m_slope": 0.0,
                "retracement_log_range_1m_slope": 0.0,
                "threshold_log_range_1h_slope": 0.0,
                "retracement_log_range_1h_slope": 0.0,
            },
        }

    bot._strategy_params_to_rust_dict = trailing_martingale_params

    (
        _m1_close_emas,
        _m1_volume_emas,
        m1_log_range_emas,
        _h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    assert m1_log_range_emas[symbol][6.0] == pytest.approx(0.0015)


@pytest.mark.asyncio
async def test_ema_anchor_h1_offset_weight_path_is_tuple_not_character_path():
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    symbol = "AVAX/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        close_mode="value",
        h1_mode="value",
        h1_log_range_value=0.0042,
        entry_h1_span_hours=0.0,
    )
    bot.config = {
        "live": {"candles": {"max_forager_candle_staleness_minutes": 10}},
        "bot": {"portfolio": {"strategy_kind": "ema_anchor"}},
    }
    bot.config["bot"]["long"] = {"enabled": True}
    bot.config["bot"]["short"] = {"enabled": True}

    def ema_anchor_params(_pside, _symbol=None):
        return {
            "ema_span_0_minutes": 10.0,
            "ema_span_1_minutes": 20.0,
            "base_qty_fraction": 0.01,
            "inventory_skew_factor": 0.0,
            "entry_qty_exposure_coefficient": 1.0,
            "entry_initial_ema_distance_fraction": 0.0,
            "entry_initial_qty_fraction": 0.01,
            "entry_spacing_pct": 0.01,
            "offset_base_pct": 0.01,
            "offset_wallet_exposure_weight": 0.0,
            "offset_log_range_ema_span_minutes": 0.0,
            "offset_log_range_ema_span_1h_candles": 4.0,
            "offset_log_range_1m_slope": 0.0,
            "offset_log_range_1h_slope": 1.0,
        }

    bot._strategy_params_to_rust_dict = ema_anchor_params

    (
        _m1_close_emas,
        _m1_volume_emas,
        _m1_log_range_emas,
        h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)

    assert h1_log_range_emas[symbol][4.0] == pytest.approx(0.0042)


class _PacingProbeCM:
    def __init__(self, sleep_fn):
        self._sleep_fn = sleep_fn
        self.current_concurrency = 0
        self.max_concurrency = 0

    async def get_latest_ema_close(
        self,
        symbol,
        *,
        span,
        max_age_ms,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=True,
    ):
        self.current_concurrency += 1
        self.max_concurrency = max(self.max_concurrency, self.current_concurrency)
        try:
            await self._sleep_fn(0.01)
            return 100.0
        finally:
            self.current_concurrency -= 1

    async def get_latest_ema_quote_volume(
        self,
        symbol,
        *,
        span,
        max_age_ms,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        return 0.0

    async def get_latest_ema_log_range(
        self,
        symbol,
        *,
        span,
        max_age_ms,
        tf="1m",
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        return 0.0


class _PacingProbeBot:
    def __init__(self, exchange: str, sleep_fn):
        self.exchange = exchange
        self.config = {"live": {}}
        self.config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        self.positions = {}
        self.cm = _PacingProbeCM(sleep_fn)

    def _get_fetch_delay_seconds(self):
        import passivbot as pb_mod

        return pb_mod.Passivbot._get_fetch_delay_seconds(self)

    def has_position(self, pside=None, symbol=None):
        return False

    def bp(self, pside, key, symbol=None):
        if key == "entry_cooldown_weights_minutes":
            return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
        if key == "ema_span_0_minutes":
            return 10.0
        return 0.0

    def is_pside_enabled(self, pside):
        from passivbot import Passivbot

        return Passivbot.is_pside_enabled(self, pside)

    def bot_value(self, pside, key):
        if key == "forager_score_weights":
            return {"volume": 0.0, "ema_readiness": 0.0, "log_range": 1.0, "rms_directionality": 0.0}
        return 0.0


@pytest.mark.asyncio
async def test_ema_bundle_keeps_parallel_fetches_when_exchange_has_zero_delay(monkeypatch):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    monkeypatch.setattr(pb_mod.random, "shuffle", lambda items: None)
    bot = _PacingProbeBot(exchange="binance", sleep_fn=asyncio.sleep)

    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot,
        ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
        {"long": {}, "short": {}},
    )

    assert bot.cm.max_concurrency >= 2


@pytest.mark.asyncio
@pytest.mark.parametrize("exchange", ["bybit", "hyperliquid", "kucoin"])
async def test_ema_bundle_serializes_without_post_symbol_sleeps(monkeypatch, exchange):
    import passivbot as pb_mod

    original_sleep = asyncio.sleep
    sleeps = []

    async def record_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(pb_mod.random, "shuffle", lambda items: None)
    monkeypatch.setattr(pb_mod.asyncio, "sleep", record_sleep)
    bot = _PacingProbeBot(exchange=exchange, sleep_fn=original_sleep)
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
    modes = {"long": {}, "short": {}}
    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, modes)

    assert bot.cm.max_concurrency == 1
    assert sleeps == [0, 0, 0]  # Cooperative yields, no cache-only pacing floor.
    parallel_bot = _PacingProbeBot(exchange="binance", sleep_fn=original_sleep)
    parallel_result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        parallel_bot, symbols, modes
    )
    assert result == parallel_result


@pytest.mark.asyncio
async def test_paced_cached_ema_bundle_yields_to_background_tasks(monkeypatch):
    import passivbot as pb_mod

    loads = []
    observations = []
    done = False

    async def cached_read(_seconds):
        loads.append(True)  # Cache hits complete synchronously, despite being async.

    async def background():
        while not done:
            observations.append(len(loads))
            await asyncio.sleep(0)

    monkeypatch.setattr(pb_mod.random, "shuffle", lambda items: None)
    bot = _PacingProbeBot(exchange="hyperliquid", sleep_fn=cached_read)
    task = asyncio.create_task(background())
    try:
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
            {"long": {}, "short": {}},
        )
    finally:
        done = True
        await task
    assert any(0 < count < len(loads) for count in observations)


@pytest.mark.asyncio
async def test_ema_bundle_parallel_shutdown_cancel_propagates(monkeypatch):
    try:
        import passivbot as pb_mod
    except ImportError:
        pytest.skip("passivbot module not importable in test environment")

    monkeypatch.setattr(pb_mod.random, "shuffle", lambda items: None)
    bot = _PacingProbeBot(exchange="binance", sleep_fn=asyncio.sleep)
    bot.stop_signal_received = True

    with pytest.raises(asyncio.CancelledError):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot,
            ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
            {"long": {}, "short": {}},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("failure", ["missing", "timeout", "inf"])
async def test_unstuck_only_ema_absence_preserves_strategy_inputs(
    projected, held, failure, caplog
):
    from passivbot import Passivbot

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(
        symbol,
        "value",
        project_open_tail=projected,
        projected_close_ema={10.0: 100.0, 20.0: 100.0, math.sqrt(200): 100.0},
    )
    bot.positions[symbol]["long"] = {"size": 1.0 if held else 0.0, "price": 100.0}
    original_bp = bot.bp

    def bp(side, key, symbol=None):
        return {
            "unstuck_enabled": True,
            "unstuck_ema_gating_enabled": True,
            "unstuck_ema_span_0_minutes": 1000.0,
            "unstuck_ema_span_1_minutes": 2000.0,
            "unstuck_loss_allowance_fraction": 0.1,
            "unstuck_exposure_trigger_ratio": 0.2,
            "total_wallet_exposure_limit_ratio": 1.0,
        }.get(key, original_bp(side, key, symbol))

    bot.bp = bp
    requests = []
    original_project = bot.cm.get_projected_open_tail_ema_metrics

    async def project(sym, metrics, **kwargs):
        spans = metrics.get("close", [])
        requests.extend(spans)
        if any(span >= 1000 for span in spans):
            if failure == "timeout":
                raise TimeoutError("unstuck window unavailable")
            return (
                {"close": {span: float("inf") for span in spans}}
                if failure == "inf"
                else {"close": {}}
            )
        return await original_project(sym, metrics, **kwargs)

    bot.cm.get_projected_open_tail_ema_metrics = project

    async def close(sym, span, **kwargs):
        requests.append(span)
        if span >= 1000:
            if failure == "timeout":
                raise TimeoutError("unstuck window unavailable")
            return float("inf") if failure == "inf" else float("nan")
        return 100.0

    bot.cm.get_latest_ema_close = close
    if held and failure == "inf":
        with pytest.raises((RuntimeError, FatalBotException), match="non-finite"):
            await Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)
        return
    with caplog.at_level(logging.WARNING):
        bundles = await Passivbot._load_orchestrator_ema_bundle(
            bot, [symbol], bot.PB_modes
        )
    close_map = bundles[0][symbol]
    assert close_map == {10.0: 100.0, 20.0: 100.0, math.sqrt(200): 100.0}
    assert symbol not in bot._orchestrator_ema_unavailable_symbols
    assert (symbol in bot._orchestrator_allow_missing_strategy_inputs_symbols) == held
    assert any(span >= 1000 for span in requests) == held
    if held:
        assert "scope_unstuck_in_rust" in caplog.text
    payload = _make_orchestrator_payload(symbol, sorted(close_map.items()), [], [])
    sym_input = payload["symbols"][0]
    sym_input["allow_missing_strategy_inputs"] = held
    sym_input["long"]["position"] = {"size": 10.0 if held else 0.0, "price": 30.0 if held else 0.0}
    sym_input["long"]["bot_params"].update(
        unstuck_enabled=True, unstuck_ema_gating_enabled=True,
        unstuck_ema_span_0_minutes=1000.0, unstuck_ema_span_1_minutes=2000.0,
        unstuck_exposure_trigger_ratio=0.2, unstuck_loss_allowance_fraction=0.1,
    )
    payload["global"]["unstuck_allowance_long"] = 100.0
    import passivbot_rust as pbr

    result = json.loads(pbr.compute_ideal_orders_json(json.dumps(payload)))
    sym_input["long"]["bot_params"]["unstuck_enabled"] = False
    expected = json.loads(pbr.compute_ideal_orders_json(json.dumps(payload)))
    assert result["orders"] == expected["orders"]
    assert any(
        ("close" if held else "entry") in order["order_type"]
        for order in result["orders"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("pside", ["long", "short"])
@pytest.mark.parametrize(
    "skip_reason",
    [
        "manual",
        "panic",
        "unstuck_loss_allowance_fraction",
        "unstuck_exposure_trigger_ratio",
        "total_wallet_exposure_limit_ratio",
    ],
)
async def test_ineligible_unstuck_consumer_does_not_read_emas(
    pside, skip_reason, caplog
):
    from passivbot import Passivbot

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(symbol, "value")
    bot.positions[symbol][pside] = {
        "size": 1.0 if pside == "long" else -1.0,
        "price": 100.0,
    }
    bot.PB_modes[pside][symbol] = (
        skip_reason if skip_reason in {"manual", "panic"} else "normal"
    )
    values = {
        "unstuck_enabled": True,
        "unstuck_ema_gating_enabled": True,
        "unstuck_ema_span_0_minutes": 1000.0,
        "unstuck_ema_span_1_minutes": 2000.0,
        "unstuck_loss_allowance_fraction": 0.1,
        "unstuck_exposure_trigger_ratio": 0.2,
        "total_wallet_exposure_limit_ratio": 1.0,
    }
    if skip_reason in values:
        values[skip_reason] = 0.0
    original_bp = bot.bp
    bot.bp = lambda side, key, symbol=None: (
        values[key] if key in values else original_bp(side, key, symbol)
    )
    requests = []

    async def close(sym, span, **kwargs):
        requests.append(span)
        if span >= 1000:
            raise AssertionError("ineligible unstuck consumer requested candles")
        return 100.0

    bot.cm.get_latest_ema_close = close
    with caplog.at_level(logging.WARNING):
        await Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)
    assert requests and max(requests) < 1000
    assert "unstuck EMA unavailable" not in caplog.text
    assert not bot._orchestrator_allow_missing_strategy_inputs_symbols


@pytest.mark.parametrize("pside", ["long", "short"])
def test_zero_exposure_held_side_does_not_require_unstuck_band_in_rust(pside):
    import passivbot_rust as pbr

    payload = _make_orchestrator_payload(
        "BTC/USDT:USDT", [(10.0, 30.0), (math.sqrt(200), 30.0), (20.0, 30.0)], [], []
    )
    sym = payload["symbols"][0]
    opposite = "short" if pside == "long" else "long"
    sym[opposite]["mode"] = "manual"
    sym[pside]["mode"] = "tp_only"
    sym[pside]["position"] = {"size": 10.0 if pside == "long" else -10.0, "price": 30.0}
    sym[pside]["bot_params"].update(
        n_positions=1,
        total_wallet_exposure_limit_ratio=0.0,
        unstuck_enabled=True,
        unstuck_ema_gating_enabled=True,
        unstuck_ema_span_0_minutes=1000.0,
        unstuck_ema_span_1_minutes=2000.0,
        unstuck_exposure_trigger_ratio=0.2,
        unstuck_loss_allowance_fraction=0.1,
    )
    payload["global"]["global_bot_params"][pside].update(
        n_positions=1, total_wallet_exposure_limit_ratio=1.0
    )
    result = json.loads(pbr.compute_ideal_orders_json(json.dumps(payload)))
    assert any("close" in order["order_type"] for order in result["orders"]), result
    sym[pside]["bot_params"]["total_wallet_exposure_limit_ratio"] = 1.0
    payload["global"]["global_bot_params"][pside]["total_wallet_exposure_limit_ratio"] = 1.0
    with pytest.raises(ValueError, match="MissingEma"):
        pbr.compute_ideal_orders_json(json.dumps(payload))


@pytest.mark.asyncio
async def test_missing_live_rms_does_not_authorize_unrelated_ema_omissions(monkeypatch):
    from passivbot import Passivbot
    from live import rms_directionality

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="value")
    bot.is_pside_enabled = lambda side: side == "long"
    bot.is_forager_mode = lambda side=None: side in (None, "long")
    original = bot.bot_value
    bot.bot_value = lambda side, key: (
        {"volume": 0.0, "log_range": 1.0, "ema_readiness": 0.0, "rms_directionality": 1.0}
        if key == "forager_score_weights" else original(side, key)
    )
    missing = {symbol: {"current": [60.0], "forager": []}}
    async def missing_current(*args):
        return {symbol: {}}, {symbol: {60.0: 0.2}}, missing
    monkeypatch.setattr(rms_directionality, "read_required", missing_current)
    await Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)
    assert bot._orchestrator_rms_directionality_unavailable == missing
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == set()
    # A subsequent complete bundle clears the RMS marker too.
    async def ready(*args):
        return {symbol: {60.0: 0.2}}, {symbol: {60.0: 0.2}}, {}
    monkeypatch.setattr(rms_directionality, "read_required", ready)
    await Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)
    assert bot._orchestrator_rms_directionality_unavailable == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("ranking", [False, True])
@pytest.mark.parametrize("adverse", [False, True])
@pytest.mark.parametrize("approved", [False, True])
async def test_live_bundle_loads_rms_only_for_possible_consumers(
    monkeypatch, live_rms_candle_manager, side, ranking, adverse, approved,
):
    import numpy as np
    from candlestick_manager import CANDLE_DTYPE
    from live import rms_directionality
    from passivbot import Passivbot

    symbol = "BTC/USDT:USDT"
    bot = _BundleReproBot(symbol, "value")
    bot.is_pside_enabled = lambda pside: True
    bot.is_approved = lambda pside, sym: approved
    consumes_adverse = adverse and approved
    bot.is_forager_mode = lambda pside=None: ranking and pside in (None, side)
    bot.get_exchange_time = lambda: 21 * 60000 + 30000
    original_bot_value, original_bp = bot.bot_value, bot.bp

    def bot_value(pside, key):
        if key == "forager_score_weights":
            return {**original_bot_value(pside, key), "rms_directionality": 1.0}
        if key == "rms_directionality_ema_span_minutes":
            # The opposite side never ranks or consumes adverse RMS. Its huge
            # configured span must not enlarge an active side's candle request.
            return 1.0 if pside == side else 100000.0
        return original_bot_value(pside, key)

    def bp(pside, key, symbol=None):
        values = {
            "entry_cooldown_weights_minutes": {
                "exposure_ratio": 0.0,
                "adverse_directionality": 10.0 if adverse and pside == side else 0.0,
            },
            "risk_entry_cooldown_minutes": 0.0,
            "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
        }
        return values[key] if key in values else original_bp(pside, key, symbol)

    bot.bot_value, bot.bp = bot_value, bp
    calls = []

    async def candles(sym, **kwargs):
        calls.append(kwargs)
        assert kwargs["start_ts"] == (-600000 if ranking else 0)
        assert kwargs["end_ts"] == 20 * 60000
        rows = np.zeros(21, dtype=CANDLE_DTYPE)
        rows["ts"] = np.arange(21) * 60000
        rows["c"] = 100.0
        return rows

    _bind_live_rms_source(bot, live_rms_candle_manager, candles)
    if not ranking and not consumes_adverse:
        async def unexpected_read(*args, **kwargs):
            pytest.fail("unused score-only RMS must skip the reader entirely")
        monkeypatch.setattr(rms_directionality, "read_required", unexpected_read)
    await Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)
    assert len(calls) == int(ranking or consumes_adverse)
    if ranking or consumes_adverse:
        assert bot._orchestrator_signed_rms_directionality == {
            symbol: {1.0: 0.0} if consumes_adverse else {}
        }
        assert bot._orchestrator_forager_signed_rms_directionality == {
            symbol: {1.0: 0.0} if ranking else {}
        }
    else:
        assert bot._orchestrator_signed_rms_directionality == {}
        assert bot._orchestrator_forager_signed_rms_directionality == {}
    assert bot._orchestrator_rms_directionality_unavailable == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("held_eligibility", ["outside", "approved", "age", "inactive", "zero_exposure"])
async def test_live_rms_ranks_competitors_after_ineligible_position_occupies_slot(
    live_rms_candle_manager, side, held_eligibility,
):
    import numpy as np
    import passivbot_rust as pbr
    from candlestick_manager import CANDLE_DTYPE
    from passivbot import Passivbot
    from test_orchestrator_json_api import make_input, make_symbol, bot_params_pair, compute

    names = ["OLD/USDT:USDT", "AAA/USDT:USDT", "BBB/USDT:USDT"]
    bot = _BundleReproBot(names[0], "value")
    bot.positions = {
        name: {s: {"size": (1.0 if s == "long" else -1.0) if i == 0 and s == side else 0.0,
                   "price": 100.0} for s in ("long", "short")}
        for i, name in enumerate(names)
    }
    bot.PB_modes = {s: {name: None for name in names} for s in ("long", "short")}
    bot.approved_coins_minus_ignored_coins = {s: set(names[1:]) for s in ("long", "short")}
    if held_eligibility != "outside":
        bot.approved_coins_minus_ignored_coins = {s: set(names) for s in ("long", "short")}
    bot.is_approved = lambda s, name: name in bot.approved_coins_minus_ignored_coins[s] and not (held_eligibility == "age" and name == names[0])
    bot.markets_dict = {names[0]: {"active": held_eligibility != "inactive"}}
    original_bp = bot.bp
    bot.bp = lambda s, key, symbol=None: (
        (0.0 if symbol == names[0] and held_eligibility == "zero_exposure" else 1.0)
        if key == "wallet_exposure_limit_ratio" else original_bp(s, key, symbol)
    )
    slots = 2 if held_eligibility == "outside" else 3
    span = 100000.0 if held_eligibility in {"approved", "age"} else 1.0
    bot.live_value = lambda key: ""
    bot.get_max_n_positions = lambda s: Passivbot.get_max_n_positions(bot, s)
    bot.is_forager_mode = lambda s=None: (
        any(Passivbot.is_forager_mode(bot, p) for p in ("long", "short"))
        if s is None else Passivbot.is_forager_mode(bot, s)
    )
    bot.is_pside_enabled = lambda s: s == side
    bot.get_exchange_time = lambda: 21 * 60000
    original = bot.bot_value
    weights = {"volume": 0.0, "log_range": 0.0, "ema_readiness": 0.0, "rms_directionality": 1.0}

    def bot_value(s, key):
        values = {"forager_score_weights": weights, "rms_directionality_ema_span_minutes": span,
                  "total_wallet_exposure_limit_ratio": 1.0, "n_positions": slots}
        return values[key] if key in values else original(s, key)

    bot.bot_value = bot_value
    assert not bot.is_forager_mode(side)  # Two approved coins fit two configured slots.
    calm = names[2]
    missing = None
    calls = []

    async def candles(name, **kwargs):
        calls.append(name)
        rows = np.zeros(21, dtype=CANDLE_DTYPE)
        rows["ts"] = np.arange(21) * 60000
        rows["c"] = 100.0 if name == calm else 100 * np.exp(np.arange(21) * 0.001)
        return rows[:-1] if name == missing else rows

    _bind_live_rms_source(bot, live_rms_candle_manager, candles)
    params = {"n_positions": slots, "total_wallet_exposure_limit_ratio": 1.0,
              "forager_score_weights": weights, "rms_directionality_ema_span_minutes": span}
    symbols = [make_symbol(i, bid=100.0, ask=100.0, **{f"{side}_bp": params}) for i in range(3)]
    symbols[0]["tradable"] = held_eligibility in {"approved", "age", "zero_exposure"}
    if held_eligibility == "zero_exposure":
        symbols[0][side]["bot_params"]["wallet_exposure_limit_ratio"] = 0.0
    symbols[0][side]["position"] = bot.positions[names[0]][side].copy()
    for symbol in symbols:
        symbol[side]["mode"] = None
    inp = make_input(balance=1000, global_bp=bot_params_pair(**{f"{side}_overrides": params}), symbols=symbols)

    async def selection():
        await Passivbot._load_orchestrator_ema_bundle(bot, names, bot.PB_modes)
        for name, symbol in zip(names, symbols):
            symbol["emas"]["m1"]["signed_rms_directionality"] = sorted(bot._orchestrator_signed_rms_directionality.get(name, {}).items())
            symbol["forager_m1"] = {**symbol["emas"]["m1"], "signed_rms_directionality": sorted(bot._orchestrator_forager_signed_rms_directionality.get(name, {}).items())}
            symbol["rms_directionality_unavailable"] = bot._orchestrator_rms_directionality_unavailable.get(name, {})
        out = compute(pbr, inp)
        result = next(x for x in out["diagnostics"]["forager_selections"] if x["pside"] == side)
        assert result["ranking_required"] == (held_eligibility not in {"approved", "age"})
        assert result["slots_to_fill"] == (2 if held_eligibility in {"approved", "age"} else 1)
        return result["selected_symbol_indices"]

    if held_eligibility in {"approved", "age"}:
        assert set(await selection()) == {1, 2}
        assert calls == []  # Even a supported 100000-minute span does no RMS replay.
        return
    assert await selection() == [2]
    assert set(calls) == set(names)
    # Invalidate the memo when the fixture replaces its underlying rows.
    # A missing competitor remains excluded while its peer can fill the slot.
    calm = names[1]
    for name in names[1:]:
        live_rms_candle_manager._invalidate_ema_cache(name)
    assert await selection() == [1]
    missing = names[1]
    live_rms_candle_manager._invalidate_ema_cache(missing)
    assert await selection() == [2]
    assert bot._orchestrator_forager_signed_rms_directionality[names[1]] == {}
    assert bot._orchestrator_rms_directionality_unavailable[names[1]]["forager"] == [1.0]
    missing = None
    assert await selection() == [1]


@pytest.mark.asyncio
async def test_shared_live_acquisition_budget_includes_rms_and_preserves_cached_inputs(
    live_rms_candle_manager, monkeypatch,
):
    import passivbot as pb_mod
    from live import rms_directionality

    slow, ready = "SLOW/USDT:USDT", "READY/USDT:USDT"
    symbols = [slow, ready]
    bot = _BundleReproBot(slow, close_mode="value")
    bot.PB_modes = {
        "long": {symbol: "normal" for symbol in symbols},
        "short": {symbol: "manual" for symbol in symbols},
    }
    bot.positions = {
        symbol: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}}
        for symbol in symbols
    }
    # Held symbols are prepared first. Use that order to show that an expired
    # remote budget does not skip the later symbol's valid local values.
    bot.positions[slow]["long"]["size"] = 1.0
    bot._get_fetch_delay_seconds = lambda: 1.0
    bot.get_exchange_time = lambda: 21 * ONE_MIN_MS
    bot.is_pside_enabled = lambda side: side == "long"
    original_bot_value = bot.bot_value
    bot.bot_value = lambda side, key: (
        1.0 if key == "rms_directionality_ema_span_minutes" else original_bot_value(side, key)
    )
    monkeypatch.setattr(rms_directionality, "adverse_enabled", lambda bot, side, symbol: side == "long")
    manager = live_rms_candle_manager
    budgets = []

    def budget(seconds):
        budgets.append(seconds)
        return manager.remote_fetch_budget(0.01)

    bot.cm.remote_fetch_budget = budget
    attempted = set()

    async def symbol_close(symbol, span, **_kwargs):
        attempted.add(symbol)
        if symbol == slow:
            await asyncio.sleep(0.02)
            manager._remote_fetch_time_remaining()
        # Local complete input remains usable even when remote time is spent.
        return 123.0

    rms_reads = []

    async def rms_candles(symbol, *, allow_remote_fetch, **kwargs):
        rms_reads.append((symbol, allow_remote_fetch))
        if symbol == slow and allow_remote_fetch:
            manager._remote_fetch_time_remaining()
        rows = np.zeros(21, dtype=CANDLE_DTYPE)
        rows["ts"] = np.arange(21) * ONE_MIN_MS
        rows["c"] = 123.0
        return rows

    bot.cm.get_latest_ema_close = symbol_close
    _bind_live_rms_source(bot, manager, rms_candles)
    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert budgets == [10.0]
    assert attempted == set(symbols)
    assert set(result[0]) == set(symbols)
    assert result[0][slow] == {}
    assert set(result[0][ready].values()) == {123.0}
    assert bot._orchestrator_allow_missing_strategy_inputs_symbols == {slow}
    assert rms_reads == [(slow, True), (slow, False), (ready, True)]
    assert bot._orchestrator_signed_rms_directionality == {slow: {1.0: 0.0}, ready: {1.0: 0.0}}
    assert not bot._orchestrator_rms_directionality_unavailable
    # The missing close EMA still belongs to the original cohort. Successful
    # local RMS recovery has no effect on other strategy input readiness.
    assert bot._orchestrator_ema_unavailable_symbols == set()


@pytest.mark.asyncio
async def test_flat_forager_candidate_ema_unavailable_throttles_unchanged_and_emits_transitions_and_reminders(
    monkeypatch, caplog
):
    import passivbot as pb_mod
    from live import event_emitters
    from live.event_bus import EventTypes, ListEventSink, LiveEventPipeline

    young1, young2 = "YOUNG1/USDT:USDT", "YOUNG2/USDT:USDT"
    symbols = [young1, young2]
    failing_h1: set[str] = {young1}
    clock = {"now": 1_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        young1,
        close_mode="value",
        projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
    )
    bot.PB_modes = {"long": {}, "short": {}}
    bot.positions = {
        sym: {
            "long": {"size": 0.0, "price": 0.0},
            "short": {"size": 0.0, "price": 0.0},
        }
        for sym in symbols
    }
    bot.open_orders = {sym: [] for sym in symbols}
    now_ms = int(time.time() * 1000)
    bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)

    def strategy_params_with_h1(_pside, _symbol=None):
        params = _rust_strategy_params(
            log_range_ema_span_minutes=10.0,
            log_range_ema_span_1h_candles=3000.0,
        )
        params["entry"]["threshold_log_range_1h_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = strategy_params_with_h1

    async def get_ema_log_range(
        sym,
        span,
        tf=None,
        max_age_ms=60_000,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        if tf == "1h" and sym in failing_h1:
            return float("nan")
        return 0.01

    bot.cm.get_latest_ema_log_range = get_ema_log_range

    structured = ListEventSink()
    console = ListEventSink()
    text = ListEventSink()
    bot.exchange = "binance"
    bot.user = "test_user"
    bot.bot_id = "test_bot"
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_flat_throttle"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        monitor_sinks=[],
        console_sink=console,
        text_sink=text,
    )
    bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
    bot._emit_ema_unavailable_event = pb_mod.Passivbot._emit_ema_unavailable_event.__get__(
        bot, type(bot)
    )
    bot._current_live_event_cycle_id = pb_mod.Passivbot._current_live_event_cycle_id.__get__(
        bot, type(bot)
    )

    def ema_events(sink):
        return [e for e in sink.events if e.event_type == EventTypes.EMA_UNAVAILABLE]

    with caplog.at_level(logging.WARNING):
        # 1. First observation emits promptly as transition=entered.
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 1
        assert len(ema_events(console)) == 1
        assert len(ema_events(text)) == 1
        first = ema_events(structured)[-1]
        assert first.level == "warning"
        assert first.status == "degraded"
        assert first.data["transition"] == "entered"
        assert first.data["candidate_unavailable"]["sample"] == [young1]

        # 2. Repeated identical observations within cooldown are suppressed across all sinks.
        for elapsed in (10.0, 60.0, event_emitters.FLAT_CANDIDATE_EMA_UNAVAILABLE_REMINDER_SECONDS - 1.0):
            clock["now"] = 1_000.0 + elapsed
            await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 1
        assert len(ema_events(console)) == 1
        assert len(ema_events(text)) == 1
        assert not any(
            "required EMA unavailable summary" in rec.message for rec in caplog.records
        )

        # 3. Periodic reminder fires once cooldown expires and reports suppressed cycles.
        clock["now"] = (
            1_000.0 + event_emitters.FLAT_CANDIDATE_EMA_UNAVAILABLE_REMINDER_SECONDS
        )
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 2
        assert len(ema_events(console)) == 2
        assert len(ema_events(text)) == 2
        reminder = ema_events(structured)[-1]
        assert reminder.level == "warning"
        assert reminder.status == "degraded"
        assert reminder.data["transition"] == "reminder"
        assert reminder.data["suppressed_cycles"] == 3

        # 4. Set change (new symbol added) emits immediately within cooldown.
        clock["now"] += 15.0
        failing_h1.add(young2)
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 3
        assert len(ema_events(console)) == 3
        assert len(ema_events(text)) == 3
        added = ema_events(structured)[-1]
        assert added.data["transition"] == "changed"
        assert added.data["candidate_unavailable"]["count"] == 2
        assert added.data["candidate_unavailable"]["sample"] == [young1, young2]

        # 5. Set change (one symbol recovered) emits immediately within cooldown.
        clock["now"] += 15.0
        failing_h1.remove(young1)
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 4
        assert len(ema_events(console)) == 4
        assert len(ema_events(text)) == 4
        removed = ema_events(structured)[-1]
        assert removed.data["transition"] == "changed"
        assert removed.data["candidate_unavailable"]["sample"] == [young2]

        # 6. Full recovery emits one INFO cleared event across structured/console/text.
        clock["now"] += 15.0
        failing_h1.clear()
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 5
        assert len(ema_events(console)) == 5
        assert len(ema_events(text)) == 5
        cleared = ema_events(structured)[-1]
        assert cleared.level == "info"
        assert cleared.status == "recovered"
        assert cleared.data["transition"] == "cleared"
        assert cleared.data["cleared"]["sample"] == [young1, young2]
        assert cleared.data["candidate_unavailable"]["count"] == 0

        # 7. Subsequent healthy cycles emit nothing.
        clock["now"] += 15.0
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 5

        # 8. Re-entering unavailable state emits immediately as transition=entered.
        clock["now"] += 15.0
        failing_h1.add(young1)
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 6
        assert len(ema_events(console)) == 6
        assert ema_events(structured)[-1].data["transition"] == "entered"

    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_flat_candidate_ema_unavailable_never_suppresses_held_or_open_order_or_active_symbols(
    monkeypatch,
):
    import passivbot as pb_mod
    from live import event_emitters
    from live.event_bus import (
        EventTypes,
        ListEventSink,
        LiveEventPipeline,
        format_ema_unavailable_console,
    )

    young = "YOUNG1/USDT:USDT"
    active_oo = "ACTIVE/USDT:USDT"
    held = "BTC/USDT:USDT"
    symbols = [young, active_oo]
    failing_h1: set[str] = {young}
    clock = {"now": 5_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        young,
        close_mode="value",
        projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
    )
    bot.PB_modes = {"long": {active_oo: "normal"}, "short": {}}
    mode_overrides = {"long": {}, "short": {}}
    bot.positions = {
        young: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
        active_oo: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
        held: {"long": {"size": 1.0, "price": 50_000.0}, "short": {"size": 0.0, "price": 0.0}},
    }
    bot.open_orders = {
        young: [],
        active_oo: [{"id": "oo1", "position_side": "long", "reduce_only": False}],
        held: [],
    }
    now_ms = int(time.time() * 1000)
    bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)

    def strategy_params_with_h1(_pside, _symbol=None):
        params = _rust_strategy_params(
            log_range_ema_span_minutes=10.0,
            log_range_ema_span_1h_candles=3000.0,
        )
        params["entry"]["threshold_log_range_1h_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = strategy_params_with_h1

    async def get_ema_log_range(
        sym,
        span,
        tf=None,
        max_age_ms=60_000,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        if tf == "1h" and sym in failing_h1:
            return float("nan")
        return 0.01

    bot.cm.get_latest_ema_log_range = get_ema_log_range

    structured = ListEventSink()
    console = ListEventSink()
    text = ListEventSink()
    bot.exchange = "binance"
    bot.user = "test_user"
    bot.bot_id = "test_bot"
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_managed_visible"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        monitor_sinks=[],
        console_sink=console,
        text_sink=text,
    )
    bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
    bot._emit_ema_unavailable_event = pb_mod.Passivbot._emit_ema_unavailable_event.__get__(
        bot, type(bot)
    )
    bot._current_live_event_cycle_id = pb_mod.Passivbot._current_live_event_cycle_id.__get__(
        bot, type(bot)
    )

    def ema_events(sink):
        return [e for e in sink.events if e.event_type == EventTypes.EMA_UNAVAILABLE]

    # Cycle 1: flat candidate enters.
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, mode_overrides)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 1
    assert len(ema_events(console)) == 1

    # Cycle 2 (within cooldown): flat candidate stays suppressed.
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, mode_overrides)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 1

    # Held-symbol position_opened_after_preparation emits immediately to structured + console + text.
    assert (
        pb_mod.Passivbot._emit_ema_unavailable_event(
            bot,
            candidate_ema_unavailable_details={
                "position_opened_after_preparation": [
                    (held, "position_opened_after_preparation", (), ())
                ]
            },
            ema_unavailable_reasons={"position_opened_after_preparation": [held]},
            action="scope_consumers_in_rust",
        )
        is True
    )
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 2
    assert len(ema_events(console)) == 2
    assert len(ema_events(text)) == 2
    assert "action=scope_consumers_in_rust" in format_ema_unavailable_console(
        ema_events(console)[-1].data
    )

    # Cycle 3 (within cooldown): open-order / active-forager symbol also fails -> NEVER suppressed!
    clock["now"] += 10.0
    failing_h1.add(active_oo)
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, mode_overrides)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 3
    assert len(ema_events(console)) == 3
    assert len(ema_events(text)) == 3
    active_console_line = format_ema_unavailable_console(ema_events(console)[-1].data)
    assert "group=flat_active_required_ema_unavailable" in active_console_line
    assert "ACTIVE" in active_console_line

    # Cycle 4 (10s later): open-order symbol STILL fails -> still emitted to structured (not flat-throttled).
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, mode_overrides)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 4

    # Direct planner check: a managed symbol is never suppressed even with a flat reason code,
    # and flat recovery is planned independently in the same cycle.
    direct_plan = event_emitters.plan_ema_unavailable_emission(
        bot,
        candidate_ema_unavailable_details={
            "cache_only_fetch_failed": [(held, "MissingRequiredEma", ("h1_log_range",), (3000.0,))]
        },
        ema_unavailable_reasons={"cache_only_fetch_failed": [held]},
        flat_candidate_symbols={young, held},
        managed_symbols={held},
        now=clock["now"] + 1.0,
    )
    assert direct_plan.emit is True
    assert direct_plan.suppressed is False
    managed_items = [item for item in direct_plan.emissions if not item.is_flat_candidate]
    flat_items = [item for item in direct_plan.emissions if item.is_flat_candidate]
    assert len(managed_items) == 1
    assert managed_items[0].transition is None
    assert managed_items[0].candidate_ema_unavailable_details["cache_only_fetch_failed"][0][0] == held
    assert len(flat_items) == 1
    assert flat_items[0].transition == "cleared"
    assert flat_items[0].cleared_symbols == (young,)

    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_flat_candidate_ema_unavailable_unchanged_warning_ignores_never_fetched_churn():
    from live import event_emitters

    class StubBot:
        pass

    bot = StubBot()
    flat = {"YOUNG/USDT:USDT", "WARM1/USDT:USDT", "WARM2/USDT:USDT"}
    details = {
        "cache_only_fetch_failed": [
            ("YOUNG/USDT:USDT", "MissingRequiredEma", ("h1_log_range",), (3000.0,))
        ]
    }

    first = event_emitters.plan_ema_unavailable_emission(
        bot,
        candidate_ema_unavailable_details=details,
        ema_unavailable_reasons={
            "cache_only_fetch_failed": ["YOUNG/USDT:USDT"],
            "never_fetched_cache_only": ["WARM1/USDT:USDT", "WARM2/USDT:USDT"],
        },
        flat_candidate_symbols=flat,
        now=100.0,
    )
    assert first.emit is True
    assert first.transition == "entered"
    bot._flat_candidate_ema_unavailable_state = first.next_state

    # Background fetch completes WARM1 while YOUNG is unchanged: still suppressed!
    second = event_emitters.plan_ema_unavailable_emission(
        bot,
        candidate_ema_unavailable_details=details,
        ema_unavailable_reasons={
            "cache_only_fetch_failed": ["YOUNG/USDT:USDT"],
            "never_fetched_cache_only": ["WARM2/USDT:USDT"],
        },
        flat_candidate_symbols=flat,
        now=110.0,
    )
    assert second.emit is False
    assert second.suppressed is True

    # Separate bot with ONLY debug-level never_fetched_cache_only emits no INFO recovery when it clears.
    debug_bot = StubBot()
    dbg1 = event_emitters.plan_ema_unavailable_emission(
        debug_bot,
        ema_unavailable_reasons={"never_fetched_cache_only": ["WARM1/USDT:USDT"]},
        flat_candidate_symbols=flat,
        now=100.0,
    )
    assert dbg1.emit is True
    assert dbg1.transition is None
    debug_bot._flat_candidate_ema_unavailable_state = dbg1.next_state

    dbg2 = event_emitters.plan_ema_unavailable_emission(
        debug_bot,
        ema_unavailable_reasons={"never_fetched_cache_only": ["WARM1/USDT:USDT"]},
        flat_candidate_symbols=flat,
        now=110.0,
    )
    assert dbg2.emit is False
    assert dbg2.suppressed is True
    debug_bot._flat_candidate_ema_unavailable_state = dbg2.next_state

    dbg3 = event_emitters.plan_ema_unavailable_emission(
        debug_bot,
        ema_unavailable_reasons={},
        flat_candidate_symbols=flat,
        now=120.0,
    )
    assert dbg3.emit is True
    assert dbg3.transition == "retired"
    assert dbg3.cleared_symbols == ()
    debug_bot._flat_candidate_ema_unavailable_state = dbg3.next_state

    dbg4 = event_emitters.plan_ema_unavailable_emission(
        debug_bot,
        ema_unavailable_reasons={},
        flat_candidate_symbols=flat,
        now=130.0,
    )
    assert dbg4.emit is False
    assert dbg3.suppressed is False


@pytest.mark.asyncio
async def test_flat_candidate_throttling_and_recovery_are_independent_of_managed_diagnostics(
    monkeypatch,
):
    import passivbot as pb_mod
    from live import event_emitters
    from live.event_bus import EventTypes, ListEventSink, LiveEventPipeline

    young = "YOUNG1/USDT:USDT"
    active_oo = "ACTIVE/USDT:USDT"
    symbols = [young, active_oo]
    failing_h1: set[str] = {young, active_oo}
    clock = {"now": 10_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        young,
        close_mode="value",
        projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
    )
    bot.PB_modes = {"long": {active_oo: "normal"}, "short": {}}
    mode_overrides = {"long": {}, "short": {}}
    bot.positions = {
        young: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
        active_oo: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
    }
    bot.open_orders = {
        young: [],
        active_oo: [{"id": "oo1", "position_side": "long", "reduce_only": False}],
    }
    now_ms = int(time.time() * 1000)
    bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)

    def strategy_params_with_h1(_pside, _symbol=None):
        params = _rust_strategy_params(
            log_range_ema_span_minutes=10.0,
            log_range_ema_span_1h_candles=3000.0,
        )
        params["entry"]["threshold_log_range_1h_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = strategy_params_with_h1

    async def get_ema_log_range(
        sym,
        span,
        tf=None,
        max_age_ms=60_000,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        if tf == "1h" and sym in failing_h1:
            return float("nan")
        return 0.01

    bot.cm.get_latest_ema_log_range = get_ema_log_range

    structured = ListEventSink()
    console = ListEventSink()
    text = ListEventSink()
    bot.exchange = "binance"
    bot.user = "test_user"
    bot.bot_id = "test_bot"
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_partitioned"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        monitor_sinks=[],
        console_sink=console,
        text_sink=text,
    )
    bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
    bot._emit_ema_unavailable_event = pb_mod.Passivbot._emit_ema_unavailable_event.__get__(
        bot, type(bot)
    )
    bot._current_live_event_cycle_id = pb_mod.Passivbot._current_live_event_cycle_id.__get__(
        bot, type(bot)
    )

    def ema_events(sink):
        return [e for e in sink.events if e.event_type == EventTypes.EMA_UNAVAILABLE]

    # Cycle 1: both flat and managed fail -> separate partitioned emissions (flat entered, then managed).
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, mode_overrides)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    cycle1 = ema_events(structured)
    assert len(cycle1) == 2
    assert cycle1[0].data["transition"] == "entered"
    assert cycle1[0].data["candidate_unavailable"]["sample"] == [young]
    assert cycle1[1].data["transition"] == "entered"
    assert cycle1[1].data["candidate_unavailable"]["sample"] == [active_oo]

    # Cycles 2 & 3 within 30m cooldown: managed repeats without re-emitting flat or resetting reminder timer.
    for elapsed in (10.0, 60.0):
        clock["now"] = 10_000.0 + elapsed
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, mode_overrides)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    all_events = ema_events(structured)
    assert len(all_events) == 4
    for ev in all_events[2:]:
        assert ev.data["candidate_unavailable"]["sample"] == [active_oo]
        assert young not in ev.data["candidate_unavailable"]["sample"]
        assert "transition" not in ev.data
    assert bot._flat_candidate_ema_unavailable_state["suppressed_cycles"] == 2
    assert bot._flat_candidate_ema_unavailable_state["last_emitted_at"] == 10_000.0

    # Managed debug-only optional drop also cannot reset flat cooldown or re-emit flat warning.
    direct_managed_opt = event_emitters.plan_ema_unavailable_emission(
        bot,
        optional_ema_drops={
            ("m1_volume", "stale_cache", "TimeoutError"): [(active_oo, 60.0)]
        },
        candidate_ema_unavailable_details={
            "cache_only_fetch_failed": [
                (young, "MissingRequiredEma", ("h1_log_range",), (3000.0,))
            ]
        },
        ema_unavailable_reasons={"cache_only_fetch_failed": [young]},
        flat_candidate_symbols={young},
        managed_symbols={active_oo},
        now=10_120.0,
    )
    assert direct_managed_opt.suppressed is True
    assert len(direct_managed_opt.emissions) == 1
    assert direct_managed_opt.emissions[0].is_flat_candidate is False
    assert direct_managed_opt.emissions[0].candidate_ema_unavailable_details == {}
    assert direct_managed_opt.next_state["suppressed_cycles"] == 3
    assert direct_managed_opt.next_state["last_emitted_at"] == 10_000.0

    # At reminder deadline while managed still fails: flat reminder fires with preserved suppressed_cycles.
    clock["now"] = 10_000.0 + event_emitters.FLAT_CANDIDATE_EMA_UNAVAILABLE_REMINDER_SECONDS
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, mode_overrides)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    after_reminder = ema_events(structured)
    assert len(after_reminder) == 6
    assert after_reminder[4].data["transition"] == "reminder"
    assert after_reminder[4].data["suppressed_cycles"] == 2
    assert after_reminder[4].data["candidate_unavailable"]["sample"] == [young]
    assert after_reminder[5].data["candidate_unavailable"]["sample"] == [active_oo]

    # Flat symbol recovers while managed failure persists -> INFO cleared emits alongside managed warning.
    clock["now"] += 15.0
    failing_h1.remove(young)
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, mode_overrides)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    after_recovery = ema_events(structured)
    assert len(after_recovery) == 8
    cleared_ev = after_recovery[6]
    managed_ev = after_recovery[7]
    assert cleared_ev.level == "info"
    assert cleared_ev.status == "recovered"
    assert cleared_ev.data["transition"] == "cleared"
    assert cleared_ev.data["cleared"]["sample"] == [young]
    assert cleared_ev.data["candidate_unavailable"]["count"] == 0
    assert managed_ev.level == "warning"
    assert managed_ev.status == "degraded"
    assert managed_ev.data["candidate_unavailable"]["sample"] == [active_oo]
    assert any(e.data.get("transition") == "cleared" for e in ema_events(console))
    assert any(e.data.get("transition") == "cleared" for e in ema_events(text))

    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_flat_candidate_stale_skip_never_fetched_does_not_emit_false_cleared_recovery(
    monkeypatch,
):
    import passivbot as pb_mod
    from live import event_emitters
    from live.event_bus import EventTypes, ListEventSink, LiveEventPipeline

    young = "YOUNG1/USDT:USDT"
    symbols = [young]
    failing_h1: set[str] = {young}
    staleness = {"ms": 0}
    clock = {"now": 20_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        young,
        close_mode="value",
        projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
    )
    bot.PB_modes = {"long": {}, "short": {}}
    bot.positions = {
        young: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
    }
    bot.open_orders = {young: []}
    now_ms = int(time.time() * 1000)
    bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: staleness["ms"]
    _enable_forager_required_ranking(bot)

    def strategy_params_with_h1(_pside, _symbol=None):
        params = _rust_strategy_params(
            log_range_ema_span_minutes=10.0,
            log_range_ema_span_1h_candles=3000.0,
        )
        params["entry"]["threshold_log_range_1h_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = strategy_params_with_h1

    async def get_ema_log_range(
        sym,
        span,
        tf=None,
        max_age_ms=60_000,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        if tf == "1h" and sym in failing_h1:
            return float("nan")
        return 0.01

    bot.cm.get_latest_ema_log_range = get_ema_log_range

    structured = ListEventSink()
    console = ListEventSink()
    text = ListEventSink()
    bot.exchange = "binance"
    bot.user = "test_user"
    bot.bot_id = "test_bot"
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_stale_skip"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        monitor_sinks=[],
        console_sink=console,
        text_sink=text,
    )
    bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
    bot._emit_ema_unavailable_event = pb_mod.Passivbot._emit_ema_unavailable_event.__get__(
        bot, type(bot)
    )
    bot._current_live_event_cycle_id = pb_mod.Passivbot._current_live_event_cycle_id.__get__(
        bot, type(bot)
    )

    def ema_events(sink):
        return [e for e in sink.events if e.event_type == EventTypes.EMA_UNAVAILABLE]

    # Cycle 1: required 1h EMA fails -> warning/degraded transition=entered.
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 1
    assert ema_events(structured)[-1].data["transition"] == "entered"
    assert len(ema_events(console)) == 1

    # Cycle 2: cache ages past secondary_max_age_ms -> classified as never_fetched_cache_only.
    # Must NOT emit INFO/recovered transition=cleared!
    clock["now"] += 30.0
    staleness["ms"] = 24 * 60 * 60 * 1000
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    for ev in ema_events(structured):
        assert ev.data.get("transition") != "cleared"
        assert ev.status != "recovered"
        cleared_sample = (ev.data.get("cleared") or {}).get("sample") or []
        unavail_sample = (ev.data.get("unavailable") or {}).get("sample") or []
        assert not (set(cleared_sample) & set(unavail_sample))
    assert len(ema_events(console)) == 1
    assert ema_events(structured)[-1].level == "debug"
    assert ema_events(structured)[-1].status == "degraded"

    # Cycle 3: cache refreshed, still failing same required 1h EMA within cooldown -> suppressed.
    clock["now"] += 30.0
    staleness["ms"] = 0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(ema_events(console)) == 1

    # Cycle 4: genuinely reevaluated and healthy -> NOW emits INFO/recovered transition=cleared.
    clock["now"] += 30.0
    failing_h1.clear()
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    cleared = ema_events(structured)[-1]
    assert cleared.level == "info"
    assert cleared.status == "recovered"
    assert cleared.data["transition"] == "cleared"
    assert cleared.data["cleared"]["sample"] == [young]
    assert cleared.data["unavailable"]["count"] == 0
    assert len(ema_events(console)) == 2

    # Out-of-scope removal (dropped from universe) does not claim recovery.
    out_bot = type("StubBot", (), {})()
    enter_plan = event_emitters.plan_ema_unavailable_emission(
        out_bot,
        candidate_ema_unavailable_details={
            "cache_only_fetch_failed": [
                (young, "MissingRequiredEma", ("h1_log_range",), (3000.0,))
            ]
        },
        ema_unavailable_reasons={"cache_only_fetch_failed": [young]},
        flat_candidate_symbols={young},
        now=100.0,
    )
    out_bot._flat_candidate_ema_unavailable_state = enter_plan.next_state
    dropped_plan = event_emitters.plan_ema_unavailable_emission(
        out_bot,
        flat_candidate_symbols=set(),
        now=110.0,
    )
    assert dropped_plan.emit is True
    assert dropped_plan.transition == "retired"
    assert dropped_plan.cleared_symbols == ()
    assert dropped_plan.cleared_symbols == ()

    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_flat_candidate_transition_retries_after_queue_rejection_and_deduplicates_console_sink_error(
    monkeypatch, caplog
):
    import passivbot as pb_mod
    from live import event_emitters
    from live.event_bus import EventTypes, ListEventSink, LiveEventPipeline

    young = "YOUNG1/USDT:USDT"
    symbols = [young]
    failing_h1: set[str] = {young}
    clock = {"now": 30_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        young,
        close_mode="value",
        projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
    )
    bot.PB_modes = {"long": {}, "short": {}}
    bot.positions = {
        young: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
    }
    bot.open_orders = {young: []}
    now_ms = int(time.time() * 1000)
    bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)

    def strategy_params_with_h1(_pside, _symbol=None):
        params = _rust_strategy_params(
            log_range_ema_span_minutes=10.0,
            log_range_ema_span_1h_candles=3000.0,
        )
        params["entry"]["threshold_log_range_1h_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = strategy_params_with_h1

    async def get_ema_log_range(
        sym,
        span,
        tf=None,
        max_age_ms=60_000,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        if tf == "1h" and sym in failing_h1:
            return float("nan")
        return 0.01

    bot.cm.get_latest_ema_log_range = get_ema_log_range

    structured = ListEventSink()

    class ToggleConsoleSink(ListEventSink):
        def __init__(self):
            super().__init__()
            self.fail = False

        def write(self, event):
            if self.fail:
                raise RuntimeError("console sink boom")
            super().write(event)

    console = ToggleConsoleSink()
    text = ListEventSink()
    bot.exchange = "binance"
    bot.user = "test_user"
    bot.bot_id = "test_bot"
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_queue_reject"
    pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        monitor_sinks=[],
        console_sink=console,
        text_sink=text,
    )
    bot._live_event_pipeline = pipeline
    bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
    bot._emit_ema_unavailable_event = pb_mod.Passivbot._emit_ema_unavailable_event.__get__(
        bot, type(bot)
    )
    bot._current_live_event_cycle_id = pb_mod.Passivbot._current_live_event_cycle_id.__get__(
        bot, type(bot)
    )

    real_emit = pipeline.emit
    reject_queue = {"enabled": True}

    def maybe_reject_emit(event, **kwargs):
        if (
            reject_queue["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and kwargs.get("require_enqueue")
        ):
            return None
        return real_emit(event, **kwargs)

    pipeline.emit = maybe_reject_emit

    def ema_events(sink):
        return [e for e in sink.events if e.event_type == EventTypes.EMA_UNAVAILABLE]

    # 1. Transient queue rejection on `entered`: state must NOT commit.
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 0
    assert getattr(bot, "_flat_candidate_ema_unavailable_state", None) is None

    # 2. Queue recovers 10s later: `entered` retries and commits immediately!
    reject_queue["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 1
    assert ema_events(structured)[-1].data["transition"] == "entered"

    # 3. Unchanged next cycle is now properly suppressed.
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 1

    # 4. Transient queue rejection on `cleared`: recovery must NOT be lost!
    reject_queue["enabled"] = True
    failing_h1.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 1
    assert bot._flat_candidate_ema_unavailable_state["candidate_symbols"] == (young,)

    # 5. Queue recovers 10s later while healthy: `cleared` retries and succeeds!
    reject_queue["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert len(ema_events(structured)) == 2
    assert ema_events(structured)[-1].data["transition"] == "cleared"
    assert ema_events(structured)[-1].data["cleared"]["sample"] == [young]

    # 6. Console sink error after queue admission: commits state (no duplicate structured event)
    #    while still emitting bounded legacy console fallback.
    failing_h1.add(young)
    console.fail = True
    clock["now"] += 10.0
    with caplog.at_level(logging.INFO):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 3
        assert ema_events(structured)[-1].data["transition"] == "entered"
        assert any(
            "required EMA unavailable summary" in rec.message for rec in caplog.records
        )

        # Next unchanged cycle does NOT duplicate the already-queued structured `entered`!
        clock["now"] += 10.0
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 3

        # Console sink error on `cleared`: commits state + logs bounded legacy clear fallback.
        caplog.clear()
        failing_h1.clear()
        clock["now"] += 10.0
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 4
        assert ema_events(structured)[-1].data["transition"] == "cleared"
        legacy_clears = [
            rec.message
            for rec in caplog.records
            if "[ema] unavailable cleared" in rec.message
        ]
        assert len(legacy_clears) == 1
        assert len(legacy_clears[0]) <= 188

        # Next healthy cycle does NOT duplicate `cleared`!
        clock["now"] += 10.0
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 4

    assert pipeline.close(timeout=2.0) is True


def test_legacy_ema_unavailable_cleared_console_fallback_respects_budget():
    import passivbot as pb_mod

    long_symbols = [f"{'VERYLONGCOINNAME' * 4}{i}/USDT:USDT" for i in range(15)]
    line = pb_mod.Passivbot._format_ema_unavailable_cleared_legacy_console(
        long_symbols,
        suppressed_cycles=999_999_999,
    )
    longest_prefix = "2026-07-15T23:45:40Z INFO     [hyperliquid] "
    assert line.startswith("[ema] unavailable cleared ")
    assert len(line) <= 188
    assert len(longest_prefix + line) <= 240


def test_flat_candidate_stale_skip_retained_when_sibling_fails_and_recovers():
    from live import event_emitters

    class StubBot:
        pass

    bot = StubBot()
    sym_a = "NEW1/USDT:USDT"
    sym_b = "NEW2/USDT:USDT"
    flat = {sym_a, sym_b}

    # T1: Both A and B fail required 1h EMA -> entered.
    p1 = event_emitters.plan_ema_unavailable_emission(
        bot,
        candidate_ema_unavailable_details={
            "cache_only_fetch_failed": [
                (sym_a, "MissingRequiredEma", ("h1_log_range",), (3452.0,)),
                (sym_b, "MissingRequiredEma", ("h1_log_range",), (3452.0,)),
            ]
        },
        ema_unavailable_reasons={"cache_only_fetch_failed": [sym_a, sym_b]},
        flat_candidate_symbols=flat,
        evaluated_symbols=set(),
        now=100.0,
    )
    assert p1.transition == "entered"
    bot._flat_candidate_ema_unavailable_state = p1.next_state

    # T2: A ages into never_fetched_cache_only while B still fails -> changed (B warning),
    # but A must stay in outstanding_symbols.
    p2 = event_emitters.plan_ema_unavailable_emission(
        bot,
        candidate_ema_unavailable_details={
            "cache_only_fetch_failed": [
                (sym_b, "MissingRequiredEma", ("h1_log_range",), (3452.0,)),
            ]
        },
        ema_unavailable_reasons={
            "cache_only_fetch_failed": [sym_b],
            "never_fetched_cache_only": [sym_a],
        },
        flat_candidate_symbols=flat,
        evaluated_symbols=set(),
        now=130.0,
    )
    assert p2.transition == "changed"
    bot._flat_candidate_ema_unavailable_state = p2.next_state

    # T3: B recovers (evaluated healthy), while A is STILL stale-skipped -> must NOT emit cleared!
    p3 = event_emitters.plan_ema_unavailable_emission(
        bot,
        candidate_ema_unavailable_details={},
        ema_unavailable_reasons={"never_fetched_cache_only": [sym_a]},
        flat_candidate_symbols=flat,
        evaluated_symbols={sym_b},
        now=160.0,
    )
    assert p3.transition != "cleared"
    assert all(item.transition != "cleared" for item in p3.emissions)
    bot._flat_candidate_ema_unavailable_state = p3.next_state

    # T4: A is finally reevaluated healthy -> NOW episode clears with both A and B.
    p4 = event_emitters.plan_ema_unavailable_emission(
        bot,
        candidate_ema_unavailable_details={},
        ema_unavailable_reasons={},
        flat_candidate_symbols=flat,
        evaluated_symbols={sym_a, sym_b},
        now=190.0,
    )
    assert p4.emit is True
    assert p4.transition == "cleared"
    assert p4.cleared_symbols == (sym_a, sym_b)


def test_flat_candidate_promoted_to_managed_emits_retired_without_recovery():
    from live import event_emitters

    class StubBot:
        pass

    bot = StubBot()
    sym = "PROMO/USDT:USDT"

    p1 = event_emitters.plan_ema_unavailable_emission(
        bot,
        candidate_ema_unavailable_details={
            "cache_only_fetch_failed": [
                (sym, "MissingRequiredEma", ("h1_log_range",), (3452.0,)),
            ]
        },
        ema_unavailable_reasons={"cache_only_fetch_failed": [sym]},
        flat_candidate_symbols={sym},
        managed_symbols=set(),
        evaluated_symbols=set(),
        now=100.0,
    )
    assert p1.transition == "entered"
    bot._flat_candidate_ema_unavailable_state = p1.next_state

    # Next cycle: sym acquires an open order -> managed, still failing the same EMA.
    p2 = event_emitters.plan_ema_unavailable_emission(
        bot,
        candidate_ema_unavailable_details={
            "flat_active_required_ema_unavailable": [
                (sym, "MissingRequiredEma", ("h1_log_range",), (3452.0,)),
            ]
        },
        ema_unavailable_reasons={"flat_active_required_ema_unavailable": [sym]},
        flat_candidate_symbols=set(),
        managed_symbols={sym},
        evaluated_symbols=set(),
        now=130.0,
    )
    assert p2.transition == "retired"
    assert [
        (item.is_flat_candidate, item.transition) for item in p2.emissions
    ] == [(False, None), (True, "retired")]
    assert p2.cleared_symbols == ()

    # Two failing flat candidates: A recovers, then remaining failing B is promoted -> retired (not cleared).
    bot2 = StubBot()
    sym_a, sym_b = "RECA/USDT:USDT", "PROMB/USDT:USDT"
    s1 = event_emitters.plan_ema_unavailable_emission(
        bot2,
        candidate_ema_unavailable_details={
            "cache_only_fetch_failed": [
                (sym_a, "MissingRequiredEma", ("h1_log_range",), (3452.0,)),
                (sym_b, "MissingRequiredEma", ("h1_log_range",), (3452.0,)),
            ]
        },
        ema_unavailable_reasons={"cache_only_fetch_failed": [sym_a, sym_b]},
        flat_candidate_symbols={sym_a, sym_b},
        evaluated_symbols=set(),
        now=100.0,
    )
    bot2._flat_candidate_ema_unavailable_state = s1.next_state

    s2 = event_emitters.plan_ema_unavailable_emission(
        bot2,
        candidate_ema_unavailable_details={
            "cache_only_fetch_failed": [
                (sym_b, "MissingRequiredEma", ("h1_log_range",), (3452.0,)),
            ]
        },
        ema_unavailable_reasons={"cache_only_fetch_failed": [sym_b]},
        flat_candidate_symbols={sym_a, sym_b},
        evaluated_symbols={sym_a},
        now=130.0,
    )
    assert s2.transition == "changed"
    bot2._flat_candidate_ema_unavailable_state = s2.next_state

    s3 = event_emitters.plan_ema_unavailable_emission(
        bot2,
        candidate_ema_unavailable_details={
            "flat_active_required_ema_unavailable": [
                (sym_b, "MissingRequiredEma", ("h1_log_range",), (3452.0,)),
            ]
        },
        ema_unavailable_reasons={"flat_active_required_ema_unavailable": [sym_b]},
        flat_candidate_symbols={sym_a},
        managed_symbols={sym_b},
        evaluated_symbols={sym_a},
        now=160.0,
    )
    assert s3.transition == "retired"
    assert s3.cleared_symbols == ()


@pytest.mark.asyncio
async def test_healthy_preparation_retires_held_post_prep_warning_in_both_reports(
    monkeypatch, tmp_path
):
    import json
    import passivbot as pb_mod
    from live import event_emitters
    from live.event_bus import EventTypes, LiveEventPipeline
    from live.performance_report import build_live_performance_report
    from live.smoke_report import build_live_smoke_report

    clock = {"now": 1_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    held_sym = "ETH/USDT:USDT"
    flat_sym = "SOL/USDT:USDT"
    symbols = [held_sym, flat_sym]
    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        held_sym,
        close_mode="value",
        projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
    )
    bot.PB_modes = {"long": {}, "short": {}}
    bot.positions = {
        held_sym: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
        flat_sym: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
    }
    bot.open_orders = {held_sym: [], flat_sym: []}
    bot.active_symbols = [held_sym]
    bot.exchange = "bybit"
    bot.user = "bot_a"
    bot.bot_id = "bybit_bot_a"
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_held_post_prep_retire"
    now_ms = int(time.time() * 1000)
    bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)

    def strategy_params_with_h1(_pside, _symbol=None):
        params = _rust_strategy_params(
            log_range_ema_span_minutes=10.0,
            log_range_ema_span_1h_candles=3000.0,
        )
        params["entry"]["threshold_log_range_1h_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = strategy_params_with_h1

    failing_h1 = {flat_sym}

    async def get_ema_log_range(
        sym,
        span,
        tf=None,
        max_age_ms=60_000,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        del span, max_age_ms, allow_remote_fetch, allow_provisional_internal_gaps
        if tf == "1h" and sym in failing_h1:
            return float("nan")
        return 0.01

    bot.cm.get_latest_ema_log_range = get_ema_log_range

    class _CollectingSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    structured = _CollectingSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        monitor_sinks=[],
        console_sink=_CollectingSink(),
        text_sink=_CollectingSink(),
    )
    bot._live_event_pipeline = pipeline
    bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
    bot._emit_ema_unavailable_event = (
        pb_mod.Passivbot._emit_ema_unavailable_event.__get__(bot, type(bot))
    )
    bot._current_live_event_cycle_id = (
        pb_mod.Passivbot._current_live_event_cycle_id.__get__(bot, type(bot))
    )

    real_emit = pipeline.emit
    reject_queue = {"enabled": False}

    def maybe_reject_emit(event, **kwargs):
        if (
            reject_queue["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and kwargs.get("require_enqueue")
        ):
            return None
        return real_emit(event, **kwargs)

    pipeline.emit = maybe_reject_emit

    def ema_events():
        return [e for e in structured.events if e.event_type == EventTypes.EMA_UNAVAILABLE]

    # 1. Cycle 1: flat SOL degrades (`entered`), then ETH opens after preparation (`held_post_prep`).
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    emitted_post_prep = pb_mod.Passivbot._emit_ema_unavailable_event(
        bot,
        candidate_ema_unavailable_details={
            "position_opened_after_preparation": [
                (held_sym, "position_opened_after_preparation", (), ())
            ]
        },
        ema_unavailable_reasons={"position_opened_after_preparation": [held_sym]},
        action="scope_consumers_in_rust",
        scope="held_post_prep",
    )
    assert emitted_post_prep is True
    bot._held_post_prep_ema_unavailable_symbols = {held_sym}
    assert pipeline.flush(timeout=2.0) is True
    assert len(ema_events()) == 2

    # 2a. Aborted preparation (RMS read raises or is cancelled) must NOT retire held_post_prep.
    from live import rms_directionality

    failing_h1.clear()
    rms_mode = {"action": "raise"}
    monkeypatch.setattr(
        rms_directionality, "scoring_enabled", lambda *_a, **_kw: True
    )
    monkeypatch.setattr(
        rms_directionality, "adverse_enabled", lambda *_a, **_kw: False
    )

    async def fake_rms_read_required(*_a, **_kw):
        if rms_mode["action"] == "raise":
            raise RuntimeError("rms read boom")
        if rms_mode["action"] == "cancel":
            raise asyncio.CancelledError()
        return {}, {}, set()

    monkeypatch.setattr(
        rms_directionality, "read_required", fake_rms_read_required
    )
    bot.approved_coins_minus_ignored_coins = {"long": list(symbols), "short": []}
    bot.is_pside_enabled = lambda side: side == "long"
    orig_bot_value = bot.bot_value

    def bot_value_with_rms(pside, key):
        if key == "rms_directionality_ema_span_minutes":
            return 60.0
        return orig_bot_value(pside, key)

    bot.bot_value = bot_value_with_rms

    clock["now"] += 10.0
    with pytest.raises(RuntimeError, match="rms read boom"):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert bot._held_post_prep_ema_unavailable_symbols == {held_sym}
    assert not any(
        ev.data.get("scope") == "held_post_prep" and ev.data.get("transition") == "retired"
        for ev in ema_events()
    )

    rms_mode["action"] = "cancel"
    clock["now"] += 10.0
    with pytest.raises(asyncio.CancelledError):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert bot._held_post_prep_ema_unavailable_symbols == {held_sym}
    assert not any(
        ev.data.get("scope") == "held_post_prep" and ev.data.get("transition") == "retired"
        for ev in ema_events()
    )

    # Restore healthy RMS read and record a managed optional EMA drop before completion.
    rms_mode["action"] = "ok"
    emitted_opt = pb_mod.Passivbot._emit_ema_unavailable_event(
        bot,
        optional_ema_drops={
            ("m1_volume", "cache_only_never_fetched", "MissingOptionalEma"): [
                (held_sym, 60.0)
            ]
        },
        scope="managed",
    )
    assert emitted_opt is True
    assert pipeline.flush(timeout=2.0) is True

    # 2b. Cycle with transient queue rejection: held_post_prep active set clears on completion,
    #     while published set stays pending until retirement is admitted.
    reject_queue["enabled"] = True
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert bot._held_post_prep_ema_unavailable_symbols == set()
    assert bot._held_post_prep_ema_unavailable_published == {held_sym}
    assert not any(
        ev.data.get("scope") == "held_post_prep" and ev.data.get("transition") == "retired"
        for ev in ema_events()
    )

    # 3. Next completed healthy cycle with queue open: held_post_prep retires!
    reject_queue["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    retired_events = [
        ev
        for ev in ema_events()
        if ev.data.get("scope") == "held_post_prep" and ev.data.get("transition") == "retired"
    ]
    assert len(retired_events) == 1
    assert retired_events[0].level == "debug"
    assert retired_events[0].status == "skipped"
    assert bot._held_post_prep_ema_unavailable_symbols == set()
    assert bot._held_post_prep_ema_unavailable_published == set()

    # 4. Subsequent healthy cycle: no duplicate retirement event.
    count_before = len(ema_events())
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert len(ema_events()) == count_before
    assert pipeline.close(timeout=2.0) is True

    # 5. Replay the real emitted records through both smoke and performance reports.
    monitor_root = tmp_path / "monitor"
    events_dir = monitor_root / "bybit" / "bot_a" / "events"
    events_dir.mkdir(parents=True)
    ndjson_path = events_dir / "current.ndjson"
    with ndjson_path.open("w", encoding="utf-8") as fh:
        for idx, ev in enumerate(ema_events(), start=1):
            row = {
                "ts": 1_700_000_000_000 + idx * 1_000,
                "seq": idx,
                "kind": ev.event_type,
                "tags": list(ev.tags),
                "exchange": "bybit",
                "user": "bot_a",
                "payload": {"_live_event": ev.to_dict()},
            }
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    smoke = build_live_smoke_report(monitor_root, logs_root=None)
    ema_smoke = smoke["ema_readiness_health"]
    assert ema_smoke["total"] == 3
    assert ema_smoke["latest_candidate_unavailable_total"] == 0
    assert ema_smoke["latest_unavailable_total"] == 0
    assert ema_smoke["recovered_total"] == 1

    perf = build_live_performance_report(monitor_root)
    ema_perf = perf["forager_ema_readiness"]["groups"][0]["ema_unavailable"]
    assert ema_perf["events"] == 3
    assert ema_perf["optional_drop_count"] == 1
    assert ema_perf["recovered_events"] == 1
    assert ema_perf["recovered"] is True
    assert ema_perf["candidate_reasons"]["position_opened_after_preparation"] == 1


@pytest.mark.asyncio
async def test_held_unready_stays_active_and_managed_retires_on_healthy_completion(
    monkeypatch, tmp_path
):
    import json
    import passivbot as pb_mod
    from live import event_emitters, rms_directionality
    from live.event_bus import EventTypes, LiveEventPipeline
    from live.performance_report import build_live_performance_report
    from live.smoke_report import build_live_smoke_report

    clock = {"now": 2_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    held_sym = "ETH/USDT:USDT"
    managed_sym = "BTC/USDT:USDT"
    flat_sym = "SOL/USDT:USDT"
    symbols = [held_sym, managed_sym, flat_sym]
    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        held_sym,
        close_mode="value",
        projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
    )
    bot.PB_modes = {"long": {}, "short": {}}
    bot.positions = {
        held_sym: {"long": {"size": 1.0, "price": 100.0}, "short": {"size": 0.0, "price": 0.0}},
        managed_sym: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
        flat_sym: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
    }
    bot.open_orders = {
        held_sym: [],
        managed_sym: [
            {
                "id": "ord_btc_1",
                "symbol": managed_sym,
                "position_side": "long",
                "side": "buy",
                "qty": 0.1,
                "price": 100.0,
                "reduce_only": False,
            }
        ],
        flat_sym: [],
    }
    bot.active_symbols = [held_sym, managed_sym]
    bot.has_position = pb_mod.Passivbot.has_position.__get__(bot, type(bot))
    bot.approved_coins_minus_ignored_coins = {"long": list(symbols), "short": []}
    bot.is_pside_enabled = lambda side: side == "long"
    bot.exchange = "bybit"
    bot.user = "bot_b"
    bot.bot_id = "bybit_bot_b"
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_r8"
    now_ms = int(time.time() * 1000)
    bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)

    orig_bot_value = bot.bot_value

    def bot_value_with_rms(pside, key):
        if key == "rms_directionality_ema_span_minutes":
            return 60.0
        return orig_bot_value(pside, key)

    bot.bot_value = bot_value_with_rms

    def strategy_params_with_h1(_pside, _symbol=None):
        params = _rust_strategy_params(
            log_range_ema_span_minutes=10.0,
            log_range_ema_span_1h_candles=3000.0,
        )
        params["entry"]["threshold_log_range_1h_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = strategy_params_with_h1

    failing_h1 = {held_sym, managed_sym, flat_sym}

    async def get_ema_log_range(
        sym,
        span,
        tf=None,
        max_age_ms=60_000,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        del span, max_age_ms, allow_remote_fetch, allow_provisional_internal_gaps
        if tf == "1h" and sym in failing_h1:
            return float("nan")
        return 0.01

    bot.cm.get_latest_ema_log_range = get_ema_log_range

    rms_mode = {"action": "ok"}
    monkeypatch.setattr(rms_directionality, "scoring_enabled", lambda *_a, **_kw: True)
    monkeypatch.setattr(rms_directionality, "adverse_enabled", lambda *_a, **_kw: False)

    async def fake_rms_read_required(*_a, **_kw):
        if rms_mode["action"] == "raise":
            raise RuntimeError("rms boom")
        return {}, {}, set()

    monkeypatch.setattr(rms_directionality, "read_required", fake_rms_read_required)

    class _CollectingSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    structured = _CollectingSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        monitor_sinks=[],
        console_sink=_CollectingSink(),
        text_sink=_CollectingSink(),
    )
    bot._live_event_pipeline = pipeline
    bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
    bot._emit_ema_unavailable_event = (
        pb_mod.Passivbot._emit_ema_unavailable_event.__get__(bot, type(bot))
    )
    bot._current_live_event_cycle_id = (
        pb_mod.Passivbot._current_live_event_cycle_id.__get__(bot, type(bot))
    )
    real_emit = pipeline.emit
    reject_queue = {"enabled": False}

    def maybe_reject_emit(event, **kwargs):
        if (
            reject_queue["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and kwargs.get("require_enqueue")
        ):
            return None
        return real_emit(event, **kwargs)

    pipeline.emit = maybe_reject_emit

    def ema_events():
        return [e for e in structured.events if e.event_type == EventTypes.EMA_UNAVAILABLE]

    def replay(subdir: str):
        monitor_root = tmp_path / subdir
        events_dir = monitor_root / "bybit" / "bot_b" / "events"
        events_dir.mkdir(parents=True, exist_ok=True)
        with (events_dir / "current.ndjson").open("w", encoding="utf-8") as fh:
            for idx, ev in enumerate(ema_events(), start=1):
                fh.write(
                    json.dumps(
                        {
                            "ts": 1_700_000_000_000 + idx * 1_000,
                            "seq": idx,
                            "kind": ev.event_type,
                            "tags": list(ev.tags),
                            "exchange": "bybit",
                            "user": "bot_b",
                            "payload": {"_live_event": ev.to_dict()},
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        return (
            build_live_smoke_report(monitor_root, logs_root=None)["ema_readiness_health"],
            build_live_performance_report(monitor_root)["forager_ema_readiness"]["groups"][0][
                "ema_unavailable"
            ],
        )

    # 1. Cycle 1: flat SOL + managed BTC + held ETH fail 1h EMA; held ETH also got a held_post_prep warning.
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pb_mod.Passivbot._emit_ema_unavailable_event(
        bot,
        candidate_ema_unavailable_details={
            "position_opened_after_preparation": [
                (held_sym, "position_opened_after_preparation", (), ())
            ]
        },
        ema_unavailable_reasons={"position_opened_after_preparation": [held_sym]},
        action="scope_consumers_in_rust",
        scope="held_post_prep",
    ) is True
    bot._held_post_prep_ema_unavailable_symbols = {held_sym}
    assert pipeline.flush(timeout=2.0) is True
    assert bot._managed_ema_unavailable_symbols == {managed_sym, held_sym}

    # 2. Managed warning followed by RMS exception must NOT retire held_post_prep prematurely.
    rms_mode["action"] = "raise"
    clock["now"] += 10.0
    with pytest.raises(RuntimeError, match="rms boom"):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert bot._held_post_prep_ema_unavailable_symbols == {held_sym}
    smoke_abort, perf_abort = replay("mon_abort")
    assert smoke_abort["latest_candidate_unavailable_total"] == 4
    assert perf_abort.get("recovered") is None

    # 3. Restore RMS, flat SOL and managed BTC recover, while held ETH STILL lacks 1h EMA.
    #    Managed owns held ETH (required_missing), held_post_prep cleanly retires (no double-count),
    #    and flat SOL clears while aggregate recovered stays False!
    rms_mode["action"] = "ok"
    failing_h1.discard(flat_sym)
    failing_h1.discard(managed_sym)
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert held_sym in bot._orchestrator_allow_missing_strategy_inputs_symbols
    assert bot._managed_ema_unavailable_symbols == {held_sym}
    assert bot._held_post_prep_ema_unavailable_symbols == set()
    smoke_mid, perf_mid = replay("mon_mid")
    assert smoke_mid["latest_candidate_unavailable_total"] == 1
    assert smoke_mid["latest_unavailable_total"] == 1
    assert perf_mid["recovered_events"] == 1
    assert perf_mid.get("recovered") is None

    # 4. Held ETH's 1h EMA finally recovers; queue rejects managed retirement first, then admits on retry.
    failing_h1.clear()
    reject_queue["enabled"] = True
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert bot._managed_ema_unavailable_symbols == set()
    assert bot._managed_ema_unavailable_published == {held_sym}

    reject_queue["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert pipeline.flush(timeout=2.0) is True
    assert bot._managed_ema_unavailable_symbols == set()
    assert bot._managed_ema_unavailable_published == set()
    assert pipeline.close(timeout=2.0) is True

    smoke_final, perf_final = replay("mon_final")
    assert smoke_final["latest_candidate_unavailable_total"] == 0
    assert smoke_final["latest_unavailable_total"] == 0
    assert smoke_final["recovered_total"] == 1
    assert perf_final["recovered_events"] == 1
    assert perf_final["recovered"] is True


@pytest.mark.asyncio
async def test_staggered_partial_recovery_refreshes_remaining_symbols_in_both_scopes(
    monkeypatch, tmp_path
):
    import json
    import passivbot as pb_mod
    from live import event_emitters
    from live.event_bus import EventTypes, LiveEventPipeline
    from live.performance_report import build_live_performance_report
    from live.smoke_report import build_live_smoke_report

    clock = {"now": 3_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    eth = "ETH/USDT:USDT"
    btc = "BTC/USDT:USDT"
    symbols = [eth, btc]
    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5

    def make_bot(user_name: str):
        bot = _BundleReproBot(
            eth,
            close_mode="value",
            projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
        )
        bot.PB_modes = {"long": {}, "short": {}}
        bot.positions = {
            eth: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
            btc: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
        }
        bot.open_orders = {eth: [], btc: []}
        bot.active_symbols = [eth, btc]
        bot.has_position = pb_mod.Passivbot.has_position.__get__(bot, type(bot))
        bot.exchange = "bybit"
        bot.user = user_name
        bot.bot_id = f"bybit_{user_name}"
        bot.live_event_console_enabled = True
        bot._live_event_current_cycle_id = f"cy_{user_name}"
        now_ms = int(time.time() * 1000)
        bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
        bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
        bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
        _enable_forager_required_ranking(bot)

        def strategy_params_with_h1(_pside, _symbol=None):
            params = _rust_strategy_params(
                log_range_ema_span_minutes=10.0,
                log_range_ema_span_1h_candles=3000.0,
            )
            params["entry"]["threshold_log_range_1h_slope"] = 1.0
            return params

        bot._strategy_params_to_rust_dict = strategy_params_with_h1

        class _CollectingSink:
            def __init__(self):
                self.events = []

            def write(self, event):
                self.events.append(event)

        structured = _CollectingSink()
        pipeline = LiveEventPipeline(
            structured_sinks=[structured],
            monitor_sinks=[],
            console_sink=_CollectingSink(),
            text_sink=_CollectingSink(),
        )
        bot._live_event_pipeline = pipeline
        bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
        bot._emit_ema_unavailable_event = (
            pb_mod.Passivbot._emit_ema_unavailable_event.__get__(bot, type(bot))
        )
        bot._current_live_event_cycle_id = (
            pb_mod.Passivbot._current_live_event_cycle_id.__get__(bot, type(bot))
        )
        real_emit = pipeline.emit
        reject = {"enabled": False}

        def maybe_reject(event, **kwargs):
            if (
                reject["enabled"]
                and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
                and kwargs.get("require_enqueue")
            ):
                return None
            return real_emit(event, **kwargs)

        pipeline.emit = maybe_reject
        return bot, pipeline, structured, reject

    def replay(subdir: str, user_name: str, events):
        monitor_root = tmp_path / subdir
        events_dir = monitor_root / "bybit" / user_name / "events"
        events_dir.mkdir(parents=True, exist_ok=True)
        with (events_dir / "current.ndjson").open("w", encoding="utf-8") as fh:
            for idx, ev in enumerate(events, start=1):
                fh.write(
                    json.dumps(
                        {
                            "ts": 1_700_000_000_000 + idx * 1_000,
                            "seq": idx,
                            "kind": ev.event_type,
                            "tags": list(ev.tags),
                            "exchange": "bybit",
                            "user": user_name,
                            "payload": {"_live_event": ev.to_dict()},
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        return (
            build_live_smoke_report(monitor_root, logs_root=None)["ema_readiness_health"],
            build_live_performance_report(monitor_root)["forager_ema_readiness"]["groups"][0][
                "ema_unavailable"
            ],
        )

    # --- Replay A: held_post_prep staggered openings and partial recovery ---
    bot_h, pipe_h, struct_h, reject_h = make_bot("bot_h")
    failing_h = {eth, btc}

    async def get_lr_h(sym, span, tf=None, **_kw):
        del span
        return float("nan") if (tf == "1h" and sym in failing_h) else 0.01

    bot_h.cm.get_latest_ema_log_range = get_lr_h
    bot_h.positions[eth]["long"]["size"] = 1.0
    # ETH opens post-prep (initial held_post_prep warning)
    assert pb_mod.Passivbot._emit_ema_unavailable_event(
        bot_h,
        candidate_ema_unavailable_details={
            "position_opened_after_preparation": [
                (eth, "position_opened_after_preparation", (), ())
            ]
        },
        ema_unavailable_reasons={"position_opened_after_preparation": [eth]},
        action="scope_consumers_in_rust",
        scope="held_post_prep",
    ) is True
    bot_h._held_post_prep_ema_unavailable_symbols = {eth}
    bot_h._held_post_prep_ema_unavailable_published = {eth}

    # BTC also opens post-prep while ETH is still unready: snapshot carries [BTC, ETH].
    bot_h.positions[btc]["long"]["size"] = 1.0
    combined_h = sorted({eth, btc})
    assert pb_mod.Passivbot._emit_ema_unavailable_event(
        bot_h,
        candidate_ema_unavailable_details={
            "position_opened_after_preparation": [
                (s, "position_opened_after_preparation", (), ()) for s in combined_h
            ]
        },
        ema_unavailable_reasons={"position_opened_after_preparation": combined_h},
        action="scope_consumers_in_rust",
        scope="held_post_prep",
    ) is True
    bot_h._held_post_prep_ema_unavailable_symbols = {eth, btc}
    bot_h._held_post_prep_ema_unavailable_published = {eth, btc}
    assert pipe_h.flush(timeout=2.0) is True

    # BTC recovers while ETH stays unready; queue rejects first (keeping held_post_prep),
    # then queue admits managed [ETH] and cleanly retires held_post_prep (no double-count).
    failing_h.discard(btc)
    reject_h["enabled"] = True
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_h, symbols, bot_h.PB_modes)
    assert pipe_h.flush(timeout=2.0) is True
    assert bot_h._held_post_prep_ema_unavailable_symbols == {eth}
    assert bot_h._held_post_prep_ema_unavailable_published == {eth, btc}

    reject_h["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_h, symbols, bot_h.PB_modes)
    assert pipe_h.flush(timeout=2.0) is True
    assert bot_h._managed_ema_unavailable_symbols == {eth}
    assert bot_h._managed_ema_unavailable_published == {eth}
    assert bot_h._held_post_prep_ema_unavailable_symbols == set()
    assert bot_h._held_post_prep_ema_unavailable_published == set()

    ema_h = [e for e in struct_h.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke_h, perf_h = replay("mon_stagger_h", "bot_h", ema_h)
    assert smoke_h["latest_candidate_unavailable_total"] == 1
    assert smoke_h["latest_candidate_reason_symbols"] == {
        "required_missing": {"count": 1, "sample": [eth], "truncated": 0}
    }
    assert perf_h["latest"]["data"]["candidate_unavailable"] == [eth]

    # Final recovery of ETH retires managed.
    failing_h.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_h, symbols, bot_h.PB_modes)
    assert pipe_h.flush(timeout=2.0) is True
    assert bot_h._managed_ema_unavailable_symbols == set()
    assert bot_h._managed_ema_unavailable_published == set()
    assert bot_h._held_post_prep_ema_unavailable_symbols == set()
    assert bot_h._held_post_prep_ema_unavailable_published == set()
    assert pipe_h.close(timeout=2.0) is True
    ema_h_done = [e for e in struct_h.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke_h_done, _ = replay("mon_stagger_h_done", "bot_h", ema_h_done)
    assert smoke_h_done["latest_candidate_unavailable_total"] == 0

    # --- Replay B: managed ETH fills & stays unready, BTC warns then recovers ---
    bot_m, pipe_m, struct_m, reject_m = make_bot("bot_m")
    failing_m = {eth}

    async def get_lr_m(sym, span, tf=None, **_kw):
        del span
        return float("nan") if (tf == "1h" and sym in failing_m) else 0.01

    bot_m.cm.get_latest_ema_log_range = get_lr_m
    bot_m.open_orders[eth] = [
        {
            "id": "ord_eth_1",
            "symbol": eth,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    # Cycle 1: ETH flat with resting open order warns in managed.
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_m, symbols, bot_m.PB_modes)
    assert pipe_m.flush(timeout=2.0) is True
    assert bot_m._managed_ema_unavailable_symbols == {eth}
    assert bot_m._managed_ema_unavailable_published == {eth}

    # Cycle 2: ETH fills into held position (stays unready); BTC has resting order & fails 1h EMA.
    bot_m.open_orders[eth] = []
    bot_m.positions[eth]["long"]["size"] = 1.0
    bot_m.open_orders[btc] = [
        {
            "id": "ord_btc_1",
            "symbol": btc,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    failing_m.add(btc)
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_m, symbols, bot_m.PB_modes)
    assert pipe_m.flush(timeout=2.0) is True
    assert bot_m._managed_ema_unavailable_symbols == {eth, btc}
    assert bot_m._managed_ema_unavailable_published == {eth, btc}

    # Cycle 3: BTC recovers while held ETH stays unready; queue rejects first, then admits [ETH].
    failing_m.discard(btc)
    reject_m["enabled"] = True
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_m, symbols, bot_m.PB_modes)
    assert pipe_m.flush(timeout=2.0) is True
    assert bot_m._managed_ema_unavailable_symbols == {eth}
    assert bot_m._managed_ema_unavailable_published == {eth, btc}

    reject_m["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_m, symbols, bot_m.PB_modes)
    assert pipe_m.flush(timeout=2.0) is True
    assert bot_m._managed_ema_unavailable_symbols == {eth}
    assert bot_m._managed_ema_unavailable_published == {eth}

    ema_m = [e for e in struct_m.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke_m, perf_m = replay("mon_stagger_m", "bot_m", ema_m)
    assert smoke_m["latest_candidate_unavailable_total"] == 1
    assert smoke_m["latest_candidate_reason_symbols"] == {
        "required_missing": {"count": 1, "sample": [eth], "truncated": 0}
    }
    assert perf_m["latest"]["data"]["candidate_unavailable"] == [eth]

    # Cycle 4: ETH finally recovers -> managed retires.
    failing_m.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_m, symbols, bot_m.PB_modes)
    assert pipe_m.flush(timeout=2.0) is True
    assert bot_m._managed_ema_unavailable_symbols == set()
    assert bot_m._managed_ema_unavailable_published == set()
    assert pipe_m.close(timeout=2.0) is True
    ema_m_done = [e for e in struct_m.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke_m_done, _ = replay("mon_stagger_m_done", "bot_m", ema_m_done)
    assert smoke_m_done["latest_candidate_unavailable_total"] == 0


@pytest.mark.asyncio
async def test_rejected_held_retire_does_not_revive_on_later_fill_and_managed_to_flat_retires(
    monkeypatch, tmp_path
):
    import json
    from types import SimpleNamespace
    import passivbot as pb_mod
    from live import event_emitters, hsl_live
    from live.event_bus import EventTypes, LiveEventPipeline
    from live.performance_report import build_live_performance_report
    from live.smoke_report import build_live_smoke_report

    clock = {"now": 4_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    eth = "ETH/USDT:USDT"
    btc = "BTC/USDT:USDT"
    symbols = [eth, btc]
    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5

    class _StopAfterHeldPostPrep(RuntimeError):
        pass

    class _StubHsl:
        def capture(self, *_a, **_kw):
            raise _StopAfterHeldPostPrep()

    def make_bot(user_name: str):
        bot = _BundleReproBot(
            eth,
            close_mode="value",
            projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
        )
        bot.PB_modes = {"long": {}, "short": {}}
        bot.positions = {
            eth: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
            btc: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
        }
        bot.open_orders = {eth: [], btc: []}
        bot.active_symbols = []
        bot.has_position = pb_mod.Passivbot.has_position.__get__(bot, type(bot))
        bot.exchange = "bybit"
        bot.user = user_name
        bot.bot_id = f"bybit_{user_name}"
        bot.live_event_console_enabled = True
        bot._live_event_current_cycle_id = f"cy_{user_name}"
        now_ms = int(time.time() * 1000)
        bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
        bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
        bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
        _enable_forager_required_ranking(bot)

        def strategy_params_with_h1(_pside, _symbol=None):
            params = _rust_strategy_params(
                log_range_ema_span_minutes=10.0,
                log_range_ema_span_1h_candles=3000.0,
            )
            params["entry"]["threshold_log_range_1h_slope"] = 1.0
            return params

        bot._strategy_params_to_rust_dict = strategy_params_with_h1

        class _CollectingSink:
            def __init__(self):
                self.events = []

            def write(self, event):
                self.events.append(event)

        structured = _CollectingSink()
        pipeline = LiveEventPipeline(
            structured_sinks=[structured],
            monitor_sinks=[],
            console_sink=_CollectingSink(),
            text_sink=_CollectingSink(),
        )
        bot._live_event_pipeline = pipeline
        bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
        bot._emit_ema_unavailable_event = (
            pb_mod.Passivbot._emit_ema_unavailable_event.__get__(bot, type(bot))
        )
        bot._current_live_event_cycle_id = (
            pb_mod.Passivbot._current_live_event_cycle_id.__get__(bot, type(bot))
        )
        real_emit = pipeline.emit
        reject = {"enabled": False}

        def maybe_reject(event, **kwargs):
            if (
                reject["enabled"]
                and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
                and kwargs.get("require_enqueue")
            ):
                return None
            return real_emit(event, **kwargs)

        pipeline.emit = maybe_reject
        return bot, pipeline, structured, reject

    def replay(subdir: str, user_name: str, events):
        monitor_root = tmp_path / subdir
        events_dir = monitor_root / "bybit" / user_name / "events"
        events_dir.mkdir(parents=True, exist_ok=True)
        with (events_dir / "current.ndjson").open("w", encoding="utf-8") as fh:
            for idx, ev in enumerate(events, start=1):
                fh.write(
                    json.dumps(
                        {
                            "ts": 1_700_000_000_000 + idx * 1_000,
                            "seq": idx,
                            "kind": ev.event_type,
                            "tags": list(ev.tags),
                            "exchange": "bybit",
                            "user": user_name,
                            "payload": {"_live_event": ev.to_dict()},
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        return (
            build_live_smoke_report(monitor_root, logs_root=None)["ema_readiness_health"],
            build_live_performance_report(monitor_root)["forager_ema_readiness"]["groups"][0][
                "ema_unavailable"
            ],
        )

    # --- Replay 1: Real planner path with rejected retirement followed by late BTC fill ---
    bot_p, pipe_p, struct_p, reject_p = make_bot("bot_p")
    monkeypatch.setattr(hsl_live, "owner", lambda _b: _StubHsl())

    async def get_lr_ok(sym, span, tf=None, **_kw):
        del sym, span, tf
        return 0.01

    bot_p.cm.get_latest_ema_log_range = get_lr_ok

    def make_prep(held_sides):
        return SimpleNamespace(
            symbols=list(symbols),
            mode_overrides={"long": {}, "short": {}},
            exchange_unavailable_symbols=set(),
            m1_close_emas={},
            m1_volume_emas={},
            m1_log_range_emas={},
            h1_log_range_emas={},
            ema_unavailable_symbols=set(),
            allow_missing_strategy_inputs_symbols=set(),
            held_position_sides=set(held_sides),
            forager_m1_log_range_emas={},
        )

    quotes = {eth: object(), btc: object()}

    # 1a. ETH opens after prep1 (prep1 had no held sides) -> emits held_post_prep [ETH].
    bot_p.positions[eth]["long"]["size"] = 1.0
    with pytest.raises(_StopAfterHeldPostPrep):
        pb_mod.Passivbot._calculate_prepared_ideal_orders(
            bot_p, make_prep(set()), quotes, None
        )
    assert pipe_p.flush(timeout=2.0) is True
    assert bot_p._held_post_prep_ema_unavailable_symbols == {eth}
    assert bot_p._held_post_prep_ema_unavailable_published == {eth}

    # 1b. Next bundle prepares ETH cleanly, but queue rejects the retirement!
    reject_p["enabled"] = True
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_p, symbols, bot_p.PB_modes)
    assert pipe_p.flush(timeout=2.0) is True
    assert bot_p._held_post_prep_ema_unavailable_symbols == set()
    assert bot_p._held_post_prep_ema_unavailable_published == {eth}

    # 1c. BTC now opens after prep2 (prep2 already included ETH); queue is open -> ONLY BTC!
    reject_p["enabled"] = False
    bot_p.positions[btc]["long"]["size"] = 1.0
    with pytest.raises(_StopAfterHeldPostPrep):
        pb_mod.Passivbot._calculate_prepared_ideal_orders(
            bot_p, make_prep({(eth, "long")}), quotes, None
        )
    assert pipe_p.flush(timeout=2.0) is True
    assert bot_p._held_post_prep_ema_unavailable_symbols == {btc}
    assert bot_p._held_post_prep_ema_unavailable_published == {btc}
    assert pipe_p.close(timeout=2.0) is True

    ema_p = [e for e in struct_p.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke_p, perf_p = replay("mon_r10_p", "bot_p", ema_p)
    assert smoke_p["latest_candidate_unavailable_total"] == 1
    assert smoke_p["latest_candidate_reason_symbols"] == {
        "position_opened_after_preparation": {"count": 1, "sample": [btc], "truncated": 0}
    }
    assert perf_p["latest"]["data"]["candidate_unavailable"] == [btc]

    # --- Replay 2: Managed resting order removed while EMA stays missing -> moves to flat ---
    bot_f, pipe_f, struct_f, reject_f = make_bot("bot_f")
    failing_f = {eth}

    async def get_lr_f(sym, span, tf=None, **_kw):
        del span
        return float("nan") if (tf == "1h" and sym in failing_f) else 0.01

    bot_f.cm.get_latest_ema_log_range = get_lr_f
    bot_f.active_symbols = [eth]
    bot_f.open_orders[eth] = [
        {
            "id": "ord_eth_m2f",
            "symbol": eth,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    # Cycle 1: ETH with resting order emits scope="managed".
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_f, [eth], bot_f.PB_modes)
    assert pipe_f.flush(timeout=2.0) is True
    assert bot_f._managed_ema_unavailable_symbols == {eth}
    assert bot_f._managed_ema_unavailable_published == {eth}

    # Cycle 2: Resting order is removed; ETH moves to flat candidate cohort while 1h EMA still fails.
    bot_f.open_orders[eth] = []
    bot_f.active_symbols = []
    # First reject managed/retired (while letting flat entered admit) to prove retryability.
    reject_retired_only = {"enabled": True}
    prev_emit = pipe_f.emit

    def reject_managed_retire_once(event, **kwargs):
        if (
            reject_retired_only["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and (getattr(event, "data", None) or {}).get("scope") == "managed"
            and (getattr(event, "data", None) or {}).get("transition") == "retired"
        ):
            return None
        return prev_emit(event, **kwargs)

    pipe_f.emit = reject_managed_retire_once
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_f, [eth], bot_f.PB_modes)
    assert pipe_f.flush(timeout=2.0) is True
    assert bot_f._managed_ema_unavailable_symbols == set()
    assert bot_f._managed_ema_unavailable_published == {eth}

    # Next cycle: managed/retired is admitted -> smoke counts ETH once (only flat_candidates).
    reject_retired_only["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_f, [eth], bot_f.PB_modes)
    assert pipe_f.flush(timeout=2.0) is True
    assert bot_f._managed_ema_unavailable_symbols == set()
    assert bot_f._managed_ema_unavailable_published == set()

    ema_f_mid = [e for e in struct_f.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke_f_mid, _ = replay("mon_r10_f_mid", "bot_f", ema_f_mid)
    assert smoke_f_mid["latest_candidate_unavailable_total"] == 1
    assert smoke_f_mid["latest_unavailable_total"] == 1

    # Final cycle: ETH recovers -> flat clears, both reports show 0 unavailable and recovered=True.
    failing_f.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_f, [eth], bot_f.PB_modes)
    assert pipe_f.flush(timeout=2.0) is True
    assert pipe_f.close(timeout=2.0) is True
    ema_f_done = [e for e in struct_f.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke_f_done, perf_f_done = replay("mon_r10_f_done", "bot_f", ema_f_done)
    assert smoke_f_done["latest_candidate_unavailable_total"] == 0
    assert smoke_f_done["latest_unavailable_total"] == 0
    assert perf_f_done["recovered"] is True


@pytest.mark.asyncio
async def test_scope_transfer_queue_rejection_and_already_held_flat_promotion(
    monkeypatch, tmp_path
):
    import json
    import passivbot as pb_mod
    from live import event_emitters
    from live.event_bus import EventTypes, LiveEventPipeline
    from live.performance_report import build_live_performance_report
    from live.smoke_report import build_live_smoke_report

    clock = {"now": 5_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    eth = "ETH/USDT:USDT"
    btc = "BTC/USDT:USDT"
    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5

    def make_bot(user_name: str, failing_set: set[str]):
        bot = _BundleReproBot(
            eth,
            close_mode="value",
            projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
        )
        bot.PB_modes = {"long": {}, "short": {}}
        bot.positions = {
            eth: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
            btc: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
        }
        bot.open_orders = {eth: [], btc: []}
        bot.active_symbols = []
        bot.has_position = pb_mod.Passivbot.has_position.__get__(bot, type(bot))
        bot.exchange = "bybit"
        bot.user = user_name
        bot.bot_id = f"bybit_{user_name}"
        bot.live_event_console_enabled = True
        bot._live_event_current_cycle_id = f"cy_{user_name}"
        now_ms = int(time.time() * 1000)
        bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
        bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
        bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
        _enable_forager_required_ranking(bot)

        def strategy_params_with_h1(_pside, _symbol=None):
            params = _rust_strategy_params(
                log_range_ema_span_minutes=10.0,
                log_range_ema_span_1h_candles=3000.0,
            )
            params["entry"]["threshold_log_range_1h_slope"] = 1.0
            return params

        bot._strategy_params_to_rust_dict = strategy_params_with_h1

        async def get_lr(sym, span, tf=None, **_kw):
            del span
            return float("nan") if (tf == "1h" and sym in failing_set) else 0.01

        bot.cm.get_latest_ema_log_range = get_lr

        class _CollectingSink:
            def __init__(self):
                self.events = []

            def write(self, event):
                self.events.append(event)

        structured = _CollectingSink()
        pipeline = LiveEventPipeline(
            structured_sinks=[structured],
            monitor_sinks=[],
            console_sink=_CollectingSink(),
            text_sink=_CollectingSink(),
        )
        bot._live_event_pipeline = pipeline
        bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
        bot._emit_ema_unavailable_event = (
            pb_mod.Passivbot._emit_ema_unavailable_event.__get__(bot, type(bot))
        )
        bot._current_live_event_cycle_id = (
            pb_mod.Passivbot._current_live_event_cycle_id.__get__(bot, type(bot))
        )
        return bot, pipeline, structured

    def replay(subdir: str, user_name: str, events):
        monitor_root = tmp_path / subdir
        events_dir = monitor_root / "bybit" / user_name / "events"
        events_dir.mkdir(parents=True, exist_ok=True)
        with (events_dir / "current.ndjson").open("w", encoding="utf-8") as fh:
            for idx, ev in enumerate(events, start=1):
                fh.write(
                    json.dumps(
                        {
                            "ts": 1_700_000_000_000 + idx * 1_000,
                            "seq": idx,
                            "kind": ev.event_type,
                            "tags": list(ev.tags),
                            "exchange": "bybit",
                            "user": user_name,
                            "payload": {"_live_event": ev.to_dict()},
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        return (
            build_live_smoke_report(monitor_root, logs_root=None)["ema_readiness_health"],
            build_live_performance_report(monitor_root)["forager_ema_readiness"]["groups"][0][
                "ema_unavailable"
            ],
        )

    # --- Replay 1: Managed ETH transfers to flat while flat admission is rejected and BTC warns in managed ---
    failing_1 = {eth}
    bot1, pipe1, struct1 = make_bot("bot_r11_1", failing_1)
    bot1.active_symbols = [eth]
    bot1.open_orders[eth] = [
        {
            "id": "ord_eth_r11",
            "symbol": eth,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot1, [eth, btc], bot1.PB_modes)
    assert pipe1.flush(timeout=2.0) is True
    assert bot1._managed_ema_unavailable_symbols == {eth}

    # ETH order disappears (moves to flat), BTC gets resting order and fails 1h EMA.
    # Queue rejects flat_candidates/entered while admitting managed!
    bot1.open_orders[eth] = []
    bot1.open_orders[btc] = [
        {
            "id": "ord_btc_r11",
            "symbol": btc,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    bot1.active_symbols = [btc]
    failing_1.add(btc)
    real_emit_1 = pipe1.emit
    reject_flat_1 = {"enabled": True}

    def reject_flat_only(event, **kwargs):
        if (
            reject_flat_1["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and (getattr(event, "data", None) or {}).get("scope") == "flat_candidates"
        ):
            return None
        return real_emit_1(event, **kwargs)

    pipe1.emit = reject_flat_only
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot1, [eth, btc], bot1.PB_modes)
    assert pipe1.flush(timeout=2.0) is True

    ema1_mid = [e for e in struct1.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke1_mid, perf1_mid = replay("mon_r11_1_mid", "bot_r11_1", ema1_mid)
    # Both BTC and ETH must stay visible (managed carries ETH while flat admission failed).
    assert smoke1_mid["latest_candidate_unavailable_total"] == 2
    assert set(perf1_mid["latest"]["data"]["candidate_unavailable"]) == {btc, eth}

    # Queue opens: flat_candidates admits ETH, managed updates to ONLY BTC (one owner per symbol).
    reject_flat_1["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot1, [eth, btc], bot1.PB_modes)
    assert pipe1.flush(timeout=2.0) is True
    assert pipe1.close(timeout=2.0) is True

    ema1_done = [e for e in struct1.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke1_done, _ = replay("mon_r11_1_done", "bot_r11_1", ema1_done)
    assert smoke1_done["latest_candidate_unavailable_total"] == 2
    by_scope_1 = {
        g["scope"]: g["latest_candidate_unavailable_count"]
        for g in smoke1_done["groups"]
    }
    assert by_scope_1 == {"flat_candidates": 1, "managed": 1}

    # --- Replay 2: Flat candidate is already held at start of next preparation while 1h EMA still fails ---
    failing_2 = {eth}
    bot2, pipe2, struct2 = make_bot("bot_r11_2", failing_2)
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot2, [eth], bot2.PB_modes)
    assert pipe2.flush(timeout=2.0) is True

    # ETH is now already held before next preparation starts; 1h EMA still missing.
    bot2.positions[eth]["long"]["size"] = 1.0
    bot2.active_symbols = [eth]

    # First reject managed admission -> flat_candidates must NOT retire before managed is admitted!
    real_emit_2 = pipe2.emit
    reject_managed_2 = {"enabled": True}

    def reject_managed_only(event, **kwargs):
        if (
            reject_managed_2["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and (getattr(event, "data", None) or {}).get("scope") == "managed"
        ):
            return None
        return real_emit_2(event, **kwargs)

    pipe2.emit = reject_managed_only
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot2, [eth], bot2.PB_modes)
    assert pipe2.flush(timeout=2.0) is True
    ema2_rej = [e for e in struct2.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert not any(
        ev.data.get("scope") == "flat_candidates" and ev.data.get("transition") == "retired"
        for ev in ema2_rej
    )
    smoke2_rej, _ = replay("mon_r11_2_rej", "bot_r11_2", ema2_rej)
    assert smoke2_rej["latest_candidate_unavailable_total"] == 1

    # Queue opens: managed replacement admits first, then flat_candidates retires -> ETH stays visible!
    reject_managed_2["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot2, [eth], bot2.PB_modes)
    assert pipe2.flush(timeout=2.0) is True
    ema2_held = [e for e in struct2.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert [
        (ev.data.get("scope"), ev.data.get("transition")) for ev in ema2_held[-2:]
    ] == [("managed", "entered"), ("flat_candidates", "retired")]
    smoke2_held, perf2_held = replay("mon_r11_2_held", "bot_r11_2", ema2_held)
    assert smoke2_held["latest_candidate_unavailable_total"] == 1
    assert smoke2_held["latest_candidate_reason_symbols"] == {
        "required_missing": {"count": 1, "sample": [eth], "truncated": 0}
    }
    assert perf2_held.get("recovered") is None
    assert perf2_held["latest"]["data"]["candidate_unavailable"] == [eth]
    assert eth in bot2._orchestrator_allow_missing_strategy_inputs_symbols
    assert bot2._orchestrator_ema_unavailable_symbols == set()
    assert bot2._orchestrator_ema_unavailable_reasons == {}

    # Final recovery: ETH 1h EMA becomes healthy -> managed retires cleanly!
    failing_2.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot2, [eth], bot2.PB_modes)
    assert pipe2.flush(timeout=2.0) is True
    assert pipe2.close(timeout=2.0) is True
    ema2_done = [e for e in struct2.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke2_done, _ = replay("mon_r11_2_done", "bot_r11_2", ema2_done)
    assert smoke2_done["latest_candidate_unavailable_total"] == 0


@pytest.mark.asyncio
async def test_partial_flat_promotion_rejection_and_single_console_owner_for_held_missing_inputs(
    monkeypatch, tmp_path, caplog
):
    import json
    import logging
    import passivbot as pb_mod
    from live import event_emitters
    from live.event_bus import EventTypes, LiveEventPipeline
    from live.performance_report import build_live_performance_report
    from live.smoke_report import build_live_smoke_report

    clock = {"now": 6_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    eth = "ETH/USDT:USDT"
    btc = "BTC/USDT:USDT"
    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5

    class _ToggleSink:
        def __init__(self):
            self.events = []
            self.fail = False

        def write(self, event):
            if self.fail:
                raise RuntimeError("console sink boom")
            self.events.append(event)

    def make_bot(user_name: str, failing_set: set[str], *, with_pipeline: bool = True):
        bot = _BundleReproBot(
            eth,
            close_mode="value",
            projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
        )
        bot.PB_modes = {"long": {}, "short": {}}
        bot.positions = {
            eth: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
            btc: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
        }
        bot.open_orders = {eth: [], btc: []}
        bot.active_symbols = []
        bot.has_position = pb_mod.Passivbot.has_position.__get__(bot, type(bot))
        bot.exchange = "bybit"
        bot.user = user_name
        bot.bot_id = f"bybit_{user_name}"
        bot.live_event_console_enabled = with_pipeline
        bot._live_event_current_cycle_id = f"cy_{user_name}"
        now_ms = int(time.time() * 1000)
        bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
        bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
        bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
        _enable_forager_required_ranking(bot)

        def strategy_params_with_h1(_pside, _symbol=None):
            params = _rust_strategy_params(
                log_range_ema_span_minutes=10.0,
                log_range_ema_span_1h_candles=3000.0,
            )
            params["entry"]["threshold_log_range_1h_slope"] = 1.0
            return params

        bot._strategy_params_to_rust_dict = strategy_params_with_h1

        async def get_lr(sym, span, tf=None, **_kw):
            del span
            return float("nan") if (tf == "1h" and sym in failing_set) else 0.01

        bot.cm.get_latest_ema_log_range = get_lr

        if not with_pipeline:
            return bot, None, None, None

        structured = _ToggleSink()
        console = _ToggleSink()
        pipeline = LiveEventPipeline(
            structured_sinks=[structured],
            monitor_sinks=[],
            console_sink=console,
            text_sink=_ToggleSink(),
        )
        bot._live_event_pipeline = pipeline
        bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
        bot._emit_ema_unavailable_event = (
            pb_mod.Passivbot._emit_ema_unavailable_event.__get__(bot, type(bot))
        )
        bot._current_live_event_cycle_id = (
            pb_mod.Passivbot._current_live_event_cycle_id.__get__(bot, type(bot))
        )
        return bot, pipeline, structured, console

    def replay(subdir: str, user_name: str, events):
        monitor_root = tmp_path / subdir
        events_dir = monitor_root / "bybit" / user_name / "events"
        events_dir.mkdir(parents=True, exist_ok=True)
        with (events_dir / "current.ndjson").open("w", encoding="utf-8") as fh:
            for idx, ev in enumerate(events, start=1):
                fh.write(
                    json.dumps(
                        {
                            "ts": 1_700_000_000_000 + idx * 1_000,
                            "seq": idx,
                            "kind": ev.event_type,
                            "tags": list(ev.tags),
                            "exchange": "bybit",
                            "user": user_name,
                            "payload": {"_live_event": ev.to_dict()},
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        return (
            build_live_smoke_report(monitor_root, logs_root=None)["ema_readiness_health"],
            build_live_performance_report(monitor_root)["forager_ema_readiness"]["groups"][0][
                "ema_unavailable"
            ],
        )

    # --- Case 1: Two flat symbols (ETH, BTC); ETH becomes held while managed emission is rejected ---
    failing = {eth, btc}
    bot, pipe, struct, console = make_bot("bot_r12_1", failing)
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [eth, btc], bot.PB_modes)
    assert pipe.flush(timeout=2.0) is True

    # ETH is now held; both ETH and BTC still lack 1h EMA. Reject managed only!
    bot.positions[eth]["long"]["size"] = 1.0
    bot.active_symbols = [eth]
    real_emit = pipe.emit
    reject_managed = {"enabled": True}

    def reject_managed_only(event, **kwargs):
        if (
            reject_managed["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and (getattr(event, "data", None) or {}).get("scope") == "managed"
        ):
            return None
        return real_emit(event, **kwargs)

    pipe.emit = reject_managed_only
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [eth, btc], bot.PB_modes)
    assert pipe.flush(timeout=2.0) is True
    ema_rej = [e for e in struct.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    # Flat `changed` for BTC alone must NOT have been admitted while ETH's managed event was rejected!
    assert len(ema_rej) == 1
    smoke_rej, perf_rej = replay("mon_r12_rej", "bot_r12_1", ema_rej)
    assert smoke_rej["latest_candidate_unavailable_total"] == 2
    assert set(perf_rej["latest"]["data"]["candidate_unavailable"]) == {btc, eth}

    # Queue opens: managed [ETH] admits first, then flat changed [BTC] -> 1 each, total 2.
    reject_managed["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [eth, btc], bot.PB_modes)
    assert pipe.flush(timeout=2.0) is True
    ema_ok = [e for e in struct.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert [
        (ev.data.get("scope"), ev.data.get("transition")) for ev in ema_ok[-2:]
    ] == [("managed", "entered"), ("flat_candidates", "changed")]
    smoke_ok, _ = replay("mon_r12_ok", "bot_r12_1", ema_ok)
    assert smoke_ok["latest_candidate_unavailable_total"] == 2

    # ETH becomes healthy while flat BTC stays unchanged/throttled -> managed retires,
    # and performance report `latest` selects the still-active flat BTC warning (not retired ETH)!
    failing.discard(eth)
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, [eth, btc], bot.PB_modes)
    assert pipe.flush(timeout=2.0) is True
    assert pipe.close(timeout=2.0) is True
    ema_ret = [e for e in struct.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke_ret, perf_ret = replay("mon_r12_ret", "bot_r12_1", ema_ret)
    assert smoke_ret["latest_candidate_unavailable_total"] == 1
    assert perf_ret.get("recovered") is None
    assert perf_ret["latest"]["data"]["scope"] == "flat_candidates"
    assert perf_ret["latest"]["data"]["candidate_unavailable"] == [btc]

    # --- Case 2: Held missing-input warning has exactly one console owner ---
    # 2a. Healthy structured console: receives structured event, zero legacy WARNING logs.
    failing_c1 = {eth}
    bot_c1, pipe_c1, _struct_c1, console_c1 = make_bot("bot_r12_c1", failing_c1)
    bot_c1.positions[eth]["long"]["size"] = 1.0
    bot_c1.active_symbols = [eth]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_c1, [eth], bot_c1.PB_modes)
        assert pipe_c1.flush(timeout=2.0) is True
    assert pipe_c1.close(timeout=2.0) is True
    structured_console_warns = [
        e for e in console_c1.events if e.event_type == EventTypes.EMA_UNAVAILABLE
    ]
    assert len(structured_console_warns) == 1
    legacy_held_warns = [
        r.message
        for r in caplog.records
        if "strategy inputs unavailable" in r.message
        or "required EMA unavailable summary" in r.message
    ]
    assert legacy_held_warns == []

    # 2b. Console sink failure / absent structured console: exactly one legacy WARNING log.
    failing_c2 = {eth}
    bot_c2, _p2, _s2, _c2 = make_bot("bot_r12_c2", failing_c2, with_pipeline=False)
    bot_c2.positions[eth]["long"]["size"] = 1.0
    bot_c2.active_symbols = [eth]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_c2, [eth], bot_c2.PB_modes)
    legacy_strategy_warns = [
        r.message for r in caplog.records if "strategy inputs unavailable" in r.message
    ]
    legacy_summary_warns = [
        r.message for r in caplog.records if "required EMA unavailable summary" in r.message
    ]
    assert len(legacy_strategy_warns) == 1
    assert legacy_summary_warns == []


@pytest.mark.asyncio
async def test_suppressed_flat_promotion_rejection_and_held_action_console_change(
    monkeypatch, tmp_path, caplog
):
    import json
    import logging
    import passivbot as pb_mod
    from live import event_emitters
    from live.event_bus import (
        EventTypes,
        LiveEventPipeline,
        format_console_event,
    )
    from live.performance_report import build_live_performance_report
    from live.smoke_report import build_live_smoke_report

    clock = {"now": 7_000.0}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])

    eth = "ETH/USDT:USDT"
    btc = "BTC/USDT:USDT"
    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5

    class _CollectingSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    def make_bot(user_name: str, failing_set: set[str]):
        bot = _BundleReproBot(
            eth,
            close_mode="value",
            projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
        )
        bot.PB_modes = {"long": {}, "short": {}}
        bot.positions = {
            eth: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
            btc: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
        }
        bot.open_orders = {eth: [], btc: []}
        bot.active_symbols = []
        bot.has_position = pb_mod.Passivbot.has_position.__get__(bot, type(bot))
        bot.exchange = "bybit"
        bot.user = user_name
        bot.bot_id = f"bybit_{user_name}"
        bot.live_event_console_enabled = True
        bot._live_event_current_cycle_id = f"cy_{user_name}"
        now_ms = int(time.time() * 1000)
        bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
        bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
        bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
        _enable_forager_required_ranking(bot)

        def strategy_params_with_h1(_pside, _symbol=None):
            params = _rust_strategy_params(
                log_range_ema_span_minutes=10.0,
                log_range_ema_span_1h_candles=3000.0,
            )
            params["entry"]["threshold_log_range_1h_slope"] = 1.0
            return params

        bot._strategy_params_to_rust_dict = strategy_params_with_h1

        async def get_lr(sym, span, tf=None, **_kw):
            del span
            return float("nan") if (tf == "1h" and sym in failing_set) else 0.01

        bot.cm.get_latest_ema_log_range = get_lr

        structured = _CollectingSink()
        console = _CollectingSink()
        pipeline = LiveEventPipeline(
            structured_sinks=[structured],
            monitor_sinks=[],
            console_sink=console,
            text_sink=_CollectingSink(),
        )
        bot._live_event_pipeline = pipeline
        bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
        bot._emit_ema_unavailable_event = (
            pb_mod.Passivbot._emit_ema_unavailable_event.__get__(bot, type(bot))
        )
        bot._current_live_event_cycle_id = (
            pb_mod.Passivbot._current_live_event_cycle_id.__get__(bot, type(bot))
        )
        return bot, pipeline, structured, console

    def replay(subdir: str, user_name: str, events):
        monitor_root = tmp_path / subdir
        events_dir = monitor_root / "bybit" / user_name / "events"
        events_dir.mkdir(parents=True, exist_ok=True)
        with (events_dir / "current.ndjson").open("w", encoding="utf-8") as fh:
            for idx, ev in enumerate(events, start=1):
                fh.write(
                    json.dumps(
                        {
                            "ts": 1_700_000_000_000 + idx * 1_000,
                            "seq": idx,
                            "kind": ev.event_type,
                            "tags": list(ev.tags),
                            "exchange": "bybit",
                            "user": user_name,
                            "payload": {"_live_event": ev.to_dict()},
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        return (
            build_live_smoke_report(monitor_root, logs_root=None)["ema_readiness_health"],
            build_live_performance_report(monitor_root)["forager_ema_readiness"]["groups"][0][
                "ema_unavailable"
            ],
        )

    # --- Case 1: Suppressed flat cycle must NOT drop promoted ETH from outstanding_symbols when managed rejects ---
    failing_1 = {eth, btc}
    bot1, pipe1, struct1, _cons1 = make_bot("bot_r13_1", failing_1)
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot1, [eth, btc], bot1.PB_modes)
    assert pipe1.flush(timeout=2.0) is True
    # Simulate ETH aged into stale skip (still in outstanding_symbols, only BTC warning).
    bot1._flat_candidate_ema_unavailable_state["candidate_sig"] = (
        ("candidate_required_ema_unavailable", (btc,), ("MissingRequiredEma",), ("h1_log_range",)),
    )
    bot1._flat_candidate_ema_unavailable_state["candidate_symbols"] = (btc,)
    bot1._flat_candidate_ema_unavailable_state["outstanding_symbols"] = (btc, eth)

    # ETH becomes held and managed admission is rejected while BTC is unchanged (flat suppressed!).
    bot1.positions[eth]["long"]["size"] = 1.0
    bot1.active_symbols = [eth]
    real_emit_1 = pipe1.emit
    reject_managed = {"enabled": True}

    def reject_managed_only(event, **kwargs):
        if (
            reject_managed["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and (getattr(event, "data", None) or {}).get("scope") == "managed"
        ):
            return None
        return real_emit_1(event, **kwargs)

    pipe1.emit = reject_managed_only
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot1, [eth, btc], bot1.PB_modes)
    assert pipe1.flush(timeout=2.0) is True
    # ETH MUST still remain in flat outstanding_symbols!
    assert eth in bot1._flat_candidate_ema_unavailable_state["outstanding_symbols"]

    # Next cycle: BTC recovers while ETH stays held and managed is rejected again -> NO false cleared!
    failing_1.discard(btc)
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot1, [eth, btc], bot1.PB_modes)
    assert pipe1.flush(timeout=2.0) is True
    ema1_rej = [e for e in struct1.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert not any(ev.data.get("transition") == "cleared" for ev in ema1_rej)
    smoke1_rej, perf1_rej = replay("mon_r13_1_rej", "bot_r13_1", ema1_rej)
    assert smoke1_rej["latest_candidate_unavailable_total"] >= 1
    assert perf1_rej.get("recovered") is None

    # Queue opens: managed [ETH] is admitted first, then flat retires -> ETH stays visible, not recovered!
    reject_managed["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot1, [eth, btc], bot1.PB_modes)
    assert pipe1.flush(timeout=2.0) is True
    assert pipe1.close(timeout=2.0) is True
    ema1_ok = [e for e in struct1.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert [
        (ev.data.get("scope"), ev.data.get("transition")) for ev in ema1_ok[-2:]
    ] == [("managed", "entered"), ("flat_candidates", "retired")]
    assert ema1_ok[-2].data["action"] == "scope_consumers_in_rust"
    smoke1_ok, perf1_ok = replay("mon_r13_1_ok", "bot_r13_1", ema1_ok)
    assert smoke1_ok["latest_candidate_unavailable_total"] == 1
    assert perf1_ok.get("recovered") is None

    # --- Case 2: Held strategy-input warning projects action=scope_consumers_in_rust and newly affected held symbol immediately ---
    failing_2 = {eth}
    bot2, pipe2, _struct2, cons2 = make_bot("bot_r13_2", failing_2)
    bot2.positions[eth]["long"]["size"] = 1.0
    bot2.positions[btc]["long"]["size"] = 1.0
    bot2.active_symbols = [eth, btc]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        # T=0: Held ETH fails 1h EMA -> projects immediately with action=scope_consumers_in_rust.
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot2, [eth, btc], bot2.PB_modes)
        assert pipe2.flush(timeout=2.0) is True
        cons_ema = [e for e in cons2.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
        assert len(cons_ema) == 1
        assert cons_ema[0].data["action"] == "scope_consumers_in_rust"
        assert "action=scope_consumers_in_rust" in format_console_event(cons_ema[0])

        # T+30s: Unchanged held ETH -> console throttled (still 1).
        clock["now"] += 30.0
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot2, [eth, btc], bot2.PB_modes)
        assert pipe2.flush(timeout=2.0) is True
        cons_ema = [e for e in cons2.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
        assert len(cons_ema) == 1

        # T+60s (<15m): Held BTC newly fails 1h EMA -> updated {BTC, ETH} projects immediately!
        failing_2.add(btc)
        clock["now"] += 30.0
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot2, [eth, btc], bot2.PB_modes)
        assert pipe2.flush(timeout=2.0) is True
        cons_ema = [e for e in cons2.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
        assert len(cons_ema) == 2
        assert cons_ema[1].data["action"] == "scope_consumers_in_rust"
        assert cons_ema[1].data["candidate_unavailable"]["count"] == 2
        assert "action=scope_consumers_in_rust" in format_console_event(cons_ema[1])

        # T+90s: Unchanged {BTC, ETH} -> console throttled again (still 2).
        clock["now"] += 30.0
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot2, [eth, btc], bot2.PB_modes)
        assert pipe2.flush(timeout=2.0) is True
        cons_ema = [e for e in cons2.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
        assert len(cons_ema) == 2
    assert pipe2.close(timeout=2.0) is True
    assert not any(
        "strategy inputs unavailable" in r.message for r in caplog.records
    )

    # --- Case 3: Stale-skipped ETH moves to managed while BTC keeps failing -> flat refreshes, then ETH recovers ---
    failing_3 = {eth, btc}
    bot3, pipe3, struct3, _cons3 = make_bot("bot_r14_3", failing_3)
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot3, [eth, btc], bot3.PB_modes)
    assert pipe3.flush(timeout=2.0) is True
    # Simulate ETH aged into never_fetched_cache_only (BTC warns, both in unavailable & outstanding).
    bot3._flat_candidate_ema_unavailable_state["candidate_sig"] = (
        ("candidate_required_ema_unavailable", (btc,), ("MissingRequiredEma",), ("h1_log_range",)),
    )
    bot3._flat_candidate_ema_unavailable_state["candidate_symbols"] = (btc,)
    bot3._flat_candidate_ema_unavailable_state["outstanding_symbols"] = (btc, eth)

    # ETH becomes held while BTC continues failing: managed [ETH] admits first, flat `changed` refreshes to [BTC] only!
    bot3.positions[eth]["long"]["size"] = 1.0
    bot3.active_symbols = [eth]
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot3, [eth, btc], bot3.PB_modes)
    assert pipe3.flush(timeout=2.0) is True
    ema3_mid = [e for e in struct3.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert [
        (ev.data.get("scope"), ev.data.get("transition")) for ev in ema3_mid[-2:]
    ] == [("managed", "entered"), ("flat_candidates", "changed")]
    smoke3_mid, _ = replay("mon_r14_3_mid", "bot_r14_3", ema3_mid)
    assert smoke3_mid["latest_candidate_unavailable_total"] == 2
    assert smoke3_mid["latest_unavailable_total"] == 2

    # ETH recovers and managed retires while BTC keeps failing: smoke counts 1 (BTC), perf latest is BTC only!
    failing_3.discard(eth)
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot3, [eth, btc], bot3.PB_modes)
    assert pipe3.flush(timeout=2.0) is True
    assert pipe3.close(timeout=2.0) is True
    ema3_done = [e for e in struct3.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke3_done, perf3_done = replay("mon_r14_3_done", "bot_r14_3", ema3_done)
    assert smoke3_done["latest_candidate_unavailable_total"] == 1
    assert smoke3_done["latest_unavailable_total"] == 1
    assert perf3_done["latest"]["data"]["scope"] == "flat_candidates"
    assert perf3_done["latest"]["data"]["unavailable"] == [btc]

    # --- Case 4: Mixed resting-order (BTC) + held-position (ETH) managed warning preserves held action in console ---
    failing_4 = {btc}
    bot4, pipe4, _struct4, cons4 = make_bot("bot_r14_4", failing_4)
    bot4.open_orders[btc] = [
        {
            "id": "ord_btc_r14",
            "symbol": btc,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    bot4.positions[eth]["long"]["size"] = 1.0
    bot4.active_symbols = [btc, eth]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        # T=0: Only resting-order BTC fails -> structured console warns for BTC.
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot4, [btc, eth], bot4.PB_modes)
        assert pipe4.flush(timeout=2.0) is True
        assert not any(
            "strategy inputs unavailable" in r.message for r in caplog.records
        )

        # T+30s: Held ETH newly fails in the same mixed managed bundle ->
        # structured console updates for n=2 AND held ETH gets its scope_consumers_in_rust warning!
        failing_4.add(eth)
        clock["now"] += 30.0
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot4, [btc, eth], bot4.PB_modes)
        assert pipe4.flush(timeout=2.0) is True
    assert pipe4.close(timeout=2.0) is True
    cons4_ema = [e for e in cons4.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert len(cons4_ema) == 2
    assert cons4_ema[1].data["candidate_unavailable"]["count"] == 2
    held_fallback_warns = [
        r.message
        for r in caplog.records
        if "strategy inputs unavailable ETH" in r.message
        and "action=scope_consumers_in_rust" in r.message
    ]
    assert len(held_fallback_warns) == 1
    assert not any(
        "required EMA unavailable summary" in r.message for r in caplog.records
    )

    # --- Case 5: Reverse transfer — managed ETH order removed into stale cache-only flat while BTC stays unchanged ---
    failing_5 = {btc, eth}
    bot5, pipe5, struct5, _cons5 = make_bot("bot_r15_5", failing_5)
    bot5.open_orders[eth] = [
        {
            "id": "ord_eth_r15",
            "symbol": eth,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    bot5.active_symbols = [eth]
    # Cycle 1: BTC fails in flat_candidates, ETH fails in managed (resting order).
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot5, [btc, eth], bot5.PB_modes)
    assert pipe5.flush(timeout=2.0) is True
    assert bot5._managed_ema_unavailable_symbols == {eth}

    # Cycle 2: ETH order is removed, and stale candles put ETH in never_fetched_cache_only while BTC keeps failing!
    bot5.open_orders[eth] = []
    bot5.active_symbols = []
    stale_syms = {eth}
    now_ms_5 = int(time.time() * 1000)
    bot5.cm.get_last_refresh_ms = lambda s: None if s in stale_syms else now_ms_5
    bot5.cm.get_last_final_ts = lambda s, timeframe=None: None if s in stale_syms else now_ms_5
    bot5._candle_staleness_ms = lambda s, now_ms=None: 999_999_999 if s in stale_syms else 0

    real_emit_5 = pipe5.emit
    reject_flat_5 = {"enabled": True}

    def reject_flat_only_5(event, **kwargs):
        if (
            reject_flat_5["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and (getattr(event, "data", None) or {}).get("scope") == "flat_candidates"
        ):
            return None
        return real_emit_5(event, **kwargs)

    pipe5.emit = reject_flat_only_5
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot5, [btc, eth], bot5.PB_modes)
    assert pipe5.flush(timeout=2.0) is True
    # Flat replacement was rejected -> managed MUST keep ETH (no retirement)!
    assert bot5._managed_ema_unavailable_symbols == {eth}
    ema5_rej = [e for e in struct5.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke5_rej, _ = replay("mon_r15_5_rej", "bot_r15_5", ema5_rej)
    assert smoke5_rej["latest_unavailable_total"] == 2

    # Cycle 3: Queue opens -> flat_candidates/changed admits with unavailable=[BTC, ETH], managed retires!
    reject_flat_5["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot5, [btc, eth], bot5.PB_modes)
    assert pipe5.flush(timeout=2.0) is True
    assert bot5._managed_ema_unavailable_symbols == set()
    assert bot5._managed_ema_unavailable_published == set()
    assert eth in bot5._flat_candidate_ema_unavailable_state["outstanding_symbols"]
    ema5_mid = [e for e in struct5.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke5_mid, perf5_mid = replay("mon_r15_5_mid", "bot_r15_5", ema5_mid)
    assert smoke5_mid["latest_unavailable_total"] == 2
    assert perf5_mid["latest"]["data"]["scope"] == "flat_candidates"
    assert set(perf5_mid["latest"]["data"]["unavailable"]) == {btc, eth}

    # Cycle 4: BTC recovers while ETH is still stale-skipped -> must NOT emit cleared yet!
    failing_5.discard(btc)
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot5, [btc, eth], bot5.PB_modes)
    assert pipe5.flush(timeout=2.0) is True
    ema5_btc_ok = [e for e in struct5.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert not any(ev.data.get("transition") == "cleared" for ev in ema5_btc_ok)

    # Cycle 5: ETH is reevaluated healthy -> flat clears both BTC and ETH, reports drop to 0 and recovered=True!
    stale_syms.clear()
    failing_5.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot5, [btc, eth], bot5.PB_modes)
    assert pipe5.flush(timeout=2.0) is True
    assert pipe5.close(timeout=2.0) is True
    ema5_done = [e for e in struct5.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke5_done, perf5_done = replay("mon_r15_5_done", "bot_r15_5", ema5_done)
    assert smoke5_done["latest_candidate_unavailable_total"] == 0
    assert smoke5_done["latest_unavailable_total"] == 0
    assert perf5_done["recovered"] is True

    # --- Case 6: Tracked stale flat symbol (ETH) recovers on the same cycle another flat symbol (BTC) becomes stale ---
    failing_6 = {eth}
    bot6, pipe6, struct6, _cons6 = make_bot("bot_r16_6", failing_6)
    bot6.open_orders[eth] = [
        {
            "id": "ord_eth_r16",
            "symbol": eth,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    bot6.active_symbols = [eth]
    # Cycle 1: ETH warns in managed (resting order).
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot6, [btc, eth], bot6.PB_modes)
    assert pipe6.flush(timeout=2.0) is True

    # Cycle 2: ETH order removed, stale candles put ETH in never_fetched_cache_only -> debug flat takes over.
    bot6.open_orders[eth] = []
    bot6.active_symbols = []
    stale_6 = {eth}
    now_ms_6 = int(time.time() * 1000)
    bot6.cm.get_last_refresh_ms = lambda s: None if s in stale_6 else now_ms_6
    bot6.cm.get_last_final_ts = lambda s, timeframe=None: None if s in stale_6 else now_ms_6
    bot6._candle_staleness_ms = lambda s, now_ms=None: 999_999_999 if s in stale_6 else 0
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot6, [btc, eth], bot6.PB_modes)
    assert pipe6.flush(timeout=2.0) is True

    # Cycle 3: ETH reevaluates healthy while BTC becomes stale cache-only -> MUST STAY DEGRADED (not cleared/recovered)!
    stale_6.clear()
    stale_6.add(btc)
    failing_6.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot6, [btc, eth], bot6.PB_modes)
    assert pipe6.flush(timeout=2.0) is True
    ema6_mid = [e for e in struct6.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert not any(ev.data.get("transition") == "cleared" for ev in ema6_mid)
    assert ema6_mid[-1].status == "degraded"
    assert ema6_mid[-1].data["unavailable"]["sample"] == [btc]
    smoke6_mid, perf6_mid = replay("mon_r16_6_mid", "bot_r16_6", ema6_mid)
    assert smoke6_mid["latest_unavailable_total"] == 1
    assert perf6_mid.get("recovered") is None
    assert perf6_mid["latest"]["status"] == "degraded"
    assert perf6_mid["latest"]["data"]["unavailable"] == [btc]

    # Cycle 4: BTC reevaluates healthy -> NOW full scope recovers with cleared=[BTC, ETH]!
    stale_6.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot6, [btc, eth], bot6.PB_modes)
    assert pipe6.flush(timeout=2.0) is True
    assert pipe6.close(timeout=2.0) is True
    ema6_done = [e for e in struct6.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert ema6_done[-1].data["transition"] == "cleared"
    assert set(ema6_done[-1].data["cleared"]["sample"]) == {btc, eth}
    smoke6_done, perf6_done = replay("mon_r16_6_done", "bot_r16_6", ema6_done)
    assert smoke6_done["latest_unavailable_total"] == 0
    assert smoke6_done["recovered_total"] == 1
    assert perf6_done["recovered"] is True

    # --- Case 7: Stale-only flat member (ETH) starts alongside failing flat BTC, then moves to managed ---
    failing_7 = {btc, eth}
    bot7, pipe7, struct7, _cons7 = make_bot("bot_r17_7", failing_7)
    stale_7 = {eth}
    now_ms_7 = int(time.time() * 1000)
    bot7.cm.get_last_refresh_ms = lambda s: None if s in stale_7 else now_ms_7
    bot7.cm.get_last_final_ts = lambda s, timeframe=None: None if s in stale_7 else now_ms_7
    bot7._candle_staleness_ms = lambda s, now_ms=None: 999_999_999 if s in stale_7 else 0

    # Cycle 1: BTC fails required EMA and ETH is skipped as never_fetched_cache_only.
    # Flat `entered` publishes candidate_unavailable=[BTC] and unavailable=[BTC, ETH].
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot7, [btc, eth], bot7.PB_modes)
    assert pipe7.flush(timeout=2.0) is True
    ema7_1 = [e for e in struct7.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert len(ema7_1) == 1
    assert ema7_1[0].data["candidate_unavailable"]["sample"] == [btc]
    assert set(ema7_1[0].data["unavailable"]["sample"]) == {btc, eth}

    # Cycle 2: ETH acquires a resting order and fails managed EMA while BTC stays unchanged.
    # First reject managed -> prior flat evidence [BTC, ETH] stays intact!
    bot7.open_orders[eth] = [
        {
            "id": "ord_eth_r17",
            "symbol": eth,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    bot7.active_symbols = [eth]
    stale_7.clear()
    real_emit_7 = pipe7.emit
    reject_managed_7 = {"enabled": True}

    def reject_managed_only_7(event, **kwargs):
        if (
            reject_managed_7["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and (getattr(event, "data", None) or {}).get("scope") == "managed"
        ):
            return None
        return real_emit_7(event, **kwargs)

    pipe7.emit = reject_managed_only_7
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot7, [btc, eth], bot7.PB_modes)
    assert pipe7.flush(timeout=2.0) is True
    ema7_rej = [e for e in struct7.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert len(ema7_rej) == 1
    smoke7_rej, _ = replay("mon_r17_7_rej", "bot_r17_7", ema7_rej)
    assert smoke7_rej["latest_unavailable_total"] == 2

    # Cycle 3: Queue opens -> managed [ETH] admits first, flat `changed` refreshes to [BTC] only -> smoke counts 2!
    reject_managed_7["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot7, [btc, eth], bot7.PB_modes)
    assert pipe7.flush(timeout=2.0) is True
    ema7_mid = [e for e in struct7.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert [
        (ev.data.get("scope"), ev.data.get("transition")) for ev in ema7_mid[-2:]
    ] == [("managed", "entered"), ("flat_candidates", "changed")]
    smoke7_mid, _ = replay("mon_r17_7_mid", "bot_r17_7", ema7_mid)
    assert smoke7_mid["latest_unavailable_total"] == 2

    # Cycle 4: ETH recovers -> managed retires, smoke counts 1 (BTC), perf latest flat has BTC only!
    failing_7.discard(eth)
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot7, [btc, eth], bot7.PB_modes)
    assert pipe7.flush(timeout=2.0) is True
    assert pipe7.close(timeout=2.0) is True
    ema7_done = [e for e in struct7.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke7_done, perf7_done = replay("mon_r17_7_done", "bot_r17_7", ema7_done)
    assert smoke7_done["latest_unavailable_total"] == 1
    assert perf7_done["latest"]["data"]["scope"] == "flat_candidates"
    assert perf7_done["latest"]["data"]["unavailable"] == [btc]

    # --- Case 8a: Stale-only ETH promotes to managed and is ALREADY HEALTHY on first managed eval ---
    failing_8a = {btc}
    bot8a, pipe8a, struct8a, _cons8a = make_bot("bot_r18_8a", failing_8a)
    stale_8a = {eth}
    now_ms_8a = int(time.time() * 1000)
    bot8a.cm.get_last_refresh_ms = lambda s: None if s in stale_8a else now_ms_8a
    bot8a.cm.get_last_final_ts = lambda s, timeframe=None: None if s in stale_8a else now_ms_8a
    bot8a._candle_staleness_ms = lambda s, now_ms=None: 999_999_999 if s in stale_8a else 0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot8a, [btc, eth], bot8a.PB_modes)
    assert pipe8a.flush(timeout=2.0) is True

    # ETH acquires a resting order and its first managed evaluation is healthy (BTC unchanged).
    bot8a.open_orders[eth] = [
        {
            "id": "ord_eth_r18a",
            "symbol": eth,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    bot8a.active_symbols = [eth]
    stale_8a.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot8a, [btc, eth], bot8a.PB_modes)
    assert pipe8a.flush(timeout=2.0) is True
    assert pipe8a.close(timeout=2.0) is True
    ema8a = [e for e in struct8a.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert ema8a[-1].data["scope"] == "flat_candidates"
    assert ema8a[-1].data["transition"] == "changed"
    smoke8a, perf8a = replay("mon_r18_8a", "bot_r18_8a", ema8a)
    assert smoke8a["latest_unavailable_total"] == 1
    assert perf8a["latest"]["data"]["unavailable"] == [btc]

    # --- Case 8b: Stale-only ETH promotes to managed (fails), flat refresh is rejected, then ETH recovers ---
    failing_8b = {btc, eth}
    bot8b, pipe8b, struct8b, _cons8b = make_bot("bot_r18_8b", failing_8b)
    stale_8b = {eth}
    now_ms_8b = int(time.time() * 1000)
    bot8b.cm.get_last_refresh_ms = lambda s: None if s in stale_8b else now_ms_8b
    bot8b.cm.get_last_final_ts = lambda s, timeframe=None: None if s in stale_8b else now_ms_8b
    bot8b._candle_staleness_ms = lambda s, now_ms=None: 999_999_999 if s in stale_8b else 0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot8b, [btc, eth], bot8b.PB_modes)
    assert pipe8b.flush(timeout=2.0) is True

    # Cycle 2: ETH acquires resting order & fails managed; managed admits, flat `changed` is rejected!
    bot8b.open_orders[eth] = [
        {
            "id": "ord_eth_r18b",
            "symbol": eth,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    bot8b.active_symbols = [eth]
    stale_8b.clear()
    real_emit_8b = pipe8b.emit
    reject_flat_8b = {"enabled": True}

    def reject_flat_only_8b(event, **kwargs):
        if (
            reject_flat_8b["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and (getattr(event, "data", None) or {}).get("scope") == "flat_candidates"
        ):
            return None
        return real_emit_8b(event, **kwargs)

    pipe8b.emit = reject_flat_only_8b
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot8b, [btc, eth], bot8b.PB_modes)
    assert pipe8b.flush(timeout=2.0) is True

    # Cycle 3: ETH recovers (managed retires) and queue is open -> flat `changed` retries to [BTC] only!
    reject_flat_8b["enabled"] = False
    failing_8b.discard(eth)
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot8b, [btc, eth], bot8b.PB_modes)
    assert pipe8b.flush(timeout=2.0) is True
    assert pipe8b.close(timeout=2.0) is True
    ema8b = [e for e in struct8b.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    smoke8b, perf8b = replay("mon_r18_8b", "bot_r18_8b", ema8b)
    assert smoke8b["latest_unavailable_total"] == 1
    assert perf8b["latest"]["data"]["scope"] == "flat_candidates"
    assert perf8b["latest"]["data"]["unavailable"] == [btc]

    # --- Case 9: Stale-only ETH is selected (normal PB_modes + active_symbols, no position/order) and evaluates healthy ---
    failing_9 = {btc}
    bot9, pipe9, struct9, _cons9 = make_bot("bot_r19_9", failing_9)
    stale_9 = {eth}
    now_ms_9 = int(time.time() * 1000)
    bot9.cm.get_last_refresh_ms = lambda s: None if s in stale_9 else now_ms_9
    bot9.cm.get_last_final_ts = lambda s, timeframe=None: None if s in stale_9 else now_ms_9
    bot9._candle_staleness_ms = lambda s, now_ms=None: 999_999_999 if s in stale_9 else 0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot9, [btc, eth], bot9.PB_modes)
    assert pipe9.flush(timeout=2.0) is True

    # ETH is selected into normal PB_modes and active_symbols (still flat with zero open orders) and evaluates healthy.
    bot9.PB_modes = {"long": {eth: "normal"}, "short": {}}
    bot9.active_symbols = [eth]
    stale_9.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot9, [btc, eth], bot9.PB_modes)
    assert pipe9.flush(timeout=2.0) is True
    assert pipe9.close(timeout=2.0) is True
    ema9 = [e for e in struct9.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert ema9[-1].data["scope"] == "flat_candidates"
    assert ema9[-1].data["transition"] == "changed"
    smoke9, perf9 = replay("mon_r19_9", "bot_r19_9", ema9)
    assert smoke9["latest_unavailable_total"] == 1
    assert perf9["latest"]["data"]["scope"] == "flat_candidates"
    assert perf9["latest"]["data"]["unavailable"] == [btc]

    # --- Case 10: Debug-only flat candidate (ETH) evaluates healthy while resting-order BTC fails ---
    failing_10 = {btc}
    bot10, pipe10, struct10, _cons10 = make_bot("bot_r20_10", failing_10)
    stale_10 = {eth}
    now_ms_10 = int(time.time() * 1000)
    bot10.cm.get_last_refresh_ms = lambda s: None if s in stale_10 else now_ms_10
    bot10.cm.get_last_final_ts = lambda s, timeframe=None: None if s in stale_10 else now_ms_10
    bot10._candle_staleness_ms = lambda s, now_ms=None: 999_999_999 if s in stale_10 else 0
    # Cycle 1: ETH alone starts unselected and skipped as never_fetched_cache_only (DEBUG event).
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot10, [eth], bot10.PB_modes)
    assert pipe10.flush(timeout=2.0) is True
    ema10_1 = [e for e in struct10.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert len(ema10_1) == 1
    assert ema10_1[0].level == "debug"
    assert ema10_1[0].data["unavailable"]["sample"] == [eth]

    # Cycle 1b: Second unchanged DEBUG-only warmup skip (suppressed) must NOT add ETH to warning recovery!
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot10, [eth], bot10.PB_modes)
    assert pipe10.flush(timeout=2.0) is True
    assert len([e for e in struct10.events if e.event_type == EventTypes.EMA_UNAVAILABLE]) == 1
    assert bot10._flat_candidate_ema_unavailable_state["outstanding_symbols"] == ()

    # Cycle 2: ETH stays unselected and evaluates healthy while resting-order BTC fails 1h EMA.
    # First reject flat retirement -> checkpoint preserves ETH until admitted!
    stale_10.clear()
    bot10.open_orders[btc] = [
        {
            "id": "ord_btc_r20",
            "symbol": btc,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    bot10.active_symbols = [btc]
    real_emit_10 = pipe10.emit
    reject_flat_10 = {"enabled": True}

    def reject_flat_only_10(event, **kwargs):
        if (
            reject_flat_10["enabled"]
            and getattr(event, "event_type", None) == EventTypes.EMA_UNAVAILABLE
            and (getattr(event, "data", None) or {}).get("scope") == "flat_candidates"
        ):
            return None
        return real_emit_10(event, **kwargs)

    pipe10.emit = reject_flat_only_10
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot10, [btc, eth], bot10.PB_modes)
    assert pipe10.flush(timeout=2.0) is True
    assert eth in bot10._flat_candidate_ema_unavailable_state["published_unavailable_symbols"]

    # Cycle 3: Queue opens -> DEBUG flat retirement admits, smoke reports 1 unavailable (BTC only)!
    reject_flat_10["enabled"] = False
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot10, [btc, eth], bot10.PB_modes)
    assert pipe10.flush(timeout=2.0) is True
    assert pipe10.close(timeout=2.0) is True
    ema10_done = [e for e in struct10.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    retired_10 = [
        ev
        for ev in ema10_done
        if ev.data.get("scope") == "flat_candidates"
        and ev.data.get("transition") == "retired"
    ]
    assert len(retired_10) == 1
    assert retired_10[0].level == "debug"
    assert not any(ev.data.get("transition") == "cleared" for ev in ema10_done)
    smoke10, perf10 = replay("mon_r20_10", "bot_r20_10", ema10_done)
    assert smoke10["latest_unavailable_total"] == 1
    assert "recovered_total" not in smoke10
    assert perf10.get("recovered") is None
    assert "recovered_events" not in perf10
    assert perf10["latest"]["data"]["scope"] == "managed"
    assert perf10["latest"]["data"]["unavailable"] == [btc]

    # --- Case 11: Bot restart boundary expires pre-restart active EMA scope snapshots ---
    from live.event_bus import LiveEvent

    # Run 1: ETH fails as an unselected flat candidate -> emits flat_candidates/entered.
    failing_r1 = {eth}
    bot_r1, pipe_r1, struct_r1, _cons_r1 = make_bot("bot_restart", failing_r1)
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_r1, [eth], bot_r1.PB_modes)
    assert pipe_r1.flush(timeout=2.0) is True
    assert pipe_r1.close(timeout=2.0) is True
    run1_events = [e for e in struct_r1.events if e.event_type == EventTypes.EMA_UNAVAILABLE]
    assert len(run1_events) == 1

    # Run 2 (fresh bot instance with same monitor identity): emits bot.started, then
    # discovers a resting order on ETH while 1h EMA still fails (managed), then ETH recovers (managed/retired).
    failing_r2 = {eth}
    bot_r2, pipe_r2, struct_r2, _cons_r2 = make_bot("bot_restart", failing_r2)
    bot_r2.open_orders[eth] = [
        {
            "id": "ord_eth_restart",
            "symbol": eth,
            "position_side": "long",
            "side": "buy",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": False,
        }
    ]
    bot_r2.active_symbols = [eth]
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_r2, [eth], bot_r2.PB_modes)
    assert pipe_r2.flush(timeout=2.0) is True
    run2_mid_events = [
        e for e in struct_r2.events if e.event_type == EventTypes.EMA_UNAVAILABLE
    ]

    bot_started_ev = LiveEvent(
        event_type=EventTypes.BOT_STARTED,
        level="info",
        source="live",
        component="lifecycle",
        tags=("lifecycle",),
        exchange="bybit",
        user="bot_restart",
        status="succeeded",
        reason_code="bot_started",
        data={"exchange": "bybit", "user": "bot_restart"},
    )
    # Ending right at bot.started (healthy restart with no post-start EMA event):
    # historical counts stay 1, active smoke totals are 0, and perf omits stale pre-start `latest`!
    smoke_r_start, perf_r_start = replay(
        "mon_r22_start",
        "bot_restart",
        run1_events + [bot_started_ev],
    )
    assert smoke_r_start["total"] == 1
    assert smoke_r_start["latest_candidate_unavailable_total"] == 0
    assert smoke_r_start["latest_unavailable_total"] == 0
    assert perf_r_start["events"] == 1
    assert "latest" not in perf_r_start

    smoke_r_mid, perf_r_mid = replay(
        "mon_r22_mid",
        "bot_restart",
        run1_events + [bot_started_ev] + run2_mid_events,
    )
    # Historical total preserves both runs (2), while active latest counts ONLY ETH once (1)!
    assert smoke_r_mid["total"] == 2
    assert smoke_r_mid["latest_candidate_unavailable_total"] == 1
    assert smoke_r_mid["latest_unavailable_total"] == 1
    assert perf_r_mid["events"] == 2
    assert perf_r_mid["latest"]["data"]["scope"] == "managed"

    # Run 2 reevaluates ETH healthy -> managed retires -> smoke drops to 0, perf does NOT show old Run 1 flat warning!
    failing_r2.clear()
    clock["now"] += 10.0
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot_r2, [eth], bot_r2.PB_modes)
    assert pipe_r2.flush(timeout=2.0) is True
    assert pipe_r2.close(timeout=2.0) is True
    run2_all_events = [
        e for e in struct_r2.events if e.event_type == EventTypes.EMA_UNAVAILABLE
    ]
    smoke_r_done, perf_r_done = replay(
        "mon_r22_done",
        "bot_restart",
        run1_events + [bot_started_ev] + run2_all_events,
    )
    assert smoke_r_done["total"] == 2
    assert smoke_r_done["latest_candidate_unavailable_total"] == 0
    assert smoke_r_done["latest_unavailable_total"] == 0
    assert perf_r_done["events"] == 2
    assert perf_r_done["latest"]["data"]["scope"] == "managed"
    assert perf_r_done["latest"]["data"]["transition"] == "retired"


@pytest.mark.asyncio
async def test_held_position_swap_beyond_sample_limit_surfaces_console_and_text_warning(
    monkeypatch,
):
    """When a held position outside the 12-symbol sample fails while another outside-sample held
    position recovers, count and alphabetical top-12 stay equal; the scoped warning must still
    emit to console and text naming the newly affected held symbol, while subsequent unchanged
    cycles stay throttled until the throttle interval expires."""
    import queue
    import passivbot as pb_mod
    from live import event_bus, event_emitters
    from live.event_bus import (
        EventTypes,
        ListEventSink,
        LiveEventPipeline,
        format_ema_unavailable_console,
    )

    clock = {"now": 10_000.0, "utc_ms": 1_700_000_000_000}
    monkeypatch.setattr(event_emitters, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(event_bus.time, "time", lambda: clock["utc_ms"] / 1000.0)

    held_syms = [f"H{idx:02d}/USDT:USDT" for idx in range(1, 15)]
    sym_13 = held_syms[12]  # H13/USDT:USDT (13th, outside 12-symbol sample)
    sym_14 = held_syms[13]  # H14/USDT:USDT (14th, outside 12-symbol sample)
    failing_h1 = set(held_syms[:13])  # H01..H13 fail on cycle 1; H14 healthy

    span0, span1 = 10.0, 20.0
    span2 = (span0 * span1) ** 0.5
    bot = _BundleReproBot(
        held_syms[0],
        close_mode="value",
        projected_close_ema={span0: 100.0, span1: 100.0, span2: 100.0},
    )
    bot.exchange = "binance"
    bot.user = "test_user"
    bot.bot_id = "test_bot"
    bot.active_symbols = list(held_syms)
    bot.open_orders = {s: [] for s in held_syms}
    bot.positions = {
        s: {"long": {"size": 1.0, "price": 100.0}, "short": {"size": 0.0, "price": 0.0}}
        for s in held_syms
    }
    bot.has_position = lambda pside=None, symbol=None: (
        bool(bot.positions.get(symbol, {}).get(pside, {}).get("size", 0.0))
        if pside is not None
        else any(
            bool(v.get("size", 0.0)) for v in bot.positions.get(symbol, {}).values()
        )
    )
    bot.PB_modes = {
        "long": {s: "normal" for s in held_syms},
        "short": {},
    }
    mode_overrides = {"long": {}, "short": {}}
    now_ms = int(time.time() * 1000)
    bot.cm.get_last_refresh_ms = lambda _symbol: now_ms
    bot.cm.get_last_final_ts = lambda _symbol, timeframe=None: now_ms
    bot._candle_staleness_ms = lambda _symbol, now_ms=None: 0
    _enable_forager_required_ranking(bot)

    def strategy_params_with_h1(_pside, _symbol=None):
        params = _rust_strategy_params(
            log_range_ema_span_minutes=10.0,
            log_range_ema_span_1h_candles=3000.0,
        )
        params["entry"]["threshold_log_range_1h_slope"] = 1.0
        return params

    bot._strategy_params_to_rust_dict = strategy_params_with_h1

    async def get_ema_log_range(
        sym,
        span,
        tf=None,
        max_age_ms=60_000,
        allow_remote_fetch=True,
        allow_provisional_internal_gaps=None,
    ):
        if tf == "1h" and sym in failing_h1:
            return float("nan")
        return 0.01

    bot.cm.get_latest_ema_log_range = get_ema_log_range
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_held_beyond_sample"
    bot._emit_live_event = pb_mod.Passivbot._emit_live_event.__get__(bot, type(bot))
    bot._emit_ema_unavailable_event = (
        pb_mod.Passivbot._emit_ema_unavailable_event.__get__(bot, type(bot))
    )
    bot._current_live_event_cycle_id = (
        pb_mod.Passivbot._current_live_event_cycle_id.__get__(bot, type(bot))
    )

    structured = ListEventSink()
    console = ListEventSink()
    text = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        monitor_sinks=[],
        console_sink=console,
        text_sink=text,
    )

    def ema_events(sink):
        return [e for e in sink.events if e.event_type == EventTypes.EMA_UNAVAILABLE]

    try:
        # Cycle 1: H01..H13 fail (count=13, alphabetical top-12 = H01..H12).
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 1
        assert len(ema_events(console)) == 1
        assert len(ema_events(text)) == 1
        assert ema_events(structured)[0].data["action"] == "scope_consumers_in_rust"
        assert ema_events(structured)[0].data["candidate_unavailable"]["count"] == 13

        # Cycle 2 (10s later, inside 60s console throttle): H13 recovers and H14 fails.
        # Count is still 13 and alphabetical top-12 would still be H01..H12, yet console & text
        # must both receive a scoped warning explicitly surfacing newly affected H14.
        clock["now"] += 10.0
        clock["utc_ms"] += 10_000
        failing_h1.remove(sym_13)
        failing_h1.add(sym_14)
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 2
        assert len(ema_events(console)) == 2
        assert len(ema_events(text)) == 2
        c2_data = ema_events(console)[-1].data
        assert c2_data["action"] == "scope_consumers_in_rust"
        assert c2_data["transition"] == "changed"
        assert c2_data["candidate_unavailable"]["count"] == 13
        assert c2_data["candidate_unavailable"]["sample"][0] == sym_14
        c2_line = format_ema_unavailable_console(c2_data)
        assert "action=scope_consumers_in_rust" in c2_line
        assert "H14" in c2_line

        # Cycle 3 (10s later, unchanged H01..H12 + H14): structured still emitted, console & text throttled.
        clock["now"] += 10.0
        clock["utc_ms"] += 10_000
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 3
        assert len(ema_events(console)) == 2
        assert len(ema_events(text)) == 2

        # Cycle 4 (after 15m console throttle expires, unchanged): periodic warning resumes.
        clock["now"] += 905.0
        clock["utc_ms"] += 905_000
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 4
        assert len(ema_events(console)) == 3
        assert len(ema_events(text)) == 3

        # Cycle 5 (10s later): all held positions recover -> managed scope retires (debug-only).
        clock["now"] += 10.0
        clock["utc_ms"] += 10_000
        failing_h1.clear()
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 5
        assert ema_events(structured)[-1].data["scope"] == "managed"
        assert ema_events(structured)[-1].data["transition"] == "retired"
        assert len(ema_events(console)) == 3
        assert len(ema_events(text)) == 3

        # Cycle 6 (10s later, still within 15m console throttle): a new outage begins with the
        # same count (13) and alphabetical top-12 (H01..H12 + H14). Must emit `entered` and reach
        # both console and text immediately rather than being suppressed by the prior outage.
        clock["now"] += 10.0
        clock["utc_ms"] += 10_000
        failing_h1.update(held_syms[:12] + [sym_14])
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 6
        assert len(ema_events(console)) == 4
        assert len(ema_events(text)) == 4
        c6_data = ema_events(console)[-1].data
        assert c6_data["action"] == "scope_consumers_in_rust"
        assert c6_data["transition"] == "entered"
        assert c6_data["candidate_unavailable"]["count"] == 13

        # Cycle 7 (10s later, unchanged new outage): structured emitted, console & text throttled.
        clock["now"] += 10.0
        clock["utc_ms"] += 10_000
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 7
        assert "transition" not in ema_events(structured)[-1].data
        assert len(ema_events(console)) == 4
        assert len(ema_events(text)) == 4

        # Cycle 8 (10s later): all recover, but queue.Full rejects the managed retirement record!
        # Active scope clears while published remains populated for retirement retry.
        orig_put_nowait = bot._live_event_pipeline._queue.put_nowait
        reject_mode = {"kind": "retired"}

        def flaky_put_nowait(item):
            ev = getattr(item, "event", item)
            if getattr(ev, "event_type", None) == EventTypes.EMA_UNAVAILABLE:
                data = getattr(ev, "data", None) or {}
                if (
                    reject_mode["kind"] == "retired"
                    and data.get("scope") == "managed"
                    and data.get("transition") == "retired"
                ):
                    raise queue.Full()
                if (
                    reject_mode["kind"] == "entered"
                    and data.get("scope") == "managed"
                    and data.get("transition") == "entered"
                ):
                    raise queue.Full()
            return orig_put_nowait(item)

        bot._live_event_pipeline._queue.put_nowait = flaky_put_nowait
        clock["now"] += 10.0
        clock["utc_ms"] += 10_000
        failing_h1.clear()
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert bot._managed_ema_unavailable_symbols == set()
        assert bot._managed_ema_unavailable_published == set(held_syms[:12] + [sym_14])
        assert len(ema_events(structured)) == 7
        assert len(ema_events(console)) == 4
        assert len(ema_events(text)) == 4

        # Cycle 9 (10s later): SAME 13 symbols fail again, and first queue rejects `entered` too.
        # Pending `entered` must be retained until admission succeeds.
        reject_mode["kind"] = "entered"
        clock["now"] += 10.0
        clock["utc_ms"] += 10_000
        failing_h1.update(held_syms[:12] + [sym_14])
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert bot._managed_ema_unavailable_pending_entered is True
        assert len(ema_events(structured)) == 7
        assert len(ema_events(console)) == 4
        assert len(ema_events(text)) == 4

        # Cycle 10 (10s later): queue opens -> SAME 13 symbols must emit `entered` to both sinks!
        reject_mode["kind"] = None
        bot._live_event_pipeline._queue.put_nowait = orig_put_nowait
        clock["now"] += 10.0
        clock["utc_ms"] += 10_000
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert bot._managed_ema_unavailable_pending_entered is False
        assert len(ema_events(structured)) == 8
        assert len(ema_events(console)) == 5
        assert len(ema_events(text)) == 5
        c10_data = ema_events(console)[-1].data
        assert c10_data["action"] == "scope_consumers_in_rust"
        assert c10_data["transition"] == "entered"
        assert c10_data["candidate_unavailable"]["count"] == 13

        # Cycle 11 (10s later, unchanged same 13 symbols): structured emitted, console & text throttled.
        clock["now"] += 10.0
        clock["utc_ms"] += 10_000
        await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, held_syms, mode_overrides)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 9
        assert "transition" not in ema_events(structured)[-1].data
        assert len(ema_events(console)) == 5
        assert len(ema_events(text)) == 5
    finally:
        assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.fixture
def held_hour_bundle(tmp_path, monkeypatch):
    from passivbot import Passivbot

    symbol = "COIN/USDT:USDT"
    bot = _BundleReproBot(symbol, close_mode="value", entry_h1_span_hours=4.0)
    bot.cm = cm = _make_cm(tmp_path)
    bot.positions[symbol]["long"]["size"] = 1.0
    bot.has_position = lambda **kwargs: bool(bot.positions[symbol]["long"]["size"])
    hour = ONE_HOUR_MS
    monkeypatch.setattr(cm, "_now_ms", lambda: 10 * hour + 20_000)
    native = np.array([
        (i * hour, 1, 1.01 + i * 0.01, 1, 1, 1) for i in range(10)
    ], dtype=CANDLE_DTYPE)
    minutes = np.array([
        (9 * hour + i * ONE_MIN_MS, 1, 1.01, 1, 1, 1) for i in range(60)
    ], dtype=CANDLE_DTYPE)
    minutes["h"][23] = native["h"][-1]
    cm._cache[symbol] = minutes
    reads = []

    async def bundle(hourly):
        async def read(sym, *, timeframe, allow_remote_fetch, **kwargs):
            if timeframe != "1h":
                return minutes.copy()
            reads.append(allow_remote_fetch)
            return await hourly(
                sym, timeframe=timeframe, allow_remote_fetch=allow_remote_fetch, **kwargs
            )

        monkeypatch.setattr(cm, "get_candles", read)
        result = await Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)
        return result[3][symbol]

    return bot, native, reads, bundle


@pytest.mark.asyncio
async def test_only_held_hourly_strategy_can_consume_minute_rollup(held_hour_bundle):
    bot, native, reads, bundle = held_hour_bundle
    events = []
    bot._emit_live_event = lambda kind, **kw: events.append(kw["data"])

    published = False

    async def hourly(sym, **kwargs):
        return native if published else native[:-1]

    bot.positions[bot.symbol]["long"]["size"] = 0.0
    assert await bundle(hourly) == {}
    bot.positions[bot.symbol]["long"]["size"] = 1.0
    preview = await bundle(hourly)
    assert preview[4.0] > 0
    assert await bundle(hourly) == preview
    uses = [row["held_hour_rollups"] for row in events if "held_hour_rollups" in row]
    assert [row["sample"][0]["consecutive"] for row in uses] == [1, 2]
    published = True
    assert await bundle(hourly) == pytest.approx(preview)
    assert bot._held_hour_rollup_counts == {}


@pytest.mark.asyncio
async def test_held_hour_budget_already_expired_stays_local(held_hour_bundle):
    bot, native, reads, bundle = held_hour_bundle

    async def hourly(sym, **kwargs):
        return native[:-1]

    with bot.cm.remote_fetch_budget(1.0):
        bot.cm._remote_fetch_deadline.set(0.0)
        assert (await bundle(hourly))[4.0] > 0
    assert reads == [False]


@pytest.mark.asyncio
async def test_held_hour_cooldown_does_not_block_local_preview(held_hour_bundle):
    from candlestick_manager import OhlcvFetchCooldown

    bot, native, reads, bundle = held_hour_bundle
    await bot.cm._set_global_rate_limit(60.0)
    backoff = bot.cm._rate_limit_until

    async def hourly(sym, *, allow_remote_fetch, **kwargs):
        if allow_remote_fetch:
            raise OhlcvFetchCooldown
        return native[:-1]

    assert (await bundle(hourly))[4.0] > 0
    assert reads == [True, False]
    assert bot.cm._rate_limit_until == backoff


def _hourly_close(symbol, spans):
    import passivbot_rust as pbr

    payload = _make_orchestrator_payload(
        symbol, [(span, 30.0) for span in (10.0, math.sqrt(200), 20.0)], [], []
    )
    row = payload["symbols"][0]
    row["emas"]["h1"]["log_range"] = sorted(spans.items())
    row["long"]["position"] = {"size": 1.0, "price": 30.0}
    params = row["long"]["strategy_params"]
    params["log_range_ema_span_1h_candles"] = 4.0
    params["close"]["threshold_log_range_1h_slope"] = 1.0
    orders = json.loads(pbr.compute_ideal_orders_json(json.dumps(payload)))["orders"]
    closes = [order for order in orders if "close" in order["order_type"]]
    assert closes
    return closes


@pytest.mark.asyncio
async def test_held_hour_timeout_uses_persisted_prefix_then_native(held_hour_bundle, monkeypatch):
    bot, native, reads, bundle = held_hour_bundle
    cm, symbol = bot.cm, bot.symbol
    # Exercise native shard persistence, including a partial page before expiry.
    cm.exchange = object()
    starts = []

    async def fetch(sym, since, until, *, on_batch, **kwargs):
        starts.append((since, until))
        rows = native[(native["ts"] >= since) & (native["ts"] < until)]
        if len(starts) == 1:
            on_batch(rows[:-1])
            cm._remote_fetch_deadline.set(0.0)
            cm._remote_fetch_time_remaining()
        return rows

    monkeypatch.setattr(cm, "_fetch_ohlcv_paginated", fetch)
    hourly = cm.get_candles
    minutes_before = cm._cache[symbol].copy()
    preview = await bundle(hourly)
    assert reads == [True, False]
    assert len(starts) == 1
    assert bot._held_hour_rollup_counts == {symbol: (9 * ONE_HOUR_MS, 1)}
    assert (symbol, ("log_range", 4.0, str(ONE_HOUR_MS))) not in cm._ema_bias_state
    assert not any(key[2] == str(ONE_HOUR_MS) for key in cm._ema_cache[symbol])
    assert not any(key[2] == str(ONE_HOUR_MS) for key in cm._ema_inputs[symbol])
    np.testing.assert_array_equal(cm._cache[symbol], minutes_before)
    persisted = cm._load_from_disk(symbol, 0, 9 * ONE_HOUR_MS, timeframe="1h")
    np.testing.assert_array_equal(persisted, native[2:-1])

    cm._cache[symbol]["h"][23] = 2.0  # would change a second preview
    recovered = await bundle(hourly)
    assert reads == [True, False, True, True]
    assert len(starts) == 2  # Revalidation uses the persisted rows.
    assert bot._held_hour_rollup_counts == {}
    assert recovered == pytest.approx(preview)
    assert _hourly_close(symbol, preview) == _hourly_close(symbol, recovered)
    assert _hourly_close(symbol, preview) != _hourly_close(symbol, {4.0: 0.0})


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["local_preview", "retry_preview", "retry_native", "local_native"])
async def test_held_hour_transient_timeout(held_hour_bundle, recovery):
    bot, native, reads, bundle = held_hour_bundle
    deadlines = []

    async def hourly(sym, **kwargs):
        deadlines.append(bot.cm._remote_fetch_deadline.get())
        if len(reads) == 1:
            raise TimeoutError
        if len(reads) == 2 and recovery.startswith("retry"):
            return native[:0]
        return native if recovery.endswith("native") else native[:-1]

    assert (await bundle(hourly))[4.0] > 0
    assert reads == ([True, False, True] if recovery.startswith("retry") else [True, False])
    assert len(set(deadlines)) == 1 and deadlines[0] is not None
    assert bool(getattr(bot, "_held_hour_rollup_counts", {})) == recovery.endswith("preview")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure,expected_reads",
    [
        ("normal", [True, True]),
        ("timeout", [True, False, True]),
        ("expired", [True, False]),
        ("wide_read_failed", [True, False, True, True]),
    ],
)
async def test_held_hour_keeps_narrow_span_when_wider_missing(
    held_hour_bundle, failure, expected_reads
):
    bot, native, reads, bundle = held_hour_bundle
    symbol = bot.symbol
    bot.PB_modes["short"][symbol] = "normal"
    bot.positions[symbol]["short"]["size"] = -1.0
    original = bot._strategy_params_to_rust_dict

    def params(pside, symbol=None):
        values = original(pside, symbol)
        if pside == "short":
            values["log_range_ema_span_1h_candles"] = 12.0
        return values

    bot._strategy_params_to_rust_dict = params

    async def hourly(sym, *, allow_remote_fetch, start_ts, **kwargs):
        if failure == "wide_read_failed":
            if start_ts < 0:
                raise TimeoutError
        elif failure != "normal" and allow_remote_fetch:
            assert start_ts < 0  # retry only the wide span
            if failure == "expired":
                bot.cm._remote_fetch_deadline.set(0.0)
            raise TimeoutError
        return native[:-1]

    result = await bundle(hourly)
    assert set(result) == {4.0} and math.isfinite(result[4.0])
    assert symbol in bot._orchestrator_allow_missing_strategy_inputs_symbols
    assert reads == expected_reads
    assert bot._held_hour_rollup_counts == {symbol: (9 * ONE_HOUR_MS, 1)}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing", "duplicate", "synthetic", "invalid", "nan", "late", "history", "flat"])
async def test_held_hour_expired_rejects_unproven_preview(held_hour_bundle, case):
    bot, native, reads, bundle = held_hour_bundle
    cm, symbol = bot.cm, bot.symbol
    minutes = cm._cache[symbol]
    if case == "missing":
        cm._cache[symbol] = np.delete(minutes, 5)
    elif case == "duplicate":
        minutes["ts"][5] = minutes["ts"][4]
    elif case == "synthetic":
        cm._synthetic_timestamps[symbol] = {minutes["ts"][5]}
    elif case == "invalid":
        minutes["l"][5] = 2.0
    elif case == "nan":
        minutes["h"][5] = math.nan
    elif case == "late":
        cm._now_ms = lambda: 10 * ONE_HOUR_MS + 120_000
    elif case == "flat":
        bot.positions[symbol]["long"]["size"] = 0.0

    async def hourly(sym, **kwargs):
        if len(reads) == 1:
            cm._remote_fetch_deadline.set(0.0)
            raise TimeoutError
        return native[:-2] if case == "history" else native[:-1]

    assert await bundle(hourly) == {}
    assert not getattr(bot, "_held_hour_rollup_counts", {})
    if case != "flat":
        assert reads == [True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["cancel", "shutdown", "malformed", "bad_local", "bad_retry"])
async def test_held_hour_recovery_propagates_errors(held_hour_bundle, case):
    bot, native, reads, bundle = held_hour_bundle

    async def hourly(sym, **kwargs):
        if case == "cancel":
            raise asyncio.CancelledError
        if case == "shutdown":
            bot.stop_signal_received = True
            raise TimeoutError
        if case.startswith("bad_") and len(reads) == 1:
            raise TimeoutError
        if case == "bad_retry" and len(reads) == 2:
            return native[:0]
        raise ValueError("malformed hourly data")

    with pytest.raises(asyncio.CancelledError if case in {"cancel", "shutdown"} else ValueError):
        await bundle(hourly)
    assert len(reads) == {"bad_local": 2, "bad_retry": 3}.get(case, 1)


@pytest.mark.asyncio
async def test_paced_hourly_preparation_rotates_held_fetches_without_losing_symbols(
    held_hour_bundle, monkeypatch
):
    from passivbot import Passivbot

    bot, native, _, _ = held_hour_bundle
    symbols = ["A", "B", "C"]
    bot._get_fetch_delay_seconds = lambda: 0.1
    bot.positions = {
        s: {"long": {"size": float(s != "A")}, "short": {"size": 0.0}} for s in symbols
    }
    bot.has_position = Passivbot.has_position.__get__(bot)
    bot.open_orders = {"A": [{"position_side": "long", "reduce_only": False}]}
    bot.PB_modes = {"long": dict.fromkeys(symbols, "normal"), "short": {}}
    bot.config["bot"]["short"]["enabled"] = False
    attempts = []

    async def read(symbol, *, timeframe, allow_remote_fetch, **kwargs):
        if timeframe != "1h":
            return bot.cm._cache[bot.symbol].copy()
        if allow_remote_fetch:
            bot.cm._remote_fetch_time_remaining()
            attempts.append(symbol)
            bot.cm._remote_fetch_deadline.set(0.0)
            raise TimeoutError
        return native.copy()

    monkeypatch.setattr(bot.cm, "get_candles", read)
    for first in ("B", "C", "B"):
        attempts.clear()
        result = await Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
        assert attempts == [first]
        assert set(result[3]) == set(symbols)
        assert all(math.isfinite(result[3][s][4.0]) for s in ("B", "C"))


@pytest.mark.asyncio
async def test_paced_held_tails_share_one_turn_before_history(held_hour_bundle, monkeypatch):
    from passivbot import Passivbot

    bot, native, _, _ = held_hour_bundle
    cm = bot.cm
    cm.exchange = object()
    symbols = ["A", "B", "C", "D"]
    bot.positions = {s: {"long": {"size": 1.0}, "short": {"size": 0.0}} for s in symbols}
    bot.has_position = Passivbot.has_position.__get__(bot)
    bot.open_orders = {}
    bot.PB_modes = {"long": dict.fromkeys(symbols, "normal"), "short": {}}
    bot.config["bot"]["short"]["enabled"] = False
    bot._get_fetch_delay_seconds = lambda: 0.2
    for s in symbols:
        cm._cache[s] = cm._cache[bot.symbol].copy()
        cm._persist_batch(s, native[2:-1], timeframe="1h")
    cm._cache["C"] = np.delete(cm._cache["C"], 7)
    cm._record_verified_gap("C", 9 * ONE_HOUR_MS + 7 * ONE_MIN_MS, 9 * ONE_HOUR_MS + 7 * ONE_MIN_MS)
    calls, reads, deadlines = [], [], []
    original_read = cm.get_candles
    published = False

    async def read(symbol, **kwargs):
        if kwargs["timeframe"] == "1h":
            reads.append(symbol)
            return await original_read(symbol, **kwargs)
        if symbol == "A" and not published and "repair" not in calls:
            calls.append("repair")
            cm._remote_fetch_deadline.set(0.0)
        return cm._cache[symbol].copy()

    async def fetch(symbol, since, until, *, timeframe, single_page, **kwargs):
        assert timeframe == "1h" and single_page
        assert (since, until) == (8 * ONE_HOUR_MS, 10 * ONE_HOUR_MS)
        calls.append(symbol)
        deadlines.append(cm._remote_fetch_deadline.get())
        return native[-2:] if published or symbol in ("A", "B") else native[-2:-1]

    monkeypatch.setattr(cm, "get_candles", read)
    monkeypatch.setattr(cm, "_fetch_ohlcv_paginated", fetch)
    result = await Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert calls == [*symbols, "repair"]
    assert reads == symbols * 2  # Revalidate shared disk rows without a second request.
    assert len(set(deadlines)) == 1 and deadlines[0] is not None
    assert result[3]["C"] == {}
    assert bot._held_hour_rollup_counts == {"D": (9 * ONE_HOUR_MS, 1)}
    for symbol in ("A", "B", "D"):
        assert result[3][symbol][4.0] == pytest.approx(result[3]["A"][4.0])
    assert all(result[0][s] for s in symbols)
    published = True
    calls.clear()
    recovered = await Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert calls == ["C", "D"]
    assert recovered[3]["C"] == pytest.approx(result[3]["A"])
    assert not bot._held_hour_rollup_counts


@pytest.mark.asyncio
async def test_paced_held_tail_defers_older_holes_without_repeating_empty_tail(
    held_hour_bundle, monkeypatch
):
    from passivbot import Passivbot

    bot, native, _, _ = held_hour_bundle
    symbol, cm = bot.symbol, bot.cm
    cm.exchange = object()
    cm._persist_batch(symbol, native[5:-1], timeframe="1h")
    bot._get_fetch_delay_seconds = lambda: 0.2
    calls = []

    async def fetch(sym, since, until, *, single_page=False, **kwargs):
        calls.append((since // ONE_HOUR_MS, until // ONE_HOUR_MS, single_page))
        return native[-2:-1] if single_page else native[2:6]

    original = cm.get_candles

    async def read(sym, **kwargs):
        if kwargs["timeframe"] == "1h":
            return await original(sym, **kwargs)
        return cm._cache[symbol].copy()

    monkeypatch.setattr(cm, "_fetch_ohlcv_paginated", fetch)
    monkeypatch.setattr(cm, "get_candles", read)
    result = await Passivbot._load_orchestrator_ema_bundle(bot, [symbol], bot.PB_modes)
    assert calls == [(8, 10, True), (2, 6, False)]
    assert math.isfinite(result[3][symbol][4.0])
    assert bot._held_hour_rollup_counts == {symbol: (9 * ONE_HOUR_MS, 1)}


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["rollover", "correction"])
async def test_held_turn_rechecks_hour_and_native_corrections(held_hour_bundle, monkeypatch, change):
    bot, native, _, _ = held_hour_bundle
    cm = bot.cm
    reads = []

    async def read(symbol, **kwargs):
        reads.append(kwargs["end_ts"])
        if len(reads) == 1:
            return native.copy()
        return native[:0]

    monkeypatch.setattr(cm, "get_candles", read)
    turn = await cm.prepare_held_hour(bot.symbol, 4.0, max_age_ms=600_000)
    if change == "rollover":
        cm._now_ms = lambda: 11 * ONE_HOUR_MS
    else:
        cm._invalidate_ema_cache(bot.symbol, timeframe="1h")
    result = await cm.get_latest_ema_metric_spans(
        bot.symbol, {"log_range": [4.0]}, timeframe="1h", held_hour_turn=turn
    )
    assert math.isnan(result["log_range"][4.0])
    assert len(reads) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [False, True])
async def test_held_turn_rechecks_sibling_hour_write(held_hour_bundle, tmp_path, missing):
    bot, native, _, _ = held_hour_bundle
    cm, symbol = bot.cm, bot.symbol

    class Exchange:
        async def fetch_ohlcv(self, *args, **kwargs):
            return []

    cm.exchange = Exchange()
    cm._persist_batch(symbol, native[:-1] if missing else native, timeframe="1h")
    turn = await cm.prepare_held_hour(symbol, 4.0, max_age_ms=600_000)
    with _make_cm(tmp_path) as writer:
        writer._now_ms = cm._now_ms
        updated = native[-1:].copy()
        updated["h"] = 4.0
        writer._persist_batch(symbol, updated, timeframe="1h")

    async def read(prepared):
        result = await cm.get_latest_ema_metric_spans(
            symbol, {"log_range": [4.0]}, timeframe="1h", held_hour_turn=prepared
        )
        return result["log_range"][4.0]

    prepared = await read(turn)
    canonical = await read(None)
    assert canonical > 0.4
    assert prepared == pytest.approx(canonical)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["network", "rate_limit", "persistent"])
async def test_failed_held_hour_turn_allows_normal_recovery_after_other_symbols(
    held_hour_bundle, monkeypatch, failure
):
    from ccxt.base.errors import NetworkError, RateLimitExceeded
    from passivbot import Passivbot

    bot, native, _, _ = held_hour_bundle
    cm = bot.cm
    symbols = ["A", "B"]
    bot.positions = {s: {"long": {"size": 1.0}, "short": {"size": 0.0}} for s in symbols}
    bot.has_position = Passivbot.has_position.__get__(bot)
    bot.open_orders = {}
    bot.PB_modes = {"long": dict.fromkeys(symbols, "normal"), "short": {}}
    bot.config["bot"]["short"]["enabled"] = False
    bot._get_fetch_delay_seconds = lambda: 0.2
    calls, waits = [], []

    class Exchange:
        async def fetch_ohlcv(self, symbol, *, timeframe, **kwargs):
            assert timeframe == "1h"
            calls.append(symbol)
            if symbol == "A" and (len(calls) == 1 or failure == "persistent"):
                if failure == "rate_limit":
                    raise RateLimitExceeded("429")
                raise NetworkError("temporary failure")
            return native[-2:].tolist()

    cm.exchange = Exchange()
    for symbol in symbols:
        cm._persist_batch(symbol, native[2:-1], timeframe="1h")
        # No complete 60-minute preview to conceal a blocked native retry.
        cm._cache[symbol] = np.delete(cm._cache[bot.symbol], 7)
    original = cm.get_candles

    async def read(symbol, **kwargs):
        if kwargs["timeframe"] == "1h":
            return await original(symbol, **kwargs)
        return cm._cache[symbol].copy()

    async def sleep(delay, *, stage):
        if stage == "rate_limit_backoff":
            waits.append((list(calls), delay))
            cm._rate_limit_until = 0.0

    monkeypatch.setattr(cm, "get_candles", read)
    monkeypatch.setattr(cm, "_sleep_interruptible", sleep)
    result = await Passivbot._load_orchestrator_ema_bundle(bot, symbols, bot.PB_modes)
    assert math.isfinite(result[3]["B"][4.0])
    if failure == "persistent":
        assert calls == ["A", "B"] + ["A"] * 5
        assert result[3]["A"] == {}
        assert cm._rest_failure_deadlines
    else:
        assert calls == ["A", "B", "A"]
        assert result[3]["A"] == pytest.approx(result[3]["B"])
        assert not cm._rest_failure_deadlines
    if failure == "rate_limit":
        assert len(waits) == 1 and waits[0][0] == ["A"] and 0 < waits[0][1] <= 5
    else:
        assert not waits
