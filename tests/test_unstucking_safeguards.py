import json
import logging
import math
import sys
import types
from unittest.mock import AsyncMock

import pytest
import numpy as np
import passivbot_rust as native_pbr
from passivbot_exceptions import FatalBotException
from utils import utc_ms


def _active_market() -> dict:
    return {"active": True, "maker": 0.0002, "taker": 0.00055}


def _empty_orchestrator_output(input_json: str) -> str:
    payload = json.loads(input_json)
    global_bot_params = payload.get("global", {}).get("global_bot_params", {})
    symbol_states = []
    close_availability = []
    for symbol in payload.get("symbols", []):
        row = {"symbol_idx": symbol["symbol_idx"]}
        for pside in ("long", "short"):
            input_mode = symbol[pside].get("mode")
            position_size = float(symbol[pside]["position"]["size"])
            has_position = position_size != 0.0
            selection_effective_mode = (
                "normal"
                if input_mode is None
                or (input_mode == "graceful_stop" and has_position)
                else input_mode
            )
            side_params = global_bot_params[pside]
            global_side_enabled = (
                payload["global"]["side_activation"][pside]
                and float(side_params["total_wallet_exposure_limit_ratio"]) > 0.0
                and int(side_params["n_positions"]) > 0
            )
            if has_position and input_mode not in {"panic", "manual"}:
                close_availability.append({
                    "symbol_idx": symbol["symbol_idx"], "pside": pside,
                    "status": "evaluated_none", "degraded_threshold_only": False,
                    "entries_suppressed": False,
                    "entry_status": (
                        "evaluated" if global_side_enabled and input_mode != "tp_only"
                        else "not_requested"
                    ),
                })
            effective_mode = selection_effective_mode
            symbol_side_eligible = (
                bool(symbol.get("tradable", False))
                and float(symbol[pside]["bot_params"]["wallet_exposure_limit_ratio"]) != 0.0
            )
            active = symbol_side_eligible and (
                (has_position and selection_effective_mode != "manual")
                or (
                    not has_position
                    and global_side_enabled
                    and selection_effective_mode == "normal"
                )
            )
            row[pside] = {
                "input_mode": input_mode,
                "effective_mode": effective_mode,
                "active": active,
                "allow_initial": active and global_side_enabled and effective_mode == "normal",
            }
        symbol_states.append(row)
    return json.dumps(
        {
            "orders": [],
            "diagnostics": {
                "warnings": [],
                "symbol_states": symbol_states,
                "close_availability": close_availability,
                "loss_gate_blocks": [],
                "close_allocations": [],
                "min_effective_cost_blocks": [],
                "forager_selections": [],
            },
        }
    )


def _single_symbol_orchestrator_output(
    *, orders=None, include_loss_gate_blocks=True, **diagnostics
) -> str:
    diagnostics_payload = {
        "warnings": [],
        "symbol_states": [
            {
                "symbol_idx": 0,
                "long": {
                    "input_mode": None,
                    "effective_mode": "normal",
                    "active": True,
                    "allow_initial": True,
                },
                "short": {
                    "input_mode": "manual",
                    "effective_mode": "manual",
                    "active": False,
                    "allow_initial": False,
                },
            }
        ],
        **diagnostics,
    }
    if include_loss_gate_blocks:
        diagnostics_payload.setdefault("loss_gate_blocks", [])
    diagnostics_payload.setdefault("close_allocations", [])
    diagnostics_payload.setdefault("min_effective_cost_blocks", [])
    diagnostics_payload.setdefault("forager_selections", [])
    return json.dumps(
        {
            "orders": [] if orders is None else orders,
            "diagnostics": diagnostics_payload,
        }
    )


def _single_symbol_orchestrator_output_with_duplicate_orders() -> str:
    valid_output = _single_symbol_orchestrator_output()
    return '{"orders":[{"malformed":true}],' + valid_output[1:]


def _make_mock_pbr():
    module = types.ModuleType("passivbot_rust")

    def _get_strategy_kinds():
        return ["trailing_martingale"]

    module.get_strategy_kinds = _get_strategy_kinds

    def _calc_auto_unstuck_allowance_v9(balance, loss_pct, twel, drawdown):
        from v9_risk_reference import allowance, f32, mul

        return allowance(balance, mul(f32(loss_pct), f32(twel)), f32(drawdown))

    module.calc_auto_unstuck_allowance_v9 = _calc_auto_unstuck_allowance_v9
    module.calc_wallet_exposure = (
        lambda c_mult, balance, size, price: abs(size) * price / max(balance, 1e-6)
    )
    module.calc_min_entry_qty = lambda *args, **kwargs: 0.0
    module.calc_min_entry_qty_py = lambda *args, **kwargs: 0.0
    module.qty_to_cost = lambda qty, price, c_mult: abs(qty) * price * c_mult
    module.cost_to_qty = lambda *args, **kwargs: 0.0
    module.round_dn = lambda value, step: value
    module.round_up = lambda value, step: value
    module.round_dynamic = lambda value, sig: value
    module.calc_pnl_long = (
        lambda entry_price, close_price, qty, c_mult: (close_price - entry_price) * qty
    )
    module.calc_pnl_short = (
        lambda entry_price, close_price, qty, c_mult: (entry_price - close_price) * qty
    )
    module.calc_signed_entry_distance_fraction = lambda *args, **kwargs: 0.0
    module.calc_abs_relative_difference_fraction = lambda price, reference: price - reference
    module.calc_order_price_gap_fraction = lambda side, price, market: (
        (0.0 if not market else (1 - price / market))
        if str(side).lower() in ("buy", "long")
        else (0.0 if not market else (price / market - 1))
    )
    module.round_ = lambda value, step: value
    module.compute_ideal_orders_json = lambda *_args, **_kwargs: "{}"
    module.trailing_bundle_default_py = lambda: (0.0, 0.0, 0.0, 0.0)

    def _update_trailing_bundle_py(highs, lows, closes, bundle=None):
        del bundle
        if len(highs) == 0:
            return module.trailing_bundle_default_py()
        min_since_open = float(min(lows))
        max_since_open = float(max(highs))
        min_idx = min(range(len(lows)), key=lambda idx: lows[idx])
        max_idx = max(range(len(highs)), key=lambda idx: highs[idx])
        max_since_min = float(max(closes[min_idx:])) if len(closes[min_idx:]) else 0.0
        min_since_max = float(min(lows[max_idx:])) if len(lows[max_idx:]) else 0.0
        return (min_since_open, max_since_min, max_since_open, min_since_max)

    module.update_trailing_bundle_py = _update_trailing_bundle_py

    def _get_strategy_spec(strategy_kind="trailing_martingale"):
        normalized = str(strategy_kind or "trailing_martingale").strip().lower()
        if normalized not in {"trailing_martingale", "ema_anchor"}:
            raise ValueError(f"unsupported strategy kind {normalized!r}")
        defaults = {
            "ema_span_0_minutes": 1.0,
            "ema_span_1_minutes": 2.0,
            "entry_log_range_ema_span_1h_candles": 0.0,
            "entry_log_range_ema_span_minutes": 60.0,
            "entry_grid_threshold_base": 0.0,
            "entry_initial_qty_fraction": 0.0,
            "entry_grid_reentry_qty_multiplier": 1.0,
            "entry_log_range_1h_slope": 0.0,
            "entry_log_range_1m_slope": 0.0,
            "entry_exposure_ratio_slope": 0.0,
            "entry_initial_ema_distance_fraction": 0.0,
            "entry_trailing_reentry_qty_multiplier": 0.0,
            "entry_trailing_retracement_base": 0.0,
            "entry_trailing_threshold_base": 0.0,
            "entry.retracement_base": 0.0,
            "close_grid_qty_fraction": 0.0,
            "close_trailing_qty_fraction": 0.0,
            "close_trailing_retracement_base": 0.0,
            "close_trailing_threshold_base": 0.0,
            "close.retracement_base": 0.0,
        }
        parameters = []
        for pside in ("long", "short"):
            for key, default in defaults.items():
                parts = [part for part in key.split(".") if part]
                name = "_".join(parts)
                parameters.append(
                    {
                        "side": pside,
                        "name": name,
                        "optimize_key": f"{pside}_{name}",
                        "config_path": ["strategy", pside, *parts],
                        "default": default,
                        "bounds": [default, default],
                    }
                )
        return {
            "defaults": {
                "long": {"ema_span_0_minutes": 1.0, "ema_span_1_minutes": 1.0},
                "short": {"ema_span_0_minutes": 1.0, "ema_span_1_minutes": 1.0},
            },
            "optimize_bounds": {
                "long_ema_span_0_minutes": [1.0, 1440.0, 1.0],
                "long_ema_span_1_minutes": [1.0, 1440.0, 1.0],
                "short_ema_span_0_minutes": [1.0, 1440.0, 1.0],
                "short_ema_span_1_minutes": [1.0, 1440.0, 1.0],
            },
            "parameters": parameters,
            "strategy_kind": normalized,
        }

    module.get_strategy_spec = _get_strategy_spec
    module.get_strategy_kinds = lambda: ["trailing_martingale", "ema_anchor"]

    def _get_order_id_type_from_string(name: str) -> int:
        mapping = {
            "close_unstuck_long": 0x1234,
            "close_unstuck_short": 0x1235,
            "close_panic_long": 0x1240,
            "close_panic_short": 0x1241,
            "empty": 0x0000,
        }
        return mapping.get(name, 0x9999)

    def _order_type_id_to_snake(type_id: int) -> str:
        mapping = {
            0x1234: "close_unstuck_long",
            0x1235: "close_unstuck_short",
            0x1240: "close_panic_long",
            0x1241: "close_panic_short",
            0x0000: "empty",
        }
        return mapping.get(type_id, "other")

    module.get_order_id_type_from_string = _get_order_id_type_from_string
    _canonical_order_types = [
        "entry_initial_normal_long",
        "entry_initial_partial_long",
        "entry_trailing_normal_long",
        "entry_trailing_cropped_long",
        "entry_grid_normal_long",
        "entry_grid_cropped_long",
        "entry_grid_inflated_long",
        "close_grid_long",
        "close_trailing_long",
        "close_unstuck_long",
        "close_auto_reduce_twel_long",
        "entry_initial_normal_short",
        "entry_initial_partial_short",
        "entry_trailing_normal_short",
        "entry_trailing_cropped_short",
        "entry_grid_normal_short",
        "entry_grid_cropped_short",
        "entry_grid_inflated_short",
        "close_grid_short",
        "close_trailing_short",
        "close_unstuck_short",
        "close_auto_reduce_twel_short",
        "close_panic_long",
        "close_panic_short",
        "close_auto_reduce_wel_long",
        "close_auto_reduce_wel_short",
        "entry_ema_anchor_long",
        "close_ema_anchor_long",
        "entry_ema_anchor_short",
        "close_ema_anchor_short",
    ]
    _canonical_order_type_id_base = 0x2000
    _canonical_order_type_ids = {
        name: _canonical_order_type_id_base + type_id
        for type_id, name in enumerate(_canonical_order_types)
    }

    def _order_type_snake_to_id(name: str) -> int:
        if name not in _canonical_order_type_ids:
            raise ValueError("unknown order type name")
        return _canonical_order_type_ids[name]

    def _canonical_order_type_id_to_snake(type_id: int) -> str:
        legacy_name = _order_type_id_to_snake(type_id)
        if legacy_name != "other":
            return legacy_name
        canonical_idx = type_id - _canonical_order_type_id_base
        if not 0 <= canonical_idx < len(_canonical_order_types):
            raise ValueError("unknown order type id")
        return _canonical_order_types[canonical_idx]

    module.order_type_snake_to_id = _order_type_snake_to_id
    module.order_type_id_to_snake = _canonical_order_type_id_to_snake
    return module


@pytest.fixture(autouse=True)
def mock_pbr(monkeypatch):
    # Load the real module first so teardown restores native bindings for later tests.
    import passivbot

    stub_module = _make_mock_pbr()
    stub_module.get_core_metric_catalog = native_pbr.get_core_metric_catalog
    stub_module.get_strategy_spec = native_pbr.get_strategy_spec
    stub_module.get_strategy_kinds = native_pbr.get_strategy_kinds
    stub_module.RealizedMemoryReplay = native_pbr.RealizedMemoryReplay
    stub_module.calc_loss_gate_headroom_v9 = native_pbr.calc_loss_gate_headroom_v9
    monkeypatch.setitem(sys.modules, "passivbot_rust", stub_module)

    class _DummyLockException(Exception):
        pass

    class _DummyLock:
        def __init__(self, *args, **kwargs):
            self._locked = False
            self.fail_when_locked = kwargs.get("fail_when_locked", False)

        def acquire(self, timeout=None, fail_when_locked=False):
            if self._locked and (self.fail_when_locked or fail_when_locked):
                raise _DummyLockException("lock already acquired")
            self._locked = True
            return True

        def release(self):
            self._locked = False

        def __enter__(self):
            if self._locked and self.fail_when_locked:
                raise _DummyLockException("lock already acquired")
            self._locked = True
            return self

        def __exit__(self, exc_type, exc, tb):
            self._locked = False
            return False

    portalocker_stub = types.SimpleNamespace(
        Lock=_DummyLock,
        exceptions=types.SimpleNamespace(LockException=_DummyLockException),
    )
    monkeypatch.setitem(sys.modules, "portalocker", portalocker_stub)

    monkeypatch.setattr(passivbot, "pbr", stub_module, raising=False)


def _dummy_config():
    from config.schema import get_expanded_config_prototype
    from config_utils import format_config

    cfg = get_expanded_config_prototype()
    cfg["live"]["account"]["user"] = "test_user"
    for side in ("long", "short"):
        cfg["bot"][side]["enabled"] = True
        cfg["bot"][side]["universe"]["minimum_coin_age_days"] = 0
    for side in ("long", "short"):
        cfg["bot"][side]["risk"]["unstuck"].update(
            loss_allowance_fraction=0.01, exposure_trigger_ratio=0.5,
            ema_distance_fraction=0.0,
        )
        strategy = cfg["bot"][side]["strategy"]["trailing_martingale"]
        strategy["entry"]["ema_span_0_minutes"] = 1.0
        strategy["entry"]["ema_span_1_minutes"] = 1.0
        strategy["entry"]["threshold_base"] = 0.01
        strategy["close"]["threshold_base"] = 0.01
    cfg = format_config(cfg, live_only=True, verbose=False)
    return cfg


def _make_dummy_bot(config, *, last_price=100.0):
    from passivbot import Passivbot
    import passivbot_rust as pbr

    class DummyBot(Passivbot):
        def __init__(self, cfg):
            # minimal init without hitting live APIs
            self.config = cfg
            self.user = cfg["live"]["account"]["user"]
            self.user_info = {"exchange": "test_exchange"}
            self.exchange = self.user_info["exchange"]
            self.broker_code = ""
            self.custom_id_max_length = 36
            self.sym_padding = 17
            self.stop_signal_received = False
            self.balance = 1000.0
            from live.hsl_live import Wave

            # Reconciliation tests may stub the planner; supply its empty-scope receipt.
            self._hsl_planning_wave = Wave(0, 0, (), (), (), "", (), self.balance, 0)
            self._current_planning_snapshot = None
            self.hedge_mode = True
            self._config_hedge_mode = True
            self.inverse = False
            self.active_symbols = []
            self.open_orders = {}
            self.positions = {}
            self.fetched_positions = []
            self.symbol_ids = {}
            self.min_costs = {}
            self.min_qtys = {}
            self.qty_steps = {}
            self.price_steps = {}
            self.c_mults = {}
            self.max_leverage = {}
            self.pside_int_map = {"long": 0, "short": 1}
            self._pnls_manager = None
            self._entry_cooldown_prev_pos_sizes = {}
            self._entry_cooldown_pos_increase_detected_ts = {}
            self._entry_cooldown_delta_guard_last_log_ms = {}
            self._entry_cooldown_delta_guard_log_interval_ms = 60_000
            self.pnls_cache_filepath = ""
            self.state_change_detected_by_symbol = set()
            self.recent_order_executions = []
            self.recent_order_cancellations = []
            self.eligible_symbols = set()
            self.ineligible_symbols = {}
            self.approved_coins_minus_ignored_coins = {"long": [], "short": []}
            self.PB_modes = {"long": {}, "short": {}}
            self.PB_mode_stop = {
                side: cfg["live"]["modes"]["disapproved_position"]
                for side in ("long", "short")
            }
            self._runtime_forced_modes = {"long": {}, "short": {}}
            self.inactive_coin_candle_ttl_ms = 60_000
            self.trailing_prices = {}
            self.markets_dict = {}
            self.effective_min_cost = {}
            self.coin_overrides = {}
            self.ignored_coins = {"long": set(), "short": set()}
            # Test-only aliases for concise fixtures.
            self._bp_defaults = {
                "entry_cooldown_min_duration_minutes": 0.0,
                "entry_cooldown_max_duration_minutes": None,
                "entry_cooldown_weights_minutes": {
                    "exposure_ratio": 0.0,
                    "adverse_directionality": 0.0,
                },
                "rms_directionality_ema_span_minutes": 60.0,
                "ema_span_0_minutes": 1.0,
                "ema_span_1_minutes": 2.0,
                "entry_log_range_ema_span_1h_candles": 0.0,
                "entry_log_range_ema_span_minutes": 60.0,
                "entry_grid_threshold_base": 0.0,
                "entry_initial_qty_fraction": 0.0,
                "entry_grid_reentry_qty_multiplier": 1.0,
                "entry_log_range_1h_slope": 0.0,
                "entry_log_range_1m_slope": 0.0,
                "entry_exposure_ratio_slope": 0.0,
                "entry_initial_ema_distance_fraction": 0.0,
                "entry_trailing_reentry_qty_multiplier": 0.0,
                "entry_trailing_retracement_base": 0.0,
                "entry_trailing_threshold_base": 0.0,
                "wallet_exposure_limit_ratio": 1.0,
                "risk_we_excess_allowance_fraction": 0.0,
                "close_grid_qty_fraction": 0.0,
                "close_trailing_qty_fraction": 0.0,
                "close_trailing_retracement_base": 0.0,
                "close_trailing_threshold_base": 0.0,
                "forager_score_weights": {
                    "rms_directionality": 0.0,
                    "volume": 0.0,
                    "ema_readiness": 0.0,
                    "log_range": 1.0,
                },
                "risk_wel_enforcer_threshold_ratio": 0.0,
                "unstuck_exposure_trigger_ratio": 0.0,
                "unstuck_ema_distance_fraction": 0.0,
            }
            self._bot_value_defaults = {
                "n_positions": 0,
                "total_wallet_exposure_limit_ratio": 0.0,
                "risk_twel_enforcer_policy": "reduce_overweight",
                "risk_twel_enforcer_threshold_ratio": 0.0,
                "hsl_panic_close_order_type": "limit",
                "forager_volume_ema_span_minutes": 0.0,
                "forager_log_range_ema_span_minutes": 0.0,
                "forager_volume_drop_pct": 0.0,
                "forager_score_weights": {
                    "rms_directionality": 0.0,
                    "volume": 0.0,
                    "ema_readiness": 0.0,
                    "log_range": 1.0,
                },
                "unstuck_loss_allowance_fraction": 0.0,
            }
            self._live_values = {
                "side_activation": {"long": True, "short": True},
                "filter_by_min_effective_cost": {"long": False, "short": False},
                "market_orders_allowed": False,
                "order_match_tolerance_fraction": 0.0,
            }

            async def _get_last_prices(symbols, max_age_ms=None):
                return {s: last_price for s in symbols}

            async def _missing_candles(*args, **kwargs):
                return _make_candles([])

            self.cm = types.SimpleNamespace(
                get_last_prices=_get_last_prices,
                get_candles=_missing_candles,
                get_ema_bounds=lambda symbol, span0, span1, max_age_ms=None: (
                    last_price - 10,
                    last_price + 10,
                ),
                get_current_close=lambda symbol, max_age_ms=None: last_price,
                get_completed_candle_health=lambda symbol, windows=None, now_ms=None: {
                    "ok": True,
                    "timeframes": {
                        "1m": {
                            "coverage_ok": True,
                            "latest_expected_ts": 60_000,
                            "last_cached_ts": 60_000,
                            "runtime_synthetic_count": 0,
                            "missing_candles": 0,
                        }
                    },
                },
                get_latest_ema_log_range_many=lambda items, **kwargs: {
                    sym: 0.0 for sym, _ in items
                },
                get_ema_bounds_many=lambda items, **kwargs: {
                    sym: (last_price - 10, last_price + 10) for sym, _, _ in items
                },
            )

            async def _get_candles_with_resolution_ladder(
                symbol, *, start_ts, end_ts=None, strict=False, allow_remote_fetch=True
            ):
                from candlestick_manager import CandleResolutionResult

                candles = await self.cm.get_candles(
                    symbol, start_ts=start_ts, end_ts=end_ts, strict=strict,
                    **({"allow_remote_fetch": False} if not allow_remote_fetch else {}),
                )
                return CandleResolutionResult(
                    candles=candles,
                    source_counts={"1m": int(candles.size)} if candles.size else {},
                    failures={},
                )

            self.cm.get_candles_with_resolution_ladder = (
                _get_candles_with_resolution_ladder
            )

        def bp(self, pside: str, key: str, symbol: str | None = None):
            return self._bp_defaults.get(key, 0.0)

        def bot_value(self, pside: str, key: str):
            return self._bot_value_defaults.get(key, 0.0)

        def live_value(self, key: str):
            return self._live_values.get(key, 0.0)

        async def _get_live_last_prices(self, symbols, **kwargs):
            return {s: last_price for s in symbols}

    return DummyBot(config)


def _make_candles(rows):
    from candlestick_manager import CANDLE_DTYPE

    arr = np.zeros(len(rows), dtype=CANDLE_DTYPE)
    for i, (ts, o, h, l, c, v) in enumerate(rows):
        arr[i]["ts"] = ts
        arr[i]["o"] = o
        arr[i]["h"] = h
        arr[i]["l"] = l
        arr[i]["c"] = c
        arr[i]["bv"] = v
    return arr


def _trailing_default():
    import passivbot_rust as pbr

    return dict(
        zip(
            ("min_since_open", "max_since_min", "max_since_open", "min_since_max"),
            pbr.trailing_bundle_default_py(),
        )
    )


def _set_basic_state(bot, symbol="TEST/USDT"):
    bot.active_symbols = [symbol]
    bot.open_orders = {symbol: []}
    bot.positions = {
        symbol: {
            "long": {"size": 1.0, "price": 100.0},
            "short": {"size": 0.0, "price": 0.0},
        }
    }
    bot.qty_steps[symbol] = 0.01
    bot.price_steps[symbol] = 0.01
    bot.min_qtys[symbol] = 0.0
    bot.min_costs[symbol] = 0.0
    bot.c_mults[symbol] = 1.0
    bot.PB_modes = {"long": {symbol: "normal"}, "short": {symbol: "manual"}}
    bot.approved_coins_minus_ignored_coins = {"long": [symbol], "short": []}
    bot.pnls = [{"pnl": 5.0, "timestamp": 0, "id": 1}]
    return symbol


class _DummyFillEvent:
    def __init__(
        self,
        symbol: str,
        position_side: str,
        timestamp: int,
        event_id: str | None = None,
        pb_order_type: str = "unknown",
        psize: float | None = None,
        pprice: float | None = None,
        side: str = "buy",
        qty: float = 1.0,
        price: float = 100.0,
        client_order_id: str = "",
        source_ids: list[str] | None = None,
        c_mult: float | None = None,
        raw: list[dict] | None = None,
    ):
        self.symbol = symbol
        self.position_side = position_side
        self.timestamp = timestamp
        self.id = event_id
        self.pb_order_type = pb_order_type
        self.side = side
        self.qty = qty
        self.price = price
        self.client_order_id = client_order_id
        self.source_ids = list(source_ids or [])
        self.raw = list(raw or [])
        if psize is not None:
            self.psize = psize
        if pprice is not None:
            self.pprice = pprice
        if side is not None:
            self.side = side
        if qty is not None:
            self.qty = qty
        if price is not None:
            self.price = price
        self.c_mult = 1.0 if c_mult is None else c_mult


class _DummyPnlsManager:
    def __init__(self, events):
        self._events = list(events)

    def get_events(self, start_ms=None, end_ms=None):
        return [e for e in self._events
                if (start_ms is None or e.timestamp >= start_ms)
                and (end_ms is None or e.timestamp <= end_ms)]


def test_entry_cooldown_delta_guard_bypasses_when_disabled():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._entry_cooldown_prev_pos_sizes = {}

    out = bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=120_000)

    assert out == {symbol: {"long": None, "short": None}}
    assert bot._entry_cooldown_prev_pos_sizes == {}


def test_entry_cooldown_delta_guard_initializes_first_snapshot_without_anchor():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._bp_defaults["risk_entry_cooldown_minutes"] = 1.0

    out = bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=120_000)

    assert out == {symbol: {"long": None, "short": None}}
    assert bot._entry_cooldown_prev_pos_sizes[symbol]["long"] == pytest.approx(1.0)


def test_entry_cooldown_delta_guard_records_long_position_increase(caplog):
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._bp_defaults["risk_entry_cooldown_minutes"] = 1.0
    bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=120_000)
    bot.positions[symbol]["long"]["size"] = 1.25

    out = bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=121_000)

    assert out[symbol]["long"] == 121_000
    assert bot._entry_cooldown_pos_increase_detected_ts[symbol]["long"] == 121_000
    assert any(
        "[risk] add-entry cooldown anchored" in record.message
        for record in caplog.records
    )


def test_entry_cooldown_delta_guard_records_short_abs_position_increase():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._bp_defaults["risk_entry_cooldown_minutes"] = 1.0
    bot.positions[symbol]["short"] = {"size": -0.5, "price": 100.0}
    bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=120_000)
    bot.positions[symbol]["short"]["size"] = -0.75

    out = bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=121_000)

    assert out[symbol]["short"] == 121_000
    assert bot._entry_cooldown_pos_increase_detected_ts[symbol]["short"] == 121_000


def test_entry_cooldown_delta_guard_decrease_does_not_update_existing_anchor():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._bp_defaults["risk_entry_cooldown_minutes"] = 1.0
    bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=120_000)
    bot.positions[symbol]["long"]["size"] = 1.25
    bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=121_000)
    bot.positions[symbol]["long"]["size"] = 1.10

    out = bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=122_000)

    assert out[symbol]["long"] == 121_000
    assert bot._entry_cooldown_pos_increase_detected_ts[symbol]["long"] == 121_000


def test_entry_cooldown_anchor_merge_prefers_available_or_newer_timestamp():
    from passivbot import Passivbot

    merge = Passivbot._merge_entry_cooldown_anchors

    assert merge(
        {"BTC/USDT:USDT": {"long": 100, "short": None}},
        {"BTC/USDT:USDT": {"long": None, "short": None}},
    ) == {"BTC/USDT:USDT": {"long": 100, "short": None}}
    assert merge(
        {"BTC/USDT:USDT": {"long": None, "short": None}},
        {"BTC/USDT:USDT": {"long": 120, "short": None}},
    ) == {"BTC/USDT:USDT": {"long": 120, "short": None}}
    assert merge(
        {"BTC/USDT:USDT": {"long": 100, "short": None}},
        {"BTC/USDT:USDT": {"long": 120, "short": None}},
    ) == {"BTC/USDT:USDT": {"long": 120, "short": None}}


@pytest.mark.asyncio
@pytest.mark.parametrize("covered", [False, True])
async def test_live_orchestrator_passes_merged_entry_cooldown_delta_anchor(monkeypatch, covered):
    from live.event_bus import EventTypes, ListEventSink, LiveEventPipeline

    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    import passivbot_rust as pbr

    sink = ListEventSink()
    bot._live_event_current_cycle_id = "cy_live"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )

    bot._bp_defaults["risk_entry_cooldown_minutes"] = 1.0
    bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=120_000)
    bot.positions[symbol]["long"]["size"] = 1.25
    bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=121_000)
    bot.get_exchange_time = lambda: 122_000
    bot.markets_dict = {symbol: _active_market()}
    bot.effective_min_cost = {symbol: 1.0}
    bot.trailing_prices = {
        symbol: {
            "long": {
                "min_since_open": 0.0,
                "max_since_min": 0.0,
                "max_since_open": 0.0,
                "min_since_max": 0.0,
            },
            "short": {
                "min_since_open": 0.0,
                "max_since_min": 0.0,
                "max_since_open": 0.0,
                "min_since_max": 0.0,
            },
        }
    }
    captured = {}

    async def fake_load_bundle(self, symbols, modes):
        self._orchestrator_allow_missing_strategy_inputs_symbols = {symbol}
        m1_close = {symbol: {1.0: 100.0, 2.0: 100.0}}
        m1_volume = {symbol: {10.0: 1_000.0}}
        m1_log_range = {symbol: {10.0: 0.01}}
        h1_log_range = {symbol: {10.0: 0.01}}
        return m1_close, m1_volume, m1_log_range, h1_log_range, {}, {}

    def fake_compute(input_json: str) -> str:
        captured["input"] = json.loads(input_json)
        return _empty_orchestrator_output(input_json)

    monkeypatch.setattr(
        bot, "_load_orchestrator_ema_bundle", types.MethodType(fake_load_bundle, bot)
    )
    monkeypatch.setattr(pbr, "compute_ideal_orders_json", fake_compute)
    _stamp_staged_account_and_candles(bot)
    if covered:
        bot._pnls_manager = _DummyPnlsManager([])
        bot._pnls_manager.get_coverage_status = lambda **kw: {"ready": True}

    await bot.calc_ideal_orders_orchestrator()

    rust_symbol = captured["input"]["symbols"][0]
    assert rust_symbol["long"]["last_increase_fill_timestamp_ms"] == 121_000
    assert rust_symbol["long"]["cooldown_history_start_ms"] == (2_000 if covered else None)
    assert rust_symbol["allow_missing_strategy_inputs"] is True
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    rust_events = [
        event
        for event in sink.events
        if event.event_type
        in {
            EventTypes.RUST_ORCHESTRATOR_CALLED,
            EventTypes.RUST_ORCHESTRATOR_RETURNED,
        }
    ]
    assert [event.event_type for event in rust_events] == [
        EventTypes.RUST_ORCHESTRATOR_CALLED,
        EventTypes.RUST_ORCHESTRATOR_RETURNED,
    ]
    assert {event.cycle_id for event in rust_events} == {"cy_live"}
    assert rust_events[0].remote_call_id == rust_events[1].remote_call_id
    assert rust_events[0].data["input_hash"] == rust_events[1].data["input_hash"]
    assert rust_events[0].data["ema_unavailable_count"] == 1
    assert rust_events[1].data["order_count"] == 0
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("connector, post_only", [("default", True), ("kucoin", False)])
async def test_live_orchestrator_post_only_policy_follows_connector_submission(
    monkeypatch, connector, post_only
):
    import passivbot_rust as pbr

    bot = _make_dummy_bot(_dummy_config())
    bot._live_values["time_in_force"] = "post_only"
    if connector == "kucoin":
        from exchanges.kucoin import KucoinBot

        # KuCoin submits every limit as GTC regardless of time_in_force.
        bot._limit_orders_are_post_only = types.MethodType(
            KucoinBot._limit_orders_are_post_only, bot
        )
    symbol = _set_basic_state(bot)
    bot.get_exchange_time = lambda: 122_000
    bot.markets_dict = {symbol: _active_market()}
    bot.effective_min_cost = {symbol: 1.0}
    captured = {}

    async def fake_load_bundle(self, symbols, modes):
        self._orchestrator_allow_missing_strategy_inputs_symbols = {symbol}
        return (
            {symbol: {1.0: 100.0, 2.0: 100.0}},
            {symbol: {10.0: 1_000.0}},
            {symbol: {10.0: 0.01}},
            {symbol: {10.0: 0.01}},
            {},
            {},
        )

    def fake_compute(input_json: str) -> str:
        captured["input"] = json.loads(input_json)
        return _empty_orchestrator_output(input_json)

    monkeypatch.setattr(
        bot, "_load_orchestrator_ema_bundle", types.MethodType(fake_load_bundle, bot)
    )
    monkeypatch.setattr(pbr, "compute_ideal_orders_json", fake_compute)
    _stamp_staged_account_and_candles(bot)

    await bot.calc_ideal_orders_orchestrator()

    assert captured["input"]["global"]["limit_orders_post_only"] is post_only


def test_idless_fill_identity_is_prefix_stable_and_distinguishes_duplicate_fills():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    first = _DummyFillEvent(
        symbol,
        "long",
        120_000,
        None,
        qty=0.5,
        price=100.0,
    )
    bot._pnls_manager = _DummyPnlsManager([first])

    first_epoch = bot._latest_fill_position_change_anchors()[(symbol, "long")]["epoch"]
    assert ":fingerprint:" in first_epoch

    older = _DummyFillEvent(
        symbol,
        "long",
        60_000,
        None,
        qty=0.25,
        price=99.0,
    )
    bot._pnls_manager._events.insert(0, older)
    assert bot._latest_fill_position_change_anchors()[(symbol, "long")]["epoch"] == first_epoch

    duplicate = _DummyFillEvent(
        symbol,
        "long",
        120_000,
        None,
        qty=0.5,
        price=100.0,
    )
    bot._pnls_manager._events.append(duplicate)
    duplicate_epoch = bot._latest_fill_position_change_anchors()[(symbol, "long")]["epoch"]

    assert duplicate_epoch != first_epoch
    assert duplicate_epoch.endswith(":1")


def test_position_anchor_timestamp_skips_malformed_candidates():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot.positions[symbol]["long"].update(
        {
            "openTime": "2026-06-12T12:00:00Z",
            "timestamp": "not-a-number",
            "info": {"openTime": "120000"},
        }
    )

    assert bot._position_anchor_timestamp_ms(symbol, "long") == 120_000


def test_position_anchor_timestamp_prefers_update_fields_over_open_fields():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot.positions[symbol]["long"].update(
        {
            "openTime": "120000",
            "timestamp": "240000",
            "updatedTime": "360000",
        }
    )

    assert bot._position_anchor_timestamp_ms(symbol, "long") == 360_000
    assert bot._position_update_timestamp_from_row(bot.positions[symbol]["long"]) == 360_000


def test_position_snapshot_preserves_distinct_open_and_update_timestamps():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)

    bot._apply_positions_snapshot(
        [
            {
                "symbol": symbol,
                "position_side": "long",
                "size": 1.0,
                "price": 100.0,
                "openTime": 120_000,
                "updatedTime": 360_000,
            }
        ]
    )

    position = bot.positions[symbol]["long"]
    assert position["openTime"] == 120_000
    assert position["timestamp"] == 360_000
    assert position["lastUpdateTimestamp"] == 360_000


@pytest.mark.asyncio
async def test_matching_trailing_fill_confirms_while_unrelated_pnl_is_pending():
    cfg = _dummy_config()
    # PnL enrichment blocks authoritative fills when an enabled risk consumer
    # needs it; trailing confirmation itself can still use the matching fill.
    cfg["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"].update(
        enabled=True, max_realized_drawdown_fraction=0.1,
    )
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    old_fill = _DummyFillEvent(
        symbol, "long", 120_000, "old-fill", psize=1.0, pprice=100.0
    )

    class _RefreshablePnlsManager(_DummyPnlsManager):
        def __init__(self, events):
            super().__init__(events)
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()

        def get_history_scope(self):
            return "all"

        def set_history_scope(self, scope):
            pass

    bot._pnls_manager = _RefreshablePnlsManager([old_fill])
    bot.init_pnls = AsyncMock()
    bot.is_trailing = lambda sym, pside=None: pside == "long"
    bot.get_exchange_time = lambda: 361_000
    bot._emit_fills_refresh_summary_event = lambda **kwargs: None

    from live.position_fill_sync import state as sync_state

    clock = [0.0]
    sync_state(bot).clock = lambda: clock[0]

    bot._apply_positions_snapshot(
        [
            {
                "symbol": symbol,
                "position_side": "long",
                "size": 1.0,
                "price": 100.0,
            }
        ]
    )
    bot._apply_positions_snapshot(
        [
            {
                "symbol": symbol,
                "position_side": "long",
                "size": 1.5,
                "price": 101.0,
            }
        ]
    )
    bot._pnls_manager._events.append(
        _DummyFillEvent(
            symbol, "long", 240_000, "matching-fill", psize=1.5, pprice=101.0
        )
    )
    unrelated_pending = _DummyFillEvent("OTHER/USDT", "short", 240_000, "pending-close")
    unrelated_pending.pnl_status = "pending"
    bot._pnls_manager._events.append(unrelated_pending)

    assert await bot.update_pnls() is False
    assert bot._last_fill_refresh_block_reason == "position_fill_settling"
    bot._pnls_manager.refresh.assert_not_awaited()
    bot._pnls_manager.refresh_latest.assert_not_awaited()
    clock[0] = 5.0
    assert await bot.update_pnls() is False  # Unrelated PnL remains pending.
    assert bot._trailing_fill_fetch_generation == 1
    assert getattr(bot, "_trailing_fill_refresh_generation", 0) == 0

    async def complete_matching_epoch_candles(*args, **kwargs):
        return _make_candles([(300_000, 101.0, 103.0, 100.0, 102.0, 1.0)])

    bot.cm.get_candles = complete_matching_epoch_candles
    await bot.update_trailing_data()

    assert not bot._trailing_fill_confirmation_diagnostics
    assert bot._orchestrator_trailing_unavailable_symbols == set()
    assert bot.trailing_prices[symbol]["long"]["max_since_open"] == pytest.approx(103.0)


@pytest.mark.asyncio
async def test_restart_accepts_matching_fill_before_bybit_position_update_time_after_refresh(
    caplog,
):
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._pnls_manager = _DummyPnlsManager(
        [
            _DummyFillEvent(
                symbol,
                "long",
                120_000,
                "bybit-fill",
                psize=1.0,
                pprice=101.0,
            )
        ]
    )
    bot.is_trailing = lambda sym, pside=None: pside == "long"
    bot.get_exchange_time = lambda: 361_000

    bot._apply_positions_snapshot(
        [
            {
                "symbol": symbol,
                "position_side": "long",
                "size": 1.0,
                "price": 101.0,
                "lastUpdateTimestamp": 240_000,
            }
        ]
    )

    assert bot.positions[symbol]["long"]["timestamp"] == 240_000
    assert bot._trailing_anchors[symbol, "long"].timestamp is None
    assert bot._trailing_anchors[symbol, "long"].minimum_generation == 1

    async def complete_epoch_candles(*args, **kwargs):
        return _make_candles(
            [
                (180_000, 100.0, 110.0, 90.0, 100.0, 1.0),
                (240_000, 100.0, 111.0, 89.0, 101.0, 1.0),
                (300_000, 101.0, 112.0, 88.0, 102.0, 1.0),
            ]
        )

    bot.cm.get_candles = complete_epoch_candles
    await bot.update_trailing_data()
    await bot.update_trailing_data()

    assert bot.trailing_prices[symbol]["long"] == _trailing_default()
    assert bot._orchestrator_trailing_unavailable_reasons == {
        symbol: ["position_fill_confirmation_pending"]
    }

    detail = bot._trailing_fill_confirmation_diagnostics[(symbol, "long")]
    assert detail["failed_predicates"] == ["post_snapshot_fill_refresh_pending"]
    warnings = [
        record
        for record in caplog.records
        if "[trailing] inputs unavailable" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "position_fill_confirmation_pending" in warnings[0].getMessage()
    assert "position_update_ts=" not in warnings[0].getMessage()

    # A successful fill refresh after the position snapshot proves the cache is
    # current. The matching fill after-state is authoritative even though
    # Bybit's position updatedTime is later than the fill execTime.
    bot._trailing_fill_fetch_generation = 1
    await bot.update_trailing_data()

    assert bot._trailing_fill_confirmation_diagnostics == {}
    assert bot._orchestrator_trailing_unavailable_symbols == set()
    assert bot.trailing_prices[symbol]["long"]["max_since_open"] == pytest.approx(112.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rows",
    [
        [(240_000, 100.0, 102.0, 98.0, 101.0, 1.0)],
    ],
)
async def test_trailing_extrema_uses_incomplete_post_fill_coverage(rows):
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._pnls_manager = _DummyPnlsManager(
        [_DummyFillEvent(symbol, "long", 120_000, "fill-1", psize=1.0)]
    )
    bot.is_trailing = lambda sym, pside=None: pside == "long"
    bot.get_exchange_time = lambda: 301_000

    async def partial_candles(*args, **kwargs):
        return _make_candles(rows)

    bot.cm.get_candles = partial_candles
    bot._observe_trailing_position((symbol, "long"), (1.0, 100.0))
    bot._trailing_fill_fetch_generation = 1
    await bot.update_trailing_data()

    assert bot.trailing_prices[symbol]["long"]["max_since_open"] == 102
    assert bot._orchestrator_trailing_unavailable_reasons == {}


@pytest.mark.asyncio
async def test_trailing_extrema_accepts_coarse_old_prefix_with_exact_1m_suffix(caplog):
    from candlestick_manager import CandleResolutionResult

    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._pnls_manager = _DummyPnlsManager(
        [_DummyFillEvent(symbol, "long", 120_000, "fill-1", psize=1.0)]
    )
    bot.is_trailing = lambda sym, pside=None: pside == "long"
    bot.get_exchange_time = lambda: 361_000
    requested = []

    async def mixed_resolution_candles(sym, *, start_ts, end_ts=None, strict=False):
        requested.append((sym, start_ts, end_ts, strict))
        return CandleResolutionResult(
            candles=_make_candles(
                [
                    (180_000, 100.0, 101.0, 99.0, 100.0, 1.0),
                    (240_000, 100.0, 102.0, 98.0, 101.0, 1.0),
                    (300_000, 101.0, 103.0, 100.0, 102.0, 1.0),
                ]
            ),
            source_counts={"5m": 2, "1m": 1},
            failures={},
        )

    bot.cm.get_candles_with_resolution_ladder = mixed_resolution_candles
    caplog.set_level(logging.INFO)

    bot._observe_trailing_position((symbol, "long"), (1.0, 100.0))
    bot._trailing_fill_fetch_generation = 1
    await bot.update_trailing_data()

    assert requested == [(symbol, 180_000, None, False)]
    assert bot._orchestrator_trailing_unavailable_symbols == set()
    assert bot.trailing_prices[symbol]["long"]["max_since_open"] == pytest.approx(103.0)
    assert bot._trailing_historical_resolution_contexts == {
        symbol: {
            "source_counts": {"5m": 2},
            "approximate_until_ts": 240_000,
            "exact_from_ts": 300_000,
        }
    }
    assert "using approximate old candle prefix" in caplog.text


@pytest.mark.asyncio
async def test_trailing_extrema_uses_coarse_history_without_exact_1m_suffix():
    from candlestick_manager import CandleResolutionResult

    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._pnls_manager = _DummyPnlsManager(
        [_DummyFillEvent(symbol, "long", 120_000, "fill-1", psize=1.0)]
    )
    bot.is_trailing = lambda sym, pside=None: pside == "long"
    bot.get_exchange_time = lambda: 361_000

    async def coarse_only(*_args, **_kwargs):
        return CandleResolutionResult(
            candles=_make_candles(
                [
                    (180_000, 100.0, 101.0, 99.0, 100.0, 1.0),
                    (240_000, 100.0, 102.0, 98.0, 101.0, 1.0),
                    (300_000, 101.0, 103.0, 100.0, 102.0, 1.0),
                ]
            ),
            source_counts={"5m": 3},
            failures={},
        )

    bot.cm.get_candles_with_resolution_ladder = coarse_only

    bot._observe_trailing_position((symbol, "long"), (1.0, 100.0))
    bot._trailing_fill_fetch_generation = 1
    await bot.update_trailing_data()

    assert bot.trailing_prices[symbol]["long"]["max_since_open"] == 103
    assert bot._orchestrator_trailing_unavailable_reasons == {}


@pytest.mark.asyncio
async def test_trailing_extrema_projects_bounded_open_tail_without_persisting():
    cfg = _dummy_config()
    cfg["live"]["candles"]["max_active_candle_tail_gap_minutes"] = 10
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._pnls_manager = _DummyPnlsManager(
        [_DummyFillEvent(symbol, "long", 120_000, "fill-1", psize=1.0)]
    )
    bot.is_trailing = lambda sym, pside=None: pside == "long"
    bot.get_exchange_time = lambda: 301_000
    emitted = []
    bot._emit_live_event = lambda event_type, **kwargs: emitted.append(
        (event_type, kwargs)
    )
    returned = _make_candles([(180_000, 100.0, 101.0, 99.0, 100.0, 1.0)])

    async def candles_with_open_tail(*args, **kwargs):
        return returned

    bot.cm.get_candles = candles_with_open_tail
    bot._observe_trailing_position((symbol, "long"), (1.0, 100.0))
    bot._trailing_fill_fetch_generation = 1
    await bot.update_trailing_data()

    assert bot._orchestrator_trailing_unavailable_symbols == set()
    assert bot.trailing_prices[symbol]["long"]["max_since_open"] == pytest.approx(101.0)
    assert list(returned["ts"]) == [180_000]
    assert (
        bot._orchestrator_trailing_projection_contexts[symbol]["long"][
            "consecutive_uses"
        ]
        == 1
    )
    assert len(emitted) == 1
    assert emitted[0][0] == "candle.tail_projected"
    assert emitted[0][1]["pside"] == "long"
    assert emitted[0][1]["status"] == "degraded"
    assert emitted[0][1]["reason_code"] == "trailing_open_tail_projection"
    assert emitted[0][1]["data"]["consumer"] == "trailing_extrema"
    assert emitted[0][1]["data"]["tail_gap_candles"] == 1
    assert emitted[0][1]["data"]["consecutive_uses"] == 1

    bot._observe_trailing_position((symbol, "long"), (1.0, 100.0))
    bot._trailing_fill_fetch_generation = 1
    await bot.update_trailing_data()
    assert (
        bot._orchestrator_trailing_projection_contexts[symbol]["long"][
            "consecutive_uses"
        ]
        == 2
    )
    assert emitted[-1][1]["data"]["consecutive_uses"] == 2

    # A delayed real candle replaces the prior projection on the next read.
    returned = _make_candles(
        [
            (180_000, 100.0, 101.0, 99.0, 100.0, 1.0),
            (240_000, 100.0, 120.0, 98.0, 110.0, 2.0),
        ]
    )
    bot._observe_trailing_position((symbol, "long"), (1.0, 100.0))
    bot._trailing_fill_fetch_generation = 1
    await bot.update_trailing_data()
    assert bot.trailing_prices[symbol]["long"]["max_since_open"] == pytest.approx(120.0)
    assert bot._orchestrator_trailing_projection_contexts == {}
    assert bot._trailing_tail_projection_counts == {}
    assert len(emitted) == 2


@pytest.mark.asyncio
async def test_trailing_extrema_uses_open_tail_beyond_active_bound():
    cfg = _dummy_config()
    cfg["live"]["candles"]["max_active_candle_tail_gap_minutes"] = 1
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._pnls_manager = _DummyPnlsManager(
        [_DummyFillEvent(symbol, "long", 120_000, "fill-1", psize=1.0)]
    )
    bot.is_trailing = lambda sym, pside=None: pside == "long"
    bot.get_exchange_time = lambda: 421_000

    async def stale_candles(*args, **kwargs):
        return _make_candles([(180_000, 100.0, 101.0, 99.0, 100.0, 1.0)])

    bot.cm.get_candles = stale_candles
    bot._observe_trailing_position((symbol, "long"), (1.0, 100.0))
    bot._trailing_fill_fetch_generation = 1
    await bot.update_trailing_data()

    assert bot.trailing_prices[symbol]["long"]["max_since_open"] == 101
    assert bot._orchestrator_trailing_unavailable_reasons == {}


@pytest.mark.asyncio
async def test_trailing_extrema_accept_dense_zero_volume_gap_continuity():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._pnls_manager = _DummyPnlsManager(
        [_DummyFillEvent(symbol, "long", 120_000, "fill-1", psize=1.0)]
    )
    bot.is_trailing = lambda sym, pside=None: pside == "long"
    bot.get_exchange_time = lambda: 301_000

    async def dense_candles(*args, **kwargs):
        return _make_candles(
            [
                (180_000, 100.0, 101.0, 99.0, 100.0, 1.0),
                (240_000, 100.0, 100.0, 100.0, 100.0, 0.0),
            ]
        )

    bot.cm.get_candles = dense_candles
    bot._observe_trailing_position((symbol, "long"), (1.0, 100.0))
    bot._trailing_fill_fetch_generation = 1
    await bot.update_trailing_data()

    assert bot._orchestrator_trailing_unavailable_symbols == set()
    assert bot.trailing_prices[symbol]["long"]["max_since_open"] == pytest.approx(101.0)


@pytest.mark.asyncio
async def test_orchestrator_passes_trailing_unavailability_to_rust_per_side(
    monkeypatch,
):
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    import passivbot_rust as pbr

    bot.markets_dict = {symbol: _active_market()}
    bot.effective_min_cost = {symbol: 1.0}
    bot.trailing_prices = {
        symbol: {
            "long": {
                "min_since_open": 95.0,
                "max_since_min": 105.0,
                "max_since_open": 110.0,
                "min_since_max": 102.0,
            },
            "short": {
                "min_since_open": 0.0,
                "max_since_min": 0.0,
                "max_since_open": 0.0,
                "min_since_max": 0.0,
            },
        }
    }
    bot._orchestrator_trailing_unavailable_symbols = {symbol}
    bot._orchestrator_trailing_unavailable_psides = {symbol: ["long"]}

    async def fake_load_bundle(self, symbols, modes):
        m1_close = {symbol: {1.0: 100.0, 2.0: 100.0}}
        m1_volume = {symbol: {10.0: 1_000.0}}
        m1_log_range = {symbol: {10.0: 0.01}}
        h1_log_range = {symbol: {10.0: 0.01}}
        self._orchestrator_ema_unavailable_symbols = set()
        return m1_close, m1_volume, m1_log_range, h1_log_range, {}, {}

    captured = {}

    def fake_compute(input_json: str) -> str:
        captured["input"] = json.loads(input_json)
        return _empty_orchestrator_output(input_json)

    monkeypatch.setattr(
        bot, "_load_orchestrator_ema_bundle", types.MethodType(fake_load_bundle, bot)
    )
    monkeypatch.setattr(pbr, "compute_ideal_orders_json", fake_compute)
    _stamp_staged_account_and_candles(bot)

    await bot.calc_ideal_orders_orchestrator()

    rust_symbol = captured["input"]["symbols"][0]
    assert rust_symbol["tradable"] is True
    assert rust_symbol["long"]["trailing_available"] is False
    assert rust_symbol["short"]["trailing_available"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rust_output", "error"),
    [
        ('{"diagnostics": {}}', "missing required orders field"),
        ("{", "malformed JSON"),
        (
            _single_symbol_orchestrator_output_with_duplicate_orders(),
            "malformed JSON",
        ),
        (
            _single_symbol_orchestrator_output(include_loss_gate_blocks=False),
            "missing required loss_gate_blocks",
        ),
        (
            _single_symbol_orchestrator_output(loss_gate_blocks={}),
            "loss_gate_blocks must be a list",
        ),
        (
            _single_symbol_orchestrator_output(
                min_effective_cost_blocks=[{"symbol_idx": "0"}]
            ),
            "invalid symbol_idx",
        ),
        (
            _single_symbol_orchestrator_output(
                forager_selections=[
                    {
                        "pside": "long",
                        "slots_to_fill": 1,
                        "ranking_required": True,
                        "candidate_count": 1,
                        "eligible_count": 1,
                        "excluded_candidates": [],
                        "deferral_reason": None,
                        "score_hysteresis_margin": 0.1,
                        "selected_symbol_indices": ["0"],
                        "incumbent_symbol_indices": [],
                        "top_scores": [],
                        "hysteresis_events": [],
                    }
                ]
            ),
            "invalid symbol_idx",
        ),
        (
            _single_symbol_orchestrator_output(
                orders=[
                    {
                        "symbol_idx": 0,
                        "pside": "long",
                        "qty": 1.0,
                        "price": 100.0,
                        "order_type": "entry_initial_normal_long",
                        "execution_type": "limit",
                        "execution_priority": "ordinary",
                    },
                    {
                        "symbol_idx": 0,
                        "pside": "long",
                        "qty": 1.0,
                        "price": 100.0,
                        "order_type": "entry_initial_normal_long",
                        "execution_type": "limit",
                        "execution_priority": "ordinary",
                    },
                ]
            ),
            "collide under conversion identity",
        ),
        (
            _single_symbol_orchestrator_output(
                orders=[
                    {
                        "symbol_idx": 0,
                        "pside": "long",
                        "qty": 1.0,
                        "price": 100.0,
                        "order_type": "entry_initial_normal_long",
                        "execution_type": "market",
                        "execution_priority": "ordinary",
                    }
                ]
            ),
            "inconsistent with its submitted input",
        ),
        (
            _single_symbol_orchestrator_output(
                orders=[
                    {
                        "symbol_idx": 0,
                        "pside": "long",
                        "qty": 10**400,
                        "price": 100.0,
                        "order_type": "entry_initial_normal_long",
                        "execution_type": "limit",
                        "execution_priority": "ordinary",
                    }
                ]
            ),
            "invalid qty",
        ),
        (
            _single_symbol_orchestrator_output(
                orders=[
                    {
                        "symbol_idx": 0,
                        "pside": "long",
                        "qty": -1.0,
                        "price": 100.0,
                        "order_type": "close_unstuck_long",
                        "execution_type": "limit",
                        "execution_priority": "ordinary",
                    }
                ]
            ),
            "inconsistent with its order_type",
        ),
        (
            _single_symbol_orchestrator_output(
                orders=[
                    {
                        "symbol_idx": 0,
                        "pside": "long",
                        "qty": 1.0,
                        "price": 100.0,
                        "order_type": "entry_initial_normal_long",
                        "execution_type": "limit",
                        "execution_priority": "risk_critical",
                    }
                ]
            ),
            "inconsistent with its order_type",
        ),
    ],
)
async def test_orchestrator_invalid_output_emits_correlated_failed_return(
    monkeypatch, rust_output, error
):
    cfg = _dummy_config()
    # Keep this malformed-envelope test focused on the requested diagnostic
    # failure rather than auto-GS changing the synthetic symbol-state modes.
    cfg["live"]["modes"]["disapproved_position"] = "manual"
    bot = _make_dummy_bot(cfg)
    bot._bot_value_defaults["n_positions"] = 1
    bot._bot_value_defaults["total_wallet_exposure_limit_ratio"] = 1.0
    symbol = _set_basic_state(bot)
    import passivbot_rust as pbr

    def fake_order_type_snake_to_id(order_type):
        order_type_ids = {
            "entry_initial_normal_long": 1,
            "close_unstuck_long": 2,
        }
        if order_type not in order_type_ids:
            raise ValueError(order_type)
        return order_type_ids[order_type]

    monkeypatch.setattr(
        pbr,
        "order_type_snake_to_id",
        fake_order_type_snake_to_id,
        raising=False,
    )
    monkeypatch.setattr(
        pbr,
        "order_type_id_to_snake",
        lambda order_type_id: {
            1: "entry_initial_normal_long",
            2: "close_unstuck_long",
        }[order_type_id],
        raising=False,
    )

    bot.markets_dict = {symbol: _active_market()}
    bot.effective_min_cost = {symbol: 1.0}
    bot.trailing_prices = {
        symbol: {
            "long": _trailing_default(),
            "short": _trailing_default(),
        }
    }

    async def fake_load_bundle(self, symbols, modes):
        self._orchestrator_ema_unavailable_symbols = set()
        self._orchestrator_trailing_unavailable_symbols = set()
        m1_close = {symbol: {1.0: 100.0, 2.0: 100.0}}
        m1_volume = {symbol: {10.0: 1_000.0}}
        m1_log_range = {symbol: {10.0: 0.01}}
        h1_log_range = {symbol: {10.0: 0.01}}
        return m1_close, m1_volume, m1_log_range, h1_log_range, {}, {}

    events = []
    bot._emit_rust_orchestrator_called_event = lambda **kwargs: events.append(
        ("called", kwargs)
    )
    bot._emit_rust_orchestrator_returned_event = lambda **kwargs: events.append(
        ("returned", kwargs)
    )
    monkeypatch.setattr(
        bot, "_load_orchestrator_ema_bundle", types.MethodType(fake_load_bundle, bot)
    )
    monkeypatch.setattr(
        pbr,
        "compute_ideal_orders_json",
        lambda _input_json: rust_output,
    )
    _stamp_staged_account_and_candles(bot)

    with pytest.raises(FatalBotException, match=error):
        await bot.calc_ideal_orders_orchestrator()

    assert [event_type for event_type, _kwargs in events] == ["called", "returned"]
    called = events[0][1]
    returned = events[1][1]
    assert returned["rust_call_id"] == called["rust_call_id"]
    assert returned["status"] == "failed"
    assert isinstance(returned["error"], FatalBotException)


def _flat_prepared_orchestrator_bot(monkeypatch, *, opened_after_preparation):
    import passivbot_rust as pbr

    # The module stub lacks the native admission predicate and error type.
    monkeypatch.setattr(pbr, "coin_age_eligible", native_pbr.coin_age_eligible, raising=False)
    monkeypatch.setattr(pbr, "MissingEmaError", native_pbr.MissingEmaError, raising=False)
    bot = _make_dummy_bot(_dummy_config())
    symbol = _set_basic_state(bot)
    bot.markets_dict = {symbol: _active_market()}
    bot.effective_min_cost = {symbol: 1.0}
    bot.trailing_prices = {
        symbol: {"long": _trailing_default(), "short": _trailing_default()}
    }
    if opened_after_preparation:
        bot.positions[symbol]["long"] = {"size": 0.0, "price": 0.0}
    captured, events = {}, []

    async def fake_load_bundle(self, symbols, modes):
        self._orchestrator_ema_unavailable_symbols = set()
        self._orchestrator_allow_missing_strategy_inputs_symbols = set()
        self._orchestrator_trailing_unavailable_symbols = set()
        if opened_after_preparation:
            # A resting entry fills after the flat-side bundle was requested.
            self.positions[symbol]["long"] = {"size": 1.0, "price": 100.0}
        return (
            {symbol: {1.0: 100.0, 2.0: 100.0}},
            {symbol: {10.0: 1_000.0}},
            {symbol: {10.0: 0.01}},
            {symbol: {10.0: 0.01}},
            {},
            {},
        )

    def fake_compute(input_json: str) -> str:
        captured["input"] = json.loads(input_json)
        return _empty_orchestrator_output(input_json)

    bot._emit_rust_orchestrator_called_event = lambda **kwargs: events.append(
        ("called", kwargs)
    )
    bot._emit_rust_orchestrator_returned_event = lambda **kwargs: events.append(
        ("returned", kwargs)
    )
    monkeypatch.setattr(
        bot, "_load_orchestrator_ema_bundle", types.MethodType(fake_load_bundle, bot)
    )
    monkeypatch.setattr(pbr, "compute_ideal_orders_json", fake_compute)
    _stamp_staged_account_and_candles(bot)
    return bot, symbol, captured, events


@pytest.mark.asyncio
@pytest.mark.parametrize("opened_after_preparation", [False, True])
async def test_position_opened_after_preparation_scopes_unprepared_held_inputs(
    monkeypatch, caplog, opened_after_preparation
):
    from live.event_bus import ConsoleSummarySink, ListEventSink, LiveEventPipeline

    bot, symbol, captured, _events = _flat_prepared_orchestrator_bot(
        monkeypatch, opened_after_preparation=opened_after_preparation
    )
    structured = ListEventSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[structured], console_sink=ConsoleSummarySink()
    )
    bot._live_event_pipeline = pipeline

    with caplog.at_level(logging.WARNING):
        await bot.calc_ideal_orders_orchestrator()
        rust_symbol = captured["input"]["symbols"][0]
        if opened_after_preparation:
            # Repeat the same post-preparation open race; console output stays throttled.
            bot.positions[symbol]["long"] = {"size": 0.0, "price": 0.0}
            await bot.calc_ideal_orders_orchestrator()
    assert pipeline.close()

    assert rust_symbol["long"]["position"]["size"] == 1.0
    # Only a side that became held after its EMA bundle was requested is
    # explicitly marked unavailable; a side held at preparation stays strict.
    assert rust_symbol["allow_missing_strategy_inputs"] is opened_after_preparation
    ema_events = [e for e in structured.events if e.event_type == "ema.unavailable"]
    if opened_after_preparation:
        assert len(ema_events) == 2
        assert ema_events[0].data["action"] == "scope_consumers_in_rust"
        reasons = ema_events[0].data["unavailable_reasons"]
        assert any(
            row["reason"] == "position_opened_after_preparation"
            and symbol in row["symbols"]["sample"]
            for row in reasons
        )
        assert caplog.text.count("action=scope_consumers_in_rust") == 1
        assert "action=mark_nontradable_until_fresh" not in caplog.text
    else:
        assert not ema_events
        assert "position_opened_after_preparation" not in caplog.text


@pytest.mark.asyncio
async def test_held_post_prep_same_symbol_reentry_after_rejected_retirement(
    monkeypatch,
):
    import queue as queue_mod
    from live import event_bus
    from live.event_bus import EventTypes, ListEventSink, LiveEventPipeline

    clock = {"utc_ms": 1_700_000_000_000}
    monkeypatch.setattr(event_bus.time, "time", lambda: clock["utc_ms"] / 1000.0)

    bot, symbol, _captured, _events = _flat_prepared_orchestrator_bot(
        monkeypatch, opened_after_preparation=True
    )
    structured = ListEventSink()
    console = ListEventSink()
    text = ListEventSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        console_sink=console,
        text_sink=text,
    )
    bot._live_event_pipeline = pipeline

    def ema_events(sink):
        return [e for e in sink.events if e.event_type == EventTypes.EMA_UNAVAILABLE]

    try:
        # Cycle 1: position opens after preparation -> enters held_post_prep on both sinks.
        await bot.calc_ideal_orders_orchestrator()
        assert pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 1
        assert ema_events(structured)[-1].data["scope"] == "held_post_prep"
        assert ema_events(structured)[-1].data["transition"] == "entered"
        assert len(ema_events(console)) == 1
        assert len(ema_events(text)) == 1

        # Cycle 2: healthy preparation clears active held_post_prep while queue.Full rejects `retired`.
        bot._held_post_prep_ema_unavailable_symbols = set()
        bot._held_post_prep_ema_unavailable_pending_entered = False
        assert bot._held_post_prep_ema_unavailable_published == {symbol}

        # Cycle 3 (10s later): same symbol reopens after preparation, first rejected by queue.Full.
        orig_put_nowait = pipeline._queue.put_nowait
        reject_entered = {"enabled": True}

        def flaky_put(item):
            ev = getattr(item, "event", item)
            if (
                reject_entered["enabled"]
                and getattr(ev, "event_type", None) == EventTypes.EMA_UNAVAILABLE
                and (getattr(ev, "data", None) or {}).get("scope") == "held_post_prep"
                and (getattr(ev, "data", None) or {}).get("transition") == "entered"
            ):
                raise queue_mod.Full()
            return orig_put_nowait(item)

        pipeline._queue.put_nowait = flaky_put
        clock["utc_ms"] += 10_000
        bot.positions[symbol]["long"] = {"size": 0.0, "price": 0.0}
        await bot.calc_ideal_orders_orchestrator()
        assert pipeline.flush(timeout=2.0) is True
        assert bot._held_post_prep_ema_unavailable_pending_entered is True
        assert len(ema_events(structured)) == 1
        assert len(ema_events(console)) == 1
        assert len(ema_events(text)) == 1

        # Cycle 4 (10s later): queue opens -> same symbol re-entry emits `entered` to both sinks!
        reject_entered["enabled"] = False
        pipeline._queue.put_nowait = orig_put_nowait
        clock["utc_ms"] += 10_000
        bot.positions[symbol]["long"] = {"size": 0.0, "price": 0.0}
        await bot.calc_ideal_orders_orchestrator()
        assert pipeline.flush(timeout=2.0) is True
        assert bot._held_post_prep_ema_unavailable_pending_entered is False
        assert len(ema_events(structured)) == 2
        assert ema_events(structured)[-1].data["scope"] == "held_post_prep"
        assert ema_events(structured)[-1].data["transition"] == "entered"
        assert len(ema_events(console)) == 2
        assert len(ema_events(text)) == 2

        # Cycle 5 (10s later): unchanged same symbol stays throttled on console & text.
        clock["utc_ms"] += 10_000
        bot.positions[symbol]["long"] = {"size": 0.0, "price": 0.0}
        await bot.calc_ideal_orders_orchestrator()
        assert pipeline.flush(timeout=2.0) is True
        assert len(ema_events(structured)) == 3
        assert "transition" not in ema_events(structured)[-1].data
        assert len(ema_events(console)) == 2
        assert len(ema_events(text)) == 2
    finally:
        assert pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_missing_ema_from_rust_defers_once_then_escalates_persistent_failure(
    monkeypatch, caplog
):
    import passivbot_rust as pbr
    from live.event_bus import ConsoleSummarySink, ListEventSink, LiveEventPipeline
    from live.hsl_live import OrdinaryPlanDeferred

    bot, symbol, _captured, _events = _flat_prepared_orchestrator_bot(
        monkeypatch, opened_after_preparation=False
    )
    structured = ListEventSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[structured], console_sink=ConsoleSummarySink()
    )
    from passivbot import Passivbot

    bot._live_event_pipeline = pipeline
    bot._emit_rust_orchestrator_returned_event = types.MethodType(
        Passivbot._emit_rust_orchestrator_returned_event, bot
    )

    def missing_ema(_input_json: str) -> str:
        raise native_pbr.MissingEmaError("MissingEma", 0)

    # Emit a recent debug succeeded return first; it must not throttle the
    # warning defer or the subsequent error escalation.
    await bot.calc_ideal_orders_orchestrator()
    assert pipeline.flush()

    monkeypatch.setattr(pbr, "compute_ideal_orders_json", missing_ema)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(OrdinaryPlanDeferred) as deferred:
            await bot.calc_ideal_orders_orchestrator()
        assert pipeline.flush()

    assert deferred.value.reason == "prepared_strategy_inputs_unavailable"
    assert deferred.value.preserves_churn_history
    assert isinstance(deferred.value.__cause__, native_pbr.MissingEmaError)
    # Emitted once through the structured console projection, not duplicated.
    assert caplog.text.count("action=defer_ordinary_plan") == 1
    assert "TEST" in caplog.text

    # Repeating on the immediately following fresh preparation escalates rather
    # than deferring unrelated ordinary orders indefinitely, and the error
    # escalation must not be suppressed by the prior defer warning throttle.
    with caplog.at_level(logging.WARNING):
        with pytest.raises(native_pbr.MissingEmaError):
            await bot.calc_ideal_orders_orchestrator()
        assert pipeline.flush()
    assert caplog.text.count("action=escalate") == 1

    # A successful plan resets the streak so a later transient error defers once again.
    monkeypatch.setattr(pbr, "compute_ideal_orders_json", _empty_orchestrator_output)
    await bot.calc_ideal_orders_orchestrator()
    monkeypatch.setattr(pbr, "compute_ideal_orders_json", missing_ema)
    with pytest.raises(OrdinaryPlanDeferred):
        await bot.calc_ideal_orders_orchestrator()
    assert pipeline.close()

    returned = [e for e in structured.events if e.event_type == "rust_orchestrator.returned"]
    assert returned[1].data["missing_ema_symbol"] == symbol
    assert returned[1].data["action"] == "defer_ordinary_plan"
    assert returned[2].data["action"] == "escalate"


def _supply_known_empty_realized_risk(bot):
    # These orchestrator-output fixtures explicitly start with no realized fills.
    # A scenario supplying a manager must retain the actual history/memory path.
    assert bot._pnls_manager is None
    bot._get_realized_memory = lambda: {"drawdown": 0.0}


def _stamp_staged_account_and_candles(bot):
    from freshness_ledger import ACCOUNT_SURFACES
    from market_snapshot import MarketSnapshot

    if bot._pnls_manager is None:
        _supply_known_empty_realized_risk(bot)
    bot._begin_authoritative_refresh_epoch()
    for surface in ACCOUNT_SURFACES:
        bot._record_authoritative_surface(surface, (surface, "fresh"))
    candle_signature, missing = bot._completed_candle_freshness_signature(
        bot._urgent_active_candle_symbols()
    )
    assert missing == []
    bot._record_authoritative_surface("completed_candles", candle_signature)
    symbols = bot._urgent_active_candle_symbols()
    snapshots = {
        symbol: MarketSnapshot(
            symbol=symbol,
            bid=99.5,
            ask=100.5,
            last=100.0,
            fetched_ms=utc_ms(),
            source="test",
        )
        for symbol in symbols
    }
    bot._record_market_snapshot_surface(symbols, snapshots)
    if getattr(bot, "market_snapshot_provider", None) is None:

        async def _get_snapshots(requested_symbols, max_age_ms=None):
            del max_age_ms
            return {
                symbol: MarketSnapshot(
                    symbol=symbol,
                    bid=99.5,
                    ask=100.5,
                    last=100.0,
                    fetched_ms=utc_ms(),
                    source="test",
                )
                for symbol in requested_symbols
            }

        bot.market_snapshot_provider = types.SimpleNamespace(
            get_snapshots=_get_snapshots
        )


def test_orchestrator_runtime_hints_reconstruct_forager_incumbents_from_open_orders():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot.positions[symbol]["long"] = {"size": 0.0, "price": 0.0}
    bot.config["bot"]["global"]["forager"]["score_hysteresis_margin"] = 0.005
    bot.open_orders[symbol] = [
        {
            "symbol": symbol,
            "side": "buy",
            "position_side": "long",
            "qty": 1.0,
            "price": 99.0,
            "reduce_only": False,
            "pb_order_type": "entry_initial_normal_long",
        }
    ]

    hints = bot._build_orchestrator_runtime_hints({symbol: 0})

    assert hints["peek_hints"]["expand_grid_long"] == []
    assert hints["peek_hints"]["expand_close_long"] == []
    assert hints["forager_hysteresis"] == {
        "incumbent_long": [0],
        "incumbent_short": [],
    }


def _make_unstuck_order(symbol="TEST/USDT", type_id=0x1234, price=100.0):
    return {
        "symbol": symbol,
        "side": "sell",
        "position_side": "long",
        "qty": 0.1,
        "price": price,
        "reduce_only": True,
        "custom_id": f"0x{type_id:04x}dummy",
    }


def _make_order(
    symbol="TEST/USDT",
    *,
    side="buy",
    position_side="long",
    qty=0.1,
    price=100.0,
    reduce_only=False,
    custom_hex=0x0001,
    execution_type="limit",
    pb_order_type=None,
):
    suffix = "ro" if reduce_only else "entry"
    if pb_order_type is None:
        action = "close_grid" if reduce_only else "entry_grid_normal"
        pb_order_type = f"{action}_{position_side}"
    return {
        "symbol": symbol,
        "side": side,
        "position_side": position_side,
        "qty": qty,
        "price": price,
        "reduce_only": reduce_only,
        "type": execution_type,
        "pb_order_type": pb_order_type,
        "id": f"{position_side}_{side}_{price}",
        "custom_id": f"0x{custom_hex:04x}{suffix}",
    }


@pytest.mark.asyncio
async def test_existing_unstuck_order_does_not_block_rust_emission(monkeypatch):
    cfg = _dummy_config()
    cfg["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"].update(
        enabled=True, max_realized_drawdown_fraction=0.02,
    )
    bot = _make_dummy_bot(cfg)
    bot._bp_defaults.update(
        {
            "unstuck_enabled": True,
            "unstuck_loss_allowance_fraction": 0.01,
            "unstuck_exposure_trigger_ratio": 0.5,
        }
    )
    bot._bot_value_defaults["total_wallet_exposure_limit_ratio"] = 0.5
    symbol = _set_basic_state(bot)
    import passivbot_rust as pbr

    fill = _DummyFillEvent(symbol, "long", 120_000, event_id="realized-loss")
    fill.pnl = -2.0
    fill.fee_paid = -0.5
    bot._pnls_manager = _DummyPnlsManager([fill])
    bot.get_exchange_time = lambda: 121_000
    monkeypatch.setattr(bot, "_pnls_lookback_start_ms", lambda: None)
    monkeypatch.setattr(bot, "_assert_pnl_history_safe_for_risk", lambda *a, **k: None)
    memory_calls = []

    def replay_realized_memory(input_json):
        memory_calls.append(json.loads(input_json))
        return native_pbr.RealizedMemoryReplay(input_json)

    monkeypatch.setattr(pbr, "RealizedMemoryReplay", replay_realized_memory)

    # Pretend an unstuck order is already live on the exchange.
    bot.open_orders[symbol] = [
        {
            "symbol": symbol,
            "side": "sell",
            "position_side": "long",
            "qty": 0.1,
            "price": 100.0,
            "reduce_only": True,
            "custom_id": bot.format_custom_id_single(
                pbr.get_order_id_type_from_string("close_unstuck_long")
            ),
        }
    ]
    assert bot.has_open_unstuck_order() is True

    bot.markets_dict = {symbol: _active_market()}
    bot.effective_min_cost = {symbol: 1.0}
    bot.trailing_prices = {
        symbol: {
            "long": {
                "min_since_open": 0.0,
                "max_since_min": 0.0,
                "max_since_open": 0.0,
                "min_since_max": 0.0,
            },
            "short": {
                "min_since_open": 0.0,
                "max_since_min": 0.0,
                "max_since_open": 0.0,
                "min_since_max": 0.0,
            },
        }
    }

    captured = {}

    async def fake_load_bundle(self, symbols, modes):
        m1_close = {symbol: {1.0: 100.0, 2.0: 100.0, (1.0 * 2.0) ** 0.5: 100.0}}
        m1_volume = {symbol: {}}
        m1_log_range = {symbol: {}}
        h1_log_range = {symbol: {}}
        return m1_close, m1_volume, m1_log_range, h1_log_range, {}, {}

    def fake_compute(input_json: str) -> str:
        captured["input"] = input_json
        return _empty_orchestrator_output(input_json)

    monkeypatch.setattr(
        bot, "_load_orchestrator_ema_bundle", types.MethodType(fake_load_bundle, bot)
    )
    monkeypatch.setattr(pbr, "compute_ideal_orders_json", fake_compute)
    _stamp_staged_account_and_candles(bot)

    await bot.calc_ideal_orders_orchestrator()

    payload = json.loads(captured["input"])
    assert payload["global"]["auto_unstuck_allowed"] is True
    assert len(memory_calls) == 1
    assert [row["net"] for row in memory_calls[0]["fills"]] == [-2.5]
    assert payload["global"]["realized_pnl_drawdown"] == 2.5
    assert payload["global"]["loss_gate_enabled"] is True
    assert payload["global"]["loss_gate_max_drawdown_fraction"] == 0.02
    assert memory_calls[0]["memory_ema_span_minutes"] > 0.0
    # One native fold supplies both policy consumers; an existing order does
    # not determine either allowance.
    assert "realized_pnl_cumsum_max" not in payload["global"]
    assert "realized_pnl_cumsum_last" not in payload["global"]
    assert "unstuck_allowance_long" not in payload["global"]
    assert "unstuck_allowance_short" not in payload["global"]


@pytest.mark.asyncio
async def test_staged_orchestrator_precondition_blocks_before_market_snapshot():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    bot.exchange = "bybit"
    symbol = _set_basic_state(bot)
    bot.markets_dict = {symbol: _active_market()}

    snapshot_calls = []

    async def fake_get_snapshots(symbols, max_age_ms=None):
        snapshot_calls.append((list(symbols), max_age_ms))
        return {}

    bot.market_snapshot_provider = types.SimpleNamespace(
        get_snapshots=fake_get_snapshots
    )
    bot._begin_authoritative_refresh_epoch()

    with pytest.raises(RuntimeError, match="staged planner precondition failed"):
        await bot.calc_ideal_orders_orchestrator()

    assert snapshot_calls == []


@pytest.mark.asyncio
async def test_staged_orchestrator_uses_market_snapshots_before_cm_fallback(
    monkeypatch,
):
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    bot.config.pop("backtest", None)
    bot.exchange = "bybit"
    bot.user_info["exchange"] = "bybit"
    symbol = _set_basic_state(bot)
    import passivbot_rust as pbr

    bot.markets_dict = {symbol: _active_market()}
    bot.effective_min_cost = {symbol: 1.0}
    bot.qty_steps[symbol] = 1.0
    bot.min_qtys[symbol] = 1.0
    bot.min_costs[symbol] = 120.0
    monkeypatch.setattr(
        __import__("passivbot").pbr, "calc_min_entry_qty_py",
        lambda price, c_mult, qty_step, min_qty, min_cost: math.ceil(min_cost / price),
    )
    bot.trailing_prices = {
        symbol: {
            "long": {
                "min_since_open": 0.0,
                "max_since_min": 0.0,
                "max_since_open": 0.0,
                "min_since_max": 0.0,
            },
            "short": {
                "min_since_open": 0.0,
                "max_since_min": 0.0,
                "max_since_open": 0.0,
                "min_since_max": 0.0,
            },
        }
    }

    from market_snapshot import MarketSnapshot

    cm_calls = []
    snapshot_calls = []
    call_order = []

    async def fake_get_last_prices(symbols, max_age_ms=None):
        cm_calls.append((list(symbols), max_age_ms))
        return {s: 101.0 for s in symbols}

    async def fake_get_snapshots(symbols, max_age_ms=None):
        call_order.append("market_snapshot")
        snapshot_calls.append((list(symbols), max_age_ms))
        return {
            s: MarketSnapshot(
                symbol=s,
                bid=100.5,
                ask=101.5,
                last=101.0,
                fetched_ms=utc_ms(),
                source="test",
            )
            for s in symbols
        }

    async def fake_load_bundle(self, symbols, modes):
        call_order.append("ema_bundle")
        m1_close = {symbol: {1.0: 100.0, 2.0: 100.0}}
        m1_volume = {symbol: {10.0: 1_000.0}}
        m1_log_range = {symbol: {10.0: 0.01}}
        h1_log_range = {symbol: {10.0: 0.01}}
        return m1_close, m1_volume, m1_log_range, h1_log_range, {}, {}

    captured = {}

    def fake_compute(input_json: str) -> str:
        captured["input"] = json.loads(input_json)
        return _empty_orchestrator_output(input_json)

    bot.cm.get_last_prices = fake_get_last_prices
    bot.market_snapshot_provider = types.SimpleNamespace(
        get_snapshots=fake_get_snapshots
    )
    monkeypatch.setattr(
        bot, "_load_orchestrator_ema_bundle", types.MethodType(fake_load_bundle, bot)
    )
    monkeypatch.setattr(pbr, "compute_ideal_orders_json", fake_compute)
    from freshness_ledger import ACCOUNT_SURFACES

    _supply_known_empty_realized_risk(bot)
    bot._begin_authoritative_refresh_epoch()
    for surface in ACCOUNT_SURFACES:
        bot._record_authoritative_surface(surface, (surface, "fresh"))
    candle_signature, _missing = bot._completed_candle_freshness_signature(
        bot._urgent_active_candle_symbols()
    )
    bot._record_authoritative_surface("completed_candles", candle_signature)

    await bot.calc_ideal_orders_orchestrator()

    assert "backtest" not in bot.config
    assert "market_order_slippage_fraction" not in captured["input"]["global"]
    assert call_order == ["ema_bundle", "market_snapshot"]
    assert snapshot_calls == [([symbol], 5_000)]
    assert cm_calls == []
    rust_symbol = captured["input"]["symbols"][0]
    assert rust_symbol["order_book"]["bid"] == pytest.approx(100.5)
    assert rust_symbol["order_book"]["ask"] == pytest.approx(101.5)
    assert rust_symbol["effective_min_cost"] == pytest.approx(202.0)


@pytest.mark.asyncio
async def test_orchestrator_marks_ema_unavailable_symbols_non_tradable(monkeypatch):
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    bot.exchange = "bybit"
    bot.user_info["exchange"] = "bybit"
    managed_symbol = _set_basic_state(bot)
    flat_symbol = "ALT/USDT"
    bot.active_symbols = [managed_symbol, flat_symbol]
    bot.open_orders[flat_symbol] = []
    bot.effective_min_cost[managed_symbol] = 1.0
    bot.positions[flat_symbol] = {
        "long": {"size": 0.0, "price": 0.0},
        "short": {"size": 0.0, "price": 0.0},
    }
    for attr, value in (
        ("qty_steps", 0.01),
        ("price_steps", 0.01),
        ("min_qtys", 0.0),
        ("min_costs", 0.0),
        ("c_mults", 1.0),
        ("effective_min_cost", 1.0),
    ):
        getattr(bot, attr)[flat_symbol] = value
    bot.markets_dict = {managed_symbol: _active_market(), flat_symbol: _active_market()}
    bot.PB_modes = {
        "long": {managed_symbol: "normal", flat_symbol: "normal"},
        "short": {managed_symbol: "manual", flat_symbol: "manual"},
    }
    for symbol in (managed_symbol, flat_symbol):
        bot.trailing_prices[symbol] = {
            "long": {
                "min_since_open": 0.0,
                "max_since_min": 0.0,
                "max_since_open": 0.0,
                "min_since_max": 0.0,
            },
            "short": {
                "min_since_open": 0.0,
                "max_since_min": 0.0,
                "max_since_open": 0.0,
                "min_since_max": 0.0,
            },
        }

    from market_snapshot import MarketSnapshot
    import passivbot_rust as pbr

    async def fake_get_snapshots(symbols, max_age_ms=None):
        return {
            s: MarketSnapshot(
                symbol=s,
                bid=100.5,
                ask=101.5,
                last=101.0,
                fetched_ms=utc_ms(),
                source="test",
            )
            for s in symbols
        }

    async def fake_load_bundle(self, symbols, modes):
        self._orchestrator_ema_unavailable_symbols = {flat_symbol}
        m1_close = {symbol: {1.0: 100.0, 2.0: 100.0} for symbol in symbols}
        m1_volume = {symbol: {10.0: 1_000.0} for symbol in symbols}
        m1_log_range = {symbol: {10.0: 0.01} for symbol in symbols}
        h1_log_range = {symbol: {10.0: 0.01} for symbol in symbols}
        return m1_close, m1_volume, m1_log_range, h1_log_range, {}, {}

    captured = {}

    def fake_compute(input_json: str) -> str:
        captured["input"] = json.loads(input_json)
        return _empty_orchestrator_output(input_json)

    bot.market_snapshot_provider = types.SimpleNamespace(
        get_snapshots=fake_get_snapshots
    )
    monkeypatch.setattr(
        bot, "_load_orchestrator_ema_bundle", types.MethodType(fake_load_bundle, bot)
    )
    monkeypatch.setattr(pbr, "compute_ideal_orders_json", fake_compute)

    from freshness_ledger import ACCOUNT_SURFACES

    _supply_known_empty_realized_risk(bot)
    bot._begin_authoritative_refresh_epoch()
    for surface in ACCOUNT_SURFACES:
        bot._record_authoritative_surface(surface, (surface, "fresh"))
    candle_signature, _missing = bot._completed_candle_freshness_signature(
        bot._urgent_active_candle_symbols()
    )
    bot._record_authoritative_surface("completed_candles", candle_signature)

    await bot.calc_ideal_orders_orchestrator()

    tradable_by_symbol = {
        item["symbol_idx"]: item["tradable"] for item in captured["input"]["symbols"]
    }
    symbol_to_idx = {s: i for i, s in enumerate(sorted([managed_symbol, flat_symbol]))}
    assert tradable_by_symbol[symbol_to_idx[managed_symbol]] is True
    assert tradable_by_symbol[symbol_to_idx[flat_symbol]] is False


@pytest.mark.asyncio
async def test_staged_market_snapshot_missing_symbols_do_not_use_cm_fallback():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    cm_calls = []

    async def fake_get_last_prices(symbols, max_age_ms=None):
        cm_calls.append((list(symbols), max_age_ms))
        return {s: 101.0 for s in symbols}

    async def fake_get_snapshots(symbols, max_age_ms=None):
        return {}

    bot.cm.get_last_prices = fake_get_last_prices
    bot.market_snapshot_provider = types.SimpleNamespace(
        get_snapshots=fake_get_snapshots
    )

    with pytest.raises(RuntimeError, match="staged market snapshots incomplete"):
        await bot._get_orchestrator_market_snapshots([symbol])

    assert cm_calls == []


@pytest.mark.asyncio
async def test_manual_mode_skips_side_orders(monkeypatch):
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)

    bot.PB_modes["long"][symbol] = "manual"
    bot.open_orders[symbol] = [
        _make_order(
            symbol, side="buy", position_side="long", price=101.0, custom_hex=0x0002
        )
    ]
    bot.active_symbols = [symbol]

    async def fake_calc(self):
        return {}

    bot.calc_ideal_orders = types.MethodType(fake_calc, bot)

    async def fake_mprice(sym, **kwargs):
        return 100.0

    bot.cm.get_current_close = fake_mprice

    to_cancel, to_create = await bot.calc_orders_to_cancel_and_create()

    assert to_cancel == []
    assert to_create == []


@pytest.mark.asyncio
async def test_tp_only_filters_entry_orders(monkeypatch):
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)

    bot.PB_modes["long"][symbol] = "tp_only"
    bot.open_orders[symbol] = []
    bot.active_symbols = [symbol]

    async def fake_calc(self):
        return {
            symbol: [
                _make_order(
                    symbol,
                    side="buy",
                    position_side="long",
                    price=101.0,
                    reduce_only=False,
                    custom_hex=0x0003,
                ),
                _make_order(
                    symbol,
                    side="sell",
                    position_side="long",
                    price=102.0,
                    reduce_only=True,
                    custom_hex=0x0004,
                ),
            ]
        }

    bot.calc_ideal_orders = types.MethodType(fake_calc, bot)

    async def fake_mprice(sym, **kwargs):
        return 100.0

    bot.cm.get_current_close = fake_mprice

    to_cancel, to_create = await bot.calc_orders_to_cancel_and_create()

    assert to_cancel == []
    assert len(to_create) == 1
    assert to_create[0]["reduce_only"] is True
    assert to_create[0]["price"] == 102.0


@pytest.mark.asyncio
async def test_tp_only_with_active_entry_cancellation_filters_entries_but_keeps_entry_cancels(
    monkeypatch,
):
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)

    bot.PB_modes["long"][symbol] = "tp_only_with_active_entry_cancellation"
    bot.open_orders[symbol] = [
        _make_order(
            symbol,
            side="buy",
            position_side="long",
            price=101.0,
            reduce_only=False,
            custom_hex=0x0101,
        )
    ]
    bot.active_symbols = [symbol]

    async def fake_calc(self):
        return {
            symbol: [
                _make_order(
                    symbol,
                    side="buy",
                    position_side="long",
                    price=102.0,
                    reduce_only=False,
                    custom_hex=0x0102,
                ),
                _make_order(
                    symbol,
                    side="sell",
                    position_side="long",
                    price=103.0,
                    reduce_only=True,
                    custom_hex=0x0103,
                ),
            ]
        }

    bot.calc_ideal_orders = types.MethodType(fake_calc, bot)

    async def fake_mprice(sym, **kwargs):
        return 100.0

    bot.cm.get_current_close = fake_mprice

    to_cancel, to_create = await bot.calc_orders_to_cancel_and_create()

    assert len(to_cancel) == 1
    assert to_cancel[0]["reduce_only"] is False
    assert to_cancel[0]["price"] == 101.0
    assert len(to_create) == 1
    assert to_create[0]["reduce_only"] is True
    assert to_create[0]["price"] == 103.0


def test_runtime_forced_mode_takes_precedence_over_config():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)

    bot.config["live"]["modes"]["long"] = "manual"
    bot._runtime_forced_modes["long"][symbol] = "panic"

    assert bot.get_forced_PB_mode("long", symbol) == "panic"


def test_executable_orders_take_execution_type_from_rust_only():
    # The Rust orchestrator is the single source of execution-type truth:
    # execution type and priority pass through verbatim, and a short tuple is a
    # broken producer that must fail loudly rather than silently downgrade a
    # panic market close to a limit order.
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    import passivbot_rust as pbr

    panic_id = pbr.get_order_id_type_from_string("close_panic_long")
    last_prices = {symbol: 100.0}

    for execution_type in ("market", "limit"):
        ideal_orders = {
            symbol: [
                (
                    0.1,
                    100.0,
                    "close_panic_long",
                    panic_id,
                    execution_type,
                    "risk_critical",
                )
            ]
        }
        orders, _ = bot._to_executable_orders(ideal_orders, last_prices)
        assert orders[symbol][0]["type"] == execution_type
        assert orders[symbol][0]["execution_priority"] == "risk_critical"

    with pytest.raises(ValueError, match="missing execution_type"):
        bot._to_executable_orders(
            {symbol: [(0.1, 100.0, "close_panic_long", panic_id)]}, last_prices
        )
    with pytest.raises(
        ValueError, match="missing execution_type or execution_priority"
    ):
        bot._to_executable_orders(
            {symbol: [(0.1, 100.0, "close_panic_long", panic_id, "stop")]},
            last_prices,
        )
    with pytest.raises(ValueError, match="invalid execution_type"):
        bot._to_executable_orders(
            {
                symbol: [
                    (0.1, 100.0, "close_panic_long", panic_id, "stop", "risk_critical")
                ]
            },
            last_prices,
        )


@pytest.mark.asyncio
async def test_orders_sorted_by_market_diff(monkeypatch):
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)

    bot.PB_modes["long"][symbol] = "normal"
    bot.open_orders[symbol] = [
        _make_order(
            symbol, side="buy", position_side="long", price=102.0, custom_hex=0x0005
        ),
        _make_order(
            symbol, side="buy", position_side="long", price=97.0, custom_hex=0x0006
        ),
    ]
    bot.active_symbols = [symbol]

    async def fake_calc(self):
        return {
            symbol: [
                _make_order(
                    symbol,
                    side="buy",
                    position_side="long",
                    price=101.0,
                    custom_hex=0x0007,
                ),
                _make_order(
                    symbol,
                    side="buy",
                    position_side="long",
                    price=95.0,
                    custom_hex=0x0008,
                ),
            ]
        }

    bot.calc_ideal_orders = types.MethodType(fake_calc, bot)

    async def fake_mprice(sym, **kwargs):
        return 100.0

    bot.cm.get_current_close = fake_mprice

    to_cancel, to_create = await bot.calc_orders_to_cancel_and_create()

    assert [order["price"] for order in to_cancel] == [102.0, 97.0]
    assert [order["price"] for order in to_create] == [101.0, 95.0]


def test_latest_fill_anchor_prefers_intra_millisecond_chain_terminal():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    bot._pnls_manager = _DummyPnlsManager(_same_millisecond_cohort(symbol))

    anchors = bot._latest_fill_position_change_anchors()

    anchor = anchors[(symbol, "long")]
    assert anchor["psize"] == 655.06
    assert anchor["epoch"].endswith("1109260071634171")
    assert bot._fill_anchor_matches_size(symbol, 655.06, anchor)


def test_latest_fill_anchor_keeps_list_order_for_ambiguous_cohort():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    events = _same_millisecond_cohort(symbol)
    # A cohort that does not chain (both fills claim the same predecessor)
    # stays ambiguous, so the cached order remains authoritative.
    events[1].psize = 651.17
    bot._pnls_manager = _DummyPnlsManager(events)

    anchors = bot._latest_fill_position_change_anchors()

    assert anchors[(symbol, "long")]["psize"] == 651.17


def test_latest_fill_anchor_terminal_accepts_tiny_fill_at_large_position_size():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    timestamp = 1_785_241_167_526
    events = [
        _DummyFillEvent(
            symbol,
            "long",
            timestamp,
            "large-head",
            psize=1_000_000.0,
            pprice=100.0,
            side="buy",
            qty=1.0,
            price=100.0,
        ),
        _DummyFillEvent(
            symbol,
            "long",
            timestamp,
            "tiny-terminal",
            psize=1_000_000.0005,
            pprice=100.0,
            side="buy",
            qty=0.0005,
            price=100.0,
        ),
    ]

    assert bot._terminal_same_timestamp_fill_index(events, [0, 1]) == 1


def test_latest_fill_anchor_ignores_position_state_for_ambiguous_raw_cohort():
    cfg = _dummy_config()
    bot = _make_dummy_bot(cfg)
    symbol = _set_basic_state(bot)
    timestamp = 1_785_241_167_526

    def _event(
        event_id: str,
        side: str,
        start_position: float,
        psize: float,
        pprice: float,
    ):
        qty = 1.0
        return _DummyFillEvent(
            symbol,
            "long",
            timestamp,
            event_id,
            psize=psize,
            pprice=pprice,
            side=side,
            qty=qty if side == "buy" else -qty,
            price=pprice,
            source_ids=[event_id],
            raw=[
                {
                    "source": "fetch_my_trades",
                    "data": {
                        "id": event_id,
                        "side": side,
                        "amount": qty,
                        "price": pprice,
                        "info": {
                            "tid": event_id,
                            "side": side,
                            "sz": str(qty),
                            "px": str(pprice),
                            "startPosition": str(start_position),
                            "dir": "Open Long" if side == "buy" else "Close Long",
                        },
                    },
                }
            ],
        )

    events = [
        _event("buy-1", "buy", 0.0, 1.0, 100.0),
        _event("buy-2", "buy", 0.0, 1.0, 102.0),
        _event("sell-1", "sell", 1.0, 0.0, 0.0),
    ]
    bot.positions[symbol]["long"] = {"size": 1.0, "price": 102.0}
    bot._pnls_manager = _DummyPnlsManager(events)

    first_anchor = bot._latest_fill_position_change_anchors()[(symbol, "long")]
    bot.positions[symbol]["long"] = {"size": 0.0, "price": 0.0}
    second_anchor = bot._latest_fill_position_change_anchors()[(symbol, "long")]

    assert first_anchor == second_anchor
    assert first_anchor["epoch"].endswith("sell-1")
    assert first_anchor["psize"] == 0.0


def _same_millisecond_cohort(symbol: str) -> list:
    """Two fills sharing one millisecond, cached in reverse execution order."""
    closing_fill = _DummyFillEvent(
        symbol,
        "long",
        1_785_241_167_526,
        "952357507764053",
        psize=653.02,
        pprice=56.2462,
        side="sell",
        qty=0.19,
        price=54.438,
    )
    opening_fill = _DummyFillEvent(
        symbol,
        "long",
        1_785_241_167_526,
        "1109260071634171",
        psize=655.06,
        pprice=56.2405,
        side="buy",
        qty=2.04,
        price=54.439,
    )
    return [opening_fill, closing_fill]
