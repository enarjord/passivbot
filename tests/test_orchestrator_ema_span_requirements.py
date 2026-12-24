"""Direct tests for the orchestrator EMA span-requirement calculation.

``Passivbot._orchestrator_ema_span_requirements`` is the synchronous phase of
``_collect_orchestrator_ema_bundle`` that decides which EMA spans the bundle
must request. These tests pin its output on lightweight stubs without any
candle I/O.
"""

import copy
import inspect
import math

import pytest

from passivbot import Passivbot, _OrchestratorEmaSpanRequirements


def _strategy(
    *,
    span0=10.0,
    span1=40.0,
    m1_span=60.0,
    h1_span=24.0,
    entry_m1=0.0,
    entry_h1=0.0,
    close_m1=0.0,
    close_h1=0.0,
    top_level_spans=None,
):
    params = {
        "log_range_ema_span_minutes": m1_span,
        "log_range_ema_span_1h_candles": h1_span,
        "entry": {
            "ema_span_0_minutes": span0,
            "ema_span_1_minutes": span1,
            "threshold_log_range_1m_slope": entry_m1,
            "threshold_log_range_1h_slope": entry_h1,
        },
        "close": {
            "threshold_log_range_1m_slope": close_m1,
            "threshold_log_range_1h_slope": close_h1,
        },
    }
    if top_level_spans is not None:
        params["ema_span_0_minutes"], params["ema_span_1_minutes"] = top_level_spans
    return params


_UNSTUCK_OFF = {
    "unstuck_enabled": False,
    "unstuck_ema_gating_enabled": False,
}


def _unstuck_on(**overrides):
    values = {
        "unstuck_enabled": True,
        "unstuck_ema_gating_enabled": True,
        "unstuck_loss_allowance_fraction": 0.01,
        "unstuck_exposure_trigger_ratio": 0.5,
        "total_wallet_exposure_limit_ratio": 1.0,
        "unstuck_ema_span_0_minutes": 100.0,
        "unstuck_ema_span_1_minutes": 400.0,
    }
    values.update(overrides)
    return values


class _StrategyBot:
    """Stub with the canonical nested strategy getter."""

    def __init__(
        self,
        *,
        strategies=None,
        bp_values=None,
        positions=None,
        forager_sides=(),
        forager_spans=None,
        score_weights=None,
    ):
        self.config = {"bot": {"long": {"enabled": True}, "short": {"enabled": True}}}
        self.strategies = strategies or {}
        self.bp_values = bp_values or {}
        self.positions = positions or set()
        self.forager_sides = set(forager_sides)
        self.forager_spans = forager_spans or {}
        self.score_weights = score_weights or {}

    def _strategy_params_to_rust_dict(self, pside, symbol):
        return copy.deepcopy(self.strategies.get((pside, symbol), _strategy()))

    def bp(self, pside, key, symbol=None):
        side_values = self.bp_values.get((pside, symbol), _UNSTUCK_OFF)
        return side_values[key]

    def has_position(self, pside=None, symbol=None):
        return (pside, symbol) in self.positions

    def is_forager_mode(self, pside=None):
        if pside is None:
            return bool(self.forager_sides)
        return pside in self.forager_sides

    def bot_value(self, pside, key):
        if key == "forager_score_weights":
            if pside not in self.score_weights:
                raise AssertionError(f"score weights read for {pside}")
            return self.score_weights[pside]
        return self.forager_spans.get((pside, key), 0.0)


class _LegacyBpBot:
    """Stub exposing only legacy flat ``bp`` values (no strategy getter)."""

    def __init__(self, values):
        self.config = {"bot": {"long": {"enabled": True}, "short": {"enabled": True}}}
        self.values = values

    def bp(self, pside, key, symbol=None):
        return self.values[(pside, key)]

    def has_position(self, pside=None, symbol=None):
        return False


def _requirements(bot, symbols, *, modes=None, strategy_kind="trailing_martingale"):
    return Passivbot._orchestrator_ema_span_requirements(
        bot, symbols, modes or {"long": {}, "short": {}}, strategy_kind
    )


def test_trailing_martingale_close_spans_use_entry_spans_and_geometric_mean():
    bot = _StrategyBot(
        strategies={
            ("long", "BTC"): _strategy(span0=10.0, span1=40.0),
            ("short", "BTC"): _strategy(span0=30.0, span1=30.0),
            ("long", "ETH"): _strategy(span0=0.0, span1=40.0),
            ("short", "ETH"): _strategy(span0=0.0, span1=0.0),
        }
    )

    req = _requirements(bot, ["BTC", "ETH"])

    assert isinstance(req, _OrchestratorEmaSpanRequirements)
    assert req.need_close_spans == {"BTC": {10.0, 40.0, 20.0, 30.0}, "ETH": {40.0}}
    assert req.need_unstuck_close_spans == {"BTC": set(), "ETH": set()}


def test_ema_anchor_close_spans_use_top_level_spans():
    bot = _StrategyBot(
        strategies={
            (pside, "BTC"): _strategy(
                span0=999.0, span1=999.0, top_level_spans=(16.0, 64.0)
            )
            for pside in ("long", "short")
        }
    )

    req = _requirements(bot, ["BTC"], strategy_kind="ema_anchor")

    assert req.need_close_spans == {"BTC": {16.0, 64.0, 32.0}}


def test_invalid_strategy_ema_span_raises():
    bot = _StrategyBot(strategies={("long", "BTC"): _strategy(span0=math.nan)})

    with pytest.raises(ValueError, match=r"strategy long\.ema_span_0_minutes"):
        _requirements(bot, ["BTC"])


def test_unstuck_spans_required_only_when_gated_unstuck_can_act():
    bot = _StrategyBot(
        bp_values={("long", "BTC"): _unstuck_on()},
        positions={("long", "BTC")},
    )

    req = _requirements(bot, ["BTC"])

    assert req.need_unstuck_close_spans == {"BTC": {100.0, 400.0, 200.0}}


@pytest.mark.parametrize(
    "bp_overrides, has_position, mode",
    [
        ({"unstuck_enabled": False}, True, None),
        ({"unstuck_ema_gating_enabled": False}, True, None),
        ({"unstuck_loss_allowance_fraction": 0.0}, True, None),
        ({"unstuck_exposure_trigger_ratio": 0.0}, True, None),
        ({"total_wallet_exposure_limit_ratio": 0.0}, True, None),
        ({}, False, None),
        ({}, True, "panic"),
        ({}, True, "manual"),
        ({}, True, "unrecognized_mode"),
    ],
)
def test_unstuck_spans_not_required_when_gating_inactive(
    bp_overrides, has_position, mode
):
    bot = _StrategyBot(
        bp_values={("long", "BTC"): _unstuck_on(**bp_overrides)},
        positions={("long", "BTC")} if has_position else set(),
    )

    req = _requirements(bot, ["BTC"], modes={"long": {"BTC": mode}, "short": {}})

    assert req.need_unstuck_close_spans == {"BTC": set()}


@pytest.mark.parametrize("mode", [None, "normal", "graceful_stop", "tp_only"])
def test_unstuck_spans_required_for_modes_that_keep_unstuck_active(mode):
    bot = _StrategyBot(
        bp_values={("long", "BTC"): _unstuck_on()},
        positions={("long", "BTC")},
    )

    req = _requirements(bot, ["BTC"], modes={"long": {"BTC": mode}, "short": {}})

    assert req.need_unstuck_close_spans == {"BTC": {100.0, 400.0, 200.0}}


def test_invalid_required_unstuck_span_raises():
    bot = _StrategyBot(
        bp_values={("long", "BTC"): _unstuck_on(unstuck_ema_span_1_minutes=0.0)},
        positions={("long", "BTC")},
    )

    with pytest.raises(ValueError, match="invalid unstuck EMA spans for BTC long"):
        _requirements(bot, ["BTC"])


def test_log_range_spans_required_only_when_a_slope_consumes_them():
    bot = _StrategyBot(
        strategies={
            ("long", "BTC"): _strategy(m1_span=60.0, h1_span=24.0, entry_m1=0.5),
            ("short", "BTC"): _strategy(m1_span=90.0, h1_span=48.0, close_h1=-0.2),
            ("long", "ETH"): _strategy(m1_span=60.0, h1_span=24.0),
            ("short", "ETH"): _strategy(m1_span=0.0, h1_span=0.0, entry_m1=1.0, entry_h1=1.0),
        }
    )

    req = _requirements(bot, ["BTC", "ETH"])

    assert req.need_m1_lr_spans == {"BTC": {60.0}, "ETH": set()}
    assert req.need_h1_lr_spans == {"BTC": {48.0}, "ETH": set()}


def test_forager_spans_and_score_weight_gating():
    bot = _StrategyBot(
        forager_sides={"long"},
        forager_spans={
            ("long", "forager_volume_ema_span_minutes"): 1440.0,
            ("long", "forager_log_range_ema_span_minutes"): 720.0,
            ("short", "forager_volume_ema_span_minutes"): 360.0,
            ("short", "forager_log_range_ema_span_minutes"): 720.0,
        },
        # Short is not in forager mode, so its weights must not be read.
        score_weights={"long": {"volume": 1.0, "log_range": 0.0}},
    )

    req = _requirements(bot, ["BTC"])

    assert (req.vol_span_long, req.lr_span_long) == (1440.0, 720.0)
    assert (req.vol_span_short, req.lr_span_short) == (360.0, 720.0)
    assert req.m1_volume_spans == [360.0, 1440.0]
    assert req.m1_lr_spans == [720.0]
    assert req.required_forager_volume_spans == {1440.0}
    assert req.required_forager_m1_lr_spans == set()


def test_forager_zero_span_is_not_required_even_with_weight():
    bot = _StrategyBot(
        forager_sides={"long", "short"},
        forager_spans={
            ("long", "forager_volume_ema_span_minutes"): 0.0,
            ("long", "forager_log_range_ema_span_minutes"): 30.0,
            ("short", "forager_volume_ema_span_minutes"): 60.0,
            ("short", "forager_log_range_ema_span_minutes"): 30.0,
        },
        score_weights={
            "long": {"volume": 1.0, "log_range": 1.0},
            "short": {"volume": 1.0, "log_range": 0.5},
        },
    )

    req = _requirements(bot, ["BTC"])

    assert req.m1_volume_spans == [60.0]
    assert req.required_forager_volume_spans == {60.0}
    assert req.required_forager_m1_lr_spans == {30.0}


@pytest.mark.parametrize(
    "weights, exc, match",
    [
        ([1.0], TypeError, "forager_score_weights must be a dict"),
        ({"log_range": 1.0}, KeyError, "forager_score_weights.volume"),
        ({"volume": "bad", "log_range": 1.0}, ValueError, "score_weights.volume"),
    ],
)
def test_invalid_forager_score_weights_raise(weights, exc, match):
    bot = _StrategyBot(
        forager_sides={"long"},
        forager_spans={("long", "forager_volume_ema_span_minutes"): 60.0},
        score_weights={"long": weights},
    )

    with pytest.raises(exc, match=match):
        _requirements(bot, ["BTC"])


def test_legacy_bp_stub_path_and_bundle_h1_fallback_chain():
    values = {}
    for pside in ("long", "short"):
        values.update(
            {
                (pside, "unstuck_enabled"): False,
                (pside, "ema_span_0_minutes"): 10.0,
                (pside, "ema_span_1_minutes"): 90.0,
                (pside, "entry_log_range_ema_span_minutes"): 15.0,
                (pside, "entry_log_range_1m_slope"): 0.0,
                (pside, "close_log_range_1m_slope"): 0.0,
                (pside, "entry_log_range_1h_slope"): 1.0,
                (pside, "close_log_range_1h_slope"): 0.0,
            }
        )
    values[("long", "close_log_range_1m_slope")] = 0.3
    # Long: the primary 1h key is absent, so the bundle falls back to the
    # legacy volatility span.
    values[("long", "entry_volatility_ema_span_hours")] = 12.0
    # Short: only ``log_range_ema_span_1h_candles`` is set, which the bundle
    # does not consult (unlike the warmup helper).
    values[("short", "log_range_ema_span_1h_candles")] = 36.0
    bot = _LegacyBpBot(values)

    req = _requirements(bot, ["BTC"])

    assert req.need_close_spans == {"BTC": {10.0, 90.0, 30.0}}
    assert req.need_m1_lr_spans == {"BTC": {15.0}}
    assert req.need_h1_lr_spans == {"BTC": {12.0}}
    assert req.m1_volume_spans == []
    assert req.required_forager_volume_spans == set()
    assert req.required_forager_m1_lr_spans == set()
    # The warmup helper keeps its wider three-key fallback chain.
    assert Passivbot._live_required_h1_log_range_span(bot, "short", "BTC") == 36.0
    assert Passivbot._live_required_h1_log_range_span(bot, "long", "BTC") == 12.0


def test_legacy_bp_primary_h1_key_wins_in_both_call_sites():
    values = {
        ("long", "unstuck_enabled"): False,
        ("long", "entry_log_range_ema_span_1h_candles"): 6.0,
        ("long", "entry_volatility_ema_span_hours"): 12.0,
        ("long", "log_range_ema_span_1h_candles"): 18.0,
        ("long", "close_log_range_1h_slope"): 1.0,
        ("short", "unstuck_enabled"): False,
    }
    bot = _LegacyBpBot(values)

    req = _requirements(bot, ["BTC"])

    assert req.need_h1_lr_spans == {"BTC": {6.0}}
    assert req.need_close_spans == {"BTC": set()}
    assert Passivbot._live_required_h1_log_range_span(bot, "long", "BTC") == 6.0


def test_legacy_bp_invalid_value_raises():
    values = {
        ("long", "unstuck_enabled"): False,
        ("long", "ema_span_0_minutes"): math.inf,
    }

    with pytest.raises(ValueError, match=r"legacy strategy long\.ema_span_0_minutes"):
        _requirements(_LegacyBpBot(values), ["BTC"])


def test_live_required_h1_span_uses_strategy_getter():
    bot = _StrategyBot(
        strategies={("long", "BTC"): _strategy(h1_span=24.0, entry_h1=1.0)}
    )

    assert Passivbot._live_required_h1_log_range_span(bot, "long", "BTC") == 24.0
    assert Passivbot._live_required_h1_log_range_span(bot, "short", "BTC") == 0.0


def test_required_h1_span_helper_takes_no_strategy_kind():
    params = inspect.signature(
        Passivbot._required_h1_log_range_span_for_strategy
    ).parameters
    assert "strategy_kind" not in params
    assert Passivbot._required_h1_log_range_span_for_strategy(
        _strategy(h1_span=24.0, close_h1=0.1), pside="long", symbol="BTC"
    ) == 24.0


def test_requirements_do_not_mutate_bot_state():
    bot = _StrategyBot(
        strategies={("long", "BTC"): _strategy(entry_m1=1.0, close_h1=1.0)},
        bp_values={("long", "BTC"): _unstuck_on()},
        positions={("long", "BTC")},
        forager_sides={"long"},
        forager_spans={("long", "forager_volume_ema_span_minutes"): 60.0},
        score_weights={"long": {"volume": 1.0, "log_range": 1.0}},
    )
    before = copy.deepcopy(vars(bot))

    _requirements(bot, ["BTC"])

    assert vars(bot) == before


@pytest.mark.parametrize("enabled,disabled", [("long", "short"), ("short", "long")])
def test_hourly_demand_is_side_specific_across_planner_and_warmup(enabled, disabled):
    from passivbot import compute_live_warmup_windows

    symbols = ["OVERRIDE", "CANDIDATE", "BOTH", "DISABLED_HELD"]
    bot = _StrategyBot(
        strategies={
            **{(disabled, s): _strategy(h1_span=48.25, close_h1=-0.2) for s in symbols},
            (enabled, "OVERRIDE"): _strategy(entry_m1=0.1),
            (enabled, "CANDIDATE"): _strategy(h1_span=12.5, entry_h1=0.1),
            (enabled, "BOTH"): _strategy(h1_span=12.5, close_h1=0.1),
        },
        positions={
            (enabled, "OVERRIDE"), (enabled, "BOTH"), (disabled, "BOTH"),
            (disabled, "DISABLED_HELD"),
        },
    )
    bot.config["bot"][disabled]["enabled"] = False
    bot.open_orders = {"OVERRIDE": [{"position_side": disabled, "reduce_only": False}]}
    modes = {
        disabled: {"OVERRIDE": "normal", "DISABLED_HELD": "tp_only"},
        enabled: {"CANDIDATE": "graceful_stop"},
    }
    expected = {
        "OVERRIDE": set(), "CANDIDATE": {12.5}, "BOTH": {12.5, 48.25},
        "DISABLED_HELD": {48.25},
    }
    req = _requirements(bot, symbols, modes=modes)
    assert req.need_h1_lr_spans == expected
    assert req.need_m1_lr_spans["OVERRIDE"] == {60.0}
    assert req.need_close_spans["OVERRIDE"] == {10.0, 20.0, 40.0}
    assert Passivbot._live_required_h1_log_range_span(bot, disabled, "OVERRIDE") == 0
    assert Passivbot._live_required_h1_log_range_span(bot, disabled, "DISABLED_HELD") == 48.25
    _, hours, _ = compute_live_warmup_windows(
        {side: set(symbols) for side in (enabled, disabled)}, bot.bp,
        strategy_lookup=Passivbot._live_strategy_warmup_lookup(bot),
    )
    assert hours == {s: math.ceil(max(spans, default=0)) for s, spans in expected.items()}

    # The next calculation sees the fill even if activation and modes did not change.
    bot.positions.add((disabled, "OVERRIDE"))
    assert _requirements(bot, symbols, modes=modes).need_h1_lr_spans["OVERRIDE"] == {48.25}
    bot.config["bot"][disabled]["enabled"] = True
    bot.strategies[disabled, "CANDIDATE"]["log_range_ema_span_1h_candles"] = 12.5
    assert _requirements(bot, symbols).need_h1_lr_spans["CANDIDATE"] == {12.5}


def test_ema_anchor_disabled_held_offset_survives_without_either_side_enabled():
    from passivbot import compute_live_warmup_windows

    bot = _StrategyBot(positions={("short", "HELD")})
    bot.config["bot"]["portfolio"] = {"strategy_kind": "ema_anchor"}
    bot._strategy_params_to_rust_dict = Passivbot._strategy_params_to_rust_dict.__get__(bot)
    for side, span in (("long", 72.0), ("short", 16.25)):
        bot.config["bot"][side] = {
            "enabled": False,
            "strategy": {
                "ema_anchor": {
                    "offset_log_range_ema_span_1h_candles": span,
                    "offset_log_range_1h_slope": 0.1,
                },
            },
        }
    symbols = ["HELD", "FLAT"]
    req = _requirements(bot, symbols, strategy_kind="ema_anchor")
    assert req.need_h1_lr_spans == {"HELD": {16.25}, "FLAT": set()}
    _, hours, _ = compute_live_warmup_windows(
        {side: set(symbols) for side in ("long", "short")}, bot.bp,
        strategy_lookup=Passivbot._live_strategy_warmup_lookup(bot),
    )
    assert hours == {"HELD": 17, "FLAT": 0}
