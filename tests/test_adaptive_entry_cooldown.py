"""RMS, dynamic duration, side scoping and disabled-policy regressions."""
from config.universe import set_side_universe_sources

import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from config import get_template_config, prepare_config
from config.bot_inheritance import apply_bot_config_patch
from config.schema import get_expanded_config_prototype
from config.entry_cooldown import maximum_duration
from test_orchestrator_json_api import make_input, make_symbol, bot_params_pair, compute
from live import reconciler


def enable_side(config, side):
    """Declare test entry permission through the source owner when prepared."""
    if not apply_bot_config_patch(config, {f"bot.{side}.enabled": True}):
        config["bot"].setdefault(side, {})["enabled"] = True


def fixed_cooldown_config():
    config = get_template_config()
    config["bot"]["global"]["entry_cooldown"] = {
        "base_duration_minutes": 24.1,
        "min_duration_minutes": 0.0,
        "max_duration_minutes": None,
        "weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 0.0},
    }
    return config


def adaptive_input(*, score=-0.75, exposure=0.0, base=0.0):
    bp = {
        "risk_entry_cooldown_minutes": base,
        "entry_cooldown_min_duration_minutes": 0.0,
        "entry_cooldown_max_duration_minutes": 30.0,
        "entry_cooldown_weights_minutes": {
            "exposure_ratio": exposure,
            "adverse_directionality": 20.0,
        },
        "rms_directionality_ema_span_minutes": 60.0,
    }
    inp = make_input(
        balance=1000.0,
        global_bp=bot_params_pair(long_overrides=bp),
        symbols=[make_symbol(0, bid=100.0, ask=100.0, long_bp=bp)],
    )
    inp["symbols"][0]["emas"]["m1"]["signed_rms_directionality"] = [[60.0, score]]
    inp["symbols"][0]["long"]["last_increase_fill_timestamp_ms"] = 60000
    inp["timestamp_ms"] = 60000 + 10 * 60000
    return inp


def entries(result):
    return [
        o for o in result["orders"] if o["pside"] == "long" and o["order_type"].startswith("entry_")
    ]


def test_zero_base_adverse_delay_expires_and_recomputes():
    import passivbot_rust as pbr

    inp = adaptive_input()
    assert json.loads(pbr.entry_cooldown_durations_json(json.dumps(inp)))["0:long"] == 15
    assert not entries(compute(pbr, inp))
    # Restart is a fresh input, with no hidden countdown state.
    replay = json.loads(json.dumps(inp))
    replay["timestamp_ms"] = 16 * 60000
    assert entries(compute(pbr, replay))
    # Improving conditions can also reopen the gate without elapsed-time changes.
    inp["symbols"][0]["emas"]["m1"]["signed_rms_directionality"] = [[60.0, 0.75]]
    assert entries(compute(pbr, inp))


def test_disabled_input_and_missing_enabled_input_are_distinct():
    import passivbot_rust as pbr

    inp = adaptive_input()
    inp["symbols"][0]["emas"]["m1"]["signed_rms_directionality"] = []
    inp["symbols"][0]["allow_missing_strategy_inputs"] = True
    out = compute(pbr, inp)
    assert not entries(out)
    assert json.loads(pbr.entry_cooldown_durations_json(json.dumps(inp)))["0:long"] is None
    inp["symbols"][0]["long"]["bot_params"]["entry_cooldown_weights_minutes"][
        "adverse_directionality"
    ] = 0
    assert entries(compute(pbr, inp))


def test_rms_real_replay_and_flat_tail():
    import passivbot_rust as pbr

    span = 12.5
    n = math.ceil(20 * span)
    rng = np.random.default_rng(71)
    closes = np.exp(np.cumsum(rng.normal(0.001, 0.003, n + 40)))

    def reference(xs):
        m = q = 0.0
        a = 2 / (span + 1)
        for r in np.diff(np.log(xs[-n - 1 :])):
            m += a * (r - m)
            q += a * (r * r - q)
        return m / math.sqrt(q) if q else 0.0

    assert pbr.calc_signed_rms_directionality(closes.tolist(), span) == pytest.approx(
        reference(closes), abs=2e-13
    )
    assert pbr.calc_signed_rms_directionality(
        closes[-n - 1 :].tolist(), span
    ) == pbr.calc_signed_rms_directionality(closes.tolist(), span)
    flat = np.r_[closes, np.full(20, closes[-1])]
    assert abs(pbr.calc_signed_rms_directionality(flat.tolist(), span)) < abs(reference(closes))
    with pytest.raises(ValueError):
        pbr.calc_signed_rms_directionality([1.0, float("nan")] * (n + 1), span)


def test_config_limits_zero_weights():
    cfg = prepare_config(fixed_cooldown_config(), verbose=False)
    ec = cfg["bot"]["long"]["entry_cooldown"]
    assert maximum_duration(ec) == 24.1
    ec["base_duration_minutes"] = 0
    ec["weights_minutes"]["exposure_ratio"] = 10
    with pytest.raises(ValueError, match="finite"):
        maximum_duration(ec)
    ec["max_duration_minutes"] = 30
    assert maximum_duration(ec) == 30


def test_adaptive_output_validator_checks_current_duration():
    import passivbot_rust as pbr

    inp = adaptive_input()
    raw = pbr.compute_ideal_orders_json(json.dumps(inp))
    actual_cooldowns = set()
    reconciler.parse_and_validate_rust_orchestrator_output(
        raw, {0: "BTC/USDT:USDT"}, inp, active_entry_cooldowns=actual_cooldowns
    )
    assert actual_cooldowns == {(0, "long")}

    unavailable = copy.deepcopy(inp)
    unavailable["symbols"][0]["emas"]["m1"]["signed_rms_directionality"] = []
    unavailable["symbols"][0]["allow_missing_strategy_inputs"] = True
    raw_unavailable = pbr.compute_ideal_orders_json(json.dumps(unavailable))
    actual_cooldowns.clear()
    reconciler.parse_and_validate_rust_orchestrator_output(
        raw_unavailable, {0: "BTC/USDT:USDT"}, unavailable,
        active_entry_cooldowns=actual_cooldowns,
    )
    assert actual_cooldowns == set()
    # An otherwise valid early entry is invalid under the submitted adverse score.
    relaxed = copy.deepcopy(inp)
    relaxed["symbols"][0]["emas"]["m1"]["signed_rms_directionality"] = [[60.0, 0.75]]
    out = compute(pbr, relaxed)
    from passivbot_exceptions import FatalBotException

    with pytest.raises(FatalBotException, match="cooldown"):
        reconciler.validate_rust_orchestrator_output(out, {0: "BTC/USDT:USDT"}, inp)


def test_rms_forager_prefers_lower_penalty_and_ignores_direction_sign():
    import passivbot_rust as pbr

    bp = {
        "n_positions": 1,
        "forager_score_weights": {
            "volume": 0.0,
            "log_range": 0.0,
            "ema_readiness": 0.0,
            "rms_directionality": 1.0,
        },
    }
    symbols = [make_symbol(i, bid=100.0, ask=100.0, long_bp=bp) for i in range(3)]
    for symbol, score in zip(symbols, [-0.8, 0.2, 0.9]):
        symbol["long"]["mode"] = None
        symbol["emas"]["m1"]["signed_rms_directionality"] = [[60.0, score]]
    inp = make_input(balance=1000.0, global_bp=bot_params_pair(long_overrides=bp), symbols=symbols)
    result = compute(pbr, inp)
    selection = next(s for s in result["diagnostics"]["forager_selections"] if s["pside"] == "long")
    assert selection["selected_symbol_indices"] == [1]
    reconciler.validate_rust_orchestrator_output(result, {i: str(i) for i in range(3)}, inp)


def _rms_source_fixture(get_candles, coarse_candles=None):
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager

    one_minute = get_candles

    async def get_candles(symbol, *args, **kwargs):
        # 1m mocks describe exact history only; coarse supplements are opt-in.
        timeframe = kwargs.get("timeframe")
        if timeframe in (None, "1m"):
            return await one_minute(symbol, *args, **kwargs)
        if coarse_candles is None:
            return np.empty(0, dtype=CANDLE_DTYPE)
        return await coarse_candles(symbol, *args, **kwargs)

    manager = CandlestickManager.__new__(CandlestickManager)
    manager._ema_cache = {}
    manager._ema_inputs = {}
    manager._now_ms = lambda: 0
    # Keep sparse mock input strict. Canonical-cache gap synthesis has its own tests.
    manager.provisional_internal_gap_tolerance_minutes = 0
    manager._get_known_gaps_enhanced = lambda symbol: []
    manager._ensure_symbol_index = lambda symbol, timeframe=None, *, tf=None: {}
    manager.get_candles = get_candles
    return manager


@pytest.mark.asyncio
@pytest.mark.parametrize("scoring_weight", [0.0, 1.0])
async def test_live_rms_uses_completed_contiguous_rows_and_replays(monkeypatch, scoring_weight):
    from live.rms_directionality import read_required
    from candlestick_manager import CANDLE_DTYPE

    span = 2.5
    n = math.ceil(20 * span) + 1
    rows = np.zeros(n, dtype=CANDLE_DTYPE)
    rows["ts"] = np.arange(n) * 60000
    rows["c"] = np.exp(np.arange(n) * 0.001)

    class CM:
        async def get_candles(self, *args, **kwargs):
            assert kwargs["standardize"] is False
            assert kwargs["allow_remote_fetch"] is False
            assert kwargs["end_ts"] in ((n - 1) * 60000, (n + 1) * 60000)
            return rows.copy()

    bot = SimpleNamespace(
        cm=_rms_source_fixture(CM().get_candles),
        is_forager_mode=lambda side: True,
        is_approved=lambda side, symbol: True,
        is_pside_enabled=lambda side: True,
        get_exchange_time=lambda: n * 60000 + 30000,
        bp=lambda side, key, symbol: {
            "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 1.0},
            "risk_entry_cooldown_minutes": 0.0, "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
        }[key],
        bot_value=lambda side, key: (
            {"rms_directionality": scoring_weight} if key == "forager_score_weights" else span
        ),
    )
    first, ranking, missing = await read_required(bot, ["BTC"], {"BTC"})
    assert not missing
    assert first["BTC"][span] > 0.99
    assert await read_required(bot, ["BTC"], {"BTC"}) == (first, ranking, missing)
    bot.get_exchange_time = lambda: (n + 2) * 60000 + 30000
    current, rank, missing = await read_required(bot, ["BTC"], {"BTC"}, {"BTC": 120000})
    assert current["BTC"] == {} and rank == ranking
    assert missing == {"BTC": {"current": [span], "forager": []}}
    bot.get_exchange_time = lambda: n * 60000 + 30000
    rows = rows[np.arange(n) != n // 2]
    bot.cm._invalidate_ema_cache("BTC", timeframe="1m")
    second, ranking, missing = await read_required(bot, ["BTC"], {"BTC"})
    # Without coarse history, the fresh post-gap run is replayed best-effort.
    assert not missing
    assert 0.99 < second["BTC"][span] <= 1.0
    quality = bot.cm.rms_input_quality("BTC", "current", span)
    assert quality["lookback_minutes"] == n - n // 2 - 1 < quality["ideal_lookback_minutes"]
    assert quality["synthetic_15m_minutes"] == quality["synthetic_1h_minutes"] == 0


def test_cooldown_cli_and_partial_override_keep_effective_weights():
    import argparse
    from config.overrides import parse_overrides
    from config_utils import add_config_arguments, update_config_with_args
    from passivbot import Passivbot
    from config.strategy import merge_runtime_bot_side

    cfg = get_template_config()
    parser = argparse.ArgumentParser()
    keys = add_config_arguments(parser, cfg, command="backtest", help_all=True, group_map={})
    args = parser.parse_args(
        [
            "--bot.long.entry_cooldown.max_duration_minutes",
            "30",
            "--bot.long.entry_cooldown.weights_minutes.exposure_ratio",
            "10",
            "--bot.long.entry_cooldown.weights_minutes.adverse_directionality",
            "20",
        ]
    )
    update_config_with_args(cfg, args, verbose=False, allowed_keys=keys)
    cfg["coin_overrides"] = {
        "BTC": {"bot": {"long": {"entry_cooldown": {"weights_minutes": {"exposure_ratio": 0.0}}}}}
    }
    cfg = parse_overrides(prepare_config(cfg, verbose=False), verbose=False)
    side = cfg["bot"]["long"]
    bot = SimpleNamespace(config=cfg, coin_overrides=cfg["coin_overrides"])
    bot.bot_value = lambda side, key: Passivbot.bot_value(bot, side, key)
    merged = Passivbot.config_get(bot, ["bot", "long", "entry_cooldown_weights_minutes"], "BTC")
    assert merged == {"exposure_ratio": 0.0, "adverse_directionality": 20.0}
    runtime = merge_runtime_bot_side(
        side, pside="long", override_side=cfg["coin_overrides"]["BTC"]["bot"]["long"]
    )
    assert runtime["entry_cooldown_weights_minutes"] == merged
    assert runtime["entry_cooldown_max_duration_minutes"] == 30.0


def test_zero_base_adaptive_fill_horizon_uses_ceiling():
    from passivbot import Passivbot

    cfg = fixed_cooldown_config()
    cfg["bot"]["global"]["universe"]["approved_coins"] = "all"
    cfg = prepare_config(cfg, verbose=False)
    enable_side(cfg, "long")
    ec = cfg["bot"]["long"]["entry_cooldown"]
    ec.update(base_duration_minutes=0.0, max_duration_minutes=45.0)
    ec["weights_minutes"]["adverse_directionality"] = 20.0
    cfg["bot"]["short"]["entry_cooldown"]["base_duration_minutes"] = 0.0
    bot = SimpleNamespace(config=cfg, coin_overrides={})
    bot.bot_value = lambda side, key: Passivbot.bot_value(bot, side, key)
    bot.is_pside_enabled = lambda side: Passivbot.is_pside_enabled(bot, side)
    bot.bp = lambda side, key, symbol=None: Passivbot.bot_value(bot, side, key)
    assert Passivbot._max_configured_entry_cooldown_minutes(bot) == 45.0
    assert Passivbot._entry_cooldown_enabled_pairs(bot, ["BTC"]) == {("BTC", "long")}


def test_optimizer_paths_and_warmup_follow_enabled_bounds():
    from optimization.config_adapter import get_optimization_key_paths
    from optimization.warmup import compute_optimizer_per_coin_warmup_minutes

    cfg = get_expanded_config_prototype()
    enable_side(cfg, "long")
    cfg["bot"]["long"]["entry_cooldown"]["max_duration_minutes"] = 90.0
    cfg["bot"]["long"]["forager"]["rms_directionality_ema_span_minutes"] = 60.0
    cfg['bot']["portfolio"]['warmup']['max_minutes'] = 1
    cfg["optimize"]["bounds"]["long"]["entry_cooldown"]["weights_minutes"] = {
        "adverse_directionality": [0.0, 20.0]
    }
    cfg["optimize"]["bounds"]["long"]["forager"]["rms_directionality_ema_span_minutes"] = [60.0, 240.5]
    cfg = prepare_config(cfg, verbose=False)
    paths = dict(get_optimization_key_paths(cfg))
    assert paths["bot.long.entry_cooldown.weights_minutes.adverse_directionality"] == (
        "bot",
        "long",
        "entry_cooldown",
        "weights_minutes",
        "adverse_directionality",
    )
    assert (
        compute_optimizer_per_coin_warmup_minutes(cfg)["__default__"] == math.ceil(20 * 240.5) + 1
    )


def test_duration_floor_ceiling_and_uncapped_exposure():
    import passivbot_rust as pbr

    inp = adaptive_input(exposure=10.0, base=5.0)
    side = inp["symbols"][0]["long"]
    side["position"] = {"size": 20.0, "price": 100.0}
    side["bot_params"]["wallet_exposure_limit_ratio"] = 1.0
    side["bot_params"]["entry_cooldown_max_duration_minutes"] = 100.0
    # WE=2, ratio=2, base 5 + adverse .75*20 + exposure 2*10 = 40.
    assert json.loads(pbr.entry_cooldown_durations_json(json.dumps(inp)))["0:long"] == 40.0
    side["bot_params"]["entry_cooldown_max_duration_minutes"] = 30.0
    assert json.loads(pbr.entry_cooldown_durations_json(json.dumps(inp)))["0:long"] == 30.0
    side["bot_params"]["entry_cooldown_min_duration_minutes"] = 12.0
    side["position"]["size"] = 0.0
    inp["symbols"][0]["emas"]["m1"]["signed_rms_directionality"] = [[60.0, 0.8]]
    assert json.loads(pbr.entry_cooldown_durations_json(json.dumps(inp)))["0:long"] == 12.0


def test_zero_exposure_allowance_saturates_ceiling():
    import passivbot_rust as pbr

    inp = adaptive_input(exposure=10.0)
    side = inp["symbols"][0]["long"]
    side["position"] = {"size": 20.0, "price": 100.0}
    side["bot_params"]["wallet_exposure_limit_ratio"] = 0.0
    side["runtime_budget"] = {
        "effective_wallet_exposure_limit_ratio": 0.0,
        "effective_n_positions": 1,
        "configured_wallet_exposure_limit_ratio": 0.0,
        "configured_n_positions": 1,
    }
    assert json.loads(pbr.entry_cooldown_durations_json(json.dumps(inp)))["0:long"] == 30.0


def test_optional_bounds_survive_export_without_changing_defaults():
    from config_utils import clean_config
    from config.optimize_bounds import flatten_optimize_bounds

    cfg = get_template_config()
    parsed = prepare_config(cfg, verbose=False)
    original = flatten_optimize_bounds(
        parsed["optimize"]["bounds"], strategy_kind=parsed['bot']["portfolio"]['strategy_kind']
    )
    for side in ("long", "short"):
        forager = parsed["bot"][side]["forager"]
        cooldown = parsed["bot"][side]["entry_cooldown"]
        weight = forager["score_weights"]["rms_directionality"]
        span = forager["rms_directionality_ema_span_minutes"]
        assert original[f"{side}_forager_score_weights_rms_directionality"] == [weight, weight]
        assert original[f"{side}_rms_directionality_ema_span_minutes"] == [span, span]
        for modifier, value in cooldown["weights_minutes"].items():
            assert original[f"{side}_entry_cooldown_weights_minutes_{modifier}"] == [value, value]
        for field in ("min_duration_minutes", "max_duration_minutes"):
            assert original[f"{side}_entry_cooldown_{field}"] == [cooldown[field], cooldown[field]]
    cfg["optimize"]["bounds"]["long"] = {
        "forager": {
            "score_weights": dict.fromkeys(forager["score_weights"], [0.0, 1.0]),
            "rms_directionality_ema_span_minutes": [20.0, 80.5],
        }
    }
    cfg = clean_config(prepare_config(cfg, verbose=False))
    bounds = flatten_optimize_bounds(
        cfg["optimize"]["bounds"], strategy_kind=cfg['bot']["portfolio"]['strategy_kind']
    )
    assert bounds["long_forager_score_weights_rms_directionality"] == [0.0, 1.0]
    assert bounds["long_rms_directionality_ema_span_minutes"] == [20.0, 80.5]


def test_forager_can_rank_carried_score_while_current_cooldown_is_unavailable():
    import passivbot_rust as pbr

    inp = adaptive_input()
    symbol = inp["symbols"][0]
    symbol["emas"]["m1"]["signed_rms_directionality"] = []
    symbol["forager_m1"] = copy.deepcopy(symbol["emas"]["m1"])
    symbol["forager_m1"]["signed_rms_directionality"] = [[60.0, 0.3]]
    symbol["rms_directionality_unavailable"] = {"current": [60.0]}
    result = compute(pbr, inp)
    assert not entries(result)
    # Ranking observations must never satisfy a current cooldown input.
    assert json.loads(pbr.entry_cooldown_durations_json(json.dumps(inp)))["0:long"] is None


@pytest.mark.parametrize("ranking_required", [False, True])
@pytest.mark.parametrize("metadata_history", [3, 1201])
@pytest.mark.parametrize("span", [1.0, 60.0])
def test_cpu_score_only_rms_warmup_blocks_only_required_ranking(ranking_required, metadata_history, span):
    from backtest import run_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    if ranking_required:
        set_side_universe_sources(cfg, 'approved_coins', {
            side: ["LONGCOIN", "SHORTCOIN"] for side in ("long", "short")
        })
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    baseline, _, _ = run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)
    assert len(baseline) > 0
    for side in ("long", "short"):
        cfg["bot"][side]["forager"]["score_weights"]["rms_directionality"] = 1.0
        cfg["bot"][side]["forager"]["rms_directionality_ema_span_minutes"] = span
    for coin in ("LONGCOIN", "SHORTCOIN"):
        markets[coin]["warmup_minutes"] = metadata_history
        markets[coin]["warmup_minutes_source"] = "history"
    fills, _, _ = run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)
    if ranking_required and span == 60.0:
        assert len(fills) == 0
    elif ranking_required:
        assert len(fills) > 0
        assert min(int(row[0]) for row in fills) >= math.ceil(20 * span)
    else:
        assert fills.tolist() == baseline.tolist()


def test_cpu_adverse_cooldown_still_waits_for_full_rms_history():
    from backtest import run_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    for side in ("long", "short"):
        cfg["bot"][side]["entry_cooldown"]["weights_minutes"]["adverse_directionality"] = 1.0
        cfg["bot"][side]["entry_cooldown"]["max_duration_minutes"] = 60.0
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    fills, _, _ = run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)
    assert len(fills) == 0


@pytest.mark.parametrize("side,score", [("long", -0.6), ("short", 0.6)])
def test_adverse_sign_and_missing_indicator_keep_independent_closes(side, score):
    import passivbot_rust as pbr

    inp = adaptive_input(score=score)
    symbol = inp["symbols"][0]
    if side == "short":
        inp["global"]["global_bot_params"]["short"] = copy.deepcopy(
            inp["global"]["global_bot_params"]["long"]
        )
        symbol["short"]["bot_params"] = copy.deepcopy(symbol["long"]["bot_params"])
        symbol["short"]["last_increase_fill_timestamp_ms"] = 60000
    symbol[side]["position"] = {"size": 1.0 if side == "long" else -1.0, "price": 100.0}
    assert json.loads(pbr.entry_cooldown_durations_json(json.dumps(inp)))[f"0:{side}"] == 12.0
    symbol["emas"]["m1"]["signed_rms_directionality"] = []
    symbol["allow_missing_strategy_inputs"] = True
    result = compute(pbr, inp)
    assert not any(
        o["pside"] == side and o["order_type"].startswith("entry_") for o in result["orders"]
    )
    assert any(
        o["pside"] == side and o["order_type"].startswith("close_") for o in result["orders"]
    )


def test_invalid_submitted_adaptive_inputs_are_fatal():
    import passivbot_rust as pbr
    from passivbot_exceptions import FatalBotException

    inp = adaptive_input()
    out = compute(pbr, inp)
    inp["symbols"][0]["long"]["bot_params"]["entry_cooldown_max_duration_minutes"] = None
    with pytest.raises(FatalBotException, match="entry cooldown inputs"):
        reconciler.validate_rust_orchestrator_output(out, {0: "BTC"}, inp)


@pytest.mark.parametrize("pending_span,score,raises", [(60.0, None, False), (30.0, None, True), (60.0, 1.5, True)])
def test_cpu_rms_warmup_exclusion_is_span_specific_and_never_masks_invalid_scores(pending_span, score, raises):
    import passivbot_rust as pbr

    bp = {"n_positions": 1, "forager_score_weights": {
        "volume": 0.0, "log_range": 0.0, "ema_readiness": 0.0, "rms_directionality": 1.0,
    }}
    symbols = [make_symbol(i, bid=100.0, ask=100.0, long_bp=bp) for i in range(2)]
    for symbol in symbols:
        symbol["long"]["mode"] = None
        symbol["rms_directionality_warmup_spans"] = [pending_span]
        symbol["emas"]["m1"]["signed_rms_directionality"] = [] if score is None else [[60.0, score]]
    inp = make_input(balance=1000.0, global_bp=bot_params_pair(long_overrides=bp), symbols=symbols)
    if raises:
        with pytest.raises(ValueError):
            compute(pbr, inp)
    else:
        result = compute(pbr, inp)
        selection = next(s for s in result["diagnostics"]["forager_selections"] if s["pside"] == "long")
        assert selection["ranking_required"]
        assert selection["selected_symbol_indices"] == []
        assert selection["eligible_count"] == 0
        assert [item["reason"] for item in selection["excluded_candidates"]] == ["rms_warmup"] * 2
        assert result["diagnostics"]["warnings"]
        # Once only one candidate is considered, no score is consumed.
        inp["symbols"].pop()
        result = compute(pbr, inp)
        selection = next(s for s in result["diagnostics"]["forager_selections"] if s["pside"] == "long")
        assert not selection["ranking_required"]
        assert selection["selected_symbol_indices"] == [0]


@pytest.mark.parametrize("pending_span,score,raises", [(60.0, None, False), (30.0, None, True), (60.0, 1.5, True)])
@pytest.mark.parametrize("side", ["long", "short"])
def test_adverse_warmup_marker_is_scoped_and_keeps_closes(side, pending_span, score, raises):
    import passivbot_rust as pbr

    inp = adaptive_input()
    symbol = inp["symbols"][0]
    if side == "short":
        inp["global"]["global_bot_params"]["short"] = copy.deepcopy(inp["global"]["global_bot_params"]["long"])
        symbol["short"]["bot_params"] = copy.deepcopy(symbol["long"]["bot_params"])
        symbol["long"]["bot_params"]["entry_cooldown_weights_minutes"]["adverse_directionality"] = 0.0
    symbol[side]["position"] = {"size": 1.0 if side == "long" else -1.0, "price": 100.0}
    symbol["emas"]["m1"]["signed_rms_directionality"] = [] if score is None else [[60.0, score]]
    symbol["rms_directionality_warmup_spans"] = [pending_span]
    if raises:
        with pytest.raises(ValueError):
            compute(pbr, inp)
    else:
        result = compute(pbr, inp)
        assert not any(o["pside"] == side and o["order_type"].startswith("entry_") for o in result["orders"])
        assert any(o["pside"] == side and o["order_type"].startswith("close_") for o in result["orders"])
        assert result["diagnostics"]["warnings"]
        # The marker expires; missing required inputs are strict again.
        symbol["rms_directionality_warmup_spans"] = []
        with pytest.raises(ValueError):
            compute(pbr, inp)


@pytest.mark.parametrize("bad_close", [0.0, -1.0])
@pytest.mark.parametrize("consumer", ["forager", "adverse_cooldown"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("bad_row", [0, 25])
def test_cpu_rms_rejects_nonpositive_close_with_normal_backtest_error(bad_close, consumer, side, bad_row):
    from backtest import run_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    cfg["bot"][side]["forager"]["rms_directionality_ema_span_minutes"] = 1.0
    if consumer == "forager":
        cfg['bot'][side]['universe']['approved_coins'] = ["LONGCOIN", "SHORTCOIN"]
        cfg["bot"][side]["forager"]["score_weights"]["rms_directionality"] = 1.0
    else:
        cfg["bot"][side]["entry_cooldown"].update(
            max_duration_minutes=60.0,
            weights_minutes={"exposure_ratio": 0.0, "adverse_directionality": 10.0},
        )
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    coin_index, coin = (0, "LONGCOIN") if side == "long" else (1, "SHORTCOIN")
    hlcvs[bad_row, coin_index, 2] = bad_close
    with pytest.raises(ValueError, match=f"RMS requires positive closes: coin {coin} index {coin_index} candle {bad_row}"):
        run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)
    # Unavailable history outside the declared listing range is not consumed.
    markets[coin]["first_valid_index"] = bad_row + 1
    run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)


@pytest.mark.asyncio
@pytest.mark.parametrize("active_side", [None, "long", "short"])
async def test_live_rms_skips_dormant_side_spans(active_side):
    from live.rms_directionality import read_required
    from candlestick_manager import CANDLE_DTYPE

    calls = []
    async def candles(*args, **kwargs):
        calls.append(kwargs)
        # The disabled side's 100000-minute span must not enlarge this request.
        assert kwargs["end_ts"] - kwargs["start_ts"] == 20 * 60000
        rows = np.zeros(21, dtype=CANDLE_DTYPE)
        rows["ts"] = np.arange(21) * 60000
        rows["c"] = 100.0
        return rows

    bot = SimpleNamespace(
        cm=_rms_source_fixture(candles),
        get_exchange_time=lambda: 21 * 60000 + 30000,
        is_forager_mode=lambda side: True,
        is_approved=lambda side, symbol: True,
        is_pside_enabled=lambda side: side == active_side,
        bp=lambda side, key, symbol: {
            "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 10.0},
            "risk_entry_cooldown_minutes": 0.0, "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
        }[key],
        bot_value=lambda side, key: (
            {"rms_directionality": 1.0} if key == "forager_score_weights"
            else (1.0 if side == active_side else 100000.0)
        ),
    )
    result, ranking, missing = await read_required(bot, ["BTC"], {"BTC"})
    expected = {"BTC": {1.0: 0.0} if active_side else {}}
    assert result == ranking == expected
    assert not missing
    assert len(calls) == (1 if active_side else 0)


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("gate", ["max_positions", "total_wallet_exposure_limit_ratio"])
@pytest.mark.parametrize("interval", [1, 5])
@pytest.mark.parametrize("consumer", ["forager", "adverse_cooldown"])
def test_cpu_dormant_rms_matches_disabled_policy(side, gate, interval, consumer):
    from backtest import run_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    cfg["bot"][side]["risk"][gate] = 0
    cfg["bot"][side]["risk"]["total_wallet_exposure_limit_ratio"] = 0.0
    apply_bot_config_patch(cfg, {f"optimize.bounds.{side}.risk.{gate}": [0, 0]})
    cfg["backtest"]["candle_interval_minutes"] = interval
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    timestamps = timestamps[0] + np.arange(len(timestamps)) * interval * 60000
    baseline = run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)
    cfg["bot"][side]["forager"]["rms_directionality_ema_span_minutes"] = 100000.0
    if consumer == "forager":
        cfg["bot"][side]["forager"]["score_weights"]["rms_directionality"] = 1.0
    else:
        cfg["bot"][side]["entry_cooldown"].update(
            max_duration_minutes=60.0,
            weights_minutes={"exposure_ratio": 0.0, "adverse_directionality": 10.0},
        )
    result = run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)
    assert len(result[0]) > 0
    np.testing.assert_array_equal(result[0], baseline[0])
    np.testing.assert_array_equal(result[1], baseline[1])
    assert result[2] == baseline[2]


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("interval", [1, 5])
@pytest.mark.parametrize("consumer", ["forager", "adverse_cooldown"])
def test_cpu_entry_ineligible_rms_policy_is_inert(side, interval, consumer):
    from config_utils import clean_config
    from backtest import build_backtest_payload, execute_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True)
    cfg["backtest"]["candle_interval_minutes"] = interval
    # Keep the side globally enabled, but exclude every loaded coin on that side.
    cfg['bot'][side]['universe']['approved_coins'] = ["UNLOADEDCOIN"]
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    payload = build_backtest_payload(hlcvs, markets, cfg, "binance", btc, timestamps)
    assert all(not pair[side]["entry_eligible"] for pair in payload.bot_params_list)
    baseline = execute_backtest(payload, cfg)
    # Load a normal user config before dataset selection finalizes eligibility.
    cfg["bot"][side]["forager"]["rms_directionality_ema_span_minutes"] = 100000.0
    if consumer == "forager":
        cfg["bot"][side]["forager"]["score_weights"]["rms_directionality"] = 1.0
    else:
        cfg["bot"][side]["entry_cooldown"]["max_duration_minutes"] = 60.0
        cfg["bot"][side]["entry_cooldown"]["weights_minutes"]["adverse_directionality"] = 10.0
    cfg = prepare_config(clean_config(cfg), verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    payload = build_backtest_payload(hlcvs, markets, cfg, "binance", btc, timestamps)
    assert all(not pair[side]["entry_eligible"] for pair in payload.bot_params_list)
    result = execute_backtest(payload, cfg)
    assert len(result[0]) > 0
    np.testing.assert_array_equal(result[0], baseline[0])
    np.testing.assert_array_equal(result[1], baseline[1])
    assert result[2] == baseline[2]
    if interval == 5:
        for pair in payload.bot_params_list:
            pair[side]["entry_eligible"] = True
        with pytest.raises(ValueError, match="RMS directionality requires.*one-minute"):
            execute_backtest(payload, cfg)


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("override", [False, True])
def test_disabled_side_cooldown_does_not_extend_fill_coverage(side, override):
    from passivbot import Passivbot

    bot = Passivbot.__new__(Passivbot)
    cfg = fixed_cooldown_config()
    cfg["bot"]["global"]["universe"]["approved_coins"] = "all"
    bot.config = prepare_config(cfg, verbose=False)
    enable_side(bot.config, "long")
    enable_side(bot.config, "short")
    other = "short" if side == "long" else "long"
    for pside in (side, other):
        bot.config["bot"][pside]["entry_cooldown"]["base_duration_minutes"] = 0.0
        bot.config["bot"][pside]["risk"].update(max_positions=1, total_wallet_exposure_limit_ratio=0.0)
    bot.config["bot"][other]["risk"]["total_wallet_exposure_limit_ratio"] = 1.0
    bot.config["bot"][other]["entry_cooldown"]["base_duration_minutes"] = 5.0
    dormant = bot.config["bot"][side]["entry_cooldown"]
    dormant["max_duration_minutes"] = 7 * 24 * 60
    dormant["weights_minutes"]["exposure_ratio"] = 10.0
    bot.coin_overrides = {}
    bot.is_approved = lambda pside, symbol: True
    if override:
        bot.coin_overrides = {
            "BTC": {"bot": {side: {"entry_cooldown": {"max_duration_minutes": 14 * 24 * 60}}}}
        }
    from config.runtime_compile import compile_runtime_config
    bot.config = compile_runtime_config(bot.config, runtime="live")
    bot._equity_hard_stop_enabled = lambda: False
    bot._live_risk_uses_authoritative_pnl = lambda: False
    now = 30 * 24 * 60 * 60000
    assert bot._max_configured_entry_cooldown_minutes() == 5.0
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (True, now - 6 * 60000)
    # With both sides disabled there is no cooldown-only history requirement.
    bot.config["bot"][other]["risk"]["total_wallet_exposure_limit_ratio"] = 0.0
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (False, None)
    # Reactivation restores the configured side/coin horizon.
    bot.config["bot"][side]["risk"]["total_wallet_exposure_limit_ratio"] = 1.0
    expected = (14 if override else 7) * 24 * 60
    assert bot._max_configured_entry_cooldown_minutes() == expected
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (True, now - (expected + 1) * 60000)


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("span", [1.0, 1.01, 2.25])
def test_adverse_rms_activates_at_first_complete_return_window(side, span):
    import passivbot_rust as pbr
    from backtest import run_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs
    from warmup_utils import compute_backtest_warmup_minutes, compute_per_coin_warmup_minutes

    cfg = _ema_anchor_config(True, include_dataset=False)
    cfg["bot"][side]["forager"]["rms_directionality_ema_span_minutes"] = span
    # The fixture is already parsed, so update its visible fixed history bound
    # alongside the bot span to exercise this exact return window.
    apply_bot_config_patch(cfg, {f"optimize.bounds.{side}.forager.rms_directionality_ema_span_minutes": [span, span]})
    cfg["bot"][side]["entry_cooldown"].update(
        base_duration_minutes=0.0, max_duration_minutes=60.0,
        weights_minutes={"exposure_ratio": 0.0, "adverse_directionality": 1.0},
    )
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    n_returns = math.ceil(20 * span)
    # History is a close count; activation is the elapsed offset from the first close.
    assert compute_backtest_warmup_minutes(cfg) == n_returns + 1
    assert compute_per_coin_warmup_minutes(cfg)["__default__"] == n_returns + 1
    assert compute_backtest_warmup_minutes(cfg, for_trade_activation=True) == n_returns
    assert compute_per_coin_warmup_minutes(cfg, for_trade_activation=True)["__default__"] == n_returns
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    first = 3
    for coin in ("LONGCOIN", "SHORTCOIN"):
        markets[coin]["first_valid_index"] = first
        markets[coin]["warmup_minutes"] = n_returns + 1
        markets[coin]["warmup_minutes_source"] = "history"
    coin_index, coin = (0, "LONGCOIN") if side == "long" else (1, "SHORTCOIN")
    closes = hlcvs[first:first + n_returns + 1, coin_index, 2].tolist()
    with pytest.raises(ValueError, match="incomplete RMS directionality warmup"):
        pbr.calc_signed_rms_directionality(closes[:-1], span)
    assert pbr.calc_signed_rms_directionality(closes, span) == 0.0
    fills, _, _, payload = run_backtest(
        hlcvs, markets, cfg, "binance", btc, timestamps, return_payload=True,
    )
    assert payload.backtest_params["trade_start_indices"][coin_index] < first + n_returns
    entries = [row for row in fills if str(row[2]) == coin and str(row[13]).startswith("entry_")]
    # Orders planned with the first complete window fill on the next candle.
    assert min(int(row[0]) for row in entries) == first + n_returns + 1


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("span", [1.0, 60.0])
@pytest.mark.parametrize("target", ["LONGCOIN", "SHORTCOIN"])
def test_adverse_rms_warmup_does_not_delay_other_sides_or_coins(side, span, target):
    from backtest import run_backtest
    from config.overrides import parse_overrides
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    coins = ["LONGCOIN", "SHORTCOIN"]
    cfg = _ema_anchor_config(True, include_dataset=False)
    set_side_universe_sources(cfg, 'approved_coins', {s: coins[:] for s in ("long", "short")})
    cfg["backtest"]["dynamic_wel_by_tradability"] = False
    for s in ("long", "short"):
        cfg["bot"][s]["risk"]["max_positions"] = 2
        cfg["bot"][s]["forager"]["rms_directionality_ema_span_minutes"] = span
        cfg["bot"][s]["entry_cooldown"]["base_duration_minutes"] = 0.0
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": coins}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    baseline, _, _ = run_backtest(hlcvs, copy.deepcopy(markets), cfg, "binance", btc, timestamps)
    cfg["coin_overrides"] = {target: {"bot": {side: {"entry_cooldown": {
        "max_duration_minutes": 60.0,
        "weights_minutes": {"adverse_directionality": 1.0},
    }}}}}
    cfg = parse_overrides(cfg, verbose=False)
    # Cached history represents the long RMS window, not universal trade readiness.
    for coin in coins:
        markets[coin]["warmup_minutes"] = math.ceil(20 * span) + 1
        markets[coin]["warmup_minutes_source"] = "history"
    fills, _, _, payload = run_backtest(
        hlcvs, markets, cfg, "binance", btc, timestamps, return_payload=True,
    )
    assert payload.backtest_params["global_warmup_bars"] == 10
    assert payload.backtest_params["trade_start_indices"] == [10, 10]

    def entry_times(rows, coin, pside):
        return [int(row[0]) for row in rows
                if str(row[2]) == coin and str(row[13]).startswith("entry_") and pside in str(row[13])]

    for coin in coins:
        for s in ("long", "short"):
            times = entry_times(fills, coin, s)
            if (coin, s) == (target, side):
                if span == 60.0:
                    assert not times
                else:
                    assert min(times) == 21  # First full window plans a next-candle fill.
            else:
                assert times and min(times) == min(entry_times(baseline, coin, s))
                assert min(times) < math.ceil(20 * span)


def test_adverse_warmup_marker_does_not_hide_other_missing_emas():
    import passivbot_rust as pbr

    inp = adaptive_input()
    symbol = inp["symbols"][0]
    symbol["rms_directionality_warmup_spans"] = [60.0]
    symbol["emas"]["m1"]["signed_rms_directionality"] = []
    symbol["emas"]["m1"]["close"] = []
    with pytest.raises(ValueError, match="MissingEma"):
        compute(pbr, inp)


@pytest.mark.parametrize("side", ["long", "short"])
def test_zero_non_rms_budget_does_not_restore_automatic_shared_delay(side):
    from backtest import run_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    cfg['bot']["portfolio"]['warmup']['activation_span_fraction'] = 0.0
    # This legacy span would impose a shared delay beyond the entire test.
    cfg["bot"][side]["forager"]["volume_ema_span_minutes"] = 5000.0
    cfg["bot"][side]["forager"]["rms_directionality_ema_span_minutes"] = 1.0
    cfg["bot"][side]["entry_cooldown"].update(
        base_duration_minutes=0.0, max_duration_minutes=60.0,
        weights_minutes={"exposure_ratio": 0.0, "adverse_directionality": 1.0},
    )
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    for coin in ("LONGCOIN", "SHORTCOIN"):
        markets[coin]["warmup_minutes"] = 21
        markets[coin]["warmup_minutes_source"] = "history"
    fills, _, _, payload = run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps, return_payload=True)
    assert payload.backtest_params["global_warmup_bars"] == 1
    first_entries = {
        s: min(int(row[0]) for row in fills if str(row[13]).startswith("entry_") and s in str(row[13]))
        for s in ("long", "short")
    }
    assert first_entries[side] == 21
    assert first_entries["short" if side == "long" else "long"] < 20


def test_exhausted_derived_warmup_rejects_an_empty_evaluation_window():
    from backtest import run_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    cfg['bot']["portfolio"]['warmup']['activation_span_fraction'] = 0.0
    cfg["bot"]["long"]["forager"]["volume_ema_span_minutes"] = 5000.0
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    # This legacy zero budget derives more warmup than the short fixture has.
    # It must fail rather than fabricate an empty run's analysis. The positive
    # window no-ranking cases below independently preserve trading equality.
    for weight in (0.0, 1.0):
        cfg["bot"]["long"]["forager"]["score_weights"]["rms_directionality"] = weight
        with pytest.raises(ValueError, match="no positive evaluated interval"):
            run_backtest(hlcvs, copy.deepcopy(markets), cfg, "binance", btc, timestamps)


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("interval", [1, 5])
@pytest.mark.parametrize("universe,slots,dynamic", [(1, 1, False), (1, 1, True), (2, 2, False)])
def test_cpu_unused_forager_rms_preserves_aggregated_candle_results(side, interval, universe, slots, dynamic):
    from backtest import run_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    cfg["backtest"].update(candle_interval_minutes=interval, dynamic_wel_by_tradability=dynamic)
    cfg["bot"][side]["risk"]["max_positions"] = slots
    if universe == 2:
        cfg['bot'][side]['universe']['approved_coins'] = ["LONGCOIN", "SHORTCOIN"]
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    timestamps = timestamps[0] + np.arange(len(timestamps)) * interval * 60000
    baseline = run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)
    cfg["bot"][side]["forager"]["score_weights"]["rms_directionality"] = 1.0
    cfg["bot"][side]["forager"]["rms_directionality_ema_span_minutes"] = 100000.0
    actual = run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)
    assert len(actual[0]) > 0
    np.testing.assert_array_equal(actual[0], baseline[0])
    np.testing.assert_array_equal(actual[1], baseline[1])
    assert actual[2] == baseline[2]
    if interval > 1:
        # The same no-ranking universe still needs 1m data for adverse cooldown.
        cfg["bot"][side]["entry_cooldown"]["max_duration_minutes"] = 60.0
        cfg["bot"][side]["entry_cooldown"]["weights_minutes"]["adverse_directionality"] = 10.0
        with pytest.raises(ValueError, match="RMS directionality requires.*one-minute"):
            run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("missing_idx", [0, 1])
@pytest.mark.parametrize("marker", ["warmup", "live"])
def test_mixed_rms_readiness_excludes_only_the_incomplete_candidate(side, missing_idx, marker):
    import passivbot_rust as pbr

    bp = {"n_positions": 1, "total_wallet_exposure_limit_ratio": 1.0, "forager_score_weights": {
        "volume": 0.0, "log_range": 0.0, "ema_readiness": 0.0, "rms_directionality": 1.0,
    }}
    symbols = [make_symbol(i, bid=100.0, ask=100.0, **{f"{side}_bp": bp}) for i in range(2)]
    for i, symbol in enumerate(symbols):
        symbol[side]["mode"] = None
        symbol["emas"]["m1"]["signed_rms_directionality"] = [[60.0, 0.8]] if i != missing_idx else []
    missing = symbols[missing_idx]
    if marker == "warmup":
        missing["rms_directionality_warmup_spans"] = [60.0]
    else:
        missing["rms_directionality_unavailable"] = {"forager": [60.0]}
    inp = make_input(balance=1000.0, global_bp=bot_params_pair(**{f"{side}_overrides": bp}), symbols=symbols)
    result = compute(pbr, inp)
    selection = next(s for s in result["diagnostics"]["forager_selections"] if s["pside"] == side)
    assert selection["ranking_required"]
    assert selection["candidate_count"] == 2
    assert selection["eligible_count"] == 1
    assert selection["selected_symbol_indices"] == [1 - missing_idx]
    assert selection["top_scores"] == []
    assert selection["excluded_candidates"] == [{
        "symbol_idx": missing_idx,
        "feature": "rms_directionality",
        "reason": "rms_warmup" if marker == "warmup" else "missing_rms",
    }]
    missing["emas"]["m1"]["signed_rms_directionality"] = [[60.0, 0.0]]
    result = compute(pbr, inp)
    selection = next(s for s in result["diagnostics"]["forager_selections"] if s["pside"] == side)
    assert selection["selected_symbol_indices"] == [missing_idx]
    # Invalid ready data remains fatal even alongside an explicitly missing score.
    missing["emas"]["m1"]["signed_rms_directionality"] = []
    symbols[1-missing_idx]["emas"]["m1"]["signed_rms_directionality"] = [[60.0, 1.5]]
    with pytest.raises(ValueError):
        compute(pbr, inp)


@pytest.mark.parametrize("side", ["long", "short"])
def test_cpu_staggered_listing_ranks_mature_candidates_during_rms_warmup(side):
    from backtest import build_backtest_payload, execute_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    cfg['bot'][side]['universe']['approved_coins'] = ["LONGCOIN", "SHORTCOIN"]
    cfg["bot"][side]["forager"].update(rms_directionality_ema_span_minutes=1.0)
    cfg["bot"][side]["forager"]["score_weights"]["rms_directionality"] = 1.0
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    markets["SHORTCOIN"]["first_valid_index"] = 10
    payload = build_backtest_payload(hlcvs, markets, cfg, "binance", btc, timestamps)
    # Both coins join the compared universe together, after one has enough
    # history and while the later listing is still building its RMS window.
    payload.backtest_params["trade_start_indices"] = [20, 20]
    fills, _, _ = execute_backtest(payload, cfg)
    entries = [
        (int(row[0]), row[2])
        for row in fills
        if str(row[13]).startswith("entry_") and side in str(row[13])
    ]
    assert entries and min(entries) == (21, "LONGCOIN")


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("base,floor,ceiling", [(0.0, 0.0, 0.0), (0.0, 5.0, 5.0), (10.0, 0.0, 5.0)])
def test_constant_cooldown_does_not_require_directional_inputs(side, base, floor, ceiling):
    import passivbot_rust as pbr
    inp = adaptive_input(base=base, exposure=10.0)
    symbol = inp["symbols"][0]
    if side == "short":
        symbol["short"]["bot_params"] = copy.deepcopy(symbol["long"]["bot_params"])
    bp = symbol[side]["bot_params"]
    bp["entry_cooldown_min_duration_minutes"] = floor
    bp["entry_cooldown_max_duration_minutes"] = ceiling
    symbol["emas"]["m1"]["signed_rms_directionality"] = []
    # Inspect just this policy; the opposite side has no active modifier.
    symbol["short" if side == "long" else "long"]["bot_params"]["entry_cooldown_weights_minutes"] = {
        "exposure_ratio": 0.0, "adverse_directionality": 0.0,
    }
    durations = json.loads(pbr.entry_cooldown_durations_json(json.dumps(inp)))
    assert durations[f"0:{side}"] == ceiling
    compute(pbr, inp)


@pytest.mark.parametrize("marker", [{"current": [60.0]}, {"current": [30.0]}, {"forager": [60.0]}])
def test_live_rms_unavailability_is_consumer_and_span_specific(marker):
    import passivbot_rust as pbr
    inp = adaptive_input()
    symbol = inp["symbols"][0]
    symbol["emas"]["m1"]["signed_rms_directionality"] = []
    symbol["rms_directionality_unavailable"] = marker
    if marker != {"current": [60.0]}:
        with pytest.raises(ValueError, match="MissingEma"):
            compute(pbr, inp)
        return
    symbol["long"]["position"] = {"size": 1.0, "price": 100.0}
    result = compute(pbr, inp)
    assert not entries(result)
    assert any(o["order_type"].startswith("close_") for o in result["orders"])
    symbol["emas"]["m1"]["close"] = []
    with pytest.raises(ValueError, match="MissingEma"):
        compute(pbr, inp)


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("interval", [1, 5])
@pytest.mark.parametrize("base,floor,ceiling", [(0, 0, 0), (0, 5, 5), (10, 0, 5)])
def test_constant_clamp_cpu_needs_no_rms_history(side, interval, base, floor, ceiling):
    from backtest import run_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs
    from warmup_utils import compute_backtest_warmup_minutes

    cfg = _ema_anchor_config(True, include_dataset=False)
    cfg["backtest"]["candle_interval_minutes"] = interval
    cfg["bot"][side]["entry_cooldown"].update(
        base_duration_minutes=base, min_duration_minutes=floor, max_duration_minutes=ceiling,
    )
    cfg["bot"][side]["forager"]["rms_directionality_ema_span_minutes"] = 100000.0
    apply_bot_config_patch(cfg, {
        f"optimize.bounds.{side}.entry_cooldown.base_duration_minutes": [base, base],
        f"optimize.bounds.{side}.entry_cooldown.min_duration_minutes": [floor, floor],
    })
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    baseline = run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)
    warmup = compute_backtest_warmup_minutes(cfg)
    cfg["bot"][side]["entry_cooldown"]["weights_minutes"] = {
        "adverse_directionality": 20.0, "exposure_ratio": 10.0,
    }
    assert compute_backtest_warmup_minutes(cfg) == warmup
    actual = run_backtest(hlcvs, markets, cfg, "binance", btc, timestamps)
    np.testing.assert_array_equal(actual[0], baseline[0])
    np.testing.assert_array_equal(actual[1], baseline[1])
    assert actual[2] == baseline[2]


@pytest.mark.asyncio
@pytest.mark.parametrize("base,floor,ceiling", [(0, 0, 0), (0, 5, 5), (10, 0, 5)])
async def test_live_constant_clamp_skips_rms_fetch(base, floor, ceiling):
    from live.rms_directionality import read_required
    async def candles(*args, **kwargs):
        pytest.fail("constant cooldown must not request RMS candles")
    params = {
        "entry_cooldown_weights_minutes": {"adverse_directionality": 20.0},
        "risk_entry_cooldown_minutes": base,
        "entry_cooldown_min_duration_minutes": floor,
        "entry_cooldown_max_duration_minutes": ceiling,
    }
    bot = SimpleNamespace(
        cm=_rms_source_fixture(candles), get_exchange_time=lambda: 60000,
        is_approved=lambda side, symbol: True,
        is_pside_enabled=lambda side: True, bp=lambda side,key,symbol: params[key],
        bot_value=lambda side,key: {"rms_directionality": 0.0} if key=="forager_score_weights" else 60.0,
    )
    assert await read_required(bot, ["BTC"], set()) == ({"BTC": {}}, {"BTC": {}}, {})


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("metadata", [[], [0, 0]])
def test_direct_rust_zero_warmup_keeps_automatic_non_rms_budget(side, metadata):
    from backtest import build_backtest_payload, execute_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    for pside in ("long", "short"):
        cfg["bot"][pside]["forager"].update(volume_ema_span_minutes=30.0, rms_directionality_ema_span_minutes=1.0)
        cfg["bot"][pside]["strategy"]["ema_anchor"]["offset_log_range_ema_span_1h_candles"] = 0.1
        cfg["bot"][pside]["entry_cooldown"].update(base_duration_minutes=0.0, max_duration_minutes=60.0)
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    payload = build_backtest_payload(hlcvs, markets, cfg, "binance", btc, timestamps)
    # Direct Rust callers use zero to request automatic EMA warmup, even when
    # Python normally provides an explicitly calculated activation budget.
    payload.backtest_params["global_warmup_bars"] = 0
    payload.backtest_params["warmup_minutes"] = metadata
    payload.backtest_params["trade_start_indices"] = metadata
    baseline = execute_backtest(payload, cfg)
    for pair in payload.bot_params_list:
        pair[side]["entry_cooldown_weights_minutes"]["adverse_directionality"] = 10.0
    actual = execute_backtest(payload, cfg)
    assert len(actual[0]) > 0
    assert min(int(row[0]) for row in actual[0]) == 32
    np.testing.assert_array_equal(actual[0], baseline[0])
    np.testing.assert_array_equal(actual[1], baseline[1])
    assert actual[2] == baseline[2]


@pytest.mark.parametrize("source,expected", [("activation", 1000), (None, 1000), ("history", 10)])
@pytest.mark.parametrize("consumer", ["forager", "adverse_cooldown"])
def test_rms_history_never_erases_stamped_or_untyped_activation(source, expected, consumer):
    from backtest import build_backtest_payload
    from optimization.warmup import stamp_warmup_metadata
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    cfg["bot"]["long"]["forager"]["rms_directionality_ema_span_minutes"] = 60.0
    if consumer == "forager":
        cfg["bot"]["long"]["forager"]["score_weights"]["rms_directionality"] = 1.0
    else:
        cfg["bot"]["long"]["entry_cooldown"].update(max_duration_minutes=60.0)
        cfg["bot"]["long"]["entry_cooldown"]["weights_minutes"]["adverse_directionality"] = 10.0
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": ["LONGCOIN", "SHORTCOIN"]}
    h, markets, b, timestamps = _synthetic_inputs()
    hlcvs = np.tile(h, (25, 1, 1))
    btc = np.full(len(hlcvs), b[0])
    timestamps = timestamps[0] + np.arange(len(hlcvs)) * 60000
    for coin in ("LONGCOIN", "SHORTCOIN"):
        markets[coin]["last_valid_index"] = len(hlcvs)-1
    stamp_warmup_metadata(markets, ["LONGCOIN", "SHORTCOIN"], {"__default__": 1000})
    for coin in ("LONGCOIN", "SHORTCOIN"):
        if source is None:
            del markets[coin]["warmup_minutes_source"]
        elif source == "history":
            markets[coin].update(warmup_minutes_source="history", warmup_minutes=1201)
    payload = build_backtest_payload(hlcvs, markets, cfg, "binance", btc, timestamps)
    assert payload.backtest_params["warmup_minutes"] == [expected, expected]
    assert payload.backtest_params["trade_start_indices"] == [expected, expected]


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("marker", ["live", "warmup", "unmarked"])
@pytest.mark.parametrize("missing_idx", [1, 2])
def test_low_volume_candidates_are_also_checked_for_rms_eligibility(side, marker, missing_idx):
    import passivbot_rust as pbr

    bp = {"n_positions": 1, "total_wallet_exposure_limit_ratio": 1.0,
          "forager_volume_ema_span_minutes": 10.0,
          "rms_directionality_ema_span_minutes": 60.0,
          "forager_score_weights": {
              "volume": 0.0, "log_range": 0.0, "ema_readiness": 0.0, "rms_directionality": 1.0}}
    symbols = [make_symbol(i, bid=100.0, ask=100.0, **{f"{side}_bp": bp}) for i in range(3)]
    for i, symbol in enumerate(symbols):
        symbol[side]["mode"] = None
        symbol["emas"]["m1"]["volume"] = [[10.0, 1.0 if i == 2 else 100.0]]
        symbol["emas"]["m1"]["signed_rms_directionality"] = [[60.0, 0.9 if i == 0 else 0.1]]
    symbols[missing_idx]["emas"]["m1"]["signed_rms_directionality"] = []
    if marker == "live":
        symbols[missing_idx]["rms_directionality_unavailable"] = {"forager": [60.0]}
    elif marker == "warmup":
        symbols[missing_idx]["rms_directionality_warmup_spans"] = [60.0]
    inp = make_input(balance=1000, global_bp=bot_params_pair(**{f"{side}_overrides": bp}), symbols=symbols)
    if marker == "unmarked":
        with pytest.raises(ValueError, match="MissingEma"):
            compute(pbr, inp)
        return
    out = compute(pbr, inp)
    selection = next(s for s in out["diagnostics"]["forager_selections"] if s["pside"] == side)
    assert selection["selected_symbol_indices"] == [3 - missing_idx]
    assert selection["eligible_count"] == 2
    assert [item["symbol_idx"] for item in selection["excluded_candidates"]] == [missing_idx]
    # Low volume does not remove a candidate. A restored score is immediately
    # rankable, and malformed observations still fail before selecting a winner.
    symbols[missing_idx]["emas"]["m1"]["signed_rms_directionality"] = [[60.0, 0.0]]
    ready = compute(pbr, inp)
    assert next(s for s in ready["diagnostics"]["forager_selections"] if s["pside"] == side)["selected_symbol_indices"] == [missing_idx]
    symbols[0]["emas"]["m1"]["signed_rms_directionality"] = [[60.0, 1.5]]
    with pytest.raises(ValueError, match="signed_rms_directionality"):
        compute(pbr, inp)


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("score_weight", [0.0, 1.0])
def test_late_validity_end_rejects_held_valuation_before_optional_rms_ranking(side, score_weight):
    from backtest import build_backtest_payload, execute_backtest
    from test_backtest_directional_eligibility import _ema_anchor_config, _synthetic_inputs

    cfg = _ema_anchor_config(True, include_dataset=False)
    coins = ["LONGCOIN", "SHORTCOIN", "THIRDCOIN"]
    set_side_universe_sources(cfg, 'approved_coins', {"long": [], "short": []})
    cfg['bot'][side]['universe']['approved_coins'] = coins
    cfg["bot"][side]["risk"]["max_positions"] = 3
    cfg["bot"][side]["forager"].update(rms_directionality_ema_span_minutes=1.0,
        score_weights={"volume": 0.0, "log_range": 0.0, "ema_readiness": 0.0, "rms_directionality": score_weight})
    cfg["backtest"].update(dynamic_wel_by_tradability=False, candle_interval_minutes=1)
    cfg = prepare_config(cfg, verbose=False)
    cfg["backtest"]["coins"] = {"binance": coins}
    hlcvs, markets, btc, timestamps = _synthetic_inputs()
    hlcvs = np.concatenate([hlcvs, hlcvs[:, 1:2].copy()], axis=1)
    markets["THIRDCOIN"] = copy.deepcopy(markets["SHORTCOIN"])
    # The first coin fills early, then moves adversely and stays held through its
    # late validity end. Two candidates would compete if planning could proceed.
    held_price = 80.0 if side == "long" else 120.0
    hlcvs[12:, 0, :3] = [held_price + 0.01, held_price - 0.01, held_price]
    payload = build_backtest_payload(hlcvs, markets, cfg, "binance", btc, timestamps)
    payload.backtest_params["trade_start_indices"] = [10, 31, 31]
    # Keep actual candles beyond the tradable range for held-position valuation.
    payload.backtest_params["last_valid_indices"] = [30, 59, 59]
    assert all(pair[side]["entry_eligible"] for pair in payload.bot_params_list)
    assert all(pair[side]["n_positions"] == 3 for pair in payload.bot_params_list)
    assert all(pair[side]["forager_score_weights"]["rms_directionality"] == score_weight
               for pair in payload.bot_params_list)
    # An out-of-range held position cannot be valued, even when finite prices
    # exist outside its declared valid range. This guard precedes ranking and
    # must remain fatal with both disabled and enabled RMS scoring.
    with pytest.raises(ValueError, match="missing held-position valuation candle: coin LONGCOIN index 0 candle 31"):
        execute_backtest(payload, cfg)


@pytest.mark.parametrize("side", ["long", "short"])
def test_unapproved_override_cooldown_does_not_extend_fill_coverage(side):
    from passivbot import Passivbot
    from config.runtime_compile import compile_runtime_config

    bot = Passivbot.__new__(Passivbot)
    cfg = fixed_cooldown_config()
    cfg["bot"]["global"]["universe"]["approved_coins"] = "all"
    cfg = prepare_config(cfg, verbose=False)
    enable_side(cfg, side)
    for pside in ("long", "short"):
        cfg["bot"][pside]["risk"].update(max_positions=1, total_wallet_exposure_limit_ratio=float(pside == side))
        cfg["bot"][pside]["entry_cooldown"]["base_duration_minutes"] = 5.0
    bot.config = compile_runtime_config(cfg, runtime="live")
    bot.coin_overrides = {"BTC": {"bot": {side: {"entry_cooldown": {
        "max_duration_minutes": 14400.0,
        "weights_minutes": {"exposure_ratio": 10.0},
    }}}}}
    approved = set()
    bot.is_approved = lambda pside, symbol: (pside, symbol) in approved
    bot._equity_hard_stop_enabled = lambda: False
    bot._live_risk_uses_authoritative_pnl = lambda: False
    now = 30 * 24 * 60 * 60000
    assert bot._max_configured_entry_cooldown_minutes() == 5.0
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (True, now - 6 * 60000)
    approved.add((side, "BTC"))
    assert bot._max_configured_entry_cooldown_minutes() == 14400.0
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (True, now - 14401 * 60000)
    approved.clear()
    assert bot._max_configured_entry_cooldown_minutes() == 5.0
    # A removed held coin still permits DCA under auto graceful-stop. Include its
    # override even on a cold restart before the per-cycle mode map is available.
    bot.config["bot"][side]["universe"]["approved_coins"] = ["ETH"]
    bot.approved_coins_minus_ignored_coins = {side: {"ETH"}}
    approved.add((side, "ETH"))
    bot.positions = {"BTC": {side: {"size": 1.0 if side == "long" else -1.0}}}
    assert bot._max_configured_entry_cooldown_minutes() == 14400.0
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (True, now - 14401 * 60000)
    # Closing the unapproved position releases the extra history requirement.
    bot.positions["BTC"][side]["size"] = 0.0
    assert bot._max_configured_entry_cooldown_minutes() == 5.0


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("age_minutes", [0, 1, 2])
async def test_rms_load_rollover_rechecks_all_symbols_and_recovers(side, age_minutes):
    from live.rms_directionality import read_required
    from candlestick_manager import CANDLE_DTYPE

    now = 30 * 60000 + 59999
    roll = True
    calls = []

    async def candles(symbol, **kwargs):
        nonlocal now
        calls.append(kwargs["end_ts"])
        rows = np.zeros(21, dtype=CANDLE_DTYPE)
        rows["ts"] = kwargs["end_ts"] - np.arange(20, -1, -1) * 60000
        rows["c"] = np.exp(np.arange(21) * 0.001)
        if roll:
            now += 60000
        return rows

    bot = SimpleNamespace(
        cm=_rms_source_fixture(candles),
        get_exchange_time=lambda: now,
        is_approved=lambda side, symbol: True,
        is_pside_enabled=lambda pside: pside == side,
        is_forager_mode=lambda pside: True,
        bot_value=lambda pside, key: {"rms_directionality": 1.0} if key == "forager_score_weights" else 1.0,
        bp=lambda pside, key, symbol: {
            "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 1.0},
            "risk_entry_cooldown_minutes": 0.0, "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
        }[key],
    )
    symbols = ["BTC", "ETH"]
    ages = dict.fromkeys(symbols, age_minutes * 60000)
    current, ranking, missing = await read_required(bot, symbols, set(), ages)
    assert len(set(calls)) == 1
    assert current == {symbol: {} for symbol in symbols}
    for symbol in symbols:
        assert bool(ranking[symbol]) == (age_minutes == 2)
        assert missing[symbol] == {"current": [1.0], "forager": [] if age_minutes == 2 else [1.0]}
    roll = False
    current, ranking, missing = await read_required(bot, symbols, set(), ages)
    assert not missing
    assert current == ranking
    assert all(current[symbol][1.0] > 0.99 for symbol in symbols)


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
async def test_live_rms_replay_cache_reuses_repairs_and_recovers(tmp_path, monkeypatch, side):
    from live.rms_directionality import read_required
    from candlestick_manager import CandlestickManager, CANDLE_DTYPE
    import passivbot_rust as pbr

    cm = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path))
    now = 100 * 60000 + 30000
    span = 2.5
    enabled = True
    rows = np.zeros(51, dtype=CANDLE_DTYPE)
    rows["ts"] = (np.arange(51) + 49) * 60000
    rows["c"] = np.exp(np.arange(51) * 0.001)
    for field in ("o", "h", "l"):
        rows[field] = rows["c"]
    rows["bv"] = 1.0
    cm._persist_batch("BTC", rows, skip_memory_retention=True)
    fetches, replays = [], []
    missing = False

    async def candles(symbol, **kwargs):
        fetches.append(symbol)
        return np.empty(0, dtype=CANDLE_DTYPE) if missing else cm._cache[symbol].copy()

    original = pbr.calc_signed_rms_directionality

    def replay(closes, requested_span):
        replays.append(requested_span)
        return original(closes, requested_span)

    monkeypatch.setattr(cm, "get_candles", candles)
    monkeypatch.setattr(pbr, "calc_signed_rms_directionality", replay)
    bot = SimpleNamespace(
        cm=cm, get_exchange_time=lambda: now,
        is_approved=lambda side, symbol: True,
        is_pside_enabled=lambda pside: pside == side and enabled,
        is_forager_mode=lambda pside: True,
        bot_value=lambda pside, key: {"rms_directionality": 1.0} if key == "forager_score_weights" else span,
        bp=lambda pside, key, symbol: {
            "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 1.0},
            "risk_entry_cooldown_minutes": 0.0, "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
        }[key],
    )
    first = await read_required(bot, ["BTC"], set())
    for _ in range(10):
        assert await read_required(bot, ["BTC"], {"BTC"}) == first
    assert len(fetches) == len(replays) == 1
    # Real canonical ingestion invalidates the cached value at the same cutoff.
    repaired = rows[-1:].copy()
    for field in ("o", "h", "l", "c"):
        repaired[field] *= 0.9
    cm._persist_batch("BTC", repaired, skip_memory_retention=True)
    changed = await read_required(bot, ["BTC"], set())
    assert changed != first
    assert len(fetches) == len(replays) == 2
    # Losing cache is restart-equivalent, including the repaired candle.
    cm._ema_cache.clear()
    assert await read_required(bot, ["BTC"], set()) == changed
    assert len(replays) == 3
    # Gap invalidation and failed reads never acquire a reusable neutral value.
    cm._invalidate_ema_cache("BTC", timeframe="1m")
    missing = True
    for _ in range(2):
        current, ranking, unavailable = await read_required(bot, ["BTC"], set())
        assert current == ranking == {"BTC": {}}
        assert unavailable == {"BTC": {"current": [span], "forager": [span]}}
    assert len(fetches) == 5 and len(replays) == 3
    missing = False
    assert await read_required(bot, ["BTC"], set()) == changed
    # A new cutoff is never served by the previous minute's cache.
    now += 60000
    current, ranking, unavailable = await read_required(bot, ["BTC"], set())
    assert current == ranking == {"BTC": {}}
    assert unavailable
    appended = repaired.copy()
    appended["ts"] += 60000
    cm._persist_batch("BTC", appended, skip_memory_retention=True)
    assert not (await read_required(bot, ["BTC"], set()))[2]
    # Config/universe changes bound the namespace; unrelated EMA cache survives.
    cm._ema_cache["BTC"][("close", 3.0, "60000")] = (1.0, 0, 0)
    span = 1.0
    assert not (await read_required(bot, ["BTC"], set()))[2]
    assert [key[1] for key in cm._ema_cache["BTC"] if key[0] == "signed_rms_directionality"] == [1.0]
    enabled = False
    assert await read_required(bot, ["BTC"], set()) == ({"BTC": {}}, {"BTC": {}}, {})
    assert list(cm._ema_cache["BTC"]) == [("close", 3.0, "60000")]
    enabled = True
    await read_required(bot, ["BTC"], set())
    await read_required(bot, [], set())
    assert list(cm._ema_cache["BTC"]) == [("close", 3.0, "60000")]


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("modifier", ["exposure_ratio", "adverse_directionality"])
def test_coin_zero_modifier_shadows_positive_fixed_runtime_pin(side, modifier):
    from config.overrides import parse_overrides

    cfg = fixed_cooldown_config()
    cfg["bot"][side]["entry_cooldown"] = {"max_duration_minutes": 60.0}
    path = f"bot.{side}.entry_cooldown.weights_minutes.{modifier}"
    cfg["optimize"]["fixed_runtime_overrides"] = {path: 10.0}
    cfg["optimize"]["bounds"][side] = {
        "entry_cooldown": {"weights_minutes": {modifier: [0.0, 10.0]}},
    }
    cfg = prepare_config(cfg, verbose=False)
    cfg["coin_overrides"] = {"BTC": {"bot": {side: {"entry_cooldown": {
        "max_duration_minutes": None, "weights_minutes": {modifier: 0.0},
    }}}}}
    parsed = parse_overrides(cfg, verbose=False)
    assert parsed["optimize"]["fixed_runtime_overrides"][path] == 10.0
    assert parsed["coin_overrides"]["BTC"]["bot"][side]["entry_cooldown"]["max_duration_minutes"] is None
    cfg["coin_overrides"]["BTC"]["bot"][side]["entry_cooldown"]["weights_minutes"][modifier] = 1.0
    with pytest.raises(ValueError, match="ceiling|finite|max_duration"):
        parse_overrides(cfg, verbose=False)


@pytest.mark.asyncio
async def test_stale_rms_ranking_cache_keeps_actual_age_and_refresh_policy():
    from live.rms_directionality import read_required
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager

    rows = np.zeros(21, dtype=CANDLE_DTYPE)
    rows["ts"] = np.arange(21) * 60000
    rows["c"] = np.exp(np.arange(21) * .001)
    calls = 0
    now = 22 * 60000 + 30000

    async def candles(*args, **kwargs):
        nonlocal calls
        calls += 1
        return rows.copy()

    cm = _rms_source_fixture(candles)
    bot = SimpleNamespace(
        cm=cm, get_exchange_time=lambda: now,
        is_approved=lambda side, symbol: True,
        is_pside_enabled=lambda side: side == "long", is_forager_mode=lambda side: True,
        bot_value=lambda side, key: {"rms_directionality": 1.0} if key == "forager_score_weights" else 1.0,
        bp=lambda side, key, symbol: {
            "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 1.0},
            "risk_entry_cooldown_minutes": 0.0, "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
        }[key],
    )
    first = await read_required(bot, ["BTC"], {"BTC"}, {"BTC": 120000})
    assert first[0] == {"BTC": {}} and first[1]["BTC"][1.0] > .99
    assert first[2] == {"BTC": {"current": [1.0], "forager": []}}
    for _ in range(10):
        assert await read_required(bot, ["BTC"], {"BTC"}, {"BTC": 120000}) == first
    # A cached ranking value never suppresses a missing current-window read.
    assert calls == 11
    # Remote-enabled consumers still get a chance to refresh their stale history.
    assert await read_required(bot, ["BTC"], set(), {"BTC": 120000}) == first
    assert calls == 12
    CandlestickManager._invalidate_ema_cache(cm, "BTC", timeframe="1m")
    rows["c"][-1] *= .9
    changed = await read_required(bot, ["BTC"], {"BTC"}, {"BTC": 120000})
    assert changed != first and calls == 13
    now += 60000
    assert await read_required(bot, ["BTC"], {"BTC"}, {"BTC": 120000}) == changed
    assert calls == 14
    # Both elapsed time and a tightened age budget reject the cached observation.
    assert (await read_required(bot, ["BTC"], {"BTC"}, {"BTC": 60000}))[1] == {"BTC": {}}
    now += 60000
    assert (await read_required(bot, ["BTC"], {"BTC"}, {"BTC": 120000}))[1] == {"BTC": {}}
    rows["ts"] += 3 * 60000
    recovered = await read_required(bot, ["BTC"], {"BTC"}, {"BTC": 120000})
    assert recovered[0] == recovered[1] and not recovered[2]


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("consumer", ["forager", "adverse"])
def test_direct_rust_orders_enforce_supported_rms_span(side, consumer):
    import passivbot_rust as pbr

    bp = {"rms_directionality_ema_span_minutes": 100000.0, "n_positions": 1,
          "entry_cooldown_max_duration_minutes": 60.0,
          "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": float(consumer == "adverse")}}
    if consumer == "forager":
        bp["forager_score_weights"] = {"volume": 0.0, "log_range": 0.0, "ema_readiness": 0.0, "rms_directionality": 1.0}
    inp = make_input(balance=1000.0, global_bp=bot_params_pair(**{f"{side}_overrides": bp}),
                     symbols=[make_symbol(i, bid=100.0, ask=100.0, **{f"{side}_bp": bp}) for i in range(2)])
    for symbol in inp["symbols"]:
        symbol["emas"]["m1"]["signed_rms_directionality"] = [[100000.0, 0.5]]
    compute(pbr, inp)
    inp["global"]["global_bot_params"][side]["rms_directionality_ema_span_minutes"] = 100000.01
    for symbol in inp["symbols"]:
        symbol[side]["bot_params"]["rms_directionality_ema_span_minutes"] = 100000.01
        symbol["emas"]["m1"]["signed_rms_directionality"] = [[100000.01, 0.5]]
    with pytest.raises(ValueError, match="RMS directionality span.*100000"):
        compute(pbr, inp)


@pytest.mark.parametrize("side", ["long", "short"])
def test_explicit_live_universe_uses_effective_coin_cooldowns(side):
    from passivbot import Passivbot
    from config.runtime_compile import compile_runtime_config

    bot = Passivbot.__new__(Passivbot)
    cfg = prepare_config(fixed_cooldown_config(), verbose=False)
    enable_side(cfg, side)
    for pside in ("long", "short"):
        cfg["bot"][pside]["risk"].update(max_positions=1, total_wallet_exposure_limit_ratio=float(pside == side))
    set_side_universe_sources(cfg, 'approved_coins', {pside: ["BTC", "ETH"] for pside in ("long", "short")})
    cfg.pop("_coins_sources", None)
    cfg["bot"][side]["entry_cooldown"].update(
        base_duration_minutes=0.0, max_duration_minutes=14400.0,
        weights_minutes={"exposure_ratio": 10.0, "adverse_directionality": 0.0},
    )
    bot.config = compile_runtime_config(cfg, runtime="live")
    bot.approved_coins_minus_ignored_coins = {side: {"BTC", "ETH"}}
    bot.is_approved = lambda pside, symbol: symbol in bot.approved_coins_minus_ignored_coins.get(pside, set())
    bot._equity_hard_stop_enabled = lambda: False
    bot._live_risk_uses_authoritative_pnl = lambda: False
    bot.coin_overrides = {coin: {"bot": {side: {"entry_cooldown": {
        "max_duration_minutes": None, "weights_minutes": {"exposure_ratio": 0.0},
    }}}} for coin in ("BTC", "ETH")}
    now = 30 * 24 * 60 * 60000
    assert bot._max_configured_entry_cooldown_minutes() == 0.0
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (False, None)
    # An inheriting approved symbol restores the global adaptive horizon.
    bot.approved_coins_minus_ignored_coins[side].add("XRP")
    assert bot._max_configured_entry_cooldown_minutes() == 14400.0
    bot.approved_coins_minus_ignored_coins[side].remove("XRP")
    # A partial override still inherits its unspecified modifier.
    bot.coin_overrides["BTC"]["bot"][side]["entry_cooldown"] = {"max_duration_minutes": 60.0}
    assert bot._max_configured_entry_cooldown_minutes() == 60.0
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (True, now - 61 * 60000)
    # All and unresolved sources remain conservative even with a resolved current set.
    bot.config["bot"][side]["universe"]["approved_coins"] = "all"
    assert bot._max_configured_entry_cooldown_minutes() == 14400.0
    bot.config["bot"][side]["universe"]["approved_coins"] = ["all"]
    assert bot._max_configured_entry_cooldown_minutes() == 14400.0
    bot.config["bot"][side]["universe"]["approved_coins"] = ["BTC", "ETH"]
    bot.approved_coins_minus_ignored_coins = {}
    assert bot._max_configured_entry_cooldown_minutes() == 14400.0


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("source_kind", ["live", "original"])
@pytest.mark.parametrize("selection_resolved", [False, True])
def test_explicit_empty_side_only_requires_held_position_cooldowns(
    side, source_kind, selection_resolved
):
    from passivbot import Passivbot
    from config.runtime_compile import compile_runtime_config

    other = "short" if side == "long" else "long"
    bot = Passivbot.__new__(Passivbot)
    cfg = prepare_config(fixed_cooldown_config(), verbose=False)
    enable_side(cfg, "long")
    enable_side(cfg, "short")
    for pside in ("long", "short"):
        cfg["bot"][pside]["risk"].update(max_positions=1, total_wallet_exposure_limit_ratio=1.0)
        cfg["bot"][pside]["entry_cooldown"]["base_duration_minutes"] = (
            14400.0 if pside == side else 5.0
        )
    set_side_universe_sources(cfg, 'approved_coins', {side: [], other: ["ETH"]})
    cfg.pop("_coins_sources", None)
    bot.config = compile_runtime_config(cfg, runtime="live")
    if source_kind == "original":
        bot.config["_coins_sources"] = {"approved_coins": {side: [], other: ["ETH"]}}
    else:
        bot.config.pop("_coins_sources", None)
    bot.approved_coins_minus_ignored_coins = {other: {"ETH"}}
    if selection_resolved:
        bot.approved_coins_minus_ignored_coins[side] = set()
    bot.is_approved = lambda pside, symbol: symbol in bot.approved_coins_minus_ignored_coins.get(pside, set())
    bot._equity_hard_stop_enabled = lambda: False
    bot._live_risk_uses_authoritative_pnl = lambda: False
    bot.coin_overrides = {"BTC": {"bot": {side: {"entry_cooldown": {
        "base_duration_minutes": 60.0,
    }}}}}
    bot.positions = {}
    now = 30 * 24 * 60 * 60000
    assert bot._max_configured_entry_cooldown_minutes() == 5.0
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (True, now - 6 * 60000)
    # Empty approval never drops history consumed by held graceful-stop positions.
    bot.positions = {"BTC": {side: {"size": 1.0 if side == "long" else -1.0}}}
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (True, now - 61 * 60000)
    bot.positions = {"XRP": {side: {"size": 1.0 if side == "long" else -1.0}}}
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (True, now - 14401 * 60000)
    bot.positions = {}
    # Nonempty unresolved selection still retains its conservative default horizon.
    # Provenance, when present, cannot override this public policy edit.
    bot.config["bot"][side]["universe"]["approved_coins"] = ["BTC"]
    assert bot._required_fill_history_start_ms(now, pnl_start_ms=None) == (True, now - 14401 * 60000)


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
async def test_live_adverse_rms_respects_side_approval_and_transitions(side):
    from live.rms_directionality import read_required, adverse_enabled
    from candlestick_manager import CANDLE_DTYPE

    other = "short" if side == "long" else "long"
    spans = {side: 1.0, other: 100000.0}
    approved = {side: {"BTC"}, other: {"ETH"}}
    scoring = {"long": 0.0, "short": 0.0}
    requests = []
    rows = np.zeros(21, dtype=CANDLE_DTYPE)
    rows["ts"] = np.arange(21) * 60000
    rows["c"] = np.exp(np.arange(21) * .001)

    async def candles(symbol, **kwargs):
        requests.append((symbol, kwargs["start_ts"]))
        return rows.copy()

    bot = SimpleNamespace(
        cm=_rms_source_fixture(candles),
        get_exchange_time=lambda: 21 * 60000 + 30000,
        is_pside_enabled=lambda s: True, is_forager_mode=lambda s: True,
        is_approved=lambda s, symbol: symbol in approved[s],
        bot_value=lambda s, key: {"rms_directionality": scoring[s]} if key == "forager_score_weights" else spans[s],
        bp=lambda s, key, symbol: {
            "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 1.0},
            "risk_entry_cooldown_minutes": 0.0, "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
        }[key],
    )
    assert adverse_enabled(bot, side, "BTC")
    assert not adverse_enabled(bot, other, "BTC")
    current, _, missing = await read_required(bot, ["BTC"], set())
    assert requests == [("BTC", 0)] and not missing
    assert current["BTC"][1.0] > .99
    approved[other].add("BTC")
    current, _, missing = await read_required(bot, ["BTC"], set())
    assert requests[-1][1] == (20 - 2000000) * 60000
    # Far shorter history than the ideal lookback is still replayed best-effort.
    assert not missing and 100000.0 in current["BTC"]
    assert bot.cm.rms_input_quality("BTC", "current", 100000.0)["lookback_minutes"] == 21
    approved[other].remove("BTC")
    # Independent Forager demand must still retain the otherwise ineligible span.
    scoring[other] = 1.0
    current, ranking, missing = await read_required(bot, ["BTC"], set())
    assert not missing
    assert 100000.0 not in current["BTC"] and 100000.0 in ranking["BTC"]


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("available", [False, True])
async def test_unapproved_held_graceful_stop_keeps_adverse_inputs_and_closes(side, available):
    import passivbot_rust as pbr
    from live.rms_directionality import read_required
    from candlestick_manager import CANDLE_DTYPE

    rows = np.zeros(21 if available else 0, dtype=CANDLE_DTYPE)
    rows["ts"] = np.arange(len(rows)) * 60000
    rows["c"] = 100.0
    async def candles(*args, **kwargs):
        return rows.copy()
    bp = {"n_positions": 1, "total_wallet_exposure_limit_ratio": 1.0,
          "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 10.0},
          "risk_entry_cooldown_minutes": 0.0, "entry_cooldown_min_duration_minutes": 0.0,
          "entry_cooldown_max_duration_minutes": 30.0, "rms_directionality_ema_span_minutes": 1.0}
    position = {"size": 1.0 if side == "long" else -1.0, "price": 100.0}
    bot = SimpleNamespace(
        cm=_rms_source_fixture(candles), get_exchange_time=lambda: 21 * 60000,
        positions={"BTC": {side: position}}, PB_modes={side: {"BTC": "graceful_stop"}},
        is_approved=lambda s, symbol: False, is_pside_enabled=lambda s: s == side,
        is_forager_mode=lambda s: False,
        bot_value=lambda s, key: {"rms_directionality": 0.0} if key == "forager_score_weights" else bp[key],
        bp=lambda s, key, symbol: bp[key],
    )
    current, _, missing = await read_required(bot, ["BTC"], set())
    assert current["BTC"] == ({1.0: 0.0} if available else {})
    assert missing == ({} if available else {"BTC": {"current": [1.0], "forager": []}})
    symbol = make_symbol(0, bid=100.0, ask=100.0, **{f"{side}_bp": bp})
    symbol[side].update(mode="graceful_stop", position=position)
    symbol["emas"]["m1"]["signed_rms_directionality"] = sorted(current["BTC"].items())
    symbol["rms_directionality_unavailable"] = missing.get("BTC", {})
    inp = make_input(balance=1000, global_bp=bot_params_pair(**{f"{side}_overrides": bp}), symbols=[symbol])
    result = compute(pbr, inp)
    assert any(o["pside"] == side and o["order_type"].startswith("close_") for o in result["orders"])
    # A missing score must defer only this entry consumer, never fail the batch.
    if not available:
        assert not any(o["pside"] == side and o["order_type"].startswith("entry_") for o in result["orders"])
    # The skipped held entry branch is surfaced instead of staying silent.
    from live import held_entry_availability

    events = []
    observer = SimpleNamespace(
        _emit_live_event=lambda event_type, **kwargs: events.append((event_type, kwargs))
    )
    suppressed = held_entry_availability.observe(observer, result, inp, {0: "BTC"}, now=0.0)
    assert suppressed == (set() if available else {("BTC", side)})
    assert [kwargs["data"]["rms_current_unavailable_spans"] for _, kwargs in events] == (
        [] if available else [[1.0]]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("long_span", [1.0, 2.5])
@pytest.mark.parametrize("age_minutes", [29, 30, 31])
@pytest.mark.parametrize("rollover", [False, True])
async def test_live_rms_uses_latest_complete_pre_gap_window(long_span, age_minutes, rollover):
    import passivbot_rust as pbr
    from live.rms_directionality import read_required
    from candlestick_manager import CANDLE_DTYPE

    # The larger span is complete only before the gap; the smaller one is current.
    minutes = np.r_[np.arange(51), np.arange(52, 81)]
    rows = np.zeros(len(minutes), dtype=CANDLE_DTYPE)
    rows["ts"] = minutes * 60000
    rows["c"] = np.exp(minutes * .001)
    now = 81 * 60000
    calls = 0
    async def candles(*args, **kwargs):
        nonlocal now, calls
        calls += 1
        if rollover:
            now += 60000
        return rows.copy()
    spans = {"long": long_span, "short": 3.5 - long_span}
    bot = SimpleNamespace(
        cm=_rms_source_fixture(candles),
        get_exchange_time=lambda: now,
        is_pside_enabled=lambda side: True, is_forager_mode=lambda side: True,
        is_approved=lambda side, symbol: True,
        bot_value=lambda side, key: {"rms_directionality": 1.0} if key == "forager_score_weights" else spans[side],
        bp=lambda side, key, symbol: {
            "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 1.0},
            "risk_entry_cooldown_minutes": 0.0, "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
        }[key],
    )
    from candlestick_manager import _rms_directionality_score

    result, rank, missing = await read_required(bot, ["BTC"], {"BTC"}, {"BTC": age_minutes * 60000})
    # A single minute rollover keeps current-scope values, while Forager scope
    # checks strictly against final_end so age never exceeds forager_max_age_ms.
    assert set(result["BTC"]) == {1.0, 2.5}
    forager_pre_gap_expired = rollover and age_minutes == 30
    if forager_pre_gap_expired:
        assert set(rank["BTC"]) == {1.0}
        assert missing == {"BTC": {"current": [], "forager": [2.5]}}
    else:
        assert set(rank["BTC"]) == {1.0, 2.5}
        assert missing == {}
    post_gap = rows["c"][51:].tolist()
    best_effort = _rms_directionality_score(post_gap, 2.5, 51)
    # The larger span's current window replays the fresh post-gap run best-effort.
    assert result["BTC"][2.5] == best_effort
    assert bot.cm.rms_input_quality("BTC", "current", 2.5) == {
        "exact_1m_minutes": 29, "synthetic_15m_minutes": 0, "synthetic_1h_minutes": 0,
        "bridged_minutes": 0, "lookback_minutes": 29, "ideal_lookback_minutes": 51,
    }
    if age_minutes >= 30:
        if not forager_pre_gap_expired:
            # A complete older exact window still wins within the ranking age.
            assert rank["BTC"][2.5] == pbr.calc_signed_rms_directionality(rows["c"][:51].tolist(), 2.5)
        assert bot.cm._ema_cache["BTC"][("signed_rms_directionality", 2.5, "60000")][1] == 50 * 60000
        assert bot.cm.rms_input_quality("BTC", "forager", 2.5) is None
    else:
        assert rank["BTC"][2.5] == best_effort
    assert bot.cm._ema_cache["BTC"][("signed_rms_directionality", 1.0, "60000")][1] == 80 * 60000
    if not rollover and age_minutes >= 30:
        assert await read_required(bot, ["BTC"], {"BTC"}, {"BTC": age_minutes * 60000}) == (result, rank, missing)
        assert calls == 1
        # A rollover keeps current-scope values, while Forager enforces its final age cap.
        clock = iter([81 * 60000, 82 * 60000])
        bot.get_exchange_time = lambda: next(clock)
        cached_rollover = await read_required(bot, ["BTC"], {"BTC"}, {"BTC": age_minutes * 60000})
        if age_minutes == 30:
            assert cached_rollover == (
                result,
                {"BTC": {1.0: rank["BTC"][1.0]}},
                {"BTC": {"current": [], "forager": [2.5]}},
            )
        else:
            assert cached_rollover == (result, rank, missing)
        assert calls == 1
        bot.get_exchange_time = lambda: now
        # Losing the memo reconstructs exactly the same bounded-age observation.
        bot.cm._ema_cache.clear()
        assert await read_required(bot, ["BTC"], {"BTC"}, {"BTC": age_minutes * 60000}) == (result, rank, missing)
        assert calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("local_case", ["complete", "partial", "corrected", "expired"])
async def test_live_rms_remote_timeout_uses_local_history_after_promotion(local_case):
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager
    from live.rms_directionality import read_required

    minute = 60_000
    rows = np.zeros(22, dtype=CANDLE_DTYPE)
    rows["ts"] = np.arange(22) * minute
    rows["c"] = np.exp(np.arange(22) * 0.001)
    now = 21 * minute
    calls = []
    promoted = False

    async def candles(symbol, *, allow_remote_fetch, **kwargs):
        calls.append(allow_remote_fetch)
        if allow_remote_fetch:
            if local_case == "corrected":
                CandlestickManager._invalidate_ema_cache(cm, symbol, timeframe="1m")
            raise TimeoutError("live candle acquisition budget expired")
        if not promoted:
            return rows[:-1].copy()
        return rows.copy() if local_case == "complete" else rows[-1:].copy()

    cm = _rms_source_fixture(candles)
    bot = SimpleNamespace(
        cm=cm,
        get_exchange_time=lambda: now,
        is_pside_enabled=lambda side: side == "long",
        is_forager_mode=lambda side: True,
        is_approved=lambda side, symbol: True,
        bot_value=lambda side, key: (
            {"rms_directionality": 1.0} if key == "forager_score_weights" else 1.0
        ),
        bp=lambda side, key, symbol: {
            "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 1.0},
            "risk_entry_cooldown_minutes": 0.0,
            "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
        }[key],
    )
    await read_required(bot, ["APT"], {"APT"}, {"APT": minute})
    promoted = True
    now += 2 * minute if local_case == "expired" else minute
    current, ranking, missing = await read_required(bot, ["APT"], set(), {"APT": minute})

    assert calls == [False, True, False]
    if local_case == "complete":
        assert current == ranking
        assert current["APT"][1.0] > 0.99
        assert not missing
    else:
        assert current == {"APT": {}}
        assert ranking == {"APT": {}}
        assert missing["APT"] == {
            "current": [1.0],
            "forager": [1.0],
        }
