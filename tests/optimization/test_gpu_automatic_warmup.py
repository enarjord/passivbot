"""GPU replay parity with Rust's `global_warmup_bars == 0` automatic warmup."""

from copy import deepcopy

import numpy as np
import pytest

from optimization.gpu.service import (
    _require_candidate_warmup_inputs,
    _resolve_proxy_warmup_bars,
    _rust_automatic_warmup_bars,
)


def _bot(**overrides):
    bot = {
        "forager_volume_ema_span_minutes": 40.0,
        "forager_log_range_ema_span_minutes": 50.0,
        "unstuck_enabled": True,
        "unstuck_ema_gating_enabled": True,
        "unstuck_loss_allowance_fraction": 0.01,
        "unstuck_exposure_trigger_ratio": 0.5,
        "total_wallet_exposure_limit_ratio": 1.0,
        "n_positions": 2,
        "unstuck_ema_span_0_minutes": 60.0,
        "unstuck_ema_span_1_minutes": 250.0,
    }
    bot.update(overrides)
    return bot


def _strategy(kind, *, span_0=30.0, span_1=90.0, hours=2.5):
    if kind == "trailing_martingale":
        return {"entry": {"ema_span_0_minutes": span_0, "ema_span_1_minutes": span_1},
                "log_range_ema_span_1h_candles": hours, "log_range_ema_span_minutes": 9999.0}
    return {"ema_span_0_minutes": span_0, "ema_span_1_minutes": span_1,
            "offset_log_range_ema_span_1h_candles": hours, "offset_log_range_ema_span_minutes": 9999.0}


def _payload(kind, long_bot=None, short_bot=None, strategy=None):
    strategy = strategy or _strategy(kind)
    bots = [{"long": long_bot or _bot(), "short": short_bot or _bot(unstuck_enabled=False)}]
    return bots, [{"long": deepcopy(strategy), "short": deepcopy(strategy)}]


def _base_parameters(kind, bots, strategies):
    names = {"trailing_martingale": ("entry_ema_span_0_minutes", "entry_ema_span_1_minutes",
                                     "log_range_ema_span_1h_candles"),
             "ema_anchor": ("ema_span_0_minutes", "ema_span_1_minutes",
                            "offset_log_range_ema_span_1h_candles")}[kind]
    result = {}
    for side in ("long", "short"):
        strategy = strategies[0][side]
        values = ((strategy["entry"]["ema_span_0_minutes"], strategy["entry"]["ema_span_1_minutes"],
                   strategy["log_range_ema_span_1h_candles"]) if kind == "trailing_martingale"
                  else tuple(strategy[name] for name in names))
        result.update({f"{side}_{name}": float(value) for name, value in zip(names, values)})
        result.update({f"{side}_{key}": float(value) for key, value in bots[0][side].items()})
    return result


def _resolve(kind, bots, strategies, *, global_warmup_bars=0, coupled=False):
    return _resolve_proxy_warmup_bars(
        {"global_warmup_bars": global_warmup_bars, "candle_interval_minutes": 5},
        bot_params_list=bots, strategy_params_list=strategies, strategy_kind=kind,
        base_parameters=_base_parameters(kind, bots, strategies), couple_unstuck_emas=coupled,
    )


@pytest.mark.parametrize("value", [1, 37, np.int64(37)])
def test_explicit_positive_global_warmup_bars_is_used_exactly(value):
    bots, strategies = _payload("ema_anchor")
    assert _resolve("ema_anchor", bots, strategies, global_warmup_bars=value) == (int(value), {})


@pytest.mark.parametrize("value", [-1, True, False, 1.0, 1.5, "3", None])
def test_invalid_global_warmup_bars_fails_closed(value):
    bots, strategies = _payload("ema_anchor")
    with pytest.raises(ValueError, match="global_warmup_bars"):
        _resolve("ema_anchor", bots, strategies, global_warmup_bars=value)


def test_missing_global_warmup_bars_fails_closed():
    with pytest.raises(ValueError, match="global_warmup_bars"):
        _resolve_proxy_warmup_bars({}, bot_params_list=[], strategy_params_list=[],
                                   strategy_kind="ema_anchor", base_parameters={},
                                   couple_unstuck_emas=False)


@pytest.mark.parametrize("kind", ["ema_anchor", "trailing_martingale"])
def test_sentinel_uses_rust_spans_in_minutes_without_interval_scaling(kind):
    # The 1h log-range span (2.5 * 60) dominates; candle_interval_minutes=5 is ignored like Rust.
    bots, strategies = _payload(kind, long_bot=_bot(unstuck_enabled=False))
    assert _resolve(kind, bots, strategies)[0] == 150
    strategies[0]["short"] = _strategy(kind, span_1=200.4)
    assert _resolve(kind, bots, strategies)[0] == 201
    bots[0]["short"]["forager_log_range_ema_span_minutes"] = float("inf")
    bots[0]["long"]["forager_volume_ema_span_minutes"] = float("nan")
    assert _resolve(kind, bots, strategies)[0] == 201


def test_sentinel_never_resolves_below_one_bar():
    zero = _bot(forager_volume_ema_span_minutes=0.0, forager_log_range_ema_span_minutes=0.0,
                unstuck_enabled=False)
    bots, strategies = _payload("ema_anchor", zero, zero, _strategy("ema_anchor", span_0=0.0,
                                                                     span_1=0.0, hours=0.0))
    assert _rust_automatic_warmup_bars(bots, strategies, strategy_kind="ema_anchor") == 0
    assert _resolve("ema_anchor", bots, strategies)[0] == 1


@pytest.mark.parametrize("kind", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("override,counted", [
    ({}, True),
    ({"unstuck_enabled": False}, False),
    ({"unstuck_ema_gating_enabled": False}, False),
    ({"unstuck_loss_allowance_fraction": 0.0}, False),
    ({"unstuck_exposure_trigger_ratio": 0.0}, False),
    ({"total_wallet_exposure_limit_ratio": 0.0}, False),
    ({"n_positions": 0}, False),
    ({"n_positions": 0.49}, False),
    ({"n_positions": 0.5}, True),
])
def test_unstuck_spans_count_only_when_every_rust_gate_holds(kind, override, counted):
    bots, strategies = _payload(kind, long_bot=_bot(**override))
    assert _resolve(kind, bots, strategies)[0] == (250 if counted else 150)


def test_sentinel_pins_every_warmup_input_on_both_sides():
    bots, strategies = _payload("trailing_martingale")
    warmup, pinned = _resolve("trailing_martingale", bots, strategies)
    assert warmup == 250
    assert pinned["short_entry_ema_span_1_minutes"] == 90.0
    assert pinned["short_log_range_ema_span_1h_candles"] == 2.5
    assert pinned["long_forager_log_range_ema_span_minutes"] == 50.0
    assert pinned["short_unstuck_ema_span_1_minutes"] == 250.0
    # Gate inputs matter because the unstuck span can raise the result.
    assert pinned["long_total_wallet_exposure_limit_ratio"] == 1.0
    assert pinned["short_n_positions"] == 2.0
    assert "long_log_range_ema_span_minutes" not in pinned


def test_unstuck_gate_inputs_are_free_when_they_cannot_change_warmup():
    bots, strategies = _payload("ema_anchor", long_bot=_bot(unstuck_ema_span_1_minutes=100.0),
                                short_bot=_bot(unstuck_ema_span_1_minutes=100.0))
    warmup, pinned = _resolve("ema_anchor", bots, strategies)
    assert warmup == 150
    assert "long_unstuck_ema_span_1_minutes" in pinned
    assert "long_total_wallet_exposure_limit_ratio" not in pinned
    _require_candidate_warmup_inputs(
        [{"long_total_wallet_exposure_limit_ratio": 0.3, "long_n_positions": 5.0}], pinned)


def test_coupled_unstuck_spans_do_not_extend_warmup_or_pin_unstuck_inputs():
    # Redundant only when the payload already stores the price spans on every side.
    matched = _bot(unstuck_ema_span_0_minutes=30.0, unstuck_ema_span_1_minutes=90.0)
    bots, strategies = _payload("ema_anchor", matched, matched)
    warmup, pinned = _resolve("ema_anchor", bots, strategies, coupled=True)
    assert warmup == 150
    assert not any("unstuck" in name for name in pinned)
    assert "long_total_wallet_exposure_limit_ratio" not in pinned


def test_coupling_flag_does_not_skip_uncoupled_unstuck_spans():
    bots, strategies = _payload("ema_anchor")
    warmup, pinned = _resolve("ema_anchor", bots, strategies, coupled=True)
    assert warmup == 250
    assert pinned["long_unstuck_ema_span_1_minutes"] == 250.0
    assert pinned["long_total_wallet_exposure_limit_ratio"] == 1.0


def test_automatic_warmup_saturates_like_rust_usize_cast():
    from optimization.gpu.service import _USIZE_MAX, _saturating_usize_ceil

    assert _saturating_usize_ceil(0.0) == 0
    assert _saturating_usize_ceil(-4.0) == 0
    assert _saturating_usize_ceil(float("nan")) == 0
    assert _saturating_usize_ceil(float("inf")) == 0
    assert _saturating_usize_ceil(2147483648.0) == 2147483648
    assert _saturating_usize_ceil(float(2**80)) == _USIZE_MAX
    bots, strategies = _payload("ema_anchor", long_bot=_bot(
        forager_log_range_ema_span_minutes=float(2**80), unstuck_enabled=False,
    ), short_bot=_bot(unstuck_enabled=False))
    assert _rust_automatic_warmup_bars(bots, strategies, strategy_kind="ema_anchor") == _USIZE_MAX


def test_adverse_rms_candidate_flips_sentinel_only_for_the_backtest_predicate():
    from optimization.gpu.service import _reject_adverse_rms_sentinel_flip

    def fact(**overrides):
        row = {
            "side": "long",
            "entry_eligible": True,
            "n_positions": 2,
            "total_wallet_exposure_limit_ratio": 1.0,
            "base_duration": 0.0,
            "min_duration": 0.0,
            "max_duration": 30.0,
            "adverse_weight": 0.0,
            "pins": {},
        }
        row.update(overrides)
        return row

    base = fact()
    _reject_adverse_rms_sentinel_flip([{}], [base])
    with pytest.raises(ValueError, match="adverse-RMS"):
        _reject_adverse_rms_sentinel_flip([{"long_entry_cooldown_adverse_weight": 1}], [base])
    _reject_adverse_rms_sentinel_flip(
        [{"long_entry_cooldown_adverse_weight": 1, "long_n_positions": 0}], [base])
    with pytest.raises(ValueError, match="adverse-RMS"):
        _reject_adverse_rms_sentinel_flip(
            [{"long_entry_cooldown_adverse_weight": 1, "long_n_positions": 0.4}], [base])
    _reject_adverse_rms_sentinel_flip(
        [{"long_entry_cooldown_adverse_weight": 1, "long_total_wallet_exposure_limit_ratio": 0}],
        [base])
    _reject_adverse_rms_sentinel_flip(
        [{"long_entry_cooldown_adverse_weight": 1, "long_entry_cooldown_minutes": 30}], [base])
    _reject_adverse_rms_sentinel_flip(
        [{"long_entry_cooldown_adverse_weight": 1}], [fact(entry_eligible=False)])
    _reject_adverse_rms_sentinel_flip(
        [{"long_entry_cooldown_adverse_weight": 1}], [fact(pins={"adverse": True})])
    with pytest.raises(ValueError, match="short"):
        _reject_adverse_rms_sentinel_flip(
            [{"short_entry_cooldown_adverse_weight": 1}],
            [fact(side="short")],
        )
    with pytest.raises(ValueError, match="adverse-RMS"):
        _reject_adverse_rms_sentinel_flip(
            [{"long_entry_cooldown_adverse_weight": 1}],
            [fact(pins={"adverse": True}), fact()],
        )


@pytest.mark.parametrize("candidate", [
    {"long_ema_span_1_minutes": 91.0},
    {"short_offset_log_range_ema_span_1h_candles": 3.0},
    {"short_forager_volume_ema_span_minutes": 41.0},
    {"long_unstuck_ema_span_1_minutes": 300.0},
    {"long_n_positions": 0.0},
    {"long_ema_span_1_minutes": "x"},
])
def test_candidates_that_change_automatic_warmup_fail_closed(candidate):
    bots, strategies = _payload("ema_anchor")
    _, pinned = _resolve("ema_anchor", bots, strategies)
    _require_candidate_warmup_inputs([{"long_ema_span_1_minutes": 90.0}, {}], pinned)
    with pytest.raises(ValueError, match="global_warmup_bars=0"):
        _require_candidate_warmup_inputs([{}, candidate], pinned)


def test_explicit_warmup_leaves_candidate_spans_free():
    bots, strategies = _payload("ema_anchor")
    _, pinned = _resolve("ema_anchor", bots, strategies, global_warmup_bars=60)
    _require_candidate_warmup_inputs([{"long_ema_span_1_minutes": 5000.0}], pinned)


def test_sentinel_fails_closed_when_a_candidate_input_cannot_be_verified():
    bots, strategies = _payload("ema_anchor")
    base = _base_parameters("ema_anchor", bots, strategies)
    del base["short_forager_volume_ema_span_minutes"]
    with pytest.raises(ValueError, match="short_forager_volume_ema_span_minutes"):
        _resolve_proxy_warmup_bars({"global_warmup_bars": 0}, bot_params_list=bots,
                                   strategy_params_list=strategies, strategy_kind="ema_anchor",
                                   base_parameters=base, couple_unstuck_emas=False)
    del bots[0]["long"]["unstuck_exposure_trigger_ratio"]
    with pytest.raises(ValueError, match="unstuck_exposure_trigger_ratio"):
        _resolve("ema_anchor", bots, strategies)


# Real Rust and GPU parity on the public synthetic parity fixture.


def _fixture_inputs(strategy, *, unstuck_enabled=False, unstuck_gating=True, bars=512):
    from tools.gpu_parity import build_parser, fixture_inputs

    config, candles, markets, btc, timestamps = fixture_inputs(build_parser().parse_args(
        ["--fixture", strategy, "--coins", "2", "--sides", "both", "--bars", str(bars)]))
    # A zero activation fraction makes Python send Rust's automatic sentinel.
    config["bot"]["portfolio"]["warmup"]["activation_span_fraction"] = 0.0
    for side in ("long", "short"):
        bot = config["bot"][side]
        bot["forager"].update(volume_ema_span_minutes=40.0, log_range_ema_span_minutes=50.0)
        params = bot["strategy"][strategy]
        if strategy == "ema_anchor":
            params.update(ema_span_0_minutes=30.0, ema_span_1_minutes=90.0,
                          offset_log_range_ema_span_1h_candles=2.5)
        else:
            params["entry"].update(ema_span_0_minutes=30.0, ema_span_1_minutes=90.0)
            params["log_range_ema_span_1h_candles"] = 2.5
        bot["risk"]["unstuck"].update(enabled=unstuck_enabled, ema_gating_enabled=unstuck_gating,
                                      ema_span_0_minutes=60.0, ema_span_1_minutes=250.0)
    return config, candles, markets, btc, timestamps


@pytest.fixture
def real_rust():
    import passivbot_rust as pbr

    if getattr(pbr, "__is_stub__", False):
        pytest.fail("automatic warmup parity requires the real passivbot_rust extension")


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("unstuck_enabled,unstuck_gating,expected", [
    (False, True, 150), (True, False, 150), (True, True, 250),
])
def test_resolved_sentinel_matches_rust_automatic_warmup(
    real_rust, strategy, unstuck_enabled, unstuck_gating, expected,
):
    from backtest import build_backtest_payload, execute_backtest

    config, candles, markets, btc, timestamps = _fixture_inputs(
        strategy, unstuck_enabled=unstuck_enabled, unstuck_gating=unstuck_gating)
    payload = build_backtest_payload(candles, markets, deepcopy(config), "binance", btc, timestamps)
    assert payload.backtest_params["global_warmup_bars"] == 0
    resolved = _rust_automatic_warmup_bars(payload.bot_params_list, payload.strategy_params_list,
                                           strategy_kind=strategy)
    assert resolved == expected

    def run(global_warmup_bars):
        payload.backtest_params["global_warmup_bars"] = global_warmup_bars
        fills, equities, _ = execute_backtest(payload, config)
        return np.asarray(fills), np.asarray(equities)

    automatic = run(0)
    assert len(automatic[0]) > 0
    for actual, wanted in zip(run(resolved), automatic):
        np.testing.assert_array_equal(actual, wanted)
    earlier = run(resolved - 1)
    assert not (earlier[0].shape == automatic[0].shape
                and np.array_equal(earlier[0], automatic[0])
                and np.array_equal(earlier[1], automatic[1]))


def _gpu_device_or_skip():
    torch = pytest.importorskip("torch")
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("GPU replay device required")


@pytest.mark.parametrize("strategy,unstuck_enabled", [
    ("ema_anchor", False), ("ema_anchor", True), ("trailing_martingale", False),
])
def test_gpu_replay_matches_rust_for_automatic_warmup_sentinel(real_rust, strategy, unstuck_enabled):
    _gpu_device_or_skip()
    from tools.gpu_parity import DEFAULT_METRICS, DEFAULT_TOLERANCES, run_comparison

    inputs = _fixture_inputs(strategy, unstuck_enabled=unstuck_enabled)
    report = run_comparison(inputs, "binance", DEFAULT_METRICS, DEFAULT_TOLERANCES)
    assert report["status"] == "passed", report


def test_coupling_override_uses_payload_unstuck_spans_on_the_parity_path(real_rust):
    _gpu_device_or_skip()
    from optimization.gpu.service import SharedAccountReplay
    from tools.gpu_parity import DEFAULT_METRICS, DEFAULT_TOLERANCES, run_comparison

    inputs = _fixture_inputs("ema_anchor", unstuck_enabled=True)
    config = inputs[0]
    config["optimize"]["enable_overrides"] = ["couple_unstuck_ema_spans"]
    replay = SharedAccountReplay(
        config=config, hlcvs=inputs[1], mss=inputs[2], btc=inputs[3], timestamps=inputs[4],
        exchange="binance", batch_size=1, needed_metrics={"gross_turnover_ratio_per_day"},
    )
    assert replay.run.warmup_bars == 250
    assert replay.automatic_warmup_inputs["long_unstuck_ema_span_1_minutes"] == 250.0
    report = run_comparison(inputs, "binance", DEFAULT_METRICS, DEFAULT_TOLERANCES)
    assert report["status"] == "passed", report


def test_gpu_replay_rejects_adverse_rms_candidate_before_dispatch(real_rust):
    _gpu_device_or_skip()
    from backtest import build_backtest_payload
    from optimization.gpu.service import SharedAccountReplay

    config, candles, markets, btc, timestamps = _fixture_inputs("ema_anchor")
    config["bot"]["long"]["entry_cooldown"]["max_duration_minutes"] = 30
    payload = build_backtest_payload(candles, markets, deepcopy(config), "binance", btc, timestamps)
    assert payload.backtest_params["global_warmup_bars"] == 0
    replay = SharedAccountReplay(
        config=config, hlcvs=candles, mss=markets, btc=btc, timestamps=timestamps,
        exchange="binance", batch_size=1, needed_metrics={"gross_turnover_ratio_per_day"},
    )
    assert replay.run.warmup_bars == 150
    with pytest.raises(ValueError, match="long_entry_cooldown_adverse_weight|adverse-RMS"):
        replay.evaluate([{"long_entry_cooldown_adverse_weight": 1}])


@pytest.mark.parametrize("span,resolved", [
    (2147483648, 2147483648),
    (float(2**80), (1 << 64) - 1),
])
def test_gpu_huge_finite_span_matches_rust_empty_interval(real_rust, span, resolved):
    _gpu_device_or_skip()
    import passivbot_rust as pbr
    from backtest import build_backtest_payload, execute_backtest
    from optimization.gpu.service import SharedAccountReplay

    config, candles, markets, btc, timestamps = _fixture_inputs("ema_anchor")
    for side in ("long", "short"):
        config["bot"][side]["forager"]["log_range_ema_span_minutes"] = span
    payload = build_backtest_payload(candles, markets, deepcopy(config), "binance", btc, timestamps)
    assert payload.backtest_params["global_warmup_bars"] == 0

    def cpu():
        execute_backtest(payload, config)

    def gpu():
        replay = SharedAccountReplay(
            config=config, hlcvs=candles, mss=markets, btc=btc, timestamps=timestamps,
            exchange="binance", batch_size=1, needed_metrics={"gross_turnover_ratio_per_day"},
        )
        assert replay.run.warmup_bars == resolved
        replay.evaluate([{}])

    with pytest.raises((pbr.NoEvaluatedIntervalError, ValueError)) as cpu_error:
        cpu()
    with pytest.raises(type(cpu_error.value), match=str(cpu_error.value)) as gpu_error:
        gpu()
    assert type(gpu_error.value) is type(cpu_error.value)
    assert "int32" not in type(gpu_error.value).__name__.lower()


def test_gpu_replay_rejects_candidate_that_changes_automatic_warmup(real_rust):
    _gpu_device_or_skip()
    from optimization.gpu.service import SharedAccountReplay

    config, candles, markets, btc, timestamps = _fixture_inputs("ema_anchor", unstuck_enabled=True)
    replay = SharedAccountReplay(
        config=config, hlcvs=candles, mss=markets, btc=btc, timestamps=timestamps,
        exchange="binance", batch_size=2, needed_metrics={"gross_turnover_ratio_per_day"},
    )
    assert replay.run.warmup_bars == 250
    assert replay.checkpoint_contract["resolved_warmup_bars"] == 250
    assert replay.automatic_warmup_inputs["short_ema_span_1_minutes"] == 90.0
    with pytest.raises(ValueError, match="long_ema_span_1_minutes"):
        replay.evaluate([{}, {"long_ema_span_1_minutes": 400.0}])
