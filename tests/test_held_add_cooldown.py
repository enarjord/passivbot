"""Current RMS may be absent only when every score yields the same held add policy."""

from copy import deepcopy
import json

import passivbot_rust as pbr
import pytest

from live import reconciler
from passivbot_exceptions import FatalBotException
from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

SYMBOLS = {0: "BTC/USDT:USDT"}
FILL = 100_000


def held(side, *, strategy="ema_anchor", age=600_000, base=0.0, exposure=0.0):
    bp = {
        "n_positions": 1,
        "total_wallet_exposure_limit_ratio": 1.0,
        "risk_entry_cooldown_minutes": base,
        "entry_cooldown_max_duration_minutes": 30.0,
        "entry_cooldown_weights_minutes": {
            "exposure_ratio": exposure,
            "adverse_directionality": 10.0,
        },
        "rms_directionality_ema_span_minutes": 20.0,
    }
    params = None
    if strategy == "ema_anchor":
        params = dict(
            base_qty_fraction=0.1,
            ema_span_0_minutes=10.0,
            ema_span_1_minutes=20.0,
            offset_base=0.01,
            inventory_offset_exposure_coefficient=0.0,
        )
    symbol = make_symbol(
        0,
        bid=100.0,
        ask=100.0,
        long_strategy=params,
        short_strategy=params,
        **{f"{side}_bp": bp},
    )
    symbol[side].update(
        mode="normal",
        last_increase_fill_timestamp_ms=FILL,
        position={"price": 100.0, "size": 1.0 if side == "long" else -1.0},
    )
    symbol["rms_directionality_unavailable"] = {"current": [20.0]}
    inputs = make_input(
        balance=1000.0,
        strategy_kind=strategy,
        symbols=[symbol],
        global_bp=bot_params_pair(**{f"{side}_overrides": bp}),
    )
    inputs["global"]["side_activation"]["short" if side == "long" else "long"] = False
    inputs["timestamp_ms"] = FILL + age
    inputs["peek_hints"] = {
        "expand_grid_long": [0],
        "expand_grid_short": [0],
        "expand_close_long": [],
        "expand_close_short": [],
    }
    return inputs


def plan(inputs, score=None, *, active=None):
    if score is not None:
        inputs = deepcopy(inputs)
        symbol = inputs["symbols"][0]
        symbol.pop("rms_directionality_unavailable", None)
        symbol["emas"]["m1"]["signed_rms_directionality"] = [[20.0, score]]
    out = compute(pbr, inputs)
    reconciler.validate_rust_orchestrator_output(
        out, SYMBOLS, inputs, active_entry_cooldowns=active
    )
    return out


def adds(out):
    return [o for o in out["orders"] if o["order_type"].startswith("entry_")]


def deferred(out):
    (row,) = out["diagnostics"]["close_availability"]
    assert row["entry_status"] == "rms_unavailable"
    assert not adds(out)
    assert any(o["order_type"].startswith("close_") for o in out["orders"])


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("age", [599_999, 600_000, 600_001])
def test_single_order_expiry_and_restart(side, age):
    inputs = held(side, age=age)
    missing = plan(inputs)
    assert (
        json.loads(pbr.entry_cooldown_durations_json(json.dumps(inputs)))[f"0:{side}"]
        is None
    )
    if age < 600_000:
        deferred(missing)
        assert not adds(plan(inputs, -1.0 if side == "long" else 1.0))
        assert adds(plan(inputs, 0.0))
        with pytest.raises(FatalBotException, match="cooldown"):
            reconciler.validate_rust_orchestrator_output(
                plan(inputs, 0.0), SYMBOLS, inputs
            )
    else:
        assert len(adds(missing)) == 1
        for i in range(-20, 21):
            assert plan(inputs, i / 20) == missing
        replay = json.loads(json.dumps(inputs))
        assert plan(replay) == missing
        replay["symbols"][0][side]["last_increase_fill_timestamp_ms"] += 2
        deferred(plan(replay))


@pytest.mark.parametrize("side", ["long", "short"])
def test_grid_requires_invariant_staging_after_expiry(side):
    inputs = held(side, strategy="trailing_martingale", age=900_000)
    ladder = plan(inputs, 0.0)
    assert len(adds(ladder)) > 1
    assert len(adds(plan(inputs, -1.0 if side == "long" else 1.0))) == 1
    deferred(plan(inputs))
    params = inputs["symbols"][0][side]
    params["bot_params"]["entry_cooldown_min_duration_minutes"] = 0.5
    assert len(adds(plan(inputs))) == 1
    for score in (-1.0, 0.0, 1.0):
        assert plan(inputs) == plan(inputs, score)
    with pytest.raises(FatalBotException, match="more than one entry"):
        reconciler.validate_rust_orchestrator_output(ladder, SYMBOLS, inputs)
    params["bot_params"]["entry_cooldown_min_duration_minutes"] = 0.0
    params["strategy_params"]["entry"]["retracement_base"] = 0.01
    params["trailing"].update(
        min_since_open=90.0,
        max_since_min=100.0,
        max_since_open=110.0,
        min_since_max=100.0,
    )
    assert len(adds(plan(inputs))) == 1
    assert plan(inputs) == plan(inputs, -1.0) == plan(inputs, 1.0)


@pytest.mark.parametrize("side", ["long", "short"])
def test_effective_budget_and_clamp_bound_active_and_expired(side):
    inputs = held(side, exposure=10.0, age=119_999)
    params = inputs["symbols"][0][side]
    params["runtime_budget"] = dict(
        configured_wallet_exposure_limit_ratio=1.0,
        effective_wallet_exposure_limit_ratio=0.5,
        configured_n_positions=1,
        effective_n_positions=1,
    )
    # 0.1 / 0.5 * 10 = 2 minutes at best, clipped to 3 minutes at worst.
    params["bot_params"]["entry_cooldown_max_duration_minutes"] = 3.0
    active = set()
    blocked = plan(inputs, active=active)
    assert active == {(0, side)}
    assert not adds(blocked)
    assert blocked == plan(inputs, 0.0) == plan(inputs, 1.0) == plan(inputs, -1.0)
    inputs["timestamp_ms"] += 1
    deferred(plan(inputs))
    inputs["timestamp_ms"] = FILL + 180_000
    expired = plan(inputs)
    assert adds(expired)
    assert expired == plan(inputs, 0.0) == plan(inputs, 1.0) == plan(inputs, -1.0)
    inputs["timestamp_ms"] = FILL
    with pytest.raises(FatalBotException, match="cooldown"):
        reconciler.validate_rust_orchestrator_output(expired, SYMBOLS, inputs)


@pytest.mark.parametrize("anchor", [None, 0, FILL + 900_001])
def test_untrusted_anchor_stays_unavailable(anchor):
    inputs = held("long", age=900_000, base=1.0)
    inputs["symbols"][0]["long"]["last_increase_fill_timestamp_ms"] = anchor
    deferred(plan(inputs))


def test_warmup_and_bad_scores_never_use_bounds():
    inputs = held("long")
    symbol = inputs["symbols"][0]
    symbol["rms_directionality_warmup_spans"] = [20.0]
    deferred(plan(inputs))
    del symbol["rms_directionality_warmup_spans"]
    symbol["emas"]["m1"]["signed_rms_directionality"] = [[20.0, 1.01]]
    with pytest.raises(ValueError, match="signed_rms_directionality"):
        compute(pbr, inputs)
    symbol["emas"]["m1"]["signed_rms_directionality"] = []
    del symbol["rms_directionality_unavailable"]
    with pytest.raises(ValueError, match="MissingEma"):
        compute(pbr, inputs)


@pytest.mark.parametrize("side", ["long", "short"])
def test_partial_independent_clock_still_needs_score(side):
    from test_partial_fill_reconciliation import _entry

    inputs = held(side, strategy="trailing_martingale", age=20_000, base=0.5)
    params = inputs["symbols"][0][side]
    params["position"]["size"] *= 0.3
    inputs["partial_fills"] = _entry(before=60_000)["partial_fills"]
    (group,) = inputs["partial_fills"]
    group["pside"] = side
    group["orders"][0]["order_type"] = f"entry_initial_normal_{side}"
    # All scores block new adds. Only some allow keeping the original remainder.
    keep = plan(inputs, 0.0)
    assert adds(keep)[0]["keep_order_ref"] == "x1"
    assert not adds(plan(inputs, -1.0 if side == "long" else 1.0))
    deferred(plan(inputs))
    with pytest.raises(FatalBotException, match="cooldown"):
        reconciler.validate_rust_orchestrator_output(keep, SYMBOLS, inputs)


@pytest.mark.parametrize("side", ["long", "short"])
def test_reconcile_current_add_and_retire_when_decision_becomes_uncertain(side):
    from test_partial_fill_reconciliation import _bot, _convert, _reconcile

    inputs = held(side)
    bot = _bot()
    bot.positions[SYMBOLS[0]] = {side: inputs["symbols"][0][side]["position"]}
    resting = _convert(bot, plan(inputs, 0.0)["orders"])
    ideal = _convert(bot, plan(inputs)["orders"])
    assert _reconcile(resting, ideal) == ([], [])
    assert _reconcile([], ideal) == _reconcile([], resting)
    inputs["symbols"][0][side]["last_increase_fill_timestamp_ms"] += 1
    cancel, create = _reconcile(resting, _convert(bot, plan(inputs)["orders"]))
    assert cancel == [o for o in resting if not o["reduce_only"]]
    assert not create


@pytest.mark.parametrize("side", ["long", "short"])
def test_other_symbol_panic_and_atomic_validation(side):
    inputs = held(side)
    other = deepcopy(inputs["symbols"][0])
    other.update(symbol_idx=1, symbol="symbol_1")
    other[side]["mode"] = "panic"
    inputs["symbols"].append(other)
    names = {**SYMBOLS, 1: "ETH/USDT:USDT"}
    out = compute(pbr, inputs)
    reconciler.validate_rust_orchestrator_output(out, names, inputs)
    assert len(adds(out)) == 1
    assert any(o["order_type"] == f"close_panic_{side}" for o in out["orders"])
    inputs["timestamp_ms"] -= 1
    with pytest.raises(FatalBotException, match="cooldown"):
        reconciler.validate_rust_orchestrator_output(out, names, inputs)
    current = compute(pbr, inputs)
    reconciler.validate_rust_orchestrator_output(current, names, inputs)
    assert current["orders"] == [o for o in out["orders"] if o not in adds(out)]
    inputs["timestamp_ms"] += 1
    with pytest.raises(FatalBotException, match="RMS inputs"):
        reconciler.validate_rust_orchestrator_output(current, names, inputs)


@pytest.mark.parametrize("mode", ["graceful_stop", "manual", "tp_only"])
def test_mode_still_owns_entry_permission(mode):
    inputs = held("long")
    inputs["symbols"][0]["long"]["mode"] = mode
    out = plan(inputs)
    assert out == plan(inputs, -1.0)
    assert bool(adds(out)) == (mode == "graceful_stop")


@pytest.mark.parametrize("side", ["long", "short"])
def test_elapsed_clock_does_not_authorize_an_initial_entry(side):
    inputs = held(side)
    inputs["symbols"][0][side]["position"] = {"size": 0.0, "price": 0.0}
    assert not adds(plan(inputs))
    assert adds(plan(inputs, 0.0))


@pytest.mark.parametrize("side", ["long", "short"])
def test_restart_after_increase_leaves_confirmed_lookback(side):
    from test_unstucking_safeguards import (
        _dummy_config, _make_dummy_bot, _set_basic_state, _DummyFillEvent, _DummyPnlsManager,
    )

    inputs = held(side, age=32 * 60_000)
    row = inputs["symbols"][0][side]
    now = inputs["timestamp_ms"]

    def capture(warm):
        bot = _make_dummy_bot(_dummy_config())
        symbol = _set_basic_state(bot)
        bot._bp_defaults.update(row["bot_params"])
        bot._pnls_manager = _DummyPnlsManager([
            _DummyFillEvent(
                symbol, side, FILL, side="buy" if side == "long" else "sell",
                qty=row["position"]["size"],
            )
        ])
        bot._pnls_manager.get_coverage_status = lambda **kw: {"ready": True}
        bot._fills_confirmed_for_risk = lambda: True
        modes = {"long": {}, "short": {}}
        positions = bot.positions[symbol]
        positions[side]["size"] = 0.0
        if warm:
            bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=FILL - 1)
        positions[side]["size"] = row["position"]["size"]
        if warm:
            bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=FILL + 500)
        # Prove this is an increase before it ages out of the bounded lookup.
        recent = bot._get_last_increase_fill_timestamps([symbol], now_ms=FILL + 500)
        assert recent[symbol][side] == FILL
        coverage = bot._restrict_uncovered_entry_cooldowns([symbol], modes, now)
        fills = bot._get_last_increase_fill_timestamps([symbol], now_ms=now)
        delta = bot._update_entry_cooldown_position_delta_guard([symbol], now_ms=now)
        assert fills[symbol][side] is None
        row["last_increase_fill_timestamp_ms"] = bot._merge_entry_cooldown_anchors(
            fills, delta
        )[symbol][side]
        row["cooldown_history_start_ms"] = coverage[symbol, side]
        assert row["cooldown_history_start_ms"] == now - 31 * 60_000
        return plan(inputs)

    warm = capture(True)
    assert row["last_increase_fill_timestamp_ms"] == FILL + 500
    cold = capture(False)
    assert row["last_increase_fill_timestamp_ms"] is None
    assert warm == cold == plan(inputs, -1.0) == plan(inputs, 1.0)
    assert len(adds(cold)) == 1

    # Exactly a full ceiling is sufficient. A shorter or absent proof is not.
    row["cooldown_history_start_ms"] = now - 30 * 60_000
    assert plan(inputs) == cold
    for start in (now - 30 * 60_000 + 1, now + 1, None):
        row["cooldown_history_start_ms"] = start
        deferred(plan(inputs))
        with pytest.raises(FatalBotException, match="cooldown"):
            reconciler.validate_rust_orchestrator_output(cold, SYMBOLS, inputs)


def test_confirmed_lookback_does_not_override_staging_or_recent_anchor():
    inputs = held("long", strategy="trailing_martingale", age=32 * 60_000)
    row = inputs["symbols"][0]["long"]
    row["cooldown_history_start_ms"] = FILL
    row["last_increase_fill_timestamp_ms"] = None
    deferred(plan(inputs))
    row["bot_params"]["entry_cooldown_min_duration_minutes"] = 1.0
    assert len(adds(plan(inputs))) == 1
    row["last_increase_fill_timestamp_ms"] = inputs["timestamp_ms"] - 1
    assert not adds(plan(inputs))
