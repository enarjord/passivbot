"""Resting-order evidence through the live Rust JSON boundary."""

import copy
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

import passivbot_rust as pbr
from live import partial_context, reconciler
from passivbot import Passivbot, _trailing_bundle_from_arrays
from test_orchestrator_json_api import adaptive_strategy_params, make_input, make_symbol

SYMBOL = "COIN/USDT:USDT"
START = 1_800_000_000_000
MINUTE = 60_000


def event(ref, index, qty, price, after, *, side="long", mult=1):
    return NS(
        id=f"trade-{index}",
        order_id=ref,
        symbol=SYMBOL,
        timestamp=START + index * MINUTE,
        position_side=side,
        side="buy" if qty > 0 else "sell",
        qty=qty,
        price=price,
        psize=after * mult,
        pprice=100,
        c_mult=mult,
        raw=[],
        client_order_id="",
        pb_order_type="",
    )


def working(kind, qty, filled, price, ref="123"):
    closing = kind.startswith("close")
    long = kind.endswith("long")
    marker = f"0x{pbr.order_type_snake_to_id(kind):04x}" + "a" * 28
    return dict(
        id=ref,
        symbol=SYMBOL,
        amount=qty,
        filled=filled,
        remaining=qty - filled,
        price=price,
        type="limit",
        status="open",
        reduceOnly=closing,
        clientOrderId=marker,
        position_side="long" if long else "short",
        side="buy" if long != closing else "sell",
    )


def setup_bot(*, mult=1):
    bot = object.__new__(Passivbot)
    bot.exchange = "bybit"
    bot.qty_steps, bot.price_steps, bot.c_mults = {SYMBOL: 0.01}, {SYMBOL: 0.01}, {SYMBOL: mult}
    bot.open_orders = {SYMBOL: [working("close_trailing_long", 10, 3, 104)]}
    bot.positions = {SYMBOL: {"long": {"size": 7, "price": 100}}}
    history = [
        event("100", 0, 10, 100, 10, mult=mult),
        event("123", 2, -1, 104, 9, mult=mult),
        event("123", 3, -2, 104, 7, mult=mult),
    ]
    bot._pnls_manager = NS(
        iter_symbol_fills_newest_first=lambda symbol: reversed(history),
        get_coverage_status=lambda **kw: {"ready": True},
    )
    bot._completed_candle_health_now_ms = lambda: START + 4 * MINUTE
    bot.config = {}
    return bot, history


def build(bot, last=104, missing=False):
    arr = np.array(
        [
            (START + MINUTE, 110, 108, 110),
            (START + MINUTE * 2, 106, 104, 104),
            (START + MINUTE * 3, 104, 104, 104),
        ],
        dtype=[("ts", "i8"), ("h", "f8"), ("l", "f8"), ("c", "f8")],
    )
    return partial_context.build(
        bot,
        {SYMBOL: 0},
        {SYMBOL: NS(candles=arr[1:] if missing else arr)},
        {SYMBOL: last},
        _trailing_bundle_from_arrays,
    )


def validated(inp):
    return reconciler.parse_and_validate_rust_orchestrator_output(
        pbr.compute_ideal_orders_json(json.dumps(inp)),
        {0: SYMBOL},
        inp,
    )[1]


@pytest.mark.parametrize("mult", [1, 0.01, 10])
def test_trailing_split_restarts_preserve_only_current_leaves(mult):
    bot, history = setup_bot(mult=mult)
    old = copy.deepcopy((bot.positions, history, bot.open_orders))
    assert partial_context.preload_starts(bot, [SYMBOL]) == {SYMBOL: START}
    groups, reasons = build(bot)
    assert not reasons
    assert (bot.positions, history, bot.open_orders) == old
    assert build(setup_bot(mult=mult)[0])[0] == groups
    assert groups[0]["position_before"] == {"size": 10, "price": 100}
    assert groups[0]["trailing_before"]["max_since_open"] == 110
    symbol = make_symbol(
        0,
        bid=103.99,
        ask=104,
        long_mode="tp_only",
        long_pos_size=7,
        long_pos_price=100,
        long_strategy=adaptive_strategy_params(close={"retracement_base": 0.01}),
    )
    symbol["exchange"]["c_mult"] = mult
    symbol["long"]["trailing"] = _trailing_bundle_from_arrays(*([np.array([104.0])] * 3))
    inp = make_input(balance=10000, symbols=[symbol])
    assert not validated(inp)
    inp["partial_fills"] = groups
    (order,) = validated(inp)
    assert (order["keep_order_ref"], order["price"], order["qty"]) == ("123", 104, -7)
    bot.open_orders[SYMBOL].clear()
    assert build(bot) == ([], {})


@pytest.mark.parametrize(
    "failure",
    [
        "incomplete",
        "mismatch",
        "reversal",
        "wrong_id",
        "duplicate",
        "wrong_price",
        "wrong_sign",
        "off_step",
        "coverage",
        "late_create",
        "amend",
    ],
)
def test_ambiguous_evidence_is_scoped(failure):
    bot, history = setup_bot()
    order = bot.open_orders[SYMBOL][0]
    if failure == "incomplete":
        history.pop(1)
    elif failure == "mismatch":
        bot.positions[SYMBOL]["long"]["size"] = 6
    elif failure == "reversal":
        history.insert(2, event("900", 2, 1, 104, 10))
    elif failure == "wrong_id":
        history[-1].order_id = "124"
    elif failure == "duplicate":
        history[-1].id = history[-2].id
    elif failure == "wrong_price":
        history[-1].price = 103.99
    elif failure == "wrong_sign":
        bot.positions[SYMBOL]["long"]["size"] = -7
    elif failure == "off_step":
        order["price"] = 103.999
    elif failure == "coverage":
        bot._pnls_manager.get_coverage_status = lambda **kw: {"ready": False}
    elif failure == "late_create":
        order["timestamp"] = history[-1].timestamp
    elif failure == "amend":
        order.update(filled=4, remaining=6)
    groups, reasons = build(bot)
    assert not groups
    assert set(reasons) == {(SYMBOL, "long", False)}


def test_same_timestamp_short_grid_and_completed_sibling():
    bot, history = setup_bot(mult=10)
    bot.open_orders[SYMBOL] = [
        working("close_grid_short", 40, 10, 95),
        working("close_grid_short", 50, 15, 93, "456"),
    ]
    bot.positions[SYMBOL] = {"short": {"size": -65, "price": 100}}
    history[:] = [
        event(ref, i, qty, price, after, side="short", mult=10)
        for i, (ref, qty, price, after) in enumerate(
            [("101", -100, 100, 100), ("123", 10, 95, 90), ("999", 10, 94, 80), ("456", 15, 93, 65)]
        )
    ]
    history[-1].timestamp = history[-2].timestamp
    history[-1], history[-2] = history[-2], history[-1]
    groups, reasons = build(bot)
    assert not reasons
    assert groups[0]["position_before"] == {"size": -90, "price": 100}
    assert [o["filled_qty"] for o in groups[0]["orders"]] == [10, 15]
    bot.open_orders[SYMBOL].reverse()
    assert build(bot)[0] == groups


def test_entry_basis_replays_only_unrelated_increases():
    bot, history = setup_bot()
    bot.open_orders[SYMBOL] = [working("entry_grid_normal_long", 5, 2, 94)]
    history[1:] = [
        event("123", 1, 1, 94, 11),
        event("777", 2, 2, 97, 13),
        event("123", 3, 1, 94, 14),
    ]
    bot.positions[SYMBOL]["long"].update(size=14, price=1382 / 14)
    groups, reasons = build(bot)
    assert not reasons
    assert groups[0]["position_before"] == {"size": 12, "price": 99.5}
    assert groups[0]["last_increase_before_ms"] == history[2].timestamp


def test_same_order_remaining_change_invalidates_planning_snapshot():
    bot, _ = setup_bot()
    rows = bot.open_orders[SYMBOL]
    previous = bot._open_orders_signature(rows)
    rows[0].update(filled=4, remaining=6)
    assert bot._open_orders_signature(rows) != previous


def test_recent_increase_invalidates_only_older_close():
    bot, history = setup_bot()
    bot.open_orders[SYMBOL] = [
        working("close_grid_long", 5, 1, 104),
        working("close_grid_long", 4, 2, 105, "456"),
    ]
    history[2:] = [event("4567", 3, 1, 100, 10), event("456", 4, -2, 105, 8)]
    bot.positions[SYMBOL]["long"]["size"] = 8
    groups, reasons = build(bot)
    assert not reasons
    assert groups[0]["position_before"]["size"] == 10
    assert [o["order_ref"] for o in groups[0]["orders"]] == ["456"]


def test_simultaneous_entry_and_exit_keep_each_others_factual_fills():
    bot, history = setup_bot()
    bot.open_orders[SYMBOL] = [
        working("entry_grid_normal_long", 4, 2, 100),
        working("close_grid_long", 5, 3, 105, "456"),
    ]
    history[1:] = [event("123", 1, 2, 100, 12), event("456", 2, -3, 105, 9)]
    bot.positions[SYMBOL]["long"]["size"] = 9
    groups, reasons = build(bot)
    assert not reasons
    assert [(g["orders"][0]["order_ref"], g["position_before"]["size"]) for g in groups] == [
        ("456", 12),
        ("123", 7),
    ]


def test_diagnostics_are_transition_only_and_never_publish_order_ids(monkeypatch):
    bot, _ = setup_bot()
    groups, reasons = build(bot)
    events = []
    monkeypatch.setattr(partial_context, "emit_diagnostic_event", lambda bot, e: events.append(e))
    keep = dict(symbol_idx=0, pside="long", keep_order_ref="123")
    for rows in ([keep], [keep], []):
        partial_context.observe(bot, {0: SYMBOL}, groups, reasons, rows, [])
    warning = {
        "partial_fill_unavailable": dict(
            symbol_idx=0, pside="long", is_entry=False, reason="ambiguous_objective"
        )
    }
    partial_context.observe(bot, {0: SYMBOL}, groups, reasons, [], [warning])
    partial_context.observe(bot, {0: SYMBOL}, [], {}, [], [])
    assert [e.payload["decision"] for e in events] == ["keep", "reconcile", "unavailable", "ended"]
    assert events[-2].payload["reason"] == "ambiguous_objective"
    assert all("123" not in e.payload.values() for e in events)
    assert len({e.payload["order_id_hash"] for e in events}) == 1


def test_hyperliquid_executable_tick_propagates_to_rust():
    bot, _ = setup_bot()
    bot.exchange = "hyperliquid"
    bot.n_decimal_places, bot.n_significant_figures = 6, 5
    groups, reasons = build(bot)
    assert not reasons
    assert groups[0]["price_precision"] == [6, 5]
    assert groups[0]["orders"][0]["last_fill_ms"] == START + 3 * MINUTE


def test_stale_cumulative_cannot_hide_earlier_fill_across_independent_increase():
    bot, history = setup_bot()
    history[1:] = [
        event("123", 1, -1, 104, 9),
        event("777", 2, 1, 100, 10),
        event("123", 3, -3, 104, 7),
    ]
    assert build(bot) == ([], {(SYMBOL, "long", False): "unproven_history"})


def test_malformed_snapshot_stays_with_ordinary_scoped_validator():
    bot, _ = setup_bot()

    def malformed(row):
        raise ValueError("ambiguous position side")

    bot._canonical_open_order_reduce_only = malformed
    assert build(bot) == ([], {})
    bot.open_orders[SYMBOL] = None
    assert build(bot) == ([], {})


def test_same_price_trailing_slices_form_one_logical_close():
    bot, _ = setup_bot()
    groups, _ = build(bot)
    member = groups[0]["orders"][0]
    groups[0]["orders"] = [
        dict(member, order_ref=ref, original_qty=5, filled_qty=1.5, remaining_qty=3.5)
        for ref in ("A", "B")
    ]
    symbol = make_symbol(
        0,
        bid=103.99,
        ask=104,
        long_mode="tp_only",
        long_pos_size=7,
        long_pos_price=100,
        long_strategy=adaptive_strategy_params(close={"retracement_base": 0.01}),
    )
    inp = make_input(balance=10000, symbols=[symbol])
    inp["partial_fills"] = groups
    assert {row["keep_order_ref"]: row["qty"] for row in validated(inp)} == {"A": -3.5, "B": -3.5}


def test_degraded_candle_subset_matches_normal_trailing_policy():
    bot, _ = setup_bot()
    groups, reasons = build(bot, missing=True)
    assert reasons == {(SYMBOL, "long", False): "degraded_candles"}
    assert groups[0]["trailing_before"]["max_since_open"] == 106


@pytest.mark.parametrize(
    "venue",
    [
        "binance",
        "bybit",
        "bitget",
        "bitget_uta",
        "bitunix",
        "gateio",
        "hyperliquid",
        "kucoin",
        "lighter",
        "okx",
        "weex",
    ],
)
def test_native_short_close_through_venue_rust_and_reconciliation(venue):
    from test_orchestrator_json_api import bot_params_pair
    from test_partial_fill_facts import OID, parsed_working_close
    from test_partial_fill_reconciliation import _bot, _convert, _reconcile, SYMBOL as coin

    bot, order = parsed_working_close(venue)
    order.update(symbol=coin, qty=order["amount"])
    bot.open_orders = {coin: [order]}
    bot.n_decimal_places, bot.n_significant_figures = 6, 5
    bot.qty_steps, bot.price_steps, bot.c_mults = {coin: 0.01}, {coin: 0.01}, {coin: 1.0}
    bot.positions = {coin: {"short": {"size": -7, "price": 100}}}
    bot._completed_candle_health_now_ms = lambda: START + 4 * MINUTE
    bot.config = {}
    history = [
        event("100", 0, -10, 100, 10, side="short"),
        event(OID, 2, 1, 99, 9, side="short"),
        event(OID, 3, 2, 99, 7, side="short"),
    ]
    for row in history:
        row.symbol = coin
    bot._pnls_manager = NS(
        iter_symbol_fills_newest_first=lambda symbol: reversed(history),
        get_coverage_status=lambda **kw: {"ready": True},
    )
    arr = np.array(
        [(START + i * MINUTE, p, p, p) for i, p in enumerate([100, 94, 99, 99])],
        dtype=[("ts", "i8"), ("h", "f8"), ("l", "f8"), ("c", "f8")],
    )
    groups, reasons = partial_context.build(
        bot, {coin: 0}, {coin: NS(candles=arr)}, {coin: 99}, _trailing_bundle_from_arrays
    )
    assert groups and not reasons
    short = dict(n_positions=1, total_wallet_exposure_limit_ratio=1.0)
    symbol = make_symbol(
        0,
        bid=99,
        ask=99.01,
        long_mode="manual",
        short_mode="tp_only",
        short_bp=short,
        short_pos_size=-7,
        short_pos_price=100,
        short_strategy=adaptive_strategy_params(close={"retracement_base": 0.01}),
    )
    symbol["symbol"] = coin
    inp = make_input(
        balance=10000, global_bp=bot_params_pair(short_overrides=short), symbols=[symbol]
    )
    inp["partial_fills"] = groups
    output = pbr.compute_ideal_orders_json(json.dumps(inp))
    _, validated_rows = reconciler.parse_and_validate_rust_orchestrator_output(
        output, {0: coin}, inp
    )
    assert [(o["qty"], o["keep_order_ref"]) for o in validated_rows] == [(7, OID)]
    actual = reconciler.snapshot_actual_orders(bot)[coin]
    assert _reconcile(actual, _convert(_bot(), validated_rows)) == ([], [])


@pytest.mark.parametrize("pside,sign", [("long", 1), ("short", -1)])
def test_deeper_grid_fills_first_from_flat_uses_held_initial_role(pside, sign):
    from test_orchestrator_json_api import bot_params_pair

    enabled = dict(n_positions=1, total_wallet_exposure_limit_ratio=1.0)
    symbol = make_symbol(0, bid=100, ask=100, short_bp=enabled)
    inp = make_input(
        balance=1000, symbols=[symbol], global_bp=bot_params_pair(short_overrides=enabled)
    )
    first, deeper, *_ = [o for o in validated(inp) if o["pside"] == pside]
    assert first["order_type"] == f"entry_initial_normal_{pside}"
    assert deeper["order_type"] == f"entry_grid_normal_{pside}"
    bot, history = setup_bot()
    price = deeper["price"]
    size = 0.3 * sign
    symbol[pside]["position"] = dict(size=size, price=price)
    bot.positions[SYMBOL] = {pside: symbol[pside]["position"]}
    row = working(deeper["order_type"], abs(deeper["qty"]), 0.3, price)
    row["remaining"] = round(row["remaining"], 2)
    bot.open_orders[SYMBOL] = [row]
    history[:] = [event("123", 1, size, price, size, side=pside)]
    inp["partial_fills"], reasons = build(bot, last=100)
    assert not reasons and inp["partial_fills"][0]["position_before"]["size"] == 0
    orders = [o for o in validated(inp) if o["pside"] == pside]
    assert [o["qty"] for o in orders if o.get("keep_order_ref") == "123"] == [
        sign * row["remaining"]
    ]
    assert [o["order_type"] for o in orders if o["order_type"].startswith("entry_initial")] == [
        f"entry_initial_partial_{pside}"
    ]

    # The original initial order can subsequently fill too. Its credit
    # belongs to a different objective than the earlier deeper execution.
    initial = working(first["order_type"], abs(first["qty"]), 0.2, first["price"], ref="456")
    bot.open_orders[SYMBOL].append(initial)
    history.append(event("456", 2, sign * 0.2, first["price"], sign * 0.5, side=pside))
    symbol[pside]["position"].update(
        size=sign * 0.5, price=(0.3 * price + 0.2 * first["price"]) / 0.5
    )
    inp["partial_fills"], reasons = build(bot, last=100)
    assert not reasons
    combined = [o for o in validated(inp) if o["pside"] == pside]
    bound = {
        o["keep_order_ref"]: (o["qty"], o["price"])
        for o in combined
        if "keep_order_ref" in o
    }
    assert bound == {
        "123": (sign * row["remaining"], price),
        "456": (sign * initial["remaining"], first["price"]),
    }
    assert sum(o["order_type"].startswith("entry_initial") for o in combined) == 1
    inp["partial_fills"][0]["orders"].reverse()
    assert [o for o in validated(inp) if o["pside"] == pside] == combined
