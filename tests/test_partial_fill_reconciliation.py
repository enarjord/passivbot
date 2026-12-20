"""Physical keep bindings are reservations of existing orders, never create permission."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import passivbot_rust as pbr
import pytest

from live import executor, hsl_live, realized_close_admission, reconciler
from passivbot_exceptions import FatalBotException
from test_orchestrator_json_api import compute, make_input, make_symbol
from test_order_churn_cancel_first import _PlanBot, _order, execution_shell  # noqa: F401


SYMBOL = "BTC/USDT:USDT"
KEYS = ("symbol", "position_side", "side", "qty", "price")


def _entry(filled=0.3, *, before=None, min_qty=0.0):
    symbol = make_symbol(
        0,
        bid=100.0,
        ask=101.0,
        long_pos_size=filled,
        long_pos_price=100.0,
        long_bp={"risk_entry_cooldown_minutes": 1.0},
    )
    symbol["exchange"]["min_qty"] = min_qty
    symbol["long"]["last_increase_fill_timestamp_ms"] = 100_000
    inputs = make_input(balance=1_000.0, symbols=[symbol])
    inputs["timestamp_ms"] = 120_000
    inputs["partial_fills"] = [
        {
            "symbol_idx": 0,
            "pside": "long",
            "position_before": {"size": 0.0, "price": 0.0},
            "trailing_before": symbol["long"]["trailing"],
            "last_increase_before_ms": before,
            "orders": [
                {
                    "order_ref": "x1",
                    "order_type": "entry_initial_normal_long",
                    "last_fill_ms": 100_000,
                    "price": 100.0,
                    "fill_price": 100.0,
                    "original_qty": 1.0,
                    "filled_qty": filled,
                    "remaining_qty": round(1.0 - filled, 2),
                }
            ],
        }
    ]
    return inputs


def _close():
    symbol = make_symbol(
        0,
        bid=100.0,
        ask=101.0,
        long_pos_size=0.6,
        long_pos_price=100.0,
        long_mode="tp_only",
    )
    inputs = make_input(balance=1_000.0, symbols=[symbol])
    inputs["global"].update(loss_gate_enabled=True, loss_gate_max_drawdown_fraction=0.2)
    inputs["partial_fills"] = [
        {
            "symbol_idx": 0,
            "pside": "long",
            "position_before": {"size": 1.0, "price": 100.0},
            "trailing_before": symbol["long"]["trailing"],
            "last_increase_before_ms": None,
            "orders": [
                {
                    "order_ref": ref,
                    "order_type": "close_grid_long",
                    "price": 101.0,
                    "original_qty": 0.5,
                    "filled_qty": 0.2,
                    "remaining_qty": 0.3,
                }
                for ref in ("x1", "x2")
            ],
        }
    ]
    return inputs


def _validate(inputs, output, **kwargs):
    return reconciler.validate_rust_orchestrator_output(output, {0: SYMBOL}, inputs, **kwargs)


def _bot(size=0.3):
    return SimpleNamespace(
        exchange="bybit",
        _loss_gate_enabled=lambda: False,
        positions={SYMBOL: {"long": {"size": size}}},
        _realized_loss_memory_diagnostics={"now": 120_000},
        _venue_executable_price=Mock(side_effect=AssertionError("keep cannot be repriced")),
        format_custom_id_single=lambda _: "unused",
        live_value=lambda key: 0.1,
        _finalize_reduce_only_orders=lambda orders, prices: orders,
    )


def _convert(bot, orders):
    tuples = [
        (
            order["qty"],
            order["price"],
            order["order_type"],
            pbr.order_type_snake_to_id(order["order_type"]),
            order["execution_type"],
            order["execution_priority"],
        )
        + ((order["keep_order_ref"],) if "keep_order_ref" in order else ())
        + ((None, order["residual_order_ref"]) if "residual_order_ref" in order else ())
        for order in orders
    ]
    converted, _ = reconciler.to_executable_orders(bot, {SYMBOL: tuples}, {SYMBOL: 100.0})
    return converted[SYMBOL]


def _working(bot, inputs):
    bot.open_orders = {SYMBOL: []}
    for group in inputs["partial_fills"]:
        for order in group["orders"]:
            role = order["order_type"]
            closing = role.startswith("close_")
            bot.open_orders[SYMBOL].append(
                {
                    "id": order["order_ref"],
                    "symbol": SYMBOL,
                    "position_side": group["pside"],
                    "side": "sell" if closing else "buy",
                    "type": "limit",
                    "status": "open",
                    "amount": order["original_qty"],
                    "filled": order["filled_qty"],
                    "remaining": order["remaining_qty"],
                    "price": order["price"],
                    "qty": order["original_qty"],
                    "reduceOnly": closing,
                    "clientOrderId": f"0x{pbr.order_type_snake_to_id(role):04x}abcdef1234567890",
                }
            )
    return reconciler.snapshot_actual_orders(bot)[SYMBOL]


def _reconcile(actual, ideal):
    return reconciler.reconcile_symbol_orders(
        object(), SYMBOL, actual, ideal, KEYS, apply_mode_filters=False
    )


@pytest.mark.parametrize("filled, minimum", [(0.3, 0), (0.5, 0), (0.99, 0.1)])
@pytest.mark.parametrize("before", [None, 60_000])
def test_native_initial_keeps_only_exact_remainder_during_own_cooldown(filled, minimum, before):
    inputs = _entry(filled, before=before, min_qty=minimum)
    cooldowns = set()
    orders = _validate(inputs, compute(pbr, inputs), active_entry_cooldowns=cooldowns)
    assert cooldowns == {(0, "long")}
    bot = _bot(filled)
    actual = _working(bot, inputs)
    ideal = _convert(bot, orders)
    (keep,) = [o for o in ideal if not o["reduce_only"]]
    assert keep["keep_order_ref"] == "x1"
    assert keep["qty"] == actual[0]["qty"] == round(1 - filled, 2)
    cancel, create = _reconcile(actual, ideal)
    assert cancel == []
    assert create and all(o["reduce_only"] and "keep_order_ref" not in o for o in create)
    assert sum(o["qty"] for o in create) <= filled + 1e-12


def test_independent_entry_cooldown_blocks_a_keep_and_a_same_terms_replacement():
    inputs = _entry()
    output = compute(pbr, inputs)
    inputs["partial_fills"][0]["last_increase_before_ms"] = 60_001
    assert all(o["qty"] < 0 for o in _validate(inputs, compute(pbr, inputs)))
    with pytest.raises(FatalBotException, match="entry cooldown"):
        _validate(inputs, output)
    inputs["partial_fills"][0]["last_increase_before_ms"] = None
    (keep,) = [o for o in output["orders"] if "keep_order_ref" in o]
    del keep["keep_order_ref"]
    with pytest.raises(FatalBotException, match="entry cooldown"):
        _validate(inputs, output)


@pytest.mark.parametrize(
    "mutation",
    [
        {"keep_order_ref": None},
        {"keep_order_ref": "x2"},
        {"keep_order_ref": 1},
        {"price": 100.01},
        {"qty": 0.69},
        {"order_type": "entry_initial_partial_long"},
        {"execution_type": "market"},
        {"execution_priority": "risk_critical"},
    ],
)
def test_corrupt_native_binding_is_fatal(mutation):
    inputs = _entry()
    output = compute(pbr, inputs)
    (keep,) = [o for o in output["orders"] if "keep_order_ref" in o]
    keep.update(mutation)
    with pytest.raises(FatalBotException):
        _validate(inputs, output)


@pytest.mark.parametrize(
    "mutation",
    [
        {"original_qty": 1.01},
        {"filled_qty": -0.3},
        {"filled_qty": 0.301, "original_qty": 1.001},
        {"remaining_qty": 0.6},
        {"original_qty": float("inf")},
    ],
)
def test_impossible_submitted_quantities_do_not_authorize_a_keep(mutation):
    inputs = _entry()
    output = compute(pbr, inputs)
    inputs["partial_fills"][0]["orders"][0].update(mutation)
    with pytest.raises(FatalBotException):
        _validate(inputs, output)


def test_duplicate_binding_and_duplicate_evidence_fail_before_reconciliation():
    inputs = _entry()
    output = compute(pbr, inputs)
    (keep,) = [o for o in output["orders"] if "keep_order_ref" in o]
    output["orders"].append(dict(keep))
    with pytest.raises(FatalBotException, match="duplicate keep_order_ref"):
        _validate(inputs, output)
    orders = inputs["partial_fills"][0]["orders"]
    orders.append(dict(orders[0]))
    with pytest.raises(FatalBotException, match="partial fill identity"):
        _validate(inputs, output)


@pytest.mark.parametrize(
    "change",
    [
        {"id": "other"},
        {"qty": 0.69},
        {"price": 100.01},
        {"reduce_only": True},
        {"type": "market"},
        {"position_side": "short"},
        {"_working_partial": False},
        {"pb_order_type": "entry_initial_partial_long"},
        {"side": "sell"},
    ],
)
def test_revision_invalidates_whole_plan_without_substitution_or_create(change):
    bot, inputs = _bot(), _entry()
    (working,) = _working(bot, inputs)
    ideal = _convert(bot, compute(pbr, inputs)["orders"])
    for actual in ([], [working, working], [{**working, **change}]):
        with pytest.raises(hsl_live.OrdinaryPlanDeferred, match="account_cohort_changed"):
            _reconcile(actual, ideal)


def test_bound_order_reserved_before_same_terms_unrelated_order_and_tolerance():
    bot, inputs = _bot(), _entry()
    (working,) = _working(bot, inputs)
    (keep,) = [o for o in _convert(bot, compute(pbr, inputs)["orders"]) if not o["reduce_only"]]
    unrelated = dict(working, id="other")
    assert _reconcile([unrelated, working], [keep]) == ([unrelated], [])
    replacement = {**keep, "qty": 0.69}
    del replacement["keep_order_ref"]
    for enabled in (False, True):
        bot._order_churn_gate_enabled_for_connector = enabled
        assert reconciler.apply_order_match_tolerance(bot, [working], [replacement]) == (
            [working],
            [replacement],
            0,
        )


@pytest.mark.parametrize("mode", ["tp_only", "graceful_stop"])
def test_physical_grid_twins_each_consume_one_close_allocation_and_no_create_permission(mode):
    inputs, bot = _close(), _bot(0.6)
    inputs["symbols"][0]["long"]["mode"] = mode
    output = compute(pbr, inputs)
    orders = _validate(inputs, output)
    ideal = [o for o in _convert(bot, orders) if o["reduce_only"]]
    assert {o["keep_order_ref"] for o in ideal} == {"x1", "x2"}
    assert _reconcile(_working(bot, inputs)[::-1], ideal) == ([], [])
    allocations = output["diagnostics"]["close_allocations"]
    assert {a["keep_order_ref"] for a in allocations} == {"x1", "x2"}
    adjusted = realized_close_admission.allocations_for_executable_orders(
        bot, inputs, allocations, {SYMBOL: ideal}
    )
    assert adjusted == allocations
    realized_close_admission.bind(bot, inputs, adjusted, object())
    keys = list(bot._realized_close_allocation.losses)
    assert len(keys) == 2 and all(len(key) == 7 for key in keys)
    assert keys[0][:6] == keys[1][:6]
    for wrong in ("x1", "unknown", None):
        allocations[1]["keep_order_ref"] = wrong
        with pytest.raises(FatalBotException, match="close allocation"):
            _validate(inputs, output)


def test_close_finalization_cannot_resize_a_bound_remainder():
    bot = _bot(0.5)
    orders = [
        {
            "symbol": SYMBOL,
            "position_side": "long",
            "qty": 0.3,
            "reduce_only": True,
            "keep_order_ref": ref,
        }
        for ref in ("x1", "x2")
    ]
    for size in (0.5, 0.1, 0.0):
        bot.positions[SYMBOL]["long"]["size"] = size
        with pytest.raises(hsl_live.OrdinaryPlanDeferred):
            reconciler.finalize_reduce_only_orders(bot, {SYMBOL: orders}, {SYMBOL: 100.0})
        assert [o["qty"] for o in orders] == [0.3, 0.3]


def test_protective_only_planner_cannot_introduce_binding():
    with pytest.raises(FatalBotException, match="submitted execution policy"):
        reconciler.parse_and_validate_protective_closes(
            json.dumps(
                [
                    dict(
                        symbol_idx=0,
                        pside="long",
                        qty=-1,
                        price=100,
                        order_type="close_panic_long",
                        execution_type="market",
                        execution_priority="risk_critical",
                        keep_order_ref="x1",
                    )
                ]
            ),
            [dict(symbol_idx=0, pside="long", position_size=1, execution_type="market")],
        )


@pytest.mark.asyncio
async def test_no_executor_or_connector_create_path_accepts_a_keep():
    bot, order = SimpleNamespace(), {"keep_order_ref": "x1"}

    @hsl_live.connector_write("create")
    async def transport(bot, order):
        pytest.fail("keep reached transport")

    for action in (
        executor.execute_order_plan(bot, [{"symbol": SYMBOL}], [order]),
        executor._execute_orders_parent(bot, [order]),
        transport(bot, order),
    ):
        with pytest.raises(FatalBotException, match="keep-only"):
            await action
    with pytest.raises(FatalBotException, match="keep-only"):
        executor.record_create_connector_admission(bot, order)


@pytest.mark.parametrize(
    "own, sibling, allowed",
    [
        (100_000, 60_000, True),
        (100_000, 60_001, False),
        (60_000, 100_000, False),
        (100_000, None, False),
        (None, 60_000, False),
        (60_000, 60_000, False),
    ],
)
def test_cooldown_proof_checks_every_other_working_order(own, sibling, allowed):
    group = {
        "last_increase_before_ms": 50_000,
        "orders": [
            {"order_ref": "x1", "last_fill_ms": own, "order_type": "entry_grid_normal_long"},
            {"order_ref": "x2", "last_fill_ms": sibling, "order_type": "entry_grid_normal_long"},
        ],
    }
    assert reconciler._only_own_entry_cooldown(group, "x1", 60_000) is allowed
    group["last_increase_before_ms"] = 60_001
    assert not reconciler._only_own_entry_cooldown(group, "x1", 60_000)


@pytest.mark.asyncio
@pytest.mark.parametrize("churn", [True, False])
async def test_bound_close_consumes_position_budget_before_ordinary_tolerance(churn):
    from passivbot import Passivbot

    bot, inputs = _bot(0.6), _close()
    bot._order_churn_gate_enabled_for_connector = churn
    _working(bot, inputs)
    # One physical slice remains. A sibling with 0.31 leaves is within the
    # normal 10% tolerance of 0.30 but would exceed the 0.60 held position.
    sibling = bot.open_orders[SYMBOL][1]
    sibling.update(amount=0.31, qty=0.31, remaining=0.31, filled=0)
    ideal = _convert(bot, compute(pbr, inputs)["orders"])
    for order in ideal:
        if order["keep_order_ref"] == "x2":
            del order["keep_order_ref"]
    bot._snapshot_actual_orders = Passivbot._snapshot_actual_orders.__get__(bot)
    bot._reconcile_symbol_orders = Passivbot._reconcile_symbol_orders.__get__(bot)
    bot._annotate_order_deltas = Passivbot._annotate_order_deltas.__get__(bot)
    bot._apply_order_match_tolerance = Passivbot._apply_order_match_tolerance.__get__(bot)
    bot._sort_orders_at_market_prices = lambda orders, *_args: orders
    cancel, create = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot,
        {SYMBOL: ideal},
        apply_mode_filters=False,
        collect_fresh_entry_eligibility=False,
        sort_prices={SYMBOL: 100.0},
    )
    assert [o["id"] for o in cancel] == ["x2"]
    assert [o["qty"] for o in create] == [0.3]
    assert "keep_order_ref" not in create[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("churn", [True, False])
async def test_partial_cancel_defers_replacement_until_full_account_refresh(execution_shell, churn):
    bot = _PlanBot()
    bot._order_churn_gate_enabled_for_connector = churn
    stale = dict(_order("stale"), id="x1", qty=0.7, _working_partial=True)
    desired = dict(_order("desired"), qty=0.6)
    await executor.execute_order_plan(bot, [stale], [desired])
    assert bot.cancelled == [stale]
    assert bot.created == []
    assert bot.confirmations == [{"balance", "positions", "open_orders", "fills"}]


@pytest.mark.parametrize("reply", [{"id": "x1"}, {"id": "x1", "filled": 0.4}])
def test_partial_cancel_cannot_take_clean_open_order_only_path_in_scope_wave(reply):
    bot = _PlanBot()
    order = dict(_order("partial"), id="x1", qty=0.7, _working_partial=True)
    wave = hsl_live.OrdinaryScopeWave(
        "cancel",
        "wave",
        object(),
        (),
        float("inf"),
        {id(order): (SYMBOL, "long")},
    )
    wave.submitted.append(order)
    assert not wave.acknowledge(bot, order, reply)
    assert wave.confirmations == {"balance", "positions", "open_orders", "fills"}


@pytest.mark.parametrize(
    "reason",
    [
        "unproven_independent_cooldown",
        "unproven_own_cooldown",
        "independent_entry_cooldown",
        "reference_input_unavailable",
        "invalid_executable_price",
        "ambiguous_objective",
        "ambiguous_allocation",
        "mixed_objectives",
        "missing_execution_basis",
        "merged_wel_level",
    ],
)
def test_native_partial_unavailable_diagnostic_contract(reason):
    inputs = _entry(before=60_001)
    output = compute(pbr, inputs)
    details = dict(symbol_idx=0, pside="long", is_entry=True, reason=reason)
    output["diagnostics"]["warnings"] = [{"partial_fill_unavailable": details}]
    assert _validate(inputs, output) == output["orders"]
    details["reason"] = "unknown"
    with pytest.raises(FatalBotException, match="invalid partial fill warning"):
        _validate(inputs, output)


@pytest.mark.parametrize(
    "role",
    [
        "close_auto_reduce_wel_long",
        "close_auto_reduce_twel_long",
        "close_panic_long",
        "close_unstuck_long",
    ],
)
@pytest.mark.parametrize("churn", [True, False])
def test_protective_limit_partial_requires_exact_reconciliation_and_full_confirmation(role, churn):
    bot = _bot()
    bot._order_churn_gate_enabled_for_connector = churn
    inputs = _close()
    group = inputs["partial_fills"][0]
    group["orders"] = [dict(group["orders"][0], order_type=role)]
    (actual,) = _working(bot, inputs)
    assert actual["qty"] == 0.3 and actual["_working_partial"]
    assert not actual.get("_partial_keep_eligible")
    desired = dict(actual, qty=0.29)
    del desired["_working_partial"]
    assert reconciler.apply_order_match_tolerance(bot, [actual], [desired]) == (
        [actual],
        [desired],
        0,
    )
    assert executor.write_confirmation_surfaces(
        bot, actual, "cancel", result={"id": actual["id"]}
    ) == {"balance", "positions", "open_orders", "fills"}
    with pytest.raises(hsl_live.OrdinaryPlanDeferred):
        _reconcile([actual], [dict(actual, keep_order_ref=actual["id"])])


@pytest.mark.parametrize("churn", [True, False])
def test_changed_partial_forbids_sibling_substitution_only_on_affected_branch(churn):
    bot = _bot()
    bot._order_churn_gate_enabled_for_connector = churn
    (partial,) = _working(bot, _entry())
    sibling = {k: v for k, v in partial.items() if not k.startswith("_")}
    sibling.update(id="other", price=100.01)
    residual = dict(sibling, qty=0.69, price=100.0)
    other_symbol = dict(sibling, symbol="ETH/USDT:USDT")
    other_leg = dict(sibling, side="sell", reduce_only=True, pb_order_type="close_grid_long")
    cancel, create, skipped = reconciler.apply_order_match_tolerance(
        bot,
        [partial, sibling, other_symbol, other_leg],
        [residual, dict(other_symbol, price=100.0), dict(other_leg, price=100.0)],
    )
    assert cancel == [partial, sibling]
    assert create == [residual]
    assert skipped == 2


@pytest.mark.parametrize("churn", [True, False])
def test_partial_without_original_amount_needs_confirmation_but_cannot_bind(churn):
    bot = _bot()
    bot._order_churn_gate_enabled_for_connector = churn
    _working(bot, _entry())
    del bot.open_orders[SYMBOL][0]["amount"]
    (actual,) = reconciler.snapshot_actual_orders(bot)[SYMBOL]
    assert actual["_working_partial"] and actual["qty"] == 0.7
    assert not actual.get("_partial_keep_eligible")
    with pytest.raises(hsl_live.OrdinaryPlanDeferred):
        _reconcile([actual], [dict(actual, keep_order_ref=actual["id"])])


@pytest.mark.parametrize("timestamp", [None, 0, 60_000])
def test_position_delta_alone_cannot_bypass_cooldown(timestamp):
    inputs = _entry()
    output = compute(pbr, inputs)
    inputs["partial_fills"][0]["orders"][0]["last_fill_ms"] = timestamp
    assert all(o["qty"] < 0 for o in _validate(inputs, compute(pbr, inputs)))
    with pytest.raises(FatalBotException, match="entry cooldown"):
        _validate(inputs, output)


def _repriced_ema():
    inputs = _entry()
    symbol = inputs["symbols"][0]
    for side in ("long", "short"):
        symbol[side]["strategy_params"] = dict(
            base_qty_fraction=0.1, ema_span_0_minutes=10.0, ema_span_1_minutes=20.0,
            offset_base=0.01, inventory_offset_exposure_coefficient=0.0,
        )
    symbol["long"]["bot_params"]["risk_entry_cooldown_minutes"] = 0
    symbol["long"]["position"]["price"] = 99
    for ema in symbol["emas"]["m1"]["close"]:
        ema[1] = 100.02
    inputs["global"]["strategy_kind"] = "ema_anchor"
    inputs["partial_fills"][0]["orders"][0].update(
        order_type="entry_ema_anchor_long", price=99, fill_price=99,
        original_qty=1.01, remaining_qty=0.71,
    )
    return inputs


@pytest.mark.parametrize("churn", [True, False])
def test_repriced_ema_tolerance_applies_only_to_the_credited_source(churn):
    bot = _bot()
    bot._order_churn_gate_enabled_for_connector = churn
    bot.live_value = lambda key: 0.0002
    inputs = _repriced_ema()
    output = compute(pbr, inputs)
    (entry,) = [o for o in _validate(inputs, output) if o["qty"] > 0]
    assert entry["residual_order_ref"] == "x1" and "keep_order_ref" not in entry
    assert (entry["qty"], entry["price"]) == (0.71, 99.01)
    (actual,) = _working(bot, inputs)
    (ideal,) = _convert(bot, [entry])
    cancel, create = _reconcile([actual], [ideal])
    assert cancel == [actual] and create == [ideal]
    sibling = dict(actual, id="sibling")
    match = reconciler.apply_order_match_tolerance
    assert match(bot, [sibling, actual], create) == ([sibling], [], 1)
    assert match(bot, [sibling], create) == ([sibling], create, 0)
    # No exemption when gross cost rises, the price moves too far, leaves
    # differ, or the execution route, eligibility or role changed.
    for changes in [
        dict(price=99.02), dict(price=98.99), dict(qty=0.71001),
        dict(type="market"), dict(_partial_keep_eligible=False),
        dict(pb_order_type="entry_grid_normal_long"),
    ]:
        other = dict(actual, **changes)
        assert match(bot, [other], create) == ([other], create, 0)
    # A missing source leaves a regular, admissible new order.
    assert _reconcile([], [ideal]) == ([], [ideal])
    inputs["symbols"][0]["long"]["bot_params"]["risk_entry_cooldown_minutes"] = 1.0
    assert not [o for o in _validate(inputs, compute(pbr, inputs)) if o["qty"] > 0]
    with pytest.raises(FatalBotException, match="entry cooldown"):
        _validate(inputs, output)


@pytest.mark.parametrize("changes", [
    dict(residual_order_ref="unknown"), dict(keep_order_ref="x1"),
    dict(qty=0.72), dict(execution_type="market"),
])
def test_repriced_reference_is_validated_atomically(changes):
    inputs = _repriced_ema()
    output = compute(pbr, inputs)
    next(o for o in output["orders"] if o["qty"] > 0).update(changes)
    with pytest.raises(FatalBotException):
        _validate(inputs, output)


@pytest.mark.parametrize("churn", [True, False])
def test_repriced_close_price_tolerance_respects_loss_gate(churn):
    inputs = _repriced_ema()
    symbol = inputs["symbols"][0]
    symbol["long"]["position"] = dict(size=0.7, price=100)
    group = inputs["partial_fills"][0]
    group["position_before"] = dict(size=1, price=100)
    group["orders"][0].update(
        order_type="close_ema_anchor_long", price=101.02, fill_price=101.02,
        original_qty=0.99, remaining_qty=0.69,
    )
    bot = _bot(size=0.7)
    bot._order_churn_gate_enabled_for_connector = churn
    bot.live_value = lambda key: 0.0002
    (close,) = [o for o in _validate(inputs, compute(pbr, inputs)) if o["qty"] < 0]
    assert close["residual_order_ref"] == "x1"
    cancel, create = _reconcile(_working(bot, inputs), _convert(bot, [close]))
    match = reconciler.apply_order_match_tolerance
    assert match(bot, cancel, create) == ([], [], 1)
    bot._loss_gate_enabled = lambda: True
    assert match(bot, cancel, create) == (cancel, create, 0)


@pytest.mark.parametrize("min_qty", [0.01, 0.4])
def test_loss_trim_can_bind_exact_leaves_after_allocation(min_qty):
    inputs = _repriced_ema()
    symbol = inputs["symbols"][0]
    symbol["exchange"]["min_qty"] = min_qty
    symbol["long"]["position"] = dict(size=1.7, price=110)
    group = inputs["partial_fills"][0]
    group["position_before"] = dict(size=2.0, price=110)
    group["orders"][0].update(
        order_type="close_ema_anchor_long", price=101.03, fill_price=101.03,
        original_qty=0.46, remaining_qty=0.16,
    )
    inputs["global"].update(loss_gate_enabled=True, loss_gate_max_drawdown_fraction=0.0014)
    output = compute(pbr, inputs)
    (allocation,) = output["diagnostics"]["close_allocations"]
    assert allocation["outcome"] == "trimmed"
    assert allocation["proposed_qty"] == -0.69
    assert (allocation["keep_order_ref"], allocation["final_qty"]) == ("x1", -0.16)
    (close,) = [o for o in _validate(inputs, output) if o["qty"] < 0]
    bot = _bot(1.7)
    assert _reconcile(_working(bot, inputs), _convert(bot, [close])) == ([], [])
    for change in (
        dict(outcome="blocked"), dict(outcome="admitted"),
        dict(keep_order_ref="unknown"), dict(final_qty=-0.15),
    ):
        output["diagnostics"]["close_allocations"] = [dict(allocation, **change)]
        with pytest.raises(FatalBotException, match="close allocation"):
            _validate(inputs, output)
