"""Reconcile synthetic exchange snapshots without carrying a replacement queue."""

from types import SimpleNamespace

import passivbot_rust as pbr
import pytest

from live import executor, reconciler
from live.freshness import FreshnessLedger
from passivbot import Passivbot
from test_realized_close_admission import _bind, native  # noqa: F401
from test_order_churn_cancel_first import (
    _PlanBot,
    _capture_close_capacity_snapshot,
    _limit_close,
    execution_shell,  # noqa: F401
)


SYMBOL = "BTC/USDT:USDT"


class GridBot(_PlanBot):
    exchange = "fake"
    _account_invalidation_generation = 0
    _snapshot_actual_orders = Passivbot._snapshot_actual_orders
    _reconcile_symbol_orders = Passivbot._reconcile_symbol_orders
    _annotate_order_deltas = Passivbot._annotate_order_deltas
    _apply_mode_filters = Passivbot._apply_mode_filters
    _apply_order_match_tolerance = Passivbot._apply_order_match_tolerance
    _sort_orders_at_market_prices = Passivbot._sort_orders_at_market_prices
    order_was_recently_updated = Passivbot.order_was_recently_updated

    def __init__(self, rows, pside="long", hedge=True):
        super().__init__()
        self.hedge_mode = hedge
        self.positions = {SYMBOL: {pside: {"size": 500 if pside == "long" else -500, "price": 100}}}
        self.PB_modes = {"long": {}, "short": {}}
        self.price_steps = {SYMBOL: 0.01}
        self.qty_steps = {SYMBOL: 1}
        self._get_exchange_fee_fractions = lambda symbol: (0.0002, 0.0005)
        self.live_value = {
            "order_match_tolerance_fraction": 0.0002,
            "max_n_creations_per_batch": 1,
        }.__getitem__
        self.recent_order_executions = []
        self.fetched_open_orders = list(rows)
        self.open_orders = {SYMBOL: list(rows)}
        ledger = FreshnessLedger()
        self._ensure_freshness_ledger = lambda: ledger
        _capture_close_capacity_snapshot(self, ledger)

    async def plan(self, targets):
        return await reconciler.calc_orders_to_cancel_and_create_from_ideal(
            self,
            {SYMBOL: targets},
            sort_prices={SYMBOL: 100},
            collect_fresh_entry_eligibility=False,
        )


def grid(pside="long"):
    sign = 1 if pside == "long" else -1
    marker = pbr.order_type_snake_to_id(f"close_grid_{pside}")
    old, targets = [], []
    for i, qty in enumerate([101, 98, 102, 98, 101]):
        price = 100 + sign * (i + 2)
        order = dict(_limit_close(str(i), pside=pside), price=price, qty=100)
        old.append(
            dict(
                order,
                id=str(i + 1),
                custom_id=f"0x{marker:04x}{i:08x}",
                amount=100,
                remaining=100,
                filled=0,
            )
        )
        targets.append(dict(order, price=round(price + sign * 0.01, 2), qty=qty))
    return old, targets


@pytest.mark.parametrize("pside", ["long", "short"])
@pytest.mark.parametrize("hedge", [False, True])
async def test_rebuilds_each_step_from_confirmed_rows(pside, hedge):
    rows, targets = grid(pside)
    for step in range(10):
        bot = GridBot(rows[::-1], pside, hedge)
        cancels, creates = await bot.plan(targets)
        assert len(cancels) + len(creates) == 1
        if step % 2 == 0:
            (old,) = cancels
            if step < 4:
                assert old["price"] in (103, 105, 97, 95)
            rows = [row for row in rows if row["id"] != old["id"]]
        else:
            (new,) = creates
            assert new in targets
            rows.append(
                dict(
                    new,
                    id=f"new-{step}",
                    filled=0,
                    amount=new["qty"],
                    remaining=new["qty"],
                    custom_id=f"0x{pbr.order_type_snake_to_id(new['pb_order_type']):04x}{step + 10:08x}",
                )
            )
        assert 390 <= sum(o["qty"] for o in rows) <= 500
    assert await GridBot(rows, pside, hedge).plan(targets) == ([], [])


@pytest.mark.parametrize(
    "case",
    [
        "withdrawn",
        "role",
        "partial",
        "residual",
        "panic",
        "loss",
        "loss_gate",
        "away",
        "ambiguous",
        "smaller_position",
        "unconfirmed",
        "optimistic",
        "wrong_side",
    ],
)
async def test_unproven_grid_keeps_normal_reconciliation(case):
    rows, targets = grid()
    bot = GridBot(rows)
    if case == "withdrawn":
        targets.pop()
    elif case == "role":
        targets[0]["pb_order_type"] = "close_trailing_long"
    elif case == "partial":
        rows[0].update(filled=1, remaining=99)
    elif case == "residual":
        targets[0]["residual_order_ref"] = "1"
    elif case == "panic":
        targets[0].update(pb_order_type="close_panic_long", execution_priority="risk_critical")
    elif case == "loss":
        bot.positions[SYMBOL]["long"]["price"] = 102
    elif case == "loss_gate":
        bot._loss_gate_enabled = lambda: True  # allocation missing
    elif case == "away":
        targets[0]["price"] += 0.10
    elif case == "ambiguous":
        targets[1]["price"] = 102.0
    elif case == "smaller_position":
        bot.positions[SYMBOL]["long"]["size"] = 499
    elif case == "unconfirmed":
        bot._authoritative_pending_confirmations = {"open_orders": 2}
    elif case == "optimistic":
        bot.fetched_open_orders.pop()
    elif case == "wrong_side":
        rows[0]["side"] = "buy"
    cancels, creates = await bot.plan(targets)
    assert len(cancels) == 5
    assert {id(o) for o in creates} == {id(o) for o in targets}


@pytest.mark.parametrize("missing", [False, True])
async def test_pending_fill_history_does_not_drain_confirmed_grid(missing, execution_shell):
    rows, targets = grid()
    if missing:
        rows.pop(1)
    bot = GridBot(rows)
    bot._authoritative_pending_confirmations = {"fills": bot._ensure_freshness_ledger().epoch + 1}
    cancels, creates = await bot.plan(targets)
    await executor.execute_order_plan(bot, cancels, creates)
    if missing:
        assert not bot.cancelled
        assert bot.created == [targets[1]]
    else:
        assert len(bot.cancelled) == 1
        assert not bot.created


async def test_interruption_and_new_intent_after_first_cancel(execution_shell):
    rows, targets = grid()
    bot = GridBot(rows)
    cancels, creates = await bot.plan(targets)
    await executor.execute_order_plan(bot, cancels, creates)
    assert bot.cancelled == cancels and len(cancels) == 1
    assert not bot.created
    rows = [row for row in rows if row["id"] != cancels[0]["id"]]

    # An unrelated reducer takes the only create slot. The next plan still
    # supplies the missing level, without retiring any other grid order.
    bot = GridBot(rows)
    cancels, creates = await bot.plan(targets)
    reducer = dict(
        _limit_close("unstuck"),
        symbol="ETH/USDT:USDT",
        pb_order_type="close_unstuck_long",
        execution_priority="risk_critical",
    )
    await executor.execute_order_plan(bot, cancels, [reducer, *creates])
    assert bot.created == [reducer] and not bot.cancelled
    assert len(creates) == 1
    assert await GridBot(rows).plan(targets) == ([], creates)
    withdrawn, new = await GridBot(rows).plan([])
    assert len(withdrawn) == 4 and not new


@pytest.mark.parametrize("kind", ["inflight", "reserved"])
async def test_unresolved_write_does_not_free_a_grid_slot(kind):
    rows, targets = grid()
    rows.pop(1)
    bot = GridBot(rows)
    if kind == "inflight":
        reconciler.register_inflight_create(bot, targets[1])
    else:
        attempt = SimpleNamespace(
            symbol=SYMBOL, pside="long", client_id="pending", exchange_id="", unstuck=False
        )
        bot._create_failure_guard = SimpleNamespace(realized_close_attempts={"pending": attempt})
    assert await bot.plan(targets) == ([], [])
    assert await GridBot(rows).plan(targets) == ([], [targets[1]])


def test_confirmed_nearby_levels_and_exact_duplicates(monkeypatch):
    monkeypatch.setattr(reconciler, "_utc_ms", lambda: 10_000)
    rows, _ = grid()
    bot = GridBot(rows)
    recent = dict(rows[0], execution_timestamp=9_000)
    bot.recent_order_executions = [recent]
    assert bot.order_was_recently_updated(dict(recent, price=102.01)) == 0
    assert bot.order_was_recently_updated(dict(recent, qty=101)) == 0
    assert bot.order_was_recently_updated(dict(recent, price=102.00000000001)) == 14_000
    assert bot.order_was_recently_updated(recent) == 14_000


@pytest.mark.parametrize(
    "kind", ["missing", "conflict", "partial", "pending", "fills", "ambiguous", "entry"]
)
def test_uncertain_or_unrelated_create_retains_bounded_delay(kind, monkeypatch):
    monkeypatch.setattr(reconciler, "_utc_ms", lambda: 10_000)
    rows, _ = grid()
    bot = GridBot(rows)
    recent = dict(rows[0], execution_timestamp=9_000)
    bot.recent_order_executions = [recent]
    new = dict(recent, price=102.01)
    if kind == "missing":
        bot.fetched_open_orders.clear()
    elif kind == "conflict":
        rows[0]["custom_id"] = "other"
    elif kind == "partial":
        rows[0].update(filled=1, remaining=99)
    elif kind == "pending":
        bot._authoritative_pending_confirmations = {"positions": 2}
    elif kind == "fills":
        bot._authoritative_pending_confirmations = {"fills": 2}
    elif kind == "ambiguous":
        bot.recent_order_executions.insert(0, dict(recent, id=None, execution_timestamp=8_000))
    elif kind == "entry":
        for row in (recent, new, rows[0]):
            row.update(side="buy", reduce_only=False)
    assert bot.order_was_recently_updated(new) > 0
    monkeypatch.setattr(reconciler, "_utc_ms", lambda: 25_000)
    assert bot.order_was_recently_updated(new) == 0


@pytest.mark.parametrize("spending", [True, False])
async def test_loss_gate_requires_zero_loss_for_all_levels(spending, native):
    rows, targets = grid()
    bot = GridBot(rows)
    bot._loss_gate_enabled = lambda: True
    bot._realized_loss_memory_diagnostics = {"now": 1000}
    for i, order in enumerate(targets):
        order["loss"] = int(spending and i == 0)
    _bind(bot, targets, symbols=(SYMBOL,))
    cancels, creates = await bot.plan(targets)
    assert (len(cancels), len(creates)) == ((5, 5) if spending else (1, 0))


async def test_tolerance_cannot_spend_another_levels_replacement_quantity():
    rows, targets = grid()
    # Keeping 100 for a requested 99.99 would leave a shortfall at the last slot.
    targets[0]["qty"] = 99.99
    # A previous reduction has freed one unit. The expansion needs 1.01.
    rows[1].update(qty=99, amount=99, remaining=99)
    bot = GridBot(rows)
    bot.qty_steps[SYMBOL] = 0.01
    for index in (1, 2, 3):
        targets[index].update(qty=rows[index]["qty"], price=rows[index]["price"])
    targets[4]["qty"] = 101.01
    cancels, creates = await bot.plan(targets)
    assert [row["id"] for row in cancels] == ["1"]
    assert not creates


async def test_staged_changes_leave_entries_and_other_side_untouched():
    rows, targets = grid()
    entry = dict(
        _limit_close("entry"), side="buy", reduce_only=False, pb_order_type="entry_grid_normal_long"
    )
    other = dict(_limit_close("other", pside="short"), pb_order_type="close_unstuck_short")
    cancels, creates = await GridBot(rows).plan([*targets, entry, other])
    assert len(cancels) == 1
    assert creates == [entry, other]


async def test_ambiguous_request_reserves_missing_level_until_retry_window_ends(monkeypatch):
    rows, targets = grid()
    rows.pop(1)
    bot = GridBot(rows)
    bot.recent_order_executions = [dict(targets[1], execution_timestamp=1000, qty=80)]
    monkeypatch.setattr(reconciler, "_utc_ms", lambda: 15_999)
    assert await bot.plan(targets) == ([], [])
    monkeypatch.setattr(reconciler, "_utc_ms", lambda: 16_000)
    assert await bot.plan(targets) == ([], [targets[1]])


async def test_connector_recovery_precedes_grid_changes():
    rows, targets = grid()
    bot = GridBot(rows)
    bot.cca = SimpleNamespace(
        ordinary_create_recovery=SimpleNamespace(blocks_order=lambda order: True)
    )
    assert await bot.plan(targets) == ([], [])
    assert len((await bot.plan([]))[0]) == len(rows)


async def test_normalized_hedge_rows_prove_grid_and_recent_level(monkeypatch):
    from exchanges.bitget import BitgetBot
    from test_bitget_uta_quantities import parse_order

    venue = BitgetBot.__new__(BitgetBot)
    venue.is_uta = venue.hedge_mode = True
    venue._record_live_margin_mode_from_payload = lambda _: None
    rows, targets = grid()
    orders = venue._normalize_open_orders(
        [
            parse_order(
                side="sell",
                posSide="long",
                qty=str(row["qty"]),
                price=str(row["price"]),
                orderId=row["id"],
                clientOid=row["custom_id"],
            )
            for row in rows
        ]
    )
    bot = GridBot(orders)
    bot.exchange = "bitget"
    bot._canonical_open_order_reduce_only = venue._canonical_open_order_reduce_only
    cancels, creates = await bot.plan(targets)
    assert len(cancels) == 1 and not creates
    monkeypatch.setattr(reconciler, "_utc_ms", lambda: 10_000)
    bot.recent_order_executions = [dict(rows[0], execution_timestamp=9_000)]
    assert bot.order_was_recently_updated(dict(targets[0], qty=100)) == 0
