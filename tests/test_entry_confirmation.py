"""Offline create, account refresh and guarded resubmission with a lagging exchange."""

from types import SimpleNamespace

import pytest

from live import entry_confirmation as confirmation, executor, hsl_live
from live.create_failure_guard import CreateFailureGuard
from live.event_bus import EventTypes, LiveEvent, ReasonCodes, format_console_event
from live.freshness import FreshnessLedger
from passivbot import Passivbot
from test_write_confirmation_scope import FULL, _WriteBot, _close, _limit

NOW = 1_800_000_000_000
ENTRY = dict(_limit(), custom_id="first")
SYMBOL = ENTRY["symbol"]
ROW = dict(ENTRY, id="venue", filled=0.0)
RETRY = dict(ENTRY, custom_id="second", qty=0.95, price=101.0)


@pytest.fixture
def bot(monkeypatch):
    b = _WriteBot()
    b.hedge_mode = b._config_hedge_mode = True
    b.clock = 0.0
    b.positions = {SYMBOL: {"long": {"size": 2.0}}}
    b._create_failure_guard = CreateFailureGuard()
    b.get_exchange_time = lambda: NOW + int(b.clock * 1000)
    monkeypatch.setattr(confirmation, "monotonic", lambda: b.clock)
    monkeypatch.setattr(confirmation, "utc_ms", lambda: b.get_exchange_time())
    monkeypatch.setattr(executor, "record_cancel_connector_admission", lambda *_: None)
    b.events = []
    b._emit_live_event = lambda *a, **kw: b.events.append(LiveEvent(*a, **kw))
    b.sent = []

    async def fetch(url, method):
        b.sent.append(url)
        return b.reply

    b.cca.fetch = fetch
    b.reply = {"id": "venue"}
    return b


@hsl_live.connector_write("create")
async def create(bot, order):
    return await bot.cca.fetch(order["custom_id"], method="POST")


@hsl_live.connector_write("cancel")
async def cancel(bot, order):
    return await bot.cca.fetch("cancel", method="DELETE")


def refresh(bot, *rows, fills=True):
    bot.ledger.begin_epoch()
    bot.open_orders = {SYMBOL: list(rows)}
    for surface in FULL if fills else FULL - {"fills"}:
        bot.ledger.stamp(surface, now_ms=bot.get_exchange_time())
    Passivbot._finalize_authoritative_refresh_consistency(bot, bot.ledger.surfaces_at_epoch())


def fill(qty, size, **kwargs):
    return SimpleNamespace(
        **{
            "symbol": SYMBOL,
            "position_side": "long",
            "side": "buy",
            "qty": qty,
            "psize": size,
            "client_order_id": "first",
            "timestamp": NOW,
            **kwargs,
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("seen", [False, True])
@pytest.mark.parametrize("fills", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
async def test_missing_ack_survives_successful_stale_reads_and_pending_fills(
    bot, seen, fills, sparse
):
    if not sparse:
        bot.reply.update(status="open", filled=0.0)
    await create(bot, ENTRY)
    if seen:
        refresh(bot, ROW)
    bot.clock = 1
    refresh(bot, fills=False)
    if not seen:
        assert set(bot._authoritative_pending_confirmations) == FULL
    for bot.clock in (129, 145, 300.99):
        refresh(bot, fills=fills)
        assert bot.ledger.surface_epoch("fills") < bot.ledger.epoch or fills
        assert (await create(bot, RETRY)).reason_code == ReasonCodes.ENTRY_ORDER_MISSING
    assert bot.sent == ["first"]
    (waiting,) = bot.events
    assert (waiting.event_type, waiting.status, waiting.symbol, waiting.pside) == (
        EventTypes.ENTRY_CONFIRMATION,
        "deferred",
        SYMBOL,
        "long",
    )
    bot.clock = 301
    refresh(bot, fills=fills)
    assert bot.events[-1].data["outcome"] == "expired"
    assert bot.events[-1].level == "warning"
    assert "age=300.0s" in format_console_event(bot.events[-1])
    await create(bot, RETRY)
    assert bot.sent == ["first", "second"]


@pytest.mark.asyncio
async def test_exact_reappearance_and_subsequent_disappearance(bot):
    await create(bot, ENTRY)
    refresh(bot)
    for row in (
        dict(ROW, id="another"),
        dict(ROW, custom_id="another"),
        dict(ROW, position_side="short"),
    ):
        refresh(bot, row)
        assert confirmation.blocked(bot, RETRY)
    refresh(bot, ROW)
    assert not confirmation.blocked(bot, RETRY)
    bot.clock = 3600
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    assert [event.data["outcome"] for event in bot.events] == ["waiting", "resting", "waiting"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply,blocked",
    [
        ({"id": "venue", "filled": 0, "status": "canceled"}, False),
        ({"id": "venue", "status": "canceled", "remaining": 1, "amount": 1}, False),
        ({"id": "venue"}, True),
        ({"id": "other", "filled": 0}, True),
        ({"id": "venue", "filled": 0, "info": {"cumExecQty": "0.5"}}, True),
        ({"id": "venue", "filled": 0.5}, True),
        (
            {
                "id": "venue",
                "filled": 0,
                "_passivbot_cancel_requires_full_authoritative_confirmation": True,
            },
            True,
        ),
    ],
)
async def test_only_exact_zero_fill_cancellation_resolves_missing_entry(bot, reply, blocked):
    await create(bot, ENTRY)
    refresh(bot)
    bot.reply = reply
    await cancel(bot, ROW)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY) is blocked


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", [False, True])
async def test_fill_must_reach_both_history_and_position(bot, partial):
    bot.reply.update(filled=0.4)
    await create(bot, ENTRY)
    if partial:
        bot.reply = {"id": "venue", "status": "canceled", "filled": 0.4}
        await cancel(bot, ROW)
    refresh(bot)
    events = [fill(0.4, 2.4)]
    if not partial:
        events.append(fill(0.6, 3.0, client_order_id="", raw=[{"data": {"order": "venue"}}]))
    confirmation.observe_fills(bot, events)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.positions[SYMBOL]["long"]["size"] = 2.4 if partial else 3.0
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)
    assert bot.events[-1].data["outcome"] == "confirmed"


@pytest.mark.asyncio
async def test_partial_or_unrelated_fill_does_not_clear_missing_remainder(bot):
    await create(bot, ENTRY)
    refresh(bot, dict(ROW, filled=0.4))
    refresh(bot)
    bot.positions[SYMBOL]["long"]["size"] = 3.0
    for events in (
        [fill(0.4, 2.4), fill(0.6, 3.0, client_order_id="other")],
        [fill(1.0, 3.0, raw=[{"data": {"order": "other"}}])],
        [fill(1.0, 3.0, symbol="OTHER")],
    ):
        confirmation.observe_fills(bot, events)
        refresh(bot)
        assert confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_scope_and_capacity_and_restart(bot, monkeypatch):
    await create(bot, ENTRY)
    refresh(bot)
    other = dict(RETRY, symbol="OTHER", custom_id="other")
    short = dict(RETRY, position_side="short", side="sell", custom_id="short")
    close = dict(_close(), custom_id="close")
    skipped = []
    monkeypatch.setattr(
        Passivbot, "_emit_execution_create_filter_event", lambda _, **kw: skipped.append(kw)
    )
    allowed = executor._filter_connector_deferred_creations(
        bot, Passivbot, [RETRY, other, short, close], None
    )
    assert allowed == [other, short, close]
    assert skipped[0]["reason_code"] == ReasonCodes.ENTRY_ORDER_MISSING
    for order in allowed:
        bot.reply = {"id": order["custom_id"]}
        await create(bot, order)
    assert bot.sent == ["first", "other", "short", "close"]
    bot.ledger = FreshnessLedger()
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot._create_failure_guard = CreateFailureGuard()
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_sparse_cancel_needs_distinct_covered_read_pairs(bot, monkeypatch):
    monkeypatch.setattr(confirmation, "utc_ms", lambda: NOW)
    await create(bot, ENTRY)
    # No observed zero-fill row before the cancellation.
    refresh(bot)
    await cancel(bot, ROW)
    bot.fetched_open_orders = []
    bot._pnls_manager = SimpleNamespace(
        get_coverage_status=lambda **kw: {"ready": True}, get_events=lambda **kw: []
    )
    bot.clock = 10
    bot._hsl_fill_capture_interval = (NOW + 1, NOW + 2)
    for _ in range(5):
        refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot._hsl_fill_capture_interval = (NOW + 3, NOW + 4)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot._hsl_fill_capture_interval = (NOW + 5, NOW + 6)
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_guard_rechecks_after_queueing_and_sink_failure_is_isolated(bot):
    await create(bot, ENTRY)
    refresh(bot, ROW)

    def fail(*args, **kwargs):
        raise RuntimeError("sink unavailable")

    bot._emit_live_event = fail

    @hsl_live.connector_write("create")
    async def queued(bot, order):
        refresh(bot)
        return await bot.cca.fetch(order["custom_id"], method="POST")

    assert (await queued(bot, RETRY)).reason_code == ReasonCodes.ENTRY_ORDER_MISSING
    assert bot.sent == ["first"]
    assert confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply", [{"status": "rejected"}, {}, {"id": "venue", "clientOrderId": "foreign"}]
)
async def test_unacknowledged_or_conflicting_reply_does_not_start_entry_hold(bot, reply):
    bot.reply = reply
    await create(bot, ENTRY)
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_another_order_cannot_discharge_missing_entry_on_same_side(bot):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    bot.reply = {"id": "different"}
    await create(bot, RETRY)
    refresh(bot, dict(RETRY, id="different", filled=0))
    assert confirmation.blocked(bot, RETRY)
    bot.reply = {"id": "different", "status": "canceled", "filled": 0}
    await cancel(bot, dict(RETRY, id="different"))
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_short_position_change_alone_does_not_confirm_entry(bot):
    short = dict(ENTRY, side="sell", position_side="short")
    bot.positions[SYMBOL]["short"] = {"size": -2.0}
    await create(bot, short)
    refresh(bot)
    bot.positions[SYMBOL]["short"]["size"] = -3.0
    refresh(bot)
    assert confirmation.blocked(bot, short)
    assert not confirmation.blocked(bot, ENTRY)
    confirmation.observe_fills(bot, [fill(-1.0, -3.0, position_side="short", side="sell")])
    refresh(bot)
    assert not confirmation.blocked(bot, short)


@pytest.mark.asyncio
@pytest.mark.parametrize("multiplier", [0.01, 1.0, 10.0])
@pytest.mark.parametrize("truncated", [True, False])
async def test_contract_quantity_reconciles_with_real_fill_replay(bot, multiplier, truncated):
    from fill_events_manager import compute_psize_pprice

    await create(bot, ENTRY)
    refresh(bot)
    tape = [dict(vars(fill(1.0, 0.0)), price=100.0, c_mult=multiplier)]
    initial = {} if truncated else {(SYMBOL, "long"): (2 * multiplier, 99.0)}
    compute_psize_pprice(tape, initial_state=initial)
    assert tape[0]["psize"] == pytest.approx((1 if truncated else 3) * multiplier)
    confirmation.observe_fills(bot, [SimpleNamespace(**tape[0])])
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.positions[SYMBOL]["long"]["size"] = 3.0
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_round_trip_and_overlapping_entries_need_their_own_fills(bot):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    bot.reply = {"id": "second-id"}
    await create(bot, RETRY)
    refresh(bot)
    tape = [
        fill(1.0, 3.0),
        fill(-1.0, 2.0, timestamp=NOW + 1, side="sell", client_order_id="exit"),
    ]
    confirmation.observe_fills(bot, tape)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    assert [e.identity[0] for e in bot._create_failure_guard.entry_confirmations.values()] == [
        "second-id"
    ]
    tape.append(fill(0.95, 2.95, timestamp=NOW + 2, client_order_id="second"))
    confirmation.observe_fills(bot, tape)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.positions[SYMBOL]["long"]["size"] = 2.95
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_slow_reply_does_not_exclude_early_fill(bot):
    async def delayed(*args, **kwargs):
        bot.clock += 120
        return bot.reply

    bot.cca.fetch = delayed
    await create(bot, ENTRY)
    refresh(bot)
    confirmation.observe_fills(bot, [fill(1.0, 3.0, timestamp=NOW + 10)], unchanged=True)
    bot.positions[SYMBOL]["long"]["size"] = 3.0
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_resting_partial_is_tracked_across_another_absence(bot):
    await create(bot, ENTRY)
    refresh(bot)
    for bot.clock in (10, 301):
        refresh(bot, dict(ROW, filled=0.4, remaining=0.6, amount=1.0))
        assert not confirmation.blocked(bot, RETRY)
    bot.clock = 302
    refresh(bot)
    assert (await create(bot, RETRY)).reason_code == ReasonCodes.ENTRY_ORDER_MISSING
    assert [event.data["outcome"] for event in bot.events] == ["waiting", "resting", "waiting"]


@pytest.mark.asyncio
@pytest.mark.parametrize("filled", [0.0, 0.4])
async def test_targeted_sparse_cancel_of_resting_order(bot, filled):
    await create(bot, ENTRY)
    row = dict(ROW, filled=filled, remaining=1.0 - filled, amount=1.0)
    refresh(bot, row)
    bot.reply = {"id": "venue", "status": None, "amount": None, "filled": None, "remaining": None}
    await cancel(bot, row)
    refresh(bot, fills=False)
    assert confirmation.blocked(bot, RETRY)
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 1, NOW + 2)
    if filled:
        confirmation.observe_fills(bot, [fill(filled, 2.0 + filled)])
        refresh(bot)
        assert confirmation.blocked(bot, RETRY)
        bot.positions[SYMBOL]["long"]["size"] += filled
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)
    await create(bot, RETRY)
    assert bot.sent == ["first", "cancel", "second"]


@pytest.mark.asyncio
async def test_fill_before_ack_reuses_history_and_wakes_idle_refresh(tmp_path, monkeypatch):
    from fill_events_manager import FillEventsManager
    from test_hsl_since_ms_coverage import _StubFetcher, _make_hsl_bot, _raw_fill

    fetcher = _StubFetcher(events=[_raw_fill("first", NOW)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(NOW - 3_600_000)
    manager.set_history_scope("window")
    fetcher.events = []
    b = _make_hsl_bot(manager, now_ms=NOW, hsl_enabled=False)
    b._create_failure_guard = CreateFailureGuard()
    ledger = b._ensure_freshness_ledger()
    ledger.begin_epoch()
    owner = hsl_live.Owner(b)
    clock = [100.0]
    owner._schedule_clock = lambda: clock[0]
    owner._next_history = 0.0
    order = dict(ENTRY, custom_id="cid-first")
    pending = confirmation.prepare(b, order)
    for clock[0] in (100.0, 105.0):
        owner._schedule_periodic_history(clock[0])
        assert await owner._fill_task
    assert owner._next_history == 165.0
    assert manager._empty_refresh_proof is not None
    confirmation.acknowledge(b, order, {"id": "venue"}, pending)
    ledger.begin_epoch()
    ledger.stamp("open_orders", now_ms=NOW)
    confirmation.reconcile(b)
    assert confirmation.blocked(b, RETRY)
    assert pending.filled == 0
    scans = []
    observe = confirmation.observe_fills

    def track_scan(bot, events, *, unchanged):
        scans.append(unchanged)
        observe(bot, events, unchanged=unchanged)

    monkeypatch.setattr(confirmation, "observe_fills", track_scan)
    clock[0] = 110.0
    owner._schedule_periodic_history(clock[0])
    assert owner._next_history == 115.0
    assert await owner._fill_task
    assert pending.filled == 1
    assert scans == [True]
    b.positions[SYMBOL] = {"long": {"size": 1.0}}
    ledger.begin_epoch()
    ledger.stamp("open_orders", now_ms=NOW)
    confirmation.reconcile(b)
    assert confirmation.blocked(b, RETRY)
    ledger.stamp("positions", now_ms=NOW)
    confirmation.reconcile(b)
    assert not confirmation.blocked(b, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("qty", [0.4, 1.0])
async def test_fill_racing_sparse_cancel_requires_position(bot, qty):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    await cancel(bot, ROW)
    refresh(bot, fills=False)
    assert (await create(bot, RETRY)).reason_code == ReasonCodes.ENTRY_ORDER_MISSING
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 1, NOW + 2)
    confirmation.observe_fills(bot, [fill(qty, 2.0 + qty)])
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.positions[SYMBOL]["long"]["size"] = 2.0 + qty
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_contradictory_partial_row_cannot_settle_or_retire_tracking(bot):
    await create(bot, ENTRY)
    refresh(bot)
    row = dict(ROW, filled=0.4, remaining=0.1, amount=1.0)
    refresh(bot, row)
    assert confirmation.blocked(bot, RETRY)
    bot.clock = 301
    refresh(bot, row)
    assert bot.events[-1].data["outcome"] == "expired"
    bot.clock = 302
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_book_read_started_before_cancel_cannot_retire_tracking(bot):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    bot.ledger.begin_epoch()
    await cancel(bot, ROW)
    bot.open_orders = {SYMBOL: []}
    bot.ledger.stamp("open_orders", now_ms=NOW)
    confirmation.reconcile(bot)
    assert bot._create_failure_guard.entry_confirmations
    confirmation.observe_fills(bot, [fill(1.0, 3.0)])
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_one_way_blocks_opposite_entry_but_not_close(bot):
    bot.hedge_mode = False
    await create(bot, ENTRY)
    refresh(bot)
    short = dict(RETRY, position_side="short", side="sell")
    assert (await create(bot, short)).reason_code == ReasonCodes.ENTRY_ORDER_MISSING
    assert not confirmation.blocked(bot, _close())
    assert not confirmation.blocked(bot, dict(short, symbol="OTHER"))
    assert bot.sent == ["first"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["pending_cancel", "canceling", "cancelling", "PendingCancel"])
@pytest.mark.parametrize("filled", [0.0, 0.4])
async def test_cancel_in_progress_is_not_terminal(bot, status, filled):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    bot.reply = dict(id="venue", filled=filled, status=status)
    await cancel(bot, ROW)
    if filled:
        confirmation.observe_fills(bot, [fill(filled, 2.4)])
        bot.positions[SYMBOL]["long"]["size"] = 2.4
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing_status", "remaining", "older", "bybit"])
async def test_partial_cancel_requires_consistent_terminal_quantity(bot, case):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    bot.reply = dict(id="venue", status="canceled", filled=0.4)
    if case == "missing_status":
        bot.reply.pop("status")
    elif case == "remaining":
        bot.reply.update(amount=1.0, remaining=0.2)
    elif case == "older":
        bot.reply.update(filled=0.8)
        await cancel(bot, ROW)
        bot.reply = dict(bot.reply, filled=0.4)
    else:
        bot.reply.update(info={"orderStatus": "PartiallyFilledCanceled", "cumExecQty": "0.4"})
    await cancel(bot, ROW)
    confirmation.observe_fills(bot, [fill(0.4, 2.4)])
    bot.positions[SYMBOL]["long"]["size"] = 2.4
    refresh(bot)
    assert confirmation.blocked(bot, RETRY) is (case != "bybit")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["expired", "canceled"])
async def test_terminal_create_with_partial_fill_needs_position_and_tape(bot, status):
    bot.reply = dict(id="venue", status=status, filled=0.4, amount=1.0, remaining=0.6)
    assert not bot.did_create_order(bot.reply)
    await create(bot, ENTRY)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    confirmation.observe_fills(bot, [fill(0.4, 2.4)])
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.positions[SYMBOL]["long"]["size"] = 2.4
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("venue", ["hyperliquid", "kucoin", "lighter", "already_gone"])
@pytest.mark.parametrize("filled", [0.0, 0.4])
async def test_sparse_cancel_target_bound_by_connector(bot, venue, filled, monkeypatch):
    from exchanges.hyperliquid import HyperliquidBot
    from exchanges.kucoin import KucoinBot

    monkeypatch.setattr(confirmation, "utc_ms", lambda: NOW)
    await create(bot, ENTRY)
    row = dict(ROW, filled=filled, remaining=1.0 - filled, amount=1.0)
    refresh(bot, row)
    if venue == "kucoin":
        bot.did_cancel_order = KucoinBot.did_cancel_order.__get__(bot)
        bot.reply = dict(id=None, info={"data": {"cancelledOrderIds": ["venue"]}})
    elif venue == "lighter":
        from unittest.mock import AsyncMock
        import ccxt.async_support as ccxt
        from exchanges.lighter import AsyncLighter

        connector = AsyncLighter.__new__(AsyncLighter)
        connector.fetch_open_orders = AsyncMock(return_value=[])
        monkeypatch.setattr(ccxt.lighter, "cancel_order", AsyncMock())
        monkeypatch.setattr("exchanges.lighter.asyncio.sleep", AsyncMock())
        bot.reply = await connector.cancel_order("venue", SYMBOL)
        assert bot.reply["_passivbot_cancel_requires_full_authoritative_confirmation"]
    else:
        bot.did_cancel_order = HyperliquidBot.did_cancel_order.__get__(bot)
        bot.reply = dict(id=None, status="success")
        if venue == "already_gone":
            bot.reply["_passivbot_cancel_requires_full_authoritative_confirmation"] = True
    await cancel(bot, row)
    refresh(bot, fills=False)
    assert confirmation.blocked(bot, RETRY)
    tape = [fill(filled, 2.4)] if filled else []
    if filled:
        confirmation.observe_fills(bot, tape)
        bot.positions[SYMBOL]["long"]["size"] = 2.4
    bot.fetched_open_orders = []
    bot._pnls_manager = SimpleNamespace(
        get_coverage_status=lambda **kw: {"ready": True}, get_events=lambda **kw: tape
    )
    for n in range(1, 4):
        bot.clock = n * 5
        bot._hsl_fill_capture_interval = (NOW + n * 1000, NOW + n * 1000 + 1)
        refresh(bot)
        expected = venue == "already_gone" or (venue == "lighter" and n < 3)
        assert confirmation.blocked(bot, RETRY) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("known", [True, False])
async def test_position_baseline_distinguishes_earlier_fill_from_late_report(bot, known):
    # A can execute after the position read but just before submitting B.
    # An already accounted trade can also carry a timestamp ahead of our clock.
    first = fill(1.0, 2.0, id="a", timestamp=NOW + (10_500 if known else 9_500))
    if known:
        confirmation.observe_fills(bot, [first])
    refresh(bot)
    bot.clock = 10
    second = dict(ENTRY, custom_id="second")
    bot.reply = {"id": "B"}
    await create(bot, second)
    refresh(bot, dict(second, id="B", filled=0.0))
    bot.clock = 30
    tape = [first, fill(1.0, 3.0, id="b", timestamp=NOW + 29_000, client_order_id="second")]
    confirmation.observe_fills(bot, tape)
    bot.positions[SYMBOL]["long"]["size"] = 3.0
    refresh(bot)
    assert confirmation.blocked(bot, RETRY) is (not known)
    if not known:
        bot.positions[SYMBOL]["long"]["size"] = 4.0
        refresh(bot)
        assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["fills", "positions"])
async def test_pending_confirmation_cannot_settle_fill(bot, surface):
    await create(bot, ENTRY)
    refresh(bot)
    confirmation.observe_fills(bot, [fill(1.0, 3.0)])
    bot.positions[SYMBOL]["long"]["size"] = 3.0
    bot._request_authoritative_confirmation(surface, min_epoch=bot.ledger.epoch + 2)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_split_decimal_fills_can_settle_back_to_flat(bot):
    bot.positions = {}
    await create(bot, dict(ENTRY, qty=0.3))
    refresh(bot)
    confirmation.observe_fills(bot, [
        fill(0.1, 0.1),
        fill(0.2, 0.3),
        fill(-0.3, 0.0, side="sell", client_order_id="exit"),
    ])
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("filled", [0.0, 0.4])
async def test_reappearance_after_sparse_cancel_rearms_on_next_absence(bot, filled):
    await create(bot, ENTRY)
    row = dict(ROW, filled=filled, amount=1.0, remaining=1.0 - filled)
    refresh(bot, row)
    await cancel(bot, row)
    refresh(bot, fills=False)
    assert confirmation.blocked(bot, RETRY)
    for bot.clock in (10, 301):
        refresh(bot, row)
        assert not confirmation.blocked(bot, RETRY)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    assert [event.data["outcome"] for event in bot.events] == ["waiting", "resting", "waiting"]


@pytest.mark.asyncio
@pytest.mark.parametrize("initial", [0.0, 0.1])
@pytest.mark.parametrize("cancel_first", [False, True])
async def test_sparse_cancel_respects_larger_partial_seen_on_book(bot, initial, cancel_first):
    await create(bot, ENTRY)
    row = dict(ROW, filled=initial, amount=1.0, remaining=1.0 - initial)
    refresh(bot, row)
    if cancel_first:
        await cancel(bot, row)
    bot.clock = 1
    refresh(bot, dict(row, filled=0.4, remaining=0.6))
    # A subsequent stale book row cannot lower the observed execution.
    bot.clock = 2
    refresh(bot, dict(row, filled=0.2, remaining=0.8))
    if not cancel_first:
        await cancel(bot, row)
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 3000, NOW + 4000)
    confirmation.observe_fills(bot, [fill(0.2, 2.2)])
    bot.positions[SYMBOL]["long"]["size"] = 2.2
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    assert (await create(bot, RETRY)).reason_code == ReasonCodes.ENTRY_ORDER_MISSING
    bot.clock = 10
    bot._hsl_fill_capture_interval = (NOW + 8000, NOW + 9000)
    confirmation.observe_fills(bot, [fill(0.2, 2.2), fill(0.2, 2.4)])
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.positions[SYMBOL]["long"]["size"] = 2.4
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)
    assert bot.sent == ["first", "cancel"]


@pytest.mark.asyncio
async def test_sparse_cancel_cannot_use_fill_fetch_started_before_reply(bot):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    bot.clock = 2
    await cancel(bot, ROW)
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 1000, NOW + 4000)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot._hsl_fill_capture_interval = (NOW + 4001, NOW + 5000)
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "venue, raw, expected_status",
    [
        ("gate", dict(contract="BTC_USDT", size=1, left=1, status="finished",
                      finish_as="cancelled"), "canceled"),
        ("bitget", dict(state="cancel", size="1", baseVolume="0"), "canceled"),
        ("binance", dict(status="EXPIRED_IN_MATCH", origQty="1", executedQty="0"), "expired"),
        ("bybit", dict(orderStatus="PartiallyFilledCanceled", qty="1",
                       cumExecQty="0.4", leavesQty="0"), "closed"),
    ],
)
async def test_terminal_cancel_with_ccxt_raw_status(bot, venue, raw, expected_status):
    import ccxt
    from exchanges.gateio import GateIOBot

    await create(bot, ENTRY)
    refresh(bot, ROW)
    parser = getattr(ccxt, venue)()
    market = dict(
        id=raw.get("contract", "BTCUSDT"), symbol=SYMBOL, spot=False, swap=True,
        contract=True, type="swap", base="BTC", quote="USDT", settle="USDT",
        linear=True, inverse=False, precision={"amount": 0.1, "price": 0.1},
    )
    parser.markets_by_id = {market["id"]: [market]}
    if venue == "gate":
        bot.did_cancel_order = GateIOBot.did_cancel_order.__get__(bot)
        raw = dict(raw, id="venue")
    else:
        raw = dict(raw, orderId="venue", symbol=market["id"], side="Buy", orderType="Limit")
    bot.reply = parser.parse_order(dict(raw, price="100"), market)
    assert (bot.reply["status"], bot.reply["symbol"]) == (expected_status, SYMBOL)
    await cancel(bot, ROW)
    if venue == "bybit":
        refresh(bot)
        assert confirmation.blocked(bot, RETRY)
        confirmation.observe_fills(bot, [fill(0.4, 2.4)])
        bot.positions[SYMBOL]["long"]["size"] = 2.4
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["PendingCancel", "open", "failed", "filled", "PartiallyFilledCanceled"])
async def test_contradictory_terminal_zero_cannot_resolve_entry(bot, raw):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    bot.reply = dict(id="venue", status="canceled", filled=0.0, info={"orderStatus": raw})
    await cancel(bot, ROW)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("remainder", [0.2, 0.6])
async def test_lighter_removal_cannot_hide_fill_racing_partial_cancel(bot, remainder):
    await create(bot, ENTRY)
    row = dict(ROW, filled=0.4, remaining=0.6, amount=1.0)
    tape = [fill(0.4, 2.4)]
    confirmation.observe_fills(bot, tape)
    bot.positions[SYMBOL]["long"]["size"] = 2.4
    refresh(bot, row)
    bot.reply = dict(
        id="venue", status="success", _passivbot_cancel_confirmed_absent=True,
        _passivbot_cancel_requires_full_authoritative_confirmation=True,
    )
    await cancel(bot, row)
    bot.fetched_open_orders = []
    bot._pnls_manager = SimpleNamespace(
        get_coverage_status=lambda **kw: {"ready": True}, get_events=lambda **kw: tape
    )

    def read(n):
        bot.clock = n * 5
        bot._hsl_fill_capture_interval = (NOW + n * 1000, NOW + n * 1000 + 1)
        refresh(bot)

    for n in (1, 2):
        read(n)
        assert (await create(bot, RETRY)).reason_code == ReasonCodes.ENTRY_ORDER_MISSING
    tape.append(fill(remainder, 2.4 + remainder))
    confirmation.observe_fills(bot, tape)
    read(3)
    assert confirmation.blocked(bot, RETRY)
    bot.positions[SYMBOL]["long"]["size"] = 2.4 + remainder
    read(4)
    if remainder < 0.6:
        # A larger partial needs its own three covered pairs.
        assert confirmation.blocked(bot, RETRY)
        read(5)
        assert confirmation.blocked(bot, RETRY)
        read(6)
    assert not confirmation.blocked(bot, RETRY)
    assert bot.sent == ["first", "cancel"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gap",
    [
        "ambiguous", "ambiguous_with_position", "conflict", "missing", "coverage",
        "book_conflict", "stale_position",
    ],
)
async def test_lighter_partial_requires_three_consistent_covered_pairs(bot, gap):
    await create(bot, ENTRY)
    row = dict(ROW, filled=0.4, remaining=0.6, amount=1.0)
    refresh(bot, row)
    bot.reply = dict(
        id="venue", status="success", _passivbot_cancel_confirmed_absent=True,
        _passivbot_cancel_requires_full_authoritative_confirmation=True,
    )
    await cancel(bot, row)
    partial = fill(0.4, 2.4)
    bot.fetched_open_orders = []
    bot._pnls_manager = SimpleNamespace(
        get_coverage_status=lambda **kw: {"ready": ready}, get_events=lambda **kw: tape
    )
    for n in range(1, 7):
        ready = n != 3 or gap != "coverage"
        tape = [partial]
        size = 2.4
        if n == 3:
            if gap == "missing":
                tape = []
            elif gap in ("ambiguous", "ambiguous_with_position"):
                tape.append(fill(0.1, 2.5, client_order_id=""))
                if gap == "ambiguous_with_position":
                    size = 2.5
            elif gap == "conflict":
                tape = [fill(0.4, 2.4, raw=[{"data": {"order": "other"}}])]
            elif gap == "stale_position":
                size = 2.0
        bot.clock = n * 5
        # update_pnls observes the current tape before the account is reconciled.
        confirmation.observe_fills(bot, tape)
        bot.positions[SYMBOL]["long"]["size"] = size
        # Each pair includes a new fetch started since the preceding sighting.
        now = bot.get_exchange_time()
        bot._hsl_fill_capture_interval = (now - 1000, now - 1)
        bot.fetched_open_orders = (
            [dict(row, custom_id="other")] if gap == "book_conflict" and n == 3 else []
        )
        refresh(bot, *bot.fetched_open_orders)
        assert confirmation.blocked(bot, RETRY) is (n < 6)


@pytest.mark.asyncio
@pytest.mark.parametrize("filled", [0.0, 0.4])
async def test_second_sparse_cancel_needs_another_fill_fetch(bot, filled):
    await create(bot, ENTRY)
    row = dict(ROW, filled=filled, amount=1.0, remaining=1.0 - filled)
    refresh(bot, row)
    bot.clock = 2
    await cancel(bot, row)
    bot.clock = 3
    refresh(bot, row)
    bot.clock = 4
    bot._hsl_fill_capture_interval = (NOW + 3500, NOW + 3800)
    if filled:
        confirmation.observe_fills(bot, [fill(filled, 2.4)])
        bot.positions[SYMBOL]["long"]["size"] = 2.4
    refresh(bot, row)
    bot.clock = 6
    await cancel(bot, row)
    bot.clock = 7
    # Even a fetch completed after the reply can have started before it.
    bot._hsl_fill_capture_interval = (NOW + 5500, NOW + 6500)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.clock = 10
    bot._hsl_fill_capture_interval = (NOW + 8000, NOW + 9000)
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    "row",
    [
        dict(ROW, filled=1.0, amount=1.0, remaining=0.0),
        dict(ROW, filled=0.4, amount=1.0, remaining=0.1),
        dict(ROW, filled=0.6, amount=1.0, remaining=0.4),
    ],
)
async def test_cancel_cannot_override_new_execution_on_book(bot, explicit, row):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    if explicit:
        bot.reply = dict(id="venue", status="canceled", filled=0.0)
    await cancel(bot, ROW)
    bot.clock = 1
    refresh(bot, row)
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 3000, NOW + 4000)
    confirmation.observe_fills(bot, [fill(0.1, 2.1)])
    bot.positions[SYMBOL]["long"]["size"] = 2.1
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.clock = 10
    bot._hsl_fill_capture_interval = (NOW + 8000, NOW + 9000)
    confirmation.observe_fills(bot, [fill(0.1, 2.1), fill(0.9, 3.0)])
    bot.positions[SYMBOL]["long"]["size"] = 3.0
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_reappearing_order_needs_new_cancel_after_book_gap(bot):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    await cancel(bot, ROW)
    bot.clock = 1
    refresh(bot, fills=False)
    assert confirmation.blocked(bot, RETRY)
    bot.clock = 2
    refresh(bot, ROW)
    assert not confirmation.blocked(bot, RETRY)
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 3000, NOW + 4000)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_status, status",
    [
        ("canceled-too-much-slippage", "canceled"),
        ("canceled-self-trade", "canceled"),
        ("canceled-expired", "expired"),
        ("canceled-not-enough-liquidity", "canceled"),
        ("canceled-margin-not-allowed", "rejected"),
        ("canceled-position-not-allowed", "rejected"),
    ],
)
@pytest.mark.parametrize("filled", [0.0, 0.4])
async def test_lighter_terminal_create_tracks_execution_without_accepting_rejection(
    bot, raw_status, status, filled
):
    from exchanges.lighter import AsyncLighter, encode_client_id

    order = dict(ENTRY, custom_id="0x000100000001")
    parser = AsyncLighter()
    market = dict(
        id="1", symbol=SYMBOL, swap=True, spot=False, contract=True, type="swap",
        base="BTC", quote="USDC", settle="USDC", linear=True, inverse=False,
        precision={"amount": 0.1, "price": 0.1},
    )
    parser.markets_by_id = {"1": [market]}
    try:
        bot.reply = parser.parse_order(
            dict(
                market_index=1, order_id="123", status=raw_status,
                client_order_id=str(encode_client_id(order["custom_id"])),
                initial_base_amount="1.0", filled_base_amount=str(filled),
                remaining_base_amount=str(1.0 - filled), is_ask=False, price="100",
                type="limit", time_in_force="good-till-time",
            ),
            market,
        )
    finally:
        await parser.close()
    assert bot.reply["status"] == status
    assert not bot.did_create_order(bot.reply)
    assert executor.create_reply_reports_failure(bot.reply) is (not filled or status == "rejected")
    await create(bot, order)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY) is bool(filled)
    if filled:
        confirmation.observe_fills(bot, [fill(filled, 2.4, client_order_id=order["custom_id"])])
        refresh(bot)
        assert confirmation.blocked(bot, RETRY)
        bot.positions[SYMBOL]["long"]["size"] = 2.4
        refresh(bot)
        assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["closed_create", "open_create", "cancel", "history"])
@pytest.mark.parametrize("gap", [False, True])
async def test_lighter_removal_cannot_erase_larger_execution(bot, source, gap):
    higher = dict(ROW, filled=0.6, amount=1.0, remaining=0.4, status="canceled")
    if source in {"closed_create", "open_create"}:
        bot.reply = dict(higher, status="open" if source == "open_create" else "canceled")
    await create(bot, ENTRY)
    if source == "cancel":
        refresh(bot, ROW)
        bot.reply = higher
        await cancel(bot, ROW)
    if source == "history":
        confirmation.observe_fills(bot, [fill(0.6, 2.6)])
    tape = [fill(0.4, 2.4)]
    confirmation.observe_fills(bot, tape)
    bot.positions[SYMBOL]["long"]["size"] = 2.4
    if gap:
        refresh(bot)
    stale = dict(ROW, filled=0.4 if gap else 0.0, amount=1.0, remaining=0.6 if gap else 1.0)
    refresh(bot, stale)
    bot.reply = dict(
        id="venue", status="success", _passivbot_cancel_confirmed_absent=True,
        _passivbot_cancel_requires_full_authoritative_confirmation=True,
    )
    await cancel(bot, stale)
    bot.fetched_open_orders = []
    bot._pnls_manager = SimpleNamespace(
        get_coverage_status=lambda **kw: {"ready": True}, get_events=lambda **kw: tape
    )
    for n in range(1, 7):
        if n == 4:
            tape.append(fill(0.2, 2.6))
            confirmation.observe_fills(bot, tape)
            bot.positions[SYMBOL]["long"]["size"] = 2.6
        bot.clock = n * 5
        bot._hsl_fill_capture_interval = (NOW + n * 1000, NOW + n * 1000 + 1)
        refresh(bot)
        assert confirmation.blocked(bot, RETRY) is (n < 6)
        if n == 3:
            assert (await create(bot, RETRY)).reason_code == ReasonCodes.ENTRY_ORDER_MISSING
    assert "second" not in bot.sent


@pytest.mark.asyncio
@pytest.mark.parametrize("sparse", [True, False])
async def test_stale_zero_row_does_not_invalidate_known_partial_before_absence(bot, sparse):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    if not sparse:
        bot.reply = dict(id="venue", status="canceled", filled=0.4)
    await cancel(bot, ROW)
    confirmation.observe_fills(bot, [fill(0.4, 2.4)])
    bot.clock = 1
    refresh(bot, ROW)
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 3000, NOW + 4000)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.positions[SYMBOL]["long"]["size"] = 2.4
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_ambiguous_sighting_requires_new_fill_fetch_after_sparse_cancel(bot):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    await cancel(bot, ROW)
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 3000, NOW + 4000)
    refresh(bot, dict(ROW, custom_id="other"))
    bot.clock = 6
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.clock = 10
    bot._hsl_fill_capture_interval = (NOW + 8000, NOW + 9000)
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [0.0, 0.2])
async def test_cancel_below_observed_partial_requires_new_proof(bot, reported):
    await create(bot, ENTRY)
    row = dict(ROW, filled=0.4, remaining=0.6, amount=1.0)
    refresh(bot, row)
    bot.reply = dict(
        id="venue", status="canceled", filled=reported, amount=1.0, remaining=1.0 - reported
    )
    await cancel(bot, row)
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 3000, NOW + 4000)
    confirmation.observe_fills(bot, [fill(0.4, 2.4)])
    bot.positions[SYMBOL]["long"]["size"] = 2.4
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    confirmation.observe_fills(bot, [fill(0.4, 2.4), fill(0.6, 3.0)])
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.positions[SYMBOL]["long"]["size"] = 3.0
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [0.0, 0.4])
async def test_full_execution_supersedes_smaller_cancel_only_after_position_update(bot, reported):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    bot.reply = dict(id="venue", status="canceled", filled=reported)
    await cancel(bot, ROW)
    confirmation.observe_fills(bot, [fill(1.0, 3.0)])
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    bot.positions[SYMBOL]["long"]["size"] = 3.0
    refresh(bot)
    assert not confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
@pytest.mark.parametrize("remaining", [0.0, 0.5])
@pytest.mark.parametrize("post_only", [False, True])
async def test_inconsistent_resting_zero_is_not_a_post_only_exception(bot, remaining, post_only):
    if post_only:
        bot.time_in_force = "post_only"
    await create(bot, ENTRY)
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
    row = dict(ROW, status="open", amount=1.0, remaining=remaining, filled=0.0)
    refresh(bot, row)
    assert confirmation.blocked(bot, RETRY)
    await cancel(bot, row)
    bot.fetched_open_orders = []
    bot._pnls_manager = SimpleNamespace(
        get_coverage_status=lambda **kw: {"ready": True}, get_events=lambda **kw: []
    )
    for n in range(1, 4):
        bot.clock = n * 5
        now = bot.get_exchange_time()
        bot._hsl_fill_capture_interval = (now - 1000, now - 1)
        refresh(bot)
        assert confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_lagging_cancel_zero_cannot_override_tracked_partial(bot):
    await create(bot, ENTRY)
    refresh(bot, dict(ROW, filled=0.4, remaining=0.6, amount=1.0))
    refresh(bot, ROW)
    bot.recent_order_cancellations = [dict(ROW, execution_timestamp=executor._utc_ms())]
    bot.reply = dict(ROW, status="canceled", amount=1.0, remaining=0.0)
    assert not bot._ws_order_update_is_self_echo([bot.reply])
    await cancel(bot, ROW)
    assert set(bot._authoritative_pending_confirmations) == FULL
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)


@pytest.mark.asyncio
async def test_partial_cancel_target_cannot_establish_terminal_zero(bot):
    await create(bot, ENTRY)
    refresh(bot, ROW)
    bot.reply = dict(ROW, status="canceled", remaining=0.0, amount=1.0)
    await cancel(bot, dict(ROW, _working_partial=True))
    assert set(bot._authoritative_pending_confirmations) == FULL
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)
