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
    b.clock = 0.0
    b.positions = {SYMBOL: {"long": {"size": 2.0}}}
    b._create_failure_guard = CreateFailureGuard()
    b.get_exchange_time = lambda: NOW + int(b.clock * 1000)
    monkeypatch.setattr(confirmation, "monotonic", lambda: b.clock)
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
        ({"id": "venue", "remaining": 1, "amount": 1}, False),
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
    refresh(bot, ROW)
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
    refresh(bot, ROW)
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

    assert isinstance(await queued(bot, RETRY), executor.DeferredOrderCreation)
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
