import asyncio
from types import SimpleNamespace

import pytest

from live import executor
from live.event_bus import EventTypes, LiveEvent, ReasonCodes
from live.event_emitters import emit_live_cycle_completed
from live.freshness import FreshnessLedger
from live.ordinary_diagnostics import describe_ordinary_admission
from passivbot import Passivbot
from test_hsl_plan_receipts import planning_bot
from test_hsl_runtime import NOW


def test_ordinary_admission_preserves_account_clock_categories_in_monitor_event():
    now_ms = 20_000
    ledger = FreshnessLedger()
    ledger.stamp("balance", "private raw balance", now_ms=9_999)
    ledger.stamp("positions", ["private position"], now_ms=10_000)
    ledger.stamp("open_orders", ["private order"], now_ms=20_001)
    events = []
    bot = SimpleNamespace(
        freshness_ledger=ledger,
        _ensure_freshness_ledger=lambda: ledger,
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _authoritative_pending_confirmations={"positions": 1},
        _emit_live_event=lambda kind, **kwargs: events.append(LiveEvent(kind, **kwargs)),
    )

    detail = describe_ordinary_admission(
        bot, now_ms=now_ms, handoff="same_cycle", reason="current_account_inputs_unavailable",
        create_count=2, cancel_count=1,
    )
    emit_live_cycle_completed(
        bot, cycle_id="cy_1", loop_start_ms=now_ms, timings_ms={}, execution_owner="hsl",
        ordinary_admission=detail,
    )
    kind, _, payload = events[0].to_monitor_event()
    assert kind == EventTypes.CYCLE_COMPLETED
    assert payload["ordinary_admission"] == {
        "handoff": "same_cycle",
        "reason": "current_account_inputs_unavailable",
        "create_count": 2,
        "cancel_count": 1,
        "max_age_ms": 10_000,
        "receipts": [
            {"surface": "balance", "age_ms": 10_001, "clock_status": "stale", "confirmation_pending": False},
            {"surface": "positions", "age_ms": 10_000, "clock_status": "fresh", "confirmation_pending": True},
            {"surface": "open_orders", "age_ms": None, "clock_status": "invalid", "confirmation_pending": False},
        ],
    }
    assert "private" not in events[0].to_json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handoff, age_account, change_balance",
    [
        ("ready_at_entry", False, False),
        ("ready_at_entry", False, True),
        ("same_cycle", False, False),
        ("same_cycle", False, True),
        ("ready_at_entry", True, False),
        ("after_refresh_retry", True, True),
    ],
)
async def test_completed_cycle_records_rejected_ready_orders(
    monkeypatch,
    handoff,
    age_account,
    change_balance,
):
    monkeypatch.setattr("utils.utc_ms", lambda: NOW)
    bot, owner = planning_bot(empty=False)
    _, _, snapshot, wave = await owner._ordinary_plan()
    cancels = [{"symbol": "private cancellation"}]
    creates = [{"symbol": "private creation"}] * 2
    plan = (cancels, creates, snapshot, wave)
    pending = asyncio.get_running_loop().create_future()
    owner._ordinary = pending
    if handoff != "same_cycle":
        pending.set_result(plan)
    ledger = bot._ensure_freshness_ledger()
    surfaces = ("balance", "positions", "open_orders")
    if age_account:
        for surface in surfaces:
            ledger.stamp(surface, now_ms=NOW - 10_001)

    async def protect(**kwargs):
        if not pending.done():
            pending.set_result(plan)
        if change_balance and not age_account:
            bot.get_raw_balance = lambda: 999.0
        return False

    async def refresh(**kwargs):
        if age_account:
            for surface in surfaces:
                ledger.stamp(surface, now_ms=NOW)
            if change_balance:
                bot.get_raw_balance = lambda: 999.0
        return True

    writes = []

    async def execute(*orders):
        writes.append(orders)

    events = []
    bot._begin_live_event_cycle = lambda **kwargs: setattr(bot, "_live_event_current_cycle_id", "cy_1")
    bot._emit_live_event = lambda kind, **kwargs: events.append(LiveEvent(kind, **kwargs))
    bot.refresh_protective_authoritative_state = refresh
    bot.execute_order_plan_to_exchange = execute
    owner.protect = protect
    owner.remember_position = lambda: None
    owner.schedule_history = lambda: None
    owner.schedule_sources = lambda: None
    owner.schedule_account_reporting = lambda: None

    try:
        result = await owner.cycle()
        assert result["ordinary_executed"] is (not change_balance)
        assert writes == ([] if change_balance else [(cancels, creates)])
        [completed] = [event for event in events if event.event_type == EventTypes.CYCLE_COMPLETED]
        _, _, payload = completed.to_monitor_event()
        if change_balance or age_account:
            detail = payload["ordinary_admission"]
            assert detail["handoff"] == handoff
            assert detail["reason"] == (
                "raw_balance_changed"
                if change_balance
                else "current_account_inputs_unavailable"
            )
            assert detail["create_count"] == 2
            assert detail["cancel_count"] == 1
            assert {row["clock_status"] for row in detail["receipts"]} == {
                "stale" if age_account and not change_balance else "fresh"
            }
            assert "private" not in completed.to_json()
        else:
            assert "ordinary_admission" not in payload
    finally:
        task = owner._ordinary
        owner.cancel_inputs()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("scenario", ["mixed", "satisfied", "missing", "malformed"])
def test_create_skip_reports_only_proven_unmet_account_surfaces(scenario):
    events = []
    pending = {"positions": 2, "fills": 2, "balance": 1, "open_orders": 2, "private": 999}
    bot = SimpleNamespace(
        _authoritative_pending_confirmations=pending.copy(),
        _ensure_freshness_ledger=lambda: pytest.fail("diagnostics must not initialize a ledger"),
        _current_live_event_cycle_id=lambda: "cy_1",
        _emit_live_event=lambda kind, **kwargs: events.append(LiveEvent(kind, **kwargs)),
    )
    if scenario != "missing":
        ledger = bot.freshness_ledger = FreshnessLedger()
        for surface in ("positions", "fills", "balance", "open_orders"):
            epoch = 1 if scenario == "mixed" and surface in ("positions", "fills") else 2
            ledger.stamp(surface, "private", now_ms=NOW, epoch=epoch)
        if scenario == "malformed":
            ledger.surfaces["fills"].epoch = "private"
    wave = {}
    deferred = executor.DeferredOrderCreation(
        denial_stage="pre_transport", denial_predicate="close_quote_not_fresh"
    )
    executor._record_create_submission_skip(bot, Passivbot, {"symbol": "TEST"}, deferred, wave)
    [event] = events
    assert event.event_type == EventTypes.EXECUTION_CREATE_SKIPPED
    assert event.reason_code == ReasonCodes.STATE_CHANGE_DETECTED
    assert event.data["denial_predicate"] == "close_quote_not_fresh"
    if scenario in ("missing", "malformed"):
        assert "pending_confirmations" not in event.data
    else:
        expected = ["fills", "positions"] if scenario == "mixed" else []
        assert event.data["pending_confirmations"] == expected
    assert "private" not in event.to_json()
    assert bot._authoritative_pending_confirmations == pending
    assert wave["skipped_create"] == 1
