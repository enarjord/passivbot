"""Memoized realized-loss memory input stays exactly equal to a full fresh replay."""
import json
import random
from copy import deepcopy

import pytest

import live.realized_facts as realized_facts
import passivbot as module
from fill_events_manager import PNL_SOURCE_SYNTHETIC_DEGRADED, FillEvent, FillEventsManager
from passivbot import FatalBotException
from test_fill_refresh_reuse import ready
from test_realized_loss_gate import (
    _RiskCache,
    _assert_unavailable_memory,
    _make_bot_with_events,
)

BASE_MS = 1_700_000_000_000


def _event(identity, timestamp, net, *, symbol="A/USDT:USDT", pside="long", side="sell",
           qty=1.0, start=None, pnl_status="complete", pnl_source="authoritative"):
    raw = []
    if start is not None:
        raw = [{"source": "fetch_my_trades", "data": {
            "id": identity, "side": side, "amount": abs(qty), "price": 100.0,
            "info": {"startPosition": str(start)},
        }}]
    return FillEvent.from_dict({
        "id": identity, "timestamp": timestamp, "symbol": symbol, "side": side,
        "qty": qty, "price": 100.0, "pnl": net, "fee_paid": -0.01,
        "pb_order_type": "close_grid_long", "client_order_id": f"order-{identity}",
        "position_side": pside, "raw": raw, "pnl_status": pnl_status,
        "pnl_source": pnl_source,
    })


def _tape(seed, count=120):
    rng = random.Random(seed)
    timestamp = BASE_MS
    events = []
    for index in range(count):
        if rng.random() > 0.35:  # Frequent same-timestamp cohorts.
            timestamp += rng.choice((1, 500, 60_000, 180_000))
        symbol = rng.choice(("A/USDT:USDT", "B/USDT:USDT", "C/USDT:USDT"))
        pside = rng.choice(("long", "short"))
        events.append(_event(f"{seed}-{index:04d}", timestamp, rng.uniform(-10.0, 6.0),
                             symbol=symbol, pside=pside))
    # One raw position chain proves order inside a same-time pair block.
    events += [_event(f"{seed}-z-first", timestamp, -4.0, symbol="Z/USDT:USDT", side="sell",
                      qty=1.0, start=3.0),
               _event(f"{seed}-a-next", timestamp, 1.5, symbol="Z/USDT:USDT", side="buy",
                      qty=2.0, start=2.0)]
    return sorted(events, key=lambda event: event.timestamp)


def _bot(events, origin):
    bot = _make_bot_with_events([])
    manager = bot._pnls_manager
    manager._events = list(events)
    manager.get_events.side_effect = (
        lambda **kwargs: FillEventsManager.get_events(manager, **kwargs)
    )
    manager.cache = _RiskCache(covered_start_ms=1, history_scope="all",
                               oldest_event_ts=min(event.timestamp for event in events))
    manager.get_history_scope.side_effect = manager.cache.get_history_scope
    bot._realized_memory_origin_ms = origin
    clock = [events[-1].timestamp + 60_000]
    bot.get_exchange_time = lambda: clock[0]
    return bot, manager, clock


def _reference(bot):
    """The pre-memo full replay: fresh canonical facts and payload every call."""
    now_ms = int(bot.get_exchange_time())
    span = bot.config["bot"]["portfolio"]["risk"]["loss_realization"]["memory_ema_span_minutes"]
    origin = bot._realized_memory_origin_ms
    events = bot._pnls_manager.get_events(start_ms=origin, end_ms=now_ms)
    # A public raw read on a reference row must not materialize the live tape.
    ordered = realized_facts.canonical_realized_facts(deepcopy(events))
    payload = json.dumps({
        "start": origin, "now": now_ms, "known_origin": origin == 0,
        "memory_ema_span_minutes": span, "fills": list(ordered.fills),
    }, allow_nan=False)
    memory = json.loads(module.pbr.realized_memory_v9(payload))
    memory["ordering_reasons"] = list(ordered.reasons)
    memory["ambiguous_cohort_count"] = ordered.ambiguous_cohort_count
    memory["proven_pair_chain_count"] = ordered.proven_pair_chain_count
    return payload, memory


@pytest.fixture
def spies(monkeypatch):
    calls = {"canonical": 0, "payloads": []}
    canonical = realized_facts.canonical_realized_facts
    native = module.pbr.RealizedMemoryReplay

    def counted(events, **kwargs):
        calls["canonical"] += 1
        return canonical(events, **kwargs)

    def captured(payload):
        calls["payloads"].append(payload)
        return native(payload)

    monkeypatch.setattr(realized_facts, "canonical_realized_facts", counted)
    monkeypatch.setattr(module.pbr, "RealizedMemoryReplay", captured)
    return calls


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("known_origin", [True, False], ids=["origin-zero", "unknown-prefix"])
def test_memoized_memory_equals_full_replay_across_history_changes(seed, known_origin, spies):
    events = _tape(seed)
    origin = 0 if known_origin else events[3].timestamp
    bot, manager, clock = _bot(events, origin)
    config = bot.config["bot"]["portfolio"]["risk"]["loss_realization"]
    rng = random.Random(seed)
    middle = events[len(events) // 2]

    def append():
        manager._events = manager._events + [
            _event(f"{seed}-new", manager._events[-1].timestamp + 1, -3.0)]

    def backfill():
        manager._events = sorted(
            manager._events + [_event(f"{seed}-old", middle.timestamp, -7.0, symbol="B/USDT:USDT")],
            key=lambda event: event.timestamp)

    def replace_one():
        index = rng.randrange(len(manager._events))
        old = manager._events[index]
        manager._events = list(manager._events)
        manager._events[index] = _event(old.id, old.timestamp, old.pnl - 2.5,
                                        symbol=old.symbol, pside=old.position_side)

    def remove_one():
        removed = len(manager._events) // 3
        manager._events = [e for i, e in enumerate(manager._events) if i != removed]

    def equal_value_copy():
        manager._events = [FillEvent.from_dict(event.to_dict()) for event in manager._events]

    def move_origin():
        bot._realized_memory_origin_ms = manager._events[5].timestamp

    def change_span():
        config["memory_ema_span_minutes"] = 11.0

    steps = [
        ("initial", None, True),
        ("idle", None, False),
        ("idle-again", None, False),
        ("append", append, True),
        ("idle-after-append", None, False),
        ("backfill", backfill, True),
        ("replace", replace_one, True),
        ("remove", remove_one, True),
        ("equal-value-copy", equal_value_copy, True),
        ("origin", move_origin, True),
        ("span", change_span, True),
        ("idle-final", None, False),
    ]
    observed = []
    for name, mutate, rebuilds in steps:
        if mutate is not None:
            mutate()
        clock[0] += rng.choice((1, 59_999, 60_000, 600_000))
        builds = len(spies["payloads"])
        before = spies["canonical"]
        memory = bot._get_realized_loss_memory()
        assert spies["canonical"] - before == (1 if rebuilds else 0), name
        # The reference shares the canonical spy; count it after the memo path.
        payload, expected = _reference(bot)
        if rebuilds and name != "append":
            assert spies["payloads"][builds:] == [payload], name
        else:
            assert len(spies["payloads"]) == builds, name
        assert memory == expected, name
        assert bot._realized_loss_memory_diagnostics is memory
        observed.append(memory)
    assert observed[0]["proven_pair_chain_count"] == 1
    assert observed[0]["ambiguous_cohort_count"] >= 1
    assert len({memory["fills"] for memory in observed}) > 2


def test_returned_memory_cannot_mutate_cached_input(spies):
    bot, _, _ = _bot(_tape(7), 0)
    first = bot._get_realized_loss_memory()
    snapshot = deepcopy(first)
    first["ordering_reasons"].append("tampered")
    first["drawdown"] = -1.0
    first["fills"] = 0
    second = bot._get_realized_loss_memory()
    assert spies["canonical"] == 1
    assert second == snapshot and second is not first
    assert second["ordering_reasons"] is not first["ordering_reasons"]


def test_replaced_manager_with_same_events_rebuilds(spies):
    events = _tape(8)
    bot, _, _ = _bot(events, 0)
    bot._get_realized_loss_memory()
    replacement, _, _ = _bot(events, 0)
    bot._pnls_manager = replacement._pnls_manager
    bot._get_realized_loss_memory()
    assert spies["canonical"] == 2


def test_disabled_consumer_releases_memo(spies):
    bot, _, _ = _bot(_tape(12), 0)
    bot._get_realized_loss_memory()
    assert bot._realized_memory_inputs_memo is not None
    bot._orchestrator_uses_realized_pnl = lambda: False
    assert bot._get_realized_loss_memory() is None
    assert bot._realized_memory_inputs_memo is None


def test_stub_events_are_never_memoized(spies):
    from test_realized_loss_gate import _make_fill_event

    row = _make_fill_event(-10.0)
    bot = _make_bot_with_events([row])
    assert bot._get_realized_loss_memory()["drawdown"] == 10.0
    row.pnl = -20.0  # Mutable stand-ins carry no identity proof.
    assert bot._get_realized_loss_memory()["drawdown"] == 20.0
    assert spies["canonical"] == 2
    assert getattr(bot, "_realized_memory_inputs_memo", None) is None


@pytest.mark.parametrize("unsafe", ["pending", "degraded", "coverage", "unconfirmed", "missing"])
def test_unavailable_paths_run_every_cycle_and_are_never_cached(unsafe, spies):
    events = _tape(9)
    bot, manager, clock = _bot(events, 0)
    healthy = bot._get_realized_loss_memory()
    memo = bot._realized_memory_inputs_memo
    clock[0] += 60_000
    restore = {}
    if unsafe == "pending":
        manager._events = events + [_event("pending", clock[0] - 1, 0.0, pnl_status="pending",
                                           pnl_source="pending")]
        reason = "pending_realized_pnl"
    elif unsafe == "degraded":
        manager._events = events + [_event("degraded", clock[0] - 1, 0.0,
                                           pnl_source=PNL_SOURCE_SYNTHETIC_DEGRADED)]
        reason = "degraded_realized_pnl"
    elif unsafe == "coverage":
        restore["cache"] = manager.cache
        manager.cache = _RiskCache(covered_start_ms=1, history_scope="all",
                                   oldest_event_ts=events[0].timestamp,
                                   known_gaps=[{"start_ts": events[0].timestamp + 1,
                                                "end_ts": events[-1].timestamp,
                                                "retry_count": 3, "reason": "fetch_failed",
                                                "confidence": 0.0}])
        manager.get_history_scope.side_effect = manager.cache.get_history_scope
        reason = "fill_history_coverage_unavailable"
    elif unsafe == "unconfirmed":
        bot._authoritative_pending_confirmations = {"fills": 2}
        reason = "fills_unconfirmed"
    else:
        restore["manager"] = manager
        bot._pnls_manager = None
        reason = "missing_fill_manager"
    # Coverage and confirmation gaps leave the tape unchanged: a would-be hit.
    same_tape = unsafe in ("coverage", "unconfirmed")
    _assert_unavailable_memory(bot, reason)
    assert bot._realized_loss_memory_diagnostics == {"now": clock[0], "drawdown": None, "unavailable_reason": reason}
    # Unavailability is never cached. A matching memo survives; a superseded tape
    # or a missing manager releases it.
    assert bot._realized_memory_inputs_memo is (memo if same_tape else None)
    assert spies["canonical"] == 1
    manager._events = events
    if "cache" in restore:
        manager.cache = restore["cache"]
        manager.get_history_scope.side_effect = manager.cache.get_history_scope
    if "manager" in restore:
        bot._pnls_manager = restore["manager"]
    bot._authoritative_pending_confirmations = {}
    recovered = bot._get_realized_loss_memory()
    assert spies["canonical"] == (1 if same_tape else 2)
    assert recovered == _reference(bot)[1]
    assert recovered["fills"] == healthy["fills"]


def test_canonical_failure_is_not_cached(spies):
    events = _tape(10)
    bot, manager, _ = _bot(events, 0)
    bot._get_realized_loss_memory()
    memo = bot._realized_memory_inputs_memo
    twin = events[-1]
    conflicting = _event(twin.id, twin.timestamp, twin.pnl + 1.0, symbol=twin.symbol,
                         pside=twin.position_side, side=twin.side, qty=twin.qty)
    manager._events = events + [conflicting]
    for _ in range(2):
        with pytest.raises(realized_facts.RealizedFactsError):
            bot._get_realized_loss_memory()
    # One attempted suffix collides, then both attempts canonicalize in full.
    assert spies["canonical"] == 4
    assert memo is not None and bot._realized_memory_inputs_memo is None


def test_invalid_producer_output_stays_fatal_and_is_not_committed(monkeypatch):
    events = _tape(11)
    bot, _, _ = _bot(events, 0)
    from types import SimpleNamespace
    monkeypatch.setattr(module.pbr, "RealizedMemoryReplay",
                        lambda payload: SimpleNamespace(at=lambda now: "[]"))
    with pytest.raises(FatalBotException):
        bot._get_realized_loss_memory()
    assert getattr(bot, "_realized_memory_inputs_memo", None) is None


@pytest.mark.asyncio
async def test_unchanged_fill_refresh_preserves_identity_and_reuses_input(tmp_path, spies):
    manager = await ready(tmp_path)
    open_event = manager.get_events()[0]
    manager.fetcher.events = [dict(id="close", timestamp=open_event.timestamp + 60_000,
                                   symbol="A/USDT:USDT", side="sell", qty=-2.0, price=90.0,
                                   pnl=-20.0, pb_order_type="close", position_side="long",
                                   client_order_id="close", raw=[])]
    await manager.refresh()
    # The next unchanged refresh replays once more and proves the fixed point.
    await manager.refresh()
    assert manager._empty_refresh_proof is not None
    tape = manager.get_events()
    bot = _make_bot_with_events([])
    bot._pnls_manager = manager
    bot._assert_pnl_history_coverage_for_risk = lambda **kwargs: None
    bot._realized_memory_origin_ms = 0
    bot.get_exchange_time = lambda: tape[-1].timestamp + 120_000
    first = bot._get_realized_loss_memory()
    assert first["fills"] == 2 and first["drawdown"] > 0
    assert spies["canonical"] == 1

    # Re-fetching only exact duplicates republishes the same frozen objects.
    for _ in range(2):
        await manager.refresh()
        assert all(a is b for a, b in zip(manager.get_events(), tape, strict=True))
        assert bot._get_realized_loss_memory() == first
    assert spies["canonical"] == 1

    manager.fetcher.events = [dict(id="late", timestamp=tape[-1].timestamp + 1,
                                   symbol="A/USDT:USDT", side="buy", qty=1.0, price=80.0,
                                   pnl=0.0, pb_order_type="entry", position_side="long",
                                   client_order_id="late", raw=[])]
    await manager.refresh()
    second = bot._get_realized_loss_memory()
    assert spies["canonical"] == 2
    assert second == _reference(bot)[1]
    assert second["fills"] == 3

@pytest.mark.parametrize("kind", ["later", "same_time", "duplicate", "backfill"])
def test_extension_requires_a_disjoint_later_cohort(kind, spies):
    events = _tape(14)
    bot, manager, clock = _bot(events, BASE_MS)
    bot._get_realized_loss_memory()
    old = bot._realized_memory_inputs_memo
    last = events[-1].timestamp
    if kind == "later":
        # Discovered after the query, but strictly after the last known fill.
        extra = [_event("a", last + 1, -8), _event("b", last + 1, 5),
                 _event("c", last + 2, 1)]
    elif kind == "duplicate":
        extra = [events[-1]]
    else:
        extra = [_event("new", last if kind == "same_time" else last - 1, -7)]
    manager._events = events + extra
    for now in [last + 120_000, last + 10, last + 600_000]:
        clock[0] = now
        assert bot._get_realized_loss_memory() == _reference(bot)[1]
    assert len(spies["payloads"]) == (1 if kind == "later" else 2)
    assert json.loads(old.replay.at(last))["fills"] == old.fill_count


def test_rejected_extension_does_not_publish_candidate(monkeypatch):
    from types import SimpleNamespace
    events = _tape(15)
    bot, manager, clock = _bot(events, BASE_MS)
    native = module.pbr.RealizedMemoryReplay

    def broken_extension(payload):
        return SimpleNamespace(
            at=native(payload).at,
            extend_later=lambda fills, now: SimpleNamespace(at=lambda cutoff: "{}"),
        )

    monkeypatch.setattr(module.pbr, "RealizedMemoryReplay", broken_extension)
    bot._get_realized_loss_memory()
    manager._events = events + [_event("later", clock[0], -2)]
    with pytest.raises(FatalBotException):
        bot._get_realized_loss_memory()
    assert bot._realized_memory_inputs_memo is None
    monkeypatch.setattr(module.pbr, "RealizedMemoryReplay", native)
    assert bot._get_realized_loss_memory() == _reference(bot)[1]


@pytest.mark.parametrize("append", [False, True])
def test_mutated_ordering_evidence_invalidates_checkpoint(append):
    events = _tape(14, count=0) + [_event("later", BASE_MS + 1, 0.01)]
    bot, _, clock = _bot(events, BASE_MS)
    clock[0] = BASE_MS
    assert bot._get_realized_loss_memory()["proven_pair_chain_count"] == 1
    info = events[1].raw[0]["data"]["info"]
    info["startPosition"] = "9"
    clock[0] += int(append)
    result = bot._get_realized_loss_memory()
    assert result == _reference(bot)[1]
    assert result["drawdown"] == pytest.approx(4.01)
    assert result["proven_pair_chain_count"] == 0
    info["startPosition"] = "2"
    assert bot._get_realized_loss_memory() == _reference(bot)[1]


def test_mutated_duplicate_evidence_in_appended_block_fails_closed():
    events = [_event("first", BASE_MS, -2.0)]
    bot, manager, _ = _bot(events, BASE_MS)
    bot._get_realized_loss_memory()
    later = _event("later", BASE_MS + 1, 1.0, start=3.0)
    twin = deepcopy(later)
    manager._events = events + [later, twin]
    assert bot._get_realized_loss_memory() == _reference(bot)[1]
    twin.raw[0]["data"]["info"]["startPosition"] = "9"
    with pytest.raises(realized_facts.RealizedFactsError, match="conflicting"):
        bot._get_realized_loss_memory()
    assert bot._realized_memory_inputs_memo is None


def test_repeated_fill_queries_preserve_compaction_and_detect_materialization(monkeypatch):
    from fill_events_manager import _CompactFillRaw, _stored_fill_raw

    events = _tape(14, count=0)
    bot, manager, clock = _bot(events, BASE_MS)
    initial = bot._get_realized_loss_memory()
    later = _event("later", clock[0], 0.01)
    _ = later.raw
    stored = [_stored_fill_raw(row) for row in events]
    assert all(type(raw) is _CompactFillRaw for raw in stored)
    with monkeypatch.context() as patch:
        def unexpected_expansion(self):
            pytest.fail("unchanged compact ordering evidence was decompressed")
        patch.setattr(_CompactFillRaw, "expand", unexpected_expansion)
        assert bot._get_realized_loss_memory() == initial
        manager._events = events + [later]
        assert bot._get_realized_loss_memory()["fills"] == 3
    assert all(_stored_fill_raw(row) is raw for row, raw in zip(events, stored))
    info = events[1].raw[0]["data"]["info"]
    assert bot._get_realized_loss_memory() == _reference(bot)[1]
    info["startPosition"] = "9"
    assert bot._get_realized_loss_memory() == _reference(bot)[1]
    assert bot._realized_loss_memory_diagnostics["proven_pair_chain_count"] == 0


def test_quality_proof_covers_only_the_unchanged_frozen_prefix(monkeypatch):
    from dataclasses import replace

    events = _tape(12)
    bot, manager, clock = _bot(events, 0)
    checked = []
    check = bot._assert_no_pending_pnl_events

    def trace(rows, **kwargs):
        checked.append(len(rows))
        return check(rows, **kwargs)

    monkeypatch.setattr(bot, "_assert_no_pending_pnl_events", trace)
    assert bot._get_realized_loss_memory() == _reference(bot)[1]
    assert bot._get_realized_loss_memory() == _reference(bot)[1]
    manager._events.append(_event("more", clock[0] - 1, -2))
    assert bot._get_realized_loss_memory() == _reference(bot)[1]
    assert checked == [len(events), 0, 1]
    manager._events[0] = replace(events[0], pnl_status="pending")
    _assert_unavailable_memory(bot, "pending_realized_pnl")
    assert checked[-1] == len(events) + 1


def test_non_string_quality_evidence_cannot_enter_frozen_checkpoint():
    from dataclasses import replace

    class MutableStatus:
        value = "complete"

        def __str__(self):
            return self.value

    status = MutableStatus()
    events = _tape(13)
    events[0] = replace(events[0], pnl_status=status)
    bot, _, _ = _bot(events, 0)
    assert bot._get_realized_loss_memory() is not None
    assert getattr(bot, "_realized_memory_inputs_memo", None) is None
    status.value = "pending"
    _assert_unavailable_memory(bot, "pending_realized_pnl")
