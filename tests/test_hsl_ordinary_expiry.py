"""Owner scheduling under repeated slow, successful account reads."""

import asyncio

import pytest

from live import hsl_live
from live.event_bus import EventTypes, LiveEvent, format_console_event
from passivbot import Passivbot
from test_hsl_late_ordinary import (
    NOW,
    SYMBOL,
    SYMBOLS,
    owner_handoff,
    start_preparation,
    stop_preparation,
)
from test_missing_ema_fix import _BundleReproBot


def install_close_fallback(fixture, oldest_ms):
    bot = fixture.bot
    source = _BundleReproBot(SYMBOL, close_mode="timeout")
    source.positions = bot.positions
    source._orchestrator_prev_close_ema = {
        SYMBOL: {10.0: (100.0, NOW), 20.0: (100.0, oldest_ms), 200**0.5: (100.0, NOW)}
    }

    async def load(symbols, modes):
        fixture.entered.set()
        await fixture.release.wait()
        bundle = await Passivbot._load_orchestrator_ema_bundle(source, [SYMBOL], source.PB_modes)
        bot._orchestrator_ema_bundle_allows_quote_retry = (
            source._orchestrator_ema_bundle_allows_quote_retry
        )
        bot._orchestrator_close_ema_valid_until_ms = source._orchestrator_close_ema_valid_until_ms
        return bundle

    bot._load_orchestrator_ema_bundle = load
    return source


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_ms", [0, 1])
@pytest.mark.parametrize("remaining_ms", [4_000, 12_000], ids=["original", "renewed"])
async def test_quote_handoff_respects_oldest_fallback_deadline(owner_handoff, extra_ms, remaining_ms):
    f = owner_handoff
    source = install_close_fallback(f, NOW - 600_000 + remaining_ms)
    task = await start_preparation(f)
    try:
        f.release.set()
        prepared = await task
        assert prepared.strategy.allow_quote_retry
        assert prepared.strategy.close_ema_valid_until_ms == NOW + remaining_ms
        # A later cache observation must not extend an existing preparation.
        source._orchestrator_prev_close_ema[SYMBOL][20.0] = (101.0, NOW)
        f.clock[0] += remaining_ms + extra_ms
        renewed = await f.bot.market_snapshot_provider.get_snapshots(SYMBOLS, max_age_ms=5000)
        result = await f.owner.cycle()
        if extra_ms:
            assert not result["ordinary_executed"] and not f.captures
            assert f.defers[-1]["defer_reason"] == "prepared_strategy_inputs_expired"
        else:
            assert result["ordinary_executed"]
            [(strategy, quotes, _)] = f.captures
            assert strategy is prepared.strategy and quotes == renewed
            assert strategy.m1_close_emas[SYMBOL][20.0] == 100.0
    finally:
        await stop_preparation(f.owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schedule", ["protective", "early_retry", "minute", "cache_only", "late_forager"]
)
async def test_owner_makes_progress_during_repeated_slow_reads(owner_handoff, schedule, monkeypatch):
    f = owner_handoff
    bot, owner = f.bot, f.owner
    if schedule in {"cache_only", "late_forager"}:
        bot._orchestrator_ema_bundle_allows_quote_retry = False
    else:
        install_close_fallback(f, NOW - 5_000)
    if schedule == "late_forager":
        # Fast-forward the bounded wait. The full two-second preparation
        # completes after that wait and before the next account read.
        monkeypatch.setattr(hsl_live, "_ORDINARY_RECOVERY_WAIT_SECONDS", 0)
        monkeypatch.setattr(hsl_live, "monotonic", lambda: (f.clock[0] - NOW) / 1000)
        load = bot._load_orchestrator_ema_bundle

        async def late_bundle(*args):
            result = await load(*args)
            f.clock[0] += 2000
            return result

        bot._load_orchestrator_ema_bundle = late_bundle
    if schedule != "early_retry":
        owner.protect = hsl_live.Owner.protect.__get__(owner)
        owner.report = lambda wave: None

    refresh = bot.refresh_protective_authoritative_state
    lag = 60_000 if schedule == "minute" else 12_000
    cycles = {"minute": 8, "late_forager": 40}.get(schedule, 30)
    rows, early = [], []

    async def delayed(**kwargs):
        if schedule == "late_forager":
            # Never finish the next full preparation inside the recovery
            # wait, even when the event loop drains all ready callbacks.
            f.release.clear()
        delay = lag if 1 <= len(rows) <= cycles else 500
        if schedule == "early_retry" and owner._ordinary is not None:
            f.clock[0] += 100
            delay -= 100
            await asyncio.wait((owner._ordinary,), timeout=1)
            assert owner._ordinary.done()
            early.append(f.clock[0])
        f.clock[0] += delay
        return await refresh(**kwargs)

    async def between(result):
        assert result["updated"]
        rows.append(result["ordinary_executed"])
        if rows[-1]:
            strategy, quotes, wave = f.captures[-1]
            # A pre-read handoff executed while the previous account was
            # current, before the next account refresh advanced the clock.
            assert all(quote.is_fresh(wave.captured_ms, 10_000) for quote in quotes.values())
            if schedule == "late_forager" and len(rows) <= cycles + 1:
                assert wave.captured_ms == f.clock[0] - lag
            assert owner._ordinary_expiries == 0
            if schedule not in {"cache_only", "late_forager"}:
                assert strategy.close_ema_valid_until_ms == NOW + 595_000
        if len(rows) >= cycles + 3:
            bot.stop_signal_received = True
            return
        f.release.set()
        if owner._ordinary is not None:
            await asyncio.wait((owner._ordinary,), timeout=1)
            assert owner._ordinary.done()

    bot.refresh_protective_authoritative_state = delayed
    bot._maybe_log_health_summary = bot._maybe_log_trailing_status = (
        bot._maybe_log_unstuck_status
    ) = lambda: None
    owner._wait_for_next_cycle = between
    await asyncio.wait_for(owner.run(), timeout=10)
    slow = rows[1 : cycles + 1]
    # A minute change during the late preparation can require another pass.
    window = 4 if schedule == "late_forager" else 3
    assert all(any(slow[i : i + window]) for i in range(len(slow) - window + 1))
    assert rows[-1] and owner._ordinary_deferral_count == 0
    if schedule == "early_retry":
        assert early
    elif schedule == "late_forager":
        assert sum(slow) == 13
    elif schedule == "protective":
        assert sum(slow) == 24
    else:
        assert sum(slow) == cycles // 2


@pytest.mark.asyncio
async def test_blocked_recovery_is_owned_and_does_not_hold_protection(owner_handoff, monkeypatch):
    f = owner_handoff
    owner = f.owner
    f.bot._orchestrator_ema_bundle_allows_quote_retry = False
    monkeypatch.setattr(hsl_live, "_ORDINARY_RECOVERY_WAIT_SECONDS", 0.01)
    task = await start_preparation(f)
    try:
        f.release.set()
        for _ in range(2):
            await owner._ordinary
            f.clock[0] += 12_000
            if owner._ordinary_expiries:
                f.release.clear()
            assert not (await asyncio.wait_for(owner.cycle(), 0.5))["ordinary_executed"]
        pending = owner._ordinary
        assert not pending.done()
        assert (await asyncio.wait_for(owner.cycle(), 0.5))["updated"]
        assert owner._ordinary is pending and f.events[-2:] == ["account", "protection"]
        f.release.set()
        await pending
        assert (await owner.cycle())["ordinary_executed"]
        assert not owner._ordinary_expiries
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
async def test_persistent_rollover_repeats_error_and_keeps_protection(owner_handoff, monkeypatch):
    f = owner_handoff
    owner, bot = f.owner, f.bot
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    alarms = []
    bot._emit_live_event = lambda name, **event: alarms.append(LiveEvent(name, **event))
    monkeypatch.setattr(hsl_live, "monotonic", lambda: (f.clock[0] - NOW) / 1000)
    task = await start_preparation(f)
    try:
        f.release.set()
        # Every recovery completes after the bounded wait, before the next slow read.
        monkeypatch.setattr(hsl_live, "_ORDINARY_RECOVERY_WAIT_SECONDS", 0)
        for _ in range(12):
            await owner._ordinary
            f.clock[0] += 60_000
            assert not (await owner.cycle())["ordinary_executed"]
            assert f.events[-2:] == ["account", "protection"]
        assert not f.captures and owner._ordinary_deferral_count == 0
        warnings = [e for e in alarms if e.event_type == EventTypes.ORDINARY_PLANNING_STARVED]
        assert [e.level for e in warnings] == ["warning", "error", "error"]
        assert all(e.reason_code == "prepared_inputs_expired" for e in warnings)
        assert warnings[0].data["deferral_count"] == 3
        assert [e.data["stalled_seconds"] for e in warnings] == [120, 300, 600]
        assert "ordinary planning starved" in format_console_event(warnings[1])
        await owner._ordinary
        assert (await owner.cycle())["ordinary_executed"]
        assert owner._ordinary_expiries == 0
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
async def test_slow_repreparation_cannot_renew_expiry_wait_by_aging_the_account(
    owner_handoff, monkeypatch
):
    f = owner_handoff
    bot, owner = f.bot, f.owner
    monkeypatch.setattr(hsl_live, "monotonic", lambda: (f.clock[0] - NOW) / 1000)
    load = bot._load_orchestrator_ema_bundle
    refresh = bot.refresh_protective_authoritative_state

    async def slow_bundle(*args):
        result = await load(*args)
        f.clock[0] += 48_000
        return result

    async def slow_account(**kwargs):
        f.clock[0] += 12_000
        return await refresh(**kwargs)

    bot._load_orchestrator_ema_bundle = slow_bundle
    task = await start_preparation(f)
    bot.refresh_protective_authoritative_state = slow_account
    owner.protect = hsl_live.Owner.protect.__get__(owner)
    owner.report = lambda wave: None
    try:
        f.release.set()
        alarms = []
        bot._emit_live_event = lambda name, **event: alarms.append(LiveEvent(name, **event))
        for _ in range(10):
            if owner._ordinary is not None:
                await owner._ordinary
            assert not (await owner.cycle())["ordinary_executed"]
        assert any(e.level == "error" and e.reason_code == "prepared_inputs_expired" for e in alarms)
        assert {d["defer_reason"] for d in f.defers} == {
            "prepared_strategy_inputs_expired",
            "current_account_inputs_unavailable",
        }
        assert not f.captures
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["new_epoch", "rate_limit", "shutdown"])
async def test_recovery_rechecks_protected_account_and_read_policy(owner_handoff, outcome):
    f = owner_handoff
    owner, bot = f.owner, f.bot
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    task = await start_preparation(f)
    try:
        f.release.set()
        await task
        f.clock[0] += 12_000
        assert not (await owner.cycle())["ordinary_executed"]
        await owner._ordinary
        f.clock[0] += 12_000
        load = bot._load_orchestrator_ema_bundle

        async def change_during_recovery(*args):
            if outcome == "rate_limit":
                exc = hsl_live.RateLimitExceeded("test")
                exc.retry_after_seconds = 9
                raise exc
            if outcome == "new_epoch":
                await bot.refresh_protective_authoritative_state(require_balance=True)
            else:
                bot.stop_signal_received = True
            return await load(*args)

        bot._load_orchestrator_ema_bundle = change_during_recovery
        result = await owner.cycle()
        assert not f.captures and not result.get("ordinary_executed")
        if outcome == "new_epoch":
            assert f.defers[-1]["defer_reason"] == "account_cohort_changed_during_protection"
        elif outcome == "rate_limit":
            assert result["transport_failure"] == ("exchange_backpressure", "RateLimitExceeded", 9)
            assert owner._ordinary is None
        else:
            assert bot.stop_signal_received and owner._ordinary is None
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
async def test_only_retained_fallback_spans_constrain_the_next_handoff(owner_handoff):
    f = owner_handoff
    source = install_close_fallback(f, NOW - 5_000)
    f.release.set()
    load = f.bot._load_orchestrator_ema_bundle
    await load(SYMBOLS, {})
    assert source._orchestrator_close_ema_valid_until_ms == NOW + 595_000
    del source._orchestrator_prev_close_ema[SYMBOL][10.0]
    partial = await load(SYMBOLS, {})
    assert partial[0][SYMBOL] == {}
    assert source._orchestrator_close_ema_valid_until_ms is None
    source.close_mode = "value"
    recovered = await load(SYMBOLS, {})
    assert recovered[0][SYMBOL][10.0] == 100.0
    assert source._orchestrator_close_ema_valid_until_ms is None


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", ["account_outage", "confirmation", "preparation_outage"])
async def test_unrelated_wait_breaks_expiry_streak(owner_handoff, monkeypatch, gap):
    f = owner_handoff
    owner, bot = f.owner, f.bot
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    alarms = []
    bot._emit_live_event = lambda name, **event: alarms.append(LiveEvent(name, **event))
    monkeypatch.setattr(hsl_live, "monotonic", lambda: (f.clock[0] - NOW) / 1000)
    monkeypatch.setattr(hsl_live, "_ORDINARY_RECOVERY_WAIT_SECONDS", 0)
    task = await start_preparation(f)
    try:
        f.release.set()
        await task
        f.clock[0] += 12_000
        if gap == "preparation_outage":
            async def no_market(**kwargs):
                return False

            original = bot.refresh_market_state_if_needed
            bot.refresh_market_state_if_needed = no_market
        assert not (await owner.cycle())["ordinary_executed"]
        assert owner._ordinary_expiries == 1
        await owner._ordinary
        refresh = bot.refresh_protective_authoritative_state
        if gap == "account_outage":
            async def unavailable(**kwargs):
                return False

            bot.refresh_protective_authoritative_state = unavailable
        elif gap == "confirmation":
            bot._authoritative_pending_confirmations = {"open_orders": f.ledger.epoch + 2}
        else:
            bot.refresh_market_state_if_needed = original
        f.clock[0] += 330_000
        await owner.cycle()
        assert owner._ordinary_expiries == 0
        bot.refresh_protective_authoritative_state = refresh
        bot._authoritative_pending_confirmations = {}
        if owner._ordinary is None:
            await owner.cycle()
        for _ in range(2):
            await owner._ordinary
            f.clock[0] += 12_000
            assert not (await owner.cycle())["ordinary_executed"]
        assert owner._ordinary_expiries == 2
        assert not any(e.reason_code == "prepared_inputs_expired" for e in alarms)
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block",
    [
        "none", "protection", "epoch", "confirmation", "prior_change", "rollover", "stale",
        "deadline", "trailing_rollover", "trailing_deadline", "trailing_quotes",
        "trailing_account", "trailing_confirmation", "trailing_change",
    ],
)
async def test_late_recovery_requires_unchanged_protected_cohort(owner_handoff, monkeypatch, block):
    f = owner_handoff
    owner, bot = f.owner, f.bot
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    monkeypatch.setattr(hsl_live, "_ORDINARY_RECOVERY_WAIT_SECONDS", 0)
    alarms = []
    bot._emit_live_event = lambda name, **event: alarms.append(LiveEvent(name, **event))
    if block.startswith("trailing_"):
        f.anchors = {(SYMBOL, "long"): NOW}
    if block in {"deadline", "trailing_deadline"}:
        bot._orchestrator_close_ema_valid_until_ms = NOW + (25_000 if block == "deadline" else 27_000)
    task = await start_preparation(f)
    try:
        f.release.set()
        if block == "trailing_rollover":
            f.clock[0] += 33_000
        if block == "rollover":
            f.clock[0] += 35_000
        for _ in range(2):
            await owner._ordinary
            f.clock[0] += 12_000
            f.release.clear()
            assert not (await owner.cycle())["ordinary_executed"]
            f.release.set()
        if block == "trailing_account":
            f.clock[0] += 3000
        await owner._ordinary
        assert owner._ordinary_recovery_cohort is not None
        f.clock[0] += 6000 if block == "trailing_account" else 2000
        defers = len(f.defers)
        f.events.clear()
        if block == "prior_change":
            bot.state_change_detected_by_symbol.add(SYMBOL)
        if block == "stale":
            f.clock[0] += 9000
        if block == "confirmation":
            bot._authoritative_pending_confirmations = {"open_orders": f.ledger.epoch + 1}

        async def protect(**kwargs):
            f.events.append("protection")
            if block == "epoch":
                f.ledger.begin_epoch()
            return block == "protection"

        async def stop_at_read(**kwargs):
            f.events.append("account")
            return False

        async def late_candles(**kwargs):
            if block == "trailing_confirmation":
                bot._authoritative_pending_confirmations = {"fills": f.ledger.epoch + 1}
            elif block == "trailing_change":
                bot.state_change_detected_by_symbol.add(SYMBOL)
            elif block == "trailing_quotes":
                bot.market_snapshot_provider._cache.clear()
            else:
                f.clock[0] += 2000
            return {}

        owner.protect = protect
        if block.startswith("trailing_"):
            bot._preload_trailing_candles = late_candles
        else:
            bot.refresh_protective_authoritative_state = stop_at_read
        result = await owner.cycle()
        if block.startswith("trailing_"):
            assert result["updated"] and not result["ordinary_executed"] and not f.captures
            expiry = [e for e in alarms if e.reason_code == "prepared_inputs_expired"]
            if block in {"trailing_confirmation", "trailing_change"}:
                assert not expiry and owner._ordinary_expiries == 0
            else:
                assert owner._ordinary_expiries == 3
                assert [e.level for e in expiry] == ["warning"]
            return
        assert not result["updated"]
        if block == "none":
            assert f.events == ["protection", "calculate", "execute", "account"]
            assert result["ordinary_executed"]
        else:
            assert f.events[-1] == "account"
            assert not result["ordinary_executed"] and not f.captures
            if block == "deadline":
                # Ineligible before calculation. The failed account read
                # does not get to consume or retry this preparation.
                assert len(f.defers) == defers
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["new_epoch", "balance_and_position"])
async def test_full_recovery_cannot_rebase_new_facts_against_themselves(owner_handoff, change):
    f = owner_handoff
    bot, owner = f.bot, f.owner
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    task = await start_preparation(f)
    try:
        f.release.set()
        await task
        f.clock[0] += 12_000
        await owner.cycle()
        await owner._ordinary
        owner._ordinary_deferral_count = 2
        acquire = owner._acquire_ordinary_inputs

        async def change_before_capture():
            if change == "balance_and_position":
                bot.get_hysteresis_snapped_balance = lambda: 500.0
                bot.positions[SYMBOL]["long"]["size"] *= 2
            else:
                await bot.refresh_protective_authoritative_state(require_balance=True)
            return await acquire()

        owner._acquire_ordinary_inputs = change_before_capture
        f.clock[0] += 12_000
        result = await owner.cycle()
        assert not result["ordinary_executed"] and not f.captures
        assert f.defers[-1]["defer_reason"] == "account_cohort_changed_during_protection"
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
async def test_churn_rebase_checks_protected_sizing_balance(owner_handoff):
    f = owner_handoff
    task = await start_preparation(f)
    try:
        f.release.set()
        prepared = await task
        f.owner._ordinary_deferral_count = 2
        f.bot.get_hysteresis_snapped_balance = lambda: 500.0
        protected = f.owner._ordinary_account_cohort()
        f.bot.get_hysteresis_snapped_balance = lambda: 1000.0
        with pytest.raises(hsl_live.OrdinaryPlanDeferred, match="account_cohort_changed"):
            await f.owner._plan_with_current_account(prepared, protected)
        assert not f.captures
    finally:
        await stop_preparation(f.owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["minute", "deadline"])
async def test_pre_read_renewal_must_still_be_eligible_when_scheduled(owner_handoff, boundary):
    f = owner_handoff
    if boundary == "deadline":
        install_close_fallback(f, NOW - 585_000)
    task = await start_preparation(f)
    try:
        f.release.set()
        await task
        f.clock[0] += 60_000 if boundary == "minute" else 15_001
        result = await f.owner.cycle()
        assert result["ordinary_completed"] and not result["ordinary_executed"]
        assert not f.quote_reads[1:]
        assert f.owner._ordinary_quote_retry is None
        assert f.defers[-1]["context"].startswith("ordinary consumption:")
    finally:
        await stop_preparation(f.owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["minute", "deadline"])
async def test_expiry_retry_crossing_boundary_counts_one_handoff(owner_handoff, boundary):
    f = owner_handoff
    owner = f.owner
    if boundary == "deadline":
        install_close_fallback(f, NOW - 585_000)
    task = await start_preparation(f)
    try:
        f.release.set()
        await task
        f.clock[0] += 12_000
        owner._record_ordinary_expiry()
        retrieve = owner._reacquire_prepared_quotes

        async def late_retry(preparation):
            f.clock[0] = NOW + (60_000 if boundary == "minute" else 15_001)
            return await retrieve(preparation)

        owner._reacquire_prepared_quotes = late_retry
        result = await owner.cycle()
        assert not result["ordinary_executed"] and not f.captures
        assert [d["defer_reason"] for d in f.defers] == [
            "prepared_market_inputs_unavailable", "prepared_strategy_inputs_expired"
        ]
        assert owner._ordinary_expiries == 2
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
async def test_backpressure_on_third_expiry_starts_new_warning_episode(owner_handoff):
    f = owner_handoff
    bot, owner = f.bot, f.owner
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    alarms = []
    bot._emit_live_event = lambda name, **event: alarms.append(LiveEvent(name, **event))
    task = await start_preparation(f)
    try:
        f.release.set()
        await task
        f.clock[0] += 12_000
        owner._record_ordinary_expiry()
        owner._record_ordinary_expiry()

        async def backpressure(*args):
            exc = hsl_live.RateLimitExceeded("test")
            exc.retry_after_seconds = 9
            raise exc

        bot._load_orchestrator_ema_bundle = backpressure
        result = await owner.cycle()
        assert result["transport_failure"] == ("exchange_backpressure", "RateLimitExceeded", 9)
        assert owner._ordinary_expiries == 0 and not alarms
        for _ in range(3):
            previous = owner._ordinary_expiries
            owner._record_ordinary_expiry()
            owner._check_ordinary_expiry(previous)
        assert [e.level for e in alarms if e.reason_code == "prepared_inputs_expired"] == ["warning"]
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
async def test_slow_ema_reuses_strategy_when_concurrent_retry_also_expires(owner_handoff):
    f = owner_handoff
    bot, owner = f.bot, f.owner
    load, refresh = bot._load_orchestrator_ema_bundle, bot.refresh_protective_authoritative_state
    starts = []

    async def slow_bundle(*args):
        starts.append(f.clock[0])
        bundle = await load(*args)
        f.clock[0] += 15_000
        return bundle

    async def slow_refresh(**kwargs):
        if owner._ordinary is not None:
            f.clock[0] += 100
            await asyncio.wait_for(owner._ordinary, timeout=1)
            f.clock[0] += 11_900
        else:
            f.clock[0] += 12_000
        return await refresh(**kwargs)

    bot._load_orchestrator_ema_bundle = slow_bundle
    task = await start_preparation(f)
    try:
        f.release.set()
        prepared = await task
        bot.refresh_protective_authoritative_state = slow_refresh
        assert not (await owner.cycle())["ordinary_executed"]
        assert (await owner.cycle())["ordinary_executed"]
        assert starts == [NOW] and f.quote_reads == [NOW + 15_000, NOW + 27_100, NOW + 39_000]
        [(strategy, quotes, _)] = f.captures
        assert strategy is prepared.strategy
        assert all(q.fetched_ms == NOW + 39_000 for q in quotes.values())
        assert owner._ordinary_expiries == 0
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["first_turn", "balance_revision", "order_revision"])
async def test_owned_account_age_continues_expiry_alarms(owner_handoff, monkeypatch, stage):
    f = owner_handoff
    bot, owner = f.bot, f.owner
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    alarms = []
    bot._emit_live_event = lambda name, **event: alarms.append(LiveEvent(name, **event))
    monkeypatch.setattr(hsl_live, "monotonic", lambda: (f.clock[0] - NOW) / 1000)
    if stage == "order_revision":
        bot.open_orders[SYMBOL] = [dict(id="original", qty=1.0, price=100.0)]
    task = await start_preparation(f)
    try:
        f.release.set()
        await task
        f.clock[0] += 12_000
        assert not (await owner.cycle())["ordinary_executed"]
        assert owner._ordinary_expiries == 1
        # The fixture initially stamped fills at epoch zero. A revision
        # requires a confirmed fill surface before checking the account TTL.
        f.ledger.stamp("fills", now_ms=f.clock[0])
        load = bot._load_orchestrator_ema_bundle

        async def late_revision(*args):
            bundle = await load(*args)
            f.clock[0] += 12_000
            if stage == "balance_revision":
                value = bot.get_hysteresis_snapped_balance() + 1
                bot.get_hysteresis_snapped_balance = lambda: value
            else:
                bot.open_orders[SYMBOL] = [dict(id=str(f.clock[0]), qty=1.0, price=100.0)]
            return bundle

        if stage != "first_turn":
            bot._load_orchestrator_ema_bundle = late_revision
        for attempt in range(10):
            if stage == "first_turn":
                f.clock[0] += 12_000
            await asyncio.wait((owner._ordinary,), timeout=1)
            assert owner._ordinary.done()
            f.clock[0] += 48_000
            # A later publication cannot change why this owned task deferred.
            await bot.refresh_protective_authoritative_state(require_balance=True)
            result = await owner.cycle()
            assert result["updated"] and not result["ordinary_executed"]
            assert f.events[-1] == "protection"
            assert f.defers[-1]["context"] == "ordinary preparation: current_account_inputs_unavailable"
            assert f.defers[-1]["missing"] == ["balance", "positions", "open_orders"]
            assert owner._ordinary_expiries == attempt + 2
        expiry = [e for e in alarms if e.reason_code == "prepared_inputs_expired"]
        assert [e.level for e in expiry] == ["warning", "error", "error"]
        assert [e.data["stalled_seconds"] for e in expiry] == [120, 300, 600]
        assert not f.captures and owner._ordinary_deferral_count == 0
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["age", "fills", "open_orders", "absent", "future"])
async def test_recovery_account_age_counts_once_and_excludes_unavailable_facts(owner_handoff, cause):
    f = owner_handoff
    owner, bot = f.owner, f.bot
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    task = await start_preparation(f)
    try:
        f.release.set()
        await task
        f.clock[0] += 12_000
        await owner.cycle()
        await owner._ordinary
        f.clock[0] += 12_000
        acquire = owner._acquire_ordinary_inputs

        async def delayed_first_turn():
            f.clock[0] += 12_000
            if cause in {"fills", "open_orders"}:
                bot._authoritative_pending_confirmations = {cause: f.ledger.epoch + 1}
            elif cause in {"absent", "future"}:
                stamp = 0 if cause == "absent" else f.clock[0] + 1
                f.ledger.stamp("balance", now_ms=stamp)
            return await acquire()

        owner._acquire_ordinary_inputs = delayed_first_turn
        result = await owner.cycle()
        assert result["updated"] and not result["ordinary_executed"]
        assert f.defers[-1]["defer_reason"] == "current_account_inputs_unavailable"
        assert owner._ordinary_expiries == (2 if cause == "age" else 0)
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize("confirming_fills", [False, True])
async def test_immediate_handoff_excludes_pending_fill_confirmation(owner_handoff, confirming_fills):
    f = owner_handoff
    bot, owner = f.bot, f.owner
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    task = await start_preparation(f)
    try:
        f.release.set()
        await task
        f.clock[0] += 12_000
        await owner.cycle()
        await owner._ordinary
        f.clock[0] += 12_000
        load = bot._load_orchestrator_ema_bundle

        async def late_recovery(*args):
            result = await load(*args)
            f.clock[0] += 12_000
            if confirming_fills:
                bot._authoritative_pending_confirmations = {"fills": f.ledger.epoch + 1}
            return result

        bot._load_orchestrator_ema_bundle = late_recovery
        result = await owner.cycle()
        assert result["updated"] and not result["ordinary_executed"]
        assert f.defers[-1]["context"] == "ordinary consumption: current_account_inputs_unavailable"
        assert owner._ordinary_expiries == (0 if confirming_fills else 2)
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize("read_ms", [500, 12_000, 60_000])
@pytest.mark.parametrize("calculate_ms", [0, 1500])
async def test_pre_read_recovery_never_replays_a_plan_after_refresh(
    owner_handoff, monkeypatch, read_ms, calculate_ms
):
    f = owner_handoff
    bot, owner = f.bot, f.owner
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    bot._orchestrator_close_ema_valid_until_ms = NOW + 37_000
    monkeypatch.setattr(hsl_live, "_ORDINARY_RECOVERY_WAIT_SECONDS", 0)
    alarms = []
    bot._emit_live_event = lambda name, **event: alarms.append(LiveEvent(name, **event))
    task = await start_preparation(f)
    try:
        f.release.set()
        for _ in range(2):
            await owner._ordinary
            f.clock[0] += 12_000
            f.release.clear()
            await owner.cycle()
            f.release.set()
        f.clock[0] += 3000
        prepared = await owner._ordinary
        assert owner._ordinary_recovery_cohort is not None
        assert prepared.strategy.close_ema_valid_until_ms == NOW + 37_000
        # The account is nine seconds old and the prepared quotes are six
        # seconds old. Only the account expires in the slow calculation.
        f.clock[0] += 6000
        calculate = bot._reconcile_prepared_ordinary
        refresh = bot.refresh_protective_authoritative_state

        async def reconcile(*args):
            plan = await calculate(*args)
            f.clock[0] += calculate_ms
            return plan

        async def slow_read(**kwargs):
            f.clock[0] += read_ms
            return await refresh(**kwargs)

        bot._reconcile_prepared_ordinary = reconcile
        bot.refresh_protective_authoritative_state = slow_read
        f.events.clear()
        result = await owner.cycle()
        assert result["updated"] and result["ordinary_completed"]
        assert len(f.captures) == 1
        assert result["ordinary_executed"] == (calculate_ms == 0)
        if calculate_ms:
            assert f.events == ["protection", "calculate", "account", "protection"]
            assert owner._ordinary_expiries == 3
            assert [e.level for e in alarms if e.reason_code == "prepared_inputs_expired"] == [
                "warning"
            ]
            assert f.defers[-1]["defer_reason"] == "current_account_inputs_unavailable"
        else:
            assert f.events == ["protection", "calculate", "execute", "account", "protection"]
    finally:
        await stop_preparation(owner, task)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["minute", "ema", "quotes", "confirmation", "state"])
async def test_late_recovery_rechecks_consumed_inputs_after_calculation(
    owner_handoff, monkeypatch, change
):
    from dataclasses import replace

    f = owner_handoff
    bot, owner = f.bot, f.owner
    bot._orchestrator_ema_bundle_allows_quote_retry = False
    if change == "ema":
        bot._orchestrator_close_ema_valid_until_ms = NOW + 27_000
    alarms = []
    bot._emit_live_event = lambda name, **event: alarms.append(LiveEvent(name, **event))
    monkeypatch.setattr(hsl_live, "_ORDINARY_RECOVERY_WAIT_SECONDS", 0)
    task = await start_preparation(f)
    try:
        f.release.set()
        if change == "minute":
            f.clock[0] += 33_000
        for _ in range(2):
            await owner._ordinary
            f.clock[0] += 12_000
            f.release.clear()
            await owner.cycle()
            f.release.set()
        provider = bot.market_snapshot_provider
        if change == "quotes":
            # A quote cache hit two seconds older than the account snapshot.
            for symbol in SYMBOLS:
                provider._cache[symbol] = replace(provider._cache[symbol], fetched_ms=NOW + 22_000)
        await owner._ordinary
        f.clock[0] += 2000
        reconcile = bot._reconcile_prepared_ordinary

        async def calculate(*args):
            result = await reconcile(*args)
            f.clock[0] += 7500 if change == "quotes" else 2000
            if change == "confirmation":
                bot._authoritative_pending_confirmations = {"fills": f.ledger.epoch + 1}
            elif change == "state":
                bot.state_change_detected_by_symbol.add(SYMBOL)
            elif change == "quotes":
                await provider.get_snapshots(SYMBOLS, max_age_ms=5000, refresh=True)
            assert not owner._current_account_unavailable(f.clock[0])
            return result

        bot._reconcile_prepared_ordinary = calculate
        f.events.clear()
        result = await owner.cycle()
        assert result["updated"] and not result["ordinary_executed"]
        assert f.events == ["protection", "calculate", "account", "protection"]
        expiry = [e for e in alarms if e.reason_code == "prepared_inputs_expired"]
        if change in {"confirmation", "state"}:
            assert not expiry and owner._ordinary_expiries == 0
        else:
            assert owner._ordinary_expiries == 3
            assert [e.level for e in expiry] == ["warning"]
            expected = (
                "prepared_market_inputs_unavailable" if change == "quotes"
                else "prepared_strategy_inputs_expired"
            )
            assert f.defers[-1]["defer_reason"] == expected
    finally:
        await stop_preparation(owner, task)
