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
@pytest.mark.parametrize("schedule", ["protective", "early_retry", "minute", "cache_only"])
async def test_owner_makes_progress_during_repeated_slow_reads(owner_handoff, schedule):
    f = owner_handoff
    bot, owner = f.bot, f.owner
    if schedule == "cache_only":
        bot._orchestrator_ema_bundle_allows_quote_retry = False
    else:
        install_close_fallback(f, NOW - 5_000)
    if schedule != "early_retry":
        owner.protect = hsl_live.Owner.protect.__get__(owner)
        owner.report = lambda wave: None

    refresh = bot.refresh_protective_authoritative_state
    lag = 60_000 if schedule == "minute" else 12_000
    cycles = 8 if schedule == "minute" else 30
    rows, early = [], []

    async def delayed(**kwargs):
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
            strategy, quotes, _ = f.captures[-1]
            assert all(quote.is_fresh(f.clock[0], 10_000) for quote in quotes.values())
            assert owner._ordinary_expiries == 0
            if schedule != "cache_only":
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
    assert all(any(slow[i : i + 3]) for i in range(len(slow) - 2))
    assert rows[-1] and owner._ordinary_deferral_count == 0
    if schedule == "early_retry":
        assert early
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
async def test_persistent_rollover_escalates_after_protection(owner_handoff, monkeypatch):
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
        for attempt in range(6):
            await owner._ordinary
            f.clock[0] += 60_000
            if attempt == 5:
                with pytest.raises(RuntimeError, match="post-protection recovery"):
                    await owner.cycle()
            else:
                assert not (await owner.cycle())["ordinary_executed"]
        assert not f.captures and owner._ordinary_deferral_count == 0
        assert f.events[-2:] == ["account", "protection"]
        warnings = [e for e in alarms if e.event_type == EventTypes.ORDINARY_PLANNING_STARVED]
        assert [e.level for e in warnings] == ["warning", "error"]
        assert all(e.reason_code == "prepared_inputs_expired" for e in warnings)
        assert warnings[0].data["deferral_count"] == 3
        assert warnings[1].data["stalled_seconds"] >= 300
        assert "ordinary planning starved" in format_console_event(warnings[1])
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
        with pytest.raises(RuntimeError, match="post-protection recovery"):
            for _ in range(10):
                if owner._ordinary is not None:
                    await owner._ordinary
                assert not (await owner.cycle())["ordinary_executed"]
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
