"""Regression tests for open-ended since_ms coverage certification and HSL periodic history refresh."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from ccxt.base.errors import NetworkError, RateLimitExceeded

from config import prepare_config
from config.hsl import generated_template
from config.schema import get_expanded_config_prototype
from fill_events_manager import (
    BaseFetcher,
    FillEventsManager,
    GAP_REASON_FETCH_FAILED,
)
from live import hsl_live
from live.state_refresh import AuthoritativeSurfaceUnavailable
from passivbot import Passivbot
from test_bitget_fill_coverage import DAY, fill as bitget_fill, make_fetcher as make_bitget_fetcher, page as bitget_page


NOW_MS = 1_700_000_000_000
SYMBOL = "BTC/USDT:USDT"


class _StubFetcher(BaseFetcher):
    def __init__(self, events=None, *, fail_error=None):
        self.events = list(events or [])
        self.fail_error = fail_error
        self.calls: list[tuple[int | None, int | None]] = []

    async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
        self.calls.append((since_ms, until_ms))
        if self.fail_error is not None:
            raise self.fail_error
        rows = [
            dict(ev)
            for ev in self.events
            if (since_ms is None or int(ev["timestamp"]) >= int(since_ms))
            and (until_ms is None or int(ev["timestamp"]) <= int(until_ms))
        ]
        if on_batch and rows:
            on_batch(rows)
        return rows


def _raw_fill(identifier: str, timestamp: int) -> dict:
    return {
        "id": identifier,
        "timestamp": int(timestamp),
        "symbol": SYMBOL,
        "side": "buy",
        "position_side": "long",
        "qty": 1.0,
        "price": 100.0,
        "pnl": 0.0,
        "fee_paid": 0.0,
        "pb_order_type": "entry_initial_normal_long",
        "client_order_id": f"cid-{identifier}",
    }


def _make_hsl_bot(
    manager,
    *,
    now_ms: int = NOW_MS,
    exchange: str = "binance",
    hsl_enabled: bool = True,
    hsl_span_minutes: float = 288.0,
    max_lookback_minutes: int = 30 * 1440,
    cooldown_minutes: float = 0.0,
    pnl_required: bool = False,
):
    config = generated_template(get_expanded_config_prototype(), "coin")
    config["live"]["startup"]["risk_bootstrap_max_lookback_minutes"] = int(max_lookback_minutes)
    config["live"]["fills"]["fills_recent_overlap_minutes"] = 10.0
    config["bot"]["portfolio"]["risk"]["loss_realization"]["memory_ema_span_minutes"] = float(
        hsl_span_minutes
    )
    config["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"]["enabled"] = False
    for side in ("long", "short"):
        config["bot"][side]["risk"]["unstuck"]["enabled"] = False
        config["bot"][side]["risk"]["hsl"]["enabled"] = bool(hsl_enabled and side == "long")
        config["bot"][side]["risk"]["hsl"]["memory_ema_span_minutes"] = float(hsl_span_minutes)
        config["bot"][side]["risk"]["hsl"]["drawdown_fraction_ema_span_minutes"] = 1.0
        config["bot"][side]["risk"]["hsl"]["drawdown_threshold_fraction"] = 0.05
        config["bot"][side]["risk"]["max_positions"] = 1 if side == "long" else 0
        if side == "short":
            config["bot"][side]["risk"]["total_wallet_exposure_limit_ratio"] = 0.0
    config = prepare_config(config, verbose=False, target="canonical", runtime=None)

    bot = Passivbot.__new__(Passivbot)
    bot.config = config
    bot.exchange = exchange
    bot.c_mults = {SYMBOL: 1.0}
    bot.coin_overrides = {}
    bot.positions = {}
    bot.open_orders = {}
    bot.stop_signal_received = False
    bot._pnls_manager = manager
    bot.init_pnls = AsyncMock()
    bot.get_exchange_time = lambda: int(now_ms)
    bot._live_risk_uses_authoritative_pnl = lambda: bool(pnl_required)
    bot._max_configured_entry_cooldown_minutes = lambda: float(cooldown_minutes)
    bot._log_new_fill_events = lambda _new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0
    bot._authoritative_pending_confirmations = {}
    return bot


@pytest.mark.asyncio
async def test_update_pnls_since_ms_widens_narrow_covered_start_ms(tmp_path):
    narrow_start = NOW_MS - 10 * 60_000
    wide_start = NOW_MS - 10 * DAY
    older_ts = NOW_MS - 5 * DAY
    recent_ts = NOW_MS - 60_000
    fetcher = _StubFetcher(
        events=[_raw_fill("old-1", older_ts), _raw_fill("new-1", recent_ts)]
    )
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(narrow_start)
    manager.set_history_scope("window")
    assert manager.cache.get_covered_start_ms() == narrow_start
    assert not manager.get_coverage_status(start_ms=wide_start, end_ms=NOW_MS)["ready"]
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, now_ms=NOW_MS)
    assert await bot.update_pnls(source="hsl", since_ms=wide_start) is True

    assert fetcher.calls == [(wide_start, None)]
    assert manager.cache.get_covered_start_ms() == wide_start
    assert manager.get_history_scope() == "window"
    assert manager.cache.load_metadata()["oldest_event_ts"] == older_ts
    assert manager.get_coverage_status(start_ms=wide_start, end_ms=NOW_MS)["ready"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_scope", ["unknown", "window", "all"])
async def test_update_pnls_since_ms_promotes_unknown_scope_and_preserves_all_scope(
    tmp_path, initial_scope
):
    wide_start = NOW_MS - 7 * DAY
    exchange = "fake" if initial_scope == "all" else "binance"
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange=exchange, user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.ensure_loaded()
    if initial_scope == "window":
        manager.cache.mark_covered_start(NOW_MS - 10 * 60_000)
        manager.set_history_scope("window")
    elif initial_scope == "all":
        await manager.refresh(start_ms=None, end_ms=None)
        manager.set_history_scope("all")
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, exchange=exchange)
    assert await bot.update_pnls(source="hsl", since_ms=wide_start) is True

    if initial_scope == "all":
        assert manager.get_history_scope() == "all"
        # Full-history cache already covers the window; refresh_for_lookback only refreshes latest.
        assert fetcher.calls != [(wide_start, None)]
    else:
        assert fetcher.calls == [(wide_start, None)]
        assert manager.cache.get_covered_start_ms() == wide_start
        assert manager.get_history_scope() == "window"
    assert manager.get_coverage_status(start_ms=wide_start, end_ms=NOW_MS)["ready"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["network_error", "fetch_skipped"])
async def test_update_pnls_since_ms_fails_closed_on_refresh_error_or_skip(
    tmp_path, monkeypatch, failure
):
    wide_start = NOW_MS - 7 * DAY
    fetcher = _StubFetcher(
        fail_error=NetworkError("offline transport failure")
        if failure == "network_error"
        else None
    )
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.ensure_loaded()
    if failure == "fetch_skipped":
        monkeypatch.setattr(manager, "refresh_for_lookback", AsyncMock(return_value=False))

    bot = _make_hsl_bot(manager, now_ms=NOW_MS)
    if failure == "network_error":
        with pytest.raises(NetworkError):
            await bot.update_pnls(source="hsl", since_ms=wide_start)
    else:
        assert await bot.update_pnls(source="hsl", since_ms=wide_start) is False

    assert manager.cache.get_covered_start_ms() == 0
    assert manager.get_history_scope() == "unknown"
    assert manager.get_coverage_status(start_ms=wide_start, end_ms=NOW_MS)["ready"] is False


@pytest.mark.asyncio
async def test_update_pnls_since_ms_repairs_known_gap_and_fails_closed_on_malformed_gap(
    tmp_path,
):
    wide_start = NOW_MS - 5 * DAY
    gap_start = NOW_MS - 2 * DAY
    gap_end = NOW_MS - DAY

    # Valid fetch_failed gap is retried and cleared cleanly.
    fetcher = _StubFetcher(events=[_raw_fill("gap-fill", gap_start + 1_000)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path / "valid_gap"
    )
    await manager.refresh_for_lookback(wide_start)
    manager.set_history_scope("window")
    manager.cache.add_known_gap(gap_start, gap_end, reason=GAP_REASON_FETCH_FAILED)
    assert manager.get_coverage_status(start_ms=wide_start, end_ms=NOW_MS)["ready"] is False
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, now_ms=NOW_MS)
    assert await bot.update_pnls(source="hsl", since_ms=wide_start) is True
    assert (gap_start, gap_end) in fetcher.calls
    assert manager.cache.get_known_gaps() == []
    assert manager.get_coverage_status(start_ms=wide_start, end_ms=NOW_MS)["ready"] is True

    # Malformed known gap stays fail-closed: neither covered_start_ms nor history_scope advances.
    malformed_dir = tmp_path / "malformed_gap"
    bad_fetcher = _StubFetcher(events=[])
    bad_manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=bad_fetcher, cache_path=malformed_dir
    )
    await bad_manager.ensure_loaded()
    metadata = bad_manager.cache.load_metadata()
    metadata["known_gaps"] = [{"start_ts": "corrupt"}]
    bad_manager.cache.save_metadata(metadata)

    bad_bot = _make_hsl_bot(bad_manager, now_ms=NOW_MS)
    await bad_bot.update_pnls(source="hsl", since_ms=wide_start)
    assert bad_manager.cache.get_covered_start_ms() == 0
    assert bad_manager.get_history_scope() == "unknown"
    status = bad_manager.get_coverage_status(start_ms=wide_start, end_ms=NOW_MS)
    assert status["ready"] is False
    assert status["reason"] == "malformed_known_gap"


@pytest.mark.asyncio
async def test_update_pnls_since_ms_zero_does_not_clobber_covered_start_ms(tmp_path):
    existing_start = NOW_MS - 3 * DAY
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(existing_start)
    manager.set_history_scope("window")
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, now_ms=NOW_MS)
    assert await bot.update_pnls(source="hsl", since_ms=0) is True

    assert fetcher.calls == [(0, None)]
    assert manager.cache.get_covered_start_ms() == existing_start
    assert manager.get_history_scope() == "window"


@pytest.mark.asyncio
async def test_update_pnls_since_ms_bitget_uta_retention_and_widening(tmp_path):
    now = 200 * DAY
    full_retention_start = now - 90 * DAY

    # Cold 90-day open-ended since_ms uses exchange_time_ms as observed_at_ms and certifies coverage.
    fetcher, calls = make_bitget_fetcher(True, [bitget_page(True, [])] * 4, now=now + 50)
    manager = FillEventsManager(
        exchange="bitget", user="fixture", fetcher=fetcher, cache_path=tmp_path / "cold"
    )
    bot = _make_hsl_bot(manager, now_ms=now, exchange="bitget")
    assert await bot.update_pnls(source="hsl", since_ms=full_retention_start) is True
    assert calls[0]["startTime"] == full_retention_start
    assert max(c["endTime"] for c in calls) == now
    assert manager.cache.get_covered_start_ms() == full_retention_start
    assert manager.cache.load_metadata()["covered_through_ms"] == now
    assert manager.get_history_scope() == "window"
    assert manager.get_coverage_status(start_ms=full_retention_start, end_ms=now)["ready"] is True

    # Expired (>90d) since_ms fails closed before any API call or metadata update.
    expired_fetcher, expired_calls = make_bitget_fetcher(
        True, [bitget_page(True, [])] * 4, now=now
    )
    expired_manager = FillEventsManager(
        exchange="bitget", user="fixture", fetcher=expired_fetcher, cache_path=tmp_path / "expired"
    )
    expired_bot = _make_hsl_bot(expired_manager, now_ms=now, exchange="bitget")
    with pytest.raises(AuthoritativeSurfaceUnavailable, match="90-day retention"):
        await expired_bot.update_pnls(source="hsl", since_ms=now - 91 * DAY)
    assert expired_calls == []
    assert expired_manager.cache.get_covered_start_ms() == 0
    assert expired_manager.get_history_scope() == "unknown"

    # Narrow startup covered_start_ms widens cleanly on open-ended since_ms within retention.
    narrow_start = now - 10 * 60_000
    wider_start = now - 30 * DAY
    widen_fetcher, widen_calls = make_bitget_fetcher(
        True,
        [bitget_page(True, []), bitget_page(True, [bitget_fill(True, "old-uta", now - 20 * DAY)]), bitget_page(True, [])],
        now=now,
    )
    widen_manager = FillEventsManager(
        exchange="bitget", user="fixture", fetcher=widen_fetcher, cache_path=tmp_path / "widen"
    )
    await widen_manager.refresh_for_lookback(narrow_start, observed_at_ms=now)
    widen_manager.set_history_scope("window")
    widen_calls.clear()

    widen_bot = _make_hsl_bot(widen_manager, now_ms=now, exchange="bitget")
    assert await widen_bot.update_pnls(source="hsl", since_ms=wider_start) is True
    assert widen_calls[0]["startTime"] == wider_start
    assert widen_manager.cache.get_covered_start_ms() == wider_start
    assert widen_manager.cache.load_metadata()["covered_through_ms"] == now
    assert widen_manager.get_coverage_status(start_ms=wider_start, end_ms=now)["ready"] is True


@pytest.mark.asyncio
async def test_hsl_periodic_history_skips_since_ms_once_coverage_is_proven(tmp_path):
    exchange_clock = [NOW_MS]
    schedule_clock = [100.0]
    narrow_start = NOW_MS - 10 * 60_000
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 2 * 60_000)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(narrow_start)
    manager.set_history_scope("window")
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_span_minutes=288.0)
    bot.get_exchange_time = lambda: int(exchange_clock[0])
    recorded_kwargs: list[dict] = []
    real_update_pnls = bot.update_pnls

    async def tracked_update_pnls(**kwargs):
        recorded_kwargs.append(dict(kwargs))
        return await real_update_pnls(**kwargs)

    bot.update_pnls = tracked_update_pnls
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]

    # First window check: narrow startup coverage does not prove HSL horizon -> requests window proof.
    expected_first_start = hsl_live.runtime.history_start_ms(bot, exchange_clock[0])
    owner.schedule_history()
    assert await owner._fill_task is True
    assert recorded_kwargs == [{"source": "hsl", "prove_hsl_window": True}]
    assert fetcher.calls == [(expected_first_start, None)]
    assert manager.cache.get_covered_start_ms() == expected_first_start
    assert owner._next_history_window == 1000.0

    # 15 minutes later: cache now proves coverage for the HSL horizon -> incremental refresh only.
    schedule_clock[0] = 1000.0
    exchange_clock[0] = NOW_MS + 900_000
    recorded_kwargs.clear()
    fetcher.calls.clear()

    owner.schedule_history()
    assert await owner._fill_task is True
    assert recorded_kwargs == [{"source": "hsl"}]
    assert len(fetcher.calls) == 1
    assert fetcher.calls[0][0] != hsl_live.runtime.history_start_ms(bot, exchange_clock[0])
    assert owner._next_history_window == 1900.0


@pytest.mark.asyncio
async def test_hsl_periodic_history_skips_since_ms_when_scope_is_all(tmp_path):
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="fake", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh(start_ms=None, end_ms=None)
    manager.set_history_scope("all")

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, exchange="fake")
    calls: list[dict] = []

    async def fake_update_pnls(**kwargs):
        calls.append(dict(kwargs))
        return True

    bot.update_pnls = fake_update_pnls
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: 500.0
    owner._next_history_window = 0.0

    owner.schedule_history()
    assert await owner._fill_task is True
    assert calls == [{"source": "hsl"}]
    assert owner._next_history_window == 1400.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        "proven_window",
        "proven_all",
        "missing_covered_start",
        "narrow_covered_start",
        "known_gap",
        "uta_retention_gap",
    ],
)
async def test_hsl_periodic_history_retriggers_since_ms_and_eagerness_from_coverage(
    tmp_path, state
):
    now = 200 * DAY
    if state == "uta_retention_gap":
        old = now - 100 * DAY
        fetcher, _ = make_bitget_fetcher(True, [bitget_page(True, [])], now=old)
        manager = FillEventsManager(
            exchange="bitget", user="fixture", fetcher=fetcher, cache_path=tmp_path
        )
        await manager.refresh_for_lookback(old - DAY, observed_at_ms=old)
        manager.set_history_scope("window")
        bot = _make_hsl_bot(manager, now_ms=now, exchange="bitget")
    else:
        exchange = "fake" if state == "proven_all" else "binance"
        fetcher = _StubFetcher(events=[_raw_fill("f-1", now - 60_000)])
        manager = FillEventsManager(
            exchange=exchange, user="fixture", fetcher=fetcher, cache_path=tmp_path
        )
        await manager.ensure_loaded()
        bot = _make_hsl_bot(manager, now_ms=now, exchange=exchange)
        horizon_start = hsl_live.runtime.history_start_ms(bot, now)
        if state == "proven_window":
            await manager.refresh_for_lookback(horizon_start)
            manager.set_history_scope("window")
        elif state == "proven_all":
            await manager.refresh(start_ms=None, end_ms=None)
            manager.set_history_scope("all")
        elif state == "narrow_covered_start":
            await manager.refresh_for_lookback(horizon_start + 60_000)
            manager.set_history_scope("window")
        elif state == "known_gap":
            await manager.refresh_for_lookback(horizon_start)
            manager.set_history_scope("window")
            manager.cache.add_known_gap(
                horizon_start + 60_000,
                horizon_start + 120_000,
                reason=GAP_REASON_FETCH_FAILED,
            )

    bot._hsl_fill_observation = object()
    bot._staged_planner_required_surfaces = lambda **kwargs: set()
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch(now_ms=now)
    ledger.stamp("fills", now_ms=now)

    calls: list[dict] = []

    async def fake_update_pnls(**kwargs):
        calls.append(dict(kwargs))
        return True

    bot.update_pnls = fake_update_pnls
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: 900.0
    owner._next_history_window = 900.0

    needs_repair = state not in {"proven_window", "proven_all"}
    assert owner._can_delay_periodic_history(900.0) is (not needs_repair)

    owner.schedule_history()
    assert await owner._fill_task is True
    if needs_repair:
        assert calls == [{"source": "hsl", "prove_hsl_window": True}]
    else:
        assert calls == [{"source": "hsl"}]


@pytest.mark.asyncio
async def test_hsl_bitget_uta_90d_bootstrap_survives_sleep_lock_and_init_clock_drift(
    tmp_path, monkeypatch
):
    clock = [200 * DAY]
    fetcher, api_calls = make_bitget_fetcher(
        True, [bitget_page(True, [])] * 4, now=clock[0] + 100
    )
    manager = FillEventsManager(
        exchange="bitget", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    bot = _make_hsl_bot(
        manager,
        now_ms=clock[0],
        exchange="bitget",
        hsl_span_minutes=30 * 1440,
        max_lookback_minutes=90 * 1440,
    )
    bot.get_exchange_time = lambda: int(clock[0])

    # Advance exchange clock during asyncio.sleep(0.001), _pnls_refresh_lock contention, and init_pnls().
    original_sleep = asyncio.sleep

    async def advancing_sleep(delay, *args, **kwargs):
        clock[0] += 5
        return await original_sleep(delay, *args, **kwargs)

    async def slow_init_pnls():
        clock[0] += 17

    bot.init_pnls = slow_init_pnls
    bot._pnls_refresh_lock = asyncio.Lock()

    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: 100.0
    owner._next_history_window = 0.0

    monkeypatch.setattr(asyncio, "sleep", advancing_sleep)
    async with bot._pnls_refresh_lock:
        owner.schedule_history()
        await original_sleep(0.01)
        clock[0] += 23  # Clock advances while waiting on _pnls_refresh_lock.
    assert await owner._fill_task is True

    assert api_calls
    expected_start = clock[0] - 90 * DAY
    assert api_calls[0]["startTime"] == expected_start
    assert max(c["endTime"] for c in api_calls) == clock[0]
    assert manager.cache.get_covered_start_ms() == expected_start
    assert manager.cache.load_metadata()["covered_through_ms"] == clock[0]
    assert manager.get_history_scope() == "window"
    assert manager.get_coverage_status(start_ms=expected_start, end_ms=clock[0])["ready"] is True


@pytest.mark.asyncio
async def test_hsl_failed_window_repair_backs_off_exponentially_and_honors_retry_deadlines(
    tmp_path,
):
    schedule_clock = [100.0]
    fetcher = _StubFetcher(fail_error=NetworkError("transient outage"))
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_span_minutes=288.0)
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history_window = 0.0

    # Repeated failures back off exponentially: 60 -> 120 -> 240 -> 480 -> 900.
    for expected_delay in (60.0, 120.0, 240.0, 480.0, 900.0, 900.0):
        started = schedule_clock[0]
        owner.schedule_history()
        assert await owner._fill_task is False
        assert owner._next_history_window == started + expected_delay
        schedule_clock[0] = owner._next_history_window

    # Recovery resets backoff counter and restores the normal 900s cadence.
    fetcher.fail_error = None
    recovered_at = schedule_clock[0]
    owner.schedule_history()
    assert await owner._fill_task is True
    assert owner._next_history_window == recovered_at + 900.0
    assert owner._history_window_retry_failures == 0
    assert manager.cache.get_covered_start_ms() == hsl_live.runtime.history_start_ms(
        bot, NOW_MS
    )

    # RateLimitExceeded with Retry-After or a pending owner current_io_retry deadline
    # must NOT shorten the 900s wait.
    manager.cache.add_known_gap(
        NOW_MS - 3_600_000, NOW_MS - 1_800_000, reason=GAP_REASON_FETCH_FAILED
    )
    rl_err = RateLimitExceeded("rate limited")
    rl_err.retry_after_seconds = 45.0
    fetcher.fail_error = rl_err
    schedule_clock[0] = owner._next_history_window
    rl_at = schedule_clock[0]
    owner.schedule_history()
    assert await owner._fill_task is False
    assert owner._next_history_window == rl_at + 900.0

    # Retry-After > 900s extends past 900s.
    long_rl = RateLimitExceeded("long backoff")
    long_rl.retry_after_seconds = 1200.0
    fetcher.fail_error = long_rl
    schedule_clock[0] = owner._next_history_window
    long_rl_at = schedule_clock[0]
    owner.schedule_history()
    assert await owner._fill_task is False
    assert owner._next_history_window == long_rl_at + 1200.0

    # Pending owner._current_io_retry.retry_at also prevents shortening the wait.
    fetcher.fail_error = NetworkError("generic error")
    schedule_clock[0] = owner._next_history_window
    io_at = schedule_clock[0]
    owner._current_io_retry.retry_at = io_at + 30.0
    owner.schedule_history()
    assert await owner._fill_task is False
    assert owner._next_history_window == io_at + 900.0


@pytest.mark.asyncio
async def test_hsl_malformed_gap_preserves_tail_result_and_schedules_window_retry(tmp_path):
    schedule_clock = [100.0]
    fetcher = _StubFetcher(events=[])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.ensure_loaded()
    metadata = manager.cache.load_metadata()
    metadata["known_gaps"] = [{"start_ts": "corrupt"}]
    manager.cache.save_metadata(metadata)

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_span_minutes=288.0)
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history_window = 0.0

    # HSL-only recent tail fetch succeeds (returns True), yet canonical coverage
    # remains False -> owner schedules bounded backoff (60s, then 120s) instead of 900s.
    owner.schedule_history()
    assert await owner._fill_task is True
    assert owner._next_history_window == 160.0

    schedule_clock[0] = 160.0
    owner.schedule_history()
    assert await owner._fill_task is True
    assert owner._next_history_window == 280.0


@pytest.mark.asyncio
async def test_bitget_uta_90d_gap_repair_uses_locked_observation_clock(tmp_path):
    now = 200 * DAY
    floor = now - 90 * DAY
    gap_end = now - 89 * DAY
    # Fetcher clock is 50ms ahead of the locked observation clock `now`.
    # Without forwarding `observed_at_ms=now` into the bounded gap retry,
    # bitget_fill_pages would reject [floor, gap_end] as outside 90d retention.
    fetcher, calls = make_bitget_fetcher(
        True, [bitget_page(True, [])] * 10, now=now + 50
    )
    manager = FillEventsManager(
        exchange="bitget", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.ensure_loaded()
    manager.cache.add_known_gap(floor, gap_end, reason=GAP_REASON_FETCH_FAILED)

    bot = _make_hsl_bot(
        manager,
        now_ms=now,
        exchange="bitget",
        hsl_span_minutes=30 * 1440,
        max_lookback_minutes=90 * 1440,
    )
    assert await bot.update_pnls(source="hsl", prove_hsl_window=True) is True
    assert calls
    assert calls[0]["startTime"] == floor
    assert manager.cache.get_known_gaps() == []
    assert manager.cache.get_covered_start_ms() == floor
    assert manager.cache.load_metadata()["covered_through_ms"] == now
    assert manager.get_coverage_status(start_ms=floor, end_ms=now)["ready"] is True


@pytest.mark.asyncio
async def test_stale_prove_hsl_window_and_malformed_gap_preserve_confirmation_overlap(
    tmp_path, monkeypatch
):
    # Part A: coverage already proven while prove_hsl_window was queued -> takes
    # normal incremental confirmation path with full fills_confirmation_overlap_minutes.
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="hyperliquid", user="fixture", fetcher=fetcher, cache_path=tmp_path / "covered"
    )
    bot = _make_hsl_bot(manager, now_ms=NOW_MS, exchange="hyperliquid", hsl_span_minutes=288.0)
    bot.config["live"]["fills"]["fills_confirmation_overlap_minutes"] = 60.0
    horizon_start = hsl_live.runtime.history_start_ms(bot, NOW_MS)
    await manager.refresh_for_lookback(horizon_start)
    manager.set_history_scope("window")

    bot._authoritative_pending_confirmations = {"fills": 1}
    latest_calls: list[dict] = []
    orig_refresh_latest = manager.refresh_latest

    async def spy_refresh_latest(**kwargs):
        latest_calls.append(dict(kwargs))
        return await orig_refresh_latest(**kwargs)

    monkeypatch.setattr(manager, "refresh_latest", spy_refresh_latest)
    assert await bot.update_pnls(source="hsl", prove_hsl_window=True) is True
    assert latest_calls == [{"overlap": 20, "last_refresh_overlap_ms": 60 * 60_000}]

    # Part B: malformed known gap still forwards confirmation overlap into refresh_latest.
    bad_fetcher = _StubFetcher(events=[])
    bad_manager = FillEventsManager(
        exchange="hyperliquid", user="fixture", fetcher=bad_fetcher, cache_path=tmp_path / "bad_gap"
    )
    await bad_manager.ensure_loaded()
    metadata = bad_manager.cache.load_metadata()
    metadata["known_gaps"] = [{"start_ts": "corrupt"}]
    bad_manager.cache.save_metadata(metadata)

    bad_bot = _make_hsl_bot(
        bad_manager, now_ms=NOW_MS, exchange="hyperliquid", hsl_span_minutes=288.0
    )
    bad_bot.config["live"]["fills"]["fills_confirmation_overlap_minutes"] = 60.0
    bad_bot._authoritative_pending_confirmations = {"fills": 1}
    bad_latest_calls: list[dict] = []
    orig_bad_latest = bad_manager.refresh_latest

    async def spy_bad_latest(**kwargs):
        bad_latest_calls.append(dict(kwargs))
        return await orig_bad_latest(**kwargs)

    monkeypatch.setattr(bad_manager, "refresh_latest", spy_bad_latest)
    assert await bad_bot.update_pnls(source="hsl", prove_hsl_window=True) is True
    assert bad_latest_calls == [{"overlap": 20, "last_refresh_overlap_ms": 60 * 60_000}]


@pytest.mark.asyncio
async def test_empty_all_scope_cache_is_not_downgraded_by_periodic_hsl_refresh(tmp_path):
    fetcher = _StubFetcher(events=[])
    manager = FillEventsManager(
        exchange="fake", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh(start_ms=None, end_ms=None)
    manager.set_history_scope("all")
    assert manager.get_events() == []
    assert manager.get_history_scope() == "all"

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, exchange="fake", hsl_span_minutes=288.0)
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: 500.0
    owner._next_history_window = 0.0

    # Empty all-scope cache already proves the HSL horizon -> skips prove_hsl_window,
    # runs incremental refresh on empty cache, and must preserve history_scope == "all".
    owner.schedule_history()
    assert await owner._fill_task is True
    assert manager.get_history_scope() == "all"
    assert manager.get_coverage_status(
        start_ms=hsl_live.runtime.history_start_ms(bot, NOW_MS), end_ms=NOW_MS
    )["ready"] is True


@pytest.mark.asyncio
async def test_fake_live_wrapper_preserves_hsl_proof_on_cold_cache_and_zero_on_ordinary(
    tmp_path,
):
    from exchanges.fake import FakeCCXTClient
    import tools.run_fake_live as runner

    fetcher = _StubFetcher(events=[_raw_fill("fake-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="fake", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.ensure_loaded()
    assert manager.cache.get_covered_start_ms() == 0

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, exchange="fake", hsl_span_minutes=288.0)
    fake_client = FakeCCXTClient.__new__(FakeCCXTClient)
    fake_client.now_ms = NOW_MS
    bot.cca = fake_client
    runner._install_runtime_overrides(bot, {})
    expected_start = hsl_live.runtime.history_start_ms(bot, NOW_MS)

    # Cold unproven fake cache: prove_hsl_window=True must prove coverage instead of bypassing via since_ms=0.
    assert await bot.update_pnls(source="hsl", prove_hsl_window=True) is True
    assert fetcher.calls == [(expected_start, None)]
    assert manager.cache.get_covered_start_ms() == expected_start
    assert manager.get_history_scope() == "window"

    # Once proven, ordinary fake refresh, already-proven prove_hsl_window, and explicit
    # since_ms=0 retain the zero-start path without clobbering covered_start_ms.
    fetcher.calls.clear()
    assert await bot.update_pnls(source="hsl") is True
    assert fetcher.calls == [(0, None)]
    assert manager.cache.get_covered_start_ms() == expected_start

    fetcher.calls.clear()
    assert await bot.update_pnls(source="hsl", prove_hsl_window=True) is True
    assert fetcher.calls == [(0, None)]
    assert manager.cache.get_covered_start_ms() == expected_start

    fetcher.calls.clear()
    assert await bot.update_pnls(source="hsl", since_ms=0) is True
    assert fetcher.calls == [(0, None)]
    assert manager.cache.get_covered_start_ms() == expected_start


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["window", "all"])
async def test_empty_certified_cache_bridges_downtime_from_last_refresh_checkpoint(
    tmp_path, scope
):
    checkpoint_ms = NOW_MS - 2 * 3_600_000
    downtime_fill_ms = NOW_MS - 90 * 60_000  # Outside 10-minute recent overlap.
    exchange = "fake" if scope == "all" else "binance"
    fetcher = _StubFetcher(events=[])
    manager = FillEventsManager(
        exchange=exchange, user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    bot = _make_hsl_bot(manager, now_ms=NOW_MS, exchange=exchange, hsl_span_minutes=288.0)
    horizon_start = hsl_live.runtime.history_start_ms(bot, NOW_MS)
    if scope == "all":
        await manager.refresh(start_ms=None, end_ms=None)
        manager.set_history_scope("all")
    else:
        await manager.refresh_for_lookback(horizon_start)
        manager.set_history_scope("window")
    # Persist a 2-hour-old refresh checkpoint on an empty certified cache (simulating downtime).
    metadata = manager.cache.load_metadata()
    metadata["last_refresh_ms"] = checkpoint_ms
    manager.cache.save_metadata(metadata)

    # Restart with a fresh manager reading the persisted empty cache while the exchange
    # now has a fill from 90 minutes earlier during downtime.
    restarted_fetcher = _StubFetcher(events=[_raw_fill("downtime-1", downtime_fill_ms)])
    restarted_manager = FillEventsManager(
        exchange=exchange, user="fixture", fetcher=restarted_fetcher, cache_path=tmp_path
    )
    await restarted_manager.ensure_loaded()
    assert restarted_manager.get_events() == []
    assert restarted_manager.get_coverage_status(start_ms=horizon_start, end_ms=NOW_MS)[
        "ready"
    ] is True

    restarted_bot = _make_hsl_bot(
        restarted_manager, now_ms=NOW_MS, exchange=exchange, hsl_span_minutes=288.0
    )
    owner = hsl_live.Owner(restarted_bot)
    owner._schedule_clock = lambda: 500.0
    owner._next_history_window = 0.0

    owner.schedule_history()
    assert await owner._fill_task is True

    # Must resume from the prior checkpoint (minus 10m overlap), capturing the 90m-old fill.
    assert restarted_fetcher.calls == [(checkpoint_ms - 10 * 60_000, None)]
    assert [ev.id for ev in restarted_manager.get_events()] == ["downtime-1"]
    assert restarted_manager.get_history_scope() == scope
    assert restarted_manager.get_coverage_status(start_ms=horizon_start, end_ms=NOW_MS)[
        "ready"
    ] is True


@pytest.mark.asyncio
async def test_hsl_slow_failed_window_repair_anchors_backoff_at_completion_time(tmp_path):
    schedule_clock = [100.0]
    fetcher = _StubFetcher(events=[])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.ensure_loaded()
    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_span_minutes=288.0)

    async def slow_failing_update_pnls(**kwargs):
        # Simulate a slow failing repair exceeding the 900s pre-scheduled window deadline.
        schedule_clock[0] += 901.0
        raise NetworkError("slow timeout")

    bot.update_pnls = slow_failing_update_pnls
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history_window = 0.0

    # Failure 1: starts at 100.0, fails at 1001.0 -> retry anchored at 1001.0 + 60.0 = 1061.0.
    owner.schedule_history()
    assert await owner._fill_task is False
    assert owner._next_history_window == 1061.0
    assert owner._next_history_window > schedule_clock[0]

    # Failure 2: starts at 1061.0, fails at 1962.0 -> retry anchored at 1962.0 + 120.0 = 2082.0.
    schedule_clock[0] = owner._next_history_window
    owner.schedule_history()
    assert await owner._fill_task is False
    assert owner._next_history_window == 2082.0
    assert owner._next_history_window > schedule_clock[0]

    # Slow rate-limited failure with short Retry-After still retains completion-anchored backoff.
    async def slow_rate_limited_update_pnls(**kwargs):
        schedule_clock[0] += 901.0
        err = RateLimitExceeded("slow rate limit")
        err.retry_after_seconds = 45.0
        raise err

    bot.update_pnls = slow_rate_limited_update_pnls
    schedule_clock[0] = owner._next_history_window
    owner.schedule_history()
    assert await owner._fill_task is False
    assert owner._next_history_window == 2082.0 + 901.0 + 240.0


@pytest.mark.asyncio
async def test_fake_live_queued_proof_under_lock_contention_falls_back_to_zero_start(
    tmp_path,
):
    from exchanges.fake import FakeCCXTClient
    import tools.run_fake_live as runner

    first_started = asyncio.Event()
    release_first = asyncio.Event()

    class _ContendedFetcher(_StubFetcher):
        def __init__(self, events):
            super().__init__(events=events)
            self._blocked_once = False

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            if not self._blocked_once:
                self._blocked_once = True
                first_started.set()
                await release_first.wait()
            return await super().fetch(since_ms, until_ms, detail_cache, on_batch=on_batch)

    fetcher = _ContendedFetcher(events=[_raw_fill("fake-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="fake", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.ensure_loaded()
    assert manager.cache.get_covered_start_ms() == 0

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, exchange="fake", hsl_span_minutes=288.0)
    fake_client = FakeCCXTClient.__new__(FakeCCXTClient)
    fake_client.now_ms = NOW_MS
    bot.cca = fake_client
    runner._install_runtime_overrides(bot, {})
    expected_start = hsl_live.runtime.history_start_ms(bot, NOW_MS)

    # Task A acquires the fill lock on the cold fake cache and proves coverage.
    task_a = asyncio.create_task(bot.update_pnls(source="hsl", prove_hsl_window=True))
    await asyncio.wait_for(first_started.wait(), 1.0)

    # While Task A holds the lock (cache still unproven), Task B queues a second proof.
    task_b = asyncio.create_task(bot.update_pnls(source="hsl", prove_hsl_window=True))
    await asyncio.sleep(0.01)

    # A new scenario fill appears before Task B runs; wall-clock refresh_latest would skip it.
    fetcher.events.append(_raw_fill("fake-2", NOW_MS - 30_000))
    release_first.set()

    assert await asyncio.wait_for(task_a, 2.0) is True
    assert await asyncio.wait_for(task_b, 2.0) is True

    assert fetcher.calls == [(expected_start, None), (0, None)]
    assert {ev.id for ev in manager.get_events()} == {"fake-1", "fake-2"}
    assert manager.cache.get_covered_start_ms() == expected_start
    assert manager.get_history_scope() == "window"


@pytest.mark.asyncio
async def test_hsl_periodic_history_repairs_new_gap_then_resumes_incremental(tmp_path):
    exchange_clock = [NOW_MS]
    schedule_clock = [100.0]
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_span_minutes=288.0)
    bot.get_exchange_time = lambda: int(exchange_clock[0])
    recorded_kwargs: list[dict] = []
    real_update_pnls = bot.update_pnls

    async def tracked_update_pnls(**kwargs):
        recorded_kwargs.append(dict(kwargs))
        return await real_update_pnls(**kwargs)

    bot.update_pnls = tracked_update_pnls
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]

    # 1. Initial unproven window -> requests HSL window proof and certifies coverage.
    initial_start = hsl_live.runtime.history_start_ms(bot, exchange_clock[0])
    owner.schedule_history()
    assert await owner._fill_task is True
    assert recorded_kwargs == [{"source": "hsl", "prove_hsl_window": True}]
    assert manager.cache.get_covered_start_ms() == initial_start

    # 2. Inject a known gap inside the HSL horizon before the next 900s window check.
    schedule_clock[0] = 1000.0
    exchange_clock[0] = NOW_MS + 900_000
    gap_start = exchange_clock[0] - 3_600_000
    gap_end = exchange_clock[0] - 1_800_000
    manager.cache.add_known_gap(gap_start, gap_end, reason=GAP_REASON_FETCH_FAILED)
    recorded_kwargs.clear()
    fetcher.calls.clear()

    owner.schedule_history()
    assert await owner._fill_task is True
    assert recorded_kwargs == [{"source": "hsl", "prove_hsl_window": True}]
    assert (gap_start, gap_end) in fetcher.calls
    assert manager.cache.get_known_gaps() == []

    # 3. Once the gap is cleared, the next 900s check returns to normal incremental refresh.
    schedule_clock[0] = 1900.0
    exchange_clock[0] = NOW_MS + 1_800_000
    recorded_kwargs.clear()

    owner.schedule_history()
    assert await owner._fill_task is True
    assert recorded_kwargs == [{"source": "hsl"}]


@pytest.mark.asyncio
async def test_update_pnls_since_ms_fallback_without_refresh_for_lookback():
    wide_start = NOW_MS - 5 * DAY

    class _MinimalCache:
        def __init__(self):
            self.covered_start_ms = 0

        def mark_covered_start(self, start_ms):
            self.covered_start_ms = int(start_ms)

    class _MinimalManager:
        def __init__(self, *, history_scope="unknown", fail=False, with_coverage_api=True):
            self.cache = _MinimalCache()
            self.history_scope = history_scope
            self.refresh = AsyncMock(
                side_effect=NetworkError("offline failure") if fail else None
            )
            if with_coverage_api:
                self.get_coverage_status = self._get_coverage_status

        def _get_coverage_status(self, *, start_ms=None, end_ms=None):
            if self.history_scope == "all":
                return {"ready": True, "reason": "full_history"}
            ready = (
                start_ms is not None
                and self.cache.covered_start_ms > 0
                and self.cache.covered_start_ms <= int(start_ms)
            )
            return {
                "ready": ready,
                "reason": "window_covered" if ready else "window_coverage_not_proven",
            }

        def get_events(self, start_ms=None):
            return []

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    manager = _MinimalManager(history_scope="unknown", with_coverage_api=True)
    bot = _make_hsl_bot(manager, now_ms=NOW_MS)
    assert await bot.update_pnls(source="hsl", since_ms=wide_start) is True
    manager.refresh.assert_awaited_once_with(start_ms=wide_start, end_ms=None)
    assert manager.cache.covered_start_ms == wide_start
    assert manager.history_scope == "window"

    # Without a canonical coverage API, scope stays fail-closed ("unknown").
    no_api_manager = _MinimalManager(history_scope="unknown", with_coverage_api=False)
    no_api_bot = _make_hsl_bot(no_api_manager, now_ms=NOW_MS)
    assert await no_api_bot.update_pnls(source="hsl", since_ms=wide_start) is True
    assert no_api_manager.cache.covered_start_ms == wide_start
    assert no_api_manager.history_scope == "unknown"

    all_manager = _MinimalManager(history_scope="all", with_coverage_api=True)
    all_bot = _make_hsl_bot(all_manager, now_ms=NOW_MS)
    assert await all_bot.update_pnls(source="hsl", since_ms=wide_start) is True
    assert all_manager.history_scope == "all"

    failing_manager = _MinimalManager(history_scope="unknown", fail=True, with_coverage_api=True)
    failing_bot = _make_hsl_bot(failing_manager, now_ms=NOW_MS)
    with pytest.raises(NetworkError):
        await failing_bot.update_pnls(source="hsl", since_ms=wide_start)
    assert failing_manager.cache.covered_start_ms == 0
    assert failing_manager.history_scope == "unknown"


@pytest.mark.asyncio
async def test_cancelled_schedule_history_does_not_leak_window_flag_to_direct_refresh(
    tmp_path,
):
    fetcher = _StubFetcher(events=[])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    bot = _make_hsl_bot(manager, now_ms=NOW_MS)
    calls: list[dict] = []

    async def fake_update_pnls(**kwargs):
        calls.append(dict(kwargs))
        return True

    bot.update_pnls = fake_update_pnls
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: 100.0
    owner._next_history_window = 0.0

    owner.schedule_history()
    owner._fill_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner._fill_task

    assert await owner._refresh_history({"since_ms": 0}) is True
    assert calls == [{"source": "hsl", "since_ms": 0}]


@pytest.mark.asyncio
async def test_hsl_retry_after_gates_both_window_and_recent_fill_paths_including_hyperliquid(
    tmp_path,
):
    from fill_events_manager import HyperliquidFetcher

    schedule_clock = [100.0]
    api_calls: list[dict] = []
    fail_with_retry_after = [True]

    class _FakeHyperliquidApi:
        async def fetch_my_trades(self, *, since=None, limit=None, params=None):
            api_calls.append({"since": since, "limit": limit})
            if fail_with_retry_after[0]:
                err = RateLimitExceeded("429 rate limited")
                err.retry_after_seconds = 1200.0
                raise err
            return []

    fetcher = HyperliquidFetcher(_FakeHyperliquidApi(), symbol_resolver=lambda s: s)
    manager = FillEventsManager(
        exchange="hyperliquid", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    bot = _make_hsl_bot(
        manager, now_ms=NOW_MS, exchange="hyperliquid", hsl_span_minutes=288.0
    )
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0
    owner._next_history_window = 0.0

    # Clock 100: header-bearing 429 must propagate immediately (1 call, not 5 internal retries)
    # and gate BOTH window repair and 5s recent fill scheduling until 100 + 1200 = 1300.
    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is False
    assert len(api_calls) == 1
    assert owner._next_history_window == 1300.0
    assert owner._next_history == 1300.0
    assert owner._history_retry_after == 1300.0

    # Clock 105: neither the 5s periodic tick nor a direct schedule_history() hits the endpoint.
    schedule_clock[0] = 105.0
    prev_task = owner._fill_task
    owner._schedule_periodic_history(105.0)
    assert owner._fill_task is prev_task
    owner.schedule_history()
    assert owner._fill_task is prev_task
    assert len(api_calls) == 1

    # Clock 1300: Retry-After has elapsed; recovery succeeds and certifies coverage.
    fail_with_retry_after[0] = False
    schedule_clock[0] = 1300.0
    owner._schedule_periodic_history(1300.0)
    assert await owner._fill_task is True
    assert len(api_calls) == 2
    assert manager.cache.get_covered_start_ms() == hsl_live.runtime.history_start_ms(
        bot, NOW_MS
    )


@pytest.mark.asyncio
async def test_hsl_strict_lookback_repair_respects_window_backoff_deadline(tmp_path):
    schedule_clock = [100.0]
    gap_start = NOW_MS - 5 * 60_000
    gap_end = NOW_MS - 4 * 60_000
    fetcher = _StubFetcher(events=[], fail_error=NetworkError("gap retry outage"))
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.ensure_loaded()
    manager.cache.add_known_gap(gap_start, gap_end, reason=GAP_REASON_FETCH_FAILED)

    # Entry cooldown (15m) creates a strict lookback overlapping the same failed gap.
    bot = _make_hsl_bot(
        manager,
        now_ms=NOW_MS,
        hsl_span_minutes=288.0,
        cooldown_minutes=15.0,
    )
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0
    owner._next_history_window = 0.0

    # Clock 100: failed repair sets 60s backoff for both window and strict lookback retry
    # while keeping ordinary fills unconfirmed (fail-closed) and 5s strict-readiness polling.
    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is False
    assert len(fetcher.calls) == 1
    assert owner._next_history_window == 160.0
    assert owner._strict_lookback_retry_at == 160.0
    assert owner._next_history == 105.0
    assert "fills" in bot._authoritative_pending_confirmations

    # Clock 105: the 5s tick rechecks strict readiness (still False) and must NOT
    # bypass the 60s backoff into needs_lookback_refresh.
    schedule_clock[0] = 105.0
    prev_task = owner._fill_task
    owner._schedule_periodic_history(105.0)
    assert owner._fill_task is prev_task
    owner.schedule_history()
    assert owner._fill_task is prev_task
    assert len(fetcher.calls) == 1

    # Clock 160: backoff elapsed; retry clears the gap and proves coverage.
    fetcher.fail_error = None
    schedule_clock[0] = 160.0
    owner._schedule_periodic_history(160.0)
    assert await owner._fill_task is True
    assert manager.cache.get_known_gaps() == []
    assert manager.cache.get_covered_start_ms() > 0
    assert owner._next_history == 165.0
    assert owner._strict_lookback_retry_at == 0.0


@pytest.mark.asyncio
async def test_hsl_strict_lookback_resumes_periodic_fills_when_gap_ages_out(tmp_path):
    exchange_clock = [NOW_MS]
    schedule_clock = [100.0]
    # Gap sits near the older edge of the 16-minute entry-cooldown lookback.
    gap_start = NOW_MS - 15 * 60_000 - 30_000
    gap_end = NOW_MS - 15 * 60_000 - 10_000
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(NOW_MS - 20 * 60_000)
    manager.set_history_scope("window")
    manager.cache.add_known_gap(gap_start, gap_end, reason=GAP_REASON_FETCH_FAILED)
    fetcher.calls.clear()
    fetcher.fail_error = NetworkError("transient gap error")

    bot = _make_hsl_bot(
        manager,
        now_ms=NOW_MS,
        hsl_span_minutes=288.0,
        cooldown_minutes=15.0,
    )
    bot.get_exchange_time = lambda: int(exchange_clock[0])
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0
    owner._next_history_window = 0.0

    # Clock 100: gap overlaps both strict cooldown (16m) and HSL -> fails and backs off to 160.
    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is False
    assert owner._next_history_window == 160.0
    assert owner._strict_lookback_retry_at == 160.0
    assert len(fetcher.calls) == 1

    # Clock 105: gap still overlaps strict cooldown -> skipped without fetching.
    schedule_clock[0] = 105.0
    prev_task = owner._fill_task
    owner._schedule_periodic_history(105.0)
    assert owner._fill_task is prev_task
    assert len(fetcher.calls) == 1

    # Clock 110: exchange time advances 2 minutes so the gap ages out of entry cooldown's
    # 16m lookback while remaining inside HSL's 24h horizon. Strict coverage is now ready,
    # so the 5s tick must resume recent fills immediately while keeping HSL repair at 160.
    fetcher.fail_error = None
    exchange_clock[0] = NOW_MS + 2 * 60_000
    schedule_clock[0] = 110.0
    owner._schedule_periodic_history(110.0)
    assert owner._fill_task is not prev_task
    assert await owner._fill_task is True
    assert owner._strict_lookback_retry_at == 0.0
    assert owner._next_history_window == 160.0
    assert len(fetcher.calls) == 2


@pytest.mark.asyncio
async def test_hsl_settling_deferral_does_not_reapply_expired_retry_after(
    tmp_path, monkeypatch
):
    from live import position_fill_sync

    schedule_clock = [100.0]
    rl_err = RateLimitExceeded("429")
    rl_err.retry_after_seconds = 1200.0
    fetcher = _StubFetcher(events=[], fail_error=rl_err)
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_span_minutes=288.0)
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0
    owner._next_history_window = 0.0

    # Clock 100: 429 with Retry-After=1200 sets deadlines to 1300.
    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is False
    assert bot._last_fill_refresh_retry_after_seconds == 1200.0
    assert owner._history_retry_after == 1300.0
    assert owner._next_history == 1300.0
    assert owner._next_history_window == 1300.0

    # Clock 1300: Retry-After expired. Task is scheduled while fetch_ready is True, then
    # positions enter settling during the 1ms sleep so update_pnls defers locally without I/O.
    schedule_clock[0] = 1300.0
    fetcher.fail_error = None
    sync = position_fill_sync.state(bot)
    sync.clock = lambda: schedule_clock[0]
    sync.observe({(SYMBOL, "long"): (0.0, 0.0)})
    original_sleep = asyncio.sleep

    async def trigger_settling_during_sleep(delay, *args, **kwargs):
        sync.observe({(SYMBOL, "long"): (1.0, 100.0)})
        return await original_sleep(delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", trigger_settling_during_sleep)
    owner._schedule_periodic_history(1300.0)
    assert await owner._fill_task is False
    # Expired Retry-After must NOT be reapplied on a local settling deferral,
    # and the local skip must not increment failure backoff.
    assert bot._last_fill_refresh_retry_after_seconds == 0.0
    assert bot._last_fill_refresh_block_reason == "position_fill_settling"
    assert owner._history_retry_after == 1300.0
    assert owner._history_window_retry_failures == 1
    assert owner._next_history == 1305.0
    assert owner._next_history_window == 1300.0


@pytest.mark.asyncio
async def test_hsl_settling_skip_does_not_backoff_or_block_strict_lookback_after_settling(
    tmp_path, monkeypatch
):
    from live import position_fill_sync

    schedule_clock = [100.0]
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    bot = _make_hsl_bot(
        manager,
        now_ms=NOW_MS,
        hsl_span_minutes=288.0,
        cooldown_minutes=15.0,
    )
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0
    owner._next_history_window = 0.0

    # Clock 100: scheduled while fetch_ready is True, then position changes during sleep
    # so update_pnls returns False solely due to position_fill_settling (no exchange fetch).
    sync = position_fill_sync.state(bot)
    sync.clock = lambda: schedule_clock[0]
    sync.observe({(SYMBOL, "long"): (0.0, 0.0)})
    original_sleep = asyncio.sleep
    triggered = [False]

    async def trigger_settling_once(delay, *args, **kwargs):
        if not triggered[0]:
            triggered[0] = True
            sync.observe({(SYMBOL, "long"): (1.0, 100.0)})
        return await original_sleep(delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", trigger_settling_once)
    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is False
    assert bot._last_fill_refresh_block_reason == "position_fill_settling"
    assert fetcher.calls == []
    assert getattr(owner, "_history_window_retry_failures", 0) == 0
    assert getattr(owner, "_strict_lookback_retry_at", 0.0) == 0.0
    assert owner._next_history_window == 100.0
    assert owner._next_history == 105.0

    # Clock 105: settling window expires; periodic history retries immediately on normal
    # 5-second cadence instead of waiting 60s+ for a false failure backoff.
    # Strict lookback (16m) succeeds first without triggering failure backoff, leaving
    # the wider HSL window eligible on the next 5s tick.
    schedule_clock[0] = 105.0
    prev_task = owner._fill_task
    owner._schedule_periodic_history(105.0)
    assert owner._fill_task is not prev_task
    assert await owner._fill_task is True
    assert len(fetcher.calls) == 1
    assert getattr(owner, "_history_window_retry_failures", 0) == 0
    assert owner._strict_lookback_retry_at == 0.0
    assert owner._next_history_window == 105.0
    assert owner._next_history == 110.0

    # Clock 110: wider 24h HSL window is proved cleanly on the next 5s tick.
    schedule_clock[0] = 110.0
    owner._schedule_periodic_history(110.0)
    assert await owner._fill_task is True
    assert len(fetcher.calls) == 2
    assert owner._history_window_retry_failures == 0
    assert owner._strict_lookback_retry_at == 0.0
    assert owner._next_history_window == 1010.0


@pytest.mark.asyncio
async def test_hsl_fetch_skipped_does_not_backoff_and_next_real_failure_does(tmp_path):
    schedule_clock = [100.0]
    fetcher = _StubFetcher(events=[])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    bot = _make_hsl_bot(
        manager,
        now_ms=NOW_MS,
        hsl_span_minutes=288.0,
        cooldown_minutes=15.0,
    )
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0
    owner._next_history_window = 0.0

    # First attempt: operation returns False -> FetchSkipped -> local skip, no backoff.
    original_refresh_for_lookback = manager.refresh_for_lookback
    skip_once = [True]

    async def maybe_skip(*args, **kwargs):
        if skip_once[0]:
            skip_once[0] = False
            return False
        return await original_refresh_for_lookback(*args, **kwargs)

    manager.refresh_for_lookback = maybe_skip
    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is False
    assert bot._last_fill_refresh_block_reason == "fill_refresh_skipped"
    assert getattr(owner, "_history_window_retry_failures", 0) == 0
    assert getattr(owner, "_strict_lookback_retry_at", 0.0) == 0.0
    assert owner._next_history_window == 100.0
    assert owner._next_history == 105.0

    # Second attempt at clock 105: real exchange error must clear stale block reason and back off.
    schedule_clock[0] = 105.0
    fetcher.fail_error = NetworkError("real exchange failure")
    owner._schedule_periodic_history(105.0)
    assert await owner._fill_task is False
    assert bot._last_fill_refresh_block_reason is None
    assert owner._history_window_retry_failures == 1
    assert owner._next_history_window == 165.0
    assert owner._strict_lookback_retry_at == 165.0


@pytest.mark.asyncio
async def test_hsl_strict_lookback_commits_fills_and_confirmation_before_widening_rate_limit(
    tmp_path,
):
    schedule_clock = [100.0]
    strict_fill = _raw_fill("f-strict", NOW_MS - 60_000)
    fetcher = _StubFetcher(events=[strict_fill])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    bot = _make_hsl_bot(
        manager,
        now_ms=NOW_MS,
        hsl_span_minutes=288.0,
        cooldown_minutes=15.0,
    )
    logged_new_ids: list[list[str]] = []
    bot._log_new_fill_events = lambda events: logged_new_ids.append(
        [str(getattr(ev, "id", "")) for ev in events]
    )
    confirmation_requests: list[set[str]] = []
    original_request_confirmation = bot._request_authoritative_confirmation

    def record_confirmation(surfaces):
        confirmation_requests.append(set(surfaces))
        return original_request_confirmation(surfaces)

    bot._request_authoritative_confirmation = record_confirmation
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0
    owner._next_history_window = 0.0

    # Tick 1 (clock 100): strict lookback commits f-strict and processes new-fill logging
    # and account confirmation in full before any wider HSL attempt.
    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is True
    assert logged_new_ids == [["f-strict"]]
    assert any("positions" in req and "balance" in req for req in confirmation_requests)
    assert getattr(owner, "_history_window_retry_failures", 0) == 0
    assert owner._strict_lookback_retry_at == 0.0
    assert owner._next_history_window == 100.0
    assert owner._next_history == 105.0

    # Tick 2 (clock 105): wider HSL window hits 429 with Retry-After=1200.
    # Retry-After is preserved, backoff applies to HSL repair, and f-strict was never lost.
    rl_err = RateLimitExceeded("429")
    rl_err.retry_after_seconds = 1200.0
    fetcher.fail_error = rl_err
    schedule_clock[0] = 105.0
    owner._schedule_periodic_history(105.0)
    assert await owner._fill_task is False
    assert owner._history_retry_after == 1305.0
    assert owner._next_history == 1305.0
    assert owner._next_history_window == 1305.0
    assert owner._history_window_retry_failures == 1
    assert owner._strict_lookback_retry_at == 0.0
    assert len(fetcher.calls) == 2


@pytest.mark.asyncio
async def test_hsl_gap_repair_commits_new_fills_and_confirmation_when_tail_fetch_hits_429(
    tmp_path,
):
    schedule_clock = [100.0]
    gap_start = NOW_MS - 6 * 3_600_000
    gap_end = NOW_MS - 5 * 3_600_000
    gap_fill = _raw_fill("f-gap", gap_start + 1_800_000)

    class _GapThen429Fetcher(_StubFetcher):
        def __init__(self):
            super().__init__(events=[_raw_fill("f-1", NOW_MS - 60_000)])
            self.fail_tail = False

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            if self.fail_tail and until_ms is None:
                err = RateLimitExceeded("429 on tail fetch")
                err.retry_after_seconds = 1200.0
                raise err
            matched = [
                dict(ev)
                for ev in self.events
                if (since_ms is None or int(ev["timestamp"]) >= int(since_ms))
                and (until_ms is None or int(ev["timestamp"]) <= int(until_ms))
            ]
            if on_batch is not None and matched:
                on_batch(matched)
            return matched

    fetcher = _GapThen429Fetcher()
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(NOW_MS - 24 * 3_600_000)
    manager.set_history_scope("window")
    manager.cache.add_known_gap(gap_start, gap_end, reason=GAP_REASON_FETCH_FAILED)
    fetcher.events.append(gap_fill)
    fetcher.calls.clear()
    fetcher.fail_tail = True

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_span_minutes=288.0)
    logged_new_ids: list[list[str]] = []
    bot._log_new_fill_events = lambda events: logged_new_ids.append(
        [str(getattr(ev, "id", "")) for ev in events]
    )
    confirmation_requests: list[set[str]] = []
    original_request_confirmation = bot._request_authoritative_confirmation

    def record_confirmation(surfaces):
        confirmation_requests.append(set(surfaces))
        return original_request_confirmation(surfaces)

    bot._request_authoritative_confirmation = record_confirmation
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0
    owner._next_history_window = 0.0

    # Clock 100: bounded gap retry commits f-gap, then follow-up refresh_latest hits 429.
    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is False
    assert len(fetcher.calls) == 2
    assert fetcher.calls[0] == (gap_start, gap_end)
    assert fetcher.calls[1][1] is None
    assert logged_new_ids == [["f-gap"]]
    assert any("positions" in req and "balance" in req for req in confirmation_requests)
    assert any(getattr(ev, "id", "") == "f-gap" for ev in manager.get_events())
    assert owner._history_retry_after == 1300.0
    assert owner._next_history == 1300.0
    assert owner._next_history_window == 1300.0
    assert owner._history_window_retry_failures == 1

    # Clock 1300: subsequent healthy refresh must not double-log f-gap.
    fetcher.fail_tail = False
    schedule_clock[0] = 1300.0
    owner._schedule_periodic_history(1300.0)
    assert await owner._fill_task is True
    assert logged_new_ids == [["f-gap"]]


@pytest.mark.asyncio
async def test_periodic_history_backs_off_when_hsl_disabled_and_idle(tmp_path):
    schedule_clock = [100.0]
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(NOW_MS - 3_600_000)
    manager.set_history_scope("window")
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_enabled=False, cooldown_minutes=15.0)
    bot._ensure_freshness_ledger().begin_epoch()
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0

    # Tick 1 (clock 100): initial bootstrap has fill_epoch == 0, so fast 5s cadence applies.
    owner._schedule_periodic_history(100.0)
    assert owner._next_history == 105.0
    assert await owner._fill_task is True
    assert len(fetcher.calls) == 1

    # Tick 2 (clock 105): HSL disabled, fills confirmed & covered -> backs off to 60s idle cadence.
    schedule_clock[0] = 105.0
    owner._schedule_periodic_history(105.0)
    assert owner._next_history == 165.0
    assert await owner._fill_task is True
    assert len(fetcher.calls) == 2

    # Intermediate ticks during the 60s idle window do not schedule refreshes.
    prev_task = owner._fill_task
    for t in (110.0, 130.0, 164.0):
        schedule_clock[0] = t
        owner._schedule_periodic_history(t)
        assert owner._fill_task is prev_task
    assert len(fetcher.calls) == 2

    # Clock 165: idle cadence elapsed -> next periodic refresh runs and stays on 60s cadence.
    schedule_clock[0] = 165.0
    owner._schedule_periodic_history(165.0)
    assert owner._next_history == 225.0
    assert await owner._fill_task is True
    assert len(fetcher.calls) == 3


@pytest.mark.asyncio
async def test_periodic_history_keeps_fast_cadence_when_hsl_enabled(tmp_path):
    schedule_clock = [100.0]
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(NOW_MS - 24 * 3_600_000)
    manager.set_history_scope("window")
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_enabled=True, hsl_span_minutes=288.0)
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0
    owner._next_history_window = 1000.0

    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is True
    assert owner._next_history == 105.0

    schedule_clock[0] = 105.0
    owner._schedule_periodic_history(105.0)
    assert await owner._fill_task is True
    assert owner._next_history == 110.0
    assert len(fetcher.calls) == 2


@pytest.mark.asyncio
async def test_periodic_history_wakes_immediately_from_idle_on_confirmation_or_failure(tmp_path):
    schedule_clock = [100.0]
    fetcher = _StubFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(NOW_MS - 3_600_000)
    manager.set_history_scope("window")
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_enabled=False, cooldown_minutes=15.0)
    bot._ensure_freshness_ledger().begin_epoch()
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0

    # Bootstrap + enter idle 60s cadence.
    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is True
    schedule_clock[0] = 105.0
    owner._schedule_periodic_history(105.0)
    assert await owner._fill_task is True
    assert owner._next_history == 165.0
    assert len(fetcher.calls) == 2

    # Request fill confirmation at clock 112 (well before 165): must wake immediately!
    bot._request_authoritative_confirmation({"fills"})
    schedule_clock[0] = 112.0
    owner._schedule_periodic_history(112.0)
    assert owner._next_history == 117.0
    assert await owner._fill_task is True
    assert len(fetcher.calls) == 3

    # Once confirmed (account epoch advanced and confirmed), next tick enters idle 60s cadence again.
    bot._ensure_freshness_ledger().begin_epoch()
    schedule_clock[0] = 117.0
    owner._schedule_periodic_history(117.0)
    assert await owner._fill_task is True
    schedule_clock[0] = 122.0
    owner._schedule_periodic_history(122.0)
    assert owner._next_history == 182.0
    assert await owner._fill_task is True
    assert len(fetcher.calls) == 5

    # Position change wakes from idle back to fast cadence even before 182.
    from live import position_fill_sync

    sync = position_fill_sync.state(bot)
    sync.clock = lambda: schedule_clock[0]
    sync.observe({(SYMBOL, "long"): (0.0, 0.0)})
    schedule_clock[0] = 125.0
    sync.observe({(SYMBOL, "long"): (1.0, 100.0)})
    schedule_clock[0] = 131.0
    owner._schedule_periodic_history(131.0)
    assert owner._next_history == 136.0
    assert await owner._fill_task is True
    assert len(fetcher.calls) == 6

    # Next idle refresh that fails must wake _next_history back to fast 5s retry (not stuck at +60s).
    schedule_clock[0] = 136.0
    fetcher.fail_error = NetworkError("transient outage")
    owner._schedule_periodic_history(136.0)
    assert await owner._fill_task is False
    assert owner._next_history == 141.0
    assert "fills" in bot._authoritative_pending_confirmations

    # Explicit Retry-After on a failed idle refresh is still honored.
    fetcher.fail_error = None
    bot._ensure_freshness_ledger().begin_epoch()
    schedule_clock[0] = 141.0
    owner._schedule_periodic_history(141.0)
    assert await owner._fill_task is True
    schedule_clock[0] = 146.0
    rl = RateLimitExceeded("429")
    rl.retry_after_seconds = 300.0
    fetcher.fail_error = rl
    owner._schedule_periodic_history(146.0)
    assert await owner._fill_task is False
    assert owner._next_history == 446.0
    schedule_clock[0] = 151.0
    prev_task = owner._fill_task
    owner._schedule_periodic_history(151.0)
    assert owner._fill_task is prev_task


@pytest.mark.asyncio
@pytest.mark.parametrize("startup", [False, True])
@pytest.mark.parametrize("new_revision", [False, True])
async def test_due_fill_confirmation_follows_only_unsettled_revisions(
    tmp_path, new_revision, startup
):
    from live import position_fill_sync

    clock = [100.0]
    entered, release = asyncio.Event(), asyncio.Event()

    class GatedFetcher(_StubFetcher):
        async def fetch(self, *args, **kwargs):
            entered.set()
            await release.wait()
            return await super().fetch(*args, **kwargs)

    fetcher = GatedFetcher(events=[])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.ensure_loaded()
    manager.cache.mark_covered_start(NOW_MS - DAY)
    manager.set_history_scope("window")
    bot = _make_hsl_bot(manager)
    bot._ensure_freshness_ledger().begin_epoch()
    owner = hsl_live.Owner(bot)
    sync = position_fill_sync.state(bot)
    sync.clock = owner._schedule_clock = lambda: clock[0]
    owner._next_history_window = 1000.0
    if not startup:
        owner._next_history = 104.0
    key = (SYMBOL, "long")
    sync.observe({})
    sync.observe({key: (1.0, 100.0)})

    def tick(now):
        clock[0] = now
        owner._schedule_periodic_history(now)

    for _ in range(20):
        tick(104.0)
    assert not entered.is_set()
    assert owner._last_periodic_history_at == 0.0
    if startup:
        clock[0] = 105.0
        assert owner.schedule_history()  # Direct launch during startup preparation.
    else:
        tick(105.0)
    first = owner._fill_task
    try:
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        if new_revision:
            clock[0] = 106.0
            sync.observe({key: (2.0, 100.0)})
        for _ in range(20):
            tick(110.0)
        assert owner._fill_task is first
        assert owner._last_periodic_history_at == (0.0 if startup else 105.0)
    finally:
        release.set()
        assert await first is True
    assert (key in sync.pending) == new_revision

    tick(111.0)
    if new_revision:
        assert owner._fill_task is not first
        assert await owner._fill_task is True
        assert not sync.pending
        assert owner._next_history == 116.0
        assert len(fetcher.calls) == 2
    else:
        assert owner._fill_task is first
        assert len(fetcher.calls) == 1


@pytest.mark.asyncio
async def test_periodic_history_preserves_idle_backoff_while_own_refresh_in_flight(tmp_path):
    schedule_clock = [95.0]
    entered = asyncio.Event()
    release = asyncio.Event()

    class _GatedFetcher(_StubFetcher):
        def __init__(self, events=None):
            super().__init__(events=events)
            self.block_next = False

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            if self.block_next:
                self.block_next = False
                entered.set()
                await release.wait()
            return await super().fetch(since_ms, until_ms, detail_cache, on_batch=on_batch)

    fetcher = _GatedFetcher(events=[_raw_fill("f-1", NOW_MS - 60_000)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(NOW_MS - 3_600_000)
    manager.set_history_scope("window")
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_enabled=False, cooldown_minutes=15.0)
    bot._ensure_freshness_ledger().begin_epoch()
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0

    # Bootstrap at t=95 so fills are confirmed and covered before entering idle backoff at t=100.
    owner._schedule_periodic_history(95.0)
    assert await owner._fill_task is True
    assert owner._next_history == 100.0

    # Schedule an idle refresh at t=100 (deadline 160) and keep it in flight across ticks.
    fetcher.block_next = True
    schedule_clock[0] = 100.0
    owner._schedule_periodic_history(100.0)
    idle_task = owner._fill_task
    assert owner._next_history == 160.0
    assert owner._next_history_is_idle is True
    assert owner._fill_task_is_idle_periodic is True
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    assert not idle_task.done()

    # Ticking at t=101 while the idle refresh is still running must NOT shorten its 60s deadline.
    schedule_clock[0] = 101.0
    owner._schedule_periodic_history(101.0)
    assert owner._next_history == 160.0
    assert owner._next_history_is_idle is True
    assert owner._fill_task is idle_task

    # A genuine confirmation request at t=102 while the idle refresh is in flight MUST shorten
    # the deadline back to fast 5s cadence (100 + 5 = 105).
    bot._request_authoritative_confirmation({"fills"})
    schedule_clock[0] = 102.0
    owner._schedule_periodic_history(102.0)
    assert owner._next_history == 105.0
    assert owner._next_history_is_idle is False
    assert owner._fill_task is idle_task

    release.set()
    assert await idle_task is True


@pytest.mark.asyncio
@pytest.mark.parametrize("already_confirming", [False, True])
async def test_confirmation_during_fetch_preserves_next_wide_overlap(
    tmp_path, monkeypatch, already_confirming
):
    from datetime import datetime, timezone

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(NOW_MS / 1000, tz=tz or timezone.utc)

    monkeypatch.setattr("fill_events_manager.datetime", Clock)
    selected, release = asyncio.Event(), asyncio.Event()

    class GatedFetcher(_StubFetcher):
        async def fetch(self, *args, **kwargs):
            rows = await super().fetch(*args, **kwargs)
            if self.block:
                selected.set()
                await release.wait()
            return rows

    fetcher = GatedFetcher([_raw_fill("seed", NOW_MS - 90 * 60_000)])
    fetcher.block = False
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(NOW_MS - 120 * 60_000)
    manager.set_history_scope("window")
    bot = _make_hsl_bot(manager, hsl_enabled=False, cooldown_minutes=15.0)
    owner = hsl_live.Owner(bot)
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    if already_confirming:
        bot._request_authoritative_confirmation({"fills"})
    fetcher.block = True
    clock = [100.0]
    owner._schedule_clock = lambda: clock[0]
    owner._schedule_periodic_history(clock[0])
    task = owner._fill_task
    try:
        await asyncio.wait_for(selected.wait(), timeout=2.0)
        expected = 60 if already_confirming else 10
        assert fetcher.calls[-1] == (NOW_MS - expected * 60_000, None)
        bot._mark_account_critical_state_dirty(reason="suspected fill")
        fetcher.events.append(_raw_fill("delayed", NOW_MS - 30 * 60_000))
        ledger.begin_epoch()
        clock[0] = 105.0
        owner._schedule_periodic_history(clock[0])
        assert owner._fill_task is task
    finally:
        fetcher.block = False
        release.set()
        completed = await task
    assert completed is True

    # Publication reached the target, but this request arrived after row selection.
    assert ledger.surface_epoch("fills") == bot._authoritative_pending_confirmations["fills"] == 2
    assert [ev.id for ev in manager.get_events()] == ["seed"]
    clock[0] = 106.0
    owner._schedule_periodic_history(clock[0])
    assert owner._fill_task is not task
    assert owner._next_history == 111.0
    assert await owner._fill_task is True
    assert fetcher.calls[-1] == (NOW_MS - 60 * 60_000, None)
    assert [ev.id for ev in manager.get_events()] == ["seed", "delayed"]

    # Discovering the delayed fill itself requests one more account confirmation.
    ledger.begin_epoch()
    assert await owner._refresh_history({}) is True
    assert fetcher.calls[-1] == (NOW_MS - 60 * 60_000, None)
    assert await owner._refresh_history({}) is True
    assert fetcher.calls[-1] == (NOW_MS - 10 * 60_000, None)


@pytest.mark.asyncio
async def test_periodic_history_keeps_fast_cadence_for_unresolved_trailing_anchor(tmp_path):
    from live import position_fill_sync

    schedule_clock = [95.0]
    initial_fill = _raw_fill("f-1", NOW_MS - 60_000)
    fetcher = _StubFetcher(events=[initial_fill])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(NOW_MS - 3_600_000)
    manager.set_history_scope("window")
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, now_ms=NOW_MS, hsl_enabled=False, cooldown_minutes=15.0)
    bot.positions = {SYMBOL: {"long": {"size": 2.0, "price": 100.0}}}
    bot.price_steps = {SYMBOL: 0.1}
    bot.qty_steps = {SYMBOL: 0.01}
    bot.markets_dict = {}
    bot._completed_candle_health_now_ms = lambda: NOW_MS
    bot._ensure_freshness_ledger().begin_epoch()

    sync = position_fill_sync.state(bot)
    sync.clock = lambda: schedule_clock[0]

    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: schedule_clock[0]
    owner._next_history = 0.0

    # Bootstrap fills at t=95.
    owner._schedule_periodic_history(95.0)
    assert await owner._fill_task is True
    assert owner._next_history == 100.0
    assert bot._trailing_fill_fetch_generation == 1

    # Position change observed at t=100 creates an unresolved trailing anchor waiting for size 2.0.
    schedule_clock[0] = 100.0
    anchor = bot._observe_trailing_position((SYMBOL, "long"), (2.0, 100.0))
    assert anchor.timestamp is None
    assert anchor.wait_started_monotonic == 100.0
    assert anchor.minimum_generation == 2

    # First fill fetch at t=100 completes WITHOUT the matching fill yet: fetch_gen advances to 2
    # (>= minimum_generation) and sync.pending is empty, while anchor.timestamp remains None.
    owner._schedule_periodic_history(100.0)
    assert await owner._fill_task is True
    assert bot._trailing_fill_fetch_generation == 2
    assert not sync.pending
    resolved_ts, detail = bot._resolve_trailing_anchor(
        SYMBOL,
        "long",
        {"timestamp": NOW_MS - 60_000, "epoch": "fill:f-1", "psize": 1.0, "pprice": 100.0},
    )
    assert resolved_ts is None
    assert detail["failed_predicates"] == ["fill_size_mismatch"]
    assert anchor.timestamp is None
    assert owner._next_history == 105.0

    # At t=105 (wait=5s < 15s), fetch_gen is already >= minimum_generation, yet the anchor is
    # still unresolved inside its confirmation window: polling MUST stay at 5.0s (not 60.0s)!
    schedule_clock[0] = 105.0
    owner._schedule_periodic_history(105.0)
    assert await owner._fill_task is True
    assert owner._next_history == 110.0

    # Matching fill arrives for the 10s poll (t=110): poll runs promptly and confirms the anchor.
    matching_fill_ts = NOW_MS - 5_000
    fetcher.events.append(_raw_fill("f-2", matching_fill_ts))
    calls_before = len(fetcher.calls)
    schedule_clock[0] = 110.0
    owner._schedule_periodic_history(110.0)
    assert await owner._fill_task is True
    assert len(fetcher.calls) == calls_before + 1
    assert owner._next_history == 115.0

    resolved_ts, detail = bot._resolve_trailing_anchor(
        SYMBOL,
        "long",
        {"timestamp": matching_fill_ts, "epoch": "fill:f-2", "psize": 2.0, "pprice": 100.0},
    )
    assert resolved_ts == matching_fill_ts
    assert detail is None
    assert anchor.timestamp == matching_fill_ts

    # Once resolved, the next tick at t=115 backs off cleanly to 60.0s idle cadence.
    schedule_clock[0] = 115.0
    owner._schedule_periodic_history(115.0)
    assert await owner._fill_task is True
    assert owner._next_history == 175.0

    # Verify wait-window expiry also restores 60.0s idle backoff even if no fill arrives.
    schedule_clock[0] = 200.0
    bot.positions[SYMBOL]["long"] = {"size": 3.0, "price": 105.0}
    expiring_anchor = bot._observe_trailing_position((SYMBOL, "long"), (3.0, 105.0))
    assert expiring_anchor.timestamp is None
    assert expiring_anchor.wait_started_monotonic == 200.0

    owner._schedule_periodic_history(200.0)
    assert await owner._fill_task is True
    assert owner._next_history == 205.0

    schedule_clock[0] = 205.0
    owner._schedule_periodic_history(205.0)
    assert await owner._fill_task is True
    assert owner._next_history == 210.0

    schedule_clock[0] = 210.0
    owner._schedule_periodic_history(210.0)
    assert await owner._fill_task is True
    assert owner._next_history == 215.0

    # At t=215 (wait_s == 15.0 == MAX_WAIT_SECONDS), wait window has expired -> backs off to 60s.
    schedule_clock[0] = 215.0
    owner._schedule_periodic_history(215.0)
    assert await owner._fill_task is True
    assert owner._next_history == 275.0


def test_periodic_history_idle_returns_false_without_fill_manager():
    from types import SimpleNamespace
    from live.freshness import ACCOUNT_SURFACES, FreshnessLedger

    ledger = FreshnessLedger()
    ledger.begin_epoch()
    for surface in ACCOUNT_SURFACES:
        ledger.stamp(surface, now_ms=1)
    bot = SimpleNamespace(
        config={"live": {}},
        _ensure_freshness_ledger=lambda: ledger,
        _staged_planner_required_surfaces=lambda **kwargs: set(),
    )
    owner = hsl_live.Owner(bot)
    assert owner._periodic_history_idle(100.0) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("hsl_enabled", [False, True])
async def test_empty_tail_fetch_confirms_cached_fill_after_trailing_fallback(tmp_path, hsl_enabled):
    from live import position_fill_sync

    timestamp = NOW_MS - 180_000
    fetcher = _StubFetcher(events=[_raw_fill("opening", timestamp)])
    manager = FillEventsManager(
        exchange="binance", user="fixture", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(NOW_MS - DAY)
    manager.set_history_scope("window")
    before = manager.get_events()
    fetcher.events.clear()
    fetcher.calls.clear()

    bot = _make_hsl_bot(manager, hsl_enabled=hsl_enabled, cooldown_minutes=15.0)
    bot.is_trailing = lambda symbol, pside: pside == "long"
    bot.qty_steps = {SYMBOL: 0.01}
    bot._ensure_freshness_ledger().begin_epoch()
    clock = [0.0]
    position_fill_sync.state(bot).clock = lambda: clock[0]
    bot._apply_positions_snapshot(
        [dict(symbol=SYMBOL, position_side="long", size=1.0, price=100.0)]
    )
    clock[0] = 15.0
    fill = bot._get_last_position_change_anchors()[SYMBOL]["long"]
    assert bot._resolve_trailing_anchor(SYMBOL, "long", fill)[0] == NOW_MS
    assert await bot.update_pnls(source="hsl", since_ms=NOW_MS - 3_600_000)
    assert fetcher.calls and manager.get_events() == before
    assert bot._trailing_fill_fetch_generation == 1
    refreshed = bot._get_last_position_change_anchors()[SYMBOL]["long"]
    assert bot._resolve_trailing_anchor(SYMBOL, "long", refreshed) == (timestamp, None)
