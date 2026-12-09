import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from ccxt.base.errors import (
    AccountNotEnabled,
    AccountSuspended,
    AuthenticationError,
    BadRequest,
    BadSymbol,
    DDoSProtection,
    ExchangeError,
    InvalidNonce,
    NetworkError,
    NotSupported,
    OnMaintenance,
    PermissionDenied,
    RateLimitExceeded,
    RestrictedLocation,
)

from live import hsl_live
from live.market_snapshot import MarketSnapshotUnavailable


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [NetworkError, DDoSProtection, OnMaintenance, RateLimitExceeded])
async def test_cycle_preserves_transport_category_and_retry_delay(error_type):
    failure = error_type("untrusted response")
    failure.retry_after_seconds = 45.0
    bot = SimpleNamespace(
        config={"live": {}},
        refresh_protective_authoritative_state=AsyncMock(side_effect=failure),
        _staged_planner_required_surfaces=lambda **kwargs: set(),
        _begin_live_event_cycle=lambda **kwargs: None,
    )

    result = await hsl_live.owner(bot).cycle()

    category = "network" if error_type is NetworkError else "exchange_backpressure"
    assert result == {
        "updated": False,
        "current_io_unavailable": True,
        "transport_failure": (category, error_type.__name__, 45.0),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_type", "reason", "missing"),
    [
        (NetworkError, "ordinary_transport_unavailable", ()),
        (
            MarketSnapshotUnavailable,
            "prepared_market_inputs_unavailable",
            ("market_snapshot",),
        ),
    ],
)
async def test_completed_ordinary_input_failure_still_services_protection(
    error_type, reason, missing,
):
    bot = SimpleNamespace(
        config={"live": {}},
        refresh_protective_authoritative_state=AsyncMock(return_value=True),
        execute_order_plan_to_exchange=AsyncMock(),
        _begin_live_event_cycle=lambda **kwargs: None,
        _handle_staged_execution_precondition_error=lambda exc: (False, {}),
    )
    owner = hsl_live.owner(bot)
    owner.remember_position = Mock()
    owner.schedule_history = owner.schedule_sources = Mock()
    owner.protect = AsyncMock(return_value=True)
    owner._defer_ordinary = Mock()
    owner._ordinary_plan = AsyncMock(return_value=None)
    failed = asyncio.get_running_loop().create_future()
    failed.set_exception(error_type("ordinary input unavailable"))
    owner._ordinary = failed

    try:
        result = await owner.cycle()

        assert result == {
            "updated": True,
            "ordinary_completed": True,
            "ordinary_executed": False,
            "ordinary_confirmation_cleared": False,
            "protective_work": True,
        }
        owner._defer_ordinary.assert_called_once_with(
            reason, phase="preparation", **({"missing": missing} if missing else {})
        )
        bot.refresh_protective_authoritative_state.assert_awaited_once_with(
            require_balance=True
        )
        owner.protect.assert_awaited_once()
        bot.execute_order_plan_to_exchange.assert_not_awaited()
        assert owner._ordinary is not failed and owner._ordinary is not None
        await owner._ordinary
        owner._ordinary_plan.assert_awaited_once()
    finally:
        owner.cancel_inputs()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_type", "retry_after", "category"),
    [(NetworkError, 45.0, "network"), (RateLimitExceeded, 0.0, "exchange_backpressure")],
)
async def test_completed_ordinary_input_failure_preserves_backpressure(
    error_type, retry_after, category,
):
    failure = error_type("ordinary request rejected")
    failure.retry_after_seconds = retry_after
    bot = SimpleNamespace(
        refresh_protective_authoritative_state=AsyncMock(),
        _begin_live_event_cycle=lambda **kwargs: None,
    )
    owner = hsl_live.owner(bot)
    owner.protect = AsyncMock()
    failed = asyncio.get_running_loop().create_future()
    failed.set_exception(failure)
    owner._ordinary = failed

    assert await owner.cycle() == {
        "updated": False,
        "current_io_unavailable": True,
        "transport_failure": (category, error_type.__name__, retry_after),
    }
    bot.refresh_protective_authoritative_state.assert_not_awaited()
    owner.protect.assert_not_awaited()


@pytest.mark.asyncio
async def test_completed_ordinary_input_nonce_failure_reaches_owner_recovery():
    bot = SimpleNamespace(_begin_live_event_cycle=lambda **kwargs: None)
    owner = hsl_live.owner(bot)
    failed = asyncio.get_running_loop().create_future()
    failure = InvalidNonce("invalid nonce")
    failed.set_exception(failure)
    owner._ordinary = failed

    with pytest.raises(InvalidNonce) as raised:
        await owner.cycle()
    assert raised.value is failure


@pytest.mark.asyncio
async def test_owner_backs_off_transport_and_recovers_after_success(monkeypatch, caplog):
    monkeypatch.setattr(hsl_live, "uniform", lambda start, end: 1.0)
    now = 0.0
    waits = []
    bot = SimpleNamespace(
        _process_failure_state={},
        _current_io_retry_state=hsl_live.CurrentIoRetry(),
        stop_signal_received=False,
        live_value=lambda key: 2.0,
        _maybe_log_health_summary=lambda: None,
        _maybe_log_trailing_status=lambda: None,
        _maybe_log_unstuck_status=lambda: None,
    )

    async def sleep(seconds, *, stage):
        nonlocal now
        waits.append((seconds, stage))
        now += seconds
        if stage == "hsl_execution_delay":
            bot.stop_signal_received = True

    bot._sleep_unless_shutdown = sleep
    transport = {
        "updated": False,
        "current_io_unavailable": True,
        "transport_failure": ("exchange_backpressure", "RateLimitExceeded", 0.0),
    }
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: now
    owner.cycle = AsyncMock(side_effect=[transport] * 11 + [{"updated": True}])

    with caplog.at_level(logging.INFO):
        await owner.run()

    assert waits == [(delay, "current_io_retry") for delay in [10, 20, 40] + [60] * 8] + [
        (2, "hsl_execution_delay")
    ]
    assert caplog.text.count("current I/O retry") == 1
    assert caplog.text.count("outage persists") == 1
    assert "current I/O recovered" in caplog.text
    assert owner._current_io_retry.failures == 0


@pytest.mark.asyncio
async def test_owner_waits_through_server_delay_even_if_sleep_returns_early(monkeypatch):
    monkeypatch.setattr(hsl_live, "uniform", lambda start, end: 1.0)
    now = 0.0
    waits = []
    bot = SimpleNamespace(
        stop_signal_received=False,
        live_value=lambda key: 2.0,
        _maybe_log_health_summary=lambda: None,
        _maybe_log_trailing_status=lambda: None,
        _maybe_log_unstuck_status=lambda: None,
    )

    async def sleep(seconds, *, stage):
        nonlocal now
        waits.append((seconds, stage))
        if stage == "hsl_execution_delay":
            bot.stop_signal_received = True
        else:
            now += min(seconds, 300.0)

    cycle_times = []

    async def cycle():
        cycle_times.append(now)
        if len(cycle_times) == 1:
            return {
                "updated": False,
                "current_io_unavailable": True,
                "transport_failure": ("exchange_backpressure", "RateLimitExceeded", 600.0),
            }
        return {"updated": True}

    bot._sleep_unless_shutdown = sleep
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: now
    owner.cycle = cycle
    await owner.run()

    assert cycle_times == [0.0, 600.0]
    assert waits == [(600.0, "current_io_retry"), (300.0, "current_io_retry"), (2.0, "hsl_execution_delay")]


def test_owner_reports_a_persistent_outage_after_a_long_server_wait(monkeypatch, caplog):
    monkeypatch.setattr(hsl_live, "uniform", lambda start, end: 1.0)
    retry = hsl_live.CurrentIoRetry()
    options = dict(category="exchange_backpressure", error_type="RateLimitExceeded",
                   retry_after=3600.0, execution_delay=2.0)
    retry.record_failure(now=0.0, **options)
    retry.record_failure(now=3600.0, **options)

    assert retry.retry_at == 7200.0
    assert caplog.text.count("outage persists") == 1


@pytest.mark.asyncio
async def test_startup_preparation_finishes_during_current_account_retry_after(monkeypatch):
    failure = RateLimitExceeded("untrusted response")
    failure.retry_after_seconds = 600.0
    refresh_attempted = asyncio.Event()
    preparation_done = asyncio.Event()

    async def refresh(**kwargs):
        refresh_attempted.set()
        raise failure

    async def prepare():
        await refresh_attempted.wait()
        await preparation_done.wait()
        return "prepared"

    bot = SimpleNamespace(
        stop_signal_received=False,
        live_value=lambda key: 2.0,
        refresh_protective_authoritative_state=AsyncMock(side_effect=refresh),
    )
    owner = hsl_live.Owner(bot)
    owner.poll_inputs = lambda: None
    owner.protect = AsyncMock()
    owner._schedule_clock = lambda: 1.0
    original_wait = asyncio.wait
    waits = []

    async def wait(tasks, *, timeout):
        waits.append(timeout)
        if len(waits) == 2:
            preparation_done.set()
            return await original_wait(tasks, timeout=timeout)
        return set(), set(tasks)

    monkeypatch.setattr(asyncio, "wait", wait)
    assert await owner.during_preparation(prepare()) == "prepared"
    assert owner._current_io_retry.retry_at == 601.0
    bot.refresh_protective_authoritative_state.assert_awaited_once()
    owner.protect.assert_not_awaited()


def test_ordinary_failure_diagnostic_recovery_preserves_replacement_retry_state():
    from live.diagnostic_safety import log_process_recovery

    process_diagnostics = {"repeat_signature": "test"}
    retry = hsl_live.CurrentIoRetry(failures=3, retry_at=120.0)
    first = SimpleNamespace(
        _process_failure_state=process_diagnostics, _current_io_retry_state=retry
    )
    owner = hsl_live.Owner(first)
    log_process_recovery(first)

    replacement = hsl_live.Owner(
        SimpleNamespace(
            _process_failure_state=process_diagnostics, _current_io_retry_state=retry
        )
    )
    assert process_diagnostics == {}
    assert replacement._current_io_retry is owner._current_io_retry
    assert replacement._current_io_retry.retry_at == 120.0


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_after", [0.0, 12.0])
async def test_cycle_routes_transient_exchange_error_to_current_io_retry(retry_after):
    failure = ExchangeError("502 Bad Gateway")
    if retry_after > 0.0:
        failure.retry_after_seconds = retry_after
    bot = SimpleNamespace(
        config={"live": {}},
        refresh_protective_authoritative_state=AsyncMock(side_effect=failure),
        _staged_planner_required_surfaces=lambda **kwargs: set(),
        _begin_live_event_cycle=lambda **kwargs: None,
        _is_exchange_time_sync_error=lambda exc: False,
    )

    owner = hsl_live.owner(bot)
    result = await owner.cycle()

    assert result == {
        "updated": False,
        "current_io_unavailable": True,
        "transport_failure": ("exchange_error", "ExchangeError", retry_after),
    }


@pytest.mark.asyncio
async def test_owner_run_backs_off_transient_exchange_error_and_recovers(monkeypatch, caplog):
    monkeypatch.setattr(hsl_live, "uniform", lambda start, end: 1.0)
    now = 0.0
    waits = []
    bot = SimpleNamespace(
        _process_failure_state={},
        _current_io_retry_state=hsl_live.CurrentIoRetry(),
        stop_signal_received=False,
        live_value=lambda key: 2.0,
        _maybe_recover_exchange_time_sync=AsyncMock(return_value=False),
        _is_exchange_time_sync_error=lambda exc: False,
        _maybe_log_health_summary=lambda: None,
        _maybe_log_trailing_status=lambda: None,
        _maybe_log_unstuck_status=lambda: None,
    )

    async def sleep(seconds, *, stage):
        nonlocal now
        waits.append((seconds, stage))
        now += seconds
        if stage == "hsl_execution_delay":
            bot.stop_signal_received = True

    bot._sleep_unless_shutdown = sleep
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: now
    owner.cycle = AsyncMock(
        side_effect=[
            {
                "updated": False,
                "current_io_unavailable": True,
                "transport_failure": ("exchange_error", "ExchangeError", 0.0),
            },
            {
                "updated": False,
                "current_io_unavailable": True,
                "transport_failure": ("exchange_error", "ExchangeError", 0.0),
            },
            {"updated": True},
        ]
    )

    with caplog.at_level(logging.INFO):
        await owner.run()

    assert waits == [
        (2.0, "current_io_retry"),
        (4.0, "current_io_retry"),
        (2.0, "hsl_execution_delay"),
    ]
    assert "current I/O retry" in caplog.text
    assert "current I/O recovered" in caplog.text
    assert owner._current_io_retry.failures == 0
    assert owner._transient_exchange_error_failures == 0


@pytest.mark.asyncio
async def test_owner_run_escalates_sustained_transient_exchange_error(monkeypatch, caplog):
    monkeypatch.setattr(hsl_live, "uniform", lambda start, end: 1.0)
    now = 0.0
    waits = []
    bot = SimpleNamespace(
        _process_failure_state={},
        _current_io_retry_state=hsl_live.CurrentIoRetry(),
        stop_signal_received=False,
        live_value=lambda key: 2.0,
        _maybe_recover_exchange_time_sync=AsyncMock(return_value=False),
        _is_exchange_time_sync_error=lambda exc: False,
        _maybe_log_health_summary=lambda: None,
        _maybe_log_trailing_status=lambda: None,
        _maybe_log_unstuck_status=lambda: None,
    )

    async def sleep(seconds, *, stage):
        nonlocal now
        waits.append((seconds, stage))
        now += seconds

    bot._sleep_unless_shutdown = sleep
    events = []
    bot._emit_live_event = lambda kind, **kwargs: events.append((kind, kwargs))
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: now
    final_error = ExchangeError("500 internal server error")
    total = hsl_live._TRANSIENT_EXCHANGE_ERROR_MAX_RETRIES + 1

    async def failing_cycle():
        failing_cycle.calls += 1
        exc = final_error if failing_cycle.calls == total else ExchangeError("502 Bad Gateway")
        owner._last_transient_exchange_error = exc
        return {
            "updated": False,
            "current_io_unavailable": True,
            "transport_failure": ("exchange_error", "ExchangeError", 0.0),
        }

    failing_cycle.calls = 0
    owner.cycle = failing_cycle

    with caplog.at_level(logging.ERROR):
        with pytest.raises(ExchangeError) as raised:
            await owner.run()

    assert raised.value is final_error
    assert waits == [
        (2.0, "current_io_retry"),
        (4.0, "current_io_retry"),
        (8.0, "current_io_retry"),
        (16.0, "current_io_retry"),
        (32.0, "current_io_retry"),
    ]
    assert "transient exchange error persisted" in caplog.text
    assert owner._transient_exchange_error_failures == 0
    assert any(
        kind == "risk.input.status"
        and kw.get("level") == "error"
        and kw.get("status") == "failed"
        and kw.get("reason_code") == "transient_exchange_error_retry_exhausted"
        and kw.get("data", {}).get("surface") == "account_refresh"
        and kw.get("data", {}).get("retry_count") == total
        for kind, kw in events
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_type",
    [
        AuthenticationError,
        PermissionDenied,
        AccountSuspended,
        AccountNotEnabled,
        BadRequest,
        BadSymbol,
        NotSupported,
        RestrictedLocation,
        ValueError,
        RuntimeError,
    ],
)
async def test_non_transient_exchange_and_contract_errors_fail_fast(error_type):
    failure = error_type("fatal or non-transient error")
    waits = []
    bot = SimpleNamespace(
        config={"live": {}},
        stop_signal_received=False,
        live_value=lambda key: 2.0,
        refresh_protective_authoritative_state=AsyncMock(side_effect=failure),
        _staged_planner_required_surfaces=lambda **kwargs: set(),
        _begin_live_event_cycle=lambda **kwargs: None,
        _is_exchange_time_sync_error=lambda exc: False,
        _maybe_recover_exchange_time_sync=AsyncMock(return_value=False),
        _sleep_unless_shutdown=AsyncMock(side_effect=lambda s, *, stage: waits.append((s, stage))),
    )
    owner = hsl_live.Owner(bot)

    with pytest.raises(error_type) as raised:
        await owner.run()

    assert raised.value is failure
    assert waits == []
    assert owner._current_io_retry.failures == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        InvalidNonce("invalid nonce"),
        ExchangeError("Timestamp for this request is outside of the recvWindow"),
    ],
)
async def test_time_sync_recovery_takes_precedence_over_transient_exchange_retry(failure):
    waits = []
    calls = 0

    async def refresh(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise failure
        bot.stop_signal_received = True
        return False

    async def sleep(seconds, *, stage):
        if bot.stop_signal_received:
            return
        waits.append((seconds, stage))

    bot = SimpleNamespace(
        config={"live": {}},
        stop_signal_received=False,
        _health_errors=0,
        live_value=lambda key: 2.0,
        refresh_protective_authoritative_state=refresh,
        _staged_planner_required_surfaces=lambda **kwargs: set(),
        _begin_live_event_cycle=lambda **kwargs: None,
        _is_exchange_time_sync_error=lambda exc: isinstance(exc, InvalidNonce)
        or "recvWindow" in str(exc),
        _maybe_recover_exchange_time_sync=AsyncMock(return_value=True),
        _sleep_unless_shutdown=sleep,
    )
    owner = hsl_live.Owner(bot)

    await owner.run()

    bot._maybe_recover_exchange_time_sync.assert_awaited_once_with(
        failure, source="run_execution_loop"
    )
    assert bot._health_errors == 1
    assert waits == [(0.5, "exchange_time_sync")]
    assert owner._current_io_retry.failures == 0


@pytest.mark.asyncio
async def test_completed_ordinary_and_startup_read_surfaces_distinguish_transient_vs_auth_exchange_error():
    bot = SimpleNamespace(
        config={"live": {}},
        refresh_protective_authoritative_state=AsyncMock(return_value=True),
        execute_order_plan_to_exchange=AsyncMock(),
        _begin_live_event_cycle=lambda **kwargs: None,
        _handle_staged_execution_precondition_error=lambda exc: (False, {}),
        _is_exchange_time_sync_error=lambda exc: False,
    )
    owner = hsl_live.owner(bot)
    owner.remember_position = Mock()
    owner.schedule_history = owner.schedule_sources = Mock()
    owner.protect = AsyncMock(return_value=False)
    owner._defer_ordinary = Mock()
    owner._ordinary_plan = AsyncMock(return_value=None)

    transient = asyncio.get_running_loop().create_future()
    transient.set_exception(ExchangeError("503 service unavailable"))
    owner._ordinary = transient
    try:
        result = await owner.cycle()
        assert result["updated"] is True
        owner._defer_ordinary.assert_called_once_with(
            "ordinary_transport_unavailable", phase="preparation"
        )
    finally:
        owner.cancel_inputs()

    auth_failed = asyncio.get_running_loop().create_future()
    auth_error = AuthenticationError("invalid key")
    auth_failed.set_exception(auth_error)
    owner._ordinary = auth_failed
    with pytest.raises(AuthenticationError) as raised:
        await owner.cycle()
    assert raised.value is auth_error


@pytest.mark.asyncio
async def test_write_surface_and_malformed_read_exchange_errors_never_enter_retry():
    # 1. Malformed read payload (e.g., Bitunix missing 'data') fails fast with zero retries.
    malformed = ExchangeError("Bitunix success response missing data")
    bot = SimpleNamespace(
        config={"live": {}},
        stop_signal_received=False,
        live_value=lambda key: 2.0,
        refresh_protective_authoritative_state=AsyncMock(side_effect=malformed),
        _staged_planner_required_surfaces=lambda **kwargs: set(),
        _begin_live_event_cycle=lambda **kwargs: None,
        _is_exchange_time_sync_error=lambda exc: False,
        _maybe_recover_exchange_time_sync=AsyncMock(return_value=False),
        _sleep_unless_shutdown=AsyncMock(),
    )
    owner = hsl_live.Owner(bot)
    with pytest.raises(ExchangeError) as raised:
        await owner.run()
    assert raised.value is malformed
    assert owner._current_io_retry.failures == 0

    # 2. Even an ExchangeError with transient-looking text escaping a write surface
    #    (protect() / _service_ordinary()) must propagate immediately without read-retry masking.
    write_failure = ExchangeError("503 service unavailable during order placement")
    bot2 = SimpleNamespace(
        config={"live": {}},
        stop_signal_received=False,
        live_value=lambda key: 2.0,
        refresh_protective_authoritative_state=AsyncMock(return_value=True),
        _staged_planner_required_surfaces=lambda **kwargs: set(),
        _begin_live_event_cycle=lambda **kwargs: None,
        _is_exchange_time_sync_error=lambda exc: False,
        _maybe_recover_exchange_time_sync=AsyncMock(return_value=False),
        _sleep_unless_shutdown=AsyncMock(),
    )
    owner2 = hsl_live.Owner(bot2)
    owner2.remember_position = Mock()
    owner2.schedule_history = owner2.schedule_sources = Mock()
    owner2.protect = AsyncMock(side_effect=write_failure)
    with pytest.raises(ExchangeError) as raised2:
        await owner2.run()
    assert raised2.value is write_failure
    assert owner2._current_io_retry.failures == 0


@pytest.mark.asyncio
async def test_ordinary_preparation_persistent_transient_exchange_error_escalates_with_event():
    events = []
    bot = SimpleNamespace(
        config={"live": {}},
        refresh_protective_authoritative_state=AsyncMock(return_value=True),
        execute_order_plan_to_exchange=AsyncMock(),
        _begin_live_event_cycle=lambda **kwargs: None,
        _handle_staged_execution_precondition_error=lambda exc: (False, {}),
        _is_exchange_time_sync_error=lambda exc: False,
        _emit_live_event=lambda kind, **kwargs: events.append((kind, kwargs)),
    )
    owner = hsl_live.owner(bot)
    owner.remember_position = Mock()
    owner.schedule_history = owner.schedule_sources = Mock()
    owner.protect = AsyncMock(return_value=False)
    owner._defer_ordinary = Mock()
    owner._ordinary_plan = AsyncMock(return_value=None)

    total = hsl_live._TRANSIENT_EXCHANGE_ERROR_MAX_RETRIES + 1
    final_exc = ExchangeError("503 service unavailable")
    try:
        for attempt in range(total):
            fut = asyncio.get_running_loop().create_future()
            fut.set_exception(final_exc if attempt == total - 1 else ExchangeError("502 Bad Gateway"))
            owner._ordinary = fut
            if attempt < total - 1:
                result = await owner.cycle()
                assert result["updated"] is True
                owner.cancel_inputs()
            else:
                with pytest.raises(ExchangeError) as raised:
                    await owner.cycle()
                assert raised.value is final_exc
    finally:
        owner.cancel_inputs()

    assert owner._defer_ordinary.call_count == hsl_live._TRANSIENT_EXCHANGE_ERROR_MAX_RETRIES
    assert any(
        kind == "risk.input.status"
        and kw.get("level") == "error"
        and kw.get("reason_code") == "transient_exchange_error_retry_exhausted"
        and kw.get("data", {}).get("surface") == "ordinary_preparation"
        and kw.get("data", {}).get("retry_count") == total
        for kind, kw in events
    )


@pytest.mark.asyncio
async def test_startup_protection_bounds_transient_exchange_error_retries_and_emits_event(
    monkeypatch,
):
    events = []
    total = hsl_live._TRANSIENT_EXCHANGE_ERROR_MAX_RETRIES + 1
    final_exc = ExchangeError("503 service unavailable")
    calls = 0

    async def refresh(**kwargs):
        nonlocal calls
        calls += 1
        raise (final_exc if calls == total else ExchangeError("502 Bad Gateway"))

    bot = SimpleNamespace(
        stop_signal_received=False,
        live_value=lambda key: 2.0,
        refresh_protective_authoritative_state=refresh,
        _is_exchange_time_sync_error=lambda exc: False,
        _emit_live_event=lambda kind, **kwargs: events.append((kind, kwargs)),
    )
    owner = hsl_live.Owner(bot)
    owner.poll_inputs = lambda: None
    owner.protect = AsyncMock()
    clock = [0.0]
    owner._schedule_clock = lambda: clock[0]

    async def fast_wait(tasks, *, timeout):
        clock[0] += 100.0
        return set(), set(tasks)

    monkeypatch.setattr(asyncio, "wait", fast_wait)
    monkeypatch.setattr(hsl_live, "uniform", lambda start, end: 1.0)
    never_done = asyncio.Event()
    with pytest.raises(ExchangeError) as raised:
        await owner.during_preparation(never_done.wait())
    assert raised.value is final_exc
    assert calls == total
    assert any(
        kind == "risk.input.status"
        and kw.get("reason_code") == "transient_exchange_error_retry_exhausted"
        and kw.get("data", {}).get("surface") == "startup_protection"
        for kind, kw in events
    )


@pytest.mark.asyncio
async def test_ordinary_preparation_retry_after_escalates_through_owner_run_and_real_pipeline(
    monkeypatch,
):
    from live.event_bus import EventTypes, LiveEvent, LiveEventPipeline, ReasonCodes

    class _ListSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    structured = _ListSink()
    pipeline = LiveEventPipeline(structured_sinks=[structured])
    total = hsl_live._TRANSIENT_EXCHANGE_ERROR_MAX_RETRIES + 1
    calls = 0
    slept = []
    clock = [100.0]
    final_exc = ExchangeError("503 service unavailable")
    final_exc.retry_after_seconds = 600.0

    async def fake_sleep(delay, **_kwargs):
        slept.append(delay)
        clock[0] += float(delay)

    bot = SimpleNamespace(
        config={"live": {}},
        stop_signal_received=False,
        live_value=lambda key: 2.0,
        refresh_protective_authoritative_state=AsyncMock(return_value=True),
        execute_order_plan_to_exchange=AsyncMock(),
        _staged_planner_required_surfaces=lambda **kwargs: set(),
        _begin_live_event_cycle=lambda **kwargs: None,
        _handle_staged_execution_precondition_error=lambda exc: (False, {}),
        _is_exchange_time_sync_error=lambda exc: False,
        _maybe_recover_exchange_time_sync=AsyncMock(return_value=False),
        _sleep_unless_shutdown=fake_sleep,
        _live_event_pipeline=pipeline,
        _emit_live_event=lambda kind, **kwargs: pipeline.emit(LiveEvent(kind, **kwargs)),
    )
    owner = hsl_live.Owner(bot)
    owner._schedule_clock = lambda: clock[0]
    owner.remember_position = Mock()
    owner.schedule_history = Mock()
    owner.protect = AsyncMock(return_value=False)
    owner._defer_ordinary = Mock()
    owner._ordinary_plan = AsyncMock(return_value=None)

    def schedule_failing_ordinary(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        fut = asyncio.get_running_loop().create_future()
        if calls == total:
            exc = final_exc
        else:
            exc = ExchangeError("502 Bad Gateway")
            exc.retry_after_seconds = 3.0
        fut.set_exception(exc)
        owner._ordinary = fut

    owner.schedule_sources = schedule_failing_ordinary
    monkeypatch.setattr(hsl_live, "uniform", lambda start, end: 1.0)
    try:
        with pytest.raises(ExchangeError) as raised:
            await owner.run()
        assert raised.value is final_exc
        assert pipeline.flush(timeout=2.0)
    finally:
        owner.cancel_inputs()
        assert pipeline.close(timeout=2.0)

    assert calls == total
    assert len(slept) == hsl_live._TRANSIENT_EXCHANGE_ERROR_MAX_RETRIES
    assert all(delay >= 3.0 for delay in slept)
    # Sixth failure's 600s Retry-After MUST persist in shared CurrentIoRetry for restart cooldown.
    assert owner._current_io_retry.retry_at - owner._schedule_clock() >= 600.0
    escalated = [
        e
        for e in structured.events
        if e.event_type == EventTypes.RISK_INPUT_STATUS
        and e.reason_code == ReasonCodes.TRANSIENT_EXCHANGE_ERROR_RETRY_EXHAUSTED
    ]
    assert len(escalated) == 1
    assert escalated[0].level == "error"
    assert escalated[0].status == "failed"
    assert escalated[0].data["surface"] == "ordinary_preparation"
    assert escalated[0].data["retry_count"] == total


@pytest.mark.asyncio
async def test_refresh_ordinary_account_preserves_bitunix_retry_after_on_429_and_503():
    from ccxt.base.errors import NetworkError, RateLimitExceeded

    for exc in (RateLimitExceeded("Bitunix HTTP 429"), NetworkError("Bitunix HTTP 503")):
        exc.retry_after_seconds = 20.0
        bot = SimpleNamespace(
            config={"live": {}},
            stop_signal_received=False,
            refresh_protective_authoritative_state=AsyncMock(side_effect=exc),
        )
        owner = hsl_live.Owner(bot)
        owner._ordinary_account_fact_changes = lambda prepared: ()
        owner._current_account_unavailable = lambda now_ms: ("balance",)
        with pytest.raises(type(exc)) as raised:
            await owner.refresh_ordinary_account(
                prepared_account=SimpleNamespace(), allow_new_refresh=True
            )
        assert raised.value is exc
        assert getattr(raised.value, "retry_after_seconds", None) == 20.0
