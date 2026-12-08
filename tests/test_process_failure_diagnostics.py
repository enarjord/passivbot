import logging
from types import SimpleNamespace

import pytest
import passivbot as pb
from passivbot_exceptions import FatalBotException, FatalOrderWriteError, RestartBotException


def crash():
    try:
        raise ValueError(
            "api_key=CHAIN_SECRET https://private.invalid?signature=SECRET"
        )
    except ValueError as cause:
        raise RuntimeError("password=OUTER_SECRET") from cause


def test_run_failure_console_preserves_chain_without_payloads(caplog, monkeypatch):
    monkeypatch.setattr(pb, "bot", SimpleNamespace(), raising=False)
    with caplog.at_level(logging.ERROR):
        try:
            crash()
        except RuntimeError as exc:
            pb._log_process_failure("passivbot error", exc)
    assert "Traceback" in caplog.text
    assert "test_process_failure_diagnostics.py:" in caplog.text
    assert "in crash" in caplog.text
    assert "raised: RuntimeError" in caplog.text
    assert "cause: ValueError" in caplog.text
    assert "action=restart" in caplog.text
    for forbidden in ("CHAIN_SECRET", "OUTER_SECRET", "private.invalid", "signature="):
        assert forbidden not in caplog.text


def test_known_missing_market_key_is_visible_but_arbitrary_key_is_not(
    caplog, monkeypatch
):
    symbol = "UNLISTED/USDT:USDT"
    bot = SimpleNamespace(coin_overrides={symbol: {}})
    monkeypatch.setattr(pb, "bot", bot, raising=False)
    with caplog.at_level(logging.ERROR):
        for key in (symbol, "api_key=SECRET", "OPAQUE_SECRET/USDT:USDT"):
            try:
                raise KeyError(key)
            except KeyError as exc:
                pb._log_process_failure("passivbot error", exc)
    assert f"missing_market_key={symbol}" in caplog.text
    assert "SECRET" not in caplog.text


def test_restarted_bots_share_repeat_suppression_but_changed_failure_prints(
    caplog, monkeypatch
):
    state = {}
    clock = [0.0]
    monkeypatch.setattr(pb.time, "monotonic", lambda: clock[0])

    def emit(key, incident):
        bot = SimpleNamespace(
            coin_overrides={key: {}},
            _startup_failure_context={"stage": "init_markets", "incident_id": incident},
        )
        monkeypatch.setattr(pb, "bot", bot, raising=False)
        try:
            raise KeyError(key)
        except KeyError as exc:
            pb._log_process_failure("passivbot error", exc, failure_state=state)

    with caplog.at_level(logging.ERROR):
        emit("AAA/USDT:USDT", "startup-1")
        clock[0] = 69
        emit("AAA/USDT:USDT", "startup-2")
        clock[0] = 301
        emit("AAA/USDT:USDT", "startup-3")
        emit("BBB/USDT:USDT", "startup-4")
    assert caplog.text.count("Traceback (") == 2
    assert "repeated=2" in caplog.text
    assert "incident_id=startup-2" not in caplog.text
    assert "incident_id=startup-3" in caplog.text
    assert "missing_market_key=BBB/USDT:USDT" in caplog.text


def test_diagnostic_projection_failure_keeps_failure_summary(caplog, monkeypatch):
    monkeypatch.setattr(pb, "bot", SimpleNamespace(), raising=False)

    def broken(_exc):
        raise RuntimeError("diagnostic failure")

    from live import diagnostic_safety
    monkeypatch.setattr(diagnostic_safety, "bounded_traceback_detail_inner", broken)
    with caplog.at_level(logging.ERROR):
        pb._log_process_failure(
            "passivbot fatal error", FatalBotException("SECRET"), action="stop"
        )
    assert "action=stop" in caplog.text
    assert "SECRET" not in caplog.text


def test_missing_key_context_is_optional_even_with_broken_observer(monkeypatch):
    class BrokenObserver:
        @property
        def markets_dict(self):
            raise RuntimeError("observer failure")

    assert (
        pb._process_failure_key_context(KeyError("AAA/USDT:USDT"), BrokenObserver())
        == ""
    )


def test_intentional_restart_does_not_create_failure_recovery_state(
    caplog, monkeypatch
):
    monkeypatch.setattr(pb, "bot", SimpleNamespace(), raising=False)
    state = {}
    with caplog.at_level(logging.ERROR):
        try:
            raise RestartBotException("expected restart")
        except RestartBotException as exc:
            pb._log_process_failure("passivbot error", exc, failure_state=state)
    assert state == {}
    assert "Traceback" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_stage", ["load_config", "load_markets", "setup_bot"])
async def test_early_startup_failure_is_bounded_and_exits_unsuccessfully(
    failing_stage, caplog, monkeypatch
):
    from unittest.mock import AsyncMock, Mock

    config = pb.get_template_config()
    config["live"]["account"]["user"] = "offline_test"
    failure = RuntimeError("api_key=EARLY_SECRET https://private.invalid?signature=SIG")
    monkeypatch.setattr(pb.sys, "argv", ["passivbot"])
    monkeypatch.setattr(pb, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(
        pb, "load_input_config", Mock(return_value=(config, None, None))
    )
    monkeypatch.setattr(pb, "prepare_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(
        pb, "resolve_live_log_file_settings", lambda *a, **kw: {"log_file": None}
    )
    monkeypatch.setattr(pb, "configure_custom_endpoint_loader", lambda *a, **kw: None)
    monkeypatch.setattr(pb, "load_user_info", Mock(return_value={"exchange": "fake"}))
    monkeypatch.setattr(pb, "load_markets", AsyncMock())
    monkeypatch.setattr(pb, "parse_overrides", lambda config, **kwargs: config)
    monkeypatch.setattr(pb, "compile_runtime_config", lambda config, **kwargs: config)
    monkeypatch.setattr(pb, "setup_bot", Mock())
    target = "load_input_config" if failing_stage == "load_config" else failing_stage
    getattr(pb, target).side_effect = failure
    # A previous invocation must not supply a stale phase, identity, or key map.
    monkeypatch.setattr(
        pb,
        "bot",
        SimpleNamespace(_startup_failure_context={"stage": "stale"}),
        raising=False,
    )

    with caplog.at_level(logging.ERROR):
        with pytest.raises(SystemExit) as result:
            await pb.main()

    assert result.value.code == 1
    assert result.value.__suppress_context__ is True
    assert pb.bot is None
    assert "action=stop" in caplog.text
    assert f"stage={failing_stage}" in caplog.text
    assert "incident_id=process-" in caplog.text
    assert "Traceback" in caplog.text
    assert "in _run_live" in caplog.text
    assert "EARLY_SECRET" not in caplog.text
    assert "private.invalid" not in caplog.text
    if failing_stage != "setup_bot":
        pb.setup_bot.assert_not_called()
    if failing_stage == "load_config":
        pb.load_user_info.assert_not_called()
        pb.load_markets.assert_not_called()


@pytest.mark.asyncio
async def test_cli_help_keeps_successful_exit_without_failure_diagnostic(
    caplog, monkeypatch
):
    monkeypatch.setattr(pb.sys, "argv", ["passivbot", "--help"])
    with caplog.at_level(logging.ERROR):
        with pytest.raises(SystemExit) as result:
            await pb.main()
    assert result.value.code == 0
    assert "passivbot startup error" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["warmup", "publish_startup_ready", "runtime"])
async def test_lifecycle_failure_preserves_phase_and_does_not_report_recovery(
    phase, caplog, monkeypatch
):
    from unittest.mock import AsyncMock
    from live.event_bus import ReasonCodes

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.config = pb.get_template_config()
    bot.runtime_identity = SimpleNamespace(to_dict=lambda: {})
    bot._runtime_manifest_written = True
    bot.exchange, bot.user, bot.quote = "fake", "offline_test", "USDT"
    bot.start_time_ms = 1_000
    bot.debug_mode = False
    bot.stop_signal_received = False
    bot.user_info = {"exchange": "fake"}
    bot._log_startup_banner = bot._log_memory_snapshot = lambda: None
    bot._sleep_unless_shutdown = AsyncMock()
    bot._monitor_flush_snapshot = AsyncMock()
    events, stops = [], []
    bot._monitor_record_event = lambda *a, **kw: events.append((a, kw))
    bot._monitor_emit_stop = lambda *a, **kw: stops.append((a, kw))
    bot._emit_live_event = lambda *a, **kw: None
    bot.init_markets = AsyncMock()
    bot.start_data_maintainers = AsyncMock()
    bot.start_background_candle_warmup = AsyncMock()
    bot._log_silence_watchdog_stage = "idle"
    bot._live_event_current_cycle_id = "cy_1"
    failure = RuntimeError("api_key=LIFECYCLE_SECRET")
    bot.run_execution_loop = AsyncMock(side_effect=failure)
    owner = SimpleNamespace(warmup=AsyncMock(), during_preparation=lambda x: x)
    during_runtime = phase == "runtime"
    if phase == "warmup":
        owner.warmup.side_effect = failure
    elif phase == "publish_startup_ready":
        flush_failed = False

        async def flush(**kw):
            nonlocal flush_failed
            if bot._bot_ready and not flush_failed:
                flush_failed = True
                raise failure

        bot._monitor_flush_snapshot.side_effect = flush
    monkeypatch.setattr(pb.hsl_live, "owner", lambda _: owner)
    monkeypatch.setattr(pb, "format_approved_ignored_coins", AsyncMock())
    monkeypatch.setattr(
        pb.Passivbot, "_install_asyncio_runtime_exception_handler", lambda _: None
    )
    monkeypatch.setattr(pb.Passivbot, "_startup_timing_mark", lambda *a, **kw: None)
    monkeypatch.setattr(pb, "bot", bot, raising=False)
    state = {}
    pb._log_process_failure("passivbot error", failure, failure_state=state)
    bot._process_failure_state = state
    original_state = dict(state)

    caplog.clear()
    with caplog.at_level(logging.INFO), pytest.raises(RuntimeError) as raised:
        await bot.start_bot()
    assert raised.value is failure
    assert state == original_state
    assert "recovered" not in caplog.text
    incident = next(a[2] for a, _ in events if a[0] == "error.bot")
    expected_stage = {
        "warmup": "warmup_trading_ready_candles",
        "publish_startup_ready": "publish_startup_ready",
        "runtime": "execution_loop",
    }[phase]
    assert incident["stage"] == expected_stage
    assert incident["action"] == ("restart" if during_runtime else "stop_startup")
    assert incident["cycle"] == ("cy_1" if during_runtime else "not_started")
    assert incident["incident_id"].startswith(
        "runtime-" if during_runtime else "startup-"
    )
    assert stops[-1][0][0] == (
        ReasonCodes.RUNTIME_ERROR if during_runtime else ReasonCodes.STARTUP_ERROR
    )
    assert stops[-1][1]["payload"]["stage"] == expected_stage
    # Teardown no longer has to preserve the watchdog's mutable current stage.
    bot._log_silence_watchdog_stage = "cleanup"
    with caplog.at_level(logging.ERROR):
        pb._log_process_failure("passivbot error", failure, failure_state=state)
    assert f"stage={expected_stage}" in caplog.text
    assert "LIFECYCLE_SECRET" not in caplog.text


def test_terminal_restart_summary_retains_suppressed_failure(caplog, monkeypatch):
    state = {}
    clock = [10.0]
    monkeypatch.setattr(pb.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        pb, "bot", SimpleNamespace(_log_silence_watchdog_stage="execution_loop"),
        raising=False,
    )
    error = RuntimeError("password=TERMINAL_SECRET")
    with caplog.at_level(logging.ERROR):
        pb._log_process_failure("passivbot error", error, failure_state=state)
        clock[0] = 70.0
        pb._log_process_failure("passivbot error", error, failure_state=state)
    assert state["repeats"] == 1
    caplog.clear()
    clock[0] = 790.0
    with caplog.at_level(logging.ERROR):
        pb._log_restart_budget_exhausted([1, 2, 3], 2, state)
    assert "reason=restart_budget_exhausted restarts=3 limit=2 window=24h" in caplog.text
    assert (
        "last_failure error_type=RuntimeError stage=execution_loop failure_span_s=780"
        in caplog.text
    )
    assert "TERMINAL_SECRET" not in caplog.text
    assert all(len(r.message) <= 240 for r in caplog.records)


def test_process_recovery_is_once_and_isolates_sink_failure(caplog, monkeypatch):
    from live.diagnostic_safety import log_process_recovery
    bot = SimpleNamespace(_process_failure_state={"signature": "prior-failure"})
    with monkeypatch.context() as patch:
        def broken_sink(*args):
            raise RuntimeError("sink failure")
        patch.setattr(logging, "info", broken_sink)
        log_process_recovery(bot)
    assert bot._process_failure_state
    with caplog.at_level(logging.INFO):
        log_process_recovery(bot)
        log_process_recovery(bot)
    assert bot._process_failure_state == {}
    assert caplog.text.count("ordinary execution resumed") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", [
        "pending", "rejected", "failed", "write_failed", "shutdown",
        "shutdown_in_progress", "admitted", "noop"
    ]
)
async def test_recovery_waits_for_admitted_ordinary_execution(outcome, caplog):
    import asyncio
    from unittest.mock import AsyncMock, Mock
    from live.freshness import FreshnessLedger
    from live.hsl_live import Owner, Wave

    state = {"signature": "prior-failure"}
    ledger = FreshnessLedger(now_ms=0)
    bot = SimpleNamespace(
        _process_failure_state=state,
        stop_signal_received=False,
        _begin_live_event_cycle=lambda **kw: None,
        refresh_protective_authoritative_state=AsyncMock(return_value=False),
        execute_order_plan_to_exchange=AsyncMock(),
        _handle_staged_execution_precondition_error=lambda exc: (False, {}),
        _ensure_freshness_ledger=lambda: ledger,
        _log_staged_execution_defer=Mock(),
    )
    if outcome == "write_failed":
        bot.execute_order_plan_to_exchange.side_effect = RuntimeError("ordinary failure")
    elif outcome in {"shutdown", "shutdown_in_progress"}:
        async def shutdown_during_execute(*args):
            flag = "stop_signal_received" if outcome == "shutdown" else "_shutdown_in_progress"
            setattr(bot, flag, True)
        bot.execute_order_plan_to_exchange.side_effect = shutdown_during_execute
    instance = Owner(bot)
    instance.protect = AsyncMock(return_value=False)
    instance._account_mismatch_reason = lambda *args: (
        "account_facts_changed" if outcome == "rejected" else None
    )
    if outcome != "pending":
        instance._ordinary = asyncio.get_running_loop().create_future()
        if outcome == "failed":
            instance._ordinary.set_exception(RuntimeError("ordinary failure"))
        else:
            creates = [] if outcome == "noop" else [{"symbol": "TEST/USDT:USDT"}]
            wave = Wave(0, 0, (), (), (), "", (), 0.0, 0)
            instance._ordinary.set_result(([], creates, object(), wave))
    with caplog.at_level(logging.INFO):
        if outcome in {"failed", "write_failed"}:
            with pytest.raises(RuntimeError, match="ordinary failure"):
                await instance.cycle()
        else:
            await instance.cycle()
    recovered = outcome in {"admitted", "noop"}
    assert bool(state) == (not recovered)
    assert ("ordinary execution resumed" in caplog.text) is recovered
    assert bot._log_staged_execution_defer.call_count == int(outcome == "rejected")
    assert bot.execute_order_plan_to_exchange.await_count == int(
        recovered or outcome in {"write_failed", "shutdown", "shutdown_in_progress"}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    ["fatal", "fatal_write_stop", "restart_budget", "sigterm_startup",
     "sigterm_active", "sigterm_cooldown"],
)
async def test_live_lifecycle_terminal_outcomes(caplog, monkeypatch, failure):
    from unittest.mock import AsyncMock, Mock

    config = pb.get_template_config()
    config["live"].update(
        {
            "account": {**config["live"].get("account", {}), "user": "offline_test"},
            "recovery": {
                **config["live"].get("recovery", {}),
                "max_n_restarts_per_day": 1,
            },
        }
    )
    bot = SimpleNamespace(
        config=config, stop_signal_received=False,
        start_bot=AsyncMock(side_effect=RuntimeError("password=RESTART_SECRET")),
        cleanup_for_restart=AsyncMock(),
        _log_silence_watchdog_stage="execution_loop",
    )
    monkeypatch.setattr(pb.sys, "argv", ["passivbot"])
    monkeypatch.setattr(pb, "configure_logging", lambda **kw: None)
    monkeypatch.setattr(pb, "load_input_config", lambda *a, **kw: (config, None, None))
    monkeypatch.setattr(pb, "prepare_config", lambda *a, **kw: config)
    monkeypatch.setattr(
        pb, "resolve_live_log_file_settings", lambda *a, **kw: {"log_file": None}
    )
    monkeypatch.setattr(pb, "configure_custom_endpoint_loader", lambda *a, **kw: None)
    monkeypatch.setattr(pb, "load_user_info", lambda *a: {"exchange": "fake"})
    monkeypatch.setattr(pb, "load_markets", AsyncMock())
    monkeypatch.setattr(pb, "parse_overrides", lambda config, **kw: config)
    monkeypatch.setattr(pb, "compile_runtime_config", lambda config, **kw: config)
    write_bots = []

    def setup(_config):
        if failure != "fatal_write_stop":
            return bot
        from ccxt.base.errors import InvalidOrder

        instance = SimpleNamespace(
            config=config,
            stop_signal_received=False,
            cleanup_for_restart=AsyncMock(),
            _log_silence_watchdog_stage="execution_loop",
        )

        async def start():
            guard = instance._create_failure_guard
            order = {"symbol": "BTC/USDC:USDC"}
            guard.submitted(order)
            guard.completed(instance, order, error=InvalidOrder())
            if len(write_bots) == 2:
                raise FatalOrderWriteError("sustained create failure")
            raise RuntimeError("password=RESTART_SECRET")

        instance.start_bot = start
        write_bots.append(instance)
        return instance

    monkeypatch.setattr(pb, "setup_bot", Mock(side_effect=setup))
    monkeypatch.setattr(pb, "bot", None, raising=False)
    handlers = {}

    def register_handler(sig, handler):
        previous = handlers.get(sig, pb.signal.SIG_DFL)
        handlers[sig] = handler
        return previous

    monkeypatch.setattr(pb.signal, "signal", register_handler)
    real_sleep = pb.asyncio.sleep

    async def send_sigterm(*args, **kwargs):
        handlers[pb.signal.SIGTERM](pb.signal.SIGTERM, None)
        await real_sleep(0)
        await real_sleep(0)

    async def cooldown(seconds):
        if failure == "sigterm_cooldown":
            await send_sigterm()

    sleep = AsyncMock(side_effect=cooldown)
    monkeypatch.setattr(pb.asyncio, "sleep", sleep)
    if failure == "fatal":
        bot.start_bot.side_effect = pb.FatalBotException("password=RESTART_SECRET")

    if failure == "sigterm_startup":
        pb.load_markets.side_effect = send_sigterm
    if failure == "sigterm_active":
        bot.start_bot.side_effect = send_sigterm
        bot.shutdown_gracefully = AsyncMock()

    with caplog.at_level(logging.INFO):
        if failure.startswith("sigterm"):
            await pb.main()
        else:
            with pytest.raises(SystemExit) as exc:
                await pb.main()
            assert exc.value.code == 1

    expected_starts = {
        "fatal_write_stop": 2,
        "restart_budget": 2,
        "sigterm_startup": 0,
    }.get(failure, 1)
    assert pb.setup_bot.call_count == expected_starts
    if failure == "fatal_write_stop":
        first, second = write_bots
        assert first._create_failure_guard is second._create_failure_guard
        assert second._create_failure_guard.failures == 2
        first.cleanup_for_restart.assert_awaited_once()
        second.cleanup_for_restart.assert_awaited_once()
        assert "action=stop" in caplog.text
    else:
        assert bot.cleanup_for_restart.await_count == expected_starts - (failure == "sigterm_active")
    if failure == "sigterm_active":
        bot.shutdown_gracefully.assert_awaited_once()
    if failure == "fatal":
        assert "passivbot fatal error" in caplog.text
    if failure in {"sigterm_cooldown", "restart_budget", "fatal_write_stop"}:
        sleep.assert_awaited_once_with(60)
    else:
        sleep.assert_not_awaited()
    if failure == "restart_budget":
        assert "restarts=2 limit=1 window=24h" in caplog.text
    if failure == "sigterm_cooldown":
        assert "stopped during restart_cooldown" in caplog.text
    assert handlers[pb.signal.SIGTERM] == pb.signal.SIG_DFL
    assert "RESTART_SECRET" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("second_signal", [pb.signal.SIGINT, pb.signal.SIGTERM])
async def test_second_shutdown_signal_exits_before_the_event_loop_runs(monkeypatch, second_signal):
    class ImmediateExit(BaseException):
        pass

    handlers = {}
    queued = []

    def register_handler(sig, handler):
        previous = handlers.get(sig, pb.signal.SIG_DFL)
        handlers[sig] = handler
        return previous

    def exit_process(status):
        raise ImmediateExit(status)

    async def blocked_live(_context):
        handlers[pb.signal.SIGINT](pb.signal.SIGINT, None)
        assert len(queued) == 1
        handlers[second_signal](second_signal, None)
        pytest.fail("Repeated signal returned while the shutdown callback was queued")

    monkeypatch.setattr(pb.signal, "signal", register_handler)
    monkeypatch.setattr(
        pb.asyncio.get_running_loop(), "call_soon_threadsafe", lambda *args: queued.append(args)
    )
    monkeypatch.setattr(pb.os, "_exit", exit_process)
    monkeypatch.setattr(pb, "_run_live", blocked_live)
    monkeypatch.setattr(pb, "bot", None)

    with pytest.raises(ImmediateExit) as exc:
        await pb.main()
    assert exc.value.args == (128 + int(second_signal),)
    assert len(queued) == 1


def test_last_failure_span_restarts_when_signature_changes(caplog, monkeypatch):
    state = {}
    clock = [10.0]
    monkeypatch.setattr(pb.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        pb, "bot", SimpleNamespace(_log_silence_watchdog_stage="execution_loop"),
        raising=False,
    )
    with caplog.at_level(logging.ERROR):
        pb._log_process_failure("passivbot error", RuntimeError(), failure_state=state)
        clock[0] = 70.0
        pb._log_process_failure("passivbot error", ValueError(), failure_state=state)
        clock[0] = 90.0
        pb._log_process_failure("passivbot error", ValueError(), failure_state=state)
    assert state["first_failure"] == 70.0
    assert state["repeats"] == 1
    caplog.clear()
    clock[0] = 100.0
    with caplog.at_level(logging.ERROR):
        pb._log_restart_budget_exhausted([1, 2, 3], 2, state)
    assert "last_failure error_type=ValueError" in caplog.text
    assert "failure_span_s=30" in caplog.text


@pytest.mark.asyncio
async def test_restart_releases_retired_bot_before_constructing_replacement(
    monkeypatch, tmp_path
):
    import asyncio
    import atexit
    import gc
    import weakref
    from unittest.mock import AsyncMock

    from candlestick_manager import CandlestickManager

    config = pb.get_template_config()
    config["live"]["account"] = {**config["live"].get("account", {}), "user": "offline_test"}
    monkeypatch.setattr(pb.sys, "argv", ["passivbot"])
    monkeypatch.setattr(pb, "configure_logging", lambda **kw: None)
    monkeypatch.setattr(pb, "load_input_config", lambda *a, **kw: (config, None, None))
    monkeypatch.setattr(pb, "prepare_config", lambda *a, **kw: config)
    monkeypatch.setattr(
        pb, "resolve_live_log_file_settings", lambda *a, **kw: {"log_file": None}
    )
    monkeypatch.setattr(pb, "configure_custom_endpoint_loader", lambda *a, **kw: None)
    monkeypatch.setattr(pb, "load_user_info", lambda *a: {"exchange": "fake"})
    monkeypatch.setattr(pb, "load_markets", AsyncMock())
    monkeypatch.setattr(pb, "parse_overrides", lambda config, **kw: config)
    monkeypatch.setattr(pb, "compile_runtime_config", lambda config, **kw: config)
    monkeypatch.setattr(pb, "bot", None, raising=False)
    monkeypatch.setattr(pb.signal, "signal", lambda sig, handler: pb.signal.SIG_DFL)

    class Owner:
        """Live owners keep a back-reference to their bot and in-flight input tasks."""

        def __init__(self, bot):
            self.bot = bot
            self._ordinary = None
            self.cancel_calls = 0

        def pending_tasks(self):
            return [self._ordinary] if self._ordinary is not None and not self._ordinary.done() else []

        def cancel_inputs(self):
            self.cancel_calls += 1
            if self._ordinary is not None:
                self._ordinary.cancel()

    retired = []
    observed = {}
    cancel_counts = []
    cooldown_release = asyncio.Event()
    real_sleep = asyncio.sleep

    async def fake_sleep(_seconds):
        # Release a late-unwinding task during cooldown so post-cooldown GC must collect it.
        cooldown_release.set()
        await real_sleep(0)
        await real_sleep(0)

    monkeypatch.setattr(pb.asyncio, "sleep", fake_sleep)

    def first_bot():
        bot = pb.Passivbot.__new__(pb.Passivbot)
        bot.config = config
        bot.stop_signal_received = False
        bot._log_silence_watchdog_stage = "execution_loop"
        owner = Owner(bot)
        bot._hsl_live = owner
        bot.cm = CandlestickManager(
            exchange=None, exchange_name="ex", cache_dir=str(tmp_path / "caches")
        )
        bot.cm._now_ms_callback = bot._shutdown_requested

        async def pending_owner_work():
            try:
                await asyncio.Future()
            finally:
                _ = bot.stop_signal_received

        async def late_cooldown_task():
            await cooldown_release.wait()
            _ = bot.stop_signal_received

        async def start_bot():
            # The real startup installs a loop-wide handler that outlives the bot.
            pb.Passivbot._install_asyncio_runtime_exception_handler(bot)
            owner._ordinary = asyncio.create_task(pending_owner_work())
            bot._late_task = asyncio.create_task(late_cooldown_task())
            await real_sleep(0)
            raise RuntimeError("restart requested")

        orig_cleanup = bot.cleanup_for_restart

        async def wrapped_cleanup():
            await orig_cleanup()
            cancel_counts.append(owner.cancel_calls)

        bot.cleanup_for_restart = wrapped_cleanup
        bot.start_bot = start_bot
        return bot

    def setup(_config):
        if not retired:
            bot = first_bot()
            retired.append((weakref.ref(bot), weakref.ref(bot.cm)))
            return bot
        bot_ref, cm_ref = retired[0]
        observed.update(
            global_bot=pb.bot, bot_alive=bot_ref() is not None, cm_alive=cm_ref() is not None
        )
        return SimpleNamespace(
            config=config,
            stop_signal_received=False,
            start_bot=AsyncMock(side_effect=pb.FatalBotException("stop")),
            cleanup_for_restart=AsyncMock(),
            _log_silence_watchdog_stage="execution_loop",
        )

    monkeypatch.setattr(pb, "setup_bot", setup)
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    gc_was_enabled = gc.isenabled()
    # Only the restart path may reclaim the retired bot's reference cycles.
    gc.disable()
    try:
        with pytest.raises(SystemExit):
            await pb._run_live({"stage": "cli", "incident_id": "process-test"})
    finally:
        if gc_was_enabled:
            gc.enable()
        loop.set_exception_handler(previous_handler)
        if retired and retired[0][1]() is not None:
            atexit.unregister(retired[0][1]()._cleanup_on_exit)

    assert cancel_counts == [1]
    assert observed == {"global_bot": None, "bot_alive": False, "cm_alive": False}


@pytest.mark.asyncio
async def test_restart_cleanup_emits_structured_event_on_candle_archive_close_failure(
    tmp_path, caplog
):
    from unittest.mock import AsyncMock

    from candlestick_manager import CandlestickManager
    from live.event_bus import ConsoleSummarySink, EventTypes, ListEventSink, LiveEventPipeline

    structured = ListEventSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[structured], console_sink=ConsoleSummarySink()
    )
    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.config = pb.get_template_config()
    bot.stop_signal_received = False
    bot._live_event_pipeline = pipeline
    bot.cm = CandlestickManager(
        exchange=None, exchange_name="ex", cache_dir=str(tmp_path / "caches")
    )
    bot.cm.aclose = AsyncMock(side_effect=RuntimeError("archive close boom"))
    try:
        with caplog.at_level(logging.WARNING):
            await bot.cleanup_for_restart()
            assert pipeline.flush()
    finally:
        pipeline.close()

    shutdown_events = [
        e for e in structured.events if e.event_type == EventTypes.BOT_SHUTDOWN_STAGE
    ]
    [ev] = [e for e in shutdown_events if e.reason_code == "candle_archive_close_failed"]
    assert ev.data["error_type"] == "RuntimeError"
    assert ev.data["action"] == "continue_cleanup"
    assert "elapsed_s" in ev.data
    assert "error_type=RuntimeError" in caplog.text
    assert "action=continue_cleanup" in caplog.text

    # With monitoring enabled and structured console disabled, both structured
    # event and operator warning are emitted.
    caplog.clear()
    structured_only = ListEventSink()
    pipeline_no_console = LiveEventPipeline(
        structured_sinks=[structured_only], console_sink=None
    )
    bot._live_event_pipeline = pipeline_no_console
    bot.cm = CandlestickManager(
        exchange=None, exchange_name="ex", cache_dir=str(tmp_path / "caches_nc")
    )
    bot.cm.aclose = AsyncMock(side_effect=RuntimeError("archive close boom"))
    try:
        with caplog.at_level(logging.WARNING):
            await bot.cleanup_for_restart()
            assert pipeline_no_console.flush()
    finally:
        pipeline_no_console.close()
    assert any(e.reason_code == "candle_archive_close_failed" for e in structured_only.events)
    assert "error_type=RuntimeError" in caplog.text
    assert "action=continue_cleanup" in caplog.text

    # When a configured console sink raises, the delivery receipt is False and
    # the operator fallback warning still fires.
    caplog.clear()
    structured_raising = ListEventSink()

    class _RaisingConsoleSink:
        def write(self, _event):
            raise RuntimeError("console sink boom")

    pipeline_raising = LiveEventPipeline(
        structured_sinks=[structured_raising], console_sink=_RaisingConsoleSink()
    )
    bot._live_event_pipeline = pipeline_raising
    bot.cm = CandlestickManager(
        exchange=None, exchange_name="ex", cache_dir=str(tmp_path / "caches_rc")
    )
    bot.cm.aclose = AsyncMock(side_effect=RuntimeError("archive close boom"))
    try:
        with caplog.at_level(logging.WARNING):
            await bot.cleanup_for_restart()
            assert pipeline_raising.flush()
    finally:
        pipeline_raising.close()
    assert any(e.reason_code == "candle_archive_close_failed" for e in structured_raising.events)
    assert "error_type=RuntimeError" in caplog.text
    assert "action=continue_cleanup" in caplog.text

    # When the pipeline rejects/omits the event, fallback console warning still fires.
    caplog.clear()
    bot._live_event_pipeline = None
    bot.cm = CandlestickManager(
        exchange=None, exchange_name="ex", cache_dir=str(tmp_path / "caches2")
    )
    bot.cm.aclose = AsyncMock(side_effect=RuntimeError("archive close boom"))
    with caplog.at_level(logging.WARNING):
        await bot.cleanup_for_restart()
    assert "error_type=RuntimeError" in caplog.text
    assert "action=continue_cleanup" in caplog.text
