import asyncio
import logging
import math

import pytest

from live.event_bus import EventTypes


@pytest.mark.asyncio
async def test_candle_index_rebuild_success_detail_is_debug(monkeypatch, caplog):
    import passivbot as pb_mod

    monkeypatch.setattr(pb_mod, "utc_ms", lambda: 1_000_000)

    class FakeCM:
        def __init__(self):
            self.calls = []

        def rebuild_index_for_range(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return {"updated": 7, "removed": 2}

    class FakeBot:
        stop_signal_received = False
        cm = FakeCM()
        _shutdown_requested = pb_mod.Passivbot._shutdown_requested

    caplog.set_level(logging.DEBUG)
    bot = FakeBot()

    await pb_mod.Passivbot.rebuild_required_candle_indices(
        bot,
        ["BTC/USDT:USDT"],
        {"BTC/USDT:USDT": 120},
        {"BTC/USDT:USDT": 0},
        900_000,
        0,
    )

    assert bot.cm.calls == [
        (
            ("BTC/USDT:USDT", 0, 900_000),
            {"timeframe": "1m", "log_level": "debug"},
        )
    ]
    records = [record for record in caplog.records if "[candle]" in record.message]
    assert [record.levelno for record in records] == [logging.DEBUG, logging.DEBUG]
    assert records[0].message == (
        "[candle] rebuilding index for 1 symbols (recent ranges only)"
    )
    assert records[1].message == (
        "[candle] index rebuild complete: updated=7 removed=2 elapsed=0.00s"
    )


def _forager_score_weights(volume=0.0, ema_readiness=0.0, volatility=0.0):
    return {
        "volume": float(volume),
        "ema_readiness": float(ema_readiness),
        "log_range": float(volatility),
    }


@pytest.mark.asyncio
async def test_active_candle_refresh_only_fetches_urgent_symbols(monkeypatch):
    import passivbot as pb_mod

    now_ms = 1_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []
            self.last_refresh = {
                "A/USDT:USDT": 1,
                "B/USDT:USDT": now_ms - 10_000,
                "C/USDT:USDT": now_ms - 20_000,
            }

        def is_rate_limited(self):
            return False

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        def get_completed_candle_health(self, symbol, windows=None, now_ms=None):
            return {
                "ok": True,
                "timeframes": {
                    "1m": {
                        "coverage_ok": True,
                        "latest_expected_ts": 60_000,
                        "last_cached_ts": 60_000,
                        "runtime_synthetic_count": 0,
                        "missing_candles": 0,
                    }
                },
            }

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {"live": {"candles": {"max_ohlcv_fetches_per_minute": 4}}}
        active_symbols = [
            "POS/USDT:USDT",
            "OO/USDT:USDT",
            "A/USDT:USDT",
            "B/USDT:USDT",
            "C/USDT:USDT",
        ]
        PB_modes = {
            "long": {
                "A/USDT:USDT": "normal",
                "B/USDT:USDT": "graceful_stop",
                "C/USDT:USDT": "graceful_stop",
            },
            "short": {},
        }
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {"OO/USDT:USDT": [{"id": "1"}]}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False

        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return True

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _maybe_log_candle_refresh(self, *args, **kwargs):
            return None

        def _schedule_forager_candidate_candle_refresh(self):
            return None

        def _ensure_freshness_ledger(self):
            class Ledger:
                def stamp(self, *args, **kwargs):
                    return None

            return Ledger()

        has_position = pb_mod.Passivbot.has_position
        _urgent_active_candle_symbols = pb_mod.Passivbot._urgent_active_candle_symbols
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _rank_symbols_by_candle_staleness = (
            pb_mod.Passivbot._rank_symbols_by_candle_staleness
        )
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget

    bot = FakeBot()
    await pb_mod.Passivbot.update_ohlcvs_1m_for_actives(bot)

    ttl_by_symbol = {symbol: kwargs["max_age_ms"] for symbol, kwargs in bot.cm.calls}
    assert ttl_by_symbol["POS/USDT:USDT"] == 60_000
    assert ttl_by_symbol["OO/USDT:USDT"] == 60_000
    assert ttl_by_symbol["A/USDT:USDT"] == 60_000
    assert "B/USDT:USDT" not in ttl_by_symbol
    assert "C/USDT:USDT" not in ttl_by_symbol


@pytest.mark.asyncio
async def test_active_candle_refresh_ignores_broad_graceful_stop_universe(monkeypatch):
    import passivbot as pb_mod

    now_ms = 10_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []
            self.last_final = {
                "POS/USDT:USDT": now_ms - 60_000,
                "FRESH/USDT:USDT": now_ms - 60_000,
                "STALE/USDT:USDT": now_ms - 30 * 60_000,
                "OLDER/USDT:USDT": now_ms - 20 * 60_000,
            }
            self.last_refresh = {s: ts for s, ts in self.last_final.items()}

        def is_rate_limited(self):
            return False

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        def get_last_final_ts(self, symbol):
            return int(self.last_final.get(symbol, 0))

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {"live": {"candles": {"max_ohlcv_fetches_per_minute": 4}}}
        active_symbols = [
            "POS/USDT:USDT",
            "FRESH/USDT:USDT",
            "STALE/USDT:USDT",
            "OLDER/USDT:USDT",
        ]
        PB_modes = {
            "long": {
                "FRESH/USDT:USDT": "graceful_stop",
                "STALE/USDT:USDT": "graceful_stop",
                "OLDER/USDT:USDT": "graceful_stop",
            },
            "short": {},
        }
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return True

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _maybe_log_candle_refresh(self, *args, **kwargs):
            return None

        def _schedule_forager_candidate_candle_refresh(self):
            return None

        def _ensure_freshness_ledger(self):
            class Ledger:
                def stamp(self, *args, **kwargs):
                    return None

            return Ledger()

        has_position = pb_mod.Passivbot.has_position
        _urgent_active_candle_symbols = pb_mod.Passivbot._urgent_active_candle_symbols
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _rank_symbols_by_candle_staleness = (
            pb_mod.Passivbot._rank_symbols_by_candle_staleness
        )
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget

    bot = FakeBot()
    await pb_mod.Passivbot.update_ohlcvs_1m_for_actives(bot)

    called = [symbol for symbol, _kwargs in bot.cm.calls]
    assert called == ["POS/USDT:USDT"]


@pytest.mark.asyncio
async def test_active_candle_refresh_does_not_block_planning_when_rate_limited(monkeypatch):
    import passivbot as pb_mod

    now_ms = 10_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    stamps = []

    class FakeCM:
        default_window_candles = 120

        def is_rate_limited(self):
            return True

        async def get_candles(self, symbol, **kwargs):
            raise AssertionError(
                "rate-limited active refresh should break before fetch"
            )

        def get_completed_candle_health(self, symbol, windows=None, now_ms=None):
            return {
                "ok": False,
                "timeframes": {
                    "1m": {
                        "coverage_ok": False,
                        "latest_expected_ts": 120_000,
                        "last_cached_ts": 60_000,
                        "missing_candles": 1,
                    }
                },
            }

    class FakeBot:
        config = {"live": {"candles": {"max_ohlcv_fetches_per_minute": 4}}}
        active_symbols = ["POS/USDT:USDT"]
        PB_modes = {"long": {}, "short": {}}
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {}
        stop_signal_received = False
        cm = FakeCM()

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _maybe_log_candle_refresh(self, *args, **kwargs):
            return None

        def _ensure_freshness_ledger(self):
            class Ledger:
                def stamp(self, *args, **kwargs):
                    stamps.append((args, kwargs))

            return Ledger()

        _urgent_active_candle_symbols = pb_mod.Passivbot._urgent_active_candle_symbols
        _completed_candle_freshness_signature = (
            pb_mod.Passivbot._completed_candle_freshness_signature
        )

    bot = FakeBot()

    assert await pb_mod.Passivbot.update_ohlcvs_1m_for_actives(bot) is True
    assert stamps == []


@pytest.mark.asyncio
async def test_execute_to_exchange_schedules_forager_candidates_after_planning(
    monkeypatch,
):
    import passivbot as pb_mod

    now_ms = 10_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeBot:
        config = {"live": {"candles": {"max_ohlcv_fetches_per_minute": 4}}}
        debug_mode = True
        stop_signal_received = False

        def __init__(self):
            self.execution_scheduled = False
            self.events = []

        async def execution_cycle(self):
            self.events.append("execution_cycle")

        async def calc_orders_to_cancel_and_create(self):
            self.events.append("plan")
            return [], []

        def _schedule_forager_candidate_candle_refresh(self):
            self.events.append("forager_refresh_scheduled")

        async def _refresh_forager_candidate_candles(self):
            raise AssertionError(
                "forager candidate refresh must not block execute_to_exchange"
            )

    bot = FakeBot()
    assert await pb_mod.Passivbot.execute_to_exchange(bot) == ([], [])
    assert bot.events == ["execution_cycle", "plan", "forager_refresh_scheduled"]


@pytest.mark.asyncio
async def test_forager_candidate_refresh_scheduler_coalesces_running_task():
    import asyncio
    import passivbot as pb_mod

    class FakeBot:
        stop_signal_received = False
        config = {"live": {}}

        def __init__(self):
            self.maintainers = {}
            self.started_count = 0
            self.release = asyncio.Event()

        def is_forager_mode(self, pside=None):
            return True

        async def _refresh_forager_candidate_candles(self):
            self.started_count += 1
            await self.release.wait()

        _forager_candidate_candle_refresh_task = (
            pb_mod.Passivbot._forager_candidate_candle_refresh_task
        )
        _schedule_forager_candidate_candle_refresh = (
            pb_mod.Passivbot._schedule_forager_candidate_candle_refresh
        )

    bot = FakeBot()
    pb_mod.Passivbot._schedule_forager_candidate_candle_refresh(bot)
    pb_mod.Passivbot._schedule_forager_candidate_candle_refresh(bot)
    await asyncio.sleep(0)

    task = bot.maintainers.get("forager_candidate_candle_refresh")
    assert task is not None
    assert bot.started_count == 1

    bot.release.set()
    await task


@pytest.mark.asyncio
async def test_live_candle_refresh_failures_are_bounded_and_continue_unaffected_symbols(
    monkeypatch, caplog
):
    import passivbot as pb_mod

    now_ms = 1_000_000
    secret = "wss://private.example.test/?api_key=CANDLE_REFRESH_SECRET"
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def is_rate_limited(self):
            return False

        async def get_candles(self, symbol, **kwargs):
            self.calls.append(symbol)
            if symbol == "TIMEOUT/USDT:USDT":
                raise TimeoutError(secret)
            if symbol == "BROKEN/USDT:USDT":
                raise RuntimeError(secret)
            return []

    class Ledger:
        def __init__(self):
            self.stamps = []

        def stamp(self, *args, **kwargs):
            self.stamps.append((args, kwargs))

    class ActiveBot:
        stop_signal_received = False
        _shutdown_in_progress = False

        def __init__(self):
            self.cm = FakeCM()
            self.ledger = Ledger()

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _maybe_log_candle_refresh(self, *args, **kwargs):
            return None

        def _urgent_active_candle_symbols(self):
            return ["BROKEN/USDT:USDT", "OK/USDT:USDT"]

        def _completed_candle_health_now_ms(self):
            return now_ms

        def _completed_candle_freshness_signature(self, symbols, *, now_ms):
            return (("completed", tuple(symbols)),), []

        def _ensure_freshness_ledger(self):
            return self.ledger

        _shutdown_requested = pb_mod.Passivbot._shutdown_requested

    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_urgent_active_candle_symbols",
        lambda _bot: ["TIMEOUT/USDT:USDT", "BROKEN/USDT:USDT", "OK/USDT:USDT"],
    )
    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_completed_candle_freshness_signature",
        lambda _bot, symbols, *, now_ms: ((("completed", tuple(symbols)),), []),
    )
    bot = ActiveBot()
    with caplog.at_level(logging.WARNING):
        assert await pb_mod.Passivbot.update_ohlcvs_1m_for_actives(bot) is True

    assert bot.cm.calls == [
        "TIMEOUT/USDT:USDT",
        "BROKEN/USDT:USDT",
        "OK/USDT:USDT",
    ]
    assert bot.ledger.stamps
    assert (
        "Timed out acquiring candle lock for TIMEOUT/USDT:USDT; "
        "will retry next cycle | error_type=TimeoutError"
    ) in caplog.text
    assert "error refreshing candles for BROKEN/USDT:USDT" in caplog.text
    assert "error_type=TimeoutError" in caplog.text
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text

    caplog.clear()

    class OuterFailureBot:
        stop_signal_received = False
        _shutdown_in_progress = False
        _shutdown_requested = pb_mod.Passivbot._shutdown_requested

    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_completed_candle_health_now_ms",
        lambda _bot: (_ for _ in ()).throw(RuntimeError(secret)),
    )
    with caplog.at_level(logging.ERROR):
        assert await pb_mod.Passivbot.update_ohlcvs_1m_for_actives(OuterFailureBot()) is False

    assert "active refresh failed" in caplog.text
    assert "action=return_false" in caplog.text
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text

    caplog.clear()

    class ShutdownFailureBot(OuterFailureBot):
        stop_signal_received = True

    with caplog.at_level(logging.DEBUG):
        assert await pb_mod.Passivbot.update_ohlcvs_1m_for_actives(ShutdownFailureBot()) is False

    assert "stopped candle refresh during shutdown" in caplog.text
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.asyncio
async def test_forager_refresh_task_and_cap_log_bound_failure_diagnostics(monkeypatch, caplog):
    import passivbot as pb_mod

    secret = "https://private.example.test/?secret=FORAGER_REFRESH_SECRET"
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: 1_000_000)

    class FakeBot:
        def __init__(self):
            self.stop_signal_received = False
            self._shutdown_in_progress = False

        async def _refresh_forager_candidate_candles(self):
            raise RuntimeError(secret)

        _shutdown_requested = pb_mod.Passivbot._shutdown_requested

    bot = FakeBot()
    with caplog.at_level(logging.DEBUG):
        await pb_mod.Passivbot._forager_candidate_candle_refresh_task(bot)

        def raise_while_formatting(_symbol):
            raise RuntimeError(secret)

        monkeypatch.setattr(pb_mod.Passivbot, "_log_symbol", raise_while_formatting)
        pb_mod.Passivbot._log_forager_refresh_wall_time_cap(
            bot,
            symbol="BROKEN/USDT:USDT",
            max_refresh_ms=60_000,
            stale_age_ms=60_000,
            target_age_ms=30_000,
            refreshed_count=0,
            total_count=1,
        )

    assert "forager candidate refresh failed" in caplog.text
    assert "forager refresh cap log failed" in caplog.text
    assert caplog.text.count("error_type=RuntimeError") == 2
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.asyncio
async def test_forager_refresh_bounds_per_symbol_timeout_and_failure(monkeypatch, caplog):
    import passivbot as pb_mod

    now_ms = 1_000_000
    secret = "https://private.example.test/?token=FORAGER_SYMBOL_SECRET"
    symbols = ["TIMEOUT/USDT:USDT", "BROKEN/USDT:USDT", "OK/USDT:USDT"]
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    monkeypatch.setattr(
        pb_mod,
        "compute_live_warmup_windows",
        lambda *args, **kwargs: (
            {symbol: 10 for symbol in symbols},
            {symbol: 0 for symbol in symbols},
            {symbol: True for symbol in symbols},
        ),
    )
    monkeypatch.setattr(pb_mod.Passivbot, "_urgent_active_candle_symbols", lambda _bot: [])
    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_forager_refresh_budget",
        lambda _bot, *args, **kwargs: 3,
    )
    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_forager_target_staleness_ms",
        lambda _bot, *args, **kwargs: 0,
    )
    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_candidate_candle_surface_health",
        lambda _bot, *args, **kwargs: {"age_ms": 60_000, "coverage_ok": False, "no_basis": True},
    )

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        async def get_candles(self, symbol, **kwargs):
            self.calls.append(symbol)
            if symbol == "TIMEOUT/USDT:USDT":
                raise TimeoutError(secret)
            if symbol == "BROKEN/USDT:USDT":
                raise RuntimeError(secret)
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 12,
                    "max_forager_candle_refresh_seconds": 0,
                }
            }
        }
        approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
        stop_signal_received = False
        _shutdown_in_progress = False
        start_time_ms = now_ms

        def __init__(self):
            self.cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 3 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 0

        def bp(self, *args, **kwargs):
            return 0.0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _forager_refresh_budget(self, *args, **kwargs):
            return 3

        def _forager_target_staleness_ms(self, *args, **kwargs):
            return 0

        _shutdown_requested = pb_mod.Passivbot._shutdown_requested

    bot = FakeBot()
    with caplog.at_level(logging.WARNING):
        await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert bot.cm.calls == sorted(symbols)
    assert (
        "Timed out refreshing candles for TIMEOUT; "
        "forager refresh will retry | error_type=TimeoutError"
    ) in caplog.text
    assert "error refreshing forager candles for BROKEN" in caplog.text
    assert caplog.text.count("error_type=TimeoutError") == 1
    assert caplog.text.count("error_type=RuntimeError") == 1
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert (
        bot._forager_surface_failure_retry_after_ms[("TIMEOUT/USDT:USDT", "1m")]
        == now_ms + pb_mod._FORAGER_TRANSIENT_FAILURE_RETRY_MS
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["empty", "terminal_empty", "transport_failure"])
async def test_forager_fetch_failure_uses_bounded_surface_backoff(
    monkeypatch, caplog, outcome
):
    import numpy as np
    import passivbot as pb_mod

    now = {"ms": 1_000_000}
    symbol = "EMPTY/USDC:USDC"
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now["ms"])
    monkeypatch.setattr(
        pb_mod,
        "compute_live_warmup_windows",
        lambda *args, **kwargs: ({symbol: 10}, {symbol: 0}, {symbol: True}),
    )
    monkeypatch.setattr(
        pb_mod.Passivbot, "_urgent_active_candle_symbols", lambda _bot: []
    )
    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_forager_refresh_budget",
        lambda _bot, *args, **kwargs: 1,
    )
    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_forager_target_staleness_ms",
        lambda _bot, *args, **kwargs: 0,
    )
    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_candidate_candle_surface_health",
        lambda _bot, *args, **kwargs: {
            "age_ms": 60_000,
            "coverage_ok": False,
            "no_basis": True,
        },
    )

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = 0
            self.kwargs = []

        async def get_candles(self, symbol, **kwargs):
            self.calls += 1
            self.kwargs.append(dict(kwargs))
            if outcome == "transport_failure":
                raise pb_mod.OhlcvFetchError("bounded test failure")
            if outcome == "terminal_empty":
                raise pb_mod.OhlcvTerminalEmptyPage(
                    "bounded test failure",
                    partial_rows=np.empty((0,), dtype=pb_mod.CANDLE_DTYPE),
                    terminal_start_ts=0,
                    requested_end_ts=60_000,
                    pages=1,
                )
            return np.empty((0,), dtype=pb_mod.CANDLE_DTYPE)

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 12,
                    "max_forager_candle_refresh_seconds": 0,
                }
            }
        }
        approved_coins_minus_ignored_coins = {"long": {symbol}, "short": set()}
        stop_signal_received = False
        _shutdown_in_progress = False
        start_time_ms = now["ms"]

        def __init__(self):
            self.cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 0

        def bp(self, *args, **kwargs):
            return 0.0

        def _get_fetch_delay_seconds(self):
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _forager_target_staleness_ms = (
            pb_mod.Passivbot._forager_target_staleness_ms
        )
        _shutdown_requested = pb_mod.Passivbot._shutdown_requested

    bot = FakeBot()
    with caplog.at_level(logging.DEBUG):
        await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)
        await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert bot.cm.calls == 1
    assert bot.cm.kwargs[0]["max_age_ms"] == 1
    delay_ms = (
        pb_mod._FORAGER_TRANSIENT_FAILURE_RETRY_MS if outcome == "transport_failure"
        else pb_mod._FORAGER_TERMINAL_EMPTY_RETRY_MS
    )
    assert bot._forager_surface_failure_retry_after_ms[(symbol, "1m")] == now["ms"] + delay_ms
    if outcome == "terminal_empty":
        assert caplog.text.count("error_type=OhlcvTerminalEmptyPage") == 1
        assert "reached terminal empty page" in caplog.text
    elif outcome == "transport_failure":
        assert caplog.text.count("error_type=OhlcvFetchError") == 1
    else:
        assert "forager refresh made no tail progress" in caplog.text
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_uses_cache_only_for_secondary_forager_symbols(
    monkeypatch,
):
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        def __init__(self):
            self.calls = []
            self.last_refresh = {
                "A/USDT:USDT": 1,
                "B/USDT:USDT": now_ms - 10_000,
            }

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, **kwargs
        ):
            self.calls.append(("close", symbol, None, int(max_age_ms)))
            return 1.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, **kwargs
        ):
            self.calls.append(("qv", symbol, None, int(max_age_ms)))
            return 1.0

        async def get_latest_ema_log_range(
            self, symbol, *, span, tf=None, max_age_ms=None, **kwargs
        ):
            self.calls.append(("lr", symbol, tf, int(max_age_ms)))
            return 1.0

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 4,
                    "max_forager_candle_staleness_minutes": 10,
                }
            }
        }
        config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return True

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "ema_span_0_minutes":
                return 10.0
            if key == "ema_span_1_minutes":
                return 20.0
            if key == "entry_volatility_ema_span_hours":
                return 2.0
            return 0.0

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "forager_volume_drop_pct":
                return 0.0
            if key == "forager_score_weights":
                return _forager_score_weights()
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _rank_symbols_by_candle_staleness = (
            pb_mod.Passivbot._rank_symbols_by_candle_staleness
        )
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget

    bot = FakeBot()
    symbols = ["POS/USDT:USDT", "A/USDT:USDT", "B/USDT:USDT"]
    (
        _m1_close_emas,
        _m1_volume_emas,
        _m1_log_range_emas,
        _h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, modes={})

    by_symbol = {}
    for kind, symbol, tf, max_age_ms in bot.cm.calls:
        by_symbol.setdefault(symbol, []).append((kind, tf, max_age_ms))

    assert all(max_age <= 600_000 for _kind, _tf, max_age in by_symbol["POS/USDT:USDT"])
    assert "A/USDT:USDT" not in by_symbol
    assert "B/USDT:USDT" in by_symbol
    assert all(
        max_age >= 365 * 24 * 3600 * 1000
        for _kind, _tf, max_age in by_symbol["B/USDT:USDT"]
    )
    assert bot._orchestrator_ema_unavailable_symbols == {"A/USDT:USDT"}


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_fetches_selected_flat_normal_and_defers_unselected_forager_candidates(
    monkeypatch,
):
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbol = "ENTRY/USDT:USDT"

    class FakeCM:
        def __init__(self):
            self.calls = []
            self.last_refresh = {symbol: 0}

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            self.calls.append(("close", symbol, int(max_age_ms), allow_remote_fetch))
            return 1.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            self.calls.append(("qv", symbol, int(max_age_ms), allow_remote_fetch))
            return 1.0

        async def get_latest_ema_log_range(
            self,
            symbol,
            *,
            span,
            tf=None,
            max_age_ms=None,
            allow_remote_fetch=True,
            **kwargs,
        ):
            self.calls.append(("lr", symbol, int(max_age_ms), allow_remote_fetch))
            return 1.0

    class FakeBot:
        def __init__(self, pb_modes):
            self.config = {
                "live": {
                    "candles": {
                        "max_ohlcv_fetches_per_minute": 4,
                        "max_forager_candle_staleness_minutes": 10,
                    }
                },
                "bot": {"long": {"enabled": True}, "short": {"enabled": True}},
            }
            self.positions = {symbol: {"long": {"size": 0.0}, "short": {"size": 0.0}}}
            self.open_orders = {}
            self.PB_modes = pb_modes
            self.active_symbols = [symbol]
            self.inactive_coin_candle_ttl_ms = 600_000
            self.cm = FakeCM()
            self.refresh_scheduled = 0

        def is_forager_mode(self, pside=None):
            return True

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _schedule_forager_candidate_candle_refresh(self):
            self.refresh_scheduled += 1

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "ema_span_0_minutes":
                return 10.0
            if key == "ema_span_1_minutes":
                return 20.0
            if key == "entry_volatility_ema_span_hours":
                return 2.0
            return 0.0

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "forager_volume_drop_pct":
                return 0.0
            if key == "forager_score_weights":
                return _forager_score_weights()
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _rank_symbols_by_candle_staleness = (
            pb_mod.Passivbot._rank_symbols_by_candle_staleness
        )
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget

    # An already-selected flat forager initial-entry target keeps remote fetch enabled.
    selected_bot = FakeBot({"long": {symbol: "normal"}, "short": {}})
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        selected_bot, [symbol], modes={}
    )
    assert {call[1] for call in selected_bot.cm.calls} == {symbol}
    assert all(call[3] is True for call in selected_bot.cm.calls)
    assert all(call[2] < 365 * 24 * 3600 * 1000 for call in selected_bot.cm.calls)
    assert selected_bot._orchestrator_ema_unavailable_symbols == set()
    assert selected_bot.refresh_scheduled == 0

    # An unselected flat forager candidate (empty PB_modes, only present in active_symbols)
    # stays cache-only on the hot path, fails closed when never fetched, and schedules
    # asynchronous background refresh instead of consuming the 10s planning budget.
    unselected_bot = FakeBot({"long": {}, "short": {}})
    result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        unselected_bot, [symbol], modes={}
    )
    assert unselected_bot.cm.calls == []
    assert result[0][symbol] == {}
    assert unselected_bot._orchestrator_ema_unavailable_symbols == {symbol}
    assert unselected_bot.refresh_scheduled == 1


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_tracks_missing_required_forager_ema_by_side(
    monkeypatch,
):
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbol = "HYPE/USDT:USDT"

    class FakeCM:
        def get_last_refresh_ms(self, symbol):
            return now_ms

        def get_completed_candle_health(self, symbol, windows=None, now_ms=None):
            return {"ok": True, "timeframes": {"1m": {"coverage_ok": True}}}

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            return 100.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            return float("nan")

        async def get_latest_ema_log_range(
            self,
            symbol,
            *,
            span,
            tf=None,
            max_age_ms=None,
            allow_remote_fetch=True,
            **kwargs,
        ):
            return 0.001

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 4,
                    "max_forager_candle_staleness_minutes": 10,
                }
            }
        }
        config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        positions = {}
        open_orders = {}
        PB_modes = {"long": {}, "short": {}}
        active_symbols = []
        inactive_coin_candle_ttl_ms = 600_000
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _strategy_params_to_rust_dict(self, pside, symbol):
            return {
                "log_range_ema_span_minutes": 5.0,
                "log_range_ema_span_1h_candles": 0.0,
                "entry": {
                    "ema_span_0_minutes": 10.0,
                    "ema_span_1_minutes": 20.0,
                    "threshold_log_range_1m_slope": 0.0,
                    "retracement_log_range_1m_slope": 0.0,
                },
                "close": {
                    "threshold_log_range_1m_slope": 0.0,
                    "retracement_log_range_1m_slope": 0.0,
                },
            }

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "unstuck_enabled":
                return False
            raise KeyError(key)

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 760.0 if pside == "long" else 0.0
            if key == "forager_log_range_ema_span_minutes":
                return 0.0
            if key == "forager_volume_drop_pct":
                return 0.0
            if key == "forager_score_weights":
                return {
                    "volume": 1.0 if pside == "long" else 0.0,
                    "ema_readiness": 0.0,
                    "log_range": 0.0,
                }
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        _mode_override_to_orchestrator_mode = (
            pb_mod.Passivbot._mode_override_to_orchestrator_mode
        )
        _pb_mode_to_orchestrator_mode = pb_mod.Passivbot._pb_mode_to_orchestrator_mode
        _pside_blocks_new_entries = pb_mod.Passivbot._pside_blocks_new_entries
        _completed_candle_health_now_ms = pb_mod.Passivbot._completed_candle_health_now_ms
        _completed_candle_tail_gap_fallback_signature = (
            pb_mod.Passivbot._completed_candle_tail_gap_fallback_signature
        )
        _active_candle_tail_gap_max_ms = pb_mod.Passivbot._active_candle_tail_gap_max_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    (
        m1_close_emas,
        m1_volume_emas,
        _m1_log_range_emas,
        _h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], modes=bot.PB_modes
    )

    assert m1_close_emas[symbol]
    assert m1_volume_emas[symbol] == {}
    assert bot._orchestrator_ema_unavailable_symbols == set()
    assert bot._forager_rank_feature_unavailable_by_side == {
        "long": {symbol},
        "short": set(),
    }


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_marks_flat_forager_candidate_required_m1_lr_unavailable(
    monkeypatch,
):
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbol = "NEAR/USDT:USDT"

    class FakeCM:
        def get_last_refresh_ms(self, symbol):
            return now_ms

        def get_completed_candle_health(self, symbol, windows=None, now_ms=None):
            return {"ok": True, "timeframes": {"1m": {"coverage_ok": True}}}

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            return 100.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            return 1.0

        async def get_latest_ema_log_range(
            self,
            symbol,
            *,
            span,
            tf=None,
            max_age_ms=None,
            allow_remote_fetch=True,
            **kwargs,
        ):
            return float("nan")

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 4,
                    "max_forager_candle_staleness_minutes": 10,
                }
            },
            "bot": {"portfolio": {"strategy_kind": "trailing_martingale"}},
        }
        config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        positions = {symbol: {"long": {"size": 0.0}, "short": {"size": 0.0}}}
        open_orders = {}
        PB_modes = {"long": {}, "short": {}}
        active_symbols = []
        inactive_coin_candle_ttl_ms = 600_000
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def has_position(self, pside=None, symbol=None):
            if pside is None:
                return any(
                    abs(float(pos.get("size", 0.0) or 0.0)) > 0.0
                    for pos in self.positions.get(symbol, {}).values()
                )
            return (
                abs(float(self.positions.get(symbol, {}).get(pside, {}).get("size", 0.0)))
                > 0.0
            )

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _strategy_params_to_rust_dict(self, pside, symbol):
            return {
                "log_range_ema_span_minutes": 5.0,
                "log_range_ema_span_1h_candles": 0.0,
                "entry": {
                    "ema_span_0_minutes": 10.0,
                    "ema_span_1_minutes": 20.0,
                    "threshold_log_range_1m_slope": 1.0,
                    "retracement_log_range_1m_slope": 0.0,
                    "threshold_log_range_1h_slope": 0.0,
                    "retracement_log_range_1h_slope": 0.0,
                },
                "close": {
                    "threshold_log_range_1m_slope": 0.0,
                    "retracement_log_range_1m_slope": 0.0,
                    "threshold_log_range_1h_slope": 0.0,
                    "retracement_log_range_1h_slope": 0.0,
                },
            }

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "unstuck_enabled":
                return False
            raise KeyError(key)

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}:
                return 0.0
            if key == "forager_volume_drop_pct":
                return 0.0
            if key == "forager_score_weights":
                return _forager_score_weights()
            return 0.0

        _mode_override_to_orchestrator_mode = pb_mod.Passivbot._mode_override_to_orchestrator_mode
        _pb_mode_to_orchestrator_mode = pb_mod.Passivbot._pb_mode_to_orchestrator_mode
        _pside_blocks_new_entries = pb_mod.Passivbot._pside_blocks_new_entries
        _completed_candle_health_now_ms = pb_mod.Passivbot._completed_candle_health_now_ms
        _completed_candle_tail_gap_fallback_signature = (
            pb_mod.Passivbot._completed_candle_tail_gap_fallback_signature
        )
        _active_candle_tail_gap_max_ms = pb_mod.Passivbot._active_candle_tail_gap_max_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    (
        m1_close_emas,
        _m1_volume_emas,
        m1_log_range_emas,
        _h1_log_range_emas,
        _volumes_long,
        _log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, [symbol], modes=bot.PB_modes
    )

    assert m1_close_emas[symbol] == {}
    assert m1_log_range_emas[symbol] == {}
    assert bot._orchestrator_ema_unavailable_symbols == {symbol}

    bot_active = FakeBot()
    bot_active.PB_modes = {"long": {symbol: "normal"}, "short": {}}
    bot_active.active_symbols = [symbol]

    async def unavailable_log_range(*args, **kwargs):
        raise TimeoutError("log range unavailable")

    bot_active.cm.get_latest_ema_log_range = unavailable_log_range
    active_result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot_active, [symbol], modes=bot_active.PB_modes
    )
    assert active_result[2][symbol] == {}
    assert bot_active._orchestrator_allow_missing_strategy_inputs_symbols == {symbol}

    bot_with_position = FakeBot()
    bot_with_position.positions = {
        symbol: {"long": {"size": 1.0}, "short": {"size": 0.0}}
    }
    bot_with_position.cm.get_latest_ema_log_range = unavailable_log_range
    held_result = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot_with_position, [symbol], modes=bot_with_position.PB_modes
    )
    assert held_result[2][symbol] == {}
    assert bot_with_position._orchestrator_allow_missing_strategy_inputs_symbols == {
        symbol
    }


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_projection_context_summary_is_debug(
    monkeypatch,
    caplog,
):
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbols = ["LATE_A/USDT:USDT", "LATE_B/USDT:USDT"]

    class FakeCM:
        def get_last_refresh_ms(self, symbol):
            return now_ms - 30_000

        def get_last_final_ts(self, symbol):
            return 0

        def get_completed_candle_health(self, symbol, windows=None, now_ms=None):
            return {
                "ok": False,
                "timeframes": {
                    "1m": {
                        "coverage_ok": False,
                        "timeframe": "1m",
                        "open_tail_gap": True,
                        "latest_expected_ts": 1_920_000,
                        "last_cached_ts": 1_860_000,
                        "missing_spans": [(1_920_000, 1_920_000)],
                        "tail_gap_age_ms": 60_000,
                        "tail_gap_candles": 1,
                        "missing_candles": 1,
                    }
                },
            }

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            return 100.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            return 42.0

        async def get_latest_ema_log_range(
            self,
            symbol,
            *,
            span,
            tf=None,
            max_age_ms=None,
            allow_remote_fetch=True,
            **kwargs,
        ):
            if tf == "1h":
                return 0.01
            raise TimeoutError("m1 log range unavailable")

        async def get_latest_cached_ema_metrics(
            self,
            symbol,
            spans_by_metric,
            *,
            max_staleness_ms=None,
            window_candles=None,
            timeframe="1m",
        ):
            return {}

        async def get_projected_open_tail_ema_metrics(
            self,
            symbol,
            spans_by_metric,
            *,
            latest_expected_ts,
            last_cached_ts,
            max_tail_gap_ms,
        ):
            return {
                "close": {float(span): 100.0 for span in spans_by_metric.get("close", [])},
                "qv": {float(span): 0.0 for span in spans_by_metric.get("qv", [])},
                "log_range": {
                    float(span): 0.0 for span in spans_by_metric.get("log_range", [])
                },
            }

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 4,
                    "max_forager_candle_staleness_minutes": 10,
                }
            },
            "bot": {"portfolio": {"strategy_kind": "trailing_martingale"}},
        }
        config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        positions = {
            symbol: {"long": {"size": 0.0}, "short": {"size": 0.0}}
            for symbol in symbols
        }
        open_orders = {}
        PB_modes = {"long": {}, "short": {}}
        active_symbols = []
        inactive_coin_candle_ttl_ms = 600_000
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def has_position(self, pside=None, symbol=None):
            return False

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _strategy_params_to_rust_dict(self, pside, symbol):
            return {
                "log_range_ema_span_minutes": 5.0,
                "log_range_ema_span_1h_candles": 0.0,
                "entry": {
                    "ema_span_0_minutes": 10.0,
                    "ema_span_1_minutes": 20.0,
                    "threshold_log_range_1m_slope": 1.0,
                    "retracement_log_range_1m_slope": 0.0,
                    "threshold_log_range_1h_slope": 0.0,
                    "retracement_log_range_1h_slope": 0.0,
                },
                "close": {
                    "threshold_log_range_1m_slope": 0.0,
                    "retracement_log_range_1m_slope": 0.0,
                    "threshold_log_range_1h_slope": 0.0,
                    "retracement_log_range_1h_slope": 0.0,
                },
            }

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "unstuck_enabled":
                return False
            raise KeyError(key)

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "forager_volume_drop_pct":
                return 0.0
            if key == "forager_score_weights":
                return _forager_score_weights(volatility=1.0 if pside == "long" else 0.0)
            return 0.0

        _mode_override_to_orchestrator_mode = pb_mod.Passivbot._mode_override_to_orchestrator_mode
        _pb_mode_to_orchestrator_mode = pb_mod.Passivbot._pb_mode_to_orchestrator_mode
        _pside_blocks_new_entries = pb_mod.Passivbot._pside_blocks_new_entries
        _completed_candle_health_now_ms = pb_mod.Passivbot._completed_candle_health_now_ms
        _completed_candle_tail_gap_fallback_signature = (
            pb_mod.Passivbot._completed_candle_tail_gap_fallback_signature
        )
        _active_candle_tail_gap_max_ms = pb_mod.Passivbot._active_candle_tail_gap_max_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    events = []
    bot._live_event_current_cycle_id = "cy_tail"
    bot._orchestrator_ema_issue_last_log_ms = {
        ("open_tail_projection_context_summary",): now_ms - 15 * 60 * 1000
    }

    def emit_live_event(event_type, *args, **kwargs):
        events.append((event_type, kwargs))
        return object()

    bot._emit_live_event = emit_live_event
    with caplog.at_level(logging.DEBUG):
        (
            m1_close_emas,
            m1_volume_emas,
            m1_log_range_emas,
            h1_log_range_emas,
            volumes_long,
            log_ranges_long,
        ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, symbols, modes=bot.PB_modes
        )

    projection_summary_records = [
        record
        for record in caplog.records
        if "open-tail EMA projection contexts" in record.message
    ]
    assert len(projection_summary_records) == 1
    assert projection_summary_records[0].levelno == logging.DEBUG
    assert "symbols=2" in projection_summary_records[0].message
    assert bot._orchestrator_ema_issue_last_log_ms[
        ("open_tail_projection_context_summary",)
    ] == now_ms
    assert not any(
        "open-tail EMA projection contexts" in record.message
        and record.levelno == logging.INFO
        for record in caplog.records
    )
    for symbol in symbols:
        assert set(m1_close_emas[symbol]) == {10.0, 20.0, (10.0 * 20.0) ** 0.5}
        assert all(
            value == pytest.approx(100.0)
            for value in m1_close_emas[symbol].values()
        )
        assert m1_volume_emas[symbol][5.0] == pytest.approx(42.0)
        assert m1_log_range_emas[symbol] == {}
        assert h1_log_range_emas[symbol] == {}
        assert volumes_long[symbol] == pytest.approx(42.0)
        assert symbol not in log_ranges_long
        assert (
            bot._orchestrator_ema_projection_details[symbol]["tail_gap_age_ms"]
            == 60_000
        )
    assert bot._orchestrator_ema_projection_symbols == set(symbols)
    assert bot._orchestrator_ema_unavailable_symbols == set()
    assert bot._forager_rank_feature_unavailable_by_side == {
        "long": set(symbols),
        "short": set(),
    }
    assert not any(
        "late open-tail EMA projection context" in record.message
        and record.levelno >= logging.INFO
        for record in caplog.records
    )
    tail_events = [
        kwargs
        for event_type, kwargs in events
        if event_type == EventTypes.CANDLE_TAIL_PROJECTED
    ]
    assert len(tail_events) == len(symbols)
    assert {event["cycle_id"] for event in tail_events} == {"cy_tail"}
    assert {event["symbol"] for event in tail_events} == set(symbols)
    assert {event["reason_code"] for event in tail_events} == {
        "late_open_tail_projection"
    }
    assert {event["data"]["latest_expected_ts"] for event in tail_events} == {
        1_920_000
    }
    assert {event["data"]["last_cached_ts"] for event in tail_events} == {1_860_000}
    assert {event["data"]["tail_gap_age_ms"] for event in tail_events} == {60_000}


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_skips_cache_only_never_fetched_secondaries(
    monkeypatch,
    caplog,
):
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        def __init__(self):
            self.calls = []
            self.last_refresh = {
                "FETCH/USDT:USDT": 0,
                "SKIP/USDT:USDT": 0,
            }

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, **kwargs
        ):
            self.calls.append(("close", symbol, None, int(max_age_ms)))
            return 1.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, **kwargs
        ):
            self.calls.append(("qv", symbol, None, int(max_age_ms)))
            return 1.0

        async def get_latest_ema_log_range(
            self, symbol, *, span, tf=None, max_age_ms=None, **kwargs
        ):
            self.calls.append(("lr", symbol, tf, int(max_age_ms)))
            return 1.0

    class FakeBot:
        config = {"live": {"candles": {"max_ohlcv_fetches_per_minute": 4}}}
        config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return True

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "ema_span_0_minutes":
                return 10.0
            if key == "ema_span_1_minutes":
                return 20.0
            if key == "entry_volatility_ema_span_hours":
                return 2.0
            return 0.0

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "forager_volume_drop_pct":
                return 0.0
            if key == "forager_score_weights":
                return _forager_score_weights()
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _rank_symbols_by_candle_staleness = (
            pb_mod.Passivbot._rank_symbols_by_candle_staleness
        )
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget

    bot = FakeBot()
    with caplog.at_level(logging.DEBUG):
        (
            m1_close_emas,
            m1_volume_emas,
            m1_log_range_emas,
            h1_log_range_emas,
            volumes_long,
            log_ranges_long,
        ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, ["POS/USDT:USDT", "FETCH/USDT:USDT", "SKIP/USDT:USDT"], modes={}
        )

    called_symbols = {symbol for _kind, symbol, _tf, _max_age_ms in bot.cm.calls}
    assert "POS/USDT:USDT" in called_symbols
    assert "FETCH/USDT:USDT" not in called_symbols
    assert "SKIP/USDT:USDT" not in called_symbols
    assert m1_close_emas["FETCH/USDT:USDT"] == {}
    assert m1_volume_emas["FETCH/USDT:USDT"] == {}
    assert m1_log_range_emas["FETCH/USDT:USDT"] == {}
    assert h1_log_range_emas["FETCH/USDT:USDT"] == {}
    assert "FETCH/USDT:USDT" not in volumes_long
    assert "FETCH/USDT:USDT" not in log_ranges_long
    assert m1_close_emas["SKIP/USDT:USDT"] == {}
    assert m1_volume_emas["SKIP/USDT:USDT"] == {}
    assert m1_log_range_emas["SKIP/USDT:USDT"] == {}
    assert h1_log_range_emas["SKIP/USDT:USDT"] == {}
    assert "SKIP/USDT:USDT" not in volumes_long
    assert "SKIP/USDT:USDT" not in log_ranges_long
    assert bot._orchestrator_ema_unavailable_symbols == {
        "FETCH/USDT:USDT",
        "SKIP/USDT:USDT",
    }
    assert any(
        "cache-only EMA skipped" in record.message
        and "unavailable=2" in record.message
        for record in caplog.records
    )
    assert not any(
        "skipping orchestrator EMA fetch for never-fetched cache-only symbol"
        in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_carries_cached_forager_qv_log_range(
    monkeypatch,
):
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        def __init__(self):
            self.calls = []
            self.cached_calls = []

        def get_last_refresh_ms(self, symbol):
            return 1

        def get_last_final_ts(self, symbol):
            return 1_860_000 if symbol == "SECONDARY/USDT:USDT" else 1_920_000

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            self.calls.append(("close", symbol, None, int(max_age_ms), allow_remote_fetch))
            return 1.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            self.calls.append(("qv", symbol, None, int(max_age_ms), allow_remote_fetch))
            return float("nan") if symbol == "SECONDARY/USDT:USDT" else 1.0

        async def get_latest_ema_log_range(
            self,
            symbol,
            *,
            span,
            tf=None,
            max_age_ms=None,
            allow_remote_fetch=True,
            **kwargs,
        ):
            self.calls.append(("lr", symbol, tf, int(max_age_ms), allow_remote_fetch))
            if symbol == "SECONDARY/USDT:USDT" and tf is None:
                return float("nan")
            return 1.0

        async def get_latest_cached_ema_metrics(
            self,
            symbol,
            spans_by_metric,
            *,
            max_staleness_ms=None,
            window_candles=None,
            timeframe="1m",
        ):
            self.cached_calls.append((symbol, dict(spans_by_metric), int(max_staleness_ms)))
            out = {}
            if symbol == "SECONDARY/USDT:USDT":
                if "qv" in spans_by_metric:
                    out["qv"] = 321.0
                if "log_range" in spans_by_metric:
                    out["log_range"] = 0.006
                if "forager_log_range" in spans_by_metric:
                    out["forager_log_range"] = 0.006
            return out

        async def get_projected_open_tail_ema_metrics(
            self,
            symbol,
            spans_by_metric,
            *,
            latest_expected_ts,
            last_cached_ts,
            max_tail_gap_ms,
        ):
            return {
                "close": {float(span): 1.0 for span in spans_by_metric.get("close", [])},
                "qv": {float(span): 0.0 for span in spans_by_metric.get("qv", [])},
                "log_range": {
                    float(span): 0.0 for span in spans_by_metric.get("log_range", [])
                },
            }

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 4,
                    "max_forager_candle_staleness_minutes": 5,
                }
            }
        }
        config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return True

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "ema_span_0_minutes":
                return 10.0
            if key == "ema_span_1_minutes":
                return 20.0
            if key == "entry_volatility_ema_span_hours":
                return 2.0
            return 0.0

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "forager_volume_drop_pct":
                return 0.0
            if key == "forager_score_weights":
                return _forager_score_weights(
                    volume=1.0 if pside == "long" else 0.0,
                    volatility=1.0 if pside == "long" else 0.0,
                )
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _rank_symbols_by_candle_staleness = (
            pb_mod.Passivbot._rank_symbols_by_candle_staleness
        )
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget

    bot = FakeBot()
    (
        _m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        _h1_log_range_emas,
        volumes_long,
        log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, ["POS/USDT:USDT", "SECONDARY/USDT:USDT"], modes={}
    )

    assert m1_volume_emas["SECONDARY/USDT:USDT"][5.0] == pytest.approx(321.0)
    assert m1_log_range_emas["SECONDARY/USDT:USDT"][7.0] == pytest.approx(0.006)
    assert volumes_long["SECONDARY/USDT:USDT"] == pytest.approx(321.0)
    assert log_ranges_long["SECONDARY/USDT:USDT"] == pytest.approx(0.006)
    secondary_calls = [call for call in bot.cm.calls if call[1] == "SECONDARY/USDT:USDT"]
    assert secondary_calls
    assert not any(call[4] for call in secondary_calls)
    assert bot.cm.cached_calls
    assert bot._orchestrator_ema_unavailable_symbols == set()


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_uses_cache_only_for_secondaries_without_open_slots(
    monkeypatch,
):
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        def __init__(self):
            self.calls = []
            self.last_refresh = {
                "POS/USDT:USDT": now_ms - 10_000,
                "SECONDARY/USDT:USDT": now_ms - 10_000,
            }

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, **kwargs
        ):
            self.calls.append(("close", symbol, None, int(max_age_ms)))
            return 1.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, **kwargs
        ):
            self.calls.append(("qv", symbol, None, int(max_age_ms)))
            return 1.0

        async def get_latest_ema_log_range(
            self, symbol, *, span, tf=None, max_age_ms=None, **kwargs
        ):
            self.calls.append(("lr", symbol, tf, int(max_age_ms)))
            return 1.0

    class FakeBot:
        config = {"live": {"candles": {"max_ohlcv_fetches_per_minute": 30}}}
        config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return True

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "ema_span_0_minutes":
                return 10.0
            if key == "ema_span_1_minutes":
                return 20.0
            if key == "entry_volatility_ema_span_hours":
                return 2.0
            return 0.0

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "forager_volume_drop_pct":
                return 0.0
            if key == "forager_score_weights":
                return _forager_score_weights()
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        get_symbols_with_pos = pb_mod.Passivbot.get_symbols_with_pos
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _rank_symbols_by_candle_staleness = (
            pb_mod.Passivbot._rank_symbols_by_candle_staleness
        )
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget

    bot = FakeBot()
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, ["POS/USDT:USDT", "SECONDARY/USDT:USDT"], modes={}
    )

    cache_only_ttl = 365 * 24 * 3600 * 1000
    by_symbol = {}
    for kind, symbol, tf, max_age_ms in bot.cm.calls:
        by_symbol.setdefault(symbol, []).append((kind, tf, max_age_ms))

    assert all(
        max_age < cache_only_ttl for _kind, _tf, max_age in by_symbol["POS/USDT:USDT"]
    )
    assert all(
        max_age >= cache_only_ttl
        for _kind, _tf, max_age in by_symbol["SECONDARY/USDT:USDT"]
    )


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_disables_remote_fetch_for_cache_only_secondaries(
    monkeypatch,
):
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        def __init__(self):
            self.calls = []
            self.last_refresh = {
                "POS/USDT:USDT": now_ms - 10_000,
                "SECONDARY/USDT:USDT": now_ms - 10_000,
            }

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            self.calls.append(("close", symbol, bool(allow_remote_fetch)))
            return 1.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            self.calls.append(("qv", symbol, bool(allow_remote_fetch)))
            return 1.0

        async def get_latest_ema_log_range(
            self,
            symbol,
            *,
            span,
            tf=None,
            max_age_ms=None,
            allow_remote_fetch=True,
            **kwargs,
        ):
            self.calls.append(("lr", symbol, bool(allow_remote_fetch)))
            return 1.0

    class FakeBot:
        config = {"live": {"candles": {"max_ohlcv_fetches_per_minute": 30}}}
        config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return True

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "ema_span_0_minutes":
                return 10.0
            if key == "ema_span_1_minutes":
                return 20.0
            if key == "entry_volatility_ema_span_hours":
                return 2.0
            return 0.0

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "forager_volume_drop_pct":
                return 0.0
            if key == "forager_score_weights":
                return _forager_score_weights()
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        get_symbols_with_pos = pb_mod.Passivbot.get_symbols_with_pos
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _rank_symbols_by_candle_staleness = (
            pb_mod.Passivbot._rank_symbols_by_candle_staleness
        )
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget

    bot = FakeBot()
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, ["POS/USDT:USDT", "SECONDARY/USDT:USDT"], modes={}
    )

    by_symbol = {}
    for kind, symbol, allow_remote_fetch in bot.cm.calls:
        by_symbol.setdefault(symbol, []).append((kind, allow_remote_fetch))

    assert by_symbol["POS/USDT:USDT"]
    assert by_symbol["SECONDARY/USDT:USDT"]
    assert all(allowed for _kind, allowed in by_symbol["POS/USDT:USDT"])
    assert not any(allowed for _kind, allowed in by_symbol["SECONDARY/USDT:USDT"])


@pytest.mark.asyncio
async def test_orchestrator_ema_bundle_scopes_incomplete_cache_only_ranking_by_side(
    monkeypatch,
):
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        def __init__(self):
            self.calls = []
            self.last_refresh = {
                "FETCH/USDT:USDT": 1,
                "CACHE/USDT:USDT": now_ms - 10_000,
            }

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, **kwargs
        ):
            self.calls.append(("close", symbol, None, int(max_age_ms)))
            return 1.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, **kwargs
        ):
            self.calls.append(("qv", symbol, None, int(max_age_ms)))
            if symbol == "CACHE/USDT:USDT":
                raise RuntimeError("no cached volume")
            return 1.0

        async def get_latest_ema_log_range(
            self, symbol, *, span, tf=None, max_age_ms=None, **kwargs
        ):
            self.calls.append(("lr", symbol, tf, int(max_age_ms)))
            return 1.0

    class FakeBot:
        config = {"live": {"candles": {"max_ohlcv_fetches_per_minute": 4}}}
        config["bot"] = {"long": {"enabled": True}, "short": {"enabled": True}}
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return True

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "ema_span_0_minutes":
                return 10.0
            if key == "ema_span_1_minutes":
                return 20.0
            if key == "entry_volatility_ema_span_hours":
                return 2.0
            return 0.0

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "forager_volume_drop_pct":
                return 0.0
            if key == "forager_score_weights":
                return _forager_score_weights(volume=1.0 if pside == "long" else 0.0)
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _rank_symbols_by_candle_staleness = (
            pb_mod.Passivbot._rank_symbols_by_candle_staleness
        )
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget

    bot = FakeBot()
    (
        m1_close_emas,
        m1_volume_emas,
        m1_log_range_emas,
        h1_log_range_emas,
        volumes_long,
        log_ranges_long,
    ) = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, ["POS/USDT:USDT", "FETCH/USDT:USDT", "CACHE/USDT:USDT"], modes={}
    )

    called_symbols = {symbol for _kind, symbol, _tf, _max_age_ms in bot.cm.calls}
    assert "CACHE/USDT:USDT" in called_symbols
    assert m1_close_emas["CACHE/USDT:USDT"]
    assert m1_volume_emas["CACHE/USDT:USDT"] == {}
    assert isinstance(m1_log_range_emas["CACHE/USDT:USDT"], dict)
    assert isinstance(h1_log_range_emas["CACHE/USDT:USDT"], dict)
    assert "CACHE/USDT:USDT" not in volumes_long
    assert isinstance(log_ranges_long["CACHE/USDT:USDT"], float)
    assert bot._orchestrator_ema_unavailable_symbols == {"FETCH/USDT:USDT"}
    assert bot._forager_rank_feature_unavailable_by_side == {
        "long": {"CACHE/USDT:USDT", "FETCH/USDT:USDT"},
        "short": set(),
    }


def test_required_candle_health_windows_include_indicator_and_diagnostic_timeframes():
    import passivbot as pb_mod

    class FakeCM:
        pass

    class FakeBot:
        config = {
            "live": {},
            "bot": {
                "long": {"enabled": True},
                "portfolio": {"warmup": {"activation_span_fraction": 0.0, "max_minutes": None}},
            },
        }
        cm = FakeCM()
        approved_coins_minus_ignored_coins = {
            "long": {"BTC/USDT:USDT"},
            "short": set(),
        }

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def is_forager_mode(self, pside=None):
            return pside == "long"

        def get_symbols_approved_or_has_pos(self, pside):
            return {"BTC/USDT:USDT"} if pside == "long" else set()

        def get_symbols_with_pos(self, pside):
            return {"BTC/USDT:USDT"} if pside == "long" else set()

        def bp(self, pside, key, symbol):
            values = {
                "ema_span_0_minutes": 10.0,
                "ema_span_1_minutes": 25.0,
                "forager_volume_ema_span_minutes": 7.0,
                "forager_log_range_ema_span_minutes": 11.0,
                "entry_volatility_ema_span_hours": 3.0,
            }
            return values.get(key, 0.0)

    windows = pb_mod.Passivbot._required_candle_windows_by_symbol(FakeBot())

    assert windows["BTC/USDT:USDT"]["1m"] == {"candles": 25, "required": True}
    assert windows["BTC/USDT:USDT"]["15m"] == {"candles": 1, "required": False}
    assert windows["BTC/USDT:USDT"]["1h"] == {"candles": 3, "required": True}


def test_forager_target_staleness_obeys_configured_cap():
    import passivbot as pb_mod

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_active_candle_tail_gap_minutes": 10,
                    "max_forager_candle_staleness_minutes": 10,
                }
            }
        }
        inactive_coin_candle_ttl_ms = 600_000

    bot = FakeBot()
    target_ms = pb_mod.Passivbot._forager_target_staleness_ms(bot, 100, 2)

    assert target_ms == 10 * 60_000


def test_forager_target_staleness_does_not_derive_below_active_tail_grace():
    import passivbot as pb_mod

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_active_candle_tail_gap_minutes": 10,
                    "max_forager_candle_staleness_minutes": None,
                }
            }
        }
        inactive_coin_candle_ttl_ms = 600_000

    bot = FakeBot()

    assert pb_mod.Passivbot._forager_target_staleness_ms(bot, 18, 24) == 10 * 60_000
    assert pb_mod.Passivbot._forager_target_staleness_ms(bot, 100, 2) == 50 * 60_000


def test_forager_target_staleness_explicit_cap_may_shorten_active_tail_grace():
    import passivbot as pb_mod

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_active_candle_tail_gap_minutes": 10,
                    "max_forager_candle_staleness_minutes": 5,
                }
            }
        }
        inactive_coin_candle_ttl_ms = 600_000

    bot = FakeBot()

    assert pb_mod.Passivbot._forager_target_staleness_ms(bot, 18, 24) == 5 * 60_000


def test_required_candle_health_window_failures_are_bounded_and_keep_other_side_windows(caplog):
    import passivbot as pb_mod

    secret = "api_key=health-window-secret\nTraceback (most recent call last)"

    class FakeCM:
        pass

    class FakeBot:
        cm = FakeCM()
        config = {"live": {}, "bot": {"portfolio": {"warmup": {"max_minutes": None}}}}

        def get_max_n_positions(self, pside):
            if pside == "long":
                raise RuntimeError(secret)
            return 2

        def get_current_n_positions(self, pside):
            if pside == "long":
                raise RuntimeError(secret)
            return 1

        def get_symbols_with_pos(self, pside):
            if pside == "long":
                raise RuntimeError(secret)
            return {"SHORT/USDT:USDT"}

        def is_forager_mode(self, pside):
            if pside == "long":
                raise RuntimeError(secret)
            return False

        def get_symbols_approved_or_has_pos(self, pside):
            if pside == "long":
                raise RuntimeError(secret)
            return {"SHORT/USDT:USDT"}

        def bp(self, pside, key, symbol):
            return 0.0

    with caplog.at_level(logging.DEBUG):
        windows = pb_mod.Passivbot._required_candle_windows_by_symbol(FakeBot())

    messages = [record.getMessage() for record in caplog.records if "health windows" in record.message]
    assert len(messages) == 5
    assert all("pside=long" in message and "error_type=RuntimeError" in message for message in messages)
    assert all(secret not in message and "Traceback" not in message for message in messages)
    assert windows == {
        "SHORT/USDT:USDT": {
            "1m": {"candles": 1, "required": True},
            "15m": {"candles": 1, "required": False},
            "1h": {"candles": 1, "required": False},
        }
    }


def test_startup_active_candle_symbols_include_positions_orders_and_active():
    import passivbot as pb_mod

    class FakeBot:
        active_symbols = ["ACTIVE/USDT:USDT"]
        positions = {
            "POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}},
            "FLAT/USDT:USDT": {"long": {"size": 0.0}, "short": {"size": 0.0}},
        }
        open_orders = {"OO/USDT:USDT": [{"id": "1"}], "EMPTY/USDT:USDT": []}

    assert pb_mod.Passivbot._startup_active_candle_symbols(FakeBot()) == [
        "ACTIVE/USDT:USDT",
        "OO/USDT:USDT",
        "POS/USDT:USDT",
    ]


@pytest.mark.asyncio
async def test_trading_ready_warmup_only_uses_startup_active_symbols(monkeypatch):
    import passivbot as pb_mod

    now_ms = 20_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeBot:
        active_symbols = ["ACTIVE/USDT:USDT"]
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {"OO/USDT:USDT": [{"id": "1"}]}

        def __init__(self):
            self.calls = []

        _startup_active_candle_symbols = pb_mod.Passivbot._startup_active_candle_symbols

        async def warmup_candles_staggered(self, **kwargs):
            self.calls.append(kwargs)

    bot = FakeBot()
    await pb_mod.Passivbot.warmup_trading_ready_candles(bot)

    assert bot.calls == [
        {
            "symbols_override": ["ACTIVE/USDT:USDT", "OO/USDT:USDT", "POS/USDT:USDT"],
            "skip_jitter": True,
            "context": "trading-ready warmup",
        }
    ]


def test_warmup_candle_cache_decision_accepts_fresh_complete_1m_cache(monkeypatch):
    import passivbot as pb_mod

    now_ms = 120 * 60_000
    latest_expected = now_ms - 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        exchange = object()

        def get_completed_candle_health(self, symbol, windows, *, now_ms=None):
            assert symbol == "CACHED/USDT:USDT"
            assert windows == {"1m": {"candles": 12, "required": True}}
            return {
                "ok": True,
                "timeframes": {
                    "1m": {
                        "coverage_ok": True,
                        "latest_expected_ts": latest_expected,
                        "last_cached_ts": latest_expected,
                        "missing_candles": 0,
                        "last_refresh_ms": now_ms - 30_000,
                        "refresh_age_ms": 30_000,
                    }
                },
            }

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = {"live": {}}
    bot.exchange = "bybit"
    bot.user = "test_user"
    bot.cm = FakeCM()

    decision = pb_mod.Passivbot._warmup_candle_cache_decision(
        bot,
        "CACHED/USDT:USDT",
        timeframe="1m",
        required_candles=12,
        ttl_ms=300_000,
        now_ms=now_ms,
    )

    assert decision["accepted"] is True
    assert decision["reason_code"] == "warm_cache_accepted"
    assert decision["cold_path_required"] is False
    assert decision["covered_end_ms"] == latest_expected
    assert decision["source_fingerprint"] == "bybit:test_user:CACHED/USDT:USDT:1m:12"


def test_warmup_candle_cache_decision_rejects_stale_or_forced_cache(monkeypatch):
    import passivbot as pb_mod

    now_ms = 120 * 60_000
    latest_expected = now_ms - 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        exchange = object()

        def get_completed_candle_health(self, symbol, windows, *, now_ms=None):
            return {
                "ok": True,
                "timeframes": {
                    "1m": {
                        "coverage_ok": True,
                        "latest_expected_ts": latest_expected,
                        "last_cached_ts": latest_expected,
                        "missing_candles": 0,
                        "last_refresh_ms": now_ms - 600_001,
                        "refresh_age_ms": 600_001,
                    }
                },
            }

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = {"live": {}}
    bot.exchange = "bybit"
    bot.user = "test_user"
    bot.cm = FakeCM()

    stale = pb_mod.Passivbot._warmup_candle_cache_decision(
        bot,
        "STALE/USDT:USDT",
        timeframe="1m",
        required_candles=12,
        ttl_ms=300_000,
        now_ms=now_ms,
    )
    assert stale["accepted"] is False
    assert stale["reason_code"] == "stale_refresh"
    assert stale["cold_path_required"] is True

    bot.config = {"live": {"startup": {"force_cold_startup": True}}}
    forced = pb_mod.Passivbot._warmup_candle_cache_decision(
        bot,
        "STALE/USDT:USDT",
        timeframe="1m",
        required_candles=12,
        ttl_ms=300_000,
        now_ms=now_ms,
    )
    assert forced["accepted"] is False
    assert forced["reason_code"] == "force_cold_startup"


@pytest.mark.asyncio
async def test_warmup_candles_reuses_fresh_1m_cache(monkeypatch, caplog):
    import passivbot as pb_mod

    now_ms = 120 * 60_000
    latest_expected = now_ms - 60_000
    cached_symbol = "CACHED/USDT:USDT"
    cold_symbols = [f"MISS{idx}/USDT:USDT" for idx in range(20)]
    symbols = [cached_symbol, *cold_symbols]
    secret = "https://private.example.test/?token=CANDLE_INDEX_SECRET"
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    def fake_compute_live_warmup_windows(*args, **kwargs):
        return (
            {symbol: 12 for symbol in symbols},
            {symbol: 0 for symbol in symbols},
            {symbol: True for symbol in symbols},
        )

    monkeypatch.setattr(
        pb_mod, "compute_live_warmup_windows", fake_compute_live_warmup_windows
    )

    class FakeCM:
        default_window_candles = 120
        exchange = object()

        def __init__(self):
            self.calls = []

        def start_synth_candle_batch(self):
            return None

        def start_candle_replace_batch(self):
            return None

        def flush_synth_candle_batch(self):
            return None

        def flush_candle_replace_batch(self):
            return None

        def get_completed_candle_health(self, symbol, windows, *, now_ms=None):
            coverage_ok = symbol == cached_symbol
            return {
                "ok": coverage_ok,
                "timeframes": {
                    "1m": {
                        "coverage_ok": coverage_ok,
                        "latest_expected_ts": latest_expected,
                        "last_cached_ts": latest_expected if coverage_ok else None,
                        "missing_candles": 0 if coverage_ok else 12,
                        "last_refresh_ms": now_ms - 30_000 if coverage_ok else 0,
                        "refresh_age_ms": 30_000 if coverage_ok else None,
                    }
                },
            }

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"activation_span_fraction": 0.0, "max_minutes": None}}},
            "live": {"startup": {"force_cold_startup": False}},
        }
        exchange = "bybit"
        user = "test_user"
        approved_coins_minus_ignored_coins = {"long": set(), "short": set()}
        stop_signal_received = False

        def __init__(self):
            self.cm = FakeCM()
            self.rebuild_calls = []

        _force_cold_startup = pb_mod.Passivbot._force_cold_startup

        def get_max_n_positions(self, pside):
            return 0

        def get_current_n_positions(self, pside):
            return 0

        def get_symbols_with_pos(self, pside):
            return []

        def _candle_fetch_concurrency(self, *, context):
            return 1

        def _get_fetch_delay_seconds(self):
            return 0.0

        async def _sleep_unless_shutdown(self, *args, **kwargs):
            return None

        async def rebuild_required_candle_indices(self, *args, **kwargs):
            self.rebuild_calls.append((args, kwargs))
            raise RuntimeError(secret)

    bot = FakeBot()
    events = []
    bot._live_event_current_cycle_id = "cy_warmup"

    def emit_live_event(event_type, *args, **kwargs):
        events.append((event_type, kwargs))
        return object()

    bot._emit_live_event = emit_live_event
    with caplog.at_level(logging.DEBUG):
        await pb_mod.Passivbot.warmup_candles_staggered(
            bot,
            symbols_override=symbols,
            skip_jitter=True,
            context="trading-ready warmup",
        )

    assert [symbol for symbol, _ in bot.cm.calls] == sorted(cold_symbols)
    warmup_records = [
        record for record in caplog.records if record.message.startswith("[warmup]")
    ]
    assert warmup_records
    assert all(record.levelno == logging.DEBUG for record in warmup_records)
    assert any("trading-ready warmup" in record.message for record in warmup_records)
    target = next(record.message for record in warmup_records if "target" in record.message)
    assert "activation_span_fraction=" in target and "max_minutes=" in target
    assert "warmup_ratio=" not in target and "max_warmup_minutes=" not in target
    assert any("slot view" in record.message for record in warmup_records)
    assert any("windows" in record.message for record in warmup_records)
    assert any("candles:" in record.message for record in warmup_records)
    assert any(
        "cache decision" in record.message
        and "reused=1" in record.message
        and "cold=20" in record.message
        for record in warmup_records
    )
    warmup_events = [
        kwargs
        for event_type, kwargs in events
        if event_type == EventTypes.CACHE_WARMUP_DECISION
    ]
    assert len(warmup_events) == 1
    assert warmup_events[0]["cycle_id"] == "cy_warmup"
    assert warmup_events[0]["reason_code"] == "warmup_cache_decision"
    assert warmup_events[0]["data"]["context"] == "trading-ready warmup"
    assert warmup_events[0]["data"]["symbol_count"] == 21
    assert warmup_events[0]["data"]["reused_count"] == 1
    assert warmup_events[0]["data"]["cold_count"] == 20
    assert warmup_events[0]["data"]["cold_path_required"] is True
    assert warmup_events[0]["data"]["reason_counts"] == {
        "missing_coverage": 20,
        "warm_cache_accepted": 1,
    }
    assert warmup_events[0]["data"]["window_min_candles"] == 12
    assert warmup_events[0]["data"]["window_max_candles"] == 12
    assert "candle index rebuild skipped" in caplog.text
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("missing_hours", "force_all", "expected_spans"),
    [
        pytest.param(set(), False, [], id="complete"),
        pytest.param({11}, False, [(10, 12)], id="rollover"),
        pytest.param({4, 8}, False, [(3, 6), (7, 10)], id="internal-gaps"),
        pytest.param({0, 1}, False, [(0, 3)], id="missing-prefix"),
        pytest.param(set(), True, [(0, 12)], id="explicit-force"),
    ],
)
async def test_forager_warmup_refreshes_minutes_and_repairs_native_hours(
    tmp_path, monkeypatch, missing_hours, force_all, expected_spans
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import numpy as np
    import passivbot as pb
    from candlestick_manager import CANDLE_DTYPE, ONE_MIN_MS, CandlestickManager
    from config.schema import get_expanded_config_prototype

    symbol = "NEW/USDT:USDT"
    hour = 60 * ONE_MIN_MS
    start = 1_800_000_000_000
    now = start + 12 * hour
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(
        pb, "compute_live_warmup_windows",
        lambda *args, **kwargs: ({symbol: 12}, {symbol: 12}, {}),
    )
    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.exchange = "fake"
    bot.config = get_expanded_config_prototype()
    bot.approved_coins_minus_ignored_coins = {"long": {symbol}, "short": set()}
    bot.get_current_n_positions = bot.get_max_n_positions = lambda pside: 0
    bot.is_forager_mode = lambda pside: pside == "long"
    bot._forager_new_normal_warmup_symbols = {symbol}
    bot.stop_signal_received = False

    def candles(timestamps):
        return np.array([(ts, 1, 2, 1, 1, 1) for ts in timestamps], dtype=CANDLE_DTYPE)

    requests = []
    with CandlestickManager(
        exchange=SimpleNamespace(id="fake"), cache_dir=str(tmp_path), archive_enabled=False
    ) as cm:
        bot.cm = cm
        cm._now_ms_callback = lambda: now
        cm._persist_batch(
            symbol, candles(range(now - 12 * ONE_MIN_MS, now, ONE_MIN_MS)),
            timeframe="1m", merge_cache=True, last_refresh_ms=now,
        )
        cm._persist_batch(
            symbol, candles(start + i * hour for i in range(12) if i not in missing_hours),
            timeframe="1h",
        )
        cm.refresh = AsyncMock()

        async def fetch(symbol, since, until, *, timeframe, **kwargs):
            requests.append((timeframe, since, until, cm._remote_fetch_time_remaining()))
            return candles(range(since, until, hour))

        cm._fetch_ohlcv_paginated = fetch
        if force_all:
            await bot.warmup_candles_staggered(
                symbols_override=[symbol], skip_jitter=True, ttl_ms=0
            )
        else:
            assert await bot._warmup_new_forager_normal_symbols([symbol]) == {symbol}

        cm.refresh.assert_awaited_once_with(
            symbol=symbol, through_ts=now - ONE_MIN_MS, raise_on_partial_empty_page=True
        )
        assert [(tf, lo, hi) for tf, lo, hi, _ in requests] == [
            ("1h", start + lo * hour, start + hi * hour) for lo, hi in expected_spans
        ]
        assert all(0 < remaining <= 10 for *_, remaining in requests)
        rows = await cm.get_candles(
            symbol, start_ts=start, timeframe="1h", allow_remote_fetch=False
        )
        assert rows["ts"].tolist() == list(range(start, now, hour))


@pytest.mark.asyncio
async def test_newly_normal_forager_warmup_trigger_is_debug_only(monkeypatch, caplog):
    import passivbot as pb_mod

    monkeypatch.setattr(pb_mod, "utc_ms", lambda: 1_000_000)

    class FakeBot:
        _forager_new_normal_warmup_symbols = {"NEW/USDT:USDT"}

        def __init__(self):
            self.calls = []

        def is_forager_mode(self, pside):
            return pside == "long"

        async def warmup_candles_staggered(self, **kwargs):
            self.calls.append(kwargs)

    bot = FakeBot()
    with caplog.at_level(logging.DEBUG):
        warmed = await pb_mod.Passivbot._warmup_new_forager_normal_symbols(
            bot, ["NEW/USDT:USDT"]
        )

    assert warmed == {"NEW/USDT:USDT"}
    assert bot.calls == [
        {
            "symbols_override": ["NEW/USDT:USDT"],
            "force_1m_refresh": True,
            "skip_jitter": True,
            "context": "forager-selected warmup",
        }
    ]
    forager_records = [
        record
        for record in caplog.records
        if "forager-selected normal warmup" in record.message
    ]
    assert len(forager_records) == 1
    assert forager_records[0].levelno == logging.DEBUG


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("jitter", "expected_fragments"),
    [(3.0, ("sleeping",)), (12.0, ("waiting", "remaining"))],
)
async def test_warmup_candles_force_cold_startup_fetches_cached_symbol(
    monkeypatch, caplog, jitter, expected_fragments
):
    import passivbot as pb_mod

    now_ms = 120 * 60_000
    latest_expected = now_ms - 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    monkeypatch.setattr(
        pb_mod,
        "compute_live_warmup_windows",
        lambda *args, **kwargs: (
            {"CACHED/USDT:USDT": 12},
            {"CACHED/USDT:USDT": 0},
            {"CACHED/USDT:USDT": True},
        ),
    )

    class FakeCM:
        default_window_candles = 120
        exchange = object()

        def __init__(self):
            self.calls = []

        def start_synth_candle_batch(self):
            return None

        def start_candle_replace_batch(self):
            return None

        def flush_synth_candle_batch(self):
            return None

        def flush_candle_replace_batch(self):
            return None

        def get_completed_candle_health(self, symbol, windows, *, now_ms=None):
            return {
                "ok": True,
                "timeframes": {
                    "1m": {
                        "coverage_ok": True,
                        "latest_expected_ts": latest_expected,
                        "last_cached_ts": latest_expected,
                        "missing_candles": 0,
                        "last_refresh_ms": now_ms - 30_000,
                        "refresh_age_ms": 30_000,
                    }
                },
            }

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"activation_span_fraction": 0.0, "max_minutes": None}}},
            "live": {
                "startup": {"force_cold_startup": True, "warmup_jitter_seconds": 30.0}
            }
        }
        exchange = "bybit"
        user = "test_user"
        approved_coins_minus_ignored_coins = {"long": set(), "short": set()}
        stop_signal_received = False

        def __init__(self):
            self.cm = FakeCM()

        _force_cold_startup = pb_mod.Passivbot._force_cold_startup

        def get_max_n_positions(self, pside):
            return 0

        def get_current_n_positions(self, pside):
            return 0

        def get_symbols_with_pos(self, pside):
            return []

        def _candle_fetch_concurrency(self, *, context):
            return 1

        def _get_fetch_delay_seconds(self):
            return 0.0

        async def _sleep_unless_shutdown(self, *args, **kwargs):
            return None

        async def rebuild_required_candle_indices(self, *args, **kwargs):
            return None

    monkeypatch.setattr(pb_mod.random, "uniform", lambda *_args: jitter)
    bot = FakeBot()
    with caplog.at_level(logging.DEBUG):
        await pb_mod.Passivbot.warmup_candles_staggered(
            bot,
            symbols_override=["CACHED/USDT:USDT"],
            context="trading-ready warmup",
        )

    assert [symbol for symbol, _ in bot.cm.calls] == ["CACHED/USDT:USDT"]
    jitter_records = [record for record in caplog.records if "warmup jitter" in record.message]
    assert all(record.levelno == logging.DEBUG for record in jitter_records)
    assert len(jitter_records) == len(expected_fragments)
    assert all(
        any(fragment in record.message for record in jitter_records)
        for fragment in expected_fragments
    )


@pytest.mark.asyncio
async def test_background_candle_warmup_is_scheduled_not_awaited():
    import passivbot as pb_mod

    class FakeBot:
        config = {"live": {}}

        def __init__(self):
            self.maintainers = {}
            self.started = False
            self.release = asyncio.Event()

        async def _background_candle_warmup_task(self):
            self.started = True
            await self.release.wait()

    import asyncio

    bot = FakeBot()
    await pb_mod.Passivbot.start_background_candle_warmup(bot)

    task = bot.maintainers.get("background_candle_warmup")
    assert task is not None
    await asyncio.sleep(0)
    assert bot.started is True
    assert not task.done()
    bot.release.set()
    await task


@pytest.mark.asyncio
async def test_background_candle_warmup_success_is_debug_and_keeps_timing_mark(caplog):
    import passivbot as pb_mod

    class FakeBot:
        live_event_console_enabled = True
        _live_event_pipeline = object()

        def __init__(self):
            self.events = []

        async def warmup_candles_staggered(self, **kwargs):
            assert kwargs == {"context": "background warmup"}

        def _emit_live_event(self, event_type, **kwargs):
            self.events.append((event_type, kwargs))

    bot = FakeBot()

    with caplog.at_level(logging.DEBUG):
        await pb_mod.Passivbot._background_candle_warmup_task(bot)

    records = [record for record in caplog.records if "background warmup" in record.message]
    assert [record.levelno for record in records] == [logging.DEBUG, logging.DEBUG]
    assert [record.message for record in records] == [
        "[candle] background warmup starting",
        "[candle] background warmup complete",
    ]
    assert bot.events[0][0] == EventTypes.BOT_STARTUP_TIMING
    assert bot.events[0][1]["level"] == "info"
    assert bot.events[0][1]["data"]["phase"] == "full-warmup"


@pytest.mark.asyncio
async def test_background_candle_warmup_failure_remains_error(caplog):
    import passivbot as pb_mod

    class FakeBot:
        async def warmup_candles_staggered(self, **kwargs):
            raise RuntimeError("warmup failed")

    with caplog.at_level(logging.DEBUG):
        await pb_mod.Passivbot._background_candle_warmup_task(FakeBot())

    records = [record for record in caplog.records if "background warmup failed" in record.message]
    assert len(records) == 1
    assert records[0].levelno == logging.ERROR
    assert records[0].message == "[candle] background warmup failed | error_type=RuntimeError"


@pytest.mark.asyncio
async def test_forager_candidate_refresh_rotates_by_completed_candle_staleness(
    monkeypatch,
):
    import passivbot as pb_mod

    now_holder = {"now": 10_000_000}
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_holder["now"])

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []
            self.last_final = {
                "FRESH/USDT:USDT": now_holder["now"] - 60_000,
                "STALE/USDT:USDT": now_holder["now"] - 30 * 60_000,
                "OLDER/USDT:USDT": now_holder["now"] - 20 * 60_000,
            }

        def get_last_final_ts(self, symbol):
            return int(self.last_final.get(symbol, 0))

        def get_last_refresh_ms(self, symbol):
            return int(self.last_final.get(symbol, 0))

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            self.last_final[symbol] = int(kwargs["end_ts"])
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 1}},
        }
        approved_coins_minus_ignored_coins = {
            "long": {"FRESH/USDT:USDT", "STALE/USDT:USDT", "OLDER/USDT:USDT"},
            "short": set(),
        }
        active_symbols = []
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "forager_volume_ema_span_minutes":
                return 10.0
            if key == "forager_log_range_ema_span_minutes":
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)
    now_holder["now"] += 60_000
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert [symbol for symbol, _kwargs in bot.cm.calls] == [
        "STALE/USDT:USDT",
        "OLDER/USDT:USDT",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("long_slope", [0.0, 1.0])
async def test_forager_candidate_refresh_warms_required_native_h1_surface(monkeypatch, long_slope):
    import passivbot as pb_mod

    now_ms = 12 * 60 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbol = "H1/USDT:USDT"

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_completed_candle_health(self, _symbol, windows, now_ms=None):
            timeframe = next(iter(windows))
            required = int(windows[timeframe])
            if timeframe == "1m":
                return {
                    "timeframes": {
                        "1m": {
                            "coverage_ok": True,
                            "loaded_rows": required,
                            "last_cached_ts": now_ms - 60_000,
                            "last_cached_age_ms": 0,
                            "missing_candles": 0,
                            "tail_gap_candles": 0,
                        }
                    }
                }
            return {
                "timeframes": {
                    "1h": {
                        "coverage_ok": False,
                        "loaded_rows": 0,
                        "last_cached_ts": None,
                        "last_cached_age_ms": None,
                        "missing_candles": required,
                        "tail_gap_candles": required,
                    }
                }
            }

        async def get_candles(self, called_symbol, **kwargs):
            self.calls.append((called_symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {
                "long": {"enabled": True}, "short": {"enabled": False},
                "portfolio": {"warmup": {"max_minutes": None}},
            },
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 4}},
        }
        approved_coins_minus_ignored_coins = {"long": {symbol}, "short": {symbol}}
        has_position = pb_mod.Passivbot.has_position
        active_symbols = []
        positions = {}
        open_orders = {}
        PB_modes = {"long": {symbol: "graceful_stop"}, "short": {}}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return True

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, _pside):
            return 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key == "log_range_ema_span_1h_candles":
                return 784.0 if _pside == "long" else 1500.0
            if key == "entry_log_range_1h_slope":
                return long_slope if _pside == "long" else 1.0
            if key in {
                "ema_span_0_minutes",
                "ema_span_1_minutes",
                "forager_volume_ema_span_minutes",
                "forager_log_range_ema_span_minutes",
            }:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    if not long_slope:
        assert bot.cm.calls == []
        assert bot._forager_startup_ready_sides == {"long", "short"}
        return
    assert len(bot.cm.calls) == 1
    called_symbol, kwargs = bot.cm.calls[0]
    assert called_symbol == symbol
    assert kwargs["timeframe"] == "1h"
    assert kwargs["max_lookback_candles"] == 784
    assert kwargs["max_age_ms"] == 1
    assert kwargs["end_ts"] % (60 * 60_000) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cap,span,expected", [
    (60, 500.0, 60), (5.5, 500.0, 6), (1.0, 500.0, 1), (0.5, 500.0, 1),
    (None, 500.0, 500), (5.5, 3.25, 4), (60, 3.25, 4), (None, 3.25, 120),
])
async def test_forager_candidate_refresh_honors_warmup_cap_below_default(monkeypatch, cap, span, expected):
    import passivbot as pb_mod

    now_ms = 12 * 60 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbol = "CAPPED/USDT:USDT"

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_completed_candle_health(self, _symbol, windows, now_ms=None):
            required = int(windows["1m"])
            return {
                "timeframes": {
                    "1m": {
                        "coverage_ok": False,
                        "loaded_rows": 0,
                        "last_cached_ts": None,
                        "last_cached_age_ms": None,
                        "missing_candles": required,
                        "tail_gap_candles": required,
                    }
                }
            }

        async def get_candles(self, called_symbol, **kwargs):
            self.calls.append((called_symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 4}},
            "bot": {"portfolio": {"warmup": {"max_minutes": cap}}},
        }
        approved_coins_minus_ignored_coins = {"long": {symbol}, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, _pside):
            return 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}:
                return span
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert len(bot.cm.calls) == 1
    _, kwargs = bot.cm.calls[0]
    assert kwargs["timeframe"] == "1m"
    assert kwargs["max_lookback_candles"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_calls", "available_budget", "slots_open", "expected_budget_calls"),
    [(0, 0, False, 0), (0, 0, True, 0), (4, 0, False, 1)],
)
async def test_forager_candidate_refresh_skips_warmup_when_budget_is_zero(
    monkeypatch, max_calls, available_budget, slots_open, expected_budget_calls
):
    import passivbot as pb_mod

    warmup_calls = []

    def fail_if_warmup_computed(*args, **kwargs):
        warmup_calls.append((args, kwargs))
        raise AssertionError("zero-budget refresh must not compute warmup windows")

    monkeypatch.setattr(
        pb_mod, "compute_live_warmup_windows", fail_if_warmup_computed
    )

    class FakeBot:
        config = {"live": {"candles": {"max_ohlcv_fetches_per_minute": max_calls}}}
        approved_coins_minus_ignored_coins = {
            "long": {"IDLE/USDT:USDT"},
            "short": set(),
        }

        def __init__(self):
            self.budget_calls = 0

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 0 if pside == "long" and slots_open else 1

        def _forager_refresh_budget(self, *args, **kwargs):
            self.budget_calls += 1
            return available_budget

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert warmup_calls == []
    assert bot.budget_calls == expected_budget_calls


@pytest.mark.asyncio
async def test_forager_candidate_refresh_does_not_charge_healthy_scan(monkeypatch):
    import passivbot as pb_mod

    now_ms = 12 * 60 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbols = {f"S{idx:03d}/USDT:USDT" for idx in range(9)}
    cold = "S008/USDT:USDT"

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.health_calls = []
            self.fetch_calls = []

        def get_completed_candle_health(self, symbol, windows, now_ms=None):
            required = int(windows["1m"])
            self.health_calls.append(symbol)
            is_cold = symbol == cold
            return {
                "timeframes": {
                    "1m": {
                        "coverage_ok": not is_cold,
                        "loaded_rows": 0 if is_cold else required,
                        "last_cached_ts": None if is_cold else now_ms - 60_000,
                        "last_cached_age_ms": None if is_cold else 0,
                        "missing_candles": required if is_cold else 0,
                        "tail_gap_candles": required if is_cold else 0,
                    }
                }
            }

        async def get_candles(self, symbol, **kwargs):
            self.fetch_calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 1}},
        }
        approved_coins_minus_ignored_coins = {"long": symbols, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key in {
                "forager_volume_ema_span_minutes",
                "forager_log_range_ema_span_minutes",
            }:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert len(bot.cm.health_calls) == 8
    assert bot.cm.fetch_calls == []
    assert bot._forager_refresh_state["tokens"] == pytest.approx(1.0)

    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert bot.cm.fetch_calls[0][0] == cold
    assert bot._forager_refresh_state["tokens"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_forager_candidate_refresh_skips_unused_native_h1_surface(monkeypatch):
    import passivbot as pb_mod

    now_ms = 12 * 60 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbol = "UNUSED-H1/USDT:USDT"

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.health_calls = []
            self.fetch_calls = []

        def get_completed_candle_health(self, _symbol, windows, now_ms=None):
            timeframe = next(iter(windows))
            self.health_calls.append(timeframe)
            required = int(windows[timeframe])
            return {
                "timeframes": {
                    timeframe: {
                        "coverage_ok": True,
                        "loaded_rows": required,
                        "last_cached_ts": now_ms - 60_000,
                        "last_cached_age_ms": 0,
                        "missing_candles": 0,
                        "tail_gap_candles": 0,
                    }
                }
            }

        async def get_candles(self, symbol, **kwargs):
            self.fetch_calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"long": {"enabled": True}, "portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 4}},
        }
        approved_coins_minus_ignored_coins = {"long": {symbol}, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def bp(self, _pside, key, _symbol):
            if key == "log_range_ema_span_1h_candles":
                return 100.0
            if key in {
                "forager_volume_ema_span_minutes",
                "forager_log_range_ema_span_minutes",
            }:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert bot.cm.health_calls == ["1m"]
    assert bot.cm.fetch_calls == []


@pytest.mark.asyncio
async def test_forager_candidate_refresh_tolerates_tail_within_target_age(monkeypatch):
    import passivbot as pb_mod

    now_ms = 12 * 60 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbol = "TAIL/USDT:USDT"

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_completed_candle_health(self, _symbol, windows, now_ms=None):
            required = int(windows["1m"])
            return {
                "timeframes": {
                    "1m": {
                        "coverage_ok": False,
                        "loaded_rows": required - 1,
                        "last_cached_ts": now_ms - 2 * 60_000,
                        "last_cached_age_ms": 60_000,
                        "missing_candles": 1,
                        "open_tail_gap": True,
                        "tail_gap_candles": 1,
                    }
                }
            }

        async def get_candles(self, called_symbol, **kwargs):
            self.calls.append((called_symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 4,
                    "max_forager_candle_staleness_minutes": 10,
                }
            }
        }
        approved_coins_minus_ignored_coins = {"long": {symbol}, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, _pside):
            return 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert bot.cm.calls == []


@pytest.mark.asyncio
async def test_forager_candidate_refresh_bounds_and_rotates_health_scans(monkeypatch):
    import passivbot as pb_mod

    now_holder = {"ms": 12 * 60 * 60_000}
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_holder["ms"])
    symbols = {f"S{idx:03d}/USDT:USDT" for idx in range(100)}

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.health_calls = []
            self.fetch_calls = []

        def get_completed_candle_health(self, symbol, windows, now_ms=None):
            self.health_calls.append((symbol, dict(windows)))
            required = int(windows["1m"])
            return {
                "timeframes": {
                    "1m": {
                        "coverage_ok": True,
                        "loaded_rows": required,
                        "last_cached_ts": now_ms - 60_000,
                        "last_cached_age_ms": 0,
                        "missing_candles": 0,
                        "tail_gap_candles": 0,
                    }
                }
            }

        async def get_candles(self, symbol, **kwargs):
            self.fetch_calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 1}},
        }
        approved_coins_minus_ignored_coins = {"long": symbols, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)
    first_symbols = {symbol for symbol, _ in bot.cm.health_calls}
    assert len(bot.cm.health_calls) == 8
    assert bot.cm.fetch_calls == []

    now_holder["ms"] += 60_000
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)
    second_symbols = {symbol for symbol, _ in bot.cm.health_calls[8:]}
    assert len(bot.cm.health_calls) == 16
    assert first_symbols.isdisjoint(second_symbols)


@pytest.mark.asyncio
async def test_forager_candidate_refresh_keeps_unfetched_stale_surfaces_pending(
    monkeypatch,
):
    import passivbot as pb_mod

    now_holder = {"ms": 12 * 60 * 60_000}
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_holder["ms"])
    symbols = {f"S{idx:03d}/USDT:USDT" for idx in range(20)}

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.fetch_calls = []

        def get_completed_candle_health(self, _symbol, windows, now_ms=None):
            required = int(windows["1m"])
            return {
                "timeframes": {
                    "1m": {
                        "coverage_ok": False,
                        "loaded_rows": 0,
                        "last_cached_ts": None,
                        "last_cached_age_ms": None,
                        "missing_candles": required,
                        "tail_gap_candles": required,
                    }
                }
            }

        async def get_candles(self, symbol, **kwargs):
            self.fetch_calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 1}},
        }
        approved_coins_minus_ignored_coins = {"long": symbols, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)
    now_holder["ms"] += 60_000
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert [symbol for symbol, _ in bot.cm.fetch_calls] == [
        "S000/USDT:USDT",
        "S001/USDT:USDT",
    ]


@pytest.mark.asyncio
async def test_forager_candidate_staleness_counts_only_refreshable_surfaces(monkeypatch):
    import passivbot as pb_mod

    now_ms = 12 * 60 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    inactive = "IDLE/USDT:USDT"
    urgent = {f"ACTIVE{idx}/USDT:USDT" for idx in range(5)}
    warmup_inputs = []

    def fake_compute_live_warmup_windows(candidates_by_side, *args, **kwargs):
        warmup_inputs.append(candidates_by_side)
        return ({inactive: 120}, {inactive: 10}, 120)

    monkeypatch.setattr(
        pb_mod, "compute_live_warmup_windows", fake_compute_live_warmup_windows
    )

    class FakeCM:
        default_window_candles = 120

        def get_completed_candle_health(self, _symbol, windows, now_ms=None):
            timeframe = next(iter(windows))
            required = int(windows[timeframe])
            return {
                "timeframes": {
                    timeframe: {
                        "coverage_ok": True,
                        "loaded_rows": required,
                        "last_cached_ts": now_ms - 60_000,
                        "last_cached_age_ms": 0,
                        "missing_candles": 0,
                        "tail_gap_candles": 0,
                    }
                }
            }

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 4}},
        }
        approved_coins_minus_ignored_coins = {
            "long": urgent | {inactive},
            "short": set(),
        }
        active_symbols = []
        positions = {}
        open_orders = {}
        PB_modes = {
            "long": {**{symbol: "normal" for symbol in urgent}, inactive: "graceful_stop"},
            "short": {},
        }
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def __init__(self):
            self.staleness_counts = []

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def bp(self, _pside, key, _symbol):
            if key in {"log_range_ema_span_1h_candles", "entry_log_range_1h_slope"}:
                return 10.0 if key == "log_range_ema_span_1h_candles" else 1.0
            return 0.0

        def _forager_refresh_budget(self, *args, **kwargs):
            return 1

        def _forager_target_staleness_ms(self, surface_count, max_calls):
            self.staleness_counts.append((surface_count, max_calls))
            return 60_000

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert warmup_inputs == [{"long": {inactive}}]
    assert bot.staleness_counts == [(2, 4)]


@pytest.mark.asyncio
async def test_forager_candidate_refresh_prioritizes_cold_1m_before_1h(monkeypatch):
    import passivbot as pb_mod

    now_ms = 12 * 60 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbols = {"A/USDT:USDT", "B/USDT:USDT"}

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_completed_candle_health(self, _symbol, windows, now_ms=None):
            timeframe = next(iter(windows))
            required = int(windows[timeframe])
            return {
                "timeframes": {
                    timeframe: {
                        "coverage_ok": False,
                        "loaded_rows": 0,
                        "last_cached_ts": None,
                        "last_cached_age_ms": None,
                        "missing_candles": required,
                        "tail_gap_candles": required,
                    }
                }
            }

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"long": {"enabled": True}, "portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 1}},
        }
        approved_coins_minus_ignored_coins = {"long": symbols, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key == "log_range_ema_span_1h_candles":
                return 784.0
            if key == "entry_log_range_1h_slope":
                return 1.0
            if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert len(bot.cm.calls) == 1
    assert bot.cm.calls[0][1]["timeframe"] == "1m"


@pytest.mark.asyncio
async def test_forager_candidate_refresh_interleaves_h1_health_scans(monkeypatch):
    import passivbot as pb_mod

    now_ms = 12 * 60 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbols = {f"S{idx:03d}/USDT:USDT" for idx in range(20)}

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.health_calls = []
            self.fetch_calls = []

        def get_completed_candle_health(self, symbol, windows, now_ms=None):
            timeframe = next(iter(windows))
            required = int(windows[timeframe])
            self.health_calls.append((symbol, timeframe))
            if timeframe == "1m":
                return {
                    "timeframes": {
                        timeframe: {
                            "coverage_ok": True,
                            "loaded_rows": required,
                            "last_cached_ts": now_ms - 60_000,
                            "last_cached_age_ms": 0,
                            "missing_candles": 0,
                            "tail_gap_candles": 0,
                        }
                    }
                }
            return {
                "timeframes": {
                    timeframe: {
                        "coverage_ok": False,
                        "loaded_rows": 0,
                        "last_cached_ts": None,
                        "last_cached_age_ms": None,
                        "missing_candles": required,
                        "tail_gap_candles": required,
                    }
                }
            }

        async def get_candles(self, symbol, **kwargs):
            self.fetch_calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"long": {"enabled": True}, "portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 1}},
        }
        approved_coins_minus_ignored_coins = {"long": symbols, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key == "log_range_ema_span_1h_candles":
                return 10.0
            if key == "entry_log_range_1h_slope":
                return 1.0
            if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert len(bot.cm.health_calls) == 9
    assert {timeframe for _, timeframe in bot.cm.health_calls} == {"1m", "1h"}
    assert len(bot.cm.fetch_calls) == 1
    assert bot.cm.fetch_calls[0][1]["timeframe"] == "1h"


@pytest.mark.asyncio
async def test_forager_candidate_refresh_follows_manager_native_history_eligibility(monkeypatch):
    import passivbot as pb_mod

    now_holder = {"ms": 48 * 60 * 60_000}
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_holder["ms"])
    symbol = "LATE/USDT:USDT"

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.has_partial_h1 = False
            self.fail_next_h1 = False
            self.fetch_calls = []

        def get_completed_candle_health(self, _symbol, windows, now_ms=None):
            timeframe = next(iter(windows))
            required = int(windows[timeframe])
            if timeframe == "1m":
                return {
                    "timeframes": {
                        timeframe: {
                            "coverage_ok": True,
                            "loaded_rows": required,
                            "last_cached_ts": now_ms - 60_000,
                            "last_cached_age_ms": 0,
                            "missing_candles": 0,
                            "missing_spans": [],
                            "tail_gap_candles": 0,
                            "open_tail_gap": False,
                        }
                    }
                }
            if not self.has_partial_h1:
                return {
                    "timeframes": {
                        timeframe: {
                            "coverage_ok": False,
                            "loaded_rows": 0,
                            "last_cached_ts": None,
                            "last_cached_age_ms": None,
                            "missing_candles": required,
                            "missing_spans": [],
                            "tail_gap_candles": required,
                            "open_tail_gap": False,
                        }
                    }
                }
            start_ts = now_ms - required * 60 * 60_000
            last_cached_ts = now_ms - 60 * 60_000
            return {
                "timeframes": {
                    timeframe: {
                        "coverage_ok": False,
                        "refresh_needed": required > 10 or now_ms >= 72 * 60 * 60_000,
                        "loaded_rows": required - 5,
                        "start_ts": start_ts,
                        "last_cached_ts": last_cached_ts,
                        "last_cached_age_ms": 0,
                        "missing_candles": 5,
                        "missing_spans": [(start_ts, start_ts + 4 * 60 * 60_000)],
                        "tail_gap_candles": 0,
                        "open_tail_gap": False,
                    }
                }
            }

        async def get_candles(self, symbol, **kwargs):
            self.fetch_calls.append((symbol, kwargs))
            if kwargs["timeframe"] == "1h" and self.fail_next_h1:
                self.fail_next_h1 = False
                raise RuntimeError("transient 1h fetch failure")
            if kwargs["timeframe"] == "1h":
                self.has_partial_h1 = True
                return [object()]
            return []

    class FakeBot:
        config = {
            "bot": {"long": {"enabled": True}, "portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 4}},
        }
        approved_coins_minus_ignored_coins = {"long": {symbol}, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()
        h1_required = 10.0

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key == "log_range_ema_span_1h_candles":
                return self.h1_required
            if key == "entry_log_range_1h_slope":
                return 1.0
            if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)
    now_holder["ms"] += 60_000
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert [kwargs["timeframe"] for _, kwargs in bot.cm.fetch_calls] == ["1h"]

    bot.h1_required = 20.0
    now_holder["ms"] += 60_000
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert [kwargs["timeframe"] for _, kwargs in bot.cm.fetch_calls] == ["1h", "1h"]
    assert bot.cm.fetch_calls[-1][1]["max_lookback_candles"] == 20

    now_holder["ms"] += 24 * 60 * 60_000
    bot.cm.fail_next_h1 = True
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert [kwargs["timeframe"] for _, kwargs in bot.cm.fetch_calls] == [
        "1h",
        "1h",
        "1h",
    ]

    now_holder["ms"] += 60_000
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert [kwargs["timeframe"] for _, kwargs in bot.cm.fetch_calls] == [
        "1h",
        "1h",
        "1h",
        "1h",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("due", ["prefix", "tail", "both"])
async def test_forager_candidate_refresh_defers_only_unchanged_tail_work(monkeypatch, due):
    import passivbot as pb_mod

    now_holder = {"ms": 48 * 60 * 60_000}
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_holder["ms"])
    symbol = "EMPTY-H1/USDT:USDT"

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.fetch_calls = []

        def get_completed_candle_health(self, _symbol, windows, now_ms=None):
            timeframe = next(iter(windows))
            required = int(windows[timeframe])
            if timeframe == "1m":
                return {
                    "timeframes": {
                        timeframe: {
                            "coverage_ok": True,
                            "loaded_rows": required,
                            "last_cached_ts": now_ms - 60_000,
                            "last_cached_age_ms": 0,
                            "missing_candles": 0,
                            "missing_spans": [],
                            "tail_gap_candles": 0,
                            "open_tail_gap": False,
                        }
                    }
                }
            start_ts = now_ms - required * 60 * 60_000
            hour = 60 * 60_000
            latest = (now_ms // hour - 1) * hour
            prefix = (start_ts, start_ts + 4 * hour)
            tail = (latest, latest)
            gaps = [prefix] if due == "prefix" else [prefix, tail]
            refreshable = [tail] if due == "tail" else gaps
            last_cached_ts = latest if due == "prefix" else latest - hour
            return {
                "timeframes": {
                    timeframe: {
                        "coverage_ok": False,
                        "loaded_rows": required - 5,
                        "start_ts": start_ts,
                        "last_cached_ts": last_cached_ts,
                        "last_cached_age_ms": latest - last_cached_ts,
                        "missing_candles": 5 + int(due != "prefix"),
                        "missing_spans": gaps,
                        "refreshable_missing_spans": refreshable,
                        "tail_gap_candles": int(due != "prefix"),
                        "open_tail_gap": due != "prefix",
                    }
                }
            }

        async def get_candles(self, symbol, **kwargs):
            self.fetch_calls.append((symbol, kwargs))
            return [] if len(self.fetch_calls) == 1 else [object()]

    class FakeBot:
        config = {
            "bot": {"long": {"enabled": True}, "portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 4}},
        }
        approved_coins_minus_ignored_coins = {"long": {symbol}, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key == "log_range_ema_span_1h_candles":
                return 10.0
            if key == "entry_log_range_1h_slope":
                return 1.0
            if key in {
                "forager_volume_ema_span_minutes",
                "forager_log_range_ema_span_minutes",
            }:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)
    now_holder["ms"] += 60_000
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)
    now_holder["ms"] += 60_000
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert len(bot.cm.fetch_calls) == (1 if due == "tail" else 3)


@pytest.mark.asyncio
async def test_forager_candidate_refresh_success_detail_is_debug(monkeypatch, caplog):
    import logging
    import passivbot as pb_mod

    now_holder = {"now": 10_000_000}
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_holder["now"])
    symbols = {"A/USDT:USDT", "B/USDT:USDT"}

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_last_final_ts(self, symbol):
            return now_holder["now"] - 60 * 60_000

        def get_last_refresh_ms(self, symbol):
            return now_holder["now"] - 60 * 60_000

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            now_holder["now"] += 16_000
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 8,
                    "max_forager_candle_refresh_seconds": 45,
                }
            }
        }
        approved_coins_minus_ignored_coins = {"long": symbols, "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key in {
                "forager_volume_ema_span_minutes",
                "forager_log_range_ema_span_minutes",
            }:
                return 10.0
            return 0.0

        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    with caplog.at_level(logging.DEBUG):
        await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert len(bot.cm.calls) == 2
    completion_records = [
        record
        for record in caplog.records
        if "forager refresh complete" in record.message
    ]
    assert len(completion_records) == 1
    assert completion_records[0].levelno == logging.DEBUG
    assert completion_records[0].message == (
        "[candle] forager refresh complete refreshed=2 elapsed=32s"
    )


@pytest.mark.asyncio
async def test_forager_candidate_refresh_skips_only_urgent_symbols(monkeypatch):
    import passivbot as pb_mod

    now_ms = 10_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []
            self.last_final = {
                "POS/USDT:USDT": now_ms - 30 * 60_000,
                "NORMAL/USDT:USDT": now_ms - 30 * 60_000,
                "GRACE/USDT:USDT": now_ms - 30 * 60_000,
                "STALE/USDT:USDT": now_ms - 20 * 60_000,
            }

        def get_last_final_ts(self, symbol):
            return int(self.last_final.get(symbol, 0))

        def get_last_refresh_ms(self, symbol):
            return int(self.last_final.get(symbol, 0))

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 8}},
        }
        approved_coins_minus_ignored_coins = {
            "long": {
                "POS/USDT:USDT",
                "NORMAL/USDT:USDT",
                "GRACE/USDT:USDT",
                "STALE/USDT:USDT",
            },
            "short": set(),
        }
        active_symbols = [
            "POS/USDT:USDT",
            "NORMAL/USDT:USDT",
            "GRACE/USDT:USDT",
            "STALE/USDT:USDT",
        ]
        PB_modes = {
            "long": {
                "NORMAL/USDT:USDT": "normal",
                "GRACE/USDT:USDT": "graceful_stop",
                "STALE/USDT:USDT": "graceful_stop",
            },
            "short": {},
        }
        positions = {"POS/USDT:USDT": {"long": {"size": 1.0}, "short": {"size": 0.0}}}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "forager_volume_ema_span_minutes":
                return 10.0
            if key == "forager_log_range_ema_span_minutes":
                return 10.0
            return 0.0

        _urgent_active_candle_symbols = pb_mod.Passivbot._urgent_active_candle_symbols
        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert [symbol for symbol, _kwargs in bot.cm.calls] == [
        "GRACE/USDT:USDT",
        "STALE/USDT:USDT",
    ]


@pytest.mark.asyncio
async def test_forager_candidate_refresh_caps_accumulated_budget(monkeypatch):
    import passivbot as pb_mod

    now_ms = 10_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    symbols = [f"S{i}/USDT:USDT" for i in range(21)]

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_last_final_ts(self, symbol):
            return now_ms - 60 * 60_000

        def get_last_refresh_ms(self, symbol):
            return now_ms - 60 * 60_000

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 30}},
        }
        approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 4 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 4 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "forager_volume_ema_span_minutes":
                return 10.0
            if key == "forager_log_range_ema_span_minutes":
                return 10.0
            return 0.0

        _urgent_active_candle_symbols = pb_mod.Passivbot._urgent_active_candle_symbols
        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert len(bot.cm.calls) == 8


@pytest.mark.asyncio
async def test_forager_candidate_refresh_yields_after_wall_time_cap(
    monkeypatch, caplog
):
    import passivbot as pb_mod

    now_holder = {"now": 10_000_000}
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_holder["now"])
    symbols = [f"S{i}/USDT:USDT" for i in range(21)]

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_last_final_ts(self, symbol):
            return now_holder["now"] - 60 * 60_000

        def get_last_refresh_ms(self, symbol):
            return now_holder["now"] - 60 * 60_000

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            now_holder["now"] += 31_000
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 30,
                    "max_forager_candle_refresh_seconds": 45,
                }
            }
        }
        approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 4 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 4 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _forager_refresh_budget(self, *args, **kwargs):
            self.budget_calls = getattr(self, "budget_calls", [])
            self.budget_calls.append(dict(kwargs))
            return pb_mod.Passivbot._forager_refresh_budget(self, *args, **kwargs)

        def bp(self, pside, key, symbol):
            if key == "forager_volume_ema_span_minutes":
                return 10.0
            if key == "forager_log_range_ema_span_minutes":
                return 10.0
            return 0.0

        _urgent_active_candle_symbols = pb_mod.Passivbot._urgent_active_candle_symbols
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    with caplog.at_level("INFO"):
        await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert len(bot.cm.calls) == 2
    assert [
        call.get("max_cycle_budget")
        for call in bot.budget_calls
        if call.get("consume", True)
    ] == [1, 1]
    assert "forager refresh paused by wall-time cap" in caplog.text


@pytest.mark.asyncio
async def test_forager_candidate_refresh_shares_wall_time_across_surfaces(
    monkeypatch,
    caplog,
):
    import passivbot as pb_mod

    now_ms = 10_000_000
    symbols = ["A_SLOW/USDT:USDT", "B_FAST/USDT:USDT"]
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    monkeypatch.setattr(
        pb_mod,
        "compute_live_warmup_windows",
        lambda *args, **kwargs: (
            {symbol: 10 for symbol in symbols},
            {symbol: 0 for symbol in symbols},
            {symbol: True for symbol in symbols},
        ),
    )
    monkeypatch.setattr(
        pb_mod.Passivbot, "_urgent_active_candle_symbols", lambda _bot: []
    )
    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_candidate_candle_surface_health",
        lambda _bot, *args, **kwargs: {
            "age_ms": 60_000,
            "coverage_ok": False,
            "no_basis": True,
        },
    )

    timeout_calls = []

    async def fake_wait(tasks, *, timeout):
        timeout_calls.append(float(timeout))
        task = next(iter(tasks))
        if len(timeout_calls) == 1:
            return set(), {task}
        await task
        return {task}, set()

    monkeypatch.setattr(pb_mod.asyncio, "wait", fake_wait)

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_candles(self, symbol, **kwargs):
            self.calls.append(symbol)

            async def completed_fetch():
                return []

            return completed_fetch()

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 8,
                    "max_forager_candle_refresh_seconds": 0.1,
                }
            }
        }
        approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
        stop_signal_received = False
        _shutdown_in_progress = False
        start_time_ms = now_ms

        def __init__(self):
            self.cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 0

        def bp(self, *args, **kwargs):
            return 0.0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _forager_refresh_budget(self, *args, **kwargs):
            return 2

        def _forager_target_staleness_ms(self, *args, **kwargs):
            return 0

        _shutdown_requested = pb_mod.Passivbot._shutdown_requested

    bot = FakeBot()
    with caplog.at_level(logging.DEBUG):
        await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert bot.cm.calls == symbols
    assert timeout_calls == pytest.approx([0.05, 0.1])
    assert "forager surface yielded after its fair time share" in caplog.text
    assert not any(
        record.levelno >= logging.WARNING
        and "A_SLOW" in record.message
        for record in caplog.records
    )
    assert (
        bot._forager_surface_failure_retry_after_ms[(symbols[0], "1m")]
        == now_ms + pb_mod._FORAGER_TRANSIENT_FAILURE_RETRY_MS
    )


@pytest.mark.asyncio
async def test_forager_candidate_refresh_cancels_child_fetch_with_parent(
    monkeypatch,
):
    import passivbot as pb_mod

    now_ms = 10_000_000
    symbol = "SLOW/USDT:USDT"
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    monkeypatch.setattr(
        pb_mod,
        "compute_live_warmup_windows",
        lambda *args, **kwargs: ({symbol: 10}, {symbol: 0}, {symbol: True}),
    )
    monkeypatch.setattr(
        pb_mod.Passivbot, "_urgent_active_candle_symbols", lambda _bot: []
    )
    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_candidate_candle_surface_health",
        lambda _bot, *args, **kwargs: {
            "age_ms": 60_000,
            "coverage_ok": False,
            "no_basis": True,
        },
    )

    spawned_tasks = []

    async def cancelled_wait(tasks, *, timeout):
        del timeout
        spawned_tasks.extend(tasks)
        raise asyncio.CancelledError

    monkeypatch.setattr(pb_mod.asyncio, "wait", cancelled_wait)

    class FakeCM:
        default_window_candles = 120

        def get_candles(self, symbol, **kwargs):
            del symbol, kwargs

            async def blocked_fetch():
                await asyncio.Event().wait()

            return blocked_fetch()

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 1,
                    "max_forager_candle_refresh_seconds": 1.0,
                }
            }
        }
        approved_coins_minus_ignored_coins = {"long": {symbol}, "short": set()}
        stop_signal_received = False
        _shutdown_in_progress = False
        start_time_ms = now_ms
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 0

        def bp(self, *args, **kwargs):
            return 0.0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _forager_refresh_budget(self, *args, **kwargs):
            return 1

        def _forager_target_staleness_ms(self, *args, **kwargs):
            return 0

        _shutdown_requested = pb_mod.Passivbot._shutdown_requested

    with pytest.raises(asyncio.CancelledError):
        await pb_mod.Passivbot._refresh_forager_candidate_candles(FakeBot())

    assert len(spawned_tasks) == 1
    assert spawned_tasks[0].done()
    assert spawned_tasks[0].cancelled()


@pytest.mark.asyncio
async def test_forager_candidate_refresh_sleep_respects_wall_time_cap(monkeypatch):
    import passivbot as pb_mod

    now_holder = {"now": 10_000_000}
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_holder["now"])
    symbols = [f"S{i}/USDT:USDT" for i in range(21)]
    sleep_calls = []

    async def fake_sleep(_bot, sleep_s, *, stage=""):
        sleep_calls.append((float(sleep_s), stage))
        now_holder["now"] += int(float(sleep_s) * 1000)

    monkeypatch.setattr(pb_mod.Passivbot, "_sleep_unless_shutdown", fake_sleep)

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_last_final_ts(self, symbol):
            return now_holder["now"] - 60 * 60_000

        def get_last_refresh_ms(self, symbol):
            return now_holder["now"] - 60 * 60_000

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            now_holder["now"] += 10_000
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 30,
                    "max_forager_candle_refresh_seconds": 15,
                }
            }
        }
        approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 4 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 4 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 10.0

        def bp(self, pside, key, symbol):
            if key == "forager_volume_ema_span_minutes":
                return 10.0
            if key == "forager_log_range_ema_span_minutes":
                return 10.0
            return 0.0

        _urgent_active_candle_symbols = pb_mod.Passivbot._urgent_active_candle_symbols
        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert len(bot.cm.calls) == 1
    assert sleep_calls == [(5.0, "forager_candidate_candle_refresh")]


@pytest.mark.asyncio
async def test_forager_candidate_refresh_skips_latest_final_candles(monkeypatch):
    import passivbot as pb_mod

    now_ms = 10_000_000
    latest_final = (now_ms // 60_000) * 60_000 - 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_last_final_ts(self, symbol):
            return latest_final

        def get_last_refresh_ms(self, symbol):
            return now_ms - 120_000

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 30}},
        }
        approved_coins_minus_ignored_coins = {
            "long": {"FRESH/USDT:USDT"},
            "short": set(),
        }
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "forager_volume_ema_span_minutes":
                return 10.0
            if key == "forager_log_range_ema_span_minutes":
                return 10.0
            return 0.0

        _urgent_active_candle_symbols = pb_mod.Passivbot._urgent_active_candle_symbols
        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert bot.cm.calls == []


@pytest.mark.asyncio
async def test_forager_candidate_refresh_skips_non_refreshable_sparse_gap(monkeypatch):
    import passivbot as pb_mod

    now_ms = 10_000_000
    latest_final = (now_ms // 60_000) * 60_000 - 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        default_window_candles = 120

        def __init__(self):
            self.calls = []

        def get_completed_candle_health(self, _symbol, windows, *, now_ms=None):
            required = int(windows["1m"])
            return {
                "timeframes": {
                    "1m": {
                        "coverage_ok": False,
                        "refresh_needed": False,
                        "loaded_rows": required - 2,
                        "last_cached_ts": latest_final,
                        "last_cached_age_ms": 0,
                        "missing_candles": 2,
                        "verified_no_trade_missing_candles": 2,
                        "refreshable_missing_candles": 0,
                        "tail_gap_candles": 0,
                        "missing_spans": [(latest_final - 180_000, latest_final - 120_000)],
                    }
                }
            }

        async def get_candles(self, symbol, **kwargs):
            self.calls.append((symbol, kwargs))
            return []

    class FakeBot:
        config = {
            "bot": {"portfolio": {"warmup": {"max_minutes": None}}},
            "live": {"candles": {"max_ohlcv_fetches_per_minute": 30}},
        }
        approved_coins_minus_ignored_coins = {
            "long": {"SPARSE/USDT:USDT"},
            "short": set(),
        }
        active_symbols = []
        positions = {}
        open_orders = {}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False
        start_time_ms = 0
        cm = FakeCM()

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 1 if pside == "long" else 0

        def get_current_n_positions(self, _pside):
            return 0

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, _pside, key, _symbol):
            if key in {
                "forager_volume_ema_span_minutes",
                "forager_log_range_ema_span_minutes",
            }:
                return 10.0
            return 0.0

        _urgent_active_candle_symbols = pb_mod.Passivbot._urgent_active_candle_symbols
        _forager_refresh_budget = pb_mod.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb_mod.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._refresh_forager_candidate_candles(bot)

    assert bot.cm.calls == []


def test_completed_candle_freshness_allows_bounded_active_tail_gap(monkeypatch, caplog):
    import logging
    import passivbot as pb_mod

    now_ms = 10 * 60_000
    latest_expected = 9 * 60_000
    last_cached = 6 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        def get_completed_candle_health(self, symbol, windows, *, now_ms=None):
            assert windows == {"1m": 1}
            return {
                "ok": False,
                "timeframes": {
                    "1m": {
                        "timeframe": "1m",
                        "coverage_ok": False,
                        "latest_expected_ts": latest_expected,
                        "last_cached_ts": last_cached,
                        "missing_candles": 3,
                        "missing_spans": [(last_cached + 60_000, latest_expected)],
                        "open_tail_gap": True,
                        "tail_gap_candles": 3,
                        "tail_gap_age_ms": latest_expected - last_cached,
                    }
                },
            }

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = {"live": {"candles": {"max_active_candle_tail_gap_minutes": 10}}}
    bot.cm = FakeCM()

    with caplog.at_level(logging.INFO):
        signature, missing = pb_mod.Passivbot._completed_candle_freshness_signature(
            bot, ["TAIL/USDT:USDT"], now_ms=now_ms
        )

    assert missing == []
    assert signature == (
        (
            "TAIL/USDT:USDT",
            latest_expected,
            "tail_gap_fallback",
            last_cached,
            latest_expected - last_cached,
        ),
    )
    assert any(
        "active tail gap EMA projection" in record.message
        and record.levelno == logging.INFO
        for record in caplog.records
    )


def test_completed_candle_health_failure_payload_is_bounded_and_keeps_other_symbols(caplog):
    import passivbot as pb_mod

    secret = "token=candle-health-secret\nTraceback (most recent call last)"

    class FakeCM:
        def get_completed_candle_health(self, symbol, windows, *, now_ms=None):
            assert windows == {"1m": 1}
            if symbol == "BAD/USDT:USDT":
                raise RuntimeError(secret)
            return {
                "ok": True,
                "timeframes": {
                    "1m": {"coverage_ok": True, "latest_expected_ts": 120_000}
                },
            }

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.cm = FakeCM()

    with caplog.at_level(logging.DEBUG):
        signature, missing = pb_mod.Passivbot._completed_candle_freshness_signature(
            bot, ["BAD/USDT:USDT", "GOOD/USDT:USDT"], now_ms=180_000
        )

    assert signature == (("GOOD/USDT:USDT", 120_000),)
    assert missing == [
        {
            "symbol": "BAD/USDT:USDT",
            "reason": "candle_health_failed",
            "error_type": "RuntimeError",
        }
    ]
    rendered = "\n".join(record.getMessage() for record in caplog.records)
    assert secret not in rendered
    assert "Traceback" not in rendered


def test_completed_candle_tail_gap_fallback_log_failure_is_bounded(caplog):
    import passivbot as pb_mod

    secret = "password=tail-gap-secret\nTraceback (most recent call last)"

    class FailingSignatures:
        def __iter__(self):
            raise RuntimeError(secret)

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)

    with caplog.at_level(logging.DEBUG):
        pb_mod.Passivbot._log_completed_candle_tail_gap_fallbacks(bot, FailingSignatures())

    records = [
        record
        for record in caplog.records
        if "active tail-gap fallback log failed" in record.message
    ]
    assert len(records) == 1
    assert records[0].getMessage().endswith("error_type=RuntimeError")
    assert secret not in records[0].getMessage()
    assert "Traceback" not in records[0].getMessage()


def test_completed_candle_tail_gap_fallback_repeats_at_debug(monkeypatch, caplog):
    import passivbot as pb_mod

    now_ms = 10 * 60_000
    current_now = {"ms": now_ms}
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: current_now["ms"])

    class FakeCM:
        def get_completed_candle_health(self, symbol, windows, *, now_ms=None):
            latest_expected = int(now_ms) - 60_000
            last_cached = latest_expected - 60_000
            return {
                "ok": False,
                "timeframes": {
                    "1m": {
                        "timeframe": "1m",
                        "coverage_ok": False,
                        "latest_expected_ts": latest_expected,
                        "last_cached_ts": last_cached,
                        "missing_candles": 1,
                        "missing_spans": [(last_cached + 60_000, latest_expected)],
                        "open_tail_gap": True,
                        "tail_gap_candles": 1,
                        "tail_gap_age_ms": latest_expected - last_cached,
                    }
                },
            }

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = {"live": {"candles": {"max_active_candle_tail_gap_minutes": 10}}}
    bot.cm = FakeCM()

    with caplog.at_level(logging.DEBUG):
        pb_mod.Passivbot._completed_candle_freshness_signature(
            bot, ["TAIL/USDT:USDT"], now_ms=current_now["ms"]
        )
        current_now["ms"] += 60_000
        pb_mod.Passivbot._completed_candle_freshness_signature(
            bot, ["TAIL/USDT:USDT"], now_ms=current_now["ms"]
        )

    records = [r for r in caplog.records if "active tail gap EMA projection" in r.message]
    assert [r.levelno for r in records] == [logging.DEBUG, logging.DEBUG]


def test_completed_candle_tail_gap_fallback_warns_near_cap(monkeypatch, caplog):
    import logging
    import passivbot as pb_mod

    now_ms = 10 * 60_000
    latest_expected = 9 * 60_000
    last_cached = 1 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        def get_completed_candle_health(self, symbol, windows, *, now_ms=None):
            return {
                "ok": False,
                "timeframes": {
                    "1m": {
                        "timeframe": "1m",
                        "coverage_ok": False,
                        "latest_expected_ts": latest_expected,
                        "last_cached_ts": last_cached,
                        "missing_candles": 8,
                        "missing_spans": [(last_cached + 60_000, latest_expected)],
                        "open_tail_gap": True,
                        "tail_gap_candles": 8,
                        "tail_gap_age_ms": latest_expected - last_cached,
                    }
                },
            }

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = {"live": {"candles": {"max_active_candle_tail_gap_minutes": 10}}}
    bot.cm = FakeCM()

    with caplog.at_level(logging.WARNING):
        signature, missing = pb_mod.Passivbot._completed_candle_freshness_signature(
            bot, ["TAIL/USDT:USDT"], now_ms=now_ms
        )

    assert missing == []
    assert signature[0][2] == "tail_gap_fallback"
    assert any(
        "active tail gap EMA projection" in record.message
        and record.levelno == logging.WARNING
        for record in caplog.records
    )


def test_completed_candle_freshness_allows_real_cm_bounded_active_tail_gap(
    monkeypatch, tmp_path
):
    import numpy as np
    import passivbot as pb_mod
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager

    now_ms = 10 * 60_000
    latest_expected = 9 * 60_000
    last_cached = 6 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    cm = CandlestickManager(
        exchange=None,
        exchange_name="testex",
        cache_dir=str(tmp_path / "caches"),
    )
    cm._persist_batch(
        "TAIL/USDT:USDT",
        np.array([(last_cached, 100.0, 100.0, 100.0, 100.0, 1.0)], dtype=CANDLE_DTYPE),
        timeframe="1m",
        merge_cache=True,
        last_refresh_ms=now_ms,
    )

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = {"live": {"candles": {"max_active_candle_tail_gap_minutes": 10}}}
    bot.cm = cm

    signature, missing = pb_mod.Passivbot._completed_candle_freshness_signature(
        bot, ["TAIL/USDT:USDT"], now_ms=now_ms
    )

    assert missing == []
    assert signature == (
        (
            "TAIL/USDT:USDT",
            latest_expected,
            "tail_gap_fallback",
            last_cached,
            latest_expected - last_cached,
        ),
    )


def test_completed_candle_freshness_blocks_excessive_active_tail_gap(monkeypatch):
    import passivbot as pb_mod

    now_ms = 20 * 60_000
    latest_expected = 19 * 60_000
    last_cached = 8 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        def get_completed_candle_health(self, symbol, windows, *, now_ms=None):
            assert windows == {"1m": 1}
            return {
                "ok": False,
                "timeframes": {
                    "1m": {
                        "timeframe": "1m",
                        "coverage_ok": False,
                        "latest_expected_ts": latest_expected,
                        "last_cached_ts": last_cached,
                        "missing_candles": 11,
                        "missing_spans": [(last_cached + 60_000, latest_expected)],
                        "open_tail_gap": True,
                        "tail_gap_candles": 11,
                        "tail_gap_age_ms": latest_expected - last_cached,
                    }
                },
            }

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = {"live": {"candles": {"max_active_candle_tail_gap_minutes": 10}}}
    bot.cm = FakeCM()

    signature, missing = pb_mod.Passivbot._completed_candle_freshness_signature(
        bot, ["TAIL/USDT:USDT"], now_ms=now_ms
    )

    assert signature == ()
    assert missing[0]["reason"] == "active_candle_tail_gap_exceeded"
    assert missing[0]["tail_gap_age_ms"] == latest_expected - last_cached


def test_completed_candle_freshness_blocks_bounded_gap_plus_tail(monkeypatch):
    import passivbot as pb_mod

    now_ms = 10 * 60_000
    latest_expected = 9 * 60_000
    last_cached = 6 * 60_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    class FakeCM:
        def get_completed_candle_health(self, symbol, windows, *, now_ms=None):
            assert windows == {"1m": 1}
            return {
                "ok": False,
                "timeframes": {
                    "1m": {
                        "timeframe": "1m",
                        "coverage_ok": False,
                        "latest_expected_ts": latest_expected,
                        "last_cached_ts": last_cached,
                        "missing_candles": 4,
                        "missing_spans": [
                            (2 * 60_000, 2 * 60_000),
                            (last_cached + 60_000, latest_expected),
                        ],
                        "open_tail_gap": True,
                        "tail_gap_candles": 3,
                        "tail_gap_age_ms": latest_expected - last_cached,
                    }
                },
            }

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = {"live": {"candles": {"max_active_candle_tail_gap_minutes": 10}}}
    bot.cm = FakeCM()

    signature, missing = pb_mod.Passivbot._completed_candle_freshness_signature(
        bot, ["TAIL/USDT:USDT"], now_ms=now_ms
    )

    assert signature == ()
    assert missing[0]["reason"] == "missing_latest_completed_1m"


@pytest.mark.asyncio
async def test_projected_open_tail_ema_metrics_are_read_only(tmp_path, monkeypatch):
    import math
    import numpy as np
    from candlestick_manager import (
        CANDLE_DTYPE,
        GAP_REASON_FETCH_FAILED,
        CandlestickManager,
        ONE_MIN_MS,
    )

    cm = CandlestickManager(exchange=None, exchange_name="testex", cache_dir=str(tmp_path / "caches"))
    symbol = "TAIL/USDT:USDT"
    last_cached = 60 * ONE_MIN_MS
    latest_expected = last_cached + 3 * ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (latest_expected + ONE_MIN_MS) / 1000.0)
    seed = np.array(
        [(last_cached, 100.0, 101.0, 99.0, 100.0, 2.0)],
        dtype=CANDLE_DTYPE,
    )
    cm._cache[symbol] = seed.copy()
    cm._add_known_gap(
        symbol,
        last_cached + ONE_MIN_MS,
        latest_expected,
        reason=GAP_REASON_FETCH_FAILED,
    )
    cm._ema_cache[symbol] = {("sentinel", 1.0, str(ONE_MIN_MS)): (123.0, last_cached, last_cached)}
    get_candles_calls = {"count": 0}
    original_get_candles = cm.get_candles

    async def counted_get_candles(*args, **kwargs):
        get_candles_calls["count"] += 1
        return await original_get_candles(*args, **kwargs)

    monkeypatch.setattr(cm, "get_candles", counted_get_candles)

    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [4.0], "qv": [4.0], "log_range": [4.0]},
        latest_expected_ts=latest_expected,
        last_cached_ts=last_cached,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    cached_projection = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [4.0], "qv": [4.0], "log_range": [4.0]},
        latest_expected_ts=latest_expected,
        last_cached_ts=last_cached,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    cached_projection["close"][4.0] = -1.0

    projected_rows = np.array(
        [
            (last_cached, 100.0, 101.0, 99.0, 100.0, 2.0),
            (last_cached + ONE_MIN_MS, 100.0, 100.0, 100.0, 100.0, 0.0),
            (last_cached + 2 * ONE_MIN_MS, 100.0, 100.0, 100.0, 100.0, 0.0),
            (latest_expected, 100.0, 100.0, 100.0, 100.0, 0.0),
        ],
        dtype=CANDLE_DTYPE,
    )
    assert projected["close"][4.0] == pytest.approx(100.0)
    assert projected["qv"][4.0] == pytest.approx(
        cm._ema(cm._ema_metric_series("qv", projected_rows), 4.0)
    )
    assert projected["log_range"][4.0] == pytest.approx(
        cm._ema(cm._ema_metric_series("log_range", projected_rows), 4.0)
    )
    assert np.array_equal(cm._cache[symbol], seed)
    assert cm._synthetic_timestamps.get(symbol, set()) == set()
    assert cm._ema_cache[symbol] == {
        ("sentinel", 1.0, str(ONE_MIN_MS)): (123.0, last_cached, last_cached)
    }
    assert math.isfinite(projected["qv"][4.0])
    assert get_candles_calls["count"] == 1
    assert projected["close"][4.0] == pytest.approx(100.0)
    assert cm._get_known_gaps(symbol) == [
        (last_cached + ONE_MIN_MS, latest_expected)
    ]


@pytest.mark.asyncio
async def test_projected_open_tail_ema_allows_ten_minute_known_gap(tmp_path, monkeypatch):
    import math
    import numpy as np
    from candlestick_manager import (
        CANDLE_DTYPE,
        GAP_REASON_FETCH_FAILED,
        CandlestickManager,
        ONE_MIN_MS,
    )

    cm = CandlestickManager(exchange=None, exchange_name="testex", cache_dir=str(tmp_path / "caches"))
    symbol = "TENMIN/USDT:USDT"
    last_cached = 60 * ONE_MIN_MS
    latest_expected = last_cached + 10 * ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (latest_expected + ONE_MIN_MS) / 1000.0)
    seed = np.array(
        [(last_cached, 100.0, 101.0, 99.0, 100.0, 2.0)],
        dtype=CANDLE_DTYPE,
    )
    cm._cache[symbol] = seed.copy()
    cm._add_known_gap(
        symbol,
        last_cached + ONE_MIN_MS,
        latest_expected,
        reason=GAP_REASON_FETCH_FAILED,
    )

    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [4.0], "qv": [4.0], "log_range": [4.0]},
        latest_expected_ts=latest_expected,
        last_cached_ts=last_cached,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )

    assert projected["close"][4.0] == pytest.approx(100.0)
    assert projected["qv"][4.0] == pytest.approx(0.0)
    assert projected["log_range"][4.0] == pytest.approx(0.0)
    assert all(
        math.isfinite(projected[metric][4.0])
        for metric in ("close", "qv", "log_range")
    )
    assert np.array_equal(cm._cache[symbol], seed)
    assert cm._synthetic_timestamps.get(symbol, set()) == set()


@pytest.mark.asyncio
async def test_projected_open_tail_ema_allows_bounded_internal_unknown_gap(
    tmp_path, monkeypatch
):
    import math
    import numpy as np
    from candlestick_manager import (
        CANDLE_DTYPE,
        GAP_REASON_FETCH_FAILED,
        CandlestickManager,
        ONE_MIN_MS,
    )

    cm = CandlestickManager(
        exchange=None,
        exchange_name="kucoinfutures",
        cache_dir=str(tmp_path / "caches"),
    )
    symbol = "SPARSETAIL/USDT:USDT"
    t1 = ONE_MIN_MS
    t2 = 2 * ONE_MIN_MS
    t3 = 3 * ONE_MIN_MS
    latest_expected = 5 * ONE_MIN_MS
    monkeypatch.setattr(
        "time.time", lambda: (latest_expected + ONE_MIN_MS) / 1000.0
    )
    cm._cache[symbol] = np.array(
        [
            (t1, 100.0, 100.0, 100.0, 100.0, 1.0),
            (t3, 110.0, 110.0, 110.0, 110.0, 1.0),
        ],
        dtype=CANDLE_DTYPE,
    )
    cm._add_known_gap(
        symbol,
        t2,
        t2,
        reason=GAP_REASON_FETCH_FAILED,
    )
    cm._add_known_gap(
        symbol,
        t3 + ONE_MIN_MS,
        latest_expected,
        reason=GAP_REASON_FETCH_FAILED,
    )

    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [5.0], "qv": [5.0], "log_range": [5.0]},
        latest_expected_ts=latest_expected,
        last_cached_ts=t3,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )

    assert all(
        math.isfinite(projected[metric][5.0])
        for metric in ("close", "qv", "log_range")
    )
    assert list(cm._cache[symbol]["ts"]) == [t1, t3]
    assert cm._synthetic_timestamps[symbol] == {t2}


@pytest.mark.asyncio
async def test_projected_open_tail_ema_rejects_missing_authoritative_anchor(
    tmp_path, monkeypatch
):
    import numpy as np
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    cm = CandlestickManager(exchange=None, exchange_name="testex", cache_dir=str(tmp_path / "caches"))
    symbol = "NOANCHOR/USDT:USDT"
    newest = 59 * ONE_MIN_MS
    last_cached = newest + ONE_MIN_MS
    latest_expected = last_cached + ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (latest_expected + ONE_MIN_MS) / 1000.0)
    cm._cache[symbol] = np.array(
        [(newest, 100.0, 100.0, 100.0, 100.0, 1.0)],
        dtype=CANDLE_DTYPE,
    )

    with pytest.raises(RuntimeError, match="authoritative tail anchor missing"):
        await cm.get_projected_open_tail_ema_metrics(
            symbol,
            {"close": [4.0]},
            latest_expected_ts=latest_expected,
            last_cached_ts=last_cached,
            max_tail_gap_ms=10 * ONE_MIN_MS,
        )


@pytest.mark.asyncio
async def test_projected_open_tail_known_gap_is_replaced_by_late_real_candles(
    tmp_path, monkeypatch
):
    import numpy as np
    from candlestick_manager import (
        CANDLE_DTYPE,
        GAP_REASON_FETCH_FAILED,
        CandlestickManager,
        ONE_MIN_MS,
    )

    cm = CandlestickManager(exchange=None, exchange_name="testex", cache_dir=str(tmp_path / "caches"))
    symbol = "LATEKNOWN/USDT:USDT"
    t58 = 58 * ONE_MIN_MS
    t59 = 59 * ONE_MIN_MS
    t60 = 60 * ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (t60 + ONE_MIN_MS) / 1000.0)
    cm._cache[symbol] = np.array(
        [(t58, 100.0, 100.0, 100.0, 100.0, 1.0)],
        dtype=CANDLE_DTYPE,
    )
    cm._add_known_gap(
        symbol,
        t59,
        t60,
        reason=GAP_REASON_FETCH_FAILED,
    )

    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [3.0]},
        latest_expected_ts=t60,
        last_cached_ts=t58,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    assert projected["close"][3.0] == pytest.approx(100.0)
    assert symbol in cm._projected_open_tail_ema_cache

    real_late = np.array(
        [
            (t59, 110.0, 111.0, 109.0, 110.0, 3.0),
            (t60, 120.0, 121.0, 119.0, 120.0, 4.0),
        ],
        dtype=CANDLE_DTYPE,
    )
    cm._persist_batch(
        symbol,
        real_late,
        timeframe="1m",
        merge_cache=True,
        last_refresh_ms=t60,
    )

    assert cm._get_known_gaps(symbol) == []
    assert symbol not in cm._projected_open_tail_ema_cache
    actual = await cm.get_latest_ema_close(
        symbol,
        3.0,
        allow_remote_fetch=False,
    )
    expected_rows = np.array(
        [
            (t58, 100.0, 100.0, 100.0, 100.0, 1.0),
            (t59, 110.0, 111.0, 109.0, 110.0, 3.0),
            (t60, 120.0, 121.0, 119.0, 120.0, 4.0),
        ],
        dtype=CANDLE_DTYPE,
    )
    assert actual == pytest.approx(cm._ema(expected_rows["c"].astype(float), 3.0))
    assert actual != pytest.approx(projected["close"][3.0])


@pytest.mark.asyncio
async def test_projected_open_tail_cache_survives_metadata_only_candle_refresh(
    tmp_path, monkeypatch
):
    import numpy as np
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    cm = CandlestickManager(
        exchange=None,
        exchange_name="testex",
        cache_dir=str(tmp_path / "caches"),
    )
    symbol = "UNCHANGED/USDT:USDT"
    t58 = 58 * ONE_MIN_MS
    t59 = 59 * ONE_MIN_MS
    t60 = 60 * ONE_MIN_MS
    real = np.array(
        [
            (t58, 100.0, 101.0, 99.0, 100.0, 1.0),
            (t59, 101.0, 102.0, 100.0, 101.0, 2.0),
        ],
        dtype=CANDLE_DTYPE,
    )
    monkeypatch.setattr("time.time", lambda: (t60 + ONE_MIN_MS) / 1000.0)
    cm._cache[symbol] = real.copy()

    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [3.0]},
        latest_expected_ts=t60,
        last_cached_ts=t59,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    cache_before = dict(cm._projected_open_tail_ema_cache[symbol])

    cm._persist_batch(
        symbol,
        real[-1:],
        timeframe="1m",
        merge_cache=True,
        last_refresh_ms=t60,
    )

    assert cm._projected_open_tail_ema_cache[symbol] == cache_before
    again = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [3.0]},
        latest_expected_ts=t60,
        last_cached_ts=t59,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    assert again == projected


@pytest.mark.asyncio
async def test_projected_open_tail_cache_observes_external_candle_write(
    tmp_path, monkeypatch
):
    import numpy as np
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    cache_dir = str(tmp_path / "caches")
    reader = CandlestickManager(
        exchange=None,
        exchange_name="testex",
        cache_dir=cache_dir,
    )
    writer = CandlestickManager(
        exchange=None,
        exchange_name="testex",
        cache_dir=cache_dir,
    )
    symbol = "SHARED/USDT:USDT"
    t58 = 58 * ONE_MIN_MS
    t59 = 59 * ONE_MIN_MS
    t60 = 60 * ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (t60 + ONE_MIN_MS) / 1000.0)
    initial = np.array(
        [
            (t58, 100.0, 101.0, 99.0, 100.0, 1.0),
            (t59, 101.0, 102.0, 100.0, 101.0, 2.0),
        ],
        dtype=CANDLE_DTYPE,
    )
    writer._persist_batch(
        symbol,
        initial,
        timeframe="1m",
        merge_cache=True,
        last_refresh_ms=t59,
    )
    get_candles_calls = {"count": 0}
    original_get_candles = reader.get_candles

    async def counted_get_candles(*args, **kwargs):
        get_candles_calls["count"] += 1
        return await original_get_candles(*args, **kwargs)

    monkeypatch.setattr(reader, "get_candles", counted_get_candles)
    projected = await reader.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [3.0]},
        latest_expected_ts=t60,
        last_cached_ts=t59,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )

    late = np.array(
        [(t60, 120.0, 121.0, 119.0, 120.0, 4.0)],
        dtype=CANDLE_DTYPE,
    )
    writer._persist_batch(
        symbol,
        late,
        timeframe="1m",
        merge_cache=True,
        last_refresh_ms=t60,
    )
    refreshed = await reader.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [3.0]},
        latest_expected_ts=t60,
        last_cached_ts=t59,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )

    expected_rows = np.concatenate((initial, late))
    assert get_candles_calls["count"] == 2
    assert refreshed["close"][3.0] == pytest.approx(
        reader._ema(expected_rows["c"].astype(float), 3.0)
    )
    assert refreshed["close"][3.0] != pytest.approx(projected["close"][3.0])


@pytest.mark.asyncio
async def test_projected_open_tail_cache_ignores_external_metadata_only_write(
    tmp_path, monkeypatch
):
    import numpy as np
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    cache_dir = str(tmp_path / "caches")
    reader = CandlestickManager(
        exchange=None,
        exchange_name="testex",
        cache_dir=cache_dir,
    )
    writer = CandlestickManager(
        exchange=None,
        exchange_name="testex",
        cache_dir=cache_dir,
    )
    symbol = "SHAREDMETA/USDT:USDT"
    t58 = 58 * ONE_MIN_MS
    t59 = 59 * ONE_MIN_MS
    t60 = 60 * ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (t60 + ONE_MIN_MS) / 1000.0)
    initial = np.array(
        [
            (t58, 100.0, 101.0, 99.0, 100.0, 1.0),
            (t59, 101.0, 102.0, 100.0, 101.0, 2.0),
        ],
        dtype=CANDLE_DTYPE,
    )
    writer._persist_batch(
        symbol,
        initial,
        timeframe="1m",
        merge_cache=True,
        last_refresh_ms=t59,
    )
    get_candles_calls = {"count": 0}
    original_get_candles = reader.get_candles

    async def counted_get_candles(*args, **kwargs):
        get_candles_calls["count"] += 1
        return await original_get_candles(*args, **kwargs)

    monkeypatch.setattr(reader, "get_candles", counted_get_candles)
    projected = await reader.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [3.0]},
        latest_expected_ts=t60,
        last_cached_ts=t59,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )

    writer._persist_batch(
        symbol,
        initial[-1:],
        timeframe="1m",
        merge_cache=True,
        last_refresh_ms=t60,
    )
    again = await reader.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [3.0]},
        latest_expected_ts=t60,
        last_cached_ts=t59,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )

    assert again == projected
    assert get_candles_calls["count"] == 1


@pytest.mark.asyncio
async def test_projected_open_tail_ema_recomputes_when_late_real_candles_arrive(
    tmp_path, monkeypatch
):
    import numpy as np
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    cm = CandlestickManager(exchange=None, exchange_name="testex", cache_dir=str(tmp_path / "caches"))
    symbol = "LATE/USDT:USDT"
    t58 = 58 * ONE_MIN_MS
    t59 = 59 * ONE_MIN_MS
    t60 = 60 * ONE_MIN_MS
    t61 = 61 * ONE_MIN_MS

    monkeypatch.setattr("time.time", lambda: (t60 + ONE_MIN_MS) / 1000.0)
    cm._cache[symbol] = np.array([(t58, 100.0, 100.0, 100.0, 100.0, 1.0)], dtype=CANDLE_DTYPE)
    first_projection = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [4.0]},
        latest_expected_ts=t60,
        last_cached_ts=t58,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    assert first_projection["close"][4.0] == pytest.approx(100.0)
    assert cm._ema_cache.get(symbol, {}) == {}

    real_late = np.array(
        [
            (t59, 110.0, 110.0, 110.0, 110.0, 3.0),
            (t61, 120.0, 120.0, 120.0, 120.0, 4.0),
        ],
        dtype=CANDLE_DTYPE,
    )
    cm._persist_batch(symbol, real_late, timeframe="1m", merge_cache=True, last_refresh_ms=t61)
    assert symbol not in cm._projected_open_tail_ema_cache
    monkeypatch.setattr("time.time", lambda: (t61 + ONE_MIN_MS) / 1000.0)

    ema = await cm.get_latest_ema_close(symbol, 4.0, allow_remote_fetch=False)
    expected_rows = np.array(
        [
            (t58, 100.0, 100.0, 100.0, 100.0, 1.0),
            (t59, 110.0, 110.0, 110.0, 110.0, 3.0),
            (t60, 110.0, 110.0, 110.0, 110.0, 0.0),
            (t61, 120.0, 120.0, 120.0, 120.0, 4.0),
        ],
        dtype=CANDLE_DTYPE,
    )
    assert ema == pytest.approx(cm._ema(expected_rows["c"].astype(float), 4.0))
    assert ema != pytest.approx(first_projection["close"][4.0])
    assert t60 in cm._synthetic_timestamps.get(symbol, set())
    assert t59 not in cm._synthetic_timestamps.get(symbol, set())
    assert t61 not in cm._synthetic_timestamps.get(symbol, set())


@pytest.mark.asyncio
async def test_cached_forager_metrics_do_not_project_unverified_internal_gap(
    tmp_path, monkeypatch
):
    import math
    import numpy as np
    from candlestick_manager import (
        CANDLE_DTYPE,
        GAP_REASON_FETCH_FAILED,
        CandlestickManager,
        ONE_MIN_MS,
    )

    cm = CandlestickManager(
        exchange=None,
        exchange_name="testex",
        cache_dir=str(tmp_path / "caches"),
    )
    symbol = "CACHEDGAP/USDT:USDT"
    t10 = 10 * ONE_MIN_MS
    t11 = 11 * ONE_MIN_MS
    t12 = 12 * ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (t12 + ONE_MIN_MS) / 1000.0)
    cm._cache[symbol] = np.array(
        [
            (t10, 100.0, 101.0, 99.0, 100.0, 2.0),
            (t12, 102.0, 103.0, 101.0, 102.0, 3.0),
        ],
        dtype=CANDLE_DTYPE,
    )
    cm._add_known_gap(
        symbol,
        t11,
        t11,
        reason=GAP_REASON_FETCH_FAILED,
    )
    cm._ema_cache[symbol] = {
        ("qv", 3.0, str(ONE_MIN_MS)): (12345.0, t12, t12),
        ("log_range", 3.0, str(ONE_MIN_MS)): (0.01, t12, t12),
    }

    current = await cm.get_latest_ema_metrics(
        symbol,
        {"qv": 3.0, "log_range": 3.0},
        max_age_ms=ONE_MIN_MS,
    )
    assert set(current) == {"qv", "log_range"}
    assert all(math.isnan(value) for value in current.values())
    cm._ema_cache.clear()
    # Explicit strict opt-out still fails closed on unverified internal gaps.
    assert math.isnan(
        await cm.get_latest_ema_quote_volume(
            symbol,
            3.0,
            allow_remote_fetch=False,
            allow_provisional_internal_gaps=False,
        )
    )
    assert math.isnan(
        await cm.get_latest_ema_log_range(
            symbol,
            3.0,
            allow_remote_fetch=False,
            allow_provisional_internal_gaps=False,
        )
    )
    # Unified cache-only reads tolerate a bounded internal gap and skip it
    # instead of injecting synthetic zeros.
    expected_qv = cm._ema(np.asarray([200.0, np.nan, 306.0], dtype=np.float64), 3.0)
    expected_lr = cm._ema(
        np.asarray([math.log(101.0 / 99.0), np.nan, math.log(103.0 / 101.0)], dtype=np.float64),
        3.0,
    )
    assert (
        await cm.get_latest_ema_quote_volume(
            symbol,
            3.0,
            allow_remote_fetch=False,
        )
        == pytest.approx(expected_qv)
    )
    assert (
        await cm.get_latest_ema_log_range(
            symbol,
            3.0,
            allow_remote_fetch=False,
        )
        == pytest.approx(expected_lr)
    )

    cm._persist_batch(
        symbol,
        cm._cache[symbol],
        timeframe="1m",
        merge_cache=True,
        last_refresh_ms=t12,
    )
    cached = await cm.get_latest_cached_ema_metrics(
        symbol,
        {"qv": 3.0, "log_range": 3.0},
        max_staleness_ms=10 * ONE_MIN_MS,
    )
    assert cached["qv"] == pytest.approx(expected_qv)
    assert cached["log_range"] == pytest.approx(expected_lr)


@pytest.mark.asyncio
async def test_projected_open_tail_ema_seeds_when_tail_exceeds_span(tmp_path, monkeypatch):
    import numpy as np
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    cm = CandlestickManager(exchange=None, exchange_name="testex", cache_dir=str(tmp_path / "caches"))
    symbol = "SHORTSPAN/USDT:USDT"
    last_cached = 60 * ONE_MIN_MS
    latest_expected = last_cached + 3 * ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (latest_expected + ONE_MIN_MS) / 1000.0)
    seed = np.array(
        [(last_cached, 100.0, 101.0, 99.0, 100.0, 2.0)],
        dtype=CANDLE_DTYPE,
    )
    cm._cache[symbol] = seed.copy()

    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [2.0], "qv": [2.0], "log_range": [2.0]},
        latest_expected_ts=latest_expected,
        last_cached_ts=last_cached,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )

    assert projected["close"][2.0] == pytest.approx(100.0)
    # At the first usable boundary the normalized four-row bootstrap contains
    # the source row followed by three completed zero-activity preview candles.
    beta = 1.0 - 2.0 / 3.0
    source_weight = beta**3 / sum(beta**i for i in range(4))
    assert projected["qv"][2.0] == pytest.approx(200.0 * source_weight)
    assert projected["log_range"][2.0] == pytest.approx(math.log(101.0 / 99.0) * source_weight)
    assert np.array_equal(cm._cache[symbol], seed)
    assert cm._ema_cache.get(symbol, {}) == {}
    assert cm._synthetic_timestamps.get(symbol, set()) == set()


@pytest.mark.asyncio
async def test_projected_open_tail_ema_refuses_tail_beyond_threshold(tmp_path, monkeypatch):
    import numpy as np
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    cm = CandlestickManager(exchange=None, exchange_name="testex", cache_dir=str(tmp_path / "caches"))
    symbol = "STALE/USDT:USDT"
    last_cached = 10 * ONE_MIN_MS
    latest_expected = last_cached + 11 * ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (latest_expected + ONE_MIN_MS) / 1000.0)
    cm._cache[symbol] = np.array(
        [(last_cached, 100.0, 100.0, 100.0, 100.0, 1.0)],
        dtype=CANDLE_DTYPE,
    )

    with pytest.raises(ValueError, match="exceeds max_tail_gap_ms"):
        await cm.get_projected_open_tail_ema_metrics(
            symbol,
            {"close": [4.0]},
            latest_expected_ts=latest_expected,
            last_cached_ts=last_cached,
            max_tail_gap_ms=10 * ONE_MIN_MS,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("fetch_delay_s", [0.0, 0.2])
async def test_ema_bundle_prioritizes_positions_and_open_orders_before_flat_symbols(
    monkeypatch, fetch_delay_s
):
    """Held positions and open-order symbols finish remote EMA fetches before flat targets or candidates."""
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    pos_sym = "ZZZ_POS/USDT:USDT"
    oo_sym = "YYY_OO/USDT:USDT"
    selected_sym = "AAA_SELECTED/USDT:USDT"
    flat_cands = [f"FLAT_{i:02d}/USDT:USDT" for i in range(12)]
    all_symbols = sorted([pos_sym, oo_sym, selected_sym] + flat_cands)

    events = []

    class FakeCM:
        def __init__(self):
            self.last_refresh = {
                pos_sym: now_ms - 65_000,
                oo_sym: now_ms - 65_000,
                selected_sym: now_ms - 65_000,
                **{s: now_ms - 120_000 for s in flat_cands[:6]},
                **{s: 0 for s in flat_cands[6:]},
            }

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            events.append(("start", symbol, bool(allow_remote_fetch)))
            if symbol == selected_sym and allow_remote_fetch:
                # Simulate a slow flat target; managed symbols must already be finished.
                await asyncio.sleep(0.01)
            elif symbol in {pos_sym, oo_sym}:
                await asyncio.sleep(0.005)
            events.append(("done", symbol, bool(allow_remote_fetch)))
            return 100.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            return 50_000.0

        async def get_latest_ema_log_range(
            self, symbol, *, span, tf=None, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            return 0.01

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 30,
                    "max_forager_candle_staleness_minutes": 10,
                }
            },
            "bot": {"long": {"enabled": True}, "short": {"enabled": False}},
        }
        positions = {
            pos_sym: {"long": {"size": 1.0}, "short": {"size": 0.0}},
            oo_sym: {"long": {"size": 0.0}, "short": {"size": 0.0}},
            selected_sym: {"long": {"size": 0.0}, "short": {"size": 0.0}},
            **{s: {"long": {"size": 0.0}, "short": {"size": 0.0}} for s in flat_cands},
        }
        open_orders = {oo_sym: [{"id": "oo-1", "position_side": "long", "reduce_only": False}]}
        PB_modes = {
            "long": {
                pos_sym: "normal",
                oo_sym: "normal",
                selected_sym: "normal",
                **{s: "graceful_stop" for s in flat_cands[:6]},
            },
            "short": {},
        }
        active_symbols = list(all_symbols)
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False

        def __init__(self):
            self.cm = FakeCM()
            self.refresh_scheduled = 0

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def get_max_n_positions(self, pside):
            return 3 if pside == "long" else 0

        def _get_fetch_delay_seconds(self):
            return fetch_delay_s

        def _schedule_forager_candidate_candle_refresh(self):
            self.refresh_scheduled += 1

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "ema_span_0_minutes":
                return 10.0
            if key == "ema_span_1_minutes":
                return 20.0
            return 0.0

        is_pside_enabled = pb_mod.Passivbot.is_pside_enabled

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "forager_score_weights":
                return _forager_score_weights(volume=1.0, volatility=1.0)
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms

    bot = FakeBot()
    m1_close, _, _, _, _, _ = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
        bot, all_symbols, modes={}
    )

    assert m1_close[pos_sym]
    assert m1_close[oo_sym]
    assert m1_close[selected_sym]

    # Managed priority symbols (held position + open order) must complete BEFORE
    # any flat selected target or flat forager candidate starts.
    last_managed_done = max(
        idx
        for idx, (kind, sym, _remote) in enumerate(events)
        if kind == "done" and sym in {pos_sym, oo_sym}
    )
    first_flat_start = min(
        idx
        for idx, (kind, sym, _remote) in enumerate(events)
        if kind == "start" and sym not in {pos_sym, oo_sym}
    )
    assert last_managed_done < first_flat_start

    # Priority symbols allowed remote fetch; all warm flat forager candidates stayed cache-only.
    assert all(
        remote is True
        for kind, sym, remote in events
        if kind == "start" and sym in {pos_sym, oo_sym, selected_sym}
    )
    warm_flat_starts = [
        (sym, remote)
        for kind, sym, remote in events
        if kind == "start" and sym in flat_cands
    ]
    assert {sym for sym, _remote in warm_flat_starts} == set(flat_cands[:6])
    assert all(remote is False for _sym, remote in warm_flat_starts)
    # Cold flat candidates failed closed and triggered asynchronous background refresh.
    assert set(flat_cands[6:]) <= bot._orchestrator_ema_unavailable_symbols
    assert all(m1_close[s] == {} for s in flat_cands[6:])
    assert bot.refresh_scheduled == 1


@pytest.mark.asyncio
async def test_ema_bundle_flat_forager_candidates_cache_only_for_emas_and_rms_and_schedule_refresh(
    monkeypatch,
):
    """Flat forager candidates use allow_remote_fetch=False for standard EMAs and RMS directionality."""
    import passivbot as pb_mod
    from candlestick_manager import ONE_MIN_MS

    now_ms = 21 * ONE_MIN_MS
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    pos_sym = "ZZZ_POS/USDT:USDT"
    warm_flat = "AAA_WARM/USDT:USDT"
    cold_flat = "BBB_COLD/USDT:USDT"
    symbols = [warm_flat, cold_flat, pos_sym]

    ema_calls = []
    rms_calls = []

    class FakeCM:
        def __init__(self):
            self.last_refresh = {
                pos_sym: now_ms - 10_000,
                warm_flat: now_ms - ONE_MIN_MS,
                cold_flat: 0,
            }

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        def prune_rms_emas(self, required):
            return None

        def cached_rms_ema(self, symbol, scope, span):
            if symbol == pos_sym:
                return (0.25, now_ms - ONE_MIN_MS)
            return None

        def rms_unverified_gap_minutes(self, symbol, scope, span):
            return 0

        async def get_rms_emas(
            self,
            symbol,
            spans,
            *,
            end_ts,
            forager_max_age_ms,
            allow_remote_fetch,
            current_max_age_ms=0,
        ):
            rms_calls.append((symbol, bool(allow_remote_fetch)))
            if symbol == pos_sym:
                return {
                    scope: {sp: (0.25, end_ts) for sp in sp_set}
                    for scope, sp_set in spans.items()
                }
            # Simulate missing RMS cache on flat candidates: must fail closed explicitly.
            return {scope: {} for scope in spans}

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            ema_calls.append(("close", symbol, bool(allow_remote_fetch)))
            return 100.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            ema_calls.append(("qv", symbol, bool(allow_remote_fetch)))
            return 10_000.0

        async def get_latest_ema_log_range(
            self, symbol, *, span, tf=None, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            ema_calls.append(("lr", symbol, bool(allow_remote_fetch)))
            return 0.02

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 20,
                    "max_forager_candle_staleness_minutes": 10,
                }
            },
            "bot": {"long": {"enabled": True}, "short": {"enabled": False}},
        }
        positions = {
            pos_sym: {"long": {"size": 1.0}, "short": {"size": 0.0}},
            warm_flat: {"long": {"size": 0.0}, "short": {"size": 0.0}},
            cold_flat: {"long": {"size": 0.0}, "short": {"size": 0.0}},
        }
        open_orders = {}
        PB_modes = {"long": {}, "short": {}}
        active_symbols = list(symbols)
        approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False

        def __init__(self):
            self.cm = FakeCM()
            self.refresh_scheduled = 0

        def is_forager_mode(self, pside=None):
            return pside in (None, "long")

        def is_pside_enabled(self, pside):
            return pside == "long"

        def is_approved(self, pside, symbol):
            return pside == "long"

        def get_max_n_positions(self, pside):
            return 2 if pside == "long" else 0

        def get_exchange_time(self):
            return now_ms

        def _get_fetch_delay_seconds(self):
            return 0.0

        def _schedule_forager_candidate_candle_refresh(self):
            self.refresh_scheduled += 1

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 10.0}
            if key == "risk_entry_cooldown_minutes":
                return 0.0
            if key == "entry_cooldown_min_duration_minutes":
                return 0.0
            if key == "entry_cooldown_max_duration_minutes":
                return 60.0
            if key == "ema_span_0_minutes":
                return 10.0
            if key == "ema_span_1_minutes":
                return 20.0
            return 0.0

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "rms_directionality_ema_span_minutes":
                return 15.0
            if key == "forager_score_weights":
                return {
                    "volume": 0.0,
                    "ema_readiness": 0.0,
                    "log_range": 0.0,
                    "rms_directionality": 1.0,
                }
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, modes={})

    # Held position reads standard EMAs with remote fetch enabled; flat candidates are cache-only.
    assert any(sym == pos_sym and remote is True for _k, sym, remote in ema_calls)
    warm_flat_ema_calls = [remote for _k, sym, remote in ema_calls if sym == warm_flat]
    assert warm_flat_ema_calls and all(remote is False for remote in warm_flat_ema_calls)
    assert not any(sym == cold_flat for _k, sym, _remote in ema_calls)

    # RMS directionality reads held position FIRST and uses cache-only for flat candidates.
    assert rms_calls[0][0] == pos_sym
    assert all(remote is False for sym, remote in rms_calls if sym in {warm_flat, cold_flat})

    # Missing RMS and cold candidates fail closed explicitly without neutral defaults.
    assert bot._orchestrator_ema_unavailable_symbols == {cold_flat}
    assert bot._orchestrator_forager_signed_rms_directionality[warm_flat] == {}
    assert bot._orchestrator_forager_signed_rms_directionality[cold_flat] == {}
    assert bot._orchestrator_rms_directionality_unavailable[warm_flat]["forager"] == [15.0]
    assert bot._orchestrator_rms_directionality_unavailable[cold_flat]["forager"] == [15.0]
    assert {warm_flat, cold_flat} <= bot._forager_rank_feature_unavailable_by_side["long"]
    assert bot.refresh_scheduled == 1


@pytest.mark.asyncio
async def test_flat_bot_startup_schedules_and_populates_candidates_before_entry_selection(
    tmp_path, monkeypatch
):
    """A flat forager bot (0 positions, 0 open orders, empty PB_modes) populates candidates via background refresh."""
    import passivbot as pb_mod
    from candlestick_manager import CandlestickManager, ONE_MIN_MS
    from config.schema import get_expanded_config_prototype

    now_ms = 1_800_000_000_000
    symbols = ["AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT"]
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    monkeypatch.setattr(
        pb_mod,
        "compute_live_warmup_windows",
        lambda *a, **k: ({s: 12 for s in symbols}, {s: 0 for s in symbols}, {}),
    )

    class PublicExchange:
        id = "fixture"

        def __init__(self):
            self.calls = []

        async def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=None, params=None):
            self.calls.append((symbol, timeframe))
            end = (now_ms // ONE_MIN_MS) * ONE_MIN_MS - ONE_MIN_MS
            start = max(int(since), end - 25 * ONE_MIN_MS)
            return [
                [ts, 10.0, 10.5, 9.5, 10.0, 5.0]
                for ts in range(start, end + 1, ONE_MIN_MS)
            ][:limit]

    exchange = PublicExchange()
    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = get_expanded_config_prototype()
    bot.config["live"]["candles"]["max_ohlcv_fetches_per_minute"] = 30
    bot.config["live"]["candles"]["max_forager_candle_staleness_minutes"] = 10
    bot.config["bot"]["portfolio"]["warmup"]["max_minutes"] = None
    bot.config["bot"]["long"]["enabled"] = True
    bot.config["bot"]["short"]["enabled"] = False
    bot.config["bot"]["long"]["forager"]["score_weights"] = {
        "volume": 1.0,
        "ema_readiness": 0.0,
        "log_range": 1.0,
        "rms_directionality": 0.0,
    }
    bot.coin_overrides = {}
    bot.stop_signal_received = False
    bot._shutdown_in_progress = False
    bot.positions = {s: {"long": {"size": 0.0}, "short": {"size": 0.0}} for s in symbols}
    bot.open_orders = {s: [] for s in symbols}
    bot.PB_modes = {"long": {}, "short": {}}
    bot.active_symbols = list(symbols)
    bot.approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
    bot.start_time_ms = now_ms
    bot.inactive_coin_candle_ttl_ms = 600_000
    bot.cm = CandlestickManager(
        exchange=exchange,
        exchange_name="fixture",
        cache_dir=str(tmp_path),
        default_window_candles=12,
    )
    bot.cm._now_ms_callback = lambda: now_ms
    bot.is_forager_mode = lambda pside=None: pside in (None, "long")
    bot.get_max_n_positions = lambda pside: 1 if pside == "long" else 0
    bot.get_current_n_positions = lambda pside: 0
    bot._get_fetch_delay_seconds = lambda: 0.0
    bot.bp = lambda pside, key, sym=None: (
        {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
        if key == "entry_cooldown_weights_minutes"
        else 5.0
        if key in {"ema_span_0_minutes", "ema_span_1_minutes"}
        else 0.0
    )
    bot.bot_value = lambda pside, key: (
        5.0
        if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}
        else {"volume": 1.0, "ema_readiness": 0.0, "log_range": 1.0, "rms_directionality": 0.0}
        if key == "forager_score_weights"
        else 0.0
    )
    bot._strategy_params_to_rust_dict = lambda pside, sym: {
        "log_range_ema_span_minutes": 5.0,
        "log_range_ema_span_1h_candles": 0.0,
        "entry": {
            "ema_span_0_minutes": 5.0,
            "ema_span_1_minutes": 5.0,
            "threshold_log_range_1m_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
            "retracement_log_range_1h_slope": 0.0,
        },
        "close": {
            "threshold_log_range_1m_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
            "retracement_log_range_1h_slope": 0.0,
        },
    }

    refresh_scheduled = 0
    bot._schedule_forager_candidate_candle_refresh = lambda: None

    def record_schedule():
        nonlocal refresh_scheduled
        refresh_scheduled += 1

    bot._schedule_forager_candidate_candle_refresh = record_schedule

    try:
        # 1. At startup on a completely flat bot, urgent symbols must NOT claim
        #    flat forager candidates (otherwise background refresh skips them all).
        assert bot._urgent_active_candle_symbols() == []

        # 2. First hot-path EMA bundle read makes zero remote calls, fails closed
        #    explicitly for cold candidates, and schedules background refresh.
        cold_close, cold_vol, _, _, _, _ = await bot._load_orchestrator_ema_bundle(
            symbols, modes={}
        )
        assert exchange.calls == []
        assert refresh_scheduled == 1
        assert bot._orchestrator_ema_unavailable_symbols == set(symbols)
        assert all(cold_close[s] == {} and cold_vol[s] == {} for s in symbols)
        assert bot._forager_rank_feature_unavailable_by_side["long"] == set(symbols)

        # 3. Background refresher populates all flat candidates on disk/RAM.
        await bot._refresh_forager_candidate_candles()
        assert {sym for sym, tf in exchange.calls if tf == "1m"} == set(symbols)
        assert "long" in getattr(bot, "_forager_startup_ready_sides", set())

        # 4. Subsequent hot-path EMA bundle serves all candidates purely from cache
        #    with zero additional remote calls, ready for initial entry selection.
        calls_before_warm_bundle = len(exchange.calls)
        warm_close, warm_vol, _, _, _, _ = await bot._load_orchestrator_ema_bundle(
            symbols, modes={}
        )
        assert len(exchange.calls) == calls_before_warm_bundle
        assert bot._orchestrator_ema_unavailable_symbols == set()
        assert bot._forager_rank_feature_unavailable_by_side["long"] == set()
        for sym in symbols:
            assert math.isfinite(warm_close[sym][5.0])
            assert warm_vol[sym][5.0] > 0.0
    finally:
        bot.cm.close()


@pytest.mark.asyncio
async def test_ema_bundle_held_and_open_order_symbols_survive_budget_expiry_from_slow_flat_target(
    tmp_path, monkeypatch
):
    """Held positions and open-order symbols finish first and are not starved when a flat target expires the remote budget."""
    import passivbot as pb_mod
    from candlestick_manager import CandlestickManager

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    pos_sym = "ZZZ_POS/USDT:USDT"
    oo_sym = "YYY_OO/USDT:USDT"
    slow_flat_target = "AAA_TARGET/USDT:USDT"
    cold_flat_cand = "BBB_CAND/USDT:USDT"
    symbols = [slow_flat_target, cold_flat_cand, oo_sym, pos_sym]

    manager = CandlestickManager(exchange=None, exchange_name="fixture", cache_dir=str(tmp_path))
    try:
        class BudgetCM:
            def remote_fetch_budget(self, _seconds):
                return manager.remote_fetch_budget(0.03)

            def get_last_refresh_ms(self, symbol):
                return 0 if symbol == cold_flat_cand else now_ms - 65_000

            def get_last_final_ts(self, symbol):
                return 0 if symbol == cold_flat_cand else now_ms - 65_000

            async def get_latest_ema_close(
                self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
            ):
                if symbol == slow_flat_target and allow_remote_fetch:
                    await asyncio.sleep(0.05)
                    manager._remote_fetch_time_remaining()
                elif allow_remote_fetch:
                    manager._remote_fetch_time_remaining()
                return 42.0

            async def get_latest_ema_quote_volume(
                self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
            ):
                return 1000.0

            async def get_latest_ema_log_range(
                self, symbol, *, span, tf=None, max_age_ms=None, allow_remote_fetch=True, **kwargs
            ):
                return 0.01

        class FakeBot:
            config = {
                "live": {
                    "candles": {
                        "max_ohlcv_fetches_per_minute": 30,
                        "max_forager_candle_staleness_minutes": 10,
                    }
                },
                "bot": {"long": {"enabled": True}, "short": {"enabled": False}},
            }
            positions = {
                pos_sym: {"long": {"size": 1.0}, "short": {"size": 0.0}},
                oo_sym: {"long": {"size": 0.0}, "short": {"size": 0.0}},
                slow_flat_target: {"long": {"size": 0.0}, "short": {"size": 0.0}},
                cold_flat_cand: {"long": {"size": 0.0}, "short": {"size": 0.0}},
            }
            open_orders = {
                oo_sym: [{"id": "order-1", "position_side": "long", "reduce_only": False}]
            }
            PB_modes = {
                "long": {
                    pos_sym: "normal",
                    oo_sym: "normal",
                    slow_flat_target: "normal",
                },
                "short": {},
            }
            active_symbols = list(symbols)
            inactive_coin_candle_ttl_ms = 600_000
            stop_signal_received = False

            def __init__(self):
                self.cm = BudgetCM()
                self.refresh_scheduled = 0

            def is_forager_mode(self, pside=None):
                return pside in (None, "long")

            def is_pside_enabled(self, pside):
                return pside == "long"

            def get_max_n_positions(self, pside):
                return 3 if pside == "long" else 0

            def _get_fetch_delay_seconds(self):
                return 0.0

            def _schedule_forager_candidate_candle_refresh(self):
                self.refresh_scheduled += 1

            def bp(self, pside, key, symbol):
                if key == "entry_cooldown_weights_minutes":
                    return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
                if key == "ema_span_0_minutes":
                    return 10.0
                if key == "ema_span_1_minutes":
                    return 20.0
                return 0.0

            def bot_value(self, pside, key):
                if key == "forager_volume_ema_span_minutes":
                    return 5.0
                if key == "forager_log_range_ema_span_minutes":
                    return 7.0
                if key == "forager_score_weights":
                    return {
                        **_forager_score_weights(volume=1.0, volatility=1.0),
                        "rms_directionality": 0.0,
                    }
                return 0.0

            has_position = pb_mod.Passivbot.has_position
            _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
            _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms

        bot = FakeBot()
        m1_close, _, _, _, _, _ = await pb_mod.Passivbot._load_orchestrator_ema_bundle(
            bot, symbols, modes={}
        )

        # Managed symbols (held position + open order) completed BEFORE slow_flat_target
        # exhausted the remote budget.
        assert set(m1_close[pos_sym].values()) == {42.0}
        assert set(m1_close[oo_sym].values()) == {42.0}
        assert pos_sym not in bot._orchestrator_ema_unavailable_symbols
        assert oo_sym not in bot._orchestrator_ema_unavailable_symbols
        assert pos_sym not in bot._orchestrator_allow_missing_strategy_inputs_symbols
        assert oo_sym not in bot._orchestrator_allow_missing_strategy_inputs_symbols

        # Slow flat target and cold flat candidate failed closed explicitly (no neutral defaults).
        assert m1_close[slow_flat_target] == {}
        assert m1_close[cold_flat_cand] == {}
        assert {slow_flat_target, cold_flat_cand} <= bot._orchestrator_ema_unavailable_symbols
        assert bot.refresh_scheduled == 1
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_ema_bundle_mixed_forager_and_fixed_side_empty_pb_modes_keeps_forager_only_cache_only(
    monkeypatch,
):
    """With one forager side, one fixed side, and empty PB_modes, flat forager-only symbols stay cache-only while fixed coins remote-fetch."""
    import passivbot as pb_mod

    now_ms = 2_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    forager_only = "FORAGER_ONLY/USDT:USDT"
    fixed_only = "FIXED_ONLY/USDT:USDT"
    symbols = [forager_only, fixed_only]

    calls = []

    class FakeCM:
        def __init__(self):
            self.last_refresh = {
                forager_only: now_ms - 10_000,
                fixed_only: 0,
            }

        def get_last_refresh_ms(self, symbol):
            return int(self.last_refresh.get(symbol, 0))

        async def get_latest_ema_close(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            calls.append(("close", symbol, bool(allow_remote_fetch)))
            return 100.0

        async def get_latest_ema_quote_volume(
            self, symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            calls.append(("qv", symbol, bool(allow_remote_fetch)))
            return 5000.0

        async def get_latest_ema_log_range(
            self, symbol, *, span, tf=None, max_age_ms=None, allow_remote_fetch=True, **kwargs
        ):
            calls.append(("lr", symbol, bool(allow_remote_fetch)))
            return 0.01

    class FakeBot:
        config = {
            "live": {
                "candles": {
                    "max_ohlcv_fetches_per_minute": 20,
                    "max_forager_candle_staleness_minutes": 10,
                }
            },
            "bot": {"long": {"enabled": True}, "short": {"enabled": True}},
        }
        positions = {
            forager_only: {"long": {"size": 0.0}, "short": {"size": 0.0}},
            fixed_only: {"long": {"size": 0.0}, "short": {"size": 0.0}},
        }
        open_orders = {}
        PB_modes = {"long": {}, "short": {}}
        active_symbols = [forager_only, fixed_only]
        approved_coins_minus_ignored_coins = {
            "long": {forager_only, "EXTRA_1/USDT:USDT", "EXTRA_2/USDT:USDT"},
            "short": {fixed_only},
        }
        inactive_coin_candle_ttl_ms = 600_000
        stop_signal_received = False

        def __init__(self):
            self.cm = FakeCM()

        def is_forager_mode(self, pside=None):
            if pside is None:
                return True
            return pside == "long"

        def is_pside_enabled(self, pside):
            return pside in {"long", "short"}

        def get_max_n_positions(self, pside):
            return 1

        def _get_fetch_delay_seconds(self):
            return 0.0

        def bp(self, pside, key, symbol):
            if key == "entry_cooldown_weights_minutes":
                return {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
            if key == "ema_span_0_minutes":
                return 10.0
            if key == "ema_span_1_minutes":
                return 20.0
            return 0.0

        def bot_value(self, pside, key):
            if key == "forager_volume_ema_span_minutes":
                return 5.0
            if key == "forager_log_range_ema_span_minutes":
                return 7.0
            if key == "forager_score_weights":
                return {
                    **_forager_score_weights(volume=1.0, volatility=1.0),
                    "rms_directionality": 0.0,
                }
            return 0.0

        has_position = pb_mod.Passivbot.has_position
        _candle_staleness_ms = pb_mod.Passivbot._candle_staleness_ms
        _forager_target_staleness_ms = pb_mod.Passivbot._forager_target_staleness_ms

    bot = FakeBot()
    await pb_mod.Passivbot._load_orchestrator_ema_bundle(bot, symbols, modes={})

    forager_calls = [remote for _k, sym, remote in calls if sym == forager_only]
    fixed_calls = [remote for _k, sym, remote in calls if sym == fixed_only]
    assert forager_calls and all(remote is False for remote in forager_calls)
    assert fixed_calls and all(remote is True for remote in fixed_calls)


@pytest.mark.asyncio
async def test_ema_bundle_warm_ram_cache_zero_fetch_cap_yields_finite_emas_and_rms(
    tmp_path, monkeypatch
):
    """Warm primed RAM cache with max_ohlcv_fetches_per_minute=0 and historical clock yields finite EMAs and RMS, replaying an over-bridged RMS candidate best-effort."""
    import numpy as np
    import passivbot as pb_mod
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS
    from config.schema import get_expanded_config_prototype

    healthy = ("BTC/USDT:USDT", "ETH/USDT:USDT")
    missing = "SOL/USDT:USDT"
    symbols = [*healthy, missing]
    # Historical scenario clock far behind wall-clock utc_ms() (mirrors fake_live replay).
    scenario_base_ms = 1_774_970_280_000
    scenario_now_ms = scenario_base_ms + 25 * ONE_MIN_MS

    cm = CandlestickManager(
        exchange=None,
        exchange_name="fake",
        cache_dir=str(tmp_path),
        default_window_candles=20,
    )
    cm._now_ms_callback = lambda: scenario_now_ms
    for sym in symbols:
        arr = np.zeros(26, dtype=CANDLE_DTYPE)
        for idx in range(26):
            arr[idx]["ts"] = scenario_base_ms + idx * ONE_MIN_MS
            arr[idx]["o"] = 100.0
            arr[idx]["h"] = 100.5
            arr[idx]["l"] = 99.5
            arr[idx]["c"] = 100.0 + idx * 0.01
            arr[idx]["bv"] = 5.0
        cm._cache[sym] = arr

    orig_get_candles = CandlestickManager.get_candles

    async def get_candles_with_gap(self, symbol, *args, **kwargs):
        rows = await orig_get_candles(self, symbol, *args, **kwargs)
        if symbol == missing and kwargs.get("standardize") is False and len(rows) >= 21:
            # Exceed the shared bounded 1m gap budget (2 missing minutes in 21 bars).
            return np.delete(rows, [-18, -16])
        return rows

    monkeypatch.setattr(CandlestickManager, "get_candles", get_candles_with_gap)

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = get_expanded_config_prototype()
    bot.config["live"]["candles"]["max_ohlcv_fetches_per_minute"] = 0
    bot.config["bot"]["long"]["enabled"] = True
    bot.config["bot"]["short"]["enabled"] = False
    bot.config["bot"]["long"]["forager"]["score_weights"] = {
        "volume": 1.0,
        "ema_readiness": 0.0,
        "log_range": 1.0,
        "rms_directionality": 0.0,
    }
    bot.coin_overrides = {}
    bot.positions = {s: {"long": {"size": 0.0}, "short": {"size": 0.0}} for s in symbols}
    bot.open_orders = {s: [] for s in symbols}
    bot.PB_modes = {"long": {}, "short": {}}
    bot.active_symbols = list(symbols)
    bot.approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
    bot.inactive_coin_candle_ttl_ms = 600_000
    bot.stop_signal_received = False
    bot._shutdown_in_progress = False
    bot.cm = cm
    bot.is_forager_mode = lambda pside=None: pside in (None, "long")
    bot.is_pside_enabled = lambda pside: pside == "long"
    bot.is_approved = lambda pside, sym: pside == "long"
    bot.get_max_n_positions = lambda pside: 1 if pside == "long" else 0
    bot.get_exchange_time = lambda: scenario_now_ms
    bot._get_fetch_delay_seconds = lambda: 0.0
    bot.bp = lambda pside, key, sym=None: (
        {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
        if key == "entry_cooldown_weights_minutes"
        else 2.0
        if key == "ema_span_0_minutes"
        else 4.0
        if key == "ema_span_1_minutes"
        else 0.0
    )
    bot.bot_value = lambda pside, key: (
        1.0
        if key in {"forager_volume_ema_span_minutes", "rms_directionality_ema_span_minutes"}
        else {
            "volume": 0.0,
            "ema_readiness": 0.0,
            "log_range": 0.0,
            "rms_directionality": 1.0,
        }
        if key == "forager_score_weights"
        else 0.0
    )
    bot._strategy_params_to_rust_dict = lambda pside, sym: {
        "log_range_ema_span_minutes": 60.0,
        "log_range_ema_span_1h_candles": 0.0,
        "entry": {
            "ema_span_0_minutes": 2.0,
            "ema_span_1_minutes": 4.0,
            "threshold_log_range_1m_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
            "retracement_log_range_1h_slope": 0.0,
        },
        "close": {
            "threshold_log_range_1m_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
            "retracement_log_range_1h_slope": 0.0,
        },
    }

    try:
        m1_close, _, _, _, _, _ = await bot._load_orchestrator_ema_bundle(
            symbols, modes={}
        )
        assert bot._orchestrator_ema_unavailable_symbols == set()
        for sym in healthy:
            assert m1_close[sym] and all(math.isfinite(v) for v in m1_close[sym].values())
            assert 1.0 in bot._orchestrator_forager_signed_rms_directionality[sym]
            assert math.isfinite(bot._orchestrator_forager_signed_rms_directionality[sym][1.0])
        # Over-budget bridging keeps only the clean suffix after the newest bridged minute.
        assert math.isfinite(bot._orchestrator_forager_signed_rms_directionality[missing][1.0])
        assert missing not in bot._orchestrator_rms_directionality_unavailable
        quality = cm.rms_input_quality(missing, "forager", 1.0)
        assert quality["bridged_minutes"] == 0
        assert 2 <= quality["lookback_minutes"] < quality["ideal_lookback_minutes"] == 21
        assert bot._forager_rank_feature_unavailable_by_side["long"] == set()
    finally:
        cm.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_gap_minutes,expected_schedules", [(0, 0), (2, 1)])
async def test_ema_bundle_schedules_refresh_only_on_positive_tail_gap_not_fresh_cache(
    tmp_path, monkeypatch, tail_gap_minutes, expected_schedules
):
    """A fresh cache-only candidate (tail_gap_age_ms == 0) must not schedule a background refresh; a positive tail gap must."""
    import numpy as np
    import passivbot as pb_mod
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS
    from config.schema import get_expanded_config_prototype

    symbol = "FRESH/USDT:USDT"
    base_ms = 1_800_000_000_000
    latest_final_ms = base_ms + 20 * ONE_MIN_MS
    now_ms = latest_final_ms + ONE_MIN_MS
    last_cached_ms = latest_final_ms - tail_gap_minutes * ONE_MIN_MS
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)

    cm = CandlestickManager(
        exchange=None,
        exchange_name="fixture",
        cache_dir=str(tmp_path),
        default_window_candles=20,
    )
    cm._now_ms_callback = lambda: now_ms
    rows = np.array(
        [
            (ts, 10.0, 10.2, 9.8, 10.0, 5.0)
            for ts in range(base_ms, last_cached_ms + 1, ONE_MIN_MS)
        ],
        dtype=CANDLE_DTYPE,
    )
    cm._persist_batch(symbol, rows, timeframe="1m", last_refresh_ms=last_cached_ms + ONE_MIN_MS)

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = get_expanded_config_prototype()
    bot.config["live"]["candles"]["max_ohlcv_fetches_per_minute"] = 30
    bot.config["live"]["candles"]["max_forager_candle_staleness_minutes"] = 10
    bot.config["bot"]["long"]["enabled"] = True
    bot.config["bot"]["short"]["enabled"] = False
    bot.config["bot"]["long"]["forager"]["score_weights"] = {
        "volume": 1.0,
        "ema_readiness": 0.0,
        "log_range": 1.0,
        "rms_directionality": 0.0,
    }
    bot.coin_overrides = {}
    bot.positions = {symbol: {"long": {"size": 0.0}, "short": {"size": 0.0}}}
    bot.open_orders = {symbol: []}
    bot.PB_modes = {"long": {}, "short": {}}
    bot.active_symbols = [symbol]
    bot.approved_coins_minus_ignored_coins = {"long": {symbol, "OTHER/USDT:USDT"}, "short": set()}
    bot.inactive_coin_candle_ttl_ms = 600_000
    bot.stop_signal_received = False
    bot._shutdown_in_progress = False
    bot.cm = cm
    bot.is_forager_mode = lambda pside=None: pside in (None, "long")
    bot.is_pside_enabled = lambda pside: pside == "long"
    bot.get_max_n_positions = lambda pside: 1 if pside == "long" else 0
    bot.get_exchange_time = lambda: now_ms
    bot._get_fetch_delay_seconds = lambda: 0.0
    bot.bp = lambda pside, key, sym=None: (
        {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
        if key == "entry_cooldown_weights_minutes"
        else 5.0
        if key in {"ema_span_0_minutes", "ema_span_1_minutes"}
        else 0.0
    )
    bot.bot_value = lambda pside, key: (
        5.0
        if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}
        else {
            "volume": 1.0,
            "ema_readiness": 0.0,
            "log_range": 1.0,
            "rms_directionality": 0.0,
        }
        if key == "forager_score_weights"
        else 0.0
    )
    bot._strategy_params_to_rust_dict = lambda pside, sym: {
        "log_range_ema_span_minutes": 5.0,
        "log_range_ema_span_1h_candles": 0.0,
        "entry": {
            "ema_span_0_minutes": 5.0,
            "ema_span_1_minutes": 5.0,
            "threshold_log_range_1m_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
            "retracement_log_range_1h_slope": 0.0,
        },
        "close": {
            "threshold_log_range_1m_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
            "retracement_log_range_1h_slope": 0.0,
        },
    }

    refresh_scheduled = 0

    def record_schedule():
        nonlocal refresh_scheduled
        refresh_scheduled += 1

    bot._schedule_forager_candidate_candle_refresh = record_schedule

    try:
        m1_close, m1_vol, _, _, _, _ = await bot._load_orchestrator_ema_bundle(
            [symbol], modes={}
        )
        assert math.isfinite(m1_close[symbol][5.0])
        assert math.isfinite(m1_vol[symbol][5.0])
        assert bot._orchestrator_ema_unavailable_symbols == set()
        assert bot._forager_rank_feature_unavailable_by_side["long"] == set()
        assert refresh_scheduled == expected_schedules
    finally:
        cm.close()


@pytest.mark.asyncio
async def test_background_forager_refresh_scheduled_after_expired_bundle_budget_completes_remote_read(
    tmp_path, monkeypatch
):
    """A background refresher started after an expired hot-path remote_fetch_budget must not inherit that deadline."""
    import passivbot as pb_mod
    from candlestick_manager import CandlestickManager, ONE_MIN_MS
    from config.schema import get_expanded_config_prototype

    now_ms = 1_800_000_000_000
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: now_ms)
    pos_sym = "POS/USDT:USDT"
    cold_cand = "COLD/USDT:USDT"
    symbols = [pos_sym, cold_cand]

    class PublicExchange:
        id = "fixture"

        def __init__(self):
            self.calls = []

        async def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=None, params=None):
            self.calls.append((symbol, timeframe))
            end = (now_ms // ONE_MIN_MS) * ONE_MIN_MS - ONE_MIN_MS
            start = max(int(since), end - 10 * ONE_MIN_MS)
            return [
                [ts, 10.0, 10.5, 9.5, 10.0, 4.0]
                for ts in range(start, end + 1, ONE_MIN_MS)
            ][:limit]

    exchange = PublicExchange()
    cm = CandlestickManager(
        exchange=exchange,
        exchange_name="fixture",
        cache_dir=str(tmp_path),
        default_window_candles=10,
    )
    cm._now_ms_callback = lambda: now_ms
    orig_budget = cm.remote_fetch_budget
    cm.remote_fetch_budget = lambda _seconds: orig_budget(0.02)

    async def slow_close(symbol, *, span, max_age_ms=None, allow_remote_fetch=True, **kwargs):
        if symbol == pos_sym and allow_remote_fetch:
            await asyncio.sleep(0.04)
            cm._remote_fetch_time_remaining()
        return 100.0

    monkeypatch.setattr(cm, "get_latest_ema_close", slow_close)
    monkeypatch.setattr(
        pb_mod,
        "compute_live_warmup_windows",
        lambda *a, **k: ({cold_cand: 10}, {cold_cand: 0}, {}),
    )

    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.config = get_expanded_config_prototype()
    bot.config["live"]["candles"]["max_ohlcv_fetches_per_minute"] = 30
    bot.config["live"]["candles"]["max_forager_candle_staleness_minutes"] = 10
    bot.config["bot"]["portfolio"]["warmup"]["max_minutes"] = None
    bot.config["bot"]["long"]["enabled"] = True
    bot.config["bot"]["short"]["enabled"] = False
    bot.config["bot"]["long"]["forager"]["score_weights"] = {
        "volume": 1.0,
        "ema_readiness": 0.0,
        "log_range": 1.0,
        "rms_directionality": 0.0,
    }
    bot.coin_overrides = {}
    bot.positions = {
        pos_sym: {"long": {"size": 1.0}, "short": {"size": 0.0}},
        cold_cand: {"long": {"size": 0.0}, "short": {"size": 0.0}},
    }
    bot.open_orders = {s: [] for s in symbols}
    bot.PB_modes = {"long": {pos_sym: "normal"}, "short": {}}
    bot.active_symbols = list(symbols)
    bot.approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
    bot.start_time_ms = now_ms
    bot.inactive_coin_candle_ttl_ms = 600_000
    bot.stop_signal_received = False
    bot._shutdown_in_progress = False
    bot.maintainers = {}
    bot.cm = cm
    bot.is_forager_mode = lambda pside=None: pside in (None, "long")
    bot.is_pside_enabled = lambda pside: pside == "long"
    bot.get_max_n_positions = lambda pside: 1 if pside == "long" else 0
    bot.get_current_n_positions = lambda pside: 1 if pside == "long" else 0
    bot.get_exchange_time = lambda: now_ms
    bot._get_fetch_delay_seconds = lambda: 0.0
    bot.bp = lambda pside, key, sym=None: (
        {"exposure_ratio": 0.0, "adverse_directionality": 0.0}
        if key == "entry_cooldown_weights_minutes"
        else 5.0
        if key in {"ema_span_0_minutes", "ema_span_1_minutes"}
        else 0.0
    )
    bot.bot_value = lambda pside, key: (
        5.0
        if key in {"forager_volume_ema_span_minutes", "forager_log_range_ema_span_minutes"}
        else {
            "volume": 1.0,
            "ema_readiness": 0.0,
            "log_range": 1.0,
            "rms_directionality": 0.0,
        }
        if key == "forager_score_weights"
        else 0.0
    )
    bot._strategy_params_to_rust_dict = lambda pside, sym: {
        "log_range_ema_span_minutes": 5.0,
        "log_range_ema_span_1h_candles": 0.0,
        "entry": {
            "ema_span_0_minutes": 5.0,
            "ema_span_1_minutes": 5.0,
            "threshold_log_range_1m_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
            "retracement_log_range_1h_slope": 0.0,
        },
        "close": {
            "threshold_log_range_1m_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
            "retracement_log_range_1h_slope": 0.0,
        },
    }

    observed_worker_deadlines = []
    orig_refresh = bot._refresh_forager_candidate_candles

    async def tracked_refresh():
        observed_worker_deadlines.append(cm._remote_fetch_time_remaining())
        await orig_refresh()

    bot._refresh_forager_candidate_candles = tracked_refresh

    try:
        # Bundle expires its 0.02s budget on pos_sym and schedules the background refresher.
        await bot._load_orchestrator_ema_bundle(symbols, modes={})
        worker = bot.maintainers.get("forager_candidate_candle_refresh")
        assert worker is not None
        await asyncio.wait_for(worker, timeout=5.0)
        # Worker must have NO inherited expired deadline and must complete remote candle fetch.
        assert observed_worker_deadlines == [None]
        assert (cold_cand, "1m") in exchange.calls
        assert cm.get_last_final_ts(cold_cand) > 0
    finally:
        worker = bot.maintainers.get("forager_candidate_candle_refresh")
        if worker is not None and not worker.done():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        cm.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("background", [False, True])
async def test_hourly_warmup_shares_deadline_between_held_sides_before_flat_orders(
    tmp_path, monkeypatch, background
):
    from unittest.mock import Mock
    import candlestick_manager as candles
    from passivbot import Passivbot

    # Exercise the manager's actual shared deadline without sleeping or making requests.
    now = 0.0
    clock = Mock(wraps=candles.time)
    clock.monotonic.side_effect = lambda: now
    monkeypatch.setattr(candles, "time", clock)
    calls = []
    bot = Passivbot.__new__(Passivbot)
    bot.config = {
        "bot": {
            "long": {"enabled": True}, "short": {"enabled": False},
            "portfolio": {"warmup": {"max_minutes": None}},
        },
        "live": {"startup": {"force_cold_startup": False}},
    }
    symbols = {"A", "B", "C", "D"}
    bot.approved_coins_minus_ignored_coins = {"long": symbols, "short": symbols}
    bot.positions = {
        "B": {"long": {"size": 1.0}, "short": {"size": 0.0}},
        "C": {"long": {"size": 0.0}, "short": {"size": -1.0}},
        "D": {"long": {"size": 1.0}, "short": {"size": 0.0}},
    }
    bot.open_orders = {"A": [{"position_side": "long", "reduce_only": False}]}
    bot.stop_signal_received = False
    bot.get_max_n_positions = lambda side: 4
    bot.get_current_n_positions = lambda side: len(bot.get_symbols_with_pos(side))
    bot.is_forager_mode = lambda side=None: False
    bot._get_fetch_delay_seconds = lambda: 0.0
    bot._candle_fetch_concurrency = lambda **kwargs: 1
    bot.bp = lambda *args: 0.0

    kind = "trailing_martingale"
    bot.config["bot"]["portfolio"]["strategy_kind"] = kind
    for side, span in (("long", 8.5), ("short", 90.5)):
        bot.config["bot"][side]["strategy"] = {kind: {
            "log_range_ema_span_1h_candles": span,
            "close": {"retracement_log_range_1h_slope": 1.0},
        }}
    no_hour = {
        leg: {"threshold_log_range_1h_slope": 0.0, "retracement_log_range_1h_slope": 0.0}
        for leg in ("entry", "close")
    }
    bot.coin_overrides = {
        symbol: {"bot": {"long": {"strategy": {kind: no_hour}}}} for symbol in ("C", "D")
    }
    bot.get_symbols_approved_or_has_pos = lambda side: symbols
    budget = 45.0 if background else 10.0

    async def read(symbol, **kwargs):
        nonlocal now
        if kwargs.get("timeframe") == "1h":
            remaining = bot.cm._remote_fetch_time_remaining()
            # The first held request takes more than half the budget, but both fit.
            if symbol == "B":
                now += budget * 0.75
            elif symbol == "C":
                now += budget * 0.125
            bot.cm._remote_fetch_time_remaining()
            calls.append((symbol, kwargs["max_lookback_candles"], remaining))
        return []

    async def no_sleep(*args, **kwargs):
        return None

    bot._sleep_unless_shutdown = no_sleep
    bot.rebuild_required_candle_indices = no_sleep
    with candles.CandlestickManager(cache_dir=str(tmp_path), archive_enabled=False) as cm:
        bot.cm = cm
        cm.get_candles = read
        cm._throttled_warning = lambda *args, **kwargs: None
        windows = bot._required_candle_windows_by_symbol()
        assert {s: w["1h"]["candles"] for s, w in windows.items() if w["1h"]["required"]} == {
            "A": 9, "B": 9, "C": 91,
        }
        if background:
            await bot.warmup_candles_staggered(context="background warmup", skip_jitter=True)
        else:
            await bot.warmup_trading_ready_candles()
        assert calls == [("B", 9, budget), ("C", 91, budget / 4), ("A", 9, budget / 8)]
        assert cm._remote_fetch_time_remaining() is None
