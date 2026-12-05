"""Ordinary quote consumption uses the safety TTL, not the fetch TTL."""

from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from live import hsl_live, market_data, reconciler
from live.market_snapshot import (
    MarketSnapshot,
    MarketSnapshotProvider,
    MarketSnapshotUnavailable,
)
from live.order_churn_gate import OrderChurnGateState
from test_hsl_live import _ordinary_churn_fixture


def _quotes(symbols, fetched_ms):
    return {
        symbol: MarketSnapshot(symbol, 100.0, 101.0, 100.5, fetched_ms, "test")
        for symbol in symbols
    }


def _preparation(instance, quotes, *, minute, allow_quote_retry=True):
    return hsl_live._OrdinaryPreparation(
        instance.account_facts(),
        SimpleNamespace(symbols=sorted(quotes), allow_quote_retry=allow_quote_retry),
        minute,
        {},
        quotes,
    )


def _churn_state(bot):
    state = OrderChurnGateState()
    state.history_by_symbol["A"] = deque([object()])
    bot.exchange = "okx"
    bot._order_churn_gate_enabled_for_connector = True
    bot._order_churn_gate_state = state
    bot._emit_order_churn_evidence_event = Mock()
    return state


class _RecordingProvider:
    def __init__(self, quotes):
        self.quotes = quotes
        self.cache_ages = []

    def get_cached_snapshots(self, symbols, *, max_age_ms):
        from utils import utc_ms

        self.cache_ages.append(max_age_ms)
        now = int(utc_ms())
        if all(
            symbol in self.quotes and self.quotes[symbol].is_fresh(now, max_age_ms)
            for symbol in symbols
        ):
            return {symbol: self.quotes[symbol] for symbol in symbols}
        return None


def test_consumption_accepts_quotes_between_fetch_and_safety_ttl(monkeypatch):
    instance, _, _, now, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    bot.exchange = "binance"
    bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._completed_candle_health_now_ms = lambda: now
    quotes = _quotes(("A", "B"), now - 7_500)
    provider = _RecordingProvider(quotes)
    bot.market_snapshot_provider = provider
    preparation = _preparation(instance, quotes, minute=now // 60_000)

    assert instance._prepared_ordinary_quotes_current(preparation)
    assert instance._ready_ordinary_quotes(preparation) == quotes
    assert instance._require_ordinary_quotes(preparation) == quotes
    assert provider.cache_ages == [10_000, 10_000]


def test_consumption_rejects_quotes_past_safety_ttl(monkeypatch):
    instance, _, _, now, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    bot.exchange = "binance"
    bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._completed_candle_health_now_ms = lambda: now
    quotes = _quotes(("A", "B"), now - 10_001)
    provider = _RecordingProvider(quotes)
    bot.market_snapshot_provider = provider
    preparation = _preparation(instance, quotes, minute=now // 60_000)

    assert not instance._prepared_ordinary_quotes_current(preparation)
    assert instance._ready_ordinary_quotes(preparation) is None
    with pytest.raises(hsl_live.OrdinaryPlanDeferred) as exc:
        instance._require_ordinary_quotes(preparation)

    assert exc.value.reason == "prepared_market_inputs_unavailable"
    assert exc.value.preserves_churn_history
    assert provider.cache_ages == [10_000, 10_000]


@pytest.mark.asyncio
async def test_acquisition_still_refreshes_at_the_fetch_ttl(monkeypatch):
    import live.market_snapshot as snapshots

    clock = [1_800_000_000_000]
    monkeypatch.setattr(snapshots, "utc_ms", lambda: clock[0])
    fetches = []

    async def fetch():
        fetches.append(clock[0])
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(exchange_name="binance", fetch_tickers=fetch)
    first = await provider.get_snapshots(["A"], max_age_ms=5_000)
    clock[0] += 7_500

    assert provider.get_cached_snapshots(["A"], max_age_ms=5_000) is None
    assert provider.get_cached_snapshots(["A"], max_age_ms=10_000) == first
    refreshed = await provider.get_snapshots(["A"], max_age_ms=5_000)

    assert fetches == [clock[0] - 7_500, clock[0]]
    assert refreshed["A"].fetched_ms == clock[0]
    assert refreshed["A"] is not first["A"]

    seen = []

    async def get_snapshots(symbols, *, max_age_ms, refresh=False):
        seen.append((max_age_ms, refresh))
        return _quotes(symbols, clock[0])

    bot = SimpleNamespace(
        exchange="binance",
        market_snapshot_provider=SimpleNamespace(get_snapshots=get_snapshots),
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _log_symbols=lambda symbols, limit=12: ",".join(symbols),
    )
    bot._live_market_snapshot_fetch_max_age_ms = lambda: (
        market_data.live_market_snapshot_fetch_max_age_ms(bot)
    )

    await market_data.get_orchestrator_market_snapshots(bot, ["A"])
    await market_data.get_orchestrator_market_snapshots(bot, ["A"], refresh=True)

    assert market_data.live_market_snapshot_fetch_max_age_ms(bot) == 5_000
    assert seen == [(5_000, False), (5_000, True)]


def _prepare_plan(instance, now, quotes):
    bot = instance.bot
    bot._completed_candle_health_now_ms = lambda: now
    bot._orchestrator_preparation_is_current = lambda _preparation: True
    bot._get_last_position_change_anchors = dict
    bot._record_market_snapshot_surface = lambda *_args: None
    bot.market_snapshot_provider = _RecordingProvider(quotes)
    return _preparation(instance, quotes, minute=now // 60_000)


@pytest.mark.asyncio
async def test_midwindow_quotes_plan_without_market_deferral(monkeypatch):
    instance, wave, _, now, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    state = _churn_state(bot)
    quotes = _quotes(("A", "B"), now - 7_500)
    preparation = _prepare_plan(instance, now, quotes)

    async def consume(*_args, **_kwargs):
        return instance.ordinary_receipts()

    async def reconcile(*_args):
        return [], []

    instance._consume_ordinary_candles = consume
    bot._reconcile_prepared_ordinary = reconcile
    instance._freeze_ordinary_plan = lambda *_args: ([], [], object(), wave)
    result = await instance._plan_with_current_account(
        preparation, instance._ordinary_account_cohort()
    )

    assert result[:2] == ([], [])
    assert state.history_by_symbol["A"]
    assert state.reset_count == 0
    bot._emit_order_churn_evidence_event.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    ["prepared_market_inputs_unavailable", "prepared_strategy_inputs_expired"],
)
async def test_benign_preplan_deferral_keeps_churn_history(monkeypatch, reason):
    instance, _, _, now, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    state = _churn_state(bot)
    quotes = _quotes(("A", "B"), now - 10_001)
    preparation = _prepare_plan(instance, now, quotes)
    if reason == "prepared_strategy_inputs_expired":
        preparation = hsl_live._OrdinaryPreparation(
            preparation.account,
            SimpleNamespace(symbols=["A", "B"], allow_quote_retry=True),
            preparation.strategy_minute - 1,
            {},
            _quotes(("A", "B"), now),
        )

        async def unused(*_args, **_kwargs):
            raise AssertionError("expired strategy must not fetch quotes")

        bot._get_ordinary_market_snapshots = unused
        with pytest.raises(hsl_live.OrdinaryPlanDeferred) as exc:
            await instance._reacquire_prepared_quotes(preparation)
    else:
        with pytest.raises(hsl_live.OrdinaryPlanDeferred) as exc:
            await instance._plan_with_current_account(
                preparation, instance._ordinary_account_cohort()
            )

    assert exc.value.reason == reason
    assert exc.value.preserves_churn_history
    assert state.history_by_symbol["A"]
    assert state.reset_count == 0
    bot._emit_order_churn_evidence_event.assert_not_called()


@pytest.mark.asyncio
async def test_quote_reacquire_outage_keeps_churn_history(monkeypatch):
    instance, _, _, now, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    state = _churn_state(bot)
    preparation = _preparation(
        instance, _quotes(("A", "B"), now), minute=now // 60_000
    )
    bot._completed_candle_health_now_ms = lambda: now

    async def unavailable(*_args, **_kwargs):
        raise MarketSnapshotUnavailable("quotes unavailable")

    bot._get_ordinary_market_snapshots = unavailable
    with pytest.raises(hsl_live.OrdinaryPlanDeferred) as exc:
        await instance._reacquire_prepared_quotes(preparation)

    assert exc.value.reason == "prepared_market_inputs_unavailable"
    assert state.history_by_symbol["A"]
    assert state.reset_count == 0


@pytest.mark.asyncio
async def test_account_divergence_still_resets_churn_history(monkeypatch):
    instance, _, _, now, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    state = _churn_state(bot)
    preparation = _prepare_plan(instance, now, _quotes(("A", "B"), now))
    bot.positions["A"]["long"]["size"] = 9

    with pytest.raises(hsl_live.OrdinaryPlanDeferred) as exc:
        await instance._plan_with_current_account(
            preparation, instance._ordinary_account_cohort()
        )

    assert exc.value.reason == "account_facts_changed_during_preparation"
    assert not exc.value.preserves_churn_history
    assert not state.history_by_symbol
    assert state.reset_count == 1
    bot._emit_order_churn_evidence_event.assert_called_once()
    assert bot._emit_order_churn_evidence_event.call_args.kwargs["reset"] is True


@pytest.mark.asyncio
async def test_planning_exception_still_resets_churn_history(monkeypatch):
    instance, _, _, now, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    state = _churn_state(bot)
    preparation = _prepare_plan(instance, now, _quotes(("A", "B"), now))

    async def boom(*_args, **_kwargs):
        raise RuntimeError("planner unavailable")

    instance._consume_ordinary_candles = boom
    with pytest.raises(RuntimeError, match="planner unavailable"):
        await instance._plan_with_current_account(
            preparation, instance._ordinary_account_cohort()
        )

    assert not state.history_by_symbol
    assert state.reset_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "preserves"),
    [
        ("prepared_market_inputs_unavailable", True),
        ("prepared_strategy_inputs_expired", True),
        ("account_facts_changed_during_preparation", False),
    ],
)
async def test_calc_orders_deferral_resets_churn_only_on_divergence(reason, preserves):
    symbol = "BTC/USDT:USDT"
    state = OrderChurnGateState()
    state.history_by_symbol[symbol] = deque([object()])
    emit = Mock()
    bot = SimpleNamespace(
        exchange="okx",
        active_symbols=[symbol],
        _order_churn_gate_state=state,
        _emit_order_churn_evidence_event=emit,
        calc_ideal_orders=AsyncMock(side_effect=hsl_live.OrdinaryPlanDeferred(reason)),
    )

    with pytest.raises(hsl_live.OrdinaryPlanDeferred):
        await reconciler.calc_orders_to_cancel_and_create(bot)

    assert bool(state.history_by_symbol) is preserves
    assert state.reset_count == (0 if preserves else 1)
    if preserves:
        emit.assert_not_called()
    else:
        emit.assert_called_once()
