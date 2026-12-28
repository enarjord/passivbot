"""Offline acquisition clocks retain receipt identity and actual UTC freshness."""

import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from live.hsl_candles import Sources, CandleSourceReader
from live.hsl_inputs import capture_candles
from live.hsl_live import Owner
from live.hsl_runtime import capture, observe_fills
from live.market_snapshot import MarketSnapshot
from tools.run_fake_live import _FakeHslFactClocks, _refuse_unsettled_fake_bar
from test_hsl_runtime import NOW, SYMBOL, bot


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pending_surface,required_fills,confirms,expected_passes",
    [("balance", False, True, 2), ("positions", False, True, 2),
     ("open_orders", False, True, 2), ("fills", True, True, 2),
     ("fills", False, True, 1), ("balance", False, False, 1)],
)
async def test_fake_success_waits_only_unmet_account_or_required_fill_confirmations(
    monkeypatch, pending_surface, required_fills, confirms, expected_passes
):
    from live import hsl_live
    from live.freshness import FreshnessLedger
    from tools.run_fake_live import _run_fake_cycle_ready

    ledger = FreshnessLedger()
    ledger.begin_epoch()
    for surface in ("balance", "positions", "open_orders", "fills"):
        ledger.stamp(surface, now_ms=NOW)
    value = SimpleNamespace(
        _ensure_freshness_ledger=lambda: ledger,
        _authoritative_pending_confirmations={pending_surface: 2 if confirms else 1},
        _staged_planner_required_surfaces=lambda **kwargs: {"fills"} if required_fills else set(),
    )
    instance = Owner(value)
    calls = []

    async def cycle():
        calls.append(True)
        if len(calls) == 2:
            ledger.begin_epoch()
            ledger.stamp(pending_surface, now_ms=NOW)
        return dict(updated=True, ordinary_executed=True, protective_work=True)

    instance.cycle = cycle
    monkeypatch.setattr(hsl_live, "owner", lambda unused: instance)
    result = await _run_fake_cycle_ready(value)
    assert result["passes"] == len(calls) == expected_passes
    assert result["protective_work"]
    assert not result.get("confirmation_pending", False)


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["balance", "positions", "open_orders", "fills"])
async def test_fake_confirmation_cap_cannot_advance_market_bar(monkeypatch, surface, tmp_path):
    from live import hsl_live
    from live.freshness import FreshnessLedger
    from tools.run_fake_live import _run_fake_cycle_ready

    ledger = FreshnessLedger()
    value = SimpleNamespace(
        _ensure_freshness_ledger=lambda: ledger,
        _authoritative_pending_confirmations={surface: 1},
        _staged_planner_required_surfaces=lambda **kwargs: {"fills"},
    )
    instance = Owner(value)
    calls = []

    async def cycle():
        calls.append(True)
        return dict(updated=True, ordinary_executed=True, protective_work=True)

    instance.cycle = cycle
    monkeypatch.setattr(hsl_live, "owner", lambda unused: instance)
    result = await _run_fake_cycle_ready(value)
    assert result["passes"] == len(calls) == 8
    assert result["protective_work"] and result["confirmation_pending"]
    assert not result["input_acquisition_pending"]
    with pytest.raises(RuntimeError, match="confirmation pending"):
        _refuse_unsettled_fake_bar(result, [result], tmp_path / "snapshots")
    incomplete = json.loads((tmp_path / "incomplete.json").read_text())
    assert incomplete["reason"] == "confirmation_pending"
    assert not incomplete["market_clock_advanced_after_pending"]


@pytest.mark.asyncio
async def test_final_wait_rechecks_confirmation_requested_by_finished_read(monkeypatch, tmp_path):
    from live import hsl_live
    from live.freshness import FreshnessLedger
    from passivbot import Passivbot
    from tools.run_fake_live import _run_fake_cycle_ready

    ledger = FreshnessLedger()
    value = SimpleNamespace(
        _ensure_freshness_ledger=lambda: ledger,
        _authoritative_pending_confirmations={},
        _staged_planner_required_surfaces=lambda **kwargs: set(),
    )
    instance = Owner(value)
    calls = []

    async def late_read():
        Passivbot._request_authoritative_confirmation(value, {"positions"})

    async def cycle():
        calls.append(True)
        if len(calls) == 8:
            instance._source_task = asyncio.create_task(late_read())
        return dict(updated=True, ordinary_executed=False, protective_work=True)

    instance.cycle = cycle
    monkeypatch.setattr(hsl_live, "owner", lambda unused: instance)
    result = await _run_fake_cycle_ready(value)
    assert len(calls) == 8 and instance._source_task.done()
    assert value._authoritative_pending_confirmations == {"positions": 1}
    assert not result["input_acquisition_pending"]
    assert result["confirmation_pending"] and result["protective_work"]
    with pytest.raises(RuntimeError, match="confirmation pending"):
        _refuse_unsettled_fake_bar(result, [result], tmp_path / "snapshots")


@pytest.mark.parametrize("kind", ["quote", "candle", "fill_start", "fill_end"])
def test_receipt_identity_distinguishes_equal_utc_reads_in_different_fake_bars(kind):
    clocks = _FakeHslFactClocks()
    old = MarketSnapshot(SYMBOL, 100., 100., 100., NOW, "fake")
    new = replace(old)
    clocks.record(kind, old, (NOW,), NOW-60_000)
    clocks.record(kind, new, (NOW,), NOW)
    assert clocks.project(kind, old, NOW) == NOW-60_000
    assert clocks.project(kind, new, NOW) == NOW
    with pytest.raises(ValueError, match="retime"):
        clocks.record(kind, old, (NOW,), NOW)
    with pytest.raises(ValueError, match="unknown"):
        clocks.project(kind, replace(old), NOW)
    with pytest.raises(ValueError, match="unknown"):
        clocks.project(kind, old, NOW+1)


def test_capture_projection_keeps_old_facts_fixed_and_quote_ttl_in_actual_utc():
    value = bot()
    value.get_exchange_time = lambda: NOW
    clocks = _FakeHslFactClocks()
    quote = MarketSnapshot(SYMBOL, 100., 100., 100., NOW-1000, "fake")
    tape = capture_candles([
        dict(ts=NOW-120_000, o=100., h=100., l=100., c=100.)
    ], minutes=1, observed_at=NOW-1000)
    source = Sources((tape,), (), 0)
    value._hsl_fill_observation = observe_fills(value, (NOW-1002, NOW-1000))
    receipt = value._hsl_fill_observation
    clocks.record("quote", quote, (quote.fetched_ms,), NOW-60_000)
    clocks.record("candle", tape, (NOW-1000,), NOW-60_000)
    clocks.record("fill_start", receipt, (NOW-1002,), NOW-60_000)
    clocks.record("fill_end", receipt, (NOW-1000,), NOW-60_000)

    def read(utc):
        requests, missing = capture(
            value, {SYMBOL: quote}, {SYMBOL: source},
            symbols={"long": [SYMBOL], "short": []}, now_ms=NOW,
            utc_now_ms=utc, max_current_age_ms=120_000,
            observation_clock_offset_ms=NOW-utc,
            account_clock_projector=lambda *args: NOW,
            fact_clock_projector=clocks.project, use_observed_fills=True,
        )
        assert not missing and len(requests) == 1
        return requests[0]

    first, second = read(NOW+1), read(NOW+2)
    assert first.metadata == second.metadata
    pair = json.loads(first.metadata)["snapshot"]["pairs"][0]
    assert pair["mark_at"] == pair["fills_at"] == NOW-60_000
    assert first.mark_observed_ms == second.mark_observed_ms == (NOW-1000,)
    assert tape.available_at == NOW-1000
    requests, missing = capture(
        value, {SYMBOL: quote}, {SYMBOL: source},
        symbols={"long": [SYMBOL], "short": []}, now_ms=NOW,
        utc_now_ms=NOW, max_current_age_ms=2000,
        fact_clock_projector=clocks.project, account_clock_projector=lambda *args: NOW,
    )
    assert not requests
    assert len(missing) == 1 and missing[0].reason == "current_mark_unavailable"
    # A projector is not a UTC freshness renewal.
    for surface in ("balance", "positions"):
        value._ensure_freshness_ledger().stamp(surface, now_ms=NOW+121_000)
    _, missing = capture(
        value, {SYMBOL: quote}, {SYMBOL: source},
        symbols={"long": [SYMBOL], "short": []}, now_ms=NOW,
        utc_now_ms=NOW+121_000, max_current_age_ms=120_000,
        fact_clock_projector=clocks.project, account_clock_projector=lambda *args: NOW,
    )
    assert len(missing) == 1 and missing[0].reason == "current_mark_unavailable"


def test_capture_without_fact_hook_retains_utc_quote_admission_with_explicit_offset():
    value = bot()
    value.get_exchange_time = lambda: NOW + 1000
    quote = MarketSnapshot(SYMBOL, 100., 100., 100., NOW-100, "fake")
    requests, missing = capture(
        value, {SYMBOL: quote}, {},
        symbols={"long": [SYMBOL], "short": []}, now_ms=NOW+1000,
        utc_now_ms=NOW, max_current_age_ms=500,
        observation_clock_offset_ms=-1000,
        account_clock_projector=lambda *args: NOW+1000,
    )
    assert not missing and len(requests) == 1
    pair = json.loads(requests[0].metadata)["snapshot"]["pairs"][0]
    assert pair["mark_at"] == quote.fetched_ms - 1000
    assert NOW + 1000 - pair["mark_at"] > 500
    assert requests[0].mark_observed_ms == (quote.fetched_ms,)


@pytest.mark.parametrize("jitter", [0, 1])
def test_flat_capture_skew_uses_projected_receipts_only_when_hooked(jitter):
    value = bot()
    value.positions = {}
    value.get_exchange_time = lambda: NOW
    value._ensure_freshness_ledger().stamp("positions", now_ms=NOW-200-jitter)
    value._hsl_fill_observation = observe_fills(value, (NOW-201, NOW-200))
    receipt = value._hsl_fill_observation
    clocks = _FakeHslFactClocks()
    clocks.record("fill_start", receipt, (NOW-201,), NOW)
    clocks.record("fill_end", receipt, (NOW-200,), NOW)
    arguments = dict(
        symbols={"long": [SYMBOL], "short": []}, now_ms=NOW,
        utc_now_ms=NOW, max_current_age_ms=10_000,
        use_observed_fills=True, account_clock_projector=lambda *args: NOW,
    )
    projected, missing = capture(
        value, {}, {}, fact_clock_projector=clocks.project, **arguments
    )
    assert not missing and len(projected) == 1
    assert "snapshot_skew" not in projected[0].reasons
    original, missing = capture(value, {}, {}, **arguments)
    assert not missing and len(original) == 1
    assert ("snapshot_skew" in original[0].reasons) is bool(jitter)


@pytest.mark.asyncio
async def test_source_cohort_is_owned_before_a_scheduled_close_can_remove_exposure():
    value = bot()
    value.get_exchange_time = lambda: NOW
    instance = Owner(value)
    acquired = []

    async def acquire(symbol, *, allow_remote_fetch, **kwargs):
        acquired.append((symbol, allow_remote_fetch))
        return Sources((), (), 0)

    instance._reader = SimpleNamespace(acquire=acquire)
    capture(
        value, {}, instance.sources, symbols={"long": [], "short": []},
        now_ms=NOW, utc_now_ms=NOW, max_current_age_ms=10_000,
        on_source_symbols=instance.schedule_sources,
    )
    value.positions = {}
    await instance._source_task
    assert acquired == [(SYMBOL, False), (SYMBOL, True)]
    assert set(instance.sources) == {SYMBOL}


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", [.001, .020])
async def test_reader_records_each_actual_immutable_tape_after_a_delayed_read(delay):
    from test_hsl_candles import rows

    returned = rows(0, 1)

    async def get_candles(*args, **kwargs):
        await asyncio.sleep(delay)
        return returned

    clocks, receipts = _FakeHslFactClocks(), []

    def observe(tape):
        receipts.append(tape)
        clocks.record("candle", tape, (tape.available_at,), NOW)

    manager = SimpleNamespace(exchange=SimpleNamespace(timeframes={"1m": "1m"}),
                              get_candles=get_candles)
    reader = CandleSourceReader(manager, observation_clock=lambda: NOW-2,
                               receipt_observer=observe)
    result = await reader.acquire(SYMBOL, start=0, end=120_000,
                                  timeout_seconds=.25, allow_remote_fetch=False)
    assert len(receipts) == len(result.tapes) == 1
    assert receipts[0] is result.tapes[0]
    assert result.tapes[0].available_at == NOW-2
    assert clocks.project("candle", result.tapes[0], NOW-2) == NOW
    assert [c["close"] for c in result.payload()] == [100., 101.]


def test_inflight_input_refuses_market_advance_and_retains_explicit_partial_report(tmp_path):
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    summaries = [dict(timestamp=NOW, result="pending")]
    with pytest.raises(RuntimeError, match="cannot advance"):
        _refuse_unsettled_fake_bar(dict(input_acquisition_pending=True), summaries, snapshots)
    saved = json.loads((tmp_path / "incomplete.json").read_text())
    assert saved["step_summaries"] == summaries
    assert saved["market_clock_advanced_after_pending"] is False
    # Ordinary-only pending remains bounded and may service the next scenario step.
    _refuse_unsettled_fake_bar(dict(preparation_pending=True), summaries, snapshots)


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", [None, "source", "quote", "retired_quote", "provider", "reader"])
@pytest.mark.parametrize("raises", [False, True])
async def test_account_outage_cannot_bypass_an_owned_input_acquisition(channel, raises, tmp_path):
    from ccxt.base.errors import NetworkError
    from live.hsl_live import owner
    from tools.run_fake_live import _run_fake_cycle_ready

    async def unavailable(**kwargs):
        if raises:
            raise NetworkError("offline injected account outage")
        return False

    value = SimpleNamespace(config={"live": {}},
                            refresh_protective_authoritative_state=unavailable,
                            _staged_planner_required_surfaces=lambda **kwargs: set(),
                            _begin_live_event_cycle=lambda **kwargs: None)
    instance = owner(value)
    release = asyncio.Event()
    task = asyncio.create_task(release.wait()) if channel else None
    if channel == "source":
        instance._source_task = task
    elif channel == "quote":
        instance._quote_tasks[SYMBOL] = task
    elif channel == "retired_quote":
        instance._discard_quote_tasks.add(task)
    elif channel == "provider":
        value.market_snapshot_provider = SimpleNamespace(_fetch_task=task)
    elif channel == "reader":
        instance._reader = CandleSourceReader(value)
        instance._reader._pending[SYMBOL] = task
    try:
        result = await asyncio.wait_for(_run_fake_cycle_ready(value), 4.)
        assert result["updated"] is False
        if raises:
            assert result["current_io_unavailable"]
            assert "ordinary_executed" not in result
        if channel:
            assert result["input_acquisition_pending"]
            assert result["passes"] == 8
            with pytest.raises(RuntimeError, match="cannot advance"):
                _refuse_unsettled_fake_bar(result, [result], tmp_path / "snapshots")
        else:
            assert result["passes"] == 1
            _refuse_unsettled_fake_bar(result, [result], None)
    finally:
        release.set()
        if task is not None:
            await task


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["reader", "provider"])
async def test_final_wait_inspects_a_new_underlying_read_after_its_wrapper_finishes(
    monkeypatch, channel, tmp_path
):
    from live import hsl_live
    from tools.run_fake_live import _run_fake_cycle_ready

    calls, children = 0, []
    release = asyncio.Event()
    reader = SimpleNamespace(_pending={})
    provider = SimpleNamespace(_symbol_fetch_tasks={})

    async def wrapper():
        child = asyncio.create_task(release.wait())
        children.append(child)
        if channel == "reader":
            reader._pending[SYMBOL] = child
        else:
            provider._symbol_fetch_tasks[SYMBOL] = child

    async def cycle():
        nonlocal calls
        calls += 1
        if calls == 8:
            instance._source_task = asyncio.create_task(wrapper())
        return dict(updated=True, ordinary_executed=False)

    instance = SimpleNamespace(
        cycle=cycle, _ordinary=None, _source_task=None,
        _quote_tasks={}, _discard_quote_tasks=set(), _reader=reader,
        required_fill_facts=lambda: None,
    )
    monkeypatch.setattr(hsl_live, "owner", lambda bot: instance)
    value = SimpleNamespace(market_snapshot_provider=provider)
    try:
        result = await _run_fake_cycle_ready(value)
        assert calls == 8 and instance._source_task.done()
        assert len(children) == 1 and not children[0].done()
        assert result["input_acquisition_pending"]
        with pytest.raises(RuntimeError, match="cannot advance"):
            _refuse_unsettled_fake_bar(result, [result], tmp_path / "snapshots")
    finally:
        release.set()
        await asyncio.gather(*children)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["observed", "failed", "stalled"])
async def test_fake_startup_settles_market_fill_read_before_warmup(tmp_path, outcome):
    from tools.run_fake_live import _start_fake_bot

    instance = SimpleNamespace(_quote_tasks={}, _discard_quote_tasks=set())
    bot = SimpleNamespace(_hsl_live=instance)
    release = asyncio.Event()
    phases = []

    async def read():
        await release.wait()
        if outcome == "failed":
            raise ValueError("bad fill receipt")
        phases.append("observed")

    async def init_markets():
        instance._fill_task = asyncio.create_task(read())
        if outcome != "stalled":
            release.set()

    async def start_bot():
        await bot.init_markets()
        phases.append("warmup")

    bot.init_markets, bot.start_bot = init_markets, start_bot
    try:
        if outcome == "observed":
            await _start_fake_bot(bot, None)
            assert phases == ["observed", "warmup"]
        elif outcome == "failed":
            with pytest.raises(ValueError, match="bad fill receipt"):
                await _start_fake_bot(bot, None)
            assert not phases
        else:
            with pytest.raises(RuntimeError, match="cannot advance"):
                await _start_fake_bot(bot, tmp_path / "snapshots")
            assert not phases and not instance._fill_task.done()
            incomplete = json.loads((tmp_path / "incomplete.json").read_text())
            assert incomplete["reason"] == "input_acquisition_pending"
        assert bot.init_markets is init_markets
    finally:
        release.set()
        await asyncio.gather(instance._fill_task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["source", "source_cache", "provider"])
@pytest.mark.parametrize("finishes", [False, True])
async def test_skipped_initial_cycle_settles_or_refuses_boot_inputs_without_trading(
    monkeypatch, channel, finishes, tmp_path
):
    from exchanges.fake import FakeCCXTClient
    from tools import run_fake_live as runner
    from test_run_fake_live import _scenario

    release, reads, trading = asyncio.Event(), [], []

    async def read():
        reads.append(True)
        if not finishes:
            await release.wait()

    task = asyncio.create_task(read())
    instance = SimpleNamespace(_quote_tasks={}, _discard_quote_tasks=set())
    provider = SimpleNamespace(_fetch_task=task if channel == "provider" else None)
    if channel == "source":
        instance._source_task = task
    elif channel == "source_cache":
        instance._source_cache_task = task
    value = SimpleNamespace(_hsl_live=instance, market_snapshot_provider=provider)
    client = FakeCCXTClient(_scenario())
    initial_index = client.current_index

    async def cycle(bot):
        assert task.done() and client.current_index == initial_index+1
        trading.append(True)
        return dict(updated=True, ordinary_executed=True)

    monkeypatch.setattr(runner, "_run_fake_cycle", cycle)
    try:
        if finishes:
            result = await runner._run_fake_bot(
                value, client, 1, run_initial_cycle=False
            )
            assert len(result) == len(trading) == 1
        else:
            with pytest.raises(RuntimeError, match="cannot advance"):
                await runner._run_fake_bot(
                    value, client, 1, snapshot_dir=tmp_path / "snapshots",
                    run_initial_cycle=False,
                )
            assert client.current_index == initial_index and not trading
            assert json.loads((tmp_path / "incomplete.json").read_text())["step_summaries"] == []
        assert reads == [True]
    finally:
        release.set()
        await task


@pytest.mark.asyncio
async def test_fake_quote_cache_requires_both_original_utc_and_original_scenario_freshness():
    from ccxt.base.errors import NetworkError
    from exchanges.fake import FakeCCXTClient
    from live.market_snapshot import MarketSnapshotProvider, MarketSnapshotUnavailable
    from tools.run_fake_live import _install_runtime_overrides
    from test_run_fake_live import _scenario
    from utils import utc_ms

    calls = []

    async def broken_fetch():
        calls.append(True)
        raise NetworkError("offline injected quote outage")

    client = FakeCCXTClient(_scenario())
    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=broken_fetch)
    value = SimpleNamespace(cca=client, market_snapshot_provider=provider,
                            _record_authoritative_surface=lambda *args: None)
    _install_runtime_overrides(value, {})
    symbol, actual_utc = client.symbols[0], int(utc_ms())
    ticker = dict(last=100., bid=100., ask=100.)
    first_bar = client.now_ms
    old = provider._snapshot_from_ticker(symbol, ticker, fetched_ms=actual_utc)
    provider._cache[symbol] = old
    assert provider.get_cached(symbol, now_ms=actual_utc, max_age_ms=1000) is old
    client.now_ms += 60_000
    assert provider.get_cached(symbol, now_ms=actual_utc, max_age_ms=1000) is None
    with pytest.raises((NetworkError, MarketSnapshotUnavailable)):
        await provider.get_snapshots([symbol], max_age_ms=1000)
    assert calls == [True]
    assert value._hsl_fact_clock_projector("quote", old, old.fetched_ms) == first_bar
    # Equal UTC millisecond does not identify a new synthetic-bar receipt.
    new = provider._snapshot_from_ticker(symbol, ticker, fetched_ms=actual_utc)
    provider._cache[symbol] = new
    assert new is not old and new.fetched_ms == old.fetched_ms
    assert provider.get_cached(symbol, now_ms=actual_utc, max_age_ms=1000) is new
    assert value._hsl_fact_clock_projector("quote", new, new.fetched_ms) == client.now_ms
    assert provider.get_cached(symbol, now_ms=actual_utc+1001, max_age_ms=1000) is None
    provider.begin_shutdown()
    await provider.wait_pending()


def test_fake_retry_clock_moves_only_required_deadlines_and_respects_per_bar_cap():
    from exchanges.fake import FakeCCXTClient
    from live.hsl_live import owner
    from tools.run_fake_live import _install_runtime_overrides
    from test_run_fake_live import _scenario

    client = FakeCCXTClient(_scenario())
    value = SimpleNamespace(cca=client, _record_authoritative_surface=lambda *args: None)
    _install_runtime_overrides(value, {})
    instance = owner(value)
    beginning = instance._schedule_clock()
    instance._next_history = beginning + 5.
    instance.required_fill_facts = lambda: None
    for _ in range(4):
        value._advance_fake_hsl_readiness(instance)
    assert instance._schedule_clock() == beginning
    instance.required_fill_facts = lambda: ((), False)
    for _ in range(5):
        instance._next_history = instance._schedule_clock() + 5.
        value._advance_fake_hsl_readiness(instance)
    assert instance._schedule_clock() == beginning + 15.
    assert client.now_ms / 1000. == beginning


@pytest.mark.asyncio
@pytest.mark.parametrize("crosses_bar", [False, True])
async def test_fill_projection_requires_the_actual_new_same_bar_observation(crosses_bar):
    from exchanges.fake import FakeCCXTClient
    from live.hsl_inputs import FillTape
    from live.hsl_runtime import FillObservation
    from tools.run_fake_live import _install_runtime_overrides
    from test_run_fake_live import _scenario

    client = FakeCCXTClient(_scenario())
    value = SimpleNamespace(cca=client, _record_authoritative_surface=lambda *args: None)
    created = []

    async def actual_refresh(**kwargs):
        receipt = FillObservation(object(), 0, FillTape((), ()), (NOW, NOW))
        value._hsl_fill_observation = receipt
        created.append(receipt)
        if crosses_bar:
            client.now_ms += 60_000
        return True

    value.update_pnls = actual_refresh
    _install_runtime_overrides(value, {})
    initial = client.now_ms
    if crosses_bar:
        with pytest.raises(ValueError, match="crossed an unsettled"):
            await value.update_pnls(source="hsl")
        with pytest.raises(ValueError, match="unknown"):
            value._hsl_fact_clock_projector("fill_end", created[0], NOW)
    else:
        assert await value.update_pnls(source="hsl")
        client.now_ms += 60_000
        assert await value.update_pnls(source="hsl")
        for index, receipt in enumerate(created):
            for kind in ("fill_start", "fill_end"):
                assert value._hsl_fact_clock_projector(kind, receipt, NOW) == initial + index*60_000


@pytest.mark.asyncio
async def test_late_sources_coalesce_without_replacing_current_receipts_or_pacing():
    clock = [0.0]
    value = bot()
    value.get_exchange_time = lambda: NOW
    instance = Owner(value)
    instance._schedule_clock = lambda: clock[0]
    started, release = asyncio.Event(), asyncio.Event()
    reads = []

    async def acquire(symbol, *, allow_remote_fetch, **kwargs):
        reads.append((symbol, allow_remote_fetch))
        if allow_remote_fetch and not release.is_set():
            started.set()
            await release.wait()
        return Sources((), (), 0)

    instance._reader = SimpleNamespace(acquire=acquire, can_overlap_batches=lambda: True)
    instance.schedule_sources(["A", "B"])
    task = instance._source_task
    await asyncio.wait_for(started.wait(), 1)
    assert set(instance.sources) == {"A", "B"}
    clock[0] = 9.0
    instance.schedule_sources(["A", "C"])
    cache_task = instance._source_cache_task
    instance.schedule_sources(["A", "C", "D"])
    assert instance._source_cache_task is cache_task
    await cache_task
    instance.schedule_sources(["A", "C", "D"])
    await instance._source_cache_task
    assert instance._source_task is task and not task.done()
    assert reads == [
        ("A", False), ("B", False), ("A", True), ("C", False), ("D", False)
    ]
    release.set()
    await task
    assert reads[5:] == [("B", True)]
    receipt = instance.sources["A"]
    clock[0] = 59.9
    for _ in range(3):
        instance.schedule_sources(["A", "C", "D"])
        await instance._source_cache_task
    assert set(instance.sources) == {"A", "C", "D"}
    assert instance.sources["A"] is receipt
    assert len(reads) == 6
    clock[0] = 60.0
    instance.schedule_sources(["A", "C", "D"])
    await instance._source_task
    assert reads[6:] == [("A", True), ("C", True), ("D", True)]
    instance.schedule_sources([])
    assert instance._next_sources == 120.0


def test_source_projection_precedes_permission_filter_and_tracks_current_tape():
    from test_hsl_inputs import event
    from live.hsl_runtime import history_start_ms

    value = bot()
    value.get_exchange_time = lambda: NOW
    start = history_start_ms(value, NOW)
    events = [
        event(id="old", symbol="OLD", timestamp=start - 1),
        event(id="current", symbol="CURRENT", timestamp=start),
        event(id="later", symbol="FUTURE", timestamp=NOW + 1),
        event(id="", symbol="UNDATED", timestamp=NOW),
    ]
    scans = []

    def get_events(*, start_ms):
        scans.append(start_ms)
        return events

    value._pnls_manager.get_events = get_events
    value._hsl_fill_observation = observe_fills(value, (NOW - 10, NOW))
    value.open_orders = {"ORDER": [{"position_side": "long"}]}
    cohorts = []

    def project():
        capture(
            value, {}, {}, symbols={"long": ["FLAT"], "short": []},
            now_ms=NOW, utc_now_ms=NOW, max_current_age_ms=10_000,
            target=("FLAT", "long"), use_observed_fills=True,
            on_source_symbols=cohorts.append,
        )

    project()
    events[1] = replace(events[1], symbol="CORRECTED")
    project()
    events[1] = replace(events[1], timestamp=start - 1)
    project()
    assert cohorts == [[SYMBOL, "CURRENT"], [SYMBOL, "CORRECTED"], [SYMBOL]]
    assert scans == [start] * 4


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
async def test_cached_exit_can_revoke_queued_entry_during_unrelated_remote_read(monkeypatch, side):
    import utils
    from test_hsl_inputs import event

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    minute = 60_000
    fills = []
    value = bot(side=side, events=fills)
    value.get_exchange_time = lambda: NOW
    value.positions = {}
    value.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": {SYMBOL}}
    value._live_market_snapshot_max_age_ms = lambda: 10_000
    value.config["bot"][side]["risk"]["hsl"].update(
        drawdown_fraction_ema_span_minutes=12.0, cooldown_after_red_minutes=10.0,
    )
    for surface in ("balance", "positions", "open_orders"):
        value._ensure_freshness_ledger().stamp(surface, now_ms=NOW)
    owner = Owner(value)
    started, release = asyncio.Event(), asyncio.Event()
    reads = []
    sign = 1 if side == "long" else -1
    price = 100.0 - sign * 10

    async def read(symbol, **kwargs):
        reads.append((symbol, kwargs["allow_remote_fetch"]))
        if kwargs["allow_remote_fetch"]:
            started.set()
            await release.wait()
        if symbol != SYMBOL:
            return []
        rows = []
        for i in range(26, 0, -1):
            p = price if i < 25 else 100.0
            rows.append(dict(ts=NOW - i * minute, o=p, h=p, l=p, c=p))
        return rows

    value.cm = SimpleNamespace(exchange=SimpleNamespace(timeframes={"1m": 1}), get_candles=read)
    owner.schedule_sources(["OTHER"])
    try:
        await asyncio.wait_for(started.wait(), 1)
        for key, minutes, qty, px, pnl in (
            ("open", 25, sign * 10, 100.0, 0.0),
            ("exit", 1, -sign * 10, price, -100.0),
        ):
            fills.append(event(
                id=key, timestamp=NOW - minutes * minute + 100, position_side=side,
                qty=qty, price=px, pnl=pnl, side="buy" if qty > 0 else "sell",
                c_mult=1.0, fee_paid=0.0, pb_order_type="",
            ))
        value._hsl_fill_observation = observe_fills(value, (NOW, NOW))
        wave = owner.capture(on_source_symbols=owner.schedule_sources)
        order = dict(symbol=SYMBOL, position_side=side)
        owner.bind(wave, (), [order])
        assert wave.permission(SYMBOL, side)[0] == "normal"
        assert owner.admit(order)
        await asyncio.wait_for(owner._source_cache_task, 1)
        assert not owner._source_task.done()
        assert reads == [("OTHER", False), ("OTHER", True), (SYMBOL, False)]
        assert owner.capture().permission(SYMBOL, side)[0] == "halted"
        assert not owner.admit(order)
    finally:
        release.set()
        await asyncio.gather(*owner.pending_tasks())


def test_new_cache_members_follow_held_then_latest_in_window_fill_across_sides():
    from test_hsl_inputs import event

    # The most recent valid observation is on the other side. Neither
    # list order nor a future observation gives the older symbol priority.
    value = bot(events=[
        event(id="a", symbol="AAA", timestamp=NOW - 30),
        event(id="future", symbol="AAA", timestamp=NOW + 1),
        event(id="z", symbol="ZZZ", timestamp=NOW - 40),
        event(id="short", symbol="ZZZ", timestamp=NOW - 10, position_side="short"),
        event(id="old", symbol="ZZZ", timestamp=NOW - 50, position_side="short"),
    ])
    cohorts = []
    capture(
        value, {}, {}, symbols={"long": [], "short": []}, now_ms=NOW,
        utc_now_ms=NOW, max_current_age_ms=10_000, on_source_symbols=cohorts.append,
    )
    assert cohorts == [[SYMBOL, "ZZZ", "AAA"]]


@pytest.mark.asyncio
async def test_cache_failure_is_owned_while_remote_refresh_is_blocked():
    value = bot()
    value.get_exchange_time = lambda: NOW
    owner = Owner(value)
    started = asyncio.Event()

    async def read(symbol, **kwargs):
        if kwargs["allow_remote_fetch"]:
            started.set()
            await asyncio.Event().wait()
        if symbol == "NEW":
            raise ValueError("broken local producer")
        return []

    value.cm = SimpleNamespace(exchange=SimpleNamespace(timeframes={"1m": 1}), get_candles=read)
    owner.schedule_sources(["OLD"])
    try:
        await asyncio.wait_for(started.wait(), 1)
        owner.schedule_sources(["OLD", "NEW"])
        assert owner._source_cache_task in owner.pending_tasks()
        await asyncio.wait([owner._source_cache_task], timeout=1)
        with pytest.raises(ValueError, match="broken local producer"):
            owner.poll_inputs()
        with pytest.raises(ValueError, match="broken local producer"):
            owner.schedule_sources([])
    finally:
        tasks = owner.pending_tasks()
        owner.cancel_inputs()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert not owner.pending_tasks()


@pytest.mark.asyncio
async def test_partial_busy_refresh_keeps_only_the_busy_tape_and_its_original_clock():
    from test_hsl_candles import rows

    value = bot()
    value.get_exchange_time = lambda: NOW
    owner = Owner(value)
    old = capture_candles(rows(4), minutes=1, observed_at=300_000)
    stale = capture_candles(rows(0), minutes=5, observed_at=300_000)
    previous = Sources((old, stale), (), 0)
    owner.sources[SYMBOL] = previous
    previous_native = previous.native_source
    fresh = capture_candles(rows(0), minutes=5, observed_at=300_001)

    async def acquire(symbol, **kwargs):
        return Sources((fresh,), (), 1, cache_busy_minutes=(1,))

    owner._reader = SimpleNamespace(acquire=acquire)
    await owner._read_sources([SYMBOL], remote=True)
    updated = owner.sources[SYMBOL]
    assert updated.tapes == (fresh, old)
    assert updated.tapes[1] is old
    assert updated.native_source is not previous_native
    grid, _, reasons = updated.native_source.project(0, 300_000)
    assert set(grid.values().values()) == {104.0}
    assert "coarse_candle" not in reasons
    assert "coarse_candle" in updated.native_source.project(0, 300_001)[2]
    assert "coarse_candle" in previous_native.project(0, 300_000)[2]


@pytest.mark.asyncio
@pytest.mark.parametrize("arrival", ["during_first", "between", "during_second"])
async def test_resistant_remote_reads_cannot_consume_local_attempt_or_erase_cached_tapes(
    arrival,
):
    value = bot()
    value.get_exchange_time = lambda: NOW
    owner = Owner(value)
    owner._schedule_clock = lambda: 0.0
    release, started, second = asyncio.Event(), asyncio.Event(), asyncio.Event()
    first_done = asyncio.Event()
    overlap_first = arrival == "during_first"
    calls = []

    async def read(symbol, *, allow_remote_fetch, **kwargs):
        calls.append((symbol, allow_remote_fetch))
        if symbol == "A" and allow_remote_fetch:
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
        if (symbol == "B" and allow_remote_fetch and arrival == "during_second") or (
            symbol == "C" and overlap_first
        ):
            second.set()
            await release.wait()
        return [dict(ts=NOW - 3_600_000, o=1, h=1, l=1, c=1)]

    class Reader(CandleSourceReader):
        async def acquire(self, symbol, **kwargs):
            if symbol == "A" and kwargs["allow_remote_fetch"]:
                kwargs["timeout_seconds"] = 0.05
            result = await super().acquire(symbol, **kwargs)
            if symbol == "A" and kwargs["allow_remote_fetch"]:
                if arrival == "between":
                    # Schedule the new cache batch just before B requests
                    # the same four slots left by A's resistant reads.
                    owner.schedule_sources(["A", "B", "C"])
                first_done.set()
            return result

    manager = SimpleNamespace(exchange=None, get_candles=read)
    reader = owner._reader = Reader(manager, observation_clock=lambda: NOW)
    cohort = ["A", "B"]
    owner.schedule_sources(cohort)
    try:
        await asyncio.wait_for(started.wait(), 1)
        original = owner.sources["A"].tapes
        assert len(original) == 4
        if arrival == "during_second":
            await asyncio.wait_for(second.wait(), 1)
        if arrival != "between":
            owner.schedule_sources([*cohort, "C"])
        if overlap_first:
            await asyncio.wait_for(second.wait(), 1)
            await asyncio.wait_for(first_done.wait(), 1)
            assert all(a is b for a, b in zip(original, owner.sources["A"].tapes, strict=True))
            assert owner.sources["A"].failures
        else:
            await asyncio.wait_for(first_done.wait(), 1)
            await asyncio.wait_for(owner._source_cache_task, 1)
            assert "C" not in owner.sources
        if arrival != "between":
            assert reader.pending_reads == 8
    finally:
        release.set()
        await asyncio.gather(*owner.pending_tasks())
    owner.schedule_sources([*cohort, "C"])
    await owner._source_cache_task
    assert len(owner.sources["C"].tapes) == 4
    assert calls.count(("B", True)) == 4
    assert calls.count(("C", False)) == 4
    assert ("C", True) not in calls
    assert reader.pending_reads == 0
