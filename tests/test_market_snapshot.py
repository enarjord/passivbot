import asyncio
import logging

import pytest

from market_snapshot import MarketSnapshotProvider
from live.market_snapshot import MarketSnapshotUnavailable
from utils import utc_ms


@pytest.mark.asyncio
async def test_cached_snapshots_preserve_quote_identity_and_require_complete_fresh_cohort(
    monkeypatch,
):
    from dataclasses import replace
    from live import market_snapshot

    now = [10_000]
    calls = []
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: now[0])

    async def fetch():
        calls.append(True)
        return {
            "A": {"bid": 99.0, "ask": 101.0, "last": 100.0, "timestamp": 9_900},
            "B": {"bid": 199.0, "ask": 201.0, "last": 200.0},
        }

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    assert provider.get_cached_snapshots([], max_age_ms=5_000) == {}
    first = await provider.get_snapshots(["A", "B"], max_age_ms=5_000)
    now[0] += 5_000
    cached = provider.get_cached_snapshots(["B", "A", "B", ""], max_age_ms=5_000)
    assert list(cached) == ["B", "A"]
    assert cached["A"] is first["A"] and cached["B"] is first["B"]
    assert cached["A"].fetched_ms == 10_000 and cached["A"].exchange_timestamp_ms == 9_900
    assert provider.get_cached_snapshots(["A", "missing"], max_age_ms=5_000) is None

    for bad_quote in (
        replace(first["B"], ask=198.0),
        replace(first["B"], fetched_ms=0),
        replace(first["B"], fetched_ms=-1),
        replace(first["B"], fetched_ms=now[0] + 1),
    ):
        provider._cache["B"] = bad_quote
        assert provider.get_cached_snapshots(["A", "B"], max_age_ms=5_000) is None
    provider._cache["B"] = first["B"]
    now[0] += 1
    assert provider.get_cached_snapshots(["A", "B"], max_age_ms=5_000) is None
    assert calls == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
async def test_cancelled_waiter_does_not_cancel_shared_quote_or_other_waiter(strategy):
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def fetch(*args):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    protection = asyncio.create_task(provider.get_snapshots(["A"]))
    ordinary = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    protection.cancel()
    with pytest.raises(asyncio.CancelledError):
        await protection
    release.set()
    assert (await ordinary)["A"].last == 100.0
    assert calls == 1
    assert provider._fetch_task is None and not provider._symbol_fetch_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize("outcome", ["success", "failure", "shutdown"])
async def test_abandoned_shared_quote_is_owned_until_completion_or_shutdown(
    strategy, outcome
):
    started, release = asyncio.Event(), asyncio.Event()

    async def fetch(*args):
        started.set()
        await release.wait()
        if outcome == "failure":
            raise OSError("synthetic offline failure")
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    waiter = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    shared = provider._fetch_task or next(iter(provider._symbol_fetch_tasks.values()))
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not shared.done()
    if outcome == "shutdown":
        provider.cancel_pending()
    else:
        release.set()
    await asyncio.wait({shared})
    await asyncio.sleep(0)  # provider completion callback, even without a waiter
    assert provider._fetch_task is None and not provider._symbol_fetch_tasks
    assert shared.cancelled() == (outcome == "shutdown")
    assert not shared._log_traceback  # an abandoned failure was retrieved


@pytest.mark.asyncio
async def test_hsl_quote_deadline_cannot_cancel_ordinary_shared_request():
    from time import monotonic
    from live.hsl_live import Owner
    from passivbot import Passivbot

    started, release = asyncio.Event(), asyncio.Event()

    async def fetch():
        started.set()
        await release.wait()
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    owner = Owner(bot)
    assert await owner.acquire_quotes({"A"}) == {}
    ordinary = asyncio.create_task(provider.get_snapshots(["A"]))
    await asyncio.sleep(0)
    owner._quote_started["A"] = monotonic() - 6.0
    assert await owner.acquire_quotes({"A"}) == {}
    await asyncio.sleep(0)
    assert not ordinary.done()
    release.set()
    assert (await ordinary)["A"].last == 100.0
    assert (await owner.acquire_quotes({"A"}))["A"].last == 100.0
    owner.cancel_inputs()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [False, True])
async def test_hsl_quote_completion_preserves_ordinary_market_snapshot(monkeypatch, fallback):
    from copy import copy
    from types import SimpleNamespace

    import passivbot as pb
    from live.hsl_live import Owner
    from live.market_snapshot import MarketSnapshot

    clock = [1_800_000_000_000]
    monkeypatch.setattr(pb, "utc_ms", lambda: clock[0])
    started, release = asyncio.Event(), asyncio.Event()
    held, flat = "BTC/USDT:USDT", "ETH/USDT:USDT"

    def snapshots(symbols):
        return {
            symbol: MarketSnapshot(symbol, 99.0, 101.0, 100.0, clock[0], "fixture")
            for symbol in symbols
        }

    async def get_snapshots(symbols, *, max_age_ms):
        assert max_age_ms == 5_000
        if symbols == [held]:
            started.set()
            await release.wait()
            if fallback:
                raise MarketSnapshotUnavailable("offline primary quote unavailable")
        return snapshots(symbols)

    async def explicit_fallback(symbols, **kwargs):
        assert symbols == [held]
        assert kwargs["allow_completed_candle_fallback"] is False
        return snapshots(symbols)

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.exchange = "hyperliquid" if fallback else "fake"
    bot.market_snapshot_provider = SimpleNamespace(get_snapshots=get_snapshots)
    bot._get_live_market_snapshots = explicit_fallback
    owner = Owner(bot)

    hsl_read = asyncio.create_task(owner.acquire_quotes({held}))
    try:
        await asyncio.wait_for(started.wait(), 1.0)
        assert set(await bot._get_orchestrator_market_snapshots([held, flat])) == {held, flat}
        ledger = bot._ensure_freshness_ledger()
        before = copy(ledger.surfaces["market_snapshot"])
        quote_task = owner._quote_tasks[held]
        release.set()
        assert set(await quote_task) == {held}
        await hsl_read
        assert ledger.surfaces["market_snapshot"] == before
        assert bot._market_snapshot_signature_invalid([held, flat]) == []

        clock[0] += 10_001
        invalid = bot._market_snapshot_signature_invalid([held, flat])
        assert {(row["symbol"], row["reason"]) for row in invalid} == {
            (held, "stale"), (flat, "stale"),
        }
    finally:
        release.set()
        try:
            await hsl_read
        finally:
            owner.cancel_inputs()


@pytest.mark.asyncio
async def test_bot_shutdown_cancels_provider_owned_requests():
    from types import SimpleNamespace
    from passivbot import Passivbot

    started = asyncio.Event()

    async def fetch():
        started.set()
        await asyncio.Event().wait()

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    waiter = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    from unittest.mock import AsyncMock

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.cca, bot.ccp = SimpleNamespace(close=AsyncMock()), None
    bot._close_live_event_pipeline = lambda **kwargs: True
    await bot.close()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert provider._fetch_task is None


def _unsafe_snapshot_exception(secret: str) -> RuntimeError:
    unsafe_type = type("SnapshotCredentialFailure", (RuntimeError,), {})
    return unsafe_type(secret)


@pytest.mark.asyncio
async def test_market_snapshot_provider_fetches_bulk_tickers_and_caches():
    calls = {"fetch": 0}
    cache_sink = []

    async def fetch_tickers():
        calls["fetch"] += 1
        return {
            "BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0},
            "ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0},
        }

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fetch_tickers,
        cache_sink=lambda symbol, price, ts: cache_sink.append((symbol, price, ts)),
    )

    first = await provider.get_snapshots(
        ["BTC/USDT:USDT", "ETH/USDT:USDT"], max_age_ms=60_000
    )
    second = await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=60_000)

    assert calls["fetch"] == 1
    assert first["BTC/USDT:USDT"].bid == 99.0
    assert first["BTC/USDT:USDT"].ask == 101.0
    assert first["BTC/USDT:USDT"].last == 100.0
    assert second["BTC/USDT:USDT"].last == 100.0
    assert cache_sink[0][0] == "BTC/USDT:USDT"
    assert cache_sink[0][1] == 100.0


@pytest.mark.asyncio
async def test_market_snapshot_provider_caches_all_bulk_ticker_results():
    calls = {"fetch": 0}

    async def fetch_tickers():
        calls["fetch"] += 1
        return {
            "BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0},
            "ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0},
        }

    provider = MarketSnapshotProvider(
        exchange_name="bybit", fetch_tickers=fetch_tickers
    )

    first = await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=60_000)
    second = await provider.get_snapshots(["ETH/USDT:USDT"], max_age_ms=60_000)

    assert calls["fetch"] == 1
    assert first["BTC/USDT:USDT"].last == 100.0
    assert second["ETH/USDT:USDT"].last == 200.0


@pytest.mark.asyncio
async def test_market_snapshot_provider_retries_missing_bulk_symbols_strictly():
    calls = {"bulk": 0, "symbols": []}

    async def fetch_tickers():
        calls["bulk"] += 1
        return {
            "BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0},
        }

    async def fetch_tickers_for_symbols(symbols):
        calls["symbols"].append(list(symbols))
        return {
            "ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0},
        }

    provider = MarketSnapshotProvider(
        exchange_name="gateio",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
    )

    out = await provider.get_snapshots(
        ["BTC/USDT:USDT", "ETH/USDT:USDT"], max_age_ms=60_000
    )

    assert calls["bulk"] == 1
    assert calls["symbols"] == [["ETH/USDT:USDT"]]
    assert out["BTC/USDT:USDT"].source == "fetch_tickers"
    assert out["ETH/USDT:USDT"].source == "fetch_tickers_symbols"
    assert out["ETH/USDT:USDT"].last == 200.0


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True])
async def test_provider_preserves_local_receipt_through_bulk_and_retry(monkeypatch, retry):
    from unittest.mock import AsyncMock
    import live.market_snapshot as snapshots

    observed = 1_800_000_000_000
    clock = [observed + 2_000]
    monkeypatch.setattr(snapshots, "utc_ms", lambda: clock[0])
    ticker = {
        "bid": 99.0, "ask": 101.0, "last": 100.0,
        "timestamp": observed + 60_000,
        "snapshot_received_ms": observed,
    }
    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=AsyncMock(return_value={} if retry else {"A": ticker}),
        fetch_tickers_for_symbols=AsyncMock(return_value={"A": ticker}) if retry else None,
    )

    quote = (await provider.get_snapshots(["A"], max_age_ms=5_000))["A"]
    assert quote.fetched_ms == observed
    assert quote.exchange_timestamp_ms == observed + 60_000
    clock[0] = observed + 5_001
    with pytest.raises(MarketSnapshotUnavailable):
        await provider.get_snapshots(["A"], max_age_ms=5_000, refresh=True)


@pytest.mark.asyncio
async def test_provider_stricter_age_does_not_share_a_weaker_connector_request(monkeypatch):
    import live.market_snapshot as snapshots

    now = 1_800_000_000_000
    monkeypatch.setattr(snapshots, "utc_ms", lambda: now)
    first_started = asyncio.Event()
    complete_first = asyncio.Event()
    requests = []

    async def fetch(symbols, *, max_age_ms):
        requests.append((symbols, max_age_ms))
        if max_age_ms == 5_000:
            first_started.set()
            await complete_first.wait()
        return {
            "A": {
                "bid": 99.0, "ask": 101.0, "last": 100.0,
                "snapshot_received_ms": now if max_age_ms == 1_000 else now - 2_000,
            }
        }

    provider = MarketSnapshotProvider(
        exchange_name="fake", fetch_tickers=None,
        fetch_market_tickers_for_symbols=fetch, ticker_strategy="symbols",
    )
    first = asyncio.create_task(provider.get_snapshots(["A"], max_age_ms=5_000))
    await first_started.wait()
    try:
        fresh = await asyncio.wait_for(
            provider.get_snapshots(["A"], max_age_ms=1_000, refresh=True), timeout=1
        )
        assert fresh["A"].fetched_ms == now
    finally:
        complete_first.set()
        await first
    assert requests == [(["A"], 5_000), (["A"], 1_000)]
    assert provider.get_cached_snapshots(["A"], max_age_ms=5_000) == fresh


@pytest.mark.asyncio
async def test_provider_targeted_refresh_requires_the_connector_to_return_each_quote(monkeypatch):
    from unittest.mock import AsyncMock
    import live.market_snapshot as snapshots

    now = 1_800_000_000_000
    monkeypatch.setattr(snapshots, "utc_ms", lambda: now)
    ticker = {
        "bid": 99.0, "ask": 101.0, "last": 100.0, "snapshot_received_ms": now
    }
    fetch = AsyncMock(side_effect=[{"A": ticker, "B": ticker}, {"A": ticker}])
    provider = MarketSnapshotProvider(
        exchange_name="fake", fetch_tickers=None,
        fetch_market_tickers_for_symbols=fetch, ticker_strategy="symbols",
    )
    await provider.get_snapshots(["A", "B"], max_age_ms=5_000)
    with pytest.raises(MarketSnapshotUnavailable, match="symbols=B"):
        await provider.get_snapshots(["A", "B"], max_age_ms=5_000, refresh=True)
    # The provider can still serve the valid earlier observation to a cache reader.
    assert provider.get_cached_snapshots(["B"], max_age_ms=5_000)["B"].fetched_ms == now
    assert fetch.await_count == 2


@pytest.mark.asyncio
async def test_market_snapshot_provider_uses_symbol_strategy():
    calls = {"bulk": 0, "symbols": []}

    async def fetch_tickers():
        calls["bulk"] += 1
        return {}

    async def fetch_tickers_for_symbols(symbols):
        calls["symbols"].append(list(symbols))
        return {
            symbol: {"bid": 99.0, "ask": 101.0, "last": 100.0} for symbol in symbols
        }

    provider = MarketSnapshotProvider(
        exchange_name="bitget",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
        ticker_strategy="symbols",
    )

    first = await provider.get_snapshots(
        ["BTC/USDC:USDC", "ETH/USDC:USDC"], max_age_ms=60_000
    )
    second = await provider.get_snapshots(["BTC/USDC:USDC"], max_age_ms=60_000)

    assert calls["bulk"] == 0
    assert calls["symbols"] == [["BTC/USDC:USDC", "ETH/USDC:USDC"]]
    assert first["BTC/USDC:USDC"].source == "fetch_tickers_symbols"
    assert first["ETH/USDC:USDC"].last == 100.0
    assert second["BTC/USDC:USDC"].last == 100.0


@pytest.mark.asyncio
async def test_market_snapshot_provider_coalesces_concurrent_bulk_fetches():
    calls = {"fetch": 0}
    release = asyncio.Event()

    async def fetch_tickers():
        calls["fetch"] += 1
        await release.wait()
        return {
            "BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0},
            "ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0},
        }

    provider = MarketSnapshotProvider(
        exchange_name="bybit", fetch_tickers=fetch_tickers
    )

    task_a = asyncio.create_task(
        provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=60_000)
    )
    task_b = asyncio.create_task(
        provider.get_snapshots(["ETH/USDT:USDT"], max_age_ms=60_000)
    )
    await asyncio.sleep(0)
    release.set()
    first, second = await asyncio.gather(task_a, task_b)

    assert calls["fetch"] == 1
    assert first["BTC/USDT:USDT"].last == 100.0
    assert second["ETH/USDT:USDT"].last == 200.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ticker",
    [
        {"last": 42.0, "bid": None, "ask": 43.0},
        {"last": 42.0, "bid": 41.0, "ask": None},
        {"last": None, "bid": 41.0, "ask": 43.0},
    ],
)
async def test_market_snapshot_provider_rejects_partial_ticker_fields(ticker):
    async def fetch_tickers():
        return {"HYPE/USDC:USDC": ticker}

    provider = MarketSnapshotProvider(
        exchange_name="hyperliquid", fetch_tickers=fetch_tickers
    )

    with pytest.raises(RuntimeError, match="ticker snapshots incomplete"):
        await provider.get_snapshots(["HYPE/USDC:USDC"], max_age_ms=60_000)


@pytest.mark.asyncio
async def test_market_snapshot_provider_raises_on_fetch_failure_for_missing_symbols():
    calls = {"fetch": 0}

    async def fetch_tickers():
        calls["fetch"] += 1
        if calls["fetch"] == 1:
            return {"BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0}}
        raise RuntimeError("rate limited")

    provider = MarketSnapshotProvider(
        exchange_name="bybit", fetch_tickers=fetch_tickers
    )

    first = await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=60_000)

    assert first["BTC/USDT:USDT"].last == 100.0
    with pytest.raises(RuntimeError, match="ticker snapshot fetch failed"):
        await provider.get_snapshots(
            ["BTC/USDT:USDT", "ETH/USDT:USDT"], max_age_ms=60_000
        )


@pytest.mark.asyncio
async def test_market_snapshot_provider_redacts_primary_fetch_failure_and_preserves_cause(
    caplog,
):
    secret = "api_key=provider-secret https://example.invalid/request"
    original = _unsafe_snapshot_exception(secret)

    async def fetch_tickers():
        raise original

    provider = MarketSnapshotProvider(
        exchange_name="bybit", fetch_tickers=fetch_tickers
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(
            RuntimeError, match="ticker snapshot fetch failed"
        ) as raised:
            await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=60_000)

    assert raised.value.__cause__ is original
    assert "error_type=RuntimeError" in caplog.text
    assert "action=propagate" in caplog.text
    assert secret not in caplog.text
    assert type(original).__name__ not in caplog.text


@pytest.mark.asyncio
async def test_market_snapshot_provider_redacts_missing_symbol_retry_failure_and_preserves_cause(
    caplog,
):
    secret = "token=retry-secret https://example.invalid/retry"
    original = _unsafe_snapshot_exception(secret)
    calls = {"symbols": []}

    async def fetch_tickers():
        return {"BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    async def fetch_tickers_for_symbols(symbols):
        calls["symbols"].append(list(symbols))
        raise original

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(
            RuntimeError, match="ticker missing-symbol retry failed"
        ) as raised:
            await provider.get_snapshots(
                ["BTC/USDT:USDT", "ETH/USDT:USDT"], max_age_ms=60_000
            )

    assert calls["symbols"] == [["ETH/USDT:USDT"]]
    assert raised.value.__cause__ is original
    assert "error_type=RuntimeError" in caplog.text
    assert "action=propagate" in caplog.text
    assert secret not in caplog.text
    assert type(original).__name__ not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("use_retry", [False, True], ids=["initial", "retry"])
async def test_market_snapshot_provider_cache_sink_failure_is_redacted_and_nonblocking(
    use_retry, caplog
):
    secret = "password=cache-secret https://example.invalid/cache"
    original = _unsafe_snapshot_exception(secret)
    sink_calls = []

    async def fetch_tickers():
        return (
            {"BTC/USDT:USDT": {"bid": 99.0, "ask": 101.0, "last": 100.0}}
            if use_retry
            else {"ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0}}
        )

    async def fetch_tickers_for_symbols(symbols):
        assert use_retry
        assert symbols == ["ETH/USDT:USDT"]
        return {"ETH/USDT:USDT": {"bid": 199.0, "ask": 201.0, "last": 200.0}}

    def cache_sink(symbol, price, timestamp):
        sink_calls.append((symbol, price, timestamp))
        raise original

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols if use_retry else None,
        cache_sink=cache_sink,
    )
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT"] if use_retry else ["ETH/USDT:USDT"]

    with caplog.at_level(logging.DEBUG):
        out = await provider.get_snapshots(symbols, max_age_ms=60_000)

    assert set(out) == set(symbols)
    assert [call[0] for call in sink_calls] == symbols
    assert "error_type=RuntimeError" in caplog.text
    assert "action=preserve_snapshot" in caplog.text
    assert secret not in caplog.text
    assert type(original).__name__ not in caplog.text


@pytest.mark.asyncio
async def test_market_snapshot_provider_uses_explicit_ticker_source_label():
    async def fetch_tickers():
        return {
            "HYPE/USDC:USDC": {
                "bid": 42.0,
                "ask": 42.0,
                "last": 42.0,
                "source": "hyperliquid_all_mids",
            }
        }

    provider = MarketSnapshotProvider(
        exchange_name="hyperliquid", fetch_tickers=fetch_tickers
    )

    out = await provider.get_snapshots(["HYPE/USDC:USDC"], max_age_ms=60_000)

    assert out["HYPE/USDC:USDC"].bid == 42.0
    assert out["HYPE/USDC:USDC"].source == "hyperliquid_all_mids"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["primary", "missing_symbol"])
@pytest.mark.parametrize(
    "kind",
    [
        "AuthenticationError",
        "BadRequest",
        "NotSupported",
        "ValueError",
        "TypeError",
        "KeyError",
    ],
)
async def test_market_snapshot_preserves_permanent_connector_errors(path, kind, caplog):
    from ccxt.base import errors
    import builtins

    error_type = getattr(builtins, kind, None) or getattr(errors, kind)
    original = error_type("api_key=private")

    async def fail(*args):
        raise original

    async def empty():
        return {}

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fail if path == "primary" else empty,
        fetch_tickers_for_symbols=fail,
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(type(original)) as caught:
            await provider.get_snapshots(["A"])
    assert caught.value is original
    assert "api_key=private" not in caplog.text


@pytest.mark.asyncio
async def test_crossed_quotes_are_unavailable_and_recover_on_next_fetch():
    from live.market_snapshot import MarketSnapshotUnavailable

    book = {"bid": 101.0, "ask": 100.0, "last": 100.5}

    async def fetch():
        return {"BTC/USDT:USDT": dict(book)}

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    with pytest.raises(MarketSnapshotUnavailable):
        await provider.get_snapshots(["BTC/USDT:USDT"])
    assert provider.get_cached("BTC/USDT:USDT", now_ms=0, max_age_ms=10_000) is None
    book["ask"] = 102.0
    snapshots = await provider.get_snapshots(["BTC/USDT:USDT"])
    assert snapshots["BTC/USDT:USDT"].is_valid()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize(
    "error_name", ["AuthenticationError", "BadRequest", "ValueError", "RequestTimeout"]
)
async def test_abandoned_fetch_preserves_fatal_failure_for_next_reader(
    strategy, error_name
):
    from ccxt.base.errors import AuthenticationError, BadRequest, RequestTimeout
    from market_snapshot import MarketSnapshot

    errors = {
        e.__name__: e
        for e in (AuthenticationError, BadRequest, ValueError, RequestTimeout)
    }
    failure = errors[error_name]("synthetic quote failure")
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def fetch(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
            raise failure
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    waiter = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    shared = provider.pending_tasks()[0]
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    release.set()
    await asyncio.wait({shared})
    await asyncio.sleep(0)
    if error_name != "RequestTimeout":
        # Even a different, cached symbol must not bypass late fatal delivery.
        from utils import utc_ms

        provider._cache["B"] = MarketSnapshot("B", 99.0, 101.0, 100.0, utc_ms(), "test")
        with pytest.raises(errors[error_name]) as caught:
            await provider.get_snapshots(["B"])
        assert caught.value is failure
        assert calls == 1
    assert (await provider.get_snapshots(["A"]))["A"].last == 100.0
    assert calls == 2
    assert not shared._log_traceback


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
async def test_failure_delivered_to_active_reader_is_not_replayed(strategy):
    calls = 0

    async def fetch(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("synthetic active failure")
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    with pytest.raises(ValueError):
        await provider.get_snapshots(["A"])
    assert (await provider.get_snapshots(["A"]))["A"].last == 100.0
    assert calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize(
    "cleanup",
    [
        "restart",
        "shutdown",
        "close",
        "bitunix_close",
        "shutdown_bot",
        "bitunix_shutdown_bot",
    ],
)
async def test_bot_cleanup_awaits_shared_quote_cleanup_before_client_close(
    strategy, cleanup
):
    from passivbot import Passivbot
    from unittest.mock import AsyncMock

    started, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def fetch(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()  # asynchronous connector teardown
            calls.append("quote_stopped")
            raise

    class Client:
        async def close(self):
            assert calls == ["quote_stopped"]
            calls.append("client_closed")

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    waiter = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    from exchanges.bitunix import BitunixBot

    cls = BitunixBot if cleanup.startswith("bitunix") else Passivbot
    bot = cls.__new__(cls)
    bot.market_snapshot_provider = provider
    bot.maintainers = {}
    bot.WS_ohlcvs_1m_tasks = {}
    bot.ccp, bot.cca = None, Client()
    bot.monitor_publisher = None
    bot._close_live_event_pipeline = lambda **kwargs: True
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    from passivbot import shutdown_bot

    if cleanup == "restart":
        operation = bot.cleanup_for_restart()
    elif cleanup == "shutdown":
        operation = bot.shutdown_gracefully()
    elif cleanup.endswith("shutdown_bot"):
        operation = shutdown_bot(bot)
    else:
        operation = bot.close()
    task = asyncio.create_task(operation)
    await cancelled.wait()
    assert not task.done() and calls == []
    release.set()
    await task
    assert calls == ["quote_stopped", "client_closed"]
    assert provider.pending_tasks() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize("malformed", [None, [], 42, "invalid"])
async def test_abandoned_malformed_result_is_validated_by_shared_owner(
    strategy, malformed
):
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def fetch(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
            return malformed
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    waiter = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    shared = provider.pending_tasks()[0]
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    release.set()
    await asyncio.wait({shared})
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="returned non-dict"):
        await provider.get_snapshots(["A"])
    assert calls == 1
    assert (await provider.get_snapshots(["A"]))["A"].last == 100.0
    assert calls == 2


@pytest.mark.asyncio
async def test_shared_quote_cleanup_repeated_cancellation_waits_then_is_bounded():
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def fetch():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await asyncio.Event().wait()

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    shared = provider.pending_tasks()[0]
    provider.cancel_pending()
    await cancelled.wait()
    provider.cancel_pending()
    assert shared.cancelling() == 1  # don't interrupt asynchronous cleanup twice
    await asyncio.wait_for(provider.wait_pending(timeout_seconds=0), timeout=1.5)
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert shared.done() and provider.pending_tasks() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["shutdown_bot", "contract_capture"])
async def test_outer_close_deadline_allows_slow_provider_cleanup(caller, monkeypatch):
    from passivbot import Passivbot, shutdown_bot, BOT_CLOSE_TIMEOUT_SECONDS
    import ccxt_contracts
    from live.market_snapshot import (
        SHARED_QUOTE_CLEANUP_SECONDS,
        SHARED_QUOTE_CANCEL_GRACE_SECONDS,
    )

    assert (
        BOT_CLOSE_TIMEOUT_SECONDS
        == SHARED_QUOTE_CLEANUP_SECONDS + SHARED_QUOTE_CANCEL_GRACE_SECONDS + 3.0
    )
    started = asyncio.Event()
    calls = []

    async def fetch():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(3.2)  # outlast the former outer three-second limit
            calls.append("quote_stopped")
            raise

    class Client:
        async def close(self):
            assert calls == ["quote_stopped"]
            calls.append("client_closed")

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.exchange = "fake"
    bot.cca, bot.ccp = Client(), None
    bot._close_live_event_pipeline = lambda **kwargs: True
    if caller == "shutdown_bot":
        await shutdown_bot(bot)
    else:
        monkeypatch.setattr(
            ccxt_contracts, "prepare_live_config_for_user", lambda _: {}
        )
        monkeypatch.setattr(ccxt_contracts, "setup_bot", lambda _: bot)
        await ccxt_contracts.capture_contract_snapshot(user="synthetic", sections=())
    assert calls == ["quote_stopped", "client_closed"]
    assert provider.pending_tasks() == ()
    with pytest.raises(asyncio.CancelledError):
        await reader


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
async def test_replacing_maintainers_preserves_shared_quote_readers(strategy):
    from passivbot import Passivbot

    started, release = asyncio.Event(), asyncio.Event()

    async def fetch(*args):
        started.set()
        await release.wait()
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    ordinary = asyncio.create_task(provider.get_snapshots(["A"]))
    protective = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    shared = provider.pending_tasks()[0]
    bot = Passivbot.__new__(Passivbot)
    bot._schedule_first_timestamp_refresh = lambda: None
    bot.market_snapshot_provider = provider
    bot.ws_enabled = False
    bot.maintain_hourly_cycle = lambda: asyncio.Event().wait()
    old = asyncio.create_task(asyncio.Event().wait())
    bot.maintainers = {"maintain_hourly_cycle": old}
    try:
        await bot.start_data_maintainers()
        await asyncio.sleep(0)
        assert old.cancelled()
        assert not shared.cancelling()
        assert not ordinary.done() and not protective.done()
        release.set()
        for reader in (ordinary, protective):
            assert (await reader)["A"].last == 100.0
    finally:
        bot.stop_data_maintainers(verbose=False)
        for task in bot.maintainers.values():
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
@pytest.mark.parametrize("bot_type", ["base", "bitunix"])
@pytest.mark.parametrize("failure", ["rest", "stream", "rest_cancelled"])
async def test_close_attempts_all_resources_after_client_failure(bot_type, failure):
    from passivbot import Passivbot
    from exchanges.bitunix import BitunixBot

    calls = []

    class Client:
        def __init__(self, name):
            self.name = name

        async def close(self):
            calls.append(self.name)
            if failure == self.name:
                raise RuntimeError("test close failure")
            if failure == "rest_cancelled" and self.name == "rest":
                raise asyncio.CancelledError()

    cls = Passivbot if bot_type == "base" else BitunixBot
    bot = cls.__new__(cls)
    bot.cca, bot.ccp = Client("rest"), Client("stream")
    bot._close_live_event_pipeline = lambda **kwargs: calls.append("pipeline")
    error = asyncio.CancelledError if failure == "rest_cancelled" else RuntimeError
    with pytest.raises(error):
        await bot.close()
    assert calls == ["rest", "stream", "pipeline"]


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["error", "cancelled"])
async def test_close_preserves_first_failure_when_later_cleanup_also_fails(
    first, caplog
):
    from passivbot import Passivbot

    calls = []
    primary = (
        ValueError("first failure") if first == "error" else asyncio.CancelledError()
    )

    class Client:
        def __init__(self, name, error):
            self.name, self.error = name, error

        async def close(self):
            calls.append(self.name)
            raise self.error

    bot = Passivbot.__new__(Passivbot)
    bot.cca, bot.ccp = Client("rest", primary), Client(
        "stream", RuntimeError("stream-secret")
    )

    def pipeline(**kwargs):
        calls.append("pipeline")
        raise OSError("pipeline-secret")

    bot._close_live_event_pipeline = pipeline
    with pytest.raises(type(primary)) as raised:
        await bot.close()
    assert raised.value is primary
    assert calls == ["rest", "stream", "pipeline"]
    assert caplog.text.count("additional close failure") == 2
    assert "stream-secret" not in caplog.text and "pipeline-secret" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize("release_cleanup", [True, False])
async def test_cancelled_close_finishes_one_bounded_quote_wait(
    strategy, release_cleanup
):
    from passivbot import Passivbot
    from functools import partial

    started, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def fetch(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            try:
                await release.wait()
            finally:
                calls.append("quote_stopped")
            raise

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    provider.wait_pending = partial(provider.wait_pending, timeout_seconds=0.05)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()

    class Client:
        def __init__(self, name):
            self.name = name

        async def close(self):
            assert calls[0] == "quote_stopped"
            calls.append(self.name)

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.cca, bot.ccp = Client("rest"), Client("stream")
    bot._close_live_event_pipeline = lambda **kwargs: calls.append("pipeline")
    closer = asyncio.create_task(bot.close())
    await cancelled.wait()
    for _ in range(2):
        closer.cancel()
        await asyncio.sleep(0)
        assert not closer.done() and calls == []
    if release_cleanup:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(closer, 1.0)
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert calls == ["quote_stopped", "rest", "stream", "pipeline"]
    assert provider.pending_tasks() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
async def test_shutdown_rejects_quote_request_from_late_execution_cycle(strategy):
    from passivbot import Passivbot
    from unittest.mock import AsyncMock

    permit = asyncio.Event()
    calls = []

    async def fetch(*args):
        calls.append("fetch")
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )

    async def execution():
        await permit.wait()  # already entered cycle before shutdown
        with pytest.raises(MarketSnapshotUnavailable, match="shutting down"):
            await provider.get_snapshots(["A"])
        calls.append("execution_stopped")

    class Client:
        async def close(self):
            assert calls == ["execution_stopped"]
            calls.append("client_closed")

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.maintainers, bot.WS_ohlcvs_1m_tasks = {}, {}
    bot.cca, bot.ccp = Client(), None
    bot.monitor_publisher = None
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot._close_live_event_pipeline = lambda **kwargs: True
    bot._emit_shutdown_stage = lambda stage, **kwargs: (
        permit.set() if stage == "execution_loop_waiting" else None
    )
    bot._execution_loop_task = asyncio.create_task(execution())
    await bot.shutdown_gracefully()
    await bot._execution_loop_task
    assert calls == ["execution_stopped", "client_closed"]
    assert provider.pending_tasks() == ()


@pytest.mark.asyncio
async def test_shutdown_blocks_cache_reads_and_retry_after_suppressed_cancellation():
    started = asyncio.Event()
    calls = []

    async def bulk():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return {}  # a connector can finish normally after cancellation

    async def symbols(names):
        calls.append(names)
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake", fetch_tickers=bulk, fetch_tickers_for_symbols=symbols
    )
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    provider.begin_shutdown()
    with pytest.raises(MarketSnapshotUnavailable):
        await reader
    await provider.wait_pending()
    assert not calls and provider.pending_tasks() == ()
    provider._cache["A"] = provider._snapshot_from_ticker(
        "A", {"bid": 99.0, "ask": 101.0, "last": 100.0}, fetched_ms=int(utc_ms())
    )
    with pytest.raises(MarketSnapshotUnavailable, match="shutting down"):
        await provider.get_snapshots(["A"])
    with pytest.raises(MarketSnapshotUnavailable, match="shutting down"):
        provider.get_cached_snapshots(["A"], max_age_ms=5_000)


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize("completed_before_close", [False, True])
async def test_close_reports_abandoned_quote_cleanup_failure(
    strategy, completed_before_close, caplog
):
    from passivbot import Passivbot

    started = asyncio.Event()
    primary = RuntimeError("connector-secret")
    calls = []

    async def fetch(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise primary

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    if completed_before_close:
        owned = provider.pending_tasks()
        provider.begin_shutdown()
        await asyncio.wait(owned)

    class Client:
        async def close(self):
            calls.append("client_closed")

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.cca, bot.ccp = Client(), None
    bot._close_live_event_pipeline = lambda **kwargs: calls.append("pipeline")
    with pytest.raises(RuntimeError) as raised:
        await bot.close()
    assert raised.value is primary
    assert calls == ["client_closed", "pipeline"]
    assert provider.pending_tasks() == ()
    assert not provider._pending_failures
    assert (
        "report_cleanup_failure" in caplog.text
        and "connector-secret" not in caplog.text
    )
    await provider.wait_pending()  # delivered cleanup errors are not replayed


@pytest.mark.asyncio
async def test_shutdown_reports_failure_after_bounded_abandonment(monkeypatch, caplog):
    import live.market_snapshot as snapshots

    monkeypatch.setattr(snapshots, "SHARED_QUOTE_CANCEL_GRACE_SECONDS", 0.01)
    started, cancelled_twice, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def fetch():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled_twice.set()
                await release.wait()
                raise ValueError("late-secret")

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    provider.begin_shutdown()
    await asyncio.sleep(0)
    await provider.wait_pending(timeout_seconds=0)
    assert cancelled_twice.is_set() and len(provider.pending_tasks()) == 1
    owned = provider.pending_tasks()
    release.set()
    await asyncio.wait(owned)
    with pytest.raises(ValueError):
        await provider.wait_pending()
    assert "report_cleanup_failure" in caplog.text and "late-secret" not in caplog.text
    await provider.wait_pending()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("cache_only", [False, True])
async def test_completed_fatal_precedes_callback_cache_and_replacement(
    strategy, cached, cache_only
):
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0
    primary = ValueError("private-connector-detail")

    async def fetch(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
            raise primary
        return {"A": {"bid": 99.0, "ask": 101.0, "last": 100.0}}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    abandoned = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned
    owned = provider.pending_tasks()[0]
    if cached:
        provider._cache["A"] = provider._snapshot_from_ticker(
            "A", {"bid": 99.0, "ask": 101.0, "last": 100.0}, fetched_ms=int(utc_ms())
        )
    # The failing fetch runs first; the new reader then runs before its callbacks.
    release.set()

    async def read_before_callback():
        assert owned.done() and not provider._pending_failures
        if cache_only:
            return provider.get_cached_snapshots(["A"], max_age_ms=5_000)
        return await provider.get_snapshots(["A"])

    reader = asyncio.create_task(read_before_callback())
    with pytest.raises(ValueError) as raised:
        await reader
    assert raised.value is primary and calls == 1
    await asyncio.sleep(0)
    assert not provider._pending_failures  # callback cannot replay delivered failure
    assert (await provider.get_snapshots(["A"]))["A"].last == 100.0
    assert calls == (1 if cached else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", ["cleanup_for_restart", "shutdown_gracefully"])
@pytest.mark.parametrize("strategy", ["bulk", "symbols"])
async def test_lifecycle_reports_failure_retained_before_shutdown(
    lifecycle, strategy, caplog
):
    from passivbot import Passivbot
    from unittest.mock import AsyncMock

    started, release = asyncio.Event(), asyncio.Event()
    primary = ValueError("private-failure-text")

    async def fetch(*args):
        started.set()
        await release.wait()
        raise primary

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=fetch,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy=strategy,
    )
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    owned = provider.pending_tasks()
    release.set()
    await asyncio.wait(owned)
    assert (
        list(provider._pending_failures.values()) == [primary]
        and provider.pending_tasks() == ()
    )
    calls = []

    class Client:
        async def close(self):
            calls.append("client")

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.maintainers, bot.WS_ohlcvs_1m_tasks = {}, {}
    bot.cca, bot.ccp = Client(), None
    bot.monitor_publisher = None
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot._close_live_event_pipeline = lambda **kwargs: True
    bot._emit_shutdown_stage = lambda *args, **kwargs: None
    await getattr(bot, lifecycle)()
    assert calls == ["client"] and not provider._pending_failures
    assert "quote cleanup failed" in caplog.text and "ValueError" in caplog.text
    assert "private-failure-text" not in caplog.text
    await provider.wait_pending()


@pytest.mark.asyncio
@pytest.mark.parametrize("external_cancel", [False, True])
async def test_close_bounds_all_clients_even_if_they_suppress_cancellation(
    external_cancel, caplog
):
    from passivbot import Passivbot

    started, release = asyncio.Event(), asyncio.Event()
    calls, owned = [], []

    class Client:
        def __init__(self, name):
            self.name = name

        async def close(self):
            owned.append(asyncio.current_task())
            calls.append(self.name)
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
                raise ValueError("late-private-text")

    bot = Passivbot.__new__(Passivbot)
    bot.cca, bot.ccp = Client("rest"), Client("stream")
    bot._close_live_event_pipeline = lambda **kwargs: calls.append("pipeline")
    t0 = asyncio.get_running_loop().time()
    closer = asyncio.create_task(bot.close())
    await started.wait()
    if external_cancel:
        closer.cancel()
    try:
        done, pending = await asyncio.wait({closer}, timeout=1.5)
        assert not pending, "cleanup swallowed cancellation and hung on another client"
        with pytest.raises(
            asyncio.CancelledError if external_cancel else asyncio.TimeoutError
        ):
            closer.result()
        assert asyncio.get_running_loop().time() - t0 < 1.5
        assert calls == ["rest", "stream", "pipeline"]
        assert len(owned) == 2 and all(t.cancelling() for t in owned)
    finally:
        release.set()
        await asyncio.gather(*owned, return_exceptions=True)
        await asyncio.sleep(0)
    assert "late-private-text" not in caplog.text


@pytest.mark.asyncio
async def test_graceful_shutdown_bounds_quote_that_ignores_repeated_cancellation(
    caplog,
):
    from passivbot import Passivbot
    from unittest.mock import AsyncMock

    started, release = asyncio.Event(), asyncio.Event()

    async def fetch():
        started.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                continue
        raise ValueError("private-late-quote")

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    owned = provider.pending_tasks()
    calls = []

    class Client:
        async def close(self):
            calls.append("client")

    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.maintainers, bot.WS_ohlcvs_1m_tasks = {}, {}
    bot.cca, bot.ccp = Client(), None
    bot.monitor_publisher = None
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._shutdown_maintainer_grace_seconds = 0.01
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot._close_live_event_pipeline = lambda **kwargs: True
    bot._emit_shutdown_stage = lambda *args, **kwargs: None
    closer = asyncio.create_task(bot.shutdown_gracefully())
    try:
        _, pending = await asyncio.wait({closer}, timeout=1.5)
        assert not pending, "graceful shutdown exceeded its cancellation grace"
        closer.result()
        assert calls == ["client"]
    finally:
        release.set()
        await asyncio.gather(*owned, return_exceptions=True)
        await closer
    assert "private-late-quote" not in caplog.text
    assert "report_cleanup_failure" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "destination", ["reader", "cached_reader", "direct_close", "restart", "graceful"]
)
@pytest.mark.parametrize("callbacks_completed", [False, True])
async def test_all_abandoned_symbol_failures_reach_next_boundary(
    destination, callbacks_completed, caplog
):
    from passivbot import Passivbot
    from unittest.mock import AsyncMock

    release = asyncio.Event()
    started = {s: asyncio.Event() for s in ("A", "B")}
    failures = {"A": ValueError("private-A"), "B": RuntimeError("private-B")}
    calls = []

    async def fetch(symbols):
        symbol = symbols[0]
        calls.append(symbol)
        started[symbol].set()
        await release.wait()
        raise failures[symbol]

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=None,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy="symbols",
    )
    readers = [asyncio.create_task(provider.get_snapshots([s])) for s in ("A", "B")]
    await asyncio.gather(*(e.wait() for e in started.values()))
    for reader in readers:
        reader.cancel()
    await asyncio.gather(*readers, return_exceptions=True)
    owned = provider.pending_tasks()
    if destination == "cached_reader":
        provider._cache["A"] = provider._snapshot_from_ticker(
            "A", {"bid": 99.0, "ask": 101.0, "last": 100.0}, fetched_ms=int(utc_ms())
        )
    bot = Passivbot.__new__(Passivbot)
    bot.market_snapshot_provider = provider
    bot.maintainers, bot.WS_ohlcvs_1m_tasks = {}, {}
    bot.cca = bot.ccp = bot.monitor_publisher = None
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot._close_live_event_pipeline = lambda **kwargs: True
    bot._emit_shutdown_stage = lambda *args, **kwargs: None
    groups = []
    original_raise = provider.raise_pending_failure

    def observe_boundary():
        try:
            original_raise()
        except ExceptionGroup as exc:
            groups.append(exc)
            raise

    provider.raise_pending_failure = observe_boundary
    release.set()
    if callbacks_completed:
        await asyncio.wait(owned)
        await asyncio.sleep(0)
        assert len(provider._pending_failures) == 2

    async def consume():
        assert all(task.done() for task in owned)
        if not callbacks_completed:
            assert not provider._pending_failures  # deterministic callback race
        if destination in ("reader", "cached_reader"):
            await provider.get_snapshots(["A"])
        elif destination == "direct_close":
            await bot.close()
        elif destination == "restart":
            await bot.cleanup_for_restart()
        else:
            await bot.shutdown_gracefully()

    task = asyncio.create_task(consume())
    if destination in ("restart", "graceful"):
        await task  # lifecycle reports errors and continues cleanup
    else:
        with pytest.raises(ExceptionGroup) as raised:
            await task
        assert raised.value is groups[0]
    assert len(groups) == 1 and groups[0].exceptions == tuple(failures.values())
    assert calls == ["A", "B"]  # no replacement I/O before fatal delivery
    assert not provider._pending_failures
    await asyncio.sleep(0)
    provider.raise_pending_failure()  # no callback replay
    assert "failure_count=2" in caplog.text
    assert "RuntimeError" in caplog.text and "ValueError" in caplog.text
    assert "private-A" not in caplog.text and "private-B" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("same_exception", [False, True])
async def test_active_reader_does_not_consume_other_abandoned_failure(same_exception):
    release = asyncio.Event()
    started = {s: asyncio.Event() for s in ("A", "B")}
    first = ValueError("first")
    failures = {"A": first, "B": first if same_exception else ValueError("second")}

    async def fetch(symbols):
        symbol = symbols[0]
        started[symbol].set()
        await release.wait()
        raise failures[symbol]

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=None,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy="symbols",
    )
    active = asyncio.create_task(provider.get_snapshots(["A"]))
    abandoned = asyncio.create_task(provider.get_snapshots(["B"]))
    await asyncio.gather(*(e.wait() for e in started.values()))
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned
    release.set()
    with pytest.raises(ValueError) as raised:
        await active
    assert raised.value is failures["A"]
    assert list(provider._pending_failures.values()) == [failures["B"]]
    with pytest.raises(ValueError) as raised:
        await provider.get_snapshots(["A"])
    assert raised.value is failures["B"]
    assert not provider._pending_failures
    provider.raise_pending_failure()


@pytest.mark.asyncio
@pytest.mark.parametrize("read_kind", ["cached", "same_key", "other_key"])
@pytest.mark.parametrize("callbacks_completed", [False, True])
@pytest.mark.parametrize("waiter_count", [1, 2])
async def test_unrelated_read_does_not_drain_failure_with_active_waiters(
    read_kind, callbacks_completed, waiter_count
):
    started, release, callback_seen = asyncio.Event(), asyncio.Event(), asyncio.Event()
    failure = ValueError("request-A-failure")
    calls = []

    async def fetch(symbols):
        calls.append(tuple(symbols))
        if len(calls) == 1:
            started.set()
            await release.wait()
            raise failure
        return {s: {"bid": 99.0, "ask": 101.0, "last": 100.0} for s in symbols}

    provider = MarketSnapshotProvider(
        exchange_name="fake",
        fetch_tickers=None,
        fetch_tickers_for_symbols=fetch,
        ticker_strategy="symbols",
    )
    readers = [
        asyncio.create_task(provider.get_snapshots(["A"])) for _ in range(waiter_count)
    ]
    await started.wait()
    owned = provider.pending_tasks()[0]
    assert provider._active_readers[owned] == waiter_count
    owned.add_done_callback(lambda _: callback_seen.set())
    if read_kind == "cached":
        provider._cache["B"] = provider._snapshot_from_ticker(
            "B", {"bid": 99.0, "ask": 101.0, "last": 100.0}, fetched_ms=int(utc_ms())
        )
    release.set()

    async def read_during_delivery():
        assert owned.done()
        if callbacks_completed:
            # One loop turn executes task callbacks, before original waiters resume.
            await asyncio.sleep(0)
            assert callback_seen.is_set()
        assert provider._active_readers[owned] == waiter_count
        symbol = "A" if read_kind == "same_key" else "B"
        return (await provider.get_snapshots([symbol]))[symbol]

    unrelated = asyncio.create_task(read_during_delivery())
    assert (await unrelated).last == 100.0
    for reader in readers:
        with pytest.raises(ValueError) as raised:
            await reader
        assert raised.value is failure
    assert not provider._pending_failures and not provider._active_readers
    provider.raise_pending_failure()
    assert len(calls) == (1 if read_kind == "cached" else 2)


@pytest.mark.asyncio
async def test_cancellation_after_fetch_completion_retains_undelivered_failure():
    started, release = asyncio.Event(), asyncio.Event()
    failure = ValueError("abandoned-at-completion")

    async def fetch():
        started.set()
        await release.wait()
        raise failure

    provider = MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    reader = asyncio.create_task(provider.get_snapshots(["A"]))
    await started.wait()
    owned = provider.pending_tasks()[0]
    release.set()

    async def abandon_before_resume():
        assert owned.done() and not reader.done()
        reader.cancel()

    await asyncio.create_task(abandon_before_resume())
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert not provider._active_readers
    with pytest.raises(ValueError) as raised:
        await provider.get_snapshots(["A"])
    assert raised.value is failure
    assert not provider._pending_failures
    provider.raise_pending_failure()


@pytest.mark.asyncio
async def test_bulk_transient_failure_falls_back_to_symbol_fetcher_and_recovers(caplog):
    from ccxt.base.errors import RequestTimeout

    bulk_fails = [True]
    calls = {"bulk": 0, "symbols": []}

    async def fetch_tickers():
        calls["bulk"] += 1
        if bulk_fails[0]:
            raise RequestTimeout("secret=bulk-timeout-detail")
        return {
            "BTC/USDT:USDT": {"bid": 100.0, "ask": 100.5, "last": 100.25},
        }

    async def fetch_tickers_for_symbols(symbols):
        calls["symbols"].append(list(symbols))
        return {
            sym: {"bid": 99.5, "ask": 100.0, "last": 99.75} for sym in symbols
        }

    provider = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
        ticker_strategy="bulk",
    )

    with caplog.at_level(logging.WARNING):
        degraded = await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=10_000)

    assert calls["bulk"] == 1
    assert calls["symbols"] == [["BTC/USDT:USDT"]]
    assert degraded["BTC/USDT:USDT"].source == "fetch_tickers_symbols"
    assert degraded["BTC/USDT:USDT"].bid == 99.5
    assert degraded["BTC/USDT:USDT"].ask == 100.0
    assert degraded["BTC/USDT:USDT"].last == 99.75
    assert "action=fallback_symbols" in caplog.text
    assert "error_type=RequestTimeout" in caplog.text
    assert "secret=bulk-timeout-detail" not in caplog.text

    # Recovery to primary bulk endpoint leaves no sticky hidden state.
    bulk_fails[0] = False
    recovered = await provider.get_snapshots(
        ["BTC/USDT:USDT"], max_age_ms=10_000, refresh=True
    )
    assert calls["bulk"] == 2
    assert calls["symbols"] == [["BTC/USDT:USDT"]]
    assert recovered["BTC/USDT:USDT"].source == "fetch_tickers"
    assert recovered["BTC/USDT:USDT"].last == 100.25


@pytest.mark.asyncio
async def test_bulk_transient_failure_not_supported_symbol_fetcher_propagates_unavailable():
    from ccxt.base.errors import NotSupported, RequestTimeout

    timeout_err = RequestTimeout("bulk timed out")

    async def fetch_tickers():
        raise timeout_err

    async def fetch_tickers_for_symbols(_symbols):
        raise NotSupported("fetchTickers with symbols not supported")

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
        ticker_strategy="bulk",
    )

    with pytest.raises(MarketSnapshotUnavailable) as raised:
        await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=10_000)
    assert raised.value.__cause__ is timeout_err


@pytest.mark.asyncio
@pytest.mark.parametrize("error_name", ["AuthenticationError", "BadRequest", "ValueError"])
async def test_bulk_permanent_error_does_not_fall_back_to_symbol_fetcher(error_name):
    import builtins
    from ccxt.base import errors

    error_cls = getattr(builtins, error_name, None) or getattr(errors, error_name)
    original = error_cls("permanent failure")
    symbol_calls = []

    async def fetch_tickers():
        raise original

    async def fetch_tickers_for_symbols(symbols):
        symbol_calls.append(list(symbols))
        return {}

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
        ticker_strategy="bulk",
    )

    with pytest.raises(error_cls) as raised:
        await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=10_000)
    assert raised.value is original
    assert symbol_calls == []


@pytest.mark.asyncio
async def test_partition_market_quotes_per_symbol_retry_skips_failing_bulk_endpoint():
    from ccxt.base.errors import RequestTimeout
    from passivbot import Passivbot

    held = "BTC/USDT:USDT"
    flat = "ETH/USDT:USDT"
    calls = {"bulk": 0, "symbols": []}

    async def fetch_tickers():
        calls["bulk"] += 1
        raise RequestTimeout("bulk outage")

    async def fetch_tickers_for_symbols(symbols):
        calls["symbols"].append(list(symbols))
        if len(symbols) > 1 or symbols == [flat]:
            raise RequestTimeout("batch or flat symbol failed")
        return {
            held: {"bid": 100.0, "ask": 101.0, "last": 100.5},
        }

    bot = Passivbot.__new__(Passivbot)
    bot.exchange = "binance"
    bot.positions = {held: {"long": {"size": 1.0}, "short": {"size": 0.0}}}
    bot.open_orders = {}
    bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
        ticker_strategy="bulk",
    )

    quotes = await bot._get_ordinary_market_snapshots([held, flat])

    # Bulk was attempted once on the initial cohort read and skipped on split probes.
    assert calls["bulk"] == 1
    assert [held, flat] in calls["symbols"]
    assert [held] in calls["symbols"]
    assert [flat] in calls["symbols"]
    assert set(quotes) == {held}
    assert quotes[held].source == "fetch_tickers_symbols"
    assert quotes[held].last == 100.5
    assert bot._market_snapshot_signature_invalid([held]) == []


@pytest.mark.asyncio
async def test_cross_venue_managed_live_ws_candle_fallback_and_recovery(
    tmp_path, monkeypatch, caplog
):
    from ccxt.base.errors import RequestTimeout
    import passivbot as pb
    from candlestick_manager import CandlestickManager
    from live import market_data, market_snapshot
    from live.event_bus import EventTypes, ListEventSink, LiveEventPipeline, ReasonCodes

    now = 1_800_000_020_000  # :20 past the minute
    current_minute = (now // 60_000) * 60_000
    clock = [now]
    monkeypatch.setattr(pb, "utc_ms", lambda: clock[0])
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: clock[0])

    held = "BTC/USDT:USDT"
    cm = CandlestickManager(
        exchange=None,
        exchange_name="bybit",
        cache_dir=str(tmp_path / "candles"),
    )
    monkeypatch.setattr(cm, "_now_ms", lambda: clock[0])
    ws_observed_ms = now - 2_000
    await cm.ingest_live_ws_ohlcv(
        held,
        [[current_minute, 99.0, 101.0, 98.5, 100.0, 10.0]],
        now_ms=ws_observed_ms - 1_000,
    )
    await cm.ingest_live_ws_ohlcv(
        held,
        [[current_minute, 99.0, 102.0, 98.5, 101.25, 12.0]],
        now_ms=ws_observed_ms,
    )

    rest_down = [True]

    async def fetch_tickers():
        if rest_down[0]:
            raise RequestTimeout("secret-rest-endpoint")
        return {held: {"bid": 101.0, "ask": 101.5, "last": 101.2}}

    async def fetch_tickers_for_symbols(_symbols):
        if rest_down[0]:
            raise RequestTimeout("secret-symbol-endpoint")
        return {held: {"bid": 101.0, "ask": 101.5, "last": 101.2}}

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.exchange = "bybit"
    bot.positions = {held: {"long": {"size": 2.0}, "short": {"size": 0.0}}}
    bot.open_orders = {}
    bot.cm = cm
    bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fetch_tickers,
        fetch_tickers_for_symbols=fetch_tickers_for_symbols,
        ticker_strategy="bulk",
    )
    console = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(console_sink=console, start=False)
    bot.live_event_console_enabled = False

    with caplog.at_level(logging.WARNING):
        snaps = await market_data.get_orchestrator_market_snapshots(bot, [held])

    snap = snaps[held]
    assert snap.source == market_data.DEGRADED_QUOTE_SOURCE_LIVE_WS
    assert snap.bid == 101.25
    assert snap.ask == 101.25
    assert snap.last == 101.25
    assert snap.fetched_ms == ws_observed_ms
    assert snap.exchange_timestamp_ms == current_minute
    assert held not in bot.market_snapshot_provider._cache
    assert "live_ws_candle_fallback" in caplog.text
    assert "secret-rest-endpoint" not in caplog.text
    assert "secret-symbol-endpoint" not in caplog.text

    degraded_events = [
        ev
        for ev in console.events
        if ev.event_type == EventTypes.RISK_INPUT_STATUS
        and ev.reason_code == ReasonCodes.MARKET_QUOTE_DEGRADED_FALLBACK
    ]
    assert len(degraded_events) == 1
    assert degraded_events[0].component == "market.quotes"
    assert degraded_events[0].status == "degraded"
    assert degraded_events[0].level == "warning"
    assert degraded_events[0].symbol == held
    assert degraded_events[0].data["source"] == "live_ws_candle_fallback"
    assert degraded_events[0].data["age_ms"] == 2_000
    assert degraded_events[0].data["consecutive_uses"] == 1

    # Clearing WS state on disconnect immediately removes the live WS fallback.
    cm.clear_live_ws_ohlcv_state(held)
    with pytest.raises(MarketSnapshotUnavailable):
        await market_data.get_orchestrator_market_snapshots(bot, [held])

    # Primary REST recovery restores real quotes, emits recovery event, and clears state.
    rest_down[0] = False
    recovered = await market_data.get_orchestrator_market_snapshots(bot, [held])
    assert recovered[held].source == "fetch_tickers"
    assert recovered[held].bid == 101.0
    assert recovered[held].ask == 101.5
    assert not bot._degraded_market_quote_state
    recovery_events = [
        ev
        for ev in console.events
        if ev.event_type == EventTypes.RISK_INPUT_STATUS
        and ev.reason_code == ReasonCodes.MARKET_QUOTE_DEGRADED_FALLBACK
        and ev.status == "succeeded"
    ]
    assert len(recovery_events) == 1
    assert recovery_events[0].data["previous_source"] == "live_ws_candle_fallback"
    assert recovery_events[0].data["previous_consecutive_uses"] == 1


@pytest.mark.asyncio
async def test_cross_venue_managed_recent_1m_candle_fallback_bounds_and_fail_closed(
    tmp_path, monkeypatch
):
    import numpy as np
    from ccxt.base.errors import RequestTimeout
    import passivbot as pb
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager
    from live import market_data, market_snapshot

    base_minute = 1_800_000_000_000  # aligned to 60_000 ms
    assert base_minute % 60_000 == 0
    # Candle [base_minute - 60_000, base_minute) closed at base_minute.
    last_final = base_minute - 60_000
    clock = [base_minute + 30_000]  # 30s after candle close
    monkeypatch.setattr(pb, "utc_ms", lambda: clock[0])
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: clock[0])

    held = "BTC/USDT:USDT"
    flat = "ETH/USDT:USDT"
    cm = CandlestickManager(
        exchange=None,
        exchange_name="binance",
        cache_dir=str(tmp_path / "candles"),
    )
    monkeypatch.setattr(cm, "_now_ms", lambda: clock[0])
    candle_row = np.array(
        [(last_final, 249.0, 252.0, 248.0, 250.5, 100.0)], dtype=CANDLE_DTYPE
    )
    cm._cache[held] = candle_row.copy()
    cm._cache[flat] = candle_row.copy()

    async def always_fail(*_args):
        raise RequestTimeout("rest down")

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.exchange = "binance"
    bot.positions = {held: {"long": {"size": 1.0}, "short": {"size": 0.0}}}
    bot.open_orders = {}
    bot.cm = cm
    bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=always_fail,
        fetch_tickers_for_symbols=always_fail,
        ticker_strategy="bulk",
    )

    # 1. Fresh recent completed 1m candle (30s after close) succeeds for held symbol.
    snaps = await market_data.get_orchestrator_market_snapshots(bot, [held])
    assert snaps[held].source == market_data.DEGRADED_QUOTE_SOURCE_RECENT_1M
    assert snaps[held].bid == 250.5
    assert snaps[held].ask == 250.5
    assert snaps[held].last == 250.5
    assert snaps[held].fetched_ms == base_minute
    assert snaps[held].exchange_timestamp_ms == last_final

    # 2. Flat symbol with no position or open orders must NOT use degraded candle fallback.
    with pytest.raises(MarketSnapshotUnavailable):
        await market_data.get_orchestrator_market_snapshots(bot, [flat])

    # 3. Within rollover grace (75s after candle close <= 80s) still succeeds.
    clock[0] = base_minute + 75_000
    snaps_grace = await market_data.get_orchestrator_market_snapshots(bot, [held])
    assert snaps_grace[held].source == market_data.DEGRADED_QUOTE_SOURCE_RECENT_1M

    # 4. Past the 80s bound (80_001 ms after candle close) fails closed.
    clock[0] = base_minute + 80_001
    with pytest.raises(MarketSnapshotUnavailable):
        await market_data.get_orchestrator_market_snapshots(bot, [held])

    # 5. Synthetic gap candle must be rejected even if within time bound.
    clock[0] = base_minute + 10_000
    cm._synthetic_timestamps[held] = {last_final}
    with pytest.raises(MarketSnapshotUnavailable):
        await market_data.get_orchestrator_market_snapshots(bot, [held])
    cm._synthetic_timestamps.pop(held, None)

    # 6. Zero / NaN / empty candle cache never fabricates 0.0 or None.
    for bad_close in (0.0, -5.0, float("nan")):
        cm._cache[held] = np.array(
            [(last_final, 249.0, 252.0, 248.0, bad_close, 100.0)], dtype=CANDLE_DTYPE
        )
        with pytest.raises(MarketSnapshotUnavailable):
            await market_data.get_orchestrator_market_snapshots(bot, [held])

    # 7. Stale live WS (> 10s safety TTL) with no fresh completed candle fails closed.
    cm._cache.pop(held, None)
    await cm.ingest_live_ws_ohlcv(
        held,
        [[base_minute, 249.0, 252.0, 248.0, 251.0, 10.0]],
        now_ms=clock[0],
    )
    clock[0] += 10_001
    with pytest.raises(MarketSnapshotUnavailable):
        await market_data.get_orchestrator_market_snapshots(bot, [held])

    # 8. Provider shutting down fails closed even with a fresh live WS quote.
    cm._cache[held] = candle_row.copy()
    clock[0] = base_minute + 10_000
    bot.market_snapshot_provider.begin_shutdown()
    with pytest.raises(MarketSnapshotUnavailable, match="shutting down"):
        await market_data.get_orchestrator_market_snapshots(bot, [held])


@pytest.mark.asyncio
async def test_pre_create_filter_allows_managed_degraded_fallback_and_blocks_flat_entry(
    tmp_path, monkeypatch
):
    import numpy as np
    from ccxt.base.errors import RequestTimeout
    import passivbot as pb
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager
    from live import hsl_live, market_data, market_snapshot
    from live.freshness import FreshnessLedger
    from live.planning_snapshot import PlanningSnapshot

    base_minute = 1_800_000_000_000
    last_final = base_minute - 60_000
    now = base_minute + 15_000
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: now)

    held = "BTC/USDT:USDT"
    flat = "ETH/USDT:USDT"
    cm = CandlestickManager(
        exchange=None,
        exchange_name="bybit",
        cache_dir=str(tmp_path / "candles"),
    )
    monkeypatch.setattr(cm, "_now_ms", lambda: now)
    row = np.array([(last_final, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    cm._cache[held] = row.copy()
    cm._cache[flat] = row.copy()

    async def always_fail(*_args):
        raise RequestTimeout("rest outage")

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.exchange = "bybit"
    bot.config = {}
    bot.positions = {held: {"long": {"size": 1.0}, "short": {"size": 0.0}}}
    bot.open_orders = {}
    bot.cm = cm
    bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=always_fail,
        fetch_tickers_for_symbols=always_fail,
        ticker_strategy="bulk",
    )
    ledger = FreshnessLedger(now_ms=now)
    ledger.begin_epoch(now_ms=now)
    for surface in ("balance", "positions", "open_orders", "market_snapshot"):
        ledger.stamp(surface, now_ms=now)
    bot._freshness_ledger = ledger
    initial_snaps = {
        held: market_snapshot.MarketSnapshot(held, 100.0, 100.0, 100.0, now, "recent_1m_candle_fallback"),
        flat: market_snapshot.MarketSnapshot(flat, 100.0, 100.0, 100.0, now, "fetch_tickers"),
    }
    planning_snap = PlanningSnapshot.capture(
        ts_ms=now,
        exchange="bybit",
        user="unit",
        ledger=ledger,
        required_surfaces=("balance", "positions", "open_orders", "market_snapshot"),
        min_epochs={"balance": 1, "positions": 1, "open_orders": 1, "market_snapshot": 1},
        symbols=(held, flat),
        market_snapshots=initial_snaps,
        market_snapshot_max_age_ms=10_000,
    )
    orders = [
        {
            "symbol": held,
            "side": "sell",
            "position_side": "long",
            "price": 102.0,
            "qty": 1.0,
            "reduce_only": True,
            "type": "limit",
        },
        {
            "symbol": flat,
            "side": "buy",
            "position_side": "long",
            "price": 98.0,
            "qty": 1.0,
            "reduce_only": False,
            "type": "limit",
        },
    ]

    kept = await market_data.filter_fresh_market_snapshot_creations(
        bot, orders, planning_snapshot=planning_snap
    )
    assert [order["symbol"] for order in kept] == [held]
    assert hsl_live.owner(bot).quotes[held].source == market_data.DEGRADED_QUOTE_SOURCE_RECENT_1M

    # If the candle cache is empty, even the held close must fail closed at pre-create.
    cm._cache.clear()
    kept_without_candles = await market_data.filter_fresh_market_snapshot_creations(
        bot, [orders[0]], planning_snapshot=planning_snap
    )
    assert kept_without_candles == []


@pytest.mark.asyncio
async def test_degraded_candle_fallback_blocks_fresh_entries_on_flat_sides_and_resting_only_symbols(
    tmp_path, monkeypatch
):
    import numpy as np
    from ccxt.base.errors import RequestTimeout
    import passivbot as pb
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager
    from live import market_data, market_snapshot
    from live.freshness import FreshnessLedger
    from live.planning_snapshot import PlanningSnapshot

    base_minute = 1_800_000_000_000
    last_final = base_minute - 60_000
    now = base_minute + 15_000
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: now)

    hedge_sym = "BTC/USDT:USDT"  # long held, short flat
    resting_only_sym = "ETH/USDT:USDT"  # flat on both sides, only has a resting entry order
    cm = CandlestickManager(exchange=None, exchange_name="bybit", cache_dir=str(tmp_path / "c"))
    monkeypatch.setattr(cm, "_now_ms", lambda: now)
    row = np.array([(last_final, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    cm._cache[hedge_sym] = row.copy()
    cm._cache[resting_only_sym] = row.copy()

    async def always_fail(*_args):
        raise RequestTimeout("rest outage")

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.exchange = "bybit"
    bot.config = {}
    bot.positions = {
        hedge_sym: {"long": {"size": 1.0}, "short": {"size": 0.0}},
        resting_only_sym: {"long": {"size": 0.0}, "short": {"size": 0.0}},
    }
    bot.open_orders = {
        resting_only_sym: [{"id": "ord-1", "symbol": resting_only_sym, "side": "buy"}]
    }
    bot.cm = cm
    bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=always_fail,
        fetch_tickers_for_symbols=always_fail,
        ticker_strategy="bulk",
    )
    ledger = FreshnessLedger(now_ms=now)
    ledger.begin_epoch(now_ms=now)
    for surface in ("balance", "positions", "open_orders", "market_snapshot"):
        ledger.stamp(surface, now_ms=now)
    bot._freshness_ledger = ledger
    bar_close = last_final + 60_000
    initial_snaps = {
        hedge_sym: market_snapshot.MarketSnapshot(
            hedge_sym, 100.0, 100.0, 100.0, bar_close, "recent_1m_candle_fallback"
        ),
        resting_only_sym: market_snapshot.MarketSnapshot(
            resting_only_sym, 100.0, 100.0, 100.0, bar_close, "recent_1m_candle_fallback"
        ),
    }
    planning_snap = PlanningSnapshot.capture(
        ts_ms=now,
        exchange="bybit",
        user="unit",
        ledger=ledger,
        required_surfaces=("balance", "positions", "open_orders", "market_snapshot"),
        min_epochs={"balance": 1, "positions": 1, "open_orders": 1, "market_snapshot": 1},
        symbols=(hedge_sym, resting_only_sym),
        market_snapshots=initial_snaps,
        market_snapshot_max_age_ms=10_000,
    )
    orders = [
        # Allowed: reduce-only close on held long side.
        {
            "symbol": hedge_sym,
            "side": "sell",
            "position_side": "long",
            "price": 102.0,
            "qty": 1.0,
            "reduce_only": True,
            "type": "limit",
        },
        # Blocked: fresh entry on flat short side of a held hedge symbol.
        {
            "symbol": hedge_sym,
            "side": "sell",
            "position_side": "short",
            "price": 101.0,
            "qty": 1.0,
            "reduce_only": False,
            "pb_order_type": "entry_initial_normal_short",
            "type": "limit",
        },
        # Blocked: fresh entry on flat symbol whose only managed fact is a resting order.
        {
            "symbol": resting_only_sym,
            "side": "buy",
            "position_side": "long",
            "price": 98.0,
            "qty": 1.0,
            "reduce_only": False,
            "pb_order_type": "entry_initial_normal_long",
            "type": "limit",
        },
    ]

    kept = await market_data.filter_fresh_market_snapshot_creations(
        bot, orders, planning_snapshot=planning_snap
    )
    assert len(kept) == 1
    assert kept[0]["symbol"] == hedge_sym and kept[0]["reduce_only"] is True


@pytest.mark.asyncio
async def test_recent_1m_candle_fallback_carries_factual_bar_close_and_expires_at_80s(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import numpy as np
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager
    from live import market_data, market_snapshot
    from live.freshness import FreshnessLedger
    from live.planning_snapshot import PlanningSnapshot

    bar_ts = 1_800_000_000_000
    bar_close = bar_ts + 60_000
    cm = CandlestickManager(exchange=None, exchange_name="bybit", cache_dir=str(tmp_path / "c"))
    sym = "BTC/USDT:USDT"
    cm._cache[sym] = np.array([(bar_ts, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    bot = SimpleNamespace(cm=cm, _live_market_snapshot_max_age_ms=lambda: 10_000)

    # At 79,999ms after bar close: admitted with factual fetched_ms == bar_close.
    t_valid = bar_close + 79_999
    monkeypatch.setattr(cm, "_now_ms", lambda: t_valid)
    snaps, _ = market_data._resolve_degraded_managed_quote_fallbacks(bot, [sym], now_ms=t_valid)
    snap = snaps[sym]
    assert snap.fetched_ms == bar_close
    assert snap.is_fresh(t_valid, 10_000) is True
    # 2ms later (80,001ms after bar close): MUST expire, never extended to 88,999ms!
    assert snap.is_fresh(bar_close + 80_001, 10_000) is False

    ledger = FreshnessLedger(now_ms=t_valid)
    ledger.begin_epoch(now_ms=t_valid)
    ledger.stamp("market_snapshot", now_ms=t_valid)
    psnap = PlanningSnapshot.capture(
        ts_ms=t_valid,
        exchange="bybit",
        user="unit",
        ledger=ledger,
        required_surfaces=("market_snapshot",),
        min_epochs={"market_snapshot": 1},
        symbols=(sym,),
        market_snapshots={sym: snap},
        market_snapshot_max_age_ms=10_000,
    )
    assert psnap.invalid_details(now_ms=t_valid) == []
    assert any(
        row["reason"] == "snapshot_too_old"
        for row in psnap.invalid_details(now_ms=bar_close + 80_001)
    )


@pytest.mark.asyncio
async def test_replayed_ws_cache_row_does_not_refresh_live_ws_quote_clock(tmp_path, monkeypatch):
    from candlestick_manager import CandlestickManager

    base_minute = 1_800_000_000_000
    now = [base_minute + 1_000]
    cm = CandlestickManager(exchange=None, exchange_name="bybit", cache_dir=str(tmp_path / "c"))
    monkeypatch.setattr(cm, "_now_ms", lambda: now[0])
    sym = "BTC/USDT:USDT"

    # 1. Reconnect priming (first snapshot) must NOT populate _live_ws_last_price.
    await cm.ingest_live_ws_ohlcv(
        sym, [[base_minute, 100.0, 101.0, 99.0, 100.0, 5.0]]
    )
    assert cm.get_recent_live_ws_price(sym, now_ms=now[0], max_age_ms=10_000) is None

    # 2. Fresh update on current minute at second 2 sets observed_ms = base_minute + 2_000.
    now[0] = base_minute + 2_000
    await cm.ingest_live_ws_ohlcv(
        sym, [[base_minute, 100.0, 102.0, 99.0, 101.5, 6.0]]
    )
    obs = cm.get_recent_live_ws_price(sym, now_ms=now[0], max_age_ms=10_000)
    assert obs == (101.5, base_minute + 2_000, base_minute)

    # 3. At second 50, replaying the UNCHANGED current-minute row alongside a correction to a
    #    historical bucket must NOT renew observed_ms; the quote stays expired past 10s!
    now[0] = base_minute + 50_000
    await cm.ingest_live_ws_ohlcv(
        sym,
        [
            [base_minute - 60_000, 99.0, 100.0, 98.0, 99.5, 4.0],
            [base_minute, 100.0, 102.0, 99.0, 101.5, 6.0],
        ],
    )
    assert cm.get_recent_live_ws_price(sym, now_ms=now[0], max_age_ms=10_000) is None


@pytest.mark.asyncio
async def test_bulk_fallback_preserves_backoff_handles_prefer_symbols_not_supported_and_dedups_diagnostic():
    from ccxt.base.errors import NotSupported, RateLimitExceeded, RequestTimeout

    # 1. Owner-directed backoff (RateLimitExceeded / Retry-After) must propagate immediately
    #    without invoking symbol fallback.
    symbol_calls = 0

    async def bulk_rate_limited():
        err = RateLimitExceeded("429 too many requests")
        err.retry_after_seconds = 30.0
        raise err

    async def sym_fetch(symbols):
        nonlocal symbol_calls
        symbol_calls += 1
        return {s: {"bid": 100.0, "ask": 100.0, "last": 100.0} for s in symbols}

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=bulk_rate_limited,
        fetch_fallback_tickers_for_symbols=sym_fetch,
        ticker_strategy="bulk",
    )
    with pytest.raises(RateLimitExceeded) as raised:
        await provider.get_snapshots(["BTC/USDT:USDT"])
    assert getattr(raised.value, "retry_after_seconds", 0.0) == 30.0
    assert symbol_calls == 0

    # 2. prefer_symbols=True on a bulk-strategy venue whose symbol fallback raises NotSupported
    #    raises MarketSnapshotUnavailable (not raw NotSupported) so partition retries can continue.
    async def sym_unsupported(_symbols):
        raise NotSupported("no single ticker")

    provider_unsup = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=bulk_rate_limited,
        fetch_fallback_tickers_for_symbols=sym_unsupported,
        ticker_strategy="bulk",
    )
    with pytest.raises(MarketSnapshotUnavailable):
        await provider_unsup.get_snapshots(["BTC/USDT:USDT"], prefer_symbols=True)

    # 3. Multiple concurrent readers sharing one failed bulk flight emit ONE fallback diagnostic.
    gate = asyncio.Event()
    diagnostics = []

    async def slow_bulk_fail():
        await gate.wait()
        raise RequestTimeout("bulk timeout")

    provider_dedup = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=slow_bulk_fail,
        fetch_fallback_tickers_for_symbols=sym_fetch,
        ticker_strategy="bulk",
        fallback_observer=diagnostics.append,
    )
    t1 = asyncio.create_task(provider_dedup.get_snapshots(["BTC/USDT:USDT"]))
    t2 = asyncio.create_task(provider_dedup.get_snapshots(["ETH/USDT:USDT"]))
    await asyncio.sleep(0)
    gate.set()
    res1, res2 = await asyncio.gather(t1, t2)
    assert "BTC/USDT:USDT" in res1 and "ETH/USDT:USDT" in res2
    assert len(diagnostics) == 1
    assert diagnostics[0]["action"] == "fallback_symbols"


@pytest.mark.asyncio
async def test_ccxt_bot_fallback_tickers_uses_genuinely_symbol_scoped_fetch_ticker():
    from exchanges.ccxt_bot import CCXTBot

    calls = []

    class FakeCCA:
        has = {"fetchTicker": True, "fetchTickers": True}

        async def fetch_ticker(self, symbol):
            calls.append(("fetch_ticker", symbol))
            return {"bid": 100.0, "ask": 101.0, "last": 100.5}

        async def fetch_tickers(self, symbols=None):
            calls.append(("fetch_tickers", symbols))
            raise AssertionError("must not call bulk fetch_tickers during single-symbol fallback")

    bot = CCXTBot.__new__(CCXTBot)
    bot.exchange = "bybit"
    bot.cca = FakeCCA()
    bot.markets_dict = {"BTC/USDT:USDT": {}, "ETH/USDT:USDT": {}}

    assert bot._supports_distinct_symbol_ticker_fallback() is True
    tickers = await bot.fetch_fallback_tickers_for_symbols(["BTC/USDT:USDT", "ETH/USDT:USDT"])
    assert sorted(calls) == [
        ("fetch_ticker", "BTC/USDT:USDT"),
        ("fetch_ticker", "ETH/USDT:USDT"),
    ]
    assert set(tickers) == {"BTC/USDT:USDT", "ETH/USDT:USDT"}


@pytest.mark.asyncio
async def test_hyperliquid_partial_allmids_retains_primary_price_and_respects_shutdown(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import numpy as np
    from ccxt.base.errors import RequestTimeout
    import passivbot as pb
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager
    from live import market_data, market_snapshot

    base_minute = 1_800_000_000_000
    last_final = base_minute - 60_000
    now = base_minute + 15_000
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: now)

    sym_a = "BTC/USDT:USDT"
    sym_b = "ETH/USDT:USDT"
    cm = CandlestickManager(exchange=None, exchange_name="hyperliquid", cache_dir=str(tmp_path / "c"))
    monkeypatch.setattr(cm, "_now_ms", lambda: now)
    cm._cache[sym_a] = np.array([(last_final, 100.0, 100.0, 100.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    cm._cache[sym_b] = np.array([(last_final, 50.0, 50.0, 50.0, 50.0, 10.0)], dtype=CANDLE_DTYPE)

    async def fail_primary(*_args):
        raise RequestTimeout("primary timeout")

    hl_calls = 0

    async def hl_fetch(_url, **_kwargs):
        nonlocal hl_calls
        hl_calls += 1
        # First response contains A=120; a redundant second call returns empty.
        return {"BTC": "120.0"} if hl_calls == 1 else {}

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.exchange = "hyperliquid"
    bot.config = {}
    bot.stop_signal_received = False
    bot.symbol_ids = {sym_a: "BTC", sym_b: "ETH"}
    bot.positions = {
        sym_a: {"long": {"size": 1.0}},
        sym_b: {"long": {"size": 1.0}},
    }
    bot.open_orders = {}
    bot.cm = cm
    bot.cca = SimpleNamespace(fetch=hl_fetch)
    bot._hl_info_url = lambda: "https://example.invalid/info"
    bot.fetch_tickers_for_symbols = fail_primary
    bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=fail_primary,
        fetch_tickers_for_symbols=fail_primary,
        ticker_strategy="symbols",
    )

    snaps = await market_data.get_orchestrator_market_snapshots(bot, [sym_a, sym_b])
    # Must issue ONLY ONE allMids request and retain A's primary allMids price of 120.0!
    assert hl_calls == 1
    assert snaps[sym_a].source == "hyperliquid_all_mids"
    assert snaps[sym_a].last == pytest.approx(120.0)
    # Only B uses degraded candle fallback.
    assert snaps[sym_b].source == market_data.DEGRADED_QUOTE_SOURCE_RECENT_1M
    assert snaps[sym_b].last == pytest.approx(50.0)

    # Shutdown beginning while allMids is in flight must propagate unavailable, NOT return candles.
    async def hl_fetch_then_close(_url, **_kwargs):
        bot.market_snapshot_provider._closing = True
        return {}

    bot.cca = SimpleNamespace(fetch=hl_fetch_then_close)
    with pytest.raises(MarketSnapshotUnavailable):
        await market_data.get_orchestrator_market_snapshots(bot, [sym_a, sym_b])


@pytest.mark.asyncio
async def test_provider_shutdown_during_successful_scoped_fallback_never_caches_or_returns():
    from ccxt.base.errors import RequestTimeout

    async def fail_bulk():
        raise RequestTimeout("bulk down")

    provider = None

    async def fallback_returning_during_shutdown(symbols):
        provider._closing = True
        return {
            sym: {"bid": 100.0, "ask": 100.5, "last": 100.2}
            for sym in symbols
        }

    provider = MarketSnapshotProvider(
        exchange_name="gateio",
        fetch_tickers=fail_bulk,
        fetch_fallback_tickers_for_symbols=fallback_returning_during_shutdown,
        supports_distinct_symbol_fallback=True,
        ticker_strategy="bulk",
    )
    with pytest.raises(MarketSnapshotUnavailable):
        await provider.get_snapshots(["BTC/USDT:USDT"], max_age_ms=10_000)
    assert provider._cache == {}


@pytest.mark.asyncio
async def test_incomplete_bulk_missing_symbol_retry_preserves_owner_backoff():
    from ccxt.base.errors import RateLimitExceeded

    async def partial_bulk():
        return {"BTC/USDT:USDT": {"bid": 100.0, "ask": 100.5, "last": 100.2}}

    rate_err = RateLimitExceeded("429 too many requests")
    rate_err.retry_after_seconds = 30.0

    async def fail_missing_symbols(symbols):
        raise rate_err

    provider = MarketSnapshotProvider(
        exchange_name="gateio",
        fetch_tickers=partial_bulk,
        fetch_tickers_for_symbols=fail_missing_symbols,
        ticker_strategy="bulk",
    )
    with pytest.raises(RateLimitExceeded) as raised:
        await provider.get_snapshots(
            ["BTC/USDT:USDT", "ETH/USDT:USDT"], max_age_ms=10_000
        )
    assert raised.value is rate_err
    assert getattr(raised.value, "retry_after_seconds", None) == 30.0


@pytest.mark.asyncio
async def test_ccxt_fallback_stops_queued_reads_on_backoff_and_preserves_per_symbol_receipt_and_weex(
    monkeypatch,
):
    from types import SimpleNamespace
    from ccxt.base.errors import RateLimitExceeded
    from exchanges.ccxt_bot import CCXTBot
    from exchanges.weex import WeexBot
    from live import market_snapshot
    import utils as pb_utils

    # 1. Owner-directed backoff on first symbol must stop launching queued calls in a 25-symbol cohort.
    calls = []
    rate_err = RateLimitExceeded("429 rate limited")
    rate_err.retry_after_seconds = 30.0

    async def fetch_ticker_rate_limited(sym):
        calls.append(sym)
        if len(calls) == 1:
            raise rate_err
        await asyncio.sleep(0.05)
        return {"bid": 10.0, "ask": 10.1, "last": 10.05}

    bot = CCXTBot.__new__(CCXTBot)
    bot.exchange = "bybit"
    bot.markets_dict = {f"C{i}/USDT:USDT": {} for i in range(25)}
    bot.cca = SimpleNamespace(
        has={"fetchTicker": True}, fetch_ticker=fetch_ticker_rate_limited
    )
    with pytest.raises(RateLimitExceeded) as raised:
        await bot.fetch_fallback_tickers_for_symbols(list(bot.markets_dict.keys()))
    assert raised.value is rate_err
    assert len(calls) <= 4

    # 2. Per-symbol local receipt timestamp prevents slow sibling B from renewing fast quote A.
    clock = [1_800_000_001_000]
    monkeypatch.setattr(pb_utils, "utc_ms", lambda: clock[0])
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: clock[0])
    sym_a, sym_b = "BTC/USDT:USDT", "ETH/USDT:USDT"

    async def fetch_ticker_staggered(sym):
        if sym == sym_a:
            return {"bid": 100.0, "ask": 100.5, "last": 100.2}
        await asyncio.sleep(0.01)
        clock[0] += 20_000  # B arrives 20 seconds after A
        return {"bid": 50.0, "ask": 50.5, "last": 50.2}

    bot2 = CCXTBot.__new__(CCXTBot)
    bot2.exchange = "bybit"
    bot2.markets_dict = {sym_a: {}, sym_b: {}}
    bot2.cca = SimpleNamespace(
        has={"fetchTicker": True}, fetch_ticker=fetch_ticker_staggered
    )

    async def fail_bulk():
        from ccxt.base.errors import RequestTimeout
        raise RequestTimeout("bulk failed")

    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fail_bulk,
        fetch_fallback_tickers_for_symbols=bot2.fetch_fallback_tickers_for_symbols,
        supports_distinct_symbol_fallback=True,
        ticker_strategy="bulk",
    )
    # At t=21s, A's true age is 20s > 10s TTL -> must fail completeness instead of renewing A to t=21s!
    with pytest.raises(MarketSnapshotUnavailable):
        await provider.get_snapshots([sym_a, sym_b], max_age_ms=10_000)
    assert provider._cache[sym_a].fetched_ms == 1_800_000_001_000
    assert provider._cache[sym_b].fetched_ms == 1_800_000_021_000

    # 3. WeexBot disables single-symbol fetch_ticker fallback because pinned CCXT swap
    #    fetch_ticker lacks bid/ask, avoiding wasted fallback requests on WEEX.
    weex = WeexBot.__new__(WeexBot)
    weex.exchange = "weex"
    weex.markets_dict = {sym_a: {}}
    weex.symbol_ids_inv = {"cmt_btcusdt": sym_a}
    weex_fallback_calls = []

    async def weex_fetch_ticker(sym):
        weex_fallback_calls.append(sym)
        return {"symbol": sym, "bid": None, "ask": None, "last": 100.2}

    weex.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=weex_fetch_ticker)
    assert weex._supports_distinct_symbol_ticker_fallback() is False
    weex_provider = MarketSnapshotProvider(
        exchange_name="weex",
        fetch_tickers=fail_bulk,
        fetch_fallback_tickers_for_symbols=None,
        supports_distinct_symbol_fallback=weex._supports_distinct_symbol_ticker_fallback(),
        ticker_strategy="bulk",
    )
    with pytest.raises(MarketSnapshotUnavailable):
        await weex_provider.get_snapshots([sym_a], max_age_ms=10_000)
    assert weex_fallback_calls == []


@pytest.mark.asyncio
async def test_partition_market_quotes_retains_hyperliquid_partials_and_aborts_on_backoff(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import numpy as np
    from ccxt.base.errors import RateLimitExceeded, RequestTimeout
    import passivbot as pb
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager
    from exchanges.ccxt_bot import CCXTBot
    from live import market_data, market_snapshot

    base_minute = 1_800_000_000_000
    last_final = base_minute - 60_000
    now = base_minute + 15_000
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: now)

    # 1. Hyperliquid partial cohort (held A + flat B): first allMids returns A=120,
    #    subsequent reads return empty; partition_market_quotes retains A without re-probing A.
    sym_a, sym_b = "BTC/USDT:USDT", "ETH/USDT:USDT"
    cm = CandlestickManager(exchange=None, exchange_name="hyperliquid", cache_dir=str(tmp_path / "hl"))
    monkeypatch.setattr(cm, "_now_ms", lambda: now)
    cm._cache[sym_a] = np.array([(last_final, 100.0, 100.0, 100.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    hl_calls = []

    async def fail_primary(*_args):
        raise RequestTimeout("primary timeout")

    async def hl_fetch_once(_url, **_kwargs):
        hl_calls.append(1)
        return {"BTC": "120.0"} if len(hl_calls) == 1 else {}

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.exchange = "hyperliquid"
    bot.config = {}
    bot.stop_signal_received = False
    bot.symbol_ids = {sym_a: "BTC", sym_b: "ETH"}
    bot.positions = {sym_a: {"long": {"size": 1.0}}}
    bot.open_orders = {}
    bot.cm = cm
    bot.cca = SimpleNamespace(fetch=hl_fetch_once)
    bot._hl_info_url = lambda: "https://example.invalid/info"
    bot.fetch_tickers_for_symbols = fail_primary
    bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=fail_primary,
        fetch_tickers_for_symbols=fail_primary,
        ticker_strategy="symbols",
    )

    resolved = await market_data.partition_market_quotes(
        [sym_a, sym_b],
        lambda syms: market_data.get_orchestrator_market_snapshots(
            bot, syms, prefer_symbols=(len(syms) == 1)
        ),
        max_age_ms=10_000,
        priority_symbols={sym_a},
        partial_value=lambda snap: snap,
    )
    assert set(resolved) == {sym_a}
    assert resolved[sym_a].source == "hyperliquid_all_mids"
    assert resolved[sym_a].last == pytest.approx(120.0)
    assert len(hl_calls) <= 2  # initial cohort + at most one probe for missing flat B (never re-probing A)

    # 1b. update_effective_min_cost MUST project Hyperliquid partial MarketSnapshots to numeric
    #     floats (zero TypeError) and update BTC while omitting unavailable ETH.
    hl_calls.clear()
    bot.active_symbols = [sym_a, sym_b]
    bot.get_symbols_approved_or_has_pos = lambda: {sym_a, sym_b}
    bot.effective_min_cost = {sym_a: 5.0, sym_b: 5.0}
    bot.c_mults = {sym_a: 1.0, sym_b: 1.0}
    bot.min_qtys = {sym_a: 0.1, sym_b: 0.1}
    bot.min_costs = {sym_a: 5.0, sym_b: 5.0}
    bot.qty_steps = {sym_a: 0.01, sym_b: 0.01}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._report_missing_quotes = lambda *a, **kw: None
    await pb.Passivbot.update_effective_min_cost(bot)
    assert sym_a in bot.effective_min_cost
    assert bot.effective_min_cost[sym_a] == pytest.approx(12.0)  # max(min_cost=5, min_qty=0.1 * 120)
    assert sym_b not in bot.effective_min_cost

    # 2. Bulk-to-partition 26-symbol cohort MUST abort queued partition probes AND cancel
    #    unwatched provider-owned sibling tasks waiting behind a transport throttle.
    symbols_26 = [f"C{i}/USDT:USDT" for i in range(26)]
    probe_calls = []
    dispatched_after_throttle = []
    cancelled_siblings = []
    throttle_release = asyncio.Event()
    seven_waiting = asyncio.Event()
    waiting_count = 0
    rate_err = RateLimitExceeded("429 partition backoff")
    rate_err.retry_after_seconds = 30.0

    async def fetch_ticker_partition_backoff(sym):
        nonlocal waiting_count
        probe_calls.append(sym)
        if len(probe_calls) == 1:
            await asyncio.wait_for(seven_waiting.wait(), timeout=2.0)
            raise rate_err
        waiting_count += 1
        if waiting_count >= 7:
            seven_waiting.set()
        try:
            await throttle_release.wait()
        except asyncio.CancelledError:
            cancelled_siblings.append(sym)
            raise
        dispatched_after_throttle.append(sym)
        return {"bid": 10.0, "ask": 10.1, "last": 10.05}

    adapter = CCXTBot.__new__(CCXTBot)
    adapter.exchange = "bybit"
    adapter.markets_dict = {s: {} for s in symbols_26}
    adapter.cca = SimpleNamespace(
        has={"fetchTicker": True}, fetch_ticker=fetch_ticker_partition_backoff
    )
    provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fail_primary,
        fetch_fallback_tickers_for_symbols=adapter.fetch_fallback_tickers_for_symbols,
        supports_distinct_symbol_fallback=True,
        ticker_strategy="bulk",
    )
    with pytest.raises(RateLimitExceeded) as raised:
        await market_data.partition_market_quotes(
            symbols_26,
            lambda syms: provider.get_snapshots(
                syms, max_age_ms=10_000, prefer_symbols=(len(syms) == 1)
            ),
            max_age_ms=10_000,
        )
    assert raised.value is rate_err
    assert getattr(raised.value, "retry_after_seconds", None) == 30.0
    assert len(probe_calls) == 8
    assert len(cancelled_siblings) == 7
    throttle_release.set()
    await asyncio.sleep(0)
    assert dispatched_after_throttle == []

    # 3. Abandoned shared fallback task raising NotSupported after reader timeout MUST NOT
    #    poison subsequent get_snapshots() via raise_pending_failure().
    from ccxt.base.errors import NotSupported

    release_unsupported = asyncio.Event()

    async def slow_unsupported(_syms):
        await release_unsupported.wait()
        raise NotSupported("single-symbol fallback unsupported")

    provider_unsup = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fail_primary,
        fetch_fallback_tickers_for_symbols=slow_unsupported,
        supports_distinct_symbol_fallback=True,
        ticker_strategy="bulk",
    )
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            provider_unsup.get_snapshots([sym_a], max_age_ms=10_000, prefer_symbols=True),
            timeout=0.02,
        )
    release_unsupported.set()
    await asyncio.sleep(0.01)
    # Next reader must see MarketSnapshotUnavailable (NOT raw NotSupported from raise_pending_failure).
    with pytest.raises(MarketSnapshotUnavailable):
        await provider_unsup.get_snapshots([sym_a], max_age_ms=10_000, prefer_symbols=True)

    # 4. BinanceBot uses symbol-scoped fapipublic_get_ticker_bookticker (with real bid/ask)
    #    for single-symbol fallback instead of 24h stats fetch_ticker.
    from exchanges import binance as binance_mod
    from exchanges.binance import BinanceBot

    monkeypatch.setattr(binance_mod, "utc_ms", lambda: now)

    binance = BinanceBot.__new__(BinanceBot)
    binance.exchange = "binance"
    binance.markets_dict = {sym_a: {}}
    binance.symbol_ids = {sym_a: "BTCUSDT"}
    book_calls = []

    async def fake_binance_bookticker(params=None):
        book_calls.append(params)
        return {
            "symbol": "BTCUSDT",
            "bidPrice": "100.0",
            "askPrice": "100.4",
            "time": now,
        }

    binance.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=fake_binance_bookticker)
    assert binance._supports_distinct_symbol_ticker_fallback() is True
    binance_provider = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=fail_primary,
        fetch_fallback_tickers_for_symbols=binance.fetch_fallback_tickers_for_symbols,
        supports_distinct_symbol_fallback=True,
        ticker_strategy="bulk",
    )
    binance_snaps = await binance_provider.get_snapshots([sym_a], max_age_ms=10_000)
    assert book_calls == [{"symbol": "BTCUSDT"}]
    assert binance_snaps[sym_a].bid == pytest.approx(100.0)
    assert binance_snaps[sym_a].ask == pytest.approx(100.4)
    assert binance_snaps[sym_a].last == pytest.approx(100.2)

    # 4b. Binance fallback MUST reject mismatched response symbol and ambiguous multirow replies.
    async def fake_binance_mismatched(params=None):
        return {"symbol": "ETHUSDT", "bidPrice": "2000.0", "askPrice": "2001.0", "time": now}

    binance.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=fake_binance_mismatched)
    assert await binance.fetch_fallback_tickers_for_symbols([sym_a]) == {}

    async def fake_binance_multirow(params=None):
        return [
            {"symbol": "BTCUSDT", "bidPrice": "100.0", "askPrice": "100.4", "time": now},
            {"symbol": "ETHUSDT", "bidPrice": "2000.0", "askPrice": "2001.0", "time": now},
        ]

    binance.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=fake_binance_multirow)
    assert await binance.fetch_fallback_tickers_for_symbols([sym_a]) == {}


@pytest.mark.asyncio
async def test_r5_panic_backoff_unwinding_coalesce_and_pre_create_partial(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from ccxt.base.errors import RateLimitExceeded, RequestTimeout
    import passivbot as pb
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager
    from exchanges import binance as binance_mod
    from exchanges.binance import BinanceBot
    from live import market_data, market_snapshot

    base_minute = 1_800_000_000_000
    last_final = base_minute - 60_000
    now = base_minute + 15_000
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: now)
    monkeypatch.setattr(market_data, "_utc_ms", lambda: now)
    monkeypatch.setattr(binance_mod, "utc_ms", lambda: now)

    # 1. Panic-close 26-symbol Binance cohort MUST bound concurrency (<=8), cancel siblings
    #    on first owner-directed backoff, and dispatch zero probes after throttle opens.
    symbols_26 = [f"P{i}/USDT:USDT" for i in range(26)]
    panic_calls = []
    panic_after_throttle = []
    panic_cancelled = []
    panic_throttle_release = asyncio.Event()
    panic_seven_waiting = asyncio.Event()
    panic_waiting = 0
    panic_rate_err = RateLimitExceeded("429 panic backoff")
    panic_rate_err.retry_after_seconds = 30.0

    async def fail_bulk(*_a, **_kw):
        raise RequestTimeout("binance bulk timeout")

    async def panic_bookticker(params=None):
        nonlocal panic_waiting
        mid = (params or {}).get("symbol", "")
        panic_calls.append(mid)
        if len(panic_calls) == 1:
            await asyncio.wait_for(panic_seven_waiting.wait(), timeout=2.0)
            raise panic_rate_err
        panic_waiting += 1
        if panic_waiting >= 7:
            panic_seven_waiting.set()
        try:
            await panic_throttle_release.wait()
        except asyncio.CancelledError:
            panic_cancelled.append(mid)
            raise
        panic_after_throttle.append(mid)
        return {"symbol": mid, "bidPrice": "10.0", "askPrice": "10.1", "time": now}

    b_bot = BinanceBot.__new__(BinanceBot)
    b_bot.exchange = "binance"
    b_bot.config = {}
    b_bot.stop_signal_received = False
    b_bot.markets_dict = {s: {} for s in symbols_26}
    b_bot.symbol_ids = {s: f"P{i}USDT" for i, s in enumerate(symbols_26)}
    b_bot.positions = {s: {"long": {"size": 1.0}} for s in symbols_26}
    b_bot.open_orders = {}
    b_bot._hsl_protective_unavailable_symbols = set()
    b_bot.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=panic_bookticker)
    b_bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=fail_bulk,
        fetch_fallback_tickers_for_symbols=b_bot.fetch_fallback_tickers_for_symbols,
        supports_distinct_symbol_fallback=True,
        ticker_strategy="bulk",
    )
    b_bot._protective_panic_target_psides_by_symbol = lambda: {s: {"long"} for s in symbols_26}
    b_bot._live_market_snapshot_max_age_ms = lambda: 10_000
    b_bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
    b_bot._get_orchestrator_market_snapshots = (
        lambda syms, prefer_symbols=False: market_data.get_orchestrator_market_snapshots(
            b_bot, syms, prefer_symbols=prefer_symbols
        )
    )

    with pytest.raises(RateLimitExceeded) as panic_exc_info:
        await pb.Passivbot.calc_protective_panic_ideal_orders_orchestrator(
            b_bot, target_psides_by_symbol={s: {"long"} for s in symbols_26}
        )
    assert panic_exc_info.value is panic_rate_err
    assert len(panic_calls) <= 8
    assert len(panic_cancelled) == 7
    panic_throttle_release.set()
    await asyncio.sleep(0.01)
    assert panic_after_throttle == []

    # 2. A new reader arriving while a backoff-cancelled symbol task is still unwinding
    #    MUST NOT coalesce onto the cancelling task or receive bare CancelledError,
    #    while provider.pending_tasks() retains teardown ownership of the unwinding task.
    sym_unwind = "SOL/USDT:USDT"
    sym_trigger = "AVAX/USDT:USDT"
    unwind_entered = asyncio.Event()
    unwind_release = asyncio.Event()
    unwind_attempts = 0

    async def slow_unwind_fetch(syms):
        nonlocal unwind_attempts
        if syms == [sym_trigger]:
            err = RateLimitExceeded("trigger backoff")
            err.retry_after_seconds = 30.0
            raise err
        unwind_attempts += 1
        if unwind_attempts == 1:
            unwind_entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Hold in cleanup/finally while unwinding so a new reader arrives mid-cancel.
                await unwind_release.wait()
                raise
        return {sym_unwind: {"bid": 50.0, "ask": 50.2, "last": 50.1}}

    provider_unwind = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fail_bulk,
        fetch_fallback_tickers_for_symbols=slow_unwind_fetch,
        supports_distinct_symbol_fallback=True,
        ticker_strategy="bulk",
    )
    # Start first reader on sym_unwind and abandon it via reader timeout.
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            provider_unwind.get_snapshots([sym_unwind], max_age_ms=10_000, prefer_symbols=True),
            timeout=0.02,
        )
    await asyncio.wait_for(unwind_entered.wait(), timeout=1.0)
    # Trigger owner-directed backoff on sym_trigger -> cancels unwatched sym_unwind task.
    with pytest.raises(RateLimitExceeded):
        await provider_unwind.get_snapshots([sym_trigger], max_age_ms=10_000, prefer_symbols=True)
    # Unwinding task is still pending & owned by provider teardown, but excluded from coalescing.
    assert len(provider_unwind.pending_tasks()) == 1
    fresh_snaps = await provider_unwind.get_snapshots(
        [sym_unwind], max_age_ms=10_000, prefer_symbols=True
    )
    assert fresh_snaps[sym_unwind].last == pytest.approx(50.1)
    assert unwind_attempts == 2
    unwind_release.set()
    await provider_unwind.wait_pending(timeout_seconds=1.0)
    assert provider_unwind.pending_tasks() == ()

    # 3. Pre-create gate MUST preserve a fresh Hyperliquid partial (held BTC close passes
    #    while missing flat ETH entry is skipped) when follow-up probes return empty.
    sym_btc, sym_eth = "BTC/USDT:USDT", "ETH/USDT:USDT"
    hl_calls = []

    async def hl_once(_url, **_kw):
        hl_calls.append(1)
        return {"BTC": "125.0"} if len(hl_calls) == 1 else {}

    cm_hl = CandlestickManager(exchange=None, exchange_name="hyperliquid", cache_dir=str(tmp_path / "pc"))
    monkeypatch.setattr(cm_hl, "_now_ms", lambda: now)
    cm_hl._cache[sym_btc] = np.array([(last_final, 100.0, 100.0, 100.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    hl_bot = pb.Passivbot.__new__(pb.Passivbot)
    hl_bot.exchange = "hyperliquid"
    hl_bot.config = {}
    hl_bot.stop_signal_received = False
    hl_bot.symbol_ids = {sym_btc: "BTC", sym_eth: "ETH"}
    hl_bot.positions = {sym_btc: {"long": {"size": 1.0}}}
    hl_bot.open_orders = {}
    hl_bot.cm = cm_hl
    hl_bot.cca = SimpleNamespace(fetch=hl_once)
    hl_bot._hl_info_url = lambda: "https://example.invalid/info"
    hl_bot.fetch_tickers_for_symbols = fail_bulk
    hl_bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=fail_bulk,
        fetch_tickers_for_symbols=fail_bulk,
        ticker_strategy="symbols",
    )
    hl_bot._live_market_snapshot_max_age_ms = lambda: 10_000
    hl_bot._get_live_market_snapshots = (
        lambda syms, **kw: market_data.get_live_market_snapshots(hl_bot, syms, **kw)
    )
    hl_bot._ensure_freshness_ledger = lambda: SimpleNamespace(
        stamp=lambda *a, **kw: None, surface_signature=lambda _n: None
    )
    ledger_sig = {}

    def _rec_sig(syms, snaps):
        ledger_sig["sig"] = market_data.market_snapshot_signature(hl_bot, syms, snaps)

    hl_bot._record_market_snapshot_surface = _rec_sig
    hl_bot._market_snapshot_signature = (
        lambda syms, snaps: market_data.market_snapshot_signature(hl_bot, syms, snaps)
    )
    hl_bot._market_snapshot_signature_invalid = lambda syms: [
        {"symbol": s, "reason": "missing"}
        for s in syms
        if s not in {item[0] for item in ledger_sig.get("sig", ())}
    ]
    hl_bot._log_symbols = lambda syms, limit=12: ",".join(list(syms)[:limit])
    hl_bot._log_compact_symbol_payload = lambda payload: str(payload)
    hl_bot._current_planning_snapshot_invalid_for_creations = lambda _syms: []
    hl_bot._record_fresh_entry_blocks = lambda *a, **kw: None

    orders_in = [
        {"symbol": sym_btc, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 126.0},
        {"symbol": sym_eth, "position_side": "long", "reduce_only": False, "pb_order_type": "entry_initial_normal_long", "side": "buy", "qty": 0.5, "price": 2000.0},
    ]
    admitted = await market_data.filter_fresh_market_snapshot_creations(hl_bot, orders_in)
    assert [o["symbol"] for o in admitted] == [sym_btc]
    assert len(hl_calls) <= 2


@pytest.mark.asyncio
async def test_r6_abandoned_backoff_cancels_siblings_panic_expiry_and_degraded_partial_telemetry(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import numpy as np
    from ccxt.base.errors import RateLimitExceeded, RequestTimeout
    import passivbot as pb
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager
    from exchanges import binance as binance_mod
    from exchanges.binance import BinanceBot
    from live import market_data, market_snapshot
    from live.event_bus import EventTypes, ReasonCodes

    base_minute = 1_800_000_000_000
    last_final = base_minute - 60_000
    clock_ms = [base_minute + 15_000]
    monkeypatch.setattr(pb, "utc_ms", lambda: clock_ms[0])
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: clock_ms[0])
    monkeypatch.setattr(market_data, "_utc_ms", lambda: clock_ms[0])
    monkeypatch.setattr(binance_mod, "utc_ms", lambda: clock_ms[0])

    # 1. Abandoned 429 arriving AFTER panic probe deadline MUST cancel all 7 queued sibling
    #    provider tasks and retain the backoff for raise_pending_failure().
    symbols_26 = [f"Q{i}/USDT:USDT" for i in range(26)]
    abandoned_calls = []
    abandoned_after_throttle = []
    abandoned_cancelled = []
    release_429 = asyncio.Event()
    release_throttle = asyncio.Event()
    eight_entered = asyncio.Event()
    abandoned_rate_err = RateLimitExceeded("429 after panic deadline")
    abandoned_rate_err.retry_after_seconds = 30.0

    async def fail_bulk(*_a, **_kw):
        raise RequestTimeout("bulk timeout")

    async def late_bookticker(params=None):
        mid = (params or {}).get("symbol", "")
        abandoned_calls.append(mid)
        idx = len(abandoned_calls)
        if idx >= 8:
            eight_entered.set()
        if idx == 1:
            await release_429.wait()
            raise abandoned_rate_err
        try:
            await release_throttle.wait()
        except asyncio.CancelledError:
            abandoned_cancelled.append(mid)
            raise
        abandoned_after_throttle.append(mid)
        return {"symbol": mid, "bidPrice": "10.0", "askPrice": "10.1", "time": clock_ms[0]}

    b_bot = BinanceBot.__new__(BinanceBot)
    b_bot.exchange = "binance"
    b_bot.config = {}
    b_bot.stop_signal_received = False
    b_bot.markets_dict = {s: {} for s in symbols_26}
    b_bot.symbol_ids = {s: f"Q{i}USDT" for i, s in enumerate(symbols_26)}
    b_bot.positions = {s: {"long": {"size": 1.0}} for s in symbols_26}
    b_bot.open_orders = {}
    b_bot._hsl_protective_unavailable_symbols = set()
    b_bot.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=late_bookticker)
    provider = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=fail_bulk,
        fetch_fallback_tickers_for_symbols=b_bot.fetch_fallback_tickers_for_symbols,
        supports_distinct_symbol_fallback=True,
        ticker_strategy="bulk",
    )
    b_bot.market_snapshot_provider = provider
    b_bot._live_market_snapshot_max_age_ms = lambda: 100
    b_bot._live_market_snapshot_fetch_max_age_ms = lambda: 60  # 20ms panic probe deadline
    b_bot._get_orchestrator_market_snapshots = (
        lambda syms, prefer_symbols=False: market_data.get_orchestrator_market_snapshots(
            b_bot, syms, prefer_symbols=prefer_symbols
        )
    )
    # Panic cohort times out cleanly at 20ms before the 429 lands.
    from live import state_refresh

    with pytest.raises(state_refresh.AuthoritativeSurfaceUnavailable):
        await pb.Passivbot.calc_protective_panic_ideal_orders_orchestrator(
            b_bot, target_psides_by_symbol={s: {"long"} for s in symbols_26}
        )
    await asyncio.wait_for(eight_entered.wait(), timeout=1.0)
    assert len(abandoned_calls) == 8
    # Now the abandoned 429 completes -> MUST cancel all 7 unwatched siblings & retain backoff.
    release_429.set()
    await asyncio.sleep(0.02)
    assert len(abandoned_cancelled) == 7
    release_throttle.set()
    await asyncio.sleep(0.01)
    assert abandoned_after_throttle == []
    with pytest.raises(RateLimitExceeded) as pending_info:
        provider.raise_pending_failure()
    assert pending_info.value is abandoned_rate_err

    # 2. Panic partial quote that ages past 80s during a sibling probe MUST exclude only
    #    the expired symbol while stamping and keeping the still-fresh symbol.
    sym_a, sym_b, sym_c = "A/USDT:USDT", "B/USDT:USDT", "C/USDT:USDT"
    clock_ms[0] = base_minute + 19_900  # last_final is 79.9s old at start
    snap_a_expiring = market_snapshot.MarketSnapshot(
        symbol=sym_a, bid=10.0, ask=10.0, last=10.0, fetched_ms=last_final, source="recent_1m_candle_fallback"
    )
    snap_b_fresh = market_snapshot.MarketSnapshot(
        symbol=sym_b, bid=20.0, ask=20.2, last=20.1, fetched_ms=clock_ms[0], source="fetch_tickers"
    )
    stamped_cohorts = []
    panic_bot = pb.Passivbot.__new__(pb.Passivbot)
    panic_bot.exchange = "bybit"
    panic_bot.config = {}
    panic_bot.positions = {
        sym_a: {"long": {"size": 1.0}},
        sym_b: {"long": {"size": 1.0}},
        sym_c: {"long": {"size": 1.0}},
    }
    panic_bot.open_orders = {}
    panic_bot._hsl_protective_unavailable_symbols = set()
    panic_bot._live_market_snapshot_max_age_ms = lambda: 10_000
    panic_bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000

    async def fake_panic_orch(syms, prefer_symbols=False):
        if len(syms) == 3:
            err = MarketSnapshotUnavailable("missing C")
            err.partial_snapshots = {sym_a: snap_a_expiring, sym_b: snap_b_fresh}
            raise err
        # Probing missing C advances clock by 200ms -> sym_a is now 80.1s old (expired!), sym_b is 0.2s old (fresh!).
        clock_ms[0] = base_minute + 20_100
        raise MarketSnapshotUnavailable("C still missing")

    panic_bot._get_orchestrator_market_snapshots = fake_panic_orch
    panic_bot._record_market_snapshot_surface = lambda syms, snaps: stamped_cohorts.append((list(syms), dict(snaps)))
    from live import planning_gates

    class _StopAfterCapture(RuntimeError):
        pass

    monkeypatch.setattr(
        planning_gates,
        "build_protective_planning_snapshot",
        lambda _b, syms, snaps: (_ for _ in ()).throw(_StopAfterCapture(f"{syms}")),
    )
    with pytest.raises(_StopAfterCapture):
        await pb.Passivbot.calc_protective_panic_ideal_orders_orchestrator(
            panic_bot, target_psides_by_symbol={sym_a: {"long"}, sym_b: {"long"}, sym_c: {"long"}}
        )
    assert len(stamped_cohorts) == 1
    assert stamped_cohorts[0][0] == [sym_b]
    assert set(stamped_cohorts[0][1]) == {sym_b}
    assert panic_bot._hsl_protective_unavailable_symbols == {sym_a, sym_c}

    # 3. Pre-create gate accepting a degraded partial quote MUST emit market_quote_degraded_fallback.
    clock_ms[0] = base_minute + 15_000
    cm_deg = CandlestickManager(exchange=None, exchange_name="bybit", cache_dir=str(tmp_path / "deg"))
    monkeypatch.setattr(cm_deg, "_now_ms", lambda: clock_ms[0])
    cm_deg._cache[sym_a] = np.array([(last_final, 100.0, 100.0, 100.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    emitted_events = []
    deg_bot = pb.Passivbot.__new__(pb.Passivbot)
    deg_bot.exchange = "bybit"
    deg_bot.config = {}
    deg_bot.stop_signal_received = False
    deg_bot.positions = {sym_a: {"long": {"size": 1.0}}, sym_b: {"long": {"size": 1.0}}}
    deg_bot.open_orders = {}
    deg_bot.cm = cm_deg
    deg_bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fail_bulk,
        ticker_strategy="bulk",
    )
    deg_bot._live_market_snapshot_max_age_ms = lambda: 10_000
    deg_bot._get_live_market_snapshots = (
        lambda syms, **kw: market_data.get_live_market_snapshots(deg_bot, syms, **kw)
    )
    deg_bot._current_planning_snapshot_invalid_for_creations = lambda _syms: []
    deg_bot._record_fresh_entry_blocks = lambda *a, **kw: None
    deg_bot._log_symbols = lambda syms, limit=12: ",".join(list(syms)[:limit])
    deg_bot._log_compact_symbol_payload = lambda payload: str(payload)
    deg_bot._emit_live_event = lambda kind, **kw: emitted_events.append((kind, kw)) or True
    deg_sig = {}
    deg_bot._record_market_snapshot_surface = lambda syms, snaps: deg_sig.__setitem__(
        "sig", market_data.market_snapshot_signature(deg_bot, syms, snaps)
    )
    deg_bot._market_snapshot_signature = (
        lambda syms, snaps: market_data.market_snapshot_signature(deg_bot, syms, snaps)
    )
    deg_bot._market_snapshot_signature_invalid = lambda syms: [
        {"symbol": s, "reason": "missing"}
        for s in syms
        if s not in {item[0] for item in deg_sig.get("sig", ())}
    ]

    deg_orders = [
        {"symbol": sym_a, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 101.0},
        {"symbol": sym_b, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 201.0},
    ]
    admitted_deg = await market_data.filter_fresh_market_snapshot_creations(deg_bot, deg_orders)
    assert [o["symbol"] for o in admitted_deg] == [sym_a]
    degraded_evts = [
        kw
        for kind, kw in emitted_events
        if kind == EventTypes.RISK_INPUT_STATUS
        and kw.get("reason_code") == ReasonCodes.MARKET_QUOTE_DEGRADED_FALLBACK
    ]
    assert len(degraded_evts) == 1
    assert degraded_evts[0]["data"]["symbol"] == sym_a
    assert degraded_evts[0]["data"]["source"] == "recent_1m_candle_fallback"


@pytest.mark.asyncio
async def test_r7_hsl_backoff_aggregation_partial_admission_telemetry_and_batch_deadline(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import time as _time
    import numpy as np
    from ccxt.base.errors import RateLimitExceeded, RequestTimeout
    import passivbot as pb
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager
    from exchanges.ccxt_bot import CCXTBot
    from live import hsl_live, market_data, market_snapshot
    from live.event_bus import EventTypes, ReasonCodes

    base_minute = 1_800_000_000_000
    last_final = base_minute - 60_000
    clock_ms = [base_minute + 15_000]
    monkeypatch.setattr(pb, "utc_ms", lambda: clock_ms[0])
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: clock_ms[0])
    monkeypatch.setattr(market_data, "_utc_ms", lambda: clock_ms[0])

    # 1. Two abandoned backoffs (30s and 60s) completing together MUST raise a single typed
    #    dominant RateLimitExceeded (60s), NOT an ExceptionGroup, so pre-create and owners
    #    preserve backoff classification and the longest retry delay.
    err_30 = RateLimitExceeded("429 30s")
    err_30.retry_after_seconds = 30.0
    err_60 = RateLimitExceeded("429 60s")
    err_60.retry_after_seconds = 60.0
    rel_both = asyncio.Event()

    async def fail_both_backoffs(syms):
        await rel_both.wait()
        raise err_30 if syms == ["A/USDT:USDT"] else err_60

    async def fail_bulk(*_a, **_kw):
        raise RequestTimeout("bulk timeout")

    prov_agg = MarketSnapshotProvider(
        exchange_name="bybit",
        fetch_tickers=fail_bulk,
        fetch_fallback_tickers_for_symbols=fail_both_backoffs,
        supports_distinct_symbol_fallback=True,
        ticker_strategy="bulk",
    )
    for sym in ("A/USDT:USDT", "B/USDT:USDT"):
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                prov_agg.get_snapshots([sym], max_age_ms=10_000, prefer_symbols=True),
                timeout=0.02,
            )
    rel_both.set()
    await asyncio.sleep(0.02)
    with pytest.raises(RateLimitExceeded) as agg_info:
        prov_agg.raise_pending_failure()
    assert agg_info.value is err_60

    # 2. HSL acquire_quotes MUST NOT swallow owner-directed RateLimitExceeded as a transient miss.
    hsl_bot = SimpleNamespace()
    hsl_bot._get_orchestrator_market_snapshots = (
        lambda syms, record_surface=False: (_ for _ in ()).throw(err_30)
    )

    async def _raise_30(_syms, record_surface=False):
        raise err_30

    hsl_bot._get_orchestrator_market_snapshots = _raise_30
    owner = hsl_live.owner(hsl_bot)
    with pytest.raises(RateLimitExceeded) as hsl_exc:
        await owner.acquire_quotes(["A/USDT:USDT"])
    assert hsl_exc.value is err_30

    # 3. Deferred ordinary plan (degraded partial A + missing held B) MUST NOT emit degraded
    #    fallback telemetry; and pre-create admitting a primary partial MUST emit recovery.
    sym_a, sym_b = "A/USDT:USDT", "B/USDT:USDT"
    cm_ord = CandlestickManager(exchange=None, exchange_name="bybit", cache_dir=str(tmp_path / "ord"))
    monkeypatch.setattr(cm_ord, "_now_ms", lambda: clock_ms[0])
    cm_ord._cache[sym_a] = np.array([(last_final, 100.0, 100.0, 100.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    ord_events = []
    ord_bot = pb.Passivbot.__new__(pb.Passivbot)
    ord_bot.exchange = "bybit"
    ord_bot.config = {}
    ord_bot.stop_signal_received = False
    ord_bot.positions = {sym_a: {"long": {"size": 1.0}}, sym_b: {"long": {"size": 1.0}}}
    ord_bot.open_orders = {}
    ord_bot.cm = cm_ord
    ord_bot.market_snapshot_provider = MarketSnapshotProvider(
        exchange_name="bybit", fetch_tickers=fail_bulk, ticker_strategy="bulk"
    )
    ord_bot._live_market_snapshot_max_age_ms = lambda: 10_000
    ord_bot._emit_live_event = lambda kind, **kw: ord_events.append((kind, kw)) or True
    ord_bot._log_symbols = lambda syms, limit=12: ",".join(list(syms)[:limit])
    ord_bot._get_orchestrator_market_snapshots = (
        lambda syms, record_surface=True, **kw: market_data.get_orchestrator_market_snapshots(
            ord_bot, syms, **kw
        )
    )
    with pytest.raises(MarketSnapshotUnavailable):
        await pb.Passivbot._get_ordinary_market_snapshots(ord_bot, [sym_a, sym_b])
    assert not any(
        kw.get("reason_code") == ReasonCodes.MARKET_QUOTE_DEGRADED_FALLBACK
        for _, kw in ord_events
    )

    # Pre-create primary partial recovery after A was previously degraded.
    ord_bot._degraded_market_quote_state = {sym_a: {"count": 1, "source": "recent_1m_candle_fallback", "last_warn_monotonic": 0.0}}
    ord_bot._current_planning_snapshot_invalid_for_creations = lambda _syms: []
    ord_bot._record_fresh_entry_blocks = lambda *a, **kw: None
    ord_bot._log_compact_symbol_payload = lambda p: str(p)
    pc_sig = {}
    ord_bot._record_market_snapshot_surface = lambda syms, snaps: pc_sig.__setitem__(
        "sig", market_data.market_snapshot_signature(ord_bot, syms, snaps)
    )
    ord_bot._market_snapshot_signature = (
        lambda syms, snaps: market_data.market_snapshot_signature(ord_bot, syms, snaps)
    )
    ord_bot._market_snapshot_signature_invalid = lambda syms: [
        {"symbol": s, "reason": "missing"}
        for s in syms
        if s not in {item[0] for item in pc_sig.get("sig", ())}
    ]

    async def fake_pc_read(syms, **kw):
        if len(syms) == 2:
            err = MarketSnapshotUnavailable("missing B")
            err.partial_snapshots = {
                sym_a: market_snapshot.MarketSnapshot(
                    symbol=sym_a, bid=100.0, ask=100.2, last=100.1, fetched_ms=clock_ms[0], source="hyperliquid_all_mids"
                )
            }
            raise err
        raise MarketSnapshotUnavailable("B still missing")

    ord_bot._get_live_market_snapshots = fake_pc_read
    ord_events.clear()
    admitted = await market_data.filter_fresh_market_snapshot_creations(
        ord_bot,
        [
            {"symbol": sym_a, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 101.0},
            {"symbol": sym_b, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 201.0},
        ],
    )
    assert [o["symbol"] for o in admitted] == [sym_a]
    assert sym_a not in ord_bot._degraded_market_quote_state
    assert any(
        kw.get("reason_code") == ReasonCodes.MARKET_QUOTE_DEGRADED_FALLBACK
        and kw.get("status") == "succeeded"
        for _, kw in ord_events
    )

    # 4. Aggregate fallback batch deadline MUST preserve an immediate held quote within
    #    half the quote TTL rather than waiting for 24 timed-out symbols across 4-at-a-time waves.
    syms_25 = [f"B{i}/USDT:USDT" for i in range(25)]

    async def one_fast_24_slow(sym):
        if sym == syms_25[0]:
            return {"bid": 100.0, "ask": 100.2, "last": 100.1}
        await asyncio.sleep(0.08)
        raise RequestTimeout("slow symbol")

    adapter = CCXTBot.__new__(CCXTBot)
    adapter.exchange = "bybit"
    adapter.markets_dict = {s: {} for s in syms_25}
    adapter.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=one_fast_24_slow)
    t0 = _time.monotonic()
    partial_batch = await adapter.fetch_fallback_tickers_for_symbols(syms_25, max_age_ms=100)
    elapsed_ms = (_time.monotonic() - t0) * 1000.0
    assert syms_25[0] in partial_batch
    assert elapsed_ms < 120.0


@pytest.mark.asyncio
async def test_r8_end_to_end_budget_hsl_startup_mixed_precreate_and_split_telemetry():
    import gc
    import time as _time
    from types import SimpleNamespace
    from ccxt.base.errors import InvalidNonce, NetworkError, RateLimitExceeded
    from exchanges.binance import BinanceBot
    from exchanges.ccxt_bot import CCXTBot
    from live import hsl_live, market_data, market_snapshot
    from live.event_bus import ReasonCodes
    from passivbot import Passivbot
    from utils import utc_ms

    sym_a = "BTC/USDT:USDT"
    sym_b = "ETH/USDT:USDT"
    sym_c = "SOL/USDT:USDT"

    # 1a. End-to-end pre-create quote budget through provider + CCXTBot / BinanceBot:
    #     fast held A + hanging sibling B MUST admit A well within max_age_ms at factual utc_ms.
    for kind in ("ccxt", "binance"):
        if kind == "ccxt":
            adapter = CCXTBot.__new__(CCXTBot)
            adapter.exchange = "bybit"
            adapter.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}

            async def _ccxt_ticker(sym):
                if sym == sym_a:
                    return {"bid": 100.0, "ask": 100.2, "last": 100.1}
                await asyncio.sleep(2.0)
                return {"bid": 200.0, "ask": 200.2, "last": 200.1}

            adapter.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_ccxt_ticker)
        else:
            adapter = BinanceBot.__new__(BinanceBot)
            adapter.exchange = "binanceusdm"
            adapter.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}
            adapter.symbol_ids = {sym_a: "BTCUSDT", sym_b: "ETHUSDT"}

            async def _bin_book(params):
                if params.get("symbol") == "BTCUSDT":
                    return {"symbol": "BTCUSDT", "bidPrice": "100.0", "askPrice": "100.2"}
                await asyncio.sleep(2.0)
                return {"symbol": "ETHUSDT", "bidPrice": "200.0", "askPrice": "200.2"}

            adapter.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_bin_book)

        async def _bulk_fail():
            raise NetworkError("bulk down")

        provider = market_snapshot.MarketSnapshotProvider(
            exchange_name=adapter.exchange,
            ticker_strategy="bulk",
            fetch_tickers=_bulk_fail,
            fetch_fallback_tickers_for_symbols=adapter.fetch_fallback_tickers_for_symbols,
            supports_distinct_symbol_fallback=True,
        )
        recorded: dict = {}
        pc_bot = SimpleNamespace(
            exchange=adapter.exchange,
            config={},
            positions={
                sym_a: {"long": {"size": 1.0}},
                sym_b: {"long": {"size": 1.0}},
            },
            open_orders={},
            market_snapshot_provider=provider,
            _degraded_market_quote_state={},
            _current_planning_snapshot_invalid_for_creations=lambda _s: [],
            _live_market_snapshot_max_age_ms=lambda: 300,
            _record_market_snapshot_surface=lambda syms, snaps: recorded.update(snaps),
            _market_snapshot_signature_invalid=lambda syms: [
                {"symbol": s, "reason": "stale_or_missing"}
                for s in syms
                if s not in recorded
                or not recorded[s].is_fresh(int(utc_ms()), 300)
            ],
            _emit_execution_create_filter_event=lambda **_kw: True,
            _fresh_entry_eligibility_trace=None,
            _log_symbols=lambda syms, limit=12: ",".join(syms[:limit]),
            _log_compact_symbol_payload=lambda d: str(d),
        )

        async def _live_get(group, *, max_age_ms=300, prefer_symbols=False, **_kw):
            return await provider.get_snapshots(
                group, max_age_ms=max_age_ms, prefer_symbols=prefer_symbols
            )

        pc_bot._get_live_market_snapshots = _live_get
        orders = [
            {"symbol": sym_a, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 101.0},
            {"symbol": sym_b, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 201.0},
        ]
        admitted = await market_data.filter_fresh_market_snapshot_creations(pc_bot, orders)
        assert [o["symbol"] for o in admitted] == [sym_a], f"{kind}: held A should be admitted within TTL"
        provider.cancel_pending()
        await provider.wait_pending(timeout_seconds=0.2)

    # 1b. Cancellation-resistant child MUST NOT extend the batch deadline or leak late quotes.
    for kind in ("ccxt", "binance"):
        release_stubborn = asyncio.Event()
        if kind == "ccxt":
            ad = CCXTBot.__new__(CCXTBot)
            ad.exchange = "bybit"
            ad.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}

            async def _stubborn_ccxt(sym):
                if sym == sym_a:
                    return {"bid": 100.0, "ask": 100.2, "last": 100.1}
                try:
                    await release_stubborn.wait()
                except asyncio.CancelledError:
                    await asyncio.sleep(0.15)
                    return {"bid": 999.0, "ask": 999.2, "last": 999.1}

            ad.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_stubborn_ccxt)
        else:
            ad = BinanceBot.__new__(BinanceBot)
            ad.exchange = "binanceusdm"
            ad.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}
            ad.symbol_ids = {sym_a: "BTCUSDT", sym_b: "ETHUSDT"}

            async def _stubborn_bin(params):
                if params.get("symbol") == "BTCUSDT":
                    return {"symbol": "BTCUSDT", "bidPrice": "100.0", "askPrice": "100.2"}
                try:
                    await release_stubborn.wait()
                except asyncio.CancelledError:
                    await asyncio.sleep(0.15)
                    return {"symbol": "ETHUSDT", "bidPrice": "999.0", "askPrice": "999.2"}

            ad.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_stubborn_bin)

        t0 = _time.monotonic()
        res = await ad.fetch_fallback_tickers_for_symbols([sym_a, sym_b], max_age_ms=90)
        elapsed_ms = (_time.monotonic() - t0) * 1000.0
        assert sym_a in res
        assert sym_b not in res
        assert elapsed_ms < 140.0
        await asyncio.sleep(0.2)

    # 2. HSL startup during_preparation() MUST arm typed RateLimitExceeded without Retry-After
    #    on the exchange_backpressure schedule and MUST propagate InvalidNonce.
    startup_clock = [100.0]

    def _make_startup_owner(exc_to_raise):
        calls = {"n": 0}

        async def _refresh_auth(require_balance=True):
            calls["n"] += 1
            raise exc_to_raise

        bot_s = SimpleNamespace(
            refresh_protective_authoritative_state=_refresh_auth,
            live_value=lambda k: 1.0 if k == "execution_delay_seconds" else None,
        )
        owner = hsl_live.Owner.__new__(hsl_live.Owner)
        owner.bot = bot_s
        owner._running = False
        owner._current_io_retry = hsl_live.CurrentIoRetry()
        owner._schedule_clock = lambda: startup_clock[0]
        owner._shutdown_requested = lambda: False
        owner.poll_inputs = lambda: None
        return owner, calls

    owner_429, _calls_429 = _make_startup_owner(RateLimitExceeded("429 without header"))

    async def _short_op():
        await asyncio.sleep(0.05)
        return "done"

    assert await owner_429.during_preparation(_short_op()) == "done"
    assert owner_429._current_io_retry.category == "exchange_backpressure"
    assert owner_429._current_io_retry.retry_at >= startup_clock[0] + 10.0

    owner_nonce, _ = _make_startup_owner(InvalidNonce("clock skew"))
    with pytest.raises(InvalidNonce):
        await owner_nonce.during_preparation(_short_op())

    # 3. Pre-create MUST preserve mixed ExceptionGroup(ValueError, RateLimitExceeded) to owner.
    async def _raise_mixed(_group, **_kw):
        rl = RateLimitExceeded("60s backoff")
        rl.retry_after_seconds = 60.0
        raise ExceptionGroup("mixed", [ValueError("bad shape"), rl])

    mixed_bot = SimpleNamespace(
        _current_planning_snapshot_invalid_for_creations=lambda _s: [],
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _get_live_market_snapshots=_raise_mixed,
        positions={sym_a: {"long": {"size": 1.0}}},
        open_orders={},
    )
    with pytest.raises(ExceptionGroup) as eg_info:
        await market_data.filter_fresh_market_snapshot_creations(
            mixed_bot,
            [{"symbol": sym_a, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 100.0}],
        )
    assert any(isinstance(e, RateLimitExceeded) for e in eg_info.value.exceptions)

    # 4. Ordinary mixed cohort [held A, held B, flat C]: split singleton A succeeding via REAL
    #    resolver degraded 1m fallback while held B fails MUST NOT emit degraded telemetry or
    #    mutate state; when held B also has a degraded fallback (accepted cohort), telemetry MUST
    #    emit once at admission.
    split_events: list = []
    now_ms_val = int(utc_ms())
    split_bot = Passivbot.__new__(Passivbot)
    split_bot.exchange = "gateio"
    split_bot.positions = {
        sym_a: {"long": {"size": 1.0}},
        sym_b: {"long": {"size": 1.0}},
    }
    split_bot.open_orders = {}
    split_bot._degraded_market_quote_state = {}
    split_bot._live_market_snapshot_max_age_ms = lambda: 10_000
    split_bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
    split_bot._log_symbols = lambda syms, limit=12: ",".join(syms[:limit])
    split_bot._emit_live_event = lambda *a, **kw: (split_events.append((a, kw)) or True)
    split_bot._record_market_snapshot_surface = lambda *_a, **_kw: None

    async def _fail_provider(syms, **_kw):
        raise market_snapshot.MarketSnapshotUnavailable("ticker outage")

    split_bot.market_snapshot_provider = SimpleNamespace(
        _closing=False, get_snapshots=_fail_provider
    )
    available_1m = {sym_a: (100.5, now_ms_val - 65_000)}
    split_bot.cm = SimpleNamespace(
        get_recent_live_ws_price=lambda _s, **_kw: None,
        get_recent_completed_1m_close=lambda s, **_kw: available_1m.get(s),
    )
    # 4a. Rejected cohort (held B missing): singleton A succeeded internally but MUST NOT emit telemetry.
    with pytest.raises(market_snapshot.MarketSnapshotUnavailable):
        await split_bot._get_ordinary_market_snapshots([sym_a, sym_b, sym_c])
    assert split_bot._degraded_market_quote_state == {}
    assert split_events == []

    # 4b. Accepted cohort (both held A and held B resolve via 1m fallback, flat C missing):
    #     telemetry MUST emit at admission for both A and B.
    available_1m[sym_b] = (200.5, now_ms_val - 65_000)
    accepted_quotes = await split_bot._get_ordinary_market_snapshots([sym_a, sym_b, sym_c])
    assert set(accepted_quotes) == {sym_a, sym_b}
    assert set(split_bot._degraded_market_quote_state) == {sym_a, sym_b}
    degraded_evts = [
        kw
        for _, kw in split_events
        if kw.get("reason_code") == ReasonCodes.MARKET_QUOTE_DEGRADED_FALLBACK
    ]
    assert {kw.get("symbol") for kw in degraded_evts} == {sym_a, sym_b}

    # 5. Aborting on RateLimitExceeded in CCXTBot and BinanceBot MUST NOT leave unretrieved task exceptions.
    loop = asyncio.get_running_loop()
    unhandled: list[dict] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _lp, ctx: unhandled.append(ctx))
    try:
        for kind in ("ccxt", "binance"):
            if kind == "ccxt":
                ab = CCXTBot.__new__(CCXTBot)
                ab.exchange = "bybit"
                ab.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}

                async def _rl_ccxt(_s):
                    raise RateLimitExceeded("429")

                ab.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_rl_ccxt)
            else:
                ab = BinanceBot.__new__(BinanceBot)
                ab.exchange = "binanceusdm"
                ab.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}
                ab.symbol_ids = {sym_a: "BTCUSDT", sym_b: "ETHUSDT"}

                async def _rl_bin(_p):
                    raise RateLimitExceeded("429")

                ab.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_rl_bin)

            with pytest.raises(RateLimitExceeded):
                await ab.fetch_fallback_tickers_for_symbols([sym_a, sym_b], max_age_ms=1000)
        gc.collect()
        await asyncio.sleep(0)
        gc.collect()
        assert unhandled == [], f"Unexpected unhandled task exceptions: {unhandled}"
    finally:
        loop.set_exception_handler(prev_handler)

    # 6. Mixed pre-create batch (held A close + flat B entry) when bulk fails AFTER spending
    #    the 60% partition budget MUST still admit fresh held A via provider partial_snapshots,
    #    AND a late 42s RateLimitExceeded from a retired cancellation-resistant child MUST reach
    #    provider.raise_pending_failure(), AND a stalled singleton MUST terminate within its finite deadline.
    for kind in ("ccxt", "binance"):
        if kind == "ccxt":
            ad6 = CCXTBot.__new__(CCXTBot)
            ad6.exchange = "bybit"
            ad6.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}

            async def _t6(sym):
                if sym == sym_a:
                    return {"bid": 100.0, "ask": 100.2, "last": 100.1}
                raise NetworkError("flat B unavailable")

            ad6.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_t6)
        else:
            ad6 = BinanceBot.__new__(BinanceBot)
            ad6.exchange = "binanceusdm"
            ad6.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}
            ad6.symbol_ids = {sym_a: "BTCUSDT", sym_b: "ETHUSDT"}

            async def _b6(params):
                if params.get("symbol") == "BTCUSDT":
                    return {"symbol": "BTCUSDT", "bidPrice": "100.0", "askPrice": "100.2"}
                raise NetworkError("flat B unavailable")

            ad6.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_b6)

        async def _slow_bulk_fail():
            await asyncio.sleep(0.15)  # spends >60% of 200ms TTL before fallback runs
            raise NetworkError("slow bulk fail")

        prov6 = market_snapshot.MarketSnapshotProvider(
            exchange_name=ad6.exchange,
            ticker_strategy="bulk",
            fetch_tickers=_slow_bulk_fail,
            fetch_fallback_tickers_for_symbols=ad6.fetch_fallback_tickers_for_symbols,
            supports_distinct_symbol_fallback=True,
        )
        rec6: dict = {}
        bot6 = SimpleNamespace(
            exchange=ad6.exchange,
            config={},
            positions={sym_a: {"long": {"size": 1.0}}},
            open_orders={},
            market_snapshot_provider=prov6,
            _degraded_market_quote_state={},
            _current_planning_snapshot_invalid_for_creations=lambda _s: [],
            _live_market_snapshot_max_age_ms=lambda: 200,
            _record_market_snapshot_surface=lambda syms, snaps: rec6.update(snaps),
            _market_snapshot_signature_invalid=lambda syms: [
                {"symbol": s, "reason": "stale_or_missing"}
                for s in syms
                if s not in rec6 or not rec6[s].is_fresh(int(utc_ms()), 200)
            ],
            _emit_execution_create_filter_event=lambda **_kw: True,
            _fresh_entry_eligibility_trace=None,
            _log_symbols=lambda syms, limit=12: ",".join(syms[:limit]),
            _log_compact_symbol_payload=lambda d: str(d),
        )

        async def _get_live6(group, *, max_age_ms=200, prefer_symbols=False, allow_managed_candle_fallback=False, **_kw):
            return await market_data.get_live_market_snapshots(
                bot6,
                group,
                max_age_ms=max_age_ms,
                context="pre_create",
                allow_completed_candle_fallback=False,
                allow_managed_candle_fallback=allow_managed_candle_fallback,
                prefer_symbols=prefer_symbols,
            )

        bot6._get_live_market_snapshots = _get_live6
        mixed_orders = [
            {"symbol": sym_a, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 101.0},
            {"symbol": sym_b, "position_side": "long", "reduce_only": False, "pb_order_type": "entry_initial_normal_long", "side": "buy", "qty": 0.5, "price": 200.0},
        ]
        admitted6 = await market_data.filter_fresh_market_snapshot_creations(bot6, mixed_orders)
        assert [o["symbol"] for o in admitted6] == [sym_a], f"{kind}: held A must survive spent bulk budget"

        # 6b. Late 42s RateLimitExceeded from a retired cancellation-resistant child MUST reach provider.raise_pending_failure().
        late_rl = RateLimitExceeded("42s late backoff")
        late_rl.retry_after_seconds = 42.0
        if kind == "ccxt":
            async def _late_rl_ccxt(sym):
                if sym == sym_a:
                    return {"bid": 100.0, "ask": 100.2, "last": 100.1}
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    await asyncio.sleep(0.08)
                    raise late_rl

            ad6.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_late_rl_ccxt)
        else:
            async def _late_rl_bin(params):
                if params.get("symbol") == "BTCUSDT":
                    return {"symbol": "BTCUSDT", "bidPrice": "100.0", "askPrice": "100.2"}
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    await asyncio.sleep(0.08)
                    raise late_rl

            ad6.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_late_rl_bin)

        async def _fast_bulk_fail():
            raise NetworkError("bulk fail")

        prov_late = market_snapshot.MarketSnapshotProvider(
            exchange_name=ad6.exchange,
            ticker_strategy="bulk",
            fetch_tickers=_fast_bulk_fail,
            fetch_fallback_tickers_for_symbols=ad6.fetch_fallback_tickers_for_symbols,
            supports_distinct_symbol_fallback=True,
        )
        with pytest.raises(market_snapshot.MarketSnapshotUnavailable) as partial_exc:
            await prov_late.get_snapshots([sym_a, sym_b], max_age_ms=90)
        assert sym_a in getattr(partial_exc.value, "partial_snapshots", {})
        await asyncio.sleep(0.12)
        with pytest.raises(RateLimitExceeded) as rl_exc:
            prov_late.raise_pending_failure()
        assert getattr(rl_exc.value, "retry_after_seconds", 0.0) == pytest.approx(42.0)

        # 6c. Stalled cooperative singleton MUST terminate within its finite connector deadline (not linger in provider).
        if kind == "ccxt":
            async def _stall_ccxt(_s):
                await asyncio.sleep(5.0)
                return {"bid": 100.0, "ask": 100.2, "last": 100.1}

            ad6.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_stall_ccxt)
        else:
            async def _stall_bin(_p):
                await asyncio.sleep(5.0)
                return {"symbol": "BTCUSDT", "bidPrice": "100.0", "askPrice": "100.2"}

            ad6.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_stall_bin)

        prov_stall = market_snapshot.MarketSnapshotProvider(
            exchange_name=ad6.exchange,
            ticker_strategy="bulk",
            fetch_tickers=_fast_bulk_fail,
            fetch_fallback_tickers_for_symbols=ad6.fetch_fallback_tickers_for_symbols,
            supports_distinct_symbol_fallback=True,
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                prov_stall.get_snapshots([sym_a], max_age_ms=50, prefer_symbols=True),
                timeout=0.02,
            )
        await asyncio.sleep(0.08)
        assert not prov_stall._symbol_fetch_tasks, f"{kind}: stalled singleton must finish within finite deadline"


@pytest.mark.asyncio
async def test_r10_parent_cancel_failures_structural_precreate_refresh_partials_and_mixed_candle():
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError, RateLimitExceeded
    from exchanges.binance import BinanceBot
    from exchanges.ccxt_bot import CCXTBot
    from live import market_data, market_snapshot
    from utils import utc_ms

    sym_a = "BTC/USDT:USDT"
    sym_b = "ETH/USDT:USDT"

    for kind in ("ccxt", "binance"):
        # 1. Child raising 42s RateLimitExceeded (10ms < 50ms grace) during parent cancellation
        #    MUST still reach provider.raise_pending_failure().
        for fail_mode in ("backoff", "structural"):
            child_err = (
                RateLimitExceeded("42s during parent cancel")
                if fail_mode == "backoff"
                else ValueError("bad payload during parent cancel")
            )
            if fail_mode == "backoff":
                child_err.retry_after_seconds = 42.0
            entered = asyncio.Event()
            if kind == "ccxt":
                ad = CCXTBot.__new__(CCXTBot)
                ad.exchange = "bybit"
                ad.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}

                async def _fn_ccxt(sym, _err=child_err, _ent=entered):
                    _ent.set()
                    try:
                        await asyncio.sleep(5.0)
                    except asyncio.CancelledError:
                        await asyncio.sleep(0.01)
                        raise _err

                ad.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_fn_ccxt)
            else:
                ad = BinanceBot.__new__(BinanceBot)
                ad.exchange = "binanceusdm"
                ad.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}
                ad.symbol_ids = {sym_a: "BTCUSDT", sym_b: "ETHUSDT"}

                async def _fn_bin(params, _err=child_err, _ent=entered):
                    _ent.set()
                    try:
                        await asyncio.sleep(5.0)
                    except asyncio.CancelledError:
                        await asyncio.sleep(0.01)
                        raise _err

                ad.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_fn_bin)

            async def _bulk_fail():
                raise NetworkError("bulk down")

            prov = market_snapshot.MarketSnapshotProvider(
                exchange_name=ad.exchange,
                ticker_strategy="bulk",
                fetch_tickers=_bulk_fail,
                fetch_fallback_tickers_for_symbols=ad.fetch_fallback_tickers_for_symbols,
                supports_distinct_symbol_fallback=True,
            )
            t = asyncio.create_task(prov.get_snapshots([sym_a], max_age_ms=1000, prefer_symbols=True))
            await asyncio.wait_for(entered.wait(), timeout=1.0)
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t
            prov._cancel_unwatched_symbol_tasks()
            await asyncio.sleep(0.04)
            if fail_mode == "backoff":
                with pytest.raises(RateLimitExceeded) as rl_i:
                    prov.raise_pending_failure()
                assert getattr(rl_i.value, "retry_after_seconds", 0.0) == pytest.approx(42.0)
            else:
                with pytest.raises(ValueError):
                    prov.raise_pending_failure()

        # 2. Pre-create MUST propagate a single structural ValueError (and PayloadError) to owner.
        for structural_exc in (
            ValueError("single structural error"),
            market_snapshot.MarketSnapshotPayloadError("malformed payload"),
        ):
            async def _raise_struct(_group, **_kw):
                raise structural_exc

            s_bot = SimpleNamespace(
                _current_planning_snapshot_invalid_for_creations=lambda _s: [],
                _live_market_snapshot_max_age_ms=lambda: 10_000,
                _get_live_market_snapshots=_raise_struct,
                positions={sym_a: {"long": {"size": 1.0}}},
                open_orders={},
            )
            with pytest.raises(type(structural_exc)):
                await market_data.filter_fresh_market_snapshot_creations(
                    s_bot,
                    [{"symbol": sym_a, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 100.0}],
                )

        # 3a. Follow-up missing-symbol retry raising NetworkError MUST preserve fresh A from bulk.
        async def _bulk_only_a():
            return {sym_a: {"bid": 100.0, "ask": 100.2, "last": 100.1}}

        async def _retry_b_fails(syms):
            raise NetworkError("B retry failed")

        prov_retry = market_snapshot.MarketSnapshotProvider(
            exchange_name="bybit" if kind == "ccxt" else "binanceusdm",
            ticker_strategy="bulk",
            fetch_tickers=_bulk_only_a,
            fetch_tickers_for_symbols=_retry_b_fails,
        )
        with pytest.raises(market_snapshot.MarketSnapshotUnavailable) as r_exc:
            await prov_retry.get_snapshots([sym_a, sym_b], max_age_ms=5_000)
        assert sym_a in getattr(r_exc.value, "partial_snapshots", {})

        # 3b. Orchestrator refresh=True MUST preserve fresh A returned by THAT refresh.
        orch_bot = SimpleNamespace(
            exchange=prov_retry.exchange_name,
            positions={sym_a: {"long": {"size": 1.0}}},
            open_orders={},
            market_snapshot_provider=prov_retry,
            _live_market_snapshot_fetch_max_age_ms=lambda: 5_000,
            _log_symbols=lambda syms, limit=12: ",".join(syms[:limit]),
        )
        with pytest.raises(market_snapshot.MarketSnapshotUnavailable) as o_exc:
            await market_data.get_orchestrator_market_snapshots(
                orch_bot, [sym_a, sym_b], refresh=True
            )
        assert sym_a in getattr(o_exc.value, "partial_snapshots", {})

        # 4. Mixed pre-create cohort [held A close, flat B entry] when bulk fails after spending
        #    partition budget AND per-symbol REST fails MUST still admit held A via local 1m candle
        #    while rejecting flat B.
        async def _slow_bulk():
            await asyncio.sleep(0.15)
            raise NetworkError("bulk timeout")

        async def _all_rest_fail(_syms, **_kw):
            raise NetworkError("per-symbol down")

        prov_mix = market_snapshot.MarketSnapshotProvider(
            exchange_name="bybit" if kind == "ccxt" else "binanceusdm",
            ticker_strategy="bulk",
            fetch_tickers=_slow_bulk,
            fetch_fallback_tickers_for_symbols=_all_rest_fail,
            supports_distinct_symbol_fallback=True,
        )
        now_ms_mix = int(utc_ms())
        rec_mix: dict = {}
        mix_bot = SimpleNamespace(
            exchange=prov_mix.exchange_name,
            config={},
            positions={sym_a: {"long": {"size": 1.0}}},
            open_orders={},
            market_snapshot_provider=prov_mix,
            cm=SimpleNamespace(
                get_recent_live_ws_price=lambda _s, **_kw: None,
                get_recent_completed_1m_close=lambda s, **_kw: (
                    (100.5, now_ms_mix - 65_000) if s == sym_a else None
                ),
            ),
            _degraded_market_quote_state={},
            _current_planning_snapshot_invalid_for_creations=lambda _s: [],
            _live_market_snapshot_max_age_ms=lambda: 200,
            _record_market_snapshot_surface=lambda syms, snaps: rec_mix.update(snaps),
            _market_snapshot_signature_invalid=lambda syms: [
                {"symbol": s, "reason": "stale_or_missing"}
                for s in syms
                if s not in rec_mix
                or not rec_mix[s].is_fresh(
                    int(utc_ms()),
                    market_data.effective_snapshot_max_age_ms(rec_mix[s].source, 200),
                )
            ],
            _emit_execution_create_filter_event=lambda **_kw: True,
            _emit_live_event=lambda *_a, **_kw: True,
            _fresh_entry_eligibility_trace=None,
            _log_symbols=lambda syms, limit=12: ",".join(syms[:limit]),
            _log_compact_symbol_payload=lambda d: str(d),
        )

        async def _get_live_mix(
            group,
            *,
            max_age_ms=200,
            prefer_symbols=False,
            allow_managed_candle_fallback=False,
            managed_candle_fallback_symbols=None,
            **_kw,
        ):
            return await market_data.get_live_market_snapshots(
                mix_bot,
                group,
                max_age_ms=max_age_ms,
                context="pre_create",
                allow_completed_candle_fallback=False,
                allow_managed_candle_fallback=allow_managed_candle_fallback,
                managed_candle_fallback_symbols=managed_candle_fallback_symbols,
                prefer_symbols=prefer_symbols,
            )

        mix_bot._get_live_market_snapshots = _get_live_mix
        admitted_mix = await market_data.filter_fresh_market_snapshot_creations(
            mix_bot,
            [
                {"symbol": sym_a, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 101.0},
                {"symbol": sym_b, "position_side": "long", "reduce_only": False, "pb_order_type": "entry_initial_normal_long", "side": "buy", "qty": 0.5, "price": 200.0},
            ],
        )
        assert [o["symbol"] for o in admitted_mix] == [sym_a], f"{kind}: held A close must use local candle fallback in mixed cohort"


@pytest.mark.asyncio
async def test_r11_timeout_cancel_retained_runtime_refresh_partials_and_sibling_abort():
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError, RateLimitExceeded
    from exchanges.binance import BinanceBot
    from exchanges.ccxt_bot import CCXTBot
    from live import market_data, market_snapshot

    sym_a = "BTC/USDT:USDT"
    sym_b = "ETH/USDT:USDT"
    sym_c = "SOL/USDT:USDT"

    for kind in ("ccxt", "binance"):
        # 1. Parent cancellation interrupting timeout cleanup (inside the 50ms grace wait)
        #    MUST still register the child task so its late 42s RateLimitExceeded reaches provider.
        in_cancel_handler = asyncio.Event()
        late_42 = RateLimitExceeded("42s after timeout-cleanup cancel")
        late_42.retry_after_seconds = 42.0
        if kind == "ccxt":
            ad = CCXTBot.__new__(CCXTBot)
            ad.exchange = "bybit"
            ad.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}

            async def _ccxt_tc(_s, _ev=in_cancel_handler, _err=late_42):
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    _ev.set()
                    await asyncio.sleep(0.03)
                    raise _err

            ad.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_ccxt_tc)
        else:
            ad = BinanceBot.__new__(BinanceBot)
            ad.exchange = "binanceusdm"
            ad.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}
            ad.symbol_ids = {sym_a: "BTCUSDT", sym_b: "ETHUSDT"}

            async def _bin_tc(_p, _ev=in_cancel_handler, _err=late_42):
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    _ev.set()
                    await asyncio.sleep(0.03)
                    raise _err

            ad.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_bin_tc)

        async def _bulk_fail():
            raise NetworkError("bulk down")

        prov = market_snapshot.MarketSnapshotProvider(
            exchange_name=ad.exchange,
            ticker_strategy="bulk",
            fetch_tickers=_bulk_fail,
            fetch_fallback_tickers_for_symbols=ad.fetch_fallback_tickers_for_symbols,
            supports_distinct_symbol_fallback=True,
        )
        reader = asyncio.create_task(prov.get_snapshots([sym_a], max_age_ms=50, prefer_symbols=True))
        await asyncio.wait_for(in_cancel_handler.wait(), timeout=1.0)
        # Cancel reader and orphan provider task while timeout cleanup's 50ms wait is active.
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader
        prov._cancel_unwatched_symbol_tasks()
        await asyncio.sleep(0.06)
        with pytest.raises(RateLimitExceeded) as rl_info:
            prov.raise_pending_failure()
        assert getattr(rl_info.value, "retry_after_seconds", 0.0) == pytest.approx(42.0)

        # 2. Retained structural RuntimeError from an abandoned child MUST propagate through pre-create.
        entered_rt = asyncio.Event()
        if kind == "ccxt":
            ad_rt = CCXTBot.__new__(CCXTBot)
            ad_rt.exchange = "bybit"
            ad_rt.markets_dict = {sym_a: {"id": "BTCUSDT"}}

            async def _ccxt_rt(_s, _ev=entered_rt):
                _ev.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    await asyncio.sleep(0.01)
                    raise RuntimeError("retained structural runtime error")

            ad_rt.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_ccxt_rt)
        else:
            ad_rt = BinanceBot.__new__(BinanceBot)
            ad_rt.exchange = "binanceusdm"
            ad_rt.markets_dict = {sym_a: {"id": "BTCUSDT"}}
            ad_rt.symbol_ids = {sym_a: "BTCUSDT"}

            async def _bin_rt(_p, _ev=entered_rt):
                _ev.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    await asyncio.sleep(0.01)
                    raise RuntimeError("retained structural runtime error")

            ad_rt.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_bin_rt)

        prov_rt = market_snapshot.MarketSnapshotProvider(
            exchange_name=ad_rt.exchange,
            ticker_strategy="bulk",
            fetch_tickers=_bulk_fail,
            fetch_fallback_tickers_for_symbols=ad_rt.fetch_fallback_tickers_for_symbols,
            supports_distinct_symbol_fallback=True,
        )
        t_rt = asyncio.create_task(prov_rt.get_snapshots([sym_a], max_age_ms=1000, prefer_symbols=True))
        await asyncio.wait_for(entered_rt.wait(), timeout=1.0)
        t_rt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_rt
        prov_rt._cancel_unwatched_symbol_tasks()
        await asyncio.sleep(0.04)

        rt_bot = SimpleNamespace(
            _current_planning_snapshot_invalid_for_creations=lambda _s: [],
            _live_market_snapshot_max_age_ms=lambda: 10_000,
            _get_live_market_snapshots=lambda group, **_kw: prov_rt.get_snapshots(group, max_age_ms=10_000),
            positions={sym_a: {"long": {"size": 1.0}}},
            open_orders={},
        )
        with pytest.raises(RuntimeError, match="retained structural runtime error"):
            await market_data.filter_fresh_market_snapshot_creations(
                rt_bot,
                [{"symbol": sym_a, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 100.0}],
            )

        # 3. Forced refresh (refresh=True) MUST exclude pre-refresh cached A from partial_snapshots
        #    while keeping newly acquired B when C retry fails.
        bulk_stage = [0]

        async def _staged_bulk():
            if bulk_stage[0] == 0:
                return {sym_a: {"bid": 100.0, "ask": 100.2, "last": 100.1}}
            return {sym_b: {"bid": 200.0, "ask": 200.2, "last": 200.1}}

        async def _fail_c(_syms):
            raise NetworkError("C retry failed")

        prov_ref = market_snapshot.MarketSnapshotProvider(
            exchange_name="bybit" if kind == "ccxt" else "binanceusdm",
            ticker_strategy="bulk",
            fetch_tickers=_staged_bulk,
            fetch_tickers_for_symbols=_fail_c,
        )
        seeded = await prov_ref.get_snapshots([sym_a], max_age_ms=10_000)
        assert sym_a in seeded
        bulk_stage[0] = 1
        orch_ref_bot = SimpleNamespace(
            exchange=prov_ref.exchange_name,
            positions={},
            open_orders={},
            market_snapshot_provider=prov_ref,
            _live_market_snapshot_fetch_max_age_ms=lambda: 10_000,
            _log_symbols=lambda syms, limit=12: ",".join(syms[:limit]),
        )
        with pytest.raises(market_snapshot.MarketSnapshotUnavailable) as ref_exc:
            await market_data.get_orchestrator_market_snapshots(
                orch_ref_bot, [sym_a, sym_b, sym_c], refresh=True
            )
        partials_ref = getattr(ref_exc.value, "partial_snapshots", {})
        assert sym_b in partials_ref
        assert sym_a not in partials_ref, f"{kind}: pre-refresh cached A must not leak into refresh=True partials"

        # 4. Concurrent sibling failures in the same fallback batch (1s backoff + 42s backoff 10ms later,
        #    and separately 1s backoff + structural ValueError) MUST preserve longest backoff / ExceptionGroup.
        rl_short = RateLimitExceeded("1s backoff")
        rl_short.retry_after_seconds = 1.0
        rl_long = RateLimitExceeded("42s backoff")
        rl_long.retry_after_seconds = 42.0
        for sib_err in (rl_long, ValueError("structural sibling")):
            b_entered = asyncio.Event()
            if kind == "ccxt":
                ad_s = CCXTBot.__new__(CCXTBot)
                ad_s.exchange = "bybit"
                ad_s.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}

                async def _sib_ccxt(sym, _se=sib_err, _be=b_entered):
                    if sym == sym_a:
                        await _be.wait()
                        raise rl_short
                    _be.set()
                    try:
                        await asyncio.sleep(5.0)
                    except asyncio.CancelledError:
                        await asyncio.sleep(0.01)
                        raise _se

                ad_s.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_sib_ccxt)
            else:
                ad_s = BinanceBot.__new__(BinanceBot)
                ad_s.exchange = "binanceusdm"
                ad_s.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}}
                ad_s.symbol_ids = {sym_a: "BTCUSDT", sym_b: "ETHUSDT"}

                async def _sib_bin(params, _se=sib_err, _be=b_entered):
                    if params.get("symbol") == "BTCUSDT":
                        await _be.wait()
                        raise rl_short
                    _be.set()
                    try:
                        await asyncio.sleep(5.0)
                    except asyncio.CancelledError:
                        await asyncio.sleep(0.01)
                        raise _se

                ad_s.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_sib_bin)

            if isinstance(sib_err, RateLimitExceeded):
                with pytest.raises(RateLimitExceeded) as agg_rl:
                    await ad_s.fetch_fallback_tickers_for_symbols([sym_a, sym_b], max_age_ms=1000)
                assert getattr(agg_rl.value, "retry_after_seconds", 0.0) == pytest.approx(42.0)
            else:
                with pytest.raises(ExceptionGroup) as agg_eg:
                    await ad_s.fetch_fallback_tickers_for_symbols([sym_a, sym_b], max_age_ms=1000)
                assert any(isinstance(e, ValueError) for e in agg_eg.value.exceptions)
                assert any(isinstance(e, RateLimitExceeded) for e in agg_eg.value.exceptions)


@pytest.mark.asyncio
async def test_r12_cancel_once_inflight_retained_runtime_and_forced_refresh_provenance(monkeypatch):
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError, RateLimitExceeded
    from exchanges import binance as binance_mod
    from exchanges import ccxt_bot as ccxt_bot_mod
    from exchanges.binance import BinanceBot
    from exchanges.ccxt_bot import CCXTBot
    from live import market_data, market_snapshot
    import utils as utils_mod

    sym_a = "BTC/USDT:USDT"
    sym_b = "ETH/USDT:USDT"
    sym_c = "SOL/USDT:USDT"

    for kind in ("ccxt", "binance"):
        # 1a. Three-symbol cancel-once: A raises 1s backoff, B & C enter cancel handler, B raises 2s backoff
        #     BEFORE C finishes unwinding -> B's abort MUST NOT double-cancel C, so C's 42s backoff wins.
        rl_1 = RateLimitExceeded("1s")
        rl_1.retry_after_seconds = 1.0
        rl_2 = RateLimitExceeded("2s")
        rl_2.retry_after_seconds = 2.0
        rl_42 = RateLimitExceeded("42s")
        rl_42.retry_after_seconds = 42.0
        b_in = asyncio.Event()
        c_in = asyncio.Event()

        def _make_adapter(fn_ccxt, fn_bin):
            if kind == "ccxt":
                ad = CCXTBot.__new__(CCXTBot)
                ad.exchange = "bybit"
                ad.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}, sym_c: {"id": "SOLUSDT"}}
                ad.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=fn_ccxt)
                return ad
            ad = BinanceBot.__new__(BinanceBot)
            ad.exchange = "binanceusdm"
            ad.markets_dict = {sym_a: {"id": "BTCUSDT"}, sym_b: {"id": "ETHUSDT"}, sym_c: {"id": "SOLUSDT"}}
            ad.symbol_ids = {sym_a: "BTCUSDT", sym_b: "ETHUSDT", sym_c: "SOLUSDT"}
            ad.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=fn_bin)
            return ad

        async def _three_common(sym):
            if sym in (sym_a, "BTCUSDT"):
                await b_in.wait()
                await c_in.wait()
                raise rl_1
            if sym in (sym_b, "ETHUSDT"):
                b_in.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    await asyncio.sleep(0.01)
                    raise rl_2
            c_in.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                await asyncio.sleep(0.03)
                raise rl_42

        ad3 = _make_adapter(_three_common, lambda p: _three_common(p["symbol"]))
        with pytest.raises(RateLimitExceeded) as three_exc:
            await ad3.fetch_fallback_tickers_for_symbols([sym_a, sym_b, sym_c], max_age_ms=1000)
        assert getattr(three_exc.value, "retry_after_seconds", 0.0) == pytest.approx(42.0)

        # 1b. Two-symbol parent cancel after sibling abort MUST NOT double-cancel the unwinding sibling.
        b2_in = asyncio.Event()
        b2_unwinding = asyncio.Event()

        async def _two_common(sym):
            if sym in (sym_a, "BTCUSDT"):
                await b2_in.wait()
                raise rl_1
            b2_in.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                b2_unwinding.set()
                await asyncio.sleep(0.03)
                raise rl_42

        ad2 = _make_adapter(_two_common, lambda p: _two_common(p["symbol"]))

        async def _bulk_fail():
            raise NetworkError("bulk fail")

        prov2 = market_snapshot.MarketSnapshotProvider(
            exchange_name=ad2.exchange,
            ticker_strategy="bulk",
            fetch_tickers=_bulk_fail,
            fetch_fallback_tickers_for_symbols=ad2.fetch_fallback_tickers_for_symbols,
            supports_distinct_symbol_fallback=True,
        )
        t2 = asyncio.create_task(prov2.get_snapshots([sym_a, sym_b], max_age_ms=1000, prefer_symbols=True))
        await asyncio.wait_for(b2_unwinding.wait(), timeout=1.0)
        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2
        prov2._cancel_unwatched_symbol_tasks()
        await asyncio.sleep(0.06)
        with pytest.raises(RateLimitExceeded) as p2_exc:
            prov2.raise_pending_failure()
        assert getattr(p2_exc.value, "retry_after_seconds", 0.0) == pytest.approx(42.0)

        # 2. Retained structural RuntimeError arriving WHILE a new pre-create bulk read is in flight
        #    MUST survive BOTH the bulk->fallback retry boundary AND missing-symbol retry boundary.
        for route in ("bulk_fallback", "missing_retry"):
            bulk_started = asyncio.Event()
            release_bulk = asyncio.Event()
            child_started = asyncio.Event()
            release_child = asyncio.Event()

            async def _delayed_struct(_sym):
                child_started.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    await release_child.wait()
                    raise RuntimeError(f"in-flight retained structural {route}")

            ad_in = _make_adapter(_delayed_struct, lambda p: _delayed_struct(p["symbol"]))

            async def _bulk_route(_r=route, _bs=bulk_started, _rb=release_bulk):
                _bs.set()
                await _rb.wait()
                if _r == "bulk_fallback":
                    raise NetworkError("bulk transient")
                return {sym_a: {"bid": 100.0, "ask": 100.2, "last": 100.1}}

            async def _sym_retry_noop(_syms):
                return {}

            prov_in = market_snapshot.MarketSnapshotProvider(
                exchange_name=ad_in.exchange,
                ticker_strategy="bulk",
                fetch_tickers=_bulk_route,
                fetch_tickers_for_symbols=_sym_retry_noop if route == "missing_retry" else None,
                fetch_fallback_tickers_for_symbols=ad_in.fetch_fallback_tickers_for_symbols,
                supports_distinct_symbol_fallback=True,
            )
            # Launch an orphan fallback child that will fail AFTER the new pre-create read enters bulk.
            orphan = asyncio.create_task(prov_in.get_snapshots([sym_a], max_age_ms=1000, prefer_symbols=True))
            await asyncio.wait_for(child_started.wait(), timeout=1.0)
            orphan.cancel()
            with pytest.raises(asyncio.CancelledError):
                await orphan
            prov_in._cancel_unwatched_symbol_tasks()

            # Start pre-create read (enters bulk BEFORE child raises).
            bot_in = SimpleNamespace(
                _current_planning_snapshot_invalid_for_creations=lambda _s: [],
                _live_market_snapshot_max_age_ms=lambda: 10_000,
                _get_live_market_snapshots=lambda group, **_kw: prov_in.get_snapshots(group, max_age_ms=10_000),
                positions={sym_a: {"long": {"size": 1.0}}},
                open_orders={},
            )
            pc_task = asyncio.create_task(
                market_data.filter_fresh_market_snapshot_creations(
                    bot_in,
                    [
                        {"symbol": sym_a, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 100.0},
                        {"symbol": sym_b, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 200.0},
                    ],
                )
            )
            await asyncio.wait_for(bulk_started.wait(), timeout=1.0)
            # Now release the abandoned child so its structural RuntimeError lands in _pending_failures
            # while pre-create is waiting on bulk; then release bulk to hit the retry boundary.
            release_child.set()
            await asyncio.sleep(0.02)
            release_bulk.set()
            with pytest.raises(RuntimeError, match=f"in-flight retained structural {route}"):
                await pc_task

        # 3. Forced refresh (refresh=True) joining an earlier fallback flight where A was already
        #    received BEFORE refresh started (and a newer A was cached by bulk before refresh started)
        #    MUST NOT expose that pre-refresh A in partial_snapshots.
        clock = [1_700_000_001_000]
        monkeypatch.setattr(utils_mod, "utc_ms", lambda: clock[0])
        monkeypatch.setattr(market_snapshot, "utc_ms", lambda: clock[0])
        monkeypatch.setattr(binance_mod, "utc_ms", lambda: clock[0])
        a_done = asyncio.Event()
        release_b = asyncio.Event()

        async def _prov_common(sym):
            if sym in (sym_a, "BTCUSDT"):
                a_done.set()
                return (
                    {"bid": 100.0, "ask": 100.2, "last": 100.1}
                    if kind == "ccxt"
                    else {"symbol": "BTCUSDT", "bidPrice": "100.0", "askPrice": "100.2"}
                )
            await release_b.wait()
            raise NetworkError("B missing")

        ad_p = _make_adapter(_prov_common, lambda p: _prov_common(p["symbol"]))

        async def _bulk_newer_a():
            return {sym_a: {"bid": 101.0, "ask": 101.2, "last": 101.1}}

        prov_p = market_snapshot.MarketSnapshotProvider(
            exchange_name=ad_p.exchange,
            ticker_strategy="bulk",
            fetch_tickers=_bulk_newer_a,
            fetch_fallback_tickers_for_symbols=ad_p.fetch_fallback_tickers_for_symbols,
            supports_distinct_symbol_fallback=True,
        )
        # First reader starts fallback at t=1000; A finishes immediately at t=1000, B stays pending.
        first_r = asyncio.create_task(prov_p.get_snapshots([sym_a, sym_b], max_age_ms=5_000, prefer_symbols=True))
        await asyncio.wait_for(a_done.wait(), timeout=1.0)
        await asyncio.sleep(0.01)
        # Separate bulk read caches newer A at t=1050.
        clock[0] += 50
        await prov_p.get_snapshots([sym_a], max_age_ms=5_000)
        # Forced refresh starts at t=1100 and joins the in-flight fallback.
        clock[0] += 50
        forced_r = asyncio.create_task(
            prov_p.get_snapshots([sym_a, sym_b], max_age_ms=5_000, refresh=True, prefer_symbols=True)
        )
        await asyncio.sleep(0.01)
        clock[0] += 20
        release_b.set()
        with pytest.raises(market_snapshot.MarketSnapshotUnavailable):
            await first_r
        with pytest.raises(market_snapshot.MarketSnapshotUnavailable) as forced_exc:
            await forced_r
        assert sym_a not in getattr(forced_exc.value, "partial_snapshots", {}), (
            f"{kind}: pre-refresh A from joined fallback must not leak into refresh=True partials"
        )

        # 3b. Forced refresh (refresh=True) joining an earlier fallback where A arrived at t+0 and B
        #     SUCCEEDS at t+120 MUST NOT return pre-refresh A as a complete refreshed cohort (must
        #     preserve only fresh B in partial_snapshots while keeping A in cache for non-refresh reads).
        a_done_ok = asyncio.Event()
        release_b_ok = asyncio.Event()
        clock[0] = 1_700_000_002_000

        async def _prov_complete(sym):
            if sym in (sym_a, "BTCUSDT"):
                a_done_ok.set()
                return (
                    {"bid": 100.0, "ask": 100.2, "last": 100.1}
                    if kind == "ccxt"
                    else {"symbol": "BTCUSDT", "bidPrice": "100.0", "askPrice": "100.2"}
                )
            await release_b_ok.wait()
            return (
                {"bid": 200.0, "ask": 200.2, "last": 200.1}
                if kind == "ccxt"
                else {"symbol": "ETHUSDT", "bidPrice": "200.0", "askPrice": "200.2"}
            )

        ad_pc = _make_adapter(_prov_complete, lambda p: _prov_complete(p["symbol"]))
        prov_pc = market_snapshot.MarketSnapshotProvider(
            exchange_name=ad_pc.exchange,
            ticker_strategy="bulk",
            fetch_tickers=_bulk_fail,
            fetch_fallback_tickers_for_symbols=ad_pc.fetch_fallback_tickers_for_symbols,
            supports_distinct_symbol_fallback=True,
        )
        first_ok = asyncio.create_task(prov_pc.get_snapshots([sym_a, sym_b], max_age_ms=5_000, prefer_symbols=True))
        await asyncio.wait_for(a_done_ok.wait(), timeout=1.0)
        await asyncio.sleep(0.01)
        clock[0] += 100
        forced_ok = asyncio.create_task(
            prov_pc.get_snapshots([sym_a, sym_b], max_age_ms=5_000, refresh=True, prefer_symbols=True)
        )
        await asyncio.sleep(0.01)
        clock[0] += 20
        release_b_ok.set()
        res_first = await first_ok
        assert set(res_first) == {sym_a, sym_b}
        with pytest.raises(market_snapshot.MarketSnapshotUnavailable) as forced_ok_exc:
            await forced_ok
        p_ok = getattr(forced_ok_exc.value, "partial_snapshots", {})
        assert sym_b in p_ok and int(p_ok[sym_b].fetched_ms) >= 1_700_000_002_100
        assert sym_a not in p_ok

        # 4. Active single-symbol fallback raising a plain structural RuntimeError MUST propagate
        #    out of pre-create to the owner rather than returning an empty create batch.
        async def _active_rt(_sym):
            raise RuntimeError("active fallback connector defect")

        ad_act = _make_adapter(_active_rt, lambda p: _active_rt(p["symbol"]))
        prov_act = market_snapshot.MarketSnapshotProvider(
            exchange_name=ad_act.exchange,
            ticker_strategy="bulk",
            fetch_tickers=_bulk_fail,
            fetch_fallback_tickers_for_symbols=ad_act.fetch_fallback_tickers_for_symbols,
            supports_distinct_symbol_fallback=True,
        )
        bot_act = SimpleNamespace(
            _current_planning_snapshot_invalid_for_creations=lambda _s: [],
            _live_market_snapshot_max_age_ms=lambda: 10_000,
            _get_live_market_snapshots=lambda group, **_kw: prov_act.get_snapshots(group, max_age_ms=10_000),
            positions={sym_a: {"long": {"size": 1.0}}},
            open_orders={},
        )
        with pytest.raises(RuntimeError):
            await market_data.filter_fresh_market_snapshot_creations(
                bot_act,
                [{"symbol": sym_a, "position_side": "long", "reduce_only": True, "pb_order_type": "close_grid_long", "side": "sell", "qty": 0.5, "price": 100.0}],
            )


@pytest.mark.asyncio
async def test_r14_ccxt_symbol_validation_bitunix_ws_refresh_and_emulated_route(monkeypatch):
    """R14 regressions: reject mismatched CCXT ticker identity, preserve fresh targeted WS quotes on refresh, and exclude emulated fetchTicker."""
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError
    import exchanges.ccxt_bot as ccxt_bot_mod
    import live.market_snapshot as market_snapshot
    import utils as utils_mod

    sym_btc = "BTC/USDT:USDT"
    sym_eth = "ETH/USDT:USDT"

    # 1. CCXT per-symbol fallback MUST reject a mismatched-symbol ticker payload (e.g. ETH returned for BTC)
    #    and MUST NOT cache ETH's price under BTC.
    bot_mismatch = ccxt_bot_mod.CCXTBot.__new__(ccxt_bot_mod.CCXTBot)
    bot_mismatch.exchange = "bybit"
    bot_mismatch.symbol_ids = {sym_btc: "BTCUSDT", sym_eth: "ETHUSDT"}
    bot_mismatch.markets_dict = {
        sym_btc: {"id": "BTCUSDT", "symbol": sym_btc},
        sym_eth: {"id": "ETHUSDT", "symbol": sym_eth},
    }

    async def _fetch_ticker_wrong_symbol(sym):
        if sym == sym_btc:
            return {"symbol": sym_eth, "bid": 2000.0, "ask": 2001.0, "last": 2000.5}
        return {"symbol": sym_eth, "bid": 2000.0, "ask": 2001.0, "last": 2000.5}

    bot_mismatch.cca = SimpleNamespace(
        has={"fetchTicker": True},
        fetch_ticker=_fetch_ticker_wrong_symbol,
    )
    fallback_res = await bot_mismatch.fetch_fallback_tickers_for_symbols([sym_btc, sym_eth])
    assert sym_btc not in fallback_res, "mismatched ETH payload must not be cached under BTC"
    assert sym_eth in fallback_res and fallback_res[sym_eth]["bid"] == 2000.0

    # Also verify _normalize_fallback_tickers rejects mismatched dict entries directly.
    normalized = bot_mismatch._normalize_fallback_tickers(
        {sym_btc: {"symbol": sym_eth, "bid": 2000.0, "ask": 2001.0, "last": 2000.5}},
        {sym_btc: 1_700_000_000_000},
    )
    assert sym_btc not in normalized

    # 2. Forced refresh (refresh=True) on a targeted WS+depth adapter (Bitunix-style) MUST accept a valid
    #    100ms-old WS quote within its 5s TTL instead of rejecting it against refresh_started_ms.
    clock = [1_700_000_010_000]
    monkeypatch.setattr(utils_mod, "utc_ms", lambda: clock[0])
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: clock[0])

    async def _bitunix_targeted(symbols, *, max_age_ms):
        return {
            sym: {
                "bid": 100.0,
                "ask": 100.2,
                "last": 100.1,
                "snapshot_received_ms": clock[0] - 100,
                "snapshot_source": "ws_ticker",
            }
            for sym in symbols
        }

    prov_ws = market_snapshot.MarketSnapshotProvider(
        exchange_name="bitunix",
        ticker_strategy="symbols",
        fetch_tickers=None,
        fetch_market_tickers_for_symbols=_bitunix_targeted,
    )
    snaps = await prov_ws.get_snapshots([sym_btc], max_age_ms=5_000, refresh=True)
    assert sym_btc in snaps and snaps[sym_btc].bid == 100.0 and snaps[sym_btc].fetched_ms == clock[0] - 100

    # 3. CCXT adapter whose cca.has["fetchTicker"] == "emulated" (e.g. Hyperliquid) MUST report
    #    _supports_distinct_symbol_ticker_fallback() is False and MUST NOT fan out per-symbol fallback calls.
    bot_emulated = ccxt_bot_mod.CCXTBot.__new__(ccxt_bot_mod.CCXTBot)
    bot_emulated.exchange = "hyperliquid"
    calls = []

    async def _emulated_fetch_ticker(sym):
        calls.append(sym)
        return {"symbol": sym, "bid": 100.0, "ask": 100.2, "last": 100.1}

    bot_emulated.cca = SimpleNamespace(
        has={"fetchTicker": "emulated"},
        fetch_ticker=_emulated_fetch_ticker,
    )
    assert bot_emulated._supports_distinct_symbol_ticker_fallback() is False

    async def _bulk_err():
        raise NetworkError("bulk timeout")

    prov_emul = market_snapshot.MarketSnapshotProvider(
        exchange_name="hyperliquid",
        ticker_strategy="bulk",
        fetch_tickers=_bulk_err,
        fetch_fallback_tickers_for_symbols=(
            bot_emulated.fetch_fallback_tickers_for_symbols
            if bot_emulated._supports_distinct_symbol_ticker_fallback()
            else None
        ),
        supports_distinct_symbol_fallback=bot_emulated._supports_distinct_symbol_ticker_fallback(),
    )
    with pytest.raises(market_snapshot.MarketSnapshotUnavailable):
        await prov_emul.get_snapshots([sym_btc, sym_eth, "SOL/USDT:USDT"], max_age_ms=5_000)
    assert calls == [], f"emulated fetchTicker must not fan out per-symbol fallback calls: {calls}"


@pytest.mark.asyncio
async def test_r15_bybit_native_parser_identity_and_same_ms_refresh_flight_order(monkeypatch):
    """R15 regressions: validate Bybit native ticker identity through CCXT's real parser and distinguish preexisting vs new refresh flights in the same millisecond."""
    from types import SimpleNamespace
    import ccxt
    import exchanges.ccxt_bot as ccxt_bot_mod
    import live.market_snapshot as market_snapshot
    import utils as utils_mod

    sym_btc = "BTC/USDT:USDT"
    sym_eth = "ETH/USDT:USDT"

    # 1. Mocked REST responses routed through the pinned CCXT Bybit parse_ticker:
    #    matching native symbol -> accepted; unknown, missing, and known-wrong native symbols -> rejected.
    real_bybit = ccxt.bybit()
    btc_market = {
        "id": "BTCUSDT",
        "symbol": sym_btc,
        "base": "BTC",
        "quote": "USDT",
        "settle": "USDT",
        "swap": True,
        "linear": True,
        "contract": True,
    }
    eth_market = {
        "id": "ETHUSDT",
        "symbol": sym_eth,
        "base": "ETH",
        "quote": "USDT",
        "settle": "USDT",
        "swap": True,
        "linear": True,
        "contract": True,
    }
    real_bybit.markets = {sym_btc: btc_market, sym_eth: eth_market}
    real_bybit.markets_by_id = {"BTCUSDT": [btc_market], "ETHUSDT": [eth_market]}

    cases = [
        ("matching", {"symbol": "BTCUSDT", "bid1Price": "50000", "ask1Price": "50001", "lastPrice": "50000.5"}, True),
        ("unknown", {"symbol": "MYSTERYUSDT", "bid1Price": "200", "ask1Price": "201", "lastPrice": "200.5"}, False),
        ("missing", {"bid1Price": "300", "ask1Price": "301", "lastPrice": "300.5"}, False),
        ("known_wrong", {"symbol": "ETHUSDT", "bid1Price": "2000", "ask1Price": "2001", "lastPrice": "2000.5"}, False),
    ]
    for label, raw_row, expect_accepted in cases:
        bot = ccxt_bot_mod.CCXTBot.__new__(ccxt_bot_mod.CCXTBot)
        bot.exchange = "bybit"
        bot.symbol_ids = {sym_btc: "BTCUSDT", sym_eth: "ETHUSDT"}
        bot.markets_dict = {sym_btc: btc_market, sym_eth: eth_market}

        async def _fetch_ticker_parsed(_sym, _row=raw_row):
            return real_bybit.parse_ticker(_row, btc_market)

        bot.cca = SimpleNamespace(
            has={"fetchTicker": True},
            fetch_ticker=_fetch_ticker_parsed,
        )
        res = await bot.fetch_fallback_tickers_for_symbols([sym_btc])
        if expect_accepted:
            assert sym_btc in res and res[sym_btc]["bid"] == 50000.0, f"{label} should be accepted"
        else:
            assert sym_btc not in res, f"{label} must be rejected despite CCXT unified symbol substitution"

    # 2. Same-millisecond refresh joining a preexisting targeted flight MUST enforce the receipt
    #    cutoff identically to a 1ms-later join, while a fresh refresh flight accepts a valid
    #    100ms-old WS observation within TTL.
    clock = [1_700_000_020_000]
    monkeypatch.setattr(utils_mod, "utc_ms", lambda: clock[0])
    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: clock[0])

    for delay_ms in (0, 1):
        started = asyncio.Event()
        release = asyncio.Event()

        async def _targeted_flight(symbols, *, max_age_ms, _s=started, _r=release):
            _s.set()
            await _r.wait()
            return {
                sym: {
                    "bid": 100.0,
                    "ask": 100.2,
                    "last": 100.1,
                    "snapshot_received_ms": clock[0] - 100,
                    "snapshot_source": "ws_ticker",
                }
                for sym in symbols
            }

        prov = market_snapshot.MarketSnapshotProvider(
            exchange_name="bitunix",
            ticker_strategy="symbols",
            fetch_tickers=None,
            fetch_market_tickers_for_symbols=_targeted_flight,
        )
        normal = asyncio.create_task(prov.get_snapshots([sym_btc], max_age_ms=5_000))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        clock[0] += delay_ms
        forced = asyncio.create_task(prov.get_snapshots([sym_btc], max_age_ms=5_000, refresh=True))
        await asyncio.sleep(0.01)
        release.set()
        normal_res = await normal
        assert sym_btc in normal_res and normal_res[sym_btc].bid == 100.0
        with pytest.raises(market_snapshot.MarketSnapshotUnavailable):
            await forced

    # Fresh forced refresh flight (no preexisting flight) MUST accept the 100ms-old WS observation.
    async def _fresh_targeted(symbols, *, max_age_ms):
        return {
            sym: {
                "bid": 101.0,
                "ask": 101.2,
                "last": 101.1,
                "snapshot_received_ms": clock[0] - 100,
                "snapshot_source": "ws_ticker",
            }
            for sym in symbols
        }

    prov_fresh = market_snapshot.MarketSnapshotProvider(
        exchange_name="bitunix",
        ticker_strategy="symbols",
        fetch_tickers=None,
        fetch_market_tickers_for_symbols=_fresh_targeted,
    )
    fresh_res = await prov_fresh.get_snapshots([sym_btc], max_age_ms=5_000, refresh=True)
    assert sym_btc in fresh_res and fresh_res[sym_btc].bid == 101.0


@pytest.mark.asyncio
async def test_r16_venue_native_ticker_ids_bitunix_rollover_replay_and_connector_fixes(
    tmp_path, monkeypatch
):
    """R16 regressions: venue-authoritative native ticker IDs across CCXT parsers, Bitunix single-row rollover replay, slow-cohort partition retry budget, and held entry_initial_partial degraded-quote eligibility."""
    from types import SimpleNamespace
    import ccxt
    import candlestick_manager as cm_mod
    import exchanges.ccxt_bot as ccxt_bot_mod
    import live.market_data as market_data
    import live.market_snapshot as market_snapshot

    sym_btc = "BTC/USDT:USDT"
    sym_eth = "ETH/USDT:USDT"

    # 1. Venue-authoritative native ticker IDs tested through CCXT 4.5.66's real parse_ticker
    #    for Bybit (including spurious `s` without `symbol`), Bitget, OKX, Gate.io, and KuCoin Futures.
    venue_specs = [
        (
            "bybit",
            ccxt.bybit(),
            "BTCUSDT",
            "ETHUSDT",
            {"symbol": "BTCUSDT", "bid1Price": "50000", "ask1Price": "50001", "lastPrice": "50000.5"},
            {"s": "BTCUSDT", "bid1Price": "50000", "ask1Price": "50001", "lastPrice": "50000.5"},
            {"symbol": "ETHUSDT", "bid1Price": "2000", "ask1Price": "2001", "lastPrice": "2000.5"},
        ),
        (
            "bitget",
            ccxt.bitget(),
            "BTCUSDT",
            "ETHUSDT",
            {"symbol": "BTCUSDT", "bidPr": "50000", "askPr": "50001", "lastPr": "50000.5"},
            {"bidPr": "50000", "askPr": "50001", "lastPr": "50000.5"},
            {"symbol": "ETHUSDT", "bidPr": "2000", "askPr": "2001", "lastPr": "2000.5"},
        ),
        (
            "okx",
            ccxt.okx(),
            "BTC-USDT-SWAP",
            "ETH-USDT-SWAP",
            {"instId": "BTC-USDT-SWAP", "bidPx": "50000", "askPx": "50001", "last": "50000.5"},
            {"bidPx": "50000", "askPx": "50001", "last": "50000.5"},
            {"instId": "ETH-USDT-SWAP", "bidPx": "2000", "askPx": "2001", "last": "2000.5"},
        ),
        (
            "gateio",
            ccxt.gate(),
            "BTC_USDT",
            "ETH_USDT",
            {"contract": "BTC_USDT", "highest_bid": "50000", "lowest_ask": "50001", "last": "50000.5"},
            {"highest_bid": "50000", "lowest_ask": "50001", "last": "50000.5"},
            {"contract": "ETH_USDT", "highest_bid": "2000", "lowest_ask": "2001", "last": "2000.5"},
        ),
        (
            "kucoinfutures",
            ccxt.kucoinfutures(),
            "XBTUSDTM",
            "ETHUSDTM",
            {"symbol": "XBTUSDTM", "bestBidPrice": "50000", "bestAskPrice": "50001", "price": "50000.5"},
            {"bestBidPrice": "50000", "bestAskPrice": "50001", "price": "50000.5"},
            {"symbol": "ETHUSDTM", "bestBidPrice": "2000", "bestAskPrice": "2001", "price": "2000.5"},
        ),
    ]
    for ex_name, ex_client, btc_id, eth_id, ok_row, missing_row, wrong_row in venue_specs:
        btc_mkt = {
            "id": btc_id,
            "symbol": sym_btc,
            "base": "BTC",
            "quote": "USDT",
            "settle": "USDT",
            "swap": True,
            "linear": True,
            "contract": True,
        }
        eth_mkt = {
            "id": eth_id,
            "symbol": sym_eth,
            "base": "ETH",
            "quote": "USDT",
            "settle": "USDT",
            "swap": True,
            "linear": True,
            "contract": True,
        }
        ex_client.markets = {sym_btc: btc_mkt, sym_eth: eth_mkt}
        ex_client.markets_by_id = {btc_id: [btc_mkt], eth_id: [eth_mkt]}
        for label, raw_row, expect_ok in (
            ("matching", ok_row, True),
            ("absent", missing_row, False),
            ("conflicting", wrong_row, False),
        ):
            bot = ccxt_bot_mod.CCXTBot.__new__(ccxt_bot_mod.CCXTBot)
            bot.exchange = ex_name
            bot.symbol_ids = {sym_btc: btc_id, sym_eth: eth_id}
            bot.markets_dict = {sym_btc: btc_mkt, sym_eth: eth_mkt}

            async def _fetch_parsed(_sym, _ex=ex_client, _row=raw_row, _mkt=btc_mkt):
                return _ex.parse_ticker(_row, _mkt)

            bot.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_fetch_parsed)
            res = await bot.fetch_fallback_tickers_for_symbols([sym_btc])
            if expect_ok:
                assert sym_btc in res and res[sym_btc]["bid"] == 50000.0, f"{ex_name}/{label}"
            else:
                assert sym_btc not in res, f"{ex_name}/{label} must be rejected"

    # 2. Bitunix single-row WS rollover alternating replay MUST NOT move live WS quote backward
    #    to the older bucket or renew the observation timestamp of an unchanged current row.
    m1 = 1_700_000_040_000  # exact minute boundary
    m2 = m1 + 60_000
    now_box = [m1 + 59_000]
    cm = cm_mod.CandlestickManager(
        exchange=None,
        exchange_name="bitunix",
        cache_dir=str(tmp_path / "cm_ws"),
        archive_enabled=False,
    )
    cm._now_ms_callback = lambda: now_box[0]
    # First snapshot primes the watcher session on M1.
    await cm.ingest_live_ws_ohlcv(sym_btc, [[m1, 100.0, 101.0, 99.0, 100.0, 10.0]])
    assert cm.get_recent_live_ws_price(sym_btc) is None
    # Rollover: new minute M2 arrives at M2 + 1000ms with close=120.
    now_box[0] = m2 + 1_000
    await cm.ingest_live_ws_ohlcv(sym_btc, [[m2, 120.0, 121.0, 119.0, 120.0, 5.0]])
    q1 = cm.get_recent_live_ws_price(sym_btc)
    assert q1 == (120.0, m2 + 1_000, m2)
    # +2s: unchanged single-row replay of previous minute M1 MUST NOT overwrite M2's 120 quote.
    now_box[0] = m2 + 2_000
    await cm.ingest_live_ws_ohlcv(sym_btc, [[m1, 100.0, 101.0, 99.0, 100.0, 10.0]])
    assert cm.get_recent_live_ws_price(sym_btc) == (120.0, m2 + 1_000, m2)
    # +3s: unchanged single-row replay of M2 MUST NOT renew its observation timestamp.
    now_box[0] = m2 + 3_000
    await cm.ingest_live_ws_ohlcv(sym_btc, [[m2, 120.0, 121.0, 119.0, 120.0, 5.0]])
    assert cm.get_recent_live_ws_price(sym_btc) == (120.0, m2 + 1_000, m2)
    # +4s: genuinely updated M2 close=125 MUST advance price and observation timestamp.
    now_box[0] = m2 + 4_000
    await cm.ingest_live_ws_ohlcv(sym_btc, [[m2, 120.0, 126.0, 119.0, 125.0, 8.0]])
    assert cm.get_recent_live_ws_price(sym_btc) == (125.0, m2 + 4_000, m2)

    # 3. Slow cohort failure (>60% of max_age_ms) MUST still reserve a retry window for healthy
    #    per-symbol probes in partition_market_quotes.
    probe_calls = []

    async def _slow_cohort_fast_singletons(group):
        if len(group) > 1:
            await asyncio.sleep(0.08)
            raise market_snapshot.MarketSnapshotUnavailable("cohort failed slowly")
        probe_calls.append(group[0])
        return {group[0]: 100.0 if group[0] == sym_btc else 200.0}

    recovered = await market_data.partition_market_quotes(
        [sym_btc, sym_eth],
        _slow_cohort_fast_singletons,
        max_age_ms=100,
    )
    assert recovered == {sym_btc: 100.0, sym_eth: 200.0}
    assert set(probe_calls) == {sym_btc, sym_eth}

    # 4. Held entry_initial_partial_long (position size > 0) MUST be eligible for degraded quotes,
    #    while flat entry_initial_normal_long / entry_initial_partial_long (size == 0) MUST NOT.
    bot_pos = SimpleNamespace(
        positions={
            sym_btc: {"long": {"size": 0.25}, "short": {"size": 0.0}},
            sym_eth: {"long": {"size": 0.0}, "short": {"size": 0.0}},
        }
    )
    assert market_data._order_eligible_for_degraded_quote(
        bot_pos,
        {"symbol": sym_btc, "position_side": "long", "reduce_only": False, "pb_order_type": "entry_initial_partial_long"},
    ) is True
    assert market_data._order_eligible_for_degraded_quote(
        bot_pos,
        {"symbol": sym_eth, "position_side": "long", "reduce_only": False, "pb_order_type": "entry_initial_partial_long"},
    ) is False
    assert market_data._order_eligible_for_degraded_quote(
        bot_pos,
        {"symbol": sym_eth, "position_side": "long", "reduce_only": False, "pb_order_type": "entry_initial_normal_long"},
    ) is False


@pytest.mark.asyncio
async def test_r17_aging_sibling_partial_retry_window_and_bitunix_update_order_queue_age(
    tmp_path, monkeypatch
):
    """R17 regressions: an 8s-old sibling partial must not starve another symbol's retry; Bitunix same-minute replays and 20s queue delays must not roll back quotes or recreate freshness."""
    import candlestick_manager as cm_mod
    import exchanges.bitunix as bitunix_mod
    import live.market_data as market_data
    import live.market_snapshot as market_snapshot
    import utils as utils_mod

    sym_btc = "BTC/USDT:USDT"
    sym_eth = "ETH/USDT:USDT"

    # 1. With a 10s TTL and an 8s-old harvested sibling partial (80% of TTL), partition_market_quotes
    #    MUST still give the missing symbol a finite retry window so its close recovers, AND must
    #    revalidate harvested partials after probing so an expired partial is dropped cleanly.
    now_ms = [1_700_000_100_000]
    monkeypatch.setattr(market_data, "_utc_ms", lambda: now_ms[0])
    probe_attempts = []

    async def _cohort_with_8s_partial_then_recover(group):
        if len(group) > 1:
            err = market_snapshot.MarketSnapshotUnavailable("eth missing on cohort")
            err.partial_snapshots = {
                sym_btc: market_snapshot.MarketSnapshot(
                    symbol=sym_btc,
                    bid=50_000.0,
                    ask=50_001.0,
                    last=50_000.5,
                    fetched_ms=now_ms[0] - 8_000,
                    source="fetch_tickers",
                )
            }
            raise err
        probe_attempts.append(group[0])
        return {
            group[0]: market_snapshot.MarketSnapshot(
                symbol=group[0],
                bid=2_000.0,
                ask=2_001.0,
                last=2_000.5,
                fetched_ms=now_ms[0],
                source="fetch_tickers_symbols",
            )
        }

    partial_meta = {}
    snaps = await market_data.partition_market_quotes(
        [sym_btc, sym_eth],
        _cohort_with_8s_partial_then_recover,
        max_age_ms=10_000,
        partial_value=lambda s: s,
        partial_meta_out=partial_meta,
    )
    assert probe_attempts == [sym_eth], "8s sibling partial must not starve missing symbol retry"
    assert sym_btc in snaps and sym_eth in snaps

    # If the aging 9.9s partial crosses the 10s TTL during the missing-symbol probe, post-probe
    # revalidation MUST drop the expired sibling while keeping the newly recovered symbol.
    async def _cohort_with_expiring_partial(group):
        if len(group) > 1:
            err = market_snapshot.MarketSnapshotUnavailable("eth missing")
            err.partial_snapshots = {
                sym_btc: market_snapshot.MarketSnapshot(
                    symbol=sym_btc,
                    bid=50_000.0,
                    ask=50_001.0,
                    last=50_000.5,
                    fetched_ms=now_ms[0] - 9_900,
                    source="fetch_tickers",
                )
            }
            raise err
        now_ms[0] += 200  # sibling is now 10.1s old (> 10s TTL)
        return {
            group[0]: market_snapshot.MarketSnapshot(
                symbol=group[0],
                bid=2_000.0,
                ask=2_001.0,
                last=2_000.5,
                fetched_ms=now_ms[0],
                source="fetch_tickers_symbols",
            )
        }

    partial_meta2 = {}
    snaps2 = await market_data.partition_market_quotes(
        [sym_btc, sym_eth],
        _cohort_with_expiring_partial,
        max_age_ms=10_000,
        partial_value=lambda s: s,
        partial_meta_out=partial_meta2,
    )
    assert sym_eth in snaps2 and sym_btc not in snaps2
    assert sym_btc not in partial_meta2.get("symbols", set())

    # 2. Bitunix native kline parser + CandlestickManager quote admission:
    #    (a) Same-minute updates at +1s (110) and +2s (120) must reject re-delivery of +1s at +3s
    #        and re-delivery of +2s at +4s without rolling back price or renewing observed_ms.
    #    (b) A 20s-old queued update must retain its original local receipt time and fail a 10s TTL.
    m0 = 1_700_000_040_000
    wall_ms = [m0 + 500]
    mono_s = [1000.0]
    monkeypatch.setattr(utils_mod, "utc_ms", lambda: wall_ms[0])
    monkeypatch.setattr(bitunix_mod.time, "monotonic", lambda: mono_s[0])
    monkeypatch.setattr(cm_mod.time, "monotonic", lambda: mono_s[0])

    stream = bitunix_mod.BitunixOrderStream.__new__(bitunix_mod.BitunixOrderStream)
    stream.rest = type(
        "_Rest",
        (),
        {
            "safe_symbol": staticmethod(lambda mid: sym_btc if mid == "BTCUSDT" else mid),
            "timeframe_milliseconds": {"1m": 60_000},
        },
    )()
    stream._log_ohlc_envelope_repaired = lambda *a, **kw: None

    cm = cm_mod.CandlestickManager(
        exchange=None,
        exchange_name="bitunix",
        cache_dir=str(tmp_path / "cm_r17"),
        archive_enabled=False,
    )
    cm._now_ms_callback = lambda: wall_ms[0]

    def _frame(ts_ms: int, close_px: float):
        return {
            "ch": stream.KLINE_CHANNELS["1m"],
            "symbol": "BTCUSDT",
            "ts": ts_ms,
            "data": {"o": "100", "h": str(max(100.0, close_px)), "l": "99", "c": str(close_px), "b": "10"},
        }

    # Prime session at +0.5s
    sym, rows0 = stream._normalize_ohlcv_payload(_frame(m0 + 500, 100.0))
    await cm.ingest_live_ws_ohlcv(sym, rows0)
    assert cm.get_recent_live_ws_price(sym, max_age_ms=10_000) is None

    # +1s -> 110
    wall_ms[0] = m0 + 1_000
    mono_s[0] = 1000.5
    _, rows1 = stream._normalize_ohlcv_payload(_frame(m0 + 1_000, 110.0))
    await cm.ingest_live_ws_ohlcv(sym, rows1)
    assert cm.get_recent_live_ws_price(sym, max_age_ms=10_000) == (110.0, m0 + 1_000, m0)

    # +2s -> 120
    wall_ms[0] = m0 + 2_000
    mono_s[0] = 1001.5
    _, rows2 = stream._normalize_ohlcv_payload(_frame(m0 + 2_000, 120.0))
    await cm.ingest_live_ws_ohlcv(sym, rows2)
    assert cm.get_recent_live_ws_price(sym, max_age_ms=10_000) == (120.0, m0 + 2_000, m0)

    # +3s: re-delivery of +1s frame (110) must NOT roll back price or renew observed_ms
    wall_ms[0] = m0 + 3_000
    mono_s[0] = 1002.5
    _, replay1 = stream._normalize_ohlcv_payload(_frame(m0 + 1_000, 110.0))
    await cm.ingest_live_ws_ohlcv(sym, replay1)
    assert cm.get_recent_live_ws_price(sym, max_age_ms=10_000) == (120.0, m0 + 2_000, m0)

    # +4s: re-delivery of +2s frame (120) must NOT renew observed_ms
    wall_ms[0] = m0 + 4_000
    mono_s[0] = 1003.5
    _, replay2 = stream._normalize_ohlcv_payload(_frame(m0 + 2_000, 120.0))
    await cm.ingest_live_ws_ohlcv(sym, replay2)
    assert cm.get_recent_live_ws_price(sym, max_age_ms=10_000) == (120.0, m0 + 2_000, m0)

    # Queue-delay test: frame arrives at +5s (130), sits queued for 20s, ingested at +25s -> MUST fail 10s TTL.
    wall_ms[0] = m0 + 5_000
    mono_s[0] = 1004.5
    _, queued_rows = stream._normalize_ohlcv_payload(_frame(m0 + 5_000, 130.0))
    wall_ms[0] = m0 + 25_000
    mono_s[0] = 1024.5
    await cm.ingest_live_ws_ohlcv(sym, queued_rows)
    assert cm.get_recent_live_ws_price(sym, max_age_ms=10_000) is None
    assert cm.get_recent_live_ws_price(sym, max_age_ms=30_000) == (130.0, m0 + 5_000, m0)


@pytest.mark.asyncio
async def test_r18_aging_sibling_full_retry_budget_and_bitunix_replay_candle_provenance(
    tmp_path, monkeypatch
):
    """R18 regressions: a 9.9s sibling partial must not truncate a 400ms missing-symbol retry, and out-of-order Bitunix updates replayed before or after rollover must not corrupt finalized candles."""
    import numpy as np
    import candlestick_manager as cm_mod
    import exchanges.bitunix as bitunix_mod
    import live.market_data as market_data
    import live.market_snapshot as market_snapshot
    import utils as utils_mod

    sym_btc = "BTC/USDT:USDT"
    sym_eth = "ETH/USDT:USDT"

    # 1. With a 10s TTL and a 9.9s cached sibling partial, a 400ms scoped retry for the missing
    #    held symbol MUST still complete (not be cut off at 250ms), while post-probe revalidation
    #    drops the expired sibling cleanly.
    now_ms = [1_700_000_200_000]
    monkeypatch.setattr(market_data, "_utc_ms", lambda: now_ms[0])

    async def _cohort_9900ms_partial_and_400ms_retry(group):
        if len(group) > 1:
            err = market_snapshot.MarketSnapshotUnavailable("eth transient failure")
            err.partial_snapshots = {
                sym_btc: market_snapshot.MarketSnapshot(
                    symbol=sym_btc,
                    bid=50_000.0,
                    ask=50_001.0,
                    last=50_000.5,
                    fetched_ms=now_ms[0] - 9_900,
                    source="fetch_tickers",
                )
            }
            raise err
        await asyncio.sleep(0.4)
        now_ms[0] += 400
        return {
            group[0]: market_snapshot.MarketSnapshot(
                symbol=group[0],
                bid=2_000.0,
                ask=2_001.0,
                last=2_000.5,
                fetched_ms=now_ms[0],
                source="fetch_tickers_symbols",
            )
        }

    snaps = await market_data.partition_market_quotes(
        [sym_btc, sym_eth],
        _cohort_9900ms_partial_and_400ms_retry,
        max_age_ms=10_000,
        partial_value=lambda s: s,
    )
    assert sym_eth in snaps and snaps[sym_eth].bid == 2_000.0
    assert sym_btc not in snaps, "expired 9.9s sibling must be dropped after 400ms probe"

    # 2. Out-of-order Bitunix updates replayed BEFORE or AFTER rollover MUST NOT corrupt the
    #    predecessor candle or overwrite an already-finalized candle used by completed-candle fallback.
    m_seed = 1_700_000_040_000
    m1 = m_seed + 60_000
    m2 = m1 + 60_000
    for replay_phase in ("before_rollover", "after_rollover"):
        wall_ms = [m1 + 500]
        mono_s = [2000.0]
        monkeypatch.setattr(utils_mod, "utc_ms", lambda: wall_ms[0])
        monkeypatch.setattr(bitunix_mod.time, "monotonic", lambda: mono_s[0])
        monkeypatch.setattr(cm_mod.time, "monotonic", lambda: mono_s[0])

        stream = bitunix_mod.BitunixOrderStream.__new__(bitunix_mod.BitunixOrderStream)
        stream.rest = type(
            "_Rest",
            (),
            {
                "safe_symbol": staticmethod(lambda mid: sym_btc if mid == "BTCUSDT" else mid),
                "timeframe_milliseconds": {"1m": 60_000},
            },
        )()
        stream._log_ohlc_envelope_repaired = lambda *a, **kw: None

        cm = cm_mod.CandlestickManager(
            exchange=None,
            exchange_name="bitunix",
            cache_dir=str(tmp_path / f"cm_r18_{replay_phase}"),
            archive_enabled=False,
        )
        cm._now_ms_callback = lambda: wall_ms[0]
        # Seed canonical history so WS persistence is enabled.
        seed_row = np.array([(m_seed, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=cm_mod.CANDLE_DTYPE)
        async with cm._acquire_fetch_lock(sym_btc, "1m"):
            cm._persist_rest_minute_batch(sym_btc, seed_row, seed_row, last_refresh_ms=m_seed, defer_index=False)

        def _frame(ts_ms: int, close_px: float):
            return {
                "ch": stream.KLINE_CHANNELS["1m"],
                "symbol": "BTCUSDT",
                "ts": ts_ms,
                "data": {"o": "100", "h": str(max(100.0, close_px)), "l": "99", "c": str(close_px), "b": "10"},
            }

        # Prime session on m1 at +0.5s
        sym, r0 = stream._normalize_ohlcv_payload(_frame(m1 + 500, 105.0))
        await cm.ingest_live_ws_ohlcv(sym, r0)
        # +1s -> 110
        wall_ms[0], mono_s[0] = m1 + 1_000, 2000.5
        _, r1 = stream._normalize_ohlcv_payload(_frame(m1 + 1_000, 110.0))
        await cm.ingest_live_ws_ohlcv(sym, r1)
        # +2s -> 120
        wall_ms[0], mono_s[0] = m1 + 2_000, 2001.5
        _, r2 = stream._normalize_ohlcv_payload(_frame(m1 + 2_000, 120.0))
        await cm.ingest_live_ws_ohlcv(sym, r2)

        if replay_phase == "before_rollover":
            # Replay +1s (110) before rollover: must not replace predecessor provenance.
            wall_ms[0], mono_s[0] = m1 + 3_000, 2002.5
            _, replay_old = stream._normalize_ohlcv_payload(_frame(m1 + 1_000, 110.0))
            await cm.ingest_live_ws_ohlcv(sym, replay_old)

        # Fresh successor m2 arrives at m2 + 1s, sealing m1 to disk.
        wall_ms[0], mono_s[0] = m2 + 1_000, 2060.5
        _, r_succ = stream._normalize_ohlcv_payload(_frame(m2 + 1_000, 121.0))
        await cm.ingest_live_ws_ohlcv(sym, r_succ)

        if replay_phase == "after_rollover":
            # Replay +1s (110) after rollover: must not overwrite finalized m1 candle on disk.
            wall_ms[0], mono_s[0] = m2 + 2_000, 2061.5
            _, replay_old = stream._normalize_ohlcv_payload(_frame(m1 + 1_000, 110.0))
            await cm.ingest_live_ws_ohlcv(sym, replay_old)

        # Completed-candle fallback MUST read m1's true close of 120.0 (not 110.0).
        latest = cm.get_recent_completed_1m_close(sym_btc)
        assert latest is not None and latest[0] == pytest.approx(120.0) and latest[1] == m1, (
            f"{replay_phase}: expected finalized close 120.0 at {m1}, got {latest}"
        )


@pytest.mark.asyncio
async def test_r19_optional_flat_retry_preserves_held_quote_and_preboundary_ws_preserves_rest_candle(
    tmp_path, monkeypatch
):
    """R19 regressions: optional flat-symbol retries must not outlive a held symbol's TTL (while missing held symbols keep the full retry budget), and queued pre-boundary Bitunix frames processed after rollover must not overwrite finalized REST candles."""
    import time as _time
    import numpy as np
    import candlestick_manager as cm_mod
    import exchanges.bitunix as bitunix_mod
    import live.market_data as market_data
    import live.market_snapshot as market_snapshot
    import utils as utils_mod

    sym_held = "BTC/USDT:USDT"
    sym_held2 = "SOL/USDT:USDT"
    sym_flat = "ETH/USDT:USDT"

    # 1a. Optional flat-symbol retry stays pending while held symbol already has an 8s-old
    #     primary quote on a 10s TTL: optional retry must stop around 1s (<= remaining/2),
    #     keeping the held quote fresh (<10s) so the reduce-only close is admitted.
    t0_wall = 1_700_000_300_000
    t0_mono = _time.monotonic()
    monkeypatch.setattr(
        market_data,
        "_utc_ms",
        lambda: t0_wall + int((_time.monotonic() - t0_mono) * 1000),
    )
    release_flat = asyncio.Event()

    async def _held_8s_and_hanging_flat(group):
        if len(group) > 1:
            err = market_snapshot.MarketSnapshotUnavailable("flat missing")
            err.partial_snapshots = {
                sym_held: market_snapshot.MarketSnapshot(
                    symbol=sym_held,
                    bid=50_000.0,
                    ask=50_001.0,
                    last=50_000.5,
                    fetched_ms=t0_wall - 8_000,
                    source="fetch_tickers",
                )
            }
            raise err
        await release_flat.wait()
        return {}

    started = _time.monotonic()
    snaps_opt = await market_data.partition_market_quotes(
        [sym_held, sym_flat],
        _held_8s_and_hanging_flat,
        max_age_ms=10_000,
        priority_symbols={sym_held},
        partial_value=lambda s: s,
    )
    elapsed = _time.monotonic() - started
    release_flat.set()
    assert elapsed < 1.8, f"optional flat retry waited {elapsed:.2f}s and risked expiring held quote"
    assert sym_held in snaps_opt and sym_flat not in snaps_opt

    # 1b. Missing HELD symbol (in priority_symbols) still keeps full retry budget (400ms completes)
    #     even when sibling held quote is 9.9s old.
    t1_wall = 1_700_000_400_000
    t1_mono = _time.monotonic()
    monkeypatch.setattr(
        market_data,
        "_utc_ms",
        lambda: t1_wall + int((_time.monotonic() - t1_mono) * 1000),
    )

    async def _held_9900ms_and_400ms_held2(group):
        if len(group) > 1:
            err = market_snapshot.MarketSnapshotUnavailable("held2 missing")
            err.partial_snapshots = {
                sym_held: market_snapshot.MarketSnapshot(
                    symbol=sym_held,
                    bid=50_000.0,
                    ask=50_001.0,
                    last=50_000.5,
                    fetched_ms=t1_wall - 9_900,
                    source="fetch_tickers",
                )
            }
            raise err
        await asyncio.sleep(0.4)
        return {
            group[0]: market_snapshot.MarketSnapshot(
                symbol=group[0],
                bid=150.0,
                ask=150.2,
                last=150.1,
                fetched_ms=t1_wall + 400,
                source="fetch_tickers_symbols",
            )
        }

    snaps_prio = await market_data.partition_market_quotes(
        [sym_held, sym_held2],
        _held_9900ms_and_400ms_held2,
        max_age_ms=10_000,
        priority_symbols={sym_held, sym_held2},
        partial_value=lambda s: s,
    )
    assert sym_held2 in snaps_prio and snaps_prio[sym_held2].bid == 150.0
    assert sym_held not in snaps_prio

    # 2. Queued in-progress Bitunix frame received at +59s (close=110) processed at +60.5s AFTER
    #    REST persisted finalized close=120 MUST NOT overwrite canonical 120 on disk or in cache,
    #    including when read back by a fresh manager (restart).
    m_seed = 1_700_000_040_000
    m1 = m_seed + 60_000
    m2 = m1 + 60_000
    wall_ms = [m1 + 10_000]
    mono_s = [3000.0]
    monkeypatch.setattr(utils_mod, "utc_ms", lambda: wall_ms[0])
    monkeypatch.setattr(bitunix_mod.time, "monotonic", lambda: mono_s[0])
    monkeypatch.setattr(cm_mod.time, "monotonic", lambda: mono_s[0])

    stream = bitunix_mod.BitunixOrderStream.__new__(bitunix_mod.BitunixOrderStream)
    stream.rest = type(
        "_Rest",
        (),
        {
            "safe_symbol": staticmethod(lambda mid: sym_held if mid == "BTCUSDT" else mid),
            "timeframe_milliseconds": {"1m": 60_000},
        },
    )()
    stream._log_ohlc_envelope_repaired = lambda *a, **kw: None

    cache_dir = str(tmp_path / "cm_r19_preboundary")
    cm = cm_mod.CandlestickManager(
        exchange=None,
        exchange_name="bitunix",
        cache_dir=cache_dir,
        archive_enabled=False,
    )
    cm._now_ms_callback = lambda: wall_ms[0]
    seed_row = np.array([(m_seed, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=cm_mod.CANDLE_DTYPE)
    async with cm._acquire_fetch_lock(sym_held, "1m"):
        cm._persist_rest_minute_batch(sym_held, seed_row, seed_row, last_refresh_ms=m_seed, defer_index=False)

    def _frame(ts_ms: int, close_px: float):
        return {
            "ch": stream.KLINE_CHANNELS["1m"],
            "symbol": "BTCUSDT",
            "ts": ts_ms,
            "data": {"o": "100", "h": str(max(100.0, close_px)), "l": "99", "c": str(close_px), "b": "10"},
        }

    # Prime session at +10s
    sym, r_prime = stream._normalize_ohlcv_payload(_frame(m1 + 10_000, 105.0))
    await cm.ingest_live_ws_ohlcv(sym, r_prime)

    # In-progress frame arrives on socket at +59s with close=110 (queued before rollover)
    wall_ms[0], mono_s[0] = m1 + 59_000, 3049.0
    _, r_queued_59s = stream._normalize_ohlcv_payload(_frame(m1 + 59_000, 110.0))

    # Rollover occurs: REST persists canonical finalized m1 with close=120 at +60.2s
    wall_ms[0], mono_s[0] = m2 + 200, 3050.2
    rest_m1 = np.array([(m1, 100.0, 121.0, 99.0, 120.0, 20.0)], dtype=cm_mod.CANDLE_DTYPE)
    async with cm._acquire_fetch_lock(sym_held, "1m"):
        cm._persist_rest_minute_batch(sym_held, rest_m1, rest_m1, last_refresh_ms=m2 + 200, defer_index=False)

    # Queued +59s WS frame is now processed at +60.5s: MUST NOT overwrite canonical 120.0!
    wall_ms[0], mono_s[0] = m2 + 500, 3050.5
    await cm.ingest_live_ws_ohlcv(sym, r_queued_59s)

    assert cm.get_recent_completed_1m_close(sym_held) == (120.0, m1)
    cm_restarted = cm_mod.CandlestickManager(
        exchange=None,
        exchange_name="bitunix",
        cache_dir=cache_dir,
        archive_enabled=False,
    )
    cm_restarted._now_ms_callback = lambda: m2 + 12_000
    assert cm_restarted.get_recent_completed_1m_close(sym_held) == (120.0, m1)


@pytest.mark.asyncio
async def test_r20_successor_only_preserves_rest_candle_and_recovered_priority_bounds_flat_retry(
    tmp_path, monkeypatch
):
    """R20 regressions: successor-only Bitunix frame after queued pre-boundary update must not overwrite finalized REST candle, and a priority quote recovered via singleton retry must dynamically tighten pending flat retries."""
    import time as _time
    import numpy as np
    import candlestick_manager as cm_mod
    import exchanges.bitunix as bitunix_mod
    import live.market_data as market_data
    import live.market_snapshot as market_snapshot
    import utils as utils_mod

    sym_held = "BTC/USDT:USDT"
    sym_flat = "ETH/USDT:USDT"

    # 1. Successor-only Bitunix frame after queued +59s pre-boundary update MUST NOT overwrite
    #    the finalized REST candle (120.0) via carried predecessor observation.
    m_seed = 1_700_000_040_000
    m1 = m_seed + 60_000
    m2 = m1 + 60_000
    wall_ms = [m1 + 10_000]
    mono_s = [4000.0]
    with monkeypatch.context() as mp:
        mp.setattr(utils_mod, "utc_ms", lambda: wall_ms[0])
        mp.setattr(bitunix_mod.time, "monotonic", lambda: mono_s[0])
        mp.setattr(cm_mod.time, "monotonic", lambda: mono_s[0])

        stream = bitunix_mod.BitunixOrderStream.__new__(bitunix_mod.BitunixOrderStream)
        stream.rest = type(
            "_Rest",
            (),
            {
                "safe_symbol": staticmethod(lambda mid: sym_held if mid == "BTCUSDT" else mid),
                "timeframe_milliseconds": {"1m": 60_000},
            },
        )()
        stream._log_ohlc_envelope_repaired = lambda *a, **kw: None

        cache_dir = str(tmp_path / "cm_r20_successor")
        cm = cm_mod.CandlestickManager(
            exchange=None,
            exchange_name="bitunix",
            cache_dir=cache_dir,
            archive_enabled=False,
        )
        cm._now_ms_callback = lambda: wall_ms[0]
        seed_row = np.array([(m_seed, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=cm_mod.CANDLE_DTYPE)
        async with cm._acquire_fetch_lock(sym_held, "1m"):
            cm._persist_rest_minute_batch(sym_held, seed_row, seed_row, last_refresh_ms=m_seed, defer_index=False)

        def _frame(ts_ms: int, close_px: float):
            return {
                "ch": stream.KLINE_CHANNELS["1m"],
                "symbol": "BTCUSDT",
                "ts": ts_ms,
                "data": {"o": "100", "h": str(max(100.0, close_px)), "l": "99", "c": str(close_px), "b": "10"},
            }

        # Prime session at +10s
        sym, r_prime = stream._normalize_ohlcv_payload(_frame(m1 + 10_000, 105.0))
        await cm.ingest_live_ws_ohlcv(sym, r_prime)

        # In-progress frame received at +59s with close=110 (queued before rollover)
        wall_ms[0], mono_s[0] = m1 + 59_000, 4049.0
        _, r_queued_59s = stream._normalize_ohlcv_payload(_frame(m1 + 59_000, 110.0))

        # REST persists canonical finalized m1 with close=120 at +60.2s
        wall_ms[0], mono_s[0] = m2 + 200, 4050.2
        rest_m1 = np.array([(m1, 100.0, 121.0, 99.0, 120.0, 20.0)], dtype=cm_mod.CANDLE_DTYPE)
        async with cm._acquire_fetch_lock(sym_held, "1m"):
            cm._persist_rest_minute_batch(sym_held, rest_m1, rest_m1, last_refresh_ms=m2 + 200, defer_index=False)

        # Queued +59s frame processed at +60.5s (0 rows written, saved in observations)
        wall_ms[0], mono_s[0] = m2 + 500, 4050.5
        assert await cm.ingest_live_ws_ohlcv(sym, r_queued_59s) == 0

        # Next single-row successor m2 arrives at +61.5s: MUST NOT overwrite finalized m1 (120.0) with 110.0!
        wall_ms[0], mono_s[0] = m2 + 1_500, 4051.5
        _, r_succ = stream._normalize_ohlcv_payload(_frame(m2 + 1_500, 121.0))
        assert await cm.ingest_live_ws_ohlcv(sym, r_succ) == 0

        assert cm.get_recent_completed_1m_close(sym_held) == (120.0, m1)
        cm_fresh = cm_mod.CandlestickManager(
            exchange=None,
            exchange_name="bitunix",
            cache_dir=cache_dir,
            archive_enabled=False,
        )
        cm_fresh._now_ms_callback = lambda: m2 + 12_000
        assert cm_fresh.get_recent_completed_1m_close(sym_held) == (120.0, m1)

    # 2. Cohort fails with NO partials; held symbol recovers via singleton retry after 100ms with an
    #    8s-old live_ws_candle_fallback (10s TTL) while flat symbol hangs: partition_market_quotes MUST
    #    dynamically tighten and cancel the pending flat retry within ~1.1s so the held quote stays fresh.
    t0_wall = 1_700_000_500_000
    t0_mono = _time.monotonic()
    monkeypatch.setattr(
        market_data,
        "_utc_ms",
        lambda: t0_wall + int((_time.monotonic() - t0_mono) * 1000),
    )
    release_flat = asyncio.Event()

    async def _no_partials_then_priority_recovers_8s_quote(group):
        if len(group) > 1:
            raise market_snapshot.MarketSnapshotUnavailable("cohort failed with no partials")
        if group[0] == sym_held:
            await asyncio.sleep(0.1)
            return {
                sym_held: market_snapshot.MarketSnapshot(
                    symbol=sym_held,
                    bid=50_000.0,
                    ask=50_000.0,
                    last=50_000.0,
                    fetched_ms=t0_wall - 8_000,
                    source="live_ws_candle_fallback",
                )
            }
        await release_flat.wait()
        return {}

    started = _time.monotonic()
    snaps = await market_data.partition_market_quotes(
        [sym_held, sym_flat],
        _no_partials_then_priority_recovers_8s_quote,
        max_age_ms=10_000,
        priority_symbols={sym_held},
        partial_value=lambda s: s,
    )
    elapsed = _time.monotonic() - started
    release_flat.set()
    assert elapsed < 1.8, f"hanging flat retry waited {elapsed:.2f}s after priority recovered 8s quote"
    assert sym_held in snaps and sym_flat not in snaps
    now_after = t0_wall + int((_time.monotonic() - t0_mono) * 1000)
    assert snaps[sym_held].is_fresh(now_after, 10_000)


@pytest.mark.asyncio
async def test_r21_ccxt_sliding_preboundary_and_protective_panic_ready_quote_budget(
    tmp_path, monkeypatch
):
    """R21 regressions: clockless CCXT successor-only and sliding-cache unchanged-predecessor WS frames must not overwrite finalized REST candles; protective planner partition must bound sibling waits against ready WS quote remaining TTL."""
    import time as _time
    import numpy as np
    import candlestick_manager as cm_mod
    import live.market_snapshot as market_snapshot
    import passivbot as pb_mod

    sym_a = "BTC/USDT:USDT"
    sym_b = "ETH/USDT:USDT"

    # 1. Both plain clockless CCXT successor-only AND sliding-cache unchanged-predecessor frames
    #    after an in-progress +59s observation MUST NOT overwrite a finalized REST candle (120.0).
    m_seed = 1_700_000_040_000
    m1 = m_seed + 60_000
    m2 = m1 + 60_000
    for delivery_mode in ("successor_only", "sliding_cache_repeat"):
        wall_ms = [m1 + 10_000]
        cache_dir = str(tmp_path / f"cm_r21_{delivery_mode}")
        cm = cm_mod.CandlestickManager(
            exchange=None,
            exchange_name="bybit",
            cache_dir=cache_dir,
            archive_enabled=False,
        )
        cm._now_ms_callback = lambda: wall_ms[0]
        seed_row = np.array([(m_seed, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=cm_mod.CANDLE_DTYPE)
        async with cm._acquire_fetch_lock(sym_a, "1m"):
            cm._persist_rest_minute_batch(sym_a, seed_row, seed_row, last_refresh_ms=m_seed, defer_index=False)

        # Prime session at +10s, then observe in-progress m1 close=110 at +59s (plain CCXT list, no transport clocks).
        await cm.ingest_live_ws_ohlcv(sym_a, [[m1, 100.0, 106.0, 99.0, 105.0, 10.0]])
        wall_ms[0] = m1 + 59_000
        await cm.ingest_live_ws_ohlcv(sym_a, [[m1, 100.0, 111.0, 99.0, 110.0, 12.0]])

        # Rollover: REST persists finalized canonical m1 close=120 at +60.2s.
        wall_ms[0] = m2 + 200
        rest_m1 = np.array([(m1, 100.0, 121.0, 99.0, 120.0, 20.0)], dtype=cm_mod.CANDLE_DTYPE)
        async with cm._acquire_fetch_lock(sym_a, "1m"):
            cm._persist_rest_minute_batch(sym_a, rest_m1, rest_m1, last_refresh_ms=m2 + 200, defer_index=False)

        # Deliver successor at +61.5s either alone or alongside unchanged sliding-cache m1=110.
        wall_ms[0] = m2 + 1_500
        if delivery_mode == "successor_only":
            payload = [[m2, 120.0, 122.0, 119.0, 121.0, 5.0]]
        else:
            payload = [
                [m1, 100.0, 111.0, 99.0, 110.0, 12.0],
                [m2, 120.0, 122.0, 119.0, 121.0, 5.0],
            ]
        assert await cm.ingest_live_ws_ohlcv(sym_a, payload) == 0
        assert cm.get_recent_completed_1m_close(sym_a) == (120.0, m1)
        cm_fresh = cm_mod.CandlestickManager(
            exchange=None,
            exchange_name="bybit",
            cache_dir=cache_dir,
            archive_enabled=False,
        )
        cm_fresh._now_ms_callback = lambda: m2 + 12_000
        assert cm_fresh.get_recent_completed_1m_close(sym_a) == (120.0, m1)

    # 2. Protective planner partition with 10s TTL: symbol A has an 8s-old live_ws_candle_fallback
    #    (either harvested in cohort partials OR recovered by retry at 100ms) while symbol B stalls.
    #    The planner MUST cap B's wait at ~1s (remaining/2) instead of 2.5s so A stays fresh (<10s)
    #    and reaches Rust planning rather than expiring and deferring both panic symbols.
    for ready_mode in ("partial", "retry"):
        t0_wall = 1_700_000_600_000
        t0_mono = _time.monotonic()
        monkeypatch.setattr(
            pb_mod,
            "utc_ms",
            lambda _w=t0_wall, _m=t0_mono: _w + int((_time.monotonic() - _m) * 1000),
        )
        release_b = asyncio.Event()
        rust_seen_symbols = []

        bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
        bot.exchange = "bybit"
        bot._live_market_snapshot_max_age_ms = lambda: 10_000
        bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
        bot.positions = {
            sym_a: {"long": {"size": 1.0, "price": 50_000.0}, "short": {"size": 0.0, "price": 0.0}},
            sym_b: {"long": {"size": 1.0, "price": 2_000.0}, "short": {"size": 0.0, "price": 0.0}},
        }
        bot.open_orders = {}
        bot._emit_live_event = lambda *a, **kw: False
        bot._risk_input_structured_console_available = lambda: False

        async def _orch_snapshots(group, **_kw):
            if len(group) > 1:
                err = market_snapshot.MarketSnapshotUnavailable("cohort incomplete")
                if ready_mode == "partial":
                    err.partial_snapshots = {
                        sym_a: market_snapshot.MarketSnapshot(
                            symbol=sym_a,
                            bid=50_000.0,
                            ask=50_000.0,
                            last=50_000.0,
                            fetched_ms=t0_wall - 8_000,
                            source="live_ws_candle_fallback",
                        )
                    }
                raise err
            if group[0] == sym_a:
                await asyncio.sleep(0.1)
                return {
                    sym_a: market_snapshot.MarketSnapshot(
                        symbol=sym_a,
                        bid=50_000.0,
                        ask=50_000.0,
                        last=50_000.0,
                        fetched_ms=t0_wall - 8_000,
                        source="live_ws_candle_fallback",
                    )
                }
            await release_b.wait()
            return {}

        bot._get_orchestrator_market_snapshots = _orch_snapshots

        class _ReachedPlanning(Exception):
            pass

        def _capture_surface(syms, snaps):
            rust_seen_symbols.extend(syms)
            assert sym_a in snaps and sym_b not in snaps
            assert snaps[sym_a].is_fresh(pb_mod.utc_ms(), 10_000)
            raise _ReachedPlanning()

        bot._record_market_snapshot_surface = _capture_surface
        started = _time.monotonic()
        with pytest.raises(_ReachedPlanning):
            await bot.calc_protective_panic_ideal_orders_orchestrator(
                target_psides_by_symbol={sym_a: {"long"}, sym_b: {"long"}}
            )
        elapsed = _time.monotonic() - started
        release_b.set()
        assert elapsed < 1.8, f"{ready_mode}: protective partition waited {elapsed:.2f}s"
        assert rust_seen_symbols == [sym_a]


@pytest.mark.asyncio
async def test_r22_utc_midnight_sort_ccxt_reappearance_and_protective_cancel_drain(
    tmp_path, monkeypatch
):
    """R22 regressions: UTC midnight delayed successor sorts candidate bounds before canonical read; unchanged CCXT cache-slice reappearance preserves pre-boundary provenance; protective panic planning enforces a hard deadline even when sibling cancellation cleanup stalls."""
    import time as _time
    import numpy as np
    import candlestick_manager as cm_mod
    import live.market_snapshot as market_snapshot
    import passivbot as pb_mod

    sym_a = "BTC/USDT:USDT"
    sym_b = "ETH/USDT:USDT"
    one_min = 60_000
    midnight = 1_704_931_200_000  # 2024-01-11T00:00:00Z exact UTC midnight

    # 1. Cross-UTC-midnight delayed successor (00:00 observed at 00:00:59.9, ingested at 00:01:00.2
    #    after REST finalized 23:59 at 120): candidate rows [00:00, 23:59] MUST be sorted before
    #    canonical disk/cache reads so finalized 23:59 (120.0) is never overwritten with 110.0.
    wall_ms = [midnight - one_min + 10_000]  # 23:59:10
    cache_dir_mid = str(tmp_path / "cm_r22_midnight")
    cm_mid = cm_mod.CandlestickManager(
        exchange=None,
        exchange_name="bybit",
        cache_dir=cache_dir_mid,
        archive_enabled=False,
    )
    cm_mid._now_ms_callback = lambda: wall_ms[0]
    seed_2358 = np.array(
        [(midnight - 2 * one_min, 100.0, 101.0, 99.0, 100.0, 10.0)],
        dtype=cm_mod.CANDLE_DTYPE,
    )
    async with cm_mid._acquire_fetch_lock(sym_a, "1m"):
        cm_mid._persist_rest_minute_batch(sym_a, seed_2358, seed_2358, last_refresh_ms=midnight - 2 * one_min, defer_index=False)

    # Prime session on 23:59, then observe open 23:59 at 110.0
    await cm_mid.ingest_live_ws_ohlcv(sym_a, [[midnight - one_min, 100.0, 106.0, 99.0, 105.0, 10.0]])
    wall_ms[0] = midnight - 1_000  # 23:59:59
    await cm_mid.ingest_live_ws_ohlcv(sym_a, [[midnight - one_min, 100.0, 111.0, 99.0, 110.0, 12.0]])

    # REST finalizes 23:59 at 120.0 after midnight
    wall_ms[0] = midnight + 2_000
    rest_2359 = np.array([(midnight - one_min, 100.0, 121.0, 99.0, 120.0, 20.0)], dtype=cm_mod.CANDLE_DTYPE)
    async with cm_mid._acquire_fetch_lock(sym_a, "1m"):
        cm_mid._persist_rest_minute_batch(sym_a, rest_2359, rest_2359, last_refresh_ms=midnight + 2_000, defer_index=False)

    # Delayed 00:00 successor arrives after 00:01:00.2 so BOTH 00:00 and carried 23:59 are <= latest_finalized.
    wall_ms[0] = midnight + one_min + 200
    await cm_mid.ingest_live_ws_ohlcv(sym_a, [[midnight, 120.0, 122.0, 119.0, 121.0, 5.0]])
    cm_mid_fresh = cm_mod.CandlestickManager(
        exchange=None,
        exchange_name="bybit",
        cache_dir=cache_dir_mid,
        archive_enabled=False,
    )
    disk_2359 = cm_mid_fresh._load_from_disk(sym_a, midnight - one_min, midnight - one_min, timeframe="1m", merge_memory_cache=False)
    row_2359 = disk_2359[disk_2359["ts"] == midnight - one_min]
    assert len(row_2359) == 1 and float(row_2359[0]["c"]) == pytest.approx(120.0)

    # 2. CCXT cache-slice reappearance: open 110 observed -> REST finalizes 120 -> single-row
    #    successor omits m1 -> later multi-row slice re-includes unchanged m1=110 alongside m3:
    #    pre-boundary provenance MUST remain intact and MUST NOT overwrite REST 120.0.
    m0 = midnight
    m1 = m0 + one_min
    m2 = m1 + one_min
    m3 = m2 + one_min
    wall_ms2 = [m1 + 10_000]
    cache_dir_reap = str(tmp_path / "cm_r22_reappear")
    cm_reap = cm_mod.CandlestickManager(
        exchange=None,
        exchange_name="bybit",
        cache_dir=cache_dir_reap,
        archive_enabled=False,
    )
    cm_reap._now_ms_callback = lambda: wall_ms2[0]
    seed_m0 = np.array([(m0, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=cm_mod.CANDLE_DTYPE)
    async with cm_reap._acquire_fetch_lock(sym_a, "1m"):
        cm_reap._persist_rest_minute_batch(sym_a, seed_m0, seed_m0, last_refresh_ms=m0, defer_index=False)

    await cm_reap.ingest_live_ws_ohlcv(sym_a, [[m1, 100.0, 106.0, 99.0, 105.0, 10.0]])
    wall_ms2[0] = m1 + 59_000
    await cm_reap.ingest_live_ws_ohlcv(sym_a, [[m1, 100.0, 111.0, 99.0, 110.0, 12.0]])
    wall_ms2[0] = m2 + 200
    rest_m1 = np.array([(m1, 100.0, 121.0, 99.0, 120.0, 20.0)], dtype=cm_mod.CANDLE_DTYPE)
    async with cm_reap._acquire_fetch_lock(sym_a, "1m"):
        cm_reap._persist_rest_minute_batch(sym_a, rest_m1, rest_m1, last_refresh_ms=m2 + 200, defer_index=False)
    # One-row successor slice omits m1
    wall_ms2[0] = m2 + 1_000
    await cm_reap.ingest_live_ws_ohlcv(sym_a, [[m2, 120.0, 122.0, 119.0, 121.0, 5.0]])
    # Next wave re-includes unchanged m1=110 alongside new m3
    wall_ms2[0] = m3 + 1_000
    await cm_reap.ingest_live_ws_ohlcv(
        sym_a,
        [
            [m1, 100.0, 111.0, 99.0, 110.0, 12.0],
            [m3, 121.0, 123.0, 120.0, 122.0, 6.0],
        ],
    )
    cm_reap_fresh = cm_mod.CandlestickManager(
        exchange=None,
        exchange_name="bybit",
        cache_dir=cache_dir_reap,
        archive_enabled=False,
    )
    disk_m1 = cm_reap_fresh._load_from_disk(sym_a, m1, m1, timeframe="1m", merge_memory_cache=False)
    row_m1 = disk_m1[disk_m1["ts"] == m1]
    assert len(row_m1) == 1 and float(row_m1[0]["c"]) == pytest.approx(120.0)

    # 3. Protective panic planning with cancellation-resistant sibling cleanup (1.25s unwind delay):
    #    8s-old WS quote MUST proceed at ~1.05s (hard deadline) while stalled sibling is retired to
    #    MarketSnapshotProvider and its late structural error surfaces on the next boundary.
    t0_wall = 1_700_000_700_000
    t0_mono = _time.monotonic()
    monkeypatch.setattr(
        pb_mod,
        "utc_ms",
        lambda: t0_wall + int((_time.monotonic() - t0_mono) * 1000),
    )
    unwound = asyncio.Event()
    provider = market_snapshot.MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=None,
    )
    bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot.exchange = "hyperliquid"
    bot.market_snapshot_provider = provider
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
    bot.positions = {
        sym_a: {"long": {"size": 1.0, "price": 50_000.0}, "short": {"size": 0.0, "price": 0.0}},
        sym_b: {"long": {"size": 1.0, "price": 2_000.0}, "short": {"size": 0.0, "price": 0.0}},
    }
    bot.open_orders = {}
    bot._emit_live_event = lambda *a, **kw: False
    bot._risk_input_structured_console_available = lambda: False

    async def _orch_with_slow_cancel(group, **_kw):
        if len(group) > 1:
            err = market_snapshot.MarketSnapshotUnavailable("cohort partial")
            err.partial_snapshots = {
                sym_a: market_snapshot.MarketSnapshot(
                    symbol=sym_a,
                    bid=50_000.0,
                    ask=50_000.0,
                    last=50_000.0,
                    fetched_ms=t0_wall - 8_000,
                    source="live_ws_candle_fallback",
                )
            }
            raise err
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cleanup_end = _time.monotonic() + 1.25
            while True:
                rem = cleanup_end - _time.monotonic()
                if rem <= 0.0:
                    break
                try:
                    await asyncio.sleep(rem)
                except asyncio.CancelledError:
                    continue
            unwound.set()
            raise RuntimeError("late retired transport defect")
        return {}

    bot._get_orchestrator_market_snapshots = _orch_with_slow_cancel
    seen = []

    class _Reached(Exception):
        pass

    def _capture(syms, snaps):
        seen.extend(syms)
        assert sym_a in snaps and snaps[sym_a].is_fresh(pb_mod.utc_ms(), 10_000)
        raise _Reached()

    bot._record_market_snapshot_surface = _capture
    started = _time.monotonic()
    with pytest.raises(_Reached):
        await bot.calc_protective_panic_ideal_orders_orchestrator(
            target_psides_by_symbol={sym_a: {"long"}, sym_b: {"long"}}
        )
    elapsed = _time.monotonic() - started
    assert elapsed < 1.5, f"protective panic waited {elapsed:.2f}s for cancellation-resistant cleanup"
    assert seen == [sym_a]
    assert len(provider.pending_tasks()) == 1
    await asyncio.wait_for(unwound.wait(), timeout=2.5)
    await asyncio.sleep(0.02)
    with pytest.raises(RuntimeError, match="late retired transport defect"):
        provider.raise_pending_failure()


@pytest.mark.asyncio
async def test_r23_priority_hard_deadline_min_cost_retirement_and_retired_cancel_once(
    monkeypatch,
):
    """R23 regressions: priority branch in partition_market_quotes enforces hard outer deadline + retirement; update_effective_min_cost wires provider retirement; two retired probes report independent late failures without double-cancelling each other."""
    import time as _time
    from ccxt.base.errors import RateLimitExceeded
    import live.market_data as market_data
    import live.market_snapshot as market_snapshot
    import passivbot as pb_mod

    sym_a = "BTC/USDT:USDT"
    sym_b = "ETH/USDT:USDT"
    sym_c = "SOL/USDT:USDT"

    # 1. Priority branch hard deadline + independent retired sibling error reporting (cancel-once):
    #    sym_a has a fresh quote (400ms TTL=1000ms -> priority deadline 500ms); sym_b and sym_c are
    #    both priority symbols with cancellation-resistant cleanups. Once retired, sym_b raises
    #    ValueError while sym_c is still unwinding and later raises RateLimitExceeded(42s).
    #    sym_b's abort MUST NOT double-cancel sym_c; BOTH failures must reach provider._pending_failures.
    t0_wall = 1_700_000_800_000
    t0_mono = _time.monotonic()
    monkeypatch.setattr(
        market_data,
        "_utc_ms",
        lambda: t0_wall + int((_time.monotonic() - t0_mono) * 1000),
    )
    release_b = asyncio.Event()
    release_c = asyncio.Event()
    c_double_cancelled = False
    provider = market_snapshot.MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=None,
    )

    async def _read_priority_stalled(group):
        nonlocal c_double_cancelled
        if len(group) > 1:
            err = market_snapshot.MarketSnapshotUnavailable("cohort partial")
            err.partial_snapshots = {
                sym_a: market_snapshot.MarketSnapshot(
                    symbol=sym_a,
                    bid=50_000.0,
                    ask=50_000.0,
                    last=50_000.0,
                    fetched_ms=t0_wall - 200,
                    source="live_ws_candle_fallback",
                )
            }
            raise err
        sym = group[0]
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            if sym == sym_b:
                while not release_b.is_set():
                    try:
                        await release_b.wait()
                    except asyncio.CancelledError:
                        continue
                raise ValueError("retired structural B")
            try:
                await release_c.wait()
            except asyncio.CancelledError:
                c_double_cancelled = True
                raise
            rl = RateLimitExceeded("rate limited 42s")
            rl.retry_after_seconds = 42.0
            raise rl
        return {}

    started = _time.monotonic()
    snaps = await market_data.partition_market_quotes(
        [sym_a, sym_b, sym_c],
        _read_priority_stalled,
        max_age_ms=1_000,
        priority_symbols={sym_a, sym_b, sym_c},
        partial_value=lambda s: s,
        on_retired_task=provider._register_retired_connector_task,
    )
    elapsed = _time.monotonic() - started
    assert elapsed < 0.85, f"priority branch waited {elapsed:.2f}s past 0.5s hard deadline"
    assert sym_a in snaps and sym_b not in snaps and sym_c not in snaps
    assert len(provider.pending_tasks()) == 2

    # Release sym_b first (ValueError), give event loop a tick, then release sym_c (RateLimitExceeded 42s).
    release_b.set()
    await asyncio.sleep(0.03)
    release_c.set()
    await asyncio.sleep(0.05)
    assert not c_double_cancelled, "retired sym_b must not double-cancel already-cancelling sym_c"
    with pytest.raises(ExceptionGroup) as eg:
        provider.raise_pending_failure()
    exc_types = {type(e) for e in eg.value.exceptions}
    assert ValueError in exc_types and RateLimitExceeded in exc_types
    rl_exc = next(e for e in eg.value.exceptions if isinstance(e, RateLimitExceeded))
    assert getattr(rl_exc, "retry_after_seconds", None) == 42.0

    # 2. update_effective_min_cost wires provider._register_retired_connector_task so a late
    #    RateLimitExceeded(42s) from a retired probe reaches provider.raise_pending_failure().
    provider_mc = market_snapshot.MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=None,
    )
    bot_mc = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
    bot_mc.exchange = "hyperliquid"
    bot_mc.market_snapshot_provider = provider_mc
    bot_mc._live_market_snapshot_max_age_ms = lambda: 400
    bot_mc.active_symbols = [sym_a, sym_b]
    bot_mc.effective_min_cost = {}
    bot_mc.min_costs = {sym_a: 5.0, sym_b: 5.0}
    bot_mc.min_qtys = {sym_a: 0.001, sym_b: 0.001}
    bot_mc.qty_steps = {sym_a: 0.001, sym_b: 0.001}
    bot_mc.c_mults = {sym_a: 1.0, sym_b: 1.0}
    release_mc = asyncio.Event()

    async def _get_live_last_prices_mc(group, **_kw):
        if len(group) > 1:
            err = market_snapshot.MarketSnapshotUnavailable("partial min cost")
            err.partial_snapshots = {
                sym_a: market_snapshot.MarketSnapshot(
                    symbol=sym_a,
                    bid=50_000.0,
                    ask=50_000.0,
                    last=50_000.0,
                    fetched_ms=market_data._utc_ms(),
                    source="fetch_tickers",
                )
            }
            raise err
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            while not release_mc.is_set():
                try:
                    await release_mc.wait()
                except asyncio.CancelledError:
                    continue
            rl = RateLimitExceeded("min-cost late 42s")
            rl.retry_after_seconds = 42.0
            raise rl
        return {}

    bot_mc.get_symbols_approved_or_has_pos = lambda: [sym_a, sym_b]
    bot_mc._get_live_last_prices = _get_live_last_prices_mc
    try:
        await bot_mc.update_effective_min_cost()
        assert sym_a in bot_mc.effective_min_cost
        assert len(provider_mc.pending_tasks()) == 1
    finally:
        release_mc.set()
    await asyncio.sleep(0.05)
    with pytest.raises(RateLimitExceeded) as mc_rl:
        provider_mc.raise_pending_failure()
    assert getattr(mc_rl.value, "retry_after_seconds", None) == 42.0


@pytest.mark.asyncio
async def test_r24_single_cancel_path_and_concurrent_backoff_aggregation():
    """R24 regressions: no per-probe inner timer can double-cancel an already-aborted/retired sibling past its original deadline, and both partition loops aggregate a sibling's 42s backoff over an earlier 1s backoff."""
    from ccxt.base.errors import RateLimitExceeded
    import live.market_data as market_data
    import live.market_snapshot as market_snapshot
    import passivbot as pb_mod

    sym_a = "BTC/USDT:USDT"
    sym_b = "ETH/USDT:USDT"

    # 1. Single cancellation path (no inner timer double-cancellation) across both partition_market_quotes
    #    and protective panic: sibling A raises 1s RateLimitExceeded immediately, cancelling sibling B;
    #    B unwinds for 0.35s (PAST the 0.2s partition deadline!) and raises 42s RateLimitExceeded.
    #    B MUST receive only ONE cancellation and its 42s backoff MUST reach provider.raise_pending_failure().
    for mode in ("partition", "protective"):
        provider = market_snapshot.MarketSnapshotProvider(
            exchange_name="hyperliquid",
            fetch_tickers=None,
        )
        b_double_cancelled = False
        b_done = asyncio.Event()

        async def _read_abort_then_late_42s(group, **_kw):
            nonlocal b_double_cancelled
            if len(group) > 1:
                raise market_snapshot.MarketSnapshotUnavailable("cohort failed")
            if group[0] == sym_a:
                await asyncio.sleep(0.02)
                rl1 = RateLimitExceeded("early 1s")
                rl1.retry_after_seconds = 1.0
                raise rl1
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                try:
                    await asyncio.sleep(0.35)  # outlives the 0.2s partition deadline!
                except asyncio.CancelledError:
                    b_double_cancelled = True
                    raise
                b_done.set()
                rl42 = RateLimitExceeded("late 42s")
                rl42.retry_after_seconds = 42.0
                raise rl42
            return {}

        if mode == "partition":
            with pytest.raises(RateLimitExceeded) as exc_info:
                await market_data.partition_market_quotes(
                    [sym_a, sym_b],
                    _read_abort_then_late_42s,
                    max_age_ms=400,  # 0.2s deadline
                    on_retired_task=provider._register_retired_connector_task,
                )
            assert getattr(exc_info.value, "retry_after_seconds", None) == 1.0
        else:
            bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
            bot.exchange = "hyperliquid"
            bot.market_snapshot_provider = provider
            bot._live_market_snapshot_max_age_ms = lambda: 600
            bot._live_market_snapshot_fetch_max_age_ms = lambda: 200  # 0.2s deadline
            bot.positions = {
                sym_a: {"long": {"size": 1.0, "price": 50_000.0}, "short": {"size": 0.0, "price": 0.0}},
                sym_b: {"long": {"size": 1.0, "price": 2_000.0}, "short": {"size": 0.0, "price": 0.0}},
            }
            bot.open_orders = {}
            bot._get_orchestrator_market_snapshots = _read_abort_then_late_42s
            with pytest.raises(RateLimitExceeded) as exc_info:
                await bot.calc_protective_panic_ideal_orders_orchestrator(
                    target_psides_by_symbol={sym_a: {"long"}, sym_b: {"long"}}
                )
            assert getattr(exc_info.value, "retry_after_seconds", None) == 1.0

        await asyncio.wait_for(b_done.wait(), timeout=1.5)
        await asyncio.sleep(0.02)
        assert not b_double_cancelled, f"{mode}: per-probe timer double-cancelled retired sibling"
        with pytest.raises(RateLimitExceeded) as late_exc:
            provider.raise_pending_failure()
        assert getattr(late_exc.value, "retry_after_seconds", None) == 42.0

    # 2. Fast-completing sibling backoff aggregation (10ms cleanup) across BOTH partition_market_quotes
    #    and protective panic: sibling A raises 1s RateLimitExceeded, sibling B raises 42s RateLimitExceeded
    #    10ms into cancellation cleanup -> caller MUST receive the dominant 42s backoff!
    for mode in ("partition", "protective"):
        provider2 = market_snapshot.MarketSnapshotProvider(
            exchange_name="hyperliquid",
            fetch_tickers=None,
        )

        async def _read_1s_and_10ms_42s(group, **_kw):
            if len(group) > 1:
                raise market_snapshot.MarketSnapshotUnavailable("cohort failed")
            if group[0] == sym_a:
                await asyncio.sleep(0.01)
                rl1 = RateLimitExceeded("early 1s")
                rl1.retry_after_seconds = 1.0
                raise rl1
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                await asyncio.sleep(0.01)
                rl42 = RateLimitExceeded("dominant 42s")
                rl42.retry_after_seconds = 42.0
                raise rl42
            return {}

        if mode == "partition":
            with pytest.raises(RateLimitExceeded) as agg_exc:
                await market_data.partition_market_quotes(
                    [sym_a, sym_b],
                    _read_1s_and_10ms_42s,
                    max_age_ms=10_000,
                    on_retired_task=provider2._register_retired_connector_task,
                )
            assert getattr(agg_exc.value, "retry_after_seconds", None) == 42.0
        else:
            bot2 = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
            bot2.exchange = "hyperliquid"
            bot2.market_snapshot_provider = provider2
            bot2._live_market_snapshot_max_age_ms = lambda: 10_000
            bot2._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
            bot2.positions = {
                sym_a: {"long": {"size": 1.0, "price": 50_000.0}, "short": {"size": 0.0, "price": 0.0}},
                sym_b: {"long": {"size": 1.0, "price": 2_000.0}, "short": {"size": 0.0, "price": 0.0}},
            }
            bot2.open_orders = {}
            bot2._get_orchestrator_market_snapshots = _read_1s_and_10ms_42s
            with pytest.raises(RateLimitExceeded) as agg_exc:
                await bot2.calc_protective_panic_ideal_orders_orchestrator(
                    target_psides_by_symbol={sym_a: {"long"}, sym_b: {"long"}}
                )
            assert getattr(agg_exc.value, "retry_after_seconds", None) == 42.0


@pytest.mark.asyncio
async def test_r25_optional_cutoff_during_priority_and_caller_cancel_during_abort_drain(
    monkeypatch,
):
    """R25 regressions: optional cutoff fires while priority probes are still active (preventing late flat backoff from aborting held recovery), and caller cancellation during abort drain transfers both completed and unfinished sibling failures to the provider."""
    import time as _time
    from ccxt.base.errors import RateLimitExceeded
    import live.market_data as market_data
    import live.market_snapshot as market_snapshot
    import passivbot as pb_mod

    sym_held1 = "BTC/USDT:USDT"
    sym_held2 = "SOL/USDT:USDT"
    sym_flat = "ETH/USDT:USDT"

    # 1. Optional cutoff fires at 120ms while priority probe sym_held2 is still running (recovers at 350ms):
    #    sym_flat would have raised a 42s backoff at 230ms if not cancelled at 120ms; sym_held2 MUST recover!
    t0_wall = 1_700_000_900_000
    t0_mono = _time.monotonic()
    monkeypatch.setattr(
        market_data,
        "_utc_ms",
        lambda: t0_wall + int((_time.monotonic() - t0_mono) * 1000),
    )
    flat_cancelled_at = None
    provider1 = market_snapshot.MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=None,
    )

    async def _read_optional_cutoff(group):
        nonlocal flat_cancelled_at
        if len(group) > 1:
            err = market_snapshot.MarketSnapshotUnavailable("partial")
            err.partial_snapshots = {
                sym_held1: market_snapshot.MarketSnapshot(
                    symbol=sym_held1,
                    bid=50_000.0,
                    ask=50_000.0,
                    last=50_000.0,
                    fetched_ms=t0_wall - 760,  # 240ms remaining -> 120ms optional cutoff
                    source="live_ws_candle_fallback",
                )
            }
            raise err
        sym = group[0]
        if sym == sym_held2:
            await asyncio.sleep(0.35)
            return {
                sym_held2: market_snapshot.MarketSnapshot(
                    symbol=sym_held2,
                    bid=150.0,
                    ask=150.2,
                    last=150.1,
                    fetched_ms=market_data._utc_ms(),
                    source="fetch_tickers_symbols",
                )
            }
        try:
            await asyncio.sleep(0.23)
            rl = RateLimitExceeded("late flat 42s")
            rl.retry_after_seconds = 42.0
            raise rl
        except asyncio.CancelledError:
            flat_cancelled_at = _time.monotonic() - t0_mono
            raise

    snaps = await market_data.partition_market_quotes(
        [sym_held1, sym_held2, sym_flat],
        _read_optional_cutoff,
        max_age_ms=1_000,
        priority_symbols={sym_held1, sym_held2},
        partial_value=lambda s: s,
        on_retired_task=provider1._register_retired_connector_task,
    )
    assert sym_held2 in snaps and snaps[sym_held2].bid == 150.0
    assert flat_cancelled_at is not None and flat_cancelled_at < 0.21

    # 2. Caller cancelled during the 50ms abort drain (after sibling A raised 1s backoff and sibling B
    #    finished 15ms into cleanup with 42s backoff): BOTH partition_market_quotes and protective panic
    #    MUST transfer ownership of completed + unfinished tasks to provider so 42s backoff is preserved!
    for mode in ("partition", "protective"):
        provider2 = market_snapshot.MarketSnapshotProvider(
            exchange_name="hyperliquid",
            fetch_tickers=None,
        )
        abort_started = asyncio.Event()
        b_finished = asyncio.Event()

        async def _read_cancel_during_drain(group, **_kw):
            if len(group) > 1:
                raise market_snapshot.MarketSnapshotUnavailable("cohort failed")
            if group[0] == sym_held1:
                await asyncio.sleep(0.01)
                abort_started.set()
                rl1 = RateLimitExceeded("early 1s")
                rl1.retry_after_seconds = 1.0
                raise rl1
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                await asyncio.sleep(0.015)
                b_finished.set()
                rl42 = RateLimitExceeded("completed 42s during drain")
                rl42.retry_after_seconds = 42.0
                raise rl42
            return {}

        if mode == "partition":
            caller = asyncio.create_task(
                market_data.partition_market_quotes(
                    [sym_held1, sym_held2],
                    _read_cancel_during_drain,
                    max_age_ms=10_000,
                    on_retired_task=provider2._register_retired_connector_task,
                )
            )
        else:
            bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
            bot.exchange = "hyperliquid"
            bot.market_snapshot_provider = provider2
            bot._live_market_snapshot_max_age_ms = lambda: 10_000
            bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
            bot.positions = {
                sym_held1: {"long": {"size": 1.0, "price": 50_000.0}, "short": {"size": 0.0, "price": 0.0}},
                sym_held2: {"long": {"size": 1.0, "price": 150.0}, "short": {"size": 0.0, "price": 0.0}},
            }
            bot.open_orders = {}
            bot._get_orchestrator_market_snapshots = _read_cancel_during_drain
            caller = asyncio.create_task(
                bot.calc_protective_panic_ideal_orders_orchestrator(
                    target_psides_by_symbol={sym_held1: {"long"}, sym_held2: {"long"}}
                )
            )

        await asyncio.wait_for(abort_started.wait(), timeout=1.0)
        await asyncio.sleep(0.005)  # inside the 50ms abort drain before B finishes at 15ms
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        await asyncio.wait_for(b_finished.wait(), timeout=1.0)
        await asyncio.sleep(0.02)
        with pytest.raises(RateLimitExceeded) as preserved:
            provider2.raise_pending_failure()
        assert getattr(preserved.value, "retry_after_seconds", None) == 42.0


@pytest.mark.asyncio
async def test_r26_post_drain_yield_cancel_and_immediate_optional_retirement(monkeypatch):
    """R26 regressions: parent cancellation at the post-drain asyncio.sleep(0) yield still transfers completed 42s backoff to provider in both paths, and expired optional probes retire immediately without a 50ms stall or aborting a ready held quote."""
    import time as _time
    from ccxt.base.errors import RateLimitExceeded
    import live.market_data as market_data
    import live.market_snapshot as market_snapshot
    import passivbot as pb_mod

    sym_held = "BTC/USDT:USDT"
    sym_flat = "ETH/USDT:USDT"

    # 1. Parent cancellation specifically at the post-drain `await asyncio.sleep(0)` yield:
    #    both partition_market_quotes and protective panic MUST transfer completed 42s backoff
    #    to provider._pending_failures before propagating CancelledError.
    for mode in ("partition", "protective"):
        provider = market_snapshot.MarketSnapshotProvider(
            exchange_name="hyperliquid",
            fetch_tickers=None,
        )
        orig_sleep = asyncio.sleep
        cancel_target: list[asyncio.Task] = []

        async def _read_completed_42s(group, **_kw):
            if len(group) > 1:
                raise market_snapshot.MarketSnapshotUnavailable("cohort failed")
            if group[0] == sym_held:
                await orig_sleep(0.01)
                rl1 = RateLimitExceeded("early 1s")
                rl1.retry_after_seconds = 1.0
                raise rl1
            try:
                await orig_sleep(5.0)
            except asyncio.CancelledError:
                await orig_sleep(0.005)
                rl42 = RateLimitExceeded("completed 42s before yield")
                rl42.retry_after_seconds = 42.0
                raise rl42
            return {}

        async def _cancelling_sleep(delay, *args, **kwargs):
            if delay == 0 and cancel_target and asyncio.current_task() is cancel_target[0]:
                cancel_target[0].cancel()
            return await orig_sleep(delay, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(asyncio, "sleep", _cancelling_sleep)
            if mode == "partition":
                caller = asyncio.create_task(
                    market_data.partition_market_quotes(
                        [sym_held, sym_flat],
                        _read_completed_42s,
                        max_age_ms=10_000,
                        on_retired_task=provider._register_retired_connector_task,
                    )
                )
            else:
                bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
                bot.exchange = "hyperliquid"
                bot.market_snapshot_provider = provider
                bot._live_market_snapshot_max_age_ms = lambda: 10_000
                bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
                bot.positions = {
                    sym_held: {"long": {"size": 1.0, "price": 50_000.0}, "short": {"size": 0.0, "price": 0.0}},
                    sym_flat: {"long": {"size": 1.0, "price": 2_000.0}, "short": {"size": 0.0, "price": 0.0}},
                }
                bot.open_orders = {}
                bot._get_orchestrator_market_snapshots = _read_completed_42s
                caller = asyncio.create_task(
                    bot.calc_protective_panic_ideal_orders_orchestrator(
                        target_psides_by_symbol={sym_held: {"long"}, sym_flat: {"long"}}
                    )
                )
            cancel_target.append(caller)
            with pytest.raises(asyncio.CancelledError):
                await caller
        with pytest.raises(RateLimitExceeded) as preserved:
            provider.raise_pending_failure()
        assert getattr(preserved.value, "retry_after_seconds", None) == 42.0

    # 2. Ready held quote with 65ms remaining TTL + only flat probe pending (cutoff ~32.5ms):
    #    (a) Cancellation-resistant flat cleanup must NOT add a 50ms stall that expires the held quote.
    #    (b) Flat probe raising 42s backoff on cutoff cancellation must NOT abort the ready held quote
    #        (instead retiring to provider so provider surfaces 42s on the next boundary).
    for flat_behavior in ("slow_cleanup", "backoff_on_cancel"):
        t0_wall = 1_700_001_000_000
        t0_mono = _time.monotonic()
        monkeypatch.setattr(
            market_data,
            "_utc_ms",
            lambda _w=t0_wall, _m=t0_mono: _w + int((_time.monotonic() - _m) * 1000),
        )
        provider_opt = market_snapshot.MarketSnapshotProvider(
            exchange_name="hyperliquid",
            fetch_tickers=None,
        )
        release_flat = asyncio.Event()

        async def _read_opt_expiry(group, _beh=flat_behavior, _rel=release_flat, _w=t0_wall):
            if len(group) > 1:
                err = market_snapshot.MarketSnapshotUnavailable("flat missing")
                err.partial_snapshots = {
                    sym_held: market_snapshot.MarketSnapshot(
                        symbol=sym_held,
                        bid=50_000.0,
                        ask=50_000.0,
                        last=50_000.0,
                        fetched_ms=_w - 9_935,  # 65ms remaining on 10s TTL -> ~32.5ms cutoff
                        source="live_ws_candle_fallback",
                    )
                }
                raise err
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                if _beh == "slow_cleanup":
                    while not _rel.is_set():
                        try:
                            await _rel.wait()
                        except asyncio.CancelledError:
                            continue
                    raise
                rl42 = RateLimitExceeded("flat cutoff 42s")
                rl42.retry_after_seconds = 42.0
                raise rl42
            return {}

        started = _time.monotonic()
        try:
            snaps = await market_data.partition_market_quotes(
                [sym_held, sym_flat],
                _read_opt_expiry,
                max_age_ms=10_000,
                priority_symbols={sym_held},
                partial_value=lambda s: s,
                on_retired_task=provider_opt._register_retired_connector_task,
            )
            elapsed = _time.monotonic() - started
            assert elapsed < 0.055, f"{flat_behavior}: waited {elapsed:.3f}s past 32.5ms optional cutoff"
            assert sym_held in snaps and sym_flat not in snaps
        finally:
            release_flat.set()
        if flat_behavior == "backoff_on_cancel":
            await asyncio.sleep(0.02)
            with pytest.raises(RateLimitExceeded) as opt_rl:
                provider_opt.raise_pending_failure()
            assert getattr(opt_rl.value, "retry_after_seconds", None) == 42.0


@pytest.mark.asyncio
async def test_r27_protective_immediate_deadline_retirement_and_post_slot_deadline_recheck(
    monkeypatch,
):
    """R27 regressions: protective panic retires overdue siblings immediately at cutoff (no 50ms stall expiring a 65ms-remaining held quote or aborting via cutoff-triggered backoff), and queued flat probes recheck their current deadline after acquiring the concurrency semaphore."""
    import time as _time
    from ccxt.base.errors import RateLimitExceeded
    import live.market_data as market_data
    import live.market_snapshot as market_snapshot
    import passivbot as pb_mod

    sym_held = "BTC/USDT:USDT"
    sym_other = "ETH/USDT:USDT"

    # 1. Protective panic with 65ms-remaining held quote (~32.5ms cutoff):
    #    (a) Cancellation-resistant sibling cleanup must NOT add a 50ms stall expiring the held quote.
    #    (b) Sibling raising 42s backoff during cutoff cancellation must NOT abort the ready panic close
    #        (instead retiring to provider so provider surfaces 42s on the next boundary).
    for sib_mode in ("slow_cleanup", "backoff_on_cancel"):
        t0_wall = 1_700_001_100_000
        t0_mono = _time.monotonic()
        monkeypatch.setattr(
            pb_mod,
            "utc_ms",
            lambda _w=t0_wall, _m=t0_mono: _w + int((_time.monotonic() - _m) * 1000),
        )
        provider = market_snapshot.MarketSnapshotProvider(
            exchange_name="hyperliquid",
            fetch_tickers=None,
        )
        release_sib = asyncio.Event()
        bot = pb_mod.Passivbot.__new__(pb_mod.Passivbot)
        bot.exchange = "hyperliquid"
        bot.market_snapshot_provider = provider
        bot._live_market_snapshot_max_age_ms = lambda: 10_000
        bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
        bot.positions = {
            sym_held: {"long": {"size": 1.0, "price": 50_000.0}, "short": {"size": 0.0, "price": 0.0}},
            sym_other: {"long": {"size": 1.0, "price": 2_000.0}, "short": {"size": 0.0, "price": 0.0}},
        }
        bot.open_orders = {}
        bot._emit_live_event = lambda *a, **kw: False
        bot._risk_input_structured_console_available = lambda: False

        async def _orch_65ms(group, _mode=sib_mode, _rel=release_sib, _w=t0_wall, **_kw):
            if len(group) > 1:
                err = market_snapshot.MarketSnapshotUnavailable("cohort partial")
                err.partial_snapshots = {
                    sym_held: market_snapshot.MarketSnapshot(
                        symbol=sym_held,
                        bid=50_000.0,
                        ask=50_000.0,
                        last=50_000.0,
                        fetched_ms=_w - 9_935,  # 65ms remaining -> ~32.5ms cutoff
                        source="live_ws_candle_fallback",
                    )
                }
                raise err
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                if _mode == "slow_cleanup":
                    while not _rel.is_set():
                        try:
                            await _rel.wait()
                        except asyncio.CancelledError:
                            continue
                    raise
                rl42 = RateLimitExceeded("protective cutoff 42s")
                rl42.retry_after_seconds = 42.0
                raise rl42
            return {}

        bot._get_orchestrator_market_snapshots = _orch_65ms
        seen = []

        class _Reached(Exception):
            pass

        def _capture(syms, snaps):
            seen.extend(syms)
            assert sym_held in snaps and snaps[sym_held].is_fresh(pb_mod.utc_ms(), 10_000)
            raise _Reached()

        bot._record_market_snapshot_surface = _capture
        started = _time.monotonic()
        try:
            with pytest.raises(_Reached):
                await bot.calc_protective_panic_ideal_orders_orchestrator(
                    target_psides_by_symbol={sym_held: {"long"}, sym_other: {"long"}}
                )
            elapsed = _time.monotonic() - started
            assert elapsed < 0.058, f"{sib_mode}: waited {elapsed:.3f}s past 32.5ms cutoff"
            assert seen == [sym_held]
        finally:
            release_sib.set()
        if sib_mode == "backoff_on_cancel":
            await asyncio.sleep(0.02)
            with pytest.raises(RateLimitExceeded) as p_rl:
                provider.raise_pending_failure()
            assert getattr(p_rl.value, "retry_after_seconds", None) == 42.0

    # 2. Queued 9th flat probe (semaphore=8) wakes up AFTER optional cutoff (32.5ms) when a slot
    #    releases at 35ms: MUST recheck current deadline inside `async with slots:` and skip calling read().
    t1_wall = 1_700_001_200_000
    t1_mono = _time.monotonic()
    monkeypatch.setattr(
        market_data,
        "_utc_ms",
        lambda: t1_wall + int((_time.monotonic() - t1_mono) * 1000),
    )
    flats = [f"FLAT{i}/USDT:USDT" for i in range(9)]
    started_reads: list[str] = []
    ninth_called = False
    provider_q = market_snapshot.MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=None,
    )

    async def _read_nine_flats(group):
        nonlocal ninth_called
        if len(group) > 1:
            err = market_snapshot.MarketSnapshotUnavailable("flats missing")
            err.partial_snapshots = {
                sym_held: market_snapshot.MarketSnapshot(
                    symbol=sym_held,
                    bid=50_000.0,
                    ask=50_000.0,
                    last=50_000.0,
                    fetched_ms=t1_wall - 9_935,  # 65ms remaining -> ~32.5ms cutoff
                    source="live_ws_candle_fallback",
                )
            }
            raise err
        sym = group[0]
        started_reads.append(sym)
        if len(started_reads) > 8:
            ninth_called = True
            rl42 = RateLimitExceeded("ninth flat after cutoff")
            rl42.retry_after_seconds = 42.0
            raise rl42
        if len(started_reads) == 1:
            # Release one slot right around cutoff (35ms) before exiting
            await asyncio.sleep(0.035)
            return {}
        await asyncio.sleep(5.0)
        return {}

    snaps_q = await market_data.partition_market_quotes(
        [sym_held, *flats],
        _read_nine_flats,
        max_age_ms=10_000,
        priority_symbols={sym_held},
        partial_value=lambda s: s,
        on_retired_task=provider_q._register_retired_connector_task,
    )
    assert sym_held in snaps_q
    assert not ninth_called, "9th queued flat probe must not start read() after optional cutoff"


@pytest.mark.asyncio
async def test_r28_retired_hyperliquid_probe_stops_second_stage_and_preserves_in_flight_backoff(
    monkeypatch,
):
    """Retired Hyperliquid probes must not dispatch fetch_tickers_for_symbols after allMids unwinds."""
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError, RateLimitExceeded
    from live import hsl_live, market_data
    from live.freshness import FreshnessLedger
    from live.market_snapshot import MarketSnapshot, MarketSnapshotUnavailable
    from passivbot import Passivbot
    from utils import utc_ms

    for mode in ("ordinary_empty", "protective_empty", "ordinary_inflight_backoff"):
        release_all_mids = asyncio.Event()
        all_mids_started = asyncio.Event()
        all_mids_calls = 0
        symbol_ticker_calls = 0

        async def _cca_fetch(url, **kwargs):
            nonlocal all_mids_calls
            all_mids_calls += 1
            all_mids_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release_all_mids.wait()
                if mode == "ordinary_inflight_backoff":
                    err = RateLimitExceeded("in-flight allMids rate limit")
                    err.retry_after_seconds = 42.0
                    raise err
                return {}

        async def _fetch_tickers_for_symbols(symbols):
            nonlocal symbol_ticker_calls
            symbol_ticker_calls += 1
            err = RateLimitExceeded("unexpected second stage backoff")
            err.retry_after_seconds = 42.0
            raise err

        async def _provider_bulk_fail():
            raise NetworkError("bulk unavailable")

        provider = MarketSnapshotProvider(
            exchange_name="hyperliquid",
            fetch_tickers=_provider_bulk_fail,
            supports_distinct_symbol_fallback=False,
        )
        now_ms = int(utc_ms())
        held_snap = MarketSnapshot(
            symbol="HELD/USDC:USDC",
            bid=100.0,
            ask=100.2,
            last=100.1,
            fetched_ms=now_ms,
            source="hyperliquid_all_mids",
        )
        ledger = FreshnessLedger()
        ledger.begin_epoch()
        for surface in ("positions", "open_orders"):
            ledger.stamp(surface, (), now_ms=now_ms)

        bot = SimpleNamespace(
            exchange="hyperliquid",
            cca=SimpleNamespace(fetch=_cca_fetch),
            _hl_info_url=lambda: "https://api.hyperliquid.xyz/info",
            symbol_ids={"HELD/USDC:USDC": "HELD", "STALLED/USDC:USDC": "STALLED"},
            symbol_ids_inv={"HELD": "HELD/USDC:USDC", "STALLED": "STALLED/USDC:USDC"},
            markets_dict={
                "HELD/USDC:USDC": {"info": {}},
                "STALLED/USDC:USDC": {"info": {}},
            },
            positions={"HELD/USDC:USDC": {"long": {"size": 2.0}}, "STALLED/USDC:USDC": {"long": {"size": 2.0}}},
            open_orders={},
            price_steps={"HELD/USDC:USDC": 0.1, "STALLED/USDC:USDC": 0.1},
            market_snapshot_provider=provider,
            _ensure_freshness_ledger=lambda: ledger,
            _live_market_snapshot_max_age_ms=lambda: 120,
            _live_market_snapshot_fetch_max_age_ms=lambda: 60,
            _log_symbols=lambda syms, limit=12: ",".join(list(syms)[:limit]),
            config_get=lambda *a: "fake_hl_r28",
            _to_executable_orders=lambda orders, prices: (orders, []),
            _finalize_reduce_only_orders=lambda orders, prices: orders,
            fetch_tickers_for_symbols=_fetch_tickers_for_symbols,
            _get_hl_dex_for_symbol=lambda s: "",
        )
        bot._get_live_market_snapshots = (
            lambda symbols, **kw: market_data.get_live_market_snapshots(bot, symbols, **kw)
        )
        bot._market_snapshot_signature = (
            lambda symbols, snapshots: market_data.market_snapshot_signature(bot, symbols, snapshots)
        )
        bot._record_market_snapshot_surface = (
            lambda symbols, snapshots: market_data.record_market_snapshot_surface(bot, symbols, snapshots)
        )
        bot._market_snapshot_signature_invalid = (
            lambda symbols: market_data.market_snapshot_signature_invalid(bot, symbols)
        )

        async def _orch_read(symbols, **kw):
            if len(symbols) > 1:
                raise MarketSnapshotUnavailable("cohort unavailable")
            if symbols == ["HELD/USDC:USDC"]:
                return {"HELD/USDC:USDC": held_snap}
            return await market_data.get_orchestrator_market_snapshots(bot, symbols, **kw)

        bot._get_orchestrator_market_snapshots = _orch_read

        if mode.startswith("ordinary"):
            ready = await market_data.partition_market_quotes(
                ["HELD/USDC:USDC", "STALLED/USDC:USDC"],
                read=lambda syms: _orch_read(syms, prefer_symbols=True),
                max_age_ms=120,
                priority_symbols=["HELD/USDC:USDC"],
                on_retired_task=provider._register_retired_connector_task,
            )
            assert "HELD/USDC:USDC" in ready
            assert "STALLED/USDC:USDC" not in ready
        else:
            monkeypatch.setattr(
                hsl_live,
                "policy",
                lambda *a: {"enabled": False, "panic_close_order_type": "limit"},
            )
            monkeypatch.setattr(Passivbot, "_monitor_record_price_ticks", lambda *a, **k: None)
            orders = await Passivbot.calc_protective_panic_ideal_orders_orchestrator(
                bot,
                target_psides_by_symbol={
                    "HELD/USDC:USDC": {"long"},
                    "STALLED/USDC:USDC": {"long"},
                },
            )
            assert orders.get("HELD/USDC:USDC")

        assert all_mids_started.is_set()
        release_all_mids.set()
        for _ in range(5):
            await asyncio.sleep(0.005)
        assert symbol_ticker_calls == 0, f"{mode}: retired probe must not dispatch fetch_tickers_for_symbols"
        assert all_mids_calls == 1, f"{mode}: retired probe must not dispatch a second allMids call"
        if mode == "ordinary_inflight_backoff":
            with pytest.raises(RateLimitExceeded) as exc_info:
                provider.raise_pending_failure()
            assert getattr(exc_info.value, "retry_after_seconds", None) == 42.0
        else:
            provider.raise_pending_failure()


@pytest.mark.asyncio
async def test_r28_ccxt_and_binance_fallback_recheck_batch_deadline_after_semaphore(monkeypatch):
    """Queued CCXT/Binance fallback children must not dispatch after batch_deadline_mono."""
    import time as time_mod
    from types import SimpleNamespace
    from ccxt.base.errors import RateLimitExceeded
    from exchanges.binance import BinanceBot
    from exchanges.ccxt_bot import CCXTBot

    syms = [f"SYM{i}/USDT:USDT" for i in range(5)]

    for adapter_kind in ("ccxt", "binance"):
        fake_now = [1000.0]
        monkeypatch.setattr(time_mod, "monotonic", lambda: fake_now[0])
        started: list[str] = []
        four_active = asyncio.Event()
        release_first = asyncio.Event()
        hold_others = asyncio.Event()

        async def _ccxt_fetch_ticker(sym: str):
            started.append(sym)
            if len(started) == 4:
                four_active.set()
            if sym == syms[0]:
                await release_first.wait()
                return {
                    "symbol": sym,
                    "bid": 100.0,
                    "ask": 100.2,
                    "last": 100.1,
                    "info": {"symbol": sym.split("/")[0] + "USDT"},
                }
            if sym == syms[4]:
                err = RateLimitExceeded("late 5th request backoff")
                err.retry_after_seconds = 42.0
                raise err
            await hold_others.wait()
            return {}

        async def _binance_bookticker(params: dict):
            mid = params["symbol"]
            sym = f"{mid[:-4]}/USDT:USDT"
            started.append(sym)
            if len(started) == 4:
                four_active.set()
            if sym == syms[0]:
                await release_first.wait()
                return {
                    "symbol": mid,
                    "bidPrice": "100.0",
                    "askPrice": "100.2",
                    "time": 1_700_000_000_000,
                }
            if sym == syms[4]:
                err = RateLimitExceeded("late 5th request backoff")
                err.retry_after_seconds = 42.0
                raise err
            await hold_others.wait()
            return {}

        markets_dict = {
            s: {"id": s.split("/")[0] + "USDT", "symbol": s, "active": True} for s in syms
        }
        symbol_ids = {s: s.split("/")[0] + "USDT" for s in syms}

        if adapter_kind == "ccxt":
            bot = CCXTBot.__new__(CCXTBot)
            bot.exchange = "bybit"
            bot.markets_dict = markets_dict
            bot.symbol_ids = symbol_ids
            bot.cca = SimpleNamespace(
                has={"fetchTicker": True},
                fetch_ticker=_ccxt_fetch_ticker,
            )
            call_coro = bot.fetch_fallback_tickers_for_symbols(syms, max_age_ms=100)
        else:
            bot = BinanceBot.__new__(BinanceBot)
            bot.exchange = "binance"
            bot.markets_dict = markets_dict
            bot.symbol_ids = symbol_ids
            bot.cca = SimpleNamespace(
                fapipublic_get_ticker_bookticker=_binance_bookticker,
            )
            call_coro = bot.fetch_fallback_tickers_for_symbols(syms, max_age_ms=100)

        task = asyncio.create_task(call_coro)
        await four_active.wait()
        # Advance controlled monotonic clock past the 33.33ms cutoff before slot 0 releases.
        fake_now[0] = 1000.035
        release_first.set()
        res = await task
        hold_others.set()
        assert syms[0] in res, f"{adapter_kind}: completed first ticker must be preserved"
        assert syms[4] not in started, f"{adapter_kind}: 5th queued request must not start after batch cutoff"
        assert len(started) == 4, f"{adapter_kind}: expected 4 requests, got {started}"
