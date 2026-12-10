import asyncio
import logging

import pytest

from market_snapshot import MarketSnapshotProvider
from live.market_snapshot import MarketSnapshotPayloadError, MarketSnapshotUnavailable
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
async def test_stateless_sequential_per_symbol_fallback_adapters_and_identity(monkeypatch):
    """Verify sequential per-symbol fallback on CCXT & Binance, native ID/last validation, immediate backoff stop, and WEEX/Lighter opt-out."""
    from types import SimpleNamespace
    import ccxt
    from ccxt.base.errors import NetworkError, NotSupported, RateLimitExceeded
    from exchanges.binance import BinanceBot
    from exchanges.ccxt_bot import CCXTBot
    from exchanges.lighter import LighterBot
    from exchanges.weex import WeexBot
    import exchanges.binance as binance_mod
    import utils as utils_mod

    assert WeexBot.fetch_fallback_tickers_for_symbols is None
    assert LighterBot.fetch_fallback_tickers_for_symbols is None

    # 1. Real CCXT Bybit parse_ticker: reject wrong known, wrong unknown, missing ID, missing native last; accept matching ID.
    ccxt_bybit = ccxt.bybit({"enableRateLimit": False})
    btc_m = {
        "id": "BTCUSDT", "symbol": "BTC/USDT:USDT", "base": "BTC", "quote": "USDT",
        "settle": "USDT", "linear": True, "swap": True, "contract": True, "active": True,
    }
    eth_m = {
        "id": "ETHUSDT", "symbol": "ETH/USDT:USDT", "base": "ETH", "quote": "USDT",
        "settle": "USDT", "linear": True, "swap": True, "contract": True, "active": True,
    }
    ccxt_bybit.markets = {"BTC/USDT:USDT": btc_m, "ETH/USDT:USDT": eth_m}
    ccxt_bybit.markets_by_id = {"BTCUSDT": [btc_m], "ETHUSDT": [eth_m]}
    rows = [
        {"symbol": "ETHUSDT", "bid1Price": "100", "ask1Price": "101", "lastPrice": "100.5"},
        {"symbol": "UNKNOWNUSDT", "bid1Price": "100", "ask1Price": "101", "lastPrice": "100.5"},
        {"bid1Price": "100", "ask1Price": "101", "lastPrice": "100.5"},
        {"symbol": "BTCUSDT", "bid1Price": "100", "ask1Price": "101"},
        {"symbol": "BTCUSDT", "bid1Price": "102", "ask1Price": "100", "lastPrice": "101"},
        {"symbol": "BTCUSDT", "bid1Price": "100", "ask1Price": "102", "lastPrice": "101"},
    ]
    idx = {"i": 0}

    async def _bybit_fetch(sym):
        row = rows[idx["i"]]
        idx["i"] += 1
        return ccxt_bybit.parse_ticker(row, btc_m)

    ccxt_bybit.fetch_ticker = _bybit_fetch
    bybit_bot = CCXTBot.__new__(CCXTBot)
    bybit_bot.exchange = "bybit"
    bybit_bot.markets_dict = {"BTC/USDT:USDT": btc_m, "ETH/USDT:USDT": eth_m}
    bybit_bot.cca = ccxt_bybit

    clock = {"t": 1_700_000_000_000}
    monkeypatch.setattr(utils_mod, "utc_ms", lambda: clock["t"])
    for _ in range(5):
        assert await bybit_bot.fetch_fallback_tickers_for_symbols(["BTC/USDT:USDT"]) == {}
    got_bybit = await bybit_bot.fetch_fallback_tickers_for_symbols(["BTC/USDT:USDT"])
    assert got_bybit["BTC/USDT:USDT"]["last"] == 101.0
    assert got_bybit["BTC/USDT:USDT"]["snapshot_received_ms"] == clock["t"]

    # 2. Immediate stop on first owner-directed backoff (0 subsequent symbols called)
    called_syms = []

    async def _rl_first(sym):
        called_syms.append(sym)
        err = RateLimitExceeded("429")
        err.retry_after_seconds = 30.0
        raise err

    stop_bot = CCXTBot.__new__(CCXTBot)
    stop_bot.exchange = "gateio"
    stop_bot.markets_dict = {f"S{i}/USDT:USDT": {"id": f"S{i}_USDT"} for i in range(5)}
    stop_bot.cca = SimpleNamespace(has={"fetchTicker": True}, fetch_ticker=_rl_first)
    with pytest.raises(RateLimitExceeded) as rl_exc:
        await stop_bot.fetch_fallback_tickers_for_symbols(list(stop_bot.markets_dict))
    assert called_syms == ["S0/USDT:USDT"]
    assert getattr(rl_exc.value, "retry_after_seconds", None) == 30.0

    # Unsupported fetchTicker raises NotSupported
    unsup_bot = CCXTBot.__new__(CCXTBot)
    unsup_bot.exchange = "hyperliquid"
    unsup_bot.markets_dict = {"BTC/USDT:USDT": {"id": "BTC"}}
    unsup_bot.cca = SimpleNamespace(has={"fetchTicker": "emulated"})
    with pytest.raises(NotSupported):
        await unsup_bot.fetch_fallback_tickers_for_symbols(["BTC/USDT:USDT"])

    # 3. Binance bookTicker sequential fallback: per-response timestamp, ID match, crossed rejection, backoff stop
    monkeypatch.setattr(binance_mod, "utc_ms", lambda: clock["t"])
    bn_calls = []

    async def _bn_book(params):
        bn_calls.append(params["symbol"])
        clock["t"] += 500
        if params["symbol"] == "BTCUSDT":
            return {"symbol": "BTCUSDT", "bidPrice": "100.0", "askPrice": "102.0"}
        if params["symbol"] == "ETHUSDT":
            return {"symbol": "WRONGUSDT", "bidPrice": "10.0", "askPrice": "11.0"}
        return {"symbol": "SOLUSDT", "bidPrice": "20.0", "askPrice": "19.0"}

    bn_bot = BinanceBot.__new__(BinanceBot)
    bn_bot.exchange = "binance"
    bn_bot.markets_dict = {
        "BTC/USDT:USDT": {"id": "BTCUSDT"},
        "ETH/USDT:USDT": {"id": "ETHUSDT"},
        "SOL/USDT:USDT": {"id": "SOLUSDT"},
    }
    bn_bot.symbol_ids = {"BTC/USDT:USDT": "BTCUSDT", "ETH/USDT:USDT": "ETHUSDT", "SOL/USDT:USDT": "SOLUSDT"}
    bn_bot.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=_bn_book)
    got_bn = await bn_bot.fetch_fallback_tickers_for_symbols(list(bn_bot.markets_dict))
    assert list(got_bn) == ["BTC/USDT:USDT"]
    assert got_bn["BTC/USDT:USDT"]["last"] == 101.0
    assert got_bn["BTC/USDT:USDT"]["snapshot_received_ms"] == 1_700_000_000_500

    # >20 symbols refused immediately
    bn_bot.markets_dict = {f"C{i}/USDT:USDT": {"id": f"C{i}USDT"} for i in range(21)}
    bn_bot.symbol_ids = {f"C{i}/USDT:USDT": f"C{i}USDT" for i in range(21)}
    with pytest.raises(MarketSnapshotUnavailable):
        await bn_bot.fetch_fallback_tickers_for_symbols(list(bn_bot.markets_dict))


@pytest.mark.asyncio
async def test_stateless_provider_wave_budget_backoff_not_supported_and_structured_events():
    """Verify provider fallback wave budget, sibling backoff stop, NotSupported scoping, missing-symbol batch fallback, and structured market.snapshot_fallback telemetry."""
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError, NotSupported, RateLimitExceeded
    from live.event_bus import EventTypes, LiveEvent, LiveEventPipeline, ReasonCodes, format_console_event
    from passivbot import Passivbot

    # 1. Sibling waiters sharing ONE failed primary bulk task serialize and abort immediately after first 429
    fb_calls = []

    async def _bulk_down():
        await asyncio.sleep(0.01)
        raise NetworkError("bulk down")

    async def _fb_rl(ss):
        fb_calls.append(tuple(ss))
        err = RateLimitExceeded("429")
        err.retry_after_seconds = 20.0
        raise err

    p_wave = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_bulk_down,
        fetch_fallback_tickers_for_symbols=_fb_rl,
    )
    outcomes = await asyncio.gather(
        *(p_wave.get_snapshots([f"S{i}/USDT:USDT"], max_age_ms=5_000) for i in range(8)),
        return_exceptions=True,
    )
    assert len(fb_calls) == 1
    assert all(isinstance(o, RateLimitExceeded) for o in outcomes)

    # 2. >20 sibling symbols sharing ONE failed primary bulk task are blocked by the 20-symbol wave budget
    fb24_calls = []
    blocked_events = []

    async def _fb24(ss):
        fb24_calls.append(tuple(ss))
        return {s: {"bid": 10.0, "ask": 10.2, "last": 10.1} for s in ss}

    p24 = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_bulk_down,
        fetch_fallback_tickers_for_symbols=_fb24,
        fallback_observer=lambda payload: blocked_events.append(payload),
    )
    res24 = await asyncio.gather(
        *(p24.get_snapshots([f"M{i}/USDT:USDT"], max_age_ms=5_000) for i in range(24)),
        return_exceptions=True,
    )
    assert len(fb24_calls) <= 20
    assert any(e["status"] == "skipped" and e["reason_code"] == "market_snapshot_fallback_blocked" for e in blocked_events)
    assert any(isinstance(r, MarketSnapshotUnavailable) for r in res24)

    # 3. NotSupported exempted on fallback ONLY (primary NotSupported still propagates)
    p_ns_fb = MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=lambda: (_ for _ in ()).throw(NetworkError("bulk fail")),
        fetch_fallback_tickers_for_symbols=lambda _s: (_ for _ in ()).throw(NotSupported("no single")),
    )
    with pytest.raises(MarketSnapshotUnavailable):
        await p_ns_fb.get_snapshots(["BTC/USDT:USDT"], max_age_ms=5_000)
    p_ns_fb.raise_pending_failure()

    p_ns_pri = MarketSnapshotProvider(
        exchange_name="gateio",
        fetch_tickers=lambda: (_ for _ in ()).throw(NotSupported("primary unsupported")),
    )
    with pytest.raises(NotSupported):
        await p_ns_pri.get_snapshots(["BTC/USDT:USDT"], max_age_ms=5_000)

    # 4. Structured market.snapshot_fallback events: shared reader counts once, partial bulk preserves streak,
    #    crossed primary quote does not recover, recovery emits once when affected symbol returns, and console throttles repeats.
    emitted: list[LiveEvent] = []

    def _emit_live_event(event_type, *, level="info", component="", tags=(), cycle_id=None, status=None, reason_code=None, data=None, **kw):
        ev = LiveEvent(
            event_type=event_type,
            level=level,
            component=component,
            tags=tuple(tags),
            cycle_id=cycle_id,
            status=status,
            reason_code=reason_code,
            data=dict(data or {}),
        )
        emitted.append(ev)
        return ev

    obs_bot = SimpleNamespace(
        exchange="bitget",
        _emit_live_event=_emit_live_event,
        _current_live_event_cycle_id="c1",
    )
    mode = {"b_state": "missing"}

    async def _bulk_ab():
        rows = {"A/USDT:USDT": {"bid": 10.0, "ask": 10.2, "last": 10.1}}
        if mode["b_state"] == "crossed":
            rows["B/USDT:USDT"] = {"bid": 22.0, "ask": 20.0, "last": 21.0}
        elif mode["b_state"] == "valid":
            rows["B/USDT:USDT"] = {"bid": 20.0, "ask": 20.2, "last": 20.1}
        return rows

    async def _fb_b(ss):
        await asyncio.sleep(0.01)
        return {s: {"bid": 20.0, "ask": 20.2, "last": 20.1} for s in ss}

    p_ev = MarketSnapshotProvider(
        exchange_name="bitget",
        fetch_tickers=_bulk_ab,
        fetch_tickers_for_symbols=lambda _s: (_ for _ in ()).throw(NetworkError("batch down")),
        fetch_fallback_tickers_for_symbols=_fb_b,
    )
    p_ev.set_fallback_observer(
        lambda payload: Passivbot._handle_market_snapshot_fallback_event(obs_bot, payload)
    )

    # 3 concurrent readers sharing one fallback count ONCE (consecutive_count == 1)
    r1, r2, r3 = await asyncio.gather(
        p_ev.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000, refresh=True),
        p_ev.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000, refresh=True),
        p_ev.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000, refresh=True),
    )
    assert r1["B/USDT:USDT"].last == r2["B/USDT:USDT"].last == r3["B/USDT:USDT"].last == 20.1
    assert len(emitted) == 1
    assert emitted[-1].event_type == EventTypes.MARKET_SNAPSHOT_FALLBACK
    assert emitted[-1].status == "degraded"
    assert emitted[-1].reason_code == ReasonCodes.MARKET_SNAPSHOT_FALLBACK_USED
    assert emitted[-1].data["consecutive_count"] == 1
    assert "[market] snapshot_fallback status=degraded" in format_console_event(emitted[-1])

    # Second read (after B's cache expires) with A from bulk and B still via fallback increments streak to 2 (NO bogus recovery!)
    p_ev._cache.pop("B/USDT:USDT", None)
    await p_ev.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert [e.status for e in emitted] == ["degraded", "degraded"]
    assert emitted[-1].data["consecutive_count"] == 2

    # Crossed primary quote for B does NOT emit recovery
    p_ev._cache.pop("B/USDT:USDT", None)
    mode["b_state"] = "crossed"
    await p_ev.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert [e.status for e in emitted] == ["degraded", "degraded", "degraded"]
    assert emitted[-1].data["consecutive_count"] == 3

    # Valid primary quote for B emits recovery ONCE with prior streak 3
    p_ev._cache.pop("B/USDT:USDT", None)
    mode["b_state"] = "valid"
    await p_ev.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000, refresh=True)
    assert [e.status for e in emitted] == ["degraded", "degraded", "degraded", "recovered"]
    assert emitted[-1].reason_code == ReasonCodes.MARKET_SNAPSHOT_FALLBACK_RECOVERED
    assert emitted[-1].data["consecutive_count"] == 3
    assert "[market] snapshot_fallback status=recovered" in format_console_event(emitted[-1])

    # Console throttle suppresses unchanged degraded repeats within 60s and projects recovered immediately
    pipe = LiveEventPipeline(start=False)
    route = pipe.routes[EventTypes.MARKET_SNAPSHOT_FALLBACK]
    base_ts = 1_700_000_000_000
    proj = [
        pipe._should_emit_throttled_sink(
            "console",
            LiveEvent(
                event_type=ev.event_type,
                level=ev.level,
                status=ev.status,
                reason_code=ev.reason_code,
                ts_ms=base_ts + i * 1_000,
                data=ev.data,
            ),
            route,
        )
        for i, ev in enumerate(emitted)
    ]
    assert proj == [True, False, False, True]

    # 5. Overlapping distinct sub-batches sharing ONE failed bulk request respect the 20-request cap (never 39)
    syms20 = [f"OV{i}/USDT:USDT" for i in range(20)]
    ov_wire_calls = 0

    async def _ov_fb(ss):
        nonlocal ov_wire_calls
        ov_wire_calls += len(ss)
        await asyncio.sleep(0.01)
        return {s: {"bid": 10.0, "ask": 10.2, "last": 10.1} for s in ss}

    p_ov = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_bulk_down,
        fetch_fallback_tickers_for_symbols=_ov_fb,
    )
    ov_res = await asyncio.gather(
        p_ov.get_snapshots(syms20, max_age_ms=5_000),
        p_ov.get_snapshots(syms20[1:], max_age_ms=5_000),
        return_exceptions=True,
    )
    assert ov_wire_calls <= 20
    assert any(isinstance(r, MarketSnapshotUnavailable) for r in ov_res)

    # 6. Two failed primary waves sharing ONE fallback task both record its 429 so Wave 2's queued sibling sends 0 calls
    wave_bulk_n = 0
    wave_fb_calls = []
    wave1_in_fb = asyncio.Event()
    wave1_release = asyncio.Event()

    async def _two_wave_bulk():
        nonlocal wave_bulk_n
        wave_bulk_n += 1
        await asyncio.sleep(0.01)
        raise NetworkError(f"bulk-{wave_bulk_n}")

    async def _two_wave_fb(ss):
        wave_fb_calls.append(tuple(ss))
        if ss == ["A/USDT:USDT"]:
            wave1_in_fb.set()
            await wave1_release.wait()
            err = RateLimitExceeded("429")
            err.retry_after_seconds = 30.0
            raise err
        return {s: {"bid": 10.0, "ask": 10.2, "last": 10.1} for s in ss}

    p_tw = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_two_wave_bulk,
        fetch_fallback_tickers_for_symbols=_two_wave_fb,
    )
    t_w1 = asyncio.create_task(p_tw.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000))
    await wave1_in_fb.wait()
    # Start Wave 2 with two readers: one shares ["A"] with Wave 1, one queues ["B"] behind _fallback_lock
    t_w2a = asyncio.create_task(p_tw.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000))
    t_w2b = asyncio.create_task(p_tw.get_snapshots(["B/USDT:USDT"], max_age_ms=5_000))
    await asyncio.sleep(0.03)
    wave1_release.set()
    tw_out = await asyncio.gather(t_w1, t_w2a, t_w2b, return_exceptions=True)
    assert wave_fb_calls == [("A/USDT:USDT",)]
    assert all(isinstance(o, RateLimitExceeded) for o in tw_out)

    # 7. Shared fallback with mixed reader freshness limits still reports fallback use when the longer-TTL reader accepts the quote
    from utils import utc_ms

    mixed_events = []

    async def _aged_fb(ss):
        await asyncio.sleep(0.01)
        aged_ts = int(utc_ms()) - 6_000
        return {s: {"bid": 10.0, "ask": 10.2, "last": 10.1, "snapshot_received_ms": aged_ts} for s in ss}

    p_mix = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_bulk_down,
        fetch_fallback_tickers_for_symbols=_aged_fb,
        fallback_observer=lambda payload: mixed_events.append(payload),
    )
    r_short, r_long = await asyncio.gather(
        p_mix.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000),
        p_mix.get_snapshots(["A/USDT:USDT"], max_age_ms=10_000),
        return_exceptions=True,
    )
    assert isinstance(r_short, MarketSnapshotUnavailable)
    assert isinstance(r_long, dict) and r_long["A/USDT:USDT"].last == 10.1
    assert len(mixed_events) == 1
    assert mixed_events[0]["status"] == "degraded"
    assert mixed_events[0]["consecutive_count"] == 1
    assert "A/USDT:USDT" in p_mix._fallback_active_symbols

    # 8. Three-wave inherited 429 marks EVERY participating wave so Wave 3's queued sibling sends 0 calls,
    #    and after 100 backoffs all internal wave/fallback maps retain 0 entries.
    tw3_n = 0
    tw3_fb_calls = []
    w1_hold = asyncio.Event()
    w1_go = asyncio.Event()

    async def _tw3_bulk():
        nonlocal tw3_n
        tw3_n += 1
        await asyncio.sleep(0.005)
        raise NetworkError(f"tw3-{tw3_n}")

    async def _tw3_fb(ss):
        tw3_fb_calls.append(tuple(ss))
        if ss == ["A/USDT:USDT"]:
            w1_hold.set()
            await w1_go.wait()
            err = RateLimitExceeded("429")
            err.retry_after_seconds = 30.0
            raise err
        return {s: {"bid": 10.0, "ask": 10.2, "last": 10.1} for s in ss}

    p_tw3 = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_tw3_bulk,
        fetch_fallback_tickers_for_symbols=_tw3_fb,
    )
    # Wave 1 holds lock on ["A"]; Wave 2 queues ["B"] behind lock (joins Wave 1 on ["A"] too);
    # Wave 3 joins ["B"] with Wave 2 and queues ["C"] behind lock!
    t1 = asyncio.create_task(p_tw3.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000))
    await w1_hold.wait()
    t2a = asyncio.create_task(p_tw3.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000))
    t2b = asyncio.create_task(p_tw3.get_snapshots(["B/USDT:USDT"], max_age_ms=5_000))
    await asyncio.sleep(0.02)
    t3b = asyncio.create_task(p_tw3.get_snapshots(["B/USDT:USDT"], max_age_ms=5_000))
    t3c = asyncio.create_task(p_tw3.get_snapshots(["C/USDT:USDT"], max_age_ms=5_000))
    await asyncio.sleep(0.02)
    w1_go.set()
    tw3_out = await asyncio.gather(t1, t2a, t2b, t3b, t3c, return_exceptions=True)
    assert tw3_fb_calls == [("A/USDT:USDT",)]
    assert all(isinstance(o, RateLimitExceeded) for o in tw3_out)

    # 100 backoffs retain 0 entries across all wave/fallback maps
    p_leak = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=lambda: (_ for _ in ()).throw(NetworkError("down")),
        fetch_fallback_tickers_for_symbols=lambda _s: (_ for _ in ()).throw(RateLimitExceeded("429")),
    )
    for i in range(100):
        with pytest.raises(RateLimitExceeded):
            await p_leak.get_snapshots([f"L{i}/USDT:USDT"], max_age_ms=5_000)
    assert len(p_leak._wave_readers) == 0
    assert len(p_leak._wave_backoffs) == 0
    assert len(p_leak._wave_requests) == 0
    assert len(p_leak._fallback_task_waves) == 0
    assert len(p_leak._fallback_reported_symbols) == 0
    assert len(p_leak._fallback_counted_tasks) == 0

    # 9. Mixed-TTL readers accepting different symbols from ONE shared fallback count ONCE
    diff_events = []

    async def _diff_age_fb(ss):
        await asyncio.sleep(0.01)
        now_t = int(utc_ms())
        return {
            "A/USDT:USDT": {"bid": 10.0, "ask": 10.2, "last": 10.1, "snapshot_received_ms": now_t - 1_000},
            "B/USDT:USDT": {"bid": 20.0, "ask": 20.2, "last": 20.1, "snapshot_received_ms": now_t - 6_000},
        }

    p_diff = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_bulk_down,
        fetch_fallback_tickers_for_symbols=_diff_age_fb,
        fallback_observer=lambda payload: diff_events.append(payload),
    )
    rd1, rd2 = await asyncio.gather(
        p_diff.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=5_000),
        p_diff.get_snapshots(["A/USDT:USDT", "B/USDT:USDT"], max_age_ms=10_000),
        return_exceptions=True,
    )
    assert isinstance(rd1, MarketSnapshotUnavailable)
    assert isinstance(rd2, dict) and rd2["B/USDT:USDT"].last == 20.1
    assert len(diff_events) == 1
    assert diff_events[0]["consecutive_count"] == 1
    assert {"A/USDT:USDT", "B/USDT:USDT"}.issubset(p_diff._fallback_active_symbols)

    # 10. KuCoin single-ticker fallback labels source as fetch_fallback_tickers_symbols (not kucoin_all_tickers)
    from exchanges.kucoin import KucoinBot

    kc = KucoinBot.__new__(KucoinBot)
    kc.exchange = "kucoin"
    kc.markets_dict = {"BTC/USDT:USDT": {"id": "XBTUSDTM"}}
    kc.cca = SimpleNamespace(
        has={"fetchTicker": True},
        fetch_ticker=lambda sym: asyncio.sleep(
            0,
            result={
                "symbol": sym,
                "bid": 100.0,
                "ask": 101.0,
                "last": 100.5,
                "info": {"symbol": "XBTUSDTM", "bestBidPrice": "100.0", "bestAskPrice": "101.0", "price": "100.5"},
            },
        ),
    )
    kc_out = await kc.fetch_fallback_tickers_for_symbols(["BTC/USDT:USDT"])
    assert kc_out["BTC/USDT:USDT"]["source"] == "fetch_fallback_tickers_symbols"

    # 11. Cancelled readers on the same wave still keep wave backoff alive for queued sibling fallback
    c_fb_calls = []
    c_hold = asyncio.Event()
    c_go = asyncio.Event()

    async def _c_fb(ss):
        c_fb_calls.append(tuple(ss))
        if ss == ["A/USDT:USDT"]:
            c_hold.set()
            await c_go.wait()
            raise RateLimitExceeded("429")
        return {s: {"bid": 10.0, "ask": 10.2, "last": 10.1} for s in ss}

    p_canc = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_bulk_down,
        fetch_fallback_tickers_for_symbols=_c_fb,
    )
    tc1 = asyncio.create_task(p_canc.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000))
    tc2 = asyncio.create_task(p_canc.get_snapshots(["B/USDT:USDT"], max_age_ms=5_000))
    await c_hold.wait()
    await asyncio.sleep(0.01)
    tc1.cancel()
    tc2.cancel()
    await asyncio.gather(tc1, tc2, return_exceptions=True)
    c_go.set()
    await asyncio.sleep(0.02)
    assert c_fb_calls == [("A/USDT:USDT",)]
    assert len(p_canc._wave_readers) == 0 and len(p_canc._wave_backoffs) == 0

    # 12. Wave joining an already-queued 20-symbol fallback charges its budget and blocks a 21st request
    j_calls = 0
    j_hold = asyncio.Event()
    j_go = asyncio.Event()

    async def _j_fb(ss):
        nonlocal j_calls
        j_calls += len(ss)
        if len(ss) == 20:
            j_hold.set()
            await j_go.wait()
        return {s: {"bid": 10.0, "ask": 10.2, "last": 10.1} for s in ss}

    p_join = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_tw3_bulk,
        fetch_fallback_tickers_for_symbols=_j_fb,
    )
    tj1 = asyncio.create_task(p_join.get_snapshots(syms20, max_age_ms=5_000))
    await j_hold.wait()
    # Wave 2 joins the 20-symbol fallback AND tries a 21st symbol in the same wave -> 21st blocked!
    tj2a = asyncio.create_task(p_join.get_snapshots(syms20, max_age_ms=5_000))
    tj2b = asyncio.create_task(p_join.get_snapshots(["EXTRA/USDT:USDT"], max_age_ms=5_000))
    await asyncio.sleep(0.02)
    j_go.set()
    j_out = await asyncio.gather(tj1, tj2a, tj2b, return_exceptions=True)
    assert j_calls == 20
    assert isinstance(j_out[2], MarketSnapshotUnavailable)

    # 13. Malformed / NotSupported primary responses release wave entries (0 retained)
    p_mal = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=lambda: asyncio.sleep(0, result="not-a-dict"),
    )
    with pytest.raises(MarketSnapshotPayloadError):
        await p_mal.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000)
    assert len(p_mal._wave_readers) == 0

    p_unsup = MarketSnapshotProvider(
        exchange_name="bitget",
        fetch_tickers=None,
        fetch_tickers_for_symbols=lambda _s: (_ for _ in ()).throw(NotSupported("unsupported")),
        ticker_strategy="symbols",
    )
    with pytest.raises(NotSupported):
        await p_unsup.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000)
    assert len(p_unsup._wave_readers) == 0

    # 14. Queued sibling [C] ahead of wave-linking [B] aborts immediately when [A] hits 429
    q_calls = []
    q_hold = asyncio.Event()
    q_go = asyncio.Event()

    async def _q_bulk():
        await asyncio.sleep(0.005)
        raise NetworkError("bulk down")

    async def _q_fb(ss):
        q_calls.append(tuple(ss))
        if ss == ["A/USDT:USDT"]:
            q_hold.set()
            await q_go.wait()
            err = RateLimitExceeded("429")
            err.retry_after_seconds = 30.0
            raise err
        return {s: {"bid": 10.0, "ask": 10.2, "last": 10.1} for s in ss}

    p_q = MarketSnapshotProvider(
        exchange_name="binance",
        fetch_tickers=_q_bulk,
        fetch_fallback_tickers_for_symbols=_q_fb,
    )
    tq_a = asyncio.create_task(p_q.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000))
    await q_hold.wait()
    # Wave 2 queues [C] ahead of [B]
    tq_c = asyncio.create_task(p_q.get_snapshots(["C/USDT:USDT"], max_age_ms=5_000))
    tq_b = asyncio.create_task(p_q.get_snapshots(["B/USDT:USDT"], max_age_ms=5_000))
    await asyncio.sleep(0.02)
    # Wave 3 joins [A] and [B]
    tq_3a = asyncio.create_task(p_q.get_snapshots(["A/USDT:USDT"], max_age_ms=5_000))
    tq_3b = asyncio.create_task(p_q.get_snapshots(["B/USDT:USDT"], max_age_ms=5_000))
    await asyncio.sleep(0.02)
    q_go.set()
    q_out = await asyncio.gather(tq_a, tq_c, tq_b, tq_3a, tq_3b, return_exceptions=True)
    assert q_calls == [("A/USDT:USDT",)]
    assert all(isinstance(o, RateLimitExceeded) and o.retry_after_seconds == 30.0 for o in q_out)
    assert len(p_q._wave_readers) == 0 and len(p_q._wave_backoffs) == 0
