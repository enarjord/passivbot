import asyncio
from types import SimpleNamespace

import pytest

from exchanges.binance import BinanceBot
from fill_events_manager import _build_fetcher_for_bot
from live import state_refresh


HELD = "BTC/USDT:USDT"
RESTING = "ETH/USDT:USDT"
ACTIVE = "SOL/USDT:USDT"
NEW = "XRP/USDT:USDT"
ACCOUNT = {"balance", "positions", "open_orders"}


def order(symbol, order_id, timestamp=1):
    return {
        "id": order_id,
        "symbol": symbol,
        "amount": 1.0,
        "timestamp": timestamp,
        "info": {"positionSide": "LONG"},
    }


def position(symbol):
    return {"symbol": symbol, "position_side": "long", "size": 1.0, "price": 100.0}


@pytest.fixture
def bot():
    bot = BinanceBot.__new__(BinanceBot)
    bot.exchange = "binance"
    bot.positions = {HELD: {"long": position(HELD), "short": {"size": 0.0}}}
    bot.open_orders = {RESTING: [order(RESTING, "resting")]}
    bot.active_symbols = [ACTIVE]
    bot.markets_dict = {symbol: {} for symbol in (HELD, RESTING, ACTIVE, NEW)}
    bot.cca = SimpleNamespace(symbols=list(bot.markets_dict))
    bot._record_live_margin_mode_from_payload = lambda _row: None
    bot._binance_open_orders_all_symbols_swept = True
    return bot


class Barrier:
    def __init__(self, names):
        self.started = {name: asyncio.Event() for name in names}

    async def arrive(self, name):
        self.started[name].set()
        await self.wait()

    async def wait(self):
        await asyncio.gather(*(event.wait() for event in self.started.values()))


async def test_binance_startup_finishes_positions_then_orders_then_fills(bot):
    bot._binance_open_orders_all_symbols_swept = False
    reached = []

    async def positions():
        await asyncio.sleep(0)
        reached.append("positions")
        return [], [position(NEW)]

    async def fetch_open_orders(symbol=None):
        if symbol is None:
            reached.append("sweep")
            return [order(ACTIVE, "active")]
        assert reached == ["positions"]
        return []

    async def fills(**_kwargs):
        reached.append("fills")
        assert await bot._await_staged_fill_symbols() == {NEW, ACTIVE}
        return True

    bot.capture_positions_snapshot = positions
    bot.cca.fetch_open_orders = fetch_open_orders
    bot.update_pnls = fills
    await bot.capture_authoritative_state_staged_snapshot({"positions", "open_orders", "fills"}, {})
    assert reached == ["positions", "sweep", "fills"]
    assert bot._binance_open_orders_all_symbols_swept


async def test_binance_seeded_account_reads_overlap_without_delta(bot):
    barrier = Barrier(ACCOUNT)
    calls = []

    async def balance():
        await barrier.arrive("balance")
        return [], {}, 100.0

    async def positions():
        await barrier.arrive("positions")
        return [], [position(HELD)]

    async def fetch_open_orders(symbol):
        calls.append(symbol)
        await barrier.arrive("open_orders")
        return []

    bot._capture_balance_staged_snapshot = balance
    bot.capture_positions_snapshot = positions
    bot.cca.fetch_open_orders = fetch_open_orders
    timings = {}
    snapshot = await asyncio.wait_for(
        bot.capture_authoritative_state_staged_snapshot(ACCOUNT, timings), timeout=3
    )
    assert sorted(calls) == sorted([HELD, RESTING, ACTIVE])
    assert snapshot["positions"] == [position(HELD)]
    assert snapshot["balance"] == 100.0
    assert timings.keys() == ACCOUNT


async def test_binance_seeded_orders_skip_new_positions_outside_market_scope(bot):
    off_market = "BTC/USDC:USDC"
    calls = []

    async def positions():
        return [], [position(HELD), position(off_market)]

    async def fetch_open_orders(symbol):
        calls.append(symbol)
        return [order(symbol, "off-market")] if symbol == off_market else []

    bot.capture_positions_snapshot = positions
    bot.cca.fetch_open_orders = fetch_open_orders
    snapshot = await bot.capture_authoritative_state_staged_snapshot({"positions", "open_orders"}, {})

    assert sorted(calls) == sorted([HELD, RESTING, ACTIVE])
    assert snapshot["positions"] == [position(HELD), position(off_market)]
    assert snapshot["open_orders"] == []


async def test_binance_seeded_order_packet_spans_both_batches(bot, monkeypatch):
    calls = []
    events = []
    first_batch_started = asyncio.Event()
    now_ms = 1_000

    async def positions():
        nonlocal now_ms
        await first_batch_started.wait()
        now_ms = 1_020
        return [], [position(HELD), position(NEW)]

    async def fetch_open_orders(symbol):
        nonlocal now_ms
        calls.append(symbol)
        if symbol == HELD:
            assert now_ms == 1_000
            first_batch_started.set()
            return [order(HELD, "repeated", 4), order(HELD, "held", 2)]
        if symbol == NEW:
            assert now_ms == 1_020
            now_ms = 1_035
            return [order(NEW, "new", 1), order(NEW, "repeated", 3)]
        return []

    def emit(_bot, *, surface, stage, started_ms, **_kwargs):
        if surface == "open_orders":
            events.append((stage, started_ms))
        return surface

    monkeypatch.setattr(state_refresh, "_utc_ms", lambda: now_ms)
    monkeypatch.setattr(state_refresh.event_emitters, "emit_authoritative_remote_call_event", emit)
    bot.capture_positions_snapshot = positions
    bot.cca.fetch_open_orders = fetch_open_orders
    timings = {}
    snapshot = await asyncio.wait_for(
        bot.capture_authoritative_state_staged_snapshot({"positions", "open_orders"}, timings),
        timeout=3,
    )
    assert calls == sorted([HELD, RESTING, ACTIVE]) + [NEW]
    assert [(row["id"], row["symbol"]) for row in snapshot["open_orders"]] == [
        ("new", NEW), ("held", HELD), ("repeated", NEW)
    ]
    packet = bot._pending_live_data_packet_metadata["open_orders"]
    assert packet.call_started_ts_ms == 1_000
    assert packet.response_received_ts_ms == 1_035
    assert events == [("start", 1_000), ("ok", 1_000)]
    assert timings["open_orders"] == 35


@pytest.mark.parametrize("fail_delta", [False, True])
async def test_binance_seeded_fill_reads_overlap_and_finish_the_same_window(bot, fail_delta, caplog):
    barrier = Barrier(ACCOUNT | {"fills"})
    trade_calls = []
    income_calls = []
    published = []
    window = (1_000, 3_000)

    async def balance():
        await barrier.arrive("balance")
        return [], {}, 100.0

    async def positions():
        await barrier.arrive("positions")
        return [], [position(HELD), position(NEW)]

    async def fetch_open_orders(symbol):
        await barrier.arrive("open_orders")
        return [order(ACTIVE, "newly-resting")] if symbol == ACTIVE else []

    async def fetch_income(since_ms, until_ms):
        income_calls.append((since_ms, until_ms))
        return []

    async def fetch_trades(symbol, since_ms, until_ms):
        trade_calls.append((symbol, since_ms, until_ms))
        if symbol == HELD:
            await barrier.arrive("fills")
        if symbol == NEW and fail_delta:
            raise RuntimeError("delta trade request failed")
        return [{"id": symbol, "symbol": symbol, "timestamp": 2_000}]

    bot._capture_balance_staged_snapshot = balance
    bot.capture_positions_snapshot = positions
    bot.cca.fetch_open_orders = fetch_open_orders
    fetcher = _build_fetcher_for_bot(bot, [])
    fetcher._fetch_income = fetch_income
    fetcher._fetch_symbol_trades = fetch_trades
    resolve = fetcher._symbol_resolver
    fetcher._symbol_resolver = lambda symbol: NEW if symbol == "XRPUSDT" else resolve(symbol)

    async def staged_symbols():
        canonical = await bot._await_staged_fill_symbols()
        return (canonical - {NEW}) | {"XRPUSDT", ""}

    fetcher._staged_symbols_provider = staged_symbols

    async def fills(**_kwargs):
        await fetcher.fetch(*window, {}, on_batch=published.extend)
        return True

    bot.update_pnls = fills
    capture = bot.capture_authoritative_state_staged_snapshot(ACCOUNT | {"fills"}, {})
    if fail_delta:
        with pytest.raises(RuntimeError, match="delta trade request failed"):
            await asyncio.wait_for(capture, timeout=3)
        assert published == []
        assert f"error fetching trades for {NEW} error_type=RuntimeError" in caplog.text
    else:
        snapshot = await asyncio.wait_for(capture, timeout=3)
        assert snapshot["pnls_ok"] is True
        assert {event["symbol"] for event in published} == {HELD, RESTING, ACTIVE, NEW}
    assert income_calls == [window]
    assert sorted(trade_calls) == [(symbol, *window) for symbol in sorted(bot.markets_dict)]


@pytest.mark.parametrize("failed", ["balance", "positions", "open_orders", "fills", None])
async def test_binance_seeded_surface_failure_or_cancellation_drains_siblings(bot, failed):
    surfaces = ACCOUNT | {"fills"}
    barrier = Barrier(surfaces)
    cancelled = set()
    waiting = asyncio.Event()
    failure = RuntimeError(f"{failed} request failed")

    async def surface(name):
        try:
            await barrier.arrive(name)
            if name == failed:
                raise failure
            await waiting.wait()
        except asyncio.CancelledError:
            cancelled.add(name)
            raise

    # One selected symbol blocks in the API to test cancellation down to the
    # per-symbol request rather than just the open-order surface wrapper.
    async def fetch_open_orders(symbol):
        if symbol == HELD:
            await surface("open_orders")
        return []

    bot._capture_balance_staged_snapshot = lambda: surface("balance")
    bot.capture_positions_snapshot = lambda: surface("positions")
    bot.cca.fetch_open_orders = fetch_open_orders
    bot.update_pnls = lambda **_kwargs: surface("fills")
    task = asyncio.create_task(bot.capture_authoritative_state_staged_snapshot(surfaces, {}))
    if failed is None:
        await asyncio.wait_for(barrier.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled == surfaces
    else:
        with pytest.raises(RuntimeError) as caught:
            await asyncio.wait_for(task, timeout=3)
        assert caught.value is failure
        assert cancelled == surfaces - {failed}
