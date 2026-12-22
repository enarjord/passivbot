import asyncio
import errno
import json
import logging
import sys
import types
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from ccxt.base.errors import RateLimitExceeded

import src.fill_events_manager as fem
from src.fill_events_manager import (
    BaseFetcher,
    BinanceFetcher,
    BitgetFetcher,
    BybitFetcher,
    GateioFetcher,
    HyperliquidFetcher,
    KucoinFetcher,
    OkxFetcher,
    FillEvent,
    FillEventCache,
    FillEventCacheContractError,
    FillEventCacheDiskFullError,
    FillEventsManager,
    PnlObservation,
    GAP_REASON_FETCH_FAILED,
    KUCOIN_POSITION_HISTORY_LOOKAHEAD_MS,
    apply_hyperliquid_raw_psize_overrides,
    compute_psize_pprice,
    custom_id_to_snake,
    ensure_qty_signage,
    order_same_timestamp_fills,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _Clock:
    def __init__(self, start_ms: int = 0) -> None:
        self._now = start_ms

    def now_ms(self) -> int:
        return self._now

    def advance(self, delta_ms: int) -> None:
        self._now += delta_ms


def test_bot_symbol_resolver_propagates_market_ambiguity():
    class _Bot:
        def coin_to_symbol(self, _value, verbose=False):
            raise fem.AmbiguousMarketIdentifier("ambiguous test market")

    resolver = fem._symbol_resolver(_Bot())

    with pytest.raises(fem.AmbiguousMarketIdentifier, match="ambiguous test market"):
        resolver("ABCUSDT")


@pytest.mark.parametrize(
    "error_cls", [fem.AmbiguousMarketIdentifier, fem.MarketIdentifierExchangeMismatch]
)
@pytest.mark.parametrize("fetcher_cls", [BitgetFetcher, BinanceFetcher])
def test_exchange_fetcher_symbol_resolver_propagates_market_resolution_errors(
    fetcher_cls, error_cls
):
    def ambiguous(_value):
        raise error_cls("unresolvable test market")

    kwargs = {"symbol_resolver": ambiguous}
    if fetcher_cls is BinanceFetcher:
        kwargs.update(positions_provider=lambda: (), open_orders_provider=lambda: ())
    fetcher = fetcher_cls(object(), **kwargs)

    with pytest.raises(error_cls, match="unresolvable test market"):
        fetcher._resolve_symbol("ABCUSDT")


@pytest.mark.parametrize("fetcher_cls", [BitgetFetcher, BinanceFetcher])
def test_exchange_fetcher_preserves_unknown_historical_symbol(fetcher_cls):
    def unknown(_value):
        raise fem.UnknownMarketIdentifier("delisted test market")

    kwargs = {"symbol_resolver": unknown}
    if fetcher_cls is BinanceFetcher:
        kwargs.update(positions_provider=lambda: (), open_orders_provider=lambda: ())
    fetcher = fetcher_cls(object(), **kwargs)

    assert fetcher._resolve_symbol("OLDUSDT") == "OLDUSDT"


@pytest.mark.parametrize("fetcher_cls", [BitgetFetcher, BinanceFetcher])
def test_exchange_fetcher_symbol_resolver_keeps_generic_fallback(fetcher_cls):
    def unavailable(_value):
        raise RuntimeError("resolver unavailable")

    kwargs = {"symbol_resolver": unavailable}
    if fetcher_cls is BinanceFetcher:
        kwargs.update(positions_provider=lambda: (), open_orders_provider=lambda: ())
    fetcher = fetcher_cls(object(), **kwargs)

    assert fetcher._resolve_symbol("ABCUSDT") == "ABCUSDT"


class _FakeBitgetAPI:
    def __init__(
        self,
        batches: List[List[Dict[str, str]]],
        *,
        options: Optional[Dict[str, object]] = None,
    ) -> None:
        self._batches = batches
        self.options = dict(options or {})
        self.history_calls: List[Dict[str, object]] = []
        self.detail_calls: List[Dict[str, object]] = []
        self.details_by_order: Dict[str, Dict[str, object]] = {}

    def add_detail(self, order_id: str, client_oid: str) -> None:
        self.details_by_order[order_id] = {
            "data": {
                "clientOid": client_oid,
            }
        }

    async def private_mix_get_v2_mix_order_fill_history(self, params: Dict[str, object]):
        self.history_calls.append(dict(params))
        if not self._batches:
            return {"code": "00000", "data": {"fillList": []}}
        rows = self._batches.pop(0)
        data = {"fillList": rows}
        if len(rows) == int(params["limit"]):
            data["endId"] = str(len(self._batches))
        return {"code": "00000", "data": data}

    async def private_mix_get_v2_mix_order_detail(self, params: Dict[str, object]):
        self.detail_calls.append(dict(params))
        order_id = params["orderId"]
        return self.details_by_order.get(order_id, {"data": {"clientOid": None}})

    async def private_uta_get_v3_trade_fills(self, params: Dict[str, object]):
        self.history_calls.append(dict(params))
        if not self._batches:
            return {"code": "00000", "data": {"list": []}}
        rows = self._batches.pop(0)
        data = {"list": rows}
        if len(rows) == int(params["limit"]):
            data["cursor"] = str(len(self._batches))
        return {"code": "00000", "data": data}


class _StaticFetcher(BaseFetcher):
    def __init__(
        self,
        events: List[Dict[str, object]],
        observations: Optional[List[PnlObservation]] = None,
    ):
        self.events = list(events)
        self._observations = list(observations or [])
        self.pnl_observations: List[PnlObservation] = []
        self.calls: List[Tuple[Optional[int], Optional[int]]] = []

    async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
        self.calls.append((since_ms, until_ms))
        self.pnl_observations = list(self._observations)
        payload = [dict(ev) for ev in self.events]
        if on_batch:
            on_batch(payload)
        return payload


class _SequencedFetcher(BaseFetcher):
    def __init__(
        self,
        batches: List[List[Dict[str, object]]],
        observations: Optional[List[List[PnlObservation]]] = None,
    ):
        self.batches = list(batches)
        self.observations = list(observations or [])
        self.pnl_observations: List[PnlObservation] = []
        self.calls: List[Tuple[Optional[int], Optional[int]]] = []

    async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
        self.calls.append((since_ms, until_ms))
        batch = [dict(ev) for ev in (self.batches.pop(0) if self.batches else [])]
        self.pnl_observations = self.observations.pop(0) if self.observations else []
        if on_batch and batch:
            on_batch(batch)
        return batch


class _FakeBybitAPI:
    def __init__(
        self,
        trades_batches: List[List[Dict[str, Any]]],
        positions_batches: List[List[Dict[str, Any]]],
    ) -> None:
        self._trades_batches = list(trades_batches)
        self._positions_batches = list(positions_batches)
        self.trade_calls: List[Dict[str, Any]] = []
        self.position_calls: List[Dict[str, Any]] = []
        self.markets: Dict[str, Dict[str, Any]] = {}  # For symbol resolution

    async def fetch_my_trades(self, params: Dict[str, Any]):
        self.trade_calls.append(dict(params))
        if not self._trades_batches:
            return []
        return self._trades_batches.pop(0)

    async def fetch_positions_history(self, params: Dict[str, Any]):
        self.position_calls.append(dict(params))
        if not self._positions_batches:
            return []
        return self._positions_batches.pop(0)

    async def private_get_v5_position_closed_pnl(self, params: Dict[str, Any]):
        """Return raw Bybit API format for closed-pnl endpoint."""
        self.position_calls.append(dict(params))
        if not self._positions_batches:
            return {"result": {"list": [], "nextPageCursor": ""}}

        # Convert CCXT-like format back to raw Bybit format
        ccxt_batch = self._positions_batches.pop(0)
        raw_list = []
        for pos in ccxt_batch:
            info = pos.get("info", {})
            if info:
                raw_list.append(info)
            else:
                # Construct raw format from CCXT format
                raw_list.append(
                    {
                        "symbol": pos.get("symbol", "").replace("/", "").replace(":", ""),
                        "orderId": pos.get("orderId", ""),
                        "closedPnl": str(pos.get("realizedPnl", 0)),
                        "closedSize": str(pos.get("contracts", 0)),
                        "avgEntryPrice": str(pos.get("entryPrice", 0)),
                        "avgExitPrice": str(pos.get("lastPrice", 0)),
                        "updatedTime": str(pos.get("timestamp", 0)),
                        "createdTime": str(pos.get("timestamp", 0)),
                        "leverage": str(pos.get("leverage", 1)),
                        "side": "Sell" if pos.get("side") == "long" else "Buy",
                        "closeFee": "0",
                        "openFee": "0",
                    }
                )
        return {"result": {"list": raw_list, "nextPageCursor": ""}}


class _ManualFetcher(BaseFetcher):
    def __init__(self, events: List[Dict[str, object]]):
        self.events = events

    async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
        if on_batch:
            on_batch(self.events)
        return list(self.events)


class _FakeHyperliquidAPI:
    def __init__(self, batches: List[List[Dict[str, Any]]]) -> None:
        self._batches = list(batches)
        self.calls: List[Dict[str, Any]] = []

    async def fetch_my_trades(
        self,
        symbol: Optional[str] = None,
        since: Optional[int] = None,
        limit: Optional[int] = None,
        params: Optional[Dict[str, Any]] = None,
    ):
        self.calls.append(
            {
                "symbol": symbol,
                "since": since,
                "limit": limit,
                "params": dict(params or {}),
            }
        )
        if not self._batches:
            return []
        return self._batches.pop(0)


class _FakeBinanceTradeAPI:
    def __init__(self, batches: List[List[Dict[str, Any]]]) -> None:
        self._batches = list(batches)
        self.calls: List[Dict[str, Any]] = []

    async def fetch_my_trades(
        self,
        symbol: str,
        limit: Optional[int] = None,
        params: Optional[Dict[str, Any]] = None,
    ):
        self.calls.append(
            {
                "symbol": symbol,
                "limit": limit,
                "params": dict(params or {}),
            }
        )
        if not self._batches:
            return []
        return self._batches.pop(0)


# ---------------------------------------------------------------------------
# Binance fetcher tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_binance_fetcher_merges_trade_details(monkeypatch):
    client_id = "order-0x0005"
    income_events = [
        {
            "id": "trade-1",
            "timestamp": 1_700_000_000_000,
            "datetime": "2023-11-01T00:00:00Z",
            "symbol": "ADA/USDT:USDT",
            "side": "buy",
            "qty": 0.0,
            "price": 0.0,
            "pnl": 1.5,
            "fees": None,
            "pb_order_type": "",
            "position_side": "long",
            "client_order_id": "",
        }
    ]
    trades = [
        {
            "id": "trade-1",
            "timestamp": 1_700_000_000_000,
            "symbol": "ADA/USDT:USDT",
            "side": "buy",
            "amount": 5.0,
            "price": 0.65,
            "fee": {"currency": "USDT", "cost": 0.001},
            "clientOrderId": client_id,
            "order": "123456",
            "info": {"positionSide": "LONG"},
        }
    ]

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: ["ADA/USDT:USDT"],
        open_orders_provider=lambda: [],
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return [dict(ev) for ev in income_events]

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        return list(trades if symbol == "ADA/USDT:USDT" else [])

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    detail_cache: Dict[str, Tuple[str, str]] = {}
    events = await fetcher.fetch(
        since_ms=income_events[0]["timestamp"],
        until_ms=income_events[0]["timestamp"] + 1,
        detail_cache=detail_cache,
    )
    assert len(events) == 1
    event = events[0]
    assert event["qty"] == pytest.approx(5.0)
    assert event["price"] == pytest.approx(0.65)
    assert event["client_order_id"] == client_id
    assert event["pb_order_type"] == custom_id_to_snake(client_id)
    assert detail_cache["trade-1"][0] == client_id


@pytest.mark.asyncio
async def test_binance_fetcher_merges_commission_income_into_realized_pnl(monkeypatch):
    ts = 1_700_000_000_000
    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: "ADA/USDT:USDT" if sym == "ADAUSDT" else sym or "",
        positions_provider=lambda: [],
        open_orders_provider=lambda: [],
    )
    realized = fetcher._normalize_income(
        {
            "tradeId": "trade-commission",
            "time": ts,
            "symbol": "ADAUSDT",
            "income": "1.5",
            "asset": "USDT",
            "positionSide": "LONG",
        },
        income_type="REALIZED_PNL",
    )
    commission = fetcher._normalize_income(
        {
            "tradeId": "trade-commission",
            "time": ts,
            "symbol": "ADAUSDT",
            "income": "-0.003",
            "asset": "USDT",
            "positionSide": "LONG",
        },
        income_type="COMMISSION",
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return [realized, commission]

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        return []

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    events = await fetcher.fetch(ts, ts + 1_000, detail_cache={})

    assert len(events) == 1
    assert events[0]["pnl"] == pytest.approx(1.5)
    assert events[0]["fees"] == [{"currency": "USDT", "fee_paid": -0.003}]
    fee_paid, meta = fem._normalize_fee_paid_from_payload(events[0])
    assert fee_paid == pytest.approx(-0.003)
    assert meta["fee_source"] == fem.FEE_SOURCE_REPORTED_QUOTE


@pytest.mark.asyncio
async def test_binance_fetch_symbol_trades_uses_now_bound_and_one_percent_margin():
    now_ms = 1_700_000_000_000
    seven_days_ms = 7 * 24 * 60 * 60 * 1000
    expected_span = int(seven_days_ms * 0.99)
    api = _FakeBinanceTradeAPI(batches=[[], []])
    fetcher = BinanceFetcher(
        api=api,
        symbol_resolver=lambda sym: sym or "",
        now_func=lambda: now_ms,
        trade_limit=1000,
    )

    trades = await fetcher._fetch_symbol_trades(
        "BTC/USDT:USDT",
        since_ms=now_ms - seven_days_ms,
        until_ms=None,
    )

    assert trades == []
    assert len(api.calls) == 2
    first_call = api.calls[0]["params"]
    second_call = api.calls[1]["params"]
    assert first_call["startTime"] == now_ms - seven_days_ms
    assert first_call["endTime"] - first_call["startTime"] == expected_span
    assert second_call["startTime"] == first_call["endTime"] + 1
    assert second_call["endTime"] == now_ms
    assert all(call["params"]["endTime"] <= now_ms for call in api.calls)


@pytest.mark.asyncio
async def test_binance_trade_fetch_redacts_secret_error_but_preserves_cause(caplog):
    secret = "authorization=binance-fill-fetch-secret"

    class _FailingAPI:
        async def fetch_my_trades(self, *_args, **_kwargs):
            raise RuntimeError(secret)

    fetcher = BinanceFetcher(
        api=_FailingAPI(),
        symbol_resolver=lambda symbol: symbol or "",
        now_func=lambda: 1_700_000_000_000,
    )

    with caplog.at_level(logging.ERROR, logger=fem.logger.name):
        with pytest.raises(RuntimeError) as captured:
            await fetcher._fetch_symbol_trades(
                "BTC/USDT:USDT",
                since_ms=1_699_999_000_000,
                until_ms=1_700_000_000_000,
            )

    assert secret not in str(captured.value)
    assert "BTC/USDT:USDT" in str(captured.value)
    assert "error_type=RuntimeError" in str(captured.value)
    assert isinstance(captured.value.__cause__, RuntimeError)
    assert str(captured.value.__cause__) == secret
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text


@pytest.mark.asyncio
async def test_binance_fetcher_enriches_missing_client_ids(monkeypatch):
    income_events = [
        {
            "id": "trade-2",
            "timestamp": 1_700_000_100_000,
            "datetime": "2023-11-02T00:00:00Z",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "qty": 0.0,
            "price": 0.0,
            "pnl": -2.0,
            "fees": None,
            "pb_order_type": "",
            "position_side": "short",
            "client_order_id": "",
        }
    ]
    trades = [
        {
            "id": "trade-2",
            "timestamp": 1_700_000_100_000,
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "amount": 0.1,
            "price": 35_000.0,
            "fee": {"currency": "USDT", "cost": 0.003},
            "order": "abc-789",
            "info": {"positionSide": "SHORT"},
        }
    ]
    enrich_calls: List[Tuple[str, str]] = []

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: ["ADA/USDT:USDT"],
        open_orders_provider=lambda: [],
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return [dict(ev) for ev in income_events]

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        return list(trades if symbol == "BTC/USDT:USDT" else [])

    async def fake_enrich(self, order_id, symbol):
        enrich_calls.append((order_id, symbol))
        return ("clid-0x0010", "entry_initial_normal_long")

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_enrich_with_order_details",
        types.MethodType(fake_enrich, fetcher),
    )

    detail_cache: Dict[str, Tuple[str, str]] = {}
    events = await fetcher.fetch(
        since_ms=income_events[0]["timestamp"],
        until_ms=income_events[0]["timestamp"] + 1,
        detail_cache=detail_cache,
    )
    assert len(events) == 1
    event = events[0]
    assert enrich_calls == [("abc-789", "BTC/USDT:USDT")]
    assert event["client_order_id"] == "clid-0x0010"
    assert event["pb_order_type"] == "entry_initial_normal_long"
    assert detail_cache["trade-2"] == ("clid-0x0010", "entry_initial_normal_long")


@pytest.mark.asyncio
async def test_binance_fetcher_includes_trade_entries(monkeypatch):
    trades = [
        {
            "id": "entry-1",
            "timestamp": 1_700_000_200_000,
            "symbol": "ADA/USDT:USDT",
            "side": "buy",
            "amount": 5.0,
            "price": 0.65,
            "fee": {"currency": "USDT", "cost": 0.001},
            "clientOrderId": "x-entry-test-0x0007",
            "order": "order-123",
            "info": {"positionSide": "LONG"},
        }
    ]

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: ["ADA/USDT:USDT"],
        open_orders_provider=lambda: [],
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return []

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        return list(trades if symbol == "ADA/USDT:USDT" else [])

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    detail_cache: Dict[str, Tuple[str, str]] = {}
    events = await fetcher.fetch(
        since_ms=trades[0]["timestamp"] - 1,
        until_ms=trades[0]["timestamp"] + 1,
        detail_cache=detail_cache,
    )

    assert len(events) == 1
    event = events[0]
    assert event["symbol"] == "ADA/USDT:USDT"
    assert event["qty"] == pytest.approx(5.0)
    assert event["pnl"] == pytest.approx(0.0)
    assert event["client_order_id"] == "x-entry-test-0x0007"
    assert event["pb_order_type"] == custom_id_to_snake("x-entry-test-0x0007")


@pytest.mark.asyncio
async def test_binance_fetcher_income_only_events(monkeypatch):
    """Test that income events without matching trades are still included."""
    income_events = [
        {
            "id": "income-only-1",
            "timestamp": 1_700_000_000_000,
            "datetime": "2023-11-01T00:00:00Z",
            "symbol": "SOL/USDT:USDT",
            "side": "",
            "qty": 0.0,
            "price": 0.0,
            "pnl": 5.0,
            "fees": None,
            "pb_order_type": "",
            "position_side": "long",
            "client_order_id": "",
        }
    ]

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: [],
        open_orders_provider=lambda: [],
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return [dict(ev) for ev in income_events]

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        return []  # No matching trades

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    detail_cache: Dict[str, Tuple[str, str]] = {}
    events = await fetcher.fetch(
        since_ms=income_events[0]["timestamp"] - 1,
        until_ms=income_events[0]["timestamp"] + 1,
        detail_cache=detail_cache,
    )

    assert len(events) == 1
    event = events[0]
    assert event["id"] == "income-only-1"
    assert event["pnl"] == pytest.approx(5.0)
    assert event["position_side"] == "long"


@pytest.mark.asyncio
async def test_binance_fetcher_trade_history_errors_are_not_income_only_events(monkeypatch):
    """Trade-history outages must not be normalized as zero-qty income-only fills."""
    ts = 1_700_000_000_000
    income_events = [
        {
            "id": "income-only-outage",
            "timestamp": ts,
            "datetime": "2023-11-01T00:00:00Z",
            "symbol": "SOL/USDT:USDT",
            "side": "",
            "qty": 0.0,
            "price": 0.0,
            "pnl": 12.5,
            "fees": None,
            "pb_order_type": "",
            "position_side": "long",
            "client_order_id": "",
        }
    ]

    class FailingTradeAPI:
        async def fetch_my_trades(self, *_args, **_kwargs):
            raise RuntimeError("simulated trade-history outage")

    fetcher = BinanceFetcher(
        api=FailingTradeAPI(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: [],
        open_orders_provider=lambda: [],
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return [dict(ev) for ev in income_events]

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )

    with pytest.raises(RuntimeError) as captured:
        await fetcher.fetch(
            since_ms=ts - 1,
            until_ms=ts + 1,
            detail_cache={},
        )

    assert "simulated trade-history outage" not in str(captured.value)
    assert isinstance(captured.value.__cause__, RuntimeError)
    assert str(captured.value.__cause__) == "simulated trade-history outage"


@pytest.mark.asyncio
async def test_binance_fetcher_hostile_error_text_preserves_original_failure():
    secret = "api_key=binance-hostile-string"

    class HostileError(RuntimeError):
        def __str__(self):
            raise KeyboardInterrupt(secret)

    original = HostileError()

    class FailingTradeAPI:
        async def fetch_my_trades(self, *_args, **_kwargs):
            raise original

    fetcher = BinanceFetcher(
        api=FailingTradeAPI(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: [],
        open_orders_provider=lambda: [],
    )

    with pytest.raises(RuntimeError) as captured:
        await fetcher._fetch_symbol_trades("BTC/USDT:USDT", None, None)

    assert captured.value.__cause__ is original
    assert secret not in str(captured.value)


@pytest.mark.asyncio
async def test_binance_fetcher_classifies_late_unsupported_symbol_marker():
    class UnsupportedTradeAPI:
        async def fetch_my_trades(self, *_args, **_kwargs):
            raise RuntimeError(("x" * 5000) + " does not have market symbol")

    fetcher = BinanceFetcher(
        api=UnsupportedTradeAPI(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: [],
        open_orders_provider=lambda: [],
    )

    assert await fetcher._fetch_symbol_trades("BTC/USDT:USDT", None, None) == []
    assert fetcher._unsupported_symbols == {"BTC/USDT:USDT"}


_BINANCE_COVERAGE_START_MS = 1_700_000_000_000


def _binance_coverage_resolve(value):
    if value in (None, ""):
        return ""
    if str(value) in {"BTCUSDT", "BTC/USDT:USDT"}:
        return "BTC/USDT:USDT"
    return str(value)


def _binance_income_row(tran_id: str, timestamp: int) -> Dict[str, Any]:
    return {
        "tranId": tran_id,
        "tradeId": f"income-{tran_id}",
        "time": timestamp,
        "income": "1.5",
        "symbol": "BTCUSDT",
        "asset": "USDT",
        "positionSide": "LONG",
    }


def _binance_trade_row(trade_id: str, timestamp: int) -> Dict[str, Any]:
    return {
        "id": trade_id,
        "timestamp": timestamp,
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 0.01,
        "price": 100.0,
        "order": f"order-{trade_id}",
        "info": {"id": trade_id, "time": timestamp, "positionSide": "LONG"},
    }


class _ScriptedBinanceHistoryAPI:
    """Return oldest-first pages in reverse wire order so the cursor must use max timestamp."""

    def __init__(self, income_rows, trade_rows) -> None:
        self.income_rows = list(income_rows)
        self.trade_rows = list(trade_rows)
        self.income_calls: List[Dict[str, Any]] = []
        self.trade_calls: List[Dict[str, Any]] = []

    async def fapiprivate_get_income(self, params):
        params = dict(params)
        self.income_calls.append(params)
        if params.get("incomeType") != "REALIZED_PNL":
            return []
        if "startTime" not in params:
            return list(reversed(self.income_rows[: int(params["limit"])]))
        start = int(params["startTime"])
        end = int(params["endTime"])
        matched = [
            row for row in self.income_rows if start <= int(row["time"]) <= end
        ]
        matched.sort(key=lambda row: (int(row["time"]), str(row["tranId"])))
        return list(reversed(matched[: int(params["limit"])]))

    async def fetch_my_trades(self, symbol, limit=None, params=None):
        params = dict(params or {})
        self.trade_calls.append({"symbol": symbol, "limit": limit, "params": params})
        if "startTime" not in params:
            return list(reversed(self.trade_rows[: int(limit or len(self.trade_rows))]))
        start = int(params["startTime"])
        end = int(params["endTime"])
        matched = [
            row for row in self.trade_rows if start <= int(row["timestamp"]) <= end
        ]
        matched.sort(key=lambda row: (int(row["timestamp"]), str(row["id"])))
        return list(reversed(matched[: int(limit or len(matched))]))


class _NewestOmittedBinanceHistoryAPI(_ScriptedBinanceHistoryAPI):
    """Omitted-range pages are the newest slice; bounded pages stay oldest-first."""

    async def fapiprivate_get_income(self, params):
        params = dict(params)
        self.income_calls.append(params)
        if params.get("incomeType") != "REALIZED_PNL":
            return []
        limit = int(params["limit"])
        if "startTime" not in params:
            return list(reversed(self.income_rows[-limit:]))
        start = int(params["startTime"])
        end = int(params["endTime"])
        matched = [row for row in self.income_rows if start <= int(row["time"]) <= end]
        matched.sort(key=lambda row: (int(row["time"]), str(row["tranId"])))
        return list(reversed(matched[:limit]))

    async def fetch_my_trades(self, symbol, limit=None, params=None):
        params = dict(params or {})
        self.trade_calls.append({"symbol": symbol, "limit": limit, "params": params})
        page_limit = int(limit or len(self.trade_rows) or 0)
        if "startTime" not in params:
            return list(reversed(self.trade_rows[-page_limit:] if page_limit else []))
        start = int(params["startTime"])
        end = int(params["endTime"])
        matched = [
            row for row in self.trade_rows if start <= int(row["timestamp"]) <= end
        ]
        matched.sort(key=lambda row: (int(row["timestamp"]), str(row["id"])))
        return list(reversed(matched[:page_limit]))


def _binance_coverage_fetcher(api, **kwargs) -> BinanceFetcher:
    return BinanceFetcher(
        api=api,
        symbol_resolver=_binance_coverage_resolve,
        now_func=kwargs.get("now_func", lambda: _BINANCE_COVERAGE_START_MS + 60_000),
        positions_provider=kwargs.get("positions_provider", lambda: ["BTC/USDT:USDT"]),
        open_orders_provider=kwargs.get("open_orders_provider", lambda: []),
        stop_requested=kwargs.get("stop_requested", lambda: False),
        income_limit=kwargs.get("income_limit", 2),
        trade_limit=kwargs.get("trade_limit", 2),
    )


def _binance_coverage_manager(tmp_path: Path, fetcher: BinanceFetcher) -> FillEventsManager:
    return FillEventsManager(
        exchange="binance",
        user="coverage",
        fetcher=fetcher,
        cache_path=tmp_path / "binance-fills",
    )


def _assert_binance_coverage_unproven(manager: FillEventsManager) -> None:
    assert manager.cache.get_covered_start_ms() == 0
    assert manager.cache.get_known_gaps() == []
    status = manager.get_coverage_status(
        start_ms=_BINANCE_COVERAGE_START_MS,
        end_ms=_BINANCE_COVERAGE_START_MS + 60_000,
    )
    assert status["ready"] is False
    assert status["reason"] == "window_coverage_not_proven"


@pytest.mark.asyncio
async def test_binance_incremental_overlap_stops_after_each_short_page(tmp_path):
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = now_ms - 60_000
    api = _ScriptedBinanceHistoryAPI(
        [_binance_income_row("a", start + 1_000)],
        [_binance_trade_row("t1", start + 2_000)],
    )
    manager = _binance_coverage_manager(
        tmp_path, _binance_coverage_fetcher(api, now_func=lambda: now_ms)
    )
    await manager.refresh(start_ms=start)
    before = [event.id for event in manager.get_events()]
    api.income_calls.clear()
    api.trade_calls.clear()

    work = await manager.refresh_latest(last_refresh_overlap_ms=3_600_000)

    assert [event.id for event in manager.get_events()] == before
    assert work.received_rows == work.duplicate_rows == 2
    assert (len(api.income_calls), len(api.trade_calls)) == (2, 1)
    assert [call["incomeType"] for call in api.income_calls] == ["REALIZED_PNL", "COMMISSION"]
    assert api.trade_calls[0]["symbol"] == "BTC/USDT:USDT"


@pytest.mark.asyncio
async def test_binance_routine_incremental_refresh_always_sweeps_trades(tmp_path):
    from config import prepare_config
    from config.hsl import generated_template
    from config.schema import get_expanded_config_prototype
    from passivbot import Passivbot

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = now_ms - 60_000
    income_row = _binance_income_row("a", start + 1_000)
    trade_row = _binance_trade_row("a", start + 1_000)
    api = _ScriptedBinanceHistoryAPI([income_row], [trade_row])
    fetcher = _binance_coverage_fetcher(
        api,
        now_func=lambda: now_ms,
        positions_provider=lambda: ["BTC/USDT:USDT", "ETH/USDT:USDT"],
        open_orders_provider=lambda: ["DOGE/USDT:USDT"],
        income_limit=10,
        trade_limit=10,
    )
    manager = _binance_coverage_manager(tmp_path, fetcher)
    await manager.refresh_for_lookback(start_ms=start)
    manager.set_history_scope("window")
    assert len(api.trade_calls) == 3

    config = generated_template(get_expanded_config_prototype(), "coin")
    config["live"]["fills"]["fills_recent_overlap_minutes"] = 10.0
    for side in ("long", "short"):
        config["bot"][side]["risk"]["hsl"]["enabled"] = False
        config["bot"][side]["risk"]["unstuck"]["enabled"] = False
    config["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"]["enabled"] = False
    config = prepare_config(config, verbose=False, target="canonical", runtime=None)

    bot = Passivbot.__new__(Passivbot)
    bot.config = config
    bot.exchange = "binance"
    bot.c_mults = {"BTC/USDT:USDT": 1.0, "ETH/USDT:USDT": 1.0, "DOGE/USDT:USDT": 1.0}
    bot.coin_overrides = {}
    bot.positions = {}
    bot.open_orders = {}
    bot.stop_signal_received = False
    bot._pnls_manager = manager
    bot.init_pnls = AsyncMock()
    bot.get_exchange_time = lambda: int(now_ms)
    bot._live_risk_uses_authoritative_pnl = lambda: False
    bot._max_configured_entry_cooldown_minutes = lambda: 0.0
    bot._log_new_fill_events = lambda _new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0
    bot._authoritative_pending_confirmations = {}

    # A zero-PnL zero-fee execution has no income row; routine incremental refresh must
    # still sweep fetch_my_trades and ingest it instead of advancing last_refresh_ms past it.
    zero_fee_trade = _binance_trade_row("zero-fee", start + 5_000)
    zero_fee_trade["fee"] = {"currency": "USDT", "cost": 0.0}
    api.income_rows.clear()
    api.trade_rows.append(zero_fee_trade)
    api.income_calls.clear()
    api.trade_calls.clear()
    assert await bot.update_pnls(source="hsl") is True
    assert len(api.income_calls) == 2
    assert len(api.trade_calls) == 3
    assert "zero-fee" in {event.id for event in manager.get_events()}

    # If an income row arrived before its matching trade row, a subsequent routine refresh
    # with only already-seen income must still sweep fetch_my_trades and capture the trade.
    delayed_income = _binance_income_row("delayed", start + 10_000)
    api.income_rows.append(delayed_income)
    api.income_calls.clear()
    api.trade_calls.clear()
    assert await bot.update_pnls(source="hsl") is True
    assert len(api.trade_calls) == 3

    delayed_trade = _binance_trade_row("delayed", start + 10_000)
    api.trade_rows.append(delayed_trade)
    api.income_calls.clear()
    api.trade_calls.clear()
    assert await bot.update_pnls(source="hsl") is True
    assert len(api.trade_calls) == 3
    delayed_event = next(ev for ev in manager.get_events() if ev.id == "delayed")
    assert delayed_event.qty == pytest.approx(float(delayed_trade["amount"]))


@pytest.mark.asyncio
async def test_binance_short_pages_cover_adjacent_history_windows():
    start = _BINANCE_COVERAGE_START_MS
    end = start + 9 * 24 * 60 * 60 * 1000
    api = _ScriptedBinanceHistoryAPI(
        [_binance_income_row("a", start), _binance_income_row("b", end)],
        [_binance_trade_row("t1", start), _binance_trade_row("t2", end)],
    )
    fetcher = _binance_coverage_fetcher(api)

    events = await fetcher.fetch(start, end, {})

    assert [event["timestamp"] for event in events] == [start, start, end, end]
    income_windows = [call for call in api.income_calls if call["incomeType"] == "REALIZED_PNL"]
    trade_windows = [call["params"] for call in api.trade_calls]
    for windows in (income_windows, trade_windows):
        assert len(windows) == 2
        assert windows[0]["startTime"] == start
        assert windows[1]["startTime"] == windows[0]["endTime"] + 1
        assert windows[1]["endTime"] == end


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["fapiprivate_get_income", "fetch_my_trades"])
async def test_binance_empty_object_page_does_not_certify_coverage(tmp_path, endpoint):
    api = _ScriptedBinanceHistoryAPI([], [])
    setattr(api, endpoint, AsyncMock(return_value={}))
    manager = _binance_coverage_manager(tmp_path, _binance_coverage_fetcher(api))

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="page is not a list"):
        await manager.refresh_for_lookback(start_ms=_BINANCE_COVERAGE_START_MS)

    _assert_binance_coverage_unproven(manager)


@pytest.mark.asyncio
@pytest.mark.parametrize("bounded", [True, False])
@pytest.mark.parametrize(
    ("endpoint", "bad_row"),
    [
        (
            "fapiprivate_get_income",
            {"tranId": "no-ts", "symbol": "BTCUSDT", "incomeType": "REALIZED_PNL", "income": "1.0"},
        ),
        (
            "fapiprivate_get_income",
            {"tranId": "bool-ts", "symbol": "BTCUSDT", "incomeType": "REALIZED_PNL", "income": "1.0", "time": True},
        ),
        (
            "fetch_my_trades",
            {"id": "t-no-ts", "symbol": "BTC/USDT:USDT", "side": "sell", "amount": 1.0, "price": 100.0},
        ),
        (
            "fetch_my_trades",
            {"id": "t-zero-ts", "symbol": "BTC/USDT:USDT", "side": "sell", "amount": 1.0, "price": 100.0, "timestamp": 0},
        ),
    ],
)
async def test_binance_short_page_missing_timestamp_does_not_certify_coverage(
    tmp_path, bounded, endpoint, bad_row
):
    api = _ScriptedBinanceHistoryAPI([], [])
    setattr(api, endpoint, AsyncMock(return_value=[bad_row]))
    manager = _binance_coverage_manager(tmp_path, _binance_coverage_fetcher(api))

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="lacks a valid timestamp"):
        if bounded:
            await manager.refresh_for_lookback(start_ms=_BINANCE_COVERAGE_START_MS)
        else:
            await manager.refresh(start_ms=None)

    _assert_binance_coverage_unproven(manager)
    assert manager.get_events() == []


@pytest.mark.asyncio
async def test_binance_multipage_history_proves_lookback_coverage(tmp_path: Path):
    start = _BINANCE_COVERAGE_START_MS
    api = _ScriptedBinanceHistoryAPI(
        [
            _binance_income_row("a", start + 1_000),
            _binance_income_row("b", start + 2_000),
            _binance_income_row("c", start + 3_000),
        ],
        [
            _binance_trade_row("t1", start + 1_000),
            _binance_trade_row("t2", start + 2_000),
            _binance_trade_row("t3", start + 3_000),
        ],
    )
    fetcher = _binance_coverage_fetcher(api)
    manager = _binance_coverage_manager(tmp_path, fetcher)

    assert await manager.refresh_for_lookback(start_ms=start) is True

    assert {event.id for event in manager.get_events()} == {
        "income-a",
        "income-b",
        "income-c",
        "t1",
        "t2",
        "t3",
    }
    assert manager.cache.get_covered_start_ms() == start
    assert manager.cache.get_known_gaps() == []
    assert manager.get_coverage_status(start_ms=start, end_ms=start + 60_000)["ready"] is True
    realized_starts = [
        call["startTime"]
        for call in api.income_calls
        if call.get("incomeType") == "REALIZED_PNL" and "startTime" in call
    ]
    trade_starts = [call["params"]["startTime"] for call in api.trade_calls]
    # Full pages resume on the boundary millisecond instead of skipping it.
    assert start + 2_000 in realized_starts
    assert start + 2_001 not in realized_starts
    assert start + 2_000 in trade_starts
    assert start + 2_001 not in trade_starts


@pytest.mark.asyncio
async def test_binance_full_page_boundary_keeps_same_millisecond_rows(tmp_path: Path):
    start = _BINANCE_COVERAGE_START_MS
    api = _ScriptedBinanceHistoryAPI(
        [
            _binance_income_row("a", start + 1_000),
            _binance_income_row("b", start + 1_500),
            _binance_income_row("c", start + 2_000),
            _binance_income_row("e", start + 2_000),
            _binance_income_row("g", start + 2_000),
            _binance_income_row("d", start + 4_000),
        ],
        [
            _binance_trade_row("a", start + 1_000),
            _binance_trade_row("b", start + 1_500),
            _binance_trade_row("c", start + 2_000),
            _binance_trade_row("e", start + 2_000),
            _binance_trade_row("g", start + 2_000),
            _binance_trade_row("d", start + 4_000),
        ],
    )
    fetcher = _binance_coverage_fetcher(api, income_limit=4, trade_limit=4)
    manager = _binance_coverage_manager(tmp_path, fetcher)

    assert await manager.refresh_for_lookback(start_ms=start) is True

    assert {event.id for event in manager.get_events()} == {
        "income-a",
        "income-b",
        "income-c",
        "income-e",
        "income-g",
        "income-d",
        "a",
        "b",
        "c",
        "e",
        "g",
        "d",
    }
    assert manager.cache.get_covered_start_ms() == start
    assert manager.get_coverage_status(start_ms=start, end_ms=start + 60_000)["ready"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["income", "trades"])
async def test_binance_saturated_page_does_not_certify_coverage(tmp_path: Path, surface: str):
    start = _BINANCE_COVERAGE_START_MS
    same_ms = start + 2_000
    income_rows = [] if surface == "trades" else [
        _binance_income_row("a", same_ms),
        _binance_income_row("b", same_ms),
        _binance_income_row("later", start + 4_000),
    ]
    trade_rows = [] if surface == "income" else [
        _binance_trade_row("a", same_ms),
        _binance_trade_row("b", same_ms),
        _binance_trade_row("later", start + 4_000),
    ]
    fetcher = _binance_coverage_fetcher(
        _ScriptedBinanceHistoryAPI(income_rows, trade_rows),
        positions_provider=lambda: [] if surface == "income" else ["BTC/USDT:USDT"],
    )
    manager = _binance_coverage_manager(tmp_path, fetcher)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="boundary millisecond"):
        await manager.refresh_for_lookback(start_ms=start)

    _assert_binance_coverage_unproven(manager)
    assert manager.get_events() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["income", "trades"])
async def test_binance_repeated_pagination_params_do_not_certify_coverage(
    tmp_path: Path, surface: str, monkeypatch
):
    start = _BINANCE_COVERAGE_START_MS
    calls = {"count": 0}
    real_check = fem._check_pagination_progress
    surface_name = "_fetch_income" if surface == "income" else "_fetch_symbol_trades"

    def stall_on_second_page(previous, params, context):
        if surface_name not in str(context):
            return real_check(previous, params, context)
        calls["count"] += 1
        if calls["count"] > 1:
            return None
        return real_check(previous, params, context)

    monkeypatch.setattr(fem, "_check_pagination_progress", stall_on_second_page)
    income_rows = [] if surface == "trades" else [
        _binance_income_row("a", start + 1_000),
        _binance_income_row("b", start + 2_000),
    ]
    trade_rows = [] if surface == "income" else [
        _binance_trade_row("t1", start + 1_000),
        _binance_trade_row("t2", start + 2_000),
    ]
    fetcher = _binance_coverage_fetcher(
        _ScriptedBinanceHistoryAPI(income_rows, trade_rows),
        positions_provider=lambda: [] if surface == "income" else ["BTC/USDT:USDT"],
    )
    manager = _binance_coverage_manager(tmp_path, fetcher)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="repeated the same parameters"):
        await manager.refresh_for_lookback(start_ms=start)

    _assert_binance_coverage_unproven(manager)
    assert manager.get_events() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["income", "trades"])
async def test_binance_unbounded_full_page_does_not_certify_coverage(tmp_path: Path, surface: str):
    start = _BINANCE_COVERAGE_START_MS
    income_rows = [_binance_income_row("only", start)] if surface == "income" else []
    trade_rows = [_binance_trade_row("only", start)] if surface == "trades" else []
    fetcher = _binance_coverage_fetcher(
        _ScriptedBinanceHistoryAPI(income_rows, trade_rows),
        income_limit=1,
        trade_limit=1,
        positions_provider=(lambda: ["BTC/USDT:USDT"]) if surface == "trades" else (lambda: []),
    )
    manager = _binance_coverage_manager(tmp_path, fetcher)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="without a time bound"):
        await manager.refresh(start_ms=None, end_ms=None)

    _assert_binance_coverage_unproven(manager)


def _binance_advancing_rows(start: int, count: int = 5):
    income = [
        _binance_income_row(chr(ord("a") + index), start + (index + 1) * 1_000)
        for index in range(count)
    ]
    trades = [
        _binance_trade_row(f"t{index + 1}", start + (index + 1) * 1_000)
        for index in range(count)
    ]
    return income, trades


def _assert_binance_omitted_range_not_full_history(manager: FillEventsManager) -> None:
    assert manager.get_history_scope() != "all"
    assert manager.cache.get_covered_start_ms() == 0
    status = manager.get_coverage_status(start_ms=None)
    assert status["ready"] is False
    assert status["reason"] == "full_history_scope_not_proven"


def _history_scope_manager(tmp_path: Path, exchange: str) -> FillEventsManager:
    return FillEventsManager(
        exchange=exchange,
        user="fixture",
        fetcher=_StaticFetcher([]),
        cache_path=tmp_path / exchange,
    )


@pytest.mark.parametrize(
    "exchange",
    [
        "binance",
        "Binance",
        " binance ",
        "binanceusdm",
        "bitget",
        "bybit",
        "gateio",
        "gate",
        "hyperliquid",
        "kucoin",
        "kucoinfutures",
        "okx",
        "weex",
        "WEEX",
    ],
)
@pytest.mark.parametrize("scope", ["all", "ALL", " ALL ", "All"])
def test_bounded_fill_history_rejects_full_scope(tmp_path: Path, exchange: str, scope: str):
    manager = _history_scope_manager(tmp_path, exchange)
    assert manager.get_history_scope() == "unknown"
    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="bounded lookback"):
        manager.set_history_scope(scope)
    assert manager.get_history_scope() == "unknown"
    manager.set_history_scope("window")
    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="bounded lookback"):
        manager.set_history_scope(scope)
    assert manager.get_history_scope() == "window"


@pytest.mark.parametrize(
    "exchange",
    ["binance", "bitget", "bybit", "gateio", "hyperliquid", "kucoin", "okx", "weex"],
)
@pytest.mark.parametrize("scope", ["window", "unknown", " WINDOW ", "Unknown"])
def test_bounded_fill_history_accepts_window_and_unknown(
    tmp_path: Path, exchange: str, scope: str
):
    manager = _history_scope_manager(tmp_path, exchange)
    manager.set_history_scope(scope)
    assert manager.get_history_scope() == scope.strip().lower()


@pytest.mark.parametrize("exchange", ["fake", "bitunix", "lighter"])
@pytest.mark.parametrize("scope", ["all", "ALL", " all "])
def test_full_fill_history_exchanges_accept_all_scope(
    tmp_path: Path, exchange: str, scope: str
):
    manager = _history_scope_manager(tmp_path, exchange)
    manager.set_history_scope("window")
    manager.set_history_scope(scope)
    assert manager.get_history_scope() == "all"


def _seed_persisted_full_history(manager: FillEventsManager) -> None:
    """Write a current-contract cache that still claims full history."""
    metadata = {
        "last_refresh_ms": 0,
        "oldest_event_ts": 0,
        "newest_event_ts": 0,
        "covered_start_ms": 0,
        "known_gaps": [],
        "history_scope": "all",
        "pnl_contract": fem.PNL_CONTRACT_CURRENT,
    }
    contract = getattr(manager.cache, "_coverage_contract", None)
    if contract is not None:
        metadata["coverage_contract"] = contract
    manager.cache.metadata_path.write_text(json.dumps(metadata))
    manager.cache._metadata = None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exchange",
    [
        "binance",
        "Binance",
        "binanceusdm",
        "bitget",
        "bybit",
        "gateio",
        "gate",
        "hyperliquid",
        "kucoin",
        "kucoinfutures",
        "okx",
        "weex",
        "WEEX",
    ],
)
async def test_persisted_full_history_scope_is_unknown_on_bounded_venues(
    tmp_path: Path, exchange: str
):
    manager = _history_scope_manager(tmp_path, exchange)
    _seed_persisted_full_history(manager)
    await manager.ensure_loaded()
    start_ms = 1_700_000_000_000
    end_ms = start_ms + 60_000

    assert manager.get_history_scope() == "unknown"
    assert manager.cache.get_history_scope() == "unknown"
    status = manager.get_coverage_status(start_ms=start_ms, end_ms=end_ms)
    assert status["ready"] is False
    assert status["history_scope"] == "unknown"
    assert status["reason"] != "full_history"
    assert manager.get_coverage_summary()["history_scope"] == "unknown"
    # The stored field is not a certificate and is not rewritten on load.
    assert json.loads(manager.cache.metadata_path.read_text())["history_scope"] == "all"


@pytest.mark.asyncio
@pytest.mark.parametrize("exchange", ["fake", "bitunix", "lighter"])
async def test_persisted_full_history_scope_remains_on_exhaustive_venues(
    tmp_path: Path, exchange: str
):
    manager = _history_scope_manager(tmp_path, exchange)
    _seed_persisted_full_history(manager)
    await manager.ensure_loaded()
    start_ms = 1_700_000_000_000
    end_ms = start_ms + 60_000

    assert manager.get_history_scope() == "all"
    status = manager.get_coverage_status(start_ms=start_ms, end_ms=end_ms)
    assert status["ready"] is True
    assert status["history_scope"] == "all"
    assert status["reason"] == "full_history"
    assert manager.get_coverage_summary()["history_scope"] == "all"


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["income", "trades"])
@pytest.mark.parametrize("newest_omitted_page", [False, True])
async def test_binance_unbounded_full_page_paginates_default_window(
    tmp_path: Path, surface: str, newest_omitted_page: bool
):
    start = _BINANCE_COVERAGE_START_MS
    income_rows, trade_rows = _binance_advancing_rows(start)
    if surface == "income":
        trade_rows = []
    else:
        income_rows = []
    api_cls = (
        _NewestOmittedBinanceHistoryAPI
        if newest_omitted_page
        else _ScriptedBinanceHistoryAPI
    )
    direct_api = api_cls(income_rows, trade_rows)
    direct = _binance_coverage_fetcher(
        direct_api,
        income_limit=2,
        trade_limit=2,
        positions_provider=(lambda: ["BTC/USDT:USDT"]) if surface == "trades" else (lambda: []),
    )
    if surface == "income":
        fetched = await direct._fetch_income_by_type("REALIZED_PNL", None, None)
        expected_ids = {f"income-{chr(ord('a') + index)}" for index in range(5)}
    else:
        fetched = await direct._fetch_symbol_trades("BTC/USDT:USDT", None, None)
        expected_ids = {f"t{index + 1}" for index in range(5)}
    assert len(fetched) == len({row["id"] for row in fetched}) == 5
    assert {row["id"] for row in fetched} == expected_ids

    api = api_cls(list(income_rows), list(trade_rows))
    fetcher = _binance_coverage_fetcher(
        api,
        income_limit=2,
        trade_limit=2,
        positions_provider=(lambda: ["BTC/USDT:USDT"]) if surface == "trades" else (lambda: []),
    )
    manager = _binance_coverage_manager(tmp_path, fetcher)
    await manager.refresh_latest()

    assert {event.id for event in manager.get_events()} == expected_ids
    assert len(manager.get_events()) == 5
    _assert_binance_omitted_range_not_full_history(manager)
    window_start = (_BINANCE_COVERAGE_START_MS + 60_000) - 7 * 24 * 60 * 60 * 1000
    if surface == "income":
        realized_starts = [
            call["startTime"]
            for call in api.income_calls
            if call.get("incomeType") == "REALIZED_PNL" and "startTime" in call
        ]
        assert realized_starts[0] == window_start
    else:
        trade_starts = [
            call["params"]["startTime"]
            for call in api.trade_calls
            if "startTime" in call["params"]
        ]
        assert trade_starts[0] == window_start


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["income", "trades"])
async def test_binance_unbounded_saturated_page_stays_unproven(tmp_path: Path, surface: str):
    start = _BINANCE_COVERAGE_START_MS
    same_ms = start + 1_000
    income_rows = [] if surface == "trades" else [
        _binance_income_row("a", same_ms),
        _binance_income_row("b", same_ms),
        _binance_income_row("later", same_ms + 5_000),
    ]
    trade_rows = [] if surface == "income" else [
        _binance_trade_row("a", same_ms),
        _binance_trade_row("b", same_ms),
        _binance_trade_row("later", same_ms + 5_000),
    ]
    fetcher = _binance_coverage_fetcher(
        _ScriptedBinanceHistoryAPI(income_rows, trade_rows),
        income_limit=2,
        trade_limit=2,
        positions_provider=(lambda: ["BTC/USDT:USDT"]) if surface == "trades" else (lambda: []),
    )
    manager = _binance_coverage_manager(tmp_path, fetcher)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="without a time bound"):
        await manager.refresh_latest()

    _assert_binance_coverage_unproven(manager)
    assert manager.get_events() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["income", "trades"])
async def test_binance_unbounded_page_outside_default_window_stays_unproven(
    tmp_path: Path, surface: str
):
    now_ms = _BINANCE_COVERAGE_START_MS + 60_000
    older = now_ms - 8 * 24 * 60 * 60 * 1000
    income_rows = [] if surface == "trades" else [
        _binance_income_row("old-a", older),
        _binance_income_row("old-b", older + 1_000),
    ]
    trade_rows = [] if surface == "income" else [
        _binance_trade_row("old-a", older),
        _binance_trade_row("old-b", older + 1_000),
    ]
    fetcher = _binance_coverage_fetcher(
        _ScriptedBinanceHistoryAPI(income_rows, trade_rows),
        income_limit=2,
        trade_limit=2,
        positions_provider=(lambda: ["BTC/USDT:USDT"]) if surface == "trades" else (lambda: []),
    )
    manager = _binance_coverage_manager(tmp_path, fetcher)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="without a time bound"):
        await manager.refresh(start_ms=None, end_ms=None)

    _assert_binance_coverage_unproven(manager)
    assert manager.get_events() == []


@pytest.mark.asyncio
async def test_binance_income_since_none_until_set_does_not_raise_type_error():
    start = _BINANCE_COVERAGE_START_MS
    until_ms = start + 10_000
    inside = [
        _binance_income_row("a", start + 1_000),
        _binance_income_row("b", start + 2_000),
        _binance_income_row("c", start + 3_000),
    ]
    outside = [
        _binance_income_row("too-old", until_ms - 8 * 24 * 60 * 60 * 1000),
        _binance_income_row("too-new", until_ms + 1_000),
    ]
    api = _ScriptedBinanceHistoryAPI(inside + outside, [])
    fetcher = _binance_coverage_fetcher(api, income_limit=2, positions_provider=lambda: [])

    events = await fetcher._fetch_income_by_type("REALIZED_PNL", None, until_ms)

    assert [event["id"] for event in events] == ["income-a", "income-b", "income-c"]
    assert len(events) == len({event["id"] for event in events})
    assert all("startTime" in call for call in api.income_calls)
    assert api.income_calls[0]["startTime"] == max(0, until_ms - 7 * 24 * 60 * 60 * 1000)
    assert api.income_calls[0]["endTime"] <= until_ms


@pytest.mark.asyncio
async def test_binance_trades_since_none_until_set_uses_seven_day_start():
    start = _BINANCE_COVERAGE_START_MS
    until_ms = start + 10_000
    trades = [
        _binance_trade_row("too-old", until_ms - 8 * 24 * 60 * 60 * 1000),
        _binance_trade_row("inside", start + 1_000),
        _binance_trade_row("too-new", until_ms + 1_000),
    ]
    api = _ScriptedBinanceHistoryAPI([], trades)
    fetcher = _binance_coverage_fetcher(api, trade_limit=2)

    fetched = await fetcher._fetch_symbol_trades("BTC/USDT:USDT", None, until_ms)

    assert [trade["id"] for trade in fetched] == ["inside"]
    assert api.trade_calls[0]["params"]["startTime"] == max(
        0, until_ms - 7 * 24 * 60 * 60 * 1000
    )
    assert api.trade_calls[0]["params"]["endTime"] <= until_ms


@pytest.mark.asyncio
async def test_binance_short_unbounded_income_page_stays_one_request():
    api = _ScriptedBinanceHistoryAPI(
        [_binance_income_row("only", _BINANCE_COVERAGE_START_MS)],
        [],
    )
    fetcher = _binance_coverage_fetcher(api, income_limit=2, positions_provider=lambda: [])

    events = await fetcher._fetch_income_by_type("REALIZED_PNL", None, None)

    assert [event["id"] for event in events] == ["income-only"]
    assert len(api.income_calls) == 1
    assert "startTime" not in api.income_calls[0]
    assert "endTime" not in api.income_calls[0]


@pytest.mark.asyncio
async def test_binance_trade_shutdown_error_does_not_return_empty_coverage(tmp_path: Path):
    start = _BINANCE_COVERAGE_START_MS
    stop = {"requested": False}

    class _ShutdownAPI(_ScriptedBinanceHistoryAPI):
        async def fetch_my_trades(self, symbol, limit=None, params=None):
            stop["requested"] = True
            raise RuntimeError("socket closed during trade history")

    fetcher = _binance_coverage_fetcher(
        _ShutdownAPI([], []),
        stop_requested=lambda: stop["requested"],
        positions_provider=lambda: ["BTC/USDT:USDT"],
    )
    manager = _binance_coverage_manager(tmp_path, fetcher)

    with pytest.raises(RuntimeError, match="socket closed during trade history"):
        await manager.refresh_for_lookback(start_ms=start)

    _assert_binance_coverage_unproven(manager)
    assert manager.get_events() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["positions", "open_orders"])
async def test_binance_symbol_provider_failure_does_not_certify_coverage(
    tmp_path: Path, provider_name: str
):
    start = _BINANCE_COVERAGE_START_MS

    def fail():
        raise RuntimeError(f"{provider_name} unavailable")

    fetcher = _binance_coverage_fetcher(
        _ScriptedBinanceHistoryAPI([], []),
        positions_provider=fail if provider_name == "positions" else lambda: [],
        open_orders_provider=fail if provider_name == "open_orders" else lambda: [],
    )
    manager = _binance_coverage_manager(tmp_path, fetcher)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="symbol provider failed"):
        await manager.refresh_for_lookback(start_ms=start)

    _assert_binance_coverage_unproven(manager)
    assert manager.get_events() == []


@pytest.mark.asyncio
async def test_binance_fetcher_time_bounds_filtering(monkeypatch):
    """Test that events outside time bounds are filtered."""
    income_events = [
        {
            "id": "before-range",
            "timestamp": 1_700_000_000_000,
            "datetime": "",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "qty": 0.0,
            "price": 0.0,
            "pnl": 1.0,
            "fees": None,
            "pb_order_type": "",
            "position_side": "long",
            "client_order_id": "",
        },
        {
            "id": "in-range",
            "timestamp": 1_700_000_500_000,
            "datetime": "",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "qty": 0.0,
            "price": 0.0,
            "pnl": 2.0,
            "fees": None,
            "pb_order_type": "",
            "position_side": "long",
            "client_order_id": "",
        },
        {
            "id": "after-range",
            "timestamp": 1_700_001_000_000,
            "datetime": "",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "qty": 0.0,
            "price": 0.0,
            "pnl": 3.0,
            "fees": None,
            "pb_order_type": "",
            "position_side": "long",
            "client_order_id": "",
        },
    ]

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: [],
        open_orders_provider=lambda: [],
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return [dict(ev) for ev in income_events]

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        return []

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    events = await fetcher.fetch(
        since_ms=1_700_000_100_000,
        until_ms=1_700_000_600_000,
        detail_cache={},
    )

    assert len(events) == 1
    assert events[0]["id"] == "in-range"


@pytest.mark.asyncio
async def test_binance_fetcher_position_side_from_trade(monkeypatch):
    """Test position side is captured from trade info."""
    income_events = [
        {
            "id": "trade-ps-1",
            "timestamp": 1_700_000_000_000,
            "datetime": "",
            "symbol": "ETH/USDT:USDT",
            "side": "sell",
            "qty": 0.0,
            "price": 0.0,
            "pnl": 10.0,
            "fees": None,
            "pb_order_type": "",
            "position_side": "unknown",  # Income doesn't have position side
            "client_order_id": "",
        }
    ]
    trades = [
        {
            "id": "trade-ps-1",
            "timestamp": 1_700_000_000_000,
            "symbol": "ETH/USDT:USDT",
            "side": "sell",
            "amount": 1.0,
            "price": 2000.0,
            "fee": {"currency": "USDT", "cost": 0.01},
            "order": "order-123",
            "info": {"positionSide": "SHORT"},  # Trade has position side
        }
    ]

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: [],
        open_orders_provider=lambda: [],
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return [dict(ev) for ev in income_events]

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        return list(trades if symbol == "ETH/USDT:USDT" else [])

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    events = await fetcher.fetch(
        since_ms=income_events[0]["timestamp"] - 1,
        until_ms=income_events[0]["timestamp"] + 1,
        detail_cache={},
    )

    assert len(events) == 1
    event = events[0]
    # Position side should be taken from trade, normalized to lowercase
    assert event["position_side"] == "short"


@pytest.mark.asyncio
async def test_binance_fetcher_fees_from_trade(monkeypatch):
    """Test fees are captured from trades."""
    trades = [
        {
            "id": "fee-trade-1",
            "timestamp": 1_700_000_000_000,
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "amount": 0.01,
            "price": 40000.0,
            "fee": {"currency": "BNB", "cost": 0.0001},
            "order": "order-456",
            "info": {"positionSide": "LONG", "realizedPnl": "0"},
        }
    ]

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: ["BTC/USDT:USDT"],
        open_orders_provider=lambda: [],
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return []

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        return list(trades if symbol == "BTC/USDT:USDT" else [])

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    events = await fetcher.fetch(
        since_ms=trades[0]["timestamp"] - 1,
        until_ms=trades[0]["timestamp"] + 1,
        detail_cache={},
    )

    assert len(events) == 1
    event = events[0]
    assert event["fees"] is not None
    assert event["fees"]["cost"] == pytest.approx(0.0001)
    assert event["fees"]["currency"] == "BNB"


@pytest.mark.asyncio
async def test_binance_fetcher_symbol_pool_from_providers(monkeypatch):
    """Test symbol pool is collected from positions, open orders, and income."""
    position_symbols = ["BTC/USDT:USDT"]
    order_symbols = ["ETH/USDT:USDT"]
    income_symbol = "SOL/USDT:USDT"

    income_events = [
        {
            "id": "income-sol-1",
            "timestamp": 1_700_000_000_000,
            "datetime": "",
            "symbol": income_symbol,
            "side": "",
            "qty": 0.0,
            "price": 0.0,
            "pnl": 1.0,
            "fees": None,
            "pb_order_type": "",
            "position_side": "long",
            "client_order_id": "",
        }
    ]

    fetched_symbols: List[str] = []

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: position_symbols,
        open_orders_provider=lambda: order_symbols,
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return [dict(ev) for ev in income_events]

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        fetched_symbols.append(symbol)
        return []

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    await fetcher.fetch(
        since_ms=income_events[0]["timestamp"] - 1,
        until_ms=income_events[0]["timestamp"] + 1,
        detail_cache={},
    )

    # All three sources should be queried for trades
    assert "BTC/USDT:USDT" in fetched_symbols  # From positions
    assert "ETH/USDT:USDT" in fetched_symbols  # From open orders
    assert income_symbol in fetched_symbols  # From income events


@pytest.mark.asyncio
async def test_binance_fetcher_does_not_use_config_fallback_symbols_by_default(monkeypatch):
    fetched_symbols: List[str] = []

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: [],
        open_orders_provider=lambda: [],
        fallback_symbols=["ADA/USDT:USDT", "BTC/USDT:USDT"],
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return []

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        fetched_symbols.append(symbol)
        return []

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    events = await fetcher.fetch(
        since_ms=1_700_000_000_000,
        until_ms=1_700_000_060_000,
        detail_cache={},
    )

    assert events == []
    assert fetched_symbols == []


@pytest.mark.asyncio
async def test_binance_fetcher_uses_config_fallback_symbols_when_enabled(monkeypatch):
    fetched_symbols: List[str] = []

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: [],
        open_orders_provider=lambda: [],
        fallback_symbols=["ADA/USDT:USDT", "BTC/USDT:USDT"],
        allow_fallback_symbols=True,
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return []

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        fetched_symbols.append(symbol)
        return []

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    events = await fetcher.fetch(
        since_ms=1_700_000_000_000,
        until_ms=1_700_000_060_000,
        detail_cache={},
    )

    assert events == []
    assert fetched_symbols == ["ADA/USDT:USDT", "BTC/USDT:USDT"]


@pytest.mark.asyncio
async def test_binance_fetcher_detail_cache_usage(monkeypatch):
    """Test detail cache is used and populated."""
    trades = [
        {
            "id": "cached-trade-1",
            "timestamp": 1_700_000_000_000,
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "amount": 0.1,
            "price": 50000.0,
            "order": "order-789",
            "info": {"positionSide": "LONG"},
        }
    ]

    fetcher = BinanceFetcher(
        api=object(),
        symbol_resolver=lambda sym: sym or "",
        positions_provider=lambda: ["BTC/USDT:USDT"],
        open_orders_provider=lambda: [],
    )

    async def fake_fetch_income(self, *_args, **_kwargs):
        return []

    async def fake_fetch_trades(self, symbol, *_args, **_kwargs):
        return list(trades if symbol == "BTC/USDT:USDT" else [])

    monkeypatch.setattr(
        fetcher,
        "_fetch_income",
        types.MethodType(fake_fetch_income, fetcher),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_symbol_trades",
        types.MethodType(fake_fetch_trades, fetcher),
    )

    # Pre-populated cache
    detail_cache: Dict[str, Tuple[str, str]] = {
        "cached-trade-1": ("cached-client-id", "entry_initial_normal_long"),
    }

    events = await fetcher.fetch(
        since_ms=trades[0]["timestamp"] - 1,
        until_ms=trades[0]["timestamp"] + 1,
        detail_cache=detail_cache,
    )

    assert len(events) == 1
    event = events[0]
    assert event["client_order_id"] == "cached-client-id"
    assert event["pb_order_type"] == "entry_initial_normal_long"


# ---------------------------------------------------------------------------
# FillEvent tests
# ---------------------------------------------------------------------------


def test_fill_event_from_dict_requires_fields():
    with pytest.raises(ValueError):
        FillEvent.from_dict({})


def test_fill_event_from_dict_normalises_datetime():
    data = {
        "id": "t1",
        "timestamp": 1_000,
        "symbol": "BTC/USDT",
        "side": "buy",
        "qty": 1.0,
        "price": 10.0,
        "pnl": 0.5,
        "pb_order_type": "entry",
        "position_side": "long",
        "client_order_id": "cid",
    }
    event = FillEvent.from_dict(data)
    expected = (
        datetime.fromtimestamp(data["timestamp"], tz=timezone.utc).isoformat().replace("+00:00", "")
    )
    assert event.datetime == expected
    assert event.side == "buy"
    assert event.position_side == "long"
    assert event.pnl_status == "complete"


def test_fill_event_from_dict_preserves_pending_pnl_status():
    data = {
        "id": "t1",
        "timestamp": 1_000,
        "symbol": "BTC/USDT",
        "side": "sell",
        "qty": -1.0,
        "price": 10.0,
        "pnl": 0.0,
        "pnl_status": "pending",
        "pb_order_type": "close_grid_long",
        "position_side": "long",
        "client_order_id": "cid",
    }
    event = FillEvent.from_dict(data)
    assert event.pnl_status == "pending"
    assert event.pnl_pending is True


def test_fee_policy_uses_reported_quote_fee():
    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        {
            "symbol": "BTC/USDT:USDT",
            "qty": 1.0,
            "price": 1000.0,
            "fees": {"currency": "USDT", "cost": 0.2},
        }
    )

    assert fee_paid == pytest.approx(-0.2)
    assert meta["fee_source"] == fem.FEE_SOURCE_REPORTED_QUOTE
    assert meta["fee_quality"] == fem.FEE_QUALITY_EXACT


def test_fee_policy_uses_scalar_quote_fee():
    for raw_fee, expected in [(0.25, -0.25), ("0.25", -0.25), (-0.05, 0.05)]:
        payload = {
            "symbol": "BTC/USDT:USDT",
            "qty": 1.0,
            "price": 1000.0,
            "fee": raw_fee,
        }

        assert fem.signed_fee_paid_from_payload(payload) == pytest.approx(expected)
        fee_paid, meta = fem._normalize_fee_paid_from_payload(payload)
        assert fee_paid == pytest.approx(expected)
        assert meta["fee_source"] == fem.FEE_SOURCE_REPORTED_QUOTE
        assert meta["fee_quality"] == fem.FEE_QUALITY_EXACT


def test_fee_policy_uses_bitget_fee_detail_fields():
    for raw_fee, expected in [
        ({"feeCoin": "USDT", "fee": "0.01"}, -0.01),
        ({"feeCoin": "USDT", "fee": "-0.02"}, -0.02),
        ({"feeCoin": "USDT", "totalFee": "-0.03"}, -0.03),
    ]:
        fee_paid, meta = fem._normalize_fee_paid_from_payload(
            {
                "symbol": "BTC/USDT:USDT",
                "qty": 1.0,
                "price": 1000.0,
                "fees": [raw_fee],
            }
        )

        assert fee_paid == pytest.approx(expected)
        assert meta["fee_source"] == fem.FEE_SOURCE_REPORTED_QUOTE
        assert meta["fee_quality"] == fem.FEE_QUALITY_EXACT


def test_fee_policy_converts_reported_non_quote_fee_to_quote():
    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        {
            "symbol": "BTC/USDT:USDT",
            "qty": 1.0,
            "price": 1000.0,
            "fees": {"currency": "BNB", "cost": 0.0001},
        },
        conversion_rates={"BNB": 300.0},
    )

    assert fee_paid == pytest.approx(-0.03)
    assert meta["fee_source"] == fem.FEE_SOURCE_REPORTED_CONVERTED
    assert meta["fee_quality"] == fem.FEE_QUALITY_CONVERTED
    assert meta["fee_conversion_source"] == "ticker"


def test_fee_policy_preserves_existing_conversion_metadata():
    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        {
            "symbol": "BTC/USDT:USDT",
            "qty": 1.0,
            "price": 1000.0,
            "fee_paid": -0.03,
            "fee_source": fem.FEE_SOURCE_REPORTED_CONVERTED,
            "fee_quality": fem.FEE_QUALITY_CONVERTED,
            "fee_currency": "BNB",
            "fee_conversion_source": "ticker",
            "pnl_contract": fem.PNL_CONTRACT_CURRENT,
        }
    )

    assert fee_paid == pytest.approx(-0.03)
    assert meta["fee_source"] == fem.FEE_SOURCE_REPORTED_CONVERTED
    assert meta["fee_quality"] == fem.FEE_QUALITY_CONVERTED
    assert meta["fee_conversion_source"] == "ticker"


def test_fee_policy_falls_back_when_mixed_fee_has_unresolved_non_quote():
    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        {
            "symbol": "BTC/USDT:USDT",
            "qty": 1.0,
            "price": 1000.0,
            "fees": [
                {"currency": "USDT", "cost": 0.10},
                {"currency": "BNB", "cost": 0.0001},
            ],
        },
        fallback_fee_fraction=0.0002,
    )

    assert fee_paid == pytest.approx(-0.2)
    assert meta["fee_source"] == fem.FEE_SOURCE_FALLBACK_PCT
    assert meta["fee_quality"] == fem.FEE_QUALITY_FALLBACK
    assert meta["fee_unresolved_non_quote"] is True


def test_fee_policy_falls_back_to_configured_pct_with_contract_multiplier():
    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        {
            "symbol": "BTC/USDT:USDT",
            "qty": 2.0,
            "price": 100.0,
            "c_mult": 10.0,
            "fees": {"currency": "BNB", "cost": 0.0001},
        },
        fallback_fee_fraction=0.0002,
    )

    assert fee_paid == pytest.approx(-0.4)
    assert meta["fee_source"] == fem.FEE_SOURCE_FALLBACK_PCT
    assert meta["fee_notional"] == pytest.approx(2000.0)


def test_fee_policy_zero_fallback_means_net_equals_gross_when_fee_unresolved():
    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        {
            "symbol": "BTC/USDT:USDT",
            "qty": 1.0,
            "price": 1000.0,
            "fees": {"currency": "BNB", "cost": 0.0001},
        },
        fallback_fee_fraction=0.0,
    )

    assert fee_paid == pytest.approx(0.0)
    assert meta["fee_source"] == fem.FEE_SOURCE_FALLBACK_PCT


def test_fee_policy_sanity_replaces_absurd_reported_fee_with_fallback():
    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        {
            "symbol": "BTC/USDT:USDT",
            "qty": 1.0,
            "price": 1000.0,
            "fees": {"currency": "USDT", "cost": 10.0},
        },
        fallback_fee_fraction=0.0002,
        max_abs_fee_fraction=0.001,
    )

    assert fee_paid == pytest.approx(-0.2)
    assert meta["fee_quality"] == fem.FEE_QUALITY_SANITY_REPLACED
    assert meta["fee_ratio"] == pytest.approx(-0.0002)
    assert meta["fee_original_paid"] == pytest.approx(-10.0)
    assert meta["fee_original_ratio"] == pytest.approx(-0.01)
    assert meta["fee_original_source"] == fem.FEE_SOURCE_REPORTED_QUOTE
    assert meta["fee_original_quality"] == fem.FEE_QUALITY_EXACT


def test_fee_policy_sums_coalesced_raw_bybit_notional_before_sanity_check():
    payload = {
        "symbol": "ZEC/USDT:USDT",
        "qty": 4.07,
        "price": 552.0312776412776,
        "fees": {"currency": "USDT", "cost": 0.44935346, "rate": 0.0002},
        "raw": [
            {
                "source": "fetch_my_trades",
                "data": {
                    "info": {
                        "execValue": "44.1448",
                        "execQty": "0.08",
                        "execFee": "0.00882896",
                    }
                },
            },
            {
                "source": "fetch_my_trades",
                "data": {
                    "info": {
                        "execValue": "872.7604",
                        "execQty": "1.58",
                        "execFee": "0.17455208",
                    }
                },
            },
            {
                "source": "fetch_my_trades",
                "data": {
                    "info": {
                        "execValue": "1329.8621",
                        "execQty": "2.41",
                        "execFee": "0.26597242",
                    }
                },
            },
        ],
    }

    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        payload,
        fallback_fee_fraction=0.0002,
        max_abs_fee_fraction=0.001,
    )

    assert fee_paid == pytest.approx(-0.44935346)
    assert meta["fee_source"] == fem.FEE_SOURCE_REPORTED_QUOTE
    assert meta["fee_quality"] == fem.FEE_QUALITY_EXACT
    assert meta["fee_notional"] == pytest.approx(2246.7673)
    assert meta["fee_ratio"] == pytest.approx(-0.0002)


@pytest.mark.asyncio
async def test_fee_policy_rechecks_degraded_cached_bybit_fee_from_raw_entries(tmp_path):
    cached = {
        "id": "exec-a+exec-b+exec-c",
        "timestamp": 1_778_769_802_245,
        "datetime": "2026-05-14T14:43:22.245Z",
        "symbol": "ZEC/USDT:USDT",
        "side": "sell",
        "qty": -4.07,
        "price": 552.0312776412776,
        "pnl": 20.0,
        "fee_paid": -0.00882896,
        "pnl_contract": fem.PNL_CONTRACT_CURRENT,
        "fee_source": fem.FEE_SOURCE_FALLBACK_PCT,
        "fee_quality": fem.FEE_QUALITY_SANITY_REPLACED,
        "fee_currency": "USDT",
        "fee_notional": 44.1448,
        "fee_ratio": -0.0002,
        "pnl_status": "complete",
        "fees": {"currency": "USDT", "cost": 0.44935346, "rate": 0.0002},
        "pb_order_type": "close_grid_long",
        "position_side": "long",
        "client_order_id": "0xabc",
        # This is the stale multiplier shape seen in copied Bybit caches; it
        # was inferred from the first raw child against the aggregate qty.
        "c_mult": 0.01964814068639863,
        "raw": [
            {
                "source": "fetch_my_trades",
                "data": {
                    "info": {
                        "execValue": "44.1448",
                        "execQty": "0.08",
                        "execFee": "0.00882896",
                    }
                },
            },
            {
                "source": "fetch_my_trades",
                "data": {
                    "info": {
                        "execValue": "872.7604",
                        "execQty": "1.58",
                        "execFee": "0.17455208",
                    }
                },
            },
            {
                "source": "fetch_my_trades",
                "data": {
                    "info": {
                        "execValue": "1329.8621",
                        "execQty": "2.41",
                        "execFee": "0.26597242",
                    }
                },
            },
        ],
    }

    manager = FillEventsManager(
        exchange="bybit", user="test", fetcher=_StaticFetcher([]), cache_path=tmp_path
    )
    manager.cache.save([FillEvent.from_dict(cached)])
    await manager.ensure_loaded()
    [event] = manager.get_events()
    assert manager.cache.load() == [event]

    assert event.fee_paid == pytest.approx(-0.44935346)
    assert event.fee_source == fem.FEE_SOURCE_REPORTED_QUOTE
    assert event.fee_quality == fem.FEE_QUALITY_EXACT
    assert event.fee_notional == pytest.approx(2246.7673)
    assert event.fee_ratio == pytest.approx(-0.0002)
    assert event.c_mult == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_fee_policy_warning_dedupes_and_logs_original_sanity_ratio(
    tmp_path: Path, caplog
):
    manager = FillEventsManager(
        exchange="bybit",
        user="fee_user",
        fetcher=_StaticFetcher([]),
        cache_path=tmp_path / "fills",
        fallback_fee_fraction=0.0002,
        max_abs_fee_fraction=0.001,
    )
    raw = {
        "id": "duplicate-fee-event",
        "timestamp": 1_700_000_000_000,
        "symbol": "BTC/USDT:USDT",
        "qty": 1.0,
        "price": 1000.0,
        "fees": {"currency": "USDT", "cost": 10.0},
    }

    caplog.set_level(logging.WARNING, logger=fem.logger.name)
    await manager._apply_fee_policy_to_batch([dict(raw)])
    await manager._apply_fee_policy_to_batch([dict(raw)])

    warnings = [
        record.getMessage()
        for record in caplog.records
        if "fee policy used non-exact fee accounting" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "new_degraded=1" in warnings[0]
    assert "symbols=BTC/USDT:USDT:1" in warnings[0]
    assert "reasons=sanity_replaced:1" in warnings[0]
    assert "id=duplicate-fee-event" in warnings[0]
    assert "ratio=-0.00020000" in warnings[0]
    assert "orig_source=reported_quote" in warnings[0]
    assert "orig_ratio=-0.01000000" in warnings[0]
    assert "orig_paid=-10.00000000" in warnings[0]


def test_fee_policy_does_not_trust_fee_source_none_over_fee_entries():
    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        {
            "symbol": "BTC/USDT:USDT",
            "qty": 1.0,
            "price": 1000.0,
            "fee_paid": 0.0,
            "fee_source": fem.FEE_SOURCE_NONE,
            "fees": {"currency": "USDT", "cost": 0.25},
        },
        fallback_fee_fraction=0.0002,
    )

    assert fee_paid == pytest.approx(-0.25)
    assert meta["fee_source"] == fem.FEE_SOURCE_REPORTED_QUOTE
    assert meta["fee_quality"] == fem.FEE_QUALITY_EXACT


@pytest.mark.asyncio
async def test_fee_conversion_cache_does_not_reuse_stale_fill_age(tmp_path: Path):
    class _TickerApi:
        markets = {"BNB/USDT": {}}

        def __init__(self, ts: int) -> None:
            self.ts = ts
            self.calls = 0

        async def fetch_ticker(self, symbol: str):
            self.calls += 1
            return {"symbol": symbol, "timestamp": self.ts, "last": 300.0}

    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    fetcher = _StaticFetcher([])
    api = _TickerApi(now_ms)
    fetcher.api = api
    manager = FillEventsManager(
        exchange="binance",
        user="user",
        fetcher=fetcher,
        cache_path=tmp_path,
        fee_conversion_max_age_ms=24 * 60 * 60 * 1000,
    )

    assert await manager._fee_conversion_rate("BNB", "USD", now_ms) is None
    assert api.calls == 0

    stale_fill_ts = now_ms - 2 * 24 * 60 * 60 * 1000
    assert await manager._fee_conversion_rate("BNB", "USDT", stale_fill_ts) is None
    assert api.calls == 0

    assert await manager._fee_conversion_rate("BNB", "USDT", now_ms) == pytest.approx(300.0)
    assert api.calls == 1


@pytest.mark.asyncio
async def test_refresh_does_not_persist_out_of_range_fetcher_rows(tmp_path: Path):
    in_range_ts = 1_500
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="user",
        fetcher=_StaticFetcher(
            [
                {
                    "id": "old",
                    "timestamp": 500,
                    "datetime": "",
                    "symbol": "BTC/USDC:USDC",
                    "side": "buy",
                    "qty": 1.0,
                    "price": 100.0,
                    "pnl": 0.0,
                    "fees": {"currency": "USDC", "cost": 0.01},
                    "pb_order_type": "unknown",
                    "position_side": "long",
                    "client_order_id": "",
                },
                {
                    "id": "current",
                    "timestamp": in_range_ts,
                    "datetime": "",
                    "symbol": "BTC/USDC:USDC",
                    "side": "buy",
                    "qty": 1.0,
                    "price": 100.0,
                    "pnl": 0.0,
                    "fees": {"currency": "USDC", "cost": 0.01},
                    "pb_order_type": "unknown",
                    "position_side": "long",
                    "client_order_id": "",
                },
            ]
        ),
        cache_path=tmp_path,
    )

    await manager.refresh(start_ms=1_000, end_ms=2_000)

    loaded = FillEventCache(tmp_path).load()
    assert [event.id for event in loaded] == ["current"]
    assert loaded[0].timestamp == in_range_ts


@pytest.mark.asyncio
async def test_refresh_rejects_malformed_fetcher_rows_without_partial_persist(tmp_path: Path):
    valid_event = {
        "id": "valid",
        "timestamp": 1_500,
        "datetime": "",
        "symbol": "BTC/USDC:USDC",
        "side": "buy",
        "qty": 1.0,
        "price": 100.0,
        "pnl": 0.0,
        "fees": {"currency": "USDC", "cost": 0.01},
        "pb_order_type": "entry_grid_normal_long",
        "position_side": "long",
        "client_order_id": "cid-valid",
    }
    malformed_event = {
        "id": "malformed",
        "timestamp": 1_600,
        "symbol": "BTC/USDC:USDC",
    }
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="user",
        fetcher=_StaticFetcher([valid_event, malformed_event]),
        cache_path=tmp_path,
    )

    with pytest.raises(ValueError, match="malformed fill event"):
        await manager.refresh(start_ms=1_000, end_ms=2_000)

    assert FillEventCache(tmp_path).load() == []
    assert FillEventCache(tmp_path).load_metadata()["last_refresh_ms"] == 0
    assert FillEventCache(tmp_path).get_known_gaps() == []


@pytest.mark.asyncio
async def test_refresh_range_empty_bounded_window_does_not_fetch_unbounded_latest(
    tmp_path: Path,
):
    fetcher = _StaticFetcher(
        [
            {
                "id": "old",
                "timestamp": 500,
                "datetime": "",
                "symbol": "BTC/USDC:USDC",
                "side": "buy",
                "qty": 1.0,
                "price": 100.0,
                "pnl": 0.0,
                "fees": {"currency": "USDC", "cost": 0.01},
                "pb_order_type": "unknown",
                "position_side": "long",
                "client_order_id": "",
            }
        ]
    )
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="user",
        fetcher=fetcher,
        cache_path=tmp_path,
    )

    await manager.refresh_range(start_ms=1_000, end_ms=2_000)

    assert fetcher.calls == [(1_000, 2_000)]
    assert FillEventCache(tmp_path).load() == []
    assert FillEventCache(tmp_path).load_metadata()["last_refresh_ms"] == 0


@pytest.mark.asyncio
async def test_refresh_range_bounded_history_preserves_refresh_checkpoint_with_fills(
    tmp_path: Path,
):
    checkpoint_ms = 777
    event = {
        "id": "historical",
        "timestamp": 1_500,
        "datetime": "",
        "symbol": "BTC/USDC:USDC",
        "side": "buy",
        "qty": 1.0,
        "price": 100.0,
        "pnl": 0.0,
        "fees": {"currency": "USDC", "cost": 0.01},
        "pb_order_type": "entry_grid_normal_long",
        "position_side": "long",
        "client_order_id": "cid-historical",
    }
    cache = FillEventCache(tmp_path)
    cache.save_metadata({"last_refresh_ms": checkpoint_ms})
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="user",
        fetcher=_StaticFetcher([event]),
        cache_path=tmp_path,
    )

    await manager.refresh_range(start_ms=1_000, end_ms=2_000)

    assert [item.id for item in cache.load()] == ["historical"]
    metadata = manager.cache.load_metadata()
    assert metadata["last_refresh_ms"] == checkpoint_ms
    assert metadata["newest_event_ts"] == 1_500


@pytest.mark.asyncio
async def test_refresh_for_lookback_bounded_history_preserves_refresh_checkpoint(
    tmp_path: Path,
):
    checkpoint_ms = 777
    cache = FillEventCache(tmp_path)
    cache.save_metadata({"last_refresh_ms": checkpoint_ms})
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="user",
        fetcher=_StaticFetcher([]),
        cache_path=tmp_path,
    )

    completed = await manager.refresh_for_lookback(start_ms=1_000, end_ms=2_000)

    assert completed is True
    assert manager.fetcher.calls == [(1_000, 2_000)]
    assert manager.cache.load_metadata()["last_refresh_ms"] == checkpoint_ms


# ---------------------------------------------------------------------------
# Cache tests
# ---------------------------------------------------------------------------


def test_fill_event_cache_roundtrip(tmp_path: Path):
    cache_dir = tmp_path / "fills"
    cache = FillEventCache(cache_dir)

    events = [
        FillEvent.from_dict(
            dict(
                id="t1",
                timestamp=1_700_000_000_000,
                datetime="",
                symbol="A/B",
                side="buy",
                qty=1,
                price=2,
                pnl=0.0,
                c_mult=10.0,
                pb_order_type="entry",
                position_side="long",
                client_order_id="cid1",
            )
        ),
        FillEvent.from_dict(
            dict(
                id="t0",
                timestamp=1_700_086_400_000,
                datetime="",
                symbol="A/B",
                side="sell",
                qty=1,
                price=2,
                pnl=0.0,
                pb_order_type="close",
                position_side="short",
                client_order_id="cid2",
            )
        ),
    ]

    cache.save(events)
    daily_files = sorted(p.name for p in cache_dir.glob("*.json") if p.name != "metadata.json")
    assert daily_files == ["2023-11-14.json", "2023-11-15.json"]

    loaded = cache.load()
    assert [ev.id for ev in loaded] == ["t1", "t0"]
    assert loaded[0].c_mult == pytest.approx(10.0)


def test_fill_event_cache_rejects_malformed_current_contract_record(tmp_path: Path):
    cache_dir = tmp_path / "fills"
    cache_dir.mkdir()
    (cache_dir / "metadata.json").write_text(
        json.dumps({"pnl_contract": fem.PNL_CONTRACT_CURRENT}),
        encoding="utf-8",
    )
    (cache_dir / "2026-02-02.json").write_text(
        json.dumps([{"id": "broken", "pnl_contract": fem.PNL_CONTRACT_CURRENT}]),
        encoding="utf-8",
    )

    with pytest.raises(FillEventCacheContractError, match="malformed"):
        FillEventCache(cache_dir).load()


def test_fill_event_cache_malformed_record_omits_exception_value(
    tmp_path: Path, monkeypatch
):
    cache_dir = tmp_path / "fills"
    cache_dir.mkdir()
    (cache_dir / "metadata.json").write_text(
        json.dumps({"pnl_contract": fem.PNL_CONTRACT_CURRENT}),
        encoding="utf-8",
    )
    (cache_dir / "2026-02-02.json").write_text(
        json.dumps([{"pnl_contract": fem.PNL_CONTRACT_CURRENT}]),
        encoding="utf-8",
    )
    secret = "signature=malformed-record-secret"

    def fail_from_dict(_raw):
        raise RuntimeError(secret)

    monkeypatch.setattr(FillEvent, "from_dict", fail_from_dict)

    with pytest.raises(FillEventCacheContractError) as exc_info:
        FillEventCache(cache_dir).load()

    assert "malformed" in str(exc_info.value)
    assert "error_type=RuntimeError" in str(exc_info.value)
    assert secret not in str(exc_info.value)


def test_fill_event_cache_rejects_unreadable_current_contract_day(tmp_path: Path):
    cache_dir = tmp_path / "fills"
    cache_dir.mkdir()
    (cache_dir / "metadata.json").write_text(
        json.dumps({"pnl_contract": fem.PNL_CONTRACT_CURRENT}),
        encoding="utf-8",
    )
    (cache_dir / "2026-02-01.json").write_text(
        json.dumps(
            [
                {
                    "id": "good",
                    "timestamp": 1_700_000_000_000,
                    "datetime": "",
                    "symbol": "BTC/USDT:USDT",
                    "side": "buy",
                    "qty": 1.0,
                    "price": 100.0,
                    "pnl": 0.0,
                    "pb_order_type": "entry",
                    "position_side": "long",
                    "client_order_id": "cid",
                    "pnl_contract": fem.PNL_CONTRACT_CURRENT,
                }
            ]
        ),
        encoding="utf-8",
    )
    (cache_dir / "2026-02-02.json").write_text("{broken json", encoding="utf-8")

    with pytest.raises(FillEventCacheContractError, match="unreadable"):
        FillEventCache(cache_dir).load()


def test_fill_event_cache_read_failure_omits_exception_value(
    tmp_path: Path, monkeypatch, caplog
):
    cache_dir = tmp_path / "fills"
    cache_dir.mkdir()
    (cache_dir / "metadata.json").write_text(
        json.dumps({"pnl_contract": fem.PNL_CONTRACT_CURRENT}),
        encoding="utf-8",
    )
    (cache_dir / "2026-02-02.json").write_text("[]", encoding="utf-8")
    secret = "api_key=cache-read-secret"

    class _CacheReadError(RuntimeError):
        pass

    original_load = fem.json.load

    def fail_day_file(fh):
        if Path(fh.name).name == "metadata.json":
            return original_load(fh)
        raise _CacheReadError(secret)

    monkeypatch.setattr(fem.json, "load", fail_day_file)

    with caplog.at_level(logging.WARNING, logger=fem.logger.name):
        with pytest.raises(FillEventCacheContractError) as exc_info:
            FillEventCache(cache_dir).load()

    assert "error_type=RuntimeError" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, _CacheReadError)
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in str(exc_info.value)
    assert secret not in caplog.text


def test_fill_event_cache_metadata_failure_omits_exception_value(
    tmp_path: Path, monkeypatch, caplog
):
    cache_dir = tmp_path / "fills"
    cache_dir.mkdir()
    (cache_dir / "metadata.json").write_text("{}", encoding="utf-8")
    secret = "token=cache-metadata-secret"

    def fail_metadata(_fh):
        raise RuntimeError(secret)

    monkeypatch.setattr(fem.json, "load", fail_metadata)

    with caplog.at_level(logging.WARNING, logger=fem.logger.name):
        metadata = FillEventCache(cache_dir).load_metadata()

    assert metadata["history_scope"] == "unknown"
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text


@pytest.mark.asyncio
async def test_fill_event_cache_rejects_legacy_missing_pnl_contract(tmp_path: Path):
    cache_dir = tmp_path / "legacy_contract"
    cache_dir.mkdir()
    legacy_payload = [
        {
            "id": "legacy-entry",
            "timestamp": 1_700_000_000_000,
            "datetime": "",
            "symbol": "TON/USDT:USDT",
            "side": "buy",
            "qty": 1.0,
            "price": 10.0,
            "pnl": -0.01,
            "fees": {"currency": "USDT", "cost": 0.01},
            "pb_order_type": "entry_grid_long",
            "position_side": "long",
            "client_order_id": "cid-legacy",
            "raw": [],
        }
    ]
    (cache_dir / "2023-11-14.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=cache_dir,
        max_abs_fee_fraction=1.0,
    )

    with pytest.raises(FillEventCacheContractError, match="legacy or missing pnl_contract"):
        await manager.ensure_loaded()


@pytest.mark.asyncio
async def test_doctor_reports_unsupported_legacy_cache_without_raising(tmp_path: Path):
    cache_dir = tmp_path / "unsupported_legacy_contract"
    cache_dir.mkdir()
    legacy_payload = [
        {
            "id": "legacy-bitget-entry",
            "timestamp": 1_700_000_000_000,
            "datetime": "",
            "symbol": "TON/USDT:USDT",
            "side": "buy",
            "qty": 1.0,
            "price": 10.0,
            "pnl": 0.0,
            "fees": {"currency": "USDT", "cost": 0.01},
            "pb_order_type": "entry_grid_long",
            "position_side": "long",
            "client_order_id": "cid-legacy",
            "raw": [],
        }
    ]
    (cache_dir / "2023-11-14.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    manager = FillEventsManager(
        exchange="bitget",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=cache_dir,
        max_abs_fee_fraction=1.0,
    )

    report = await manager.run_doctor(auto_repair=True)

    assert report["legacy_contract"] is True
    assert report["unsupported_legacy_contract"] is False
    assert report["repaired"] is True
    assert report["action"] == "quarantine_legacy_files"
    assert report["legacy_files_quarantined"] == 1
    assert report["backup_path"]
    assert report["anomaly_events"] == 1
    assert report["anomaly_examples"] == ["legacy-bitget-entry"]
    assert report["anomaly_events_after"] == 0
    assert FillEventCache(cache_dir).load() == []


def test_doctor_cache_read_failure_omits_exception_value(
    tmp_path: Path, monkeypatch, caplog
):
    cache_dir = tmp_path / "doctor_read_failure"
    cache_dir.mkdir()
    (cache_dir / "2023-11-14.json").write_text("[]", encoding="utf-8")
    secret = "api_key=doctor-secret"

    def fail_load(_fh):
        raise RuntimeError(secret)

    monkeypatch.setattr(fem.json, "load", fail_load)

    with caplog.at_level(logging.WARNING, logger=fem.logger.name):
        result = FillEventCache(cache_dir).quarantine_legacy_record_files()

    assert result == {"backup_path": None, "moved_files": []}
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text


@pytest.mark.asyncio
async def test_doctor_quarantines_only_legacy_files_for_mixed_current_cache(tmp_path: Path):
    cache_dir = tmp_path / "mixed_legacy_contract"
    cache_dir.mkdir()
    legacy_payload = [
        {
            "id": "legacy-hl-entry",
            "timestamp": 1_700_000_000_000,
            "datetime": "",
            "symbol": "ETH/USDC:USDC",
            "side": "buy",
            "qty": 1.0,
            "price": 100.0,
            "pnl": 0.0,
            "fees": {"currency": "USDC", "cost": 0.01},
            "pb_order_type": "entry_grid_long",
            "position_side": "long",
            "client_order_id": "cid-legacy",
            "raw": [],
        }
    ]
    current_payload = [
        {
            "id": "current-hl-entry",
            "source_ids": ["current-hl-entry"],
            "timestamp": 1_700_086_400_000,
            "datetime": "",
            "symbol": "ETH/USDC:USDC",
            "side": "buy",
            "qty": 1.0,
            "price": 100.0,
            "pnl": 0.0,
            "fee_paid": -0.01,
            "pnl_contract": fem.PNL_CONTRACT_CURRENT,
            "fee_source": fem.FEE_SOURCE_REPORTED_QUOTE,
            "fee_quality": fem.FEE_QUALITY_EXACT,
            "fee_currency": "USDC",
            "fee_conversion_source": "same_currency",
            "fee_notional": 100.0,
            "fee_ratio": -0.0001,
            "fees": {"currency": "USDC", "cost": 0.01},
            "pb_order_type": "entry_grid_long",
            "position_side": "long",
            "client_order_id": "cid-current",
            "raw": [],
        }
    ]
    (cache_dir / "2023-11-14.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    (cache_dir / "2023-11-15.json").write_text(json.dumps(current_payload), encoding="utf-8")
    (cache_dir / "metadata.json").write_text(
        json.dumps({"pnl_contract": fem.PNL_CONTRACT_CURRENT}),
        encoding="utf-8",
    )
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=cache_dir,
    )

    report = await manager.run_doctor(auto_repair=True)

    assert report["repaired"] is True
    assert report["action"] == "quarantine_legacy_files"
    assert report["legacy_files_quarantined"] == 1
    assert not (cache_dir / "2023-11-14.json").exists()
    assert (cache_dir / "2023-11-15.json").exists()
    backup = Path(str(report["backup_path"]))
    assert (backup / "2023-11-14.json").exists()
    assert [ev.id for ev in FillEventCache(cache_dir).load()] == ["current-hl-entry"]


@pytest.mark.asyncio
async def test_ensure_loaded_persists_repaired_hyperliquid_fee_notional(tmp_path: Path):
    cache_dir = tmp_path / "stale_hyperliquid_current"
    cache_dir.mkdir()
    stale_payload = [
        {
            "id": "tid-a",
            "source_ids": ["tid-a"],
            "timestamp": 1_700_000_000_000,
            "datetime": "",
            "symbol": "SUI/USDC:USDC",
            "side": "sell",
            "qty": -335.6,
            "price": 1.0846,
            "pnl": -9.796164,
            "fee_paid": -0.021344928,
            "pnl_contract": fem.PNL_CONTRACT_CURRENT,
            "fee_source": fem.FEE_SOURCE_FALLBACK_PCT,
            "fee_quality": fem.FEE_QUALITY_SANITY_REPLACED,
            "fee_currency": "USDC",
            "fee_conversion_source": "same_currency",
            "fee_notional": 106.72464,
            "fee_ratio": -0.0002,
            "pnl_status": "complete",
            "pnl_source": fem.PNL_SOURCE_AUTHORITATIVE,
            "fees": {"currency": "USDC", "cost": 0.163796},
            "pb_order_type": "close_auto_reduce_wel_long",
            "position_side": "long",
            "client_order_id": "0xabc",
            "c_mult": 1.0,
            "raw": [
                {
                    "source": "legacy",
                    "data": {
                        "cost": 106.72464,
                        "fee": {"currency": "USDC", "cost": 0.048026},
                    },
                },
                {
                    "source": "legacy",
                    "data": {
                        "cost": 257.26712,
                        "fee": {"currency": "USDC", "cost": 0.11577},
                    },
                },
            ],
        }
    ]
    (cache_dir / "2023-11-14.json").write_text(json.dumps(stale_payload), encoding="utf-8")
    (cache_dir / "metadata.json").write_text(
        json.dumps({"pnl_contract": fem.PNL_CONTRACT_CURRENT}),
        encoding="utf-8",
    )
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=cache_dir,
    )

    await manager.ensure_loaded()

    repaired_payload = json.loads((cache_dir / "2023-11-14.json").read_text(encoding="utf-8"))
    repaired = repaired_payload[0]
    assert repaired["fee_source"] == fem.FEE_SOURCE_REPORTED_QUOTE
    assert repaired["fee_quality"] == fem.FEE_QUALITY_EXACT
    assert repaired["fee_paid"] == pytest.approx(-0.163796)
    assert repaired["fee_notional"] == pytest.approx(363.99176)
    assert repaired["fee_ratio"] == pytest.approx(-0.00044999919778403776)


@pytest.mark.asyncio
async def test_doctor_repairs_metadata_only_legacy_cache_for_any_exchange(tmp_path: Path):
    cache_dir = tmp_path / "metadata_only_legacy"
    cache_dir.mkdir()
    event = _kucoin_manager_fill(
        "current-row",
        1_700_000_000_000,
        side="buy",
        qty=1.0,
        price=10.0,
        fees={"currency": "USDT", "cost": 0.1},
    )
    event["pnl_contract"] = fem.PNL_CONTRACT_CURRENT
    event["fee_paid"] = -0.1
    (cache_dir / "2023-11-14.json").write_text(json.dumps([event]), encoding="utf-8")
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=cache_dir,
    )

    report = await manager.run_doctor(auto_repair=True)

    assert report["legacy_contract"] is True
    assert report["repaired"] is True
    assert FillEventCache(cache_dir).load_metadata()["pnl_contract"] == fem.PNL_CONTRACT_CURRENT
    assert [ev.id for ev in FillEventCache(cache_dir).load()] == ["current-row"]


@pytest.mark.asyncio
@pytest.mark.parametrize("incomplete_aggregate", [False, True])
async def test_hyperliquid_metadata_repair_reloads_current_contract_cache(
    tmp_path: Path,
    incomplete_aggregate: bool,
):
    late_add, close = _hyperliquid_same_millisecond_events()
    early_add = deepcopy(late_add)
    early_add["id"] = "early-add"
    early_add["qty"] = 2.0
    early_add["price"] = 53.0
    early_raw = early_add["raw"][0]["data"]
    early_raw.update({"id": "early-add", "amount": 2.0, "price": 53.0})
    early_raw["info"].update(
        {
            "tid": "early-add",
            "sz": "2.0",
            "px": "53.0",
            "startPosition": "651.21",
        }
    )
    components = [early_add, close, late_add]
    for event in components:
        event.update(
            {
                "source_ids": [event["id"]],
                "datetime": "",
                "fee_paid": -0.01,
                "pnl_contract": fem.PNL_CONTRACT_CURRENT,
                "fee_source": fem.FEE_SOURCE_REPORTED_QUOTE,
                "fee_quality": fem.FEE_QUALITY_EXACT,
                "fee_currency": "USDC",
                "fee_conversion_source": "same_currency",
                "fee_notional": abs(event["qty"]) * event["price"],
                "fee_ratio": -0.01 / (abs(event["qty"]) * event["price"]),
                "pnl_status": "complete",
                "pnl_source": fem.PNL_SOURCE_AUTHORITATIVE,
                "fees": {"currency": "USDC", "cost": 0.01},
                "pb_order_type": "unknown",
                "client_order_id": "",
                "c_mult": 1.0,
            }
        )
        raw_trade = event["raw"][0]["data"]
        raw_trade.update(
            {
                "timestamp": event["timestamp"],
                "symbol": event["symbol"],
                "fee": {"currency": "USDC", "cost": 0.01},
            }
        )
    cache_dir = tmp_path / "metadata_only_hyperliquid_aggregate"
    cache_dir.mkdir()
    legacy_coalesced = fem._coalesce_events([early_add, late_add, close])
    if incomplete_aggregate:
        legacy_coalesced[0]["raw"] = legacy_coalesced[0]["raw"][:1]
    (cache_dir / f"{fem._day_key(components[0]['timestamp'])}.json").write_text(
        json.dumps(legacy_coalesced),
        encoding="utf-8",
    )
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=cache_dir,
    )

    report = await manager.run_doctor(auto_repair=True)

    if incomplete_aggregate:
        assert report["repaired"] is False
        assert report["action"] == "rebuild_cache"
        assert report["normalization_error_type"] == "RuntimeError"
        assert manager.get_events() == []
        return

    assert report["repaired"] is True
    expected_ids = ["early-add", close["id"], late_add["id"]]
    assert [event.id for event in manager.get_events()] == expected_ids
    assert [event.id for event in FillEventCache(cache_dir).load()] == expected_ids
    assert manager.get_events()[-1].psize == pytest.approx(655.06)
    expected_pprice = ((653.02 * 56.2462) + (2.04 * 54.439)) / 655.06
    assert manager.get_events()[-1].pprice == pytest.approx(expected_pprice)


def test_fill_event_cache_quarantine_for_rebuild_moves_legacy_payload(tmp_path: Path):
    cache_dir = tmp_path / "fills"
    cache_dir.mkdir()
    (cache_dir / "2023-11-14.json").write_text("[]", encoding="utf-8")
    cache = FillEventCache(cache_dir)

    quarantined = cache.quarantine_for_rebuild(reason="legacy pnl contract")

    assert quarantined is not None
    quarantine_path = Path(str(quarantined))
    assert quarantine_path.exists()
    assert (quarantine_path / "2023-11-14.json").exists()
    assert cache_dir.exists()
    assert list(cache_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_kucoin_doctor_repairs_legacy_contract_with_backup(tmp_path: Path):
    cache_dir = tmp_path / "legacy_repair"
    cache_dir.mkdir()
    ts = 1_700_000_000_000
    legacy_payload = [
        _kucoin_manager_fill(
            "legacy-entry",
            ts,
            side="buy",
            qty=1.0,
            price=10.0,
            fees={"currency": "USDT", "cost": 0.1},
        ),
        _kucoin_manager_fill(
            "legacy-close",
            ts + 60_000,
            side="sell",
            qty=-1.0,
            price=12.0,
            fees={"currency": "USDT", "cost": 0.2},
        ),
    ]
    legacy_payload[0]["pnl"] = -0.1
    legacy_payload[1]["pnl"] = 1.7
    (cache_dir / "2023-11-14.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=cache_dir,
        max_abs_fee_fraction=1.0,
    )

    report = await manager.run_doctor(auto_repair=True)

    assert report["legacy_contract"] is True
    assert report["repaired"] is True
    assert report["backup_path"]
    assert Path(str(report["backup_path"])).exists()
    repaired = FillEventCache(cache_dir).load()
    by_id = {event.id: event for event in repaired}
    assert by_id["legacy-entry"].pnl == pytest.approx(0.0)
    assert by_id["legacy-entry"].fee_paid == pytest.approx(-0.1)
    assert by_id["legacy-close"].pnl == pytest.approx(2.0)
    assert by_id["legacy-close"].fee_paid == pytest.approx(-0.2)


@pytest.mark.asyncio
async def test_kucoin_doctor_clean_cache_does_not_report_repaired(tmp_path: Path):
    cache_dir = tmp_path / "clean_kucoin"
    cache_dir.mkdir()
    event = _kucoin_manager_fill(
        "clean-entry",
        1_700_000_000_000,
        side="buy",
        qty=1.0,
        price=10.0,
        fees={"currency": "USDT", "cost": 0.1},
    )
    event["pnl_contract"] = fem.PNL_CONTRACT_CURRENT
    event["fee_paid"] = -0.1
    (cache_dir / "2023-11-14.json").write_text(json.dumps([event]), encoding="utf-8")
    (cache_dir / "metadata.json").write_text(
        json.dumps({"pnl_contract": fem.PNL_CONTRACT_CURRENT}),
        encoding="utf-8",
    )
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=cache_dir,
    )

    report = await manager.run_doctor(auto_repair=False)

    assert report["anomaly_events"] == 0
    assert report["repaired"] is False


@pytest.mark.asyncio
async def test_kucoin_doctor_repair_applies_contract_multiplier(tmp_path: Path):
    cache_dir = tmp_path / "legacy_repair_c_mult"
    cache_dir.mkdir()
    ts = 1_700_000_000_000
    legacy_payload = [
        _kucoin_manager_fill(
            "legacy-entry",
            ts,
            side="buy",
            qty=1.0,
            price=10.0,
            fees={"currency": "USDT", "cost": 0.1},
        ),
        _kucoin_manager_fill(
            "legacy-close",
            ts + 60_000,
            side="sell",
            qty=-1.0,
            price=12.0,
            fees={"currency": "USDT", "cost": 0.2},
        ),
    ]
    for row in legacy_payload:
        row["c_mult"] = 5.0
    (cache_dir / "2023-11-14.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=cache_dir,
        max_abs_fee_fraction=1.0,
    )

    report = await manager.run_doctor(auto_repair=True)

    assert report["repaired"] is True
    repaired = FillEventCache(cache_dir).load()
    by_id = {event.id: event for event in repaired}
    assert by_id["legacy-entry"].c_mult == pytest.approx(5.0)
    assert by_id["legacy-close"].c_mult == pytest.approx(5.0)
    assert by_id["legacy-close"].pnl == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# BitgetFetcher tests
# ---------------------------------------------------------------------------


def test_fill_events_manager_custom_id_decode_does_not_return_raw_id():
    assert custom_id_to_snake("external-order-without-passivbot-marker") == "unknown"
    assert custom_id_to_snake("12345678") == "unknown"


@pytest.mark.asyncio
async def test_bitget_fetcher_rejects_ambiguous_side_payload(monkeypatch):
    fills = [
        [
            {
                "tradeId": "tid-ambiguous",
                "orderId": "oid-ambiguous",
                "cTime": "1000",
                "symbol": "BTCUSDT",
                "side": "buy",
                "baseVolume": "0.1",
                "price": "10",
                "profit": "0",
            }
        ]
    ]
    api = _FakeBitgetAPI(fills)
    resolver = lambda s: f"{s[:-4]}/USDT:USDT" if s and s.endswith("USDT") else s
    fetcher = BitgetFetcher(api, symbol_resolver=resolver)

    with pytest.raises(ValueError, match="cannot infer Bitget fill side/position_side"):
        await fetcher.fetch(since_ms=500, until_ms=2000, detail_cache={})


@pytest.mark.asyncio
async def test_fill_events_cli_prepares_bitget_uta_fetcher_mode():
    class _Bot:
        exchange = "bitget"

        def __init__(self):
            self.cca = types.SimpleNamespace(options={})
            self.detect_calls = 0

        async def _detect_account_mode(self):
            self.detect_calls += 1
            self.cca.options["uta"] = True

    bot = _Bot()

    await fem._prepare_cli_fetcher_bot(bot)
    fetcher = fem._build_fetcher_for_bot(bot, ["BTC"])

    assert bot.detect_calls == 1
    assert isinstance(fetcher, BitgetFetcher)
    assert fetcher.api.options["uta"] is True


@pytest.mark.asyncio
async def test_fill_events_cli_prepare_skips_non_bitget_bot():
    class _Bot:
        exchange = "binance"

        async def _detect_account_mode(self):
            raise AssertionError("non-Bitget CLI fetchers must not probe Bitget UTA mode")

    await fem._prepare_cli_fetcher_bot(_Bot())


@pytest.mark.asyncio
async def test_bitget_fetcher_enriches_and_deduplicates(monkeypatch):
    fills = [
        [
            {
                "tradeId": "tid-1",
                "orderId": "oid-1",
                "cTime": "1000",
                "symbol": "BTCUSDT",
                "tradeSide": "open",
                "posMode": "hedge_mode",
                "side": "buy",
                "baseVolume": "0.1",
                "price": "10",
                "profit": "1",
            },
            {
                "tradeId": "tid-2",
                "orderId": "oid-1",
                "cTime": "1500",
                "symbol": "BTCUSDT",
                "tradeSide": "close",
                "posMode": "hedge_mode",
                "side": "sell",
                "baseVolume": "0.1",
                "price": "11",
                "profit": "-0.5",
            },
        ],
        [],
    ]
    api = _FakeBitgetAPI(fills)
    api.add_detail("oid-1", "0xabc")
    clock = _Clock(start_ms=0)

    async def fake_sleep(seconds: float):
        clock.advance(int(seconds * 1000))

    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda value: value)
    monkeypatch.setattr("src.fill_events_manager.asyncio.sleep", fake_sleep)

    resolver = lambda s: f"{s[:-4]}/USDT:USDT" if s and s.endswith("USDT") else s

    fetcher = BitgetFetcher(
        api,
        history_limit=2,
        detail_calls_per_minute=2,
        now_func=clock.now_ms,
        symbol_resolver=resolver,
    )

    detail_cache = {}
    batches: List[List[Dict[str, object]]] = []
    events = await fetcher.fetch(
        since_ms=500,
        until_ms=2000,
        detail_cache=detail_cache,
        on_batch=batches.append,
    )
    assert [ev["id"] for ev in events] == ["tid-1", "tid-2"]
    assert all(ev["client_order_id"] == "0xabc" for ev in events)
    assert all(ev["pb_order_type"] == "0xabc" for ev in events)
    assert all(ev["symbol"].endswith(":USDT") for ev in events)
    assert api.detail_calls, "Expected detail endpoint to be called"
    assert len(batches) == 1
    assert [ev["id"] for ev in batches[0]] == ["tid-1", "tid-2"]


@pytest.mark.asyncio
async def test_bitget_fetcher_maps_hedge_bare_close_sides(monkeypatch):
    fills = [
        [
            {
                "tradeId": "tid-close-short",
                "orderId": "oid-close-short",
                "cTime": "1000",
                "symbol": "BTCUSDT",
                "tradeSide": "close",
                "posMode": "hedge_mode",
                "side": "sell",
                "baseVolume": "0.1",
                "price": "10",
                "profit": "1",
            },
            {
                "tradeId": "tid-close-long",
                "orderId": "oid-close-long",
                "cTime": "1001",
                "symbol": "BTCUSDT",
                "tradeSide": "close",
                "posMode": "hedge_mode",
                "side": "buy",
                "baseVolume": "0.1",
                "price": "10",
                "profit": "1",
            },
        ]
    ]
    api = _FakeBitgetAPI(fills)
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda value: value)
    resolver = lambda s: f"{s[:-4]}/USDT:USDT" if s and s.endswith("USDT") else s
    fetcher = BitgetFetcher(api, symbol_resolver=resolver)

    events = await fetcher.fetch(
        since_ms=500,
        until_ms=2000,
        detail_cache={
            "tid-close-short": ("client-short", "close_grid_short"),
            "tid-close-long": ("client-long", "close_grid_long"),
        },
    )

    by_id = {event["id"]: event for event in events}
    assert by_id["tid-close-short"]["side"] == "buy"
    assert by_id["tid-close-short"]["position_side"] == "short"
    assert by_id["tid-close-long"]["side"] == "sell"
    assert by_id["tid-close-long"]["position_side"] == "long"


@pytest.mark.asyncio
async def test_bitget_fetcher_preserves_signed_fee_detail(monkeypatch):
    fills = [
        [
            {
                "tradeId": "tid-fee",
                "orderId": "oid-fee",
                "cTime": "1000",
                "symbol": "XLMUSDT",
                "tradeSide": "open",
                "posMode": "hedge_mode",
                "side": "buy",
                "baseVolume": "174",
                "price": "0.22375",
                "profit": "0",
                "feeDetail": [
                    {
                        "feeCoin": "USDT",
                        "totalFee": "-0.0077865",
                        "totalDeductionFee": "0",
                    }
                ],
            }
        ]
    ]
    api = _FakeBitgetAPI(fills)
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda value: value)
    resolver = lambda s: f"{s[:-4]}/USDT:USDT" if s and s.endswith("USDT") else s
    fetcher = BitgetFetcher(api, symbol_resolver=resolver)

    events = await fetcher.fetch(
        since_ms=500,
        until_ms=2000,
        detail_cache={"tid-fee": ("client", "entry_grid_long")},
    )

    assert len(events) == 1
    fee_paid, meta = fem._normalize_fee_paid_from_payload(events[0])
    assert fee_paid == pytest.approx(-0.0077865)
    assert meta["fee_source"] == fem.FEE_SOURCE_REPORTED_QUOTE
    assert meta["fee_quality"] == fem.FEE_QUALITY_EXACT


@pytest.mark.asyncio
async def test_bitget_fetcher_paginates_across_sparse_history(monkeypatch):
    day = 24 * 60 * 60 * 1000
    recent = [
        {
            "tradeId": "tid-new-1",
            "orderId": "oid-new-1",
            "cTime": str(210 * day),
            "symbol": "BTCUSDT",
            "tradeSide": "open",
            "posMode": "hedge_mode",
            "side": "buy",
            "baseVolume": "0.1",
            "price": "10",
            "profit": "0",
        },
        {
            "tradeId": "tid-new-2",
            "orderId": "oid-new-2",
            "cTime": str(209 * day),
            "symbol": "BTCUSDT",
            "tradeSide": "open",
            "posMode": "hedge_mode",
            "side": "sell",
            "baseVolume": "0.1",
            "price": "11",
            "profit": "0",
        },
    ]
    sparse = [
        {
            "tradeId": "tid-gap",
            "orderId": "oid-gap",
            "cTime": str(150 * day),
            "symbol": "BTCUSDT",
            "tradeSide": "open",
            "posMode": "hedge_mode",
            "side": "buy",
            "baseVolume": "0.05",
            "price": "9",
            "profit": "0",
        }
    ]
    older = [
        {
            "tradeId": "tid-old",
            "orderId": "oid-old",
            "cTime": str(20 * day),
            "symbol": "BTCUSDT",
            "tradeSide": "open",
            "posMode": "hedge_mode",
            "side": "sell",
            "baseVolume": "0.2",
            "price": "8",
            "profit": "-1",
        }
    ]
    raw_batches = [recent, sparse, older]

    class SparseApi(_FakeBitgetAPI):
        async def private_mix_get_v2_mix_order_fill_history(self, params):
            self.history_calls.append(dict(params))
            rows = [row for batch in raw_batches for row in batch
                    if params["startTime"] <= int(row["cTime"]) <= params["endTime"]]
            return {"code": "00000", "data": {"fillList": rows}}

    api = SparseApi([])

    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda value: value)

    resolver = lambda s: f"{s[:-4]}/USDT:USDT" if s and s.endswith("USDT") else s

    detail_cache = {
        entry["tradeId"]: (f"client-{entry['tradeId']}", f"type-{entry['tradeId']}")
        for bucket in raw_batches
        for entry in bucket
        if entry
    }

    start = 10 * day
    end = 220 * day

    fetcher = BitgetFetcher(
        api,
        history_limit=100,
        detail_calls_per_minute=5,
        now_func=lambda: end,
        symbol_resolver=resolver,
    )

    events = await fetcher.fetch(
        since_ms=start,
        until_ms=end,
        detail_cache=detail_cache,
        on_batch=None,
    )
    ids = [ev["id"] for ev in events]
    assert set(ids) == {row["tradeId"] for batch in raw_batches for row in batch}
    assert api.history_calls[-1]["startTime"] == start
    assert all(older_call["endTime"] == recent_call["startTime"] - 1
               for recent_call, older_call in zip(api.history_calls, api.history_calls[1:]))


@pytest.mark.asyncio
async def test_bitget_fetcher_handles_empty_batches(monkeypatch):
    day = 24 * 60 * 60 * 1000
    gap_batches = [
        [],
        [
            {
                "tradeId": "tid-gap-old",
                "orderId": "oid-gap-old",
                "cTime": str(12 * day),
                "symbol": "BTCUSDT",
                "tradeSide": "open",
                "posMode": "hedge_mode",
                "side": "buy",
                "baseVolume": "0.1",
                "price": "10",
                "profit": "0",
            }
        ],
        [],
    ]
    api = _FakeBitgetAPI([list(batch) for batch in gap_batches])
    resolver = lambda s: f"{s[:-4]}/USDT:USDT" if s and s.endswith("USDT") else s
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda value: value)

    fetcher = BitgetFetcher(
        api,
        history_limit=2,
        detail_calls_per_minute=5,
        now_func=lambda: 20 * day,
        symbol_resolver=resolver,
    )

    events = await fetcher.fetch(
        since_ms=10 * day,
        until_ms=20 * day,
        detail_cache={},
        on_batch=None,
    )

    assert any(ev["id"] == "tid-gap-old" for ev in events)
    assert len(api.history_calls) >= 2


@pytest.mark.asyncio
async def test_bitget_fetcher_reuses_detail_cache(monkeypatch):
    fills = [
        [
            {
                "tradeId": "tid-3",
                "orderId": "oid-3",
                "cTime": "3000",
                "symbol": "ETHUSDT",
                "tradeSide": "open",
                "posMode": "hedge_mode",
                "side": "buy",
                "baseVolume": "1",
                "price": "100",
                "profit": "0",
            }
        ]
    ]
    api = _FakeBitgetAPI(fills)
    clock = _Clock(start_ms=5000)

    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda value: value)

    async def noop_sleep(_):
        return None

    monkeypatch.setattr("src.fill_events_manager.asyncio.sleep", noop_sleep)

    resolver = lambda s: f"{s[:-4]}/USDT:USDT" if s and s.endswith("USDT") else s

    fetcher = BitgetFetcher(
        api,
        history_limit=1,
        detail_calls_per_minute=10,
        now_func=clock.now_ms,
        symbol_resolver=resolver,
    )

    batch_log: List[List[Dict[str, object]]] = []
    events = await fetcher.fetch(
        since_ms=None,
        until_ms=None,
        detail_cache={"tid-3": ("cached-client", "cached-type")},
        on_batch=batch_log.append,
    )
    assert len(events) == 1
    assert api.detail_calls == []
    assert events[0]["client_order_id"] == "cached-client"
    assert events[0]["pb_order_type"] == "cached-type"
    assert len(batch_log) == 1
    assert events[0]["symbol"].endswith(":USDT")


@pytest.mark.asyncio
async def test_bitget_uta_fetcher_derives_position_side_without_pos_side(monkeypatch):
    fills = [
        [
            {
                "execId": "exec-open-short",
                "orderId": "order-open-short",
                "clientOid": "0x0001abcdef",
                "createdTime": "1000",
                "symbol": "BTCUSDT",
                "side": "sell",
                "tradeSide": "open",
                "execQty": "0.1",
                "execPrice": "10",
                "execPnl": "0",
                "feeDetail": [{"feeCoin": "USDT", "fee": "0.0001"}],
            },
            {
                "execId": "exec-close-short",
                "orderId": "order-close-short",
                "clientOid": "0x0002abcdef",
                "createdTime": "1100",
                "symbol": "BTCUSDT",
                "side": "buy",
                "tradeSide": "close",
                "execQty": "0.1",
                "execPrice": "9",
                "execPnl": "1",
                "feeDetail": [{"feeCoin": "USDT", "fee": "0.0001"}],
            },
            {
                "execId": "exec-close-long",
                "orderId": "order-close-long",
                "clientOid": "0x0003abcdef",
                "createdTime": "1200",
                "symbol": "BTCUSDT",
                "side": "sell",
                "tradeSide": "close",
                "execQty": "0.1",
                "execPrice": "11",
                "execPnl": "1",
                "feeDetail": [{"feeCoin": "USDT", "fee": "0.0001"}],
            },
        ]
    ]
    api = _FakeBitgetAPI(fills, options={"uta": True})
    resolver = lambda s: f"{s[:-4]}/USDT:USDT" if s and s.endswith("USDT") else s
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda value: value)

    fetcher = BitgetFetcher(
        api,
        history_limit=100,
        now_func=lambda: 2000,
        symbol_resolver=resolver,
    )

    events = await fetcher.fetch(
        since_ms=900,
        until_ms=2000,
        detail_cache={},
        on_batch=None,
    )

    by_id = {event["id"]: event for event in events}
    assert by_id["exec-open-short"]["position_side"] == "short"
    assert by_id["exec-close-short"]["position_side"] == "short"
    assert by_id["exec-close-short"]["side"] == "buy"
    assert by_id["exec-close-long"]["position_side"] == "long"
    assert by_id["exec-close-long"]["side"] == "sell"
    assert by_id["exec-open-short"]["fees"][0]["fee_paid"] == pytest.approx(-0.0001)
    fee_paid, meta = fem._normalize_fee_paid_from_payload(by_id["exec-open-short"])
    assert fee_paid == pytest.approx(-0.0001)
    assert meta["fee_source"] == fem.FEE_SOURCE_REPORTED_QUOTE
    assert api.detail_calls == []
    assert api.history_calls[0]["category"] == "USDT-FUTURES"
    assert api.history_calls[0]["startTime"] == 900


@pytest.mark.asyncio
async def test_bitget_uta_fetcher_rejects_malformed_rows():
    api = _FakeBitgetAPI(
        [
            [
                {
                    "execId": "exec-bad",
                    "orderId": "order-bad",
                    "createdTime": "1000",
                    "symbol": "BTCUSDT",
                    "side": "sell",
                    "tradeSide": "open",
                    "execPrice": "10",
                    "execPnl": "0",
                }
            ]
        ],
        options={"uta": True},
    )
    resolver = lambda s: f"{s[:-4]}/USDT:USDT" if s and s.endswith("USDT") else s
    fetcher = BitgetFetcher(
        api,
        history_limit=100,
        now_func=lambda: 2000,
        symbol_resolver=resolver,
    )

    with pytest.raises(ValueError, match="execQty"):
        await fetcher.fetch(since_ms=900, until_ms=2000, detail_cache={}, on_batch=None)


@pytest.mark.asyncio
async def test_bitget_uta_fetcher_splits_long_lookback_into_30_day_windows(monkeypatch):
    day_ms = 24 * 60 * 60 * 1000
    api = _FakeBitgetAPI(
        [
            [
                {
                    "execId": "exec-new",
                    "orderId": "order-new",
                    "clientOid": "0x0001abcdef",
                    "createdTime": str(59 * day_ms),
                    "symbol": "BTCUSDT",
                    "side": "sell",
                    "tradeSide": "open",
                    "execQty": "0.1",
                    "execPrice": "10",
                    "execPnl": "0",
                }
            ],
            [
                {
                    "execId": "exec-old",
                    "orderId": "order-old",
                    "clientOid": "0x0002abcdef",
                    "createdTime": str(10 * day_ms),
                    "symbol": "BTCUSDT",
                    "side": "buy",
                    "tradeSide": "close",
                    "execQty": "0.1",
                    "execPrice": "9",
                    "execPnl": "1",
                }
            ],
        ],
        options={"uta": True},
    )
    # UTA requests the oldest window first and keeps the final window
    # wide enough for the venue to accept.
    api._batches = [*reversed(api._batches), []]
    resolver = lambda s: f"{s[:-4]}/USDT:USDT" if s and s.endswith("USDT") else s
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda value: value)

    fetcher = BitgetFetcher(
        api,
        history_limit=100,
        now_func=lambda: 60 * day_ms,
        symbol_resolver=resolver,
    )

    events = await fetcher.fetch(
        since_ms=0,
        until_ms=60 * day_ms,
        detail_cache={},
        on_batch=None,
    )

    assert [event["id"] for event in events] == ["exec-old", "exec-new"]
    assert len(api.history_calls) == 3
    assert api.history_calls[0]["startTime"] == 0
    for call in api.history_calls:
        assert 0 < int(call["endTime"]) - int(call["startTime"]) < 30 * day_ms


@pytest.mark.asyncio
async def test_bybit_fetcher_merges_pnl_and_batches(monkeypatch):
    """Test that close fills get PnL computed from avgEntryPrice."""
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
    trades_batches = [
        [
            {
                "id": "trade-1",
                "timestamp": base_ts + 1_000,
                "amount": 0.1,
                "price": 105.0,  # Exit price
                "side": "sell",  # Selling to close long
                "symbol": "BTC/USDT",
                "fee": {"cost": 0.0001, "currency": "USDT"},
                "info": {
                    "orderId": "order-1",
                    "orderLinkId": "0xabc",
                    "closedSize": "0.1",  # This is a close fill
                },
            }
        ]
    ]
    positions_batches = [
        [
            {
                "timestamp": base_ts + 1_500,
                "symbol": "BTC/USDT",
                "realizedPnl": "0.5",
                "info": {
                    "orderId": "order-1",
                    "side": "Sell",
                    "avgEntryPrice": "100.0",  # Entry at 100
                    "avgExitPrice": "105.0",  # Exit at 105
                    "closedSize": "0.1",
                    "closeFee": "0.0001",
                    "openFee": "0.0001",
                    "updatedTime": str(base_ts + 1_500),
                    "createdTime": str(base_ts + 1_000),
                },
            }
        ]
    ]

    api = _FakeBybitAPI(trades_batches, positions_batches)

    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda value: "close_grid_long")

    fetcher = BybitFetcher(api)
    batches: List[List[Dict[str, object]]] = []

    events = await fetcher.fetch(
        since_ms=base_ts,
        until_ms=base_ts + 2_000,
        detail_cache={},
        on_batch=batches.append,
    )

    assert len(events) == 1
    event = events[0]
    assert event["id"] == "trade-1"
    assert event["pb_order_type"] == "close_grid_long"
    # Canonical PnL is gross; fees are carried separately as signed fee_paid.
    assert event["pnl"] == pytest.approx(0.5, rel=1e-3)
    assert FillEvent.from_dict(event).fee_paid == pytest.approx(-0.0001)
    assert event["pnl_status"] == "complete"
    assert event["client_order_id"] == "0xabc"
    assert event["symbol"] == "BTC/USDT"
    assert batches and batches[0][0]["id"] == "trade-1"


@pytest.mark.asyncio
async def test_bybit_trade_fetch_traverses_empty_recent_windows():
    day_ms = 24 * 60 * 60 * 1000
    end_ms = 2_000_000_000_000
    start_ms = end_ms - 14 * day_ms
    older_trade = {
        "id": "old-sparse",
        "timestamp": start_ms + 2 * day_ms,
        "amount": 0.1,
        "price": 100.0,
        "side": "buy",
        "symbol": "BTC/USDT",
        "info": {},
    }
    api = _FakeBybitAPI(
        trades_batches=[[], [older_trade], []],
        positions_batches=[],
    )
    fetcher = BybitFetcher(api, max_span_days=6.5)

    trades = await fetcher._fetch_my_trades(start_ms, end_ms)

    assert [trade["id"] for trade in trades] == ["old-sparse"]
    assert len(api.trade_calls) == 3
    assert api.trade_calls[1]["endTime"] == end_ms - fetcher._max_span_ms
    assert api.trade_calls[2]["endTime"] == (
        end_ms - 2 * fetcher._max_span_ms
    )


@pytest.mark.asyncio
async def test_bybit_closed_pnl_uses_contiguous_cursor_paginated_windows():
    day_ms = 24 * 60 * 60 * 1000
    end_ms = 2_000_000_000_000
    start_ms = end_ms - 14 * day_ms

    def record(order_id: str, timestamp: int) -> Dict[str, object]:
        return {
            "symbol": "XMRUSDT",
            "orderId": order_id,
            "side": "Sell",
            "closedPnl": "1.0",
            "closedSize": "0.1",
            "avgEntryPrice": "300.0",
            "avgExitPrice": "310.0",
            "updatedTime": str(timestamp),
            "createdTime": str(timestamp),
            "leverage": "1",
        }

    class _WindowedBybitAPI:
        markets = {}

        def __init__(self):
            self.calls: List[Dict[str, object]] = []
            self.responses = [
                {
                    "result": {
                        "list": [record("recent-1", end_ms - day_ms)],
                        "nextPageCursor": "recent-page-2",
                    }
                },
                {
                    "result": {
                        "list": [record("recent-2", end_ms - 2 * day_ms)],
                        "nextPageCursor": "",
                    }
                },
                {"result": {"list": [], "nextPageCursor": ""}},
                {
                    "result": {
                        "list": [record("old-sparse", start_ms + day_ms)],
                        "nextPageCursor": "",
                    }
                },
            ]

        async def private_get_v5_position_closed_pnl(self, params):
            self.calls.append(dict(params))
            return self.responses.pop(0)

    api = _WindowedBybitAPI()
    fetcher = BybitFetcher(api, max_span_days=6.5)

    positions = await fetcher._fetch_positions_history(start_ms, end_ms)

    assert {row["info"]["orderId"] for row in positions} == {
        "recent-1",
        "recent-2",
        "old-sparse",
    }
    assert len(api.calls) == 4
    assert api.calls[1]["cursor"] == "recent-page-2"
    assert api.calls[1]["startTime"] == api.calls[0]["startTime"]
    assert api.calls[1]["endTime"] == api.calls[0]["endTime"]
    window_calls = [api.calls[0], api.calls[2], api.calls[3]]
    assert window_calls[1]["endTime"] == window_calls[0]["startTime"] - 1
    assert window_calls[2]["endTime"] == window_calls[1]["startTime"] - 1
    assert window_calls[-1]["startTime"] == start_ms
    assert all(
        call["endTime"] - call["startTime"] <= fetcher._max_span_ms
        for call in window_calls
    )


@pytest.mark.asyncio
async def test_bybit_closed_pnl_fetch_propagates_api_error():
    api = types.SimpleNamespace(
        markets={},
        private_get_v5_position_closed_pnl=AsyncMock(
            side_effect=RuntimeError("closed-pnl unavailable")
        ),
    )
    fetcher = BybitFetcher(api)

    with pytest.raises(RuntimeError, match="closed-pnl unavailable"):
        await fetcher._fetch_positions_history(1_900_000_000_000, 1_900_000_060_000)


@pytest.mark.asyncio
async def test_bybit_degraded_repair_uses_independent_trade_and_pnl_ranges():
    fetcher = BybitFetcher(api=object())
    trade_start_ms = 1_700_000_000_000
    trade_end_ms = trade_start_ms + 15 * 60_000
    pnl_start_ms = trade_start_ms + 3 * 86_400_000
    pnl_end_ms = pnl_start_ms + 86_400_000
    trade = {"id": "trade-1"}
    position = {"id": "position-1"}
    event = {
        "id": "trade-1",
        "timestamp": trade_start_ms + 60_000,
    }
    fetcher._fetch_my_trades = AsyncMock(return_value=[trade])
    fetcher._fetch_positions_history = AsyncMock(return_value=[position])
    fetcher._combine = MagicMock(return_value=[event])

    out = await fetcher.fetch_degraded_pnl_repair(
        trade_start_ms,
        trade_end_ms,
        pnl_start_ms,
        pnl_end_ms,
        detail_cache={},
    )

    assert len(out) == 1
    assert out[0]["id"] == event["id"]
    assert out[0]["timestamp"] == event["timestamp"]
    fetcher._fetch_my_trades.assert_awaited_once_with(
        trade_start_ms, trade_end_ms
    )
    fetcher._fetch_positions_history.assert_awaited_once_with(
        pnl_start_ms, pnl_end_ms
    )
    fetcher._combine.assert_called_once_with([trade], [position], {})


@pytest.mark.asyncio
async def test_bybit_fetcher_uses_detail_cache(monkeypatch):
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
    trades_batches = [
        [
            {
                "id": "trade-2",
                "timestamp": base_ts + 10_000,
                "amount": 0.2,
                "price": 120.0,
                "side": "sell",
                "symbol": "ETH/USDT",
                "info": {
                    "orderId": "order-2",
                    "closedSize": "0.1",
                },
            }
        ]
    ]
    positions_batches = [[]]

    api = _FakeBybitAPI(trades_batches, positions_batches)

    cache_entry = {"trade-2": ("cached-id", "cached-type")}

    fetcher = BybitFetcher(api)
    events = await fetcher.fetch(
        since_ms=base_ts,
        until_ms=base_ts + 20_000,
        detail_cache=cache_entry,
    )

    assert len(events) == 1
    event = events[0]
    assert event["client_order_id"] == "cached-id"
    assert event["pb_order_type"] == "cached-type"
    assert event["pnl_status"] == "pending"


@pytest.mark.asyncio
async def test_bybit_fetcher_distributes_pnl_across_fills():
    """Test that multiple close fills from same order each get computed PnL."""
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
    # Two fills from same order, closing a long position
    # avgEntryPrice = 11.0, exits at 10.0 and 10.5 -> losses
    trades_batches = [
        [
            {
                "id": "trade-ord-1",
                "timestamp": base_ts,
                "amount": 2.0,
                "price": 10.0,  # Exit price for first fill
                "side": "sell",
                "symbol": "LTC/USDT:USDT",
                "info": {
                    "orderId": "order-dist",
                    "closedSize": "2.0",  # Closes 2 units
                },
            },
            {
                "id": "trade-ord-2",
                "timestamp": base_ts + 1,
                "amount": 3.0,
                "price": 10.5,  # Exit price for second fill
                "side": "sell",
                "symbol": "LTC/USDT:USDT",
                "info": {
                    "orderId": "order-dist",
                    "closedSize": "3.0",  # Closes 3 units
                },
            },
        ]
    ]
    positions_batches = [
        [
            {
                "symbol": "LTC/USDT:USDT",
                "realizedPnl": "-5",
                "timestamp": base_ts + 5,
                "info": {
                    "orderId": "order-dist",
                    "avgEntryPrice": "11.0",  # Entered at 11.0
                    "avgExitPrice": "10.3",  # Weighted avg exit
                    "closedSize": "5",
                    "closeFee": "0.0",
                    "openFee": "0.0",
                    "updatedTime": str(base_ts + 5),
                    "createdTime": str(base_ts),
                },
            }
        ]
    ]

    api = _FakeBybitAPI(trades_batches, positions_batches)

    fetcher = BybitFetcher(api)
    events = await fetcher.fetch(
        since_ms=base_ts - 1_000,
        until_ms=base_ts + 10_000,
        detail_cache={},
    )

    assert len(events) == 2
    pnls = [event["pnl"] for event in events]
    # First fill: (10.0 - 11.0) * 2.0 = -2.0
    # Second fill: (10.5 - 11.0) * 3.0 = -1.5
    assert pnls[0] == pytest.approx(-2.0, rel=1e-3)
    assert pnls[1] == pytest.approx(-1.5, rel=1e-3)
    assert [event["pnl_status"] for event in events] == ["complete", "complete"]

    # Verify raw field includes positions_history data for close fills
    for event in events:
        raw_sources = [r["source"] for r in event["raw"]]
        assert "fetch_my_trades" in raw_sources
        assert "positions_history" in raw_sources
        # Verify positions_history contains expected data
        pos_hist = next(r for r in event["raw"] if r["source"] == "positions_history")
        assert pos_hist["data"]["info"]["avgEntryPrice"] == "11.0"


@pytest.mark.asyncio
async def test_bybit_fetcher_marks_unknown_for_manual():
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
    trades_batches = [
        [
            {
                "id": "trade-3",
                "timestamp": base_ts,
                "amount": 0.05,
                "price": 50.0,
                "side": "buy",
                "symbol": "ADA/USDT:USDT",
                "info": {
                    "orderId": "manual-order",
                },
            }
        ]
    ]
    positions_batches: List[List[Dict[str, Any]]] = [[]]

    api = _FakeBybitAPI(trades_batches, positions_batches)

    fetcher = BybitFetcher(api)
    events = await fetcher.fetch(
        since_ms=base_ts - 1_000,
        until_ms=base_ts + 1_000,
        detail_cache={},
    )

    assert len(events) == 1
    event = events[0]
    assert event["client_order_id"] == ""
    assert event["pb_order_type"] == "unknown"


@pytest.mark.asyncio
async def test_bybit_fetcher_no_pnl_without_matching_order():
    """Test that close fills without matching closed-pnl record get zero PnL.

    When a close fill's orderId doesn't match any closed-pnl record,
    we cannot compute PnL (no avgEntryPrice available), so it stays at 0.
    """
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)

    # Trade with order ID not in positions (no matching closed-pnl)
    trades_batches = [
        [
            {
                "id": "trade-orphan",
                "timestamp": base_ts,
                "amount": 1.0,
                "price": 100.0,
                "side": "sell",
                "symbol": "BTC/USDT:USDT",
                "info": {
                    "orderId": "order-orphan",  # No matching position for this order
                    "closedSize": "1.0",
                },
            }
        ]
    ]
    # Position with different order ID (won't match)
    positions_batches = [
        [
            {
                "symbol": "BTC/USDT:USDT",
                "realizedPnl": "25.0",
                "timestamp": base_ts + 10,
                "info": {
                    "orderId": "order-other",  # Different order ID
                    "avgEntryPrice": "95.0",
                    "closedSize": "1.0",
                },
            }
        ]
    ]

    api = _FakeBybitAPI(trades_batches, positions_batches)

    fetcher = BybitFetcher(api)
    events = await fetcher.fetch(
        since_ms=base_ts - 1_000,
        until_ms=base_ts + 1_000,
        detail_cache={},
    )

    assert len(events) == 1
    event = events[0]
    # No matching closed-pnl record, so PnL stays at 0
    assert event["pnl"] == 0.0


@pytest.mark.asyncio
async def test_bybit_fetcher_position_side_from_closed_size():
    """Test position side is inferred from side + closedSize."""
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)

    trades_batches = [
        [
            # Entry long (buy, closedSize=0)
            {
                "id": "trade-entry-long",
                "timestamp": base_ts,
                "amount": 1.0,
                "price": 100.0,
                "side": "buy",
                "symbol": "BTC/USDT:USDT",
                "info": {
                    "orderId": "order-1",
                    "closedSize": "0",
                },
            },
            # Close long (sell, closedSize>0)
            {
                "id": "trade-close-long",
                "timestamp": base_ts + 100,
                "amount": 1.0,
                "price": 110.0,
                "side": "sell",
                "symbol": "BTC/USDT:USDT",
                "info": {
                    "orderId": "order-2",
                    "closedSize": "1.0",
                },
            },
            # Entry short (sell, closedSize=0)
            {
                "id": "trade-entry-short",
                "timestamp": base_ts + 200,
                "amount": 1.0,
                "price": 105.0,
                "side": "sell",
                "symbol": "ETH/USDT:USDT",
                "info": {
                    "orderId": "order-3",
                    "closedSize": "0",
                },
            },
            # Close short (buy, closedSize>0)
            {
                "id": "trade-close-short",
                "timestamp": base_ts + 300,
                "amount": 1.0,
                "price": 100.0,
                "side": "buy",
                "symbol": "ETH/USDT:USDT",
                "info": {
                    "orderId": "order-4",
                    "closedSize": "1.0",
                },
            },
        ]
    ]
    positions_batches: List[List[Dict[str, Any]]] = [[]]

    api = _FakeBybitAPI(trades_batches, positions_batches)

    fetcher = BybitFetcher(api)
    events = await fetcher.fetch(
        since_ms=base_ts - 1_000,
        until_ms=base_ts + 1_000,
        detail_cache={},
    )

    events_by_id = {ev["id"]: ev for ev in events}

    assert events_by_id["trade-entry-long"]["position_side"] == "long"
    assert events_by_id["trade-close-long"]["position_side"] == "long"
    assert events_by_id["trade-entry-short"]["position_side"] == "short"
    assert events_by_id["trade-close-short"]["position_side"] == "short"


@pytest.mark.asyncio
async def test_bybit_fetcher_empty_batches():
    """Test handling when trades or positions are empty."""
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)

    # Empty trades, has positions
    api1 = _FakeBybitAPI(
        [[]],
        [
            [
                {
                    "symbol": "BTC/USDT:USDT",
                    "realizedPnl": "10.0",
                    "timestamp": base_ts,
                    "info": {"orderId": "o1"},
                }
            ]
        ],
    )
    fetcher1 = BybitFetcher(api1)
    events1 = await fetcher1.fetch(since_ms=base_ts - 1000, until_ms=base_ts + 1000, detail_cache={})
    assert len(events1) == 0  # No trades means no events

    # Has trades, empty positions
    api2 = _FakeBybitAPI(
        [
            [
                {
                    "id": "t1",
                    "timestamp": base_ts,
                    "amount": 1.0,
                    "price": 100.0,
                    "side": "buy",
                    "symbol": "BTC/USDT:USDT",
                    "info": {"orderId": "o1"},
                }
            ]
        ],
        [[]],
    )
    fetcher2 = BybitFetcher(api2)
    events2 = await fetcher2.fetch(since_ms=base_ts - 1000, until_ms=base_ts + 1000, detail_cache={})
    assert len(events2) == 1
    assert events2[0]["pnl"] == pytest.approx(0.0)  # No position PnL to assign


@pytest.mark.asyncio
async def test_bybit_fetcher_time_bounds_filtering():
    """Test that events outside time bounds are filtered."""
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)

    trades_batches = [
        [
            {
                "id": "trade-before",
                "timestamp": base_ts - 5000,
                "amount": 1.0,
                "price": 100.0,
                "side": "buy",
                "symbol": "BTC/USDT:USDT",
                "info": {},
            },
            {
                "id": "trade-in-range",
                "timestamp": base_ts,
                "amount": 1.0,
                "price": 100.0,
                "side": "buy",
                "symbol": "BTC/USDT:USDT",
                "info": {},
            },
            {
                "id": "trade-after",
                "timestamp": base_ts + 5000,
                "amount": 1.0,
                "price": 100.0,
                "side": "buy",
                "symbol": "BTC/USDT:USDT",
                "info": {},
            },
        ]
    ]
    positions_batches: List[List[Dict[str, Any]]] = [[]]

    api = _FakeBybitAPI(trades_batches, positions_batches)

    fetcher = BybitFetcher(api)
    events = await fetcher.fetch(
        since_ms=base_ts - 1000,
        until_ms=base_ts + 1000,
        detail_cache={},
    )

    assert len(events) == 1
    assert events[0]["id"] == "trade-in-range"


@pytest.mark.asyncio
async def test_bybit_fetcher_fees_captured():
    """Test that fees are captured from trades."""
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)

    trades_batches = [
        [
            {
                "id": "trade-with-fee",
                "timestamp": base_ts,
                "amount": 1.0,
                "price": 50000.0,
                "side": "buy",
                "symbol": "BTC/USDT:USDT",
                "fee": {"currency": "USDT", "cost": 0.05},
                "info": {"orderId": "order-1"},
            }
        ]
    ]
    positions_batches: List[List[Dict[str, Any]]] = [[]]

    api = _FakeBybitAPI(trades_batches, positions_batches)

    fetcher = BybitFetcher(api)
    events = await fetcher.fetch(
        since_ms=base_ts - 1000,
        until_ms=base_ts + 1000,
        detail_cache={},
    )

    assert len(events) == 1
    assert events[0]["fees"] is not None
    assert events[0]["fees"]["cost"] == pytest.approx(0.05)
    assert events[0]["fees"]["currency"] == "USDT"


@pytest.mark.asyncio
async def test_bybit_fetcher_deduplicates_duplicate_exec_ids_before_coalescing():
    """Duplicate pages must not inflate canonical qty for the same execId."""
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
    duplicated_trade = {
        "id": "exec-dup",
        "timestamp": base_ts,
        "amount": 0.06,
        "price": 346.47,
        "side": "sell",
        "symbol": "XMR/USDT:USDT",
        "info": {
            "orderId": "order-dup",
            "orderLinkId": "0x0018004f2efba1b246dfb30ed39e7060eb",
            "closedSize": "0.06",
            "execQty": "0.06",
            "orderQty": "13.26",
        },
    }

    # Simulate Bybit pagination returning the same fill in two pages.
    api = _FakeBybitAPI(
        trades_batches=[[{**duplicated_trade, "info": {**duplicated_trade["info"], "nextPageCursor": "second"}}], [dict(duplicated_trade)], []],
        positions_batches=[[]],
    )
    fetcher = BybitFetcher(api, trade_limit=1)

    events = await fetcher.fetch(
        since_ms=base_ts - 1_000,
        until_ms=base_ts + 1_000,
        detail_cache={},
    )

    assert len(events) == 1
    event = events[0]
    assert event["qty"] == pytest.approx(0.06)
    assert event["side"] == "sell"


@pytest.mark.asyncio
async def test_manager_refresh_replaces_bybit_source_id_subsets_without_double_count(
    tmp_path: Path,
):
    ts = 1_770_000_000_000

    def event_payload(event_id: str, source_ids: List[str], qty: float) -> Dict[str, object]:
        return {
            "id": event_id,
            "source_ids": source_ids,
            "timestamp": ts,
            "datetime": "2026-02-28T00:00:00",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "qty": qty,
            "price": 100.0,
            "pnl": -1.0,
            "fees": {"currency": "USDT", "cost": 0.01},
            "pb_order_type": "close_auto_reduce_wel_long",
            "position_side": "long",
            "client_order_id": "0xabc",
            "raw": [],
        }

    # A richer fetched coalesced event replaces cached singleton source coverage.
    cache_path = tmp_path / "fills_bybit_source_overlap_superset"
    FillEventCache(cache_path).save(
        [FillEvent.from_dict(event_payload("exec-a", ["exec-a"], -0.4))]
    )
    manager = FillEventsManager(
        exchange="bybit",
        user="u",
        fetcher=_StaticFetcher(
            [event_payload("exec-a+exec-b", ["exec-a", "exec-b"], 1.0)]
        ),
        cache_path=cache_path,
    )

    await manager.refresh(start_ms=ts - 1_000, end_ms=ts + 1_000)

    events = manager.get_events()
    assert len(events) == 1
    assert events[0].id == "exec-a+exec-b"
    assert events[0].source_ids == ["exec-a", "exec-b"]
    assert events[0].qty == pytest.approx(-1.0)

    # A partial fetched event is skipped when the cache already has richer coverage.
    cache_path = tmp_path / "fills_bybit_source_overlap_subset"
    FillEventCache(cache_path).save(
        [FillEvent.from_dict(event_payload("exec-a+exec-b", ["exec-a", "exec-b"], -1.0))]
    )
    manager = FillEventsManager(
        exchange="bybit",
        user="u",
        fetcher=_StaticFetcher([event_payload("exec-a", ["exec-a"], 0.4)]),
        cache_path=cache_path,
    )

    await manager.refresh(start_ms=ts - 1_000, end_ms=ts + 1_000)

    events = manager.get_events()
    assert len(events) == 1
    assert events[0].id == "exec-a+exec-b"
    assert events[0].source_ids == ["exec-a", "exec-b"]
    assert events[0].qty == pytest.approx(-1.0)


@pytest.mark.asyncio
async def test_fill_events_manager_bybit_doctor_detects_cross_event_duplicates(tmp_path: Path):
    cache_path = tmp_path / "fills_doctor_detect"
    ts = 1_770_000_000_000

    trade_a = {
        "id": "exec-a",
        "timestamp": ts,
        "amount": 0.4,
        "price": 100.0,
        "side": "sell",
        "symbol": "BTC/USDT:USDT",
        "info": {"execId": "exec-a", "orderId": "order-1", "execQty": "0.4", "closedSize": "0.4"},
    }
    trade_b = {
        "id": "exec-b",
        "timestamp": ts,
        "amount": 0.6,
        "price": 101.0,
        "side": "sell",
        "symbol": "BTC/USDT:USDT",
        "info": {"execId": "exec-b", "orderId": "order-1", "execQty": "0.6", "closedSize": "0.6"},
    }

    events = [
        FillEvent.from_dict(
            {
                "id": "exec-a+exec-b",
                "source_ids": ["exec-a", "exec-b"],
                "timestamp": ts,
                "datetime": "2026-02-28T00:00:00",
                "symbol": "BTC/USDT:USDT",
                "side": "sell",
                "qty": -1.0,
                "price": 100.6,
                "pnl": -1.0,
                "fees": {"currency": "USDT", "cost": 0.05},
                "pb_order_type": "close_auto_reduce_wel_long",
                "position_side": "long",
                "client_order_id": "0xabc",
                "raw": [
                    {"source": "fetch_my_trades", "data": dict(trade_a)},
                    {"source": "fetch_my_trades", "data": dict(trade_b)},
                ],
            }
        ),
        FillEvent.from_dict(
            {
                "id": "exec-a",
                "source_ids": ["exec-a"],
                "timestamp": ts,
                "datetime": "2026-02-28T00:00:00",
                "symbol": "BTC/USDT:USDT",
                "side": "sell",
                "qty": -0.4,
                "price": 100.0,
                "pnl": -0.4,
                "fees": {"currency": "USDT", "cost": 0.02},
                "pb_order_type": "close_auto_reduce_wel_long",
                "position_side": "long",
                "client_order_id": "0xabc",
                "raw": [{"source": "fetch_my_trades", "data": dict(trade_a)}],
            }
        ),
    ]
    FillEventCache(cache_path).save(events)

    manager = FillEventsManager(
        exchange="bybit",
        user="u",
        fetcher=_StaticFetcher([]),
        cache_path=cache_path,
    )
    await manager.ensure_loaded()

    report = await manager.run_doctor(auto_repair=False)
    assert report["anomaly_events"] > 0
    assert report["repaired"] is False


@pytest.mark.asyncio
async def test_fill_events_manager_bybit_doctor_auto_repairs_cross_event_duplicates(tmp_path: Path):
    cache_path = tmp_path / "fills_doctor_repair"
    ts = 1_770_000_000_000

    trade_a = {
        "id": "exec-a",
        "timestamp": ts,
        "amount": 0.4,
        "price": 100.0,
        "side": "sell",
        "symbol": "BTC/USDT:USDT",
        "fee": {"currency": "USDT", "cost": 0.02},
        "info": {"execId": "exec-a", "orderId": "order-1", "execQty": "0.4", "closedSize": "0.4"},
    }
    trade_b = {
        "id": "exec-b",
        "timestamp": ts,
        "amount": 0.6,
        "price": 101.0,
        "side": "sell",
        "symbol": "BTC/USDT:USDT",
        "fee": {"currency": "USDT", "cost": 0.03},
        "info": {"execId": "exec-b", "orderId": "order-1", "execQty": "0.6", "closedSize": "0.6"},
    }
    pos_hist = {
        "source": "positions_history",
        "data": {
            "info": {
                "orderId": "order-1",
                "avgEntryPrice": "110.0",
                "closedSize": "1.0",
                "closeFee": "0.05",
                "openFee": "0.0",
            }
        },
    }

    malformed_events = [
        FillEvent.from_dict(
            {
                "id": "exec-a+exec-b+exec-a",
                "source_ids": ["exec-a", "exec-b"],
                "timestamp": ts,
                "datetime": "2026-02-28T00:00:00",
                "symbol": "BTC/USDT:USDT",
                "side": "sell",
                "qty": -1.4,
                "price": 100.4,
                "pnl": -14.0,
                "fees": {"currency": "USDT", "cost": 0.07},
                "pb_order_type": "close_auto_reduce_wel_long",
                "position_side": "long",
                "client_order_id": "0xabc",
                "raw": [
                    {"source": "fetch_my_trades", "data": dict(trade_a)},
                    {"source": "fetch_my_trades", "data": dict(trade_b)},
                    {"source": "fetch_my_trades", "data": dict(trade_a)},
                    dict(pos_hist),
                ],
            }
        ),
        FillEvent.from_dict(
            {
                "id": "exec-b",
                "source_ids": ["exec-b"],
                "timestamp": ts,
                "datetime": "2026-02-28T00:00:00",
                "symbol": "BTC/USDT:USDT",
                "side": "sell",
                "qty": -0.6,
                "price": 101.0,
                "pnl": -5.4,
                "fees": {"currency": "USDT", "cost": 0.03},
                "pb_order_type": "close_auto_reduce_wel_long",
                "position_side": "long",
                "client_order_id": "0xabc",
                "raw": [{"source": "fetch_my_trades", "data": dict(trade_b)}, dict(pos_hist)],
            }
        ),
    ]
    FillEventCache(cache_path).save(malformed_events)

    manager = FillEventsManager(
        exchange="bybit",
        user="u",
        fetcher=_StaticFetcher([]),
        cache_path=cache_path,
    )
    await manager.ensure_loaded()

    report = await manager.run_doctor(auto_repair=True)
    assert report["anomaly_events"] > 0
    assert report["anomaly_events_after"] == 0
    assert report["repaired"] is True

    repaired_events = manager.get_events()
    assert len(repaired_events) == 1
    assert repaired_events[0].qty == pytest.approx(-1.0)
    assert repaired_events[0].id == "exec-a+exec-b"


@pytest.mark.asyncio
async def test_fill_events_manager_bybit_doctor_repairs_legacy_duplicate_cache(tmp_path: Path):
    cache_path = tmp_path / "fills_doctor_legacy_bybit"
    cache_path.mkdir()
    ts = 1_770_000_000_000
    trade_a = {
        "id": "exec-a",
        "timestamp": ts,
        "amount": 0.4,
        "price": 100.0,
        "side": "sell",
        "symbol": "BTC/USDT:USDT",
        "fee": {"currency": "USDT", "cost": 0.02},
        "info": {"execId": "exec-a", "orderId": "order-1", "execQty": "0.4", "closedSize": "0.4"},
    }
    pos_hist = {
        "source": "positions_history",
        "data": {
            "info": {
                "orderId": "order-1",
                "avgEntryPrice": "110.0",
                "closedSize": "0.4",
                "closeFee": "0.02",
                "openFee": "0.0",
            }
        },
    }
    legacy_payload = [
        {
            "id": "exec-a+exec-a",
            "source_ids": ["exec-a"],
            "timestamp": ts,
            "datetime": "2026-02-02T00:00:00",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "qty": -0.8,
            "price": 100.0,
            "pnl": -8.0,
            "c_mult": 10.0,
            "fees": {"currency": "USDT", "cost": 0.04},
            "pb_order_type": "close_auto_reduce_wel_long",
            "position_side": "long",
            "client_order_id": "0xabc",
            "raw": [
                {"source": "fetch_my_trades", "data": dict(trade_a)},
                {"source": "fetch_my_trades", "data": dict(trade_a)},
                dict(pos_hist),
            ],
        }
    ]
    (cache_path / "2026-02-02.json").write_text(json.dumps(legacy_payload), encoding="utf-8")

    manager = FillEventsManager(
        exchange="bybit",
        user="u",
        fetcher=_StaticFetcher([]),
        cache_path=cache_path,
    )

    with pytest.raises(FillEventCacheContractError):
        await manager.ensure_loaded()

    report = await manager.run_doctor(auto_repair=True)
    assert report["legacy_contract"] is True
    assert report["anomaly_events"] > 0
    assert report["repaired"] is True

    repaired = FillEventCache(cache_path).load()
    assert len(repaired) == 1
    assert repaired[0].pnl_contract == fem.PNL_CONTRACT_CURRENT
    assert repaired[0].qty == pytest.approx(-0.4)
    assert repaired[0].c_mult == pytest.approx(10.0)
    assert repaired[0].pnl == pytest.approx(-40.0)


@pytest.mark.asyncio
async def test_bybit_doctor_does_not_stamp_unproven_legacy_rows_current(tmp_path: Path):
    cache_path = tmp_path / "fills_doctor_legacy_bybit_mixed"
    cache_path.mkdir()
    ts = 1_770_000_000_000
    trade_a = {
        "id": "exec-a",
        "timestamp": ts,
        "amount": 0.4,
        "price": 100.0,
        "side": "sell",
        "symbol": "BTC/USDT:USDT",
        "fee": {"currency": "USDT", "cost": 0.02},
        "info": {"execId": "exec-a", "orderId": "order-1", "execQty": "0.4", "closedSize": "0.4"},
    }
    pos_hist = {
        "source": "positions_history",
        "data": {
            "info": {
                "orderId": "order-1",
                "avgEntryPrice": "110.0",
                "closedSize": "0.4",
                "closeFee": "0.02",
                "openFee": "0.0",
            }
        },
    }
    legacy_payload = [
        {
            "id": "exec-a+exec-a",
            "source_ids": ["exec-a"],
            "timestamp": ts,
            "datetime": "2026-02-02T00:00:00",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "qty": -0.8,
            "price": 100.0,
            "pnl": -8.0,
            "fees": {"currency": "USDT", "cost": 0.04},
            "pb_order_type": "close_auto_reduce_wel_long",
            "position_side": "long",
            "client_order_id": "0xabc",
            "raw": [
                {"source": "fetch_my_trades", "data": dict(trade_a)},
                {"source": "fetch_my_trades", "data": dict(trade_a)},
                dict(pos_hist),
            ],
        },
        {
            "id": "legacy-unproven",
            "source_ids": ["legacy-unproven"],
            "timestamp": ts + 1,
            "datetime": "2026-02-02T00:00:01",
            "symbol": "ETH/USDT:USDT",
            "side": "sell",
            "qty": -1.0,
            "price": 100.0,
            "pnl": 9.95,
            "fee_paid": -0.05,
            "fees": {"currency": "USDT", "cost": 0.05},
            "pb_order_type": "close_grid_long",
            "position_side": "long",
            "client_order_id": "0xdef",
            "raw": [{"source": "fetch_my_trades", "data": {"id": "legacy-unproven"}}],
        },
    ]
    (cache_path / "2026-02-02.json").write_text(json.dumps(legacy_payload), encoding="utf-8")

    manager = FillEventsManager(
        exchange="bybit",
        user="u",
        fetcher=_StaticFetcher([]),
        cache_path=cache_path,
    )

    report = await manager.run_doctor(auto_repair=True)
    assert report["legacy_contract"] is True
    assert report["repaired"] is False
    assert report["legacy_unrepairable_events"] == 1
    assert report["legacy_unrepairable_examples"] == ["legacy-unproven"]

    with pytest.raises(FillEventCacheContractError):
        FillEventCache(cache_path).load()


@pytest.mark.asyncio
async def test_hyperliquid_fetcher_basic(monkeypatch):
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
    trades_batches = [
        [
            {
                "id": "tid-hl-1",
                "timestamp": base_ts,
                "symbol": "BTC/USDC:USDC",
                "side": "sell",
                "amount": 0.1,
                "price": 30000.0,
                "info": {
                    "closedPnl": "1.5",
                    "dir": "Close Long",
                    "cloid": "0xabc",
                    "feeToken": "USDC",
                    "fee": "0.5",
                },
            },
            {
                "id": "tid-hl-1b",
                "timestamp": base_ts,
                "symbol": "BTC/USDC:USDC",
                "side": "sell",
                "amount": 0.2,
                "price": 30000.0,
                "info": {
                    "closedPnl": "0.5",
                    "dir": "Close Long",
                    "cloid": "0xabc",
                    "feeToken": "USDC",
                    "fee": "0.2",
                },
            },
        ]
    ]

    api = _FakeHyperliquidAPI(trades_batches)
    fetcher = HyperliquidFetcher(api, symbol_resolver=lambda s: s)
    events = await fetcher.fetch(
        since_ms=base_ts - 1,
        until_ms=base_ts + 10,
        detail_cache={},
    )
    assert [event["id"] for event in events] == ["tid-hl-1", "tid-hl-1b"]
    assert [event["pb_order_type"] for event in events] == ["unknown", "unknown"]
    assert [event["pnl"] for event in events] == pytest.approx([1.5, 0.5])
    assert [event["qty"] for event in events] == pytest.approx([0.1, 0.2])
    assert [event["client_order_id"] for event in events] == ["0xabc", "0xabc"]
    assert [float(event["fees"]["cost"]) for event in events] == pytest.approx([0.5, 0.2])
    assert api.calls[0]["since"] == base_ts - 1
    assert api.calls[0]["limit"] == fetcher.trade_limit
    assert api.calls[0]["params"] == {}


@pytest.mark.asyncio
async def test_hyperliquid_fetcher_uses_cache():
    base_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
    trades_batches = [
        [
            {
                "id": "tid-hl-2",
                "timestamp": base_ts,
                "symbol": "ETH/USDC:USDC",
                "side": "sell",
                "amount": 0.5,
                "price": 2000.0,
                "info": {"closedPnl": "-2.0", "dir": "Close Long"},
            }
        ]
    ]
    api = _FakeHyperliquidAPI(trades_batches)
    cache = {"tid-hl-2": ("cached-id", "entry_initial_normal_long")}
    fetcher = HyperliquidFetcher(api, symbol_resolver=lambda s: s)
    events = await fetcher.fetch(
        since_ms=None,
        until_ms=None,
        detail_cache=cache,
    )
    assert len(events) == 1
    event = events[0]
    assert event["client_order_id"] == "cached-id"
    assert event["pb_order_type"] == "entry_initial_normal_long"


def _hyperliquid_flip_trade(side, start):
    return {
        "id": "101",
        "timestamp": 1_700_000_000_000,
        "symbol": "BTC/USDC:USDC",
        "side": side,
        "amount": 3.0,
        "price": 100.0,
        "cost": 300.0,
        "fee": {"currency": "USDC", "cost": 0.20},
        "info": {
            "coin": "BTC",
            "tid": 101,
            "time": 1_700_000_000_000,
            "side": "A" if side == "sell" else "B",
            "startPosition": str(start),
            "sz": "3.0",
            "px": "100.0",
            "closedPnl": "5.0",
            "feeToken": "USDC",
            "fee": "0.17",
            "builderFee": "0.03",
            "dir": "ambiguous display",
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("side,start", [("sell", 2), ("buy", -2)])
async def test_hyperliquid_flip_is_idempotent_through_overlap_and_restart(tmp_path, side, start):
    trade = _hyperliquid_flip_trade(side, start)
    timestamp = trade["timestamp"]
    api = _FakeHyperliquidAPI([[trade], [trade], [trade], [trade]])
    fetcher = HyperliquidFetcher(api)
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=fetcher, cache_path=tmp_path
    )

    for _ in range(2):
        await manager.refresh(start_ms=timestamp - 1, end_ms=timestamp + 1)
        close, opening = manager.get_events()
        assert [close.id, opening.id] == ["101:close", "101:open"]
        assert [close.source_ids, opening.source_ids] == [["101:close"], ["101:open"]]
        assert [close.position_side, opening.position_side] == (
            ["long", "short"] if side == "sell" else ["short", "long"]
        )
        assert [abs(close.qty), abs(opening.qty)] == [2.0, 1.0]
        assert [close.psize, opening.psize] == [0.0, 1.0]
        assert [close.pprice, opening.pprice] == [0.0, 100.0]
        assert [close.pnl, opening.pnl] == [5.0, 0.0]
        assert close.fee_paid == pytest.approx(-0.17 * 2 / 3)
        assert opening.fee_paid == -0.17 - close.fee_paid
        assert close.fee_paid + opening.fee_paid == -0.17
        assert [close.fee_notional, opening.fee_notional] == [200.0, 100.0]
    snapshot = manager.get_events()

    restarted = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=fetcher, cache_path=tmp_path
    )
    await restarted.ensure_loaded()
    assert restarted.get_events() == snapshot
    await restarted.refresh(start_ms=timestamp - 1, end_ms=timestamp + 1)
    assert restarted.get_events() == snapshot
    assert restarted._empty_refresh_proof is not None
    await restarted.refresh(start_ms=timestamp - 1, end_ms=timestamp + 1)
    assert restarted.get_events() == snapshot


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cached_open_fee,expected_open_fee",
    [(-0.09999999999999999, -0.1), (-0.10000000000000002, None)],
    ids=["legacy-proportional", "tampered-by-one-ulp"],
)
async def test_hyperliquid_migrates_only_exact_legacy_split_fees(
    tmp_path, cached_open_fee, expected_open_fee
):
    trade = _hyperliquid_flip_trade("sell", 2)
    trade["info"]["fee"] = "0.30"
    close, opening = HyperliquidFetcher._normalize_trade_components(trade)
    close["fees"] = [{"currency": "USDC", "rate": None, "fee_paid": -0.3 * (2 / 3)}]
    opening["fees"] = [{"currency": "USDC", "rate": None, "fee_paid": cached_open_fee}]
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(close), FillEvent.from_dict(opening)])
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=_StaticFetcher([]), cache_path=tmp_path
    )

    if expected_open_fee is None:
        with pytest.raises(FillEventCacheContractError) as exc_info:
            await manager.ensure_loaded()
        assert str(exc_info.value.__cause__) == (
            "cached Hyperliquid split leg disagrees with its source"
        )
        assert cache.load()[1].fees == opening["fees"]
        return

    await manager.ensure_loaded()

    events = manager.get_events()
    assert [event.id for event in events] == ["101:close", "101:open"]
    assert events[1].fees == [{"currency": "USDC", "rate": None, "fee_paid": expected_open_fee}]
    assert sum(event.fees[0]["fee_paid"] for event in events) == -0.3
    assert cache.load() == events


@pytest.mark.asyncio
async def test_hyperliquid_replays_a_legacy_flip_before_new_overlap(tmp_path):
    trade = _hyperliquid_flip_trade("sell", 2)
    timestamp = trade["timestamp"]
    # Legacy cache represented the entire execution as one short opening.
    legacy = dict(HyperliquidFetcher._normalize_trade_components(trade)[1])
    legacy.update(
        id="101", source_ids=["101"], qty=-3.0, pnl=5.0,
        fees=trade["fee"], raw=[{"source": "fetch_my_trades", "data": trade}],
    )
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(legacy)])
    fetcher = HyperliquidFetcher(_FakeHyperliquidAPI([[trade]]))
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=fetcher, cache_path=tmp_path
    )

    await manager.ensure_loaded()
    assert [event.id for event in cache.load()] == ["101:close", "101:open"]
    await manager.refresh(start_ms=timestamp - 1, end_ms=timestamp + 1)
    assert [event.id for event in manager.get_events()] == ["101:close", "101:open"]
    assert sum(event.fee_paid for event in manager.get_events()) == -0.17


def test_hyperliquid_flip_fee_fallback_uses_component_notional():
    trade = _hyperliquid_flip_trade("sell", 2)
    trade.pop("fee")
    trade["info"].pop("fee")

    legs = HyperliquidFetcher._normalize_trade_components(trade)

    fees = [
        fem._normalize_fee_paid_from_payload(
            leg, fallback_fee_fraction=0.001, quote_currency="USDC"
        )[0]
        for leg in legs
    ]
    assert fees == pytest.approx([-0.2, -0.1])


@pytest.mark.asyncio
async def test_hyperliquid_rejects_incomplete_cached_flip(tmp_path):
    trade = _hyperliquid_flip_trade("sell", 2)
    [close, _opening] = HyperliquidFetcher._normalize_trade_components(trade)
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(close)])
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=_StaticFetcher([]), cache_path=tmp_path
    )

    with pytest.raises(FillEventCacheContractError, match="cached Hyperliquid position flip"):
        await manager.ensure_loaded()
    assert not manager.get_coverage_status(start_ms=trade["timestamp"] - 1)["ready"]


@pytest.mark.asyncio
async def test_hyperliquid_removes_legacy_spot_without_advancing_checkpoint(tmp_path):
    trade = _hyperliquid_flip_trade("sell", 2)
    [legacy, _opening] = HyperliquidFetcher._normalize_trade_components(trade)
    trade["symbol"] = "PURR/USDC"
    trade["info"]["coin"] = "@107"
    legacy.update(
        id="101", source_ids=["101"], symbol=trade["symbol"],
        raw=[{"source": "fetch_my_trades", "data": trade}],
    )
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(legacy)])
    cache.update_metadata_from_events(cache.load())
    checkpoint = cache.load_metadata()["last_refresh_ms"]
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=_StaticFetcher([]), cache_path=tmp_path
    )

    await manager.ensure_loaded()
    assert manager.get_events() == cache.load() == []
    metadata = manager.cache.load_metadata()
    assert metadata["last_refresh_ms"] == checkpoint
    assert metadata["oldest_event_ts"] == metadata["newest_event_ts"] == 0


@pytest.mark.asyncio
async def test_hyperliquid_filters_spot_before_position_replay():
    trade = _hyperliquid_flip_trade("sell", 2)
    spot = deepcopy(trade)
    spot["symbol"] = "PURR/USDC"
    spot["info"]["coin"] = "@107"
    api = _FakeHyperliquidAPI([[spot, trade]])
    fetcher = HyperliquidFetcher(api)
    events = await fetcher.fetch(trade["timestamp"] - 1, trade["timestamp"] + 1, {})
    assert [event["id"] for event in events] == ["101:close", "101:open"]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["closedPnl", "startPosition"])
async def test_hyperliquid_uncertain_flip_does_not_confirm_history(tmp_path, missing):
    trade = _hyperliquid_flip_trade("sell", 2)
    del trade["info"][missing]
    timestamp = trade["timestamp"]
    manager = FillEventsManager(
        exchange="hyperliquid", user="test",
        fetcher=HyperliquidFetcher(_FakeHyperliquidAPI([[trade]])), cache_path=tmp_path,
    )

    with pytest.raises(fem.FillEventDataError, match="Hyperliquid"):
        await manager.refresh(start_ms=timestamp - 1, end_ms=timestamp + 1)

    assert manager.cache.load() == []
    assert manager.cache.load_metadata()["last_refresh_ms"] == 0
    assert not manager.get_coverage_status(start_ms=timestamp - 1)["ready"]


# ---------------------------------------------------------------------------
# FillEventsManager tests
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_events() -> List[Dict[str, object]]:
    base_ts = int((datetime.now(timezone.utc) - timedelta(hours=1)).timestamp() * 1000)
    return [
        dict(
            id="tid-1",
            timestamp=base_ts,
            datetime="",
            symbol="BTC/USDT",
            side="buy",
            qty=0.1,
            price=10,
            pnl=1.0,
            pb_order_type="entry",
            position_side="long",
            client_order_id="cid-1",
        ),
        dict(
            id="tid-2",
            timestamp=base_ts + 1_000,
            datetime="",
            symbol="ETH/USDT",
            side="sell",
            qty=0.2,
            price=20,
            pnl=-0.5,
            pb_order_type="close",
            position_side="short",
            client_order_id="cid-2",
        ),
    ]


@pytest.mark.asyncio
async def test_manager_refresh_persists_and_queries(tmp_path: Path, sample_events):
    cache_dir = tmp_path / "fills"
    fetcher = _StaticFetcher(sample_events)
    manager = FillEventsManager(
        exchange="example",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
        fallback_fee_fraction=0.0,
    )

    await manager.refresh()
    assert cache_dir.is_dir()
    assert list(cache_dir.glob("*.json"))

    assert pytest.approx(manager.get_pnl_sum()) == 0.5
    cumsum = manager.get_pnl_cumsum()
    assert cumsum[-1][1] == pytest.approx(0.5)
    last_ts = sample_events[-1]["timestamp"]
    assert manager.get_last_timestamp() == last_ts

    positions = manager.reconstruct_positions()
    assert positions["BTC/USDT:long"] == pytest.approx(0.1)
    assert positions["ETH/USDT:short"] == pytest.approx(-0.2)

    equity_curve = manager.reconstruct_equity_curve()
    assert equity_curve[-1][1] == pytest.approx(0.5)

    # Reload to ensure cache is used
    fetcher2 = _StaticFetcher([])
    manager2 = FillEventsManager(
        exchange="example",
        user="default",
        fetcher=fetcher2,
        cache_path=cache_dir,
    )
    await manager2.ensure_loaded()
    assert manager2.get_last_timestamp() == last_ts
    assert manager2.get_pnl_sum() == pytest.approx(0.5)


def test_manager_pnl_helpers_report_net_pnl(tmp_path: Path):
    ts = 1_700_000_000_000
    manager = FillEventsManager(
        exchange="bitget",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=tmp_path / "fills_net_pnl",
    )
    manager._events = [
        FillEvent.from_dict(
            {
                "id": "gross-profit",
                "timestamp": ts,
                "datetime": "",
                "symbol": "BTC/USDT",
                "side": "sell",
                "qty": -1.0,
                "price": 11.0,
                "pnl": 1.0,
                "fees": {"currency": "USDT", "cost": 0.1},
                "pb_order_type": "close",
                "position_side": "long",
                "client_order_id": "cid-1",
            }
        ),
        FillEvent.from_dict(
            {
                "id": "rebated-loss",
                "timestamp": ts + 1_000,
                "datetime": "",
                "symbol": "BTC/USDT",
                "side": "buy",
                "qty": 1.0,
                "price": 10.5,
                "pnl": -0.5,
                "fees": {"currency": "USDT", "cost": -0.05},
                "pb_order_type": "close",
                "position_side": "short",
                "client_order_id": "cid-2",
            }
        ),
    ]
    manager._loaded = True

    assert manager.get_pnl_sum() == pytest.approx(0.45)
    assert manager.get_pnl_cumsum()[-1][1] == pytest.approx(0.45)
    assert manager.reconstruct_equity_curve(starting_equity=10.0)[-1][1] == pytest.approx(10.45)


@pytest.mark.asyncio
async def test_manager_pnl_helpers_fail_on_pending_close_pnl(tmp_path: Path, sample_events):
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=tmp_path / "fills_pending",
    )
    events = [FillEvent.from_dict(dict(ev)) for ev in sample_events]
    pending_payload = dict(sample_events[-1])
    pending_payload["pnl_status"] = "pending"
    events[-1] = FillEvent.from_dict(pending_payload)
    manager._events = events
    manager._loaded = True

    with pytest.raises(RuntimeError, match="realized PnL pending"):
        manager.get_pnl_sum()
    with pytest.raises(RuntimeError, match="realized PnL pending"):
        manager.get_pnl_cumsum()
    with pytest.raises(RuntimeError, match="realized PnL pending"):
        manager.reconstruct_equity_curve()


@pytest.mark.asyncio
async def test_manager_refresh_latest_uses_overlap(tmp_path: Path, sample_events):
    cache_dir = tmp_path / "fills_latest"

    batches = [
        [
            dict(sample_events[0]),
            dict(sample_events[1]),
        ],
        [
            dict(
                id="tid-3",
                timestamp=sample_events[1]["timestamp"] + 500,
                datetime="",
                symbol="BTC/USDT",
                side="buy",
                qty=0.05,
                price=11,
                pnl=0.1,
                pb_order_type="entry",
                position_side="long",
                client_order_id="cid-3",
            )
        ],
    ]

    class _SequentialFetcher(BaseFetcher):
        def __init__(self, batches):
            self.batches = batches
            self.calls = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            batch = self.batches.pop(0) if self.batches else []
            if on_batch and batch:
                on_batch(batch)
            return batch

    fetcher = _SequentialFetcher(batches.copy())
    manager = FillEventsManager(
        exchange="bitget",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    await manager.refresh()
    assert len(manager.get_events()) == 2
    assert len(fetcher.calls) == 1

    await manager.refresh_latest()
    assert len(manager.get_events()) == 3
    assert len(fetcher.calls) == 2
    assert fetcher.calls[1][0] == sample_events[0]["timestamp"]


@pytest.mark.asyncio
async def test_hyperliquid_refresh_latest_counts_timestamp_cohorts_for_overlap(
    tmp_path: Path, sample_events
):
    base_timestamp = int(sample_events[0]["timestamp"])
    burst_timestamp = base_timestamp + 1_000

    def _event(event_id: str, timestamp: int) -> Dict[str, object]:
        return {
            "id": event_id,
            "timestamp": timestamp,
            "datetime": "",
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "qty": 0.01,
            "price": 10.0,
            "pnl": 0.0,
            "pb_order_type": "entry",
            "position_side": "long",
            "client_order_id": f"cid-{event_id}",
        }

    anchor = _event("anchor", base_timestamp)
    burst = [_event(f"burst-{index}", burst_timestamp) for index in range(25)]
    late_fill = _event("late-fill", base_timestamp)
    class _SinceFilteringSequencedFetcher(_SequencedFetcher):
        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            batch = [
                dict(event)
                for event in (self.batches.pop(0) if self.batches else [])
                if since_ms is None or int(event["timestamp"]) >= since_ms
            ]
            self.pnl_observations = (
                self.observations.pop(0) if self.observations else []
            )
            if on_batch and batch:
                on_batch(batch)
            return batch

    fetcher = _SinceFilteringSequencedFetcher(
        [[anchor, *burst], [anchor, late_fill, *burst]]
    )
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="default",
        fetcher=fetcher,
        cache_path=tmp_path / "hyperliquid_cohort_overlap",
    )

    await manager.refresh()
    metadata = manager.cache.load_metadata()
    metadata["last_refresh_ms"] = base_timestamp + 30 * 60_000
    manager.cache.save_metadata(metadata)

    await manager.refresh_latest(
        overlap=20,
        last_refresh_overlap_ms=10 * 60_000,
    )

    assert fetcher.calls[1][0] == base_timestamp
    assert "late-fill" in {event.id for event in manager.get_events()}


@pytest.mark.asyncio
async def test_manager_refresh_latest_can_bound_start_from_last_successful_refresh(
    tmp_path: Path, sample_events
):
    cache_dir = tmp_path / "fills_latest_bounded"
    last_refresh_ms = sample_events[-1]["timestamp"] + 24 * 60 * 60 * 1000
    overlap_ms = 60 * 60 * 1000

    class _RecordingFetcher(BaseFetcher):
        def __init__(self, batch):
            self.batch = batch
            self.calls = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            if on_batch and self.batch:
                on_batch(self.batch)
            batch = self.batch
            self.batch = []
            return batch

    fetcher = _RecordingFetcher([dict(event) for event in sample_events])
    manager = FillEventsManager(
        exchange="bitget",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    await manager.refresh()
    metadata = manager.cache.load_metadata()
    metadata["last_refresh_ms"] = last_refresh_ms
    manager.cache.save_metadata(metadata)

    await manager.refresh_latest(overlap=20, last_refresh_overlap_ms=overlap_ms)

    assert fetcher.calls[1] == (last_refresh_ms - overlap_ms, None)


@pytest.mark.asyncio
async def test_manager_replaces_synthetic_pnl_when_authoritative_arrives(
    tmp_path: Path,
):
    cache_dir = tmp_path / "fills_synthetic_replaced"
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    entry_ts = now_ms - 2 * 60_000
    pending_ts = entry_ts + 60_000
    last_refresh_ms = pending_ts + 4 * 60 * 60 * 1000
    overlap_ms = 10 * 60 * 1000

    entry_event = dict(
        id="entry",
        timestamp=entry_ts,
        datetime="",
        symbol="TON/USDT:USDT",
        side="buy",
        qty=10.0,
        price=2.0,
        pnl=0.0,
        pnl_status="complete",
        pb_order_type="entry_grid_long",
        position_side="long",
        client_order_id="cid-entry",
    )
    pending_event = dict(
        id="pending-close",
        timestamp=pending_ts,
        datetime="",
        symbol="TON/USDT:USDT",
        side="sell",
        qty=-4.0,
        price=2.5,
        pnl=0.0,
        pnl_status="pending",
        pb_order_type="close_unstuck_long",
        position_side="long",
        client_order_id="cid-pending",
    )
    enriched_event = dict(pending_event)
    enriched_event["pnl"] = 1.23
    enriched_event["pnl_status"] = "complete"

    fetcher = _SequencedFetcher([[entry_event, pending_event], [enriched_event]])
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
        fallback_fee_fraction=0.0,
    )

    await manager.refresh()
    close = manager.get_events(symbol="TON/USDT:USDT")[-1]
    assert close.pnl_status == "complete"
    assert close.pnl_source == fem.PNL_SOURCE_SYNTHETIC_EXACT
    assert close.pnl == pytest.approx(2.0)
    assert not FillEventsManager.pending_pnl_events(manager.get_events())

    metadata = manager.cache.load_metadata()
    metadata["last_refresh_ms"] = last_refresh_ms
    manager.cache.save_metadata(metadata)

    await manager.refresh_latest(overlap=20, last_refresh_overlap_ms=overlap_ms)

    assert fetcher.calls[1] == (
        max(0, pending_ts - fem.PENDING_PNL_REFRESH_MARGIN_MS),
        None,
    )
    close = manager.get_events(symbol="TON/USDT:USDT")[-1]
    assert close.pnl == pytest.approx(1.23)
    assert close.pnl_source == fem.PNL_SOURCE_AUTHORITATIVE
    assert not FillEventsManager.pending_pnl_events(manager.get_events())


@pytest.mark.asyncio
async def test_manager_reconciles_cycle_pnl_without_leaving_synthetic_anchor(
    tmp_path: Path,
    caplog,
):
    cache_dir = tmp_path / "fills_cycle_reconciled"
    entry_ts = 1_700_000_000_000

    entry_event = dict(
        id="entry",
        timestamp=entry_ts,
        datetime="",
        symbol="TON/USDT:USDT",
        side="buy",
        qty=10.0,
        price=10.0,
        pnl=0.0,
        pnl_status="complete",
        pb_order_type="entry_grid_long",
        position_side="long",
        client_order_id="cid-entry",
    )
    partial_close = dict(
        id="partial-close",
        timestamp=entry_ts + 60_000,
        datetime="",
        symbol="TON/USDT:USDT",
        side="sell",
        qty=-4.0,
        price=8.0,
        pnl=0.0,
        pnl_status="pending",
        pb_order_type="close_grid_long",
        position_side="long",
        client_order_id="cid-partial",
    )
    final_close = dict(
        id="final-close",
        timestamp=entry_ts + 120_000,
        datetime="",
        symbol="TON/USDT:USDT",
        side="sell",
        qty=-6.0,
        price=12.0,
        pnl=0.0,
        pnl_status="pending",
        pb_order_type="close_grid_long",
        position_side="long",
        client_order_id="cid-final",
    )

    fetcher = _StaticFetcher(
        [entry_event, partial_close, final_close],
        observations=[
            PnlObservation(
                scope="position_cycle",
                source="kucoin_positions_history",
                symbol="TON/USDT:USDT",
                position_side="long",
                realized_pnl=5.0,
                source_id="kucoin-cycle-1",
                close_time=entry_ts + 120_000,
            )
        ],
    )
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
        fallback_fee_fraction=0.0,
    )

    with caplog.at_level(logging.WARNING):
        await manager.refresh()

    events = manager.get_events(symbol="TON/USDT:USDT")
    by_id = {ev.id: ev for ev in events}
    assert by_id["partial-close"].pnl == pytest.approx(-7.6)
    assert by_id["final-close"].pnl == pytest.approx(12.6)
    assert sum(ev.pnl for ev in events if "close" in ev.pb_order_type) == pytest.approx(5.0)
    assert by_id["partial-close"].pnl_source == fem.PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED
    assert by_id["final-close"].pnl_source == fem.PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED
    assert not FillEventsManager.pending_pnl_events(events)
    assert not FillEventsManager.synthetic_pnl_events(events)

    await manager.refresh()
    refreshed_events = manager.get_events(symbol="TON/USDT:USDT")
    assert sum(ev.pnl for ev in refreshed_events if "close" in ev.pb_order_type) == pytest.approx(
        5.0
    )
    assert sum(
        "reconciled aggregate realized PnL to fill lifecycle" in record.message
        for record in caplog.records
    ) == 1

    reloaded = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher([]),
        cache_path=cache_dir,
    )
    await reloaded.ensure_loaded()
    reloaded_events = reloaded.get_events(symbol="TON/USDT:USDT")
    assert sum(ev.pnl for ev in reloaded_events if "close" in ev.pb_order_type) == pytest.approx(5.0)
    assert not FillEventsManager.synthetic_pnl_events(reloaded_events)


@pytest.mark.asyncio
async def test_manager_reconciles_multiple_closed_cycles_from_observations(
    tmp_path: Path,
):
    cache_dir = tmp_path / "fills_multiple_cycles_reconciled"
    entry_ts = 1_700_000_000_000
    events = [
        dict(
            id="entry-1",
            timestamp=entry_ts,
            datetime="",
            symbol="TON/USDT:USDT",
            side="buy",
            qty=1.0,
            price=10.0,
            pnl=0.0,
            pnl_status="complete",
            pb_order_type="entry_grid_long",
            position_side="long",
            client_order_id="cid-entry-1",
        ),
        dict(
            id="close-1",
            timestamp=entry_ts + 60_000,
            datetime="",
            symbol="TON/USDT:USDT",
            side="sell",
            qty=-1.0,
            price=11.0,
            pnl=0.0,
            pnl_status="pending",
            pb_order_type="close_grid_long",
            position_side="long",
            client_order_id="cid-close-1",
        ),
        dict(
            id="entry-2",
            timestamp=entry_ts + 120_000,
            datetime="",
            symbol="TON/USDT:USDT",
            side="buy",
            qty=1.0,
            price=20.0,
            pnl=0.0,
            pnl_status="complete",
            pb_order_type="entry_grid_long",
            position_side="long",
            client_order_id="cid-entry-2",
        ),
        dict(
            id="close-2",
            timestamp=entry_ts + 180_000,
            datetime="",
            symbol="TON/USDT:USDT",
            side="sell",
            qty=-1.0,
            price=22.0,
            pnl=0.0,
            pnl_status="pending",
            pb_order_type="close_grid_long",
            position_side="long",
            client_order_id="cid-close-2",
        ),
    ]
    observations = [
        PnlObservation(
            scope="position_cycle",
            source="kucoin_positions_history",
            symbol="TON/USDT:USDT",
            position_side="long",
            realized_pnl=1.0,
            source_id="kucoin-cycle-1",
            close_time=entry_ts + 60_000,
        ),
        PnlObservation(
            scope="position_cycle",
            source="kucoin_positions_history",
            symbol="TON/USDT:USDT",
            position_side="long",
            realized_pnl=2.0,
            source_id="kucoin-cycle-2",
            close_time=entry_ts + 180_000,
        ),
    ]
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher(events, observations=observations),
        cache_path=cache_dir,
        fallback_fee_fraction=0.0,
    )

    await manager.refresh()

    stored = manager.get_events(symbol="TON/USDT:USDT")
    by_id = {ev.id: ev for ev in stored}
    assert by_id["close-1"].pnl == pytest.approx(1.0)
    assert by_id["close-2"].pnl == pytest.approx(2.0)
    assert sum(ev.pnl for ev in stored if "close" in ev.pb_order_type) == pytest.approx(3.0)
    assert by_id["close-1"].pnl_source == fem.PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED
    assert by_id["close-2"].pnl_source == fem.PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED
    assert not FillEventsManager.synthetic_pnl_events(stored)


@pytest.mark.asyncio
async def test_manager_refresh_latest_keeps_synthetic_pnl_in_enrichment_window(
    tmp_path: Path,
):
    cache_dir = tmp_path / "fills_synthetic_window"
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    entry_ts = now_ms - 2 * 60_000
    close_ts = entry_ts + 1_000
    last_refresh_ms = close_ts + 40 * 60_000
    overlap_ms = 10 * 60_000

    entry = dict(
        id="entry",
        timestamp=entry_ts,
        datetime="",
        symbol="SOL/USDT:USDT",
        side="buy",
        qty=5.0,
        price=10.0,
        pnl=0.0,
        pnl_status="complete",
        pb_order_type="entry_grid_long",
        position_side="long",
        client_order_id="cid-entry",
    )
    pending_close = dict(
        id="close",
        timestamp=close_ts,
        datetime="",
        symbol="SOL/USDT:USDT",
        side="sell",
        qty=-2.0,
        price=12.0,
        pnl=0.0,
        pnl_status="pending",
        pb_order_type="close_grid_long",
        position_side="long",
        client_order_id="cid-close",
    )
    authoritative_close = dict(pending_close)
    authoritative_close["pnl"] = 9.99
    authoritative_close["pnl_status"] = "complete"
    later_events = [
        dict(
            id=f"later-{idx}",
            timestamp=close_ts + (idx + 1) * 60_000,
            datetime="",
            symbol="SOL/USDT:USDT",
            side="buy",
            qty=0.1,
            price=12.0 + idx,
            pnl=0.0,
            pnl_status="complete",
            pb_order_type="entry_grid_long",
            position_side="long",
            client_order_id=f"cid-later-{idx}",
        )
        for idx in range(30)
    ]

    class _SinceFilteringFetcher(BaseFetcher):
        def __init__(self, batches):
            self.batches = list(batches)
            self.calls: List[Tuple[Optional[int], Optional[int]]] = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            batch = [dict(ev) for ev in (self.batches.pop(0) if self.batches else [])]
            if since_ms is not None:
                batch = [ev for ev in batch if int(ev["timestamp"]) >= since_ms]
            if until_ms is not None:
                batch = [ev for ev in batch if int(ev["timestamp"]) <= until_ms]
            if on_batch and batch:
                on_batch(batch)
            return batch

    fetcher = _SinceFilteringFetcher(
        [
            [entry, pending_close, *later_events],
            [authoritative_close, *later_events],
        ]
    )
    manager = FillEventsManager(
        exchange="example",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    await manager.refresh()
    close = [ev for ev in manager.get_events(symbol="SOL/USDT:USDT") if ev.id == "close"][0]
    assert close.pnl == pytest.approx(4.0)
    assert close.pnl_source == fem.PNL_SOURCE_SYNTHETIC_EXACT

    metadata = manager.cache.load_metadata()
    metadata["last_refresh_ms"] = last_refresh_ms
    manager.cache.save_metadata(metadata)

    await manager.refresh_latest(overlap=20, last_refresh_overlap_ms=overlap_ms)

    assert fetcher.calls[1] == (
        max(0, close_ts - fem.PENDING_PNL_REFRESH_MARGIN_MS),
        None,
    )
    close = [ev for ev in manager.get_events(symbol="SOL/USDT:USDT") if ev.id == "close"][0]
    assert close.pnl == pytest.approx(9.99)
    assert close.pnl_source == fem.PNL_SOURCE_AUTHORITATIVE


@pytest.mark.asyncio
async def test_manager_refresh_latest_skips_old_synthetic_pnl_repair_window(
    tmp_path: Path,
):
    cache_dir = tmp_path / "fills_old_synthetic_window"
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    entry_ts = now_ms - 30 * 24 * 60 * 60 * 1000
    close_ts = entry_ts + 1_000
    later_events = [
        dict(
            id=f"later-{idx}",
            timestamp=close_ts + (idx + 1) * 60_000,
            datetime="",
            symbol="SOL/USDT:USDT",
            side="buy",
            qty=0.1,
            price=12.0 + idx,
            pnl=0.0,
            pnl_status="complete",
            pb_order_type="entry_grid_long",
            position_side="long",
            client_order_id=f"cid-later-{idx}",
        )
        for idx in range(30)
    ]
    events = [
        dict(
            id="entry",
            timestamp=entry_ts,
            datetime="",
            symbol="SOL/USDT:USDT",
            side="buy",
            qty=5.0,
            price=10.0,
            pnl=0.0,
            pnl_status="complete",
            pb_order_type="entry_grid_long",
            position_side="long",
            client_order_id="cid-entry",
        ),
        dict(
            id="close",
            timestamp=close_ts,
            datetime="",
            symbol="SOL/USDT:USDT",
            side="sell",
            qty=-2.0,
            price=12.0,
            pnl=0.0,
            pnl_status="pending",
            pb_order_type="close_grid_long",
            position_side="long",
            client_order_id="cid-close",
        ),
        *later_events,
    ]

    class _RecordingFetcher(BaseFetcher):
        def __init__(self, batches):
            self.batches = list(batches)
            self.calls: List[Tuple[Optional[int], Optional[int]]] = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            batch = [dict(ev) for ev in (self.batches.pop(0) if self.batches else [])]
            if since_ms is not None:
                batch = [ev for ev in batch if int(ev["timestamp"]) >= since_ms]
            if until_ms is not None:
                batch = [ev for ev in batch if int(ev["timestamp"]) <= until_ms]
            if on_batch and batch:
                on_batch(batch)
            return batch

    fetcher = _RecordingFetcher([events, events])
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    await manager.refresh()
    close = [ev for ev in manager.get_events(symbol="SOL/USDT:USDT") if ev.id == "close"][0]
    assert close.pnl_source == fem.PNL_SOURCE_SYNTHETIC_EXACT

    metadata = manager.cache.load_metadata()
    metadata["last_refresh_ms"] = close_ts + 40 * 60_000
    manager.cache.save_metadata(metadata)

    await manager.refresh_latest(overlap=20, last_refresh_overlap_ms=10 * 60_000)

    assert fetcher.calls[1][1] is None
    assert fetcher.calls[1][0] > close_ts
    assert fetcher.calls[1][0] != max(0, close_ts - fem.PENDING_PNL_REFRESH_MARGIN_MS)


@pytest.mark.asyncio
async def test_manager_targeted_repair_heals_old_degraded_pnl(tmp_path: Path):
    cache_dir = tmp_path / "fills_old_degraded_targeted_repair"
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    entry_ts = now_ms - 28 * 24 * 60 * 60 * 1000
    close_ts = entry_ts + 60_000
    entry = dict(
        id="entry",
        timestamp=entry_ts,
        datetime="",
        symbol="SOL/USDT:USDT",
        side="buy",
        qty=5.0,
        price=100.0,
        pnl=0.0,
        pnl_status="complete",
        pb_order_type="entry_grid_long",
        position_side="long",
        client_order_id="cid-entry",
    )
    pending_close = dict(
        id="close",
        timestamp=close_ts,
        datetime="",
        symbol="SOL/USDT:USDT",
        side="sell",
        qty=-6.0,
        price=103.0,
        pnl=0.0,
        pnl_status="pending",
        pb_order_type="close_grid_long",
        position_side="long",
        client_order_id="cid-close",
    )
    authoritative_close = dict(pending_close)
    authoritative_close["pnl"] = 12.0
    authoritative_close["pnl_status"] = "complete"

    class _RecordingFetcher(BaseFetcher):
        def __init__(self):
            self.calls: List[Tuple[Optional[int], Optional[int]]] = []
            self.batches = [[entry, pending_close], [authoritative_close], []]

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            batch = [dict(event) for event in self.batches.pop(0)]
            if since_ms is not None:
                batch = [event for event in batch if event["timestamp"] >= since_ms]
            if until_ms is not None:
                batch = [event for event in batch if event["timestamp"] <= until_ms]
            if on_batch and batch:
                on_batch(batch)
            return batch

    fetcher = _RecordingFetcher()
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
        fallback_fee_fraction=0.0,
    )

    await manager.refresh()
    close = next(event for event in manager.get_events() if event.id == "close")
    assert close.pnl_source == fem.PNL_SOURCE_SYNTHETIC_DEGRADED
    assert close.pnl_synthetic_reason == "close_exceeds_known_position"
    previous_refresh_ms = close_ts + 2 * 60 * 60 * 1000
    metadata = manager.cache.load_metadata()
    metadata["last_refresh_ms"] = previous_refresh_ms
    manager.cache.save_metadata(metadata)

    report = await manager.refresh_degraded_pnl_events(
        start_ms=entry_ts - 60_000,
        end_ms=now_ms,
    )

    assert fetcher.calls[1] == (
        max(entry_ts - 60_000, close_ts - fem.PENDING_PNL_REFRESH_MARGIN_MS),
        close_ts + fem.KUCOIN_POSITION_HISTORY_LOOKAHEAD_MS,
    )
    assert report == {
        "attempted": True,
        "before_count": 1,
        "repaired_count": 1,
        "remaining_count": 0,
        "range_count": 1,
        "total_range_count": 1,
        "deferred_range_count": 0,
    }
    assert manager.cache.load_metadata()["last_refresh_ms"] == previous_refresh_ms
    close = next(event for event in manager.get_events() if event.id == "close")
    assert close.pnl == pytest.approx(12.0)
    assert close.pnl_source == fem.PNL_SOURCE_AUTHORITATIVE
    assert not FillEventsManager.degraded_pnl_events(manager.get_events())

    overlap_ms = 60_000
    await manager.refresh_latest(
        overlap=20,
        last_refresh_overlap_ms=overlap_ms,
    )
    assert fetcher.calls[2] == (previous_refresh_ms - overlap_ms, None)


@pytest.mark.asyncio
async def test_manager_degraded_pnl_repair_caps_and_rotates_ranges(tmp_path: Path):
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=BaseFetcher(),
        cache_path=tmp_path / "fills_degraded_repair_cap",
    )
    start_ms = 1_700_000_000_000
    interval_spacing_ms = 60_000
    manager._events = [
        types.SimpleNamespace(
            timestamp=start_ms + index * interval_spacing_ms,
            pnl_source=fem.PNL_SOURCE_SYNTHETIC_DEGRADED,
        )
        for index in range(6)
    ]
    manager._loaded = True
    manager.refresh = AsyncMock()

    first = await manager.refresh_degraded_pnl_events(
        start_ms=start_ms - 10 * 60_000,
        end_ms=start_ms + 20 * 60_000,
    )
    first_calls = list(manager.refresh.await_args_list)

    assert first["range_count"] == fem.DEGRADED_PNL_REPAIR_MAX_INTERVALS_PER_CYCLE
    assert first["total_range_count"] == 6
    assert first["deferred_range_count"] == 2
    assert len(first_calls) == 4
    assert all(call.kwargs["mark_refreshed"] is False for call in first_calls)
    assert all(
        call.kwargs["end_ms"] - call.kwargs["start_ms"]
        <= fem.PENDING_PNL_REFRESH_MARGIN_MS
        + fem.KUCOIN_POSITION_HISTORY_LOOKAHEAD_MS
        for call in first_calls
    )

    manager.refresh.reset_mock()
    second = await manager.refresh_degraded_pnl_events(
        start_ms=start_ms - 10 * 60_000,
        end_ms=start_ms + 20 * 60_000,
    )
    second_calls = list(manager.refresh.await_args_list)

    assert second["range_count"] == 2
    assert second["total_range_count"] == 6
    assert second["deferred_range_count"] == 0
    assert len(second_calls) == 2
    assert {
        (
            call.kwargs["start_ms"],
            call.kwargs["end_ms"],
        )
        for call in first_calls
    }.isdisjoint(
        {
            (
                call.kwargs["start_ms"],
                call.kwargs["end_ms"],
            )
            for call in second_calls
        }
    )


@pytest.mark.asyncio
async def test_manager_degraded_pnl_repair_advances_bounded_auxiliary_windows(
    tmp_path: Path,
):
    class _DelayedPnlFetcher(BaseFetcher):
        async def fetch_degraded_pnl_repair(self, *args, **kwargs):
            return []

    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=_DelayedPnlFetcher(),
        cache_path=tmp_path / "fills_degraded_delayed_aux",
    )
    event_ts = 1_700_000_000_000
    upper_bound = event_ts + 3 * fem.DEGRADED_PNL_REPAIR_MAX_INTERVAL_SPAN_MS
    manager._events = [
        types.SimpleNamespace(
            id="close-1",
            source_ids=["trade-1"],
            timestamp=event_ts,
            pnl_source=fem.PNL_SOURCE_SYNTHETIC_DEGRADED,
        )
    ]
    manager._loaded = True
    manager.refresh = AsyncMock()

    await manager.refresh_degraded_pnl_events(
        start_ms=event_ts - 10 * 60_000,
        end_ms=upper_bound,
    )
    first_aux_range = manager.refresh.await_args.kwargs[
        "degraded_pnl_aux_range"
    ]

    manager.refresh.reset_mock()
    await manager.refresh_degraded_pnl_events(
        start_ms=event_ts - 10 * 60_000,
        end_ms=upper_bound,
    )
    second_aux_range = manager.refresh.await_args.kwargs[
        "degraded_pnl_aux_range"
    ]

    assert first_aux_range[1] - first_aux_range[0] <= (
        fem.DEGRADED_PNL_REPAIR_MAX_INTERVAL_SPAN_MS
    )
    assert second_aux_range[0] == first_aux_range[1]
    assert second_aux_range[1] > first_aux_range[1]
    assert manager.refresh.await_args.kwargs["start_ms"] == (
        event_ts - fem.PENDING_PNL_REFRESH_MARGIN_MS
    )
    assert manager.refresh.await_args.kwargs["end_ms"] == (
        event_ts + fem.KUCOIN_POSITION_HISTORY_LOOKAHEAD_MS
    )


@pytest.mark.asyncio
async def test_manager_synthesizes_pending_close_pnl_with_contract_value(
    tmp_path: Path, caplog
):
    entry_ts = 1_700_000_000_000
    close_ts = entry_ts + 1_000
    events = [
        dict(
            id="entry-contract",
            timestamp=entry_ts,
            datetime="",
            symbol="BTC/USDT:USDT",
            side="buy",
            qty=1.0,
            price=10.0,
            pnl=0.0,
            pnl_status="complete",
            fees=None,
            raw=[{"source": "fetch_my_trades", "data": {"cost": "1.0"}}],
            pb_order_type="entry_grid_long",
            position_side="long",
            client_order_id="cid-entry",
        ),
        dict(
            id="close-contract",
            timestamp=close_ts,
            datetime="",
            symbol="BTC/USDT:USDT",
            side="sell",
            qty=-1.0,
            price=20.0,
            pnl=0.0,
            pnl_status="pending",
            fees={"currency": "USDT", "cost": 0.1},
            raw=[{"source": "fetch_my_trades", "data": {"cost": "2.0"}}],
            pb_order_type="close_grid_long",
            position_side="long",
            client_order_id="cid-close",
        ),
    ]
    manager = FillEventsManager(
        exchange="example",
        user="default",
        fetcher=_StaticFetcher(events),
        cache_path=tmp_path / "fills_synthetic_exact",
        max_abs_fee_fraction=1.0,
    )

    with caplog.at_level(logging.WARNING, logger=fem.logger.name):
        await manager.refresh()

    close = manager.get_events(symbol="BTC/USDT:USDT")[-1]
    assert close.pnl_status == "complete"
    assert close.pnl_source == fem.PNL_SOURCE_SYNTHETIC_EXACT
    assert close.pnl_synthetic_reason == ""
    assert close.pnl == pytest.approx(1.0)
    assert close.fee_paid == pytest.approx(-0.1)
    assert not FillEventsManager.pending_pnl_events(manager.get_events())
    assert any(
        "synthesized missing realized PnL from fill events" in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_manager_synthesizes_degraded_pnl_when_cache_starts_mid_position(
    tmp_path: Path,
):
    event = dict(
        id="orphan-close",
        timestamp=1_700_000_000_000,
        datetime="",
        symbol="ETH/USDT:USDT",
        side="sell",
        qty=-2.0,
        price=1500.0,
        pnl=0.42,
        pnl_status="pending",
        pb_order_type="close_grid_long",
        position_side="long",
        client_order_id="cid-close",
    )
    manager = FillEventsManager(
        exchange="example",
        user="default",
        fetcher=_StaticFetcher([event]),
        cache_path=tmp_path / "fills_synthetic_degraded",
    )

    await manager.refresh()

    close = manager.get_events(symbol="ETH/USDT:USDT")[0]
    assert close.pnl_status == "complete"
    assert close.pnl_source == fem.PNL_SOURCE_SYNTHETIC_DEGRADED
    assert close.pnl_synthetic_reason == "incomplete_position_basis"
    assert close.pnl == pytest.approx(0.42)
    assert not FillEventsManager.pending_pnl_events(manager.get_events())


@pytest.mark.asyncio
async def test_manager_preserves_synthetic_pnl_when_later_fetch_is_still_pending(
    tmp_path: Path,
):
    entry_ts = 1_700_000_000_000
    close_ts = entry_ts + 1_000
    entry = dict(
        id="entry",
        timestamp=entry_ts,
        datetime="",
        symbol="SOL/USDT:USDT",
        side="buy",
        qty=5.0,
        price=10.0,
        pnl=0.0,
        pnl_status="complete",
        pb_order_type="entry_grid_long",
        position_side="long",
        client_order_id="cid-entry",
    )
    close = dict(
        id="close",
        timestamp=close_ts,
        datetime="",
        symbol="SOL/USDT:USDT",
        side="sell",
        qty=-2.0,
        price=12.0,
        pnl=0.0,
        pnl_status="pending",
        pb_order_type="close_grid_long",
        position_side="long",
        client_order_id="cid-close",
    )
    later_pending = dict(close)
    later_pending["pnl"] = 0.0
    fetcher = _SequencedFetcher([[entry, close], [later_pending]])
    manager = FillEventsManager(
        exchange="example",
        user="default",
        fetcher=fetcher,
        cache_path=tmp_path / "fills_synthetic_preserved",
    )

    await manager.refresh()
    await manager.refresh_latest()

    close_event = manager.get_events(symbol="SOL/USDT:USDT")[-1]
    assert close_event.pnl_status == "complete"
    assert close_event.pnl_source == fem.PNL_SOURCE_SYNTHETIC_EXACT
    assert close_event.pnl == pytest.approx(4.0)


@pytest.mark.asyncio
async def test_manager_refresh_records_successful_empty_refresh(tmp_path: Path):
    cache_dir = tmp_path / "fills_empty_refresh"

    class _EmptyFetcher(BaseFetcher):
        def __init__(self):
            self.calls = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            return []

    fetcher = _EmptyFetcher()
    manager = FillEventsManager(
        exchange="bitget",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    await manager.refresh()
    metadata = manager.cache.load_metadata()

    assert fetcher.calls == [(None, None)]
    assert metadata["last_refresh_ms"] > 0
    assert manager.get_events() == []


@pytest.mark.asyncio
async def test_manager_cache_load_does_not_advance_last_exchange_refresh(
    tmp_path: Path, sample_events
):
    cache_dir = tmp_path / "fills_local_load_preserves_refresh"
    cached = [FillEvent.from_dict(dict(event)) for event in sample_events]
    cache = FillEventCache(cache_dir)
    cache.save(cached)
    previous_refresh_ms = sample_events[-1]["timestamp"] + 60_000
    cache.save_metadata(
        {
            "last_refresh_ms": previous_refresh_ms,
            "oldest_event_ts": sample_events[0]["timestamp"],
            "newest_event_ts": sample_events[-1]["timestamp"],
            "covered_start_ms": sample_events[0]["timestamp"],
            "known_gaps": [],
            "history_scope": "window",
            "pnl_contract": fem.PNL_CONTRACT_CURRENT,
            "coverage_contract": fem.BITGET_FILL_COVERAGE_CONTRACT,
        }
    )
    fetcher = _StaticFetcher([])
    manager = FillEventsManager(
        exchange="example",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    await manager.ensure_loaded()

    assert manager.cache.load_metadata()["last_refresh_ms"] == previous_refresh_ms


@pytest.mark.asyncio
async def test_manager_refresh_logs_slow_successful_fetcher_request_timing_at_debug(
    tmp_path: Path, caplog, monkeypatch
):
    cache_dir = tmp_path / "fills_request_timing"

    class _Api:
        async def fetch_a(self):
            return {"ok": True}

        async def fetch_b(self):
            return {"ok": True}

    class _ApiFetcher(BaseFetcher):
        def __init__(self):
            self.api = _Api()

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            await self.api.fetch_a()
            await self.api.fetch_b()
            await self.api.fetch_b()
            return []

    manager = FillEventsManager(
        exchange="bitget",
        user="default",
        fetcher=_ApiFetcher(),
        cache_path=cache_dir,
    )
    monotonic_times = iter([0.0] * 7 + [11.0])
    with monkeypatch.context() as timing_patch:
        timing_patch.setattr(
            fem.time,
            "monotonic",
            lambda: next(monotonic_times, 11.0),
        )
        with caplog.at_level(logging.DEBUG, logger=fem.logger.name):
            await manager.refresh(start_ms=123, end_ms=456)

    timing_records = [
        record
        for record in caplog.records
        if "[fills] fetcher request timing" in record.message
    ]
    assert len(timing_records) == 1
    assert timing_records[0].levelno == logging.DEBUG
    assert "elapsed=11000ms" in timing_records[0].message
    assert "requests=3" in timing_records[0].message
    assert "fetch_b:n=2" in timing_records[0].message
    assert "range=1970-01-01 00:00:00..1970-01-01 00:00:00" in timing_records[0].message


@pytest.mark.asyncio
async def test_manager_refresh_logs_bounded_fetcher_error_type_without_secret(
    tmp_path: Path, caplog
):
    cache_dir = tmp_path / "fills_request_error_timing"
    secret = "api_key=fill-fetch-secret"
    secret_error_type = type("ApiKeyFetchSecretError", (RuntimeError,), {})

    class _Api:
        async def fetch_a(self):
            raise secret_error_type(secret)

    class _ApiFetcher(BaseFetcher):
        def __init__(self):
            self.api = _Api()

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            await self.api.fetch_a()
            return []

    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_ApiFetcher(),
        cache_path=cache_dir,
    )

    with caplog.at_level(logging.INFO, logger=fem.logger.name):
        with pytest.raises(RuntimeError, match=secret):
            await manager.refresh(start_ms=123, end_ms=456)

    timing_records = [
        record
        for record in caplog.records
        if "[fills] fetcher request timing" in record.message
    ]
    assert len(timing_records) == 1
    assert timing_records[0].levelno == logging.INFO
    assert "fetch_a:n=1" in timing_records[0].message
    assert "err_type=RuntimeError" in timing_records[0].message
    assert "err_msg=" not in timing_records[0].message
    assert secret_error_type.__name__ not in timing_records[0].message
    assert secret not in caplog.text


def test_fill_fetch_request_timing_error_type_rejects_sensitive_and_hostile_metadata():
    class _HostileExceptionMeta(type):
        @property
        def __name__(cls):
            raise RuntimeError("api_key=super-secret-value")

    class _HostileError(RuntimeError, metaclass=_HostileExceptionMeta):
        pass

    long_safe_name = "SafeError" + "x" * 100
    stats = fem.FillFetchRequestStats()
    stats.record("safe", 0, ok=False)
    stats.record_error_detail("safe", type(long_safe_name, (RuntimeError,), {})())
    stats.record("sensitive", 0, ok=False)
    stats.record_error_detail("sensitive", type("ApiKeyProdSecret", (RuntimeError,), {})())
    stats.record("hostile", 0, ok=False)
    stats.record_error_detail("hostile", _HostileError("api_key=super-secret-value"))

    rendered = stats.format_endpoints()

    assert "err_type=RuntimeError" in rendered
    assert long_safe_name not in rendered
    assert rendered.count("err_type=RuntimeError") == 2
    assert rendered.count("err_type=Error") == 1
    assert "api_key=super-secret-value" not in rendered
    assert "ApiKeyProdSecret" not in rendered


def test_fill_event_cache_disk_full_raises_clear_error(tmp_path: Path, monkeypatch, sample_events):
    cache = FillEventCache(tmp_path / "fills_disk_full")
    event = FillEvent.from_dict(dict(sample_events[0]))

    def fail_replace(src, dst):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(fem.os, "replace", fail_replace)

    with pytest.raises(FillEventCacheDiskFullError, match="disk full"):
        cache.save([event])

    with pytest.raises(FillEventCacheDiskFullError, match="disk full"):
        cache.save_metadata({"last_refresh_ms": event.timestamp})


def test_fill_event_cache_load_ignores_metadata_file(tmp_path: Path, sample_events, caplog):
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(dict(sample_events[0]))])
    cache.save_metadata(
        {
            "last_refresh_ms": sample_events[0]["timestamp"],
            "oldest_event_ts": sample_events[0]["timestamp"],
            "newest_event_ts": sample_events[0]["timestamp"],
            "covered_start_ms": sample_events[0]["timestamp"],
            "known_gaps": [],
            "history_scope": "window",
        }
    )

    with caplog.at_level(logging.DEBUG):
        loaded = cache.load()

    assert [event.id for event in loaded] == [sample_events[0]["id"]]
    assert not any("metadata.json" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_manager_refresh_for_lookback_persists_coverage_across_restart(tmp_path: Path):
    cache_dir = tmp_path / "fills_lookback_coverage"
    start_ms = 1_700_000_000_000
    event_ts = start_ms + 2 * 24 * 60 * 60 * 1000
    event = dict(
        id="late-fill-1",
        timestamp=event_ts,
        datetime="",
        symbol="BTC/USDT",
        side="buy",
        qty=0.1,
        price=10.0,
        pnl=0.0,
        pb_order_type="entry",
        position_side="long",
        client_order_id="cid-late-fill-1",
    )

    class _RecordingFetcher(BaseFetcher):
        def __init__(self, batches):
            self.batches = list(batches)
            self.calls: List[Tuple[Optional[int], Optional[int]]] = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            batch = self.batches.pop(0) if self.batches else []
            if on_batch and batch:
                on_batch(batch)
            return batch

    fetcher1 = _RecordingFetcher([[dict(event)]])
    manager1 = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=fetcher1,
        cache_path=cache_dir,
    )

    await manager1.refresh_for_lookback(start_ms=start_ms)

    assert fetcher1.calls == [(start_ms, None)]
    assert manager1.cache.load_metadata()["covered_start_ms"] == start_ms
    assert manager1.get_events()[0].timestamp == event_ts

    fetcher2 = _RecordingFetcher([[]])
    manager2 = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=fetcher2,
        cache_path=cache_dir,
    )

    await manager2.refresh_for_lookback(start_ms=start_ms)

    assert fetcher2.calls == [(event_ts, None)]


@pytest.mark.asyncio
async def test_manager_refresh_for_lookback_rebuilds_when_metadata_claims_history_but_cache_is_empty(
    tmp_path: Path,
):
    cache_dir = tmp_path / "fills_lookback_rebuild"
    start_ms = 1_700_000_000_000

    class _RecordingFetcher(BaseFetcher):
        def __init__(self):
            self.calls: List[Tuple[Optional[int], Optional[int]]] = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            return []

    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=_RecordingFetcher(),
        cache_path=cache_dir,
    )
    manager.cache.save_metadata(
        {
            "last_refresh_ms": 1,
            "oldest_event_ts": start_ms + 86_400_000,
            "newest_event_ts": start_ms + 172_800_000,
            "covered_start_ms": start_ms,
            "known_gaps": [],
        }
    )

    await manager.refresh_for_lookback(start_ms=start_ms)

    assert manager.fetcher.calls == [(start_ms, None)]
    metadata = manager.cache.load_metadata()
    assert metadata["oldest_event_ts"] == 0
    assert metadata["newest_event_ts"] == 0
    assert manager.get_coverage_status(start_ms=start_ms) == {
        "ready": True,
        "reason": "window_covered",
        "history_scope": "unknown",
        "covered_start_ms": start_ms,
        "oldest_event_ts": 0,
    }


@pytest.mark.asyncio
async def test_manager_coverage_rejects_metadata_claiming_missing_events(tmp_path: Path):
    start_ms = 1_700_000_000_000
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=MagicMock(),
        cache_path=tmp_path / "fills_coverage_metadata_mismatch",
    )
    manager.cache.save_metadata(
        {
            "oldest_event_ts": start_ms + 60_000,
            "newest_event_ts": start_ms + 120_000,
            "covered_start_ms": start_ms,
            "history_scope": "window",
            "known_gaps": [],
        }
    )
    await manager.ensure_loaded()
    manager.get_events = MagicMock(side_effect=AssertionError("coverage copied events"))

    assert manager.get_coverage_status(start_ms=start_ms) == {
        "ready": False,
        "reason": "cache_metadata_event_mismatch",
        "history_scope": "window",
        "covered_start_ms": start_ms,
        "oldest_event_ts": start_ms + 60_000,
    }
    manager.get_events.assert_not_called()


@pytest.mark.asyncio
async def test_manager_coverage_accepts_proven_empty_window(tmp_path: Path):
    start_ms = 1_700_000_000_000
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=MagicMock(),
        cache_path=tmp_path / "fills_coverage_empty_window",
    )
    manager.cache.save_metadata(
        {
            "oldest_event_ts": 0,
            "newest_event_ts": 0,
            "covered_start_ms": start_ms,
            "history_scope": "window",
            "known_gaps": [],
        }
    )
    await manager.ensure_loaded()

    assert manager.get_coverage_status(start_ms=start_ms)["reason"] == "window_covered"
    assert manager.get_coverage_status(start_ms=start_ms)["ready"] is True


@pytest.mark.asyncio
async def test_manager_coverage_rejects_malformed_known_gap(tmp_path: Path):
    start_ms = 1_700_000_000_000
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=MagicMock(),
        cache_path=tmp_path / "fills_coverage_malformed_gap",
    )
    manager.cache.save_metadata(
        {
            "oldest_event_ts": 0,
            "newest_event_ts": 0,
            "covered_start_ms": start_ms,
            "history_scope": "window",
            "known_gaps": [
                {
                    "start_ts": start_ms + 120_000,
                    "end_ts": start_ms + 60_000,
                    "reason": "fetch_failed",
                    "confidence": 0.0,
                }
            ],
        }
    )
    await manager.ensure_loaded()

    status = manager.get_coverage_status(
        start_ms=start_ms,
        end_ms=start_ms + 180_000,
    )

    assert status["ready"] is False
    assert status["reason"] == "malformed_known_gap"


@pytest.mark.asyncio
@pytest.mark.parametrize("known_gaps", [None, {"reason": "fetch_failed"}])
async def test_manager_coverage_rejects_malformed_known_gap_container(
    tmp_path: Path,
    known_gaps: object,
):
    start_ms = 1_700_000_000_000
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=MagicMock(),
        cache_path=tmp_path / "fills_coverage_malformed_gap_container",
    )
    manager.cache.save_metadata(
        {
            "oldest_event_ts": 0,
            "newest_event_ts": 0,
            "covered_start_ms": start_ms,
            "history_scope": "window",
            "known_gaps": known_gaps,
        }
    )
    await manager.ensure_loaded()

    status = manager.get_coverage_status(start_ms=start_ms)

    assert status["ready"] is False
    assert status["reason"] == "malformed_known_gap"
    assert status["gap_reason"] == "malformed"


@pytest.mark.asyncio
async def test_manager_coverage_allows_confirmed_legitimate_gap(tmp_path: Path):
    start_ms = 1_700_000_000_000
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=MagicMock(),
        cache_path=tmp_path / "fills_coverage_confirmed_gap",
    )
    manager.cache.save_metadata(
        {
            "oldest_event_ts": 0,
            "newest_event_ts": 0,
            "covered_start_ms": start_ms,
            "history_scope": "window",
            "known_gaps": [
                {
                    "start_ts": start_ms + 60_000,
                    "end_ts": start_ms + 120_000,
                    "reason": "confirmed_legitimate",
                    "confidence": 1.0,
                }
            ],
        }
    )
    await manager.ensure_loaded()

    status = manager.get_coverage_status(
        start_ms=start_ms,
        end_ms=start_ms + 180_000,
    )

    assert status["ready"] is True
    assert status["reason"] == "window_covered"


@pytest.mark.asyncio
async def test_manager_refresh_for_lookback_preserves_metadata_only_no_fill_coverage(tmp_path: Path):
    cache_dir = tmp_path / "fills_lookback_no_fill_coverage"
    start_ms = 1_700_000_000_000

    class _RecordingFetcher(BaseFetcher):
        def __init__(self):
            self.calls: List[Tuple[Optional[int], Optional[int]]] = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            return []

    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=_RecordingFetcher(),
        cache_path=cache_dir,
    )
    manager.cache.save_metadata(
        {
            "last_refresh_ms": 1,
            "oldest_event_ts": 0,
            "newest_event_ts": 0,
            "covered_start_ms": start_ms,
            "known_gaps": [],
        }
    )

    await manager.refresh_for_lookback(start_ms=start_ms)

    assert manager.fetcher.calls == [(None, None)]


@pytest.mark.asyncio
async def test_manager_refresh_for_lookback_retries_known_gap_before_latest(tmp_path: Path):
    cache_dir = tmp_path / "fills_lookback_known_gap"
    cache = FillEventCache(cache_dir)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=2)).timestamp() * 1000)
    gap_start = start_ms + 60 * 60 * 1000
    gap_end = start_ms + 2 * 60 * 60 * 1000
    event_ts = start_ms + 3 * 60 * 60 * 1000
    event = FillEvent.from_dict(
        dict(
            id="post-gap-fill",
            timestamp=event_ts,
            datetime="",
            symbol="BTC/USDT",
            side="buy",
            qty=0.1,
            price=10,
            pnl=0.0,
            pb_order_type="entry",
            position_side="long",
            client_order_id="cid-post-gap-fill",
        )
    )
    cache.save([event])
    cache.save_metadata(
        {
            "last_refresh_ms": event_ts,
            "oldest_event_ts": event_ts,
            "newest_event_ts": event_ts,
            "covered_start_ms": start_ms,
            "history_scope": "window",
            "known_gaps": [
                {
                    "start_ts": gap_start,
                    "end_ts": gap_end,
                    "retry_count": 0,
                    "reason": GAP_REASON_FETCH_FAILED,
                    "confidence": 0.0,
                }
            ],
        }
    )

    class _RecordingFetcher(BaseFetcher):
        def __init__(self):
            self.calls: List[Tuple[Optional[int], Optional[int]]] = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            if on_batch:
                on_batch([])
            return []

    fetcher = _RecordingFetcher()
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    await manager.refresh_for_lookback(start_ms=start_ms)

    assert fetcher.calls[0] == (gap_start, gap_end)
    assert fetcher.calls[1] == (event_ts, None)
    assert manager.cache.get_known_gaps() == []


@pytest.mark.asyncio
async def test_manager_refresh_for_lookback_retries_failed_range_regardless_of_attempt_count(
    tmp_path: Path,
):
    cache_dir = tmp_path / "fills_lookback_exhausted_gap"
    cache = FillEventCache(cache_dir)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=2)).timestamp() * 1000)
    gap_start = start_ms + 60 * 60 * 1000
    gap_end = start_ms + 2 * 60 * 60 * 1000
    event_ts = start_ms + 3 * 60 * 60 * 1000
    event = FillEvent.from_dict(
        dict(
            id="post-gap-fill",
            timestamp=event_ts,
            datetime="",
            symbol="BTC/USDT",
            side="buy",
            qty=0.1,
            price=10,
            pnl=0.0,
            pb_order_type="entry",
            position_side="long",
            client_order_id="cid-post-gap-fill",
        )
    )
    cache.save([event])
    cache.save_metadata(
        {
            "coverage_contract": "bybit_execution_pages_v1",
            "last_refresh_ms": event_ts,
            "oldest_event_ts": event_ts,
            "newest_event_ts": event_ts,
            "covered_start_ms": start_ms,
            "history_scope": "window",
            "known_gaps": [
                {
                    "start_ts": gap_start,
                    "end_ts": gap_end,
                    "retry_count": 3,
                    "reason": GAP_REASON_FETCH_FAILED,
                    "confidence": 0.0,
                }
            ],
        }
    )

    class _RecordingFetcher(BaseFetcher):
        def __init__(self):
            self.calls: List[Tuple[Optional[int], Optional[int]]] = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            if on_batch:
                on_batch([])
            return []

    fetcher = _RecordingFetcher()
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    completed = await manager.refresh_for_lookback(start_ms=start_ms)

    assert completed is True
    assert fetcher.calls == [(gap_start, gap_end), (event_ts, None)]
    assert manager.cache.get_known_gaps() == []


@pytest.mark.asyncio
async def test_manager_known_gap_retry_preserves_checkpoint_when_tail_refresh_fails(
    tmp_path: Path,
):
    cache_dir = tmp_path / "fills_lookback_gap_tail_failure"
    cache = FillEventCache(cache_dir)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=2)).timestamp() * 1000)
    gap_start = start_ms + 60 * 60 * 1000
    gap_end = start_ms + 2 * 60 * 60 * 1000
    event_ts = start_ms + 3 * 60 * 60 * 1000
    event = FillEvent.from_dict(
        dict(
            id="post-gap-fill",
            timestamp=event_ts,
            datetime="",
            symbol="BTC/USDT",
            side="buy",
            qty=0.1,
            price=10,
            pnl=0.0,
            pb_order_type="entry",
            position_side="long",
            client_order_id="cid-post-gap-fill",
        )
    )
    cache.save([event])
    cache.save_metadata(
        {
            "coverage_contract": "bybit_execution_pages_v1",
            "last_refresh_ms": event_ts,
            "oldest_event_ts": event_ts,
            "newest_event_ts": event_ts,
            "covered_start_ms": start_ms,
            "history_scope": "window",
            "known_gaps": [
                {
                    "start_ts": gap_start,
                    "end_ts": gap_end,
                    "retry_count": 3,
                    "reason": GAP_REASON_FETCH_FAILED,
                    "confidence": 0.0,
                }
            ],
        }
    )

    class _TailFailureFetcher(BaseFetcher):
        def __init__(self):
            self.calls: List[Tuple[Optional[int], Optional[int]]] = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            if until_ms is None:
                raise RuntimeError("tail unavailable")
            if on_batch:
                on_batch([])
            return []

    fetcher = _TailFailureFetcher()
    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    with pytest.raises(RuntimeError, match="tail unavailable"):
        await manager.refresh_for_lookback(start_ms=start_ms)

    assert fetcher.calls == [(gap_start, gap_end), (event_ts, None)]
    assert manager.cache.load_metadata()["last_refresh_ms"] == event_ts


def test_clear_gap_persists_partial_trim_and_middle_split(tmp_path: Path):
    cache = FillEventCache(tmp_path / "fills_clear_gap")
    cache.save_metadata(
        {
            "last_refresh_ms": 1,
            "oldest_event_ts": 0,
            "newest_event_ts": 0,
            "covered_start_ms": 0,
            "known_gaps": [
                {
                    "start_ts": 1_000,
                    "end_ts": 5_000,
                    "retry_count": 0,
                    "reason": GAP_REASON_FETCH_FAILED,
                    "confidence": 0.0,
                }
            ],
        }
    )

    assert cache.clear_gap(3_000, 5_000) is True
    assert cache.get_known_gaps() == [
        {
            "start_ts": 1_000,
            "end_ts": 3_000,
            "retry_count": 0,
            "reason": GAP_REASON_FETCH_FAILED,
            "confidence": 0.0,
        }
    ]
    assert cache.load_metadata()["known_gaps"] == cache.get_known_gaps()

    assert cache.clear_gap(1_500, 2_000) is True
    assert cache.get_known_gaps() == [
        {
            "start_ts": 1_000,
            "end_ts": 1_500,
            "retry_count": 0,
            "reason": GAP_REASON_FETCH_FAILED,
            "confidence": 0.0,
        },
        {
            "start_ts": 2_000,
            "end_ts": 3_000,
            "retry_count": 0,
            "reason": GAP_REASON_FETCH_FAILED,
            "confidence": 0.0,
        },
    ]
    assert cache.load_metadata()["known_gaps"] == cache.get_known_gaps()


def test_failed_range_downgrades_overlapping_legacy_confirmed_gap(tmp_path: Path):
    cache = FillEventCache(tmp_path / "fills_legacy_confirmed_overlap")
    cache.save_metadata(
        {
            "known_gaps": [
                {
                    "start_ts": 1_000,
                    "end_ts": 2_000,
                    "retry_count": 0,
                    "reason": "confirmed_legitimate",
                    "confidence": 1.0,
                }
            ]
        }
    )

    cache.add_known_gap(1_500, 2_500, reason=GAP_REASON_FETCH_FAILED)

    assert cache.get_known_gaps() == [
        {
            "start_ts": 1_000,
            "end_ts": 2_500,
            "retry_count": 1,
            "reason": GAP_REASON_FETCH_FAILED,
        }
    ]


@pytest.mark.asyncio
async def test_manager_refresh_range_does_not_infer_gaps_from_fill_spacing(tmp_path: Path):
    cache_dir = tmp_path / "fills_range"
    cache = FillEventCache(cache_dir)
    base = int((datetime.now(timezone.utc) - timedelta(hours=48)).timestamp() * 1000)

    events = [
        FillEvent.from_dict(
            dict(
                id="gap-1",
                timestamp=base,
                datetime="",
                symbol="BTC/USDT",
                side="buy",
                qty=0.1,
                price=10,
                pnl=0.0,
                pb_order_type="entry",
                position_side="long",
                client_order_id="cid-gap-1",
            )
        ),
        FillEvent.from_dict(
            dict(
                id="gap-2",
                timestamp=base + 1_000,
                datetime="",
                symbol="BTC/USDT",
                side="sell",
                qty=0.1,
                price=11,
                pnl=0.0,
                pb_order_type="close",
                position_side="short",
                client_order_id="cid-gap-2",
            )
        ),
        FillEvent.from_dict(
            dict(
                id="gap-3",
                timestamp=base + 16 * 60 * 60 * 1000,
                datetime="",
                symbol="BTC/USDT",
                side="buy",
                qty=0.2,
                price=12,
                pnl=0.0,
                pb_order_type="entry",
                position_side="long",
                client_order_id="cid-gap-3",
            )
        ),
    ]

    cache.save(events)

    class _RecordingFetcher(BaseFetcher):
        def __init__(self):
            self.calls: List[Tuple[Optional[int], Optional[int]]] = []

        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            self.calls.append((since_ms, until_ms))
            if on_batch:
                on_batch([])
            return []

    fetcher = _RecordingFetcher()
    manager = FillEventsManager(
        exchange="example",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    start_ms = base - int(6 * 60 * 60 * 1000)
    end_ms = base + int(24 * 60 * 60 * 1000)

    await manager.refresh_range(start_ms=start_ms, end_ms=end_ms)

    assert fetcher.calls == [(start_ms, end_ms)]
    assert manager.cache.get_known_gaps() == []


@pytest.mark.asyncio
async def test_manager_persists_manual_fill(tmp_path: Path):
    cache_dir = tmp_path / "fills_manual"
    manual_event = dict(
        id="manual-trade",
        timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
        datetime="",
        symbol="ADA/USDT:USDT",
        side="buy",
        qty=0.1,
        price=0.5,
        pnl=0.0,
        pb_order_type="unknown",
        position_side="long",
        client_order_id="",
    )

    fetcher = _ManualFetcher([manual_event])
    manager = FillEventsManager(
        exchange="bitget",
        user="default",
        fetcher=fetcher,
        cache_path=cache_dir,
    )

    await manager.refresh()
    events = manager.get_events()
    assert len(events) == 1
    assert events[0].pb_order_type == "unknown"
    assert events[0].client_order_id == ""


@pytest.mark.asyncio
async def test_hyperliquid_fetcher_raises_after_max_rate_limit_retries(monkeypatch):
    class _RateLimitedHyperliquidAPI:
        def __init__(self):
            self.calls = 0

        async def fetch_my_trades(
            self,
            symbol: Optional[str] = None,
            since: Optional[int] = None,
            limit: Optional[int] = None,
            params: Optional[Dict[str, Any]] = None,
        ):
            self.calls += 1
            raise RateLimitExceeded("429 too many requests")

    async def _no_sleep(_seconds):
        return None

    monkeypatch.setattr("src.fill_events_manager.asyncio.sleep", _no_sleep)

    api = _RateLimitedHyperliquidAPI()
    fetcher = HyperliquidFetcher(api, symbol_resolver=lambda s: s)
    with pytest.raises(RateLimitExceeded, match="too many consecutive rate-limit retries"):
        await fetcher.fetch(since_ms=None, until_ms=None, detail_cache={})
    assert api.calls == 5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fetch_error",
    [RateLimitExceeded("rate limited"), RuntimeError("exchange unavailable")],
    ids=["rate_limit", "exchange_error"],
)
async def test_manager_refresh_registers_gap_and_reraises_fetch_failure(
    tmp_path: Path,
    fetch_error: Exception,
):
    cache_dir = tmp_path / "fills_fetch_failure_gap"

    class _FailingFetcher(BaseFetcher):
        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            raise fetch_error

    manager = FillEventsManager(
        exchange="hyperliquid",
        user="default",
        fetcher=_FailingFetcher(),
        cache_path=cache_dir,
    )

    start_ms = 1_700_000_000_000
    end_ms = start_ms + 60_000
    with pytest.raises(type(fetch_error), match=str(fetch_error)):
        await manager.refresh(start_ms=start_ms, end_ms=end_ms)

    gaps = manager.cache.get_known_gaps()
    assert len(gaps) == 1
    assert gaps[0]["start_ts"] == start_ms
    assert gaps[0]["end_ts"] == end_ms
    assert gaps[0]["reason"] == GAP_REASON_FETCH_FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize("uta", [False, True], ids=["classic", "uta"])
async def test_bitget_pagination_cap_preserves_unproven_coverage(tmp_path, uta):
    day_ms = 24 * 60 * 60 * 1000
    start_ms = day_ms
    end_ms = (80 if uta else 13_000) * day_ms
    timestamp = str(end_ms - 1)
    if uta:
        row = {
            "execId": "first-fill",
            "orderId": "first-order",
            "createdTime": timestamp,
            "symbol": "BTCUSDT",
            "side": "sell",
            "tradeSide": "open",
            "execQty": "1",
            "execPrice": "100",
            "execPnl": "0",
        }
    else:
        row = {
            "tradeId": "first-fill",
            "cTime": timestamp,
            "symbol": "BTCUSDT",
            "tradeSide": "open",
            "posMode": "hedge_mode",
            "side": "sell",
            "baseVolume": "1",
            "price": "100",
            "profit": "0",
        }
    pages = [[dict(row, execId=str(i), createdTime=str(start_ms))] for i in range(401)] if uta else [[row]]
    api = _FakeBitgetAPI(pages, options={"uta": uta})
    manager = FillEventsManager(
        exchange="bitget",
        user="test",
        fetcher=BitgetFetcher(api, symbol_resolver=lambda symbol: symbol, history_limit=1 if uta else 100, now_func=lambda: end_ms),
        cache_path=tmp_path,
    )

    with pytest.raises(
        fem.AuthoritativeSurfaceUnavailable, match=r"incomplete history after pagination cap \(400\)"
    ):
        await manager.refresh(start_ms=start_ms, end_ms=end_ms)

    assert len(api.history_calls) == 400
    assert manager.cache.load() == []
    metadata = manager.cache.load_metadata()
    assert metadata["last_refresh_ms"] == 0
    assert not metadata.get("covered_start_ms")
    [gap] = manager.cache.get_known_gaps()
    assert (gap["start_ts"], gap["end_ts"], gap["reason"]) == (
        start_ms,
        end_ms,
        GAP_REASON_FETCH_FAILED,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("full_pages", [False, True], ids=["empty_windows", "full_pages"])
async def test_bybit_trade_pagination_cap_rejects_incomplete_history(full_pages):
    def fetch_page(*, params):
        return [{"timestamp": params["endTime"] - 1}] if full_pages else []

    api = types.SimpleNamespace(fetch_my_trades=AsyncMock(side_effect=fetch_page))
    fetcher = BybitFetcher(api, trade_limit=1)
    end_ms = 1_700_000_000_000

    with pytest.raises(
        fem.AuthoritativeSurfaceUnavailable, match=r"incomplete history after pagination cap \(200\)"
    ):
        await fetcher.fetch(1, end_ms, {})

    assert api.fetch_my_trades.await_count == 200


@pytest.mark.asyncio
async def test_bybit_short_final_page_crossing_start_completes_at_cap():
    day_ms = 24 * 60 * 60 * 1000
    start_ms = 1_700_000_000_000
    end_ms = start_ms + 27 * day_ms // 4

    def fetch_page(*, params):
        if api.fetch_my_trades.await_count == 200:
            return [{"timestamp": start_ms - 1}]
        return [{"timestamp": params["endTime"] - i} for i in (1, 2)]

    api = types.SimpleNamespace(fetch_my_trades=AsyncMock(side_effect=fetch_page))
    fetcher = BybitFetcher(api, trade_limit=2)

    trades = await fetcher._fetch_my_trades(start_ms, end_ms)

    assert len(trades) == 399
    assert trades[0]["timestamp"] == start_ms - 1
    assert api.fetch_my_trades.await_count == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("complete", [False, True], ids=["unproven", "reaches_end"])
async def test_hyperliquid_final_page_must_prove_coverage(complete):
    def fetch_page(*, since, limit, params):
        timestamp = since + 1
        return [
            {
                "id": str(timestamp),
                "timestamp": timestamp,
                "symbol": "BTC/USDC:USDC",
                "side": "buy",
                "amount": 1.0,
                "price": 100.0,
                "info": {"dir": "Open Long"},
            }
        ]

    api = types.SimpleNamespace(fetch_my_trades=AsyncMock(side_effect=fetch_page))
    fetcher = HyperliquidFetcher(api, trade_limit=1)
    if complete:
        events = await fetcher.fetch(1, 200, {})
        assert len(events) == 199
        assert events[-1]["timestamp"] == 200
    else:
        with pytest.raises(
            fem.AuthoritativeSurfaceUnavailable, match=r"incomplete history after pagination cap \(200\)"
        ):
            await fetcher.fetch(1, 202, {})

    assert api.fetch_my_trades.await_count == 200


@pytest.mark.asyncio
async def test_manager_pnl_repair_failure_does_not_invalidate_fill_coverage(
    tmp_path: Path,
):
    class _FailingPnlRepairFetcher(BaseFetcher):
        async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
            return []

        async def fetch_degraded_pnl_repair(
            self,
            since_ms,
            until_ms,
            aux_start_ms,
            aux_end_ms,
            detail_cache,
            on_batch=None,
        ):
            raise RuntimeError("PnL endpoint unavailable")

    manager = FillEventsManager(
        exchange="bybit",
        user="default",
        fetcher=_FailingPnlRepairFetcher(),
        cache_path=tmp_path,
    )

    with pytest.raises(RuntimeError, match="PnL endpoint unavailable"):
        await manager.refresh(
            start_ms=1_000,
            end_ms=2_000,
            mark_refreshed=False,
            degraded_pnl_aux_range=(3_000, 4_000),
        )

    assert manager.cache.get_known_gaps() == []


# ---------------------------------------------------------------------------
# OkxFetcher tests
# ---------------------------------------------------------------------------


class _FakeOkxAPI:
    """Fake OKX API for testing OkxFetcher."""

    def __init__(
        self,
        fills_batches: List[List[Dict[str, Any]]],
        fills_history_batches: Optional[List[List[Dict[str, Any]]]] = None,
    ) -> None:
        self._fills_batches = list(fills_batches)
        self._fills_history_batches = list(fills_history_batches or [])
        self.fills_calls: List[Dict[str, Any]] = []
        self.fills_history_calls: List[Dict[str, Any]] = []

    async def private_get_trade_fills(self, params: Dict[str, Any]):
        self.fills_calls.append(dict(params))
        if not self._fills_batches:
            return {"data": []}
        return {"data": self._fills_batches.pop(0)}

    async def private_get_trade_fills_history(self, params: Dict[str, Any]):
        self.fills_history_calls.append(dict(params))
        if not self._fills_history_batches:
            return {"data": []}
        return {"data": self._fills_history_batches.pop(0)}


def _make_okx_fill(
    trade_id: str,
    ts: int,
    inst_id: str = "BTC-USDT-SWAP",
    side: str = "buy",
    qty: str = "0.1",
    price: str = "50000",
    pnl: str = "0",
    pos_side: str = "long",
    cl_ord_id: str = "",
    bill_id: str = "",
) -> Dict[str, Any]:
    """Helper to create an OKX fill dict."""
    return {
        "tradeId": trade_id,
        "ordId": f"ord-{trade_id}",
        "billId": bill_id or trade_id,
        "ts": str(ts),
        "fillTime": str(ts),
        "instId": inst_id,
        "side": side,
        "fillSz": qty,
        "fillPx": price,
        "fillPnl": pnl,
        "posSide": pos_side,
        "clOrdId": cl_ord_id,
        "feeCcy": "USDT",
        "fee": "-0.01",
    }


@pytest.mark.asyncio
async def test_okx_fetcher_basic_fetch(monkeypatch):
    """Test basic fetch with all required fields present."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    fills = [
        _make_okx_fill(
            trade_id="tid-1",
            ts=now_ms - 1000,
            side="buy",
            qty="0.5",
            price="50000",
            pnl="0",
            pos_side="long",
            cl_ord_id="entry_initial_normal_long",
        ),
        _make_okx_fill(
            trade_id="tid-2",
            ts=now_ms - 500,
            side="sell",
            qty="0.5",
            price="51000",
            pnl="500",
            pos_side="long",
            cl_ord_id="close_grid_long",
        ),
    ]

    api = _FakeOkxAPI([fills])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v)

    fetcher = OkxFetcher(api, trade_limit=100)
    detail_cache: Dict[str, Tuple[str, str]] = {}
    batches: List[List[Dict[str, object]]] = []

    events = await fetcher.fetch(
        since_ms=now_ms - 2000,
        until_ms=now_ms,
        detail_cache=detail_cache,
        on_batch=batches.append,
    )

    assert len(events) == 2
    # Check fields
    entry = events[0]
    assert entry["id"] == "tid-1"
    assert entry["symbol"] == "BTC/USDT:USDT"
    assert entry["side"] == "buy"
    assert entry["qty"] == pytest.approx(0.5)
    assert entry["price"] == pytest.approx(50000)
    assert entry["pnl"] == pytest.approx(0)
    assert entry["position_side"] == "long"
    assert entry["client_order_id"] == "entry_initial_normal_long"
    assert entry["pb_order_type"] == "entry_initial_normal_long"

    close = events[1]
    assert close["id"] == "tid-2"
    assert close["pnl"] == pytest.approx(500)
    assert close["pb_order_type"] == "close_grid_long"

    assert len(api.fills_calls) == 1
    assert len(batches) >= 1


@pytest.mark.parametrize("pos_side", [None, "", "both"])
def test_okx_fetcher_rejects_unresolved_position_side(pos_side):
    raw = _make_okx_fill(trade_id="tid", ts=1_000, pos_side=pos_side)
    if pos_side is None:
        del raw["posSide"]
    fetcher = OkxFetcher(object())

    with pytest.raises(fem.FillEventDataError, match="OKX fill posSide"):
        fetcher._normalize_fill(raw)


@pytest.mark.asyncio
async def test_okx_fetcher_pagination_with_billid_cursor(monkeypatch):
    """Test pagination using billId cursor for backward traversal."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    # First batch (most recent)
    batch1 = [
        _make_okx_fill(trade_id="tid-3", ts=now_ms - 100, bill_id="bill-3"),
        _make_okx_fill(trade_id="tid-2", ts=now_ms - 200, bill_id="bill-2"),
    ]
    # Second batch (older)
    batch2 = [
        _make_okx_fill(trade_id="tid-1", ts=now_ms - 300, bill_id="bill-1"),
    ]

    api = _FakeOkxAPI([batch1, batch2, []])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = OkxFetcher(api, trade_limit=2)
    detail_cache: Dict[str, Tuple[str, str]] = {}

    events = await fetcher.fetch(
        since_ms=now_ms - 500,
        until_ms=now_ms,
        detail_cache=detail_cache,
    )

    assert len(events) == 3
    assert [ev["id"] for ev in events] == ["tid-1", "tid-2", "tid-3"]

    # Check pagination cursor was used
    assert len(api.fills_calls) == 2
    # Second call should have 'after' param with billId from oldest fill in first batch
    assert "after" in api.fills_calls[1]
    assert api.fills_calls[1]["after"] == "bill-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["recent", "history", "combined"])
async def test_okx_fetcher_shares_pagination_cap_between_endpoints(scope):
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    historical = scope != "recent"
    page_start = now_ms - (OkxFetcher._THREE_DAYS_MS if historical else 0) - 60_000
    batches = [
        [_make_okx_fill(trade_id=f"trade-{i}", ts=page_start - i)]
        for i in range(400)
    ]
    api = _FakeOkxAPI(
        fills_batches=[] if historical else batches,
        fills_history_batches=batches if historical else [],
    )
    fetcher = OkxFetcher(api, trade_limit=1)
    start_ms = page_start - (399 if historical else 400)
    end_ms = page_start if scope == "history" else now_ms

    # Even a full final page at the inclusive start needs a continuation.
    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="pagination cap"):
        await fetcher.fetch(start_ms, end_ms, {})

    assert len(api.fills_history_calls) == (400 if historical else 0)
    assert len(api.fills_calls) == (0 if historical else 400)


@pytest.mark.asyncio
async def test_okx_full_final_page_crossing_start_completes_at_cap():
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    newest_ms = now_ms - 60_000
    batches = [
        [_make_okx_fill(trade_id=f"trade-{i}", ts=newest_ms - 2 * i)]
        for i in range(400)
    ]
    api = _FakeOkxAPI(batches)
    fetcher = OkxFetcher(api, trade_limit=1)
    start_ms = newest_ms - 797  # Falls between the final two fills.
    emitted = []

    events = await fetcher.fetch(start_ms, now_ms, {}, on_batch=emitted.extend)

    assert len(api.fills_calls) == 400
    assert len(events) == len(emitted) == 399
    assert events[0]["timestamp"] == start_ms + 1
    assert all(event["timestamp"] >= start_ms for event in emitted)


@pytest.mark.asyncio
async def test_okx_fetcher_dual_endpoint_old_and_recent(monkeypatch):
    """Test using both /fills-history and /fills endpoints for date ranges spanning 3+ days."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    three_days_ms = 3 * 24 * 60 * 60 * 1000

    # Old data (before 3 days ago)
    old_ts = now_ms - three_days_ms - 1000
    old_fills = [
        _make_okx_fill(trade_id="tid-old", ts=old_ts, cl_ord_id="entry_old"),
    ]

    # Recent data (within last 3 days)
    recent_ts = now_ms - 1000
    recent_fills = [
        _make_okx_fill(trade_id="tid-recent", ts=recent_ts, cl_ord_id="entry_recent"),
    ]

    api = _FakeOkxAPI(
        fills_batches=[recent_fills],
        fills_history_batches=[old_fills],
    )
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = OkxFetcher(api, trade_limit=100)
    detail_cache: Dict[str, Tuple[str, str]] = {}

    events = await fetcher.fetch(
        since_ms=old_ts - 1000,
        until_ms=now_ms,
        detail_cache=detail_cache,
    )

    assert len(events) == 2
    assert events[0]["id"] == "tid-old"
    assert events[1]["id"] == "tid-recent"

    # Both endpoints should have been called
    assert len(api.fills_history_calls) == 1
    assert len(api.fills_calls) == 1


@pytest.mark.parametrize(
    "side,pnl,evidence,expected",
    [
        ("buy", "0", {"subType": "3"}, "long"),
        ("sell", "0", {"subType": "4"}, "short"),
        ("sell", "0", {"subType": "5"}, "long"),
        ("buy", "0", {"subType": "6"}, "short"),
        ("sell", "0", {"reduceOnly": "true"}, "long"),
        ("buy", "0", {"reduceOnly": True}, "short"),
        ("sell", "100", {}, "long"),
        ("buy", "-50", {}, "short"),
    ],
)
def test_okx_net_fill_requires_position_side_evidence(side, pnl, evidence, expected):
    raw = _make_okx_fill("net-fill", 1_700_000_000_000, side=side, pnl=pnl, pos_side="net")
    raw.update(evidence)

    assert OkxFetcher(object())._normalize_fill(raw)["position_side"] == expected


@pytest.mark.parametrize(
    "pnl,evidence",
    [
        ("0", {}),
        ("0", {"subType": "2", "reduceOnly": "false"}),
        ("0", {"subType": "3"}),
        ("0", {"subType": "4", "reduceOnly": "true"}),
        ("5", {"subType": "4"}),
        ("NaN", {"reduceOnly": True}),
        ("", {"reduceOnly": True}),
    ],
)
def test_okx_net_fill_rejects_ambiguous_or_contradictory_evidence(pnl, evidence):
    raw = _make_okx_fill("net-fill", 1_700_000_000_000, side="sell", pnl=pnl, pos_side="net")
    raw.update(evidence)

    with pytest.raises(fem.FillEventDataError, match="OKX net fill"):
        OkxFetcher(object())._normalize_fill(raw)


@pytest.mark.asyncio
async def test_okx_unattributed_net_fill_does_not_advance_coverage(tmp_path):
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = now_ms - 1_000
    valid = _make_okx_fill("valid", now_ms - 100)
    ambiguous = _make_okx_fill("ambiguous", now_ms - 200, side="sell", pos_side="net")
    out_of_range = _make_okx_fill("older", start_ms - 1, side="sell", pos_side="net")
    api = _FakeOkxAPI([[valid, ambiguous], [valid, out_of_range]])
    manager = FillEventsManager(
        exchange="okx", user="test", fetcher=OkxFetcher(api), cache_path=tmp_path
    )

    with pytest.raises(fem.FillEventDataError, match="position side is unproven"):
        await manager.refresh(start_ms=start_ms, end_ms=now_ms)

    assert manager.cache.load() == []
    assert manager.cache.load_metadata()["last_refresh_ms"] == 0
    assert not manager.get_coverage_status(start_ms=start_ms, end_ms=now_ms)["ready"]

    await manager.refresh(start_ms=start_ms, end_ms=now_ms)

    assert [event.id for event in manager.get_events()] == ["valid"]
    assert manager.cache.load_metadata()["last_refresh_ms"] > 0
    assert manager.cache.get_known_gaps() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("attributable", [True, False])
async def test_cached_okx_net_zero_pnl_is_rechecked_before_replay(tmp_path, attributable):
    raw = _make_okx_fill("net-fill", 1_700_000_000_000, side="sell", pos_side="short")
    stale = OkxFetcher(object())._normalize_fill(raw)
    stale["raw"][0]["data"]["posSide"] = "net"
    if attributable:
        stale["raw"][0]["data"]["subType"] = "5"
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(stale)])
    manager = FillEventsManager(
        exchange="okx", user="test", fetcher=_StaticFetcher([]), cache_path=tmp_path
    )

    if attributable:
        await manager.ensure_loaded()
        assert manager.get_events()[0].position_side == "long"
        assert cache.load()[0].position_side == "long"
    else:
        with pytest.raises(FillEventCacheContractError, match="quarantine and rebuild"):
            await manager.ensure_loaded()
        assert not manager.get_coverage_status(start_ms=raw["ts"])["ready"]


@pytest.mark.asyncio
async def test_okx_fetcher_detail_cache_reuse(monkeypatch):
    """Test that detail cache is used to avoid recomputing pb_order_type."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    fills = [
        _make_okx_fill(
            trade_id="tid-cached",
            ts=now_ms - 1000,
            cl_ord_id="",  # No client order ID in fill
        ),
    ]

    api = _FakeOkxAPI([fills])

    # Pre-populate cache
    detail_cache: Dict[str, Tuple[str, str]] = {
        "tid-cached": ("cached-client-id", "cached-pb-type"),
    }

    fetcher = OkxFetcher(api, trade_limit=100)

    events = await fetcher.fetch(
        since_ms=now_ms - 2000,
        until_ms=now_ms,
        detail_cache=detail_cache,
    )

    assert len(events) == 1
    event = events[0]
    assert event["client_order_id"] == "cached-client-id"
    assert event["pb_order_type"] == "cached-pb-type"


@pytest.mark.asyncio
async def test_okx_fetcher_symbol_normalization(monkeypatch):
    """Test instId to CCXT symbol conversion."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    fills = [
        _make_okx_fill(trade_id="tid-btc", ts=now_ms - 300, inst_id="BTC-USDT-SWAP"),
        _make_okx_fill(trade_id="tid-eth", ts=now_ms - 200, inst_id="ETH-USDT-SWAP"),
        _make_okx_fill(trade_id="tid-sol", ts=now_ms - 100, inst_id="SOL-USDT-SWAP"),
    ]

    api = _FakeOkxAPI([fills])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = OkxFetcher(api, trade_limit=100)

    events = await fetcher.fetch(
        since_ms=now_ms - 1000,
        until_ms=now_ms,
        detail_cache={},
    )

    assert len(events) == 3
    assert events[0]["symbol"] == "BTC/USDT:USDT"
    assert events[1]["symbol"] == "ETH/USDT:USDT"
    assert events[2]["symbol"] == "SOL/USDT:USDT"


@pytest.mark.asyncio
async def test_okx_fetcher_uses_market_contract_size_for_fee_notional(monkeypatch):
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    fill = _make_okx_fill(
        trade_id="tid-doge",
        ts=now_ms - 100,
        inst_id="DOGE-USDT-SWAP",
        qty="1",
        price="0.20",
    )
    fill["fee"] = "-0.004"
    api = _FakeOkxAPI([[fill]])
    api.markets = {"DOGE/USDT:USDT": {"id": "DOGE-USDT-SWAP", "contractSize": 100.0}}
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = OkxFetcher(api, trade_limit=100)
    events = await fetcher.fetch(
        since_ms=now_ms - 1_000,
        until_ms=now_ms,
        detail_cache={},
    )

    assert events[0]["c_mult"] == pytest.approx(100.0)
    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        events[0],
        fallback_fee_fraction=0.0002,
        max_abs_fee_fraction=0.001,
    )
    assert fee_paid == pytest.approx(-0.004)
    assert meta["fee_notional"] == pytest.approx(20.0)
    assert meta["fee_ratio"] == pytest.approx(-0.0002)
    assert meta["fee_quality"] == fem.FEE_QUALITY_EXACT


@pytest.mark.asyncio
async def test_okx_fetcher_hedge_mode(monkeypatch):
    """Test hedge mode with explicit long/short position sides."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    fills = [
        _make_okx_fill(
            trade_id="tid-long",
            ts=now_ms - 200,
            side="buy",
            pos_side="long",
        ),
        _make_okx_fill(
            trade_id="tid-short",
            ts=now_ms - 100,
            side="sell",
            pos_side="short",
        ),
    ]

    api = _FakeOkxAPI([fills])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = OkxFetcher(api, trade_limit=100)

    events = await fetcher.fetch(
        since_ms=now_ms - 1000,
        until_ms=now_ms,
        detail_cache={},
    )

    assert len(events) == 2
    assert events[0]["position_side"] == "long"
    assert events[1]["position_side"] == "short"


@pytest.mark.asyncio
async def test_okx_fetcher_short_batch_stops_pagination(monkeypatch):
    """Test that pagination stops when batch size is less than trade_limit."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    # Single batch smaller than trade_limit - should not paginate
    batch = [
        _make_okx_fill(trade_id="tid-1", ts=now_ms - 100, bill_id="bill-1"),
    ]

    api = _FakeOkxAPI([batch])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = OkxFetcher(api, trade_limit=100)  # trade_limit=100, batch has 1

    events = await fetcher.fetch(
        since_ms=now_ms - 1000,
        until_ms=now_ms,
        detail_cache={},
    )

    assert len(events) == 1
    # Only one API call since batch was smaller than limit
    assert len(api.fills_calls) == 1


@pytest.mark.asyncio
async def test_okx_fetcher_time_bounds_filtering(monkeypatch):
    """Test that events outside time bounds are filtered."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    fills = [
        _make_okx_fill(trade_id="tid-before", ts=now_ms - 5000),  # Before since_ms
        _make_okx_fill(trade_id="tid-in-range", ts=now_ms - 500),  # In range
        _make_okx_fill(trade_id="tid-after", ts=now_ms + 1000),  # After until_ms
    ]

    api = _FakeOkxAPI([fills])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = OkxFetcher(api, trade_limit=100)

    events = await fetcher.fetch(
        since_ms=now_ms - 1000,  # Only include tid-in-range
        until_ms=now_ms,
        detail_cache={},
    )

    assert len(events) == 1
    assert events[0]["id"] == "tid-in-range"


@pytest.mark.asyncio
async def test_okx_fetcher_on_batch_callback(monkeypatch):
    """Test on_batch callback is called with each batch of events."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    batch1 = [
        _make_okx_fill(trade_id="tid-1", ts=now_ms - 200, bill_id="bill-1"),
        _make_okx_fill(trade_id="tid-2", ts=now_ms - 100, bill_id="bill-2"),
    ]

    api = _FakeOkxAPI([batch1, []])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = OkxFetcher(api, trade_limit=2)
    batches: List[List[Dict[str, object]]] = []

    await fetcher.fetch(
        since_ms=now_ms - 1000,
        until_ms=now_ms,
        detail_cache={},
        on_batch=batches.append,
    )

    assert len(batches) >= 1
    # First batch should have both events
    assert len(batches[0]) == 2


# ---------------------------------------------------------------------------
# KucoinFetcher tests
# ---------------------------------------------------------------------------


def _kucoin_manager_fill(
    fill_id: str,
    ts: int,
    *,
    side: str,
    qty: float,
    price: float,
    symbol: str = "TON/USDT:USDT",
    position_side: str = "long",
    pb_order_type: Optional[str] = None,
    fees: Optional[object] = None,
) -> Dict[str, object]:
    is_close = (position_side == "long" and side == "sell") or (
        position_side == "short" and side == "buy"
    )
    return {
        "id": fill_id,
        "timestamp": ts,
        "datetime": "",
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "price": price,
        "pnl": 0.0,
        "fees": fees,
        "pnl_status": "pending" if is_close else "complete",
        "pb_order_type": pb_order_type
        or ("close_grid_long" if is_close else "entry_grid_long"),
        "position_side": position_side,
        "client_order_id": f"cid-{fill_id}",
    }


def _kucoin_cycle_observation(
    source_id: str,
    *,
    realized_pnl: float,
    close_time: Optional[int] = None,
    update_time: Optional[int] = None,
    open_time: Optional[int] = None,
    close_size: Optional[float] = None,
    symbol: str = "TON/USDT:USDT",
    position_side: str = "long",
) -> PnlObservation:
    return PnlObservation(
        scope="position_cycle",
        source="kucoin_positions_history",
        symbol=symbol,
        position_side=position_side,
        realized_pnl=realized_pnl,
        source_id=source_id,
        close_time=close_time,
        update_time=update_time,
        open_time=open_time,
        close_size=close_size,
    )


def test_kucoin_position_history_observation_preserves_cycle_scope():
    obs = KucoinFetcher._position_history_observation(
        {
            "symbol": "TON/USDT:USDT",
            "side": "long",
            "contracts": "3.5",
            "lastUpdateTimestamp": 1_700_000_240_000,
            "realizedPnl": "12.34",
            "info": {
                "closeId": "123",
                "openTime": "1700000000000",
                "closeTime": "1700000060000",
            },
        }
    )

    assert obs is not None
    assert obs.scope == "position_cycle"
    assert obs.source == "kucoin_positions_history"
    assert obs.symbol == "TON/USDT:USDT"
    assert obs.position_side == "long"
    assert obs.realized_pnl == pytest.approx(12.34)
    assert obs.source_id == "123"
    assert obs.open_time == 1_700_000_000_000
    assert obs.close_time == 1_700_000_060_000
    assert obs.update_time == 1_700_000_240_000
    assert obs.close_size == pytest.approx(3.5)


def test_kucoin_trade_reconstruction_uses_raw_contract_multiplier():
    ts = 1_700_000_000_000
    trades = [
        {
            "id": "entry",
            "timestamp": ts,
            "symbol": "ZEC/USDT:USDT",
            "side": "buy",
            "qty": 100.0,
            "price": 600.0,
            "position_side": "long",
            "raw": [
                {
                    "source": "fetch_my_trades",
                    "data": {"info": {"value": "600.0"}},
                }
            ],
        },
        {
            "id": "close",
            "timestamp": ts + 60_000,
            "symbol": "ZEC/USDT:USDT",
            "side": "sell",
            "qty": 100.0,
            "price": 610.0,
            "position_side": "long",
            "raw": [
                {
                    "source": "fetch_my_trades",
                    "data": {"info": {"value": "610.0"}},
                }
            ],
        },
    ]

    pnls, final_positions = fem.compute_realized_pnls_from_trades(trades)

    assert pnls["entry"] == pytest.approx(0.0)
    assert pnls["close"] == pytest.approx(10.0)
    assert final_positions[("ZEC/USDT:USDT", "long")] == pytest.approx((0.0, 0.0))


@pytest.mark.asyncio
async def test_kucoin_fetcher_emits_observations_without_mutating_fill_pnl(monkeypatch):
    fetcher = KucoinFetcher(api=object())
    ts = 1_700_000_000_000
    trades = [
        _kucoin_manager_fill("entry", ts, side="buy", qty=1.0, price=10.0),
        _kucoin_manager_fill(
            "close",
            ts + 60_000,
            side="sell",
            qty=1.0,
            price=12.0,
        ),
    ]
    positions = [
        {
            "symbol": "TON/USDT:USDT",
            "lastUpdateTimestamp": ts + 180_000,
            "realizedPnl": "9.99",
            "info": {"closeId": "123", "closeTime": ts + 60_000},
        }
    ]

    async def _fetch_trades(since_ms, until_ms):
        return [dict(trade) for trade in trades]

    async def _fetch_positions_history(start_ms, end_ms):
        return positions

    async def _enrich_with_order_details_bulk(events, detail_cache):
        return None

    monkeypatch.setattr(fetcher, "_fetch_trades", _fetch_trades)
    monkeypatch.setattr(fetcher, "_fetch_positions_history", _fetch_positions_history)
    monkeypatch.setattr(fetcher, "_enrich_with_order_details_bulk", _enrich_with_order_details_bulk)

    out = await fetcher.fetch(ts, ts + 240_000, detail_cache={})
    by_id = {event["id"]: event for event in out}

    assert by_id["close"]["pnl_status"] == "pending"
    assert by_id["close"]["pnl_source"] == fem.PNL_SOURCE_PENDING
    assert "pnl_cycle_realized_pnl" not in by_id["close"]
    assert len(fetcher.pnl_observations) == 1
    assert fetcher.pnl_observations[0].realized_pnl == pytest.approx(9.99)
    assert fetcher.pnl_observations[0].close_time == ts + 60_000


@pytest.mark.asyncio
async def test_kucoin_fetcher_entry_fee_is_signed_fee_paid(monkeypatch):
    fetcher = KucoinFetcher(api=object())
    ts = 1_700_000_000_000
    trades = [
        _kucoin_manager_fill(
            "entry-fee",
            ts,
            side="buy",
            qty=1.0,
            price=10.0,
            fees={"currency": "USDT", "cost": 0.25},
        )
    ]

    async def _fetch_trades(since_ms, until_ms):
        return [dict(trade) for trade in trades]

    async def _enrich_with_order_details_bulk(events, detail_cache):
        return None

    monkeypatch.setattr(fetcher, "_fetch_trades", _fetch_trades)
    monkeypatch.setattr(fetcher, "_enrich_with_order_details_bulk", _enrich_with_order_details_bulk)

    out = await fetcher.fetch(ts, ts + 1_000, detail_cache={})

    assert out[0]["pnl"] == pytest.approx(0.0)
    assert out[0]["fee_paid"] == pytest.approx(-0.25)


def test_kucoin_normalize_trade_reads_plural_fees():
    ts = 1_700_000_000_000
    event = KucoinFetcher._normalize_trade(
        {
            "id": "plural-fee",
            "timestamp": ts,
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "amount": 1.0,
            "price": 10.0,
            "fees": [{"currency": "USDT", "cost": 0.25}],
            "info": {"tradeId": "plural-fee", "orderId": "order-1"},
        }
    )

    assert event["fees"] == [{"currency": "USDT", "cost": 0.25}]
    assert event["fee_paid"] == pytest.approx(-0.25)


def test_signed_fee_paid_sums_raw_kucoin_fee_fields():
    fee_paid = fem.signed_fee_paid_from_payload(
        {
            "raw": [
                {
                    "source": "fetch_my_trades",
                    "data": {
                        "info": {
                            "openFeePay": "0.1",
                            "closeFeePay": "0.2",
                            "fee": "-0.03",
                        }
                    },
                }
            ]
        }
    )

    assert fee_paid == pytest.approx(-0.27)


@pytest.mark.asyncio
async def test_kucoin_fetcher_maker_rebate_is_positive_fee_paid(monkeypatch):
    fetcher = KucoinFetcher(api=object())
    ts = 1_700_000_000_000
    trades = [
        _kucoin_manager_fill(
            "entry-rebate",
            ts,
            side="buy",
            qty=1.0,
            price=10.0,
            fees={"currency": "USDT", "cost": -0.03, "rate": -0.0001},
        )
    ]

    async def _fetch_trades(since_ms, until_ms):
        return [dict(trade) for trade in trades]

    async def _enrich_with_order_details_bulk(events, detail_cache):
        return None

    monkeypatch.setattr(fetcher, "_fetch_trades", _fetch_trades)
    monkeypatch.setattr(fetcher, "_enrich_with_order_details_bulk", _enrich_with_order_details_bulk)

    out = await fetcher.fetch(ts, ts + 1_000, detail_cache={})

    assert out[0]["pnl"] == pytest.approx(0.0)
    assert out[0]["fee_paid"] == pytest.approx(0.03)


def test_kucoin_positions_history_window_extends_for_delayed_pnl_records():
    fetcher = KucoinFetcher(api=None)
    close_ts = 1_700_000_000_000
    closes = [
        {
            "id": "delayed-close",
            "symbol": "TON/USDT:USDT",
            "timestamp": close_ts,
            "qty": 7.0,
        }
    ]

    start_ms, end_ms = fetcher._positions_history_window(
        closes, close_ts + 4 * 60 * 1000
    )

    assert start_ms == close_ts - 60_000
    assert end_ms == close_ts + 4 * 60 * 1000

    _start_ms, capped_end_ms = fetcher._positions_history_window(
        closes, close_ts + 60 * 60 * 1000
    )
    assert capped_end_ms == close_ts + KUCOIN_POSITION_HISTORY_LOOKAHEAD_MS


@pytest.mark.asyncio
async def test_manager_reconciles_rapid_lifecycles_by_observation_close_time(
    tmp_path: Path,
):
    ts = 1_700_000_000_000
    events = [
        _kucoin_manager_fill("entry-1", ts, side="buy", qty=1.0, price=10.0),
        _kucoin_manager_fill("close-1", ts + 60_000, side="sell", qty=-1.0, price=11.0),
        _kucoin_manager_fill("entry-2", ts + 120_000, side="buy", qty=1.0, price=20.0),
        _kucoin_manager_fill("close-2", ts + 180_000, side="sell", qty=-1.0, price=22.0),
    ]
    observations = [
        _kucoin_cycle_observation("100", realized_pnl=1.25, close_time=ts + 60_000),
        _kucoin_cycle_observation("101", realized_pnl=2.5, close_time=ts + 180_000),
    ]
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher(events, observations),
        cache_path=tmp_path / "rapid_cycles",
        fallback_fee_fraction=0.0,
    )

    await manager.refresh()

    by_id = {event.id: event for event in manager.get_events(symbol="TON/USDT:USDT")}
    assert by_id["close-1"].pnl == pytest.approx(1.25)
    assert by_id["close-2"].pnl == pytest.approx(2.5)
    assert by_id["close-1"].pnl_source == fem.PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED
    assert by_id["close-2"].pnl_source == fem.PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED


@pytest.mark.asyncio
async def test_manager_reconciles_kucoin_net_cycle_pnl_to_gross_close_pnl(tmp_path: Path):
    ts = 1_700_000_000_000
    events = [
        _kucoin_manager_fill(
            "entry-fee",
            ts,
            side="buy",
            qty=1.0,
            price=10.0,
            fees={"currency": "USDT", "cost": 0.10},
        ),
        _kucoin_manager_fill(
            "close-fee",
            ts + 60_000,
            side="sell",
            qty=-1.0,
            price=12.0,
            fees={"currency": "USDT", "cost": 0.20},
        ),
    ]
    observations = [
        _kucoin_cycle_observation("100", realized_pnl=1.70, close_time=ts + 60_000),
    ]
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher(events, observations),
        cache_path=tmp_path / "net_to_gross_cycle",
        max_abs_fee_fraction=1.0,
    )

    await manager.refresh()

    by_id = {event.id: event for event in manager.get_events(symbol="TON/USDT:USDT")}
    assert by_id["entry-fee"].pnl == pytest.approx(0.0)
    assert by_id["entry-fee"].fee_paid == pytest.approx(-0.10)
    assert by_id["close-fee"].pnl == pytest.approx(2.0)
    assert by_id["close-fee"].fee_paid == pytest.approx(-0.20)
    net_pnl = (
        by_id["close-fee"].pnl
        + by_id["entry-fee"].fee_paid
        + by_id["close-fee"].fee_paid
    )
    assert net_pnl == pytest.approx(1.70)


@pytest.mark.asyncio
async def test_manager_distributes_kucoin_gross_cycle_delta_across_multiple_closes(
    tmp_path: Path,
):
    ts = 1_700_000_000_000
    events = [
        _kucoin_manager_fill(
            "entry",
            ts,
            side="buy",
            qty=10.0,
            price=10.0,
            fees={"currency": "USDT", "cost": 1.0},
        ),
        _kucoin_manager_fill(
            "close-a",
            ts + 60_000,
            side="sell",
            qty=-4.0,
            price=11.0,
            fees={"currency": "USDT", "cost": 0.4},
        ),
        _kucoin_manager_fill(
            "close-b",
            ts + 120_000,
            side="sell",
            qty=-6.0,
            price=12.0,
            fees={"currency": "USDT", "cost": 0.6},
        ),
    ]
    observations = [
        _kucoin_cycle_observation("100", realized_pnl=8.0, close_time=ts + 120_000),
    ]
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher(events, observations),
        cache_path=tmp_path / "multi_close_net_to_gross",
        max_abs_fee_fraction=1.0,
    )

    await manager.refresh()

    by_id = {event.id: event for event in manager.get_events(symbol="TON/USDT:USDT")}
    assert by_id["close-a"].pnl == pytest.approx(1.6)
    assert by_id["close-b"].pnl == pytest.approx(8.4)
    gross_sum = by_id["close-a"].pnl + by_id["close-b"].pnl
    fee_sum = sum(event.fee_paid for event in by_id.values())
    assert gross_sum == pytest.approx(10.0)
    assert gross_sum + fee_sum == pytest.approx(8.0)


@pytest.mark.asyncio
async def test_manager_reconciles_out_of_order_delayed_rows_by_close_time(
    tmp_path: Path,
):
    ts = 1_700_000_000_000
    events = [
        _kucoin_manager_fill("entry-1", ts, side="buy", qty=1.0, price=10.0),
        _kucoin_manager_fill("close-1", ts + 60_000, side="sell", qty=-1.0, price=11.0),
        _kucoin_manager_fill("entry-2", ts + 120_000, side="buy", qty=1.0, price=20.0),
        _kucoin_manager_fill("close-2", ts + 180_000, side="sell", qty=-1.0, price=22.0),
    ]
    observations = [
        _kucoin_cycle_observation(
            "101",
            realized_pnl=2.5,
            close_time=ts + 180_000,
            update_time=ts + 180_000,
        ),
        _kucoin_cycle_observation(
            "100",
            realized_pnl=1.25,
            close_time=ts + 60_000,
            update_time=ts + 240_000,
        ),
    ]
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher(events, observations),
        cache_path=tmp_path / "out_of_order_delayed",
        fallback_fee_fraction=0.0,
    )

    await manager.refresh()

    by_id = {event.id: event for event in manager.get_events(symbol="TON/USDT:USDT")}
    assert by_id["close-1"].pnl == pytest.approx(1.25)
    assert by_id["close-2"].pnl == pytest.approx(2.5)


@pytest.mark.asyncio
async def test_manager_defers_source_id_only_observations_when_close_time_missing(
    caplog,
    tmp_path: Path,
):
    ts = 1_700_000_000_000
    events = [
        _kucoin_manager_fill("entry-1", ts, side="buy", qty=1.0, price=10.0),
        _kucoin_manager_fill("close-1", ts + 60_000, side="sell", qty=-1.0, price=11.0),
        _kucoin_manager_fill("entry-2", ts + 120_000, side="buy", qty=1.0, price=20.0),
        _kucoin_manager_fill("close-2", ts + 180_000, side="sell", qty=-1.0, price=22.0),
    ]
    observations = [
        _kucoin_cycle_observation("101", realized_pnl=2.5, update_time=ts + 180_000),
        _kucoin_cycle_observation("100", realized_pnl=1.25, update_time=ts + 240_000),
    ]
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher(events, observations),
        cache_path=tmp_path / "source_id_order",
    )

    caplog.set_level(logging.WARNING, logger=fem.logger.name)
    await manager.refresh()

    by_id = {event.id: event for event in manager.get_events(symbol="TON/USDT:USDT")}
    assert by_id["close-1"].pnl == pytest.approx(1.0)
    assert by_id["close-2"].pnl == pytest.approx(2.0)
    assert by_id["close-1"].pnl_source == fem.PNL_SOURCE_SYNTHETIC_EXACT
    assert by_id["close-2"].pnl_source == fem.PNL_SOURCE_SYNTHETIC_EXACT
    assert any(
        "deferred aggregate realized PnL observation matching" in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_manager_defers_ambiguous_cycle_observations(caplog, tmp_path: Path):
    ts = 1_700_000_000_000
    events = [
        _kucoin_manager_fill("entry-1", ts, side="buy", qty=1.0, price=10.0),
        _kucoin_manager_fill("close-1", ts + 60_000, side="sell", qty=-1.0, price=11.0),
        _kucoin_manager_fill("entry-2", ts + 120_000, side="buy", qty=1.0, price=20.0),
        _kucoin_manager_fill("close-2", ts + 180_000, side="sell", qty=-1.0, price=22.0),
    ]
    observations = [
        _kucoin_cycle_observation("", realized_pnl=1.25, update_time=ts + 240_000),
        _kucoin_cycle_observation("", realized_pnl=2.5, update_time=ts + 180_000),
    ]
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher(events, observations),
        cache_path=tmp_path / "ambiguous_cycles",
    )

    caplog.set_level(logging.WARNING, logger=fem.logger.name)
    await manager.refresh()

    by_id = {event.id: event for event in manager.get_events(symbol="TON/USDT:USDT")}
    assert by_id["close-1"].pnl == pytest.approx(1.0)
    assert by_id["close-2"].pnl == pytest.approx(2.0)
    assert by_id["close-1"].pnl_source == fem.PNL_SOURCE_SYNTHETIC_EXACT
    assert by_id["close-2"].pnl_source == fem.PNL_SOURCE_SYNTHETIC_EXACT
    assert any(
        "deferred aggregate realized PnL observation matching" in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_manager_mid_position_cycle_observation_stays_degraded(
    caplog,
    tmp_path: Path,
):
    ts = 1_700_000_000_000
    events = [
        _kucoin_manager_fill(
            "close-1a",
            ts + 60_000,
            side="sell",
            qty=-0.4,
            price=11.0,
        ),
        _kucoin_manager_fill(
            "close-1b",
            ts + 61_000,
            side="sell",
            qty=-0.6,
            price=12.0,
        ),
    ]
    observations = [
        _kucoin_cycle_observation("100", realized_pnl=1.25, close_time=ts + 61_000),
    ]
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=_StaticFetcher(events, observations),
        cache_path=tmp_path / "mid_position",
    )

    caplog.set_level(logging.WARNING, logger=fem.logger.name)
    await manager.refresh()

    by_id = {event.id: event for event in manager.get_events(symbol="TON/USDT:USDT")}
    assert by_id["close-1a"].pnl_source == fem.PNL_SOURCE_SYNTHETIC_DEGRADED
    assert by_id["close-1b"].pnl_source == fem.PNL_SOURCE_SYNTHETIC_DEGRADED
    assert by_id["close-1a"].pnl_synthetic_reason == "incomplete_position_basis"
    assert by_id["close-1b"].pnl_synthetic_reason == "incomplete_position_basis"
    assert any(
        "deferred aggregate realized PnL observation matching" in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_kucoin_fetcher_empty_fetch_logs_debug(monkeypatch, caplog):
    fetcher = KucoinFetcher(api=object())

    async def _fetch_trades(since_ms, until_ms):
        return []

    monkeypatch.setattr(fetcher, "_fetch_trades", _fetch_trades)

    with caplog.at_level(logging.DEBUG, logger=fem.logger.name):
        out = await fetcher.fetch(
            since_ms=1_700_000_000_000,
            until_ms=None,
            detail_cache={},
        )

    assert out == []
    records = [
        record
        for record in caplog.records
        if "KucoinFetcher: fetched 0 trade events" in record.message
    ]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG
    assert not any(
        "KucoinFetcher: fetching fill history" in record.message
        and record.levelno >= logging.INFO
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_refresh_latest_does_not_extend_to_old_synthetic_pnl(tmp_path: Path):
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    old_ts = now_ms - 3 * 24 * 60 * 60 * 1000
    events = [
        _kucoin_manager_fill(
            "old-synthetic",
            old_ts,
            side="sell",
            qty=-1.0,
            price=10.0,
        )
    ]
    events[0]["pnl_status"] = "complete"
    events[0]["pnl_source"] = fem.PNL_SOURCE_SYNTHETIC_DEGRADED
    events[0]["pnl_synthetic_reason"] = "incomplete_position_basis"
    for idx in range(30):
        ts = now_ms - (30 - idx) * 60_000
        events.append(
            _kucoin_manager_fill(
                f"recent-{idx}",
                ts,
                side="buy",
                qty=1.0,
                price=10.0 + idx,
            )
        )
    fetcher = _StaticFetcher([])
    manager = FillEventsManager(
        exchange="kucoin",
        user="default",
        fetcher=fetcher,
        cache_path=tmp_path / "refresh_latest_synthetic_bound",
        fallback_fee_fraction=0.0,
    )
    manager._events = [FillEvent.from_dict(ev) for ev in events]
    manager._loaded = True

    await manager.refresh_latest(overlap=20)

    assert fetcher.calls
    assert fetcher.calls[-1][0] is not None
    assert fetcher.calls[-1][0] > old_ts


def test_kucoin_pnl_discrepancy_logs_symbol_diagnostics(caplog):
    fetcher = KucoinFetcher(api=object())
    fem._pnl_discrepancy_last_log.clear()
    fem._pnl_discrepancy_last_delta.clear()
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    trades = [
        {
            "id": "close-1",
            "symbol": "TAO/USDT:USDT",
            "side": "sell",
            "position_side": "long",
        },
        {
            "id": "open-1",
            "symbol": "SUI/USDT:USDT",
            "side": "buy",
            "position_side": "long",
        },
    ]
    positions = [
        {
            "symbol": "TAO/USDT:USDT",
            "lastUpdateTimestamp": now_ms,
            "realizedPnl": 1.25,
        },
        {
            "symbol": "SUI/USDT:USDT",
            "lastUpdateTimestamp": now_ms + 1000,
            "realizedPnl": -0.25,
        },
    ]

    caplog.set_level(logging.DEBUG, logger=fem.logger.name)
    fetcher._log_discrepancies(
        {"close-1": 25.0, "open-1": 0.0},
        positions,
        trades,
    )

    messages = [rec.getMessage() for rec in caplog.records]
    assert not any(rec.levelno >= logging.WARNING for rec in caplog.records)
    assert any(
        "diagnostic trade-derived local sum 25.00 differs from authoritative positions_history 1.00"
        in msg
        for msg in messages
    )
    assert any("top=TAO/USDT:USDT:local=25.00,history=1.25" in msg for msg in messages)
    assert any(
        "KucoinFetcher reconciliation detail symbol=TAO/USDT:USDT" in msg
        and "close_fills=1" in msg
        and "KuCoin contract multiplier/PnL model mismatch" in msg
        for msg in messages
    )


# ---------------------------------------------------------------------------
# GateioFetcher tests
# ---------------------------------------------------------------------------


class _FakeGateioAPI:
    """Fake GateIO API for testing GateioFetcher."""

    def __init__(
        self,
        trades_batches: List[List[Dict[str, Any]]],
        orders_batches: List[List[Dict[str, Any]]],
    ) -> None:
        self._trades_batches = list(trades_batches)
        self._orders_batches = list(orders_batches)
        self.trade_calls: List[Dict[str, Any]] = []
        self.order_calls: List[Dict[str, Any]] = []

    async def fetch_my_trades(self, params: Dict[str, Any] = None):
        self.trade_calls.append(dict(params or {}))
        if not self._trades_batches:
            return []
        return self._trades_batches.pop(0)

    async def private_futures_get_settle_my_trades_timerange(self, params: Dict[str, Any] = None):
        """Return trades in raw Gate.io format for the timerange endpoint."""
        self.trade_calls.append(dict(params or {}))
        if not self._trades_batches:
            return []
        ccxt_trades = self._trades_batches.pop(0)
        # Convert CCXT-like format to raw Gate.io format
        raw_trades = []
        for t in ccxt_trades:
            info = t.get("info", {})
            # Convert ms timestamp to seconds (float)
            ts_s = t.get("timestamp", 0) / 1000.0
            # Get size with sign from side
            size = float(info.get("size") or t.get("amount") or 0)
            if t.get("side") == "sell":
                size = -abs(size)
            # Convert symbol to contract format (BTC/USDT:USDT -> BTC_USDT)
            symbol = t.get("symbol", "")
            contract = symbol.replace("/", "_").replace(":USDT", "") if symbol else ""
            raw_trade = {
                "trade_id": t.get("id") or info.get("trade_id"),
                "order_id": t.get("order") or info.get("order_id"),
                "create_time": str(ts_s),
                "contract": contract,
                "size": size,
                "price": float(t.get("price") or info.get("price") or 0),
                "fee": float(t.get("fee", {}).get("cost", 0)) if t.get("fee") else 0,
                "text": info.get("text", ""),
                "close_size": float(info.get("close_size", 0)),
                "role": "maker",
            }
            reduce_only = info.get("is_reduce_only", t.get("reduceOnly", False))
            if reduce_only:
                raw_trade["is_reduce_only"] = reduce_only
            raw_trades.append(raw_trade)
        return raw_trades

    async def fetch_closed_orders(self, params: Dict[str, Any] = None):
        self.order_calls.append(dict(params or {}))
        if not self._orders_batches:
            return []
        return self._orders_batches.pop(0)


@pytest.mark.asyncio
async def test_gateio_fetcher_hostile_error_text_preserves_original_failure():
    secret = "api_key=gateio-hostile-string"

    class HostileError(RuntimeError):
        def __str__(self):
            raise KeyboardInterrupt(secret)

    original = HostileError()

    class FailingGateioAPI:
        async def private_futures_get_settle_my_trades_timerange(self, _params):
            raise original

    fetcher = GateioFetcher(FailingGateioAPI(), trade_limit=100)

    with pytest.raises(HostileError) as captured:
        await fetcher._fetch_trades(1_700_000_000_000, 1_700_000_060_000)

    assert captured.value is original


@pytest.mark.asyncio
async def test_gateio_fetcher_classifies_late_rate_limit_marker(monkeypatch):
    class LateRateLimitAPI:
        def __init__(self):
            self.calls = 0

        async def private_futures_get_settle_my_trades_timerange(self, _params):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError(("x" * 5000) + " TOO_MANY_REQUESTS")
            return []

    api = LateRateLimitAPI()
    sleep = AsyncMock()
    monkeypatch.setattr(fem.asyncio, "sleep", sleep)
    fetcher = GateioFetcher(api, trade_limit=100)

    assert await fetcher._fetch_trades(1_700_000_000_000, 1_700_000_060_000) == []
    assert api.calls == 2
    sleep.assert_awaited_once_with(2)


@pytest.mark.asyncio
async def test_gateio_fetcher_does_not_broaden_rate_limit_marker_case(monkeypatch):
    class LowercaseMarkerAPI:
        def __init__(self):
            self.calls = 0

        async def private_futures_get_settle_my_trades_timerange(self, _params):
            self.calls += 1
            raise RuntimeError("too_many_requests")

    api = LowercaseMarkerAPI()
    sleep = AsyncMock()
    monkeypatch.setattr(fem.asyncio, "sleep", sleep)
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(RuntimeError, match="too_many_requests"):
        await fetcher._fetch_trades(1_700_000_000_000, 1_700_000_060_000)

    assert api.calls == 1
    sleep.assert_not_awaited()


def test_disk_full_text_fallback_preserves_marker_case():
    assert fem._is_disk_full_error(RuntimeError("No space left on device"))
    assert not fem._is_disk_full_error(RuntimeError("no space left on device"))


def _make_gateio_trade(
    trade_id: str,
    order_id: str,
    ts: int,
    symbol: str = "BTC/USDT:USDT",
    side: str = "buy",
    amount: float = 1.0,
    price: float = 50000.0,
    fee_cost: float = 0.01,
    text: str = "",
    close_size: float = 0.0,
) -> Dict[str, Any]:
    """Helper to create a GateIO trade dict."""
    return {
        "id": trade_id,
        "order": order_id,
        "symbol": symbol,
        "side": side,
        "amount": amount,
        "price": price,
        "timestamp": ts,
        "fee": {"currency": "USDT", "cost": fee_cost},
        "info": {
            "trade_id": trade_id,
            "order_id": order_id,
            "text": text,
            "close_size": str(close_size),
            "size": str(amount),
            "price": str(price),
        },
    }


def _make_gateio_order(
    order_id: str,
    ts: int,
    symbol: str = "BTC/USDT:USDT",
    side: str = "buy",
    amount: float = 1.0,
    pnl: float = 0.0,
    client_order_id: str = "",
    reduce_only: bool = False,
) -> Dict[str, Any]:
    """Helper to create a GateIO order dict."""
    return {
        "id": order_id,
        "symbol": symbol,
        "side": side,
        "amount": amount,
        "timestamp": ts,
        "clientOrderId": client_order_id,
        "reduceOnly": reduce_only,
        "info": {
            "id": order_id,
            "pnl": str(pnl),
            "text": client_order_id,
            "is_reduce_only": reduce_only,
        },
    }


@pytest.mark.asyncio
async def test_gateio_fetcher_merges_trades_with_orders(monkeypatch):
    """Test that trades are fetched and merged with order PnL."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    trades = [
        _make_gateio_trade(
            trade_id="trade-1",
            order_id="order-1",
            ts=now_ms - 1000,
            amount=1.0,
            text="entry_initial_normal_long",
        ),
        _make_gateio_trade(
            trade_id="trade-2",
            order_id="order-2",
            ts=now_ms - 500,
            side="sell",
            amount=1.0,
            text="close_grid_long",
            close_size=1.0,
        ),
    ]

    orders = [
        _make_gateio_order(
            order_id="order-1",
            ts=now_ms - 1000,
            pnl=0.0,
            client_order_id="entry_initial_normal_long",
        ),
        _make_gateio_order(
            order_id="order-2",
            ts=now_ms - 500,
            side="sell",
            pnl=10.5,
            client_order_id="close_grid_long",
            reduce_only=True,
        ),
    ]

    api = _FakeGateioAPI([trades], [orders])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = GateioFetcher(api, trade_limit=100)
    detail_cache: Dict[str, Tuple[str, str]] = {}

    events = await fetcher.fetch(
        since_ms=now_ms - 2000,
        until_ms=now_ms,
        detail_cache=detail_cache,
    )

    assert len(events) == 2

    # Check entry trade. Missing finished-order pnl must not mark an entry pending.
    entry = events[0]
    assert entry["id"] == "trade-1"
    assert entry["pnl"] == pytest.approx(0.0)
    assert entry["fees"]["cost"] == pytest.approx(0.01)
    assert entry["client_order_id"] == "entry_initial_normal_long"
    assert entry["position_side"] == "long"
    assert "pnl_status" not in entry
    assert "pnl_source" not in entry

    # Check close trade
    close = events[1]
    assert close["id"] == "trade-2"
    assert close["pnl"] == pytest.approx(10.5)
    assert close["fees"]["cost"] == pytest.approx(0.01)
    assert close["position_side"] == "long"  # Closing a long position
    assert close["pnl_status"] == "complete"
    assert close["pnl_source"] == "authoritative"


@pytest.mark.asyncio
async def test_gateio_fetcher_distributes_pnl_proportionally(monkeypatch):
    """Test that order PnL is distributed across multiple fills."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    # Two trades for one order
    trades = [
        _make_gateio_trade(
            trade_id="trade-1",
            order_id="order-1",
            ts=now_ms - 100,
            side="sell",
            amount=30.0,  # 30% of order
            close_size=30.0,
        ),
        _make_gateio_trade(
            trade_id="trade-2",
            order_id="order-1",
            ts=now_ms - 50,
            side="sell",
            amount=70.0,  # 70% of order
            close_size=70.0,
        ),
    ]

    orders = [
        _make_gateio_order(
            order_id="order-1",
            ts=now_ms - 100,
            side="sell",
            amount=100.0,
            pnl=100.0,  # Total PnL to distribute
            reduce_only=True,
        ),
    ]

    api = _FakeGateioAPI([trades], [orders])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = GateioFetcher(api, trade_limit=100)

    events = await fetcher.fetch(
        since_ms=now_ms - 1000,
        until_ms=now_ms,
        detail_cache={},
    )

    assert len(events) == 2

    # PnL should be distributed 30/70 and stay authoritative on every child fill.
    pnls = {ev["id"]: ev["pnl"] for ev in events}
    assert pnls["trade-1"] == pytest.approx(30.0)  # 30%
    assert pnls["trade-2"] == pytest.approx(70.0)  # 70%
    assert {ev["pnl_status"] for ev in events} == {"complete"}
    assert {ev["pnl_source"] for ev in events} == {"authoritative"}


@pytest.mark.asyncio
async def test_gateio_fetcher_uses_detail_cache(monkeypatch):
    """Test that detail cache is used and populated."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    trades = [
        _make_gateio_trade(
            trade_id="trade-cached",
            order_id="order-1",
            ts=now_ms - 100,
            text="",  # No text in trade
        ),
    ]

    orders = [
        _make_gateio_order(
            order_id="order-1",
            ts=now_ms - 100,
            client_order_id="",  # No client order ID
        ),
    ]

    api = _FakeGateioAPI([trades], [orders])

    # Pre-populated cache
    detail_cache: Dict[str, Tuple[str, str]] = {
        "trade-cached": ("cached-client-id", "cached-pb-type"),
    }

    fetcher = GateioFetcher(api, trade_limit=100)

    events = await fetcher.fetch(
        since_ms=now_ms - 1000,
        until_ms=now_ms,
        detail_cache=detail_cache,
    )

    assert len(events) == 1
    event = events[0]
    assert event["client_order_id"] == "cached-client-id"
    assert event["pb_order_type"] == "cached-pb-type"


@pytest.mark.asyncio
async def test_gateio_fetcher_captures_fees(monkeypatch):
    """Test that fees are captured from trades (not orders)."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    trades = [
        _make_gateio_trade(
            trade_id="trade-1",
            order_id="order-1",
            ts=now_ms - 100,
            fee_cost=0.05,
        ),
    ]

    orders = [
        _make_gateio_order(
            order_id="order-1",
            ts=now_ms - 100,
        ),
    ]

    api = _FakeGateioAPI([trades], [orders])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = GateioFetcher(api, trade_limit=100)

    events = await fetcher.fetch(
        since_ms=now_ms - 1000,
        until_ms=now_ms,
        detail_cache={},
    )

    assert len(events) == 1
    assert events[0]["fees"] is not None
    assert events[0]["fees"]["cost"] == pytest.approx(0.05)
    assert events[0]["fees"]["currency"] == "USDT"


@pytest.mark.asyncio
async def test_gateio_fetcher_uses_market_contract_size_for_fee_notional(monkeypatch):
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    trades = [
        _make_gateio_trade(
            trade_id="trade-doge",
            order_id="order-doge",
            ts=now_ms - 100,
            symbol="DOGE/USDT:USDT",
            amount=1.0,
            price=0.20,
            fee_cost=0.004,
        ),
    ]
    orders = [_make_gateio_order(order_id="order-doge", ts=now_ms - 100)]
    api = _FakeGateioAPI([trades], [orders])
    api.markets = {"DOGE/USDT:USDT": {"id": "DOGE_USDT", "contractSize": 100.0}}
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = GateioFetcher(api, trade_limit=100)
    events = await fetcher.fetch(
        since_ms=now_ms - 1_000,
        until_ms=now_ms,
        detail_cache={},
    )

    assert events[0]["c_mult"] == pytest.approx(100.0)
    fee_paid, meta = fem._normalize_fee_paid_from_payload(
        events[0],
        fallback_fee_fraction=0.0002,
        max_abs_fee_fraction=0.001,
    )
    assert fee_paid == pytest.approx(-0.004)
    assert meta["fee_notional"] == pytest.approx(20.0)
    assert meta["fee_ratio"] == pytest.approx(-0.0002)
    assert meta["fee_quality"] == fem.FEE_QUALITY_EXACT


@pytest.mark.asyncio
async def test_gateio_fetcher_position_side_inference(monkeypatch):
    """Test position side is inferred correctly from side and close status."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    trades = [
        # Entry long (buy, not close)
        _make_gateio_trade(
            trade_id="entry-long",
            order_id="order-1",
            ts=now_ms - 400,
            side="buy",
            close_size=0,
        ),
        # Close long (sell, is close)
        _make_gateio_trade(
            trade_id="close-long",
            order_id="order-2",
            ts=now_ms - 300,
            side="sell",
            close_size=1.0,
        ),
        # Entry short (sell, not close)
        _make_gateio_trade(
            trade_id="entry-short",
            order_id="order-3",
            ts=now_ms - 200,
            side="sell",
            close_size=0,
        ),
        # Close short (buy, is close)
        _make_gateio_trade(
            trade_id="close-short",
            order_id="order-4",
            ts=now_ms - 100,
            side="buy",
            close_size=1.0,
        ),
    ]

    orders = [
        _make_gateio_order(order_id="order-1", ts=now_ms - 400, side="buy", pnl=0),
        _make_gateio_order(
            order_id="order-2", ts=now_ms - 300, side="sell", pnl=5.0, reduce_only=True
        ),
        _make_gateio_order(order_id="order-3", ts=now_ms - 200, side="sell", pnl=0),
        _make_gateio_order(
            order_id="order-4", ts=now_ms - 100, side="buy", pnl=3.0, reduce_only=True
        ),
    ]

    api = _FakeGateioAPI([trades], [orders])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda v: v or "unknown")

    fetcher = GateioFetcher(api, trade_limit=100)

    events = await fetcher.fetch(
        since_ms=now_ms - 1000,
        until_ms=now_ms,
        detail_cache={},
    )

    events_by_id = {ev["id"]: ev for ev in events}

    assert events_by_id["entry-long"]["position_side"] == "long"
    assert events_by_id["close-long"]["position_side"] == "long"
    assert events_by_id["entry-short"]["position_side"] == "short"
    assert events_by_id["close-short"]["position_side"] == "short"


def _gateio_order_with_raw_pnl(
    order_id: str,
    pnl: Any,
    *,
    include_pnl: bool = True,
    reduce_only: bool = False,
) -> Dict[str, Any]:
    info: Dict[str, Any] = {"id": order_id, "text": "", "is_reduce_only": reduce_only}
    if include_pnl:
        info["pnl"] = pnl
    return {
        "id": order_id,
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "amount": 1.0,
        "timestamp": 1,
        "clientOrderId": "",
        "reduceOnly": reduce_only,
        "info": info,
    }


def _assert_gateio_pending(event: Dict[str, Any]) -> None:
    assert event["pnl"] == pytest.approx(0.0)
    assert event["pnl_status"] == "pending"
    assert event["pnl_source"] == "pending"
    parsed = FillEvent.from_dict(event)
    assert parsed.pnl == pytest.approx(0.0)
    assert parsed.pnl_status == "pending"
    assert parsed.pnl_source == "pending"
    assert parsed.pnl_pending


def _assert_gateio_authoritative_zero(event: Dict[str, Any]) -> None:
    assert event["pnl"] == pytest.approx(0.0)
    assert event["pnl_status"] == "complete"
    assert event["pnl_source"] == "authoritative"
    parsed = FillEvent.from_dict(event)
    assert parsed.pnl == pytest.approx(0.0)
    assert parsed.pnl_status == "complete"
    assert parsed.pnl_source == "authoritative"
    assert not parsed.pnl_pending


def test_gateio_missing_closed_order_close_is_pending():
    trade = _make_gateio_trade(
        trade_id="close-1",
        order_id="order-missing",
        ts=1_700_000_000_000,
        side="sell",
        close_size=1.0,
    )
    events = GateioFetcher(None)._merge_trades_with_orders([trade], {}, {})

    assert len(events) == 1
    _assert_gateio_pending(events[0])
    assert events[0]["position_side"] == "long"


def test_gateio_reduce_only_trade_without_order_is_pending():
    trade = _make_gateio_trade(
        trade_id="close-1",
        order_id="order-missing",
        ts=1_700_000_000_000,
        side="buy",
        close_size=0.0,
    )
    trade["info"]["is_reduce_only"] = True
    events = GateioFetcher(None)._merge_trades_with_orders([trade], {}, {})

    assert len(events) == 1
    _assert_gateio_pending(events[0])
    assert events[0]["position_side"] == "short"


def test_gateio_missing_order_pnl_is_distributed_as_pending():
    trades = [
        _make_gateio_trade(
            trade_id="close-30",
            order_id="order-1",
            ts=1_700_000_000_000,
            side="sell",
            amount=30.0,
            close_size=30.0,
        ),
        _make_gateio_trade(
            trade_id="close-70",
            order_id="order-1",
            ts=1_700_000_000_100,
            side="sell",
            amount=70.0,
            close_size=70.0,
        ),
    ]
    events = GateioFetcher(None)._merge_trades_with_orders(trades, {}, {})

    assert len(events) == 2
    assert {event["pnl"] for event in events} == {0.0}
    assert {event["pnl_status"] for event in events} == {"pending"}
    assert {event["pnl_source"] for event in events} == {"pending"}


@pytest.mark.parametrize(
    "pnl",
    [None, "", " ", "nan", "inf", "-inf", float("nan"), float("inf"), "not-a-number", True],
)
def test_gateio_close_without_explicit_finite_pnl_is_pending(pnl):
    trade = _make_gateio_trade(
        trade_id="close-1",
        order_id="order-1",
        ts=1_700_000_000_000,
        side="sell",
        close_size=2.0,
    )
    order = _gateio_order_with_raw_pnl("order-1", pnl, reduce_only=True)
    events = GateioFetcher(None)._merge_trades_with_orders([trade], {"order-1": order}, {})

    assert len(events) == 1
    _assert_gateio_pending(events[0])


def test_gateio_close_without_pnl_key_is_pending():
    trade = _make_gateio_trade(
        trade_id="close-1",
        order_id="order-1",
        ts=1_700_000_000_000,
        side="sell",
        close_size=1.0,
    )
    order = _gateio_order_with_raw_pnl("order-1", None, include_pnl=False, reduce_only=True)
    events = GateioFetcher(None)._merge_trades_with_orders([trade], {"order-1": order}, {})

    _assert_gateio_pending(events[0])


@pytest.mark.parametrize("pnl", ["0", "0.0", 0, 0.0])
def test_gateio_explicit_zero_close_pnl_stays_authoritative(pnl):
    trade = _make_gateio_trade(
        trade_id="close-1",
        order_id="order-1",
        ts=1_700_000_000_000,
        side="sell",
        close_size=1.0,
    )
    order = _gateio_order_with_raw_pnl("order-1", pnl, reduce_only=True)
    events = GateioFetcher(None)._merge_trades_with_orders([trade], {"order-1": order}, {})

    _assert_gateio_authoritative_zero(events[0])


def test_gateio_entry_without_order_or_pnl_is_not_pending():
    missing_order = _make_gateio_trade(
        trade_id="entry-missing",
        order_id="order-missing",
        ts=1_700_000_000_000,
        side="buy",
        close_size=0.0,
    )
    no_pnl = _make_gateio_trade(
        trade_id="entry-no-pnl",
        order_id="order-1",
        ts=1_700_000_000_100,
        side="sell",
        close_size=0.0,
    )
    order = _gateio_order_with_raw_pnl("order-1", None, include_pnl=False)
    events = GateioFetcher(None)._merge_trades_with_orders(
        [missing_order, no_pnl],
        {"order-1": order},
        {},
    )

    by_id = {event["id"]: event for event in events}
    assert by_id["entry-missing"]["pnl"] == pytest.approx(0.0)
    assert by_id["entry-no-pnl"]["pnl"] == pytest.approx(0.0)
    assert by_id["entry-missing"]["position_side"] == "long"
    assert by_id["entry-no-pnl"]["position_side"] == "short"
    for event in events:
        assert "pnl_status" not in event
        assert "pnl_source" not in event


@pytest.mark.asyncio
async def test_gateio_fetch_short_scan_missing_reducing_order_is_unavailable():
    now_ms = 1_700_000_000_000
    trades = [
        _make_gateio_trade(
            trade_id="entry-1",
            order_id="entry-order",
            ts=now_ms - 100,
            side="buy",
            close_size=0.0,
        ),
        _make_gateio_trade(
            trade_id="close-1",
            order_id="close-order",
            ts=now_ms - 50,
            side="sell",
            close_size=1.0,
        ),
    ]
    api = _FakeGateioAPI([trades], [[_make_gateio_order(order_id="entry-order", ts=now_ms)]])
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="short page") as captured:
        await fetcher.fetch(since_ms=now_ms - 1_000, until_ms=now_ms, detail_cache={})

    assert captured.value.surface == "fills"
    assert "close-order" in str(captured.value)


@pytest.mark.asyncio
async def test_gateio_fetch_empty_scan_missing_reduce_only_order_is_unavailable():
    now_ms = 1_700_000_000_000
    trade = _make_gateio_trade(
        trade_id="close-1",
        order_id="close-order",
        ts=now_ms - 50,
        side="buy",
        close_size=0.0,
    )
    trade["info"]["is_reduce_only"] = True
    api = _FakeGateioAPI([[trade]], [[]])
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="empty page"):
        await fetcher.fetch(since_ms=now_ms - 1_000, until_ms=now_ms, detail_cache={})


@pytest.mark.asyncio
async def test_gateio_fetch_orders_pagination_cap_missing_reducing_order_is_unavailable():
    pages = [
        [
            {"id": f"p{page}-{index}", "info": {"pnl": "0"}}
            for index in range(100)
        ]
        for page in range(400)
    ]
    api = _FakeGateioAPI([], pages)
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="pagination cap") as captured:
        await fetcher._fetch_orders_for_pnl({"close-order"}, {"close-order"})

    assert len(api.order_calls) == 400
    assert "1 reducing order(s) without PnL" in str(captured.value)


@pytest.mark.asyncio
async def test_gateio_short_scan_keeps_found_close_and_missing_entry(monkeypatch):
    now_ms = 1_700_000_000_000
    trades = [
        _make_gateio_trade(
            trade_id="entry-1",
            order_id="entry-order",
            ts=now_ms - 100,
            side="buy",
            close_size=0.0,
        ),
        _make_gateio_trade(
            trade_id="close-1",
            order_id="close-order",
            ts=now_ms - 50,
            side="sell",
            amount=2.0,
            close_size=2.0,
        ),
    ]
    close_order = _gateio_order_with_raw_pnl("close-order", "0", reduce_only=True)
    api = _FakeGateioAPI([trades], [[close_order]])
    monkeypatch.setattr("src.fill_events_manager.custom_id_to_snake", lambda value: value or "unknown")
    fetcher = GateioFetcher(api, trade_limit=100)

    events = await fetcher.fetch(since_ms=now_ms - 1_000, until_ms=now_ms, detail_cache={})

    by_id = {event["id"]: event for event in events}
    assert "pnl_status" not in by_id["entry-1"]
    assert "pnl_source" not in by_id["entry-1"]
    assert by_id["entry-1"]["pnl"] == pytest.approx(0.0)
    _assert_gateio_authoritative_zero(by_id["close-1"])
    assert len(api.order_calls) == 1


@pytest.mark.asyncio
async def test_gateio_entry_only_missing_order_does_not_fail_scan():
    now_ms = 1_700_000_000_000
    trade = _make_gateio_trade(
        trade_id="entry-1",
        order_id="entry-order",
        ts=now_ms - 100,
        side="buy",
        close_size=0.0,
    )
    api = _FakeGateioAPI([[trade]], [[]])
    fetcher = GateioFetcher(api, trade_limit=100)

    events = await fetcher.fetch(since_ms=now_ms - 1_000, until_ms=now_ms, detail_cache={})

    assert len(events) == 1
    assert events[0]["pnl"] == pytest.approx(0.0)
    assert events[0]["position_side"] == "long"
    assert "pnl_status" not in events[0]
    assert "pnl_source" not in events[0]


@pytest.mark.asyncio
async def test_gateio_entry_only_order_without_pnl_does_not_fail_scan():
    now_ms = 1_700_000_000_000
    trade = _make_gateio_trade(
        trade_id="entry-1",
        order_id="entry-order",
        ts=now_ms - 100,
        side="sell",
        close_size=0.0,
    )
    order = _gateio_order_with_raw_pnl("entry-order", None, include_pnl=False)
    api = _FakeGateioAPI([[trade]], [[order]])
    fetcher = GateioFetcher(api, trade_limit=100)

    events = await fetcher.fetch(since_ms=now_ms - 1_000, until_ms=now_ms, detail_cache={})

    assert len(events) == 1
    assert events[0]["pnl"] == pytest.approx(0.0)
    assert events[0]["position_side"] == "short"
    assert "pnl_status" not in events[0]
    assert "pnl_source" not in events[0]


@pytest.mark.asyncio
async def test_gateio_reducing_order_rate_limit_still_sleeps(monkeypatch):
    class RateLimitedThenEmpty:
        def __init__(self):
            self.calls = 0

        async def fetch_closed_orders(self, params=None):
            self.calls += 1
            if self.calls == 1:
                raise RateLimitExceeded("TOO_MANY_REQUESTS")
            return []

    api = RateLimitedThenEmpty()
    sleep = AsyncMock()
    monkeypatch.setattr(fem.asyncio, "sleep", sleep)
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="empty page"):
        await fetcher._fetch_orders_for_pnl({"close-order"}, {"close-order"})

    assert api.calls == 2
    sleep.assert_awaited_once_with(1.0)


class _WorkingOrderGateioAPI(_FakeGateioAPI):
    """Fake Gate.io API with a per-order lookup for resting reducing orders."""

    def __init__(
        self,
        trades_batches: List[List[Dict[str, Any]]],
        orders_batches: List[List[Dict[str, Any]]],
        lookup: Any,
    ) -> None:
        super().__init__(trades_batches, orders_batches)
        self._lookup = lookup
        self.lookup_calls: List[Tuple[str, Optional[str]]] = []

    async def fetch_order(self, id: str, symbol: Optional[str] = None, params=None):
        self.lookup_calls.append((id, symbol))
        result = self._lookup(id, symbol) if callable(self._lookup) else self._lookup
        if isinstance(result, BaseException):
            raise result
        return deepcopy(result)


def _gateio_working_order(
    order_id: str,
    *,
    symbol: str = "BTC/USDT:USDT",
    status: str = "open",
    raw_status: Optional[str] = None,
    size: Any = -3,
    left: Any = -1,
    raw_id: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "id": order_id,
        "symbol": symbol,
        "status": status,
        "reduceOnly": True,
        "info": {
            "id": order_id if raw_id is None else raw_id,
            "status": status if raw_status is None else raw_status,
            "size": size,
            "left": left,
            "is_reduce_only": True,
            "text": "t-close",
        },
    }


def _gateio_finished_close_order(order_id: str, pnl: Any, *, size: Any, left: Any) -> Dict[str, Any]:
    order = _gateio_order_with_raw_pnl(order_id, pnl, reduce_only=True)
    order["status"] = "closed"
    order["info"].update({"status": "finished", "size": size, "left": left})
    return order


def _gateio_partial_close_trades(now_ms: int) -> List[Dict[str, Any]]:
    return [
        _make_gateio_trade(
            trade_id="entry-1",
            order_id="entry-order",
            ts=now_ms - 300,
            side="buy",
            amount=3.0,
            price=100.0,
            close_size=0.0,
        ),
        _make_gateio_trade(
            trade_id="close-1",
            order_id="close-order",
            ts=now_ms - 200,
            side="sell",
            amount=2.0,
            price=110.0,
            close_size=2.0,
        ),
    ]


@pytest.mark.asyncio
async def test_gateio_working_partial_close_publishes_pending_structural_fill():
    now_ms = 1_700_000_000_000
    entry_order = _make_gateio_order(order_id="entry-order", ts=now_ms, pnl=0)
    api = _WorkingOrderGateioAPI(
        [_gateio_partial_close_trades(now_ms)],
        [[entry_order]],
        _gateio_working_order("close-order"),
    )
    batches: List[List[Dict[str, Any]]] = []
    fetcher = GateioFetcher(api, trade_limit=100)

    events = await fetcher.fetch(
        since_ms=now_ms - 1_000,
        until_ms=now_ms,
        detail_cache={},
        on_batch=batches.append,
    )

    assert api.lookup_calls == [("close-order", "BTC/USDT:USDT")]
    assert [[event["id"] for event in batch] for batch in batches] == [["entry-1", "close-1"]]
    by_id = {event["id"]: event for event in events}
    _assert_gateio_pending(by_id["close-1"])
    assert by_id["close-1"]["position_side"] == "long"
    assert by_id["close-1"]["qty"] == pytest.approx(2.0)
    assert "pnl_status" not in by_id["entry-1"]


@pytest.mark.parametrize(
    "lookup",
    [
        fem.OrderNotFound("ORDER_NOT_FOUND"),
        _gateio_working_order("close-order", status="closed", raw_status="finished", left=0),
        _gateio_working_order("close-order", status="canceled", raw_status="finished"),
        _gateio_working_order("close-order", raw_status="finished"),
        _gateio_working_order("close-order", status="closed"),
        _gateio_working_order("close-order", left=-3),
        _gateio_working_order("close-order", size=None),
        _gateio_working_order("close-order", left="nan"),
        _gateio_working_order("close-order", left=0),
        _gateio_working_order("close-order", left="0"),
        _gateio_working_order("close-order", size=-3, left=1),
        _gateio_working_order("close-order", size=3, left=-1),
        _gateio_working_order("close-order", symbol="ETH/USDT:USDT"),
        _gateio_working_order("other-order"),
        _gateio_working_order("close-order", raw_id="other-order"),
        None,
        [],
    ],
    ids=[
        "not-found",
        "finished",
        "cancelled",
        "raw-finished",
        "unified-closed",
        "unfilled",
        "missing-size",
        "nonfinite-left",
        "open-nothing-left",
        "open-nothing-left-text",
        "opposite-sign-left-short",
        "opposite-sign-left-long",
        "symbol-mismatch",
        "id-mismatch",
        "raw-id-mismatch",
        "none",
        "non-dict",
    ],
)
@pytest.mark.asyncio
async def test_gateio_missing_reducing_order_without_working_proof_fails_closed(lookup):
    now_ms = 1_700_000_000_000
    entry_order = _make_gateio_order(order_id="entry-order", ts=now_ms, pnl=0)
    api = _WorkingOrderGateioAPI(
        [_gateio_partial_close_trades(now_ms)],
        [[entry_order]],
        lookup,
    )
    batches: List[List[Dict[str, Any]]] = []
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="short page") as captured:
        await fetcher.fetch(
            since_ms=now_ms - 1_000,
            until_ms=now_ms,
            detail_cache={},
            on_batch=batches.append,
        )

    assert captured.value.surface == "fills"
    assert "close-order" in str(captured.value)
    assert "working-order proof" in str(captured.value)
    assert api.lookup_calls == [("close-order", "BTC/USDT:USDT")]
    assert batches == []


@pytest.mark.asyncio
async def test_gateio_working_order_lookup_failure_fails_closed_without_error_text():
    now_ms = 1_700_000_000_000
    secret = "api_key=gateio-hostile-string"
    failure = RuntimeError(secret)
    api = _WorkingOrderGateioAPI(
        [_gateio_partial_close_trades(now_ms)],
        [[_make_gateio_order(order_id="entry-order", ts=now_ms, pnl=0)]],
        failure,
    )
    batches: List[List[Dict[str, Any]]] = []
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="lookup failed") as captured:
        await fetcher.fetch(
            since_ms=now_ms - 1_000,
            until_ms=now_ms,
            detail_cache={},
            on_batch=batches.append,
        )

    assert captured.value.__cause__ is failure
    assert "error_type=RuntimeError" in str(captured.value)
    assert secret not in str(captured.value)
    assert batches == []


@pytest.mark.asyncio
async def test_gateio_rate_limited_working_order_lookup_fails_closed():
    api = _WorkingOrderGateioAPI([], [[]], RateLimitExceeded("TOO_MANY_REQUESTS"))
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="lookup failed"):
        await fetcher._fetch_orders_for_pnl(
            {"close-order"},
            {"close-order"},
            {"close-order": {"BTC/USDT:USDT"}},
        )


@pytest.mark.asyncio
async def test_gateio_working_order_proof_requires_one_known_symbol():
    api = _WorkingOrderGateioAPI([], [[], []], _gateio_working_order("close-order"))
    fetcher = GateioFetcher(api, trade_limit=100)

    for symbols in ({"BTC/USDT:USDT", "ETH/USDT:USDT"}, {""}, set()):
        api._orders_batches = [[]]
        with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="empty page"):
            await fetcher._fetch_orders_for_pnl(
                {"close-order"}, {"close-order"}, {"close-order": symbols}
            )

    assert api.lookup_calls == []


@pytest.mark.asyncio
async def test_gateio_one_unproven_order_fails_closed_despite_working_peer():
    def lookup(order_id, symbol):
        if order_id == "resting-order":
            return _gateio_working_order("resting-order")
        return fem.OrderNotFound("ORDER_NOT_FOUND")

    api = _WorkingOrderGateioAPI([], [[]], lookup)
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable) as captured:
        await fetcher._fetch_orders_for_pnl(
            {"resting-order", "lost-order"},
            {"resting-order", "lost-order"},
            {
                "resting-order": {"BTC/USDT:USDT"},
                "lost-order": {"BTC/USDT:USDT"},
            },
        )

    assert "left 1 reducing order(s)" in str(captured.value)
    assert "lost-order" in str(captured.value)
    assert "resting-order" not in str(captured.value)


@pytest.mark.asyncio
async def test_gateio_too_many_missing_reducing_orders_skip_lookups_and_fail_closed():
    count = fem.GATEIO_MAX_WORKING_ORDER_LOOKUPS + 1
    order_ids = {f"close-{index}" for index in range(count)}
    api = _WorkingOrderGateioAPI(
        [],
        [[]],
        lambda order_id, symbol: _gateio_working_order(order_id),
    )
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="empty page") as captured:
        await fetcher._fetch_orders_for_pnl(
            order_ids,
            order_ids,
            {order_id: {"BTC/USDT:USDT"} for order_id in order_ids},
        )

    assert api.lookup_calls == []
    assert f"left {count} reducing order(s)" in str(captured.value)


@pytest.mark.asyncio
async def test_gateio_finished_order_pnl_uses_whole_order_fill_quantity():
    now_ms = 1_700_000_000_000
    later_close = _make_gateio_trade(
        trade_id="close-2",
        order_id="close-order",
        ts=now_ms - 100,
        side="sell",
        amount=1.0,
        price=111.0,
        close_size=1.0,
    )
    first_close = _gateio_partial_close_trades(now_ms)[1]
    finished = _gateio_finished_close_order("close-order", "30", size="-3", left="0")
    fetcher = GateioFetcher(None)

    later_only = fetcher._merge_trades_with_orders([later_close], {"close-order": finished}, {})
    first_only = fetcher._merge_trades_with_orders([first_close], {"close-order": finished}, {})
    both = fetcher._merge_trades_with_orders(
        [first_close, later_close], {"close-order": finished}, {}
    )

    assert later_only[0]["pnl"] == pytest.approx(10.0)
    assert first_only[0]["pnl"] == pytest.approx(20.0)
    assert {event["id"]: event["pnl"] for event in both} == pytest.approx(
        {"close-1": 20.0, "close-2": 10.0}
    )
    for event in later_only + first_only + both:
        assert event["pnl_status"] == "complete"
        assert event["pnl_source"] == "authoritative"


@pytest.mark.parametrize(
    ("size", "left", "expected"),
    [
        ("-3", "-1", 2.0),
        ("3", "1", 2.0),
        ("-3", "0", 3.0),
        ("3", "0", 3.0),
        ("-3", "1", None),
        ("3", "-1", None),
        ("-3", "-3", None),
        ("0", "0", None),
        ("0", "1", None),
    ],
)
def test_gateio_order_filled_qty_rejects_contradictory_size_and_left(size, left, expected):
    filled = fem._gateio_order_filled_qty({"size": size, "left": left})

    if expected is None:
        assert filled is None
    else:
        assert filled == pytest.approx(expected)


def test_gateio_opposite_sign_left_falls_back_to_window_allocation():
    trade = _make_gateio_trade(
        trade_id="close-1",
        order_id="close-order",
        ts=1_700_000_000_000,
        side="sell",
        amount=2.0,
        close_size=2.0,
    )
    finished = _gateio_finished_close_order("close-order", "30", size="-3", left="1")

    events = GateioFetcher(None)._merge_trades_with_orders([trade], {"close-order": finished}, {})

    assert events[0]["pnl"] == pytest.approx(30.0)


def test_gateio_inconsistent_order_fill_quantity_never_over_allocates_pnl():
    trades = [
        _make_gateio_trade(
            trade_id=f"close-{index}",
            order_id="close-order",
            ts=1_700_000_000_000 + index,
            side="sell",
            amount=1.0,
            close_size=1.0,
        )
        for index in range(2)
    ]
    finished = _gateio_finished_close_order("close-order", "30", size="-1", left="0")

    events = GateioFetcher(None)._merge_trades_with_orders(trades, {"close-order": finished}, {})

    assert sum(event["pnl"] for event in events) == pytest.approx(30.0)


@pytest.mark.asyncio
async def test_gateio_working_partial_close_upgrades_after_order_finishes(tmp_path: Path):
    now_ms = 1_700_000_000_000
    first_trades = _gateio_partial_close_trades(now_ms)
    later_close = _make_gateio_trade(
        trade_id="close-2",
        order_id="close-order",
        ts=now_ms - 100,
        side="sell",
        amount=1.0,
        price=111.0,
        close_size=1.0,
    )
    entry_order = _make_gateio_order(order_id="entry-order", ts=now_ms, pnl=0)
    finished = _gateio_finished_close_order("close-order", "30", size="-3", left="0")
    api = _WorkingOrderGateioAPI(
        [first_trades, first_trades + [later_close]],
        [[entry_order], [entry_order, finished]],
        _gateio_working_order("close-order"),
    )
    manager = FillEventsManager(
        exchange="gateio",
        user="gateio_working_close",
        fetcher=GateioFetcher(api, trade_limit=100),
        cache_path=tmp_path / "fills",
    )

    await manager.refresh(start_ms=now_ms - 1_000, end_ms=now_ms)

    first = {event.id: event for event in manager.get_events()}
    assert set(first) == {"entry-1", "close-1"}
    assert first["close-1"].pnl_source != fem.PNL_SOURCE_AUTHORITATIVE
    assert [event.id for event in manager.pending_pnl_events(first.values())] + [
        event.id for event in manager.synthetic_pnl_events(first.values())
    ] == ["close-1"]
    assert api.lookup_calls == [("close-order", "BTC/USDT:USDT")]

    await manager.refresh(start_ms=now_ms - 1_000, end_ms=now_ms)

    second = {event.id: event for event in manager.get_events()}
    assert set(second) == {"entry-1", "close-1", "close-2"}
    for event_id, pnl in (("close-1", 20.0), ("close-2", 10.0)):
        assert second[event_id].pnl == pytest.approx(pnl)
        assert second[event_id].pnl_status == "complete"
        assert second[event_id].pnl_source == fem.PNL_SOURCE_AUTHORITATIVE
        assert not second[event_id].pnl_pending
    assert manager.pending_pnl_events(second.values()) == []
    assert manager.synthetic_pnl_events(second.values()) == []
    assert api.lookup_calls == [("close-order", "BTC/USDT:USDT")]


class _RawGateioTradesAPI:
    """Return my_trades_timerange rows unchanged.

    ``_FakeGateioAPI`` rewrites CCXT-like trades and can hide Gate.io's signed
    ``size`` / ``close_size`` strings.
    """

    def __init__(
        self,
        raw_batches: List[List[Dict[str, Any]]],
        orders_batches: List[List[Dict[str, Any]]],
    ) -> None:
        self._raw_batches = list(raw_batches)
        self._orders_batches = list(orders_batches)

    async def private_futures_get_settle_my_trades_timerange(
        self, params: Dict[str, Any] = None
    ):
        if not self._raw_batches:
            return []
        return self._raw_batches.pop(0)

    async def fetch_closed_orders(self, params: Dict[str, Any] = None):
        if not self._orders_batches:
            return []
        return self._orders_batches.pop(0)


def _gateio_raw_close_row(
    *,
    size: str,
    close_size: str,
    trade_id: str = "trade-close",
    order_id: str = "close-order",
    create_time: float = 1_700_000_000.0,
) -> Dict[str, Any]:
    """Raw Gate.io my_trades_timerange row. No ``is_reduce_only`` field."""
    return {
        "trade_id": trade_id,
        "order_id": order_id,
        "create_time": create_time,
        "contract": "BTC_USDT",
        "size": size,
        "close_size": close_size,
        "price": "50000",
        "fee": "0.01",
        "text": "",
        "role": "taker",
    }


@pytest.mark.parametrize(
    ("size", "close_size", "order_id"),
    [
        ("-1", "-1", "close-long"),
        ("1", "1", "close-short"),
    ],
)
@pytest.mark.asyncio
async def test_gateio_raw_signed_close_size_missing_order_is_unavailable(
    size, close_size, order_id
):
    now_ms = 1_700_000_000_000
    raw = _gateio_raw_close_row(
        size=size,
        close_size=close_size,
        order_id=order_id,
        create_time=now_ms / 1000,
    )
    assert "is_reduce_only" not in raw
    api = _RawGateioTradesAPI([[raw]], [[]])
    fetcher = GateioFetcher(api, trade_limit=100)

    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="empty page") as captured:
        await fetcher.fetch(since_ms=now_ms - 1_000, until_ms=now_ms, detail_cache={})

    assert captured.value.surface == "fills"
    assert order_id in str(captured.value)


@pytest.mark.parametrize(
    ("size", "close_size", "position_side"),
    [
        ("-1", "-1", "long"),
        ("1", "1", "short"),
    ],
)
def test_gateio_raw_signed_close_size_missing_order_is_pending(
    size, close_size, position_side
):
    raw = _gateio_raw_close_row(size=size, close_size=close_size)
    assert "is_reduce_only" not in raw
    fetcher = GateioFetcher(None)
    trade = fetcher._normalize_raw_trade(raw)
    events = fetcher._merge_trades_with_orders([trade], {}, {})

    assert len(events) == 1
    _assert_gateio_pending(events[0])
    assert events[0]["position_side"] == position_side
    assert events[0]["qty"] == pytest.approx(1.0)
    assert events[0]["side"] == ("sell" if position_side == "long" else "buy")


@pytest.mark.parametrize(
    ("size", "close_size", "position_side", "pnl", "expected_pnl"),
    [
        ("-1", "-1", "long", "0", 0.0),
        ("1", "1", "short", "0", 0.0),
        ("-1", "-1", "long", "12.5", 12.5),
        ("1", "1", "short", "4.5", 4.5),
    ],
)
def test_gateio_raw_signed_close_size_explicit_pnl_stays_authoritative(
    size, close_size, position_side, pnl, expected_pnl
):
    raw = _gateio_raw_close_row(size=size, close_size=close_size)
    assert "is_reduce_only" not in raw
    # Leave the finished order unmarked. reduce-only would hide a close_size sign bug.
    order = _gateio_order_with_raw_pnl("close-order", pnl, reduce_only=False)
    fetcher = GateioFetcher(None)
    trade = fetcher._normalize_raw_trade(raw)
    events = fetcher._merge_trades_with_orders([trade], {"close-order": order}, {})

    assert len(events) == 1
    event = events[0]
    assert event["position_side"] == position_side
    assert event["pnl"] == pytest.approx(expected_pnl)
    assert event["pnl_status"] == "complete"
    assert event["pnl_source"] == "authoritative"
    if expected_pnl == 0.0:
        _assert_gateio_authoritative_zero(event)


# ---------------------------------------------------------------------------
# compute_psize_pprice tests
# ---------------------------------------------------------------------------


def test_compute_psize_pprice_long_entries():
    """Test psize/pprice for consecutive long entries."""
    events = [
        {
            "id": "1",
            "timestamp": 1000,
            "symbol": "BTC",
            "side": "buy",
            "qty": 1.0,
            "price": 100.0,
            "position_side": "long",
        },
        {
            "id": "2",
            "timestamp": 2000,
            "symbol": "BTC",
            "side": "buy",
            "qty": 1.0,
            "price": 110.0,
            "position_side": "long",
        },
    ]
    ensure_qty_signage(events)
    compute_psize_pprice(events)

    assert events[0]["psize"] == 1.0
    assert events[0]["pprice"] == 100.0
    assert events[1]["psize"] == 2.0
    assert events[1]["pprice"] == 105.0  # VWAP: (1*100 + 1*110) / 2


def test_compute_psize_pprice_partial_close():
    """Test psize/pprice when partially closing a long position."""
    events = [
        {
            "id": "1",
            "timestamp": 1000,
            "symbol": "BTC",
            "side": "buy",
            "qty": 2.0,
            "price": 100.0,
            "position_side": "long",
        },
        {
            "id": "2",
            "timestamp": 2000,
            "symbol": "BTC",
            "side": "sell",
            "qty": 1.0,  # ensure_qty_signage will make this -1.0
            "price": 120.0,
            "position_side": "long",
        },
    ]
    ensure_qty_signage(events)
    compute_psize_pprice(events)

    assert events[0]["psize"] == 2.0
    assert events[0]["pprice"] == 100.0
    assert events[1]["psize"] == 1.0
    assert events[1]["pprice"] == 100.0  # VWAP unchanged on reduce


def test_compute_psize_pprice_full_close():
    """Test psize/pprice resets when position fully closes."""
    events = [
        {
            "id": "1",
            "timestamp": 1000,
            "symbol": "BTC",
            "side": "buy",
            "qty": 1.0,
            "price": 100.0,
            "position_side": "long",
        },
        {
            "id": "2",
            "timestamp": 2000,
            "symbol": "BTC",
            "side": "sell",
            "qty": 1.0,
            "price": 120.0,
            "position_side": "long",
        },
    ]
    ensure_qty_signage(events)
    compute_psize_pprice(events)

    assert events[0]["psize"] == 1.0
    assert events[0]["pprice"] == 100.0
    assert events[1]["psize"] == 0.0
    assert events[1]["pprice"] == 0.0


def test_compute_psize_pprice_short_entries():
    """Test psize/pprice for consecutive short entries."""
    events = [
        {
            "id": "1",
            "timestamp": 1000,
            "symbol": "ETH",
            "side": "sell",
            "qty": 2.0,
            "price": 200.0,
            "position_side": "short",
        },
        {
            "id": "2",
            "timestamp": 2000,
            "symbol": "ETH",
            "side": "sell",
            "qty": 2.0,
            "price": 220.0,
            "position_side": "short",
        },
    ]
    ensure_qty_signage(events)
    compute_psize_pprice(events)

    assert events[0]["psize"] == 2.0
    assert events[0]["pprice"] == 200.0
    assert events[1]["psize"] == 4.0
    assert events[1]["pprice"] == 210.0  # VWAP: (2*200 + 2*220) / 4


def test_compute_psize_pprice_short_partial_close():
    """Test psize/pprice when partially closing a short position."""
    events = [
        {
            "id": "1",
            "timestamp": 1000,
            "symbol": "ETH",
            "side": "sell",
            "qty": 4.0,
            "price": 200.0,
            "position_side": "short",
        },
        {
            "id": "2",
            "timestamp": 2000,
            "symbol": "ETH",
            "side": "buy",
            "qty": 2.0,  # buy reduces short
            "price": 180.0,
            "position_side": "short",
        },
    ]
    ensure_qty_signage(events)
    compute_psize_pprice(events)

    assert events[0]["psize"] == 4.0
    assert events[0]["pprice"] == 200.0
    assert events[1]["psize"] == 2.0
    assert events[1]["pprice"] == 200.0  # VWAP unchanged on reduce


def test_compute_psize_pprice_multiple_symbols():
    """Test psize/pprice handles multiple symbols independently."""
    events = [
        {
            "id": "1",
            "timestamp": 1000,
            "symbol": "BTC",
            "side": "buy",
            "qty": 1.0,
            "price": 100.0,
            "position_side": "long",
        },
        {
            "id": "2",
            "timestamp": 2000,
            "symbol": "ETH",
            "side": "buy",
            "qty": 10.0,
            "price": 50.0,
            "position_side": "long",
        },
        {
            "id": "3",
            "timestamp": 3000,
            "symbol": "BTC",
            "side": "buy",
            "qty": 1.0,
            "price": 120.0,
            "position_side": "long",
        },
    ]
    ensure_qty_signage(events)
    compute_psize_pprice(events)

    assert events[0]["psize"] == 1.0  # BTC
    assert events[0]["pprice"] == 100.0
    assert events[1]["psize"] == 10.0  # ETH
    assert events[1]["pprice"] == 50.0
    assert events[2]["psize"] == 2.0  # BTC again
    assert events[2]["pprice"] == 110.0  # VWAP: (1*100 + 1*120) / 2


def test_compute_psize_pprice_reopen_after_close():
    """Test psize/pprice when closing and reopening a position."""
    events = [
        {
            "id": "1",
            "timestamp": 1000,
            "symbol": "BTC",
            "side": "buy",
            "qty": 1.0,
            "price": 100.0,
            "position_side": "long",
        },
        {
            "id": "2",
            "timestamp": 2000,
            "symbol": "BTC",
            "side": "sell",
            "qty": 1.0,
            "price": 120.0,
            "position_side": "long",
        },
        {
            "id": "3",
            "timestamp": 3000,
            "symbol": "BTC",
            "side": "buy",
            "qty": 2.0,
            "price": 90.0,
            "position_side": "long",
        },
    ]
    ensure_qty_signage(events)
    compute_psize_pprice(events)

    assert events[0]["psize"] == 1.0
    assert events[0]["pprice"] == 100.0
    assert events[1]["psize"] == 0.0
    assert events[1]["pprice"] == 0.0
    assert events[2]["psize"] == 2.0
    assert events[2]["pprice"] == 90.0  # Fresh position, new pprice


def test_compute_psize_pprice_empty_events():
    """Test compute_psize_pprice handles empty list."""
    events: List[Dict[str, object]] = []
    result = compute_psize_pprice(events)
    assert result == {}


def test_compute_psize_pprice_initial_state():
    """Test compute_psize_pprice with initial position state."""
    events = [
        {
            "id": "1",
            "timestamp": 1000,
            "symbol": "BTC",
            "side": "buy",
            "qty": 1.0,
            "price": 120.0,
            "position_side": "long",
        },
    ]
    ensure_qty_signage(events)
    initial = {("BTC", "long"): (2.0, 100.0)}  # Starting with 2 BTC at $100
    result = compute_psize_pprice(events, initial)

    assert events[0]["psize"] == 3.0  # 2 + 1
    # VWAP: (2*100 + 1*120) / 3 = 320/3 ≈ 106.67
    assert abs(events[0]["pprice"] - 106.66666666666667) < 0.01
    assert result[("BTC", "long")] == (3.0, events[0]["pprice"])


@pytest.mark.parametrize("position_side", [None, "", "unknown", "both"])
def test_fill_reconstruction_requires_an_attributed_position_side(position_side):
    trade = {"id": "fill", "symbol": "BTC", "side": "buy", "qty": 1.0, "price": 100.0}
    if position_side is not None:
        trade["position_side"] = position_side

    for reconstruct in (compute_psize_pprice, fem.compute_realized_pnls_from_trades):
        with pytest.raises(fem.FillEventDataError, match="fill position_side"):
            reconstruct([trade])

    assert "psize" not in trade


def test_fill_event_preserves_explicit_legacy_pside():
    event = FillEvent.from_dict(
        {
            "id": "fill",
            "timestamp": 1_500,
            "symbol": "BTC/USDC:USDC",
            "side": "sell",
            "qty": 1.0,
            "price": 100.0,
            "pnl": 0.0,
            "pb_order_type": "unknown",
            "pside": "SHORT",
            "client_order_id": "",
        }
    )

    assert event.position_side == "short"


@pytest.mark.asyncio
@pytest.mark.parametrize("position_side", [None, "unknown"], ids=["missing", "unknown"])
async def test_fill_refresh_preserves_position_side_contract_error(tmp_path, position_side):
    fill = {
        "id": "fill",
        "timestamp": 1_500,
        "symbol": "BTC/USDC:USDC",
        "side": "sell",
        "qty": 1.0,
        "price": 100.0,
        "pnl": 1.0,
        "pb_order_type": "unknown",
        "client_order_id": "",
    }
    if position_side is not None:
        fill["position_side"] = position_side
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=_StaticFetcher([fill]), cache_path=tmp_path
    )

    with pytest.raises(fem.FillEventDataError, match="fill position_side"):
        await manager.refresh(start_ms=1_000, end_ms=2_000)

    assert manager.cache.load() == []
    assert manager.cache.load_metadata()["last_refresh_ms"] == 0


@pytest.mark.asyncio
async def test_binance_income_only_record_preserves_unattributed_pnl(tmp_path):
    fetcher = BinanceFetcher(api=object(), symbol_resolver=lambda symbol: symbol)
    income = fetcher._normalize_income(
        {"tradeId": "income", "time": 1_500, "symbol": "BTC/USDT:USDT", "income": "5"}
    )
    manager = FillEventsManager(
        exchange="binance", user="test", fetcher=_StaticFetcher([income]), cache_path=tmp_path
    )

    await manager.refresh(start_ms=1_000, end_ms=2_000)

    [event] = manager.cache.load()
    assert event.position_side == "unknown"
    assert event.psize == 0.0
    assert event.pprice == 0.0
    assert event.pnl == 5.0


def test_hyperliquid_raw_start_position_overrides_wrong_reconstructed_psize():
    events = [
        {
            "id": "hl-close",
            "timestamp": 1779396722362,
            "symbol": "HYPE/USDC:USDC",
            "side": "sell",
            "qty": 496.4,
            "price": 56.663393493150686,
            "pnl": -548.82307,
            "position_side": "long",
            "raw": [
                {
                    "source": "fetch_my_trades",
                    "data": {
                        "id": "5",
                        "side": "sell",
                        "amount": 12.45,
                        "price": 56.64,
                        "pnl": -13.8,
                        "info": {
                            "tid": "5",
                            "side": "sell",
                            "sz": "12.45",
                            "px": "56.64",
                            "closedPnl": "-13.8",
                            "startPosition": "12.45",
                            "dir": "Close Long",
                        },
                    },
                },
                {
                    "source": "fetch_my_trades",
                    "data": {
                        "id": "1",
                        "side": "sell",
                        "amount": 119.0,
                        "price": 56.66,
                        "pnl": -131.5,
                        "info": {
                            "tid": "1",
                            "side": "sell",
                            "sz": "119",
                            "px": "56.66",
                            "closedPnl": "-131.5",
                            "startPosition": "496.4",
                            "dir": "Close Long",
                        },
                    },
                },
            ],
        }
    ]
    ensure_qty_signage(events)
    compute_psize_pprice(
        events,
        {("HYPE/USDC:USDC", "long"): (739.53, 56.79734)},
    )

    assert events[0]["psize"] == pytest.approx(243.13)

    apply_hyperliquid_raw_psize_overrides(events)

    assert events[0]["psize"] == 0.0
    assert events[0]["pprice"] == 0.0


def _provenance_test_fill() -> Dict[str, object]:
    return {
        "id": "fill-provenance-1",
        "timestamp": 1_700_000_000_000,
        "datetime": "",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "qty": 0.1,
        "price": 10_000.0,
        "pnl": 0.0,
        "fee_paid": -0.01,
        "pb_order_type": "entry_trailing_normal_long",
        "position_side": "long",
        "client_order_id": "cid-provenance",
    }


def test_fill_event_provenance_round_trips_defensively():
    payload = _provenance_test_fill()
    payload["provenance"] = {
        "schema_version": 1,
        "attribution": "first_ingested_by_runtime",
        "runtime": {"run_id": "run-1"},
    }
    event = FillEvent.from_dict(payload)
    serialized = event.to_dict()
    serialized["provenance"]["runtime"]["run_id"] = "mutated"
    assert event.provenance["runtime"]["run_id"] == "run-1"
    assert FillEvent.from_dict(event.to_dict()).provenance == event.provenance


@pytest.mark.asyncio
async def test_new_fill_records_first_ingesting_runtime(tmp_path: Path):
    runtime = {"schema_version": 1, "run_id": "run-current"}
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="user",
        fetcher=_StaticFetcher([_provenance_test_fill()]),
        cache_path=tmp_path,
        runtime_identity=runtime,
    )

    await manager.refresh()

    event = manager.get_events()[0]
    assert event.provenance["schema_version"] == 1
    assert event.provenance["attribution"] == "first_ingested_by_runtime"
    assert event.provenance["runtime"] == runtime
    assert event.provenance["first_ingested_at_ms"] >= event.timestamp
    assert FillEventCache(tmp_path).load()[0].provenance == event.provenance


@pytest.mark.asyncio
async def test_refresh_does_not_reattribute_legacy_cached_fill(tmp_path: Path):
    cached = FillEvent.from_dict(_provenance_test_fill())
    FillEventCache(tmp_path).save([cached])
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="user",
        fetcher=_StaticFetcher([_provenance_test_fill()]),
        cache_path=tmp_path,
        runtime_identity={"schema_version": 1, "run_id": "run-later"},
    )

    await manager.ensure_loaded()
    assert manager.get_events()[0].provenance == {}
    await manager.refresh()

    assert manager.get_events()[0].provenance == {}
    assert FillEventCache(tmp_path).load()[0].provenance == {}
    data_files = [path for path in tmp_path.glob("*.json") if path.name != "metadata.json"]
    persisted = json.loads(data_files[0].read_text())
    assert "provenance" not in persisted[0]


def _hyperliquid_same_millisecond_events() -> List[Dict[str, object]]:
    """Hyperliquid cohort sharing a millisecond, cached in reverse order."""

    def _fill(trade_id: str, side: str, qty: float, price: float, start: str, direction: str):
        event = {
            "id": trade_id,
            "symbol": "HYPE/USDC:USDC",
            "position_side": "long",
            "timestamp": 1_785_241_167_526,
            "side": side,
            "qty": qty,
            "price": price,
            "pnl": -0.343558 if side == "sell" else 0.0,
            "fees": {"currency": "USDC", "cost": 0.0},
            "raw": [
                {
                    "source": "fetch_my_trades",
                    "data": {
                        "id": trade_id,
                        "symbol": "HYPE/USDC:USDC",
                        "timestamp": 1_785_241_167_526,
                        "side": side,
                        "amount": qty,
                        "price": price,
                        "fee": {"currency": "USDC", "cost": 0.0},
                        "info": {
                            "tid": trade_id,
                            "side": side,
                            "sz": str(qty),
                            "px": str(price),
                            "startPosition": start,
                            "dir": direction,
                        },
                    },
                }
            ],
        }
        if side == "sell":
            event["raw"][0]["data"]["pnl"] = event["pnl"]
        return event

    return [
        _fill("1109260071634171", "buy", 2.04, 54.439, "653.02", "Open Long"),
        _fill("952357507764053", "sell", 0.19, 54.438, "653.21", "Close Long"),
    ]


def test_order_same_timestamp_fills_follows_hyperliquid_position_chain():
    events = _hyperliquid_same_millisecond_events()

    order_same_timestamp_fills(events)

    assert [ev["id"] for ev in events] == [
        "952357507764053",
        "1109260071634171",
    ]

    ensure_qty_signage(events)
    compute_psize_pprice(events, {("HYPE/USDC:USDC", "long"): (653.21, 56.2462)})

    assert events[-1]["psize"] == pytest.approx(655.06)


def test_order_same_timestamp_fills_accepts_tiny_head_at_large_position_size():
    first = deepcopy(_hyperliquid_same_millisecond_events()[0])
    first["id"] = "tiny-head"
    first["qty"] = 0.0005
    first["raw"][0]["data"]["id"] = "tiny-head"
    first["raw"][0]["data"]["amount"] = 0.0005
    first["raw"][0]["data"]["info"].update(
        {
            "tid": "tiny-head",
            "sz": "0.0005",
            "startPosition": "1000000",
        }
    )
    second = deepcopy(first)
    second["id"] = "large-successor"
    second["qty"] = 1.0
    second["raw"][0]["data"]["id"] = "large-successor"
    second["raw"][0]["data"]["amount"] = 1.0
    second["raw"][0]["data"]["info"].update(
        {
            "tid": "large-successor",
            "sz": "1.0",
            "startPosition": "1000000.0005",
        }
    )
    events = [second, first]

    order_same_timestamp_fills(events)

    assert [event["id"] for event in events] == ["tiny-head", "large-successor"]


def test_order_same_timestamp_fills_distinguishes_small_consecutive_links():
    first = deepcopy(_hyperliquid_same_millisecond_events()[0])
    first["id"] = "first-small-add"
    first["qty"] = 0.0004
    first["raw"][0]["data"]["id"] = "first-small-add"
    first["raw"][0]["data"]["amount"] = 0.0004
    first["raw"][0]["data"]["info"].update(
        {
            "tid": "first-small-add",
            "sz": "0.0004",
            "startPosition": "1000000",
        }
    )
    second = deepcopy(first)
    second["id"] = "second-small-add"
    second["raw"][0]["data"]["id"] = "second-small-add"
    second["raw"][0]["data"]["info"].update(
        {
            "tid": "second-small-add",
            "startPosition": "1000000.0004",
        }
    )
    events = [second, first]

    order_same_timestamp_fills(events)

    assert [event["id"] for event in events] == [
        "first-small-add",
        "second-small-add",
    ]


@pytest.mark.parametrize("covered_start", [0, 1])
def test_hyperliquid_raw_basis_propagates_through_reordered_cohort(covered_start):
    events = _hyperliquid_same_millisecond_events()

    ensure_qty_signage(events)
    order_same_timestamp_fills(events)
    compute_psize_pprice(events)
    apply_hyperliquid_raw_psize_overrides(events, flat_replay_start_ms=covered_start)

    expected_pprice = ((653.02 * 56.2462) + (2.04 * 54.439)) / 655.06
    assert events[-1]["id"] == "1109260071634171"
    assert events[-1]["psize"] == pytest.approx(655.06)
    assert events[-1]["pprice"] == pytest.approx(expected_pprice)


def test_hyperliquid_raw_basis_ignores_normalized_zero_when_close_pnl_is_absent():
    add, close = _hyperliquid_same_millisecond_events()
    close["raw"][0]["data"].pop("pnl")
    close["raw"][0]["data"]["info"].pop("closedPnl", None)
    close["pnl"] = 0.0
    events = [close, add]

    ensure_qty_signage(events)
    compute_psize_pprice(
        events,
        {("HYPE/USDC:USDC", "long"): (653.21, 56.2462)},
    )
    expected_pprices = [event["pprice"] for event in events]

    apply_hyperliquid_raw_psize_overrides(events)

    assert [event["pprice"] for event in events] == pytest.approx(expected_pprices)


def test_hyperliquid_raw_basis_accepts_explicit_zero_close_pnl():
    add, close = _hyperliquid_same_millisecond_events()
    close["raw"][0]["data"]["pnl"] = 0.0
    close["pnl"] = 0.0
    events = [close, add]

    ensure_qty_signage(events)
    compute_psize_pprice(
        events,
        {("HYPE/USDC:USDC", "long"): (653.21, 60.0)},
    )
    apply_hyperliquid_raw_psize_overrides(events)

    expected_pprice = ((653.02 * close["price"]) + (2.04 * add["price"])) / 655.06
    assert events[0]["pprice"] == pytest.approx(close["price"])
    assert events[1]["pprice"] == pytest.approx(expected_pprice)


def test_hyperliquid_raw_basis_does_not_propagate_across_timestamps():
    add, close = _hyperliquid_same_millisecond_events()
    # A missing close-and-reopen round trip can return to the same size with a
    # different basis, so size continuity alone is insufficient across time.
    add["timestamp"] = close["timestamp"] + 1
    events = [close, add]

    ensure_qty_signage(events)
    compute_psize_pprice(events)
    apply_hyperliquid_raw_psize_overrides(events)

    expected_stale_pprice = ((653.02 * 56.2462) + (2.04 * 54.439)) / 655.06
    assert events[-1]["psize"] == pytest.approx(655.06)
    assert events[-1]["pprice"] == pytest.approx(54.439)
    assert events[-1]["pprice"] != pytest.approx(expected_stale_pprice)


def _hyperliquid_raw_opening_fill(fill_id, timestamp, before, qty, price):
    return HyperliquidFetcher._normalize_trade({
        "id": fill_id, "symbol": "TEST/USDC:USDC", "timestamp": timestamp,
        "side": "buy", "amount": qty, "price": price,
        "info": {"startPosition": str(before), "dir": "Open Long"},
    })


@pytest.mark.parametrize(
    "replay_start,defect,expected_basis",
    [(2_000, None, 112.0), (2_001, None, 104.0)]
    + [(2_000, defect, 104.0) for defect in (
        "partial", "missing_start", "negative_qty", "invalid_price", "size_mismatch",
        "near_zero", "native_size_mismatch",
    )],
)
def test_hyperliquid_covered_raw_flat_basis(replay_start, defect, expected_basis):
    old = _hyperliquid_raw_opening_fill("old", 1_000, 0, 10, 100)
    opening = _hyperliquid_raw_opening_fill("opening", 2_000, 0, 2, 100)
    add = _hyperliquid_raw_opening_fill("add", 3_000, 2, 3, 120)
    raw = opening["raw"][0]["data"]
    if defect == "partial":
        opening["raw"].append({"data": {}})
    elif defect == "missing_start":
        raw["info"]["startPosition"] = None
    elif defect == "negative_qty":
        raw["amount"] = -2
    elif defect == "invalid_price":
        raw["info"]["px"] = "nan"
    elif defect == "size_mismatch":
        raw["amount"] = 4
    elif defect == "near_zero":
        raw["info"]["startPosition"] = "0.0000000000001"
    elif defect == "native_size_mismatch":
        add["raw"][0]["data"]["info"]["startPosition"] = "2.000000000000001"
    events = [old, opening, add]
    compute_psize_pprice(events)
    apply_hyperliquid_raw_psize_overrides(events, flat_replay_start_ms=replay_start)
    assert add["pprice"] == pytest.approx(expected_basis)


@pytest.mark.parametrize("side,sign", [("buy", 1), ("sell", -1)])
def test_hyperliquid_covered_flip_open_leg_starts_new_basis(side, sign):
    def trade(fill_id, timestamp, before, qty, price):
        return HyperliquidFetcher._normalize_trade_components({
            "id": fill_id, "timestamp": timestamp, "symbol": "TEST/USDC:USDC",
            "side": side, "amount": qty, "price": price,
            "info": {"startPosition": str(before), "closedPnl": "0"},
        })

    events = [
        *trade("old", 1_000, 0, 10, 100),
        *trade("flip", 2_000, -sign, 3, 100),
        *trade("add", 3_000, sign * 2, 3, 120),
    ]
    ensure_qty_signage(events)
    order_same_timestamp_fills(events)
    compute_psize_pprice(events)
    apply_hyperliquid_raw_psize_overrides(events, flat_replay_start_ms=2_000)
    assert [event["id"] for event in events] == ["old", "flip:close", "flip:open", "add"]
    assert events[-1]["pprice"] == 112


def test_hyperliquid_covered_basis_stops_at_unproven_chain():
    old = _hyperliquid_raw_opening_fill("old", 1_000, 0, 10, 100)
    opening = _hyperliquid_raw_opening_fill("opening", 2_000, 0, 2, 100)
    boundary = _hyperliquid_raw_opening_fill("second-open", 2_000, 0, 3, 105)
    add = _hyperliquid_raw_opening_fill("add", 4_000, 3, 3, 120)
    events = [old, opening, boundary, add]
    ensure_qty_signage(events)
    compute_psize_pprice(events)
    expected = add["pprice"]
    apply_hyperliquid_raw_psize_overrides(events, flat_replay_start_ms=2_000)
    assert add["pprice"] == expected


def _hyperliquid_position_fill(fill_id, timestamp, before, delta, price, closed_pnl="0"):
    """Normalized Hyperliquid perpetual execution from signed native sizes."""
    return HyperliquidFetcher._normalize_trade_components({
        "id": fill_id, "symbol": "TEST/USDC:USDC", "timestamp": timestamp,
        "side": "buy" if float(delta) > 0 else "sell", "amount": abs(float(delta)),
        "price": price,
        "info": {"startPosition": str(before), "closedPnl": closed_pnl},
    })


def _replay_hyperliquid_fills(events, flat_replay_start_ms):
    """Annotate like the manager; return the generic best-effort pprices."""
    ensure_qty_signage(events)
    order_same_timestamp_fills(events)
    compute_psize_pprice(events)
    fallback = [event["pprice"] for event in events]
    apply_hyperliquid_raw_psize_overrides(events, flat_replay_start_ms=flat_replay_start_ms)
    return fallback


@pytest.mark.parametrize("sign", [1, -1])
def test_hyperliquid_covered_partial_close_carries_flat_basis_to_later_add(sign):
    fill = _hyperliquid_position_fill
    events = [
        # Older unrecovered history leaves the generic replay drifted.
        *fill("old", 1_000, 0, sign * 10, 100),
        *fill("open", 2_000, 0, sign * 2, 100),
        *fill("add", 3_000, sign * 2, sign * 3, 120),
        *fill("close", 4_000, sign * 5, -sign * 2, 130, str(sign * 2 * (130 - 112))),
        *fill("add-after-close", 5_000, sign * 3, sign * 4, 105),
    ]

    fallback = _replay_hyperliquid_fills(events, 2_000)

    assert [event["psize"] for event in events[1:]] == [2, 5, 3, 7]
    assert [event["pprice"] for event in events[1:]] == pytest.approx([100, 112, 112, 108])
    assert fallback[-1] != pytest.approx(108)


@pytest.mark.parametrize(
    "closed_pnl,expected_basis",
    [
        # Rounded report of the exact weighted entry: keep the exact carried basis.
        ("18.857143", 704 / 7),
        # Contradicts the carried basis: the exchange's closedPnl is authoritative.
        ("16.0", 102.0),
    ],
)
def test_hyperliquid_partial_close_reconciles_carried_basis_with_closed_pnl(
    closed_pnl, expected_basis
):
    fill = _hyperliquid_position_fill
    events = [
        *fill("open", 2_000, 0, 3, 100),
        *fill("add", 3_000, 3, 4, 101),
        *fill("close", 4_000, 7, -2, 110, closed_pnl),
        *fill("add-after-close", 5_000, 5, 5, 104),
    ]

    _replay_hyperliquid_fills(events, 2_000)

    assert events[2]["psize"] == 5
    assert events[2]["pprice"] == expected_basis
    assert events[3]["pprice"] == pytest.approx((5 * expected_basis + 5 * 104) / 10)


@pytest.mark.parametrize("closed_pnl", ["0.1", "0.10", "0.100000"])
def test_hyperliquid_closed_pnl_tolerance_ignores_decimal_spelling(closed_pnl):
    fill = _hyperliquid_position_fill
    events = [
        *fill("open", 2_000, 0, 0.02, 100),
        # closedPnl implies entry 95, contradicting the carried basis of 100.
        *fill("close", 3_000, 0.02, -0.01, 105, closed_pnl),
        *fill("add", 4_000, 0.01, 0.01, 115),
    ]

    _replay_hyperliquid_fills(events, 2_000)

    assert [event["psize"] for event in events] == [0.02, 0.01, 0.02]
    assert [event["pprice"] for event in events] == pytest.approx([100, 95, 105])


def test_hyperliquid_partial_close_keeps_exact_native_remainder():
    fill = _hyperliquid_position_fill
    events = [
        *fill("old", 1_000, 0, 5, 1),
        *fill("close", 2_000, "1000000.1", -1_000_000, 0.12, "20000.000000"),
        *fill("add", 3_000, "0.1", 0.1, 0.12),
    ]

    _replay_hyperliquid_fills(events, 2_000)

    assert [event["psize"] for event in events[1:]] == [0.1, 0.2]
    assert [event["pprice"] for event in events[1:]] == pytest.approx([0.10, 0.11])


@pytest.mark.parametrize("form", ["same_timestamp", "aggregated"])
def test_hyperliquid_native_remainder_orders_large_reduction_chain(form):
    fill = _hyperliquid_position_fill
    large = fill("large-close", 2_000, "1000000.1", -1_000_000, 0.12, "20000")[0]
    small = fill("small-close", 2_000, "0.1", -0.05, 0.12, "0.001")[0]
    if form == "same_timestamp":
        closes = [small, large]  # cached out of chain order
    else:
        closes = [dict(large)]
        closes[0].update(
            id="close", source_ids=["large-close", "small-close"], qty=1_000_000.05,
            raw=[*small["raw"], *large["raw"]],
        )
    add = fill("add", 3_000, "0.05", 0.05, 0.12)[0]
    events = [*fill("old", 1_000, 0, 5, 1), *closes, add]

    _replay_hyperliquid_fills(events, 2_000)

    last_close = small if form == "same_timestamp" else closes[0]
    assert [event["id"] for event in events][1:-1] == [close["id"] for close in (
        [large, small] if form == "same_timestamp" else closes
    )]
    assert last_close["psize"] == 0.05
    assert last_close["pprice"] == pytest.approx(0.10)
    assert add["psize"] == 0.1
    assert add["pprice"] == pytest.approx(0.11)


def test_hyperliquid_native_sz_takes_precedence_over_rounded_ccxt_amount():
    fill = _hyperliquid_position_fill
    large = fill(
        "large-close", 2_000, "10000000000.100001", -10_000_000_000.000002, 0.12, "200000000"
    )[0]
    # CCXT's float amount rounds the native execution size.
    large["raw"][0]["data"]["info"]["sz"] = "10000000000.000001"
    small = fill("small-close", 2_000, "0.1", -0.05, 0.12, "0.001")[0]
    add = fill("add", 3_000, "0.05", 0.05, 0.12)[0]
    events = [*fill("old", 1_000, 0, 5, 1), small, large, add]

    _replay_hyperliquid_fills(events, 2_000)

    assert [event["id"] for event in events] == ["old", "large-close", "small-close", "add"]
    assert [large["psize"], small["psize"], add["psize"]] == [0.1, 0.05, 0.1]
    assert add["pprice"] == pytest.approx(0.11)


def test_hyperliquid_multi_component_close_uses_common_closed_pnl_interval():
    fill = _hyperliquid_position_fill
    # One large component implies 0.01000049 within 1e-8; four small ones imply
    # 0.010000 within 1e-6. Only the common interval contains the true entry.
    components = [fill("large", 2_000, 1_000, -100, 0.012, "0.199951")[0]]
    for index in range(4):
        start = 900 - index
        components.append(fill(f"small-{index}", 2_000, start, -1, 0.012, "0.002")[0])
    close = dict(components[0])
    close.update(
        id="close", source_ids=[event["id"] for event in components], qty=104,
        raw=[item for event in components for item in event["raw"]],
    )
    add = fill("add", 3_000, 896, 4, 0.012)[0]
    events = [*fill("old", 1_000, 0, 50, 0.02), close, add]

    fallback = _replay_hyperliquid_fills(events, 2_000)

    low = 0.01000049 - 1e-8 - 0.01000049e-9
    assert close["psize"] == 896
    assert close["pprice"] == pytest.approx(low, rel=1e-12, abs=0.0)
    assert add["pprice"] == pytest.approx((896 * low + 4 * 0.012) / 900, rel=1e-12, abs=0.0)
    assert add["pprice"] != pytest.approx(fallback[-1])


@pytest.mark.parametrize("sign", [1, -1])
def test_hyperliquid_covered_partial_close_proves_basis_from_closed_pnl_mid_position(sign):
    fill = _hyperliquid_position_fill
    events = [
        # The cache begins mid-position: no flat opening is available.
        *fill("old", 1_000, 0, sign * 4, 90),
        *fill("close", 2_000, sign * 10, -sign * 4, 120, str(sign * 4 * (120 - 105))),
        *fill("add", 3_000, sign * 6, sign * 3, 99),
    ]

    fallback = _replay_hyperliquid_fills(events, 2_000)

    assert [event["psize"] for event in events[1:]] == [6, 9]
    assert [event["pprice"] for event in events[1:]] == pytest.approx([105, 103])
    assert fallback[-1] == pytest.approx(99)


def _hyperliquid_reduction(timestamp, before, qty, price, closed_pnl=None):
    fill = _hyperliquid_raw_opening_fill("close", timestamp, before, qty, price)
    fill.update(side="sell", qty=-qty)
    data = fill["raw"][0]["data"]
    data["side"] = "sell"
    if closed_pnl is not None:
        data["info"]["closedPnl"] = closed_pnl
    return fill


@pytest.mark.parametrize("second_pnl", ["1", "101", "102", "0", None, "ccxt_conflict"])
def test_hyperliquid_contradictory_reduction_cannot_carry_basis(second_pnl):
    buy = _hyperliquid_raw_opening_fill
    close = _hyperliquid_reduction(3, 6, 1, 101, "2")  # Implies 99, carried is 100.
    other = _hyperliquid_reduction(3, 5, 1, 101, second_pnl)
    if second_pnl == "ccxt_conflict":
        data = other["raw"][0]["data"]
        data["info"]["closedPnl"] = "2"
        data["pnl"] = 3
    close["raw"].extend(other["raw"])
    close["qty"] = -2
    add = buy("add", 4, 4, 2, 115)
    events = [buy("residue", 1, 0, 10, 89), buy("open", 2, 0, 6, 100), close, add]
    compute_psize_pprice(events)
    fallback = add["pprice"]
    apply_hyperliquid_raw_psize_overrides(events, flat_replay_start_ms=2)
    assert add["psize"] == 6
    assert add["pprice"] == fallback


@pytest.mark.parametrize("price,keep", [(100, True), (101, False)])
def test_hyperliquid_zero_pnl_confirms_only_carried_breakeven(price, keep):
    buy = _hyperliquid_raw_opening_fill
    close = _hyperliquid_reduction(3, 6, 2, price, "0")
    add = buy("add", 4, 4, 2, 115)
    events = [buy("residue", 1, 0, 10, 89), buy("open", 2, 0, 6, 100), close, add]
    compute_psize_pprice(events)
    fallback = add["pprice"]
    apply_hyperliquid_raw_psize_overrides(events, flat_replay_start_ms=2)
    assert add["pprice"] == (105 if keep else fallback)


@pytest.mark.parametrize("empty", [None, ""])
def test_hyperliquid_empty_native_pnl_uses_reported_ccxt_pnl(empty):
    close = _hyperliquid_reduction(2, 6, 2, 101)
    trade = close["raw"][0]["data"]
    trade["info"]["closedPnl"] = empty
    trade["pnl"] = 4
    add = _hyperliquid_raw_opening_fill("add", 2, 4, 4, 105)
    later = _hyperliquid_raw_opening_fill("later", 3, 8, 2, 109)
    fallback = _replay_hyperliquid_fills([close, add, later], 2)
    assert (close["psize"], close["pprice"]) == (4, 99)
    assert add["pprice"] == 102
    assert later["pprice"] == fallback[-1]
    flip = _hyperliquid_flip_trade("sell", 2)
    flip["info"]["closedPnl"] = empty
    flip["pnl"] = 4
    assert [leg["pnl"] for leg in HyperliquidFetcher._normalize_trade_components(flip)] == [4, 0]


def test_hyperliquid_tiny_proven_partial_close_keeps_basis():
    close = _hyperliquid_reduction(2, "1.000000000001", 1, 105, "5")
    apply_hyperliquid_raw_psize_overrides([close], flat_replay_start_ms=2)
    assert (close["psize"], close["pprice"]) == (1e-12, 100)


def test_hyperliquid_legacy_aggregate_restores_flip_after_reconciliation():
    flip = _hyperliquid_flip_trade("sell", 2)
    reduction = deepcopy(flip)
    reduction["id"] = reduction["info"]["tid"] = "100"
    reduction["info"]["startPosition"] = "5"
    aggregate = {
        "id": "100+101", "source_ids": ["100", "101"], "timestamp": flip["timestamp"],
        "symbol": flip["symbol"], "side": "sell", "position_side": "long",
        "qty": -6, "price": 100, "pnl": 10, "fees": {"currency": "USDC", "cost": 0.34},
        "raw": [{"source": "fetch_my_trades", "data": trade} for trade in (reduction, flip)],
    }
    restored = fem._expand_hyperliquid_coalesced_events([aggregate])
    assert [row["id"] for row in restored] == ["100", "101:close", "101:open"]
    assert [row["pnl"] for row in restored] == [5, 5, 0]
    assert [row["position_side"] for row in restored] == ["long", "long", "short"]


def test_hyperliquid_same_millisecond_flip_orders_both_sides():
    trade = _hyperliquid_flip_trade("buy", -2)
    close, opening = HyperliquidFetcher._normalize_trade_components(trade)
    ts = trade["timestamp"]
    add = _hyperliquid_raw_opening_fill("add", ts, 1, 2, 115)
    add["symbol"] = trade["symbol"]
    later = deepcopy(add)
    later.update(id="later", timestamp=ts + 1)
    later["raw"][0]["data"]["info"]["startPosition"] = "3"
    [preceding] = _hyperliquid_position_fill("cover-short", ts, -3, 1, 100, "2")
    preceding["symbol"] = trade["symbol"]
    events = [add, close, opening, preceding, later]
    ensure_qty_signage(events)
    order_same_timestamp_fills(events)
    compute_psize_pprice(events)
    apply_hyperliquid_raw_psize_overrides(events, flat_replay_start_ms=ts)
    assert [ev["id"] for ev in events if ev["position_side"] == "short"] == [
        "cover-short", "101:close"
    ]
    assert [ev["id"] for ev in events if ev["position_side"] == "long"] == [
        "101:open", "add", "later"
    ]
    assert (preceding["psize"], preceding["pprice"]) == (2, 102)
    assert (close["psize"], close["pprice"]) == (0, 0)
    assert (opening["psize"], opening["pprice"]) == (1, 100)
    assert (add["psize"], add["pprice"]) == (3, 110)
    assert (later["psize"], later["pprice"]) == (5, 112)


@pytest.mark.parametrize("second_close_pnl", ["-10", "0", None])
def test_hyperliquid_consecutive_partial_closes_keep_proven_basis(second_close_pnl):
    fill = _hyperliquid_position_fill
    price = 100 if second_close_pnl == "0" else 90
    second_close = fill("close-2", 4_000, 4, -1, price, second_close_pnl or "-10")
    if second_close_pnl is None:
        # A proven carried basis does not need closedPnl evidence.
        del second_close[0]["raw"][0]["data"]["info"]["closedPnl"]
    events = [
        *fill("old", 1_000, 0, 10, 80),
        *fill("open", 2_000, 0, 6, 100),
        *fill("close-1", 3_000, 6, -2, 110, "20"),
        *second_close,
        *fill("add", 5_000, 3, 2, 106),
    ]

    _replay_hyperliquid_fills(events, 2_000)

    assert [event["psize"] for event in events[1:]] == [6, 4, 3, 5]
    assert [event["pprice"] for event in events[1:]] == pytest.approx([100, 100, 100, 102.4])


def test_hyperliquid_full_close_resets_before_new_flat_opening():
    fill = _hyperliquid_position_fill
    events = [
        *fill("old", 1_000, 0, 10, 100),
        *fill("open", 2_000, 0, 2, 100),
        *fill("add", 3_000, 2, 3, 120),
        *fill("close", 4_000, 5, -5, 130, "90"),
        *fill("reopen", 5_000, 0, 3, 90),
        *fill("add-after-reopen", 6_000, 3, 2, 100),
    ]

    _replay_hyperliquid_fills(events, 2_000)

    assert [event["psize"] for event in events[1:]] == [2, 5, 0, 3, 5]
    assert [event["pprice"] for event in events[1:]] == pytest.approx([100, 112, 0, 90, 94])


@pytest.mark.parametrize(
    "defect",
    [
        "gap_before_close", "native_size_mismatch", "add_size_discontinuity",
        "ambiguous_cohort", "partial_raw", "mixed_component", "qty_mismatch",
        "stale_after_full_close",
    ],
)
def test_hyperliquid_partial_close_does_not_carry_unproven_basis(defect):
    fill = _hyperliquid_position_fill
    opening = fill("open", 2_000, 0, 2, 100)
    add = fill("add", 3_000, 2, 3, 120)
    close = fill("close", 4_000, 5, -2, 130, "36")
    after_before, after_ts = 3, 5_000
    flat_replay_start_ms = 2_000
    extra = []
    raw = close[0]["raw"]
    if defect == "gap_before_close":
        # An unresolved gap ends after the close: only the add is covered.
        flat_replay_start_ms = 4_500
    elif defect == "native_size_mismatch":
        raw[0]["data"]["info"]["startPosition"] = "5.000000000000001"
    elif defect == "add_size_discontinuity":
        after_before = "3.000000000000001"
    elif defect == "ambiguous_cohort":
        extra = fill("other-close", 4_000, 5, -1, 130, "18")
    elif defect == "partial_raw":
        raw.append({"data": {}})
    elif defect == "mixed_component":
        mixed = fill("mixed-add", 4_000, 3, 1, 125)[0]["raw"][0]
        raw.append(mixed)
        after_before = 4
    elif defect == "qty_mismatch":
        close[0]["qty"] = 2.5
    elif defect == "stale_after_full_close":
        close = fill("close", 4_000, 5, -5, 130, "90")
        after_before = 5
    after_close = fill("add-after-close", after_ts, after_before, 4, 105)
    events = [*fill("old", 1_000, 0, 10, 100), *opening, *add, *close, *extra, *after_close]

    fallback = _replay_hyperliquid_fills(events, flat_replay_start_ms)

    assert after_close[0]["pprice"] == pytest.approx(fallback[-1])
    assert after_close[0]["pprice"] != pytest.approx(108)


@pytest.mark.parametrize(
    "closed_pnl", [None, "0", "0.0", "1300", "nan", "contradicts_ccxt_pnl"]
)
def test_hyperliquid_partial_close_without_reliable_closed_pnl_proves_no_basis(closed_pnl):
    fill = _hyperliquid_position_fill
    close = fill("close", 2_000, 10, -4, 120, "60")
    info = close[0]["raw"][0]["data"]["info"]
    if closed_pnl is None:
        del info["closedPnl"]
    elif closed_pnl == "contradicts_ccxt_pnl":
        close[0]["raw"][0]["data"]["pnl"] = 61.0
    else:
        # "1300" implies a non-positive entry price.
        info["closedPnl"] = closed_pnl
    add = fill("add", 3_000, 6, 3, 99)
    events = [*fill("old", 1_000, 0, 4, 90), *close, *add]

    fallback = _replay_hyperliquid_fills(events, 2_000)

    assert add[0]["psize"] == 9
    assert add[0]["pprice"] == pytest.approx(fallback[-1]) == pytest.approx(99)


@pytest.mark.asyncio
async def test_hyperliquid_legacy_cached_flip_repair_then_partial_close_and_add(tmp_path):
    day_ms = 86_400_000
    flip_ms = 2 * day_ms

    def trade(fill_id, timestamp, start, side, size, price, closed_pnl, direction):
        return {
            "id": fill_id, "symbol": "SOL/USDC:USDC", "timestamp": timestamp,
            "side": side, "amount": float(size), "price": price,
            "fee": {"currency": "USDC", "cost": 0.0},
            "info": {
                "coin": "SOL", "tid": fill_id, "time": timestamp,
                "side": "A" if side == "sell" else "B", "startPosition": start,
                "sz": size, "px": str(price), "closedPnl": closed_pnl, "dir": direction,
                "feeToken": "USDC", "fee": "0.0",
            },
        }

    flip = trade("201", flip_ms, "88.0", "sell", "438.58", 145.0, "91.5112", "Long > Short")
    # Legacy cache represented the whole flip as one short opening.
    legacy = dict(HyperliquidFetcher._normalize_trade_components(flip)[1])
    legacy.update(
        id="201", source_ids=["201"], qty=-438.58, pnl=91.5112, fees=flip["fee"],
        raw=[{"source": "fetch_my_trades", "data": flip}], pb_order_type="unknown",
    )
    rows = [
        # Uncovered older history leaves the generic short replay drifted.
        HyperliquidFetcher._normalize_trade(
            trade("200", day_ms, "0.0", "sell", "20.0", 160.0, "0.0", "Open Short")
        ),
        legacy,
        HyperliquidFetcher._normalize_trade(
            trade("202", flip_ms + 1_000, "-350.58", "buy", "100.58", 140.0, "502.9", "Close Short")
        ),
        HyperliquidFetcher._normalize_trade(
            trade("203", flip_ms + 2_000, "-250.0", "sell", "50.0", 150.0, "0.0", "Open Short")
        ),
    ]
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(row) for row in rows])
    cache.mark_covered_start(flip_ms)
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=_StaticFetcher([]), cache_path=tmp_path
    )

    await manager.ensure_loaded()

    events = manager.get_events()
    assert [event.id for event in events] == ["200", "201:close", "201:open", "202", "203"]
    assert [event.position_side for event in events[1:]] == ["long", "short", "short", "short"]
    assert [abs(event.psize) for event in events[1:]] == pytest.approx([0, 350.58, 250, 300])
    assert [event.pprice for event in events[1:]] == pytest.approx(
        [0, 145, 145, (250 * 145 + 50 * 150) / 300]
    )
    assert FillEventCache(tmp_path).load()[-1].pprice == pytest.approx(events[-1].pprice)


@pytest.mark.asyncio
@pytest.mark.parametrize("coverage_change", ["bootstrap", "widen", "repair_gap", "duplicate_gap"])
async def test_hyperliquid_refresh_replays_with_new_coverage(tmp_path, coverage_change):
    day_ms = 86_400_000
    opening_ms = 2 * day_ms
    add_ms = 3 * day_ms

    old = _hyperliquid_raw_opening_fill("old", day_ms, 0, 10.0, 100.0)
    opening = _hyperliquid_raw_opening_fill("opening", opening_ms, 0, 2.0, 100.0)
    add = _hyperliquid_raw_opening_fill("add", add_ms, 2.0, 3.0, 120.0)
    repairing_gap = coverage_change in {"repair_gap", "duplicate_gap"}
    cache = FillEventCache(tmp_path)
    cached = [old, opening, add] if repairing_gap else [old, add]
    cache.save([FillEvent.from_dict(fill) for fill in cached])
    if coverage_change == "widen":
        cache.mark_covered_start(opening_ms + 1)
    if repairing_gap:
        cache.mark_covered_start(opening_ms)
        cache.add_known_gap(opening_ms, opening_ms + 1, reason=GAP_REASON_FETCH_FAILED)

    fetcher = _StaticFetcher([])
    manager = FillEventsManager(
        exchange="hyperliquid", user="default", fetcher=fetcher, cache_path=tmp_path,
    )
    await manager.ensure_loaded()
    assert manager.get_events()[-1].pprice != pytest.approx(112.0)

    await manager.refresh()
    assert (await manager.refresh()).replay_reused
    fetcher.calls.clear()
    if coverage_change != "repair_gap":
        fetcher.events = [opening]

    if repairing_gap:
        work = await manager.refresh(
            start_ms=opening_ms, end_ms=opening_ms + 1, mark_refreshed=False,
        )
        assert not work.replay_reused
        assert work.duplicate_rows == int(coverage_change == "duplicate_gap")
        assert fetcher.calls == [(opening_ms, opening_ms + 1)]
        assert manager.cache.get_known_gaps() == []
    else:
        await manager.refresh_for_lookback(opening_ms)
        assert fetcher.calls == [(opening_ms, None)]
    assert manager.cache.get_covered_start_ms() == opening_ms
    assert manager.get_events()[-1].pprice == pytest.approx(112.0)
    assert FillEventCache(tmp_path).load()[-1].pprice == pytest.approx(112.0)

    restarted = FillEventsManager(
        exchange="hyperliquid", user="default", fetcher=_StaticFetcher([]), cache_path=tmp_path,
    )
    await restarted.ensure_loaded()
    assert restarted.get_events()[-1].pprice == pytest.approx(112.0)


@pytest.mark.asyncio
async def test_hyperliquid_partial_gap_repair_only_proves_structurally_traversed_suffix(tmp_path):
    day = 86_400_000
    opening_ms = 2 * day
    rows = [
        _hyperliquid_raw_opening_fill("old", day, 0, 10, 100),
        _hyperliquid_raw_opening_fill("opening", opening_ms, 0, 2, 100),
        _hyperliquid_raw_opening_fill("add", 3 * day, 2, 3, 120),
    ]
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(fill) for fill in rows])
    cache.mark_covered_start(day)
    cache.add_known_gap(day, opening_ms + 100, reason=GAP_REASON_FETCH_FAILED)
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=_StaticFetcher([]), cache_path=tmp_path,
    )
    await manager.ensure_loaded()
    checkpoint = manager.cache.load_metadata()["last_refresh_ms"]
    retry = dict(start_ms=opening_ms, end_ms=opening_ms + 100, mark_refreshed=False)
    await manager.refresh(**retry, degraded_pnl_aux_range=(day, opening_ms))
    assert manager.get_events()[-1].pprice == 104
    assert manager.cache.get_known_gaps()[0]["end_ts"] == opening_ms + 100

    await manager.refresh(**retry)
    assert manager.get_events()[-1].pprice == 112
    assert manager.cache.load()[-1].pprice == 112
    assert manager.cache.load_metadata()["last_refresh_ms"] == checkpoint
    assert manager.cache.get_known_gaps()[0]["end_ts"] == opening_ms
    assert manager.get_coverage_status(start_ms=opening_ms)["ready"]
    assert not manager.get_coverage_status(start_ms=day)["ready"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_phase", ["annotation", "day_publication", "coverage_write"])
async def test_failed_lookback_retains_saved_fills_without_proving_coverage(
    tmp_path, monkeypatch, failure_phase
):
    cached = _hyperliquid_raw_opening_fill("old", 1_000, 0, 10.0, 100.0)
    opening = _hyperliquid_raw_opening_fill("opening", 2_000, 0, 2.0, 100.0)
    add = _hyperliquid_raw_opening_fill("add", 3_000, 2.0, 3.0, 120.0)
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(fill) for fill in (cached, add)])
    fetcher = _StaticFetcher([])
    manager = FillEventsManager(
        exchange="hyperliquid", user="default", fetcher=fetcher, cache_path=tmp_path,
    )
    await manager.ensure_loaded()
    await manager.refresh()
    assert (await manager.refresh()).replay_reused
    fetcher.events = [opening]
    replace_file = fem.os.replace

    def fail_coverage_write(src, dst):
        if dst == manager.cache.metadata_path and json.loads(src.read_text()).get("covered_start_ms"):
            raise OSError("coverage write failed")
        return replace_file(src, dst)

    def fail_annotation(_payload):
        raise OSError("annotation failed")

    with monkeypatch.context() as patch:
        if failure_phase == "annotation":
            patch.setattr(fem, "compute_psize_pprice", fail_annotation)
        elif failure_phase == "day_publication":
            def fail_annotated_days(src, dst):
                if dst != manager.cache.metadata_path:
                    if any(row.get("pprice") == 112.0 for row in json.loads(src.read_text())):
                        raise OSError("day publication failed")
                return replace_file(src, dst)

            patch.setattr(fem.os, "replace", fail_annotated_days)
        else:
            patch.setattr(fem.os, "replace", fail_coverage_write)
        with pytest.raises(OSError, match="(annotation|day publication|coverage write) failed"):
            await manager.refresh_for_lookback(2_000)

    assert [fill.id for fill in FillEventCache(tmp_path).load()] == ["old", "opening", "add"]
    assert [fill.id for fill in manager.get_events()] == ["old", "add"]
    assert manager.cache.get_covered_start_ms() == 0
    assert FillEventCache(tmp_path).get_covered_start_ms() == 0
    assert not manager.get_coverage_status(start_ms=2_000)["ready"]
    assert manager.get_events()[-1].pprice != pytest.approx(112.0)
    assert manager._empty_refresh_proof is None

    fetcher.events.clear()
    await manager.refresh_latest()
    assert [fill.id for fill in manager.get_events()] == ["old", "opening", "add"]
    assert manager.get_events()[-1].pprice == pytest.approx(104.0)
    cold = FillEventsManager(
        exchange="hyperliquid", user="default", fetcher=_StaticFetcher([]), cache_path=tmp_path,
    )
    await cold.ensure_loaded()
    assert cold.get_events() == manager.get_events()
    await manager.refresh_for_lookback(2_000)
    assert manager.get_coverage_status(start_ms=2_000)["ready"]
    assert manager.get_events()[-1].pprice == pytest.approx(112.0)


def test_hyperliquid_raw_flat_basis_coverage_starts_after_unresolved_gap():
    manager = FillEventsManager.__new__(FillEventsManager)
    manager.exchange = "hyperliquid"
    manager.cache = types.SimpleNamespace(
        load_metadata=lambda: {
            "covered_start_ms": 1_000,
            "known_gaps": [
                {"start_ts": 1_200, "end_ts": 1_500, "reason": GAP_REASON_FETCH_FAILED},
                {"start_ts": 2_100, "end_ts": 2_300, "reason": fem.GAP_REASON_CONFIRMED},
            ],
        }
    )

    assert manager._hyperliquid_flat_replay_start_ms() == 1_500
    assert manager._hyperliquid_flat_replay_start_ms(repaired_range=(1_300, 1_500)) == 1_300
    assert manager._hyperliquid_flat_replay_start_ms(repaired_range=(1_200, 1_400)) == 1_500


def test_expand_hyperliquid_coalesced_event_restores_component_boundaries():
    buy_1, sell_1 = _hyperliquid_same_millisecond_events()
    buy_1["id"] = "buy-1"
    buy_1["raw"][0]["data"]["id"] = "buy-1"
    buy_1["raw"][0]["data"]["info"]["tid"] = "buy-1"
    buy_1["qty"] = 1.0
    buy_1["raw"][0]["data"]["amount"] = 1.0
    buy_1["raw"][0]["data"]["info"]["sz"] = "1.0"
    buy_1["raw"][0]["data"]["info"]["startPosition"] = "0.0"
    buy_2 = deepcopy(buy_1)
    buy_2["id"] = "buy-2"
    buy_2["price"] = 102.0
    buy_2["raw"][0]["data"]["id"] = "buy-2"
    buy_2["raw"][0]["data"]["price"] = 102.0
    buy_2["raw"][0]["data"]["info"]["tid"] = "buy-2"
    buy_2["raw"][0]["data"]["info"]["px"] = "102.0"
    sell_1["id"] = "sell-1"
    sell_1["qty"] = 1.0
    sell_1["price"] = 101.0
    sell_1["raw"][0]["data"]["id"] = "sell-1"
    sell_1["raw"][0]["data"]["amount"] = 1.0
    sell_1["raw"][0]["data"]["price"] = 101.0
    sell_1["raw"][0]["data"]["info"].update(
        {
            "tid": "sell-1",
            "sz": "1.0",
            "px": "101.0",
            "startPosition": "1.0",
        }
    )
    coalesced = fem._coalesce_events([buy_1, buy_2, sell_1])

    expanded = fem._expand_hyperliquid_coalesced_events(coalesced)

    assert [event["id"] for event in expanded] == ["buy-1", "buy-2", "sell-1"]
    assert all(len(event["raw"]) == 1 for event in expanded)


@pytest.mark.parametrize(
    "mismatch",
    [
        "component_ids",
        "component_fee_nan",
        "component_fee_invalid",
        "component_fee_missing",
        "source_ids",
        "signed_qty",
        "pnl",
        "fees",
        "malformed_component",
        "component_price",
        "component_position_chain",
        "component_symbol",
        "component_timestamp",
        "price_notional",
    ],
)
def test_expand_hyperliquid_coalesced_event_rejects_unreconciled_aggregate(
    mismatch,
):
    first = deepcopy(_hyperliquid_same_millisecond_events()[0])
    first["id"] = "buy-1"
    first["qty"] = 1.0
    first["raw"][0]["data"]["id"] = "buy-1"
    first["raw"][0]["data"]["amount"] = 1.0
    first["raw"][0]["data"]["info"].update(
        {
            "tid": "buy-1",
            "sz": "1.0",
            "startPosition": "0.0",
        }
    )
    second = deepcopy(first)
    second["id"] = "buy-2"
    second["raw"][0]["data"]["id"] = "buy-2"
    second["raw"][0]["data"]["info"].update(
        {
            "tid": "buy-2",
            "startPosition": "1.0",
        }
    )
    aggregate = fem._coalesce_events([first, second])[0]
    if mismatch == "component_ids":
        aggregate["id"] = "aggregate"
    elif mismatch == "source_ids":
        aggregate["source_ids"] = ["buy-1", "buy-2", "buy-3"]
    elif mismatch == "signed_qty":
        aggregate["qty"] = 3.0
    elif mismatch == "pnl":
        aggregate["pnl"] = 1.0
    elif mismatch == "fees":
        aggregate["fee_paid"] = -1.0
    elif mismatch.startswith("component_fee_"):
        value = {"component_fee_nan": "nan", "component_fee_invalid": "bad", "component_fee_missing": None}[mismatch]
        aggregate["raw"][0]["data"]["fee"]["cost"] = value
        # Match the old permissive sum exactly: one unknown fee was omitted.
        aggregate["fee_paid"] /= 2
        mismatch = "accounting"
    elif mismatch == "malformed_component":
        aggregate["raw"][0]["data"]["amount"] = "invalid"
    elif mismatch == "component_price":
        aggregate["raw"][0]["data"]["price"] = "NaN"
        mismatch = "malformed_component"
    elif mismatch == "component_position_chain":
        aggregate["raw"][0]["data"]["info"]["startPosition"] = "NaN"
        mismatch = "malformed_component"
    elif mismatch == "component_symbol":
        aggregate["raw"][0]["data"]["symbol"] = "BTC/USDC:USDC"
    elif mismatch == "component_timestamp":
        aggregate["raw"][0]["data"]["timestamp"] += 1
    elif mismatch == "price_notional":
        aggregate["raw"][0]["data"]["price"] = 60.0
        aggregate["raw"][0]["data"]["info"]["px"] = "60.0"

    with pytest.raises(FillEventCacheContractError, match=mismatch) as exc_info:
        fem._expand_hyperliquid_coalesced_events([aggregate])
    if mismatch == "malformed_component":
        assert isinstance(exc_info.value.__cause__, ValueError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cached_component_ids",
    [set(), {"1"}, {"1", "3"}],
    ids=["no-components", "one-component", "multiple-components"],
)
async def test_unreconciled_hyperliquid_aggregate_is_quarantined_before_refresh(
    tmp_path: Path,
    cached_component_ids: set[str],
):
    def _component(event_id: str, start_position: float) -> Dict[str, object]:
        event = deepcopy(_hyperliquid_same_millisecond_events()[0])
        event["id"] = event_id
        event["qty"] = 1.0
        event["pb_order_type"] = "unknown"
        event["client_order_id"] = ""
        event["raw"][0]["data"]["id"] = event_id
        event["raw"][0]["data"]["amount"] = 1.0
        event["raw"][0]["data"]["info"].update(
            {
                "tid": event_id,
                "sz": "1.0",
                "startPosition": str(start_position),
            }
        )
        return event

    components = [
        _component("1", 0.0),
        _component("2", 1.0),
        _component("3", 2.0),
    ]
    aggregate = fem._coalesce_events(components)[0]
    aggregate["raw"] = [
        raw
        for raw in aggregate["raw"]
        if str(raw["data"]["id"]) in cached_component_ids
    ]
    cache_path = tmp_path / (
        f"unreconciled_hyperliquid_aggregate_{len(cached_component_ids)}"
    )
    FillEventCache(cache_path).save([FillEvent.from_dict(aggregate)])
    manager = FillEventsManager(
        exchange="hyperliquid",
        user="default",
        fetcher=_StaticFetcher(components),
        cache_path=cache_path,
    )

    with pytest.raises(FillEventCacheContractError, match="quarantine and rebuild"):
        await manager.ensure_loaded()

    quarantine_path = manager.quarantine_cache_for_rebuild(
        reason="unreconciled_hyperliquid_aggregate"
    )
    await manager.refresh(start_ms=components[0]["timestamp"], end_ms=None)

    assert quarantine_path is not None
    assert Path(quarantine_path).exists()
    assert [event.id for event in manager.get_events()] == ["1", "2", "3"]
    assert sum(abs(event.qty) for event in manager.get_events()) == pytest.approx(3.0)


def test_order_same_timestamp_fills_ignores_cohorts_without_chain_evidence():
    events = _hyperliquid_same_millisecond_events()
    for ev in events:
        ev["raw"][0]["data"]["info"].pop("startPosition")
    original = [ev["id"] for ev in events]

    order_same_timestamp_fills(events)

    assert [ev["id"] for ev in events] == original


def test_order_same_timestamp_fills_keeps_distinct_timestamps_untouched():
    events = _hyperliquid_same_millisecond_events()
    events[1]["timestamp"] = events[0]["timestamp"] + 1
    original = [ev["id"] for ev in events]

    order_same_timestamp_fills(events)

    assert [ev["id"] for ev in events] == original


def _hyperliquid_fee_aggregate(currency, costs):
    components = []
    for i, cost in enumerate(costs):
        event = _hyperliquid_same_millisecond_events()[0]
        trade = event["raw"][0]["data"]
        event["id"] = trade["id"] = trade["info"]["tid"] = str(i + 1)
        event["client_order_id"] = ""
        trade["info"]["startPosition"] = str(i * event["qty"])
        event["fees"] = {"currency": currency, "cost": cost}
        trade["fee"] = dict(event["fees"])
        components.append(event)
    aggregate, = fem._coalesce_events(components)
    return aggregate


@pytest.mark.asyncio
@pytest.mark.parametrize("costs,mixed", [
    ((0.0, 0.0), False), ((1.0, -1.0), False), ((1.0, 1.0), False), ((1.0, -1.0), True),
])
async def test_hyperliquid_cached_estimate_requires_resolved_currency_totals(tmp_path, costs, mixed):
    aggregate = _hyperliquid_fee_aggregate("HYPE", costs)
    if mixed:
        # Equal amounts in different currencies cannot cancel each other.
        aggregate["raw"][0]["data"]["fee"]["currency"] = "USDC"
    aggregate.update(
        pnl_contract=fem.PNL_CONTRACT_CURRENT, fee_paid=-0.04,
        fee_source=fem.FEE_SOURCE_FALLBACK_PCT, fee_quality=fem.FEE_QUALITY_FALLBACK,
    )
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=_StaticFetcher([]), cache_path=tmp_path
    )
    manager.cache.save([FillEvent.from_dict(aggregate)])
    if mixed or sum(costs):
        with pytest.raises(FillEventCacheContractError, match="reason=accounting"):
            await manager.ensure_loaded()
        return
    await manager.ensure_loaded()
    assert [ev.id for ev in manager.get_events()] == ["1", "2"]
    if not any(costs):
        assert all(ev.fee_paid == 0.0 for ev in manager.get_events())


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", [False, True])
async def test_hyperliquid_aggregate_reconciles_reported_fees_before_sanity_policy(
    tmp_path, mismatch
):
    aggregate = _hyperliquid_fee_aggregate("USDC", [1.0, 1.0])
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=_StaticFetcher([]), cache_path=tmp_path
    )
    manager._apply_fee_policy(aggregate)
    assert aggregate["fee_quality"] == fem.FEE_QUALITY_SANITY_REPLACED
    if mismatch:
        aggregate["raw"][0]["data"]["fee"]["cost"] = 2.0
    manager.cache.save([FillEvent.from_dict(aggregate)])
    if mismatch:
        with pytest.raises(FillEventCacheContractError, match="reason=fees"):
            await manager.ensure_loaded()
        return
    await manager.ensure_loaded()
    assert [ev.id for ev in manager.get_events()] == ["1", "2"]
    for child in manager.cache.load():
        assert child.fee_quality == fem.FEE_QUALITY_SANITY_REPLACED
        assert child.fee_paid == pytest.approx(-child.fee_notional * manager.fallback_fee_fraction)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_cost", [None, "bad", "NaN", "Infinity"])
async def test_hyperliquid_unknown_component_fee_requires_cache_quarantine(tmp_path, invalid_cost):
    first = deepcopy(_hyperliquid_same_millisecond_events()[0])
    first["id"] = first["raw"][0]["data"]["id"] = "first"
    first["raw"][0]["data"]["info"]["tid"] = "first"
    second = deepcopy(first)
    second["id"] = second["raw"][0]["data"]["id"] = "second"
    second["raw"][0]["data"]["info"]["tid"] = "second"
    first["client_order_id"] = second["client_order_id"] = ""
    aggregate = fem._coalesce_events([first, second])[0]
    aggregate["raw"][0]["data"]["fee"]["cost"] = invalid_cost
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(aggregate)])
    manager = FillEventsManager(exchange="hyperliquid", user="test",
                               fetcher=_StaticFetcher([]), cache_path=tmp_path)
    with pytest.raises(FillEventCacheContractError, match="quarantine and rebuild.*accounting"):
        await manager.ensure_loaded()
    quarantine = manager.quarantine_cache_for_rebuild(reason="unreconciled_hyperliquid_aggregate")
    assert quarantine is not None
    assert Path(quarantine).exists()
    assert FillEventCache(tmp_path).load() == []


@pytest.mark.parametrize("wrapper,expected", [({}, -0.25), ([], -0.25), (None, -0.25), (0, 0.0), ({"currency": "USDC", "cost": 0}, 0.0)])
def test_hyperliquid_empty_fee_wrapper_uses_native_amount_without_replacing_zero(wrapper, expected):
    trade = {"id": "native-fee", "timestamp": 1700000000000,
             "symbol": "BTC/USDC:USDC", "side": "buy", "amount": 1, "price": 1000,
             "fee": wrapper, "info": {"feeToken": "USDC", "fee": "0.25", "dir": "Open Long"}}
    event = HyperliquidFetcher._normalize_trade(trade)
    paid, metadata = fem._normalize_fee_paid_from_payload(event, quote_currency="USDC")
    assert paid == pytest.approx(expected)
    assert metadata["fee_source"] == fem.FEE_SOURCE_REPORTED_QUOTE


@pytest.mark.asyncio
@pytest.mark.parametrize("position_side,entry_side,close_side", [("long", "buy", "sell"), ("short", "sell", "buy")])
@pytest.mark.parametrize("owned", [False, True])
async def test_kucoin_raw_partial_close_is_pending_before_order_enrichment(
    position_side, entry_side, close_side, owned
):
    ts = 1_700_000_000_000
    raw = {
        "id": "partial", "order": "order-partial", "timestamp": ts,
        "symbol": "TON/USDT:USDT", "side": close_side, "amount": 2, "price": 12,
        "fee": {"currency": "USDT", "cost": 0.0024},
        "info": {"positionSide": position_side.upper(), "closeFeePay": "0.0024", "value": "2.4"},
    }

    class API:
        async def fetch_my_trades(self, params):
            return [deepcopy(raw)] if params["startAt"] <= ts <= params["endAt"] else []

        async def fetch_positions_history(self, params):
            return []

        async def fetch_order(self, order_id, symbol):
            return {"clientOrderId": "external"}

    fetcher = KucoinFetcher(API(), now_func=lambda: ts + 60_000)
    detail_cache = {"partial": ("owned", f"close_unstuck_{position_side}")} if owned else {}
    batches = []
    rows = await fetcher.fetch(ts, ts + 60_000, detail_cache, on_batch=batches.extend)
    assert len(rows) == 1
    assert rows == batches
    assert rows[0]["position_side"] == position_side
    assert rows[0]["pnl_status"] == "pending"
    assert rows[0]["pnl_source"] == fem.PNL_SOURCE_PENDING
    # Entry normalization is independent of the order label as well.
    raw["side"] = entry_side
    raw["info"]["closeFeePay"] = "0"
    rows = await fetcher.fetch(ts, ts + 60_000, detail_cache)
    assert rows[0]["pnl_status"] == "complete"


def _write_kucoin_mislabeled_cache(cache_dir, *, position_side="long", with_entry=True):
    ts = 1_700_000_000_000
    side = "buy" if position_side == "long" else "sell"
    close_side = "sell" if position_side == "long" else "buy"
    rows = [
        _kucoin_manager_fill("basis", ts, side=side, qty=10, price=10, position_side=position_side),
        _kucoin_manager_fill("partial-zero", ts + 60_000, side=close_side, qty=2, price=12, position_side=position_side),
        _kucoin_manager_fill("partial-nonzero", ts + 86_400_000, side=close_side, qty=3, price=14, position_side=position_side),
        _kucoin_manager_fill("reconciled", ts + 86_460_000, side=close_side, qty=1, price=13, position_side=position_side),
    ]
    for row in rows:
        row.update(
            pnl_contract=fem.PNL_CONTRACT_CURRENT, pnl_status="complete",
            pnl_source=fem.PNL_SOURCE_AUTHORITATIVE, c_mult=0.1,
            fees={"currency": "USDT", "cost": 0.001}, fee_paid=-0.001,
            raw=[{"source": "fetch_my_trades", "data": {"id": row["id"]}}],
        )
        # Reproduce old caches even when no Passivbot order label was recovered.
        row["pb_order_type"] = ""
    rows[2]["pnl"] = 999.0  # a nonzero batch-local estimate is not authority either
    rows[2]["provenance"] = {"runtime_run_id": "first-ingestion-fixture"}
    rows[3].update(pnl=0.25, pnl_source=fem.PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED)
    if not with_entry:
        rows = rows[1:]
    cache = FillEventCache(cache_dir)
    cache.save([FillEvent.from_dict(row) for row in rows])
    cache.update_metadata_from_events([FillEvent.from_dict(row) for row in rows], mark_refreshed=False)
    metadata = json.loads(cache.metadata_path.read_text())
    metadata.update(coverage_contract="kucoin_execution_pages_v1", last_refresh_ms=ts + 100_000_000, covered_start_ms=ts - 1000, history_scope="all")
    cache.metadata_path.write_text(json.dumps(metadata))
    return rows, metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("position_side", ["long", "short"])
@pytest.mark.parametrize("via_doctor", [False, True])
async def test_kucoin_current_cache_auto_repair_preserves_archive_checkpoint_and_authority(
    tmp_path, caplog, position_side, via_doctor
):
    cache_dir = tmp_path / "fills"
    original, metadata = _write_kucoin_mislabeled_cache(cache_dir, position_side=position_side)
    original_files = {p.name: p.read_bytes() for p in cache_dir.iterdir()}
    manager = FillEventsManager(exchange="kucoin", user="fixture", fetcher=_StaticFetcher([]), cache_path=cache_dir)
    caplog.set_level(logging.INFO, logger=fem.logger.name)
    if via_doctor:
        report = await manager.run_doctor(auto_repair=False)
        assert report["anomaly_events"] == 2
        assert report["anomaly_examples"][0]["reason"] == "trade_pnl_mislabeled_authoritative"
        assert {p.name: p.read_bytes() for p in cache_dir.iterdir()} == original_files
        report = await manager.run_doctor(auto_repair=True)
        assert report["repaired"]
        assert report["legacy_contract"] is False
    else:
        await manager.ensure_loaded()
    by_id = {ev.id: ev for ev in manager._events}
    sign = 1 if position_side == "long" else -1
    assert by_id["partial-zero"].pnl == pytest.approx(sign * 0.4)
    assert by_id["partial-nonzero"].pnl == pytest.approx(sign * 1.2)
    for key in ("partial-zero", "partial-nonzero"):
        assert by_id[key].pnl_source == fem.PNL_SOURCE_SYNTHETIC_EXACT
        assert by_id[key].fee_paid == pytest.approx(-0.001)
    assert by_id["reconciled"].pnl == 0.25
    assert by_id["reconciled"].pnl_source == fem.PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED
    assert by_id["partial-nonzero"].provenance == original[2]["provenance"]
    assert not by_id["partial-zero"].provenance
    for ev, raw in zip(manager._events, original):
        assert ev.raw == raw["raw"]
    backup, = tmp_path.glob("fills.backup.*")
    assert {p.name: p.read_bytes() for p in backup.iterdir()} == original_files
    after_metadata = json.loads((cache_dir / "metadata.json").read_text())
    for field in ("last_refresh_ms", "covered_start_ms", "history_scope"):
        assert after_metadata[field] == metadata[field]
    assert "cache backed up at" in caplog.text
    repaired_rows = [ev.to_dict() for ev in manager._events]
    reloaded = FillEventsManager(exchange="kucoin", user="fixture", fetcher=_StaticFetcher([]), cache_path=cache_dir)
    await reloaded.ensure_loaded()
    assert [ev.to_dict() for ev in reloaded._events] == repaired_rows
    assert len(list(tmp_path.glob("fills.backup.*"))) == 1
    assert (await reloaded.run_doctor())["anomaly_events"] == 0


@pytest.mark.asyncio
async def test_kucoin_auto_repair_incomplete_basis_remains_degraded(tmp_path):
    cache_dir = tmp_path / "fills"
    _write_kucoin_mislabeled_cache(cache_dir, with_entry=False)
    manager = FillEventsManager(exchange="kucoin", user="fixture", fetcher=_StaticFetcher([]), cache_path=cache_dir)
    await manager.ensure_loaded()
    repaired = [ev for ev in manager._events if ev.id != "reconciled"]
    assert all(ev.pnl_source == fem.PNL_SOURCE_SYNTHETIC_DEGRADED for ev in repaired)
    assert all(ev.pnl_synthetic_reason == "incomplete_position_basis" for ev in repaired)
    reloaded = FillEventsManager(exchange="kucoin", user="fixture", fetcher=_StaticFetcher([]), cache_path=cache_dir)
    await reloaded.ensure_loaded()
    assert [ev.to_dict() for ev in reloaded._events] == [ev.to_dict() for ev in manager._events]
    assert len(list(tmp_path.glob("fills.backup.*"))) == 1


@pytest.mark.asyncio
async def test_kucoin_auto_repair_backup_failure_does_not_rewrite_or_load(tmp_path, monkeypatch):
    cache_dir = tmp_path / "fills"
    _write_kucoin_mislabeled_cache(cache_dir)
    original_files = {p.name: p.read_bytes() for p in cache_dir.iterdir()}
    manager = FillEventsManager(exchange="kucoin", user="fixture", fetcher=_StaticFetcher([]), cache_path=cache_dir)

    def fail_backup():
        raise OSError("backup unavailable")

    monkeypatch.setattr(manager, "_backup_cache_for_repair", fail_backup)
    with pytest.raises(OSError, match="backup unavailable"):
        await manager.ensure_loaded()
    assert not manager._loaded
    assert {p.name: p.read_bytes() for p in cache_dir.iterdir()} == original_files


@pytest.mark.asyncio
async def test_kucoin_repaired_history_survives_overlap_and_delayed_cycle_reconciliation(tmp_path):
    cache_dir = tmp_path / "fills"
    original, _ = _write_kucoin_mislabeled_cache(cache_dir)
    # Keep a single open lifecycle with two defective partial closes.
    rows = original[:3]
    cache = FillEventCache(cache_dir)
    cache.save([FillEvent.from_dict(row) for row in rows])
    cache.update_metadata_from_events([FillEvent.from_dict(row) for row in rows], mark_refreshed=False)
    overlap = deepcopy(rows[-1])
    overlap.update(pnl=0, pnl_status="pending", pnl_source=fem.PNL_SOURCE_PENDING)
    manager = FillEventsManager(exchange="kucoin", user="fixture", fetcher=_StaticFetcher([overlap]), cache_path=cache_dir)
    await manager.refresh()
    assert sum(ev.pnl for ev in manager._events) == pytest.approx(1.6)
    final = deepcopy(overlap)
    final.update(id="final", timestamp=overlap["timestamp"] + 60_000, qty=-5, price=11, raw=[{"source": "fetch_my_trades", "data": {"id": "final"}}])
    manager.fetcher = _StaticFetcher([overlap, final])
    await manager.refresh()
    assert sum(ev.pnl for ev in manager._events) == pytest.approx(2.1)
    observation = _kucoin_cycle_observation(
        "cycle", realized_pnl=2.496, open_time=rows[0]["timestamp"], close_time=final["timestamp"]
    )
    manager.fetcher = _StaticFetcher([final], [observation])
    await manager.refresh()
    assert sum(ev.pnl + ev.fee_paid for ev in manager._events) == pytest.approx(2.496)
    assert all(ev.pnl_source == fem.PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED for ev in manager._events[1:])
    expected = [ev.to_dict() for ev in manager._events]
    manager.fetcher = _StaticFetcher([overlap, final])
    await manager.refresh()
    assert [ev.to_dict() for ev in manager._events] == expected
    reloaded = FillEventsManager(exchange="kucoin", user="fixture", fetcher=_StaticFetcher([]), cache_path=cache_dir)
    await reloaded.ensure_loaded()
    assert [ev.to_dict() for ev in reloaded._events] == expected
    assert len(list(tmp_path.glob("fills.backup.*"))) == 1


@pytest.mark.parametrize('field', ['covered_start_ms', 'oldest_event_ts', 'newest_event_ts'])
@pytest.mark.parametrize('value', ['invalid', float('nan'), float('inf'), {'invalid': 1}])
def test_coverage_reports_corrupt_metadata_as_unavailable(tmp_path, field, value):
    # bitunix still honors history_scope=all. A bounded venue would refuse that
    # certificate even after the corrupt bound is repaired.
    manager = FillEventsManager(exchange='bitunix', user='default', fetcher=MagicMock(),
                                cache_path=tmp_path / 'coverage')
    manager._loaded = True
    metadata = manager.cache.load_metadata()
    metadata.update(history_scope='all', **{field: value})
    verdict = manager.get_coverage_status(start_ms=1000, end_ms=2000)
    assert verdict['ready'] is False
    assert verdict['reason'] == 'malformed_cache_metadata'
    # Diagnosis must not rewrite corrupt evidence into apparently valid coverage.
    assert metadata[field] is value
    metadata[field] = 0
    assert manager.get_coverage_status(start_ms=1000, end_ms=2000)['ready'] is True


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['oldest_event_ts', 'newest_event_ts'])
@pytest.mark.parametrize('value', ['invalid', {'invalid': 1}])
async def test_cold_cache_normalization_classifies_invalid_metadata(tmp_path, sample_events, field, value):
    cache_path = tmp_path / 'normalization'
    manager = FillEventsManager(exchange='example', user='default',
                                fetcher=_StaticFetcher(sample_events), cache_path=cache_path,
                                fallback_fee_fraction=0.0)
    await manager.refresh()
    metadata = manager.cache.load_metadata()
    metadata[field] = value
    manager.cache.save_metadata(metadata)
    cold = FillEventsManager(exchange='example', user='default',
                             fetcher=_StaticFetcher([]), cache_path=cache_path,
                             fallback_fee_fraction=0.0)
    with pytest.raises(fem.FillEventCacheContractError, match=field):
        await cold.ensure_loaded()
    assert not cold._loaded
    assert cold.cache.load_metadata()[field] == value
    assert cold.get_coverage_status(start_ms=0)['ready'] is False


@pytest.mark.parametrize('field', ['covered_start_ms', 'oldest_event_ts', 'newest_event_ts', 'last_refresh_ms'])
@pytest.mark.parametrize('value', ['invalid', float('nan'), float('inf'), {'invalid': 1}])
def test_cache_timestamp_reader_classifies_data_errors(field, value):
    with pytest.raises(fem.FillEventCacheContractError, match=field):
        fem._cache_metadata_timestamp({field: value}, field)
    assert fem._cache_metadata_timestamp({field: '123'}, field) == 123
    assert fem._cache_metadata_timestamp({}, field) == 0


@pytest.mark.parametrize('fetcher', [fem.BitunixFetcher, fem.WeexFetcher])
@pytest.mark.parametrize('field,value', [
    ('timestamp', {'bad': 1}), ('timestamp', float('inf')),
    ('timestamp', 10**100), ('amount', {'bad': 1}), ('amount', 10**1000),
    ('price', {'bad': 1}), ('pnl', {'bad': 1}),
])
def test_fetched_numeric_conversion_errors_are_typed(fetcher, field, value):
    trade = dict(id='fill', order='order', timestamp=1_700_000_000_000,
                 symbol='BTC/USDT:USDT', side='buy', amount=1.0, price=100.0,
                 info=dict(positionSide='long', realizedPNL=0.0, realizedPnl=0.0))
    if field == 'pnl':
        trade['info'].update(realizedPNL=value, realizedPnl=value)
    else:
        trade[field] = value
    with pytest.raises(fem.FillEventDataError):
        fetcher._normalize_trade(trade)


@pytest.mark.parametrize('field,value', [('timestamp', float('inf')), ('qty', {'bad': 1}), ('price', 10**1000)])
def test_canonical_fill_numeric_errors_are_typed(sample_events, field, value):
    event = {**sample_events[0], field: value}
    with pytest.raises(fem.FillEventDataError):
        fem.FillEvent.from_dict(event)


@pytest.mark.parametrize('fetcher', [fem.BitunixFetcher, fem.WeexFetcher])
@pytest.mark.parametrize('error_type', [TypeError, OverflowError])
def test_fill_parser_does_not_reclassify_unrelated_programming_errors(monkeypatch, fetcher, error_type):
    error = error_type('unexpected decoder bug')
    def broken_decoder(_value):
        raise error
    monkeypatch.setattr(fem, 'custom_id_to_snake', broken_decoder)
    trade = dict(id='fill', order='order', timestamp=1_700_000_000_000,
                 symbol='BTC/USDT:USDT', side='buy', amount=1.0, price=100.0,
                 clientOrderId='client',
                 info=dict(positionSide='long', realizedPNL=0.0, realizedPnl=0.0))
    with pytest.raises(error_type) as caught:
        fetcher._normalize_trade(trade)
    assert caught.value is error


@pytest.mark.parametrize('field,value', [
    ('execQty', True), ('createdTime', 1000.75), ('execQty', 10**1000), ('execPrice', {'bad': 1}), ('execPnl', 10**1000),
    ('execQty', float('nan')), ('createdTime', float('inf')), ('createdTime', 10**1000),
])
def test_bitget_uta_numeric_errors_use_shared_data_error(field, value):
    fill = dict(execId='fill', orderId='order', createdTime=1_700_000_000_000,
                symbol='BTCUSDT', side='buy', posSide='long', tradeSide='open',
                execQty=1.0, execPrice=100.0, execPnl=0.0)
    fill[field] = value
    with pytest.raises(fem.FillEventDataError):
        fem.normalize_uta_fill_payload(fill, lambda symbol: symbol)


@pytest.mark.asyncio
@pytest.mark.parametrize('timestamp', [10**1000, 'bad', {'bad': 1}, None, 0])
async def test_kucoin_does_not_drop_malformed_timestamp_and_certify_history(timestamp):
    trade = dict(id='bad', order='order', timestamp=timestamp,
                 symbol='BTC/USDT:USDT', side='buy', amount=1.0, price=100.0, info={})
    with pytest.raises(fem.FillEventDataError):
        KucoinFetcher._normalize_trade(trade)
    good = {**trade, 'id': 'good', 'timestamp': 1_700_000_000_000}
    api = types.SimpleNamespace(fetch_my_trades=AsyncMock(return_value=[good, trade]))
    fetcher = KucoinFetcher(api=api)
    with pytest.raises(fem.FillEventDataError):
        await fetcher._fetch_trades(1_700_000_000_000, 1_700_000_060_000)
    api.fetch_my_trades.assert_awaited_once()


@pytest.mark.asyncio
async def test_kucoin_nonempty_replays_are_quiet_without_changing_results(monkeypatch, caplog):
    fetcher = KucoinFetcher(api=object())
    ts = 1_700_000_000_000
    trade = _kucoin_manager_fill('entry', ts, side='buy', qty=1.0, price=10.)
    async def fetch_trades(*args):
        return [dict(trade)]
    async def enrich(*args):
        return None
    monkeypatch.setattr(fetcher, '_fetch_trades', fetch_trades)
    monkeypatch.setattr(fetcher, '_enrich_with_order_details_bulk', enrich)
    with caplog.at_level(logging.DEBUG, logger=fem.logger.name):
        first = await fetcher.fetch(ts, ts+60000, detail_cache={})
        second = await fetcher.fetch(ts, ts+60000, detail_cache={})
    assert first == second and len(first) == 1
    fetch_logs = [r for r in caplog.records if 'KucoinFetcher: fetched 1 trade events' in r.message]
    assert len(fetch_logs) == 2 and all(r.levelno == logging.DEBUG for r in fetch_logs)


@pytest.mark.asyncio
@pytest.mark.parametrize('elapsed,expected', [(9.9, logging.DEBUG), (10., logging.INFO)])
async def test_kucoin_slow_fetch_remains_visible(monkeypatch, caplog, elapsed, expected):
    from types import SimpleNamespace
    clock = iter([1000., 1000. + elapsed])
    monkeypatch.setattr(fem, 'time', SimpleNamespace(time=lambda: next(clock)))
    fetcher = KucoinFetcher(api=object())
    async def fetch_trades(*args):
        return []
    monkeypatch.setattr(fetcher, '_fetch_trades', fetch_trades)
    with caplog.at_level(logging.DEBUG, logger=fem.logger.name):
        assert await fetcher.fetch(1_700_000_000_000, 1_700_000_060_000, detail_cache={}) == []
    records = [r for r in caplog.records if 'KucoinFetcher: fetched 0 trade events' in r.message]
    assert len(records) == 1 and records[0].levelno == expected


@pytest.mark.asyncio
async def test_fill_refresh_waits_for_disk_without_blocking_loop(tmp_path, monkeypatch):
    import asyncio
    from threading import Event

    event = {
        "id": "fill-1",
        "client_order_id": "client-1",
        "timestamp": 1_500,
        "datetime": "",
        "symbol": "BTC/USDC:USDC",
        "side": "buy",
        "qty": 1.0,
        "price": 100.0,
        "pnl": 0.0,
        "fees": {"currency": "USDC", "cost": 0.01},
        "pb_order_type": "entry_grid_normal_long",
        "position_side": "long",
    }
    fetcher = _StaticFetcher([event])
    manager = FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=fetcher, cache_path=tmp_path
    )
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = Event()
    original = manager.cache._stage_day_writes

    def blocked_save(days):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(3), "refresh blocked the event loop"
        return original(days)

    monkeypatch.setattr(manager.cache, "_stage_day_writes", blocked_save)
    first = asyncio.create_task(manager.refresh())
    second = None
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert manager._events == []
        assert manager.cache.load_metadata()["last_refresh_ms"] == 0

        first.cancel()
        await asyncio.sleep(0)
        first.cancel()
        second = asyncio.create_task(manager.refresh())
        await asyncio.sleep(0)
        assert len(fetcher.calls) == 1
        assert not first.done()
    finally:
        release.set()
        try:
            with pytest.raises(asyncio.CancelledError):
                await first
        finally:
            if second is not None:
                await second

    assert [fill.id for fill in manager._events] == ["fill-1"]
    assert [fill.id for fill in manager.cache.load()] == ["fill-1"]


@pytest.mark.asyncio
async def test_metadata_failure_does_not_skip_unpublished_fills_on_incremental_retry(
    tmp_path, monkeypatch, sample_events
):
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    seed = dict(sample_events[0], id="prior", timestamp=now_ms - 600_000)
    missed = dict(seed, id="missed", timestamp=now_ms - 480_000)
    recent = dict(seed, id="recent", timestamp=now_ms - 10_000)
    cache = FillEventCache(tmp_path)
    cache.save([FillEvent.from_dict(seed)])
    cache.save_metadata({"last_refresh_ms": seed["timestamp"], "coverage_contract": "bybit_execution_pages_v1"})
    fetcher = _SequencedFetcher([[missed], [missed, recent]])
    manager = FillEventsManager(
        exchange="bybit", user="test", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.ensure_loaded()
    metadata_path = manager.cache.metadata_path
    replace = fem.os.replace

    def fail_metadata_write(source, target):
        if target == metadata_path:
            raise OSError(errno.ENOSPC, "No space left on device")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(fem.os, "replace", fail_metadata_write)
        with pytest.raises(FillEventCacheDiskFullError):
            await manager.refresh_latest(last_refresh_overlap_ms=60_000)

    assert [event.id for event in manager._events] == ["prior"]
    assert manager.cache.load_metadata()["last_refresh_ms"] == seed["timestamp"]
    await manager.refresh_latest(last_refresh_overlap_ms=60_000)

    assert fetcher.calls[-1][0] <= missed["timestamp"]
    assert [event.id for event in manager.cache.load()] == ["prior", "missed", "recent"]


@pytest.mark.parametrize("reported", [None, "", "nan", "inf"])
def test_okx_hedge_reduction_requires_finite_pnl(reported):
    raw = _make_okx_fill("close", 1000, side="sell", pnl=reported)
    with pytest.raises(fem.FillEventDataError):
        OkxFetcher(object())._normalize_fill(raw)
    with pytest.raises(fem.FillEventCacheContractError):
        fem._restore_cached_okx_net_position_sides(
            [{"side": "sell", "raw": [{"source": "okx_fills", "data": raw}]}]
        )


@pytest.mark.asyncio
async def test_okx_inclusive_start_exhausts_bill_cursor():
    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    api = _FakeOkxAPI([[_make_okx_fill("a", now), _make_okx_fill("b", now)],
                       [_make_okx_fill("c", now)]])
    rows = []
    await OkxFetcher(api, trade_limit=2).fetch(now, now, {}, on_batch=rows.extend)
    assert {row["id"] for row in rows} == {"a", "b", "c"}
    assert api.fills_calls[-1]["after"] == "b"


@pytest.mark.parametrize("position,side", [("LONG", "sell"), ("SHORT", "buy")])
@pytest.mark.parametrize("fee", [{}, {"closeFeePay": "0"}])
def test_kucoin_manual_reduction_uses_explicit_position_side(position, side, fee):
    row = KucoinFetcher._normalize_trade(
        {"id": "manual", "timestamp": 1700000000000, "side": side, "amount": 1, "price": 100,
         "info": {"positionSide": position, **fee}}
    )
    assert row["position_side"] == position.lower()
    assert fem._is_kucoin_close(row)


@pytest.mark.asyncio
@pytest.mark.parametrize("defect", ["missing_data", "wrong_data", "identity", "cursor", "cycle", "rate"])
async def test_okx_incomplete_page_preserves_checkpoint_and_recovers(tmp_path, monkeypatch, defect):
    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    fill = _make_okx_fill("fill", now)
    responses = {
        "missing_data": [{}],
        "wrong_data": [{"data": {}}],
        "identity": [{"data": [{**fill, "tradeId": ""}]}],
        "cursor": [{"data": [{**fill, "billId": ""}]}],
        "cycle": [{"data": [fill]}, {"data": [fill]}],
        "rate": [fem.RateLimitExceeded()] * 3,
    }[defect]

    class API:
        async def private_get_trade_fills(self, params):
            result = responses.pop(0) if responses else {"data": []}
            if isinstance(result, Exception):
                raise result
            return result

    async def no_delay(_):
        pass

    monkeypatch.setattr(fem.asyncio, "sleep", no_delay)
    manager = FillEventsManager(exchange="okx", user="test", cache_path=tmp_path,
                                fetcher=OkxFetcher(API(), trade_limit=1))
    with pytest.raises((fem.AuthoritativeSurfaceUnavailable, fem.FillEventDataError)):
        await manager.refresh(start_ms=now-1000, end_ms=now)
    assert manager.cache.load() == []
    assert manager.cache.load_metadata()["last_refresh_ms"] == 0
    assert not manager.get_coverage_status(start_ms=now-1000, end_ms=now)["ready"]
    responses.extend([{"data": [fill]}, {"data": []}])
    await manager.refresh(start_ms=now-1000, end_ms=now)
    assert [ev.id for ev in manager.get_events()] == ["fill"]


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [0, 100])
async def test_kucoin_pages_continue_within_saturated_millisecond(offset):
    ts = 1_700_000_000_000

    class API:
        async def fetch_my_trades(self, params):
            ids = ["z", "y"] if params["currentPage"] == 1 else ["x"]
            return [{"id": i, "timestamp": ts + offset, "info": {"positionSide": "long"},
                     "side": "buy", "price": 10, "amount": 1} for i in ids]

    events = await KucoinFetcher(API(), trade_limit=2)._fetch_trades(ts, ts + 200)
    assert {row["id"] for row in events} == {"x", "y", "z"}


def test_bitget_mixed_fee_components_preserve_unknown_evidence():
    fees = fem.normalize_bitget_fee_detail('[{"feeCoin":"USDT","totalFee":"-0.01"},null]')
    assert fees[0]["fee_paid"] == -0.01
    assert fem._fee_entries(fees)[1] == {"cost": None}


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [0, 100])
@pytest.mark.parametrize("cursor_available", [False, True])
async def test_bybit_saturated_millisecond_requires_continuation(offset, cursor_available):
    start = 1_700_000_000_000
    ts = start + offset
    first = [{"id": key, "timestamp": ts, "info": {}} for key in ("b", "a")]
    if cursor_available:
        first[0]["info"]["nextPageCursor"] = "second"
        second = [{"id": "c", "timestamp": ts, "info": {"nextPageCursor": ""}}]
    else:
        second = first
    api = _FakeBybitAPI([first, second], [])
    fetcher = BybitFetcher(api, trade_limit=2)
    if cursor_available:
        trades = await fetcher._fetch_my_trades(start, ts + 100)
        assert {t["id"] for t in trades} == {"a", "b", "c"}
        assert api.trade_calls[-1]["cursor"] == "second"
    else:
        with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="saturated"):
            await fetcher._fetch_my_trades(start, ts + 100)


@pytest.mark.asyncio
async def test_bybit_page_cursor_is_not_execution_evidence(tmp_path):
    ts = 1_700_000_000_000

    def trade(cursor=None, maker=True):
        info = {"orderId": "order", "closedSize": "0", "isMaker": maker}
        if cursor is not None:
            info["nextPageCursor"] = cursor
        return {
            "id": "execution",
            "timestamp": ts,
            "price": 100.0,
            "side": "buy",
            "amount": 1.0,
            "symbol": "BTC/USDT:USDT",
            "fee": {"cost": 0.01, "currency": "USDT"},
            "info": info,
        }

    first = trade("page-2")
    api = _FakeBybitAPI(
        [
            [first], [], [trade()], [trade()], [trade("moved")], [], [trade("")],
            [trade("", maker=False)],
        ],
        [],
    )
    manager = FillEventsManager(
        exchange="bybit", user="test", fetcher=BybitFetcher(api), cache_path=tmp_path
    )

    async def refresh():
        return await manager.refresh(start_ms=ts - 1000, end_ms=ts + 1000)

    await refresh()
    assert api.trade_calls[1]["cursor"] == "page-2"
    assert first == trade("page-2")
    [event] = manager.cache.load()
    assert event.raw[0]["data"] == trade()

    # Simulate a cache written by an older decoder. The first overlap must replace
    # the stale evidence and establish a new proof before reuse is possible.
    event.raw[0]["data"]["info"]["nextPageCursor"] = "legacy"
    manager.cache.save([event])
    manager = FillEventsManager(
        exchange="bybit", user="test", fetcher=BybitFetcher(api), cache_path=tmp_path
    )
    repair = await refresh()
    assert repair.changed_overlap_rows == 1
    assert not repair.replay_reused
    assert manager.cache.load()[0].raw[0]["data"] == trade()

    await refresh()  # Establish the duplicate-only proof on the repaired tape.
    for _ in range(2):
        work = await refresh()
        assert work.replay_reused
        assert work.changed_overlap_rows == work.day_replacements == 0
    assert api.trade_calls[5]["cursor"] == "moved"

    changed = await refresh()
    assert changed.changed_overlap_rows == 1
    assert not changed.replay_reused
    assert manager.cache.load()[0].raw[0]["data"] == trade(maker=False)


@pytest.mark.asyncio
async def test_bybit_repeated_execution_cursor_fails_before_normalization():
    ts = 1_700_000_000_000
    page = [{"timestamp": ts, "info": {"nextPageCursor": "again"}}]
    api = _FakeBybitAPI([page, page], [])
    with pytest.raises(fem.AuthoritativeSurfaceUnavailable, match="cursor did not progress"):
        await BybitFetcher(api).fetch(ts - 1000, ts + 1000, {})
    assert api.trade_calls[1]["cursor"] == "again"


@pytest.mark.asyncio
async def test_bybit_interleaved_fills_survive_refresh_and_cache_reload(tmp_path):
    ts = 1_700_000_000_000
    trades = [
        {"id": identity, "timestamp": ts, "price": price, "side": side, "amount": 1,
         "symbol": "BTC/USDT:USDT", "info": {"orderId": identity, "closedSize": closed}}
        for identity, price, side, closed in (
            ("first", 110, "sell", "1"), ("second", 100, "buy", "0"), ("third", 90, "sell", "1")
        )
    ]
    api = _FakeBybitAPI([trades[:], trades[:]], [[], []])
    manager = FillEventsManager(exchange="bybit", user="test", fetcher=BybitFetcher(api),
                                cache_path=tmp_path)
    for _ in range(2):
        await manager.refresh(start_ms=ts-1000, end_ms=ts+1000)
    cold = FillEventsManager(exchange="bybit", user="test", fetcher=BybitFetcher(api),
                             cache_path=tmp_path)
    await cold.ensure_loaded()
    events = cold.get_events()
    assert [(e.id, e.price) for e in events] == [("first", 110), ("second", 100), ("third", 90)]
    assert len(fem._coalesce_events([e.to_dict() for e in events])) == 3
    from live.hsl_inputs import capture_fills
    tape = capture_fills(events, {"BTC/USDT:USDT": 1.0})
    assert [f.identity for f in tape.pairs[0].fills] == ["first", "second", "third"]
    assert all(f.sequence is None for f in tape.pairs[0].fills)


@pytest.mark.asyncio
async def test_kucoin_position_history_pages_share_inclusive_window():
    ts = 1_700_000_000_000
    class API:
        async def fetch_positions_history(self, params):
            assert params["from"] == params["to"] == ts
            keys = range(200) if params["pageId"] == 1 else [200]
            return [{"id": str(i), "lastUpdateTimestamp": ts} for i in keys]
    rows = await KucoinFetcher(API())._fetch_positions_history(ts, ts)
    assert len({r["id"] for r in rows}) == 201


@pytest.mark.asyncio
async def test_kucoin_cache_repairs_side_from_retained_manual_execution(tmp_path):
    ts = 1_700_000_000_000
    trade = {"id": "manual", "timestamp": ts, "side": "sell", "symbol": "BTC/USDT:USDT",
             "price": 100, "amount": 1, "info": {"positionSide": "LONG"}}
    row = KucoinFetcher._normalize_trade(trade)
    row.update(position_side="short", pnl_source=fem.PNL_SOURCE_AUTHORITATIVE)
    FillEventCache(tmp_path).save([FillEvent.from_dict(row)])
    manager = FillEventsManager(exchange="kucoin", user="test", fetcher=_StaticFetcher([]),
                                cache_path=tmp_path)
    await manager.ensure_loaded()
    event, = manager.cache.load()
    assert event.position_side == "long"
    assert event.pnl_source != fem.PNL_SOURCE_AUTHORITATIVE


def test_bybit_legacy_aggregate_expands_from_retained_executions():
    ts = 1_700_000_000_000
    trades = [{"id": str(i), "side": "sell", "timestamp": ts, "price": 90+i, "amount": 1,
               "symbol": "BTC/USDT:USDT", "info": {"closedSize": "1"}} for i in range(2)]
    fetcher = BybitFetcher(None)
    aggregate, = fem._coalesce_events(fetcher._combine(trades, [], {}))
    legacy = FillEvent.from_dict(aggregate).to_dict()
    expanded = BybitFetcher.expand_cached_executions([legacy])
    assert [(row["id"], row["price"]) for row in expanded] == [("0", 90), ("1", 91)]
    assert all(row["pnl_status"] == "pending" for row in expanded)


@pytest.mark.asyncio
async def test_okx_rate_limit_retries_reset_after_each_page(monkeypatch):
    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    fills = [_make_okx_fill(f"trade-{i}", now - i) for i in range(4)]
    responses = [
        response
        for fill in fills
        for response in (fem.RateLimitExceeded(), {"data": [fill]})
    ] + [{"data": []}]

    class API:
        async def private_get_trade_fills(self, params):
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

    async def no_delay(_):
        pass

    monkeypatch.setattr(fem.asyncio, "sleep", no_delay)
    events = await OkxFetcher(API(), trade_limit=1).fetch(now - 1000, now, {})
    assert {row["id"] for row in events} == {f"trade-{i}" for i in range(4)}
    assert not responses


@pytest.mark.asyncio
async def test_bybit_refresh_preserves_first_ingestion_when_replacing_aggregate(tmp_path):
    ts = 1_700_000_000_000
    trades = [
        {
            "id": str(i), "side": "buy", "timestamp": ts, "price": 100, "amount": 1,
            "symbol": "BTC/USDT:USDT", "info": {"closedSize": "0"},
        }
        for i in range(2)
    ]
    children = BybitFetcher(None)._combine(trades, [], {})
    aggregate, = fem._coalesce_events(children)
    provenance = {
        "schema_version": 1,
        "attribution": "first_ingested_by_runtime",
        "runtime": {"run_id": "original"},
        "first_ingested_at_ms": ts + 1,
    }
    # The retained payload cannot expand on load. The fresh executions can.
    aggregate.update(raw=[], provenance=provenance)
    FillEventCache(tmp_path).save([FillEvent.from_dict(aggregate)])
    manager = FillEventsManager(
        exchange="bybit", user="test", fetcher=_StaticFetcher(children),
        cache_path=tmp_path, runtime_identity={"run_id": "refresh"},
    )
    await manager.ensure_loaded()
    assert len(manager.get_events()) == 1
    await manager.refresh(start_ms=ts - 1000, end_ms=ts + 1000)
    persisted = manager.cache.load()
    assert {event.id for event in persisted} == {"0", "1"}
    assert all(event.provenance == provenance for event in persisted)


@pytest.mark.asyncio
async def test_kucoin_cache_rejects_contradictory_reduce_only_execution(tmp_path):
    trade = {
        "id": "manual", "timestamp": 1_700_000_000_000, "side": "sell",
        "symbol": "BTC/USDT:USDT", "price": 100, "amount": 1,
        "info": {"positionSide": "SHORT"},
    }
    row = KucoinFetcher._normalize_trade(trade)
    row["position_side"] = "long"
    row["raw"][0]["data"]["reduceOnly"] = True
    cached = FillEvent.from_dict(row)
    cache = FillEventCache(tmp_path)
    cache.save([cached])
    manager = FillEventsManager(
        exchange="kucoin", user="test", fetcher=_StaticFetcher([]), cache_path=tmp_path,
    )
    with pytest.raises(fem.FillEventDataError, match="reduce-only fill contradicts positionSide"):
        await manager.ensure_loaded()
    assert cache.load() == [cached]
