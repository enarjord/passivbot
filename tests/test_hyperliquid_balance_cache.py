import asyncio
import importlib
import logging as pylogging
import sys
import types

import pytest
from passivbot_exceptions import FatalBotException


@pytest.fixture
def stubbed_modules(monkeypatch):
    # Stub passivbot_rust
    pr_module = types.ModuleType("passivbot_rust")
    pr_module.qty_to_cost = lambda *args, **kwargs: 0.0
    pr_module.round_dynamic = lambda x, y=None: x
    pr_module.calc_order_price_gap_fraction = lambda *args, **kwargs: 0.0
    pr_module.hysteresis = lambda x, y, z: x
    pr_module.trailing_bundle_default_py = lambda: (0, 0, 0, 0)
    pr_module.update_trailing_bundle_py = lambda *args, **kwargs: (0, 0, 0, 0)
    pr_module.order_type_id_to_snake = lambda *args, **kwargs: "unknown"
    pr_module.calc_min_entry_qty_py = lambda *args, **kwargs: 0.0
    pr_module.calc_min_close_qty_py = lambda *args, **kwargs: 0.0
    pr_module.get_strategy_kinds = lambda: ["trailing_martingale", "ema_anchor"]
    pr_module.get_strategy_spec = lambda _kind: {
        "parameters": [],
        "fixed_parameters": [],
    }
    pr_module.__getattr__ = lambda name: (lambda *args, **kwargs: 0)
    monkeypatch.setitem(sys.modules, "passivbot_rust", pr_module)

    # Stub ccxt modules
    errors_module = types.ModuleType("ccxt.base.errors")
    errors_module.NetworkError = Exception
    errors_module.OrderNotFound = Exception
    errors_module.RateLimitExceeded = Exception
    monkeypatch.setitem(sys.modules, "ccxt.base.errors", errors_module)

    ccxt_base = types.ModuleType("ccxt.base")
    ccxt_base.errors = errors_module
    monkeypatch.setitem(sys.modules, "ccxt.base", ccxt_base)

    ccxt_async = types.ModuleType("ccxt.async_support")
    ccxt_async.hyperliquid = None
    monkeypatch.setitem(sys.modules, "ccxt.async_support", ccxt_async)

    ccxt_pro = types.ModuleType("ccxt.pro")
    ccxt_pro.hyperliquid = None
    monkeypatch.setitem(sys.modules, "ccxt.pro", ccxt_pro)

    ccxt_module = types.ModuleType("ccxt")
    ccxt_module.__version__ = "4.4.99"
    ccxt_module.base = ccxt_base
    ccxt_module.async_support = ccxt_async
    ccxt_module.pro = ccxt_pro
    monkeypatch.setitem(sys.modules, "ccxt", ccxt_module)

    # Stub procedures to bypass ccxt version assertion during import
    proc_module = types.ModuleType("procedures")
    proc_module.assert_correct_ccxt_version = lambda *args, **kwargs: None
    proc_module.print_async_exception = lambda *args, **kwargs: None
    proc_module.load_broker_code = lambda *args, **kwargs: {}
    proc_module.load_user_info = lambda *args, **kwargs: {"exchange": "hyperliquid"}
    proc_module.get_first_timestamps_unified = lambda *args, **kwargs: {}
    monkeypatch.setitem(sys.modules, "procedures", proc_module)

    yield

    # Cleanup reload of hyperliquid module if it was imported
    if "exchanges.hyperliquid" in sys.modules:
        sys.modules.pop("exchanges.hyperliquid", None)


class DummyCCA:
    def __init__(self):
        self.calls = 0

    async def fetch_balance(self):
        self.calls += 1
        return {
            "info": {
                "marginSummary": {"accountValue": 200.0},
                "assetPositions": [
                    {
                        "position": {
                            "coin": "BTC",
                            "szi": 1.0,
                            "entryPx": 100.0,
                            "unrealizedPnl": 10.0,
                        }
                    }
                ],
            }
        }

    async def fetch_positions(self, **kwargs):
        del kwargs
        return []


@pytest.mark.asyncio
async def test_hyperliquid_ws_order_without_reduce_only_requests_refresh_without_reconnect(
    stubbed_modules, monkeypatch, caplog
):
    hyperliquid_module = importlib.import_module("exchanges.hyperliquid")
    HyperliquidBot = hyperliquid_module.HyperliquidBot
    monkeypatch.setattr(hyperliquid_module.time, "monotonic", lambda: 100.0)
    caplog.set_level(pylogging.WARNING)
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.stop_websocket = False
    bot._health_ws_reconnects = 0
    bot._health_rate_limits = 0
    bot._log_symbols = lambda symbols, limit=8: ",".join(symbols[:limit])
    bot._hl_note_ws_symbols_for_dex_scope = lambda _orders: None
    handled = []
    dirty = []
    bot.handle_order_update = lambda orders: handled.append(orders)
    bot._mark_account_critical_state_dirty = lambda **kwargs: dirty.append(kwargs)

    watch_calls = 0

    async def watch_orders():
        nonlocal watch_calls
        watch_calls += 1
        if watch_calls == 2:
            bot.stop_websocket = True
        return [
            {
                "id": "123",
                "symbol": "BTC/USDC:USDC",
                "side": "buy",
                "amount": 0.01,
                "info": {"oid": 123, "side": "B", "sz": "0.01"},
            }
        ]

    bot.ccp = types.SimpleNamespace(watch_orders=watch_orders)

    await bot.watch_orders()

    assert bot._health_ws_reconnects == 0
    assert handled == []
    assert dirty == [
        {
            "reason": "order_ws_semantics_unavailable",
            "symbols": {"BTC/USDC:USDC"},
            "source": "hyperliquid_order_ws",
            "level": pylogging.DEBUG,
        },
        {
            "reason": "order_ws_semantics_unavailable",
            "symbols": {"BTC/USDC:USDC"},
            "source": "hyperliquid_order_ws",
            "level": pylogging.DEBUG,
        },
    ]
    assert (
        sum(
            "lacked authoritative order semantics" in rec.message
            for rec in caplog.records
        )
        == 1
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("side", "raw_side", "position_side", "reduce_only"),
    [
        ("buy", "B", "long", False),
        ("sell", "A", "long", True),
    ],
)
async def test_hyperliquid_ws_order_recovers_semantics_from_exact_acknowledged_id(
    stubbed_modules,
    monkeypatch,
    caplog,
    side,
    raw_side,
    position_side,
    reduce_only,
):
    hyperliquid_module = importlib.import_module("exchanges.hyperliquid")
    HyperliquidBot = hyperliquid_module.HyperliquidBot
    monkeypatch.setattr(hyperliquid_module.time, "monotonic", lambda: 100.0)
    caplog.set_level(pylogging.WARNING)
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.stop_websocket = False
    bot._health_ws_reconnects = 0
    bot._health_rate_limits = 0
    bot._log_symbols = lambda symbols, limit=8: ",".join(symbols[:limit])
    bot._hl_note_ws_symbols_for_dex_scope = lambda _orders: None
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 1,
            "exchange_id": "123",
            "side": side,
            "position_side": position_side,
            "reduce_only": reduce_only,
            "pb_type": "entry_initial_normal_long",
            "status": "acknowledged",
        }
    ]
    handled = []
    dirty = []
    bot.handle_order_update = lambda orders: handled.append(orders)
    bot._mark_account_critical_state_dirty = lambda **kwargs: dirty.append(kwargs)

    watch_calls = 0

    async def watch_orders():
        nonlocal watch_calls
        watch_calls += 1
        if watch_calls == 2:
            bot.stop_websocket = True
        return [
            {
                "id": "123",
                "symbol": "BTC/USDC:USDC",
                "side": side,
                "amount": 0.01,
                # CCXT may synthesize False when the native WS payload omits
                # reduceOnly. It must not contradict the acknowledged close.
                "reduceOnly": False,
                "info": {"oid": 123, "side": raw_side, "sz": "0.01"},
            }
        ]

    bot.ccp = types.SimpleNamespace(watch_orders=watch_orders)

    await bot.watch_orders()

    assert bot._health_ws_reconnects == 0
    assert len(handled) == 2
    assert dirty == []
    for [order] in handled:
        assert order["position_side"] == position_side
        assert order["reduceOnly"] is reduce_only
        assert order["qty"] == 0.01
        assert order["_pb_order_semantics_source"] == "acknowledged_exchange_order_id"
    assert not any(
        "lacked authoritative order semantics" in rec.message for rec in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("side", "raw_side", "position_side", "reduce_only"),
    [
        ("buy", "B", "long", False),
        ("sell", "A", "long", True),
    ],
)
async def test_hyperliquid_ws_order_recovers_semantics_from_open_snapshot_after_restart(
    stubbed_modules,
    monkeypatch,
    caplog,
    side,
    raw_side,
    position_side,
    reduce_only,
):
    hyperliquid_module = importlib.import_module("exchanges.hyperliquid")
    HyperliquidBot = hyperliquid_module.HyperliquidBot
    monkeypatch.setattr(hyperliquid_module.time, "monotonic", lambda: 100.0)
    caplog.set_level(pylogging.WARNING)
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.stop_websocket = False
    bot._health_ws_reconnects = 0
    bot._health_rate_limits = 0
    bot._log_symbols = lambda symbols, limit=8: ",".join(symbols[:limit])
    bot._hl_note_ws_symbols_for_dex_scope = lambda _orders: None
    bot.orders_emitted_to_exchange = []
    bot.open_orders = {
        "BTC/USDC:USDC": [
            {
                "id": "123",
                "symbol": "BTC/USDC:USDC",
                "side": side,
                "position_side": position_side,
                "amount": 0.01,
                "clientOrderId": "entry_initial_normal_long_local",
                "info": {"oid": 123, "side": raw_side, "reduceOnly": reduce_only},
            }
        ]
    }
    bot._hl_note_authoritative_open_order_semantics(bot.open_orders["BTC/USDC:USDC"])
    # Reconciliation may remove the order before its terminal WS row arrives.
    bot.open_orders = {}
    handled = []
    dirty = []
    bot.handle_order_update = lambda orders: handled.append(orders)
    bot._mark_account_critical_state_dirty = lambda **kwargs: dirty.append(kwargs)

    watch_calls = 0

    async def watch_orders():
        nonlocal watch_calls
        watch_calls += 1
        if watch_calls == 2:
            bot.stop_websocket = True
        return [
            {
                "id": "123",
                "symbol": "BTC/USDC:USDC",
                "side": side,
                "amount": 0.01,
                "clientOrderId": "entry_initial_normal_long_local",
                # Native WS omits reduceOnly; current CCXT synthesizes None.
                "reduceOnly": None,
                "info": {"oid": 123, "side": raw_side, "sz": "0.01"},
            }
        ]

    bot.ccp = types.SimpleNamespace(watch_orders=watch_orders)

    await bot.watch_orders()

    assert dirty == []
    assert len(handled) == 2
    for [order] in handled:
        assert order["position_side"] == position_side
        assert order["reduceOnly"] is reduce_only
        assert (
            order["_pb_order_semantics_source"] == "authoritative_open_order_snapshot"
        )
        assert order["_pb_order_update_requires_authoritative_refresh"] is True
    bot.order_matches_recent_execution = lambda _order: True
    bot.order_matches_bot_cancellation = lambda _order: True
    for batch in handled:
        assert bot._ws_order_update_is_self_echo(batch) is False
    assert not any(
        "lacked authoritative order semantics" in rec.message for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_hyperliquid_ws_order_rejects_ambiguous_open_snapshot_identity(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.open_orders = {
        "BTC/USDC:USDC": [
            {
                "id": "123",
                "side": "buy",
                "position_side": "long",
                "info": {"reduceOnly": False},
            },
            {
                "id": "123",
                "side": "buy",
                "position_side": "long",
                "info": {"reduceOnly": False},
            },
        ]
    }
    sparse = {
        "id": "123",
        "side": "buy",
        "info": {"oid": 123, "side": "B"},
    }
    bot.orders_emitted_to_exchange = [
        {
            "exchange_id": "123",
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
            "status": "acknowledged",
        }
    ]

    assert bot._hl_open_snapshot_ws_order_semantics(sparse) is None
    assert bot._hl_recover_ws_order_semantics(sparse) is None


@pytest.mark.asyncio
async def test_hyperliquid_ws_order_rejects_open_snapshot_semantic_contradiction(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.open_orders = {
        "BTC/USDC:USDC": [
            {
                "id": "123",
                "side": "buy",
                "position_side": "long",
                "info": {"reduceOnly": False},
            }
        ]
    }
    sparse = {
        "id": "123",
        "side": "buy",
        "info": {"oid": 123, "side": "B", "reduceOnly": True},
    }
    bot.orders_emitted_to_exchange = [
        {
            "exchange_id": "123",
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
            "status": "acknowledged",
        }
    ]

    assert bot._hl_open_snapshot_ws_order_semantics(sparse) is None
    assert bot._hl_recover_ws_order_semantics(sparse) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("use_recent_cache", [False, True])
async def test_hyperliquid_ws_order_rejects_snapshot_client_id_contradiction(
    stubbed_modules,
    use_recent_cache,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    existing = {
        "id": "123",
        "side": "buy",
        "position_side": "long",
        "clientOrderId": "entry_initial_normal_long_local",
        "info": {"oid": 123, "side": "B", "reduceOnly": False},
    }
    bot.open_orders = {"BTC/USDC:USDC": [existing]}
    if use_recent_cache:
        bot._hl_note_authoritative_open_order_semantics([existing])
        bot.open_orders = {}
    sparse = {
        "id": "123",
        "side": "buy",
        "clientOrderId": "entry_initial_normal_long_different",
        "info": {"oid": 123, "side": "B"},
    }

    snapshot_state, recovered = bot._hl_open_snapshot_ws_order_semantics_evidence(
        sparse
    )

    assert snapshot_state == "invalid"
    assert recovered is None


@pytest.mark.asyncio
async def test_hyperliquid_ws_order_rejects_snapshot_exchange_id_contradiction(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.open_orders = {
        "BTC/USDC:USDC": [
            {
                "id": "123",
                "side": "buy",
                "position_side": "long",
                "info": {"oid": 456, "side": "B", "reduceOnly": False},
            }
        ]
    }
    bot._hl_open_order_semantics_by_exchange_id = {
        "123": {
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
            "client_id": "",
            "last_seen_ms": 1,
        }
    }
    bot.orders_emitted_to_exchange = [
        {
            "exchange_id": "123",
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
            "status": "acknowledged",
        }
    ]
    sparse = {
        "id": "123",
        "side": "buy",
        "info": {"oid": 123, "side": "B"},
    }

    snapshot_state, recovered = bot._hl_open_snapshot_ws_order_semantics_evidence(
        sparse
    )

    assert snapshot_state == "invalid"
    assert recovered is None
    assert bot._hl_recover_ws_order_semantics(sparse) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("contradiction", ["client_id", "exchange_id"])
async def test_hyperliquid_authoritative_snapshot_contradiction_invalidates_cache(
    stubbed_modules,
    contradiction,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    valid = {
        "id": "123",
        "side": "buy",
        "position_side": "long",
        "clientOrderId": "entry_initial_normal_long_local",
        "info": {"oid": 123, "side": "B", "reduceOnly": False},
    }
    bot._hl_note_authoritative_open_order_semantics([valid])
    contradictory = dict(valid)
    contradictory["info"] = dict(valid["info"])
    if contradiction == "client_id":
        contradictory["info"]["cloid"] = "entry_initial_normal_long_different"
    else:
        contradictory["info"]["oid"] = 456

    bot._hl_note_authoritative_open_order_semantics([contradictory])

    assert "123" not in bot._hl_open_order_semantics_by_exchange_id


@pytest.mark.asyncio
async def test_hyperliquid_ws_order_rejects_expired_open_snapshot_semantics(
    stubbed_modules,
    monkeypatch,
):
    hyperliquid_module = importlib.import_module("exchanges.hyperliquid")
    HyperliquidBot = hyperliquid_module.HyperliquidBot
    now = {"ms": 1_000_000}
    monkeypatch.setattr(hyperliquid_module, "utc_ms", lambda: now["ms"])
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.open_orders = {}
    bot._hl_note_authoritative_open_order_semantics(
        [
            {
                "id": "123",
                "side": "buy",
                "position_side": "long",
                "info": {"reduceOnly": False},
            }
        ]
    )
    now["ms"] += bot.ORDER_WS_OPEN_SNAPSHOT_SEMANTICS_TTL_MS + 1
    sparse = {
        "id": "123",
        "side": "buy",
        "info": {"oid": 123, "side": "B"},
    }

    assert bot._hl_open_snapshot_ws_order_semantics(sparse) is None


@pytest.mark.asyncio
async def test_hyperliquid_ws_open_race_waits_for_exact_create_ack(
    stubbed_modules, monkeypatch, caplog
):
    hyperliquid_module = importlib.import_module("exchanges.hyperliquid")
    HyperliquidBot = hyperliquid_module.HyperliquidBot
    caplog.set_level(pylogging.WARNING)
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.stop_websocket = False
    bot._health_ws_reconnects = 0
    bot._health_rate_limits = 0
    bot._log_symbols = lambda symbols, limit=8: ",".join(symbols[:limit])
    bot._hl_note_ws_symbols_for_dex_scope = lambda _orders: None
    bot.get_exchange_time = lambda: 1_000
    submitted = {
        "timestamp": 900,
        "exchange_id": "",
        "side": "buy",
        "position_side": "long",
        "reduce_only": False,
        "pb_type": "entry_initial_normal_long",
        "status": "submitted",
    }
    bot.orders_emitted_to_exchange = [submitted]
    handled = []
    dirty = []
    bot.handle_order_update = lambda orders: handled.append(orders)
    bot._mark_account_critical_state_dirty = lambda **kwargs: dirty.append(kwargs)
    delays = []

    async def acknowledge_during_grace(delay):
        delays.append(delay)
        submitted["exchange_id"] = "123"
        submitted["status"] = "acknowledged"

    monkeypatch.setattr(hyperliquid_module.asyncio, "sleep", acknowledge_during_grace)

    async def watch_orders():
        bot.stop_websocket = True
        return [
            {
                "id": "123",
                "symbol": "BTC/USDC:USDC",
                "status": "open",
                "side": "buy",
                "amount": 0.01,
                "info": {"oid": 123, "side": "B", "sz": "0.01"},
            }
        ]

    bot.ccp = types.SimpleNamespace(watch_orders=watch_orders)

    await bot.watch_orders()

    assert delays == [bot.ORDER_WS_CREATE_ACK_GRACE_SECONDS]
    assert dirty == []
    assert len(handled) == 1
    assert handled[0][0]["position_side"] == "long"
    assert (
        handled[0][0]["_pb_order_semantics_source"] == "acknowledged_exchange_order_id"
    )
    assert not any(
        "lacked authoritative order semantics" in rec.message for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_hyperliquid_create_records_fast_ack_before_slow_sibling_finishes(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    slow_release = asyncio.Event()
    fast_finished = asyncio.Event()
    recorded = []

    async def execute_order(order):
        if order["symbol"] == "SLOW/USDC:USDC":
            await slow_release.wait()
        else:
            fast_finished.set()
        return {
            "id": order["exchange_id"],
            "status": "open",
            "info": {"resting": {}},
        }

    async def handle_failures(_failures):
        return None

    bot.execute_order = execute_order
    bot._handle_order_write_failures = handle_failures
    bot._record_emitted_order_custom_id = lambda order, **_kwargs: recorded.append(
        dict(order)
    )
    orders = [
        {
            "symbol": "SLOW/USDC:USDC",
            "exchange_id": "1",
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
        },
        {
            "symbol": "FAST/USDC:USDC",
            "exchange_id": "2",
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
        },
    ]

    batch = asyncio.create_task(bot.execute_orders(orders))
    await fast_finished.wait()
    await asyncio.sleep(0)

    assert not batch.done()
    assert recorded == [
        {
            "id": "2",
            "status": "open",
            "info": {"resting": {}},
            **orders[1],
        }
    ]

    slow_release.set()
    results = await batch

    assert [result["id"] for result in results] == ["1", "2"]
    assert [order["id"] for order in recorded] == ["2", "1"]


def test_hyperliquid_ws_order_rejects_ambiguous_acknowledged_id(stubbed_modules):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": timestamp,
            "exchange_id": "123",
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
            "pb_type": "entry_initial_normal_long",
            "status": "acknowledged",
        }
        for timestamp in (1, 2)
    ]

    assert (
        bot._hl_acknowledged_ws_order_semantics(
            {"id": "123", "side": "buy", "amount": 0.01}
        )
        is None
    )


def test_hyperliquid_ws_order_rejects_unacknowledged_submitted_id(stubbed_modules):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 1,
            "exchange_id": "123",
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
            "pb_type": "entry_initial_normal_long",
            "status": "submitted",
        }
    ]

    assert (
        bot._hl_acknowledged_ws_order_semantics(
            {"id": "123", "side": "buy", "amount": 0.01}
        )
        is None
    )


def test_hyperliquid_ws_order_unwraps_native_ccxt_payload(stubbed_modules):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 1,
            "exchange_id": "123",
            "canonical_custom_id": "entry_initial_normal_long_local",
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
            "pb_type": "entry_initial_normal_long",
            "status": "acknowledged",
        }
    ]

    recovered = bot._hl_acknowledged_ws_order_semantics(
        {
            "id": "123",
            "side": "buy",
            "amount": 0.01,
            "status": "open",
            "info": {
                "order": {
                    "oid": 123,
                    "cloid": "entry_initial_normal_long_local",
                    "side": "B",
                    "sz": "0.01",
                    "reduceOnly": False,
                },
                "status": "open",
            },
        }
    )

    assert recovered == ("long", False)


@pytest.mark.parametrize(
    "order_overrides",
    [
        {"info": {"oid": 456, "side": "B", "sz": "0.01"}},
        {
            "clientOrderId": "entry_initial_normal_long_different",
            "info": {"oid": 123, "side": "B", "sz": "0.01"},
        },
        {
            "info": {
                "oid": 123,
                "cloid": "entry_initial_normal_long_different",
                "side": "B",
                "sz": "0.01",
            }
        },
        {
            "info": {
                "order": {
                    "oid": 123,
                    "cloid": "entry_initial_normal_long_different",
                    "side": "B",
                    "sz": "0.01",
                },
                "status": "open",
            }
        },
        {
            "info": {
                "order": {
                    "oid": 456,
                    "side": "B",
                    "sz": "0.01",
                },
                "status": "open",
            }
        },
    ],
)
def test_hyperliquid_ws_order_rejects_conflicting_acknowledged_identity(
    stubbed_modules,
    order_overrides,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 1,
            "exchange_id": "123",
            "canonical_custom_id": "entry_initial_normal_long_local",
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
            "pb_type": "entry_initial_normal_long",
            "status": "acknowledged",
        }
    ]
    order = {
        "id": "123",
        "side": "buy",
        "amount": 0.01,
        "info": {"oid": 123, "side": "B", "sz": "0.01"},
    }
    order.update(order_overrides)

    assert bot._hl_acknowledged_ws_order_semantics(order) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "progress",
    [
        {"filled": 0.004, "remaining": 0.006},
        {"filled": 0.0, "remaining": 0.006},
    ],
)
async def test_hyperliquid_recovered_partial_fill_forces_authoritative_refresh(
    stubbed_modules,
    progress,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.stop_websocket = False
    bot._health_ws_reconnects = 0
    bot._health_rate_limits = 0
    bot._log_symbols = lambda symbols, limit=8: ",".join(symbols[:limit])
    bot._hl_note_ws_symbols_for_dex_scope = lambda _orders: None
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 1,
            "exchange_id": "123",
            "side": "buy",
            "position_side": "long",
            "reduce_only": False,
            "pb_type": "entry_initial_normal_long",
            "status": "acknowledged",
        }
    ]
    handled = []
    dirty = []
    bot.handle_order_update = lambda orders: handled.extend(orders)
    bot._mark_account_critical_state_dirty = lambda **kwargs: dirty.append(kwargs)

    async def watch_orders():
        bot.stop_websocket = True
        return [
            {
                "id": "123",
                "symbol": "BTC/USDC:USDC",
                "status": "open",
                "side": "buy",
                "amount": 0.01,
                **progress,
                "info": {"oid": 123, "side": "B", "sz": "0.01"},
            }
        ]

    bot.ccp = types.SimpleNamespace(watch_orders=watch_orders)

    await bot.watch_orders()

    assert dirty == []
    assert len(handled) == 1
    assert handled[0]["_pb_order_update_requires_authoritative_refresh"] is True
    bot.order_matches_recent_execution = lambda _order: True
    assert bot._ws_order_update_is_self_echo(handled) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("record_overrides", "order_overrides"),
    [
        ({"side": "sell", "position_side": "short"}, {}),
        ({}, {"position_side": "short"}),
        (
            {},
            {
                "reduceOnly": True,
            },
        ),
        (
            {},
            {
                "position_side": "long",
                "info": {
                    "oid": 123,
                    "side": "B",
                    "sz": "0.01",
                    "reduceOnly": True,
                },
            },
        ),
        (
            {},
            {
                "info": {
                    "oid": 123,
                    "side": "A",
                    "sz": "0.01",
                },
            },
        ),
        (
            {},
            {
                "status": "open",
                "info": {
                    "oid": 123,
                    "side": "B",
                    "status": "filled",
                    "sz": "0.01",
                },
            },
        ),
        (
            {},
            {
                "status": "open",
                "info": {
                    "order": {
                        "oid": 123,
                        "side": "B",
                        "sz": "0.01",
                        "reduceOnly": True,
                    },
                    "status": "open",
                },
            },
        ),
        (
            {},
            {
                "status": "open",
                "info": {
                    "order": {
                        "oid": 123,
                        "side": "B",
                        "sz": "0.01",
                    },
                    "status": "filled",
                },
            },
        ),
    ],
)
async def test_hyperliquid_ws_order_rejects_contradictory_acknowledged_semantics(
    stubbed_modules,
    record_overrides,
    order_overrides,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.stop_websocket = False
    bot._health_ws_reconnects = 0
    bot._health_rate_limits = 0
    bot._log_symbols = lambda symbols, limit=8: ",".join(symbols[:limit])
    bot._hl_note_ws_symbols_for_dex_scope = lambda _orders: None
    record = {
        "timestamp": 1,
        "exchange_id": "123",
        "side": "buy",
        "position_side": "long",
        "reduce_only": False,
        "pb_type": "entry_initial_normal_long",
        "status": "acknowledged",
    }
    record.update(record_overrides)
    bot.orders_emitted_to_exchange = [record]
    handled = []
    dirty = []
    bot.handle_order_update = lambda orders: handled.append(orders)
    bot._mark_account_critical_state_dirty = lambda **kwargs: dirty.append(kwargs)

    async def watch_orders():
        bot.stop_websocket = True
        order = {
            "id": "123",
            "symbol": "BTC/USDC:USDC",
            "side": "buy",
            "amount": 0.01,
            "info": {"oid": 123, "side": "B", "sz": "0.01"},
        }
        order.update(order_overrides)
        return [order]

    bot.ccp = types.SimpleNamespace(watch_orders=watch_orders)

    await bot.watch_orders()

    assert handled == []
    assert dirty == [
        {
            "reason": "order_ws_semantics_unavailable",
            "symbols": {"BTC/USDC:USDC"},
            "source": "hyperliquid_order_ws",
            "level": pylogging.DEBUG,
        }
    ]


@pytest.mark.asyncio
async def test_hyperliquid_already_gone_cancel_requests_full_confirmation(
    stubbed_modules, monkeypatch
):
    from live.hsl_live import Owner

    monkeypatch.setattr(Owner, "admit", lambda self, order, action=None: True)
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    markers = []

    class _AlreadyGoneCancelCCA:
        async def cancel_order(self, order_id, symbol=None, params=None):
            markers.append(("connector", order_id, symbol, params))
            assert order_id == "abc123"
            assert symbol == "BTC/USDC:USDC"
            assert params == {}
            return {
                "status": "ok",
                "response": "Order was never placed or already canceled",
            }

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.user_info = {"is_vault": False}
    bot.cca = _AlreadyGoneCancelCCA()
    bot._orchestrator_uses_realized_pnl = lambda: False
    bot.recent_order_cancellations = []
    bot.log_order_action = lambda *args, **kwargs: None
    bot._log_order_action_summary = lambda *args, **kwargs: None
    bot._emit_execution_connector_call_started_event = lambda **kwargs: markers.append(
        ("event", kwargs)
    )

    res = await bot.execute_cancellation({"id": "abc123", "symbol": "BTC/USDC:USDC"})

    assert res["status"] == "success"
    assert res["_passivbot_cancel_requires_full_authoritative_confirmation"] is True
    assert bot.did_cancel_order(res) is True
    assert [marker[0] for marker in markers] == ["event", "connector"]
    assert markers[0][1]["action"] == "cancel"
    assert markers[0][1]["connector_route"] == "hyperliquid"


@pytest.mark.asyncio
async def test_hyperliquid_combined_fetch_reused(stubbed_modules):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    import asyncio

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.quote = "USDT"
    bot.positions = {}
    bot.active_symbols = []
    bot.fetched_positions = []
    bot.coin_to_symbol = lambda c: "BTC/USDT:USDT" if c == "BTC" else c
    bot.cm = types.SimpleNamespace(get_current_close=lambda *args, **kwargs: 1.0)
    bot._hl_fetch_lock = asyncio.Lock()
    bot._hl_cache_generation = 0
    dummy = DummyCCA()
    bot.cca = dummy

    # First update_positions should fetch once, cache balance
    ok = await bot.update_positions()
    assert ok is True
    assert dummy.calls == 1
    assert bot.fetched_positions[0]["symbol"] == "BTC/USDT:USDT"

    # update_balance should reuse cached combined fetch; no new call
    ok = await bot.update_balance()
    assert ok is True
    assert dummy.calls == 1

    # Another update_positions triggers another combined fetch
    ok = await bot.update_positions()
    assert ok is True
    assert dummy.calls == 2


@pytest.mark.asyncio
async def test_hyperliquid_snapshot_helpers_return_raw_bundle_on_cold_capture(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot._hl_cache_generation = 0
    bot._last_hl_balance = None
    bot._hl_balance_consumed = True
    bot.fetched_positions = []
    bot.fetched_balance = {}

    raw_snapshot = {
        "balance": {"info": {"marginSummary": {"accountValue": 200.0}}},
        "positions": {
            "core": [{"position": {"coin": "BTC", "szi": "1.0"}}],
            "hip3": [
                {
                    "fetch_spec": {"params": {"dex": "xyz"}},
                    "response": [{"symbol": "XYZ-SP500"}],
                }
            ],
        },
    }
    normalized_positions = [
        {
            "symbol": "BTC/USDT:USDT",
            "position_side": "long",
            "size": 1.0,
            "price": 100.0,
        }
    ]

    async def fake_cached(my_gen=0):
        return raw_snapshot, normalized_positions, 190.0

    bot._get_positions_and_balance_cached = fake_cached

    raw_positions, normalized = await bot.capture_positions_snapshot()
    raw_balance, balance = await bot.capture_balance_snapshot()

    assert raw_positions == raw_snapshot["positions"]
    assert normalized == normalized_positions
    assert raw_balance == raw_snapshot["balance"]
    assert balance == 190.0


@pytest.mark.asyncio
async def test_hyperliquid_fetch_open_orders_dedupes_parallel_routes(stubbed_modules):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {
        "BTC/USDC:USDC": {"info": {}},
        "XYZ-SP500/USDC:USDC": {
            "baseName": "xyz:SP500",
            "info": {"baseName": "xyz:SP500"},
        },
    }
    bot.positions = {
        "BTC/USDC:USDC": {"long": {"size": 0.1}, "short": {"size": 0.0}},
        "XYZ-SP500/USDC:USDC": {"long": {"size": 0.1}, "short": {"size": 0.0}},
    }
    bot._hl_state_fetch_concurrency = lambda: 2
    bot._get_hl_dex_for_symbol = lambda symbol: (
        "xyz" if symbol == "XYZ-SP500/USDC:USDC" else None
    )

    class _OpenOrdersCCA:
        async def fetch_open_orders(self, symbol=None, params=None):
            if params and params.get("dex") == "xyz":
                return [
                    {
                        "id": "2",
                        "symbol": "XYZ-SP500/USDC:USDC",
                        "side": "buy",
                        "reduceOnly": False,
                        "amount": 0.003,
                        "price": 5088.8,
                        "timestamp": 2,
                    },
                    {
                        "id": "1",
                        "symbol": "BTC/USDC:USDC",
                        "side": "buy",
                        "reduceOnly": False,
                        "amount": 0.001,
                        "price": 70000.0,
                        "timestamp": 1,
                    },
                ]
            return [
                {
                    "id": "1",
                    "symbol": "BTC/USDC:USDC",
                    "side": "buy",
                    "reduceOnly": False,
                    "amount": 0.001,
                    "price": 70000.0,
                    "timestamp": 1,
                }
            ]

    bot.cca = _OpenOrdersCCA()

    orders = await bot.fetch_open_orders()

    assert [order["id"] for order in orders] == ["1", "2"]
    assert orders[0]["qty"] == pytest.approx(0.001)
    assert orders[1]["qty"] == pytest.approx(0.003)
    assert orders[0]["position_side"] == "long"
    assert orders[1]["position_side"] == "long"


def test_hyperliquid_selects_active_dex_scope_until_periodic_full_sweep(
    stubbed_modules, monkeypatch
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "baseName": "xyz:SP500",
            "info": {"baseName": "xyz:SP500"},
        },
        "XYZ-GOLD/USDC:USDC": {
            "baseName": "gold:GOLD",
            "info": {"baseName": "gold:GOLD"},
        },
    }
    bot.active_symbols = ["XYZ-SP500/USDC:USDC"]
    bot.open_orders = {}
    bot.positions = {}
    bot._hl_force_full_dex_sweep = False
    bot._hl_force_full_dex_sweep_surfaces = set()
    bot._hl_last_full_dex_sweep_ms_by_surface = {"positions": 1_000}

    monkeypatch.setattr("exchanges.hyperliquid.utc_ms", lambda: 50_000)

    dexes, full = bot._hl_select_dex_names_for_state("positions")
    assert (dexes, full) == (["xyz"], False)

    bot._hl_last_full_dex_sweep_ms_by_surface["positions"] = 0
    dexes, full = bot._hl_select_dex_names_for_state("positions")
    assert full is True
    assert dexes == ["gold", "xyz"]


def test_hyperliquid_skips_hip3_dex_queries_when_no_active_dex_until_safety_sweep(
    stubbed_modules, monkeypatch
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "baseName": "xyz:SP500",
            "info": {"baseName": "xyz:SP500"},
        },
        "PARA-TOTAL2/USDC:USDC": {
            "baseName": "para:TOTAL2",
            "info": {"baseName": "para:TOTAL2"},
        },
    }
    bot.active_symbols = []
    bot.open_orders = {}
    bot.positions = {}
    bot._hl_force_full_dex_sweep = False
    bot._hl_force_full_dex_sweep_surfaces = set()
    bot._hl_last_full_dex_sweep_ms_by_surface = {"positions": 1_000}

    monkeypatch.setattr("exchanges.hyperliquid.utc_ms", lambda: 50_000)

    dexes, full = bot._hl_select_dex_names_for_state("positions")

    assert (dexes, full) == ([], False)
    assert (
        bot._hl_last_dex_scope_summary("positions")
        == "positions_scope=active positions_dexes=0"
    )


def test_hyperliquid_ws_unknown_dex_activity_forces_full_sweep(stubbed_modules, caplog):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "baseName": "xyz:SP500",
            "info": {"baseName": "xyz:SP500"},
        },
        "XYZ-GOLD/USDC:USDC": {
            "baseName": "gold:GOLD",
            "info": {"baseName": "gold:GOLD"},
        },
    }
    bot.active_symbols = ["XYZ-SP500/USDC:USDC"]
    bot.open_orders = {}
    bot.positions = {}
    bot._hl_force_full_dex_sweep = False
    bot._hl_force_full_dex_sweep_surfaces = set()

    with caplog.at_level(pylogging.INFO):
        bot._hl_note_ws_symbols_for_dex_scope(
            [
                {
                    "symbol": "XYZ-GOLD/USDC:USDC",
                    "status": "open",
                    "side": "buy",
                    "amount": 0.1,
                }
            ]
        )

    assert bot._hl_force_full_dex_sweep_surfaces == {"open_orders", "positions"}
    assert any("forcing full hip3 sweep" in record.message for record in caplog.records)


def test_hyperliquid_unknown_dex_full_sweep_sticks_until_positions_consume_it(
    stubbed_modules, monkeypatch
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "baseName": "xyz:SP500",
            "info": {"baseName": "xyz:SP500"},
        },
        "PARA-TOTAL2/USDC:USDC": {
            "baseName": "para:TOTAL2",
            "info": {"baseName": "para:TOTAL2"},
        },
    }
    bot.active_symbols = ["XYZ-SP500/USDC:USDC"]
    bot.open_orders = {}
    bot.positions = {}
    bot._hl_force_full_dex_sweep = False
    bot._hl_force_full_dex_sweep_surfaces = {"open_orders", "positions"}
    bot._hl_last_full_dex_sweep_ms_by_surface = {}

    monkeypatch.setattr("exchanges.hyperliquid.utc_ms", lambda: 50_000)

    dexes, full = bot._hl_select_dex_names_for_state("open_orders")
    assert full is True
    assert dexes == ["para", "xyz"]
    bot._hl_mark_dex_scope_consumed("open_orders", full_sweep=True)

    assert bot._hl_force_full_dex_sweep_surfaces == {"positions"}

    dexes, full = bot._hl_select_dex_names_for_state("positions")
    assert full is True
    assert dexes == ["para", "xyz"]


def test_hyperliquid_non_unified_approved_hip3_requires_unified(stubbed_modules):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = _make_probe_bot(HyperliquidBot)
    bot._hl_user_abstraction = "dexAbstraction"
    bot._hl_unified_enabled = False
    bot.approved_coins_minus_ignored_coins = {
        "long": {"XYZ-SP500/USDC:USDC"},
        "short": set(),
    }
    bot.positions = {}
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "baseName": "xyz:SP500",
            "info": {"baseName": "xyz:SP500"},
        },
    }

    with pytest.raises(
        FatalBotException, match="require unifiedAccount or portfolioMargin mode"
    ):
        bot._assert_supported_live_state()


def test_hyperliquid_non_unified_live_hip3_state_requires_unified(stubbed_modules):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = _make_probe_bot(HyperliquidBot)
    bot._hl_user_abstraction = "dexAbstraction"
    bot._hl_unified_enabled = False
    bot.approved_coins_minus_ignored_coins = {"long": set(), "short": set()}
    bot.positions = {
        "XYZ-SP500/USDC:USDC": {
            "long": {"size": 0.002, "price": 6953.4},
            "short": {"size": 0.0, "price": 0.0},
        }
    }
    bot.open_orders = {}
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "baseName": "xyz:SP500",
            "info": {"baseName": "xyz:SP500"},
        },
    }

    with pytest.raises(FatalBotException, match="Unsupported HIP-3 state detected"):
        bot._assert_supported_live_state()


def test_hyperliquid_unified_allows_hip3_symbols(stubbed_modules):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = _make_probe_bot(HyperliquidBot)
    bot._hl_user_abstraction = "unifiedAccount"
    bot._hl_unified_enabled = True
    bot.approved_coins_minus_ignored_coins = {
        "long": {"XYZ-SP500/USDC:USDC"},
        "short": set(),
    }
    bot.positions = {
        "XYZ-SP500/USDC:USDC": {
            "long": {"size": 0.002, "price": 6953.4},
            "short": {"size": 0.0, "price": 0.0},
        }
    }
    bot.open_orders = {
        "XYZ-SP500/USDC:USDC": [
            {"id": "1", "symbol": "XYZ-SP500/USDC:USDC", "qty": 0.003, "price": 6600.0}
        ]
    }
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "baseName": "xyz:SP500",
            "info": {"baseName": "xyz:SP500"},
        },
    }

    bot._assert_supported_live_state()


def test_hyperliquid_portfolio_margin_allows_hip3_symbols(stubbed_modules):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = _make_probe_bot(HyperliquidBot)
    bot._hl_user_abstraction = "portfolioMargin"
    bot._hl_unified_enabled = True
    bot.approved_coins_minus_ignored_coins = {
        "long": {"XYZ-SP500/USDC:USDC"},
        "short": set(),
    }
    bot.positions = {}
    bot.open_orders = {}
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "baseName": "xyz:SP500",
            "info": {"baseName": "xyz:SP500"},
        },
    }

    bot._assert_supported_live_state()


@pytest.mark.asyncio
async def test_hyperliquid_combined_fetch_handles_unified_balance_payload(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    import asyncio

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.quote = "USDC"
    bot.positions = {}
    bot.active_symbols = []
    bot.fetched_positions = []
    bot.coin_to_symbol = lambda c: "BTC/USDC:USDC" if c == "BTC" else c
    bot.cm = types.SimpleNamespace(get_current_close=lambda *args, **kwargs: 1.0)
    bot._hl_fetch_lock = asyncio.Lock()
    bot._hl_cache_generation = 0
    bot.markets_dict = {
        "BTC/USDC:USDC": {"info": {}},
        "XYZ-SP500/USDC:USDC": {
            "baseName": "xyz:SP500",
            "info": {"baseName": "xyz:SP500"},
        },
    }
    bot._get_hl_dex_for_symbol = lambda symbol: (
        "xyz" if symbol == "XYZ-SP500/USDC:USDC" else None
    )
    bot._record_hl_live_margin_mode = lambda *args, **kwargs: None

    UNIFIED_TOTAL = (
        50.92373263  # unified `total[USDC]` == account equity (includes perp uPNL)
    )
    CORE_UPNL = 1.234567  # core perp uPNL, surfaced only via info.position
    HIP3_UPNL = -0.456789  # HIP-3 dex uPNL, surfaced at the CCXT top level

    class _UnifiedCCA:
        balance_calls = 0

        async def fetch_balance(self):
            self.balance_calls += 1
            return {
                "total": {"USDC": UNIFIED_TOTAL},
                "info": {
                    "balances": [
                        {
                            "coin": "USDC",
                            "hold": "6.59768",
                            "total": str(UNIFIED_TOTAL),
                        },
                    ]
                },
            }

        async def fetch_positions(self, **kwargs):
            if kwargs.get("params", {}).get("dex") == "xyz":
                return [
                    {
                        "symbol": "XYZ-SP500/USDC:USDC",
                        "side": "long",
                        "contracts": 0.002,
                        "entryPrice": 6953.4,
                        "marginMode": "cross",
                        "initialMargin": 0.69617,
                        # HIP-3 uPNL exposed at the CCXT top level (tests the primary path).
                        "unrealizedPnl": HIP3_UPNL,
                        "info": {
                            "position": {
                                "coin": "xyz:SP500",
                                "leverage": {"type": "cross"},
                                "marginUsed": "0.69617",
                            }
                        },
                    }
                ]
            return [
                {
                    "symbol": "BTC/USDC:USDC",
                    "side": "long",
                    "contracts": 0.00028,
                    "entryPrice": 74741.6,
                    "marginMode": "cross",
                    "initialMargin": 1.039948,
                    "info": {
                        "position": {
                            "coin": "BTC",
                            "leverage": {"type": "cross"},
                            "marginUsed": "1.039948",
                            # Core uPNL only under info.position (tests the fallback path).
                            "unrealizedPnl": str(CORE_UPNL),
                        }
                    },
                }
            ]

    bot.cca = _UnifiedCCA()

    raw_snapshot, positions, balance = await bot._fetch_positions_and_balance()

    # Unified `total[USDC]` is the account equity (it already includes perp uPNL for core
    # AND every HIP-3 dex). Passivbot balance must subtract all perp uPNL; with negative
    # net uPNL the corrected balance is HIGHER than the raw unified total.
    assert balance == pytest.approx(UNIFIED_TOTAL - (CORE_UPNL + HIP3_UPNL))
    assert balance == pytest.approx(50.14595463)
    assert raw_snapshot["balance_mode"] == "unified_total"
    assert {p["symbol"] for p in positions} == {"BTC/USDC:USDC", "XYZ-SP500/USDC:USDC"}
    assert any(
        p["symbol"] == "BTC/USDC:USDC" and p["margin_used"] == pytest.approx(1.039948)
        for p in positions
    )
    assert any(
        p["symbol"] == "XYZ-SP500/USDC:USDC"
        and p["margin_used"] == pytest.approx(0.69617)
        for p in positions
    )
    assert bot.cca.balance_calls == 1

    composition = bot._normalize_balance_diagnostics(raw_snapshot["balance"])

    assert composition["asset_balances"] == [
        {
            "asset": "USDC",
            "field_provenance": {"asset": "coin", "amount": "total"},
            "amount": UNIFIED_TOTAL,
        }
    ]
    assert balance == pytest.approx(50.14595463)
    assert bot.cca.balance_calls == 1


@pytest.mark.asyncio
async def test_hyperliquid_staged_balance_capture_reuses_unified_response(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    calls = {"capture": 0, "balance": 0}
    raw_balance = {"info": {"balances": [{"coin": "USDC", "total": "42.5"}]}}

    class _NoBalanceFetchCCA:
        async def fetch_balance(self):
            calls["balance"] += 1
            raise AssertionError(
                "staged diagnostics must reuse the captured balance response"
            )

    async def fake_capture_positions_balance_staged_snapshot():
        calls["capture"] += 1
        return {"balance": raw_balance}, [], 17.25

    async def passthrough_timed_fetch(_label, coro, _timings_ms):
        return await coro

    bot._capture_positions_balance_staged_snapshot = (
        fake_capture_positions_balance_staged_snapshot
    )
    bot._timed_authoritative_fetch = passthrough_timed_fetch
    bot.cca = _NoBalanceFetchCCA()

    snapshot = await bot.capture_authoritative_state_staged_snapshot({"balance"}, {})

    assert calls == {"capture": 1, "balance": 0}
    assert snapshot["balance"] == pytest.approx(17.25)
    assert snapshot["balance_composition"]["asset_balances"] == [
        {
            "asset": "USDC",
            "field_provenance": {"asset": "coin", "amount": "total"},
            "amount": 42.5,
        }
    ]


def test_hyperliquid_position_unrealized_pnl_fails_loud(stubbed_modules):
    from live.state_refresh import AuthoritativeSurfaceUnavailable

    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)

    # top-level value is preferred
    assert (
        bot._hl_position_unrealized_pnl(
            {"symbol": "BTC/USDC:USDC", "unrealizedPnl": 2.5}
        )
        == 2.5
    )
    # falls back to info.position.unrealizedPnl (string)
    assert (
        bot._hl_position_unrealized_pnl(
            {"symbol": "BTC/USDC:USDC", "info": {"position": {"unrealizedPnl": "-3.5"}}}
        )
        == -3.5
    )
    # missing uPNL must hard-fail, never silently default to 0.0 (balance is trading-critical)
    with pytest.raises(AuthoritativeSurfaceUnavailable, match="invalid_unrealized_pnl"):
        bot._hl_position_unrealized_pnl(
            {"symbol": "BTC/USDC:USDC", "info": {"position": {}}}
        )
    # non-finite uPNL must hard-fail
    with pytest.raises(AuthoritativeSurfaceUnavailable, match="invalid_unrealized_pnl"):
        bot._hl_position_unrealized_pnl(
            {"symbol": "BTC/USDC:USDC", "unrealizedPnl": float("inf")}
        )


@pytest.mark.asyncio
async def test_hyperliquid_fetch_user_abstraction_state_sets_unified_options(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.user = "hyperliquid_01"
    bot.user_info = {"wallet_address": "0xabc"}
    bot.cca = types.SimpleNamespace(
        options={},
        publicPostInfo=lambda payload: _return_async('"unifiedAccount"', payload),
    )
    bot.ccp = types.SimpleNamespace(options={})

    abstraction = await bot.fetch_user_abstraction_state()

    assert abstraction == "unifiedAccount"
    assert bot._hl_user_abstraction == "unifiedAccount"
    assert bot._hl_unified_enabled is True
    assert bot.cca.options["enableUnifiedMargin"] is True
    assert bot.ccp.options["enableUnifiedMargin"] is True


@pytest.mark.asyncio
async def test_hyperliquid_fetch_user_abstraction_state_accepts_portfolio_margin(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.user = "hyperliquid_pm"
    bot.user_info = {"wallet_address": "0xabc"}
    bot.cca = types.SimpleNamespace(
        options={},
        publicPostInfo=lambda payload: _return_async('"portfolioMargin"', payload),
    )
    bot.ccp = types.SimpleNamespace(options={})

    abstraction = await bot.fetch_user_abstraction_state()

    assert abstraction == "portfolioMargin"
    assert bot._hl_user_abstraction == "portfolioMargin"
    assert bot._hl_unified_enabled is True
    assert bot.cca.options["enableUnifiedMargin"] is True
    assert bot.ccp.options["enableUnifiedMargin"] is True


@pytest.mark.asyncio
async def test_hyperliquid_fetch_positions_balance_handles_missing_asset_positions(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    import asyncio

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.quote = "USDC"
    bot.positions = {}
    bot.active_symbols = []
    bot.fetched_positions = []
    bot.coin_to_symbol = lambda c: f"{c}/USDC:USDC"
    bot.cm = types.SimpleNamespace(get_current_close=lambda *args, **kwargs: 1.0)
    bot._hl_fetch_lock = asyncio.Lock()
    bot._hl_cache_generation = 0
    bot._hl_unified_enabled = True
    bot._get_hl_dex_for_symbol = lambda _symbol: None
    bot._fetch_hip3_positions = lambda include_raw=False: _return_async(
        ([], [], False), include_raw
    )
    bot._record_hl_live_margin_mode = lambda *args, **kwargs: None
    bot._hl_last_dex_scope_summary = (
        lambda surface: f"{surface}_scope=active {surface}_dexes=0"
    )

    class _BalanceWithoutAssetPositionsCCA:
        async def fetch_balance(self):
            return {
                "info": {
                    "marginSummary": {
                        "accountValue": "123.45",
                    }
                }
            }

        async def fetch_positions(self, **kwargs):
            return []

    bot.cca = _BalanceWithoutAssetPositionsCCA()

    raw_snapshot, positions, balance = await bot._fetch_positions_and_balance()

    assert raw_snapshot["balance_mode"] == "perp_account_value"
    assert positions == []
    assert balance == pytest.approx(123.45)


@pytest.mark.asyncio
@pytest.mark.parametrize("unified", [True, False], ids=["unified", "perp_account_value"])
async def test_hyperliquid_unchanged_decimal_balance_is_exact_across_upnl_moves(
    stubbed_modules, unified
):
    """Equity and uPNL can move together while the exact decimal balance is unchanged."""
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    import asyncio

    expected = 203108.994347
    # Each pair is an exchange equity and uPNL whose exact decimal difference is
    # `expected`. Binary subtraction of the second pair leaves 1-ULP residue.
    reads = [("203108.99434700", "0"), ("202907.33276700", "-201.66158")]
    assert float(reads[1][0]) - (0.0 + float(reads[1][1])) - 0.0 != expected

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.quote = "USDC"
    bot.positions = {}
    bot.active_symbols = []
    bot.fetched_positions = []
    bot.coin_to_symbol = lambda c: f"{c}/USDC:USDC"
    bot.cm = types.SimpleNamespace(get_current_close=lambda *args, **kwargs: 1.0)
    bot._hl_fetch_lock = asyncio.Lock()
    bot._hl_cache_generation = 0
    bot._hl_unified_enabled = unified
    bot._get_hl_dex_for_symbol = lambda _symbol: None
    bot._fetch_hip3_positions = lambda include_raw=False: _return_async(
        ([], [], False), include_raw
    )
    bot._record_hl_live_margin_mode = lambda *args, **kwargs: None
    bot._hl_last_dex_scope_summary = (
        lambda surface: f"{surface}_scope=active {surface}_dexes=0"
    )
    current = {}

    class _MovingUpnlCCA:
        async def fetch_balance(self):
            equity, upnl = current["read"]
            if unified:
                return {
                    "total": {"USDC": float(equity)},
                    "info": {"balances": [{"coin": "USDC", "total": equity}]},
                }
            return {
                "info": {
                    "marginSummary": {"accountValue": equity},
                    "assetPositions": [
                        {
                            "position": {
                                "coin": "BTC",
                                "szi": "0.01",
                                "entryPx": "70000.0",
                                "unrealizedPnl": upnl,
                                "leverage": {"type": "cross"},
                            }
                        }
                    ],
                }
            }

        async def fetch_positions(self, **kwargs):
            _, upnl = current["read"]
            return [
                {
                    "symbol": "BTC/USDC:USDC",
                    "side": "long",
                    "contracts": 0.01,
                    "entryPrice": 70000.0,
                    "marginMode": "cross",
                    "info": {"position": {"coin": "BTC", "unrealizedPnl": upnl}},
                }
            ]

    bot.cca = _MovingUpnlCCA()
    balances = []
    for read in reads:
        current["read"] = read
        raw_snapshot, _positions, balance = await bot._fetch_positions_and_balance()
        assert raw_snapshot["balance_mode"] == (
            "unified_total" if unified else "perp_account_value"
        )
        balances.append(balance)

    assert balances == [expected, expected]


def test_hyperliquid_unified_balance_missing_quote_total_raises(stubbed_modules):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.quote = "USDC"

    with pytest.raises((KeyError, ValueError, TypeError)):
        bot._hl_extract_unified_total(
            {
                "info": {
                    "balances": [
                        {"coin": "USDC", "hold": "0.0"},
                    ]
                }
            }
        )


@pytest.mark.asyncio
async def test_hyperliquid_refresh_and_log_user_abstraction_logs_initial_and_change(
    stubbed_modules, caplog
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.user = "hyperliquid_01"
    bot.user_info = {"wallet_address": "0xabc"}
    responses = iter(['"disabled"', '"unifiedAccount"'])

    async def _public_post_info(_payload):
        return next(responses)

    bot.cca = types.SimpleNamespace(options={}, publicPostInfo=_public_post_info)
    bot.ccp = types.SimpleNamespace(options={})

    with caplog.at_level(pylogging.INFO):
        first = await bot.refresh_and_log_user_abstraction_state()
        second = await bot.refresh_and_log_user_abstraction_state()

    assert first == "disabled"
    assert second == "unifiedAccount"
    assert bot._hl_last_logged_user_abstraction == "unifiedAccount"
    assert "[account] Hyperliquid abstraction=disabled | unified=no" in caplog.text
    assert (
        "[account] Hyperliquid abstraction changed disabled -> unifiedAccount | unified=yes"
        in caplog.text
    )


def _make_probe_bot(HyperliquidBot):
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.quote = "USDC"
    bot.coin_overrides = {}
    bot.balance_override = None
    bot.balance_hysteresis_snap_fraction = 0.02
    bot.previous_hysteresis_balance = 51.194323
    bot.balance_raw = 51.194323
    bot.balance = 51.194323
    bot._exchange_reported_balance_raw = 51.194323
    bot.c_mults = {
        "XYZ-SP500/USDC:USDC": 1.0,
        "BTC/USDC:USDC": 1.0,
    }
    bot._get_hl_dex_for_symbol = lambda symbol: (
        "xyz" if symbol == "XYZ-SP500/USDC:USDC" else None
    )
    bot._requires_isolated_margin = lambda symbol: False
    bot._get_margin_mode_for_symbol = lambda symbol: "cross"
    bot._calc_leverage_for_symbol = lambda symbol: (
        20 if symbol in {"XYZ-SP500/USDC:USDC", "BTC/USDC:USDC"} else 5
    )
    bot.fetched_positions = []
    bot.open_orders = {}
    bot.stop_signal_received = False
    return bot


def _pb_order_id(type_hex: str = "0000") -> str:
    return f"pb-0x{type_hex}-test"


async def _return_async(value, _payload):
    return value


@pytest.mark.asyncio
async def test_update_open_orders_suppresses_missing_log_for_exact_recent_bot_cancel(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = _make_probe_bot(HyperliquidBot)
    bot.open_orders = {
        "BTC/USDC:USDC": [
            {
                "id": "1",
                "symbol": "BTC/USDC:USDC",
                "side": "buy",
                "position_side": "long",
                "qty": 0.00042,
                "amount": 0.00042,
                "price": 69257.0,
                "timestamp": 1,
                "reduce_only": False,
                "clientOrderId": _pb_order_id(),
            }
        ]
    }
    bot.recent_order_cancellations = [
        {
            "id": "1",
            "symbol": "BTC/USDC:USDC",
            "side": "buy",
            "position_side": "long",
            "qty": 0.00042,
            "amount": 0.00042,
            "price": 69257.0,
            "timestamp": 1,
            "reduce_only": False,
            "clientOrderId": _pb_order_id(),
            "execution_timestamp": 1_000_000,
        }
    ]
    seen = []

    async def fake_fetch_open_orders():
        return []

    async def fail_update_positions_and_balance():
        raise AssertionError(
            "should not schedule positions refresh for confirmed bot cancel"
        )

    bot.fetch_open_orders = fake_fetch_open_orders
    bot.handle_balance_update = lambda source="REST": None
    bot.update_positions_and_balance = fail_update_positions_and_balance
    bot.order_was_recently_cancelled = lambda order: 0.0
    bot.log_order_action = lambda order, action, source, **kwargs: seen.append(
        (action, kwargs)
    )
    import passivbot as pb_mod

    original_utc_ms = pb_mod.utc_ms
    pb_mod.utc_ms = lambda: 1_060_000
    try:
        ok = await bot.update_open_orders()
    finally:
        pb_mod.utc_ms = original_utc_ms
    assert ok is True
    assert [action for action, _kwargs in seen] == ["removed order"]
    assert seen[0][1].get("context") == "bot_cancel_confirmed"


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_hyperliquid_publishes_final_balance_once(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = _make_probe_bot(HyperliquidBot)
    bot.config = {
        "live": {},
        "bot": {
            side: {
                "risk_entry_cooldown_minutes": 0.0,
                "entry_cooldown_min_duration_minutes": 0.0,
                "entry_cooldown_max_duration_minutes": None,
                "entry_cooldown_weights_minutes": {"exposure_ratio": 0.0, "adverse_directionality": 0.0},
            }
            for side in ("long", "short")
        },
    }
    bot.exchange = "hyperliquid"
    bot.active_symbols = []
    bot.positions = {}
    bot.fetched_positions = []
    bot.fetched_open_orders = []
    bot.state_change_detected_by_symbol = set()
    bot.execution_scheduled = False
    bot.recent_order_cancellations = []
    bot.previous_hysteresis_balance = 0.0
    bot.balance_raw = 0.0
    bot.balance = 0.0
    bot._exchange_reported_balance_raw = 0.0
    seen_sources = []
    seen = {}

    async def fake_capture_positions_balance_staged_snapshot():
        return (
            {"raw": "snapshot"},
            [
                {
                    "symbol": "XYZ-SP500/USDC:USDC",
                    "position_side": "long",
                    "size": 0.002,
                    "price": 6813.8,
                    "margin_used": 0.68139,
                }
            ],
            50.499284,
        )

    async def fake_fetch_open_orders():
        return [
            {
                "id": "1",
                "symbol": "XYZ-SP500/USDC:USDC",
                "qty": 0.002,
                "amount": 0.002,
                "price": 5110.7,
                "timestamp": 1,
                "reduce_only": False,
                "clientOrderId": _pb_order_id(),
            }
        ]

    async def fake_log_position_changes(*args, **kwargs):
        del args, kwargs
        seen["balance_raw_when_logged"] = bot.balance_raw

    async def fake_handle_balance_update(source="REST"):
        seen_sources.append(source)

    async def fake_update_pnls(**_kwargs):
        return True

    bot._capture_positions_balance_staged_snapshot = (
        fake_capture_positions_balance_staged_snapshot
    )
    bot.fetch_open_orders = fake_fetch_open_orders
    bot.update_pnls = fake_update_pnls
    bot.log_position_changes = fake_log_position_changes
    bot.handle_balance_update = fake_handle_balance_update
    bot.order_matches_bot_cancellation = lambda order: False
    bot.order_was_recently_cancelled = lambda order: 0.0
    bot.log_order_action = lambda *args, **kwargs: None

    bot._begin_authoritative_refresh_epoch()
    ok = await bot._refresh_authoritative_state_staged()

    expected_balance = 50.499284
    assert ok is True
    assert bot.balance_raw == pytest.approx(expected_balance)
    assert bot.balance == pytest.approx(expected_balance)
    assert seen["balance_raw_when_logged"] == pytest.approx(expected_balance)
    assert seen_sources == ["REST"]
    assert bot.open_orders["XYZ-SP500/USDC:USDC"][0]["id"] == "1"


@pytest.mark.asyncio
async def test_hyperliquid_open_orders_refresh_does_not_republish_same_hip3_effective_balance(
    stubbed_modules,
):
    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = _make_probe_bot(HyperliquidBot)
    seen_sources = []
    bot.fetched_positions = []
    bot.open_orders = {
        "BTC/USDC:USDC": [
            {
                "id": "1",
                "symbol": "BTC/USDC:USDC",
                "qty": 0.002,
                "amount": 0.002,
                "price": 5110.7,
                "timestamp": 1,
                "reduce_only": False,
                "clientOrderId": _pb_order_id(),
            }
        ]
    }
    bot.balance_raw = 50.499284
    bot.balance = bot.balance_raw
    bot._exchange_reported_balance_raw = 50.499284

    async def fake_fetch_open_orders():
        return [
            {
                "id": "1",
                "symbol": "BTC/USDC:USDC",
                "qty": 0.002,
                "amount": 0.002,
                "price": 5110.7,
                "timestamp": 1,
                "reduce_only": False,
                "clientOrderId": _pb_order_id(),
            }
        ]

    async def fake_handle_balance_update(source="REST"):
        seen_sources.append(source)

    bot.fetch_open_orders = fake_fetch_open_orders
    bot.handle_balance_update = fake_handle_balance_update
    bot.order_was_recently_cancelled = lambda order: False
    bot.log_order_action = lambda *args, **kwargs: None

    ok = await bot.update_open_orders()

    assert ok is True
    assert seen_sources == []
    assert bot.balance_raw == pytest.approx(50.499284)


@pytest.mark.asyncio
@pytest.mark.parametrize("unified", [True, False])
async def test_hyperliquid_protective_positions_do_not_consume_balance(
    stubbed_modules, unified
):
    from unittest.mock import AsyncMock

    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot._hl_unified_enabled = unified
    core_symbol = "BTC/USDC:USDC"
    hip3_symbol = "XYZ-SP500/USDC:USDC"
    bot.cca = types.SimpleNamespace(
        fetch_balance=AsyncMock(
            side_effect=AssertionError("balance must not be fetched")
        ),
        fetch_positions=AsyncMock(
            return_value=[
                {
                    "symbol": core_symbol,
                    "contracts": 2.0,
                    "side": "short",
                    "entryPrice": 100.0,
                }
            ]
        ),
    )
    hip3_position = {
        "symbol": hip3_symbol,
        "position_side": "long",
        "size": 1.0,
        "price": 50.0,
    }
    bot._fetch_hip3_positions = AsyncMock(return_value=[hip3_position])
    bot.fetch_open_orders = AsyncMock(return_value=[])
    bot._get_hl_dex_for_symbol = lambda symbol: "xyz" if symbol == hip3_symbol else ""
    bot._record_hl_live_margin_mode = lambda *args: None
    bot._preserve_position_timing = lambda *args: None

    async def timed(_label, coro, _timings):
        return await coro

    bot._timed_authoritative_fetch = timed
    snapshot = await bot.capture_authoritative_state_staged_snapshot(
        {"positions", "open_orders"}, {}
    )
    assert "balance" not in snapshot
    assert [(p["symbol"], p["size"]) for p in snapshot["positions"]] == [
        (core_symbol, -2.0),
        (hip3_symbol, 1.0),
    ]
    bot.cca.fetch_balance.assert_not_awaited()
    bot.cca.fetch_positions.assert_awaited_once_with()
    bot._fetch_hip3_positions.assert_awaited_once_with()
    bot.fetch_open_orders.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_hyperliquid_protective_positions_propagate_partial_failure(
    stubbed_modules,
):
    from unittest.mock import AsyncMock

    HyperliquidBot = importlib.import_module("exchanges.hyperliquid").HyperliquidBot
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.cca = types.SimpleNamespace(fetch_positions=AsyncMock(return_value=[]))
    bot._fetch_hip3_positions = AsyncMock(side_effect=OSError("dex unavailable"))
    with pytest.raises(OSError, match="dex unavailable"):
        await bot._fetch_protective_positions()
