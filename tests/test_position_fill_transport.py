"""No network: execute the real CCXT queue or fake exchange transport boundary."""

import asyncio
from types import SimpleNamespace
import pytest
from live import position_fill_sync as syncmod, hsl_live, executor
from ccxt.async_support.base.exchange import Exchange
from exchanges.fake import FakeCCXTClient
from test_fake_exchange import _scenario


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "cancel"])
@pytest.mark.parametrize("transport", ["ccxt", "fake", "bitunix"])
@pytest.mark.parametrize("blocker", ["position_fill_settling", "stale_plan"])
async def test_change_during_connector_queue_defers_at_transport(
    action, transport, blocker, monkeypatch
):
    key = ("BTC/USDT:USDT", "long")
    sync = syncmod.PositionFillSync(lambda: 0.0)
    sync.observe({key: (0.0, 0.0)})
    entered, release = asyncio.Event(), asyncio.Event()
    sent = []

    async def wait(*args, **kwargs):
        entered.set()
        await release.wait()

    if transport == "ccxt":
        client = Exchange({"enableRateLimit": True})
        client.throttle = wait
        client.sign = lambda *a, **kw: dict(
            url="https://offline.invalid", method="POST", headers={}, body=None
        )

        async def fetch(*args, **kwargs):
            sent.append("transport")
            return {}

        client.fetch = fetch

        async def submit():
            return await client.fetch2("orders")

    elif transport == "bitunix":
        from exchanges.bitunix import BitunixClient

        client = BitunixClient()
        client._throttle = wait

        class Session:
            def request(self, *args, **kwargs):
                sent.append("transport")
                raise AssertionError("must defer before HTTP submission")

        async def session():
            return Session()

        client._get_session = session

        async def submit():
            return await client._request("POST", "/offline-test")

    else:
        client = FakeCCXTClient(_scenario(), quote="USDT")
        existing = await client.create_order(
            key[0], "limit", "buy", 1.0, 50.0, {"positionSide": "LONG"}
        )
        before = client.export_state()

        async def submit():
            await wait()
            if action == "create":
                return await client.create_order(
                    key[0], "market", "buy", 1.0, 100.0, {"positionSide": "LONG"}
                )
            return await client.cancel_order(existing["id"], key[0])

    from live.create_failure_guard import CreateFailureGuard

    guard = CreateFailureGuard()
    bot = SimpleNamespace(
        cca=client, _position_fill_sync=sync,
        config={"bot": {"portfolio": {"risk": {"hsl": {"scope": "coin"}}}}},
        _create_failure_guard=guard,
        _orchestrator_uses_realized_pnl=lambda: False,
    )

    plan_is_current = True
    owner = SimpleNamespace(
        _write_lock=asyncio.Lock(), admit=lambda order, action=None: plan_is_current
    )
    monkeypatch.setattr(hsl_live, "owner", lambda bot: owner)
    confirmations = []
    bot._request_authoritative_confirmation = confirmations.append
    ownership, cancellations, events = [], [], []
    bot.add_to_recent_order_cancellations = cancellations.append
    bot.log_order_action = lambda *a, **kw: None
    bot._log_order_action_summary = lambda *a, **kw: None
    callbacks = SimpleNamespace(
        _record_emitted_order_custom_id=lambda bot, order, **kw: ownership.append(
            order
        ),
        _record_order_churn_allowance_attempts=lambda *a, **kw: None,
        _emit_execution_order_event=lambda *a, **kw: events.append(kw),
    )
    monkeypatch.setattr(executor, "_pb_attr", lambda name: callbacks)

    @hsl_live.connector_write(action)
    async def write(bot, order):
        if action == "create":
            executor.record_create_connector_admission(bot, order)
        return await submit()

    task = asyncio.create_task(write(bot, dict(symbol=key[0], position_side=key[1])))
    await asyncio.wait_for(entered.wait(), 1.0)
    if blocker == "position_fill_settling":
        sync.observe({key: (1.0, 100.0)})
    else:
        plan_is_current = False
    if transport == "ccxt":
        # The ContextVar must not gate unrelated reads on the same client.
        await client.fetch("offline read")
        assert sent == ["transport"]
        sent.clear()
    release.set()
    result = await asyncio.wait_for(task, 1.0)
    assert isinstance(
        result,
        (
            executor.DeferredOrderCreation
            if action == "create"
            else executor.DeferredOrderCancellation
        ),
    )
    assert not sent
    assert not ownership and not cancellations and not events
    assert not confirmations
    assert not guard.in_flight and guard.failures == 0
    assert syncmod._write_context.get() is None
    if transport == "fake":
        after = client.export_state()
        assert after["positions"] == before["positions"]
        assert after["fills"] == before["fills"]
        assert after["open_orders"] == before["open_orders"]
    if transport == "ccxt":
        await client.close()


@pytest.mark.asyncio
async def test_fake_runner_settles_without_waiting_on_frozen_market_clock():
    from tools.run_fake_live import _install_runtime_overrides

    calls = []

    class Bot:
        config = {"live": {}}
        cca = FakeCCXTClient(_scenario(), quote="USDT")

        def _record_authoritative_surface(self, *args):
            raise AssertionError("clock-only fixture must not acquire account snapshots")

        async def update_pnls(self, **kwargs):
            calls.append(syncmod.state(self).clock())
            return True

    bot = Bot()
    _install_runtime_overrides(bot, {})
    gate = syncmod.state(bot)
    key = ("BTC/USDT:USDT", "long")
    gate.observe({key: (0.0, 0.0)})
    gate.observe({key: (1.0, 100.0)})
    changed = gate.clock()
    market_time = bot.cca.now_ms
    assert await asyncio.wait_for(bot.update_pnls(), 1.0)
    assert calls == [changed + 5.0]
    assert bot.cca.now_ms == market_time


def test_submission_bookkeeping_waits_for_write_and_survives_ambiguous_retry():
    from ccxt.base.errors import NetworkError

    gate = syncmod.PositionFillSync(lambda: 0.0)
    key = ("BTC/USDT:USDT", "long")
    gate.observe({key: (0.0, 0.0)})
    bot = SimpleNamespace(
        cca=SimpleNamespace(_position_fill_transport_guard=True),
        _position_fill_sync=gate,
        config={"bot": {"portfolio": {"risk": {"hsl": {"scope": "coin"}}}}},
    )
    calls = []
    with syncmod.connector_context(bot, dict(symbol=key[0], position_side=key[1])):
        assert syncmod.defer_submission(lambda: calls.append("submitted"))
        syncmod.check_transport_admission(is_write=False)
        assert calls == []  # Connector preflight reads do not establish ownership.
        syncmod.check_transport_admission()
        syncmod.check_transport_admission()  # Retries do not duplicate provenance.
        assert calls == ["submitted"]
        gate.observe({key: (1.0, 100.0)})
        with pytest.raises(NetworkError, match="submitted request retry"):
            syncmod.check_transport_admission()
        assert calls == ["submitted"]
    assert syncmod._write_context.get() is None


@pytest.mark.parametrize(
    "url,method,body,expected",
    [
        ("https://api.hyperliquid.xyz/exchange", "GET", None, False),
        ("https://api.hyperliquid.xyz/exchange", None, None, False),
        ("https://api.hyperliquid.xyz/info", "POST", '{"type":"userAbstraction"}', False),
        ("https://api.hyperliquid.xyz/info/", "post", '{"type":"userAbstraction"}', False),
        ("https://proxy.example.com/hl/info/", "POST", '{"type":"allMids"}', False),
        ("https://api.hyperliquid.xyz/info?foo=1", "POST", '{"type":"allMids"}', False),
        (
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            '{"action":{"type":"approveBuilderFee","builder":"0x1"}}',
            False,
        ),
        (
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            b'{"action":{"type":"approveBuilderFee","builder":"0x1"}}',
            False,
        ),
        (
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            bytearray(b'{"action":{"type":"approveBuilderFee","builder":"0x1"}}'),
            False,
        ),
        (
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            {"action": {"type": "setReferrer", "code": "CCXT1"}},
            False,
        ),
        ("https://api.hyperliquid.xyz/exchange", "POST", '{"action":{"type":"order"}}', True),
        ("https://proxy.example.com/hl/exchange/", "post", '{"action":{"type":"order"}}', True),
        ("https://api.hyperliquid.xyz/exchange", "POST", '{"action":{"type":"cancel"}}', True),
        (
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            '{"action":{"type":"cancelByCloid"}}',
            True,
        ),
        ("https://api.hyperliquid.xyz/exchange", "POST", '{"action":{"type":"modify"}}', True),
        (
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            '{"action":{"type":"batchModify"}}',
            True,
        ),
        (
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            '{"action":{"type":"scheduleCancel"}}',
            True,
        ),
        # Fail safe to True for unknown actions, malformed JSON/UTF-8/URLs, or unknown endpoints.
        (
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            '{"action":{"type":"unknownAction"}}',
            True,
        ),
        ("https://api.hyperliquid.xyz/exchange", "POST", "not-json", True),
        ("https://api.hyperliquid.xyz/exchange", "POST", b"\xff\xfe", True),
        ("https://api.hyperliquid.xyz/exchange", "POST", None, True),
        ("https://api.hyperliquid.xyz/exchange", "POST", '["not-a-dict"]', True),
        ("https://api.hyperliquid.xyz/exchange", "POST", '{"action":"bad"}', True),
        ("https://api.hyperliquid.xyz/other", "POST", '{"action":{"type":"approveBuilderFee"}}', True),
        ("https://[::1", "POST", '{"action":{"type":"approveBuilderFee"}}', True),
        ("https://[::1", "GET", None, False),
    ],
)
def test_hyperliquid_transport_write_classification(url, method, body, expected):
    from exchanges.hyperliquid import HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    assert bot._is_transport_write_request(url=url, method=method, body=body) is expected


@pytest.mark.asyncio
async def test_hyperliquid_preflight_posts_do_not_block_unstuck_close_order(caplog):
    import json
    import logging
    from ccxt.base.errors import NetworkError
    from exchanges.hyperliquid import HyperliquidBot
    from live import realized_close_admission as admission

    order = {
        "symbol": "BTC/USDC:USDC",
        "position_side": "long",
        "side": "sell",
        "qty": 1.0,
        "price": 99.0,
        "reduce_only": True,
        "type": "limit",
        "custom_id": "hl-unstuck-1",
        "pb_order_type": "close_unstuck_long",
    }
    sent_requests = []

    class DummyClient:
        async def fetch(self, url, method="GET", headers=None, body=None):
            sent_requests.append((method, url, body))
            return {"status": "ok"}

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.cca = DummyClient()
    bot.config = {"bot": {"portfolio": {"risk": {"hsl": {"scope": "coin"}}}}}
    bot._position_fill_sync = syncmod.PositionFillSync(lambda: 0.0)
    bot._position_fill_sync.observe({(order["symbol"], order["position_side"]): (1.0, 100.0)})
    bot._loss_gate_enabled = lambda: False
    bot._create_failure_guard = SimpleNamespace()
    bot._current_planning_snapshot = SimpleNamespace(
        symbols=(order["symbol"],), invalid_details=lambda *, now_ms: []
    )
    bot._pnls_manager = SimpleNamespace(get_events=lambda start_ms, end_ms: [])
    bot._realized_loss_memory_diagnostics = {"now": 1_000}
    bot.open_orders = {}
    bot.balance_raw = 1000.0
    bot.get_exchange_time = lambda: 1_000
    bot.live_value = lambda key: {
        "time_in_force": "post_only",
        "order_match_tolerance_fraction": 0.01,
    }[key]
    bot.n_decimal_places = 6
    bot.n_significant_figures = 5
    bot.price_steps = {order["symbol"]: 0.1}
    admission.bind(
        bot,
        {
            "global": {
                "loss_gate_enabled": False,
                "loss_gate_max_drawdown_fraction": None,
                "realized_pnl_drawdown": 0.0,
                "limit_orders_post_only": True,
                "auto_unstuck_allowed": True,
            },
            "balance_raw": 1000.0,
            "symbols": [
                {
                    "symbol": order["symbol"],
                    "symbol_idx": 0,
                    "exchange": {
                        "qty_step": 0.1,
                        "price_step": 0.1,
                        "min_qty": 0.1,
                        "min_cost": 0.0,
                        "c_mult": 1.0,
                        "maker_fee_fraction": 0.0,
                        "taker_fee_fraction": 0.0,
                    },
                    "order_book": {"bid": 98.0, "ask": 102.0},
                    "long": {"position": {"size": 5.0, "price": 100.0}},
                    "short": {"position": {"size": 0.0, "price": 0.0}},
                }
            ],
        },
        [
            {
                "outcome": "admitted",
                "symbol_idx": 0,
                "pside": "long",
                "order_type": "close_unstuck_long",
                "final_qty": 1.0,
                "price": 99.0,
                "execution_type": "limit",
                "estimated_loss": 1.0,
            }
        ],
        bot._current_planning_snapshot,
    )

    submitted_at = []
    with syncmod.connector_context(
        bot,
        order,
        "create",
        recheck=lambda current: admission.permits(bot, current),
    ) as transport:
        assert syncmod.defer_submission(
            lambda: (
                submitted_at.append(len(sent_requests)),
                admission.submitted(bot, order),
            )
        )
        # Simulate CCXT initialize_client() preflight POSTs before the actual order POST.
        await bot.cca.fetch(
            "https://api.hyperliquid.xyz/info",
            "POST",
            {},
            json.dumps({"type": "userAbstraction"}),
        )
        await bot.cca.fetch(
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            {},
            json.dumps({"action": {"type": "setReferrer", "code": "CCXT1"}}),
        )
        await bot.cca.fetch(
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            {},
            json.dumps({"action": {"type": "approveBuilderFee", "builder": "0x1"}}),
        )
        assert not transport.submitted
        assert submitted_at == []
        assert admission.permits(bot, order)

        # Now the actual order POST must succeed and trigger submission bookkeeping once.
        await bot.cca.fetch(
            "https://api.hyperliquid.xyz/exchange",
            "POST",
            {},
            json.dumps({"action": {"type": "order", "orders": []}}),
        )
        assert transport.submitted
        assert submitted_at == [3]
        assert not admission.permits(bot, order)

        # A subsequent retry of an order POST after submission must emit a structured event
        # and raise NetworkError.
        emitted_events = []

        def fake_emit(event_type, **kwargs):
            emitted_events.append((event_type, kwargs))
            return {"event_type": event_type, **kwargs}

        bot._emit_live_event = fake_emit
        with pytest.raises(
            NetworkError, match="current write admission deferred a submitted request retry"
        ):
            await bot.cca.fetch(
                "https://api.hyperliquid.xyz/exchange",
                "POST",
                {},
                json.dumps({"action": {"type": "order", "orders": []}}),
            )
        assert len(emitted_events) == 1
        ev_type, ev_kwargs = emitted_events[0]
        assert ev_type == "execution.ambiguous"
        assert ev_kwargs["reason_code"] == "transport_write_retry_deferred"
        assert ev_kwargs["status"] == "deferred"
        assert ev_kwargs["data"]["request"] == "POST /exchange"
        assert ev_kwargs["data"]["symbol"] == order["symbol"]
        assert ev_kwargs["data"]["position_side"] == "long"
        assert ev_kwargs["data"]["action"] == "create"
    assert len(sent_requests) == 4


@pytest.mark.asyncio
async def test_guarded_fetch_malformed_url_and_classifier_fail_safe(caplog):
    import logging
    from ccxt.base.errors import NetworkError

    seen = []

    class DummyClient:
        async def fetch(self, url, method="GET", headers=None, body=None):
            seen.append((method, url))
            return {"ok": True}

    cfg = {"bot": {"portfolio": {"risk": {"hsl": {"scope": "coin"}}}}}
    order = {"symbol": "BTC/USDT:USDT", "position_side": "long"}
    bot = SimpleNamespace(
        cca=DummyClient(),
        config=cfg,
        _position_fill_sync=syncmod.PositionFillSync(lambda: 0.0),
    )

    # Default bot (no custom classifier): POST counts as a write.
    with syncmod.connector_context(bot, order, "create") as transport:
        await bot.cca.fetch("https://api.example.com/order", "POST", {}, "{}")
        assert transport.submitted

    # Outside a write context, malformed URLs pass straight through without raising.
    await bot.cca.fetch("https://[::1", "GET")
    assert seen[-1] == ("GET", "https://[::1")

    # Inside a write context, a malformed URL fails safe to write and logs verb-only summary.
    allow = [True]
    with syncmod.connector_context(bot, order, "create", recheck=lambda _: allow[0]) as transport:
        await bot.cca.fetch("https://[::1", "POST")
        assert transport.submitted
        allow[0] = False
        with caplog.at_level(logging.WARNING):
            with pytest.raises(NetworkError, match="submitted request retry"):
                await bot.cca.fetch("https://[::1", "POST")
    assert any(
        "transport write retry deferred after submission" in rec.message
        and "request=POST" in rec.message
        for rec in caplog.records
    )

    # A classifier raising fails safe to is_write=True and emits a structured live event.
    classifier_events = []
    bot_raising = SimpleNamespace(
        cca=DummyClient(),
        config=cfg,
        _position_fill_sync=syncmod.PositionFillSync(lambda: 0.0),
        _is_transport_write_request=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        _emit_live_event=lambda event_type, **kwargs: (
            classifier_events.append((event_type, kwargs)) or {"event_type": event_type}
        ),
    )
    with syncmod.connector_context(bot_raising, order, "create") as transport:
        await bot_raising.cca.fetch("https://api.example.com/info", "POST")
        assert transport.submitted
    assert len(classifier_events) == 1
    ev_type, ev_kwargs = classifier_events[0]
    assert ev_type == "execution.ambiguous"
    assert ev_kwargs["reason_code"] == "transport_write_classifier_failed"
    assert ev_kwargs["data"]["error_type"] == "RuntimeError"
    assert ev_kwargs["data"]["request"] == "POST /info"
    assert ev_kwargs["data"]["fallback"] == "treat_as_write"

    bot_none = SimpleNamespace(
        cca=DummyClient(),
        config=cfg,
        _position_fill_sync=syncmod.PositionFillSync(lambda: 0.0),
        _is_transport_write_request=lambda **kwargs: None,
    )
    with syncmod.connector_context(bot_none, order, "create") as transport:
        await bot_none.cca.fetch("https://api.example.com/info", "POST")
        assert transport.submitted
