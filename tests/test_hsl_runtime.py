"""Current live observations through the real shared native evaluator, offline."""

from hsl_fixture import set_risk_memory_spans

from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def require_real_passivbot_rust_module():
    import passivbot_rust as pbr

    assert not getattr(pbr, "__is_stub__", False)
    assert hasattr(pbr, "hsl_v9_evaluate"), "rebuild the source-matched Rust extension"
    return pbr

from config import prepare_config
from config.hsl import generated_template
from config.schema import get_expanded_config_prototype
from live.freshness import FreshnessLedger
from live.hsl_candles import Sources, Failure
from live.hsl_continuity import ScopeReplay
from live.hsl_inputs import capture_candles
from live.hsl_runtime import capture, evaluate, InvalidHslOutput, observe_open_orders
from live.hsl_runtime import history_start_ms
from live.market_snapshot import MarketSnapshot
from test_hsl_inputs import event

NOW = 1_800_000_000_000
SYMBOL = "TEST/USDT:USDT"


def test_open_order_fingerprint_preserves_facts_and_ignores_row_order():
    first = {
        "id": 1, "qty": 1.0, "filled": -0.0, "timestamp": NOW,
        "info": {"orderId": ["first", 1], "tradeQty": "0", "ignored": "old"},
    }
    second = {"id": "second", "reduce_only": True, "info": {}}
    account = SimpleNamespace(open_orders={SYMBOL: [first, second, first.copy()]})
    baseline = observe_open_orders(account)
    reordered = {**first, "info": {"tradeQty": "0", "orderId": ["first", 1], "ignored": "new"}}
    account.open_orders[SYMBOL] = [second, reordered, first.copy()]
    assert observe_open_orders(account) == baseline
    for changed in (
        {**reordered, "qty": 1},
        {**reordered, "filled": 0.0},
        {**reordered, "info": {**reordered["info"], "tradeQty": "1"}},
    ):
        account.open_orders[SYMBOL][1] = changed
        assert observe_open_orders(account) != baseline
    account.open_orders[SYMBOL] = [second, reordered]
    assert observe_open_orders(account) != baseline
    # Non-finite values stay deterministically fingerprinted (never raising
    # account-wide) so per-symbol reconciler validation can isolate them.
    account.open_orders[SYMBOL] = [{**first, "filled": float("nan")}]
    nan_receipt = observe_open_orders(account)
    assert nan_receipt == observe_open_orders(account)
    assert nan_receipt != baseline
    account.open_orders[SYMBOL] = [{**first, "filled": float("inf")}]
    assert observe_open_orders(account) != nan_receipt


def bot(mode="coin", *, side="long", events=()):
    config = generated_template(get_expanded_config_prototype(), mode)
    set_risk_memory_spans(config, 288.0)
    for pside in ("long", "short"):
        config["bot"][pside]["risk"]["hsl"].update(
            enabled=pside == side,
            drawdown_threshold_fraction=0.05,
            # Availability/admission fixtures use an unsmoothed one-minute
            # policy; dedicated bootstrap fixtures exercise very slow spans.
            drawdown_fraction_ema_span_minutes=1.0,
        )
        config["bot"][pside]["risk"]["max_positions"] = 1
    if mode == "portfolio":
        config["bot"]["portfolio"]["risk"]["hsl"].update(config["bot"][side]["risk"]["hsl"])
        config["bot"]["portfolio"]["risk"]["hsl"]["panic_close_order_type"] = "market"
        for pside in ("long", "short"):
            config["bot"][pside]["risk"]["hsl"]["enabled"] = False
            config["bot"][pside]["risk"]["max_positions"] = 0
            config["bot"][pside]["risk"]["total_wallet_exposure_limit_ratio"] = 0
    config = prepare_config(config, verbose=False, target="canonical", runtime=None)
    ledger = FreshnessLedger(now_ms=NOW)
    for surface in ("balance", "positions"):
        ledger.stamp(surface, now_ms=NOW - 200)
    positions = {
        SYMBOL: {
            pside: dict(
                size=(10.0 if side == "long" else -10.0) if side == pside else 0.0,
                price=100.0 if side == pside else 0.0,
            )
            for pside in ("long", "short")
        }
    }
    value = SimpleNamespace(
        config=config,
        positions=positions,
        open_orders={},
        inverse=False,
        coin_overrides={},
        c_mults={SYMBOL: 1.0},
        qty_steps={SYMBOL: 0.1},
        _ensure_freshness_ledger=lambda: ledger,
        get_raw_balance=lambda: 1000.0,
        get_hysteresis_snapped_balance=lambda: 1000.0,
        _pnls_manager=SimpleNamespace(
            get_events=lambda *, start_ms: [
                e for e in events if e.timestamp >= start_ms
            ]
        ),
    )
    value.bot_value = lambda side, key: config["bot"][side]["risk"][
        "max_positions" if key == "n_positions" else key
    ]
    value.bp = lambda side, key, symbol: config["bot"][side]["risk"]["hsl"][
        key.removeprefix("hsl_")
    ]
    return value


def quotes(side="long"):
    price = 90.0 if side == "long" else 110.0
    return {SYMBOL: MarketSnapshot(SYMBOL, price, price, price, NOW - 100, "fake")}


def run(value, marks=None, sources=None, **changes):
    kwargs = dict(
        symbols={"long": [SYMBOL], "short": [SYMBOL]},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    kwargs.update(changes)
    if isinstance(kwargs["symbols"], list):
        kwargs["symbols"] = {side: kwargs["symbols"] for side in ("long", "short")}
    requests, unavailable = capture(
        value, quotes() if marks is None else marks, sources or {}, **kwargs
    )
    return evaluate(requests), unavailable


def test_live_capture_budget_metadata_matches_strict_default_json():
    value = bot()
    value.config["bot"]["long"]["risk"]["hsl"]["scale_budget_with_excess_allowance"] = True
    requests, unavailable = capture(
        value, quotes(), {}, symbols={"long": [SYMBOL], "short": []},
        now_ms=NOW, utc_now_ms=NOW, max_current_age_ms=10_000,
    )
    assert not unavailable
    [request] = requests
    payload = json.loads(request.metadata)
    expected_keys = (
        "snapshot", "slots", "memory_ema_span_minutes", "drawdown_fraction_ema_span_minutes",
        "drawdown_threshold_fraction", "cooldown_ms", "scale_budget_with_excess_allowance",
        "exposure_budget", "budget_observations", "invalidated_price_symbols",
    )
    assert tuple(payload) == expected_keys
    assert payload["exposure_budget"] is not None
    assert all(row["exposure_budget"] == payload["exposure_budget"] for row in payload["budget_observations"])
    assert request.metadata == json.dumps(payload, allow_nan=False)


@pytest.mark.asyncio
async def test_native_hsl_uses_original_quote_receipt_age(monkeypatch):
    from live import market_snapshot

    monkeypatch.setattr(market_snapshot, "utc_ms", lambda: NOW)

    async def fetch():
        return {
            SYMBOL: {
                "bid": 89.9, "ask": 90.1, "last": 90.0,
                "timestamp": NOW, "snapshot_received_ms": NOW - 25_000,
            }
        }

    provider = market_snapshot.MarketSnapshotProvider(exchange_name="fake", fetch_tickers=fetch)
    # A cache consumer with a looser TTL can still read a quote HSL must reject.
    marks = await provider.get_snapshots([SYMBOL], max_age_ms=30_000)
    decisions, unavailable = run(bot(), marks)
    assert not decisions
    assert [item.reason for item in unavailable] == ["current_mark_unavailable"]


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_no_history_current_loss_is_evaluated_for_every_topology(mode, side):
    value = bot(mode, side=side)
    policy = value.config["bot"]["portfolio"]["risk"]["hsl"] if mode == "portfolio" else value.config["bot"][side]["risk"]["hsl"]
    policy["drawdown_fraction_ema_span_minutes"] = 1_000_000.0
    result, unavailable = run(value, quotes(side))
    assert not unavailable
    (decision,) = result
    assert decision.action == "panic"
    raw = json.loads(decision.payload)
    assert raw["episodes"] == 1
    assert raw["risk"]["exposed"] is True
    assert raw["risk"]["drawdown_memory_usd"] == 100.0
    assert raw["decision"]["signal_raw_fraction"] == pytest.approx(100 / 1000)
    assert raw["decision"]["signal_ema_fraction"] == raw["decision"]["signal_raw_fraction"]
    assert "fill_capture_unknown" in decision.reasons
    assert decision.execution_type == ("market" if mode == "portfolio" else "limit")


@pytest.mark.parametrize(
    "bucket",
    [
        pytest.param([{}], id="missing-position-side"),
        pytest.param([{"position_side": None}], id="null-position-side"),
        pytest.param([{"position_side": "both"}], id="unknown-position-side"),
        pytest.param([{"position_side": ["long"]}], id="non-string-position-side"),
        pytest.param(["invalid row"], id="non-dict-row"),
        pytest.param({"position_side": "long"}, id="non-list-bucket"),
    ],
)
def test_malformed_open_order_scope_preserves_healthy_portfolio_panic(bucket):
    value = bot("portfolio")
    value.open_orders = {"OTHER/USDT:USDT": bucket}

    decisions, unavailable = run(value)

    assert not unavailable
    [decision] = decisions
    assert (decision.action, decision.execution_type) == ("panic", "market")


def test_open_order_receipt_tracks_malformed_shapes_and_preserves_healthy_facts():
    malformed = {
        "symbol": "OTHER/USDT:USDT",
        "price": object(),
        "position_side": {None: "invalid", "side": "long"},
    }
    healthy = {"symbol": SYMBOL, "price": 90.0, "position_side": "long"}
    value = SimpleNamespace(open_orders={None: [], SYMBOL: [healthy], "OTHER/USDT:USDT": [malformed]})
    receipt = observe_open_orders(value)
    value.open_orders = dict(reversed(list(value.open_orders.items())))
    malformed["position_side"] = {"side": "long", None: "invalid"}
    assert observe_open_orders(value) == receipt

    healthy["price"] = 91.0
    updated = observe_open_orders(value)
    assert updated != receipt
    malformed["position_side"][None] = "changed"
    assert observe_open_orders(value) != updated

    value.open_orders = []
    invalid = observe_open_orders(value)
    assert observe_open_orders(value) == invalid
    value.open_orders = {}
    assert observe_open_orders(value) != invalid


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_canonical_cashflows_survive_pending_quantity_and_missing_candles(mode):
    value = bot(
        mode,
        events=[
            event(
                timestamp=NOW - 60_000,
                side="sell",
                qty=None,
                price=90.0,
                pnl=-200.0,
                fee_paid=-1.0,
                c_mult=1.0,
            )
        ],
    )
    (decision,) = run(value)[0]
    assert decision.action == "panic"
    assert "invalid_fill_quantity" in decision.reasons
    from v9_risk_reference import coefficients, fma, f32

    _, beta = coefficients(288.0)
    expected_d = fma(beta, 201, 100)
    expected_r = f32(expected_d / f32(900 + expected_d))
    risk = json.loads(decision.payload)["risk"]
    assert risk["drawdown_memory_usd"] == expected_d
    assert risk["signal_raw_fraction"] == expected_r


def test_current_quote_failure_is_scoped_before_native_evaluation():
    value = bot()
    other = "OTHER/USDT:USDT"
    value.positions[other] = deepcopy(value.positions[SYMBOL])
    value.c_mults[other], value.qty_steps[other] = 1.0, 0.1
    result, unavailable = run(value)
    assert [d.scope.symbol for d in result] == [SYMBOL]
    assert result[0].action == "panic"
    assert [u.scope.symbol for u in unavailable] == [other]
    value.config["bot"]["portfolio"]["risk"]["hsl"]["scope"] = "portfolio"
    value.config["bot"]["portfolio"]["risk"]["hsl"] = dict(
        deepcopy(value.config["bot"]["long"]["risk"]["hsl"]), scope="portfolio"
    )
    result, unavailable = run(value)
    assert not result and len(unavailable) == 1
    assert unavailable[0].scope.mode == "portfolio"


def test_live_capture_prunes_replay_owners_once_for_the_batch(monkeypatch):
    value = bot()
    other = "OTHER/USDT:USDT"
    value.c_mults[other], value.qty_steps[other] = 1.0, 0.1
    marks = quotes()
    marks[other] = replace(marks[SYMBOL], symbol=other)
    kwargs = dict(
        symbols={"long": [SYMBOL, other], "short": []},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    first, unavailable = capture(value, marks, {}, **kwargs)
    assert not unavailable
    assert {request.scope.symbol for request in first} == {SYMBOL, other}

    owner = value._hsl_factual_replays
    original_prune = owner.prune
    pruned = []

    def prune(now):
        pruned.append(now)
        return original_prune(now)

    monkeypatch.setattr(owner, "prune", prune)
    current, unavailable = capture(value, marks, {}, **kwargs)
    assert not unavailable
    assert pruned == [NOW]
    for before, after in zip(first, current, strict=True):
        assert after.metadata == before.metadata
        assert after.replay is before.replay
        assert after.replay.last_seen_ms == NOW


def test_live_output_validation_reuses_facts_for_only_the_original_metadata(monkeypatch):
    requests, unavailable = capture(
        bot(), quotes(), {}, symbols={"long": [SYMBOL], "short": []},
        now_ms=NOW, utc_now_ms=NOW, max_current_age_ms=10_000,
    )
    assert not unavailable
    request = replace(requests[0], replay=None)
    loads = json.loads

    def reject_redecode(value, *args, **kwargs):
        assert value is not request.metadata, "live input was already serialized from its facts"
        return loads(value, *args, **kwargs)

    monkeypatch.setattr(json, "loads", reject_redecode)
    (decision,) = evaluate((request,))
    assert decision.action == "panic"
    changed = loads(request.metadata)
    changed["drawdown_threshold_fraction"] = 0.5
    (replacement,) = evaluate((replace(request, metadata=json.dumps(changed)),))
    assert replacement.action == "normal"
    assert replacement.drawdown_threshold_fraction == 0.5


@pytest.mark.parametrize("surface", ["balance", "positions"])
def test_stale_essentials_do_not_become_healthy_or_saved_decisions(surface):
    value = bot()
    assert run(value)[0][0].action == "panic"
    value._ensure_freshness_ledger().surfaces[surface].updated_ms = NOW - 10_001
    result, unavailable = run(value)
    assert not result
    assert unavailable[0].reason == f"current_{surface}_unavailable"
    value._ensure_freshness_ledger().stamp(surface, now_ms=NOW)
    value.positions[SYMBOL]["long"]["price"] = 80.0
    assert run(value)[0][0].action == "normal"


def test_clock_offset_preserves_age_without_changing_exchange_event_times():
    value = bot(events=[event(timestamp=NOW - 60_000, c_mult=1.0)])
    requests, unavailable = capture(
        value,
        quotes(),
        {},
        symbols={"long": [SYMBOL], "short": [SYMBOL]},
        now_ms=NOW + 5000,
        utc_now_ms=NOW,
        observation_clock_offset_ms=5000,
        max_current_age_ms=10_000,
        fills_started_ms=NOW - 150,
        fills_completed_ms=NOW - 50,
    )
    assert not unavailable
    snap = json.loads(requests[0].payload)["snapshot"]
    pair = snap["pairs"][0]
    assert pair["position_at"] == NOW + 4800
    assert pair["mark_at"] == NOW + 4900
    assert pair["fills_started_at"] == NOW + 4850
    assert pair["fills_at"] == NOW + 4950
    assert pair["fills"][0]["timestamp"] == NOW - 60_000


@pytest.mark.parametrize("offset", [-5000, 5000])
def test_candle_capture_clock_conversion_does_not_move_candle_open(offset):
    tape = capture_candles(
        [dict(ts=NOW - 60_000, o=100.0, h=100.0, l=100.0, c=100.0)],
        minutes=1,
        observed_at=NOW - offset,
    )
    sources = {SYMBOL: Sources((tape,), (), 0)}
    value = bot()
    for surface in ("balance", "positions"):
        value._ensure_freshness_ledger().stamp(surface, now_ms=NOW - offset - 200)
    marks = {SYMBOL: replace(quotes()[SYMBOL], fetched_ms=NOW - offset - 100)}
    requests, unavailable = capture(
        value,
        marks,
        sources,
        symbols={"long": [SYMBOL], "short": [SYMBOL]},
        now_ms=NOW,
        utc_now_ms=NOW - offset,
        observation_clock_offset_ms=offset,
        max_current_age_ms=10_000,
    )
    assert not unavailable
    prices = json.loads(requests[0].payload)["snapshot"]["pairs"][0]["prices"]
    assert prices[str(NOW)] == 100.0
    assert max(map(int, prices)) == NOW


def test_capture_is_immutable_and_does_not_inherit_prior_state():
    value = bot()
    requests, unavailable = capture(
        value,
        quotes(),
        {},
        symbols={"long": [SYMBOL], "short": [SYMBOL]},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    assert not unavailable
    before = evaluate(requests)
    value.positions[SYMBOL]["long"]["price"] = 80.0
    value.config["bot"]["long"]["risk"]["hsl"]["drawdown_threshold_fraction"] = 0.99
    assert evaluate(requests) == before
    assert run(value)[0][0].action == "normal"


def test_zero_slots_remains_inactive_without_fake_divisor():
    value = bot()
    value.config["bot"]["long"]["risk"]["max_positions"] = 0
    value.positions[SYMBOL]["long"].update(size=0.0, price=0.0)
    result, unavailable = run(value)
    assert not unavailable and result[0].action is None
    assert json.loads(result[0].payload)["decision"] is None


def test_held_enabled_zero_slot_scope_is_an_explicit_configuration_error():
    value = bot()
    value.config["bot"]["long"]["risk"]["max_positions"] = 0
    with pytest.raises(InvalidHslOutput, match="native evaluation"):
        run(value)


def test_held_zero_slot_scope_with_hsl_disabled_is_not_selected():
    value = bot()
    value.config["bot"]["long"]["risk"]["max_positions"] = 0
    value.config["bot"]["long"]["risk"]["hsl"]["enabled"] = False
    assert run(value) == ((), ())


@pytest.mark.parametrize("minutes,expected", [
    (8.333333333333332e-06, 0), (0.5 / 60_000, 1), (8.333333333333335e-06, 1),
    (1.5 / 60_000, 2),
])
def test_fractional_cooldown_uses_native_backtest_millisecond_rounding(minutes, expected):
    value = bot()
    value.config["bot"]["long"]["risk"]["hsl"]["cooldown_after_red_minutes"] = minutes
    set_risk_memory_spans(value.config, 288.25)
    requests, _ = capture(
        value,
        quotes(),
        {},
        symbols={"long": [SYMBOL], "short": [SYMBOL]},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    assert json.loads(requests[0].payload)["cooldown_ms"] == expected
    assert json.loads(requests[0].payload)["snapshot"]["start"] == NOW - 86_475_000


def test_coarse_source_gaps_are_native_estimates_not_candle_ledger_writes():
    value = bot(
        events=[
            event(timestamp=NOW - 900_000, side="buy", qty=10.0, price=100.0, pnl=0.0)
        ]
    )
    tape = capture_candles(
        [dict(ts=NOW - 900_000, o=100.0, h=120.0, l=80.0, c=90.0)],
        minutes=15,
        observed_at=NOW,
    )
    sources = {SYMBOL: Sources((tape,), (Failure("1m", "fetch", "TimeoutError"),), 0)}
    before = deepcopy(sources)
    (decision,) = run(value, sources=sources)[0]
    assert "coarse_candle" in decision.reasons
    assert "candle_fetch_unavailable:1m" in decision.reasons
    assert sources == before
    assert json.loads(decision.payload)["observations"] > 1


def test_flat_with_stale_factual_mark_replays_without_fresh_quote_requirement():
    value = bot()
    value.positions = {}
    old = {SYMBOL: replace(quotes()[SYMBOL], fetched_ms=NOW - 60_000)}
    result, unavailable = run(value, old)
    assert not unavailable and result[0].action == "normal"
    assert "stale_flat_mark" in result[0].reasons


def test_missing_flat_quote_uses_historical_close_but_never_for_held_exposure():
    value = bot()
    value.positions = {}
    tape = capture_candles(
        [dict(ts=NOW - 120_000, o=90.0, h=90.0, l=90.0, c=90.0)],
        minutes=1,
        observed_at=NOW,
    )
    sources = {SYMBOL: Sources((tape,), (), 0)}
    result, unavailable = run(value, {}, sources)
    assert not unavailable and result[0].action == "normal"
    assert {"flat_historical_close", "stale_flat_mark"} <= set(result[0].reasons)
    value.positions = bot().positions
    result, unavailable = run(value, {}, sources)
    assert not result and unavailable[0].reason == "current_mark_unavailable"


@pytest.mark.parametrize("age_ms, event_offset", [(10_000, 1), (0, -1)])
def test_held_quote_outside_native_capture_clock_is_unavailable(age_ms, event_offset):
    marks = {SYMBOL: replace(quotes()[SYMBOL], fetched_ms=NOW - age_ms)}
    decisions, unavailable = run(bot(), marks, now_ms=NOW + event_offset)
    assert not decisions
    assert [item.reason for item in unavailable] == ["current_mark_unavailable"]


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_observed_fill_interval_reconstructs_flat_halt_and_window_expiry(mode):
    events = [
        event(
            id="open",
            timestamp=NOW - 180_000,
            qty=10.0,
            price=100.0,
            c_mult=1.0,
            fee_paid=0.0,
        ),
        event(
            id="close",
            timestamp=NOW - 120_000,
            side="sell",
            qty=-10.0,
            price=80.0,
            pnl=-200.0,
            c_mult=1.0,
            fee_paid=0.0,
        ),
    ]
    value = bot(mode, events=events)
    value.positions = {}
    policy = (
        value.config["bot"]["portfolio"]["risk"]["hsl"]
        if mode == "portfolio"
        else value.config["bot"]["long"]["risk"]["hsl"]
    )
    (decision,) = run(value, fills_started_ms=NOW - 150, fills_completed_ms=NOW - 50)[0]
    assert decision.action == "halted"
    assert json.loads(decision.payload)["decision"]["flat_at"] == NOW - 120_000
    # Cache reads cannot pretend to be a remote post-position interval.
    (estimated,) = run(value)[0]
    assert "fill_capture_unknown" in estimated.reasons
    # Expiry follows the original finite deadline, not disappearance from the
    # exponential bootstrap target or a later GREEN sample.
    later = NOW + round(policy["cooldown_after_red_minutes"] * 60_000)
    for surface in ("balance", "positions"):
        value._ensure_freshness_ledger().stamp(surface, now_ms=later - 200)
    marks = {SYMBOL: replace(quotes()[SYMBOL], fetched_ms=later - 100)}
    result, unavailable = run(
        value,
        marks,
        now_ms=later,
        utc_now_ms=later,
        fills_started_ms=later - 150,
        fills_completed_ms=later - 50,
    )
    assert not unavailable and result[0].action == "normal"


def test_missing_quote_does_not_contaminate_disabled_side_or_other_coin_policy():
    value = bot()
    other = "OTHER/USDT:USDT"
    value.coin_overrides[other] = {"bot": {"long": {"risk": {"hsl": {"enabled": False}}}}}
    result, unavailable = run(value, symbols=[SYMBOL, other])
    assert not unavailable and len(result) == 1


def test_malformed_later_native_scope_does_not_publish_an_earlier_usable_subset(
    monkeypatch,
):
    import live.hsl_runtime as runtime

    value = bot()
    value.config["bot"]["short"]["risk"]["hsl"]["enabled"] = True
    native = runtime.pbr.hsl_v9_evaluate_grids
    calls = []

    def malformed(request, grids):
        calls.append(request)
        output = json.loads(native(request, grids))
        if len(calls) == 2:
            output["decision"] = None
        return json.dumps(output)

    monkeypatch.setattr(
        ScopeReplay, "evaluate_decoded_grids",
        lambda _self, request, grids, **kwargs: json.loads(malformed(request, grids)),
    )
    with pytest.raises(InvalidHslOutput):
        run(value)
    assert len(calls) == 2


def test_out_of_window_fill_does_not_introduce_old_flat_symbols_or_quality():
    value = bot("portfolio")
    old = event(symbol="OLD", timestamp=history_start_ms(value, NOW) - 1, qty=None)
    value._pnls_manager.get_events = lambda *, start_ms: (
        [old] if old.timestamp >= start_ms else []
    )
    result, unavailable = run(value, symbols=["UNUSED"])
    assert not unavailable and result[0].action == "panic"
    assert "invalid_fill_quantity" not in result[0].reasons


def test_empty_aggregate_side_does_not_duplicate_price_history():
    import passivbot_rust as pbr

    value = bot("portfolio")
    requests, unavailable = capture(
        value,
        quotes(),
        {},
        symbols={"long": [SYMBOL], "short": [SYMBOL]},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    assert not unavailable
    (request,) = requests
    payload = json.loads(request.payload)
    assert len(payload["snapshot"]["pairs"]) == 1
    baseline = json.loads(pbr.hsl_v9_evaluate(request.payload))
    flat = deepcopy(payload["snapshot"]["pairs"][0])
    flat["position"].update(size=0.0, basis=0.0, pside="short")
    payload["snapshot"]["pairs"].append(flat)
    assert json.loads(pbr.hsl_v9_evaluate(json.dumps(payload))) == baseline


def test_empty_aggregate_cashflow_cannot_invent_a_historical_exposed_episode():
    value = bot(
        "portfolio",
        events=[
            event(
                timestamp=NOW - 60_000,
                position_side="short",
                qty=0.0,
                price=100.0,
                pnl=-200.0,
                fee_paid=0.0,
                c_mult=1.0,
            )
        ],
    )
    requests, unavailable = capture(
        value,
        quotes(),
        {},
        symbols={"long": [SYMBOL], "short": [SYMBOL]},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    assert (
        not unavailable
        and len(json.loads(requests[0].payload)["snapshot"]["pairs"]) == 2
    )
    result = evaluate(requests)[0]
    # The unproven historical cashflow survives as a diagnostic. It cannot
    # invent exposure before the first observed current long position.
    assert "flat_cashflow_without_exposure" in result.reasons
    assert json.loads(result.payload)["decision"]["signal_raw_fraction"] == pytest.approx(0.1)


def test_all_flat_aggregate_with_no_history_needs_no_market_quote():
    value = bot("portfolio")
    value.positions = {}
    result, unavailable = run(value, {}, symbols=["UNUSED"])
    assert not unavailable and result[0].action == "normal"


@pytest.mark.parametrize(
    "field,value",
    [
        ("action", "orange"),
        ("signal_raw_fraction", float("nan")),
        ("timestamp", NOW - 1),
        ("action", []),
    ],
)
def test_malformed_native_decision_is_fatal(field, value, monkeypatch):
    import live.hsl_runtime as runtime

    native = runtime.pbr.hsl_v9_evaluate_grids

    def malformed(request, grids):
        result = json.loads(native(request, grids))
        result["decision"][field] = value
        return json.dumps(result)

    monkeypatch.setattr(
        ScopeReplay, "evaluate_decoded_grids",
        lambda _self, request, grids, **kwargs: json.loads(malformed(request, grids)),
    )
    with pytest.raises(InvalidHslOutput):
        run(bot())


@pytest.mark.parametrize("change", [
    None,
    {"initialized": 1},
    {"initialized": False},
    {"retention_horizon_ms": 59_999},
    {"bootstrap_origin_ms": True},
    {"boundary_at_ms": NOW + 1},
    {"reconstruction": "unannounced_reset"},
])
def test_malformed_native_continuity_envelope_is_fatal(change, monkeypatch):
    import live.hsl_runtime as runtime

    native = runtime.pbr.hsl_v9_evaluate_grids

    def malformed(request, grids):
        result = json.loads(native(request, grids))
        if change is None:
            del result["continuity"]
        else:
            result["continuity"].update(change)
        return json.dumps(result)

    monkeypatch.setattr(ScopeReplay, "evaluate_decoded_grids",
                        lambda _self, request, grids, **kwargs: json.loads(malformed(request, grids)))
    with pytest.raises(InvalidHslOutput):
        run(bot())


def test_native_errors_use_the_bot_fatal_contract(monkeypatch):
    import live.hsl_runtime as runtime
    from passivbot_exceptions import FatalBotException

    def invalid(_request, _grids):
        raise ValueError("unexpected native schema error")

    monkeypatch.setattr(
        ScopeReplay, "evaluate_decoded_grids",
        lambda _self, request, grids, **kwargs: invalid(request, grids),
    )
    with pytest.raises(FatalBotException):
        run(bot())


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_future_only_symbol_does_not_demand_a_current_quote_or_metadata(mode):
    value = bot(
        mode, events=[event(symbol="FUTURE", timestamp=NOW + 60_000, c_mult=1.0)]
    )
    result, unavailable = run(value)
    assert not unavailable and result[0].action == "panic"
    assert "future_fill_outside_evaluation" in result[0].reasons


def test_coin_membership_keeps_eligible_and_historical_sides_separate():
    value = bot(
        events=[
            event(
                symbol="OLD_SHORT",
                position_side="short",
                side="sell",
                qty=-1.0,
                timestamp=NOW - 60_000,
                c_mult=1.0,
            )
        ]
    )
    value.config["bot"]["short"]["risk"]["hsl"]["enabled"] = True
    result, unavailable = run(
        value, symbols={"long": [SYMBOL], "short": ["SHORT_ONLY"]}
    )
    assert [(d.scope.symbol, d.scope.pside) for d in result] == [
        (SYMBOL, "long"),
        ("SHORT_ONLY", "short"),
    ]
    assert result[-1].action == "normal"
    assert {(u.scope.symbol, u.scope.pside) for u in unavailable} == {
        ("OLD_SHORT", "short")
    }


def test_long_only_history_never_requires_metadata_for_the_empty_short_scope():
    value = bot("position_side", events=[event(symbol="LONG_ONLY", timestamp=NOW - 60_000)])
    value.config["bot"]["short"]["risk"]["hsl"]["enabled"] = True
    result, unavailable = run(value)
    assert [(d.scope.pside, d.action) for d in result] == [("short", "normal")]
    assert len(unavailable) == 1 and unavailable[0].scope.pside == "long"


def test_simultaneous_flat_empty_observation_needs_no_invented_mark_or_metadata():
    value = bot()
    value.positions = {}
    value.c_mults = {}
    result, unavailable = run(
        value, {}, fills_started_ms=NOW - 300, fills_completed_ms=NOW - 200
    )
    assert not unavailable and result[0].action == "normal"
    output = json.loads(result[0].payload)
    assert output["episodes"] == 0 and output["events"] == []
    assert output["risk"]["exposed"] is False
    assert output["risk"]["drawdown_memory_usd"] == 0.0
    assert output["risk"]["cooldown_until"] is None
    requests, _ = capture(
        value,
        {},
        {},
        symbols={"long": [SYMBOL], "short": []},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
        fills_started_ms=NOW - 300,
        fills_completed_ms=NOW - 200,
    )
    snapshot = json.loads(requests[0].payload)["snapshot"]
    assert snapshot["pairs"] == []
    assert snapshot["flat_coin"] == dict(
        symbol=SYMBOL,
        pside="long",
        position_at=NOW - 200,
        fills_at=NOW - 200,
        history_start=history_start_ms(value, NOW),
    )
    # Unknown or skewed fill capture is diagnostic, not a flatness veto.
    for kwargs, reason in (
        ({}, "fill_capture_unknown"),
        (
            dict(fills_started_ms=NOW - 300, fills_completed_ms=NOW - 100),
            "snapshot_skew",
        ),
    ):
        result, unavailable = run(value, {}, **kwargs)
        assert not unavailable and result[0].action == "normal"
        assert reason in result[0].reasons


@pytest.mark.parametrize("changes", [dict(qty=None), dict(timestamp=0)])
def test_damaged_flat_fill_preserves_usable_history_or_quality_diagnostics(changes):
    value = bot(
        events=(
            [event(timestamp=NOW - 60_000, c_mult=1.0, **changes)]
            if "timestamp" not in changes
            else [event(c_mult=1.0, **changes)]
        )
    )
    value.positions = {}
    result, unavailable = run(
        value, {}, fills_started_ms=NOW - 300, fills_completed_ms=NOW - 200
    )
    # The undated row is filtered by this fixture's canonical window query, so
    # use an explicit manager response for that corrupted observation.
    if "timestamp" in changes:
        value._pnls_manager.get_events = lambda **_: [event(c_mult=1.0, **changes)]
        result, unavailable = run(
            value, {}, fills_started_ms=NOW - 300, fills_completed_ms=NOW - 200
        )
        assert not unavailable and result[0].action == "normal"
        assert "unidentified_or_undated_fill" in result[0].reasons
    else:
        assert not unavailable
        assert {"flat_historical_fill_price", "invalid_fill_quantity"} <= set(
            result[0].reasons
        )
        requests, _ = capture(
            value,
            {},
            {},
            symbols={"long": [SYMBOL], "short": []},
            now_ms=NOW,
            utc_now_ms=NOW,
            max_current_age_ms=10_000,
            fills_started_ms=NOW - 300,
            fills_completed_ms=NOW - 200,
        )
        assert "flat_coin" not in json.loads(requests[0].payload)["snapshot"]


def test_negative_historical_equity_uses_explicit_loss_branch():
    value = bot(
        events=[
            event(
                timestamp=NOW - 7 * 60_000, side="buy", qty=100.0, price=100.0, pnl=0.0
            )
        ]
    )
    value.positions[SYMBOL]["long"]["size"] = 100.0
    value.config["bot"]["long"]["risk"]["hsl"]["drawdown_fraction_ema_span_minutes"] = 1.5
    rows = [
        dict(ts=NOW - (6 - i) * 60_000, o=p, h=p, l=p, c=p)
        for i, p in enumerate([1000.0, 0.001, 0.001, 0.001, 0.001, 0.001])
    ]
    sources = {
        SYMBOL: Sources((capture_candles(rows, minutes=1, observed_at=NOW),), (), 0)
    }
    result, unavailable = run(value, sources=sources)
    assert not unavailable and result[0].action == "panic"
    payload = json.loads(result[0].payload)
    assert payload["decision"]["signal_raw_fraction"] == 1.0
    assert 0 <= payload["decision"]["signal_ema_fraction"] <= 1.0
    assert payload["risk"]["nonpositive_equity"] is True


@pytest.mark.parametrize(
    "changes",
    [
        dict(action="halted"),
        dict(action="normal"),
        dict(red_at=None),
        dict(red_at=True),
        dict(flat_at=NOW),
        dict(red_at=NOW + 1),
        dict(red_at=0),
        dict(numeric_range_approximation=1),
        dict(reason=None),
        dict(signal_ema_fraction=-0.01),
        dict(signal_raw_fraction=True),
        dict(timestamp=float(NOW)),
    ],
)
def test_lifecycle_incoherent_native_response_is_fatal(changes, monkeypatch):
    import live.hsl_runtime as runtime

    native = runtime.pbr.hsl_v9_evaluate_grids

    def malformed(request, grids):
        result = json.loads(native(request, grids))
        result["decision"].update(changes)
        return json.dumps(result)

    monkeypatch.setattr(
        ScopeReplay, "evaluate_decoded_grids",
        lambda _self, request, grids, **kwargs: json.loads(malformed(request, grids)),
    )
    with pytest.raises(InvalidHslOutput):
        run(bot())


def test_empty_failed_candle_acquisition_keeps_flat_proof_and_diagnostics():
    value = bot()
    value.positions = {}
    sources = {SYMBOL: Sources((), (Failure("1m", "fetch", "TimeoutError"),), 0)}
    result, unavailable = run(
        value, {}, sources, fills_started_ms=NOW - 300, fills_completed_ms=NOW - 200
    )
    assert not unavailable and result[0].action == "normal"
    assert "candle_fetch_unavailable:1m" in result[0].reasons


@pytest.mark.parametrize(
    "symbols", [[SYMBOL], {"long": [SYMBOL]}, {"long": SYMBOL, "short": []}]
)
def test_scope_selection_requires_explicit_valid_side_membership(symbols):
    with pytest.raises(ValueError, match="membership"):
        capture(
            bot(),
            quotes(),
            {},
            symbols=symbols,
            now_ms=NOW,
            utc_now_ms=NOW,
            max_current_age_ms=10_000,
        )


@pytest.mark.parametrize("mode", ["position_side", "portfolio"])
def test_empty_aggregate_retains_unknown_fill_capture_diagnostic(mode):
    value = bot(mode)
    value.positions = {}
    result, unavailable = run(value, {})
    assert not unavailable and result[0].action == "normal"
    assert "fill_capture_unknown" in result[0].reasons
    result, unavailable = run(
        value, {}, fills_started_ms=NOW - 150, fills_completed_ms=NOW - 50
    )
    assert not unavailable and "fill_capture_unknown" not in result[0].reasons


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_actual_passivbot_grouped_policy_and_resolved_partial_override(mode):
    from passivbot import Passivbot

    fixture = bot(mode)
    policy = fixture.config["bot"]["portfolio"]["risk"]["hsl"] if mode == "portfolio" else fixture.config["bot"]["long"]["risk"]["hsl"]
    policy["drawdown_fraction_ema_span_minutes"] = 1_000_000.0
    # Do not start a bot or exchange client: exercise the real runtime accessors
    # and symbol override resolver against canonical prepared configuration.
    value = Passivbot.__new__(Passivbot)
    value.__dict__.update(fixture.__dict__)
    del value.__dict__["bp"], value.__dict__["bot_value"]
    value.config["coin_overrides"] = {
        "TEST": {
            "bot": {
                "long": {
                    "risk": {
                        "hsl": {"drawdown_threshold_fraction": 0.99, "panic_close_order_type": "market"},
                    },
                }
            }
        }
    }
    value.coin_to_symbol = lambda coin, verbose=False: SYMBOL
    value.markets_dict = {SYMBOL: {}}
    value.init_coin_overrides()
    requests, unavailable = capture(
        value,
        quotes(),
        {},
        symbols={"long": [SYMBOL], "short": []},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    assert not unavailable
    (request,) = requests
    assert json.loads(request.payload)["drawdown_threshold_fraction"] == (
        0.99 if mode == "coin" else 0.05
    )
    assert json.loads(request.payload)["drawdown_fraction_ema_span_minutes"] == 1_000_000.0
    assert request.execution_type == ("limit" if mode == "position_side" else "market")
    assert evaluate(requests)[0].action == ("normal" if mode == "coin" else "panic")


@pytest.mark.parametrize("mode", ["position_side", "portfolio"])
def test_undated_flat_fill_quality_survives_without_market_requirements(mode):
    value = bot(mode)
    value.positions = {}
    value.config["bot"]["short"]["risk"]["hsl"]["enabled"] = True
    value._pnls_manager.get_events = lambda **_: [
        event(symbol="UNKNOWN_MARKET", timestamp=0)
    ]
    result, unavailable = run(
        value, {}, fills_started_ms=NOW - 150, fills_completed_ms=NOW - 50
    )
    assert not unavailable and all(d.action == "normal" for d in result)
    for decision in result:
        assert ("unidentified_or_undated_fill" in decision.reasons) == (
            decision.scope.pside != "short"
        )


def test_undated_other_coin_diagnostic_does_not_cross_coin_scope():
    value = bot()
    value._pnls_manager.get_events = lambda **_: [event(symbol="OTHER", timestamp=0)]
    result, unavailable = run(value)
    assert not unavailable and len(result) == 1
    assert "unidentified_or_undated_fill" not in result[0].reasons


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("history", ["empty", "damaged", "closed"])
def test_compact_price_transport_preserves_complete_decisions(
    mode, side, history, monkeypatch
):
    import live.hsl_runtime as runtime

    sign = 1 if side == "long" else -1
    events = (
        []
        if history == "empty"
        else [
            event(
                id="open",
                timestamp=NOW - 180_000,
                position_side=side,
                side="buy" if sign > 0 else "sell",
                qty=sign * 10.0,
                price=100.0,
                c_mult=1.0,
                fee_paid=0.0,
            ),
            event(
                id="close",
                timestamp=NOW - 120_000,
                position_side=side,
                side="sell" if sign > 0 else "buy",
                qty=-sign * 10.0 if history == "closed" else None,
                price=100.0 - sign * 20.0,
                pnl=-200.0,
                c_mult=1.0,
                fee_paid=-1.0,
            ),
        ]
    )
    value = bot(mode, side=side, events=events)
    if history == "closed":
        value.positions = {}
    coarse = capture_candles(
        [dict(ts=NOW - 900_000, o=100.0, h=120.0, l=80.0, c=100.0)],
        minutes=15,
        observed_at=NOW,
    )
    fine = capture_candles(
        [dict(ts=NOW - 60_000, o=100.0, h=100.0, l=100.0, c=100.0)],
        minutes=1,
        observed_at=NOW,
    )
    sources = {SYMBOL: Sources((coarse, fine), (), 0)}
    options = dict(fills_started_ms=NOW - 150, fills_completed_ms=NOW - 50)
    actual = run(value, quotes(side), sources, **options)

    def json_projection(start, end, rows):
        keys = ("start", "minutes", "open", "high", "low", "close", "available_at")
        out = json.loads(
            runtime.pbr.hsl_prices(
                json.dumps(
                    dict(
                        start=start,
                        end=end,
                        candles=[dict(zip(keys, row)) for row in rows],
                    )
                )
            )
        )
        last = out["rows"][-1] if out["rows"] else None
        return (
            {str(row["timestamp"]): row["close"] for row in out["rows"]},
            (last["close"], last["source_end"]) if last else None,
            out["reasons"],
        )

    monkeypatch.setattr(runtime.pbr, "hsl_price_grid", json_projection)
    assert run(value, quotes(side), sources, **options) == actual


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_actual_unchanged_position_read_can_precede_fill_tail_without_forged_time(mode):
    from live.hsl_runtime import observe_positions

    events = [
        event(
            id="open",
            timestamp=NOW - 180_000,
            qty=10.0,
            price=100.0,
            c_mult=1.0,
            fee_paid=0.0,
        ),
        event(
            id="close",
            timestamp=NOW - 120_000,
            side="sell",
            qty=-10.0,
            price=80.0,
            pnl=-200.0,
            c_mult=1.0,
            fee_paid=0.0,
        ),
    ]
    value = bot(mode, events=events)
    value.positions = {}
    policy = (
        value.config["bot"]["portfolio"]["risk"]["hsl"]
        if mode == "portfolio"
        else value.config["bot"]["long"]["risk"]["hsl"]
    )
    actual_read = observe_positions(value)
    assert actual_read.observed_ms == NOW - 200
    value._ensure_freshness_ledger().stamp("positions", now_ms=NOW - 10)
    kwargs = dict(fills_started_ms=NOW - 150, fills_completed_ms=NOW - 50)
    (without_read,) = run(value, **kwargs)[0]
    assert "fills_before_position" in without_read.reasons
    (decision,) = run(value, position_observation=actual_read, **kwargs)[0]
    assert decision.action == "halted"
    assert "fills_before_position" not in decision.reasons
    # Fresh acquisition reconstructs the same halt without the earlier read.
    (fresh,) = run(value, fills_started_ms=NOW - 5, fills_completed_ms=NOW - 1)[0]
    assert fresh.action == decision.action


@pytest.mark.parametrize("change", ["position", "generation", "timestamp"])
def test_position_read_cannot_be_reused_for_different_current_facts(change):
    from live.hsl_runtime import observe_positions

    value = bot()
    observed = observe_positions(value)
    if change == "position":
        value.positions[SYMBOL]["long"]["size"] = 9.0
    elif change == "generation":
        value._account_invalidation_generation = 1
    else:
        observed = replace(observed, observed_ms=NOW)
    with pytest.raises(ValueError, match="does not match current account facts"):
        run(value, position_observation=observed)


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_flat_retained_fills_do_not_require_a_delisted_market_quote(mode):
    events = [
        event(
            id="open",
            timestamp=NOW - 180_000,
            qty=10.0,
            price=100.0,
            c_mult=1.0,
            fee_paid=0.0,
        ),
        event(
            id="close",
            timestamp=NOW - 120_000,
            side="sell",
            qty=-10.0,
            price=80.0,
            pnl=-200.0,
            c_mult=1.0,
            fee_paid=0.0,
        ),
    ]
    value = bot(mode, events=events)
    value.positions = {}
    policy = (
        value.config["bot"]["portfolio"]["risk"]["hsl"]
        if mode == "portfolio"
        else value.config["bot"]["long"]["risk"]["hsl"]
    )
    decisions, unavailable = run(
        value, {}, fills_started_ms=NOW - 150, fills_completed_ms=NOW - 50
    )
    assert not unavailable
    assert decisions[0].action == "halted"
    assert "flat_historical_fill_price" in decisions[0].reasons
    value.positions = {
        SYMBOL: {
            "long": dict(size=1.0, price=100.0),
            "short": dict(size=0.0, price=0.0),
        }
    }
    decisions, unavailable = run(
        value, {}, fills_started_ms=NOW - 150, fills_completed_ms=NOW - 50
    )
    assert not decisions and unavailable[0].reason == "current_mark_unavailable"


@pytest.mark.parametrize("surface", ["balance", "positions"])
def test_recent_but_invalidated_account_observation_is_not_current(surface):
    value = bot()
    value._authoritative_pending_confirmations = {surface: 1}
    decisions, unavailable = run(value)
    assert not decisions
    assert unavailable[0].reason == f"current_{surface}_unavailable"
    value._ensure_freshness_ledger().stamp(surface, now_ms=NOW - 10, epoch=1)
    decisions, unavailable = run(value)
    assert not unavailable and decisions[0].action == "panic"


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("history", ["empty", "partial", "coarse", "complete"])
def test_native_grid_transport_matches_complete_json_and_is_immutable(
    mode, side, history
):
    import passivbot_rust as pbr
    import numpy as np

    value = bot(
        mode,
        side=side,
        events=[
            event(
                timestamp=NOW - 120_000,
                qty=None,
                position_side=side,
                pnl=-12.0,
                fee_paid=-0.3,
                c_mult=1.0,
            )
        ],
    )
    sources = {}
    if history != "empty":
        minutes = 15 if history == "coarse" else 1
        count = 1440 if history == "complete" else 3
        rows = np.array(
            [
                (NOW - (count - i) * minutes * 60_000, 100.0, 105.0, 85.0, 90.0)
                for i in range(count)
            ],
            dtype=[
                (k, "int64" if k == "ts" else "float64")
                for k in ("ts", "o", "h", "l", "c")
            ],
        )
        sources[SYMBOL] = Sources(
            (capture_candles(rows, minutes=minutes, observed_at=NOW),), (), 0
        )
    requests, unavailable = capture(
        value,
        quotes(side),
        sources,
        symbols={"long": [SYMBOL], "short": [SYMBOL]},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    assert not unavailable
    for request, decision in zip(requests, evaluate(requests), strict=True):
        expected = json.loads(pbr.hsl_v9_evaluate(request.payload))
        assert json.loads(decision.payload) == expected
        assert all(
            not pair["prices"]
            for pair in json.loads(request.metadata)["snapshot"]["pairs"]
        )
        for grid in request.price_grids:
            original = grid.values()
            detached = grid.values()
            detached.clear()
            assert grid.values() == original
            with pytest.raises(AttributeError):
                grid.prices = {}
        # Repeated evaluation must not consume or mutate its immutable input.
        assert json.loads(evaluate((request,))[0].payload) == expected
    with pytest.raises(TypeError):
        pbr.HslPriceGrid()


@pytest.mark.parametrize(
    "defect",
    ["missing", "extra", "start", "end", "prices_at", "override", "wrong_type"],
)
def test_native_grid_transport_rejects_mismatched_observation(defect):
    import passivbot_rust as pbr

    requests, unavailable = capture(
        bot(),
        quotes(),
        {},
        symbols={"long": [SYMBOL], "short": []},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    assert not unavailable
    (request,) = requests
    value = json.loads(request.metadata)
    grids = list(request.price_grids)
    if defect == "missing":
        grids.clear()
    elif defect == "extra":
        grids += grids
    elif defect in {"start", "end"}:
        grids[0] = pbr.hsl_native_price_grid(
            value["snapshot"]["start"] - (defect == "start"),
            NOW + (defect == "end"),
            [],
        )[0]
    elif defect == "prices_at":
        value["snapshot"]["pairs"][0]["prices_at"] -= 1
    elif defect == "override":
        value["snapshot"]["pairs"][0]["prices"] = {str(NOW): 12.0}
    else:
        grids[0] = {}
    with pytest.raises((ValueError, TypeError)):
        pbr.hsl_v9_evaluate_grids(json.dumps(value), grids)


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_native_grids_stay_with_their_symbol_across_scope_ordering(mode):
    import passivbot_rust as pbr
    from live.hsl_inputs import Candle, CandleTape

    value = bot(mode)
    other = "AAA/USDT:USDT"
    value.positions[other] = {
        "long": {"size": 2.0, "price": 130.0},
        "short": {"size": -1.0, "price": 80.0},
    }
    value.c_mults[other], value.qty_steps[other] = 1.0, 0.1
    if mode != "portfolio":
        value.config["bot"]["short"]["risk"]["hsl"]["enabled"] = True
    marks = {
        **quotes(),
        other: replace(
            quotes()[SYMBOL], symbol=other, last=110.0, bid=110.0, ask=110.0
        ),
    }
    sources = {
        symbol: Sources(
            (
                CandleTape(
                    tuple(
                        Candle(
                            NOW - (3 - i) * 60_000, 1, price, price, price, price, NOW
                        )
                        for i in range(3)
                    ),
                    (),
                ),
            ),
            (),
            0,
        )
        for symbol, price in [(SYMBOL, 140.0), (other, 75.0)]
    }
    requests, unavailable = capture(
        value,
        marks,
        sources,
        symbols={"long": [SYMBOL, other], "short": [other, SYMBOL]},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    assert not unavailable
    for request, actual in zip(requests, evaluate(requests), strict=True):
        assert json.loads(actual.payload) == json.loads(
            pbr.hsl_v9_evaluate(request.payload)
        )
        for pair in json.loads(request.payload)["snapshot"]["pairs"]:
            assert set(pair["prices"].values()) == (
                {75.0} if pair["symbol"] == other else {140.0}
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [-86_400_000, 86_400_000])
async def test_owner_candle_acquisition_uses_utc_with_exchange_timeline_manager(
    monkeypatch, offset
):
    import asyncio
    import utils
    from live.hsl_live import owner

    utc_now = NOW - offset
    monkeypatch.setattr(utils, "utc_ms", lambda: utc_now)
    value = bot()
    value.get_exchange_time = lambda: NOW
    calls = []

    async def read(symbol, **kwargs):
        calls.append(kwargs)
        return [dict(ts=NOW - 60_000, o=100.0, h=100.0, l=100.0, c=100.0)]

    value.cm = SimpleNamespace(
        exchange=SimpleNamespace(timeframes={"1m": 1}),
        _now_ms=lambda: NOW,
        get_candles=read,
    )
    instance = owner(value)
    instance.schedule_sources({SYMBOL})
    await asyncio.wait_for(instance._source_task, 1.0)
    assert calls[0]["end_ts"] == NOW
    assert instance.sources[SYMBOL].payload()[0]["available_at"] == utc_now
    for surface in ("balance", "positions"):
        value._ensure_freshness_ledger().stamp(surface, now_ms=utc_now - 200)
    marks = {SYMBOL: replace(quotes()[SYMBOL], fetched_ms=utc_now - 100)}
    requests, unavailable = capture(
        value,
        marks,
        instance.sources,
        symbols={"long": [SYMBOL], "short": []},
        now_ms=NOW,
        utc_now_ms=utc_now,
        observation_clock_offset_ms=offset,
        max_current_age_ms=10_000,
    )
    assert not unavailable
    prices = json.loads(requests[0].payload)["snapshot"]["pairs"][0]["prices"]
    assert prices[str(NOW)] == 100.0
    assert max(map(int, prices)) == NOW


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_targeted_permission_keeps_the_complete_relevant_scope(mode, side):
    other = "PEER/USDT:USDT"
    value = bot(mode, side=side)
    value.positions[other] = deepcopy(value.positions[SYMBOL])
    value.c_mults[other], value.qty_steps[other] = 1.0, 0.1
    marks = {
        **quotes(side),
        other: replace(
            quotes(side)[SYMBOL], symbol=other, last=100.0, bid=100.0, ask=100.0
        ),
    }
    kwargs = dict(
        symbols={"long": [other, SYMBOL], "short": [SYMBOL, other]},
        now_ms=NOW,
        utc_now_ms=NOW,
        max_current_age_ms=10_000,
    )
    full, absent = capture(value, marks, {}, **kwargs)
    selected, selected_absent = capture(
        value, marks, {}, target=(SYMBOL, side), **kwargs
    )
    assert not absent and not selected_absent
    assert len(selected) == 1
    assert selected[0].payload == next(
        r.payload for r in full if r.scope.symbol in (None, SYMBOL)
    )
    expected = next(d for d in evaluate(full) if d.scope.symbol in (None, SYMBOL))
    assert evaluate(selected) == (expected,)
    pairs = json.loads(selected[0].metadata)["snapshot"]["pairs"]
    assert {p["symbol"] for p in pairs} == (
        {SYMBOL} if mode == "coin" else {SYMBOL, other}
    )
    # Only coin has an independent peer. Aggregate modes must keep its missing
    # current quote as unavailability rather than silently evaluating a subset.
    del marks[other]
    selected, selected_absent = capture(
        value, marks, {}, target=(SYMBOL, side), **kwargs
    )
    assert bool(selected) == (mode == "coin")
    assert bool(selected_absent) == (mode != "coin")


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("cooldown", [1.0, 10.0])
def test_historical_flat_and_cooldown_survive_newer_position_reads(
    mode, side, cooldown
):
    """Receipt order alone cannot merge an old stopped episode into a new one."""
    sign = 1 if side == "long" else -1
    entry_side, close_side = ("buy", "sell") if sign > 0 else ("sell", "buy")
    events = [
        event(
            id="old-open",
            timestamp=NOW - 600_000,
            qty=sign * 10.0,
            price=100.0,
            position_side=side,
            side=entry_side,
            c_mult=1.0,
            fee_paid=0.0,
        ),
        event(
            id="old-close",
            timestamp=NOW - 480_000,
            qty=-sign * 10.0,
            price=100.0 - sign * 20.0,
            position_side=side,
            side=close_side,
            pnl=-200.0,
            c_mult=1.0,
            fee_paid=0.0,
        ),
        event(
            id="new-open",
            timestamp=NOW - 60_000,
            qty=sign * 1.0,
            price=100.0,
            position_side=side,
            side=entry_side,
            c_mult=1.0,
            fee_paid=0.0,
        ),
    ]
    value = bot(mode, side=side, events=events)
    value.positions[SYMBOL][side].update(size=sign * 1.0, price=100.0)
    policy = (
        value.config["bot"]["portfolio"]["risk"]["hsl"]
        if mode == "portfolio"
        else value.config["bot"][side]["risk"]["hsl"]
    )
    policy.update(
        drawdown_fraction_ema_span_minutes=1.0, cooldown_after_red_minutes=cooldown, drawdown_threshold_fraction=0.05
    )
    marks = {SYMBOL: MarketSnapshot(SYMBOL, 100.0, 100.0, 100.0, NOW - 100, "fixture")}
    results = []
    for started, completed in [
        (NOW - 150, NOW - 50),
        (NOW - 500, NOW - 300),
        (NOW - 200, NOW - 100),
    ]:
        (decision,) = run(
            value, marks, fills_started_ms=started, fills_completed_ms=completed
        )[0]
        results.append(json.loads(decision.payload)["decision"])
    assert results[0]["action"] == "normal"
    assert results[1:] == [results[0], results[0]]


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("cap", ["all", 0])
def test_disabled_hsl_does_not_require_hsl_history_or_current_inputs(mode, cap):
    from live.hsl_runtime import observe_fills

    value = bot(mode)
    for side in ("long", "short"):
        value.config["bot"][side]["risk"]["hsl"]["enabled"] = False
    if mode == "portfolio":
        value.config["bot"]["portfolio"]["risk"]["hsl"]["enabled"] = False
    value.config["live"]["startup"]["risk_bootstrap_max_lookback_minutes"] = cap
    # These are not needed by HSL when it has no enabled scope. The ordinary
    # owner still validates its account receipt before any connector write.
    del value._pnls_manager, value.c_mults, value._ensure_freshness_ledger
    assert run(value, marks={}) == ((), ())
    assert observe_fills(value, (NOW - 1, NOW)) is None


def test_flat_unselected_coin_override_still_requires_hsl_history_window():
    from live.hsl_runtime import enabled

    value = bot()
    value.config["bot"]["long"]["risk"]["hsl"]["enabled"] = False
    value.coin_overrides["OTHER/USDT:USDT"] = {
        "bot": {"short": {"risk": {"hsl": {"enabled": True}}}}
    }
    value.config["live"]["startup"]["risk_bootstrap_max_lookback_minutes"] = 0
    assert enabled(value)
    with pytest.raises(ValueError, match="bootstrap"):
        run(value)


def test_explicit_balance_override_is_the_current_coin_hsl_budget():
    mode = "coin"
    """Overrides change the budget; they do not require a persisted replay baseline."""
    from passivbot import Passivbot
    from types import MethodType

    value = bot(mode)
    value.balance_override = 1000.0
    value.balance_raw = 10_000.0
    value.get_raw_balance = MethodType(Passivbot.get_raw_balance, value)
    prepared = Passivbot._prepare_balance_snapshot(value, 10_000.0)
    assert prepared["exchange_reported_balance_raw"] == 10_000.0
    assert prepared["used_override"] is True
    value.balance_raw = prepared["balance_raw"]
    (decision,) = run(value)[0]
    assert decision.action == "panic"
    assert json.loads(decision.payload)["decision"]["signal_raw_fraction"] == pytest.approx(0.1)
    value.balance_raw = 10_000.0
    (decision,) = run(value)[0]
    assert decision.action == "normal"
    assert json.loads(decision.payload)["decision"]["signal_raw_fraction"] == pytest.approx(0.01)


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_current_budget_with_realized_loss_uses_current_equity_anchor(mode):
    # Execution marks both units at 90 before the partial close: D=200. The
    # remaining unit then recovers100 at the next minute. Current budget changes
    # the current ratio without rewriting this ordered loss/recovery history.
    from v9_risk_reference import coefficients, div, add, fma, f32
    value = bot(
        mode,
        events=[
            event(
                id="open",
                timestamp=NOW - 120_000,
                qty=20.0,
                price=100.0,
                fee_paid=0.0,
                c_mult=1.0,
            ),
            event(
                id="partial",
                timestamp=NOW - 60_000,
                side="sell",
                qty=-10.0,
                price=90.0,
                pnl=-100.0,
                fee_paid=0.0,
                c_mult=1.0,
            ),
        ],
    )
    policy = (
        value.config["bot"]["portfolio"]["risk"]["hsl"]
        if mode == "portfolio"
        else value.config["bot"]["long"]["risk"]["hsl"]
    )
    policy.update(drawdown_fraction_ema_span_minutes=1.0, drawdown_threshold_fraction=0.095)
    marks = {SYMBOL: replace(quotes()[SYMBOL], bid=100.0, ask=100.0, last=100.0)}
    tape = capture_candles(
        [
            dict(ts=NOW - 120_000, o=100.0, h=100.0, l=100.0, c=100.0),
            dict(ts=NOW - 60_000, o=100.0, h=100.0, l=100.0, c=100.0),
        ],
        minutes=1,
        observed_at=NOW,
    )
    sources = {SYMBOL: Sources((tape,), (), 0)}
    value.get_raw_balance = lambda: 1000.0
    decision = run(value, marks, sources)[0][0]
    _, beta = coefficients(288.0)
    drawdown = fma(beta, 200.0, -100.0)
    assert json.loads(decision.payload)["risk"]["drawdown_memory_usd"] == drawdown
    assert json.loads(decision.payload)["decision"]["signal_raw_fraction"] == div(drawdown, add(f32(1000), drawdown))
    assert decision.action == "normal"
    value.get_raw_balance = lambda: 900.0
    decision = run(value, marks, sources)[0][0]
    assert json.loads(decision.payload)["risk"]["drawdown_memory_usd"] == drawdown
    assert json.loads(decision.payload)["decision"]["signal_raw_fraction"] == div(drawdown, add(f32(900), drawdown))
    assert decision.action == "panic"


@pytest.mark.parametrize("mode", ["position_side", "portfolio"])
@pytest.mark.parametrize("source", ["config", "runtime"])
def test_aggregate_live_override_rejected_before_history_or_account_capture(
    mode, source
):
    value = bot(mode)
    if source == "config":
        value.config["live"]["account"]["balance_override"] = 1000.0
    else:
        value.balance_override = 1000.0

    def forbidden(*args, **kwargs):
        pytest.fail(
            "unsupported override must fail before acquiring account/history facts"
        )

    value._ensure_freshness_ledger = forbidden
    value.get_raw_balance = forbidden
    value._pnls_manager.get_events = forbidden
    with pytest.raises(
        ValueError, match="does not support live.account.balance_override"
    ):
        run(value)


@pytest.mark.parametrize("mode", ["position_side", "portfolio"])
def test_disabled_aggregate_hsl_does_not_restrict_balance_override(mode):
    value = bot(mode)
    value.config["live"]["account"]["balance_override"] = 1000.0
    if mode == "portfolio":
        value.config["bot"]["portfolio"]["risk"]["hsl"]["enabled"] = False
    else:
        for side in ("long", "short"):
            value.config["bot"][side]["risk"]["hsl"]["enabled"] = False
    assert run(value) == ((), ())


@pytest.mark.parametrize("side", ["long", "short"])
def test_order_only_unselected_flat_pair_gets_current_hsl_decision(side):
    value = bot(side=side)
    value.positions = {}
    value.open_orders = {
        SYMBOL: [{"position_side": side, "side": "sell" if side == "long" else "buy"}]
    }
    result, unavailable = run(value, symbols={"long": [], "short": []})
    assert not unavailable
    assert [(d.scope.symbol, d.scope.pside, d.action) for d in result] == [
        (SYMBOL, side, "normal")
    ]


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("damage", ["empty", "undated", "unidentified"])
def test_flat_order_only_pair_without_quote_cannot_block_current_protection(mode, damage):
    value = bot(mode)
    flat = "RETIRED/USDT:USDT"
    if mode == "coin":
        value.positions = {}
    value.open_orders = {flat: [{"position_side": "long", "side": "sell"}]}
    if damage != "empty":
        row = event(symbol=flat, timestamp=0 if damage == "undated" else NOW - 60_000)
        if damage == "unidentified":
            row = replace(row, id="")
        value._pnls_manager.get_events = lambda **_: [row]
    decisions, unavailable = run(value, symbols={"long": [], "short": []})
    assert not unavailable
    assert ("unidentified_or_undated_fill" in decisions[0].reasons) == (damage != "empty")
    if mode == "coin":
        assert [(d.scope.symbol, d.action) for d in decisions] == [(flat, "normal")]
    else:
        assert decisions[0].action == "panic"

@pytest.mark.parametrize("side", ["long", "short"])
def test_live_scales_slot_budget_from_coin_override_allowance(
    side, require_real_passivbot_rust_module
):
    value = bot(side=side)
    risk = value.config["bot"][side]["risk"]
    risk.update(
        max_positions=10, total_wallet_exposure_limit_ratio=2.5, we_excess_allowance_fraction=0.07
    )
    value.positions[SYMBOL][side]["size"] = 1 if side == "long" else -1
    value.config["bot"][side]["risk"]["hsl"]["drawdown_threshold_fraction"] = 0.2
    mark = 78.0 if side == "long" else 122.0
    marks = {SYMBOL: MarketSnapshot(SYMBOL, mark, mark, mark, NOW - 100, "fake")}
    ordinary, unavailable = run(value, marks=marks)
    assert not unavailable and ordinary[0].action == "panic"
    value.config["bot"][side]["risk"]["hsl"]["scale_budget_with_excess_allowance"] = True
    root_scaled, unavailable = run(value, marks=marks)
    assert not unavailable and root_scaled[0].action == "panic"
    value.coin_overrides[SYMBOL] = {
        "bot": {side: {"risk": {"we_excess_allowance_fraction": 0.44}}}
    }
    original = deepcopy((value.config, value.coin_overrides))
    requests, unavailable = capture(
        value, marks, {}, symbols={"long": [SYMBOL], "short": [SYMBOL]},
        now_ms=NOW, utc_now_ms=NOW, max_current_age_ms=10_000,
    )
    assert not unavailable
    native_budget = json.loads(requests[0].payload)["exposure_budget"]
    assert native_budget["we_excess_allowance_fraction"] == 0.44
    assert "we_excess_allowance_pct" not in native_budget
    scaled, unavailable = run(value, marks=marks)
    assert not unavailable and scaled[0].action == "normal"
    assert run(value, marks=marks)[0] == scaled
    assert (value.config, value.coin_overrides) == original


def test_decoded_native_output_still_rejects_nonfinite_unconsumed_fields(monkeypatch):
    native = ScopeReplay.evaluate_decoded_grids

    def malformed(replay, metadata, grids, **kwargs):
        result = native(replay, metadata, grids, **kwargs)
        result["unconsumed_diagnostic"] = {"nested": [float("nan")]}
        return result

    monkeypatch.setattr(ScopeReplay, "evaluate_decoded_grids", malformed)
    with pytest.raises(InvalidHslOutput):
        run(bot())
