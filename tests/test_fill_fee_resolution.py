import json
from copy import deepcopy
from datetime import datetime, timezone

import pytest

import fill_events_manager as fem


@pytest.fixture
def clock(monkeypatch):
    class Clock(datetime):
        ms = 1_700_000_000_000

        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(cls.ms / 1000, tz=tz or timezone.utc)

    monkeypatch.setattr(fem, "datetime", Clock)
    return Clock


class TickerApi:
    markets = {"BNB/USDT": {}}

    def __init__(self, clock):
        self.clock = clock
        self.calls = 0
        self.price = 300.0
        self.quote_age_ms = 0
        self.failed = False

    async def fetch_ticker(self, symbol):
        self.calls += 1
        if self.failed:
            raise RuntimeError("ticker unavailable")
        return {"last": self.price, "timestamp": self.clock.ms - self.quote_age_ms}


class FillFetcher(fem.BaseFetcher):
    def __init__(self, api, rows=()):
        self.api = api
        self.rows = list(rows)

    async def fetch(self, since_ms, until_ms, detail_cache, on_batch=None):
        return deepcopy(self.rows)


def fill(fees, timestamp, event_id="close"):
    return {
        "id": event_id,
        "timestamp": timestamp,
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "position_side": "long",
        "qty": 1.0,
        "price": 1000.0,
        "pnl": 2.0,
        "pb_order_type": "",
        "client_order_id": "",
        "fees": fees,
    }


def manager(tmp_path, api, rows=(), max_age_ms=86_400_000, **policy):
    return fem.FillEventsManager(
        exchange="fake",
        user="test",
        fetcher=FillFetcher(api, rows),
        cache_path=tmp_path,
        fee_conversion_max_age_ms=max_age_ms,
        **policy,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("currency,cost,conversion", [
    ("USDT", 50.0, "same_currency"), ("BNB", 0.1, "ticker"),
])
async def test_sanity_replacement_survives_publication_and_restart(
    tmp_path, clock, currency, cost, conversion
):
    api = TickerApi(clock)
    api.price = 500.0
    fees = {"currency": currency, "cost": cost}
    row = dict(fill(fees, clock.ms), price=100.0)
    policy = dict(fallback_fee_fraction=0.0007, max_abs_fee_fraction=0.001)
    fills = manager(tmp_path, api, [row], **policy)
    day = tmp_path / f"{fem._day_key(clock.ms)}.json"

    def check():
        assert fills.get_pnl_sum() == pytest.approx(1.93)
        for saved in (fills.get_events()[0].to_dict(), json.loads(day.read_text())[0],
                      fills.cache.load()[0].to_dict()):
            assert saved["fees"] == fees
            assert saved["fee_paid"] == pytest.approx(-0.07)
            assert saved["fee_ratio"] == pytest.approx(-0.0007)
            assert saved["fee_source"] == fem.FEE_SOURCE_FALLBACK_PCT
            assert saved["fee_quality"] == fem.FEE_QUALITY_SANITY_REPLACED
            assert saved["fee_conversion_source"] == conversion

    await fills.refresh()
    check()
    assert not (await fills.refresh()).replay_reused
    assert (await fills.refresh()).replay_reused
    check()
    fills = manager(tmp_path, api, **policy)
    await fills.ensure_loaded()
    check()
    assert not (await fills.refresh()).replay_reused
    check()
    assert api.calls == int(currency == "BNB")

    # A corrected rebate for the same execution supersedes the fallback.
    fills.fetcher.rows = [dict(row, fees={"currency": "USDT", "cost": -0.03})]
    assert not (await fills.refresh()).replay_reused
    assert fills.get_pnl_sum() == pytest.approx(2.03)
    assert fills.cache.load()[0].fee_quality == fem.FEE_QUALITY_EXACT


@pytest.mark.asyncio
@pytest.mark.parametrize("cost", [0.0001, -0.0001])
async def test_exact_repeat_without_ticker_preserves_converted_fee(tmp_path, clock, cost):
    api = TickerApi(clock)
    api.price = 500.0
    row = dict(fill({"currency": "BNB", "cost": cost}, clock.ms), price=100.0)
    await manager(tmp_path, api, [row]).refresh()

    api.failed = True
    fills = manager(tmp_path, api, [row], fallback_fee_fraction=0.0003)
    assert (await fills.refresh()).duplicate_rows == 1
    for event in (fills.get_events()[0], fills.cache.load()[0]):
        assert event.fee_paid == pytest.approx(-cost * api.price)
        assert event.fee_quality == fem.FEE_QUALITY_CONVERTED

    fills.fetcher.rows = [dict(row, fees={"currency": "BNB", "cost": 0.0})]
    assert (await fills.refresh()).changed_overlap_rows == 1
    assert fills.cache.load()[0].fee_paid == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("initially_unpriced", [False, True])
async def test_exact_repeat_after_conversion_window_keeps_historical_fee(
    tmp_path, clock, initially_unpriced
):
    api = TickerApi(clock)
    api.price = 500.0
    api.failed = initially_unpriced
    row = dict(fill({"currency": "BNB", "cost": 0.0001}, clock.ms), price=100.0)
    await manager(tmp_path, api, [row], fallback_fee_fraction=0.0007).refresh()

    # Even a working ticker cannot price an old execution. Changing the
    # fallback must not rewrite history just because the exchange repeats it.
    api.failed = False
    clock.ms += 25 * 60 * 60 * 1000
    fills = manager(tmp_path, api, [row], fallback_fee_fraction=0.0003)
    work = await fills.refresh()
    assert api.calls == 1
    for event in (fills.get_events()[0], fills.cache.load()[0]):
        assert event.fee_paid == pytest.approx(-0.07 if initially_unpriced else -0.05)
        assert event.fee_quality == (
            fem.FEE_QUALITY_FALLBACK if initially_unpriced else fem.FEE_QUALITY_CONVERTED
        )
    assert work.duplicate_rows == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_raw", [False, True])
async def test_converted_sanity_replacement_retries_and_recovers_zero(tmp_path, clock, repeat_raw):
    api = TickerApi(clock)
    api.price = 500.0
    row = dict(fill({"currency": "BNB", "cost": 0.1}, clock.ms), price=100.0)
    fills = manager(tmp_path, api, [row], fallback_fee_fraction=0.0007)
    await fills.refresh()
    cached = fills.get_events()[0].to_dict()

    # Without a fresh conversion, replay retains the historical decision.
    api.failed = True
    # A venue repeats its own execution without our stored accounting fields.
    repeat = row if repeat_raw else cached
    fills = manager(tmp_path, api, [repeat], fallback_fee_fraction=0.0003)
    await fills.refresh()
    event = fills.get_events()[0]
    assert event.fee_paid == pytest.approx(-0.07)
    assert event.fee_quality == fem.FEE_QUALITY_SANITY_REPLACED
    assert event.fee_conversion_source == "ticker"
    meta = fills._apply_fee_policy(event.to_dict())
    assert meta["fee_sanity_replaced"]
    assert meta["fee_fallback_reason"] == fem.FEE_FALLBACK_REASON_SANITY_REPLACED
    assert "fee_original_paid" not in meta

    assert fills.cache.load()[0].fee_paid == pytest.approx(-0.07)
    if repeat_raw:
        # Even without a price, changed fee evidence must replace the old row.
        fills.fetcher.rows = [dict(row, fees={"currency": "BNB", "cost": 0.2})]
        work = await fills.refresh()
        assert work.changed_overlap_rows == 1
        assert fills.cache.load()[0].fees["cost"] == 0.2
        assert fills.get_events()[0].fee_quality == fem.FEE_QUALITY_FALLBACK
        fills.fetcher.rows = [row]

    # A fresh quote can reprice the outlier under the new policy.
    api.failed = False
    clock.ms += 60_000
    assert not (await fills.refresh()).replay_reused
    assert fills.get_events()[0].fee_paid == pytest.approx(-0.03)
    fills.fetcher.rows = [dict(cached, fees={"currency": "BNB", "cost": 0})]
    await fills.refresh()
    recovered = fills.cache.load()[0]
    assert recovered.fee_paid == 0.0
    assert recovered.fee_quality == fem.FEE_QUALITY_CONVERTED
    assert recovered.fee_conversion_source == "zero_amount"


@pytest.mark.asyncio
@pytest.mark.parametrize("source,quality", [
    (fem.FEE_SOURCE_FALLBACK_PCT, fem.FEE_QUALITY_FALLBACK),
    (fem.FEE_SOURCE_ESTIMATED_RATE, fem.FEE_QUALITY_ESTIMATED),
    (fem.FEE_SOURCE_REPORTED_QUOTE, fem.FEE_QUALITY_EXACT),
])
async def test_retained_outlier_rechecked_under_active_policy(tmp_path, clock, source, quality):
    row = fill({"currency": "USDT", "cost": 0.15}, clock.ms)
    exact = quality == fem.FEE_QUALITY_EXACT
    row.update(
        price=100.0, pnl_contract=fem.PNL_CONTRACT_CURRENT, raw=[],
        fee_source=source, fee_quality=quality, fee_paid=-0.15 if exact else -0.02,
        fee_conversion_source="same_currency" if exact else "none",
    )
    day = tmp_path / f"{fem._day_key(clock.ms)}.json"
    day.write_text(json.dumps([row]))
    fills = manager(tmp_path, TickerApi(clock), fallback_fee_fraction=0.0007)
    fills.cache.save_metadata({"pnl_contract": fem.PNL_CONTRACT_CURRENT})
    await fills.ensure_loaded()
    assert fills.get_events()[0].fee_paid == pytest.approx(-0.07)
    assert fills.cache.load()[0].fee_quality == fem.FEE_QUALITY_SANITY_REPLACED
    await fills.refresh()
    assert (await fills.refresh()).replay_reused

    fills.max_abs_fee_fraction = 0.002
    assert not (await fills.refresh()).replay_reused
    assert fills.get_events()[0].fee_paid == pytest.approx(-0.15)
    assert json.loads(day.read_text())[0]["fee_quality"] == fem.FEE_QUALITY_EXACT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fees,expected_calls,expected_source",
    [
        (0, 0, fem.FEE_SOURCE_REPORTED_QUOTE),
        (0.0, 0, fem.FEE_SOURCE_REPORTED_QUOTE),
        ("0", 0, fem.FEE_SOURCE_REPORTED_QUOTE),
        ({"currency": "USDT", "cost": 0.0}, 0, fem.FEE_SOURCE_REPORTED_QUOTE),
        ({"currency": "USDT", "totalFee": "0"}, 0, fem.FEE_SOURCE_REPORTED_QUOTE),
        ({"currency": "BNB", "cost": 0.0}, 0, fem.FEE_SOURCE_REPORTED_CONVERTED),
        (
            [{"currency": "USDT", "cost": 0.1}, {"currency": "USDT", "cost": -0.1}],
            0,
            fem.FEE_SOURCE_REPORTED_QUOTE,
        ),
        (
            [{"currency": "BNB", "cost": 0.001}, {"currency": "BNB", "cost": -0.001}],
            0,
            fem.FEE_SOURCE_REPORTED_CONVERTED,
        ),
        (
            [{"currency": "BNB", "cost": 0.001}, {"currency": "USDT", "cost": -0.3}],
            1,
            fem.FEE_SOURCE_REPORTED_CONVERTED,
        ),
    ],
)
async def test_zero_fee_and_resolved_zero_sum_survive_refresh_and_reload(
    tmp_path, clock, fees, expected_calls, expected_source
):
    api = TickerApi(clock)
    fills = manager(tmp_path, api, [fill(fees, clock.ms)])

    await fills.refresh()
    event = fills.get_events()[0]
    assert event.fee_paid == pytest.approx(0.0)
    assert event.fee_source == expected_source
    assert fills.get_pnl_sum() == pytest.approx(2.0)
    assert api.calls == expected_calls

    reloaded = manager(tmp_path, api)
    await reloaded.ensure_loaded()
    assert reloaded.get_events()[0].fee_source == expected_source
    assert reloaded.get_pnl_sum() == pytest.approx(2.0)
    assert api.calls == expected_calls


@pytest.mark.parametrize(
    "fees",
    [None, {}]
    + [{"currency": "USDT", "cost": value} for value in (None, "", "nan", "inf", False)],
)
def test_missing_or_unusable_fee_is_not_reported_zero(fees):
    fee_paid, metadata = fem._normalize_fee_paid_from_payload(fill(fees, 1_700_000_000_000))
    assert fee_paid == pytest.approx(-0.2)
    assert metadata["fee_source"] == fem.FEE_SOURCE_FALLBACK_PCT


@pytest.mark.asyncio
@pytest.mark.parametrize("quote_age_ms,advance_ms", [(0, 10_001), (8000, 3000)])
async def test_cached_conversion_expires_by_fetch_and_quote_age(
    tmp_path, clock, quote_age_ms, advance_ms
):
    api = TickerApi(clock)
    api.quote_age_ms = quote_age_ms
    fills = manager(tmp_path, api, max_age_ms=10_000)
    fees = {"currency": "BNB", "cost": 0.001}
    fills.fetcher.rows = [fill(fees, clock.ms, "first")]
    await fills.refresh()
    assert fills.get_events()[0].fee_paid == pytest.approx(-0.3)
    assert api.calls == 1

    clock.ms += advance_ms
    api.price = 600.0
    api.quote_age_ms = 0
    fills.fetcher.rows = [fill(fees, clock.ms, "second"), fill(fees, clock.ms, "third")]
    await fills.refresh()
    assert [event.fee_paid for event in fills.get_events()] == pytest.approx([-0.3, -0.6, -0.6])
    assert api.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("max_age_ms,retry_ms", [(10_000, 10_000), (120_000, 60_000), (0, 0)])
async def test_failed_conversion_recovers_after_bounded_retry_without_batch_duplicates(
    tmp_path, clock, max_age_ms, retry_ms
):
    api = TickerApi(clock)
    api.failed = True
    fills = manager(tmp_path, api, max_age_ms=max_age_ms)
    fees = {"currency": "BNB", "cost": 0.001}
    first_batch = [fill(fees, clock.ms, str(i)) for i in range(3)]
    await fills._apply_fee_policy_to_batch(first_batch)
    assert api.calls == 1
    assert all(row["fee_source"] == fem.FEE_SOURCE_FALLBACK_PCT for row in first_batch)

    api.failed = False
    if retry_ms:
        clock.ms += retry_ms - 1
        assert await fills._fee_conversion_rate("BNB", "USDT", clock.ms) is None
        assert api.calls == 1
        clock.ms += 1

    second_batch = [fill(fees, clock.ms, str(i)) for i in range(3)]
    await fills._apply_fee_policy_to_batch(second_batch)
    assert api.calls == 2
    assert all(row["fee_source"] == fem.FEE_SOURCE_REPORTED_CONVERTED for row in second_batch)
    assert [row["fee_paid"] for row in second_batch] == pytest.approx([-0.3] * 3)


@pytest.mark.asyncio
async def test_cached_quote_is_rechecked_against_each_fill_timestamp(tmp_path, clock):
    api = TickerApi(clock)
    api.quote_age_ms = 9000
    fills = manager(tmp_path, api, max_age_ms=10_000)
    assert await fills._fee_conversion_rate("BNB", "USDT", clock.ms) == 300.0
    # Both the quote and fill are near now, but are too far apart from each other.
    api.price = 600.0
    api.quote_age_ms = 0
    assert await fills._fee_conversion_rate("BNB", "USDT", clock.ms + 9000) == 600.0
    assert api.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("price", [float("inf"), float("nan")])
async def test_nonfinite_quote_does_not_become_a_converted_fee(tmp_path, clock, price):
    api = TickerApi(clock)
    api.price = price
    fills = manager(tmp_path, api)
    assert await fills._fee_conversion_rate("BNB", "USDT", clock.ms) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("first_is_old", [True, False], ids=["old-fill-first", "new-fill-first"])
async def test_fill_specific_quote_rejection_does_not_poison_pair_cache(
    tmp_path, clock, first_is_old
):
    api = TickerApi(clock)
    # Each timestamp is individually within the age limit relative to now;
    # the old fill and the quote are too far apart from each other.
    api.quote_age_ms = -2000
    fills = manager(tmp_path, api, max_age_ms=10_000)
    fee = {"currency": "BNB", "cost": 0.001}
    old = fill(fee, clock.ms - 9000, "old")
    recent = fill(fee, clock.ms, "recent")
    batch = [old, recent] if first_is_old else [recent, old]
    await fills._apply_fee_policy_to_batch(batch)

    assert old["fee_source"] == fem.FEE_SOURCE_FALLBACK_PCT
    assert recent["fee_source"] == fem.FEE_SOURCE_REPORTED_CONVERTED
    assert recent["fee_paid"] == pytest.approx(-0.3)
    # A following current fill still reuses the pair's positive quote.
    subsequent = fill(fee, clock.ms, "subsequent")
    await fills._apply_fee_policy_to_batch([subsequent])
    assert subsequent["fee_paid"] == pytest.approx(-0.3)
    assert api.calls == (1 if first_is_old else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_cost", [None, "", "invalid", "nan", "inf", False])
@pytest.mark.parametrize("valid_first", [True, False], ids=["valid-first", "invalid-first"])
async def test_coalescing_preserves_unresolved_fee_through_refresh_and_reload(
    tmp_path, clock, invalid_cost, valid_first
):
    invalid = fill({"currency": "USDT", "cost": invalid_cost}, clock.ms, "invalid")
    valid = fill({"currency": "USDT", "cost": 0}, clock.ms, "valid")
    rows = [valid, invalid] if valid_first else [invalid, valid]
    coalesced = fem._coalesce_events(rows)
    assert len(coalesced) == 1
    api = TickerApi(clock)
    fills = manager(tmp_path, api, coalesced)
    await fills.refresh()
    event = fills.get_events()[0]
    assert event.fee_source == fem.FEE_SOURCE_FALLBACK_PCT
    assert event.fee_paid == pytest.approx(-0.4)
    assert fills.get_pnl_sum() == pytest.approx(3.6)
    reloaded = manager(tmp_path, api)
    await reloaded.ensure_loaded()
    assert reloaded.get_events()[0].fee_source == fem.FEE_SOURCE_FALLBACK_PCT
    assert reloaded.get_pnl_sum() == pytest.approx(3.6)


@pytest.mark.asyncio
async def test_coalescing_preserves_missing_cost_and_explicit_zero_distinction(tmp_path, clock):
    api = TickerApi(clock)
    rows = fem._coalesce_events(
        [
            fill({"currency": "USDT"}, clock.ms, "missing"),
            fill({"currency": "USDT", "cost": 0}, clock.ms + 1, "zero"),
        ]
    )
    fills = manager(tmp_path, api, rows)
    await fills.refresh()
    events = {event.id: event for event in fills.get_events()}
    assert events["missing"].fee_source == fem.FEE_SOURCE_FALLBACK_PCT
    assert events["missing"].fee_paid == pytest.approx(-0.2)
    assert events["zero"].fee_source == fem.FEE_SOURCE_REPORTED_QUOTE
    assert events["zero"].fee_paid == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("exchange", ["bybit", "okx"])
@pytest.mark.parametrize("cost", [None, "", "invalid", "nan", "inf", False, 0.0])
async def test_exchange_fee_producers_preserve_unknown_vs_zero_after_coalescing(
    tmp_path, clock, exchange, cost
):
    api = TickerApi(clock)
    if exchange == "bybit":
        row = fem.BybitFetcher._normalize_trade(
            {
                "id": "trade",
                "timestamp": clock.ms,
                "symbol": "BTC/USDT:USDT",
                "side": "sell",
                "amount": 1.0,
                "price": 1000.0,
                "pnl": 2.0,
                "fee": {"currency": "USDT", "cost": cost},
                "info": {"closedSize": 1.0},
            }
        )
    else:
        row = fem.OkxFetcher(api)._normalize_fill(
            {
                "tradeId": "trade",
                "ts": clock.ms,
                "instId": "BTC-USDT-SWAP",
                "side": "sell",
                "fillSz": 1.0,
                "fillPx": 1000.0,
                "fillPnl": 2.0,
                "posSide": "long",
                "feeCcy": "USDT",
                "fee": cost,
            }
        )
    fills = manager(tmp_path, api, fem._coalesce_events([row]))
    await fills.refresh()
    event = fills.get_events()[0]
    exact_zero = isinstance(cost, float) and cost == 0.0
    assert event.fee_source == (
        fem.FEE_SOURCE_REPORTED_QUOTE if exact_zero else fem.FEE_SOURCE_FALLBACK_PCT
    )
    assert event.fee_paid == pytest.approx(0.0 if exact_zero else -0.2)
    assert fills.get_pnl_sum() == pytest.approx(2.0 if exact_zero else 1.8)


@pytest.mark.parametrize("cost", [None, "", "invalid", "nan", "inf", False])
def test_bybit_overlap_fee_normalization_does_not_fabricate_zero(cost):
    fee = fem.FillEventsManager._extract_bybit_fee_from_trade_row(
        {"fee": {"currency": "USDT", "cost": cost}}
    )
    coalesced = fem._coalesce_events([fill(fee, 1_700_000_000_000)])
    fee_paid, metadata = fem._normalize_fee_paid_from_payload(coalesced[0])
    assert fee_paid == pytest.approx(-0.2)
    assert metadata["fee_source"] == fem.FEE_SOURCE_FALLBACK_PCT


@pytest.mark.asyncio
@pytest.mark.parametrize("scalar", [0, 0.0, "0"])
async def test_scalar_zero_survives_coalescing_refresh_and_reload(tmp_path, clock, scalar):
    rows = fem._coalesce_events([fill(scalar, clock.ms, str(i)) for i in range(2)])
    api = TickerApi(clock)
    fills = manager(tmp_path, api, rows)
    await fills.refresh()
    assert fills.get_events()[0].fee_source == fem.FEE_SOURCE_REPORTED_QUOTE
    assert fills.get_pnl_sum() == pytest.approx(4.0)
    reloaded = manager(tmp_path, api)
    await reloaded.ensure_loaded()
    assert reloaded.get_pnl_sum() == pytest.approx(4.0)
    assert reloaded.get_events()[0].fee_paid == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("fees", [
    0, {"currency": "USDT", "cost": 0},
    [{"currency": "USDT", "cost": 0.1}, {"currency": "USDT", "cost": -0.1}],
    {"currency": "BNB", "cost": 0},
    [{"currency": "BNB", "cost": 0.1}, {"currency": "BNB", "cost": -0.1}],
])
@pytest.mark.parametrize("old_source", [fem.FEE_SOURCE_FALLBACK_PCT, fem.FEE_SOURCE_ESTIMATED_RATE])
async def test_loading_current_contract_repairs_old_zero_fee_fallback(tmp_path, clock, fees, old_source):
    # A historical row outside ticker and recent-fill overlap must recover
    # directly from its retained source amounts, without a network refetch.
    if old_source == fem.FEE_SOURCE_ESTIMATED_RATE:
        fees = [dict(entry, rate=0.0002) for entry in fem._fee_entries(fees)]
    payload = fill(fees, clock.ms - 365 * 86_400_000)
    payload.update(fee_paid=-0.2, fee_source=old_source,
                   fee_quality=(fem.FEE_QUALITY_FALLBACK if old_source == fem.FEE_SOURCE_FALLBACK_PCT
                                else fem.FEE_QUALITY_ESTIMATED), pnl_contract=fem.PNL_CONTRACT_CURRENT,
                   raw=[{"source": "fetch_my_trades", "data": {"id": "close"}}])
    cache = fem.FillEventCache(tmp_path)
    # Write the old representation directly, before manager repair.
    day = fem._day_key(payload["timestamp"])
    (tmp_path / f"{day}.json").write_text(json.dumps([payload]))
    cache.save_metadata({"pnl_contract": fem.PNL_CONTRACT_CURRENT})
    api = TickerApi(clock)
    loaded = manager(tmp_path, api)
    await loaded.ensure_loaded()
    assert loaded.get_pnl_sum() == pytest.approx(2.0)
    assert loaded.get_events()[0].fee_paid == 0.0
    persisted = cache.load()[0]
    assert persisted.fee_source in (fem.FEE_SOURCE_REPORTED_QUOTE, fem.FEE_SOURCE_REPORTED_CONVERTED)
    assert persisted.fee_paid == 0.0
    assert api.calls == 0


@pytest.mark.parametrize("old_source", [fem.FEE_SOURCE_FALLBACK_PCT, fem.FEE_SOURCE_ESTIMATED_RATE])
def test_unresolved_historical_fallback_keeps_its_original_amount(old_source):
    payload = fill({"currency": "BNB", "cost": 1.0}, 1)
    payload.update(fee_paid=-0.7, fee_source=old_source,
                   fee_quality=fem.FEE_QUALITY_FALLBACK, pnl_contract=fem.PNL_CONTRACT_CURRENT)
    paid, meta = fem._normalize_fee_paid_from_payload(payload, fallback_fee_fraction=0.0001)
    assert paid == -0.7
    assert meta["fee_source"] == old_source


@pytest.mark.asyncio
async def test_unsuitable_fill_failed_refetch_preserves_fresh_pair_quote(tmp_path, clock):
    api = TickerApi(clock)
    api.quote_age_ms = -2000
    fills = manager(tmp_path, api, max_age_ms=10_000)
    assert await fills._fee_conversion_rate("BNB", "USDT", clock.ms) == 300.0
    api.failed = True
    fee = {"currency": "BNB", "cost": 0.001}
    old = fill(fee, clock.ms - 9000, "old")
    recent = fill(fee, clock.ms, "recent")
    await fills._apply_fee_policy_to_batch([old, recent])
    assert old["fee_source"] == fem.FEE_SOURCE_FALLBACK_PCT
    assert recent["fee_source"] == fem.FEE_SOURCE_REPORTED_CONVERTED
    assert recent["fee_paid"] == pytest.approx(-0.3)
    assert api.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [None, {}, "bad", False, ["NaN"]])
async def test_coalescing_retains_unknown_fee_beside_reported_zero(tmp_path, clock, missing):
    rows = fem._coalesce_events([fill(missing, clock.ms, "unknown"), fill(0, clock.ms, "zero")])
    fills = manager(tmp_path, TickerApi(clock), rows)
    await fills.refresh()
    assert fills.get_events()[0].fee_source == fem.FEE_SOURCE_FALLBACK_PCT
    assert fills.get_pnl_sum() == pytest.approx(3.6)


@pytest.mark.asyncio
async def test_coalesced_offsetting_fee_rate_signs_need_no_conversion(tmp_path, clock):
    rows = fem._coalesce_events([
        fill({"currency": "BNB", "cost": 0.001, "rate": 0.0001}, clock.ms, "paid"),
        fill({"currency": "BNB", "cost": 0.001, "rate": -0.0001}, clock.ms, "rebate"),
    ])
    api = TickerApi(clock)
    fills = manager(tmp_path, api, rows)
    await fills.refresh()
    assert fills.get_events()[0].fee_paid == 0.0
    assert fills.get_events()[0].fee_source == fem.FEE_SOURCE_REPORTED_CONVERTED
    assert fills.get_pnl_sum() == 4.0
    assert api.calls == 0


@pytest.mark.parametrize("signed", [-0.5, 0.0, 0.25])
def test_fill_telemetry_prefers_signed_quote_impact_and_filters_unknown_labels(signed):
    from types import SimpleNamespace
    event = SimpleNamespace(
        fee_paid=signed, fee=123, fee_quality="unknown value", fee_source="untrusted value"
    )
    assert fem.fill_event_fee_fields(event) == {"fee": signed}
    assert fem.fill_event_fee_fields(SimpleNamespace()) == {}
