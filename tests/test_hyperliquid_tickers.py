import pytest

from exchanges.hyperliquid import HyperliquidBot
from utils import UnknownMarketIdentifier


@pytest.mark.asyncio
async def test_fetch_tickers_skips_unloaded_all_mids_market_identifiers():
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {"BTC/USDC:USDC": {}}
    bot.symbol_ids_inv = {}

    class FakeCCA:
        async def fetch(self, url, method=None, headers=None, body=None):
            return {"BTC": "100000.0", "PURR/USDC": "0.1"}

    def resolve_coin(coin, verbose=True):
        if coin == "BTC":
            return "BTC/USDC:USDC"
        raise UnknownMarketIdentifier(f"unavailable market identifier {coin!r}")

    bot.cca = FakeCCA()
    bot._hl_info_url = lambda: "https://example.invalid/info"
    bot.coin_to_symbol = resolve_coin

    out = await bot.fetch_tickers()

    assert out == {
        "BTC/USDC:USDC": {
            "bid": 100_000.0,
            "ask": 100_000.0,
            "last": 100_000.0,
            "source": "hyperliquid_all_mids",
        }
    }


@pytest.mark.asyncio
async def test_fetch_tickers_propagates_malformed_loaded_market_price():
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {"BTC/USDC:USDC": {}}
    bot.symbol_ids_inv = {"BTC": "BTC/USDC:USDC"}

    class FakeCCA:
        async def fetch(self, url, method=None, headers=None, body=None):
            return {"BTC": "not-a-price"}

    bot.cca = FakeCCA()
    bot._hl_info_url = lambda: "https://example.invalid/info"

    with pytest.raises(ValueError):
        await bot.fetch_tickers()


@pytest.mark.asyncio
async def test_fetch_tickers_for_symbols_uses_dex_inference_for_hip3():
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "base": "XYZ-SP500",
            "baseName": "xyz:SP500",
            "info": {"name": "xyz:SP500"},
        },
        "BTC/USDC:USDC": {"base": "BTC", "info": {}},
    }
    bot._get_hl_dex_for_symbol = lambda symbol: (
        "xyz" if symbol.startswith("XYZ-") else None
    )

    async def fake_fetch_tickers():
        return {
            "BTC/USDC:USDC": {
                "last": 100_000.0,
                "bid": 99_999.0,
                "ask": 100_001.0,
                "source": "hyperliquid_all_mids",
            }
        }

    async def fake_fetch_hip3_tickers_for_symbols(dex, symbols):
        assert dex == "xyz"
        assert symbols == ["XYZ-SP500/USDC:USDC"]
        return {
            "XYZ-SP500/USDC:USDC": {"last": 7_171.2, "bid": 7_171.2, "ask": 7_171.2}
        }

    bot.fetch_tickers = fake_fetch_tickers
    bot._fetch_hip3_tickers_for_symbols = fake_fetch_hip3_tickers_for_symbols

    out = await bot.fetch_tickers_for_symbols(["XYZ-SP500/USDC:USDC", "BTC/USDC:USDC"])

    assert out["XYZ-SP500/USDC:USDC"]["last"] == pytest.approx(7_171.2)
    assert out["BTC/USDC:USDC"]["last"] == pytest.approx(100_000.0)
    assert out["BTC/USDC:USDC"]["source"] == "hyperliquid_all_mids"


@pytest.mark.asyncio
async def test_fetch_hip3_tickers_matches_asset_suffix_names():
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "base": "XYZ-SP500",
            "baseName": "xyz:SP500",
            "info": {"name": "xyz:SP500"},
        }
    }

    class FakeCCA:
        async def fetch(self, url, method=None, headers=None, body=None):
            return [
                {"universe": [{"name": "SP500"}]},
                [{"midPx": "7171.2", "markPx": "7171.4"}],
            ]

    bot.cca = FakeCCA()
    bot._hl_info_url = lambda: "https://example.invalid/info"

    out = await bot._fetch_hip3_tickers_for_symbols("xyz", ["XYZ-SP500/USDC:USDC"])

    assert out["XYZ-SP500/USDC:USDC"]["last"] == pytest.approx(7171.2)
    assert out["XYZ-SP500/USDC:USDC"]["source"] == "hyperliquid_hip3_mid_fallback"


def test_hip3_ticker_labels_real_asset_context_source():
    ticker = HyperliquidBot._hip3_ticker_from_asset_ctx(
        "XYZ-SP500/USDC:USDC",
        {"impactPxs": ["7170.0", "7172.0"], "midPx": "7171.0"},
    )

    assert ticker["bid"] == pytest.approx(7170.0)
    assert ticker["ask"] == pytest.approx(7172.0)
    assert ticker["last"] == pytest.approx(7171.0)
    assert ticker["source"] == "hyperliquid_hip3_asset_ctx"


def test_hip3_ticker_clamps_one_sided_impact_fallback_to_prevent_crossed_bbo():
    non_crossing = HyperliquidBot._hip3_ticker_from_asset_ctx(
        "XYZ-SP500/USDC:USDC",
        {"impactPxs": ["7165.0", None], "midPx": "7170.0"},
    )
    assert non_crossing["bid"] == pytest.approx(7165.0)
    assert non_crossing["ask"] == pytest.approx(7170.0)
    assert non_crossing["last"] == pytest.approx(7170.0)
    assert non_crossing["source"] == "hyperliquid_hip3_mid_fallback"

    missing_ask = HyperliquidBot._hip3_ticker_from_asset_ctx(
        "XYZ-SP500/USDC:USDC",
        {"impactPxs": ["7175.0", None], "oraclePx": "7170.0"},
    )
    assert missing_ask["bid"] == pytest.approx(7175.0)
    assert missing_ask["ask"] == pytest.approx(7175.0)
    assert missing_ask["last"] == pytest.approx(7170.0)
    assert missing_ask["bid"] <= missing_ask["ask"]
    assert missing_ask["source"] == "hyperliquid_hip3_mid_fallback"

    missing_bid = HyperliquidBot._hip3_ticker_from_asset_ctx(
        "XYZ-SP500/USDC:USDC",
        {"impactPxs": ["0", "7165.0"], "markPx": "7170.0"},
    )
    assert missing_bid["bid"] == pytest.approx(7165.0)
    assert missing_bid["ask"] == pytest.approx(7165.0)
    assert missing_bid["last"] == pytest.approx(7170.0)
    assert missing_bid["bid"] <= missing_bid["ask"]
    assert missing_bid["source"] == "hyperliquid_hip3_mid_fallback"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_ctx", "expected_reason"),
    [
        (
            {"impactPxs": ["7180.0", "7170.0"], "markPx": "9000.0"},
            "hip3_quote_crossed_impact_pxs",
        ),
        (
            {"impactPxs": ["inf", "7165.0"], "markPx": "7170.0"},
            "hip3_quote_invalid_impact_pxs",
        ),
        (
            {"impactPxs": ["7165.0", "nan"], "markPx": "7170.0"},
            "hip3_quote_invalid_impact_pxs",
        ),
        (
            {"impactPxs": [True, "7165.0"], "markPx": "7170.0"},
            "hip3_quote_invalid_impact_pxs",
        ),
        (
            {"impactPxs": ["7165.0", None], "midPx": "inf", "markPx": "nan", "oraclePx": "-5.0"},
            "hip3_quote_invalid_reference_price",
        ),
    ],
)
async def test_hip3_ticker_rejects_two_sided_crossed_or_non_finite_inputs_at_provider(
    bad_ctx, expected_reason
):
    from live.event_bus import EventTypes, ListEventSink, LiveEventPipeline
    from live.market_snapshot import MarketSnapshotProvider, MarketSnapshotUnavailable

    assert HyperliquidBot._hip3_ticker_from_asset_ctx("XYZ-SP500/USDC:USDC", bad_ctx) is None

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.exchange = "hyperliquid"
    bot.user = "hl_01"
    bot.bot_id = "bot_1"
    sink = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "base": "XYZ-SP500",
            "baseName": "xyz:SP500",
            "info": {"name": "xyz:SP500"},
        }
    }
    bot._get_hl_dex_for_symbol = lambda symbol: "xyz"

    class FakeCCA:
        async def fetch(self, url, method=None, headers=None, body=None):
            return [{"universe": [{"name": "SP500"}]}, [bad_ctx]]

    bot.cca = FakeCCA()
    bot._hl_info_url = lambda: "https://example.invalid/info"

    async def fake_fetch_tickers():
        return {}

    bot.fetch_tickers = fake_fetch_tickers
    provider = MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=bot.fetch_tickers,
        fetch_tickers_for_symbols=bot.fetch_tickers_for_symbols,
        ticker_strategy="symbols",
    )
    try:
        with pytest.raises(MarketSnapshotUnavailable):
            await provider.get_snapshots(["XYZ-SP500/USDC:USDC"], refresh=True)
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(sink.events) == 1
        event = sink.events[0]
        assert event.event_type == EventTypes.MARKET_QUOTE_DIAGNOSTIC
        assert event.status == "skipped"
        assert event.level == "debug"
        assert event.symbol == "XYZ-SP500/USDC:USDC"
        assert event.reason_code == expected_reason
        assert event.data["disposition"] == "rejected"
    finally:
        assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ctx", "expected_bid", "expected_ask", "expected_last", "expected_source", "expected_skipped"),
    [
        (
            {"impactPxs": ["7165.0", None], "midPx": "inf", "markPx": "7170.0"},
            7165.0,
            7170.0,
            7170.0,
            "hyperliquid_hip3_mid_fallback",
            ["midPx"],
        ),
        (
            {"impactPxs": ["100.0", "101.0"], "midPx": "nan", "markPx": "100.5"},
            100.0,
            101.0,
            100.5,
            "hyperliquid_hip3_asset_ctx",
            ["midPx"],
        ),
        (
            {"impactPxs": ["100.0", "101.0"], "midPx": "-1", "markPx": "n/a", "oraclePx": "100.25"},
            100.0,
            101.0,
            100.25,
            "hyperliquid_hip3_asset_ctx",
            ["midPx", "markPx"],
        ),
        (
            {"impactPxs": ["99.0", "101.0"], "midPx": "100.0", "oraclePx": "NaN"},
            99.0,
            101.0,
            100.0,
            "hyperliquid_hip3_asset_ctx",
            [],
        ),
        (
            {"impactPxs": ["4.0", "6.0"], "midPx": "5.0", "markPx": "inf"},
            4.0,
            6.0,
            5.0,
            "hyperliquid_hip3_asset_ctx",
            [],
        ),
    ],
)
async def test_hip3_ticker_skips_unusable_references_and_ignores_unused_lower_priority_fields_at_provider(
    ctx,
    expected_bid,
    expected_ask,
    expected_last,
    expected_source,
    expected_skipped,
    caplog,
):
    import logging as stdlib_logging
    from live.event_bus import (
        ConsoleSummarySink,
        EventTypes,
        ListEventSink,
        LiveEventPipeline,
        ReasonCodes,
    )
    from live.market_snapshot import MarketSnapshotProvider

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.exchange = "hyperliquid"
    bot.user = "hl_01"
    bot.bot_id = "bot_1"
    bot.live_event_console_enabled = True
    sink = ListEventSink()
    console_logger = stdlib_logging.getLogger("test.hip3.quote.console")
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
        console_sink=ConsoleSummarySink(console_logger),
    )
    bot.markets_dict = {
        "XYZ-SP500/USDC:USDC": {
            "base": "XYZ-SP500",
            "baseName": "xyz:SP500",
            "info": {"name": "xyz:SP500"},
        }
    }
    bot._get_hl_dex_for_symbol = lambda symbol: "xyz"

    class FakeCCA:
        async def fetch(self, url, method=None, headers=None, body=None):
            return [{"universe": [{"name": "SP500"}]}, [ctx]]

    bot.cca = FakeCCA()
    bot._hl_info_url = lambda: "https://example.invalid/info"

    async def fake_fetch_tickers():
        return {}

    bot.fetch_tickers = fake_fetch_tickers
    provider = MarketSnapshotProvider(
        exchange_name="hyperliquid",
        fetch_tickers=bot.fetch_tickers,
        fetch_tickers_for_symbols=bot.fetch_tickers_for_symbols,
        ticker_strategy="symbols",
    )
    try:
        with caplog.at_level("DEBUG"):
            snapshots = await provider.get_snapshots(["XYZ-SP500/USDC:USDC"], refresh=True)
        snap = snapshots["XYZ-SP500/USDC:USDC"]
        assert snap.bid == pytest.approx(expected_bid)
        assert snap.ask == pytest.approx(expected_ask)
        assert snap.last == pytest.approx(expected_last)
        assert snap.source == expected_source
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        if expected_skipped:
            assert len(sink.events) == 1
            event = sink.events[0]
            assert event.event_type == EventTypes.MARKET_QUOTE_DIAGNOSTIC
            assert event.status == "degraded"
            assert event.level == "debug"
            assert event.reason_code == ReasonCodes.HIP3_QUOTE_INVALID_REFERENCE_SKIPPED
            assert event.data["skipped_fields"] == expected_skipped
            console_records = [
                r for r in caplog.records if "HIP-3 invalid reference skipped" in r.getMessage()
            ]
            assert len(console_records) == 1
        else:
            assert sink.events == []
    finally:
        assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_adjust_min_cost_on_error_handles_missing_or_punctuated_asset_tag():
    import json

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {
        "BTC/USDC:USDC": {"info": {"baseId": "0"}},
        "ETH/USDC:USDC": {"info": {"baseId": 1}},
        "BOOL/USDC:USDC": {"info": {"baseId": True}},
    }
    bot.min_costs = {
        "BTC/USDC:USDC": 10.0,
        "ETH/USDC:USDC": 10.0,
        "BOOL/USDC:USDC": 10.0,
    }

    no_asset_payload = {
        "response": {
            "data": {
                "statuses": [
                    {"error": "Order must have minimum value of $10."}
                ]
            }
        }
    }
    adjusted = bot.adjust_min_cost_on_error(
        Exception(f"hyperliquid {json.dumps(no_asset_payload)}"),
        order={"symbol": "BTC/USDC:USDC"},
    )
    assert adjusted is True
    assert bot.min_costs["BTC/USDC:USDC"] == pytest.approx(11.0)

    punctuated_payload = {
        "response": {
            "data": {
                "statuses": [
                    {"error": "Order must have minimum value of $10. asset=0."}
                ]
            }
        }
    }
    adjusted_str_id = bot.adjust_min_cost_on_error(
        Exception(f"hyperliquid {json.dumps(punctuated_payload)}"),
    )
    assert adjusted_str_id is True
    assert bot.min_costs["BTC/USDC:USDC"] == pytest.approx(12.1)

    # Bool baseId=True must never match asset=1 when ETH is absent
    bot_bool = HyperliquidBot.__new__(HyperliquidBot)
    bot_bool.markets_dict = {"BOOL/USDC:USDC": {"info": {"baseId": True}}}
    bot_bool.min_costs = {"BOOL/USDC:USDC": 10.0}
    bool_payload = {
        "response": {"data": {"statuses": [{"error": "Order must have minimum value of $10. asset=1"}]}}
    }
    assert bot_bool.adjust_min_cost_on_error(Exception(f"hyperliquid {json.dumps(bool_payload)}")) is False
    assert bot_bool.min_costs["BOOL/USDC:USDC"] == pytest.approx(10.0)
