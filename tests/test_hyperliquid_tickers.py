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
    missing_ask = HyperliquidBot._hip3_ticker_from_asset_ctx(
        "XYZ-SP500/USDC:USDC",
        {"impactPxs": ["7175.0", None], "oraclePx": "7170.0"},
    )
    assert missing_ask["bid"] == pytest.approx(7175.0)
    assert missing_ask["ask"] == pytest.approx(7175.0)
    assert missing_ask["bid"] <= missing_ask["ask"]
    assert missing_ask["source"] == "hyperliquid_hip3_mid_fallback"

    missing_bid = HyperliquidBot._hip3_ticker_from_asset_ctx(
        "XYZ-SP500/USDC:USDC",
        {"impactPxs": ["0", "7165.0"], "markPx": "7170.0"},
    )
    assert missing_bid["bid"] == pytest.approx(7165.0)
    assert missing_bid["ask"] == pytest.approx(7165.0)
    assert missing_bid["bid"] <= missing_bid["ask"]
    assert missing_bid["source"] == "hyperliquid_hip3_mid_fallback"


def test_adjust_min_cost_on_error_handles_missing_or_punctuated_asset_tag():
    import json

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.markets_dict = {
        "BTC/USDC:USDC": {"info": {"baseId": "0"}},
        "ETH/USDC:USDC": {"info": {"baseId": 1}},
    }
    bot.min_costs = {"BTC/USDC:USDC": 10.0, "ETH/USDC:USDC": 10.0}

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
