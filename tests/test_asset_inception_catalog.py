import pytest

from asset_inception import resolve_asset_inception
from asset_inception_catalog import (
    asset_venue_bindings,
    is_non_crypto_instrument,
    resolve_asset_identity,
)


def market(base, native_id, info=None, *, quote="USDT"):
    return {
        "id": native_id,
        "base": base,
        "symbol": f"{base}/{quote}:{quote}",
        "quote": quote,
        "settle": quote,
        "swap": True,
        "info": info or {},
    }


def test_okx_equity_qnt_cannot_inherit_quant_token_history():
    equity = market("QNT", "QNT-USDT-SWAP", {"category": "1", "instCategory": "3"})
    assert is_non_crypto_instrument("okx", equity)
    assert resolve_asset_identity("okx", equity) is None

    legacy_snapshot = market("QNT", "QNT-USDT-SWAP", {"category": "1"})
    assert is_non_crypto_instrument("okx", legacy_snapshot)

    crypto = market("QUANT", "QUANT-USDT-SWAP", {"instCategory": "1"})
    quant = resolve_asset_identity("okx", crypto)
    assert not is_non_crypto_instrument("okx", crypto)
    assert quant.cmc_id == 3155
    assert ("okx", "QUANT-USDT-SWAP", "QUANT/USDT:USDT") in asset_venue_bindings(quant)
    assert ("okx", "QNT-USDT-SWAP", "QNT/USDT:USDT") not in asset_venue_bindings(quant)


@pytest.mark.parametrize(
    ("first", "second", "cmc_id"),
    [
        (("binanceusdm", "TON", "TONUSDT"), ("okx", "GRAM", "GRAM-USDT-SWAP"), 11419),
        (("okx", "MATIC", "MATIC-USDT-SWAP"), ("gate", "POL", "POL_USDT"), 28321),
        (("binance", "LEND", "LENDUSDT"), ("okx", "AAVE", "AAVE-USDT-SWAP"), 7278),
        (("okx", "RNDR", "RNDR-USDT-SWAP"), ("okx", "RENDER", "RENDER-USDT-SWAP"), 5690),
    ],
)
def test_verified_rename_and_migration_resolve_to_one_asset(first, second, cmc_id):
    identity = resolve_asset_identity(first[0], market(first[1], first[2]))
    assert identity.cmc_id == cmc_id
    assert identity == resolve_asset_identity(second[0], market(second[1], second[2]))


@pytest.mark.parametrize(
    ("exchange", "base", "native_id"),
    [
        ("okx", "APX", "APX-USDT-SWAP"),
        ("anything", "BTW", "BTWUSDT"),
        ("okx", "BTC", "NOT-BITCOIN-USDT-SWAP"),
        ("binance", "XBT", "BTCUSDT"),
    ],
)
def test_symbol_or_contract_id_alone_cannot_supply_asset_identity(exchange, base, native_id):
    assert resolve_asset_identity(exchange, market(base, native_id)) is None


def test_premarket_perpetual_cannot_supply_asset_identity():
    premarket = market("CC", "CC_USDT", {"is_pre_market": True})
    assert resolve_asset_identity("gateio", premarket) is None


def test_reused_okx_market_code_cannot_supply_previous_asset_identity():
    reviewed = market("BTW", "BTW-USDT-SWAP", {"instIdCode": 523548})
    assert resolve_asset_identity("okx", reviewed).cmc_id == 39158
    changed = market("BTW", "BTW-USDT-SWAP", {"instIdCode": 999000})
    assert resolve_asset_identity("okx", changed) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("exchange", ["binanceusdm", "bybit"])
async def test_trx_perpetual_resolves_reviewed_age_offline(exchange, tmp_path):
    instrument = market("TRX", "TRXUSDT")
    facts = await resolve_asset_inception(
        {"TRX": [(exchange, instrument)]}, allow_remote=False, cache_dir=tmp_path
    )

    assert facts["TRX"].asset_id == "coinmarketcap:1958"
    assert facts["TRX"].timestamp_ms == 1509422520000
    assert not facts["TRX"].is_provisional


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base", "native_id", "cmc_id", "timestamp_ms"),
    [
        ("DYDX", "DYDXUSDT", 28324, 1631152859999),
        ("SHIB1000", "SHIB1000USDT", 5994, 1620644459999),
        ("VET", "VETUSDT", 3077, 1532491259999),
    ],
)
async def test_bybit_reviewed_spot_history_offline(base, native_id, cmc_id, timestamp_ms, tmp_path):
    """Use the verified spot candle close only for the exact Bybit perpetual."""
    facts = await resolve_asset_inception(
        {
            "matched": [("bybit", market(base, native_id))],
            "premarket": [("bybit", market(base, native_id, {"isPreListing": True}))],
            "wrong_base": [("bybit", market("SHIB", native_id))],
            "wrong_id": [("bybit", market(base, "SHIBUSDT"))],
        },
        allow_remote=False,
        cache_dir=tmp_path,
    )
    assert set(facts) == {"matched"}
    assert facts["matched"].asset_id == f"coinmarketcap:{cmc_id}"
    assert facts["matched"].timestamp_ms == timestamp_ms
    assert not facts["matched"].is_provisional
