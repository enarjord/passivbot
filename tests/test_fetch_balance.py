import ccxt
import pytest

from tools.fetch_balance import build_exchange


@pytest.mark.parametrize(
    "venue,client_id",
    [
        ("binance", "binanceusdm"),
        ("BINANCEUSDM", "binanceusdm"),
        ("bitget", "bitget"),
        ("bybit", "bybit"),
        ("gateio", "gate"),
        ("gate", "gate"),
        ("hyperliquid", "hyperliquid"),
        ("kucoin", "kucoinfutures"),
        ("kucoinfutures", "kucoinfutures"),
        ("okx", "okx"),
        ("weex", "weex"),
    ],
)
def test_fetch_balance_builds_futures_client_without_mutating_class(venue, client_id):
    client_class = getattr(ccxt, client_id)
    class_options = getattr(client_class, "options", None)
    supplied = {"defaultType": "spot", "sentinel": True}
    client = build_exchange({"exchange": venue, "ccxt": {"options": supplied}})
    assert client.id == client_id
    assert client.options["defaultType"] == "swap"
    assert client.options["sentinel"] is True
    assert supplied == {"defaultType": "spot", "sentinel": True}
    assert getattr(client_class, "options", None) is class_options


def test_fetch_balance_uses_lighter_dedicated_client(monkeypatch):
    from exchanges import lighter_balance, lighter_credentials

    monkeypatch.setattr(
        lighter_credentials, "client_config", lambda user: {"account": user["index"]}
    )
    monkeypatch.setattr(lighter_balance, "SyncLighterBalance", lambda config: config)
    assert build_exchange({"exchange": "lighter", "index": 1}) == {"account": 1}
