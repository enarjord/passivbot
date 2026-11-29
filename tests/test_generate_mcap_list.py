import json

import ccxt
import requests

from tools import generate_mcap_list as mcap


def _response(status, rows=None):
    result = requests.Response()
    result.status_code = status
    result.url = "https://example.invalid/markets"
    result._content = json.dumps(rows).encode()
    return result


def _bitcoin():
    return {
        "symbol": "btc",
        "market_cap": 1_000_000_000,
        "total_volume": 200_000_000,
        "current_price": 20_000,
        "circulating_supply": 50_000,
    }


def test_rate_limit_after_partial_fetch_preserves_both_outputs(tmp_path, monkeypatch, capsys):
    short = tmp_path / "list.json"
    full = tmp_path / "list_full.json"
    short.write_text('["ETH"]')
    full.write_text('{"ETH": {}}')

    def get(_url, *, params, timeout):
        assert timeout > 0
        return _response(200, [_bitcoin()]) if params["page"] == 1 else _response(429)

    monkeypatch.setattr(mcap.requests, "get", get)
    assert mcap.main(["-n", "2", "-o", str(short)]) == 1
    assert "429" in capsys.readouterr().err
    assert short.read_text() == '["ETH"]'
    assert full.read_text() == '{"ETH": {}}'


def test_gate_filter_missing_caps_and_suffixless_output(tmp_path, monkeypatch):
    class Gate:
        def __init__(self, config):
            assert config["timeout"] > 0
            assert config["options"]["defaultType"] == "swap"

        def fetch_markets(self):
            return [{"symbol": "BTC/USDT:USDT", "swap": True, "active": True}]

    def get(_url, *, params, timeout):
        assert timeout > 0
        return _response(
            200,
            [
                {"symbol": "no-cap", "market_cap": None},
                {"symbol": "zero-cap", "market_cap": 0},
                _bitcoin(),
            ],
        )

    monkeypatch.setattr(ccxt, "gate", Gate)
    monkeypatch.setattr(mcap.requests, "get", get)
    output = tmp_path / "coins"
    assert mcap.main(["-n", "1", "-e", "gateio", "-o", str(output)]) == 0
    assert json.loads(output.read_text()) == ["BTC"]
    full = json.loads(output.with_name("coins_full.json").read_text())
    assert full["BTC"]["liquidity_ratio"] == 0.2


def test_exchange_filter_failure_preserves_outputs(tmp_path, monkeypatch, capsys):
    def fail(_self):
        raise ccxt.ExchangeNotAvailable("market service unavailable")

    def unexpected_request(*args, **kwargs):
        raise AssertionError("CoinGecko should not be queried after a required filter fails")

    monkeypatch.setattr(ccxt.gate, "fetch_markets", fail)
    monkeypatch.setattr(mcap.requests, "get", unexpected_request)
    output = tmp_path / "coins.json"
    output.write_text('["BTC"]')
    assert mcap.main(["-e", "gateio", "-o", str(output)]) == 1
    assert "gateio" in capsys.readouterr().err
    assert output.read_text() == '["BTC"]'
    assert not output.with_name("coins_full.json").exists()


def test_both_outputs_are_staged_before_first_replacement(tmp_path, monkeypatch, capsys):
    output = tmp_path / "coins.json"
    full = tmp_path / "coins_full.json"
    output.write_text('["ETH"]')
    full.write_text('{"ETH": {}}')
    monkeypatch.setattr(mcap, "get_top_market_caps", lambda *_: {"BTC": {}})
    dump = json.dump

    def fail_short_list(payload, stream):
        if isinstance(payload, list):
            raise OSError("staging failed")
        dump(payload, stream)

    monkeypatch.setattr(mcap.json, "dump", fail_short_list)
    assert mcap.main(["-o", str(output)]) == 1
    assert "staging failed" in capsys.readouterr().err
    assert output.read_text() == '["ETH"]'
    assert full.read_text() == '{"ETH": {}}'
