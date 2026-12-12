import numpy as np
import pytest

from test_limit_order_fill_buffer import _native_args


@pytest.fixture(scope="module")
def native():
    import passivbot_rust
    from rust_utils import verify_loaded_runtime_extension

    assert not getattr(passivbot_rust, "__is_stub__", False)
    verify_loaded_runtime_extension()
    return passivbot_rust


@pytest.mark.parametrize("bundled", [False, True])
@pytest.mark.parametrize("field", ["exchange_params_list", "backtest_params.coins"])
@pytest.mark.parametrize("count", [0, 2])
def test_per_coin_lengths(native, bundled, field, count):
    candles, btc, bot, strategy, exchange, params = _native_args()
    if field == "exchange_params_list":
        exchange = exchange * count
    else:
        # Isolate packet cardinality from the HSL coin-name membership check.
        params["equity_hard_stop_loss"]["coins"] = {}
        params["coins"] *= count
        params["inception_timestamps_ms"] = []

    if bundled:
        from test_hlcvs_bundle import _base_meta

        timestamps = params["first_timestamp_ms"] + np.arange(len(btc)) * 60_000
        bundle = native.HlcvsBundle(candles, btc, timestamps, _base_meta())
        params["metrics_only"] = True

    with pytest.raises(
        ValueError, match=rf"{field} length \({count}\).*bot_params length \(1\)"
    ):
        if bundled:
            native.run_backtest_bundle(bundle, bot, strategy, exchange, params)
        else:
            native.run_backtest(candles, btc, bot, strategy, exchange, params)


@pytest.mark.parametrize("scope", ["backtest", "exchange"])
@pytest.mark.parametrize("field", ["maker_fee_fraction", "taker_fee_fraction"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_fees(native, scope, field, value):
    args = _native_args()
    packet = args[-1] if scope == "backtest" else args[-2][0]
    packet[field] = value
    with pytest.raises(ValueError, match=rf"{field} must be finite"):
        native.run_backtest(*args)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, -0.1, float(2 ** (np.dtype(np.uintp).itemsize * 8))],
)
def test_invalid_n_positions(native, value):
    args = _native_args()
    args[2][0]["long"]["n_positions"] = value
    with pytest.raises(ValueError, match="n_positions"):
        native.run_backtest(*args)


@pytest.mark.parametrize(
    ("value", "has_fills"), [(0.49, False), (0.5, True), (2.0, True)]
)
def test_n_positions_rounding(native, value, has_fills):
    args = _native_args()
    args[2][0]["long"]["n_positions"] = value
    fills = native.run_backtest(*args)[0]
    assert (len(fills) > 0) == has_fills


def test_empty_active_coin_set(native):
    candles, btc, _, _, _, params = _native_args()
    params["equity_hard_stop_loss"]["coins"] = {}
    params.update(coins=[], inception_timestamps_ms=[], active_coin_indices=[])
    with pytest.raises(ValueError, match="bot_params must contain at least one coin"):
        native.run_backtest(candles, btc, [], [], [], params)


def _price_params(strategy):
    return strategy.get("entry", strategy)


def _strategy_payload(kind, *, invalid_side=None):
    from backtest import build_backtest_payload
    from config import prepare_config
    from tools.gpu_parity import build_parser, fixture_inputs

    args = build_parser().parse_args(
        ["--fixture", kind, "--sides", "long", "--bars", "512", "--coins", "2"]
    )
    config, candles, markets, btc, stamps = fixture_inputs(args)
    coins = config["backtest"].pop("coins")
    for side in ("long", "short"):
        price = _price_params(config["bot"][side]["strategy"][kind])
        price["ema_span_0_minutes"] = -2.5 if side == invalid_side else 2.5
        price["ema_span_1_minutes"] = 7.25
    config = prepare_config(config, verbose=False)
    config["backtest"]["coins"] = coins
    payload = build_backtest_payload(candles, markets, config, "binance", btc, stamps)
    assert payload.backtest_params["side_activation"] == {"long": True, "short": False}
    return payload


def _run_strategy(native, payload, bundled):
    args = (
        payload.bot_params_list,
        payload.strategy_params_list,
        payload.exchange_params,
        payload.backtest_params,
    )
    if bundled:
        return native.run_backtest_bundle(payload.bundle, *args)
    return native.run_backtest(payload.bundle.hlcvs, payload.bundle.btc_usd, *args)


@pytest.mark.parametrize("bundled", [False, True])
@pytest.mark.parametrize("kind", ["trailing_martingale", "ema_anchor"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_negative_price_span_from_prepared_config(native, bundled, kind, side):
    payload = _strategy_payload(kind, invalid_side=side)
    with pytest.raises(ValueError, match=rf"strategy_params\[0\]\.{side}.*ema_span_0_minutes"):
        _run_strategy(native, payload, bundled)


@pytest.mark.parametrize("bundled", [False, True])
@pytest.mark.parametrize("kind", ["trailing_martingale", "ema_anchor"])
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_invalid_second_price_span_on_later_coin(native, bundled, kind, value):
    payload = _strategy_payload(kind)
    _price_params(payload.strategy_params_list[1]["short"])["ema_span_1_minutes"] = value
    with pytest.raises(ValueError, match=r"strategy_params\[1\]\.short.*ema_span_1_minutes"):
        _run_strategy(native, payload, bundled)


@pytest.mark.parametrize("bundled", [False, True])
@pytest.mark.parametrize("side", ["long", "short"])
def test_invalid_gate_mode(native, bundled, side):
    payload = _strategy_payload("trailing_martingale")
    payload.strategy_params_list[1][side]["entry"]["ema_gate_mode"] = "invalid_gate"
    with pytest.raises(
        ValueError, match=rf"strategy_params\[1\]\.{side}.*entry\.ema_gate_mode.*invalid_gate"
    ):
        _run_strategy(native, payload, bundled)


@pytest.mark.parametrize("kind", ["trailing_martingale", "ema_anchor"])
def test_fractional_price_spans_and_gate_modes(native, kind):
    payload = _strategy_payload(kind)
    modes = ["disabled", "all", "reentry", "initial"] if kind == "trailing_martingale" else [None]
    for mode in modes:
        for pair in payload.strategy_params_list:
            for strategy in pair.values():
                price = _price_params(strategy)
                assert (price["ema_span_0_minutes"], price["ema_span_1_minutes"]) == (2.5, 7.25)
                if mode is not None:
                    price["ema_gate_mode"] = mode
        expected = _run_strategy(native, payload, False)
        assert len(expected[0]) > 0
        np.testing.assert_equal(_run_strategy(native, payload, True), expected)
        if mode == "initial":
            for pair in payload.strategy_params_list:
                for strategy in pair.values():
                    del strategy["entry"]["ema_gate_mode"]
            for bundled in (False, True):
                np.testing.assert_equal(_run_strategy(native, payload, bundled), expected)
