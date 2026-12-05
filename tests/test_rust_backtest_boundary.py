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
