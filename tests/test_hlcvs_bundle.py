import numpy as np
import pytest

pbr = pytest.importorskip("passivbot_rust")

if not hasattr(pbr, "HlcvsBundle"):
    pytest.skip("passivbot_rust built without HlcvsBundle", allow_module_level=True)

from backtest import (
    BacktestPayload,
    subset_backtest_payload,
    _build_hlcvs_bundle,
)


def _base_meta():
    return {
        "requested_start_timestamp_ms": 0,
        "effective_start_timestamp_ms": 0,
        "warmup_minutes_requested": 0,
        "warmup_minutes_provided": 0,
        "coins": [
            {
                "index": 0,
                "symbol": "BTC/USDT:USDT",
                "coin": "BTC",
                "exchange": "binanceusdm",
                "quote": "USDT",
                "base": "BTC",
                "qty_step": 0.001,
                "price_step": 0.1,
                "min_qty": 0.001,
                "min_cost": 10.0,
                "c_mult": 1.0,
                "maker_fee_fraction": 0.0002,
                "taker_fee_fraction": 0.0004,
                "first_valid_index": 0,
                "last_valid_index": 1,
                "warmup_minutes": 0,
                "trade_start_index": 0,
            }
        ],
    }


def test_hlcvs_bundle_roundtrip_meta():
    hlcvs = np.zeros((2, 1, 4), dtype=np.float64)
    btc = np.zeros(2, dtype=np.float64)
    timestamps = np.array([0, 60_000], dtype=np.int64)
    bundle = pbr.HlcvsBundle(hlcvs, btc, timestamps, _base_meta())
    assert bundle.coins_len() == 1
    meta = bundle.meta
    assert meta["coins"][0]["symbol"] == "BTC/USDT:USDT"
    btc_meta = bundle.coin_meta("BTC")
    assert btc_meta is not None
    assert pytest.approx(btc_meta["qty_step"]) == 0.001


def test_hlcvs_bundle_validates_shapes():
    hlcvs = np.zeros((2, 1, 4), dtype=np.float64)
    btc = np.zeros(2, dtype=np.float64)
    timestamps = np.array([0], dtype=np.int64)
    with pytest.raises(ValueError):
        pbr.HlcvsBundle(hlcvs, btc, timestamps, _base_meta())


@pytest.fixture(scope="module")
def single_coin_payload():
    from backtest import build_backtest_payload
    from rust_utils import verify_loaded_runtime_extension
    from tools.gpu_parity import build_parser, fixture_inputs

    verify_loaded_runtime_extension()
    args = build_parser().parse_args(
        ["--fixture", "trailing_martingale", "--sides", "long", "--bars", "512", "--coins", "1"]
    )
    config, candles, markets, btc, stamps = fixture_inputs(args)
    return build_backtest_payload(candles, markets, config, "binance", btc, stamps)


@pytest.mark.parametrize("shape", [(0, 1, 4), (512, 1, 3)])
def test_hlcvs_shape_bounds_reject_invalid_inputs(single_coin_payload, shape):
    payload = single_coin_payload
    bundle = payload.bundle
    timesteps, _, features = shape
    candles = bundle.hlcvs[:timesteps, :, :features]
    btc = bundle.btc_usd[:timesteps]
    expected_shape = f"shape {list(shape)}"
    with pytest.raises(ValueError) as bundle_error:
        pbr.HlcvsBundle(candles, btc, bundle.timestamps[:timesteps], bundle.meta)
    assert expected_shape in str(bundle_error.value)

    with pytest.raises(ValueError) as raw_error:
        pbr.run_backtest(
            candles, btc, payload.bot_params_list, payload.strategy_params_list,
            payload.exchange_params, payload.backtest_params,
        )
    assert expected_shape in str(raw_error.value)


def test_backtest_ignores_extra_hlcvs_features(single_coin_payload):
    payload = single_coin_payload
    bundle = payload.bundle
    params = (
        payload.bot_params_list, payload.strategy_params_list,
        payload.exchange_params, payload.backtest_params,
    )
    expected = pbr.run_backtest(bundle.hlcvs, bundle.btc_usd, *params)
    candles = np.concatenate((bundle.hlcvs, np.full_like(bundle.hlcvs[:, :, :1], np.nan)), axis=2)
    extended = pbr.HlcvsBundle(candles, bundle.btc_usd, bundle.timestamps, bundle.meta)
    np.testing.assert_equal(pbr.run_backtest_bundle(extended, *params), expected)
    np.testing.assert_equal(pbr.run_backtest(candles, bundle.btc_usd, *params), expected)


def _payload_two_coins():
    hlcvs = np.zeros((2, 2, 4), dtype=np.float64)
    btc = np.zeros(2, dtype=np.float64)
    timestamps = np.array([0, 60_000], dtype=np.int64)
    meta = _base_meta()
    coin2 = meta["coins"][0].copy()
    coin2.update(
        {
            "index": 1,
            "symbol": "ETH/USDT:USDT",
            "coin": "ETH",
            "base": "ETH",
        }
    )
    meta["coins"].append(coin2)
    bundle = pbr.HlcvsBundle(hlcvs, btc, timestamps, meta)
    backtest_params = {
        "coins": ["BTC/USDT:USDT", "ETH/USDT:USDT"],
        "first_valid_indices": [0, 0],
        "last_valid_indices": [1, 1],
        "warmup_minutes": [0, 0],
        "trade_start_indices": [0, 0],
        "requested_start_timestamp_ms": 0,
        "first_timestamp_ms": 0,
    }
    return BacktestPayload(
        bundle=bundle,
        bot_params_list=["bp0", "bp1"],
        strategy_params_list=["sp0", "sp1"],
        exchange_params=["ex0", "ex1"],
        backtest_params=backtest_params,
    )


def test_subset_backtest_payload_by_index():
    payload = _payload_two_coins()
    subset = subset_backtest_payload(payload, coin_indices=[1])
    assert subset.bundle.meta["coins"][0]["symbol"] == "ETH/USDT:USDT"
    assert subset.bundle.hlcvs.shape[1] == 1
    assert subset.bot_params_list == ["bp1"]
    assert subset.strategy_params_list == ["sp1"]
    assert subset.exchange_params == ["ex1"]
    assert subset.backtest_params["coins"] == ["ETH/USDT:USDT"]


def test_build_hlcvs_bundle_applies_coin_indices():
    hlcvs = np.zeros((3, 5, 4), dtype=np.float64)
    btc = np.zeros(3, dtype=np.float64)
    timestamps = np.array([0, 60_000, 120_000], dtype=np.int64)
    coins_order = ["COIN_A", "COIN_B", "COIN_C"]
    mss = {coin: {"symbol": f"{coin}/USDT:USDT"} for coin in coins_order}
    first_valid = [0, 0, 0]
    last_valid = [2, 2, 2]
    warmup = [0, 0, 0]
    trade_start = [0, 0, 0]
    bundle_meta_base = {
        "requested_start_timestamp_ms": 0,
        "effective_start_timestamp_ms": 0,
        "warmup_minutes_requested": 0,
        "warmup_minutes_provided": 0,
    }
    bundle = _build_hlcvs_bundle(
        hlcvs,
        btc,
        timestamps,
        "binanceusdm",
        mss,
        coins_order,
        first_valid,
        last_valid,
        warmup,
        trade_start,
        bundle_meta_base,
        coin_indices=[0, 2, 4],
    )
    assert bundle.hlcvs.shape[1] == 5
    assert len(bundle.meta["coins"]) == 3
    assert bundle.meta["active_coin_indices"] == [0, 2, 4]
    assert [coin["index"] for coin in bundle.meta["coins"]] == [0, 2, 4]


def test_hlcvs_bundle_rejects_sparse_metadata_without_active_indices():
    hlcvs = np.zeros((3, 5, 4), dtype=np.float64)
    btc = np.zeros(3, dtype=np.float64)
    timestamps = np.array([0, 60_000, 120_000], dtype=np.int64)
    meta = _base_meta()
    with pytest.raises(ValueError, match="coin metadata length"):
        pbr.HlcvsBundle(hlcvs, btc, timestamps, meta)


def test_build_hlcvs_bundle_rejects_out_of_range_active_coin_index():
    hlcvs = np.zeros((3, 5, 4), dtype=np.float64)
    btc = np.zeros(3, dtype=np.float64)
    timestamps = np.array([0, 60_000, 120_000], dtype=np.int64)
    coins_order = ["COIN_A"]
    mss = {"COIN_A": {"symbol": "COIN_A/USDT:USDT"}}
    bundle_meta_base = {
        "requested_start_timestamp_ms": 0,
        "effective_start_timestamp_ms": 0,
        "warmup_minutes_requested": 0,
        "warmup_minutes_provided": 0,
    }
    with pytest.raises(ValueError, match="outside hlcvs coin dimension"):
        _build_hlcvs_bundle(
            hlcvs,
            btc,
            timestamps,
            "binanceusdm",
            mss,
            coins_order,
            [0],
            [2],
            [0],
            [0],
            bundle_meta_base,
            coin_indices=[5],
        )


def test_build_hlcvs_bundle_rejects_duplicate_active_coin_index():
    hlcvs = np.zeros((3, 5, 4), dtype=np.float64)
    btc = np.zeros(3, dtype=np.float64)
    timestamps = np.array([0, 60_000, 120_000], dtype=np.int64)
    bundle_meta_base = {
        "requested_start_timestamp_ms": 0,
        "effective_start_timestamp_ms": 0,
        "warmup_minutes_requested": 0,
        "warmup_minutes_provided": 0,
    }
    with pytest.raises(ValueError, match="must not contain duplicates"):
        _build_hlcvs_bundle(
            hlcvs,
            btc,
            timestamps,
            "binanceusdm",
            {"COIN_A": {}, "COIN_B": {}},
            ["COIN_A", "COIN_B"],
            [0, 0],
            [2, 2],
            [0, 0],
            [0, 0],
            bundle_meta_base,
            coin_indices=[2, 2],
        )


def test_subset_backtest_payload_respects_sparse_active_columns():
    hlcvs = np.zeros((3, 5, 4), dtype=np.float64)
    hlcvs[:, 2, 2] = [10.0, 11.0, 12.0]
    btc = np.zeros(3, dtype=np.float64)
    timestamps = np.array([0, 60_000, 120_000], dtype=np.int64)
    coins_order = ["COIN_A", "COIN_B", "COIN_C"]
    mss = {coin: {"symbol": f"{coin}/USDT:USDT"} for coin in coins_order}
    bundle_meta_base = {
        "requested_start_timestamp_ms": 0,
        "effective_start_timestamp_ms": 0,
        "warmup_minutes_requested": 0,
        "warmup_minutes_provided": 0,
    }
    bundle = _build_hlcvs_bundle(
        hlcvs,
        btc,
        timestamps,
        "binanceusdm",
        mss,
        coins_order,
        [0, 0, 0],
        [2, 2, 2],
        [0, 0, 0],
        [0, 0, 0],
        bundle_meta_base,
        coin_indices=[0, 2, 4],
    )
    payload = BacktestPayload(
        bundle=bundle,
        bot_params_list=["bp0", "bp1", "bp2"],
        strategy_params_list=["sp0", "sp1", "sp2"],
        exchange_params=["ex0", "ex1", "ex2"],
        backtest_params={
            "coins": ["COIN_A", "COIN_B", "COIN_C"],
            "active_coin_indices": [0, 2, 4],
            "first_valid_indices": [0, 0, 0],
            "last_valid_indices": [2, 2, 2],
            "warmup_minutes": [0, 0, 0],
            "trade_start_indices": [0, 0, 0],
        },
    )
    subset = subset_backtest_payload(payload, coin_indices=[1])
    assert subset.bundle.hlcvs.shape == (3, 1, 4)
    assert subset.bundle.hlcvs[:, 0, 2].tolist() == [10.0, 11.0, 12.0]
    assert subset.bundle.meta["coins"][0]["index"] == 0
    assert "active_coin_indices" not in subset.bundle.meta
    assert "active_coin_indices" not in subset.backtest_params


@pytest.fixture(scope="module")
def mapping_inputs():
    from backtest import build_backtest_payload
    from rust_utils import verify_loaded_runtime_extension
    from tools.gpu_parity import build_parser, fixture_inputs

    verify_loaded_runtime_extension()
    args = build_parser().parse_args(
        ["--fixture", "trailing_martingale", "--sides", "long", "--bars", "512", "--coins", "3"]
    )
    config, active, markets, btc, stamps = fixture_inputs(args)
    indices = [0, 2, 4]
    candles = np.empty((len(stamps), 5, 4))
    candles[:, indices] = active
    candles[:, 1] = active[:, 1] * 2
    candles[:, 3] = active[:, 2] * 3
    dense = np.ascontiguousarray(candles[:, indices])
    payload = build_backtest_payload(
        dense, markets, config, "binance", btc, stamps,
        metric_requests=["gross_turnover_ratio_per_day"],
    )
    meta = payload.bundle.meta
    meta["active_coin_indices"] = indices
    for coin, column in zip(meta["coins"], indices):
        coin["index"] = column
    sparse = pbr.HlcvsBundle(candles, btc, stamps, meta)
    params = (payload.bot_params_list, payload.strategy_params_list, payload.exchange_params)
    return payload.bundle, sparse, params, payload.backtest_params


@pytest.mark.parametrize(
    "overrides", [{}, {"active_coin_indices": None}, {"active_coin_indices": [0, 2, 4]}]
)
def test_sparse_bundle_replays_declared_columns(mapping_inputs, overrides):
    dense, sparse, params, backtest = mapping_inputs
    expected = pbr.run_backtest_bundle(dense, *params, backtest)
    actual = pbr.run_backtest_bundle(sparse, *params, backtest | overrides)
    assert len(expected[0]) > 0
    np.testing.assert_equal(actual, expected)


def test_raw_backtest_sparse_mapping_matches_dense_default(mapping_inputs):
    dense, sparse, params, backtest = mapping_inputs
    expected = pbr.run_backtest(dense.hlcvs, dense.btc_usd, *params, backtest)
    mapped = pbr.run_backtest(
        sparse.hlcvs, sparse.btc_usd, *params, backtest | {"active_coin_indices": [0, 2, 4]}
    )
    np.testing.assert_equal(mapped, expected)
    # The dense default on the full cube models the old silent fallback.
    fallback = pbr.run_backtest(sparse.hlcvs, sparse.btc_usd, *params, backtest)
    assert not np.array_equal(fallback[0], expected[0])


@pytest.mark.parametrize("indices", [[0, 2], [4, 2, 0]])
def test_bundle_rejects_conflicting_column_mapping(mapping_inputs, indices):
    _, sparse, params, backtest = mapping_inputs
    with pytest.raises(ValueError, match="active_coin_indices.*bundle mapping"):
        pbr.run_backtest_bundle(sparse, *params, backtest | {"active_coin_indices": indices})


@pytest.mark.parametrize("indices, reason", [
    ([0, 1], "length"), ([0, 1, 3], "outside"), ([0, 1, 1], "duplicate"),
    ([0, 1, -1], "nonnegative"),
])
def test_raw_backtest_rejects_invalid_column_mapping(mapping_inputs, indices, reason):
    dense, _, params, backtest = mapping_inputs
    with pytest.raises(ValueError, match=f"active_coin_indices.*{reason}"):
        pbr.run_backtest(dense.hlcvs, dense.btc_usd, *params, backtest | {"active_coin_indices": indices})


def test_raw_backtest_requires_enough_dense_columns(mapping_inputs):
    dense, _, params, backtest = mapping_inputs
    with pytest.raises(ValueError, match="exceeds HLCV coin dimension"):
        pbr.run_backtest(dense.hlcvs[:, :2], dense.btc_usd, *params, backtest)


@pytest.mark.parametrize("facts", ["absent", None, []])
def test_subset_backtest_payload_preserves_unused_inception_facts(facts):
    payload = _payload_two_coins()
    if facts != "absent":
        payload.backtest_params["inception_timestamps_ms"] = facts
    subset = subset_backtest_payload(payload, coin_indices=[1])
    if facts == "absent":
        assert "inception_timestamps_ms" not in subset.backtest_params
    else:
        assert subset.backtest_params["inception_timestamps_ms"] == facts


@pytest.mark.parametrize("facts", [[1], [1, None, 3]])
def test_subset_backtest_payload_rejects_misaligned_inception_facts(facts):
    payload = _payload_two_coins()
    payload.backtest_params["inception_timestamps_ms"] = facts
    with pytest.raises(ValueError, match="inception_timestamps_ms length"):
        subset_backtest_payload(payload, coin_indices=[1])


@pytest.mark.parametrize("facts", [{0: 100, 1: 200}, "ab", b"ab", 123])
def test_subset_backtest_payload_rejects_invalid_inception_fact_types(facts):
    payload = _payload_two_coins()
    payload.backtest_params["inception_timestamps_ms"] = facts
    with pytest.raises(TypeError, match="inception_timestamps_ms must be a sequence"):
        subset_backtest_payload(payload, coin_indices=[1, 0])


def test_subset_backtest_payload_handles_numpy_object_array_inception_facts():
    payload = _payload_two_coins()
    payload.backtest_params["inception_timestamps_ms"] = np.array([100, None], dtype=object)
    subset = subset_backtest_payload(payload, coin_indices=[1, 0])
    assert subset.backtest_params["inception_timestamps_ms"] == [None, 100]

    payload_int = _payload_two_coins()
    payload_int.backtest_params["inception_timestamps_ms"] = np.array([100, 200], dtype=np.int64)
    subset_int = subset_backtest_payload(payload_int, coin_indices=[1, 0])
    assert subset_int.backtest_params["inception_timestamps_ms"] == [200, 100]

    payload_2d = _payload_two_coins()
    payload_2d.backtest_params["inception_timestamps_ms"] = np.array([[100, 200]], dtype=object)
    with pytest.raises(ValueError, match="must be 1D"):
        subset_backtest_payload(payload_2d, coin_indices=[1])


@pytest.mark.parametrize(
    "facts",
    [
        np.array([1, 2], dtype="timedelta64[ns]"),
        np.array([1, 2], dtype="datetime64[ns]"),
        np.array([1.0, 2.0], dtype=np.float64),
        np.array([True, False], dtype=bool),
    ],
)
def test_subset_backtest_payload_rejects_unsupported_numpy_inception_dtypes(facts):
    payload = _payload_two_coins()
    payload.backtest_params["inception_timestamps_ms"] = facts
    with pytest.raises(TypeError, match="unsupported dtype"):
        subset_backtest_payload(payload, coin_indices=[1, 0])


@pytest.mark.parametrize("indices", [[1, 2], [2, 0, 1]], ids=["subset", "permutation"])
def test_subset_backtest_payload_keeps_inception_facts_with_their_coins(indices):
    from backtest import build_backtest_payload, execute_backtest
    from rust_utils import verify_loaded_runtime_extension
    from tools.gpu_parity import build_parser, fixture_inputs

    verify_loaded_runtime_extension()
    args = build_parser().parse_args(
        ["--fixture", "trailing_martingale", "--sides", "long", "--bars", "512", "--coins", "3"]
    )
    config, candles, markets, btc, stamps = fixture_inputs(args)
    config["bot"]["long"]["universe"]["minimum_coin_age_days"] = 30.0
    coins = config["backtest"]["coins"]["binance"]
    young = int(stamps[0])
    old = young - 365 * 86_400_000
    facts = [young, None, old]
    for coin, fact in zip(coins, facts):
        markets[coin]["inception_timestamp_ms"] = fact
    payload = build_backtest_payload(candles, markets, config, "binance", btc, stamps)

    subset = subset_backtest_payload(payload, coin_indices=indices)

    selected = [coins[i] for i in indices]
    assert subset.backtest_params["coins"] == selected
    assert subset.backtest_params["inception_timestamps_ms"] == [facts[i] for i in indices]
    assert payload.backtest_params["inception_timestamps_ms"] == facts
    actual = execute_backtest(subset, config)
    # Only the coin with an old enough known inception may open positions.
    assert {fill[2] for fill in actual[0]} == {coins[2]}
    if indices == sorted(indices):
        config["backtest"]["coins"]["binance"] = selected
        direct = build_backtest_payload(
            np.ascontiguousarray(candles[:, indices]), markets, config, "binance", btc, stamps
        )
        np.testing.assert_equal(actual, execute_backtest(direct, config))
