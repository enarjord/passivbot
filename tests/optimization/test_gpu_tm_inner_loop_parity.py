"""Exact replay comparisons for multicoin shader inner loops.

For a revision comparison, export the two composed shaders from the verified
base extension as `ema_anchor.metal` and `trailing_martingale.metal`, using
the corresponding `mps_*_multicoin_source_py()` functions. Set
`PASSIVBOT_GPU_BASE_SHADER_DIR` to that directory. The same runner compiles
both revisions with the same settings on the current GPU.
"""

import os
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def gpu():
    torch = pytest.importorskip("torch")
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("actual supported Metal/CUDA execution required")
    from rust_utils import verify_loaded_runtime_extension

    verify_loaded_runtime_extension()
    return torch


def replay_inputs(strategy, sides, hsl, case):
    if case == "liquidation":
        if sides == "both":
            return fused_fill_terminal_inputs(strategy)
        from test_gpu_hsl_ordering import _liquidation_inputs

        return _liquidation_inputs(strategy, sides, terminal_fill=True)
    if case == "delisting":
        from test_gpu_entry_sizing_parity import _fixture

        config, _, markets, _, timestamps = _fixture("long", 1, "initial")
        config["bot"]["portfolio"]["strategy_kind"] = strategy
        config["bot"]["long"]["strategy"]["ema_anchor"].update(
            base_qty_fraction=0.5, ema_span_0_minutes=2, ema_span_1_minutes=3,
            offset_fraction=0.01,
        )
        last_valid, count = 6, 1448
        markets["BTC"]["last_valid_index"] = last_valid
        candles = np.full((count, 1, 4), np.nan)
        candles[:last_valid + 1, 0] = [100, 100, 100, 1]
        candles[3, 0] = [100, 98, 100, 1]
        candles[last_valid, 0] = [90, 90, 90, 1]
        return config, candles, markets, np.full(count, 50_000.), (
            timestamps[0] + np.arange(count, dtype=np.int64) * 60_000
        )

    from tools.gpu_parity import build_parser, fixture_inputs

    config, candles, markets, btc, timestamps = fixture_inputs(build_parser().parse_args([
        "--fixture", strategy, "--sides", sides, "--coins", "8", "--bars", "1600",
        "--hsl", hsl, "--hsl-drawdown-threshold-fraction", ".002",
        "--hsl-drawdown-fraction-ema-span-minutes", "2.5",
        "--price-shock", "0", "800", ".8", "--price-shock", "1", "1200", "1.25",
    ]))
    active = ("long", "short") if sides == "both" else (sides,)
    for side in active:
        bot = config["bot"][side]
        bot["risk"]["max_positions"] = 2
        bot["forager"]["score_hysteresis_margin"] = 0.1
        if strategy == "ema_anchor":
            bot["strategy"]["ema_anchor"]["offset_fraction"] = -0.001
            continue
        tm = bot["strategy"]["trailing_martingale"]
        tm["entry"].update(initial_ema_distance_fraction=-0.001, ema_gate_mode="disabled")
        for stage in ("entry", "close"):
            tm[stage].update(
                threshold_base_fraction=0.005,
                retracement_base_fraction=0.002 if case == "trailing" else 0.0,
                threshold_log_range_1h_coefficient=0.0,
                threshold_log_range_1m_coefficient=0.0,
                threshold_exposure_ratio_coefficient=0.0,
            )
    if hsl != "disabled":
        override = (
            {"ema_anchor": {"offset_fraction": -0.002}} if strategy == "ema_anchor"
            else {"trailing_martingale": {"entry": {"initial_ema_distance_fraction": -0.002}}}
        )
        config["coin_overrides"] = {"COIN00": {"bot": {active[-1]: {"strategy": override}}}}
    return config, candles, markets, btc, timestamps


def fused_fill_terminal_inputs(strategy):
    from test_gpu_entry_sizing_parity import _fixture

    config, _, markets, _, timestamps = _fixture("long", 2, "initial")
    config["bot"]["portfolio"].update(strategy_kind=strategy, hedge_mode=True)
    config["backtest"]["maker_fee_override_fraction"] = None
    short = config["bot"]["short"]
    short["enabled"] = True
    short["risk"].update(max_positions=2, total_wallet_exposure_limit_ratio=0.001)
    for side in ("long", "short"):
        bot = config["bot"][side]
        bot["strategy"]["ema_anchor"].update(
            base_qty_fraction=0.25, offset_fraction=0.5,
            ema_span_0_minutes=2, ema_span_1_minutes=3,
        )
        tm = bot["strategy"]["trailing_martingale"]
        tm["entry"].update(
            initial_qty_fraction=0.25, initial_ema_distance_fraction=0.5,
            ema_gate_mode="initial", reentry_qty_multiplier=0.0,
        )
        tm["close"]["threshold_base_fraction"] = 1.5

    count = 12
    candles = np.full((count, 2, 4), 100.0)
    candles[:, :, 3] = 1.0
    candles[3, 0, 1] = 49.0
    candles[5, 0, :3] = 120.0
    candles[6, 0, :3] = [120.0, 90.0, 91.0]
    candles[6, 1, 1] = 49.0
    candles[:4, 1] = np.nan
    markets["BTC"]["last_valid_index"] = count - 1
    markets["ETH"].update(first_valid_index=4, last_valid_index=count - 1, maker=10.0)
    # ETH's entry fee depletes cash while BTC is held. BTC's bar-six close is
    # unavailable to core accounting at ETH's fill boundary.
    return config, candles, markets, np.full(count, 50_000.), (
        timestamps[0] + np.arange(count, dtype=np.int64) * 60_000
    )


def replay_snapshot(proxy):
    from test_gpu_hsl_multicoin import raw
    from tools.optimizer_benchmark.worker import cohort_digest

    _, output = raw(proxy, [{}])
    rows = proxy.evaluate_results([{}])
    results_sha256 = cohort_digest([
        {"metrics": row.metrics, "liquidated": row.liquidated} for row in rows
    ])
    return results_sha256, output, rows[0].liquidated


def assert_replay_bits(expected, actual, torch):
    expected_sha256, left, _ = expected
    actual_sha256, right, _ = actual
    assert left.keys() == right.keys()
    assert "core_observations" in left
    for name, value in left.items():
        if isinstance(value, torch.Tensor):
            expected_array = value.cpu().numpy()
            actual_array = right[name].cpu().numpy()
            assert actual_array.dtype == expected_array.dtype, name
            if expected_array.dtype == np.float32:
                expected_array = expected_array.view(np.uint32)
                actual_array = actual_array.view(np.uint32)
            np.testing.assert_array_equal(actual_array, expected_array, err_msg=name)
        else:
            assert right[name] == value, name
    assert actual_sha256 == expected_sha256, "results_sha256"


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize(
    "sides,hsl,case",
    [
        ("long", "disabled", "trailing"),
        ("short", "disabled", "recursive"),
        ("both", "portfolio", "recursive"),
        ("both", "coin", "trailing"),
        ("long", "coin", "liquidation"),
        ("both", "disabled", "liquidation"),
        ("long", "disabled", "delisting"),
    ],
)
def test_multicoin_inner_loop_replay_bits(gpu, monkeypatch, strategy, sides, hsl, case):
    import passivbot_rust
    from config.metrics import CORE_METRIC_CATALOG
    from optimization.gpu import mps_kernel
    from optimization.gpu.service import SharedAccountReplay

    config, candles, markets, btc, timestamps = replay_inputs(strategy, sides, hsl, case)
    proxy = SharedAccountReplay(
        config=config, hlcvs=candles, mss=markets, btc=btc, timestamps=timestamps,
        exchange=config["backtest"]["exchanges"][0], batch_size=1,
        needed_metrics=set(CORE_METRIC_CATALOG),
    )
    runner = proxy.fused_runner or proxy.runners[sides]
    runner.max_dispatch_candidate_bars = None
    full = replay_snapshot(proxy)
    assert full[1]["fill_count"].item() > 0
    assert full[2] is (case == "liquidation")
    if case == "liquidation":
        assert full[1]["balance"].item() <= 0.0
        if sides == "both":
            assert full[1]["open_positions"].item() == 2
    if case == "delisting":
        assert full[1]["last_fill_ts"].item() == markets["BTC"]["last_valid_index"] * 60_000
        assert full[1]["open_positions"].item() == 0

    chunk_bars = 4 if case == "liquidation" else 127
    runner.max_dispatch_candidate_bars = chunk_bars * runner.n_coins * len(proxy.sides)
    chunked = replay_snapshot(proxy)
    assert runner._last_temporal_dispatch["dispatch_count"] > 1
    assert_replay_bits(full, chunked, gpu)

    baseline_dir = os.environ.get("PASSIVBOT_GPU_BASE_SHADER_DIR")
    if baseline_dir:
        baseline_shader = (Path(baseline_dir) / f"{strategy}.metal").read_text()
        loader = getattr(mps_kernel, f"_{strategy}_multicoin_shader_library")
        loader.cache_clear()
        try:
            with monkeypatch.context() as patch:
                patch.setattr(
                    passivbot_rust, f"mps_{strategy}_multicoin_source_py", lambda: baseline_shader
                )
                assert_replay_bits(replay_snapshot(proxy), chunked, gpu)
        finally:
            loader.cache_clear()
