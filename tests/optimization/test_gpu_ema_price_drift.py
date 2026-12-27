"""Check actual EMA Anchor quote ticks against Rust at float32 resolution limits."""

import ctypes
import shutil
import subprocess

import numpy as np
import pytest


_PROBE = r"""
kernel void drift_probe(
    constant float* bars, constant float* hours, constant int* counts, constant int* touch,
    constant float* settings, constant float* overrides, device int* result,
    uint b [[thread_position_in_grid]]
) {
    const int last = 514;
    const bool short_side = b != 0;
    bars += b * (last + 1) * 4;
    touch += b * (last + 1) * 2;
    EmaMulticoinSideConfig config = {};
    config.ema_span_0_candles = config.ema_span_1_candles = 2047;
    config.base_qty_fraction = 0.1f;
    config.twel = 1;
    config.n_positions = 1;
    EmaMulticoinSideState side;
    init_ema_multicoin_side_state(side, config, settings, overrides, 1);
    for (int k = 1; k <= last; ++k)
        update_ema_multicoin_side_indicators(
            side, config, bars, hours, settings, k, 1, overrides, counts, k >= 2
        );
    side.selected[0] = true;
    JointPortfolioAccount account = init_joint_portfolio_account(10000);
    generate_ema_multicoin_side_orders(
        side, config, account, bars, touch, touch, settings, overrides,
        last, 1, short_side, true, 1, 1, 0, false, 0, 0ul
    );
    result[b] = side.entry_qty[0] > 0 ? side.entry_tick[0] : 0;
}
"""


# One flat-price policy per lane, so the quote alone decides the entry tick.
_QUOTE_PROBE = r"""
kernel void quote_probe(
    constant float* bars, constant int* touch, constant float* settings,
    constant float* overrides, constant float* offsets, constant float* weights, device int* result,
    uint b [[thread_position_in_grid]]
) {
    bars += b * 4;
    touch += b * 2;
    settings += b * 15;
    EmaMulticoinSideConfig config = {};
    config.base_qty_fraction = 0.1f;
    config.twel = 1;
    config.n_positions = 1;
    config.offset_base = offsets[b];
    config.inventory_offset_exposure_coefficient = weights[b];
    EmaMulticoinSideState side;
    init_ema_multicoin_side_state(side, config, settings, overrides, 1);
    side.ema0[0] = side.ema1[0] = side.ema2[0] = bars[2];
    side.ema_residual[0][0] = side.ema_residual[1][0] = side.ema_residual[2][0] = 0;
    side.selected[0] = true;
    side.psize[0] = weights[b] > 0 ? 1.0f : 0.0f;
    side.pprice[0] = bars[2];
    JointPortfolioAccount account = init_joint_portfolio_account(weights[b] > 0 ? 2 * bars[2] : 1e9f);
    generate_ema_multicoin_side_orders(
        side, config, account, bars, touch, touch, settings, overrides,
        0, 1, (b & 1u) != 0, true, 1, 1, 0, false, 0, 0ul
    );
    result[b] = side.entry_qty[0] > 0 ? side.entry_tick[0] : 0;
}
"""


def _host_ticks(shader, probe_source, name, lanes, arrays, tmp_path):
    from optimization.gpu.cuda_kernel import cuda_source

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for scalar CUDA arithmetic")

    # Run the CUDA-lowered indicator and order generators without a device.
    body = shader[:shader.index("struct EmaMulticoinReducerCandidate")]
    code = cuda_source(body + probe_source, coin_capacity=1)
    code = code[code.index("using uint ="):]
    source = tmp_path / "quote.cpp"
    binary = tmp_path / "quote.so"
    source.write_text(r"""
#include <algorithm>
#include <cmath>
#define __global__
struct Dim { unsigned x; };
Dim blockIdx{0}, blockDim{1}, threadIdx{0};
using std::min;
using std::max;
using std::isfinite;
using std::fma;
using std::fmin;
using std::fmax;
using std::floor;
using std::ceil;
using std::round;
using std::rint;
using std::sqrt;
using std::log;
using std::exp;
using std::pow;
using std::fabs;
// Avoid collision with the system ulong typedef on Linux.
#define ulong ShaderULong
#define __device__
#define __shared__ static
#define __forceinline__ inline
""" + code)
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
         str(source), "-o", str(binary)], check=True,
    )
    library = ctypes.CDLL(str(binary))
    probe = getattr(library, name)
    result = np.zeros(lanes, dtype=np.int32)
    args = [*arrays, result]
    probe.argtypes = [np.ctypeslib.ndpointer(a.dtype, flags="C_CONTIGUOUS") for a in args] + [ctypes.c_uint]
    probe.restype = None
    for lane in range(lanes):
        ctypes.c_uint.in_dll(library, "threadIdx").value = lane
        probe(*args, lanes)
    return result.tolist()


def _device_ticks(shader, probe_source, name, lanes, arrays, tmp_path):
    torch = pytest.importorskip("torch")
    if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        pytest.skip("GPU unavailable")
    from optimization.gpu.runtime import compile_shader, gpu_device, synchronize

    device = gpu_device()
    args = [torch.tensor(a, device=device) for a in arrays]
    result = torch.zeros(lanes, dtype=torch.int32, device=device)
    library = compile_shader(shader + probe_source, cuda_coin_capacity=1, mps_coin_capacity=1)
    getattr(library, name)(*args, result, threads=lanes)
    synchronize()
    return result.cpu().tolist()


@pytest.mark.parametrize("run", [_host_ticks, _device_ticks])
def test_ema_anchor_quote_ticks_after_sub_ulp_updates(tmp_path, run):
    import passivbot_rust as rust
    from rust_utils import verify_loaded_runtime_extension

    verify_loaded_runtime_extension()
    shader = "#define PASSIVBOT_HSL_LOOKBACK 0\n" + rust.mps_ema_anchor_multicoin_source_py()
    touch = np.full((2, 515, 2), 1_000_000, dtype=np.int32)
    touch[0, 3:] += 16
    touch[1, 3:] -= 16
    bars = np.ones((2, 515, 4), dtype=np.float32)
    bars[:, :, :3] = touch[:, :, :1] / 100
    arrays = [
        bars, np.full(515, -1, dtype=np.float32), np.array([3, 3, 3] + [0] * 7, dtype=np.int32),
        touch, np.array([.001, .01, .001, 1, 1, 0, 0, 514, 2, 10000] + [0] * 5, dtype=np.float32),
        np.full(34, np.nan, dtype=np.float32),
    ]
    observed = run(shader, _PROBE, "drift_probe", 2, arrays, tmp_path)

    # Constant bootstrap means both paths start at 10,000. Each following
    # increment is < half a float32 ULP, but their sum moves the quote six ticks.
    expected = []
    for side, ticks in zip(("long", "short"), touch):
        closes = ticks[:, 0] / 100
        bids, asks = rust.calc_ema_anchor_quote_series_py(
            side, np.arange(len(closes), dtype=np.int64) * 60000,
            closes, closes, closes, np.full_like(closes, 10000), np.zeros_like(closes),
            price_step=0.01, ema_span_0_minutes=2047, ema_span_1_minutes=2047,
            offset_base=0, offset_log_range_ema_span_minutes=0, offset_log_range_1m_slope=0,
            offset_log_range_ema_span_1h_candles=0, offset_log_range_1h_slope=0,
            inventory_offset_exposure_coefficient=0,
        )
        expected.append(round((bids if side == "long" else asks)[-1] * 100))
    assert expected == [1000006, 999994]
    assert observed == expected


@pytest.mark.parametrize("run", [_host_ticks, _device_ticks])
@pytest.mark.parametrize("price_step,on_tick", [
    (0.01, False), (0.0001, False), (0.5, False), (2.0, False),
    # An inexact step without an integer reciprocal keeps its packed precision.
    (0.01, True), (0.0001, True), (0.5, True), (2.0, True), (0.0003, True),
])
def test_ema_anchor_quote_ticks_match_rust_near_boundaries(tmp_path, run, price_step, on_tick):
    """Directional rounding must see the quote, not its nearest float32 price."""
    import passivbot_rust as rust
    from optimization.gpu.model import _directional_touch_ticks

    lanes = 512
    rng = np.random.default_rng(11)
    sign = np.where(np.arange(lanes) % 2, 1.0, -1.0)
    base = rng.integers(9_000, 12_000, size=lanes)
    if on_tick:
        # Flat venue prices are decimal, so their float32 encoding is off-grid.
        offsets = rng.choice([0.0, 0.002, 0.01], size=lanes)
        closes = np.array([round(float(tick) * price_step, 10) for tick in base])
    else:
        # Exactly encodable inputs leave no ambiguity in the expected tick. Keep
        # quotes on both sides of an integer, within one float32 price ULP but
        # beyond the 1e-4 tick resolution of these float32 offsets.
        offsets = rng.uniform(0.001, 0.02, size=lanes).astype(np.float32).astype(np.float64)
        nudge = rng.uniform(2e-4, 6e-4, size=lanes) * rng.choice([-1, 1], size=lanes)
        exact = (base + nudge) * price_step / (1.0 + sign * offsets)
        closes = exact.astype(np.float32).astype(np.float64)
        distance = closes * (1.0 + sign * offsets) / price_step
        distance = np.abs(distance - np.rint(distance))
        near = (distance > 1e-4) & (distance < 1e-3)
        assert near.sum() > 256
        # Move the remaining lanes to unambiguous mid-tick controls.
        closes[~near] = ((base + 0.5) * price_step / (1.0 + sign * offsets)).astype(np.float32)[~near]
    weights = np.zeros(lanes, dtype=np.float32)
    if on_tick and price_step == 0.01:
        # A half-wallet position shifts a 90,000 quote by 4,500,000 ticks.
        # With weight two the bid is exactly zero, even when packing loses cents.
        closes[:6] = [90000, 90000, 50000, 50000, 131073.07, 131073.07]
        weights[:6] = [1, 1, 2, 1, 2, 1]
        # A quarter or eighth tick must survive a seven-digit shift.
        closes[6:10] = [90000.03, 90000.03, 90000.01, 90000.01]
        weights[6:10] = [1.5, 1.5, 0.25, 0.25]
        offsets[:10] = 0
    if on_tick and price_step == 0.0001:
        # Flat prepared counts retain odd ticks beyond the precision of f32.
        closes[:6] = np.repeat([1677.7217, 3355.4435, 13421.7735], 2)
        weights[:6] = 0.25
        offsets[:6] = 0
    touch = np.stack(_directional_touch_ticks(closes, price_step)[:2], axis=1).astype(np.int32)
    bars = np.ones((lanes, 4), dtype=np.float32)
    bars[:, :3] = closes[:, None]
    settings = np.tile(np.array(
        [.001, price_step, .001, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0], dtype=np.float32), (lanes, 1))
    arrays = [bars, touch, settings, np.full(34, np.nan, dtype=np.float32), offsets.astype(np.float32), weights]
    shader = "#define PASSIVBOT_HSL_LOOKBACK 0\n" + rust.mps_ema_anchor_multicoin_source_py()

    expected = []
    for lane in range(lanes):
        flat = np.full(3, closes[lane])
        weight = float(weights[lane])
        balances = 2 * flat if weight else np.ones(3)
        sizes = np.full(3, (-1.0 if lane % 2 else 1.0) if weight else 0.0)
        bids, asks = rust.calc_ema_anchor_quote_series_py(
            "short" if lane % 2 else "long", np.arange(3, dtype=np.int64) * 60000,
            flat, flat, flat, balances, sizes, price_step=price_step,
            ema_span_0_minutes=1, ema_span_1_minutes=1, offset_base=float(offsets[lane]),
            offset_log_range_ema_span_minutes=0, offset_log_range_1m_slope=0,
            offset_log_range_ema_span_1h_candles=0, offset_log_range_1h_slope=0,
            inventory_offset_exposure_coefficient=weight,
        )
        expected.append(round((asks if lane % 2 else bids)[-1] / price_step))
    assert run(shader, _QUOTE_PROBE, "quote_probe", lanes, arrays, tmp_path) == expected


def test_ema_anchor_checkpoint_rejects_uncompensated_prices():
    from optimization.evaluation_contract import CONTRACT_KEY, build_evaluation_contract
    from optimization.native_checkpoint import CHECKPOINT_VERSION, validate_checkpoint
    from tools.gpu_parity import build_parser, fixture_inputs

    for kind in ("trailing_martingale", "ema_anchor"):
        config, *_ = fixture_inputs(build_parser().parse_args(["--fixture", kind, "--bars", "128"]))
        config["optimize"]["backend"] = "gpu"
        contract = build_evaluation_contract(config)
        if kind == "trailing_martingale":
            assert "price_ema" not in contract["execution"]
            continue
        assert contract["execution"].pop("price_ema") == "compensated_f32_v2"
        with pytest.raises(ValueError, match="evaluation contract changed"):
            validate_checkpoint(
                {"version": CHECKPOINT_VERSION, "backend": "gpu", CONTRACT_KEY: contract}, config
            )
