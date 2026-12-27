"""Check actual EMA Anchor quote ticks after many individually tiny updates."""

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


def _host_ticks(shader, arrays, tmp_path):
    from optimization.gpu.cuda_kernel import cuda_source

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for scalar CUDA arithmetic")

    # Run the CUDA-lowered indicator and order generators without a device.
    body = shader[:shader.index("struct EmaMulticoinReducerCandidate")]
    code = cuda_source(body + _PROBE, coin_capacity=1)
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
    probe = library.drift_probe
    result = np.zeros(2, dtype=np.int32)
    args = [*arrays, result]
    probe.argtypes = [np.ctypeslib.ndpointer(a.dtype, flags="C_CONTIGUOUS") for a in args] + [ctypes.c_uint]
    probe.restype = None
    for lane in range(2):
        ctypes.c_uint.in_dll(library, "threadIdx").value = lane
        probe(*args, 2)
    return result.tolist()


def _device_ticks(shader, arrays, tmp_path):
    torch = pytest.importorskip("torch")
    if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        pytest.skip("GPU unavailable")
    from optimization.gpu.runtime import compile_shader, gpu_device, synchronize

    device = gpu_device()
    args = [torch.tensor(a, device=device) for a in arrays]
    result = torch.zeros(2, dtype=torch.int32, device=device)
    library = compile_shader(shader + _PROBE, cuda_coin_capacity=1, mps_coin_capacity=1)
    library.drift_probe(*args, result, threads=2)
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
    observed = run(shader, arrays, tmp_path)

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
        assert contract["execution"].pop("price_ema") == "compensated_f32_v1"
        with pytest.raises(ValueError, match="evaluation contract changed"):
            validate_checkpoint(
                {"version": CHECKPOINT_VERSION, "backend": "gpu", CONTRACT_KEY: contract}, config
            )
