"""Check EMA Anchor quote ticks and passive fills against Rust at float32 resolution limits."""

import ctypes
import shutil
import subprocess

import numpy as np
import pytest


_PROBE = r"""
kernel void drift_probe(
    constant float* bars, constant float* hours, constant int* counts, constant int* touch,
    constant int* boundaries, constant float* settings, constant float* overrides, device int* result,
    uint b [[thread_position_in_grid]]
) {
    settings += b * COIN_COLS;
    const int n = int(settings[7]) + 1;
    const int first = n - 4;  // Two decisions, one fill bar each, then the reserved tail.
    const bool short_side = b != 0;
    bars += b * n * 4;
    touch += b * n * 2;
    boundaries += b * n * 2;
    EmaMulticoinSideConfig config = {};
    config.ema_span_0_candles = config.ema_span_1_candles = 2047;
    config.base_qty_fraction = 0.1f;
    config.twel = 1;
    config.n_positions = 1;
    EmaMulticoinSideState side;
    init_ema_multicoin_side_state(side, config, settings, overrides, 1);
    JointPortfolioAccount account = init_joint_portfolio_account(10000);
    EmaMulticoinFillState fills = init_ema_multicoin_fill_state();
    for (int k = 1; k <= first + 1; ++k) {
        update_ema_multicoin_side_indicators(
            side, config, bars, hours, settings, k, 1, overrides, counts, k >= int(settings[8])
        );
        if (k < first) continue;
        side.selected[0] = true;
        generate_ema_multicoin_side_orders(
            side, config, account, bars, touch, touch, settings, overrides,
            k, 1, short_side, true, 1, 1, 0, false, 0, 0ul
        );
        // Equal spans, zero offset and flat inventory: the band plus its
        // residual is the pre-rounding quote. Preserve both float bit patterns.
        const int row = (int(b) * 2 + k - first) * 4;
        result[row] = as_type<int>(side.ema0[0]);
        result[row + 1] = as_type<int>(side.ema_residual[0][0]);
        result[row + 2] = side.entry_qty[0] > 0 && !side.entry_market[0] ? side.entry_tick[0] : 0;
        process_ema_multicoin_side_fills(
            touch, side, account, fills, bars, boundaries, settings, overrides,
            nullptr, int(b), k + 1, 1, short_side, true, false, 0, false
        );
        result[row + 3] = int(side.position_last_fill_k[0]);
    }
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


def _host_ticks(shader, probe_source, name, lanes, arrays, tmp_path, *, width=1):
    from optimization.gpu.cuda_kernel import cuda_source

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for scalar CUDA arithmetic")

    # Run the CUDA-lowered indicator, order and fill functions without a device.
    body = shader[:shader.index("inline void clear_ema_multicoin_coin_orders")]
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
    result = np.zeros(lanes * width, dtype=np.int32)
    args = [*arrays, result]
    probe.argtypes = [np.ctypeslib.ndpointer(a.dtype, flags="C_CONTIGUOUS") for a in args] + [ctypes.c_uint]
    probe.restype = None
    for lane in range(lanes):
        ctypes.c_uint.in_dll(library, "threadIdx").value = lane
        probe(*args, lanes)
    return result.tolist()


def _device_ticks(shader, probe_source, name, lanes, arrays, tmp_path, *, width=1):
    torch = pytest.importorskip("torch")
    if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        pytest.skip("GPU unavailable")
    from optimization.gpu.runtime import compile_shader, gpu_device, synchronize

    device = gpu_device()
    args = [torch.tensor(a, device=device) for a in arrays]
    result = torch.zeros(lanes * width, dtype=torch.int32, device=device)
    library = compile_shader(shader + probe_source, cuda_coin_capacity=1, mps_coin_capacity=1)
    getattr(library, name)(*args, result, threads=lanes)
    synchronize()
    return result.cpu().tolist()


@pytest.mark.parametrize("run", [_host_ticks, _device_ticks])
@pytest.mark.parametrize("buffer", [0.0, 0.0005])
def test_ema_anchor_quote_ticks_and_passive_fills_after_sub_ulp_updates(tmp_path, run, buffer):
    import passivbot_rust as rust
    from backtest import run_backtest
    from optimization.gpu.model import _directional_touch_ticks, _strict_fill_tick_boundaries
    from rust_utils import verify_loaded_runtime_extension
    from test_gpu_fill_buffer import _fixture

    verify_loaded_runtime_extension()
    shader = "#define PASSIVBOT_HSL_LOOKBACK 0\n" + rust.mps_ema_anchor_multicoin_source_py()
    # Both bootstrap at bar 2 with three identical closes. The next 512
    # sub-ULP updates move the quote six ticks. Rust reserves the last bar.
    first, step = 514, 0.01
    n = first + 4
    bars = np.empty((2, n, 4))
    decisions = []
    settings = []
    expected_ticks = {"long": 1_000_006, "short": 999_994}
    for lane, side in enumerate(expected_ticks):
        cfg, candles, mss, btc, ts = _fixture(side, "ema_anchor", buffer, n=n)
        cfg["backtest"]["starting_balance"] = 10000.0
        cfg["bot"][side]["strategy"]["ema_anchor"].update(
            ema_span_0_minutes=2047.0, ema_span_1_minutes=2047.0,
        )
        mss["__meta__"]["requested_start_ts"] = int(ts[2])
        direction = -1 if side == "long" else 1
        candles[:, 0, :3] = 10000.0
        candles[3:, 0, :3] -= direction * 0.16
        # Buffer adjacent order ticks. A full price step after buffering
        # can cross two buy thresholds because their spacing shrinks.
        extreme = 1 if side == "long" else 0
        for i in (0, 1):
            price = (expected_ticks[side] + i * direction) / 100
            candles[first + 1 + i, 0, extreme] = price * (1 + direction * buffer)
        bars[lane] = candles[:, 0]
        highs, lows, closes = candles[:, 0, :3].T.copy()
        bids, asks = rust.calc_ema_anchor_quote_series_py(
            side, ts, highs, lows, closes, np.full(n, 10000.0), np.zeros(n),
            price_step=step, ema_span_0_minutes=2047, ema_span_1_minutes=2047,
            offset_base=0, offset_log_range_ema_span_minutes=0, offset_log_range_1m_slope=0,
            offset_log_range_ema_span_1h_candles=0, offset_log_range_1h_slope=0,
            inventory_offset_exposure_coefficient=0,
        )
        quotes = (bids if side == "long" else asks)[first:first + 2]
        fills, equity, _, payload = run_backtest(
            candles, mss, cfg, "bybit", btc, ts, return_payload=True
        )
        assert payload.backtest_params["global_warmup_bars"] == 1
        assert payload.backtest_params["trade_start_indices"] == [2]
        assert payload.backtest_params["limit_order_fill_buffer_fraction"] == buffer
        np.testing.assert_array_equal(equity[:, 0], ts[2:])
        decisions.append((side, quotes, fills, ts))
        market = payload.exchange_params[0]
        assert market["price_step"] == step
        settings.append([
            market["qty_step"], step, market["min_qty"], market["min_cost"], market["c_mult"],
            market["maker_fee_fraction"], 0, n - 1, 2, 10000, 0, market["taker_fee_fraction"], 0, 0, 0,
        ])

    touch = np.stack(_directional_touch_ticks(bars[:, :, 2], step)[:2], axis=-1).astype(np.int32)
    boundaries = np.stack(
        _strict_fill_tick_boundaries(bars[:, :, 0], bars[:, :, 1], step, buffer), axis=-1
    ).astype(np.int32)
    arrays = [
        bars.astype(np.float32), np.full(n, -1, dtype=np.float32),
        np.array([3, 3, 3] + [0] * 7, dtype=np.int32), touch, boundaries,
        np.array(settings, dtype=np.float32),
        np.full(34, np.nan, dtype=np.float32),
    ]
    result = run(shader, _PROBE, "drift_probe", 2, arrays, tmp_path, width=8)
    rows = np.asarray(result, dtype=np.int32).reshape(2, 2, 4)
    for i, k in enumerate((first, first + 1)):
        for lane, (side, quotes, fills, ts) in enumerate(decisions):
            row = rows[lane, i]
            ema, residual = row[:2].view(np.float32)
            tick, fill_bar = row[2:]
            cpu_tick = round(quotes[i] / step)
            cpu_fill = any(f[0] == k + 1 for f in fills)
            context = (
                f"{side} decision={k} next={k + 1} span=2047 offset=0 close={bars[lane, k, 2]} "
                f"high/low={bars[lane, k + 1, :2]} step={step} buffer={buffer} "
                f"Rust quote={quotes[i]} tick={cpu_tick} filled={cpu_fill} "
                f"shader ema={ema} residual={residual} tick={tick} filled={fill_bar == k + 1} "
                f"fill_bar={fill_bar} "
                f"boundaries={boundaries[lane, k + 1]}"
            )
            assert tick == cpu_tick == expected_ticks[side], context
            if side == "long":
                assert boundaries[lane, k + 1, 1] == cpu_tick - i, context
            else:
                assert boundaries[lane, k + 1, 0] == cpu_tick - 1 + i, context
            assert cpu_fill == (i == 1), context
            assert fill_bar == (k + 1 if cpu_fill else -1), context
            if cpu_fill:
                assert len(fills) == 1, context
                fill = fills[0]
                assert (fill[1], fill[10], fill[13], fill[14]) == (
                    ts[k + 1], quotes[i], f"entry_ema_anchor_{side}", "maker"
                ), context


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
