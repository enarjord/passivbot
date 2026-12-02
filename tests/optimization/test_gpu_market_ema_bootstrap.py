"""Ordinary market EMA bootstrap follows the causal CPU planning boundary."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "passivbot-rust/src/gpu/mps_multicoin_common.metal"
TM = COMMON.parent / "mps_trailing_martingale_multicoin.metal"


def test_both_shared_account_strategies_bootstrap_once_at_the_usable_boundary():
    for name, prefix in (("mps_ema_anchor_multicoin_long.metal", "ema"),
                         ("mps_trailing_martingale_multicoin.metal", "tm")):
        source = (COMMON.parent / name).read_text()
        assert "bool market_ema_bootstrapped[MAX_COINS]" in source
        assert "bool hourly_ema_bootstrapped[MAX_COINS]" in source
        assert "planning_ready && k >= int(coin_settings[coin_offset + 8])" in source
        assert "if (can_bootstrap && !side.market_ema_bootstrapped[c])" in source
        assert "side.market_ema_bootstrapped[c] = true" in source
        assert source.count("k > max(global_warmup, 1) && k >= requested_start_k") >= 3
        # The existing forward suffix and independent RMS update remain explicit.
        if prefix == "tm":
            assert "side.ema0[c], side.ema_residual[0][c], close" in source
        else:
            assert "close - side.ema0[c]" in source
        assert "update_adaptive_rms(side.adaptive[c]" in source
        assert f"update_{prefix}_multicoin_side_indicators" in source


def test_shared_realized_memory_keeps_its_zero_seed_contract():
    source = COMMON.read_text()
    assert "account.realized_memory.drawdown = 0.0f" in source
    assert "account.realized_memory.enabled = false" in source


@pytest.mark.parametrize("span,kind,k,first,values,hours,expected", [
    # Short available history: finalize 10/3, then consume 8 once -> 17/3.
    (3.0, 0, 1, 0, [2., 4., 8.], [-1., -1., -1.], 10. / 3.),
    # Span 1.5 owns ceil(3) latest observations and ignores the older outlier.
    (1.5, 0, 3, 0, [1000., 2., 4., 8.], [-1.] * 4,
     (2. * .2**2 + 4. * .2 + 8.) / (.2**2 + .2 + 1.)),
    # Listing tail excludes unavailable preceding rows.
    (3.0, 0, 3, 2, [1000., 1000., 2., 4.], [-1.] * 4, 10. / 3.),
    # Only completed hourly bucket observations participate.
    (3.0, 3, 4, 0, [1.] * 5, [-1., 2., -1., 4., -1.], 10. / 3.),
    # Original float64 count survives a span that packs to exactly 3 in float32.
    (np.nextafter(3.0, np.inf), 0, 6, 0, [1000.] + [1.] * 6, [-1.] * 7,
     8.866141732283465),
])
def test_current_metal_bootstrap_scalar_and_forward_suffix(span, kind, k, first, values, hours, expected):
    torch = pytest.importorskip("torch")
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("GPU unavailable")
    from optimization.gpu.runtime import compile_shader, gpu_device, synchronize
    # Compile only the actual authored arithmetic helper, without a native export.
    source = COMMON.read_text()
    start = source.index("inline float bootstrap_market_ema(")
    end = source.index("inline float round_step(", start)
    probe = "#include <metal_stdlib>\nusing namespace metal;\n" + source[start:end] + r'''
kernel void market_bootstrap_probe(constant float* bars, constant float* hours,
    constant float* inputs, constant int* counts, device float* output, uint b [[thread_position_in_grid]]) {
    if (b > 0) return;
    bool observed;
    float value = bootstrap_market_ema(bars, hours, int(inputs[0]), int(inputs[1]),
        0, 1, inputs[2], counts[0], int(inputs[3]), observed);
    output[0] = value;
    output[1] = fma(2.0f / (inputs[2] + 1.0f), 8.0f - value, value);
    output[2] = observed ? 1.0f : 0.0f;
}
'''
    device = gpu_device()
    bars = np.repeat(np.asarray(values, dtype=np.float32)[:, None], 4, axis=1)
    output = torch.zeros(3, device=device)
    compile_shader(probe).market_bootstrap_probe(
        torch.tensor(bars, device=device), torch.tensor(hours, dtype=torch.float32, device=device),
        torch.tensor([k, first, span, kind], dtype=torch.float32, device=device),
        torch.tensor([int(np.ceil(2.0 * span))], dtype=torch.int32, device=device), output, threads=1)
    synchronize()
    assert output[0].item() == pytest.approx(expected, rel=2e-6)
    assert output[1].item() == pytest.approx(expected + 2. / (span + 1.) * (8. - expected), rel=2e-6)
    assert output[2].item() == 1.


@pytest.mark.parametrize("direction", [-1, 1])
def test_tm_entry_ema_accumulates_updates_below_one_price_ulp(direction):
    torch = pytest.importorskip("torch")
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("GPU unavailable")
    from optimization.gpu.runtime import compile_shader, gpu_device, synchronize

    source = TM.read_text()
    start = source.index("inline void advance_tm_entry_ema(")
    end = source.index("inline void update_tm_multicoin_side_indicators(", start)
    probe = "#include <metal_stdlib>\nusing namespace metal;\n" + source[start:end] + r'''
kernel void tm_entry_ema_probe(constant float* inputs, device float* output,
    uint b [[thread_position_in_grid]]) {
    if (b > 0) return;
    float ema = inputs[0];
    float residual = 0.0f;
    for (int step = 0; step < 512; ++step)
        advance_tm_entry_ema(ema, residual, inputs[1], inputs[2]);
    output[0] = ema;
}
'''
    initial = 1000.0
    close = initial + direction * 0.015625
    alpha = np.float32(0.001)
    expected = initial + (close - initial) * (1.0 - (1.0 - float(alpha)) ** 512)
    device = gpu_device()
    inputs = torch.tensor([initial, close, alpha], dtype=torch.float32, device=device)
    output = torch.empty(1, dtype=torch.float32, device=device)
    compile_shader(probe).tm_entry_ema_probe(inputs, output, threads=1)
    synchronize()
    assert output.item() == pytest.approx(expected, abs=float(np.spacing(np.float32(initial))))


@pytest.mark.parametrize("kind", ["ema_anchor", "trailing_martingale"])
def test_additive_offsets_in_lowered_directional_and_fused_sources(kind):
    import passivbot_rust
    from optimization.gpu.cuda_kernel import cuda_source, _hipify

    source = getattr(passivbot_rust, f"mps_{kind}_multicoin_source_py")()
    cuda = cuda_source(source)
    for lowered in (cuda, _hipify(cuda)):
        for suffix in ("", "_fused"):
            assert f'extern "C" __global__ void passivbot_{kind}_multicoin{suffix}(' in lowered
        assert "[[" not in lowered
        for unit in ("1h", "1m"):
            for helper in ("update_bias_corrected_ema", "bootstrap_bias_corrected_ema"):
                assert f"side.volatility_{unit}[c] = {helper}(" in lowered
        if kind == "ema_anchor":
            assert "base + fmax(0.0f, vol1h * s1h + vol1m * s1m)" in lowered
            assert "if (long_offset.deferred)" in lowered and "if (short_offset.deferred)" in lowered
        else:
            assert "coin_entry_retracement_base + fmax(" in lowered
            assert "coin_close_retracement_base + fmax(" in lowered
            assert "coin_entry_threshold_base + fmax(" in lowered


@pytest.mark.parametrize("kind,span,slope", [
    ("EMA_ANCHOR", "offset_log_range_ema_span_1h_candles", "offset_log_range_1h_slope"),
    ("TRAILING_MARTINGALE", "log_range_ema_span_1h_candles", "close_retracement_log_range_1h_slope"),
])
def test_zero_base_positive_hourly_slope_requires_observed_history(kind, span, slope):
    from optimization.gpu import model
    from optimization.gpu.ema_bootstrap import validate_hourly_bootstrap_inputs

    keys = getattr(model, kind + "_MULTICOIN_PARAM_KEYS")
    params = np.zeros((1, len(keys)))
    pins = np.full((1, getattr(model, kind + "_COIN_OVERRIDE_COLS")), np.nan)
    for key in (span, slope, "n_positions", "total_wallet_exposure_limit_ratio"):
        params[:, keys.index(key)] = 1
    kwargs = dict(coin_ranges=[[0, 19, 2]], requested_start=0, warmup_bars=1, available=20)
    with pytest.raises(ValueError, match="unavailable hourly EMA"):
        validate_hourly_bootstrap_inputs(params, keys, [pins], first_observed=[3], **kwargs)
    validate_hourly_bootstrap_inputs(params, keys, [pins], first_observed=[2], **kwargs)


def test_bias_corrected_shader_continues_hourly_bootstrap_with_retained_mass():
    torch = pytest.importorskip("torch")
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("GPU unavailable")
    from optimization.gpu.runtime import compile_shader, gpu_device, synchronize

    source = COMMON.read_text()
    helpers = source[source.index("inline float update_bias_corrected_ema("):
                     source.index("inline float bootstrap_market_ema(")]
    probe = "#include <metal_stdlib>\nusing namespace metal;\n" + helpers + r"""
kernel void probe_hourly(constant float* hours, device float* output,
                         uint b [[thread_position_in_grid]]) {
    float num, den;
    bool observed;
    output[0] = bootstrap_bias_corrected_ema(hours, hours, 3, 0, 0, 1, 3.0f, 2, 3,
                                              num, den, observed);
    output[1] = den;
    output[2] = update_bias_corrected_ema(0.1f, 0.5f, num, den);
    output[3] = den;
}
"""
    device = gpu_device()
    hours = torch.tensor([1000.0, 0.0, -1.0, 0.6], device=device)
    output = torch.empty(4, dtype=torch.float32, device=device)
    compile_shader(probe).probe_hourly(hours, output, threads=1)
    synchronize()
    assert output.tolist() == pytest.approx([0.4, 0.75, 0.2 / 0.875, 0.875], rel=2e-6)
