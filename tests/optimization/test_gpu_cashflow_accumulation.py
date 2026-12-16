"""Small factual cashflows retain their contribution to GPU account sizing."""
from functools import lru_cache

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from optimization.gpu.runtime import gpu_device

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="GPU required"
)

_PROBE = r"""
kernel void balance_state_bytes(device int* output, uint b [[thread_position_in_grid]]) {
    if (b == 0) output[0] = int(sizeof(JointPortfolioAccount));
}
kernel void accumulate_cashflows(
    constant float* values, device JointPortfolioAccount* saved,
    device float* output, constant int& begin, constant int& end,
    uint b [[thread_position_in_grid]]
) {
    if (b > 0) return;
    JointPortfolioAccount account = begin == 0
        ? init_joint_portfolio_account(1000.0f) : saved[0];
    for (int i = begin; i < end; ++i)
        record_joint_portfolio_fill(account, values[i], (i & 1) == 0);
    saved[0] = account;
    output[0] = account.balance;
}
"""

@lru_cache(maxsize=2)
def _library(strategy):
    import passivbot_rust
    from rust_utils import verify_loaded_runtime_extension
    from test_gpu_mps import compile_shader

    verify_loaded_runtime_extension()
    source = getattr(passivbot_rust, f"mps_{strategy}_multicoin_source_py")()
    return compile_shader(source + _PROBE)

@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("pattern", ["fees", "profits_and_fees", "loss_recovery"])
def test_cashflow_accumulation_matches_precise_encoded_sum_across_dispatches(strategy, pattern):
    if pattern == "fees":
        values = np.full(100_000, -.0002, dtype=np.float32)
    elif pattern == "profits_and_fees":
        values = np.tile(np.array([.03, -.0002], dtype=np.float32), 25_000)
    else:
        values = np.concatenate([np.full(10_000, -.003, dtype=np.float32),
                                 np.full(10_000, .0031, dtype=np.float32)])
    # Sum the actual encoded factual cashflows in f64, independent of the kernel.
    expected = np.float32(1000. + values.astype(np.float64).sum())
    device = gpu_device()
    library = _library(strategy)
    payload = torch.tensor(values, device=device)
    size = torch.empty(1, dtype=torch.int32, device=device)
    library.balance_state_bytes(size, threads=1)
    state = torch.empty(int(size.item()), dtype=torch.uint8, device=device)
    output = torch.empty(1, dtype=torch.float32, device=device)
    library.accumulate_cashflows(payload, state, output, 0, len(values), threads=1)
    whole = output.item()
    assert abs(whole - float(expected)) <= float(np.spacing(expected)), (whole, expected)
    # Resume the native account state through real separate device dispatches.
    cuts = [0, 97, 313, len(values) // 2, len(values)]
    for begin, end in zip(cuts, cuts[1:]):
        library.accumulate_cashflows(payload, state, output, begin, end, threads=1)
    assert output.item() == whole


def test_cuda_passive_cost_survives_partial_reduction_and_rejects_missing_tick():
    import passivbot_rust
    from optimization.gpu.runtime import gpu_vendor
    from rust_utils import verify_loaded_runtime_extension
    from test_gpu_mps import compile_shader

    if gpu_vendor() != "nvidia":
        pytest.skip("CUDA directional exposure accounting")
    verify_loaded_runtime_extension()
    probe = r"""
kernel void passive_cost_probe(
    constant float* settings, device float* output, uint b [[thread_position_in_grid]]
) {
    if (b > 0) return;
    for (int i = 0; i < 2; ++i) {
        TmExposure state = {};
        state.valid = true;
        bool sell = i == 1;
        tm_exposure_fill(state, settings, 1, 0, 100, 1.0f, 1.0f, true, sell, 0.0f);
        tm_exposure_fill(state, settings, 1, 0, 120, 1.0f, 2.0f, true, sell, 0.0f);
        output[i * 4] = float(tm_exposure_fill(
            state, settings, 1, 0, 130, 0.5f, 1.5f, false, sell, 0.0f));
        output[i * 4 + 1] = float(state.cost[0]);
        output[i * 4 + 2] = float(tm_exposure_fill(
            state, settings, 1, 0, -1, 1.5f, 0.0f, false, sell, -7.0f));
        output[i * 4 + 3] = float(state.valid);
    }
}
"""
    source = ("#define PASSIVBOT_TM_PRECISE_TWEL 1\n"
              + passivbot_rust.mps_trailing_martingale_multicoin_source_py() + probe)
    library = compile_shader(source, cuda_coin_capacity=1)
    settings = np.zeros(15, dtype=np.float32)
    settings[0] = 0.5
    # Each tick costs 0.5 per unit. Closing one unit realizes +/-10 and pays 0.065.
    terms = np.array([0.5, 0.001], dtype=np.float64).view(np.float32)
    inputs = torch.tensor(np.concatenate([settings, terms]), device=gpu_device())
    output = torch.empty((2, 4), device=gpu_device())
    library.passive_cost_probe(inputs, output, threads=1)
    np.testing.assert_allclose(output.cpu().numpy(),
                               [[9.935, 165, -7, 0], [-10.065, 165, -7, 0]], atol=1e-6)
