"""Device-independent lowering and exact continuation checks for replay shaders."""

import numpy as np
import pytest


@pytest.fixture(scope="module", autouse=True)
def verify_native_shader_source():
    import passivbot_rust  # noqa: F401
    from rust_utils import verify_loaded_runtime_extension

    verify_loaded_runtime_extension()


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("global_side_state", [False, True])
def test_hotpath_shader_lowers_to_cuda(monkeypatch, strategy, global_side_state):
    pytest.importorskip("torch")
    from optimization.gpu import mps_kernel
    from optimization.gpu.cuda_kernel import _hipify, cuda_source

    def lower(source, *, cuda_coin_capacity):
        return cuda_source(source, coin_capacity=cuda_coin_capacity)

    monkeypatch.setattr(mps_kernel, "gpu_device", lambda _: "cuda")
    monkeypatch.setattr(mps_kernel, "compile_shader", lower)
    load = getattr(mps_kernel, f"_{strategy}_multicoin_shader_library").__wrapped__
    lowered = load(
        temporal_chunking=True,
        cuda_coin_capacity=8,
        hsl_factual_only=True,
        cuda_global_replay_side_state=global_side_state,
    )
    assert "__device__ inline bool hsl_decay_observe_at(" in lowered
    assert "constexpr ulong powers[]" in lowered
    assert "constexpr pb_ulong powers[]" in _hipify(lowered)
    assert "[[" not in lowered


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("sides", [("long",), ("short",), ("long", "short")])
def test_coin_hsl_continuation_preserves_float_bits(strategy, sides):
    torch = pytest.importorskip("torch")
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("actual supported Metal/CUDA execution required")
    from test_gpu_hsl_multicoin import make_proxy, raw

    proxy = make_proxy(
        "coin", strategy, sides, minutes=256, coin_count=8,
        override={"enabled": False}, override_side=sides[0],
    )
    runner = proxy.fused_runner or proxy.runners[sides[0]]
    runner.max_dispatch_candidate_bars = None
    _, full = raw(proxy, [{}])
    assert full["fill_count"].item() > 0
    assert "core_observations" in full

    runner.max_dispatch_candidate_bars = 8 * len(sides) * 37
    _, chunked = raw(proxy, [{}])
    assert runner._last_temporal_dispatch["dispatch_count"] > 1
    assert full.keys() == chunked.keys()
    for key, value in full.items():
        if isinstance(value, torch.Tensor):
            actual = chunked[key].cpu().numpy()
            expected = value.cpu().numpy()
            if expected.dtype == np.float32:
                actual, expected = actual.view(np.uint32), expected.view(np.uint32)
            np.testing.assert_array_equal(actual, expected, err_msg=key)
        else:
            assert chunked[key] == value, key
