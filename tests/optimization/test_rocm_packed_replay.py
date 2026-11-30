"""Independent HIP replay candidates own independent LDS slots."""
from types import SimpleNamespace
import numpy as np
import pytest
pytest.importorskip("torch")

from optimization.gpu import cuda_kernel, mps_kernel  # noqa: E402

@pytest.mark.parametrize('lanes', [1, 4])
def test_hip_dispatch_width(monkeypatch, lanes):
    monkeypatch.setattr(mps_kernel.torch.version, 'hip', 'test')
    runner = mps_kernel._MulticoinReplayRunner.__new__(mps_kernel._MulticoinReplayRunner)
    runner.hip_replay_lanes = lanes
    assert runner._cuda_temporal_block_size(1024) == lanes

@pytest.mark.parametrize('lanes', [1, 4])
def test_hip_packed_state_does_not_alias_candidates(lanes):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip('HIP required')
    from test_cuda_shared_replay_state import source
    library = cuda_kernel.CudaShaderLibrary(
        f'#define PASSIVBOT_HIP_REPLAY_LANES {lanes}\n' + source(128))
    output = torch.empty(5 * 2 * 128, device='cuda')
    library.state_probe(output, threads=5, group_size=(lanes, 1, 1))
    expected = np.empty((5, 2, 128), dtype=np.float32)
    for b in range(5):
        expected[b, 0] = b * 2 + np.arange(128)
        expected[b, 1] = b * 3 - np.arange(128)
    np.testing.assert_array_equal(output.cpu().numpy().reshape(expected.shape), expected)
    if lanes == 4:
        with pytest.raises(ValueError, match='4 candidates'):
            library.state_probe(output, threads=5, group_size=(1, 1, 1))

@pytest.mark.parametrize('strategy,sides,coins', [
    ('trailing_martingale', ('long',), 15),
    ('trailing_martingale', ('long', 'short'), 3),
    ('ema_anchor', ('long',), 3),
])
def test_hip_packed_replay_preserves_output_bits(strategy, sides, coins):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip('HIP required')
    from test_gpu_hsl_multicoin import make_proxy, raw
    outputs = []
    for lanes in (1, 4):
        proxy = make_proxy('coin', strategy, sides, minutes=512,
                           coin_count=coins, factual_hsl=True)
        runner = proxy.fused_runner or proxy.runners[sides[0]]
        runner.hip_replay_lanes = lanes
        runner.max_dispatch_candidate_bars = 8 * coins * len(sides) * 37
        _, output = raw(proxy, [
            {'hsl_drawdown_threshold_fraction': threshold}
            for threshold in (1e-6, .01, .03, .05, .1, .2, .5, .9)
        ])
        outputs.append({key: value.detach().cpu().numpy().tobytes()
                        if isinstance(value, torch.Tensor) else value
                        for key, value in output.items()})
    assert outputs[0] == outputs[1]
