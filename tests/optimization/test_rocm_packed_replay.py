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

@pytest.mark.parametrize('candidate_count', [7, 8])
@pytest.mark.parametrize('strategy,sides,coins', [
    ('trailing_martingale', ('long',), 15),
    ('trailing_martingale', ('long', 'short'), 3),
    ('ema_anchor', ('long',), 3),
])
def test_hip_packed_replay_preserves_output_bits(strategy, sides, coins, candidate_count):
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
            {f'{side}_hsl_drawdown_threshold_fraction': threshold for side in sides}
            for threshold in (1e-6, .01, .03, .05, .1, .2, .5, .9)[:candidate_count]
        ])
        assert any(
            isinstance(value, torch.Tensor) and value.ndim > 0
            and value.shape[0] == candidate_count
            and not torch.equal(value[0].expand_as(value), value)
            for value in output.values()
        ), "HSL thresholds must produce distinct candidate outputs"
        outputs.append({key: value.detach().cpu().numpy().tobytes()
                        if isinstance(value, torch.Tensor) else value
                        for key, value in output.items()})
    assert outputs[0] == outputs[1]


def test_single_lane_codegen_retains_scalar_shared_storage():
    assert '''#if PB_REPLAY_LANES == 1
        __shared__ T value;
        return value;
#else
        __shared__ T value[PB_REPLAY_LANES];
        return value[threadIdx.x];
#endif''' in cuda_kernel._CUDA_PREAMBLE


@pytest.mark.parametrize('max_throughput,expected', [(False, 1024), (True, 2048)])
def test_rocm_dispatch_candidate_ceiling(monkeypatch, max_throughput, expected):
    from optimization.gpu import runtime, service

    monkeypatch.setattr(runtime, 'gpu_vendor', lambda: 'amd')
    _, width, _ = service._mps_multicoin_dispatch_plan(
        'trailing_martingale', 8192, n_bars=512, n_coins=1, n_sides=1,
        max_candidate_bars=500_000_000, device='cuda', max_throughput=max_throughput,
    )
    assert width == expected


@pytest.mark.parametrize('vendor,max_mode,expected_ceiling,expected_initial', [
    ('amd', True, 8192, 4096),
    ('amd', False, 2048, 2),
    ('nvidia', True, 2048, 32),
])
def test_hip_wide_temporal_envelope_is_max_only(
    monkeypatch, vendor, max_mode, expected_ceiling, expected_initial,
):
    runner = mps_kernel._MulticoinReplayRunner.__new__(mps_kernel._MulticoinReplayRunner)
    runner.native_factual_hsl = True
    runner.bars = SimpleNamespace(device=SimpleNamespace(type='cuda'))
    runner.cuda_max_scratch_policy = max_mode
    runner.replay_tuning_mode = 'max' if max_mode else 'conservative'
    runner.interrupt_check = lambda: None
    runner.requested_start_idx = 1
    runner.run_config = SimpleNamespace(warmup_bars=1)
    runner._replay_library_args = ()
    runner.replay_kernel_name = 'replay'
    runner.temporal_chunk_bar_limit = 65536
    runner.max_dispatch_candidate_bars = 500_000_000
    runner.n_coins = runner.replay_sides = 1
    runner._history_batch_bytes = lambda _: 0
    runner.hsl_scratch_budget_bytes = 1024
    runner._replay_state_bytes = 32
    runner._replay_states = {(1024, 32): 'state'}
    monkeypatch.setattr(mps_kernel, 'gpu_vendor', lambda *_: vendor)
    class Observed(Exception):
        pass
    def controller(ceiling, *, initial_bars, **_kwargs):
        assert (ceiling, initial_bars) == (expected_ceiling, expected_initial)
        raise Observed
    monkeypatch.setattr(mps_kernel, 'ReplayDurationController', controller)
    with pytest.raises(Observed):
        runner._dispatch_replay(SimpleNamespace(replay=lambda: None), (),
                               (1, 0), batch_size=1024, scalars=None)


@pytest.mark.parametrize('capacity,lanes', [(512, 1), (1024, 4), (2048, 4)])
def test_rocm_max_keeps_accounting_without_global_state(monkeypatch, capacity, lanes):
    from optimization.gpu import autotune, service

    proxy = service.SharedAccountReplay.__new__(service.SharedAccountReplay)
    proxy.run = proxy.data = None
    proxy._automatic_scratch_budget = proxy._max_throughput = True
    proxy.batch_size = capacity
    proxy.strategy_kind = 'trailing_martingale'
    proxy.shared_account_fused = False
    proxy.sides = ['long']
    proxy._torch = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=lambda: (8 * 2**30, 16 * 2**30), get_device_properties=lambda *_: SimpleNamespace(gcnArchName='gfx1030')))
    runner = SimpleNamespace(bars=SimpleNamespace(device='unused'), n_coins=15,
                             replay_sides=1, parameter_keys=('threshold',),
                             hip_replay_lanes=1, cuda_global_replay_side_state=False)
    runner.bars.device = SimpleNamespace(type='cuda')
    runner.max_dispatch_candidate_bars = 1000000
    monkeypatch.setattr(service, 'gpu_vendor', lambda *_: 'amd')
    monkeypatch.setattr(mps_kernel.torch.cuda, 'get_device_properties',
                        lambda *_: SimpleNamespace(gcnArchName='gfx1030'))
    monkeypatch.setattr(autotune, 'cuda_history_budget', lambda *_args, **_kwargs: 12345)
    proxy._construct_runner('long', lambda *_args, **_kwargs: runner, {})
    assert runner.cuda_max_scratch_policy
    assert not runner.cuda_global_replay_side_state
    assert runner.hip_replay_lanes == lanes
    assert runner._max_mode_scratch_ceiling_bytes == 12345



@pytest.mark.parametrize("vendor,mode,capacity,coins,sides,strategy,arch,expected", [
    ("amd", "max", 1024, 17, 1, "trailing_martingale", "gfx1030", 1),
    ("amd", "max", 1024, 16, 2, "trailing_martingale", "gfx1030", 1),
    ("amd", "max", 1024, 16, 1, "ema_anchor", "gfx1030", 1),
    ("amd", "max", 1024, 16, 1, "trailing_martingale", "gfx1100", 1),
    ("amd", "max", 1024, 16, 1, "trailing_martingale", None, 1),
    ("amd", "conservative", 1024, 16, 1, "trailing_martingale", "gfx1030", 1),
    ("nvidia", "max", 1024, 16, 1, "trailing_martingale", "gfx1030", 1),
    ("amd", "max", 1024, 16, 1, "trailing_martingale", "gfx1030:xnack-", 4),
])
def test_packed_lane_guard_boundaries(monkeypatch, vendor, mode, capacity, coins,
                                      sides, strategy, arch, expected):
    from optimization.gpu import autotune, service
    proxy = service.SharedAccountReplay.__new__(service.SharedAccountReplay)
    proxy.run = proxy.data = None
    proxy._automatic_scratch_budget = True
    proxy._max_throughput = mode == "max"
    proxy._tuning_mode = mode
    proxy.batch_size = capacity
    proxy.strategy_kind = strategy
    proxy.shared_account_fused = False
    proxy.sides = ["long"]
    proxy._torch = SimpleNamespace(cuda=SimpleNamespace(
        mem_get_info=lambda: (8 * 2**30, 16 * 2**30),
        get_device_properties=lambda *_: SimpleNamespace(gcnArchName=arch)))
    runner = SimpleNamespace(
        bars=SimpleNamespace(device=SimpleNamespace(type="cuda")),
        n_coins=coins, replay_sides=sides, parameter_keys=("threshold",),
        hip_replay_lanes=1, cuda_global_replay_side_state=False,
        max_dispatch_candidate_bars=1000000, hsl_scratch_budget_bytes=12345)
    monkeypatch.setattr(service, "gpu_vendor", lambda *_: vendor)
    monkeypatch.setattr(autotune, "cuda_history_budget", lambda *_args, **_kwargs: 12345)
    proxy._construct_runner("long", lambda *_args, **_kwargs: runner, {})
    assert runner.hip_replay_lanes == expected

def test_gfx1030_max_production_admission_uses_packed_replay():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("gfx1030 HIP device required for production packed admission")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1030":
        pytest.skip("gfx1030 required for four-lane admission")
    from test_gpu_hsl_multicoin import make_proxy

    candidates = [
        {"long_hsl_drawdown_threshold_fraction": threshold}
        for threshold in (1e-6, .01, .03, .05, .1, .2, .5)
    ]
    outputs = []
    for capacity, expected_lanes in ((512, 1), (1024, 4)):
        proxy = make_proxy("coin", "trailing_martingale", ("long",),
                           minutes=512, coin_count=15, batch_size=capacity,
                           tuning_mode="max", dispatch_budget=15 * 7 * 37)
        runner = proxy.runners["long"]
        assert runner.replay_tuning_mode == "max"
        assert runner.hip_replay_lanes == expected_lanes
        results = proxy.evaluate(candidates)  # production service admission, not runner.run
        outputs.append(results)
    assert outputs[0] == outputs[1]
    assert len({str(row) for row in outputs[1]}) > 1


@pytest.mark.parametrize("strategy", ["EMA", "TM"])
@pytest.mark.parametrize("native,temporal", [(False, False), (True, False), (True, True)])
def test_hip_whole_native_replay_uses_safe_optimizer_level(strategy, native, temporal):
    source = (f"#define PASSIVBOT_HSL_FACTUAL_ONLY {int(native)}\n"
              f"#define PASSIVBOT_{strategy}_MULTICOIN_CHUNKED {int(temporal)}\n")
    options = cuda_kernel._shader_compile_options(source, "hip")
    assert ("-O1" in options) == (native and not temporal)
    assert "-ffp-contract=off" in options
    assert "-fno-unroll-loops" in options
    assert cuda_kernel._shader_compile_options(source, "cuda") == (
        "--std=c++17", "--fmad=false",
    )
