"""Duration, memory and dispatch policy for the two active GPU tuning modes."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from optimization.gpu.autotune import BatchController, ReplayDurationController, history_dispatch_ceiling
from optimization.gpu.service import SharedAccountReplay, _mps_multicoin_dispatch_plan


@pytest.fixture
def temporal_replay(monkeypatch):
    torch = pytest.importorskip("torch")
    from optimization.gpu import mps_kernel

    runner = mps_kernel._MulticoinReplayRunner.__new__(mps_kernel._MulticoinReplayRunner)
    runner.n = 2000
    runner.n_coins = runner.replay_sides = 1
    runner.requested_start_idx = 257
    runner.run_config = SimpleNamespace(warmup_bars=1)
    runner.max_dispatch_candidate_bars = 10_000_000
    runner.replay_kernel_name = "replay"
    runner.native_factual_hsl = True
    runner._history_batch_bytes = lambda _: 0
    runner.hsl_scratch_budget_bytes = 1024
    runner._replay_state_bytes = 32
    runner.interrupt_check = lambda: None
    clock = 0.0
    ranges = []

    class Kernel:
        max_threads_per_threadgroup = 1024
        thread_execution_width = 32

        def __call__(self, _state, replay_range, *, threads, group_size):
            nonlocal clock
            begin, end = replay_range[:2]
            rate = 4_000_000 if begin < runner.requested_start_idx else 1_000_000
            seconds_per_bar = self.seconds_per_bar
            if seconds_per_bar is None:
                seconds_per_bar = threads[0] / rate
            clock += (end - begin) * seconds_per_bar
            ranges.append((begin, end))

    def run(device, mode, width, *, streamed=False, seconds_per_bar=None, variant="default"):
        ranges.clear()
        runner.n = 12_000 if seconds_per_bar is not None else 2000
        stop = runner.n - 400
        runner.bars = SimpleNamespace(device=torch.device(device))
        runner.replay_tuning_mode = mode
        runner._replay_state_sizes = {(variant,): 32}
        runner._prepare_replay_state_layout(None, (variant,))
        runner._replay_states = {(width, 32): "state"}
        kernel = Kernel()
        kernel.seconds_per_bar = seconds_per_bar
        runner._dispatch_temporal_replay(
            kernel, (), (stop, (stop - 1) * width), batch_size=width,
            scalars=None, tick_paths={"prices": "fixture"} if streamed else {}, profile_pipeline=False,
        )
        return list(ranges), dict(runner._last_temporal_dispatch)

    monkeypatch.setattr(mps_kernel.time, "perf_counter", lambda: clock)
    monkeypatch.setattr(mps_kernel, "gpu_device", lambda *_: runner.bars.device.type)
    monkeypatch.setattr(mps_kernel, "torch", SimpleNamespace(tensor=lambda values, **_: values, int32="int32"))
    monkeypatch.setattr(mps_kernel, "synchronize", lambda: None)
    monkeypatch.setattr(mps_kernel, "_require_available_held_valuation", lambda _: None)
    monkeypatch.setattr(mps_kernel, "_metal_tick_window_arguments", lambda args, *_a, **_kw: nullcontext((args, 0)))
    return run


@pytest.mark.parametrize("device", ["mps", "cuda"])
@pytest.mark.parametrize("mode,target,first", [
    ("conservative", 0.05, 2), ("refresh", 0.05, 2), ("max", 1.0, 32), ("off", None, 1599),
])
def test_modes_set_duration_and_conservative_cold_seed(temporal_replay, device, mode, target, first):
    ranges, profile = temporal_replay(device, mode, 1024)
    assert ranges[0] == (1, 1 + first)
    assert profile.get("dispatch_duration_target_seconds") == target
    assert profile.get("adaptive_temporal_chunks", False) == (target is not None)


def test_desktop_controller_grows_below_30ms_and_shrinks_above_75ms():
    controller = ReplayDurationController(100, target_seconds=0.05, initial_bars=8, desktop_responsive=True)
    for _ in range(3):
        controller.observe(8, 0.031)
    assert controller.bars == 8
    for _ in range(3):
        controller.observe(8, 0.029)
    assert controller.bars == 16
    controller.observe(16, 0.074)
    assert controller.bars == 16
    controller.observe(16, 0.076)
    assert controller.bars == 9


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_warm_start_uses_phase_rate_and_scales_to_new_width(temporal_replay, device):
    cold, _ = temporal_replay(device, "max", 2048)
    warm, _ = temporal_replay(device, "max", 4096)
    assert cold[0] == (1, 17)
    assert (257, 273) in cold
    assert warm[0] == (1, 257)  # Warmup rate saturates the phase boundary.
    assert warm[1][0] == 257
    assert abs((warm[1][1] - warm[1][0]) - 244) <= 1


@pytest.mark.parametrize("mode,target_seconds", [("conservative", 0.05), ("max", 1.0)])
def test_narrow_replay_warm_start_does_not_extrapolate_measured_rate(
    temporal_replay, mode, target_seconds,
):
    seconds_per_bar = 0.0005
    temporal_replay("mps", mode, 4096, seconds_per_bar=seconds_per_bar)
    ranges, _ = temporal_replay("mps", mode, 64, seconds_per_bar=seconds_per_bar)

    assert ranges[0][1] - 1 <= target_seconds / seconds_per_bar
    trading_begin, trading_end = next((begin, end) for begin, end in ranges if begin == 257)
    initial_trading_bars = trading_end - trading_begin
    target_bars = target_seconds / seconds_per_bar
    assert target_bars - 1 <= initial_trading_bars <= target_bars


def test_compiled_kernel_variants_calibrate_independently(temporal_replay):
    temporal_replay("mps", "max", 4096, seconds_per_bar=0.0005, variant="fast")
    cold, _ = temporal_replay("mps", "max", 4096, seconds_per_bar=0.005, variant="slow")
    warm, _ = temporal_replay("mps", "max", 4096, seconds_per_bar=0.005, variant="slow")
    fast, _ = temporal_replay("mps", "max", 4096, seconds_per_bar=0.0005, variant="fast")

    assert cold[0] == (1, 9)
    assert 199 <= warm[0][1] - 1 <= 200
    assert fast[0] == (1, 257)


def test_streamed_replay_calibration_is_independent_of_resident_replay(temporal_replay):
    temporal_replay("mps", "max", 4096)
    resident, _ = temporal_replay("mps", "max", 4096)
    first_streamed, _ = temporal_replay("mps", "max", 4096, streamed=True)
    next_streamed, _ = temporal_replay("mps", "max", 4096, streamed=True)
    assert first_streamed[0] == (1, 9)
    assert resident[0] == next_streamed[0] == (1, 257)


def test_metal_max_uses_live_headroom_above_512_mib(monkeypatch):
    pytest.importorskip("torch")
    from optimization.gpu import mps_kernel, residency

    mib = 2**20
    runner = mps_kernel._MulticoinReplayRunner.__new__(mps_kernel._MulticoinReplayRunner)
    runner.bars = SimpleNamespace(device=SimpleNamespace(type="mps"))
    runner.replay_sides = 1
    runner.parameter_keys = ()
    runner.hsl_scratch_budget_bytes = 512 * mib
    runner._replay_state_bytes = 8 * mib
    runner._buffers = {}
    runner._hsl_scratch_buffers = {}
    runner._replay_states = {}
    runner._sizes = {}
    runner._full_end_steps = {}
    runner._core_buffers = {}
    runner._history_bytes_per_candidate = lambda: 8 * mib
    runner._history_workspace_bytes = lambda: 0

    proxy = SharedAccountReplay.__new__(SharedAccountReplay)
    proxy.run = proxy.data = None
    proxy._automatic_scratch_budget = proxy._max_throughput = True
    proxy.fused_runner = proxy._construct_runner("fused", lambda *_: runner, {})
    assert history_dispatch_ceiling(proxy, 128) == 128
    monkeypatch.setattr(residency, "mps_max_available_bytes", lambda *_args, **_kwargs: 800 * mib)

    runner._admit_mps_max_scratch(100)
    assert runner.hsl_scratch_budget_bytes == 800 * mib
    runner._replay_states = {(100, runner._replay_state_bytes): SimpleNamespace(nbytes=64 * mib)}
    runner._admit_mps_max_scratch(100)
    assert runner.hsl_scratch_budget_bytes == 864 * mib


@pytest.mark.parametrize("mode", ["conservative", "refresh"])
@pytest.mark.parametrize("vram_gib,expected_reserve_gib", [(4, 1), (10, 2)])
def test_cuda_desktop_policy_packs_candidates_and_keeps_vram_reserve(
    monkeypatch, mode, vram_gib, expected_reserve_gib,
):
    torch = pytest.importorskip("torch")
    from optimization.gpu import mps_kernel, service
    monkeypatch.setattr(service, "gpu_vendor", lambda *_: "nvidia")

    gib = 2**30
    runner = mps_kernel.MpsEmaAnchorMulticoinRunner.__new__(mps_kernel.MpsEmaAnchorMulticoinRunner)
    runner.bars = SimpleNamespace(device=torch.device("cuda"))
    runner.max_dispatch_candidate_bars = 500_000_000
    runner._history_batch_bytes = lambda width: width * 2**20
    proxy = SharedAccountReplay.__new__(SharedAccountReplay)
    proxy.run = proxy.data = None
    proxy._automatic_scratch_budget = True
    proxy._tuning_mode = mode
    proxy.shared_account_fused = False
    proxy.sides = ("long",)
    proxy.strategy_kind = "ema_anchor"
    proxy._torch = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=lambda: (3 * gib, vram_gib * gib)))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=46))

    proxy._construct_runner("long", lambda *_: runner, {})
    assert runner.replay_tuning_mode == mode
    assert runner.cuda_global_replay_side_state
    assert not runner.cuda_max_scratch_policy
    assert runner.hsl_scratch_budget_bytes == (3 - expected_reserve_gib) * gib
    assert [runner._cuda_temporal_block_size(width) for width in (256, 512, 1024, 4096)] == [1, 4, 8, 16]


def test_metal_pipeline_limits_are_cached_and_group_size_is_bounded(monkeypatch):
    pytest.importorskip("torch")
    from optimization.gpu import mps_kernel

    reads = []

    class Kernel:
        @property
        def max_threads_per_threadgroup(self):
            reads.append("max")
            return 48

        @property
        def thread_execution_width(self):
            reads.append("width")
            return 32

    monkeypatch.setattr(mps_kernel, "gpu_device", lambda *_: "mps")
    kernel = Kernel()
    assert mps_kernel._metal_replay_group_options(kernel, 1024, temporal=True)["group_size"] == (32, 1, 1)
    assert mps_kernel._metal_replay_group_options(kernel, 15, temporal=True)["group_size"] == (15, 1, 1)
    assert reads == ["max", "width"]


def test_metal_max_plan_removes_legacy_candidate_step_cap_but_keeps_work_cap():
    for work_cap, bars in [(2_000_000_000, 8192), (4096 * 16 * 2 * 768, 768)]:
        assert _mps_multicoin_dispatch_plan(
            "ema_anchor", 4096, n_bars=525600, n_coins=16, n_sides=2,
            max_candidate_bars=work_cap, device="mps", max_throughput=True,
        ) == (True, 4096, bars)


@pytest.mark.parametrize("initial,midpoint", [(2048, 3072), (3072, 3584)])
def test_rejected_metal_ceiling_growth_probes_one_midpoint(initial, midpoint):
    controller = BatchController(
        4096, initial, probe_inner_growth=True, min_seconds=0, window_samples=2,
        require_repeatable_width=True, rate_aggregation="per_count",
    )

    def observe_window():
        width = controller.width
        for _ in range(2):
            controller.observe(width, width / 4096, cold=False)

    observe_window()
    assert controller.width == 4096
    observe_window()
    assert controller.width == initial
    for _ in range(4):
        observe_window()
    assert controller.width == midpoint
    observe_window()
    assert controller.width == initial
    for _ in range(4):
        observe_window()
    assert controller.width == initial // 2


def test_cuda_stream_wait_spins_only_briefly_then_yields(monkeypatch):
    import sys
    from optimization.gpu import runtime

    ready = iter([False, False, False, True])
    ticks = iter([0.0, 0.001, 0.0015, 0.002])
    sleeps = []
    torch = SimpleNamespace(cuda=SimpleNamespace(Event=lambda: SimpleNamespace(
        record=lambda: None, query=lambda: next(ready),
    )))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(runtime, "gpu_device", lambda *_: "cuda")
    monkeypatch.setattr(runtime, "time", SimpleNamespace(
        perf_counter=lambda: next(ticks), sleep=sleeps.append,
    ))
    runtime.wait_for_cuda_stream()
    assert sleeps == [0.0005, 0.0005]


@pytest.mark.parametrize("strategy", ["trailing_martingale", "ema_anchor"])
def test_real_metal_replay_is_bit_identical_across_modes(strategy):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("Metal required")
    from rust_utils import verify_loaded_runtime_extension
    from test_gpu_hsl_multicoin import make_proxy, raw

    verify_loaded_runtime_extension()
    proxy = make_proxy("portfolio", strategy, minutes=1152, coin_count=4)
    candidates = [{}, {"hsl_drawdown_threshold_fraction": 1e-6}] * 4
    conservative, conservative_outputs = raw(proxy, candidates, profile=True)
    conservative_profile = conservative.last_profile
    conservative_core = conservative._core_output.detach().cpu().contiguous().numpy().tobytes()

    proxy._max_throughput = proxy._automatic_scratch_budget = True
    proxy._tuning_mode = "max"
    proxy._create_runners()
    maximum, max_outputs = raw(proxy, candidates, profile=True)
    assert maximum.mps_max_scratch_policy
    assert maximum.last_profile["dispatch_duration_target_seconds"] == 1.0
    assert conservative_profile["dispatch_duration_target_seconds"] == 0.05
    assert maximum.last_profile["dispatch_count"] < conservative_profile["dispatch_count"]
    metal_kernel = maximum._metal_replay_kernel[1]
    raw(proxy, candidates)
    assert maximum._metal_replay_kernel[1] is metal_kernel
    assert maximum._core_output.detach().cpu().contiguous().numpy().tobytes() == conservative_core
    assert max_outputs.keys() == conservative_outputs.keys()
    for key, actual in max_outputs.items():
        expected = conservative_outputs[key]
        if isinstance(actual, torch.Tensor):
            assert actual.detach().cpu().contiguous().numpy().tobytes() == (
                expected.detach().cpu().contiguous().numpy().tobytes()
            ), key
        elif isinstance(actual, np.ndarray):
            assert actual.tobytes() == expected.tobytes(), key
        else:
            assert actual == expected, key
