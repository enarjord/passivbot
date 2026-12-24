"""Device-specific initial width stays on the execution owner and inside limits."""

import builtins
from contextlib import contextmanager
from threading import Event, get_ident
from types import SimpleNamespace
import sys

import pytest

from optimization.gpu.executor import BacktestRequest, ReplayResult
from optimization.gpu.native import CudaBacktestService, NativeBacktestService


@pytest.mark.parametrize("setting,mode", [
    (None, "auto"), ("auto", "refresh"), (4, "auto"), (None, "off"), (None, "max"),
])
def test_native_construction_never_imports_device_runtime(monkeypatch, setting, mode):
    original = builtins.__import__
    def cpu_only(name, *args, **kwargs):
        if name in {"torch", "optimization.gpu.runtime", "optimization.gpu.residency"}:
            pytest.fail(f"producer construction imported {name}")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", cpu_only)
    with NativeBacktestService(batch_size=setting, tuning_mode=mode) as service:
        assert service._executor._thread is None
        assert not service._batch_policy.controllers


@pytest.mark.parametrize(
    "service_class,device,setting,mode,max_pending,prepared_ceiling,expected",
    [
        (NativeBacktestService, "mps", None, "auto", 320, 512, 320),
        (NativeBacktestService, "mps", "auto", "refresh", 320, 512, 320),
        (NativeBacktestService, "mps", None, "auto", 1024, 512, 512),
        (NativeBacktestService, "mps", None, "auto", 1024, 1024, 1024),
        (NativeBacktestService, "mps", None, "max", 4096, 4096, 3072),
        (NativeBacktestService, "mps", None, "max", 4096, 1500, 1500),
        (NativeBacktestService, "mps", 4, "max", 4096, 4096, 4),
        (NativeBacktestService, "mps", "auto", "refresh", 2048, 2048, 1024),
        (NativeBacktestService, "mps", None, "auto", 1024, 173, 173),
        (NativeBacktestService, "cuda", None, "auto", 320, 512, 64),
        (CudaBacktestService, "cuda", None, "auto", 320, 512, 64),
        (NativeBacktestService, "cuda", None, "max", 320, 512, 256),
        (CudaBacktestService, "cuda", None, "max", 320, 85, 85),
        (CudaBacktestService, "cuda", 4, "max", 320, 512, 4),
        (NativeBacktestService, "mps", None, "auto", 2, 512, 2),
        (NativeBacktestService, "mps", None, "auto", 1, 512, 1),
        (NativeBacktestService, "mps", None, "auto", 320, 3, 3),
        (NativeBacktestService, "mps", 4, "auto", 320, 512, 4),
        (NativeBacktestService, "mps", 4, "auto", 2, 512, 2),
        (NativeBacktestService, "cuda", 4, "auto", 320, 512, 4),
        (NativeBacktestService, "mps", None, "off", 320, 512, 64),
        (NativeBacktestService, "mps", None, "off", 1, 512, 1),
        (NativeBacktestService, "cuda", None, "off", 320, 512, 64),
    ],
)
def test_owner_selects_initial_width_before_prepared_admission_without_extra_replay(
    monkeypatch, service_class, device, setting, mode, max_pending, prepared_ceiling, expected
):
    from optimization.gpu import residency, runtime

    producer = get_ident()
    ownership, calls = [], []
    preparing, release = Event(), Event()
    def owner_device():
        assert get_ident() != producer
        ownership.append(("device", get_ident()))
        return device
    @contextmanager
    def metal_scope(**options):
        assert options == (
            {"input_memory_budget": residency.MpsInputMemoryBudget(1, 1, max_throughput=True)}
            if mode == "max" else {}
        )
        ownership.append(("mps", get_ident()))
        yield None
    @contextmanager
    def cuda_scope(*, input_memory_budget):
        assert input_memory_budget == residency.CudaInputMemoryBudget(1, 1, 3, mode == "max")
        ownership.append(("cuda", get_ident()))
        yield None
    monkeypatch.setattr(runtime, "gpu_device", owner_device)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(residency, "capture_mps_input_memory_budget",
                        lambda _torch, *, max_throughput=False:
                        residency.MpsInputMemoryBudget(1, 1, max_throughput))
    monkeypatch.setattr(residency, "capture_cuda_input_memory_budget",
                        lambda _torch, *, max_throughput=False:
                        residency.CudaInputMemoryBudget(1, 1, 3, max_throughput))
    monkeypatch.setattr(residency, "metal_residency_scope", metal_scope)
    monkeypatch.setattr(residency, "cuda_residency_scope", cuda_scope)
    service = service_class(batch_size=setting, tuning_mode=mode, max_pending=max_pending,
                            max_batch_delay=0)
    class Replay:
        def evaluate(self, candidates):
            calls.append([row["value"] for row in candidates])
            return [ReplayResult({"value": row["value"]}, False) for row in candidates]
    @contextmanager
    def factory():
        assert get_ident() == ownership[0][1] != producer
        # The worker first claims one unprepared request; only preparation owns
        # the work/scratch ceiling and lets the executor fill that dispatch.
        assert service._batch_policy.width("market", service._batch_size) == 1
        assert not service._batch_policy.controllers
        if service._batch_tuner is not None:
            assert service._batch_tuner.initial == {
                ("mps", True): 3072, ("mps", False): 1024,
                ("cuda", True): 256, ("cuda", False): 64,
            }[device, mode == "max"]
        preparing.set()
        assert release.wait(3)
        service._batch_policy.constrain("market", prepared_ceiling)
        yield Replay()
    service._executor.register_dataset_factory("market", factory)
    try:
        first = service.submit(BacktestRequest("0", "market", {"value": 0}))
        assert preparing.wait(3)
        assert first.running()
        futures = [first, *(service.submit(BacktestRequest(str(index), "market", {"value": index}))
                            for index in range(1, expected))]
        release.set()
        assert [future.result(timeout=3).metrics for future in futures] == [
            {"value": index} for index in range(expected)
        ]
        assert service._batch_policy.width("market", service._batch_size) == expected
    finally:
        release.set()
        service.close(cancel_pending=True)
    assert ownership == [("device", ownership[0][1]), (device, ownership[0][1])]
    assert calls == [list(range(expected))]


def test_max_uses_automatic_width_without_explicit_sizing():
    from optimization.gpu.model import CUDA_MAX_BATCH_CANDIDATES, CUDA_MAX_INITIAL_BATCH_CANDIDATES

    with NativeBacktestService(tuning_mode="max") as service:
        assert service._batch_tuner.initial == CUDA_MAX_INITIAL_BATCH_CANDIDATES
        assert service._executor.batch_size == service._executor.max_pending == CUDA_MAX_BATCH_CANDIDATES
    with NativeBacktestService() as service:
        assert service._batch_tuner is None
        assert service._executor.batch_size == 64
        assert service._executor.max_pending == 1024


def test_max_explicit_width_keeps_multi_scenario_transport_capacity():
    with NativeBacktestService(batch_size=512, tuning_mode="max", auto_request_capacity=20_000) as service:
        assert service._executor.batch_size == 512
        assert service._executor.max_pending == 20_000
        assert service.cohort_width is None
        assert service.accepted_cohort_width is None


def test_metal_max_rejects_a_mismatched_supplied_budget(monkeypatch):
    from optimization.gpu import residency, runtime

    monkeypatch.setattr(runtime, "gpu_device", lambda: "mps")
    with NativeBacktestService(
        tuning_mode="max", input_memory_budget=residency.MpsInputMemoryBudget(1, 1),
    ) as service:
        with pytest.raises(ValueError, match="Metal input memory budget.*tuning mode"):
            with service._worker_scope():
                pytest.fail("wrong budget must not open resources")


def test_cuda_max_rejects_a_mismatched_supplied_budget(monkeypatch):
    from optimization.gpu import residency, runtime

    monkeypatch.setattr(runtime, "gpu_device", lambda: "cuda")
    with NativeBacktestService(
        tuning_mode="max", input_memory_budget=residency.CudaInputMemoryBudget(1, 1, 3),
    ) as service:
        with pytest.raises(ValueError, match="input memory budget.*tuning mode"):
            with service._worker_scope():
                pytest.fail("wrong budget must not open resources")


def test_rocm_limits_are_selected_without_prior_torch_import(monkeypatch):
    from optimization.gpu import native, runtime

    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    observed = []
    monkeypatch.setattr(runtime, 'gpu_vendor', lambda: observed.append('vendor') or 'amd')
    monkeypatch.setattr(native, 'cuda_initial_candidate_width',
                        lambda: pytest.fail('ROCm must not calibrate NVIDIA waves'))
    assert native.max_candidate_widths('cuda') == (512, 2048)
    assert observed == ['vendor']


@pytest.mark.parametrize("vendor,cohort,enabled", [
    ("nvidia", 1024, True), ("nvidia", None, False), ("amd", 1024, False),
])
def test_cuda_growth_is_limited_to_expandable_nvidia_cohorts(monkeypatch, vendor, cohort, enabled):
    """ROCm also reports a CUDA device through torch."""
    from contextlib import nullcontext
    from optimization.gpu import residency, runtime

    monkeypatch.setattr(runtime, "gpu_device", lambda: "cuda")
    monkeypatch.setattr(runtime, "gpu_vendor", lambda: vendor)
    monkeypatch.setattr(residency, "cuda_residency_scope", lambda **kwargs: nullcontext())
    budget = residency.CudaInputMemoryBudget(1, 1, 3, True)
    with NativeBacktestService(
        tuning_mode="max", input_memory_budget=budget, max_cohort_width=cohort,
    ) as service:
        with service._worker_scope():
            assert service._batch_tuner.cuda_max_growth is enabled


def test_rocm_owner_clamps_provisional_service_capacity(monkeypatch):
    from optimization.gpu import residency, runtime

    monkeypatch.setattr(runtime, 'gpu_device', lambda: 'cuda')
    monkeypatch.setattr(runtime, 'gpu_vendor', lambda: 'amd')
    @contextmanager
    def scope(**kwargs):
        yield None
    monkeypatch.setattr(residency, 'cuda_residency_scope', scope)
    budget = residency.CudaInputMemoryBudget(1, 1, 3, True)
    with NativeBacktestService(tuning_mode='max', input_memory_budget=budget) as service:
        with service._worker_scope():
            assert service._batch_size == service._executor.batch_size == 2048
            assert service._batch_tuner.initial == 512


@pytest.mark.parametrize("mode,device,vendor,cohort,expected", [
    ("off", "cuda", "nvidia", None, 64),
    ("conservative", "cuda", "nvidia", None, 64),
    ("max", "cuda", "nvidia", None, 256),
    ("max", "cuda", "amd", None, 512),
    ("max", "cuda", "amd", 1024, 1024),
    ("off", "mps", "apple", None, 64),
    ("conservative", "mps", "apple", None, 1024),
    ("max", "mps", "apple", None, 3072),
])
def test_cold_start_candidate_width_by_mode(monkeypatch, mode, device, vendor, cohort, expected):
    from optimization.gpu import runtime
    from optimization.gpu.native import cold_start_candidate_width
    monkeypatch.setattr(runtime, "gpu_vendor", lambda: vendor)
    assert cold_start_candidate_width(mode, device, cohort_width=cohort) == expected
