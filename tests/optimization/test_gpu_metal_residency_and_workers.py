"""Metal resident input budgets, upload windows and worker admission."""

import subprocess
from types import SimpleNamespace
import weakref

import numpy as np
import psutil
import pytest

from optimization import host_capacity, native_planner_capacity as capacity
from optimization.gpu import residency


GIB = 2**30
MIB = 2**20


@pytest.mark.parametrize(
    "total,available,recommended,driver,max_device,max_host",
    [
        (16 * GIB, 15 * GIB, 12 * GIB, GIB, int(11 * GIB * 0.70),
         11 * GIB - (12 * GIB) // 10 - 576 * MIB),
        (16 * GIB, 5 * GIB, 12 * GIB, GIB, 5 * GIB - (16 * GIB) // 10,
         5 * GIB - (16 * GIB) // 10 - 576 * MIB),
        (8 * GIB, 6 * GIB, 5 * GIB, 3 * GIB, int(2 * GIB * 0.70), 960 * MIB),
        (8 * GIB, 6 * GIB, 5 * GIB, 4 * GIB, GIB // 2, 0),
        (8 * GIB, GIB, 5 * GIB, GIB, 0, 0),
        (8 * GIB, 6 * GIB, GIB, 900 * MIB, 0, 0),
    ],
)
def test_metal_input_budgets_keep_mode_specific_headroom(
    monkeypatch, total, available, recommended, driver, max_device, max_host,
):
    torch = SimpleNamespace(mps=SimpleNamespace(
        recommended_max_memory=lambda: recommended, driver_allocated_memory=lambda: driver,
    ))
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=total, available=available))

    conservative = residency.capture_mps_input_memory_budget(torch)
    assert conservative == residency.MpsInputMemoryBudget(
        int((recommended - driver) * 0.45), min(int(available * 0.70), available - GIB),
    )
    assert residency.capture_mps_input_memory_budget(torch, max_throughput=True) == (
        residency.MpsInputMemoryBudget(max_device, max_host, max_throughput=True)
    )


@pytest.mark.parametrize(
    "total_gib,recommended,available_mib,candles,coins,streamed",
    [
        (8, 533 * GIB // 100, 1500, 43_200, 5, True),
        (16, 118 * GIB // 10, 2150, 43_200, 5, True),
        (8, 533 * GIB // 100, 1900, 525_600, 20, False),
    ],
)
def test_metal_max_admits_inputs_at_low_availability(
    monkeypatch, total_gib, recommended, available_mib, candles, coins, streamed,
):
    torch = SimpleNamespace(mps=SimpleNamespace(
        recommended_max_memory=lambda: recommended, driver_allocated_memory=lambda: 0,
    ))
    memory = SimpleNamespace(total=total_gib * GIB, available=available_mib * MIB)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: memory)

    budget = residency.capture_mps_input_memory_budget(torch, max_throughput=True)
    if streamed:
        assert residency.prefer_streamed_ticks(candles, coins, budget, interval_ms=60_000)
    resident_bytes = residency.multicoin_resident_bytes(
        candles, coins, device="mps", stream_tick_inputs=streamed, compact_hourly_ranges=streamed,
    )
    residency.check_mps_invariant_memory(
        torch, resident_bytes, input_memory_budget=budget, require_free=False,
    )
    residency.check_mps_invariant_memory(torch, resident_bytes, input_memory_budget=budget)


@pytest.mark.parametrize("candles,streamed", [(2_800_000, True), (2_500_000, False)])
@pytest.mark.parametrize("activation_available", [746 * GIB // 100, 745 * GIB // 100])
def test_metal_max_selected_input_transport_fits_activation(
    monkeypatch, candles, streamed, activation_available,
):
    torch = SimpleNamespace(mps=SimpleNamespace(
        recommended_max_memory=lambda: 118 * GIB // 10, driver_allocated_memory=lambda: 0,
    ))
    memory = SimpleNamespace(total=16 * GIB, available=746 * GIB // 100)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: memory)

    budget = residency.capture_mps_input_memory_budget(torch, max_throughput=True)
    coin_count = 40
    stream_ticks = residency.prefer_streamed_ticks(candles, coin_count, budget, interval_ms=60_000)
    assert stream_ticks is streamed
    resident_bytes = residency.multicoin_resident_bytes(
        candles, coin_count, device="mps", stream_tick_inputs=stream_ticks, compact_hourly_ranges=stream_ticks,
    )
    memory.available = activation_available
    residency.check_mps_invariant_memory(torch, resident_bytes, input_memory_budget=budget)


@pytest.mark.parametrize("output,expected", [(b"4\n", 4), (b"0\n", 8), (b"bad", 8), (None, 8)])
def test_apple_performance_core_probe_is_cached_with_fallback(monkeypatch, output, expected):
    queries = []

    def query(command, *, stderr, timeout):
        queries.append(command[-1])
        assert stderr == subprocess.DEVNULL
        assert timeout > 0
        if output is None:
            raise subprocess.CalledProcessError(1, command)
        return output

    monkeypatch.setattr(host_capacity.sys, "platform", "darwin")
    monkeypatch.setattr(host_capacity.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(host_capacity.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(host_capacity.subprocess, "check_output", query)
    host_capacity.performance_core_count.cache_clear()
    try:
        assert host_capacity.performance_core_count() == expected
        assert host_capacity.performance_core_count() == expected
        assert queries == ["hw.perflevel0.physicalcpu"]
    finally:
        host_capacity.performance_core_count.cache_clear()


@pytest.mark.parametrize("cpus,performance_cores,expected", [(8, 4, 4), (8, 8, 6), (12, 8, 6), (5, 6, 2)])
def test_metal_admission_caps_new_and_idle_pools(monkeypatch, cpus, performance_cores, expected):
    planner = SimpleNamespace(bindings=())
    monkeypatch.setattr(capacity, "_host_capacity", lambda: (cpus, 12 * GIB))
    monkeypatch.setattr(capacity, "performance_core_count", lambda: performance_cores)
    monkeypatch.setattr(capacity, "mps_system_headroom_bytes", lambda **_: 10 * GIB)

    assert capacity.mps_plan_worker_count(planner, admission_slots=4096, available_rows=4096) == expected
    assert capacity.mps_plan_pool_fits(parent_bytes=GIB, workers=expected)
    assert not capacity.mps_plan_pool_fits(parent_bytes=GIB, workers=min(performance_cores, cpus - 2) + 1)


def test_metal_parent_market_metadata_is_charged_once():
    dataset = SimpleNamespace(
        time_range=(0, 1), coin_indices=(0,), hlcvs=SimpleNamespace(shape=(1, 1, 4), dtype="float64"),
        config_json="{}", markets_json=" " * (MIB // 2),
    )
    planner = SimpleNamespace(bindings=(SimpleNamespace(dataset=dataset),))
    parent_small, _ = capacity.mps_plan_preparation_memory(planner, 32)
    parent_large, worker_large = capacity.mps_plan_preparation_memory(planner, 4096)
    assert parent_large - parent_small == (4096 - 32) * 256 * 1024

    old_size = len(dataset.markets_json)
    dataset.markets_json += " " * MIB
    parent, worker = capacity.mps_plan_preparation_memory(planner, 4096)
    assert parent - parent_large == len(dataset.markets_json) - old_size
    assert worker > worker_large


def test_automatic_metal_window_can_shrink_to_keep_workers(monkeypatch):
    planner = SimpleNamespace(bindings=())
    parent, worker = capacity.mps_plan_preparation_memory(planner, 3072)
    available = parent + 4 * worker
    monkeypatch.setattr(capacity, "_host_capacity", lambda: (8, 8 * GIB))
    monkeypatch.setattr(capacity, "performance_core_count", lambda: 4)
    monkeypatch.setattr(capacity, "mps_system_headroom_bytes", lambda **_: available)

    assert capacity.mps_plan_worker_count(planner, admission_slots=4096, available_rows=4096) == 2
    assert capacity.mps_plan_parallel_window(planner, 4096) == 4096
    assert capacity.mps_plan_worker_count(planner, admission_slots=3072, available_rows=3072) == 4
    available = parent + 2 * worker
    assert capacity.mps_plan_worker_count(planner, admission_slots=4096, available_rows=4096) == 0
    small_window = capacity.mps_plan_parallel_window(planner, 4096)
    assert small_window == 3072
    assert capacity.mps_plan_worker_count(planner, admission_slots=small_window, available_rows=small_window) == 2
    available = GIB
    assert capacity.mps_plan_parallel_window(planner, 4096) is None


@pytest.mark.parametrize(
    "headroom_mib,expected_window",
    [(2200, 1536), (2300, 2304), (2450, 3072), (2800, 3072), (3050, 3072), (3100, 3072), (3700, 3072)],
)
def test_automatic_metal_window_is_monotonic_with_headroom(monkeypatch, headroom_mib, expected_window):
    planner = SimpleNamespace(bindings=())
    monkeypatch.setattr(capacity, "_host_capacity", lambda: (10, 8 * GIB))
    monkeypatch.setattr(capacity, "performance_core_count", lambda: 8)
    monkeypatch.setattr(capacity, "mps_system_headroom_bytes", lambda **_: headroom_mib * MIB)

    assert capacity.mps_plan_parallel_window(planner, 3072) == expected_window


def test_metal_automatic_window_bounds_bootstrap_and_worker_admission(monkeypatch, tmp_path):
    from optimization.gpu import native
    from optimization.native_checkpoint import load_checkpoint
    from test_native_backend import FakeService, execute, guard_cpu, inputs, managed_arrays

    class WorkerSelectionReached(Exception):
        pass

    def plan_window(planner, maximum):
        assert planner.bindings and maximum == 64
        return 48

    def service(**kwargs):
        assert kwargs["max_cohort_width"] == 48
        window, serial_seconds = kwargs["host_preparation"]
        assert window == 48 and serial_seconds > 0
        return FakeService(**{**kwargs, "batch_size": 48})

    def observe_admission(_planner, *, admission_slots, available_rows):
        assert admission_slots == available_rows == 48
        raise WorkerSelectionReached

    guard_cpu(monkeypatch)
    monkeypatch.setattr(native, "max_candidate_widths", lambda _device: (64, 96))
    monkeypatch.setattr(native, "NativeBacktestService", service)
    monkeypatch.setattr(capacity, "mps_plan_parallel_window", plan_window)
    monkeypatch.setattr(capacity, "mps_plan_worker_count", observe_admission)
    with managed_arrays() as arrays:
        base = inputs(arrays)
        base.config["optimize"]["iters"] = 64
        base.config["optimize"]["gpu"].update(tuning_mode="max", batch_size=None)
        monkeypatch.setattr("optimization.gpu.runtime.gpu_device", lambda: "mps")
        checkpoint = tmp_path / "metal-max.pkl"
        recorder = SimpleNamespace(record=lambda _: pytest.fail("stopped before evaluation"))
        with pytest.raises(WorkerSelectionReached):
            execute(base, recorder, checkpoint)
        state = load_checkpoint(checkpoint, base.config)
        assert len(state["population"]) == state["max_search_allocated"] == 48


@pytest.mark.parametrize("headroom_mib,guarded", [(2450, True), (2800, False)])
def test_metal_startup_window_guards_growth_when_ceiling_cannot_keep_workers(
    monkeypatch, tmp_path, headroom_mib, guarded,
):
    from optimization.gpu import native
    from test_native_backend import execute, guard_cpu, inputs, managed_arrays

    class ServiceOptionsChecked(Exception):
        pass

    def service(**kwargs):
        assert kwargs["max_cohort_width"] == 3072
        assert kwargs["max_pending"] == 4096
        if guarded:
            window, serial_seconds = kwargs["host_preparation"]
            assert window == 3072 and serial_seconds > 0
        else:
            assert "host_preparation" not in kwargs
        raise ServiceOptionsChecked

    guard_cpu(monkeypatch)
    monkeypatch.setattr("optimization.gpu.runtime.gpu_device", lambda: "mps")
    monkeypatch.setattr(native, "NativeBacktestService", service)
    monkeypatch.setattr(capacity, "_host_capacity", lambda: (10, 8 * GIB))
    monkeypatch.setattr(capacity, "performance_core_count", lambda: 8)
    monkeypatch.setattr(capacity, "mps_system_headroom_bytes", lambda **_: headroom_mib * MIB)
    with managed_arrays() as arrays:
        base = inputs(arrays)
        base.config["optimize"]["gpu"].update(tuning_mode="max", batch_size=None)
        recorder = SimpleNamespace(record=lambda _: pytest.fail("stopped before evaluation"))
        with pytest.raises(ServiceOptionsChecked):
            execute(base, recorder, tmp_path / "metal-max.pkl")


def test_metal_upload_drains_each_window_before_advising_consumed_pages(tmp_path, monkeypatch):
    values = np.arange(581, dtype=np.int8)
    path = tmp_path / "input.npy"
    np.save(path, values, allow_pickle=False)
    monkeypatch.setattr(residency, "PREPARATION_CHUNK_BYTES", 32)
    monkeypatch.setattr(residency, "MPS_UPLOAD_WINDOW_BYTES", 256)
    pending = []
    events = []

    class Destination(np.ndarray):
        def copy_(self, source, *, non_blocking):
            assert non_blocking
            assert source.nbytes <= 32
            pending.append((self, weakref.ref(source)))

    def synchronize():
        events.append(("sync", sum(destination.nbytes for destination, _ in pending)))
        for destination, source in pending:
            assert source() is not None
            np.copyto(destination, source())
        pending.clear()

    def discard(_array, completed, discarded):
        assert not pending
        events.append(("discard", completed - discarded))
        return completed

    torch = SimpleNamespace(
        from_numpy=lambda array: array,
        empty=lambda shape, dtype, device: np.empty(shape, dtype=dtype).view(Destination),
        mps=SimpleNamespace(synchronize=synchronize),
    )
    monkeypatch.setattr(residency, "_discard_completed_upload_pages", discard)

    actual = residency.MetalSuiteResidency()._upload_file(torch, path)
    np.testing.assert_array_equal(actual, values)
    assert events == [
        ("sync", 256), ("discard", 256),
        ("sync", 256), ("discard", 256),
        ("sync", 69), ("discard", 69),
    ]
