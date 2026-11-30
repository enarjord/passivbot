"""Bound CPU candidate preparation using device-specific host headroom."""

from math import prod

import numpy as np

from optimization.host_capacity import host_capacity as _host_capacity
from optimization.host_capacity import performance_core_count
from optimization.gpu.residency import mps_system_headroom_bytes, multicoin_invariant_bytes


_MIB = 2**20
# Leave CPU time for the optimizer and the CUDA owner. Only consider worker
# counts exercised in throughput qualification.
_CPU_RESERVE = 2
_WORKER_COUNTS = (12, 8, 4)
# Extra CPU workers must not shrink the previously qualified CUDA window.
_WINDOW_WORKER_TARGET = 8
# Metal tests these cohort sizes against shared host headroom before spawning.
_MPS_WORKER_COUNTS = (6, 4, 2)
_MINIMUM_CANDIDATES_PER_WORKER = 16


def minimum_parallel_window(device):
    counts = _WORKER_COUNTS if device == "cuda" else _MPS_WORKER_COUNTS
    return min(counts) * _MINIMUM_CANDIDATES_PER_WORKER


def _plan_preparation_memory(planner, admission_slots, *, device):
    # Input packing is owned by one replay worker. Use the largest input span,
    # including its source pages and full packed view, across registered datasets.
    packing = 0
    config_metadata = 0
    market_metadata = 0
    for binding in planner.bindings:
        dataset = binding.dataset
        rows = dataset.time_range[1] - dataset.time_range[0]
        coins = len(dataset.coin_indices)
        source = rows * prod(dataset.hlcvs.shape[1:]) * np.dtype(dataset.hlcvs.dtype).itemsize
        packed = multicoin_invariant_bytes(rows, coins, device=device)
        packing = max(packing, source + packed)
        config_metadata += len(dataset.config_json)
        market_metadata += len(dataset.markets_json)
    # Account for parent request/config/result objects and each worker's
    # overlapping wire representations. Candidate requests carry scalar
    # parameters. The registered market snapshots are shared on the parent.
    dataset_metadata = config_metadata + market_metadata
    candidate_bytes = max(256 * 1024, config_metadata * 2)
    parent_bytes = packing + dataset_metadata + admission_slots * candidate_bytes + 1024 * _MIB
    worker_plan_bytes = max(256 * 1024, dataset_metadata * 2)
    worker_bytes = 320 * _MIB + dataset_metadata * 8 + worker_plan_bytes * 4
    return parent_bytes, worker_bytes


def cuda_plan_preparation_memory(planner, admission_slots):
    return _plan_preparation_memory(planner, admission_slots, device="cuda")


def mps_plan_preparation_memory(planner, admission_slots):
    return _plan_preparation_memory(planner, admission_slots, device="mps")


def _worker_count(planner, admission_slots, available_rows, capacity):
    if capacity is None:
        return 0
    cpus, available = capacity
    parent_bytes, worker_bytes = cuda_plan_preparation_memory(planner, admission_slots)
    memory_workers = max(0, available - parent_bytes) // worker_bytes
    cpu_workers = max(0, cpus - _CPU_RESERVE)
    demand_workers = available_rows // _MINIMUM_CANDIDATES_PER_WORKER
    feasible = min(memory_workers, cpu_workers, demand_workers)
    return next((workers for workers in _WORKER_COUNTS if workers <= feasible), 0)


def cuda_plan_worker_count(planner, *, admission_slots, available_rows):
    """Admit a measured worker count within current host and scheduler headroom."""
    if available_rows < minimum_parallel_window("cuda"):
        return 0
    return _worker_count(planner, admission_slots, available_rows, _host_capacity())


def cuda_plan_parallel_window(planner, maximum):
    """Keep the qualified window before adding extra preparation workers."""
    capacity = _host_capacity()
    if capacity is None:
        return None
    upper, selected, largest_pool = maximum, None, 0
    while upper >= minimum_parallel_window("cuda"):
        for window in (upper, upper * 3 // 4):
            workers = _worker_count(planner, window, window, capacity)
            if workers > largest_pool:
                selected, largest_pool = window, workers
                if workers >= _WINDOW_WORKER_TARGET:
                    return selected
        upper //= 2
    return selected


def cuda_plan_pool_fits(*, parent_bytes, workers):
    """Check an existing idle pool before submitting work for the next cohort."""
    capacity = _host_capacity()
    if capacity is None:
        return False
    cpus, available = capacity
    # Available memory already excludes resident worker pages. Reserve the
    # remaining parent/replay budget without charging those pages a second time.
    return workers <= cpus - _CPU_RESERVE and available >= parent_bytes


def _mps_preparation_capacity():
    capacity = _host_capacity()
    if capacity is None:
        return 0, 0
    cpus, _ = capacity
    # Ordered plan consumption makes a slower worker delay results behind it.
    cpu_workers = min(performance_core_count(), cpus - _CPU_RESERVE)
    available = mps_system_headroom_bytes(require_system_telemetry=False)
    return cpu_workers, available


def _mps_worker_count(planner, admission_slots, available_rows, capacity):
    cpu_workers, available = capacity
    demand_workers = available_rows // _MINIMUM_CANDIDATES_PER_WORKER
    feasible = min(cpu_workers, demand_workers)
    if feasible < _MPS_WORKER_COUNTS[-1] or available <= 0:
        return 0
    parent_bytes, worker_bytes = mps_plan_preparation_memory(planner, admission_slots)
    memory_workers = max(0, available - parent_bytes) // worker_bytes
    feasible = min(feasible, memory_workers)
    return next((workers for workers in _MPS_WORKER_COUNTS if workers <= feasible), 0)


def mps_plan_worker_count(planner, *, admission_slots, available_rows):
    """Admit Metal's measured batch preparers against shared host headroom."""
    if available_rows < minimum_parallel_window("mps"):
        return 0
    return _mps_worker_count(planner, admission_slots, available_rows, _mps_preparation_capacity())


def mps_plan_parallel_window(planner, maximum):
    """Prefer the widest tested window for the largest feasible Metal pool."""
    minimum = minimum_parallel_window("mps")
    capacity = _mps_preparation_capacity()
    cpu_workers, _ = capacity
    target = next((workers for workers in _MPS_WORKER_COUNTS if workers <= cpu_workers), 0)
    if not target:
        return None
    upper, selected, largest_pool = maximum, None, 0
    while upper >= minimum:
        for window in (upper, max(minimum, upper * 3 // 4)):
            workers = _mps_worker_count(planner, window, window, capacity)
            if workers > largest_pool:
                selected, largest_pool = window, workers
                if workers >= target:
                    return selected
        upper //= 2
    return selected


def mps_plan_pool_fits(*, parent_bytes, workers):
    cpu_workers, available = _mps_preparation_capacity()
    return workers <= cpu_workers and available >= parent_bytes
