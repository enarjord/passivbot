"""Focused unit tests for GPU executor bounded dataset locality, coalescing, and snapshot isolation."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from queue import Queue
from threading import Event
import time
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from optimization.gpu.coalescing import BatchCoalescer
from optimization.gpu.executor import (
    BacktestRequest,
    GpuBacktestService,
    ReplayResult,
    _snapshot_dict,
    _snapshot_metadata,
)


class _RecordingReplay:
    def __init__(self, name: str, log: list, *, mutate_inputs: bool = False):
        self.name = name
        self.log = log
        self.mutate_inputs = mutate_inputs

    def evaluate(self, candidates):
        values = [item["value"] for item in candidates]
        self.log.append((self.name, values))
        if self.mutate_inputs:
            for item in candidates:
                item["value"] = -1
        return [ReplayResult({"gain_multiplier": float(value)}, False) for value in values]


class _GatedReplay:
    def __init__(self, name: str, log: list):
        self.name = name
        self.log = log
        self.started = Event()
        self.release = Event()

    def evaluate(self, candidates):
        values = [item["value"] for item in candidates]
        self.log.append((self.name, values))
        self.started.set()
        if not self.release.wait(5):
            raise TimeoutError("test replay was not released")
        return [ReplayResult({"gain_multiplier": float(value)}, False) for value in values]


def _req(index: int, dataset: str = "a", **params):
    return BacktestRequest(f"{dataset}:{index}", dataset, {"value": index, **params})


def _switches(calls: list[tuple[str, list[int]]]) -> int:
    return sum(1 for left, right in zip(calls, calls[1:]) if left[0] != right[0])


def test_bounded_locality_reduces_residency_switches_for_candidate_major_suites():
    """Candidate-major multi-scenario admission drains each active dataset before switching."""
    calls: list[tuple[str, list[int]]] = []
    service = GpuBacktestService(batch_size=2, max_pending=64, max_batch_delay=0)
    for name in ("a", "b", "c"):
        service.register_dataset(name, _RecordingReplay(name, calls))
    try:
        with service._condition:
            futures = [
                service.submit(_req(cand, dataset))
                for cand in range(6)
                for dataset in ("a", "b", "c")
            ]
        results = [future.result(timeout=3) for future in futures]
    finally:
        service.close()

    assert len(results) == 18
    # 3 datasets * 3 batches each = 9 batches; bounded locality needs only 2 switches
    # instead of 8 switches under strict FIFO.
    assert _switches(calls) == 2
    assert calls == [
        ("a", [0, 1]),
        ("a", [2, 3]),
        ("a", [4, 5]),
        ("b", [0, 1]),
        ("b", [2, 3]),
        ("b", [4, 5]),
        ("c", [0, 1]),
        ("c", [2, 3]),
        ("c", [4, 5]),
    ]


def test_bounded_locality_enforces_fairness_cap_without_starving_other_datasets():
    """Continuous active-dataset backlog switches to the oldest waiting dataset at the cap."""
    calls: list[tuple[str, list[int]]] = []
    service = GpuBacktestService(
        batch_size=2,
        max_pending=64,
        max_batch_delay=0,
        max_consecutive_dataset_batches=2,
    )
    for name in ("a", "b"):
        service.register_dataset(name, _RecordingReplay(name, calls))
    try:
        with service._condition:
            # Queue 10 items of "a" (5 batches) interleaved with 2 items of "b" (1 batch) near head.
            futures = [
                service.submit(_req(0, "a")),
                service.submit(_req(0, "b")),
                service.submit(_req(1, "a")),
                service.submit(_req(1, "b")),
                *(service.submit(_req(i, "a")) for i in range(2, 10)),
            ]
        results = [future.result(timeout=3) for future in futures]
    finally:
        service.close()

    assert len(results) == 12
    # After 2 consecutive batches of "a" while "b" waits, "b" MUST run before "a" resumes.
    assert calls == [
        ("a", [0, 1]),
        ("a", [2, 3]),
        ("b", [0, 1]),
        ("a", [4, 5]),
        ("a", [6, 7]),
        ("a", [8, 9]),
    ]


def test_solo_dataset_batches_do_not_exhaust_fairness_cap_before_another_dataset_arrives():
    """Running solo batches before a second dataset arrives still preserves locality on arrival."""
    calls: list[tuple[str, list[int]]] = []
    gated_a = _GatedReplay("a", calls)
    replay_b = _RecordingReplay("b", calls)
    service = GpuBacktestService(
        batch_size=2,
        max_pending=64,
        max_batch_delay=0,
        max_consecutive_dataset_batches=3,
    )
    service.register_dataset("a", gated_a)
    service.register_dataset("b", replay_b)
    try:
        # Run 4 solo batches of "a" (more than the fairness cap of 3) with no other dataset queued.
        gated_a.release.set()
        for batch_idx in range(4):
            f0 = service.submit(_req(batch_idx * 2, "a"))
            f1 = service.submit(_req(batch_idx * 2 + 1, "a"))
            f0.result(timeout=3)
            f1.result(timeout=3)
        calls.clear()

        # Now enqueue "b" at queue[0] followed by 2 full batches of "a".
        gated_a.release.clear()
        gated_a.started.clear()
        with service._condition:
            futures = [
                service.submit(_req(100, "b")),
                service.submit(_req(101, "a")),
                service.submit(_req(102, "a")),
                service.submit(_req(103, "a")),
                service.submit(_req(104, "a")),
            ]
        assert gated_a.started.wait(3)
        gated_a.release.set()
        for future in futures:
            future.result(timeout=3)
    finally:
        gated_a.release.set()
        service.close()

    # "a" drained both queued batches (2 < 3) before switching to "b".
    assert calls == [("a", [101, 102]), ("a", [103, 104]), ("b", [100])]


@pytest.mark.parametrize("bad_cap", [0, -1, True, 1.5])
def test_invalid_max_consecutive_dataset_batches_rejected(bad_cap):
    with pytest.raises(ValueError, match="max_consecutive_dataset_batches"):
        GpuBacktestService(max_consecutive_dataset_batches=bad_cap)


def test_locality_keeps_per_dataset_batch_policy_and_coalescer_accounting_accurate():
    """Reordering across datasets preserves per-dataset backlog and coalescing observations."""
    observed: list[tuple[str, int, int]] = []

    class RecordingPolicy:
        def width(self, dataset_id, ceiling):
            return 2 if dataset_id == "a" else 3

        def observe(self, dataset_id, count, seconds, *, backlog, closing):
            assert seconds > 0
            observed.append((dataset_id, count, backlog))

    calls: list[tuple[str, list[int]]] = []
    service = GpuBacktestService(
        batch_size=4,
        max_pending=32,
        max_batch_delay=None,
        batch_policy=RecordingPolicy(),
    )
    for name in ("a", "b"):
        service.register_dataset(name, _RecordingReplay(name, calls))
    try:
        with service._condition:
            futures = [
                service.submit(_req(0, "a")),
                service.submit(_req(0, "b")),
                service.submit(_req(1, "a")),
                service.submit(_req(1, "b")),
                service.submit(_req(2, "a")),
                service.submit(_req(2, "b")),
                service.submit(_req(3, "a")),
            ]
        for future in futures:
            future.result(timeout=3)
    finally:
        service.close()

    assert observed == [("a", 2, 2), ("a", 2, 0), ("b", 3, 0)]
    assert service._coalescing._streams["a"].seen_counts == {2}
    assert service._coalescing._streams["b"].seen_counts == {3}


@pytest.mark.parametrize("ready_before_selection", [True, False])
def test_full_dataset_does_not_wait_behind_partial_resident_batch(
    monkeypatch, ready_before_selection
):
    import optimization.gpu.executor as executor_module

    clock = [100.0]
    monkeypatch.setattr(
        executor_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter),
    )
    calls = []
    a_waiting = Event()
    service = GpuBacktestService(
        batch_size=2, max_pending=16, max_batch_delay=0.5, diagnostics=True
    )
    for name in ("a", "b", "c"):
        service.register_dataset(name, _RecordingReplay(name, calls))

    original_wait = service._condition.wait

    def observe_wait(timeout=None):
        if timeout is not None:
            a_waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(service._condition, "wait", observe_wait)
    try:
        with service._condition:
            first_a = [service.submit(_req(i, "a")) for i in range(2)]
        for future in first_a:
            future.result(timeout=2)

        if ready_before_selection:
            with service._condition:
                first_b = service.submit(_req(0, "b"))
                # C fills first, but B holds the oldest ready request.
                full_c = [service.submit(_req(i, "c")) for i in range(2)]
                full_b = [first_b, service.submit(_req(1, "b"))]
                partial_a = service.submit(_req(2, "a"))
        else:
            partial_a = service.submit(_req(2, "a"))
            assert a_waiting.wait(2)
            with service._condition:
                clock[0] += 0.1
                full_b = [service.submit(_req(i, "b")) for i in range(2)]

        # B finishes while the clock is still short of A's accumulation deadline.
        assert [future.result(timeout=2).request_id for future in full_b] == ["b:0", "b:1"]
        expected = [("a", [0, 1]), ("b", [0, 1])]
        if ready_before_selection:
            for future in full_c:
                future.result(timeout=2)
            expected.append(("c", [0, 1]))
        else:
            assert service.diagnostics_snapshot()["accumulation_seconds"] == pytest.approx(0.1)
        assert not partial_a.done()
        assert calls == expected
    finally:
        service.close(cancel_pending=True)


@pytest.mark.parametrize("cap", [1, None], ids=["one", "default-eight"])
def test_oldest_dataset_dispatches_within_bypass_cap_across_switches(monkeypatch, cap):
    import optimization.gpu.executor as executor_module

    clock = [100.0]
    monkeypatch.setattr(
        executor_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter),
    )
    options = {} if cap is None else {"max_consecutive_dataset_batches": cap}
    service = GpuBacktestService(batch_size=2, max_batch_delay=0.5, **options)
    limit = 8 if cap is None else cap
    calls = []
    next_row = 3

    def submit(dataset):
        nonlocal next_row
        service.submit(_req(next_row, dataset))
        next_row += 1

    def other(dataset):
        return "d" if dataset == "b" else "b"

    class ReplenishingReplay(_RecordingReplay):
        def evaluate(self, candidates):
            results = super().evaluate(candidates)
            bypasses = len(calls) - 1
            if 1 <= bypasses <= limit:
                # Leave the resident dataset partial. At the cap, the other
                # dataset is already full when the next selection begins.
                submit(self.name)
                if bypasses == limit:
                    submit(other(self.name))
            return results

    for name in ("b", "d"):
        service.register_dataset(name, ReplenishingReplay(name, calls))
    service.register_dataset("c", _RecordingReplay("c", calls))

    original_wait = service._condition.wait
    original_select = service._select_dataset
    selections = 0

    def select():
        nonlocal selections
        selections += 1
        assert selections <= 2 * limit + 6, "dataset reselection spun without dispatching"
        return original_select()

    def wait(timeout=None):
        if timeout is None:
            return original_wait()
        if len(calls) <= limit:
            # Fill the rival while the resident is waiting on its second row.
            submit(other(calls[-1][0]))
        else:
            clock[0] += timeout
        return True

    monkeypatch.setattr(service, "_select_dataset", select)
    monkeypatch.setattr(service._condition, "wait", wait)
    try:
        with service._condition:
            service.submit(_req(0, "b"))
            service.submit(_req(1, "b"))
            oldest = service.submit(_req(0, "c"))
            service.submit(_req(2, "b"))
            service.submit(_req(0, "d"))
            if cap == 1:
                # The consecutive cap already applies to B. D must be ready
                # at selection time to bypass C.
                service.submit(_req(1, "d"))
        assert oldest.result(timeout=2).request_id == "c:0"
        assert [dataset for dataset, _ in calls[:limit + 2]] == [
            "b", *("d" if i % 2 == 0 else "b" for i in range(limit)), "c"
        ]
    finally:
        service.close(cancel_pending=True)


def test_locality_cancellation_of_active_dataset_switches_cleanly_to_waiting_dataset(monkeypatch):
    """Cancelling all remaining rows of the active dataset immediately dispatches the waiting dataset."""
    calls: list[tuple[str, list[int]]] = []
    service = GpuBacktestService(batch_size=2, max_pending=16, max_batch_delay=30)
    for name in ("a", "b"):
        service.register_dataset(name, _RecordingReplay(name, calls))
    waiting = Event()
    original_wait = service._condition.wait

    def observe_wait(timeout=None):
        if timeout is not None:
            waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(service._condition, "wait", observe_wait)
    try:
        # Run one full batch of "a" so "a" is the active dataset.
        first_pair = [service.submit(_req(0, "a")), service.submit(_req(1, "a"))]
        for future in first_pair:
            future.result(timeout=3)

        # Submit a partial "a" (enters accumulation wait) and a full waiting "b" behind it.
        waiting.clear()
        cancelled_a = service.submit(_req(2, "a"))
        assert waiting.wait(3)
        b_futures = [service.submit(_req(10, "b")), service.submit(_req(11, "b"))]
        assert cancelled_a.cancel()
        assert [future.result(timeout=3).request_id for future in b_futures] == ["b:10", "b:11"]
    finally:
        service.close(cancel_pending=True)

    assert cancelled_a.cancelled()
    assert calls == [("a", [0, 1]), ("b", [10, 11])]


def test_locality_error_propagation_fails_active_and_waiting_datasets():
    """Replay failures under locality still poison the service and fail all queued datasets."""
    failure = RuntimeError("device fault")
    started, release = Event(), Event()

    class FailingReplay:
        def evaluate(self, candidates):
            started.set()
            assert release.wait(5)
            raise failure

    service = GpuBacktestService(batch_size=2, max_pending=16, max_batch_delay=0)
    service.register_dataset("a", FailingReplay())
    service.register_dataset("b", _RecordingReplay("b", []))
    try:
        a_running = service.submit(_req(0, "a"))
        assert started.wait(3)
        b_queued = service.submit(_req(1, "b"))
        a_queued = service.submit(_req(2, "a"))
        release.set()
        assert a_running.exception(timeout=3) is failure
        assert b_queued.exception(timeout=3) is failure
        assert a_queued.exception(timeout=3) is failure
    finally:
        release.set()
        service.close()


def test_coalescer_retains_inter_burst_gaps_across_dense_intra_burst_submissions():
    """Dense bursts (>32 items) must not evict real inter-burst preparation gaps."""
    policy = BatchCoalescer()
    now = 10.0
    policy.arrived("a", now, active=False)
    for _ in range(3):
        # 64 tight intra-burst submits (~50 us each) overwrite the 32-slot gaps deque.
        for _ in range(64):
            now += 0.00005
            policy.arrived("a", now, active=True)
        # 40 ms inter-burst pause (e.g. CPU preparation chunk or GC).
        now += 0.040
        policy.arrived("a", now, active=True)
    # 64 more tight submits so stream.gaps holds only 50 us values.
    for _ in range(64):
        now += 0.00005
        policy.arrived("a", now, active=True)
    policy.observe("a", 256, 1.5)

    # The retained pause yields an 80 ms idle tail, above the 50 ms jitter floor.
    assert policy.deadline("a", now) - now == pytest.approx(0.080)


def test_coalescer_cold_and_warm_active_streams_absorb_jitter_while_idle_flushes_fast():
    """Actively arriving streams survive brief jitter; single idle requests still flush in 5 ms."""
    # 1. Cold single-request caller flushes in 5 ms.
    cold_single = BatchCoalescer()
    cold_single.arrived("a", 10.0, active=False)
    assert cold_single.deadline("a", 10.0001) == pytest.approx(10.0051)

    # 2. Cold active stream extends past started + 5 ms as new arrivals stream in.
    cold_active = BatchCoalescer()
    cold_active.arrived("a", 10.0, active=False)
    started = 10.0001
    for step in range(1, 20):
        cold_active.arrived("a", 10.0 + step * 0.001, active=True)
    # At t=10.019 (well past started + 5 ms), deadline stays ahead of current arrivals.
    assert cold_active.deadline("a", started) == pytest.approx(10.019 + cold_active.cold_active_idle)
    # Still bounded by started + maximum_delay.
    for step in range(20, 600):
        cold_active.arrived("a", 10.0 + step * 0.001, active=True)
    assert cold_active.deadline("a", started) == pytest.approx(started + cold_active.maximum_delay)

    # 3. Warm tight-burst stream with slow replay (1.6 s) absorbs 15 ms jitter when actively fed,
    #    while a fresh single-request caller after going idle still flushes in 5 ms.
    warm_policy = BatchCoalescer()
    now = 100.0
    warm_policy.arrived("a", now, active=False)
    for _ in range(40):
        now += 0.00005
        warm_policy.arrived("a", now, active=True)
    warm_policy.observe("a", 1024, 1.6)

    # New cohort starts with 2 arrivals; then hits a 15 ms producer pause.
    now = 110.0
    warm_policy.arrived("a", now, active=False)
    started = 110.0001
    warm_policy.arrived("a", 110.0002, active=True)
    deadline_after_burst = warm_policy.deadline("a", started)
    assert deadline_after_burst >= 110.0002 + 0.05  # Survives 15 ms pause cleanly.

    # Single interactive request after stream is idle (active=False, only 1 arrival):
    warm_policy.arrived("a", 120.0, active=False)
    assert warm_policy.deadline("a", 120.0001) == pytest.approx(120.005)

    # Genuinely stalled buffered work (arrived 5 s ago while another replay ran) flushes at once.
    warm_policy.arrived("a", 120.001, active=True)
    assert warm_policy.deadline("a", 125.0) < 125.0


def test_coalescer_does_not_split_active_cohort_on_brief_producer_jitter(monkeypatch):
    """End-to-end executor test: a 15 ms jitter mid-cohort does not split a full warm batch."""
    import optimization.gpu.executor as executor_module

    clock = [100.0]
    monkeypatch.setattr(
        executor_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter),
    )
    calls: list[tuple[str, list[int]]] = []
    waits: Queue[float] = Queue()
    service = GpuBacktestService(batch_size=8, max_pending=32, max_batch_delay=None)
    service.register_dataset("a", _RecordingReplay("a", calls))

    # Train warm slow replay (1.6 s) with tight intra-burst arrival gaps (~50 us).
    policy = service._coalescing
    t = 90.0
    policy.arrived("a", t, active=False)
    for _ in range(40):
        t += 0.00005
        policy.arrived("a", t, active=True)
    policy.observe("a", 8, 1.6)

    real_deadline = policy.deadline

    def spy_deadline(dataset_id, started):
        result = real_deadline(dataset_id, started)
        waits.put(result)
        return result

    monkeypatch.setattr(policy, "deadline", spy_deadline)

    try:
        futures = [service.submit(_req(0, "a"))]
        waits.get(timeout=2)
        for idx in (1, 2, 3):
            clock[0] += 0.0001
            futures.append(service.submit(_req(idx, "a")))
            waits.get(timeout=2)
        # Simulate a 15 ms host jitter (GC / scheduling pause) mid-cohort.
        clock[0] += 0.015
        with service._condition:
            service._condition.notify_all()
        until = waits.get(timeout=2)
        assert until > clock[0]
        assert not calls  # Must NOT have fired a partial 4-candidate batch!
        for idx in (4, 5, 6, 7):
            clock[0] += 0.0001
            futures.append(service.submit(_req(idx, "a")))
        assert [future.result(timeout=2).request_id for future in futures] == [f"a:{i}" for i in range(8)]
    finally:
        service.close(cancel_pending=True)

    assert calls == [("a", list(range(8)))]


def test_coalescer_keeps_warm_unhinted_steady_producer_cohorts_full(monkeypatch):
    import optimization.gpu.executor as executor_module

    clock = [100.0]
    replay_clock = [0.0]
    monkeypatch.setattr(
        executor_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], perf_counter=lambda: replay_clock[0]),
    )
    calls = []

    class SteadyReplay(_RecordingReplay):
        def evaluate(self, candidates):
            replay_clock[0] += 1.0
            return super().evaluate(candidates)

    service = GpuBacktestService(batch_size=8, max_batch_delay=None)
    service.register_dataset("a", SteadyReplay("a", calls))
    arrivals = deque()
    futures = []
    cohort_submitted = Event()
    original_wait = service._condition.wait

    def submit_next():
        clock[0], index = arrivals.popleft()
        futures.append(service.submit(_req(index)))
        if not arrivals:
            cohort_submitted.set()

    def wait(timeout=None):
        if timeout is None and not arrivals:
            return original_wait()
        if timeout is None or (arrivals and arrivals[0][0] <= clock[0] + timeout):
            submit_next()
        else:
            clock[0] += timeout
        return True

    monkeypatch.setattr(service._condition, "wait", wait)
    try:
        with service._condition:
            # The first full batch is ready before the worker starts accumulating.
            arrivals.extend((100.0 + index * 0.05, index) for index in range(8))
            while arrivals:
                submit_next()
        futures[-1].result(timeout=2)
        for cohort in range(1, 4):
            cohort_submitted.clear()
            with service._condition:
                arrivals.extend(
                    (100.0 + cohort * 2 + index * 0.05, cohort * 8 + index)
                    for index in range(8)
                )
                submit_next()
            # Wait for the worker to finish the cohort before resuming the producer.
            assert cohort_submitted.wait(2)
            futures[-1].result(timeout=2)
    finally:
        service.close(cancel_pending=True)

    assert [len(rows) for _, rows in calls[1:]] == [8, 8, 8]


def test_coalescer_burst_gaps_age_out_after_pause_free_replays():
    """Old inter-burst pauses decay away once subsequent replays observe steady fast arrivals."""
    policy = BatchCoalescer()
    now = 1.0
    policy.arrived("a", now, active=False)
    for _ in range(3):
        now += 0.04
        policy.arrived("a", now, active=True)
    policy.observe("a", 4, 1.0)
    assert len(policy._streams["a"].burst_gaps) == 3

    for _ in range(3):
        now += 0.0001
        policy.arrived("a", now, active=True)
        policy.observe("a", 4, 1.0)
    assert len(policy._streams["a"].burst_gaps) == 0


def test_snapshot_helpers_isolate_all_mutable_shapes_and_custom_objects():
    """Fast snapshot helpers preserve full mutation isolation across scalars, containers, and custom types."""
    class CustomMapping(Mapping):
        def __init__(self, data):
            self._data = data

        def __getitem__(self, key):
            return self._data[key]

        def __iter__(self):
            return iter(self._data)

        def __len__(self):
            return len(self._data)

    class CustomValue:
        def __init__(self, x):
            self.x = x

        def __deepcopy__(self, memo):
            return CustomValue(self.x)

    # Flat scalar dict (fast copy path) and MappingProxyType.
    backing = {f"k{i}": float(i) for i in range(10)}
    proxy = MappingProxyType(backing)
    snap_flat = _snapshot_dict(backing)
    snap_proxy = _snapshot_dict(proxy)
    backing["k0"] = 999.0
    assert snap_flat["k0"] == 0.0
    assert snap_proxy["k0"] == 0.0
    assert type(snap_proxy) is dict

    # Nested mutable containers + immutable tuples + tuple with mutable element + custom object.
    nested_list = [1, {"inner": 2}]
    nested_set = {"x", "y"}
    tuple_with_list = ([10, 20], "tag")
    immutable_tuple = (1, 2.5, "ok", True, None)
    custom = CustomValue(42)
    source = CustomMapping({
        "list": nested_list,
        "set": nested_set,
        "mixed_tuple": tuple_with_list,
        "imm_tuple": immutable_tuple,
        "custom": custom,
    })
    snap = _snapshot_dict(source)
    nested_list[1]["inner"] = -1
    nested_set.add("z")
    tuple_with_list[0].append(30)
    custom.x = -99

    assert snap["list"] == [1, {"inner": 2}]
    assert snap["set"] == {"x", "y"}
    assert snap["mixed_tuple"] == ([10, 20], "tag")
    assert snap["imm_tuple"] is immutable_tuple
    assert isinstance(snap["custom"], CustomValue) and snap["custom"].x == 42

    # A cycle that points to the root still points to the root after copying.
    cyclic = {"a": 1}
    cyclic["self"] = cyclic
    snap_cyclic = _snapshot_dict(cyclic)
    cyclic["a"] = 2
    assert snap_cyclic["a"] == 1
    assert snap_cyclic["self"] is snap_cyclic

    # Metadata snapshot preserves None and isolates nested dicts.
    assert _snapshot_metadata(None) is None
    meta = {"metric_status": {"m": {"status": "undefined"}}, "metric_metadata": {"version": 2}}
    snap_meta = _snapshot_metadata(meta)
    meta["metric_status"]["m"]["status"] = "mutated"
    meta["metric_metadata"]["version"] = 99
    assert snap_meta == {"metric_status": {"m": {"status": "undefined"}}, "metric_metadata": {"version": 2}}


@pytest.mark.parametrize("snapshot", [_snapshot_dict, _snapshot_metadata])
def test_snapshot_preserves_shared_arrays(snapshot):
    shared = np.array([3])
    source = {"left": shared, "right": shared}

    copied = snapshot(source)
    shared[0] = 9

    assert copied is not source
    assert copied["left"] is copied["right"]
    assert copied["left"] is not shared
    assert copied["left"][0] == 3


def test_metadata_snapshot_preserves_root_cycle():
    metadata = {"label": "before"}
    metadata["self"] = metadata

    copied = _snapshot_metadata(metadata)
    metadata["label"] = "after"

    assert copied["self"] is copied
    assert copied["label"] == "before"


def test_snapshot_deep_copies_scalar_subclasses():
    class Label(str):
        pass

    label = Label("custom")
    label.tags = ["original"]
    copied = _snapshot_dict({"label": label, "int": 1, "float": 2.5, "bool": True})
    label.tags.append("new")

    assert type(copied["label"]) is Label
    assert copied["label"].tags == ["original"]


def test_executor_isolates_submit_parameters_and_result_metadata_end_to_end():
    """Caller mutation after submit and producer mutation after evaluate stay isolated."""
    shared_meta = {"metric_status": {}, "metric_metadata": {"definition_version": 2, "steps": 100}}
    seen_params = []

    class MutatingMetadataReplay:
        def evaluate(self, candidates):
            seen_params.extend(dict(item) for item in candidates)
            for item in candidates:
                item["value"] = -999
            return [ReplayResult({"gain_multiplier": float(seen["value"])}, False, shared_meta)
                    for seen in seen_params[-len(candidates):]]

    with GpuBacktestService(batch_size=2, max_batch_delay=0) as service:
        service.register_dataset("market", MutatingMetadataReplay())
        backing = {f"p{i}": float(i) for i in range(8)}
        backing["value"] = 7
        proxy = MappingProxyType(backing)
        future = service.submit(BacktestRequest("r1", "market", proxy))
        backing["value"] = 123
        backing["p0"] = -1.0
        result = future.result(timeout=3)
        shared_meta["metric_metadata"]["steps"] = -1

    assert result.metrics == {"gain_multiplier": 7.0}
    assert seen_params[0]["p0"] == 0.0
    assert result.metadata["metric_metadata"]["steps"] == 100
