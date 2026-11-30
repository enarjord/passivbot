"""Bounded asynchronous execution, independent of optimizer/search policy.

A registered replay owns its prepared dataset and implements ``evaluate(candidates)``.
The device service serializes access to that mutable replay, grouping compatible queued
requests into short microbatches. Callers consume individual futures; they do not observe
dispatch boundaries. No GPU runtime or evolutionary dependency is imported here.
Prepared-input factories can create and release replay resources on the owning worker;
preconstructed registration remains available as a transitional adapter.

This service does not certify a replay's simulation semantics. In particular, wrapping an
existing screening replay does not make its results authoritative.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from dataclasses import dataclass
import math
import logging
from threading import Condition, Thread, current_thread
import time
from typing import ContextManager, Protocol

from optimization.gpu.coalescing import BatchCoalescer
from optimization.gpu.autotune import collect_compilation
from optimization.interrupts import OptimizerInterruptRequested


class BatchReplay(Protocol):
    def evaluate(self, candidates: list[dict]) -> list[ReplayResult]: ...


@dataclass(frozen=True)
class ReplayResult:
    """Compact simulator output, before the executor attaches request identity."""

    metrics: Mapping[str, float | None]
    liquidated: bool
    metadata: Mapping | None = None


@dataclass(frozen=True)
class BacktestRequest:
    request_id: str
    dataset_id: str
    parameters: Mapping


@dataclass(frozen=True)
class BacktestResult:
    request_id: str
    dataset_id: str
    metrics: dict[str, float | None]
    liquidated: bool
    metadata: Mapping | None = None


class BacktestQueueFull(RuntimeError):
    """Admission would exceed the queued-plus-running request capacity."""


@dataclass(eq=False)
class _Pending:
    request: BacktestRequest
    future: Future


_IMMUTABLE_SCALARS = frozenset((float, int, str, bool, bytes, type(None)))
DEFAULT_MAX_CONSECUTIVE_DATASET_BATCHES = 8


def _snapshot_dict(mapping: Mapping) -> dict:
    """Copy flat scalar mappings cheaply and use one memo for other payloads."""
    source_is_dict = type(mapping) is dict
    source = mapping if source_is_dict else dict(mapping)
    scalars = _IMMUTABLE_SCALARS
    if scalars.issuperset(map(type, source.values())) and scalars.issuperset(
        map(type, source.keys())
    ):
        return source.copy() if source_is_dict else source
    return deepcopy(source)


def _snapshot_metadata(metadata: Mapping | None):
    if metadata is None:
        return None
    if type(metadata) is dict:
        return _snapshot_dict(metadata)
    return deepcopy(metadata)


def _remove_dataset_count(counts: Counter[str], dataset_id: str) -> None:
    counts[dataset_id] -= 1
    if counts[dataset_id] == 0:
        del counts[dataset_id]


class GpuBacktestService:
    """One owning execution thread; backend-specific replay handles stay internal.

    ``submit`` is nonblocking: backpressure raises ``BacktestQueueFull`` without
    admitting a request. Request IDs are unique among outstanding requests; effective
    candidate deduplication belongs to the caller. Futures may be consumed with
    ``as_completed``. Replay failures poison this service and fail all outstanding
    requests, so queued work cannot continue after a producer failure.

    Closing drains accepted work by default. ``cancel_pending=True`` cancels queued
    requests, then joins the currently running bounded dispatch. An executing replay
    may additionally use its own interrupt callback; threads are never force-killed.
    Factory cleanup failures are reported by ``close``. If execution also failed, its
    original exception remains authoritative and secondary cleanup failure is logged.

    ``max_batch_delay=None`` adapts accumulation from successful warm replay cost
    and observed submission bursts, with bounded absolute and idle-tail deadlines.
    A numeric delay keeps the fixed accumulation policy.
    ``accumulate_after_preparation`` can finish the first adaptive accumulation
    after the factory discovers its width, within the original producer deadline.
    """

    def __init__(
        self, *, batch_size: int = 64, max_pending: int = 1024, max_batch_delay: float | None = 0.005,
        worker_context: Callable[[], ContextManager] | None = None,
        batch_policy=None,
        accumulate_after_preparation: bool = False,
        diagnostics: bool = False,
        max_consecutive_dataset_batches: int = DEFAULT_MAX_CONSECUTIVE_DATASET_BATCHES,
    ):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(max_pending, bool) or not isinstance(max_pending, int) or max_pending < 1:
            raise ValueError("max_pending must be a positive integer")
        if max_batch_delay is not None and (not math.isfinite(max_batch_delay) or max_batch_delay < 0):
            raise ValueError("max_batch_delay must be finite and non-negative")
        if (
            isinstance(max_consecutive_dataset_batches, bool)
            or not isinstance(max_consecutive_dataset_batches, int)
            or max_consecutive_dataset_batches < 1
        ):
            raise ValueError("max_consecutive_dataset_batches must be a positive integer")
        if worker_context is not None and not callable(worker_context):
            raise TypeError("worker_context must be a resource-context factory")
        if batch_policy is not None and any(
            not callable(getattr(batch_policy, name, None)) for name in ("width", "observe")
        ):
            raise TypeError("batch_policy must implement width and observe")
        self.batch_size = min(batch_size, max_pending)
        self.max_pending = max_pending
        self.max_batch_delay = None if max_batch_delay is None else float(max_batch_delay)
        self.max_consecutive_dataset_batches = max_consecutive_dataset_batches
        self._coalescing = BatchCoalescer() if max_batch_delay is None else None
        self._accumulate_after_preparation = accumulate_after_preparation and self._coalescing is not None
        self._condition = Condition()
        self._replays: dict[str, BatchReplay] = {}
        self._factories: dict[str, Callable[[], ContextManager[BatchReplay]]] = {}
        self._queue: deque[_Pending] = deque()
        self._outstanding: dict[str, _Pending] = {}
        # Maintain demand under the admission lock. Bounded dataset locality
        # prefers draining the currently active dataset up to the fairness cap
        # before switching residency back to the oldest queued dataset.
        self._queued_by_dataset: Counter[str] = Counter()
        self._outstanding_by_dataset: Counter[str] = Counter()
        self._last_dataset_id: str | None = None
        self._consecutive_dataset_batches = 0
        self._head_bypasses = 0
        self._closing = False
        self._failure: BaseException | None = None
        self._cleanup_failure: BaseException | None = None
        self._thread: Thread | None = None
        self._worker_context = worker_context
        self._batch_policy = batch_policy
        self._preparing: frozenset[str] | None = None
        # Optional host timing only. Fixed-policy users retain their untimed
        # default; no device clock, synchronization or replay is added.
        self._diagnostics = (dict(batches=0, rows=0, execution_seconds=0.0,
                                  accumulation_seconds=0.0, preparation_seconds=0.0,
                                  last_count=0) if diagnostics else None)

    def diagnostics_snapshot(self):
        """Copy owner accounting; these spans overlap producer CPU time."""
        with self._condition:
            result = None if self._diagnostics is None else dict(self._diagnostics)
            policy = self._batch_policy
        snapshot = getattr(policy, "diagnostics_snapshot", None)
        if result is not None and snapshot is not None:
            result["tuner"] = snapshot()
        return result

    def _diagnostic_time(self, clock):
        if self._diagnostics is None:
            return None
        try:
            return clock()
        except Exception:
            with self._condition:
                self._diagnostics = None
            return None

    def _diagnostic_duration(self, name, started, clock):
        if started is None:
            return
        finished = self._diagnostic_time(clock)
        if finished is not None:
            with self._condition:
                self._diagnostics[name] += finished - started

    def register_dataset(self, dataset_id: str, replay: BatchReplay) -> None:
        """Take exclusive replay ownership until close; never replace a handle.

        The caller must not evaluate or mutate the replay while it is registered.
        Device construction/residency adapters remain responsible for preparing it.
        """
        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not callable(getattr(replay, "evaluate", None)):
            raise TypeError("replay must implement evaluate(candidates)")
        with self._condition:
            self._require_open()
            if dataset_id in self._replays or dataset_id in self._factories:
                raise ValueError(f"dataset already registered: {dataset_id}")
            self._replays[dataset_id] = replay

    def register_dataset_factory(
        self, dataset_id: str, factory: Callable[[], ContextManager[BatchReplay]]
    ) -> None:
        """Register prepared inputs without constructing a mutable device replay.

        The factory enters once on the owning worker, on first use. Its resource
        context remains open for reuse and exits on that same worker during shutdown.
        Factories must retain immutable prepared inputs for the service lifetime.
        Neither registration nor closing an unused service invokes a factory.
        """
        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not callable(factory):
            raise TypeError("dataset factory must be callable")
        with self._condition:
            self._require_open()
            if dataset_id in self._replays or dataset_id in self._factories:
                raise ValueError(f"dataset already registered: {dataset_id}")
            self._factories[dataset_id] = factory

    def set_preparing(self, dataset_ids) -> None:
        """Hint which datasets can receive more CPU-prepared work without waiting.

        This exclusively borrowing producer reserves no requests or capacity.
        An empty hint seals the current production burst. Clearing is safe after
        failure/close. Late hints cannot replace authoritative future failures.
        Numeric accumulation delays ignore this advisory scheduling state.
        """
        if isinstance(dataset_ids, str):
            raise ValueError("preparing datasets must be a collection of registered identities")
        identities = frozenset(dataset_ids)
        with self._condition:
            if identities:
                if any(not isinstance(identity, str) or not identity for identity in identities):
                    raise ValueError("preparing datasets must contain only registered identities")
                if self._closing or self._failure is not None:
                    identities = frozenset()
                elif not identities <= self._replays.keys() | self._factories.keys():
                    raise ValueError("preparing datasets must contain only registered identities")
            if self._preparing != identities:
                self._preparing = identities
                self._condition.notify_all()

    def submit(self, request: BacktestRequest) -> Future[BacktestResult]:
        if not isinstance(request.request_id, str) or not request.request_id:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(request.dataset_id, str) or not request.dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not isinstance(request.parameters, Mapping):
            raise TypeError("parameters must be a mapping")
        # Caller mutation after admission must not change a queued simulation.
        snapshot = BacktestRequest(
            request.request_id, request.dataset_id, _snapshot_dict(request.parameters)
        )
        with self._condition:
            self._require_open()
            if snapshot.dataset_id not in self._replays and snapshot.dataset_id not in self._factories:
                raise ValueError(f"dataset not registered: {snapshot.dataset_id}")
            if snapshot.request_id in self._outstanding:
                raise ValueError(f"request already outstanding: {snapshot.request_id}")
            if len(self._outstanding) >= self.max_pending:
                raise BacktestQueueFull("GPU backtest request capacity exhausted")
            if self._coalescing is not None:
                active = snapshot.dataset_id in self._outstanding_by_dataset
                self._coalescing.arrived(snapshot.dataset_id, time.monotonic(), active=active)
            future: Future[BacktestResult] = Future()
            entry = _Pending(snapshot, future)
            self._outstanding[snapshot.request_id] = entry
            self._outstanding_by_dataset[snapshot.dataset_id] += 1
            self._queue.append(entry)
            self._queued_by_dataset[snapshot.dataset_id] += 1
            future.add_done_callback(
                lambda completed, request_id=snapshot.request_id: self._finished(request_id, completed)
            )
            if self._thread is None:
                try:
                    worker = Thread(target=self._run, name="gpu-backtests", daemon=False)
                    worker.start()
                except BaseException:
                    self._remove_queued(entry)
                    self._remove_outstanding(entry)
                    future.cancel()
                    future.set_running_or_notify_cancel()
                    raise
                self._thread = worker
            self._condition.notify_all()
        return future

    def _require_open(self) -> None:
        if self._failure is not None:
            raise RuntimeError("GPU backtest service failed") from self._failure
        if self._closing:
            raise RuntimeError("GPU backtest service is closed")

    def _remove_queued(self, entry: _Pending) -> None:
        was_head = bool(self._queue) and self._queue[0] is entry
        self._queue.remove(entry)
        _remove_dataset_count(self._queued_by_dataset, entry.request.dataset_id)
        if was_head and (
            not self._queue or self._queue[0].request.dataset_id != entry.request.dataset_id
        ):
            self._head_bypasses = 0

    def _remove_outstanding(self, entry: _Pending) -> None:
        del self._outstanding[entry.request.request_id]
        _remove_dataset_count(self._outstanding_by_dataset, entry.request.dataset_id)

    def _finished(self, request_id: str, future: Future) -> None:
        with self._condition:
            entry = self._outstanding.get(request_id)
            if entry is None or entry.future is not future:
                return
            self._remove_outstanding(entry)
            if future.cancelled():
                # Remove cancelled payloads immediately, even during a long dispatch.
                try:
                    self._remove_queued(entry)
                except ValueError:
                    pass  # Already claimed by the owning execution thread.
                else:
                    # Executor notification is still required for wait/as_completed,
                    # even when cancelled work never reaches the replay thread.
                    future.set_running_or_notify_cancel()
            self._condition.notify_all()

    def _release(self, entry: _Pending) -> None:
        # Complete admission bookkeeping before future completion wakes consumers.
        with self._condition:
            if self._outstanding.get(entry.request.request_id) is entry:
                self._remove_outstanding(entry)
            self._condition.notify_all()

    def _batch_width(self, dataset_id):
        width = (self.batch_size if self._batch_policy is None
                 else self._batch_policy.width(dataset_id, self.batch_size))
        if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width <= self.batch_size:
            raise ValueError("GPU batch policy width must respect the dispatch ceiling")
        return width

    def _claim_batch(self, dataset_id, width, batch):
        """Claim compatible queued work under the admission condition."""
        remaining_queue = deque()
        while self._queue:
            entry = self._queue.popleft()
            if entry.request.dataset_id != dataset_id or len(batch) >= width:
                remaining_queue.append(entry)
                continue
            _remove_dataset_count(self._queued_by_dataset, dataset_id)
            if entry.future.set_running_or_notify_cancel():
                batch.append(entry)
        self._queue = remaining_queue

    def _oldest_full_dataset(self, exclude: str) -> str | None:
        """Use queue order, since counts do not track the oldest remaining request."""
        if len(self._queued_by_dataset) <= 1:
            return None
        ready = {
            dataset_id
            for dataset_id, count in self._queued_by_dataset.items()
            if dataset_id != exclude and count >= self._batch_width(dataset_id)
        }
        if ready:
            return next(
                entry.request.dataset_id for entry in self._queue
                if entry.request.dataset_id in ready
            )
        return None

    def _await_batch(self, dataset_id, width, started, *, claimed=0) -> bool:
        """Wait under the admission condition. Return false to reselect an unclaimed batch."""
        while not self._closing:
            compatible = self._queued_by_dataset[dataset_id]
            if claimed + compatible >= width or (compatible == 0 and claimed == 0):
                break
            if claimed == 0:
                if self._head_is_forced():
                    if dataset_id != self._queue[0].request.dataset_id:
                        return False
                elif (dataset_id == self._last_dataset_id
                        and self._oldest_full_dataset(dataset_id) is not None):
                    return False
            if claimed + len(self._queue) >= self.max_pending:
                break
            if self._coalescing is None:
                until = started + self.max_batch_delay
            elif self._preparing is None:
                until = self._coalescing.deadline(dataset_id, started)
            elif dataset_id not in self._preparing:
                break  # The producer finished or needs completions first.
            elif not self._queued_by_dataset.keys() <= self._preparing:
                # An unrelated ready dataset must not wait through the active
                # producer's longer accumulation allowance.
                until = self._coalescing.deadline(dataset_id, started)
            else:
                until = self._coalescing.preparing_deadline(dataset_id, started)
            remaining = until - time.monotonic()
            if remaining <= 0:
                break
            self._condition.wait(remaining)
        return True

    def _head_is_forced(self) -> bool:
        return self._head_bypasses >= self.max_consecutive_dataset_batches

    def _select_dataset(self) -> str:
        """Prefer ready work over a partial resident batch, with bounded locality."""
        oldest = self._queue[0].request.dataset_id
        if self._head_is_forced():
            return oldest
        active = self._last_dataset_id
        if len(self._queued_by_dataset) > 1 and active in self._queued_by_dataset:
            if self._queued_by_dataset[active] < self._batch_width(active):
                ready = self._oldest_full_dataset(active)
                if ready is not None:
                    return ready
            if self._consecutive_dataset_batches < self.max_consecutive_dataset_batches:
                return active
        return oldest

    def _record_dataset_dispatch(self, dataset_id: str, oldest: str) -> None:
        # A residency switch does not give a bypassed head a fresh allowance.
        if dataset_id == oldest or not self._queue:
            self._head_bypasses = 0
        else:
            self._head_bypasses += 1
        other_waiting = any(other != dataset_id for other in self._queued_by_dataset)
        if dataset_id != self._last_dataset_id:
            self._last_dataset_id = dataset_id
            self._consecutive_dataset_batches = 1
        elif other_waiting:
            self._consecutive_dataset_batches += 1
        else:
            self._consecutive_dataset_batches = 1

    def _next_batch(self) -> tuple[list[_Pending], float]:
        with self._condition:
            started = None
            while True:
                while not self._queue:
                    started = None
                    if self._closing:
                        return [], 0.0
                    self._condition.wait()
                if started is None:
                    started = time.monotonic()
                dataset_id = self._select_dataset()
                width = self._batch_width(dataset_id)
                if not self._await_batch(dataset_id, width, started) or not self._queue:
                    continue
                oldest = self._queue[0].request.dataset_id
                batch = []
                self._claim_batch(dataset_id, width, batch)
                if batch:
                    self._record_dataset_dispatch(dataset_id, oldest)
                    self._diagnostic_duration("accumulation_seconds", started, time.monotonic)
                    return batch, started

    @staticmethod
    def _results(batch: list[_Pending], rows) -> list[BacktestResult]:
        if not isinstance(rows, list) or len(rows) != len(batch):
            raise RuntimeError("GPU replay result cardinality does not match requests")
        results = []
        for entry, row in zip(batch, rows):
            if not isinstance(row, ReplayResult):
                raise RuntimeError("GPU replay must return structured results with terminal status")
            if not isinstance(row.liquidated, bool):
                raise RuntimeError("GPU replay liquidation status must be Boolean")
            metadata = row.metadata
            if metadata is not None and not isinstance(metadata, Mapping):
                raise RuntimeError("GPU replay metadata must be a mapping")
            liquidated, row = row.liquidated, row.metrics
            if not isinstance(row, Mapping) or not row:
                raise RuntimeError("GPU replay must return non-empty metric mappings")
            metrics = {}
            statuses = (metadata or {}).get("metric_status", {})
            if not isinstance(statuses, Mapping):
                raise RuntimeError("GPU replay metric statuses must be a mapping")
            for name, value in row.items():
                if not isinstance(name, str) or not name:
                    raise RuntimeError("GPU replay metric names must be non-empty strings")
                status = statuses.get(name)
                if value is None:
                    if (not isinstance(status, Mapping) or status.get("status") not in {
                            "positive_infinity", "negative_infinity", "undefined", "invalid"}):
                        raise RuntimeError(f"GPU replay null metric lacks its mathematical status: {name}")
                    metrics[name] = None
                else:
                    number = float(value)
                    if not math.isfinite(number):
                        raise RuntimeError(f"GPU replay returned nonfinite raw metric: {name}")
                    if status is not None:
                        raise RuntimeError(f"GPU replay finite metric has a nonfinite status: {name}")
                    metrics[name] = number
            results.append(
                BacktestResult(entry.request.request_id, entry.request.dataset_id, metrics, liquidated,
                               _snapshot_metadata(metadata))
            )
        return results

    def _run(self) -> None:
        batch: list[_Pending] = []
        resources = ExitStack()
        context_entered = False
        failure_info = (None, None, None)
        try:
            while True:
                batch, accumulation_started = self._next_batch()
                if not batch:
                    return
                if self._worker_context is not None and not context_entered:
                    preparing = self._diagnostic_time(time.perf_counter)
                    resources.enter_context(self._worker_context())
                    context_entered = True
                    self._diagnostic_duration("preparation_seconds", preparing, time.perf_counter)
                dataset_id = batch[0].request.dataset_id
                if dataset_id not in self._replays:
                    preparing = self._diagnostic_time(time.perf_counter)
                    replay = resources.enter_context(self._factories[dataset_id]())
                    if not callable(getattr(replay, "evaluate", None)):
                        raise TypeError("dataset factory must yield a replay implementing evaluate(candidates)")
                    self._replays[dataset_id] = replay
                    # Fill the first dispatch to its newly discovered ceiling.
                    # An explicit active producer can finish accumulating under
                    # its original deadline, counting the ownership claim.
                    with self._condition:
                        width = self._batch_width(dataset_id)
                        if width < len(batch):
                            raise ValueError("prepared dispatch ceiling is below claimed work")
                        self._diagnostic_duration("preparation_seconds", preparing, time.perf_counter)
                        if (self._accumulate_after_preparation and self._preparing is not None
                                and dataset_id in self._preparing and width > len(batch)):
                            waiting = self._diagnostic_time(time.monotonic)
                            self._await_batch(dataset_id, width, accumulation_started, claimed=len(batch))
                            self._diagnostic_duration("accumulation_seconds", waiting, time.monotonic)
                        self._claim_batch(dataset_id, width, batch)
                replay = self._replays[dataset_id]
                timed = self._batch_policy is not None or self._coalescing is not None
                started = time.perf_counter() if timed else self._diagnostic_time(time.perf_counter)
                compilation = collect_compilation() if self._batch_policy is not None else nullcontext()
                with compilation:
                    try:
                        # Each queued request already owns an isolated dict snapshot.
                        rows = replay.evaluate([item.request.parameters for item in batch])
                    finally:
                        del replay
                    # Validate the whole producer batch before releasing any success.
                    results = self._results(batch, rows)
                    if timed:
                        seconds = time.perf_counter() - started
                        with self._condition:
                            if self._coalescing is not None:
                                self._coalescing.observe(dataset_id, len(batch), seconds)
                            backlog = self._queued_by_dataset[dataset_id]
                            closing = self._closing
                    else:
                        finished = self._diagnostic_time(time.perf_counter)
                        seconds = None if finished is None else finished - started
                    if self._batch_policy is not None:
                        self._batch_policy.observe(
                            dataset_id, len(batch), seconds, backlog=backlog, closing=closing,
                        )
                if self._diagnostics is not None:
                    with self._condition:
                        self._diagnostics["batches"] += 1
                        self._diagnostics["rows"] += len(batch)
                        self._diagnostics["execution_seconds"] += seconds
                        self._diagnostics["last_count"] = len(batch)
                for entry, result in zip(batch, results):
                    self._release(entry)
                    entry.future.set_result(result)
                del entry
                batch = []
        except BaseException as error:
            failure_info = (type(error), error, error.__traceback__)
            self._fail(error, batch)
        finally:
            # Drop service references before exiting their owning resource contexts.
            for dataset_id in self._factories:
                self._replays.pop(dataset_id, None)
            try:
                resources.__exit__(*failure_info)
            except BaseException as error:
                self._cleanup_failure = error
                if self._failure is not None:
                    logging.exception("GPU replay cleanup failed after execution failure")
                self._fail(error, [])

    def _fail(self, error: BaseException, batch: list[_Pending]) -> None:
        with self._condition:
            if self._failure is None:
                self._failure = error
            error = self._failure
            self._closing = True
            abandoned = list(self._queue)
            self._queue.clear()
            self._queued_by_dataset.clear()
            self._head_bypasses = 0
            self._condition.notify_all()
        for entry in batch:
            if not entry.future.done():
                self._release(entry)
                entry.future.set_exception(error)
        for entry in abandoned:
            if entry.future.set_running_or_notify_cancel():
                self._release(entry)
                entry.future.set_exception(error)

    def close(self, *, cancel_pending: bool = False) -> None:
        if current_thread() is self._thread:
            raise RuntimeError("close must not run inside an execution-thread callback")
        with self._condition:
            self._closing = True
            queued = list(self._queue) if cancel_pending else []
            # Claim cancellation before waking an accumulating worker. Its queue
            # cannot become a running dispatch after close requested cancellation.
            if cancel_pending:
                self._queue.clear()
                self._queued_by_dataset.clear()
                self._head_bypasses = 0
            self._condition.notify_all()
        # User callbacks run outside the service lock. These detached entries
        # cannot be claimed by the worker, and still need executor notification.
        for entry in queued:
            entry.future.cancel()
            entry.future.set_running_or_notify_cancel()
        if self._thread is not None:
            self._thread.join()
        self._replays.clear()
        self._factories.clear()
        if self._cleanup_failure is not None:
            if isinstance(self._failure, OptimizerInterruptRequested) and isinstance(self._cleanup_failure, Exception):
                raise self._cleanup_failure
            raise self._failure

    def __enter__(self) -> GpuBacktestService:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close(cancel_pending=exc_type is not None)
