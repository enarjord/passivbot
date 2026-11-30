"""Bounded CPU orchestration over a black-box asynchronous backtest service.

The caller drives polling, selection and persistence on the CPU. Future callbacks
only enqueue notifications; scoring never occupies a GPU worker's completion path.
The service is exclusively borrowed and its lifetime belongs to the caller.
"""

from collections import OrderedDict, deque
from concurrent.futures import CancelledError, Future
from copy import deepcopy
from hashlib import sha256
import json
import math
from queue import Empty, SimpleQueue
from sys import getsizeof

from optimization.gpu.executor import BacktestQueueFull, BacktestRequest, BacktestResult
from optimization.interrupts import OptimizerInterruptRequested
from optimization.native_results import CandidateCompletion


DEFAULT_CACHE_SIZE = 1024
DEFAULT_MAX_SCREENING_ROWS = 32768
DEFAULT_MAX_SCREENING_BYTES = 64 * 1024 * 1024
# Allow for the OrderedDict entry and the (snapshot, size) wrapper.
_SCREENING_ROW_ENTRY_BYTES = 256


def _screening_object_bytes(value, depth=0):
    """Estimate retained plain data, charging shared objects to each row."""
    if depth >= 32:
        return math.inf
    size = getsizeof(value)
    if type(value) is dict:
        return size + sum(
            _screening_object_bytes(key, depth + 1) + _screening_object_bytes(item, depth + 1)
            for key, item in value.items()
        )
    if type(value) in (list, tuple):
        return size + sum(_screening_object_bytes(item, depth + 1) for item in value)
    if type(value) in (str, bytes, bool, int, float, type(None)):
        return size
    return math.inf


class CandidateQueueFull(RuntimeError):
    """CPU candidate admission would exceed its bounded collection window."""


class NativeEvaluationSession:
    def __init__(
        self,
        service,
        scorer,
        *,
        max_candidates=128,
        cache_size=DEFAULT_CACHE_SIZE,
        max_screening_rows=DEFAULT_MAX_SCREENING_ROWS,
        max_screening_bytes=DEFAULT_MAX_SCREENING_BYTES,
    ):
        if cache_size is None:
            cache_size = DEFAULT_CACHE_SIZE
        for name, value in (
            ("max_candidates", max_candidates),
            ("cache_size", cache_size),
            ("max_screening_rows", max_screening_rows),
            ("max_screening_bytes", max_screening_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.service, self.scorer = service, scorer
        self._max_candidates = max_candidates
        self._cache_size = cache_size
        self.max_screening_rows = max_screening_rows
        self.max_screening_bytes = max_screening_bytes
        self._active, self._primary, self._aliases = {}, {}, {}
        self._queued = deque()
        self._futures = {}
        # IDs live from primary row admission through collection. Whole-plan
        # cache hits and aliases never own queued rows or futures.
        self._outstanding_request_ids = set()
        self._notifications = SimpleQueue()
        self._ready = deque()
        self._cache = OrderedDict()
        self._row_cache = OrderedDict()
        # Bounded, cohort-scoped pinning for validated screening-stage rows so
        # wide screening cohorts do not evict early candidates before promotion.
        self._screening_rows = OrderedDict()
        self._screening_bytes = 0
        self._retaining_screening_rows = False
        self._stopped = False
        self._failure = None
        self._submission_failure = None
        # Run-local counts, not search evidence. No identities or history grow
        # with the number of optimizer attempts.
        self._diagnostics = dict(admitted_attempts=0, cache_attempts=0, alias_attempts=0,
                                 submitted_rows=0, replay_rows=0, reused_rows=0,
                                 delivered_attempts=0)

    @property
    def max_candidates(self):
        return self._max_candidates

    @max_candidates.setter
    def max_candidates(self, value):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("max_candidates must be a positive integer")
        self._max_candidates = value

    @property
    def cache_size(self):
        return self._cache_size

    @cache_size.setter
    def cache_size(self, value):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("cache_size must be a positive integer")
        self._cache_size = value
        self._trim_caches()

    def _trim_caches(self):
        limit = self.cache_size
        while len(self._cache) > limit:
            self._cache.popitem(last=False)
        while len(self._row_cache) > limit:
            self._row_cache.popitem(last=False)

    @property
    def retained_screening_row_count(self):
        return len(self._screening_rows)

    def begin_screening_retention(self):
        """Pin validated screening rows for the active cohort until promotion."""
        self.release_screening_rows()
        if not self._stopped:
            self._retaining_screening_rows = True

    def retain_screening_rows(self, effective_keys):
        """Keep only pinned screening rows for promoted candidate effective keys.

        Stops pinning new screening rows and immediately releases non-survivor
        rows so memory drops to the promoted survivor set before full evaluation.
        """
        self._retaining_screening_rows = False
        keep = frozenset(effective_keys)
        if not keep:
            self.release_screening_rows()
            return 0
        self._screening_rows = OrderedDict(
            (row_key, entry)
            for row_key, entry in self._screening_rows.items()
            if row_key[0] in keep
        )
        self._screening_bytes = sum(size for _, size in self._screening_rows.values())
        return len(self._screening_rows)

    def release_screening_rows(self):
        """Release all pinned screening rows and end screening retention."""
        self._retaining_screening_rows = False
        self._screening_rows.clear()
        self._screening_bytes = 0

    def _pin_screening_row(self, key, snapshot):
        size = (
            _SCREENING_ROW_ENTRY_BYTES
            + _screening_object_bytes(key)
            + getsizeof(snapshot)
            + _screening_object_bytes(vars(snapshot))
        )
        previous = self._screening_rows.pop(key, None)
        if previous is not None:
            self._screening_bytes -= previous[1]
        if size > self.max_screening_bytes:
            return
        while (
            len(self._screening_rows) >= self.max_screening_rows
            or self._screening_bytes + size > self.max_screening_bytes
        ):
            _, (_, evicted_size) = self._screening_rows.popitem(last=False)
            self._screening_bytes -= evicted_size
        self._screening_rows[key] = (snapshot, size)
        self._screening_bytes += size

    def _lookup_cached_row(self, key):
        row = self._row_cache.get(key)
        if row is not None:
            self._row_cache.move_to_end(key)
            return row
        entry = self._screening_rows.get(key)
        if entry is not None:
            self._screening_rows.move_to_end(key)
            return entry[0]
        return None

    @property
    def active_candidate_ids(self):
        return tuple(self._active)

    @property
    def pending_request_count(self):
        return len(self._queued) + len(self._futures)

    def diagnostics_snapshot(self):
        """Copy cumulative transport counts; attempts and request rows differ.

        A suite fans one attempt out to multiple rows. Cache/alias attempts need
        no fresh rows; screening rows may be reused by later full collection.
        ``replay_rows`` counts successful, collector-validated fresh futures,
        never cancelled/submitted-only requests or reused row-cache evidence.
        """
        return dict(self._diagnostics)

    def set_preparing(self, dataset_ids):
        """Advise an optional service scheduler; never reserve replay demand."""
        setter = getattr(self.service, "set_preparing", None)
        if setter is not None:
            setter(() if self._stopped else dataset_ids)

    @staticmethod
    def _key(plan):
        # The full-candidate identity is shared, but cached screening observations
        # must never satisfy another stage or a different scenario subset.
        return plan.stage, tuple(slot.dataset_id for slot in plan.slots), plan.effective_key

    def admit(self, plan):
        if getattr(plan, "prefilter_payload", None) is not None:
            raise ValueError("prefilter rejections must not enter the replay service")
        if self._failure is not None:
            raise RuntimeError("CPU evaluation session failed") from self._failure
        if self._stopped:
            raise RuntimeError("CPU evaluation session admission is stopped")
        if plan.candidate_id in self._active:
            raise ValueError("candidate is already active")
        if len(self._active) >= self.max_candidates:
            raise CandidateQueueFull("CPU candidate collection window is full")
        collector = plan.collector(self.scorer)
        slots = {slot.request_id: slot.dataset_id for slot in plan.slots}
        requests = {request.request_id: request.dataset_id for request in plan.requests}
        if requests != slots or len(requests) != len(plan.requests):
            raise ValueError("candidate requests must exactly match its result slots")
        if any(request_id in self._outstanding_request_ids for request_id in requests):
            raise ValueError("request identities collide with admitted work")
        snapshots = tuple(BacktestRequest(request.request_id, request.dataset_id,
                                          deepcopy(dict(request.parameters)))
                          for request in plan.requests)
        key = self._key(plan)
        self._active[plan.candidate_id] = (plan, collector)
        self._diagnostics["admitted_attempts"] += 1
        if key in self._cache:
            self._diagnostics["cache_attempts"] += 1
            self._cache.move_to_end(key)
            if self._retaining_screening_rows and plan.stage == "screening":
                for request in snapshots:
                    row_key = self._row_key(plan, request)
                    if row_key in self._screening_rows:
                        self._screening_rows.move_to_end(row_key)
                    elif row_key in self._row_cache:
                        self._pin_screening_row(row_key, self._row_cache[row_key])
            self._ready.append(self._reuse(plan, self._cache[key]))
        elif key in self._primary:
            self._diagnostics["alias_attempts"] += 1
            self._aliases.setdefault(key, []).append(plan.candidate_id)
        else:
            self._primary[key] = plan.candidate_id
            self._queued.extend((plan.candidate_id, request) for request in snapshots)
            self._outstanding_request_ids.update(requests)

    @staticmethod
    def _reuse(plan, payload):
        payload = deepcopy(payload)
        payload["evaluation_vector"] = list(plan.vector)
        return CandidateCompletion(plan.candidate_id, plan.stage, payload)

    @staticmethod
    def _row_key(plan, request):
        # Keep request parameters explicit: future scenario plans may share one
        # prepared dataset while overriding different dynamic execution values.
        parameters = json.dumps(dict(request.parameters), sort_keys=True, allow_nan=False)
        return plan.effective_key, request.dataset_id, sha256(parameters.encode("utf-8")).digest()

    def _pump(self):
        if self._submission_failure is not None:
            if self._stopped and isinstance(self._submission_failure, OptimizerInterruptRequested):
                return
            if not self._futures and not self._ready:
                raise self._submission_failure
            return
        while self._queued and not self._stopped:
            candidate_id, request = self._queued[0]
            try:
                plan, _collector = self._active[candidate_id]
                key = self._row_key(plan, request)
                row = self._lookup_cached_row(key)
                reused = row is not None
                if reused:
                    # Reuse identified simulator evidence, never a partial score.
                    # Full collection must still validate every required slot.
                    future = Future()
                    future.set_result(BacktestResult(
                        request.request_id, request.dataset_id, deepcopy(row.metrics), row.liquidated,
                        deepcopy(row.metadata),
                    ))
                else:
                    future = self.service.submit(request)
            except BacktestQueueFull:
                if not self._futures:
                    raise RuntimeError("borrowed backtest service is full without session-owned work")
                return
            except Exception as failure:
                # A failed executor wraps the original error when a later
                # request reaches submit. Retain the latch signal's meaning.
                cause = failure.__cause__
                if isinstance(failure, RuntimeError) and isinstance(cause, OptimizerInterruptRequested):
                    if not self._futures:
                        raise cause
                    self._submission_failure = cause
                    return
                if not self._futures:
                    raise
                # A fast worker can fail while we are replenishing the queue.
                # Consume earlier successes and the original future error before
                # a subsequent submit's service-failed wrapper can poison fan-in.
                self._submission_failure = failure
                return
            self._queued.popleft()
            if not reused:
                self._diagnostics["submitted_rows"] += 1
            self._futures[future] = (candidate_id, request, reused)
            future.add_done_callback(self._notifications.put)

    def submit_ready(self):
        """Submit admitted rows without waiting, collecting results or scoring.

        Service backpressure can leave rows queued for a later poll. Cached and
        aliased candidates create no extra replay demand. Failure stops admission
        and cancels waiting work with the same policy as ``poll``.
        """
        if self._failure is not None:
            raise RuntimeError("CPU evaluation session failed") from self._failure
        try:
            self._pump()
        except OptimizerInterruptRequested:
            self.stop_admission()
            raise
        except BaseException as failure:
            self._failure = failure
            self.stop_admission()
            raise

    def _complete(self, complete):
        plan, _collector = self._active[complete.candidate_id]
        key = self._key(plan)
        self._cache[key] = deepcopy(complete.payload)
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        self._primary.pop(key, None)
        self._ready.append(complete)
        for alias_id in self._aliases.pop(key, []):
            alias, _collector = self._active[alias_id]
            self._ready.append(self._reuse(alias, complete.payload))

    def poll(self, *, timeout=0.0, max_results=256, max_completions=None):
        """Bound device notifications separately from returned complete candidates.

        A large suite can consume many notifications before yielding one candidate;
        cached duplicates can yield many candidates from one notification. Keep both
        bounds independent so CPU persistence cadence need not throttle suite fan-in.
        """
        if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 1:
            raise ValueError("max_results must be a positive integer")
        if max_completions is None:
            max_completions = max_results
        if isinstance(max_completions, bool) or not isinstance(max_completions, int) or max_completions < 1:
            raise ValueError("max_completions must be a positive integer")
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("poll timeout must be finite and nonnegative")
        if self._failure is not None:
            raise RuntimeError("CPU evaluation session failed") from self._failure
        try:
            self._pump()
            processed = 0
            while processed < max_results and not self._ready:
                try:
                    future = self._notifications.get(timeout=timeout if processed == 0 else 0)
                except Empty:
                    break
                processed += 1
                candidate_id, _request, reused = self._futures.pop(future)
                self._outstanding_request_ids.remove(_request.request_id)
                try:
                    row = future.result()
                except CancelledError:
                    if not self._stopped:
                        raise RuntimeError("an admitted backtest was cancelled unexpectedly")
                    continue
                except OptimizerInterruptRequested:
                    if not self._stopped:
                        raise
                    continue
                if not isinstance(row, BacktestResult) or (
                    row.request_id, row.dataset_id
                ) != (_request.request_id, _request.dataset_id):
                    raise RuntimeError("backtest result identity does not match its submitted request")
                plan, collector = self._active[candidate_id]
                complete = collector.add_result(row)
                self._diagnostics["reused_rows" if reused else "replay_rows"] += 1
                # Only collector-validated simulator rows enter this bounded,
                # run-local cache. Keys include the complete effective candidate
                # identity and prepared dataset, independent of screening stage.
                key = self._row_key(plan, _request)
                snapshot = deepcopy(row)
                self._row_cache[key] = snapshot
                self._row_cache.move_to_end(key)
                while len(self._row_cache) > self.cache_size:
                    self._row_cache.popitem(last=False)
                if self._retaining_screening_rows and plan.stage == "screening":
                    self._pin_screening_row(key, snapshot)
                if complete is not None:
                    self._complete(complete)
                self._pump()
            ready = []
            while self._ready and len(ready) < max_completions:
                complete = self._ready.popleft()
                del self._active[complete.candidate_id]
                ready.append(complete)
                self._diagnostics["delivered_attempts"] += 1
            return ready
        except OptimizerInterruptRequested:
            self.stop_admission()
            raise
        except BaseException as failure:
            self._failure = failure
            self.stop_admission()
            raise

    def stop_admission(self):
        """Drop unsubmitted work and cancel pending futures; preserve ready results.

        Running requests remain service-owned. Close/drain the service, then poll
        available notifications to retain candidates whose full work completed.
        Partial candidates may be re-created and rerun on GPU after resumption.
        """
        self._stopped = True
        self.set_preparing(())
        self._outstanding_request_ids.difference_update(request.request_id for _, request in self._queued)
        self._queued.clear()
        self.release_screening_rows()
        for future in tuple(self._futures):
            future.cancel()
