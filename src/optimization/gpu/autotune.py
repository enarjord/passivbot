"""Bounded execution tuning from completed GPU work only.

This is execution policy, never evolutionary or drift policy. Cache loss changes
performance only; exceptions from evaluation are deliberately not intercepted.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import statistics
from optimization.progress import log_tokens

WINDOW = 24
MIN_SECONDS = 30.0
_REPLAY_SAMPLES = ContextVar("gpu_tuning_replay_samples", default=None)
_COMPILATION_EVIDENCE = ContextVar("gpu_compilation_evidence", default=None)
DESKTOP_REPLAY_TARGET_SECONDS = 0.05
MAX_REPLAY_TARGET_SECONDS = 1.0
CUDA_GROWTH_RESOLUTION = 256
DESKTOP_INITIAL_REPLAY_BARS = 8


@dataclass
class CompilationEvidence:
    observed: bool = False
    cold: bool = False


@contextmanager
def collect_compilation():
    """Collect actual library cache misses without enabling replay profiling."""
    evidence = CompilationEvidence()
    parent = _COMPILATION_EVIDENCE.get()
    token = _COMPILATION_EVIDENCE.set(evidence)
    try:
        yield evidence
    finally:
        _COMPILATION_EVIDENCE.reset(token)
        if parent is not None:
            parent.observed |= evidence.observed
            parent.cold |= evidence.cold


def record_compilation(cold):
    evidence = _COMPILATION_EVIDENCE.get()
    if evidence is not None:
        evidence.observed = True
        evidence.cold |= bool(cold)


def compilation_cold():
    """Return None when a caller does not supply compilation evidence."""
    evidence = _COMPILATION_EVIDENCE.get()
    return None if evidence is None or not evidence.observed else evidence.cold


class ReplayDurationController:
    """Adjust history chunks from completed work, inside a fixed safety ceiling.

    Duration is an execution target, not a preemption guarantee. Tails and
    invalid timing samples do not train the controller. No extra replay is run.
    """

    def __init__(self, ceiling, *, target_seconds=MAX_REPLAY_TARGET_SECONDS,
                 initial_bars=None, desktop_responsive=False):
        if type(ceiling) is not int or ceiling < 1:
            raise ValueError("replay chunk ceiling must be a positive integer")
        if not math.isfinite(target_seconds) or target_seconds <= 0:
            raise ValueError("replay duration target must be positive and finite")
        if initial_bars is not None and (type(initial_bars) is not int or not 1 <= initial_bars <= ceiling):
            raise ValueError("initial replay chunk must be within its safety ceiling")
        self.ceiling = ceiling
        self.bars = ceiling if initial_bars is None else initial_bars
        self.target_seconds = target_seconds
        self.shrink_above = target_seconds * (1.5 if desktop_responsive else 1.25)
        self.grow_below = target_seconds * (0.6 if desktop_responsive else 0.5)
        self.fast_chunks = 0
        self.rate_samples = 0
        self.bars_per_second = 0.0

    def observe(self, bars, seconds, *, allow_growth=True):
        if bars != self.bars or not math.isfinite(seconds) or seconds <= 0:
            return
        rate = bars / seconds
        if math.isfinite(rate):
            self.bars_per_second = (0.5 * self.bars_per_second + 0.5 * rate
                                    if self.rate_samples else rate)
            self.rate_samples += 1
        if seconds > self.shrink_above:
            self.bars = max(1, int(bars * self.target_seconds * 0.9 / seconds))
            self.fast_chunks = 0
        elif allow_growth and seconds < self.grow_below:
            self.fast_chunks += 1
            if self.fast_chunks >= 3:
                self.bars = min(self.ceiling, self.bars * 2)
                self.fast_chunks = 0
        else:
            self.fast_chunks = 0


def initial_replay_chunk_bars(ceiling, startup_bars, width, *, reference_width):
    """Keep the first launch's candidate-bar work within the caller's reference."""
    return min(ceiling, startup_bars, max(1, startup_bars * reference_width // width))


class ReplayEvidence(deque):
    def __init__(self):
        super().__init__(maxlen=128)
        self.kernel_seconds = 0.0


def record_replay_chunk(count, bars, total_bars, seconds, *, eligible=True):
    """Observe completed production dispatches; never launch calibration work."""
    samples = _REPLAY_SAMPLES.get()
    if (
        samples is not None and count > 0 and bars > 0 and total_bars > 0
        and math.isfinite(seconds) and seconds > 0
    ):
        samples.kernel_seconds += seconds
        if eligible:
            samples.append((count, seconds * total_bars / bars, seconds))


def is_auto(value):
    return value is None or (isinstance(value, str) and value.strip().lower() == "auto")


class BatchController:
    """Bounded hill climbing over completed work, with median smoothing.

    An optional ``growth_limit`` callback caps the next growth trial. It does
    not replace the physical ceiling or the no-argument ``can_grow`` guard.
    A long window can finish with fewer sustained, expensive observations;
    callers that omit it retain the normal sample and duration requirements.
    Largest-count comparisons require a measured change in dispatch capacity
    before accepting a new width. Repeatable-width trials require at least two
    warm observations at their proposed width unless CUDA max qualifies a single
    full replay meeting the duration floor.
    """

    def __init__(
        self,
        ceiling,
        initial,
        *,
        save=lambda *args: None,
        can_grow=lambda: True,
        growth_limit=None,
        can_trial=lambda: True,
        allow_partial_batches=False,
        window_samples=None,
        min_seconds=None,
        rate_aggregation="median",
        long_window_samples=None,
        long_window_seconds=None,
        shrink_min_rate_ratio=0.98,
        growth_min_rate_ratio=1.05,
        require_repeatable_width=False,
        probe_inner_growth=False,
        cuda_max_growth=False,
    ):
        window_samples = WINDOW if window_samples is None else window_samples
        min_seconds = MIN_SECONDS if min_seconds is None else min_seconds
        if type(window_samples) is not int or window_samples < 1:
            raise ValueError("batch evidence samples must be a positive integer")
        if (isinstance(min_seconds, bool) or not isinstance(min_seconds, (int, float))
                or not math.isfinite(min_seconds) or min_seconds < 0):
            raise ValueError("batch evidence duration must be finite and non-negative")
        if not isinstance(rate_aggregation, str) or rate_aggregation not in {"median", "per_count", "largest_count"}:
            raise ValueError("batch rate aggregation must be median, per_count or largest_count")
        if require_repeatable_width and rate_aggregation != "per_count":
            raise ValueError("repeatable batch widths require per-count rate aggregation")
        for ratio in (shrink_min_rate_ratio, growth_min_rate_ratio):
            if (isinstance(ratio, bool) or not isinstance(ratio, (int, float))
                    or not math.isfinite(ratio) or ratio <= 0):
                raise ValueError("batch acceptance rate ratios must be positive and finite")
        if growth_limit is not None and not callable(growth_limit):
            raise TypeError("batch growth limit must be callable")
        if (long_window_samples is None) != (long_window_seconds is None):
            raise ValueError("long batch evidence requires both samples and duration")
        if long_window_samples is not None:
            if (type(long_window_samples) is not int
                    or not 1 <= long_window_samples <= window_samples):
                raise ValueError("long batch evidence samples must fit the evidence window")
            if (isinstance(long_window_seconds, bool)
                    or not isinstance(long_window_seconds, (int, float))
                    or not math.isfinite(long_window_seconds)
                    or long_window_seconds < min_seconds):
                raise ValueError("long batch evidence duration must be finite and at least the minimum")
        self.ceiling = max(1, int(ceiling))
        self.width = max(1, min(int(initial), self.ceiling))
        self.save = save
        self.can_grow = can_grow
        self.growth_limit = growth_limit
        self.can_trial = can_trial
        self.allow_partial_batches = allow_partial_batches
        self.cuda_max_growth = cuda_max_growth
        self.cuda_upper = None
        self.window_samples = window_samples
        self.min_seconds = min_seconds
        self.rate_aggregation = rate_aggregation
        self.require_repeatable_width = require_repeatable_width
        self.probe_inner_growth = probe_inner_growth
        self.single_full_window = False
        self.shrink_min_rate_ratio = float(shrink_min_rate_ratio)
        self.growth_min_rate_ratio = float(growth_min_rate_ratio)
        self.long_window_samples = long_window_samples
        self.long_window_seconds = long_window_seconds
        self.last_window_rate = None
        self.last_window_actual_rate = None
        self.last_comparison_count = None
        self.last_comparison_samples = None
        self.last_comparison_frequency = None
        self.last_comparison_shape_rate = None
        self.samples = deque(maxlen=window_samples)
        self._replay_durations = deque(maxlen=window_samples)
        # Only execution tuning groups actual integer batch sizes. Frequencies
        # cover the complete window; retained durations stay bounded per count.
        self._durations_by_count = {}
        self._count_frequencies = {}
        self.seconds = 0.0
        self.seen = set()
        self.baseline = None
        self._retry_growth_width = None
        self._trial_is_growth_retry = False
        self.direction = -1 if self.width == self.ceiling else 1
        self.cooldown = 0

    def _comparison_tokens(self, prefix=""):
        if self.rate_aggregation != "largest_count" and not self.require_repeatable_width:
            return []
        return [
            f"rate_aggregation={self.rate_aggregation}",
            f"{prefix}comparison_count={self.last_comparison_count}",
            f"{prefix}comparison_samples={self.last_comparison_samples}",
            f"{prefix}comparison_frequency={self.last_comparison_frequency}",
        ]

    @property
    def full_width_evidence(self):
        return self.last_comparison_count == self.width and (
            self.single_full_window or self.last_comparison_frequency >= 2
        )

    def _bounded_growth(self, trial):
        if self.growth_limit is None:
            return trial
        limit = self.growth_limit()
        if type(limit) is not int or limit < 1:
            raise ValueError("batch growth limit must be a positive integer")
        return max(self.width, min(trial, limit))

    def refine_cuda(self, best, upper):
        """Use the accepted baseline's admission budget, never a failed trial's rate."""
        rollback = self.width > best[0]
        self.width, rate = best
        self.baseline = None
        self._retry_growth_width = None
        self.cuda_upper = upper
        trial = (self.width + upper) // 2
        # On rollback the same baseline already admitted the larger endpoint.
        # A newly accepted or remeasured baseline needs a fresh producer limit.
        if not rollback:
            trial = self._bounded_growth(trial)
        if upper - self.width <= CUDA_GROWTH_RESOLUTION or trial == self.width:
            self.cuda_upper = None
            self.direction = -1
            self.cooldown = 3
        elif self.can_trial() and self.can_grow():
            self._start_trial(trial, rate)

    def observe(self, count, seconds, *, evidence_seconds=None, cold=None) -> bool | None:
        """Return None for ignored work, False for pending evidence, True for a consumed window."""
        # Callers can require full batches. The async service learns actual
        # dispatch shapes, including warm partial request cohorts.
        if (not 1 <= count <= self.width
                or (not self.allow_partial_batches and count != self.width)
                or not math.isfinite(seconds) or seconds <= 0):
            return
        if cold is not None and type(cold) is not bool:
            raise TypeError("batch compilation evidence must be a boolean or None")
        new_count = count not in self.seen
        self.seen.add(count)
        # Explicit evidence identifies actual compiled feature variants. Legacy
        # callers without that evidence retain first-use rejection per count.
        if cold is True or (cold is None and new_count):
            return
        self.samples.append(count / seconds)
        self._replay_durations.append(seconds)
        if self.rate_aggregation in {"per_count", "largest_count"}:
            durations = self._durations_by_count.get(count)
            if durations is None:
                durations = self._durations_by_count[count] = deque(maxlen=self.window_samples)
            durations.append(seconds)
            self._count_frequencies[count] = self._count_frequencies.get(count, 0) + 1
        self.seconds += seconds if evidence_seconds is None else evidence_seconds
        complete = len(self.samples) >= self.window_samples and self.seconds >= self.min_seconds
        long_complete = (self.long_window_samples is not None
                         and len(self.samples) >= self.long_window_samples
                         and self.seconds >= self.long_window_seconds
                         # A lone scheduling stall cannot make an otherwise
                         # fast workload consume its smoothing window early.
                         and statistics.median(self._replay_durations)
                         >= self.long_window_seconds / self.long_window_samples)
        # Keep the stock smoothing and repeatability checks for mixed/partial windows.
        single_full = (self.cuda_max_growth and count == self.width
                       and len(self.samples) == 1 and self.seconds >= self.min_seconds)
        self.single_full_window = single_full
        if not (single_full or complete or long_complete):
            return False
        if self.rate_aggregation in {"per_count", "largest_count"}:
            candidates = sum(count * frequency for count, frequency in self._count_frequencies.items())
            duration = math.fsum(statistics.median(self._durations_by_count[count]) * frequency
                                 for count, frequency in self._count_frequencies.items())
            actual_rate = candidates / duration
            rate = actual_rate
            if self.rate_aggregation == "largest_count" or self.require_repeatable_width:
                # Keep the fullest actual shape visible even when the decision
                # rate combines the measured counts across the window.
                count = max(self._durations_by_count)
                durations = self._durations_by_count[count]
                self.last_comparison_shape_rate = count / statistics.median(durations)
                if self.rate_aggregation == "largest_count":
                    rate = self.last_comparison_shape_rate
                self.last_comparison_count = count
                self.last_comparison_samples = len(durations)
                self.last_comparison_frequency = self._count_frequencies[count]
        else:
            rate = actual_rate = statistics.median(self.samples)
        self.last_window_rate = rate
        self.last_window_actual_rate = actual_rate
        evidence_seconds = self.seconds
        count_frequencies = self._count_frequencies
        self.samples.clear()
        self._replay_durations.clear()
        self._durations_by_count.clear()
        self._count_frequencies = {}
        self.seconds = 0.0
        if self.baseline is not None:
            old_width, old_rate = self.baseline
            self.baseline = None
            shrinking = self.width < old_width
            # Callers may require throughput preservation in both directions;
            # generic tuning retains its legacy plateau/growth thresholds.
            ratio = self.shrink_min_rate_ratio if shrinking else self.growth_min_rate_ratio
            effective = True
            # An intermediate probe gets one evidence window before
            # reversing on failure, even if it did not fill its width.
            final_growth_probe = self.probe_inner_growth and self._trial_is_growth_retry
            if self.require_repeatable_width:
                effective = single_full or count_frequencies.get(self.width, 0) >= 2
                if not effective and not shrinking and not final_growth_probe:
                    # An underfilled trial can identify a feasible intermediate
                    # probe. Accept it only after it has its own warm window.
                    self._retry_growth_width = max(
                        (count for count, frequency in count_frequencies.items()
                         if old_width < count < self.width and frequency >= 2),
                        default=None,
                    )
            elif self.rate_aggregation == "largest_count":
                # A narrower trial must actually reach its new cap. A wider
                # trial must dispatch more rows than the old cap allowed.
                effective = (self.last_comparison_count == self.width if shrinking
                             else self.last_comparison_count > old_width)
            accepted = effective and rate >= old_rate * ratio
            if accepted:
                log_tokens("GPU auto-tune accepted |", [
                    f"batch={self.width}", f"candidates/s={rate:.3f}",
                    f"previous_candidates/s={old_rate:.3f}",
                    ("reason=smaller_plateau" if self.width < old_width and ratio < 1.0 else
                     "reason=throughput_preserved" if rate == old_rate else "reason=throughput_gain"),
                    *self._comparison_tokens(),
                ])
                self.save(self.width, rate, evidence_seconds)
                if self.cuda_upper is not None and not shrinking:
                    self.refine_cuda((self.width, rate), self.cuda_upper)
                    return True
                self.cooldown = 1
            else:
                log_tokens("GPU auto-tune retained |", [
                    f"batch={old_width}", f"trial_batch={self.width}",
                    f"candidates/s={old_rate:.3f}", f"trial_candidates/s={rate:.3f}",
                    "reason=insufficient_gain" if effective else "reason=width_effect_unobserved",
                    *self._comparison_tokens("trial_"),
                ])
                if self.cuda_max_growth and not shrinking and effective:
                    self.refine_cuda((old_width, old_rate), self.width)
                    return True
                if self.cuda_upper is not None and not effective:
                    # A partial probe is not evidence against the wider batch.
                    # Keep its observed demand bound, without retrying it forever.
                    self.cuda_upper = None
                midpoint = (old_width + self.width) // 2
                if (self.probe_inner_growth and not final_growth_probe and effective and midpoint > old_width
                        and self.last_comparison_count == self.width):
                    self._retry_growth_width = midpoint
                elif effective or final_growth_probe:
                    self.direction *= -1
                self.width = old_width
                self.cooldown = 3
            return True
        self.save(self.width, rate, evidence_seconds)
        if self.cuda_upper is not None:
            # Give a deferred midpoint one complete baseline window to resume.
            # Otherwise release peer suppression and try a smaller allocation.
            if self.full_width_evidence:
                self.refine_cuda((self.width, rate), self.cuda_upper)
                if self.baseline is not None or self.cuda_upper is None:
                    return True
            self.cuda_upper = None
            self.direction = -1
        if self.cooldown:
            self.cooldown -= 1
            return True
        if not self.can_trial():
            return True
        growth = self.width * 2
        if self.cuda_max_growth and self.width >= 4096:
            growth = self.width + 2048
        trial = (
            min(self.ceiling, growth) if self.direction > 0 else max(1, self.width // 2)
        )
        if trial > self.width and self._retry_growth_width is not None:
            trial = min(trial, self._retry_growth_width)
        if trial == self.width:
            self.direction *= -1
            self.cooldown = 1
            return True
        if trial > self.width:
            trial = self._bounded_growth(trial)
        if self.direction > 0 and (trial == self.width or not self.can_grow()):
            if not self.allow_partial_batches or self.width == 1:
                self.cooldown = 1
                return True
            # A bounded producer may never queue enough work for growth. Try a
            # smaller allocation using subsequent real requests instead.
            trial = max(1, self.width // 2)
        if ((self.rate_aggregation == "largest_count" or self.require_repeatable_width)
                and self.last_comparison_count <= trial < self.width):
            # Wait for a warm batch that the narrower width would split.
            # Below the ceiling, give returning demand a chance to grow.
            self.direction = 1 if self.width < self.ceiling else -1
            return True
        self._start_trial(trial, rate)
        return True

    def _start_trial(self, trial, rate):
        self.direction = -1 if trial < self.width else 1
        self.baseline = (self.width, rate)
        self._trial_is_growth_retry = trial > self.width and self._retry_growth_width is not None
        self.width = trial
        self._retry_growth_width = None
        log_tokens("GPU auto-tune trial |", [
            f"batch={trial}", f"previous={self.baseline[0]}",
            f"rolling_candidates/s={rate:.3f}", "reason=throughput_probe",
            *self._comparison_tokens("baseline_"),
        ])


class ReplayScratchLimit(MemoryError):
    """An admitted shape can be narrowed before candidate allocation or replay."""

    def __init__(self, attempted, limit, *, device):
        self.limit = limit
        super().__init__(
            f"{device} replay scratch admits {limit} of {attempted} candidates after compilation"
        )


class CudaReplayScratchLimit(ReplayScratchLimit):
    def __init__(self, attempted, limit):
        super().__init__(attempted, limit, device="CUDA")


def history_dispatch_ceiling(proxy, ceiling):
    """Bound replay plus reduction history before claiming an outer request batch."""
    single = getattr(proxy, "runner", None)
    fused = getattr(proxy, "fused_runner", None)
    runners = ([single] if single is not None else [fused] if fused is not None
               else list(getattr(proxy, "runners", {}).values()))
    for runner in runners:
        if getattr(runner, "mps_max_scratch_policy", False):
            # Metal admits the exact compiled shape against live headroom.
            # A prior replay's allowance cannot cap a new admission request.
            continue
        batch_limit = getattr(runner, "_history_batch_limit", None)
        if batch_limit is not None:
            ceiling = min(ceiling, max(1, batch_limit()))
            continue
        history_size = getattr(runner, "_history_bytes_per_candidate", None)
        history_bytes = history_size() if history_size is not None else 0
        if history_bytes:
            ceiling = min(ceiling, max(1, runner.hsl_scratch_budget_bytes // history_bytes))
    return ceiling


def cuda_history_budget(runner, free, total, *, owners=1, max_throughput=False):
    """Bound one new replay owner's histories and shared reduction workspace.

    Immutable market tensors are already resident when free VRAM is sampled.
    Directional owners share the allowance because both can retain scratch.
    """
    if max_throughput:
        from optimization.gpu.residency import CudaReplayMemoryPressure, cuda_max_vram_reserve_bytes

        reserve = cuda_max_vram_reserve_bytes(total)
    else:
        reserve = max(1024**3, int(total * 0.2))
    minimum = runner._history_batch_bytes(1)
    if minimum == 0:
        return runner.hsl_scratch_budget_bytes
    if max_throughput:
        allowance = (free - reserve) // owners
        if minimum > allowance:
            raise CudaReplayMemoryPressure(
                "CUDA replay history and workspace exceed available VRAM above the max-mode reserve"
            )
        return allowance
    if minimum > free // owners:
        raise MemoryError("CUDA replay history and workspace exceed available VRAM")
    allowance = (free - reserve if free - reserve >= minimum * owners
                 else int(free * 0.35)) // owners
    # This is an allowance, not an allocation. Keep room for factual-history
    # growth within this owner; dispatch demand bounds actual lazy allocation.
    return max(minimum, allowance)


def proxy_batches(proxy, candidates, ceiling, *, end_step=None, clock=None):
    """Bound physical replay histories; service scheduling owns adaptive width.

    Direct replay callers share the same history budget. No hidden tuner,
    calibration replay, hardware cache or search state lives in this iterator.
    """
    width = history_dispatch_ceiling(proxy, ceiling)
    for start in range(0, len(candidates), width):
        yield start, candidates[start:start + width]
