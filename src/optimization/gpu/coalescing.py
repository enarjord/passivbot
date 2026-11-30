"""Run-local queue coalescing from arrival cadence and successful work.

Only the service owns this advisory state. No device, candidate scoring, search
policy or checkpoint state belongs here; losing the observations changes timing.
The caller serializes access with its admission/queue condition.
"""

from collections import deque
from dataclasses import dataclass, field
import math


@dataclass
class _Stream:
    last_arrival: float | None = None
    gaps: deque = field(default_factory=lambda: deque(maxlen=32))
    burst_gaps: deque = field(default_factory=lambda: deque(maxlen=16))
    burst_gap_seen: bool = False
    burst_count: int = 0
    seen_counts: set[int] = field(default_factory=set)
    replay_seconds: float | None = None


class BatchCoalescer:
    minimum_delay = 0.005
    maximum_delay = 0.5
    cold_active_idle = 0.025
    active_jitter_fraction = 0.05
    active_jitter_max = 0.05
    cold_preparing_delay = 60.0
    maximum_preparing_delay = 300.0

    def __init__(self):
        self._streams: dict[str, _Stream] = {}

    def arrived(self, dataset_id, now, *, active):
        stream = self._streams.get(dataset_id)
        if stream is None:
            stream = self._streams[dataset_id] = _Stream()
        # Exclude gaps between completed cohorts or unrelated idle periods.
        # Accepted requests in one CPU preparation burst can be nearly adjacent.
        if active and stream.last_arrival is not None and now > stream.last_arrival:
            gap = now - stream.last_arrival
            stream.gaps.append(gap)
            # Retain recent inter-burst pauses separately so dense intra-burst
            # submissions cannot evict them from the 32-sample gap window.
            if gap >= self.minimum_delay:
                stream.burst_gaps.append(gap)
                stream.burst_gap_seen = True
        stream.burst_count = stream.burst_count + 1 if active else 1
        stream.last_arrival = now

    def observe(self, dataset_id, count, seconds):
        if type(count) is not int or count < 1 or not math.isfinite(seconds) or seconds <= 0:
            return
        stream = self._streams[dataset_id]
        # Scheduling can use the first completed replay, including its setup:
        # overestimating cost only extends a bounded producer allowance. New
        # integer counts do not imply compilation of a new feature variant.
        stream.seen_counts.add(count)
        stream.replay_seconds = (
            seconds if stream.replay_seconds is None
            else stream.replay_seconds * 0.8 + seconds * 0.2
        )
        if not stream.burst_gap_seen and stream.burst_gaps:
            stream.burst_gaps.popleft()
        stream.burst_gap_seen = False

    def deadline(self, dataset_id, started):
        stream = self._streams[dataset_id]
        if stream.replay_seconds is None or len(stream.gaps) < 3:
            if (
                stream.last_arrival is not None
                and stream.last_arrival != started
                and (stream.last_arrival > started or stream.burst_count > 1)
            ):
                ceiling = (
                    self.maximum_delay
                    if stream.replay_seconds is None
                    else min(self.maximum_delay, max(self.minimum_delay, stream.replay_seconds))
                )
                idle = min(
                    ceiling,
                    self.cold_active_idle
                    if stream.replay_seconds is None
                    else max(
                        self.minimum_delay,
                        min(self.active_jitter_max, stream.replay_seconds * self.active_jitter_fraction),
                    ),
                )
                return min(started + ceiling, stream.last_arrival + idle)
            return started + self.minimum_delay
        ceiling = min(self.maximum_delay, max(self.minimum_delay, stream.replay_seconds))
        # A high quantile sees gaps between CPU preparation bursts instead of
        # treating their near-zero intra-burst gaps as the whole arrival cadence.
        gaps = sorted(stream.gaps)
        gap = gaps[math.ceil(len(gaps) * 0.9) - 1]
        if stream.burst_gaps:
            burst = sorted(stream.burst_gaps)
            gap = max(gap, burst[math.ceil(len(burst) * 0.9) - 1])
        idle = min(ceiling, max(self.minimum_delay, gap * 2.0))
        if (
            stream.last_arrival is not None
            and (stream.last_arrival > started or stream.burst_count > 1)
        ):
            jitter_floor = min(
                self.active_jitter_max,
                stream.replay_seconds * self.active_jitter_fraction,
            )
            idle = min(ceiling, max(idle, jitter_floor))
        # Keep a hard accumulation bound even while arrivals continue. Stop early
        # after a stream stalls, or when work already waited through another replay.
        return min(started + ceiling, stream.last_arrival + idle)

    def preparing_deadline(self, dataset_id, started):
        """Accumulate declared CPU production within an absolute cost allowance.

        The producer hint survives individual CPU preparation/collection pauses;
        an arrival-gap heuristic must not contradict that readiness declaration.
        Neither arrivals nor readiness updates restart the absolute deadline, so
        even an abandoned hint expires. Before any completed work, an explicit
        producer hint receives a finite startup allowance.
        """
        stream = self._streams[dataset_id]
        if stream.replay_seconds is None:
            return started + self.cold_preparing_delay
        allowance = min(self.maximum_preparing_delay,
                        max(self.minimum_delay, stream.replay_seconds * 1.5))
        return started + allowance
