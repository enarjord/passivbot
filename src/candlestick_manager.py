"""
CandlestickManager: lightweight 1m OHLCV manager with gap standardization.

This module provides a minimal, self-contained implementation tailored to the
unit tests in tests/test_candlestick_manager.py while following the requested
API and data format. It focuses on:

- UTC millisecond timestamps and structured NumPy dtype for candles
- Gap standardization with synthesized zero-candles (not persisted)
- Inclusive range selection with minute alignment
- Latest EMA for close/volume/log range computed lazily from cached candles
- Shard saving with atomic write and index.json maintenance

Example
-------
>>> from candlestick_manager import CandlestickManager, ONE_MIN_MS
>>> cm = CandlestickManager(exchange=None, exchange_name="demo")
>>> # Preload some candles directly into cache (ts, o, h, l, c, bv)
>>> import time, numpy as np
>>> now = int(time.time() * 1000)
>>> base = _floor_minute(now) - 5 * ONE_MIN_MS
>>> arr = np.array([
...     (base + i * ONE_MIN_MS, 1+i, 1+i, 1+i, 1+i, float(i)) for i in range(5)
... ], dtype=CANDLE_DTYPE)
>>> cm._cache["FOO/USDT"] = arr
>>> import asyncio
>>> asyncio.run(cm.get_latest_ema_close("FOO/USDT", span=5))
1.0
"""

from __future__ import annotations

import asyncio
from array import array
from bisect import bisect_left, bisect_right
from collections.abc import MutableSequence
import calendar
import errno
import hashlib
import heapq
import inspect
import json
import logging
import math
import os
import re
import shutil
import sys

import time
import zlib
import atexit
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from uuid import uuid4
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    BinaryIO,
    Callable,
    Dict,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Tuple,
    TypedDict,
    TYPE_CHECKING,
)
import threading
from collections import OrderedDict, deque

if TYPE_CHECKING:
    import aiohttp

import warnings
from datetime import datetime, timezone

import numpy as np
import portalocker  # type: ignore
from ccxt.base.errors import RateLimitExceeded

try:
    import passivbot_rust as pbr
except ImportError:  # pragma: no cover - editable source-only tooling fallback
    pbr = None

_RUST_EMA_LAST = getattr(pbr, "ema_last", None) if pbr is not None else None
_RUST_LOG_RANGE_STATE = getattr(pbr, "log_range_ema_state", None)

from legacy_data_migrator import (
    normalize_ccxt_volume_to_base,
)
import live.ema_timing as ema_timing
from candle_index import FORMAT, MARKER, CandleIndexError, encode_gaps, load_index
from candle_shard_io import load_candle_array
from live.diagnostic_safety import bounded_exception_type
from utils import (
    FIRST_OHLCV_TIMESTAMPS_CACHE_VERSION,
    exchange_name_aliases,
    symbol_to_coin,
)

# Suppress portalocker's "timeout has no effect in blocking mode" warning
warnings.filterwarnings(
    "ignore", message="timeout has no effect in blocking mode", module="portalocker"
)

# ----- Constants and dtypes -----

ONE_MIN_MS = 60_000
_LIVE_1M_FINALIZATION_GRACE_MS = 2_000
_EMPTY_MINUTE_POLL_MS = 2_000
_RMS_EMA_METRICS = {
    "current": "signed_rms_directionality_current",
    "forager": "signed_rms_directionality",
}


class _RmsEmaMemo(NamedTuple):
    value: float
    source_end: int
    cutoff: int
    unverified_minutes: int
    # Input provenance of the replayed window. Defaults describe a complete
    # exact window, so only best-effort windows need to set them.
    window_closes: int = 0
    ideal_closes: int = 0
    synthetic_15m_minutes: int = 0
    synthetic_1h_minutes: int = 0
    remote_attempted: bool = False

    @property
    def coarse_dependent(self) -> bool:
        return bool(
            self.synthetic_15m_minutes
            or self.synthetic_1h_minutes
            or self.window_closes < self.ideal_closes
        )

    @property
    def degraded(self) -> bool:
        return bool(self.unverified_minutes or self.coarse_dependent)


class _RmsSeries(NamedTuple):
    """One RMS read's close rows with their contiguous-run index."""

    rows: np.ndarray
    ts: np.ndarray
    unverified: Optional[np.ndarray]
    missing_prefix: Optional[np.ndarray]
    run_starts: np.ndarray
    stops: np.ndarray
    stop_ages: np.ndarray
    # Source timeframe minutes per row: 1 for exact or bridged 1m rows.
    sources: np.ndarray


# Coarse tiers used to supplement missing RMS history, finest first.
_RMS_SUPPLEMENT_TIMEFRAMES = frozenset({"1m", "15m", "1h"})
_RMS_SUPPLEMENT_COARSE_TIERS = (("15m", 15), ("1h", 60))
_RMS_SUPPLEMENT_COARSE_TF_MS = frozenset({15 * ONE_MIN_MS, 60 * ONE_MIN_MS})
# Coarse supplement buckets are historical; refetch them remotely at most this often.
_RMS_SUPPLEMENT_REMOTE_INTERVAL_MS = 15 * ONE_MIN_MS
_RMS_SUPPLEMENT_ATTEMPT_CACHE_CAP = 2048
# A replay needs at least one return.
_RMS_MIN_BEST_EFFORT_CLOSES = 2


def _rms_directionality_score(closes: list[float], span: float, count: int) -> float:
    """Replay closes through Rust's RMS estimator with short-window bias correction.

    Unpadded full windows (``len(closes) == count``) return Rust's result
    bit-identically. When front-padding with the first close is required
    (``len(closes) < count``), the zero-seeded EMA weight sum over ``k``
    available returns is ``1 - (1 - alpha)^k``, which attenuates ``abs(score)``
    by ``sqrt(1 - (1 - alpha)^k)``. Dividing by that exact closed-form factor
    restores scale parity with full windows (e.g. a 2-close constant trend
    scores ±1.0 just like a full-window constant trend) while keeping flat
    closes at 0.0 and clamping to ``[-1.0, 1.0]``.
    """
    available = len(closes)
    padded = [closes[0]] * (count - available) + closes if available < count else closes
    raw = pbr.calc_signed_rms_directionality(padded, span)
    if available >= count or raw == 0.0:
        return raw
    k = available - 1
    alpha = 2.0 / (span + 1.0)
    if alpha >= 1.0:
        return raw
    weight_sum = -math.expm1(k * math.log1p(-alpha))
    if weight_sum <= 0.0:
        return raw
    return max(-1.0, min(1.0, raw / math.sqrt(weight_sum)))


def merge_minute_spans(
    spans: Iterable[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    merged: List[Tuple[int, int]] = []
    for span_start, span_end in sorted(
        (int(a), int(b)) for a, b in spans if int(a) <= int(b)
    ):
        if merged and span_start <= merged[-1][1] + ONE_MIN_MS:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], span_end),
            )
        else:
            merged.append((span_start, span_end))
    return merged


@dataclass
class _CandlePoll:
    """Evidence from one paginated request under its symbol/timeframe lock."""

    start: int
    end_exclusive: int
    ordinary: bool
    # A short response can cover less than the attempted page. Only the
    # checked prefix can support reuse or a freshness checkpoint.
    attempted_ranges: list[tuple[int, int]] = field(default_factory=list)
    checked_until: Optional[int] = None
    rejected: bool = False
    empty_at_ms: Optional[int] = None
    charged: list[tuple[int, int]] = field(default_factory=list)

    def record_page(self, since: int, end_exclusive: int, step: int) -> None:
        """Combine adjacent or overlapping requests, preserving cursor jumps."""
        lo, hi = max(self.start, since), end_exclusive - step
        if lo > hi:
            return
        if self.attempted_ranges and lo <= self.attempted_ranges[-1][1] + step:
            start, end = self.attempted_ranges[-1]
            self.attempted_ranges[-1] = (start, max(end, hi))
        else:
            self.attempted_ranges.append((lo, hi))

    def attempted_parts(self, start: int, end: int) -> list[tuple[int, int]]:
        """Clip retry evidence to requested pages, including single-range readers."""
        start = max(start, self.start)
        if start > end:
            return []
        if not self.attempted_ranges:
            return [(start, end)]
        return [
            (max(start, lo), min(end, hi)) for lo, hi in self.attempted_ranges
            if lo <= end and hi >= start
        ]


@dataclass
class HeldHourTurn:
    """One bundle's native tail read. Older holes can use the remaining budget later."""

    symbol: str
    start_ts: int
    end_ts: int
    tail_only: bool = True
    generation: int = 0
    attempted_start: Optional[int] = None


@dataclass
class CandidateProbe:
    """One surface turn. Attempted ranges pace work and never imply coverage."""

    charge: Callable[[], None]
    attempted: bool = False
    attempted_ranges: list[Tuple[int, int]] = field(default_factory=list)


class CandidateBudgetExhausted(Exception):
    """No refresh token remained when the first request became due."""


class _NativeGapRetry(NamedTuple):
    start: int
    end: int
    retry_at: int
    prefix_retry_at: int = 0
    background: bool = False


class _NativeRangeMemo(NamedTuple):
    rows: np.ndarray
    signature: Optional[tuple]


# High-volume storage and fetch diagnostics are emitted at TRACE.
_CANDLE_TRACE_EVENTS = frozenset({
    "disk_load_done",
    "disk_load_plan",
    "disk_load_progress",
    "get_candles_check_refresh",
    "get_candles_present_decision",
    "ccxt_fetch_ohlcv",
    "ccxt_fetch_ohlcv_ok",
    "ccxt_fetch_paginated_done",
    "ccxt_fetch_progress",
    "fetch_lock_acquired",
    "fetch_lock_reentrant",
    "get_candles_present_inner",
    "historical_missing_spans",
    "index_cached",
    "index_rebuild_range",
    "index_reload",
    "large_span_check",
    "large_span_needs_gap_fill",
    "legacy_index_built",
    "load_from_disk",
    "refresh_fetch",
    "refresh_skip_since",
    "runtime_synthetic_gap_materialized",
    "ttl_bypass_missing_coverage",
    "ttl_skip_trailing_present_gap",
})

_LOCK_TIMEOUT_SECONDS = 10.0
_REMOTE_FETCH_ERROR_TYPE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")
_REMOTE_FETCH_SENSITIVE_ERROR_TYPE_RE = re.compile(
    r"(?i)(?:api_?key|apikey|authorization|cookie|passphrase|password|private_?key|"
    r"privatekey|secret|signature|token|wallet_?address|walletaddress)"
)
_REMOTE_FETCH_PARAM_KEYS_MAX = 32


def _bounded_remote_fetch_param_keys(value: Any) -> list[str]:
    if isinstance(value, dict):
        values = value.keys()
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        return []
    keys = []
    for key in values:
        if isinstance(key, str) and 0 < len(key) <= 80 and key.isascii():
            keys.append(key)
    return sorted(set(keys))[:_REMOTE_FETCH_PARAM_KEYS_MAX]


def _bounded_remote_fetch_error_type(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not _REMOTE_FETCH_ERROR_TYPE_RE.fullmatch(value)
        or _REMOTE_FETCH_SENSITIVE_ERROR_TYPE_RE.search(value)
    ):
        return "Error"
    return value


def _remote_fetch_url_hash(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sanitize_remote_fetch_diagnostic(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Return the callback-safe projection of a remote-fetch diagnostic payload."""
    data = dict(payload)
    data.pop("error", None)
    data.pop("error_repr", None)

    raw_url = data.pop("url", None)
    url_hash = _remote_fetch_url_hash(raw_url) if raw_url is not None else None
    if url_hash is None:
        candidate_hash = data.get("url_hash")
        if isinstance(candidate_hash, str) and re.fullmatch(r"[0-9a-f]{64}", candidate_hash):
            url_hash = candidate_hash
    if url_hash is not None:
        data["url_hash"] = url_hash
    else:
        data.pop("url_hash", None)

    raw_params = data.pop("params", None)
    param_keys = _bounded_remote_fetch_param_keys(
        raw_params if isinstance(raw_params, dict) else data.pop("param_keys", None)
    )
    if param_keys:
        data["param_keys"] = param_keys
    else:
        data.pop("param_keys", None)

    if "error_type" in data:
        data["error_type"] = _bounded_remote_fetch_error_type(data["error_type"])
    if "budget_expired" in data and not isinstance(data["budget_expired"], bool):
        data.pop("budget_expired", None)
    return data


class OhlcvFetchError(RuntimeError):
    """Raised when a remote OHLCV fetch exhausts retries without a successful response."""


class OhlcvFetchCooldown(OhlcvFetchError):
    """An overlapping REST fetch recently failed and is waiting to retry."""


class OhlcvTerminalEmptyPage(OhlcvFetchError):
    """Raised when pagination reaches a terminal empty page after fetching rows."""

    def __init__(
        self,
        message: str,
        *,
        partial_rows: np.ndarray,
        terminal_start_ts: int,
        requested_end_ts: int,
        pages: int,
    ) -> None:
        super().__init__(message)
        self.partial_rows = partial_rows
        self.terminal_start_ts = int(terminal_start_ts)
        self.requested_end_ts = int(requested_end_ts)
        self.pages = int(pages)


_LOCK_STALE_SECONDS = 180.0
_INDEX_LOCK_CONTENTION_ERRORS = (portalocker.exceptions.LockException, BlockingIOError)
_LOCK_CONTENTION_ERRNOS = (
    frozenset({errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES})
    if os.name == "nt"
    else frozenset({errno.EAGAIN, errno.EWOULDBLOCK})
)
_EMPTY_REFRESH_CHECKPOINT_LOCK_ATTEMPTS = 3
_EMPTY_REFRESH_CHECKPOINT_LOCK_RETRY_BASE_SECONDS = 0.01


def _is_index_lock_contention(exc: BaseException) -> bool:
    """Return True only when a lock-acquisition failure represents peer contention.

    Portalocker wraps arbitrary ``flock`` OS errors (such as ``EIO``) inside
    ``AlreadyLocked`` -> ``LockException``. Inspect wrapped ``OSError`` causes
    so real storage/filesystem errors always propagate instead of being masked.
    """
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    saw_os_errno = False
    matched_contention_errno = False
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if isinstance(current, OSError) and current.errno is not None:
            saw_os_errno = True
            if current.errno in _LOCK_CONTENTION_ERRNOS:
                matched_contention_errno = True
            else:
                return False
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
        for arg in getattr(current, "args", ()):
            if isinstance(arg, BaseException):
                stack.append(arg)
    if matched_contention_errno:
        return True
    return not saw_os_errno and isinstance(
        exc, (portalocker.exceptions.AlreadyLocked, BlockingIOError)
    )


def _stage_candle_index(path: str, payload: bytes) -> str:
    """Write a private staging file without acquiring locks or publishing it."""
    staged = os.path.join(os.path.dirname(path), f".index-{uuid4().hex}.tmp")
    handle = open(staged, "xb")
    try:
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(staged)
        raise
    return staged


def _log_symbol(symbol: Any) -> str:
    """Return compact symbol labels for operator-facing candle logs."""
    if symbol is None:
        return "unknown"
    sym = str(symbol)
    return symbol_to_coin(sym, verbose=False) or sym


_LOCK_BACKOFF_INITIAL = 0.1
_LOCK_BACKOFF_MAX = 2.0
_GATEIO_RECENT_1M_LIMIT_CANDLES = 9_990
_WEEX_RECENT_OHLCV_LIMIT = 1_000
_WEEX_HISTORICAL_OHLCV_LIMIT = 100
DEFAULT_NATIVE_SPARSE_GAP_TOLERANCE_MINUTES = 120.0


def _ensure_legacy_ohlcv_cache_base(cache_dir: str) -> str:
    """Create the legacy daily-shard cache root, repairing stale symlinks left by v2 migration."""
    cache_base = Path(cache_dir) / "ohlcv"
    try:
        cache_base.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        if cache_base.is_symlink() and not cache_base.exists():
            target = os.readlink(cache_base)
            cache_base.unlink()
            cache_base.mkdir(parents=True, exist_ok=True)
            logging.info(
                "removed dangling legacy OHLCV cache symlink %s -> %s; created local directory",
                cache_base,
                target,
            )
        else:
            raise
    return str(cache_base)

# See: https://github.com/enarjord/passivbot/issues/547
# True if running on Windows (used for file/path compatible names)
windows_compatibility = (
    sys.platform.startswith("win") or os.environ.get("WINDOWS_COMPATIBILITY") == "1"
)


@dataclass
class _LockRecord:
    lock: portalocker.Lock
    count: int
    acquired_at: float
    path: str
    owner_task: Optional[asyncio.Task[Any]]


class GapEntry(TypedDict, total=False):
    """Enhanced gap metadata stored in index.json known_gaps."""

    start_ts: int  # Gap start timestamp (ms)
    end_ts: int  # Gap end timestamp (ms)
    retry_count: int  # Number of fetch attempts (max 3 before marking persistent)
    reason: str  # "auto_detected", "exchange_downtime", "no_archive", "fetch_failed", "manual", "no_trades"
    added_at: int  # Timestamp when gap was first detected (ms)
    last_retry_at: int  # Timestamp of the latest remote attempt for this gap (ms)
    last_contextual_retry_at: int  # Latest KuCoin boundary-proof attempt (ms)


class _GapMetadataDict(dict):
    """Owned JSON record whose mutations invalidate the containing range view."""

    __slots__ = ("_revision", "_canonical_revision", "_canonical")

    def __init__(self, values, revision):
        self._revision = revision
        self._canonical_revision = None
        self._canonical = False
        super().__init__((key, _track_gap_value(value, revision)) for key, value in values.items())

    def is_canonical(self) -> bool:
        """Validate whether a shallow copy is already a detached GapEntry."""
        revision, owned = self._revision
        if not owned:
            return False
        if self._canonical_revision != revision:
            # Require every field explicitly. Legacy defaults can depend on
            # the read's clock, and mutable values need fresh conversion.
            self._canonical = (
                len(self) == 7
                and all(type(key) is str for key in self)
                and type(self.get("start_ts")) is int
                and type(self.get("end_ts")) is int
                and type(self.get("retry_count")) is int
                and type(self.get("reason")) is str
                and type(self.get("added_at")) is int
                and type(self.get("last_retry_at")) is int
                and type(self.get("last_contextual_retry_at")) is int
                and self["start_ts"] <= self["end_ts"]
            )
            self._canonical_revision = revision
        return self._canonical

    def __setitem__(self, key, value):
        self._revision[0] += 1
        super().__setitem__(key, _adopt_gap_value(value, self._revision))

    def __delitem__(self, key):
        self._revision[0] += 1
        super().__delitem__(key)

    def clear(self):
        self._revision[0] += 1
        super().clear()

    def pop(self, *args):
        self._revision[0] += 1
        return super().pop(*args)

    def popitem(self):
        self._revision[0] += 1
        return super().popitem()

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __ior__(self, other):
        self.update(other)
        return self


class _GapMetadataList(list):
    """Owned metadata with revision-bound range and JSON views, never a retry decision."""

    __slots__ = ("_revision", "_range_revision", "_range_index", "_json_revision", "_json")

    def __init__(self, values=(), revision=None):
        self._revision = [0, True] if revision is None else revision
        self._range_revision = None
        self._range_index = None
        self._json_revision = None
        self._json = None
        super().__init__(_track_gap_value(value, self._revision) for value in values)

    def persisted_json(self, *, compress=False) -> str:
        """Return the compact on-disk JSON, reused until any owned record mutates."""
        revision, owned = self._revision
        revision_key = (revision, compress)
        if not owned:
            # An adopted external container can change without a revision bump.
            return _dump_persisted_gaps(self, compress=compress)
        if self._json_revision != revision_key:
            self._json = _dump_persisted_gaps(self, compress=compress)
            self._json_revision = revision_key
        return self._json

    def __setitem__(self, key, value):
        value = ([_adopt_gap_value(item, self._revision) for item in value]
                 if isinstance(key, slice) else _adopt_gap_value(value, self._revision))
        self._revision[0] += 1
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self._revision[0] += 1
        super().__delitem__(key)

    def append(self, value):
        self._revision[0] += 1
        super().append(_adopt_gap_value(value, self._revision))

    def extend(self, values):
        # Materialize first, including self-extension, before changing the list.
        values = [_adopt_gap_value(value, self._revision) for value in values]
        self._revision[0] += 1
        super().extend(values)

    def insert(self, index, value):
        self._revision[0] += 1
        super().insert(index, _adopt_gap_value(value, self._revision))

    def pop(self, index=-1):
        self._revision[0] += 1
        return super().pop(index)

    def remove(self, value):
        self._revision[0] += 1
        super().remove(value)

    def clear(self):
        self._revision[0] += 1
        super().clear()

    def reverse(self):
        self._revision[0] += 1
        super().reverse()

    def sort(self, *args, **kwargs):
        # Even a failed sort may leave the list modified.
        self._revision[0] += 1
        super().sort(*args, **kwargs)

    def __iadd__(self, values):
        self.extend(values)
        return self

    def __imul__(self, count):
        self._revision[0] += 1
        super().__imul__(count)
        return self

    def _build_range_index(self):
        entries = []
        for ordinal, value in enumerate(self):
            try:
                if isinstance(value, dict):
                    first = int(value.get("start_ts", 0))
                    last = int(value.get("end_ts", 0))
                elif isinstance(value, (list, tuple)) and len(value) >= 2:
                    first, last = int(value[0]), int(value[1])
                else:
                    continue
                if first <= last:
                    entries.append((first, last, ordinal, value))
            except Exception:
                continue
        entries.sort(key=lambda entry: entry[0])
        prefix_ends = []
        maximum = None
        for _, last, _, _ in entries:
            maximum = last if maximum is None else max(maximum, last)
            prefix_ends.append(maximum)
        return entries, prefix_ends

    def overlapping_records(self, start, end):
        if self._range_revision != self._revision[0]:
            self._range_index = self._build_range_index()
            self._range_revision = self._revision[0]
        entries, prefix_ends = self._range_index
        matches = []
        for i in range(bisect_left(prefix_ends, int(start)), len(entries)):
            first, last, ordinal, record = entries[i]
            if first > int(end):
                break
            if last >= int(start):
                matches.append((ordinal, record))
        # Preserve source order, including duplicate and nested intervals.
        return [record for _, record in sorted(matches, key=lambda item: item[0])]


class _PackedGaps(MutableSequence):
    """Owned disjoint rows. Exposing a mutable reference ends packed storage."""

    def __init__(self, columns, reasons, orders):
        self._orders = orders
        self._columns = columns
        self._reasons = reasons
        self._mutable = None
        self._serialized = None

    def __len__(self):
        if self._mutable is not None:
            return len(self._mutable)
        return len(self._reasons)

    def _row(self, i):
        starts, ends, retries, added, last, contextual = self._columns
        return dict(start_ts=starts[i], end_ts=ends[i], retry_count=retries[i],
                    reason=self._reasons[i], added_at=added[i], last_retry_at=last[i],
                    last_contextual_retry_at=contextual[i])

    def records(self):
        """For internal reads only. Packed rows are fresh detached dictionaries."""
        if self._mutable is not None:
            return self._mutable
        return (self._row(i) for i in range(len(self)))

    def in_range(self, start, end):
        if self._mutable is not None:
            return _owned_gap_range(self._mutable, start, end)
        starts, ends = self._columns[:2]
        lo = bisect_left(ends, int(start))
        hi = bisect_right(starts, int(end))
        return [self._row(i) for i in range(lo, hi)]

    def persisted_json(self, *, compress=False):
        if self._mutable is not None:
            return self._mutable.persisted_json(compress=compress)
        if self._serialized is None or self._serialized[0] != compress:
            self._serialized = compress, _dump_persisted_gaps(self.records(), compress=compress)
        return self._serialized[1]

    def _materialize(self):
        if self._mutable is None:
            # Preserve insertion order too, including popitem() after a disk load.
            self._mutable = _GapMetadataList(
                {key: row[key] for key in order}
                for row, order in zip(self.records(), self._orders)
            )
            self._orders = None
            self._columns = self._reasons = self._serialized = None
        return self._mutable

    def __getitem__(self, key):
        return self._materialize()[key]

    def __setitem__(self, key, value):
        self._materialize()[key] = value

    def __delitem__(self, key):
        del self._materialize()[key]

    def insert(self, key, value):
        self._materialize().insert(key, value)

    def sort(self, *args, **kwargs):
        self._materialize().sort(*args, **kwargs)

    def __imul__(self, factor):
        self._materialize().__imul__(factor)
        return self

    def __eq__(self, other):
        if isinstance(other, _PackedGaps):
            other = other._materialize()
        return self._materialize() == other


_GAP_COLUMNS = ("start_ts", "end_ts", "retry_count", "added_at", "last_retry_at",
                "last_contextual_retry_at")


def _own_gaps(rows):
    """Pack only newly read or newly merged data, never an externally supplied list."""
    if len(rows) < 256:
        return _GapMetadataList(rows)
    columns = tuple(array("q") for _ in _GAP_COLUMNS)
    pool = {}
    reasons = []
    orders = []
    key_orders = {}
    for row in rows:
        if (type(row) is not dict or len(row) != 7
                or type(row.get("reason")) is not str
                or any(type(row.get(key)) is not int for key in _GAP_COLUMNS)
                or row["start_ts"] > row["end_ts"]
                or (reasons and row["start_ts"] <= columns[1][-1])):
            return _GapMetadataList(rows)
        try:
            for column, key in zip(columns, _GAP_COLUMNS):
                column.append(row[key])
        except OverflowError:
            # JSON and earlier writers allow integers wider than signed 64 bits.
            return _GapMetadataList(rows)
        reasons.append(pool.setdefault(row["reason"], row["reason"]))
        order = tuple(row)
        orders.append(key_orders.setdefault(order, order))
    return _PackedGaps(columns, reasons, orders)


def _owned_gap_range(gaps, start, end):
    if isinstance(gaps, _GapMetadataList) and gaps._revision[1]:
        return gaps.overlapping_records(start, end)
    return gaps


def _adopt_gap_value(value, revision):
    """Preserve inserted aliases; an externally owned container disables reuse."""
    if isinstance(value, (_GapMetadataDict, _GapMetadataList)) and value._revision is revision:
        return value
    if isinstance(value, (dict, list, tuple)):
        revision[1] = False
    return value


def _track_gap_value(value, revision):
    """Detach owned JSON containers and share their mutation revision."""
    if isinstance(value, dict):
        return _GapMetadataDict(value, revision)
    if isinstance(value, list):
        return _GapMetadataList(value, revision)
    if isinstance(value, tuple):
        return tuple(_track_gap_value(item, revision) for item in value)
    return value


_INDEX_JSON_SEPARATORS = (",", ":")


def _compact_persisted_gap(gap):
    """Omit only keys whose read-time default is clock-independent and equal.

    Only complete canonical records are compacted; ``_expand_persisted_gap_defaults``
    restores them exactly on load. Every other record is written unchanged.
    """
    if not isinstance(gap, dict) or len(gap) != 7:
        return gap
    try:
        start_ts = gap["start_ts"]
        end_ts = gap["end_ts"]
        retry_count = gap["retry_count"]
        reason = gap["reason"]
        added_at = gap["added_at"]
        last_retry_at = gap["last_retry_at"]
        contextual = gap["last_contextual_retry_at"]
    except KeyError:
        return gap
    if not (
        type(start_ts) is int
        and type(end_ts) is int
        and type(retry_count) is int
        and type(reason) is str
        and type(added_at) is int
        and type(last_retry_at) is int
        and type(contextual) is int
    ):
        return gap
    out = {
        "start_ts": start_ts,
        "end_ts": end_ts,
        "retry_count": retry_count,
        "reason": reason,
        "added_at": added_at,
    }
    if last_retry_at != added_at:
        out["last_retry_at"] = last_retry_at
    if contextual != 0:
        out["last_contextual_retry_at"] = contextual
    return out


def _expand_persisted_gap_defaults(gaps) -> None:
    """Restore keys omitted by ``_compact_persisted_gap`` in freshly loaded JSON.

    Only a compacted canonical shape is expanded. The restored values equal the
    ``_normalize_gap_entries`` defaults for a record with an integer ``added_at``.
    """
    for gap in gaps:
        if type(gap) is not dict:
            continue
        size = len(gap)
        if size == 7 or size < 5:
            continue
        last_retry_at = gap.get("last_retry_at", None)
        contextual = gap.get("last_contextual_retry_at", None)
        if size != 5 + (last_retry_at is not None) + (contextual is not None):
            continue
        added_at = gap.get("added_at")
        if not (
            type(added_at) is int
            and type(gap.get("start_ts")) is int
            and type(gap.get("end_ts")) is int
            and type(gap.get("retry_count")) is int
            and type(gap.get("reason")) is str
            and (last_retry_at is None or type(last_retry_at) is int)
            and (contextual is None or type(contextual) is int)
        ):
            continue
        if last_retry_at is None:
            gap["last_retry_at"] = added_at
        if contextual is None:
            gap["last_contextual_retry_at"] = 0


def _dump_persisted_gaps(gaps, *, compress=False) -> str:
    raw = json.dumps(
        [_compact_persisted_gap(gap) for gap in gaps],
        sort_keys=True,
        separators=_INDEX_JSON_SEPARATORS,
    )
    return encode_gaps(raw) if compress else raw


def _dump_candle_index(index, *, compress=False) -> bytes:
    """Serialize an index deterministically, reusing an owned gap list's JSON.

    By default equivalent to ``json.dumps(..., sort_keys=True)`` with compact separators
    after applying ``_compact_persisted_gap`` to every ``meta.known_gaps``
    record. The output is also the in-memory comparison identity used by the
    empty-refresh checkpoint.
    """
    meta = index.get("meta") if type(index) is dict else None
    if (
        type(meta) is not dict
        or not isinstance(meta.get("known_gaps"), (list, _PackedGaps))
        or not all(type(key) is str for key in index)
        or not all(type(key) is str for key in meta)
    ):
        if isinstance(meta, dict) and isinstance(meta.get("known_gaps"), _PackedGaps):
            index = {**index, "meta": {**meta, "known_gaps": list(meta["known_gaps"].records())}}
        return json.dumps(index, sort_keys=True, separators=_INDEX_JSON_SEPARATORS).encode("utf-8")

    def dump(value) -> str:
        return json.dumps(value, sort_keys=True, separators=_INDEX_JSON_SEPARATORS)

    gaps = meta["known_gaps"]
    gaps_json = (
        gaps.persisted_json(compress=compress)
        if isinstance(gaps, (_GapMetadataList, _PackedGaps))
        else _dump_persisted_gaps(gaps, compress=compress)
    )
    meta_json = "{" + ",".join(
        f"{dump(key)}:{gaps_json if key == 'known_gaps' else dump(meta[key])}"
        for key in sorted(meta)
    ) + "}"
    if gaps_json.startswith('"'):
        # Older managers require a mapping here. Never let them mistake a
        # compressed string for a sequence of gaps and silently drop proof.
        meta_json = f"[{dump(FORMAT)},{meta_json}]"
    return ("{" + ",".join(
        f"{dump(key)}:{meta_json if key == 'meta' else dump(index[key])}"
        for key in sorted(index)
    ) + "}").encode("utf-8")


class _KnownGapIndex:
    """Read-cohort index preserving ordered, overlapping gap records and clocks."""

    def __init__(self, gaps: List[GapEntry]):
        self.gaps = sorted(gaps, key=lambda gap: int(gap["start_ts"]))
        self.prefix_ends = []
        maximum = None
        for gap in self.gaps:
            end = int(gap["end_ts"])
            maximum = end if maximum is None else max(maximum, end)
            self.prefix_ends.append(maximum)

    def overlapping(self, start: int, end: int):
        # Prefix maxima, rather than individual ends, retain earlier long gaps
        # when metadata contains overlapping ranges.
        for i in range(bisect_left(self.prefix_ends, start), len(self.gaps)):
            gap = self.gaps[i]
            if int(gap["start_ts"]) > end:
                break
            if int(gap["end_ts"]) >= start:
                yield gap


# Maximum fetch attempts before marking gap as persistent
_GAP_MAX_RETRIES = 3
_GAP_PERSISTENT_RETRY_MS = 7 * 24 * 60 * 60 * 1000
_NATIVE_PREFIX_RETRY_MS = 24 * 60 * ONE_MIN_MS
_NATIVE_GAP_RETRY_MS = 5 * ONE_MIN_MS
_NATIVE_GAP_RETRY_CAP = 128
_KUCOIN_CONTEXTUAL_GAP_RETRY_MS = 5 * 60 * 1000
_HYPERLIQUID_RECENT_GAP_HORIZON_MS = 2 * 60 * 60 * 1000
_HYPERLIQUID_RECENT_GAP_MAX_SPAN_MS = 2 * 60 * 60 * 1000
_HYPERLIQUID_RECENT_GAP_RETRY_MS = 5 * 60 * 1000
_HYPERLIQUID_RECENT_PERSISTENT_GAP_RETRY_MS = 15 * 60 * 1000

# Valid gap reasons
GAP_REASON_AUTO = "auto_detected"
GAP_REASON_EXCHANGE_DOWNTIME = "exchange_downtime"
GAP_REASON_NO_ARCHIVE = "no_archive"
GAP_REASON_FETCH_FAILED = "fetch_failed"
GAP_REASON_MANUAL = "manual"
GAP_REASON_NO_TRADES = "no_trades"
_GAP_NON_EXPIRING_REASONS = frozenset(
    {"pre_inception", GAP_REASON_NO_ARCHIVE, GAP_REASON_MANUAL, GAP_REASON_NO_TRADES}
)


_FIRST_OHLCV_EXCHANGE_CACHE_ALIASES = {
    "binance": "binanceusdm",
}


CANDLE_DTYPE = np.dtype(
    [
        ("ts", "int64"),
        ("o", "float32"),
        ("h", "float32"),
        ("l", "float32"),
        ("c", "float32"),
        ("bv", "float32"),
    ]
)

_MAX_CANDLE_TIMESTAMP = np.iinfo(np.int64).max
_REST_FAILURE_COOLDOWN_SECONDS = 15.0
_MAX_REST_RETRY_AFTER_SECONDS = 60.0
OHLC_ENVELOPE_REPAIR_MAX_REL_DIFF = 0.05
PROVISIONAL_INTERNAL_GAP_MAX_MISSING_FRACTION = 0.05
_OHLC_ENVELOPE_REPAIR_LOG_INTERVAL_SECONDS = 300.0


def sanitize_ohlc_envelope(
    o: float,
    h: float,
    l: float,
    c: float,
    bv: float,
    *,
    max_rel_diff: float = OHLC_ENVELOPE_REPAIR_MAX_REL_DIFF,
) -> Optional[Tuple[float, float, float, float, float, bool, float]]:
    """Validate an OHLCV row and repair benign high/low envelope drift.

    Exchanges such as Bitunix set open[t] = close[t-1] while computing high/low
    strictly from trades executed inside minute t, so open can sit slightly
    outside [low, high]. When all values are finite, positive (bv >= 0), l <= h,
    and any envelope excess is within ``max_rel_diff``, expand h/l to cover o/c
    while leaving o, c, and bv untouched. Genuinely corrupt rows return None.
    """
    if not (
        math.isfinite(o)
        and math.isfinite(h)
        and math.isfinite(l)
        and math.isfinite(c)
        and math.isfinite(bv)
    ):
        return None
    if min(o, h, l, c) <= 0.0 or bv < 0.0 or l > h:
        return None
    lo_oc = min(o, c)
    hi_oc = max(o, c)
    if l <= lo_oc and hi_oc <= h:
        return (o, h, l, c, bv, False, 0.0)
    # Use exact Decimal arithmetic on this slow path so inclusive decimal
    # boundaries (e.g. 0.5985 vs 0.57 or 2.3465 vs 2.47 at max_rel_diff=0.05)
    # are never rejected by binary float rounding.
    from decimal import Decimal

    d_max = Decimal(str(max_rel_diff))
    d_l = Decimal(str(l))
    d_h = Decimal(str(h))
    d_lo = Decimal(str(lo_oc))
    d_hi = Decimal(str(hi_oc))
    if d_lo < d_l * (Decimal(1) - d_max) or d_hi > d_h * (Decimal(1) + d_max):
        return None
    rel_diff = max(
        0.0,
        (l - lo_oc) / l if lo_oc < l else 0.0,
        (hi_oc - h) / h if hi_oc > h else 0.0,
    )
    return (o, max(o, h, c), min(o, l, c), c, bv, True, min(rel_diff, max_rel_diff))

_MAX_DECODED_SHARDS = 256
_MAX_DECODED_SHARD_BYTES = 8 * 1024 * 1024

CANDLE_RESOLUTION_LADDER: tuple[tuple[str, int], ...] = (
    ("1m", 1),
    ("5m", 5),
    ("15m", 15),
    ("1h", 60),
)


@dataclass(frozen=True)
class CandleResolutionResult:
    """Candles assembled from the finest available historical resolutions."""

    candles: np.ndarray
    source_counts: Dict[str, int]
    failures: Dict[str, Exception]
    # Source timeframe minutes per returned row (1 for exact 1m rows).
    source_minutes: Optional[np.ndarray] = None


_LIVE_WS_OBSERVATION_RETENTION_MS = 2 * 60 * ONE_MIN_MS

EMA_SERIES_DTYPE = np.dtype(
    [
        ("ts", "int64"),
        ("ema", "float32"),
    ]
)


# ----- Utilities -----


def _linear_interpolate(value0: float, value1: float, ratio: float) -> float:
    return float(value0 + (value1 - value0) * ratio)


def _normalized_coarse_ohlcv(candle: np.void) -> tuple[float, float, float, float, float]:
    """Use the same finite-value, range and endpoint policy for every expansion."""
    o = float(candle["o"])
    h = float(candle["h"])
    l = float(candle["l"])
    c = float(candle["c"])
    bv = float(candle["bv"])

    if not all(math.isfinite(x) for x in (o, h, l, c, bv)):
        raise ValueError("all OHLCV values must be finite")
    if h < l:
        h, l = l, h
    o = min(max(o, l), h)
    c = min(max(c, l), h)
    return o, h, l, c, bv


def ohlcv_xm_to_1m(candle: np.void, minutes: int) -> np.ndarray:
    """Expand one higher-timeframe OHLCV candle into deterministic synthetic 1m candles."""
    if minutes <= 0:
        raise ValueError(f"minutes must be > 0, got {minutes}")

    ts = int(candle["ts"])
    o, h, l, c, bv = _normalized_coarse_ohlcv(candle)

    out = np.zeros(minutes, dtype=CANDLE_DTYPE)
    out["ts"] = np.arange(ts, ts + minutes * ONE_MIN_MS, ONE_MIN_MS, dtype=np.int64)
    out["bv"] = float(bv / minutes)

    last_idx = minutes - 1
    if last_idx == 0:
        out[0]["o"] = o
        out[0]["h"] = h
        out[0]["l"] = l
        out[0]["c"] = c
        return out

    pivot_a = min(last_idx, max(1, minutes // 3))
    pivot_b = min(last_idx, max(pivot_a + 1, (2 * minutes) // 3))

    if c >= o:
        waypoints = [(0, o), (pivot_a, l), (pivot_b, h), (last_idx, c)]
        low_idx = pivot_a
        high_idx = pivot_b
    else:
        waypoints = [(0, o), (pivot_a, h), (pivot_b, l), (last_idx, c)]
        high_idx = pivot_a
        low_idx = pivot_b

    deduped = [waypoints[0]]
    for idx, value in waypoints[1:]:
        if idx > deduped[-1][0]:
            deduped.append((idx, value))
        else:
            deduped[-1] = (idx, value)

    close_path = np.empty(minutes, dtype=np.float64)
    close_path[0] = o
    for (i0, v0), (i1, v1) in zip(deduped, deduped[1:]):
        span = max(1, i1 - i0)
        for minute_idx in range(i0, i1 + 1):
            ratio = 0.0 if i1 == i0 else (minute_idx - i0) / span
            close_path[minute_idx] = min(max(_linear_interpolate(v0, v1, ratio), l), h)

    prev_close = o
    for minute_idx in range(minutes):
        minute_open = prev_close
        minute_close = float(close_path[minute_idx])
        minute_high = max(minute_open, minute_close)
        minute_low = min(minute_open, minute_close)
        if minute_idx == high_idx:
            minute_high = max(minute_high, h)
        if minute_idx == low_idx:
            minute_low = min(minute_low, l)
        out[minute_idx]["o"] = minute_open
        out[minute_idx]["h"] = minute_high
        out[minute_idx]["l"] = minute_low
        out[minute_idx]["c"] = minute_close
        prev_close = minute_close

    return out


def ohlcv_5m_to_1m(candle: np.void) -> np.ndarray:
    return ohlcv_xm_to_1m(candle, 5)


def ohlcv_15m_to_1m(candle: np.void) -> np.ndarray:
    return ohlcv_xm_to_1m(candle, 15)


def _synthesize_1m_vectorized(arr: np.ndarray, minutes: int) -> np.ndarray:
    """Array form of ``ohlcv_xm_to_1m`` for buckets whose waypoints are distinct.

    From four minutes upward the open, both pivots and the close occupy distinct
    minute indexes, so the scalar path's waypoint de-duplication never applies.
    Arithmetic order matches the scalar path so both produce identical rows.
    """
    o = arr["o"].astype(np.float64)
    h = arr["h"].astype(np.float64)
    l = arr["l"].astype(np.float64)
    c = arr["c"].astype(np.float64)
    bv = arr["bv"].astype(np.float64)
    if not (
        np.isfinite(o).all()
        and np.isfinite(h).all()
        and np.isfinite(l).all()
        and np.isfinite(c).all()
        and np.isfinite(bv).all()
    ):
        raise ValueError("all OHLCV values must be finite")
    # Python's scalar max(a, b) / min(a, b) return the first operand on ties
    # (including +0.0 vs -0.0), whereas np.maximum / np.minimum normalize zero
    # sign bits. Use np.where so vectorized output stays byte-identical.
    def _py_max(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(a >= b, a, b)

    def _py_min(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(a <= b, a, b)

    swapped = h < l
    h, l = np.where(swapped, l, h), np.where(swapped, h, l)
    o = _py_min(_py_max(o, l), h)
    c = _py_min(_py_max(c, l), h)

    last_idx = minutes - 1
    pivot_a = min(last_idx, max(1, minutes // 3))
    pivot_b = min(last_idx, max(pivot_a + 1, (2 * minutes) // 3))
    up = c >= o
    first_pivot = np.where(up, l, h)
    second_pivot = np.where(up, h, l)

    minute_idx = np.arange(minutes)
    path = np.empty((arr.size, minutes), dtype=np.float64)
    for i0, i1, v0, v1 in (
        (0, pivot_a, o, first_pivot),
        (pivot_a, pivot_b, first_pivot, second_pivot),
        (pivot_b, last_idx, second_pivot, c),
    ):
        # The scalar path writes each shared waypoint twice; the later segment wins.
        stop = i1 + 1 if i1 == last_idx else i1
        cols = minute_idx[i0:stop]
        ratio = (cols - i0) / max(1, i1 - i0)
        values = v0[:, None] + (v1 - v0)[:, None] * ratio[None, :]
        path[:, i0:stop] = _py_min(_py_max(values, l[:, None]), h[:, None])

    opens = np.empty_like(path)
    opens[:, 0] = o
    opens[:, 1:] = path[:, :-1]
    highs = _py_max(opens, path)
    lows = _py_min(opens, path)
    high_idx = np.where(up, pivot_b, pivot_a)
    low_idx = np.where(up, pivot_a, pivot_b)
    rows = np.arange(arr.size)
    highs[rows, high_idx] = _py_max(highs[rows, high_idx], h)
    lows[rows, low_idx] = _py_min(lows[rows, low_idx], l)

    out = np.empty(arr.size * minutes, dtype=CANDLE_DTYPE)
    out["ts"] = (
        arr["ts"].astype(np.int64)[:, None] + minute_idx[None, :] * ONE_MIN_MS
    ).ravel()
    out["o"] = opens.ravel()
    out["h"] = highs.ravel()
    out["l"] = lows.ravel()
    out["c"] = path.ravel()
    out["bv"] = np.repeat(bv / minutes, minutes)
    return out


def synthesize_1m_from_higher_tf(candles: np.ndarray, tf_minutes: int) -> np.ndarray:
    """Expand a higher-timeframe candle array into synthetic 1m OHLCV candles."""
    arr = _ensure_dtype(candles)
    if arr.size == 0:
        return np.empty((0,), dtype=CANDLE_DTYPE)
    if tf_minutes <= 1:
        raise ValueError(f"tf_minutes must be > 1, got {tf_minutes}")
    if tf_minutes >= 4:
        return np.sort(_synthesize_1m_vectorized(arr, tf_minutes), order="ts")
    expanded = [ohlcv_xm_to_1m(row, tf_minutes) for row in arr]
    if not expanded:
        return np.empty((0,), dtype=CANDLE_DTYPE)
    return np.sort(np.concatenate(expanded), order="ts")


def _synthesize_boundary_prefix(
    candle: np.void, tf_minutes: int, exact_overlap: np.ndarray, known_prefix: np.ndarray
) -> np.ndarray:
    """Expand only the unknown prefix of a bucket with a complete exact suffix.

    An extreme outside all finer rows' range must belong to the unknown prefix.
    Extrema already observed in finer rows have unknown prefix membership and
    are not moved backward. Their ordering within the prefix remains approximate.
    """
    o, h, l, _, bv = _normalized_coarse_ohlcv(candle)
    known_rows = np.concatenate([known_prefix, exact_overlap])
    prefix_minutes = (int(exact_overlap[0]["ts"]) - int(candle["ts"])) // ONE_MIN_MS
    prefix = candle.copy()
    prefix["o"] = o
    prefix["c"] = min(max(float(exact_overlap[0]["o"]), l), h)
    prefix["h"] = max(float(prefix["o"]), float(prefix["c"]))
    prefix["l"] = min(float(prefix["o"]), float(prefix["c"]))
    missing_high = h > float(np.max(known_rows["h"]))
    missing_low = l < float(np.min(known_rows["l"]))
    if missing_high:
        prefix["h"] = max(float(prefix["h"]), h)
    if missing_low:
        prefix["l"] = min(float(prefix["l"]), l)
    # Keep the existing proportional volume approximation for coarse history.
    prefix["bv"] = bv * prefix_minutes / tf_minutes
    expanded = ohlcv_xm_to_1m(prefix, prefix_minutes)
    expanded = expanded[~np.isin(expanded["ts"], known_prefix["ts"])]
    # Finer rows keep precedence, but must not displace an extreme they lack.
    if expanded.size:
        if missing_high:
            expanded["h"][np.argmax(expanded["h"])] = prefix["h"]
        if missing_low:
            expanded["l"][np.argmin(expanded["l"])] = prefix["l"]
    return expanded


async def fetch_candles_with_resolution_ladder(
    fetch_candles: Callable[..., Awaitable[np.ndarray]],
    *,
    start_ts: int,
    end_ts: int,
    supported_timeframes: Optional[Iterable[str]] = None,
    fill_internal_gaps: bool = False,
) -> CandleResolutionResult:
    """Fetch exact 1m candles, then cover only older leading history coarsely.

    The first available 1m candle is the precision boundary. Higher-timeframe
    candles normally supply only complete buckets ending at or before that
    boundary. One bucket may straddle the boundary when every overlapping
    exact 1m minute is already present; only its pre-boundary synthetic rows
    are then eligible. Coarse candles never patch gaps at or after the
    precision boundary. Within the older prefix, the finest successful source
    wins.

    With ``fill_internal_gaps`` every minute missing after the 1m tier, including
    internal gaps after the first exact minute, may be filled from complete
    coarser buckets. Exact 1m rows always win, and a coarser tier is requested
    only while minutes remain missing. Synthetic rows exist only in the result.
    """
    start_minute = _floor_minute(start_ts)
    end_minute = _floor_minute(end_ts)
    if end_minute < start_minute:
        return CandleResolutionResult(
            candles=np.empty((0,), dtype=CANDLE_DTYPE),
            source_counts={},
            failures={},
            source_minutes=np.empty((0,), dtype=np.int16),
        )

    supported = (
        {str(timeframe).lower() for timeframe in supported_timeframes}
        if supported_timeframes is not None
        else None
    )
    if fill_internal_gaps:
        return await _fetch_ladder_filling_missing_minutes(
            fetch_candles, start_minute, end_minute, supported
        )
    rows_by_ts: Dict[int, np.void] = {}
    sources_by_ts: Dict[int, str] = {}
    failures: Dict[str, Exception] = {}
    exact_timestamps: set[int] = set()
    precision_boundary = end_minute + ONE_MIN_MS

    for index, (timeframe, tf_minutes) in enumerate(CANDLE_RESOLUTION_LADDER):
        timeframe = str(timeframe).lower()
        if supported is not None and timeframe not in supported:
            continue
        fetch_end = end_minute if index == 0 else precision_boundary - ONE_MIN_MS
        if fetch_end < start_minute:
            break
        try:
            fetched = _ensure_dtype(
                await fetch_candles(
                    timeframe=timeframe,
                    start_ts=start_minute,
                    end_ts=fetch_end,
                )
            )
        except Exception as exc:
            failures[timeframe] = exc
            continue

        if fetched.size == 0:
            continue
        if tf_minutes == 1:
            candidates = fetched
        else:
            period_ms = tf_minutes * ONE_MIN_MS
            complete_before_boundary = (
                fetched["ts"].astype(np.int64) + period_ms <= precision_boundary
            )
            candidates = synthesize_1m_from_higher_tf(
                fetched[complete_before_boundary], tf_minutes
            )
            if exact_timestamps:
                aligned_boundary = (
                    (precision_boundary + period_ms - 1) // period_ms
                ) * period_ms
                overlap_timestamps = range(
                    precision_boundary, aligned_boundary, ONE_MIN_MS
                )
                if (
                    precision_boundary < aligned_boundary <= end_minute + ONE_MIN_MS
                    and all(ts in exact_timestamps for ts in overlap_timestamps)
                ):
                    exact_overlap = np.array(
                        [rows_by_ts[ts] for ts in overlap_timestamps], dtype=CANDLE_DTYPE
                    )
                    bucket_start = aligned_boundary - period_ms
                    boundary_rows = fetched[fetched["ts"] == bucket_start]
                    if boundary_rows.size:
                        known_prefix = np.array(
                            [
                                rows_by_ts[ts]
                                for ts in range(bucket_start, precision_boundary, ONE_MIN_MS)
                                if ts in rows_by_ts
                            ],
                            dtype=CANDLE_DTYPE,
                        )
                        prefix = _synthesize_boundary_prefix(
                            boundary_rows[0], tf_minutes, exact_overlap, known_prefix
                        )
                        candidates = np.concatenate([candidates, prefix])
        if index == 0:
            exact_timestamps = {
                int(row["ts"])
                for row in candidates
                if start_minute <= int(row["ts"]) <= end_minute
            }
            if exact_timestamps:
                precision_boundary = min(exact_timestamps)

        for row in candidates:
            ts = int(row["ts"])
            if ts < start_minute or ts > end_minute:
                continue
            if index > 0 and ts >= precision_boundary:
                continue
            if ts in rows_by_ts:
                continue
            rows_by_ts[ts] = row
            sources_by_ts[ts] = timeframe

        if precision_boundary <= start_minute:
            break
        expected_prefix = range(start_minute, precision_boundary, ONE_MIN_MS)
        if all(ts in rows_by_ts for ts in expected_prefix):
            break

    if not rows_by_ts:
        candles = np.empty((0,), dtype=CANDLE_DTYPE)
    else:
        candles = np.empty((len(rows_by_ts),), dtype=CANDLE_DTYPE)
        for index, ts in enumerate(sorted(rows_by_ts)):
            candles[index] = rows_by_ts[ts]
    source_counts: Dict[str, int] = {}
    for source in sources_by_ts.values():
        source_counts[source] = source_counts.get(source, 0) + 1
    tf_minutes_by_name = dict(CANDLE_RESOLUTION_LADDER)
    return CandleResolutionResult(
        candles=candles,
        source_counts=source_counts,
        failures=failures,
        source_minutes=np.array(
            [tf_minutes_by_name[sources_by_ts[ts]] for ts in sorted(sources_by_ts)],
            dtype=np.int16,
        ),
    )


async def _fetch_ladder_filling_missing_minutes(
    fetch_candles: Callable[..., Awaitable[np.ndarray]],
    start_minute: int,
    end_minute: int,
    supported: Optional[set[str]],
) -> CandleResolutionResult:
    """Fill every missing minute from the finest successful complete source."""
    n = (end_minute - start_minute) // ONE_MIN_MS + 1
    out = np.zeros(n, dtype=CANDLE_DTYPE)
    have = np.zeros(n, dtype=bool)
    source = np.zeros(n, dtype=np.int16)
    failures: Dict[str, Exception] = {}
    source_counts: Dict[str, int] = {}
    for index, (timeframe, tf_minutes) in enumerate(CANDLE_RESOLUTION_LADDER):
        timeframe = str(timeframe).lower()
        if supported is not None and timeframe not in supported:
            continue
        if index > 0:
            missing = np.flatnonzero(~have)
            if not missing.size:
                break
            period_ms = tf_minutes * ONE_MIN_MS
            first_missing = start_minute + int(missing[0]) * ONE_MIN_MS
            fetch_start = (first_missing // period_ms) * period_ms
            fetch_end = start_minute + int(missing[-1]) * ONE_MIN_MS
        else:
            fetch_start, fetch_end = start_minute, end_minute
        try:
            fetched = _ensure_dtype(
                await fetch_candles(
                    timeframe=timeframe, start_ts=fetch_start, end_ts=fetch_end
                )
            )
        except Exception as exc:
            failures[timeframe] = exc
            continue
        if fetched.size == 0:
            continue
        if tf_minutes == 1:
            candidates = fetched
        else:
            # Only closed buckets with finite values describe their minutes.
            ts = fetched["ts"].astype(np.int64)
            usable = (
                (ts + tf_minutes * ONE_MIN_MS <= end_minute + ONE_MIN_MS)
                & np.isfinite(fetched["o"])
                & np.isfinite(fetched["h"])
                & np.isfinite(fetched["l"])
                & np.isfinite(fetched["c"])
                & np.isfinite(fetched["bv"])
            )
            candidates = synthesize_1m_from_higher_tf(fetched[usable], tf_minutes)
        ts = candidates["ts"].astype(np.int64)
        in_range = (
            (ts >= start_minute)
            & (ts <= end_minute)
            & ((ts - start_minute) % ONE_MIN_MS == 0)
        )
        candidates = candidates[in_range]
        idx, first = np.unique(
            (ts[in_range] - start_minute) // ONE_MIN_MS, return_index=True
        )
        candidates = candidates[first]
        fill = ~have[idx]
        if not fill.any():
            continue
        out[idx[fill]] = candidates[fill]
        have[idx[fill]] = True
        source[idx[fill]] = tf_minutes
        source_counts[timeframe] = int(np.count_nonzero(fill))
    return CandleResolutionResult(
        candles=out[have],
        source_counts=source_counts,
        failures=failures,
        source_minutes=source[have],
    )


def get_caller_name(depth: int = 2, logger: Optional[logging.Logger] = None) -> str:
    """Return a more useful origin for debug logs.

    Heuristics:
    - Skip CandlestickManager frames and common wrappers ("one", "<listcomp>", asyncio internals)
    - Prefer frames from a Passivbot instance method if present (module contains "passivbot")
    - Otherwise return the first non-wrapper frame as module.Class.func or module.func
    """

    def frame_to_name(fr) -> str:
        try:
            func = getattr(fr.f_code, "co_name", "unknown")
            mod = fr.f_globals.get("__name__", None)
            cls = None
            if "self" in fr.f_locals and fr.f_locals["self"] is not None:
                cls = type(fr.f_locals["self"]).__name__
            elif "cls" in fr.f_locals and fr.f_locals["cls"] is not None:
                cls = getattr(fr.f_locals["cls"], "__name__", None)
            parts = []
            if isinstance(mod, str) and mod:
                parts.append(mod)
            if isinstance(cls, str) and cls:
                parts.append(cls)
            if isinstance(func, str) and func:
                parts.append(func)
            return ".".join(parts) if parts else "unknown"
        except Exception:
            return "unknown"

    frame = inspect.currentframe()
    target = frame
    fallback_name = "unknown"
    try:
        # Initial hop
        for _ in range(max(0, int(depth))):
            if target is None:
                break
            target = target.f_back  # type: ignore[attr-defined]
        if target is not None:
            fallback_name = frame_to_name(target)

        # Walk up to find a meaningful caller
        cur = target
        preferred: Optional[str] = None
        for _ in range(20):  # safety cap
            if cur is None:
                break
            try:
                slf = cur.f_locals.get("self") if hasattr(cur, "f_locals") else None
                is_cm = slf is not None and type(slf).__name__ == "CandlestickManager"
            except Exception:
                is_cm = False
            func = getattr(getattr(cur, "f_code", None), "co_name", "")
            mod = None
            try:
                mod = cur.f_globals.get("__name__")
            except Exception:
                mod = None

            # Skip common wrappers and asyncio internals
            skip_names = {
                "one",
                "<listcomp>",
                "<dictcomp>",
                "<lambda>",
                "_run",
                "gather",
                "create_task",
            }
            is_asyncio = isinstance(mod, str) and (
                mod.startswith("asyncio.") or mod == "asyncio.events"
            )
            if not is_cm and func not in skip_names and not is_asyncio:
                name = frame_to_name(cur)
                if isinstance(mod, str) and "passivbot" in mod and name and name != "unknown":
                    # Prefer first passivbot frame
                    preferred = name
                    break
                if name and name != "unknown" and preferred is None:
                    preferred = name
            cur = cur.f_back  # type: ignore[attr-defined]
    finally:
        try:
            del frame
        except Exception:
            pass
        try:
            del target  # type: ignore[name-defined]
        except Exception:
            pass
    return preferred or fallback_name


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


def _floor_minute(ms: int) -> int:
    return (int(ms) // ONE_MIN_MS) * ONE_MIN_MS


def _ensure_dtype(a: np.ndarray) -> np.ndarray:
    if a.dtype != CANDLE_DTYPE:
        return a.astype(CANDLE_DTYPE, copy=False)
    return a


def _sorted_candle_copy(candles: np.ndarray) -> np.ndarray:
    """Match structured timestamp sorting without sorting an already ordered range.

    Strict order is intentional: duplicate timestamps still use NumPy's other
    field tie-breakers. Every path returns detached storage, as np.sort does.
    """
    candles = _ensure_dtype(candles)
    timestamps = candles["ts"]
    if candles.size < 2 or np.all(timestamps[1:] > timestamps[:-1]):
        return candles.copy()
    return np.sort(candles, order="ts")


def _ts_index(a: np.ndarray) -> np.ndarray:
    """Return sorted ts column as plain int64 array."""
    if a.size == 0:
        return np.empty((0,), dtype=np.int64)
    return np.asarray(a["ts"], dtype=np.int64)


def _sanitize_symbol(symbol: str) -> str:
    sanitized = symbol.replace("/", "_")
    # See: https://github.com/enarjord/passivbot/issues/547
    # If running under "Windows Compatibility" mode,
    # also replace ':' with '_' to ensure compatibility with Windows file naming restrictions.
    if windows_compatibility:
        sanitized = sanitized.replace(":", "_")
    return sanitized


def _quarantine_gateio_cache_if_stale(cache_base: str, cutoff_date: str) -> None:
    """
    Move gateio cache to a timestamped backup if any shard predates cutoff_date.
    """
    try:
        cutoff = datetime.strptime(cutoff_date, "%Y-%m-%d").date()
    except Exception:
        logging.warning(
            "Invalid GATEIO_CACHE_CUTOFF_DATE=%r; skipping gateio cache check", cutoff_date
        )
        return

    gateio_root = os.path.join(cache_base, "gateio")
    if not os.path.isdir(gateio_root):
        return

    tf_root = os.path.join(gateio_root, "1m")
    if not os.path.isdir(tf_root):
        return

    for sym in os.listdir(tf_root):
        sym_dir = os.path.join(tf_root, sym)
        if not os.path.isdir(sym_dir):
            continue
        for fname in os.listdir(sym_dir):
            if not fname.endswith(".npy"):
                continue
            try:
                day = datetime.strptime(fname[:10], "%Y-%m-%d").date()
            except Exception:
                continue
            if day < cutoff:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup = f"{gateio_root}_backup_{stamp}"
                logging.warning(
                    "GateIO cache has shards before %s; moving %s -> %s. "
                    "Delete backup after confirming volumes are correct.",
                    cutoff_date,
                    gateio_root,
                    backup,
                )
                try:
                    os.rename(gateio_root, backup)
                except Exception as exc:
                    logging.error(
                        "Failed to move GateIO cache to backup error_type=%s cache_base=%s backup=%s",
                        bounded_exception_type(exc),
                        gateio_root,
                        backup,
                    )
                return


def _looks_like_daily_shard_filename(name: str) -> bool:
    if not isinstance(name, str) or not name.endswith(".npy"):
        return False
    stem = name[:-4]
    if len(stem) != 10 or stem[4] != "-" or stem[7] != "-":
        return False
    try:
        datetime.strptime(stem, "%Y-%m-%d")
    except Exception:
        return False
    return True


def _quarantine_root_level_timeframe_debris(cache_base: str) -> int:
    """
    Quarantine invalid files found directly under exchange/timeframe roots.

    Valid OHLCV layout is:
    `{cache_base}/{exchange}/{timeframe}/{symbol}/YYYY-MM-DD.npy`

    Any daily shard files or index.json files found directly under
    `{cache_base}/{exchange}/{timeframe}` are debris from older/corrupt layouts and
    should not remain in place.
    """
    root = Path(cache_base)
    if not root.is_dir():
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    moved = 0

    for exchange_dir in root.iterdir():
        if not exchange_dir.is_dir() or exchange_dir.name.startswith("."):
            continue
        if exchange_dir.name.startswith("_"):
            continue

        for tf_dir in exchange_dir.iterdir():
            if not tf_dir.is_dir():
                continue

            debris: List[Path] = []
            for child in tf_dir.iterdir():
                if not child.is_file():
                    continue
                if child.name == "index.json" or _looks_like_daily_shard_filename(child.name):
                    debris.append(child)

            if not debris:
                continue

            quarantine_dir = (
                root / "_quarantine_root_level" / stamp / exchange_dir.name / tf_dir.name
            )
            quarantine_dir.mkdir(parents=True, exist_ok=True)

            for child in debris:
                shutil.move(str(child), str(quarantine_dir / child.name))
                moved += 1

            logging.warning(
                "Quarantined %d invalid root-level OHLCV cache artifact(s) from %s -> %s",
                len(debris),
                tf_dir,
                quarantine_dir,
            )

    return moved


def completed_candle_window(now_ms: int, step_ms: int, candles: int) -> tuple[int, int]:
    """Inclusive bounds of the last N completed buckets, before any audit slack."""
    latest = (now_ms // step_ms - 1) * step_ms
    return max(0, latest - (candles - 1) * step_ms), latest


# Parse timeframe string like '1m','5m','1h','1d' to milliseconds.
# Falls back to ONE_MIN_MS on invalid input. Seconds are rounded down to minutes.
def _tf_to_ms(s: Optional[str]) -> int:
    if not s:
        return ONE_MIN_MS
    try:
        st = s.strip().lower()
    except Exception:
        return ONE_MIN_MS
    import re

    m = re.fullmatch(r"(\d+)([smhd])", st)
    if not m:
        return ONE_MIN_MS
    n, unit = int(m.group(1)), m.group(2)
    if unit == "s":
        return max(ONE_MIN_MS, (n // 60) * ONE_MIN_MS)
    if unit == "m":
        return n * ONE_MIN_MS
    if unit == "h":
        return n * 60 * ONE_MIN_MS
    if unit == "d":
        return n * 1440 * ONE_MIN_MS
    return ONE_MIN_MS


def candle_range_has_full_coverage(
    arr: np.ndarray,
    start_ts: int,
    end_ts: int,
    *,
    timeframe: Optional[str] = None,
    tf: Optional[str] = None,
) -> bool:
    """Return whether every aligned candle in the requested range exists."""
    period_ms = _tf_to_ms(timeframe if timeframe is not None else tf)
    start = (int(start_ts) // period_ms) * period_ms
    end = (int(end_ts) // period_ms) * period_ms
    if end < start:
        return True
    if not isinstance(arr, np.ndarray) or arr.size == 0:
        return False
    try:
        timestamps = np.asarray(arr["ts"], dtype=np.int64)
    except (KeyError, TypeError, ValueError):
        return False
    timestamps = np.sort(timestamps[(timestamps >= start) & (timestamps <= end)])
    expected_count = int((end - start) // period_ms) + 1
    if timestamps.size != expected_count:
        return False
    if int(timestamps[0]) != start or int(timestamps[-1]) != end:
        return False
    return expected_count <= 1 or bool(np.all(np.diff(timestamps) == period_ms))


# ----- CandlestickManager -----


class CandlestickManager:
    """Manage 1m OHLCV candles with simple cache and gap standardization.

    Parameters
    ----------
    exchange : Any
        CCXT exchange instance or None. Tests pass None, so network fetch is skipped.
    exchange_name : str
        Name of the exchange used for cache directory layout.
    cache_dir : str
        Root directory for on-disk cache. Default "caches".
    default_window_candles : int
        Default window used when start_ts is not provided.
    overlap_candles : int
        Overlap applied when refreshing from network (not exercised in tests).
    max_memory_candles_per_symbol : int
        Max number of 1m candles in RAM per symbol (rolling window).
    max_disk_candles_per_symbol_per_tf : int
        Max total candles per symbol+timeframe on disk (oldest shards pruned).
    debug : int | bool
        Logging verbosity (0=warnings, 1=network info, 2=debug, 3=trace).
    """

    # Many helpers accept both `timeframe=` and the concise `tf=` alias.  The alias keeps
    # existing call sites terse while still advertising the more descriptive name.

    def __init__(
        self,
        exchange=None,
        exchange_name: str = "unknown",
        *,
        cache_dir: str = "caches",
        default_window_candles: int = 100,
        overlap_candles: int = 30,
        # Retention knobs (candle-count based):
        max_memory_candles_per_symbol: int = 200_000,
        max_disk_candles_per_symbol_per_tf: int = 2_000_000,
        debug: int | bool = False,
        # Optional progress logging (INFO, throttled). 0 disables, 30.0 recommended.
        progress_log_interval_seconds: float = 10.0,
        # Optional callback invoked for every external (network) fetch attempt.
        remote_fetch_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        # Optional global concurrency limiter for remote ccxt calls
        max_concurrent_requests: int | None = None,
        # Optional minimum spacing between ccxt OHLCV calls from this manager.
        remote_fetch_min_interval_ms: float | None = None,
        lock_timeout_seconds: float | None = None,
        gap_tolerance_ohlcvs_minutes: float = DEFAULT_NATIVE_SPARSE_GAP_TOLERANCE_MINUTES,
        provisional_internal_gap_tolerance_minutes: float = 10.0,
        # Archive fetching: if False, only use ccxt REST API even if archives are available.
        # Useful for live bots where archives may timeout; backtester enables by default.
        archive_enabled: bool = True,
        # Optional list of symbols to log per-page OHLCV ranges (debugging pagination).
        page_debug_symbols: Optional[Iterable[str]] = None,
        # Optional live shutdown hook. If it returns True, in-flight warmup/fetch loops abort.
        stop_requested_callback: Optional[Callable[[], bool]] = None,
        urgent_1m_symbols_provider: Optional[Callable[[], Iterable[str]]] = None,
    ) -> None:
        self.exchange = exchange
        # If no explicit exchange_name provided, infer from ccxt instance id
        if (not exchange_name or exchange_name == "unknown") and getattr(exchange, "id", None):
            self.exchange_name = str(getattr(exchange, "id"))
        else:
            self.exchange_name = exchange_name
        # Normalize ccxt IDs to standard cache names (e.g. "binanceusdm" -> "binance")
        _en = self.exchange_name.lower()
        for _suffix in ("usdm", "futures"):
            if _en.endswith(_suffix):
                self.exchange_name = _en[: -len(_suffix)]
                break
        self.cache_dir = cache_dir
        self.default_window_candles = int(default_window_candles)
        self.overlap_candles = int(overlap_candles)
        self.max_memory_candles_per_symbol = int(max_memory_candles_per_symbol)
        self.max_disk_candles_per_symbol_per_tf = int(max_disk_candles_per_symbol_per_tf)
        self.gap_tolerance_ohlcvs_minutes = max(
            0.0, float(gap_tolerance_ohlcvs_minutes)
        )
        self.provisional_internal_gap_tolerance_minutes = max(
            0.0, float(provisional_internal_gap_tolerance_minutes)
        )
        # Archive fetching: if False, only use ccxt REST API
        self.archive_enabled = bool(archive_enabled)
        # Debug levels: 0=warnings, 1=network summaries, 2=debug, 3=trace/firehose
        try:
            dbg = int(float(debug))
        except Exception:
            dbg = 2 if bool(debug) else 0
        self.debug_level = max(0, min(int(dbg), 3))
        try:
            self._progress_log_interval_seconds = max(0.0, float(progress_log_interval_seconds))
        except Exception:
            self._progress_log_interval_seconds = 0.0
        self._progress_last_log: Dict[Tuple[str, str, str], float] = {}
        self._skipped_trailing_gap_summary: Dict[Tuple[str, str], Dict[str, int]] = {}
        self._skipped_trailing_gap_summary_last_log: float = time.monotonic()
        self._warning_last_log: Dict[str, float] = {}  # throttle repeated warnings
        self._warning_throttle_seconds: float = 300.0  # 5 minutes between repeated warnings
        self._persist_batch_observer: Optional[
            Callable[[str, str, np.ndarray], None]
        ] = None
        self._index_stage_slots = asyncio.Semaphore(2)
        self._disk_load_observer: Optional[Callable[[Dict[str, Any]], None]] = None
        self._index_contention_observer: Optional[Callable[[Dict[str, Any]], None]] = None
        # Summary tracking for strict gap warnings (logged once per 15 min instead of per-event)
        self._strict_gaps_summary: Dict[str, int] = {}  # symbol -> missing count
        self._strict_gaps_summary_last_log: float = 0.0
        self._strict_gaps_summary_interval: float = 900.0  # 15 minutes
        self._remote_fetch_callback = remote_fetch_callback
        self._stop_requested_callback = stop_requested_callback
        self._urgent_1m_symbols_provider = urgent_1m_symbols_provider
        self._empty_minute_polls: dict[str, tuple[int, int, int]] = {}
        self._now_ms_callback: Optional[Callable[[], int]] = None
        # Cache of legacy shard paths per (exchange, symbol, tf)
        self._legacy_shard_paths_cache: Dict[Tuple[str, str, str], Dict[str, str]] = {}
        # Cache for legacy day quality decisions: (symbol, tf, date_key) -> legacy_is_complete
        self._legacy_day_quality_cache: Dict[Tuple[str, str, str], bool] = {}
        # Cache of primary shard paths per (symbol, tf) - avoids redundant glob scans
        self._shard_paths_cache: Dict[Tuple[str, str], Dict[str, str]] = {}

        # Parsed disk rows only, never projected candles, EMA values or permissions.
        # File identities are checked on every use; returned arrays are detached.
        self._disk_rows_cache = OrderedDict()
        self._decoded_shards: OrderedDict[str, tuple[tuple, np.ndarray]] = OrderedDict()
        self._decoded_shard_bytes = 0
        self._cache: Dict[str, np.ndarray] = {}
        # Recent public websocket observations are RAM-only provenance used to
        # distinguish a fresh/changed CCXT update from rows repeated out of
        # CCXT Pro's sliding cache. Proven-final rows themselves are persisted
        # through the canonical 1m candle path.
        self._live_ws_ohlcv_observations: Dict[
            str, Dict[int, Tuple[Tuple[float, ...], bool]]
        ] = {}
        self._index: Dict[str, dict] = {}
        self._index_mtime: Dict[str, Optional[Tuple[int, ...]]] = {}
        # Cache for EMA computations: per symbol -> {(metric, span, tf): (value, end_ts, computed_at_ms)}
        self._ema_bias_state: dict[tuple[str, tuple], tuple[float, float]] = {}
        self._ema_cache: Dict[
            str, Dict[Tuple[str, float, str], Tuple[float, int, int] | _RmsEmaMemo]
        ] = {}
        self._ema_invalidation_gen: Dict[Tuple[str, int], int] = {}
        self._ema_inputs: Dict[str, Dict[Tuple[str, float, str], np.ndarray]] = {}
        # Compatibility attribute retained for older monitor/tool code.  The
        # candlestick manager no longer owns current in-progress prices.
        self._current_close_cache: Dict[str, Tuple[float, int]] = {}
        self._tf_range_cache: Dict[str, OrderedDict[Tuple[str, int, int], _NativeRangeMemo]] = {}
        self._tf_range_cache_cap = 8
        self._candidate_probe = ContextVar("candidate_probe", default=None)
        self._native_gap_retries: Dict[Tuple[str, str], List[_NativeGapRetry]] = {}
        self._projected_open_tail_ema_cache: Dict[
            str,
            OrderedDict[
                Tuple[Any, ...],
                Dict[str, Dict[float, float]],
            ],
        ] = {}
        self._projected_open_tail_ema_cache_cap = 4
        self._step_warning_keys: set[Tuple[str, str, str]] = set()
        # Deduplication for zero-candle synthesis warnings - only warn once per unique gap
        # Key: (symbol, first_ts) to identify a gap by its starting point
        # The end timestamp changes as time passes, but the start identifies the gap origin
        self._synth_gap_warned: set[Tuple[str, int]] = set()
        # Batch mode for startup: when enabled, collect warnings and log summary later
        self._synth_candle_batch_mode: bool = False
        # symbol -> {"count": int, "min_ts": int, "max_ts": int} during batch
        self._synth_candle_batch: Dict[str, Dict[str, int]] = {}
        # Batch mode for candle replacement logs: collect replacements and log summary at INFO
        self._candle_replace_batch_mode: bool = False
        self._candle_replace_batch: Dict[str, int] = {}  # symbol -> count replaced during batch
        # Track which timestamps were synthesized (per symbol) for EMA recomputation detection
        # When real data arrives for a previously synthetic timestamp, EMAs should be recomputed
        self._synthetic_timestamps: Dict[str, set[int]] = {}  # symbol -> set of synthetic ts (ms)
        self._ohlc_repair_state: Dict[str, Dict[str, Any]] = {}
        self._ohlc_repair_observer: Optional[Callable[[Dict[str, Any]], None]] = None
        # Timeout parameters for cross-process fetch locks
        self._lock_timeout_seconds = float(_LOCK_TIMEOUT_SECONDS)
        if lock_timeout_seconds is not None:
            try:
                candidate = float(lock_timeout_seconds)
                if candidate > 0.0 and math.isfinite(candidate):
                    self._lock_timeout_seconds = candidate
            except Exception:
                pass
        self._lock_stale_seconds = float(_LOCK_STALE_SECONDS)
        self._lock_backoff_initial = float(_LOCK_BACKOFF_INITIAL)
        self._lock_backoff_max = float(_LOCK_BACKOFF_MAX)
        self._lock_hold_timeout_seconds = max(60.0, self._lock_timeout_seconds * 6.0)
        # Reentrant bookkeeping for portalocker fetch locks: key -> _LockRecord.
        # Reentrancy is valid only within the owning asyncio task; a different
        # coroutine using this manager must wait for the same symbol/timeframe.
        self._held_fetch_locks: Dict[Tuple[str, str], _LockRecord] = {}
        self._fetch_lock_watchdogs: Dict[Tuple[str, str], asyncio.Task] = {}
        self._shutdown_guard = threading.Lock()
        self._closed = False
        atexit.register(self._cleanup_on_exit)

        # Startup checks only the current store. Historical conversion is an
        # explicit offline import and never consumes or renames legacy sources.
        ohlcv_cache_base = _ensure_legacy_ohlcv_cache_base(self.cache_dir)
        self._compress_gaps = (Path(ohlcv_cache_base) / MARKER).is_file()
        GATEIO_CACHE_CUTOFF_DATE = "2026-02-07"
        if self.exchange_name == "gateio" and GATEIO_CACHE_CUTOFF_DATE:
            _quarantine_gateio_cache_if_stale(ohlcv_cache_base, GATEIO_CACHE_CUTOFF_DATE)
        try:
            with portalocker.Lock(
                os.path.join(ohlcv_cache_base, ".startup-integrity.lock"),
                timeout=0.1, fail_when_locked=True,
            ):
                try:
                    _quarantine_root_level_timeframe_debris(ohlcv_cache_base)
                except Exception as exc:
                    logging.error(
                        "Root-level OHLCV cache cleanup failed (non-fatal). Continuing "
                        "error_type=%s cache_base=%s",
                        bounded_exception_type(exc), ohlcv_cache_base,
                    )
        except portalocker.exceptions.LockException:
            pass  # Another startup owns this current-store integrity check.

        self._setup_logging()

        # Initialize optional global semaphore for remote calls
        try:
            mcr = None if max_concurrent_requests in (None, 0) else int(max_concurrent_requests)
            self._net_sem = asyncio.Semaphore(mcr) if (mcr and mcr > 0) else None
        except Exception:
            self._net_sem = None

        # Global rate limit coordination: when a rate limit is hit, all concurrent
        # requests pause until this timestamp (prevents thundering herd retries)
        self._rest_failure_deadlines: OrderedDict[Tuple[str, str, int, int], float] = OrderedDict()
        self._rate_limit_until: float = 0.0
        self._rate_limit_lock = asyncio.Lock()
        self._rate_limit_count: int = 0
        self._remote_fetch_spacing_lock = asyncio.Lock()
        try:
            self._remote_fetch_min_interval_ms = max(
                0.0,
                float(remote_fetch_min_interval_ms)
                if remote_fetch_min_interval_ms is not None
                else 0.0,
            )
        except Exception:
            self._remote_fetch_min_interval_ms = 0.0
        self._remote_fetch_last_started: float | None = None

        # Persistent HTTP session for archive fetches (created lazily)
        self._http_session: Optional["aiohttp.ClientSession"] = None
        self._http_session_lock = asyncio.Lock()

        # fetch controls
        # Base timeframe for storage/fetching is always 1m; higher TFs are per-call
        self._ccxt_timeframe = "1m"
        # Determine exchange id and adjust defaults per exchange quirks
        client_id = getattr(self.exchange, "id", self.exchange_name) or self.exchange_name
        self._ex_id = (
            "gateio"
            if str(client_id).lower() == "gate" and self.exchange_name == "gateio"
            else client_id
        )
        self._ccxt_limit_default = 1000
        self._ccxt_page_overlap_candles = 0
        self._record_payload_gaps_as_known = False
        self._ccxt_since_exclusive = False
        self._ccxt_limit_probe_done = False
        self._gateio_recent_window_clip_warned: set[str] = set()
        if isinstance(self._ex_id, str) and "bitget" in self._ex_id.lower():
            # Bitget often serves 1m klines with 200 limit per page
            self._ccxt_limit_default = 200
            # Overlap page boundaries to avoid missing the boundary candle
            self._ccxt_page_overlap_candles = 1
            # Bitget since parameter behaves as exclusive for 1m OHLCV
            self._ccxt_since_exclusive = True
            # Probe at runtime to see if Bitget now accepts >200 rows per page
            self._ccxt_limit_probe_done = False
        if isinstance(self._ex_id, str) and "kucoin" in self._ex_id.lower():
            # KuCoin futures returns max 200 rows per OHLCV call and can be sparse (trade-only minutes).
            self._ccxt_limit_default = 200
            # Overlap page boundaries to validate gaps between fetches.
            self._ccxt_page_overlap_candles = 1
            # Gaps inside a single payload are considered verified no-trade gaps.
            self._record_payload_gaps_as_known = True
            # KuCoin since behaves as exclusive for 1m OHLCV.
            self._ccxt_since_exclusive = True
        if isinstance(self._ex_id, str) and self._ex_id.lower() == "lighter":
            self._ccxt_limit_default = 500
        if isinstance(self._ex_id, str) and "bitunix" in self._ex_id.lower():
            # Bitunix futures caps every kline response at 200 rows.
            self._ccxt_limit_default = 200
        if isinstance(self._ex_id, str) and "okx" in self._ex_id.lower():
            # Standard OKX trade candles are capped by the CCXT adapter.
            self._ccxt_limit_default = 300

        # Optional per-page range logging for selected symbols (debug pagination)
        self._page_debug_all = False
        self._page_debug_symbols: set[str] = set()
        if page_debug_symbols:
            try:
                for sym in page_debug_symbols:
                    if sym is None:
                        continue
                    sym_str = str(sym).strip()
                    if not sym_str:
                        continue
                    if sym_str == "*":
                        self._page_debug_all = True
                    else:
                        self._page_debug_symbols.add(sym_str)
            except Exception:
                self._page_debug_symbols = set()

    def set_stop_requested_callback(self, callback: Optional[Callable[[], bool]]) -> None:
        """Install a shutdown hook used by live bots to abort non-critical candle work."""
        self._stop_requested_callback = callback

    def _shutdown_requested(self) -> bool:
        callback = getattr(self, "_stop_requested_callback", None)
        if not callable(callback):
            return False
        try:
            return bool(callback())
        except Exception:
            return False

    def _raise_if_shutdown_requested(self, stage: str) -> None:
        if self._shutdown_requested():
            self._log("debug", "shutdown_abort", stage=stage)
            raise asyncio.CancelledError(f"candlestick manager shutdown during {stage}")

    async def _sleep_interruptible(self, seconds: float, *, stage: str) -> None:
        remaining = max(0.0, float(seconds))
        while remaining > 0.0:
            self._raise_if_shutdown_requested(stage)
            budget_remaining = self._remote_fetch_time_remaining()
            chunk = min(remaining, 0.25)
            if budget_remaining is not None:
                chunk = min(chunk, budget_remaining)
            await asyncio.sleep(chunk)
            remaining -= chunk
        self._raise_if_shutdown_requested(stage)

    # ----- Logging -----

    def _setup_logging(self) -> None:
        trace_level = getattr(logging, "TRACE", None)
        if not isinstance(trace_level, int):
            trace_level = 5
            logging.addLevelName(trace_level, "TRACE")
            setattr(logging, "TRACE", trace_level)
        level_map = {
            0: logging.WARNING,
            1: logging.INFO,
            2: logging.DEBUG,
            3: trace_level,
        }
        desired_level = level_map.get(self.debug_level, logging.INFO)
        self.log = logging.getLogger("passivbot.candlestick_manager")
        self.log.setLevel(desired_level)

    def start_synth_candle_batch(self) -> None:
        """Start batching zero-candle synthesis warnings for later aggregated logging."""
        self._synth_candle_batch_mode = True
        self._synth_candle_batch.clear()

    def _sparse_ohlcv_gaps_are_expected(self) -> bool:
        exid = (self._ex_id or "").lower() if isinstance(self._ex_id, str) else ""
        return "kucoin" in exid

    def flush_synth_candle_batch(self) -> None:
        """Log aggregated zero-candle synthesis summary and exit batch mode."""
        self._synth_candle_batch_mode = False
        if not self._synth_candle_batch:
            return
        total_symbols = len(self._synth_candle_batch)
        total_candles = sum(v.get("count", 0) for v in self._synth_candle_batch.values())
        # KuCoin futures commonly omits no-trade minutes. Large zero-volume synthesis
        # batches are expected there and should be visible without looking like data corruption.
        sparse_expected = self._sparse_ohlcv_gaps_are_expected()
        log_fn = self.log.info if sparse_expected or total_candles <= 1000 else self.log.warning

        def _fmt_range(min_ts: Optional[int], max_ts: Optional[int]) -> str:
            try:
                from datetime import datetime, timezone

                if min_ts is None or max_ts is None:
                    return "-"
                start = datetime.fromtimestamp(int(min_ts) / 1000, tz=timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M"
                )
                end = datetime.fromtimestamp(int(max_ts) / 1000, tz=timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M"
                )
                return f"{start} to {end}" if start != end else start
            except Exception:
                return "-"

        if total_symbols == 1:
            symbol, meta = next(iter(self._synth_candle_batch.items()))
            count = int(meta.get("count", 0))
            rng = _fmt_range(meta.get("min_ts"), meta.get("max_ts"))
            suffix = (
                " | expected on sparse KuCoin no-trade minutes"
                if sparse_expected
                else ""
            )
            log_fn(
                "[candle] synthesized %d zero-candle%s for %s at %s "
                "(no data for requested minutes)%s",
                count,
                "s" if count > 1 else "",
                _log_symbol(symbol),
                rng,
                suffix,
            )
        else:
            # Log top symbols by synthesized count (limit to keep logs concise)
            top_n = 5
            sorted_syms = sorted(
                self._synth_candle_batch.items(),
                key=lambda kv: int(kv[1].get("count", 0)),
                reverse=True,
            )
            top_parts = []
            for sym, meta in sorted_syms[:top_n]:
                count = int(meta.get("count", 0))
                rng = _fmt_range(meta.get("min_ts"), meta.get("max_ts"))
                top_parts.append(f"{_log_symbol(sym)}:{count}@{rng}")
            extra = total_symbols - min(top_n, total_symbols)
            top_str = ", ".join(top_parts)
            if extra > 0:
                top_str = f"{top_str} (+{extra} more)"
            suffix = (
                " | expected on sparse KuCoin no-trade minutes"
                if sparse_expected
                else ""
            )
            log_fn(
                "[candle] synthesized %d zero-candle%s across %d symbols "
                "(no data for requested minutes) top=%s%s",
                total_candles,
                "s" if total_candles > 1 else "",
                total_symbols,
                top_str,
                suffix,
            )
        self._synth_candle_batch.clear()

    def start_candle_replace_batch(self) -> None:
        """Start batching candle replacement logs for later aggregated logging."""
        self._candle_replace_batch_mode = True
        self._candle_replace_batch.clear()

    def flush_candle_replace_batch(self) -> None:
        """Log aggregated candle replacement summary at INFO and exit batch mode."""
        self._candle_replace_batch_mode = False
        if not self._candle_replace_batch:
            return
        total_symbols = len(self._candle_replace_batch)
        total_candles = sum(self._candle_replace_batch.values())
        if total_symbols == 1:
            symbol, count = next(iter(self._candle_replace_batch.items()))
            self.log.info(
                "[candle] %s: real data replaced %d synthetic candle%s, EMA cache invalidated",
                _log_symbol(symbol),
                count,
                "s" if count > 1 else "",
            )
        else:
            self.log.info(
                "[candle] real data replaced %d synthetic candle%s across %d symbols, EMA caches invalidated",
                total_candles,
                "s" if total_candles > 1 else "",
                total_symbols,
            )
        self._candle_replace_batch.clear()

    # ----- Retention helpers -----

    def release_exit_hook(self) -> None:
        """Release held fetch locks and unregister this manager's exit hook.

        ``atexit`` holds a strong reference to the bound hook. A manager retired
        by an in-process restart must drop it, or the manager, its candle caches
        and every object its callbacks reference stay alive until process exit.
        """
        self._cleanup_on_exit()
        atexit.unregister(self._cleanup_on_exit)

    def _cleanup_on_exit(self) -> None:
        with self._shutdown_guard:
            if self._closed:
                return
            self._closed = True
        records = list(self._held_fetch_locks.values())
        self._held_fetch_locks.clear()
        watchdogs = list(self._fetch_lock_watchdogs.values())
        self._fetch_lock_watchdogs.clear()
        for task in watchdogs:
            task.cancel()
        for record in records:
            self._release_lock_sync(record)

    def _now_ms(self) -> int:
        """Return this manager's time source.

        Live bots use UTC wall time. Fake-live replay installs a scenario-time
        callback so completed-candle/EMA windows advance with the fake exchange.
        """
        callback = getattr(self, "_now_ms_callback", None)
        if callback is not None:
            try:
                now = int(callback())
                if now > 0:
                    return now
            except Exception:
                pass
        return _utc_now_ms()

    def _release_lock_sync(self, record: _LockRecord) -> None:
        try:
            record.lock.release()
        except Exception:
            pass

    @contextmanager
    def remote_fetch_budget(self, seconds: float):
        """Bound a live caller's remote work while keeping local reads available.

        Child tasks inherit the same deadline. Nested budgets may shorten it but
        never restart it. No deadline is installed for ordinary historical tools.
        """
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("remote candle budget must be finite and positive")
        variable = getattr(self, "_remote_fetch_deadline", None)
        if variable is None:
            variable = self._remote_fetch_deadline = ContextVar(
                "candle_remote_fetch_deadline", default=None
            )
        previous = variable.get()
        deadline = time.monotonic() + seconds
        if previous is not None:
            deadline = min(deadline, previous)
        token = variable.set(deadline)
        try:
            yield
        finally:
            variable.reset(token)
            if time.monotonic() >= deadline:
                self._throttled_warning(
                    "remote_fetch_budget_expired",
                    "remote_fetch_budget_expired",
                    budget_seconds=seconds,
                    action="defer_unavailable_inputs",
                )

    def _remote_fetch_time_remaining(self) -> float | None:
        variable = getattr(self, "_remote_fetch_deadline", None)
        deadline = None if variable is None else variable.get()
        if deadline is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("live candle acquisition budget expired")
        return remaining

    async def _release_lock(
        self, lock: portalocker.Lock, symbol: str, timeframe: str
    ) -> None:
        """Release a fetch lock while preserving its shared filesystem identity."""
        try:
            # Unlocking is nonblocking. Keep acquisition/release in the owning
            # task so cancellation cannot leave an unregistered OS lock behind.
            lock.release()
        except portalocker.exceptions.LockException as exc:
            self._log(
                "warning",
                "fetch_lock_release_failed",
                symbol=symbol,
                timeframe=timeframe,
                error_type=bounded_exception_type(exc),
            )
        except Exception as exc:
            self._log(
                "warning",
                "fetch_lock_release_error",
                symbol=symbol,
                timeframe=timeframe,
                error_type=bounded_exception_type(exc),
            )

    def _touch_lockfile(
        self,
        path: str,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        acquired_at: float | None = None,
        attempt: int | None = None,
    ) -> None:
        payload = {
            "pid": os.getpid(),
            "exchange": str(self.exchange_name),
            "symbol": symbol,
            "timeframe": timeframe,
            "acquired_at": float(acquired_at if acquired_at is not None else time.time()),
            "attempt": attempt,
        }
        try:
            task = asyncio.current_task()
            if task is not None:
                payload["task"] = task.get_name()
        except RuntimeError:
            pass
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, sort_keys=True)
        except FileNotFoundError:
            return
        except Exception:
            with suppress(Exception):
                os.utime(path, None)

    def _read_lockfile_owner(self, path: str, *, compact: bool = False) -> str:
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            return "-"
        if not isinstance(payload, dict):
            return "-"
        bits = []
        keys = (
            ("pid", "task", "attempt")
            if compact
            else ("pid", "exchange", "symbol", "timeframe", "task", "attempt")
        )
        for key in keys:
            value = payload.get(key)
            if value is not None:
                bits.append(f"{key}={value}")
        acquired_at = payload.get("acquired_at")
        if acquired_at is not None:
            try:
                bits.append(f"held_s={max(0.0, time.time() - float(acquired_at)):.1f}")
            except Exception:
                pass
        return " ".join(bits) if bits else "-"

    def _cancel_fetch_lock_watchdog(self, key: Tuple[str, str]) -> None:
        task = self._fetch_lock_watchdogs.pop(key, None)
        if task is not None:
            task.cancel()

    def _start_fetch_lock_watchdog(
        self,
        key: Tuple[str, str],
        *,
        symbol: str,
        timeframe: str,
        acquired_at: float,
    ) -> None:
        timeout_s = float(getattr(self, "_lock_hold_timeout_seconds", 0.0) or 0.0)
        if timeout_s <= 0.0 or not math.isfinite(timeout_s):
            return

        async def _watchdog() -> None:
            try:
                await asyncio.sleep(timeout_s)
            except asyncio.CancelledError:
                return
            record = self._held_fetch_locks.get(key)
            if record is None or float(record.acquired_at) != float(acquired_at):
                return
            owner = self._read_lockfile_owner(record.path, compact=True)
            self._log(
                "warning",
                "fetch_lock_hold_timeout",
                symbol=symbol,
                timeframe=timeframe,
                owner=owner,
            )

        self._cancel_fetch_lock_watchdog(key)
        self._fetch_lock_watchdogs[key] = asyncio.create_task(_watchdog())

    def _lockfile_age(self, path: str) -> Optional[float]:
        try:
            mtime = os.path.getmtime(path)
        except FileNotFoundError:
            return None
        except Exception:
            return None
        return time.time() - mtime

    def _enforce_memory_retention(self, symbol: str) -> None:
        try:
            arr = self._cache.get(symbol)
            if arr is None or arr.size == 0:
                return
            nmax = self.max_memory_candles_per_symbol
            if nmax > 0 and arr.shape[0] > nmax:
                # keep last nmax by ts
                arr = np.sort(arr, order="ts")
                self._cache[symbol] = arr[-nmax:].copy()
        except Exception:
            return

    def _merge_disk_rows_into_memory(self, symbol: str, rows: np.ndarray) -> np.ndarray:
        merged = self._merge_overwrite(self._ensure_symbol_cache(symbol), rows)
        limit = self.max_memory_candles_per_symbol
        retained = merged[-limit:] if limit > 0 else merged
        # The query owns the full merge. Retention must not keep its backing
        # allocation alive, and callers must be free to mutate their result.
        self._cache[symbol] = retained.copy()
        return merged

    def _enforce_disk_retention(
        self, symbol: str, timeframe: Optional[str] = None, *, tf: Optional[str] = None
    ) -> None:
        try:
            tf_norm = self._normalize_timeframe_arg(timeframe, tf)
            idx = self._ensure_symbol_index(symbol, tf=tf_norm)
            shards = idx.get("shards", {})
            if not shards:
                return
            # Sum counts; if over limit, delete oldest shard files until within limit
            total = 0
            items = []
            for k, v in shards.items():
                try:
                    count = int(v.get("count", 0))
                except Exception:
                    count = 0
                total += count
                items.append((k, v))
            limit = self.max_disk_candles_per_symbol_per_tf
            if limit <= 0 or total <= limit:
                return
            # Sort shards by date_key ascending (oldest first)
            items.sort(key=lambda x: x[0])
            # Remove oldest until under limit
            for date_key, meta in items:
                path = meta.get("path")
                try:
                    if path and os.path.exists(path):
                        os.remove(path)
                except Exception:
                    pass
                # update index
                try:
                    cnt = int(meta.get("count", 0))
                except Exception:
                    cnt = 0
                total -= cnt
                shards.pop(date_key, None)
                if total <= limit:
                    break
            # persist updated index
            idx["shards"] = shards
            key = f"{symbol}::{tf_norm}"
            self._index[key] = idx
            self.__dict__.setdefault("_pending_dirty_kind", {})[key] = "rewrite"
            self._save_index(symbol, tf=tf_norm)
        except Exception:
            return

    # ----- Logging helpers -----

    @staticmethod
    def _fmt_ts(ms: Optional[int]) -> str:
        try:
            return (
                time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(int(ms) / 1000.0))
                if ms is not None
                else "-"
            )
        except Exception:
            return str(ms)

    def _log(self, level: str, event: str, **fields) -> None:
        if level == "debug":
            # Levels 0–3 select disabled, network, debug, or trace diagnostics.
            if self.debug_level <= 0:
                return
            if self.debug_level == 1 and not (
                isinstance(event, str) and event.startswith(("ccxt_", "archive_"))
            ):
                return
            if event in _CANDLE_TRACE_EVENTS:
                if self.debug_level < 3:
                    return
                log_level = int(getattr(logging, "TRACE", 5))
            else:
                log_level = logging.DEBUG
        elif level == "info":
            log_level = logging.INFO
        elif level == "warning":
            log_level = logging.WARNING
        else:
            log_level = logging.ERROR
        if not self.log.isEnabledFor(log_level):
            return

        try:
            ex = getattr(self, "_ex_id", self.exchange_name)
        except Exception:
            ex = self.exchange_name
        base = [f"[candle] event={event}"]
        # In debug modes, include caller info for traceability. The bounded OHLCV
        # failure warning retains its incident signature without this low-value detail.
        if self.debug_level >= 1 and event != "ccxt_fetch_ohlcv_failed":
            try:
                caller = get_caller_name()
                base.append(f"called_by={caller}")
            except Exception:
                pass
        base.append(f"exchange={ex}")
        parts = []
        for k, v in fields.items():
            if k.endswith("_ts") and isinstance(v, (int, np.integer)):
                parts.append(f"{k}={self._fmt_ts(int(v))}")
            elif k == "symbol":
                parts.append(f"{k}={_log_symbol(v)}")
            else:
                parts.append(f"{k}={v}")
        self.log.log(log_level, " ".join(base + parts))

    def _progress_log(self, key: Tuple[str, str, str], event: str, **fields) -> None:
        """Emit throttled DEBUG progress logs when enabled."""
        if self._progress_log_interval_seconds <= 0.0:
            return
        now = time.monotonic()
        last = self._progress_last_log.get(key, 0.0)
        if (now - last) < self._progress_log_interval_seconds:
            return
        self._progress_last_log[key] = now
        self._log("debug", event, **fields)

    def _record_skipped_trailing_gap(
        self,
        *,
        symbol: Optional[str],
        requested_end_ts: int,
        actual_end_ts: int,
        skipped_minutes: int,
    ) -> None:
        """Aggregate open-tail skip diagnostics instead of logging per EMA call."""
        if self.debug_level <= 0:
            return
        try:
            caller = get_caller_name()
        except Exception:
            caller = "-"
        key = (_log_symbol(symbol) if symbol else "-", caller)
        item = self._skipped_trailing_gap_summary.setdefault(
            key, {"count": 0, "max_minutes": 0, "latest_requested": 0, "latest_actual": 0}
        )
        item["count"] += 1
        item["max_minutes"] = max(int(item["max_minutes"]), int(skipped_minutes))
        item["latest_requested"] = max(int(item["latest_requested"]), int(requested_end_ts))
        item["latest_actual"] = max(int(item["latest_actual"]), int(actual_end_ts))
        now = time.monotonic()
        total = sum(int(v["count"]) for v in self._skipped_trailing_gap_summary.values())
        if total < 250 and (now - self._skipped_trailing_gap_summary_last_log) < 300.0:
            return
        self._skipped_trailing_gap_summary_last_log = now
        top_items = sorted(
            self._skipped_trailing_gap_summary.items(),
            key=lambda kv: (-int(kv[1]["count"]), -int(kv[1]["max_minutes"])),
        )[:8]
        details = "; ".join(
            f"{sym} caller={caller} count={data['count']} max_gap={data['max_minutes']}m"
            for (sym, caller), data in top_items
        )
        self.log.debug(
            "[candle] skipped trailing gap summary | total=%d groups=%d%s",
            total,
            len(self._skipped_trailing_gap_summary),
            f" | {details}" if details else "",
        )
        self._skipped_trailing_gap_summary.clear()

    def _log_persistent_gap_summary(self) -> None:
        """Log accumulated persistent gap summary if any, throttled to once per 30 min."""
        if not hasattr(self, "_persistent_gap_summary") or not self._persistent_gap_summary:
            return
        now = time.monotonic()
        last = getattr(self, "_persistent_gap_summary_last_log", 0.0)
        if (now - last) < 1800.0:  # Only log summary once per 30 minutes
            return
        self._persistent_gap_summary_last_log = now
        summary = self._persistent_gap_summary
        total = sum(summary.values())
        symbols = ", ".join(
            f"{_log_symbol(s)}:{c}" for s, c in sorted(summary.items())[:5]
        )
        if len(summary) > 5:
            symbols += f", +{len(summary) - 5} more"
        self.log.info(
            "[candle] persistent gaps: %d across %d symbols (%s). Use --force-refetch-gaps to retry.",
            total,
            len(summary),
            symbols,
        )
        self._persistent_gap_summary.clear()

    def _throttled_warning(self, throttle_key: str, event: str, **fields) -> None:
        """Emit a warning at most once per throttle window (default 5 min).

        Use this for warnings that may repeat frequently but only need to
        inform the user once. After the throttle window expires, the warning
        will be emitted again if the condition persists.
        """
        now = time.monotonic()
        last = self._warning_last_log.get(throttle_key)
        if last is not None and (now - last) < self._warning_throttle_seconds:
            return
        self._warning_last_log[throttle_key] = now
        self._log("warning", event, **fields)

    def _record_strict_gap(self, symbol: str, missing_count: int) -> None:
        """Accumulate strict gap counts for summary logging."""
        self._strict_gaps_summary[symbol] = self._strict_gaps_summary.get(symbol, 0) + missing_count

    def _log_strict_gaps_summary(self) -> None:
        """Log accumulated strict gap summary if any, throttled to once per 15 min."""
        if not self._strict_gaps_summary:
            return
        now = time.monotonic()
        if (now - self._strict_gaps_summary_last_log) < self._strict_gaps_summary_interval:
            return
        self._strict_gaps_summary_last_log = now
        summary = self._strict_gaps_summary
        total = sum(summary.values())
        symbols = ", ".join(f"{s}:{c}" for s, c in sorted(summary.items(), key=lambda x: -x[1])[:5])
        if len(summary) > 5:
            symbols += f", +{len(summary) - 5} more"
        self.log.debug(
            "[candle] strict mode gaps: %d missing candles across %d symbols (%s)",
            total,
            len(summary),
            symbols,
        )
        self._strict_gaps_summary.clear()

    def _emit_remote_fetch(self, payload: Dict[str, Any]) -> None:
        cb = getattr(self, "_remote_fetch_callback", None)
        if cb is None:
            return
        try:
            cb(sanitize_remote_fetch_diagnostic(payload))
        except Exception:
            # Must never break the fetch path due to logging/progress UI.
            return

    def set_persist_batch_observer(
        self,
        observer: Optional[Callable[[str, str, np.ndarray], None]],
    ) -> None:
        self._persist_batch_observer = observer

    def set_disk_load_observer(
        self,
        observer: Optional[Callable[[Dict[str, Any]], None]],
    ) -> None:
        self._disk_load_observer = observer

    def _emit_disk_load_observer(self, payload: Dict[str, Any]) -> None:
        observer = self._disk_load_observer
        if observer is None:
            return
        try:
            observer(payload)
        except Exception:
            # Observability hooks must never break cache loading or trading.
            return

    def set_index_contention_observer(
        self,
        observer: Optional[Callable[[Dict[str, Any]], None]],
    ) -> None:
        self._index_contention_observer = observer

    def _emit_index_contention_observer(self, payload: Dict[str, Any]) -> None:
        observer = self._index_contention_observer
        if observer is None:
            return
        try:
            observer(payload)
        except Exception:
            # Observability hooks must never break cache loading or trading.
            return

    # ----- Paths and index -----

    def _symbol_dir(
        self, symbol: str, timeframe: Optional[str] = None, *, tf: Optional[str] = None
    ) -> str:
        sym = _sanitize_symbol(symbol)
        tf_dir = self._normalize_timeframe_arg(timeframe, tf)
        return str(Path(self.cache_dir) / "ohlcv" / self.exchange_name / tf_dir / sym)

    def _index_path(
        self, symbol: str, timeframe: Optional[str] = None, *, tf: Optional[str] = None
    ) -> str:
        return str(Path(self._symbol_dir(symbol, timeframe=timeframe, tf=tf)) / "index.json")

    def _shard_path(
        self,
        symbol: str,
        date_key: str,
        timeframe: Optional[str] = None,
        *,
        tf: Optional[str] = None,
    ) -> str:
        return str(Path(self._symbol_dir(symbol, timeframe=timeframe, tf=tf)) / f"{date_key}.npy")

    def _recompute_shard_derived_meta(self, idx: dict) -> None:
        """Recompute index bounds which are derived exclusively from shard metadata."""
        shards = idx.get("shards", {})
        if not isinstance(shards, dict):
            shards = {}
            idx["shards"] = shards
        meta = idx.setdefault("meta", {})
        try:
            last_ts = 0
            observed_start_ts: Optional[int] = None
            for shard_meta in shards.values():
                if not isinstance(shard_meta, dict):
                    continue
                mt = shard_meta.get("max_ts")
                if mt is not None:
                    last_ts = max(last_ts, int(mt))
                mi = shard_meta.get("min_ts")
                if mi is not None:
                    observed_start_ts = (
                        int(mi)
                        if observed_start_ts is None
                        else min(observed_start_ts, int(mi))
                    )
            meta["last_final_ts"] = int(last_ts)
            meta["observed_start_ts"] = observed_start_ts
            meta["inception_ts"] = observed_start_ts
        except Exception:
            meta["last_final_ts"] = 0
            meta["observed_start_ts"] = None
            meta["inception_ts"] = None

    def _prune_missing_shards_from_index(self, idx: dict) -> int:
        """Remove shard entries whose files are missing; refresh derived meta fields."""
        try:
            shards = idx.get("shards", {})
            if not isinstance(shards, dict) or not shards:
                return 0
            # Inspect each parent once, rather than stat every historical shard
            # on every websocket update. Do not retain this inventory across
            # calls: external deletion must invalidate cached EMA inputs promptly.
            inventories = {}
            removed = 0
            for day_key, shard_meta in list(shards.items()):
                if not isinstance(shard_meta, dict):
                    continue
                path = shard_meta.get("path")
                if not path:
                    continue
                path = str(path)
                parent, name = os.path.split(path)
                parent = parent or "."
                if parent not in inventories:
                    try:
                        with os.scandir(parent) as entries:
                            inventories[parent] = {
                                entry.name: entry.is_symlink() for entry in entries
                            }
                        if not os.access(parent, os.X_OK):
                            # Listing names needs read permission; checking a
                            # child needs directory search permission as well.
                            inventories[parent] = None
                    except OSError:
                        # Preserve the existing path-specific existence check
                        # when directory enumeration is unavailable.
                        inventories[parent] = None
                inventory = inventories[parent]
                exists = (
                    os.path.exists(path)
                    if inventory is None or inventory.get(name, False)
                    else name in inventory
                )
                if not exists:
                    shards.pop(day_key, None)
                    removed += 1
            if not removed:
                return 0
            idx["shards"] = shards
            self._recompute_shard_derived_meta(idx)
            return int(removed)
        except Exception:
            return 0

    @staticmethod
    def _ema_index_content(index: dict):
        """Content identity excludes refresh/retry bookkeeping."""
        shards = tuple(sorted(
            (str(day), info.get("min_ts"), info.get("max_ts"), info.get("count"), info.get("crc32"))
            for day, info in index.get("shards", {}).items() if isinstance(info, dict)
        ))
        gaps = []
        rows = index.get("meta", {}).get("known_gaps", [])
        if isinstance(rows, _PackedGaps):
            rows = rows.records()
        for gap in rows:
            if isinstance(gap, dict):
                gaps.append((gap.get("start_ts"), gap.get("end_ts"), gap.get("reason")))
            elif isinstance(gap, (list, tuple)) and len(gap) >= 2:
                gaps.append((gap[0], gap[1], None))
        return shards, tuple(gaps)

    def _ensure_symbol_index(
        self, symbol: str, timeframe: Optional[str] = None, *, tf: Optional[str] = None
    ) -> dict:
        tf_norm = self._normalize_timeframe_arg(timeframe, tf)
        key = f"{symbol}::{tf_norm}"
        idx_path = self._index_path(symbol, timeframe=timeframe, tf=tf_norm)
        existing = self._index.get(key)
        cached_mtime = self._index_mtime.get(key)
        try:
            current_mtime = self._index_disk_revision(idx_path)
        except OSError:
            current_mtime = None
        append_path = f"{idx_path}.dirty.append"
        rewrite_path = f"{idx_path}.dirty.rewrite"
        append_rev = self._index_disk_revision(append_path)
        rewrite_rev = self._index_disk_revision(rewrite_path)
        dirty_cache = self.__dict__.setdefault("_index_dirty_rev", {})
        prev_append_rev, prev_rewrite_rev = dirty_cache.get(key, (None, None))
        append_changed = append_rev is not None and append_rev != prev_append_rev
        rewrite_changed = rewrite_rev is not None and rewrite_rev != prev_rewrite_rev
        if append_changed or rewrite_changed:
            state_cache = self.__dict__.setdefault("_index_dirty_state", {})
            prev_append_ns, prev_rewrite_ns = state_cache.get(key, (0, 0))
            new_append_ns = prev_append_ns
            new_rewrite_ns = prev_rewrite_ns
            if append_changed:
                a_ns = self._read_dirty_channel_ns(append_path)
                if a_ns > new_append_ns:
                    new_append_ns = a_ns
            if rewrite_changed:
                r_ns = self._read_dirty_channel_ns(rewrite_path)
                if r_ns > new_rewrite_ns:
                    new_rewrite_ns = r_ns
            dirty_cache[key] = (
                append_rev if append_rev is not None else prev_append_rev,
                rewrite_rev if rewrite_rev is not None else prev_rewrite_rev,
            )
            state_cache[key] = (new_append_ns, new_rewrite_ns)
            self._invalidate_shard_paths_cache(symbol, tf=tf_norm)
            if tf_norm == "1m":
                self._cache.pop(symbol, None)
            if rewrite_changed:
                self._invalidate_scalar_ema_cache(symbol, timeframe=tf_norm)

        if existing is None or cached_mtime != current_mtime:
            idx = {"shards": {}, "meta": {}}
            # Try load from disk
            if current_mtime is not None:
                try:
                    with open(idx_path, "rb") as f:
                        idx = load_index(f)
                except CandleIndexError:
                    raise
                except FileNotFoundError:
                    pass
                except Exception as e:  # pragma: no cover
                    self._log(
                        "warning",
                        "index_load_failed",
                        symbol=symbol,
                        timeframe=tf_norm,
                        error_type=bounded_exception_type(e),
                    )
            if not isinstance(idx, dict):
                idx = {"shards": {}, "meta": {}}
            idx.setdefault("shards", {})
            meta = idx.setdefault("meta", {})
            legacy_history_bounds = (
                "observed_start_ts" not in meta and "authoritative_start_ts" not in meta
            )
            meta.setdefault("known_gaps", [])  # list of [start_ts, end_ts]
            meta.setdefault("last_refresh_ms", 0)
            meta.setdefault("last_final_ts", 0)
            observed_start_ts = meta.get("observed_start_ts", meta.get("inception_ts"))
            meta["observed_start_ts"] = int(observed_start_ts) if observed_start_ts is not None else None
            meta["inception_ts"] = meta["observed_start_ts"]  # legacy alias for earliest observed candle
            meta.setdefault("authoritative_start_ts", None)
            meta.setdefault("authoritative_start_source", None)
            meta.setdefault("inception_ts_probe_ms", 0)
            meta.setdefault("inception_ts_probe_end_ts", 0)
            migrated_pre_inception = False
            if legacy_history_bounds and meta.get("authoritative_start_ts") is None:
                legacy_authoritative_start = self._infer_legacy_authoritative_start_ts(meta)
                if legacy_authoritative_start is not None:
                    meta["authoritative_start_ts"] = int(legacy_authoritative_start)
                    meta["authoritative_start_source"] = "legacy_pre_inception_gap"
                else:
                    original_gaps = list(meta.get("known_gaps", []))
                    retained_gaps = []
                    for gap in original_gaps:
                        if isinstance(gap, dict) and str(gap.get("reason", "")) == "pre_inception":
                            migrated_pre_inception = True
                            continue
                        retained_gaps.append(gap)
                    if migrated_pre_inception:
                        meta["known_gaps"] = retained_gaps

            # Keep index consistent if shard files were deleted.
            removed = self._prune_missing_shards_from_index(idx)
            if removed:
                self._log(
                    "warning",
                    "index_pruned_missing_shards",
                    symbol=symbol,
                    timeframe=tf_norm,
                    removed=removed,
                )
            if isinstance(meta.get("known_gaps"), list):
                _expand_persisted_gap_defaults(meta["known_gaps"])
                meta["known_gaps"] = _own_gaps(meta["known_gaps"])
            if cached_mtime != current_mtime or removed or (existing is None and idx.get("shards")):
                self._invalidate_shard_paths_cache(symbol, tf=tf_norm)
            idx_meta = idx.get("meta") or {}
            idx_rewrite_ns = int(idx_meta.get("dirty_rewrite_ns") or 0)
            idx_rewrite_rev_raw = idx_meta.get("dirty_rewrite_rev")
            idx_rewrite_rev = (
                tuple(int(x) for x in idx_rewrite_rev_raw)
                if isinstance(idx_rewrite_rev_raw, (list, tuple)) and idx_rewrite_rev_raw
                else None
            )
            state_cache = self.__dict__.setdefault("_index_dirty_state", {})
            prev_a, prev_r = state_cache.get(key, (0, 0))
            newer_rewrite = idx_rewrite_ns > prev_r
            if newer_rewrite:
                state_cache[key] = (prev_a, idx_rewrite_ns)
            if existing is not None and (
                newer_rewrite
                or self._ema_index_content(existing) != self._ema_index_content(idx)
            ):
                old_shards, old_gaps = self._ema_index_content(existing)
                new_shards, new_gaps = self._ema_index_content(idx)
                cur_a_rev, cur_r_rev = dirty_cache.get(key, (None, None))
                already_consumed_rewrite = (
                    not newer_rewrite
                    and not removed
                    and old_gaps == new_gaps
                    and set(existing.get("shards") or {}).issubset(idx.get("shards") or {})
                    and idx_rewrite_rev is not None
                    and cur_r_rev is not None
                    and idx_rewrite_rev == cur_r_rev
                    and idx_rewrite_ns > 0
                    and idx_rewrite_ns <= prev_r
                )
                if already_consumed_rewrite:
                    if tf_norm == "1m":
                        self._cache.pop(symbol, None)
                    self._invalidate_rms_ema_cache(symbol, timeframe=tf_norm)
                else:
                    # Another writer changed or removed historical source content.
                    # Its continuation cannot be proven from our bounded EMA window.
                    if tf_norm == "1m":
                        self._cache.pop(symbol, None)
                    self._invalidate_ema_cache(symbol, timeframe=tf_norm)
            elif existing is None and idx.get("shards") and symbol in self._ema_cache:
                self._invalidate_ema_cache(symbol, timeframe=tf_norm)
            self._index[key] = idx
            self._index_mtime[key] = current_mtime
            if migrated_pre_inception:
                self._save_index(symbol, tf=tf_norm)
            self._log(
                "debug",
                "index_reload",
                symbol=symbol,
                timeframe=tf_norm,
                mtime=current_mtime,
                cache_hit=existing is not None,
            )
            return idx

        idx = existing
        # Ensure meta keys even for cached entries (in case earlier versions lacked them)
        idx.setdefault("shards", {})
        meta = idx.setdefault("meta", {})
        legacy_history_bounds = (
            "observed_start_ts" not in meta and "authoritative_start_ts" not in meta
        )
        meta.setdefault("known_gaps", [])
        meta.setdefault("last_refresh_ms", 0)
        meta.setdefault("last_final_ts", 0)
        observed_start_ts = meta.get("observed_start_ts", meta.get("inception_ts"))
        migrated_pre_inception = False
        meta["observed_start_ts"] = int(observed_start_ts) if observed_start_ts is not None else None
        meta["inception_ts"] = meta["observed_start_ts"]
        meta.setdefault("authoritative_start_ts", None)
        meta.setdefault("authoritative_start_source", None)
        if legacy_history_bounds and meta.get("authoritative_start_ts") is None:
            legacy_authoritative_start = self._infer_legacy_authoritative_start_ts(meta)
            if legacy_authoritative_start is not None:
                meta["authoritative_start_ts"] = int(legacy_authoritative_start)
                meta["authoritative_start_source"] = "legacy_pre_inception_gap"
            else:
                original_gaps = list(meta.get("known_gaps", []))
                retained_gaps = []
                for gap in original_gaps:
                    if isinstance(gap, dict) and str(gap.get("reason", "")) == "pre_inception":
                        migrated_pre_inception = True
                        continue
                    retained_gaps.append(gap)
                if migrated_pre_inception:
                    meta["known_gaps"] = retained_gaps

        # Keep cached index consistent if shard files were deleted while running.
        removed = self._prune_missing_shards_from_index(idx)
        if removed:
            self._invalidate_ema_cache(symbol, timeframe=tf_norm)
            self._log(
                "warning",
                "index_pruned_missing_shards",
                symbol=symbol,
                timeframe=tf_norm,
                removed=removed,
            )
        self._index[key] = idx
        self._index_mtime[key] = current_mtime
        if migrated_pre_inception:
            self._save_index(symbol, tf=tf_norm)
        if current_mtime is not None:
            self._log("debug", "index_cached", symbol=symbol, timeframe=tf_norm, mtime=current_mtime)
        return idx

    def _atomic_write_bytes(self, path: str, data: bytes) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        try:
            with open(tmp_path, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            with suppress(OSError):
                os.unlink(tmp_path)
            raise

    def _index_write_lock(self, index_path: str):
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        # The live loop must not wait on another process's index lock.
        return portalocker.Lock(
            index_path + ".lock", timeout=0, fail_when_locked=True
        )

    @staticmethod
    def _index_disk_revision(path: str) -> tuple[int, ...] | None:
        try:
            stat = os.stat(path)
        except FileNotFoundError:
            return None
        return CandlestickManager._disk_stat_identity(stat)

    @staticmethod
    def _read_dirty_channel_ns(path: str) -> int:
        """Read a monotonic nanosecond timestamp from one dirty marker channel.

        Returns ``0`` only when the marker file does not exist; real filesystem
        errors (such as ``EIO``) propagate so callers never mistake a read
        failure for an absent rewrite signal.
        """
        try:
            with open(path, "r", encoding="ascii") as f:
                text = f.read().strip()
        except FileNotFoundError:
            return 0
        if not text:
            return 0
        try:
            return int(text.split()[0])
        except ValueError:
            return time.time_ns()

    def _write_dirty_channel(self, path: str) -> Tuple[Optional[tuple[int, ...]], int]:
        """Atomically advance one lock-free dirty marker channel file."""
        prev_ns = self._read_dirty_channel_ns(path)
        now_ns = max(time.time_ns(), prev_ns + 1)
        tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(tmp_path, "wb") as f:
                f.write(f"{now_ns}\n".encode("ascii"))
            os.replace(tmp_path, path)
            rev = self._index_disk_revision(path)
            return rev, now_ns
        except OSError:
            with suppress(OSError):
                os.unlink(tmp_path)
            raise

    def _touch_index_dirty_marker(
        self, idx_path: str, *, kind: str = "rewrite"
    ) -> Tuple[Optional[tuple[int, ...]], int, Optional[tuple[int, ...]], int]:
        """Atomically bump independent append/rewrite dirty marker channels.

        Append-only writes only touch ``index.json.dirty.append`` and never read
        or replace ``index.json.dirty.rewrite``, so concurrent appends (or read
        errors) can never overwrite a peer's rewrite signal.
        """
        append_rev: Optional[tuple[int, ...]] = None
        append_ns = 0
        rewrite_rev: Optional[tuple[int, ...]] = None
        rewrite_ns = 0
        if kind == "rewrite":
            rewrite_rev, rewrite_ns = self._write_dirty_channel(f"{idx_path}.dirty.rewrite")
        append_rev, append_ns = self._write_dirty_channel(f"{idx_path}.dirty.append")
        return append_rev, append_ns, rewrite_rev, rewrite_ns

    def _save_index(
        self, symbol: str, timeframe: Optional[str] = None, *, tf: Optional[str] = None
    ) -> bool:
        tf_norm = self._normalize_timeframe_arg(timeframe, tf)
        key = f"{symbol}::{tf_norm}"
        idx_path = self._index_path(symbol, timeframe=timeframe, tf=tf_norm)
        lock = self._index_write_lock(idx_path)
        pending_dirty = self.__dict__.setdefault("_pending_dirty_kind", {})
        try:
            lock.__enter__()
        except _INDEX_LOCK_CONTENTION_ERRORS as exc:
            if not _is_index_lock_contention(exc):
                raise
            dirty_kind = pending_dirty.get(key)
            if dirty_kind in {"append", "rewrite"}:
                append_rev, new_append, rewrite_rev, new_rewrite = self._touch_index_dirty_marker(
                    idx_path, kind=dirty_kind
                )
                pending_dirty.pop(key, None)
                dirty_cache = self.__dict__.setdefault("_index_dirty_rev", {})
                prev_a_rev, prev_r_rev = dirty_cache.get(key, (None, None))
                dirty_cache[key] = (
                    append_rev if append_rev is not None else prev_a_rev,
                    rewrite_rev if rewrite_rev is not None else prev_r_rev,
                )
                state_cache = self.__dict__.setdefault("_index_dirty_state", {})
                prev_a, prev_r = state_cache.get(key, (0, 0))
                state_cache[key] = (max(prev_a, new_append), max(prev_r, new_rewrite))
            err_type = bounded_exception_type(exc)
            self._emit_index_contention_observer(
                {
                    "symbol": symbol,
                    "timeframe": tf_norm,
                    "operation": "save_index",
                    "error_type": err_type,
                }
            )
            self._throttled_warning(
                f"index_write_contended:{key}",
                "index_write_contended",
                symbol=symbol,
                timeframe=tf_norm,
                error_type=err_type,
            )
            return False
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            idx_obj = self._index[key]
            meta = idx_obj.setdefault("meta", {})
            pending_kind = pending_dirty.get(key)
            current_idx_rev = self._index_disk_revision(idx_path)
            expected_idx_rev = self._index_mtime.get(key)
            if current_idx_rev is not None and current_idx_rev != expected_idx_rev:
                # A peer replaced index.json since this manager last loaded or saved it.
                # Preserve the peer's newer index rather than overwriting it with a stale
                # in-memory snapshot; signal any local durable shard changes through the
                # lock-free dirty channels and invalidate local caches so the next read
                # reloads the peer's index.
                if pending_kind in {"append", "rewrite"}:
                    append_rev, new_append, rewrite_rev, new_rewrite = (
                        self._touch_index_dirty_marker(idx_path, kind=pending_kind)
                    )
                    pending_dirty.pop(key, None)
                    dirty_cache = self.__dict__.setdefault("_index_dirty_rev", {})
                    prev_a_rev, prev_r_rev = dirty_cache.get(key, (None, None))
                    dirty_cache[key] = (
                        append_rev if append_rev is not None else prev_a_rev,
                        rewrite_rev if rewrite_rev is not None else prev_r_rev,
                    )
                    state_cache = self.__dict__.setdefault("_index_dirty_state", {})
                    prev_a, prev_r = state_cache.get(key, (0, 0))
                    state_cache[key] = (max(prev_a, new_append), max(prev_r, new_rewrite))
                self._invalidate_shard_paths_cache(symbol, tf=tf_norm)
                if tf_norm == "1m":
                    self._cache.pop(symbol, None)
                self._invalidate_ema_cache(symbol, timeframe=tf_norm)
                return False
            rewrite_path = f"{idx_path}.dirty.rewrite"
            disk_r_rev = self._index_disk_revision(rewrite_path)
            disk_r = self._read_dirty_channel_ns(rewrite_path)
            had_meta_r = "dirty_rewrite_ns" in meta
            prev_meta_r = meta.get("dirty_rewrite_ns")
            had_meta_rev = "dirty_rewrite_rev" in meta
            prev_meta_rev = meta.get("dirty_rewrite_rev")
            existing_r = int(prev_meta_r or 0)
            if pending_kind == "rewrite":
                new_r = max(time.time_ns(), disk_r + 1, existing_r + 1)
                meta["dirty_rewrite_ns"] = new_r
                meta.pop("dirty_rewrite_rev", None)
            elif disk_r > 0 and disk_r_rev is not None and disk_r >= existing_r:
                meta["dirty_rewrite_ns"] = disk_r
                meta["dirty_rewrite_rev"] = list(disk_r_rev)
            elif existing_r > disk_r:
                meta.pop("dirty_rewrite_rev", None)
            try:
                payload = _dump_candle_index(idx_obj, compress=self._compress_gaps)
                self._atomic_write_bytes(idx_path, payload)
            except BaseException:
                if had_meta_r:
                    meta["dirty_rewrite_ns"] = prev_meta_r
                else:
                    meta.pop("dirty_rewrite_ns", None)
                if had_meta_rev:
                    meta["dirty_rewrite_rev"] = prev_meta_rev
                else:
                    meta.pop("dirty_rewrite_rev", None)
                raise
            pending_dirty.pop(key, None)
            dirty_cache = self.__dict__.setdefault("_index_dirty_rev", {})
            prev_a_rev, prev_r_rev = dirty_cache.get(key, (None, None))
            state_cache = self.__dict__.setdefault("_index_dirty_state", {})
            prev_a, prev_r = state_cache.get(key, (0, 0))
            if disk_r_rev is not None and disk_r_rev != prev_r_rev:
                # A peer published a rewrite under contention before this flush completed;
                # invalidate local continuation state before acknowledging the peer's marker.
                self._invalidate_shard_paths_cache(symbol, tf=tf_norm)
                if tf_norm == "1m":
                    self._cache.pop(symbol, None)
                self._invalidate_scalar_ema_cache(symbol, timeframe=tf_norm)
                dirty_cache[key] = (prev_a_rev, disk_r_rev)
            if meta.get("dirty_rewrite_ns"):
                state_cache[key] = (prev_a, max(prev_r, int(meta["dirty_rewrite_ns"])))
            self._index_mtime[key] = None
            with suppress(OSError):
                self._index_mtime[key] = self._index_disk_revision(idx_path)
            return True
        except BaseException:
            exc_info = sys.exc_info()
            raise
        finally:
            lock.__exit__(*exc_info)

    async def _save_empty_refresh_checkpoint(self, symbol: str, last_refresh_ms: int) -> bool:
        """Stage the index off-loop, publishing only against its original revision."""
        key = f"{symbol}::1m"
        path = self._index_path(symbol, tf="1m")
        async with self._index_stage_slots:
            index = self._ensure_symbol_index(symbol)
            expected_revision = self._index_mtime[key]
            # The serialized form is the content identity checked after staging.
            # Owned gap metadata reuses its revision-bound JSON in all three
            # serializations; any in-place record mutation invalidates it.
            baseline = _dump_candle_index(index, compress=self._compress_gaps)
            updated = {**index, "meta": {**index["meta"], "last_refresh_ms": int(last_refresh_ms)}}
            payload = _dump_candle_index(updated, compress=self._compress_gaps)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write = asyncio.create_task(asyncio.to_thread(_stage_candle_index, path, payload))
            try:
                staged = await asyncio.shield(write)
            except asyncio.CancelledError:
                while not write.done():
                    try:
                        await asyncio.shield(write)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not write.cancelled() and write.exception() is None:
                    with suppress(FileNotFoundError):
                        os.unlink(write.result())
                raise
            try:
                for attempt in range(_EMPTY_REFRESH_CHECKPOINT_LOCK_ATTEMPTS):
                    lock = self._index_write_lock(path)
                    try:
                        lock.__enter__()
                    except _INDEX_LOCK_CONTENTION_ERRORS as exc:
                        if not _is_index_lock_contention(exc):
                            raise
                        if attempt + 1 < _EMPTY_REFRESH_CHECKPOINT_LOCK_ATTEMPTS:
                            await asyncio.sleep(
                                _EMPTY_REFRESH_CHECKPOINT_LOCK_RETRY_BASE_SECONDS * (attempt + 1)
                            )
                            continue
                        err_type = bounded_exception_type(exc)
                        self._emit_index_contention_observer(
                            {
                                "symbol": symbol,
                                "timeframe": "1m",
                                "operation": "save_empty_refresh_checkpoint",
                                "error_type": err_type,
                            }
                        )
                        self._throttled_warning(
                            f"index_write_contended:{key}",
                            "index_write_contended",
                            symbol=symbol,
                            timeframe="1m",
                            error_type=err_type,
                        )
                        return False
                    exc_info: tuple[Any, Any, Any] = (None, None, None)
                    try:
                        current = self._index.get(key)
                        if (
                            self._index_disk_revision(path) != expected_revision
                            or _dump_candle_index(current, compress=self._compress_gaps) != baseline
                        ):
                            self._log(
                                "debug",
                                "empty_refresh_checkpoint_superseded",
                                symbol=symbol,
                                timeframe="1m",
                            )
                            return False
                        os.replace(staged, path)
                        self._index[key] = updated
                        self._index[symbol] = updated
                        self._index_mtime[key] = None
                        with suppress(OSError):
                            self._index_mtime[key] = self._index_disk_revision(path)
                        return True
                    except BaseException:
                        exc_info = sys.exc_info()
                        raise
                    finally:
                        lock.__exit__(*exc_info)
                return False
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(staged)

    def _fetch_lock_path(self, symbol: str, timeframe: str) -> str:
        safe_symbol = _sanitize_symbol(symbol)
        lock_dir = os.path.join(
            self.cache_dir,
            self.exchange_name,
            safe_symbol,
            "locks",
        )
        os.makedirs(lock_dir, exist_ok=True)
        return os.path.join(lock_dir, f"{timeframe}.lock")

    @ema_timing.timed_async_entry("fetch_lock_wait")
    @asynccontextmanager
    async def _acquire_fetch_lock(self, symbol: str, timeframe: Optional[str]) -> AsyncIterator[None]:
        tf_norm = self._normalize_timeframe_arg(timeframe, None)

        lock_path = self._fetch_lock_path(symbol, tf_norm)
        key = (symbol, tf_norm)
        current_task = asyncio.current_task()
        held = self._held_fetch_locks.get(key)
        if held is not None and held.owner_task is current_task:
            self._held_fetch_locks[key] = _LockRecord(
                lock=held.lock,
                path=held.path,
                count=held.count + 1,
                acquired_at=held.acquired_at,
                owner_task=held.owner_task,
            )
            self._log(
                "debug",
                "fetch_lock_reentrant",
                symbol=symbol,
                timeframe=tf_norm,
                depth=held.count + 1,
            )
            try:
                yield
            finally:
                record = self._held_fetch_locks.get(key)
                if record is not None and record.count <= 1:
                    self._held_fetch_locks.pop(key, None)
                    self._cancel_fetch_lock_watchdog(key)
                    await self._release_lock(record.lock, symbol, tf_norm)
                elif record is not None:
                    self._held_fetch_locks[key] = _LockRecord(
                        lock=record.lock,
                        path=record.path,
                        count=record.count - 1,
                        acquired_at=record.acquired_at,
                        owner_task=record.owner_task,
                    )
            return

        backoff = self._lock_backoff_initial
        deadline = time.monotonic() + self._lock_timeout_seconds
        attempt = 0

        while True:
            attempt += 1
            self._raise_if_shutdown_requested("fetch_lock_wait")
            remaining_budget = self._remote_fetch_time_remaining()
            if remaining_budget is not None:
                deadline = min(deadline, time.monotonic() + remaining_budget)
            lock_obj = portalocker.Lock(lock_path, timeout=0, fail_when_locked=True)
            try:
                # timeout=0/fail_when_locked makes this a single nonblocking
                # attempt. A worker thread could acquire after caller cancellation
                # and leak the lock before ownership is registered.
                lock_obj.acquire()
                break
            except portalocker.exceptions.LockException as exc:
                age = self._lockfile_age(lock_path)
                if age is not None and age > self._lock_stale_seconds:
                    self._log(
                        "warning",
                        "fetch_lock_stale_waiting",
                        symbol=symbol,
                        timeframe=tf_norm,
                        age=f"{age:.2f}",
                        lock_path=lock_path,
                        owner=self._read_lockfile_owner(lock_path),
                    )

                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out acquiring candle lock for {symbol} ({tf_norm}) after "
                        f"{self._lock_timeout_seconds:.1f}s"
                    ) from exc

                self._log(
                    "debug",
                    "fetch_lock_wait",
                    symbol=symbol,
                    timeframe=tf_norm,
                    attempt=attempt,
                    error_type=bounded_exception_type(exc),
                )
                await self._sleep_interruptible(
                    min(backoff, max(0.0, deadline - time.monotonic())),
                    stage="fetch_lock_wait",
                )
                backoff = min(backoff * 2.0, self._lock_backoff_max)

        # A lock error raised by protected work belongs to that operation.
        acquired_at = time.time()
        self._touch_lockfile(
            lock_path,
            symbol=symbol,
            timeframe=tf_norm,
            acquired_at=acquired_at,
            attempt=attempt,
        )
        self._held_fetch_locks[key] = _LockRecord(
            lock=lock_obj,
            path=lock_path,
            count=1,
            acquired_at=acquired_at,
            owner_task=current_task,
        )
        self._start_fetch_lock_watchdog(
            key,
            symbol=symbol,
            timeframe=tf_norm,
            acquired_at=acquired_at,
        )
        self._log(
            "debug",
            "fetch_lock_acquired",
            symbol=symbol,
            timeframe=tf_norm,
            attempt=attempt,
        )
        try:
            yield
        finally:
            record = self._held_fetch_locks.pop(key, None)
            self._cancel_fetch_lock_watchdog(key)
            if record is not None:
                await self._release_lock(record.lock, symbol, tf_norm)

    @staticmethod
    def _normalize_timeframe_arg(
        timeframe: Optional[str], tf: Optional[str], default: str = "1m"
    ) -> str:
        """Resolve alias combination to a canonical, lowercase timeframe string."""
        value = tf if tf is not None else timeframe
        if not value:
            return default
        try:
            return str(value).strip().lower() or default
        except Exception:
            return default

    def _ensure_symbol_cache(self, symbol: str) -> np.ndarray:
        arr = self._cache.get(symbol)
        if arr is None:
            arr = np.empty((0,), dtype=CANDLE_DTYPE)
            self._cache[symbol] = arr
        return arr

    # ----- Shard loading helpers -----

    def _iter_shard_paths(
        self,
        symbol: str,
        timeframe: Optional[str] = None,
        *,
        tf: Optional[str] = None,
        refresh: bool = False,
    ) -> Dict[str, str]:
        """Return mapping date_key -> path for available shard files on disk.

        Results are cached per (symbol, tf) to avoid redundant glob scans.
        Call _invalidate_shard_paths_cache(symbol, tf) after saving new shards,
        or pass ``refresh=True`` to rescan the directory on disk.
        """
        tf_norm = self._normalize_timeframe_arg(timeframe, tf)
        cache_key = (symbol, tf_norm)
        if not refresh and cache_key in self._shard_paths_cache:
            return self._shard_paths_cache[cache_key]

        sd = Path(self._symbol_dir(symbol, timeframe=timeframe, tf=tf))
        if not sd.exists():
            # Cache empty result to avoid repeated directory checks
            self._shard_paths_cache[cache_key] = {}
            return {}
        out: Dict[str, str] = {}
        for p in sd.glob("*.npy"):
            name = p.stem  # YYYY-MM-DD
            if len(name) == 10 and name[4] == "-" and name[7] == "-":
                out[name] = str(p)
        self._shard_paths_cache[cache_key] = out
        return out

    def _invalidate_shard_paths_cache(
        self, symbol: str, timeframe: Optional[str] = None, *, tf: Optional[str] = None
    ) -> None:
        """Invalidate the cached shard paths for a symbol/tf after saving new shards."""
        tf_norm = self._normalize_timeframe_arg(timeframe, tf)
        cache_key = (symbol, tf_norm)
        self._shard_paths_cache.pop(cache_key, None)

    def _date_range_of_key(self, date_key: str) -> Tuple[int, int]:
        """Return [start_ms, end_ms] inclusive for a date key YYYY-MM-DD in UTC."""
        # Parse simple date without importing datetime to keep deps minimal
        y, m, d = map(int, date_key.split("-"))
        # Use time.gmtime to compute midnight UTC of that date
        tm = time.struct_time((y, m, d, 0, 0, 0, 0, 0, 0))
        start = int(calendar.timegm(tm)) * 1000
        end = start + 24 * 60 * 60 * 1000 - ONE_MIN_MS
        return start, end

    def _date_key(self, ts_ms: int) -> str:
        """Return YYYY-MM-DD for a UTC ms timestamp."""
        return time.strftime("%Y-%m-%d", time.gmtime(int(ts_ms) / 1000.0))

    def _date_keys_between(self, start_ts: int, end_ts: int) -> Dict[str, Tuple[int, int]]:
        """Return mapping of date_key -> (day_start_ms, day_end_ms) covering [start,end]."""
        # Align to 00:00 UTC of the start day
        first_key = self._date_key(start_ts)
        y, m, d = map(int, first_key.split("-"))
        tm = time.struct_time((y, m, d, 0, 0, 0, 0, 0, 0))
        day_start = int(calendar.timegm(tm)) * 1000
        res: Dict[str, Tuple[int, int]] = {}
        t = day_start
        while t <= end_ts:
            key = self._date_key(t)
            ds, de = self._date_range_of_key(key)
            res[key] = (ds, de)
            t = de + ONE_MIN_MS
        return res

    def _legacy_coin_from_symbol(self, symbol: str) -> str:
        """Return the coin key used by legacy downloader caches."""
        symbol = str(symbol or "")
        if not symbol:
            return ""
        if "/" in symbol:
            base = symbol.split("/", 1)[0]
        elif ":" in symbol:
            base = symbol.split(":", 1)[0]
        else:
            base = symbol
        base = base.strip()
        # Some exchanges encode symbols like "HYPE_USDT:USDT".
        # Legacy downloader caches typically use the base coin only ("HYPE").
        if "_" in base:
            left, right = base.rsplit("_", 1)
            if right in {"USDT", "USDC", "USD", "BUSD"}:
                base = left
        return base

    def _legacy_symbol_code_from_symbol(self, symbol: str) -> str:
        """Return legacy symbol codes used in some historical_data subtrees."""
        try:
            return self._archive_symbol_code(symbol)
        except Exception:
            return ""

    def _legacy_shard_dirs(self, symbol: str, tf: str) -> List[str]:
        if tf != "1m":
            return []
        ex = str(self.exchange_name or "").lower()
        coin = self._legacy_coin_from_symbol(symbol)
        sym_code = self._legacy_symbol_code_from_symbol(symbol)
        out: List[str] = []
        if coin:
            out.append(os.path.join("historical_data", f"ohlcvs_{ex}", coin))
        if ex == "binanceusdm" and sym_code:
            out.append(os.path.join("historical_data", "ohlcvs_futures", sym_code))
        if ex == "bybit" and sym_code:
            out.append(os.path.join("historical_data", "ohlcvs_bybit", sym_code))
        return out

    def _get_legacy_shard_paths(
        self, symbol: str, tf: str, *, strict: bool = False, refresh: bool = False
    ) -> Dict[str, str]:
        """Discover legacy shards; strict/refresh reads rescan on disk."""
        ex = str(self.exchange_name or "").lower()
        key = (ex, str(symbol), str(tf))
        cached = self._legacy_shard_paths_cache.get(key)
        if cached is not None and not strict and not refresh:
            return cached
        mapping: Dict[str, str] = {}
        scanned_dirs: List[str] = []
        for d in self._legacy_shard_dirs(symbol, tf):
            try:
                dp = Path(d)
                if strict:
                    try:
                        dp.stat()
                    except FileNotFoundError:
                        continue
                elif not dp.exists():
                    continue
                scanned_dirs.append(str(dp))
                paths = dp.iterdir() if strict else dp.glob("*.npy")
                for p in paths:
                    if p.suffix != ".npy":
                        continue
                    name = p.stem
                    if len(name) == 10 and name[4] == "-" and name[7] == "-":
                        # Prefer earlier directories in the list if duplicates exist.
                        mapping.setdefault(name, str(p))
            except Exception:
                if strict:
                    raise
                continue
        self._legacy_shard_paths_cache[key] = mapping
        if mapping:
            self._log(
                "debug",
                "legacy_index_built",
                symbol=symbol,
                timeframe=tf,
                legacy_days=len(mapping),
                legacy_dirs=";".join(scanned_dirs[:3]) + (";..." if len(scanned_dirs) > 3 else ""),
            )
        return mapping

    def _load_shard(
        self, path: str, *, strict: bool = False, reuse_decoded: bool = False
    ) -> np.ndarray:
        # Only disk-range assembly may consume a shared read-only array. A
        # strict audit or merge-before-write must still decode the current file.
        reuse_decoded = reuse_decoded and not strict and not sys.platform.startswith("win")
        if not strict and not os.path.exists(path):
            if reuse_decoded:
                self._discard_decoded_shard(path)
            # Missing file is expected for pre-inception dates - log at debug level
            self.log.debug(f"Shard not found (expected for pre-inception): {path}")
            return np.empty((0,), dtype=CANDLE_DTYPE)
        try:
            with open(path, "rb") as f:
                arr = (
                    self._read_decoded_shard(path, f)
                    if reuse_decoded
                    else load_candle_array(f, CANDLE_DTYPE)
                )
            if isinstance(arr, np.ndarray) and arr.dtype == CANDLE_DTYPE:
                return arr
            # Legacy downloader shards are often stored as 2D float arrays:
            # [timestamp, open, high, low, close, volume]
            if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] >= 6:
                raw = np.asarray(arr[:, :6], dtype=np.float64)
                out = np.empty((raw.shape[0],), dtype=CANDLE_DTYPE)
                out["ts"] = raw[:, 0].astype(np.int64)
                out["o"] = raw[:, 1].astype(np.float32)
                out["h"] = raw[:, 2].astype(np.float32)
                out["l"] = raw[:, 3].astype(np.float32)
                out["c"] = raw[:, 4].astype(np.float32)
                out["bv"] = raw[:, 5].astype(np.float32)
                return out
            return _ensure_dtype(arr)
        except Exception as e:  # pragma: no cover - best effort
            if strict:
                raise
            if reuse_decoded:
                self._discard_decoded_shard(path)
            self.log.warning(
                "Failed loading shard %s error_type=%s",
                path,
                bounded_exception_type(e),
            )
            return np.empty((0,), dtype=CANDLE_DTYPE)

    def _discard_decoded_shard(self, path: str) -> None:
        previous = self._decoded_shards.pop(path, None)
        if previous is not None:
            self._decoded_shard_bytes -= previous[1].nbytes

    def _read_decoded_shard(self, path: str, handle: BinaryIO) -> np.ndarray:
        # Use the opened file's identity so an atomic replacement between
        # discovery and open cannot certify data from the wrong inode.
        try:
            identity = (str(path), *self._disk_stat_identity(os.fstat(handle.fileno())))
        except OSError:
            self._discard_decoded_shard(path)
            return load_candle_array(handle, CANDLE_DTYPE)
        cached = self._decoded_shards.get(path)
        if cached is not None and cached[0] == identity:
            self._decoded_shards.move_to_end(path)
            return cached[1]
        self._discard_decoded_shard(path)
        rows = load_candle_array(handle, CANDLE_DTYPE)
        if (
            isinstance(rows, np.ndarray)
            and rows.dtype == CANDLE_DTYPE
            and rows.ndim == 1
            and 0 < rows.nbytes <= _MAX_DECODED_SHARD_BYTES
        ):
            try:
                stable = identity == self._disk_file_identity(path)
            except OSError:
                stable = False
            if stable:
                rows.flags.writeable = False
                self._decoded_shards[path] = (identity, rows)
                self._decoded_shard_bytes += rows.nbytes
                while (
                    len(self._decoded_shards) > _MAX_DECODED_SHARDS
                    or self._decoded_shard_bytes > _MAX_DECODED_SHARD_BYTES
                ):
                    _, (_, evicted) = self._decoded_shards.popitem(last=False)
                    self._decoded_shard_bytes -= evicted.nbytes
        return rows

    def _legacy_day_is_complete(self, symbol: str, tf: str, date_key: str) -> bool:
        """Return True if legacy has a continuous shard for this day.

        "Complete" is defined as a full UTC-day of 1m candles:
        - exactly 1440 minutes
        - spanning [00:00, 23:59] UTC for the given date_key
        - strictly 1m-continuous with no duplicates

        This is intentionally strict because this flag gates whether we skip writing a
        primary shard overlay. If we mistakenly treat a partial legacy shard as complete,
        we will keep re-downloading the missing minutes every run but never persist them.
        """
        cache_key = (str(symbol), str(tf), str(date_key))
        cached = self._legacy_day_quality_cache.get(cache_key)
        if cached is not None:
            return bool(cached)
        ok = False
        try:
            legacy_paths = self._get_legacy_shard_paths(symbol, tf)
            legacy_path = legacy_paths.get(date_key)
            if not legacy_path or not os.path.exists(str(legacy_path)):
                ok = False
            else:
                arr = self._load_shard(str(legacy_path))
                if arr.size == 0:
                    ok = False
                else:
                    day_start, day_end = self._date_range_of_key(str(date_key))
                    expected_len = int((day_end - day_start) // ONE_MIN_MS) + 1  # 1440
                    if int(arr.shape[0]) != int(expected_len):
                        ok = False
                    else:
                        ts = np.sort(arr["ts"].astype(np.int64, copy=False))
                        if int(ts[0]) != int(day_start) or int(ts[-1]) != int(day_end):
                            ok = False
                        else:
                            diffs = np.diff(ts)
                            ok = bool(
                                diffs.size
                                and int(diffs.min()) == ONE_MIN_MS
                                and int(diffs.max()) == ONE_MIN_MS
                            )
        except Exception:
            ok = False
        self._legacy_day_quality_cache[cache_key] = bool(ok)
        return bool(ok)

    @staticmethod
    def _disk_stat_identity(stat: os.stat_result) -> tuple[int, ...]:
        return (
            stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
        )

    @staticmethod
    def _disk_file_identity(path: str) -> tuple[str, int, int, int, int, int]:
        return (str(path), *CandlestickManager._disk_stat_identity(os.stat(path)))

    def _native_files_signature(self, paths: Iterable[str]) -> Optional[tuple]:
        # Match parsed-row reuse policy for in-place corrections on Windows.
        if sys.platform.startswith("win"):
            return None
        identities = []
        for path in paths:
            try:
                identities.append(self._disk_file_identity(path))
            except FileNotFoundError:
                # Missing days are part of the signature so a new shard is
                # visible even before another writer publishes the index.
                identities.append((path, None))
            except OSError:
                return None
        return tuple(identities)

    def _disk_rows_signature(self, load_keys, day_ctx, symbol, tf_norm):
        """Identify every selected shard and index, including atomic replacements."""
        if sys.platform.startswith("win"):
            # Windows ctime is creation time on supported Python versions. It
            # cannot invalidate same-size corrections with restored mtime.
            return None
        paths = [self._index_path(symbol, tf=tf_norm)]
        for day, path in load_keys:
            paths.append(path)
            ctx = day_ctx[day]
            if ctx["source"] == "merge" and ctx["primary_path"]:
                paths.append(ctx["primary_path"])
        signature = []
        for path in paths:
            try:
                signature.append(self._disk_file_identity(path))
            except OSError:
                return None  # Never certify a partial or inaccessible source.
        return tuple(signature)

    def _remember_disk_rows(self, key, signature, rows):
        """Bound immutable parsed-source reuse to 256 shard selections and eight MiB."""
        if signature is None or rows.nbytes > 8 * 1024 * 1024:
            return
        cached = rows.copy()
        cached.flags.writeable = False
        self._disk_rows_cache[key] = (signature, cached)
        self._disk_rows_cache.move_to_end(key)
        while (len(self._disk_rows_cache) > 256 or
               sum(value[1].nbytes for value in self._disk_rows_cache.values()) > 8 * 1024 * 1024):
            self._disk_rows_cache.popitem(last=False)

    @ema_timing.timed("disk_load")
    def _load_from_disk(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        merge_memory_cache: bool = True,
        strict: bool = False,
    ) -> Optional[np.ndarray]:
        """Load any shards intersecting [start_ts, end_ts] and merge into cache.

        Primary cache: `{cache_dir}/ohlcv/{exchange}/{tf}/{symbol}/YYYY-MM-DD.npy`

        Note: Legacy data from `historical_data/` is automatically migrated to the
        primary cache on CandlestickManager initialization. The legacy fallback below
        remains as a safety net for any data that wasn't migrated.

        Set ``merge_memory_cache=False`` to inspect canonical disk contents
        without merging their rows into the in-memory candle cache. ``strict``
        propagates shard read failures instead of treating unreadable history
        as absent; WebSocket ingestion requires this before writing a tail.
        """
        try:
            tf_norm = self._normalize_timeframe_arg(timeframe, tf)
            days = self._date_keys_between(start_ts, end_ts)
            if strict:
                self._invalidate_shard_paths_cache(symbol, tf=tf_norm)
                for day in days:
                    self._legacy_day_quality_cache.pop((symbol, tf_norm, day), None)
            if tf_norm != "1m":
                # Reload index metadata and rescan physical shard paths so newly
                # added indexed or unindexed coarse shards from another writer are
                # always visible on a warm reader.
                self._ensure_symbol_index(symbol, tf=tf_norm)
                shard_paths = self._iter_shard_paths(symbol, tf=tf_norm, refresh=True)
                legacy_paths = self._get_legacy_shard_paths(
                    symbol, tf_norm, strict=strict, refresh=True
                )
            else:
                shard_paths = self._iter_shard_paths(symbol, tf=tf_norm)
                legacy_paths = self._get_legacy_shard_paths(symbol, tf_norm, strict=strict)
            load_keys: List[Tuple[str, str]] = []
            day_ctx: Dict[str, Dict[str, Any]] = {}
            legacy_hits = 0
            primary_hits = 0
            merged_hits = 0
            for key, (day_start, day_end) in days.items():
                if day_end < start_ts or day_start > end_ts:
                    continue
                primary_path = shard_paths.get(key)
                legacy_path = legacy_paths.get(key)
                if primary_path is None and legacy_path is None:
                    continue

                chosen_path: Optional[str] = None
                chosen_source: str = ""

                # For 1m, treat legacy downloader shards as canonical and use primary as an
                # overlay only when legacy is missing/incomplete.
                if tf_norm == "1m" and legacy_path is not None:
                    legacy_complete = False
                    try:
                        legacy_complete = self._legacy_day_is_complete(symbol, tf_norm, key)
                    except Exception:
                        legacy_complete = False

                    if legacy_complete:
                        chosen_path = legacy_path
                        chosen_source = "legacy"
                        legacy_hits += 1
                    else:
                        if primary_path is not None:
                            # Load both and merge to maximize coverage (reduces slow refetch paths).
                            chosen_path = legacy_path
                            chosen_source = "merge"
                            merged_hits += 1
                        else:
                            chosen_path = legacy_path
                            chosen_source = "legacy"
                            legacy_hits += 1
                else:
                    if primary_path is not None:
                        chosen_path = primary_path
                        chosen_source = "primary"
                        primary_hits += 1
                    else:
                        chosen_path = legacy_path
                        chosen_source = "legacy"
                        legacy_hits += 1

                if chosen_path is not None:
                    load_keys.append((key, chosen_path))
                    day_ctx[key] = {
                        "day_start": int(day_start),
                        "day_end": int(day_end),
                        "source": chosen_source,
                        "primary_path": primary_path,
                        "legacy_path": legacy_path,
                    }
            if not load_keys:
                return
            # The loader returns whole selected shards. Requests with different
            # bounds can reuse those rows if they select the same day/source plan.
            # The index and file identities still validate that plan on every hit.
            reuse_key = (
                symbol,
                tf_norm,
                tuple((day, day_ctx[day]["source"]) for day, _ in load_keys),
            )
            signature = None if strict else self._disk_rows_signature(
                load_keys, day_ctx, symbol, tf_norm
            )
            cached = self._disk_rows_cache.get(reuse_key)
            if signature is not None and cached is not None and cached[0] == signature:
                self._disk_rows_cache.move_to_end(reuse_key)
                merged_disk = cached[1]
                if tf_norm == "1m" and merge_memory_cache:
                    return self._merge_disk_rows_into_memory(symbol, merged_disk)
                return merged_disk.copy()
            self._disk_rows_cache.pop(reuse_key, None)
            self._log(
                "debug",
                "disk_load_plan",
                symbol=symbol,
                timeframe=tf_norm,
                days_total=len(days),
                primary_days=primary_hits,
                legacy_days=legacy_hits,
                merged_days=merged_hits,
            )
            # Load and merge with coarse progress updates to show activity for large ranges.
            arrays: List[np.ndarray] = []
            all_sources_loaded = True
            t0 = time.monotonic()
            last_progress_log = t0
            for i, (day_key, path) in enumerate(sorted(load_keys), start=1):
                ctx = day_ctx.get(day_key, {})
                src = str(ctx.get("source") or "")
                if tf_norm == "1m" and src == "merge":
                    legacy_arr = self._load_shard(path, strict=strict, reuse_decoded=True)
                    primary_arr = np.empty((0,), dtype=CANDLE_DTYPE)
                    try:
                        pp = ctx.get("primary_path")
                        if pp:
                            primary_arr = self._load_shard(
                                str(pp), strict=strict, reuse_decoded=True
                            )
                    except Exception:
                        if strict:
                            raise
                        primary_arr = np.empty((0,), dtype=CANDLE_DTYPE)
                    # Certify both constituents before merging: surviving rows must
                    # not hide an empty/failed source from the reuse eligibility check.
                    all_sources_loaded = (
                        all_sources_loaded and bool(legacy_arr.size) and bool(primary_arr.size)
                    )
                    # Keep legacy canonical: primary should only fill legacy gaps.
                    a = self._merge_overwrite(primary_arr, legacy_arr)
                else:
                    a = self._load_shard(path, strict=strict, reuse_decoded=True)
                    all_sources_loaded = all_sources_loaded and bool(a.size)

                # NOTE: We intentionally do NOT write legacy data into primary shards.
                # Primary is only used to fill gaps where legacy is missing/incomplete.
                arrays.append(a)
                now = time.monotonic()
                if now - last_progress_log >= 5.0 or i == len(load_keys):
                    last_progress_log = now
                    self._log(
                        "debug",
                        "disk_load_progress",
                        symbol=symbol,
                        timeframe=tf_norm,
                        loaded=i,
                        total=len(load_keys),
                        current_day=day_key,
                        elapsed_s=f"{(now - t0):.1f}",
                    )
            arrays = [a for a in arrays if a.size]
            if not arrays:
                return
            if len(arrays) == 1 and arrays[0].ndim == 1 and arrays[0].dtype == CANDLE_DTYPE:
                merged_disk = _sorted_candle_copy(arrays[0])
            else:
                # Concatenation already detaches the rows from their source arrays.
                merged_disk = _ensure_dtype(np.concatenate(arrays))
                timestamps = merged_disk["ts"]
                if not np.all(timestamps[1:] > timestamps[:-1]):
                    merged_disk = np.sort(merged_disk, order="ts")

            # If legacy data revealed earlier candles than our stored inception_ts,
            # update inception_ts now so archive prefetch logic doesn't skip.
            if tf_norm == "1m":
                try:
                    self._maybe_update_inception_ts(symbol, merged_disk, save=True)
                except Exception as exc:
                    self._log(
                        "warning",
                        "maybe_update_inception_ts_failed",
                        symbol=symbol,
                        error_type=bounded_exception_type(exc),
                    )
            self._log(
                "debug",
                "disk_load_done",
                symbol=symbol,
                timeframe=tf_norm,
                rows=int(merged_disk.shape[0]),
                elapsed_s=f"{(time.monotonic() - t0):.1f}",
            )
            self._log(
                "debug",
                "load_from_disk",
                symbol=symbol,
                timeframe=tf_norm,
                days=len(load_keys),
                primary_days=primary_hits,
                legacy_days=legacy_hits,
                rows=int(merged_disk.shape[0]),
                start_ts=start_ts,
                end_ts=end_ts,
            )
            loaded_start_ts = None
            loaded_end_ts = None
            if merged_disk.size:
                try:
                    loaded_start_ts = int(merged_disk["ts"][0])
                    loaded_end_ts = int(merged_disk["ts"][-1])
                except Exception:
                    loaded_start_ts = None
                    loaded_end_ts = None
            try:
                self._emit_disk_load_observer(
                    {
                        "symbol": symbol,
                        "timeframe": tf_norm,
                        "start_ts": int(start_ts),
                        "end_ts": int(end_ts),
                        "loaded_rows": int(merged_disk.shape[0]),
                        "loaded_start_ts": loaded_start_ts,
                        "loaded_end_ts": loaded_end_ts,
                        "days": int(len(load_keys)),
                        "primary_days": int(primary_hits),
                        "legacy_days": int(legacy_hits),
                        "merged_days": int(merged_hits),
                        "source_days": {
                            "primary": int(primary_hits),
                            "legacy": int(legacy_hits),
                            "merged": int(merged_hits),
                        },
                        "elapsed_ms": int(
                            max(0.0, (time.monotonic() - t0) * 1000.0)
                        ),
                    }
                )
            except Exception:
                # Disk-load telemetry must never break cache loading.
                pass
            # Do not retain failed/empty shards or facts rewritten during this read.
            if (not strict and all_sources_loaded and signature is not None
                    and signature == self._disk_rows_signature(load_keys, day_ctx, symbol, tf_norm)):
                self._remember_disk_rows(reuse_key, signature, merged_disk)
            if tf_norm == "1m":
                if merged_disk.size:
                    self._check_synthetic_replacement(symbol, merged_disk)
                if not merge_memory_cache:
                    return merged_disk
                return self._merge_disk_rows_into_memory(symbol, merged_disk)
            else:
                # Do not touch 1m cache for higher TF; let caller handle
                return merged_disk
        except Exception as e:  # pragma: no cover - noncritical
            if strict:
                raise
            self._log(
                "warning",
                "disk_load_error",
                symbol=symbol,
                timeframe=tf_norm,
                error_type=bounded_exception_type(e),
            )
            return None

    def _save_range_incremental(
        self,
        symbol: str,
        arr: np.ndarray,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        defer_index: bool = False,
        strict: bool = False,
        reuse_unchanged_shards: bool = False,
    ) -> bool:
        """Merge candle shards and report whether they contributed index entries.

        Args:
            defer_index: If True, defer index.json write until flush_deferred_index is called.
            strict: Propagate existing-shard read failures before overwriting any shard.
            reuse_unchanged_shards: Keep byte-identical existing REST shards when their file identity
                still matches the one read. Their index entries can still be repaired.
        """
        if arr.size == 0:
            return False
        arr = np.sort(_ensure_dtype(arr), order="ts")
        tf_norm = self._normalize_timeframe_arg(timeframe, tf)
        self._ensure_symbol_index(symbol, tf=tf_norm)
        shard_paths = self._iter_shard_paths(symbol, tf=tf_norm)
        shards_saved = []

        def flush_bucket(key: Optional[str], bucket: List[Tuple], is_last: bool = False) -> None:
            if key is None or not bucket:
                return
            chunk = np.array(bucket, dtype=CANDLE_DTYPE)
            existing = np.empty((0,), dtype=CANDLE_DTYPE)
            existing_identity = None
            if strict:
                # Another manager may have published this day since our last
                # directory scan. Read the actual write target under the fetch
                # lock; cached discovery cannot prove that history is absent.
                path = self._shard_path(symbol, key, tf=tf_norm)
                try:
                    existing = self._load_shard(path, strict=True)
                except FileNotFoundError:
                    existing = np.empty((0,), dtype=CANDLE_DTYPE)
            else:
                # Another manager may have persisted this day's shard while
                # skipping index publication under lock contention. Always
                # resolve the canonical target path under the fetch lock before
                # merging so a stale cached directory listing cannot clobber it.
                path = shard_paths.get(key) or self._shard_path(symbol, key, tf=tf_norm)
                if reuse_unchanged_shards:
                    try:
                        existing_identity = self._disk_file_identity(path)
                    except OSError:
                        pass
                    else:
                        existing = self._load_shard(path)
                elif os.path.exists(path):
                    existing = self._load_shard(path)
            merged = self._merge_overwrite(existing, chunk)
            unchanged_content = existing.size > 0 and existing.tobytes() == merged.tobytes()
            unchanged_identity = (
                existing_identity
                if existing_identity is not None and unchanged_content
                else None
            )
            idx_cur = self._ensure_symbol_index(symbol, tf=tf_norm)
            idx_last_final = int((idx_cur.get("meta") or {}).get("last_final_ts", 0) or 0)
            for _sinfo in (idx_cur.get("shards") or {}).values():
                if isinstance(_sinfo, dict):
                    _smax = int(_sinfo.get("max_ts", 0) or 0)
                    if _smax > idx_last_final:
                        idx_last_final = _smax
            has_later_day_shard = any(str(d) > str(key) for d in shard_paths)
            is_append_only = (
                unchanged_content
                or (
                    not has_later_day_shard
                    and existing.size == 0
                    and (idx_last_final <= 0 or int(merged[0]["ts"]) > idx_last_final)
                )
                or (
                    not has_later_day_shard
                    and existing.size > 0
                    and merged.size > existing.size
                    and bool(np.array_equal(merged[: existing.size], existing))
                    and (idx_last_final <= 0 or int(merged[existing.size]["ts"]) > idx_last_final)
                )
            )
            # Defer index write for all but the last shard (or all if defer_index=True)
            should_defer = defer_index or not is_last
            if self._save_shard(
                symbol, key, merged, tf=tf_norm, defer_index=should_defer,
                unchanged_file_identity=unchanged_identity,
                is_append_only=is_append_only,
                unchanged_content=unchanged_content,
            ):
                shard_paths[key] = self._shard_path(symbol, key, tf=tf_norm)
                shards_saved.append(key)

        current_key: Optional[str] = None
        bucket: List[Tuple] = []
        keys_to_process = []

        # First pass: collect all keys
        for row in arr:
            key = self._date_key(int(row["ts"]))
            if current_key is None:
                current_key = key
            if key != current_key:
                keys_to_process.append((current_key, bucket))
                bucket = []
                current_key = key
            bucket.append(tuple(row.tolist()))
        if current_key is not None:
            keys_to_process.append((current_key, bucket))

        # Second pass: flush with is_last flag
        for i, (key, bucket_data) in enumerate(keys_to_process):
            is_last = i == len(keys_to_process) - 1
            flush_bucket(key, bucket_data, is_last=is_last)

        # Invalidate shard paths cache so subsequent lookups see newly saved files
        if shards_saved:
            self._invalidate_shard_paths_cache(symbol, tf=tf_norm)
        return bool(shards_saved)

    def _persist_rest_minute_batch(
        self,
        symbol: str,
        rows: np.ndarray,
        merged_cache: np.ndarray,
        *,
        last_refresh_ms: Optional[int],
        defer_index: bool,
    ) -> None:
        """Commit the REST shards and their metadata before publishing the runtime batch."""
        try:
            shards_saved = self._save_range_incremental(
                symbol, rows, timeframe="1m", defer_index=True, reuse_unchanged_shards=True
            )
            inception_changed = self._maybe_update_inception_ts(symbol, rows, save=False)
            refresh_changed = last_refresh_ms is not None and merged_cache.size > 0
            if refresh_changed:
                meta = self._ensure_symbol_index(symbol)["meta"]
                meta["last_refresh_ms"] = int(last_refresh_ms)
                meta["last_final_ts"] = max(
                    int(meta.get("last_final_ts", 0) or 0),
                    int(merged_cache[-1]["ts"]),
                )
            gaps_changed = self._trim_known_gaps_covered_by_rows(
                symbol, rows, defer_index=True
            )
            if gaps_changed:
                self._projected_open_tail_ema_cache.pop(symbol, None)
            if not defer_index and (
                inception_changed or shards_saved or refresh_changed or gaps_changed
            ):
                self.flush_deferred_index(symbol, tf="1m")
        except Exception:
            if not defer_index:
                # Shards are independently durable. Reload the last committed index
                # on the next read so this failed batch cannot advance its metadata.
                self._index.pop(f"{symbol}::1m", None)
            raise

    def _persist_batch(
        self,
        symbol: str,
        batch: np.ndarray,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        merge_cache: bool = False,
        last_refresh_ms: Optional[int] = None,
        defer_index: bool = False,
        skip_memory_retention: bool = False,
        source: Optional[str] = None,
    ) -> None:
        """Merge `batch` into memory (optional) and persist incrementally to disk.

        Args:
            defer_index: If True, defer index.json write until flush_deferred_index is called.
            skip_memory_retention: If True, skip memory retention enforcement to preserve
                full historical data in cache (useful for backtest data preparation).
            source: Optional ingestion provenance. ``"ws"`` records the latest
                finalized WebSocket timestamp without advancing REST refresh
                metadata.
        """
        if batch.size == 0:
            return
        arr = _sorted_candle_copy(batch)
        tf_norm = self._normalize_timeframe_arg(timeframe, tf)
        source_norm = str(source or "").lower()
        persist_before_cache = tf_norm == "1m" and source_norm == "ws"
        rest_minute_batch = tf_norm == "1m" and not persist_before_cache
        candle_content_changed = True
        changed_from_ts = int(arr[0]["ts"])
        replaces_synthetic = False
        if tf_norm == "1m":
            cached_before = _sorted_candle_copy(self._ensure_symbol_cache(symbol))
            incoming_unique = self._merge_overwrite(np.empty((0,), dtype=CANDLE_DTYPE), arr)
            changed = np.ones(incoming_unique.size, dtype=bool)
            if cached_before.size and incoming_unique.size:
                positions = np.searchsorted(cached_before["ts"], incoming_unique["ts"])
                inside = positions < cached_before.size
                changed[inside] = cached_before[positions[inside]] != incoming_unique[inside]
            candle_content_changed = bool(np.any(changed))
            if candle_content_changed:
                changed_from_ts = int(incoming_unique["ts"][changed][0])
            synthetic = self._synthetic_timestamps.get(symbol, set())
            replaces_synthetic = bool(synthetic and any(int(ts) in synthetic for ts in incoming_unique["ts"]))
        # WebSocket rows become canonical trading inputs only after the shard
        # write succeeds. A failed write must not leave restart-sensitive
        # candles or EMA state visible exclusively in RAM.
        if persist_before_cache:
            self._save_range_incremental(
                symbol,
                arr,
                timeframe=tf_norm,
                defer_index=defer_index,
                strict=True,
            )
            durable = self._load_from_disk(
                symbol,
                int(arr[0]["ts"]),
                int(arr[-1]["ts"]),
                timeframe=tf_norm,
                merge_memory_cache=False,
                strict=True,
            )
            durable_by_ts = (
                {int(row["ts"]): row for row in durable}
                if isinstance(durable, np.ndarray) and durable.size
                else {}
            )
            if any(
                int(row["ts"]) not in durable_by_ts
                or not np.array_equal(durable_by_ts[int(row["ts"])], row)
                for row in arr
            ):
                # A legacy-backed day may intentionally reject a primary
                # overlay. Treat any other successful-but-invisible save the
                # same way: do not expose restart-sensitive content in RAM.
                raise OSError("WebSocket candle persistence verification failed")
        if tf_norm == "1m" and (candle_content_changed or replaces_synthetic):
            self._projected_open_tail_ema_cache.pop(symbol, None)
            self._invalidate_ema_cache(symbol, timeframe="1m", changed_from_ts=changed_from_ts)

        if persist_before_cache:
            self._maybe_update_inception_ts(symbol, arr, save=not defer_index)

        if merge_cache or tf_norm == "1m":
            merged_cache = self._merge_overwrite(self._ensure_symbol_cache(symbol), arr)
            if rest_minute_batch:
                self._persist_rest_minute_batch(
                    symbol,
                    arr,
                    merged_cache,
                    last_refresh_ms=last_refresh_ms,
                    defer_index=defer_index,
                )
            self._cache[symbol] = merged_cache
            if not skip_memory_retention:
                try:
                    self._enforce_memory_retention(symbol)
                except Exception:
                    pass
            if not rest_minute_batch and last_refresh_ms is not None and merged_cache.size:
                self._set_last_refresh_meta(
                    symbol,
                    last_refresh_ms=last_refresh_ms,
                    last_final_ts=int(merged_cache[-1]["ts"]),
                )
            # Check if real data has replaced any previously synthetic timestamps
            # If so, mark that EMAs should be recomputed for this symbol
            self._check_synthetic_replacement(symbol, arr)

        if tf_norm != "1m":
            existing_tf = self._load_from_disk(
                symbol,
                int(arr[0]["ts"]),
                int(arr[-1]["ts"]),
                timeframe=tf_norm,
                merge_memory_cache=False,
            )
            incoming_unique = self._merge_overwrite(np.empty((0,), dtype=CANDLE_DTYPE), arr)
            changed = np.ones(incoming_unique.size, dtype=bool)
            if existing_tf is not None and existing_tf.size and incoming_unique.size:
                positions = np.searchsorted(existing_tf["ts"], incoming_unique["ts"])
                inside = positions < existing_tf.size
                changed[inside] = existing_tf[positions[inside]] != incoming_unique[inside]
            tf_changed = bool(np.any(changed))
            tf_changed_from_ts = (
                int(incoming_unique["ts"][changed][0]) if tf_changed else None
            )
            self._save_range_incremental(
                symbol,
                arr,
                timeframe=tf_norm,
                defer_index=defer_index,
            )
            if tf_changed and tf_changed_from_ts is not None:
                self._invalidate_ema_cache(
                    symbol, timeframe=tf_norm, changed_from_ts=tf_changed_from_ts
                )
                self._invalidate_tf_range_cache(
                    symbol,
                    timeframe=tf_norm,
                    start_ts=tf_changed_from_ts,
                    end_ts=int(incoming_unique["ts"][changed][-1]),
                )
        if persist_before_cache:
            idx = self._ensure_symbol_index(symbol, tf="1m")
            meta = idx.setdefault("meta", {})
            meta["last_ws_final_ts"] = max(
                int(meta.get("last_ws_final_ts", 0) or 0),
                int(arr[-1]["ts"]),
            )
            meta["last_ws_persist_ms"] = int(self._now_ms())
            self._index[f"{symbol}::1m"] = idx
            if not defer_index:
                self._save_index(symbol, tf="1m")
            gaps_changed = self._trim_known_gaps_covered_by_rows(
                symbol,
                arr,
                defer_index=defer_index,
            )
            if gaps_changed:
                self._projected_open_tail_ema_cache.pop(symbol, None)
        observer = self._persist_batch_observer
        if observer is not None:
            try:
                observer(symbol, tf_norm, arr)
            except Exception:
                # Observability hooks must never break persistence or trading.
                return

    def _check_synthetic_replacement(self, symbol: str, real_data: np.ndarray) -> None:
        """Check if real data replaces previously synthetic timestamps and invalidate EMA cache if so."""
        if symbol not in self._synthetic_timestamps or not self._synthetic_timestamps[symbol]:
            return
        if real_data.size == 0:
            return

        real_ts_set = set(real_data["ts"].astype(np.int64).tolist())
        replaced = self._synthetic_timestamps[symbol] & real_ts_set
        if replaced:
            # Real data arrived for previously synthetic timestamps - invalidate EMA cache
            self._synthetic_timestamps[symbol] -= replaced
            self._invalidate_ema_cache(symbol)
            count = len(replaced)
            if self._candle_replace_batch_mode:
                # Batch mode: collect for aggregated summary later
                self._candle_replace_batch[symbol] = self._candle_replace_batch.get(symbol, 0) + count
            else:
                # Normal operation: log at DEBUG (individual messages are noisy)
                self.log.debug(
                    "[candle] %s: real data replaced %d synthetic candle%s, EMA cache invalidated",
                    symbol,
                    count,
                    "s" if count > 1 else "",
                )

    def _track_synthetic_timestamps(self, symbol: str, timestamps: List[int]) -> None:
        """Track runtime synthetic timestamps for replacement detection."""
        if not symbol or not timestamps:
            return
        ts_set = {int(ts) for ts in timestamps if int(ts) > 0}
        if not ts_set:
            return
        if symbol not in self._synthetic_timestamps:
            self._synthetic_timestamps[symbol] = set()
        self._synthetic_timestamps[symbol].update(ts_set)
        # Keep only the most recent week to bound memory usage.
        cutoff = self._now_ms() - 7 * 24 * 60 * ONE_MIN_MS
        self._synthetic_timestamps[symbol] = {
            ts for ts in self._synthetic_timestamps[symbol] if ts > cutoff
        }

    def _materialize_runtime_synthetic_gap(self, symbol: str, through_ts: int) -> int:
        """Deprecated open-tail synthetic materialization path.

        Open-ended tail gaps are intentionally not synthesized.  Synthetic zero
        candles are allowed only for bounded gaps where a real candle exists both
        before and after the missing span; that is handled by `standardize_gaps()`
        on the returned runtime array.
        """
        self._log(
            "debug",
            "runtime_synthetic_open_tail_skipped",
            symbol=symbol,
            through_ts=_floor_minute(int(through_ts)),
        )
        return 0

    def _ema_generation(self, symbol: str, timeframe: str) -> int:
        gens = self.__dict__.get("_ema_invalidation_gen")
        if not gens:
            return 0
        return int(gens.get((symbol, _tf_to_ms(timeframe)), 0))

    def _bump_ema_generation(self, symbol: str, timeframe: Optional[str] = None) -> None:
        gens = self.__dict__.setdefault("_ema_invalidation_gen", {})
        if timeframe is None:
            tf_ms_values = {ONE_MIN_MS, *_RMS_SUPPLEMENT_COARSE_TF_MS}
            for sym, tf_ms in list(gens):
                if sym == symbol:
                    tf_ms_values.add(tf_ms)
            for tf_ms in tf_ms_values:
                key = (symbol, tf_ms)
                gens[key] = gens.get(key, 0) + 1
        else:
            key = (symbol, _tf_to_ms(timeframe))
            gens[key] = gens.get(key, 0) + 1

    def _invalidate_ema_cache(
        self, symbol: str, *, timeframe: Optional[str] = None, changed_from_ts: Optional[int] = None
    ) -> None:
        """Discard affected history, while retaining scalars across pure appends."""
        self._bump_ema_generation(symbol, timeframe)
        cache = self._ema_cache.get(symbol, {})
        tf_ms = _tf_to_ms(timeframe) if timeframe is not None else None
        tf_key = str(tf_ms) if tf_ms is not None else None
        is_rms_coarse = tf_ms in _RMS_SUPPLEMENT_COARSE_TF_MS
        retained = {}
        for key, value in cache.items():
            # Short or coarse-supplemented RMS memos depend on native 15m/1h
            # availability and corrections. Complete 1m windows (including
            # bounded provisional-gap windows) depend only on 1m history.
            is_coarse_dependent_rms = (
                is_rms_coarse
                and isinstance(value, _RmsEmaMemo)
                and value.coarse_dependent
            )
            tf_matches = (
                tf_key is None
                or (len(key) >= 3 and str(key[2]) == tf_key)
                or is_coarse_dependent_rms
            )
            if not tf_matches:
                retained[key] = value
                continue
            if (
                changed_from_ts is not None
                and int(value[2 if isinstance(value, _RmsEmaMemo) else 1])
                < int(changed_from_ts)
            ):
                retained[key] = value
        bias_state = getattr(self, "_ema_bias_state", None)
        if bias_state is not None:
            for key in cache.keys() - retained.keys():
                bias_state.pop((symbol, key), None)
        inputs = self._ema_inputs.get(symbol, {})
        if retained:
            self._ema_cache[symbol] = retained
            self._ema_inputs[symbol] = {key: value for key, value in inputs.items() if key in retained}
        else:
            self._ema_cache.pop(symbol, None)
            self._ema_inputs.pop(symbol, None)

    def _invalidate_tf_range_cache(
        self,
        symbol: str,
        *,
        timeframe: str,
        start_ts: int,
        end_ts: int,
    ) -> None:
        """Invalidate cached ranges overlapping persisted candles for one timeframe."""
        sym_cache = self._tf_range_cache.get(symbol)
        if not sym_cache:
            return
        overlapping = [
            key
            for key in sym_cache
            if str(key[0]) == str(timeframe)
            and int(key[1]) <= int(end_ts)
            and int(key[2]) >= int(start_ts)
        ]
        for key in overlapping:
            sym_cache.pop(key, None)
        if not sym_cache:
            self._tf_range_cache.pop(symbol, None)

    def needs_ema_recompute(self, symbol: str) -> bool:
        """Check if EMAs for a symbol should be recomputed due to synthetic data replacement.

        The bot can call this method to check if real data has replaced synthetic data
        since the last EMA computation, indicating EMAs should be recomputed.

        Returns True if:
        - EMA cache was invalidated due to synthetic replacement
        - Symbol has no cached EMAs (will be computed fresh anyway)

        Returns False if:
        - Symbol has valid cached EMAs computed from real data
        """
        # If there's no EMA cache for this symbol, it will be computed fresh
        if symbol not in self._ema_cache or not self._ema_cache[symbol]:
            return True
        # If the cache exists, it's valid (invalidation clears it)
        return False

    def clear_synthetic_tracking(self, symbol: Optional[str] = None) -> None:
        """Clear synthetic timestamp tracking for a symbol or all symbols.

        Useful after warmup completes or when the bot knows all real data has been fetched.
        """
        if symbol is None:
            self._synthetic_timestamps.clear()
        elif symbol in self._synthetic_timestamps:
            del self._synthetic_timestamps[symbol]

    def _merge_overwrite(self, existing: np.ndarray, new: np.ndarray) -> np.ndarray:
        """Merge two candle arrays by ts, preferring values from `new` on conflict."""
        if existing.size == 0:
            return _sorted_candle_copy(new)
        if new.size == 0:
            return _sorted_candle_copy(existing)
        a = _ensure_dtype(existing)
        b = _ensure_dtype(new)
        # Common live updates append candles or replace the last open candle.
        # Require unique, increasing inputs; duplicate and historical overlaps
        # retain the stable last-write-wins path below. Always detach the result.
        if (
            b["ts"][0] >= a["ts"][-1]
            and np.all(a["ts"][1:] > a["ts"][:-1])
            and np.all(b["ts"][1:] > b["ts"][:-1])
        ):
            prefix = a[:-1] if b["ts"][0] == a["ts"][-1] else a
            return np.concatenate([prefix, b])
        # Unchanged daily shards commonly overlap a much larger live history.
        # Compare a contiguous overlap without building per-row gather indices.
        # Preserve last-write-wins and detached-array ownership on every path.
        if (np.all(a["ts"][1:] > a["ts"][:-1])
                and np.all(b["ts"][1:] > b["ts"][:-1])):
            start = int(np.searchsorted(a["ts"], b["ts"][0]))
            window = a[start : start + len(b)]
            if np.array_equal(window["ts"], b["ts"]):
                merged = a.copy()
                if not np.array_equal(window, b):
                    merged[start : start + len(b)] = b
                return merged
            # Sparse subsets can still be unchanged.
            indices = np.searchsorted(a["ts"], b["ts"])
            if (np.all(indices < len(a)) and np.array_equal(a[indices], b)):
                return a.copy()
        # Put existing first, then new; then keep last seen per ts to prefer new.
        # Sort the scalar timestamp vector rather than structured rows: NumPy
        # may use unspecified structured fields as tie-breakers even when
        # ``order="ts"``, which can otherwise let an older row win.
        combo = np.concatenate([a, b])
        order = np.argsort(combo["ts"].astype(np.int64, copy=False), kind="stable")
        combo = combo[order]
        ts = combo["ts"].astype(np.int64, copy=False)
        if combo.size <= 1:
            return combo
        # Deduplicate keeping the last occurrence per timestamp (vectorized).
        keep = np.empty(combo.size, dtype=bool)
        keep[:-1] = ts[:-1] != ts[1:]
        keep[-1] = True
        merged = combo[keep]
        # Enforce in-memory retention: keep only the latest N candles per symbol (applied by caller after assign)
        return merged

    def _latest_cached_ts_before(
        self,
        symbol: str,
        before_ts: int,
        *,
        timeframe: str,
        index: Optional[dict] = None,
        disk_rows: Optional[np.ndarray] = None,
        include_runtime: bool = True,
    ) -> Optional[int]:
        """Return latest known cached candle timestamp before `before_ts` without remote fetch."""
        tf_norm = self._normalize_timeframe_arg(timeframe, None)
        threshold = int(before_ts)
        best: Optional[int] = None
        if disk_rows is not None:
            # Loaded shards can contain an earlier row on the same date even
            # when the latest timestamp in the shard lies beyond the cutoff.
            prior = int(np.searchsorted(disk_rows["ts"], threshold))
            if prior:
                best = int(disk_rows["ts"][prior - 1])
        loaded_prior = best
        if include_runtime and tf_norm == "1m":
            try:
                cached = self._cache.get(symbol)
                if cached is not None and cached.size:
                    arr = _ensure_dtype(cached)
                    ts = arr["ts"].astype(np.int64, copy=False)
                    prior = ts[ts < threshold]
                    if prior.size:
                        prior_max = int(np.max(prior))
                        best = prior_max if best is None else max(best, prior_max)
            except Exception:
                pass
        try:
            idx = (
                self._ensure_symbol_index(symbol, timeframe=tf_norm) if index is None else index
            )
            meta_last = idx.get("meta", {}).get("last_final_ts")
            if include_runtime and meta_last is not None:
                meta_i = int(meta_last)
                if 0 < meta_i < threshold:
                    best = meta_i if best is None else max(best, meta_i)
            shards = idx.get("shards", {})
            if isinstance(shards, dict):
                for shard_meta in shards.values():
                    if not isinstance(shard_meta, dict):
                        continue
                    max_ts = shard_meta.get("max_ts")
                    if max_ts is None:
                        continue
                    max_i = int(max_ts)
                    if 0 < max_i < threshold:
                        best = max_i if best is None else max(best, max_i)
        except Exception:
            pass
        if not include_runtime and best != loaded_prior:
            # The index locates an earlier shard but cannot prove it is readable.
            rows = self._load_from_disk(
                symbol, best, best, timeframe=tf_norm, merge_memory_cache=False
            )
            if rows is None or not np.any(rows["ts"] == best):
                return loaded_prior
        return best

    # ----- Known gap helpers -----

    def gap_memory_counts(self) -> dict[str, int]:
        """Count retained rows once per container, without iterating or unpacking them."""
        seen = set()
        total = packed = 0
        for index in self._index.values():
            gaps = index.get("meta", {}).get("known_gaps")
            if not isinstance(gaps, (list, _PackedGaps)) or id(gaps) in seen:
                continue
            seen.add(id(gaps))
            total += len(gaps)
            if isinstance(gaps, _PackedGaps) and gaps._mutable is None:
                packed += len(gaps)
        return {"gap_rows": total, "packed_gap_rows": packed}

    def _get_known_gaps_enhanced(self, symbol: str) -> List[GapEntry]:
        """Return known gaps as enhanced GapEntry objects with full metadata."""
        idx = self._ensure_symbol_index(symbol)
        gaps = idx.get("meta", {}).get("known_gaps", [])
        return self._normalize_gap_entries(gaps)

    def _get_known_gaps_in_range(
        self, symbol: str, start_ts: int, end_ts: int, *, index: Optional[dict] = None
    ) -> List[GapEntry]:
        """Normalize only relevant records; defaults and retry clocks stay current."""
        if index is None:
            index = self._ensure_symbol_index(symbol)
        return self._normalize_gap_entries(self._gap_records_in_range(index, start_ts, end_ts))

    @staticmethod
    def _gap_records_in_range(idx: dict, start_ts: int, end_ts: int):
        """Use the owned revision index; unowned/injected lists retain full-scan semantics."""
        gaps = idx.get("meta", {}).get("known_gaps", [])
        if isinstance(gaps, _PackedGaps):
            return gaps.in_range(start_ts, end_ts)
        return _owned_gap_range(gaps, start_ts, end_ts)

    def _normalize_gap_entries(self, gaps) -> List[GapEntry]:
        """Produce detached enhanced entries, evaluating legacy defaults on every read."""
        if isinstance(gaps, _PackedGaps):
            if gaps._mutable is None:
                return list(gaps.records())
            gaps = gaps._mutable
        out: List[GapEntry] = []
        now_ms = self._now_ms()
        for it in gaps:
            try:
                # Support both old format [[start, end], ...] and new format [GapEntry, ...]
                if type(it) is _GapMetadataDict and it.is_canonical():
                    out.append(it.copy())
                elif isinstance(it, dict):
                    # New enhanced format
                    entry: GapEntry = {
                        "start_ts": int(it.get("start_ts", 0)),
                        "end_ts": int(it.get("end_ts", 0)),
                        "retry_count": int(it.get("retry_count", 0)),
                        "reason": str(it.get("reason", GAP_REASON_AUTO)),
                        "added_at": int(it.get("added_at", now_ms)),
                        "last_retry_at": int(
                            it.get("last_retry_at", it.get("added_at", now_ms))
                        ),
                        "last_contextual_retry_at": int(
                            it.get("last_contextual_retry_at", 0)
                        ),
                    }
                    if entry["start_ts"] <= entry["end_ts"]:
                        out.append(entry)
                elif isinstance(it, (list, tuple)) and len(it) >= 2:
                    # Legacy format: auto-upgrade to enhanced
                    a, b = int(it[0]), int(it[1])
                    if a <= b:
                        out.append(
                            {
                                "start_ts": a,
                                "end_ts": b,
                                "retry_count": _GAP_MAX_RETRIES,  # Assume old gaps are persistent
                                "reason": GAP_REASON_AUTO,
                                "added_at": now_ms,
                                "last_retry_at": now_ms,
                            }
                        )
            except Exception:
                continue
        return out

    def _get_known_gaps(self, symbol: str) -> List[Tuple[int, int]]:
        """Return known gaps as simple (start_ts, end_ts) tuples for backward compatibility."""
        enhanced = self._get_known_gaps_enhanced(symbol)
        return [(g["start_ts"], g["end_ts"]) for g in enhanced]

    def _save_known_gaps_enhanced(
        self,
        symbol: str,
        gaps: List[GapEntry],
        *,
        defer_index: bool = False,
    ) -> None:
        """Save normalized gaps without broadening proof across reason boundaries.

        A terminal reason such as ``no_trades`` is evidence about an exact
        interval, not about an adjacent unresolved minute.  Normalize overlaps
        into disjoint segments and merge only segments carrying the same
        reason and retry epoch.  Terminal evidence wins an actual overlap with
        retryable metadata, but neither proof nor cooldown state expands across
        adjacency.
        """
        prepared = [
            dict(gap)
            for gap in gaps
            if int(gap.get("start_ts", 0)) <= int(gap.get("end_ts", -1))
        ]
        # Ordered minute ranges need no boundary sort or winner selection.
        # Sub-minute separations still need the legacy boundary sweep.
        if any(
            int(prepared[i]["start_ts"]) < int(prepared[i - 1]["end_ts"]) + ONE_MIN_MS
            for i in range(1, len(prepared))
        ):
            prepared = self._resolve_gap_overlaps(prepared)

        merged: List[GapEntry] = []
        for gap in prepared:
            start = int(gap["start_ts"])
            end = int(gap["end_ts"])
            added = int(gap.get("added_at", 0))
            reason = str(gap.get("reason", GAP_REASON_AUTO))
            retries = int(gap.get("retry_count", 0))
            last = int(gap.get("last_retry_at", added))
            contextual = int(gap.get("last_contextual_retry_at", 0))
            previous = merged[-1] if merged else None
            if (
                previous is not None
                and start == previous["end_ts"] + ONE_MIN_MS
                and reason == previous["reason"]
                and retries == previous["retry_count"]
                and added == previous["added_at"]
                and last == previous["last_retry_at"]
                and contextual == previous["last_contextual_retry_at"]
            ):
                previous["end_ts"] = end
            else:
                merged.append({
                    "start_ts": start,
                    "end_ts": end,
                    "retry_count": retries,
                    "reason": reason,
                    "added_at": added,
                    "last_retry_at": last,
                    "last_contextual_retry_at": contextual,
                })
        idx = self._ensure_symbol_index(symbol)
        idx["meta"]["known_gaps"] = _own_gaps(merged)
        self._index[symbol] = idx
        if not defer_index:
            self._save_index(symbol)

    @staticmethod
    def _resolve_gap_overlaps(prepared: List[GapEntry]) -> List[GapEntry]:
        """Resolve overlapping or unsorted inputs into ordered, disjoint segments."""
        boundaries = sorted(
            {
                boundary
                for gap in prepared
                for boundary in (
                    int(gap["start_ts"]),
                    int(gap["end_ts"]) + ONE_MIN_MS,
                )
            }
        )
        starts = sorted(
            (int(gap["start_ts"]), index)
            for index, gap in enumerate(prepared)
        )
        active: list[tuple[int, int]] = []
        start_index = 0
        normalized: List[GapEntry] = []
        for segment_start, next_start in zip(boundaries, boundaries[1:]):
            segment_end = int(next_start) - ONE_MIN_MS
            if segment_start > segment_end:
                continue
            while (
                start_index < len(starts)
                and starts[start_index][0] <= segment_start
            ):
                _start_ts, gap_index = starts[start_index]
                terminal = int(
                    str(prepared[gap_index].get("reason", GAP_REASON_AUTO))
                    in _GAP_NON_EXPIRING_REASONS
                )
                # Highest proof class wins; within one class the later input
                # retains the legacy last-write-wins behavior.
                heapq.heappush(active, (-terminal, -gap_index))
                start_index += 1
            while active:
                winner_index = -active[0][1]
                if int(prepared[winner_index]["end_ts"]) >= segment_end:
                    break
                heapq.heappop(active)
            if not active:
                continue
            winner = prepared[-active[0][1]]
            normalized.append(
                {
                    **winner,
                    "start_ts": int(segment_start),
                    "end_ts": int(segment_end),
                }
            )
        return normalized

    def _trim_known_gaps_covered_by_rows(
        self,
        symbol: str,
        rows: np.ndarray,
        *,
        defer_index: bool = False,
    ) -> bool:
        """Remove authoritative 1m timestamps from persisted known-gap ranges."""
        if rows.size == 0:
            return False
        timestamps = np.unique(np.asarray(rows["ts"], dtype=np.int64))
        if timestamps.size == 0:
            return False
        first_ts, last_ts = int(timestamps[0]), int(timestamps[-1])
        # Most new rows are outside retained historical gaps. Consult the
        # revision-bound range view before normalizing the full rewrite cohort.
        if not self._get_known_gaps_in_range(symbol, first_ts, last_ts):
            return False
        gaps = self._get_known_gaps_enhanced(symbol)
        retained: List[GapEntry] = []
        changed = False
        for gap in gaps:
            start_ts = int(gap["start_ts"])
            end_ts = int(gap["end_ts"])
            if end_ts < first_ts or start_ts > last_ts:
                retained.append(gap)
                continue
            left = int(np.searchsorted(timestamps, start_ts, side="left"))
            right = int(np.searchsorted(timestamps, end_ts, side="right"))
            covered = timestamps[left:right]
            if covered.size == 0:
                retained.append(gap)
                continue
            changed = True
            next_start = start_ts
            for covered_ts in covered:
                ts = int(covered_ts)
                if next_start <= ts - ONE_MIN_MS:
                    retained.append(
                        {
                            **gap,
                            "start_ts": next_start,
                            "end_ts": ts - ONE_MIN_MS,
                        }
                    )
                next_start = ts + ONE_MIN_MS
            if next_start <= end_ts:
                retained.append(
                    {
                        **gap,
                        "start_ts": next_start,
                        "end_ts": end_ts,
                    }
                )
        if changed:
            self._save_known_gaps_enhanced(
                symbol,
                retained,
                defer_index=defer_index,
            )
        return changed

    def _add_known_gap(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        reason: str = GAP_REASON_AUTO,
        increment_retry: bool = True,
        retry_count: Optional[int] = None,
    ) -> None:
        """Add or update a known gap with enhanced metadata.

        Existing overlap receives the requested retry update, while previously
        unseen prefix/suffix minutes start a fresh retry epoch. Adjacent ranges
        remain separate unless normalization proves all metadata identical.

        If retry_count reaches _GAP_MAX_RETRIES, the gap is considered persistent
        and will not be re-fetched unless force_refetch_gaps is used.

        Args:
            retry_count: If specified, set retry_count directly instead of incrementing.
                         Useful for pre-inception gaps that should be immediately persistent.
        """
        now_ms = self._now_ms()
        gaps = self._get_known_gaps_enhanced(symbol)
        requested_start = int(start_ts)
        requested_end = int(end_ts)
        covered: List[Tuple[int, int]] = []
        updates: List[GapEntry] = []
        persistent_transitions = 0

        # Update only exact overlaps with compatible evidence. The original gap
        # remains in the input; later update segments win their overlap during
        # normalization while preserving the original metadata on either side.
        # Retryable reasons may evolve between auto/fetch classifications, but
        # terminal proof must retain its exact range. Adjacency alone is not an
        # update: a newly finalized minute starts a fresh retry epoch and must
        # not inherit a neighboring gap's cooldown.
        for gap in gaps:
            existing_reason = str(gap.get("reason", GAP_REASON_AUTO))
            compatible_reason = existing_reason == reason or (
                existing_reason not in _GAP_NON_EXPIRING_REASONS
                and reason not in _GAP_NON_EXPIRING_REASONS
            )
            overlap_start = max(int(gap["start_ts"]), requested_start)
            overlap_end = min(int(gap["end_ts"]), requested_end)
            if not compatible_reason or overlap_start > overlap_end:
                continue
            covered.append((overlap_start, overlap_end))

            updated_gap: GapEntry = {
                **gap,
                "start_ts": overlap_start,
                "end_ts": overlap_end,
            }
            previous_retry_count = int(gap.get("retry_count", 0))
            retry_due = self._should_retry_gap(gap, now_ms=now_ms)
            if retry_count is not None:
                updated_gap["retry_count"] = retry_count
                updated_gap["last_retry_at"] = now_ms
                if (
                    retry_count >= _GAP_MAX_RETRIES
                    and previous_retry_count < _GAP_MAX_RETRIES
                ):
                    updated_gap["added_at"] = now_ms
            elif increment_retry and retry_due:
                # Cap retry_count at _GAP_MAX_RETRIES to prevent unbounded growth
                # without reverting a recent Hyperliquid gap to the ordinary
                # retry cadence. Other expired persistent gaps start a fresh
                # retry cycle under the existing retention contract.
                if previous_retry_count >= _GAP_MAX_RETRIES:
                    new_retry_count = (
                        _GAP_MAX_RETRIES
                        if self._is_recent_hyperliquid_gap(
                            gap, now_ms=now_ms
                        )
                        else 1
                    )
                else:
                    new_retry_count = previous_retry_count + 1
                updated_gap["retry_count"] = min(
                    new_retry_count, _GAP_MAX_RETRIES
                )
                updated_gap["last_retry_at"] = now_ms
                updated_gap["added_at"] = now_ms
            if reason != GAP_REASON_AUTO:
                updated_gap["reason"] = reason
            if (
                int(updated_gap.get("retry_count", 0)) >= _GAP_MAX_RETRIES
                and previous_retry_count < _GAP_MAX_RETRIES
                and str(updated_gap.get("reason", GAP_REASON_AUTO))
                != "pre_inception"
            ):
                persistent_transitions += 1
            updates.append(updated_gap)

        uncovered: List[Tuple[int, int]] = []
        cursor = requested_start
        for covered_start, covered_end in sorted(covered):
            if covered_end < cursor:
                continue
            if covered_start > cursor:
                uncovered.append(
                    (cursor, min(requested_end, covered_start - ONE_MIN_MS))
                )
            cursor = max(cursor, covered_end + ONE_MIN_MS)
            if cursor > requested_end:
                break
        if cursor <= requested_end:
            uncovered.append((cursor, requested_end))

        initial_retry = (
            retry_count
            if retry_count is not None
            else (1 if increment_retry else 0)
        )
        fresh_gaps: List[GapEntry] = []
        for fresh_start, fresh_end in uncovered:
            new_gap: GapEntry = {
                "start_ts": fresh_start,
                "end_ts": fresh_end,
                "retry_count": initial_retry,
                "reason": reason,
                "added_at": now_ms,
                "last_retry_at": now_ms,
            }
            fresh_gaps.append(new_gap)
            self._log(
                "debug",
                "gap_added",
                symbol=symbol,
                start_ts=fresh_start,
                end_ts=fresh_end,
                reason=reason,
                retry_count=new_gap["retry_count"],
            )

        gaps.extend(updates)
        gaps.extend(fresh_gaps)
        if persistent_transitions:
            # Track transitions for the existing throttled summary logger.
            if not hasattr(self, "_persistent_gap_summary"):
                self._persistent_gap_summary: Dict[str, int] = {}
            self._persistent_gap_summary[symbol] = (
                self._persistent_gap_summary.get(symbol, 0)
                + persistent_transitions
            )

        self._save_known_gaps_enhanced(symbol, gaps)
        # A newly recorded or expanded 1m gap changes whether EMA inputs are
        # authoritative even when the candle tail/end timestamp is unchanged.
        # Do not let values computed before that evidence survive in RAM.
        self._invalidate_ema_cache(symbol, timeframe="1m")
        self._projected_open_tail_ema_cache.pop(symbol, None)

    def _record_verified_gap(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        reason: str = GAP_REASON_NO_TRADES,
    ) -> None:
        """Record a gap as verified (no data on exchange), so we don't retry it."""
        if start_ts > end_ts:
            return
        self._add_known_gap(
            symbol,
            int(start_ts),
            int(end_ts),
            reason=reason,
            increment_retry=False,
            retry_count=_GAP_MAX_RETRIES,
        )

    def _kucoin_contextual_retry_due(
        self,
        gap: GapEntry,
        *,
        now_ms: Optional[int] = None,
    ) -> bool:
        """Return whether a KuCoin sparse-gap boundary proof is due.

        Boundary proof is independent of the ordinary missing-range retry
        count.  A newly discovered sparse interval should be proved as soon as
        real rows bracket it, rather than spending three empty-range retries
        and then waiting for the persistent-gap cooldown.  Failed boundary
        proofs retain their own cooldown so routine candle reads cannot cause
        a REST treadmill.
        """
        if str(gap.get("reason", GAP_REASON_AUTO)) not in {
            GAP_REASON_AUTO,
            GAP_REASON_FETCH_FAILED,
        }:
            return False
        now = self._now_ms() if now_ms is None else int(now_ms)
        last_retry_at = int(gap.get("last_contextual_retry_at", 0))
        return (
            last_retry_at <= 0
            or now - last_retry_at >= _KUCOIN_CONTEXTUAL_GAP_RETRY_MS
        )

    def _kucoin_contextual_verification_due(
        self,
        gaps: Iterable[GapEntry],
        start_ts: int,
        end_ts: int,
        *,
        now_ms: int,
    ) -> bool:
        """Check whether the full omission is ready for one boundary probe."""
        cursor = start_ts
        has_unverified = False
        for gap in gaps:
            if int(gap["end_ts"]) < cursor:
                continue
            if int(gap["start_ts"]) > cursor:
                return False
            if gap["reason"] != GAP_REASON_NO_TRADES:
                if not self._kucoin_contextual_retry_due(gap, now_ms=now_ms):
                    return False
                has_unverified = True
            cursor = int(gap["end_ts"]) + ONE_MIN_MS
            if cursor > end_ts:
                return has_unverified
        return False

    def _defer_kucoin_contextual_gap_retry(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        now_ms: Optional[int] = None,
    ) -> bool:
        """Restart only the KuCoin contextual-proof cooldown after failure."""
        now = self._now_ms() if now_ms is None else int(now_ms)
        changed = False
        gaps = self._get_known_gaps_enhanced(symbol)
        for gap in gaps:
            if (
                int(gap["start_ts"]) <= int(end_ts)
                and int(gap["end_ts"]) >= int(start_ts)
                and str(gap.get("reason", GAP_REASON_AUTO))
                in {GAP_REASON_AUTO, GAP_REASON_FETCH_FAILED}
            ):
                gap["last_contextual_retry_at"] = now
                changed = True
        if changed:
            self._save_known_gaps_enhanced(symbol, gaps)
            self._log(
                "debug",
                "kucoin_contextual_gap_verification_deferred",
                symbol=symbol,
                start_ts=int(start_ts),
                end_ts=int(end_ts),
                retry_after_ms=now + _KUCOIN_CONTEXTUAL_GAP_RETRY_MS,
            )
        return changed

    def _is_recent_hyperliquid_gap(
        self,
        gap: GapEntry,
        *,
        now_ms: int,
    ) -> bool:
        exid = str(self._ex_id or "").lower()
        reason = str(gap.get("reason", GAP_REASON_AUTO))
        start_ts = int(gap.get("start_ts", 0))
        end_ts = int(gap.get("end_ts", 0))
        span_ms = end_ts - start_ts + ONE_MIN_MS
        return (
            "hyperliquid" in exid
            and reason in {GAP_REASON_AUTO, GAP_REASON_FETCH_FAILED}
            and 0 < span_ms <= _HYPERLIQUID_RECENT_GAP_MAX_SPAN_MS
            and end_ts >= int(now_ms) - _HYPERLIQUID_RECENT_GAP_HORIZON_MS
        )

    def _known_gap_retry_deferred_at(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        now_ms: Optional[int] = None,
    ) -> bool:
        """Whether a fetch is covered by a known gap whose retry is not due.

        A range extending beyond a deferred gap is not wholly deferred; callers
        must use ``_fetch_start_after_deferred_gap_prefix`` to skip the gap while
        still fetching the newly finalized suffix.
        """
        return (
            self._fetch_start_after_deferred_gap_prefix(
                symbol,
                start_ts,
                end_ts,
                now_ms=now_ms,
            )
            is None
        )

    def _fetch_start_after_deferred_gap_prefix(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        now_ms: Optional[int] = None,
        gap_index: Optional[_KnownGapIndex] = None,
    ) -> Optional[int]:
        """Skip only a non-due known-gap prefix and preserve any later suffix."""
        if now_ms is None:
            now_ms = self._now_ms()
        fetch_start = int(start_ts)
        fetch_end = int(end_ts)
        if gap_index is None:
            gap_index = _KnownGapIndex(
                self._get_known_gaps_in_range(symbol, fetch_start, fetch_end)
            )
        for gap in gap_index.overlapping(fetch_start, fetch_end):
            if fetch_start > fetch_end:
                return None
            gap_start = int(gap["start_ts"])
            gap_end = int(gap["end_ts"])
            if gap_end < fetch_start:
                continue
            if gap_start > fetch_start:
                break
            if not self._should_retry_gap(gap, now_ms=now_ms):
                fetch_start = gap_end + ONE_MIN_MS
        return None if fetch_start > fetch_end else fetch_start

    def _unverified_internal_candle_gaps(
        self, symbol: str, start_ts: int, end_ts: int, *, index: Optional[dict] = None,
        rows: Optional[np.ndarray] = None,
    ) -> List[Tuple[int, int]]:
        """Physical cache holes are unknown until an explicit no-trade proof.

        Metadata absence is not proof. Keep the complete physical gap bounds so
        a narrow query cannot admit a large outage as a short provisional gap.
        Leading/tail absence remains owned by the existing edge policies.
        """
        cached = self._cache.get(symbol) if rows is None else rows
        if cached is None or cached.size < 2:
            return []
        timestamps = np.asarray(cached["ts"], dtype=np.int64)
        # Canonical cache producers retain sorted rows. Python's binary search
        # reads the strided timestamp column directly rather than materializing
        # the whole retained history for each narrow consumer window.
        left = max(0, bisect_left(timestamps, int(start_ts)) - 1)
        right = min(timestamps.size, bisect_left(timestamps, int(end_ts) + 1) + 1)
        timestamps = timestamps[left:right]
        if timestamps.size < 2:
            return []
        holes = np.flatnonzero(np.diff(timestamps) > ONE_MIN_MS)
        if holes.size == 0:
            return []
        first = int(timestamps[holes[0]]) + ONE_MIN_MS
        last = int(timestamps[holes[-1] + 1]) - ONE_MIN_MS
        proofs = sorted(
            (int(gap["start_ts"]), int(gap["end_ts"]))
            for gap in self._get_known_gaps_in_range(symbol, first, last, index=index)
            if str(gap.get("reason", GAP_REASON_AUTO)) == GAP_REASON_NO_TRADES
        )
        unknown = []
        for hole in holes:
            gap_start = int(timestamps[hole]) + ONE_MIN_MS
            gap_end = int(timestamps[hole + 1]) - ONE_MIN_MS
            cursor = gap_start
            for proof_start, proof_end in proofs:
                if proof_end < cursor:
                    continue
                if proof_start > gap_end:
                    break
                if proof_start > cursor:
                    # Once price continuity is unknown, a later no-trade fragment
                    # cannot inherit an earlier real close across that outage.
                    unknown.append((cursor, gap_end))
                    cursor = gap_end + ONE_MIN_MS
                    break
                cursor = max(cursor, proof_end + ONE_MIN_MS)
                if cursor > gap_end:
                    break
            if cursor <= gap_end:
                unknown.append((cursor, gap_end))
        return [(start, end) for start, end in unknown
                if start <= int(end_ts) and end >= int(start_ts)]

    def _unverified_gap_ranges(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        index: Optional[dict] = None,
    ) -> List[Tuple[int, int]]:
        """Return unresolved unknown gaps that must remain unavailable."""
        ranges: List[Tuple[int, int]] = []
        for gap in self._get_known_gaps_in_range(symbol, start_ts, end_ts, index=index):
            if str(gap.get("reason", GAP_REASON_AUTO)) not in {
                GAP_REASON_AUTO,
                GAP_REASON_FETCH_FAILED,
            }:
                continue
            overlap_start = max(int(start_ts), int(gap["start_ts"]))
            overlap_end = min(int(end_ts), int(gap["end_ts"]))
            if overlap_start <= overlap_end:
                ranges.append((overlap_start, overlap_end))
        return ranges

    def _unverified_candle_gap_ranges(
        self, symbol: str, start_ts: int, end_ts: int, *, index: Optional[dict] = None,
        rows: Optional[np.ndarray] = None,
    ) -> List[Tuple[int, int]]:
        """Combine metadata availability with unrecorded physical internal holes."""
        if index is None:
            index = self._ensure_symbol_index(symbol)
        return self._unverified_gap_ranges(symbol, start_ts, end_ts, index=index) + [
            (max(int(start_ts), start), min(int(end_ts), end))
            for start, end in self._unverified_internal_candle_gaps(
                symbol, start_ts, end_ts, index=index, rows=rows
            )
        ]

    def _unverified_uncovered_gap_ranges(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        index: Optional[dict] = None,
        rows: Optional[np.ndarray] = None,
    ) -> List[Tuple[int, int]]:
        """Return full still-missing spans from unknown gaps overlapping a range.

        Known-gap metadata may temporarily cover minutes which a later refresh
        has already populated. Width-sensitive provisional policy must measure
        the remaining contiguous outage, not either the caller-clipped overlap
        or stale outer metadata bounds.
        """
        gaps = [
            gap
            for gap in self._get_known_gaps_in_range(symbol, start_ts, end_ts, index=index)
            if str(gap.get("reason", GAP_REASON_AUTO))
            in {GAP_REASON_AUTO, GAP_REASON_FETCH_FAILED}
            and int(gap["start_ts"]) <= int(end_ts)
            and int(gap["end_ts"]) >= int(start_ts)
        ]
        if not gaps:
            return []
        cached = self._cache.get(symbol) if rows is None else rows
        if cached is None or cached.size == 0:
            cached = np.empty((0,), dtype=CANDLE_DTYPE)
        else:
            cached = _sorted_candle_copy(cached)
            provisional_ts = self._synthetic_timestamps.get(symbol, set())
            if provisional_ts:
                cached = cached[
                    ~np.isin(
                        cached["ts"].astype(np.int64),
                        np.asarray(tuple(provisional_ts), dtype=np.int64),
                    )
                ]

        # One contiguous index for this synchronous read cohort. Searching the
        # strided structured-array field per gap makes NumPy repeatedly copy
        # the entire timestamp history. Never retain it across mutable reads.
        timestamps = np.ascontiguousarray(_ts_index(cached))
        missing: List[Tuple[int, int]] = []
        for gap in gaps:
            gap_start = int(gap["start_ts"])
            gap_end = int(gap["end_ts"])
            left = int(np.searchsorted(timestamps, gap_start, side="left"))
            right = int(np.searchsorted(timestamps, gap_end, side="right"))
            gap_rows = cached[left:right]
            missing.extend(self._missing_spans(gap_rows, gap_start, gap_end))

        merged: List[Tuple[int, int]] = []
        for gap_start, gap_end in sorted(missing):
            if merged and int(gap_start) <= int(merged[-1][1]) + ONE_MIN_MS:
                merged[-1] = (
                    int(merged[-1][0]),
                    max(int(merged[-1][1]), int(gap_end)),
                )
            else:
                merged.append((int(gap_start), int(gap_end)))
        return [
            (gap_start, gap_end)
            for gap_start, gap_end in merged
            if gap_start <= int(end_ts) and gap_end >= int(start_ts)
        ]

    def _oversized_unverified_gap_ranges(
        self, symbol: str, start_ts: int, end_ts: int, rows: np.ndarray
    ) -> List[Tuple[int, int]]:
        """Return missing ranges whose full width exceeds the provisional 1m limit."""
        tolerance_ms = int(self.provisional_internal_gap_tolerance_minutes * ONE_MIN_MS)
        index = self._ensure_symbol_index(symbol)
        gaps = self._unverified_uncovered_gap_ranges(
            symbol, start_ts, end_ts, index=index, rows=rows
        ) + self._unverified_internal_candle_gaps(
            symbol, start_ts, end_ts, index=index, rows=rows
        )
        return [
            (max(start_ts, lo), min(end_ts, hi))
            for lo, hi in gaps
            if hi - lo + ONE_MIN_MS > tolerance_ms
        ]

    def _due_unverified_gap_ranges(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        now_ms: Optional[int] = None,
    ) -> List[Tuple[int, int]]:
        """Return retry-due unknown-gap intersections for one attempted range."""
        if now_ms is None:
            now_ms = self._now_ms()
        ranges: List[Tuple[int, int]] = []
        for gap in self._get_known_gaps_in_range(symbol, start_ts, end_ts):
            if str(gap.get("reason", GAP_REASON_AUTO)) not in {
                GAP_REASON_AUTO,
                GAP_REASON_FETCH_FAILED,
            }:
                continue
            if not self._should_retry_gap(gap, now_ms=now_ms):
                continue
            overlap_start = max(int(start_ts), int(gap["start_ts"]))
            overlap_end = min(int(end_ts), int(gap["end_ts"]))
            if overlap_start <= overlap_end:
                ranges.append((overlap_start, overlap_end))
        return ranges

    def _charge_gap_once(
        self, symbol: str, start: int, end: int, reason: str, charged: list[tuple[int, int]]
    ) -> None:
        """All pages and repair paths in one read share this list of actual debits."""
        for lo, hi in self._subtract_spans([(start, end)], sorted(charged)):
            self._add_known_gap(symbol, lo, hi, reason=reason)
            charged.append((lo, hi))

    def _stamp_unresolved_gap_attempts(
        self,
        symbol: str,
        attempted_ranges: List[Tuple[int, int]],
        fetched: np.ndarray,
        *,
        charged: list[tuple[int, int]],
        query_rows: Optional[np.ndarray] = None,
        authoritative_start_ts: Optional[int] = None,
        poll: Optional[_CandlePoll] = None,
        require_record: bool = False,
    ) -> None:
        """Stamp only attempted minutes still absent after persistence and proof."""
        for start_ts, end_ts in attempted_ranges:
            present = fetched[:0]
            # Retention can evict query rows, and new rows may arrive during
            # a fetch. Inspect just the attempted slice of each sorted source.
            for rows in (fetched, query_rows, self._cache.get(symbol)):
                if rows is not None and rows.size:
                    ts = rows["ts"]
                    left, right = bisect_left(ts, start_ts), bisect_right(ts, end_ts)
                    if left < right:
                        page = rows[left:right]
                        present = self._merge_overwrite(page, present) if present.size else page
            for lo, hi in self._missing_spans(present, start_ts, end_ts):
                # Eligibility belongs to the whole remaining hole, including
                # any deferred prefix. Charge only the requested parts.
                if require_record and not any(
                    gap.get("reason", GAP_REASON_AUTO) in {GAP_REASON_AUTO, GAP_REASON_FETCH_FAILED}
                    for gap in self._get_known_gaps_in_range(symbol, lo, hi)
                ):
                    continue
                for start, end in self._fetch_ranges_excluding_deferred_gaps(symbol, lo, hi):
                    if authoritative_start_ts is not None and end < authoritative_start_ts:
                        self._add_known_gap(
                            symbol, start, end, reason="pre_inception", retry_count=_GAP_MAX_RETRIES
                        )
                    else:
                        parts = poll.attempted_parts(start, end) if poll else [(start, end)]
                        for a, b in parts:
                            self._charge_gap_once(symbol, a, b, GAP_REASON_FETCH_FAILED, charged)

    def _fetch_ranges_excluding_deferred_gaps(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        now_ms: Optional[int] = None,
    ) -> List[Tuple[int, int]]:
        """Split a remote range around every known gap whose retry is not due."""
        if now_ms is None:
            now_ms = self._now_ms()
        ranges = [(int(start_ts), int(end_ts))]
        for gap in sorted(
            self._get_known_gaps_in_range(symbol, start_ts, end_ts),
            key=lambda item: int(item["start_ts"]),
        ):
            if self._should_retry_gap(gap, now_ms=now_ms):
                continue
            gap_start = int(gap["start_ts"])
            gap_end = int(gap["end_ts"])
            next_ranges: List[Tuple[int, int]] = []
            for range_start, range_end in ranges:
                if gap_end < range_start or gap_start > range_end:
                    next_ranges.append((range_start, range_end))
                    continue
                if range_start < gap_start:
                    next_ranges.append((range_start, gap_start - ONE_MIN_MS))
                if gap_end < range_end:
                    next_ranges.append((gap_end + ONE_MIN_MS, range_end))
            ranges = next_ranges
            if not ranges:
                break
        return ranges

    def _should_retry_gap(
        self,
        gap: GapEntry,
        *,
        now_ms: Optional[int] = None,
    ) -> bool:
        """Check if a gap should be retried."""
        if now_ms is None:
            now_ms = self._now_ms()
        if int(gap.get("retry_count", 0)) < _GAP_MAX_RETRIES:
            if self._is_recent_hyperliquid_gap(gap, now_ms=now_ms):
                last_retry_at = int(
                    gap.get("last_retry_at", gap.get("added_at", now_ms))
                )
                return (
                    int(now_ms) - last_retry_at
                    >= _HYPERLIQUID_RECENT_GAP_RETRY_MS
                )
            return True
        return self._persistent_gap_retry_due(gap, now_ms=now_ms)

    def _persistent_gap_retry_due(self, gap: GapEntry, *, now_ms: Optional[int] = None) -> bool:
        reason = str(gap.get("reason", GAP_REASON_AUTO))
        if reason in _GAP_NON_EXPIRING_REASONS:
            return False
        if int(gap.get("retry_count", 0)) < _GAP_MAX_RETRIES:
            return False
        if now_ms is None:
            now_ms = self._now_ms()
        last_retry_at = int(
            gap.get("last_retry_at", gap.get("added_at", now_ms))
        )
        retry_ms = (
            _HYPERLIQUID_RECENT_PERSISTENT_GAP_RETRY_MS
            if self._is_recent_hyperliquid_gap(gap, now_ms=now_ms)
            else _GAP_PERSISTENT_RETRY_MS
        )
        return now_ms - last_retry_at >= retry_ms

    def clear_known_gaps(
        self,
        symbol: str,
        *,
        date_range: Optional[Tuple[int, int]] = None,
    ) -> int:
        """Clear known gaps for a symbol, optionally filtered by date range.

        Args:
            symbol: The symbol to clear gaps for
            date_range: Optional (start_ts, end_ts) to only clear gaps within this range

        Returns:
            Number of gaps cleared
        """
        idx = self._ensure_symbol_index(symbol)
        if date_range is not None and not self._gap_records_in_range(idx, *date_range):
            return 0
        # A hit removes whole records, including any part outside the request.
        # Normalize the full cohort so legacy and overlapping records still
        # follow the same proof precedence and retry rules on rewrite.
        gaps = self._normalize_gap_entries(idx["meta"]["known_gaps"])
        if not gaps:
            return 0

        if date_range is None:
            # Clear all gaps
            cleared = len(gaps)
            idx = self._ensure_symbol_index(symbol)
            idx["meta"]["known_gaps"] = []
            self._index[symbol] = idx
            self._save_index(symbol)
            if any(gap["reason"] == GAP_REASON_NO_TRADES for gap in gaps):
                self._invalidate_ema_cache(symbol, timeframe="1m")
            self._log(
                "info",
                "gaps_cleared",
                symbol=symbol,
                cleared_count=cleared,
            )
            return cleared

        # Clear only gaps overlapping with date_range
        range_start, range_end = date_range
        remaining = []
        cleared = 0
        removed_proof = False
        for gap in gaps:
            if gap["end_ts"] < range_start or gap["start_ts"] > range_end:
                # Outside range - keep
                remaining.append(gap)
            else:
                cleared += 1
                removed_proof |= gap["reason"] == GAP_REASON_NO_TRADES

        if cleared > 0:
            self._save_known_gaps_enhanced(symbol, remaining)
            if removed_proof:
                self._invalidate_ema_cache(symbol, timeframe="1m")
            self._log(
                "info",
                "gaps_cleared",
                symbol=symbol,
                cleared_count=cleared,
                date_range_start=range_start,
                date_range_end=range_end,
            )
        return cleared

    def get_gap_summary(self, symbol: str) -> Dict[str, Any]:
        """Get summary of known gaps for a symbol.

        Returns:
            Dict with keys:
            - total_gaps: Number of gap entries
            - total_minutes: Total minutes of gaps
            - persistent_gaps: Gaps at the retry limit whose retry is not due
            - retryable_gaps: Other known gaps
            - by_reason: Dict of reason -> count
            - gaps: List of gap details
        """
        gaps = self._get_known_gaps_enhanced(symbol)
        return {
            **self._summarize_known_gap_counts(gaps),
            "gaps": [
                {
                    "start_ts": g["start_ts"],
                    "end_ts": g["end_ts"],
                    "minutes": (g["end_ts"] - g["start_ts"]) // ONE_MIN_MS + 1,
                    "retry_count": g.get("retry_count", 0),
                    "reason": g.get("reason", GAP_REASON_AUTO),
                    "persistent": g.get("retry_count", 0) >= _GAP_MAX_RETRIES
                    and not self._should_retry_gap(g),
                }
                for g in gaps
            ],
        }

    def _summarize_known_gap_counts(self, gaps: List[GapEntry]) -> Dict[str, Any]:
        total_minutes = 0
        persistent = 0
        by_reason: Dict[str, int] = {}
        for gap in gaps:
            total_minutes += (gap["end_ts"] - gap["start_ts"]) // ONE_MIN_MS + 1
            if gap.get("retry_count", 0) >= _GAP_MAX_RETRIES and not self._should_retry_gap(gap):
                persistent += 1
            reason = gap.get("reason", GAP_REASON_AUTO)
            by_reason[reason] = by_reason.get(reason, 0) + 1

        return {
            "total_gaps": len(gaps),
            "total_minutes": total_minutes,
            "persistent_gaps": persistent,
            "retryable_gaps": len(gaps) - persistent,
            "by_reason": by_reason,
        }

    def _missing_spans(self, arr: np.ndarray, start_ts: int, end_ts: int) -> List[Tuple[int, int]]:
        """Return list of inclusive [gap_start, gap_end] minute-aligned spans missing in arr."""
        spans: List[Tuple[int, int]] = []
        if start_ts > end_ts:
            return spans
        if arr.size == 0:
            return [(start_ts, end_ts)]
        ts = np.asarray(arr["ts"], dtype=np.int64)
        ts = ts[(ts >= start_ts) & (ts <= end_ts)]
        if ts.size == 0:
            return [(start_ts, end_ts)]
        # head gap
        if ts[0] > start_ts:
            spans.append((start_ts, int(ts[0] - ONE_MIN_MS)))
        # Find only discontinuities; dense candle ranges need no Python row loop.
        if ts.size > 1:
            gap_indices = (ts[1:] - ts[:-1] > ONE_MIN_MS).nonzero()[0]
            if gap_indices.size:
                starts = (ts[gap_indices] + ONE_MIN_MS).tolist()
                ends = (ts[gap_indices + 1] - ONE_MIN_MS).tolist()
                spans.extend(zip(starts, ends))
        # tail gap
        if ts[-1] < end_ts:
            spans.append((int(ts[-1] + ONE_MIN_MS), end_ts))
        return spans

    @staticmethod
    def _missing_spans_step(
        arr: np.ndarray, start_ts: int, end_ts: int, step_ms: int
    ) -> List[Tuple[int, int]]:
        """Return list of inclusive [gap_start, gap_end] spans missing in arr at step_ms."""
        spans: List[Tuple[int, int]] = []
        if start_ts > end_ts or step_ms <= 0:
            return spans
        if arr.size == 0:
            return [(start_ts, end_ts)]
        ts = np.asarray(arr["ts"], dtype=np.int64)
        ts = ts[(ts >= start_ts) & (ts <= end_ts)]
        if ts.size == 0:
            return [(start_ts, end_ts)]
        ts = np.sort(ts)
        # head gap
        if ts[0] > start_ts:
            spans.append((int(start_ts), int(ts[0] - step_ms)))
        # middle gaps
        for i in range(len(ts) - 1):
            if ts[i + 1] - ts[i] > step_ms:
                spans.append((int(ts[i] + step_ms), int(ts[i + 1] - step_ms)))
        # tail gap
        if ts[-1] < end_ts:
            spans.append((int(ts[-1] + step_ms), int(end_ts)))
        return spans

    def _earliest_native_candle(
        self, symbol: str, timeframe: str, rows: np.ndarray,
    ) -> Optional[int]:
        # Native disk reads refresh this index even when no requested shard exists.
        first = self._index.get(f"{symbol}::{timeframe}", {}).get("meta", {}).get("observed_start_ts")
        if rows.size:
            row_start = int(rows[0]["ts"])
            first = min(first, row_start) if first is not None else row_start
        return first

    async def probe_candidate(self, probe: CandidateProbe, read):
        """Keep attribution task-local even when other readers share this manager."""
        token = self._candidate_probe.set(probe)
        try:
            return await read
        finally:
            self._candidate_probe.reset(token)

    @staticmethod
    def _native_retry_end(first: Optional[int], latest: int, step: int) -> int:
        # Only the actual latest completed bucket can be late. An earlier
        # observation can be outside this query or arrive during a cooldown.
        return latest - step if first is not None and first < latest else latest

    def _native_deferred_spans(
        self, symbol: str, timeframe: str, now_ms: int, first: Optional[int], latest: int, step: int,
        *, candidate: bool = True,
    ) -> list[Tuple[int, int]]:
        through = self._native_retry_end(first, latest, step)
        deferred = []
        for gap in self._native_gap_retries.get((symbol, timeframe), ()):
            if gap.background and not candidate:
                continue
            end = min(gap.end, through)
            # Only the background scheduler waits for internal holes. A live
            # strategy read can repair them as soon as the venue publishes.
            if not candidate and first is not None:
                end = min(end, first - step)
            if now_ms >= gap.retry_at:
                # A backfill can split a leading gap. Only the part still
                # before the earliest observation keeps the longer delay.
                if first is None or now_ms >= gap.prefix_retry_at:
                    continue
                end = min(end, first - step)
            if gap.start <= end:
                deferred.append((gap.start, end))
        return sorted(deferred)

    @staticmethod
    def _missing_fetch_spans(
        missing: List[Tuple[int, int]],
        start_ts: int,
        end_ts: int,
        period_ms: int,
        deferred: Iterable[Tuple[int, int]],
        *,
        overlap: bool = True,
        page_capacity: Optional[int] = None,
        audit_days: bool = False,
    ) -> List[Tuple[int, int]]:
        """Clip ordered holes to retryable windows, batching nearby work within a page."""
        # Split the requested range first so even the overlap candles stay
        # outside deferred gaps. Only ranges with missing rows need REST.
        windows = []
        cursor = start_ts
        for gap_start, gap_end in sorted(deferred):
            if gap_end < cursor or gap_start > end_ts:
                continue
            if cursor < gap_start:
                windows.append((cursor, gap_start - period_ms))
            cursor = max(cursor, gap_end + period_ms)
        if cursor <= end_ts:
            windows.append((cursor, end_ts))

        spans = []
        page_ms = page_capacity * period_ms if page_capacity is not None else None
        first = 0
        for window_start, window_end in windows:
            while first < len(missing) and missing[first][1] < window_start:
                first += 1
            first_span = len(spans)
            for i in range(first, len(missing)):
                gap_start, gap_end = missing[i]
                if gap_start > window_end:
                    break
                lo = max(window_start, gap_start)
                hi = min(window_end, gap_end)
                if audit_days:
                    # Preserve the cached part of each forced UTC-day audit so
                    # pagination can distinguish an empty first page from a stall.
                    day_ms = 1440 * ONE_MIN_MS
                    lo = max(window_start, lo // day_ms * day_ms)
                    hi = min(window_end, (hi // day_ms + 1) * day_ms - period_ms)
                elif overlap:
                    # Either edge can prove an omission even when the hole spans pages.
                    lo = max(window_start, lo - period_ms)
                    hi = min(window_end, hi + period_ms)
                if len(spans) > first_span and (
                    lo <= spans[-1][1] + period_ms if page_ms is None
                    else hi - spans[-1][0] < page_ms
                ):
                    spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
                else:
                    spans.append((lo, hi))
        return spans

    def _verified_no_trade_masks(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        rows: np.ndarray,
        *,
        index: dict,
        disk_rows: Optional[np.ndarray],
        known_gaps: list[GapEntry],
        include_runtime: bool,
        exclude_verified_no_trade_from_repair: bool = False,
    ) -> list[tuple[int, int]]:
        """Select explicit 1m proof bounded by prices from the inspected sources."""
        timestamps = rows["ts"]
        masks = []
        for gap in known_gaps:
            if gap["reason"] != GAP_REASON_NO_TRADES:
                continue
            lo, hi = int(gap["start_ts"]), int(gap["end_ts"])
            if hi < start_ts or lo > end_ts or hi < lo:
                continue
            # RMS repair handles its own price seed. Ordinary health and disk
            # audits require a predecessor and a successor within the cutoff.
            if not exclude_verified_no_trade_from_repair:
                if not timestamps.size or int(timestamps[-1]) <= hi:
                    continue
                if int(timestamps[0]) >= lo:
                    prior = self._latest_cached_ts_before(
                        symbol,
                        lo,
                        timeframe="1m",
                        index=index,
                        disk_rows=disk_rows,
                        include_runtime=include_runtime,
                    )
                    if prior is None:
                        continue
            masks.append((max(lo, start_ts), min(hi, end_ts)))
        return masks

    def check_disk_coverage(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        log_level: str = "info",
        max_span_log: int = 3,
    ) -> Dict[str, Any]:
        """Report unresolved disk gaps separately from raw absences and verified no-trades."""
        tf_norm = self._normalize_timeframe_arg(timeframe, tf)
        step_ms = _tf_to_ms(tf_norm)
        if step_ms <= 0:
            step_ms = ONE_MIN_MS
        s_ts = (int(start_ts) // step_ms) * step_ms
        e_ts = (int(end_ts) // step_ms) * step_ms
        arr = None
        if s_ts <= e_ts:
            arr = self._load_from_disk(
                symbol, s_ts, e_ts, timeframe=tf_norm, merge_memory_cache=False
            )
        sub = (
            self._slice_ts_range(arr, s_ts, e_ts)
            if arr is not None
            else np.empty(0, dtype=CANDLE_DTYPE)
        )
        missing = (
            self._missing_spans(sub, s_ts, e_ts)
            if step_ms == ONE_MIN_MS
            else self._missing_spans_step(sub, s_ts, e_ts, step_ms)
        )
        raw_missing_candles = sum((e - s) // step_ms + 1 for s, e in missing)
        raw_missing_span_count = len(missing)
        if missing and tf_norm == "1m" and sub.size:
            try:
                index = self._ensure_symbol_index(symbol)
            except CandleIndexError as exc:
                # A damaged index cannot explain any gaps. Keep the raw spans
                # and continue auditing other symbols without repairing the file.
                self._log(
                    "warning",
                    "index_load_failed",
                    symbol=symbol,
                    timeframe=tf_norm,
                    error_type=bounded_exception_type(exc),
                )
            else:
                masks = self._verified_no_trade_masks(
                    symbol,
                    s_ts,
                    e_ts,
                    sub,
                    index=index,
                    disk_rows=arr,
                    known_gaps=self._get_known_gaps_in_range(symbol, s_ts, e_ts, index=index),
                    include_runtime=False,
                )
                missing = self._subtract_spans(missing, sorted(masks))

        missing_candles = sum((e - s) // step_ms + 1 for s, e in missing)
        if missing:
            top_parts = []
            for s, e in missing[: max(1, int(max_span_log))]:
                top_parts.append(f"{self._fmt_ts(int(s))} to {self._fmt_ts(int(e))}")
            top_str = ", ".join(top_parts)
            if len(missing) > max_span_log:
                top_str = f"{top_str} (+{len(missing) - max_span_log} more)"
            self._log(
                log_level,
                "disk_coverage_missing",
                symbol=symbol,
                timeframe=tf_norm,
                start_ts=s_ts,
                end_ts=e_ts,
                missing_spans=len(missing),
                missing_candles=missing_candles,
                top=top_str,
            )
        return {
            "ok": len(missing) == 0,
            "missing_spans": missing,
            "missing_candles": missing_candles,
            "raw_missing_candles": raw_missing_candles,
            "raw_missing_span_count": raw_missing_span_count,
            "verified_no_trade_missing_candles": raw_missing_candles - missing_candles,
            "loaded_rows": int(sub.size),
            "timeframe": tf_norm,
        }

    def get_completed_candle_health(
        self,
        symbol: str,
        windows: Optional[Dict[str, int]] = None,
        *,
        now_ms: Optional[int] = None,
        max_span_log: int = 3,
        exclude_verified_no_trade_from_repair: bool = False,
    ) -> Dict[str, Any]:
        """Return read-only diagnostics for completed-candle coverage.

        This method never fetches remote data and never includes the current
        in-progress timeframe bucket. It inspects disk cache plus runtime 1m
        cache and reports whether the requested completed candle windows are
        covered without retaining the disk history in the runtime candle cache.
        RMS repair can omit all verified no-trade minutes from fetch planning.
        The metric still has to establish a continuous price seed in its input.
        """
        ts_now = _utc_now_ms() if now_ms is None else int(now_ms)
        requested = windows or {"1m": 1, "15m": 1, "1h": 1}
        normalized_windows: Dict[str, Dict[str, Any]] = {}
        for tf_raw, raw_spec in requested.items():
            tf_norm = self._normalize_timeframe_arg(str(tf_raw), None)
            required = True
            count_raw = raw_spec
            if isinstance(raw_spec, dict):
                count_raw = raw_spec.get("candles", raw_spec.get("required_candles", 1))
                required = bool(raw_spec.get("required", True))
            try:
                count = int(math.ceil(float(count_raw)))
            except Exception:
                count = 1
            normalized_windows[tf_norm] = {"candles": max(1, count), "required": required}

        tf_reports: Dict[str, Dict[str, Any]] = {}
        overall_ok = True
        for tf_norm, spec in sorted(
            normalized_windows.items(), key=lambda item: _tf_to_ms(item[0])
        ):
            required_candles = int(spec["candles"])
            required = bool(spec["required"])
            step_ms = _tf_to_ms(tf_norm)
            if step_ms <= 0:
                step_ms = ONE_MIN_MS
            start_ts, latest_expected = completed_candle_window(ts_now, step_ms, required_candles)
            end_ts = max(-1, latest_expected)

            disk_rows = None
            disk_arr = np.empty((0,), dtype=CANDLE_DTYPE)
            runtime_arr = np.empty((0,), dtype=CANDLE_DTYPE)
            combined = np.empty((0,), dtype=CANDLE_DTYPE)
            if end_ts >= start_ts:
                try:
                    disk_rows = self._load_from_disk(
                        symbol, start_ts, end_ts, timeframe=tf_norm, merge_memory_cache=False
                    )
                    if disk_rows is not None and disk_rows.size:
                        disk_arr = self._slice_ts_range(_ensure_dtype(disk_rows), start_ts, end_ts)
                except Exception as exc:
                    self._log(
                        "debug",
                        "candle_health_disk_load_failed",
                        symbol=symbol,
                        timeframe=tf_norm,
                        error_type=bounded_exception_type(exc),
                    )
                    disk_arr = np.empty((0,), dtype=CANDLE_DTYPE)

                if step_ms == ONE_MIN_MS:
                    try:
                        cached = self._cache.get(symbol)
                        if cached is not None and cached.size:
                            runtime_arr = self._slice_ts_range(
                                _ensure_dtype(cached), start_ts, end_ts
                            )
                    except Exception as exc:
                        self._log(
                            "debug",
                            "candle_health_runtime_cache_failed",
                            symbol=symbol,
                            timeframe=tf_norm,
                            error_type=bounded_exception_type(exc),
                        )
                        runtime_arr = np.empty((0,), dtype=CANDLE_DTYPE)
                combined = self._merge_overwrite(disk_arr, runtime_arr)
                combined = self._slice_ts_range(combined, start_ts, end_ts, assume_sorted=True)

            missing = (
                []
                if end_ts < start_ts
                else (
                    self._missing_spans(combined, start_ts, end_ts)
                    if step_ms == ONE_MIN_MS
                    else self._missing_spans_step(combined, start_ts, end_ts, step_ms)
                )
            )
            missing_candles = int(sum((e - s) // step_ms + 1 for s, e in missing))
            verified_no_trade_spans: List[Tuple[int, int]] = []
            deferred_missing_spans: List[Tuple[int, int]] = []
            contextual_repairs: List[Tuple[int, int]] = []
            refreshable_missing_spans: List[Tuple[int, int]] = list(missing)
            # Read refresh, gap and predecessor metadata from one validated index.
            # The next health read still checks the disk and prunes deleted shards.
            index = self._ensure_symbol_index(symbol) if step_ms == ONE_MIN_MS else None
            last_due_gap_end = -1
            if index is not None and missing:
                known_gaps = self._get_known_gaps_in_range(symbol, start_ts, end_ts, index=index)

                def intersect_missing(
                    masks: Iterable[Tuple[int, int]],
                ) -> List[Tuple[int, int]]:
                    missing_sorted = merge_minute_spans(missing)
                    masks_sorted = merge_minute_spans(masks)
                    intersections: List[Tuple[int, int]] = []
                    missing_index = 0
                    mask_index = 0
                    while (
                        missing_index < len(missing_sorted)
                        and mask_index < len(masks_sorted)
                    ):
                        missing_start, missing_end = missing_sorted[missing_index]
                        mask_start, mask_end = masks_sorted[mask_index]
                        overlap_start = max(missing_start, mask_start)
                        overlap_end = min(missing_end, mask_end)
                        if overlap_start <= overlap_end:
                            intersections.append((overlap_start, overlap_end))
                        if missing_end < mask_end:
                            missing_index += 1
                        else:
                            mask_index += 1
                    return intersections

                verified_masks = self._verified_no_trade_masks(
                    symbol,
                    start_ts,
                    end_ts,
                    combined,
                    index=index,
                    disk_rows=disk_rows,
                    known_gaps=known_gaps,
                    include_runtime=True,
                    exclude_verified_no_trade_from_repair=exclude_verified_no_trade_from_repair,
                )
                deferred_masks: List[Tuple[int, int]] = []
                for gap in known_gaps:
                    gap_start = int(gap["start_ts"])
                    gap_end = int(gap["end_ts"])
                    if gap_end < start_ts or gap_start > end_ts:
                        continue
                    clipped_gap = (max(gap_start, start_ts), min(gap_end, end_ts))
                    reason = str(gap.get("reason", GAP_REASON_AUTO))
                    if reason == GAP_REASON_NO_TRADES:
                        continue
                    if not self._should_retry_gap(gap, now_ms=ts_now):
                        deferred_masks.append(clipped_gap)
                    else:
                        last_due_gap_end = max(last_due_gap_end, clipped_gap[1])

                verified_no_trade_spans = intersect_missing(verified_masks)
                deferred_missing_spans = intersect_missing(deferred_masks)
                if known_gaps and self._record_payload_gaps_as_known:
                    checked = _KnownGapIndex(known_gaps)
                    contextual_repairs = [
                        (lo, hi) for lo, hi in missing
                        if self._kucoin_verification_bounds(
                            symbol, combined, lo, hi, checked, now_ms=ts_now
                        ) is not None
                    ]
                    deferred_missing_spans = self._subtract_spans(
                        deferred_missing_spans, contextual_repairs
                    )
                    # A quiet candidate admits one proof page per turn. When
                    # the backlog outlasts the cooldown, rotate failed pages
                    # behind work that has waited longer or has never run.
                    if len(contextual_repairs) > 1:
                        contextual_repairs.sort(key=lambda span: max(
                            int(gap.get("last_contextual_retry_at", 0))
                            for gap in checked.overlapping(*span)
                            if gap["reason"] != GAP_REASON_NO_TRADES
                        ))
                refreshable_missing_spans = self._subtract_spans(
                    missing, merge_minute_spans([*verified_no_trade_spans, *deferred_missing_spans])
                )

            elif missing:
                first = self._earliest_native_candle(symbol, tf_norm, combined)
                deferred = self._native_deferred_spans(
                    symbol, tf_norm, ts_now, first, latest_expected, step_ms
                )
                refreshable_missing_spans = self._subtract_spans(missing, deferred, step_ms)
                deferred_missing_spans = self._subtract_spans(
                    missing, refreshable_missing_spans, step_ms
                )

            def span_candle_count(spans: Iterable[Tuple[int, int]]) -> int:
                return int(sum((e - s) // step_ms + 1 for s, e in spans))

            verified_no_trade_missing_candles = span_candle_count(
                verified_no_trade_spans
            )
            deferred_missing_candles = span_candle_count(deferred_missing_spans)
            refreshable_missing_candles = span_candle_count(
                refreshable_missing_spans
            )
            last_cached_ts: Optional[int] = None
            if combined.size:
                last_cached_ts = int(np.max(combined["ts"].astype(np.int64)))
            last_disk_ts: Optional[int] = None
            if disk_arr.size:
                last_disk_ts = int(np.max(disk_arr["ts"].astype(np.int64)))
            last_runtime_ts: Optional[int] = None
            if runtime_arr.size:
                last_runtime_ts = int(np.max(runtime_arr["ts"].astype(np.int64)))
            last_ws_final_ts = (
                self._index_timestamp(index, "last_ws_final_ts") if index is not None else 0
            )
            last_ws_persist_ms = (
                self._index_timestamp(index, "last_ws_persist_ms") if index is not None else 0
            )

            synthetic_count = 0
            if step_ms == ONE_MIN_MS:
                try:
                    synthetic_count = int(
                        sum(
                            1
                            for ts in self._synthetic_timestamps.get(symbol, set())
                            if int(start_ts) <= int(ts) <= int(end_ts)
                        )
                    )
                except Exception:
                    synthetic_count = 0

            top_spans = [
                {
                    "start_ts": int(s),
                    "end_ts": int(e),
                    "start": self._fmt_ts(int(s)),
                    "end": self._fmt_ts(int(e)),
                    "candles": int((e - s) // step_ms + 1),
                }
                for s, e in missing[: max(1, int(max_span_log))]
            ]
            last_refresh_ms = (
                self._index_timestamp(index, "last_refresh_ms") if index is not None else 0
            )
            gap_summary = (
                self._summarize_known_gap_counts(
                    self._normalize_gap_entries(index.get("meta", {}).get("known_gaps", []))
                )
                if index is not None
                else {
                    "total_gaps": 0,
                    "total_minutes": 0,
                    "persistent_gaps": 0,
                    "retryable_gaps": 0,
                    "by_reason": {},
                    "gaps": [],
                }
            )
            coverage_ok = len(missing) == 0
            open_tail_gap = bool(
                missing and end_ts >= start_ts and int(missing[-1][1]) >= int(end_ts)
            )
            if open_tail_gap and last_cached_ts is None and end_ts >= start_ts:
                prior_cached_ts = self._latest_cached_ts_before(
                    symbol, start_ts, timeframe=tf_norm, index=index, disk_rows=disk_rows
                )
                if prior_cached_ts is not None:
                    last_cached_ts = int(prior_cached_ts)
                    if last_disk_ts is None:
                        last_disk_ts = int(prior_cached_ts)
            tail_gap_candles = 0
            if open_tail_gap:
                if last_cached_ts is None:
                    tail_gap_candles = int((end_ts - start_ts) // step_ms) + 1
                else:
                    tail_gap_candles = int(max(0, (end_ts - int(last_cached_ts)) // step_ms))
            overall_ok = overall_ok and (coverage_ok or not required)
            tf_reports[tf_norm] = {
                "timeframe": tf_norm,
                "required": bool(required),
                "period_ms": int(step_ms),
                "required_candles": int(required_candles),
                "start_ts": int(start_ts),
                "end_ts": int(end_ts),
                "latest_expected_ts": int(latest_expected),
                "current_in_progress_excluded": True,
                "coverage_ok": bool(coverage_ok),
                "loaded_rows": int(combined.shape[0]),
                "disk_loaded_rows": int(disk_arr.shape[0]),
                "runtime_loaded_rows": int(runtime_arr.shape[0]),
                "missing_spans": missing,
                "missing_spans_preview": top_spans,
                "missing_candles": int(missing_candles),
                "verified_no_trade_missing_candles": int(
                    verified_no_trade_missing_candles
                ),
                "deferred_missing_candles": int(deferred_missing_candles),
                "refreshable_missing_candles": int(
                    refreshable_missing_candles
                ),
                "refreshable_missing_spans": refreshable_missing_spans,
                "contextual_repairs": contextual_repairs,
                "refresh_needed": bool(refreshable_missing_candles > 0),
                "last_due_gap_end": last_due_gap_end,
                "open_tail_gap": bool(open_tail_gap),
                "tail_gap_candles": int(tail_gap_candles),
                "tail_gap_age_ms": (
                    int(max(0, latest_expected - int(last_cached_ts)))
                    if open_tail_gap and last_cached_ts is not None and latest_expected >= 0
                    else None
                ),
                "last_cached_ts": last_cached_ts,
                "last_cached_age_ms": (
                    int(max(0, latest_expected - last_cached_ts))
                    if last_cached_ts is not None and latest_expected >= 0
                    else None
                ),
                "last_disk_ts": last_disk_ts,
                "last_runtime_ts": last_runtime_ts,
                "last_ws_final_ts": (
                    int(last_ws_final_ts) if last_ws_final_ts > 0 else None
                ),
                "last_ws_persist_ms": int(last_ws_persist_ms),
                "ws_persisted_contributed_to_tail": bool(
                    last_ws_final_ts > 0
                    and last_cached_ts is not None
                    and int(last_ws_final_ts) == int(last_cached_ts)
                ),
                "last_refresh_ms": int(last_refresh_ms),
                "refresh_age_ms": (
                    int(max(0, ts_now - int(last_refresh_ms))) if int(last_refresh_ms) > 0 else None
                ),
                "runtime_synthetic_count": int(synthetic_count),
                "known_gaps_total": int(gap_summary.get("total_gaps", 0)),
                "known_gaps_minutes": int(gap_summary.get("total_minutes", 0)),
                "known_gaps_persistent": int(gap_summary.get("persistent_gaps", 0)),
                "known_gaps_retryable": int(gap_summary.get("retryable_gaps", 0)),
                "known_gaps_by_reason": dict(gap_summary.get("by_reason", {}) or {}),
            }

        return {
            "symbol": symbol,
            "generated_ms": int(ts_now),
            "ok": bool(overall_ok),
            "timeframes": tf_reports,
        }

    def rebuild_index_for_range(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        log_level: str = "info",
    ) -> Dict[str, Any]:
        """Rebuild index.json metadata for shards intersecting [start_ts, end_ts]."""
        tf_norm = self._normalize_timeframe_arg(timeframe, tf)
        step_ms = _tf_to_ms(tf_norm)
        if step_ms <= 0:
            step_ms = ONE_MIN_MS
        s_ts = (int(start_ts) // step_ms) * step_ms
        e_ts = (int(end_ts) // step_ms) * step_ms
        if s_ts > e_ts:
            return {
                "updated": 0,
                "removed": 0,
                "scanned": 0,
                "timeframe": tf_norm,
                "start_ts": s_ts,
                "end_ts": e_ts,
            }

        # Ensure shard path cache is fresh for this symbol/tf.
        self._invalidate_shard_paths_cache(symbol, tf=tf_norm)
        shard_paths = self._iter_shard_paths(symbol, tf=tf_norm)

        idx = self._ensure_symbol_index(symbol, tf=tf_norm)
        shards = idx.setdefault("shards", {})

        updated = 0
        removed = 0
        scanned = 0

        for day_key, (day_start, day_end) in self._date_keys_between(s_ts, e_ts).items():
            if day_end < s_ts or day_start > e_ts:
                continue
            path = shard_paths.get(day_key)
            if path is None or not os.path.exists(path):
                if day_key in shards:
                    shards.pop(day_key, None)
                    removed += 1
                continue
            try:
                arr = _ensure_dtype(self._load_shard(path))
            except Exception:
                arr = np.empty((0,), dtype=CANDLE_DTYPE)
            if arr.size == 0:
                if day_key in shards:
                    shards.pop(day_key, None)
                    removed += 1
                continue
            arr = np.sort(arr, order="ts")
            crc = int(zlib.crc32(arr.tobytes()) & 0xFFFFFFFF)
            shards[day_key] = {
                "path": path,
                "min_ts": int(arr[0]["ts"]),
                "max_ts": int(arr[-1]["ts"]),
                "count": int(arr.shape[0]),
                "crc32": crc,
            }
            updated += 1
            scanned += 1

        idx["shards"] = shards
        pruned = 0
        try:
            pruned = int(self._prune_missing_shards_from_index(idx) or 0)
        except Exception:
            pruned = 0
        if pruned:
            removed += pruned

        # Guard against corrupted refresh timestamps that prevent updates.
        meta = idx.setdefault("meta", {})
        now = self._now_ms()
        try:
            last_refresh = int(meta.get("last_refresh_ms", 0) or 0)
        except Exception:
            last_refresh = 0
        meta_changed = False
        if last_refresh > (now + ONE_MIN_MS):
            meta["last_refresh_ms"] = 0
            meta_changed = True
            self._log(
                "warning",
                "index_last_refresh_in_future",
                symbol=symbol,
                timeframe=tf_norm,
                last_refresh_ms=last_refresh,
                now=now,
            )

        if updated or removed or meta_changed:
            self._save_index(symbol, tf=tf_norm)

        self._log(
            log_level,
            "index_rebuild_range",
            symbol=symbol,
            timeframe=tf_norm,
            start_ts=s_ts,
            end_ts=e_ts,
            scanned=scanned,
            updated=updated,
            removed=removed,
        )

        return {
            "updated": updated,
            "removed": removed,
            "scanned": scanned,
            "timeframe": tf_norm,
            "start_ts": s_ts,
            "end_ts": e_ts,
        }

    # ----- Refresh metadata helpers -----

    @staticmethod
    def _index_timestamp(index: dict, name: str) -> int:
        try:
            return int(index.get("meta", {}).get(name, 0) or 0)
        except Exception:
            return 0

    def _get_last_refresh_ms(self, symbol: str) -> int:
        return self._index_timestamp(self._ensure_symbol_index(symbol), "last_refresh_ms")

    def get_last_refresh_ms(self, symbol: str) -> int:
        """Public helper to read last refresh timestamp (ms) from index metadata."""
        return self._get_last_refresh_ms(symbol)

    def get_last_final_ts(
        self,
        symbol: str,
        timeframe: Optional[str] = None,
        *,
        tf: Optional[str] = None,
    ) -> int:
        """Return the last locally cached finalized timestamp for one timeframe."""
        tf_norm = self._normalize_timeframe_arg(timeframe, tf)
        idx = self._ensure_symbol_index(symbol, timeframe=timeframe, tf=tf)
        try:
            last_final = int(idx.get("meta", {}).get("last_final_ts", 0) or 0)
        except Exception:
            last_final = 0
        if last_final <= 0:
            try:
                last_final = max(
                    (
                        int(shard.get("max_ts", 0) or 0)
                        for shard in (idx.get("shards", {}) or {}).values()
                        if isinstance(shard, dict)
                    ),
                    default=0,
                )
            except (TypeError, ValueError):
                last_final = 0
        if tf_norm == "1m":
            mem = self._cache.get(symbol)
            if mem is not None and len(mem) > 0:
                latest_expected = (
                    (self._now_ms() // ONE_MIN_MS) * ONE_MIN_MS - ONE_MIN_MS
                )
                ts_vals = mem["ts"]
                finalized = ts_vals[ts_vals <= latest_expected]
                if len(finalized) > 0:
                    last_final = max(last_final, int(np.max(finalized)))
        return last_final

    def _set_last_refresh_meta(
        self, symbol: str, last_refresh_ms: int, last_final_ts: Optional[int] = None
    ) -> None:
        idx = self._ensure_symbol_index(symbol)
        meta = idx.setdefault("meta", {})
        meta["last_refresh_ms"] = int(last_refresh_ms)
        if last_final_ts is not None:
            meta["last_final_ts"] = int(last_final_ts)
        self._index[symbol] = idx
        self._save_index(symbol)

    # ----- Coverage / history-bound tracking -----

    def _infer_legacy_authoritative_start_ts(self, meta: Dict[str, Any]) -> Optional[int]:
        """Infer authoritative lower bound from legacy inception/pre_inception metadata.

        Old caches used `inception_ts` both as earliest observed candle and as an implicit
        lower bound when paired with persistent `pre_inception` gaps immediately preceding it.
        Preserve that learned boundary during migration instead of dropping it.
        """
        try:
            observed_start = meta.get("observed_start_ts", meta.get("inception_ts"))
            if observed_start is None:
                return None
            observed_start = int(observed_start)
            cutoff_end = observed_start - ONE_MIN_MS
            for gap in meta.get("known_gaps", []):
                if not isinstance(gap, dict):
                    continue
                if str(gap.get("reason", "")) != "pre_inception":
                    continue
                try:
                    gap_end = int(gap.get("end_ts"))
                    gap_start = int(gap.get("start_ts"))
                    retry_count = int(gap.get("retry_count", 0))
                except Exception:
                    continue
                if retry_count < _GAP_MAX_RETRIES:
                    continue
                if gap_start < observed_start and gap_end >= cutoff_end:
                    return observed_start
        except Exception:
            return None
        return None

    def _get_inception_ts(self, symbol: str) -> Optional[int]:
        """Return earliest observed candle timestamp for this symbol, or None.

        Historically this field was also used as an authoritative exchange-history lower bound.
        It now tracks only local observed coverage, while authoritative clipping uses
        ``authoritative_start_ts``.
        """
        idx = self._ensure_symbol_index(symbol)
        try:
            meta = idx.get("meta", {})
            val = meta.get("observed_start_ts", meta.get("inception_ts"))
            return int(val) if val is not None else None
        except Exception:
            return None

    def _set_inception_ts(self, symbol: str, ts: int, *, save: bool = True) -> bool:
        """Set earliest observed candle timestamp for this symbol."""
        idx = self._ensure_symbol_index(symbol)
        meta = idx.setdefault("meta", {})
        current = meta.get("observed_start_ts", meta.get("inception_ts"))
        observed_ts = int(ts) if current is None else min(int(current), int(ts))
        auth_current = meta.get("authoritative_start_ts")
        auth_updated = auth_current is not None and observed_ts < int(auth_current)
        # A shard can already have recorded the observed start in this batch.
        # The authoritative boundary and its gaps still need to agree with it.
        if current is not None and observed_ts == int(current) and not auth_updated:
            return False

        meta["observed_start_ts"] = observed_ts
        meta["inception_ts"] = observed_ts  # legacy alias
        if auth_updated:
            meta["authoritative_start_ts"] = observed_ts
            meta["authoritative_start_source"] = "observed_data"
        self._index[f"{symbol}::1m"] = idx
        if save:
            self._save_index(symbol)
        if auth_updated:
            try:
                self._prune_pre_inception_gaps(symbol, observed_ts, save=save)
            except Exception as exc:
                self._log(
                    "warning",
                    "prune_pre_inception_gaps_failed",
                    symbol=symbol,
                    error_type=bounded_exception_type(exc),
                )
        self._log(
            "debug",
            "inception_ts_updated",
            symbol=symbol,
            old_ts=current,
            new_ts=observed_ts,
        )
        return True

    def _first_ohlcv_cache_path(self) -> Path:
        return Path(self.cache_dir) / "first_ohlcv_timestamps_unified_exchange_specific.json"

    def _first_ohlcv_cache_version_path(self) -> Path:
        return Path(self.cache_dir) / "first_ohlcv_timestamps_unified.version"

    def _first_ohlcv_cache_symbols_path(self) -> Path:
        return (
            Path(self.cache_dir)
            / "first_ohlcv_timestamps_unified_exchange_specific_symbols.json"
        )

    def _first_ohlcv_cache_exchange_name(self) -> str:
        exchange_name = str(self.exchange_name or self._ex_id or "").lower()
        return _FIRST_OHLCV_EXCHANGE_CACHE_ALIASES.get(exchange_name, exchange_name)

    def _lookup_cached_authoritative_start_ts(self, symbol: str) -> Optional[int]:
        cache_path = self._first_ohlcv_cache_path()
        symbols_path = self._first_ohlcv_cache_symbols_path()
        if not cache_path.exists() or not symbols_path.exists():
            return None
        try:
            with open(self._first_ohlcv_cache_version_path(), "r", encoding="utf-8") as f:
                if int(f.read().strip()) != FIRST_OHLCV_TIMESTAMPS_CACHE_VERSION:
                    return None
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            with open(symbols_path, "r", encoding="utf-8") as f:
                cached_symbols = json.load(f)
            if not isinstance(data, dict) or not isinstance(cached_symbols, dict):
                return None
            exchange_name = self._first_ohlcv_cache_exchange_name()
            cache_keys = [symbol]
            markets = getattr(self.exchange, "markets", {}) if self.exchange is not None else {}
            if isinstance(markets, dict):
                for market_symbol, market in markets.items():
                    if not isinstance(market, dict):
                        continue
                    resolved_symbol = str(market.get("symbol") or market_symbol)
                    if resolved_symbol != symbol:
                        continue
                    native_id = str(market.get("id") or "").strip()
                    if native_id and native_id not in cache_keys:
                        cache_keys.append(native_id)
                    if native_id:
                        qualifiers = set(exchange_name_aliases(exchange_name))
                        qualifiers.update(exchange_name_aliases(self.exchange_name))
                        qualifiers.update(exchange_name_aliases(self._ex_id))
                        for qualifier in sorted(qualifiers):
                            qualified_id = f"{qualifier}::{native_id}"
                            if qualified_id not in cache_keys:
                                cache_keys.append(qualified_id)
            base_coin = symbol.split("/")[0].strip()
            if base_coin != symbol:
                cache_keys.append(base_coin)
            for cache_key in cache_keys:
                exchange_values = data.get(cache_key, {})
                if not isinstance(exchange_values, dict):
                    continue
                value = exchange_values.get(exchange_name)
                provenance_values = cached_symbols.get(cache_key, {})
                cached_symbol = (
                    provenance_values.get(exchange_name)
                    if isinstance(provenance_values, dict)
                    else None
                )
                if (
                    value is not None
                    and float(value) > 0.0
                    and cached_symbol == symbol
                ):
                    return int(value)
            return None
        except Exception:
            return None

    def _get_authoritative_start_ts(self, symbol: str) -> Optional[int]:
        """Return authoritative exchange-history lower bound, if known."""
        idx = self._ensure_symbol_index(symbol)
        meta = idx.setdefault("meta", {})
        try:
            value = meta.get("authoritative_start_ts")
            if value is not None:
                return int(value)
        except Exception:
            pass

        cached = self._lookup_cached_authoritative_start_ts(symbol)
        if cached is not None:
            self._set_authoritative_start_ts(
                symbol,
                cached,
                source="exchange_specific_cache",
                save=True,
            )
            idx = self._ensure_symbol_index(symbol)
            value = idx.get("meta", {}).get("authoritative_start_ts")
            return int(value) if value is not None else None
        return None

    def _set_authoritative_start_ts(
        self, symbol: str, ts: int, *, source: str, save: bool = True
    ) -> None:
        """Persist authoritative exchange-history lower bound for this symbol."""
        idx = self._ensure_symbol_index(symbol)
        meta = idx.setdefault("meta", {})
        observed_start = self._get_inception_ts(symbol)
        authoritative_ts = int(ts)
        authoritative_source = str(source)
        if observed_start is not None and observed_start < authoritative_ts:
            authoritative_ts = int(observed_start)
            authoritative_source = "observed_data"
        current = meta.get("authoritative_start_ts")
        if current is None or authoritative_ts < int(current):
            meta["authoritative_start_ts"] = authoritative_ts
            meta["authoritative_start_source"] = authoritative_source
            self._index[f"{symbol}::1m"] = idx
            if save:
                self._save_index(symbol)
            try:
                self._prune_pre_inception_gaps(symbol, authoritative_ts, save=save)
            except Exception as exc:
                self._log(
                    "warning",
                    "prune_pre_inception_gaps_failed",
                    symbol=symbol,
                    error_type=bounded_exception_type(exc),
                )

    def _prune_pre_inception_gaps(self, symbol: str, inception_ts: int, *, save: bool = True) -> None:
        """Trim/remove known gaps with reason='pre_inception' now covered by real data."""
        gaps = self._get_known_gaps_enhanced(symbol)
        if not gaps:
            return
        cutoff_end = int(inception_ts) - ONE_MIN_MS
        changed = False
        new_gaps: List[GapEntry] = []

        for g in gaps:
            try:
                if str(g.get("reason", "")) != "pre_inception":
                    new_gaps.append(g)
                    continue
                s = int(g.get("start_ts", 0))
                e = int(g.get("end_ts", 0))
                if e <= cutoff_end:
                    new_gaps.append(g)
                    continue
                if s <= cutoff_end:
                    # Overlaps: trim to end before inception
                    trimmed: GapEntry = {
                        "start_ts": s,
                        "end_ts": cutoff_end,
                        "retry_count": int(g.get("retry_count", 0)),
                        "reason": "pre_inception",
                        "added_at": int(g.get("added_at", 0)),
                    }
                    if trimmed["start_ts"] <= trimmed["end_ts"]:
                        new_gaps.append(trimmed)
                    changed = True
                    continue
                # Entirely after inception: remove
                changed = True
            except Exception:
                new_gaps.append(g)

        if changed:
            self._save_known_gaps_enhanced(symbol, new_gaps, defer_index=not save)

    def _maybe_update_inception_ts(self, symbol: str, arr: np.ndarray, *, save: bool = True) -> bool:
        """Update inception_ts if arr contains an earlier timestamp than known."""
        if arr.size == 0:
            return False
        first_ts = int(arr[0]["ts"]) if arr.ndim else int(arr["ts"])
        return self._set_inception_ts(symbol, first_ts, save=save)

    # ----- CCXT fetching -----

    async def _apply_rate_limit_backoff(self) -> None:
        """Wait if we're in a global rate limit backoff period.

        When a rate limit is hit, all concurrent requests should pause to avoid
        the thundering herd problem where they all retry simultaneously.
        """
        self._raise_if_shutdown_requested("rate_limit_backoff")
        while (wait_time := self._rate_limit_until - time.monotonic()) > 0:
            self._log("debug", "rate_limit_global_wait", wait_seconds=round(wait_time, 2))
            await self._sleep_interruptible(wait_time, stage="rate_limit_backoff")

    async def _apply_remote_fetch_spacing(self, *, symbol: str, tf: str) -> None:
        """Check backoff after every queue wait and space starts, not completions."""
        interval_ms = self._remote_fetch_min_interval_ms
        if interval_ms <= 0.0:
            await self._apply_rate_limit_backoff()
            return
        async with asyncio.timeout(self._remote_fetch_time_remaining()):
            async with self._remote_fetch_spacing_lock:
                self._raise_if_shutdown_requested("remote_fetch_spacing")
                last = self._remote_fetch_last_started
                if last is not None:
                    next_start = last + interval_ms / 1000.0
                    while (delay := next_start - time.monotonic()) > 0.0:
                        wait_ms = math.ceil(delay * 1000.0)
                        self._log(
                            "debug",
                            "remote_fetch_spacing_wait",
                            symbol=symbol,
                            tf=tf,
                            wait_ms=wait_ms,
                            interval_ms=int(interval_ms),
                        )
                        with ema_timing.measure("remote_spacing_sleep", requested_ms=wait_ms):
                            await self._sleep_interruptible(delay, stage="remote_fetch_spacing")
                # A peer may have received a 429 while we were waiting. Keep
                # the lock until the pause ends so waiters cannot burst on release.
                await self._apply_rate_limit_backoff()
                self._remote_fetch_time_remaining()
                self._remote_fetch_last_started = time.monotonic()

    async def _set_global_rate_limit(self, backoff_seconds: float = 5.0) -> None:
        """Set a global rate limit backoff that affects all concurrent requests."""
        async with self._rate_limit_lock:
            new_until = time.monotonic() + backoff_seconds
            # Only extend if the new backoff is longer than existing
            if new_until > self._rate_limit_until:
                self._rate_limit_until = new_until
                self._rate_limit_count += 1
                self._log(
                    "debug",
                    "rate_limit_global_set",
                    backoff_seconds=backoff_seconds,
                    total_count=self._rate_limit_count,
                )

    def _check_rest_failure_cooldown(self, fetch_range: Tuple[str, str, int, int]) -> None:
        symbol, timeframe, start, stop = fetch_range
        now = time.monotonic()
        for key, deadline in list(self._rest_failure_deadlines.items()):
            if deadline <= now:
                self._rest_failure_deadlines.pop(key)
            elif key[:2] == (symbol, timeframe) and key[2] < stop and start < key[3]:
                raise OhlcvFetchCooldown(
                    f"OHLCV transport cooldown symbol={symbol} tf={timeframe} "
                    f"since_ts={start} end_exclusive_ts={stop}"
                )

    def _defer_rest_failure(self, fetch_range: Tuple[str, str, int, int]) -> None:
        self._rest_failure_deadlines[fetch_range] = time.monotonic() + _REST_FAILURE_COOLDOWN_SECONDS
        self._rest_failure_deadlines.move_to_end(fetch_range)
        if len(self._rest_failure_deadlines) > 1024:
            self._rest_failure_deadlines.popitem(last=False)

    @ema_timing.timed_async("remote_fetch")
    async def _ccxt_fetch_ohlcv_once(
        self,
        symbol: str,
        since_ms: int,
        limit: int,
        end_exclusive_ms: Optional[int] = None,
        timeframe: Optional[str] = None,
        *,
        tf: Optional[str] = None,
        retry: bool = True,
        retry_pending: bool = False,
    ) -> list:
        """Fetch a single OHLCV page from ccxt, with basic retry/backoff."""
        self._raise_if_shutdown_requested("ccxt_fetch_ohlcv_once")
        if self.exchange is None:
            return []
        # Determine method to call (exchange instance or module)
        ex = self.exchange
        if not hasattr(ex, "fetch_ohlcv"):
            return []

        exid = (self._ex_id or "").lower() if isinstance(self._ex_id, str) else ""
        is_bybit = "bybit" in exid
        is_weex = "weex" in exid
        is_hyperliquid = "hyperliquid" in exid
        max_attempts = (9 if is_bybit else 5) if retry else 1
        backoff = 1.0 if is_bybit else 0.5
        backoff_cap = 20.0 if is_bybit else 8.0
        last_exc: Optional[Exception] = None
        tf_norm = self._normalize_timeframe_arg(timeframe, tf, default=self._ccxt_timeframe)
        requested_end = (
            int(end_exclusive_ms) if end_exclusive_ms is not None
            else int(since_ms) + int(limit) * _tf_to_ms(tf_norm)
        )
        fetch_range = (symbol, tf_norm, int(since_ms), requested_end)
        # The caller owns the symbol/timeframe fetch lock. Recheck here after
        # any lock wait, including readers that bypass ordinary tail refresh.
        self._check_rest_failure_cooldown(fetch_range)
        probe = self._candidate_probe.get()
        for attempt in range(max_attempts):
            self._raise_if_shutdown_requested("ccxt_fetch_ohlcv_once")
            self._remote_fetch_time_remaining()
            # Wait for global rate limit backoff if one is active
            await self._apply_rate_limit_backoff()
            request_timeout = None
            start_emitted = False
            entered_exchange_fetch = False
            try:
                params: Dict[str, Any] = {}
                request_limit = int(limit)
                # Bitget account-mode detection enables UTA routing on the shared
                # authenticated CCXT client. Public candle history is account-
                # independent, and the UTA candle endpoint may expose a shorter
                # history than the classic futures history endpoint. Override only
                # this public request so live UTA accounts retain private v3 routing
                # without losing older strategy candles.
                if "bitget" in exid:
                    params["uta"] = False
                # Provide an end bound for exchanges that support it.
                # Note: Avoid passing 'until' to Bitget due to API validation errors on non-1m tfs.
                if is_weex and end_exclusive_ms is not None:
                    request_limit, params = self._weex_ohlcv_request_plan(
                        since_ms=int(since_ms),
                        end_exclusive_ms=int(end_exclusive_ms),
                        timeframe=tf_norm,
                    )
                elif end_exclusive_ms is not None:
                    exid = (self._ex_id or "").lower() if isinstance(self._ex_id, str) else ""
                    # Avoid 'until' for exchanges where it yields tail-anchored or inconsistent pages
                    # leading to incomplete forward pagination on first run.
                    if (
                        "bitget" not in exid
                        and "okx" not in exid
                        and "bybit" not in exid
                        and "kucoin" not in exid
                        and "gateio" not in exid
                    ):
                        params["until"] = int(end_exclusive_ms) - 1

                # Bybit v5 requires a category for some market data routes. CCXT usually infers
                # this from the market, but being explicit avoids intermittent misclassification.
                if "bybit" in exid:
                    params.setdefault("category", "linear")

                # Slot contention and spacing share the acquisition deadline.
                # A waiter must not spend its spacing interval in the slot queue.
                request_timeout = asyncio.timeout(self._remote_fetch_time_remaining())
                async with request_timeout, self._net_sem or nullcontext():
                    await self._apply_remote_fetch_spacing(symbol=symbol, tf=tf_norm)
                    self._remote_fetch_time_remaining()
                    if probe is not None and not probe.attempted:
                        probe.charge()
                        probe.attempted = True
                    t0 = time.monotonic()
                    self._emit_remote_fetch(
                        {
                            "kind": "ccxt_fetch_ohlcv",
                            "stage": "start",
                            "exchange": str(self._ex_id),
                            "symbol": symbol,
                            "tf": tf_norm,
                            "since_ts": int(since_ms),
                            "limit": int(request_limit),
                            "attempt": int(attempt + 1),
                            "params": dict(params),
                        }
                    )
                    start_emitted = True
                    self._log(
                        "debug",
                        "ccxt_fetch_ohlcv",
                        symbol=symbol,
                        tf=tf_norm,
                        since_ts=int(since_ms),
                        limit=request_limit,
                        attempt=attempt + 1,
                        param_keys=_bounded_remote_fetch_param_keys(params),
                    )
                    self._remote_fetch_time_remaining()
                    # Synchronous start observers may take time. Anchor the
                    # next interval at transport entry, with no intervening await.
                    if self._remote_fetch_min_interval_ms > 0.0:
                        self._remote_fetch_last_started = time.monotonic()
                    entered_exchange_fetch = True
                    res = await ex.fetch_ohlcv(
                        symbol,
                        timeframe=tf_norm,
                        since=since_ms,
                        limit=request_limit,
                        params=params,
                    )
                if tf_norm == "1m" and not isinstance(res, (list, tuple)):
                    raise ValueError("invalid OHLCV response")
                first_ts = None
                last_ts = None
                if res:
                    try:
                        first_ts = int(res[0][0])
                    except Exception:
                        first_ts = None
                    try:
                        last_ts = int(res[-1][0])
                    except Exception:
                        last_ts = None
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self._emit_remote_fetch(
                    {
                        "kind": "ccxt_fetch_ohlcv",
                        "stage": "ok",
                        "exchange": str(self._ex_id),
                        "symbol": symbol,
                        "tf": tf_norm,
                        "since_ts": int(since_ms),
                        "rows": int(len(res) if res else 0),
                        "first_ts": first_ts,
                        "last_ts": last_ts,
                        "elapsed_ms": elapsed_ms,
                    }
                )
                self._log(
                    "debug",
                    "ccxt_fetch_ohlcv_ok",
                    symbol=symbol,
                    tf=tf_norm,
                    since_ts=int(since_ms),
                    rows=(len(res) if res else 0),
                    first_ts=first_ts,
                    last_ts=last_ts,
                )
                return res
            except CandidateBudgetExhausted:
                raise
            except Exception as e:  # pragma: no cover - network not used in tests
                last_exc = e
                raw_err_type = type(e).__name__
                err_type = bounded_exception_type(e)
                elapsed_ms = int((time.monotonic() - t0) * 1000) if "t0" in locals() else None
                budget_expired = bool(
                    request_timeout is not None and request_timeout.expired()
                )
                if (
                    not budget_expired
                    and not entered_exchange_fetch
                    and isinstance(e, TimeoutError)
                ):
                    try:
                        self._remote_fetch_time_remaining()
                    except TimeoutError:
                        budget_expired = True
                if start_emitted:
                    if budget_expired:
                        self._emit_remote_fetch(
                            {
                                "kind": "ccxt_fetch_ohlcv",
                                "stage": "budget_expired",
                                "budget_expired": True,
                                "exchange": str(self._ex_id),
                                "symbol": symbol,
                                "tf": tf_norm,
                                "since_ts": int(since_ms),
                                "attempt": int(attempt + 1),
                                "elapsed_ms": elapsed_ms,
                                "params": dict(params) if "params" in locals() else None,
                                "error_type": err_type,
                            }
                        )
                    else:
                        self._emit_remote_fetch(
                            {
                                "kind": "ccxt_fetch_ohlcv",
                                "stage": "error",
                                "exchange": str(self._ex_id),
                                "symbol": symbol,
                                "tf": tf_norm,
                                "since_ts": int(since_ms),
                                "attempt": int(attempt + 1),
                                "elapsed_ms": elapsed_ms,
                                "params": dict(params) if "params" in locals() else None,
                                "error_type": err_type,
                            }
                        )
                msg_l = str(e).lower()
                is_rate_limit = isinstance(e, RateLimitExceeded) or any(
                    marker in msg_l for marker in ("rate limit", "too many", "429", "10006")
                )
                retry_after = getattr(e, "retry_after_seconds", 0.0)
                if not isinstance(retry_after, (int, float)) or not 0.0 < retry_after < math.inf:
                    retry_after = 0.0
                retry_after = min(_MAX_REST_RETRY_AFTER_SECONDS, retry_after)
                global_backoff = (10.0 if is_hyperliquid else 5.0) if is_rate_limit else 0.0
                global_backoff = max(global_backoff, retry_after)
                if global_backoff > 0.0:
                    await self._set_global_rate_limit(global_backoff)
                # Keep backpressure evidence even when the caller's budget ran
                # out during the request. The budget itself is never renewed.
                exhausted = attempt == max_attempts - 1
                try:
                    self._remote_fetch_time_remaining()
                except TimeoutError:
                    # Cancellation by this caller's timeout yielded no transport
                    # result. An actual connector failure still starts cooldown.
                    if not budget_expired and request_timeout is not None and not request_timeout.expired():
                        self._defer_rest_failure(fetch_range)
                    raise
                if budget_expired:
                    raise TimeoutError("live candle acquisition budget expired") from e
                # A held tail gets one attempt before the ordinary reader owns
                # recovery. Its first miss has not exhausted transport retries.
                if retry_pending:
                    action = "retry_pending"
                elif exhausted:
                    self._defer_rest_failure(fetch_range)
                    action = "exhausted"
                else:
                    action = "retry"
                self._throttled_warning(
                    f"ccxt_fetch_ohlcv_failed:{symbol}:{tf_norm}:{err_type}:{action}",
                    "ccxt_fetch_ohlcv_failed",
                    symbol=symbol,
                    tf=tf_norm,
                    attempt=attempt + 1,
                    max_attempts=max_attempts,
                    elapsed_ms=elapsed_ms,
                    error_type=err_type,
                    action=action,
                )
                if retry_pending:
                    raise OhlcvFetchError(
                        f"Initial OHLCV request failed symbol={symbol} tf={tf_norm}"
                    ) from e
                sleep_s = max(backoff, global_backoff)
                # Bybit: be more persistent on transient network-ish errors.
                if is_bybit and (
                    raw_err_type
                    in {"RequestTimeout", "NetworkError", "ExchangeNotAvailable", "DDoSProtection"}
                    or any(
                        x in msg_l
                        for x in (
                            "timed out",
                            "timeout",
                            "etimedout",
                            "econnreset",
                            "502",
                            "503",
                            "504",
                        )
                    )
                ):
                    sleep_s = max(sleep_s, 2.0)
                if exhausted:
                    break
                try:
                    await self._sleep_interruptible(sleep_s, stage="ccxt_fetch_ohlcv_retry")
                except TimeoutError:
                    self._defer_rest_failure(fetch_range)
                    raise
                backoff = min(backoff * 2.0, backoff_cap)
        if last_exc is not None:
            raise OhlcvFetchError(
                "ccxt OHLCV fetch exhausted retries "
                f"exchange={self._ex_id} symbol={symbol} tf={tf_norm} "
                f"since_ts={int(since_ms)} limit={int(limit)} attempts={max_attempts}"
            ) from last_exc
        return []

    def _weex_ohlcv_request_plan(
        self,
        *,
        since_ms: int,
        end_exclusive_ms: int,
        timeframe: str,
    ) -> Tuple[int, Dict[str, Any]]:
        """Choose WEEX's recent or bounded historical kline endpoint.

        The recent endpoint ignores ``since`` and tail-anchors up to 1,000
        rows, including the currently forming candle. The historical endpoint
        returns at most 100 rows and tail-anchors over-wide ranges. Bound every
        historical request to one forward page, then use the cheaper recent
        endpoint only when the remaining range fits its finalized-candle tail.
        """
        period_ms = _tf_to_ms(timeframe)
        since = int(since_ms)
        end_exclusive = int(end_exclusive_ms)
        now = int(self._now_ms())
        current_bucket = (now // period_ms) * period_ms
        latest_finalized = current_bucket - period_ms
        recent_finalized_capacity = _WEEX_RECENT_OHLCV_LIMIT - 1
        recent_oldest = latest_finalized - period_ms * (
            recent_finalized_capacity - 1
        )

        if end_exclusive >= current_bucket and since >= recent_oldest:
            requested_rows = max(
                1, int(math.ceil((end_exclusive - since) / float(period_ms)))
            )
            # Include the current forming candle; completed-candle callers
            # discard it at end_exclusive.
            recent_limit = min(
                _WEEX_RECENT_OHLCV_LIMIT,
                max(1, requested_rows + 1),
            )
            return recent_limit, {}

        page_end = min(
            end_exclusive - 1,
            since + period_ms * (_WEEX_HISTORICAL_OHLCV_LIMIT - 1),
        )
        return _WEEX_HISTORICAL_OHLCV_LIMIT, {
            "historical": True,
            "until": int(page_end),
        }

    # ----- Array slicing helpers -----

    def peek_complete_minute_window(
        self, symbol: str, start_ts: int, end_ts: int
    ) -> Optional[np.ndarray]:
        """Copy an exact window of observed minutes from the in-memory cache."""
        cached = self._cache.get(symbol)
        if cached is None or not cached.size or cached[0]["ts"] > start_ts:
            return None
        if cached[-1]["ts"] < end_ts:
            return None
        rows = self._slice_ts_range(cached, start_ts, end_ts, assume_sorted=True)
        timestamps = rows["ts"]
        if (
            not timestamps.size
            or timestamps[0] != start_ts
            or timestamps[-1] != end_ts
            or np.any(np.diff(timestamps) != ONE_MIN_MS)
        ):
            return None
        synthetic = self._synthetic_timestamps.get(symbol, ())
        if synthetic and any(int(ts) in synthetic for ts in timestamps):
            return None
        return rows.copy()

    def _slice_ts_range(
        self, arr: np.ndarray, start_ts: int, end_ts: int, *, assume_sorted: bool = False
    ) -> np.ndarray:
        """Return arr sliced to [start_ts, end_ts] inclusive by 'ts'.

        Assumes arr is structured dtype CANDLE_DTYPE.

        Parameters
        ----------
        assume_sorted : bool
            If True, skip the sort (caller guarantees arr is already sorted by ts).
            Use this when arr comes from get_candles/standardize_gaps which already sorts.
        """
        if arr.size == 0:
            return arr
        arr = _ensure_dtype(arr)
        if not assume_sorted:
            # Only sort if needed - check if already sorted to skip O(n log n) sort
            ts_arr = arr["ts"]
            if ts_arr.size > 1 and not np.all(ts_arr[:-1] <= ts_arr[1:]):
                arr = np.sort(arr, order="ts")
        ts_arr = _ts_index(arr)
        i0 = int(np.searchsorted(ts_arr, start_ts, side="left"))
        i1 = int(np.searchsorted(ts_arr, end_ts, side="right"))
        return arr[i0:i1]

    def set_ohlc_repair_observer(
        self, observer: Optional[Callable[[Dict[str, Any]], None]]
    ) -> None:
        self._ohlc_repair_observer = observer

    def _log_ohlc_envelope_repaired(
        self,
        count: int,
        max_rel_diff: float,
        *,
        symbol: Optional[str] = None,
        source: str = "rest",
    ) -> None:
        if count <= 0:
            return
        src = str(source or "rest")
        bucket = self._ohlc_repair_state.setdefault(
            src,
            {
                "count": 0,
                "max_rel_diff": 0.0,
                "samples": set(),
                "last_log": None,
            },
        )
        bucket["count"] += int(count)
        if max_rel_diff > bucket["max_rel_diff"]:
            bucket["max_rel_diff"] = float(max_rel_diff)
        if symbol and len(bucket["samples"]) < 3:
            bucket["samples"].add(str(symbol))
        now = time.monotonic()
        last = bucket["last_log"]
        if (
            last is not None
            and now - last < _OHLC_ENVELOPE_REPAIR_LOG_INTERVAL_SECONDS
        ):
            return
        samples = sorted(bucket["samples"])
        payload = {
            "source": src,
            "count": int(bucket["count"]),
            "max_rel_diff": float(bucket["max_rel_diff"]),
            "sample_symbols": samples,
        }
        observer = self._ohlc_repair_observer
        if callable(observer):
            try:
                observer(payload)
            except Exception:
                pass
        else:
            logging.debug(
                "[candle] ohlc envelope repaired | source=%s count=%d max_rel_diff=%.4f%% sample=%s",
                payload["source"],
                payload["count"],
                payload["max_rel_diff"] * 100.0,
                ",".join(samples) or "-",
            )
        bucket["count"] = 0
        bucket["max_rel_diff"] = 0.0
        bucket["samples"].clear()
        bucket["last_log"] = now

    def _normalize_ccxt_ohlcv(
        self,
        rows: list,
        period_ms: int = ONE_MIN_MS,
        *,
        symbol: Optional[str] = None,
        source: str = "rest",
    ) -> np.ndarray:
        """Validate unified OHLCV rows on the requested grid and in storage dtype."""
        if rows is None or len(rows) == 0:
            return np.empty((0,), dtype=CANDLE_DTYPE)
        out = []
        repaired_flags: list[tuple[bool, float]] = []
        for row in rows:
            if not isinstance(row, (list, tuple, np.ndarray)):
                continue
            try:
                raw_ts = row[0]
                ts = int(raw_ts)
                if ts < 0 or ts > _MAX_CANDLE_TIMESTAMP or ts % period_ms:
                    continue
                if not isinstance(raw_ts, (str, bytes)) and raw_ts != ts:
                    continue
                o, h, l, c, bv = map(float, row[1:6])
                sanitized = sanitize_ohlc_envelope(o, h, l, c, bv)
                if sanitized is None:
                    continue
                o, h, l, c, bv, repaired, rel_diff = sanitized
                bv = normalize_ccxt_volume_to_base(self._ex_id or "", c, bv)
                out.append((ts, o, h, l, c, bv))
                repaired_flags.append((repaired, rel_diff))
            except (IndexError, TypeError, ValueError, OverflowError):
                continue
        with np.errstate(over="ignore", invalid="ignore"):
            arr = np.array(out, dtype=CANDLE_DTYPE)
        valid = (arr["l"] > 0.0) & (arr["bv"] >= 0.0)
        for field in ("o", "h", "l", "c", "bv"):
            valid &= np.isfinite(arr[field])
        repaired_count = 0
        max_rel_diff = 0.0
        for is_valid, (repaired, rel_diff) in zip(valid.tolist(), repaired_flags):
            if is_valid and repaired:
                repaired_count += 1
                if rel_diff > max_rel_diff:
                    max_rel_diff = rel_diff
        if repaired_count > 0:
            self._log_ohlc_envelope_repaired(
                repaired_count, max_rel_diff, symbol=symbol, source=source
            )
        arr = arr[valid]
        arr = arr[np.argsort(arr["ts"], kind="stable")]
        # Later valid duplicates carry forward corrections.
        keep = np.ones(arr.size, dtype=bool)
        keep[:-1] = arr["ts"][:-1] != arr["ts"][1:]
        return arr[keep]

    def get_last_live_ws_ohlcv_ts(self, symbol: str) -> int:
        """Return the newest finalized WS candle persisted for this symbol."""
        return self._index_timestamp(self._ensure_symbol_index(symbol, tf="1m"), "last_ws_final_ts")

    def get_last_live_ws_persist_ms(self, symbol: str) -> int:
        """Return when a finalized WS candle was most recently persisted."""
        return self._index_timestamp(self._ensure_symbol_index(symbol, tf="1m"), "last_ws_persist_ms")

    def clear_live_ws_ohlcv_state(self, symbol: str) -> None:
        """Discard volatile CCXT-cache provenance without deleting candles."""
        self._live_ws_ohlcv_observations.pop(symbol, None)

    async def ingest_live_ws_ohlcv(
        self,
        symbol: str,
        rows: list,
        *,
        now_ms: Optional[int] = None,
    ) -> int:
        """Persist proven-final public WS rows through the canonical 1m path.

        CCXT Pro may repeat its whole sliding OHLCV cache on each update. The
        first non-empty snapshot of each watcher session only primes provenance.
        After that, a changed row may correct an already canonical timestamp.
        A new canonical timestamp additionally requires a fresh successor
        proving a trusted preceding bucket closed. The current minute,
        malformed rows, silence, and reconnect gaps never synthesize candles.
        An existing disk/index basis is required before WS may extend history.
        """
        now = int(self._now_ms() if now_ms is None else now_ms)
        latest_finalized = _floor_minute(now) - ONE_MIN_MS
        if latest_finalized < 0:
            return 0
        arr = self._normalize_ccxt_ohlcv(rows, symbol=symbol, source="ws")
        if arr.size == 0:
            return 0

        cutoff = int(
            latest_finalized - _LIVE_WS_OBSERVATION_RETENTION_MS + ONE_MIN_MS
        )
        arr = arr[arr["ts"].astype(np.int64) >= cutoff]
        if arr.size == 0:
            return 0

        session_primed = symbol in self._live_ws_ohlcv_observations
        previous = self._live_ws_ohlcv_observations.get(symbol, {})
        current: Dict[int, Tuple[Tuple[float, ...], bool]] = {}
        changed_or_new: set[int] = set()
        rows_by_ts: Dict[int, np.void] = {}
        for row in arr:
            ts = int(row["ts"])
            values = tuple(float(value) for value in row.tolist())
            rows_by_ts[ts] = row
            prior = previous.get(ts)
            if prior is None or prior[0] != values:
                changed_or_new.add(ts)
            # A row first seen while its bucket is still open may later be
            # sealed by a fresh successor. Processing time cannot prove a
            # boundary crossing because a pre-boundary payload may resume from
            # the event loop only after the bucket closes. Past rows in the
            # first snapshot of a watcher session are untrusted replay-cache
            # contents until that row itself changes.
            successor_eligible = (
                now < ts + ONE_MIN_MS
                if not session_primed
                else bool(
                    prior is None
                    or prior[0] != values
                    or prior[1]
                )
            )
            current[ts] = (values, successor_eligible)
        # The first non-empty snapshot of every watcher session establishes
        # provenance only. It may be a replay of a partial pre-disconnect row,
        # so reconnect recovery remains REST-owned.
        if not session_primed:
            self._live_ws_ohlcv_observations[symbol] = current
            return 0
        # In CCXT ``newUpdates`` mode the fresh successor may be returned
        # alone. Reuse the immediately preceding observation only within the
        # same uninterrupted watcher session so that successor provenance can
        # seal it without inventing or remotely refetching the row.
        successor_proven_predecessors: set[int] = set()
        for successor_ts in changed_or_new:
            predecessor_ts = int(successor_ts - ONE_MIN_MS)
            prior_predecessor = previous.get(predecessor_ts)
            if prior_predecessor is None or not bool(prior_predecessor[1]):
                continue
            successor_proven_predecessors.add(predecessor_ts)
            if predecessor_ts not in rows_by_ts:
                predecessor = np.array(
                    [prior_predecessor[0]],
                    dtype=CANDLE_DTYPE,
                )
                rows_by_ts[predecessor_ts] = predecessor[0]
        candidate_rows = []
        for ts, row in rows_by_ts.items():
            if ts > latest_finalized:
                continue
            if (
                ts in changed_or_new
                or ts in successor_proven_predecessors
            ):
                candidate_rows.append(tuple(row.tolist()))
        if not candidate_rows:
            self._live_ws_ohlcv_observations[symbol] = current
            return 0
        # A first-ever WS snapshot must not become a restart-sensitive trading
        # basis. REST or previously persisted canonical data must exist first.
        if int(self.get_last_final_ts(symbol) or 0) <= 0:
            self._live_ws_ohlcv_observations[symbol] = current
            return 0
        candidates = np.array(candidate_rows, dtype=CANDLE_DTYPE)

        async with self._acquire_fetch_lock(symbol, "1m"):
            disk = self._load_from_disk(
                symbol,
                int(candidates[0]["ts"]),
                int(candidates[-1]["ts"]),
                timeframe="1m",
                strict=True,
            )
            cached = self._slice_ts_range(
                self._ensure_symbol_cache(symbol),
                int(candidates[0]["ts"]),
                int(candidates[-1]["ts"]),
            )
            # Missing shards contribute no canonical timestamps. Strict reads
            # above distinguish this from unavailable or corrupt history.
            canonical = cached if disk is None else self._merge_overwrite(disk, cached)
            # Probe only the candidate timestamps in the sorted canonical rows.
            # A right-edge search preserves the last row if a timestamp repeats.
            candidate_ts = candidates["ts"]
            canonical_ts = canonical["ts"]
            indices = np.searchsorted(canonical_ts, candidate_ts, side="right") - 1
            existing = indices >= 0
            existing[existing] = canonical_ts[indices[existing]] == candidate_ts[existing]
            changed = np.zeros(len(candidates), dtype=bool)
            changed[existing] = canonical[indices[existing]] != candidates[existing]
            # An absent row can extend canonical history only with independent
            # successor proof from this uninterrupted watcher session.
            changed[~existing] = [
                ts in successor_proven_predecessors for ts in candidate_ts[~existing]
            ]
            persisted = candidates[changed]
            if not persisted.size:
                self._live_ws_ohlcv_observations[symbol] = current
                return 0
            self._persist_batch(
                symbol,
                persisted,
                timeframe="1m",
                merge_cache=True,
                source="ws",
            )
        # Commit the new provenance frame only after any required persistence
        # succeeds. A failed write remains retryable on the next WS update.
        self._live_ws_ohlcv_observations[symbol] = current
        return int(persisted.shape[0])

    def _rejected_ccxt_ohlcv_timestamps(
        self,
        rows: list,
        normalized: np.ndarray,
        period_ms: int = ONE_MIN_MS,
    ) -> set[int]:
        """Return parseable payload timestamps discarded during normalization.

        A timestamp present in any accepted duplicate is not rejected. Callers
        use the remaining timestamps as unavailable buckets rather than treating
        invalid exchange data as an omitted no-trade interval.
        """
        accepted = (
            {int(ts) for ts in normalized["ts"]}
            if isinstance(normalized, np.ndarray) and normalized.size
            else set()
        )
        present = set()
        for row in rows:
            if not isinstance(row, (list, tuple, np.ndarray)):
                continue
            try:
                ts = int(row[0])
                # Attribute a malformed timestamp conservatively to its bucket
                # for rejecting gap proof only. It never becomes an accepted row.
                if 0 <= ts <= _MAX_CANDLE_TIMESTAMP:
                    present.add((ts // period_ms) * period_ms)
            except (IndexError, TypeError, ValueError, OverflowError):
                continue
        return present - accepted

    def _ccxt_ohlcv_has_unidentifiable_rejected_row(self, rows: list) -> bool:
        """Return whether a raw row cannot be attributed to a candle bucket."""
        for row in rows:
            if not isinstance(row, (list, tuple, np.ndarray)):
                return True
            try:
                if not 0 <= int(row[0]) <= _MAX_CANDLE_TIMESTAMP:
                    return True
            except (IndexError, TypeError, ValueError, OverflowError):
                return True
        return False

    def _revoke_kucoin_minute_gap_proof(
        self, symbol: str, rejected_ranges: list[tuple[int, int]],
    ) -> None:
        if not rejected_ranges:
            return
        gaps = self._get_known_gaps_enhanced(symbol)
        retained = []
        changed = False
        for gap in gaps:
            if gap["reason"] != GAP_REASON_NO_TRADES:
                retained.append(gap)
                continue
            start_ts, end_ts = int(gap["start_ts"]), int(gap["end_ts"])
            for lo, hi in sorted(rejected_ranges):
                if hi < start_ts or lo > end_ts:
                    continue
                changed = True
                if start_ts < lo:
                    retained.append({**gap, "start_ts": start_ts, "end_ts": lo - ONE_MIN_MS})
                start_ts = hi + ONE_MIN_MS
            if start_ts <= end_ts:
                retained.append({**gap, "start_ts": start_ts})
        if changed:
            self._save_known_gaps_enhanced(symbol, retained)
            self._projected_open_tail_ema_cache.pop(symbol, None)
            self._invalidate_ema_cache(symbol, timeframe="1m")

    def _kucoin_verification_bounds(
        self, symbol: str, rows: np.ndarray, start: int, end: int,
        gaps: _KnownGapIndex, *, now_ms: int,
    ) -> Optional[Tuple[int, int]]:
        """A sorted missing run needs two observed neighbours in one proof page."""
        if not self._record_payload_gaps_as_known:
            return None
        left, right = start - ONE_MIN_MS, end + ONE_MIN_MS
        if self._kucoin_contextual_gap_request(left, right) is None:
            return None
        provisional = self._synthetic_timestamps.get(symbol, ())
        if left in provisional or right in provisional:
            return None
        pos = np.searchsorted(rows["ts"], right)
        if pos == rows.size or rows["ts"][pos] != right:
            return None
        # Health and ordinary reads clip at the requested window. Repair
        # loads one extra neighbour. Require the exact same real seed here.
        if pos == 0:
            if left < 0 or not self._cached_minute(symbol, left).size:
                return None
        elif rows["ts"][pos - 1] != left:
            return None
        if not self._kucoin_contextual_verification_due(
            gaps.overlapping(start, end), start, end, now_ms=now_ms
        ):
            return None
        return left, right

    def _kucoin_contextual_gap_request(
        self, left_ts: int, right_ts: int
    ) -> Optional[Tuple[int, int]]:
        """Plan a single proof page only when both real bounds fit."""
        request_since = int(left_ts)
        if (
            self._ccxt_since_exclusive
            and self._ccxt_page_overlap_candles > 0
            and left_ts > 0
        ):
            request_since = max(
                0, left_ts - ONE_MIN_MS * int(self._ccxt_page_overlap_candles)
            )
        requested_buckets = max(2, (right_ts - request_since) // ONE_MIN_MS + 1)
        if requested_buckets > int(self._ccxt_limit_default):
            return None
        return request_since, requested_buckets

    async def _fetch_kucoin_contextual_gap_page(
        self,
        symbol: str,
        *,
        left_boundary_ts: int,
        right_boundary_ts: int,
        gap_start_ts: int,
        gap_end_ts: int,
        retry: bool = True,
    ) -> Tuple[np.ndarray, bool]:
        """Fetch one raw KuCoin page and verify an omission between real bounds.

        The proof deliberately bypasses generic pagination's immediate
        intra-page gap recording. Only one successful raw response containing
        both selected boundary candles and no accepted or rejected row inside
        the unresolved interval may certify that interval as no-trade
        continuity.
        """
        left_ts = int(left_boundary_ts)
        right_ts = int(right_boundary_ts)
        gap_start = int(gap_start_ts)
        gap_end = int(gap_end_ts)
        request = self._kucoin_contextual_gap_request(left_ts, right_ts)
        if request is None:
            return np.empty((0,), dtype=CANDLE_DTYPE), False
        request_since, requested_buckets = request
        page = await self._ccxt_fetch_ohlcv_once(
            symbol,
            request_since,
            requested_buckets,
            end_exclusive_ms=right_ts + ONE_MIN_MS,
            tf="1m",
            **({"retry": False} if not retry else {}),
        )
        normalized = self._normalize_ccxt_ohlcv(page, symbol=symbol)
        if normalized.size:
            normalized = normalized[
                (normalized["ts"] >= left_ts)
                & (normalized["ts"] <= right_ts)
            ]
        accepted_timestamps = (
            {int(ts) for ts in normalized["ts"]}
            if normalized.size
            else set()
        )
        rejected_timestamps = self._rejected_ccxt_ohlcv_timestamps(page, normalized)
        unidentifiable = self._ccxt_ohlcv_has_unidentifiable_rejected_row(page)
        rejected_ranges = [
            (ts, ts) for ts in rejected_timestamps if gap_start <= ts <= gap_end
        ]
        if unidentifiable:
            rejected_ranges.append((gap_start, gap_end))
        self._revoke_kucoin_minute_gap_proof(symbol, rejected_ranges)
        proof = bool(
            left_ts in accepted_timestamps
            and right_ts in accepted_timestamps
            and not rejected_ranges
            and not any(
                gap_start <= int(ts) <= gap_end
                for ts in accepted_timestamps
            )
        )
        return normalized, proof

    def _evict_rejected_native_sparse_synthetics(
        self,
        symbol: str,
        *,
        timeframe: str,
        rejected_timestamps: Optional[set[int]] = None,
        rejected_ranges: Optional[list[tuple[int, int]]] = None,
    ) -> set[int]:
        """Remove persisted KuCoin sparse placeholders contradicted by invalid real rows.

        KuCoin omits native kline buckets that have no ticks. Passivbot's
        internally bounded placeholders are therefore identifiable on disk as
        flat zero-volume rows. A later payload row at that timestamp proves the
        bucket was not an omitted no-trade interval; if that row is invalid, the
        cached placeholder must become unavailable rather than survive the
        merge.
        """
        rejected_timestamps = {
            int(ts) for ts in (rejected_timestamps or set())
        }
        rejected_ranges = [
            (int(start_ts), int(end_ts))
            for start_ts, end_ts in (rejected_ranges or [])
            if int(end_ts) >= int(start_ts)
        ]
        if not rejected_timestamps and not rejected_ranges:
            return set()
        tf_norm = self._normalize_timeframe_arg(timeframe, None)
        if tf_norm == "1m":
            return set()
        shard_paths = self._iter_shard_paths(symbol, tf=tf_norm)
        exact_ts_arr = (
            np.fromiter(rejected_timestamps, dtype=np.int64)
            if rejected_timestamps
            else np.empty((0,), dtype=np.int64)
        )
        removed: set[int] = set()
        for day_key, path in shard_paths.items():
            if not path or not os.path.exists(path):
                continue
            day_start, day_end = self._date_range_of_key(day_key)
            if (
                not any(day_start <= ts <= day_end for ts in rejected_timestamps)
                and not any(
                    start_ts <= day_end and end_ts >= day_start
                    for start_ts, end_ts in rejected_ranges
                )
            ):
                continue
            shard = self._load_shard(path)
            if shard.size == 0:
                continue
            shard_ts = shard["ts"].astype(np.int64, copy=False)
            candidate = np.isin(shard_ts, exact_ts_arr)
            for start_ts, end_ts in rejected_ranges:
                candidate |= (shard_ts >= start_ts) & (shard_ts <= end_ts)
            flat_zero = (
                (shard["bv"] == 0.0)
                & (shard["o"] == shard["h"])
                & (shard["o"] == shard["l"])
                & (shard["o"] == shard["c"])
            )
            remove_mask = candidate & flat_zero
            if not bool(np.any(remove_mask)):
                continue
            removed.update(int(ts) for ts in shard["ts"][remove_mask])
            kept = shard[~remove_mask]
            if kept.size:
                self._save_shard(symbol, day_key, kept, tf=tf_norm)
            else:
                os.remove(path)
                idx = self._ensure_symbol_index(symbol, tf=tf_norm)
                idx.setdefault("shards", {}).pop(day_key, None)
                self._index[f"{symbol}::{tf_norm}"] = idx
                self.__dict__.setdefault("_pending_dirty_kind", {})[f"{symbol}::{tf_norm}"] = "rewrite"
                self._save_index(symbol, tf=tf_norm)
                self._invalidate_shard_paths_cache(symbol, tf=tf_norm)
        if removed:
            idx = self._ensure_symbol_index(symbol, tf=tf_norm)
            self._recompute_shard_derived_meta(idx)
            self._index[f"{symbol}::{tf_norm}"] = idx
            self._save_index(symbol, tf=tf_norm)
            self._invalidate_ema_cache(symbol, timeframe=tf_norm)
            self._invalidate_tf_range_cache(
                symbol,
                timeframe=tf_norm,
                start_ts=min(removed),
                end_ts=max(removed),
            )
        return removed

    def _synthesize_verified_sparse_payload_gaps(
        self,
        arr: np.ndarray,
        *,
        period_ms: int,
        start_ts: int,
        end_exclusive_ts: int,
        rejected_timestamps: Optional[set[int]] = None,
        has_unidentifiable_rejected_row: bool = False,
    ) -> np.ndarray:
        """Fill KuCoin higher-timeframe no-tick buckets bounded in one payload.

        KuCoin documents that it omits kline buckets with no ticks.  Two real
        adjacent rows in the same successful response prove that an internal
        timestamp absent from that response is a no-trade interval. Timestamps
        present in rejected rows remain unavailable. Leading, trailing, and
        between-page gaps remain unproven and are deliberately not filled.

        The established 1m path records verified gaps and standardizes them
        later, so this helper is limited to native higher timeframes.
        """
        if (
            not self._record_payload_gaps_as_known
            or int(period_ms) <= ONE_MIN_MS
            or not isinstance(arr, np.ndarray)
            or arr.size < 2
            or has_unidentifiable_rejected_row
        ):
            return arr
        period_ms = int(period_ms)
        first_requested_bucket = (
            (int(start_ts) + period_ms - 1) // period_ms
        ) * period_ms
        requested_end_exclusive = int(end_exclusive_ts)
        arr = np.sort(_ensure_dtype(arr), order="ts")
        rows = []
        changed = False
        for idx in range(arr.shape[0] - 1):
            current = arr[idx]
            following = arr[idx + 1]
            rows.append(tuple(current.tolist()))
            current_ts = int(current["ts"])
            following_ts = int(following["ts"])
            if following_ts <= current_ts + int(period_ms):
                continue
            missing_span_ms = following_ts - current_ts - period_ms
            tolerance_ms = int(self.gap_tolerance_ohlcvs_minutes * ONE_MIN_MS)
            if tolerance_ms <= 0 or missing_span_ms > tolerance_ms:
                continue
            previous_close = float(current["c"])
            synthesis_end = min(following_ts, requested_end_exclusive)
            if rejected_timestamps:
                barriers = [
                    int(ts)
                    for ts in rejected_timestamps
                    if current_ts < int(ts) < following_ts
                ]
                if barriers:
                    synthesis_end = min(synthesis_end, min(barriers))
            for ts in range(
                max(current_ts + period_ms, first_requested_bucket),
                synthesis_end,
                period_ms,
            ):
                rows.append(
                    (
                        int(ts),
                        previous_close,
                        previous_close,
                        previous_close,
                        previous_close,
                        0.0,
                    )
                )
                changed = True
        rows.append(tuple(arr[-1].tolist()))
        if not changed:
            return arr
        return np.array(rows, dtype=CANDLE_DTYPE)

    def _urgent_minute_symbol(self, symbol: str) -> bool:
        provider = self._urgent_1m_symbols_provider
        return provider is not None and symbol in provider()

    def _begin_minute_poll(
        self, symbol: str, start: int, end_exclusive: int, *, ordinary: bool, charged: list[tuple[int, int]],
    ) -> Optional[_CandlePoll]:
        """Under the fetch lock, return None only for a fully checked live range."""
        now = self._now_ms()
        live = end_exclusive == _floor_minute(now)
        ordinary = (
            ordinary and live and hasattr(self.exchange, "fetch_ohlcv")
            and not self._urgent_minute_symbol(symbol)
        )
        if live:
            previous = self._empty_minute_polls.get(symbol)
            if ordinary and previous is not None:
                lo, end, at = previous
                if lo <= start and end == end_exclusive and 0 <= now - at < _EMPTY_MINUTE_POLL_MS:
                    return None
            self._empty_minute_polls.pop(symbol, None)
        return _CandlePoll(start, end_exclusive, ordinary, charged=charged)

    def _finish_minute_poll(self, symbol: str, poll: _CandlePoll) -> None:
        if poll.empty_at_ms is not None and poll.end_exclusive == _floor_minute(poll.empty_at_ms):
            self._empty_minute_polls[symbol] = (poll.start, poll.end_exclusive, poll.empty_at_ms)

    def _stamp_minute_poll(
        self, symbol: str, poll: _CandlePoll, fetched: np.ndarray, existing: np.ndarray,
        *, repair_start: Optional[int] = None,
    ) -> None:
        """Charge due gaps within the attempted pages, even on a rejected response."""
        through = poll.end_exclusive - ONE_MIN_MS
        if through < poll.start:
            return
        due = self._due_unverified_gap_ranges(symbol, poll.start, through)
        if repair_start is not None:
            # Only real candles can bound a new long-window gap on refresh.
            synthetic = self._synthetic_timestamps.get(symbol, ())
            bounds = []
            for part in (existing, fetched):
                for timestamps in (part["ts"], part["ts"][::-1]):
                    bound = next((int(t) for t in timestamps if t not in synthetic), None)
                    if bound is not None:
                        bounds.append(bound)
            if bounds:
                lo = max(repair_start, poll.start, min(bounds) + ONE_MIN_MS)
                hi = min(through, max(bounds) - ONE_MIN_MS)
                if lo <= hi:
                    due = self._subtract_spans(due, [(lo, hi)]) + [(lo, hi)]
        self._stamp_unresolved_gap_attempts(
            symbol, due, fetched, query_rows=existing, charged=poll.charged, poll=poll,
        )

    async def _fetch_minute_range(
        self, symbol: str, poll: _CandlePoll, on_batch: Callable[[np.ndarray], None],
        *, strict: bool, single_page: bool = False,
    ) -> np.ndarray:
        try:
            return await self._fetch_ohlcv_paginated(
                symbol, poll.start, poll.end_exclusive, on_batch=on_batch,
                raise_on_partial_empty_page=strict, poll=poll,
                **({"single_page": True, "retry_single_page": True} if single_page else {}),
            )
        except TypeError as exc:
            if exc.__traceback__.tb_next is not None or "unexpected keyword argument" not in str(exc):
                raise
            return await self._fetch_ohlcv_paginated(symbol, poll.start, poll.end_exclusive)

    async def _fetch_ohlcv_paginated(
        self,
        symbol: str,
        since_ms: int,
        end_exclusive_ms: int,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        on_batch: Optional[Callable[[np.ndarray], None]] = None,
        raise_on_partial_empty_page: bool = False,
        single_page: bool = False,
        retry_single_page: bool = False,
        retry_pending: bool = False,
        seed_cold_okx_hourly_tail: bool = False,
        poll: Optional[_CandlePoll] = None,
    ) -> np.ndarray:
        """Fetch OHLCV from `since_ms` up to but excluding `end_exclusive_ms`.

        Uses ccxt pagination via since+limit. Returns CANDLE_DTYPE array.
        Single-page budget turns normally make one attempt. Historical repair
        controls pagination itself but keeps normal transport retries.
        A poll records the checked prefix and gaps already charged by
        pagination. The caller must not infer either from the clipped rows.
        """
        if self.exchange is None:
            return np.empty((0,), dtype=CANDLE_DTYPE)
        self._raise_if_shutdown_requested("fetch_ohlcv_paginated")
        since_start = int(since_ms)
        since = int(since_ms)
        end_excl = int(end_exclusive_ms)
        limit = self._ccxt_limit_default
        tf_norm = self._normalize_timeframe_arg(timeframe, tf, default=self._ccxt_timeframe)
        # Derive pagination step from timeframe
        period_ms = _tf_to_ms(tf_norm)
        # Some exchanges treat `since` as exclusive. Back up by overlap to avoid missing the first candle.
        if self._ccxt_since_exclusive and self._ccxt_page_overlap_candles > 0 and since > 0:
            overlap_ms = period_ms * int(self._ccxt_page_overlap_candles)
            since = max(0, since - overlap_ms)
        all_rows = []
        pages = 0
        prev_last_ts: Optional[int] = None
        verified_sparse_synthetic_count = 0
        verified_sparse_synthetic_pages = 0
        total_span = max(1, end_excl - since_start)

        def _partial_rows() -> np.ndarray:
            if not all_rows:
                return np.empty((0,), dtype=CANDLE_DTYPE)
            if len(all_rows) == 1:
                return all_rows[0].copy()
            return self._merge_overwrite(all_rows[0], np.concatenate(all_rows[1:]))

        def _raise_terminal_empty_page(message: str) -> None:
            raise OhlcvTerminalEmptyPage(
                (
                    f"{message} | exchange={self._ex_id} symbol={symbol} "
                    f"tf={tf_norm} since={since} end_exclusive={end_excl} pages={pages}"
                ),
                partial_rows=_partial_rows(),
                terminal_start_ts=since,
                requested_end_ts=end_excl,
                pages=pages,
            )

        def _requested_end_is_covered() -> bool:
            if not all_rows:
                return False
            return max(int(rows[-1]["ts"]) for rows in all_rows if rows.size) >= (
                end_excl - period_ms
            )

        # Rejected rows invalidate reuse, but they still belong to this read.
        charged = poll.charged if poll is not None else []
        prefix_poll = poll

        def charge_attempt(start, end, reason):
            spans = poll.attempted_parts(start, end) if poll else [(start, end)]
            for lo, hi in spans:
                self._charge_gap_once(symbol, lo, hi, reason, charged)

        while since < end_excl:
            self._raise_if_shutdown_requested("fetch_ohlcv_paginated")
            self._remote_fetch_time_remaining()
            # Bitget auto-probe: try a larger limit once to see if the API supports it.
            probe_limit = None
            if (
                not single_page
                and not self._ccxt_limit_probe_done
                and isinstance(self._ex_id, str)
                and "bitget" in self._ex_id.lower()
                and tf_norm == "1m"
            ):
                probe_limit = 1000
            use_limit = probe_limit or limit
            page = await self._ccxt_fetch_ohlcv_once(
                symbol, since, use_limit, end_exclusive_ms=end_excl, tf=tf_norm,
                **({"retry": False} if single_page and not retry_single_page else {}),
                **({"retry_pending": True} if retry_pending else {}),
            )
            if poll is not None:
                # A quiet first page says nothing about minutes beyond its limit.
                page_limit = min(use_limit, self._ccxt_limit_default)
                if "weex" in str(self._ex_id).lower():
                    page_limit, _ = self._weex_ohlcv_request_plan(
                        since_ms=since, end_exclusive_ms=end_excl, timeframe=tf_norm
                    )
                page_end = min(end_excl, since + page_limit * period_ms)
                poll.record_page(since, page_end, period_ms)
                if len(poll.attempted_ranges) > 1:
                    prefix_poll = None
            if prefix_poll is not None:
                if not prefix_poll.rejected:
                    prefix_poll.checked_until = page_end
                if not page and page_end == end_excl and prefix_poll.ordinary:
                    prefix_poll.empty_at_ms = self._now_ms()
            tail_probe = False
            if (
                not page and seed_cold_okx_hourly_tail and not single_page and pages == 0
            ):
                # CCXT caps OKX trade candles at 300 per page and bounds the
                # request from since. A cold window can start before listing.
                tail_limit = min(300, use_limit)
                tail_since = end_excl - tail_limit * period_ms
                if tail_since > since:
                    since = tail_since
                    tail_probe = True
                    # The OKX tail is disjoint from the initial empty page.
                    # Retain only the first page as contiguous retry evidence.
                    prefix_poll = None
                    page = await self._ccxt_fetch_ohlcv_once(
                        symbol, since, tail_limit, end_exclusive_ms=end_excl,
                        tf=tf_norm, retry=False,
                    )
                    if poll is not None:
                        poll.record_page(tail_since, end_excl, period_ms)
            if not page:
                if (
                    raise_on_partial_empty_page
                    and pages > 0
                    and not _requested_end_is_covered()
                ):
                    _raise_terminal_empty_page(
                        "ccxt OHLCV pagination returned an empty page before reaching "
                        "the requested end"
                    )
                break
            arr = self._normalize_ccxt_ohlcv(page, period_ms, symbol=symbol)
            if prefix_poll is not None:
                # Normalization drops rejected rows and duplicates. Neither an
                # empty normalized array nor a later empty page can clear this.
                if (
                    arr.size != len(page) or int(arr[-1]["ts"]) < since
                    or int(arr[-1]["ts"]) > _floor_minute(self._now_ms())
                ):
                    prefix_poll.ordinary = False
                    prefix_poll.rejected = True
                    prefix_poll.checked_until = None
                    prefix_poll.empty_at_ms = None
                elif not prefix_poll.rejected:
                    raw_last = int(arr[-1]["ts"])
                    prefix_poll.checked_until = min(page_end, raw_last + period_ms)
                    if raw_last > page_end:
                        prefix_poll.ordinary = False
                    if raw_last == end_excl and arr.size == 1 and prefix_poll.ordinary:
                        prefix_poll.empty_at_ms = self._now_ms()
            rejected_payload_timestamps = (
                self._rejected_ccxt_ohlcv_timestamps(page, arr, period_ms)
                if self._record_payload_gaps_as_known
                else set()
            )
            has_unidentifiable_rejected_row = bool(
                self._record_payload_gaps_as_known
                and self._ccxt_ohlcv_has_unidentifiable_rejected_row(page)
            )
            rejected_ranges = []
            if has_unidentifiable_rejected_row:
                if arr.size >= 2:
                    accepted_ts = np.sort(arr["ts"].astype(np.int64, copy=False))
                    bounded_start = max(
                        int(since_start), int(accepted_ts[0]) + period_ms
                    )
                    bounded_end = min(
                        int(end_excl) - period_ms,
                        int(accepted_ts[-1]) - period_ms,
                    )
                else:
                    # With fewer than two accepted timestamps, the malformed row
                    # cannot be bounded inside the payload. Treat the remaining
                    # requested range as unavailable rather than allowing a
                    # previously persisted placeholder to prove continuity.
                    bounded_start = max(int(since_start), int(since))
                    bounded_end = int(end_excl) - period_ms
                if bounded_end >= bounded_start:
                    rejected_ranges.append((bounded_start, bounded_end))
            if rejected_payload_timestamps or rejected_ranges:
                if tf_norm == "1m":
                    self._revoke_kucoin_minute_gap_proof(
                        symbol, rejected_ranges + [(ts, ts) for ts in rejected_payload_timestamps]
                    )
                else:
                    self._evict_rejected_native_sparse_synthetics(
                        symbol,
                        timeframe=tf_norm,
                        rejected_timestamps=rejected_payload_timestamps,
                        rejected_ranges=rejected_ranges,
                    )
            if arr.size == 0:
                if (
                    raise_on_partial_empty_page
                    and pages > 0
                    and not _requested_end_is_covered()
                ):
                    _raise_terminal_empty_page(
                        "ccxt OHLCV pagination returned an empty normalized page before "
                        "reaching the requested end"
                    )
                break
            raw_arr_size = int(arr.size)
            arr = self._synthesize_verified_sparse_payload_gaps(
                arr,
                period_ms=period_ms,
                start_ts=since_start,
                end_exclusive_ts=end_excl,
                rejected_timestamps=rejected_payload_timestamps,
                has_unidentifiable_rejected_row=has_unidentifiable_rejected_row,
            )
            if int(arr.size) > raw_arr_size:
                verified_sparse_synthetic_count += int(arr.size) - raw_arr_size
                verified_sparse_synthetic_pages += 1
            if probe_limit is not None and not self._ccxt_limit_probe_done:
                # If Bitget returns >200 rows, we can safely use 1000 going forward.
                if arr.shape[0] > 200:
                    self._ccxt_limit_default = 1000
                    limit = 1000
                    self._log(
                        "debug",
                        "bitget_ohlcv_limit_probe",
                        symbol=symbol,
                        tf=tf_norm,
                        supported_limit=1000,
                        rows=int(arr.shape[0]),
                    )
                else:
                    self._ccxt_limit_default = 200
                    limit = 200
                    self._log(
                        "debug",
                        "bitget_ohlcv_limit_probe",
                        symbol=symbol,
                        tf=tf_norm,
                        supported_limit=200,
                        rows=int(arr.shape[0]),
                    )
                self._ccxt_limit_probe_done = True
            # Exclude any candles >= end_exclusive
            arr = arr[arr["ts"] < end_excl]
            if arr.size == 0:
                if (
                    raise_on_partial_empty_page
                    and pages > 0
                    and not _requested_end_is_covered()
                ):
                    _raise_terminal_empty_page(
                        "ccxt OHLCV pagination returned only out-of-range candles before "
                        "reaching the requested end"
                    )
                break
            # Cursor overlap is intentional on sparse venues, but advancing the
            # request cursor is not evidence of new data. Still persist a stalled
            # response below: it may correct already admitted candle values.
            response_last_ts = int(arr[-1]["ts"])
            response_stalled = prev_last_ts is not None and response_last_ts <= prev_last_ts
            # Diagnostics: page ts range and step
            try:
                first_ts = int(arr[0]["ts"])  # type: ignore[index]
                last_ts = int(arr[-1]["ts"])  # type: ignore[index]
                if arr.shape[0] > 1:
                    diffs = np.diff(arr["ts"].astype(np.int64))
                    max_step = int(diffs.max())
                    min_step = int(diffs.min())
                    # Expect step to match the requested timeframe's period
                    # Log at DEBUG - unexpected steps are common on illiquid exchanges and aren't actionable
                    if max_step != period_ms or min_step != period_ms:
                        warn_key = (self._ex_id, symbol, tf_norm)
                        if warn_key not in self._step_warning_keys:
                            self._step_warning_keys.add(warn_key)
                            self.log.debug(
                                f"[candle] unexpected step for tf exchange={self._ex_id} symbol={symbol} tf={tf_norm} expected={period_ms} min_step={min_step} max_step={max_step}"
                            )
                else:
                    max_step = ONE_MIN_MS
            except Exception:
                first_ts = last_ts = 0
            # Record intra-payload holes as verified no-trade gaps: the exchange
            # affirmatively returned the surrounding candles in one response.
            # Between-page holes are not exchange-verified — a pagination stall
            # or outage produces the same shape — so they get the expiring
            # auto-detected classification and are re-verified on later fetches
            # instead of being permanently masked as no_trades.
            if self._record_payload_gaps_as_known and tf_norm == "1m":
                try:
                    ts_arr = arr["ts"].astype(np.int64)
                    if ts_arr.size > 1:
                        diffs = np.diff(ts_arr)
                        gap_idxs = np.where(diffs > period_ms)[0]
                        for i in gap_idxs:
                            gap_start = int(ts_arr[i] + period_ms)
                            gap_end = int(ts_arr[i + 1] - period_ms)
                            if has_unidentifiable_rejected_row or any(
                                gap_start <= rejected_ts <= gap_end
                                for rejected_ts in rejected_payload_timestamps
                            ):
                                # An invalid supplied bucket is not an omitted
                                # no-tick interval, even when valid rows bracket it.
                                charge_attempt(gap_start, gap_end, GAP_REASON_FETCH_FAILED)
                            else:
                                self._record_verified_gap(symbol, gap_start, gap_end)
                    if prev_last_ts is not None and first_ts > prev_last_ts + period_ms:
                        charge_attempt(
                            int(prev_last_ts + period_ms), int(first_ts - period_ms), GAP_REASON_AUTO
                        )
                except Exception:
                    pass

            all_rows.append(arr)
            pages += 1
            if self._page_debug_all or symbol in self._page_debug_symbols:
                self._log(
                    "info",
                    "ccxt_page_range",
                    symbol=symbol,
                    tf=tf_norm,
                    page=pages,
                    rows=int(arr.shape[0]),
                    first_ts=first_ts,
                    last_ts=last_ts,
                    since_ts=int(since),
                    end_exclusive_ts=int(end_excl),
                )
            if on_batch is not None:
                try:
                    on_batch(arr)
                except Exception as on_batch_err:
                    error_type = bounded_exception_type(on_batch_err)
                    self.log.error(
                        "on_batch callback failed; stopping pagination | "
                        "symbol=%s timeframe=%s error_type=%s",
                        symbol,
                        tf_norm,
                        error_type,
                        extra={
                            "symbol": symbol,
                            "timeframe": tf_norm,
                            "error_type": error_type,
                        },
                    )
                    break
            if (
                prefix_poll is not None and not prefix_poll.rejected
                and (prefix_poll.ordinary or tf_norm != "1m")
                and self._ccxt_page_overlap_candles and response_last_ts == prev_last_ts
                and first_ts >= since and raw_arr_size < page_limit
                and (tf_norm != "1m" or page_end == end_excl)
            ):
                # A short, intentional overlap can repeat only the last real
                # candle. Persist corrections before sharing the empty suffix.
                prefix_poll.checked_until = page_end
                if prefix_poll.ordinary and page_end == end_excl:
                    prefix_poll.empty_at_ms = self._now_ms()
            if response_stalled:
                if raise_on_partial_empty_page and not _requested_end_is_covered():
                    _raise_terminal_empty_page(
                        "ccxt OHLCV pagination did not advance the response tail "
                        "before reaching the requested end"
                    )
                self._log(
                    "debug",
                    "ccxt_pagination_stalled",
                    symbol=symbol,
                    tf=tf_norm,
                    pages=pages,
                    last_ts=response_last_ts,
                    previous_last_ts=prev_last_ts,
                )
                break
            last_ts = int(arr[-1]["ts"])  # inclusive last
            if single_page or tail_probe or last_ts >= end_excl - period_ms:
                break
            # Throttled progress logs (INFO) for long-running paginated fetches
            try:
                progressed = max(
                    0, min(100.0, 100.0 * float(last_ts - since_start) / float(total_span))
                )
            except Exception:
                progressed = 0.0
            self._progress_log(
                (symbol, tf_norm, "ccxt"),
                "ccxt_fetch_progress",
                symbol=symbol,
                tf=tf_norm,
                pages=pages,
                rows=sum(int(a.shape[0]) for a in all_rows) if all_rows else 0,
                since_ts=since_start,
                end_exclusive_ts=end_excl,
                last_ts=last_ts,
                progress_percent=f"{progressed:.1f}",
            )
            new_since = last_ts + period_ms
            if self._ccxt_page_overlap_candles > 0:
                overlap_ms = period_ms * int(self._ccxt_page_overlap_candles)
                new_since = max(last_ts - overlap_ms, since + period_ms)
            # Safety to avoid infinite loops if exchange returns overlapping data
            if new_since <= since:
                self.log.debug(
                    f"pagination stop (no progress) exchange={self._ex_id} symbol={symbol} since={since} last_ts={last_ts}"
                )
                break
            since = new_since
            prev_last_ts = last_ts
        if verified_sparse_synthetic_count > 0:
            self._log(
                "info",
                "kucoin_sparse_payload_gaps_synthesized",
                symbol=symbol,
                tf=tf_norm,
                count=verified_sparse_synthetic_count,
                pages=verified_sparse_synthetic_pages,
                source="same_successful_payload",
            )
        self._log(
            "debug",
            "ccxt_fetch_paginated_done",
            symbol=symbol,
            tf=tf_norm,
            rows=sum(a.shape[0] for a in all_rows) if all_rows else 0,
        )
        probe = self._candidate_probe.get()
        if probe is not None and poll is not None:
            probe.attempted_ranges.extend(poll.attempted_ranges)
        return _partial_rows()

    # ----- Public helpers required by tests -----

    def standardize_gaps(
        self,
        candles: np.ndarray,
        *,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
        strict: bool = False,
        fill_leading_gaps: bool = False,
        fill_trailing_gaps: bool = True,
        assume_sorted: bool = False,
        symbol: Optional[str] = None,
        excluded_synthetic_ranges: Optional[List[Tuple[int, int]]] = None,
        allowed_synthetic_ranges: Optional[List[Tuple[int, int]]] = None,
        _synthesized_ts_out: Optional[set[int]] = None,
    ) -> np.ndarray:
        """Return a new array with zero-candles synthesized for missing minutes.

        Parameters
        ----------
        candles : np.ndarray
            Structured array of dtype CANDLE_DTYPE. Must be sorted by `ts`.
        start_ts : int, optional
            Inclusive start timestamp in ms. If None, inferred from first candle.
        end_ts : int, optional
            Inclusive end timestamp in ms. If None, inferred from last candle.
        strict : bool
            If True, raises when a gap exists and no previous candle is available
            to seed the synthesized zero-candle.
        fill_leading_gaps : bool
            If False (default), do NOT synthesize candles before the first real data point.
            This prevents creating fake flat data when data doesn't exist at start_ts.
            If True, forward-fill from first available candle to fill leading gaps.
        fill_trailing_gaps : bool
            If False, do NOT synthesize an open-ended tail after the last real candle.
            Missing spans are synthesized only when bounded by real candles before
            and after the gap.
        assume_sorted : bool
            If True, skip sorting (caller guarantees array is already sorted by ts).
        excluded_synthetic_ranges : list[tuple[int, int]], optional
            Inclusive missing-minute ranges that must remain absent rather than
            being represented by synthetic zero-volume continuity candles.
        allowed_synthetic_ranges : list[tuple[int, int]], optional
            When supplied, synthesize only within these inclusive ranges.
        """
        a = _ensure_dtype(candles)
        if a.size == 0:
            # Nothing to standardize; caller decides how to handle empty ranges
            return a

        if not assume_sorted:
            # Check if already sorted to skip O(n log n) sort
            ts_check = a["ts"]
            if ts_check.size > 1 and not np.all(ts_check[:-1] <= ts_check[1:]):
                a = np.sort(a, order="ts")
        ts_arr = _ts_index(a)

        # Determine effective boundaries
        first_real_ts = int(ts_arr[0])
        last_real_ts = int(ts_arr[-1])

        lo = start_ts if start_ts is not None else first_real_ts
        hi = end_ts if end_ts is not None else last_real_ts
        lo = _floor_minute(lo)
        hi = _floor_minute(hi)

        # If not filling leading gaps, don't start before actual data
        effective_lo = lo
        if not fill_leading_gaps and first_real_ts > lo:
            leading_gap_minutes = (first_real_ts - lo) // ONE_MIN_MS
            if leading_gap_minutes > 0:
                self._log(
                    "debug",
                    "standardize_gaps_skipping_leading",
                    requested_start_ts=lo,
                    actual_start_ts=first_real_ts,
                    skipped_minutes=int(leading_gap_minutes),
                )
            effective_lo = _floor_minute(first_real_ts)

        effective_hi = hi
        if not fill_trailing_gaps and last_real_ts < hi:
            trailing_gap_minutes = (hi - last_real_ts) // ONE_MIN_MS
            if trailing_gap_minutes > 0:
                self._record_skipped_trailing_gap(
                    symbol=symbol,
                    requested_end_ts=hi,
                    actual_end_ts=last_real_ts,
                    skipped_minutes=int(trailing_gap_minutes),
                )
            effective_hi = _floor_minute(last_real_ts)
        if effective_hi < effective_lo:
            return np.empty((0,), dtype=CANDLE_DTYPE)

        if strict:
            # In strict mode: do not synthesize zero-candles.
            # If there are gaps, log a warning and return whatever real candles exist in range.
            i0 = int(np.searchsorted(ts_arr, effective_lo, side="left"))
            i1 = int(np.searchsorted(ts_arr, effective_hi, side="right"))
            missing_count = 0
            try:
                expected_len = int((effective_hi - effective_lo) // ONE_MIN_MS) + 1
                slice_ts = ts_arr[i0:i1].astype(np.int64, copy=False)
                if slice_ts.size:
                    # Missing at head + tail + internal gaps (but NOT leading gaps if not filling)
                    if fill_leading_gaps:
                        missing_count += int((int(slice_ts[0]) - effective_lo) // ONE_MIN_MS)
                    missing_count += int((effective_hi - int(slice_ts[-1])) // ONE_MIN_MS)
                    if slice_ts.size > 1:
                        diffs = np.diff(slice_ts)
                        gaps = diffs[diffs > ONE_MIN_MS]
                        if gaps.size:
                            missing_count += int(np.sum((gaps // ONE_MIN_MS) - 1))
                    # If duplicates exist, treat them as missing coverage too
                    missing_count += int(
                        max(0, expected_len - int(np.unique(slice_ts).size) - missing_count)
                    )
                else:
                    missing_count = expected_len
            except Exception:
                # fallback: keep behavior safe (no warning rather than exploding)
                missing_count = 0
            if missing_count:
                # Accumulate for summary logging instead of per-event warnings
                sym_key = symbol or "unknown"
                self._record_strict_gap(sym_key, int(missing_count))
                self._log_strict_gaps_summary()
            return a[i0:i1]

        # Complete ranges are overwhelmingly the common live path.  Avoid
        # rebuilding every real candle through Python tuples when there is
        # nothing to synthesize.  Keep returning a new array as documented.
        i0 = int(np.searchsorted(ts_arr, effective_lo, side="left"))
        i1 = int(np.searchsorted(ts_arr, effective_hi, side="right"))
        expected_len = int((effective_hi - effective_lo) // ONE_MIN_MS) + 1
        complete = a[i0:i1]
        if (
            complete.shape[0] == expected_len
            and int(complete[0]["ts"]) == effective_lo
            and int(complete[-1]["ts"]) == effective_hi
            and (
                expected_len == 1
                or np.all(np.diff(_ts_index(complete)) == ONE_MIN_MS)
            )
        ):
            return complete.copy()

        expected = np.arange(
            effective_lo,
            effective_hi + ONE_MIN_MS,
            ONE_MIN_MS,
            dtype=np.int64,
        )
        # Map exact-minute rows to their grid slots. Keep the last sorted
        # occurrence of each duplicate, as the previous timestamp map did.
        offsets = ts_arr[i0:i1] - effective_lo
        on_grid = offsets % ONE_MIN_MS == 0
        slots = offsets[on_grid] // ONE_MIN_MS
        last = np.ones(slots.size, dtype=bool)
        last[:-1] = slots[:-1] != slots[1:]
        source_rows = np.full(expected.size, -1, dtype=np.intp)
        source_rows[slots[last]] = i0 + np.flatnonzero(on_grid)[last]
        real = source_rows >= 0

        # Propagate only accepted grid rows within the window. An earlier row
        # can seed its first missing minute, as can the first input row when
        # leading synthesis is explicitly enabled.
        if not real[0]:
            source_rows[0] = i0 - 1 if i0 else (0 if fill_leading_gaps else -1)
        np.maximum.accumulate(source_rows, out=source_rows)
        synthetic = ~real & (source_rows >= 0)
        if allowed_synthetic_ranges is not None:
            allowed = np.zeros(expected.size, dtype=bool)
            for start, end in allowed_synthetic_ranges:
                lo_idx = np.searchsorted(expected, int(start), side="left")
                hi_idx = np.searchsorted(expected, int(end), side="right")
                allowed[lo_idx:hi_idx] = True
            synthetic &= allowed
        for start, end in excluded_synthetic_ranges or ():
            lo_idx = np.searchsorted(expected, int(start), side="left")
            hi_idx = np.searchsorted(expected, int(end), side="right")
            synthetic[lo_idx:hi_idx] = False

        keep = real | synthetic
        out = a[source_rows[keep]]
        synthetic_output = synthetic[keep]
        synthesized_timestamps = expected[synthetic]
        out["ts"][synthetic_output] = synthesized_timestamps
        close = out["c"][synthetic_output]
        for field in ("o", "h", "l"):
            out[field][synthetic_output] = close
        out["bv"][synthetic_output] = 0
        synthesized_count = synthesized_timestamps.size

        # Track synthetic timestamps for EMA recomputation detection
        if synthesized_count:
            synth_list = synthesized_timestamps.tolist()
            if _synthesized_ts_out is not None:
                _synthesized_ts_out.update(int(ts) for ts in synth_list)
            if symbol:
                self._track_synthetic_timestamps(symbol, synth_list)

        # Log when zero-candles were synthesized (rate-limited or batched)
        if synthesized_count > 0 and symbol:
            first_ts = int(synthesized_timestamps[0])
            last_ts = int(synthesized_timestamps[-1])
            # In batch mode, collect for later aggregated logging
            if self._synth_candle_batch_mode:
                meta = self._synth_candle_batch.get(symbol)
                if not isinstance(meta, dict):
                    meta = {"count": 0, "min_ts": None, "max_ts": None}
                meta["count"] = int(meta.get("count", 0)) + int(synthesized_count)
                try:
                    meta["min_ts"] = min(int(meta["min_ts"]), first_ts)
                except (KeyError, TypeError, ValueError, OverflowError):
                    meta["min_ts"] = first_ts
                try:
                    meta["max_ts"] = max(int(meta["max_ts"]), last_ts)
                except (KeyError, TypeError, ValueError, OverflowError):
                    meta["max_ts"] = last_ts
                self._synth_candle_batch[symbol] = meta
            else:
                # Normal mode: deduplicate by gap start (only warn once per unique gap origin)
                # Round first_ts to nearest hour to reduce duplicate warnings when the same
                # underlying gap is detected at slightly different boundaries in different fetch windows
                hour_ms = 3600_000
                first_ts_hour = (first_ts // hour_ms) * hour_ms  # Floor to hour boundary
                gap_key = (symbol, first_ts_hour)

                # Skip if we've already warned about a gap starting in this hour window
                if gap_key in self._synth_gap_warned:
                    pass  # Already warned, skip
                else:
                    self._synth_gap_warned.add(gap_key)
                    # Format timestamp range for human readability
                    from datetime import datetime, timezone

                    first_dt = datetime.fromtimestamp(first_ts / 1000, tz=timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M"
                    )
                    if synthesized_count == 1:
                        ts_info = first_dt
                    else:
                        last_dt = datetime.fromtimestamp(last_ts / 1000, tz=timezone.utc).strftime(
                            "%Y-%m-%dT%H:%M"
                        )
                        ts_info = f"{first_dt} to {last_dt}"
                    # KuCoin futures returns sparse no-trade minutes, so even large individual
                    # synthetic runs are expected. Other exchanges keep WARNING for large gaps.
                    sparse_expected = self._sparse_ohlcv_gaps_are_expected()
                    log_fn = (
                        self.log.debug
                        if sparse_expected
                        else self.log.warning
                        if synthesized_count > 1000
                        else self.log.debug
                    )
                    suffix = (
                        " | expected on sparse KuCoin no-trade minutes"
                        if sparse_expected
                        else ""
                    )
                    log_fn(
                        "[candle] %s: synthesized %d zero-candle%s at %s "
                        "(no data for requested minutes) using prev_close=%.6f%s",
                        _log_symbol(symbol),
                        synthesized_count,
                        "s" if synthesized_count > 1 else "",
                        ts_info,
                        float(a["c"][source_rows[-1]]),
                        suffix,
                    )

        return out

    # ----- External archives (historical) -----

    def _archive_supported(self) -> bool:
        """Check if archive fetching is supported and enabled for this exchange."""
        if not self.archive_enabled:
            return False
        try:
            exid = (self._ex_id or "").lower() if isinstance(self._ex_id, str) else ""
        except Exception:
            exid = ""
        # Note: Bybit excluded - CCXT is faster and uses far less bandwidth.
        # Bybit's archive endpoint provides raw trades (not bucketed OHLCVs), so fetching
        # and bucketing trades costs ~700x more data for BTC. Keep the archive fetch logic
        # below for reference/optional use, but avoid it by default.
        return exid in {"binanceusdm", "bitget", "kucoinfutures", "hyperliquid"}

    @staticmethod
    def _archive_symbol_code(symbol: str) -> str:
        """Return archive symbol code (typically BASEQUOTE) for ccxt-style symbols."""
        symbol = str(symbol or "")
        if not symbol:
            return ""
        base = symbol
        quote = ""
        if "/" in symbol:
            base, rest = symbol.split("/", 1)
            quote = rest.split(":", 1)[0] if ":" in rest else rest
        elif ":" in symbol:
            base, quote = symbol.split(":", 1)
        # best-effort fallback
        base = (base or "").replace("/", "").replace(":", "")
        quote = (quote or "").replace("/", "").replace(":", "")
        return f"{base}{quote}" if quote else base

    async def _archive_fetch_day(self, symbol: str, day_key: str) -> Optional[np.ndarray]:
        """Fetch a full-day (1440x1m) candle array from external archives.

        Returns CANDLE_DTYPE with inclusive timestamps spanning the UTC day, or None if not available.
        """
        try:
            exid = (self._ex_id or "").lower() if isinstance(self._ex_id, str) else ""
        except Exception:
            exid = ""
        if exid not in {"binanceusdm", "bybit", "bitget", "kucoinfutures", "hyperliquid"}:
            return None

        symbol_code = self._archive_symbol_code(symbol)
        if not symbol_code:
            return None

        if exid == "kucoinfutures":
            symbol_code = f"{symbol_code}M"

        if exid == "binanceusdm":
            url = (
                "https://data.binance.vision/data/futures/um/"
                f"daily/klines/{symbol_code}/1m/{symbol_code}-1m-{day_key}.zip"
            )
            return await self._archive_fetch_binance_zip(url, day_key)

        if exid == "bybit":
            # Note: Bybit archive provides raw trades, not bucketed OHLCVs.
            # It's intentionally disabled by _archive_supported() by default due to bandwidth.
            url = f"https://public.bybit.com/trading/{symbol_code}/{symbol_code}{day_key}.csv.gz"
            return await self._archive_fetch_bybit_trades(url, day_key)

        if exid == "bitget":
            # Bitget archive layout varies by date; mirror existing logic.
            day_comp = day_key
            day_yymmdd = day_key.replace("-", "")
            if day_comp <= "2024-04-18":
                url = (
                    "https://img.bitgetimg.com/online/kline/"
                    f"{symbol_code}/{symbol_code}_UMCBL_1min_{day_yymmdd}.zip"
                )
            else:
                url = f"https://img.bitgetimg.com/online/kline/{symbol_code}/UMCBL/{day_yymmdd}.zip"
            return await self._archive_fetch_bitget_zip(url, day_key)

        if exid == "kucoinfutures":
            url = (
                "https://historical-data.kucoin.com/data/futures/daily/klines/"
                f"{symbol_code}/1m/{symbol_code}-1m-{day_key}.zip"
            )
            return await self._archive_fetch_kucoin_zip(url, day_key)

        if exid == "hyperliquid":
            return await self._archive_fetch_hyperliquid(symbol, day_key)

        return None

    async def _get_http_session(self) -> "aiohttp.ClientSession":
        """Get or create a persistent HTTP session for archive fetches."""
        import aiohttp

        async with self._http_session_lock:
            if self._http_session is None or self._http_session.closed:
                # Archive hosts can be slow and archives can be large; use tolerant timeouts.
                # Keep connect timeout bounded, but allow more time for reads.
                timeout = aiohttp.ClientTimeout(total=120, connect=20, sock_read=60)
                connector = aiohttp.TCPConnector(
                    # Keep concurrency moderate to avoid timeouts under load.
                    limit=20,
                    limit_per_host=6,
                    ttl_dns_cache=300,  # DNS cache TTL in seconds
                    enable_cleanup_closed=True,
                )
                self._http_session = aiohttp.ClientSession(
                    timeout=timeout,
                    connector=connector,
                )
            return self._http_session

    async def _close_http_session(self) -> None:
        """Close the HTTP session if open."""
        async with self._http_session_lock:
            if self._http_session is not None and not self._http_session.closed:
                await self._http_session.close()
                self._http_session = None

    async def _archive_fetch_bytes(self, url: str) -> Optional[bytes]:
        self._remote_fetch_time_remaining()
        t0 = time.monotonic()
        url_hash = _remote_fetch_url_hash(url)
        self._emit_remote_fetch(
            {
                "kind": "archive_http_get",
                "stage": "start",
                "exchange": str(self._ex_id),
                "url": str(url),
            }
        )
        self._log("debug", "archive_http_get", url_hash=url_hash)

        try:
            async with asyncio.timeout(self._remote_fetch_time_remaining()):
                session = await self._get_http_session()
                async with session.get(url) as resp:
                    if resp.status == 404:
                        self._emit_remote_fetch(
                            {
                                "kind": "archive_http_get",
                                "stage": "not_found",
                                "exchange": str(self._ex_id),
                                "url": str(url),
                                "status": 404,
                                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                            }
                        )
                        self._log(
                            "debug",
                            "archive_http_404",
                            url_hash=url_hash,
                            elapsed_ms=int((time.monotonic() - t0) * 1000),
                        )
                        return None
                    resp.raise_for_status()
                    data = await resp.read()
        except (Exception, asyncio.CancelledError) as e:
            err_type = bounded_exception_type(e)
            self._emit_remote_fetch(
                {
                    "kind": "archive_http_get",
                    "stage": "error",
                    "exchange": str(self._ex_id),
                    "url": str(url),
                    "error_type": err_type,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                }
            )
            self._log(
                "debug",
                "archive_http_error",
                url_hash=url_hash,
                error_type=err_type,
            )
            raise

        self._emit_remote_fetch(
            {
                "kind": "archive_http_get",
                "stage": "ok",
                "exchange": str(self._ex_id),
                "url": str(url),
                "bytes": int(len(data)),
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        )
        self._log(
            "debug",
            "archive_http_ok",
            url_hash=url_hash,
            bytes=len(data),
            elapsed_ms=int((time.monotonic() - t0) * 1000),
        )
        return data

    async def _archive_fetch_binance_zip(self, url: str, day_key: str) -> Optional[np.ndarray]:
        raw = await self._archive_fetch_bytes(url)
        if raw is None:
            return None
        import zipfile
        from io import BytesIO
        import pandas as pd

        col_names = ["timestamp", "open", "high", "low", "close", "volume"]
        with zipfile.ZipFile(BytesIO(raw), "r") as z:
            dfs = []
            for name in z.namelist():
                with z.open(name) as f:
                    df = pd.read_csv(f, header=None)
                df.columns = col_names + [
                    f"extra_{i}" for i in range(len(df.columns) - len(col_names))
                ]
                dfs.append(df[col_names])
        if not dfs:
            return None
        dfc = pd.concat(dfs).sort_values("timestamp").reset_index(drop=True)
        dfc = dfc[dfc.timestamp != "open_time"]
        for c in col_names:
            dfc[c] = pd.to_numeric(dfc[c], errors="coerce")
        dfc = dfc.dropna(subset=["timestamp"]).reset_index(drop=True)
        start_ts, end_ts = self._date_range_of_key(day_key)
        # Binance timestamps should already be ms.
        dfc = dfc[(dfc["timestamp"] >= start_ts) & (dfc["timestamp"] <= end_ts)]
        if dfc.empty:
            return None
        return self._ohlcv_df_to_day_arr(dfc, day_key)

    async def _archive_fetch_bitget_zip(self, url: str, day_key: str) -> Optional[np.ndarray]:
        raw = await self._archive_fetch_bytes(url)
        if raw is None:
            return None
        import zipfile
        from io import BytesIO
        import pandas as pd

        col_names = ["timestamp", "open", "high", "low", "close", "volume"]
        with zipfile.ZipFile(BytesIO(raw), "r") as z:
            dfs = []
            for name in z.namelist():
                with z.open(name) as f:
                    # Bitget provides xlsx-like sheets; pandas can read excel from bytes.
                    df = pd.read_excel(f)
                df.columns = col_names + [
                    f"extra_{i}" for i in range(len(df.columns) - len(col_names))
                ]
                dfs.append(df[col_names])
        if not dfs:
            return None
        dfc = pd.concat(dfs).sort_values("timestamp").reset_index(drop=True)
        for c in col_names:
            dfc[c] = pd.to_numeric(dfc[c], errors="coerce")
        dfc = dfc.dropna(subset=["timestamp"]).reset_index(drop=True)
        start_ts, end_ts = self._date_range_of_key(day_key)
        # Bitget timestamps sometimes come in seconds.
        ts = dfc["timestamp"].astype("float64").values
        if np.isfinite(ts).any() and float(np.nanmax(np.abs(ts))) < 1e11:
            dfc["timestamp"] = dfc["timestamp"] * 1000.0
        dfc = dfc[(dfc["timestamp"] >= start_ts) & (dfc["timestamp"] <= end_ts)]
        if dfc.empty:
            return None
        return self._ohlcv_df_to_day_arr(dfc, day_key)

    async def _archive_fetch_kucoin_zip(self, url: str, day_key: str) -> Optional[np.ndarray]:
        raw = await self._archive_fetch_bytes(url)
        if raw is None:
            return None
        import zipfile
        from io import BytesIO
        import pandas as pd

        required = ["timestamp", "open", "high", "low", "close", "volume"]
        with zipfile.ZipFile(BytesIO(raw), "r") as z:
            dfs = []
            for name in z.namelist():
                with z.open(name) as f:
                    df = pd.read_csv(f)
                df.columns = [str(c).strip().lower() for c in df.columns]
                if "time" in df.columns and "timestamp" not in df.columns:
                    df = df.rename(columns={"time": "timestamp"})
                missing = [c for c in required if c not in df.columns]
                if missing:
                    raise ValueError(f"kucoin archive missing columns {missing} in {url}")
                dfs.append(df[required])
        if not dfs:
            return None
        dfc = pd.concat(dfs, ignore_index=True)
        for c in required:
            dfc[c] = pd.to_numeric(dfc[c], errors="coerce")
        dfc = dfc.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        # Kucoin timestamps are typically seconds.
        ts = dfc["timestamp"].astype("float64").values
        if np.isfinite(ts).any() and float(np.nanmax(np.abs(ts))) < 1e11:
            dfc["timestamp"] = dfc["timestamp"] * 1000.0
        start_ts, end_ts = self._date_range_of_key(day_key)
        dfc = dfc[(dfc["timestamp"] >= start_ts) & (dfc["timestamp"] <= end_ts)]
        if dfc.empty:
            return None
        return self._ohlcv_df_to_day_arr(dfc, day_key)

    async def _archive_fetch_bybit_trades(self, url: str, day_key: str) -> Optional[np.ndarray]:
        raw = await self._archive_fetch_bytes(url)
        if raw is None:
            return None
        import gzip
        from io import BytesIO
        import pandas as pd

        with gzip.open(BytesIO(raw)) as f:
            trades = pd.read_csv(f)
        if "timestamp" not in trades.columns or "price" not in trades.columns:
            return None
        # Bybit archive timestamps are in seconds (trade time).
        ts_sec = pd.to_numeric(trades["timestamp"], errors="coerce").astype("float64")
        price = pd.to_numeric(trades["price"], errors="coerce").astype("float64")
        size = pd.to_numeric(trades.get("size", 0.0), errors="coerce").astype("float64")
        trades = pd.DataFrame({"timestamp": ts_sec, "price": price, "size": size}).dropna(
            subset=["timestamp", "price"]
        )
        if trades.empty:
            return None
        interval = 60_000
        minute_ts = (trades["timestamp"] * 1000.0) // interval * interval
        groups = trades.groupby(minute_ts)
        ohlcvs = pd.DataFrame(
            {
                "open": groups["price"].first(),
                "high": groups["price"].max(),
                "low": groups["price"].min(),
                "close": groups["price"].last(),
                "volume": groups["size"].sum(),
            }
        )
        ohlcvs["timestamp"] = ohlcvs.index.astype("int64")
        ohlcvs = ohlcvs.reset_index(drop=True)
        start_ts, end_ts = self._date_range_of_key(day_key)
        ohlcvs = ohlcvs[(ohlcvs["timestamp"] >= start_ts) & (ohlcvs["timestamp"] <= end_ts)]
        if ohlcvs.empty:
            return None
        return self._ohlcv_df_to_day_arr(ohlcvs, day_key)

    async def _archive_fetch_hyperliquid(self, symbol: str, day_key: str) -> Optional[np.ndarray]:
        """Fetch Hyperliquid archive data for backtesting.

        Data sources tried in order:
        1. Local pre-processed cache (caches/ohlcv/hyperliquid/{coin}/{day_key}.parquet)
        2. For stock perps: TradFi API (if credentials available in api-keys.json)

        For Hyperliquid's S3 raw trade data, users can pre-process it using:
            python -m src.tools.hyperliquid_s3_fetcher --start YYYY-MM-DD --end YYYY-MM-DD
            python -m src.tools.trades_to_ohlcv --input caches/hyperliquid_trades --output caches/ohlcv/hyperliquid

        Args:
            symbol: CCXT-style symbol (e.g., "BTC/USDC:USDC" or "xyz:TSLA/USDC:USDC")
            day_key: Date string (YYYY-MM-DD)

        Returns:
            CANDLE_DTYPE array with 1440 candles, or None if not available
        """
        import pandas as pd
        from pathlib import Path

        # Derive coin name from symbol for cache path
        base = symbol.split("/")[0] if "/" in symbol else symbol
        # Handle xyz: prefix in path (replace : with _ for filesystem)
        safe_coin = base.replace(":", "_")

        # 1. Check local pre-processed cache first
        cache_path = Path("caches/ohlcv/hyperliquid") / safe_coin / f"{day_key}.parquet"

        if cache_path.exists():
            try:
                import pyarrow.parquet as pq

                table = pq.read_table(cache_path)
                df = table.to_pandas()

                # Rename columns to match expected format
                col_map = {
                    "ts": "timestamp",
                    "o": "open",
                    "h": "high",
                    "l": "low",
                    "c": "close",
                    "bv": "volume",
                }
                df = df.rename(columns=col_map)

                self._log(
                    "debug",
                    "hyperliquid_archive_hit",
                    symbol=symbol,
                    day_key=day_key,
                    path=str(cache_path),
                )
                return self._ohlcv_df_to_day_arr(df, day_key)
            except Exception as e:
                self._log(
                    "debug",
                    "hyperliquid_archive_error",
                    symbol=symbol,
                    day_key=day_key,
                    error_type=bounded_exception_type(e),
                )

        # 2. For stock perps, try TradFi data fetch
        try:
            from tradfi_data import is_stock_ticker, hip3_to_tradfi_symbol
        except ImportError:
            self._log("debug", "hyperliquid_archive_miss", symbol=symbol, day_key=day_key)
            return None

        if is_stock_ticker(base):
            arr = await self._fetch_tradfi_day(base, day_key, cache_path)
            if arr is not None and arr.size > 0:
                return arr

        self._log("debug", "hyperliquid_archive_miss", symbol=symbol, day_key=day_key)
        return None

    async def _fetch_tradfi_day(
        self, coin: str, day_key: str, cache_path: "Path"
    ) -> Optional[np.ndarray]:
        """Fetch stock data from TradFi API and cache it.

        Args:
            coin: Stock ticker (e.g., "TSLA", "xyz:TSLA")
            day_key: Date string (YYYY-MM-DD)
            cache_path: Path to save cached data

        Returns:
            CANDLE_DTYPE array or None
        """
        from pathlib import Path

        try:
            from tradfi_data import (
                get_provider,
                hip3_to_tradfi_symbol,
                TradFiDataFetcher,
            )
        except ImportError:
            return None

        # Load TradFi credentials from api-keys.json
        # Default to yfinance (free, no API key required)
        tradfi_config = self._load_tradfi_config()
        if tradfi_config:
            provider_name = tradfi_config.get("provider", "yfinance")
            api_key = tradfi_config.get("api_key")
            api_secret = tradfi_config.get("api_secret")  # For Alpaca
        else:
            # Use yfinance as free default
            provider_name = "yfinance"
            api_key = None
            api_secret = None

        try:
            provider = get_provider(provider_name, api_key=api_key, api_secret=api_secret)
            ticker = hip3_to_tradfi_symbol(coin)

            self._log("info", "tradfi_fetch", ticker=ticker, day_key=day_key, provider=provider_name)

            async with TradFiDataFetcher(provider) as fetcher:
                # Construct HIP-3 symbol for the fetcher
                hip3_symbol = f"xyz:{ticker}/USDC:USDC" if not coin.startswith("xyz:") else coin
                arr = await fetcher.fetch_day(hip3_symbol, day_key)

            if arr is not None and arr.size > 0:
                # Cache the result for future use
                self._save_tradfi_cache(arr, cache_path)
                # Convert to day array format
                import pandas as pd

                df = pd.DataFrame(
                    {
                        "timestamp": arr["ts"],
                        "open": arr["o"],
                        "high": arr["h"],
                        "low": arr["l"],
                        "close": arr["c"],
                        "volume": arr["bv"],
                    }
                )
                return self._ohlcv_df_to_day_arr(df, day_key)

        except Exception as e:
            self._log(
                "debug",
                "tradfi_fetch_error",
                coin=coin,
                day_key=day_key,
                error_type=bounded_exception_type(e),
            )

        return None

    def _load_tradfi_config(self) -> Optional[dict]:
        """Load TradFi API configuration from api-keys.json."""
        from pathlib import Path
        import json

        api_keys_path = Path("api-keys.json")
        if not api_keys_path.exists():
            return None

        try:
            with open(api_keys_path) as f:
                api_keys = json.load(f)
            return api_keys.get("tradfi")
        except Exception:
            return None

    def _save_tradfi_cache(self, arr: np.ndarray, cache_path: "Path") -> None:
        """Save TradFi data to local cache."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            cache_path.parent.mkdir(parents=True, exist_ok=True)

            table = pa.table(
                {
                    "ts": pa.array(arr["ts"].astype("int64")),
                    "o": pa.array(arr["o"].astype("float32")),
                    "h": pa.array(arr["h"].astype("float32")),
                    "l": pa.array(arr["l"].astype("float32")),
                    "c": pa.array(arr["c"].astype("float32")),
                    "bv": pa.array(arr["bv"].astype("float32")),
                }
            )
            pq.write_table(table, cache_path, compression="zstd")
            self._log("debug", "tradfi_cache_saved", path=str(cache_path))
        except Exception as e:
            self._log(
                "debug",
                "tradfi_cache_save_error",
                path=str(cache_path),
                error_type=bounded_exception_type(e),
            )

    def _ohlcv_df_to_day_arr(self, df, day_key: str) -> np.ndarray:
        """Convert a dataframe with timestamp/open/high/low/close/volume to 1m day array."""
        start_ts, end_ts = self._date_range_of_key(day_key)
        cols = ["timestamp", "open", "high", "low", "close", "volume"]
        for c in cols:
            df[c] = df[c].astype("float64")
        df = (
            df.dropna(subset=["timestamp", "close"])
            .sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"], keep="last")
        )
        # Convert to CANDLE_DTYPE and then standardize to full-day grid.
        arr = np.empty((df.shape[0],), dtype=CANDLE_DTYPE)
        arr["ts"] = df["timestamp"].astype("int64").values
        arr["o"] = df["open"].values
        arr["h"] = df["high"].values
        arr["l"] = df["low"].values
        arr["c"] = df["close"].values
        arr["bv"] = df["volume"].values
        arr = arr[(arr["ts"] >= start_ts) & (arr["ts"] <= end_ts)]
        if arr.size == 0:
            return np.empty((0,), dtype=CANDLE_DTYPE)
        # Archive rows are persisted as real cache data. Never synthesize edge rows here:
        # on listing/delisting days, leading or trailing fills would turn future/old
        # prices into apparently tradable historical candles. Internal no-trade gaps
        # remain standardized between real candles.
        out = self.standardize_gaps(
            arr,
            start_ts=start_ts,
            end_ts=end_ts,
            strict=False,
            fill_leading_gaps=False,
            fill_trailing_gaps=False,
        )
        if out.size == 0 or int(out[0]["ts"]) < start_ts or int(out[-1]["ts"]) > end_ts:
            return np.empty((0,), dtype=CANDLE_DTYPE)
        return out

    async def _prefetch_archives_for_range(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        parallel_days: int = 5,
        on_batch: Optional[Callable[[np.ndarray], None]] = None,
    ) -> None:
        """Try to materialize missing full-day shards using external archives.

        Args:
            symbol: The symbol to fetch archives for
            start_ts: Start timestamp (ms)
            end_ts: End timestamp (ms)
            parallel_days: Number of days to fetch in parallel (default 5)
            on_batch: Optional receiver for each successfully persisted day
        """
        if not self._archive_supported():
            return
        self._remote_fetch_time_remaining()

        # For stock-perps with TradFi configured, allow fetches before exchange inception
        # so historical data can be backfilled from TradFi providers (alpaca/polygon/etc.).
        allow_pre_inception_for_stock_perp = False
        try:
            from tradfi_data import is_stock_ticker

            base = symbol.split("/")[0].strip()
            tradfi_cfg = self._load_tradfi_config()
            allow_pre_inception_for_stock_perp = bool(tradfi_cfg) and is_stock_ticker(base)
        except Exception:
            allow_pre_inception_for_stock_perp = False

        # Clip/skip only when we know an authoritative lower bound for exchange-available
        # history. Earliest cached shard is observed local coverage, not proof of
        # exchange inception, so it must not suppress earlier backfills.
        authoritative_start_ts = self._get_authoritative_start_ts(symbol)
        if (
            authoritative_start_ts is not None
            and start_ts < authoritative_start_ts
            and not allow_pre_inception_for_stock_perp
        ):
            if authoritative_start_ts > end_ts:
                pre_inception_end = min(authoritative_start_ts - ONE_MIN_MS, end_ts)
                if start_ts <= pre_inception_end:
                    self._add_known_gap(
                        symbol,
                        start_ts,
                        pre_inception_end,
                        reason="pre_inception",
                        retry_count=_GAP_MAX_RETRIES,
                    )
                    self._log(
                        "warning",
                        "skip_pre_inception_fetch",
                        symbol=symbol,
                        original_start=start_ts,
                        original_end=end_ts,
                        authoritative_start_ts=authoritative_start_ts,
                        uncovered_start=start_ts,
                        uncovered_end=pre_inception_end,
                    )
                return

            pre_inception_end = min(authoritative_start_ts - ONE_MIN_MS, end_ts)
            if start_ts <= pre_inception_end:
                self._add_known_gap(
                    symbol,
                    start_ts,
                    pre_inception_end,
                    reason="pre_inception",
                    retry_count=_GAP_MAX_RETRIES,
                )
                self._log(
                    "warning",
                    "skip_pre_inception_fetch",
                    symbol=symbol,
                    original_start=start_ts,
                    original_end=end_ts,
                    authoritative_start_ts=authoritative_start_ts,
                    uncovered_start=start_ts,
                    uncovered_end=pre_inception_end,
                )
            start_ts = authoritative_start_ts
            if start_ts > end_ts:
                return  # Nothing left to fetch

        day_map = self._date_keys_between(start_ts, end_ts)
        shard_paths = self._iter_shard_paths(symbol, tf="1m")
        legacy_paths = self._get_legacy_shard_paths(symbol, "1m")

        # Determine primary shard completeness via index.json (cheap; avoids loading npy files).
        idx_shards: Dict[str, Dict[str, Any]] = {}
        try:
            idx = self._ensure_symbol_index(symbol, tf="1m")
            idx_shards = idx.get("shards") or {}
            if not isinstance(idx_shards, dict):
                idx_shards = {}
        except Exception:
            idx_shards = {}

        # Don't try to fetch archives for recent days - they don't exist yet
        # Exchanges typically need 48-72 hours to publish archive data
        archive_freshness_hours = 72
        archive_cutoff_ms = _utc_now_ms() - (archive_freshness_hours * 3600 * 1000)

        # First pass: count days to fetch
        days_to_fetch = []
        skipped_reasons = {
            "partial_day_request": 0,
            "too_recent": 0,
            "legacy_present": 0,
            "primary_complete": 0,
            "verified_from_disk": 0,  # Files verified by loading (no index metadata)
        }
        for day_key, (day_start, day_end) in day_map.items():
            self._remote_fetch_time_remaining()
            if start_ts > day_start or end_ts < day_end:
                skipped_reasons["partial_day_request"] += 1
                continue  # not a full-day request for this day
            if day_end > archive_cutoff_ms:
                skipped_reasons["too_recent"] += 1
                continue  # too recent - archive not available yet, use CCXT
            if day_key in legacy_paths:
                skipped_reasons["legacy_present"] += 1
                continue  # legacy cache already covers this day

            # Only fetch archives for days missing or incomplete in primary.
            # NOTE: Previously we skipped any day with an existing primary shard path.
            # That can block archive healing if a prior CCXT run wrote a partial/incomplete day.
            if day_key in shard_paths:
                meta = idx_shards.get(day_key) if isinstance(idx_shards, dict) else None
                try:
                    if isinstance(meta, dict):
                        # full UTC day coverage (inclusive endpoints)
                        if (
                            int(meta.get("count") or -1) == 1440
                            and int(meta.get("min_ts") or 0) == int(day_start)
                            and int(meta.get("max_ts") or 0) == int(day_end)
                        ):
                            skipped_reasons["primary_complete"] += 1
                            continue
                    else:
                        # No index metadata but file exists - verify by loading the shard
                        # to avoid redundant re-downloads of already complete files.
                        try:
                            arr = self._load_shard(shard_paths[day_key])
                            if (
                                len(arr) == 1440
                                and len(arr) > 0
                                and int(arr["ts"][0]) == int(day_start)
                                and int(arr["ts"][-1]) == int(day_end)
                            ):
                                # File is complete - update index with metadata and skip
                                crc = int(zlib.crc32(arr.tobytes()) & 0xFFFFFFFF)
                                idx_shards[day_key] = {
                                    "path": shard_paths[day_key],
                                    "min_ts": int(arr["ts"][0]),
                                    "max_ts": int(arr["ts"][-1]),
                                    "count": int(len(arr)),
                                    "crc32": crc,
                                }
                                skipped_reasons["verified_from_disk"] += 1
                                continue
                        except Exception:
                            # Load failed - proceed to re-download
                            pass
                except Exception:
                    # If meta is missing/corrupt, treat as incomplete and allow archive fetch.
                    pass

            days_to_fetch.append((day_key, day_start, day_end))

        # If we verified any files from disk, persist the index updates
        if skipped_reasons["verified_from_disk"] > 0:
            try:
                idx["shards"] = idx_shards
                self._index[f"{symbol}::1m"] = idx
                self._save_index(symbol, tf="1m")
                self._log(
                    "debug",
                    "index_updated_from_disk_verification",
                    symbol=symbol,
                    shards_verified=skipped_reasons["verified_from_disk"],
                )
            except Exception:
                pass

        if not days_to_fetch:
            # Surface why archive prefetch didn't run (useful when large gaps exist but
            # they are not eligible for full-day archive materialization).
            try:
                self._emit_remote_fetch(
                    {
                        "kind": "archive_prefetch",
                        "stage": "skip",
                        "exchange": str(self._ex_id),
                        "symbol": symbol,
                        "reasons": dict(skipped_reasons),
                    }
                )
            except Exception:
                pass
            return

        total_days = len(days_to_fetch)
        completed = 0
        skipped = 0
        start_time = time.monotonic()

        # Log start of archive prefetch
        self._log(
            "info",
            "archive_prefetch_start",
            symbol=symbol,
            days_to_fetch=total_days,
            parallel=parallel_days,
            date_range=f"{days_to_fetch[0][0]}..{days_to_fetch[-1][0]}",
        )
        self._emit_remote_fetch(
            {
                "kind": "archive_prefetch",
                "stage": "start",
                "exchange": str(self._ex_id),
                "symbol": symbol,
                "days_to_fetch": int(total_days),
                "parallel": int(parallel_days),
                "date_range": f"{days_to_fetch[0][0]}..{days_to_fetch[-1][0]}",
            }
        )

        last_progress_emit = 0.0

        # Semaphore to limit concurrent fetches
        sem = asyncio.Semaphore(max(1, parallel_days))

        def _format_archive_exc(exc: BaseException) -> str:
            return bounded_exception_type(exc)

        async def fetch_single_day(
            day_info: Tuple[str, int, int],
        ) -> Tuple[str, Optional[np.ndarray], Optional[str]]:
            """Fetch a single day's archive data with a bounded failure type."""
            day_key, day_start, day_end = day_info
            async with sem:
                try:
                    self._log("debug", "archive_day_attempt", symbol=symbol, day=day_key)
                    async with asyncio.timeout(self._remote_fetch_time_remaining()):
                        arr = await self._archive_fetch_day(symbol, day_key)
                    return (day_key, arr, None)
                except Exception as e:
                    return (day_key, None, _format_archive_exc(e))

        try:
            # Process in batches matching semaphore limit to avoid task queuing
            batch_size = max(1, parallel_days)  # Match semaphore for optimal throughput

            for batch_start in range(0, total_days, batch_size):
                self._remote_fetch_time_remaining()
                batch = days_to_fetch[batch_start : batch_start + batch_size]
                batch_start_time = time.monotonic()

                # Throttled progress log (every ~10 seconds)
                self._progress_log(
                    (symbol, "1m", "archive"),
                    "archive_prefetch_progress",
                    symbol=symbol,
                    progress=f"{completed}/{total_days}",
                    pct=int(100 * completed / total_days) if total_days > 0 else 0,
                    batch=f"{batch[0][0]}..{batch[-1][0]}",
                    elapsed_s=round(time.monotonic() - start_time, 1),
                )
                try:
                    now = time.monotonic()
                    if (now - last_progress_emit) >= float(
                        self._progress_log_interval_seconds or 0.0
                    ):
                        last_progress_emit = now
                        self._emit_remote_fetch(
                            {
                                "kind": "archive_prefetch",
                                "stage": "progress",
                                "exchange": str(self._ex_id),
                                "symbol": symbol,
                                "completed": int(completed),
                                "total": int(total_days),
                                "pct": int(100 * completed / total_days) if total_days > 0 else 0,
                                "batch": f"{batch[0][0]}..{batch[-1][0]}",
                                "elapsed_s": round(time.monotonic() - start_time, 1),
                            }
                        )
                except Exception:
                    pass

                # Fetch batch in parallel
                tasks = [asyncio.create_task(fetch_single_day(d)) for d in batch]
                try:
                    results = await asyncio.gather(*tasks, return_exceptions=True)
                except BaseException:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise

                # Process results and persist (with deferred index writes)
                batch_had_saves = False
                for i, result in enumerate(results):
                    day_key = batch[i][0]
                    if isinstance(result, Exception):
                        err_type = _format_archive_exc(result)
                        self._log(
                            "warning",
                            "archive_day_failed",
                            symbol=symbol,
                            day=day_key,
                            error_type=err_type,
                        )
                        skipped += 1
                    elif result[2] is not None:
                        err_type = result[2]
                        self._log(
                            "warning",
                            "archive_day_failed",
                            symbol=symbol,
                            day=day_key,
                            error_type=err_type,
                        )
                        skipped += 1
                    elif result[1] is None or result[1].size == 0:
                        self._log("debug", "archive_day_unavailable", symbol=symbol, day=day_key)
                        skipped += 1
                    else:
                        arr = result[1]
                        # Defer index write - we'll flush once at the end of the batch
                        self._persist_batch(
                            symbol,
                            arr,
                            timeframe="1m",
                            merge_cache=True,
                            last_refresh_ms=_utc_now_ms(),
                            defer_index=True,
                        )
                        shard_paths[day_key] = self._shard_path(symbol, day_key, tf="1m")
                        self._log(
                            "debug",  # Changed from info to debug to reduce log noise
                            "archive_day_saved",
                            symbol=symbol,
                            day=day_key,
                            rows=int(arr.size),
                        )
                        completed += 1
                        batch_had_saves = True
                        if on_batch is not None:
                            on_batch(arr)

                batch_elapsed = round(time.monotonic() - batch_start_time, 2)
                if len(batch) > 1:
                    self._log(
                        "debug",
                        "archive_batch_complete",
                        symbol=symbol,
                        batch_size=len(batch),
                        elapsed_s=batch_elapsed,
                    )
                # Preserve every completed day in this batch before raising an
                # expired deadline; no subsequent batch may renew the budget.
                self._remote_fetch_time_remaining()
        except (Exception, asyncio.CancelledError) as exc:
            self._emit_remote_fetch({
                "kind": "archive_prefetch", "stage": "error",
                "exchange": str(self._ex_id), "symbol": symbol,
                "error_type": bounded_exception_type(exc),
                "elapsed_ms": int((time.monotonic() - start_time) * 1000),
            })
            raise
        finally:
            # Successful pages remain restart-visible after timeout/cancellation.
            if completed > 0:
                self.flush_deferred_index(symbol, tf="1m")

        # Log completion summary
        total_elapsed = round(time.monotonic() - start_time, 1)
        self._log(
            "info",
            "archive_prefetch_complete",
            symbol=symbol,
            fetched=completed,
            skipped=skipped,
            total=total_days,
            elapsed_s=total_elapsed,
        )
        self._emit_remote_fetch(
            {
                "kind": "archive_prefetch",
                "stage": "done",
                "exchange": str(self._ex_id),
                "symbol": symbol,
                "fetched": int(completed),
                "skipped": int(skipped),
                "total": int(total_days),
                "elapsed_s": float(total_elapsed),
            }
        )

    async def get_candles_with_resolution_ladder(
        self,
        symbol: str,
        *,
        start_ts: int,
        end_ts: Optional[int] = None,
        strict: bool = False,
        allow_remote_fetch: bool = True,
        fill_internal_gaps: bool = False,
    ) -> CandleResolutionResult:
        """Return exact recent 1m candles with a coarser historical prefix.

        Higher-timeframe candles are read through the same manager and fill the
        older prefix. A boundary bucket requires a complete exact overlap and
        is reconstructed only over its unknown prefix. ``fill_internal_gaps``
        also lets complete coarse buckets fill missing minutes after the first
        exact minute (see ``fetch_candles_with_resolution_ladder``).
        Callers remain responsible for requiring an exact recent 1m suffix when
        their decision contract needs one.
        """
        self._raise_if_shutdown_requested("get_candles_with_resolution_ladder")
        now = self._now_ms()
        latest_finalized = _floor_minute(now) - ONE_MIN_MS
        effective_end = (
            latest_finalized
            if end_ts is None
            else min(_floor_minute(int(end_ts)), latest_finalized)
        )
        effective_start = _floor_minute(int(start_ts))
        if effective_end < effective_start:
            return CandleResolutionResult(
                candles=np.empty((0,), dtype=CANDLE_DTYPE),
                source_counts={},
                failures={},
            )

        exchange_timeframes = getattr(self.exchange, "timeframes", None)
        supported_timeframes = (
            set(exchange_timeframes)
            if isinstance(exchange_timeframes, dict) and exchange_timeframes
            else None
        )

        async def fetch_resolution(*, timeframe: str, start_ts: int, end_ts: int):
            return await self.get_candles(
                symbol,
                start_ts=start_ts,
                end_ts=end_ts,
                strict=strict,
                timeframe=None if timeframe == "1m" else timeframe,
                allow_remote_fetch=allow_remote_fetch,
            )

        return await fetch_candles_with_resolution_ladder(
            fetch_resolution,
            start_ts=effective_start,
            end_ts=effective_end,
            supported_timeframes=supported_timeframes,
            fill_internal_gaps=fill_internal_gaps,
        )

    @ema_timing.timed_async("candles")
    async def get_candles(
        self,
        symbol: str,
        *,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
        max_age_ms: Optional[int] = None,
        strict: bool = False,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        force_refetch_gaps: bool = False,
        fill_leading_gaps: bool = False,
        fill_trailing_gaps: Optional[bool] = None,
        skip_historical_gap_fill: bool = False,
        max_lookback_candles: Optional[int] = None,
        allow_remote_fetch: bool = True,
        allow_provisional_internal_gaps: bool = False,
        standardize: bool = True,
        _synthesized_ts_out: Optional[set[int]] = None,
        _held_hour_turn: Optional[HeldHourTurn] = None,
    ) -> np.ndarray:
        """Return candles in inclusive range [start_ts, end_ts].

        - If `end_ts` is None: floor(now/1m)*1m + 1m
        - If `start_ts` is None: last `default_window_candles` minutes
        - If `end_ts` provided but `start_ts` is None: end_ts - window
        - If `max_age_ms` == 0: force refresh (no-op when exchange is None)
        - Negative `max_age_ms` raises ValueError
        - Applies gap standardization (1m only) unless `standardize=False`.
          For 1m this returns a detached copy of retained source rows, without
          filling gaps or adding a price seed from outside the requested range.
        - If `force_refetch_gaps` is True: clears known minute gaps before fetching
          or bypasses the native higher-timeframe gap retry cooldown.
        - If `fill_leading_gaps` is True: synthesize zero-candles even before the
          first real data point (useful for EMA calculation)
        - If `fill_trailing_gaps` is set: override the default open-tail policy.
          By default, open tails ending at the latest finalized candle are not
          synthesized.
        - If `skip_historical_gap_fill` is True: do not attempt to fetch/fill gaps
          in historical data older than 1 day. Useful for live bot warmup where
          recent data is sufficient and filling old gaps wastes time.
        - If `max_lookback_candles` is set: clamp start_ts so the request spans
          at most that many candles ending at end_ts (per timeframe).
        - If `allow_remote_fetch` is False: serve only local memory/disk data and
          do not call exchange/archive fetchers. This is used for non-critical
          live forager candidates where cache misses should not block trading.
        - If `allow_provisional_internal_gaps` is True: unresolved gaps already
          bounded by later candles may be represented in this returned array by
          non-persistent zero-volume continuity rows only when each gap is no
          wider than `provisional_internal_gap_tolerance_minutes`. Open-ended
          tails retain the separate `fill_trailing_gaps` policy.
        """
        self._raise_if_shutdown_requested("get_candles")
        if max_age_ms is not None and max_age_ms < 0:
            raise ValueError("max_age_ms cannot be negative")

        # When a higher timeframe is requested, fetch it directly from the exchange
        # and bypass the 1m cache/standardization logic.
        out_tf = timeframe or tf
        if out_tf is not None:
            # parse timeframe to ms (bucket size)
            period_ms = _tf_to_ms(out_tf)
            if period_ms > ONE_MIN_MS and (self.exchange is not None or not standardize):
                out_tf = self._normalize_timeframe_arg(out_tf, None)
                now = self._now_ms()
                finalized_end = (int(now) // period_ms) * period_ms - period_ms
                if end_ts is None:
                    end_ts = finalized_end
                else:
                    end_ts = min((int(end_ts) // period_ms) * period_ms, finalized_end)

                if start_ts is None:
                    # default window expressed in number of requested-tf buckets
                    start_ts = int(end_ts) - self.default_window_candles * period_ms
                start_ts = (int(start_ts) // period_ms) * period_ms

                if max_lookback_candles is not None:
                    try:
                        lookback = max(1, int(max_lookback_candles))
                        lookback_start = int(end_ts) - period_ms * (lookback - 1)
                        if int(start_ts) < int(lookback_start):
                            start_ts = int(lookback_start)
                    except Exception:
                        pass

                if start_ts > end_ts:
                    return np.empty((0,), dtype=CANDLE_DTYPE)

                exid = (self._ex_id or "").lower() if isinstance(self._ex_id, str) else ""
                if "hyperliquid" in exid:
                    # The venue's rolling limit applies to this native timeframe.
                    start_ts = max(start_ts, finalized_end - period_ms * (5000 - 1))
                    if start_ts > end_ts:
                        return np.empty((0,), dtype=CANDLE_DTYPE)

                cache_key = (str(out_tf), start_ts, end_ts)
                retry_key = (symbol, out_tf)
                cache = self._tf_range_cache.setdefault(symbol, OrderedDict())
                cached = cache.get(cache_key)
                if cached is None or not cached.signature:
                    directory = self._symbol_dir(symbol, tf=out_tf)
                    paths = tuple(
                        f"{directory}/{day}.npy" for day in self._date_keys_between(start_ts, end_ts)
                    )
                    paths = (self._index_path(symbol, tf=out_tf), *paths)
                else:
                    paths = tuple(identity[0] for identity in cached.signature)
                signature = self._native_files_signature(paths)
                if max_age_ms != 0 and signature is not None and cached is not None and (
                    cached.signature == signature
                ):
                    # Finalized disk coverage remains usable past a positive
                    # max_age_ms when the sources have the same identities.
                    cache.move_to_end(cache_key)
                    return cached.rows.copy()

                def read_native_disk() -> np.ndarray:
                    nonlocal cache
                    self._invalidate_shard_paths_cache(symbol, tf=out_tf)
                    disk = self._load_from_disk(symbol, start_ts, end_ts, timeframe=out_tf)
                    if disk is None:
                        disk = np.empty((0,), dtype=CANDLE_DTYPE)
                    cache = self._tf_range_cache.setdefault(symbol, OrderedDict())
                    day_ms = 24 * 60 * ONE_MIN_MS
                    first_day_start = (start_ts // day_ms) * day_ms
                    last_day_end = (end_ts // day_ms + 1) * day_ms - ONE_MIN_MS
                    for key, (rows, _) in list(cache.items()):
                        tf_key, cached_start, cached_end = key
                        lo = max(first_day_start, cached_start)
                        hi = min(last_day_end, cached_end)
                        if tf_key != out_tf or lo > hi:
                            continue
                        if not np.array_equal(
                            self._slice_ts_range(rows, lo, hi, assume_sorted=True),
                            self._slice_ts_range(disk, lo, hi, assume_sorted=True),
                        ):
                            cache.pop(key)
                            self._invalidate_ema_cache(symbol, timeframe=out_tf, changed_from_ts=lo)
                    return self._slice_ts_range(disk, start_ts, end_ts, assume_sorted=True)

                def remember_native_rows(rows: np.ndarray) -> None:
                    # Preserve a comparison baseline when the read cannot be
                    # certified. Such entries cannot serve warm reads.
                    stable_signature = signature
                    if signature is not None and self._native_files_signature(paths) != signature:
                        stable_signature = None
                    memo_rows = rows.copy()
                    memo_rows.flags.writeable = False
                    cache[cache_key] = _NativeRangeMemo(memo_rows, stable_signature)
                    cache.move_to_end(cache_key)
                    while len(cache) > self._tf_range_cache_cap:
                        cache.popitem(last=False)

                def missing_from(rows: np.ndarray) -> List[Tuple[int, int]]:
                    aligned = rows[rows["ts"] % period_ms == 0]
                    return self._missing_spans_step(aligned, start_ts, end_ts, period_ms)

                tail_only = _held_hour_turn is not None and _held_hour_turn.tail_only

                def plan_spans(missing: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
                    if max_age_ms == 0:
                        return [(start_ts, end_ts)]
                    deferred = [] if strict or force_refetch_gaps else (
                        self._native_deferred_spans(
                            symbol, out_tf, self._now_ms(), first, finalized_end, period_ms,
                            candidate=self._candidate_probe.get() is not None,
                        )
                    )
                    if _held_hour_turn is not None:
                        if tail_only:
                            _held_hour_turn.attempted_start = None
                        elif _held_hour_turn.attempted_start is not None:
                            # Do not repeat the suffix, even if its page was empty.
                            deferred.append((_held_hour_turn.attempted_start, _held_hour_turn.end_ts))
                    fetch_spans = self._missing_fetch_spans(
                        missing or [(start_ts, end_ts)], start_ts, end_ts, period_ms,
                        deferred,
                    )
                    if not tail_only or not fetch_spans:
                        return fetch_spans
                    # A cached end bucket may be just the overlap of an older hole.
                    lo, hi = fetch_spans[-1]
                    if hi != end_ts or not missing or missing[-1][1] != end_ts:
                        return []
                    page_start = max(lo, hi - (self._ohlcv_page_capacity() - 1) * period_ms)
                    _held_hour_turn.attempted_start = page_start
                    return [(page_start, hi)]

                disk_arr = read_native_disk()
                full = self._candle_range_has_full_coverage(disk_arr, start_ts, end_ts, period_ms)
                if max_age_ms != 0 and full:
                    remember_native_rows(disk_arr)
                    return disk_arr
                if not allow_remote_fetch or self.exchange is None:
                    return disk_arr

                missing = missing_from(disk_arr) if max_age_ms != 0 else []
                first = self._earliest_native_candle(symbol, out_tf, disk_arr)
                if not plan_spans(missing):
                    return disk_arr

                async with self._acquire_fetch_lock(symbol, out_tf):
                    locked_signature = self._native_files_signature(paths)
                    if signature is None or signature != locked_signature:
                        signature = locked_signature
                        disk_arr = read_native_disk()
                        if max_age_ms != 0 and self._candle_range_has_full_coverage(
                            disk_arr, start_ts, end_ts, period_ms
                        ):
                            remember_native_rows(disk_arr)
                            return disk_arr
                        missing = missing_from(disk_arr) if max_age_ms != 0 else []
                        first = self._earliest_native_candle(symbol, out_tf, disk_arr)
                    # Another reader can record a cooldown without changing any files.
                    fetch_spans = plan_spans(missing)
                    if not fetch_spans:
                        return disk_arr

                    ema_disk_before = disk_arr
                    persisted_batches = False

                    def _persist_tf_batch(batch: np.ndarray) -> None:
                        nonlocal persisted_batches
                        persisted_batches = True
                        changed = np.ones(batch.size, dtype=bool)
                        if ema_disk_before.size and batch.size:
                            positions = np.searchsorted(ema_disk_before["ts"], batch["ts"])
                            inside = positions < ema_disk_before.size
                            changed[inside] = ema_disk_before[positions[inside]] != batch[inside]
                        self._persist_batch(symbol, batch, timeframe=out_tf)
                        if np.any(changed):
                            self._invalidate_ema_cache(
                                symbol, timeframe=out_tf,
                                changed_from_ts=int(np.min(batch["ts"][changed])),
                            )

                    fetched_ranges = []
                    for span_start, span_end in fetch_spans:
                        poll = _CandlePoll(span_start, span_end + period_ms, False)
                        pagination_options = (
                            {"single_page": True, "retry_pending": True} if tail_only else {}
                        )
                        if not (strict or force_refetch_gaps or max_age_ms == 0):
                            pagination_options["poll"] = poll
                        if (
                            exid == "okx"
                            and period_ms == 60 * ONE_MIN_MS
                            and span_end == finalized_end
                            and not strict
                            and max_age_ms != 0
                            and not disk_arr.size
                        ):
                            pagination_options["seed_cold_okx_hourly_tail"] = True
                        persisted_batches = False
                        try:
                            batch = await self._fetch_ohlcv_paginated(
                                symbol,
                                span_start,
                                span_end + period_ms,
                                timeframe=out_tf,
                                on_batch=_persist_tf_batch,
                                raise_on_partial_empty_page=max_age_ms == 0,
                                **pagination_options,
                            )
                        except TypeError as exc:
                            if (
                                tail_only or exc.__traceback__.tb_next is not None
                                or "unexpected keyword argument" not in str(exc)
                            ):
                                raise
                            batch = await self._fetch_ohlcv_paginated(
                                symbol,
                                span_start,
                                span_end + period_ms,
                                timeframe=out_tf,
                            )
                        batch = self._slice_ts_range(batch, span_start, span_end)
                        if batch.size:
                            if not persisted_batches:
                                _persist_tf_batch(batch)
                            fetched_ranges.append(batch)
                            row_start = (int(batch[0]["ts"]) // period_ms) * period_ms
                            first = min(first, row_start) if first is not None else row_start
                        if poll.rejected:
                            if first is not None and first <= span_start:
                                continue
                        elif poll.checked_until is None or poll.checked_until <= span_start:
                            continue
                        now_ms = self._now_ms()
                        active = [
                            gap for gap in self._native_gap_retries.get(retry_key, ())
                            if max(gap.retry_at, gap.prefix_retry_at) > now_ms
                        ]
                        background = self._candidate_probe.get() is not None
                        if poll.rejected:
                            # With no history, pace the attempted pages like empty
                            # ones. With a basis, only the leading prefix can wait.
                            until = now_ms + _NATIVE_GAP_RETRY_MS
                            end = span_end if first is None else first - period_ms
                            for lo, hi in poll.attempted_parts(span_start, end):
                                active.append(_NativeGapRetry(
                                    lo, hi, until if first is None else now_ms, until, background,
                                ))
                        else:
                            # Keep a late newest bucket with a prior basis immediately
                            # eligible for held reads. Only retry holes on probed pages.
                            rows = self._slice_ts_range(
                                disk_arr, span_start, span_end, assume_sorted=True
                            )
                            if batch.size:
                                rows = self._merge_overwrite(rows, batch)
                            through = self._native_retry_end(first, finalized_end, period_ms)
                            lo, hi = span_start, poll.checked_until - period_ms
                            # A capped held turn can omit the older neighbour.
                            # Let ordinary repair check the leading gap with context.
                            if tail_only and span_start > start_ts and batch.size:
                                lo = max(lo, row_start)
                            # Check the whole attempted page, including any
                            # cached overlap, before clipping the late bucket.
                            credible_prefix = (
                                first is not None
                                and "seed_cold_okx_hourly_tail" not in pagination_options
                                and (
                                    int(batch[-1]["ts"]) == span_end if batch.size
                                    else not self._slice_ts_range(rows, lo, hi).size
                                )
                            )
                            for a, b in self._missing_spans_step(rows, lo, hi, period_ms):
                                b = min(b, through)
                                if b < a:
                                    continue
                                prefix_retry_at = (
                                    now_ms + _NATIVE_PREFIX_RETRY_MS if credible_prefix and b < first else 0
                                )
                                active.append(
                                    _NativeGapRetry(
                                        a, b, now_ms + _NATIVE_GAP_RETRY_MS, prefix_retry_at,
                                        background,
                                    )
                                )
                        self._native_gap_retries[retry_key] = active[-_NATIVE_GAP_RETRY_CAP:]
                    fetched = (
                        np.concatenate(fetched_ranges)
                        if fetched_ranges
                        else np.empty((0,), dtype=CANDLE_DTYPE)
                    )
                    # KuCoin may evict a contradicted sparse placeholder even
                    # when the response had no accepted rows to persist.
                    fetched_signature = self._native_files_signature(paths)
                    if signature is None or signature != fetched_signature:
                        signature = fetched_signature
                        disk_arr = read_native_disk()
                    if fetched.size == 0 and max_age_ms == 0:
                        cache.pop(cache_key, None)
                        return fetched
                    out = self._merge_overwrite(fetched, disk_arr) if fetched.size else disk_arr
                    if self._candle_range_has_full_coverage(disk_arr, start_ts, end_ts, period_ms):
                        remember_native_rows(disk_arr)
                    else:
                        cache.pop(cache_key, None)
                    return out

        # Force refetch: clear known gaps in the requested range
        if force_refetch_gaps:
            # Compute actual range first
            now = self._now_ms()
            eff_end = end_ts if end_ts is not None else _floor_minute(now)
            eff_start = (
                start_ts
                if start_ts is not None
                else (int(eff_end) - self.default_window_candles * ONE_MIN_MS)
            )
            cleared = self.clear_known_gaps(symbol, date_range=(eff_start, eff_end))
            if cleared > 0:
                self._log(
                    "info",
                    "force_refetch_gaps",
                    symbol=symbol,
                    start_ts=eff_start,
                    end_ts=eff_end,
                    gaps_cleared=cleared,
                )

        now = self._now_ms()
        if end_ts is None:
            # Use last completed minute as inclusive end (exclude current in-progress minute)
            end_ts = _floor_minute(now) - ONE_MIN_MS
        else:
            # Clamp to last completed minute
            end_ts = min(_floor_minute(int(end_ts)), _floor_minute(now) - ONE_MIN_MS)

        if start_ts is None:
            start_ts = int(end_ts) - ONE_MIN_MS * self.default_window_candles
        else:
            start_ts = _floor_minute(int(start_ts))

        if max_lookback_candles is not None:
            try:
                lookback = max(1, int(max_lookback_candles))
                lookback_start = int(end_ts) - ONE_MIN_MS * (lookback - 1)
                if int(start_ts) < int(lookback_start):
                    start_ts = int(lookback_start)
            except Exception:
                pass

        if start_ts > end_ts:
            return np.empty((0,), dtype=CANDLE_DTYPE)

        # Optionally refresh if range touches the latest finalized minute
        span_minutes = (end_ts - start_ts) // ONE_MIN_MS
        large_span_threshold = 2 * 24 * 60  # 2 days in minutes
        charged: list[tuple[int, int]] = []
        ordinary = not (strict or force_refetch_gaps or max_age_ms == 0)
        allow_fetch_present = True
        skip_present_fetch_due_to_ttl = False
        skip_initial_refresh_due_to_deferred_prefix = False
        latest_finalized = _floor_minute(now) - ONE_MIN_MS
        if not allow_remote_fetch:
            allow_fetch_present = False
        if allow_fetch_present and end_ts >= latest_finalized and self.exchange is not None:
            last_known_final = 0
            try:
                idx = self._ensure_symbol_index(symbol, tf="1m")
                last_known_final = int(
                    idx.get("meta", {}).get("last_final_ts", 0) or 0
                )
            except Exception:
                last_known_final = 0
            cached_now = self._cache.get(symbol)
            if isinstance(cached_now, np.ndarray) and cached_now.size:
                last_known_final = max(
                    last_known_final,
                    int(np.max(_ensure_dtype(cached_now)["ts"])),
                )
            present_fetch_start = (
                max(int(start_ts), last_known_final + ONE_MIN_MS)
                if last_known_final
                else int(start_ts)
            )
            if present_fetch_start <= int(end_ts):
                adjusted_present_fetch_start = (
                    self._fetch_start_after_deferred_gap_prefix(
                        symbol, present_fetch_start, int(end_ts), now_ms=now
                    )
                )
                if adjusted_present_fetch_start is None:
                    skip_initial_refresh_due_to_deferred_prefix = True
                    self._log(
                        "debug",
                        "known_gap_retry_deferred_present",
                        symbol=symbol,
                        fetch_start=present_fetch_start,
                        end_ts=end_ts,
                    )
                elif adjusted_present_fetch_start > present_fetch_start:
                    skip_initial_refresh_due_to_deferred_prefix = True
                    self._log(
                        "debug",
                        "known_gap_retry_deferred_prefix",
                        symbol=symbol,
                        fetch_start=present_fetch_start,
                        adjusted_fetch_start=adjusted_present_fetch_start,
                        end_ts=end_ts,
                    )
        if allow_fetch_present and end_ts >= latest_finalized and self.exchange is not None:
            # Urgency and forced reads bypass reuse, but their overlap and
            # any subsequent repair still belong to this acquisition.
            refresh_present = partial(
                self.refresh, symbol=symbol, through_ts=end_ts, _charged=charged
            )
            if skip_initial_refresh_due_to_deferred_prefix:
                pass
            elif max_age_ms == 0:
                self._log(
                    "debug",
                    "get_candles_force_refresh",
                    symbol=symbol,
                    end_ts=end_ts,
                )
                await refresh_present(raise_on_partial_empty_page=True)
            elif max_age_ms is not None and max_age_ms > 0:
                idx = self._ensure_symbol_index(symbol)
                last_ref = self._index_timestamp(idx, "last_refresh_ms")
                self._log(
                    "debug",
                    "get_candles_check_refresh",
                    symbol=symbol,
                    end_ts=end_ts,
                    last_refresh_ms=last_ref,
                    last_final_ts=last_known_final,
                    max_age_ms=max_age_ms,
                    now=now,
                )
                need_refresh = (
                    last_ref == 0
                    or (now - last_ref) > int(max_age_ms)
                    or (last_known_final and end_ts - last_known_final > ONE_MIN_MS)
                )
                boundary_refresh = False
                if (
                    last_known_final == latest_finalized - ONE_MIN_MS
                    and self._urgent_minute_symbol(symbol)
                ):
                    ready_ms = latest_finalized + ONE_MIN_MS + _LIVE_1M_FINALIZATION_GRACE_MS
                    if now < ready_ms:
                        need_refresh = False
                    elif last_ref < ready_ms:
                        boundary_refresh = True
                        await refresh_present(skip_if_refreshed_since_ms=ready_ms)
                if need_refresh and not boundary_refresh:
                    await refresh_present(
                        coalesce_empty=ordinary,
                        repair_start=(
                            start_ts if not skip_historical_gap_fill
                            and span_minutes > large_span_threshold else None
                        ),
                    )
                else:
                    # A boundary poll already attempted the missing tail. Keep
                    # the same follow-up policy as a current TTL checkpoint.
                    allow_fetch_present = False
                    skip_present_fetch_due_to_ttl = True

        historical_query_rows = np.empty((0,), dtype=CANDLE_DTYPE)
        historical_batches: List[np.ndarray] = []

        def load_query_rows() -> np.ndarray:
            nonlocal historical_query_rows
            if historical_batches:
                acquired = historical_batches[0]
                if len(historical_batches) > 1:
                    acquired = self._merge_overwrite(
                        acquired, np.concatenate(historical_batches[1:])
                    )
                historical_query_rows = self._merge_overwrite(historical_query_rows, acquired)
                historical_batches.clear()

            # Retention can evict loaded and fetched rows during this query.
            # Preserve those rows locally, with current cache data winning overlaps.
            rows = self._load_from_disk(symbol, start_ts, end_ts, timeframe="1m")
            if rows is None:
                cached = self._cache.get(symbol)
                rows = (
                    _sorted_candle_copy(cached) if cached is not None
                    else np.empty((0,), dtype=CANDLE_DTYPE)
                )
            if historical_query_rows.size:
                return self._merge_overwrite(historical_query_rows, rows)
            return rows

        arr = load_query_rows()
        sub = self._slice_ts_range(arr, start_ts, end_ts)

        # Determine if the requested historical window is fully covered in memory
        def _is_fully_covered(a: np.ndarray, s_ts: int, e_ts: int) -> bool:
            if a.size == 0:
                return False
            expected_len = int((e_ts - s_ts) // ONE_MIN_MS) + 1
            if a.shape[0] != expected_len:
                return False
            if int(a[0]["ts"]) != s_ts or int(a[-1]["ts"]) != e_ts:
                return False
            if expected_len > 1:
                diffs = np.diff(a["ts"].astype(np.int64))
                if int(diffs.max()) != ONE_MIN_MS or int(diffs.min()) != ONE_MIN_MS:
                    return False
            return True

        fully_covered = _is_fully_covered(sub, start_ts, end_ts)
        if skip_present_fetch_due_to_ttl and not fully_covered:
            # TTL says data is fresh, but coverage is incomplete for requested range.
            # Allow present fetch/gap fill to repair real older gaps, but do not
            # defeat TTL for the normal one-candle tail gap seen at minute boundaries.
            allow_fetch_present = True
            try:
                missing_now = self._missing_spans(sub, start_ts, end_ts)
                trailing_one_candle_gap = (
                    len(missing_now) == 1
                    and int(missing_now[0][0]) == int(end_ts)
                    and int(missing_now[0][1]) == int(end_ts)
                    and end_ts >= latest_finalized
                )
                if trailing_one_candle_gap:
                    allow_fetch_present = False
                    self._log(
                        "debug",
                        "ttl_skip_trailing_present_gap",
                        symbol=symbol,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        max_age_ms=max_age_ms,
                        last_refresh_ms=self._get_last_refresh_ms(symbol),
                    )
                else:
                    self._log(
                        "debug",
                        "ttl_bypass_missing_coverage",
                        symbol=symbol,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        max_age_ms=max_age_ms,
                        last_refresh_ms=self._get_last_refresh_ms(symbol),
                        missing_spans=len(missing_now),
                    )
            except Exception:
                allow_fetch_present = True

        # For historical ranges, if we don't have shards for all days yet, fetch
        # exactly the range and persist shards for future calls.
        end_finalized = latest_finalized

        # Large span prefetch: If the request spans more than 2 days and is not fully
        # covered, trigger archive prefetch for the historical portion even if end_ts
        # touches the present. This fixes warmup requests that span 31 days but were
        # previously skipping archive fetch because end_ts == latest_finalized.
        archive_supported = self._archive_supported()
        if not fully_covered and span_minutes > large_span_threshold:
            self._log(
                "debug",
                "large_span_check",
                symbol=symbol,
                exchange_present=self.exchange is not None,
                span_minutes=int(span_minutes),
                fully_covered=fully_covered,
                archive_supported=archive_supported,
                sub_size=sub.size if hasattr(sub, "size") else 0,
            )
        if (
            allow_remote_fetch
            and
            self.exchange is not None
            and span_minutes > large_span_threshold
            and not fully_covered
            and archive_supported
        ):
            # Prefetch archives for the historical portion (up to 2 days ago, since
            # archives typically lag by 1-2 days). Also respect the user's requested
            # end_ts to avoid fetching beyond the requested date range.
            archive_end_ts = min(end_finalized - 2 * 24 * 60 * ONE_MIN_MS, end_ts)
            if start_ts < archive_end_ts:
                self._log(
                    "info",
                    "large_span_archive_prefetch",
                    symbol=symbol,
                    span_minutes=int(span_minutes),
                    start_ts=start_ts,
                    archive_end_ts=archive_end_ts,
                )
                historical_query_rows = arr
                await self._prefetch_archives_for_range(
                    symbol, start_ts, archive_end_ts, on_batch=historical_batches.append
                )
                # Reload from disk after archive fetch
                arr = load_query_rows()
                sub = self._slice_ts_range(arr, start_ts, end_ts) if arr.size else arr
                fully_covered = _is_fully_covered(sub, start_ts, end_ts)

        gap_index = None
        gap_metadata = None

        def current_gap_index():
            nonlocal gap_index, gap_metadata
            # Keep the existing shared-index mtime check. A sibling
            # writer or local persistence replaces the metadata list.
            index = self._ensure_symbol_index(symbol)
            metadata = index["meta"]["known_gaps"]
            if gap_index is None or metadata is not gap_metadata:
                gap_index = _KnownGapIndex(
                    self._normalize_gap_entries(
                        self._gap_records_in_range(index, start_ts, end_ts)
                    )
                )
                gap_metadata = metadata
            return gap_index

        # Treat ranges ending exactly at the latest finalized minute as present-touching
        # for trailing synthesis purposes.  Large warmup windows may still need historical
        # gap fetches, but that must not grant permission to synthesize an unbounded tail.
        historical = end_ts < end_finalized
        # In long live reads the same planner owns every due interval,
        # including a short tail. Respect the one-minute freshness decision.
        plan_gaps = not skip_historical_gap_fill and (
            historical or (allow_fetch_present and span_minutes > large_span_threshold)
        )
        if allow_remote_fetch and self.exchange is not None and plan_gaps:
            if not fully_covered:
                if not historical:
                    self._log(
                        "debug",
                        "large_span_needs_gap_fill",
                        symbol=symbol,
                        span_minutes=int(span_minutes),
                        fully_covered=fully_covered,
                    )
                # Hyperliquid special case: cap lookback to last 5000 minutes
                try:
                    exid = (self._ex_id or "").lower() if isinstance(self._ex_id, str) else ""
                except Exception:
                    exid = ""
                adj_start_ts = start_ts
                if "hyperliquid" in exid:
                    earliest = int(end_finalized - ONE_MIN_MS * (5000 - 1))
                    if adj_start_ts < earliest:
                        gap_end = min(end_ts, earliest - ONE_MIN_MS)
                        if adj_start_ts <= gap_end:
                            self._add_known_gap(symbol, int(adj_start_ts), int(gap_end))
                        adj_start_ts = max(adj_start_ts, earliest)
                if "gateio" in exid:
                    earliest = int(
                        end_finalized - ONE_MIN_MS * (_GATEIO_RECENT_1M_LIMIT_CANDLES - 1)
                    )
                    if adj_start_ts < earliest:
                        gap_end = min(end_ts, earliest - ONE_MIN_MS)
                        if adj_start_ts <= gap_end:
                            self._record_verified_gap(
                                symbol,
                                int(adj_start_ts),
                                int(gap_end),
                                reason=GAP_REASON_NO_ARCHIVE,
                            )
                        if symbol not in self._gateio_recent_window_clip_warned:
                            self._log(
                                "warning",
                                "gateio_ohlcv_recent_window_clipped",
                                symbol=symbol,
                                requested_start_ts=int(start_ts),
                                requested_end_ts=int(end_ts),
                                earliest_fetchable_ts=int(earliest),
                                reason="gateio_public_1m_ohlcv_recent_window",
                            )
                            self._gateio_recent_window_clip_warned.add(symbol)
                        adj_start_ts = max(adj_start_ts, earliest)

                # Skip fetch if all missing spans are already known persistent gaps
                missing_before = self._missing_spans(sub, start_ts, end_ts)

                def fetchable_missing_spans(spans):
                    if not spans:
                        return []
                    deferred = (
                        (int(gap["start_ts"]), int(gap["end_ts"]))
                        for gap in current_gap_index().gaps
                        if not self._should_retry_gap(gap, now_ms=now)
                    )
                    return self._missing_fetch_spans(
                        spans, adj_start_ts, end_ts, ONE_MIN_MS, deferred,
                        overlap=self._record_payload_gaps_as_known,
                        audit_days=max_age_ms == 0,
                        page_capacity=None if max_age_ms == 0 else self._ohlcv_page_capacity(),
                    )

                unknown_missing = fetchable_missing_spans(missing_before)

                if unknown_missing:
                    end_excl = min(end_ts + ONE_MIN_MS, end_finalized + ONE_MIN_MS)
                    if adj_start_ts < end_excl:
                        historical_query_rows = arr
                        async with self._acquire_fetch_lock(symbol, "1m"):
                            arr = load_query_rows()
                            sub = self._slice_ts_range(arr, start_ts, end_ts) if arr.size else arr
                            missing_after = self._missing_spans(sub, start_ts, end_ts)
                            unknown_after = fetchable_missing_spans(missing_after)
                            if unknown_after:
                                # Only attempt archive prefetch for genuinely missing full days.
                                historical_query_rows = arr
                                await self._prefetch_archives_for_range(
                                    symbol, adj_start_ts, end_ts, on_batch=historical_batches.append
                                )
                                arr = load_query_rows()
                                sub = self._slice_ts_range(arr, start_ts, end_ts) if arr.size else arr
                                missing_after = self._missing_spans(sub, start_ts, end_ts)
                                unknown_after = fetchable_missing_spans(missing_after)
                            if unknown_after:
                                historical_query_rows = arr
                                batch_callback_called = False
                                deferred_index_any = False
                                flush_failed_once = False

                                def _persist_hist_batch(batch: np.ndarray) -> None:
                                    nonlocal batch_callback_called, deferred_index_any
                                    batch_callback_called = True
                                    deferred_index_any = True
                                    self._persist_batch(
                                        symbol,
                                        batch,
                                        timeframe="1m",
                                        merge_cache=True,
                                        last_refresh_ms=now,
                                        defer_index=True,
                                    )
                                    historical_batches.append(batch)

                                def _flush_hist_deferred_index() -> None:
                                    nonlocal deferred_index_any, flush_failed_once
                                    if not deferred_index_any:
                                        return
                                    try:
                                        self.flush_deferred_index(symbol, tf="1m")
                                    except (
                                        Exception
                                    ) as exc:  # best-effort; preserve fetch failure policy
                                        if not flush_failed_once:
                                            self._log(
                                                "warning",
                                                "flush_deferred_index_failed",
                                                symbol=symbol,
                                                timeframe="1m",
                                                error_type=bounded_exception_type(exc),
                                            )
                                            flush_failed_once = True
                                    finally:
                                        deferred_index_any = False

                                self._log(
                                    "debug",
                                    "historical_missing_spans",
                                    symbol=symbol,
                                    spans=len(unknown_after),
                                    first_start_ts=int(unknown_after[0][0]),
                                    last_end_ts=int(unknown_after[-1][1]),
                                )

                                authoritative_start_ts = self._get_authoritative_start_ts(symbol)
                                page_ms = self._ohlcv_page_capacity() * ONE_MIN_MS
                                # Protect up to a page of unpublished tail minutes.
                                # A later observed row makes an older hole internal.
                                retry_end = end_ts if historical else end_ts - page_ms
                                if sub.size:
                                    retry_end = max(retry_end, int(sub[-1]["ts"]))
                                pending_tail = []
                                batches = deque(unknown_after)
                                day_ms = 1440 * ONE_MIN_MS
                                while batches:
                                    s2, window_end = batches.popleft()
                                    # Only forced audits paginate across a full UTC day.
                                    boundary = (
                                        (s2 // day_ms + 1) * day_ms if max_age_ms == 0 else s2 + page_ms
                                    )
                                    span_end_excl = min(window_end + ONE_MIN_MS, boundary, end_excl)
                                    if s2 >= span_end_excl:
                                        continue
                                    # An exclusive cursor can return one more real neighbour
                                    # than the conservative page width. Keep that evidence
                                    # only when the neighbour is inside the same due span.
                                    sparse_page = (
                                        self._record_payload_gaps_as_known
                                        and max_age_ms != 0 and span_end_excl <= window_end
                                    )
                                    poll = self._begin_minute_poll(
                                        symbol, s2,
                                        span_end_excl + ONE_MIN_MS if sparse_page else span_end_excl,
                                        ordinary=ordinary and not historical and not sparse_page,
                                        charged=charged,
                                    )
                                    if poll is None:
                                        continue
                                    batch_callback_called = False
                                    try:
                                        fetched = await self._fetch_minute_range(
                                            symbol, poll, _persist_hist_batch,
                                            strict=max_age_ms == 0, single_page=sparse_page,
                                        )
                                        if fetched.size and not batch_callback_called:
                                            _persist_hist_batch(fetched)
                                    finally:
                                        _flush_hist_deferred_index()
                                    # A later timeout must not erase completed work.
                                    # A strict multi-page audit can return empty on its
                                    # first request, without probing the rest of the day.
                                    if not fetched.size:
                                        span_end_excl = min(span_end_excl, s2 + page_ms)
                                    next_start = span_end_excl
                                    if sparse_page and fetched.size and int(fetched[-1]["ts"]) > s2:
                                        # Keep the last real row as overlap on the next page.
                                        next_start = int(fetched[-1]["ts"])
                                        span_end_excl = next_start + ONE_MIN_MS
                                    if span_end_excl <= window_end:
                                        # The only row left may be the cached right neighbour.
                                        context_only = (
                                            sparse_page and span_end_excl == window_end
                                            and self._slice_ts_range(
                                                sub, window_end, window_end, assume_sorted=True
                                            ).size
                                        )
                                        if not context_only:
                                            batches.appendleft((next_start, window_end))
                                    attempted_end = span_end_excl - ONE_MIN_MS
                                    if fetched.size:
                                        if authoritative_start_ts is not None:
                                            authoritative_start_ts = self._get_authoritative_start_ts(symbol)
                                        retry_end = max(retry_end, int(fetched[-1]["ts"]))
                                    # A later page may bound missing minutes left open
                                    # by a previous one. Only the live suffix waits.
                                    pending_tail.extend(poll.attempted_parts(s2, attempted_end))
                                    if pending_tail and pending_tail[0][0] <= retry_end:
                                        self._stamp_unresolved_gap_attempts(
                                            symbol,
                                            [(lo, min(hi, retry_end)) for lo, hi in pending_tail],
                                            fetched, query_rows=sub, charged=charged,
                                            authoritative_start_ts=authoritative_start_ts,
                                        )
                                        pending_tail = [
                                            (max(lo, retry_end + ONE_MIN_MS), hi)
                                            for lo, hi in pending_tail if hi > retry_end
                                        ]
                                    self._finish_minute_poll(symbol, poll)
                                arr = load_query_rows()
                                sub = self._slice_ts_range(arr, start_ts, end_ts) if arr.size else arr

        # A planned read already owns its tail. Forced audits retain the two
        # completion passes. Recheck the same decision after waiting for the lock.
        planned_repair = plan_gaps and max_age_ms != 0
        if self.exchange is not None and allow_fetch_present and not planned_repair:
            end_excl = end_ts + ONE_MIN_MS
            lower_bound = start_ts

            def tail_start() -> Optional[int]:
                if not sub.size and (plan_gaps or (attempt and lower_bound == start_ts)):
                    return None
                first = int(sub[-1]["ts"]) + ONE_MIN_MS if sub.size else start_ts
                if first >= end_excl:
                    return None
                return self._fetch_start_after_deferred_gap_prefix(
                    symbol, max(first, lower_bound), end_ts, now_ms=now
                )

            passes = 0 if plan_gaps else 1
            if not historical:
                passes += 2
            for attempt in range(passes):
                if tail_start() is None:
                    break
                async with self._acquire_fetch_lock(symbol, "1m"):
                    arr = load_query_rows()
                    sub = self._slice_ts_range(arr, start_ts, end_ts)
                    first = tail_start()
                    if first is None:
                        break
                    poll = self._begin_minute_poll(
                        symbol, first, end_excl, ordinary=ordinary and not historical, charged=charged,
                    )
                    if poll is None:
                        break
                    persisted_batches = False

                    def _persist_tail_batch(batch: np.ndarray) -> None:
                        nonlocal persisted_batches
                        batch = self._slice_ts_range(_ensure_dtype(batch), start_ts, end_ts)
                        if batch.size:
                            self._persist_batch(
                                symbol, batch, timeframe="1m", merge_cache=True, last_refresh_ms=now,
                            )
                            persisted_batches = True

                    fetched = await self._fetch_minute_range(
                        symbol, poll, _persist_tail_batch, strict=max_age_ms == 0,
                    )
                    if fetched.size and not persisted_batches:
                        _persist_tail_batch(fetched)
                    self._stamp_minute_poll(symbol, poll, fetched, sub)
                    self._finish_minute_poll(symbol, poll)
                    arr = load_query_rows()
                    sub = self._slice_ts_range(arr, start_ts, end_ts)
                    if poll.ordinary and poll.checked_until is not None:
                        if poll.checked_until >= end_excl:
                            break
                        # Do not repeat an empty forward page. Check the latest
                        # page without charging the overlap or skipped middle.
                        if not fetched.size:
                            lower_bound = max(
                                poll.checked_until, end_excl - self._ohlcv_page_capacity() * ONE_MIN_MS
                            )
                    elif not fetched.size and (attempt or plan_gaps):
                        break

        # Gap-oriented fetch and tagging (present-only): try filling internal
        # gaps once; mark remaining as known gaps. Skip for pure historical
        # windows; those are handled above with known-gap marking.
        if self.exchange is not None and allow_fetch_present and not historical:
            end_current = _floor_minute(now)
            inclusive_end = end_ts if historical else min(end_ts, end_current)
            missing = self._missing_spans(sub, start_ts, inclusive_end)
            if missing:

                # The open suffix belongs to the tail loop. Only unresolved
                # older holes need targeted repair after an ordinary poll.
                if (
                    ordinary and missing[-1][1] == end_ts
                    and not self._urgent_minute_symbol(symbol)
                ):
                    missing.pop()
                attempts = 0
                max_attempts = 10 if self._ccxt_since_exclusive else 3
                checked_gaps = None
                for s, e in missing:
                    if attempts >= max_attempts:
                        break
                    if checked_gaps is None:
                        checked_gaps = current_gap_index()
                    contextual_bounds = self._kucoin_verification_bounds(
                        symbol, sub, s, e, checked_gaps, now_ms=self._now_ms()
                    )
                    if contextual_bounds is None:
                        # Only contextual proof needs another request after planned repair.
                        if planned_repair:
                            continue
                        adjusted_gap_start = (
                            self._fetch_start_after_deferred_gap_prefix(
                                symbol,
                                s,
                                e,
                                now_ms=now,
                                gap_index=checked_gaps,
                            )
                        )
                        if adjusted_gap_start is None:
                            continue
                        fetch_start = int(adjusted_gap_start)
                        end_excl_gap = int(e) + ONE_MIN_MS
                    else:
                        fetch_start = int(contextual_bounds[0])
                        end_excl_gap = int(contextual_bounds[1]) + ONE_MIN_MS
                    # Even an early continue inside the lock must force the
                    # next span to recheck after the possible suspension.
                    checked_gaps = None
                    async with self._acquire_fetch_lock(symbol, "1m"):
                        # Lock acquisition can yield to another coroutine. Never
                        # retain a read-cohort index across that boundary.
                        gap_index = None
                        arr = load_query_rows()
                        sub = self._slice_ts_range(arr, start_ts, end_ts) if arr.size else arr
                        missing_now = self._missing_spans(sub, start_ts, inclusive_end)
                        if not any(
                            ms <= int(s) <= me
                            for ms, me in missing_now
                        ):
                            continue
                        locked_gaps = current_gap_index()
                        contextual_bounds = self._kucoin_verification_bounds(
                            symbol, arr, s, e, locked_gaps, now_ms=self._now_ms()
                        )
                        if contextual_bounds is None:
                            adjusted_gap_start = (
                                self._fetch_start_after_deferred_gap_prefix(
                                    symbol,
                                    s,
                                    e,
                                    now_ms=now,
                                    gap_index=locked_gaps,
                                )
                            )
                            if adjusted_gap_start is None:
                                continue
                            fetch_start = int(adjusted_gap_start)
                            end_excl_gap = int(e) + ONE_MIN_MS
                        else:
                            fetch_start = int(contextual_bounds[0])
                            end_excl_gap = int(contextual_bounds[1]) + ONE_MIN_MS
                        contextual_verified = False
                        persisted_batches = False
                        if contextual_bounds is not None:
                            fetched, contextual_verified = (
                                await self._fetch_kucoin_contextual_gap_page(
                                    symbol,
                                    left_boundary_ts=int(contextual_bounds[0]),
                                    right_boundary_ts=int(contextual_bounds[1]),
                                    gap_start_ts=int(s),
                                    gap_end_ts=int(e),
                                )
                            )
                        else:

                            def _persist_gap_batch(batch: np.ndarray) -> None:
                                nonlocal persisted_batches
                                batch = self._slice_ts_range(
                                    _ensure_dtype(batch), start_ts, end_ts
                                )
                                if not batch.size:
                                    return
                                persisted_batches = True
                                self._persist_batch(
                                    symbol,
                                    batch,
                                    timeframe="1m",
                                    merge_cache=True,
                                    last_refresh_ms=now,
                                )

                            poll = _CandlePoll(fetch_start, end_excl_gap, False, charged=charged)
                            fetched = await self._fetch_minute_range(
                                symbol, poll, _persist_gap_batch, strict=max_age_ms == 0,
                            )
                        gap_index = None
                        attempts += 1
                        fetched = self._slice_ts_range(
                            _ensure_dtype(fetched), start_ts, end_ts
                        )
                        if fetched.size and not persisted_batches:
                            self._persist_batch(
                                symbol,
                                fetched,
                                timeframe="1m",
                                merge_cache=True,
                                last_refresh_ms=now,
                            )
                        if contextual_bounds is None:
                            # A window boundary can hide either neighbour. Use
                            # the original hole for eligibility and the poll for debits.
                            self._stamp_unresolved_gap_attempts(
                                symbol, [(s, e)], fetched, query_rows=sub, charged=charged,
                                poll=poll, require_record=True,
                            )
                        else:
                            if contextual_verified:
                                self._record_verified_gap(
                                    symbol, int(s), int(e)
                                )
                            else:
                                self._defer_kucoin_contextual_gap_retry(
                                    symbol,
                                    int(s),
                                    int(e),
                                    now_ms=now,
                                )
                        if fetched.size:
                            arr = load_query_rows()
                            sub = self._slice_ts_range(
                                arr,
                                start_ts,
                                end_ts,
                                assume_sorted=True,
                            )

        if not standardize:
            # Historical estimators may own their own gap/resolution policy.
            # Preserve the existing fetch/cache path but return only its sparse
            # source observations, never an outside-window carry seed.
            return sub.copy()

        # Standardize gaps: synthesize zero-candles where missing.
        # To help seed forward-fill, include one candle before start_ts if available.
        # This ensures standardize_gaps has a prev_close even if sub starts after start_ts.
        data_for_gaps = sub
        if sub.size == 0 or (sub.size > 0 and int(sub[0]["ts"]) > start_ts):
            full_arr = arr
            if full_arr.size > 0:
                ts_idx = full_arr["ts"].astype(np.int64)
                idx = int(np.searchsorted(ts_idx, start_ts, side="left"))
                if idx > 0:
                    seed_candle = full_arr[idx - 1 : idx]
                    if sub.size > 0:
                        data_for_gaps = np.concatenate([seed_candle, sub])
                    else:
                        data_for_gaps = seed_candle

        trailing_fill = bool(end_ts < latest_finalized)
        if fill_trailing_gaps is not None:
            trailing_fill = bool(fill_trailing_gaps)

        if allow_provisional_internal_gaps:
            excluded_synthetic_ranges = self._oversized_unverified_gap_ranges(
                symbol, start_ts, end_ts, arr
            )
        else:
            excluded_synthetic_ranges = self._unverified_candle_gap_ranges(
                symbol, start_ts, end_ts, rows=arr
            )
        result = self.standardize_gaps(
            data_for_gaps,
            start_ts=start_ts,
            end_ts=end_ts,
            strict=strict,
            fill_leading_gaps=fill_leading_gaps,
            fill_trailing_gaps=trailing_fill,
            assume_sorted=True,
            symbol=symbol,
            excluded_synthetic_ranges=excluded_synthetic_ranges,
            _synthesized_ts_out=_synthesized_ts_out,
        )

        # Log accumulated gap summaries (throttled)
        self._log_persistent_gap_summary()
        self._log_strict_gaps_summary()

        return result

    async def get_latest_completed_close(
        self, symbol: str, max_age_ms: Optional[int] = None
    ) -> float:
        """Return the close of the latest completed 1m candle for `symbol`.

        CandlestickManager is completed-candle-only.  It does not fetch, cache,
        merge, or persist current in-progress candles, and it does not use ticker
        endpoints as live price truth.  Current bid/ask/last belongs in
        MarketSnapshotProvider.
        """
        if max_age_ms is not None and max_age_ms < 0:
            raise ValueError("max_age_ms cannot be negative")
        now = self._now_ms()
        last_final = _floor_minute(now) - ONE_MIN_MS
        if last_final < 0:
            return float("nan")
        got = await self.get_candles(
            symbol,
            start_ts=last_final,
            end_ts=last_final,
            max_age_ms=max_age_ms,
            timeframe=None,
            strict=False,
        )
        if got is None or got.size == 0:
            return float("nan")
        got_sorted = np.sort(_ensure_dtype(got), order="ts")
        if int(got_sorted[-1]["ts"]) > int(last_final):
            raise RuntimeError(
                f"candlestick manager returned in-progress candle for {symbol}: "
                f"ts={int(got_sorted[-1]['ts'])} last_final={int(last_final)}"
            )
        price = float(got_sorted[-1]["c"])
        self._log(
            "debug",
            "get_latest_completed_close",
            symbol=symbol,
            ts=int(got_sorted[-1]["ts"]),
        )
        return price

    async def get_current_close(self, symbol: str, max_age_ms: Optional[int] = None) -> float:
        """Compatibility alias for get_latest_completed_close().

        Live current price truth must use ticker/market snapshots, not
        CandlestickManager.  This method intentionally returns completed-candle
        close only despite its legacy name.
        """
        return await self.get_latest_completed_close(symbol, max_age_ms=max_age_ms)

    def set_current_close(self, symbol: str, price: float, timestamp_ms: int) -> None:
        """Deprecated no-op.

        Current price cache injection belongs to MarketSnapshotProvider.  The
        method is retained to avoid breaking older helpers during the staged
        transition, but CandlestickManager ignores current/in-progress prices.
        """
        self._log(
            "debug",
            "set_current_close_ignored_completed_only",
            symbol=symbol,
            timestamp_ms=int(timestamp_ms),
        )

    def is_rate_limited(self) -> bool:
        """Return True if a global rate-limit backoff is active."""
        return self._rate_limit_until > time.monotonic()

    # ----- EMA helpers -----

    @ema_timing.timed("ema_compute")
    def _ema(self, values: np.ndarray, span: float) -> float:
        """Normalize a bootstrap over up to two spans of completed samples."""
        span = float(span)
        if not math.isfinite(span) or span <= 0.0:
            raise ValueError("EMA span must be finite and greater than zero")
        count = max(1, int(math.ceil(2.0 * span)))
        values = np.asarray(values, dtype=np.float64)[-count:]
        if _RUST_EMA_LAST is not None:
            return float(_RUST_EMA_LAST(np.ascontiguousarray(values), span))
        decay = 1.0 - min(1.0, 2.0 / (span + 1.0))
        numerator = denominator = 0.0
        for value in values:
            if math.isfinite(float(value)):
                numerator = float(value) + decay * numerator
                denominator = 1.0 + decay * denominator
        return numerator / denominator if denominator > 0.0 else float("nan")

    def _ema_series(self, values: np.ndarray, span: float, *, bias_corrected: bool = False) -> np.ndarray:
        """Normalize every prefix for log range, or only the bootstrap for ordinary EMAs."""
        span = float(span)
        if not math.isfinite(span) or span <= 0.0:
            raise ValueError("EMA span must be finite and greater than zero")
        alpha = min(1.0, 2.0 / (span + 1.0))
        decay = 1.0 - alpha
        count = max(1, int(math.ceil(2.0 * span)))
        out = np.empty(len(values), dtype=np.float64)
        numerator = denominator = 0.0
        previous = float("nan")
        for i, value in enumerate(values):
            value = float(value)
            if math.isfinite(value):
                if bias_corrected:
                    numerator = alpha * value + decay * numerator
                    denominator = alpha + decay * denominator
                    previous = numerator / denominator
                elif i < count or not math.isfinite(previous):
                    numerator = value + decay * numerator
                    denominator = 1.0 + decay * denominator
                    previous = numerator / denominator
                else:
                    previous = decay * previous + alpha * value
            out[i] = previous
        return out

    async def _get_candles_tracking_synthetics(
        self, symbol: str, **kwargs
    ) -> Tuple[np.ndarray, Optional[set[int]]]:
        """Call get_candles while capturing the exact timestamps synthesized for this read."""
        synthesized_ts: set[int] = set()
        try:
            arr = await self.get_candles(
                symbol, _synthesized_ts_out=synthesized_ts, **kwargs
            )
            return arr, synthesized_ts
        except TypeError as exc:
            if "_synthesized_ts_out" not in str(exc):
                raise
            arr = await self.get_candles(symbol, **kwargs)
            return arr, None

    def _unverified_synthetic_mask(
        self,
        symbol: str,
        timestamps: np.ndarray,
        *,
        synthesized_ts: Optional[set[int]] = None,
        index: Optional[dict] = None,
    ) -> Optional[np.ndarray]:
        """Return a boolean mask of timestamps synthesized over unverified gaps.

        When ``synthesized_ts`` is supplied from the current ``get_candles`` read,
        it is authoritative regardless of the 7-day cache-invalidation retention
        window or cross-process disk repairs. Verified no-trade gaps
        (GAP_REASON_NO_TRADES) are excluded so their zero rows stay authoritative.
        """
        provisional = (
            synthesized_ts
            if synthesized_ts is not None
            else self._synthetic_timestamps.get(symbol)
        )
        if not provisional or timestamps.size == 0:
            return None
        synth_arr = np.fromiter(provisional, dtype=np.int64, count=len(provisional))
        mask = np.isin(timestamps, synth_arr)
        if not np.any(mask):
            return None
        idx = index if index is not None else self._ensure_symbol_index(symbol)
        lo = int(timestamps[0])
        hi = int(timestamps[-1])
        for gap in self._gap_records_in_range(idx, lo, hi):
            if not isinstance(gap, dict):
                continue
            if str(gap.get("reason", "")) != GAP_REASON_NO_TRADES:
                continue
            try:
                g_start = int(gap["start_ts"])
                g_end = int(gap["end_ts"])
            except (KeyError, TypeError, ValueError):
                continue
            mask &= ~((timestamps >= g_start) & (timestamps <= g_end))
        return mask if np.any(mask) else None

    def _exceeds_unverified_internal_gap_budget(
        self,
        symbol: str,
        timestamps: np.ndarray,
        start_ts: int,
        end_ts: int,
        *,
        synthesized_ts: Optional[set[int]] = None,
        index: Optional[dict] = None,
    ) -> bool:
        """Return True if unverified synthesized minutes in [start_ts, end_ts] exceed 5%."""
        window_mask = (timestamps >= int(start_ts)) & (timestamps <= int(end_ts))
        window_ts = timestamps[window_mask]
        unverified_mask = self._unverified_synthetic_mask(
            symbol, window_ts, synthesized_ts=synthesized_ts, index=index
        )
        if unverified_mask is None:
            return False
        total_candles = max(1, int((int(end_ts) - int(start_ts)) // ONE_MIN_MS) + 1)
        return int(np.count_nonzero(unverified_mask)) > self._max_unverified_gap_minutes(
            total_candles
        )

    @staticmethod
    def _max_unverified_gap_minutes(window_candles: int) -> int:
        if window_candles < 3:
            return 0
        return max(
            1, math.floor(window_candles * PROVISIONAL_INTERNAL_GAP_MAX_MISSING_FRACTION)
        )

    def _ema_from_completed_window(
        self,
        symbol,
        key,
        arr,
        span,
        end_ts,
        now,
        *,
        values=None,
        commit=True,
        synthesized_ts: Optional[set[int]] = None,
    ):
        """Advance a validated scalar from an unchanged completed prefix exactly once."""
        cache = self._ema_cache.setdefault(symbol, {}) if commit else self._ema_cache.get(symbol, {})
        inputs = self._ema_inputs.setdefault(symbol, {}) if commit else self._ema_inputs.get(symbol, {})
        previous = cache.get(key)
        source = inputs.get(key)
        period_ms = int(key[2])
        metric = str(key[0]).split(":")[0]
        bias_corrected = metric == "log_range"
        bias_state = self.__dict__.setdefault("_ema_bias_state", {}) if bias_corrected else None
        state = bias_state.get((symbol, key)) if bias_state is not None else None

        # The batched reader already checked coverage on this load. For a repeat
        # of the exact completed window, skip building metric and suffix arrays.
        # Keep projections, synthetic rows and separately supplied series on
        # their usual paths. History corrections invalidate the scalar itself.
        if (
            commit
            and period_ms == ONE_MIN_MS
            and values is None
            and synthesized_ts is not None
            and not synthesized_ts
            and previous is not None
            and source is not None
            and arr.size
            and previous[1] == end_ts == int(arr[-1]["ts"])
            and math.isfinite(previous[0])
            and (not bias_corrected or state is not None)
            and np.array_equal(source, arr)
        ):
            cache[key] = (previous[0], int(end_ts), int(now))
            return previous[0]

        if arr.size > 1 and str(self.exchange_name).lower() != "fake":
            discontinuities = np.flatnonzero(np.diff(arr["ts"].astype(np.int64)) != period_ms)
            if discontinuities.size:
                offset = int(discontinuities[-1]) + 1
                arr = arr[offset:]
                if values is not None:
                    values = np.asarray(values)[offset:]
        series = self._ema_metric_series(metric, arr) if values is None else values
        # Skip unverified internal-gap synthetic rows for volume/log_range EMAs
        # rather than injecting 0.0 volume or 0.0 log-range. Verified no-trade
        # gaps retain 0.0; close EMAs retain flat carry-forward continuity.
        if (
            period_ms == ONE_MIN_MS
            and metric in {"volume", "qv", "log_range", "forager_log_range"}
            and arr.size > 0
            and str(self.exchange_name or "").lower() != "fake"
        ):
            ts_arr = np.asarray(arr["ts"], dtype=np.int64)
            unverified_mask = self._unverified_synthetic_mask(
                symbol, ts_arr, synthesized_ts=synthesized_ts
            )
            if unverified_mask is not None:
                series = np.array(series, dtype=np.float64, copy=True)
                series[unverified_mask] = np.nan
        samples = np.asarray(series)[-max(1, math.ceil(2 * span)):]
        alpha = min(1.0, 2.0 / (float(span) + 1.0))
        numerator = denominator = 0.0
        value = None
        if previous is not None and source is not None and arr.size and source.size:
            old_value, old_end, _computed = previous
            if math.isfinite(old_value) and int(end_ts) >= old_end:
                old_prefix = source[(source["ts"] >= arr[0]["ts"]) & (source["ts"] <= old_end)]
                prefix = arr[arr["ts"] <= old_end]
                unchanged = (old_prefix.size and prefix.size
                             and (int(end_ts) > old_end or int(arr[0]["ts"]) == int(source[0]["ts"]))
                             and int(prefix[-1]["ts"]) == old_end
                             and np.array_equal(old_prefix, prefix))
                suffix_mask = arr["ts"] > old_end
                suffix_ts = np.asarray(arr["ts"][suffix_mask], dtype=np.int64)
                contiguous = (not suffix_ts.size or
                              (int(suffix_ts[0]) == old_end + period_ms
                               and np.all(np.diff(suffix_ts) == period_ms)))
                if unchanged and contiguous:
                    if bias_corrected:
                        if state is not None:
                            numerator, denominator = state
                            samples = np.asarray(series)[suffix_mask]
                    else:
                        value = float(old_value)
                        for sample in np.asarray(series)[suffix_mask]:
                            if math.isfinite(float(sample)):
                                value = (1.0 - alpha) * value + alpha * float(sample)
        if bias_corrected:
            # Keep short incremental suffixes local. Longer bootstraps reuse
            # the native bias-corrected recurrence over the same masked samples.
            if _RUST_LOG_RANGE_STATE is not None and len(samples) >= 16:
                numerator, denominator = _RUST_LOG_RANGE_STATE(
                    np.ascontiguousarray(samples, dtype=np.float64), alpha, numerator, denominator
                )
            else:
                for sample in samples:
                    if math.isfinite(float(sample)):
                        numerator = alpha * float(sample) + (1.0 - alpha) * numerator
                        denominator = alpha + (1.0 - alpha) * denominator
            value = numerator / denominator if denominator else float("nan")
            if commit and math.isfinite(value):
                self._ema_bias_state[symbol, key] = numerator, denominator
        elif value is None:
            value = float(self._ema(np.asarray(series, dtype=np.float64), span))
        if commit and math.isfinite(value):
            cache[key] = (value, int(end_ts), int(now))
            inputs[key] = arr[-max(1, int(math.ceil(2.0 * span))):].copy()
        return value

    @staticmethod
    def _normalize_spans_by_metric(
        spans_by_metric: Dict[str, Any],
    ) -> Dict[str, List[float]]:
        normalized: Dict[str, List[float]] = {}
        for metric_key, raw_spans in (spans_by_metric or {}).items():
            if raw_spans is None:
                spans_iter = []
            elif isinstance(raw_spans, (int, float)):
                spans_iter = [raw_spans]
            else:
                spans_iter = list(raw_spans)
            spans: List[float] = []
            for raw_span in spans_iter:
                span = float(raw_span)
                if not math.isfinite(span) or span <= 0.0:
                    raise ValueError(
                        f"projected open-tail EMA span must be finite and > 0.0; "
                        f"metric={metric_key} span={raw_span!r}"
                    )
                spans.append(span)
            if spans:
                normalized[str(metric_key)] = sorted(set(spans))
        return normalized

    def _ema_metric_series(self, metric_key: str, arr: np.ndarray) -> np.ndarray:
        if metric_key == "close":
            return np.asarray(arr["c"], dtype=np.float64)
        if metric_key == "volume":
            return np.asarray(arr["bv"], dtype=np.float64)
        if metric_key == "qv":
            return (
                np.asarray(arr["bv"], dtype=np.float64)
                * (
                    np.asarray(arr["h"], dtype=np.float64)
                    + np.asarray(arr["l"], dtype=np.float64)
                    + np.asarray(arr["c"], dtype=np.float64)
                )
                / 3.0
            )
        if metric_key in ("log_range", "forager_log_range"):
            return np.log(
                np.maximum(np.asarray(arr["h"], dtype=np.float64), 1e-12)
                / np.maximum(np.asarray(arr["l"], dtype=np.float64), 1e-12)
            )
        raise KeyError(f"Unknown EMA metric_key {metric_key!r}")

    def _projection_shared_content_signature(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        *,
        timeframe: str,
    ) -> Tuple[Any, ...]:
        """Return content-bearing shared-cache state for a projection window.

        The index is reloaded when another process atomically replaces it.
        Shard checksums and gap coverage affect projection inputs; refresh and
        retry timestamps intentionally do not.
        """
        idx = self._ensure_symbol_index(symbol, timeframe=timeframe)
        shards = idx.get("shards", {})
        shard_state: List[Tuple[Any, ...]] = []
        if isinstance(shards, dict):
            for date_key in self._date_keys_between(start_ts, end_ts):
                shard = shards.get(date_key)
                if not isinstance(shard, dict):
                    continue
                shard_state.append(
                    (
                        str(date_key),
                        shard.get("min_ts"),
                        shard.get("max_ts"),
                        shard.get("count"),
                        shard.get("crc32"),
                    )
                )

        gap_state: List[Tuple[int, int, str]] = []
        known_gaps = idx.get("meta", {}).get("known_gaps", [])
        if isinstance(known_gaps, (list, _PackedGaps)):
            for gap in self._gap_records_in_range(idx, start_ts, end_ts):
                try:
                    if isinstance(gap, dict):
                        gap_start = int(gap.get("start_ts", 0))
                        gap_end = int(gap.get("end_ts", 0))
                        reason = str(gap.get("reason", GAP_REASON_AUTO))
                    elif isinstance(gap, (list, tuple)) and len(gap) >= 2:
                        gap_start = int(gap[0])
                        gap_end = int(gap[1])
                        reason = GAP_REASON_AUTO
                    else:
                        continue
                except Exception:
                    continue
                clipped_start = max(int(start_ts), gap_start)
                clipped_end = min(int(end_ts), gap_end)
                if clipped_start <= clipped_end:
                    gap_state.append((clipped_start, clipped_end, reason))

        return (tuple(shard_state), tuple(sorted(gap_state)))

    def _projection_shard_files_signature(
        self, symbol: str, start_ts: int, end_ts: int, *, timeframe: str
    ) -> Optional[tuple]:
        """Check projection sources even if a shard replaced before its index commit."""
        legacy_paths = self._get_legacy_shard_paths(symbol, timeframe)
        primary_paths = self._shard_paths_cache.get((symbol, timeframe))
        identities = []
        for day in self._date_keys_between(start_ts, end_ts):
            primary = self._shard_path(symbol, day, tf=timeframe)
            for path in (primary, legacy_paths.get(day)):
                if path is None:
                    continue
                try:
                    identities.append(self._disk_file_identity(path))
                except FileNotFoundError:
                    identities.append((path, None))
                except OSError:
                    # The uncached read must also discover any later shards
                    # we could not check after this identity failure.
                    self._invalidate_shard_paths_cache(symbol, tf=timeframe)
                    return None
                else:
                    # A completed shard can exist before it appears in a
                    # shared reader's cached directory listing.
                    if path == primary and primary_paths is not None and day not in primary_paths:
                        self._invalidate_shard_paths_cache(symbol, tf=timeframe)
        return tuple(identities)

    @ema_timing.timed_async("projection")
    async def get_projected_open_tail_ema_metrics(
        self,
        symbol: str,
        spans_by_metric: Dict[str, Any],
        *,
        latest_expected_ts: int,
        last_cached_ts: int,
        max_tail_gap_ms: int,
        timeframe: str = "1m",
    ) -> Dict[str, Dict[float, float]]:
        """Return provisional open-tail EMA metrics without mutating candle/EMA state.

        Projection is intentionally stateless. Real candles and existing bounded
        internal gap synthesis are used first; flat zero-volume rows are appended
        only for the still-open tail of this single read.
        """
        period_ms = _tf_to_ms(timeframe)
        if period_ms != ONE_MIN_MS:
            raise ValueError("open-tail EMA projection currently supports only 1m candles")
        # Read and validate the same canonical shard paths for one-minute aliases.
        timeframe = "1m"
        latest_expected = _floor_minute(int(latest_expected_ts))
        last_cached = _floor_minute(int(last_cached_ts))
        max_tail_gap = int(max_tail_gap_ms)
        if latest_expected < last_cached:
            raise ValueError(
                f"latest_expected_ts must be >= last_cached_ts for open-tail projection: "
                f"latest_expected_ts={latest_expected} last_cached_ts={last_cached}"
            )
        tail_gap_ms = int(max(0, latest_expected - last_cached))
        if max_tail_gap <= 0 or tail_gap_ms > max_tail_gap:
            raise ValueError(
                f"open-tail projection exceeds max_tail_gap_ms: "
                f"tail_gap_ms={tail_gap_ms} max_tail_gap_ms={max_tail_gap}"
            )

        normalized = self._normalize_spans_by_metric(spans_by_metric)
        if not normalized:
            return {}
        max_span = max(span for spans in normalized.values() for span in spans)
        window_candles = max(1, int(math.ceil(2.0 * max_span)))
        start_ts = min(
            int(latest_expected - ONE_MIN_MS * (window_candles - 1)),
            last_cached,
        )
        shared_content_signature = self._projection_shared_content_signature(
            symbol,
            start_ts,
            latest_expected,
            timeframe=timeframe,
        )
        shard_files_signature = self._projection_shard_files_signature(
            symbol, start_ts, latest_expected, timeframe=timeframe
        )
        cache_key = (
            int(latest_expected),
            int(last_cached),
            int(max_tail_gap),
            shared_content_signature,
            shard_files_signature,
            tuple(
                (metric_key, tuple(float(span) for span in spans))
                for metric_key, spans in sorted(normalized.items())
            ),
        )
        projection_cache = self._projected_open_tail_ema_cache.setdefault(
            symbol, OrderedDict()
        )
        cached = projection_cache.get(cache_key) if shard_files_signature is not None else None
        if cached is not None:
            projection_cache.move_to_end(cache_key)
            return {
                metric_key: dict(values)
                for metric_key, values in cached.items()
            }
        before_cache_keys = set(self._ema_cache.get(symbol, {}).keys())
        before_synthetic = set(self._synthetic_timestamps.get(symbol, set()))
        arr, synthesized_ts = await self._get_candles_tracking_synthetics(
            symbol,
            start_ts=start_ts,
            end_ts=latest_expected,
            max_age_ms=None,
            timeframe=timeframe,
            allow_remote_fetch=False,
            # Only this projection may fill the tail, even if a minute rolled
            # over since the caller captured latest_expected.
            fill_trailing_gaps=False,
            allow_provisional_internal_gaps=True,
        )
        # get_candles may legitimately record bounded internal synthetic gaps.
        # Projection itself must not write EMA cache entries or open-tail synthetic timestamps.
        if symbol in self._ema_cache:
            after_cache_keys = set(self._ema_cache.get(symbol, {}).keys())
            if after_cache_keys != before_cache_keys:
                self._ema_cache[symbol] = {
                    key: self._ema_cache[symbol][key]
                    for key in before_cache_keys
                    if key in self._ema_cache[symbol]
                }
        projected_open_tail: List[int] = []
        if arr.size == 0:
            raise RuntimeError(
                f"open-tail projection unavailable for {symbol}: no local candles "
                f"start_ts={start_ts} latest_expected_ts={latest_expected}"
            )
        arr = np.sort(_ensure_dtype(arr), order="ts")
        newest_ts = int(arr[-1]["ts"])
        if newest_ts > latest_expected:
            arr = self._slice_ts_range(arr, start_ts, latest_expected, assume_sorted=True)
            if arr.size == 0:
                raise RuntimeError(
                    f"open-tail projection unavailable for {symbol}: no candles after range clamp"
                )
            newest_ts = int(arr[-1]["ts"])
        if newest_ts < last_cached:
            raise RuntimeError(
                f"open-tail projection unavailable for {symbol}: "
                f"authoritative tail anchor missing last_cached_ts={last_cached} "
                f"newest_ts={newest_ts}"
            )
        if newest_ts < latest_expected:
            prev_close = float(arr[-1]["c"])
            rows = []
            for ts in range(newest_ts + ONE_MIN_MS, latest_expected + ONE_MIN_MS, ONE_MIN_MS):
                rows.append((int(ts), prev_close, prev_close, prev_close, prev_close, 0.0))
                projected_open_tail.append(int(ts))
            if rows:
                arr = np.concatenate([arr, np.array(rows, dtype=CANDLE_DTYPE)])

        if projected_open_tail:
            current_synthetic = set(self._synthetic_timestamps.get(symbol, set()))
            self._synthetic_timestamps[symbol] = current_synthetic - set(projected_open_tail)
            if not self._synthetic_timestamps[symbol]:
                self._synthetic_timestamps.pop(symbol, None)
        elif before_synthetic and symbol not in self._synthetic_timestamps:
            self._synthetic_timestamps[symbol] = before_synthetic

        out: Dict[str, Dict[float, float]] = {}
        # Appended tail rows cover the permitted delay. Only internal rows
        # synthesized by get_candles count against the ordinary gap budget.
        # All windows end together, so a hole in the shortest affects every
        # span. Preserve the projection error only for that shared failure.
        windows = {math.ceil(span) for spans in normalized.values() for span in spans}
        shortest = min(windows)
        index = self._ensure_symbol_index(symbol) if self.exchange_name != "fake" else None
        covered = {
            width: self._ema_window_has_required_coverage(
                arr,
                latest_expected - period_ms * (width - 1),
                latest_expected,
                symbol=symbol,
                timeframe=timeframe,
                index=index,
                synthesized_ts=synthesized_ts,
                raise_on_uncovered_gap=width == shortest,
            )
            for width in windows
        }
        for metric_key, spans in normalized.items():
            series = self._ema_metric_series(metric_key, arr)
            metric_out: Dict[float, float] = {}
            for span in spans:
                if not covered[math.ceil(span)]:
                    metric_out[span] = float("nan")
                    continue
                span_candles = math.ceil(2.0 * span)
                key = (metric_key, float(span), str(period_ms))
                metric_out[span] = self._ema_from_completed_window(
                    symbol,
                    key,
                    arr[-span_candles:],
                    span,
                    latest_expected,
                    self._now_ms(),
                    values=series[-span_candles:],
                    commit=False,
                    synthesized_ts=synthesized_ts,
                )
            out[metric_key] = metric_out
        if shard_files_signature is not None:
            projection_cache[cache_key] = {
                metric_key: dict(values) for metric_key, values in out.items()
            }
            projection_cache.move_to_end(cache_key)
            while len(projection_cache) > self._projected_open_tail_ema_cache_cap:
                projection_cache.popitem(last=False)
        return out

    async def get_latest_cached_ema_metrics(
        self,
        symbol: str,
        spans_by_metric: Dict[str, Any],
        *,
        max_staleness_ms: Optional[int],
        window_candles: Optional[int] = None,
        timeframe: str = "1m",
    ) -> Dict[str, float]:
        """Return EMA metrics ending at the newest locally cached completed candle.

        This is for non-critical live candidate ranking where callers may carry
        forward qv/log-range EMAs through a bounded unknown stale tail. It never
        fetches remote candles and never appends synthetic tail rows.
        """
        normalized = self._normalize_spans_by_metric(spans_by_metric)
        nested = await self.get_latest_cached_ema_metric_spans(
            symbol,
            normalized,
            max_staleness_ms=max_staleness_ms,
            window_candles=window_candles,
            timeframe=timeframe,
        )
        # Preserve the legacy one-value-per-metric API.  Callers historically
        # supplied one span for each metric; if several are supplied, the
        # largest normalized span retains the prior overwrite behavior.
        out: Dict[str, float] = {}
        for metric_key, spans in normalized.items():
            metric_values = nested.get(metric_key, {})
            for span in spans:
                if span in metric_values:
                    out[str(metric_key)] = float(metric_values[span])
        return out

    async def get_latest_cached_ema_metric_spans(
        self,
        symbol: str,
        spans_by_metric: Dict[str, Any],
        *,
        max_staleness_ms: Optional[int],
        window_candles: Optional[int] = None,
        timeframe: str = "1m",
    ) -> Dict[str, Dict[float, float]]:
        """Return cache-only EMA values for multiple metrics and spans in one load."""
        period_ms = _tf_to_ms(timeframe)
        normalized = self._normalize_spans_by_metric(spans_by_metric)
        if not normalized:
            return {}
        last_cached = int(
            self.get_last_final_ts(symbol, timeframe=timeframe) or 0
        )
        last_cached = (last_cached // period_ms) * period_ms
        if last_cached <= 0:
            return {}
        latest_expected = (int(self._now_ms()) // period_ms) * period_ms - period_ms
        stale_tail_ms = max(0, int(latest_expected) - int(last_cached))
        if (
            max_staleness_ms is not None
            and int(max_staleness_ms) >= 0
            and stale_tail_ms > int(max_staleness_ms)
        ):
            return {}
        max_span = max(span for spans in normalized.values() for span in spans)
        max_candles = max(1, int(math.ceil(2.0 * max_span)))
        if window_candles is not None:
            try:
                max_candles = max(max_candles, int(window_candles))
            except Exception:
                pass
        start_ts = int(last_cached - period_ms * (max_candles - 1))
        raw, synthesized_ts = await self._get_candles_tracking_synthetics(
            symbol,
            start_ts=start_ts,
            end_ts=int(last_cached),
            max_age_ms=None,
            strict=False,
            timeframe=timeframe,
            max_lookback_candles=max_candles,
            fill_trailing_gaps=False,
            allow_remote_fetch=False,
            allow_provisional_internal_gaps=True,
        )
        if raw.size == 0:
            return {}

        is_fake = str(self.exchange_name or "").lower() == "fake"
        index = (
            self._ensure_symbol_index(symbol)
            if period_ms == ONE_MIN_MS and not is_fake
            else None
        )
        out: Dict[str, Dict[float, float]] = {
            metric_key: {} for metric_key in normalized
        }
        for metric_key, spans in normalized.items():
            for span in spans:
                span_candles = max(1, int(math.ceil(2.0 * span)))
                metric_start_ts = int(last_cached - period_ms * (span_candles - 1))
                tail = self._slice_ts_range(
                    raw, metric_start_ts, int(last_cached), assume_sorted=True
                )
                req_start = int(last_cached - period_ms * (max(1, int(math.ceil(span))) - 1))
                if tail.size == 0:
                    continue
                if period_ms == ONE_MIN_MS and not is_fake:
                    if (
                        int(tail[0]["ts"]) > req_start
                        or not self._ema_window_has_required_coverage(
                            tail,
                            req_start,
                            int(last_cached),
                            symbol=symbol,
                            timeframe=timeframe,
                            index=index,
                            synthesized_ts=synthesized_ts,
                        )
                    ):
                        continue
                elif not candle_range_has_full_coverage(
                    tail,
                    req_start,
                    int(last_cached),
                    timeframe=timeframe,
                ):
                    continue
                series = self._ema_metric_series(metric_key, tail)
                if series.shape[0] == 0:
                    continue
                key = (f"{metric_key}:cached", float(span), str(period_ms))
                val = self._ema_from_completed_window(
                    symbol,
                    key,
                    tail,
                    span,
                    last_cached,
                    self._now_ms(),
                    values=series,
                    synthesized_ts=synthesized_ts,
                )
                if math.isfinite(val):
                    out[str(metric_key)][float(span)] = val
        return out

    async def _latest_finalized_range(
        self, span: float, *, period_ms: int = ONE_MIN_MS
    ) -> Tuple[int, int]:
        span_candles = max(1, int(math.ceil(2.0 * float(span))))
        now = self._now_ms()
        # Align to timeframe buckets and exclude current in-progress bucket
        end_floor = (int(now) // int(period_ms)) * int(period_ms)
        end_ts = int(end_floor - period_ms)
        start_ts = int(end_ts - period_ms * (span_candles - 1))
        return start_ts, end_ts

    def _ema_window_has_expected_tail(self, arr: np.ndarray, end_ts: int) -> bool:
        if not isinstance(arr, np.ndarray) or arr.size == 0:
            return False
        try:
            timestamps = np.asarray(arr["ts"], dtype=np.int64)
        except (KeyError, TypeError, ValueError):
            return False
        return bool(np.any(timestamps == int(end_ts)))

    def _ema_window_has_required_coverage(
        self,
        arr: np.ndarray,
        start_ts: int,
        end_ts: int,
        *,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        index: Optional[dict] = None,
        synthesized_ts: Optional[set[int]] = None,
        raise_on_uncovered_gap: bool = False,
    ) -> bool:
        # WEEX's recent endpoint silently tail-anchors a 1,000-row response.
        # Requiring the whole window prevents a truncated warmup from looking
        # like a valid long-span EMA while preserving the established sparse
        # leading-history contract for other exchanges.
        period_ms = _tf_to_ms(timeframe if timeframe is not None else tf)
        if (
            period_ms == ONE_MIN_MS
            and symbol is not None
            and str(self.exchange_name or "").lower() != "fake"
        ):
            timestamps = np.asarray(arr["ts"], dtype=np.int64)
            # RAM can contain a real neighbour outside this slice. The query
            # can also contain older disk rows evicted by RAM retention.
            gaps = self._unverified_candle_gap_ranges(symbol, start_ts, end_ts, index=index)
            gaps.extend(
                (max(start_ts, lo), min(end_ts, hi))
                for lo, hi in self._unverified_internal_candle_gaps(
                    symbol, start_ts, end_ts, index=index, rows=arr
                )
            )
            for gap_start, gap_end in gaps:
                mask = (timestamps >= int(gap_start)) & (timestamps <= int(gap_end))
                if not self._candle_range_has_full_coverage(
                    arr[mask],
                    int(gap_start),
                    int(gap_end),
                    ONE_MIN_MS,
                ):
                    if raise_on_uncovered_gap:
                        raise RuntimeError(
                            f"open-tail projection unavailable for {symbol}: "
                            "unverified internal candle gap"
                        )
                    return False
            # Enforce bounded total unverified missing fraction across the
            # required window so many small gaps cannot accumulate into an
            # arbitrary outage.
            if self._exceeds_unverified_internal_gap_budget(
                symbol,
                timestamps,
                start_ts,
                end_ts,
                synthesized_ts=synthesized_ts,
                index=index,
            ):
                return False
        exid = str(self._ex_id or "").lower()
        if "weex" not in exid:
            return self._ema_window_has_expected_tail(arr, end_ts)
        return candle_range_has_full_coverage(
            arr, start_ts, end_ts, timeframe=timeframe, tf=tf
        )

    def _candle_range_has_full_coverage(
        self,
        arr: np.ndarray,
        start_ts: int,
        end_ts: int,
        period_ms: int,
    ) -> bool:
        """Return whether candles cover every requested bucket exactly once."""
        if not isinstance(arr, np.ndarray) or arr.size == 0 or period_ms <= 0:
            return False
        try:
            timestamps = np.unique(np.asarray(arr["ts"], dtype=np.int64))
        except (KeyError, TypeError, ValueError):
            return False
        timestamps = timestamps[(timestamps >= int(start_ts)) & (timestamps <= int(end_ts))]
        expected_len = int((int(end_ts) - int(start_ts)) // int(period_ms)) + 1
        if (
            expected_len <= 0
            or timestamps.size != expected_len
            or int(timestamps[0]) != int(start_ts)
            or int(timestamps[-1]) != int(end_ts)
        ):
            return False
        return bool(
            expected_len == 1
            or np.all(np.diff(timestamps) == int(period_ms))
        )

    def candle_range_has_full_coverage(
        self,
        arr: np.ndarray,
        start_ts: int,
        end_ts: int,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
    ) -> bool:
        return candle_range_has_full_coverage(
            arr,
            start_ts,
            end_ts,
            timeframe=timeframe,
            tf=tf,
        )

    def ema_spans_use_provisional_internal_gap(
        self,
        symbol: str,
        spans: Iterable[float],
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        end_ts: Optional[int] = None,
    ) -> bool:
        """Whether current EMA windows use bounded unresolved-gap continuity.

        This derives consumption from canonical gap and candle state on demand;
        it does not retain per-span fallback provenance.
        """
        period_ms = _tf_to_ms(timeframe if timeframe is not None else tf)
        tolerance_ms = int(
            self.provisional_internal_gap_tolerance_minutes * ONE_MIN_MS
        )
        if period_ms != ONE_MIN_MS or tolerance_ms <= 0:
            return False
        normalized_spans = {
            float(span)
            for span in spans
            if math.isfinite(float(span)) and float(span) > 0.0
        }
        if not normalized_spans:
            return False
        if end_ts is None:
            resolved_end_ts = (
                (int(self._now_ms()) // int(period_ms)) * int(period_ms)
                - int(period_ms)
            )
        else:
            resolved_end_ts = (int(end_ts) // int(period_ms)) * int(period_ms)
        start_ts = int(
            resolved_end_ts
            - period_ms
            * (max(1, int(math.ceil(max(normalized_spans)))) - 1)
        )
        last_final_ts = int(self.get_last_final_ts(symbol) or 0)
        cached = self._cache.get(symbol)
        if isinstance(cached, np.ndarray) and cached.size > 0:
            last_final_ts = max(
                last_final_ts,
                int(np.max(np.asarray(cached["ts"], dtype=np.int64))),
            )
        for gap_start, gap_end in self._unverified_uncovered_gap_ranges(
            symbol,
            start_ts,
            resolved_end_ts,
        ):
            gap_width_ms = int(gap_end) - int(gap_start) + ONE_MIN_MS
            if gap_width_ms <= tolerance_ms and int(gap_end) < last_final_ts:
                return True
        return False

    async def get_latest_ema_close(
        self,
        symbol: str,
        span: float,
        max_age_ms: Optional[int] = None,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        allow_remote_fetch: bool = True,
        allow_provisional_internal_gaps: bool = True,
    ) -> float:
        """Return the completed-close EMA with bounded bootstrap and cached continuation.

        Supports higher timeframe via `tf`/`timeframe`.
        """
        out_tf = timeframe if timeframe is not None else tf
        period_ms = _tf_to_ms(out_tf)
        start_ts, end_ts = await self._latest_finalized_range(span, period_ms=period_ms)
        # Revalidate completed source rows; TTL controls candle I/O freshness only.
        now = self._now_ms()
        tf_key = str(period_ms)
        cache_metric_key = (
            "close" if allow_provisional_internal_gaps else "close:strict"
        )
        key = (cache_metric_key, float(span), tf_key)
        cache = self._ema_cache.setdefault(symbol, {})
        arr, synthesized_ts = await self._get_candles_tracking_synthetics(
            symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            max_age_ms=max_age_ms,
            timeframe=out_tf,
            allow_remote_fetch=allow_remote_fetch,
            fill_trailing_gaps=False,
            allow_provisional_internal_gaps=allow_provisional_internal_gaps,
        )
        if arr.size == 0:
            return float("nan")
        required_start = int(end_ts - period_ms * (max(1, int(math.ceil(span))) - 1))
        if not self._ema_window_has_required_coverage(
            arr,
            required_start,
            end_ts,
            symbol=symbol,
            timeframe=out_tf,
            synthesized_ts=synthesized_ts,
        ):
            return float("nan")
        if period_ms > ONE_MIN_MS and not self._candle_range_has_full_coverage(
            arr, required_start, end_ts, period_ms
        ):
            return float("nan")
        closes = np.asarray(arr["c"], dtype=np.float64)
        res = self._ema_from_completed_window(
            symbol,
            key,
            arr,
            span,
            end_ts,
            now,
            values=closes,
            synthesized_ts=synthesized_ts,
        )
        return res

    async def get_ema_bounds(
        self,
        symbol: str,
        span_0: float,
        span_1: float,
        max_age_ms: Optional[int] = None,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
    ) -> Tuple[float, float]:
        """Return (lower, upper) bounds from EMAs at spans {span_0, span_1, span_2}.

        span_2 = sqrt(span_0 * span_1). Spans are treated as floats (no rounding),
        matching the canonical EMA-alpha formulation `2/(span+1)`.
        Forwards timeframe and TTL to get_latest_ema_close and computes the three EMAs concurrently.
        """
        from math import isfinite

        s2 = (float(span_0) * float(span_1)) ** 0.5
        e0, e1, e2 = await asyncio.gather(
            self.get_latest_ema_close(
                symbol, span_0, max_age_ms=max_age_ms, timeframe=timeframe, tf=tf
            ),
            self.get_latest_ema_close(
                symbol, span_1, max_age_ms=max_age_ms, timeframe=timeframe, tf=tf
            ),
            self.get_latest_ema_close(symbol, s2, max_age_ms=max_age_ms, timeframe=timeframe, tf=tf),
        )
        vals = [e for e in (e0, e1, e2) if isinstance(e, (int, float)) and isfinite(float(e))]
        if not vals:
            nan = float("nan")
            return nan, nan
        return float(min(vals)), float(max(vals))

    async def get_last_prices(self, symbols: List[str], max_age_ms: int = 10_000) -> Dict[str, float]:
        """Return latest completed-candle close per symbol.

        This is a completed-candle helper, not live price truth.  Callers that
        need current bid/ask/last should use MarketSnapshotProvider.
        """
        out: Dict[str, float] = {}
        if not symbols:
            return out

        ordered_symbols = list(dict.fromkeys(symbols))

        async def one(sym: str) -> float:
            try:
                val = await self.get_latest_completed_close(sym, max_age_ms=max_age_ms)
                return float(val) if isinstance(val, (int, float)) else 0.0
            except Exception as exc:
                self._log(
                    "debug",
                    "get_last_prices_completed_close_failed",
                    symbol=sym,
                    error_type=bounded_exception_type(exc),
                )
                return 0.0

        tasks = {s: asyncio.create_task(one(s)) for s in ordered_symbols}
        for s, t in tasks.items():
            out[s] = await t
        return out

    async def get_ema_bounds_many(
        self,
        items: List[Tuple[str, float, float]],
        *,
        max_age_ms: Optional[int] = 60_000,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
    ) -> Dict[str, Tuple[float, float]]:
        """Return EMA bounds per symbol for a list of (symbol, span_0, span_1).

        Returns mapping symbol -> (lower, upper), using get_ema_bounds per symbol.
        """
        out: Dict[str, Tuple[float, float]] = {}
        if not items:
            return out

        async def one(sym: str, s0: float, s1: float) -> Tuple[float, float]:
            try:
                lo, hi = await self.get_ema_bounds(
                    sym, s0, s1, max_age_ms=max_age_ms, timeframe=timeframe, tf=tf
                )
                lo = float(lo) if isinstance(lo, (int, float)) else float("nan")
                hi = float(hi) if isinstance(hi, (int, float)) else float("nan")
                if not (np.isfinite(lo) and np.isfinite(hi)):
                    return (0.0, 0.0)
                return (lo, hi)
            except Exception:
                return (0.0, 0.0)

        tasks = {sym: asyncio.create_task(one(sym, s0, s1)) for (sym, s0, s1) in items}
        for sym, t in tasks.items():
            out[sym] = await t
        return out

    async def get_latest_ema_log_range_many(
        self,
        items: List[Tuple[str, float]],
        *,
        max_age_ms: Optional[int] = 600_000,
        timeframe: Optional[str] = None,
        tf: Optional[str] = "1h",
    ) -> Dict[str, float]:
        """Return latest log-range EMA for each (symbol, span) pair.

        Each span is interpreted in candle units of the provided timeframe (`tf` defaults to 1h).
        Returns 0.0 on failures or non-finite results.
        """
        out: Dict[str, float] = {}
        if not items:
            return out

        async def one(sym: str, span: float) -> float:
            try:
                val = await self.get_latest_ema_log_range(
                    sym,
                    span,
                    max_age_ms=max_age_ms,
                    timeframe=timeframe,
                    tf=tf,
                )
                return float(val) if np.isfinite(val) else 0.0
            except Exception:
                return 0.0

        tasks = {sym: asyncio.create_task(one(sym, span)) for (sym, span) in items}
        for sym, t in tasks.items():
            out[sym] = await t
        return out

    async def get_latest_ema_volume(
        self,
        symbol: str,
        span: float,
        max_age_ms: Optional[int] = None,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        allow_remote_fetch: bool = True,
        allow_provisional_internal_gaps: Optional[bool] = None,
    ) -> float:
        return await self._get_latest_ema_generic(
            symbol,
            span,
            max_age_ms,
            timeframe,
            tf=tf,
            allow_remote_fetch=allow_remote_fetch,
            allow_provisional_internal_gaps=allow_provisional_internal_gaps,
            metric_key="volume",
            series_fn=lambda a: np.asarray(a["bv"], dtype=np.float64),
        )

    async def get_latest_ema_quote_volume(
        self,
        symbol: str,
        span: float,
        max_age_ms: Optional[int] = None,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        allow_remote_fetch: bool = True,
        allow_provisional_internal_gaps: Optional[bool] = None,
    ) -> float:
        """Return the completed quote-volume EMA with bounded bootstrap and continuation.

        Quote volume per candle is approximated as base_volume * typical_price,
        where typical_price = (high + low + close) / 3. This is a common
        approximation when trade-level VWAP is not available.
        """
        return await self._get_latest_ema_generic(
            symbol,
            span,
            max_age_ms,
            timeframe,
            tf=tf,
            allow_remote_fetch=allow_remote_fetch,
            allow_provisional_internal_gaps=allow_provisional_internal_gaps,
            metric_key="qv",
            series_fn=lambda a: (
                np.asarray(a["bv"], dtype=np.float64)
                * (
                    np.asarray(a["h"], dtype=np.float64)
                    + np.asarray(a["l"], dtype=np.float64)
                    + np.asarray(a["c"], dtype=np.float64)
                )
                / 3.0
            ),
        )

    async def _get_latest_ema_generic(
        self,
        symbol: str,
        span: float,
        max_age_ms: Optional[int],
        timeframe: Optional[str],
        *,
        tf: Optional[str] = None,
        allow_remote_fetch: bool = True,
        allow_provisional_internal_gaps: Optional[bool] = None,
        metric_key: str,
        series_fn,
    ) -> float:
        """Shared implementation for EMA helpers over a derived series.

        series_fn: callable taking the candles ndarray and returning a 1-D float64 series.
        metric_key: short key used in EMA cache to distinguish metrics (e.g., 'volume', 'qv').
        """
        out_tf = timeframe if timeframe is not None else tf
        period_ms = _tf_to_ms(out_tf)
        start_ts, end_ts = await self._latest_finalized_range(span, period_ms=period_ms)
        now = self._now_ms()
        tf_key = str(period_ms)
        if allow_provisional_internal_gaps is None:
            allow_provisional_internal_gaps = True
        cache_metric_key = (
            metric_key
            if allow_provisional_internal_gaps
            else f"{metric_key}:strict"
        )
        key = (cache_metric_key, float(span), tf_key)
        cache = self._ema_cache.setdefault(symbol, {})
        arr, synthesized_ts = await self._get_candles_tracking_synthetics(
            symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            max_age_ms=max_age_ms,
            timeframe=out_tf,
            allow_remote_fetch=allow_remote_fetch,
            fill_trailing_gaps=False,
            allow_provisional_internal_gaps=allow_provisional_internal_gaps,
        )
        if arr.size == 0:
            return float("nan")
        required_start = int(end_ts - period_ms * (max(1, int(math.ceil(span))) - 1))
        if not self._ema_window_has_required_coverage(
            arr,
            required_start,
            end_ts,
            symbol=symbol,
            timeframe=out_tf,
            synthesized_ts=synthesized_ts,
        ):
            return float("nan")
        if period_ms > ONE_MIN_MS and not self._candle_range_has_full_coverage(
            arr, required_start, end_ts, period_ms
        ):
            return float("nan")
        series = series_fn(arr)
        res = self._ema_from_completed_window(
            symbol,
            key,
            arr,
            span,
            end_ts,
            now,
            values=series,
            synthesized_ts=synthesized_ts,
        )
        return res

    async def get_latest_ema_metrics(
        self,
        symbol: str,
        spans_by_metric: Dict[str, float],
        max_age_ms: Optional[int] = None,
        *,
        window_candles: Optional[int] = None,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
    ) -> Dict[str, float]:
        """Compute multiple latest-EMA metrics with a single candles fetch.

        This is the strict completed-candle path used by forager ranking. It:
        - Uses a single `get_candles()` call for the largest requested span.
        - Requires authoritative or verified-zero coverage across every metric window.
        - Keeps its cache entries separate from provisional active-strategy values.
        """
        out: Dict[str, float] = {}
        if not spans_by_metric:
            return out

        out_tf = timeframe if timeframe is not None else tf
        period_ms = _tf_to_ms(out_tf)
        # Use the largest span to fetch a superset window.
        max_span = max(float(s) for s in spans_by_metric.values())
        max_candles = max(1, int(math.ceil(2.0 * max_span)))
        start_ts, end_ts = await self._latest_finalized_range(max_span, period_ms=period_ms)
        if window_candles is not None:
            try:
                lookback = max(1, int(window_candles))
                start_ts = int(end_ts - period_ms * (lookback - 1))
            except Exception:
                pass
        now = self._now_ms()
        tf_key = str(period_ms)

        # No early cache return: every metric is revalidated against the current
        # window and `_ema_from_completed_window` reuses cached state only from
        # an unchanged completed prefix.
        self._ema_cache.setdefault(symbol, {})
        missing: List[str] = []
        for metric_key in spans_by_metric:
            missing.append(str(metric_key))

        if not missing:
            return out

        # Fetch raw candles for the superset range once.
        # For 1m, we re-apply standardize_gaps per metric window to match per-call behavior.
        raw = await self.get_candles(
            symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            max_age_ms=max_age_ms,
            strict=False,
            timeframe=out_tf,
            max_lookback_candles=window_candles,
            fill_trailing_gaps=False,
            allow_provisional_internal_gaps=False,
        )
        if raw.size == 0:
            for metric_key in missing:
                out[metric_key] = float("nan")
            return out

        def series_for(metric_key: str, arr: np.ndarray) -> np.ndarray:
            if metric_key == "volume":
                return np.asarray(arr["bv"], dtype=np.float64)
            if metric_key == "qv":
                return (
                    np.asarray(arr["bv"], dtype=np.float64)
                    * (
                        np.asarray(arr["h"], dtype=np.float64)
                        + np.asarray(arr["l"], dtype=np.float64)
                        + np.asarray(arr["c"], dtype=np.float64)
                    )
                    / 3.0
                )
            if metric_key == "log_range":
                return np.log(
                    np.maximum(np.asarray(arr["h"], dtype=np.float64), 1e-12)
                    / np.maximum(np.asarray(arr["l"], dtype=np.float64), 1e-12)
                )
            if metric_key == "close":
                return np.asarray(arr["c"], dtype=np.float64)
            raise KeyError(f"Unknown EMA metric_key {metric_key!r}")

        for metric_key in missing:
            span = float(spans_by_metric[metric_key])
            span_candles = max(1, int(math.ceil(2.0 * span)))
            metric_start_ts = int(end_ts - period_ms * (span_candles - 1))
            # Get window ending at end_ts. Prefer slicing by tail length; if data is short, use what we have.
            tail = raw[-span_candles:] if raw.size > span_candles else raw
            required_start = int(end_ts - period_ms * (max(1, int(math.ceil(span))) - 1))
            if not self._ema_window_has_required_coverage(
                tail, required_start, end_ts, symbol=symbol, timeframe=out_tf
            ) or (period_ms > ONE_MIN_MS and not self._candle_range_has_full_coverage(
                tail, required_start, end_ts, period_ms
            )):
                out[metric_key] = float("nan")
                continue
            if period_ms == ONE_MIN_MS:
                # Re-apply gap standardization on the requested metric window.
                # This matches get_candles(strict=False) behavior for the same [start,end] window.
                # tail is a slice of sorted get_candles output, so assume_sorted=True
                tail = self.standardize_gaps(
                    tail,
                    start_ts=metric_start_ts,
                    end_ts=end_ts,
                    strict=False,
                    fill_trailing_gaps=False,
                    assume_sorted=True,
                    symbol=symbol,
                )
            if tail.size == 0 or not self._ema_window_has_required_coverage(
                tail,
                int(end_ts - period_ms * (max(1, int(math.ceil(span))) - 1)),
                end_ts,
                symbol=symbol,
                timeframe=out_tf,
            ):
                out[metric_key] = float("nan")
                continue
            series = series_for(metric_key, tail)
            key = (f"{metric_key}:strict", span, tf_key)
            res = self._ema_from_completed_window(symbol, key, tail, span, end_ts, now, values=series)
            out[metric_key] = res

        return out

    @staticmethod
    def rms_history_candle_count(span: float) -> int:
        """A completed close is required before the first RMS return."""
        return pbr.rms_directionality_warmup_returns(span) + 1

    @staticmethod
    def _rms_ema_key(scope: str, span: float) -> Tuple[str, float, str]:
        return _RMS_EMA_METRICS[scope], span, str(ONE_MIN_MS)

    def _rms_supported_coarse_tiers(self) -> list[Tuple[str, int]]:
        exchange_timeframes = getattr(getattr(self, "exchange", None), "timeframes", None)
        if isinstance(exchange_timeframes, dict) and exchange_timeframes:
            supported = {str(tf).lower() for tf in exchange_timeframes}
            return [
                (tf, mins) for tf, mins in _RMS_SUPPLEMENT_COARSE_TIERS if tf in supported
            ]
        return list(_RMS_SUPPLEMENT_COARSE_TIERS)

    def _prune_rms_supplement_attempts(self, now_ms: int) -> OrderedDict:
        attempts = self.__dict__.get("_rms_supplement_remote_attempts")
        if not isinstance(attempts, OrderedDict):
            attempts = OrderedDict(attempts or ())
            self._rms_supplement_remote_attempts = attempts
        for key in [
            key
            for key, attempted_at in attempts.items()
            if abs(now_ms - attempted_at) >= _RMS_SUPPLEMENT_REMOTE_INTERVAL_MS
        ]:
            del attempts[key]
        while len(attempts) > _RMS_SUPPLEMENT_ATTEMPT_CACHE_CAP:
            attempts.popitem(last=False)
        return attempts

    def _rms_supplement_remote_due(self, symbol: str, timeframe: str, now_ms: int) -> bool:
        attempts = self._prune_rms_supplement_attempts(now_ms)
        last_attempt = attempts.get((symbol, timeframe))
        return (
            last_attempt is None
            or abs(now_ms - last_attempt) >= _RMS_SUPPLEMENT_REMOTE_INTERVAL_MS
        )

    def _record_rms_supplement_attempt(self, symbol: str, timeframe: str, now_ms: int) -> None:
        attempts = self._prune_rms_supplement_attempts(now_ms)
        key = (symbol, timeframe)
        attempts[key] = now_ms
        attempts.move_to_end(key)
        while len(attempts) > _RMS_SUPPLEMENT_ATTEMPT_CACHE_CAP:
            attempts.popitem(last=False)

    @staticmethod
    def _subtract_spans(
        spans: list[Tuple[int, int]], covered: list[Tuple[int, int]], step: int = ONE_MIN_MS
    ) -> list[Tuple[int, int]]:
        if not spans or not covered:
            return list(spans)
        out: list[Tuple[int, int]] = []
        j = 0
        for lo, hi in spans:
            cur = lo
            while j < len(covered) and covered[j][1] < cur:
                j += 1
            k = j
            while k < len(covered) and covered[k][0] <= hi:
                c_lo, c_hi = covered[k]
                if c_lo > cur:
                    out.append((cur, c_lo - step))
                cur = max(cur, c_hi + step)
                if cur > hi:
                    break
                k += 1
            if cur <= hi:
                out.append((cur, hi))
        return out

    def prune_rms_emas(self, spans_by_symbol: dict[str, dict[str, set[float]]]) -> None:
        """Bound RMS memoization to the current universe and requested scopes."""
        for symbol, cached in self._ema_cache.items():
            wanted = {
                self._rms_ema_key(scope, span)
                for scope, spans in spans_by_symbol.get(symbol, {}).items()
                for span in spans
            }
            for key in list(cached):
                if key[0] in _RMS_EMA_METRICS.values() and key not in wanted:
                    del cached[key]
        # Keep coarse remote-attempt cooldowns across symbol removals until TTL
        # expiry (bounded by LRU cap) so remove/re-add does not repeat fetches.
        self._prune_rms_supplement_attempts(self._now_ms())
        failures = self.__dict__.get("_rms_supplement_failures")
        if failures:
            for symbol in [symbol for symbol in failures if symbol not in spans_by_symbol]:
                del failures[symbol]

    def cached_rms_ema(
        self, symbol: str, scope: str, span: float
    ) -> Optional[Tuple[float, int]]:
        observation = self._ema_cache.get(symbol, {}).get(self._rms_ema_key(scope, span))
        return observation[:2] if observation is not None else None

    def rms_unverified_gap_minutes(self, symbol: str, scope: str, span: float) -> int:
        memo = self._ema_cache.get(symbol, {}).get(self._rms_ema_key(scope, span))
        return memo.unverified_minutes if isinstance(memo, _RmsEmaMemo) else 0

    def rms_supplement_failures(self, symbol: str) -> Dict[str, str]:
        """Exception types from the symbol's latest coarse supplement attempt."""
        return dict(self.__dict__.get("_rms_supplement_failures", {}).get(symbol, {}))

    def rms_input_quality(
        self, symbol: str, scope: str, span: float
    ) -> Optional[Dict[str, int]]:
        """Describe a cached best-effort RMS window, or None when it is complete."""
        memo = self._ema_cache.get(symbol, {}).get(self._rms_ema_key(scope, span))
        if not isinstance(memo, _RmsEmaMemo) or not memo.degraded:
            return None
        synthetic = memo.synthetic_15m_minutes + memo.synthetic_1h_minutes
        return {
            "exact_1m_minutes": max(0, memo.window_closes - synthetic - memo.unverified_minutes),
            "synthetic_15m_minutes": memo.synthetic_15m_minutes,
            "synthetic_1h_minutes": memo.synthetic_1h_minutes,
            "bridged_minutes": memo.unverified_minutes,
            "lookback_minutes": memo.window_closes,
            "ideal_lookback_minutes": memo.ideal_closes,
        }

    def _ohlcv_page_capacity(self) -> int:
        exid = str(self._ex_id or "").lower()
        capacity = self._ccxt_limit_default
        if "weex" in exid:
            capacity = _WEEX_HISTORICAL_OHLCV_LIMIT
        if self._ccxt_since_exclusive:
            capacity -= self._ccxt_page_overlap_candles
        return max(1, int(capacity))

    def plan_rms_coarse_supplement(
        self, symbol: str, span: float, *, now_ms: int
    ) -> Optional[Tuple[str, int, int]]:
        """Plan one single-page 15m/1h supplement range when 1m history is incomplete."""
        if self.exchange is None:
            return None
        history_end = _floor_minute(now_ms) - 2 * ONE_MIN_MS
        cached = self._ema_cache.get(symbol, {})
        for scope in _RMS_EMA_METRICS:
            memo = cached.get(self._rms_ema_key(scope, span))
            if (
                isinstance(memo, _RmsEmaMemo)
                and not memo.degraded
                and history_end <= memo.source_end <= history_end + ONE_MIN_MS
            ):
                return None
        count = self.rms_history_candle_count(span)
        report = self.get_completed_candle_health(
            symbol, {"1m": count}, now_ms=now_ms, exclude_verified_no_trade_from_repair=True
        )["timeframes"]["1m"]
        last_exact = report.get("last_cached_ts")
        if last_exact is None or report.get("coverage_ok") or not report.get("missing_spans"):
            return None
        last_exact = int(last_exact)
        remaining: list[Tuple[int, int]] = []
        for lo, hi in report["missing_spans"]:
            clipped_hi = min(int(hi), last_exact)
            if int(lo) <= clipped_hi:
                remaining.append((int(lo), clipped_hi))
        if not remaining:
            return None
        remaining = self._subtract_spans(remaining, self._rms_no_trade_spans(symbol))
        if not remaining:
            return None
        exid = str(self._ex_id or "").lower()
        capacity = self._ohlcv_page_capacity()
        for timeframe, tf_minutes in self._rms_supported_coarse_tiers():
            period_ms = tf_minutes * ONE_MIN_MS
            finalized_end = (int(now_ms) // period_ms) * period_ms - period_ms
            earliest = (
                finalized_end - (5000 - 1) * period_ms
                if "hyperliquid" in exid
                else 0
            )
            max_usable_bucket = min(
                finalized_end,
                ((last_exact + ONE_MIN_MS) // period_ms - 1) * period_ms,
            )
            bucket_chunks = []
            for lo, hi in remaining:
                b0 = max((lo // period_ms) * period_ms, earliest)
                b1 = min((hi // period_ms) * period_ms, max_usable_bucket)
                if b0 <= b1:
                    bucket_chunks.append(np.arange(b0, b1 + 1, period_ms, dtype=np.int64))
            if not bucket_chunks:
                continue
            needed = np.unique(np.concatenate(bucket_chunks))
            disk = self._load_from_disk(
                symbol, int(needed[0]), int(needed[-1]), timeframe=timeframe
            )
            if disk is not None and disk.size:
                usable = (
                    (disk["ts"] % period_ms == 0)
                    & np.isfinite(disk["o"])
                    & np.isfinite(disk["h"])
                    & np.isfinite(disk["l"])
                    & np.isfinite(disk["c"])
                    & np.isfinite(disk["bv"])
                )
                have_buckets = disk["ts"][usable].astype(np.int64, copy=False)
            else:
                have_buckets = np.empty((0,), dtype=np.int64)
            present_mask = np.isin(needed, have_buckets)
            missing_buckets = needed[~present_mask]
            if missing_buckets.size and self._rms_supplement_remote_due(
                symbol, timeframe, now_ms
            ):
                page_end = int(missing_buckets[-1])
                page_start = max(
                    int(missing_buckets[0]),
                    page_end - (capacity - 1) * period_ms,
                )
                return timeframe, page_start, page_end
            if np.any(present_mask):
                present = needed[present_mask]
                breaks = np.flatnonzero(np.diff(present) != period_ms) + 1
                starts = np.r_[0, breaks]
                ends = np.r_[breaks, present.size] - 1
                covered = [
                    (int(present[s]), int(present[e]) + period_ms - ONE_MIN_MS)
                    for s, e in zip(starts, ends)
                ]
                remaining = self._subtract_spans(remaining, covered)
                if not remaining:
                    return None
        return None

    async def supplement_rms_coarse_history(
        self, symbol: str, timeframe: str, start_ts: int, end_ts: int
    ) -> int:
        """Fetch at most one planned native 15m/1h RMS supplement page."""
        if self.exchange is None:
            return 0
        period_ms = _tf_to_ms(timeframe)
        now_ms = self._now_ms()
        failures = self.__dict__.setdefault("_rms_supplement_failures", {})
        capacity = self._ohlcv_page_capacity()
        try:
            async with self._acquire_fetch_lock(symbol, timeframe):
                disk_before = self._load_from_disk(
                    symbol, start_ts, end_ts, timeframe=timeframe
                )
                if disk_before is None:
                    disk_before = np.empty((0,), dtype=CANDLE_DTYPE)
                else:
                    disk_before = self._slice_ts_range(disk_before, start_ts, end_ts)
                aligned = (
                    disk_before[disk_before["ts"] % period_ms == 0]
                    if disk_before.size
                    else disk_before
                )
                missing = self._missing_spans_step(
                    aligned, int(start_ts), int(end_ts), int(period_ms)
                )
                now_ms = self._now_ms()
                if not missing:
                    rows = np.empty((0,), dtype=CANDLE_DTYPE)
                elif not self._rms_supplement_remote_due(symbol, timeframe, now_ms):
                    return 0
                else:
                    lo, hi = missing[-1]
                    page_start = max(int(lo), int(hi) - (capacity - 1) * period_ms)
                    self._record_rms_supplement_attempt(symbol, timeframe, now_ms)
                    fetched = await self._fetch_ohlcv_paginated(
                        symbol,
                        page_start,
                        int(hi) + period_ms,
                        timeframe=timeframe,
                        single_page=True,
                    )
                    rows = self._slice_ts_range(fetched, page_start, int(hi))
                    if rows.size:
                        changed = np.ones(rows.size, dtype=bool)
                        if disk_before.size:
                            positions = np.searchsorted(disk_before["ts"], rows["ts"])
                            inside = positions < disk_before.size
                            changed[inside] = (
                                disk_before[positions[inside]] != rows[inside]
                            )
                        self._persist_batch(symbol, rows, timeframe=timeframe)
                        if np.any(changed):
                            self._invalidate_ema_cache(
                                symbol,
                                timeframe=timeframe,
                                changed_from_ts=int(np.min(rows["ts"][changed])),
                            )
        except Exception as exc:
            self._record_rms_supplement_attempt(symbol, timeframe, now_ms)
            failures.setdefault(symbol, {})[timeframe] = type(exc).__name__[:64]
            raise
        if symbol in failures:
            failures[symbol].pop(timeframe, None)
            if not failures[symbol]:
                failures.pop(symbol, None)
        return int(rows.size)

    def plan_rms_history_repair(
        self, symbol: str, span: float, *, now_ms: int
    ) -> Optional[Tuple[int, int]]:
        """Find the newest repairable page independently of tail freshness."""
        history_end = _floor_minute(now_ms) - 2 * ONE_MIN_MS
        cached = self._ema_cache.get(symbol, {})
        for scope in _RMS_EMA_METRICS:
            memo = cached.get(self._rms_ema_key(scope, span))
            if (
                isinstance(memo, _RmsEmaMemo)
                and not memo.degraded
                and history_end <= memo.source_end <= history_end + ONE_MIN_MS
            ):
                return None
        count = self.rms_history_candle_count(span)
        report = self.get_completed_candle_health(
            symbol, {"1m": count}, now_ms=now_ms, exclude_verified_no_trade_from_repair=True
        )["timeframes"]["1m"]
        exid = str(self._ex_id or "").lower()
        capacity = self._ohlcv_page_capacity()
        # These venues cap age independently of their per-call page capacity.
        earliest = 0
        if "hyperliquid" in exid:
            earliest = history_end - (5000 - 2) * ONE_MIN_MS
        elif "gateio" in exid:
            earliest = history_end - (_GATEIO_RECENT_1M_LIMIT_CANDLES - 2) * ONE_MIN_MS
        # A proof page must retain both real neighbours even when part of
        # the same omission already has no-trade evidence.
        repairs = report["refreshable_missing_spans"]
        if report["contextual_repairs"]:
            repairs = merge_minute_spans([*repairs, *report["contextual_repairs"]])
        for gap_start, gap_end in reversed(repairs):
            page_end = min(gap_end, history_end)
            page_start = max(gap_start, earliest, page_end - (capacity - 1) * ONE_MIN_MS)
            if page_start <= page_end:
                return page_start, page_end
        # Health excludes verified no-trade minutes from fetching. At the
        # window's leading edge their preceding close can lie outside the
        # scanned range and still be required to replay those minutes.
        start_ts = report["start_ts"]
        missing = report["missing_spans"]
        if missing and missing[0][0] == start_ts:
            for proof_start, proof_end in self._rms_no_trade_spans(symbol):
                if proof_start > start_ts:
                    break
                if proof_end < start_ts:
                    continue
                seed_ts = proof_start - ONE_MIN_MS
                if (
                    earliest <= seed_ts <= history_end
                    and self._fetch_ranges_excluding_deferred_gaps(
                        symbol, seed_ts, seed_ts, now_ms=now_ms
                    )
                    and not self._cached_minute(symbol, seed_ts).size
                ):
                    return seed_ts, seed_ts
                break
        return None

    async def repair_completed_minute_page(
        self, symbol: str, start_ts: int, end_ts: int
    ) -> int:
        """Repair one planned history page without spending a tail refresh."""
        if self.exchange is None:
            return 0
        async with self._acquire_fetch_lock(symbol, "1m"):
            rows = await self.get_candles(
                symbol,
                start_ts=start_ts - ONE_MIN_MS,
                end_ts=end_ts + ONE_MIN_MS,
                timeframe="1m",
                allow_remote_fetch=False,
                standardize=False,
            )
            existing = self._slice_ts_range(rows, start_ts, end_ts)
            for lo, hi in reversed(self._missing_spans(existing, start_ts, end_ts)):
                ranges = self._fetch_ranges_excluding_deferred_gaps(symbol, lo, hi)
                bounds = self._kucoin_verification_bounds(
                    symbol, rows, lo, hi,
                    _KnownGapIndex(self._get_known_gaps_in_range(symbol, lo, hi)),
                    now_ms=self._now_ms(),
                )
                if bounds is not None:
                    left, right = bounds
                    fetched, verified = await self._fetch_kucoin_contextual_gap_page(
                        symbol,
                        left_boundary_ts=left,
                        right_boundary_ts=right,
                        gap_start_ts=lo,
                        gap_end_ts=hi,
                        retry=False,
                    )
                    if fetched.size:
                        self._persist_batch(symbol, fetched, timeframe="1m")
                    if verified:
                        self._record_verified_gap(symbol, lo, hi)
                        return int(fetched.size)
                    self._defer_kucoin_contextual_gap_retry(symbol, lo, hi)
                    return int(self._slice_ts_range(fetched, lo, hi).size)
                if not ranges:
                    continue
                lo, hi = ranges[-1]
                poll = _CandlePoll(lo, hi + ONE_MIN_MS, False)
                fetched = await self._fetch_ohlcv_paginated(
                    symbol, lo, hi + ONE_MIN_MS, timeframe="1m", single_page=True,
                    poll=poll,
                )
                fetched = self._slice_ts_range(fetched, lo, hi)
                if fetched.size:
                    self._persist_batch(symbol, fetched, timeframe="1m")
                # Even a malformed page attempted the bounded repair range.
                # Never stamp beyond the page capacity, including overlap.
                hi = min(hi, lo + (self._ohlcv_page_capacity() - 1) * ONE_MIN_MS)
                self._stamp_unresolved_gap_attempts(
                    symbol, [(lo, hi)], fetched, charged=poll.charged,
                )
                return int(fetched.size)
        return 0

    def _rms_no_trade_spans(self, symbol: str) -> list[Tuple[int, int]]:
        """Join adjacent verified minutes regardless of the probe that proved them."""
        proofs: list[Tuple[int, int]] = []
        for gap in sorted(
            self._get_known_gaps_enhanced(symbol), key=lambda gap: int(gap["start_ts"])
        ):
            if gap["reason"] != GAP_REASON_NO_TRADES:
                continue
            lo, hi = int(gap["start_ts"]), int(gap["end_ts"])
            if proofs and lo <= proofs[-1][1] + ONE_MIN_MS:
                proofs[-1] = (proofs[-1][0], max(hi, proofs[-1][1]))
            else:
                proofs.append((lo, hi))
        return proofs

    def _cached_minute(self, symbol: str, seed_ts: int) -> np.ndarray:
        """Look up one exact minute without expanding the requested window."""
        rows = self._load_from_disk(
            symbol, seed_ts, seed_ts, timeframe="1m", merge_memory_cache=False
        )
        if rows is not None:
            seed = self._slice_ts_range(rows, seed_ts, seed_ts)
            if seed.size:
                return seed
        cached = self._cache.get(symbol)
        if cached is None:
            return np.empty((0,), dtype=CANDLE_DTYPE)
        return self._slice_ts_range(cached, seed_ts, seed_ts)

    def _rms_candle_rows(
        self, symbol: str, rows: np.ndarray, start_ts: int, end_ts: int
    ) -> Tuple[np.ndarray, set[int]]:
        """Fill proved no-trade edges and bounded internal gaps using flat closes."""
        rows = self._slice_ts_range(rows, start_ts, end_ts)
        synthesized_ts: set[int] = set()
        # No gap evidence lookup is needed for the usual complete history.
        gaps = self._missing_spans(rows, start_ts, end_ts)
        if not gaps:
            return rows, synthesized_ts
        allowed = []
        excluded = []
        if rows.size and self.provisional_internal_gap_tolerance_minutes > 0:
            first_real, last_real = int(rows[0]["ts"]), int(rows[-1]["ts"])
            if any(first_real < lo <= hi < last_real for lo, hi in gaps):
                allowed.append((first_real, last_real))
                excluded = self._oversized_unverified_gap_ranges(
                    symbol, first_real, last_real, rows
                )
        proofs = self._rms_no_trade_spans(symbol)
        proof_idx = 0
        for lo, hi in gaps:
            while proof_idx < len(proofs) and proofs[proof_idx][1] < lo:
                proof_idx += 1
            if proof_idx >= len(proofs):
                break
            known_start, known_end = proofs[proof_idx]
            if known_start > lo:
                continue
            if lo == start_ts:
                seed = self._cached_minute(symbol, known_start - ONE_MIN_MS)
                if not seed.size:
                    continue
                rows = np.concatenate((seed, rows))
            # Proof alone can extend continuity only through the verified prefix.
            allowed.append((lo, min(hi, known_end)))
        if not allowed:
            return rows, synthesized_ts
        return self.standardize_gaps(
            rows,
            start_ts=start_ts,
            end_ts=end_ts,
            assume_sorted=True,
            symbol=symbol,
            allowed_synthetic_ranges=allowed,
            excluded_synthetic_ranges=excluded,
            _synthesized_ts_out=synthesized_ts,
        ), synthesized_ts

    def _rms_window_day_keys(
        self,
        symbol: str,
        start_ts: int,
        end_ts: int,
        tf: str,
        *,
        index: Optional[dict] = None,
    ) -> Tuple[str, ...]:
        """Return sorted UTC YYYY-MM-DD keys for shards that can contribute to [start_ts, end_ts]."""
        tf_ms = max(ONE_MIN_MS, int(_tf_to_ms(tf)))
        earliest = max(0, int(start_ts) - tf_ms)
        if tf == "1m" and hasattr(self, "_index"):
            for known_start, known_end in self._rms_no_trade_spans(symbol):
                if known_start <= start_ts <= known_end:
                    earliest = min(earliest, max(0, int(known_start) - ONE_MIN_MS))
                    break
        return tuple(sorted(self._date_keys_between(earliest, max(earliest, int(end_ts)))))

    def _rms_shard_stat_fingerprint(
        self,
        symbol: str,
        tf: str,
        *,
        day_keys: Optional[Iterable[str]] = None,
    ) -> Tuple[Tuple[str, int, int, int], ...]:
        """Return a stable (day, ino, mtime_ns, size) tuple for canonical disk shards in scope."""
        if not getattr(self, "cache_dir", None):
            return ()
        items: list[Tuple[str, int, int, int]] = []
        if day_keys is not None:
            for day in sorted(set(day_keys)):
                try:
                    st = os.stat(self._shard_path(symbol, day, tf=tf))
                except OSError:
                    continue
                items.append((day, int(st.st_ino), int(st.st_mtime_ns), int(st.st_size)))
            return tuple(items)
        paths = self._iter_shard_paths(symbol, tf=tf, refresh=True)
        if not paths:
            return ()
        for day in sorted(paths):
            try:
                st = os.stat(paths[day])
            except OSError:
                continue
            items.append((day, int(st.st_ino), int(st.st_mtime_ns), int(st.st_size)))
        return tuple(items)

    def _record_rms_shard_fingerprint(
        self,
        symbol: str,
        tf: str,
        *,
        fp: Optional[Tuple[Tuple[str, int, int, int], ...]] = None,
        day_keys: Optional[Iterable[str]] = None,
    ) -> None:
        fps = getattr(self, "_rms_shard_fingerprints", None)
        if fps is None:
            fps = {}
            self._rms_shard_fingerprints = fps
        resolved_fp = (
            fp
            if fp is not None
            else self._rms_shard_stat_fingerprint(symbol, tf, day_keys=day_keys)
        )
        fp_map = {entry[0]: entry for entry in resolved_fp}
        if day_keys is None:
            fps[(symbol, tf)] = fp_map
            return
        by_day = fps.setdefault((symbol, tf), {})
        for day in day_keys:
            by_day[day] = fp_map.get(day)

    def _update_local_rms_shard_fingerprint(
        self,
        symbol: str,
        tf: str,
        date_key: str,
        shard_path: str,
        *,
        pre_stat: Optional[Tuple[str, int, int, int]] = None,
    ) -> None:
        """Advance only an uncorrupted locally written day entry; preserve peer-rewrite detection on mismatch."""
        fps = getattr(self, "_rms_shard_fingerprints", None)
        if not fps or (symbol, tf) not in fps:
            return
        by_day = fps[(symbol, tf)]
        if date_key not in by_day:
            if pre_stat is not None:
                self._invalidate_rms_ema_cache(symbol, timeframe=tf)
            return
        if by_day[date_key] != pre_stat:
            # A peer already modified or created this day shard externally before our
            # local save/reuse. Do not bless the post-save identity: invalidate RMS memos
            # and keep the fingerprint mismatch so the next RMS read reloads disk state.
            self._invalidate_rms_ema_cache(symbol, timeframe=tf)
            return
        try:
            st = os.stat(shard_path)
        except OSError:
            return
        by_day[date_key] = (date_key, int(st.st_ino), int(st.st_mtime_ns), int(st.st_size))

    def _invalidate_scalar_ema_cache(
        self, symbol: str, *, timeframe: Optional[str] = None
    ) -> None:
        """Drop ordinary scalar EMA continuations for symbol without disturbing RMS memos."""
        cache = self._ema_cache.get(symbol)
        if not cache:
            return
        tf_ms = _tf_to_ms(timeframe) if timeframe is not None else None
        retained = {}
        for key, value in cache.items():
            if isinstance(value, _RmsEmaMemo):
                retained[key] = value
                continue
            if tf_ms is not None and isinstance(key, tuple) and len(key) >= 3 and int(key[2]) != tf_ms:
                retained[key] = value
                continue
        if len(retained) == len(cache):
            return
        bias_state = getattr(self, "_ema_bias_state", None)
        if bias_state is not None:
            for key in cache.keys() - retained.keys():
                bias_state.pop((symbol, key), None)
        inputs = self._ema_inputs.get(symbol, {})
        if retained:
            self._ema_cache[symbol] = retained
            self._ema_inputs[symbol] = {
                key: value for key, value in inputs.items() if key in retained
            }
        else:
            self._ema_cache.pop(symbol, None)
            self._ema_inputs.pop(symbol, None)

    def _invalidate_rms_ema_cache(
        self, symbol: str, *, timeframe: Optional[str] = None
    ) -> None:
        """Drop affected _RmsEmaMemo entries without disturbing ordinary scalar EMA continuations."""
        cache = self._ema_cache.get(symbol)
        if not cache:
            return
        tf_ms = _tf_to_ms(timeframe) if timeframe is not None else None
        is_rms_coarse = tf_ms in _RMS_SUPPLEMENT_COARSE_TF_MS
        retained = {}
        for key, value in cache.items():
            if not isinstance(value, _RmsEmaMemo):
                retained[key] = value
                continue
            if is_rms_coarse and not value.coarse_dependent:
                retained[key] = value
                continue
        if len(retained) == len(cache):
            return
        bias_state = getattr(self, "_ema_bias_state", None)
        if bias_state is not None:
            for key in cache.keys() - retained.keys():
                bias_state.pop((symbol, key), None)
        inputs = self._ema_inputs.get(symbol, {})
        if retained:
            self._ema_cache[symbol] = retained
            self._ema_inputs[symbol] = {
                key: value for key, value in inputs.items() if key in retained
            }
        else:
            self._ema_cache.pop(symbol, None)
            self._ema_inputs.pop(symbol, None)

    def _rms_shard_fingerprint_changed(
        self,
        symbol: str,
        tf: str,
        *,
        day_keys: Optional[Iterable[str]] = None,
        current_fp: Optional[Tuple[Tuple[str, int, int, int], ...]] = None,
    ) -> bool:
        fps = getattr(self, "_rms_shard_fingerprints", None)
        if not fps or (symbol, tf) not in fps:
            return False
        recorded = fps[(symbol, tf)]
        fp = (
            current_fp
            if current_fp is not None
            else self._rms_shard_stat_fingerprint(symbol, tf, day_keys=day_keys)
        )
        fp_map = {entry[0]: entry for entry in fp}
        if day_keys is None:
            return fp_map != {k: v for k, v in recorded.items() if v is not None}
        for day in day_keys:
            cur = fp_map.get(day)
            if day in recorded:
                if cur != recorded[day]:
                    return True
            elif cur is not None:
                return True
        return False

    def _rms_physical_sources_clean(
        self,
        symbol: str,
        index: Optional[dict],
        *,
        check_coarse: bool = False,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
        scoped_fps: Optional[Dict[str, Tuple[Tuple[str, int, int, int], ...]]] = None,
        day_keys_by_tf: Optional[Dict[str, Tuple[str, ...]]] = None,
    ) -> bool:
        """Check whether disk contains unindexed, legacy, or rewritten shards in scope."""
        if not hasattr(self, "_shard_paths_cache") or not hasattr(
            self, "_legacy_shard_paths_cache"
        ):
            return True
        if index is None:
            index = self._ensure_symbol_index(symbol, tf="1m")

        def _tf_clean(tf: str, idx: Optional[dict]) -> bool:
            shards = (idx or {}).get("shards") or {}
            if start_ts is not None and end_ts is not None:
                days = (
                    day_keys_by_tf.get(tf)
                    if day_keys_by_tf is not None
                    else None
                )
                if days is None:
                    days = self._rms_window_day_keys(symbol, start_ts, end_ts, tf, index=idx)
                    if day_keys_by_tf is not None:
                        day_keys_by_tf[tf] = days
                for legacy_dir in self._legacy_shard_dirs(symbol, tf):
                    if os.path.isdir(legacy_dir):
                        for day in days:
                            if os.path.exists(os.path.join(legacy_dir, f"{day}.npy")):
                                return False
                fp = scoped_fps.get(tf) if scoped_fps is not None else None
                if fp is None:
                    fp = self._rms_shard_stat_fingerprint(symbol, tf, day_keys=days)
                    if scoped_fps is not None:
                        scoped_fps[tf] = fp
                recorded_tf = (getattr(self, "_rms_shard_fingerprints", None) or {}).get(
                    (symbol, tf)
                ) or {}
                for entry in fp:
                    if entry[0] not in shards and recorded_tf.get(entry[0]) != entry:
                        self._invalidate_shard_paths_cache(symbol, tf=tf)
                        return False
                if self._rms_shard_fingerprint_changed(
                    symbol, tf, day_keys=days, current_fp=fp
                ):
                    self._invalidate_shard_paths_cache(symbol, tf=tf)
                    return False
                return True
            if self._get_legacy_shard_paths(symbol, tf, refresh=True):
                return False
            if self._iter_shard_paths(symbol, tf=tf, refresh=True).keys() - shards.keys():
                return False
            if self._rms_shard_fingerprint_changed(symbol, tf):
                return False
            return True

        if not _tf_clean("1m", index):
            return False
        if check_coarse:
            for coarse_tf, _ in _RMS_SUPPLEMENT_COARSE_TIERS:
                coarse_index = self._ensure_symbol_index(symbol, tf=coarse_tf)
                if not _tf_clean(coarse_tf, coarse_index):
                    return False
        return True

    def _rms_ranking_cutoff_has_no_new_evidence(
        self,
        symbol: str,
        index: dict,
        previous_end: int,
        end_ts: int,
        *,
        check_coarse: bool = False,
        start_ts: Optional[int] = None,
        scoped_fps: Optional[Dict[str, Tuple[Tuple[str, int, int, int], ...]]] = None,
        day_keys_by_tf: Optional[Dict[str, Tuple[str, ...]]] = None,
    ) -> bool:
        """Check whether advancing the cutoff can reveal a better complete window."""
        shards = index.get("shards")
        if not shards:
            return False
        cached = self._cache.get(symbol)
        if (
            (cached is not None and cached.size and int(cached[-1]["ts"]) > previous_end)
            or self._index_timestamp(index, "last_final_ts") > previous_end
        ):
            return False
        # A known legacy or unindexed shard may contain rows beyond the
        # timestamp represented by index metadata. Use a full read in that case.
        if not self._rms_physical_sources_clean(
            symbol,
            index,
            check_coarse=check_coarse,
            start_ts=start_ts,
            end_ts=end_ts,
            scoped_fps=scoped_fps,
            day_keys_by_tf=day_keys_by_tf,
        ):
            return False
        return not any(
            gap["reason"] == GAP_REASON_NO_TRADES
            and int(gap["start_ts"]) <= end_ts
            and int(gap["end_ts"]) > previous_end
            for gap in self._get_known_gaps_in_range(
                symbol, previous_end + ONE_MIN_MS, end_ts, index=index
            )
        )

    async def get_rms_emas(
        self,
        symbol: str,
        spans_by_scope: dict[str, set[float]],
        *,
        end_ts: int,
        forager_max_age_ms: int,
        allow_remote_fetch: bool,
        current_max_age_ms: int = 0,
    ) -> dict[str, dict[float, Tuple[float, int]]]:
        """Replay completed one-minute closes through Rust's RMS estimator."""
        ages = {
            "current": max(0, int(current_max_age_ms)),
            "forager": max(0, int(forager_max_age_ms)),
        }
        result: dict[str, dict[float, Tuple[float, int]]] = {
            scope: {} for scope in spans_by_scope
        }
        requests = [(scope, span) for scope, spans in spans_by_scope.items() for span in sorted(spans)]
        if not requests:
            return result
        counts = {span: self.rms_history_candle_count(span) for _, span in requests}
        lookback = math.ceil(max(ages[scope] for scope, _ in requests) / ONE_MIN_MS)
        start_ts = end_ts - (max(counts.values()) - 1 + lookback) * ONE_MIN_MS
        # Reload index metadata when another writer changes the candle store.
        # A change to authoritative 1m or coarse history invalidates affected memos.
        if symbol in self._ema_cache:
            index = self._ensure_symbol_index(symbol)
            if any(
                isinstance(memo, _RmsEmaMemo) and memo.coarse_dependent
                for memo in self._ema_cache.get(symbol, {}).values()
            ):
                for coarse_tf, _ in _RMS_SUPPLEMENT_COARSE_TIERS:
                    self._ensure_symbol_index(symbol, tf=coarse_tf)
        else:
            index = None
        cached = self._ema_cache.get(symbol, {})
        unchanged_at_cutoff: dict[Tuple[int, bool], bool] = {}
        physical_clean: dict[bool, bool] = {}
        scoped_fps: Dict[str, Tuple[Tuple[str, int, int, int], ...]] = {}
        day_keys_by_tf: Dict[str, Tuple[str, ...]] = {}
        for scope, span in requests:
            memo = cached.get(self._rms_ema_key(scope, span))
            if memo is None or not 0 <= end_ts - memo[1] <= (
                0 if allow_remote_fetch else ages[scope]
            ):
                continue
            is_degraded = isinstance(memo, _RmsEmaMemo) and memo.degraded
            is_coarse_dependent = isinstance(memo, _RmsEmaMemo) and memo.coarse_dependent
            if allow_remote_fetch and is_degraded and not memo.remote_attempted:
                # Let a remote-enabled caller upgrade a cache-only degraded memo.
                continue
            previous_end = memo[2]
            if previous_end == end_ts:
                if is_coarse_dependent not in physical_clean:
                    physical_clean[is_coarse_dependent] = self._rms_physical_sources_clean(
                        symbol,
                        index,
                        check_coarse=is_coarse_dependent,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        scoped_fps=scoped_fps,
                        day_keys_by_tf=day_keys_by_tf,
                    )
                if not physical_clean[is_coarse_dependent]:
                    continue
                result[scope][span] = memo[:2]
            elif scope == "forager" and not allow_remote_fetch and previous_end < end_ts:
                cache_check_key = (previous_end, is_coarse_dependent)
                if cache_check_key not in unchanged_at_cutoff:
                    unchanged_at_cutoff[cache_check_key] = (
                        self._rms_ranking_cutoff_has_no_new_evidence(
                            symbol,
                            index,
                            previous_end,
                            end_ts,
                            check_coarse=is_coarse_dependent,
                            start_ts=start_ts,
                            scoped_fps=scoped_fps,
                            day_keys_by_tf=day_keys_by_tf,
                        )
                    )
                if unchanged_at_cutoff[cache_check_key]:
                    result[scope][span] = memo[:2]
        if all(span in result[scope] for scope, span in requests):
            return result
        days_1m = day_keys_by_tf.get("1m")
        if days_1m is None:
            days_1m = self._rms_window_day_keys(symbol, start_ts, end_ts, "1m", index=index)
            day_keys_by_tf["1m"] = days_1m
        fp_1m_initial = scoped_fps.get("1m")
        if fp_1m_initial is None:
            fp_1m_initial = self._rms_shard_stat_fingerprint(symbol, "1m", day_keys=days_1m)
            scoped_fps["1m"] = fp_1m_initial
        index_map = getattr(self, "_index", None) or {}
        if self._rms_shard_fingerprint_changed(
            symbol, "1m", day_keys=days_1m, current_fp=fp_1m_initial
        ):
            # Another writer replaced or created a canonical 1m shard in scope without updating
            # index.json (e.g. under index lock contention); drop stale RAM/RMS memo and
            # shard listing state so get_candles() discovers and reloads the shard.
            if hasattr(self, "_cache"):
                self._cache.pop(symbol, None)
            if hasattr(self, "_shard_paths_cache"):
                self._invalidate_shard_paths_cache(symbol, tf="1m")
            self._invalidate_rms_ema_cache(symbol, timeframe="1m")
        else:
            shards_1m_idx = (index or index_map.get(f"{symbol}::1m") or {}).get("shards") or {}
            recorded_1m = (getattr(self, "_rms_shard_fingerprints", None) or {}).get(
                (symbol, "1m")
            ) or {}
            if any(
                entry[0] not in shards_1m_idx and recorded_1m.get(entry[0]) != entry
                for entry in fp_1m_initial
            ):
                if hasattr(self, "_cache"):
                    self._cache.pop(symbol, None)
                if hasattr(self, "_shard_paths_cache"):
                    self._invalidate_shard_paths_cache(symbol, tf="1m")
        for coarse_tf, _ in _RMS_SUPPLEMENT_COARSE_TIERS:
            c_days = day_keys_by_tf.get(coarse_tf)
            if c_days is None:
                c_days = self._rms_window_day_keys(symbol, start_ts, end_ts, coarse_tf)
                day_keys_by_tf[coarse_tf] = c_days
            c_fp = scoped_fps.get(coarse_tf)
            if self._rms_shard_fingerprint_changed(
                symbol, coarse_tf, day_keys=c_days, current_fp=c_fp
            ):
                if hasattr(self, "_shard_paths_cache"):
                    self._invalidate_shard_paths_cache(symbol, tf=coarse_tf)
                self._invalidate_rms_ema_cache(symbol, timeframe=coarse_tf)
        read_args = dict(start_ts=start_ts, end_ts=end_ts, timeframe="1m", standardize=False)
        remote_1m_remaining = bool(allow_remote_fetch)
        remote_coarse_remaining = bool(allow_remote_fetch)
        coarse_remote_attempted = False
        call_coarse_failures: Dict[str, str] = {}
        for attempt in range(4):
            attempt_remote_1m = remote_1m_remaining
            remote_1m_remaining = False
            days_1m = self._rms_window_day_keys(
                symbol, start_ts, end_ts, "1m", index=index_map.get(f"{symbol}::1m")
            )
            fp_1m_before = (
                fp_1m_initial
                if attempt == 0 and days_1m == day_keys_by_tf.get("1m")
                else self._rms_shard_stat_fingerprint(symbol, "1m", day_keys=days_1m)
            )
            try:
                rows = await self.get_candles(
                    symbol, allow_remote_fetch=attempt_remote_1m, **read_args
                )
            except TimeoutError:
                if not attempt_remote_1m:
                    raise
                # The deadline may have left enough completed history on disk.
                rows = await self.get_candles(symbol, allow_remote_fetch=False, **read_args)
            days_1m_after = self._rms_window_day_keys(
                symbol, start_ts, end_ts, "1m", index=index_map.get(f"{symbol}::1m")
            )
            if days_1m_after != days_1m:
                days_1m = days_1m_after
                if attempt < 3:
                    continue
            fp_1m_after_read = self._rms_shard_stat_fingerprint(symbol, "1m", day_keys=days_1m)
            if fp_1m_after_read != fp_1m_before:
                self._cache.pop(symbol, None)
                self._invalidate_rms_ema_cache(symbol, timeframe="1m")
                if attempt < 3:
                    continue
            gen_1m = self._ema_generation(symbol, "1m")
            series = self._rms_series(symbol, rows, start_ts, end_ts)
            scores: dict = {}
            completed_1m: list[Tuple[str, float, Tuple[int, int, int]]] = []
            pending: list[Tuple[str, float]] = []
            for scope, span in requests:
                result[scope].pop(span, None)
                if scope == "current" and ages["current"] > 0:
                    # During rollover grace, prefer any usable score at the
                    # newest endpoint (including via the resolution ladder)
                    # before falling back to the preceding closed minute.
                    window = self._complete_rms_window(series, counts[span], 0, end_ts)
                    if window is None and self._newest_fresh_rms_run(series, 0) is not None:
                        pending.append((scope, span))
                        continue
                    if window is None:
                        window = self._complete_rms_window(
                            series, counts[span], ages["current"], end_ts
                        )
                else:
                    window = self._complete_rms_window(series, counts[span], ages[scope], end_ts)
                if window is None:
                    pending.append((scope, span))
                    continue
                completed_1m.append((scope, span, window))
            # Supplementing history cannot freshen a stale exact tail, so only a
            # fresh but short or over-bridged series pays for coarse reads.
            if not any(
                self._newest_fresh_rms_run(series, ages[scope]) is not None for scope, _ in pending
            ):
                current_fp_1m = self._rms_shard_stat_fingerprint(symbol, "1m", day_keys=days_1m)
                stale_1m = (
                    self._ema_generation(symbol, "1m") != gen_1m
                    or current_fp_1m != fp_1m_after_read
                    or fp_1m_after_read != fp_1m_before
                )
                if current_fp_1m != fp_1m_after_read:
                    self._cache.pop(symbol, None)
                    self._invalidate_rms_ema_cache(symbol, timeframe="1m")
                if stale_1m and attempt < 3:
                    continue
                publish_1m = not stale_1m
                if publish_1m:
                    self._record_rms_shard_fingerprint(
                        symbol, "1m", fp=fp_1m_after_read, day_keys=days_1m
                    )
                for scope, span, window in completed_1m:
                    self._store_rms_window(
                        symbol,
                        scope,
                        span,
                        series,
                        window,
                        counts[span],
                        end_ts,
                        result,
                        scores,
                        remote_attempted=allow_remote_fetch,
                        publish_memo=publish_1m,
                    )
                return result
            attempt_remote_coarse = remote_coarse_remaining
            remote_coarse_remaining = False
            if attempt_remote_coarse:
                coarse_remote_attempted = True
            coarse_days = {
                coarse_tf: self._rms_window_day_keys(symbol, start_ts, end_ts, coarse_tf)
                for coarse_tf, _ in _RMS_SUPPLEMENT_COARSE_TIERS
            }
            coarse_fps_before = {
                coarse_tf: self._rms_shard_stat_fingerprint(
                    symbol, coarse_tf, day_keys=coarse_days[coarse_tf]
                )
                for coarse_tf, _ in _RMS_SUPPLEMENT_COARSE_TIERS
            }
            supplemented, coarse_gens = await self._rms_supplemented_series(
                symbol,
                series,
                start_ts,
                end_ts,
                allow_remote_fetch=attempt_remote_coarse,
                preserve_failures=None if attempt_remote_coarse else call_coarse_failures,
            )
            if attempt_remote_coarse:
                call_coarse_failures = dict(
                    self.__dict__.get("_rms_supplement_failures", {}).get(symbol, {})
                )
            # Recheck indexes, source generations, and canonical shard identities
            # in scope after awaiting coarse I/O so a concurrent 1m rewrite (even
            # with an unchanged index) or coarse correction is never paired with
            # stale rows.
            self._ensure_symbol_index(symbol)
            for coarse_tf in coarse_gens:
                self._ensure_symbol_index(symbol, tf=coarse_tf)
            current_fp_1m = self._rms_shard_stat_fingerprint(symbol, "1m", day_keys=days_1m)
            coarse_fps_after = {
                coarse_tf: self._rms_shard_stat_fingerprint(
                    symbol, coarse_tf, day_keys=coarse_days[coarse_tf]
                )
                for coarse_tf in coarse_gens
            }
            stale_1m = (
                self._ema_generation(symbol, "1m") != gen_1m
                or current_fp_1m != fp_1m_after_read
                or fp_1m_after_read != fp_1m_before
            )
            stale_coarse = any(
                self._ema_generation(symbol, coarse_tf) != gen
                or coarse_fps_after[coarse_tf] != coarse_fps_before.get(coarse_tf)
                for coarse_tf, gen in coarse_gens.items()
            )
            if current_fp_1m != fp_1m_after_read:
                self._cache.pop(symbol, None)
                self._invalidate_rms_ema_cache(symbol, timeframe="1m")
            if (stale_1m or stale_coarse) and attempt < 3:
                continue
            publish_1m = not stale_1m
            publish_coarse = not (stale_1m or stale_coarse)
            if publish_1m:
                self._record_rms_shard_fingerprint(
                    symbol, "1m", fp=fp_1m_after_read, day_keys=days_1m
                )
            if publish_coarse:
                for coarse_tf in coarse_gens:
                    self._record_rms_shard_fingerprint(
                        symbol,
                        coarse_tf,
                        fp=coarse_fps_after[coarse_tf],
                        day_keys=coarse_days[coarse_tf],
                    )
            for scope, span, window in completed_1m:
                self._store_rms_window(
                    symbol,
                    scope,
                    span,
                    series,
                    window,
                    counts[span],
                    end_ts,
                    result,
                    scores,
                    remote_attempted=allow_remote_fetch,
                    publish_memo=publish_1m,
                )
            for scope, span in pending:
                count = counts[span]
                scope_ages = (
                    (0, ages[scope])
                    if scope == "current" and ages[scope] > 0
                    else (ages[scope],)
                )
                window = None
                for age_ms in scope_ages:
                    window = self._complete_rms_window(supplemented, count, age_ms, end_ts)
                    if window is None:
                        window = self._best_effort_rms_window(
                            supplemented, count, age_ms, end_ts
                        )
                    if window is not None:
                        break
                if window is None:
                    continue
                self._store_rms_window(
                    symbol,
                    scope,
                    span,
                    supplemented,
                    window,
                    count,
                    end_ts,
                    result,
                    scores,
                    remote_attempted=coarse_remote_attempted,
                    publish_memo=publish_coarse,
                )
            return result
        return result

    def _rms_series(
        self,
        symbol: str,
        rows: np.ndarray,
        start_ts: int,
        end_ts: int,
        source_minutes: Optional[np.ndarray] = None,
    ) -> "_RmsSeries":
        """Bridge permitted gaps and index the contiguous runs of a close series."""
        source_ts = rows["ts"] if source_minutes is not None else None
        rows, synthesized_ts = self._rms_candle_rows(symbol, rows, start_ts, end_ts)
        ts = rows["ts"]
        unverified = (
            self._unverified_synthetic_mask(symbol, ts, synthesized_ts=synthesized_ts)
            if synthesized_ts
            else None
        )
        sources = np.ones(ts.size, dtype=np.int16)
        if source_minutes is not None and source_ts.size and ts.size:
            pos = np.minimum(np.searchsorted(source_ts, ts), source_ts.size - 1)
            matched = source_ts[pos] == ts
            sources[matched] = source_minutes[pos[matched]]
        stops = np.flatnonzero(np.diff(ts, append=-1) != ONE_MIN_MS) + 1
        return _RmsSeries(
            rows=rows,
            ts=ts,
            unverified=unverified,
            missing_prefix=(
                np.r_[0, np.cumsum(unverified)] if unverified is not None else None
            ),
            run_starts=np.r_[0, stops][:-1],
            stops=stops,
            stop_ages=end_ts - ts[stops - 1],
            sources=sources,
        )

    @staticmethod
    def _newest_fresh_rms_run(series: "_RmsSeries", age_ms: int) -> Optional[int]:
        fresh = np.flatnonzero(series.stop_ages <= age_ms)
        return int(fresh[-1]) if fresh.size else None

    def _complete_rms_window(
        self, series: "_RmsSeries", count: int, age_ms: int, end_ts: int
    ) -> Optional[Tuple[int, int, int]]:
        """Return the newest full-length window within the bridged-gap budget.

        Every selected window must end on an authoritative 1m minute within
        ``age_ms`` of ``end_ts`` (never on a synthetic coarse or bridged row).
        """
        if not series.ts.size or count <= 0:
            return None
        unverified = series.unverified
        has_coarse = bool(np.any(series.sources != 1))
        if unverified is None and not has_coarse:
            lengths = series.stops - series.run_starts
            complete = series.stops[(series.stop_ages <= age_ms) & (lengths >= count)]
            if not complete.size:
                return None
            stop = int(complete[-1])
            return stop - count, stop, 0
        # An earlier endpoint inside a run may meet the bridged-gap budget or
        # provide the newest authoritative 1m endpoint within the scope age.
        first_stop = int(np.searchsorted(series.ts, end_ts - age_ms)) + 1
        last_stop = int(np.searchsorted(series.ts, end_ts, side="right"))
        if first_stop > last_stop:
            return None
        candidates = np.arange(first_stop, last_stop + 1)
        starts = series.run_starts[np.searchsorted(series.stops, candidates)]
        candidates = candidates[candidates - starts >= count]
        if not candidates.size:
            return None
        valid_end = series.sources[candidates - 1] == 1
        if unverified is not None:
            valid_end = (
                valid_end & ~unverified[candidates - 1] & ~unverified[candidates - count]
            )
        candidates = candidates[valid_end]
        if not candidates.size:
            return None
        if unverified is None:
            stop = int(candidates[-1])
            return stop - count, stop, 0
        missing = (
            series.missing_prefix[candidates] - series.missing_prefix[candidates - count]
        )
        admissible = np.flatnonzero(missing <= self._max_unverified_gap_minutes(count))
        if not admissible.size:
            return None
        stop = int(candidates[admissible[-1]])
        return stop - count, stop, int(missing[admissible[-1]])

    def _best_effort_rms_window(
        self, series: "_RmsSeries", count: int, age_ms: int, end_ts: int
    ) -> Optional[Tuple[int, int, int]]:
        """Use the newest fresh authoritative-ending run's suffix, up to ideal length."""
        if not series.ts.size or count <= 0:
            return None
        first_idx = int(np.searchsorted(series.ts, end_ts - age_ms))
        last_idx = int(np.searchsorted(series.ts, end_ts, side="right"))
        if first_idx >= last_idx:
            return None
        valid_end = series.sources[first_idx:last_idx] == 1
        if series.unverified is not None:
            valid_end = valid_end & ~series.unverified[first_idx:last_idx]
        endpoints = np.flatnonzero(valid_end) + first_idx
        if not endpoints.size:
            return None
        seen_runs: set[int] = set()
        for endpoint in endpoints[::-1]:
            stop = int(endpoint) + 1
            run = int(np.searchsorted(series.stops, stop))
            if run in seen_runs:
                continue
            seen_runs.add(run)
            start = max(int(series.run_starts[run]), stop - count)
            missing = 0
            if series.unverified is not None:
                prefix = series.missing_prefix
                if prefix[stop] - prefix[start] > self._max_unverified_gap_minutes(count):
                    # Keep the bridged budget: start after the newest bridged minute.
                    start += int(np.flatnonzero(series.unverified[start:stop])[-1]) + 1
                # Like a complete window, never start on a bridged minute.
                verified = np.flatnonzero(~series.unverified[start:stop])
                start += int(verified[0]) if verified.size else stop - start
                missing = int(prefix[stop] - prefix[start])
            if stop - start >= _RMS_MIN_BEST_EFFORT_CLOSES:
                return start, stop, missing
        return None

    def _store_rms_window(
        self,
        symbol: str,
        scope: str,
        span: float,
        series: "_RmsSeries",
        window: Tuple[int, int, int],
        count: int,
        end_ts: int,
        result: dict,
        scores: dict,
        *,
        remote_attempted: bool = False,
        publish_memo: bool = True,
    ) -> None:
        start, stop, missing_count = window
        window_closes = stop - start
        source_end = int(series.ts[stop - 1])
        window_sources = series.sources[start:stop]
        synthetic_15m = int(np.count_nonzero(window_sources == 15))
        synthetic_1h = int(np.count_nonzero(window_sources == 60))
        observation = _RmsEmaMemo(
            float("nan"), source_end, end_ts, missing_count,
            window_closes, count, synthetic_15m, synthetic_1h, remote_attempted,
        )
        # I/O can invalidate a memo when candles or gap proofs change.
        cached = self._ema_cache.setdefault(symbol, {})
        key = self._rms_ema_key(scope, span)
        memo = cached.get(key)
        if (
            isinstance(memo, _RmsEmaMemo)
            and not synthetic_15m
            and not synthetic_1h
            and memo.source_end == source_end
            and memo.unverified_minutes == missing_count
            and memo.window_closes == window_closes
            and memo.ideal_closes == count
            and memo.synthetic_15m_minutes == 0
            and memo.synthetic_1h_minutes == 0
        ):
            value = memo.value
        else:
            score_key = (id(series), span, start, stop)
            if score_key not in scores:
                closes = series.rows["c"][start:stop].tolist()
                scores[score_key] = _rms_directionality_score(closes, span, count)
            value = scores[score_key]
        result[scope][span] = (value, source_end)
        if publish_memo:
            cached[key] = observation._replace(value=value)

    async def _rms_supplemented_series(
        self,
        symbol: str,
        series: "_RmsSeries",
        start_ts: int,
        end_ts: int,
        *,
        allow_remote_fetch: bool,
        preserve_failures: Optional[Dict[str, str]] = None,
    ) -> Tuple["_RmsSeries", Dict[str, int]]:
        """Fill missing history before the newest exact minute from 15m, then 1h.

        Exact and verified no-trade 1m rows stay authoritative. Synthetic
        minutes exist only in this read and are never persisted.
        """
        authoritative = (
            series.rows
            if series.unverified is None
            else series.rows[~series.unverified]
        )
        if not authoritative.size:
            return series, {}
        last_exact = int(authoritative["ts"][-1])
        now_ms = self._now_ms()
        coarse_gens: Dict[str, int] = {}

        async def fetch(*, timeframe: str, start_ts: int, end_ts: int) -> np.ndarray:
            if timeframe == "1m":
                return self._slice_ts_range(authoritative, start_ts, end_ts)
            remote = allow_remote_fetch and self._rms_supplement_remote_due(
                symbol, timeframe, now_ms
            )
            if remote:
                self._record_rms_supplement_attempt(symbol, timeframe, now_ms)
            rows = await self.get_candles(
                symbol,
                start_ts=start_ts,
                end_ts=end_ts,
                timeframe=timeframe,
                strict=False,
                allow_remote_fetch=remote,
                standardize=False,
            )
            coarse_gens[timeframe] = self._ema_generation(symbol, timeframe)
            return rows

        supported = {tf for tf, _ in self._rms_supported_coarse_tiers()} | {"1m"}
        ladder = await fetch_candles_with_resolution_ladder(
            fetch,
            start_ts=start_ts,
            end_ts=last_exact,
            supported_timeframes=supported,
            fill_internal_gaps=True,
        )
        new_failures = {
            timeframe: type(exc).__name__[:64] for timeframe, exc in ladder.failures.items()
        }
        if preserve_failures:
            for timeframe, err_type in preserve_failures.items():
                if timeframe not in new_failures:
                    new_failures[timeframe] = err_type
        failures = self.__dict__.setdefault("_rms_supplement_failures", {})
        failures[symbol] = new_failures
        if not (ladder.source_counts.get("15m") or ladder.source_counts.get("1h")):
            return series, coarse_gens
        return self._rms_series(
            symbol, ladder.candles, start_ts, end_ts, source_minutes=ladder.source_minutes
        ), coarse_gens

    def _observed_hour_tail(self, symbol: str, end_ts: int) -> Optional[np.ndarray]:
        """Build one detached hourly input from exactly 60 observed closed minutes."""
        minutes = self.peek_complete_minute_window(symbol, end_ts, end_ts + 59 * ONE_MIN_MS)
        if minutes is None:
            return None
        high, low = minutes["h"], minutes["l"]
        if not (np.isfinite(high).all() and np.isfinite(low).all()
                and np.all(low > 0) and np.all(high >= low)):
            return None
        return np.array([(
            end_ts, minutes["o"][0], high.max(), low.min(), minutes["c"][-1],
            minutes["bv"].sum(dtype=np.float64),
        )], dtype=CANDLE_DTYPE)

    async def prepare_held_hour(
        self, symbol: str, span: float, *, max_age_ms: int
    ) -> HeldHourTurn:
        """Read the normal native window but admit at most one page for a missing tail."""
        start, end = await self._latest_finalized_range(span, period_ms=60 * ONE_MIN_MS)
        turn = HeldHourTurn(symbol, start, end)
        await self.get_candles(
            symbol, start_ts=start, end_ts=end, timeframe="1h", max_age_ms=max_age_ms,
            allow_remote_fetch=True, fill_trailing_gaps=False,
            allow_provisional_internal_gaps=True, _held_hour_turn=turn,
        )
        turn.tail_only = False
        turn.generation = self._ema_generation(symbol, "1h")
        return turn

    async def get_latest_ema_metric_spans(
        self,
        symbol: str,
        spans_by_metric: Dict[str, Any],
        max_age_ms: Optional[int] = None,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        allow_remote_fetch: bool = True,
        allow_provisional_internal_gaps: Optional[bool] = None,
        held_hour_rollups: Optional[Dict[str, Tuple[int, int]]] = None,
        allow_local_hour_preview: bool = False,
        held_hour_turn: Optional[HeldHourTurn] = None,
    ) -> Dict[str, Dict[float, float]]:
        """Compute multiple metrics and spans from one completed-candle load.

        Results and cache keys intentionally match the individual latest-EMA
        helpers.  This is the orchestration hot path: a symbol may need three
        close spans plus volatility and volume metrics, and loading the same
        candle window once per span is pure duplicate work. Supplying
        held_hour_rollups opts a held hourly log-range read into a bounded
        minute preview and records consumed (hour open, age) in milliseconds.
        A local recovery read must opt in separately from cache-only selection.
        """
        normalized = self._normalize_spans_by_metric(spans_by_metric)
        if not normalized:
            return {}
        out_tf = timeframe if timeframe is not None else tf
        period_ms = _tf_to_ms(out_tf)
        if allow_provisional_internal_gaps is None:
            allow_provisional_internal_gaps = True
        now = self._now_ms()
        tf_key = str(period_ms)
        out: Dict[str, Dict[float, float]] = {
            metric_key: {} for metric_key in normalized
        }
        max_span = max(span for spans in normalized.values() for span in spans)
        start_ts, end_ts = await self._latest_finalized_range(
            max_span, period_ms=period_ms
        )
        if held_hour_turn is not None and (
            out_tf != "1h" or held_hour_turn.symbol != symbol
            or (held_hour_turn.start_ts, held_hour_turn.end_ts) != (start_ts, end_ts)
            or held_hour_turn.generation != self._ema_generation(symbol, "1h")
        ):
            held_hour_turn = None
        # The native reader validates shared files, even after a local tail turn.
        raw, synthesized_ts = await self._get_candles_tracking_synthetics(
            symbol,
            **({"_held_hour_turn": held_hour_turn} if held_hour_turn is not None else {}),
            start_ts=start_ts,
            end_ts=end_ts,
            max_age_ms=max_age_ms,
            timeframe=out_tf,
            allow_remote_fetch=allow_remote_fetch,
            fill_trailing_gaps=False,
            allow_provisional_internal_gaps=allow_provisional_internal_gaps,
        )
        # Only the held-position hourly log-range reader opts into a preview.
        # Always try native data first, even on repeated reads of the same hour.
        preview_age = None
        if (
            held_hour_rollups is not None and (allow_remote_fetch or allow_local_hour_preview)
            and period_ms == 60 * ONE_MIN_MS and set(normalized) == {"log_range"}
            and raw.size and int(raw["ts"][-1]) == end_ts - period_ms
        ):
            age = int(self._now_ms()) - (end_ts + period_ms)
            if 0 <= age < 2 * ONE_MIN_MS:
                hour = self._observed_hour_tail(symbol, end_ts)
                if hour is not None:
                    raw = np.concatenate((raw, hour))
                    preview_age = age
        if raw.size == 0:
            for metric_key, spans in normalized.items():
                out[metric_key].update({span: float("nan") for span in spans})
            return out

        # Validate once after the awaited candle load. Only these synchronous
        # coverage checks share the index; every span still checks its own bounds.
        index = None
        if period_ms == ONE_MIN_MS and str(self.exchange_name or "").lower() != "fake":
            index = self._ensure_symbol_index(symbol)
        for metric_key, spans in normalized.items():
            cache_metric_key = (
                metric_key
                if allow_provisional_internal_gaps
                else f"{metric_key}:strict"
            )
            for span in spans:
                span_candles = max(1, int(math.ceil(2.0 * span)))
                metric_start_ts = int(
                    end_ts - period_ms * (span_candles - 1)
                )
                tail = self._slice_ts_range(
                    raw,
                    metric_start_ts,
                    end_ts,
                    assume_sorted=True,
                )
                if tail.size == 0 or not self._ema_window_has_required_coverage(
                    tail,
                    int(end_ts - period_ms * (max(1, int(math.ceil(span))) - 1)),
                    end_ts,
                    symbol=symbol,
                    timeframe=out_tf,
                    index=index,
                    synthesized_ts=synthesized_ts,
                ):
                    out[metric_key][span] = float("nan")
                    continue
                if period_ms > ONE_MIN_MS and not self._candle_range_has_full_coverage(
                    tail,
                    int(end_ts - period_ms * (max(1, int(math.ceil(span))) - 1)),
                    end_ts,
                    period_ms,
                ):
                    out[metric_key][span] = float("nan")
                    continue
                key = (cache_metric_key, float(span), tf_key)
                out[metric_key][span] = self._ema_from_completed_window(
                    symbol,
                    key,
                    tail,
                    span,
                    end_ts,
                    now,
                    commit=preview_age is None,
                    synthesized_ts=synthesized_ts,
                )
                if preview_age is not None and math.isfinite(out[metric_key][span]):
                    held_hour_rollups[symbol] = (end_ts, preview_age)
        return out

    async def get_latest_ema_log_range(
        self,
        symbol: str,
        span: float,
        max_age_ms: Optional[int] = None,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        allow_remote_fetch: bool = True,
        allow_provisional_internal_gaps: Optional[bool] = None,
    ) -> float:
        return await self._get_latest_ema_generic(
            symbol,
            span,
            max_age_ms,
            timeframe,
            tf=tf,
            allow_remote_fetch=allow_remote_fetch,
            allow_provisional_internal_gaps=allow_provisional_internal_gaps,
            metric_key="log_range",
            series_fn=lambda a: np.log(
                np.maximum(np.asarray(a["h"], dtype=np.float64), 1e-12)
                / np.maximum(np.asarray(a["l"], dtype=np.float64), 1e-12)
            ),
        )

    async def get_latest_ema_forager_log_range(
        self,
        symbol: str,
        span: float,
        max_age_ms: Optional[int] = None,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        allow_remote_fetch: bool = True,
        allow_provisional_internal_gaps: Optional[bool] = None,
    ) -> float:
        """Forager log-range EMA uses ordinary normalized-bootstrap-then-scalar recurrence."""
        return await self._get_latest_ema_generic(
            symbol,
            span,
            max_age_ms,
            timeframe,
            tf=tf,
            allow_remote_fetch=allow_remote_fetch,
            allow_provisional_internal_gaps=allow_provisional_internal_gaps,
            metric_key="forager_log_range",
            series_fn=lambda a: np.log(
                np.maximum(np.asarray(a["h"], dtype=np.float64), 1e-12)
                / np.maximum(np.asarray(a["l"], dtype=np.float64), 1e-12)
            ),
        )

    # ----- EMA series helpers -----

    async def get_ema_close_series(
        self,
        symbol: str,
        span: float,
        max_age_ms: Optional[int] = None,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
    ) -> np.ndarray:
        out_tf = timeframe if timeframe is not None else tf
        period_ms = _tf_to_ms(out_tf)
        start_ts, end_ts = await self._latest_finalized_range(span, period_ms=period_ms)
        arr = await self.get_candles(
            symbol, start_ts=start_ts, end_ts=end_ts, max_age_ms=max_age_ms, timeframe=out_tf
        )
        if arr.size == 0:
            return np.empty((0,), dtype=EMA_SERIES_DTYPE)
        values = np.asarray(arr["c"], dtype=np.float64)
        ema_vals = self._ema_series(values, span)
        n = ema_vals.shape[0]
        out = np.empty((n,), dtype=EMA_SERIES_DTYPE)
        out["ts"] = np.asarray(arr["ts"], dtype=np.int64)
        out["ema"] = ema_vals.astype(np.float32, copy=False)
        return out

    async def get_ema_volume_series(
        self,
        symbol: str,
        span: float,
        max_age_ms: Optional[int] = None,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
    ) -> np.ndarray:
        out_tf = timeframe if timeframe is not None else tf
        period_ms = _tf_to_ms(out_tf)
        start_ts, end_ts = await self._latest_finalized_range(span, period_ms=period_ms)
        arr = await self.get_candles(
            symbol, start_ts=start_ts, end_ts=end_ts, max_age_ms=max_age_ms, timeframe=out_tf
        )
        if arr.size == 0:
            return np.empty((0,), dtype=EMA_SERIES_DTYPE)
        values = np.asarray(arr["bv"], dtype=np.float64)
        ema_vals = self._ema_series(values, span)
        n = ema_vals.shape[0]
        out = np.empty((n,), dtype=EMA_SERIES_DTYPE)
        out["ts"] = np.asarray(arr["ts"], dtype=np.int64)
        out["ema"] = ema_vals.astype(np.float32, copy=False)
        return out

    async def get_ema_log_range_series(
        self,
        symbol: str,
        span: float,
        max_age_ms: Optional[int] = None,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
    ) -> np.ndarray:
        out_tf = timeframe if timeframe is not None else tf
        period_ms = _tf_to_ms(out_tf)
        start_ts, end_ts = await self._latest_finalized_range(span, period_ms=period_ms)
        arr = await self.get_candles(
            symbol, start_ts=start_ts, end_ts=end_ts, max_age_ms=max_age_ms, timeframe=out_tf
        )
        if arr.size == 0:
            return np.empty((0,), dtype=EMA_SERIES_DTYPE)
        log_ranges = self._ema_metric_series("log_range", arr)
        ema_vals = self._ema_series(log_ranges, span, bias_corrected=True)
        n = ema_vals.shape[0]
        out = np.empty((n,), dtype=EMA_SERIES_DTYPE)
        out["ts"] = np.asarray(arr["ts"], dtype=np.int64)
        out["ema"] = ema_vals.astype(np.float32, copy=False)
        return out

    # ----- Warmup and refresh -----

    async def warmup_since(self, symbols, since_ts: int) -> None:
        """Backfill/warmup for symbols since a timestamp (no-op network in tests)."""
        tasks = [self.refresh(sym, through_ts=None) for sym in symbols]
        # Do sequentially to match test monkeypatch expectations
        for t in tasks:
            await t

    async def refresh(
        self,
        symbol: str,
        through_ts: Optional[int] = None,
        *,
        raise_on_partial_empty_page: bool = False,
        force_overlap: bool = False,
        skip_if_refreshed_since_ms: Optional[int] = None,
        coalesce_empty: bool = True,
        repair_start: Optional[int] = None,
        _charged: Optional[list[tuple[int, int]]] = None,
    ) -> None:
        """Fetch new candles and merge into cache.

        - Overlaps by `overlap_candles`
        - Excludes current in-progress minute
        - No-op if `self.exchange` is None
        - ``force_overlap`` performs the overlap fetch even when the cached tail
          is already current; this is used for periodic REST integrity audits.
        - ``coalesce_empty`` permits ordinary callers to share a checked empty tail.
        - ``repair_start`` includes internal holes from a long live read in the
          attempt count when the planner can skip the same empty poll.
        - ``skip_if_refreshed_since_ms`` coalesces concurrent live boundary polls,
          including a poll that completed with no new candle.
        """
        if self.exchange is None:
            return None

        now = self._now_ms()
        end_exclusive = _floor_minute(now)
        if through_ts is not None:
            end_exclusive = min(end_exclusive, _floor_minute(int(through_ts)) + ONE_MIN_MS)

        # Refresh only needs to reconcile recent on-disk candles to avoid unnecessary
        # full-history loads/sorts. Historical ranges are handled on-demand via get_candles().
        lookback_candles = max(int(self.default_window_candles), int(self.overlap_candles)) + 10
        disk_since = max(0, int(end_exclusive) - int(lookback_candles) * ONE_MIN_MS)

        def refresh_window() -> Optional[tuple[np.ndarray, int]]:
            try:
                self._load_from_disk(symbol, disk_since, end_exclusive, timeframe="1m")
            except Exception:
                pass
            existing = self._ensure_symbol_cache(symbol)
            if existing.size:
                last_ts = int(existing["ts"].max())
                if last_ts >= end_exclusive - ONE_MIN_MS and not force_overlap:
                    return None
                since = max(0, last_ts - self.overlap_candles * ONE_MIN_MS)
            else:
                since = end_exclusive - self.default_window_candles * ONE_MIN_MS
            return (existing, since) if since < end_exclusive else None

        if refresh_window() is None:
            return None
        async with self._acquire_fetch_lock(symbol, "1m"):
            # Re-evaluate with lock in case another process already fetched.
            if (
                skip_if_refreshed_since_ms is not None
                and self._get_last_refresh_ms(symbol) >= skip_if_refreshed_since_ms
            ):
                return None
            window = refresh_window()
            if window is None:
                return None
            existing, since = window
            now_fetch = self._now_ms()
            self._log(
                "debug",
                "refresh_fetch",
                symbol=symbol,
                since=since,
                end_exclusive=end_exclusive,
                existing_last_ts=int(existing["ts"].max()) if existing.size else None,
                force_overlap=bool(force_overlap),
            )

            def _persist_refresh_batch(batch: np.ndarray) -> None:
                nonlocal persisted_batches
                batch = self._slice_ts_range(_ensure_dtype(batch), since, end_exclusive - ONE_MIN_MS)
                if not batch.size:
                    return
                self._persist_batch(
                    symbol, batch, timeframe="1m", merge_cache=True, last_refresh_ms=now_fetch,
                )
                persisted_batches = True

            fetch_ranges = (
                [(int(since), int(end_exclusive - ONE_MIN_MS))]
                if force_overlap
                else self._fetch_ranges_excluding_deferred_gaps(
                    symbol,
                    since,
                    end_exclusive - ONE_MIN_MS,
                    now_ms=now,
                )
            )
            any_rows = False
            charged = _charged if _charged is not None else []
            for fetch_start, fetch_end in fetch_ranges:
                poll = self._begin_minute_poll(
                    symbol, fetch_start, fetch_end + ONE_MIN_MS, charged=charged,
                    ordinary=coalesce_empty and not (
                        force_overlap or raise_on_partial_empty_page
                        or skip_if_refreshed_since_ms is not None
                    ),
                )
                if poll is None:
                    continue
                persisted_batches = False
                fetched = await self._fetch_minute_range(
                    symbol, poll, _persist_refresh_batch, strict=raise_on_partial_empty_page,
                )
                if fetched.size and not persisted_batches:
                    _persist_refresh_batch(fetched)
                any_rows |= persisted_batches
                self._stamp_minute_poll(
                    symbol, poll, fetched, existing,
                    repair_start=repair_start if poll.empty_at_ms is not None else None,
                )
                if (
                    not any_rows and poll.end_exclusive == end_exclusive
                    and not poll.rejected and poll.checked_until in (None, end_exclusive)
                ):
                    await self._save_empty_refresh_checkpoint(symbol, now_fetch)
                self._finish_minute_poll(symbol, poll)
            return None

    # ----- Persistence -----

    def _save_shard(
        self,
        symbol: str,
        date_key: str,
        array: np.ndarray,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
        defer_index: bool = False,
        unchanged_file_identity: Optional[tuple] = None,
        is_append_only: bool = False,
        unchanged_content: bool = False,
    ) -> bool:
        """Save shard as .npy and update index.json atomically.

        Return whether the shard contributes an index entry.

        Parameters
        ----------
        symbol : str
            Trading symbol.
        date_key : str
            YYYY-MM-DD string used as shard filename.
        array : np.ndarray
            Structured array of dtype CANDLE_DTYPE to write.
        defer_index : bool
            If True, skip writing index.json (caller must call flush_deferred_index later).
        """
        arr = _ensure_dtype(array)
        if arr.size == 0:
            return False

        arr = np.sort(arr, order="ts")
        data_bytes = arr.tobytes()
        crc = int(zlib.crc32(data_bytes) & 0xFFFFFFFF)

        tf_norm = self._normalize_timeframe_arg(timeframe, tf)

        # If legacy already has a continuous 1m day shard, skip writing this primary shard.
        # Primary should only fill legacy gaps.
        if tf_norm == "1m":
            try:
                if self._legacy_day_is_complete(symbol, tf_norm, date_key):
                    return False
            except (
                Exception
            ) as exc:  # best-effort; legacy cache may be unreadable, fall back to primary write
                self._log(
                    "warning",
                    "legacy_day_quality_check_failed",
                    symbol=symbol,
                    timeframe=tf_norm,
                    day=date_key,
                    error_type=bounded_exception_type(exc),
                )
        shard_path = self._shard_path(symbol, date_key, tf=tf_norm)
        pre_stat: Optional[Tuple[str, int, int, int]] = None
        try:
            st_before = os.stat(shard_path)
            pre_stat = (
                date_key,
                int(st_before.st_ino),
                int(st_before.st_mtime_ns),
                int(st_before.st_size),
            )
        except OSError:
            pre_stat = None
        reuse_shard = False
        if unchanged_file_identity is not None:
            try:
                reuse_shard = self._disk_file_identity(shard_path) == unchanged_file_identity
            except OSError:
                pass
        if not reuse_shard:
            os.makedirs(os.path.dirname(shard_path), exist_ok=True)
            # Write .npy content to a temporary file before replacing the shard.
            tmp_path = f"{shard_path}.tmp"
            with open(tmp_path, "wb") as f:
                np.save(f, arr)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, shard_path)

        # Update shard paths cache directly instead of invalidating (avoids re-scan)
        cache_key = (symbol, tf_norm)
        if cache_key in self._shard_paths_cache:
            self._shard_paths_cache[cache_key][date_key] = shard_path
        self._update_local_rms_shard_fingerprint(
            symbol, tf_norm, date_key, shard_path, pre_stat=pre_stat
        )

        # Update in-memory index
        idx = self._ensure_symbol_index(symbol, tf=tf_norm)
        shards = idx.setdefault("shards", {})
        shards[date_key] = {
            "path": shard_path,
            "min_ts": int(arr[0]["ts"]),
            "max_ts": int(arr[-1]["ts"]),
            "count": int(arr.shape[0]),
            "crc32": crc,
        }
        meta = idx.setdefault("meta", {})
        meta["last_final_ts"] = max(
            int(meta.get("last_final_ts", 0) or 0),
            int(arr[-1]["ts"]),
        )
        observed_start = meta.get("observed_start_ts", meta.get("inception_ts"))
        if observed_start is None or int(arr[0]["ts"]) < int(observed_start):
            meta["observed_start_ts"] = int(arr[0]["ts"])
            meta["inception_ts"] = int(arr[0]["ts"])
        key = f"{symbol}::{tf_norm}"
        self._index[key] = idx
        if not reuse_shard and not unchanged_content:
            pending_dirty = self.__dict__.setdefault("_pending_dirty_kind", {})
            if is_append_only:
                if pending_dirty.get(key) != "rewrite":
                    pending_dirty[key] = "append"
            else:
                pending_dirty[key] = "rewrite"

        # Write index to disk unless deferred
        if not defer_index:
            self._save_index(symbol, tf=tf_norm)
            # Enforce disk retention per timeframe after writing this shard
            try:
                self._enforce_disk_retention(symbol, tf=tf_norm)
            except Exception:
                pass
        return True

    def flush_deferred_index(
        self,
        symbol: str,
        *,
        timeframe: Optional[str] = None,
        tf: Optional[str] = None,
    ) -> None:
        """Flush any deferred index updates for a symbol to disk."""
        tf_norm = self._normalize_timeframe_arg(timeframe, tf)
        self._save_index(symbol, tf=tf_norm)
        try:
            self._enforce_disk_retention(symbol, tf=tf_norm)
        except Exception:
            pass

    # ----- Context manager and shutdown -----

    async def aclose(self) -> None:
        """Async close: flush and close resources including HTTP session."""
        await self._close_http_session()

    def close(self) -> None:
        """Sync close: attempt to close HTTP session if event loop is running."""
        # Try to close HTTP session synchronously if possible
        if self._http_session is not None and not self._http_session.closed:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # Schedule cleanup but don't wait
                    asyncio.create_task(self._close_http_session())
                else:
                    loop.run_until_complete(self._close_http_session())
            except Exception:
                pass  # Best effort cleanup

    def __enter__(self):  # pragma: no cover - not exercised by tests
        return self

    def __exit__(self, exc_type, exc, tb):  # pragma: no cover - not exercised by tests
        self.close()
        return False

    async def __aenter__(self):  # pragma: no cover
        return self

    async def __aexit__(self, exc_type, exc, tb):  # pragma: no cover
        await self.aclose()
        return False


__all__ = [
    "CandlestickManager",
    "CANDLE_DTYPE",
    "ONE_MIN_MS",
    "_floor_minute",
]
