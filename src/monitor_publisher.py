from __future__ import annotations

import gzip
import hashlib
import errno
import json
import logging
import os
import stat
import threading
import time
import uuid
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from live.diagnostic_safety import bounded_exception_type


_MONITOR_EVENT_PHASE_TIMING_KEYS = (
    "lock_wait_ns",
    "rotation_ns",
    "persist_ns",
    "maintenance_ns",
    "manifest_checkpoint_count",
    "manifest_checkpoint_ns_total",
    "manifest_checkpoint_ns_max",
    "retention_run_count",
    "retention_ns_total",
    "retention_ns_max",
    "retention_thread_cpu_ns_total",
    "retention_thread_cpu_ns_max",
    "retention_non_cpu_ns_total",
    "retention_non_cpu_ns_max",
    "retention_inventory_ns_total",
    "retention_inventory_ns_max",
    "retention_age_filter_ns_total",
    "retention_age_filter_ns_max",
    "retention_cap_prune_ns_total",
    "retention_cap_prune_ns_max",
    "retention_age_unlink_ns_total",
    "retention_age_unlink_ns_max",
    "retention_cap_unlink_ns_total",
    "retention_cap_unlink_ns_max",
    "retention_inventory_entries_visited",
    "retention_inventory_candidates",
    "retention_age_deleted",
    "retention_cap_deleted",
)
_RETENTION_TIMING_KEYS = tuple(
    key for key in _MONITOR_EVENT_PHASE_TIMING_KEYS if key.startswith("retention_")
)
_CURRENT_EVENTS_REVERSE_READ_BYTES = 64 * 1024
_EVENT_RECOVERY_CHECKSUM_BYTES = 16
_EVENT_RECOVERY_MARKER = b',"_recovery":{"checksum":"'
_EVENT_RECOVERY_SEQ_SEPARATOR = b'","seq":'
_EVENT_RECOVERY_TRAILER_MAX_BYTES = 160
_COMPRESSION_QUEUE_MAX_SIZE = 64
_COMPRESSION_COPY_CHUNK_BYTES = 256 * 1024
_COMPRESSION_CLOSE_TIMEOUT_SECONDS = 2.0
_COMPRESSION_BACKPRESSURE_REPORT_INTERVAL_SECONDS = 5.0
_RETENTION_INVENTORY_MAX_RETRIES = 2
_MONITOR_ERROR_CONTEXT_VALUES = {
    "source": frozenset(("start_bot", "run_execution_loop", "update_pnls")),
    "stage": frozenset(
        (
            "start",
            "boot_stagger",
            "format_approved_ignored_coins",
            "init_markets",
            "warmup_trading_ready_candles",
            "equity_hard_stop_initialize_from_history",
            "equity_hard_stop_initialize_coin_from_history",
            "post_init_sleep",
            "start_data_maintainers",
            "start_background_candle_warmup",
        )
    ),
}


def _empty_monitor_event_phase_timing() -> dict[str, int]:
    return {key: 0 for key in _MONITOR_EVENT_PHASE_TIMING_KEYS}


def _safe_monitor_error_context(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    context: dict[str, Any] = {}
    for key, allowed_values in _MONITOR_ERROR_CONTEXT_VALUES.items():
        value = payload.get(key)
        if isinstance(value, str) and value in allowed_values:
            context[key] = value
    return context


def _merge_retention_timing(target: dict[str, int], source: dict[str, int]) -> None:
    for key in _RETENTION_TIMING_KEYS:
        value = max(0, int(source.get(key, 0)))
        if key.endswith("_max"):
            target[key] = max(int(target.get(key, 0)), value)
        else:
            target[key] = int(target.get(key, 0)) + value


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _atomic_write_json(
    path: Path, payload: dict, *, publish: Callable[[Path, Path], None] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            # json.dumps uses the C encoder; json.dump always streams through the
            # several times slower pure-Python one. Output is byte-identical.
            f.write(
                json.dumps(
                    payload,
                    separators=(",", ":"),
                    sort_keys=True,
                    default=_json_default,
                    allow_nan=False,
                )
            )
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        if publish is None:
            os.replace(tmp_path, path)
        else:
            publish(tmp_path, path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except FileNotFoundError:
            pass


def _is_disk_full_error(exc: BaseException) -> bool:
    if isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ENOSPC:
        return True
    return "No space left on device" in str(exc)


class _CompressionAborted(Exception):
    pass


class MonitorPublisher:
    schema_version = 1

    def __init__(
        self,
        *,
        exchange: str,
        user: str,
        root_dir: str,
        snapshot_interval_seconds: float,
        checkpoint_interval_minutes: float,
        event_rotation_mib: float,
        event_rotation_minutes: float,
        retain_days: float,
        max_total_bytes: int,
        compress_rotated_segments: bool,
        retain_price_ticks: bool,
        retain_candles: bool,
        retain_fills: bool,
        price_tick_min_interval_ms: int,
        emit_completed_candles: bool,
        include_raw_fill_payloads: bool,
        runtime_identity: Optional[dict] = None,
    ):
        self.exchange = str(exchange)
        self.user = str(user)
        self.base_root = Path(root_dir).expanduser()
        self.root = self.base_root / self.exchange / self.user
        self.events_dir = self.root / "events"
        self.history_dir = self.root / "history"
        self.checkpoints_dir = self.root / "checkpoints"
        self.manifest_path = self.root / "manifest.json"
        self.state_latest_path = self.root / "state.latest.json"
        self.current_events_path = self.events_dir / "current.ndjson"
        self.snapshot_interval_ms = max(1, int(float(snapshot_interval_seconds) * 1000.0))
        self.checkpoint_interval_ms = max(0, int(float(checkpoint_interval_minutes) * 60_000.0))
        self.event_rotation_bytes = max(1, int(float(event_rotation_mib) * 1024.0 * 1024.0))
        self.event_rotation_interval_ms = max(1, int(float(event_rotation_minutes) * 60_000.0))
        self.retain_days = float(retain_days)
        self.max_total_bytes = int(max_total_bytes)
        self.compress_rotated_segments = bool(compress_rotated_segments)
        self.retain_price_ticks = bool(retain_price_ticks)
        self.retain_candles = bool(retain_candles)
        self.retain_fills = bool(retain_fills)
        self.price_tick_min_interval_ms = max(0, int(price_tick_min_interval_ms))
        self.emit_completed_candles = bool(emit_completed_candles)
        self.include_raw_fill_payloads = bool(include_raw_fill_payloads)
        self.runtime_identity = deepcopy(runtime_identity) if runtime_identity else {}
        self.pid = os.getpid()
        self.created_ts_ms = self._now_ms()
        self.last_snapshot_ms = 0
        self.last_checkpoint_ms = 0
        self.last_retention_ms = 0
        self.current_segment_started_ms = self.created_ts_ms
        self.history_segment_started_ms: dict[str, int] = {}
        self._current_history_paths: dict[str, Path] = {}
        self._last_price_tick_emitted_ms: dict[str, int] = {}
        self._last_candle_ts_by_key: dict[tuple[str, str], int] = {}
        self._last_hour_rollup_ts: dict[str, int] = {}
        self._disk_full_last_log_ms = 0
        self._disk_full_suppressed = 0
        self._lock = threading.RLock()
        self._history_cursor_lock = threading.RLock()
        self._retention_lock = threading.Lock()
        self._compressing_paths: set[Path] = set()
        self._compression_temp_paths: set[Path] = set()
        self._compression_lock = threading.Lock()
        self._compression_cond = threading.Condition(self._compression_lock)
        self._compression_queue: deque[Path] = deque()
        self._compression_queued_paths: set[Path] = set()
        self._compression_active_path: Optional[Path] = None
        self._compression_worker: Optional[threading.Thread] = None
        self._compression_exiting_worker: Optional[threading.Thread] = None
        self._compression_closed = False
        self._compression_close_deadline: Optional[float] = None
        self._compression_abort = threading.Event()
        self._compression_generation = 0
        self._compression_queue_max_size = _COMPRESSION_QUEUE_MAX_SIZE
        self._compression_skipped_total = 0
        self._compression_skipped_by_category: dict[str, int] = {}
        self._unreported_compression_skips: dict[str, int] = {}
        self._compression_backpressure_pipeline_count = 0
        self._compression_backpressure_wake_callbacks: list[Callable[[], None]] = []
        self._compression_backpressure_next_emit_monotonic = 0.0
        self._emitting_compression_backpressure = threading.local()
        self._retention_cap_recheck_pending = False
        self._retention_cap_recheck_now_ms: Optional[int] = None
        self._retention_recheck_active_count = 0
        self._snapshot_write_lock = threading.Lock()
        self._pending_retention_timing = {
            key: 0 for key in _RETENTION_TIMING_KEYS
        }
        self._thread_cpu_clock_warning_logged = False
        self.seq = 0
        self._manifest_dirty = False
        self._manifest_retry_needed = False
        self._last_manifest_write_monotonic_ms: Optional[int] = None
        self._ensure_layout()
        self._load_manifest_state()
        self._recover_seq_from_current_events()
        self._write_manifest()

    @classmethod
    def from_config(
        cls,
        *,
        exchange: str,
        user: str,
        config: dict,
        runtime_identity: Optional[dict] = None,
    ) -> "MonitorPublisher":
        return cls(
            exchange=exchange,
            user=user,
            root_dir=str(config["root_dir"]),
            snapshot_interval_seconds=float(config["snapshot_interval_seconds"]),
            checkpoint_interval_minutes=float(config["checkpoint_interval_minutes"]),
            event_rotation_mib=float(config["event_rotation_mib"]),
            event_rotation_minutes=float(config["event_rotation_minutes"]),
            retain_days=float(config["retain_days"]),
            max_total_bytes=int(config["max_total_bytes"]),
            compress_rotated_segments=bool(config["compress_rotated_segments"]),
            retain_price_ticks=bool(config["retain_price_ticks"]),
            retain_candles=bool(config["retain_candles"]),
            retain_fills=bool(config["retain_fills"]),
            price_tick_min_interval_ms=int(config["price_tick_min_interval_milliseconds"]),
            emit_completed_candles=bool(config["emit_completed_candles"]),
            include_raw_fill_payloads=bool(config["include_raw_fill_payloads"]),
            runtime_identity=runtime_identity,
        )

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    def _monotonic_ms(self) -> int:
        return int(time.monotonic() * 1000)

    def _ensure_layout(self) -> None:
        for path in (self.root, self.events_dir, self.history_dir, self.checkpoints_dir):
            path.mkdir(parents=True, exist_ok=True)
        if not self.current_events_path.exists():
            self.current_events_path.touch()

    def _load_manifest_state(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logging.warning("[monitor] unable to load manifest %s: %s", self.manifest_path, exc)
            return
        try:
            self.seq = max(0, int(data.get("last_seq", 0) or 0))
        except Exception:
            self.seq = 0
        try:
            self.created_ts_ms = int(data.get("created_ts_ms", self.created_ts_ms) or self.created_ts_ms)
        except Exception:
            pass
        try:
            self.current_segment_started_ms = int(
                data.get("current_segment_started_ms", self.current_segment_started_ms)
                or self.current_segment_started_ms
            )
        except Exception:
            pass
        try:
            raw_history_started = data.get("history_current_segment_started_ms", {})
            if isinstance(raw_history_started, dict):
                self.history_segment_started_ms = {
                    str(stream): int(started_ms)
                    for stream, started_ms in raw_history_started.items()
                    if int(started_ms) > 0
                }
        except Exception:
            self.history_segment_started_ms = {}

    def _recover_seq_from_current_events(self) -> None:
        recovered_seq = self._max_recoverable_event_seq_in_current_segment()
        if recovered_seq is not None:
            self.seq = max(self.seq, recovered_seq)

    def _max_recoverable_event_seq_in_current_segment(self) -> Optional[int]:
        """Return the maximum recoverable seq without buffering whole rows."""

        def iter_line_ranges_reverse(f, file_size: int):
            line_end = file_size
            scan_end = file_size
            while scan_end > 0:
                read_size = min(_CURRENT_EVENTS_REVERSE_READ_BYTES, scan_end)
                scan_start = scan_end - read_size
                f.seek(scan_start)
                chunk = f.read(read_size)
                search_end = len(chunk)
                while True:
                    newline_idx = chunk.rfind(b"\n", 0, search_end)
                    if newline_idx < 0:
                        break
                    line_start = scan_start + newline_idx + 1
                    yield line_start, line_end
                    line_end = scan_start + newline_idx
                    search_end = newline_idx
                scan_end = scan_start
            yield 0, line_end

        def seq_from_line_range(f, line_start: int, line_end: int) -> Optional[int]:
            if line_end > line_start:
                f.seek(line_end - 1)
                if f.read(1) == b"\r":
                    line_end -= 1
            suffix_size = min(_EVENT_RECOVERY_TRAILER_MAX_BYTES, line_end - line_start)
            if suffix_size <= 0:
                return None
            f.seek(line_end - suffix_size)
            suffix = f.read(suffix_size)
            marker_idx = suffix.rfind(_EVENT_RECOVERY_MARKER)
            if marker_idx < 0:
                return None
            marker_offset = line_end - suffix_size + marker_idx
            trailer = suffix[marker_idx + len(_EVENT_RECOVERY_MARKER) :]
            checksum, separator, seq_tail = trailer.partition(_EVENT_RECOVERY_SEQ_SEPARATOR)
            if separator != _EVENT_RECOVERY_SEQ_SEPARATOR:
                return None
            if len(checksum) != _EVENT_RECOVERY_CHECKSUM_BYTES * 2:
                return None
            if not seq_tail.endswith(b"}}"):
                return None
            seq_raw = seq_tail[:-2]
            if not seq_raw or len(seq_raw) > 32 or not seq_raw.isdigit():
                return None

            digest = hashlib.blake2b(digest_size=_EVENT_RECOVERY_CHECKSUM_BYTES)
            scan_offset = line_start
            while scan_offset < marker_offset:
                f.seek(scan_offset)
                chunk = f.read(
                    min(_CURRENT_EVENTS_REVERSE_READ_BYTES, marker_offset - scan_offset)
                )
                if not chunk:
                    return None
                digest.update(chunk)
                scan_offset += len(chunk)
            digest.update(b"}")
            digest.update(b"\0seq:")
            digest.update(seq_raw)
            if digest.hexdigest().encode("ascii") != checksum:
                return None
            return int(seq_raw)

        try:
            with open(self.current_events_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                file_size = f.tell()
                max_seq = None
                for line_start, line_end in iter_line_ranges_reverse(f, file_size):
                    seq = seq_from_line_range(f, line_start, line_end)
                    if seq is not None and (max_seq is None or seq > max_seq):
                        max_seq = seq
                return max_seq
        except OSError as exc:
            logging.warning(
                "[monitor] unable to read current event segment %s: %s",
                self.current_events_path,
                exc,
            )
            return None

    def _serialize_event_line(self, envelope: dict) -> str:
        base_line = json.dumps(
            envelope,
            separators=(",", ":"),
            sort_keys=True,
            default=_json_default,
            allow_nan=False,
        )
        seq_text = str(int(envelope["seq"]))
        digest = hashlib.blake2b(digest_size=_EVENT_RECOVERY_CHECKSUM_BYTES)
        digest.update(base_line.encode("utf-8"))
        digest.update(b"\0seq:")
        digest.update(seq_text.encode("ascii"))
        checksum = digest.hexdigest()
        trailer = (
            ',"_recovery":{"checksum":"'
            + checksum
            + '","seq":'
            + seq_text
            + "}}"
        )
        return base_line[:-1] + trailer

    def _build_manifest(self, now_ms: Optional[int] = None) -> dict:
        now_ms = self._now_ms() if now_ms is None else int(now_ms)
        history_streams = {
            "fills": self.retain_fills,
            "price_ticks": self.retain_price_ticks,
            "candles_1m": self.retain_candles and self.emit_completed_candles,
            "candles_1h": self.retain_candles and self.emit_completed_candles,
        }
        return {
            "schema_version": self.schema_version,
            "exchange": self.exchange,
            "user": self.user,
            "pid": self.pid,
            "created_ts_ms": self.created_ts_ms,
            "updated_ts_ms": now_ms,
            "last_seq": self.seq,
            "current_segment_started_ms": self.current_segment_started_ms,
            "runtime": deepcopy(self.runtime_identity),
            "history_current_segment_started_ms": dict(self.history_segment_started_ms),
            "paths": {
                "root": str(self.root),
                "state_latest": str(self.state_latest_path),
                "events_current": str(self.current_events_path),
                "history_dir": str(self.history_dir),
                "history_current": {
                    stream: str(self._history_current_path(stream)) for stream in sorted(history_streams)
                },
                "checkpoints_dir": str(self.checkpoints_dir),
            },
            "config": {
                "snapshot_interval_seconds": self.snapshot_interval_ms / 1000.0,
                "checkpoint_interval_minutes": self.checkpoint_interval_ms / 60_000.0,
                # Keep the existing manifest key for readers of monitor history.
                "event_rotation_mb": self.event_rotation_bytes / (1024.0 * 1024.0),
                "event_rotation_minutes": self.event_rotation_interval_ms / 60_000.0,
                "retain_days": self.retain_days,
                "max_total_bytes": self.max_total_bytes,
                "compress_rotated_segments": self.compress_rotated_segments,
                "retain_price_ticks": self.retain_price_ticks,
                "retain_candles": self.retain_candles,
                "retain_fills": self.retain_fills,
                "price_tick_min_interval_ms": self.price_tick_min_interval_ms,
                "emit_completed_candles": self.emit_completed_candles,
                "include_raw_fill_payloads": self.include_raw_fill_payloads,
            },
            "capabilities": {
                "snapshot": True,
                "events": True,
                "history": any(history_streams.values()),
                "history_streams": history_streams,
                "checkpoints": True,
            },
        }

    def _mark_manifest_dirty(self) -> None:
        self._manifest_dirty = True

    def _write_manifest(self, now_ms: Optional[int] = None) -> bool:
        with self._lock:
            try:
                _atomic_write_json(self.manifest_path, self._build_manifest(now_ms=now_ms))
            except Exception as exc:
                self._manifest_dirty = True
                self._manifest_retry_needed = True
                self._log_write_failure("writing manifest", exc)
                return False
            self._manifest_dirty = False
            self._manifest_retry_needed = False
            self._last_manifest_write_monotonic_ms = self._monotonic_ms()
            return True

    def _manifest_checkpoint_due(self) -> bool:
        if not self._manifest_dirty:
            return False
        cadence_now_ms = self._monotonic_ms()
        return (
            self._manifest_retry_needed
            or self._last_manifest_write_monotonic_ms is None
            or cadence_now_ms < self._last_manifest_write_monotonic_ms
            or cadence_now_ms - self._last_manifest_write_monotonic_ms
            >= self.snapshot_interval_ms
        )

    def _write_manifest_if_due(
        self,
        now_ms: Optional[int] = None,
        *,
        on_attempt: Optional[Callable[[], None]] = None,
    ) -> bool:
        with self._lock:
            if not self._manifest_checkpoint_due():
                return False
            if on_attempt is not None:
                on_attempt()
            return self._write_manifest(now_ms=now_ms)

    def _log_write_failure(self, action: str, exc: BaseException) -> None:
        if not _is_disk_full_error(exc):
            logging.error("[monitor] %s: %s", action, exc)
            return
        now_ms = self._now_ms()
        if now_ms - self._disk_full_last_log_ms >= 60_000:
            suffix = ""
            if self._disk_full_suppressed:
                suffix = f" | suppressed={self._disk_full_suppressed}"
            self._disk_full_suppressed = 0
            self._disk_full_last_log_ms = now_ms
            logging.error(
                "[monitor] disk full while %s: %s%s | suppressing repeat disk-full monitor errors for 60s",
                action,
                exc,
                suffix,
            )
        else:
            self._disk_full_suppressed += 1
            logging.debug("[monitor] disk full while %s: %s", action, exc)

    def _segment_label(self, now_ms: int) -> str:
        dt = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H-%M-%S")

    def _compression_segment_category(self, path: Path) -> str:
        parent = path.parent
        if parent == self.events_dir:
            return "events"
        if parent == self.history_dir:
            return "history"
        if parent == self.checkpoints_dir:
            return "checkpoints"
        return "other"

    def _set_compression_backpressure_managed(
        self,
        managed: bool,
        *,
        wake_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        with self._compression_lock:
            if managed:
                self._compression_backpressure_pipeline_count += 1
                if (
                    wake_callback is not None
                    and wake_callback
                    not in self._compression_backpressure_wake_callbacks
                ):
                    self._compression_backpressure_wake_callbacks.append(wake_callback)
            else:
                self._compression_backpressure_pipeline_count = max(
                    0, self._compression_backpressure_pipeline_count - 1
                )
                if wake_callback is not None:
                    try:
                        self._compression_backpressure_wake_callbacks.remove(
                            wake_callback
                        )
                    except ValueError:
                        pass

    def _build_compression_backpressure_summary(
        self,
        skips: dict[str, int],
        *,
        queue_depth: int,
        queue_maxsize: int,
        skipped_total: int,
    ) -> dict[str, Any]:
        ordered = sorted(skips.items(), key=lambda item: (-item[1], item[0]))
        skipped_count = sum(skips.values())
        return {
            "sink": "monitor",
            "skipped_count": int(skipped_count),
            "skipped_total": int(skipped_total),
            "queue_depth": int(queue_depth),
            "queue_maxsize": int(queue_maxsize),
            "skipped_segment_category": ordered[0][0],
            "skipped_segment_categories": [
                {"category": category, "count": int(count)}
                for category, count in ordered
            ],
        }

    def health_stats(self) -> dict[str, Any]:
        """Return bounded publisher compression health telemetry."""
        with self._compression_lock:
            return {
                "compression_queue_depth": len(self._compression_queue),
                "compression_queue_maxsize": int(self._compression_queue_max_size),
                "compression_active": self._compression_active_path is not None,
                "compression_skipped_total": int(self._compression_skipped_total),
                "compression_skipped_by_category": dict(
                    sorted(self._compression_skipped_by_category.items())
                ),
            }

    def has_unreported_compression_backpressure(self) -> bool:
        with self._compression_lock:
            return bool(self._unreported_compression_skips)

    def consume_compression_backpressure(self) -> Optional[dict[str, Any]]:
        with self._compression_lock:
            if not self._unreported_compression_skips:
                return None
            skips = dict(self._unreported_compression_skips)
            self._unreported_compression_skips.clear()
            queue_depth = len(self._compression_queue)
            queue_maxsize = int(self._compression_queue_max_size)
            skipped_total = int(self._compression_skipped_total)
        return self._build_compression_backpressure_summary(
            skips,
            queue_depth=queue_depth,
            queue_maxsize=queue_maxsize,
            skipped_total=skipped_total,
        )

    def _record_standalone_compression_backpressure(
        self,
        summary: dict[str, Any],
        *,
        allow_retention: bool = True,
    ) -> None:
        if getattr(self._emitting_compression_backpressure, "active", False):
            return
        self._emitting_compression_backpressure.active = True
        try:
            from live.event_bus import EventTags, EventTypes, LiveEvent, ReasonCodes

            skipped_count = int(summary["skipped_count"])
            queue_depth = int(summary["queue_depth"])
            queue_maxsize = int(summary["queue_maxsize"])
            degraded = LiveEvent(
                EventTypes.SINK_DEGRADED,
                level="warning",
                source="live",
                component="monitor_publisher",
                tags=(EventTags.LOGGING, EventTags.SINK),
                exchange=self.exchange,
                user=self.user,
                status="degraded",
                reason_code=ReasonCodes.MONITOR_COMPRESSION_QUEUE_FULL,
                message=(
                    f"monitor compression queue full ({queue_depth}/{queue_maxsize}); "
                    f"left {skipped_count} segments uncompressed"
                ),
                data=dict(summary),
            )
            kind, tags, payload = degraded.to_monitor_event()
            self._record_event_timed(
                kind,
                tags,
                payload,
                consume_pending_retention_timing=False,
                allow_rotation=False,
                allow_retention=allow_retention,
            )
        except Exception as exc:
            logging.warning(
                "[monitor] failed to record compression backpressure event: %s",
                bounded_exception_type(exc),
            )
        finally:
            self._emitting_compression_backpressure.active = False
        logging.warning(
            "[monitor] compression queue full (%d/%d pending); left %d segments uncompressed",
            int(summary["queue_depth"]),
            int(summary["queue_maxsize"]),
            int(summary["skipped_count"]),
        )

    def _compression_close_deadline_expired_locked(self) -> bool:
        if self._compression_abort.is_set():
            return True
        if (
            self._compression_close_deadline is not None
            and time.monotonic() >= self._compression_close_deadline
        ):
            self._compression_abort.set()
            self._compression_cond.notify_all()
            return True
        return False

    def _compression_aborted(self) -> bool:
        if self._compression_abort.is_set():
            return True
        with self._compression_lock:
            return self._compression_close_deadline_expired_locked()

    def _gzip_file(self, path: Path) -> Optional[Path]:
        gz_path = path.with_suffix(path.suffix + ".gz")
        temp_path = self.root / f".compression-{uuid.uuid4().hex}.tmp"
        with self._compression_lock:
            if self._compression_close_deadline_expired_locked():
                return None
            self._compression_temp_paths.add(temp_path)
            self._compression_generation += 1
        temp_opened = False
        try:
            with path.open("rb") as src:
                if self._compression_aborted():
                    return None
                src_stat = os.fstat(src.fileno())
                if self._compression_aborted():
                    return None
                with temp_path.open("xb") as temp:
                    temp_opened = True
                    if self._compression_aborted():
                        raise _CompressionAborted()
                    with gzip.GzipFile(filename=path.name, mode="wb", fileobj=temp) as dst:
                        while True:
                            if self._compression_aborted():
                                raise _CompressionAborted()
                            chunk = src.read(_COMPRESSION_COPY_CHUNK_BYTES)
                            if not chunk:
                                break
                            if self._compression_aborted():
                                raise _CompressionAborted()
                            dst.write(chunk)
            if self._compression_aborted():
                return None
            os.utime(temp_path, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))
            if self._compression_aborted():
                return None
            os.replace(temp_path, gz_path)
            temp_opened = False
            if self._compression_aborted():
                return gz_path
            path.unlink(missing_ok=True)
            return gz_path
        except _CompressionAborted:
            return None
        finally:
            try:
                if temp_opened:
                    temp_path.unlink(missing_ok=True)
            except OSError as exc:
                logging.warning(
                    "[monitor] failed to clean up compression temp %s: %s",
                    temp_path,
                    exc,
                )
            finally:
                with self._compression_lock:
                    self._compression_temp_paths.discard(temp_path)
                    self._compression_generation += 1

    def _run_compression_task(self, path: Path) -> None:
        try:
            if self._compression_aborted():
                return
            gz_path = path.with_suffix(path.suffix + ".gz")
            if not path.exists():
                if self._compression_aborted():
                    return
                if gz_path.exists():
                    return
            if self._compression_aborted():
                return
            self._gzip_file(path)
        except _CompressionAborted:
            return
        except Exception as exc:
            if _is_disk_full_error(exc):
                with self._lock:
                    self._log_write_failure("compressing rotated archive", exc)
            else:
                logging.error("[monitor] archive compression failed: %s", exc)

    def _ensure_compression_worker_locked(self) -> Optional[Exception]:
        if self._compression_worker is not None:
            self._compression_cond.notify_all()
            return None
        worker = threading.Thread(
            target=self._compression_worker_loop,
            name=f"monitor-compress-{self.exchange}-{self.user}",
            daemon=True,
        )
        try:
            worker.start()
        except Exception as exc:
            return exc
        self._compression_worker = worker
        self._compression_exiting_worker = None
        return None

    def _compression_worker_loop(self) -> None:
        current_thread = threading.current_thread()
        retired = False
        try:
            while True:
                path: Optional[Path] = None
                recheck_now_ms: Optional[int] = None
                with self._compression_lock:
                    if self._compression_close_deadline_expired_locked():
                        break
                    if self._compression_queue:
                        path = self._compression_queue.popleft()
                        self._compression_queued_paths.discard(path)
                        self._compression_active_path = path
                        self._compression_generation += 1
                    elif (
                        self._retention_cap_recheck_pending
                        and not self._compressing_paths
                        and self._compression_active_path is None
                        and not self._retention_lock.locked()
                    ):
                        recheck_now_ms = (
                            self._now_ms()
                            if self._retention_cap_recheck_now_ms is None
                            else self._retention_cap_recheck_now_ms
                        )
                        self._retention_cap_recheck_pending = False
                        self._retention_cap_recheck_now_ms = None
                        self._retention_recheck_active_count += 1
                    else:
                        if self._compression_worker is current_thread:
                            self._compression_worker = None
                            self._compression_exiting_worker = current_thread
                        retired = True
                        self._compression_cond.notify_all()
                        return
                if path is not None:
                    try:
                        self._run_compression_task(path)
                    finally:
                        with self._compression_lock:
                            self._compressing_paths.discard(path)
                            if self._compression_active_path == path:
                                self._compression_active_path = None
                            self._compression_generation += 1
                            self._compression_cond.notify_all()
                elif recheck_now_ms is not None:
                    try:
                        if not self._compression_aborted():
                            self._prune_retention(
                                now_ms=recheck_now_ms,
                                force=True,
                                check_abort=True,
                            )
                    finally:
                        with self._compression_lock:
                            self._retention_recheck_active_count = max(
                                0, self._retention_recheck_active_count - 1
                            )
                            self._compression_cond.notify_all()
        finally:
            with self._compression_lock:
                if not retired and self._compression_worker is current_thread:
                    dropped = list(self._compression_queue)
                    if dropped:
                        self._compression_queue.clear()
                        self._compression_queued_paths.clear()
                        self._compressing_paths.difference_update(dropped)
                        self._compression_generation += 1
                    if self._compression_active_path is not None:
                        self._compressing_paths.discard(self._compression_active_path)
                        self._compression_active_path = None
                        self._compression_generation += 1
                    self._retention_cap_recheck_pending = False
                    self._retention_cap_recheck_now_ms = None
                    self._compression_worker = None
                    self._compression_exiting_worker = current_thread
                    self._compression_cond.notify_all()

    def _compress_rotated(self, path: Optional[Path]) -> None:
        if path is None:
            return
        standalone_summary: Optional[dict[str, Any]] = None
        wake_callbacks: list[Callable[[], None]] = []
        start_error: Optional[Exception] = None
        with self._compression_lock:
            if self._compression_closed or self._compression_abort.is_set():
                if path in self._compressing_paths:
                    self._compressing_paths.discard(path)
                    self._compression_generation += 1
                    self._compression_cond.notify_all()
                return
            if path not in self._compressing_paths:
                self._compressing_paths.add(path)
                self._compression_generation += 1
            if (
                path in self._compression_queued_paths
                or path == self._compression_active_path
            ):
                return
            if len(self._compression_queue) >= self._compression_queue_max_size:
                self._compressing_paths.discard(path)
                self._compression_generation += 1
                self._compression_cond.notify_all()
                was_empty = not self._unreported_compression_skips
                category = self._compression_segment_category(path)
                self._compression_skipped_total += 1
                self._compression_skipped_by_category[category] = (
                    self._compression_skipped_by_category.get(category, 0) + 1
                )
                self._unreported_compression_skips[category] = (
                    self._unreported_compression_skips.get(category, 0) + 1
                )
                if self._compression_backpressure_pipeline_count == 0:
                    now_mono = time.monotonic()
                    if now_mono >= self._compression_backpressure_next_emit_monotonic:
                        skips = dict(self._unreported_compression_skips)
                        self._unreported_compression_skips.clear()
                        self._compression_backpressure_next_emit_monotonic = (
                            now_mono + _COMPRESSION_BACKPRESSURE_REPORT_INTERVAL_SECONDS
                        )
                        standalone_summary = self._build_compression_backpressure_summary(
                            skips,
                            queue_depth=len(self._compression_queue),
                            queue_maxsize=int(self._compression_queue_max_size),
                            skipped_total=int(self._compression_skipped_total),
                        )
                elif was_empty and self._compression_backpressure_wake_callbacks:
                    wake_callbacks = list(self._compression_backpressure_wake_callbacks)
            else:
                self._compression_queue.append(path)
                self._compression_queued_paths.add(path)
                self._compression_generation += 1
                start_error = self._ensure_compression_worker_locked()
                if start_error is not None:
                    self._compression_queue.pop()
                    self._compression_queued_paths.discard(path)
                    self._compressing_paths.discard(path)
                    self._compression_generation += 1
                    self._compression_cond.notify_all()
        if standalone_summary is not None:
            self._record_standalone_compression_backpressure(
                standalone_summary,
                allow_retention=False,
            )
        elif wake_callbacks:
            for callback in wake_callbacks:
                try:
                    callback()
                except Exception:
                    pass
        elif start_error is not None:
            logging.error(
                "[monitor] failed to start background compression worker: %s",
                bounded_exception_type(start_error),
            )

    def _unlink_retention_candidate(self, path: Path) -> bool:
        if (
            path == self.manifest_path
            or path == self.state_latest_path
            or path == self.current_events_path
            or path.name.endswith(".current.ndjson")
        ):
            return False
        with self._lock:
            if path in self._current_history_paths.values():
                return False
        current_thread = threading.current_thread()
        with self._compression_lock:
            is_bg_worker = (
                current_thread is self._compression_worker
                or current_thread is self._compression_exiting_worker
            )
            if (
                (is_bg_worker and self._compression_close_deadline_expired_locked())
                or path in self._compressing_paths
                or path in self._compression_temp_paths
            ):
                return False
        path.unlink()
        return True

    def _is_compression_temp_path(self, path: Path) -> bool:
        return (
            path.parent == self.root
            and path.name.startswith(".compression-")
            and path.suffix == ".tmp"
        )

    def _retention_inventory(
        self,
        *,
        on_entry: Optional[Callable[[], None]] = None,
        on_candidate: Optional[Callable[[], None]] = None,
        on_pending_compression_bytes: Optional[Callable[[int], None]] = None,
        on_scan_torn: Optional[Callable[[bool], None]] = None,
        check_abort: bool = False,
    ) -> tuple[int, list[tuple[Path, int, float]]]:
        """Return total retained bytes and direct rotated-file deletion candidates."""

        candidate_dirs = {self.events_dir, self.history_dir, self.checkpoints_dir}
        total_bytes = 0
        pending_compression_bytes = 0
        candidates: list[tuple[Path, int, float]] = []
        scan_torn = False
        for _scan_attempt in range(1 + _RETENTION_INVENTORY_MAX_RETRIES):
            if check_abort and self._compression_aborted():
                break
            base_protected = {
                self.manifest_path,
                self.state_latest_path,
                self.current_events_path,
            }
            with self._lock:
                base_protected.update(self._current_history_paths.values())
                with self._compression_lock:
                    gen_before = self._compression_generation
                    compressing_paths = set(self._compressing_paths)
                    active_temp_paths = set(self._compression_temp_paths)
            compression_temp_cutoff = time.time() - 60 * 60
            total_bytes = 0
            pending_compression_bytes = 0
            counted_temp_inodes: dict[tuple[int, int], tuple[Path, int]] = {}
            counted_current_inodes: dict[tuple[int, int], list[tuple[Path, int]]] = {}
            candidates = []
            scan_torn = False
            pending_dirs = deque([self.root])
            while pending_dirs:
                if check_abort and self._compression_aborted():
                    break
                directory = pending_dirs.popleft()
                if directory in candidate_dirs:
                    with self._compression_lock:
                        compressing_paths = set(self._compressing_paths)
                entries = None
                for _attempt in range(2):
                    if check_abort and self._compression_aborted():
                        break
                    try:
                        entries = os.scandir(directory)
                        break
                    except OSError:
                        continue
                if entries is None:
                    if check_abort and self._compression_aborted():
                        break
                    continue
                child_dirs: list[Path] = []
                with entries:
                    entries_iter = iter(entries)
                    while True:
                        if check_abort and self._compression_aborted():
                            break
                        try:
                            entry = next(entries_iter)
                        except StopIteration:
                            break
                        if check_abort and self._compression_aborted():
                            break
                        path = Path(entry.path)
                        if on_entry is not None:
                            on_entry()
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                child_dirs.append(path)
                        except OSError:
                            pass
                        if check_abort and self._compression_aborted():
                            break
                        try:
                            file_stat = entry.stat()
                        except FileNotFoundError:
                            continue
                        if check_abort and self._compression_aborted():
                            break
                        if not stat.S_ISREG(file_stat.st_mode):
                            continue
                        is_symlink = entry.is_symlink()
                        if check_abort and self._compression_aborted():
                            break
                        is_temp = self._is_compression_temp_path(path)
                        if is_temp:
                            if (
                                file_stat.st_mtime < compression_temp_cutoff
                                and not is_symlink
                            ):
                                try:
                                    if self._unlink_retention_candidate(path):
                                        continue
                                except FileNotFoundError:
                                    continue
                                if check_abort and self._compression_aborted():
                                    break
                            is_active_temp = path in active_temp_paths
                            if not is_active_temp:
                                with self._compression_lock:
                                    is_active_temp = path in self._compression_temp_paths
                            if is_active_temp:
                                continue
                            if check_abort and self._compression_aborted():
                                break
                            if not path.exists():
                                continue
                        is_compressing = False
                        if not is_temp:
                            is_compressing = path in compressing_paths
                            if (
                                not is_compressing
                                and path.parent in candidate_dirs
                                and path not in base_protected
                                and not path.name.endswith((".gz", ".current.ndjson"))
                            ):
                                with self._compression_lock:
                                    is_compressing = path in self._compressing_paths
                                if is_compressing:
                                    compressing_paths.add(path)
                                else:
                                    if check_abort and self._compression_aborted():
                                        break
                                    if not path.exists():
                                        if check_abort and self._compression_aborted():
                                            break
                                        if path.with_suffix(
                                            path.suffix + ".gz"
                                        ).exists():
                                            scan_torn = True
                                            continue
                        inode_key = (
                            (file_stat.st_dev, file_stat.st_ino)
                            if file_stat.st_ino and not is_symlink
                            else None
                        )
                        if is_temp:
                            total_bytes += file_stat.st_size
                            if inode_key is not None:
                                counted_temp_inodes[inode_key] = (
                                    path,
                                    file_stat.st_size,
                                )
                        elif inode_key is not None and inode_key in counted_temp_inodes:
                            temp_path, temp_size = counted_temp_inodes[inode_key]
                            if check_abort and self._compression_aborted():
                                break
                            try:
                                temp_stat = temp_path.stat()
                                temp_moved = (
                                    temp_stat.st_dev != file_stat.st_dev
                                    or temp_stat.st_ino != file_stat.st_ino
                                )
                            except FileNotFoundError:
                                temp_moved = True
                            except OSError:
                                temp_moved = False
                            if temp_moved:
                                total_bytes += file_stat.st_size - temp_size
                                counted_temp_inodes.pop(inode_key, None)
                            else:
                                total_bytes += file_stat.st_size
                        elif inode_key is not None and inode_key in counted_current_inodes:
                            is_current_name = (
                                path == self.current_events_path
                                or path.name.endswith(".current.ndjson")
                            )
                            if is_current_name:
                                total_bytes += file_stat.st_size
                                counted_current_inodes[inode_key].append(
                                    (path, file_stat.st_size)
                                )
                            else:
                                moved_index: Optional[int] = None
                                moved_size = 0
                                current_entries = counted_current_inodes[inode_key]
                                for idx, (curr_path, curr_size) in enumerate(current_entries):
                                    if check_abort and self._compression_aborted():
                                        break
                                    try:
                                        curr_stat = curr_path.stat()
                                        curr_moved = (
                                            curr_stat.st_dev != file_stat.st_dev
                                            or curr_stat.st_ino != file_stat.st_ino
                                        )
                                    except FileNotFoundError:
                                        curr_moved = True
                                    except OSError:
                                        curr_moved = False
                                    if curr_moved:
                                        moved_index = idx
                                        moved_size = curr_size
                                        break
                                if check_abort and self._compression_aborted():
                                    break
                                if moved_index is not None:
                                    total_bytes += file_stat.st_size - moved_size
                                    current_entries.pop(moved_index)
                                    if not current_entries:
                                        counted_current_inodes.pop(inode_key, None)
                                else:
                                    total_bytes += file_stat.st_size
                        else:
                            total_bytes += file_stat.st_size
                            if inode_key is not None and (
                                path == self.current_events_path
                                or path.name.endswith(".current.ndjson")
                            ):
                                counted_current_inodes[inode_key] = [
                                    (path, file_stat.st_size)
                                ]
                        if is_compressing:
                            pending_compression_bytes += file_stat.st_size
                        if (
                            path.parent in candidate_dirs
                            and not is_compressing
                            and path not in base_protected
                            and not path.name.endswith(".current.ndjson")
                        ):
                            candidates.append(
                                (path, file_stat.st_size, file_stat.st_mtime)
                            )
                            if on_candidate is not None:
                                on_candidate()
                pending_dirs.extend(child_dirs)
            if check_abort and self._compression_aborted():
                break
            with self._compression_lock:
                gen_after = self._compression_generation
            if gen_after != gen_before:
                scan_torn = True
            if not scan_torn:
                break
        if on_pending_compression_bytes is not None:
            on_pending_compression_bytes(pending_compression_bytes)
        if on_scan_torn is not None:
            on_scan_torn(scan_torn)
        return total_bytes, sorted(candidates, key=lambda candidate: candidate[2])

    def _retention_due(self, now_ms: int) -> bool:
        return not (
            self.last_retention_ms and now_ms - self.last_retention_ms < 60_000
        )

    def _thread_cpu_time_ns(self) -> int | None:
        try:
            return time.thread_time_ns()
        except Exception as exc:
            # CPU attribution is diagnostic-only and must not block persistence.
            if not self._thread_cpu_clock_warning_logged:
                logging.warning(
                    "[monitor] thread CPU clock unavailable; retention CPU attribution disabled: %s",
                    exc,
                )
                self._thread_cpu_clock_warning_logged = True
            return None

    def _record_pending_retention_timing(
        self,
        now_ms: Optional[int],
        *,
        force: bool = False,
        check_abort: bool = False,
    ) -> None:
        timing = {key: 0 for key in _RETENTION_TIMING_KEYS}
        retention_started_ns: int | None = None
        retention_thread_cpu_started_ns: int | None = None

        def on_run() -> None:
            nonlocal retention_started_ns, retention_thread_cpu_started_ns
            retention_started_ns = time.monotonic_ns()
            retention_thread_cpu_started_ns = self._thread_cpu_time_ns()
            timing["retention_run_count"] += 1

        def on_phase(phase: str, duration_ns: int) -> None:
            total_key = f"retention_{phase}_ns_total"
            max_key = f"retention_{phase}_ns_max"
            duration_ns = max(0, int(duration_ns))
            timing[total_key] += duration_ns
            timing[max_key] = max(timing[max_key], duration_ns)

        def on_counter(counter: str) -> None:
            timing[f"retention_{counter}"] += 1

        try:
            self._prune_retention(
                now_ms=now_ms,
                force=force,
                check_abort=check_abort,
                on_run=on_run,
                on_phase=on_phase,
                on_counter=on_counter,
            )
        finally:
            if retention_started_ns is not None:
                retention_thread_cpu_finished_ns = (
                    self._thread_cpu_time_ns()
                    if retention_thread_cpu_started_ns is not None
                    else None
                )
                retention_ns = max(
                    0, time.monotonic_ns() - retention_started_ns
                )
                timing["retention_ns_total"] += retention_ns
                timing["retention_ns_max"] = max(
                    timing["retention_ns_max"], retention_ns
                )
                if retention_thread_cpu_finished_ns is not None:
                    retention_thread_cpu_ns = max(
                        0,
                        retention_thread_cpu_finished_ns
                        - int(retention_thread_cpu_started_ns),
                    )
                    retention_non_cpu_ns = max(
                        0, retention_ns - retention_thread_cpu_ns
                    )
                    timing["retention_thread_cpu_ns_total"] += (
                        retention_thread_cpu_ns
                    )
                    timing["retention_thread_cpu_ns_max"] = max(
                        timing["retention_thread_cpu_ns_max"],
                        retention_thread_cpu_ns,
                    )
                    timing["retention_non_cpu_ns_total"] += retention_non_cpu_ns
                    timing["retention_non_cpu_ns_max"] = max(
                        timing["retention_non_cpu_ns_max"],
                        retention_non_cpu_ns,
                    )
                if not (check_abort and self._compression_aborted()):
                    with self._lock:
                        _merge_retention_timing(self._pending_retention_timing, timing)

    def _consume_pending_retention_timing(
        self, timing: dict[str, int]
    ) -> None:
        with self._lock:
            _merge_retention_timing(timing, self._pending_retention_timing)
            self._pending_retention_timing = {
                key: 0 for key in _RETENTION_TIMING_KEYS
            }

    def _prune_retention(
        self,
        now_ms: Optional[int] = None,
        *,
        force: bool = False,
        check_abort: bool = False,
        on_run: Optional[Callable[[], None]] = None,
        on_phase: Optional[Callable[[str, int], None]] = None,
        on_counter: Optional[Callable[[str], None]] = None,
    ) -> None:
        if on_run is None and on_phase is None and on_counter is None:
            self._record_pending_retention_timing(
                now_ms, force=force, check_abort=check_abort
            )
            return
        if not self._retention_lock.acquire(blocking=False):
            if force and now_ms is not None:
                with self._compression_lock:
                    if not self._retention_lock.acquire(blocking=False):
                        self._retention_cap_recheck_pending = True
                        self._retention_cap_recheck_now_ms = (
                            int(now_ms)
                            if self._retention_cap_recheck_now_ms is None
                            else max(self._retention_cap_recheck_now_ms, int(now_ms))
                        )
                        return
            else:
                return
        lock_held = True
        recheck_active_incremented = False
        try:
            now_ms = self._now_ms() if now_ms is None else int(now_ms)
            pending_recheck_ready = False
            with self._compression_lock:
                if (
                    self._retention_cap_recheck_pending
                    and not self._compressing_paths
                    and not self._compression_queue
                    and self._compression_active_path is None
                ):
                    pending_recheck_ready = True
                    if self._retention_cap_recheck_now_ms is not None:
                        now_ms = max(now_ms, self._retention_cap_recheck_now_ms)
                    self._retention_cap_recheck_pending = False
                    self._retention_cap_recheck_now_ms = None
                    self._retention_recheck_active_count += 1
                    recheck_active_incremented = True
                elif not force and not self._retention_due(now_ms):
                    self._retention_lock.release()
                    lock_held = False
                    return
            self.last_retention_ms = now_ms
            if on_run is not None:
                on_run()
            try:
                max_passes = 4
                for pass_idx in range(max_passes):
                    if check_abort and self._compression_aborted():
                        break
                    cutoff_ms = now_ms - int(
                        self.retain_days * 24.0 * 60.0 * 60.0 * 1000.0
                    )
                    pending_compression_bytes = 0
                    inventory_torn = False

                    def set_pending_bytes(value: int) -> None:
                        nonlocal pending_compression_bytes
                        pending_compression_bytes = max(0, int(value))

                    def set_scan_torn(value: bool) -> None:
                        nonlocal inventory_torn
                        inventory_torn = bool(value)

                    inventory_started_ns = (
                        time.monotonic_ns() if on_phase is not None else None
                    )
                    try:
                        if on_counter is None:
                            total_bytes, candidates = self._retention_inventory(
                                on_pending_compression_bytes=set_pending_bytes,
                                on_scan_torn=set_scan_torn,
                                check_abort=check_abort,
                            )
                        else:
                            total_bytes, candidates = self._retention_inventory(
                                on_entry=lambda: on_counter("inventory_entries_visited"),
                                on_candidate=lambda: on_counter("inventory_candidates"),
                                on_pending_compression_bytes=set_pending_bytes,
                                on_scan_torn=set_scan_torn,
                                check_abort=check_abort,
                            )
                    finally:
                        if inventory_started_ns is not None:
                            on_phase(
                                "inventory",
                                max(0, time.monotonic_ns() - inventory_started_ns),
                            )
                    if check_abort and self._compression_aborted():
                        break
                    age_filter_started_ns = (
                        time.monotonic_ns() if on_phase is not None else None
                    )
                    try:
                        if self.retain_days >= 0.0:
                            survivors = []
                            for path, size, mtime in candidates:
                                if check_abort and self._compression_aborted():
                                    break
                                if int(mtime * 1000.0) < cutoff_ms:
                                    age_unlink_started_ns = (
                                        time.monotonic_ns()
                                        if on_phase is not None
                                        else None
                                    )
                                    try:
                                        if not self._unlink_retention_candidate(path):
                                            continue
                                    except FileNotFoundError:
                                        total_bytes -= size
                                        continue
                                    finally:
                                        if age_unlink_started_ns is not None:
                                            on_phase(
                                                "age_unlink",
                                                max(
                                                    0,
                                                    time.monotonic_ns()
                                                    - age_unlink_started_ns,
                                                ),
                                            )
                                    total_bytes -= size
                                    if on_counter is not None:
                                        on_counter("age_deleted")
                                else:
                                    survivors.append((path, size, mtime))
                        else:
                            survivors = candidates
                    finally:
                        if age_filter_started_ns is not None:
                            on_phase(
                                "age_filter",
                                max(0, time.monotonic_ns() - age_filter_started_ns),
                            )

                    if check_abort and self._compression_aborted():
                        break
                    cap_prune_started_ns = (
                        time.monotonic_ns() if on_phase is not None else None
                    )
                    deferred_cap_eviction = False
                    try:
                        if inventory_torn:
                            deferred_cap_eviction = True
                        elif total_bytes > self.max_total_bytes:
                            effective_bytes = max(
                                0, total_bytes - pending_compression_bytes
                            )
                            for path, size, _mtime in survivors:
                                if check_abort and self._compression_aborted():
                                    break
                                if effective_bytes <= self.max_total_bytes:
                                    break
                                cap_unlink_started_ns = (
                                    time.monotonic_ns()
                                    if on_phase is not None
                                    else None
                                )
                                try:
                                    if not self._unlink_retention_candidate(path):
                                        continue
                                except FileNotFoundError:
                                    total_bytes -= size
                                    effective_bytes = max(
                                        0, total_bytes - pending_compression_bytes
                                    )
                                    continue
                                finally:
                                    if cap_unlink_started_ns is not None:
                                        on_phase(
                                            "cap_unlink",
                                            max(
                                                0,
                                                time.monotonic_ns()
                                                - cap_unlink_started_ns,
                                            ),
                                        )
                                total_bytes -= size
                                effective_bytes = max(
                                    0, total_bytes - pending_compression_bytes
                                )
                                if on_counter is not None:
                                    on_counter("cap_deleted")
                            if (
                                pending_compression_bytes > 0
                                and total_bytes > self.max_total_bytes
                            ):
                                deferred_cap_eviction = True
                    finally:
                        if cap_prune_started_ns is not None:
                            on_phase(
                                "cap_prune",
                                max(0, time.monotonic_ns() - cap_prune_started_ns),
                            )

                    if check_abort and self._compression_aborted():
                        break
                    recheck_immediately = False
                    with self._compression_lock:
                        if check_abort and self._compression_close_deadline_expired_locked():
                            self._retention_lock.release()
                            lock_held = False
                            if recheck_active_incremented:
                                self._retention_recheck_active_count = max(
                                    0, self._retention_recheck_active_count - 1
                                )
                                recheck_active_incremented = False
                            self._compression_cond.notify_all()
                            break
                        compression_settled = (
                            not self._compressing_paths
                            and not self._compression_queue
                            and self._compression_active_path is None
                        )
                        if deferred_cap_eviction:
                            if compression_settled:
                                if self._retention_cap_recheck_now_ms is not None:
                                    now_ms = max(
                                        now_ms, self._retention_cap_recheck_now_ms
                                    )
                                if pass_idx + 1 < max_passes:
                                    self._retention_cap_recheck_pending = False
                                    self._retention_cap_recheck_now_ms = None
                                    if not recheck_active_incremented:
                                        self._retention_recheck_active_count += 1
                                        recheck_active_incremented = True
                                    recheck_immediately = True
                                else:
                                    self._retention_cap_recheck_pending = True
                                    self._retention_cap_recheck_now_ms = now_ms
                            else:
                                self._retention_cap_recheck_pending = True
                                self._retention_cap_recheck_now_ms = (
                                    now_ms
                                    if self._retention_cap_recheck_now_ms is None
                                    else max(
                                        self._retention_cap_recheck_now_ms, now_ms
                                    )
                                )
                        elif (
                            self._retention_cap_recheck_pending
                            and compression_settled
                            and pass_idx + 1 < max_passes
                        ):
                            if self._retention_cap_recheck_now_ms is not None:
                                now_ms = max(
                                    now_ms, self._retention_cap_recheck_now_ms
                                )
                            self._retention_cap_recheck_pending = False
                            self._retention_cap_recheck_now_ms = None
                            if not recheck_active_incremented:
                                self._retention_recheck_active_count += 1
                                recheck_active_incremented = True
                            recheck_immediately = True
                        if not recheck_immediately:
                            self._retention_lock.release()
                            lock_held = False
                            if recheck_active_incremented:
                                self._retention_recheck_active_count = max(
                                    0, self._retention_recheck_active_count - 1
                                )
                                recheck_active_incremented = False
                            self._compression_cond.notify_all()
                            break
                    self.last_retention_ms = max(self.last_retention_ms, now_ms)
            except Exception as exc:
                logging.error("[monitor] retention pruning failed: %s", exc)

        finally:
            if lock_held or recheck_active_incremented:
                with self._compression_lock:
                    if lock_held:
                        self._retention_lock.release()
                        lock_held = False
                    if recheck_active_incremented:
                        self._retention_recheck_active_count = max(
                            0, self._retention_recheck_active_count - 1
                        )
                        recheck_active_incremented = False
                    self._compression_cond.notify_all()

    def _rotated_path(self, directory: Path, stem: str, suffix: str) -> Path:
        for _ in range(1000):
            candidate = directory / f"{stem}.{uuid.uuid4().hex[:8]}{suffix}"
            if not candidate.exists() and not candidate.with_suffix(
                candidate.suffix + ".gz"
            ).exists():
                return candidate
        return directory / f"{stem}.{uuid.uuid4().hex}{suffix}"

    def _rotate_events_if_needed(self, now_ms: Optional[int] = None) -> Optional[Path]:
        with self._lock:
            now_ms = self._now_ms() if now_ms is None else int(now_ms)
            try:
                if not self.current_events_path.exists():
                    self.current_events_path.touch()
                    self.current_segment_started_ms = now_ms
                    return None
                size_bytes = self.current_events_path.stat().st_size
                age_ms = now_ms - self.current_segment_started_ms
                if size_bytes <= 0:
                    return None
                if size_bytes < self.event_rotation_bytes and age_ms < self.event_rotation_interval_ms:
                    return None
                rotated = self._rotated_path(
                    self.events_dir, self._segment_label(now_ms), ".ndjson"
                )
                # Preserve the current sequence before the active segment moves.
                if not self._write_manifest(now_ms=now_ms):
                    return None
                registered = False
                with self._compression_lock:
                    if self.compress_rotated_segments and not (
                        self._compression_closed or self._compression_abort.is_set()
                    ):
                        self._compressing_paths.add(rotated)
                        registered = True
                    self._compression_generation += 1
                try:
                    os.replace(self.current_events_path, rotated)
                    with self._compression_lock:
                        self._compression_generation += 1
                    # Create the new current file while the old inode is still linked.
                    self.current_events_path.touch()
                    self.current_segment_started_ms = now_ms
                    self._mark_manifest_dirty()
                    self._write_manifest(now_ms=now_ms)
                except Exception:
                    with self._compression_lock:
                        if registered:
                            self._compressing_paths.discard(rotated)
                        self._compression_generation += 1
                        self._compression_cond.notify_all()
                    raise
                return rotated if registered else None
            except Exception as exc:
                logging.error("[monitor] event rotation failed: %s", exc)
                return None

    def _history_current_path(self, stream: str) -> Path:
        path = self._current_history_paths.get(stream)
        if path is None:
            path = self.history_dir / f"{stream}.current.ndjson"
            self._current_history_paths[stream] = path
        return path

    def _rotate_history_if_needed(self, stream: str, *, now_ms: int) -> Optional[Path]:
        with self._lock:
            try:
                current_path = self._history_current_path(stream)
                started_ms = int(self.history_segment_started_ms.get(stream, self.created_ts_ms))
                if not current_path.exists():
                    current_path.touch()
                    self.history_segment_started_ms[stream] = now_ms
                    return None
                size_bytes = current_path.stat().st_size
                age_ms = now_ms - started_ms
                if size_bytes <= 0:
                    return None
                if size_bytes < self.event_rotation_bytes and age_ms < self.event_rotation_interval_ms:
                    return None
                rotated = self._rotated_path(
                    self.history_dir, f"{stream}.{self._segment_label(now_ms)}", ".ndjson"
                )
                registered = False
                with self._compression_lock:
                    if self.compress_rotated_segments and not (
                        self._compression_closed or self._compression_abort.is_set()
                    ):
                        self._compressing_paths.add(rotated)
                        registered = True
                    self._compression_generation += 1
                try:
                    os.replace(current_path, rotated)
                    with self._compression_lock:
                        self._compression_generation += 1
                    # Create the new current file while the old inode is still linked.
                    current_path.touch()
                    self.history_segment_started_ms[stream] = now_ms
                    self._mark_manifest_dirty()
                    self._write_manifest(now_ms=now_ms)
                except Exception:
                    with self._compression_lock:
                        if registered:
                            self._compressing_paths.discard(rotated)
                        self._compression_generation += 1
                        self._compression_cond.notify_all()
                    raise
                return rotated if registered else None
            except Exception as exc:
                logging.error("[monitor] history rotation failed for %s: %s", stream, exc)
                return None

    def record_history_entry(
        self,
        stream: str,
        kind: str,
        payload: dict,
        *,
        ts: Optional[int] = None,
        symbol: Optional[str] = None,
        pside: Optional[str] = None,
        timeframe: Optional[str] = None,
    ) -> Optional[dict]:
        rotated = None
        with self._lock:
            now_ms = self._now_ms() if ts is None else int(ts)
            try:
                envelope = {
                    "ts": now_ms,
                    "kind": str(kind),
                    "stream": str(stream),
                    "exchange": self.exchange,
                    "user": self.user,
                    "payload": payload or {},
                }
                if symbol is not None:
                    envelope["symbol"] = str(symbol)
                if pside is not None:
                    envelope["pside"] = str(pside)
                if timeframe is not None:
                    envelope["timeframe"] = str(timeframe)
                line = json.dumps(
                    envelope,
                    separators=(",", ":"),
                    sort_keys=True,
                    default=_json_default,
                    allow_nan=False,
                )
                rotated = self._rotate_history_if_needed(stream, now_ms=now_ms)
                current_path = self._history_current_path(stream)
                if not current_path.exists():
                    current_path.touch()
                    self.history_segment_started_ms[stream] = now_ms
                with open(current_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                self._mark_manifest_dirty()
                self._write_manifest_if_due(now_ms=now_ms)
            except Exception as exc:
                self._log_write_failure(f"recording history entry {stream}/{kind}", exc)
                envelope = None
        self._compress_rotated(rotated)
        if envelope is not None:
            self._prune_retention(now_ms=now_ms)
        return envelope

    def record_fill(
        self,
        payload: dict,
        *,
        ts: Optional[int] = None,
        symbol: Optional[str] = None,
        pside: Optional[str] = None,
        raw_payload: Any = None,
    ) -> Optional[dict]:
        if not self.retain_fills:
            return None
        entry_payload = dict(payload or {})
        if self.include_raw_fill_payloads and raw_payload is not None:
            entry_payload["raw"] = raw_payload
        return self.record_history_entry(
            "fills",
            "fill",
            entry_payload,
            ts=ts,
            symbol=symbol,
            pside=pside,
        )

    def record_price_tick(
        self,
        symbol: str,
        last: float,
        *,
        ts: Optional[int] = None,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        source: Optional[str] = None,
    ) -> Optional[dict]:
        with self._history_cursor_lock:
            if not self.retain_price_ticks:
                return None
            now_ms = self._now_ms() if ts is None else int(ts)
            symbol = str(symbol)
            last_emitted_ms = int(self._last_price_tick_emitted_ms.get(symbol, 0))
            if (
                self.price_tick_min_interval_ms > 0
                and last_emitted_ms
                and now_ms - last_emitted_ms < self.price_tick_min_interval_ms
            ):
                return None
            entry_payload = {"last": float(last)}
            if bid is not None:
                entry_payload["bid"] = float(bid)
            if ask is not None:
                entry_payload["ask"] = float(ask)
            if source is not None:
                entry_payload["source"] = str(source)
            entry = self.record_history_entry(
                "price_ticks",
                "price_tick",
                entry_payload,
                ts=now_ms,
                symbol=symbol,
            )
            if entry is not None:
                self._last_price_tick_emitted_ms[symbol] = now_ms
            return entry

    def completed_hour_rollup_due(self, symbol: str, ts: int) -> bool:
        """Allow a minute observer to skip work for an already published hour."""
        with self._history_cursor_lock:
            if not (self.retain_candles and self.emit_completed_candles):
                return False
            symbol = str(symbol)
            native_ts = self._last_candle_ts_by_key.get((symbol, "1h"))
            rollup_ts = self._last_hour_rollup_ts.get(symbol)
            return all(last_ts is None or ts > last_ts for last_ts in (native_ts, rollup_ts))

    def record_completed_hour_rollup(self, symbol: str, candle: dict) -> Optional[dict]:
        """Append a derived hour while retaining the independent native cursor."""
        with self._history_cursor_lock:
            symbol = str(symbol)
            ts = int(candle["ts"])
            if not self.completed_hour_rollup_due(symbol, ts):
                return None
            entry = self.record_history_entry(
                "candles_1h",
                "completed_candle",
                {**candle, "source": "minute_rollup"},
                ts=ts,
                symbol=symbol,
                timeframe="1h",
            )
            if entry is not None:
                self._last_hour_rollup_ts[symbol] = ts
            return entry

    def record_completed_candles(
        self,
        symbol: str,
        timeframe: str,
        candles: Iterable[dict],
    ) -> list[dict]:
        with self._history_cursor_lock:
            if not (self.retain_candles and self.emit_completed_candles):
                return []
            timeframe = str(timeframe)
            stream = f"candles_{timeframe}"
            key = (str(symbol), timeframe)
            last_known_ts = self._last_candle_ts_by_key.get(key)
            eligible = []
            for candle in candles:
                ts = int(candle["ts"])
                if last_known_ts is None or ts > last_known_ts:
                    eligible.append((ts, candle))
            if not eligible:
                return []
            latest_ts, latest_candle = max(reversed(eligible), key=lambda row: row[0])
            cutoff_ts = latest_ts - 48 * 60 * 60 * 1000
            if last_known_ts is None:
                to_emit = [(latest_ts, latest_candle)]
            else:
                to_emit = sorted(
                    (row for row in eligible if row[0] >= cutoff_ts),
                    key=lambda row: row[0],
                )
            emitted: list[dict] = []
            for ts, candle in to_emit:
                entry = self.record_history_entry(
                    stream,
                    "completed_candle",
                    dict(candle),
                    ts=ts,
                    symbol=symbol,
                    timeframe=timeframe,
                )
                if entry is None:
                    break
                emitted.append(entry)
                self._last_candle_ts_by_key[key] = ts
            return emitted

    def record_event(
        self,
        kind: str,
        tags: Iterable[str],
        payload: Optional[dict] = None,
        *,
        ts: Optional[int] = None,
        symbol: Optional[str] = None,
        pside: Optional[str] = None,
        allow_rotation: bool = True,
    ) -> Optional[dict]:
        result, _timing = self._record_event_timed(
            kind,
            tags,
            payload,
            ts=ts,
            symbol=symbol,
            pside=pside,
            consume_pending_retention_timing=False,
            allow_rotation=allow_rotation,
        )
        return result

    def _record_event_timed(
        self,
        kind: str,
        tags: Iterable[str],
        payload: Optional[dict] = None,
        *,
        ts: Optional[int] = None,
        symbol: Optional[str] = None,
        pside: Optional[str] = None,
        consume_pending_retention_timing: bool = True,
        allow_rotation: bool = True,
        allow_retention: bool = True,
    ) -> tuple[Optional[dict], dict[str, int]]:
        timing = _empty_monitor_event_phase_timing()
        lock_wait_started_ns = time.monotonic_ns()
        rotated = None
        with self._lock:
            timing["lock_wait_ns"] = max(0, time.monotonic_ns() - lock_wait_started_ns)
            now_ms = self._now_ms() if ts is None else int(ts)
            try:
                persist_started_ns = time.monotonic_ns()
                try:
                    envelope = {
                        "ts": now_ms,
                        "seq": self.seq + 1,
                        "kind": str(kind),
                        "tags": [str(tag) for tag in tags],
                        "exchange": self.exchange,
                        "user": self.user,
                        "payload": payload or {},
                    }
                    if symbol is not None:
                        envelope["symbol"] = str(symbol)
                    if pside is not None:
                        envelope["pside"] = str(pside)
                    line = self._serialize_event_line(envelope)
                finally:
                    timing["persist_ns"] = max(0, time.monotonic_ns() - persist_started_ns)

                if allow_rotation:
                    rotation_started_ns = time.monotonic_ns()
                    try:
                        rotated = self._rotate_events_if_needed(now_ms=now_ms)
                    finally:
                        timing["rotation_ns"] = max(
                            0, time.monotonic_ns() - rotation_started_ns
                        )

                persist_started_ns = time.monotonic_ns()
                try:
                    # Reserve before append: an I/O failure may still leave a complete row.
                    self.seq = envelope["seq"]
                    with open(self.current_events_path, "a", encoding="utf-8") as f:
                        f.write(line + "\n")
                finally:
                    timing["persist_ns"] += max(0, time.monotonic_ns() - persist_started_ns)

                maintenance_started_ns = time.monotonic_ns()
                try:
                    self._mark_manifest_dirty()
                    manifest_checkpoint_started_ns: int | None = None

                    def on_manifest_checkpoint_attempt() -> None:
                        nonlocal manifest_checkpoint_started_ns
                        manifest_checkpoint_started_ns = time.monotonic_ns()
                        timing["manifest_checkpoint_count"] += 1

                    try:
                        self._write_manifest_if_due(
                            now_ms=now_ms, on_attempt=on_manifest_checkpoint_attempt
                        )
                    finally:
                        if manifest_checkpoint_started_ns is not None:
                            manifest_checkpoint_ns = max(
                                0, time.monotonic_ns() - manifest_checkpoint_started_ns
                            )
                            timing["manifest_checkpoint_ns_total"] += manifest_checkpoint_ns
                            timing["manifest_checkpoint_ns_max"] = max(
                                timing["manifest_checkpoint_ns_max"], manifest_checkpoint_ns
                            )
                finally:
                    timing["maintenance_ns"] = max(
                        0, time.monotonic_ns() - maintenance_started_ns
                    )
            except Exception as exc:
                self._log_write_failure(f"recording event {kind}", exc)
                envelope = None
        if rotated is not None:
            rotation_started_ns = time.monotonic_ns()
            self._compress_rotated(rotated)
            timing["rotation_ns"] += time.monotonic_ns() - rotation_started_ns
        if envelope is not None and allow_retention:
            maintenance_started_ns = time.monotonic_ns()
            retention_started_ns: int | None = None
            retention_thread_cpu_started_ns: int | None = None

            def on_retention_run() -> None:
                nonlocal retention_started_ns, retention_thread_cpu_started_ns
                retention_started_ns = time.monotonic_ns()
                retention_thread_cpu_started_ns = self._thread_cpu_time_ns()
                timing["retention_run_count"] += 1

            def on_retention_phase(phase: str, duration_ns: int) -> None:
                total_key = f"retention_{phase}_ns_total"
                max_key = f"retention_{phase}_ns_max"
                duration_ns = max(0, int(duration_ns))
                timing[total_key] += duration_ns
                timing[max_key] = max(timing[max_key], duration_ns)

            def on_retention_counter(counter: str) -> None:
                timing[f"retention_{counter}"] += 1

            if consume_pending_retention_timing:
                self._prune_retention(
                    now_ms=now_ms,
                    on_run=on_retention_run,
                    on_phase=on_retention_phase,
                    on_counter=on_retention_counter,
                )
            else:
                self._prune_retention(now_ms=now_ms)
            if consume_pending_retention_timing:
                if retention_started_ns is not None:
                    retention_thread_cpu_finished_ns = (
                        self._thread_cpu_time_ns()
                        if retention_thread_cpu_started_ns is not None
                        else None
                    )
                    retention_ns = max(
                        0, time.monotonic_ns() - retention_started_ns
                    )
                    timing["retention_ns_total"] += retention_ns
                    timing["retention_ns_max"] = max(
                        timing["retention_ns_max"], retention_ns
                    )
                    if retention_thread_cpu_finished_ns is not None:
                        retention_thread_cpu_ns = max(
                            0,
                            retention_thread_cpu_finished_ns
                            - int(retention_thread_cpu_started_ns),
                        )
                        retention_non_cpu_ns = max(
                            0, retention_ns - retention_thread_cpu_ns
                        )
                        timing["retention_thread_cpu_ns_total"] += (
                            retention_thread_cpu_ns
                        )
                        timing["retention_thread_cpu_ns_max"] = max(
                            timing["retention_thread_cpu_ns_max"],
                            retention_thread_cpu_ns,
                        )
                        timing["retention_non_cpu_ns_total"] += (
                            retention_non_cpu_ns
                        )
                        timing["retention_non_cpu_ns_max"] = max(
                            timing["retention_non_cpu_ns_max"],
                            retention_non_cpu_ns,
                        )
            timing["maintenance_ns"] += time.monotonic_ns() - maintenance_started_ns
        if consume_pending_retention_timing:
            self._consume_pending_retention_timing(timing)
        return envelope, timing

    def record_error(
        self,
        kind: str,
        error: Exception,
        *,
        tags: Optional[Iterable[str]] = None,
        payload: Optional[dict] = None,
        ts: Optional[int] = None,
        symbol: Optional[str] = None,
        pside: Optional[str] = None,
    ) -> Optional[dict]:
        error_payload = _safe_monitor_error_context(payload)
        error_payload["error_type"] = bounded_exception_type(error)
        return self.record_event(
            kind,
            tags or ("error",),
            error_payload,
            ts=ts,
            symbol=symbol,
            pside=pside,
        )

    def write_snapshot(
        self, snapshot: dict, *, ts: Optional[int] = None, force: bool = False,
        cancelled: threading.Event | None = None,
    ) -> bool:
        with self._snapshot_write_lock:
            try:
                with self._lock:
                    now_ms = self._now_ms() if ts is None else int(ts)
                    if not force and self.last_snapshot_ms and (
                        now_ms - self.last_snapshot_ms < self.snapshot_interval_ms
                    ):
                        return False
                    payload = dict(snapshot)
                    payload["schema_version"] = self.schema_version
                    meta = dict(payload.get("meta") or {})
                    meta.setdefault("exchange", self.exchange)
                    meta.setdefault("user", self.user)
                    meta.setdefault("runtime", deepcopy(self.runtime_identity))
                    meta["snapshot_ts_ms"] = now_ms
                    meta["seq"] = self.seq
                    payload["meta"] = meta
                # This snapshot represents the captured sequence. Event
                # publication may advance while its file is being written.
                if cancelled is None:
                    _atomic_write_json(self.state_latest_path, payload)
                else:
                    def publish(temp_path: Path, final_path: Path) -> None:
                        # Teardown takes the same lock to flush the old manifest.
                        # A cancelled worker can finish its private temporary file
                        # without publishing into a replacement publisher's root.
                        with self._lock:
                            if not cancelled.is_set():
                                os.replace(temp_path, final_path)

                    _atomic_write_json(self.state_latest_path, payload, publish=publish)
                rotated = None
                checkpoint = None
                with self._lock:
                    if cancelled is not None and cancelled.is_set():
                        return False
                    self.last_snapshot_ms = now_ms
                    self._write_manifest(now_ms=now_ms)
                    if self.checkpoint_interval_ms > 0 and (
                        force or now_ms - self.last_checkpoint_ms >= self.checkpoint_interval_ms
                    ):
                        checkpoint = self._rotated_path(
                            self.checkpoints_dir,
                            f"state.{self._segment_label(now_ms)}",
                            ".json",
                        )
                if checkpoint is not None:
                    def publish_checkpoint(temp_path: Path, final_path: Path) -> None:
                        nonlocal rotated
                        with self._lock:
                            if cancelled is not None and cancelled.is_set():
                                return
                            os.replace(temp_path, final_path)
                            if self.compress_rotated_segments:
                                with self._compression_lock:
                                    if not (
                                        self._compression_closed
                                        or self._compression_abort.is_set()
                                    ):
                                        self._compressing_paths.add(final_path)
                                        self._compression_generation += 1
                                        rotated = final_path
                            self.last_checkpoint_ms = now_ms

                    _atomic_write_json(checkpoint, payload, publish=publish_checkpoint)
                self._compress_rotated(rotated)
                if cancelled is not None and cancelled.is_set():
                    return False
                self._prune_retention(now_ms=now_ms)
                return True
            except Exception as exc:
                with self._lock:
                    self._log_write_failure("writing snapshot", exc)
                return False

    def flush(self, timeout: float = _COMPRESSION_CLOSE_TIMEOUT_SECONDS) -> bool:
        """Drain background compression and deferred retention within ``timeout``, then checkpoint a dirty manifest synchronously."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        current_thread = threading.current_thread()
        start_error: Optional[Exception] = None
        with self._compression_lock:
            if self._compression_worker is current_thread:
                return False
            while True:
                recheck_pending = (
                    self._retention_cap_recheck_pending
                    and not self._compression_abort.is_set()
                )
                has_pending_work = (
                    bool(self._compression_queue)
                    or self._compression_active_path is not None
                    or self._retention_recheck_active_count > 0
                    or (recheck_pending and not self._compression_closed)
                )
                if not has_pending_work:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                if (
                    recheck_pending
                    and not self._compression_closed
                    and not self._compressing_paths
                    and not self._compression_queue
                    and self._compression_active_path is None
                    and self._retention_recheck_active_count == 0
                    and not self._retention_lock.locked()
                    and self._compression_worker is None
                ):
                    start_error = self._ensure_compression_worker_locked()
                    if start_error is not None:
                        break
                self._compression_cond.wait(timeout=remaining)
        if start_error is not None:
            logging.error(
                "[monitor] failed to start background compression worker for retention recheck: %s",
                bounded_exception_type(start_error),
            )
            return False
        with self._lock:
            if self._manifest_dirty:
                self._write_manifest()
        return True

    def close(self, timeout: float = _COMPRESSION_CLOSE_TIMEOUT_SECONDS) -> None:
        """Checkpoint the manifest synchronously, then drain/abort background compression and deferred retention within ``timeout``."""
        timeout_s = max(0.0, float(timeout))
        deadline = time.monotonic() + timeout_s
        current_thread = threading.current_thread()

        standalone_summary: Optional[dict[str, Any]] = None
        with self._compression_lock:
            self._compression_closed = True
            if (
                self._compression_close_deadline is None
                or deadline < self._compression_close_deadline
            ):
                self._compression_close_deadline = deadline
            effective_deadline = self._compression_close_deadline
            if time.monotonic() >= effective_deadline:
                self._compression_abort.set()
            if (
                self._compression_backpressure_pipeline_count == 0
                and self._unreported_compression_skips
            ):
                skips = dict(self._unreported_compression_skips)
                self._unreported_compression_skips.clear()
                standalone_summary = self._build_compression_backpressure_summary(
                    skips,
                    queue_depth=len(self._compression_queue),
                    queue_maxsize=int(self._compression_queue_max_size),
                    skipped_total=int(self._compression_skipped_total),
                )
            self._compression_cond.notify_all()
        if standalone_summary is not None:
            self._record_standalone_compression_backpressure(
                standalone_summary,
                allow_retention=False,
            )

        with self._lock:
            self._write_manifest()

        start_error: Optional[Exception] = None
        workers: list[threading.Thread] = []
        timed_out = False
        with self._compression_lock:
            while True:
                for thread in (
                    self._compression_worker,
                    self._compression_exiting_worker,
                ):
                    if (
                        thread is not None
                        and thread is not current_thread
                        and thread not in workers
                    ):
                        workers.append(thread)
                recheck_pending = (
                    self._retention_cap_recheck_pending
                    and not self._compression_abort.is_set()
                )
                has_pending_work = (
                    bool(self._compression_queue)
                    or self._compression_active_path is not None
                    or self._retention_recheck_active_count > 0
                    or recheck_pending
                    or (
                        self._compression_worker is not None
                        and self._compression_worker is not current_thread
                    )
                )
                if not has_pending_work:
                    if self._compression_abort.is_set():
                        self._retention_cap_recheck_pending = False
                        self._retention_cap_recheck_now_ms = None
                    break
                close_deadline = (
                    self._compression_close_deadline
                    if self._compression_close_deadline is not None
                    else deadline
                )
                remaining = close_deadline - time.monotonic()
                if remaining <= 0.0:
                    timed_out = True
                    self._compression_abort.set()
                    self._compression_cond.notify_all()
                    break
                if (
                    recheck_pending
                    and not self._compressing_paths
                    and not self._compression_queue
                    and self._compression_active_path is None
                    and self._retention_recheck_active_count == 0
                    and not self._retention_lock.locked()
                    and self._compression_worker is None
                ):
                    start_error = self._ensure_compression_worker_locked()
                    if self._compression_worker is not None and (
                        self._compression_worker is not current_thread
                        and self._compression_worker not in workers
                    ):
                        workers.append(self._compression_worker)
                    if start_error is not None:
                        break
                self._compression_cond.wait(timeout=remaining)
        if start_error is not None:
            logging.error(
                "[monitor] failed to start background compression worker for retention recheck during close: %s",
                bounded_exception_type(start_error),
            )

        for worker in workers:
            remaining = max(0.0, deadline - time.monotonic())
            worker.join(timeout=remaining)
            if worker.is_alive():
                timed_out = True

        if timed_out:
            self._compression_abort.set()
            with self._compression_lock:
                dropped = list(self._compression_queue)
                self._compression_queue.clear()
                self._compression_queued_paths.clear()
                self._compressing_paths.difference_update(dropped)
                self._compression_generation += 1
                self._retention_cap_recheck_pending = False
                self._retention_cap_recheck_now_ms = None
                self._compression_cond.notify_all()
            logging.warning(
                "[monitor] background compression did not finish within %.2fs; aborting remaining work",
                timeout_s,
            )
            grace = min(0.02, timeout_s * 0.5)
            for worker in workers:
                if worker.is_alive():
                    worker.join(timeout=grace)

        with self._compression_lock:
            any_alive = any(worker.is_alive() for worker in workers)
            if not any_alive:
                self._compression_queue.clear()
                self._compression_queued_paths.clear()
                self._compressing_paths.clear()
                self._compression_active_path = None
                self._compression_generation += 1
                self._retention_cap_recheck_pending = False
                self._retention_cap_recheck_now_ms = None
                if (
                    self._compression_worker is not None
                    and not self._compression_worker.is_alive()
                ):
                    self._compression_worker = None
                if (
                    self._compression_exiting_worker is not None
                    and not self._compression_exiting_worker.is_alive()
                ):
                    self._compression_exiting_worker = None
                self._compression_cond.notify_all()
            elif (
                self._compression_exiting_worker is not None
                and not self._compression_exiting_worker.is_alive()
            ):
                self._compression_exiting_worker = None
