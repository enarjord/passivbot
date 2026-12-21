import asyncio
import errno
import gzip
import json
import logging
import os
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from monitor_publisher import MonitorPublisher
import monitor_publisher as monitor_publisher_module


def _make_publisher(tmp_path, **overrides):
    params = {
        "exchange": "bybit",
        "user": "user01",
        "root_dir": str(tmp_path),
        "snapshot_interval_seconds": 1.0,
        "checkpoint_interval_minutes": 10.0,
        "event_rotation_mib": 128.0,
        "event_rotation_minutes": 60.0,
        "retain_days": 7.0,
        "max_total_bytes": 1_000_000,
        "compress_rotated_segments": False,
        "retain_price_ticks": True,
        "retain_candles": True,
        "retain_fills": True,
        "price_tick_min_interval_ms": 500,
        "emit_completed_candles": True,
        "include_raw_fill_payloads": False,
    }
    params.update(overrides)
    return MonitorPublisher(**params)


def test_monitor_publisher_writes_manifest_events_and_snapshot(tmp_path):
    runtime = {"schema_version": 1, "run_id": "run-123"}
    publisher = _make_publisher(tmp_path, runtime_identity=runtime, event_rotation_mib=2.5)

    event = publisher.record_event("bot.start", ("bot", "lifecycle"), {"status": "starting"}, ts=1000)
    assert event["seq"] == 1
    publisher.record_error(
        "error.bot", RuntimeError("boom"), payload={"source": "start_bot"}, ts=1001
    )
    publisher.close()

    root = tmp_path / "bybit" / "user01"
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["last_seq"] == 2
    assert manifest["capabilities"]["history"] is True
    assert manifest["capabilities"]["history_streams"]["fills"] is True
    assert manifest["runtime"] == runtime
    assert publisher.event_rotation_bytes == 2_621_440
    assert manifest["config"]["event_rotation_mb"] == 2.5

    events = [json.loads(line) for line in (root / "events" / "current.ndjson").read_text().splitlines()]
    assert [event["kind"] for event in events] == ["bot.start", "error.bot"]
    assert events[1]["payload"]["error_type"] == "RuntimeError"
    assert events[1]["payload"]["source"] == "start_bot"

    written = publisher.write_snapshot(
        {"meta": {"custom": "value"}, "account": {"balance_raw": 123.0}},
        ts=2000,
        force=True,
    )
    assert written is True
    snapshot = json.loads((root / "state.latest.json").read_text())
    assert snapshot["meta"]["custom"] == "value"
    assert snapshot["meta"]["seq"] == 2
    assert snapshot["meta"]["runtime"] == runtime
    assert snapshot["account"]["balance_raw"] == 123.0


def test_monitor_publisher_record_error_redacts_diagnostic_fields_and_keeps_safe_context(
    tmp_path,
):
    publisher = _make_publisher(tmp_path)
    secret = "https://api.example.test/private?api_key=top-secret Authorization: Bearer top-secret"
    schemeless_secret = "api.example.test/private/api_key/top-secret"
    schemeless_url = "api.kucoin.com/api/v1/accounts"
    opaque_token = (
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dGhpc19pc19vcGFxdWVfYnl0ZXM"
    )

    class Unrenderable:
        def __str__(self):
            raise RuntimeError(secret)

    event = publisher.record_error(
        "error.bot",
        RuntimeError(secret),
        tags=("error", "bot"),
        payload={
            "source": "start_bot",
            "operation": "load_account",
            "attempt": 1_234_567_890_123_456_789,
            "status": schemeless_url,
            "count": 1 << 80,
            "stage": "init_markets",
            "endpoint": schemeless_secret,
            "code": "api_key_top-secret",
            "action": "sk_live_123456",
            "cycle_id": opaque_token,
            "detail": Unrenderable(),
            "message": secret,
            "error": secret,
            "error_repr": secret,
            "exception": secret,
            "traceback": secret,
            "url": secret,
            "raw_response": secret,
            "authorization": secret,
            "context": {
                "operation": "load_account",
                "response_body": secret,
                "nested": {"request_headers": secret, "safe": "kept"},
            },
        },
        ts=1_234,
        symbol="BTC/USDT:USDT",
        pside="long",
    )

    assert event["ts"] == 1_234
    assert event["seq"] == 1
    assert event["kind"] == "error.bot"
    assert event["tags"] == ["error", "bot"]
    assert event["symbol"] == "BTC/USDT:USDT"
    assert event["pside"] == "long"
    assert event["payload"] == {
        "source": "start_bot",
        "stage": "init_markets",
        "error_type": "RuntimeError",
    }

    opaque_event = publisher.record_error(
        "error.bot",
        RuntimeError("safe"),
        payload={
            "source": opaque_token,
            "stage": opaque_token,
            "status": opaque_token,
            "attempt": 1_234_567_890_123_456_789,
            "count": 123_456_789_012_345_678,
        },
        ts=1_235,
    )
    assert opaque_event["payload"] == {"error_type": "RuntimeError"}

    serialized = publisher.current_events_path.read_text()
    assert secret not in serialized
    assert schemeless_secret not in serialized
    assert schemeless_url not in serialized
    assert opaque_token not in serialized
    assert publisher.record_event("bot.stop", ("bot",), ts=1_236)["seq"] == 3
    assert len(publisher.current_events_path.read_text().splitlines()) == 3


def test_monitor_publisher_record_error_bounds_pathological_exception_type(tmp_path):
    publisher = _make_publisher(tmp_path)
    pathological_error = type("Error" + "X" * 512, (Exception,), {})

    event = publisher.record_error("error.bot", pathological_error("safe"))

    assert event["payload"]["error_type"] == "Exception"


def test_monitor_publisher_record_error_contains_hostile_type_metadata(tmp_path):
    publisher = _make_publisher(tmp_path)
    secret = "api_key=monitor-type-secret"

    class _HostileExceptionMeta(type):
        @property
        def __name__(cls):
            raise RuntimeError(secret)

    class _HostileError(RuntimeError, metaclass=_HostileExceptionMeta):
        pass

    original = _HostileError(secret)
    try:
        try:
            raise original
        except _HostileError as error:
            event = publisher.record_error("error.exchange", error)
            raise
    except _HostileError as reraised:
        assert reraised is original

    assert event["payload"]["error_type"] == "Error"
    assert secret not in publisher.current_events_path.read_text()

    sensitive_type = type("ApiKeyProdSecret", (RuntimeError,), {})
    sensitive_event = publisher.record_error("error.exchange", sensitive_type(secret))
    assert sensitive_event["payload"]["error_type"] == "RuntimeError"
    assert secret not in publisher.current_events_path.read_text()


def test_monitor_publisher_records_fills_ticks_and_completed_candles(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path, price_tick_min_interval_ms=500)
    monkeypatch.setattr(publisher, "_now_ms", lambda: 300_000)

    publisher.record_fill(
        {"id": "fill-1", "qty": 0.01, "price": 100000.0},
        ts=1000,
        symbol="BTC/USDT:USDT",
        pside="long",
    )
    assert publisher.record_price_tick("BTC/USDT:USDT", 100000.0, ts=2000) is not None
    assert publisher.record_price_tick("BTC/USDT:USDT", 100100.0, ts=2200) is None
    assert publisher.record_price_tick("BTC/USDT:USDT", 100200.0, ts=2600) is not None

    emitted_first = publisher.record_completed_candles(
        "BTC/USDT:USDT",
        "1m",
        [
            {"ts": 60_000, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "bv": 10.0},
            {"ts": 120_000, "o": 1.5, "h": 2.5, "l": 1.0, "c": 2.0, "bv": 11.0},
            {"ts": 180_000, "o": 2.0, "h": 3.0, "l": 1.5, "c": 2.5, "bv": 12.0},
        ],
    )
    emitted_second = publisher.record_completed_candles(
        "BTC/USDT:USDT",
        "1m",
        [
            {"ts": 120_000, "o": 1.5, "h": 2.5, "l": 1.0, "c": 2.0, "bv": 11.0},
            {"ts": 180_000, "o": 2.0, "h": 3.0, "l": 1.5, "c": 2.5, "bv": 12.0},
            {"ts": 240_000, "o": 2.5, "h": 3.5, "l": 2.0, "c": 3.0, "bv": 13.0},
            {"ts": 300_000, "o": 3.0, "h": 4.0, "l": 2.5, "c": 3.5, "bv": 14.0},
        ],
    )

    assert len(emitted_first) == 1
    assert emitted_first[0]["payload"]["ts"] == 180_000
    assert len(emitted_second) == 2
    assert [entry["payload"]["ts"] for entry in emitted_second] == [240_000, 300_000]

    root = tmp_path / "bybit" / "user01" / "history"
    fills = [json.loads(line) for line in (root / "fills.current.ndjson").read_text().splitlines()]
    ticks = [json.loads(line) for line in (root / "price_ticks.current.ndjson").read_text().splitlines()]
    candles = [json.loads(line) for line in (root / "candles_1m.current.ndjson").read_text().splitlines()]

    assert len(fills) == 1
    assert fills[0]["kind"] == "fill"
    assert fills[0]["symbol"] == "BTC/USDT:USDT"
    assert len(ticks) == 2
    assert [entry["payload"]["last"] for entry in ticks] == [100000.0, 100200.0]
    assert [entry["payload"]["ts"] for entry in candles] == [180_000, 240_000, 300_000]


def test_monitor_hour_rollup_preserves_delayed_native_hours(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path, event_rotation_minutes=240.0)
    monkeypatch.setattr(publisher, "_now_ms", lambda: 4 * 3_600_000)
    symbol = "BTC/USDT:USDT"
    earlier, missing, latest = (
        {"ts": hour * 3_600_000, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "bv": 3.0}
        for hour in (1, 2, 3)
    )
    publisher.record_completed_candles(symbol, "1h", [earlier])
    assert publisher.record_completed_hour_rollup(symbol, latest) is not None
    assert publisher.record_completed_hour_rollup(symbol, latest) is None
    publisher.record_completed_candles(symbol, "1h", [missing, latest])
    assert publisher.record_completed_candles(symbol, "1h", [missing]) == []
    assert publisher.record_completed_candles(symbol, "1h", [latest]) == []

    path = publisher.history_dir / "candles_1h.current.ndjson"
    observations = [json.loads(line)["payload"] for line in path.read_text().splitlines()]
    assert observations == [
        earlier,
        {**latest, "source": "minute_rollup"},
        missing,
        latest,
    ]


def test_monitor_publisher_includes_raw_fill_payload_when_enabled(tmp_path):
    publisher = _make_publisher(tmp_path, include_raw_fill_payloads=True)

    publisher.record_fill(
        {"id": "fill-1", "qty": 0.01, "price": 100000.0},
        ts=1000,
        symbol="BTC/USDT:USDT",
        pside="long",
        raw_payload={"exchange_id": "abc"},
    )

    root = tmp_path / "bybit" / "user01" / "history"
    fills = [json.loads(line) for line in (root / "fills.current.ndjson").read_text().splitlines()]
    assert fills[0]["payload"]["raw"] == {"exchange_id": "abc"}


def test_monitor_publisher_rotates_event_segments(tmp_path):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.00001,
        event_rotation_minutes=60.0,
    )

    publisher.record_event("one", ("test",), {"blob": "x" * 4000}, ts=1000)
    publisher.record_event("two", ("test",), {"blob": "y" * 4000}, ts=2000)

    events_dir = tmp_path / "bybit" / "user01" / "events"
    rotated = [path for path in events_dir.iterdir() if path.name != "current.ndjson"]
    assert rotated, "expected at least one rotated event file"
    rotated_lines = rotated[0].read_text().splitlines()
    current_lines = (events_dir / "current.ndjson").read_text().splitlines()
    assert len(rotated_lines) == 1
    assert json.loads(rotated_lines[0])["kind"] == "one"
    assert len(current_lines) == 1
    assert json.loads(current_lines[0])["kind"] == "two"


@pytest.mark.parametrize("stream", ["events", "fills"])
def test_monitor_publisher_creates_current_segment_before_gzip(tmp_path, monkeypatch, stream):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.00001,
        compress_rotated_segments=True,
    )
    if stream == "events":
        current = publisher.current_events_path

        def record(kind, ts):
            return publisher.record_event(kind, ("test",), {"label": kind}, ts=ts)
    else:
        current = publisher.history_dir / "fills.current.ndjson"

        def record(kind, ts):
            return publisher.record_history_entry(stream, kind, {"label": kind}, ts=ts)

    assert record("one", 1000) is not None
    old_inode = current.stat().st_ino
    gzip_file = publisher._gzip_file
    archived = []

    def gzip_after_current_exists(rotated):
        assert rotated.stat().st_ino == old_inode
        current_stat = current.stat()
        assert current_stat.st_ino != old_inode
        assert not publisher._lock._is_owned()
        assert json.loads(current.read_bytes())["kind"] == "two"
        started_ms = (
            publisher.current_segment_started_ms
            if stream == "events"
            else publisher.history_segment_started_ms[stream]
        )
        assert started_ms == 2000
        archived.append(gzip_file(rotated))

    monkeypatch.setattr(publisher, "_gzip_file", gzip_after_current_exists)

    assert record("two", 2000) is not None
    assert publisher.flush(timeout=5.0) is True
    publisher.close()
    (archive,) = archived
    assert json.loads(gzip.decompress(archive.read_bytes()))["kind"] == "one"
    assert json.loads(current.read_bytes())["kind"] == "two"


def test_monitor_publisher_concurrent_event_writes_keep_seq_and_manifest(tmp_path):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.00001,
        event_rotation_minutes=60.0,
    )
    n_threads = 4
    n_per_thread = 50
    results = []
    errors = []
    results_lock = threading.Lock()

    def write_events(worker_no):
        try:
            for event_no in range(n_per_thread):
                event = publisher.record_event(
                    "stress.event",
                    ("test",),
                    {"worker": worker_no, "event": event_no, "blob": "x" * 200},
                )
                if event_no % 10 == 0:
                    assert publisher.write_snapshot({"worker": worker_no}, force=True)
                with results_lock:
                    results.append(event)
        except Exception as exc:
            with results_lock:
                errors.append(exc)

    threads = [threading.Thread(target=write_events, args=(idx,)) for idx in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)

    assert errors == []
    assert len(results) == n_threads * n_per_thread
    assert all(event is not None for event in results)
    seqs = sorted(event["seq"] for event in results)
    assert seqs == list(range(1, n_threads * n_per_thread + 1))

    publisher.close()
    root = tmp_path / "bybit" / "user01"
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["last_seq"] == n_threads * n_per_thread
    event_lines = []
    for path in sorted((root / "events").glob("*.ndjson")):
        event_lines.extend(path.read_text().splitlines())
    assert len(event_lines) == n_threads * n_per_thread
    assert not list(root.rglob("*.tmp"))


def test_monitor_disk_full_errors_are_coalesced(tmp_path, monkeypatch, caplog):
    publisher = _make_publisher(tmp_path)

    def fail_write(path, payload):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(monitor_publisher_module, "_atomic_write_json", fail_write)

    with caplog.at_level(logging.ERROR):
        publisher._write_manifest()
        publisher._write_manifest()
        publisher.write_snapshot({}, force=True)

    messages = [record.message for record in caplog.records]
    disk_messages = [msg for msg in messages if "disk full" in msg]
    assert len(disk_messages) == 1
    assert "suppressing repeat disk-full monitor errors for 60s" in disk_messages[0]


def test_monitor_manifest_coalesces_event_and_history_writes_within_cadence(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, snapshot_interval_seconds=1.0)
    original_atomic_write = monitor_publisher_module._atomic_write_json
    manifest_writes = []

    def count_manifest_writes(path, payload):
        if path == publisher.manifest_path:
            manifest_writes.append(payload)
        return original_atomic_write(path, payload)

    monkeypatch.setattr(monitor_publisher_module, "_atomic_write_json", count_manifest_writes)
    monkeypatch.setattr(publisher, "_monotonic_ms", lambda: 1_001)
    publisher._last_manifest_write_monotonic_ms = 1_000
    for offset in range(1, 6):
        assert publisher.record_event("test.event", ("test",), ts=1_000 + offset)
        assert publisher.record_history_entry(
            "fills", "fill", {"id": offset}, ts=1_000 + offset
        )

    assert manifest_writes == []
    assert publisher._manifest_dirty is True
    root = tmp_path / "bybit" / "user01"
    assert len((root / "events" / "current.ndjson").read_text().splitlines()) == 5
    assert len((root / "history" / "fills.current.ndjson").read_text().splitlines()) == 5


def test_monitor_manifest_checkpoints_latest_seq_after_cadence_expires(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path, snapshot_interval_seconds=1.0)
    original_atomic_write = monitor_publisher_module._atomic_write_json
    manifest_writes = []

    def count_manifest_writes(path, payload):
        if path == publisher.manifest_path:
            manifest_writes.append(payload)
        return original_atomic_write(path, payload)

    monkeypatch.setattr(monitor_publisher_module, "_atomic_write_json", count_manifest_writes)
    monkeypatch.setattr(publisher, "_monotonic_ms", lambda: 2_000)
    publisher._last_manifest_write_monotonic_ms = 1_000
    event = publisher.record_event("test.event", ("test",), ts=2_000)

    assert event["seq"] == 1
    assert len(manifest_writes) == 1
    assert manifest_writes[0]["last_seq"] == 1
    assert publisher._manifest_dirty is False


def test_monitor_manifest_cadence_ignores_old_and_decreasing_record_timestamps(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, snapshot_interval_seconds=1.0)
    original_atomic_write = monitor_publisher_module._atomic_write_json
    manifest_writes = []

    def count_manifest_writes(path, payload):
        if path == publisher.manifest_path:
            manifest_writes.append(payload)
        return original_atomic_write(path, payload)

    monkeypatch.setattr(monitor_publisher_module, "_atomic_write_json", count_manifest_writes)
    monkeypatch.setattr(publisher, "_monotonic_ms", lambda: 1_001)
    publisher._last_manifest_write_monotonic_ms = 1_000

    assert publisher.record_history_entry("fills", "fill", {"id": 1}, ts=10_000)
    assert publisher.record_history_entry("fills", "fill", {"id": 2}, ts=5_000)
    assert publisher.record_history_entry("fills", "fill", {"id": 3}, ts=1)

    assert manifest_writes == []
    assert publisher._manifest_dirty is True


def test_monitor_failed_due_manifest_checkpoint_retries_on_next_write(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path, snapshot_interval_seconds=1.0)
    original_atomic_write = monitor_publisher_module._atomic_write_json
    manifest_attempts = []

    def fail_first_manifest_write(path, payload):
        if path == publisher.manifest_path:
            manifest_attempts.append(payload)
            if len(manifest_attempts) == 1:
                raise OSError(errno.ENOSPC, "No space left on device")
        return original_atomic_write(path, payload)

    monkeypatch.setattr(
        monitor_publisher_module, "_atomic_write_json", fail_first_manifest_write
    )
    monkeypatch.setattr(publisher, "_monotonic_ms", lambda: 2_000)
    publisher._last_manifest_write_monotonic_ms = 1_000

    first = publisher.record_event("test.event", ("test",), ts=2_000)
    assert first["seq"] == 1
    assert publisher._manifest_dirty is True
    assert publisher._manifest_retry_needed is True

    second = publisher.record_event("test.event", ("test",), ts=2_001)
    assert second["seq"] == 2
    assert len(manifest_attempts) == 2
    assert publisher._manifest_dirty is False
    assert publisher._manifest_retry_needed is False
    manifest = json.loads(publisher.manifest_path.read_text())
    assert manifest["last_seq"] == 2


def test_monitor_recovers_seq_from_stale_manifest_after_unclean_restart(tmp_path):
    publisher = _make_publisher(tmp_path)
    manifest = json.loads(publisher.manifest_path.read_text())
    manifest["last_seq"] = 3
    publisher.manifest_path.write_text(json.dumps(manifest) + "\n")
    publisher.current_events_path.write_text(
        publisher._serialize_event_line({"seq": 8, "kind": "persisted"}) + "\n"
    )

    restarted = _make_publisher(tmp_path)
    assert restarted.seq == 8
    event = restarted.record_event("test.event", ("test",), ts=1_000)
    assert event["seq"] == 9


def test_monitor_recovery_skips_blank_malformed_and_invalid_utf8_trailing_rows(tmp_path):
    publisher = _make_publisher(tmp_path)
    manifest = json.loads(publisher.manifest_path.read_text())
    manifest["last_seq"] = 3
    publisher.manifest_path.write_text(json.dumps(manifest) + "\n")
    publisher.current_events_path.write_bytes(
        publisher._serialize_event_line({"seq": 8, "kind": "persisted"}).encode("utf-8")
        + b"\n\n{not-json}\n\xff\xfe\n"
    )

    restarted = _make_publisher(tmp_path)
    assert restarted.seq == 8


def test_monitor_recovery_reads_oversized_final_row_in_bounded_chunks(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path)
    oversized_row = publisher._serialize_event_line(
        {
            "seq": 42,
            "kind": "persisted",
            "payload": {
                "blob": "x"
                * (monitor_publisher_module._CURRENT_EVENTS_REVERSE_READ_BYTES * 2)
            },
        },
    ).encode("utf-8")
    publisher.current_events_path.write_bytes(oversized_row)
    original_open = open
    read_sizes = []

    class TrackingFile:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return self.file.__exit__(exc_type, exc_value, traceback)

        def __getattr__(self, name):
            return getattr(self.file, name)

        def read(self, size=-1):
            read_sizes.append(size)
            return self.file.read(size)

    def tracking_open(path, *args, **kwargs):
        file = original_open(path, *args, **kwargs)
        if path == publisher.current_events_path and args and args[0] == "rb":
            return TrackingFile(file)
        return file

    monkeypatch.setattr(monitor_publisher_module, "open", tracking_open, raising=False)

    assert publisher._max_recoverable_event_seq_in_current_segment() == 42
    assert len(read_sizes) >= 3
    assert max(read_sizes) <= monitor_publisher_module._CURRENT_EVENTS_REVERSE_READ_BYTES


def test_monitor_recovery_accepts_checksummed_crlf_row(tmp_path):
    publisher = _make_publisher(tmp_path, snapshot_interval_seconds=3600.0)
    manifest = json.loads(publisher.manifest_path.read_text())
    manifest["last_seq"] = 3
    publisher.manifest_path.write_text(json.dumps(manifest) + "\n")
    publisher.current_events_path.write_bytes(
        publisher._serialize_event_line({"seq": 8, "kind": "persisted"}).encode("utf-8")
        + b"\r\n"
    )

    restarted = _make_publisher(tmp_path, snapshot_interval_seconds=3600.0)
    event = restarted.record_event("test.after_restart", ("test",), {}, ts=2_000)

    assert restarted.seq == 9
    assert event["seq"] == 9


def test_monitor_restart_does_not_reuse_seq_after_oversized_uncheckpointed_event(tmp_path):
    publisher = _make_publisher(tmp_path, snapshot_interval_seconds=3600.0)
    first = publisher.record_event(
        "test.oversized",
        ("test",),
        {
            "blob": "x"
            * (monitor_publisher_module._CURRENT_EVENTS_REVERSE_READ_BYTES + 1024)
        },
        ts=1_000,
    )
    assert first["seq"] == 1
    assert json.loads(publisher.manifest_path.read_text())["last_seq"] == 0

    restarted = _make_publisher(tmp_path, snapshot_interval_seconds=3600.0)
    second = restarted.record_event("test.after_restart", ("test",), {}, ts=2_000)

    assert restarted.seq == 2
    assert second["seq"] == 2
    rows = [
        json.loads(line) for line in restarted.current_events_path.read_text().splitlines()
    ]
    assert [row["seq"] for row in rows] == [1, 2]


def test_monitor_recovery_ignores_lower_malformed_marker_after_newer_valid_rows(tmp_path):
    publisher = _make_publisher(tmp_path, snapshot_interval_seconds=3600.0)
    manifest = json.loads(publisher.manifest_path.read_text())
    manifest["last_seq"] = 3
    publisher.manifest_path.write_text(json.dumps(manifest) + "\n")
    corrupted_trailer = publisher._serialize_event_line(
        {"seq": 999_999, "kind": "persisted"}
    ).replace('"kind":"persisted"', '"kind":"tampered"')
    tampered_trailer_seq = publisher._serialize_event_line(
        {"seq": 42, "kind": "persisted"}
    ).replace(',"seq":42}}', ',"seq":9007199254740993}}')
    publisher.current_events_path.write_text(
        "".join(
            publisher._serialize_event_line({"seq": seq, "kind": "persisted"}) + "\n"
            for seq in range(4, 9)
        )
        + '{"seq":3,garbage}\n'
        + '{"seq":9007199254740993,garbage}\n'
        + '{"seq":3,"seq":9007199254740993}\n'
        + corrupted_trailer
        + "\n"
        + tampered_trailer_seq
        + "\n"
    )

    restarted = _make_publisher(tmp_path, snapshot_interval_seconds=3600.0)
    event = restarted.record_event("test.after_restart", ("test",), {}, ts=2_000)

    assert restarted.seq == 9
    assert event["seq"] == 9


def test_monitor_recovery_ignores_nested_seq_in_torn_event_payload(tmp_path):
    publisher = _make_publisher(tmp_path, snapshot_interval_seconds=3600.0)
    manifest = json.loads(publisher.manifest_path.read_text())
    manifest["last_seq"] = 3
    publisher.manifest_path.write_text(json.dumps(manifest) + "\n")
    publisher.current_events_path.write_text(
        "".join(
            publisher._serialize_event_line({"seq": seq, "kind": "persisted"}) + "\n"
            for seq in range(4, 9)
        )
        + '{"exchange":"x","kind":"test","payload":{"seq":9007199254740993}'
    )

    restarted = _make_publisher(tmp_path, snapshot_interval_seconds=3600.0)
    event = restarted.record_event("test.after_restart", ("test",), {}, ts=2_000)

    assert restarted.seq == 9
    assert event["seq"] == 9


def test_monitor_recovery_uses_envelope_seq_after_nested_payload_seq(tmp_path):
    publisher = _make_publisher(tmp_path, snapshot_interval_seconds=3600.0)
    event = publisher.record_event(
        "test.nested_seq",
        ("test",),
        {"seq": 999_999},
        ts=1_000,
    )
    assert event["seq"] == 1

    restarted = _make_publisher(tmp_path, snapshot_interval_seconds=3600.0)
    next_event = restarted.record_event("test.after_restart", ("test",), {}, ts=2_000)

    assert restarted.seq == 2
    assert next_event["seq"] == 2


def test_monitor_event_rotation_forces_pre_and_post_manifest_checkpoints(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path, event_rotation_mib=0.00001)
    publisher._last_manifest_write_monotonic_ms = publisher._monotonic_ms()
    assert publisher.record_event("one", ("test",), ts=1_001)
    original_write_manifest = publisher._write_manifest
    checkpoints = []

    def capture_checkpoint(**kwargs):
        checkpoints.append((publisher.seq, publisher.current_segment_started_ms))
        return original_write_manifest(**kwargs)

    monkeypatch.setattr(publisher, "_write_manifest", capture_checkpoint)
    assert publisher.record_event("two", ("test",), ts=1_002)

    assert [seq for seq, _started_ms in checkpoints] == [1, 1]
    assert checkpoints[0][1] != 1_002
    assert checkpoints[1][1] == 1_002
    manifest = json.loads(publisher.manifest_path.read_text())
    assert manifest["last_seq"] == 1
    assert manifest["current_segment_started_ms"] == 1_002


def test_monitor_event_rotation_waits_for_successful_pre_rotation_checkpoint(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, event_rotation_mib=0.00001)
    publisher._last_manifest_write_monotonic_ms = publisher._monotonic_ms()
    assert publisher.record_event("one", ("test",), ts=1_001)
    current_before = publisher.current_events_path.read_text()
    original_write_manifest = publisher._write_manifest
    attempts = []

    def fail_first_checkpoint(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            publisher._manifest_dirty = True
            publisher._manifest_retry_needed = True
            return False
        return original_write_manifest(**kwargs)

    monkeypatch.setattr(publisher, "_write_manifest", fail_first_checkpoint)

    event = publisher.record_event("two", ("test",), ts=1_002)

    assert event["seq"] == 2
    assert current_before in publisher.current_events_path.read_text()
    assert list(publisher.events_dir.glob("*.ndjson")) == [publisher.current_events_path]
    assert publisher.current_segment_started_ms != 1_002
    assert len(attempts) == 2
    assert publisher._manifest_dirty is False
    assert publisher._manifest_retry_needed is False
    assert json.loads(publisher.manifest_path.read_text())["last_seq"] == 2

    third = publisher.record_event("three", ("test",), ts=1_003)

    assert third["seq"] == 3
    rotated = [
        path
        for path in publisher.events_dir.glob("*.ndjson")
        if path != publisher.current_events_path
    ]
    assert len(rotated) == 1
    assert publisher.current_segment_started_ms == 1_003


def test_monitor_history_rotation_snapshot_and_close_force_manifest_checkpoints(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, event_rotation_mib=0.00001)
    publisher._last_manifest_write_monotonic_ms = publisher._monotonic_ms()
    original_write_manifest = publisher._write_manifest
    checkpoints = []

    def capture_checkpoint(**kwargs):
        checkpoints.append((publisher.seq, dict(publisher.history_segment_started_ms)))
        return original_write_manifest(**kwargs)

    monkeypatch.setattr(publisher, "_write_manifest", capture_checkpoint)
    assert publisher.record_history_entry("fills", "fill", {"id": 1}, ts=1_001)
    assert publisher.record_history_entry("fills", "fill", {"id": 2}, ts=1_002)
    assert len(checkpoints) == 1
    assert checkpoints[0][1]["fills"] == 1_002

    assert publisher.write_snapshot({"account": {}}, ts=1_003, force=True)
    publisher.close()
    assert len(checkpoints) == 3


def test_monitor_publisher_event_phase_timing_uses_fixed_boundaries(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path)
    clock = {"ns": 1_000_000_000}
    thread_cpu_clock = {"ns": 500_000_000}
    monkeypatch.setattr(
        monitor_publisher_module.time,
        "monotonic_ns",
        lambda: clock["ns"],
    )
    monkeypatch.setattr(
        monitor_publisher_module.time,
        "thread_time_ns",
        lambda: thread_cpu_clock["ns"],
    )

    class TimedLock:
        def __enter__(self):
            clock["ns"] += 1_000_000

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    original_dumps = monitor_publisher_module.json.dumps
    original_open = open

    def timed_dumps(*args, **kwargs):
        clock["ns"] += 3_000_000
        return original_dumps(*args, **kwargs)

    class TimedFile:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return self.file.__exit__(exc_type, exc_value, traceback)

        def write(self, value):
            clock["ns"] += 5_000_000
            return self.file.write(value)

    def timed_open(*args, **kwargs):
        return TimedFile(original_open(*args, **kwargs))

    publisher._lock = TimedLock()
    monkeypatch.setattr(
        publisher,
        "_rotate_events_if_needed",
        lambda **_kwargs: clock.__setitem__("ns", clock["ns"] + 2_000_000),
    )
    monkeypatch.setattr(
        publisher,
        "_write_manifest_if_due",
        lambda **kwargs: (
            kwargs["on_attempt"](),
            clock.__setitem__("ns", clock["ns"] + 7_000_000),
        ),
    )
    monkeypatch.setattr(
        publisher,
        "_prune_retention",
        lambda **kwargs: (
            kwargs["on_run"](),
            thread_cpu_clock.__setitem__("ns", thread_cpu_clock["ns"] + 4_000_000),
            clock.__setitem__("ns", clock["ns"] + 11_000_000),
        ),
    )
    monkeypatch.setattr(monitor_publisher_module.json, "dumps", timed_dumps)
    monkeypatch.setattr(monitor_publisher_module, "open", timed_open, raising=False)
    publisher._last_manifest_write_monotonic_ms = None

    event, timing = publisher._record_event_timed("test.event", ("test",), {"value": 1})

    assert event is not None
    assert timing == {
        "lock_wait_ns": 1_000_000,
        "rotation_ns": 2_000_000,
        "persist_ns": 8_000_000,
        "maintenance_ns": 18_000_000,
        "manifest_checkpoint_count": 1,
        "manifest_checkpoint_ns_total": 7_000_000,
        "manifest_checkpoint_ns_max": 7_000_000,
        "retention_run_count": 1,
        "retention_ns_total": 11_000_000,
        "retention_ns_max": 11_000_000,
        "retention_thread_cpu_ns_total": 4_000_000,
        "retention_thread_cpu_ns_max": 4_000_000,
        "retention_non_cpu_ns_total": 7_000_000,
        "retention_non_cpu_ns_max": 7_000_000,
        "retention_inventory_ns_total": 0,
        "retention_inventory_ns_max": 0,
        "retention_age_filter_ns_total": 0,
        "retention_age_filter_ns_max": 0,
        "retention_cap_prune_ns_total": 0,
        "retention_cap_prune_ns_max": 0,
        "retention_age_unlink_ns_total": 0,
        "retention_age_unlink_ns_max": 0,
        "retention_cap_unlink_ns_total": 0,
        "retention_cap_unlink_ns_max": 0,
        "retention_inventory_entries_visited": 0,
        "retention_inventory_candidates": 0,
        "retention_age_deleted": 0,
        "retention_cap_deleted": 0,
    }


def test_monitor_publisher_event_failure_retains_reached_phase_timing(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path)
    clock = {"ns": 1_000_000_000}
    monkeypatch.setattr(
        monitor_publisher_module.time,
        "monotonic_ns",
        lambda: clock["ns"],
    )

    def fail_dumps(*_args, **_kwargs):
        clock["ns"] += 3_000_000
        raise TypeError("not serializable")

    monkeypatch.setattr(
        publisher,
        "_rotate_events_if_needed",
        lambda **_kwargs: clock.__setitem__("ns", clock["ns"] + 2_000_000),
    )
    # json is shared with pytest/reporting plugins. Restore the failing serializer
    # before the call-phase report, which runs before fixture teardown.
    with monkeypatch.context() as patch:
        patch.setattr(monitor_publisher_module.json, "dumps", fail_dumps)
        event, timing = publisher._record_event_timed("test.event", ("test",), {"value": 1})

    assert event is None
    assert timing == {
        "lock_wait_ns": 0,
        "rotation_ns": 0,
        "persist_ns": 3_000_000,
        "maintenance_ns": 0,
        "manifest_checkpoint_count": 0,
        "manifest_checkpoint_ns_total": 0,
        "manifest_checkpoint_ns_max": 0,
        "retention_run_count": 0,
        "retention_ns_total": 0,
        "retention_ns_max": 0,
        "retention_thread_cpu_ns_total": 0,
        "retention_thread_cpu_ns_max": 0,
        "retention_non_cpu_ns_total": 0,
        "retention_non_cpu_ns_max": 0,
        "retention_inventory_ns_total": 0,
        "retention_inventory_ns_max": 0,
        "retention_age_filter_ns_total": 0,
        "retention_age_filter_ns_max": 0,
        "retention_cap_prune_ns_total": 0,
        "retention_cap_prune_ns_max": 0,
        "retention_age_unlink_ns_total": 0,
        "retention_age_unlink_ns_max": 0,
        "retention_cap_unlink_ns_total": 0,
        "retention_cap_unlink_ns_max": 0,
        "retention_inventory_entries_visited": 0,
        "retention_inventory_candidates": 0,
        "retention_age_deleted": 0,
        "retention_cap_deleted": 0,
    }


def test_monitor_publisher_event_timing_counts_due_maintenance_only(tmp_path):
    publisher = _make_publisher(tmp_path)
    publisher._last_manifest_write_monotonic_ms = None

    _first_event, first_timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_000
    )
    _second_event, second_timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 2}, ts=100_001
    )

    assert first_timing["manifest_checkpoint_count"] == 1
    assert first_timing["retention_run_count"] == 1
    assert first_timing["manifest_checkpoint_ns_total"] >= 0
    assert first_timing["retention_ns_total"] >= 0
    assert second_timing["manifest_checkpoint_count"] == 0
    assert second_timing["retention_run_count"] == 0
    assert second_timing["manifest_checkpoint_ns_total"] == 0
    assert second_timing["retention_ns_total"] == 0


def test_monitor_publisher_event_timing_counts_failed_due_attempts(tmp_path, monkeypatch, caplog):
    publisher = _make_publisher(tmp_path)
    publisher._last_manifest_write_monotonic_ms = None
    inventory_attempts = []

    def fail_atomic_write(*_args, **_kwargs):
        raise OSError("manifest unavailable")

    def fail_retention_inventory(**_kwargs):
        inventory_attempts.append(None)
        raise OSError("retention unavailable")

    monkeypatch.setattr(monitor_publisher_module, "_atomic_write_json", fail_atomic_write)
    monkeypatch.setattr(publisher, "_retention_inventory", fail_retention_inventory)

    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_000
    )

    assert event is not None
    assert timing["manifest_checkpoint_count"] == 1
    assert timing["retention_run_count"] == 1
    assert timing["manifest_checkpoint_ns_total"] >= timing["manifest_checkpoint_ns_max"]
    assert timing["retention_ns_total"] >= timing["retention_ns_max"]
    assert "writing manifest" in caplog.text
    assert "retention pruning failed" in caplog.text
    assert len(inventory_attempts) == 1

    publisher._prune_retention(now_ms=100_001)
    assert len(inventory_attempts) == 1
    publisher._prune_retention(now_ms=160_000)
    assert len(inventory_attempts) == 2


def test_monitor_publisher_event_timing_records_retention_phases_for_due_run(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, retain_days=0.0, max_total_bytes=0)
    old_candidate = publisher.events_dir / "old.ndjson"
    cap_candidate = publisher.history_dir / "current.ndjson"
    _write_retention_file(old_candidate, size=10, mtime_ms=1)
    _write_retention_file(cap_candidate, size=10, mtime_ms=100_000)
    expected_entries_visited = len(list(publisher.root.rglob("*")))
    clock = {"ns": 0}
    original_scandir = monitor_publisher_module.os.scandir
    original_unlink = Path.unlink
    inventory_scans = []

    def timed_scandir(path):
        inventory_scans.append(Path(path))
        clock["ns"] += 1_000
        return original_scandir(path)

    def timed_unlink(path, *args, **kwargs):
        if path == old_candidate:
            clock["ns"] += 2_000
        elif path == cap_candidate:
            clock["ns"] += 3_000
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(monitor_publisher_module.time, "monotonic_ns", lambda: clock["ns"])
    monkeypatch.setattr(monitor_publisher_module.os, "scandir", timed_scandir)
    monkeypatch.setattr(Path, "unlink", timed_unlink)

    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_000
    )

    assert event is not None
    assert timing["retention_run_count"] == 1
    expected_inventory_ns = len(inventory_scans) * 1_000
    assert timing["retention_inventory_ns_total"] == expected_inventory_ns
    assert timing["retention_inventory_ns_max"] == expected_inventory_ns
    assert timing["retention_age_filter_ns_total"] == 2_000
    assert timing["retention_age_filter_ns_max"] == 2_000
    assert timing["retention_cap_prune_ns_total"] == 3_000
    assert timing["retention_cap_prune_ns_max"] == 3_000
    assert timing["retention_age_unlink_ns_total"] == 2_000
    assert timing["retention_age_unlink_ns_max"] == 2_000
    assert timing["retention_cap_unlink_ns_total"] == 3_000
    assert timing["retention_cap_unlink_ns_max"] == 3_000
    assert timing["retention_inventory_entries_visited"] == expected_entries_visited
    assert timing["retention_inventory_candidates"] == 2
    assert timing["retention_age_deleted"] == 1
    assert timing["retention_cap_deleted"] == 1


def test_monitor_publisher_event_timing_zeroes_retention_phases_when_not_due(tmp_path):
    publisher = _make_publisher(tmp_path)
    publisher.last_retention_ms = 100_000

    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_001
    )

    assert event is not None
    assert timing["retention_run_count"] == 0
    for key in (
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
    ):
        assert timing[key] == 0


def test_monitor_publisher_event_timing_records_retention_cpu_attribution_for_due_run(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path)
    clocks = {"wall_ns": 10_000, "thread_cpu_ns": 1_000}

    monkeypatch.setattr(
        monitor_publisher_module.time, "monotonic_ns", lambda: clocks["wall_ns"]
    )
    monkeypatch.setattr(
        monitor_publisher_module.time,
        "thread_time_ns",
        lambda: clocks["thread_cpu_ns"],
    )

    def run_retention(**kwargs):
        kwargs["on_run"]()
        clocks["wall_ns"] += 80
        clocks["thread_cpu_ns"] += 100

    monkeypatch.setattr(publisher, "_prune_retention", run_retention)

    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_000
    )

    assert event is not None
    assert timing["retention_run_count"] == 1
    assert timing["retention_ns_total"] == 80
    assert timing["retention_thread_cpu_ns_total"] == 100
    assert timing["retention_thread_cpu_ns_max"] == 100
    assert timing["retention_non_cpu_ns_total"] == 0
    assert timing["retention_non_cpu_ns_max"] == 0


def test_monitor_publisher_event_timing_omits_cpu_clock_when_retention_not_due(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path)
    publisher.last_retention_ms = 100_000
    thread_cpu_calls = []

    monkeypatch.setattr(monitor_publisher_module.time, "monotonic_ns", lambda: 10_000)
    monkeypatch.setattr(
        monitor_publisher_module.time,
        "thread_time_ns",
        lambda: thread_cpu_calls.append(None),
    )

    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_001
    )

    assert event is not None
    assert thread_cpu_calls == []
    assert timing["retention_run_count"] == 0
    assert timing["retention_thread_cpu_ns_total"] == 0
    assert timing["retention_thread_cpu_ns_max"] == 0
    assert timing["retention_non_cpu_ns_total"] == 0
    assert timing["retention_non_cpu_ns_max"] == 0


def test_monitor_publisher_event_timing_retains_cpu_attribution_after_retention_error(
    tmp_path, monkeypatch, caplog
):
    publisher = _make_publisher(tmp_path)
    clocks = {"wall_ns": 10_000, "thread_cpu_ns": 1_000}

    monkeypatch.setattr(
        monitor_publisher_module.time, "monotonic_ns", lambda: clocks["wall_ns"]
    )
    monkeypatch.setattr(
        monitor_publisher_module.time,
        "thread_time_ns",
        lambda: clocks["thread_cpu_ns"],
    )

    def fail_retention_inventory(**_kwargs):
        clocks["wall_ns"] += 80
        clocks["thread_cpu_ns"] += 30
        raise OSError("retention unavailable")

    monkeypatch.setattr(publisher, "_retention_inventory", fail_retention_inventory)

    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_000
    )

    assert event is not None
    assert "retention pruning failed: retention unavailable" in caplog.text
    assert timing["retention_run_count"] == 1
    assert timing["retention_ns_total"] == 80
    assert timing["retention_thread_cpu_ns_total"] == 30
    assert timing["retention_thread_cpu_ns_max"] == 30
    assert timing["retention_non_cpu_ns_total"] == 50
    assert timing["retention_non_cpu_ns_max"] == 50


def test_monitor_publisher_event_timing_includes_due_rotation_retention(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, event_rotation_mib=0.000001)
    publisher.current_events_path.write_text("rotated event\n")
    clocks = {"wall_ns": 10_000, "thread_cpu_ns": 1_000}

    monkeypatch.setattr(
        monitor_publisher_module.time, "monotonic_ns", lambda: clocks["wall_ns"]
    )
    monkeypatch.setattr(
        monitor_publisher_module.time,
        "thread_time_ns",
        lambda: clocks["thread_cpu_ns"],
    )

    def timed_inventory(**_kwargs):
        clocks["wall_ns"] += 80
        clocks["thread_cpu_ns"] += 30
        return 0, []

    monkeypatch.setattr(publisher, "_retention_inventory", timed_inventory)

    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_000
    )

    assert event is not None
    assert timing["retention_run_count"] == 1
    assert timing["retention_ns_total"] == 80
    assert timing["retention_thread_cpu_ns_total"] == 30
    assert timing["retention_non_cpu_ns_total"] == 50


def test_monitor_publisher_event_timing_drains_external_retention(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path)
    clocks = {"wall_ns": 10_000, "thread_cpu_ns": 1_000}

    monkeypatch.setattr(
        monitor_publisher_module.time, "monotonic_ns", lambda: clocks["wall_ns"]
    )
    monkeypatch.setattr(
        monitor_publisher_module.time,
        "thread_time_ns",
        lambda: clocks["thread_cpu_ns"],
    )

    def timed_inventory(**_kwargs):
        clocks["wall_ns"] += 70
        clocks["thread_cpu_ns"] += 20
        return 0, []

    monkeypatch.setattr(publisher, "_retention_inventory", timed_inventory)

    assert publisher.write_snapshot({"account": {}}, ts=100_000, force=True)
    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_001
    )

    assert event is not None
    assert timing["retention_run_count"] == 1
    assert timing["retention_ns_total"] == 70
    assert timing["retention_thread_cpu_ns_total"] == 20
    assert timing["retention_non_cpu_ns_total"] == 50


def test_monitor_publisher_thread_cpu_clock_failure_does_not_block_retention(
    tmp_path, monkeypatch, caplog
):
    publisher = _make_publisher(tmp_path)
    clock = {"wall_ns": 10_000}
    inventory_attempts = []

    monkeypatch.setattr(
        monitor_publisher_module.time, "monotonic_ns", lambda: clock["wall_ns"]
    )

    def fail_thread_cpu_clock():
        raise RuntimeError("thread clock unavailable")

    def timed_inventory(**_kwargs):
        inventory_attempts.append(None)
        clock["wall_ns"] += 80
        return 0, []

    monkeypatch.setattr(
        monitor_publisher_module.time, "thread_time_ns", fail_thread_cpu_clock
    )
    monkeypatch.setattr(publisher, "_retention_inventory", timed_inventory)

    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_000
    )

    assert event is not None
    assert inventory_attempts == [None]
    assert timing["retention_run_count"] == 1
    assert timing["retention_ns_total"] == 80
    assert timing["retention_thread_cpu_ns_total"] == 0
    assert timing["retention_non_cpu_ns_total"] == 0
    assert caplog.text.count("thread CPU clock unavailable") == 1


def test_monitor_publisher_event_timing_excludes_tolerated_age_disappearance(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, retain_days=0.0)
    disappeared = publisher.events_dir / "disappeared.ndjson"
    _write_retention_file(disappeared, size=10, mtime_ms=1)
    original_unlink = Path.unlink

    def disappear_then_unlink(path, *args, **kwargs):
        if path == disappeared:
            original_unlink(path, *args, **kwargs)
            raise FileNotFoundError(path)
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", disappear_then_unlink)
    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_000
    )

    assert event is not None
    assert not disappeared.exists()
    assert timing["retention_inventory_candidates"] == 1
    assert timing["retention_age_deleted"] == 0
    assert timing["retention_cap_deleted"] == 0
    assert timing["retention_age_unlink_ns_total"] >= 0
    assert timing["retention_age_filter_ns_total"] >= timing["retention_age_unlink_ns_total"]


def test_monitor_publisher_event_timing_keeps_completed_phases_after_cap_unlink_error(
    tmp_path, monkeypatch, caplog
):
    publisher = _make_publisher(tmp_path, retain_days=-1.0, max_total_bytes=0)
    candidate = publisher.events_dir / "candidate.ndjson"
    _write_retention_file(candidate, size=10, mtime_ms=1)
    clock = {"ns": 0}
    original_scandir = monitor_publisher_module.os.scandir

    def timed_scandir(path):
        clock["ns"] += 1_000
        return original_scandir(path)

    def fail_candidate_unlink(path, *args, **_kwargs):
        if path == candidate:
            clock["ns"] += 4_000
            raise OSError("candidate unavailable")
        raise AssertionError(f"unexpected unlink: {path}")

    monkeypatch.setattr(monitor_publisher_module.time, "monotonic_ns", lambda: clock["ns"])
    monkeypatch.setattr(monitor_publisher_module.os, "scandir", timed_scandir)
    monkeypatch.setattr(Path, "unlink", fail_candidate_unlink)

    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_000
    )

    assert event is not None
    assert candidate.exists()
    assert "retention pruning failed: candidate unavailable" in caplog.text
    assert timing["retention_inventory_entries_visited"] > 0
    assert timing["retention_inventory_candidates"] == 1
    assert timing["retention_inventory_ns_total"] > 0
    assert timing["retention_age_filter_ns_total"] == 0
    assert timing["retention_cap_prune_ns_total"] == 4_000
    assert timing["retention_cap_prune_ns_max"] == 4_000
    assert timing["retention_cap_unlink_ns_total"] == 4_000
    assert timing["retention_cap_unlink_ns_max"] == 4_000
    assert timing["retention_cap_deleted"] == 0


def test_monitor_publisher_event_timing_keeps_age_filter_after_age_unlink_error(
    tmp_path, monkeypatch, caplog
):
    publisher = _make_publisher(
        tmp_path, retain_days=0.0, max_total_bytes=1_000_000
    )
    candidate = publisher.events_dir / "candidate.ndjson"
    _write_retention_file(candidate, size=10, mtime_ms=1)
    clock = {"ns": 0}
    original_scandir = monitor_publisher_module.os.scandir

    def timed_scandir(path):
        clock["ns"] += 1_000
        return original_scandir(path)

    def fail_candidate_unlink(path, *args, **_kwargs):
        if path == candidate:
            clock["ns"] += 4_000
            raise OSError("age candidate unavailable")
        raise AssertionError(f"unexpected unlink: {path}")

    monkeypatch.setattr(monitor_publisher_module.time, "monotonic_ns", lambda: clock["ns"])
    monkeypatch.setattr(monitor_publisher_module.os, "scandir", timed_scandir)
    monkeypatch.setattr(Path, "unlink", fail_candidate_unlink)

    event, timing = publisher._record_event_timed(
        "test.event", ("test",), {"value": 1}, ts=100_000
    )

    assert event is not None
    assert candidate.exists()
    assert "retention pruning failed: age candidate unavailable" in caplog.text
    assert timing["retention_inventory_candidates"] == 1
    assert timing["retention_age_filter_ns_total"] == 4_000
    assert timing["retention_age_filter_ns_max"] == 4_000
    assert timing["retention_age_unlink_ns_total"] == 4_000
    assert timing["retention_age_unlink_ns_max"] == 4_000
    assert timing["retention_age_deleted"] == 0
    assert timing["retention_cap_prune_ns_total"] == 0
    assert timing["retention_cap_prune_ns_max"] == 0
    assert timing["retention_cap_unlink_ns_total"] == 0
    assert timing["retention_cap_unlink_ns_max"] == 0
    assert timing["retention_cap_deleted"] == 0


def test_monitor_publisher_event_timing_records_cap_prune_on_under_cap_return(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path, retain_days=-1.0, max_total_bytes=1_000_000
    )
    candidate = publisher.events_dir / "candidate.ndjson"
    _write_retention_file(candidate, size=10, mtime_ms=1)
    phases = []

    publisher._prune_retention(
        now_ms=100_000,
        on_phase=lambda phase, duration_ns: phases.append((phase, duration_ns)),
    )

    assert candidate.exists()
    assert [phase for phase, _duration_ns in phases] == [
        "inventory",
        "age_filter",
        "cap_prune",
    ]
    assert phases[-1][1] >= 0


def _write_retention_file(path, *, size, mtime_ms):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    os.utime(path, ns=(mtime_ms * 1_000_000, mtime_ms * 1_000_000))


def test_monitor_retention_age_cutoff_orders_direct_candidates_and_protects_current_paths(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, retain_days=1.0)
    now_ms = 200_000_000
    cutoff_ms = now_ms - 86_400_000
    oldest = publisher.events_dir / "oldest.ndjson"
    newer = publisher.checkpoints_dir / "newer.json"
    at_cutoff = publisher.history_dir / "at-cutoff.ndjson"
    protected_history = publisher._history_current_path("fills")
    _write_retention_file(oldest, size=1, mtime_ms=cutoff_ms - 2)
    _write_retention_file(newer, size=1, mtime_ms=cutoff_ms - 1)
    _write_retention_file(at_cutoff, size=1, mtime_ms=cutoff_ms)
    _write_retention_file(publisher.current_events_path, size=1, mtime_ms=cutoff_ms - 3)
    _write_retention_file(protected_history, size=1, mtime_ms=cutoff_ms - 3)
    unlinked = []
    original_unlink = Path.unlink

    def record_unlink(path, *args, **kwargs):
        unlinked.append(path)
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", record_unlink)
    publisher._prune_retention(now_ms=now_ms)

    assert unlinked == [oldest, newer]
    assert not oldest.exists()
    assert not newer.exists()
    assert at_cutoff.exists()
    assert publisher.current_events_path.exists()
    assert protected_history.exists()


def test_monitor_retention_counts_nested_unknown_files_but_never_deletes_them(tmp_path):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    direct_candidate = publisher.events_dir / "rotated.ndjson"
    nested_unknown = publisher.root / "unknown" / "nested" / "keep.bin"
    _write_retention_file(direct_candidate, size=10, mtime_ms=1)
    _write_retention_file(nested_unknown, size=40, mtime_ms=2)
    publisher.max_total_bytes = 0

    publisher._prune_retention(now_ms=100_000)

    assert not direct_candidate.exists()
    assert nested_unknown.exists()


def test_monitor_retention_inventory_tolerates_entry_disappearing_before_stat(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    disappeared = publisher.events_dir / "disappeared.ndjson"
    _write_retention_file(disappeared, size=10, mtime_ms=1)
    original_scandir = monitor_publisher_module.os.scandir
    original_unlink = Path.unlink
    entries_visited = []

    class DisappearedEntry:
        def __init__(self, entry):
            self._entry = entry

        def __getattr__(self, name):
            return getattr(self._entry, name)

        def stat(self, *_args, **_kwargs):
            original_unlink(disappeared)
            raise FileNotFoundError(disappeared)

    class WrappedScandir:
        def __init__(self, iterator):
            self._iterator = iterator

        def __enter__(self):
            self._iterator.__enter__()
            return self

        def __exit__(self, *args):
            return self._iterator.__exit__(*args)

        def __iter__(self):
            for entry in self._iterator:
                if Path(entry.path) == disappeared:
                    yield DisappearedEntry(entry)
                else:
                    yield entry

    def wrapped_scandir(path):
        return WrappedScandir(original_scandir(path))

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", wrapped_scandir)
    total_bytes, candidates = publisher._retention_inventory(
        on_entry=lambda: entries_visited.append(None)
    )

    assert not disappeared.exists()
    assert total_bytes >= 0
    assert all(path != disappeared for path, _size, _mtime in candidates)
    assert len(entries_visited) > 0


def test_monitor_retention_inventory_tolerates_directory_disappearing_before_scan(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    vanished_dir = publisher.root / "unknown" / "vanished"
    nested = vanished_dir / "nested.bin"
    _write_retention_file(nested, size=10, mtime_ms=1)
    original_scandir = monitor_publisher_module.os.scandir
    vanished_scan_attempts = []

    def disappearing_scandir(path):
        if Path(path) == vanished_dir:
            vanished_scan_attempts.append(None)
            if nested.exists():
                nested.unlink()
                vanished_dir.rmdir()
            raise FileNotFoundError(vanished_dir)
        return original_scandir(path)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", disappearing_scandir)
    total_bytes, candidates = publisher._retention_inventory()

    assert not vanished_dir.exists()
    assert len(vanished_scan_attempts) == 2
    assert total_bytes >= 0
    assert all(path != nested for path, _size, _mtime in candidates)


def test_monitor_retention_inventory_retries_one_transient_directory_scan_error(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    candidate = publisher.events_dir / "candidate.ndjson"
    nested_unknown = publisher.root / "unknown" / "nested" / "keep.bin"
    _write_retention_file(candidate, size=11, mtime_ms=1)
    _write_retention_file(nested_unknown, size=13, mtime_ms=2)
    original_scandir = monitor_publisher_module.os.scandir
    root_scan_attempts = []

    def transient_scandir(path):
        if Path(path) == publisher.root:
            root_scan_attempts.append(None)
            if len(root_scan_attempts) == 1:
                raise OSError("transient scan failure")
        return original_scandir(path)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", transient_scandir)
    total_bytes, candidates = publisher._retention_inventory()

    assert len(root_scan_attempts) == 2
    assert total_bytes >= candidate.stat().st_size + nested_unknown.stat().st_size
    assert [path for path, _size, _mtime in candidates] == [candidate]


def test_monitor_retention_age_disappearance_updates_total_before_cap(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path, retain_days=0.0)
    disappeared = publisher.events_dir / "disappeared.ndjson"
    at_cutoff = publisher.history_dir / "at-cutoff.ndjson"
    _write_retention_file(disappeared, size=10, mtime_ms=1)
    _write_retention_file(at_cutoff, size=10, mtime_ms=100_000)
    total_bytes = sum(path.stat().st_size for path in publisher.root.rglob("*") if path.is_file())
    publisher.max_total_bytes = total_bytes - disappeared.stat().st_size
    original_unlink = Path.unlink

    def disappear_then_unlink(path, *args, **kwargs):
        if path == disappeared:
            original_unlink(path, *args, **kwargs)
            raise FileNotFoundError(path)
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", disappear_then_unlink)
    publisher._prune_retention(now_ms=100_000)

    assert not disappeared.exists()
    assert at_cutoff.exists()


def test_monitor_retention_logs_cap_unlink_failure_and_keeps_due_interval(
    tmp_path, monkeypatch, caplog
):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    candidate = publisher.events_dir / "rotated.ndjson"
    _write_retention_file(candidate, size=10, mtime_ms=1)
    publisher.max_total_bytes = 0
    inventory_attempts = []
    original_inventory = publisher._retention_inventory
    original_unlink = Path.unlink

    def count_inventory(**kwargs):
        inventory_attempts.append(None)
        return original_inventory(**kwargs)

    def fail_candidate_unlink(path, *args, **kwargs):
        if path == candidate:
            raise OSError("candidate unavailable")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(publisher, "_retention_inventory", count_inventory)
    monkeypatch.setattr(Path, "unlink", fail_candidate_unlink)
    publisher._prune_retention(now_ms=100_000)

    assert candidate.exists()
    assert inventory_attempts == [None]
    assert "retention pruning failed: candidate unavailable" in caplog.text

    publisher._prune_retention(now_ms=100_001)
    assert inventory_attempts == [None]


def test_monitor_retention_counts_and_unlinks_direct_file_symlink_only(tmp_path):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    outside_file = tmp_path / "outside.bin"
    outside_file.write_bytes(b"outside")
    file_link = publisher.events_dir / "linked.bin"
    file_link.symlink_to(outside_file)
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    (outside_dir / "nested.bin").write_bytes(b"nested")
    directory_link = publisher.root / "linked-dir"
    directory_link.symlink_to(outside_dir, target_is_directory=True)

    total_bytes, candidates = publisher._retention_inventory()
    candidate_sizes = {path: size for path, size, _mtime in candidates}
    assert candidate_sizes[file_link] == outside_file.stat().st_size
    publisher.max_total_bytes = total_bytes - candidate_sizes[file_link]

    publisher._prune_retention(now_ms=100_000)

    assert not file_link.is_symlink()
    assert outside_file.exists()
    assert directory_link.exists()
    assert (outside_dir / "nested.bin").exists()


def test_monitor_retention_scandir_inventory_matches_pathlib_semantics(tmp_path):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    direct_events = publisher.events_dir / "events.ndjson"
    direct_history = publisher.history_dir / "history.ndjson"
    nested_unknown = publisher.root / "unknown" / "nested" / "keep.bin"
    _write_retention_file(direct_events, size=11, mtime_ms=10)
    _write_retention_file(direct_history, size=13, mtime_ms=10)
    _write_retention_file(nested_unknown, size=17, mtime_ms=10)
    outside_file = tmp_path / "outside.bin"
    outside_file.write_bytes(b"outside")
    file_link = publisher.checkpoints_dir / "linked.bin"
    file_link.symlink_to(outside_file)
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    (outside_dir / "not-managed.bin").write_bytes(b"outside-dir")
    (publisher.root / "linked-dir").symlink_to(outside_dir, target_is_directory=True)
    protected = {
        publisher.manifest_path,
        publisher.state_latest_path,
        publisher.current_events_path,
        *publisher._current_history_paths.values(),
    }
    candidate_dirs = {
        publisher.events_dir,
        publisher.history_dir,
        publisher.checkpoints_dir,
    }
    expected_total = 0
    expected_candidates = []
    for path in publisher.root.rglob("*"):
        try:
            file_stat = path.stat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(file_stat.st_mode):
            continue
        expected_total += file_stat.st_size
        if path.parent in candidate_dirs and path not in protected:
            expected_candidates.append((path, file_stat.st_size, file_stat.st_mtime))
    expected_candidates.sort(key=lambda candidate: candidate[2])

    total_bytes, candidates = publisher._retention_inventory()

    assert total_bytes == expected_total
    assert candidates == expected_candidates


def test_monitor_retention_byte_cap_deletes_surviving_candidates_oldest_first(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    oldest = publisher.history_dir / "oldest.ndjson"
    newer = publisher.events_dir / "newer.ndjson"
    _write_retention_file(oldest, size=10, mtime_ms=1)
    _write_retention_file(newer, size=10, mtime_ms=2)
    total_bytes = sum(path.stat().st_size for path in publisher.root.rglob("*") if path.is_file())
    publisher.max_total_bytes = total_bytes - oldest.stat().st_size - newer.stat().st_size
    unlinked = []
    original_unlink = Path.unlink

    def record_unlink(path, *args, **kwargs):
        unlinked.append(path)
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", record_unlink)
    publisher._prune_retention(now_ms=100_000)

    assert unlinked == [oldest, newer]
    assert not oldest.exists()
    assert not newer.exists()


def test_monitor_retention_uses_one_recursive_traversal_when_over_byte_cap(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    candidate = publisher.events_dir / "rotated.ndjson"
    _write_retention_file(candidate, size=10, mtime_ms=1)
    total_bytes = sum(path.stat().st_size for path in publisher.root.rglob("*") if path.is_file())
    publisher.max_total_bytes = total_bytes - candidate.stat().st_size
    visited_paths = set(publisher.root.rglob("*"))
    expected_directories = {
        publisher.root,
        *(path for path in visited_paths if path.is_dir() and not path.is_symlink()),
    }
    original_scandir = monitor_publisher_module.os.scandir
    scanned_directories = []
    entry_stat_counts = {path: 0 for path in visited_paths}

    class CountingEntry:
        def __init__(self, entry):
            self._entry = entry

        def __getattr__(self, name):
            return getattr(self._entry, name)

        def stat(self, *args, **kwargs):
            entry_stat_counts[Path(self._entry.path)] += 1
            return self._entry.stat(*args, **kwargs)

    class CountingScandir:
        def __init__(self, iterator):
            self._iterator = iterator

        def __enter__(self):
            self._iterator.__enter__()
            return self

        def __exit__(self, *args):
            return self._iterator.__exit__(*args)

        def __iter__(self):
            return (CountingEntry(entry) for entry in self._iterator)

    def count_scandir(path):
        scanned_directories.append(Path(path))
        return CountingScandir(original_scandir(path))

    def fail_legacy_traversal(*_args, **_kwargs):
        raise AssertionError("legacy Path traversal used")

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", count_scandir)
    monkeypatch.setattr(Path, "rglob", fail_legacy_traversal)
    monkeypatch.setattr(Path, "iterdir", fail_legacy_traversal)
    publisher._prune_retention(now_ms=100_000)

    assert set(scanned_directories) == expected_directories
    assert len(scanned_directories) == len(expected_directories)
    assert set(entry_stat_counts.values()) == {1}
    assert not candidate.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["latest", "checkpoint"])
async def test_live_snapshot_disk_write_does_not_block_event_publication(tmp_path, monkeypatch, target):
    from passivbot_monitor import _monitor_flush_snapshot

    publisher = _make_publisher(tmp_path)
    bot = SimpleNamespace(
        monitor_publisher=publisher,
        _build_monitor_snapshot=AsyncMock(return_value={"account": {"balance_raw": 100.0}}),
    )
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    original = monitor_publisher_module._atomic_write_json

    def slow_snapshot(path, payload, **kwargs):
        if (target == "latest" and path == publisher.state_latest_path) or (
            target == "checkpoint" and path.parent == publisher.checkpoints_dir
        ):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(3), "the snapshot write blocked event publication"
        original(path, payload, **kwargs)

    monkeypatch.setattr(monitor_publisher_module, "_atomic_write_json", slow_snapshot)
    task = asyncio.create_task(_monitor_flush_snapshot(bot, force=True))
    try:
        await asyncio.wait_for(started.wait(), 2)
        event = await asyncio.wait_for(
            asyncio.to_thread(publisher.record_event, "bot.start", ("bot",), {"status": "starting"}),
            2,
        )
        assert event["seq"] == 1
    finally:
        release.set()
        assert await task

    snapshot = json.loads(publisher.state_latest_path.read_text())
    [checkpoint] = publisher.checkpoints_dir.glob("state.*.json")
    assert json.loads(checkpoint.read_text()) == snapshot
    publisher.close()
    manifest = json.loads(publisher.manifest_path.read_text())
    assert snapshot["meta"]["seq"] == 0
    assert manifest["last_seq"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["latest", "checkpoint"])
async def test_cancelled_snapshot_worker_cannot_publish_into_replacement_root(
    tmp_path, monkeypatch, target
):
    from passivbot_monitor import _monitor_flush_snapshot

    old = _make_publisher(tmp_path)
    bot = SimpleNamespace(
        monitor_publisher=old,
        _build_monitor_snapshot=AsyncMock(return_value={"account": {"balance_raw": 10.0}}),
    )
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    original = monitor_publisher_module._atomic_write_json

    def slow_snapshot(path, payload, **kwargs):
        matches_target = path == old.state_latest_path if target == "latest" else path.parent == old.checkpoints_dir
        if matches_target and payload["account"]["balance_raw"] == 10.0:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(3)
            original(path, payload, **kwargs)
            loop.call_soon_threadsafe(finished.set)
        else:
            original(path, payload, **kwargs)

    monkeypatch.setattr(monitor_publisher_module, "_atomic_write_json", slow_snapshot)
    flush = asyncio.create_task(_monitor_flush_snapshot(bot, force=True, ts=10_000))
    try:
        await asyncio.wait_for(started.wait(), 2)
        flush.cancel()
        await asyncio.sleep(0)
        flush.cancel()
        with pytest.raises(asyncio.CancelledError):
            await flush
        old.close()
        new = _make_publisher(tmp_path)
        assert new.record_event("bot.start", ("bot",), {"status": "starting"})["seq"] == 1
        assert new.write_snapshot({"account": {"balance_raw": 20.0}}, force=True, ts=10_000)
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), 2)

    snapshot = json.loads(new.state_latest_path.read_text())
    manifest = json.loads(new.manifest_path.read_text())
    assert snapshot["account"]["balance_raw"] == 20.0
    [checkpoint] = new.checkpoints_dir.glob("state.*.json")
    assert json.loads(checkpoint.read_text()) == snapshot
    assert snapshot["meta"]["seq"] == manifest["last_seq"] == 1



def test_monitor_candle_replay_bounds_cold_start_and_catch_up(tmp_path):
    publisher = _make_publisher(tmp_path)
    hour = 3_600_000
    last_hour = 187 * 24
    candles = [{"ts": index * hour} for index in range(1, last_hour + 1)]

    cold = publisher.record_completed_candles("BTC", "1h", [{"ts": 60_000}])
    assert [entry["ts"] for entry in cold] == [60_000]

    warm = publisher.record_completed_candles("BTC", "1h", reversed(candles))
    assert [entry["ts"] for entry in warm] == [
        index * hour for index in range(last_hour - 48, last_hour + 1)
    ]


def test_monitor_retention_cap_continues_after_candidate_disappears(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    oldest = publisher.events_dir / "oldest.ndjson"
    newer = publisher.events_dir / "newer.ndjson"
    _write_retention_file(oldest, size=10, mtime_ms=1)
    _write_retention_file(newer, size=10, mtime_ms=2)
    total_bytes, _ = publisher._retention_inventory()
    publisher.max_total_bytes = total_bytes - 20
    unlink = publisher._unlink_retention_candidate

    def unlink_after_compression(path):
        if path == oldest:
            path.unlink()
        return unlink(path)

    monkeypatch.setattr(publisher, "_unlink_retention_candidate", unlink_after_compression)
    publisher._prune_retention(now_ms=100_000)

    assert not oldest.exists()
    assert not newer.exists()


def test_monitor_retention_removes_only_abandoned_compression_temps(tmp_path):
    publisher = _make_publisher(tmp_path, retain_days=-1.0)
    orphan = publisher.root / ".compression-orphan.tmp"
    active = publisher.root / ".compression-active.tmp"
    recent = publisher.root / ".compression-recent.tmp"
    _write_retention_file(orphan, size=10, mtime_ms=1)
    _write_retention_file(active, size=10, mtime_ms=1)
    recent.write_bytes(b"recent")
    publisher._compression_temp_paths.add(active)
    publisher._prune_retention(now_ms=100_000)

    assert not orphan.exists()
    assert active.exists()
    assert recent.exists()


def test_monitor_event_retention_scans_outside_publisher_lock(tmp_path, monkeypatch):
    publisher = _make_publisher(tmp_path)
    inventory = publisher._retention_inventory
    scanned = []

    def check_inventory(**kwargs):
        scanned.append(publisher._lock._is_owned())
        return inventory(**kwargs)

    monkeypatch.setattr(publisher, "_retention_inventory", check_inventory)
    assert publisher.record_event("test.event", ("test",)) is not None
    assert scanned == [False]


def test_monitor_event_rotation_offloads_gzip_compression_asynchronously(tmp_path, monkeypatch):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.00001,
        compress_rotated_segments=True,
    )
    assert publisher.record_event("one", ("test",), {"blob": "x" * 128}, ts=1_000) is not None

    started = threading.Event()
    release = threading.Event()
    worker_threads: list[int] = []
    original_gzip_file = publisher._gzip_file

    def blocked_gzip(path: Path):
        worker_threads.append(threading.get_ident())
        started.set()
        assert release.wait(5.0), "compression worker was never released"
        return original_gzip_file(path)

    monkeypatch.setattr(publisher, "_gzip_file", blocked_gzip)

    main_thread_id = threading.get_ident()
    t0 = time.monotonic()
    event_two, timing = publisher._record_event_timed(
        "two", ("test",), {"blob": "y" * 32}, ts=2_000
    )
    elapsed_s = time.monotonic() - t0

    try:
        assert event_two is not None
        assert elapsed_s < 1.0
        assert timing["rotation_ns"] < 1_000_000_000
        assert started.wait(2.0), "background compression worker did not start"
        assert worker_threads == [worker_threads[0]]
        assert worker_threads[0] != main_thread_id
        with publisher._lock:
            in_flight = set(publisher._compressing_paths)
        assert len(in_flight) == 1
        (rotated_path,) = tuple(in_flight)
        assert rotated_path.exists()
        assert not rotated_path.with_suffix(".ndjson.gz").exists()
        # Subsequent event publication must not block while gzip is in flight.
        publisher.event_rotation_bytes = 10_000_000
        event_three = publisher.record_event("three", ("test",), {"label": "three"}, ts=2_001)
        assert event_three is not None
        assert event_three["seq"] == 3
    finally:
        release.set()

    assert publisher.flush(timeout=5.0) is True
    publisher.close()

    gz_path = rotated_path.with_suffix(".ndjson.gz")
    assert gz_path.exists()
    assert not rotated_path.exists()
    assert json.loads(gzip.decompress(gz_path.read_bytes()))["kind"] == "one"
    assert publisher._compressing_paths == set()
    assert publisher._compression_temp_paths == set()
    assert not list(publisher.root.glob(".compression-*.tmp"))
    assert publisher._compression_worker is None


def test_monitor_async_compression_deduplicates_serializes_and_protects_from_retention(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.00001,
        compress_rotated_segments=True,
        retain_days=0.0,
        max_total_bytes=10_000,
    )
    seg1 = publisher.events_dir / "2026-01-01T00-00-01.ndjson"
    seg2 = publisher.events_dir / "2026-01-01T00-00-02.ndjson"
    unrelated = publisher.events_dir / "2026-01-01T00-00-00.ndjson"
    _write_retention_file(seg1, size=64, mtime_ms=1)
    _write_retention_file(seg2, size=64, mtime_ms=2)
    _write_retention_file(unrelated, size=64, mtime_ms=1)

    seg1_started = threading.Event()
    release_seg1 = threading.Event()
    active_count = 0
    max_concurrent = 0
    compressed_paths: list[Path] = []
    state_lock = threading.Lock()
    original_gzip_file = publisher._gzip_file

    def tracked_gzip(path: Path):
        nonlocal active_count, max_concurrent
        with state_lock:
            active_count += 1
            max_concurrent = max(max_concurrent, active_count)
            compressed_paths.append(path)
        try:
            if path == seg1:
                seg1_started.set()
                assert release_seg1.wait(5.0)
            return original_gzip_file(path)
        finally:
            with state_lock:
                active_count -= 1

    monkeypatch.setattr(publisher, "_gzip_file", tracked_gzip)

    try:
        publisher._compress_rotated(seg1)
        assert seg1_started.wait(2.0)
        # Re-submitting an actively compressing path and a queued path must not double-compress.
        publisher._compress_rotated(seg1)
        publisher._compress_rotated(seg2)
        publisher._compress_rotated(seg2)

        # Retention running during active + queued compression must protect both segments,
        # while still pruning unrelated expired segments.
        publisher.last_retention_ms = 0
        publisher._prune_retention(now_ms=100_000)

        assert seg1.exists()
        assert seg2.exists()
        assert not unrelated.exists()
    finally:
        release_seg1.set()

    publisher.close(timeout=5.0)

    assert max_concurrent == 1
    assert compressed_paths == [seg1, seg2]
    assert seg1.with_suffix(".ndjson.gz").exists()
    assert seg2.with_suffix(".ndjson.gz").exists()
    assert not seg1.exists()
    assert not seg2.exists()
    assert publisher._compressing_paths == set()


def test_monitor_async_compression_queue_bounds_backpressure(tmp_path, monkeypatch, caplog):
    publisher = _make_publisher(tmp_path, compress_rotated_segments=True)
    publisher._compression_queue_max_size = 2
    segs = [publisher.events_dir / f"2026-01-01T00-00-0{i}.ndjson" for i in range(4)]
    for seg in segs:
        seg.write_text('{"kind":"test"}\n', encoding="utf-8")

    started = threading.Event()
    release = threading.Event()
    original_gzip_file = publisher._gzip_file

    def blocked_gzip(path: Path):
        if path == segs[0]:
            started.set()
            assert release.wait(5.0)
        return original_gzip_file(path)

    monkeypatch.setattr(publisher, "_gzip_file", blocked_gzip)

    try:
        with caplog.at_level(logging.WARNING):
            publisher._compress_rotated(segs[0])
            assert started.wait(2.0)
            publisher._compress_rotated(segs[1])
            publisher._compress_rotated(segs[2])
            # Queue is now full (2 pending); 4th segment should be left uncompressed without blocking.
            publisher._compress_rotated(segs[3])

        assert "compression queue full" in caplog.text
        with publisher._lock:
            assert segs[3] not in publisher._compressing_paths
            assert segs[0] in publisher._compressing_paths
            assert segs[1] in publisher._compressing_paths
            assert segs[2] in publisher._compressing_paths
    finally:
        release.set()

    publisher.close(timeout=5.0)

    for seg in segs[:3]:
        assert seg.with_suffix(".ndjson.gz").exists()
        assert not seg.exists()
    assert segs[3].exists()
    assert not segs[3].with_suffix(".ndjson.gz").exists()
    assert publisher._compressing_paths == set()


def test_monitor_async_compression_isolates_errors_and_cleans_up_temp_files(
    tmp_path, monkeypatch, caplog
):
    publisher = _make_publisher(tmp_path, compress_rotated_segments=True)
    bad_seg = publisher.events_dir / "2026-01-01T00-00-01.ndjson"
    good_seg = publisher.events_dir / "2026-01-01T00-00-02.ndjson"
    bad_seg.write_text('{"kind":"bad"}\n', encoding="utf-8")
    good_seg.write_text('{"kind":"good"}\n', encoding="utf-8")

    original_gzip_file = publisher._gzip_file
    original_replace = monitor_publisher_module.os.replace

    def fail_replace_for_bad(src, dst):
        if Path(dst) == bad_seg.with_suffix(".ndjson.gz"):
            raise OSError("simulated replace failure")
        return original_replace(src, dst)

    monkeypatch.setattr(monitor_publisher_module.os, "replace", fail_replace_for_bad)
    monkeypatch.setattr(publisher, "_gzip_file", original_gzip_file)

    with caplog.at_level(logging.ERROR):
        publisher._compress_rotated(bad_seg)
        publisher._compress_rotated(good_seg)
        publisher.close(timeout=5.0)

    assert "archive compression failed: simulated replace failure" in caplog.text
    # Failed segment stays intact uncompressed with no partial .gz or .tmp left behind.
    assert bad_seg.exists()
    assert not bad_seg.with_suffix(".ndjson.gz").exists()
    # Subsequent queued segment still succeeded cleanly.
    assert good_seg.with_suffix(".ndjson.gz").exists()
    assert not good_seg.exists()
    assert not list(publisher.root.glob(".compression-*.tmp"))
    assert publisher._compressing_paths == set()
    assert publisher._compression_temp_paths == set()


def test_monitor_close_drains_and_bounds_slow_compression_with_abort_cleanup(
    tmp_path, monkeypatch, caplog
):
    publisher = _make_publisher(tmp_path, compress_rotated_segments=True)
    seg1 = publisher.events_dir / "2026-01-01T00-00-01.ndjson"
    seg2 = publisher.events_dir / "2026-01-01T00-00-02.ndjson"
    # Make seg1 span multiple compression copy chunks so mid-copy abort is exercised.
    monkeypatch.setattr(monitor_publisher_module, "_COMPRESSION_COPY_CHUNK_BYTES", 64)
    seg1.write_bytes(b"a" * 512)
    seg2.write_bytes(b"b" * 128)

    first_chunk_read = threading.Event()
    release_chunk = threading.Event()
    original_gzip_file_open = monitor_publisher_module.gzip.GzipFile

    class PausingGzipFile:
        def __init__(self, *args, **kwargs):
            self._inner = original_gzip_file_open(*args, **kwargs)
            self._writes = 0

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def write(self, data):
            self._writes += 1
            if self._writes == 1:
                first_chunk_read.set()
                release_chunk.wait(5.0)
            return self._inner.write(data)

    monkeypatch.setattr(monitor_publisher_module.gzip, "GzipFile", PausingGzipFile)

    worker_ref = None
    try:
        publisher._compress_rotated(seg1)
        assert first_chunk_read.wait(2.0)
        publisher._compress_rotated(seg2)
        worker_ref = publisher._compression_worker
        assert worker_ref is not None

        t0 = time.monotonic()
        with caplog.at_level(logging.WARNING):
            publisher.close(timeout=0.05)
        elapsed_s = time.monotonic() - t0
        assert elapsed_s < 1.0
        assert "did not finish within" in caplog.text
        # Unstarted queued segment was dropped from _compressing_paths immediately.
        with publisher._lock:
            assert seg2 not in publisher._compressing_paths
    finally:
        release_chunk.set()

    if worker_ref is not None:
        worker_ref.join(timeout=2.0)
        assert not worker_ref.is_alive()

    # Aborted compression must not publish a partial .gz, must clean up .tmp, and must keep sources.
    assert seg1.exists()
    assert seg2.exists()
    assert not seg1.with_suffix(".ndjson.gz").exists()
    assert not seg2.with_suffix(".ndjson.gz").exists()
    assert not list(publisher.root.glob(".compression-*.tmp"))
    assert publisher._compressing_paths == set()
    assert publisher._compression_temp_paths == set()

    # Post-close calls must not spawn a new worker thread or retain paths in _compressing_paths.
    seg3 = publisher.events_dir / "2026-01-01T00-00-03.ndjson"
    seg3.write_text('{"kind":"after_close"}\n', encoding="utf-8")
    publisher._compress_rotated(seg3)
    assert publisher._compression_worker is None
    assert publisher._compressing_paths == set()
    assert seg3.exists()


def test_monitor_readers_handle_inflight_and_completed_async_compression(
    tmp_path, monkeypatch
):
    from live.event_bus import EventTypes, LiveEvent
    from live.performance_report import build_live_performance_report
    from live.smoke_report import build_live_smoke_report
    from monitor_relay import MonitorRelay

    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.00001,
        compress_rotated_segments=True,
    )

    def record_live_event(event_type: str, ts_ms: int) -> None:
        live_event = LiveEvent(
            event_type=event_type,
            level="info",
            component="lifecycle",
            exchange="bybit",
            user="user01",
            ts_ms=ts_ms,
            data={"note": "x" * 64},
        )
        kind, tags, payload = live_event.to_monitor_event()
        assert publisher.record_event(kind, tags, payload, ts=ts_ms) is not None

    record_live_event(EventTypes.BOT_STARTED, 1_700_000_001_000)

    compression_started = threading.Event()
    release_compression = threading.Event()
    original_gzip_file = publisher._gzip_file

    def paused_gzip(path: Path):
        # Create a real in-flight temp file under publisher.root while paused to verify
        # readers ignore temporary compression artifacts and keep reading the rotated .ndjson.
        probe_temp = publisher.root / ".compression-inflight-probe.tmp"
        probe_temp.write_bytes(b"partial-gzip-bytes")
        with publisher._lock:
            publisher._compression_temp_paths.add(probe_temp)
        try:
            compression_started.set()
            assert release_compression.wait(5.0)
        finally:
            probe_temp.unlink(missing_ok=True)
            with publisher._lock:
                publisher._compression_temp_paths.discard(probe_temp)
        return original_gzip_file(path)

    monkeypatch.setattr(publisher, "_gzip_file", paused_gzip)

    try:
        record_live_event(EventTypes.BOT_READY, 1_700_000_002_000)
        assert compression_started.wait(2.0)

        smoke_inflight = build_live_smoke_report(
            tmp_path, logs_root=None, include_rotated=True
        )
        assert smoke_inflight["monitor"]["live_events"] == 2
        assert smoke_inflight["monitor"]["error_count"] == 0

        perf_inflight = build_live_performance_report(tmp_path, include_rotated=True)
        assert perf_inflight["live_events"] == 2
        assert perf_inflight["error_count"] == 0

        relay = MonitorRelay(monitor_root=str(tmp_path))
        relay_messages = relay.load_recent_messages(limit=10)
        assert any(
            msg.get("type") == "event" and msg.get("kind") == EventTypes.BOT_READY
            for msg in relay_messages
        )
    finally:
        release_compression.set()

    publisher.close(timeout=5.0)

    gz_files = list(publisher.events_dir.glob("*.ndjson.gz"))
    assert len(gz_files) == 1
    assert [p.name for p in publisher.events_dir.glob("*.ndjson")] == ["current.ndjson"]

    smoke_after = build_live_smoke_report(
        tmp_path, logs_root=None, include_rotated=True
    )
    assert smoke_after["monitor"]["live_events"] == 2
    assert smoke_after["monitor"]["error_count"] == 0

    perf_after = build_live_performance_report(tmp_path, include_rotated=True)
    assert perf_after["live_events"] == 2
    assert perf_after["error_count"] == 0


def test_monitor_async_compression_isolates_exists_eio_and_drains_queued_segment(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(tmp_path, compress_rotated_segments=True)
    seg1 = publisher.events_dir / "2026-01-01T00-00-01.ndjson"
    seg2 = publisher.events_dir / "2026-01-01T00-00-02.ndjson"
    seg1.write_text('{"kind":"first"}\n', encoding="utf-8")
    seg2.write_text('{"kind":"second"}\n', encoding="utf-8")

    main_thread_id = threading.get_ident()
    seg1_exists_entered = threading.Event()
    release_seg1_exists = threading.Event()
    original_exists = Path.exists

    def flaky_exists(path_self: Path) -> bool:
        if path_self == seg1 and threading.get_ident() != main_thread_id:
            seg1_exists_entered.set()
            assert release_seg1_exists.wait(5.0)
            raise OSError(errno.EIO, "Input/output error")
        return original_exists(path_self)

    monkeypatch.setattr(Path, "exists", flaky_exists)

    try:
        publisher._compress_rotated(seg1)
        assert seg1_exists_entered.wait(2.0)
        publisher._compress_rotated(seg2)
    finally:
        release_seg1_exists.set()

    assert publisher.flush(timeout=5.0) is True
    publisher.close(timeout=5.0)

    assert seg1.exists()
    assert not seg1.with_suffix(".ndjson.gz").exists()
    assert seg2.with_suffix(".ndjson.gz").exists()
    assert not seg2.exists()
    assert json.loads(gzip.decompress(seg2.with_suffix(".ndjson.gz").read_bytes()))["kind"] == "second"
    assert publisher._compressing_paths == set()
    assert len(publisher._compression_queue) == 0
    assert publisher._compression_queued_paths == set()
    assert publisher._compression_active_path is None
    assert publisher._compression_worker is None


def test_monitor_close_clears_stranded_queue_if_worker_already_exited(tmp_path):
    publisher = _make_publisher(tmp_path, compress_rotated_segments=True)
    stranded = publisher.events_dir / "2026-01-01T00-00-09.ndjson"
    stranded.write_text('{"kind":"stranded"}\n', encoding="utf-8")
    with publisher._compression_lock:
        publisher._compression_queue.append(stranded)
        publisher._compression_queued_paths.add(stranded)
        publisher._compressing_paths.add(stranded)
        publisher._compression_active_path = stranded

    publisher.close(timeout=0.1)

    assert publisher._compressing_paths == set()
    assert len(publisher._compression_queue) == 0
    assert publisher._compression_queued_paths == set()
    assert publisher._compression_active_path is None


def test_monitor_close_returns_promptly_when_os_replace_stalls(
    tmp_path, monkeypatch, caplog
):
    publisher = _make_publisher(tmp_path, compress_rotated_segments=True)
    seg1 = publisher.events_dir / "2026-01-01T00-00-01.ndjson"
    seg2 = publisher.events_dir / "2026-01-01T00-00-02.ndjson"
    seg1.write_text('{"kind":"one"}\n', encoding="utf-8")
    seg2.write_text('{"kind":"two"}\n', encoding="utf-8")

    replace_entered = threading.Event()
    release_replace = threading.Event()
    lock_states: list[tuple[bool, bool]] = []
    original_replace = monitor_publisher_module.os.replace

    def stalled_replace(src, dst):
        if Path(dst) == seg1.with_suffix(".ndjson.gz"):
            lock_states.append(
                (publisher._lock._is_owned(), publisher._compression_lock.locked())
            )
            replace_entered.set()
            assert release_replace.wait(5.0)
        return original_replace(src, dst)

    monkeypatch.setattr(monitor_publisher_module.os, "replace", stalled_replace)

    worker_ref = None
    try:
        publisher._compress_rotated(seg1)
        assert replace_entered.wait(2.0)
        publisher._compress_rotated(seg2)
        with publisher._compression_lock:
            worker_ref = publisher._compression_worker
        assert worker_ref is not None

        t0 = time.monotonic()
        with caplog.at_level(logging.WARNING):
            publisher.close(timeout=0.02)
        elapsed_s = time.monotonic() - t0

        assert elapsed_s < 0.25
        assert lock_states == [(False, False)]
        assert publisher._compression_abort.is_set()
        assert "did not finish within" in caplog.text
        with publisher._compression_lock:
            assert seg2 not in publisher._compressing_paths
            assert len(publisher._compression_queue) == 0
    finally:
        release_replace.set()

    if worker_ref is not None:
        worker_ref.join(timeout=2.0)
        assert not worker_ref.is_alive()

    assert seg1.with_suffix(".ndjson.gz").exists()
    # Because abort was signaled before os.replace() returned, the worker skips unlinking seg1
    # so it cannot delete a replacement publisher's file; readers deduplicate the sibling pair.
    assert seg1.exists()
    assert seg2.exists()
    assert not seg2.with_suffix(".ndjson.gz").exists()
    assert not list(publisher.root.glob(".compression-*.tmp"))
    assert publisher._compressing_paths == set()
    assert publisher._compression_temp_paths == set()


def test_monitor_retention_defers_byte_cap_eviction_until_pending_compression_settles(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=8_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    # First wave: create and finish compressing an older segment well within the 8,000-byte cap.
    for idx in range(5):
        assert (
            publisher.record_event(
                "wave.one",
                ("test",),
                {"idx": idx, "blob": "A" * 1_100},
                ts=now_ms + idx,
            )
            is not None
        )
    assert publisher.flush(timeout=5.0) is True
    older_archives = list(publisher.events_dir.glob("*.ndjson.gz"))
    assert len(older_archives) == 1
    older_archive = older_archives[0]
    assert older_archive.stat().st_size < 1_000

    # Pause gzip on the next rotated segment (while a real .compression-*.tmp file exists).
    compression_paused = threading.Event()
    release_compression = threading.Event()
    original_gzip_open = monitor_publisher_module.gzip.GzipFile
    paused_once = {"done": False}

    class PausingOnceGzipFile:
        def __init__(self, *args, **kwargs):
            self._inner = original_gzip_open(*args, **kwargs)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def write(self, data):
            res = self._inner.write(data)
            if not paused_once["done"]:
                paused_once["done"] = True
                compression_paused.set()
                assert release_compression.wait(5.0)
            return res

    monkeypatch.setattr(monitor_publisher_module.gzip, "GzipFile", PausingOnceGzipFile)

    # Second wave: write > 7,500 bytes uncompressed into current.ndjson, then rotate at +120s
    # so retention runs immediately while the new uncompressed segment exceeds the 8,000-byte cap.
    publisher.event_rotation_bytes = 7_500
    for idx in range(8):
        assert (
            publisher.record_event(
                "wave.two",
                ("test",),
                {"idx": idx, "blob": "B" * 950},
                ts=now_ms + 1_000 + idx,
            )
            is not None
        )

    try:
        assert (
            publisher.record_event(
                "wave.two.rotate",
                ("test",),
                {"trigger": True},
                ts=now_ms + 120_000,
            )
            is not None
        )
        assert compression_paused.wait(2.0)

        # Confirm raw uncompressed bytes currently exceed the 8,000-byte cap while paused.
        total_bytes_while_paused, _candidates = publisher._retention_inventory()
        assert total_bytes_while_paused > 8_000
        # Older compressed segment must NOT have been prematurely evicted.
        assert older_archive.exists()
        assert publisher._retention_cap_recheck_pending is True
    finally:
        release_compression.set()

    assert publisher.flush(timeout=5.0) is True
    publisher.close(timeout=5.0)

    # Once compression settles, both older and newer compressed archives fit under 8,000 bytes.
    assert older_archive.exists()
    gz_files = sorted(publisher.events_dir.glob("*.ndjson.gz"))
    assert len(gz_files) == 2
    assert publisher._retention_cap_recheck_pending is False
    settled_total, _ = publisher._retention_inventory()
    assert settled_total <= 8_000


def test_monitor_retention_enforces_cap_after_compression_and_prunes_age_immediately(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=1.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    compression_started = threading.Event()
    release_compression = threading.Event()
    original_gzip_file = publisher._gzip_file

    def paused_gzip(path: Path):
        compression_started.set()
        assert release_compression.wait(5.0)
        return original_gzip_file(path)

    monkeypatch.setattr(publisher, "_gzip_file", paused_gzip)
    publisher.event_rotation_bytes = 2_000
    assert (
        publisher.record_event(
            "entropy",
            ("test",),
            {"hex": os.urandom(1_200).hex()},
            ts=now_ms + 1_000,
        )
        is not None
    )

    expired_seg = publisher.events_dir / "2020-01-01T00-00-00.ndjson.gz"
    _write_retention_file(expired_seg, size=200, mtime_ms=now_ms - 5 * 24 * 60 * 60 * 1000)
    recent_older = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    recent_older.write_bytes(os.urandom(1_800))
    os.utime(recent_older, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))

    # Choose cap above (manifest + recent_older + post-rotation current.ndjson) so recent_older
    # is preserved while pending compression is in flight, yet below settled size once the
    # high-entropy rotated segment (~1,300+ bytes compressed) finishes compressing.
    manifest_size = publisher.manifest_path.stat().st_size
    publisher.max_total_bytes = manifest_size + recent_older.stat().st_size + 600

    try:
        assert (
            publisher.record_event(
                "entropy.rotate",
                ("test",),
                {"trigger": True},
                ts=now_ms + 120_000,
            )
            is not None
        )
        assert compression_started.wait(2.0)

        # Age-expired segment must be pruned immediately despite pending compression.
        assert not expired_seg.exists()
        # Recent older segment is preserved while compression is pending.
        assert recent_older.exists()
        assert publisher._retention_cap_recheck_pending is True
    finally:
        release_compression.set()

    assert publisher.flush(timeout=5.0) is True
    publisher.close(timeout=5.0)

    # Once compression settles, deferred cap pruning enforces max_total_bytes.
    assert not recent_older.exists()
    assert publisher._retention_cap_recheck_pending is False
    settled_total, _ = publisher._retention_inventory()
    assert settled_total <= publisher.max_total_bytes


def test_monitor_async_compression_backpressure_records_durable_structured_telemetry(
    tmp_path, monkeypatch
):
    from live.event_bus import EventTypes, LIVE_EVENT_MONITOR_PAYLOAD_KEY, ReasonCodes

    publisher = _make_publisher(tmp_path, compress_rotated_segments=True)
    publisher._compression_queue_max_size = 2
    segs = [
        publisher.events_dir / f"2026-01-01T00-00-0{i}.ndjson" for i in range(4)
    ]
    history_seg = publisher.history_dir / "fills.2026-01-01T00-00-04.ndjson"
    for seg in (*segs, history_seg):
        seg.write_text('{"kind":"test"}\n', encoding="utf-8")

    started = threading.Event()
    release = threading.Event()
    original_gzip_file = publisher._gzip_file

    def blocked_gzip(path: Path):
        if path == segs[0]:
            started.set()
            assert release.wait(5.0)
        return original_gzip_file(path)

    monkeypatch.setattr(publisher, "_gzip_file", blocked_gzip)

    try:
        publisher._compress_rotated(segs[0])
        assert started.wait(2.0)
        publisher._compress_rotated(segs[1])
        publisher._compress_rotated(segs[2])
        # First overflow (events) emits immediately; second overflow (history) is throttled
        # until close() flushes pending counts.
        publisher._compress_rotated(segs[3])
        publisher._compress_rotated(history_seg)

        stats = publisher.health_stats()
        assert stats == {
            "compression_queue_depth": 2,
            "compression_queue_maxsize": 2,
            "compression_active": True,
            "compression_skipped_total": 2,
            "compression_skipped_by_category": {"events": 1, "history": 1},
        }
    finally:
        release.set()

    publisher.close(timeout=5.0)

    # Inspect durable event stream directly, independent of caplog/console logs.
    rows = [
        json.loads(line)
        for line in publisher.current_events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    degraded_rows = [
        row
        for row in rows
        if row.get("kind") == EventTypes.SINK_DEGRADED
        and row.get("payload", {}).get(LIVE_EVENT_MONITOR_PAYLOAD_KEY, {}).get("reason_code")
        == ReasonCodes.MONITOR_COMPRESSION_QUEUE_FULL
    ]
    assert len(degraded_rows) == 2

    first_live = degraded_rows[0]["payload"][LIVE_EVENT_MONITOR_PAYLOAD_KEY]
    assert first_live["level"] == "warning"
    assert first_live["status"] == "degraded"
    assert first_live["data"] == {
        "sink": "monitor",
        "skipped_count": 1,
        "skipped_total": 1,
        "queue_depth": 2,
        "queue_maxsize": 2,
        "skipped_segment_category": "events",
        "skipped_segment_categories": [{"category": "events", "count": 1}],
    }

    second_live = degraded_rows[1]["payload"][LIVE_EVENT_MONITOR_PAYLOAD_KEY]
    assert second_live["data"]["sink"] == "monitor"
    assert second_live["data"]["skipped_count"] == 1
    assert second_live["data"]["skipped_total"] == 2
    assert second_live["data"]["skipped_segment_category"] == "history"
    assert second_live["data"]["skipped_segment_categories"] == [
        {"category": "history", "count": 1}
    ]

    # Structured payloads must never leak raw filenames or local paths.
    serialized = json.dumps(degraded_rows)
    for secret_path_fragment in (segs[3].name, history_seg.name, str(tmp_path)):
        assert secret_path_fragment not in serialized


def test_monitor_retiring_worker_does_not_clear_successor_queue_or_state(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.00001,
        compress_rotated_segments=True,
    )
    publisher.event_rotation_bytes = 64

    retiring_worker_ref: dict[str, threading.Thread | None] = {"thread": None}
    retiring_paused = threading.Event()
    release_retiring = threading.Event()
    successor_started = threading.Event()
    release_successor = threading.Event()
    original_gzip_file = publisher._gzip_file
    original_lock = publisher._compression_lock

    class PausingRetiringLock:
        def __enter__(self):
            return original_lock.__enter__()

        def __exit__(self, exc_type, exc, tb):
            should_pause = (
                retiring_worker_ref["thread"] is not None
                and threading.current_thread() is retiring_worker_ref["thread"]
                and publisher._compression_worker is None
                and not retiring_paused.is_set()
            )
            res = original_lock.__exit__(exc_type, exc, tb)
            if should_pause:
                retiring_paused.set()
                assert release_retiring.wait(5.0)
            return res

        def __getattr__(self, name):
            return getattr(original_lock, name)

    wrapped_lock = PausingRetiringLock()
    publisher._compression_lock = wrapped_lock
    publisher._compression_cond = threading.Condition(original_lock)

    gzip_calls = {"count": 0}

    def tracked_gzip(path: Path):
        gzip_calls["count"] += 1
        call_num = gzip_calls["count"]
        if call_num == 1:
            retiring_worker_ref["thread"] = threading.current_thread()
            return original_gzip_file(path)
        if call_num == 2:
            successor_started.set()
            assert release_successor.wait(5.0)
        return original_gzip_file(path)

    monkeypatch.setattr(publisher, "_gzip_file", tracked_gzip)

    try:
        # Trigger first rotation -> worker W1 compresses seg1 and pauses right before outer finally.
        assert (
            publisher.record_event("one", ("test",), {"blob": "a" * 128}, ts=1_000)
            is not None
        )
        assert (
            publisher.record_event("two", ("test",), {"blob": "b" * 128}, ts=2_000)
            is not None
        )
        assert retiring_paused.wait(3.0)
        worker1 = retiring_worker_ref["thread"]
        assert worker1 is not None

        # While W1 is paused right before outer finally, trigger two more rotations so
        # replacement worker W2 starts on seg2 and has seg3 queued.
        assert (
            publisher.record_event("three", ("test",), {"blob": "c" * 128}, ts=3_000)
            is not None
        )
        assert successor_started.wait(3.0)
        assert (
            publisher.record_event("four", ("test",), {"blob": "d" * 128}, ts=4_000)
            is not None
        )
        with original_lock:
            worker2 = publisher._compression_worker
            assert worker2 is not None
            assert worker2 is not worker1
            queued_before = list(publisher._compression_queue)
            active_before = publisher._compression_active_path
            assert active_before is not None
            assert len(queued_before) == 1

        # Release retiring W1 so its outer finally runs while W2 is live.
        release_retiring.set()
        worker1.join(timeout=3.0)
        assert not worker1.is_alive()

        # W1 must NOT have wiped W2's worker slot, active path, queued segment, or protections.
        with original_lock:
            assert publisher._compression_worker is worker2
            assert publisher._compression_active_path == active_before
            assert list(publisher._compression_queue) == queued_before
            assert active_before in publisher._compressing_paths
            assert queued_before[0] in publisher._compressing_paths

        # flush() must still wait while W2 is blocked on seg2.
        assert publisher.flush(timeout=0.05) is False
    finally:
        release_retiring.set()
        release_successor.set()

    assert publisher.flush(timeout=5.0) is True
    publisher.close(timeout=5.0)

    gz_files = sorted(publisher.events_dir.glob("*.ndjson.gz"))
    plain_rotated = [
        p for p in publisher.events_dir.glob("*.ndjson") if p.name != "current.ndjson"
    ]
    assert len(gz_files) == 3
    assert plain_rotated == []


def test_monitor_retention_rechecks_cap_when_all_candidates_are_pending_compression(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    compression_started = threading.Event()
    release_compression = threading.Event()
    original_gzip_file = publisher._gzip_file

    def paused_gzip(path: Path):
        compression_started.set()
        assert release_compression.wait(5.0)
        return original_gzip_file(path)

    monkeypatch.setattr(publisher, "_gzip_file", paused_gzip)
    publisher.event_rotation_bytes = 2_000
    assert (
        publisher.record_event(
            "entropy.only",
            ("test",),
            {"hex": os.urandom(2_400).hex()},
            ts=now_ms + 1_000,
        )
        is not None
    )

    # No other deletion candidates exist: only manifest, current.ndjson, and the single
    # pending high-entropy rotated segment (whose .gz will still exceed max_total_bytes).
    manifest_size = publisher.manifest_path.stat().st_size
    publisher.max_total_bytes = manifest_size + 800

    try:
        assert (
            publisher.record_event(
                "entropy.rotate",
                ("test",),
                {"trigger": True},
                ts=now_ms + 120_000,
            )
            is not None
        )
        assert compression_started.wait(2.0)

        plain_rotated = [
            p for p in publisher.events_dir.glob("*.ndjson") if p.name != "current.ndjson"
        ]
        assert len(plain_rotated) == 1
        assert publisher._retention_cap_recheck_pending is True
    finally:
        release_compression.set()

    assert publisher.flush(timeout=5.0) is True
    publisher.close(timeout=5.0)

    assert list(publisher.events_dir.glob("*.ndjson.gz")) == []
    assert [
        p for p in publisher.events_dir.glob("*.ndjson") if p.name != "current.ndjson"
    ] == []
    assert publisher._retention_cap_recheck_pending is False
    settled_total, _ = publisher._retention_inventory()
    assert settled_total <= publisher.max_total_bytes


def test_monitor_deferred_cap_recheck_retries_after_retention_lock_contention(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    compression_started = threading.Event()
    release_compression = threading.Event()
    compression_finished = threading.Event()
    original_gzip_file = publisher._gzip_file

    def paused_gzip(path: Path):
        compression_started.set()
        assert release_compression.wait(5.0)
        try:
            return original_gzip_file(path)
        finally:
            compression_finished.set()

    monkeypatch.setattr(publisher, "_gzip_file", paused_gzip)
    publisher.event_rotation_bytes = 2_000
    assert (
        publisher.record_event(
            "entropy.contention",
            ("test",),
            {"hex": os.urandom(1_400).hex()},
            ts=now_ms + 1_000,
        )
        is not None
    )

    recent_older = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    recent_older.write_bytes(os.urandom(1_800))
    os.utime(recent_older, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))

    manifest_size = publisher.manifest_path.stat().st_size
    publisher.max_total_bytes = manifest_size + recent_older.stat().st_size + 600

    fg_inventory_captured = threading.Event()
    release_fg_pass = threading.Event()
    original_inventory = publisher._retention_inventory
    pause_next_inventory = {"armed": False}

    def gated_inventory(**kwargs):
        result = original_inventory(**kwargs)
        if pause_next_inventory["armed"]:
            pause_next_inventory["armed"] = False
            fg_inventory_captured.set()
            assert release_fg_pass.wait(5.0)
        return result

    monkeypatch.setattr(publisher, "_retention_inventory", gated_inventory)

    fg_thread: threading.Thread | None = None
    try:
        # Rotate so initial retention arms _retention_cap_recheck_pending while seg1 is paused.
        assert (
            publisher.record_event(
                "entropy.rotate",
                ("test",),
                {"trigger": True},
                ts=now_ms + 120_000,
            )
            is not None
        )
        assert compression_started.wait(2.0)
        assert publisher._retention_cap_recheck_pending is True

        # Start a foreground retention pass that captures the uncompressed inventory and
        # holds _retention_lock while compression finishes and tries to run its deferred recheck.
        pause_next_inventory["armed"] = True
        fg_thread = threading.Thread(
            target=publisher._prune_retention,
            kwargs={"now_ms": now_ms + 180_000, "force": True},
            daemon=True,
        )
        fg_thread.start()
        assert fg_inventory_captured.wait(2.0)

        with publisher._compression_lock:
            worker = publisher._compression_worker
        assert worker is not None

        # Release compression while foreground still holds _retention_lock: worker finishes
        # compression, hits _retention_lock contention, re-arms recheck, and retires.
        release_compression.set()
        assert compression_finished.wait(3.0)
        worker.join(timeout=3.0)
        assert not worker.is_alive()

        # Unpause foreground pass; it must detect the re-armed recheck and prune before releasing.
        release_fg_pass.set()
        fg_thread.join(timeout=3.0)
        assert not fg_thread.is_alive()
    finally:
        release_compression.set()
        release_fg_pass.set()
        if fg_thread is not None:
            fg_thread.join(timeout=2.0)

    assert publisher.flush(timeout=5.0) is True
    publisher.close(timeout=5.0)

    assert not recent_older.exists()
    assert publisher._retention_cap_recheck_pending is False
    settled_total, _ = publisher._retention_inventory()
    assert settled_total <= publisher.max_total_bytes


def test_monitor_close_returns_promptly_when_deferred_retention_unlink_stalls(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    compression_started = threading.Event()
    release_compression = threading.Event()
    original_gzip_file = publisher._gzip_file

    def paused_gzip(path: Path):
        compression_started.set()
        assert release_compression.wait(5.0)
        return original_gzip_file(path)

    monkeypatch.setattr(publisher, "_gzip_file", paused_gzip)
    publisher.event_rotation_bytes = 2_000
    assert (
        publisher.record_event(
            "entropy.stall",
            ("test",),
            {"hex": os.urandom(1_400).hex()},
            ts=now_ms + 1_000,
        )
        is not None
    )

    recent_older = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    recent_older.write_bytes(os.urandom(1_800))
    os.utime(recent_older, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))
    manifest_size = publisher.manifest_path.stat().st_size
    publisher.max_total_bytes = manifest_size + recent_older.stat().st_size + 600

    unlink_entered = threading.Event()
    release_unlink = threading.Event()
    original_path_unlink = Path.unlink

    def stalled_unlink(self_path: Path, missing_ok: bool = False):
        if self_path == recent_older:
            unlink_entered.set()
            assert release_unlink.wait(5.0)
        return original_path_unlink(self_path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stalled_unlink)

    worker_ref: threading.Thread | None = None
    try:
        assert (
            publisher.record_event(
                "entropy.rotate",
                ("test",),
                {"trigger": True},
                ts=now_ms + 120_000,
            )
            is not None
        )
        assert compression_started.wait(2.0)
        with publisher._compression_lock:
            worker_ref = publisher._compression_worker
        assert worker_ref is not None
        assert publisher._retention_cap_recheck_pending is True

        release_compression.set()
        assert unlink_entered.wait(3.0)

        started_close = time.monotonic()
        publisher.close(timeout=0.02)
        elapsed = time.monotonic() - started_close
        assert elapsed < 0.5
    finally:
        release_compression.set()
        release_unlink.set()
        if worker_ref is not None:
            worker_ref.join(timeout=3.0)


def test_monitor_retention_inventory_avoids_double_counting_temp_moved_to_archive_mid_scan(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        retain_days=7.0,
        max_total_bytes=10_000_000,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    older_archive = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    older_archive.write_bytes(b"O" * 2_000)
    os.utime(older_archive, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))

    temp_file = publisher.root / ".compression-late-race.tmp"
    temp_file.write_bytes(b"G" * 3_000)
    os.utime(temp_file, (now_ms / 1000.0, now_ms / 1000.0))
    published_gz = publisher.events_dir / "2026-01-01T01-00-00.ndjson.gz"

    # Settled inventory size counts the moved inode once; double-counting temp + gz
    # would exceed max_total_bytes by ~2,900 bytes and evict older_archive.
    settled_expected, _ = publisher._retention_inventory()
    publisher.max_total_bytes = settled_expected + 100

    moved = {"done": False}
    original_scandir = monitor_publisher_module.os.scandir

    def moving_scandir(directory):
        if Path(directory) == publisher.events_dir and not moved["done"]:
            moved["done"] = True
            os.replace(temp_file, published_gz)
        return original_scandir(directory)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", moving_scandir)
    publisher._prune_retention(now_ms=now_ms, force=True)

    assert moved["done"] is True
    assert not temp_file.exists()
    assert published_gz.exists()
    assert older_archive.exists()

    # Also verify a compression temp registered live after inventory starts is excluded.
    late_active_temp = publisher.root / ".compression-live-active.tmp"
    late_active_temp.write_bytes(b"A" * 2_500)
    os.utime(late_active_temp, (now_ms / 1000.0, now_ms / 1000.0))
    registered = {"done": False}

    def register_late_temp_scandir(directory):
        if Path(directory) == publisher.root and not registered["done"]:
            registered["done"] = True
            with publisher._compression_lock:
                publisher._compression_temp_paths.add(late_active_temp)
        return original_scandir(directory)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", register_late_temp_scandir)
    try:
        total_with_late_active, _ = publisher._retention_inventory()
        assert registered["done"] is True
        assert total_with_late_active == settled_expected
    finally:
        with publisher._compression_lock:
            publisher._compression_temp_paths.discard(late_active_temp)
        late_active_temp.unlink(missing_ok=True)
    publisher.close(timeout=5.0)


def test_monitor_close_flushes_standalone_backpressure_without_running_retention(
    tmp_path, monkeypatch
):
    from live.event_bus import EventTypes, LIVE_EVENT_MONITOR_PAYLOAD_KEY, ReasonCodes

    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.00001,
        retain_days=1.0,
        max_total_bytes=10_000_000,
        compress_rotated_segments=True,
    )
    publisher._compression_queue_max_size = 1
    # Rate-limit mid-run standalone emission so skips remain pending until close().
    publisher._compression_backpressure_next_emit_monotonic = time.monotonic() + 3_600.0

    compression_started = threading.Event()
    release_compression = threading.Event()
    original_gzip_file = publisher._gzip_file
    paused_once = {"done": False}

    def blocked_first_gzip(path: Path):
        if not paused_once["done"]:
            paused_once["done"] = True
            compression_started.set()
            assert release_compression.wait(5.0)
        return original_gzip_file(path)

    monkeypatch.setattr(publisher, "_gzip_file", blocked_first_gzip)

    try:
        for idx in range(4):
            assert (
                publisher.record_event(
                    "close.bp",
                    ("test",),
                    {"idx": idx, "blob": "x" * 128},
                    ts=1_700_000_000_000 + idx * 1_000,
                )
                is not None
            )
            if idx == 1:
                assert compression_started.wait(2.0)
    finally:
        release_compression.set()

    assert publisher.flush(timeout=5.0) is True
    assert publisher.has_unreported_compression_backpressure() is True

    # Place an age-expired archive and mark retention due; stall unlink if retention runs.
    expired_archive = publisher.events_dir / "2020-01-01T00-00-00.ndjson.gz"
    expired_archive.write_bytes(b"expired")
    os.utime(expired_archive, (1.0, 1.0))
    publisher.last_retention_ms = 0

    unlink_called = threading.Event()
    release_unlink = threading.Event()
    original_path_unlink = Path.unlink

    def stalled_expired_unlink(self_path: Path, missing_ok: bool = False):
        if self_path == expired_archive:
            unlink_called.set()
            assert release_unlink.wait(5.0)
        return original_path_unlink(self_path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stalled_expired_unlink)
    try:
        started_close = time.monotonic()
        publisher.close(timeout=0.02)
        elapsed = time.monotonic() - started_close
    finally:
        release_unlink.set()

    assert elapsed < 0.25
    assert not unlink_called.is_set()
    assert expired_archive.exists()

    rows = [
        json.loads(line)
        for line in publisher.current_events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    degraded_rows = [
        row
        for row in rows
        if row.get("kind") == EventTypes.SINK_DEGRADED
        and row.get("payload", {})
        .get(LIVE_EVENT_MONITOR_PAYLOAD_KEY, {})
        .get("reason_code")
        == ReasonCodes.MONITOR_COMPRESSION_QUEUE_FULL
    ]
    assert len(degraded_rows) == 1
    assert (
        degraded_rows[0]["payload"][LIVE_EVENT_MONITOR_PAYLOAD_KEY]["data"][
            "skipped_count"
        ]
        >= 1
    )


def test_monitor_retention_inventory_retries_torn_scan_across_compression_handoff(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    older_archive = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    older_archive.write_bytes(b"O" * 2_000)
    os.utime(older_archive, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))

    # Stage > 4,000 bytes of highly compressible data in current.ndjson so the next
    # record_event() rotates it into a ~4,200-byte plain segment that compresses to < 400 bytes.
    publisher.event_rotation_bytes = 2_000
    assert (
        publisher.record_event(
            "compressible.stage",
            ("test",),
            {"blob": "A" * 4_200},
            ts=now_ms + 1_000,
        )
        is not None
    )

    # Cap fits manifest + older_archive + settled compressed segment + new current.ndjson,
    # but charging the stale ~4,200-byte plain segment as ordinary retained bytes exceeds it
    # and would evict older_archive.
    manifest_size = publisher.manifest_path.stat().st_size
    publisher.max_total_bytes = manifest_size + older_archive.stat().st_size + 1_500

    compression_entered = threading.Event()
    release_compression = threading.Event()
    compression_finished = threading.Event()
    rotated_holder: dict[str, Path | None] = {"path": None}
    original_gzip_file = publisher._gzip_file

    def gated_gzip(path: Path):
        rotated_holder["path"] = path
        compression_entered.set()
        assert release_compression.wait(5.0)
        try:
            return original_gzip_file(path)
        finally:
            compression_finished.set()

    monkeypatch.setattr(publisher, "_gzip_file", gated_gzip)

    handoff_triggered = {"done": False}
    stat_raced = {"done": False}
    original_scandir = monitor_publisher_module.os.scandir

    class RacingDirEntry:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def stat(self, *args, **kwargs):
            result = self._inner.stat(*args, **kwargs)
            rotated_path = rotated_holder["path"]
            if (
                rotated_path is not None
                and Path(self._inner.path) == rotated_path
                and not stat_raced["done"]
            ):
                stat_raced["done"] = True
                # After statting the plain rotated segment (which was absent from the stale
                # compressing_paths snapshot), let the real worker publish .gz, unlink the
                # plain file, and clear _compressing_paths before inventory rechecks the lock.
                release_compression.set()
                assert compression_finished.wait(3.0)
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    with publisher._compression_lock:
                        if rotated_path not in publisher._compressing_paths:
                            break
                    time.sleep(0.002)
            return result

    class RacingScandirWrapper:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def __iter__(self):
            for entry in self._inner:
                yield RacingDirEntry(entry)

    def racing_scandir(directory):
        if Path(directory) == publisher.events_dir and not handoff_triggered["done"]:
            handoff_triggered["done"] = True
            # Trigger real rotation + async compression worker AFTER _retention_inventory
            # captured gen_before and compressing_paths for events_dir.
            assert (
                publisher.record_event(
                    "compressible.rotate",
                    ("test",),
                    {"trigger": True},
                    ts=now_ms + 120_000,
                )
                is not None
            )
            assert compression_entered.wait(2.0)
            return RacingScandirWrapper(original_scandir(directory))
        return original_scandir(directory)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", racing_scandir)
    try:
        publisher._prune_retention(now_ms=now_ms + 120_000, force=True)
    finally:
        release_compression.set()

    assert publisher.flush(timeout=5.0) is True
    publisher.close(timeout=5.0)

    assert handoff_triggered["done"] is True
    assert stat_raced["done"] is True
    assert older_archive.exists()
    gz_files = sorted(publisher.events_dir.glob("*.ndjson.gz"))
    assert len(gz_files) == 2
    assert [
        p for p in publisher.events_dir.glob("*.ndjson") if p.name != "current.ndjson"
    ] == []
    settled_total, _ = publisher._retention_inventory()
    assert settled_total <= publisher.max_total_bytes


def test_monitor_retention_cap_accounting_consistent_with_hard_linked_archives(tmp_path):
    publisher = _make_publisher(
        tmp_path,
        retain_days=7.0,
        max_total_bytes=100_000,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    protected_nested = publisher.events_dir / "nested"
    protected_nested.mkdir(parents=True, exist_ok=True)

    oldest_archive = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    oldest_archive.write_bytes(b"H" * 2_000)
    os.utime(oldest_archive, ((now_ms - 20_000) / 1000.0, (now_ms - 20_000) / 1000.0))

    protected_link = protected_nested / "kept.ndjson.gz"
    os.link(oldest_archive, protected_link)

    second_archive = publisher.events_dir / "2026-01-01T00-00-02.ndjson.gz"
    second_archive.write_bytes(b"S" * 1_000)
    os.utime(second_archive, ((now_ms - 10_000) / 1000.0, (now_ms - 10_000) / 1000.0))

    # Cap equals protected files (manifest + current.ndjson + protected_link 2,000B).
    # Unlinking oldest_archive alone leaves protected_link + second_archive 1,000 bytes over cap,
    # so cap pruning must also evict second_archive identically to master.
    protected_baseline = (
        publisher.manifest_path.stat().st_size
        + publisher.current_events_path.stat().st_size
        + protected_link.stat().st_size
    )
    publisher.max_total_bytes = protected_baseline

    publisher._prune_retention(now_ms=now_ms, force=True)
    publisher.close(timeout=5.0)

    assert not oldest_archive.exists()
    assert not second_archive.exists()
    assert protected_link.exists()
    settled_total, _ = publisher._retention_inventory()
    assert settled_total <= publisher.max_total_bytes


def test_monitor_flush_respects_timeout_when_settled_deferred_retention_unlink_stalls(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    compression_started = threading.Event()
    release_compression = threading.Event()
    compression_finished = threading.Event()
    original_gzip_file = publisher._gzip_file

    def paused_gzip(path: Path):
        compression_started.set()
        assert release_compression.wait(5.0)
        try:
            return original_gzip_file(path)
        finally:
            compression_finished.set()

    monkeypatch.setattr(publisher, "_gzip_file", paused_gzip)
    publisher.event_rotation_bytes = 2_000
    assert (
        publisher.record_event(
            "entropy.flush.timeout",
            ("test",),
            {"hex": os.urandom(1_400).hex()},
            ts=now_ms + 1_000,
        )
        is not None
    )

    recent_older = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    recent_older.write_bytes(os.urandom(1_800))
    os.utime(recent_older, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))
    manifest_size = publisher.manifest_path.stat().st_size
    publisher.max_total_bytes = manifest_size + recent_older.stat().st_size + 600

    fg_inventory_entered = threading.Event()
    release_fg_pass = threading.Event()
    fail_next_inventory = {"armed": False}
    original_inventory = publisher._retention_inventory

    def failing_fg_inventory(**kwargs):
        if fail_next_inventory["armed"]:
            fail_next_inventory["armed"] = False
            fg_inventory_entered.set()
            assert release_fg_pass.wait(5.0)
            raise RuntimeError("simulated foreground inventory failure")
        return original_inventory(**kwargs)

    monkeypatch.setattr(publisher, "_retention_inventory", failing_fg_inventory)

    unlink_entered = threading.Event()
    release_unlink = threading.Event()
    original_path_unlink = Path.unlink

    def stalled_unlink(self_path: Path, missing_ok: bool = False):
        if self_path == recent_older:
            unlink_entered.set()
            assert release_unlink.wait(5.0)
        return original_path_unlink(self_path, missing_ok=missing_ok)

    fg_thread: threading.Thread | None = None
    try:
        # Rotate so initial retention arms _retention_cap_recheck_pending while compression pauses.
        assert (
            publisher.record_event(
                "entropy.rotate",
                ("test",),
                {"trigger": True},
                ts=now_ms + 120_000,
            )
            is not None
        )
        assert compression_started.wait(2.0)
        assert publisher._retention_cap_recheck_pending is True

        # Start a foreground retention pass that holds _retention_lock while compression
        # settles, then fails its inventory so _retention_cap_recheck_pending stays armed
        # after the worker has retired.
        fail_next_inventory["armed"] = True
        fg_thread = threading.Thread(
            target=publisher._prune_retention,
            kwargs={"now_ms": now_ms + 180_000, "force": True},
            daemon=True,
        )
        fg_thread.start()
        assert fg_inventory_entered.wait(2.0)

        with publisher._compression_lock:
            worker = publisher._compression_worker
        assert worker is not None

        release_compression.set()
        assert compression_finished.wait(3.0)
        worker.join(timeout=3.0)
        assert not worker.is_alive()

        release_fg_pass.set()
        fg_thread.join(timeout=3.0)
        assert not fg_thread.is_alive()

        with publisher._compression_lock:
            assert publisher._compression_worker is None
            assert publisher._retention_cap_recheck_pending is True
        assert recent_older.exists()

        # Stall archive unlink on the settled retry path; flush(timeout=0.02) must offload
        # the recheck to the background worker and return False promptly within its deadline.
        monkeypatch.setattr(Path, "unlink", stalled_unlink)
        started_flush = time.monotonic()
        flushed = publisher.flush(timeout=0.02)
        elapsed = time.monotonic() - started_flush
        assert flushed is False
        assert elapsed < 0.25
        assert unlink_entered.wait(2.0)
    finally:
        release_compression.set()
        release_fg_pass.set()
        release_unlink.set()
        if fg_thread is not None:
            fg_thread.join(timeout=2.0)

    assert publisher.flush(timeout=5.0) is True
    publisher.close(timeout=5.0)

    assert not recent_older.exists()
    assert publisher._retention_cap_recheck_pending is False
    settled_total, _ = publisher._retention_inventory()
    assert settled_total <= publisher.max_total_bytes


@pytest.mark.parametrize("compress_rotated_segments", [True, False])
def test_monitor_retention_inventory_covers_current_to_rotated_rename(
    tmp_path, monkeypatch, compress_rotated_segments
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=compress_rotated_segments,
    )
    now_ms = int(time.time() * 1000)

    older_archive = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    older_archive.write_bytes(b"O" * 2_000)
    os.utime(older_archive, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))

    publisher.event_rotation_bytes = 2_000
    assert (
        publisher.record_event(
            "rename.stage",
            ("test",),
            {"blob": "A" * 4_200},
            ts=now_ms + 1_000,
        )
        is not None
    )

    # Cap fits manifest + older_archive + settled rotated segment + new current.ndjson,
    # but double-counting current.ndjson and its renamed rotated pathname exceeds it.
    manifest_size = publisher.manifest_path.stat().st_size
    current_size = publisher.current_events_path.stat().st_size
    publisher.max_total_bytes = (
        manifest_size
        + older_archive.stat().st_size
        + (2_500 if compress_rotated_segments else current_size + 1_000)
    )

    rename_started = threading.Event()
    release_after_rename = threading.Event()
    original_replace = monitor_publisher_module.os.replace

    def gated_replace(src, dst):
        result = original_replace(src, dst)
        if Path(src) == publisher.current_events_path and Path(dst).parent == publisher.events_dir:
            rename_started.set()
            assert release_after_rename.wait(5.0)
        return result

    monkeypatch.setattr(monitor_publisher_module.os, "replace", gated_replace)

    writer_thread: threading.Thread | None = None
    saw_current = {"done": False}
    original_scandir = monitor_publisher_module.os.scandir

    class RenameRacingScandir:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def __iter__(self):
            nonlocal writer_thread
            entries = list(self._inner)
            # Ensure current.ndjson is yielded first, then gate a real rotation rename
            # immediately after current.ndjson is yielded so the rotated pathname appears
            # in the same directory scan while os.replace() is paused before touch().
            entries.sort(key=lambda e: (0 if e.name == "current.ndjson" else 1, e.name))
            for entry in entries:
                yield entry
                if entry.name == "current.ndjson" and not saw_current["done"]:
                    saw_current["done"] = True
                    writer_thread = threading.Thread(
                        target=publisher.record_event,
                        args=("rename.trigger", ("test",), {"trigger": True}),
                        kwargs={"ts": now_ms + 120_000},
                        daemon=True,
                    )
                    writer_thread.start()
                    assert rename_started.wait(2.0)
                    for extra in original_scandir(publisher.events_dir):
                        if extra.name.endswith(".ndjson") and extra.name != "current.ndjson":
                            yield extra

    def racing_scandir(directory):
        if Path(directory) == publisher.events_dir and not saw_current["done"]:
            return RenameRacingScandir(original_scandir(directory))
        return original_scandir(directory)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", racing_scandir)
    try:
        prune_thread = threading.Thread(
            target=publisher._prune_retention,
            kwargs={"now_ms": now_ms + 120_000, "force": True},
            daemon=True,
        )
        prune_thread.start()
        assert rename_started.wait(2.0)
        time.sleep(0.05)
        release_after_rename.set()
        prune_thread.join(timeout=5.0)
        assert not prune_thread.is_alive()
        if writer_thread is not None:
            writer_thread.join(timeout=5.0)
            assert not writer_thread.is_alive()
    finally:
        release_after_rename.set()

    assert publisher.flush(timeout=5.0) is True
    publisher.close(timeout=5.0)

    assert saw_current["done"] is True
    assert older_archive.exists()
    if not compress_rotated_segments:
        rotated_plain = [
            p for p in publisher.events_dir.glob("*.ndjson") if p.name != "current.ndjson"
        ]
        assert len(rotated_plain) == 1
    settled_total, _ = publisher._retention_inventory()
    assert settled_total <= publisher.max_total_bytes


@pytest.mark.parametrize("kind", ["events", "history"])
def test_monitor_rotation_releases_compression_reservation_when_touch_fails(
    tmp_path, monkeypatch, kind
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.001,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)
    publisher.event_rotation_bytes = 200

    if kind == "events":
        assert publisher.record_event("touch.stage", ("test",), {"blob": "X" * 400}, ts=now_ms) is not None
        target_current = publisher.current_events_path
    else:
        assert (
            publisher.record_history_entry(
                "candles",
                "candle",
                {"blob": "X" * 400},
                ts=now_ms,
                symbol="BTC/USDT:USDT",
                timeframe="1h",
            )
            is not None
        )
        target_current = publisher._history_current_path("candles")

    original_touch = Path.touch
    failed_once = {"done": False}

    def failing_touch(self_path: Path, *args, **kwargs):
        if self_path == target_current and not failed_once["done"]:
            failed_once["done"] = True
            raise OSError("simulated touch failure after rename")
        return original_touch(self_path, *args, **kwargs)

    monkeypatch.setattr(Path, "touch", failing_touch)
    if kind == "events":
        rotated = publisher._rotate_events_if_needed(now_ms=now_ms + 120_000)
    else:
        rotated = publisher._rotate_history_if_needed("candles", now_ms=now_ms + 120_000)

    assert failed_once["done"] is True
    assert rotated is None
    with publisher._compression_lock:
        assert publisher._compressing_paths == set()
    assert publisher.flush(timeout=1.0) is True

    # Retention can still prune the rotated archive (not stranded in _compressing_paths).
    search_dir = publisher.events_dir if kind == "events" else publisher.history_dir
    rotated_files = [
        p
        for p in search_dir.glob("*.ndjson")
        if p.name != "current.ndjson" and not p.name.endswith(".current.ndjson")
    ]
    assert len(rotated_files) == 1
    old_ts = (now_ms - 10 * 86_400_000) / 1000.0
    os.utime(rotated_files[0], (old_ts, old_ts))
    publisher._prune_retention(now_ms=now_ms + 240_000, force=True)
    assert not rotated_files[0].exists()
    publisher.close(timeout=5.0)


@pytest.mark.parametrize("kind", ["events", "history"])
def test_monitor_rotation_rollback_wakes_waiting_flush(tmp_path, monkeypatch, kind):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.001,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)
    publisher.event_rotation_bytes = 200

    if kind == "events":
        assert (
            publisher.record_event("wake.stage", ("test",), {"blob": "X" * 400}, ts=now_ms)
            is not None
        )
        target_current = publisher.current_events_path
    else:
        assert (
            publisher.record_history_entry(
                "candles",
                "candle",
                {"blob": "X" * 400},
                ts=now_ms,
                symbol="BTC/USDT:USDT",
                timeframe="1h",
            )
            is not None
        )
        target_current = publisher._history_current_path("candles")

    touch_entered = threading.Event()
    release_touch = threading.Event()
    original_touch = Path.touch

    def gated_failing_touch(self_path: Path, *args, **kwargs):
        if self_path == target_current:
            touch_entered.set()
            assert release_touch.wait(5.0)
            raise OSError("simulated ENOSPC on replacement touch")
        return original_touch(self_path, *args, **kwargs)

    monkeypatch.setattr(Path, "touch", gated_failing_touch)

    def run_rotate():
        if kind == "events":
            return publisher._rotate_events_if_needed(now_ms=now_ms + 120_000)
        return publisher._rotate_history_if_needed("candles", now_ms=now_ms + 120_000)

    rotate_thread = threading.Thread(target=run_rotate, daemon=True)
    flush_result: dict[str, object] = {}
    try:
        rotate_thread.start()
        assert touch_entered.wait(2.0)

        # Arm a pending deferred cap recheck while _compressing_paths holds the in-progress
        # rotation reservation so flush() blocks waiting on _compression_cond.
        with publisher._compression_lock:
            assert len(publisher._compressing_paths) == 1
            assert publisher._compression_worker is None
            publisher._retention_cap_recheck_pending = True
            publisher._retention_cap_recheck_now_ms = now_ms + 120_000

        def run_flush():
            t0 = time.monotonic()
            flush_result["ok"] = publisher.flush(timeout=1.0)
            flush_result["elapsed"] = time.monotonic() - t0

        flush_thread = threading.Thread(target=run_flush, daemon=True)
        flush_thread.start()
        time.sleep(0.05)
        assert flush_thread.is_alive()

        release_touch.set()
        rotate_thread.join(timeout=3.0)
        assert not rotate_thread.is_alive()
        flush_thread.join(timeout=3.0)
        assert not flush_thread.is_alive()
    finally:
        release_touch.set()

    assert flush_result.get("ok") is True
    assert flush_result.get("elapsed", 9.9) < 0.5
    with publisher._compression_lock:
        assert publisher._compressing_paths == set()
        assert publisher._retention_cap_recheck_pending is False
    publisher.close(timeout=5.0)


def test_monitor_retention_inventory_handles_hard_linked_current_history_rename(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=False,
    )
    now_ms = int(time.time() * 1000)
    publisher.event_rotation_bytes = 2_000

    # Two independent hard-linked *.current.ndjson files sharing one inode.
    assert (
        publisher.record_history_entry(
            "candles_b",
            "candle",
            {"blob": "B" * 4_200},
            ts=now_ms + 1_000,
            symbol="BTC/USDT:USDT",
            timeframe="1h",
        )
        is not None
    )
    curr_b = publisher._history_current_path("candles_b")
    curr_a = publisher._history_current_path("candles_a")
    os.link(curr_b, curr_a)
    publisher.history_segment_started_ms["candles_a"] = now_ms + 1_000

    older_archive = publisher.history_dir / "candles_b.2026-01-01T00-00-01.ndjson"
    older_archive.write_bytes(b"O" * 2_000)
    os.utime(older_archive, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))

    # Cap fits manifest + current_events + BOTH hard-linked current charges + older_archive
    # + the small new trigger record, but NOT a third phantom charge for the moved inode.
    link_size = curr_b.stat().st_size
    manifest_size = publisher.manifest_path.stat().st_size
    publisher.max_total_bytes = manifest_size + older_archive.stat().st_size + (2 * link_size) + 1_000

    rename_started = threading.Event()
    release_after_rename = threading.Event()
    original_replace = monitor_publisher_module.os.replace

    def gated_replace(src, dst):
        result = original_replace(src, dst)
        if Path(src) == curr_b and Path(dst).parent == publisher.history_dir:
            rename_started.set()
            assert release_after_rename.wait(5.0)
        return result

    monkeypatch.setattr(monitor_publisher_module.os, "replace", gated_replace)

    writer_thread: threading.Thread | None = None
    saw_both = {"done": False}
    original_scandir = monitor_publisher_module.os.scandir

    class HardLinkRenameScandir:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def __iter__(self):
            nonlocal writer_thread
            entries = list(self._inner)
            entries.sort(key=lambda e: e.name)
            for entry in entries:
                yield entry
                if entry.name == curr_b.name and not saw_both["done"]:
                    saw_both["done"] = True
                    writer_thread = threading.Thread(
                        target=publisher.record_history_entry,
                        args=("candles_b", "candle", {"trigger": True}),
                        kwargs={
                            "ts": now_ms + 120_000,
                            "symbol": "BTC/USDT:USDT",
                            "timeframe": "1h",
                        },
                        daemon=True,
                    )
                    writer_thread.start()
                    assert rename_started.wait(2.0)
                    for extra in original_scandir(publisher.history_dir):
                        if (
                            extra.name.startswith("candles_b.")
                            and extra.name.endswith(".ndjson")
                            and extra.name != curr_b.name
                            and extra.name != older_archive.name
                        ):
                            yield extra

    def racing_scandir(directory):
        if Path(directory) == publisher.history_dir and not saw_both["done"]:
            return HardLinkRenameScandir(original_scandir(directory))
        return original_scandir(directory)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", racing_scandir)
    try:
        prune_thread = threading.Thread(
            target=publisher._prune_retention,
            kwargs={"now_ms": now_ms + 120_000, "force": True},
            daemon=True,
        )
        prune_thread.start()
        assert rename_started.wait(2.0)
        time.sleep(0.05)
        release_after_rename.set()
        prune_thread.join(timeout=5.0)
        assert not prune_thread.is_alive()
        if writer_thread is not None:
            writer_thread.join(timeout=5.0)
            assert not writer_thread.is_alive()
    finally:
        release_after_rename.set()

    publisher.close(timeout=5.0)

    assert saw_both["done"] is True
    assert older_archive.exists()
    rotated_b = [
        p
        for p in publisher.history_dir.glob("candles_b.*.ndjson")
        if p.name != curr_b.name and p.name != older_archive.name
    ]
    assert len(rotated_b) == 1
    settled_total, _ = publisher._retention_inventory()
    # Both independent live pathnames (curr_a + rotated_b) remain charged cleanly under cap.
    assert settled_total >= (2 * link_size) + older_archive.stat().st_size
    assert settled_total <= publisher.max_total_bytes


def test_monitor_delayed_gzip_preserves_archive_mtime_across_queue_full_skip(
    tmp_path, monkeypatch
):
    from live.event_query import _limit_recent_event_files_per_bot

    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.001,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    publisher.event_rotation_bytes = 200
    publisher._compression_queue_max_size = 1
    now_ms = int(time.time() * 1000)

    first_started = threading.Event()
    release_first = threading.Event()
    original_gzip = publisher._gzip_file
    gated = {"armed": True}

    def gated_gzip(path: Path):
        if gated["armed"]:
            gated["armed"] = False
            first_started.set()
            assert release_first.wait(5.0)
        return original_gzip(path)

    monkeypatch.setattr(publisher, "_gzip_file", gated_gzip)
    try:
        # 1) Create and rotate an older segment (held in worker), with distinct older mtime.
        assert publisher.record_event("age.first", ("test",), {"blob": "A" * 500}, ts=now_ms) is not None
        assert (
            publisher.record_event("age.rotate1", ("test",), {"blob": "B" * 500}, ts=now_ms + 60_000)
            is not None
        )
        assert first_started.wait(2.0)

        # 2) Rotate a second segment (fills the 1-slot queue).
        assert (
            publisher.record_event("age.rotate2", ("test",), {"blob": "C" * 500}, ts=now_ms + 120_000)
            is not None
        )
        # 3) Rotate a third, newest segment while queue is full -> skipped and stays plain.
        assert (
            publisher.record_event("age.rotate3", ("test",), {"blob": "D" * 500}, ts=now_ms + 180_000)
            is not None
        )

        plain_segments = sorted(
            p for p in publisher.events_dir.glob("*.ndjson") if p.name != "current.ndjson"
        )
        assert len(plain_segments) == 3
        older_plain, middle_plain, newest_plain = plain_segments
        # Assign well-separated recent mtimes (within retain_days) so age ordering is deterministic.
        base_mtime = (now_ms / 1000.0) - 600.0
        os.utime(older_plain, (base_mtime + 100.0, base_mtime + 100.0))
        os.utime(middle_plain, (base_mtime + 200.0, base_mtime + 200.0))
        os.utime(newest_plain, (base_mtime + 300.0, base_mtime + 300.0))
        os.utime(publisher.current_events_path, (base_mtime + 50.0, base_mtime + 50.0))

        release_first.set()
        assert publisher.flush(timeout=5.0) is True
    finally:
        release_first.set()

    older_gz = older_plain.with_suffix(older_plain.suffix + ".gz")
    middle_gz = middle_plain.with_suffix(middle_plain.suffix + ".gz")
    assert older_gz.exists()
    assert middle_gz.exists()
    assert newest_plain.exists()
    # Delayed gzip preserved original mtimes (< newest_plain).
    assert older_gz.stat().st_mtime < middle_gz.stat().st_mtime < newest_plain.stat().st_mtime

    # 2-file per-bot selector must still select current + newest_plain (NOT older_gz).
    limited, skipped, _groups = _limit_recent_event_files_per_bot(
        [publisher.current_events_path, older_gz, middle_gz, newest_plain], 2
    )
    assert skipped == 2
    assert set(limited) == {publisher.current_events_path, newest_plain}

    # Cap pass just 1 byte over total must evict older_gz first, preserving newest_plain.
    total_before, _ = publisher._retention_inventory()
    publisher.max_total_bytes = total_before - 1
    publisher._prune_retention(now_ms=now_ms + 300_000, force=True)
    publisher.close(timeout=5.0)

    assert not older_gz.exists()
    assert newest_plain.exists()


def test_monitor_gzip_aborts_publication_when_utime_fails(tmp_path, monkeypatch):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.001,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    publisher.event_rotation_bytes = 200
    now_ms = int(time.time() * 1000)

    original_utime = monitor_publisher_module.os.utime

    def failing_utime(target, *args, **kwargs):
        if Path(target).name.startswith(".compression-") and Path(target).suffix == ".tmp":
            raise OSError("simulated utime failure")
        return original_utime(target, *args, **kwargs)

    monkeypatch.setattr(monitor_publisher_module.os, "utime", failing_utime)
    assert publisher.record_event("utime.stage", ("test",), {"blob": "A" * 500}, ts=now_ms) is not None
    assert (
        publisher.record_event("utime.rotate", ("test",), {"blob": "B" * 500}, ts=now_ms + 60_000)
        is not None
    )
    assert publisher.flush(timeout=5.0) is True
    publisher.close(timeout=5.0)

    # Plain rotated segment stays intact with no .gz published and no temp left behind.
    plain_segments = [
        p for p in publisher.events_dir.glob("*.ndjson") if p.name != "current.ndjson"
    ]
    assert len(plain_segments) == 1
    assert list(publisher.events_dir.glob("*.ndjson.gz")) == []
    assert list(publisher.root.glob(".compression-*.tmp")) == []


def test_monitor_gzip_rechecks_abort_after_utime_before_publication(tmp_path, monkeypatch):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.001,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    publisher.event_rotation_bytes = 200
    now_ms = int(time.time() * 1000)

    utime_entered = threading.Event()
    release_utime = threading.Event()
    original_utime = monitor_publisher_module.os.utime
    stalled = {"armed": True}

    def stalled_utime(target, *args, **kwargs):
        if (
            stalled["armed"]
            and Path(target).name.startswith(".compression-")
            and Path(target).suffix == ".tmp"
        ):
            stalled["armed"] = False
            utime_entered.set()
            assert release_utime.wait(5.0)
        return original_utime(target, *args, **kwargs)

    monkeypatch.setattr(monitor_publisher_module.os, "utime", stalled_utime)
    try:
        assert (
            publisher.record_event("utime.abort.stage", ("test",), {"blob": "A" * 500}, ts=now_ms)
            is not None
        )
        assert (
            publisher.record_event(
                "utime.abort.rotate", ("test",), {"blob": "B" * 500}, ts=now_ms + 60_000
            )
            is not None
        )
        assert utime_entered.wait(2.0)

        with publisher._compression_lock:
            worker = publisher._compression_worker
        assert worker is not None

        t0 = time.monotonic()
        publisher.close(timeout=0.02)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25
        assert publisher._compression_abort.is_set() is True

        # Simulate a replacement publisher pruning the expired plain archive before utime releases.
        plain_segments = [
            p for p in publisher.events_dir.glob("*.ndjson") if p.name != "current.ndjson"
        ]
        assert len(plain_segments) == 1
        plain_segments[0].unlink()

        release_utime.set()
        worker.join(timeout=3.0)
        assert not worker.is_alive()
    finally:
        release_utime.set()

    # The aborted worker must not republish the deleted archive as .gz and must remove its temp.
    assert list(publisher.events_dir.glob("*.ndjson.gz")) == []
    assert list(publisher.root.glob(".compression-*.tmp")) == []


def test_monitor_close_drains_settled_deferred_retention_before_clearing(tmp_path, monkeypatch):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    compression_started = threading.Event()
    release_compression = threading.Event()
    compression_finished = threading.Event()
    original_gzip_file = publisher._gzip_file

    def paused_gzip(path: Path):
        compression_started.set()
        assert release_compression.wait(5.0)
        try:
            return original_gzip_file(path)
        finally:
            compression_finished.set()

    monkeypatch.setattr(publisher, "_gzip_file", paused_gzip)
    publisher.event_rotation_bytes = 2_000
    assert (
        publisher.record_event(
            "close.drain.stage",
            ("test",),
            {"hex": os.urandom(1_400).hex()},
            ts=now_ms + 1_000,
        )
        is not None
    )

    recent_older = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    recent_older.write_bytes(os.urandom(1_800))
    os.utime(recent_older, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))
    manifest_size = publisher.manifest_path.stat().st_size
    publisher.max_total_bytes = manifest_size + recent_older.stat().st_size + 600

    fg_inventory_entered = threading.Event()
    release_fg_pass = threading.Event()
    fail_next_inventory = {"armed": False}
    original_inventory = publisher._retention_inventory

    def failing_fg_inventory(**kwargs):
        if fail_next_inventory["armed"]:
            fail_next_inventory["armed"] = False
            fg_inventory_entered.set()
            assert release_fg_pass.wait(5.0)
            raise RuntimeError("simulated transient foreground inventory error")
        return original_inventory(**kwargs)

    monkeypatch.setattr(publisher, "_retention_inventory", failing_fg_inventory)

    fg_thread: threading.Thread | None = None
    try:
        assert (
            publisher.record_event(
                "close.drain.rotate",
                ("test",),
                {"trigger": True},
                ts=now_ms + 120_000,
            )
            is not None
        )
        assert compression_started.wait(2.0)
        assert publisher._retention_cap_recheck_pending is True

        fail_next_inventory["armed"] = True
        fg_thread = threading.Thread(
            target=publisher._prune_retention,
            kwargs={"now_ms": now_ms + 180_000, "force": True},
            daemon=True,
        )
        fg_thread.start()
        assert fg_inventory_entered.wait(2.0)

        with publisher._compression_lock:
            worker = publisher._compression_worker
        assert worker is not None

        release_compression.set()
        assert compression_finished.wait(3.0)
        worker.join(timeout=3.0)
        assert not worker.is_alive()

        release_fg_pass.set()
        fg_thread.join(timeout=3.0)
        assert not fg_thread.is_alive()
    finally:
        release_compression.set()
        release_fg_pass.set()
        if fg_thread is not None:
            fg_thread.join(timeout=2.0)

    with publisher._compression_lock:
        assert publisher._compression_worker is None
        assert publisher._retention_cap_recheck_pending is True
    assert recent_older.exists()

    # Calling close() directly (without flush()) must drain the settled pending recheck within timeout.
    publisher.close(timeout=5.0)

    assert not recent_older.exists()
    assert publisher._retention_cap_recheck_pending is False
    settled_total, _ = publisher._retention_inventory()
    assert settled_total <= publisher.max_total_bytes


def test_monitor_close_drains_deferred_retention_that_becomes_runnable_mid_close(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    compression_started = threading.Event()
    release_compression = threading.Event()
    compression_finished = threading.Event()
    original_gzip_file = publisher._gzip_file

    def paused_gzip(path: Path):
        compression_started.set()
        assert release_compression.wait(5.0)
        try:
            return original_gzip_file(path)
        finally:
            compression_finished.set()

    monkeypatch.setattr(publisher, "_gzip_file", paused_gzip)
    publisher.event_rotation_bytes = 2_000
    assert (
        publisher.record_event(
            "close.mid.stage",
            ("test",),
            {"hex": os.urandom(1_400).hex()},
            ts=now_ms + 1_000,
        )
        is not None
    )

    recent_older = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    recent_older.write_bytes(os.urandom(1_800))
    os.utime(recent_older, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))
    manifest_size = publisher.manifest_path.stat().st_size
    publisher.max_total_bytes = manifest_size + recent_older.stat().st_size + 600

    fg_inventory_entered = threading.Event()
    release_fg_pass = threading.Event()
    fail_next_inventory = {"armed": False}
    original_inventory = publisher._retention_inventory

    def failing_fg_inventory(**kwargs):
        if fail_next_inventory["armed"]:
            fail_next_inventory["armed"] = False
            fg_inventory_entered.set()
            assert release_fg_pass.wait(5.0)
            raise RuntimeError("simulated transient foreground inventory error")
        return original_inventory(**kwargs)

    monkeypatch.setattr(publisher, "_retention_inventory", failing_fg_inventory)

    fg_thread: threading.Thread | None = None
    close_thread: threading.Thread | None = None
    try:
        assert (
            publisher.record_event(
                "close.mid.rotate",
                ("test",),
                {"trigger": True},
                ts=now_ms + 120_000,
            )
            is not None
        )
        assert compression_started.wait(2.0)

        # Hold _retention_lock while compression finishes and retires, then start close()
        # BEFORE the foreground pass releases _retention_lock so deferred retention only
        # becomes runnable mid-close.
        fail_next_inventory["armed"] = True
        fg_thread = threading.Thread(
            target=publisher._prune_retention,
            kwargs={"now_ms": now_ms + 180_000, "force": True},
            daemon=True,
        )
        fg_thread.start()
        assert fg_inventory_entered.wait(2.0)

        with publisher._compression_lock:
            worker = publisher._compression_worker
        assert worker is not None

        release_compression.set()
        assert compression_finished.wait(3.0)
        worker.join(timeout=3.0)
        assert not worker.is_alive()

        close_thread = threading.Thread(
            target=publisher.close,
            kwargs={"timeout": 5.0},
            daemon=True,
        )
        close_thread.start()
        time.sleep(0.05)
        assert close_thread.is_alive()

        release_fg_pass.set()
        fg_thread.join(timeout=3.0)
        assert not fg_thread.is_alive()
        close_thread.join(timeout=5.0)
        assert not close_thread.is_alive()
    finally:
        release_compression.set()
        release_fg_pass.set()
        if fg_thread is not None:
            fg_thread.join(timeout=2.0)
        if close_thread is not None:
            close_thread.join(timeout=2.0)

    assert not recent_older.exists()
    assert publisher._retention_cap_recheck_pending is False
    settled_total, _ = publisher._retention_inventory()
    assert settled_total <= publisher.max_total_bytes


def test_monitor_aborted_background_retention_stops_before_deleting_additional_archives(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    first_archive = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    first_archive.write_bytes(os.urandom(1_800))
    os.utime(first_archive, ((now_ms - 120_000) / 1000.0, (now_ms - 120_000) / 1000.0))

    second_archive = publisher.events_dir / "2026-01-01T00-00-02.ndjson.gz"
    second_archive.write_bytes(os.urandom(1_800))
    os.utime(second_archive, ((now_ms - 60_000) / 1000.0, (now_ms - 60_000) / 1000.0))

    # Cap forces both archives to be candidates for deletion during the deferred recheck.
    publisher.max_total_bytes = publisher.manifest_path.stat().st_size + 500

    unlink_entered = threading.Event()
    release_unlink = threading.Event()
    original_path_unlink = Path.unlink

    def stalled_first_unlink(self_path: Path, missing_ok: bool = False):
        if self_path == first_archive:
            unlink_entered.set()
            assert release_unlink.wait(5.0)
        return original_path_unlink(self_path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stalled_first_unlink)
    try:
        with publisher._compression_lock:
            publisher._retention_cap_recheck_pending = True
            publisher._retention_cap_recheck_now_ms = now_ms
            assert publisher._ensure_compression_worker_locked() is None
            worker = publisher._compression_worker
        assert worker is not None
        assert unlink_entered.wait(2.0)

        t0 = time.monotonic()
        publisher.close(timeout=0.02)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25
        assert publisher._compression_abort.is_set() is True

        release_unlink.set()
        worker.join(timeout=3.0)
        assert not worker.is_alive()
    finally:
        release_unlink.set()

    # The first archive was already inside unlink(), but once abort was signaled the
    # background retention pass must stop and NOT delete the second archive.
    assert not first_archive.exists()
    assert second_archive.exists()


def test_monitor_gzip_skips_source_unlink_after_abort_preserving_replacement_file(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.001,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    publisher.event_rotation_bytes = 200
    now_ms = int(time.time() * 1000)

    replace_done = threading.Event()
    release_after_replace = threading.Event()
    original_replace = monitor_publisher_module.os.replace
    target_holder: dict[str, Path | None] = {"plain": None, "gz": None}

    def gated_replace(src, dst):
        result = original_replace(src, dst)
        dst_path = Path(dst)
        if dst_path.parent == publisher.events_dir and dst_path.name.endswith(".ndjson.gz"):
            target_holder["gz"] = dst_path
            target_holder["plain"] = dst_path.with_suffix("")
            replace_done.set()
            assert release_after_replace.wait(5.0)
        return result

    monkeypatch.setattr(monitor_publisher_module.os, "replace", gated_replace)
    try:
        assert (
            publisher.record_event("post.replace.stage", ("test",), {"blob": "A" * 500}, ts=now_ms)
            is not None
        )
        assert (
            publisher.record_event(
                "post.replace.rotate", ("test",), {"blob": "B" * 500}, ts=now_ms + 60_000
            )
            is not None
        )
        assert replace_done.wait(2.0)

        with publisher._compression_lock:
            worker = publisher._compression_worker
        assert worker is not None

        publisher.close(timeout=0.01)
        assert publisher._compression_abort.is_set() is True

        # Replacement publisher deletes expired siblings and writes fresh data to the same plain name.
        plain_path = target_holder["plain"]
        gz_path = target_holder["gz"]
        assert plain_path is not None and gz_path is not None
        gz_path.unlink()
        plain_path.unlink()
        plain_path.write_text('{"replacement": true}\n', encoding="utf-8")

        release_after_replace.set()
        worker.join(timeout=3.0)
        assert not worker.is_alive()
    finally:
        release_after_replace.set()

    # The aborted worker must NOT unlink the replacement publisher's newly written plain archive.
    assert plain_path.exists()
    assert plain_path.read_text(encoding="utf-8") == '{"replacement": true}\n'


def test_monitor_close_does_not_start_deferred_worker_after_expired_deadline(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    archive = publisher.events_dir / "2026-01-01T00-00-01.ndjson.gz"
    archive.write_bytes(os.urandom(1_800))
    os.utime(archive, (1.0, 1.0))
    publisher.max_total_bytes = publisher.manifest_path.stat().st_size + 500

    with publisher._compression_lock:
        publisher._retention_cap_recheck_pending = True
        publisher._retention_cap_recheck_now_ms = now_ms

    original_write_manifest = publisher._write_manifest

    def slow_manifest(*args, **kwargs):
        time.sleep(0.03)
        return original_write_manifest(*args, **kwargs)

    started_worker = {"called": False}
    original_ensure = publisher._ensure_compression_worker_locked

    def spy_ensure():
        started_worker["called"] = True
        return original_ensure()

    monkeypatch.setattr(publisher, "_write_manifest", slow_manifest)
    monkeypatch.setattr(publisher, "_ensure_compression_worker_locked", spy_ensure)

    publisher.close(timeout=0.01)

    assert started_worker["called"] is False
    assert publisher._compression_abort.is_set() is True
    assert publisher._retention_cap_recheck_pending is False
    assert archive.exists()


def test_monitor_background_retention_inventory_stops_scanning_after_abort(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    # Create several nested subdirectories so an uncancelled inventory would perform many scandirs.
    for idx in range(5):
        sub = publisher.events_dir / f"sub_{idx}"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "item.ndjson.gz").write_bytes(b"X" * 100)

    first_scandir_entered = threading.Event()
    release_first_scandir = threading.Event()
    scandir_calls: list[Path] = []
    original_scandir = monitor_publisher_module.os.scandir

    def gated_scandir(directory):
        scandir_calls.append(Path(directory))
        if len(scandir_calls) == 1:
            first_scandir_entered.set()
            assert release_first_scandir.wait(5.0)
        return original_scandir(directory)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", gated_scandir)
    try:
        with publisher._compression_lock:
            publisher._retention_cap_recheck_pending = True
            publisher._retention_cap_recheck_now_ms = now_ms
            assert publisher._ensure_compression_worker_locked() is None
            worker = publisher._compression_worker
        assert worker is not None
        assert first_scandir_entered.wait(2.0)

        publisher.close(timeout=0.02)
        assert publisher._compression_abort.is_set() is True

        release_first_scandir.set()
        worker.join(timeout=3.0)
        assert not worker.is_alive()
    finally:
        release_first_scandir.set()

    # Only the already-started first scandir ran; no further directories or retries were scanned.
    assert len(scandir_calls) == 1


def test_monitor_retired_compressor_cannot_overwrite_replacement_publisher_archive(
    tmp_path, monkeypatch
):
    publisher1 = _make_publisher(
        tmp_path,
        event_rotation_mib=0.001,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    publisher1.event_rotation_bytes = 200
    fixed_ts = int(time.time() * 1000)

    replace_entered = threading.Event()
    release_old_replace = threading.Event()
    original_replace = monitor_publisher_module.os.replace
    stalled_dst: dict[str, Path | None] = {"gz": None, "plain": None}
    gate_armed = {"value": True}

    def gated_replace(src, dst):
        dst_path = Path(dst)
        if (
            gate_armed["value"]
            and dst_path.parent == publisher1.events_dir
            and dst_path.name.endswith(".ndjson.gz")
        ):
            gate_armed["value"] = False
            stalled_dst["gz"] = dst_path
            stalled_dst["plain"] = dst_path.with_suffix("")
            replace_entered.set()
            assert release_old_replace.wait(5.0)
        return original_replace(src, dst)

    monkeypatch.setattr(monitor_publisher_module.os, "replace", gated_replace)
    try:
        assert (
            publisher1.record_event("old.stage", ("test",), {"blob": "O" * 500}, ts=fixed_ts)
            is not None
        )
        assert (
            publisher1.record_event("old.rotate", ("test",), {"blob": "O" * 500}, ts=fixed_ts + 60_000)
            is not None
        )
        assert replace_entered.wait(2.0)

        with publisher1._compression_lock:
            old_worker = publisher1._compression_worker
        assert old_worker is not None

        publisher1.close(timeout=0.01)
        assert publisher1._compression_abort.is_set() is True

        # Replacement publisher removes expired old plain segment and rotates fresh rows at the
        # exact same timestamp label. Because each rotation gets a unique collision-resistant suffix,
        # releasing the old rename cannot overwrite the replacement archive.
        old_plain = stalled_dst["plain"]
        assert old_plain is not None
        old_plain.unlink()

        publisher2 = _make_publisher(
            tmp_path,
            event_rotation_mib=0.001,
            max_total_bytes=100_000,
            retain_days=7.0,
            compress_rotated_segments=True,
        )
        publisher2.event_rotation_bytes = 200
        assert (
            publisher2.record_event("new.stage", ("test",), {"blob": "N" * 500}, ts=fixed_ts)
            is not None
        )
        assert (
            publisher2.record_event("new.rotate", ("test",), {"blob": "N" * 500}, ts=fixed_ts + 60_000)
            is not None
        )
        assert publisher2.flush(timeout=5.0) is True
        publisher2.close(timeout=5.0)

        new_gz_files = sorted(publisher2.events_dir.glob("*.ndjson.gz"))
        assert len(new_gz_files) >= 1
        assert stalled_dst["gz"] not in new_gz_files
        new_gz_before = {p: p.read_bytes() for p in new_gz_files}

        release_old_replace.set()
        old_worker.join(timeout=3.0)
        assert not old_worker.is_alive()
    finally:
        release_old_replace.set()

    for p, expected_bytes in new_gz_before.items():
        assert p.exists()
        assert p.read_bytes() == expected_bytes


def test_monitor_close_signals_abort_before_join_preventing_queued_dispatch_after_deadline(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.001,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    seg1 = publisher.events_dir / "2026-01-01T00-00-01.aaaaaaaa.ndjson"
    seg2 = publisher.events_dir / "2026-01-01T00-00-02.bbbbbbbb.ndjson"
    seg1.write_text('{"kind":"one"}\n', encoding="utf-8")
    seg2.write_text('{"kind":"two"}\n', encoding="utf-8")

    replace1_entered = threading.Event()
    release_replace1 = threading.Event()
    seg2_dispatched = {"called": False}
    original_replace = monitor_publisher_module.os.replace

    def gated_replace(src, dst):
        dst_path = Path(dst)
        if dst_path == seg1.with_suffix(".ndjson.gz"):
            replace1_entered.set()
            assert release_replace1.wait(5.0)
        elif dst_path == seg2.with_suffix(".ndjson.gz"):
            seg2_dispatched["called"] = True
        return original_replace(src, dst)

    monkeypatch.setattr(monitor_publisher_module.os, "replace", gated_replace)

    original_join = threading.Thread.join

    def join_releases_seg1(self_thread, timeout=None):
        if self_thread is worker_ref and timeout == 0.0:
            release_replace1.set()
            time.sleep(0.03)
        return original_join(self_thread, timeout=timeout)

    worker_ref = None
    try:
        publisher._compress_rotated(seg1)
        assert replace1_entered.wait(2.0)
        publisher._compress_rotated(seg2)
        with publisher._compression_lock:
            worker_ref = publisher._compression_worker
        assert worker_ref is not None

        monkeypatch.setattr(threading.Thread, "join", join_releases_seg1)
        publisher.close(timeout=0.01)
    finally:
        release_replace1.set()

    if worker_ref is not None:
        worker_ref.join(timeout=3.0)
        assert not worker_ref.is_alive()

    assert publisher._compression_abort.is_set() is True
    assert seg2_dispatched["called"] is False
    assert not seg2.with_suffix(".ndjson.gz").exists()


def test_monitor_background_retention_inventory_does_not_retry_scandir_error_after_abort(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    first_scandir_entered = threading.Event()
    release_first_scandir = threading.Event()
    scandir_calls: list[Path] = []
    original_scandir = monitor_publisher_module.os.scandir

    def failing_scandir(directory):
        scandir_calls.append(Path(directory))
        if len(scandir_calls) == 1:
            first_scandir_entered.set()
            assert release_first_scandir.wait(5.0)
            raise OSError("simulated transient scandir error after abort")
        return original_scandir(directory)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", failing_scandir)
    try:
        with publisher._compression_lock:
            publisher._retention_cap_recheck_pending = True
            publisher._retention_cap_recheck_now_ms = now_ms
            assert publisher._ensure_compression_worker_locked() is None
            worker = publisher._compression_worker
        assert worker is not None
        assert first_scandir_entered.wait(2.0)

        publisher.close(timeout=0.02)
        assert publisher._compression_abort.is_set() is True

        release_first_scandir.set()
        worker.join(timeout=3.0)
        assert not worker.is_alive()
    finally:
        release_first_scandir.set()

    assert len(scandir_calls) == 1


def test_monitor_close_deadline_blocks_worker_dispatch_during_manifest_checkpoint(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    seg1 = publisher.events_dir / "2026-06-25T00-00-01.11111111.ndjson"
    seg2 = publisher.events_dir / "2026-06-25T00-00-02.22222222.ndjson"
    seg1.write_text('{"seq":1}\n', encoding="utf-8")
    seg2.write_text('{"seq":2}\n', encoding="utf-8")

    replace1_entered = threading.Event()
    release_replace1 = threading.Event()
    manifest_entered = threading.Event()
    release_manifest = threading.Event()
    seg2_dispatched = {"called": False}

    original_replace = monitor_publisher_module.os.replace
    original_run_task = publisher._run_compression_task
    original_write_manifest = publisher._write_manifest

    def gated_replace(src, dst):
        if Path(dst) == seg1.with_suffix(".ndjson.gz"):
            replace1_entered.set()
            assert release_replace1.wait(5.0)
        return original_replace(src, dst)

    def tracked_run_task(path: Path) -> None:
        if path == seg2:
            seg2_dispatched["called"] = True
        return original_run_task(path)

    def gated_write_manifest(*args, **kwargs):
        manifest_entered.set()
        assert release_manifest.wait(5.0)
        return original_write_manifest(*args, **kwargs)

    monkeypatch.setattr(monitor_publisher_module.os, "replace", gated_replace)
    monkeypatch.setattr(publisher, "_run_compression_task", tracked_run_task)

    worker_ref = None
    close_thread = None
    try:
        publisher._compress_rotated(seg1)
        assert replace1_entered.wait(2.0)
        publisher._compress_rotated(seg2)
        with publisher._compression_lock:
            worker_ref = publisher._compression_worker
        assert worker_ref is not None

        monkeypatch.setattr(publisher, "_write_manifest", gated_write_manifest)
        close_thread = threading.Thread(
            target=lambda: publisher.close(timeout=0.0),
            daemon=True,
        )
        close_thread.start()
        assert manifest_entered.wait(2.0)

        # Release seg1 while close() is still blocked inside _write_manifest().
        release_replace1.set()
        worker_ref.join(timeout=3.0)
        assert not worker_ref.is_alive()

        release_manifest.set()
        close_thread.join(timeout=3.0)
        assert not close_thread.is_alive()
    finally:
        release_replace1.set()
        release_manifest.set()

    assert publisher._compression_abort.is_set() is True
    assert seg2_dispatched["called"] is False
    assert not seg2.with_suffix(".ndjson.gz").exists()


def test_monitor_retention_inventory_closes_scandir_iterator_when_open_races_with_abort(
    tmp_path, monkeypatch
):
    publisher = _make_publisher(
        tmp_path,
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    entries_seen = {"count": 0}
    opened = []
    original_scandir = monitor_publisher_module.os.scandir

    def aborting_scandir(directory):
        iterator = original_scandir(directory)
        opened.append(iterator)
        publisher._compression_abort.set()
        return iterator

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", aborting_scandir)
    try:
        publisher._retention_inventory(
            check_abort=True,
            on_entry=lambda: entries_seen.__setitem__("count", entries_seen["count"] + 1),
        )
        (iterator,) = opened
        assert entries_seen["count"] == 0
        # The root contains the publisher's event directory. Holding the iterator
        # prevents finalization from hiding a missing close on the abort path.
        assert publisher.events_dir.is_dir()
        with pytest.raises(StopIteration):
            next(iterator)
    finally:
        for iterator in opened:
            iterator.close()
        publisher.close(timeout=1.0)


def test_monitor_close_positive_timeout_enforces_deadline_in_active_gzip_and_retention_during_manifest_checkpoint(
    tmp_path, monkeypatch
):
    clock = {"now": 100.0}
    monkeypatch.setattr(monitor_publisher_module.time, "monotonic", lambda: clock["now"])

    # Case 1: active gzip paused in os.utime() while close(timeout=1.0) is blocked in _write_manifest().
    pub1 = _make_publisher(
        tmp_path / "gzip_case",
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    seg = pub1.events_dir / "2026-06-25T00-00-01.11111111.ndjson"
    seg.write_text('{"seq":1}\n', encoding="utf-8")

    utime_entered = threading.Event()
    release_utime = threading.Event()
    manifest1_entered = threading.Event()
    release_manifest1 = threading.Event()
    replace_called = {"count": 0}

    original_utime = monitor_publisher_module.os.utime
    original_replace = monitor_publisher_module.os.replace
    original_write_manifest1 = pub1._write_manifest

    def gated_utime(path, *args, **kwargs):
        if Path(path).name.startswith(".compression-"):
            utime_entered.set()
            assert release_utime.wait(5.0)
        return original_utime(path, *args, **kwargs)

    def tracked_replace(src, dst):
        if Path(dst) == seg.with_suffix(".ndjson.gz"):
            replace_called["count"] += 1
        return original_replace(src, dst)

    def gated_manifest1(*args, **kwargs):
        manifest1_entered.set()
        assert release_manifest1.wait(5.0)
        return original_write_manifest1(*args, **kwargs)

    monkeypatch.setattr(monitor_publisher_module.os, "utime", gated_utime)
    monkeypatch.setattr(monitor_publisher_module.os, "replace", tracked_replace)

    worker1 = None
    try:
        pub1._compress_rotated(seg)
        assert utime_entered.wait(2.0)
        with pub1._compression_lock:
            worker1 = pub1._compression_worker
        assert worker1 is not None

        monkeypatch.setattr(pub1, "_write_manifest", gated_manifest1)
        close1 = threading.Thread(target=lambda: pub1.close(timeout=1.0), daemon=True)
        close1.start()
        assert manifest1_entered.wait(2.0)

        # Advance controlled clock past the recorded close deadline while manifest write stays blocked.
        clock["now"] = 102.0
        release_utime.set()
        worker1.join(timeout=3.0)
        assert not worker1.is_alive()

        release_manifest1.set()
        close1.join(timeout=3.0)
        assert not close1.is_alive()
    finally:
        release_utime.set()
        release_manifest1.set()

    assert pub1._compression_abort.is_set() is True
    assert replace_called["count"] == 0
    assert not seg.with_suffix(".ndjson.gz").exists()
    assert seg.exists()

    # Case 2: active background retention scandir() fails after deadline while close(timeout=1.0) is blocked in _write_manifest().
    monkeypatch.setattr(monitor_publisher_module.os, "utime", original_utime)
    monkeypatch.setattr(monitor_publisher_module.os, "replace", original_replace)
    clock["now"] = 200.0

    pub2 = _make_publisher(
        tmp_path / "retention_case",
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    now_ms = int(time.time() * 1000)

    scandir_entered = threading.Event()
    release_scandir = threading.Event()
    manifest2_entered = threading.Event()
    release_manifest2 = threading.Event()
    scandir_calls: list[Path] = []
    original_scandir = monitor_publisher_module.os.scandir
    original_write_manifest2 = pub2._write_manifest

    def gated_scandir(directory):
        scandir_calls.append(Path(directory))
        if len(scandir_calls) == 1:
            scandir_entered.set()
            assert release_scandir.wait(5.0)
            raise OSError("simulated scandir error after deadline")
        return original_scandir(directory)

    def gated_manifest2(*args, **kwargs):
        manifest2_entered.set()
        assert release_manifest2.wait(5.0)
        return original_write_manifest2(*args, **kwargs)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", gated_scandir)
    worker2 = None
    try:
        with pub2._compression_lock:
            pub2._retention_cap_recheck_pending = True
            pub2._retention_cap_recheck_now_ms = now_ms
            assert pub2._ensure_compression_worker_locked() is None
            worker2 = pub2._compression_worker
        assert worker2 is not None
        assert scandir_entered.wait(2.0)

        monkeypatch.setattr(pub2, "_write_manifest", gated_manifest2)
        close2 = threading.Thread(target=lambda: pub2.close(timeout=1.0), daemon=True)
        close2.start()
        assert manifest2_entered.wait(2.0)

        clock["now"] = 202.0
        release_scandir.set()
        worker2.join(timeout=3.0)
        assert not worker2.is_alive()

        release_manifest2.set()
        close2.join(timeout=3.0)
        assert not close2.is_alive()
    finally:
        release_scandir.set()
        release_manifest2.set()

    assert pub2._compression_abort.is_set() is True
    assert len(scandir_calls) == 1

    # Case 3: active gzip source read returns a chunk after close deadline while manifest write is blocked -> GzipFile.write() is not called and temp file is cleaned up.
    monkeypatch.setattr(monitor_publisher_module.os, "scandir", original_scandir)
    clock["now"] = 300.0
    pub3 = _make_publisher(
        tmp_path / "copy_case",
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    seg3 = pub3.events_dir / "2026-06-25T00-00-03.33333333.ndjson"
    seg3.write_text('{"seq":3}\n', encoding="utf-8")

    read_entered = threading.Event()
    release_read = threading.Event()
    manifest3_entered = threading.Event()
    release_manifest3 = threading.Event()
    gzip_write_calls = {"count": 0}
    original_open = Path.open
    original_gzip_write = monitor_publisher_module.gzip.GzipFile.write
    original_write_manifest3 = pub3._write_manifest

    class _GatedReader:
        def __init__(self, inner):
            self._inner = inner

        def fileno(self):
            return self._inner.fileno()

        def read(self, size=-1):
            read_entered.set()
            assert release_read.wait(5.0)
            return self._inner.read(size)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    def gated_open(self_path: Path, mode="r", *args, **kwargs):
        handle = original_open(self_path, mode, *args, **kwargs)
        if self_path == seg3 and mode == "rb":
            return _GatedReader(handle)
        return handle

    def tracked_gzip_write(self_gz, data):
        gzip_write_calls["count"] += 1
        return original_gzip_write(self_gz, data)

    def gated_manifest3(*args, **kwargs):
        manifest3_entered.set()
        assert release_manifest3.wait(5.0)
        return original_write_manifest3(*args, **kwargs)

    monkeypatch.setattr(Path, "open", gated_open)
    monkeypatch.setattr(
        monitor_publisher_module.gzip.GzipFile, "write", tracked_gzip_write
    )
    worker3 = None
    try:
        pub3._compress_rotated(seg3)
        assert read_entered.wait(2.0)
        with pub3._compression_lock:
            worker3 = pub3._compression_worker
        assert worker3 is not None

        monkeypatch.setattr(pub3, "_write_manifest", gated_manifest3)
        close3 = threading.Thread(target=lambda: pub3.close(timeout=1.0), daemon=True)
        close3.start()
        assert manifest3_entered.wait(2.0)

        clock["now"] = 302.0
        release_read.set()
        worker3.join(timeout=3.0)
        assert not worker3.is_alive()

        release_manifest3.set()
        close3.join(timeout=3.0)
        assert not close3.is_alive()
    finally:
        release_read.set()
        release_manifest3.set()

    assert pub3._compression_abort.is_set() is True
    assert gzip_write_calls["count"] == 0
    assert not seg3.with_suffix(".ndjson.gz").exists()
    assert seg3.exists()
    assert not list(pub3.root.glob(".compression-*.tmp"))

    # Case 4: retention pauses in first entry's stat() while close(timeout=1.0) is blocked in _write_manifest() -> scandir iterator is not advanced again and is explicitly closed.
    monkeypatch.setattr(Path, "open", original_open)
    monkeypatch.setattr(
        monitor_publisher_module.gzip.GzipFile, "write", original_gzip_write
    )
    clock["now"] = 400.0
    pub4 = _make_publisher(
        tmp_path / "iter_case",
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    stat_entered = threading.Event()
    release_stat = threading.Event()
    manifest4_entered = threading.Event()
    release_manifest4 = threading.Event()
    iter_next_calls = {"count": 0}
    iter_closed = {"count": 0}
    original_write_manifest4 = pub4._write_manifest

    class _TrackedEntry:
        def __init__(self, real_entry, should_gate: bool):
            self._real = real_entry
            self._should_gate = should_gate
            self.path = real_entry.path
            self.name = real_entry.name

        def is_dir(self, *args, **kwargs):
            return self._real.is_dir(*args, **kwargs)

        def is_symlink(self):
            return self._real.is_symlink()

        def stat(self, *args, **kwargs):
            if self._should_gate:
                stat_entered.set()
                assert release_stat.wait(5.0)
            return self._real.stat(*args, **kwargs)

    class _TrackedScandir:
        def __init__(self, real_iter):
            self._real = real_iter
            self._iter = iter(real_iter)

        def __enter__(self):
            self._real.__enter__()
            return self

        def __exit__(self, *exc):
            iter_closed["count"] += 1
            return self._real.__exit__(*exc)

        def __iter__(self):
            return self

        def __next__(self):
            iter_next_calls["count"] += 1
            entry = next(self._iter)
            return _TrackedEntry(entry, should_gate=(iter_next_calls["count"] == 1))

    def tracked_scandir(directory):
        return _TrackedScandir(original_scandir(directory))

    def gated_manifest4(*args, **kwargs):
        manifest4_entered.set()
        assert release_manifest4.wait(5.0)
        return original_write_manifest4(*args, **kwargs)

    monkeypatch.setattr(monitor_publisher_module.os, "scandir", tracked_scandir)
    worker4 = None
    try:
        with pub4._compression_lock:
            pub4._retention_cap_recheck_pending = True
            pub4._retention_cap_recheck_now_ms = now_ms
            assert pub4._ensure_compression_worker_locked() is None
            worker4 = pub4._compression_worker
        assert worker4 is not None
        assert stat_entered.wait(2.0)

        monkeypatch.setattr(pub4, "_write_manifest", gated_manifest4)
        close4 = threading.Thread(target=lambda: pub4.close(timeout=1.0), daemon=True)
        close4.start()
        assert manifest4_entered.wait(2.0)

        clock["now"] = 402.0
        release_stat.set()
        worker4.join(timeout=3.0)
        assert not worker4.is_alive()

        release_manifest4.set()
        close4.join(timeout=3.0)
        assert not close4.is_alive()
    finally:
        release_stat.set()
        release_manifest4.set()

    assert pub4._compression_abort.is_set() is True
    assert iter_next_calls["count"] == 1
    assert iter_closed["count"] == 1

    # Case 5: gated source open("rb") returns after deadline while manifest write is blocked -> temp file is never opened.
    monkeypatch.setattr(monitor_publisher_module.os, "scandir", original_scandir)
    clock["now"] = 500.0
    pub5 = _make_publisher(
        tmp_path / "open_case",
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    seg5 = pub5.events_dir / "2026-06-25T00-00-05.55555555.ndjson"
    seg5.write_text('{"seq":5}\n', encoding="utf-8")

    open5_entered = threading.Event()
    release_open5 = threading.Event()
    manifest5_entered = threading.Event()
    release_manifest5 = threading.Event()
    temp_open_calls = {"count": 0}
    original_write_manifest5 = pub5._write_manifest

    def gated_open5(self_path: Path, mode="r", *args, **kwargs):
        if self_path == seg5 and mode == "rb":
            open5_entered.set()
            assert release_open5.wait(5.0)
        elif self_path.name.startswith(".compression-") and mode == "xb":
            temp_open_calls["count"] += 1
        return original_open(self_path, mode, *args, **kwargs)

    def gated_manifest5(*args, **kwargs):
        manifest5_entered.set()
        assert release_manifest5.wait(5.0)
        return original_write_manifest5(*args, **kwargs)

    monkeypatch.setattr(Path, "open", gated_open5)
    worker5 = None
    try:
        pub5._compress_rotated(seg5)
        assert open5_entered.wait(2.0)
        with pub5._compression_lock:
            worker5 = pub5._compression_worker
        assert worker5 is not None

        monkeypatch.setattr(pub5, "_write_manifest", gated_manifest5)
        close5 = threading.Thread(target=lambda: pub5.close(timeout=1.0), daemon=True)
        close5.start()
        assert manifest5_entered.wait(2.0)

        clock["now"] = 502.0
        release_open5.set()
        worker5.join(timeout=3.0)
        assert not worker5.is_alive()

        release_manifest5.set()
        close5.join(timeout=3.0)
        assert not close5.is_alive()
    finally:
        release_open5.set()
        release_manifest5.set()

    assert pub5._compression_abort.is_set() is True
    assert temp_open_calls["count"] == 0
    assert not list(pub5.root.glob(".compression-*.tmp"))
    assert seg5.exists()

    # Case 6: retention plain archive exists() returns False after deadline while manifest write is blocked -> gzip sibling lookup is skipped.
    monkeypatch.setattr(Path, "open", original_open)
    clock["now"] = 600.0
    pub6 = _make_publisher(
        tmp_path / "sibling_lookup_case",
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    plain6 = pub6.events_dir / "2026-06-25T00-00-06.66666666.ndjson"
    gz6 = plain6.with_suffix(".ndjson.gz")
    plain6.write_text('{"seq":6}\n', encoding="utf-8")

    plain6_exists_entered = threading.Event()
    release_plain6_exists = threading.Event()
    manifest6_entered = threading.Event()
    release_manifest6 = threading.Event()
    gz6_exists_calls = {"count": 0}
    original_exists = Path.exists
    original_write_manifest6 = pub6._write_manifest

    def gated_exists6(self_path: Path):
        if self_path == plain6:
            plain6_exists_entered.set()
            assert release_plain6_exists.wait(5.0)
            return False
        if self_path == gz6:
            gz6_exists_calls["count"] += 1
        return original_exists(self_path)

    def gated_manifest6(*args, **kwargs):
        manifest6_entered.set()
        assert release_manifest6.wait(5.0)
        return original_write_manifest6(*args, **kwargs)

    monkeypatch.setattr(Path, "exists", gated_exists6)
    worker6 = None
    try:
        with pub6._compression_lock:
            pub6._retention_cap_recheck_pending = True
            pub6._retention_cap_recheck_now_ms = now_ms
            assert pub6._ensure_compression_worker_locked() is None
            worker6 = pub6._compression_worker
        assert worker6 is not None
        assert plain6_exists_entered.wait(2.0)

        monkeypatch.setattr(pub6, "_write_manifest", gated_manifest6)
        close6 = threading.Thread(target=lambda: pub6.close(timeout=1.0), daemon=True)
        close6.start()
        assert manifest6_entered.wait(2.0)

        clock["now"] = 602.0
        release_plain6_exists.set()
        worker6.join(timeout=3.0)
        assert not worker6.is_alive()

        release_manifest6.set()
        close6.join(timeout=3.0)
        assert not close6.is_alive()
    finally:
        release_plain6_exists.set()
        release_manifest6.set()

    assert pub6._compression_abort.is_set() is True
    assert gz6_exists_calls["count"] == 0

    # Case 7: os.replace succeeds after deadline while manifest write is blocked -> plain source is preserved and temp path is not unlinked again.
    monkeypatch.setattr(Path, "exists", original_exists)
    clock["now"] = 700.0
    pub7 = _make_publisher(
        tmp_path / "post_replace_case",
        event_rotation_mib=0.004,
        max_total_bytes=100_000,
        retain_days=7.0,
        compress_rotated_segments=True,
    )
    seg7 = pub7.events_dir / "2026-06-25T00-00-07.77777777.ndjson"
    gz7 = seg7.with_suffix(".ndjson.gz")
    seg7.write_text('{"seq":7}\n', encoding="utf-8")

    replace7_entered = threading.Event()
    release_replace7 = threading.Event()
    manifest7_entered = threading.Event()
    release_manifest7 = threading.Event()
    temp_unlink_calls = {"count": 0}
    original_unlink = Path.unlink
    original_write_manifest7 = pub7._write_manifest

    def gated_replace7(src, dst):
        if Path(dst) == gz7:
            replace7_entered.set()
            assert release_replace7.wait(5.0)
        return original_replace(src, dst)

    def tracked_unlink7(self_path: Path, *args, **kwargs):
        if self_path.name.startswith(".compression-"):
            temp_unlink_calls["count"] += 1
        return original_unlink(self_path, *args, **kwargs)

    def gated_manifest7(*args, **kwargs):
        manifest7_entered.set()
        assert release_manifest7.wait(5.0)
        return original_write_manifest7(*args, **kwargs)

    monkeypatch.setattr(monitor_publisher_module.os, "replace", gated_replace7)
    monkeypatch.setattr(Path, "unlink", tracked_unlink7)
    worker7 = None
    try:
        pub7._compress_rotated(seg7)
        assert replace7_entered.wait(2.0)
        with pub7._compression_lock:
            worker7 = pub7._compression_worker
        assert worker7 is not None

        monkeypatch.setattr(pub7, "_write_manifest", gated_manifest7)
        close7 = threading.Thread(target=lambda: pub7.close(timeout=1.0), daemon=True)
        close7.start()
        assert manifest7_entered.wait(2.0)

        clock["now"] = 702.0
        release_replace7.set()
        worker7.join(timeout=3.0)
        assert not worker7.is_alive()

        release_manifest7.set()
        close7.join(timeout=3.0)
        assert not close7.is_alive()
    finally:
        release_replace7.set()
        release_manifest7.set()

    assert pub7._compression_abort.is_set() is True
    assert gz7.exists()
    assert seg7.exists()
    assert temp_unlink_calls["count"] == 0
