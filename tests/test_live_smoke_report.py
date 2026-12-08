from __future__ import annotations

from types import SimpleNamespace

import gzip
import json
import os
from collections import Counter
from pathlib import Path

import pytest

from live.event_bus import (
    EventTypes,
    LIVE_EVENT_BUDGET_METADATA_KEY,
    LIVE_EVENT_MAX_LIST_ITEMS,
    LiveEvent,
)
import live.event_file_rows as event_file_rows_module
import live.smoke_report as smoke_report_module
from live.smoke_report import (
    available_live_smoke_report_sections,
    build_live_smoke_report,
    default_logs_root_for_monitor,
    project_live_smoke_report_sections,
    summarize_live_smoke_report,
    summarize_live_smoke_report_brief,
)
from tools import live_smoke_report


def _monitor_row(
    *,
    event_type: str,
    seq: int,
    ts: int,
    exchange: str = "binance",
    user: str = "binance_01",
    status: str = "succeeded",
    level: str = "info",
    reason_code: str = "test",
    symbol: str | None = None,
    pside: str | None = None,
    side: str | None = None,
    ids: dict | None = None,
    data: dict | None = None,
    message: str | None = None,
) -> dict:
    live_event = {
        "schema_version": 1,
        "event_id": f"evt_{seq}",
        "event_type": event_type,
        "level": level,
        "source": "live",
        "component": "test",
        "exchange": exchange,
        "user": user,
        "symbol": symbol,
        "pside": pside,
        "side": side,
        "status": status,
        "reason_code": reason_code,
        "data": dict(data or {"seq": seq}),
        "ids": dict(ids or {}),
    }
    if message is not None:
        live_event["message"] = message
    return {
        "exchange": exchange,
        "user": user,
        "kind": event_type,
        "tags": ["test"],
        "payload": {"_live_event": live_event},
        "seq": seq,
        "ts": ts,
    }


def _write_ndjson(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _set_mtime(path, seconds: int):
    os.utime(path, (seconds, seconds))


def _write_minimal_monitor_event(monitor_root):
    _write_ndjson(
        monitor_root / "binance" / "binance_01" / "events" / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )


def test_live_smoke_report_ignores_canonical_budget_metadata(tmp_path):
    event = LiveEvent(
        EventTypes.CYCLE_COMPLETED,
        data={
            "elapsed_ms": 10,
            "samples": list(range(LIVE_EVENT_MAX_LIST_ITEMS + 1)),
        },
    )
    event_type, tags, payload = event.to_monitor_event()
    events_dir = tmp_path / "monitor" / "test_exchange" / "test_user" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            {
                "exchange": "test_exchange",
                "user": "test_user",
                "kind": event_type,
                "tags": list(tags),
                "payload": payload,
                "seq": 1,
                "ts": 1000,
            }
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["monitor"]["live_events"] == 1
    assert LIVE_EVENT_BUDGET_METADATA_KEY not in json.dumps(report, sort_keys=True)


def test_live_smoke_report_scans_monitor_segments_once(tmp_path, monkeypatch):
    events_path = (
        tmp_path / "monitor" / "binance" / "binance_01" / "events" / "current.ndjson"
    )
    rotated_path = (
        tmp_path
        / "monitor"
        / "binance"
        / "binance_01"
        / "events"
        / "20260629.ndjson.gz"
    )
    _write_ndjson(
        events_path,
        [
            _monitor_row(
                event_type="remote_call.succeeded",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            ),
            _monitor_row(
                event_type="cycle.completed",
                seq=2,
                ts=2000,
                ids={"cycle_id": "cy_1"},
            ),
        ],
    )
    rotated_path.write_bytes(b"")
    opened = []
    original_open_text = event_file_rows_module._open_text

    def spy_open_text(path):
        opened.append(path)
        return original_open_text(path)

    monkeypatch.setattr(event_file_rows_module, "_open_text", spy_open_text)

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        since_ms=1500,
    )

    assert report["ok"] is True
    assert opened == [events_path]
    assert report["monitor"]["live_events"] == 2
    assert report["monitor"]["file_discovery"] == {
        "bot_path_pruning_applied": False,
        "candidate_files": 2,
        "event_segments": 2,
        "opaque_bot_id_full_scan": False,
        "rotated_skipped": 1,
        "scope_pruned": 0,
    }
    assert report["event_window"]["events_considered"] == 1


def test_live_smoke_report_scan_cost_tracks_plain_full_and_seek_tail_reads(tmp_path):
    path = tmp_path / "monitor" / "binance" / "binance_01" / "events" / "current.ndjson"
    _write_ndjson(
        path,
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                data={"payload": "x" * 70_000},
            ),
            _monitor_row(
                event_type="cycle.completed",
                seq=2,
                ts=2000,
                data={"payload": "x" * 130_000},
            ),
            _monitor_row(event_type="cycle.completed", seq=3, ts=3000),
        ],
    )
    expected_bytes = path.stat().st_size

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    scan_cost = report["monitor"]["scan_cost"]

    assert scan_cost["elapsed_ms"] >= 0
    assert scan_cost["physical_bytes_read"] == expected_bytes
    assert scan_cost["physical_bytes_known"] is True
    assert scan_cost["decoded_bytes_read"] == expected_bytes
    assert scan_cost["decoded_bytes_known"] is True
    assert scan_cost["files_read"] == 1
    assert scan_cost["records_read"] == 3
    assert scan_cost["read_methods"] == {"full_scan": 1}
    assert summarize_live_smoke_report(report)["monitor"]["scan_cost"] == scan_cost
    assert (
        summarize_live_smoke_report_brief(report)["monitor"]["scan_cost"] == scan_cost
    )

    tail_report = build_live_smoke_report(
        tmp_path / "monitor", logs_root=None, event_tail_lines=1
    )
    tail_scan_cost = tail_report["monitor"]["scan_cost"]

    assert tail_scan_cost["physical_bytes_read"] < expected_bytes
    assert tail_scan_cost["physical_bytes_known"] is True
    assert tail_scan_cost["decoded_bytes_read"] == tail_scan_cost["physical_bytes_read"]
    assert tail_scan_cost["decoded_bytes_known"] is True
    assert tail_scan_cost["files_read"] == 1
    assert tail_scan_cost["records_read"] == 1
    assert tail_scan_cost["read_methods"] == {"seek_tail": 1}


def test_live_smoke_report_scan_cost_distinguishes_gzip_physical_and_decoded_bytes(
    tmp_path,
):
    path = (
        tmp_path
        / "monitor"
        / "binance"
        / "binance_01"
        / "events"
        / "2026-07-19T00-00-00.ndjson.gz"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in (
            _monitor_row(event_type="cycle.completed", seq=1, ts=1000),
            _monitor_row(event_type="cycle.completed", seq=2, ts=2000),
        ):
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    with gzip.open(path, "rb") as stream:
        expected_decoded_bytes = len(stream.read())

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        event_tail_lines=1,
    )
    scan_cost = report["monitor"]["scan_cost"]

    assert scan_cost["physical_bytes_read"] == path.stat().st_size
    assert scan_cost["physical_bytes_known"] is True
    assert scan_cost["decoded_bytes_read"] == expected_decoded_bytes
    assert scan_cost["decoded_bytes_known"] is True
    assert scan_cost["files_read"] == 1
    assert scan_cost["records_read"] == 1
    assert scan_cost["read_methods"] == {"sequential_gzip_tail": 1}


def test_live_smoke_report_scan_cost_marks_unmeasurable_and_failed_reads_unknown(
    tmp_path, monkeypatch
):
    path = tmp_path / "monitor" / "binance" / "binance_01" / "events" / "current.ndjson"
    row = _monitor_row(event_type="cycle.completed", seq=1, ts=1000)
    _write_ndjson(path, [row])

    class UnmeasurableRows:
        def __enter__(self):
            return (
                iter([(1, json.dumps(row, sort_keys=True) + "\n")]),
                event_file_rows_module.EventRowWindow(),
            )

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        smoke_report_module,
        "event_file_rows",
        lambda *args, **kwargs: UnmeasurableRows(),
    )
    unmeasurable = build_live_smoke_report(tmp_path / "monitor", logs_root=None)[
        "monitor"
    ]["scan_cost"]

    assert unmeasurable["physical_bytes_read"] is None
    assert unmeasurable["physical_bytes_known"] is False
    assert unmeasurable["decoded_bytes_read"] is None
    assert unmeasurable["decoded_bytes_known"] is False
    assert unmeasurable["files_read"] == 1
    assert unmeasurable["records_read"] == 1
    assert unmeasurable["read_methods"] == {"full_scan": 1}

    class FailingRows:
        def __enter__(self):
            raise OSError(13, "Permission denied")

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        smoke_report_module,
        "event_file_rows",
        lambda *args, **kwargs: FailingRows(),
    )
    failed = build_live_smoke_report(tmp_path / "monitor", logs_root=None)["monitor"]

    assert failed["issues"][0]["code"] == "read_failed"
    assert failed["scan_cost"]["elapsed_ms"] >= 0
    assert {
        key: value for key, value in failed["scan_cost"].items() if key != "elapsed_ms"
    } == {
        "physical_bytes_read": None,
        "physical_bytes_known": False,
        "decoded_bytes_read": None,
        "decoded_bytes_known": False,
        "files_read": 0,
        "records_read": 0,
        "read_methods": {},
    }


def test_live_smoke_report_log_scan_cost_tracks_full_plain_and_gzip_reads(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    plain_path = logs_dir / "plain.log"
    plain_text = "first line\n\nlast plain line\n"
    plain_path.write_text(plain_text, encoding="utf-8")
    gzip_path = logs_dir / "archive.log.gz"
    gzip_text = "older gzip line\nlast gzip line\n"
    with gzip.open(gzip_path, "wt", encoding="utf-8") as stream:
        stream.write(gzip_text)

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        log_tail_lines=2,
    )
    scan_cost = report["logs"]["scan_cost"]

    assert scan_cost["elapsed_ms"] >= 0
    assert scan_cost["physical_bytes_read"] == (
        plain_path.stat().st_size + gzip_path.stat().st_size
    )
    assert scan_cost["physical_bytes_known"] is True
    assert scan_cost["decoded_bytes_read"] == len(plain_text.encode()) + len(
        gzip_text.encode()
    )
    assert scan_cost["decoded_bytes_known"] is True
    assert scan_cost["files_read"] == 2
    assert scan_cost["records_read"] == 4
    assert scan_cost["read_methods"] == {"full_scan": 2}
    assert summarize_live_smoke_report(report)["logs"]["scan_cost"] == scan_cost
    assert summarize_live_smoke_report_brief(report)["logs"]["scan_cost"] == scan_cost


def test_live_smoke_report_log_scan_cost_marks_unmeasurable_and_failed_reads_unknown(
    tmp_path, monkeypatch
):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "bot.log").write_text("first\n\nlast\n", encoding="utf-8")

    class UnmeasurableRows:
        def __enter__(self):
            return (
                iter([(4, "first\n"), (5, "\n"), (6, "last\n")]),
                event_file_rows_module.EventRowWindow(),
            )

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        smoke_report_module,
        "event_file_rows",
        lambda *args, **kwargs: UnmeasurableRows(),
    )
    unmeasurable = build_live_smoke_report(
        tmp_path / "monitor", logs_root=logs_dir, log_tail_lines=2
    )["logs"]["scan_cost"]

    assert unmeasurable["elapsed_ms"] >= 0
    assert unmeasurable["physical_bytes_read"] is None
    assert unmeasurable["physical_bytes_known"] is False
    assert unmeasurable["decoded_bytes_read"] is None
    assert unmeasurable["decoded_bytes_known"] is False
    assert unmeasurable["files_read"] == 1
    assert unmeasurable["records_read"] == 2
    assert unmeasurable["read_methods"] == {"full_scan": 1}

    class FailingRows:
        def __enter__(self):
            raise OSError(13, "Permission denied")

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        smoke_report_module,
        "event_file_rows",
        lambda *args, **kwargs: FailingRows(),
    )
    failed = build_live_smoke_report(
        tmp_path / "monitor", logs_root=logs_dir, log_tail_lines=2
    )["logs"]["scan_cost"]

    assert failed["elapsed_ms"] >= 0
    assert {key: value for key, value in failed.items() if key != "elapsed_ms"} == {
        "physical_bytes_read": None,
        "physical_bytes_known": False,
        "decoded_bytes_read": None,
        "decoded_bytes_known": False,
        "files_read": 0,
        "records_read": 0,
        "read_methods": {},
    }


def test_live_smoke_report_log_scan_cost_is_zero_known_without_logs_root(tmp_path):
    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    scan_cost = report["logs"]["scan_cost"]

    assert scan_cost == {
        "elapsed_ms": 0.0,
        "physical_bytes_read": 0,
        "physical_bytes_known": True,
        "decoded_bytes_read": 0,
        "decoded_bytes_known": True,
        "files_read": 0,
        "records_read": 0,
        "read_methods": {},
    }
    assert summarize_live_smoke_report(report)["logs"]["scan_cost"] == scan_cost
    assert summarize_live_smoke_report_brief(report)["logs"]["scan_cost"] == scan_cost


def test_live_smoke_report_event_tail_lines_bounds_monitor_scan(tmp_path):
    events_path = (
        tmp_path / "monitor" / "binance" / "binance_01" / "events" / "current.ndjson"
    )
    _write_ndjson(
        events_path,
        [
            _monitor_row(
                event_type="bot.stopped",
                seq=1,
                ts=1000,
                status="failed",
                level="critical",
                reason_code="old_failure_outside_tail",
            ),
            _monitor_row(
                event_type="remote_call.succeeded",
                seq=2,
                ts=2000,
                ids={"cycle_id": "cy_old"},
            ),
            _monitor_row(
                event_type="cycle.completed",
                seq=3,
                ts=3000,
                ids={"cycle_id": "cy_old"},
            ),
            _monitor_row(
                event_type="remote_call.succeeded",
                seq=4,
                ts=4000,
                ids={"cycle_id": "cy_fresh"},
            ),
            _monitor_row(
                event_type="cycle.completed",
                seq=5,
                ts=5000,
                ids={"cycle_id": "cy_fresh"},
            ),
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        since_ms=3500,
        event_tail_lines=2,
    )

    assert report["ok"] is True
    assert report["monitor"]["records_total"] == 2
    assert report["monitor"]["live_events"] == 2
    assert report["hard_problem_event_count"] == 0
    assert report["event_window"] == {
        "enabled": True,
        "since_ms": 3500,
        "until_ms": None,
        "events_considered": 2,
        "events_skipped_before": 0,
        "events_skipped_after": 0,
        "invalid_window_ts": 0,
        "event_tail_lines": 2,
        "event_tail_limited_files": 1,
        "event_tail_skipped_lines": 3,
        "event_tail_skipped_lines_exact": True,
        "event_tail_skipped_bytes": 0,
        "event_tail_line_numbers_exact": True,
        "event_tail_methods": {"seek_tail": 1},
    }
    assert report["bots"][0]["events"] == 2


def test_live_smoke_report_max_event_files_per_bot_is_fair(tmp_path):
    binance_events = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    okx_events = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    files = [
        (
            binance_events / "current.ndjson",
            10,
            "binance",
            "binance_01",
            "binance_current",
        ),
        (
            binance_events / "new.ndjson",
            11,
            "binance",
            "binance_01",
            "binance_new",
        ),
        (
            binance_events / "old.ndjson",
            12,
            "binance",
            "binance_01",
            "binance_old",
        ),
        (okx_events / "current.ndjson", 20, "okx", "okx_01", "okx_current"),
        (okx_events / "new.ndjson", 21, "okx", "okx_01", "okx_new"),
        (okx_events / "old.ndjson", 22, "okx", "okx_01", "okx_old"),
    ]
    for path, seq, exchange, user, cycle_id in files:
        _write_ndjson(
            path,
            [
                _monitor_row(
                    event_type="cycle.completed",
                    seq=seq,
                    ts=seq * 100,
                    exchange=exchange,
                    user=user,
                    ids={"cycle_id": cycle_id},
                )
            ],
        )
    for path in (binance_events / "old.ndjson", okx_events / "old.ndjson"):
        _set_mtime(path, 100)
    for path in (binance_events / "new.ndjson", okx_events / "new.ndjson"):
        _set_mtime(path, 200)
    for path in (binance_events / "current.ndjson", okx_events / "current.ndjson"):
        _set_mtime(path, 50)

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        max_event_files_per_bot=2,
    )

    assert report["ok"] is True
    assert report["monitor"]["files_scanned"] == 4
    assert report["monitor"]["live_events"] == 4
    assert report["event_window"] == {
        "enabled": False,
        "since_ms": None,
        "until_ms": None,
        "events_considered": 4,
        "events_skipped_before": 0,
        "events_skipped_after": 0,
        "invalid_window_ts": 0,
        "max_event_files_per_bot": 2,
        "event_file_limit_scope": "per_bot",
        "event_file_limit_groups": 2,
        "event_files_before_limit": 6,
        "event_files_skipped_by_limit": 2,
        "event_file_limit_order": "current_then_recent_mtime",
    }
    cycle_ids = {item["cycle_id"] for item in report["monitor"]["cycle_ids_sample"]}
    assert cycle_ids == {
        "binance_current",
        "binance_new",
        "okx_current",
        "okx_new",
    }
    assert {bot["bot"]: bot["events"] for bot in report["bots"]} == {
        "binance/binance_01": 2,
        "okx/okx_01": 2,
    }

    brief = summarize_live_smoke_report_brief(report)
    assert brief["event_window"]["max_event_files_per_bot"] == 2
    assert brief["event_window"]["event_file_limit_scope"] == "per_bot"
    assert brief["event_window"]["event_files_skipped_by_limit"] == 2


def test_live_smoke_report_selects_only_segments_overlapping_exact_window(
    tmp_path, monkeypatch
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    rows = [
        ("1970-01-01T00-00-01.ndjson", 1500, "before"),
        ("1970-01-01T00-00-02.ndjson", 2600, "inside_one"),
        ("1970-01-01T00-00-03.abcdef12.ndjson.gz", 3400, "inside_two"),
        ("1970-01-01T00-00-04.ndjson", 4500, "after"),
        ("current.ndjson", 5000, "current"),
    ]
    for name, ts, cycle_id in rows:
        _write_ndjson(
            events_dir / name.removesuffix(".gz"),
            [
                _monitor_row(
                    event_type="cycle.completed",
                    seq=ts,
                    ts=ts,
                    ids={"cycle_id": cycle_id},
                )
            ],
        )
        if name.endswith(".gz"):
            source = events_dir / name.removesuffix(".gz")
            with source.open("rb") as src, gzip.open(events_dir / name, "wb") as dst:
                dst.write(src.read())
            source.unlink()

    opened = []
    original_open_text = event_file_rows_module._open_text

    def spy_open_text(path):
        opened.append(path.name)
        return original_open_text(path)

    monkeypatch.setattr(event_file_rows_module, "_open_text", spy_open_text)

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        since_ms=2500,
        until_ms=3500,
        select_event_segments_for_window=True,
        max_window_event_files_per_bot=64,
        max_window_event_files_total=128,
        max_window_event_bytes_total=128 * 1024 * 1024,
    )

    assert report["ok"] is True
    assert opened == [
        "1970-01-01T00-00-02.ndjson",
        "1970-01-01T00-00-03.abcdef12.ndjson.gz",
    ]
    assert report["monitor"]["files_scanned"] == 2
    assert report["event_window"]["events_considered"] == 2
    assert report["event_window"]["segment_selection"] == {
        "enabled": True,
        "complete": True,
        "strategy": "rotation_end_overlap_with_predecessor",
        "rotation_end_granularity_ms": 1000,
        "groups": 1,
        "files_before_selection": 5,
        "candidate_files_selected": 2,
        "candidate_scan_bytes": (
            (events_dir / "1970-01-01T00-00-02.ndjson").stat().st_size
            + len(
                gzip.decompress(
                    (events_dir / "1970-01-01T00-00-03.abcdef12.ndjson.gz").read_bytes()
                )
            )
        ),
        "files_selected": 2,
        "files_skipped": 3,
        "max_files_per_bot": 64,
        "max_total_files": 128,
        "max_total_bytes": 128 * 1024 * 1024,
        "limit_exceeded_max_files": 0,
        "issue_counts": {},
    }


def test_live_smoke_report_window_segment_selection_accepts_manifest_proven_current_only(
    tmp_path, monkeypatch
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    current_path = events_dir / "current.ndjson"
    _write_ndjson(
        current_path,
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=3_000,
                ids={"cycle_id": "current"},
            )
        ],
    )
    (events_dir.parent / "manifest.json").write_text(
        json.dumps({"current_segment_started_ms": 2_000}), encoding="utf-8"
    )
    opened = []
    original_open_text = event_file_rows_module._open_text

    def spy_open_text(path):
        opened.append(path.name)
        return original_open_text(path)

    monkeypatch.setattr(event_file_rows_module, "_open_text", spy_open_text)

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        since_ms=2_500,
        until_ms=3_500,
        select_event_segments_for_window=True,
        max_window_event_files_per_bot=8,
        max_window_event_files_total=128,
        max_window_event_bytes_total=128 * 1024 * 1024,
    )

    assert report["ok"] is True
    assert opened == ["current.ndjson"]
    selection = report["event_window"]["segment_selection"]
    assert selection["complete"] is True
    assert selection["files_selected"] == 1
    assert selection["issue_counts"] == {}


@pytest.mark.parametrize(
    ("rotated_names", "since_ms", "until_ms", "max_files", "issue_code"),
    [
        (
            ["legacy.ndjson", "1970-01-01T00-00-02.ndjson"],
            2500,
            3500,
            64,
            "event_segment_name_unparseable",
        ),
        (
            ["1970-01-01T00-00-03.ndjson"],
            2500,
            3500,
            64,
            "event_window_start_coverage_unavailable",
        ),
        (
            [],
            2500,
            3500,
            64,
            "event_window_start_coverage_unavailable",
        ),
        (
            [
                "1970-01-01T00-00-01.ndjson",
                "1970-01-01T00-00-02.ndjson",
                "1970-01-01T00-00-03.ndjson",
                "1970-01-01T00-00-04.ndjson",
            ],
            2500,
            4500,
            2,
            "event_window_segment_limit_exceeded",
        ),
    ],
)
def test_live_smoke_report_window_segment_selection_fails_closed(
    tmp_path, rotated_names, since_ms, until_ms, max_files, issue_code
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    for index, name in enumerate([*rotated_names, "current.ndjson"], start=1):
        _write_ndjson(
            events_dir / name,
            [
                _monitor_row(
                    event_type="cycle.completed",
                    seq=index,
                    ts=index * 1000,
                    ids={"cycle_id": f"cy_{index}"},
                )
            ],
        )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        since_ms=since_ms,
        until_ms=until_ms,
        select_event_segments_for_window=True,
        max_window_event_files_per_bot=max_files,
        max_window_event_files_total=128,
        max_window_event_bytes_total=128 * 1024 * 1024,
    )

    assert report["ok"] is False
    assert report["hard_failures"] >= 1
    assert report["event_window"]["segment_selection"]["complete"] is False
    assert report["event_window"]["segment_selection"]["issue_counts"][issue_code]
    assert any(issue["code"] == issue_code for issue in report["monitor"]["issues"])


@pytest.mark.parametrize(
    ("max_total_files", "max_total_bytes", "issue_code"),
    [
        (1, 128 * 1024 * 1024, "event_window_total_file_limit_exceeded"),
        (128, 1, "event_window_total_byte_limit_exceeded"),
    ],
)
def test_live_smoke_report_window_segment_global_limits_fail_before_content_scan(
    tmp_path, monkeypatch, max_total_files, max_total_bytes, issue_code
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    for index, name in enumerate(
        [
            "1970-01-01T00-00-01.ndjson",
            "1970-01-01T00-00-02.ndjson",
            "1970-01-01T00-00-03.ndjson",
            "current.ndjson",
        ],
        start=1,
    ):
        _write_ndjson(
            events_dir / name,
            [
                _monitor_row(
                    event_type="cycle.completed",
                    seq=index,
                    ts=index * 1000,
                    ids={"cycle_id": f"cy_{index}"},
                )
            ],
        )
    opened = []
    monkeypatch.setattr(
        event_file_rows_module,
        "_open_text",
        lambda path: opened.append(path) or path.open("rt", encoding="utf-8"),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        since_ms=2500,
        until_ms=3500,
        select_event_segments_for_window=True,
        max_window_event_files_per_bot=8,
        max_window_event_files_total=max_total_files,
        max_window_event_bytes_total=max_total_bytes,
    )

    assert report["ok"] is False
    assert opened == []
    selection = report["event_window"]["segment_selection"]
    assert selection["complete"] is False
    assert selection["files_selected"] == 0
    assert selection["issue_counts"][issue_code] == 1


def test_live_smoke_report_window_segment_rejects_unreadable_gzip_size(
    tmp_path, monkeypatch
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "1970-01-01T00-00-01.ndjson",
        [_monitor_row(event_type="cycle.completed", seq=1, ts=1000)],
    )
    bad_gzip = events_dir / "1970-01-01T00-00-03.ndjson.gz"
    bad_gzip.write_bytes(b"bad")
    _write_ndjson(
        events_dir / "current.ndjson",
        [_monitor_row(event_type="cycle.completed", seq=2, ts=4000)],
    )
    opened = []
    monkeypatch.setattr(
        event_file_rows_module,
        "_open_text",
        lambda path: opened.append(path) or path.open("rt", encoding="utf-8"),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        since_ms=2500,
        until_ms=3500,
        select_event_segments_for_window=True,
        max_window_event_files_per_bot=8,
        max_window_event_files_total=128,
        max_window_event_bytes_total=128 * 1024 * 1024,
    )

    assert report["ok"] is False
    assert opened == []
    selection = report["event_window"]["segment_selection"]
    assert selection["files_selected"] == 0
    assert selection["issue_counts"] == {"event_window_segment_size_failed": 1}


def test_live_smoke_report_summarizes_monitor_events_and_log_attention(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            ),
            _monitor_row(
                event_type="remote_call.failed",
                seq=2,
                ts=1100,
                status="failed",
                level="warning",
                reason_code="request_timeout",
                symbol="BTC/USDT:USDT",
                ids={"remote_call_id": "rc_1"},
                data={
                    "surface": "balance",
                    "error_type": "RequestTimeout",
                    "elapsed_ms": 12345,
                    "error": (
                        "binance GET https://example.test/account" "?api_key=AKIA123"
                    ),
                },
            ),
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "bot.log").write_text(
        "\n".join(
            [
                "2026-06-25T00:00:00Z INFO ok",
                "2026-06-25T00:00:01Z ERROR exchange timeout",
                "2026-06-25T00:00:02Z CRITICAL terminal startup failure",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        log_tail_lines=10,
        max_log_files=2,
    )

    assert report["ok"] is False
    assert report["attention"] is True
    assert report["monitor"]["files_scanned"] == 1
    assert report["monitor"]["live_events"] == 2
    assert report["bots"] == [
        {
            "bot": "binance/binance_01",
            "events": 2,
            "event_types": {"cycle.completed": 1, "remote_call.failed": 1},
            "invalid_ts": 0,
            "last_ts": 1100,
            "levels": {"info": 1, "warning": 1},
            "hard_problem_events": 0,
            "problem_events": 1,
            "statuses": {"failed": 1, "succeeded": 1},
        }
    ]
    assert report["problem_events"][0]["event_type"] == "remote_call.failed"
    assert report["problem_events"][0]["hard"] is False
    assert report["problem_events"][0]["ids"] == {"remote_call_id": "rc_1"}
    assert report["hard_failure_sources"] == {
        "monitor_errors": 0,
        "invalid_event_rows": 0,
        "hard_problem_events": 0,
        "log_hard_matches": 1,
        "process_hard_failures": 0,
        "total": 1,
    }
    assert report["attention_sources"] == {
        "problem_events": 1,
        "log_attention_matches": 2,
        "dropped_unparsed_attention_matches": 0,
        "total": 3,
    }
    assert report["remote_call_failures"] == {
        "total": 1,
        "groups_truncated": False,
        "groups": [
            {
                "bot": "binance/binance_01",
                "reason_code": "request_timeout",
                "surface": "balance",
                "error_type": "RequestTimeout",
                "component": "test",
                "count": 1,
                "latest_ts": 1100,
                "latest_elapsed_ms": 12345,
                "latest_error": (
                    "binance GET https://example.test/account?api_key=[redacted]"
                ),
                "latest_ids": {"remote_call_id": "rc_1"},
            }
        ],
    }
    assert report["remote_call_health"] == {
        "total": 1,
        "succeeded": 0,
        "failed": 1,
        "throttled": 0,
        "failure_percent": 100,
        "throttled_percent": 0,
        "failed_reason_codes": {"request_timeout": 1},
        "failed_error_types": {"RequestTimeout": 1},
        "failed_surfaces": {"balance": 1},
        "groups_truncated": False,
        "groups": [
            {
                "bot": "binance/binance_01",
                "component": "test",
                "surface": "balance",
                "count": 1,
                "succeeded": 0,
                "failed": 1,
                "throttled": 0,
                "failure_percent": 100,
                "throttled_percent": 0,
                "statuses": {"failed": 1},
                "reason_codes": {"request_timeout": 1},
                "error_types": {"RequestTimeout": 1},
                "symbols": {
                    "count": 1,
                    "sample": ["BTC/USDT:USDT"],
                    "truncated": 0,
                },
                "elapsed_ms": {
                    "median_ms": 12345,
                    "p95_ms": 12345,
                    "min_ms": 12345,
                    "max_ms": 12345,
                },
                "latest_ts": 1100,
                "latest_event_type": "remote_call.failed",
                "latest_status": "failed",
                "latest_elapsed_ms": 12345,
                "latest_symbol": "BTC/USDT:USDT",
                "latest_error_type": "RequestTimeout",
                "latest_ids": {"remote_call_id": "rc_1"},
            }
        ],
    }
    assert report["remote_call_timings"] == {
        "total": 1,
        "groups_truncated": False,
        "groups": [
            {
                "bot": "binance/binance_01",
                "event_type": "remote_call.failed",
                "reason_code": "request_timeout",
                "surface": "balance",
                "error_type": "RequestTimeout",
                "component": "test",
                "status": "failed",
                "symbol": "BTC/USDT:USDT",
                "count": 1,
                "latest_ts": 1100,
                "latest_elapsed_ms": 12345,
                "latest_ids": {"remote_call_id": "rc_1"},
                "elapsed_ms": {
                    "median_ms": 12345,
                    "p95_ms": 12345,
                    "min_ms": 12345,
                    "max_ms": 12345,
                },
            }
        ],
    }
    assert report["hard_problem_event_count"] == 0
    assert report["logs"]["attention_matches"] == 2
    assert report["logs"]["hard_matches"] == 1
    assert [match["hard"] for match in report["logs"]["matches"]] == [False, True]


def test_live_smoke_report_summarizes_remote_call_timings(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.succeeded",
                seq=1,
                ts=1000,
                level="debug",
                reason_code="authoritative_balance",
                ids={
                    "cycle_id": "cy_1",
                    "remote_call_id": "rca_1",
                    "remote_call_group_id": "cy_1:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "balance",
                    "elapsed_ms": 5000,
                },
            ),
            _monitor_row(
                event_type="remote_call.succeeded",
                seq=2,
                ts=2000,
                level="debug",
                reason_code="authoritative_balance",
                ids={
                    "cycle_id": "cy_2",
                    "remote_call_id": "rca_2",
                    "remote_call_group_id": "cy_2:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "balance",
                    "elapsed_ms": 15000,
                },
            ),
            _monitor_row(
                event_type="remote_call.succeeded",
                seq=3,
                ts=3000,
                level="debug",
                reason_code="authoritative_open_orders",
                ids={
                    "cycle_id": "cy_2",
                    "remote_call_id": "rca_3",
                    "remote_call_group_id": "cy_2:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "open_orders",
                    "elapsed_ms": 90000,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["ok"] is True
    assert report["attention"] is False
    assert report["remote_call_failures"] == {
        "total": 0,
        "groups_truncated": False,
        "groups": [],
    }
    assert report["remote_call_health"] == {
        "total": 3,
        "succeeded": 3,
        "failed": 0,
        "throttled": 0,
        "failure_percent": 0,
        "throttled_percent": 0,
        "groups_truncated": False,
        "groups": [
            {
                "bot": "binance/binance_01",
                "component": "test",
                "kind": "authoritative_state_fetch",
                "surface": "open_orders",
                "count": 1,
                "succeeded": 1,
                "failed": 0,
                "throttled": 0,
                "failure_percent": 0,
                "throttled_percent": 0,
                "statuses": {"succeeded": 1},
                "reason_codes": {"authoritative_open_orders": 1},
                "elapsed_ms": {
                    "median_ms": 90000,
                    "p95_ms": 90000,
                    "min_ms": 90000,
                    "max_ms": 90000,
                },
                "latest_ts": 3000,
                "latest_event_type": "remote_call.succeeded",
                "latest_status": "succeeded",
                "latest_elapsed_ms": 90000,
                "latest_ids": {
                    "cycle_id": "cy_2",
                    "remote_call_id": "rca_3",
                    "remote_call_group_id": "cy_2:authoritative",
                },
            },
            {
                "bot": "binance/binance_01",
                "component": "test",
                "kind": "authoritative_state_fetch",
                "surface": "balance",
                "count": 2,
                "succeeded": 2,
                "failed": 0,
                "throttled": 0,
                "failure_percent": 0,
                "throttled_percent": 0,
                "statuses": {"succeeded": 2},
                "reason_codes": {"authoritative_balance": 2},
                "elapsed_ms": {
                    "median_ms": 10000,
                    "p95_ms": 15000,
                    "min_ms": 5000,
                    "max_ms": 15000,
                },
                "latest_ts": 2000,
                "latest_event_type": "remote_call.succeeded",
                "latest_status": "succeeded",
                "latest_elapsed_ms": 15000,
                "latest_ids": {
                    "cycle_id": "cy_2",
                    "remote_call_id": "rca_2",
                    "remote_call_group_id": "cy_2:authoritative",
                },
            },
        ],
    }
    assert report["remote_call_timings"] == {
        "total": 3,
        "groups_truncated": False,
        "groups": [
            {
                "bot": "binance/binance_01",
                "event_type": "remote_call.succeeded",
                "reason_code": "authoritative_open_orders",
                "surface": "open_orders",
                "kind": "authoritative_state_fetch",
                "component": "test",
                "status": "succeeded",
                "count": 1,
                "latest_ts": 3000,
                "latest_elapsed_ms": 90000,
                "latest_ids": {
                    "cycle_id": "cy_2",
                    "remote_call_id": "rca_3",
                    "remote_call_group_id": "cy_2:authoritative",
                },
                "elapsed_ms": {
                    "median_ms": 90000,
                    "p95_ms": 90000,
                    "min_ms": 90000,
                    "max_ms": 90000,
                },
            },
            {
                "bot": "binance/binance_01",
                "event_type": "remote_call.succeeded",
                "reason_code": "authoritative_balance",
                "surface": "balance",
                "kind": "authoritative_state_fetch",
                "component": "test",
                "status": "succeeded",
                "count": 2,
                "latest_ts": 2000,
                "latest_elapsed_ms": 15000,
                "latest_ids": {
                    "cycle_id": "cy_2",
                    "remote_call_id": "rca_2",
                    "remote_call_group_id": "cy_2:authoritative",
                },
                "elapsed_ms": {
                    "median_ms": 10000,
                    "p95_ms": 15000,
                    "min_ms": 5000,
                    "max_ms": 15000,
                },
            },
        ],
    }


def test_live_smoke_report_remote_call_health_totals_mixed_groups(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=1,
                ts=1000,
                status="failed",
                level="warning",
                reason_code="authoritative_balance",
                ids={
                    "cycle_id": "cy_1",
                    "remote_call_id": "rca_1",
                    "remote_call_group_id": "cy_1:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "balance",
                    "elapsed_ms": 5000,
                    "error_type": "RequestTimeout",
                },
            ),
            _monitor_row(
                event_type="remote_call.failed",
                seq=2,
                ts=2000,
                status="failed",
                level="warning",
                reason_code="authoritative_balance",
                ids={
                    "cycle_id": "cy_2",
                    "remote_call_id": "rca_2",
                    "remote_call_group_id": "cy_2:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "balance",
                    "elapsed_ms": 7000,
                    "error_type": "RequestTimeout",
                },
            ),
            *[
                _monitor_row(
                    event_type="remote_call.succeeded",
                    seq=3 + idx,
                    ts=3000 + idx,
                    level="debug",
                    reason_code="authoritative_open_orders",
                    ids={
                        "cycle_id": f"cy_{3 + idx}",
                        "remote_call_id": f"rca_{3 + idx}",
                        "remote_call_group_id": f"cy_{3 + idx}:authoritative",
                    },
                    data={
                        "kind": "authoritative_state_fetch",
                        "surface": "open_orders",
                        "elapsed_ms": 100 + idx,
                    },
                )
                for idx in range(8)
            ],
            _monitor_row(
                event_type="remote_call.throttled",
                seq=11,
                ts=4000,
                status="deferred",
                level="debug",
                reason_code="rate_limited",
                ids={
                    "cycle_id": "cy_11",
                    "remote_call_id": "rct_11",
                    "remote_call_group_id": "cy_11:candles",
                },
                data={
                    "kind": "ccxt_fetch_ohlcv",
                    "elapsed_ms": 250,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    health = report["remote_call_health"]
    assert health["total"] == 11
    assert health["succeeded"] == 8
    assert health["failed"] == 2
    assert health["throttled"] == 1
    assert health["failure_percent"] == 18
    assert health["throttled_percent"] == 9
    assert health["failed_reason_codes"] == {"authoritative_balance": 2}
    assert health["failed_error_types"] == {"RequestTimeout": 2}
    assert health["failed_kinds"] == {"authoritative_state_fetch": 2}
    assert health["failed_surfaces"] == {"balance": 2}
    groups_by_surface = {
        (group.get("kind"), group.get("surface")): group for group in health["groups"]
    }
    assert groups_by_surface[("authoritative_state_fetch", "balance")]["failed"] == 2
    assert (
        groups_by_surface[("authoritative_state_fetch", "open_orders")]["succeeded"]
        == 8
    )
    assert groups_by_surface[("ccxt_fetch_ohlcv", None)]["throttled"] == 1


def test_live_smoke_report_account_critical_remote_call_health_subset(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=1,
                ts=1000,
                status="failed",
                level="warning",
                reason_code="authoritative_balance",
                ids={
                    "cycle_id": "cy_1",
                    "remote_call_id": "rca_1",
                    "remote_call_group_id": "cy_1:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "balance",
                    "elapsed_ms": 5000,
                    "error_type": "RequestTimeout",
                },
            ),
            _monitor_row(
                event_type="remote_call.succeeded",
                seq=2,
                ts=2000,
                status="succeeded",
                level="debug",
                reason_code="authoritative_positions",
                ids={
                    "cycle_id": "cy_2",
                    "remote_call_id": "rca_2",
                    "remote_call_group_id": "cy_2:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "positions",
                    "elapsed_ms": 600,
                },
            ),
            _monitor_row(
                event_type="remote_call.succeeded",
                seq=3,
                ts=3000,
                status="succeeded",
                level="debug",
                reason_code="authoritative_open_orders",
                ids={
                    "cycle_id": "cy_3",
                    "remote_call_id": "rca_3",
                    "remote_call_group_id": "cy_3:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "open_orders",
                    "elapsed_ms": 300,
                },
            ),
            _monitor_row(
                event_type="remote_call.failed",
                seq=4,
                ts=4000,
                status="failed",
                level="warning",
                reason_code="authoritative_fills",
                ids={
                    "cycle_id": "cy_4",
                    "remote_call_id": "rca_4",
                    "remote_call_group_id": "cy_4:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "fills",
                    "elapsed_ms": 1200,
                    "error_type": "RequestTimeout",
                },
            ),
            _monitor_row(
                event_type="remote_call.throttled",
                seq=5,
                ts=5000,
                status="deferred",
                level="debug",
                reason_code="rate_limited",
                ids={
                    "cycle_id": "cy_5",
                    "remote_call_id": "rcc_5",
                    "remote_call_group_id": "cy_5:candles",
                },
                data={
                    "kind": "ccxt_fetch_ohlcv",
                    "elapsed_ms": 250,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["remote_call_health"]["total"] == 5
    account_health = report["account_critical_remote_call_health"]
    assert account_health["total"] == 3
    assert account_health["succeeded"] == 2
    assert account_health["failed"] == 1
    assert account_health["throttled"] == 0
    assert account_health["failure_percent"] == 33
    assert account_health["throttled_percent"] == 0
    assert account_health["failed_reason_codes"] == {"authoritative_balance": 1}
    assert account_health["failed_error_types"] == {"RequestTimeout": 1}
    assert account_health["failed_kinds"] == {"authoritative_state_fetch": 1}
    assert account_health["failed_surfaces"] == {"balance": 1}
    group_surfaces = {group.get("surface") for group in account_health["groups"]}
    assert group_surfaces == {"balance", "positions", "open_orders"}


def test_live_smoke_report_summarizes_execution_health(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    rows = [
        _monitor_row(
            event_type="order_wave.started",
            seq=1,
            ts=1000,
            status="started",
            ids={"cycle_id": "cy_1", "order_wave_id": "ow_1"},
            data={
                "id": 1,
                "planned_cancel": 1,
                "planned_create": 2,
                "symbols": ["BTC/USDT:USDT", "ETH/USDT:USDT"],
            },
        ),
        _monitor_row(
            event_type="execution.create_sent",
            seq=2,
            ts=1100,
            status="started",
            symbol="BTC/USDT:USDT",
            pside="long",
            ids={
                "cycle_id": "cy_1",
                "order_wave_id": "ow_1",
                "action_id": "ow_1:create:0",
            },
            data={
                "index": 0,
                "order_type": "limit",
                "context": "entry",
                "qty": 1.0,
                "price": 10.0,
                "client_order_id_short": "pb_secret_create",
            },
        ),
        _monitor_row(
            event_type="execution.create_failed",
            seq=3,
            ts=1200,
            status="failed",
            level="warning",
            reason_code="exchange_exception",
            symbol="BTC/USDT:USDT",
            pside="long",
            ids={
                "cycle_id": "cy_1",
                "order_wave_id": "ow_1",
                "action_id": "ow_1:create:0",
            },
            data={
                "index": 0,
                "order_type": "limit",
                "error_type": "RequestTimeout",
                "error": "raw exchange error should stay out",
                "result_order_id_short": "exchange_order_secret",
                "result_client_order_id_short": "client_secret",
            },
        ),
        _monitor_row(
            event_type="execution.cancel_ambiguous_terminal",
            seq=4,
            ts=1300,
            status="degraded",
            level="warning",
            reason_code="exchange_exception",
            symbol="ETH/USDT:USDT",
            pside="short",
            side="sell",
            ids={
                "cycle_id": "cy_1",
                "order_wave_id": "ow_1",
                "action_id": "ow_1:cancel:0",
            },
            data={
                "index": 0,
                "order_type": "limit",
                "error_type": "NetworkError",
                "order_id_short": "cancel_order_secret",
            },
        ),
        _monitor_row(
            event_type="execution.confirmation_timeout",
            seq=5,
            ts=1400,
            status="degraded",
            level="warning",
            reason_code="authoritative_confirmation_timeout",
            ids={"cycle_id": "cy_1", "order_wave_id": "ow_1"},
            data={
                "elapsed_ms": 5000,
                "confirm_ms": 3000,
                "timeout_ms": 2500,
                "pending_surfaces": ["open_orders"],
                "symbols": ["BTC/USDT:USDT", "ETH/USDT:USDT"],
            },
        ),
        _monitor_row(
            event_type="order_wave.completed",
            seq=6,
            ts=1500,
            status="degraded",
            reason_code="order_filtered",
            ids={"cycle_id": "cy_1", "order_wave_id": "ow_1"},
            data={
                "id": 1,
                "elapsed_ms": 6000,
                "planned_cancel": 1,
                "planned_create": 2,
                "cancel_posted": 0,
                "create_posted": 0,
                "skipped_cancel": 0,
                "deferred_create": 1,
                "skipped_create": 1,
                "symbols": ["BTC/USDT:USDT", "ETH/USDT:USDT"],
            },
        ),
    ]
    rows[2]["payload"]["_live_event"]["order_id"] = "raw_exchange_order_id"
    rows[2]["payload"]["_live_event"]["client_order_id"] = "raw_client_order_id"
    _write_ndjson(events_dir / "current.ndjson", rows)

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    execution = report["execution_health"]

    assert execution["total"] == 6
    assert execution["bots"] == 1
    assert execution["failed"] == 1
    assert execution["rejected"] == 0
    assert execution["ambiguous"] == 1
    assert execution["confirmation_timeout"] == 1
    assert execution["event_types"] == {
        "execution.cancel_ambiguous_terminal": 1,
        "execution.confirmation_timeout": 1,
        "execution.create_failed": 1,
        "execution.create_sent": 1,
        "order_wave.completed": 1,
        "order_wave.started": 1,
    }
    assert execution["outcomes"]["create_failed"] == 1
    assert execution["outcomes"]["cancel_ambiguous_terminal"] == 1
    assert execution["outcomes"]["confirmation_timeout"] == 1
    assert execution["statuses"] == {
        "degraded": 3,
        "failed": 1,
        "started": 2,
    }
    assert execution["groups_truncated"] is False
    rendered_execution = json.dumps(execution, sort_keys=True)
    assert "raw_exchange_order_id" not in rendered_execution
    assert "raw_client_order_id" not in rendered_execution
    assert "exchange_order_secret" not in rendered_execution
    assert "client_secret" not in rendered_execution
    assert "cancel_order_secret" not in rendered_execution
    assert "raw exchange error" not in rendered_execution
    assert '"price"' not in rendered_execution
    assert '"qty"' not in rendered_execution
    assert "RequestTimeout" in rendered_execution
    assert "ow_1:create:0" in rendered_execution

    summary = summarize_live_smoke_report(report, max_groups=2)
    assert summary["execution_health"]["total"] == 6
    assert summary["execution_health"]["failed"] == 1
    assert summary["execution_health"]["ambiguous"] == 1
    assert summary["execution_health"]["confirmation_timeout"] == 1
    assert summary["execution_health"]["groups_truncated"] is True

    brief = summarize_live_smoke_report_brief(report)
    assert brief["execution"] == {
        "total": 6,
        "bots": 1,
        "failed": 1,
        "rejected": 0,
        "ambiguous": 1,
        "confirmation_timeout": 1,
        "event_types": {
            "execution.cancel_ambiguous_terminal": 1,
            "execution.confirmation_timeout": 1,
            "execution.create_failed": 1,
            "execution.create_sent": 1,
            "order_wave.completed": 1,
            "order_wave.started": 1,
        },
        "statuses": {
            "degraded": 3,
            "failed": 1,
            "started": 2,
        },
        "outcomes": {
            "cancel_ambiguous_terminal": 1,
            "confirmation_timeout": 1,
            "create_failed": 1,
            "create_sent": 1,
            "wave_completed": 1,
            "wave_started": 1,
        },
    }

    projected = project_live_smoke_report_sections(
        summarize_live_smoke_report_brief(report),
        ["execution"],
    )
    assert projected["execution"]["total"] == 6
    assert "remote_calls" not in projected


def test_live_smoke_report_summary_projects_high_signal_fields(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=1,
                ts=1000,
                status="failed",
                level="warning",
                reason_code="authoritative_balance",
                ids={
                    "cycle_id": "cy_1",
                    "remote_call_id": "rca_1",
                    "remote_call_group_id": "cy_1:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "balance",
                    "elapsed_ms": 5000,
                    "error_type": "RequestTimeout",
                },
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=2,
                ts=2000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_2"},
                data={
                    "candidate_unavailable": {
                        "count": 1,
                        "sample": ["ZEC/USDT:USDT"],
                        "truncated": 0,
                    },
                    "unavailable": {
                        "count": 1,
                        "sample": ["ZEC/USDT:USDT"],
                        "truncated": 0,
                    },
                },
            ),
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "kucoin_01.log").write_text(
        "2026-06-25T00:00:00Z ERROR exchange timeout\n",
        encoding="utf-8",
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        log_tail_lines=10,
    )
    summary = summarize_live_smoke_report(report, max_groups=1)

    assert summary["ok"] is True
    assert summary["attention"] is True
    assert summary["hard_failures"] == 0
    assert summary["attention_count"] == 3
    assert summary["hard_failure_sources"] == {
        "monitor_errors": 0,
        "invalid_event_rows": 0,
        "hard_problem_events": 0,
        "log_hard_matches": 0,
        "process_hard_failures": 0,
        "total": 0,
    }
    assert summary["attention_sources"] == {
        "problem_events": 2,
        "log_attention_matches": 1,
        "dropped_unparsed_attention_matches": 0,
        "total": 3,
    }
    assert summary["monitor"]["live_events"] == 2
    assert summary["logs"]["attention_matches"] == 1
    assert summary["logs"]["matches_truncated"] is False
    assert len(summary["logs"]["matches"]) == 1
    assert summary["problem_events"]["total"] == 2
    assert summary["problem_events"]["hard"] == 0
    assert summary["problem_events"]["non_hard"] == 2
    assert summary["problem_events"]["groups_truncated"] is True
    assert len(summary["problem_events"]["groups"]) == 1
    assert summary["problem_events"]["groups"][0]["event_type"] in {
        "ema.unavailable",
        "remote_call.failed",
    }
    assert summary["account_critical_remote_calls"]["total"] == 1
    assert summary["account_critical_remote_calls"]["failed"] == 1
    assert summary["remote_calls"]["groups"][0]["surface"] == "balance"
    assert "bots" not in summary
    assert "problem_event_groups" not in summary


def test_live_smoke_report_brief_summary_projects_top_level_counters(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=1,
                ts=1000,
                status="failed",
                level="warning",
                reason_code="authoritative_balance",
                ids={
                    "cycle_id": "cy_1",
                    "remote_call_id": "rca_1",
                    "remote_call_group_id": "cy_1:authoritative",
                },
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "balance",
                    "elapsed_ms": 5000,
                    "error_type": "RequestTimeout",
                },
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=2,
                ts=2000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_2"},
                data={
                    "candidate_unavailable": {
                        "count": 1,
                        "sample": ["ZEC/USDT:USDT"],
                        "truncated": 0,
                    }
                },
            ),
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "kucoin_01.log").write_text(
        "2026-06-25T00:00:00Z ERROR exchange timeout\n",
        encoding="utf-8",
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        log_tail_lines=10,
    )
    brief = summarize_live_smoke_report_brief(report)

    assert brief["ok"] is True
    assert brief["attention"] is True
    assert brief["hard_failures"] == 0
    assert brief["attention_count"] == 3
    assert brief["hard_failure_sources"] == {
        "monitor_errors": 0,
        "invalid_event_rows": 0,
        "hard_problem_events": 0,
        "log_hard_matches": 0,
        "process_hard_failures": 0,
        "total": 0,
    }
    assert brief["attention_sources"] == {
        "problem_events": 2,
        "log_attention_matches": 1,
        "dropped_unparsed_attention_matches": 0,
        "total": 3,
    }
    assert brief["monitor"]["live_events"] == 2
    assert brief["event_window"]["enabled"] is False
    brief_logs = dict(brief["logs"])
    scan_cost = brief_logs.pop("scan_cost")
    assert scan_cost["elapsed_ms"] >= 0
    assert (
        scan_cost["physical_bytes_read"] == (logs_dir / "kucoin_01.log").stat().st_size
    )
    assert scan_cost["physical_bytes_known"] is True
    assert scan_cost["decoded_bytes_read"] == scan_cost["physical_bytes_read"]
    assert scan_cost["decoded_bytes_known"] is True
    assert scan_cost["files_read"] == 1
    assert scan_cost["records_read"] == 1
    assert scan_cost["read_methods"] == {"full_scan": 1}
    assert brief_logs == {
        "max_files": 8,
        "tail_lines": 10,
        "max_matches": 50,
        "files_scanned": 1,
        "hard_matches": 0,
        "attention_matches": 1,
        "risk_attention_matches": 0,
        "risk_hard_matches": 0,
        "non_risk_attention_matches": 1,
        "non_risk_hard_matches": 0,
        "dropped_unparsed_attention_matches": 0,
        "dropped_unparsed_hard_matches": 0,
        "attention_samples": [
            {
                "category": "general",
                "hard": False,
                "path": "kucoin_01.log",
                "line": 1,
                "ts": 1782345600000,
                "text": "2026-06-25T00:00:00Z ERROR exchange timeout",
            }
        ],
        "attention_samples_truncated": False,
        "window": {
            "enabled": False,
            "since_ms": None,
            "until_ms": None,
            "lines_considered": 1,
            "lines_skipped_before": 0,
            "lines_skipped_after": 0,
            "unparsed_ts": 0,
            "unparsed_policy": "keep",
            "lines_skipped_unparsed": 0,
            "dropped_unparsed_attention_matches": 0,
            "dropped_unparsed_hard_matches": 0,
        },
    }
    assert brief["problem_events"]["total"] == 2
    assert brief["problem_events"]["hard"] == 0
    assert brief["problem_events"]["non_hard"] == 2
    assert brief["problem_events"]["groups_truncated"] is False
    assert brief["problem_events"]["event_types_truncated"] is False
    assert brief["problem_events"]["event_types"] == {
        "ema.unavailable": 1,
        "remote_call.failed": 1,
    }
    problem_groups = brief["problem_events"]["groups"]
    assert len(problem_groups) == 2
    assert {group["event_type"] for group in problem_groups} == {
        "ema.unavailable",
        "remote_call.failed",
    }
    for group in problem_groups:
        assert "latest_data" not in group
        assert "latest_ids" not in group
        assert "latest_path" not in group
        assert "latest_line" not in group
    assert brief["remote_calls"]["total"] == 1
    assert brief["remote_calls"]["failed"] == 1
    assert brief["remote_calls"]["failed_reason_codes"] == {"authoritative_balance": 1}
    assert brief["remote_calls"]["failed_error_types"] == {"RequestTimeout": 1}
    assert brief["remote_calls"]["failed_kinds"] == {"authoritative_state_fetch": 1}
    assert brief["remote_calls"]["failed_surfaces"] == {"balance": 1}
    assert brief["remote_calls"]["slowest"] == [
        {
            "bot": "binance/binance_01",
            "kind": "authoritative_state_fetch",
            "surface": "balance",
            "count": 1,
            "failed": 1,
            "max_ms": 5000,
            "p95_ms": 5000,
            "latest_elapsed_ms": 5000,
        }
    ]
    assert brief["account_critical_remote_calls"]["total"] == 1
    assert brief["account_critical_remote_calls"]["failed"] == 1
    assert brief["account_critical_remote_calls"]["failed_reason_codes"] == {
        "authoritative_balance": 1
    }
    assert brief["account_critical_remote_calls"]["failed_error_types"] == {
        "RequestTimeout": 1
    }
    assert brief["account_critical_remote_calls"]["failed_kinds"] == {
        "authoritative_state_fetch": 1
    }
    assert brief["account_critical_remote_calls"]["failed_surfaces"] == {"balance": 1}
    assert brief["account_critical_remote_calls"]["slowest"] == [
        {
            "bot": "binance/binance_01",
            "kind": "authoritative_state_fetch",
            "surface": "balance",
            "count": 1,
            "failed": 1,
            "max_ms": 5000,
            "p95_ms": 5000,
            "latest_elapsed_ms": 5000,
        }
    ]
    assert brief["ema_readiness"] == {
        "total": 1,
        "bots": 1,
        "latest_candidate_unavailable_total": 1,
        "latest_unavailable_total": 0,
        "latest_optional_drop_total": 0,
        "event_types": {"ema.unavailable": 1},
    }
    assert brief["exchange_config_refresh"] == {
        "total": 0,
        "bots": 0,
        "succeeded": 0,
        "failed": 0,
        "failure_percent": 0,
        "failed_bots": 0,
        "latest_failed_bots": 0,
        "recovered_bots": 0,
        "latest_statuses": {},
        "event_types": {},
    }
    assert brief["staged_readiness"] == {
        "total": 0,
        "bots": 0,
        "latest_missing_surface_total": 0,
        "latest_invalid_surface_total": 0,
        "event_types": {},
    }
    assert "bots" not in brief
    assert "matches" not in brief["logs"]
    assert "groups" not in brief["remote_calls"]
    assert "groups" not in brief["account_critical_remote_calls"]


def test_live_smoke_report_splits_problem_event_types_by_hardness(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="execution.create_failed",
                seq=1,
                ts=1000,
                status="failed",
                level="error",
                reason_code="exchange_exception",
                ids={"cycle_id": "cy_hard"},
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=2,
                ts=2000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_attention"},
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor")
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    assert report["problem_event_groups"]["event_types"] == {
        "execution.create_failed": 1,
        "ema.unavailable": 1,
    }
    assert report["problem_event_groups"]["hard_event_types"] == {
        "execution.create_failed": 1
    }
    assert report["problem_event_groups"]["non_hard_event_types"] == {
        "ema.unavailable": 1
    }
    assert summary["problem_events"]["event_types"] == {
        "execution.create_failed": 1,
        "ema.unavailable": 1,
    }
    assert summary["problem_events"]["hard_event_types"] == {
        "execution.create_failed": 1
    }
    assert summary["problem_events"]["non_hard_event_types"] == {"ema.unavailable": 1}
    assert brief["problem_events"]["event_types"] == {
        "ema.unavailable": 1,
        "execution.create_failed": 1,
    }
    assert brief["problem_events"]["hard_event_types"] == {"execution.create_failed": 1}
    assert brief["problem_events"]["non_hard_event_types"] == {"ema.unavailable": 1}


def test_live_smoke_report_brief_bounds_problem_event_types(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    limit = smoke_report_module.SMOKE_REPORT_BRIEF_PROBLEM_GROUP_LIMIT
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type=f"problem.type_{idx}",
                seq=idx + 1,
                ts=1000 + idx,
                status="degraded",
                level="warning",
                reason_code=f"reason_{idx}",
            )
            for idx in range(limit + 1)
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    brief = summarize_live_smoke_report_brief(report)

    assert brief["problem_events"]["total"] == limit + 1
    assert brief["problem_events"]["hard"] == 0
    assert brief["problem_events"]["non_hard"] == limit + 1
    assert brief["problem_events"]["groups_truncated"] is True
    assert brief["problem_events"]["event_types_truncated"] is True
    assert len(brief["problem_events"]["groups"]) == limit
    assert len(brief["problem_events"]["event_types"]) == limit
    assert f"problem.type_{limit}" not in brief["problem_events"]["event_types"]


def test_live_smoke_report_remote_call_health_counts_throttled_events(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.throttled",
                seq=1,
                ts=1000,
                status="deferred",
                level="debug",
                reason_code="rate_limited",
                symbol="TRX/USDT:USDT",
                ids={
                    "cycle_id": "cy_1",
                    "remote_call_id": "rct_1",
                    "remote_call_group_id": "cy_1:candles",
                },
                data={
                    "kind": "ccxt_fetch_ohlcv",
                    "elapsed_ms": 250,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["ok"] is True
    assert report["remote_call_health"] == {
        "total": 1,
        "succeeded": 0,
        "failed": 0,
        "throttled": 1,
        "failure_percent": 0,
        "throttled_percent": 100,
        "groups_truncated": False,
        "groups": [
            {
                "bot": "binance/binance_01",
                "component": "test",
                "kind": "ccxt_fetch_ohlcv",
                "count": 1,
                "succeeded": 0,
                "failed": 0,
                "throttled": 1,
                "failure_percent": 0,
                "throttled_percent": 100,
                "statuses": {"throttled": 1},
                "raw_statuses": {"deferred": 1},
                "reason_codes": {"rate_limited": 1},
                "symbols": {
                    "count": 1,
                    "sample": ["TRX/USDT:USDT"],
                    "truncated": 0,
                },
                "elapsed_ms": {
                    "median_ms": 250,
                    "p95_ms": 250,
                    "min_ms": 250,
                    "max_ms": 250,
                },
                "latest_ts": 1000,
                "latest_event_type": "remote_call.throttled",
                "latest_status": "throttled",
                "latest_raw_status": "deferred",
                "latest_elapsed_ms": 250,
                "latest_symbol": "TRX/USDT:USDT",
                "latest_ids": {
                    "cycle_id": "cy_1",
                    "remote_call_id": "rct_1",
                    "remote_call_group_id": "cy_1:candles",
                },
            }
        ],
    }


def test_live_smoke_report_summarizes_fill_refresh_health(tmp_path):
    hyperliquid_dir = (
        tmp_path / "monitor" / "hyperliquid" / "hyperliquid_tradfi" / "events"
    )
    binance_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        hyperliquid_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="fills.refresh_summary",
                seq=1,
                ts=1000,
                exchange="hyperliquid",
                user="hyperliquid_tradfi",
                status="failed",
                level="error",
                reason_code="fill_refresh_failed",
                ids={"cycle_id": "cy_fill_1"},
                data={
                    "source": "exchange",
                    "refresh_mode": "periodic",
                    "elapsed_ms": 12244,
                    "history_scope": "window",
                    "event_count_after": 2704,
                    "coverage_ready_after": False,
                    "coverage_reason_after": "window_uncovered",
                    "retry_count": 1,
                    "next_retry_in_ms": 5000,
                    "error_type": "RequestTimeout",
                },
            ),
            _monitor_row(
                event_type="fills.refresh_summary",
                seq=2,
                ts=2000,
                exchange="hyperliquid",
                user="hyperliquid_tradfi",
                status="ready",
                level="debug",
                reason_code="fill_cache_ready",
                ids={"cycle_id": "cy_fill_2"},
                data={
                    "source": "exchange",
                    "refresh_mode": "periodic",
                    "elapsed_ms": 420,
                    "history_scope": "all",
                    "event_count_after": 2705,
                    "new_count": 1,
                    "enriched_count": 1,
                    "pending_pnl_count": 0,
                    "coverage_ready_after": True,
                },
            ),
        ],
    )
    _write_ndjson(
        binance_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="fills.refresh_summary",
                seq=3,
                ts=3000,
                exchange="binance",
                user="binance_01",
                status="ready",
                level="debug",
                reason_code="fill_cache_ready",
                ids={"cycle_id": "cy_fill_3"},
                data={
                    "source": "cache",
                    "refresh_mode": "startup",
                    "elapsed_ms": 40,
                    "history_scope": "all",
                    "event_count_after": 100,
                    "coverage_ready_after": True,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report, max_groups=1)
    brief = summarize_live_smoke_report_brief(report)

    assert report["ok"] is False
    assert report["hard_failure_sources"]["hard_problem_events"] == 1
    health = report["fill_refresh_health"]
    assert health["total"] == 3
    assert health["bots"] == 2
    assert health["failed"] == 1
    assert health["failure_percent"] == 33
    assert health["failed_bots"] == 1
    assert health["latest_failed_bots"] == 0
    assert health["recovered_groups"] == 1
    assert health["statuses"] == {"ready": 2, "failed": 1}
    assert health["groups_truncated"] is False
    recovered = health["groups"][0]
    assert recovered["bot"] == "hyperliquid/hyperliquid_tradfi"
    assert recovered["source"] == "exchange"
    assert recovered["refresh_mode"] == "periodic"
    assert recovered["count"] == 2
    assert recovered["failed"] == 1
    assert recovered["recovered"] is True
    assert recovered["latest_status"] == "ready"
    assert recovered["latest_history_scope"] == "all"
    assert recovered["latest_event_count_after"] == 2705
    assert recovered["latest_new_count"] == 1
    assert recovered["latest_coverage_ready_after"] is True
    assert recovered["error_types"] == {"RequestTimeout": 1}
    assert recovered["latest_ids"] == {"cycle_id": "cy_fill_2"}
    assert summary["fill_refresh_health"]["total"] == 3
    assert summary["fill_refresh_health"]["groups_truncated"] is True
    assert summary["fill_refresh_health"]["groups"][0]["recovered"] is True
    assert brief["fill_refresh"] == {
        "total": 3,
        "bots": 2,
        "failed": 1,
        "failure_percent": 33,
        "failed_bots": 1,
        "latest_failed_bots": 0,
        "recovered_groups": 1,
        "statuses": {"ready": 2, "failed": 1},
    }


def test_live_smoke_report_problem_events_include_allowlisted_ema_data(tmp_path):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="ema.unavailable",
                seq=1,
                ts=1000,
                status="degraded",
                level="debug",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_ema"},
                data={
                    "candidate_unavailable": {
                        "count": 1,
                        "sample": ["ZEC/USDT:USDT"],
                        "truncated": 0,
                    },
                    "candidate_unavailable_groups": [
                        {
                            "reason": "candidate_required_ema_unavailable",
                            "symbols": {
                                "count": 1,
                                "sample": ["ZEC/USDT:USDT"],
                                "truncated": 0,
                            },
                            "error_types": ["MissingCloseEma"],
                            "example_error": (
                                "GET https://example.test/candles"
                                "?api_key=SECRET&signature=SIG"
                            ),
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "candidate_required_ema_unavailable",
                            "symbols": {
                                "count": 1,
                                "sample": ["ZEC/USDT:USDT"],
                                "truncated": 0,
                            },
                        }
                    ],
                    "ignored_extra": "do not surface",
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["ok"] is True
    event = report["problem_events"][0]
    assert event["event_type"] == "ema.unavailable"
    assert event["ids"] == {"cycle_id": "cy_ema"}
    latest_data = event["latest_data"]
    assert latest_data["candidate_unavailable"]["sample"] == ["ZEC/USDT:USDT"]
    assert latest_data["candidate_unavailable_groups"][0]["reason"] == (
        "candidate_required_ema_unavailable"
    )
    assert (
        latest_data["candidate_unavailable_groups"][0]["example_error"]
        == "GET https://example.test/candles?api_key=[redacted]&signature=[redacted]"
    )
    assert "ignored_extra" not in latest_data


def test_live_smoke_report_problem_events_include_market_compatibility_data(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="config.market_compatibility",
                seq=1,
                ts=1000,
                status="degraded",
                level="info",
                reason_code="config_market_unsupported",
                pside="long",
                data={
                    "list_kind": "approved_coins",
                    "skipped_count": 2,
                    "skipped_symbols": ["CRO/USDT:USDT", "MNT/USDT:USDT"],
                    "skipped_symbols_truncated": False,
                    "reason_counts": {"config_market_unsupported": 2},
                    "reason_samples": [{"do_not_surface": "extra detail"}],
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["ok"] is True
    event = report["problem_events"][0]
    assert event["event_type"] == "config.market_compatibility"
    assert event["hard"] is False
    assert event["pside"] == "long"
    assert event["latest_data"] == {
        "list_kind": "approved_coins",
        "skipped_count": 2,
        "skipped_symbols": ["CRO/USDT:USDT", "MNT/USDT:USDT"],
        "reason_counts": {"config_market_unsupported": 2},
    }


def test_live_smoke_report_projects_safe_isolated_only_market_compatibility_data(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="config.market_compatibility",
                seq=1,
                ts=1000,
                status="degraded",
                level="info",
                reason_code="config_isolated_only_market_blocked",
                pside="short",
                data={
                    "action": "initial_entries_blocked",
                    "margin_mode_preference": "cross",
                    "capability": "isolated_only",
                    "blocked_count": 2,
                    "blocked_symbols": ["ISO1/USDT:USDT", "ISO2/USDT:USDT"],
                    "blocked_symbols_truncated": False,
                    "raw_exchange_payload": "must_not_surface",
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["ok"] is True
    event = report["problem_events"][0]
    assert event["hard"] is False
    assert event["pside"] == "short"
    assert event["latest_data"] == {
        "action": "initial_entries_blocked",
        "margin_mode_preference": "cross",
        "capability": "isolated_only",
        "blocked_count": 2,
        "blocked_symbols": ["ISO1/USDT:USDT", "ISO2/USDT:USDT"],
        "blocked_symbols_truncated": False,
    }


def test_live_smoke_report_projects_safe_hip3_account_mode_compatibility_data(tmp_path):
    events_dir = tmp_path / "monitor" / "hyperliquid" / "hl_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="config.market_compatibility",
                seq=1,
                ts=1000,
                exchange="hyperliquid",
                user="hl_01",
                status="failed",
                level="error",
                reason_code="config_hip3_account_mode_unsupported",
                data={
                    "account_abstraction": "unknown",
                    "action": "fatal_live_state_rejected",
                    "approved_symbols": {
                        "count": 1,
                        "sample": ["xyz:TSLA"],
                        "truncated": False,
                    },
                    "position_symbols": {"count": 0, "sample": [], "truncated": False},
                    "open_order_symbols": {
                        "count": 1,
                        "sample": ["xyz:SP500"],
                        "truncated": False,
                    },
                    "isolated_only_symbols": {
                        "count": 2,
                        "sample": ["xyz:SP500", "xyz:TSLA"],
                        "truncated": False,
                    },
                    "live_isolated_symbols": {
                        "count": 1,
                        "sample": ["xyz:SP500"],
                        "truncated": False,
                    },
                    "order_ids": ["must_not_surface"],
                    "config_path": "/private/secret.json",
                    "error": "free form exception text",
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["ok"] is False
    event = report["problem_events"][0]
    assert event["hard"] is True
    assert event["latest_data"] == {
        "account_abstraction": "unknown",
        "action": "fatal_live_state_rejected",
        "approved_symbols": {"count": 1, "sample": ["xyz:TSLA"], "truncated": False},
        "position_symbols": {"count": 0, "truncated": False},
        "open_order_symbols": {"count": 1, "sample": ["xyz:SP500"], "truncated": False},
        "isolated_only_symbols": {
            "count": 2,
            "sample": ["xyz:SP500", "xyz:TSLA"],
            "truncated": False,
        },
        "live_isolated_symbols": {
            "count": 1,
            "sample": ["xyz:SP500"],
            "truncated": False,
        },
    }


def test_live_smoke_report_summarizes_ema_readiness_health(tmp_path):
    events_dir = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="ema.unavailable",
                seq=1,
                ts=1000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_ema_1"},
                data={
                    "candidate_unavailable": {
                        "count": 1,
                        "sample": ["ZEC/USDT:USDT"],
                        "truncated": 0,
                    },
                    "unavailable": {
                        "count": 3,
                        "sample": ["ZEC/USDT:USDT", "NEAR/USDT:USDT"],
                        "truncated": 1,
                    },
                    "candidate_unavailable_groups": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {
                                "count": 1,
                                "sample": ["ZEC/USDT:USDT"],
                                "truncated": 0,
                            },
                            "error_types": ["MissingCloseEma"],
                            "example_error": "stale api_key=OLDSECRET",
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {
                                "count": 1,
                                "sample": ["ZEC/USDT:USDT"],
                                "truncated": 0,
                            },
                        },
                        {
                            "reason": "never_fetched_cache_only",
                            "symbols": {
                                "count": 2,
                                "sample": ["NEAR/USDT:USDT", "AVAX/USDT:USDT"],
                                "truncated": 0,
                            },
                        },
                    ],
                },
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=2,
                ts=2000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_ema_2"},
                data={
                    "optional_drop_count": 2,
                    "candidate_unavailable": {
                        "count": 2,
                        "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
                        "truncated": 0,
                    },
                    "unavailable": {
                        "count": 5,
                        "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
                        "truncated": 3,
                    },
                    "candidate_unavailable_groups": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {
                                "count": 2,
                                "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
                                "truncated": 0,
                            },
                            "error_types": ["MissingLogRangeEma"],
                            "example_error": "fresh api_key=NEWSECRET",
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {
                                "count": 2,
                                "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
                                "truncated": 0,
                            },
                        },
                        {
                            "reason": "never_fetched_cache_only",
                            "symbols": {
                                "count": 3,
                                "sample": ["SUI/USDT:USDT"],
                                "truncated": 2,
                            },
                        },
                    ],
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    health = report["ema_readiness_health"]
    assert health["total"] == 2
    assert health["bots"] == 1
    assert health["latest_candidate_unavailable_total"] == 2
    assert health["latest_unavailable_total"] == 5
    assert health["latest_optional_drop_total"] == 2
    assert health["event_types"] == {"ema.unavailable": 2}
    assert health["latest_candidate_reason_counts"] == {"cache_only_fetch_failed": 2}
    assert health["latest_unavailable_reason_counts"] == {
        "never_fetched_cache_only": 3,
        "cache_only_fetch_failed": 2,
    }
    assert health["latest_candidate_reason_symbols"] == {
        "cache_only_fetch_failed": {
            "count": 2,
            "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
            "truncated": 0,
        }
    }
    assert health["latest_unavailable_reason_symbols"] == {
        "never_fetched_cache_only": {
            "count": 3,
            "sample": ["SUI/USDT:USDT"],
            "truncated": 2,
        },
        "cache_only_fetch_failed": {
            "count": 2,
            "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
            "truncated": 0,
        },
    }
    assert health["latest_candidate_error_type_counts"] == {"MissingLogRangeEma": 1}
    assert health["groups"][0]["count"] == 2
    assert health["groups"][0]["latest_ids"] == {"cycle_id": "cy_ema_2"}
    assert health["groups"][0]["latest_candidate_unavailable_count"] == 2
    assert health["groups"][0]["latest_unavailable_count"] == 5
    assert health["groups"][0]["candidate_reason_counts"] == {
        "cache_only_fetch_failed": 2
    }
    assert health["groups"][0]["unavailable_reason_counts"] == {
        "never_fetched_cache_only": 3,
        "cache_only_fetch_failed": 2,
    }
    assert health["groups"][0]["candidate_reason_symbols"] == {
        "cache_only_fetch_failed": {
            "count": 2,
            "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
            "truncated": 0,
        }
    }
    assert health["groups"][0]["unavailable_reason_symbols"] == {
        "cache_only_fetch_failed": {
            "count": 2,
            "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
            "truncated": 0,
        },
        "never_fetched_cache_only": {
            "count": 3,
            "sample": ["SUI/USDT:USDT"],
            "truncated": 2,
        },
    }
    assert health["groups"][0]["candidate_error_type_counts"] == {
        "MissingLogRangeEma": 1
    }
    assert summary["ema_readiness_health"]["total"] == 2
    assert summary["ema_readiness_health"]["groups"][0]["latest_ids"] == {
        "cycle_id": "cy_ema_2"
    }
    assert summary["ema_readiness_health"]["latest_candidate_reason_symbols"] == {
        "cache_only_fetch_failed": {
            "count": 2,
            "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
            "truncated": 0,
        }
    }
    assert "OLDSECRET" not in json.dumps(summary["ema_readiness_health"])
    assert "NEWSECRET" not in json.dumps(summary["ema_readiness_health"])
    assert brief["ema_readiness"] == {
        "total": 2,
        "bots": 1,
        "latest_candidate_unavailable_total": 2,
        "latest_unavailable_total": 5,
        "latest_optional_drop_total": 2,
        "latest_candidate_reason_counts": {"cache_only_fetch_failed": 2},
        "latest_unavailable_reason_counts": {
            "never_fetched_cache_only": 3,
            "cache_only_fetch_failed": 2,
        },
        "latest_candidate_reason_symbols": {
            "cache_only_fetch_failed": {
                "count": 2,
                "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
                "truncated": 0,
            }
        },
        "latest_unavailable_reason_symbols": {
            "never_fetched_cache_only": {
                "count": 3,
                "sample": ["SUI/USDT:USDT"],
                "truncated": 2,
            },
            "cache_only_fetch_failed": {
                "count": 2,
                "sample": ["AVAX/USDT:USDT", "WLD/USDT:USDT"],
                "truncated": 0,
            },
        },
        "latest_candidate_error_type_counts": {"MissingLogRangeEma": 1},
        "event_types": {"ema.unavailable": 2},
    }


def test_live_smoke_report_ema_readiness_clears_latest_counts_on_recovery(tmp_path):
    events_dir = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="ema.unavailable",
                seq=1,
                ts=1000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_enter"},
                data={
                    "transition": "entered",
                    "candidate_unavailable": {
                        "count": 1,
                        "sample": ["NEW1/USDT:USDT"],
                        "truncated": 0,
                    },
                    "unavailable": {
                        "count": 1,
                        "sample": ["NEW1/USDT:USDT"],
                        "truncated": 0,
                    },
                    "candidate_unavailable_groups": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {
                                "count": 1,
                                "sample": ["NEW1/USDT:USDT"],
                                "truncated": 0,
                            },
                            "error_types": ["MissingRequiredEma"],
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {
                                "count": 1,
                                "sample": ["NEW1/USDT:USDT"],
                                "truncated": 0,
                            },
                        }
                    ],
                },
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=2,
                ts=2000,
                status="recovered",
                level="info",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_clear"},
                data={
                    "transition": "cleared",
                    "cleared": {
                        "count": 1,
                        "sample": ["NEW1/USDT:USDT"],
                        "truncated": 0,
                    },
                    "suppressed_cycles": 4,
                    "candidate_unavailable": {
                        "count": 0,
                        "sample": [],
                        "truncated": 0,
                    },
                    "unavailable": {
                        "count": 0,
                        "sample": [],
                        "truncated": 0,
                    },
                    "candidate_unavailable_groups": [],
                    "unavailable_reasons": [],
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    brief = summarize_live_smoke_report_brief(report)
    health = report["ema_readiness_health"]

    assert health["total"] == 1
    assert health["recovered_total"] == 1
    assert health["recovered_groups"] == 1
    assert health["latest_candidate_unavailable_total"] == 0
    assert health["latest_unavailable_total"] == 0
    assert health["latest_candidate_reason_counts"] == {}
    assert health["latest_unavailable_reason_counts"] == {}
    assert health["latest_candidate_error_type_counts"] == {}
    assert len(health["groups"]) == 1
    group = health["groups"][0]
    assert group["status"] == "recovered"
    assert group["recovered"] is True
    assert group["count"] == 1
    assert group["recovered_count"] == 1
    assert group["latest_candidate_unavailable_count"] == 0
    assert group["latest_cleared_symbols"] == {
        "count": 1,
        "sample": ["NEW1/USDT:USDT"],
        "truncated": 0,
    }
    assert group["latest_data"]["transition"] == "cleared"
    assert group["latest_data"]["suppressed_cycles"] == 4
    assert brief["ema_readiness"]["total"] == 1
    assert brief["ema_readiness"]["recovered_total"] == 1
    assert brief["ema_readiness"]["recovered_groups"] == 1
    assert brief["ema_readiness"]["latest_candidate_unavailable_total"] == 0
    assert brief["ema_readiness"]["latest_unavailable_total"] == 0


def test_live_smoke_report_keeps_flat_and_managed_ema_readiness_independent(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="ema.unavailable",
                seq=1,
                ts=1000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_1"},
                data={
                    "scope": "flat_candidates",
                    "transition": "entered",
                    "candidate_unavailable": {"count": 1, "sample": ["NEW1/USDT:USDT"], "truncated": 0},
                    "unavailable": {"count": 1, "sample": ["NEW1/USDT:USDT"], "truncated": 0},
                    "candidate_unavailable_groups": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {"count": 1, "sample": ["NEW1/USDT:USDT"], "truncated": 0},
                            "error_types": ["MissingRequiredEma"],
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {"count": 1, "sample": ["NEW1/USDT:USDT"], "truncated": 0},
                        }
                    ],
                },
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=2,
                ts=1001,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_1"},
                data={
                    "scope": "managed",
                    "candidate_unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                    "unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                    "candidate_unavailable_groups": [
                        {
                            "reason": "flat_active_required_ema_unavailable",
                            "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                            "error_types": ["MissingRequiredEma"],
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "flat_active_required_ema_unavailable",
                            "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                        }
                    ],
                },
            ),
        ],
    )

    report_both = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    health_both = report_both["ema_readiness_health"]
    assert health_both["latest_candidate_unavailable_total"] == 2
    assert health_both["latest_unavailable_total"] == 2
    assert len(health_both["groups"]) == 2
    assert {g["scope"] for g in health_both["groups"]} == {"flat_candidates", "managed"}

    # Next cycle: flat clears while managed degradation continues.
    with (events_dir / "current.ndjson").open("a", encoding="utf-8") as fh:
        for row in (
            _monitor_row(
                event_type="ema.unavailable",
                seq=3,
                ts=2000,
                status="recovered",
                level="info",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_2"},
                data={
                    "scope": "flat_candidates",
                    "transition": "cleared",
                    "cleared": {"count": 1, "sample": ["NEW1/USDT:USDT"], "truncated": 0},
                    "candidate_unavailable": {"count": 0, "sample": [], "truncated": 0},
                    "unavailable": {"count": 0, "sample": [], "truncated": 0},
                    "candidate_unavailable_groups": [],
                    "unavailable_reasons": [],
                },
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=4,
                ts=2001,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_2"},
                data={
                    "scope": "managed",
                    "candidate_unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                    "unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                    "candidate_unavailable_groups": [
                        {
                            "reason": "flat_active_required_ema_unavailable",
                            "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                            "error_types": ["MissingRequiredEma"],
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "flat_active_required_ema_unavailable",
                            "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                        }
                    ],
                },
            ),
        ):
            fh.write(json.dumps(row) + "\n")

    report_after = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    health_after = report_after["ema_readiness_health"]
    assert health_after["latest_candidate_unavailable_total"] == 1
    assert health_after["latest_unavailable_total"] == 1
    assert health_after["recovered_total"] == 1
    assert health_after["recovered_groups"] == 1
    by_scope = {g["scope"]: g for g in health_after["groups"]}
    assert by_scope["flat_candidates"]["recovered"] is True
    assert by_scope["flat_candidates"]["latest_candidate_unavailable_count"] == 0
    assert by_scope["flat_candidates"]["latest_cleared_symbols"]["sample"] == ["NEW1/USDT:USDT"]
    assert by_scope["managed"].get("recovered", False) is False
    assert by_scope["managed"]["latest_candidate_unavailable_count"] == 1


def test_live_smoke_report_retires_promoted_flat_group_and_supersedes_unscoped_history(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            # Pre-upgrade unscoped warning for BTC.
            _monitor_row(
                event_type="ema.unavailable",
                seq=1,
                ts=900,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_0"},
                data={
                    "candidate_unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                    "unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                    "candidate_unavailable_groups": [
                        {
                            "reason": "flat_active_required_ema_unavailable",
                            "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                            "error_types": ["MissingRequiredEma"],
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "flat_active_required_ema_unavailable",
                            "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                        }
                    ],
                },
            ),
            # Flat candidate enters.
            _monitor_row(
                event_type="ema.unavailable",
                seq=2,
                ts=1000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_1"},
                data={
                    "scope": "flat_candidates",
                    "transition": "entered",
                    "candidate_unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                    "unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                    "candidate_unavailable_groups": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                            "error_types": ["MissingRequiredEma"],
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                        }
                    ],
                },
            ),
            # Next cycle: BTC promoted to managed -> flat scope emits retired, managed emits degraded.
            _monitor_row(
                event_type="ema.unavailable",
                seq=3,
                ts=2000,
                status="skipped",
                level="debug",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_2"},
                data={
                    "scope": "flat_candidates",
                    "transition": "retired",
                    "candidate_unavailable": {"count": 0, "sample": [], "truncated": 0},
                    "unavailable": {"count": 0, "sample": [], "truncated": 0},
                    "candidate_unavailable_groups": [],
                    "unavailable_reasons": [],
                },
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=4,
                ts=2001,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_2"},
                data={
                    "scope": "managed",
                    "candidate_unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                    "unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                    "candidate_unavailable_groups": [
                        {
                            "reason": "flat_active_required_ema_unavailable",
                            "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                            "error_types": ["MissingRequiredEma"],
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "flat_active_required_ema_unavailable",
                            "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                        }
                    ],
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    health = report["ema_readiness_health"]
    # Historical degraded events preserved (3: seq 1, 2, 4; retired seq 3 not counted as degraded or recovered).
    assert health["total"] == 3
    assert "recovered_total" not in health
    assert "recovered_groups" not in health
    # Latest totals count only the active managed group (1), neither the superseded unscoped group nor retired flat group.
    assert health["latest_candidate_unavailable_total"] == 1
    assert health["latest_unavailable_total"] == 1

    # Late held-position post-prep warning has its own scope and does not overwrite managed bundle snapshot.
    with (events_dir / "current.ndjson").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                _monitor_row(
                    event_type="ema.unavailable",
                    seq=5,
                    ts=2002,
                    status="degraded",
                    level="warning",
                    reason_code="required_ema_unavailable",
                    ids={"cycle_id": "cy_2"},
                    data={
                        "scope": "held_post_prep",
                        "candidate_unavailable": {"count": 1, "sample": ["ETH/USDT:USDT"], "truncated": 0},
                        "unavailable": {"count": 1, "sample": ["ETH/USDT:USDT"], "truncated": 0},
                        "candidate_unavailable_groups": [
                            {
                                "reason": "position_opened_after_preparation",
                                "symbols": {"count": 1, "sample": ["ETH/USDT:USDT"], "truncated": 0},
                                "error_types": ["position_opened_after_preparation"],
                            }
                        ],
                        "unavailable_reasons": [
                            {
                                "reason": "position_opened_after_preparation",
                                "symbols": {"count": 1, "sample": ["ETH/USDT:USDT"], "truncated": 0},
                            }
                        ],
                    },
                )
            )
            + "\n"
        )
    report_post_prep = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    health_post_prep = report_post_prep["ema_readiness_health"]
    assert health_post_prep["latest_candidate_unavailable_total"] == 2
    assert health_post_prep["latest_unavailable_total"] == 2

    # Next cycle: a newer managed warning alone does NOT implicitly hide held_post_prep;
    # explicit scope retirements clear each scope cleanly.
    with (events_dir / "current.ndjson").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                _monitor_row(
                    event_type="ema.unavailable",
                    seq=6,
                    ts=3000,
                    status="degraded",
                    level="warning",
                    reason_code="required_ema_unavailable",
                    ids={"cycle_id": "cy_3"},
                    data={
                        "scope": "managed",
                        "candidate_unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                        "unavailable": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                        "candidate_unavailable_groups": [
                            {
                                "reason": "flat_active_required_ema_unavailable",
                                "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                                "error_types": ["MissingRequiredEma"],
                            }
                        ],
                        "unavailable_reasons": [
                            {
                                "reason": "flat_active_required_ema_unavailable",
                                "symbols": {"count": 1, "sample": ["BTC/USDT:USDT"], "truncated": 0},
                            }
                        ],
                    },
                )
            )
            + "\n"
        )
    report_both_active = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    health_both = report_both_active["ema_readiness_health"]
    assert health_both["latest_candidate_unavailable_total"] == 2
    assert health_both["latest_unavailable_total"] == 2

    with (events_dir / "current.ndjson").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                _monitor_row(
                    event_type="ema.unavailable",
                    seq=7,
                    ts=3100,
                    status="skipped",
                    level="debug",
                    reason_code="required_ema_unavailable",
                    ids={"cycle_id": "cy_3"},
                    data={
                        "scope": "held_post_prep",
                        "transition": "retired",
                        "candidate_unavailable": {"count": 0, "sample": [], "truncated": 0},
                        "unavailable": {"count": 0, "sample": [], "truncated": 0},
                    },
                )
            )
            + "\n"
        )
    report_superseded = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    health_superseded = report_superseded["ema_readiness_health"]
    assert health_superseded["latest_candidate_unavailable_total"] == 1
    assert health_superseded["latest_unavailable_total"] == 1

    with (events_dir / "current.ndjson").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                _monitor_row(
                    event_type="ema.unavailable",
                    seq=8,
                    ts=4000,
                    status="skipped",
                    level="debug",
                    reason_code="required_ema_unavailable",
                    ids={"cycle_id": "cy_4"},
                    data={
                        "scope": "managed",
                        "transition": "retired",
                        "candidate_unavailable": {"count": 0, "sample": [], "truncated": 0},
                        "unavailable": {"count": 0, "sample": [], "truncated": 0},
                    },
                )
            )
            + "\n"
        )
    report_all_retired = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    health_all_retired = report_all_retired["ema_readiness_health"]
    assert health_all_retired["latest_candidate_unavailable_total"] == 0
    assert health_all_retired["latest_unavailable_total"] == 0

    # A healthy next preparation retires an active held_post_prep snapshot without claiming recovery.
    healthy_dir = tmp_path / "monitor_healthy" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        healthy_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="ema.unavailable",
                seq=1,
                ts=1000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_1"},
                data={
                    "scope": "held_post_prep",
                    "candidate_unavailable": {"count": 1, "sample": ["ETH/USDT:USDT"], "truncated": 0},
                    "unavailable": {"count": 1, "sample": ["ETH/USDT:USDT"], "truncated": 0},
                },
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=2,
                ts=2000,
                status="skipped",
                level="debug",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_2"},
                data={
                    "scope": "held_post_prep",
                    "transition": "retired",
                    "candidate_unavailable": {"count": 0, "sample": [], "truncated": 0},
                    "unavailable": {"count": 0, "sample": [], "truncated": 0},
                },
            ),
        ],
    )
    report_retired_held = build_live_smoke_report(tmp_path / "monitor_healthy", logs_root=None)
    h_ret = report_retired_held["ema_readiness_health"]
    assert h_ret["total"] == 1
    assert h_ret["latest_candidate_unavailable_total"] == 0
    assert h_ret["latest_unavailable_total"] == 0
    assert "recovered_total" not in h_ret


def test_live_smoke_report_summarizes_forager_feature_health(tmp_path):
    binance_events = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    gateio_events = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        binance_events / "current.ndjson",
        [
            _monitor_row(
                event_type="forager.feature_unavailable",
                seq=1,
                ts=1000,
                status="skipped",
                level="debug",
                pside="long",
                data={
                    "candidate_count": 30,
                    "volume_count": 2,
                    "log_range_count": 1,
                    "max_age_ms": 5000,
                    "fetch_budget": 3,
                    "unavailable": {
                        "count": 1,
                        "sample": ["OLD/USDT:USDT"],
                        "truncated": 0,
                    },
                },
            ),
            _monitor_row(
                event_type="forager.feature_unavailable",
                seq=2,
                ts=2000,
                status="skipped",
                level="debug",
                pside="long",
                data={
                    "candidate_count": 40,
                    "volume_count": 3,
                    "log_range_count": 2,
                    "max_age_ms": 7000,
                    "fetch_budget": 4,
                    "unavailable": {
                        "count": 2,
                        "sample": [
                            "AAVE/USDT:USDT",
                            "api_key=SHOULD_NOT_RENDER",
                        ],
                        "truncated": 0,
                    },
                },
            ),
        ],
    )
    _write_ndjson(
        gateio_events / "current.ndjson",
        [
            _monitor_row(
                event_type="forager.feature_unavailable",
                exchange="gateio",
                user="gateio_01",
                seq=1,
                ts=3000,
                status="skipped",
                level="debug",
                pside="short",
                data={
                    "candidate_count": 20,
                    "volume_count": 1,
                    "log_range_count": 0,
                    "max_age_ms": 9000,
                    "fetch_budget": 2,
                    "unavailable": {
                        "count": 1,
                        "sample": ["ARB/USDT:USDT"],
                        "truncated": 0,
                    },
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report, max_groups=1)
    brief = summarize_live_smoke_report_brief(report)
    projected = project_live_smoke_report_sections(report, ["forager_features"])

    health = report["forager_feature_health"]
    assert report["ok"] is True
    assert health["total"] == 3
    assert health["bots"] == 2
    assert health["event_types"] == {"forager.feature_unavailable": 3}
    assert health["latest_candidate_count_total"] == 60
    assert health["latest_volume_count_total"] == 4
    assert health["latest_log_range_count_total"] == 2
    assert health["latest_fetch_budget_total"] == 6
    assert health["latest_max_age_ms_max"] == 9000
    assert health["latest_unavailable_symbols"]["count"] == 3
    assert health["groups"][0]["bot"] == "gateio/gateio_01"
    assert health["groups"][1]["count"] == 2
    assert health["groups"][1]["latest_data"]["candidate_count"] == 40
    assert health["groups"][1]["latest_data"]["unavailable_symbols"] == {
        "count": 2,
        "sample": ["AAVE/USDT:USDT", "api_key=[redacted]"],
        "truncated": 0,
    }
    assert "SHOULD_NOT_RENDER" not in json.dumps(health)

    summary_health = summary["forager_feature_health"]
    assert summary_health["latest_candidate_count_total"] == 60
    assert summary_health["groups_truncated"] is True
    assert len(summary_health["groups"]) == 1
    assert brief["forager_features"] == {
        key: value
        for key, value in health.items()
        if key not in {"groups", "groups_truncated"}
    }
    assert projected["forager_feature_health"] == health
    assert "ema_readiness_health" not in projected


def test_live_smoke_report_summarizes_forager_eligibility_health(tmp_path):
    binance_events = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    gateio_events = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        binance_events / "current.ndjson",
        [
            _monitor_row(
                event_type="forager.eligibility_changed",
                seq=1,
                ts=1000,
                status="succeeded",
                level="info",
                data={
                    "source": "config_sources",
                    "list_kind": "approved_coins",
                    "operation": "added",
                    "changes": [
                        {
                            "pside": "long",
                            "count": 1,
                            "symbols": ["OLD/USDT:USDT"],
                        }
                    ],
                },
            ),
            _monitor_row(
                event_type="forager.eligibility_changed",
                seq=2,
                ts=2000,
                status="succeeded",
                level="info",
                data={
                    "source": "config_sources",
                    "list_kind": "approved_coins",
                    "operation": "added",
                    "changes": [
                        {
                            "pside": "long",
                            "count": 3,
                            "symbols": [
                                "AAVE/USDT:USDT",
                                "api_key=SHOULD_NOT_RENDER",
                            ],
                        },
                        {
                            "pside": "short",
                            "count": 2,
                            "symbols": ["ARB/USDT:USDT", "WLD/USDT:USDT"],
                        },
                    ],
                },
            ),
        ],
    )
    _write_ndjson(
        gateio_events / "current.ndjson",
        [
            _monitor_row(
                event_type="forager.eligibility_changed",
                exchange="gateio",
                user="gateio_01",
                seq=1,
                ts=3000,
                status="succeeded",
                level="info",
                data={
                    "source": "live_value",
                    "list_kind": "ignored_coins",
                    "operation": "removed",
                    "changes": [
                        {
                            "pside": "short",
                            "count": 1,
                            "symbols": ["ZEC/USDT:USDT"],
                        }
                    ],
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report, max_groups=1)
    brief = summarize_live_smoke_report_brief(report)
    projected = project_live_smoke_report_sections(report, ["forager_eligibility"])

    health = report["forager_eligibility_health"]
    assert report["ok"] is True
    assert health["total"] == 3
    assert health["bots"] == 2
    assert health["event_types"] == {"forager.eligibility_changed": 3}
    assert health["latest_changed_total"] == 6
    assert health["latest_by_list_kind"] == {
        "approved_coins": 5,
        "ignored_coins": 1,
    }
    assert health["latest_by_operation"] == {"added": 5, "removed": 1}
    assert health["latest_by_pside"] == {"long": 3, "short": 3}
    assert health["latest_by_source"] == {"config_sources": 5, "live_value": 1}
    assert health["latest_changed_symbols"]["count"] == 6
    assert health["groups"][0]["bot"] == "gateio/gateio_01"
    assert health["groups"][1]["count"] == 2
    assert health["groups"][1]["latest_data"]["changes"][0]["symbols"] == {
        "count": 3,
        "sample": ["AAVE/USDT:USDT", "api_key=[redacted]"],
        "truncated": 1,
    }
    assert "SHOULD_NOT_RENDER" not in json.dumps(health)

    summary_health = summary["forager_eligibility_health"]
    assert summary_health["latest_changed_total"] == 6
    assert summary_health["groups_truncated"] is True
    assert len(summary_health["groups"]) == 1
    assert brief["forager_eligibility"] == {
        key: value
        for key, value in health.items()
        if key not in {"groups", "groups_truncated"}
    }
    assert projected["forager_eligibility_health"] == health
    assert "forager_feature_health" not in projected


def test_live_smoke_report_accepts_registered_optional_section_when_absent(tmp_path):
    monitor_root = tmp_path / "monitor"
    _write_ndjson(
        monitor_root / "binance" / "binance_01" / "events" / "current.ndjson",
        [],
    )
    report = build_live_smoke_report(monitor_root, logs_root=None)

    for selector in (
        "forager_eligibility",
        "forager_eligibility_health",
        "forager_features",
        "forager_feature_health",
    ):
        projected = project_live_smoke_report_sections(report, [selector])

        assert projected["ok"] is True
        assert "forager_eligibility_health" not in projected
        assert "forager_feature_health" not in projected
        assert "staged_readiness_health" not in projected


def test_live_smoke_report_summarizes_exchange_config_refresh_health(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="exchange.config_refresh",
                seq=1,
                ts=1000,
                status="succeeded",
                level="debug",
                reason_code="exchange_config_refresh",
                ids={"cycle_id": "cy_cfg_1"},
                data={
                    "context": "maintain_hourly_cycle",
                    "operation": "init_markets",
                    "started_ms": 900,
                    "elapsed_ms": 100,
                },
            ),
            _monitor_row(
                event_type="exchange.config_refresh",
                seq=2,
                ts=2000,
                status="failed",
                level="warning",
                reason_code="exchange_config_refresh_failed",
                ids={"cycle_id": "cy_cfg_2"},
                data={
                    "context": "maintain_hourly_cycle",
                    "operation": "init_markets",
                    "started_ms": 1800,
                    "elapsed_ms": 200,
                    "error_type": "ExchangeError",
                    "error": "binanceusdm apiKey=supersecret code=-4084",
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    health = report["exchange_config_refresh_health"]
    assert health["total"] == 2
    assert health["succeeded"] == 1
    assert health["failed"] == 1
    assert health["failure_percent"] == 50.0
    assert health["bots"] == 1
    assert health["failed_bots"] == 1
    assert health["latest_failed_bots"] == 1
    assert health["recovered_bots"] == 0
    assert health["event_types"] == {"exchange.config_refresh": 2}
    assert health["statuses"] == {"succeeded": 1, "failed": 1}
    assert health["latest_statuses"] == {"failed": 1}
    assert health["groups"][0]["status"] == "failed"
    assert health["groups"][0]["latest_data"] == {
        "context": "maintain_hourly_cycle",
        "operation": "init_markets",
        "error_type": "ExchangeError",
        "elapsed_ms": 200,
        "started_ms": 1800,
    }
    rendered = json.dumps(health, sort_keys=True)
    assert "supersecret" not in rendered
    assert "apiKey" not in rendered
    assert "code=-4084" not in rendered

    assert summary["exchange_config_refresh_health"]["total"] == 2
    assert summary["exchange_config_refresh_health"]["statuses"] == {
        "succeeded": 1,
        "failed": 1,
    }
    assert brief["exchange_config_refresh"] == {
        "total": 2,
        "bots": 1,
        "succeeded": 1,
        "failed": 1,
        "failure_percent": 50.0,
        "failed_bots": 1,
        "latest_failed_bots": 1,
        "recovered_bots": 0,
        "latest_statuses": {"failed": 1},
        "event_types": {"exchange.config_refresh": 2},
    }


def test_live_smoke_report_marks_recovered_exchange_config_refresh_bot(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="exchange.config_refresh",
                seq=1,
                ts=1000,
                exchange="kucoin",
                user="kucoin_01",
                status="failed",
                reason_code="exchange_config_refresh_failed",
                data={
                    "operation": "init_markets",
                    "elapsed_ms": 33915,
                    "error_type": "RequestTimeout",
                },
            ),
            _monitor_row(
                event_type="exchange.config_refresh",
                seq=2,
                ts=2000,
                exchange="kucoin",
                user="kucoin_01",
                status="succeeded",
                reason_code="exchange_config_refresh",
                data={"operation": "init_markets", "elapsed_ms": 6331},
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    health = report["exchange_config_refresh_health"]
    brief = summarize_live_smoke_report_brief(report)["exchange_config_refresh"]

    assert health["failed"] == 1
    assert health["failed_bots"] == 1
    assert health["latest_statuses"] == {"succeeded": 1}
    assert health["latest_failed_bots"] == 0
    assert health["recovered_bots"] == 1
    assert brief["latest_statuses"] == {"succeeded": 1}
    assert brief["latest_failed_bots"] == 0
    assert brief["recovered_bots"] == 1


def test_live_smoke_report_summarizes_event_pipeline_health(tmp_path):
    events_dir = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="health.summary",
                seq=1,
                ts=1000,
                level="debug",
                reason_code="periodic_health_summary",
                ids={"cycle_id": "cy_health_1"},
                data={
                    "event_queue_depth": 1,
                    "event_queue_maxsize": 5000,
                    "event_queue_unfinished_tasks": 2,
                    "event_dropped_total": 0,
                    "event_drop_counts": {},
                    "event_sink_error_total": 0,
                    "event_sink_error_counts": {},
                    "event_degraded_count": 0,
                    "event_pipeline_stopping": False,
                    "event_pipeline_worker_alive": True,
                },
            ),
            _monitor_row(
                event_type="health.summary",
                seq=2,
                ts=2000,
                level="debug",
                reason_code="periodic_health_summary",
                ids={"cycle_id": "cy_health_2"},
                data={
                    "event_queue_depth": 3,
                    "event_queue_maxsize": 5000,
                    "event_queue_unfinished_tasks": 4,
                    "event_dropped_total": 2,
                    "event_drop_counts": {"health.summary": 2},
                    "event_sink_error_total": 1,
                    "event_sink_error_counts": {"monitor": 1},
                    "event_degraded_count": 3,
                    "event_pipeline_stopping": True,
                    "event_pipeline_worker_alive": False,
                },
            ),
            _monitor_row(
                event_type="health.summary",
                seq=3,
                ts=3000,
                level="debug",
                reason_code="periodic_health_summary",
                ids={"cycle_id": "cy_ignored"},
                data={"process_rss_mb": 125},
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    health = report["event_pipeline_health"]
    assert health["total"] == 2
    assert health["bots"] == 1
    assert health["latest_queue_depth_total"] == 3
    assert health["latest_queue_unfinished_total"] == 4
    assert health["latest_dropped_total"] == 2
    assert health["latest_sink_error_total"] == 1
    assert health["latest_degraded_total"] == 3
    assert health["latest_worker_not_alive_count"] == 1
    assert health["latest_stopping_count"] == 1
    assert health["event_types"] == {"health.summary": 2}
    assert health["groups"][0]["latest_ids"] == {"cycle_id": "cy_health_2"}
    assert health["groups"][0]["latest_drop_counts"] == {"health.summary": 2}
    assert health["groups"][0]["latest_sink_error_counts"] == {"monitor": 1}
    assert health["groups"][0]["latest_worker_alive"] is False
    assert health["groups"][0]["latest_pipeline_stopping"] is True
    assert health["integrity"] == {
        "ok": False,
        "attention": True,
        "attention_count": 3,
        "source_counts": {
            "drops": 2,
            "sink_errors": 1,
            "unexpectedly_dead_workers": 0,
            "total": 3,
        },
    }
    assert report["ok"] is True
    assert report["hard_failures"] == 0
    assert summary["event_pipeline_health"]["total"] == 2
    assert summary["event_pipeline_health"]["groups"][0]["latest_ids"] == {
        "cycle_id": "cy_health_2"
    }
    assert summary["event_pipeline_health"]["integrity"] == health["integrity"]
    assert brief["event_pipeline"] == {
        "total": 2,
        "bots": 1,
        "latest_queue_depth_total": 3,
        "latest_queue_unfinished_total": 4,
        "latest_dropped_total": 2,
        "latest_sink_error_total": 1,
        "latest_degraded_total": 3,
        "latest_worker_not_alive_count": 1,
        "latest_stopping_count": 1,
        "integrity": health["integrity"],
        "event_types": {"health.summary": 2},
    }


def test_live_smoke_report_summarizes_resource_pressure(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke_report_module, "utc_ms", lambda: 5000)
    okx_events = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    gateio_events = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        okx_events / "current.ndjson",
        [
            _monitor_row(
                event_type="health.summary",
                exchange="okx",
                user="okx_01",
                seq=1,
                ts=1000,
                level="debug",
                reason_code="periodic_health_summary",
                ids={"cycle_id": "okx_old"},
                data={
                    "cpu_percent": 5.5,
                    "memory_percent": 10.25,
                    "rss_bytes": 1000,
                    "open_fds": 11,
                    "loadavg_1m": 0.25,
                },
            ),
            _monitor_row(
                event_type="health.summary",
                exchange="okx",
                user="okx_01",
                seq=2,
                ts=2000,
                level="debug",
                reason_code="periodic_health_summary",
                ids={"cycle_id": "okx_latest"},
                data={
                    "cpu_percent": 12.25,
                    "memory_percent": 11.5,
                    "rss_bytes": 1500,
                    "system_memory_total_bytes": 16_000,
                    "system_memory_available_bytes": 8_000,
                    "system_memory_percent": 50.0,
                    "swap_total_bytes": 4_000,
                    "swap_used_bytes": 1_000,
                    "swap_percent": 25.0,
                    "open_fds": 13,
                    "loadavg_1m": 0.75,
                    "loadavg_5m": 0.5,
                    "loadavg_15m": 0.4,
                    "health_summary_lag_ms": 2500,
                },
            ),
            _monitor_row(
                event_type="health.summary",
                exchange="okx",
                user="okx_01",
                seq=3,
                ts=3000,
                level="debug",
                reason_code="periodic_health_summary",
                ids={"cycle_id": "okx_ignored"},
                data={"event_queue_depth": 1},
            ),
        ],
    )
    _write_ndjson(
        gateio_events / "current.ndjson",
        [
            _monitor_row(
                event_type="health.summary",
                exchange="gateio",
                user="gateio_01",
                seq=4,
                ts=1500,
                level="debug",
                reason_code="periodic_health_summary",
                ids={"cycle_id": "gateio_latest"},
                data={
                    "memory_percent": 7.5,
                    "rss_bytes": 2000,
                    "system_memory_total_bytes": 16_000,
                    "system_memory_available_bytes": 8_500,
                    "system_memory_percent": 45.0,
                    "swap_total_bytes": 4_000,
                    "swap_used_bytes": 400,
                    "swap_percent": 10.0,
                    "open_fds": 9,
                    "loadavg_1m": 0.5,
                    "health_summary_lag_ms": 500,
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report, max_groups=1)
    brief = summarize_live_smoke_report_brief(report)
    section = project_live_smoke_report_sections(report, ["resources"])

    resource = report["resource_pressure"]
    assert resource["total"] == 3
    assert resource["bots"] == 2
    assert resource["event_types"] == {"health.summary": 3}
    assert resource["latest_cpu_percent_max"] == 12.25
    assert resource["latest_cpu_reporting_bots"] == 1
    assert resource["latest_memory_percent_max"] == 11.5
    assert resource["latest_memory_reporting_bots"] == 2
    assert resource["latest_system_memory_percent_max"] == 50.0
    assert resource["latest_system_memory_reporting_bots"] == 2
    assert resource["latest_system_memory_available_bytes_min"] == 8000
    assert resource["latest_swap_percent_max"] == 25.0
    assert resource["latest_swap_reporting_bots"] == 2
    assert resource["latest_rss_bytes_total"] == 3500
    assert resource["latest_rss_reporting_bots"] == 2
    assert resource["latest_open_fds_total"] == 22
    assert resource["latest_open_fds_reporting_bots"] == 2
    assert resource["latest_loadavg_1m_max"] == 0.75
    assert resource["latest_health_summary_lag_ms_max"] == 2500
    assert resource["latest_health_summary_lag_reporting_bots"] == 2
    assert resource["latest_event_age_ms_max"] == 3500
    assert resource["latest_event_age_reporting_bots"] == 2
    assert [group["bot"] for group in resource["groups"]] == [
        "okx/okx_01",
        "gateio/gateio_01",
    ]
    assert resource["groups"][0]["latest_ids"] == {"cycle_id": "okx_latest"}
    assert resource["groups"][0]["latest_event_age_ms"] == 3000
    assert resource["groups"][0]["latest_values"] == {
        "cpu_percent": 12.25,
        "memory_percent": 11.5,
        "rss_bytes": 1500,
        "system_memory_total_bytes": 16000,
        "system_memory_available_bytes": 8000,
        "system_memory_percent": 50.0,
        "swap_total_bytes": 4000,
        "swap_used_bytes": 1000,
        "swap_percent": 25.0,
        "open_fds": 13,
        "loadavg_1m": 0.75,
        "loadavg_5m": 0.5,
        "loadavg_15m": 0.4,
        "health_summary_lag_ms": 2500,
    }
    assert summary["resource_pressure"]["total"] == 3
    assert summary["resource_pressure"]["groups_truncated"] is True
    assert summary["resource_pressure"]["groups"][0]["bot"] == "okx/okx_01"
    assert summary["resource_pressure"]["groups"][0]["latest_event_age_ms"] == 3000
    assert brief["resource_pressure"] == {
        "total": 3,
        "bots": 2,
        "latest_cpu_percent_max": 12.25,
        "latest_cpu_reporting_bots": 1,
        "latest_memory_percent_max": 11.5,
        "latest_memory_reporting_bots": 2,
        "latest_system_memory_percent_max": 50.0,
        "latest_system_memory_reporting_bots": 2,
        "latest_system_memory_available_bytes_min": 8000,
        "latest_swap_percent_max": 25.0,
        "latest_swap_reporting_bots": 2,
        "latest_rss_bytes_total": 3500,
        "latest_rss_reporting_bots": 2,
        "latest_open_fds_total": 22,
        "latest_open_fds_reporting_bots": 2,
        "latest_loadavg_1m_max": 0.75,
        "latest_health_summary_lag_ms_max": 2500,
        "latest_health_summary_lag_reporting_bots": 2,
        "latest_event_age_ms_max": 3500,
        "latest_event_age_reporting_bots": 2,
        "event_types": {"health.summary": 3},
    }
    assert "resource_pressure" in section
    assert "resource_pressure" in available_live_smoke_report_sections(report)


def test_live_smoke_report_resource_pressure_brief_keeps_missing_min_as_null(tmp_path):
    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    brief = summarize_live_smoke_report_brief(report)

    pressure = report["resource_pressure"]
    assert pressure["total"] == 0
    assert "latest_system_memory_available_bytes_min" not in pressure
    assert "latest_event_age_ms_max" not in pressure
    assert (
        brief["resource_pressure"]["latest_system_memory_available_bytes_min"] is None
    )
    assert brief["resource_pressure"]["latest_event_age_ms_max"] is None
    assert brief["resource_pressure"]["latest_event_age_reporting_bots"] == 0


def test_live_smoke_report_event_pipeline_health_aggregates_multi_bot_queue_overflow(
    tmp_path,
):
    okx_events = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    gateio_events = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        okx_events / "current.ndjson",
        [
            _monitor_row(
                event_type="health.summary",
                exchange="okx",
                user="okx_01",
                seq=1,
                ts=1000,
                level="debug",
                reason_code="periodic_health_summary",
                ids={"cycle_id": "okx_old"},
                data={
                    "event_queue_depth": 4,
                    "event_queue_unfinished_tasks": 5,
                    "event_dropped_total": 1,
                    "event_drop_counts": {"order.created": 1},
                    "event_sink_error_total": 0,
                    "event_degraded_count": 1,
                    "event_pipeline_stopping": False,
                    "event_pipeline_worker_alive": True,
                },
            ),
            _monitor_row(
                event_type="health.summary",
                exchange="okx",
                user="okx_01",
                seq=2,
                ts=2000,
                level="debug",
                reason_code="periodic_health_summary",
                ids={"cycle_id": "okx_latest"},
                data={
                    "event_queue_depth": 8,
                    "event_queue_unfinished_tasks": 9,
                    "event_dropped_total": 7,
                    "event_drop_counts": {"order.created": 5, "health.summary": 2},
                    "event_sink_error_total": 1,
                    "event_sink_error_counts": {"monitor": 1},
                    "event_degraded_count": 2,
                    "event_pipeline_stopping": False,
                    "event_pipeline_worker_alive": True,
                },
            ),
        ],
    )
    _write_ndjson(
        gateio_events / "current.ndjson",
        [
            _monitor_row(
                event_type="health.summary",
                exchange="gateio",
                user="gateio_01",
                seq=3,
                ts=1500,
                level="debug",
                reason_code="periodic_health_summary",
                ids={"cycle_id": "gateio_latest"},
                data={
                    "event_queue_depth": 3,
                    "event_queue_unfinished_tasks": 4,
                    "event_dropped_total": 0,
                    "event_sink_error_total": 2,
                    "event_sink_error_counts": {"structured": 2},
                    "event_degraded_count": 4,
                    "event_pipeline_stopping": True,
                    "event_pipeline_worker_alive": False,
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report, max_groups=1)
    brief = summarize_live_smoke_report_brief(report)

    health = report["event_pipeline_health"]
    assert health["total"] == 3
    assert health["bots"] == 2
    assert health["latest_queue_depth_total"] == 11
    assert health["latest_queue_unfinished_total"] == 13
    assert health["latest_dropped_total"] == 7
    assert health["latest_sink_error_total"] == 3
    assert health["latest_degraded_total"] == 6
    assert health["latest_worker_not_alive_count"] == 1
    assert health["latest_stopping_count"] == 1
    assert [group["bot"] for group in health["groups"]] == [
        "okx/okx_01",
        "gateio/gateio_01",
    ]
    assert health["groups"][0]["latest_ids"] == {"cycle_id": "okx_latest"}
    assert health["groups"][0]["latest_drop_counts"] == {
        "health.summary": 2,
        "order.created": 5,
    }
    assert health["groups"][1]["latest_sink_error_counts"] == {"structured": 2}
    assert health["integrity"] == {
        "ok": False,
        "attention": True,
        "attention_count": 10,
        "source_counts": {
            "drops": 7,
            "sink_errors": 3,
            "unexpectedly_dead_workers": 0,
            "total": 10,
        },
    }
    assert report["ok"] is True
    assert report["attention"] is False
    assert summary["event_pipeline_health"]["total"] == 3
    assert summary["event_pipeline_health"]["groups_truncated"] is True
    assert summary["event_pipeline_health"]["groups"][0]["bot"] == "okx/okx_01"
    assert summary["event_pipeline_health"]["integrity"] == health["integrity"]
    assert brief["event_pipeline"] == {
        "total": 3,
        "bots": 2,
        "latest_queue_depth_total": 11,
        "latest_queue_unfinished_total": 13,
        "latest_dropped_total": 7,
        "latest_sink_error_total": 3,
        "latest_degraded_total": 6,
        "latest_worker_not_alive_count": 1,
        "latest_stopping_count": 1,
        "integrity": health["integrity"],
        "event_types": {"health.summary": 3},
    }


def test_live_smoke_report_event_pipeline_integrity_is_diagnostic_only(tmp_path):
    events_dir = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="health.summary",
                seq=1,
                ts=1000,
                level="debug",
                reason_code="periodic_health_summary",
                data={
                    "event_dropped_total": 4,
                    "event_sink_error_total": 3,
                    "event_degraded_count": 99,
                    "event_pipeline_stopping": False,
                    "event_pipeline_worker_alive": False,
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    section = project_live_smoke_report_sections(report, ["event_pipeline"])

    expected = {
        "ok": False,
        "attention": True,
        "attention_count": 8,
        "source_counts": {
            "drops": 4,
            "sink_errors": 3,
            "unexpectedly_dead_workers": 1,
            "total": 8,
        },
    }
    assert report["event_pipeline_health"]["integrity"] == expected
    assert summary["event_pipeline_health"]["integrity"] == expected
    assert brief["event_pipeline"]["integrity"] == expected
    assert section["event_pipeline_health"]["integrity"] == expected
    assert report["ok"] is True
    assert report["attention"] is False
    assert report["attention_sources"] == {
        "problem_events": 0,
        "log_attention_matches": 0,
        "dropped_unparsed_attention_matches": 0,
        "total": 0,
    }


def test_live_smoke_report_event_pipeline_integrity_ignores_orderly_shutdown_worker(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="health.summary",
                seq=1,
                ts=1000,
                level="debug",
                reason_code="periodic_health_summary",
                data={
                    "event_pipeline_stopping": True,
                    "event_pipeline_worker_alive": False,
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["event_pipeline_health"]["integrity"] == {
        "ok": True,
        "attention": False,
        "attention_count": 0,
        "source_counts": {
            "drops": 0,
            "sink_errors": 0,
            "unexpectedly_dead_workers": 0,
            "total": 0,
        },
    }
    assert report["ok"] is True
    assert report["attention"] is False


def test_live_smoke_report_event_pipeline_integrity_without_pipeline_evidence_is_neutral(
    tmp_path,
):
    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["event_pipeline_health"]["integrity"] == {
        "ok": True,
        "attention": False,
        "attention_count": 0,
        "source_counts": {
            "drops": 0,
            "sink_errors": 0,
            "unexpectedly_dead_workers": 0,
            "total": 0,
        },
    }


def test_live_smoke_report_projects_multi_bot_event_pipeline_timing(tmp_path):
    okx_events = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    gateio_events = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        okx_events / "current.ndjson",
        [
            _monitor_row(
                event_type="health.summary",
                exchange="okx",
                user="okx_01",
                seq=0,
                ts=1000,
                data={
                    "event_monitor_publisher_retention_inventory_ms_total": 99.0,
                    "event_monitor_publisher_retention_inventory_ms_max": 98.0,
                    "event_monitor_publisher_retention_thread_cpu_ms_total": 97.0,
                    "event_monitor_publisher_retention_thread_cpu_ms_max": 96.0,
                    "event_monitor_publisher_retention_non_cpu_ms_total": 95.0,
                    "event_monitor_publisher_retention_non_cpu_ms_max": 94.0,
                    "event_monitor_publisher_retention_age_filter_ms_total": 97.5,
                    "event_monitor_publisher_retention_age_filter_ms_max": 96.5,
                    "event_monitor_publisher_retention_cap_prune_ms_total": 95.5,
                    "event_monitor_publisher_retention_cap_prune_ms_max": 94.5,
                    "event_monitor_publisher_retention_age_unlink_ms_total": 97.0,
                    "event_monitor_publisher_retention_age_unlink_ms_max": 96.0,
                    "event_monitor_publisher_retention_cap_unlink_ms_total": 95.0,
                    "event_monitor_publisher_retention_cap_unlink_ms_max": 94.0,
                    "event_monitor_publisher_retention_inventory_entries_visited": 93,
                    "event_monitor_publisher_retention_inventory_candidates": 92,
                    "event_monitor_publisher_retention_age_deleted": 91,
                    "event_monitor_publisher_retention_cap_deleted": 90,
                },
            ),
            _monitor_row(
                event_type="health.summary",
                exchange="okx",
                user="okx_01",
                seq=1,
                ts=2000,
                data={
                    "event_pipeline_timing_window_ms": 1250.0,
                    "event_pipeline_processed_count": 8,
                    "event_queue_wait_ms_total": 12.5,
                    "event_queue_wait_ms_max": 8.5,
                    "event_worker_service_ms_total": 20.25,
                    "event_worker_service_ms_max": 15.5,
                    "event_structured_sink_write_count": 8,
                    "event_structured_sink_service_ms_total": 12.0,
                    "event_structured_sink_service_ms_max": 7.0,
                    "event_monitor_sink_write_count": 8,
                    "event_monitor_sink_service_ms_total": 8.0,
                    "event_monitor_sink_service_ms_max": 4.0,
                    "event_monitor_prepare_ms_total": 1.0,
                    "event_monitor_prepare_ms_max": 0.4,
                    "event_monitor_publisher_lock_wait_ms_total": 0.5,
                    "event_monitor_publisher_lock_wait_ms_max": 0.3,
                    "event_monitor_publisher_rotation_ms_total": 0.6,
                    "event_monitor_publisher_rotation_ms_max": 0.4,
                    "event_monitor_publisher_persist_ms_total": 4.0,
                    "event_monitor_publisher_persist_ms_max": 2.0,
                    "event_monitor_publisher_maintenance_ms_total": 2.5,
                    "event_monitor_publisher_maintenance_ms_max": 1.5,
                    "event_monitor_publisher_manifest_checkpoint_count": 2,
                    "event_monitor_publisher_manifest_checkpoint_ms_total": 0.5,
                    "event_monitor_publisher_manifest_checkpoint_ms_max": 0.3,
                    "event_monitor_publisher_retention_run_count": 3,
                    "event_monitor_publisher_retention_ms_total": 1.0,
                    "event_monitor_publisher_retention_ms_max": 0.6,
                    "event_monitor_publisher_retention_thread_cpu_ms_total": 0.4,
                    "event_monitor_publisher_retention_thread_cpu_ms_max": 0.25,
                    "event_monitor_publisher_retention_non_cpu_ms_total": 0.6,
                    "event_monitor_publisher_retention_non_cpu_ms_max": 0.35,
                    "event_monitor_publisher_retention_inventory_ms_total": 1.7,
                    "event_monitor_publisher_retention_inventory_ms_max": 1.1,
                    "event_monitor_publisher_retention_age_filter_ms_total": 1.2,
                    "event_monitor_publisher_retention_age_filter_ms_max": 0.9,
                    "event_monitor_publisher_retention_cap_prune_ms_total": 1.0,
                    "event_monitor_publisher_retention_cap_prune_ms_max": 0.7,
                    "event_monitor_publisher_retention_age_unlink_ms_total": 0.8,
                    "event_monitor_publisher_retention_age_unlink_ms_max": 0.5,
                    "event_monitor_publisher_retention_cap_unlink_ms_total": 0.9,
                    "event_monitor_publisher_retention_cap_unlink_ms_max": 0.6,
                    "event_monitor_publisher_retention_inventory_entries_visited": 21,
                    "event_monitor_publisher_retention_inventory_candidates": 8,
                    "event_monitor_publisher_retention_age_deleted": 3,
                    "event_monitor_publisher_retention_cap_deleted": 2,
                },
            ),
        ],
    )
    _write_ndjson(
        gateio_events / "current.ndjson",
        [
            _monitor_row(
                event_type="health.summary",
                exchange="gateio",
                user="gateio_01",
                seq=2,
                ts=1500,
                data={
                    "event_pipeline_timing_window_ms": 900.0,
                    "event_pipeline_processed_count": 3,
                    "event_queue_wait_ms_total": 6.5,
                    "event_queue_wait_ms_max": 6.5,
                    "event_worker_service_ms_total": 7.75,
                    "event_worker_service_ms_max": 7.75,
                    "event_structured_sink_write_count": 3,
                    "event_structured_sink_service_ms_total": 4.0,
                    "event_structured_sink_service_ms_max": 3.0,
                    "event_monitor_sink_write_count": 3,
                    "event_monitor_sink_service_ms_total": 2.0,
                    "event_monitor_sink_service_ms_max": 2.0,
                    "event_monitor_prepare_ms_total": 0.3,
                    "event_monitor_prepare_ms_max": 0.3,
                    "event_monitor_publisher_lock_wait_ms_total": 0.2,
                    "event_monitor_publisher_lock_wait_ms_max": 0.2,
                    "event_monitor_publisher_rotation_ms_total": 0.4,
                    "event_monitor_publisher_rotation_ms_max": 0.4,
                    "event_monitor_publisher_persist_ms_total": 0.7,
                    "event_monitor_publisher_persist_ms_max": 0.7,
                    "event_monitor_publisher_maintenance_ms_total": 0.4,
                    "event_monitor_publisher_maintenance_ms_max": 0.4,
                    "event_monitor_publisher_manifest_checkpoint_count": 1,
                    "event_monitor_publisher_manifest_checkpoint_ms_total": 0.1,
                    "event_monitor_publisher_manifest_checkpoint_ms_max": 0.1,
                    "event_monitor_publisher_retention_run_count": 1,
                    "event_monitor_publisher_retention_ms_total": 0.2,
                    "event_monitor_publisher_retention_ms_max": 0.2,
                    "event_monitor_publisher_retention_thread_cpu_ms_total": 0.05,
                    "event_monitor_publisher_retention_thread_cpu_ms_max": 0.04,
                    "event_monitor_publisher_retention_non_cpu_ms_total": 0.15,
                    "event_monitor_publisher_retention_non_cpu_ms_max": 0.16,
                    "event_monitor_publisher_retention_inventory_ms_total": 0.4,
                    "event_monitor_publisher_retention_inventory_ms_max": 0.25,
                    "event_monitor_publisher_retention_age_filter_ms_total": 0.35,
                    "event_monitor_publisher_retention_age_filter_ms_max": 0.24,
                    "event_monitor_publisher_retention_cap_prune_ms_total": 0.45,
                    "event_monitor_publisher_retention_cap_prune_ms_max": 0.3,
                    "event_monitor_publisher_retention_age_unlink_ms_total": 0.3,
                    "event_monitor_publisher_retention_age_unlink_ms_max": 0.2,
                    "event_monitor_publisher_retention_cap_unlink_ms_total": 0.5,
                    "event_monitor_publisher_retention_cap_unlink_ms_max": 0.35,
                    "event_monitor_publisher_retention_inventory_entries_visited": 9,
                    "event_monitor_publisher_retention_inventory_candidates": 4,
                    "event_monitor_publisher_retention_age_deleted": 1,
                    "event_monitor_publisher_retention_cap_deleted": 0,
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    health = report["event_pipeline_health"]

    groups = {group["bot"]: group for group in health["groups"]}
    assert groups["okx/okx_01"].get("latest_processed_count") == 8
    assert groups["okx/okx_01"].get("latest_queue_wait_ms_max") == 8.5
    assert groups["gateio/gateio_01"].get("latest_worker_service_ms_max") == 7.75
    assert groups["okx/okx_01"].get("latest_structured_sink_write_count") == 8
    assert groups["gateio/gateio_01"].get("latest_monitor_sink_service_ms_max") == 2
    assert groups["okx/okx_01"].get("latest_monitor_publisher_persist_ms_max") == 2
    assert (
        groups["okx/okx_01"].get("latest_monitor_publisher_manifest_checkpoint_count")
        == 2
    )
    assert (
        groups["gateio/gateio_01"].get("latest_monitor_publisher_retention_run_count")
        == 1
    )
    retention_group_fields = (
        "latest_monitor_publisher_retention_thread_cpu_ms_total",
        "latest_monitor_publisher_retention_thread_cpu_ms_max",
        "latest_monitor_publisher_retention_non_cpu_ms_total",
        "latest_monitor_publisher_retention_non_cpu_ms_max",
        "latest_monitor_publisher_retention_inventory_ms_total",
        "latest_monitor_publisher_retention_inventory_ms_max",
        "latest_monitor_publisher_retention_age_filter_ms_total",
        "latest_monitor_publisher_retention_age_filter_ms_max",
        "latest_monitor_publisher_retention_cap_prune_ms_total",
        "latest_monitor_publisher_retention_cap_prune_ms_max",
        "latest_monitor_publisher_retention_age_unlink_ms_total",
        "latest_monitor_publisher_retention_age_unlink_ms_max",
        "latest_monitor_publisher_retention_cap_unlink_ms_total",
        "latest_monitor_publisher_retention_cap_unlink_ms_max",
        "latest_monitor_publisher_retention_inventory_entries_visited",
        "latest_monitor_publisher_retention_inventory_candidates",
        "latest_monitor_publisher_retention_age_deleted",
        "latest_monitor_publisher_retention_cap_deleted",
    )
    assert {key: groups["okx/okx_01"][key] for key in retention_group_fields} == {
        "latest_monitor_publisher_retention_thread_cpu_ms_total": 0.4,
        "latest_monitor_publisher_retention_thread_cpu_ms_max": 0.25,
        "latest_monitor_publisher_retention_non_cpu_ms_total": 0.6,
        "latest_monitor_publisher_retention_non_cpu_ms_max": 0.35,
        "latest_monitor_publisher_retention_inventory_ms_total": 1.7,
        "latest_monitor_publisher_retention_inventory_ms_max": 1.1,
        "latest_monitor_publisher_retention_age_filter_ms_total": 1.2,
        "latest_monitor_publisher_retention_age_filter_ms_max": 0.9,
        "latest_monitor_publisher_retention_cap_prune_ms_total": 1.0,
        "latest_monitor_publisher_retention_cap_prune_ms_max": 0.7,
        "latest_monitor_publisher_retention_age_unlink_ms_total": 0.8,
        "latest_monitor_publisher_retention_age_unlink_ms_max": 0.5,
        "latest_monitor_publisher_retention_cap_unlink_ms_total": 0.9,
        "latest_monitor_publisher_retention_cap_unlink_ms_max": 0.6,
        "latest_monitor_publisher_retention_inventory_entries_visited": 21,
        "latest_monitor_publisher_retention_inventory_candidates": 8,
        "latest_monitor_publisher_retention_age_deleted": 3,
        "latest_monitor_publisher_retention_cap_deleted": 2,
    }
    assert {key: groups["gateio/gateio_01"][key] for key in retention_group_fields} == {
        "latest_monitor_publisher_retention_thread_cpu_ms_total": 0.05,
        "latest_monitor_publisher_retention_thread_cpu_ms_max": 0.04,
        "latest_monitor_publisher_retention_non_cpu_ms_total": 0.15,
        "latest_monitor_publisher_retention_non_cpu_ms_max": 0.16,
        "latest_monitor_publisher_retention_inventory_ms_total": 0.4,
        "latest_monitor_publisher_retention_inventory_ms_max": 0.25,
        "latest_monitor_publisher_retention_age_filter_ms_total": 0.35,
        "latest_monitor_publisher_retention_age_filter_ms_max": 0.24,
        "latest_monitor_publisher_retention_cap_prune_ms_total": 0.45,
        "latest_monitor_publisher_retention_cap_prune_ms_max": 0.3,
        "latest_monitor_publisher_retention_age_unlink_ms_total": 0.3,
        "latest_monitor_publisher_retention_age_unlink_ms_max": 0.2,
        "latest_monitor_publisher_retention_cap_unlink_ms_total": 0.5,
        "latest_monitor_publisher_retention_cap_unlink_ms_max": 0.35,
        "latest_monitor_publisher_retention_inventory_entries_visited": 9,
        "latest_monitor_publisher_retention_inventory_candidates": 4,
        "latest_monitor_publisher_retention_age_deleted": 1,
        "latest_monitor_publisher_retention_cap_deleted": 0,
    }
    expected = {
        "latest_processed_total": 11,
        "latest_timing_window_ms_max": 1250,
        "latest_queue_wait_ms_total_sum": 19,
        "latest_queue_wait_ms_max": 8.5,
        "latest_worker_service_ms_total_sum": 28,
        "latest_worker_service_ms_max": 15.5,
        "latest_structured_sink_write_count_sum": 11,
        "latest_structured_sink_service_ms_total_sum": 16,
        "latest_structured_sink_service_ms_max": 7,
        "latest_monitor_sink_write_count_sum": 11,
        "latest_monitor_sink_service_ms_total_sum": 10,
        "latest_monitor_sink_service_ms_max": 4,
        "latest_monitor_prepare_ms_total_sum": 1.3,
        "latest_monitor_prepare_ms_max": 0.4,
        "latest_monitor_publisher_lock_wait_ms_total_sum": 0.7,
        "latest_monitor_publisher_lock_wait_ms_max": 0.3,
        "latest_monitor_publisher_rotation_ms_total_sum": 1,
        "latest_monitor_publisher_rotation_ms_max": 0.4,
        "latest_monitor_publisher_persist_ms_total_sum": 4.7,
        "latest_monitor_publisher_persist_ms_max": 2,
        "latest_monitor_publisher_maintenance_ms_total_sum": 2.9,
        "latest_monitor_publisher_maintenance_ms_max": 1.5,
        "latest_monitor_publisher_manifest_checkpoint_count_sum": 3,
        "latest_monitor_publisher_manifest_checkpoint_ms_total_sum": 0.6,
        "latest_monitor_publisher_manifest_checkpoint_ms_max": 0.3,
        "latest_monitor_publisher_retention_run_count_sum": 4,
        "latest_monitor_publisher_retention_ms_total_sum": 1.2,
        "latest_monitor_publisher_retention_ms_max": 0.6,
        "latest_monitor_publisher_retention_thread_cpu_ms_total_sum": 0.45,
        "latest_monitor_publisher_retention_thread_cpu_ms_max": 0.25,
        "latest_monitor_publisher_retention_non_cpu_ms_total_sum": 0.75,
        "latest_monitor_publisher_retention_non_cpu_ms_max": 0.35,
        "latest_monitor_publisher_retention_inventory_ms_total_sum": 2.1,
        "latest_monitor_publisher_retention_inventory_ms_max": 1.1,
        "latest_monitor_publisher_retention_age_filter_ms_total_sum": 1.55,
        "latest_monitor_publisher_retention_age_filter_ms_max": 0.9,
        "latest_monitor_publisher_retention_cap_prune_ms_total_sum": 1.45,
        "latest_monitor_publisher_retention_cap_prune_ms_max": 0.7,
        "latest_monitor_publisher_retention_age_unlink_ms_total_sum": 1.1,
        "latest_monitor_publisher_retention_age_unlink_ms_max": 0.5,
        "latest_monitor_publisher_retention_cap_unlink_ms_total_sum": 1.4,
        "latest_monitor_publisher_retention_cap_unlink_ms_max": 0.6,
        "latest_monitor_publisher_retention_inventory_entries_visited_sum": 30,
        "latest_monitor_publisher_retention_inventory_candidates_sum": 12,
        "latest_monitor_publisher_retention_age_deleted_sum": 4,
        "latest_monitor_publisher_retention_cap_deleted_sum": 2,
    }
    assert {key: health[key] for key in expected} == expected
    assert {key: summary["event_pipeline_health"][key] for key in expected} == expected
    assert {key: brief["event_pipeline"][key] for key in expected} == expected
    assert report["ok"] is True
    assert report["attention"] is False


def test_live_smoke_report_omits_missing_monitor_maintenance_attribution(tmp_path):
    events_dir = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="health.summary",
                exchange="okx",
                user="okx_01",
                seq=0,
                ts=1000,
                data={
                    "event_monitor_publisher_retention_inventory_ms_total": 9.0,
                    "event_monitor_publisher_retention_inventory_ms_max": 8.0,
                    "event_monitor_publisher_retention_age_filter_ms_total": 7.5,
                    "event_monitor_publisher_retention_age_filter_ms_max": 6.5,
                    "event_monitor_publisher_retention_cap_prune_ms_total": 5.5,
                    "event_monitor_publisher_retention_cap_prune_ms_max": 4.5,
                    "event_monitor_publisher_retention_age_unlink_ms_total": 7.0,
                    "event_monitor_publisher_retention_age_unlink_ms_max": 6.0,
                    "event_monitor_publisher_retention_cap_unlink_ms_total": 5.0,
                    "event_monitor_publisher_retention_cap_unlink_ms_max": 4.0,
                    "event_monitor_publisher_retention_inventory_entries_visited": 3,
                    "event_monitor_publisher_retention_inventory_candidates": 2,
                    "event_monitor_publisher_retention_age_deleted": 1,
                    "event_monitor_publisher_retention_cap_deleted": 1,
                },
            ),
            _monitor_row(
                event_type="health.summary",
                exchange="okx",
                user="okx_01",
                seq=1,
                ts=2000,
                data={
                    "event_pipeline_processed_count": 3,
                    "event_monitor_publisher_maintenance_ms_total": 2.5,
                    "event_monitor_publisher_maintenance_ms_max": 1.5,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    health = report["event_pipeline_health"]
    group = health["groups"][0]
    new_prefixes = (
        "latest_monitor_publisher_manifest_checkpoint",
        "latest_monitor_publisher_retention",
    )

    assert not any(key.startswith(new_prefixes) for key in group)
    assert not any(key.startswith(new_prefixes) for key in health)
    assert not any(
        key.startswith(new_prefixes) for key in summary["event_pipeline_health"]
    )
    assert not any(key.startswith(new_prefixes) for key in brief["event_pipeline"])


def test_live_smoke_report_problem_events_include_cycle_degraded_details(tmp_path):
    events_dir = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.degraded",
                seq=1,
                ts=1000,
                status="degraded",
                level="debug",
                reason_code="staged_execution_not_ready",
                ids={"cycle_id": "cy_blocked"},
                data={
                    "details": {
                        "context": "market snapshot refresh",
                        "missing": ["completed_candles"],
                        "required": ["positions", "balance"],
                        "invalid": {
                            "auth": "api_key=SECRET&signature=SIG",
                        },
                    },
                    "timings_ms": {"market_state": 112},
                    "authoritative_epoch": 9,
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    event = report["problem_events"][0]
    assert event["event_type"] == "cycle.degraded"
    assert event["latest_data"] == {
        "authoritative_epoch": 9,
        "details": {
            "context": "market snapshot refresh",
            "invalid": {"auth": "api_key=[redacted]&signature=[redacted]"},
            "missing": ["completed_candles"],
            "required": ["positions", "balance"],
        },
    }


def test_live_smoke_report_recovers_time_sync_cycle_degraded(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.degraded",
                seq=1,
                ts=1000,
                exchange="kucoin",
                user="kucoin_01",
                status="degraded",
                level="error",
                reason_code="InvalidNonce",
                ids={"cycle_id": "cy_1"},
                data={
                    "error_type": "InvalidNonce",
                    "error": 'kucoinfutures {"code":"400002","msg":"Invalid KC-API-TIMESTAMP"}',
                },
            ),
            _monitor_row(
                event_type="exchange.time_sync",
                seq=2,
                ts=1100,
                exchange="kucoin",
                user="kucoin_01",
                status="succeeded",
                level="debug",
                reason_code="exchange_time_sync",
                ids={"cycle_id": "cy_1"},
                data={
                    "error_type": "InvalidNonce",
                    "recovered": True,
                    "synced_count": 2,
                    "failed_count": 0,
                },
            ),
            _monitor_row(
                event_type="cycle.completed",
                seq=3,
                ts=1200,
                exchange="kucoin",
                user="kucoin_01",
                status="succeeded",
                level="info",
                reason_code="cycle_completed",
                ids={"cycle_id": "cy_2"},
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    assert report["ok"] is True
    assert report["hard_failures"] == 0
    assert report["hard_problem_event_count"] == 0
    assert report["recovered_problem_events"] == {
        "total": 1,
        "hard": 1,
        "event_types": {"cycle.degraded": 1},
    }
    assert report["problem_events"][0]["hard"] is False
    assert report["problem_events"][0]["recovered"] is True
    assert report["problem_events"][0]["recovery"] == {
        "event_type": "exchange.time_sync",
        "reason_code": "exchange_time_sync",
        "status": "succeeded",
        "ts": 1100,
        "cycle_id": "cy_1",
    }
    assert report["problem_event_groups"]["groups"][0]["recovered"] is True
    assert summary["recovered_problem_events"]["hard"] == 1
    assert brief["recovered_problem_events"]["hard"] == 1


def test_live_smoke_report_recovers_time_sync_after_cycle_id_cleared(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.degraded",
                seq=1,
                ts=1000,
                exchange="kucoin",
                user="kucoin_01",
                status="degraded",
                level="error",
                reason_code="InvalidNonce",
                ids={"cycle_id": "cy_1"},
                data={"error_type": "InvalidNonce"},
            ),
            _monitor_row(
                event_type="exchange.time_sync",
                seq=2,
                ts=1100,
                exchange="kucoin",
                user="kucoin_01",
                status="succeeded",
                level="debug",
                reason_code="exchange_time_sync",
                ids={},
                data={
                    "error_type": "InvalidNonce",
                    "recovered": True,
                    "synced_count": 2,
                    "failed_count": 0,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["ok"] is True
    assert report["hard_problem_event_count"] == 0
    assert report["recovered_problem_events"] == {
        "total": 1,
        "hard": 1,
        "event_types": {"cycle.degraded": 1},
    }
    assert report["problem_events"][0]["recovery"] == {
        "event_type": "exchange.time_sync",
        "reason_code": "exchange_time_sync",
        "status": "succeeded",
        "ts": 1100,
        "cycle_id": None,
    }


def test_live_smoke_report_keeps_unrecovered_time_sync_cycle_degraded_hard(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.degraded",
                seq=1,
                ts=1000,
                exchange="kucoin",
                user="kucoin_01",
                status="degraded",
                level="error",
                reason_code="InvalidNonce",
                ids={"cycle_id": "cy_1"},
                data={"error_type": "InvalidNonce"},
            ),
            _monitor_row(
                event_type="exchange.time_sync",
                seq=2,
                ts=1100,
                exchange="kucoin",
                user="kucoin_01",
                status="degraded",
                level="warning",
                reason_code="exchange_time_sync",
                ids={"cycle_id": "cy_1"},
                data={
                    "error_type": "InvalidNonce",
                    "recovered": False,
                    "synced_count": 0,
                    "failed_count": 1,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["ok"] is False
    assert report["hard_failures"] == 1
    assert report["hard_problem_event_count"] == 1
    assert report["recovered_problem_events"] == {
        "total": 0,
        "hard": 0,
        "event_types": {},
    }
    assert report["problem_events"][0]["hard"] is True
    assert "recovered" not in report["problem_events"][0]


def test_live_smoke_report_summarizes_staged_readiness_health(tmp_path):
    events_dir = tmp_path / "monitor" / "hyperliquid" / "tradfi" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.degraded",
                seq=1,
                ts=1000,
                status="degraded",
                level="debug",
                reason_code="staged_execution_not_ready",
                ids={"cycle_id": "cy_stage_1"},
                data={
                    "details": {
                        "context": "market snapshot refresh",
                        "defer_reason": "staged_planner_inputs_not_fresh",
                        "missing": ["completed_candles"],
                        "invalid": {
                            "completed_candles": [
                                {
                                    "mismatch_type": "completed_candle_target_changed",
                                    "changed_count": 2,
                                    "changed_symbols": [
                                        "XYZ-NVDA/USDC:USDC",
                                        "XYZ-SPCX/USDC:USDC",
                                    ],
                                }
                            ]
                        },
                    },
                    "timings_ms": {"market_state": 112},
                },
            ),
            _monitor_row(
                event_type="planning.unavailable",
                seq=4,
                ts=1500,
                status="degraded",
                level="debug",
                reason_code="staged_execution_precondition",
                ids={"cycle_id": "33"},
                data={
                    "context": "rust order calculation",
                    "defer_reason": "staged_planner_inputs_not_fresh",
                    "missing": [],
                    "required_surfaces": ["market_snapshot"],
                    "min_epochs": {"market_snapshot": 33},
                    "timings_ms": {
                        "authoritative": "[redacted]",
                        "market_state": 303339,
                        "planning_universe": 16,
                    },
                },
            ),
            _monitor_row(
                event_type="planning.defer_summary",
                seq=5,
                ts=1750,
                status="deferred",
                level="info",
                reason_code="completed_candle_target_changed",
                ids={"cycle_id": "cy_defer_summary"},
                data={
                    "count": 20,
                    "window_s": 1860,
                    "symbols": [
                        "BTC/USDT:USDT",
                        "ETH/USDT:USDT",
                        "api_key=SHOULD_NOT_RENDER",
                    ],
                    "symbols_count": 3,
                    "symbols_truncated": False,
                    "missing": ["completed_candles"],
                    "required": [
                        "balance",
                        "completed_candles",
                        "market_snapshot",
                    ],
                    "context": "planning",
                    "epoch": 42,
                    "invalid_surfaces": ["completed_candles"],
                    "will_retry": "automatic",
                },
            ),
            _monitor_row(
                event_type="cycle.degraded",
                seq=2,
                ts=2000,
                status="degraded",
                level="debug",
                reason_code="staged_execution_not_ready",
                ids={"cycle_id": "cy_stage_2"},
                data={
                    "details": {
                        "context": "rust order calculation",
                        "defer_reason": "staged_planner_inputs_not_fresh",
                        "missing": ["completed_candles", "market_prices"],
                        "invalid": {
                            "completed_candles": [
                                {
                                    "mismatch_type": "completed_candle_target_changed",
                                    "changed_count": 1,
                                    "changed_symbols": ["WLD/USDT:USDT"],
                                },
                                {
                                    "mismatch_type": "completed_candle_target_changed",
                                    "changed_count": 1,
                                    "changed_symbols": ["AAVE/USDT:USDT"],
                                },
                            ],
                            "market_prices": [
                                {"mismatch_type": "epoch_stale", "missing_count": 1}
                            ],
                        },
                    },
                    "timings_ms": {
                        "market_state": 239061,
                        "planning_universe": 1919,
                    },
                },
            ),
            _monitor_row(
                event_type="cycle.degraded",
                seq=3,
                ts=3000,
                status="degraded",
                level="error",
                reason_code="InvalidNonce",
                ids={"cycle_id": "cy_nonce"},
                data={"details": {"missing": ["positions"]}},
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    health = report["staged_readiness_health"]
    assert health["total"] == 4
    assert health["bots"] == 1
    assert health["latest_missing_surface_total"] == 3
    assert health["latest_invalid_surface_total"] == 4
    assert health["latest_missing_surfaces"] == {
        "completed_candles": 2,
        "market_prices": 1,
    }
    assert health["latest_invalid_surfaces"] == {
        "completed_candles": 3,
        "market_prices": 1,
    }
    assert health["event_types"] == {
        "cycle.degraded": 2,
        "planning.unavailable": 1,
        "planning.defer_summary": 1,
    }
    assert health["reason_codes"] == {
        "staged_execution_not_ready": 2,
        "staged_execution_precondition": 1,
        "completed_candle_target_changed": 1,
    }
    assert health["latest_defer_reasons"] == {"staged_planner_inputs_not_fresh": 2}
    assert health["latest_contexts"] == {
        "rust order calculation": 2,
        "planning": 1,
    }
    assert health["latest_timings_ms_max"] == {
        "market_state": 303339,
        "planning_universe": 1919,
    }
    assert health["latest_defer_count_total"] == 20
    assert health["latest_defer_window_s_max"] == 1860
    assert health["latest_defer_symbol_count_total"] == 3
    assert health["latest_defer_symbols"] == {
        "count": 3,
        "sample": [
            "BTC/USDT:USDT",
            "ETH/USDT:USDT",
            "api_key=[redacted]",
        ],
        "truncated": 0,
    }
    assert health["latest_required_surfaces"] == {
        "balance": 1,
        "completed_candles": 1,
        "market_snapshot": 1,
    }
    assert health["latest_will_retry"] == {"automatic": 1}
    assert "SHOULD_NOT_RENDER" not in json.dumps(health)
    assert health["groups"][0]["count"] == 2
    assert health["groups"][0]["latest_ids"] == {"cycle_id": "cy_stage_2"}
    assert health["groups"][0]["latest_context"] == "rust order calculation"
    assert health["groups"][0]["latest_missing_surfaces"] == {
        "completed_candles": 1,
        "market_prices": 1,
    }
    assert health["groups"][0]["latest_invalid_surfaces"] == {
        "completed_candles": 2,
        "market_prices": 1,
    }
    assert health["groups"][0]["latest_completed_candle_mismatch_counts"] == {
        "completed_candle_target_changed": 2
    }
    defer_group = next(
        group
        for group in health["groups"]
        if group["event_type"] == "planning.defer_summary"
    )
    assert defer_group["latest_defer_count"] == 20
    assert defer_group["latest_defer_window_s"] == 1860
    assert defer_group["latest_invalid_surfaces"] == {"completed_candles": 1}
    assert defer_group["latest_ids"] == {"cycle_id": "cy_defer_summary"}
    assert summary["staged_readiness_health"]["total"] == 4
    assert summary["staged_readiness_health"]["groups"][0]["latest_ids"] == {
        "cycle_id": "cy_stage_2"
    }
    assert summary["staged_readiness_health"]["latest_missing_surfaces"] == {
        "completed_candles": 2,
        "market_prices": 1,
    }
    assert summary["staged_readiness_health"]["latest_invalid_surfaces"] == {
        "completed_candles": 3,
        "market_prices": 1,
    }
    assert summary["staged_readiness_health"]["latest_timings_ms_max"] == {
        "market_state": 303339,
        "planning_universe": 1919,
    }
    assert brief["staged_readiness"] == {
        "total": 4,
        "bots": 1,
        "latest_missing_surface_total": 3,
        "latest_invalid_surface_total": 4,
        "latest_missing_surfaces": {
            "completed_candles": 2,
            "market_prices": 1,
        },
        "latest_invalid_surfaces": {
            "completed_candles": 3,
            "market_prices": 1,
        },
        "event_types": {
            "cycle.degraded": 2,
            "planning.unavailable": 1,
            "planning.defer_summary": 1,
        },
        "reason_codes": {
            "staged_execution_not_ready": 2,
            "staged_execution_precondition": 1,
            "completed_candle_target_changed": 1,
        },
        "latest_defer_reasons": {"staged_planner_inputs_not_fresh": 2},
        "latest_contexts": {
            "rust order calculation": 2,
            "planning": 1,
        },
        "latest_timings_ms_max": {
            "market_state": 303339,
            "planning_universe": 1919,
        },
        "latest_defer_symbols": {
            "count": 3,
            "sample": [
                "BTC/USDT:USDT",
                "ETH/USDT:USDT",
                "api_key=[redacted]",
            ],
            "truncated": 0,
        },
        "latest_required_surfaces": {
            "balance": 1,
            "completed_candles": 1,
            "market_snapshot": 1,
        },
        "latest_will_retry": {"automatic": 1},
        "latest_defer_count_total": 20,
        "latest_defer_window_s_max": 1860,
        "latest_defer_symbol_count_total": 3,
    }


def test_live_smoke_report_summarizes_latest_initial_entry_eligibility_per_bot(
    tmp_path,
):
    binance_events = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    gateio_events = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        binance_events / "current.ndjson",
        [
            _monitor_row(
                event_type="entry.initial_eligibility",
                seq=1,
                ts=1000,
                level="debug",
                reason_code="fresh_entry_eligibility",
                ids={"cycle_id": "cy_old", "order_wave_id": "ow_old"},
                data={
                    "evaluated_count": 99,
                    "records_total": 99,
                    "outcome_counts": {"blocked_candidate": 99},
                    "reason_counts": {"stale_old_reason": 99},
                    "records_truncated": True,
                },
            ),
            _monitor_row(
                event_type="entry.initial_eligibility",
                seq=2,
                ts=2000,
                level="debug",
                reason_code="fresh_entry_eligibility",
                ids={"cycle_id": "cy_new", "order_wave_id": "ow_new"},
                data={
                    "evaluated_count": 4,
                    "records_total": 4,
                    "outcome_counts": {
                        "blocked_candidate": 1,
                        "eligible": 1,
                        "no_candidate": 2,
                    },
                    "reason_counts": {
                        "low_balance": 1,
                        "rust_no_initial_candidate": 2,
                    },
                    "records": [{"symbol": "api_key=SHOULD_NOT_RENDER"}],
                    "records_truncated": True,
                },
            ),
        ],
    )
    _write_ndjson(
        gateio_events / "current.ndjson",
        [
            _monitor_row(
                event_type="entry.initial_eligibility",
                seq=1,
                ts=1500,
                exchange="gateio",
                user="gateio_01",
                level="debug",
                reason_code="fresh_entry_eligibility",
                ids={"cycle_id": "cy_gate", "order_wave_id": "ow_gate"},
                data={
                    "evaluated_count": 2,
                    "records_total": 2,
                    "outcome_counts": {"no_candidate": 2},
                    "reason_counts": {"rust_no_initial_candidate": 2},
                    "records_truncated": False,
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    section = project_live_smoke_report_sections(report, ["staged_readiness"])

    health = report["staged_readiness_health"]
    assert health["total"] == 3
    assert health["bots"] == 2
    assert health["event_types"] == {"entry.initial_eligibility": 3}
    assert health["latest_initial_entry_eligibility_bots"] == 2
    assert health["latest_initial_entry_evaluated_total"] == 6
    assert health["latest_initial_entry_records_total"] == 6
    assert health["latest_initial_entry_outcome_counts"] == {
        "no_candidate": 4,
        "blocked_candidate": 1,
        "eligible": 1,
    }
    assert health["latest_initial_entry_reason_counts"] == {
        "rust_no_initial_candidate": 4,
        "low_balance": 1,
    }
    assert health["latest_initial_entry_records_truncated_bots"] == 1
    assert "stale_old_reason" not in json.dumps(health)
    assert "SHOULD_NOT_RENDER" not in json.dumps(health)
    binance_group = next(
        group for group in health["groups"] if group["bot"] == "binance/binance_01"
    )
    assert binance_group["count"] == 2
    assert binance_group["latest_ids"] == {
        "cycle_id": "cy_new",
        "order_wave_id": "ow_new",
    }
    for projected in (summary["staged_readiness_health"], brief["staged_readiness"]):
        assert projected["latest_initial_entry_evaluated_total"] == 6
        assert projected["latest_initial_entry_outcome_counts"] == {
            "no_candidate": 4,
            "blocked_candidate": 1,
            "eligible": 1,
        }
        assert "SHOULD_NOT_RENDER" not in json.dumps(projected)
    assert section["staged_readiness_health"] == health


def test_live_smoke_report_summarizes_latest_planning_output_per_bot(tmp_path):
    binance_events = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    gateio_events = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        binance_events / "current.ndjson",
        [
            _monitor_row(
                event_type="rust_orchestrator.returned",
                seq=1,
                ts=1000,
                level="debug",
                ids={"cycle_id": "cy_old", "remote_call_id": "rust_old"},
                data={"elapsed_ms": 999, "order_count": 99},
            ),
            _monitor_row(
                event_type="action.planned",
                seq=2,
                ts=1001,
                level="debug",
                ids={"cycle_id": "cy_old", "remote_call_id": "rust_old"},
                data={
                    "order_count": 99,
                    "by_order_type": {"stale_old_order": 99},
                    "orders_truncated": True,
                },
            ),
            _monitor_row(
                event_type="rust_orchestrator.returned",
                seq=3,
                ts=2000,
                level="debug",
                ids={"cycle_id": "cy_new", "remote_call_id": "rust_new"},
                data={
                    "elapsed_ms": 22,
                    "order_count": 3,
                    "input_hash": "api_key=INPUT_HASH_SHOULD_NOT_RENDER",
                    "output_hash": "api_key=OUTPUT_HASH_SHOULD_NOT_RENDER",
                },
            ),
            _monitor_row(
                event_type="action.planned",
                seq=4,
                ts=2001,
                level="debug",
                ids={"cycle_id": "cy_new", "remote_call_id": "rust_new"},
                data={
                    "order_count": 3,
                    "by_order_type": {
                        "entry_initial_normal_long": 2,
                        "close_grid_long": 1,
                    },
                    "by_pside": {"long": 3},
                    "by_execution_type": {"limit": 3},
                    "symbols": {
                        "count": 3,
                        "sample": ["ETH/USDT:USDT", "ONDO/USDT:USDT", "UNI/USDT:USDT"],
                        "truncated": 0,
                    },
                    "orders_sample": [
                        {"symbol": "api_key=RAW_ORDER_SHOULD_NOT_RENDER", "qty": 1.0}
                    ],
                    "orders_truncated": True,
                },
            ),
        ],
    )
    _write_ndjson(
        gateio_events / "current.ndjson",
        [
            _monitor_row(
                event_type="rust_orchestrator.returned",
                seq=1,
                ts=1500,
                exchange="gateio",
                user="gateio_01",
                level="debug",
                ids={"cycle_id": "cy_gate", "remote_call_id": "rust_gate"},
                data={"elapsed_ms": 40, "order_count": 2},
            ),
            _monitor_row(
                event_type="action.planned",
                seq=2,
                ts=1501,
                exchange="gateio",
                user="gateio_01",
                level="debug",
                ids={"cycle_id": "cy_gate", "remote_call_id": "rust_gate"},
                data={
                    "order_count": 1,
                    "by_order_type": {"entry_initial_normal_long": 1},
                    "by_pside": {"long": 1},
                    "by_execution_type": {"limit": 1},
                    "symbols": {
                        "count": 1,
                        "sample": ["BTC/USDT:USDT"],
                        "truncated": 0,
                    },
                    "orders_truncated": False,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    section = project_live_smoke_report_sections(report, ["planning_output"])

    health = report["planning_output_health"]
    assert health["total"] == 6
    assert health["bots"] == 2
    assert health["event_types"] == {
        "rust_orchestrator.returned": 3,
        "action.planned": 3,
    }
    assert health["latest_rust_returned_bots"] == 2
    assert health["latest_action_planned_bots"] == 2
    assert health["latest_correlated_bots"] == 2
    assert health["latest_rust_elapsed_ms_max"] == 40
    assert health["latest_rust_order_count_total"] == 5
    assert health["latest_action_order_count_total"] == 4
    assert health["latest_order_count_mismatch_bots"] == 1
    assert health["latest_action_by_order_type"] == {
        "entry_initial_normal_long": 3,
        "close_grid_long": 1,
    }
    assert "stale_old_order" not in health["latest_action_by_order_type"]
    assert health["latest_action_by_pside"] == {"long": 4}
    assert health["latest_action_by_execution_type"] == {"limit": 4}
    assert health["latest_action_symbols"] == {
        "count": 4,
        "sample": [
            "BTC/USDT:USDT",
            "ETH/USDT:USDT",
            "ONDO/USDT:USDT",
            "UNI/USDT:USDT",
        ],
        "truncated": 0,
    }
    assert health["latest_action_orders_truncated_bots"] == 1
    binance_group = next(
        group
        for group in health["groups"]
        if group["bot"] == "binance/binance_01"
        and group["latest_ids"]["cycle_id"] == "cy_new"
    )
    assert binance_group["count"] == 2
    assert binance_group["latest_ids"] == {
        "cycle_id": "cy_new",
        "remote_call_id": "rust_new",
    }
    for projected in (
        health,
        summary["planning_output_health"],
        brief["planning_output"],
    ):
        assert projected["latest_action_order_count_total"] == 4
        serialized = json.dumps(projected)
        assert "SHOULD_NOT_RENDER" not in serialized
        assert "orders_sample" not in serialized
        assert "input_hash" not in serialized
        assert "output_hash" not in serialized
        assert "qty" not in serialized
    assert section["planning_output_health"] == health


def test_live_smoke_report_summarizes_latest_data_packets_without_raw_refs(tmp_path):
    binance_events = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    gateio_events = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        binance_events / "current.ndjson",
        [
            _monitor_row(
                event_type="data_packet.updated",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_old"},
                data={
                    "kind": "positions",
                    "scope": "global",
                    "revision": 1,
                    "source": "authoritative_surface",
                    "quality": "ok",
                    "freshness": {"status": "fresh"},
                    "coverage": {"row_count": 99},
                    "raw_ref": "positions:API_KEY_SHOULD_NOT_RENDER",
                    "raw_hash": "HASH_SHOULD_NOT_RENDER",
                },
            ),
            _monitor_row(
                event_type="data_packet.updated",
                seq=2,
                ts=2000,
                ids={"cycle_id": "cy_new"},
                data={
                    "kind": "positions",
                    "scope": "global",
                    "revision": 2,
                    "source": "authoritative_surface",
                    "quality": "ok",
                    "freshness": {"status": "fresh", "age_ms": 4},
                    "coverage": {"row_count": 2, "unsafe": "SHOULD_NOT_RENDER"},
                    "warnings": ["api_key=WARNING_SHOULD_NOT_RENDER"],
                },
            ),
            _monitor_row(
                event_type="data_packet.updated",
                seq=3,
                ts=2100,
                ids={"cycle_id": "cy_new"},
                data={
                    "kind": "balance",
                    "scope": "global",
                    "revision": 2,
                    "source": "authoritative_surface",
                    "quality": "ok",
                    "freshness": {"status": "fresh"},
                    "coverage": {"value_present": True},
                    "balance_value": "VALUE_SHOULD_NOT_RENDER",
                },
            ),
        ],
    )
    _write_ndjson(
        gateio_events / "current.ndjson",
        [
            _monitor_row(
                event_type="data_packet.updated",
                seq=1,
                ts=1500,
                exchange="gateio",
                user="gateio_01",
                ids={"cycle_id": "cy_gate"},
                data={
                    "kind": "open_orders",
                    "scope": "global",
                    "revision": 7,
                    "source": "websocket",
                    "quality": "degraded",
                    "freshness": {
                        "status": "stale",
                        "age_ms": 6000,
                        "max_age_ms": 5000,
                        "reason": "packet_age_exceeded",
                    },
                    "coverage": {"row_count": 4},
                    "errors": ["secret=ERROR_SHOULD_NOT_RENDER"],
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    section = project_live_smoke_report_sections(report, ["data_packets"])

    health = report["data_packet_health"]
    assert health["total"] == 4
    assert health["event_types"] == {"data_packet.updated": 4}
    assert health["bots"] == 2
    assert health["latest_packets"] == 3
    assert health["packet_kinds"] == {
        "positions": 2,
        "balance": 1,
        "open_orders": 1,
    }
    assert health["latest_qualities"] == {"ok": 2, "degraded": 1}
    assert health["latest_freshness_statuses"] == {"fresh": 2, "stale": 1}
    assert health["latest_sources"] == {"authoritative_surface": 2, "websocket": 1}
    assert health["latest_warning_packets"] == 1
    assert health["latest_error_packets"] == 1
    assert health["latest_row_count_total"] == 6
    assert health["latest_value_present_packets"] == 1
    assert health["latest_value_missing_packets"] == 0
    positions = next(
        group for group in health["groups"] if group["packet_kind"] == "positions"
    )
    assert positions["count"] == 2
    assert positions["latest_revision"] == 2
    assert positions["latest_coverage"] == {"row_count": 2}
    assert positions["latest_ids"] == {"cycle_id": "cy_new"}
    for projected in (
        health,
        summary["data_packet_health"],
        brief["data_packets"],
    ):
        assert projected["latest_packets"] == 3
        serialized = json.dumps(projected)
        assert "SHOULD_NOT_RENDER" not in serialized
        assert "raw_ref" not in serialized
        assert "raw_hash" not in serialized
        assert '"warnings"' not in serialized
        assert '"errors"' not in serialized
        assert "VALUE_SHOULD_NOT_RENDER" not in serialized
    assert section["data_packet_health"] == health


def test_live_smoke_report_summarizes_latest_planning_snapshots_without_raw_data(
    tmp_path,
):
    binance_events = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    gateio_events = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        binance_events / "current.ndjson",
        [
            _monitor_row(
                event_type="snapshot.built",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_old", "snapshot_id": "snap_old"},
                data={
                    "context": "normal_order_calculation",
                    "symbols": ["OLD_SYMBOL_SHOULD_NOT_RENDER"],
                    "required_surfaces": ["balance"],
                    "market_snapshot_summary": {
                        "count": 99,
                        "symbol_count": 99,
                        "missing_count": 99,
                        "max_age_ms": 99999,
                        "configured_max_age_ms": 1,
                    },
                    "planning_availability": {
                        "record_count": 99,
                        "status_counts": {"unavailable": 99},
                    },
                },
            ),
            _monitor_row(
                event_type="snapshot.built",
                seq=2,
                ts=2000,
                ids={"cycle_id": "cy_new", "snapshot_id": "snap_new"},
                data={
                    "context": "normal_order_calculation",
                    "symbols": ["RAW_SYMBOL_SHOULD_NOT_RENDER"],
                    "required_surfaces": [
                        "balance",
                        "positions",
                        "open_orders",
                        "completed_candles",
                    ],
                    "surface_ages": [
                        {"name": "balance", "age_ms": 10, "epoch": 10},
                        {"name": "positions", "age_ms": 12, "epoch": 10},
                        {"name": "open_orders", "age_ms": 14, "epoch": 10},
                        {"name": "completed_candles", "age_ms": 20, "epoch": 10},
                        {"name": None, "age_ms": 999999, "raw": "SHOULD_NOT_RENDER"},
                    ],
                    "market_snapshot_summary": {
                        "count": 3,
                        "symbol_count": 3,
                        "missing_count": 0,
                        "max_age_ms": 30,
                        "min_age_ms": 10,
                        "mean_age_ms": 20,
                        "configured_max_age_ms": 5000,
                        "sources": ["ticker", "mark"],
                    },
                    "data_packets": [
                        {"raw_ref": "REF_SHOULD_NOT_RENDER"},
                        {"raw_hash": "HASH_SHOULD_NOT_RENDER"},
                        {"value": "VALUE_SHOULD_NOT_RENDER"},
                    ],
                    "planning_availability": {
                        "cycle_id": 44,
                        "snapshot_id": "PAYLOAD_ID_SHOULD_NOT_RENDER",
                        "record_count": 6,
                        "status_counts": {"available": 5, "unavailable": 1},
                        "records": ["RECORD_SHOULD_NOT_RENDER"],
                    },
                },
            ),
        ],
    )
    _write_ndjson(
        gateio_events / "current.ndjson",
        [
            _monitor_row(
                event_type="snapshot.built",
                seq=1,
                ts=1500,
                exchange="gateio",
                user="gateio_01",
                ids={"cycle_id": "cy_gate", "snapshot_id": "snap_gate"},
                data={
                    "context": "protective_panic_order_calculation",
                    "symbols": ["GATE_RAW_SHOULD_NOT_RENDER"],
                    "required_surfaces": ["balance", "positions"],
                    "surface_ages": [
                        {"name": "balance", "age_ms": 6000},
                        {"name": "positions", "age_ms": 100},
                    ],
                    "market_snapshot_summary": {
                        "count": 1,
                        "symbol_count": 3,
                        "missing_count": 2,
                        "max_age_ms": 7000,
                        "configured_max_age_ms": 5000,
                        "sources": ["ticker"],
                    },
                    "data_packets": [
                        {"raw_ref": "GATE_REF_SHOULD_NOT_RENDER"},
                        {"raw_hash": "GATE_HASH_SHOULD_NOT_RENDER"},
                    ],
                    "planning_availability": {
                        "record_count": 2,
                        "status_counts": {"unavailable": 2},
                    },
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    section = project_live_smoke_report_sections(report, ["planning_snapshots"])

    health = report["planning_snapshot_health"]
    assert health["total"] == 3
    assert health["event_types"] == {"snapshot.built": 3}
    assert health["bots"] == 2
    assert health["latest_contexts"] == {
        "normal_order_calculation": 1,
        "protective_panic_order_calculation": 1,
    }
    assert health["latest_required_surface_count_total"] == 6
    assert health["latest_required_surfaces"] == {
        "balance": 2,
        "positions": 2,
        "completed_candles": 1,
        "open_orders": 1,
    }
    assert health["latest_market_snapshot_count_total"] == 4
    assert health["latest_market_symbol_count_total"] == 6
    assert health["latest_market_missing_count_total"] == 2
    assert health["latest_market_max_age_ms_max"] == 7000
    assert health["latest_market_stale_bots"] == 1
    assert health["latest_market_sources"] == {"ticker": 2, "mark": 1}
    assert health["latest_data_packet_count_total"] == 5
    binance = next(
        group for group in health["groups"] if group["bot"] == "binance/binance_01"
    )
    assert binance["count"] == 2
    assert binance["latest_ids"] == {
        "cycle_id": "cy_new",
        "snapshot_id": "snap_new",
    }
    assert binance["latest_surface_ages"] == {
        "count": 4,
        "max_age_ms": 20,
        "by_surface_max_age_ms": {
            "completed_candles": 20,
            "open_orders": 14,
            "positions": 12,
            "balance": 10,
        },
        "truncated": 0,
    }
    for projected in (
        health,
        summary["planning_snapshot_health"],
        brief["planning_snapshots"],
    ):
        assert projected["latest_market_snapshot_count_total"] == 4
        serialized = json.dumps(projected)
        assert "SHOULD_NOT_RENDER" not in serialized
        assert "raw_ref" not in serialized
        assert "raw_hash" not in serialized
        assert '"symbols"' not in serialized
        assert '"records"' not in serialized
        assert '"data_packets"' not in serialized
        assert '"planning_availability"' not in serialized
    assert section["planning_snapshot_health"] == health


def test_live_smoke_report_summarizes_cycle_completion_after_degradation(tmp_path):
    binance_events = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    gateio_events = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        binance_events / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=500,
                level="debug",
                reason_code="",
                ids={"cycle_id": "cy_older"},
                data={"elapsed_ms": 9999, "orders_changed": False},
            ),
            _monitor_row(
                event_type="cycle.degraded",
                seq=2,
                ts=1000,
                status="degraded",
                level="error",
                reason_code="RequestTimeout",
                ids={"cycle_id": "cy_failed"},
                data={
                    "timings_ms": {
                        "authoritative": 900,
                        "UNSAFE_PHASE_SHOULD_NOT_RENDER": 9999,
                    },
                    "details": "DETAILS_SHOULD_NOT_RENDER",
                    "exception": "EXCEPTION_SHOULD_NOT_RENDER",
                },
            ),
            _monitor_row(
                event_type="cycle.completed",
                seq=3,
                ts=2000,
                status="succeeded",
                level="debug",
                reason_code="",
                ids={"cycle_id": "cy_recovered"},
                data={
                    "elapsed_ms": 120,
                    "timings_ms": {
                        "authoritative": 40,
                        "execute": 50,
                        "monitor_flush": 30,
                        "UNSAFE_PHASE_SHOULD_NOT_RENDER": 9999,
                    },
                    "orders_changed": True,
                    "raw_ref": "RAW_REF_SHOULD_NOT_RENDER",
                },
            ),
        ],
    )
    _write_ndjson(
        gateio_events / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1500,
                exchange="gateio",
                user="gateio_01",
                status="succeeded",
                level="debug",
                reason_code="",
                ids={"cycle_id": "cy_gate_ok"},
                data={
                    "elapsed_ms": 80,
                    "timings_ms": {"execute": 60},
                    "orders_changed": False,
                },
            ),
            _monitor_row(
                event_type="cycle.degraded",
                seq=2,
                ts=2500,
                exchange="gateio",
                user="gateio_01",
                status="degraded",
                reason_code="stale_state",
                ids={"cycle_id": "cy_gate_bad"},
                data={"details": "GATE_DETAILS_SHOULD_NOT_RENDER"},
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    section = project_live_smoke_report_sections(report, ["cycles"])

    health = report["cycle_health"]
    assert health["total"] == 5
    assert health["event_types"] == {
        "cycle.completed": 3,
        "cycle.degraded": 2,
    }
    assert health["bots"] == 2
    assert health["completed"] == 3
    assert health["degraded"] == 2
    assert health["latest_outcomes"] == {"succeeded": 1, "degraded": 1}
    assert health["latest_completed_bots"] == 2
    assert health["latest_degraded_observed_bots"] == 2
    assert health["latest_degraded_bots"] == 1
    assert health["completed_after_latest_degraded_bots"] == 1
    assert health["latest_degraded_reasons"] == {
        "RequestTimeout": 1,
        "stale_state": 1,
    }
    assert health["latest_elapsed_ms_max"] == 120
    assert health["latest_orders_changed_bots"] == 1
    assert health["latest_phase_max_ms"] == {
        "authoritative": 40,
        "execute": 60,
        "monitor_flush": 30,
    }
    binance = next(
        group for group in health["groups"] if group["bot"] == "binance/binance_01"
    )
    assert binance["count"] == 3
    assert binance["event_types"] == {
        "cycle.completed": 2,
        "cycle.degraded": 1,
    }
    assert binance["latest_outcome"] == "succeeded"
    assert binance["completed_after_latest_degraded"] is True
    assert binance["latest_completed"] == {
        "event_type": "cycle.completed",
        "ts": 2000,
        "cycle_id": "cy_recovered",
        "status": "succeeded",
        "level": "debug",
        "elapsed_ms": 120,
        "phase_timings_ms": {
            "authoritative": 40,
            "execute": 50,
            "monitor_flush": 30,
        },
        "orders_changed": True,
    }
    assert binance["latest_degraded"]["reason_code"] == "RequestTimeout"
    gateio = next(
        group for group in health["groups"] if group["bot"] == "gateio/gateio_01"
    )
    assert gateio["latest_outcome"] == "degraded"
    assert gateio["completed_after_latest_degraded"] is False
    for projected in (health, summary["cycle_health"], brief["cycles"]):
        assert projected["completed_after_latest_degraded_bots"] == 1
        serialized = json.dumps(projected)
        assert "SHOULD_NOT_RENDER" not in serialized
        assert "raw_ref" not in serialized
        assert '"details"' not in serialized
        assert '"exception"' not in serialized
    assert section["cycle_health"] == health


def test_live_smoke_report_problem_events_include_state_refresh_progress(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="state.refresh_progress",
                seq=1,
                ts=1000,
                status="degraded",
                level="info",
                reason_code="staged_refresh_progress",
                ids={"cycle_id": "cy_refresh"},
                data={
                    "plan": ["balance", "open_orders", "positions"],
                    "pending": ["positions"],
                    "elapsed_ms": 12_500,
                    "completed_timings_ms": {
                        "balance": 120,
                        "open_orders": 300,
                    },
                    "threshold_s": 10.0,
                    "repeated": False,
                    "secret": "api_key=SECRET",
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    event = report["problem_events"][0]
    assert event["event_type"] == "state.refresh_progress"
    assert event["latest_data"] == {
        "completed_timings_ms": {"balance": 120, "open_orders": 300},
        "elapsed_ms": 12_500,
        "pending": ["positions"],
        "plan": ["balance", "open_orders", "positions"],
        "repeated": False,
        "threshold_s": 10.0,
    }


def test_live_smoke_report_summarizes_startup_phase_baselines(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.startup_timing",
                seq=1,
                ts=1000,
                level="debug",
                reason_code="startup_phase_ready",
                data={
                    "phase": "account",
                    "elapsed_ms": 2000,
                    "since_previous_ms": 2000,
                },
            ),
            _monitor_row(
                event_type="bot.startup_timing",
                seq=2,
                ts=2000,
                level="debug",
                reason_code="startup_phase_ready",
                data={
                    "phase": "startup",
                    "elapsed_ms": 8000,
                    "since_previous_ms": 6000,
                },
            ),
            _monitor_row(
                event_type="bot.startup_timing",
                seq=3,
                ts=3000,
                level="debug",
                reason_code="startup_phase_ready",
                data={
                    "phase": "account",
                    "elapsed_ms": 3000,
                    "since_previous_ms": 3000,
                    "readiness_scope": "account_critical",
                    "trading_impact": "protective_blocker",
                },
            ),
            _monitor_row(
                event_type="bot.startup_timing",
                seq=4,
                ts=4000,
                level="debug",
                reason_code="startup_phase_ready",
                data={
                    "phase": "startup",
                    "elapsed_ms": 10000,
                    "since_previous_ms": 7000,
                    "readiness_scope": "execution_loop",
                    "trading_impact": "protective_blocker",
                    "details": "ready api_key=AKIA123 Authorization: Bearer TOKEN123",
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    assert report["startup_timings"] == [
        {
            "bot": "binance/binance_01",
            "baseline_window": 20,
            "phases": {
                "account": {
                    "samples": 2,
                    "latest_ts": 3000,
                    "latest_elapsed_ms": 3000,
                    "latest_since_previous_ms": 3000,
                    "elapsed_baseline": {
                        "median_ms": 2500,
                        "p95_ms": 3000,
                        "min_ms": 2000,
                        "max_ms": 3000,
                    },
                    "phase_baseline": {
                        "median_ms": 2500,
                        "p95_ms": 3000,
                        "min_ms": 2000,
                        "max_ms": 3000,
                    },
                    "elapsed_budget": {
                        "status": "over_budget",
                        "latest_ms": 3000,
                        "budget_ms": 2000,
                        "baseline_samples": 1,
                        "usage_percent": 150,
                        "over_budget_by_ms": 1000,
                        "source": "prior_p95_ms",
                    },
                    "phase_budget": {
                        "status": "over_budget",
                        "latest_ms": 3000,
                        "budget_ms": 2000,
                        "baseline_samples": 1,
                        "usage_percent": 150,
                        "over_budget_by_ms": 1000,
                        "source": "prior_p95_ms",
                    },
                    "latest_elapsed_vs_p95_percent": 100,
                    "latest_phase_vs_p95_percent": 100,
                    "readiness_scope": "account_critical",
                    "trading_impact": "protective_blocker",
                },
                "startup": {
                    "samples": 2,
                    "latest_ts": 4000,
                    "latest_elapsed_ms": 10000,
                    "latest_since_previous_ms": 7000,
                    "elapsed_baseline": {
                        "median_ms": 9000,
                        "p95_ms": 10000,
                        "min_ms": 8000,
                        "max_ms": 10000,
                    },
                    "phase_baseline": {
                        "median_ms": 6500,
                        "p95_ms": 7000,
                        "min_ms": 6000,
                        "max_ms": 7000,
                    },
                    "elapsed_budget": {
                        "status": "over_budget",
                        "latest_ms": 10000,
                        "budget_ms": 8000,
                        "baseline_samples": 1,
                        "usage_percent": 125,
                        "over_budget_by_ms": 2000,
                        "source": "prior_p95_ms",
                    },
                    "phase_budget": {
                        "status": "over_budget",
                        "latest_ms": 7000,
                        "budget_ms": 6000,
                        "baseline_samples": 1,
                        "usage_percent": 117,
                        "over_budget_by_ms": 1000,
                        "source": "prior_p95_ms",
                    },
                    "latest_elapsed_vs_p95_percent": 100,
                    "latest_phase_vs_p95_percent": 100,
                    "readiness_scope": "execution_loop",
                    "trading_impact": "protective_blocker",
                    "latest_details": (
                        "ready api_key=[redacted] Authorization: [redacted]"
                    ),
                },
            },
        }
    ]
    latest_details = report["startup_timings"][0]["phases"]["startup"]["latest_details"]
    assert "AKIA123" not in latest_details
    assert "TOKEN123" not in latest_details
    assert summary["startup_timings"]["bots"] == 1
    assert summary["startup_timings"]["groups"][0]["bot"] == "binance/binance_01"
    assert (
        summary["startup_timings"]["groups"][0]["phases"]["startup"]["latest_details"]
        == "ready api_key=[redacted] Authorization: [redacted]"
    )
    assert brief["startup_timings"] == {
        "bots": 1,
        "phases": 2,
        "over_budget_phases": 2,
        "incomplete_budget_phases": 0,
        "invalid_or_missing_budget_assessments": 0,
        "elapsed_budget_status_counts": {"over_budget": 2},
        "phase_budget_status_counts": {"over_budget": 2},
        "startup_phase_bots": 1,
        "max_latest_elapsed_ms": 10000,
        "max_latest_phase_ms": 7000,
        "max_startup_elapsed_ms": 10000,
        "readiness_scope_counts": {
            "account_critical": 1,
            "execution_loop": 1,
        },
        "readiness_scope_elapsed_ms_max": {
            "account_critical": 3000,
            "execution_loop": 10000,
        },
    }


def test_live_smoke_report_startup_budget_no_baseline(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.startup_timing",
                seq=1,
                ts=1000,
                level="debug",
                reason_code="startup_phase_ready",
                data={
                    "phase": "account",
                    "elapsed_ms": 2000,
                    "since_previous_ms": 2000,
                    "readiness_scope": "held_position_protective",
                    "trading_impact": "diagnostics_only",
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    phase = report["startup_timings"][0]["phases"]["account"]

    assert phase["elapsed_budget"] == {
        "status": "no_baseline",
        "latest_ms": 2000,
        "budget_ms": None,
        "baseline_samples": 0,
        "usage_percent": None,
        "over_budget_by_ms": None,
        "source": "prior_p95_ms",
    }
    assert phase["phase_budget"]["status"] == "no_baseline"
    assert "readiness_scope" not in phase
    assert "trading_impact" not in phase
    brief = summarize_live_smoke_report_brief(report)
    assert "readiness_scope_counts" not in brief["startup_timings"]
    assert brief["startup_timings"]["elapsed_budget_status_counts"] == {
        "no_baseline": 1
    }
    assert brief["startup_timings"]["phase_budget_status_counts"] == {"no_baseline": 1}
    assert brief["startup_timings"]["incomplete_budget_phases"] == 1
    assert brief["startup_timings"]["invalid_or_missing_budget_assessments"] == 0


def test_live_smoke_report_prefers_event_configured_startup_budgets(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.startup_timing",
                seq=1,
                ts=1000,
                reason_code="startup_phase_ready",
                data={
                    "phase": "account",
                    "elapsed_ms": 2_000,
                    "since_previous_ms": 2_000,
                },
            ),
            _monitor_row(
                event_type="bot.startup_timing",
                seq=2,
                ts=2000,
                reason_code="startup_phase_ready",
                data={
                    "phase": "account",
                    "elapsed_ms": 3_000,
                    "since_previous_ms": 3_000,
                    "budget_source": "config",
                    "elapsed_budget_ms": 2_500,
                    "since_previous_budget_ms": 5_000,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    phase = report["startup_timings"][0]["phases"]["account"]

    assert phase["elapsed_budget"] == {
        "status": "over_budget",
        "latest_ms": 3_000,
        "budget_ms": 2_500,
        "baseline_samples": 1,
        "usage_percent": 120,
        "over_budget_by_ms": 500,
        "source": "config",
    }
    assert phase["phase_budget"] == {
        "status": "within_budget",
        "latest_ms": 3_000,
        "budget_ms": 5_000,
        "baseline_samples": 1,
        "usage_percent": 60,
        "over_budget_by_ms": 0,
        "source": "config",
    }


def test_live_smoke_report_marks_malformed_configured_budget_incomplete(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.startup_timing",
                seq=1,
                ts=1000,
                reason_code="startup_phase_ready",
                data={
                    "phase": "account",
                    "elapsed_ms": 2_000,
                    "since_previous_ms": 2_000,
                    "budget_source": "config",
                    "elapsed_budget_ms": "bad",
                },
            )
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    phase = report["startup_timings"][0]["phases"]["account"]
    brief = summarize_live_smoke_report_brief(report)

    assert phase["elapsed_budget"]["status"] == "invalid_budget"
    assert phase["elapsed_budget"]["source"] == "config"
    assert brief["startup_timings"]["elapsed_budget_status_counts"] == {
        "invalid_budget": 1
    }
    assert brief["startup_timings"]["incomplete_budget_phases"] == 1
    assert brief["startup_timings"]["invalid_or_missing_budget_assessments"] == 1


def test_brief_startup_timings_counts_budget_coverage_and_malformed_metadata():
    brief = smoke_report_module._brief_startup_timings(
        [
            {
                "phases": {
                    "available": {
                        "elapsed_budget": {"status": "within_budget"},
                        "phase_budget": {"status": "over_budget"},
                    },
                    "no-baseline": {
                        "elapsed_budget": {"status": "no_baseline"},
                        "phase_budget": {"status": "within_budget"},
                    },
                    "unavailable": {
                        "elapsed_budget": {"status": "unavailable"},
                        "phase_budget": {"status": "no_baseline"},
                    },
                    "malformed": {
                        "elapsed_budget": None,
                        "phase_budget": {"status": []},
                    },
                }
            }
        ]
    )

    assert brief == {
        "bots": 1,
        "phases": 4,
        "over_budget_phases": 1,
        "incomplete_budget_phases": 3,
        "invalid_or_missing_budget_assessments": 2,
        "elapsed_budget_status_counts": {
            "no_baseline": 1,
            "unavailable": 2,
            "within_budget": 1,
        },
        "phase_budget_status_counts": {
            "no_baseline": 1,
            "over_budget": 1,
            "unavailable": 1,
            "within_budget": 1,
        },
        "startup_phase_bots": 0,
    }


def test_live_smoke_report_startup_readiness_resets_on_bot_started(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "2026-07-10T00-00-00.ndjson",
        [
            _monitor_row(
                event_type="bot.startup_timing",
                seq=1,
                ts=1000,
                data={
                    "phase": "hsl",
                    "elapsed_ms": 9000,
                    "since_previous_ms": 6000,
                    "readiness_scope": "held_position_protective",
                    "trading_impact": "protective_blocker",
                },
            ),
            _monitor_row(
                event_type="bot.startup_timing",
                seq=2,
                ts=2000,
                data={
                    "phase": "full-warmup",
                    "elapsed_ms": 15000,
                    "since_previous_ms": 6000,
                    "readiness_scope": "background_candles_complete",
                    "trading_impact": "entry_blocker",
                },
            ),
        ],
    )
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(event_type="bot.started", seq=3, ts=3000),
            _monitor_row(
                event_type="bot.startup_timing",
                seq=4,
                ts=4000,
                data={
                    "phase": "account",
                    "elapsed_ms": 1000,
                    "since_previous_ms": 1000,
                    "readiness_scope": "account_critical",
                    "trading_impact": "protective_blocker",
                },
            ),
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        max_event_files_per_bot=2,
    )
    startup = report["startup_timings"]

    assert len(startup) == 1
    assert set(startup[0]["phases"]) == {"account"}
    summary = summarize_live_smoke_report(report)
    assert set(summary["startup_timings"]["groups"][0]["phases"]) == {"account"}
    assert summarize_live_smoke_report_brief(report)["startup_timings"] == {
        "bots": 1,
        "phases": 1,
        "over_budget_phases": 0,
        "incomplete_budget_phases": 1,
        "invalid_or_missing_budget_assessments": 0,
        "elapsed_budget_status_counts": {"no_baseline": 1},
        "phase_budget_status_counts": {"no_baseline": 1},
        "startup_phase_bots": 0,
        "max_latest_elapsed_ms": 1000,
        "max_latest_phase_ms": 1000,
        "readiness_scope_counts": {"account_critical": 1},
        "readiness_scope_elapsed_ms_max": {"account_critical": 1000},
    }


def test_live_smoke_report_startup_budget_keeps_prior_restart_samples(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "2026-07-10T00-00-00.ndjson",
        [
            _monitor_row(event_type="bot.started", seq=1, ts=1000),
            _monitor_row(
                event_type="bot.startup_timing",
                seq=2,
                ts=2000,
                data={
                    "phase": "account",
                    "elapsed_ms": 1000,
                    "since_previous_ms": 1000,
                },
            ),
        ],
    )
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(event_type="bot.started", seq=3, ts=3000),
            _monitor_row(
                event_type="bot.startup_timing",
                seq=4,
                ts=4000,
                data={
                    "phase": "account",
                    "elapsed_ms": 2000,
                    "since_previous_ms": 2000,
                },
            ),
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        max_event_files_per_bot=2,
    )
    phase = report["startup_timings"][0]["phases"]["account"]

    assert phase["latest_elapsed_ms"] == 2000
    assert phase["samples"] == 2
    assert phase["elapsed_budget"] == {
        "status": "over_budget",
        "latest_ms": 2000,
        "budget_ms": 1000,
        "baseline_samples": 1,
        "usage_percent": 200,
        "over_budget_by_ms": 1000,
        "source": "prior_p95_ms",
    }


def test_live_smoke_report_startup_phase_uses_stage_only_as_legacy_fallback(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.startup_timing",
                seq=1,
                ts=1000,
                data={
                    "stage": "hsl",
                    "elapsed_ms": 1000,
                    "since_previous_ms": 1000,
                },
            ),
            _monitor_row(
                event_type="bot.startup_timing",
                seq=2,
                ts=2000,
                data={
                    "phase": "account",
                    "stage": "hsl",
                    "elapsed_ms": 2000,
                    "since_previous_ms": 1000,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert set(report["startup_timings"][0]["phases"]) == {"hsl"}


def test_live_smoke_report_summarizes_shutdown_events(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.stopping",
                seq=1,
                ts=1000,
                status="started",
                reason_code="shutdown_gracefully",
                data={"reason": "shutdown_gracefully"},
            ),
            _monitor_row(
                event_type="bot.shutdown.stage",
                seq=2,
                ts=2000,
                status="degraded",
                level="warning",
                reason_code="maintainers_timeout",
                message="shutdown delayed in /Users/alice/passivbot for alice_01",
                data={
                    "stage": "maintainers_timeout",
                    "elapsed_s": 6.25,
                    "task_count": 4,
                    "timeout_s": 5.0,
                    "error_type": "RuntimeError",
                    "error": "api_key=AKIA123 Authorization: Bearer TOKEN123",
                },
            ),
            _monitor_row(
                event_type="bot.stopped",
                seq=3,
                ts=3000,
                status="succeeded",
                reason_code="shutdown_gracefully",
                data={"reason": "shutdown_gracefully", "elapsed_s": 7.5},
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report, max_groups=2)
    brief = summarize_live_smoke_report_brief(report)

    assert report["ok"] is True
    assert report["attention"] is True
    assert report["shutdown_events"]["total"] == 3
    assert report["shutdown_events"]["event_types"] == {
        "bot.stopping": 1,
        "bot.shutdown.stage": 1,
        "bot.stopped": 1,
    }
    assert report["shutdown_events"]["lifecycle"] == {
        "proof_scope": "distinct_observed_bots",
        "coverage_complete": True,
        "identity_complete": True,
        "invalid_identity_events": 0,
        "observed_bots": 1,
        "complete_bots": 1,
        "incomplete_bots": 0,
        "rows_truncated": False,
        "rows": [
            {
                "bot": "binance/binance_01",
                "state": "complete",
                "latest_boundary": "stopped",
                "latest_ts": 3000,
            }
        ],
    }
    assert [group["event_type"] for group in report["shutdown_events"]["groups"]] == [
        "bot.stopped",
        "bot.shutdown.stage",
        "bot.stopping",
    ]
    stage_group = report["shutdown_events"]["groups"][1]
    assert stage_group["reason_code"] == "maintainers_timeout"
    assert stage_group["status"] == "degraded"
    assert stage_group["latest_data"]["elapsed_s"] == 6.25
    assert stage_group["latest_data"]["task_count"] == 4
    assert stage_group["latest_data"]["error_type"] == "RuntimeError"
    assert "AKIA123" not in stage_group["latest_data"]["error"]
    assert "TOKEN123" not in stage_group["latest_data"]["error"]
    assert "latest_message" not in stage_group
    assert "alice" not in json.dumps(report["shutdown_events"], sort_keys=True)
    assert summary["shutdown_events"]["total"] == 3
    assert summary["shutdown_events"]["groups_truncated"] is True
    assert len(summary["shutdown_events"]["groups"]) == 2
    assert summary["shutdown_events"]["lifecycle"] == report["shutdown_events"][
        "lifecycle"
    ] | {"rows_truncated": False}
    assert brief["shutdown_events"] == {
        "total": 3,
        "event_types": {
            "bot.stopping": 1,
            "bot.shutdown.stage": 1,
            "bot.stopped": 1,
        },
        "lifecycle": {
            "observed_bots": 1,
            "complete_bots": 1,
            "incomplete_bots": 0,
        },
    }


def test_live_smoke_report_shutdown_lifecycle_is_neutral_without_boundaries(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [_monitor_row(event_type="cycle.completed", seq=1, ts=1000)],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    brief = summarize_live_smoke_report_brief(report)

    assert report["ok"] is True
    assert report["attention"] is False
    assert report["hard_failures"] == 0
    assert report["shutdown_events"]["lifecycle"] == {
        "proof_scope": "distinct_observed_bots",
        "coverage_complete": True,
        "identity_complete": True,
        "invalid_identity_events": 0,
        "observed_bots": 0,
        "complete_bots": 0,
        "incomplete_bots": 0,
        "rows_truncated": False,
        "rows": [],
    }
    assert brief["shutdown_events"]["lifecycle"] == {
        "observed_bots": 0,
        "complete_bots": 0,
        "incomplete_bots": 0,
    }


def test_live_smoke_report_shutdown_lifecycle_excludes_unknown_identities(tmp_path):
    events_dir = tmp_path / "monitor" / "unknown_exchange" / "unknown_user" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.stopping",
                seq=1,
                ts=1000,
                exchange="unknown_exchange",
                user="unknown_user",
            ),
            _monitor_row(
                event_type="bot.stopped",
                seq=2,
                ts=2000,
                exchange="unknown_exchange",
                user="unknown_user",
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["ok"] is True
    assert report["shutdown_events"]["lifecycle"] == {
        "proof_scope": "distinct_observed_bots",
        "coverage_complete": True,
        "identity_complete": False,
        "invalid_identity_events": 2,
        "observed_bots": 0,
        "complete_bots": 0,
        "incomplete_bots": 0,
        "rows_truncated": False,
        "rows": [],
    }


def test_live_smoke_report_shutdown_lifecycle_excludes_inconsistent_identity(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    row = _monitor_row(event_type="bot.stopping", seq=1, ts=1000)
    row["payload"]["_live_event"]["user"] = "other_user"
    _write_ndjson(events_dir / "current.ndjson", [row])

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    lifecycle = report["shutdown_events"]["lifecycle"]
    assert lifecycle["identity_complete"] is False
    assert lifecycle["invalid_identity_events"] == 1
    assert lifecycle["observed_bots"] == 0


def test_live_smoke_report_shutdown_lifecycle_refreshes_merged_identity_validity(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    valid = _monitor_row(event_type="bot.stopping", seq=1, ts=1000)
    invalid = _monitor_row(event_type="bot.stopping", seq=2, ts=2000)
    invalid["user"] = "other_user"
    _write_ndjson(events_dir / "current.ndjson", [valid, invalid])

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    lifecycle = report["shutdown_events"]["lifecycle"]
    assert lifecycle["identity_complete"] is False
    assert lifecycle["invalid_identity_events"] == 1
    assert lifecycle["observed_bots"] == 0


def test_live_smoke_report_shutdown_lifecycle_rows_are_bounded(tmp_path):
    monitor_root = tmp_path / "monitor"
    for index in range(smoke_report_module.SHUTDOWN_EVENT_GROUP_LIMIT + 1):
        events_dir = monitor_root / "binance" / f"bot_{index:02d}" / "events"
        _write_ndjson(
            events_dir / "current.ndjson",
            [
                _monitor_row(
                    event_type="bot.stopping",
                    seq=index + 1,
                    ts=1000 + index,
                    user=f"bot_{index:02d}",
                )
            ],
        )

    report = build_live_smoke_report(monitor_root, logs_root=None)
    lifecycle = report["shutdown_events"]["lifecycle"]

    assert (
        lifecycle["observed_bots"] == smoke_report_module.SHUTDOWN_EVENT_GROUP_LIMIT + 1
    )
    assert lifecycle["rows_truncated"] is True
    assert len(lifecycle["rows"]) == smoke_report_module.SHUTDOWN_EVENT_GROUP_LIMIT


def test_live_smoke_report_shutdown_lifecycle_marks_tail_limited_coverage_incomplete(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(event_type="bot.stopping", seq=1, ts=1000),
            _monitor_row(event_type="bot.stopped", seq=2, ts=2000),
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        event_tail_lines=1,
    )

    lifecycle = report["shutdown_events"]["lifecycle"]
    assert lifecycle["coverage_complete"] is False
    assert lifecycle["observed_bots"] == 1
    assert lifecycle["complete_bots"] == 0


def test_live_smoke_report_shutdown_lifecycle_uses_latest_event_position_across_files(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.stopping",
                seq=30,
                ts=1000,
                user="complete",
            ),
            _monitor_row(
                event_type="bot.stopping",
                seq=40,
                ts=4000,
                user="incomplete",
            ),
        ],
    )
    _write_ndjson(
        events_dir / "2026-07-10T00-00-00.ndjson",
        [
            _monitor_row(
                event_type="bot.stopped",
                seq=20,
                ts=2000,
                user="complete",
            ),
            _monitor_row(
                event_type="bot.stopped",
                seq=10,
                ts=3000,
                user="incomplete",
            ),
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        max_event_files_per_bot=2,
    )

    assert report["shutdown_events"]["lifecycle"] == {
        "proof_scope": "distinct_observed_bots",
        "coverage_complete": True,
        "identity_complete": True,
        "invalid_identity_events": 0,
        "observed_bots": 2,
        "complete_bots": 1,
        "incomplete_bots": 1,
        "rows_truncated": False,
        "rows": [
            {
                "bot": "binance/incomplete",
                "state": "incomplete",
                "latest_boundary": "stopping",
                "latest_ts": 4000,
            },
            {
                "bot": "binance/complete",
                "state": "complete",
                "latest_boundary": "stopped",
                "latest_ts": 2000,
            },
        ],
    }


def test_live_smoke_report_shutdown_lifecycle_does_not_reuse_older_completion(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(event_type="bot.stopping", seq=1, ts=1000),
            _monitor_row(event_type="bot.stopped", seq=2, ts=2000),
            _monitor_row(event_type="bot.stopping", seq=3, ts=3000),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    lifecycle = report["shutdown_events"]["lifecycle"]
    assert lifecycle["observed_bots"] == 1
    assert lifecycle["complete_bots"] == 0
    assert lifecycle["incomplete_bots"] == 1
    assert lifecycle["rows"] == [
        {
            "bot": "binance/binance_01",
            "state": "incomplete",
            "latest_boundary": "stopping",
            "latest_ts": 3000,
        }
    ]


def test_live_smoke_report_summarizes_recent_risk_events(tmp_path):
    events_dir = tmp_path / "monitor" / "bybit" / "bybit_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="hsl.status",
                seq=1,
                ts=1000,
                symbol="ZEC/USDT:USDT",
                pside="long",
                reason_code="green",
                data={
                    "signal_mode": "coin",
                    "tier": "green",
                    "dist_to_red": 0.09,
                    "drawdown_score": 0.01,
                    "red_threshold": 0.10,
                },
            ),
            _monitor_row(
                event_type="hsl.status",
                seq=2,
                ts=2000,
                symbol="ZEC/USDT:USDT",
                pside="long",
                reason_code="yellow",
                ids={"cycle_id": "cy_risk_1"},
                data={
                    "signal_mode": "coin",
                    "tier": "yellow",
                    "dist_to_red": 0.04,
                    "drawdown_score": 0.06,
                    "red_threshold": 0.10,
                },
            ),
            _monitor_row(
                event_type="hsl.status",
                seq=3,
                ts=3000,
                symbol="ZEC/USDT:USDT",
                pside="long",
                reason_code="yellow",
                ids={"cycle_id": "cy_risk_2"},
                data={
                    "signal_mode": "coin",
                    "tier": "yellow",
                    "dist_to_red": 0.02,
                    "drawdown_score": 0.08,
                    "red_threshold": 0.10,
                },
            ),
            _monitor_row(
                event_type="risk.mode_changed",
                seq=4,
                ts=4000,
                pside="long",
                reason_code="hsl_runtime_forced_modes",
                ids={"cycle_id": "cy_risk_3"},
                data={
                    "action": "forced_modes",
                    "previous_mode": "normal",
                    "mode": "panic",
                },
            ),
            _monitor_row(
                event_type="hsl.red_finalized_without_order",
                seq=5,
                ts=4500,
                symbol="ZEC/USDT:USDT",
                pside="long",
                reason_code="hsl_red_finalized_without_exchange_order",
                ids={"cycle_id": "cy_risk_4"},
                data={
                    "no_exchange_close_needed": True,
                    "exchange_close_order_submitted": False,
                    "panic_order_submitted_count": 0,
                    "symbol_position_open": False,
                    "position_count": 0,
                    "entry_orders": 0,
                    "nonpanic_close_orders": 0,
                    "flat_confirmations": 2,
                    "stop_event_timestamp_ms": 4300,
                    "stop_event_anchor_source": "current_time_fallback",
                    "stop_event_anchor_timestamp_ms": 4300,
                    "stop_event_anchor_fallback_used": True,
                    "cooldown_until_ms": 999999,
                    "drawdown_raw": 0.42,
                    "balance": 12345.67,
                    "secret_marker": "flat-secret",
                },
            ),
            _monitor_row(
                event_type="unstuck.selection",
                seq=6,
                ts=5000,
                symbol="SUI/USDT:USDT",
                pside="long",
                reason_code="unstuck_selection",
                ids={"cycle_id": "cy_risk_5"},
                data={
                    "allowance": -12.3,
                    "signed_entry_distance_fraction": 0.1,
                    "changed": True,
                },
            ),
            _monitor_row(
                event_type="unstuck.status",
                seq=7,
                ts=6000,
                reason_code="unstuck_status",
                ids={"cycle_id": "cy_risk_6"},
                data={
                    "changed": True,
                    "status_counts": {"disabled": 1, "ok": 1},
                    "over_budget_sides": ["long"],
                    "sides": {
                        "long": {
                            "allowance": -0.6064111797120435,
                            "loss_allowance_fraction": 0.01,
                            "over_budget": True,
                        },
                    },
                    "balance": 12345.67,
                    "secret_marker": "unstuck-secret",
                },
            ),
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        since_ms=1500,
    )

    assert report["ok"] is True
    assert report["attention"] is False
    assert report["risk_events"] == {
        "total": 6,
        "groups_truncated": False,
        "event_types": {
            "hsl.red_finalized_without_order": 1,
            "hsl.status": 2,
            "risk.mode_changed": 1,
            "unstuck.selection": 1,
            "unstuck.status": 1,
        },
        "hsl_flat_finalization_anchors": {
            "total": 1,
            "source_counts": {"current_time_fallback": 1},
            "fallback_used": 1,
            "fallback_used_percent": 100.0,
            "bots": 1,
            "symbols": {
                "count": 1,
                "sample": ["ZEC/USDT:USDT"],
                "truncated": 0,
            },
        },
        "hsl_status": {
            "total": 2,
            "bots": 1,
            "symbols": {
                "count": 1,
                "sample": ["ZEC/USDT:USDT"],
                "truncated": 0,
            },
            "tier_counts": {"yellow": 2},
            "signal_mode_counts": {"coin": 2},
            "closest_to_red": [
                {
                    "bot": "binance/binance_01",
                    "symbol": "ZEC/USDT:USDT",
                    "pside": "long",
                    "tier": "yellow",
                    "signal_mode": "coin",
                    "red_threshold_gap_fraction": 0.02,
                    "drawdown_threshold_fraction": 0.1,
                    "red_threshold_proximity_percent": 80.0,
                    "latest_ts": 3000,
                },
            ],
            "closest_to_red_truncated": 0,
        },
        "attention_groups": [
            {
                "bot": "binance/binance_01",
                "event_type": "hsl.red_finalized_without_order",
                "reason_code": "hsl_red_finalized_without_exchange_order",
                "status": "succeeded",
                "level": "info",
                "symbol": "ZEC/USDT:USDT",
                "pside": "long",
                "component": "test",
                "count": 1,
                "latest_ts": 4500,
                "latest_data": {
                    "cooldown_until_ms": 999999,
                    "entry_orders": 0,
                    "exchange_close_order_submitted": False,
                    "flat_confirmations": 2,
                    "no_exchange_close_needed": True,
                    "nonpanic_close_orders": 0,
                    "panic_order_submitted_count": 0,
                    "position_count": 0,
                    "stop_event_anchor_fallback_used": True,
                    "stop_event_anchor_source": "current_time_fallback",
                    "stop_event_anchor_timestamp_ms": 4300,
                    "stop_event_timestamp_ms": 4300,
                    "symbol_position_open": False,
                },
            },
            {
                "bot": "binance/binance_01",
                "event_type": "risk.mode_changed",
                "reason_code": "hsl_runtime_forced_modes",
                "status": "succeeded",
                "level": "info",
                "pside": "long",
                "component": "test",
                "count": 1,
                "latest_ts": 4000,
                "latest_data": {
                    "action": "forced_modes",
                    "mode": "panic",
                    "previous_mode": "normal",
                },
            },
        ],
        "attention_groups_truncated": False,
        "groups": [
            {
                "bot": "binance/binance_01",
                "event_type": "unstuck.status",
                "reason_code": "unstuck_status",
                "status": "succeeded",
                "level": "info",
                "component": "test",
                "count": 1,
                "latest_ts": 6000,
                "latest_data": {
                    "changed": True,
                    "status_counts": {"disabled": 1, "ok": 1},
                    "over_budget_sides": ["long"],
                },
                "latest_ids": {"cycle_id": "cy_risk_6"},
            },
            {
                "bot": "binance/binance_01",
                "event_type": "unstuck.selection",
                "reason_code": "unstuck_selection",
                "status": "succeeded",
                "level": "info",
                "symbol": "SUI/USDT:USDT",
                "pside": "long",
                "component": "test",
                "count": 1,
                "latest_ts": 5000,
                "latest_data": {
                    "changed": True,
                    "signed_entry_distance_fraction": 0.1,
                },
                "latest_ids": {"cycle_id": "cy_risk_5"},
            },
            {
                "bot": "binance/binance_01",
                "event_type": "hsl.red_finalized_without_order",
                "reason_code": "hsl_red_finalized_without_exchange_order",
                "status": "succeeded",
                "level": "info",
                "symbol": "ZEC/USDT:USDT",
                "pside": "long",
                "component": "test",
                "count": 1,
                "latest_ts": 4500,
                "latest_data": {
                    "cooldown_until_ms": 999999,
                    "stop_event_timestamp_ms": 4300,
                    "stop_event_anchor_source": "current_time_fallback",
                    "stop_event_anchor_timestamp_ms": 4300,
                    "stop_event_anchor_fallback_used": True,
                    "no_exchange_close_needed": True,
                    "exchange_close_order_submitted": False,
                    "panic_order_submitted_count": 0,
                    "symbol_position_open": False,
                    "position_count": 0,
                    "entry_orders": 0,
                    "nonpanic_close_orders": 0,
                    "flat_confirmations": 2,
                },
                "latest_ids": {"cycle_id": "cy_risk_4"},
            },
            {
                "bot": "binance/binance_01",
                "event_type": "risk.mode_changed",
                "reason_code": "hsl_runtime_forced_modes",
                "status": "succeeded",
                "level": "info",
                "pside": "long",
                "component": "test",
                "count": 1,
                "latest_ts": 4000,
                "latest_data": {
                    "action": "forced_modes",
                    "mode": "panic",
                    "previous_mode": "normal",
                },
                "latest_ids": {"cycle_id": "cy_risk_3"},
            },
            {
                "bot": "binance/binance_01",
                "event_type": "hsl.status",
                "reason_code": "yellow",
                "status": "succeeded",
                "level": "info",
                "symbol": "ZEC/USDT:USDT",
                "pside": "long",
                "component": "test",
                "count": 2,
                "latest_ts": 3000,
                "latest_data": {
                    "signal_mode": "coin",
                    "tier": "yellow",
                    "drawdown_score": 0.08,
                    "dist_to_red": 0.02,
                    "red_threshold": 0.10,
                },
                "latest_ids": {"cycle_id": "cy_risk_2"},
            },
        ],
    }
    rendered = json.dumps(report["risk_events"], sort_keys=True)
    assert "12345.67" not in rendered
    assert "0.42" not in rendered
    assert "flat-secret" not in rendered
    assert "unstuck-secret" not in rendered
    summary = summarize_live_smoke_report(report)
    summary_risk_json = json.dumps(summary["risk_events"], sort_keys=True)
    assert "drawdown_raw" not in summary_risk_json
    assert "signed_entry_distance_fraction" not in summary_risk_json
    assert summary["risk_events"]["hsl_flat_finalization_anchors"] == {
        "total": 1,
        "source_counts": {"current_time_fallback": 1},
        "fallback_used": 1,
        "fallback_used_percent": 100.0,
        "bots": 1,
        "symbols": {
            "count": 1,
            "sample": ["ZEC/USDT:USDT"],
            "truncated": 0,
        },
    }
    assert summary["risk_events"]["hsl_status"]["closest_to_red"] == [
        {
            "bot": "binance/binance_01",
            "symbol": "ZEC/USDT:USDT",
            "pside": "long",
            "tier": "yellow",
            "signal_mode": "coin",
            "red_threshold_proximity_percent": 80.0,
            "latest_ts": 3000,
        }
    ]
    brief = summarize_live_smoke_report_brief(report)
    assert brief["risk_events"]["hsl_flat_finalization_anchors"] == {
        "total": 1,
        "source_counts": {"current_time_fallback": 1},
        "fallback_used": 1,
        "fallback_used_percent": 100.0,
        "bots": 1,
        "symbols": {
            "count": 1,
            "sample": ["ZEC/USDT:USDT"],
            "truncated": 0,
        },
    }
    assert brief["risk_events"]["hsl_status"] == {
        "total": 2,
        "bots": 1,
        "symbols": {
            "count": 1,
            "sample": ["ZEC/USDT:USDT"],
            "truncated": 0,
        },
        "tier_counts": {"yellow": 2},
        "signal_mode_counts": {"coin": 2},
        "closest_to_red": [
            {
                "bot": "binance/binance_01",
                "symbol": "ZEC/USDT:USDT",
                "pside": "long",
                "tier": "yellow",
                "signal_mode": "coin",
                "red_threshold_proximity_percent": 80.0,
                "latest_ts": 3000,
            }
        ],
        "closest_to_red_truncated": 0,
    }
    assert brief["risk_events"]["latest_groups"] == [
        {
            "bot": "binance/binance_01",
            "event_type": "unstuck.status",
            "reason_code": "unstuck_status",
            "status": "succeeded",
            "level": "info",
            "component": "test",
            "count": 1,
            "latest_ts": 6000,
            "latest_data": {
                "changed": True,
                "over_budget_sides": ["long"],
                "status_counts": {"disabled": 1, "ok": 1},
            },
        },
        {
            "bot": "binance/binance_01",
            "event_type": "unstuck.selection",
            "reason_code": "unstuck_selection",
            "status": "succeeded",
            "level": "info",
            "symbol": "SUI/USDT:USDT",
            "pside": "long",
            "component": "test",
            "count": 1,
            "latest_ts": 5000,
            "latest_data": {"changed": True},
        },
        {
            "bot": "binance/binance_01",
            "event_type": "hsl.red_finalized_without_order",
            "reason_code": "hsl_red_finalized_without_exchange_order",
            "status": "succeeded",
            "level": "info",
            "symbol": "ZEC/USDT:USDT",
            "pside": "long",
            "component": "test",
            "count": 1,
            "latest_ts": 4500,
            "latest_data": {
                "cooldown_until_ms": 999999,
                "entry_orders": 0,
                "exchange_close_order_submitted": False,
                "flat_confirmations": 2,
                "no_exchange_close_needed": True,
                "nonpanic_close_orders": 0,
                "panic_order_submitted_count": 0,
                "position_count": 0,
                "stop_event_anchor_fallback_used": True,
                "stop_event_anchor_source": "current_time_fallback",
                "stop_event_anchor_timestamp_ms": 4300,
                "stop_event_timestamp_ms": 4300,
                "symbol_position_open": False,
            },
        },
        {
            "bot": "binance/binance_01",
            "event_type": "risk.mode_changed",
            "reason_code": "hsl_runtime_forced_modes",
            "status": "succeeded",
            "level": "info",
            "pside": "long",
            "component": "test",
            "count": 1,
            "latest_ts": 4000,
            "latest_data": {
                "action": "forced_modes",
                "mode": "panic",
                "previous_mode": "normal",
            },
        },
        {
            "bot": "binance/binance_01",
            "event_type": "hsl.status",
            "reason_code": "yellow",
            "status": "succeeded",
            "level": "info",
            "symbol": "ZEC/USDT:USDT",
            "pside": "long",
            "component": "test",
            "count": 2,
            "latest_ts": 3000,
            "latest_data": {
                "signal_mode": "coin",
                "tier": "yellow",
            },
        },
    ]
    assert brief["risk_events"]["latest_groups_truncated"] is False
    assert brief["risk_events"]["attention_groups"] == [
        {
            "bot": "binance/binance_01",
            "event_type": "hsl.red_finalized_without_order",
            "reason_code": "hsl_red_finalized_without_exchange_order",
            "status": "succeeded",
            "level": "info",
            "symbol": "ZEC/USDT:USDT",
            "pside": "long",
            "component": "test",
            "count": 1,
            "latest_ts": 4500,
            "latest_data": {
                "cooldown_until_ms": 999999,
                "entry_orders": 0,
                "exchange_close_order_submitted": False,
                "flat_confirmations": 2,
                "no_exchange_close_needed": True,
                "nonpanic_close_orders": 0,
                "panic_order_submitted_count": 0,
                "position_count": 0,
                "stop_event_anchor_fallback_used": True,
                "stop_event_anchor_source": "current_time_fallback",
                "stop_event_anchor_timestamp_ms": 4300,
                "stop_event_timestamp_ms": 4300,
                "symbol_position_open": False,
            },
        },
        {
            "bot": "binance/binance_01",
            "event_type": "risk.mode_changed",
            "reason_code": "hsl_runtime_forced_modes",
            "status": "succeeded",
            "level": "info",
            "pside": "long",
            "component": "test",
            "count": 1,
            "latest_ts": 4000,
            "latest_data": {
                "action": "forced_modes",
                "mode": "panic",
                "previous_mode": "normal",
            },
        },
    ]
    assert brief["risk_events"]["attention_groups_truncated"] is False
    assert "red_threshold_proximity_percent" in json.dumps(summary["risk_events"]["hsl_status"])
    assert "dist_to_red" not in json.dumps(summary["risk_events"]["hsl_status"])
    assert '"red_threshold":' not in json.dumps(brief["risk_events"]["hsl_status"])
    assert "drawdown_threshold_fraction" not in json.dumps(brief["risk_events"]["hsl_status"])
    assert "drawdown_raw" not in json.dumps(brief["risk_events"]["hsl_status"])
    brief_risk_json = json.dumps(brief["risk_events"], sort_keys=True)
    assert "latest_data" in brief_risk_json
    assert "allowance" not in brief_risk_json
    assert '"sides":' not in brief_risk_json
    assert "signed_entry_distance_fraction" not in brief_risk_json
    assert "drawdown_raw" not in brief_risk_json
    assert '"red_threshold":' not in brief_risk_json
    assert "drawdown_threshold_fraction" not in brief_risk_json
    assert "balance" not in brief_risk_json
    assert "flat-secret" not in brief_risk_json
    assert "unstuck-secret" not in brief_risk_json


def test_live_smoke_report_summarizes_hsl_cooldown_active_status(tmp_path):
    events_dir = tmp_path / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="hsl.status",
                seq=1,
                ts=1000,
                exchange="gateio",
                user="gateio_01",
                symbol="ZEC/USDT:USDT",
                pside="long",
                reason_code="cooldown_active",
                status="degraded",
                data={
                    "tier": "red",
                    "cooldown_remaining_seconds": 153446.467,
                    "cooldown_until_ms": 1783176761357,
                },
            ),
            _monitor_row(
                event_type="hsl.status",
                seq=2,
                ts=2000,
                exchange="gateio",
                user="gateio_01",
                symbol="NEAR/USDT:USDT",
                pside="long",
                reason_code="green",
                data={
                    "signal_mode": "coin",
                    "tier": "green",
                    "dist_to_red": 0.02,
                    "drawdown_score": 0.08,
                    "drawdown_threshold_fraction": 0.10,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    assert report["ok"] is True
    assert report["attention"] is True
    assert report["risk_events"]["hsl_status"]["tier_counts"] == {
        "green": 1,
        "red": 1,
    }
    assert report["risk_events"]["hsl_status"]["cooldown_active"] == [
        {
            "bot": "gateio/gateio_01",
            "symbol": "ZEC/USDT:USDT",
            "pside": "long",
            "tier": "red",
            "reason_code": "cooldown_active",
            "cooldown_remaining_seconds": 153446.467,
            "cooldown_until_ms": 1783176761357,
            "latest_ts": 1000,
        }
    ]
    assert summary["risk_events"]["hsl_status"]["cooldown_active"] == [
        {
            "bot": "gateio/gateio_01",
            "symbol": "ZEC/USDT:USDT",
            "pside": "long",
            "tier": "red",
            "reason_code": "cooldown_active",
            "cooldown_remaining_seconds": 153446.467,
            "cooldown_until_ms": 1783176761357,
            "latest_ts": 1000,
        }
    ]
    assert brief["risk_events"]["hsl_status"]["cooldown_active"] == [
        {
            "bot": "gateio/gateio_01",
            "symbol": "ZEC/USDT:USDT",
            "pside": "long",
            "tier": "red",
            "reason_code": "cooldown_active",
            "cooldown_remaining_seconds": 153446.467,
            "cooldown_until_ms": 1783176761357,
            "latest_ts": 1000,
        }
    ]
    assert brief["risk_events"]["hsl_status"]["cooldown_active_truncated"] == 0
    assert brief["problem_events"]["event_types"] == {"hsl.status": 1}


def test_live_smoke_report_summarizes_hsl_raw_red_pending(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="hsl.raw_red_pending",
                seq=1,
                ts=1000,
                exchange="kucoin",
                user="kucoin_01",
                symbol="ASTER/USDT:USDT",
                pside="long",
                reason_code="hsl_raw_red_pending_ema_confirmation",
                status="degraded",
                level="warning",
                ids={"cycle_id": "cy_pending"},
                data={
                    "signal_mode": "coin",
                    "tier": "yellow",
                    "drawdown_score": 0.08,
                    "drawdown_raw": 0.18,
                    "drawdown_ema": 0.08,
                    "dist_to_red": 0.03,
                    "ema_gap_to_red": 0.03,
                    "red_threshold": 0.10,
                    "raw_excess": 0.08,
                    "elapsed_minutes": 5,
                    "balance": 12345.67,
                    "secret_marker": "pending-secret",
                },
            ),
            _monitor_row(
                event_type="hsl.raw_red_pending",
                seq=2,
                ts=2000,
                exchange="kucoin",
                user="kucoin_01",
                symbol="ASTER/USDT:USDT",
                pside="long",
                reason_code="hsl_raw_red_pending_ema_confirmation",
                status="degraded",
                level="warning",
                ids={"cycle_id": "cy_pending_2"},
                data={
                    "signal_mode": "coin",
                    "tier": "red",
                    "drawdown_score": 0.095,
                    "drawdown_raw": 0.19,
                    "drawdown_ema": 0.095,
                    "dist_to_red": 0.005,
                    "ema_gap_to_red": 0.005,
                    "red_threshold": 0.10,
                    "raw_excess": 0.09,
                    "elapsed_minutes": 8,
                    "balance": 98765.43,
                    "secret_marker": "new-pending-secret",
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    assert report["ok"] is True
    assert report["attention"] is True
    assert report["risk_events"]["event_types"] == {"hsl.raw_red_pending": 2}
    assert report["risk_events"]["groups"][0]["count"] == 2
    assert report["risk_events"]["groups"][0]["latest_data"] == {
        "signal_mode": "coin",
        "tier": "red",
        "elapsed_minutes": 8,
    }
    assert report["risk_events"]["hsl_raw_red_pending"] == {
        "total": 2,
        "bots": 1,
        "symbols": {
            "count": 1,
            "sample": ["ASTER/USDT:USDT"],
            "truncated": 0,
        },
        "signal_mode_counts": {"coin": 2},
        "pending": [
            {
                "bot": "kucoin/kucoin_01",
                "symbol": "ASTER/USDT:USDT",
                "pside": "long",
                "tier": "red",
                "signal_mode": "coin",
                "red_threshold_proximity_percent": 95.0,
                "ema_red_threshold_gap_percent": 5.0,
                "elapsed_minutes": 8,
                "latest_ts": 2000,
            }
        ],
        "pending_truncated": 0,
    }
    assert summary["risk_events"]["hsl_raw_red_pending"] == {
        "total": 2,
        "bots": 1,
        "symbols": {
            "count": 1,
            "sample": ["ASTER/USDT:USDT"],
            "truncated": 0,
        },
        "signal_mode_counts": {"coin": 2},
        "pending_truncated": 0,
        "pending": [
            {
                "bot": "kucoin/kucoin_01",
                "symbol": "ASTER/USDT:USDT",
                "pside": "long",
                "tier": "red",
                "signal_mode": "coin",
                "red_threshold_proximity_percent": 95.0,
                "ema_red_threshold_gap_percent": 5.0,
                "elapsed_minutes": 8,
                "latest_ts": 2000,
            }
        ],
    }
    assert (
        brief["risk_events"]["hsl_raw_red_pending"]
        == summary["risk_events"]["hsl_raw_red_pending"]
    )
    rendered = json.dumps(report["risk_events"], sort_keys=True)
    assert "drawdown_score" not in rendered
    assert "drawdown_raw" not in rendered
    assert "drawdown_ema" not in rendered
    assert "dist_to_red" not in rendered
    assert '"red_threshold":' not in rendered
    assert "drawdown_threshold_fraction" not in rendered
    assert "raw_excess" not in rendered
    assert "12345.67" not in rendered
    assert "98765.43" not in rendered
    assert "pending-secret" not in rendered
    assert "new-pending-secret" not in rendered


def test_live_smoke_report_summarizes_cache_health(tmp_path):
    _write_ndjson(
        tmp_path / "monitor" / "binance" / "binance_01" / "events" / "current.ndjson",
        [
            _monitor_row(
                event_type="cache.warmup_decision",
                seq=1,
                ts=1000,
                reason_code="warmup_cache_decision",
                data={
                    "context": "startup_trading_ready",
                    "timeframe": "1m",
                    "symbol_count": 5,
                    "reused_count": 3,
                    "cold_count": 2,
                    "cold_path_required": True,
                    "reason_counts": {"warm_cache_accepted": 3, "missing_coverage": 2},
                    "elapsed_ms": 123,
                    "cache_path": "/root/passivbot/private-cache",
                },
            ),
            _monitor_row(
                event_type="cache.load.completed",
                seq=2,
                ts=2000,
                reason_code="candle_disk_load_completed",
                symbol="XLM/USDT:USDT",
                data={
                    "timeframe": "1m",
                    "loaded_rows": 120,
                    "source_days": {"primary": 1, "legacy": 1},
                    "elapsed_ms": 45,
                    "raw_payload": {"leak_marker": "raw-cache-row"},
                },
            ),
            _monitor_row(
                event_type="cache.flush.completed",
                seq=3,
                ts=3000,
                reason_code="candle_disk_flush_completed",
                symbol="XLM/USDT:USDT",
                data={
                    "timeframe": "1m",
                    "persisted_rows": 80,
                    "suppressed_count": 1,
                    "suppressed_rows": 4,
                },
            ),
        ],
    )

    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    cache = report["cache_health"]
    group = cache["groups"][0]
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    section = project_live_smoke_report_sections(report, ["cache"])

    assert cache["total"] == 3
    assert cache["bots"] == 1
    assert cache["event_types"] == {
        "cache.flush.completed": 1,
        "cache.load.completed": 1,
        "cache.warmup_decision": 1,
    }
    assert cache["cold_path_decisions"] == 1
    assert cache["loaded_rows"] == 120
    assert cache["persisted_rows"] == 80
    assert cache["reason_counts"] == {"missing_coverage": 2, "warm_cache_accepted": 3}
    assert cache["source_days"] == {"legacy": 1, "primary": 1}
    assert group["bot"] == "binance/binance_01"
    assert group["warmup_contexts"] == {"startup_trading_ready": 1}
    assert group["symbols"] == {"count": 1, "sample": ["XLM/USDT:USDT"], "truncated": 0}
    assert group["elapsed_ms"]["max_ms"] == 123
    assert group["latest_event_type"] == "cache.flush.completed"
    assert group["latest_data"] == {
        "timeframe": "1m",
        "persisted_rows": 80,
        "suppressed_count": 1,
        "suppressed_rows": 4,
    }
    assert summary["cache_health"]["cold_path_decisions"] == 1
    assert summary["cache_health"]["groups"][0]["latest_event_type"] == (
        "cache.flush.completed"
    )
    assert brief["cache"]["cold_path_decisions"] == 1
    assert brief["cache"]["groups"][0]["latest_data"] == group["latest_data"]
    assert "cache_health" in section
    assert "cache_health" in available_live_smoke_report_sections(report)
    rendered = json.dumps(report["cache_health"], sort_keys=True)
    assert "private-cache" not in rendered
    assert "raw-cache-row" not in rendered


def test_live_smoke_report_distinguishes_attention_and_hard_structured_events(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "bybit" / "bybit_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=1,
                ts=1000,
                status="failed",
                level="warning",
                reason_code="request_timeout",
            ),
            _monitor_row(
                event_type="bot.stopped",
                seq=2,
                ts=1100,
                status="failed",
                level="critical",
                reason_code="terminal_startup_failure",
            ),
            _monitor_row(
                event_type="hsl.red_triggered",
                seq=3,
                ts=1200,
                status="succeeded",
                level="info",
                reason_code="coin_red_stop_finalized",
                symbol="ZEC/USDT:USDT",
                pside="long",
                data={
                    "no_exchange_close_needed": True,
                    "exchange_close_order_submitted": False,
                    "panic_order_submitted_count": 0,
                    "symbol_position_open": False,
                },
            ),
        ],
    )

    attention_only = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        max_problem_events=1,
    )

    assert attention_only["ok"] is False
    assert attention_only["hard_problem_event_count"] == 1
    assert attention_only["problem_events"] == [
        {
            "event_type": "bot.stopped",
            "exchange": "binance",
            "hard": True,
            "level": "critical",
            "line": 2,
            "path": str(events_dir / "current.ndjson"),
            "reason_code": "terminal_startup_failure",
            "seq": 2,
            "status": "failed",
            "ts": 1100,
            "user": "binance_01",
        }
    ]

    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=1,
                ts=1000,
                status="failed",
                level="warning",
                reason_code="request_timeout",
            )
        ],
    )
    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    assert report["ok"] is True
    assert report["attention"] is True
    assert report["hard_failures"] == 0
    assert report["hard_problem_event_count"] == 0
    assert report["problem_events"][0]["hard"] is False


def test_live_smoke_report_retains_hard_problem_evidence_after_mixed_sample_eviction(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "bybit" / "bybit_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.stopped",
                seq=1,
                ts=1000,
                status="failed",
                level="critical",
                reason_code="terminal_startup_failure",
            ),
            _monitor_row(
                event_type="execution.create_failed",
                seq=2,
                ts=2000,
                status="failed",
                level="error",
                reason_code="exchange_exception",
            ),
            *[
                _monitor_row(
                    event_type="ema.unavailable",
                    seq=seq,
                    ts=seq * 1000,
                    status="degraded",
                    level="warning",
                    reason_code="required_ema_unavailable",
                )
                for seq in range(3, 6)
            ],
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        max_problem_events=2,
    )

    assert report["hard_problem_event_count"] == 2
    assert [event["seq"] for event in report["problem_events"]] == [4, 5]
    assert [event["hard"] for event in report["problem_events"]] == [False, False]
    assert report["hard_problem_events"] == {
        "count": 2,
        "retained": 2,
        "truncated": 0,
        "sample": [
            {
                "event_type": "bot.stopped",
                "exchange": "binance",
                "hard": True,
                "level": "critical",
                "line": 1,
                "path": str(events_dir / "current.ndjson"),
                "reason_code": "terminal_startup_failure",
                "seq": 1,
                "status": "failed",
                "ts": 1000,
                "user": "binance_01",
            },
            {
                "event_type": "execution.create_failed",
                "exchange": "binance",
                "hard": True,
                "level": "error",
                "line": 2,
                "path": str(events_dir / "current.ndjson"),
                "reason_code": "exchange_exception",
                "seq": 2,
                "status": "failed",
                "ts": 2000,
                "user": "binance_01",
            },
        ],
    }
    assert (
        summarize_live_smoke_report(report)["hard_problem_events"]
        == report["hard_problem_events"]
    )
    assert (
        summarize_live_smoke_report_brief(report)["hard_problem_events"]
        == report["hard_problem_events"]
    )


def test_live_smoke_report_hard_problem_evidence_respects_zero_sample_limit(tmp_path):
    events_dir = tmp_path / "monitor" / "bybit" / "bybit_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.stopped",
                seq=1,
                ts=1000,
                status="failed",
                level="critical",
                reason_code="terminal_startup_failure",
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=2,
                ts=2000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
            ),
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        max_problem_events=0,
    )

    assert report["problem_events"] == []
    assert report["hard_problem_event_count"] == 1
    assert report["hard_problem_events"] == {
        "count": 1,
        "retained": 0,
        "truncated": 1,
        "sample": [],
    }


def test_live_smoke_report_hard_problem_evidence_retains_latest_bounded_sample(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "bybit" / "bybit_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.stopped",
                seq=seq,
                ts=seq * 1000,
                status="failed",
                level="critical",
                reason_code=f"terminal_failure_{seq}",
            )
            for seq in range(1, 4)
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        max_problem_events=2,
    )

    assert report["hard_problem_event_count"] == 3
    assert report["hard_problem_events"] == {
        "count": 3,
        "retained": 2,
        "truncated": 1,
        "sample": report["problem_events"],
    }
    assert [event["seq"] for event in report["hard_problem_events"]["sample"]] == [
        2,
        3,
    ]


def test_live_smoke_report_projects_bounded_hard_problem_evidence(tmp_path):
    events_dir = tmp_path / "monitor" / "bybit" / "bybit_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.stopped",
                seq=seq,
                ts=seq * 1000,
                status="failed",
                level="critical",
                reason_code=f"terminal_failure_{seq}",
            )
            for seq in range(1, 8)
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        max_problem_events=7,
    )
    summary = summarize_live_smoke_report(report, max_groups=3)
    brief = summarize_live_smoke_report_brief(report)

    assert summary["hard_problem_events"] == {
        "count": 7,
        "retained": 3,
        "truncated": 4,
        "sample": report["hard_problem_events"]["sample"][-3:],
    }
    assert brief["hard_problem_events"] == {
        "count": 7,
        "retained": 5,
        "truncated": 2,
        "sample": report["hard_problem_events"]["sample"][-5:],
    }


def test_live_smoke_report_projects_zero_bound_hard_problem_evidence(tmp_path):
    events_dir = tmp_path / "monitor" / "bybit" / "bybit_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.stopped",
                seq=1,
                ts=1000,
                status="failed",
                level="critical",
                reason_code="terminal_startup_failure",
            )
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        max_problem_events=0,
    )
    expected = {"count": 1, "retained": 0, "truncated": 1, "sample": []}

    assert summarize_live_smoke_report(report)["hard_problem_events"] == expected
    assert summarize_live_smoke_report_brief(report)["hard_problem_events"] == expected


def test_live_smoke_report_summarizes_problem_event_groups(tmp_path):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="ema.unavailable",
                seq=1,
                ts=1000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_ema_1"},
                data={
                    "candidate_unavailable": {
                        "count": 1,
                        "sample": ["ZEC/USDT:USDT"],
                        "truncated": 0,
                    },
                    "unavailable": {
                        "count": 1,
                        "sample": ["ZEC/USDT:USDT"],
                        "truncated": 0,
                    },
                },
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=2,
                ts=2000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                ids={"cycle_id": "cy_ema_2"},
                data={
                    "candidate_unavailable": {
                        "count": 2,
                        "sample": ["XRP/USDT:USDT", "ZEC/USDT:USDT"],
                        "truncated": 0,
                    },
                    "unavailable": {
                        "count": 2,
                        "sample": ["XRP/USDT:USDT", "ZEC/USDT:USDT"],
                        "truncated": 0,
                    },
                },
            ),
            _monitor_row(
                event_type="bot.stopped",
                seq=3,
                ts=3000,
                status="failed",
                level="critical",
                reason_code="terminal_startup_failure",
                ids={"cycle_id": "cy_terminal"},
            ),
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        max_problem_events=1,
    )

    assert report["problem_event_count"] == 3
    assert len(report["problem_events"]) == 1
    assert report["problem_event_groups"] == {
        "total": 3,
        "groups_truncated": False,
        "event_types": {"ema.unavailable": 2, "bot.stopped": 1},
        "hard_event_types": {"bot.stopped": 1},
        "non_hard_event_types": {"ema.unavailable": 2},
        "groups": [
            {
                "bot": "binance/binance_01",
                "event_type": "bot.stopped",
                "reason_code": "terminal_startup_failure",
                "status": "failed",
                "level": "critical",
                "hard": True,
                "component": "test",
                "count": 1,
                "latest_ts": 3000,
                "latest_ids": {"cycle_id": "cy_terminal"},
            },
            {
                "bot": "binance/binance_01",
                "event_type": "ema.unavailable",
                "reason_code": "required_ema_unavailable",
                "status": "degraded",
                "level": "warning",
                "hard": False,
                "component": "test",
                "count": 2,
                "latest_ts": 2000,
                "latest_data": {
                    "candidate_unavailable": {
                        "count": 2,
                        "sample": ["XRP/USDT:USDT", "ZEC/USDT:USDT"],
                        "truncated": 0,
                    },
                    "unavailable": {
                        "count": 2,
                        "sample": ["XRP/USDT:USDT", "ZEC/USDT:USDT"],
                        "truncated": 0,
                    },
                },
                "latest_ids": {"cycle_id": "cy_ema_2"},
            },
        ],
    }


def test_live_smoke_report_time_window_filters_structured_problem_events(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="bot.stopped",
                seq=1,
                ts=1000,
                status="failed",
                level="critical",
                reason_code="old_terminal_failure",
            ),
            _monitor_row(
                event_type="remote_call.failed",
                seq=2,
                ts=2000,
                status="failed",
                level="warning",
                reason_code="old_timeout",
            ),
            _monitor_row(
                event_type="cycle.completed",
                seq=3,
                ts=3000,
                ids={"cycle_id": "cy_fresh"},
            ),
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        since_ms=2500,
    )

    assert report["ok"] is True
    assert report["monitor"]["live_events"] == 3
    assert report["event_window"] == {
        "enabled": True,
        "since_ms": 2500,
        "until_ms": None,
        "events_considered": 1,
        "events_skipped_before": 2,
        "events_skipped_after": 0,
        "invalid_window_ts": 0,
    }
    assert report["monitor"]["event_types"] == {"cycle.completed": 1}
    assert report["monitor"]["cycle_ids_sample"] == [
        {"cycle_id": "cy_fresh", "events": 1}
    ]
    assert report["bots"] == [
        {
            "bot": "binance/binance_01",
            "events": 1,
            "event_types": {"cycle.completed": 1},
            "invalid_ts": 0,
            "last_ts": 3000,
            "levels": {"info": 1},
            "hard_problem_events": 0,
            "problem_events": 0,
            "statuses": {"succeeded": 1},
        }
    ]
    assert report["hard_problem_event_count"] == 0
    assert report["problem_events"] == []
    assert report["remote_call_failures"] == {
        "total": 0,
        "groups_truncated": False,
        "groups": [],
    }
    assert report["remote_call_health"] == {
        "total": 0,
        "succeeded": 0,
        "failed": 0,
        "throttled": 0,
        "failure_percent": None,
        "throttled_percent": None,
        "groups_truncated": False,
        "groups": [],
    }
    assert report["remote_call_timings"] == {
        "total": 0,
        "groups_truncated": False,
        "groups": [],
    }


def test_live_smoke_report_log_scan_deduplicates_aliases_and_matches_levels(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    log_file = logs_dir / "timestamped.log"
    log_file.write_text(
        "\n".join(
            [
                "WARNING error=bybit should not match as log level",
                "ERROR:root: boom",
                "[ERROR] bracketed boom",
                "level=error lower-case field",
                (
                    "ERROR api_key=AKIA123 secret=hunter2 "
                    "Authorization: Bearer TOKEN123"
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (logs_dir / "okx_account.log").symlink_to(log_file)

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        max_log_files=10,
        log_tail_lines=10,
    )

    assert report["ok"] is True
    assert report["logs"]["max_files"] == 10
    assert report["logs"]["tail_lines"] == 10
    assert report["logs"]["max_matches"] == 50
    assert report["logs"]["files_scanned"] == 1
    assert report["logs"]["attention_matches"] == 4
    assert report["logs"]["hard_matches"] == 0
    assert [match["text"] for match in report["logs"]["matches"]] == [
        "ERROR:root: boom",
        "[ERROR] bracketed boom",
        "level=error lower-case field",
        "ERROR api_key=[redacted] secret=[redacted] Authorization: [redacted]",
    ]
    emitted = json.dumps(report["logs"]["matches"])
    assert "AKIA123" not in emitted
    assert "hunter2" not in emitted
    assert "TOKEN123" not in emitted

    summary = summarize_live_smoke_report(report)
    assert summary["logs"]["max_files"] == 10
    assert summary["logs"]["tail_lines"] == 10
    assert summary["logs"]["max_matches"] == 50
    brief = summarize_live_smoke_report_brief(report)
    assert brief["logs"]["max_files"] == 10
    assert brief["logs"]["tail_lines"] == 10
    assert brief["logs"]["max_matches"] == 50


def test_live_smoke_report_log_scan_classifies_risk_matches(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "binance_01.log").write_text(
        "\n".join(
            [
                (
                    "2026-06-27T16:06:24Z CRITICAL [binance] [risk] "
                    "HSL[long:XLM/USDT:USDT] reconstructed active coin RED cooldown"
                ),
                "2026-06-27T16:06:25Z CRITICAL uncaught task failure",
                "2026-06-27T16:06:26Z ERROR [fills] temporary fetch failed",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        log_tail_lines=10,
    )
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    assert report["ok"] is False
    assert report["hard_failures"] == 2
    assert report["logs"]["attention_matches"] == 3
    assert report["logs"]["hard_matches"] == 2
    assert report["logs"]["risk_attention_matches"] == 1
    assert report["logs"]["risk_hard_matches"] == 1
    assert report["logs"]["non_risk_attention_matches"] == 2
    assert report["logs"]["non_risk_hard_matches"] == 1
    assert [match["category"] for match in report["logs"]["matches"]] == [
        "risk",
        "general",
        "general",
    ]
    assert summary["logs"]["risk_hard_matches"] == 1
    assert summary["logs"]["non_risk_hard_matches"] == 1
    assert brief["logs"]["risk_hard_matches"] == 1
    assert brief["logs"]["non_risk_hard_matches"] == 1
    assert "matches" not in brief["logs"]
    assert brief["logs"]["hard_samples"] == [
        {
            "category": "risk",
            "hard": True,
            "path": "binance_01.log",
            "line": 1,
            "ts": 1782576384000,
            "text": (
                "2026-06-27T16:06:24Z CRITICAL [binance] [risk] "
                "HSL[long:XLM/USDT:USDT] reconstructed active coin RED cooldown"
            ),
        },
        {
            "category": "general",
            "hard": True,
            "path": "binance_01.log",
            "line": 2,
            "ts": 1782576385000,
            "text": "2026-06-27T16:06:25Z CRITICAL uncaught task failure",
        },
    ]
    assert brief["logs"]["hard_samples_truncated"] is False
    assert brief["logs"]["attention_samples_truncated"] is False


def test_live_smoke_report_log_window_filters_parseable_timestamps(tmp_path):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=3000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "okx_account.log").write_text(
        "\n".join(
            [
                "1970-01-01T00:00:01Z ERROR stale before window",
                "1970-01-01T00:00:03Z ERROR fresh in window",
                "ERROR unparseable timestamp kept visible",
                "unparseable timestamp noise",
                "1970-01-01T00:00:05Z CRITICAL future hard skipped",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        since_ms=2000,
        until_ms=4000,
        log_tail_lines=10,
    )

    assert report["ok"] is True
    assert report["logs"]["attention_matches"] == 2
    assert report["logs"]["hard_matches"] == 0
    assert report["logs"]["window"] == {
        "enabled": True,
        "since_ms": 2000,
        "until_ms": 4000,
        "lines_considered": 3,
        "lines_skipped_before": 1,
        "lines_skipped_after": 1,
        "unparsed_ts": 2,
        "unparsed_policy": "keep",
        "lines_skipped_unparsed": 0,
        "dropped_unparsed_attention_matches": 0,
        "dropped_unparsed_hard_matches": 0,
    }
    assert [match["text"] for match in report["logs"]["matches"]] == [
        "1970-01-01T00:00:03Z ERROR fresh in window",
        "ERROR unparseable timestamp kept visible",
    ]
    assert report["logs"]["matches"][0]["ts"] == 3000
    assert "future hard skipped" not in json.dumps(report["logs"]["matches"])
    brief = summarize_live_smoke_report_brief(report)
    assert brief["logs"]["window"] == report["logs"]["window"]

    drop_report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        since_ms=2000,
        until_ms=4000,
        log_tail_lines=10,
        log_window_unparsed_policy="drop",
    )

    assert drop_report["ok"] is True
    assert drop_report["logs"]["attention_matches"] == 2
    assert drop_report["logs"]["hard_matches"] == 0
    assert drop_report["logs"]["window"] == {
        "enabled": True,
        "since_ms": 2000,
        "until_ms": 4000,
        "lines_considered": 2,
        "lines_skipped_before": 1,
        "lines_skipped_after": 1,
        "unparsed_ts": 2,
        "unparsed_policy": "drop",
        "lines_skipped_unparsed": 1,
        "dropped_unparsed_attention_matches": 0,
        "dropped_unparsed_hard_matches": 0,
    }
    assert [match["text"] for match in drop_report["logs"]["matches"]] == [
        "1970-01-01T00:00:03Z ERROR fresh in window",
        "ERROR unparseable timestamp kept visible",
    ]


def test_live_smoke_report_log_window_drop_preserves_unparseable_hard_signal(tmp_path):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=3000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "okx_account.log").write_text(
        "\n".join(
            [
                "1970-01-01T00:00:03Z ERROR exchange call failed",
                "Traceback (most recent call last):",
                '  File "/tmp/passivbot.py", line 1, in run',
                "old unparseable non-signal noise",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        since_ms=2000,
        until_ms=4000,
        log_tail_lines=10,
        log_window_unparsed_policy="drop",
    )

    assert report["ok"] is False
    assert report["logs"]["attention_matches"] == 2
    assert report["logs"]["hard_matches"] == 1
    assert report["logs"]["window"] == {
        "enabled": True,
        "since_ms": 2000,
        "until_ms": 4000,
        "lines_considered": 2,
        "lines_skipped_before": 0,
        "lines_skipped_after": 0,
        "unparsed_ts": 3,
        "unparsed_policy": "drop",
        "lines_skipped_unparsed": 2,
        "dropped_unparsed_attention_matches": 0,
        "dropped_unparsed_hard_matches": 0,
    }
    assert [match["text"] for match in report["logs"]["matches"]] == [
        "1970-01-01T00:00:03Z ERROR exchange call failed",
        "Traceback (most recent call last):",
    ]
    assert report["logs"]["matches"][1]["context_ts"] == 3000
    assert report["logs"]["matches"][1]["context_line"] == 1
    assert (
        report["logs"]["matches"][1]["context_text"]
        == "1970-01-01T00:00:03Z ERROR exchange call failed"
    )


def test_live_smoke_report_log_window_drops_stale_traceback_with_context(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=3000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "kucoin_01.log").write_text(
        "\n".join(
            [
                "1970-01-01T00:00:01Z ERROR old exchange call failed",
                "Traceback (most recent call last):",
                "1970-01-01T00:00:03Z INFO recovered",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        since_ms=2000,
        until_ms=4000,
        log_tail_lines=10,
        log_window_unparsed_policy="drop",
    )

    assert report["ok"] is True
    assert report["logs"]["attention_matches"] == 0
    assert report["logs"]["hard_matches"] == 0
    assert report["logs"]["matches"] == []
    assert report["logs"]["window"] == {
        "enabled": True,
        "since_ms": 2000,
        "until_ms": 4000,
        "lines_considered": 1,
        "lines_skipped_before": 2,
        "lines_skipped_after": 0,
        "unparsed_ts": 1,
        "unparsed_policy": "drop",
        "lines_skipped_unparsed": 0,
        "dropped_unparsed_attention_matches": 0,
        "dropped_unparsed_hard_matches": 0,
    }


def test_live_smoke_report_log_window_drops_contextless_tailed_traceback(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=3000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "kucoin_01.log").write_text(
        "\n".join(
            [
                "1970-01-01T00:00:01Z ERROR old exchange call failed",
                "old stack line before tail",
                "Traceback (most recent call last):",
                '  File "/tmp/passivbot.py", line 1, in run',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        since_ms=2000,
        until_ms=4000,
        log_tail_lines=2,
        log_window_unparsed_policy="drop",
    )

    assert report["ok"] is True
    assert report["attention"] is True
    assert report["attention_count"] == 1
    assert report["logs"]["attention_matches"] == 0
    assert report["logs"]["hard_matches"] == 0
    assert report["logs"]["dropped_unparsed_attention_matches"] == 1
    assert report["logs"]["dropped_unparsed_hard_matches"] == 1
    assert report["logs"]["dropped_unparsed_matches"] == [
        {
            "path": str(logs_dir / "kucoin_01.log"),
            "line": 3,
            "hard": True,
            "category": "general",
            "text": "Traceback (most recent call last):",
        }
    ]
    assert report["logs"]["matches"] == []
    assert report["logs"]["window"] == {
        "enabled": True,
        "since_ms": 2000,
        "until_ms": 4000,
        "lines_considered": 0,
        "lines_skipped_before": 0,
        "lines_skipped_after": 0,
        "unparsed_ts": 2,
        "unparsed_policy": "drop",
        "lines_skipped_unparsed": 2,
        "dropped_unparsed_attention_matches": 1,
        "dropped_unparsed_hard_matches": 1,
    }
    summary = summarize_live_smoke_report(report)
    assert summary["logs"]["dropped_unparsed_matches"] == [
        report["logs"]["dropped_unparsed_matches"][0]
    ]
    assert summary["logs"]["dropped_unparsed_matches_truncated"] is False
    brief = summarize_live_smoke_report_brief(report)
    assert brief["logs"]["dropped_unparsed_hard_samples"] == [
        {
            "category": "general",
            "hard": True,
            "path": "kucoin_01.log",
            "line": 3,
            "text": "Traceback (most recent call last):",
        }
    ]
    assert brief["logs"]["dropped_unparsed_attention_samples"] == [
        brief["logs"]["dropped_unparsed_hard_samples"][0]
    ]
    assert brief["logs"]["dropped_unparsed_hard_samples_truncated"] is False
    assert brief["logs"]["dropped_unparsed_attention_samples_truncated"] is False


def test_live_smoke_report_log_scan_ignores_traceback_prose(tmp_path):
    events_dir = tmp_path / "monitor" / "kucoin" / "kucoin_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "kucoin_01.log").write_text(
        "\n".join(
            [
                (
                    "2026-06-26T02:31:46Z WARNING [kucoin] [ws] "
                    "websocket callback ping timeout; suppressing callback "
                    "traceback and relying on reconnect"
                ),
                "Traceback (most recent call last):",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=logs_dir,
        log_tail_lines=10,
    )

    assert report["ok"] is False
    assert report["logs"]["attention_matches"] == 1
    assert report["logs"]["hard_matches"] == 1
    assert [match["text"] for match in report["logs"]["matches"]] == [
        "Traceback (most recent call last):"
    ]


def test_live_smoke_report_default_logs_root_follows_monitor_root(tmp_path, capsys):
    bot_root = tmp_path / "bot"
    events_dir = bot_root / "monitor" / "gateio" / "gateio_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    logs_dir = bot_root / "logs"
    logs_dir.mkdir()
    (logs_dir / "gateio_01.log").write_text(
        "2026-06-25T00:00:00Z ERROR account fetch failed\n",
        encoding="utf-8",
    )
    unrelated = tmp_path / "logs"
    unrelated.mkdir()
    (unrelated / "wrong.log").write_text(
        "2026-06-25T00:00:00Z CRITICAL wrong cwd log\n",
        encoding="utf-8",
    )

    assert default_logs_root_for_monitor(bot_root / "monitor") == logs_dir
    assert live_smoke_report.main([str(bot_root / "monitor"), "--compact"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["logs"]["root"] == str(logs_dir)
    assert report["logs"]["attention_matches"] == 1
    assert report["logs"]["matches"][0]["path"] == str(logs_dir / "gateio_01.log")


def test_live_smoke_report_cli_outputs_json_and_can_skip_logs(tmp_path, capsys):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )

    assert (
        live_smoke_report.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                "",
                "--since-ms",
                "1001",
                "--compact",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["event_window"] == {
        "enabled": True,
        "since_ms": 1001,
        "until_ms": None,
        "events_considered": 0,
        "events_skipped_before": 1,
        "events_skipped_after": 0,
        "invalid_window_ts": 0,
    }
    assert report["bots"] == []
    assert report["logs"]["files_scanned"] == 0
    assert report["logs"]["max_files"] == 8
    assert report["logs"]["tail_lines"] == 300
    assert report["logs"]["max_matches"] == 50
    assert report["logs"]["root"] is None
    assert report["monitor"]["live_events"] == 1


def test_live_smoke_report_cli_can_emit_concise_summary(tmp_path, capsys):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "okx_account.log").write_text(
        "2026-06-25T00:00:00Z ERROR exchange timeout\n",
        encoding="utf-8",
    )

    assert (
        live_smoke_report.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                str(logs_dir),
                "--log-tail-lines",
                "10",
                "--summary",
                "--compact",
            ]
        )
        == 0
    )

    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True
    assert summary["attention"] is True
    assert summary["logs"]["attention_matches"] == 1
    assert summary["monitor"]["live_events"] == 1
    assert "remote_calls" in summary
    assert "account_critical_remote_calls" in summary
    assert "bots" not in summary
    assert "problem_events" in summary
    assert summary["hard_problem_events"] == {
        "count": 0,
        "retained": 0,
        "truncated": 0,
        "sample": [],
    }


def test_live_smoke_report_cli_can_emit_brief_summary(tmp_path, capsys):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=1,
                ts=1000,
                status="failed",
                level="warning",
                reason_code="authoritative_balance",
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "balance",
                    "error_type": "RequestTimeout",
                },
            )
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "okx_account.log").write_text(
        "2026-06-25T00:00:00Z ERROR exchange timeout\n",
        encoding="utf-8",
    )

    assert (
        live_smoke_report.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                str(logs_dir),
                "--log-tail-lines",
                "10",
                "--brief",
                "--compact",
            ]
        )
        == 0
    )

    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True
    assert summary["attention"] is True
    assert summary["attention_count"] == 2
    assert summary["logs"]["attention_matches"] == 1
    assert summary["problem_events"]["hard"] == 0
    assert summary["problem_events"]["total"] == 1
    assert summary["problem_events"]["non_hard"] == 1
    assert summary["hard_problem_events"] == {
        "count": 0,
        "retained": 0,
        "truncated": 0,
        "sample": [],
    }
    assert summary["problem_events"]["event_types"] == {"remote_call.failed": 1}
    assert summary["problem_events"]["event_types_truncated"] is False
    assert summary["problem_events"]["groups"] == [
        {
            "bot": "binance/binance_01",
            "event_type": "remote_call.failed",
            "reason_code": "authoritative_balance",
            "status": "failed",
            "level": "warning",
            "hard": False,
            "component": "test",
            "count": 1,
            "latest_ts": 1000,
        }
    ]
    assert summary["account_critical_remote_calls"]["failed"] == 1
    assert "bots" not in summary
    assert "matches" not in summary["logs"]
    assert "groups" not in summary["remote_calls"]
    assert "groups" not in summary["account_critical_remote_calls"]


def test_live_smoke_report_section_projection_keeps_common_metadata(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="fills.refresh_summary",
                seq=1,
                ts=1000,
                status="succeeded",
                reason_code="fills_refresh_succeeded",
                data={
                    "source": "cache",
                    "refresh_mode": "startup",
                    "history_scope": "all",
                    "coverage_ready_after": True,
                    "elapsed_ms": 25,
                },
            )
        ],
    )
    report = summarize_live_smoke_report_brief(
        build_live_smoke_report(tmp_path / "monitor", logs_root=None)
    )

    projected = project_live_smoke_report_sections(report, ["fill_refresh"])

    assert projected["ok"] is True
    assert projected["attention"] is False
    assert projected["monitor"]["live_events"] == 1
    assert projected["fill_refresh"]["total"] == 1
    assert "logs" not in projected
    assert "remote_calls" not in projected
    assert "processes" not in projected


def test_live_smoke_report_full_section_projection_accepts_brief_alias(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="fills.refresh_summary",
                seq=1,
                ts=1000,
                status="succeeded",
                reason_code="fills_refresh_succeeded",
                data={
                    "source": "cache",
                    "refresh_mode": "startup",
                    "history_scope": "all",
                    "coverage_ready_after": True,
                    "elapsed_ms": 25,
                },
            )
        ],
    )
    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    projected = project_live_smoke_report_sections(report, ["fill_refresh"])

    assert projected["ok"] is True
    assert projected["monitor"]["live_events"] == 1
    assert projected["fill_refresh_health"]["total"] == 1
    assert "fill_refresh" not in projected
    assert "remote_call_health" not in projected
    assert "processes" not in projected


def test_live_smoke_report_section_projection_accepts_base_metadata(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="fills.refresh_summary",
                seq=1,
                ts=1000,
                status="succeeded",
                reason_code="fills_refresh_succeeded",
            )
        ],
    )
    report = build_live_smoke_report(tmp_path / "monitor", logs_root=None)

    projected = project_live_smoke_report_sections(
        report,
        ["repository", "event_window"],
    )

    assert projected["ok"] is True
    assert projected["attention"] is False
    assert projected["hard_failures"] == 0
    assert projected["attention_count"] == 0
    assert projected["repository"]["is_git_repo"] in {True, False}
    assert "event_window" in projected
    assert "monitor" not in projected
    assert "logs" not in projected
    assert "fill_refresh_health" not in projected


def test_live_smoke_report_cli_brief_section_filter(tmp_path, capsys):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="fills.refresh_summary",
                seq=1,
                ts=1000,
                status="succeeded",
                reason_code="fills_refresh_succeeded",
                data={
                    "source": "cache",
                    "refresh_mode": "startup",
                    "history_scope": "all",
                    "coverage_ready_after": True,
                    "elapsed_ms": 25,
                },
            )
        ],
    )

    assert (
        live_smoke_report.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                "",
                "--brief",
                "--section",
                "fill_refresh",
                "--compact",
            ]
        )
        == 0
    )

    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True
    assert summary["fill_refresh"]["total"] == 1
    assert "logs" not in summary
    assert "remote_calls" not in summary
    assert "processes" not in summary


def test_live_smoke_report_cli_accepts_base_metadata_section(tmp_path, capsys):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="fills.refresh_summary",
                seq=1,
                ts=1000,
                status="succeeded",
                reason_code="fills_refresh_succeeded",
            )
        ],
    )

    assert (
        live_smoke_report.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                "",
                "--brief",
                "--section",
                "repository",
                "--compact",
            ]
        )
        == 0
    )

    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True
    assert "repository" in summary
    assert "monitor" not in summary
    assert "logs" not in summary


def test_live_smoke_report_cli_accepts_absent_registered_optional_section(
    tmp_path,
    capsys,
):
    monitor_root = tmp_path / "monitor"
    _write_ndjson(
        monitor_root / "binance" / "binance_01" / "events" / "current.ndjson",
        [],
    )
    for selector in ("forager_eligibility", "forager_features"):
        assert (
            live_smoke_report.main(
                [
                    str(monitor_root),
                    "--logs-root",
                    "",
                    "--summary",
                    "--section",
                    selector,
                    "--compact",
                ]
            )
            == 0
        )

        summary = json.loads(capsys.readouterr().out)
        assert summary["ok"] is True
        assert "forager_eligibility_health" not in summary
        assert "forager_feature_health" not in summary


def test_live_smoke_report_cli_rejects_unknown_section(capsys):
    with pytest.raises(SystemExit):
        live_smoke_report.main(["monitor", "--brief", "--section", "not_a_section"])

    assert "unknown --section value" in capsys.readouterr().err


def test_live_smoke_report_cli_brief_projects_event_tail_metadata(tmp_path, capsys):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_old"},
            ),
            _monitor_row(
                event_type="cycle.completed",
                seq=2,
                ts=2000,
                ids={"cycle_id": "cy_fresh"},
            ),
        ],
    )

    assert (
        live_smoke_report.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                "",
                "--event-tail-lines",
                "1",
                "--brief",
                "--compact",
            ]
        )
        == 0
    )

    summary = json.loads(capsys.readouterr().out)
    assert summary["monitor"]["live_events"] == 1
    assert summary["monitor"]["file_discovery"] == {
        "bot_path_pruning_applied": False,
        "candidate_files": 1,
        "event_segments": 1,
        "opaque_bot_id_full_scan": False,
        "rotated_skipped": 0,
        "scope_pruned": 0,
    }
    assert summary["event_window"]["enabled"] is False
    assert summary["event_window"]["event_tail_lines"] == 1
    assert summary["event_window"]["event_tail_limited_files"] == 1
    assert summary["event_window"]["event_tail_skipped_lines"] == 1


def test_live_smoke_report_cli_can_drop_unparseable_window_log_lines(
    tmp_path,
    capsys,
):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=3000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "okx_account.log").write_text(
        "\n".join(
            [
                "1970-01-01T00:00:03Z ERROR fresh in window",
                "stale unparseable noise dropped",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert (
        live_smoke_report.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                str(logs_dir),
                "--since-ms",
                "2000",
                "--until-ms",
                "4000",
                "--log-tail-lines",
                "10",
                "--log-window-unparsed-policy",
                "drop",
                "--compact",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    assert report["logs"]["attention_matches"] == 1
    assert report["logs"]["window"]["unparsed_policy"] == "drop"
    assert report["logs"]["window"]["lines_skipped_unparsed"] == 1
    assert [match["text"] for match in report["logs"]["matches"]] == [
        "1970-01-01T00:00:03Z ERROR fresh in window"
    ]


def test_live_smoke_report_cli_rejects_invalid_window_timestamp(capsys):
    with pytest.raises(SystemExit) as exc_info:
        live_smoke_report.main(["monitor", "--since-ms", "not-an-int"])

    assert exc_info.value.code == 2
    assert "invalid int value" in capsys.readouterr().err


def test_live_smoke_report_cli_rejects_negative_event_tail_lines(capsys):
    with pytest.raises(SystemExit) as exc_info:
        live_smoke_report.main(["monitor", "--event-tail-lines", "-1"])

    assert exc_info.value.code == 2
    assert "--event-tail-lines must be non-negative" in capsys.readouterr().err


def test_live_smoke_report_cli_rejects_negative_max_event_files_per_bot(capsys):
    with pytest.raises(SystemExit) as exc_info:
        live_smoke_report.main(["monitor", "--max-event-files-per-bot", "-1"])

    assert exc_info.value.code == 2
    assert "--max-event-files-per-bot must be non-negative" in capsys.readouterr().err


def test_live_smoke_report_cli_rejects_unbounded_process_sampling(capsys):
    with pytest.raises(SystemExit) as exc_info:
        live_smoke_report.main(
            [
                "monitor",
                "--process-samples",
                str(smoke_report_module.MAX_PROCESS_SAMPLES + 1),
            ]
        )

    assert exc_info.value.code == 2
    assert "--process-samples must be between" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        live_smoke_report.main(["monitor", "--process-sample-interval-s", "nan"])

    assert exc_info.value.code == 2
    assert "--process-sample-interval-s must be between" in capsys.readouterr().err


def test_live_smoke_report_process_status_matches_supervisor_config(
    tmp_path,
    monkeypatch,
):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    supervisor_config = tmp_path / "bots.yaml"
    supervisor_config.write_text(
        "\n".join(
            [
                "session_name: passivbot",
                "windows:",
                "  - window_name: binance_01",
                "    panes:",
                "      - passivbot live configs/forager.json -u binance_01",
                "  - window_name: gateio_01",
                "    panes:",
                "      - passivbot live configs/forager.json -u gateio_01",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        smoke_report_module,
        "_ps_process_rows",
        lambda: (
            [
                (
                    "123 1 42 S 3.5 7.0 "
                    "/root/passivbot/venv/bin/python3 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/forager.json -u binance_01"
                )
            ],
            None,
        ),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        supervisor_config=supervisor_config,
    )

    assert report["ok"] is False
    assert report["hard_failures"] == 1
    assert report["processes"]["enabled"] is True
    assert report["processes"]["ok"] is False
    assert report["processes"]["expected_total"] == 2
    contract = report["processes"]["supervisor_contract"]
    assert contract["target_count"] == 2
    assert len(contract["fingerprint"]) == 64
    assert contract["command_content_exposed"] is False
    assert "passivbot live" not in json.dumps(contract, sort_keys=True)
    assert "forager.json" not in json.dumps(contract, sort_keys=True)
    assert report["processes"]["matched_expected"] == 1
    assert report["processes"]["running_live_total"] == 1
    assert report["processes"]["missing_expected"] == [
        {
            "name": "gateio_01",
            "account": "gateio_01",
            "config_path": "configs/forager.json",
            "config_key": "gateio_01:configs/forager.json",
            "command": "passivbot live configs/forager.json -u gateio_01",
            "command_key": "passivbot live configs/forager.json -u gateio_01",
            "match_count": 0,
        }
    ]
    assert report["processes"]["running"][0]["pid"] == 123
    assert report["processes"]["running"][0]["age_s"] == 42
    assert report["processes"]["running"][0]["account"] == "binance_01"
    assert report["processes"]["running"][0]["config_path"] == "configs/forager.json"


def test_live_process_report_fingerprints_commands_before_public_redaction(
    tmp_path,
    monkeypatch,
):
    hidden_suffix = "S" * 600

    def write_supervisor(path, secret_prefix):
        path.write_text(
            "\n".join(
                [
                    "session_name: passivbot",
                    "windows:",
                    "  - window_name: binance_01",
                    "    panes:",
                    (
                        "      - passivbot live configs/private.json "
                        f"-u binance_01 api_key={secret_prefix}-{hidden_suffix}"
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    first_path = tmp_path / "first.yaml"
    second_path = tmp_path / "second.yaml"
    write_supervisor(first_path, "FIRST")
    write_supervisor(second_path, "SECOND")
    monkeypatch.setattr(smoke_report_module, "_ps_process_rows", lambda: ([], None))

    first = smoke_report_module.build_live_process_report(
        supervisor_config=first_path,
    )
    second = smoke_report_module.build_live_process_report(
        supervisor_config=second_path,
    )

    assert (
        first["supervisor_contract"]["fingerprint"]
        != second["supervisor_contract"]["fingerprint"]
    )
    serialized = json.dumps([first, second], sort_keys=True)
    assert "FIRST" not in serialized
    assert "SECOND" not in serialized
    assert hidden_suffix not in serialized


def test_live_smoke_report_process_status_parses_no_rss_etimes_passivbot_rows(
    tmp_path,
    monkeypatch,
):
    _write_minimal_monitor_event(tmp_path / "monitor")
    supervisor_config = tmp_path / "bots.yaml"
    supervisor_config.write_text(
        "\n".join(
            [
                "session_name: passivbot",
                "windows:",
                "  - window_name: binance_01",
                "    panes:",
                "      - passivbot live configs/forager.json -u binance_01",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        smoke_report_module,
        "_ps_process_rows",
        lambda: (
            [
                (
                    "123 1 42 S 3.5 7.0 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/forager.json -u binance_01"
                )
            ],
            None,
        ),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        supervisor_config=supervisor_config,
    )

    assert report["ok"] is True
    assert report["processes"]["running_live_total"] == 1
    assert report["processes"]["matched_expected"] == 1
    assert report["processes"]["running"][0]["pid"] == 123
    assert report["processes"]["running"][0]["age_s"] == 42
    assert "rss_kb" not in report["processes"]["running"][0]
    assert report["processes"]["rss_kb_total"] is None
    assert report["processes"]["rss_kb_max"] is None
    assert report["processes"]["rss_reporting_processes"] == 0
    assert report["processes"]["running"][0]["command_key"] == (
        "passivbot live configs/forager.json -u binance_01"
    )


def test_live_smoke_report_summarizes_current_process_pressure(
    tmp_path,
    monkeypatch,
):
    _write_minimal_monitor_event(tmp_path / "monitor")
    monkeypatch.setattr(
        smoke_report_module,
        "_ps_process_rows",
        lambda: (
            [
                (
                    "123 1 42 Dl+ 9.5 15.0 150000 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/forager.json -u binance_01"
                ),
                (
                    "456 1 43 Sl+ 10.25 5.5 50000 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/forager.json -u gateio_01"
                ),
                (
                    "789 1 44 R nan inf 25000 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/forager.json -u okx_01"
                ),
            ],
            None,
        ),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_processes=True,
    )
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    expected = {
        "state_counts": {"D": 1, "R": 1, "S": 1},
        "uninterruptible_sleep_count": 1,
        "rss_kb_total": 225000,
        "rss_kb_max": 150000,
        "rss_reporting_processes": 3,
        "cpu_total_percent": 19.75,
        "cpu_max_percent": 10.25,
        "cpu_reporting_processes": 2,
        "memory_total_percent": 20.5,
        "memory_max_percent": 15.0,
        "mem_reporting_processes": 2,
    }

    assert {key: report["processes"][key] for key in expected} == expected
    assert {key: summary["processes"][key] for key in expected} == expected
    assert {key: brief["processes"][key] for key in expected} == expected
    json.dumps(report["processes"], allow_nan=False)


def test_live_smoke_report_samples_process_state_recovery_and_persistence(
    tmp_path,
    monkeypatch,
):
    _write_minimal_monitor_event(tmp_path / "monitor")
    command = (
        "/root/passivbot/venv/bin/passivbot live " "configs/forager.json -u binance_01"
    )
    gateio_command = (
        "/root/passivbot/venv/bin/passivbot live " "configs/forager.json -u gateio_01"
    )
    scans = iter(
        [
            (
                [
                    f"123 1 42 Dl+ 1.0 2.0 100 {command}",
                    f"456 1 42 D 1.0 2.0 100 {gateio_command}",
                ],
                None,
            ),
            (
                [
                    f"123 1 47 Rl+ 1.0 2.0 100 {command}",
                    f"456 1 47 D 1.0 2.0 100 {gateio_command}",
                    f"789 1 1 R 1.0 2.0 100 {command}",
                ],
                None,
            ),
            (
                [
                    f"123 1 52 Rl+ 1.0 2.0 100 {command}",
                    f"456 1 52 D 1.0 2.0 100 {gateio_command}",
                    f"789 1 6 R 1.0 2.0 100 {command}",
                ],
                None,
            ),
        ]
    )
    sleeps = []
    monkeypatch.setattr(smoke_report_module, "_ps_process_rows", lambda: next(scans))
    monkeypatch.setattr(
        smoke_report_module,
        "time",
        SimpleNamespace(
            sleep=sleeps.append, perf_counter=smoke_report_module.time.perf_counter
        ),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_processes=True,
        process_samples=3,
        process_sample_interval_s=5.0,
    )
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)
    sampling = report["processes"]["sampling"]

    assert sleeps == [5.0, 5.0]
    assert sampling == {
        "enabled": True,
        "requested_samples": 3,
        "completed_samples": 3,
        "interval_s": 5.0,
        "scheduled_span_s": 10.0,
        "scan_error_count": 0,
        "pids_observed": 3,
        "stable_pids": 2,
        "command_pid_churn_count": 1,
        "uninterruptible_observed_count": 2,
        "uninterruptible_persistent_count": 1,
        "uninterruptible_recovered_count": 1,
        "uninterruptible_active_count": 1,
        "state_observations": {"D": 4, "R": 4},
        "groups": [
            {
                "pid": 123,
                "account": "binance_01",
                "config_path": "configs/forager.json",
                "config_key": "binance_01:configs/forager.json",
                "sample_count": 3,
                "states": {"D": 1, "R": 2},
                "first_state": "D",
                "latest_state": "R",
                "present_in_final_sample": True,
                "uninterruptible_observations": 1,
                "observed_uninterruptible": True,
                "persistent_uninterruptible": False,
                "recovered_from_uninterruptible": True,
            },
            {
                "pid": 456,
                "account": "gateio_01",
                "config_path": "configs/forager.json",
                "config_key": "gateio_01:configs/forager.json",
                "sample_count": 3,
                "states": {"D": 3},
                "first_state": "D",
                "latest_state": "D",
                "present_in_final_sample": True,
                "uninterruptible_observations": 3,
                "observed_uninterruptible": True,
                "persistent_uninterruptible": True,
                "recovered_from_uninterruptible": False,
            },
            {
                "pid": 789,
                "account": "binance_01",
                "config_path": "configs/forager.json",
                "config_key": "binance_01:configs/forager.json",
                "sample_count": 2,
                "states": {"R": 2},
                "first_state": "R",
                "latest_state": "R",
                "present_in_final_sample": True,
                "uninterruptible_observations": 0,
                "observed_uninterruptible": False,
                "persistent_uninterruptible": False,
                "recovered_from_uninterruptible": False,
            },
        ],
        "groups_truncated": False,
    }
    assert summary["processes"]["sampling"]["groups"] == sampling["groups"]
    assert brief["processes"]["sampling"] == {
        key: sampling[key] for key in smoke_report_module.PROCESS_SAMPLING_FIELDS
    }
    assert report["ok"] is True
    rendered = json.dumps(sampling, sort_keys=True)
    assert "passivbot live" not in rendered
    assert "/root/passivbot" not in rendered
    assert "secret" not in rendered


def test_live_smoke_report_rejects_unbounded_process_sampling(tmp_path):
    _write_minimal_monitor_event(tmp_path / "monitor")

    with pytest.raises(ValueError, match="process_samples must be between"):
        build_live_smoke_report(
            tmp_path / "monitor",
            logs_root=None,
            include_processes=True,
            process_samples=smoke_report_module.MAX_PROCESS_SAMPLES + 1,
        )
    with pytest.raises(ValueError, match="process_sample_interval_s must be between"):
        build_live_smoke_report(
            tmp_path / "monitor",
            logs_root=None,
            include_processes=True,
            process_sample_interval_s=float("inf"),
        )


def test_live_smoke_report_process_status_reports_duplicates_and_extra_live_processes(
    tmp_path,
    monkeypatch,
):
    _write_minimal_monitor_event(tmp_path / "monitor")
    supervisor_config = tmp_path / "bots.yaml"
    supervisor_config.write_text(
        "\n".join(
            [
                "session_name: passivbot",
                "windows:",
                "  - window_name: binance_01",
                "    panes:",
                "      - passivbot live configs/forager.json -u binance_01",
                "  - window_name: gateio_01",
                "    panes:",
                "      - passivbot live configs/forager.json -u gateio_01",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        smoke_report_module,
        "_ps_process_rows",
        lambda: (
            [
                (
                    "123 1 42 S 3.5 7.0 100000 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/forager.json -u binance_01"
                ),
                (
                    "124 1 44 S 1.5 3.0 90000 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/forager.json -u binance_01"
                ),
                (
                    "125 1 45 S 0.5 2.0 80000 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/forager.json -u gateio_01"
                ),
                (
                    "126 1 46 S 0.1 1.0 70000 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/old.json -u okx_old"
                ),
            ],
            None,
        ),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        supervisor_config=supervisor_config,
    )
    summary = summarize_live_smoke_report(report, max_groups=1)
    brief = summarize_live_smoke_report_brief(report)

    assert report["ok"] is False
    assert report["processes"]["ok"] is False
    assert report["processes"]["hard_failures"] == 2
    assert report["processes"]["expected_total"] == 2
    assert report["processes"]["matched_expected"] == 2
    assert report["processes"]["missing_expected"] == []
    assert report["processes"]["classification_source"] == (
        "local_process_table_command_match"
    )
    assert report["processes"]["tmux_pane_ownership"] == (
        "not_available_from_process_table"
    )
    assert (
        report["processes"]["duplicate_configured_command_matches"][0]["account"]
        == "binance_01"
    )
    assert (
        report["processes"]["duplicate_configured_command_matches"][0]["match_count"]
        == 2
    )
    assert [
        process["pid"]
        for process in report["processes"]["duplicate_configured_command_matches"][0][
            "matched_processes"
        ]
    ] == [123, 124]
    assert report["processes"]["running"][0]["rss_kb"] == 100000
    assert report["processes"]["extra_passivbot_live_processes"] == [
        {
            "pid": 126,
            "ppid": 1,
            "age_s": 46,
            "stat": "S",
            "cpu_percent": 0.1,
            "memory_percent": 1.0,
            "rss_kb": 70000,
            "account": "okx_old",
            "config_path": "configs/old.json",
            "config_key": "okx_old:configs/old.json",
            "command": (
                "/root/passivbot/venv/bin/passivbot live configs/old.json -u okx_old"
            ),
            "command_key": "passivbot live configs/old.json -u okx_old",
        }
    ]
    assert (
        report["processes"]["unexpected_running"]
        == report["processes"]["extra_passivbot_live_processes"]
    )
    assert summary["processes"]["duplicate_configured_command_matches_count"] == 1
    assert summary["processes"]["extra_passivbot_live_processes_count"] == 1
    assert len(summary["processes"]["duplicate_configured_command_matches"]) == 1
    assert len(summary["processes"]["extra_passivbot_live_processes"]) == 1
    assert brief["processes"]["duplicate_configured_command_matches_count"] == 1
    assert brief["processes"]["extra_passivbot_live_processes_count"] == 1


def test_live_smoke_report_process_scan_without_config_is_observational(
    tmp_path,
    monkeypatch,
):
    events_dir = tmp_path / "monitor" / "okx" / "okx_account" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            )
        ],
    )
    monkeypatch.setattr(
        smoke_report_module,
        "_ps_process_rows",
        lambda: (
            [
                (
                    "321 1 S 0.5 2.0 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/v8.json -u okx_account"
                )
            ],
            None,
        ),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_processes=True,
    )

    assert report["ok"] is True
    assert report["processes"]["enabled"] is True
    assert report["processes"]["expected_total"] == 0
    assert report["processes"]["running_live_total"] == 1
    assert report["processes"]["unexpected_running"] == []
    assert report["processes"]["running"][0]["command_key"] == (
        "passivbot live configs/v8.json -u okx_account"
    )


def test_live_smoke_report_flags_account_hsl_with_launch_balance_override(
    tmp_path,
    monkeypatch,
):
    _write_minimal_monitor_event(tmp_path / "monitor")
    config_path = tmp_path / "configs" / "xmr_migrated.json"
    config_path.parent.mkdir()
    config_path.write_text(
        json.dumps(
            {
                "live": {},
                "bot": {
                    "portfolio": {
                        "risk": {"hsl": {"scope": "portfolio", "enabled": True}},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    supervisor_config = tmp_path / "bots.yaml"
    supervisor_config.write_text(
        "\n".join(
            [
                "session_name: passivbot",
                "windows:",
                "  - window_name: ebybitsub03",
                "    panes:",
                "      - passivbot live -u ebybitsub03 -bo 1000 configs/xmr_migrated.json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        smoke_report_module,
        "_ps_process_rows",
        lambda: (
            [
                (
                    "123 1 42 S 2.5 6.0 120000 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "-u ebybitsub03 -bo 1000 configs/xmr_migrated.json"
                )
            ],
            None,
        ),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        repo_root=tmp_path,
        supervisor_config=supervisor_config,
    )
    summary = summarize_live_smoke_report(report)
    brief = summarize_live_smoke_report_brief(report)

    assert report["ok"] is False
    assert report["hard_failures"] == 1
    assert report["processes"]["hard_failures"] == 1
    running = report["processes"]["running"][0]
    assert running["config_path"] == "configs/xmr_migrated.json"
    assert "balance_override" not in running
    assert running["command_key"] == (
        "passivbot live -u ebybitsub03 -bo [redacted] configs/xmr_migrated.json"
    )
    assert "1000" not in running["command"]
    assert "1000" not in running["command_key"]
    checks = report["processes"]["config_checks"]
    assert checks["ok"] is False
    assert checks["hard_failures"] == 1
    assert checks["checked"] == 1
    issue = checks["issues"][0]
    assert issue["code"] == "hsl_balance_override_account_level_replay_unsafe"
    assert issue["severity"] == "error"
    assert issue["account"] == "ebybitsub03"
    assert issue["hsl_signal_mode"] == "portfolio"
    assert issue["enabled_scopes"] == ["portfolio"]
    assert issue["balance_override_active"] is True
    assert issue["balance_override_source"] == "argument"
    assert "balance_override" not in issue
    assert "1000" not in issue["command_key"]
    assert summary["processes"]["config_checks"]["hard_failures"] == 1
    assert len(summary["processes"]["config_checks"]["issues"]) == 1
    assert brief["processes"]["config_checks"]["hard_failures"] == 1
    assert brief["processes"]["config_checks"]["issues_count"] == 1


def test_live_smoke_report_allows_coin_hsl_with_balance_override(
    tmp_path,
    monkeypatch,
):
    _write_minimal_monitor_event(tmp_path / "monitor")
    config_path = tmp_path / "configs" / "coin_hsl.json"
    config_path.parent.mkdir()
    config_path.write_text(
        json.dumps(
            {
                "live": {"account": {"balance_override": 1000}},
                "bot": {
                    "portfolio": {"risk": {"hsl": {"scope": "coin"}}},
                    "long": {"risk": {"hsl": {"enabled": True}}},
                    "short": {"risk": {"hsl": {"enabled": True}}},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        smoke_report_module,
        "_ps_process_rows",
        lambda: (
            [
                (
                    "123 1 42 S 2.5 6.0 120000 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/coin_hsl.json -u bybit_01"
                )
            ],
            None,
        ),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        repo_root=tmp_path,
        include_processes=True,
    )

    assert report["ok"] is True
    assert report["processes"]["config_checks"] == {
        "enabled": True,
        "ok": True,
        "checked": 1,
        "skipped": 0,
        "hard_failures": 0,
        "issues": [],
    }


def test_live_smoke_report_uses_coin_default_for_missing_hsl_signal_mode_with_balance_override(
    tmp_path,
    monkeypatch,
):
    _write_minimal_monitor_event(tmp_path / "monitor")
    config_path = tmp_path / "configs" / "missing_mode_coin_hsl.json"
    config_path.parent.mkdir()
    config_path.write_text(
        json.dumps(
            {
                "live": {"account": {"balance_override": 1000}},
                "bot": {
                    "long": {"risk": {"hsl": {"enabled": True}}},
                    "short": {"risk": {"hsl": {"enabled": False}}},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        smoke_report_module,
        "_ps_process_rows",
        lambda: (
            [
                (
                    "123 1 42 S 2.5 6.0 120000 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/missing_mode_coin_hsl.json -u bybit_01"
                )
            ],
            None,
        ),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        repo_root=tmp_path,
        include_processes=True,
    )

    assert report["ok"] is True
    assert report["processes"]["config_checks"] == {
        "enabled": True,
        "ok": True,
        "checked": 1,
        "skipped": 0,
        "hard_failures": 0,
        "issues": [],
    }


def test_live_smoke_report_includes_repository_metadata(tmp_path, monkeypatch):
    _write_minimal_monitor_event(tmp_path / "monitor")
    calls = []
    responses = {
        ("rev-parse", "--is-inside-work-tree"): ("true", None),
        ("rev-parse", "HEAD"): ("abcdef1234567890", None),
        ("rev-parse", "--short", "HEAD"): ("abcdef1", None),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("v8", None),
        ("status", "--porcelain", "--untracked-files=no"): (
            " M src/live/smoke_report.py\nM  tests/test_live_smoke_report.py",
            None,
        ),
    }

    def fake_git_output(repo_root, args, *, timeout=2.0):
        calls.append((repo_root, tuple(args), timeout))
        return responses[tuple(args)]

    monkeypatch.setattr(smoke_report_module, "_git_output", fake_git_output)

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        repo_root=tmp_path,
    )

    repository = report["repository"]
    assert report["ok"] is True
    assert {**repository, "root": str(Path(repository["root"]).expanduser())} == {
        "root": str(tmp_path.resolve()),
        "is_git_repo": True,
        "branch": "v8",
        "head": "abcdef1",
        "head_full": "abcdef1234567890",
        "dirty": True,
        "tracked_changes": 2,
        "error": None,
    }
    assert calls[-1][1] == ("status", "--porcelain", "--untracked-files=no")


def test_live_smoke_report_repository_root_redacts_home_prefix(tmp_path, monkeypatch):
    home = tmp_path / "home" / "operator"
    repo_root = home / "passivbot"
    _write_minimal_monitor_event(tmp_path / "monitor")
    calls = []

    def fake_git_output(root, args, *, timeout=2.0):
        calls.append(root)
        if args == ["rev-parse", "--is-inside-work-tree"]:
            return "true", None
        if args == ["rev-parse", "HEAD"]:
            return "1234567890abcdef", None
        if args == ["rev-parse", "--short", "HEAD"]:
            return "1234567", None
        if args == ["rev-parse", "--abbrev-ref", "HEAD"]:
            return "v8", None
        if args == ["status", "--porcelain", "--untracked-files=no"]:
            return "", None
        raise AssertionError(args)

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(smoke_report_module, "_git_output", fake_git_output)

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        repo_root=repo_root,
    )

    assert report["repository"]["root"] == "~/passivbot"
    assert set(calls) == {repo_root.resolve()}


def test_live_smoke_report_repository_root_redacts_common_user_dirs():
    assert (
        smoke_report_module._user_safe_display_path("/root/passivbot") == "~/passivbot"
    )
    assert (
        smoke_report_module._user_safe_display_path("/home/deploy/passivbot")
        == "~/passivbot"
    )
    assert (
        smoke_report_module._user_safe_display_path("/Users/operator/passivbot")
        == "~/passivbot"
    )


def test_live_smoke_report_discovers_repository_from_monitor_root(
    tmp_path, monkeypatch
):
    repo_root = tmp_path / "passivbot"
    (repo_root / ".git").mkdir(parents=True)
    _write_minimal_monitor_event(repo_root / "monitor")
    roots = []

    def fake_git_output(repo_root, args, *, timeout=2.0):
        roots.append(repo_root)
        if args == ["rev-parse", "--is-inside-work-tree"]:
            return "true", None
        if args == ["rev-parse", "HEAD"]:
            return "1234567890abcdef", None
        if args == ["rev-parse", "--short", "HEAD"]:
            return "1234567", None
        if args == ["rev-parse", "--abbrev-ref", "HEAD"]:
            return "v8", None
        if args == ["status", "--porcelain", "--untracked-files=no"]:
            return "", None
        raise AssertionError(args)

    monkeypatch.setattr(smoke_report_module, "_git_output", fake_git_output)

    report = build_live_smoke_report(repo_root / "monitor", logs_root=None)

    assert set(roots) == {repo_root.resolve()}
    assert Path(report["repository"]["root"]).expanduser() == repo_root.resolve()
    assert report["repository"]["dirty"] is False


def test_live_smoke_report_repository_metadata_is_observational_on_git_error(
    tmp_path,
    monkeypatch,
):
    _write_minimal_monitor_event(tmp_path / "monitor")
    monkeypatch.setattr(
        smoke_report_module,
        "_git_output",
        lambda repo_root, args, *, timeout=2.0: (None, "not_a_git_repo"),
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        repo_root=tmp_path,
    )

    assert report["ok"] is True
    assert report["hard_failures"] == 0
    repository = report["repository"]
    assert {**repository, "root": str(Path(repository["root"]).expanduser())} == {
        "root": str(tmp_path.resolve()),
        "is_git_repo": False,
        "branch": None,
        "head": None,
        "head_full": None,
        "dirty": None,
        "tracked_changes": None,
        "error": "not_a_git_repo",
    }


def test_live_smoke_report_deduplicates_plain_and_gzip_handoff_siblings(tmp_path):
    events_dir = tmp_path / "monitor" / "bybit" / "bybit_01" / "events"
    rotated_rows = [
        _monitor_row(
            event_type="cycle.started",
            seq=1,
            ts=1_782_345_600_000,
            ids={"cycle_id": "cy_rot"},
        ),
        _monitor_row(
            event_type="cycle.completed",
            seq=2,
            ts=1_782_345_601_000,
            ids={"cycle_id": "cy_rot"},
        ),
    ]
    current_rows = [
        _monitor_row(
            event_type="cycle.completed",
            seq=3,
            ts=1_782_345_605_000,
            ids={"cycle_id": "cy_cur"},
        ),
    ]
    plain_rotated = events_dir / "2026-06-25T00-00-00.ndjson"
    gz_rotated = events_dir / "2026-06-25T00-00-00.ndjson.gz"
    _write_ndjson(plain_rotated, rotated_rows)
    with gzip.open(gz_rotated, "wt", encoding="utf-8") as handle:
        for row in rotated_rows:
            handle.write(json.dumps(row) + "\n")
    _write_ndjson(events_dir / "current.ndjson", current_rows)

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
    )
    monitor = report["monitor"]
    assert monitor["records_total"] == 3
    assert monitor["live_events"] == 3
    assert monitor["event_types"]["cycle.started"] == 1
    assert monitor["event_types"]["cycle.completed"] == 2
    assert monitor["file_discovery"]["event_segments"] == 2
    assert monitor["files_scanned"] == 2
    assert monitor["scan_cost"]["files_read"] == 2
    assert monitor["scan_cost"]["records_read"] == 3

    # Also verify direct window-selection deduplicates plain + .gz handoff siblings.
    predecessor = events_dir / "2026-06-24T23-00-00.ndjson.gz"
    with gzip.open(predecessor, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(rotated_rows[0]) + "\n")
    selected, selection_report, selection_issues = (
        smoke_report_module._select_event_segments_for_window(
            [predecessor, plain_rotated, gz_rotated, events_dir / "current.ndjson"],
            since_ms=1_782_345_600_000,
            until_ms=1_782_345_610_000,
            max_files_per_bot=10,
            max_total_files=10,
            max_total_bytes=1_000_000,
        )
    )
    assert selection_issues == []
    assert selection_report["complete"] is True
    assert selected == [gz_rotated, events_dir / "current.ndjson"]


def test_live_smoke_report_preserves_segment_when_gzip_takes_over_during_discovery(
    tmp_path, monkeypatch
):
    events_dir = tmp_path / "monitor" / "bybit" / "bybit_01" / "events"
    rotated_rows = [
        _monitor_row(
            event_type="cycle.started",
            seq=1,
            ts=1_782_345_600_000,
            ids={"cycle_id": "cy_rot"},
        ),
        _monitor_row(
            event_type="cycle.completed",
            seq=2,
            ts=1_782_345_601_000,
            ids={"cycle_id": "cy_rot"},
        ),
    ]
    current_rows = [
        _monitor_row(
            event_type="cycle.completed",
            seq=3,
            ts=1_782_345_605_000,
            ids={"cycle_id": "cy_cur"},
        ),
    ]
    plain_rotated = events_dir / "2026-06-25T00-00-00.ndjson"
    gz_rotated = events_dir / "2026-06-25T00-00-00.ndjson.gz"
    _write_ndjson(plain_rotated, rotated_rows)
    _write_ndjson(events_dir / "current.ndjson", current_rows)

    original_is_file = Path.is_file
    handed_off = {"done": False}

    def gated_is_file(self_path: Path) -> bool:
        if self_path == plain_rotated and not handed_off["done"]:
            handed_off["done"] = True
            with gzip.open(gz_rotated, "wt", encoding="utf-8") as handle:
                for row in rotated_rows:
                    handle.write(json.dumps(row) + "\n")
            plain_rotated.unlink()
        return original_is_file(self_path)

    monkeypatch.setattr(Path, "is_file", gated_is_file)
    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
    )
    assert handed_off["done"] is True
    assert not plain_rotated.exists()
    assert gz_rotated.exists()
    monitor = report["monitor"]
    assert monitor["records_total"] == 3
    assert monitor["live_events"] == 3
    assert monitor["event_types"]["cycle.started"] == 1
    assert monitor["event_types"]["cycle.completed"] == 2
    assert monitor["file_discovery"]["event_segments"] == 2
    assert monitor["files_scanned"] == 2


def test_live_smoke_report_window_segment_selection_includes_full_terminal_timestamp_bucket(
    tmp_path,
):
    events_dir = tmp_path / "monitor" / "bybit" / "bybit_01" / "events"
    predecessor = events_dir / "1970-01-01T00-00-01.aaaaaaaa.ndjson.gz"
    later_in_sec_lower_uuid = events_dir / "1970-01-01T00-00-02.00000001.ndjson.gz"
    earlier_in_sec_higher_uuid = events_dir / "1970-01-01T00-00-02.ffff0001.ndjson.gz"
    next_sec = events_dir / "1970-01-01T00-00-03.11111111.ndjson.gz"
    current_path = events_dir / "current.ndjson"

    events_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in (
        (
            predecessor,
            [
                _monitor_row(
                    event_type="cycle.completed",
                    seq=1,
                    ts=1_500,
                    ids={"cycle_id": "pred"},
                )
            ],
        ),
        (
            earlier_in_sec_higher_uuid,
            [
                _monitor_row(
                    event_type="cycle.completed",
                    seq=2,
                    ts=2_100,
                    ids={"cycle_id": "in_window"},
                )
            ],
        ),
        (
            later_in_sec_lower_uuid,
            [
                _monitor_row(
                    event_type="cycle.completed",
                    seq=3,
                    ts=2_600,
                    ids={"cycle_id": "after_window"},
                )
            ],
        ),
        (
            next_sec,
            [
                _monitor_row(
                    event_type="cycle.completed",
                    seq=4,
                    ts=3_100,
                    ids={"cycle_id": "next_sec"},
                )
            ],
        ),
    ):
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    _write_ndjson(
        current_path,
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=5,
                ts=4_000,
                ids={"cycle_id": "cur"},
            )
        ],
    )

    report = build_live_smoke_report(
        tmp_path / "monitor",
        logs_root=None,
        include_rotated=True,
        since_ms=2_001,
        until_ms=2_500,
        select_event_segments_for_window=True,
        max_window_event_files_per_bot=10,
        max_window_event_files_total=10,
        max_window_event_bytes_total=1_000_000,
    )
    assert report["ok"] is True
    assert report["event_window"]["segment_selection"]["complete"] is True
    assert report["event_window"]["segment_selection"]["files_selected"] == 2
    assert report["event_window"]["events_considered"] == 1
    assert report["monitor"]["event_types"]["cycle.completed"] == 1

    # Verify all terminal-bucket files are charged to max_files_per_bot (both UUID and legacy).
    selected_limited, report_limited, issues_limited = (
        smoke_report_module._select_event_segments_for_window(
            [
                predecessor,
                later_in_sec_lower_uuid,
                earlier_in_sec_higher_uuid,
                next_sec,
                current_path,
            ],
            since_ms=2_001,
            until_ms=2_500,
            max_files_per_bot=1,
            max_total_files=10,
            max_total_bytes=1_000_000,
        )
    )
    assert selected_limited == []
    assert report_limited["complete"] is False
    assert any(
        issue["code"] == "event_window_segment_limit_exceeded"
        for issue in issues_limited
    )

    legacy_dir = tmp_path / "legacy_monitor" / "bybit" / "bybit_01" / "events"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_pred = legacy_dir / "1970-01-01T00-00-01.ndjson.gz"
    legacy_first = legacy_dir / "1970-01-01T00-00-02.ndjson.gz"
    legacy_second = legacy_dir / "1970-01-01T00-00-02.1.ndjson.gz"
    legacy_current = legacy_dir / "current.ndjson"
    for p in (legacy_pred, legacy_first, legacy_second):
        with gzip.open(p, "wt", encoding="utf-8") as handle:
            handle.write("{}\n")
    _write_ndjson(legacy_current, [])
    selected_legacy, report_legacy, issues_legacy = (
        smoke_report_module._select_event_segments_for_window(
            [legacy_pred, legacy_first, legacy_second, legacy_current],
            since_ms=2_001,
            until_ms=2_500,
            max_files_per_bot=10,
            max_total_files=10,
            max_total_bytes=1_000_000,
        )
    )
    assert issues_legacy == []
    assert report_legacy["complete"] is True
    assert selected_legacy == sorted(
        [legacy_first, legacy_second], key=lambda path: (str(path.parent), path.name)
    )
