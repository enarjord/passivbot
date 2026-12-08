from __future__ import annotations

import gzip
import json
import os
import subprocess
import tarfile
from contextlib import contextmanager
from pathlib import Path

import pytest

import live.incident_bundle as incident_bundle_module
import live.smoke_report as smoke_report_module
from live.event_file_rows import EventRowWindow
from live.incident_bundle import (
    _copy_event_segments,
    _redact_url_userinfo,
    build_live_incident_bundle,
)
from tools import live_incident_bundle


def _monitor_row(
    *,
    event_type: str,
    seq: int,
    ts: int,
    status: str = "succeeded",
    level: str = "info",
    reason_code: str = "test",
    exchange: str = "binance",
    user: str = "binance_01",
    source: str = "live",
    component: str = "test",
    symbol: str | None = None,
    pside: str | None = None,
    side: str | None = None,
    ids: dict | None = None,
    tags: list[str] | None = None,
    data: dict | None = None,
) -> dict:
    event_data = {"seq": seq, "detail": "kept only when include_data is enabled"}
    if data is not None:
        event_data.update(data)
    live_event = {
        "schema_version": 1,
        "event_id": f"evt_{seq}",
        "event_type": event_type,
        "level": level,
        "source": source,
        "component": component,
        "exchange": exchange,
        "user": user,
        "symbol": symbol,
        "pside": pside,
        "side": side,
        "status": status,
        "reason_code": reason_code,
        "data": event_data,
        "ids": dict(ids or {}),
    }
    return {
        "exchange": exchange,
        "user": user,
        "kind": event_type,
        "tags": list(tags or ["test"]),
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


def _read_tar_json(tar, name: str):
    member = tar.extractfile(name)
    assert member is not None
    return json.loads(member.read().decode())


def _assert_nonnegative_elapsed_scan_cost(scan_cost, expected):
    assert set(scan_cost) == {
        "elapsed_ms",
        "physical_bytes_read",
        "physical_bytes_known",
        "decoded_bytes_read",
        "decoded_bytes_known",
        "files_read",
        "records_read",
        "read_methods",
    }
    assert isinstance(scan_cost["elapsed_ms"], float)
    assert scan_cost["elapsed_ms"] >= 0.0
    actual = {key: value for key, value in scan_cost.items() if key != "elapsed_ms"}
    assert actual == expected


def test_incident_bundle_time_window_scan_cost_full_read_counts_nonblank_rows(tmp_path):
    events_path = (
        tmp_path / "monitor" / "binance" / "binance_01" / "events" / "current.ndjson"
    )
    first = json.dumps(_monitor_row(event_type="cycle.completed", seq=1, ts=1000))
    second = json.dumps(_monitor_row(event_type="cycle.completed", seq=2, ts=2000))
    events_path.parent.mkdir(parents=True)
    events_path.write_text(f"{first}\n\n{second}\n", encoding="utf-8")

    report = incident_bundle_module._build_time_window_report(
        tmp_path / "monitor",
        since_ms=0,
        until_ms=None,
        include_rotated=False,
        include_data=False,
        limit=10,
    )

    _assert_nonnegative_elapsed_scan_cost(
        report["scan_cost"],
        {
            "physical_bytes_read": events_path.stat().st_size,
            "physical_bytes_known": True,
            "decoded_bytes_read": events_path.stat().st_size,
            "decoded_bytes_known": True,
            "files_read": 1,
            "records_read": 2,
            "read_methods": {"full_scan": 1},
        },
    )
    assert report["matched_events"] == 2


def test_incident_bundle_time_window_scan_cost_seek_tail_counts_selected_rows(tmp_path):
    events_path = (
        tmp_path / "monitor" / "binance" / "binance_01" / "events" / "current.ndjson"
    )
    _write_ndjson(
        events_path,
        [
            _monitor_row(event_type="cycle.completed", seq=1, ts=1000),
            _monitor_row(event_type="cycle.completed", seq=2, ts=2000),
            _monitor_row(event_type="cycle.completed", seq=3, ts=3000),
        ],
    )

    report = incident_bundle_module._build_time_window_report(
        tmp_path / "monitor",
        since_ms=0,
        until_ms=None,
        include_rotated=False,
        include_data=False,
        event_tail_lines=1,
        limit=10,
    )

    _assert_nonnegative_elapsed_scan_cost(
        report["scan_cost"],
        {
            "physical_bytes_read": events_path.stat().st_size,
            "physical_bytes_known": True,
            "decoded_bytes_read": events_path.stat().st_size,
            "decoded_bytes_known": True,
            "files_read": 1,
            "records_read": 1,
            "read_methods": {"seek_tail": 1},
        },
    )
    assert [event["seq"] for event in report["events"]] == [3]


def test_incident_bundle_time_window_scan_cost_gzip_tracks_physical_and_decoded_bytes(
    tmp_path,
):
    events_path = (
        tmp_path
        / "monitor"
        / "binance"
        / "binance_01"
        / "events"
        / "20260719.ndjson.gz"
    )
    rows = [
        _monitor_row(
            event_type="cycle.completed",
            seq=index,
            ts=index * 1000,
            data={"padding": "x" * 1000},
        )
        for index in range(1, 5)
    ]
    decoded = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    events_path.parent.mkdir(parents=True)
    with gzip.open(events_path, "wb") as stream:
        stream.write(decoded)

    report = incident_bundle_module._build_time_window_report(
        tmp_path / "monitor",
        since_ms=0,
        until_ms=None,
        include_rotated=True,
        include_data=False,
        limit=10,
    )

    _assert_nonnegative_elapsed_scan_cost(
        report["scan_cost"],
        {
            "physical_bytes_read": events_path.stat().st_size,
            "physical_bytes_known": True,
            "decoded_bytes_read": len(decoded),
            "decoded_bytes_known": True,
            "files_read": 1,
            "records_read": 4,
            "read_methods": {"full_scan": 1},
        },
    )
    assert (
        report["scan_cost"]["physical_bytes_read"]
        < report["scan_cost"]["decoded_bytes_read"]
    )


def test_incident_bundle_time_window_scan_cost_marks_failed_or_unmeasurable_reads_unknown(
    tmp_path,
    monkeypatch,
):
    for exchange in ("binance", "okx"):
        _write_ndjson(
            tmp_path
            / "monitor"
            / exchange
            / f"{exchange}_01"
            / "events"
            / "current.ndjson",
            [_monitor_row(event_type="cycle.completed", seq=1, ts=1000)],
        )

    @contextmanager
    def fake_event_file_rows(path, *, max_tail_lines=0):
        del max_tail_lines
        if "okx" in path.parts:
            raise OSError("unavailable for test")
        yield [
            (1, json.dumps(_monitor_row(event_type="cycle.completed", seq=1, ts=1000)))
        ], EventRowWindow(method="unmeasurable")

    monkeypatch.setattr(
        incident_bundle_module,
        "event_file_rows",
        fake_event_file_rows,
    )

    report = incident_bundle_module._build_time_window_report(
        tmp_path / "monitor",
        since_ms=0,
        until_ms=None,
        include_rotated=False,
        include_data=False,
        limit=10,
    )

    _assert_nonnegative_elapsed_scan_cost(
        report["scan_cost"],
        {
            "physical_bytes_read": None,
            "physical_bytes_known": False,
            "decoded_bytes_read": None,
            "decoded_bytes_known": False,
            "files_read": 1,
            "records_read": 1,
            "read_methods": {"unmeasurable": 1},
        },
    )
    assert report["files_scanned"] == 2
    assert report["issues"] == [
        {
            "path": str(
                tmp_path / "monitor" / "okx" / "okx_01" / "events" / "current.ndjson"
            ),
            "line": None,
            "severity": "error",
            "code": "read_failed",
            "message": "unavailable for test",
        }
    ]


def test_incident_bundle_time_window_scan_cost_is_zero_and_known_when_disabled(
    tmp_path,
):
    report = incident_bundle_module._build_time_window_report(
        tmp_path / "monitor",
        since_ms=None,
        until_ms=None,
        include_rotated=False,
        include_data=False,
        limit=10,
    )

    assert report["scan_cost"] == {
        "elapsed_ms": 0.0,
        "physical_bytes_read": 0,
        "physical_bytes_known": True,
        "decoded_bytes_read": 0,
        "decoded_bytes_known": True,
        "files_read": 0,
        "records_read": 0,
        "read_methods": {},
    }


def test_live_incident_bundle_collects_hashes_snapshots_events_and_window(tmp_path):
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
                event_type="order_wave.started",
                seq=3,
                ts=1100,
                ids={"cycle_id": "cy_1", "order_wave_id": "wave_1"},
            ),
            _monitor_row(
                event_type="execution.create_sent",
                seq=4,
                ts=1200,
                ids={
                    "cycle_id": "cy_1",
                    "order_wave_id": "wave_1",
                    "action_id": "wave_1:create:0",
                },
            ),
            _monitor_row(
                event_type="remote_call.failed",
                seq=2,
                ts=2000,
                status="failed",
                level="warning",
                reason_code="authoritative_balance",
                component="state.refresh",
                symbol="BTC/USDT:USDT",
                ids={"cycle_id": "cy_2", "remote_call_id": "rc_1"},
                data={
                    "kind": "authoritative_state_fetch",
                    "surface": "balance",
                    "elapsed_ms": 5000,
                    "error_type": "RequestTimeout",
                    "error": "api_key=REMOTE_SECRET",
                },
            ),
            _monitor_row(
                event_type="execution.create_succeeded",
                seq=5,
                ts=2100,
                status="succeeded",
                level="info",
                reason_code="exchange_acknowledged",
                component="execution.order_write",
                symbol="ETH/USDT:USDT",
                ids={
                    "cycle_id": "cy_3",
                    "order_wave_id": "wave_2",
                    "action_id": "wave_2:create:0",
                },
                data={
                    "price": 123.45,
                    "qty": 0.678,
                    "order_id_short": "raw_order_id_should_not_summarize",
                    "client_order_id_short": "raw_client_id_should_not_summarize",
                    "result_status": "open",
                },
            ),
            _monitor_row(
                event_type="hsl.status",
                seq=6,
                ts=2200,
                status="degraded",
                level="info",
                reason_code="cooldown_active",
                component="risk.hsl",
                symbol="ZEC/USDT:USDT",
                pside="long",
                ids={"cycle_id": "cy_risk_1"},
                data={
                    "signal_mode": "coin",
                    "tier": "red",
                    "cooldown_until_ms": 999999,
                    "cooldown_remaining_seconds": 123.4,
                    "drawdown_raw": 0.42,
                    "balance": 12345.67,
                    "secret_marker": "risk-secret",
                },
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=7,
                ts=2300,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
                component="ema.bundle",
                symbol="BTC/USDT:USDT",
                ids={"cycle_id": "cy_ema_1"},
                data={
                    "candidate_unavailable": {
                        "count": 1,
                        "sample": ["BTC/USDT:USDT"],
                        "truncated": 0,
                    },
                    "unavailable": {
                        "count": 2,
                        "sample": ["BTC/USDT:USDT", "ETH/USDT:USDT"],
                        "truncated": 0,
                    },
                    "candidate_unavailable_groups": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {
                                "count": 1,
                                "sample": ["BTC/USDT:USDT"],
                                "truncated": 0,
                            },
                            "error_types": ["MissingCloseEma"],
                            "example_error": "ema-secret-marker",
                        }
                    ],
                    "unavailable_reasons": [
                        {
                            "reason": "cache_only_fetch_failed",
                            "symbols": {
                                "count": 2,
                                "sample": ["BTC/USDT:USDT", "ETH/USDT:USDT"],
                                "truncated": 0,
                            },
                        }
                    ],
                    "raw_exchange_payload": {"api_key": "EMA_SECRET"},
                },
            ),
            _monitor_row(
                event_type="exchange.config_refresh",
                seq=8,
                ts=2350,
                status="failed",
                level="warning",
                reason_code="exchange_config_refresh_failed",
                component="exchange.config",
                ids={"cycle_id": "cy_cfg_1"},
                data={
                    "context": "maintain_hourly_cycle",
                    "operation": "init_markets",
                    "started_ms": 2300,
                    "elapsed_ms": 50,
                    "error_type": "RequestTimeout",
                    "error": "kucoin apiKey=CONFIG_SECRET",
                },
            ),
            _monitor_row(
                event_type="planning.unavailable",
                seq=9,
                ts=2400,
                status="degraded",
                level="debug",
                reason_code="staged_execution_precondition",
                component="planning",
                ids={"cycle_id": "cy_stage_1"},
                data={
                    "context": "rust order calculation",
                    "defer_reason": "staged_planner_inputs_not_fresh",
                    "missing": ["completed_candles"],
                    "timings_ms": {
                        "market_state": 250,
                        "secret_timing": "STAGED_SECRET",
                    },
                },
            ),
            _monitor_row(
                event_type="health.summary",
                seq=10,
                ts=2450,
                status="succeeded",
                level="debug",
                reason_code="periodic_health_summary",
                component="health",
                ids={"cycle_id": "cy_health_1"},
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
                    "raw_status": "PIPELINE_SECRET",
                },
            ),
            _monitor_row(
                event_type="bot.shutdown.stage",
                seq=11,
                ts=2480,
                status="degraded",
                level="warning",
                reason_code="maintainers_timeout",
                component="shutdown",
                ids={"cycle_id": "cy_shutdown_1"},
                data={
                    "stage": "maintainers_timeout",
                    "elapsed_s": 6.25,
                    "task_count": 4,
                    "timeout_s": 5.0,
                    "error": "Authorization: Bearer SHUTDOWN_SECRET",
                },
            ),
            _monitor_row(
                event_type="fills.refresh_summary",
                seq=12,
                ts=2490,
                status="ready",
                level="debug",
                reason_code="fill_cache_ready",
                component="fills.refresh",
                ids={"cycle_id": "cy_fill_1"},
                data={
                    "source": "exchange",
                    "refresh_mode": "periodic",
                    "elapsed_ms": 420,
                    "history_scope": "all",
                    "event_count_after": 2705,
                    "new_count": 1,
                    "coverage_ready_after": True,
                    "raw_payload": "FILL_REFRESH_SECRET",
                },
            ),
            _monitor_row(
                event_type="bot.startup_timing",
                seq=13,
                ts=2492,
                status="succeeded",
                level="debug",
                reason_code="startup_phase_ready",
                component="startup",
                ids={"cycle_id": "cy_startup_1"},
                data={
                    "phase": "startup",
                    "elapsed_ms": 10000,
                    "since_previous_ms": 7000,
                    "details": "ready api_key=STARTUP_SECRET",
                },
            ),
            _monitor_row(
                event_type="health.summary",
                seq=14,
                ts=2494,
                status="succeeded",
                level="debug",
                reason_code="risk_mode_changed",
                component="risk.hsl",
                ids={"cycle_id": "cy_risk_1"},
                data={
                    "signal_mode": "coin",
                    "stage": "full_replay",
                    "rows": 985965,
                    "pairs": 24,
                    "timeline_rows": 43201,
                    "full_elapsed_s": 1623.4,
                    "startup_blocking_elapsed_s": 1623.4,
                    "balance": 123456.78,
                    "secret": "RISK_SECRET",
                },
            ),
        ],
    )
    (events_dir / "20260629.ndjson.gz").write_bytes(b"")
    snapshot = tmp_path / "monitor" / "binance" / "binance_01" / "state.latest.json"
    snapshot.write_text(
        json.dumps(
            {
                "ok": True,
                "api_key": "SNAPSHOT_KEY",
                "nested": {
                    "authorization": "Bearer SNAPSHOT_TOKEN",
                    "url": "https://user:pass@example.com/path",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    unexpected_snapshot = (
        tmp_path / "monitor" / "binance" / "binance_01" / "debug_dump.json"
    )
    unexpected_snapshot.write_text(
        '{"secret": "do-not-copy-snapshot"}\n', encoding="utf-8"
    )
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "bot.log").write_text(
        "1970-01-01T00:00:02Z ERROR request timeout\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text('{"api_key": "do-not-copy"}\n', encoding="utf-8")
    output = tmp_path / "incident.tar.gz"

    report = build_live_incident_bundle(
        tmp_path / "monitor",
        output_path=output,
        logs_root=logs_dir,
        config_paths=[config_path],
        cycle_id="cy_1",
        since_ms=1500,
        until_ms=2500,
        include_data=False,
        include_performance_report=True,
        performance_sections=["risk_activity"],
        max_event_segment_bytes=100_000,
        cwd=tmp_path,
    )

    assert report["ok"] is True
    assert report["bundle_path"] == str(output)
    assert report["event_report"]["cycle_matched_events"] == 3
    assert report["event_report"]["file_discovery"] == {
        "bot_path_pruning_applied": False,
        "candidate_files": 2,
        "event_segments": 2,
        "opaque_bot_id_full_scan": False,
        "rotated_skipped": 1,
        "scope_pruned": 0,
    }
    assert report["event_report"]["trace_summary_matched_events"] == 3
    assert report["event_report"]["order_trace_matched_events"] == 2
    assert report["event_report"]["cycle_trace_matched_events"] == 3
    assert report["problem_event_report"]["enabled"] is True
    assert report["problem_event_report"]["matched_events"] == 0
    assert report["time_window"]["files_scanned"] == 1
    assert report["time_window"]["file_discovery"] == {
        "bot_path_pruning_applied": False,
        "candidate_files": 2,
        "event_segments": 2,
        "opaque_bot_id_full_scan": False,
        "rotated_skipped": 1,
        "scope_pruned": 0,
    }
    assert report["time_window"]["matched_events"] == 11
    assert report["performance_report"]["ok"] is True
    assert report["performance_report"]["event_window"] == {
        "enabled": True,
        "since_ms": 1500,
        "until_ms": 2500,
        "events_considered": 11,
        "events_skipped_before": 3,
        "events_skipped_after": 0,
        "invalid_window_ts": 0,
    }
    assert "risk_activity" in report["performance_report"]
    assert "performance" not in report["performance_report"]
    assert report["smoke_report"]["event_window"] == {
        "enabled": True,
        "since_ms": 1500,
        "until_ms": 2500,
        "events_considered": 11,
        "events_skipped_before": 3,
        "events_skipped_after": 0,
        "invalid_window_ts": 0,
    }
    smoke_log_summary = report["smoke_report"]["logs"]
    assert {
        key: value for key, value in smoke_log_summary.items() if key != "scan_cost"
    } == {
        "max_files": 8,
        "tail_lines": 500,
        "max_matches": 100,
        "files_scanned": 1,
        "hard_matches": 0,
        "attention_matches": 1,
        "risk_attention_matches": 0,
        "risk_hard_matches": 0,
        "non_risk_attention_matches": 1,
        "non_risk_hard_matches": 0,
        "dropped_unparsed_attention_matches": 0,
        "dropped_unparsed_hard_matches": 0,
        "window": {
            "enabled": True,
            "since_ms": 1500,
            "until_ms": 2500,
            "lines_considered": 1,
            "lines_skipped_before": 0,
            "lines_skipped_after": 0,
            "lines_skipped_unparsed": 0,
            "unparsed_policy": "keep",
            "unparsed_ts": 0,
            "dropped_unparsed_attention_matches": 0,
            "dropped_unparsed_hard_matches": 0,
        },
    }
    _assert_nonnegative_elapsed_scan_cost(
        smoke_log_summary["scan_cost"],
        {
            "physical_bytes_read": (logs_dir / "bot.log").stat().st_size,
            "physical_bytes_known": True,
            "decoded_bytes_read": (logs_dir / "bot.log").stat().st_size,
            "decoded_bytes_known": True,
            "files_read": 1,
            "records_read": 1,
            "read_methods": {"full_scan": 1},
        },
    )
    assert report["smoke_report"]["hard_failure_sources"] == {
        "monitor_errors": 0,
        "invalid_event_rows": 0,
        "hard_problem_events": 0,
        "log_hard_matches": 0,
        "process_hard_failures": 0,
        "total": 0,
    }
    assert report["smoke_report"]["attention_sources"] == {
        "problem_events": 6,
        "log_attention_matches": 1,
        "dropped_unparsed_attention_matches": 0,
        "total": 7,
    }
    assert report["smoke_report"]["recovered_problem_events"] == {
        "total": 0,
        "hard": 0,
        "event_types": {},
    }
    assert report["smoke_report"]["problem_events"] == {
        "total": 6,
        "hard": 0,
        "non_hard": 6,
        "groups_truncated": True,
        "event_types_truncated": True,
        "hard_event_types_truncated": False,
        "non_hard_event_types_truncated": True,
        "event_types": {
            "bot.shutdown.stage": 1,
            "ema.unavailable": 1,
            "exchange.config_refresh": 1,
            "hsl.status": 1,
            "planning.unavailable": 1,
        },
        "hard_event_types": {},
        "non_hard_event_types": {
            "bot.shutdown.stage": 1,
            "ema.unavailable": 1,
            "exchange.config_refresh": 1,
            "hsl.status": 1,
            "planning.unavailable": 1,
        },
        "groups": [
            {
                "bot": "binance/binance_01",
                "event_type": "bot.shutdown.stage",
                "reason_code": "maintainers_timeout",
                "status": "degraded",
                "level": "warning",
                "hard": False,
                "component": "shutdown",
                "count": 1,
                "latest_ts": 2480,
            },
            {
                "bot": "binance/binance_01",
                "event_type": "planning.unavailable",
                "reason_code": "staged_execution_precondition",
                "status": "degraded",
                "level": "debug",
                "hard": False,
                "component": "planning",
                "count": 1,
                "latest_ts": 2400,
            },
            {
                "bot": "binance/binance_01",
                "event_type": "exchange.config_refresh",
                "reason_code": "exchange_config_refresh_failed",
                "status": "failed",
                "level": "warning",
                "hard": False,
                "component": "exchange.config",
                "count": 1,
                "latest_ts": 2350,
            },
            {
                "bot": "binance/binance_01",
                "event_type": "ema.unavailable",
                "reason_code": "required_ema_unavailable",
                "status": "degraded",
                "level": "warning",
                "hard": False,
                "symbol": "BTC/USDT:USDT",
                "component": "ema.bundle",
                "count": 1,
                "latest_ts": 2300,
            },
            {
                "bot": "binance/binance_01",
                "event_type": "hsl.status",
                "reason_code": "cooldown_active",
                "status": "degraded",
                "level": "info",
                "hard": False,
                "symbol": "ZEC/USDT:USDT",
                "pside": "long",
                "component": "risk.hsl",
                "count": 1,
                "latest_ts": 2200,
            },
        ],
    }
    assert report["smoke_report"]["execution"] == {
        "total": 1,
        "bots": 1,
        "failed": 0,
        "rejected": 0,
        "ambiguous": 0,
        "confirmation_timeout": 0,
        "event_types": {"execution.create_succeeded": 1},
        "statuses": {"succeeded": 1},
        "outcomes": {"create_succeeded": 1},
    }
    assert report["smoke_report"]["risk_events"]["total"] == 1
    assert report["smoke_report"]["risk_events"]["attention_groups"] == [
        {
            "bot": "binance/binance_01",
            "event_type": "hsl.status",
            "reason_code": "cooldown_active",
            "status": "degraded",
            "level": "info",
            "symbol": "ZEC/USDT:USDT",
            "pside": "long",
            "component": "risk.hsl",
            "count": 1,
            "latest_ts": 2200,
            "latest_data": {
                "signal_mode": "coin",
                "tier": "red",
                "cooldown_until_ms": 999999,
                "cooldown_remaining_seconds": 123.4,
            },
        }
    ]
    assert report["smoke_report"]["ema_readiness"] == {
        "total": 1,
        "bots": 1,
        "latest_candidate_unavailable_total": 1,
        "latest_unavailable_total": 2,
        "latest_optional_drop_total": 0,
        "event_types": {"ema.unavailable": 1},
        "latest_candidate_reason_counts": {"cache_only_fetch_failed": 1},
        "latest_unavailable_reason_counts": {"cache_only_fetch_failed": 2},
        "latest_candidate_reason_symbols": {
            "cache_only_fetch_failed": {
                "count": 1,
                "sample": ["BTC/USDT:USDT"],
                "truncated": 0,
            }
        },
        "latest_unavailable_reason_symbols": {
            "cache_only_fetch_failed": {
                "count": 2,
                "sample": ["BTC/USDT:USDT", "ETH/USDT:USDT"],
                "truncated": 0,
            }
        },
        "latest_candidate_error_type_counts": {"MissingCloseEma": 1},
    }
    assert report["smoke_report"]["exchange_config_refresh"] == {
        "total": 1,
        "bots": 1,
        "succeeded": 0,
        "failed": 1,
        "failure_percent": 100.0,
        "failed_bots": 1,
        "latest_statuses": {"failed": 1},
        "latest_failed_bots": 1,
        "recovered_bots": 0,
        "event_types": {"exchange.config_refresh": 1},
    }
    assert report["smoke_report"]["staged_readiness"] == {
        "total": 1,
        "bots": 1,
        "latest_missing_surface_total": 1,
        "latest_invalid_surface_total": 0,
        "event_types": {"planning.unavailable": 1},
        "latest_missing_surfaces": {"completed_candles": 1},
        "reason_codes": {"staged_execution_precondition": 1},
        "latest_defer_reasons": {"staged_planner_inputs_not_fresh": 1},
        "latest_contexts": {"rust order calculation": 1},
        "latest_timings_ms_max": {"market_state": 250},
    }
    assert report["smoke_report"]["event_pipeline"] == {
        "total": 1,
        "bots": 1,
        "latest_queue_depth_total": 3,
        "latest_queue_unfinished_total": 4,
        "latest_dropped_total": 2,
        "latest_sink_error_total": 1,
        "latest_degraded_total": 3,
        "latest_worker_not_alive_count": 1,
        "latest_stopping_count": 1,
        "integrity": {
            "ok": False,
            "attention": True,
            "attention_count": 3,
            "source_counts": {
                "drops": 2,
                "sink_errors": 1,
                "unexpectedly_dead_workers": 0,
                "total": 3,
            },
        },
        "event_types": {"health.summary": 1},
    }
    assert report["smoke_report"]["shutdown_events"] == {
        "total": 1,
        "event_types": {"bot.shutdown.stage": 1},
        "lifecycle": {
            "observed_bots": 0,
            "complete_bots": 0,
            "incomplete_bots": 0,
        },
    }
    assert report["smoke_report"]["remote_calls"] == {
        "total": 1,
        "succeeded": 0,
        "failed": 1,
        "throttled": 0,
        "failure_percent": 100,
        "throttled_percent": 0,
        "failed_reason_codes": {"authoritative_balance": 1},
        "failed_error_types": {"RequestTimeout": 1},
        "failed_kinds": {"authoritative_state_fetch": 1},
        "failed_surfaces": {"balance": 1},
        "slowest": [
            {
                "bot": "binance/binance_01",
                "kind": "authoritative_state_fetch",
                "surface": "balance",
                "count": 1,
                "failed": 1,
                "max_ms": 5000,
                "p95_ms": 5000,
                "latest_elapsed_ms": 5000,
                "latest_symbol": "BTC/USDT:USDT",
            }
        ],
    }
    assert (
        report["smoke_report"]["account_critical_remote_calls"]
        == report["smoke_report"]["remote_calls"]
    )
    assert report["smoke_report"]["fill_refresh"] == {
        "total": 1,
        "bots": 1,
        "failed": 0,
        "failure_percent": 0.0,
        "failed_bots": 0,
        "latest_failed_bots": 0,
        "recovered_groups": 0,
        "statuses": {"ready": 1},
    }
    assert report["smoke_report"]["startup_timings"] == {
        "bots": 1,
        "phases": 1,
        "over_budget_phases": 0,
        "incomplete_budget_phases": 1,
        "invalid_or_missing_budget_assessments": 0,
        "elapsed_budget_status_counts": {"no_baseline": 1},
        "phase_budget_status_counts": {"no_baseline": 1},
        "startup_phase_bots": 1,
        "max_latest_elapsed_ms": 10000,
        "max_latest_phase_ms": 7000,
        "max_startup_elapsed_ms": 10000,
    }
    assert report["config_hashes"] == 1
    assert report["monitor_snapshots"] == 1
    assert report["event_segments"]["included"] == 1
    assert report["event_segments"]["file_discovery"] == {
        "bot_path_pruning_applied": False,
        "candidate_files": 2,
        "event_segments": 2,
        "opaque_bot_id_full_scan": False,
        "rotated_skipped": 1,
        "scope_pruned": 0,
    }

    with tarfile.open(output, "r:gz") as tar:
        tar_names = tar.getnames()
        names = set(tar_names)
        assert len(tar_names) == len(names)
        assert "manifest.json" in names
        assert "event_report.json" in names
        assert "problem_event_report.json" in names
        assert "time_window_report.json" in names
        assert "smoke_report.json" in names
        assert "performance_report.json" in names
        assert "timeline.txt" in names
        assert "config_hashes.json" in names
        assert "binance/binance_01/state.latest.json" not in names
        assert "monitor_snapshots/binance/binance_01/state.latest.json" in names
        assert "monitor_snapshots/binance/binance_01/debug_dump.json" not in names
        assert any(name.startswith("event_segments/") for name in names)

        manifest = _read_tar_json(tar, "manifest.json")
        event_report = _read_tar_json(tar, "event_report.json")
        problem_event_report = _read_tar_json(tar, "problem_event_report.json")
        event_segments_manifest = _read_tar_json(tar, "event_segments_manifest.json")
        window_report = _read_tar_json(tar, "time_window_report.json")
        smoke_report = _read_tar_json(tar, "smoke_report.json")
        performance_report = _read_tar_json(tar, "performance_report.json")
        config_hashes = _read_tar_json(tar, "config_hashes.json")
        redacted_snapshot = _read_tar_json(
            tar,
            "monitor_snapshots/binance/binance_01/state.latest.json",
        )

    assert manifest["config_hashes"][0]["sha256"] == config_hashes[0]["sha256"]
    assert manifest["result"] == {
        "ok": report["ok"],
        "hard_failures": report["hard_failures"],
    }
    assert manifest["time_window"] == report["time_window"]
    assert manifest["time_window"]["matched_events"] == window_report["matched_events"]
    assert report["time_window"]["scan_cost"] == window_report["scan_cost"]
    assert manifest["time_window"]["scan_cost"] == window_report["scan_cost"]
    assert manifest["performance_report"] == report["performance_report"]
    assert (
        performance_report["event_window"]
        == report["performance_report"]["event_window"]
    )
    assert "risk_activity" in performance_report
    assert "performance" not in performance_report
    assert manifest["filters"]["performance_sections"] == ["risk_activity"]
    for section in ("ok", "attention", "hard_failures", "attention_count"):
        assert manifest["smoke_report"][section] == report["smoke_report"][section]
    assert (
        manifest["smoke_report"]["event_window"]
        == report["smoke_report"]["event_window"]
    )
    assert manifest["smoke_report"]["logs"] == report["smoke_report"]["logs"]
    assert (
        manifest["smoke_report"]["repository"] == report["smoke_report"]["repository"]
    )
    assert manifest["smoke_report"]["monitor"] == report["smoke_report"]["monitor"]
    for section in (
        "hard_failure_sources",
        "attention_sources",
        "recovered_problem_events",
    ):
        assert manifest["smoke_report"][section] == report["smoke_report"][section]
    assert (
        manifest["smoke_report"]["problem_events"]
        == report["smoke_report"]["problem_events"]
    )
    assert manifest["smoke_report"]["execution"] == report["smoke_report"]["execution"]
    assert (
        manifest["smoke_report"]["risk_events"] == report["smoke_report"]["risk_events"]
    )
    assert (
        manifest["smoke_report"]["ema_readiness"]
        == report["smoke_report"]["ema_readiness"]
    )
    for section in (
        "exchange_config_refresh",
        "staged_readiness",
        "event_pipeline",
        "shutdown_events",
        "remote_calls",
        "account_critical_remote_calls",
        "fill_refresh",
        "startup_timings",
    ):
        assert manifest["smoke_report"][section] == report["smoke_report"][section]
    manifest_dump = json.dumps(manifest, sort_keys=True)
    assert "raw_order_id_should_not_summarize" not in manifest_dump
    assert "raw_client_id_should_not_summarize" not in manifest_dump
    assert "risk-secret" not in manifest_dump
    assert "ema-secret-marker" not in manifest_dump
    assert "EMA_SECRET" not in manifest_dump
    assert "CONFIG_SECRET" not in manifest_dump
    assert "STAGED_SECRET" not in manifest_dump
    assert "PIPELINE_SECRET" not in manifest_dump
    assert "SHUTDOWN_SECRET" not in manifest_dump
    assert "REMOTE_SECRET" not in manifest_dump
    assert "FILL_REFRESH_SECRET" not in manifest_dump
    assert "STARTUP_SECRET" not in manifest_dump
    assert "RISK_SECRET" not in manifest_dump
    assert "12345.67" not in manifest_dump
    assert "123456.78" not in manifest_dump
    assert "0.42" not in json.dumps(
        manifest["smoke_report"]["risk_events"], sort_keys=True
    )
    assert '"price"' not in manifest_dump
    assert '"qty"' not in manifest_dump
    assert manifest["filters"]["max_log_files"] == 8
    assert manifest["filters"]["log_tail_lines"] == 500
    assert manifest["filters"]["max_log_matches"] == 100
    assert manifest["filters"]["log_window_unparsed_policy"] == "keep"
    assert manifest["filters"]["include_performance_report"] is True
    assert (
        manifest["event_segments"]["file_discovery"]
        == report["event_segments"]["file_discovery"]
    )
    assert (
        event_segments_manifest["file_discovery"]
        == report["event_segments"]["file_discovery"]
    )
    assert manifest["monitor_snapshots"][0]["redacted"] is True
    assert "do-not-copy" not in json.dumps(manifest)
    assert "do-not-copy" not in json.dumps(config_hashes)
    snapshot_dump = json.dumps(redacted_snapshot)
    assert "SNAPSHOT_KEY" not in snapshot_dump
    assert "SNAPSHOT_TOKEN" not in snapshot_dump
    assert "user:pass" not in snapshot_dump
    assert "do-not-copy-snapshot" not in snapshot_dump
    assert redacted_snapshot["api_key"] == "[redacted]"
    assert redacted_snapshot["nested"]["authorization"] == "[redacted]"
    assert redacted_snapshot["nested"]["url"] == "https://[redacted]@example.com/path"
    assert event_report["cycle"]["events"][0]["seq"] == 1
    assert event_report["file_discovery"] == report["event_report"]["file_discovery"]
    assert problem_event_report["query"]["filters"] == {
        "cycle_id": "cy_1",
        "problem_events": True,
        "since_ms": 1500,
        "until_ms": 2500,
    }
    assert problem_event_report["query"]["matched_events"] == 0
    assert "data" not in event_report["cycle"]["events"][0]
    assert event_report["cycle"]["trace_summary"]["matched_events"] == 3
    assert event_report["cycle"]["order_trace"]["matched_order_events"] == 2
    assert event_report["cycle"]["cycle_trace"]["matched_cycle_events"] == 3
    assert (
        event_report["cycle"]["cycle_trace"]["cycles"][0]["order_trace"][
            "matched_order_events"
        ]
        == 2
    )
    assert window_report["events"][0]["seq"] == 2
    assert "remote_call.failed" in window_report["timeline"][0]
    assert smoke_report["event_window"] == report["smoke_report"]["event_window"]
    assert (
        smoke_report["logs"]["max_files"] == report["smoke_report"]["logs"]["max_files"]
    )
    assert (
        smoke_report["logs"]["tail_lines"]
        == report["smoke_report"]["logs"]["tail_lines"]
    )
    assert (
        smoke_report["logs"]["max_matches"]
        == report["smoke_report"]["logs"]["max_matches"]
    )
    scan_cost = smoke_report["logs"]["scan_cost"]
    assert report["smoke_report"]["logs"]["scan_cost"] == scan_cost
    assert manifest["smoke_report"]["logs"]["scan_cost"] == scan_cost
    assert smoke_report["logs"]["window"] == report["smoke_report"]["logs"]["window"]
    assert smoke_report["remote_call_failures"]["total"] == 1
    assert smoke_report["execution_health"]["total"] == 1
    smoke_dump = json.dumps(smoke_report, sort_keys=True)
    assert "raw_order_id_should_not_summarize" not in smoke_dump
    assert "raw_client_id_should_not_summarize" not in smoke_dump
    assert '"price"' not in smoke_dump
    assert '"qty"' not in smoke_dump


def test_live_incident_bundle_embeds_problem_event_report(tmp_path):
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
                ids={"cycle_id": "cy_1", "remote_call_id": "rc_1"},
            ),
            _monitor_row(
                event_type="ema.unavailable",
                seq=3,
                ts=1200,
                status="degraded",
                level="warning",
                reason_code="stale_ema",
                symbol="ETH/USDT:USDT",
                ids={"cycle_id": "cy_2"},
            ),
        ],
    )
    output = tmp_path / "incident.tar.gz"

    report = build_live_incident_bundle(
        tmp_path / "monitor",
        output_path=output,
        logs_root="",
        cycle_id="cy_1",
        include_data=True,
        max_problem_events=10,
    )

    assert report["ok"] is True
    assert report["problem_event_report"] == {
        "enabled": True,
        "files_scanned": 1,
        "file_discovery": {
            "bot_path_pruning_applied": False,
            "candidate_files": 1,
            "event_segments": 1,
            "opaque_bot_id_full_scan": False,
            "rotated_skipped": 0,
            "scope_pruned": 0,
        },
        "live_events": 3,
        "error_count": 0,
        "warning_count": 0,
        "event_window": None,
        "matched_events": 1,
        "events_truncated": False,
        "trace_summary_matched_events": 1,
    }

    with tarfile.open(output, "r:gz") as tar:
        problem_event_report = _read_tar_json(tar, "problem_event_report.json")

    assert problem_event_report["query"]["filters"] == {
        "cycle_id": "cy_1",
        "problem_events": True,
    }
    assert problem_event_report["query"]["matched_events"] == 1
    assert (
        problem_event_report["query"]["events"][0]["event_type"] == "remote_call.failed"
    )
    assert problem_event_report["query"]["events"][0]["data"] == {
        "detail": "kept only when include_data is enabled",
        "seq": 2,
    }
    assert problem_event_report["query"]["trace_summary"]["matched_events"] == 1


def test_live_incident_bundle_cli_filters_event_reports_by_query_scopes(
    tmp_path, capsys
):
    binance_events = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    okx_events = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    _write_ndjson(
        binance_events / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=1,
                ts=1000,
                status="failed",
                level="warning",
                reason_code="request_timeout",
                exchange="binance",
                user="binance_01",
                source="live",
                component="ema.bundle",
                side="buy",
                tags=["ema"],
                data={"scope": "other", "debug_profile": "state"},
                ids={
                    "cycle_id": "cy_1",
                    "remote_call_id": "rc_binance",
                    "remote_call_group_id": "group_other",
                },
            ),
        ],
    )
    _write_ndjson(
        okx_events / "current.ndjson",
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=2,
                ts=1100,
                status="failed",
                level="warning",
                reason_code="request_timeout",
                exchange="okx",
                user="okx_01",
                source="live",
                component="execution",
                symbol="ZEC/USDT:USDT",
                side="sell",
                tags=["order", "execution"],
                data={"scope": "target", "debug_profile": "startup"},
                ids={
                    "cycle_id": "cy_2",
                    "remote_call_id": "rc_okx",
                    "remote_call_group_id": "group_target",
                },
            ),
        ],
    )
    output = tmp_path / "incident.tar.gz"

    assert (
        live_incident_bundle.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                "",
                "--exchange",
                "okx",
                "--user",
                "okx_01",
                "--bot-id",
                "okx/okx_01",
                "--level",
                "warning",
                "--source",
                "live",
                "--component",
                "execution",
                "--side",
                "sell",
                "--tag",
                "order",
                "--debug-profile",
                "startup",
                "--data-eq",
                "scope=target",
                "--remote-call-group-id",
                "group_target",
                "--since-ms",
                "0",
                "--until-ms",
                "2000",
                "--include-data",
                "--no-event-segments",
                "--performance-report",
                "--performance-section",
                "performance",
                "--output",
                str(output),
                "--compact",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["event_report"]["query_matched_events"] == 1
    assert report["problem_event_report"]["matched_events"] == 1
    assert report["performance_report"]["ok"] is True
    assert report["performance_report"]["filters"]["debug_profiles"] == ["startup"]
    assert "performance" in report["performance_report"]
    assert "startup_readiness" not in report["performance_report"]
    assert report["event_report"]["file_discovery"] == {
        "bot_path_pruning_applied": True,
        "candidate_files": 2,
        "event_segments": 2,
        "opaque_bot_id_full_scan": False,
        "rotated_skipped": 0,
        "scope_pruned": 1,
    }
    assert report["problem_event_report"]["file_discovery"] == {
        "bot_path_pruning_applied": True,
        "candidate_files": 2,
        "event_segments": 2,
        "opaque_bot_id_full_scan": False,
        "rotated_skipped": 0,
        "scope_pruned": 1,
    }
    assert report["time_window"]["files_scanned"] == 1
    assert report["time_window"]["file_discovery"] == {
        "bot_path_pruning_applied": True,
        "candidate_files": 2,
        "event_segments": 2,
        "opaque_bot_id_full_scan": False,
        "rotated_skipped": 0,
        "scope_pruned": 1,
    }

    with tarfile.open(output, "r:gz") as tar:
        event_report = _read_tar_json(tar, "event_report.json")
        problem_event_report = _read_tar_json(tar, "problem_event_report.json")
        time_window_report = _read_tar_json(tar, "time_window_report.json")
        performance_report = _read_tar_json(tar, "performance_report.json")
        timeline_text = tar.extractfile("timeline.txt").read().decode("utf-8")
        event_segments_manifest = _read_tar_json(tar, "event_segments_manifest.json")
        manifest = _read_tar_json(tar, "manifest.json")

    expected_filters = {
        "bot_ids": ["okx/okx_01"],
        "components": ["execution"],
        "data_eq": {"scope": ["target"]},
        "debug_profiles": ["startup"],
        "exchanges": ["okx"],
        "levels": ["warning"],
        "remote_call_group_ids": ["group_target"],
        "sides": ["sell"],
        "sources": ["live"],
        "tags": ["order"],
        "users": ["okx_01"],
    }
    assert event_report["query"]["filters"] == expected_filters
    assert problem_event_report["query"]["filters"] == {
        **expected_filters,
        "problem_events": True,
        "since_ms": 0,
        "until_ms": 2000,
    }
    assert time_window_report["filters"] == {
        **expected_filters,
        "since_ms": 0,
        "until_ms": 2000,
    }
    assert time_window_report["matched_events"] == 1
    assert performance_report["filters"]["debug_profiles"] == ["startup"]
    assert "performance" in performance_report
    assert "startup_readiness" not in performance_report
    assert manifest["performance_report"] == report["performance_report"]
    assert event_report["query"]["events"][0]["exchange"] == "okx"
    assert event_report["query"]["events"][0]["user"] == "okx_01"
    assert event_report["query"]["events"][0]["side"] == "sell"
    assert event_report["query"]["events"][0]["data"]["scope"] == "target"
    assert time_window_report["events"][0]["exchange"] == "okx"
    assert "seq=2" in timeline_text
    assert "seq=1" not in timeline_text
    assert len(event_segments_manifest["files"]) == 1
    assert event_segments_manifest["files"][0]["path"].endswith(
        "okx/okx_01/events/current.ndjson"
    )
    assert manifest["filters"]["exchange"] == ["okx"]
    assert manifest["filters"]["bot_id"] == ["okx/okx_01"]
    assert manifest["filters"]["debug_profile"] == ["startup"]
    assert manifest["filters"]["performance_sections"] == ["performance"]
    assert manifest["filters"]["include_performance_report"] is True
    assert manifest["filters"]["data_eq"] == ["scope=target"]
    assert manifest["filters"]["since_ms"] == 0
    assert manifest["filters"]["until_ms"] == 2000


def test_live_incident_bundle_cli_requires_performance_report_for_performance_section(
    capsys,
):
    with pytest.raises(SystemExit) as exc:
        live_incident_bundle.main(
            [
                "monitor",
                "--performance-section",
                "startup_readiness",
            ]
        )

    assert exc.value.code == 2
    assert (
        "--performance-section requires --performance-report" in capsys.readouterr().err
    )


def test_live_incident_bundle_can_skip_logs_and_segments_from_cli(tmp_path, capsys):
    events_dir = tmp_path / "monitor" / "okx" / "okx_01" / "events"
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
    (logs_dir / "bot.log").write_text(
        "2026-06-25T00:00:00Z CRITICAL skipped log\n",
        encoding="utf-8",
    )
    output = tmp_path / "incident.tar.gz"

    assert (
        live_incident_bundle.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                "",
                "--no-event-segments",
                "--no-trace-report",
                "--no-problem-report",
                "--output",
                str(output),
                "--compact",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["bundle_path"] == str(output)
    assert report["problem_event_report"] == {
        "enabled": False,
        "files_scanned": None,
        "file_discovery": {},
        "live_events": None,
        "error_count": None,
        "warning_count": None,
        "event_window": None,
        "matched_events": None,
        "events_truncated": None,
        "trace_summary_matched_events": None,
    }
    assert report["smoke_report"]["logs"]["max_files"] == 8
    assert report["smoke_report"]["logs"]["tail_lines"] == 500
    assert report["smoke_report"]["logs"]["max_matches"] == 100
    assert report["smoke_report"]["logs"]["files_scanned"] == 0
    assert report["event_segments"]["included"] == 0
    assert output.exists()
    with tarfile.open(output, "r:gz") as tar:
        assert "problem_event_report.json" not in set(tar.getnames())

    with tarfile.open(output, "r:gz") as tar:
        tar_names = tar.getnames()
        names = set(tar_names)
        assert len(tar_names) == len(names)
        assert "event_segments_manifest.json" in names
        assert not any(name.startswith("event_segments/") for name in names)
        event_segments_manifest = _read_tar_json(tar, "event_segments_manifest.json")
        event_report = _read_tar_json(tar, "event_report.json")
        smoke_report = _read_tar_json(tar, "smoke_report.json")
    assert event_segments_manifest["files"]
    assert event_segments_manifest["files"][0]["included"] is False
    assert event_segments_manifest["files"][0]["reason"] == "disabled"
    assert "sha256" not in event_segments_manifest["files"][0]
    assert "trace_summary" not in event_report["query"]
    assert "order_trace" not in event_report["query"]
    assert smoke_report["logs"]["root"] is None
    assert (
        smoke_report["logs"]["max_files"] == report["smoke_report"]["logs"]["max_files"]
    )
    assert smoke_report["logs"]["hard_matches"] == 0


def test_live_incident_bundle_cli_can_focus_embedded_smoke_report(tmp_path, capsys):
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
                component="fills.refresh",
                data={
                    "source": "cache",
                    "refresh_mode": "startup",
                    "history_scope": "all",
                    "coverage_ready_after": True,
                    "elapsed_ms": 30,
                },
            )
        ],
    )
    output = tmp_path / "incident.tar.gz"
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "bot.log").write_text(
        "1970-01-01T00:00:01Z ERROR kept in compact summary\n",
        encoding="utf-8",
    )

    assert (
        live_incident_bundle.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                str(logs_dir),
                "--no-event-segments",
                "--no-trace-report",
                "--no-problem-report",
                "--smoke-section",
                "fill_refresh",
                "--output",
                str(output),
                "--compact",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["smoke_report"]["logs"]["files_scanned"] == 1
    assert report["smoke_report"]["logs"]["attention_matches"] == 1
    with tarfile.open(output, "r:gz") as tar:
        smoke_report = _read_tar_json(tar, "smoke_report.json")
        manifest = _read_tar_json(tar, "manifest.json")
    assert smoke_report["ok"] is True
    assert smoke_report["fill_refresh_health"]["total"] == 1
    assert "logs" not in smoke_report
    assert "remote_call_health" not in smoke_report
    assert manifest["filters"]["smoke_sections"] == ["fill_refresh"]


def test_live_incident_bundle_cli_rejects_malformed_data_eq_filter(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        live_incident_bundle.main(
            [
                str(tmp_path / "monitor"),
                "--data-eq",
                "missing_equals",
            ]
        )

    assert exc_info.value.code == 2
    assert "key=value" in capsys.readouterr().err


def test_live_incident_bundle_cli_passes_log_window_unparsed_policy(
    tmp_path,
    capsys,
):
    events_dir = tmp_path / "monitor" / "okx" / "okx_01" / "events"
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
    (logs_dir / "okx_01.log").write_text(
        "\n".join(
            [
                "1970-01-01T00:00:03Z ERROR fresh in window",
                "old unparseable noise dropped",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "incident.tar.gz"

    assert (
        live_incident_bundle.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                str(logs_dir),
                "--since-ms",
                "2000",
                "--until-ms",
                "4000",
                "--log-window-unparsed-policy",
                "drop",
                "--output",
                str(output),
                "--compact",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    with tarfile.open(output, "r:gz") as tar:
        smoke_report = _read_tar_json(tar, "smoke_report.json")
    assert smoke_report["logs"]["attention_matches"] == 1
    assert smoke_report["logs"]["window"]["unparsed_policy"] == "drop"
    assert smoke_report["logs"]["window"]["lines_skipped_unparsed"] == 1


def test_live_incident_bundle_cli_recent_minutes_sets_since_ms(
    tmp_path,
    capsys,
    monkeypatch,
):
    events_dir = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(event_type="cycle.completed", seq=1, ts=1000),
            _monitor_row(event_type="cycle.completed", seq=2, ts=2500),
        ],
    )
    monkeypatch.setattr(live_incident_bundle.time, "time", lambda: 5.0)
    output = tmp_path / "incident.tar.gz"

    assert (
        live_incident_bundle.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                "",
                "--recent-minutes",
                "0.05",
                "--no-event-segments",
                "--no-trace-report",
                "--output",
                str(output),
                "--compact",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["time_window"]["matched_events"] == 1
    with tarfile.open(output, "r:gz") as tar:
        manifest = _read_tar_json(tar, "manifest.json")
        smoke_report = _read_tar_json(tar, "smoke_report.json")
        window_report = _read_tar_json(tar, "time_window_report.json")
    assert manifest["filters"]["since_ms"] == 2000
    assert manifest["filters"]["include_rotated"] is False
    assert smoke_report["event_window"]["since_ms"] == 2000
    assert window_report["filters"] == {"since_ms": 2000}


def test_live_incident_bundle_cli_event_tail_lines_bounds_event_scans(tmp_path, capsys):
    events_dir = tmp_path / "monitor" / "okx" / "okx_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(event_type="cycle.completed", seq=1, ts=1000),
            _monitor_row(
                event_type="remote_call.failed",
                seq=2,
                ts=2000,
                status="failed",
                level="warning",
            ),
            _monitor_row(event_type="cycle.completed", seq=3, ts=3000),
        ],
    )
    output = tmp_path / "incident.tar.gz"

    assert (
        live_incident_bundle.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                "",
                "--since-ms",
                "1000",
                "--event-type",
                "cycle.completed",
                "--event-tail-lines",
                "1",
                "--no-event-segments",
                "--no-trace-report",
                "--output",
                str(output),
                "--compact",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["event_report"]["query_matched_events"] == 1
    assert report["event_report"]["event_window"] == {
        "enabled": False,
        "since_ms": None,
        "until_ms": None,
        "events_considered": 1,
        "events_skipped_before": 0,
        "events_skipped_after": 0,
        "invalid_window_ts": 0,
        "files_skipped_before_window": 0,
        "event_tail_lines": 1,
        "event_tail_limited_files": 1,
        "event_tail_skipped_lines": 2,
        "event_tail_skipped_lines_exact": True,
        "event_tail_skipped_bytes": 0,
        "event_tail_line_numbers_exact": True,
        "event_tail_methods": {"seek_tail": 1},
    }
    assert report["time_window"]["matched_events"] == 1
    assert report["time_window"]["event_tail_lines"] == 1
    assert report["time_window"]["event_tail_limited_files"] == 1
    assert report["time_window"]["event_tail_skipped_lines"] == 2
    assert report["smoke_report"]["event_window"]["event_tail_lines"] == 1
    assert report["smoke_report"]["event_window"]["event_tail_limited_files"] == 1
    assert report["smoke_report"]["event_window"]["event_tail_skipped_lines"] == 2

    with tarfile.open(output, "r:gz") as tar:
        manifest = _read_tar_json(tar, "manifest.json")
        event_report = _read_tar_json(tar, "event_report.json")
        window_report = _read_tar_json(tar, "time_window_report.json")
        smoke_report = _read_tar_json(tar, "smoke_report.json")
    assert manifest["filters"]["event_tail_lines"] == 1
    assert event_report["query"]["events"][0]["seq"] == 3
    assert event_report["event_window"]["event_tail_skipped_lines"] == 2
    assert window_report["events"][0]["seq"] == 3
    assert smoke_report["event_window"]["event_tail_skipped_lines"] == 2


def test_live_incident_bundle_cli_max_event_files_per_bot_is_fair(tmp_path, capsys):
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
    for path, seq, exchange, user, label in files:
        _write_ndjson(
            path,
            [
                _monitor_row(
                    event_type="remote_call.failed",
                    seq=seq,
                    ts=seq * 100,
                    status="failed",
                    level="warning",
                    reason_code="request_timeout",
                    exchange=exchange,
                    user=user,
                    data={"label": label},
                )
            ],
        )
    for path in (binance_events / "old.ndjson", okx_events / "old.ndjson"):
        _set_mtime(path, 100)
    for path in (binance_events / "new.ndjson", okx_events / "new.ndjson"):
        _set_mtime(path, 200)
    for path in (binance_events / "current.ndjson", okx_events / "current.ndjson"):
        _set_mtime(path, 50)

    output = tmp_path / "incident.tar.gz"

    assert (
        live_incident_bundle.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                "",
                "--event-type",
                "remote_call.failed",
                "--since-ms",
                "0",
                "--include-rotated",
                "--include-data",
                "--max-event-files-per-bot",
                "2",
                "--no-event-segments",
                "--output",
                str(output),
                "--compact",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["event_report"]["query_matched_events"] == 4
    assert report["event_report"]["event_window"] == {
        "enabled": False,
        "since_ms": None,
        "until_ms": None,
        "events_considered": 4,
        "events_skipped_before": 0,
        "events_skipped_after": 0,
        "invalid_window_ts": 0,
        "files_skipped_before_window": 0,
        "max_event_files_per_bot": 2,
        "event_file_limit_scope": "per_bot",
        "event_file_limit_groups": 2,
        "event_files_before_limit": 6,
        "event_files_skipped_by_limit": 2,
        "event_file_limit_order": "current_then_recent_mtime",
    }
    assert report["problem_event_report"]["matched_events"] == 4
    assert (
        report["problem_event_report"]["event_window"]["event_file_limit_scope"]
        == "per_bot"
    )
    assert report["time_window"]["matched_events"] == 4
    assert report["time_window"]["max_event_files_per_bot"] == 2
    assert report["time_window"]["event_file_limit_groups"] == 2
    assert report["time_window"]["event_files_before_limit"] == 6
    assert report["time_window"]["event_files_skipped_by_limit"] == 2

    with tarfile.open(output, "r:gz") as tar:
        manifest = _read_tar_json(tar, "manifest.json")
        event_report = _read_tar_json(tar, "event_report.json")
        problem_event_report = _read_tar_json(tar, "problem_event_report.json")
        window_report = _read_tar_json(tar, "time_window_report.json")

    assert manifest["filters"]["max_event_files_per_bot"] == 2
    kept_labels = {event["data"]["label"] for event in event_report["query"]["events"]}
    assert kept_labels == {
        "binance_current",
        "binance_new",
        "okx_current",
        "okx_new",
    }
    assert {
        event["data"]["label"] for event in problem_event_report["query"]["events"]
    } == kept_labels
    assert {event["data"]["label"] for event in window_report["events"]} == kept_labels
    assert window_report["event_file_limit_order"] == "current_then_recent_mtime"


def test_live_incident_bundle_cli_caps_fallback_event_segments_per_bot(
    tmp_path, capsys
):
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
    for path, seq, exchange, user, label in files:
        _write_ndjson(
            path,
            [
                _monitor_row(
                    event_type="cycle.completed",
                    seq=seq,
                    ts=seq * 100,
                    exchange=exchange,
                    user=user,
                    data={"label": label},
                )
            ],
        )
    for path in (binance_events / "old.ndjson", okx_events / "old.ndjson"):
        _set_mtime(path, 100)
    for path in (binance_events / "new.ndjson", okx_events / "new.ndjson"):
        _set_mtime(path, 200)
    for path in (binance_events / "current.ndjson", okx_events / "current.ndjson"):
        _set_mtime(path, 50)

    output = tmp_path / "incident.tar.gz"

    assert (
        live_incident_bundle.main(
            [
                str(tmp_path / "monitor"),
                "--logs-root",
                "",
                "--event-type",
                "no.such.event",
                "--include-rotated",
                "--max-event-files-per-bot",
                "2",
                "--max-event-segment-bytes",
                "1000000",
                "--output",
                str(output),
                "--compact",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["event_report"]["query_matched_events"] == 0
    assert report["event_segments"]["files"] == 4
    assert report["event_segments"]["included"] == 4
    assert report["event_segments"]["selection"] == "fallback_discovered_paths"
    assert report["event_segments"]["max_event_files_per_bot"] == 2
    assert report["event_segments"]["event_file_limit_applies_to"] == (
        "fallback_discovered_segments"
    )
    assert report["event_segments"]["event_file_limit_groups"] == 2
    assert report["event_segments"]["event_files_before_limit"] == 6
    assert report["event_segments"]["event_files_skipped_by_limit"] == 2

    with tarfile.open(output, "r:gz") as tar:
        names = set(tar.getnames())
        event_segments_manifest = _read_tar_json(tar, "event_segments_manifest.json")
        manifest = _read_tar_json(tar, "manifest.json")

    included_paths = {
        item["path"]
        for item in event_segments_manifest["files"]
        if item.get("included")
    }
    assert {Path(path).name for path in included_paths} == {
        "current.ndjson",
        "new.ndjson",
    }
    assert len(included_paths) == 4
    assert not any(path.endswith("old.ndjson") for path in included_paths)
    assert sum(1 for name in names if name.startswith("event_segments/")) == 4
    assert event_segments_manifest["event_file_limit_order"] == (
        "current_then_recent_mtime"
    )
    assert manifest["event_segments"]["event_files_skipped_by_limit"] == 2


def test_live_incident_bundle_preserves_matched_event_segments_under_cap(tmp_path):
    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    files = [
        events_dir / "current.ndjson",
        events_dir / "new.ndjson",
        events_dir / "old.ndjson",
    ]
    for seq, path in enumerate(files, start=1):
        _write_ndjson(
            path,
            [
                _monitor_row(
                    event_type="cycle.completed",
                    seq=seq,
                    ts=seq * 100,
                    exchange="binance",
                    user="binance_01",
                )
            ],
        )
    _set_mtime(events_dir / "old.ndjson", 100)
    _set_mtime(events_dir / "new.ndjson", 200)
    _set_mtime(events_dir / "current.ndjson", 50)

    bundle_root = tmp_path / "bundle"
    manifest = _copy_event_segments(
        monitor_root=tmp_path / "monitor",
        bundle_root=bundle_root,
        event_report={
            "query": {
                "events": [
                    {"path": str(events_dir / "current.ndjson")},
                    {"path": str(events_dir / "new.ndjson")},
                    {"path": str(events_dir / "old.ndjson")},
                ]
            }
        },
        window_report={},
        problem_report={},
        include_rotated=True,
        include_segments=True,
        max_total_bytes=1_000_000,
        max_event_files_per_bot=1,
    )

    included_paths = {
        item["path"] for item in manifest["files"] if item.get("included")
    }
    assert included_paths == {str(path) for path in files}
    assert manifest["selection"] == "matched_report_paths"
    assert manifest["max_event_files_per_bot"] == 1
    assert manifest["event_file_limit_applies_to"] == "matched_report_paths_preserved"
    assert manifest["event_file_limit_groups"] == 0
    assert manifest["event_files_before_limit"] == 3
    assert manifest["event_files_skipped_by_limit"] == 0
    assert len(list((bundle_root / "event_segments").iterdir())) == 3


def test_live_incident_bundle_cli_rejects_invalid_window_timestamp(capsys):
    with pytest.raises(SystemExit) as exc_info:
        live_incident_bundle.main(["monitor", "--since-ms", "not-an-int"])

    assert exc_info.value.code == 2
    assert "invalid int value" in capsys.readouterr().err


def test_live_incident_bundle_cli_rejects_conflicting_recent_window(capsys):
    with pytest.raises(SystemExit) as exc_info:
        live_incident_bundle.main(
            ["monitor", "--since-ms", "1000", "--recent-minutes", "1"]
        )

    assert exc_info.value.code == 2
    assert "mutually exclusive" in capsys.readouterr().err


def test_live_incident_bundle_cli_rejects_non_positive_recent_minutes(capsys):
    with pytest.raises(SystemExit) as exc_info:
        live_incident_bundle.main(["monitor", "--recent-minutes", "0"])

    assert exc_info.value.code == 2
    assert "must be greater than 0" in capsys.readouterr().err


def test_live_incident_bundle_cli_rejects_negative_event_tail_lines(capsys):
    with pytest.raises(SystemExit) as exc_info:
        live_incident_bundle.main(["monitor", "--event-tail-lines", "-1"])

    assert exc_info.value.code == 2
    assert "--event-tail-lines must be >= 0" in capsys.readouterr().err


def test_live_incident_bundle_cli_rejects_negative_max_event_files_per_bot(capsys):
    with pytest.raises(SystemExit) as exc_info:
        live_incident_bundle.main(["monitor", "--max-event-files-per-bot", "-1"])

    assert exc_info.value.code == 2
    assert "--max-event-files-per-bot must be >= 0" in capsys.readouterr().err


def test_live_incident_bundle_cli_rejects_recent_window_after_until(
    capsys, monkeypatch
):
    monkeypatch.setattr(live_incident_bundle.time, "time", lambda: 5.0)

    with pytest.raises(SystemExit) as exc_info:
        live_incident_bundle.main(
            ["monitor", "--recent-minutes", "0.05", "--until-ms", "1500"]
        )

    assert exc_info.value.code == 2
    assert (
        "--since-ms/--recent-minutes must be <= --until-ms" in capsys.readouterr().err
    )


def test_live_incident_bundle_includes_process_status_when_requested(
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
                "      - passivbot live configs/v8.json -u binance_01",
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
                    "123 1 99 S 1.0 5.0 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/v8.json -u binance_01"
                )
            ],
            None,
        ),
    )
    output = tmp_path / "incident.tar.gz"

    report = build_live_incident_bundle(
        tmp_path / "monitor",
        output_path=output,
        logs_root=None,
        supervisor_config=supervisor_config,
        include_event_segments=False,
    )

    assert report["ok"] is True
    assert report["smoke_report"]["processes"] == {
        "enabled": True,
        "ok": True,
        "hard_failures": 0,
        "expected_total": 1,
        "matched_expected": 1,
        "running_live_total": 1,
        "classification_source": "local_process_table_command_match",
        "tmux_pane_ownership": "not_available_from_process_table",
        "scan_error": None,
        "state_counts": {"S": 1},
        "uninterruptible_sleep_count": 0,
        "rss_kb_total": None,
        "rss_kb_max": None,
        "rss_reporting_processes": 0,
        "cpu_total_percent": 1.0,
        "cpu_max_percent": 1.0,
        "cpu_reporting_processes": 1,
        "memory_total_percent": 5.0,
        "memory_max_percent": 5.0,
        "mem_reporting_processes": 1,
        "missing_expected_count": 0,
        "duplicate_configured_command_matches_count": 0,
        "extra_passivbot_live_processes_count": 0,
        "unexpected_running_count": 0,
        "config_checks": {
            "enabled": True,
            "ok": True,
            "checked": 1,
            "skipped": 0,
            "hard_failures": 0,
            "issues_count": 1,
        },
    }
    with tarfile.open(output, "r:gz") as tar:
        smoke_report = _read_tar_json(tar, "smoke_report.json")
        manifest = _read_tar_json(tar, "manifest.json")
    assert manifest["smoke_report"]["processes"] == report["smoke_report"]["processes"]
    assert smoke_report["processes"]["expected_total"] == 1
    assert smoke_report["processes"]["matched_expected"] == 1
    assert smoke_report["processes"]["missing_expected"] == []


def test_live_incident_bundle_can_embed_restart_smoke_plan(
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
                "      - passivbot live configs/v8.json -u binance_01",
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
                    "123 1 99 S 1.0 5.0 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/v8.json -u binance_01"
                )
            ],
            None,
        ),
    )
    output = tmp_path / "incident.tar.gz"

    report = build_live_incident_bundle(
        tmp_path / "monitor",
        output_path=output,
        logs_root=None,
        supervisor_config=supervisor_config,
        include_event_segments=False,
        include_performance_report=True,
        performance_sections=["startup_readiness"],
        include_restart_smoke_plan=True,
        restart_smoke_window_minutes=7,
        smoke_sections=["fill_refresh_health"],
    )

    assert report["ok"] is True
    assert report["restart_smoke_plan"]["enabled"] is True
    assert report["restart_smoke_plan"]["ok"] is True
    assert report["restart_smoke_plan"]["bots"]["count"] == 1
    assert report["restart_smoke_plan"]["filters"] == {
        "smoke_sections": ["fill_refresh_health"],
        "performance_sections": ["startup_readiness"],
    }
    assert report["restart_smoke_plan"]["smoke_report"]["execute"] is False
    assert (
        "passivbot tool live-smoke-report"
        in report["restart_smoke_plan"]["smoke_report"]["command"]
    )
    assert report["restart_smoke_plan"]["incident_bundle"]["execute"] is False
    assert (
        "passivbot tool live-incident-bundle"
        in report["restart_smoke_plan"]["incident_bundle"]["command"]
    )
    assert (
        report["restart_smoke_plan"]["process_signal_safety"][
            "forbid_broad_process_pattern_signals"
        ]
        is True
    )
    assert report["restart_smoke_plan"]["execution_policy"]["execute_flag"] == (
        "not_implemented"
    )
    assert (
        report["restart_smoke_plan"]["execution_policy"][
            "future_execution_requires_review"
        ]
        is True
    )
    assert report["restart_smoke_plan"]["warnings"]["count"] > 0
    assert report["restart_smoke_plan"]["issues"]["count"] == 0
    assert report["restart_smoke_plan"]["timeout_escalation_ladder"]
    assert (
        report["restart_smoke_plan"]["timeout_escalation_ladder"][0][
            "planned_command_count"
        ]
        >= 0
    )
    assert report["restart_smoke_plan"]["config_preflight"]["command_count"] == 1
    assert "commands" not in report["restart_smoke_plan"]["config_preflight"]

    with tarfile.open(output, "r:gz") as tar:
        names = set(tar.getnames())
        assert "restart_smoke_plan.json" in names
        manifest = _read_tar_json(tar, "manifest.json")
        restart_plan = _read_tar_json(tar, "restart_smoke_plan.json")

    assert manifest["filters"]["include_restart_smoke_plan"] is True
    assert manifest["filters"]["restart_smoke_window_minutes"] == 7
    assert manifest["filters"]["smoke_sections"] == ["fill_refresh_health"]
    assert manifest["filters"]["performance_sections"] == ["startup_readiness"]
    assert manifest["restart_smoke_plan"]["bots"]["count"] == 1
    assert manifest["restart_smoke_plan"]["filters"] == {
        "smoke_sections": ["fill_refresh_health"],
        "performance_sections": ["startup_readiness"],
    }
    assert manifest["restart_smoke_plan"]["smoke_report"]["execute"] is False
    assert (
        "passivbot tool live-smoke-report"
        in manifest["restart_smoke_plan"]["smoke_report"]["command"]
    )
    assert manifest["restart_smoke_plan"]["incident_bundle"]["execute"] is False
    assert (
        "passivbot tool live-incident-bundle"
        in manifest["restart_smoke_plan"]["incident_bundle"]["command"]
    )
    assert (
        manifest["restart_smoke_plan"]["process_signal_safety"][
            "forbid_broad_process_pattern_signals"
        ]
        is True
    )
    assert manifest["restart_smoke_plan"]["execution_policy"]["execute_flag"] == (
        "not_implemented"
    )
    assert (
        manifest["restart_smoke_plan"]["execution_policy"][
            "future_execution_requires_review"
        ]
        is True
    )
    assert manifest["restart_smoke_plan"]["warnings"]["count"] > 0
    assert manifest["restart_smoke_plan"]["issues"]["count"] == 0
    assert manifest["restart_smoke_plan"]["timeout_escalation_ladder"]
    assert (
        manifest["restart_smoke_plan"]["timeout_escalation_ladder"][0][
            "planned_command_count"
        ]
        >= 0
    )
    assert "commands" not in manifest["restart_smoke_plan"]["config_preflight"]
    assert restart_plan["metadata"] == {
        "dry_run": True,
        "execute": False,
        "execution_available": False,
        "plan_only": True,
    }
    assert restart_plan["inputs"]["smoke_window_minutes"] == 7
    assert restart_plan["inputs"]["smoke_event_tail_lines"] == 2000
    assert restart_plan["inputs"]["smoke_max_event_files_per_bot"] == 2
    assert restart_plan["inputs"]["smoke_log_tail_lines"] == 1200
    assert restart_plan["inputs"]["smoke_max_log_matches"] == 20
    assert restart_plan["inputs"]["performance_sections"] == ["startup_readiness"]
    assert "--event-tail-lines 2000" in restart_plan["smoke_report"]["command"]
    assert "--max-event-files-per-bot 2" in restart_plan["smoke_report"]["command"]
    assert "--section fill_refresh_health" in restart_plan["smoke_report"]["command"]
    assert (
        "--smoke-section fill_refresh_health"
        in restart_plan["incident_bundle"]["command"]
    )
    assert (
        "--performance-section startup_readiness"
        in restart_plan["incident_bundle"]["command"]
    )


def test_live_incident_bundle_cli_can_embed_restart_smoke_plan(
    tmp_path,
    capsys,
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
                "      - passivbot live configs/v8.json -u binance_01",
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
                    "123 1 99 S 1.0 5.0 "
                    "/root/passivbot/venv/bin/passivbot live "
                    "configs/v8.json -u binance_01"
                )
            ],
            None,
        ),
    )
    output = tmp_path / "incident.tar.gz"

    rc = live_incident_bundle.main(
        [
            str(tmp_path / "monitor"),
            "--output",
            str(output),
            "--logs-root",
            "",
            "--supervisor-config",
            str(supervisor_config),
            "--restart-smoke-plan",
            "--performance-report",
            "--performance-section",
            "startup_readiness",
            "--restart-smoke-window-minutes",
            "9",
            "--no-event-segments",
            "--compact",
        ]
    )

    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["restart_smoke_plan"]["enabled"] is True
    assert report["restart_smoke_plan"]["bots"]["count"] == 1
    assert report["restart_smoke_plan"]["filters"] == {
        "smoke_sections": [],
        "performance_sections": ["startup_readiness"],
    }
    assert report["restart_smoke_plan"]["smoke_report"]["execute"] is False
    assert (
        "passivbot tool live-smoke-report"
        in report["restart_smoke_plan"]["smoke_report"]["command"]
    )
    assert report["restart_smoke_plan"]["incident_bundle"]["execute"] is False
    assert (
        "passivbot tool live-incident-bundle"
        in report["restart_smoke_plan"]["incident_bundle"]["command"]
    )
    assert (
        report["restart_smoke_plan"]["process_signal_safety"][
            "forbid_broad_process_pattern_signals"
        ]
        is True
    )
    assert report["restart_smoke_plan"]["execution_policy"]["execute_flag"] == (
        "not_implemented"
    )
    assert (
        report["restart_smoke_plan"]["execution_policy"][
            "future_execution_requires_review"
        ]
        is True
    )
    assert report["restart_smoke_plan"]["warnings"]["count"] > 0
    assert report["restart_smoke_plan"]["issues"]["count"] == 0
    assert report["restart_smoke_plan"]["timeout_escalation_ladder"]
    assert (
        report["restart_smoke_plan"]["timeout_escalation_ladder"][0][
            "planned_command_count"
        ]
        >= 0
    )
    with tarfile.open(output, "r:gz") as tar:
        restart_plan = _read_tar_json(tar, "restart_smoke_plan.json")
    assert restart_plan["inputs"]["smoke_window_minutes"] == 9
    assert restart_plan["inputs"]["performance_sections"] == ["startup_readiness"]
    assert (
        "--performance-section startup_readiness"
        in restart_plan["incident_bundle"]["command"]
    )


def test_live_incident_bundle_cli_requires_supervisor_for_restart_plan(capsys):
    with pytest.raises(SystemExit):
        live_incident_bundle.main(["monitor", "--restart-smoke-plan"])

    assert (
        "--restart-smoke-plan requires --supervisor-config" in capsys.readouterr().err
    )


def test_live_incident_bundle_infers_git_metadata_from_monitor_root(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "remote",
            "add",
            "origin",
            "https://token:secret@example.com/org/repo.git",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    events_dir = repo / "monitor" / "binance" / "binance_01" / "events"
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=1,
                ts=1000,
                ids={"cycle_id": "cy_1"},
            ),
        ],
    )
    untracked_config = repo / "configs" / "secret_local_config.json"
    untracked_config.parent.mkdir()
    untracked_config.write_text('{"api_key": "do-not-list"}\n', encoding="utf-8")
    output = tmp_path / "incident.tar.gz"

    report = build_live_incident_bundle(
        repo / "monitor",
        output_path=output,
        logs_root="",
        include_processes=False,
        include_event_segments=False,
    )

    assert report["ok"] is True
    with tarfile.open(output, "r:gz") as tar:
        manifest = _read_tar_json(tar, "manifest.json")

    assert manifest["git"]["cwd"] == str(repo)
    assert (
        manifest["git"]["remote_url"] == "https://[redacted]@example.com/org/repo.git"
    )
    assert manifest["git"]["status_short"] is not None
    assert "secret_local_config.json" not in manifest["git"]["status_short"]


def test_live_incident_bundle_redacts_git_remote_url_userinfo():
    assert (
        _redact_url_userinfo("https://token:secret@example.com/org/repo.git")
        == "https://[redacted]@example.com/org/repo.git"
    )
    assert (
        _redact_url_userinfo("git@github.com:enarjord/passivbot.git")
        == "git@github.com:enarjord/passivbot.git"
    )


@pytest.mark.parametrize(
    ("max_problem_events", "expected_retained", "expected_truncated"),
    [(1, 1, 1), (0, 0, 2)],
)
def test_live_incident_bundle_retains_bounded_hard_problem_evidence(
    tmp_path,
    max_problem_events,
    expected_retained,
    expected_truncated,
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
            _monitor_row(
                event_type="ema.unavailable",
                seq=3,
                ts=3000,
                status="degraded",
                level="warning",
                reason_code="required_ema_unavailable",
            ),
        ],
    )
    output = tmp_path / f"incident-{max_problem_events}.tar.gz"

    report = build_live_incident_bundle(
        tmp_path / "monitor",
        output_path=output,
        logs_root="",
        include_processes=False,
        include_event_segments=False,
        max_problem_events=max_problem_events,
    )

    hard_problem_events = report["smoke_report"]["hard_problem_events"]
    assert hard_problem_events["count"] == 2
    assert hard_problem_events["retained"] == expected_retained
    assert hard_problem_events["truncated"] == expected_truncated
    assert [event["seq"] for event in hard_problem_events["sample"]] == (
        [2] if max_problem_events else []
    )
    with tarfile.open(output, "r:gz") as tar:
        manifest = _read_tar_json(tar, "manifest.json")
    assert manifest["smoke_report"]["hard_problem_events"] == hard_problem_events


def test_live_incident_bundle_preserves_matched_evidence_across_gzip_handoff(
    tmp_path, monkeypatch
):
    import gzip as gzip_module
    from live import event_file_rows as event_file_rows_module

    events_dir = tmp_path / "monitor" / "binance" / "binance_01" / "events"
    rotated_plain = events_dir / "2026-06-25T00-00-01.ndjson"
    rotated_gz = events_dir / "2026-06-25T00-00-01.ndjson.gz"
    _write_ndjson(
        rotated_plain,
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=1,
                ts=1000,
                status="failed",
                level="warning",
                reason_code="request_timeout",
                exchange="binance",
                user="binance_01",
                data={"marker": "handoff"},
            )
        ],
    )
    _write_ndjson(
        events_dir / "current.ndjson",
        [
            _monitor_row(
                event_type="cycle.completed",
                seq=2,
                ts=2000,
                exchange="binance",
                user="binance_01",
            )
        ],
    )

    # 1) Gate gzip handoff between discovery and open in event_query: event_query must
    #    report the opened .gz path and build_live_incident_bundle must include it.
    original_open_text = event_file_rows_module._open_text
    handed_off = {"done": False}

    def handoff_open_text(path: Path):
        if path == rotated_plain and not handed_off["done"]:
            handed_off["done"] = True
            raw = rotated_plain.read_bytes()
            with gzip_module.open(rotated_gz, "wb") as gz_out:
                gz_out.write(raw)
            rotated_plain.unlink()
        return original_open_text(path)

    monkeypatch.setattr(event_file_rows_module, "_open_text", handoff_open_text)
    output = tmp_path / "incident-handoff.tar.gz"
    report = build_live_incident_bundle(
        tmp_path / "monitor",
        output_path=output,
        logs_root="",
        event_type=["remote_call.failed"],
        include_rotated=True,
        include_processes=False,
        include_event_segments=True,
    )
    assert handed_off["done"] is True
    assert report["ok"] is True
    assert report["event_report"]["query_matched_events"] == 1
    assert report["event_segments"]["included"] == 1
    with tarfile.open(output, "r:gz") as tar:
        event_report = _read_tar_json(tar, "event_report.json")
        segments_manifest = _read_tar_json(tar, "event_segments_manifest.json")
    assert event_report["query"]["events"][0]["path"] == str(rotated_gz)
    assert len(segments_manifest["files"]) == 1
    assert segments_manifest["files"][0]["path"] == str(rotated_gz)
    assert segments_manifest["files"][0]["included"] is True
    assert segments_manifest["total_included_bytes"] == rotated_gz.stat().st_size

    # 2) Direct _copy_event_segments with a handoff between stat() and read_bytes() plus
    #    duplicate plain+.gz matched entries: deduplicates logical segment and charges .gz bytes.
    plain2 = events_dir / "2026-06-25T00-00-02.ndjson"
    gz2 = events_dir / "2026-06-25T00-00-02.ndjson.gz"
    _write_ndjson(
        plain2,
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=3,
                ts=3000,
                status="failed",
                level="warning",
                exchange="binance",
                user="binance_01",
                data={"blob": "Z" * 1200},
            )
        ],
    )
    original_read_bytes = Path.read_bytes
    handoff2 = {"done": False}

    def handoff_on_read_bytes(self_path: Path):
        if self_path == plain2 and not handoff2["done"]:
            handoff2["done"] = True
            raw = original_read_bytes(plain2)
            with gzip_module.open(gz2, "wb") as gz_out:
                gz_out.write(raw)
            plain2.unlink()
        return original_read_bytes(self_path)

    monkeypatch.setattr(Path, "read_bytes", handoff_on_read_bytes)
    bundle_root2 = tmp_path / "bundle2"
    manifest2 = _copy_event_segments(
        monitor_root=tmp_path / "monitor",
        bundle_root=bundle_root2,
        event_report={
            "query": {
                "events": [
                    {"path": str(plain2)},
                    {"path": str(rotated_plain)},
                    {"path": str(rotated_gz)},
                ]
            }
        },
        window_report={},
        problem_report={},
        include_rotated=True,
        include_segments=True,
        max_total_bytes=1_000_000,
    )
    assert handoff2["done"] is True
    assert len(manifest2["files"]) == 2
    assert all(item["included"] is True for item in manifest2["files"])
    assert {item["path"] for item in manifest2["files"]} == {str(rotated_gz), str(gz2)}
    expected_bytes = rotated_gz.stat().st_size + gz2.stat().st_size
    assert manifest2["total_included_bytes"] == expected_bytes

    # 3) Budget fits .gz sibling but NOT plain segment during post-rename/pre-unlink handoff:
    #    _copy_event_segments must prefer the .gz sibling instead of rejecting as max_total_bytes.
    plain3 = events_dir / "2026-06-25T00-00-03.ndjson"
    gz3 = events_dir / "2026-06-25T00-00-03.ndjson.gz"
    _write_ndjson(
        plain3,
        [
            _monitor_row(
                event_type="remote_call.failed",
                seq=4,
                ts=4000,
                status="failed",
                level="warning",
                exchange="binance",
                user="binance_01",
                data={"blob": "Q" * 4000},
            )
        ],
    )
    with gzip_module.open(gz3, "wb") as gz_out:
        gz_out.write(original_read_bytes(plain3))
    plain3_size = plain3.stat().st_size
    gz3_size = gz3.stat().st_size
    assert gz3_size < plain3_size

    bundle_root3 = tmp_path / "bundle3"
    manifest3 = _copy_event_segments(
        monitor_root=tmp_path / "monitor",
        bundle_root=bundle_root3,
        event_report={"query": {"events": [{"path": str(plain3)}]}},
        window_report={},
        problem_report={},
        include_rotated=True,
        include_segments=True,
        max_total_bytes=gz3_size + 50,
    )
    assert len(manifest3["files"]) == 1
    assert manifest3["files"][0]["path"] == str(gz3)
    assert manifest3["files"][0]["included"] is True
    assert manifest3["total_included_bytes"] == gz3_size
