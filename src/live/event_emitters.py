from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Set as AbstractSet
from dataclasses import dataclass
from time import monotonic
from typing import Any

from live.event_bus import (
    EventTags,
    EventTypes,
    FILLS_REFRESH_SLOW_WARNING_MS,
    LiveEvent,
    ReasonCodes,
    authoritative_reason_code,
    emit_event,
    live_event_debug_profile_enabled,
    startup_phase_readiness_contract,
    utc_ms,
    format_console_event,
)
from live.balance_composition import (
    balance_composition_signature,
    balance_delta_is_material,
    balance_observation_changed,
    public_balance_composition,
)
from live.diagnostic_safety import (
    bounded_exception_type as _bounded_exception_type,
    bounded_exchange_error_context as _bounded_exchange_error_context,
    bounded_exchange_error_context_from_mapping,
)
from candlestick_manager import sanitize_remote_fetch_diagnostic

_bounded_exchange_error_context_from_mapping = (
    bounded_exchange_error_context_from_mapping
)


def current_live_event_cycle_id(bot: Any) -> str | None:
    return getattr(bot, "_live_event_current_cycle_id", None)


def _freshness_epoch(bot: Any) -> int:
    """Return the ledger epoch for diagnostics without creating trading state."""
    return int(getattr(getattr(bot, "freshness_ledger", None), "epoch", 0) or 0)


def set_live_event_context_ids(bot: Any, **kwargs: str | None) -> None:
    pipeline = getattr(bot, "_live_event_pipeline", None)
    if pipeline is None or not callable(getattr(pipeline, "with_context_ids", None)):
        return
    try:
        pipeline.with_context_ids(**kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed updating live event context: %s",
            _bounded_exception_type(exc),
        )


def next_live_event_remote_call_id(bot: Any, prefix: str = "rc") -> str:
    bot._live_event_remote_call_seq = (
        int(getattr(bot, "_live_event_remote_call_seq", 0) or 0) + 1
    )
    return f"{prefix}_{int(bot._live_event_remote_call_seq)}"


_REMOTE_CALL_DEFAULT_MAP_MAX = 2048
_REMOTE_CALL_PER_KEY_MAX = 8
_REMOTE_CALL_NONTERMINAL_STAGES = {"progress"}
_SENSITIVE_VALUE_RE = re.compile(
    r"(?i)\b(api[-_]?key|apikey|secret|token|signature|password|passphrase|authorization|auth|cookie)"
    r"(\s*(?:[:=]|\s)\s*)([^\s,;&]+)"
)
_AUTH_HEADER_RE = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+")
_EXCHANGE_CONFIG_EVENT_SYMBOL_RE = re.compile(r"[A-Za-z0-9_./:-]{1,160}")
_EXCHANGE_CONFIG_EVENT_RESPONSE_CODE_RE = re.compile(r"-?[0-9]{1,12}")
_EXCHANGE_CONFIG_EVENT_ERROR_TYPE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")
_EXCHANGE_CONFIG_EVENT_OUTCOMES = {"confirmed", "unchanged", "portfolio_margin_noop", "failed"}
_LIVE_EVENT_LEVELS = {"debug", "info", "warning", "error"}
_MEMORY_SNAPSHOT_MAX_BYTES = (1 << 63) - 1
_MEMORY_SNAPSHOT_MAX_COUNT = 1_000_000_000
_MEMORY_SNAPSHOT_MAX_DELTA_PCT = 1_000_000.0
_MEMORY_SNAPSHOT_SYMBOL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,95}")
_MEMORY_SNAPSHOT_TIMEFRAME_RE = re.compile(r"[1-9][0-9]{0,5}[smhdwM]")
_MEMORY_SNAPSHOT_TASK_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,95}")
_MEMORY_SNAPSHOT_SENSITIVE_TASK_RE = re.compile(
    r"(?i)(?:api(?:_?key)?|secret|token|password|authorization|cookie)"
)
_EXECUTION_LOOP_ERROR_STATUS_RE = re.compile(r"[0-9]{1,3}")
_EXECUTION_LOOP_ERROR_CODE_RE = re.compile(r"-?[A-Za-z0-9][A-Za-z0-9_-]{0,47}")
_EXECUTION_LOOP_ERROR_ENDPOINT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,47}")
_EXCHANGE_TIME_SYNC_SOURCE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")
_EXCHANGE_TIME_SYNC_CLIENT_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]{0,15}:[A-Za-z0-9?.+\-]+->[A-Za-z0-9?.+\-]+"
    r"|[A-Za-z_][A-Za-z0-9_]{0,15}:[A-Za-z_][A-Za-z0-9_]{0,63}"
)
_EXCHANGE_TIME_SYNC_ERROR_TYPE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")
_EXCHANGE_TIME_SYNC_CLIENT_SAMPLE_LIMIT = 8
_CYCLE_DEGRADED_CODE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{0,95}")
_CYCLE_DEGRADED_CONTEXT_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_ .:-]{0,127}")
_CYCLE_DEGRADED_SYMBOL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}")
_MARKET_SNAPSHOT_DIAGNOSTIC_CONTEXT_RE = re.compile(
    r"[A-Za-z0-9_][A-Za-z0-9_ .:-]{0,95}"
)
_CYCLE_DEGRADED_READINESS_LIST_KEYS = (
    "missing",
    "changed",
    "required",
)
_CYCLE_DEGRADED_INVALID_CODE_KEYS = (
    "reason",
    "mismatch_type",
    "error_type",
)
_CYCLE_DEGRADED_INVALID_SYMBOL_KEYS = ("symbol",)
_CYCLE_DEGRADED_INVALID_SYMBOL_LIST_KEYS = (
    "symbols",
    "expected_symbols",
    "stamped_symbols",
    "missing_symbols",
    "extra_symbols",
    "changed_symbols",
)

_CYCLE_DEGRADED_INVALID_INT_KEYS = (
    "latest_expected_ts",
    "last_cached_ts",
    "missing_candles",
    "tail_gap_candles",
    "tail_gap_age_ms",
    "max_tail_gap_ms",
    "expected_count",
    "stamped_count",
    "missing_count",
    "extra_count",
    "changed_count",
    "age_ms",
    "max_age_ms",
)


def _sanitize_remote_text(value: Any, *, max_len: int = 500) -> str:
    text = str(value)
    text = _SENSITIVE_VALUE_RE.sub(r"\1\2[redacted]", text)
    text = _AUTH_HEADER_RE.sub(r"\1 [redacted]", text)
    if len(text) > max_len:
        text = f"{text[:max_len]}...<truncated>"
    return text


def _cycle_degraded_bounded_text(value: Any, pattern: re.Pattern[str]) -> str | None:
    if value is None:
        return None
    try:
        text = str(value).strip()
    except Exception:
        return None
    if "://" in text or not pattern.fullmatch(text):
        return None
    return text


def _cycle_degraded_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed >= 0 else None


def _cycle_degraded_non_negative_number(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return int(parsed) if parsed.is_integer() else parsed


def _cycle_degraded_bounded_list(
    value: Any,
    pattern: re.Pattern[str],
    *,
    limit: int = 16,
) -> list[str]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        return []
    out = []
    for item in value:
        text = _cycle_degraded_bounded_text(item, pattern)
        if text is not None:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def _cycle_degraded_int_map(value: Any, *, limit: int = 32) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    out = {}
    for raw_key, raw_value in value.items():
        key = _cycle_degraded_bounded_text(raw_key, _CYCLE_DEGRADED_CODE_RE)
        parsed = _cycle_degraded_non_negative_int(raw_value)
        if key is not None and parsed is not None:
            out[key] = parsed
        if len(out) >= limit:
            break
    return out


def _sanitize_cycle_degraded_invalid_item(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, Any] = {}
    for key in _CYCLE_DEGRADED_INVALID_CODE_KEYS:
        text = _cycle_degraded_bounded_text(value.get(key), _CYCLE_DEGRADED_CODE_RE)
        if text is not None:
            out[key] = text
    for key in _CYCLE_DEGRADED_INVALID_SYMBOL_KEYS:
        text = _cycle_degraded_bounded_text(value.get(key), _CYCLE_DEGRADED_SYMBOL_RE)
        if text is not None:
            out[key] = text
    for key in _CYCLE_DEGRADED_INVALID_SYMBOL_LIST_KEYS:
        if key in value:
            out[key] = _cycle_degraded_bounded_list(
                value.get(key), _CYCLE_DEGRADED_SYMBOL_RE, limit=12
            )
    for key in _CYCLE_DEGRADED_INVALID_INT_KEYS:
        parsed = _cycle_degraded_non_negative_int(value.get(key))
        if parsed is not None:
            out[key] = parsed
    return out


def _sanitize_cycle_degraded_invalid(value: Any) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for raw_surface, raw_items in value.items():
        surface = _cycle_degraded_bounded_text(raw_surface, _CYCLE_DEGRADED_CODE_RE)
        if surface is None or not isinstance(raw_items, list):
            continue
        items = []
        for raw_item in raw_items[:12]:
            item = _sanitize_cycle_degraded_invalid_item(raw_item)
            if item:
                items.append(item)
        if items:
            out[surface] = items
        if len(out) >= 16:
            break
    return out


def _sanitize_cycle_degraded_readiness(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, Any] = {}
    for key in _CYCLE_DEGRADED_READINESS_LIST_KEYS:
        if key in value:
            out[key] = _cycle_degraded_bounded_list(
                value.get(key), _CYCLE_DEGRADED_CODE_RE
            )
    epoch = _cycle_degraded_non_negative_int(value.get("epoch"))
    if epoch is not None:
        out["epoch"] = epoch
    if "min_epochs" in value:
        out["min_epochs"] = _cycle_degraded_int_map(value.get("min_epochs"))
    context = _cycle_degraded_bounded_text(
        value.get("context"), _CYCLE_DEGRADED_CONTEXT_RE
    )
    if context is not None:
        out["context"] = context
    defer_reason = _cycle_degraded_bounded_text(
        value.get("defer_reason"), _CYCLE_DEGRADED_CODE_RE
    )
    if defer_reason is not None:
        out["defer_reason"] = defer_reason
    if "invalid" in value:
        out["invalid"] = _sanitize_cycle_degraded_invalid(value.get("invalid"))
    return out


def _sanitize_cycle_degraded_payload(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, Any] = {}
    if "timings_ms" in value:
        out["timings_ms"] = _cycle_degraded_int_map(value.get("timings_ms"))
    for key in (
        "retry_count",
        "failed_count",
        "pending_pnl_count",
        "degraded_pnl_count",
    ):
        parsed = _cycle_degraded_non_negative_int(value.get(key))
        if parsed is not None:
            out[key] = parsed
    retry_delay_seconds = _cycle_degraded_non_negative_number(
        value.get("retry_delay_seconds")
    )
    if retry_delay_seconds is not None:
        out["retry_delay_seconds"] = retry_delay_seconds
    for key, pattern in (
        ("last_block_reason", _CYCLE_DEGRADED_CODE_RE),
        ("error_type", _EXCHANGE_TIME_SYNC_ERROR_TYPE_RE),
    ):
        text = _cycle_degraded_bounded_text(value.get(key), pattern)
        if text is not None:
            out[key] = text
    for key in ("barrier", "details"):
        if key in value:
            out[key] = _sanitize_cycle_degraded_readiness(value.get(key))
    return out


def _bounded_exchange_config_event_field(
    value: Any,
    pattern: re.Pattern[str],
) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if pattern.fullmatch(text) else None


def _bounded_execution_loop_error_field(
    value: Any, pattern: re.Pattern[str], *, fallback: str = "-"
) -> str:
    if value is None:
        return fallback
    try:
        text = str(value).strip()
    except Exception:
        return fallback
    return text if pattern.fullmatch(text) else fallback


def _bounded_exchange_time_sync_field(
    value: Any, pattern: re.Pattern[str], *, fallback: str = "unknown"
) -> str:
    try:
        text = str(value)
    except Exception:
        return fallback
    return text if pattern.fullmatch(text) else fallback


def _remote_fetch_payload_key(payload: dict[str, Any]) -> tuple[Any, ...]:
    return (
        payload.get("kind"),
        payload.get("symbol"),
        payload.get("tf") or payload.get("timeframe"),
        payload.get("since_ts"),
        payload.get("url_hash") or payload.get("url"),
    )


def _mapping_key_sample(value: Any, *, limit: int = 32) -> list[str]:
    if not isinstance(value, dict):
        return []
    return sorted(str(key) for key in value)[:limit]


def _candle_debug_payload(
    data: dict[str, Any],
    *,
    context: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
    timeframe_ms: int | None = None,
    limit: int = 32,
) -> dict[str, Any]:
    debug: dict[str, Any] = {"data_keys": _mapping_key_sample(data, limit=limit)}
    if isinstance(context, dict):
        debug["context_keys"] = _mapping_key_sample(context, limit=limit)
    if isinstance(report, dict):
        debug["report_keys"] = _mapping_key_sample(report, limit=limit)
    if timeframe_ms is not None:
        debug["timeframe_ms"] = int(max(1, int(timeframe_ms)))
    for key in (
        "context",
        "timeframe",
        "coverage_ok",
        "missing_span_count",
        "missing_candles",
        "loaded_rows",
        "tail_gap_age_ms",
        "tail_gap_candles",
        "max_tail_gap_ms",
    ):
        if key in data:
            debug[key] = data.get(key)
    start_ts = _safe_int(data.get("start_ts"))
    end_ts = _safe_int(data.get("end_ts"))
    if start_ts is not None and end_ts is not None:
        debug["window_ms"] = int(max(0, int(end_ts) - int(start_ts)))
    if isinstance(report, dict):
        raw_spans = report.get("missing_spans") or []
        try:
            debug["raw_missing_span_count"] = _safe_int(
                report.get("raw_missing_span_count", len(raw_spans))
            )
        except TypeError:
            debug["raw_missing_span_count"] = 0
    return debug


def _remote_call_debug_payload(
    data: dict[str, Any],
    *,
    matched_start: bool | None = None,
    limit: int = 32,
) -> dict[str, Any]:
    debug: dict[str, Any] = {
        "data_keys": _mapping_key_sample(data, limit=limit),
    }
    if isinstance(data.get("param_keys"), list):
        debug["param_keys"] = [str(key) for key in data["param_keys"][:limit]]
    elif isinstance(data.get("params"), dict):
        debug["param_keys"] = _mapping_key_sample(data.get("params"), limit=limit)
    if matched_start is not None:
        debug["matched_start"] = bool(matched_start)
    for key in (
        "kind",
        "surface",
        "stage",
        "tf",
        "timeframe",
        "since_ts",
        "end_ts",
        "limit",
        "rows",
        "first_ts",
        "last_ts",
        "elapsed_ms",
        "state_epoch",
        "url_hash",
        "error_type",
        "budget_expired",
    ):
        if key in data:
            debug[key] = data.get(key)
    if isinstance(data.get("pending_confirmations"), list):
        debug["pending_confirmation_count"] = len(data["pending_confirmations"])
    return debug


def _bounded_str_values(value: Any, *, limit: int = 32) -> list[str]:
    try:
        values = sorted(str(item) for item in value)
    except TypeError:
        return [str(value)]
    return values[:limit]


def _execution_wave_counts(wave: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for key in (
        "planned_cancel",
        "planned_create",
        "cancel_posted",
        "create_posted",
        "skipped_cancel",
        "deferred_create",
        "skipped_create",
    ):
        if key in wave:
            try:
                count = int(wave.get(key) or 0)
            except (TypeError, ValueError):
                continue
            if count:
                counts[key] = count
    return counts


def _execution_debug_payload(
    data: dict[str, Any],
    *,
    event_type: str,
    action: str | None = None,
    order: dict | None = None,
    result: dict | BaseException | None = None,
    extra: dict | None = None,
    wave: dict | None = None,
    surfaces: Any = None,
    confirmations: dict | None = None,
    fresh_surfaces: Any = None,
    limit: int = 32,
) -> dict[str, Any]:
    debug: dict[str, Any] = {
        "event_type": str(event_type),
        "data_keys": _mapping_key_sample(data, limit=limit),
    }
    if action is not None:
        debug["action"] = str(action)
    if isinstance(order, dict):
        debug["order_keys"] = _mapping_key_sample(order, limit=limit)
        debug["has_client_order_id"] = bool(
            order.get("custom_id") or order.get("clientOrderId")
        )
        debug["has_exchange_order_id"] = bool(order.get("id") or order.get("order_id"))
    if isinstance(result, dict):
        debug["result_keys"] = _mapping_key_sample(result, limit=limit)
        debug["has_result_order_id"] = bool(result.get("id") or result.get("order_id"))
        debug["has_result_client_order_id"] = bool(
            result.get("custom_id") or result.get("clientOrderId")
        )
        if result.get("status") is not None:
            debug["result_status"] = str(result.get("status"))
    elif isinstance(result, BaseException):
        debug["result_error_type"] = _bounded_exception_type(result)
    if isinstance(extra, dict):
        debug["extra_keys"] = _mapping_key_sample(extra, limit=limit)
    if isinstance(wave, dict):
        debug["wave_keys"] = _mapping_key_sample(wave, limit=limit)
        counts = _execution_wave_counts(wave)
        if counts:
            debug["wave_counts"] = counts
    if surfaces is not None:
        debug["surfaces"] = _bounded_str_values(surfaces, limit=limit)
    if isinstance(confirmations, dict):
        debug["confirmation_surfaces"] = _mapping_key_sample(confirmations, limit=limit)
        debug["confirmation_count"] = len(confirmations)
    if fresh_surfaces is not None:
        debug["fresh_surfaces"] = _bounded_str_values(fresh_surfaces, limit=limit)
    return {key: value for key, value in debug.items() if value not in (None, [], {})}


def _add_execution_debug_profile(
    bot: Any,
    data: dict[str, Any],
    *,
    event_type: str,
    action: str | None = None,
    order: dict | None = None,
    result: dict | BaseException | None = None,
    extra: dict | None = None,
    wave: dict | None = None,
    surfaces: Any = None,
    confirmations: dict | None = None,
    fresh_surfaces: Any = None,
) -> None:
    if not live_event_debug_profile_enabled(bot, "execution"):
        return
    try:
        data["debug_profile"] = "execution"
        data["debug"] = _execution_debug_payload(
            data,
            event_type=event_type,
            action=action,
            order=order,
            result=result,
            extra=extra,
            wave=wave,
            surfaces=surfaces,
            confirmations=confirmations,
            fresh_surfaces=fresh_surfaces,
        )
    except Exception as exc:
        data.pop("debug_profile", None)
        data.pop("debug", None)
        logging.debug(
            "[event] failed to build execution debug payload type=%s: %s",
            event_type,
            _bounded_exception_type(exc),
        )


def _remote_call_map_max(bot: Any) -> int:
    try:
        raw = getattr(bot, "_live_event_remote_call_map_max", None)
        if raw is None:
            return _REMOTE_CALL_DEFAULT_MAP_MAX
        return max(1, int(raw))
    except Exception:
        return _REMOTE_CALL_DEFAULT_MAP_MAX


def _remote_call_map_add(
    bot: Any,
    call_map: dict[Any, Any],
    key: tuple[Any, ...],
    value: tuple[str, str | None],
) -> None:
    existing = call_map.get(key)
    if existing is None:
        entries: list[tuple[str, str | None]] = []
    elif isinstance(existing, list):
        entries = list(existing)
    else:
        entries = [existing]
    entries.append(value)
    call_map[key] = entries[-_REMOTE_CALL_PER_KEY_MAX:]
    while len(call_map) > _remote_call_map_max(bot):
        oldest_key = next(iter(call_map))
        call_map.pop(oldest_key, None)


def _remote_call_map_pop(
    call_map: dict[Any, Any],
    key: tuple[Any, ...],
) -> tuple[str | None, str | None, bool]:
    existing = call_map.get(key)
    if existing is None:
        return None, None, False
    if isinstance(existing, list):
        if not existing:
            call_map.pop(key, None)
            return None, None, False
        remote_call_id, remote_call_group_id = existing.pop(0)
        if existing:
            call_map[key] = existing
        else:
            call_map.pop(key, None)
        return remote_call_id, remote_call_group_id, True
    call_map.pop(key, None)
    remote_call_id, remote_call_group_id = existing
    return remote_call_id, remote_call_group_id, True


def emit_candle_remote_fetch_event(bot: Any, payload: dict[str, Any]) -> Any:
    """Translate CandlestickManager remote-fetch callbacks into LiveEvents."""
    if not isinstance(payload, dict):
        return None
    data = sanitize_remote_fetch_diagnostic(payload)
    stage = str(data.get("stage") or "").lower()
    if not stage:
        return None
    if stage in _REMOTE_CALL_NONTERMINAL_STAGES:
        return None
    key = _remote_fetch_payload_key(data)
    call_map = getattr(bot, "_live_event_remote_call_ids", None)
    if not isinstance(call_map, dict):
        call_map = {}
        bot._live_event_remote_call_ids = call_map
    if stage == "start":
        remote_call_id = next_live_event_remote_call_id(bot, "rcc")
        cycle_id = current_live_event_cycle_id(bot)
        remote_call_group_id = f"{cycle_id}:candles" if cycle_id else None
        _remote_call_map_add(bot, call_map, key, (remote_call_id, remote_call_group_id))
        event_type = EventTypes.REMOTE_CALL_STARTED
        status = "started"
        level = "debug"
    else:
        remote_call_id, remote_call_group_id, matched_start = _remote_call_map_pop(
            call_map, key
        )
        cycle_id = current_live_event_cycle_id(bot)
        if stage == "error" and data.get("budget_expired") is not True:
            event_type = EventTypes.REMOTE_CALL_FAILED
            status = "failed"
            level = "warning"
        elif stage in {"throttled", "rate_limited", "budget_expired"} or (
            stage == "error" and data.get("budget_expired") is True
        ):
            event_type = EventTypes.REMOTE_CALL_THROTTLED
            status = "deferred"
            level = "debug"
        else:
            event_type = EventTypes.REMOTE_CALL_SUCCEEDED
            status = "skipped" if stage in {"not_found", "missing"} else "succeeded"
            level = "debug"
    if stage != "start" and not matched_start:
        data["orphan_result"] = True
    if live_event_debug_profile_enabled(bot, "remote_calls"):
        data["debug_profile"] = "remote_calls"
        data["debug"] = _remote_call_debug_payload(
            data,
            matched_start=matched_start if stage != "start" else None,
        )
    return bot._emit_live_event(
        event_type,
        level=level,
        component="candles.remote_fetch",
        tags=(EventTags.REMOTE_CALL, EventTags.CANDLE),
        cycle_id=cycle_id,
        remote_call_id=remote_call_id,
        remote_call_group_id=remote_call_group_id,
        symbol=str(data.get("symbol")) if data.get("symbol") is not None else None,
        status=status,
        reason_code=str(data.get("kind") or ReasonCodes.REMOTE_FETCH),
        data=data,
    )


def _authoritative_result_summary(surface: str, result: Any) -> dict[str, Any]:
    if surface == "balance":
        try:
            raw, _composition, normalized = result
            return {
                "has_raw_payload": raw is not None,
                "balance": round(float(normalized), 12),
            }
        except Exception:
            return {"result_type": type(result).__name__}
    if surface == "positions":
        try:
            _raw, positions = result
            return {"count": len(positions or [])}
        except Exception:
            return {"result_type": type(result).__name__}
    if surface == "open_orders":
        try:
            return {"count": len(result or [])}
        except Exception:
            return {"result_type": type(result).__name__}
    if surface == "fills":
        return {"ok": bool(result)}
    return {"result_type": type(result).__name__}


def _emit_authoritative_remote_call_event_unchecked(
    bot: Any,
    *,
    surface: str,
    stage: str,
    started_ms: int,
    elapsed_ms: int | None = None,
    remote_call_id: str | None = None,
    result: Any = None,
    error: BaseException | None = None,
) -> str | None:
    """Emit remote-call events for staged authoritative account-state fetches."""
    emit = getattr(bot, "_emit_live_event", None)
    if not callable(emit):
        return remote_call_id
    stage = str(stage or "").lower()
    surface = str(surface or "unknown")
    cycle_id = current_live_event_cycle_id(bot)
    authoritative_epoch = _freshness_epoch(bot)
    remote_call_group_id = (
        f"{cycle_id}:authoritative"
        if cycle_id
        else f"auth_{authoritative_epoch}:authoritative"
    )
    if stage == "start":
        remote_call_id = next_live_event_remote_call_id(bot, "rca")
        event_type = EventTypes.REMOTE_CALL_STARTED
        status = "started"
        level = "debug"
    elif error is not None:
        event_type = EventTypes.REMOTE_CALL_FAILED
        status = "failed"
        level = "warning"
    else:
        event_type = EventTypes.REMOTE_CALL_SUCCEEDED
        status = "succeeded"
        level = "debug"
    data: dict[str, Any] = {
        "kind": "authoritative_state_fetch",
        "surface": surface,
        "stage": stage,
        "started_ms": int(started_ms),
        "state_epoch": authoritative_epoch,
        "pending_confirmations": sorted(
            str(item)
            for item in (getattr(bot, "_authoritative_pending_confirmations", {}) or {})
        ),
    }
    if elapsed_ms is not None:
        data["elapsed_ms"] = int(elapsed_ms)
    if error is not None:
        data["error_type"] = _bounded_exception_type(error)
    elif stage != "start":
        data.update(_authoritative_result_summary(surface, result))
    if live_event_debug_profile_enabled(bot, "remote_calls"):
        data["debug_profile"] = "remote_calls"
        data["debug"] = _remote_call_debug_payload(data)
    emit(
        event_type,
        level=level,
        component="state.authoritative_fetch",
        tags=(EventTags.REMOTE_CALL, EventTags.STATE, EventTags.AUTHORITATIVE, surface),
        cycle_id=cycle_id,
        remote_call_id=remote_call_id,
        remote_call_group_id=remote_call_group_id,
        status=status,
        reason_code=authoritative_reason_code(surface),
        data=data,
    )
    return remote_call_id


def emit_authoritative_remote_call_event(
    bot: Any,
    *,
    surface: str,
    stage: str,
    started_ms: int,
    elapsed_ms: int | None = None,
    remote_call_id: str | None = None,
    result: Any = None,
    error: BaseException | None = None,
) -> str | None:
    """Best-effort authoritative fetch event emission.

    This function is called from account-critical refresh paths. Event
    construction, sanitization, and sink emission must never prevent the
    underlying exchange fetch from running or mask its original exception.
    """
    try:
        return _emit_authoritative_remote_call_event_unchecked(
            bot,
            surface=surface,
            stage=stage,
            started_ms=started_ms,
            elapsed_ms=elapsed_ms,
            remote_call_id=remote_call_id,
            result=result,
            error=error,
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit authoritative remote call event surface=%s stage=%s: %s",
            surface,
            stage,
            _bounded_exception_type(exc),
        )
        return remote_call_id


def _emit_exchange_time_sync_event_unchecked(
    bot: Any,
    *,
    source: str,
    error: BaseException,
    synced_clients: list[str] | tuple[str, ...],
    failed_clients: list[str] | tuple[str, ...],
    hook_available: bool,
) -> None:
    synced = [
        _bounded_exchange_time_sync_field(item, _EXCHANGE_TIME_SYNC_CLIENT_RE)
        for item in list(synced_clients or [])[:_EXCHANGE_TIME_SYNC_CLIENT_SAMPLE_LIMIT]
    ]
    failed = [
        _bounded_exchange_time_sync_field(item, _EXCHANGE_TIME_SYNC_CLIENT_RE)
        for item in list(failed_clients or [])[:_EXCHANGE_TIME_SYNC_CLIENT_SAMPLE_LIMIT]
    ]
    recovered = bool(synced)
    if not hook_available:
        status = "skipped"
        reason_code = ReasonCodes.EXCHANGE_TIME_SYNC_UNAVAILABLE
        level = "warning"
    elif recovered and not failed:
        status = "succeeded"
        reason_code = ReasonCodes.EXCHANGE_TIME_SYNC
        level = "debug"
    else:
        status = "degraded"
        reason_code = ReasonCodes.EXCHANGE_TIME_SYNC
        level = "warning"
    _safe_emit(
        bot,
        EventTypes.EXCHANGE_TIME_SYNC,
        level=level,
        component="exchange.time_sync",
        tags=(EventTags.EXCHANGE, EventTags.TIME_SYNC),
        cycle_id=current_live_event_cycle_id(bot),
        status=status,
        reason_code=reason_code,
        data={
            "source": _bounded_exchange_time_sync_field(
                source, _EXCHANGE_TIME_SYNC_SOURCE_RE
            ),
            "error_type": _bounded_exchange_time_sync_field(
                _bounded_exception_type(error), _EXCHANGE_TIME_SYNC_ERROR_TYPE_RE
            ),
            "hook_available": bool(hook_available),
            "recovered": recovered,
            "synced_clients": synced,
            "failed_clients": failed,
            "synced_count": len(synced_clients or []),
            "failed_count": len(failed_clients or []),
        },
    )


def emit_exchange_time_sync_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    """Best-effort structured visibility for CCXT timestamp/nonce recovery."""
    try:
        _emit_exchange_time_sync_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit exchange time-sync event: %s",
            _bounded_exception_type(exc),
        )


def _emit_websocket_reconnect_event_unchecked(
    bot: Any,
    *,
    reconnect_no: int,
    retry_delay_s: float,
    reason: str,
    warning_visible: bool,
    traceback_emitted: bool,
    exc: BaseException | None = None,
    rate_limited: bool = False,
) -> None:
    reason_value = str(reason or "connection_lost")
    if reason_value not in {"connection_lost", "rate_limited", "time_sync"}:
        reason_value = "other"
    data = {
        "reconnect_no": max(0, int(reconnect_no or 0)),
        "retry_delay_ms": max(0, int(round(float(retry_delay_s or 0.0) * 1000))),
        "reason": reason_value,
        "rate_limited": bool(rate_limited),
        "warning_visible": bool(warning_visible),
        "traceback_emitted": bool(traceback_emitted),
    }
    if exc is not None:
        data["error_type"] = _bounded_exchange_time_sync_field(
            type(exc).__name__, _EXCHANGE_TIME_SYNC_ERROR_TYPE_RE
        )
    _safe_emit(
        bot,
        EventTypes.WEBSOCKET_RECONNECT,
        level="warning" if warning_visible else "debug",
        component="exchange.websocket",
        tags=(EventTags.EXCHANGE, EventTags.WEBSOCKET),
        cycle_id=current_live_event_cycle_id(bot),
        status="degraded",
        reason_code=ReasonCodes.WEBSOCKET_RECONNECT,
        data=data,
    )


def emit_websocket_reconnect_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    """Best-effort bounded visibility for websocket reconnect attempts."""
    try:
        _emit_websocket_reconnect_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit websocket reconnect event: %s",
            _bounded_exception_type(exc),
        )


def _emit_exchange_config_refresh_event_unchecked(
    bot: Any,
    *,
    context: str,
    operation: str,
    status: str,
    started_ms: int | None = None,
    elapsed_ms: int | None = None,
    error: BaseException | None = None,
    symbol: str | None = None,
    outcome: str | None = None,
    response_code: str | int | None = None,
    error_type: str | None = None,
    level: str | None = None,
) -> None:
    status_value = str(status or "unknown")
    failed = status_value == "failed"
    default_level = "warning" if failed else "debug"
    symbol_value = _bounded_exchange_config_event_field(
        symbol, _EXCHANGE_CONFIG_EVENT_SYMBOL_RE
    )
    outcome_value = (
        outcome
        if isinstance(outcome, str) and outcome in _EXCHANGE_CONFIG_EVENT_OUTCOMES
        else None
    )
    data: dict[str, Any] = {
        "context": str(context or "unknown"),
        "operation": str(operation or "unknown"),
        "started_ms": int(started_ms) if started_ms is not None else None,
        "elapsed_ms": int(elapsed_ms) if elapsed_ms is not None else None,
        "outcome": outcome_value,
        "response_code": _bounded_exchange_config_event_field(
            response_code, _EXCHANGE_CONFIG_EVENT_RESPONSE_CODE_RE
        ),
    }
    if error is not None:
        data["error_type"] = _bounded_exception_type(error)
    elif error_type is not None:
        data["error_type"] = _bounded_exchange_config_event_field(
            error_type, _EXCHANGE_CONFIG_EVENT_ERROR_TYPE_RE
        )
    _safe_emit(
        bot,
        EventTypes.EXCHANGE_CONFIG_REFRESH,
        level=level if level in _LIVE_EVENT_LEVELS else default_level,
        component="exchange.config_refresh",
        tags=(EventTags.EXCHANGE,),
        symbol=symbol_value,
        cycle_id=current_live_event_cycle_id(bot),
        status=status_value,
        reason_code=(
            ReasonCodes.EXCHANGE_CONFIG_REFRESH_FAILED
            if failed
            else ReasonCodes.EXCHANGE_CONFIG_REFRESH
        ),
        data={key: value for key, value in data.items() if value is not None},
    )


def emit_exchange_config_refresh_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    """Best-effort structured visibility for periodic exchange config refresh."""
    try:
        _emit_exchange_config_refresh_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit exchange config-refresh event: %s",
            _bounded_exception_type(exc),
        )


def begin_live_event_cycle(bot: Any, *, loop_start_ms: int) -> str:
    bot._live_event_cycle_seq = int(getattr(bot, "_live_event_cycle_seq", 0) or 0) + 1
    cycle_id = f"cy_{int(bot._live_event_cycle_seq)}"
    bot._live_event_current_cycle_id = cycle_id
    bot._emit_live_event(
        EventTypes.CYCLE_STARTED,
        level="debug",
        component="execution_loop",
        tags=(EventTags.CYCLE, EventTags.EXECUTION),
        cycle_id=cycle_id,
        status="started",
        data={
            "loop_start_ms": int(loop_start_ms),
            "authoritative_epoch": _freshness_epoch(bot),
        },
    )
    return cycle_id


def emit_live_cycle_completed(
    bot: Any,
    *,
    cycle_id: str | None,
    loop_start_ms: int,
    timings_ms: dict[str, int],
    execution_owner: str = "ordinary",
    ordinary_pending: bool | None = None,
    ordinary_executed: bool | None = None,
    ordinary_prepare_elapsed_ms: int | None = None,
    ordinary_pending_age_ms: int | None = None,
    ordinary_admission: dict[str, Any] | None = None,
    ordinary_stall: dict[str, Any] | None = None,
) -> None:
    if not cycle_id and ordinary_stall is None:
        return
    now_ms = int(utc_ms())
    bot._console_last_cycle_completed_ms = now_ms
    elapsed_ms = max(0, now_ms - int(loop_start_ms))
    event = bot._emit_live_event(
        EventTypes.CYCLE_COMPLETED,
        level="warning" if ordinary_stall is not None else "debug",
        component="execution_loop",
        tags=(EventTags.CYCLE, EventTags.EXECUTION),
        cycle_id=cycle_id,
        status="succeeded",
        data={
            "elapsed_ms": elapsed_ms,
            "timings_ms": dict(timings_ms or {}),
            "execution_owner": execution_owner,
            **({"ordinary_executed": ordinary_executed} if ordinary_executed is not None else {}),
            **(
                {"ordinary_pending": ordinary_pending}
                if ordinary_pending is not None
                else {}
            ),
            **(
                {"ordinary_prepare_elapsed_ms": ordinary_prepare_elapsed_ms}
                if ordinary_prepare_elapsed_ms is not None
                else {}
            ),
            **(
                {"ordinary_pending_age_ms": ordinary_pending_age_ms}
                if ordinary_pending_age_ms is not None
                else {}
            ),
            **(
                {"ordinary_stalled": bool(getattr(bot, "_console_ordinary_stalled", False))}
                if ordinary_executed is not None or ordinary_stall is not None else {}
            ),
            **({"ordinary_stall": ordinary_stall} if ordinary_stall is not None else {}),
            **(
                {"ordinary_admission": ordinary_admission}
                if ordinary_admission is not None
                else {}
            ),
            "authoritative_epoch": _freshness_epoch(bot),
            "orders_changed": bool(getattr(bot, "execution_scheduled", False)),
        },
    )
    if ordinary_stall is not None:
        pipeline = getattr(bot, "_live_event_pipeline", None)
        delivered = getattr(pipeline, "was_delivered_to_console", None)
        if not (callable(delivered) and delivered(event)):
            diagnostic = LiveEvent(EventTypes.CYCLE_COMPLETED, data={"ordinary_stall": ordinary_stall})
            logging.warning("%s", format_console_event(diagnostic))
    if (
        execution_owner == "ordinary"
        and getattr(bot, "_live_event_current_cycle_id", None) == cycle_id
    ):
        bot._live_event_current_cycle_id = None


def emit_live_cycle_degraded(
    bot: Any,
    *,
    cycle_id: str | None,
    reason_code: str,
    data: dict | None = None,
    level: str = "debug",
    terminal: bool = True,
) -> None:
    if not cycle_id:
        return
    payload = _sanitize_cycle_degraded_payload(dict(data or {}))
    payload["authoritative_epoch"] = _freshness_epoch(bot)
    bot._emit_live_event(
        EventTypes.CYCLE_DEGRADED,
        level=level,
        component="execution_loop",
        tags=(EventTags.CYCLE, EventTags.EXECUTION, EventTags.DEGRADED),
        cycle_id=cycle_id,
        status="degraded",
        reason_code=reason_code,
        data=payload,
    )
    if terminal and getattr(bot, "_live_event_current_cycle_id", None) == cycle_id:
        bot._live_event_current_cycle_id = None


def emit_live_event(
    bot: Any,
    event_type: str,
    *,
    level: str = "info",
    component: str | None = None,
    tags: tuple[str, ...] | list[str] = (),
    cycle_id: str | None = None,
    snapshot_id: str | None = None,
    plan_id: str | None = None,
    action_id: str | None = None,
    order_wave_id: str | None = None,
    remote_call_id: str | None = None,
    remote_call_group_id: str | None = None,
    symbol: str | None = None,
    pside: str | None = None,
    side: str | None = None,
    order_id: str | None = None,
    client_order_id: str | None = None,
    status: str | None = None,
    reason_code: str | None = None,
    message: str | None = None,
    data: dict | None = None,
    raw_ref: str | None = None,
    raw_hash: str | None = None,
    require_enqueue: bool = False,
    defer_sync_sinks_until_enqueued: bool = False,
):
    return emit_event(
        bot,
        LiveEvent(
            event_type,
            level=level,
            source="live",
            component=component,
            tags=tuple(tags or ()),
            exchange=getattr(bot, "exchange", None),
            user=getattr(bot, "user", None),
            bot_id=getattr(bot, "bot_id", None),
            cycle_id=cycle_id,
            snapshot_id=snapshot_id,
            plan_id=plan_id,
            action_id=action_id,
            order_wave_id=order_wave_id,
            remote_call_id=remote_call_id,
            remote_call_group_id=remote_call_group_id,
            symbol=symbol,
            pside=pside,
            side=side,
            order_id=order_id,
            client_order_id=client_order_id,
            status=status,
            reason_code=reason_code,
            message=message,
            data=data or {},
            raw_ref=raw_ref,
            raw_hash=raw_hash,
        ),
        require_enqueue=require_enqueue,
        defer_sync_sinks_until_enqueued=defer_sync_sinks_until_enqueued,
    )


def emit_order_wave_completed_event(
    bot: Any, wave: dict | None, *, elapsed_ms: int, level: str = "info"
) -> None:
    if not wave:
        return
    planned_cancel = int(wave.get("planned_cancel", 0) or 0)
    planned_create = int(wave.get("planned_create", 0) or 0)
    cancel_posted = int(wave.get("cancel_posted", 0) or 0)
    create_posted = int(wave.get("create_posted", 0) or 0)
    skipped_cancel = int(wave.get("skipped_cancel", 0) or 0)
    deferred_create = int(wave.get("deferred_create", 0) or 0)
    skipped_create = int(wave.get("skipped_create", 0) or 0)
    status = "succeeded"
    reason_code = None
    if deferred_create:
        status = "deferred"
        reason_code = "create_deferred"
    elif skipped_cancel or skipped_create:
        status = "skipped"
        reason_code = "order_filtered"
    data = {
        "id": int(wave.get("id", 0) or 0),
        "elapsed_ms": int(elapsed_ms),
        "planned_cancel": planned_cancel,
        "planned_create": planned_create,
        "cancel_selected": int(wave.get("cancel_selected", 0) or 0),
        "cancel_deferrals": dict(wave.get("cancel_deferrals") or {}),
        "cancel_sent": int(wave.get("cancel_sent", 0) or 0),
        "cancel_posted": cancel_posted,
        "create_posted": create_posted,
        "cancel_ms": wave.get("cancel_ms"),
        "create_ms": wave.get("create_ms"),
        "skipped_cancel": skipped_cancel,
        "deferred_create": deferred_create,
        "skipped_create": skipped_create,
        "filter_counts": dict(wave.get("filter_counts") or {}),
        "symbols": list(wave.get("symbols") or []),
        "requested_confirmations": dict(wave.get("requested_confirmations") or {}),
    }
    _add_execution_debug_profile(
        bot,
        data,
        event_type=EventTypes.ORDER_WAVE_COMPLETED,
        wave=wave,
    )
    bot._emit_live_event(
        EventTypes.ORDER_WAVE_COMPLETED,
        level=str(level).lower(),
        component="order_wave",
        tags=(EventTags.ORDER, EventTags.WAVE, EventTags.EXECUTION),
        cycle_id=bot._current_live_event_cycle_id(),
        order_wave_id=str(wave.get("event_id") or f"ow_{wave.get('id', '')}"),
        status=status,
        reason_code=reason_code,
        data=data,
    )


def emit_order_wave_started_event(bot: Any, wave: dict | None) -> None:
    if not wave:
        return
    try:
        data = {
            "id": int(wave.get("id", 0) or 0),
            "planned_cancel": int(wave.get("planned_cancel", 0) or 0),
            "planned_create": int(wave.get("planned_create", 0) or 0),
            "symbols": list(wave.get("symbols") or []),
        }
        _add_execution_debug_profile(
            bot,
            data,
            event_type=EventTypes.ORDER_WAVE_STARTED,
            wave=wave,
        )
        bot._emit_live_event(
            EventTypes.ORDER_WAVE_STARTED,
            level="debug",
            component="order_wave",
            tags=(EventTags.ORDER, EventTags.WAVE, EventTags.EXECUTION),
            cycle_id=bot._current_live_event_cycle_id(),
            order_wave_id=str(wave.get("event_id") or f"ow_{wave.get('id', '')}"),
            status="started",
            data=data,
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit order wave started event: %s",
            _bounded_exception_type(exc),
        )


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _safe_finite_float(value: Any) -> float | None:
    number = _safe_float(value)
    return number if number is not None and math.isfinite(number) else None


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _bounded_memory_snapshot_int(value: Any, *, maximum: int) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0.0:
        return None
    return min(int(number), maximum)


def _bounded_memory_snapshot_delta(value: Any) -> float | None:
    number = _safe_finite_float(value)
    if number is None:
        return None
    return round(
        max(
            -_MEMORY_SNAPSHOT_MAX_DELTA_PCT, min(number, _MEMORY_SNAPSHOT_MAX_DELTA_PCT)
        ),
        6,
    )


def _bounded_memory_snapshot_label(
    value: Any, pattern: re.Pattern[str], *, reject_sensitive: bool = False
) -> str:
    if not isinstance(value, str):
        return "unknown"
    if (
        "://" in value
        or "//" in value
        or not pattern.fullmatch(value)
        or (reject_sensitive and _MEMORY_SNAPSHOT_SENSITIVE_TASK_RE.search(value))
    ):
        return "unknown"
    return value


def _memory_snapshot_cache_samples(
    value: Any, *, timeframe: bool
) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    samples: list[dict[str, Any]] = []
    for raw in value[:3]:
        if not isinstance(raw, (list, tuple)):
            continue
        if (
            timeframe
            and len(raw) == 3
            and isinstance(raw[0], tuple)
            and len(raw[0]) == 2
        ):
            symbol_raw, timeframe_raw = raw[0]
            bytes_raw, candles_raw = raw[1:]
        elif timeframe and len(raw) == 4:
            symbol_raw, timeframe_raw, bytes_raw, candles_raw = raw
        elif not timeframe and len(raw) == 3:
            symbol_raw, bytes_raw, candles_raw = raw
            timeframe_raw = None
        else:
            continue
        symbol = _bounded_memory_snapshot_label(symbol_raw, _MEMORY_SNAPSHOT_SYMBOL_RE)
        sample: dict[str, Any] = {"symbol": symbol}
        if timeframe:
            sample["timeframe"] = _bounded_memory_snapshot_label(
                timeframe_raw, _MEMORY_SNAPSHOT_TIMEFRAME_RE
            )
        bytes_ = _bounded_memory_snapshot_int(
            bytes_raw, maximum=_MEMORY_SNAPSHOT_MAX_BYTES
        )
        candles = _bounded_memory_snapshot_int(
            candles_raw, maximum=_MEMORY_SNAPSHOT_MAX_COUNT
        )
        if bytes_ is None or candles is None:
            continue
        sample["bytes"] = bytes_
        sample["candles"] = candles
        samples.append(sample)
    return samples


def _memory_snapshot_task_samples(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    samples: list[dict[str, Any]] = []
    for raw in value[:4]:
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            continue
        count = _bounded_memory_snapshot_int(raw[1], maximum=_MEMORY_SNAPSHOT_MAX_COUNT)
        if count is None:
            continue
        samples.append(
            {
                "name": _bounded_memory_snapshot_label(
                    raw[0], _MEMORY_SNAPSHOT_TASK_NAME_RE, reject_sensitive=True
                ),
                "count": count,
            }
        )
    return samples


def emit_memory_snapshot_event(
    bot: Any,
    *,
    rss_bytes: Any,
    rss_delta_percent: Any = None,
    cache_bytes: Any = None,
    cache_candles: Any = None,
    cache_symbols: Any = None,
    cache_samples: Any = None,
    timeframe_cache_bytes: Any = None,
    timeframe_cache_ranges: Any = None,
    timeframe_cache_samples: Any = None,
    task_total: Any = None,
    task_pending: Any = None,
    task_samples: Any = None,
    footprint: Mapping[str, int] | None = None,
    operator_visible: bool = True,
) -> Any:
    """Emit a bounded, observability-only memory snapshot event."""
    try:
        emit = getattr(bot, "_emit_live_event", None)
        if not callable(emit):
            return None
        data: dict[str, Any] = {}
        bounded_rss = _bounded_memory_snapshot_int(
            rss_bytes, maximum=_MEMORY_SNAPSHOT_MAX_BYTES
        )
        if bounded_rss is None:
            return None
        data["rss_bytes"] = bounded_rss
        if operator_visible is False:
            data["operator_visible"] = False
        if isinstance(footprint, Mapping):
            metrics = {}
            for key in ("pss_bytes", "anonymous_pss_bytes", "swap_pss_bytes",
                        "major_faults", "fill_rows", "gap_rows", "packed_gap_rows"):
                value = footprint.get(key)
                if type(value) is int and value >= 0:
                    metrics[key] = min(value, _MEMORY_SNAPSHOT_MAX_BYTES)
            if metrics:
                data["footprint"] = metrics
        delta = _bounded_memory_snapshot_delta(rss_delta_percent)
        if delta is not None:
            data["rss_delta_percent"] = delta
        cache: dict[str, Any] = {}
        for key, raw_value, maximum in (
            ("bytes", cache_bytes, _MEMORY_SNAPSHOT_MAX_BYTES),
            ("candles", cache_candles, _MEMORY_SNAPSHOT_MAX_COUNT),
            ("symbols", cache_symbols, _MEMORY_SNAPSHOT_MAX_COUNT),
        ):
            bounded = _bounded_memory_snapshot_int(raw_value, maximum=maximum)
            if bounded is not None:
                cache[key] = bounded
        samples = _memory_snapshot_cache_samples(cache_samples, timeframe=False)
        if samples:
            cache["samples"] = samples
        if cache:
            data["cache"] = cache
        timeframe_cache: dict[str, Any] = {}
        for key, raw_value, maximum in (
            ("bytes", timeframe_cache_bytes, _MEMORY_SNAPSHOT_MAX_BYTES),
            ("ranges", timeframe_cache_ranges, _MEMORY_SNAPSHOT_MAX_COUNT),
        ):
            bounded = _bounded_memory_snapshot_int(raw_value, maximum=maximum)
            if bounded is not None:
                timeframe_cache[key] = bounded
        samples = _memory_snapshot_cache_samples(
            timeframe_cache_samples, timeframe=True
        )
        if samples:
            timeframe_cache["samples"] = samples
        if timeframe_cache:
            data["timeframe_cache"] = timeframe_cache
        tasks: dict[str, Any] = {}
        for key, raw_value in (("total", task_total), ("pending", task_pending)):
            bounded = _bounded_memory_snapshot_int(
                raw_value, maximum=_MEMORY_SNAPSHOT_MAX_COUNT
            )
            if bounded is not None:
                tasks[key] = bounded
        samples = _memory_snapshot_task_samples(task_samples)
        if samples:
            tasks["samples"] = samples
        if tasks:
            data["tasks"] = tasks
        return emit(
            EventTypes.RESOURCE_MEMORY_SNAPSHOT,
            level="info",
            component="resource.memory",
            tags=(EventTags.RESOURCE, EventTags.MEMORY),
            cycle_id=current_live_event_cycle_id(bot),
            status="succeeded",
            reason_code=ReasonCodes.MEMORY_SNAPSHOT,
            data=data,
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit memory snapshot event: %s",
            _bounded_exception_type(exc),
        )
        return None


def _rust_symbol_name(
    idx_to_symbol: dict[int, str] | None, symbol_idx: int | None
) -> str | None:
    if symbol_idx is None or not isinstance(idx_to_symbol, dict):
        return None
    value = idx_to_symbol.get(int(symbol_idx))
    return str(value) if value is not None else None


def rust_input_symbol_debug_sample(
    input_symbols: Any,
    *,
    idx_to_symbol: dict[int, str] | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Return a bounded, non-raw sample of Rust orchestrator symbol inputs."""
    symbols = (
        list(input_symbols or []) if isinstance(input_symbols, (list, tuple)) else []
    )
    sample: list[dict[str, Any]] = []
    for item in symbols[: max(0, int(limit))]:
        if not isinstance(item, dict):
            continue
        symbol_idx = _safe_int(item.get("symbol_idx"))
        order_book = (
            item.get("order_book") if isinstance(item.get("order_book"), dict) else {}
        )
        emas = item.get("emas") if isinstance(item.get("emas"), dict) else {}
        m1 = emas.get("m1") if isinstance(emas.get("m1"), dict) else {}
        h1 = emas.get("h1") if isinstance(emas.get("h1"), dict) else {}
        active_psides: list[str] = []
        for pside in ("long", "short"):
            side_cfg = item.get(pside) if isinstance(item.get(pside), dict) else {}
            position = (
                side_cfg.get("position")
                if isinstance(side_cfg.get("position"), dict)
                else {}
            )
            size = _safe_float(position.get("size"))
            if size is not None and abs(size) > 0.0:
                active_psides.append(pside)
        payload = {
            "symbol_idx": symbol_idx,
            "symbol": _rust_symbol_name(idx_to_symbol, symbol_idx),
            "tradable": bool(item.get("tradable")),
            "has_bid": order_book.get("bid") is not None,
            "has_ask": order_book.get("ask") is not None,
            "effective_min_cost": _safe_float(item.get("effective_min_cost")),
            "m1_close_ema_count": len(m1.get("close") or []),
            "m1_log_range_ema_count": len(m1.get("log_range") or []),
            "m1_volume_ema_count": len(m1.get("volume") or []),
            "h1_log_range_ema_count": len(h1.get("log_range") or []),
            "active_psides": active_psides,
        }
        sample.append(
            {key: value for key, value in payload.items() if value is not None}
        )
    return {
        "count": len(symbols),
        "sample": sample,
        "truncated": max(0, len(symbols) - len(sample)),
    }


def rust_output_order_debug_sample(
    orders: Any,
    *,
    idx_to_symbol: dict[int, str] | None = None,
    limit: int = 12,
) -> dict[str, Any]:
    """Return a bounded sample of Rust output orders for diagnostics."""
    values = list(orders or []) if isinstance(orders, (list, tuple)) else []
    sample: list[dict[str, Any]] = []
    for item in values[: max(0, int(limit))]:
        if not isinstance(item, dict):
            continue
        symbol_idx = _safe_int(item.get("symbol_idx"))
        payload: dict[str, Any] = {
            "symbol_idx": symbol_idx,
            "symbol": _rust_symbol_name(idx_to_symbol, symbol_idx),
            "order_type": (
                str(item.get("order_type"))
                if item.get("order_type") is not None
                else None
            ),
            "execution_type": (
                str(item.get("execution_type"))
                if item.get("execution_type") is not None
                else None
            ),
            "side": str(item.get("side")) if item.get("side") is not None else None,
            "pside": (
                str(item.get("pside") or item.get("position_side"))
                if item.get("pside") is not None
                or item.get("position_side") is not None
                else None
            ),
            "qty": _safe_float(item.get("qty")),
            "price": _safe_float(item.get("price")),
            "reduce_only": (
                bool(item.get("reduce_only"))
                if item.get("reduce_only") is not None
                else None
            ),
        }
        sample.append(
            {key: value for key, value in payload.items() if value is not None}
        )
    return {
        "count": len(values),
        "sample": sample,
        "truncated": max(0, len(values) - len(sample)),
    }


def _best_effort_rust_input_symbol_debug_sample(
    input_symbols: Any,
    *,
    idx_to_symbol: dict[int, str] | None = None,
) -> dict[str, Any] | None:
    try:
        return rust_input_symbol_debug_sample(
            input_symbols, idx_to_symbol=idx_to_symbol
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to build rust input debug sample: %s",
            _bounded_exception_type(exc),
        )
        return None


def _best_effort_rust_output_order_debug_sample(
    orders: Any,
    *,
    idx_to_symbol: dict[int, str] | None = None,
) -> dict[str, Any] | None:
    try:
        return rust_output_order_debug_sample(orders, idx_to_symbol=idx_to_symbol)
    except Exception as exc:
        logging.debug(
            "[event] failed to build rust output debug sample: %s",
            _bounded_exception_type(exc),
        )
        return None


def _startup_debug_payload(data: dict[str, Any], *, limit: int = 32) -> dict[str, Any]:
    debug: dict[str, Any] = {"data_keys": _mapping_key_sample(data, limit=limit)}
    phase = data.get("phase")
    if phase is not None:
        debug["phase"] = str(phase)
    for key in ("elapsed_ms", "since_previous_ms"):
        value = _safe_int(data.get(key))
        if value is not None:
            debug[key] = max(0, int(value))
    if "details" in data:
        details = str(data.get("details") or "")
        debug["details_present"] = bool(details)
        debug["details_len"] = len(details)
    return debug


def _emit_startup_timing_event_unchecked(
    bot: Any,
    *,
    phase: str,
    elapsed_ms: int,
    since_previous_ms: int,
    details: str = "",
    elapsed_budget_ms: int | None = None,
    since_previous_budget_ms: int | None = None,
    budget_source: str | None = None,
) -> None:
    elapsed = _safe_int(elapsed_ms)
    since_previous = _safe_int(since_previous_ms)
    phase_text = str(phase)
    data: dict[str, Any] = {
        "phase": phase_text,
        "elapsed_ms": max(0, int(elapsed)) if elapsed is not None else 0,
        "since_previous_ms": (
            max(0, int(since_previous)) if since_previous is not None else 0
        ),
    }
    readiness_contract = startup_phase_readiness_contract(phase_text)
    if readiness_contract is not None:
        data.update(readiness_contract)
    if details:
        data["details"] = str(details)
    configured_budgets = {
        "elapsed_budget_ms": _safe_int(elapsed_budget_ms),
        "since_previous_budget_ms": _safe_int(since_previous_budget_ms),
    }
    if budget_source == "config" and any(
        value is not None and value >= 0 for value in configured_budgets.values()
    ):
        data["budget_source"] = "config"
        for key, value in configured_budgets.items():
            if value is not None and value >= 0:
                data[key] = int(value)
    if live_event_debug_profile_enabled(bot, "startup"):
        data["debug_profile"] = "startup"
        data["debug"] = _startup_debug_payload(data)
    _safe_emit(
        bot,
        EventTypes.BOT_STARTUP_TIMING,
        level="info",
        component="bot.startup",
        tags=("bot", "startup", "timing"),
        cycle_id=current_live_event_cycle_id(bot),
        status="succeeded",
        reason_code=ReasonCodes.STARTUP_PHASE_READY,
        data=data,
    )


def emit_startup_timing_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_startup_timing_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.BOT_STARTUP_TIMING,
            _bounded_exception_type(exc),
        )


def _emit_health_summary_event_unchecked(
    bot: Any,
    payload: dict[str, Any],
) -> Any:
    data = dict(payload or {})
    return _safe_emit(
        bot,
        EventTypes.HEALTH_SUMMARY,
        level="info",
        component="bot.health",
        tags=(EventTags.HEALTH, EventTags.RESOURCE),
        cycle_id=current_live_event_cycle_id(bot),
        status="succeeded",
        reason_code=ReasonCodes.PERIODIC_HEALTH_SUMMARY,
        data=data,
        require_enqueue=True,
    )


def emit_health_summary_event(bot: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return _emit_health_summary_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit health summary event: %s",
            _bounded_exception_type(exc),
        )
        return None


def _emit_market_snapshot_diagnostic_skipped_event_unchecked(
    bot: Any,
    *,
    context: str,
    error: BaseException,
) -> bool:
    safe_context = (
        _cycle_degraded_bounded_text(context, _MARKET_SNAPSHOT_DIAGNOSTIC_CONTEXT_RE)
        or "unknown"
    )
    emitted = bot._emit_live_event(
        EventTypes.MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED,
        level="warning",
        component="market.snapshot",
        tags=(EventTags.MARKET, EventTags.SNAPSHOT, EventTags.DEGRADED),
        cycle_id=current_live_event_cycle_id(bot),
        status="skipped",
        reason_code=ReasonCodes.MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED,
        data={
            "context": safe_context,
            "error_type": _bounded_exception_type(error),
        },
    )
    return emitted is not None


def emit_market_snapshot_diagnostic_skipped_event(
    bot: Any, *args: Any, **kwargs: Any
) -> bool:
    try:
        return _emit_market_snapshot_diagnostic_skipped_event_unchecked(
            bot, *args, **kwargs
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit market snapshot diagnostic skipped event error_type=%s",
            _bounded_exception_type(exc),
        )
        return False


_ALLOWED_HIP3_QUOTE_REASON_CODES = frozenset(
    {
        ReasonCodes.HIP3_QUOTE_INVALID_CONTEXT,
        ReasonCodes.HIP3_QUOTE_MALFORMED_IMPACT_PXS,
        ReasonCodes.HIP3_QUOTE_INVALID_IMPACT_PXS,
        ReasonCodes.HIP3_QUOTE_CROSSED_IMPACT_PXS,
        ReasonCodes.HIP3_QUOTE_INVALID_REFERENCE_PRICE,
        ReasonCodes.HIP3_QUOTE_MISSING_USABLE_PRICE,
        ReasonCodes.HIP3_QUOTE_INVALID_REFERENCE_SKIPPED,
    }
)
_ALLOWED_HIP3_QUOTE_FIELDS = ("midPx", "markPx", "oraclePx")
_ALLOWED_MIN_COST_REASON_CODES = frozenset(
    {
        ReasonCodes.EXCHANGE_MIN_COST_ADJUSTED,
        ReasonCodes.MIN_COST_MALFORMED_ASSET_TAG,
        ReasonCodes.MIN_COST_CONFLICTING_ASSET_TAGS,
        ReasonCodes.MIN_COST_ASSET_ID_MISMATCH,
        ReasonCodes.MIN_COST_UNKNOWN_ASSET_ID,
        ReasonCodes.MIN_COST_AMBIGUOUS_UNTAGGED_MULTI_STATUS,
        ReasonCodes.MIN_COST_UNATTRIBUTED_UNTAGGED,
    }
)
_ALLOWED_MIN_COST_ATTRIBUTIONS = frozenset(
    {"explicit_asset_tag", "single_untagged_order"}
)
_DIAGNOSTIC_VENUE_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")


def _emit_market_quote_diagnostic_event_unchecked(
    bot: Any,
    *,
    symbol: Any,
    reason_code: str,
    status: str = "skipped",
    venue: str = "hyperliquid",
    display_symbol: Any = None,
    skipped_fields: Iterable[str] | None = None,
    selected_field: str | None = None,
) -> bool:
    safe_reason = (
        reason_code
        if reason_code in _ALLOWED_HIP3_QUOTE_REASON_CODES
        else ReasonCodes.HIP3_QUOTE_MISSING_USABLE_PRICE
    )
    safe_status = "degraded" if status == "degraded" else "skipped"
    safe_symbol = _cycle_degraded_bounded_text(symbol, _CYCLE_DEGRADED_SYMBOL_RE)
    safe_display = _cycle_degraded_bounded_text(
        display_symbol, _CYCLE_DEGRADED_SYMBOL_RE
    )
    safe_venue = (
        _cycle_degraded_bounded_text(venue, _DIAGNOSTIC_VENUE_RE) or "hyperliquid"
    )
    data: dict[str, Any] = {
        "venue": safe_venue,
        "disposition": "fallback_used" if safe_status == "degraded" else "rejected",
    }
    if safe_display is not None:
        data["display_symbol"] = safe_display
    if skipped_fields is not None:
        safe_skipped = [
            field for field in skipped_fields if field in _ALLOWED_HIP3_QUOTE_FIELDS
        ]
        if safe_skipped:
            data["skipped_fields"] = safe_skipped
    if selected_field in _ALLOWED_HIP3_QUOTE_FIELDS:
        data["selected_field"] = selected_field
    tags = (
        (EventTags.MARKET, EventTags.FALLBACK, EventTags.DEGRADED)
        if safe_status == "degraded"
        else (EventTags.MARKET, EventTags.SNAPSHOT, EventTags.DEGRADED)
    )
    emitted = bot._emit_live_event(
        EventTypes.MARKET_QUOTE_DIAGNOSTIC,
        level="debug",
        component="market.quote",
        tags=tags,
        cycle_id=current_live_event_cycle_id(bot),
        symbol=safe_symbol,
        status=safe_status,
        reason_code=safe_reason,
        data=data,
        require_enqueue=True,
        defer_sync_sinks_until_enqueued=True,
    )
    return emitted is not None


def emit_market_quote_diagnostic_event(
    bot: Any, *args: Any, **kwargs: Any
) -> bool:
    try:
        return _emit_market_quote_diagnostic_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit market quote diagnostic event error_type=%s",
            _bounded_exception_type(exc),
        )
        return False


def _emit_execution_min_cost_attribution_event_unchecked(
    bot: Any,
    *,
    reason_code: str,
    status: str,
    symbol: Any = None,
    display_symbol: Any = None,
    venue: str = "hyperliquid",
    attribution: str | None = None,
    old_min_cost: float | None = None,
    new_min_cost: float | None = None,
    expected_asset_id: int | None = None,
    reported_asset_id: int | None = None,
    status_count: int | None = None,
) -> bool:
    adjusted = (
        status == "succeeded" and reason_code == ReasonCodes.EXCHANGE_MIN_COST_ADJUSTED
    )
    safe_status = "succeeded" if adjusted else "skipped"
    safe_level = "info" if adjusted else "warning"
    safe_reason = (
        reason_code
        if reason_code in _ALLOWED_MIN_COST_REASON_CODES
        else ReasonCodes.MIN_COST_UNATTRIBUTED_UNTAGGED
    )
    safe_symbol = _cycle_degraded_bounded_text(symbol, _CYCLE_DEGRADED_SYMBOL_RE)
    safe_display = _cycle_degraded_bounded_text(
        display_symbol, _CYCLE_DEGRADED_SYMBOL_RE
    )
    safe_venue = (
        _cycle_degraded_bounded_text(venue, _DIAGNOSTIC_VENUE_RE) or "hyperliquid"
    )
    data: dict[str, Any] = {
        "venue": safe_venue,
        "disposition": "adjusted" if adjusted else "ignored",
    }
    if safe_display is not None:
        data["display_symbol"] = safe_display
    if attribution in _ALLOWED_MIN_COST_ATTRIBUTIONS:
        data["attribution"] = attribution
    for key, raw_num in (
        ("old_min_cost", old_min_cost),
        ("new_min_cost", new_min_cost),
    ):
        parsed_num = _cycle_degraded_non_negative_number(raw_num)
        if parsed_num is not None:
            data[key] = float(parsed_num)
    for key, raw_int in (
        ("expected_asset_id", expected_asset_id),
        ("reported_asset_id", reported_asset_id),
        ("status_count", status_count),
    ):
        parsed_int = _cycle_degraded_non_negative_int(raw_int)
        if parsed_int is not None:
            data[key] = parsed_int
    tags = (
        (EventTags.EXECUTION, EventTags.ORDER)
        if adjusted
        else (EventTags.EXECUTION, EventTags.ORDER, EventTags.DEGRADED)
    )
    emitted = bot._emit_live_event(
        EventTypes.EXECUTION_MIN_COST_ATTRIBUTION,
        level=safe_level,
        component="execution.min_cost",
        tags=tags,
        cycle_id=current_live_event_cycle_id(bot),
        symbol=safe_symbol,
        status=safe_status,
        reason_code=safe_reason,
        data=data,
        require_enqueue=True,
        defer_sync_sinks_until_enqueued=True,
    )
    return emitted is not None


def emit_execution_min_cost_attribution_event(
    bot: Any, *args: Any, **kwargs: Any
) -> bool:
    try:
        return _emit_execution_min_cost_attribution_event_unchecked(
            bot, *args, **kwargs
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit execution min-cost attribution event error_type=%s",
            _bounded_exception_type(exc),
        )
        return False


def emit_market_snapshot_fallback_event(bot: Any, payload: Mapping[str, Any]) -> bool:
    """Emit bounded structured telemetry for live quote per-symbol fallback transitions."""
    try:
        data = dict(payload or {})
        raw_status = str(data.get("status") or "degraded").strip().lower()
        if raw_status == "blocked":
            raw_status = "skipped"
        if raw_status not in {"degraded", "skipped", "recovered"}:
            raw_status = "degraded"
        reason_map = {
            "degraded": ReasonCodes.MARKET_SNAPSHOT_FALLBACK_USED,
            "skipped": ReasonCodes.MARKET_SNAPSHOT_FALLBACK_BLOCKED,
            "recovered": ReasonCodes.MARKET_SNAPSHOT_FALLBACK_RECOVERED,
        }
        level = "info" if raw_status == "recovered" else "warning"
        tags = (
            (EventTags.MARKET, EventTags.SNAPSHOT, EventTags.FALLBACK)
            if raw_status == "recovered"
            else (EventTags.MARKET, EventTags.SNAPSHOT, EventTags.FALLBACK, EventTags.DEGRADED)
        )
        event_data: dict[str, Any] = {
            "exchange": str(data.get("exchange") or getattr(bot, "exchange", "") or "").strip()[:32],
            "primary_source": str(data.get("primary_source") or "fetch_tickers").strip()[:32],
            "fallback_source": str(
                data.get("fallback_source") or "fetch_fallback_tickers_symbols"
            ).strip()[:32],
            "requested_count": max(0, int(data.get("requested_count") or 0)),
            "recovered_count": max(0, int(data.get("recovered_count") or 0)),
            "consecutive_count": max(0, int(data.get("consecutive_count") or 0)),
            "error_type": str(data.get("error_type") or "none").strip()[:64] or "none",
        }
        if data.get("budget_limit") is not None:
            event_data["budget_limit"] = max(0, int(data["budget_limit"]))
        if data.get("max_age_ms") is not None:
            event_data["max_age_ms"] = max(0, int(data["max_age_ms"]))
        return bool(
            _safe_emit(
                bot,
                EventTypes.MARKET_SNAPSHOT_FALLBACK,
                level=level,
                component="market.snapshot",
                tags=tags,
                cycle_id=current_live_event_cycle_id(bot),
                status=raw_status,
                reason_code=reason_map[raw_status],
                data=event_data,
            )
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.MARKET_SNAPSHOT_FALLBACK,
            _bounded_exception_type(exc),
        )
        return False


def _safe_int_map(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, int] = {}
    for key, raw in sorted(value.items(), key=lambda item: str(item[0])):
        number = _safe_int(raw)
        if number is None:
            continue
        out[str(key)] = max(0, int(number))
    return out


def _sorted_str_list(value: Any) -> list[str]:
    try:
        return sorted(str(item) for item in value)
    except Exception:
        return []


def _forager_debug_payload(data: dict[str, Any], *, limit: int = 32) -> dict[str, Any]:
    debug: dict[str, Any] = {"data_keys": _mapping_key_sample(data, limit=limit)}
    for key in (
        "candidate_count",
        "eligible_count",
        "selected_count",
        "incumbent_count",
        "max_n_positions",
        "slots_to_fill",
        "feature_unavailable_count",
        "volatility_dropped_count",
        "hysteresis_event_count",
        "fetch_budget",
    ):
        value = _safe_int(data.get(key))
        if value is not None:
            debug[key] = max(0, int(value))
    for key in ("slots_open",):
        if key in data:
            debug[key] = bool(data.get(key))
    unavailable = data.get("unavailable")
    if isinstance(unavailable, dict):
        unavailable_count = _safe_int(unavailable.get("count"))
        sample = unavailable.get("sample")
        debug["unavailable_count"] = max(
            0, int(unavailable_count) if unavailable_count is not None else 0
        )
        debug["unavailable_sample_count"] = (
            len(sample) if isinstance(sample, list) else 0
        )
        debug["unavailable_truncated"] = bool(unavailable.get("truncated"))
    top_scores = data.get("top_scores")
    if isinstance(top_scores, list):
        debug["top_scores_count"] = len(top_scores)
        score_keys: set[str] = set()
        for item in top_scores[:limit]:
            if isinstance(item, dict):
                score_keys.update(str(key) for key in item)
        if score_keys:
            debug["top_score_keys"] = sorted(score_keys)[:limit]
    return debug


def _state_refresh_debug_payload(
    data: dict[str, Any], *, limit: int = 32
) -> dict[str, Any]:
    debug: dict[str, Any] = {"data_keys": _mapping_key_sample(data, limit=limit)}
    plan = data.get("plan")
    if isinstance(plan, list):
        debug["plan_count"] = len(plan)
        debug["plan_sample"] = [str(item) for item in plan[:limit]]
    pending = data.get("pending")
    if isinstance(pending, list):
        debug["pending_count"] = len(pending)
        debug["pending_sample"] = [str(item) for item in pending[:limit]]
    epoch_changed = data.get("epoch_changed")
    if isinstance(epoch_changed, list):
        debug["epoch_changed_count"] = len(epoch_changed)
        debug["epoch_changed_sample"] = [str(item) for item in epoch_changed[:limit]]
    for key in (
        "timings_ms",
        "completed_timings_ms",
        "surfaces_ms",
    ):
        value = data.get(key)
        if isinstance(value, dict):
            keys = _mapping_key_sample(value, limit=limit)
            debug[f"{key}_count"] = len(value)
            debug[f"{key}_keys"] = keys
            if key in {"timings_ms", "completed_timings_ms"} and value:
                slowest_key, slowest_value = max(
                    value.items(),
                    key=lambda item: int(_safe_int(item[1]) or 0),
                )
                debug[f"{key}_slowest"] = {
                    "surface": str(slowest_key),
                    "elapsed_ms": max(0, int(_safe_int(slowest_value) or 0)),
                }
    for key in (
        "wall_ms",
        "surface_sum_ms",
        "surface_max_ms",
        "residual_ms",
        "elapsed_ms",
        "count",
        "since_ms",
    ):
        value = _safe_int(data.get(key))
        if value is not None:
            debug[key] = max(0, int(value))
    threshold = _safe_float(data.get("threshold_s"))
    if threshold is not None:
        debug["threshold_s"] = max(0.0, float(threshold))
    for key in (
        "parallel",
        "pending_confirmations",
        "meaningful_change",
        "unusual_plan",
        "repeated",
        "summary",
    ):
        if key in data:
            debug[key] = bool(data.get(key))
    return debug


def _emit_state_refresh_timing_event_unchecked(
    bot: Any,
    *,
    plan: Any,
    timings_ms: dict[str, int],
    wall_ms: int,
    sum_ms: int,
    max_surface_ms: int,
    residual_ms: int,
    pending_confirmations: bool,
    meaningful_change: bool,
    unusual_plan: bool,
    epoch_changed: Any = None,
    level: str = "debug",
) -> None:
    data = {
        "plan": _sorted_str_list(plan),
        "timings_ms": _safe_int_map(timings_ms),
        "wall_ms": max(0, int(_safe_int(wall_ms) or 0)),
        "surface_sum_ms": max(0, int(_safe_int(sum_ms) or 0)),
        "surface_max_ms": max(0, int(_safe_int(max_surface_ms) or 0)),
        "residual_ms": max(0, int(_safe_int(residual_ms) or 0)),
        "parallel": len(timings_ms or {}) > 1,
        "pending_confirmations": bool(pending_confirmations),
        "meaningful_change": bool(meaningful_change),
        "unusual_plan": bool(unusual_plan),
        "epoch_changed": _sorted_str_list(epoch_changed or []),
    }
    if live_event_debug_profile_enabled(bot, "state"):
        data["debug"] = _state_refresh_debug_payload(data)
        data["debug_profile"] = "state"
    _safe_emit(
        bot,
        EventTypes.STATE_REFRESH_TIMING,
        level=str(level or "debug"),
        component="state.refresh",
        tags=(EventTags.STATE, EventTags.REFRESH, EventTags.ACCOUNT),
        cycle_id=current_live_event_cycle_id(bot),
        status="succeeded",
        reason_code=ReasonCodes.STAGED_REFRESH_TIMING,
        data=data,
    )


def emit_state_refresh_timing_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_state_refresh_timing_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit state refresh timing event: %s",
            _bounded_exception_type(exc),
        )


def _stat_summary_payload(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    count = max(0, int(_safe_int(value.get("count")) or 0))
    total = max(0, int(_safe_int(value.get("sum")) or 0))
    mean = int(round(total / max(1, count))) if count else 0
    return {
        "count": count,
        "min": max(0, int(_safe_int(value.get("min")) or 0)),
        "mean": max(0, mean),
        "max": max(0, int(_safe_int(value.get("max")) or 0)),
    }


def _emit_state_refresh_timing_summary_event_unchecked(
    bot: Any,
    *,
    plan: Any,
    count: int,
    since_ms: int,
    wall: dict[str, int],
    surface_sum: dict[str, int],
    surface_max: dict[str, int],
    residual: dict[str, int],
    surfaces: dict[str, dict[str, int]],
) -> None:
    data = {
        "summary": True,
        "plan": _sorted_str_list(plan),
        "count": max(0, int(_safe_int(count) or 0)),
        "since_ms": max(0, int(_safe_int(since_ms) or 0)),
        "wall_ms": _stat_summary_payload(wall),
        "surface_sum_ms": _stat_summary_payload(surface_sum),
        "surface_max_ms": _stat_summary_payload(surface_max),
        "residual_ms": _stat_summary_payload(residual),
        "surfaces_ms": {
            str(surface): _stat_summary_payload(stats)
            for surface, stats in sorted(
                (surfaces or {}).items(), key=lambda item: str(item[0])
            )
        },
    }
    if live_event_debug_profile_enabled(bot, "state"):
        data["debug"] = _state_refresh_debug_payload(data)
        data["debug_profile"] = "state"
    _safe_emit(
        bot,
        EventTypes.STATE_REFRESH_TIMING,
        level="info",
        component="state.refresh",
        tags=(EventTags.STATE, EventTags.REFRESH, EventTags.ACCOUNT, EventTags.SUMMARY),
        cycle_id=current_live_event_cycle_id(bot),
        status="succeeded",
        reason_code=ReasonCodes.STAGED_REFRESH_TIMING,
        data=data,
    )


def emit_state_refresh_timing_summary_event(
    bot: Any, *args: Any, **kwargs: Any
) -> None:
    try:
        _emit_state_refresh_timing_summary_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit state refresh timing summary event: %s",
            _bounded_exception_type(exc),
        )


def _emit_state_refresh_progress_event_unchecked(
    bot: Any,
    *,
    plan: Any,
    pending: Any,
    elapsed_ms: int,
    completed_timings_ms: dict[str, int] | None = None,
    threshold_s: float | None = None,
    repeated: bool = False,
    level: str = "info",
    suppressed_refreshes: int = 0,
) -> None:
    data: dict[str, Any] = {
        "plan": _sorted_str_list(plan),
        "pending": _sorted_str_list(pending),
        "elapsed_ms": max(0, int(_safe_int(elapsed_ms) or 0)),
        "completed_timings_ms": _safe_int_map(completed_timings_ms or {}),
        "repeated": bool(repeated),
    }
    threshold = _safe_float(threshold_s)
    if threshold is not None:
        data["threshold_s"] = max(0.0, float(threshold))
    if suppressed_refreshes > 0:
        data["suppressed_refreshes"] = min(suppressed_refreshes, 999_999)
    if live_event_debug_profile_enabled(bot, "state"):
        data["debug"] = _state_refresh_debug_payload(data)
        data["debug_profile"] = "state"
    _safe_emit(
        bot,
        EventTypes.STATE_REFRESH_PROGRESS,
        level=str(level or "info"),
        component="state.refresh",
        tags=(EventTags.STATE, EventTags.REFRESH, EventTags.TIMEOUT),
        cycle_id=current_live_event_cycle_id(bot),
        status="degraded",
        reason_code=ReasonCodes.STAGED_REFRESH_PROGRESS,
        data=data,
    )


def emit_state_refresh_progress_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_state_refresh_progress_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit state refresh progress event: %s",
            _bounded_exception_type(exc),
        )


def _emit_execution_loop_error_burst_event_unchecked(
    bot: Any,
    *,
    count: int,
    window_s: int,
    endpoints: Any,
    latest_fields: dict[str, Any],
) -> None:
    try:
        top_endpoints = [
            {
                "endpoint": _bounded_execution_loop_error_field(
                    name, _EXECUTION_LOOP_ERROR_ENDPOINT_RE, fallback="unknown"
                ),
                "count": max(0, int(n)),
            }
            for name, n in endpoints.most_common(5)
        ]
    except Exception:
        top_endpoints = []
    latest = dict(latest_fields or {})
    data: dict[str, Any] = {
        "count": max(0, int(count)),
        "window_s": max(0, int(window_s)),
        "top_endpoints": top_endpoints,
        "latest_error_type": _bounded_execution_loop_error_field(
            latest.get("error_type"), _EXCHANGE_CONFIG_EVENT_ERROR_TYPE_RE
        ),
        "latest_status": _bounded_execution_loop_error_field(
            latest.get("status"), _EXECUTION_LOOP_ERROR_STATUS_RE
        ),
        "latest_code": _bounded_execution_loop_error_field(
            latest.get("code"), _EXECUTION_LOOP_ERROR_CODE_RE
        ),
        "latest_endpoint": _bounded_execution_loop_error_field(
            latest.get("endpoint"),
            _EXECUTION_LOOP_ERROR_ENDPOINT_RE,
            fallback="unknown",
        ),
    }
    _safe_emit(
        bot,
        EventTypes.HEALTH_SUMMARY,
        level="warning",
        component="execution_loop",
        tags=(EventTags.HEALTH, EventTags.EXECUTION, EventTags.SUMMARY),
        cycle_id=current_live_event_cycle_id(bot),
        status="degraded",
        reason_code=ReasonCodes.EXECUTION_LOOP_ERROR_BURST,
        data=data,
    )


def emit_execution_loop_error_burst_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_execution_loop_error_burst_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit execution loop error burst event: %s",
            _bounded_exception_type(exc),
        )


def _symbol_sample(symbols: Any, *, limit: int = 12) -> dict[str, Any]:
    if symbols is None:
        values = []
    else:
        try:
            values = sorted({str(symbol) for symbol in symbols})
        except TypeError:
            values = [str(symbols)]
    return {
        "count": len(values),
        "sample": values[:limit],
        "truncated": max(0, len(values) - limit),
    }


def _span_sample(spans: Any, *, limit: int = 8) -> list[float]:
    out: list[float] = []
    values = []
    for raw_span in spans or []:
        span = _safe_float(raw_span)
        if span is not None:
            values.append(span)
    iterable = sorted(values)
    for span in iterable:
        if span == span:
            out.append(span)
        if len(out) >= limit:
            break
    return out


def _ema_map_summary(values: dict[str, dict[float, float]] | None) -> dict[str, int]:
    mapping = values or {}
    return {
        "symbols": len(mapping),
        "values": sum(len(item or {}) for item in mapping.values()),
    }


_EMA_DIAGNOSTIC_TYPES = frozenset(
    ("m1_close", "m1_volume", "m1_log_range", "h1_log_range")
)
_EMA_FALLBACK_METRICS = frozenset(("qv", "log_range"))
_EMA_SYMBOL_RE = re.compile(
    r"[A-Za-z0-9._-]+(?::[A-Za-z0-9._-]+)?/" r"[A-Za-z0-9._-]+(?::[A-Za-z0-9._-]+)?"
)
_EMA_DIAGNOSTIC_REASON_CODES = frozenset(
    (
        "cache_only_fetch_failed",
        "candidate_required_ema_unavailable",
        "exception",
        "flat_active_required_ema_unavailable",
        "incomplete",
        "missing_log_range",
        "missing_required_forager_log_range",
        "missing_required_forager_volume",
        "missing_required_forager_volume+missing_required_forager_log_range",
        "missing_volume",
        "missing_volume+missing_log_range",
        "never_fetched_cache_only",
        "non_finite_value",
        "position_opened_after_preparation",
        "projected_metric_missing",
        "projected_metric_non_finite",
        "required_missing",
        "unknown_failure",
    )
)


def _safe_ema_reason_code(value: Any, *, default: str = "unknown_failure") -> str:
    candidate = str(value or "")
    return candidate if candidate in _EMA_DIAGNOSTIC_REASON_CODES else default


def _safe_ema_error_type(value: Any) -> str:
    candidate = str(value or "")
    return (
        candidate
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", candidate)
        else "Error"
    )


def _safe_ema_types(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        return ()
    return tuple(
        sorted({str(item) for item in value if str(item) in _EMA_DIAGNOSTIC_TYPES})
    )


def _safe_ema_symbol(value: Any) -> str:
    candidate = str(value or "")
    if len(candidate) <= 96 and _EMA_SYMBOL_RE.fullmatch(candidate):
        return candidate
    return "unknown"


def _ema_symbol_sample(
    symbols: Any,
    *,
    limit: int = 12,
    priority_symbols: Iterable[str] | None = None,
) -> dict[str, Any]:
    if symbols is None:
        return _symbol_sample((), limit=limit)
    try:
        values = (_safe_ema_symbol(symbol) for symbol in symbols)
    except TypeError:
        values = (_safe_ema_symbol(symbols),)
    if not priority_symbols:
        return _symbol_sample(values, limit=limit)
    unique = sorted({str(symbol) for symbol in values})
    unique_set = set(unique)
    prioritized = sorted(
        {
            _safe_ema_symbol(symbol)
            for symbol in priority_symbols
            if _safe_ema_symbol(symbol) in unique_set
        }
    )
    prioritized_set = set(prioritized)
    ordered = prioritized + [
        symbol for symbol in unique if symbol not in prioritized_set
    ]
    return {
        "count": len(ordered),
        "sample": ordered[:limit],
        "truncated": max(0, len(ordered) - limit),
    }


def _ema_span_sample(spans: Any, *, limit: int = 8) -> list[float]:
    finite = []
    for value in spans or ():
        span = _safe_finite_float(value)
        if span is not None:
            finite.append(span)
    return _span_sample(finite, limit=limit)


def _fallback_examples(
    values: dict[str, list[tuple[Any, ...]]] | None,
    *,
    limit: int = 8,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for symbol, items in sorted((values or {}).items())[:limit]:
        spans: list[float] = []
        ages: list[int] = []
        counts: list[int] = []
        metrics: set[str] = set()
        reason_code = None
        error_type = None
        ema_type = None
        for item in items or []:
            if not isinstance(item, (list, tuple)):
                continue
            if len(item) >= 1 and isinstance(item[0], str):
                if str(item[0]) in _EMA_FALLBACK_METRICS:
                    metrics.add(str(item[0]))
                if len(item) >= 2:
                    span = _safe_finite_float(item[1])
                    if span is not None:
                        spans.append(span)
                if len(item) >= 3:
                    age = _safe_int(item[2])
                    if age is not None:
                        ages.append(age)
            else:
                if len(item) >= 1:
                    span = _safe_finite_float(item[0])
                    if span is not None:
                        spans.append(span)
                if len(item) >= 2:
                    age = _safe_int(item[1])
                    if age is not None:
                        ages.append(age)
                if len(item) >= 3:
                    count = _safe_int(item[2])
                    if count is not None:
                        counts.append(count)
                if len(item) >= 4:
                    reason_code = _safe_ema_reason_code(item[3])
                if len(item) >= 5:
                    error_type = _safe_ema_error_type(item[4])
                ema_type = "m1_close"
        example: dict[str, Any] = {
            "symbol": _safe_ema_symbol(symbol),
            "count": len(items or []),
            "spans": _ema_span_sample(spans),
        }
        if metrics:
            example["metrics"] = sorted(metrics)
        if ages:
            example["max_age_ms"] = max(ages)
        if counts:
            example["max_fallbacks"] = max(counts)
        if ema_type:
            example["ema_type"] = ema_type
        if reason_code:
            example["reason_code"] = reason_code
        if error_type:
            example["error_type"] = error_type
        examples.append(example)
    return examples


def _candidate_detail_tuple(
    item: Any,
) -> tuple[str, str, tuple[str, ...], tuple[float, ...]]:
    if not isinstance(item, (list, tuple)):
        return str(item), "Error", (), ()
    symbol = _safe_ema_symbol(item[0]) if len(item) >= 1 else "unknown"
    error_type = _safe_ema_error_type(item[1]) if len(item) >= 2 else "Error"
    ema_types = _safe_ema_types(item[2]) if len(item) >= 3 else ()
    raw_spans = item[3] if len(item) >= 4 and isinstance(item[3], (list, tuple)) else ()
    spans = tuple(
        span for value in raw_spans if (span := _safe_finite_float(value)) is not None
    )
    return symbol, error_type, ema_types, spans


def _candidate_unavailable_summary(
    values: dict[str, list[tuple]] | None,
    *,
    limit: int = 8,
    priority_symbols: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for reason, items in sorted((values or {}).items())[:limit]:
        details = [_candidate_detail_tuple(item) for item in items or []]
        symbols = sorted(
            {symbol for symbol, _error_type, _ema_types, _spans in details}
        )
        error_types = sorted(
            {error_type for _symbol, error_type, _ema_types, _spans in details}
        )
        ema_type_counts: Counter[str] = Counter(
            ema_type
            for _symbol, _error_type, ema_types, _spans in details
            for ema_type in ema_types
        )
        spans = [
            span
            for _symbol, _error_type, _ema_types, item_spans in details
            for span in item_spans
        ]
        out.append(
            {
                "reason": _safe_ema_reason_code(reason),
                "symbols": _ema_symbol_sample(
                    symbols, priority_symbols=priority_symbols
                ),
                "error_types": error_types[:4],
                "ema_types": [
                    {"ema_type": key, "count": int(count)}
                    for key, count in sorted(ema_type_counts.items())
                ][:limit],
                "spans": _ema_span_sample(spans),
            }
        )
    return out


def _ema_unavailable_debug_summary(
    candidate_values: dict[str, list[tuple]] | None,
    ema_unavailable_reasons: dict[str, list[str]] | None,
    *,
    limit: int = 8,
) -> dict[str, Any]:
    candidate_groups: list[dict[str, Any]] = []
    for reason, raw_items in sorted((candidate_values or {}).items())[:limit]:
        symbols: set[str] = set()
        error_types: set[str] = set()
        ema_type_counts: Counter[str] = Counter()
        spans: list[float] = []
        for raw_item in raw_items or []:
            symbol, error_type, ema_types, item_spans = _candidate_detail_tuple(
                raw_item
            )
            if symbol:
                symbols.add(symbol)
            if error_type:
                error_types.add(error_type)
            ema_type_counts.update(ema_types)
            spans.extend(item_spans)
        group: dict[str, Any] = {
            "reason": _safe_ema_reason_code(reason),
            "symbols": _ema_symbol_sample(symbols),
            "error_types": sorted(error_types)[:4],
        }
        if ema_type_counts:
            group["ema_types"] = [
                {"ema_type": key, "count": int(count)}
                for key, count in sorted(ema_type_counts.items())
            ][:limit]
        if spans:
            group["spans"] = _ema_span_sample(spans)
        candidate_groups.append(group)

    unavailable_groups = [
        {
            "reason": _safe_ema_reason_code(reason),
            "symbols": _ema_symbol_sample(symbols or ()),
        }
        for reason, symbols in sorted((ema_unavailable_reasons or {}).items())[:limit]
    ]
    return {
        "candidate_groups": candidate_groups,
        "unavailable_groups": unavailable_groups,
    }


def _reason_symbol_summary(
    values: dict[str, list[str]] | None,
    *,
    limit: int = 8,
    priority_symbols: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for reason, symbols in sorted((values or {}).items())[:limit]:
        out.append(
            {
                "reason": _safe_ema_reason_code(reason),
                "symbols": _ema_symbol_sample(
                    symbols, priority_symbols=priority_symbols
                ),
            }
        )
    return out


def _forager_top_score_sample(
    top_scores: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
    *,
    limit: int = 8,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in list(top_scores or [])[:limit]:
        if not isinstance(item, dict):
            continue
        payload: dict[str, Any] = {
            "symbol": (
                str(item.get("symbol")) if item.get("symbol") is not None else None
            ),
            "rank": _safe_int(item.get("rank")),
            "score": _safe_float(item.get("score")),
            "selected": bool(item.get("selected")),
            "incumbent": bool(item.get("incumbent")),
        }
        for key in (
            "volume_component",
            "ema_readiness_component",
            "log_range_component",
            "rms_directionality_component",
        ):
            value = _safe_float(item.get(key))
            if value is not None:
                payload[key] = value
        out.append({key: value for key, value in payload.items() if value is not None})
    return out


def _safe_emit(bot: Any, event_type: str, **kwargs: Any) -> Any:
    try:
        return bot._emit_live_event(event_type, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s error_type=%s",
            event_type,
            _bounded_exception_type(exc),
        )
        return None


def emit_open_orders_snapshot_delta_event(
    bot: Any,
    *,
    direction: str,
    order_count: int,
) -> Any:
    """Emit the bounded aggregate path for large open-orders snapshot deltas."""
    if direction not in {"added", "removed"}:
        return None
    try:
        count = int(order_count)
    except (TypeError, ValueError, OverflowError):
        return None
    if count <= 20:
        return None
    return _safe_emit(
        bot,
        EventTypes.OPEN_ORDERS_SNAPSHOT_DELTA,
        level="info",
        component="orders.snapshot",
        tags=(EventTags.ORDER, EventTags.SNAPSHOT),
        cycle_id=current_live_event_cycle_id(bot),
        reason_code=ReasonCodes.OPEN_ORDERS_SNAPSHOT_DELTA,
        data={"direction": direction, "order_count": count},
    )


def _emit_rust_orchestrator_called_event_unchecked(
    bot: Any,
    *,
    rust_call_id: str | None,
    input_hash: str,
    symbol_count: int,
    tradable_count: int,
    ema_unavailable_count: int,
    trailing_unavailable_count: int,
    hedge_mode: bool,
    strategy_kind: str | None,
    input_symbol_sample: dict[str, Any] | None = None,
    input_symbols: Any = None,
    idx_to_symbol: dict[int, str] | None = None,
) -> None:
    data = {
        "symbol_count": int(symbol_count),
        "tradable_count": int(tradable_count),
        "ema_unavailable_count": int(ema_unavailable_count),
        "trailing_unavailable_count": int(trailing_unavailable_count),
        "hedge_mode": bool(hedge_mode),
        "strategy_kind": strategy_kind,
        "input_hash": str(input_hash),
    }
    if input_symbol_sample is None and live_event_debug_profile_enabled(bot, "rust"):
        input_symbol_sample = _best_effort_rust_input_symbol_debug_sample(
            input_symbols,
            idx_to_symbol=idx_to_symbol,
        )
    if input_symbol_sample is not None:
        data["debug_profile"] = "rust"
        data["input_symbol_sample"] = input_symbol_sample
    bot._emit_live_event(
        EventTypes.RUST_ORCHESTRATOR_CALLED,
        level="debug",
        component="rust_orchestrator",
        tags=("planning", "rust", "orchestrator"),
        cycle_id=current_live_event_cycle_id(bot),
        remote_call_id=rust_call_id,
        status="started",
        raw_hash=str(input_hash),
        data=data,
    )


def emit_rust_orchestrator_called_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_rust_orchestrator_called_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.RUST_ORCHESTRATOR_CALLED,
            _bounded_exception_type(exc),
        )


def _emit_rust_orchestrator_returned_event_unchecked(
    bot: Any,
    *,
    rust_call_id: str | None,
    status: str,
    input_hash: str,
    elapsed_ms: int,
    output_hash: str | None = None,
    order_count: int | None = None,
    diagnostics: Any = None,
    error: BaseException | None = None,
    output_order_sample: dict[str, Any] | None = None,
    orders: Any = None,
    idx_to_symbol: dict[int, str] | None = None,
    missing_ema_symbol: str | None = None,
    missing_ema_action: str | None = None,
) -> None:
    event_status = str(status or "succeeded").lower()
    failed = event_status == "failed" or error is not None
    data: dict[str, Any] = {
        "elapsed_ms": int(max(0, int(elapsed_ms))),
        "input_hash": str(input_hash),
    }
    raw_hash = str(input_hash)
    level = "error" if failed else "debug"
    tags = ["planning", "rust", "orchestrator"]
    reason_code = None
    if failed:
        err = error or RuntimeError("rust orchestrator failed")
        error_type = _bounded_exception_type(err)
        tags.append("error")
        reason_code = error_type
        data["error_type"] = error_type
        if missing_ema_symbol is not None:
            data["missing_ema_symbol"] = _safe_ema_symbol(missing_ema_symbol)
        if missing_ema_action is not None:
            data["action"] = str(missing_ema_action)[:48]
            if missing_ema_action == "defer_ordinary_plan":
                level = "warning"
    else:
        if output_hash is not None:
            raw_hash = str(output_hash)
            data["output_hash"] = str(output_hash)
        data["order_count"] = int(order_count or 0)
        data["diagnostic_keys"] = (
            sorted(diagnostics) if isinstance(diagnostics, dict) else []
        )
        availability = diagnostics.get("close_availability", []) if isinstance(diagnostics, dict) else []
        if availability:
            data["close_availability_count"] = len(availability)
            data["close_availability"] = [
                {**row, "symbol": (idx_to_symbol or {}).get(row["symbol_idx"])}
                for row in availability[:12]
            ]
        close_rows = diagnostics.get("close_allocations", []) if isinstance(diagnostics, dict) else []
        if close_rows and live_event_debug_profile_enabled(bot, "rust"):
            data["close_allocation_count"] = len(close_rows)
            data["close_allocation_sample"] = [
                {**row, "symbol": (idx_to_symbol or {}).get(row["symbol_idx"])}
                for row in close_rows[:32]
            ]
        if output_order_sample is None and live_event_debug_profile_enabled(
            bot, "rust"
        ):
            output_order_sample = _best_effort_rust_output_order_debug_sample(
                orders,
                idx_to_symbol=idx_to_symbol,
            )
        if output_order_sample is not None:
            data["debug_profile"] = "rust"
            data["output_order_sample"] = output_order_sample

    bot._emit_live_event(
        EventTypes.RUST_ORCHESTRATOR_RETURNED,
        level=level,
        component="rust_orchestrator",
        tags=tuple(tags),
        cycle_id=current_live_event_cycle_id(bot),
        remote_call_id=rust_call_id,
        status="failed" if failed else "succeeded",
        reason_code=reason_code,
        raw_hash=raw_hash,
        data=data,
    )


def emit_rust_orchestrator_returned_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_rust_orchestrator_returned_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.RUST_ORCHESTRATOR_RETURNED,
            _bounded_exception_type(exc),
        )


def _emit_forager_feature_unavailable_event_unchecked(
    bot: Any,
    *,
    pside: str,
    symbols: list[str] | tuple[str, ...] | set[str],
    candidate_count: int,
    volume_count: int,
    log_range_count: int,
    max_age_ms: int | None,
    fetch_budget: int | None,
) -> None:
    if not symbols:
        return
    data: dict[str, Any] = {
        "candidate_count": int(candidate_count),
        "unavailable": _symbol_sample(symbols),
        "volume_count": int(volume_count),
        "log_range_count": int(log_range_count),
        "max_age_ms": int(max_age_ms) if max_age_ms is not None else None,
        "fetch_budget": int(fetch_budget) if fetch_budget is not None else None,
    }
    if live_event_debug_profile_enabled(bot, "forager"):
        data["debug"] = _forager_debug_payload(data)
        data["debug_profile"] = "forager"
    _safe_emit(
        bot,
        EventTypes.FORAGER_FEATURE_UNAVAILABLE,
        level="debug",
        component="forager.selection",
        tags=(EventTags.FORAGER, EventTags.SELECTION, EventTags.EMA),
        cycle_id=current_live_event_cycle_id(bot),
        pside=str(pside),
        status="skipped",
        reason_code=ReasonCodes.RANKING_FEATURES_UNAVAILABLE,
        data=data,
    )


def emit_forager_feature_unavailable_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_forager_feature_unavailable_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.FORAGER_FEATURE_UNAVAILABLE,
            _bounded_exception_type(exc),
        )


def _emit_forager_eligibility_changed_event_unchecked(
    bot: Any,
    *,
    source: str,
    list_kind: str,
    operation: str,
    changes: dict[str, set[str]],
) -> None:
    if source not in {"config_sources", "live_value"}:
        raise ValueError(f"unsupported forager eligibility source {source!r}")
    if list_kind not in {"approved_coins", "ignored_coins"}:
        raise ValueError(f"unsupported forager eligibility list kind {list_kind!r}")
    if operation not in {"added", "removed"}:
        raise ValueError(f"unsupported forager eligibility operation {operation!r}")
    pside_changes = []
    for pside in ("long", "short"):
        symbols = changes.get(pside)
        if not symbols:
            continue
        ordered_symbols = sorted(str(symbol) for symbol in symbols)
        pside_changes.append(
            {
                "pside": pside,
                "count": len(ordered_symbols),
                "symbols": ordered_symbols[:12],
            }
        )
    if not pside_changes:
        return
    _safe_emit(
        bot,
        EventTypes.FORAGER_ELIGIBILITY_CHANGED,
        level="info",
        component="forager.eligibility",
        tags=(EventTags.FORAGER, EventTags.REFRESH),
        cycle_id=current_live_event_cycle_id(bot),
        status="succeeded",
        reason_code=ReasonCodes.FORAGER_ELIGIBILITY_MEMBERSHIP_CHANGED,
        data={
            "source": source,
            "list_kind": list_kind,
            "operation": operation,
            "changes": pside_changes,
        },
    )


def emit_forager_eligibility_changed_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_forager_eligibility_changed_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.FORAGER_ELIGIBILITY_CHANGED,
            _bounded_exception_type(exc),
        )


_MARKET_COMPATIBILITY_SAMPLE_LIMIT = 12
_MARKET_COMPATIBILITY_SYMBOL_MAX_LEN = 160
_STOCK_PERP_PREFIXES = ("xyz:", "xyz-")
_HIP3_ACCOUNT_MODE_FLUSH_TIMEOUT_S = 0.1


def _bounded_market_symbol_summary(symbols: Any) -> dict[str, Any]:
    raw_symbols = sorted({str(symbol) for symbol in (symbols or []) if symbol})
    safe_symbols = [
        _sanitize_remote_text(
            symbol,
            max_len=_MARKET_COMPATIBILITY_SYMBOL_MAX_LEN,
        )
        for symbol in raw_symbols[:_MARKET_COMPATIBILITY_SAMPLE_LIMIT]
    ]
    return {
        "count": len(raw_symbols),
        "sample": safe_symbols,
        "truncated": len(raw_symbols) > _MARKET_COMPATIBILITY_SAMPLE_LIMIT,
    }


def _flush_live_event_pipeline_after_terminal_emit(bot: Any) -> None:
    pipeline = getattr(bot, "_live_event_pipeline", None)
    flush = getattr(pipeline, "flush", None)
    if not callable(flush):
        return
    try:
        flush(timeout=_HIP3_ACCOUNT_MODE_FLUSH_TIMEOUT_S)
    except Exception as exc:
        logging.debug(
            "[event] terminal market compatibility flush failed: %s",
            _bounded_exception_type(exc),
        )


def _emit_hip3_account_mode_unsupported_event_unchecked(
    bot: Any,
    *,
    account_abstraction: Any,
    action: str,
    approved_symbols: Any,
    position_symbols: Any,
    open_order_symbols: Any,
    isolated_only_symbols: Any,
    live_isolated_symbols: Any,
) -> bool:
    emitted = _safe_emit(
        bot,
        EventTypes.CONFIG_MARKET_COMPATIBILITY,
        level="error",
        component="config.market_compatibility",
        tags=(
            EventTags.MARKET,
            EventTags.ACCOUNT,
            EventTags.MODE,
            EventTags.AVAILABILITY,
        ),
        cycle_id=current_live_event_cycle_id(bot),
        status="failed",
        reason_code=ReasonCodes.CONFIG_HIP3_ACCOUNT_MODE_UNSUPPORTED,
        data={
            "account_abstraction": _sanitize_remote_text(
                account_abstraction or "unknown",
                max_len=96,
            ),
            "action": _sanitize_remote_text(action, max_len=96),
            "approved_symbols": _bounded_market_symbol_summary(approved_symbols),
            "position_symbols": _bounded_market_symbol_summary(position_symbols),
            "open_order_symbols": _bounded_market_symbol_summary(open_order_symbols),
            "isolated_only_symbols": _bounded_market_symbol_summary(
                isolated_only_symbols
            ),
            "live_isolated_symbols": _bounded_market_symbol_summary(
                live_isolated_symbols
            ),
        },
        require_enqueue=True,
    )
    if emitted is not None:
        _flush_live_event_pipeline_after_terminal_emit(bot)
    return emitted is not None


def emit_hip3_account_mode_unsupported_event(
    bot: Any, *args: Any, **kwargs: Any
) -> bool:
    """Best-effort terminal visibility for unsupported Hyperliquid HIP-3 account state."""
    try:
        return _emit_hip3_account_mode_unsupported_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit HIP-3 account-mode compatibility event: %s",
            _bounded_exception_type(exc),
        )
        return False


def _market_compatibility_reason(symbol: str, exchange: str) -> str:
    base = symbol.split("/", 1)[0].casefold()
    if not base.startswith(_STOCK_PERP_PREFIXES):
        return ReasonCodes.CONFIG_MARKET_UNSUPPORTED
    if exchange.casefold() != "hyperliquid":
        return ReasonCodes.CONFIG_STOCK_PERP_WRONG_EXCHANGE
    return ReasonCodes.CONFIG_STOCK_PERP_UNAVAILABLE_MARKET


def _emit_config_market_compatibility_event_unchecked(
    bot: Any,
    *,
    list_kind: str,
    pside: str,
    skipped_symbols: set[str],
) -> bool:
    if list_kind not in {"approved_coins", "ignored_coins"}:
        raise ValueError(f"unsupported configured market list kind {list_kind!r}")
    if pside not in {"long", "short"}:
        raise ValueError(f"unsupported configured market pside {pside!r}")
    symbols = sorted({str(symbol) for symbol in skipped_symbols if symbol})
    if not symbols:
        return False
    safe_symbols = {
        symbol: _sanitize_remote_text(
            symbol,
            max_len=_MARKET_COMPATIBILITY_SYMBOL_MAX_LEN,
        )
        for symbol in symbols
    }
    exchange = str(getattr(bot, "exchange", "") or "")
    by_reason: dict[str, list[str]] = {}
    for symbol in symbols:
        reason_code = _market_compatibility_reason(symbol, exchange)
        by_reason.setdefault(reason_code, []).append(symbol)
    reason_samples = [
        {
            "reason_code": reason_code,
            "count": len(reason_symbols),
            "symbols": [
                safe_symbols[symbol]
                for symbol in reason_symbols[:_MARKET_COMPATIBILITY_SAMPLE_LIMIT]
            ],
            "symbols_truncated": (
                len(reason_symbols) > _MARKET_COMPATIBILITY_SAMPLE_LIMIT
            ),
        }
        for reason_code, reason_symbols in sorted(by_reason.items())
    ]
    event_reason = (
        next(iter(by_reason))
        if len(by_reason) == 1
        else ReasonCodes.CONFIG_MARKET_UNSUPPORTED
    )
    return (
        _safe_emit(
            bot,
            EventTypes.CONFIG_MARKET_COMPATIBILITY,
            level="info",
            component="config.market_compatibility",
            tags=(EventTags.MARKET, EventTags.AVAILABILITY),
            cycle_id=current_live_event_cycle_id(bot),
            pside=pside,
            status="degraded" if list_kind == "approved_coins" else "skipped",
            reason_code=event_reason,
            data={
                "list_kind": list_kind,
                "skipped_count": len(symbols),
                "skipped_symbols": [
                    safe_symbols[symbol]
                    for symbol in symbols[:_MARKET_COMPATIBILITY_SAMPLE_LIMIT]
                ],
                "skipped_symbols_truncated": (
                    len(symbols) > _MARKET_COMPATIBILITY_SAMPLE_LIMIT
                ),
                "reason_counts": {
                    reason_code: len(reason_symbols)
                    for reason_code, reason_symbols in sorted(by_reason.items())
                },
                "reason_samples": reason_samples,
            },
            require_enqueue=True,
        )
        is not None
    )


def emit_config_market_compatibility_event(bot: Any, *args: Any, **kwargs: Any) -> bool:
    """Best-effort visibility for configured symbols skipped before eligibility."""
    try:
        return _emit_config_market_compatibility_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.CONFIG_MARKET_COMPATIBILITY,
            _bounded_exception_type(exc),
        )
        return False


def _emit_isolated_only_market_blocked_event_unchecked(
    bot: Any,
    *,
    pside: str,
    blocked_symbols: set[str],
) -> bool:
    if pside not in {"long", "short"}:
        raise ValueError(f"unsupported configured market pside {pside!r}")
    symbols = sorted({str(symbol) for symbol in blocked_symbols if symbol})
    if not symbols:
        return False
    safe_symbols = {
        symbol: _sanitize_remote_text(
            symbol,
            max_len=_MARKET_COMPATIBILITY_SYMBOL_MAX_LEN,
        )
        for symbol in symbols
    }
    return (
        _safe_emit(
            bot,
            EventTypes.CONFIG_MARKET_COMPATIBILITY,
            level="info",
            component="config.market_compatibility",
            tags=(EventTags.MARKET, EventTags.MODE, EventTags.AVAILABILITY),
            cycle_id=current_live_event_cycle_id(bot),
            pside=pside,
            status="degraded",
            reason_code=ReasonCodes.CONFIG_ISOLATED_ONLY_MARKET_BLOCKED,
            data={
                "action": "initial_entries_blocked",
                "margin_mode_preference": "cross",
                "capability": "isolated_only",
                "blocked_count": len(symbols),
                "blocked_symbols": [
                    safe_symbols[symbol]
                    for symbol in symbols[:_MARKET_COMPATIBILITY_SAMPLE_LIMIT]
                ],
                "blocked_symbols_truncated": (
                    len(symbols) > _MARKET_COMPATIBILITY_SAMPLE_LIMIT
                ),
            },
            require_enqueue=True,
        )
        is not None
    )


def emit_isolated_only_market_blocked_event(
    bot: Any, *args: Any, **kwargs: Any
) -> bool:
    """Best-effort visibility for isolated-only symbols blocked from new entries."""
    try:
        return _emit_isolated_only_market_blocked_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit isolated-only market compatibility event: %s",
            _bounded_exception_type(exc),
        )
        return False


def _emit_forager_selection_event_unchecked(
    bot: Any,
    *,
    pside: str,
    candidate_count: int,
    eligible_count: int,
    selected_symbols: list[str] | tuple[str, ...],
    slots_open: bool,
    max_n_positions: int | None,
    volatility_drop_pct: float | None,
    max_age_ms: int | None,
    fetch_budget: int | None,
    incumbent_symbols: list[str] | tuple[str, ...] | None = None,
    slots_to_fill: int | None = None,
    score_hysteresis_margin: float | None = None,
    top_scores: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    hysteresis_event_count: int = 0,
    source: str = "python_filter",
    feature_unavailable_count: int = 0,
    volatility_dropped_count: int = 0,
    reason_code: str = "selected",
    status: str = "succeeded",
    ranking_required: bool | None = None,
    excluded_candidates: list[dict[str, str]] | None = None,
    deferral_reason: str | None = None,
    persistent_exclusions: list[dict[str, str]] | None = None,
    entry_stall_ms: int = 0,
    level: str = "info",
) -> None:
    selected = [str(symbol) for symbol in selected_symbols or []]
    incumbent = [str(symbol) for symbol in incumbent_symbols or []]
    data: dict[str, Any] = {
        "candidate_count": int(candidate_count),
        "eligible_count": int(eligible_count),
        "selected_count": len(selected),
        "selected_symbols": selected[:12],
        "incumbent_count": len(incumbent),
        "incumbent_symbols": incumbent[:12],
        "slots_open": bool(slots_open),
        "max_n_positions": (
            int(max_n_positions) if max_n_positions is not None else None
        ),
        "slots_to_fill": int(slots_to_fill) if slots_to_fill is not None else None,
        "volatility_drop_pct": (
            float(volatility_drop_pct) if volatility_drop_pct is not None else None
        ),
        "score_hysteresis_margin": (
            float(score_hysteresis_margin) if score_hysteresis_margin is not None else None
        ),
        "max_age_ms": int(max_age_ms) if max_age_ms is not None else None,
        "fetch_budget": int(fetch_budget) if fetch_budget is not None else None,
        "source": str(source),
        "feature_unavailable_count": int(feature_unavailable_count),
        "volatility_dropped_count": int(volatility_dropped_count),
        "hysteresis_event_count": int(hysteresis_event_count),
        "top_scores": _forager_top_score_sample(top_scores),
    }
    if ranking_required is not None:
        data.update(
            ranking_required=ranking_required,
            excluded_candidates=(excluded_candidates or [])[:12],
            deferral_reason=deferral_reason,
            persistent_exclusions=(persistent_exclusions or [])[:12],
            entry_stall_ms=entry_stall_ms,
        )
    if live_event_debug_profile_enabled(bot, "forager"):
        data["debug"] = _forager_debug_payload(data)
        data["debug_profile"] = "forager"
    _safe_emit(
        bot,
        EventTypes.FORAGER_SELECTION,
        level=level,
        component="forager.selection",
        tags=(EventTags.FORAGER, EventTags.SELECTION),
        cycle_id=current_live_event_cycle_id(bot),
        pside=str(pside),
        status=status,
        reason_code=reason_code,
        data=data,
    )


def emit_forager_selection_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_forager_selection_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.FORAGER_SELECTION,
            _bounded_exception_type(exc),
        )


def _emit_candle_tail_projected_event_unchecked(
    bot: Any,
    *,
    symbol: str,
    context: dict[str, Any] | None,
    reason_code: str = ReasonCodes.OPEN_TAIL_PROJECTION,
    pside: str | None = None,
    status: str = "recovered",
) -> None:
    ctx = dict(context or {})
    data: dict[str, Any] = {"timeframe": str(ctx.get("timeframe") or "1m")}
    for key in (
        "latest_expected_ts",
        "last_cached_ts",
        "tail_gap_age_ms",
        "tail_gap_candles",
        "missing_candles",
        "max_tail_gap_ms",
        "consecutive_uses",
    ):
        value = _safe_int(ctx.get(key))
        if value is not None:
            data[key] = value
    consumer = ctx.get("consumer")
    if consumer is not None:
        data["consumer"] = str(consumer)
    reason = ctx.get("reason")
    if reason is not None:
        data["projection_reason"] = str(reason)
    if live_event_debug_profile_enabled(bot, "candles"):
        data["debug_profile"] = "candles"
        data["debug"] = _candle_debug_payload(data, context=ctx)
    _safe_emit(
        bot,
        EventTypes.CANDLE_TAIL_PROJECTED,
        level="debug",
        component="candle.tail_projection",
        tags=(
            (EventTags.CANDLE, EventTags.TAIL, EventTags.TRAILING)
            if data.get("consumer") == "trailing_extrema"
            else (EventTags.CANDLE, EventTags.TAIL, EventTags.EMA)
        ),
        cycle_id=current_live_event_cycle_id(bot),
        symbol=str(symbol),
        pside=str(pside) if pside is not None else None,
        status=str(status),
        reason_code=str(reason_code),
        data=data,
    )


def emit_candle_tail_projected_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_candle_tail_projected_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.CANDLE_TAIL_PROJECTED,
            _bounded_exception_type(exc),
        )


def _missing_span_preview(
    spans: Any,
    *,
    timeframe_ms: int,
    limit: int = 3,
) -> list[dict[str, int]]:
    preview: list[dict[str, int]] = []
    try:
        iterable = list(spans or [])
    except TypeError:
        iterable = []
    step_ms = max(1, int(timeframe_ms or 1))
    for item in iterable[: max(0, int(limit))]:
        try:
            start_ts, end_ts = item
        except Exception:
            continue
        start_int = _safe_int(start_ts)
        end_int = _safe_int(end_ts)
        if start_int is None or end_int is None:
            continue
        preview.append(
            {
                "start_ts": int(start_int),
                "end_ts": int(end_int),
                "candles": int(max(0, (int(end_int) - int(start_int)) // step_ms) + 1),
            }
        )
    return preview


def _timeframe_ms(timeframe: str) -> int:
    text = str(timeframe or "1m").strip().lower()
    try:
        unit = text[-1]
        value = int(float(text[:-1] or "1"))
    except Exception:
        return 60_000
    if unit == "s":
        return max(1, value * 1_000)
    if unit == "m":
        return max(1, value * 60_000)
    if unit == "h":
        return max(1, value * 3_600_000)
    if unit == "d":
        return max(1, value * 86_400_000)
    return 60_000


def _emit_candle_coverage_checked_event_unchecked(
    bot: Any,
    *,
    symbol: str,
    timeframe: str,
    start_ts: int,
    end_ts: int,
    report: dict[str, Any] | None,
    context: str = "required_disk_audit",
    required: bool = True,
    level_override: str | None = None,
    status_override: str | None = None,
    transition: str | None = None,
    suppressed_audits: int | None = None,
) -> None:
    report_in = dict(report or {})
    tf = str(report_in.get("timeframe") or timeframe or "1m")
    ok = bool(report_in.get("ok", False))
    missing_spans = report_in.get("missing_spans") or []
    try:
        missing_span_count = len(missing_spans)
    except Exception:
        missing_span_count = 0
    tf_ms = _timeframe_ms(tf)
    data: dict[str, Any] = {
        "context": str(context),
        "timeframe": tf,
        "required": bool(required),
        "coverage_ok": ok,
        "missing_span_count": int(missing_span_count),
        "missing_spans_preview": _missing_span_preview(
            missing_spans,
            timeframe_ms=tf_ms,
        ),
    }
    if transition is not None:
        data["transition"] = str(transition)
    if suppressed_audits is not None:
        safe_suppressed = _safe_int(suppressed_audits)
        if safe_suppressed is not None:
            data["suppressed_audits"] = int(max(0, safe_suppressed))
    for key, value in (
        ("start_ts", start_ts),
        ("end_ts", end_ts),
        ("raw_missing_candles", report_in.get("raw_missing_candles")),
        ("verified_no_trade_missing_candles", report_in.get("verified_no_trade_missing_candles")),
        ("missing_candles", report_in.get("missing_candles")),
        ("loaded_rows", report_in.get("loaded_rows")),
    ):
        safe = _safe_int(value)
        if safe is not None:
            data[key] = int(safe)
    if live_event_debug_profile_enabled(bot, "candles"):
        data["debug_profile"] = "candles"
        data["debug"] = _candle_debug_payload(
            data,
            report=report_in,
            timeframe_ms=tf_ms,
        )
    level = (
        level_override
        if level_override in _LIVE_EVENT_LEVELS
        else ("debug" if ok or not required else "warning")
    )
    status = (
        status_override
        if status_override is not None
        else ("succeeded" if ok else ("degraded" if required else "skipped"))
    )
    _safe_emit(
        bot,
        EventTypes.CANDLE_COVERAGE_CHECKED,
        level=level,
        component="candle.coverage",
        tags=(EventTags.CANDLE, EventTags.COVERAGE, EventTags.CACHE),
        cycle_id=current_live_event_cycle_id(bot),
        symbol=str(symbol),
        status=status,
        reason_code=ReasonCodes.REQUIRED_CANDLE_DISK_COVERAGE,
        data=data,
    )


def emit_candle_coverage_checked_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_candle_coverage_checked_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.CANDLE_COVERAGE_CHECKED,
            _bounded_exception_type(exc),
        )


def _reason_counts(data: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for key, value in dict(data or {}).items():
        count = _safe_int(value)
        if count is not None:
            out[str(key)] = int(count)
    return dict(sorted(out.items()))


def _cache_debug_payload(
    payload: dict[str, Any],
    *,
    data: dict[str, Any],
    event_kind: str,
    limit: int = 32,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "event_kind": str(event_kind),
        "payload_keys": sorted(str(key) for key in payload)[:limit],
        "data_keys": sorted(str(key) for key in data)[:limit],
    }
    numeric_keys: list[str] = []
    nonzero_numeric_keys: list[str] = []
    for key in sorted(data):
        parsed = _safe_int(data.get(key))
        if parsed is None:
            continue
        numeric_keys.append(str(key))
        if parsed != 0:
            nonzero_numeric_keys.append(str(key))
    if numeric_keys:
        out["numeric_keys"] = numeric_keys[:limit]
    if nonzero_numeric_keys:
        out["nonzero_numeric_keys"] = nonzero_numeric_keys[:limit]
    source_days = data.get("source_days")
    if isinstance(source_days, dict) and source_days:
        out["source_day_sources"] = sorted(str(key) for key in source_days)[:limit]
        out["source_day_total"] = int(
            sum(
                int(value)
                for value in source_days.values()
                if _safe_int(value) is not None
            )
        )
    reason_counts = data.get("reason_counts")
    if isinstance(reason_counts, dict) and reason_counts:
        out["reason_count_keys"] = sorted(str(key) for key in reason_counts)[:limit]
        out["reason_count_total"] = int(
            sum(
                int(value)
                for value in reason_counts.values()
                if _safe_int(value) is not None
            )
        )
    return {key: value for key, value in out.items() if value not in (None, {}, [])}


def _emit_cache_load_completed_event_unchecked(
    bot: Any,
    payload: dict[str, Any],
) -> None:
    data_in = dict(payload or {})
    symbol = data_in.get("symbol")
    timeframe = str(data_in.get("timeframe") or data_in.get("tf") or "1m")
    data: dict[str, Any] = {"timeframe": timeframe}
    for key in (
        "start_ts",
        "end_ts",
        "loaded_rows",
        "loaded_start_ts",
        "loaded_end_ts",
        "days",
        "primary_days",
        "legacy_days",
        "merged_days",
        "elapsed_ms",
        "suppressed_count",
    ):
        value = _safe_int(data_in.get(key))
        if value is not None:
            data[key] = value
    source_days = data_in.get("source_days")
    if isinstance(source_days, dict):
        clean_source_days: dict[str, int] = {}
        for key, value in source_days.items():
            count = _safe_int(value)
            if count is not None:
                clean_source_days[str(key)] = int(count)
        if clean_source_days:
            data["source_days"] = dict(sorted(clean_source_days.items()))
    if live_event_debug_profile_enabled(bot, "cache"):
        data["debug_profile"] = "cache"
        data["debug"] = _cache_debug_payload(
            data_in,
            data=data,
            event_kind="load_completed",
        )
    _safe_emit(
        bot,
        EventTypes.CACHE_LOAD_COMPLETED,
        level="debug",
        component="cache.candles",
        tags=(EventTags.CACHE, EventTags.CANDLE, EventTags.LOAD),
        cycle_id=current_live_event_cycle_id(bot),
        symbol=str(symbol) if symbol is not None else None,
        status="succeeded",
        reason_code=ReasonCodes.CANDLE_DISK_LOAD_COMPLETED,
        data=data,
    )


def emit_cache_load_completed_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_cache_load_completed_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.CACHE_LOAD_COMPLETED,
            _bounded_exception_type(exc),
        )


def _emit_candle_ohlc_envelope_repaired_event_unchecked(
    bot: Any,
    payload: dict[str, Any],
) -> None:
    data_in = dict(payload or {})
    source = str(data_in.get("source") or "rest")
    count = _safe_int(data_in.get("count")) or 0
    if count <= 0:
        return
    try:
        max_rel_diff = float(data_in.get("max_rel_diff") or 0.0)
        if not math.isfinite(max_rel_diff) or max_rel_diff < 0.0:
            max_rel_diff = 0.0
    except (TypeError, ValueError):
        max_rel_diff = 0.0
    raw_samples = data_in.get("sample_symbols") or ()
    sample_symbols = sorted(
        {str(sym) for sym in raw_samples if sym}
    )[:3]
    data: dict[str, Any] = {
        "source": source,
        "count": int(count),
        "max_rel_diff": float(max_rel_diff),
        "sample_symbols": sample_symbols,
    }
    _safe_emit(
        bot,
        EventTypes.CANDLE_OHLC_ENVELOPE_REPAIRED,
        level="debug",
        component="candles.ingress",
        tags=(EventTags.CANDLE,),
        cycle_id=current_live_event_cycle_id(bot),
        symbol=sample_symbols[0] if len(sample_symbols) == 1 else None,
        status="repaired",
        reason_code=ReasonCodes.OHLC_ENVELOPE_REPAIRED,
        data=data,
    )


def emit_candle_ohlc_envelope_repaired_event(
    bot: Any, *args: Any, **kwargs: Any
) -> None:
    try:
        _emit_candle_ohlc_envelope_repaired_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.CANDLE_OHLC_ENVELOPE_REPAIRED,
            _bounded_exception_type(exc),
        )


def emit_candle_index_write_contended_event(
    bot: Any, payload: Mapping[str, Any]
) -> None:
    """Emit bounded structured telemetry when candle index publication is skipped on lock contention."""
    try:
        data = dict(payload or {})
        symbol = str(data.get("symbol") or "").strip()[:64] or None
        timeframe = str(data.get("timeframe") or "1m").strip()[:16] or "1m"
        operation = str(data.get("operation") or "save_index").strip()[:48] or "save_index"
        error_type = str(data.get("error_type") or "LockException").strip()[:64] or "LockException"
        _safe_emit(
            bot,
            EventTypes.CACHE_FLUSH_COMPLETED,
            level="warning",
            component="candles.cache",
            tags=(EventTags.CACHE, EventTags.CANDLE, EventTags.DEGRADED),
            cycle_id=current_live_event_cycle_id(bot),
            symbol=symbol,
            status="deferred",
            reason_code=ReasonCodes.CANDLE_INDEX_WRITE_CONTENDED,
            data={
                "timeframe": timeframe,
                "operation": operation,
                "error_type": error_type,
                "index_skipped": True,
            },
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.CACHE_FLUSH_COMPLETED,
            _bounded_exception_type(exc),
        )


def emit_transient_exchange_error_escalated_event(
    bot: Any,
    *,
    surface: str,
    error_type: str,
    retry_count: int,
    max_retries: int,
) -> bool:
    """Emit bounded structured telemetry when bounded transient read ExchangeError retries exhaust."""
    try:
        surf = str(surface or "unknown")[:48]
        err = str(error_type or "ExchangeError")[:64]
        return bool(
            _safe_emit(
                bot,
                EventTypes.RISK_INPUT_STATUS,
                level="error",
                component="hsl.owner",
                tags=(EventTags.RISK, EventTags.UNAVAILABLE),
                cycle_id=current_live_event_cycle_id(bot),
                status="failed",
                reason_code=ReasonCodes.TRANSIENT_EXCHANGE_ERROR_RETRY_EXHAUSTED,
                message=(
                    f"transient exchange error persisted after {int(retry_count)} failures; "
                    f"escalating (surface={surf}, error_type={err})"
                ),
                data={
                    "surface": surf,
                    "category": "exchange_error",
                    "error_type": err,
                    "retry_count": int(retry_count),
                    "max_retries": int(max_retries),
                },
            )
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.RISK_INPUT_STATUS,
            _bounded_exception_type(exc),
        )
        return False


def _emit_cache_flush_completed_event_unchecked(
    bot: Any,
    payload: dict[str, Any],
) -> None:
    data_in = dict(payload or {})
    symbol = data_in.get("symbol")
    timeframe = str(data_in.get("timeframe") or data_in.get("tf") or "1m")
    data: dict[str, Any] = {"timeframe": timeframe}
    for key in (
        "persisted_rows",
        "persisted_start_ts",
        "persisted_end_ts",
        "suppressed_count",
        "suppressed_rows",
    ):
        value = _safe_int(data_in.get(key))
        if value is not None:
            data[key] = value
    if live_event_debug_profile_enabled(bot, "cache"):
        data["debug_profile"] = "cache"
        data["debug"] = _cache_debug_payload(
            data_in,
            data=data,
            event_kind="flush_completed",
        )
    _safe_emit(
        bot,
        EventTypes.CACHE_FLUSH_COMPLETED,
        level="debug",
        component="cache.candles",
        tags=(EventTags.CACHE, EventTags.CANDLE, EventTags.FLUSH),
        cycle_id=current_live_event_cycle_id(bot),
        symbol=str(symbol) if symbol is not None else None,
        status="succeeded",
        reason_code=ReasonCodes.CANDLE_DISK_FLUSH_COMPLETED,
        data=data,
    )


def emit_cache_flush_completed_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_cache_flush_completed_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.CACHE_FLUSH_COMPLETED,
            _bounded_exception_type(exc),
        )


def _emit_cache_warmup_decision_event_unchecked(
    bot: Any,
    *,
    context: str,
    timeframe: str = "1m",
    symbol_count: int,
    reused_count: int,
    cold_count: int,
    reason_counts: dict[str, int] | None = None,
    elapsed_ms: int | None = None,
    concurrency: int | None = None,
    ttl_ms: int | None = None,
    window_min_candles: int | None = None,
    window_max_candles: int | None = None,
) -> None:
    reused = max(0, int(reused_count))
    cold = max(0, int(cold_count))
    data: dict[str, Any] = {
        "context": str(context),
        "timeframe": str(timeframe or "1m"),
        "symbol_count": max(0, int(symbol_count)),
        "reused_count": reused,
        "cold_count": cold,
        "cold_path_required": cold > 0,
        "reason_counts": _reason_counts(reason_counts),
    }
    for key, value in (
        ("elapsed_ms", elapsed_ms),
        ("concurrency", concurrency),
        ("ttl_ms", ttl_ms),
        ("window_min_candles", window_min_candles),
        ("window_max_candles", window_max_candles),
    ):
        safe = _safe_int(value)
        if safe is not None:
            data[key] = safe
    if live_event_debug_profile_enabled(bot, "cache"):
        data["debug_profile"] = "cache"
        data["debug"] = _cache_debug_payload(
            {},
            data=data,
            event_kind="warmup_decision",
        )
    _safe_emit(
        bot,
        EventTypes.CACHE_WARMUP_DECISION,
        level="debug",
        component="cache.warmup",
        tags=(EventTags.CACHE, EventTags.WARMUP, EventTags.CANDLE),
        cycle_id=current_live_event_cycle_id(bot),
        status="succeeded",
        reason_code=ReasonCodes.WARMUP_CACHE_DECISION,
        data=data,
    )


def emit_cache_warmup_decision_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_cache_warmup_decision_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.CACHE_WARMUP_DECISION,
            _bounded_exception_type(exc),
        )


def _mode_counts(modes: dict[str, dict[str, str]] | None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for symbol_modes in (modes or {}).values():
        if not isinstance(symbol_modes, dict):
            continue
        for mode in symbol_modes.values():
            key = str(mode or "")
            if not key:
                continue
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _emit_ema_bundle_started_event_unchecked(
    bot: Any,
    *,
    symbols: list[str] | tuple[str, ...],
    modes: dict[str, dict[str, str]] | None = None,
) -> None:
    _safe_emit(
        bot,
        EventTypes.EMA_BUNDLE_STARTED,
        level="debug",
        component="ema.bundle",
        tags=(EventTags.EMA, EventTags.BUNDLE),
        cycle_id=current_live_event_cycle_id(bot),
        status="started",
        reason_code="orchestrator_ema_bundle",
        data={
            "symbol_count": len(symbols or []),
            "symbols": _symbol_sample(symbols or ()),
            "mode_counts": _mode_counts(modes),
        },
    )


def emit_ema_bundle_started_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_ema_bundle_started_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s error_type=%s",
            EventTypes.EMA_BUNDLE_STARTED,
            _bounded_exception_type(exc),
        )


def _emit_ema_bundle_completed_event_unchecked(
    bot: Any,
    *,
    symbols: list[str] | tuple[str, ...],
    m1_close_emas: dict[str, dict[float, float]],
    m1_volume_emas: dict[str, dict[float, float]],
    m1_log_range_emas: dict[str, dict[float, float]],
    h1_log_range_emas: dict[str, dict[float, float]],
    cache_only_symbols: set[str] | None = None,
    projection_contexts: dict[str, dict] | None = None,
    timings: dict | None = None,
) -> None:
    _safe_emit(
        bot,
        EventTypes.EMA_BUNDLE_COMPLETED,
        level="debug",
        component="ema.bundle",
        tags=(EventTags.EMA, EventTags.BUNDLE),
        cycle_id=current_live_event_cycle_id(bot),
        status="succeeded",
        data={
            **({"timings": timings} if timings is not None else {}),
            "symbol_count": len(symbols or []),
            "cache_only": _symbol_sample(cache_only_symbols or set()),
            "projection_contexts": _symbol_sample((projection_contexts or {}).keys()),
            "m1_close": _ema_map_summary(m1_close_emas),
            "m1_volume": _ema_map_summary(m1_volume_emas),
            "m1_log_range": _ema_map_summary(m1_log_range_emas),
            "h1_log_range": _ema_map_summary(h1_log_range_emas),
        },
    )


def emit_ema_bundle_completed_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_ema_bundle_completed_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s error_type=%s",
            EventTypes.EMA_BUNDLE_COMPLETED,
            _bounded_exception_type(exc),
        )


def _console_sink_error_count(bot: Any) -> int | None:
    pipeline = getattr(bot, "_live_event_pipeline", None)
    counters = getattr(pipeline, "sink_error_counters", None)
    if not isinstance(counters, Mapping):
        return None
    try:
        return int(counters.get("console", 0) or 0)
    except (TypeError, ValueError):
        return None


def _emit_ema_warning_event_delivery(
    bot: Any, event_type: str, **kwargs: Any
) -> tuple[bool, bool]:
    console_errors_before = _console_sink_error_count(bot)
    emitted = bot._emit_live_event(
        event_type,
        require_enqueue=True,
        defer_sync_sinks_until_enqueued=True,
        **kwargs,
    )
    enqueued = emitted is not None
    console_errors_after = _console_sink_error_count(bot)
    console_ok = enqueued and (
        console_errors_before is None
        or console_errors_after is None
        or console_errors_after == console_errors_before
    )
    return enqueued, console_ok


def _emit_ema_warning_event(bot: Any, event_type: str, **kwargs: Any) -> bool:
    enqueued, console_ok = _emit_ema_warning_event_delivery(
        bot, event_type, **kwargs
    )
    return bool(enqueued and console_ok)


def _emit_ema_fallback_used_event_unchecked(
    bot: Any,
    *,
    close_ema_recoveries: dict[str, list[tuple[float, int]]] | None = None,
    close_ema_fallbacks: (
        dict[str, list[tuple[float, int, int, str, str]]] | None
    ) = None,
    forager_cached_ema_fallbacks: dict[str, list[tuple[str, float, int]]] | None = None,
    held_hour_rollups: dict[str, tuple[int, int]] | None = None,
) -> bool:
    recovered_count = sum(len(items) for items in (close_ema_recoveries or {}).values())
    close_fallback_count = sum(
        len(items) for items in (close_ema_fallbacks or {}).values()
    )
    forager_count = sum(
        len(items) for items in (forager_cached_ema_fallbacks or {}).values()
    )
    previous = getattr(bot, "_held_hour_rollup_counts", {})
    counts = {}
    samples = []
    for symbol, (hour, age) in sorted((held_hour_rollups or {}).items()):
        last_hour, last_count = previous.get(symbol, (None, 0))
        consecutive = last_count + 1 if last_hour == hour else 1
        counts[symbol] = (hour, consecutive)
        if len(samples) < 12:
            samples.append({
                "symbol": _safe_ema_symbol(symbol),
                "hour_open_ms": hour,
                "age_ms": age,
                "consecutive": consecutive,
            })
    if counts or previous:
        bot._held_hour_rollup_counts = counts
    if not (recovered_count or close_fallback_count or forager_count or counts):
        return False
    extra = {}
    if counts:
        extra["held_hour_rollups"] = {
            "count": len(counts),
            "source": "observed_minutes",
            "reason": "native_hour_tail_missing",
            "sample": samples,
        }
    level = "warning" if close_fallback_count else "debug"
    return _emit_ema_warning_event(
        bot,
        EventTypes.EMA_FALLBACK_USED,
        level=level,
        component="ema.bundle",
        tags=(EventTags.EMA, EventTags.FALLBACK),
        cycle_id=current_live_event_cycle_id(bot),
        status="recovered",
        reason_code=ReasonCodes.EMA_FALLBACK_USED,
        data={
            **extra,
            "close_recovered_count": int(recovered_count),
            "close_recovered_symbols": _ema_symbol_sample(
                (close_ema_recoveries or {}).keys()
            ),
            "close_fallback_count": int(close_fallback_count),
            "close_fallback_symbols": _ema_symbol_sample(
                (close_ema_fallbacks or {}).keys()
            ),
            "forager_cached_fallback_count": int(forager_count),
            "forager_cached_fallback_symbols": _ema_symbol_sample(
                (forager_cached_ema_fallbacks or {}).keys()
            ),
            "examples": {
                "close_recovered": _fallback_examples(close_ema_recoveries),
                "close_fallback": _fallback_examples(close_ema_fallbacks),
                "forager_cached": _fallback_examples(forager_cached_ema_fallbacks),
            },
        },
    )


def emit_ema_fallback_used_event(bot: Any, *args: Any, **kwargs: Any) -> bool:
    try:
        return _emit_ema_fallback_used_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s error_type=%s",
            EventTypes.EMA_FALLBACK_USED,
            _bounded_exception_type(exc),
        )
        return False


FLAT_CANDIDATE_EMA_UNAVAILABLE_REMINDER_SECONDS = 30 * 60.0
_FLAT_CANDIDATE_EMA_UNAVAILABLE_REASONS = frozenset(
    (
        "cache_only_fetch_failed",
        "candidate_required_ema_unavailable",
        "never_fetched_cache_only",
        "missing_volume",
        "missing_log_range",
        "missing_volume+missing_log_range",
        "incomplete",
    )
)
_EMA_UNAVAILABLE_TRANSITIONS = frozenset(
    ("entered", "changed", "reminder", "cleared", "retired")
)


@dataclass(frozen=True)
class EmaUnavailableEmissionItem:
    optional_ema_drops: dict[tuple[str, str, str], list[tuple[str, float]]]
    candidate_ema_unavailable_details: dict[str, list[tuple]]
    ema_unavailable_reasons: dict[str, list[str]]
    is_flat_candidate: bool = False
    transition: str | None = None
    cleared_symbols: tuple[str, ...] = ()
    suppressed_cycles: int = 0


@dataclass(frozen=True)
class EmaUnavailableEmissionPlan:
    emit: bool
    suppressed: bool
    transition: str | None = None
    cleared_symbols: tuple[str, ...] = ()
    suppressed_cycles: int = 0
    next_state: dict[str, Any] | None = None
    emissions: tuple[EmaUnavailableEmissionItem, ...] = ()


def plan_ema_unavailable_emission(
    bot: Any,
    *,
    optional_ema_drops: (
        dict[tuple[str, str, str], list[tuple[str, float]]] | None
    ) = None,
    candidate_ema_unavailable_details: dict[str, list[tuple]] | None = None,
    ema_unavailable_reasons: dict[str, list[str]] | None = None,
    flat_candidate_symbols: AbstractSet[str] = frozenset(),
    managed_symbols: AbstractSet[str] = frozenset(),
    evaluated_symbols: AbstractSet[str] | None = None,
    now: float | None = None,
    reminder_seconds: float = FLAT_CANDIDATE_EMA_UNAVAILABLE_REMINDER_SECONDS,
) -> EmaUnavailableEmissionPlan:
    """Throttle unchanged flat-candidate EMA unavailability independently of managed diagnostics."""
    current_now = monotonic() if now is None else float(now)
    candidate_details = candidate_ema_unavailable_details or {}
    unavailable_reasons = ema_unavailable_reasons or {}
    optional_drops = optional_ema_drops or {}
    managed_set = set(managed_symbols)
    flat_set = set(flat_candidate_symbols) - managed_set
    safe_flat_set = {_safe_ema_symbol(sym) for sym in flat_set}
    safe_evaluated_flat_set = (
        safe_flat_set
        if evaluated_symbols is None
        else {_safe_ema_symbol(sym) for sym in (set(evaluated_symbols) & flat_set)}
    )

    non_flat_candidate_details: dict[str, list[tuple]] = {}
    flat_candidate_details: dict[str, list[tuple]] = {}
    flat_candidate_entries: set[
        tuple[str, str, str, tuple[str, ...], tuple[float, ...]]
    ] = set()
    all_unavailable_syms: set[str] = set()

    for reason, items in candidate_details.items():
        if not items:
            continue
        reason_is_flat = str(reason) in _FLAT_CANDIDATE_EMA_UNAVAILABLE_REASONS
        for item in items:
            raw_sym = (
                item[0]
                if isinstance(item, (list, tuple)) and len(item) >= 1
                else item
            )
            sym, error_type, ema_types, spans = _candidate_detail_tuple(item)
            all_unavailable_syms.add(sym)
            if (
                not reason_is_flat
                or raw_sym in managed_set
                or raw_sym not in flat_set
            ):
                non_flat_candidate_details.setdefault(reason, []).append(item)
            else:
                flat_candidate_details.setdefault(reason, []).append(item)
                flat_candidate_entries.add(
                    (_safe_ema_reason_code(reason), sym, error_type, ema_types, spans)
                )

    non_flat_unavailable_reasons: dict[str, list[str]] = {}
    flat_unavailable_reasons: dict[str, list[str]] = {}
    flat_reason_entries: dict[str, set[str]] = {}
    for reason, syms in unavailable_reasons.items():
        if not syms:
            continue
        reason_is_flat = str(reason) in _FLAT_CANDIDATE_EMA_UNAVAILABLE_REASONS
        for raw_sym in syms:
            safe_sym = _safe_ema_symbol(raw_sym)
            all_unavailable_syms.add(safe_sym)
            if (
                not reason_is_flat
                or raw_sym in managed_set
                or raw_sym not in flat_set
            ):
                non_flat_unavailable_reasons.setdefault(reason, []).append(raw_sym)
            else:
                flat_unavailable_reasons.setdefault(reason, []).append(raw_sym)
                flat_reason_entries.setdefault(_safe_ema_reason_code(reason), set()).add(
                    safe_sym
                )

    non_flat_optional_drops: dict[tuple[str, str, str], list[tuple[str, float]]] = {}
    flat_optional_drops: dict[tuple[str, str, str], list[tuple[str, float]]] = {}
    flat_optional_entries: dict[tuple[str, str, str], set[tuple[str, float]]] = {}
    for key, items in optional_drops.items():
        if not items:
            continue
        ema_type, drop_reason, error_type = key
        for raw_sym, raw_span in items:
            if raw_sym in managed_set or raw_sym not in flat_set:
                non_flat_optional_drops.setdefault(key, []).append((raw_sym, raw_span))
            else:
                flat_optional_drops.setdefault(key, []).append((raw_sym, raw_span))
                span = _safe_finite_float(raw_span)
                if span is not None:
                    flat_optional_entries.setdefault(
                        (
                            str(ema_type),
                            _safe_ema_reason_code(drop_reason),
                            _safe_ema_error_type(error_type),
                        ),
                        set(),
                    ).add((_safe_ema_symbol(raw_sym), span))

    non_flat_item = (
        EmaUnavailableEmissionItem(
            optional_ema_drops=non_flat_optional_drops,
            candidate_ema_unavailable_details=non_flat_candidate_details,
            ema_unavailable_reasons=non_flat_unavailable_reasons,
            is_flat_candidate=False,
            transition=None,
        )
        if (
            non_flat_optional_drops
            or non_flat_candidate_details
            or non_flat_unavailable_reasons
        )
        else None
    )

    flat_candidate_sig = tuple(sorted(flat_candidate_entries))
    flat_candidate_syms = tuple(sorted({entry[1] for entry in flat_candidate_sig}))
    flat_reason_sig = tuple(
        sorted(
            (reason, tuple(sorted(syms)))
            for reason, syms in flat_reason_entries.items()
            if syms
        )
    )
    flat_optional_sig = tuple(
        sorted(
            (key, tuple(sorted(items)))
            for key, items in flat_optional_entries.items()
            if items
        )
    )
    flat_debug_sig = (
        (flat_reason_sig, flat_optional_sig)
        if (flat_reason_sig or flat_optional_sig)
        else ()
    )

    raw_state = getattr(bot, "_flat_candidate_ema_unavailable_state", None)
    state = raw_state if isinstance(raw_state, dict) else {}
    prev_candidate_sig = tuple(state.get("candidate_sig") or ())
    prev_candidate_syms = tuple(state.get("candidate_symbols") or ())
    prev_outstanding_syms = tuple(
        state.get("outstanding_symbols") or prev_candidate_syms
    )
    prev_recovered_syms = tuple(state.get("recovered_symbols") or ())
    prev_emitted_at = state.get("last_emitted_at")
    prev_suppressed = int(state.get("suppressed_cycles") or 0)
    prev_debug_sig = state.get("debug_sig") or ()
    prev_debug_emitted_at = state.get("debug_emitted_at")
    prev_published_unavail_tuple = tuple(
        state.get("published_unavailable_symbols") or prev_outstanding_syms
    )
    safe_managed_set = {_safe_ema_symbol(sym) for sym in managed_set}
    prev_non_flat_syms = {
        _safe_ema_symbol(sym)
        for sym in (
            getattr(bot, "_managed_ema_unavailable_symbols", set()) or set()
        )
    } | {
        _safe_ema_symbol(sym)
        for sym in (
            getattr(bot, "_held_post_prep_ema_unavailable_symbols", set()) or set()
        )
    }
    non_flat_syms: set[str] = set()
    if non_flat_item is not None:
        for items in non_flat_item.candidate_ema_unavailable_details.values():
            for sym, *_rest in items:
                non_flat_syms.add(_safe_ema_symbol(sym))
        for syms in non_flat_item.ema_unavailable_reasons.values():
            non_flat_syms.update(_safe_ema_symbol(sym) for sym in syms)
    prev_flat_syms = (
        set(prev_candidate_syms)
        | set(prev_outstanding_syms)
        | set(prev_published_unavail_tuple)
    )
    flat_promotes_to_managed = bool(
        (prev_flat_syms & (non_flat_syms | safe_managed_set | prev_non_flat_syms))
        or (prev_flat_syms - safe_flat_set)
    )

    flat_candidate_sym_set = set(flat_candidate_syms)
    retained_unresolved: set[str] = set()
    newly_recovered: set[str] = set()
    departed_unrecovered: set[str] = set()
    for sym in prev_outstanding_syms:
        if sym in flat_candidate_sym_set:
            continue
        if sym in safe_flat_set and (
            sym in all_unavailable_syms or sym not in safe_evaluated_flat_set
        ):
            retained_unresolved.add(sym)
        elif sym in safe_evaluated_flat_set and sym not in all_unavailable_syms:
            newly_recovered.add(sym)
        else:
            departed_unrecovered.add(sym)
    flat_unavailable_syms = {
        _safe_ema_symbol(sym)
        for syms in flat_unavailable_reasons.values()
        for sym in syms
    }
    transferred_stale_flat = {
        sym
        for sym in prev_non_flat_syms
        if sym in safe_flat_set
        and sym in all_unavailable_syms
        and sym not in flat_candidate_sym_set
    }
    next_outstanding_syms = tuple(
        sorted(retained_unresolved | flat_candidate_sym_set | transferred_stale_flat)
    )
    published_flat_unavail_tuple = tuple(
        sorted(flat_unavailable_syms | flat_candidate_sym_set)
    )
    all_recovered = tuple(
        sorted(
            (set(prev_recovered_syms) | newly_recovered)
            - all_unavailable_syms
            - set(next_outstanding_syms)
        )
    )

    flat_item: EmaUnavailableEmissionItem | None = None
    flat_suppressed = False
    next_state: dict[str, Any]

    def _plan_flat_debug(
        *,
        kept_candidate_sig: tuple,
        kept_candidate_syms: tuple[str, ...],
        kept_outstanding_syms: tuple[str, ...],
        kept_recovered_syms: tuple[str, ...],
        kept_emitted_at: Any,
        kept_suppressed: int,
    ) -> tuple[EmaUnavailableEmissionItem | None, bool, dict[str, Any]]:
        if flat_debug_sig:
            if (
                flat_debug_sig != prev_debug_sig
                or bool(transferred_stale_flat)
                or prev_debug_emitted_at is None
                or (current_now - float(prev_debug_emitted_at))
                >= float(reminder_seconds)
            ):
                return (
                    EmaUnavailableEmissionItem(
                        optional_ema_drops=flat_optional_drops,
                        candidate_ema_unavailable_details={},
                        ema_unavailable_reasons=flat_unavailable_reasons,
                        is_flat_candidate=True,
                        transition=None,
                    ),
                    False,
                    {
                        "candidate_sig": kept_candidate_sig,
                        "candidate_symbols": kept_candidate_syms,
                        "outstanding_symbols": kept_outstanding_syms,
                        "recovered_symbols": kept_recovered_syms,
                        "last_emitted_at": kept_emitted_at,
                        "suppressed_cycles": kept_suppressed,
                        "debug_sig": flat_debug_sig,
                        "debug_emitted_at": current_now,
                        "published_unavailable_symbols": published_flat_unavail_tuple,
                    },
                )
            return (
                None,
                True,
                {
                    "candidate_sig": kept_candidate_sig,
                    "candidate_symbols": kept_candidate_syms,
                    "outstanding_symbols": kept_outstanding_syms,
                    "recovered_symbols": kept_recovered_syms,
                    "last_emitted_at": kept_emitted_at,
                    "suppressed_cycles": kept_suppressed,
                    "debug_sig": prev_debug_sig,
                    "debug_emitted_at": prev_debug_emitted_at,
                    "published_unavailable_symbols": prev_published_unavail_tuple,
                },
            )
        return (
            None,
            False,
            {
                "candidate_sig": kept_candidate_sig,
                "candidate_symbols": kept_candidate_syms,
                "outstanding_symbols": kept_outstanding_syms,
                "recovered_symbols": kept_recovered_syms,
                "last_emitted_at": kept_emitted_at,
                "suppressed_cycles": kept_suppressed,
                "debug_sig": (),
                "debug_emitted_at": None,
                "published_unavailable_symbols": (),
            },
        )

    if flat_candidate_sig:
        if not prev_candidate_sig and not prev_outstanding_syms:
            transition = "entered"
        elif (
            flat_candidate_sig != prev_candidate_sig
            or next_outstanding_syms != prev_outstanding_syms
            or bool(transferred_stale_flat)
            or flat_promotes_to_managed
        ):
            transition = "changed"
        elif (
            prev_emitted_at is None
            or (current_now - float(prev_emitted_at)) >= float(reminder_seconds)
        ):
            transition = "reminder"
        else:
            transition = None
        if transition is None:
            flat_suppressed = True
            next_state = {
                "candidate_sig": prev_candidate_sig,
                "candidate_symbols": prev_candidate_syms,
                "outstanding_symbols": next_outstanding_syms,
                "recovered_symbols": all_recovered,
                "last_emitted_at": prev_emitted_at,
                "suppressed_cycles": min(prev_suppressed + 1, 999_999_999),
                "debug_sig": prev_debug_sig,
                "debug_emitted_at": prev_debug_emitted_at,
                "published_unavailable_symbols": prev_published_unavail_tuple,
            }
        else:
            flat_item = EmaUnavailableEmissionItem(
                optional_ema_drops=flat_optional_drops,
                candidate_ema_unavailable_details=flat_candidate_details,
                ema_unavailable_reasons=flat_unavailable_reasons,
                is_flat_candidate=True,
                transition=transition,
                suppressed_cycles=prev_suppressed,
            )
            next_state = {
                "candidate_sig": flat_candidate_sig,
                "candidate_symbols": flat_candidate_syms,
                "outstanding_symbols": next_outstanding_syms,
                "recovered_symbols": all_recovered,
                "last_emitted_at": current_now,
                "suppressed_cycles": 0,
                "debug_sig": flat_debug_sig,
                "debug_emitted_at": current_now if flat_debug_sig else None,
                "published_unavailable_symbols": published_flat_unavail_tuple,
            }
    elif prev_candidate_sig or prev_outstanding_syms:
        retained_sig = tuple(
            sorted(
                entry for entry in prev_candidate_sig if entry[1] in retained_unresolved
            )
        )
        retained_syms = tuple(sorted({entry[1] for entry in retained_sig}))
        remaining_flat_outstanding = tuple(
            sorted(set(next_outstanding_syms) | flat_unavailable_syms)
        )
        if remaining_flat_outstanding:
            flat_item, flat_suppressed, next_state = _plan_flat_debug(
                kept_candidate_sig=retained_sig,
                kept_candidate_syms=retained_syms,
                kept_outstanding_syms=remaining_flat_outstanding,
                kept_recovered_syms=all_recovered,
                kept_emitted_at=prev_emitted_at,
                kept_suppressed=prev_suppressed,
            )
        elif all_recovered and not departed_unrecovered:
            flat_item = EmaUnavailableEmissionItem(
                optional_ema_drops=flat_optional_drops,
                candidate_ema_unavailable_details={},
                ema_unavailable_reasons=flat_unavailable_reasons,
                is_flat_candidate=True,
                transition="cleared",
                cleared_symbols=all_recovered,
                suppressed_cycles=prev_suppressed,
            )
            next_state = {
                "candidate_sig": (),
                "candidate_symbols": (),
                "outstanding_symbols": (),
                "recovered_symbols": (),
                "last_emitted_at": None,
                "suppressed_cycles": 0,
                "debug_sig": flat_debug_sig,
                "debug_emitted_at": current_now if flat_debug_sig else None,
                "published_unavailable_symbols": (),
            }
        else:
            flat_item = EmaUnavailableEmissionItem(
                optional_ema_drops=flat_optional_drops,
                candidate_ema_unavailable_details={},
                ema_unavailable_reasons=flat_unavailable_reasons,
                is_flat_candidate=True,
                transition="retired",
                suppressed_cycles=prev_suppressed,
            )
            next_state = {
                "candidate_sig": (),
                "candidate_symbols": (),
                "outstanding_symbols": (),
                "recovered_symbols": (),
                "last_emitted_at": None,
                "suppressed_cycles": 0,
                "debug_sig": flat_debug_sig,
                "debug_emitted_at": current_now if flat_debug_sig else None,
                "published_unavailable_symbols": (),
            }
    elif prev_published_unavail_tuple and not flat_unavailable_syms:
        flat_item = EmaUnavailableEmissionItem(
            optional_ema_drops=flat_optional_drops,
            candidate_ema_unavailable_details={},
            ema_unavailable_reasons=flat_unavailable_reasons,
            is_flat_candidate=True,
            transition="retired",
            suppressed_cycles=0,
        )
        next_state = {
            "candidate_sig": (),
            "candidate_symbols": (),
            "outstanding_symbols": (),
            "recovered_symbols": (),
            "last_emitted_at": None,
            "suppressed_cycles": 0,
            "debug_sig": flat_debug_sig,
            "debug_emitted_at": current_now if flat_debug_sig else None,
            "published_unavailable_symbols": (),
        }
    else:
        flat_item, flat_suppressed, next_state = _plan_flat_debug(
            kept_candidate_sig=(),
            kept_candidate_syms=(),
            kept_outstanding_syms=next_outstanding_syms,
            kept_recovered_syms=(),
            kept_emitted_at=None,
            kept_suppressed=0,
        )

    emissions_list: list[EmaUnavailableEmissionItem] = []
    non_flat_has_unavailability = bool(non_flat_syms)
    if non_flat_has_unavailability:
        if flat_item is not None and (
            flat_item.transition == "retired" or flat_promotes_to_managed
        ):
            emissions_list.append(non_flat_item)
            emissions_list.append(flat_item)
        else:
            if flat_item is not None:
                emissions_list.append(flat_item)
            if non_flat_item is not None:
                emissions_list.append(non_flat_item)
    else:
        if non_flat_item is not None:
            emissions_list.append(non_flat_item)
        if flat_item is not None:
            emissions_list.append(flat_item)
    emissions = tuple(emissions_list)
    return EmaUnavailableEmissionPlan(
        emit=bool(emissions),
        suppressed=bool(flat_suppressed),
        transition=flat_item.transition if flat_item is not None else None,
        cleared_symbols=flat_item.cleared_symbols if flat_item is not None else (),
        suppressed_cycles=flat_item.suppressed_cycles if flat_item is not None else 0,
        next_state=next_state,
        emissions=emissions,
    )


def _emit_ema_unavailable_event_delivery_unchecked(
    bot: Any,
    *,
    optional_ema_drops: (
        dict[tuple[str, str, str], list[tuple[str, float]]] | None
    ) = None,
    candidate_ema_unavailable_details: dict[str, list[tuple]] | None = None,
    ema_unavailable_reasons: dict[str, list[str]] | None = None,
    action: str | None = None,
    transition: str | None = None,
    cleared_symbols: Iterable[str] | None = None,
    suppressed_cycles: int | None = None,
    scope: str | None = None,
    priority_symbols: Iterable[str] | None = None,
) -> tuple[bool, bool]:
    optional_count = sum(len(items) for items in (optional_ema_drops or {}).values())
    candidate_symbols = {
        _safe_ema_symbol(symbol)
        for items in (candidate_ema_unavailable_details or {}).values()
        for symbol, _error_type, _ema_types, _spans in (
            _candidate_detail_tuple(item) for item in items
        )
    }
    unavailable_symbols = {
        _safe_ema_symbol(symbol)
        for items in (ema_unavailable_reasons or {}).values()
        for symbol in items
    }
    safe_transition = (
        str(transition)
        if isinstance(transition, str) and transition in _EMA_UNAVAILABLE_TRANSITIONS
        else None
    )
    effective_cleared_symbols = (
        [
            symbol
            for symbol in cleared_symbols
            if _safe_ema_symbol(symbol) not in candidate_symbols
            and _safe_ema_symbol(symbol) not in unavailable_symbols
        ]
        if safe_transition == "cleared" and cleared_symbols
        else []
    )
    cleared_sample = (
        _ema_symbol_sample(effective_cleared_symbols)
        if effective_cleared_symbols
        else None
    )
    is_cleared_recovery = bool(
        safe_transition == "cleared"
        and not candidate_symbols
        and not unavailable_symbols
        and cleared_sample is not None
        and int(cleared_sample.get("count") or 0) > 0
    )
    is_retired_scope = bool(
        safe_transition == "retired"
        and not candidate_symbols
        and not unavailable_symbols
    )
    if not (
        optional_count
        or candidate_symbols
        or unavailable_symbols
        or is_cleared_recovery
        or is_retired_scope
    ):
        return False, False
    if is_cleared_recovery:
        level = "info"
        status = "recovered"
        reason_code = ReasonCodes.REQUIRED_EMA_UNAVAILABLE
    elif is_retired_scope:
        level = "debug"
        status = "skipped"
        reason_code = ReasonCodes.REQUIRED_EMA_UNAVAILABLE
    else:
        level = "warning" if candidate_symbols else "debug"
        status = "degraded" if candidate_symbols or unavailable_symbols else "skipped"
        reason_code = (
            ReasonCodes.REQUIRED_EMA_UNAVAILABLE
            if candidate_symbols or unavailable_symbols
            else ReasonCodes.OPTIONAL_EMA_DROPPED
        )
        if safe_transition in {"cleared", "retired"}:
            safe_transition = None
    optional_summary = []
    for (ema_type, drop_reason_code, error_type), items in sorted(
        (optional_ema_drops or {}).items()
    )[:8]:
        optional_summary.append(
            {
                "ema_type": (
                    str(ema_type)
                    if str(ema_type) in _EMA_DIAGNOSTIC_TYPES
                    else "unknown"
                ),
                "reason_code": _safe_ema_reason_code(drop_reason_code),
                "error_type": _safe_ema_error_type(error_type),
                "symbols": _ema_symbol_sample(symbol for symbol, _span in items),
                "spans": _ema_span_sample(span for _symbol, span in items),
            }
        )
    data = {
        "optional_drop_count": int(optional_count),
        "optional_drop_groups": optional_summary,
        "candidate_unavailable": _ema_symbol_sample(
            candidate_symbols, priority_symbols=priority_symbols
        ),
        "candidate_unavailable_groups": _candidate_unavailable_summary(
            candidate_ema_unavailable_details, priority_symbols=priority_symbols
        ),
        "unavailable": _ema_symbol_sample(
            unavailable_symbols, priority_symbols=priority_symbols
        ),
        "unavailable_reasons": _reason_symbol_summary(
            ema_unavailable_reasons, priority_symbols=priority_symbols
        ),
    }
    if isinstance(action, str) and action:
        data["action"] = action[:48]
    if isinstance(scope, str) and scope in {
        "flat_candidates",
        "managed",
        "held_post_prep",
    }:
        data["scope"] = scope
    if safe_transition is not None:
        data["transition"] = safe_transition
    if is_cleared_recovery and cleared_sample is not None:
        data["cleared"] = cleared_sample
    safe_suppressed = _safe_int(suppressed_cycles)
    if safe_suppressed is not None and safe_suppressed > 0:
        data["suppressed_cycles"] = min(int(safe_suppressed), 999_999_999)
    if live_event_debug_profile_enabled(bot, "ema"):
        data["debug_profile"] = "ema"
        data["debug"] = _ema_unavailable_debug_summary(
            candidate_ema_unavailable_details,
            ema_unavailable_reasons,
        )
    return _emit_ema_warning_event_delivery(
        bot,
        EventTypes.EMA_UNAVAILABLE,
        level=level,
        component="ema.bundle",
        tags=(EventTags.EMA, EventTags.UNAVAILABLE),
        cycle_id=current_live_event_cycle_id(bot),
        status=status,
        reason_code=reason_code,
        data=data,
    )


def _emit_ema_unavailable_event_unchecked(
    bot: Any, *args: Any, **kwargs: Any
) -> bool:
    enqueued, console_ok = _emit_ema_unavailable_event_delivery_unchecked(
        bot, *args, **kwargs
    )
    return bool(enqueued and console_ok)


def emit_ema_unavailable_event(bot: Any, *args: Any, **kwargs: Any) -> bool:
    enqueued = False
    console_ok = False
    try:
        enqueued, console_ok = _emit_ema_unavailable_event_delivery_unchecked(
            bot, *args, **kwargs
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s error_type=%s",
            EventTypes.EMA_UNAVAILABLE,
            _bounded_exception_type(exc),
        )
    try:
        setattr(bot, "_last_ema_unavailable_delivery", (bool(enqueued), bool(console_ok)))
    except Exception:
        pass
    return bool(enqueued and console_ok)


def _event_client_order_id(bot, order):
    from live.reconciler import extract_order_custom_id

    client_id = extract_order_custom_id(order)
    # CCXT adds Gate's wire prefix when submitting our generated marker.
    if getattr(bot, "exchange", None) == "gateio" and client_id.startswith("0x"):
        return "t-" + client_id
    return client_id or None


def _short_order_id(value: Any, *, max_len: int = 32) -> str | None:
    if value is None:
        return None
    text = str(value)
    if len(text) <= max_len:
        return text
    keep = max(4, (max_len - 3) // 2)
    return f"{text[:keep]}...{text[-keep:]}"


def _event_fingerprint(value: Any) -> str | None:
    if value is None:
        return None
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _planned_order_pside(order_type: str) -> str | None:
    text = str(order_type or "")
    if text.endswith("_long") or "_long_" in text:
        return "long"
    if text.endswith("_short") or "_short_" in text:
        return "short"
    return None


def _planned_action_summary(
    orders: Any,
    idx_to_symbol: dict[int, str] | None,
    *,
    limit: int = 16,
) -> dict[str, Any]:
    rows = list(orders or []) if isinstance(orders, (list, tuple)) else []
    symbols_by_idx = idx_to_symbol or {}
    by_order_type: Counter[str] = Counter()
    by_pside: Counter[str] = Counter()
    by_execution_type: Counter[str] = Counter()
    symbols: set[str] = set()
    sample: list[dict[str, Any]] = []
    for index, order in enumerate(rows):
        if not isinstance(order, dict):
            by_order_type[type(order).__name__] += 1
            continue
        order_type = str(order.get("order_type") or "unknown")
        execution_type = str(order.get("execution_type") or "limit")
        pside = _planned_order_pside(order_type)
        by_order_type[order_type] += 1
        by_execution_type[execution_type] += 1
        if pside:
            by_pside[pside] += 1
        symbol = None
        symbol_idx = _safe_int(order.get("symbol_idx"))
        if symbol_idx is not None:
            symbol = symbols_by_idx.get(symbol_idx)
        if symbol:
            symbols.add(str(symbol))
        if len(sample) >= max(0, int(limit)):
            continue
        item: dict[str, Any] = {
            "index": int(index),
            "symbol": str(symbol) if symbol else None,
            "symbol_idx": symbol_idx,
            "pside": pside,
            "order_type": order_type,
            "execution_type": execution_type,
        }
        qty = _safe_float(order.get("qty"))
        price = _safe_float(order.get("price"))
        if qty is not None:
            item["qty"] = qty
        if price is not None:
            item["price"] = price
        sample.append({key: value for key, value in item.items() if value is not None})
    return {
        "order_count": len(rows),
        "by_order_type": dict(sorted(by_order_type.items())),
        "by_pside": dict(sorted(by_pside.items())),
        "by_execution_type": dict(sorted(by_execution_type.items())),
        "symbols": _symbol_sample(symbols),
        "orders_sample": sample,
        "orders_sample_count": len(sample),
        "orders_truncated": len(rows) > len(sample),
    }


def emit_action_planned_event(
    bot: Any,
    *,
    orders: Any,
    idx_to_symbol: dict[int, str] | None = None,
    output_hash: str | None = None,
    remote_call_id: str | None = None,
) -> None:
    try:
        data = _planned_action_summary(orders, idx_to_symbol)
        if output_hash:
            data["output_hash"] = str(output_hash)
        bot._emit_live_event(
            EventTypes.ACTION_PLANNED,
            level="debug",
            component="action_planner",
            tags=(EventTags.PLANNING, EventTags.ACTION, EventTags.RUST),
            cycle_id=current_live_event_cycle_id(bot),
            remote_call_id=remote_call_id,
            status="succeeded",
            reason_code=ReasonCodes.RUST_OUTPUT_ACTIONS,
            raw_hash=output_hash,
            data=data,
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.ACTION_PLANNED,
            _bounded_exception_type(exc),
        )


def emit_close_liveness_alarm(
    bot,
    event_type,
    *,
    data,
    symbol=None,
    pside=None,
    reason_code=None,
    level="warning",
):
    return _safe_emit(
        bot,
        event_type,
        level=level,
        component="order.liveness",
        tags=(EventTags.ORDER, EventTags.RISK),
        cycle_id=current_live_event_cycle_id(bot),
        symbol=symbol,
        pside=pside,
        reason_code=reason_code,
        data=data,
    )


def emit_malformed_open_orders(bot, counts, error_types, *, account_wide):
    if not counts:
        bot._malformed_open_orders_diagnostic = None
        return
    data = {
        "symbol_count": len(counts) - account_wide,
        "order_count": sum(counts.values()),
        "account_wide": account_wide,
        "symbols": [
            {"symbol": _safe_ema_symbol(symbol), "count": counts[symbol]}
            for symbol in sorted(counts)[:8]
        ],
        "error_types": sorted(error_types),
    }
    now = monotonic()
    previous = getattr(bot, "_malformed_open_orders_diagnostic", None)
    if previous is not None and data == previous[0] and now - previous[1] < 60.0:
        return
    bot._malformed_open_orders_diagnostic = data, now
    fields = dict(
        level="warning",
        component="order.reconciliation",
        tags=(EventTags.ORDER, EventTags.EXECUTION),
        status="deferred",
        reason_code=ReasonCodes.MALFORMED_OPEN_ORDER_SNAPSHOT,
        cycle_id=current_live_event_cycle_id(bot),
        data=data,
    )
    event_type = EventTypes.MALFORMED_OPEN_ORDERS
    emitted = _safe_emit(bot, event_type, **fields)
    if emitted is None or not (
        getattr(bot, "live_event_console_enabled", False)
        and getattr(getattr(bot, "_live_event_pipeline", None), "console_sink", None) is not None
    ):
        logging.warning(format_console_event(LiveEvent(event_type, **fields)))


def emit_realized_close_recovery(bot, reason, pending_count, *, message, symbol=None):
    fields = dict(
        level="warning",
        component="risk",
        tags=(EventTags.RISK, EventTags.ORDER),
        status="deferred",
        reason_code=reason,
        symbol=_safe_ema_symbol(symbol) if symbol is not None else None,
        message=f"{message} | pending={pending_count}",
        data={"pending_count": pending_count},
    )
    event_type = EventTypes.REALIZED_CLOSE_RECOVERY
    if _safe_emit(bot, event_type, **fields) is None:
        logging.warning(format_console_event(LiveEvent(event_type, **fields)))


def emit_close_availability(bot, symbol, pside, status, degraded, suppressed):
    _safe_emit(
        bot, EventTypes.CLOSE_AVAILABILITY,
        level="warning" if degraded or status == "close_unavailable" else "info",
        component="order.planning", tags=(EventTags.ORDER, EventTags.RISK),
        cycle_id=current_live_event_cycle_id(bot), symbol=symbol, pside=pside,
        data={"status": status, "degraded_threshold_only": degraded, "entries_suppressed": suppressed},
    )


def emit_held_entry_availability(
    bot, symbol, pside, *, status, transition, rms_spans, suppressed_seconds
):
    _safe_emit(
        bot, EventTypes.HELD_ENTRY_AVAILABILITY,
        level="warning" if status == "suppressed" else "info",
        component="order.planning", tags=(EventTags.ENTRY, EventTags.UNAVAILABLE),
        cycle_id=current_live_event_cycle_id(bot), symbol=symbol, pside=pside,
        reason_code=ReasonCodes.STRATEGY_INPUT_UNAVAILABLE,
        data={
            "status": status,
            "transition": transition,
            "rms_current_unavailable_spans": [float(span) for span in rms_spans[:4]],
            "suppressed_seconds": float(suppressed_seconds),
        },
    )


def _resting_close_order_qty(order: Mapping[str, Any]) -> float:
    from live.reconciler import extract_order_remaining_qty

    remaining = extract_order_remaining_qty(order) if isinstance(order, dict) else None
    if remaining is not None:
        return abs(float(remaining))
    return abs(float(order["qty"]))


def _resting_close_orders_digest(orders: Iterable[Mapping[str, Any]]) -> str:
    canonical = sorted(
        (
            [
                str(order["id"]) if order.get("id") is not None else None,
                _safe_float(_resting_close_order_qty(order)),
                _safe_float(order.get("price")),
            ]
            for order in orders
        ),
        key=lambda row: (
            row[0] is None,
            "" if row[0] is None else row[0],
            row[1] is None,
            0.0 if row[1] is None else row[1],
            row[2] is None,
            0.0 if row[2] is None else row[2],
        ),
    )
    payload = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def emit_resting_close_preserved(bot, symbol, pside, orders, position_qty, *, reason_code=None):
    order_list = list(orders)
    qtys = [_resting_close_order_qty(order) for order in order_list]
    order_rows = [
        {
            "id": str(order["id"])[:96] if order.get("id") is not None else None,
            "qty": qty,
            "price": order["price"],
        }
        for order, qty in zip(order_list[:12], qtys[:12])
    ]
    is_loss_gate = reason_code == ReasonCodes.REALIZED_LOSS_GATE_BLOCKED
    data: dict[str, Any] = {
        "order_count": len(order_list),
        "position_qty": position_qty,
        "remaining_qty": math.fsum(sorted(qtys)),
        "orders": order_rows,
    }
    if is_loss_gate:
        data["orders_digest"] = _resting_close_orders_digest(order_list)
    _safe_emit(
        bot,
        EventTypes.RESTING_CLOSE_PRESERVED,
        level="info" if is_loss_gate else "warning",
        component="order.reconciliation",
        tags=(EventTags.ORDER, EventTags.RISK),
        cycle_id=current_live_event_cycle_id(bot),
        symbol=symbol,
        pside=pside,
        reason_code=reason_code,
        data=data,
    )


def emit_order_churn_evidence_event(
    bot: Any,
    *,
    generation: int,
    reset: bool,
    reset_count: int,
    reason_counts: Mapping[str, int],
    churn_count: int,
    order_count: int,
    symbols: Any,
    history_symbol_count: int,
    snapshot_status: str = "observed",
) -> bool:
    """Emit one bounded summary of the causal RAM-history update for a plan."""
    try:
        symbol_values = sorted({str(symbol) for symbol in symbols or [] if symbol})
        bounded_reasons = {
            str(reason)[:64]: max(0, int(count))
            for reason, count in sorted(reason_counts.items())[:16]
        }
        emitted = bot._emit_live_event(
            EventTypes.ORDER_CHURN_EVIDENCE,
            level="debug",
            component="order.churn_history",
            tags=(
                EventTags.ORDER,
                EventTags.GATE,
                EventTags.MEMORY,
                EventTags.SNAPSHOT,
            ),
            cycle_id=current_live_event_cycle_id(bot),
            status="skipped" if snapshot_status == "skipped" else "succeeded",
            reason_code=ReasonCodes.ORDER_CHURN_HISTORY,
            data={
                "generation": max(0, int(generation)),
                "reset": bool(reset),
                "reset_count": max(0, int(reset_count)),
                "order_count": max(0, int(order_count)),
                "churn_count": max(0, int(churn_count)),
                "reason_counts": bounded_reasons,
                "history_symbol_count": max(0, int(history_symbol_count)),
                "snapshot_status": str(snapshot_status)[:24],
                "symbols": symbol_values[:12],
                "symbols_count": len(symbol_values),
                "symbols_truncated": len(symbol_values) > 12,
            },
        )
        return emitted is not None
    except Exception as exc:
        logging.debug(
            "[event] failed to emit order churn evidence event error_type=%s",
            _bounded_exception_type(exc),
        )
        return False


def emit_order_churn_admission_event(
    bot: Any,
    *,
    orders: Any,
    rolling_count: int,
    activation_count: int,
    market_distance_threshold: float,
    wave: dict | None = None,
) -> bool:
    """Emit one bounded summary after final churn admission and priority slicing."""
    try:
        rows = [order for order in list(orders or []) if isinstance(order, dict)]
        reasons = Counter(
            str(order.get("_churn_gate_reason") or "unknown") for order in rows
        )
        symbols = sorted(
            {str(order.get("symbol")) for order in rows if order.get("symbol")}
        )
        distances = [
            float(order["_churn_gate_market_distance"])
            for order in rows
            if isinstance(order.get("_churn_gate_market_distance"), (int, float))
            and math.isfinite(float(order["_churn_gate_market_distance"]))
        ]
        order_wave_id, _action_id = _execution_event_ids(
            wave, action="create", index=None
        )
        data: dict[str, Any] = {
            "order_count": len(rows),
            "reason_counts": dict(sorted(reasons.items())[:16]),
            "rolling_count": max(0, int(rolling_count)),
            "activation_count": max(0, int(activation_count)),
            "market_distance_threshold_percent": _safe_float(
                float(market_distance_threshold) * 100.0
            ),
            "symbols": symbols[:12],
            "symbols_count": len(symbols),
            "symbols_truncated": len(symbols) > 12,
            "distance_percent_sample": [
                float(distance) * 100.0 for distance in sorted(distances)[:8]
            ],
        }
        emitted = bot._emit_live_event(
            EventTypes.ORDER_CHURN_ADMISSION,
            level="debug",
            component="order.churn_admission",
            tags=(EventTags.ORDER, EventTags.GATE, EventTags.ACTION),
            cycle_id=current_live_event_cycle_id(bot),
            order_wave_id=order_wave_id,
            status="succeeded",
            reason_code=ReasonCodes.ORDER_CHURN_ADMISSION,
            data=data,
        )
        return emitted is not None
    except Exception as exc:
        logging.debug(
            "[event] failed to emit order churn admission event error_type=%s",
            _bounded_exception_type(exc),
        )
        return False


def emit_order_churn_actions_accounted_event(
    bot: Any,
    *,
    action_count: int,
    action_kind: str = "create",
    rolling_count: int,
    wave: dict | None = None,
) -> bool:
    """Emit bounded evidence that connector-bound logical actions were debited."""
    try:
        order_wave_id, _action_id = _execution_event_ids(
            wave, action="create", index=None
        )
        emitted = bot._emit_live_event(
            EventTypes.ORDER_CHURN_ACTIONS_ACCOUNTED,
            level="debug",
            component="order.churn_accounting",
            tags=(EventTags.ORDER, EventTags.ACTION, EventTags.GATE),
            cycle_id=current_live_event_cycle_id(bot),
            order_wave_id=order_wave_id,
            status="succeeded",
            reason_code=ReasonCodes.ORDER_CHURN_ACTION_ATTEMPT,
            data={
                "action_count": max(0, int(action_count)),
                "action_kind": str(action_kind)[:32],
                "rolling_count": max(0, int(rolling_count)),
            },
        )
        return emitted is not None
    except Exception as exc:
        logging.debug(
            "[event] failed to emit order churn accounting event error_type=%s",
            _bounded_exception_type(exc),
        )
        return False


def _order_event_data(
    order: dict | None, *, index: int | None = None
) -> dict[str, Any]:
    if not isinstance(order, dict):
        return {"order_type": type(order).__name__}
    data: dict[str, Any] = {
        "index": index,
        "pb_order_type": order.get("pb_order_type"),
        "order_type": str(order.get("type") or order.get("execution_type") or "limit"),
        "context": order.get("_context"),
        "reason": order.get("_reason"),
        "reduce_only": bool(order.get("reduce_only") or order.get("reduceOnly")),
    }
    price = _safe_float(order.get("price"))
    qty = _safe_float(order.get("qty"))
    if price is not None:
        data["price"] = price
    if qty is not None:
        data["qty"] = qty
    custom_id = order.get("custom_id") or order.get("clientOrderId")
    if custom_id is not None:
        data["client_order_id_short"] = _short_order_id(custom_id)
    exchange_id = order.get("id") or order.get("order_id")
    if exchange_id is not None:
        data["order_id_short"] = _short_order_id(exchange_id)
    delta = order.get("_delta")
    if isinstance(delta, dict):
        compact_delta = {
            key: delta.get(key)
            for key in ("price_difference_percent", "qty_difference_percent")
            if delta.get(key) is not None
        }
        if compact_delta:
            data["delta"] = compact_delta
    return {key: value for key, value in data.items() if value is not None}


def _execution_event_ids(
    wave: dict | None,
    *,
    action: str,
    index: int | None,
) -> tuple[str | None, str | None]:
    order_wave_id = None
    action_id = None
    if isinstance(wave, dict):
        order_wave_id = str(wave.get("event_id") or f"ow_{wave.get('id', '')}")
        if index is not None:
            action_id = f"{order_wave_id}:{action}:{int(index)}"
    return order_wave_id, action_id


def _execution_connector_call_context(
    bot: Any,
    order: dict | None,
    *,
    action: str,
) -> tuple[dict | None, int | None]:
    wave = getattr(bot, "_order_wave_in_progress", None)
    index = None
    context = getattr(bot, "_execution_connector_call_context", None)
    if isinstance(context, dict) and context.get("action") == action:
        if isinstance(context.get("wave"), dict):
            wave = context["wave"]
        for candidate_index, candidate in enumerate(context.get("orders") or []):
            if candidate is order:
                index = candidate_index
                break
    return wave, index


def emit_execution_connector_call_started_event(
    bot: Any,
    *,
    order: dict | None,
    action: str,
    connector_route: str,
) -> None:
    """Emit bounded evidence immediately before a concrete connector call."""
    try:
        event_types = {
            "create": EventTypes.EXECUTION_CREATE_CONNECTOR_CALL_STARTED,
            "cancel": EventTypes.EXECUTION_CANCEL_CONNECTOR_CALL_STARTED,
        }
        connector_methods = {
            "create": "cca.create_order",
            "cancel": "cca.cancel_order",
        }
        allowed_routes = {"base", "hyperliquid", "okx"}
        if action not in event_types:
            raise ValueError(f"unsupported connector action: {action}")
        if connector_route not in allowed_routes:
            raise ValueError(f"unsupported connector route: {connector_route}")

        wave, index = _execution_connector_call_context(
            bot,
            order,
            action=action,
        )
        order_wave_id, action_id = _execution_event_ids(
            wave,
            action=action,
            index=index,
        )
        order_data = _order_event_data(order, index=index)
        data: dict[str, Any] = {
            "action": action,
            "connector_method": connector_methods[action],
            "connector_route": connector_route,
        }
        if index is not None:
            data["index"] = int(index)
        for key in ("pb_order_type", "order_type"):
            if order_data.get(key) is not None:
                data[key] = str(order_data[key])[:64]
        if "reduce_only" in order_data:
            data["reduce_only"] = bool(order_data["reduce_only"])
        for key in ("client_order_id_short", "order_id_short"):
            if order_data.get(key) is not None:
                data[key] = str(order_data[key])[:64]
        for key in ("price", "qty"):
            if (safe_value := _safe_finite_float(order_data.get(key))) is not None:
                data[key] = safe_value
        delta = order_data.get("delta")
        if isinstance(delta, dict):
            safe_delta = {
                key: safe_value
                for key in ("price_difference_percent", "qty_difference_percent")
                if (safe_value := _safe_finite_float(delta.get(key))) is not None
            }
            if safe_delta:
                data["delta"] = safe_delta
        _safe_emit(
            bot,
            event_types[action],
            level="debug",
            component="execution.connector_call",
            tags=(EventTags.EXECUTION, EventTags.ORDER, action),
            cycle_id=current_live_event_cycle_id(bot),
            order_wave_id=order_wave_id,
            action_id=action_id,
            symbol=(
                str(order.get("symbol"))
                if isinstance(order, dict) and order.get("symbol")
                else None
            ),
            pside=(
                str(order.get("position_side"))
                if isinstance(order, dict) and order.get("position_side")
                else None
            ),
            side=(
                str(order.get("side"))
                if isinstance(order, dict) and order.get("side")
                else None
            ),
            order_id=(
                str(order.get("id") or order.get("order_id"))
                if isinstance(order, dict)
                and (order.get("id") or order.get("order_id"))
                else None
            ),
            client_order_id=_event_client_order_id(bot, order),
            status="started",
            reason_code=ReasonCodes.CONNECTOR_CALL_STARTED,
            data=data,
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit connector call event action=%s route=%s error_type=%s",
            action,
            connector_route,
            _bounded_exception_type(exc),
        )


def emit_execution_create_filter_event(
    bot: Any,
    *,
    event_type: str,
    status: str,
    reason_code: str,
    order_count: int,
    symbols: Any,
    wave: dict | None = None,
    level: str = "debug",
    message: str | None = None,
    data: dict | None = None,
) -> bool:
    """Emit a bounded event for create orders filtered before exchange write."""
    from live.ordinary_diagnostics import observe_create_filter
    observe_create_filter(bot, event_type=event_type, reason_code=reason_code,
                          order_count=order_count, wave=wave, data=data, now_ms=utc_ms())
    try:
        order_wave_id, _action_id = _execution_event_ids(
            wave, action="create", index=None
        )
        try:
            symbol_values = sorted({str(symbol) for symbol in symbols or [] if symbol})
        except TypeError:
            symbol_values = [str(symbols)]
        if wave is not None and reason_code in {
            ReasonCodes.BATCH_CAPACITY, ReasonCodes.ACCOUNT_CANCEL_FIRST_BARRIER,
            ReasonCodes.STATE_CHANGE_DETECTED, ReasonCodes.WRITE_CONFIRMATION_PENDING,
            ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED,
        }:
            counts = wave.setdefault("filter_counts", {})
            counts[reason_code] = counts.get(reason_code, 0) + order_count
        payload = dict(data or {})
        payload.update(
            {
                "order_count": max(0, int(order_count)),
                "symbols": symbol_values[:12],
                "symbols_count": len(symbol_values),
                "symbols_truncated": len(symbol_values) > 12,
            }
        )
        _add_execution_debug_profile(
            bot,
            payload,
            event_type=event_type,
            action="create_filter",
            extra=data,
            wave=wave,
        )
        emitted = bot._emit_live_event(
            event_type,
            level="warning" if reason_code == ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED else level,
            component="execution.create_filter",
            tags=(EventTags.EXECUTION, EventTags.ORDER, EventTags.GATE, "create"),
            cycle_id=bot._current_live_event_cycle_id(),
            order_wave_id=order_wave_id,
            status=status,
            reason_code=reason_code,
            message=message,
            data={key: value for key, value in payload.items() if value is not None},
        )
        return emitted is not None
    except Exception as exc:
        logging.debug(
            "[event] failed to emit execution create filter event type=%s status=%s reason=%s error_type=%s",
            event_type,
            status,
            reason_code,
            _bounded_exception_type(exc),
        )
        return False


def emit_execution_cancel_filter_event(
    bot: Any,
    *,
    event_type: str,
    status: str,
    reason_code: str,
    order_count: int,
    symbols: Any,
    wave: dict | None = None,
    data: dict | None = None,
) -> bool:
    """Emit a bounded event for cancellations deferred before exchange write."""
    try:
        order_wave_id, _action_id = _execution_event_ids(
            wave, action="cancel", index=None
        )
        symbol_values = sorted({str(symbol) for symbol in symbols or [] if symbol})
        payload = dict(data or {})
        payload.update(
            {
                "order_count": max(0, int(order_count)),
                "symbols": symbol_values[:12],
                "symbols_count": len(symbol_values),
                "symbols_truncated": len(symbol_values) > 12,
            }
        )
        emitted = bot._emit_live_event(
            event_type,
            level="debug",
            component="execution.cancel_filter",
            tags=(EventTags.EXECUTION, EventTags.ORDER, EventTags.DEFER, "cancel"),
            cycle_id=current_live_event_cycle_id(bot),
            order_wave_id=order_wave_id,
            status=status,
            reason_code=reason_code,
            data=payload,
        )
        return emitted is not None
    except Exception as exc:
        logging.debug(
            "[event] failed to emit execution cancel filter event type=%s reason=%s error_type=%s",
            event_type,
            reason_code,
            _bounded_exception_type(exc),
        )
        return False


def emit_initial_entry_eligibility_event(
    bot: Any,
    *,
    data: dict[str, Any],
    wave: dict | None = None,
) -> None:
    """Emit bounded cycle-local fresh-entry eligibility evidence."""
    try:
        order_wave_id, _action_id = _execution_event_ids(
            wave,
            action="create",
            index=None,
        )
        _safe_emit(
            bot,
            EventTypes.ENTRY_INITIAL_ELIGIBILITY,
            level="debug",
            component="entry.initial_eligibility",
            tags=(EventTags.ENTRY, EventTags.AVAILABILITY, EventTags.EXECUTION),
            cycle_id=current_live_event_cycle_id(bot),
            order_wave_id=order_wave_id,
            status="succeeded",
            reason_code=ReasonCodes.FRESH_ENTRY_ELIGIBILITY,
            data=dict(data),
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit %s: %s",
            EventTypes.ENTRY_INITIAL_ELIGIBILITY,
            _bounded_exception_type(exc),
        )


def emit_execution_order_event(
    bot: Any,
    *,
    event_type: str,
    order: dict | None,
    action: str,
    status: str,
    reason_code: str | None = None,
    level: str = "debug",
    index: int | None = None,
    wave: dict | None = None,
    result: dict | BaseException | None = None,
    error: BaseException | None = None,
    extra: dict | None = None,
) -> None:
    try:
        from live.reconciler import extract_order_exchange_id

        if status == "succeeded" and reason_code == ReasonCodes.EXCHANGE_ACKNOWLEDGED and event_type in {
            EventTypes.EXECUTION_CREATE_SUCCEEDED,
            EventTypes.EXECUTION_CANCEL_SUCCEEDED,
        }:
            bot._console_last_order_ack_ms = int(utc_ms())
        order_wave_id, action_id = _execution_event_ids(
            wave, action=action, index=index
        )
        data = _order_event_data(order, index=index)
        if isinstance(result, dict):
            data.update(
                {
                    "result_status": result.get("status"),
                    "result_order_id_short": _short_order_id(
                        result.get("id") or result.get("order_id")
                    ),
                    "result_client_order_id_short": _short_order_id(
                        result.get("custom_id") or result.get("clientOrderId")
                    ),
                }
            )
            if status in {"failed", "degraded"}:
                data.update(_bounded_exchange_error_context_from_mapping(result))
        elif isinstance(result, BaseException):
            error = result
        if error is not None:
            data["error_type"] = _bounded_exception_type(error)
            data.update(_bounded_exchange_error_context(error))
        if extra:
            data.update(extra)
        _add_execution_debug_profile(
            bot,
            data,
            event_type=event_type,
            action=action,
            order=order,
            result=result,
            extra=extra,
            wave=wave,
        )
        bot._emit_live_event(
            event_type,
            level=level,
            component="execution.order_write",
            tags=(EventTags.EXECUTION, EventTags.ORDER, action),
            cycle_id=bot._current_live_event_cycle_id(),
            order_wave_id=order_wave_id,
            action_id=action_id,
            symbol=(
                str(order.get("symbol"))
                if isinstance(order, dict) and order.get("symbol")
                else None
            ),
            pside=(
                str(order.get("position_side"))
                if isinstance(order, dict) and order.get("position_side")
                else None
            ),
            side=(
                str(order.get("side"))
                if isinstance(order, dict) and order.get("side")
                else None
            ),
            order_id=(
                extract_order_exchange_id(result)
                or (extract_order_exchange_id(order) if action == "cancel" else None)
                or None
            ),
            client_order_id=_event_client_order_id(bot, result) or _event_client_order_id(bot, order),
            status=status,
            reason_code=reason_code,
            data={key: value for key, value in data.items() if value is not None},
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit execution order event type=%s action=%s status=%s: %s",
            event_type,
            action,
            status,
            _bounded_exception_type(exc),
        )


def emit_execution_confirmation_requested_event(
    bot: Any,
    *,
    surfaces: set[str],
    target_epoch: int,
    wave: dict | None = None,
    min_epoch: int | None = None,
) -> None:
    try:
        order_wave_id = (
            str(wave.get("event_id") or f"ow_{wave.get('id', '')}")
            if isinstance(wave, dict)
            else None
        )
        data = {
            "surfaces": sorted(str(surface) for surface in surfaces),
            "target_epoch": int(target_epoch),
            "current_epoch": _freshness_epoch(bot),
            "min_epoch": int(min_epoch) if min_epoch is not None else None,
        }
        _add_execution_debug_profile(
            bot,
            data,
            event_type=EventTypes.EXECUTION_CONFIRMATION_REQUESTED,
            wave=wave,
            surfaces=surfaces,
        )
        bot._emit_live_event(
            EventTypes.EXECUTION_CONFIRMATION_REQUESTED,
            level="debug",
            component="execution.confirmation",
            tags=(EventTags.EXECUTION, EventTags.CONFIRMATION),
            cycle_id=bot._current_live_event_cycle_id(),
            order_wave_id=order_wave_id,
            status="started",
            reason_code=ReasonCodes.AUTHORITATIVE_CONFIRMATION,
            data=data,
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit confirmation requested event: %s",
            _bounded_exception_type(exc),
        )


def emit_execution_confirmation_satisfied_event(
    bot: Any,
    *,
    wave: dict,
    confirmations: dict,
    current_epoch: int,
    fresh_surfaces: set[str],
    changed_surfaces: list[str],
    elapsed_ms: int,
    confirm_ms: int,
    level: str = "debug",
) -> None:
    try:
        data = {
            "id": int(wave.get("id", 0) or 0),
            "elapsed_ms": int(elapsed_ms),
            "confirm_ms": int(confirm_ms),
            "current_epoch": int(current_epoch),
            "confirmations": {
                str(surface): int(epoch)
                for surface, epoch in dict(confirmations or {}).items()
            },
            "fresh_surfaces": sorted(str(surface) for surface in fresh_surfaces),
            "changed_surfaces": list(changed_surfaces or []),
            "planned_cancel": int(wave.get("planned_cancel", 0) or 0),
            "planned_create": int(wave.get("planned_create", 0) or 0),
            "cancel_posted": int(wave.get("cancel_posted", 0) or 0),
            "create_posted": int(wave.get("create_posted", 0) or 0),
            "symbols": list(wave.get("symbols") or []),
        }
        _add_execution_debug_profile(
            bot,
            data,
            event_type=EventTypes.EXECUTION_CONFIRMATION_SATISFIED,
            wave=wave,
            confirmations=confirmations,
            fresh_surfaces=fresh_surfaces,
        )
        bot._emit_live_event(
            EventTypes.EXECUTION_CONFIRMATION_SATISFIED,
            level=str(level).lower(),
            component="execution.confirmation",
            tags=(EventTags.EXECUTION, EventTags.CONFIRMATION),
            cycle_id=bot._current_live_event_cycle_id(),
            order_wave_id=str(wave.get("event_id") or f"ow_{wave.get('id', '')}"),
            status="succeeded",
            reason_code=ReasonCodes.AUTHORITATIVE_CONFIRMATION,
            data=data,
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit confirmation satisfied event: %s",
            _bounded_exception_type(exc),
        )


def emit_execution_confirmation_timeout_event(
    bot: Any,
    *,
    wave: dict,
    confirmations: dict,
    current_epoch: int,
    fresh_surfaces: set[str],
    elapsed_ms: int,
    confirm_ms: int,
    timeout_ms: int,
    level: str = "warning",
) -> None:
    try:
        data = {
            "id": int(wave.get("id", 0) or 0),
            "elapsed_ms": int(elapsed_ms),
            "confirm_ms": int(confirm_ms),
            "timeout_ms": int(timeout_ms),
            "current_epoch": int(current_epoch),
            "confirmations": {
                str(surface): int(epoch)
                for surface, epoch in dict(confirmations or {}).items()
            },
            "fresh_surfaces": sorted(str(surface) for surface in fresh_surfaces),
            "pending_surfaces": sorted(
                str(surface)
                for surface, epoch in dict(confirmations or {}).items()
                if surface not in fresh_surfaces or current_epoch < int(epoch)
            ),
            "planned_cancel": int(wave.get("planned_cancel", 0) or 0),
            "planned_create": int(wave.get("planned_create", 0) or 0),
            "cancel_posted": int(wave.get("cancel_posted", 0) or 0),
            "create_posted": int(wave.get("create_posted", 0) or 0),
            "symbols": list(wave.get("symbols") or []),
        }
        _add_execution_debug_profile(
            bot,
            data,
            event_type=EventTypes.EXECUTION_CONFIRMATION_TIMEOUT,
            wave=wave,
            confirmations=confirmations,
            fresh_surfaces=fresh_surfaces,
        )
        bot._emit_live_event(
            EventTypes.EXECUTION_CONFIRMATION_TIMEOUT,
            level=str(level).lower(),
            component="execution.confirmation",
            tags=(EventTags.EXECUTION, EventTags.CONFIRMATION, EventTags.TIMEOUT),
            cycle_id=bot._current_live_event_cycle_id(),
            order_wave_id=str(wave.get("event_id") or f"ow_{wave.get('id', '')}"),
            status="degraded",
            reason_code=ReasonCodes.AUTHORITATIVE_CONFIRMATION_TIMEOUT,
            data=data,
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit confirmation timeout event: %s",
            _bounded_exception_type(exc),
        )


def emit_risk_mode_changed_event(
    bot: Any,
    *,
    pside: str,
    source: str,
    action: str,
    previous_mode: str | None = None,
    mode: str | None = None,
    symbol: str | None = None,
    symbols: Any = None,
    previous_modes: dict[str, str] | None = None,
    modes: dict[str, str] | None = None,
    reason_code: str | None = None,
) -> None:
    try:
        source_name = str(source or "risk").strip().lower() or "risk"
        action_name = str(action or "changed").strip().lower() or "changed"
        data: dict[str, Any] = {
            "source": source_name,
            "action": action_name,
        }
        if previous_mode is not None:
            data["previous_mode"] = str(previous_mode)
        if mode is not None:
            data["mode"] = str(mode)
        if symbols is not None:
            data["symbols"] = _symbol_sample(symbols)
        if previous_modes is not None:
            data["previous_mode_counts"] = dict(
                sorted(Counter(str(value) for value in previous_modes.values()).items())
            )
        if modes is not None:
            data["mode_counts"] = dict(
                sorted(Counter(str(value) for value in modes.values()).items())
            )
        bot._emit_live_event(
            EventTypes.RISK_MODE_CHANGED,
            level="info",
            component=f"risk.{source_name}.mode",
            tags=(EventTags.RISK, EventTags.MODE, source_name),
            cycle_id=bot._current_live_event_cycle_id(),
            symbol=symbol,
            pside=pside,
            status="succeeded",
            reason_code=reason_code or f"{source_name}_{action_name}",
            data={key: value for key, value in data.items() if value is not None},
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit risk mode changed event pside=%s symbol=%s: %s",
            pside,
            symbol,
            _bounded_exception_type(exc),
        )


def emit_entry_cooldown_delta_anchored_event(
    bot: Any,
    *,
    symbol: str,
    pside: str,
    previous_abs_size: float,
    current_abs_size: float,
    qty_step: float,
    epsilon: float,
    anchor_ts_ms: int,
    text_log_emitted: bool,
) -> None:
    try:
        bot._emit_live_event(
            EventTypes.RISK_ENTRY_COOLDOWN_DELTA_ANCHORED,
            level="warning",
            component="risk.entry_cooldown",
            tags=(EventTags.RISK, EventTags.GATE, EventTags.FALLBACK),
            cycle_id=bot._current_live_event_cycle_id(),
            symbol=str(symbol),
            pside=str(pside),
            status="deferred",
            reason_code=ReasonCodes.RISK_ENTRY_COOLDOWN_POSITION_DELTA,
            data={
                "previous_abs_size": _safe_float(previous_abs_size),
                "current_abs_size": _safe_float(current_abs_size),
                "qty_step": _safe_float(qty_step),
                "epsilon": _safe_float(epsilon),
                "anchor_ts_ms": int(anchor_ts_ms),
                "fallback_source": "exchange_position_delta",
                "text_log_emitted": bool(text_log_emitted),
            },
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit entry cooldown delta event pside=%s symbol=%s: %s",
            pside,
            symbol,
            _bounded_exception_type(exc),
        )


def emit_entry_min_effective_cost_blocked_event(
    bot: Any,
    *,
    symbol: str,
    pside: str,
    projected_initial_cost: float,
    effective_min_cost: float,
    balance: float,
    effective_limit: float,
    entry_initial_qty_fraction: float,
) -> None:
    try:
        bot._emit_live_event(
            EventTypes.ENTRY_MIN_EFFECTIVE_COST_BLOCKED,
            level="info",
            component="entry.min_effective_cost",
            tags=(EventTags.ORDER, EventTags.GATE),
            cycle_id=bot._current_live_event_cycle_id(),
            symbol=str(symbol),
            pside=str(pside),
            status="skipped",
            reason_code=ReasonCodes.MIN_EFFECTIVE_COST_BLOCKED,
            data={
                "projected_initial_cost": _safe_float(projected_initial_cost),
                "effective_min_cost": _safe_float(effective_min_cost),
                "balance": _safe_float(balance),
                "effective_limit": _safe_float(effective_limit),
                "entry_initial_qty_fraction": _safe_float(entry_initial_qty_fraction),
                "action": "skip_create",
            },
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit min effective cost event pside=%s symbol=%s: %s",
            pside,
            symbol,
            _bounded_exception_type(exc),
        )


def _unstuck_status_side_summary(
    info: dict[str, Any],
    *,
    override_limit: int = 8,
) -> dict[str, Any]:
    if info.get("native") is True:
        # Constructed by live.unstuck_diagnostics from a fixed native schema.
        return dict(info)
    status = str(info.get("status") or "unknown")
    out: dict[str, Any] = {"status": status}
    for key in ("allowance", "peak", "change_from_peak_percent", "loss_allowance_fraction"):
        value = _safe_float(info.get(key))
        if value is not None:
            out[key] = value
    allowance = _safe_float(info.get("allowance"))
    if allowance is not None:
        out["over_budget"] = allowance < 0.0
    override_fractions = info.get("override_loss_allowance_fractions")
    if isinstance(override_fractions, dict):
        items = sorted(
            (str(symbol), _safe_float(fraction)) for symbol, fraction in override_fractions.items()
        )
        clean_items = [(symbol, fraction) for symbol, fraction in items if fraction is not None]
        if clean_items:
            out["override_loss_allowance_fraction_count"] = len(clean_items)
            out["override_loss_allowance_fractions"] = {
                symbol: fraction for symbol, fraction in clean_items[:override_limit]
            }
            out["override_loss_allowance_fractions_truncated"] = max(
                0, len(clean_items) - override_limit
            )
    override_allowances = info.get("override_allowances")
    if isinstance(override_allowances, dict):
        items = sorted(
            (str(symbol), _safe_float(allowance))
            for symbol, allowance in override_allowances.items()
        )
        clean_items = [
            (symbol, allowance) for symbol, allowance in items if allowance is not None
        ]
        if clean_items:
            out["override_allowance_count"] = len(clean_items)
            out["override_allowances"] = {
                symbol: allowance for symbol, allowance in clean_items[:override_limit]
            }
            out["override_allowances_truncated"] = max(
                0, len(clean_items) - override_limit
            )
    for key in (
        "next_symbol",
        "next_target_price",
        "next_target_price_offset_fraction",
        "next_unstuck_trigger_price_offset_fraction",
    ):
        value = info.get(key)
        if value is None:
            continue
        if key == "next_symbol":
            out[key] = str(value)
            continue
        number = _safe_float(value)
        if number is not None:
            out[key] = number
    return out


def _trailing_threshold_projection(
    *,
    kind: str,
    pside: str,
    threshold_price: float | None,
    retracement_fraction: float | None,
) -> float | None:
    if threshold_price is None or retracement_fraction is None:
        return None
    if threshold_price <= 0.0 or retracement_fraction < 0.0:
        return None
    if (kind == "entry" and pside == "long") or (kind == "close" and pside == "short"):
        projected = threshold_price * (1.0 + retracement_fraction)
    elif (kind == "entry" and pside == "short") or (kind == "close" and pside == "long"):
        projected = threshold_price * (1.0 - retracement_fraction)
    else:
        return None
    return projected if math.isfinite(projected) else None


def _trailing_status_summary(payload: dict[str, Any]) -> dict[str, Any]:
    kind = str(payload.get("kind") or "unknown")
    pside = str(payload.get("pside") or "unknown")
    threshold_price = _safe_float(payload.get("threshold_price"))
    retracement_fraction = _safe_float(payload.get("retracement_fraction"))
    out: dict[str, Any] = {
        "kind": kind,
        "diagnostics_supported": bool(payload.get("diagnostics_supported", True)),
        "strategy_kind": str(payload.get("strategy_kind") or "") or None,
        "trailing_status": str(
            payload.get("status") or payload.get("trailing_status") or "unknown"
        ),
        "selected_mode": str(payload.get("selected_mode") or "") or None,
        "order_type": str(payload.get("order_type") or "") or None,
        "triggered": bool(payload.get("triggered", False)),
        "threshold_met": (
            bool(payload["threshold_met"])
            if payload.get("threshold_met") is not None
            else None
        ),
        "retracement_met": (
            bool(payload["retracement_met"])
            if payload.get("retracement_met") is not None
            else None
        ),
        "threshold_fraction": _safe_float(payload.get("threshold_fraction")),
        "threshold_price": threshold_price,
        "retracement_fraction": retracement_fraction,
        "retracement_price": _safe_float(payload.get("retracement_price")),
        "threshold_projection_retracement_price": _trailing_threshold_projection(
            kind=kind,
            pside=pside,
            threshold_price=threshold_price,
            retracement_fraction=retracement_fraction,
        ),
        "current_price": _safe_float(payload.get("current_price")),
        "position_price": _safe_float(payload.get("position_price")),
        "position_size": _safe_float(payload.get("position_size")),
        "current_price_change_from_threshold_fraction": _safe_float(
            payload.get("current_price_change_from_threshold_fraction")
        ),
        "current_price_change_from_retracement_fraction": _safe_float(
            payload.get("current_price_change_from_retracement_fraction")
        ),
        "unsupported_reason": str(payload.get("unsupported_reason") or "") or None,
        "changed": bool(payload.get("changed", False)),
        "operator_visible": bool(payload.get("operator_visible", True)),
    }
    summary = {key: value for key, value in out.items() if value is not None}
    # Preserve explicit diagnostic absence rather than turning it into a negative
    # comparison or omitting the producer's availability explanation.
    for name in ("threshold", "retracement"):
        for field in (
            f"{name}_fraction", f"{name}_price", f"{name}_met",
            f"current_price_change_from_{name}_fraction",
        ):
            if field in payload and payload[field] is None:
                summary[field] = None
            status = payload.get(f"{field}_status")
            if status in ("available", "unavailable", "not_required"):
                summary[f"{field}_status"] = status
            reason = payload.get(f"{field}_reason")
            if reason in (
                "projection_fraction_unavailable", "projection_fraction_non_finite",
                "trailing_extremum_non_finite",
                "trailing_extremum_uninitialized", "position_price_non_finite",
                "projected_price_overflow", "current_price_non_finite",
                "projected_change_overflow",
            ):
                summary[f"{field}_reason"] = reason
    if payload.get("projection_status") in ("available", "unavailable"):
        summary["projection_status"] = payload["projection_status"]
    return summary


def emit_trailing_status_event(
    bot: Any,
    *,
    symbol: str,
    pside: str,
    kind: str,
    payload: dict[str, Any],
    changed: bool,
    operator_visible: bool,
) -> None:
    try:
        data = _trailing_status_summary(
            {
                **dict(payload or {}),
                "kind": str(kind),
                "pside": str(pside),
                "changed": bool(changed),
                "operator_visible": bool(operator_visible),
            }
        )
        bot._emit_live_event(
            EventTypes.TRAILING_STATUS,
            level="info",
            component="risk.trailing.status",
            tags=(EventTags.RISK, EventTags.TRAILING, EventTags.POSITION),
            cycle_id=bot._current_live_event_cycle_id(),
            symbol=str(symbol),
            pside=str(pside),
            status="succeeded",
            reason_code=ReasonCodes.TRAILING_STATUS,
            data=data,
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit trailing status event symbol=%s pside=%s kind=%s: %s",
            symbol,
            pside,
            kind,
            _bounded_exception_type(exc),
        )


def emit_unstuck_status_event(
    bot: Any,
    *,
    side_statuses: dict[str, dict[str, Any]],
    changed: bool,
    operator_visible: bool,
):
    try:
        sides = {
            str(pside): _unstuck_status_side_summary(dict(info or {}))
            for pside, info in sorted((side_statuses or {}).items())
        }
        status_counts = dict(
            sorted(
                Counter(
                    str(info.get("status") or "unknown") for info in sides.values()
                ).items()
            )
        )
        over_budget_sides = sorted(
            pside for pside, info in sides.items() if bool(info.get("over_budget"))
        )
        return bot._emit_live_event(
            EventTypes.UNSTUCK_STATUS,
            require_enqueue=True,
            defer_sync_sinks_until_enqueued=True,
            level="info",
            component="risk.unstuck.status",
            tags=(EventTags.RISK, EventTags.UNSTUCK, EventTags.SUMMARY),
            cycle_id=bot._current_live_event_cycle_id(),
            status="succeeded",
            reason_code=ReasonCodes.UNSTUCK_STATUS,
            data={
                "changed": bool(changed),
                "operator_visible": bool(operator_visible),
                "status_counts": status_counts,
                "over_budget_sides": over_budget_sides,
                "sides": sides,
            },
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit unstuck status event: %s",
            _bounded_exception_type(exc),
        )


def emit_unstuck_selection_event(
    bot: Any,
    *,
    symbol: str,
    pside: str,
    entry_price: float,
    current_price: float,
    allowance: float,
    changed: bool,
) -> None:
    try:
        from live.diagnostic_valuation import observe_signed_entry_distance_fraction

        entry = _safe_float(entry_price)
        current = _safe_float(current_price)
        data = {
            "changed": bool(changed),
            "entry_price": entry,
            "current_price": current,
            "signed_entry_distance_fraction": observe_signed_entry_distance_fraction(
                pside, entry, current
            ),
            "allowance": _safe_float(allowance),
        }
        bot._emit_live_event(
            EventTypes.UNSTUCK_SELECTION,
            level="info",
            component="risk.unstuck.selection",
            tags=(EventTags.RISK, EventTags.UNSTUCK, EventTags.SELECTION),
            cycle_id=bot._current_live_event_cycle_id(),
            symbol=str(symbol),
            pside=str(pside),
            status="succeeded",
            reason_code=ReasonCodes.UNSTUCK_SELECTION,
            data={key: value for key, value in data.items() if value is not None},
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit unstuck selection event pside=%s symbol=%s: %s",
            pside,
            symbol,
            _bounded_exception_type(exc),
        )


def publish_committed_balance_observation(bot: Any) -> None:
    """Report committed account balances without I/O or execution scheduling.

    These transient anchors belong only to presentation, never reconciliation.
    Equity reuses available position-log valuations without weakening trading freshness.
    """
    try:
        from live.diagnostic_valuation import balance_equity_observation

        raw = bot.get_raw_balance()
        snapped = bot.get_hysteresis_snapped_balance()
        composition = getattr(bot, "_balance_composition", None)
        signature = (raw, snapped, balance_composition_signature(composition))
        previous = getattr(bot, "_balance_observation_signature", None)
        if previous is not None and not balance_observation_changed(previous, signature):
            return
        initial = previous is None
        valuation = balance_equity_observation(bot, balance_raw=raw, now_ms=int(utc_ms()))
        published = emit_balance_changed_event(
            bot,
            previous_balance_raw=0.0 if initial else previous[0],
            balance_raw=raw,
            previous_balance_snapped=0.0 if initial else previous[1],
            balance_snapped=snapped,
            equity=valuation["equity"],
            equity_observation=valuation,
            source="REST",
            balance_composition=composition,
            initial_snapshot=initial,
            require_enqueue=True,
            console_fallback=not (
                getattr(bot, "live_event_console_enabled", False)
                and getattr(getattr(bot, "_live_event_pipeline", None), "console_sink", None) is not None
            ),
        )
        if published:
            bot._balance_observation_signature = signature
    except Exception as exc:
        logging.debug(
            "[event] failed to publish committed balance observation: %s",
            _bounded_exception_type(exc),
        )


def emit_balance_changed_event(
    bot: Any,
    *,
    previous_balance_raw: float,
    balance_raw: float,
    previous_balance_snapped: float,
    balance_snapped: float,
    equity: float | None,
    source: str,
    equity_observation: dict | None = None,
    balance_composition: Any = None,
    initial_snapshot: bool = False,
    console_fallback: bool = False,
    require_enqueue: bool = False,
) -> bool:
    published = False
    try:
        raw_delta = float(balance_raw) - float(previous_balance_raw)
        snapped_delta = float(balance_snapped) - float(previous_balance_snapped)
        data = {
            "previous_balance_raw": float(previous_balance_raw),
            "balance_raw": float(balance_raw),
            "balance_raw_delta": raw_delta,
            "previous_balance_snapped": float(previous_balance_snapped),
            "balance_snapped": float(balance_snapped),
            "balance_snapped_delta": snapped_delta,
            "equity": None if equity is None else float(equity),
            "source": str(source),
        }
        if equity_observation is not None:
            for key in ("equity_estimated", "equity_valuation_source",
                        "equity_observation_age_ms", "equity_unavailable_reason"):
                if key in equity_observation:
                    data[key] = equity_observation[key]
        if initial_snapshot:
            data["initial_snapshot"] = True
        composition = public_balance_composition(balance_composition)
        if composition is not None:
            data["balance_composition"] = composition
        if console_fallback and (
            initial_snapshot or balance_delta_is_material(previous_balance_snapped, balance_snapped)
        ):
            try:
                logging.info(format_console_event(LiveEvent(EventTypes.BALANCE_CHANGED, data=data)))
                published = True
            except Exception as exc:
                logging.debug("[event] balance console fallback failed: %s", _bounded_exception_type(exc))
        enqueue_kwargs = (
            {"require_enqueue": True, "defer_sync_sinks_until_enqueued": True}
            if require_enqueue else {}
        )
        emitted = bot._emit_live_event(
            EventTypes.BALANCE_CHANGED,
            level="info",
            component="account.balance",
            tags=(EventTags.ACCOUNT, EventTags.BALANCE),
            cycle_id=bot._current_live_event_cycle_id(),
            status="succeeded",
            reason_code=ReasonCodes.BALANCE_CHANGED,
            data=data,
            **enqueue_kwargs,
        )
        published = published or emitted is not None
    except Exception as exc:
        logging.debug(
            "[event] failed to emit balance changed event: %s",
            _bounded_exception_type(exc),
        )

    return published


def _fill_coverage_summary(status: Any) -> dict[str, Any]:
    if not isinstance(status, dict):
        return {}
    data: dict[str, Any] = {}
    if "ready" in status:
        data["ready"] = bool(status.get("ready"))
    for key in ("reason", "history_scope", "gap_reason"):
        value = status.get(key)
        if value is not None:
            data[key] = str(value)[:160]
    for key in ("covered_start_ms", "oldest_event_ts", "gap_start_ts", "gap_end_ts"):
        value = _safe_int(status.get(key))
        if value is not None:
            data[key] = value
    return data


def _fill_refresh_debug_payload(
    *,
    coverage_before: Any = None,
    coverage_after: Any = None,
    event_count_before: int | None = None,
    event_count_after: int | None = None,
    new_count: int | None = None,
    enriched_count: int | None = None,
    pending_pnl_count: int | None = None,
    degraded_pnl_count: int | None = None,
) -> dict[str, Any]:
    before_count = _safe_int(event_count_before)
    after_count = _safe_int(event_count_after)
    new_value = _safe_int(new_count)
    enriched_value = _safe_int(enriched_count)
    pending_value = _safe_int(pending_pnl_count)
    degraded_value = _safe_int(degraded_pnl_count)
    data: dict[str, Any] = {
        "coverage_before_keys": _mapping_key_sample(coverage_before),
        "coverage_after_keys": _mapping_key_sample(coverage_after),
        "event_count_before": before_count,
        "event_count_after": after_count,
        "new_count": new_value,
        "enriched_count": enriched_value,
        "pending_pnl_count": pending_value,
        "degraded_pnl_count": degraded_value,
    }
    if before_count is not None and after_count is not None:
        data["event_count_delta"] = int(after_count) - int(before_count)
    if isinstance(coverage_before, dict):
        data["coverage_before_ready"] = bool(coverage_before.get("ready", False))
        reason = coverage_before.get("reason")
        if reason is not None:
            data["coverage_before_reason"] = str(reason)[:160]
    if isinstance(coverage_after, dict):
        data["coverage_after_ready"] = bool(coverage_after.get("ready", False))
        reason = coverage_after.get("reason")
        if reason is not None:
            data["coverage_after_reason"] = str(reason)[:160]
    if isinstance(coverage_before, dict) and isinstance(coverage_after, dict):
        before_ready = bool(coverage_before.get("ready", False))
        after_ready = bool(coverage_after.get("ready", False))
        if before_ready != after_ready:
            data["coverage_ready_transition"] = f"{before_ready}->{after_ready}"
    return {key: value for key, value in data.items() if value not in (None, [], {})}


def _best_effort_fill_refresh_debug_payload(**kwargs: Any) -> dict[str, Any] | None:
    try:
        return _fill_refresh_debug_payload(**kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to build fill refresh debug payload: %s",
            _bounded_exception_type(exc),
        )
        return None


def _fill_ingested_debug_payload(
    event: Any,
    *,
    payload: dict | None = None,
) -> dict[str, Any]:
    fill_payload = payload if isinstance(payload, dict) else {}
    source_ids = list(getattr(event, "source_ids", []) or [])
    data: dict[str, Any] = {
        "payload_keys": _mapping_key_sample(fill_payload),
        "payload_key_count": len(fill_payload),
        "source_ids_count": len(source_ids),
        "has_client_order_id": bool(getattr(event, "client_order_id", None)),
        "has_fee": getattr(event, "fee", None) is not None,
        "has_fee_paid": getattr(event, "fee_paid", None) is not None,
        "has_pnl": getattr(event, "pnl", None) is not None,
        "pnl_status": str(getattr(event, "pnl_status", "") or "")[:80] or None,
    }
    return {key: value for key, value in data.items() if value not in (None, [], {})}


def _best_effort_fill_ingested_debug_payload(
    event: Any,
    *,
    payload: dict | None = None,
) -> dict[str, Any] | None:
    try:
        return _fill_ingested_debug_payload(event, payload=payload)
    except Exception as exc:
        logging.debug(
            "[event] failed to build fill ingested debug payload: %s",
            _bounded_exception_type(exc),
        )
        return None


def _emit_fills_refresh_summary_event_unchecked(
    bot: Any,
    *,
    source: str,
    refresh_mode: str,
    status: str,
    reason_code: str,
    elapsed_ms: int,
    lookback: Any = None,
    history_scope: str | None = None,
    event_count_before: int | None = None,
    event_count_after: int | None = None,
    new_count: int | None = None,
    enriched_count: int | None = None,
    pending_pnl_count: int | None = None,
    degraded_pnl_count: int | None = None,
    coverage_before: dict[str, Any] | None = None,
    coverage_after: dict[str, Any] | None = None,
    overlap_minutes: float | None = None,
    refresh_work: dict[str, Any] | None = None,
    retry_count: int | None = None,
    next_retry_in_ms: int | None = None,
    start_ms: int | None = None,
    end_ms: int | None = None,
    doctor_mode: str | None = None,
    doctor_action: str | None = None,
    auto_repair: bool | None = None,
    anomaly_events: int | None = None,
    repaired: bool | None = None,
    degraded_events_after: int | None = None,
    legacy_files_quarantined: int | None = None,
    quarantine_created: bool | None = None,
    quarantine_reason: str | None = None,
    error: BaseException | None = None,
    level: str = "debug",
) -> None:
    coverage_before_summary = _fill_coverage_summary(coverage_before)
    coverage_after_summary = _fill_coverage_summary(coverage_after)
    data: dict[str, Any] = {
        "source": str(source),
        "refresh_mode": str(refresh_mode),
        "elapsed_ms": max(0, int(elapsed_ms)),
        "lookback": str(lookback) if lookback is not None else None,
        "history_scope": str(history_scope) if history_scope is not None else None,
        "event_count_before": _safe_int(event_count_before),
        "event_count_after": _safe_int(event_count_after),
        "new_count": _safe_int(new_count),
        "enriched_count": _safe_int(enriched_count),
        "pending_pnl_count": _safe_int(pending_pnl_count),
        "degraded_pnl_count": _safe_int(degraded_pnl_count),
    }
    if refresh_work is not None:
        data["refresh_work"] = refresh_work
    if coverage_before_summary:
        data["coverage_before"] = coverage_before_summary
        if "ready" in coverage_before_summary:
            data["coverage_ready_before"] = coverage_before_summary["ready"]
        if "reason" in coverage_before_summary:
            data["coverage_reason_before"] = coverage_before_summary["reason"]
    if coverage_after_summary:
        data["coverage_after"] = coverage_after_summary
        if "ready" in coverage_after_summary:
            data["coverage_ready_after"] = coverage_after_summary["ready"]
        if "reason" in coverage_after_summary:
            data["coverage_reason_after"] = coverage_after_summary["reason"]
    overlap = _safe_float(overlap_minutes)
    if overlap is not None:
        data["overlap_minutes"] = overlap
    retry_value = _safe_int(retry_count)
    if retry_value is not None:
        data["retry_count"] = retry_value
    next_retry_value = _safe_int(next_retry_in_ms)
    if next_retry_value is not None:
        data["next_retry_in_ms"] = max(0, next_retry_value)
    start_value = _safe_int(start_ms)
    if start_value is not None:
        data["start_ms"] = start_value
    end_value = _safe_int(end_ms)
    if end_value is not None:
        data["end_ms"] = end_value
    if doctor_mode is not None:
        data["doctor_mode"] = str(doctor_mode)
    if doctor_action is not None:
        data["doctor_action"] = str(doctor_action)
    if auto_repair is not None:
        data["auto_repair"] = bool(auto_repair)
    anomaly_value = _safe_int(anomaly_events)
    if anomaly_value is not None:
        data["anomaly_events"] = anomaly_value
    if repaired is not None:
        data["repaired"] = bool(repaired)
    degraded_value = _safe_int(degraded_events_after)
    if degraded_value is not None:
        data["degraded_events_after"] = degraded_value
    quarantined_value = _safe_int(legacy_files_quarantined)
    if quarantined_value is not None:
        data["legacy_files_quarantined"] = quarantined_value
    if quarantine_created is not None:
        data["quarantine_created"] = bool(quarantine_created)
    if quarantine_reason is not None:
        data["quarantine_reason"] = str(quarantine_reason)
    if error is not None:
        data["error_type"] = _bounded_exception_type(error)
    if live_event_debug_profile_enabled(bot, "fills"):
        debug = _best_effort_fill_refresh_debug_payload(
            coverage_before=coverage_before,
            coverage_after=coverage_after,
            event_count_before=event_count_before,
            event_count_after=event_count_after,
            new_count=new_count,
            enriched_count=enriched_count,
            pending_pnl_count=pending_pnl_count,
            degraded_pnl_count=degraded_pnl_count,
        )
        if debug:
            data["debug_profile"] = "fills"
            data["debug"] = debug
    _safe_emit(
        bot,
        EventTypes.FILLS_REFRESH_SUMMARY,
        level=(
            "warning"
            if data["elapsed_ms"] >= FILLS_REFRESH_SLOW_WARNING_MS
            and str(level).lower() not in ("error", "critical")
            else str(level).lower()
        ),
        component="fills.refresh",
        tags=(EventTags.FILLS, EventTags.REFRESH, EventTags.COVERAGE),
        cycle_id=current_live_event_cycle_id(bot),
        status=str(status),
        reason_code=str(reason_code),
        data={key: value for key, value in data.items() if value is not None},
    )


def emit_fills_refresh_summary_event(bot: Any, *args: Any, **kwargs: Any) -> None:
    try:
        _emit_fills_refresh_summary_event_unchecked(bot, *args, **kwargs)
    except Exception as exc:
        logging.debug(
            "[event] failed to emit fills refresh summary event: %s",
            _bounded_exception_type(exc),
        )


def emit_fill_corrected_event(bot: Any, event: Any, *, previous_net: float, delta: float) -> None:
    """An amendment belongs to the original fill, never to the new-fill stream."""
    try:
        from fill_events_manager import fill_event_fee_fields

        bot._emit_live_event(
            EventTypes.FILL_CORRECTED,
            level="info",
            component="fills.ingest",
            tags=(EventTags.FILL, EventTags.ORDER),
            cycle_id=current_live_event_cycle_id(bot),
            symbol=getattr(event, "symbol", None),
            status="succeeded",
            data={
                "fill_id_hash": _event_fingerprint(event.id),
                "timestamp": int(event.timestamp),
                "previous_net_pnl": previous_net,
                "pnl": float(event.pnl),
                "health_pnl_delta": delta,
                **fill_event_fee_fields(event),
            },
        )
    except Exception as exc:
        logging.debug("[event] fill correction unavailable error_type=%s", _bounded_exception_type(exc))


def emit_fill_ingested_event(
    bot: Any,
    event: Any,
    *,
    payload: dict | None = None,
    operator_visible: bool = True,
) -> None:
    try:
        fill_payload = dict(payload or {})
        fill_id = getattr(event, "id", None)
        from live.realized_close_admission import fill_exchange_order_ids
        from fill_events_manager import fill_event_fee_fields

        order_ids = set(fill_exchange_order_ids(event))
        direct_order_id = getattr(event, "order_id", None)
        if direct_order_id not in (None, ""):
            order_ids.add(str(direct_order_id))
        client_order_id = getattr(event, "client_order_id", None)
        source_ids = list(getattr(event, "source_ids", []) or [])
        data = {
            "fill_id_hash": _event_fingerprint(fill_id),
            "client_order_id_short": _short_order_id(client_order_id),
            "timestamp": int(getattr(event, "timestamp", 0) or 0),
            "qty": _safe_float(getattr(event, "qty", None)),
            "price": _safe_float(getattr(event, "price", None)),
            "pnl": _safe_float(getattr(event, "pnl", None)),
            **fill_event_fee_fields(event),
            "pb_order_type": str(getattr(event, "pb_order_type", "") or "").lower(),
            "pnl_status": str(
                getattr(event, "pnl_status", "complete") or "complete"
            ).lower()[:80],
            "operator_visible": bool(operator_visible),
            "source_ids_count": len(source_ids),
        }
        for key in ("qty", "price", "pnl", "fee", "pb_order_type", "timestamp"):
            if key in fill_payload and data.get(key) is None:
                data[key] = fill_payload.get(key)
        if live_event_debug_profile_enabled(bot, "fills"):
            debug = _best_effort_fill_ingested_debug_payload(
                event, payload=fill_payload
            )
            if debug:
                data["debug_profile"] = "fills"
                data["debug"] = debug
        bot._emit_live_event(
            EventTypes.FILL_INGESTED,
            level="info",
            component="fills.ingest",
            tags=(EventTags.FILL, EventTags.ORDER),
            cycle_id=bot._current_live_event_cycle_id(),
            symbol=getattr(event, "symbol", None),
            pside=str(getattr(event, "position_side", "") or "").lower() or None,
            side=str(getattr(event, "side", "") or "").lower() or None,
            order_id=next(iter(order_ids)) if len(order_ids) == 1 else None,
            client_order_id=str(client_order_id) if client_order_id else None,
            status="succeeded",
            reason_code=ReasonCodes.NEW_FILL,
            data={key: value for key, value in data.items() if value is not None},
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit fill ingested event: %s",
            _bounded_exception_type(exc),
        )


def emit_fills_ingested_summary_event(
    bot: Any,
    *,
    count: int,
    known_net_realized_pnl: float,
    known_pnl_count: int,
    pending_pnl_count: int,
) -> None:
    try:
        bot._emit_live_event(
            EventTypes.FILLS_INGESTED_SUMMARY,
            level="info",
            component="fills.ingest",
            tags=(EventTags.FILLS, EventTags.FILL, EventTags.SUMMARY),
            cycle_id=bot._current_live_event_cycle_id(),
            status="succeeded",
            reason_code=ReasonCodes.NEW_FILL_BATCH,
            data={
                "count": max(0, int(count)),
                "known_net_realized_pnl": _safe_finite_float(known_net_realized_pnl),
                "known_pnl_count": max(0, int(known_pnl_count)),
                "pending_pnl_count": max(0, int(pending_pnl_count)),
            },
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit fills ingested summary event: %s",
            _bounded_exception_type(exc),
        )


def emit_position_changed_event(
    bot: Any,
    *,
    symbol: str,
    pside: str,
    action: str,
    old: dict,
    new: dict,
    wallet_exposure: float,
    wel_ratio: float,
    wele_ratio: float,
    twel_ratio: float,
    signed_entry_distance_fraction: float | None,
    upnl: float,
    last_price: float | None,
) -> None:
    try:
        old_size = _safe_float(old.get("size")) or 0.0
        new_size = _safe_float(new.get("size")) or 0.0
        old_price = _safe_float(old.get("price")) or 0.0
        new_price = _safe_float(new.get("price")) or 0.0
        entry_distance = _safe_finite_float(signed_entry_distance_fraction)
        entry_distance_data = (
            {"signed_entry_distance_fraction": entry_distance}
            if entry_distance is not None
            else {}
        )
        status = "succeeded"
        reason_code = str(action).strip().replace(" ", "_") or "position_changed"
        bot._emit_live_event(
            EventTypes.POSITION_CHANGED,
            level="info",
            component="account.position",
            tags=(EventTags.ACCOUNT, EventTags.POSITION),
            cycle_id=bot._current_live_event_cycle_id(),
            symbol=symbol,
            pside=pside,
            status=status,
            reason_code=reason_code,
            data={
                "action": str(action).strip(),
                "old_size": old_size,
                "new_size": new_size,
                "size_delta": new_size - old_size,
                "old_price": old_price,
                "new_price": new_price,
                "last_price": _safe_float(last_price),
                "wallet_exposure": float(wallet_exposure),
                "wel_ratio": float(wel_ratio),
                "wele_ratio": float(wele_ratio),
                "twel_ratio": float(twel_ratio),
                **entry_distance_data,
                "upnl": float(upnl),
            },
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit position changed event: %s",
            _bounded_exception_type(exc),
        )
