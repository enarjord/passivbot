from __future__ import annotations

import asyncio
import logging
import math
import os
import sys
from threading import Event
from copy import deepcopy
from typing import Any, Iterable, Optional

import numpy as np
import passivbot_rust as pbr

from candlestick_manager import ONE_MIN_MS
from fill_events_manager import _read_fill_raw
from live.diagnostic_safety import bounded_exception_type
from live.diagnostic_valuation import observe_signed_entry_distance_fraction
from live.event_bus import EventTypes, ReasonCodes
from live.console_health import ordinary_progress_payload
from live import ordinary_diagnostics
from trailing_diagnostics import (
    build_trailing_close_diagnostic,
    build_trailing_entry_diagnostic,
    build_trailing_martingale_close_diagnostic,
    normalize_trailing_extrema,
    log_range_input_required,
)
from risk_limits import (
    effective_we_excess_allowance_fraction,
)
from utils import utc_ms

try:
    import psutil  # type: ignore
except Exception:
    psutil = None

try:
    import resource  # type: ignore
except Exception:
    resource = None

_PROCESS_CPU_PERCENT_PROBE: Any = None


def _psutil_probe_errors() -> tuple[type[BaseException], ...]:
    error_types: tuple[type[BaseException], ...] = (
        OSError,
        RuntimeError,
        ValueError,
        AttributeError,
    )
    if psutil is not None:
        psutil_error = getattr(psutil, "Error", None)
        if isinstance(psutil_error, type):
            error_types = error_types + (psutil_error,)
    return error_types


def _get_process_rss_bytes() -> Optional[int]:
    """Return current process RSS in bytes or None if unavailable."""
    try:
        if psutil is not None:
            return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        pass
    if resource is not None:
        try:
            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform.startswith("linux"):
                usage = int(usage) * 1024
            else:
                usage = int(usage)
            return int(usage)
        except Exception:
            pass
    return None


def _get_process_memory_percent() -> Optional[float]:
    """Return current process memory percentage when psutil is available."""
    try:
        if psutil is not None:
            return float(psutil.Process(os.getpid()).memory_percent())
    except Exception as exc:
        logging.debug("[monitor] memory percent probe unavailable: %s", exc)
    return None


def _finite_non_negative_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0.0:
        return None
    return number


def _finite_non_negative_int(value: Any) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if number < 0:
        return None
    return number


def _get_system_memory_payload() -> dict[str, Any]:
    """Return optional system memory/swap pressure when psutil is available."""
    payload: dict[str, Any] = {}
    if psutil is None:
        return payload
    try:
        memory = psutil.virtual_memory()
        fields = {
            "system_memory_total_bytes": _finite_non_negative_int(
                getattr(memory, "total", None)
            ),
            "system_memory_available_bytes": _finite_non_negative_int(
                getattr(memory, "available", None)
            ),
            "system_memory_percent": _finite_non_negative_float(
                getattr(memory, "percent", None)
            ),
        }
        payload.update(
            {key: value for key, value in fields.items() if value is not None}
        )
    except _psutil_probe_errors() as exc:
        logging.debug("[monitor] system memory probe unavailable: %s", exc)
    try:
        swap = psutil.swap_memory()
        fields = {
            "swap_total_bytes": _finite_non_negative_int(getattr(swap, "total", None)),
            "swap_used_bytes": _finite_non_negative_int(getattr(swap, "used", None)),
            "swap_percent": _finite_non_negative_float(getattr(swap, "percent", None)),
        }
        payload.update(
            {key: value for key, value in fields.items() if value is not None}
        )
    except _psutil_probe_errors() as exc:
        logging.debug("[monitor] swap memory probe unavailable: %s", exc)
    return payload


def _get_process_cpu_percent() -> Optional[float]:
    """Return non-blocking process CPU percentage when psutil is available."""
    if psutil is None:
        return None
    global _PROCESS_CPU_PERCENT_PROBE
    try:
        if _PROCESS_CPU_PERCENT_PROBE is None:
            _PROCESS_CPU_PERCENT_PROBE = psutil.Process(os.getpid())
            _PROCESS_CPU_PERCENT_PROBE.cpu_percent(interval=None)
            return None
        return float(_PROCESS_CPU_PERCENT_PROBE.cpu_percent(interval=None))
    except _psutil_probe_errors() as exc:
        _PROCESS_CPU_PERCENT_PROBE = None
        logging.debug("[monitor] cpu percent probe unavailable: %s", exc)
    return None


def _get_open_fd_count() -> Optional[int]:
    """Return current open file descriptor count when the platform exposes it."""
    try:
        if psutil is not None:
            process = psutil.Process(os.getpid())
            num_fds = getattr(process, "num_fds", None)
            if callable(num_fds):
                return int(num_fds())
    except Exception as exc:
        logging.debug("[monitor] psutil fd-count probe unavailable: %s", exc)
    proc_fd = "/proc/self/fd"
    try:
        if os.path.isdir(proc_fd):
            return int(len(os.listdir(proc_fd)))
    except Exception as exc:
        logging.debug("[monitor] proc fd-count probe unavailable: %s", exc)
    return None


def _get_loadavg_payload() -> dict[str, Any]:
    """Return system load averages and CPU count when available."""
    payload: dict[str, Any] = {}
    try:
        one, five, fifteen = os.getloadavg()
        payload.update(
            {
                "loadavg_1m": float(one),
                "loadavg_5m": float(five),
                "loadavg_15m": float(fifteen),
            }
        )
    except (AttributeError, OSError):
        pass
    cpu_count = os.cpu_count()
    if cpu_count is not None:
        payload["cpu_count"] = int(cpu_count)
    return payload


def _calc_monitor_pnl(position_side, entry_price, close_price, qty, c_mult):
    """Calculate trade PnL using the same Rust helpers as the live bot."""
    try:
        if isinstance(position_side, str):
            if position_side == "long":
                return pbr.calc_pnl_long(entry_price, close_price, qty, c_mult)
            return pbr.calc_pnl_short(entry_price, close_price, qty, c_mult)
        return pbr.calc_pnl_long(entry_price, close_price, qty, c_mult)
    except Exception:
        raise


def _normalize_higher_is_better(values: list[float]) -> list[float]:
    if not values:
        return []
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return [1.0 for _ in values]
    min_value = min(finite)
    max_value = max(finite)
    if abs(max_value - min_value) <= 1e-12:
        return [1.0 if math.isfinite(value) else 0.0 for value in values]
    return [
        ((value - min_value) / (max_value - min_value)) if math.isfinite(value) else 0.0
        for value in values
    ]


def _normalize_lower_is_better(values: list[float]) -> list[float]:
    if not values:
        return []
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return [1.0 for _ in values]
    min_value = min(finite)
    max_value = max(finite)
    if abs(max_value - min_value) <= 1e-12:
        return [1.0 if math.isfinite(value) else 0.0 for value in values]
    return [
        ((max_value - value) / (max_value - min_value)) if math.isfinite(value) else 0.0
        for value in values
    ]


def _monitor_record_event(
    self,
    kind: str,
    tags: Iterable[str],
    payload: Optional[dict] = None,
    *,
    symbol: Optional[str] = None,
    pside: Optional[str] = None,
    ts: Optional[int] = None,
) -> Optional[dict]:
    publisher = getattr(self, "monitor_publisher", None)
    if publisher is None:
        return None
    return publisher.record_event(
        kind, tags, payload, ts=ts, symbol=symbol, pside=pside
    )


def _monitor_record_error(
    self,
    kind: str,
    error: Exception,
    *,
    tags: Optional[Iterable[str]] = None,
    payload: Optional[dict] = None,
    symbol: Optional[str] = None,
    pside: Optional[str] = None,
    ts: Optional[int] = None,
) -> Optional[dict]:
    publisher = getattr(self, "monitor_publisher", None)
    if publisher is None:
        return None
    return publisher.record_error(
        kind,
        error,
        tags=tags,
        payload=payload,
        ts=ts,
        symbol=symbol,
        pside=pside,
    )


def _monitor_emit_stop(
    self, reason: str, *, ts: Optional[int] = None, payload: Optional[dict] = None
) -> Optional[dict]:
    if getattr(self, "_monitor_stop_emitted", False):
        return None
    self._monitor_stop_emitted = True
    stop_payload = {"reason": str(reason)}
    if payload:
        stop_payload.update(payload)
    event = self._monitor_record_event(
        "bot.stop",
        ("bot", "lifecycle", "stop"),
        stop_payload,
        ts=ts,
    )
    if str(reason) != "shutdown_gracefully" and not getattr(
        self, "_live_event_bot_stopped_emitted", False
    ):
        emit_live_event = getattr(self, "_emit_live_event", None)
        if callable(emit_live_event):
            try:
                status = (
                    "failed"
                    if reason in {ReasonCodes.STARTUP_ERROR, ReasonCodes.RUNTIME_ERROR}
                    else "skipped"
                )
                emit_live_event(
                    EventTypes.BOT_STOPPED,
                    level="info",
                    component="lifecycle",
                    tags=("bot", "lifecycle", "stop"),
                    status=status,
                    reason_code=str(reason),
                    data=stop_payload,
                )
                self._live_event_bot_stopped_emitted = True
            except Exception as exc:
                logging.debug(
                    "[monitor] failed to emit structured terminal stop: %s", exc
                )
    return event


def _monitor_hsl_section(self, *, now_ms):
    from live.hsl_diagnostics import snapshot

    return snapshot(self, now_ms=now_ms)


def _monitor_order_payload(self, order: dict, *, source: str) -> dict:
    payload = {
        "id": order.get("id"),
        "custom_id": order.get("custom_id"),
        "side": order.get("side"),
        "position_side": order.get("position_side"),
        "qty": abs(float(order.get("qty", 0.0) or 0.0)),
        "price": float(order.get("price", 0.0) or 0.0),
        "reduce_only": bool(
            order.get("reduce_only")
            or (order.get("position_side") == "long" and order.get("side") == "sell")
            or (order.get("position_side") == "short" and order.get("side") == "buy")
        ),
        "pb_order_type": self._resolve_pb_order_type(order),
        "source": source,
    }
    if order.get("_context"):
        payload["context"] = str(order["_context"])
    if order.get("_reason"):
        payload["reason"] = str(order["_reason"])
    if isinstance(order.get("_delta"), dict):
        payload["delta"] = dict(order["_delta"])
    return {k: v for k, v in payload.items() if v is not None}


def _monitor_fill_payload(self, event) -> dict:
    payload = {
        "id": getattr(event, "id", None),
        "timestamp": int(getattr(event, "timestamp", 0) or 0),
        "symbol": getattr(event, "symbol", None),
        "side": str(getattr(event, "side", "") or "").lower(),
        "position_side": str(getattr(event, "position_side", "") or "").lower(),
        "qty": float(getattr(event, "qty", 0.0) or 0.0),
        "price": float(getattr(event, "price", 0.0) or 0.0),
        "pnl": float(getattr(event, "pnl", 0.0) or 0.0),
        "fee": float(getattr(event, "fee", 0.0) or 0.0),
        "pb_order_type": str(getattr(event, "pb_order_type", "") or "").lower(),
        "client_order_id": getattr(event, "client_order_id", None),
        "source_ids": list(getattr(event, "source_ids", []) or []),
    }
    provenance = getattr(event, "provenance", {}) or {}
    if provenance:
        payload["provenance"] = dict(provenance)
    return {k: v for k, v in payload.items() if v is not None}


def _monitor_record_fill_history(self, event) -> Optional[dict]:
    publisher = getattr(self, "monitor_publisher", None)
    if publisher is None:
        return None
    return publisher.record_fill(
        self._monitor_fill_payload(event),
        symbol=getattr(event, "symbol", None),
        pside=str(getattr(event, "position_side", "") or "").lower() or None,
        ts=int(getattr(event, "timestamp", 0) or 0) or None,
        raw_payload=_read_fill_raw(event),
    )


def _monitor_record_price_ticks(
    self,
    last_prices: dict[str, float],
    *,
    ts: Optional[int] = None,
    source: Optional[str] = None,
) -> int:
    publisher = getattr(self, "monitor_publisher", None)
    if publisher is None:
        return 0
    emitted = 0
    for symbol in sorted(last_prices):
        try:
            price = float(last_prices[symbol])
        except Exception:
            continue
        if not math.isfinite(price) or price <= 0.0:
            continue
        if publisher.record_price_tick(symbol, price, ts=ts, source=source) is not None:
            emitted += 1
    return emitted


def _monitor_handle_candlestick_persist(
    self,
    symbol: str,
    timeframe: str,
    batch: np.ndarray,
) -> None:
    publisher = getattr(self, "monitor_publisher", None)
    if publisher is None or not getattr(self, "_bot_ready", False):
        return
    timeframe = str(timeframe)
    if timeframe not in ("1m", "1h"):
        return
    if not isinstance(batch, np.ndarray) or batch.size == 0:
        return
    candles = [
        {
            "ts": int(row["ts"]),
            "o": float(row["o"]),
            "h": float(row["h"]),
            "l": float(row["l"]),
            "c": float(row["c"]),
            "bv": float(row["bv"]),
        }
        for row in batch
    ]
    publisher.record_completed_candles(symbol, timeframe, candles)
    if timeframe == "1m":
        _monitor_record_hour_from_minutes(self, publisher, symbol)


def _monitor_record_hour_from_minutes(self, publisher, symbol: str) -> None:
    """Publish the latest fully observed UTC hour from the live minute cache."""
    cm = self.cm
    hour_ms = 60 * ONE_MIN_MS
    start_ts = (int(cm._now_ms()) // hour_ms - 1) * hour_ms
    if not publisher.completed_hour_rollup_due(symbol, start_ts):
        return
    minutes = cm.peek_complete_minute_window(symbol, start_ts, start_ts + hour_ms - ONE_MIN_MS)
    if minutes is None:
        return
    candle = {
        "ts": start_ts,
        "o": float(minutes[0]["o"]),
        "h": float(minutes["h"].max()),
        "l": float(minutes["l"].min()),
        "c": float(minutes[-1]["c"]),
        "bv": float(minutes["bv"].sum(dtype=np.float64)),
    }
    publisher.record_completed_hour_rollup(symbol, candle)


def _monitor_equity(self, *, balance_raw: float, now_ms: int) -> Optional[float]:
    """Passive account observation independent of HSL evaluation.

    Read only already-committed account facts and cached quotes. Missing current
    inputs mean unknown equity, not zero UPNL or the constructor's placeholder.
    This helper neither fetches data nor supplies any trading permission.
    """
    try:
        max_age = self._live_market_snapshot_max_age_ms()
        pending = getattr(self, "_authoritative_pending_confirmations", {})
        for name in ("balance", "positions"):
            state = self.freshness_ledger.surfaces[name]
            if (
                state.updated_ms <= 0
                or not 0 <= now_ms - state.updated_ms <= max_age
                or int(pending.get(name, 0)) > state.epoch
            ):
                return None
        if not math.isfinite(balance_raw):
            return None
        equity = balance_raw
        cache = getattr(getattr(self, "market_snapshot_provider", None), "_cache", {})
        for symbol, sides in self.positions.items():
            for side in ("long", "short"):
                position = sides.get(side)
                if position is None:
                    continue
                size = float(position["size"])
                if not math.isfinite(size):
                    return None
                if size == 0.0:
                    continue
                basis, multiplier = float(position["price"]), float(
                    self.c_mults[symbol]
                )
                quote = cache.get(symbol)
                if (
                    not math.isfinite(basis)
                    or basis <= 0.0
                    or not math.isfinite(multiplier)
                    or multiplier <= 0.0
                    or quote is None
                    or not quote.is_valid()
                    or not 0 <= now_ms - quote.fetched_ms <= max_age
                ):
                    return None
                equity += _calc_monitor_pnl(side, basis, quote.last, size, multiplier)
        return float(equity) if math.isfinite(equity) else None
    except Exception as exc:
        # Optional telemetry must never inhibit trading or publish partial equity.
        logging.debug(
            "[monitor] equity observation unavailable | error_type=%s",
            type(exc).__name__,
        )
        return None


def _build_health_summary_payload(
    self,
    *,
    now_ms: Optional[int] = None,
    reset_event_pipeline_timing: bool = False,
) -> dict | tuple[dict, int | None]:
    now_ms = utc_ms() if now_ms is None else int(now_ms)
    n_long = 0
    n_short = 0
    for _, pos_data in self.positions.items():
        if pos_data.get("long", {}).get("size", 0.0) != 0.0:
            n_long += 1
        if pos_data.get("short", {}).get("size", 0.0) != 0.0:
            n_short += 1
    balance_raw = float(self.get_raw_balance())
    balance_snapped = float(self.get_hysteresis_snapped_balance())
    error_counts = getattr(self, "error_counts", [])
    recent_errors = len([x for x in error_counts if x > now_ms - 1000 * 60 * 60])
    payload = {
        "uptime_ms": max(0, now_ms - self._health_start_ms),
        "last_loop_duration_ms": int(getattr(self, "_last_loop_duration_ms", 0) or 0),
        "positions_long": n_long,
        "positions_short": n_short,
        "balance_raw": balance_raw,
        "balance_snapped": balance_snapped,
        "quote": str(getattr(self, "quote", "") or ""),
        "equity": _monitor_equity(self, balance_raw=balance_raw, now_ms=now_ms),
        "orders_placed": int(self._health_orders_placed),
        "orders_cancelled": int(self._health_orders_cancelled),
        "fills": int(self._health_fills),
        "pnl": float(self._health_pnl),
        "errors_last_hour": recent_errors,
        "async_errors_total": int(getattr(self, "_health_asyncio_errors", 0)),
        "error_budget_max": 10,
        "ws_reconnects": int(self._health_ws_reconnects),
        "rate_limits": int(self._health_rate_limits),
    }
    payload.update(ordinary_progress_payload(self, now_ms))
    loop_ms = payload["last_loop_duration_ms"]
    loop_timings = getattr(self, "_last_loop_timing_ms", {}) or {}
    if loop_ms >= 60_000 and isinstance(loop_timings, dict):
        slow_phases = []
        for phase, duration_ms in loop_timings.items():
            try:
                duration_ms = int(duration_ms)
            except (TypeError, ValueError):
                continue
            if duration_ms > 0:
                slow_phases.append((str(phase)[:64], duration_ms))
        slow_phases.sort(key=lambda item: item[1], reverse=True)
        if slow_phases:
            payload["slow_phases"] = [
                {"phase": phase, "duration_ms": duration_ms}
                for phase, duration_ms in slow_phases[:3]
            ]
    summary_lag_ms = getattr(self, "_health_summary_lag_ms", None)
    if summary_lag_ms is not None:
        payload["health_summary_lag_ms"] = max(0, int(summary_lag_ms))
    rss = _get_process_rss_bytes()
    if rss is not None:
        payload["rss_bytes"] = int(rss)
    memory_percent = _get_process_memory_percent()
    if memory_percent is not None and math.isfinite(memory_percent):
        payload["memory_percent"] = float(memory_percent)
    cpu_percent = _get_process_cpu_percent()
    if cpu_percent is not None and math.isfinite(cpu_percent):
        payload["cpu_percent"] = max(0.0, float(cpu_percent))
    open_fds = _get_open_fd_count()
    if open_fds is not None:
        payload["open_fds"] = int(open_fds)
    payload.update(_get_loadavg_payload())
    payload.update(_get_system_memory_payload())
    pipeline = getattr(self, "_live_event_pipeline", None)
    health_snapshot = getattr(pipeline, "health_snapshot", None)
    timing_snapshot_token = None
    if callable(health_snapshot):
        try:
            if reset_event_pipeline_timing:
                consume_timing_snapshot = getattr(
                    pipeline, "consume_timing_snapshot", None
                )
                if callable(consume_timing_snapshot):
                    pipeline_payload, timing_snapshot_token = consume_timing_snapshot()
                else:
                    pipeline_payload = health_snapshot()
            else:
                pipeline_payload = health_snapshot()
        except Exception as exc:
            logging.debug(
                "[monitor] event pipeline health snapshot unavailable: %s", exc
            )
            pipeline_payload = {}
        if isinstance(pipeline_payload, dict):
            payload.update(pipeline_payload)
    if reset_event_pipeline_timing:
        return payload, timing_snapshot_token
    return payload


def _monitor_recent_orders_payload(
    self,
    orders: list[dict],
    *,
    limit: int = 20,
) -> list[dict]:
    trimmed = list(orders[-limit:]) if orders else []
    payloads: list[dict] = []
    for order in trimmed:
        try:
            payload = self._monitor_order_payload(
                order, source=str(order.get("source", "runtime"))
            )
        except Exception:
            continue
        execution_ts = order.get("execution_timestamp")
        if execution_ts is not None:
            try:
                payload["execution_timestamp"] = int(execution_ts)
            except Exception:
                pass
        payloads.append(payload)
    return payloads


CLOSE_STALL_SECONDS = 600


def observe_planned_close_availability(
    bot, out, idx_to_symbol, *, realized_loss_budget_degraded
):
    """Record close coverage expectations from one validated native result."""
    from time import monotonic

    diagnostics = out["diagnostics"]
    current = {
        (idx_to_symbol[row["symbol_idx"]], row["pside"]): row["status"]
        for row in diagnostics.get("close_availability", ())
    }
    admitted = {
        (idx_to_symbol[order["symbol_idx"]], order["pside"])
        for order in out["orders"]
        if order["order_type"].startswith("close_")
    }
    for pair in admitted:
        if current.get(pair) != "close_unavailable":
            current[pair] = "evaluated_with_orders"

    policy_blocked = set()
    for row in diagnostics["loss_gate_blocks"]:
        pair = idx_to_symbol[row["symbol_idx"]], row["pside"]
        if pair in admitted or current.get(pair) == "close_unavailable":
            continue
        if realized_loss_budget_degraded:
            current[pair] = ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED
        else:
            current[pair] = ReasonCodes.REALIZED_LOSS_GATE_BLOCKED
            policy_blocked.add(pair)

    previous = getattr(bot, "_monitor_close_availability", {})
    bot._monitor_close_availability = current
    previously_blocked = {
        pair for pair, status in previous.items() if status == ReasonCodes.REALIZED_LOSS_GATE_BLOCKED
    }
    if policy_blocked:
        # A fresh plan supersedes older planning deferrals for these closes.
        # An active malformed open-order snapshot remains independently actionable.
        clear_close_deferrals(bot, policy_blocked, before=monotonic())
    stalls = getattr(bot, "_held_close_stalls", {})
    deferrals = getattr(bot, "_held_close_deferrals", {})
    for pair in policy_blocked | previously_blocked:
        if deferrals.get(pair, (None, None))[1] != ReasonCodes.MALFORMED_OPEN_ORDER_SNAPSHOT:
            stalls.pop(pair, None)


def _close_availability(bot, symbol, pside):
    pair = symbol, pside
    status = getattr(bot, "_monitor_close_availability", {}).get(pair)
    # The transition cache is populated by the validated Rust output
    # even when the event pipeline is disabled.
    transition = getattr(bot, "_close_availability_log_state", {}).get(pair)
    if status is None:
        status = transition[0] if transition is not None else "not_reported"
    unavailable = status in {"close_unavailable", ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED}
    policy_blocked = status == ReasonCodes.REALIZED_LOSS_GATE_BLOCKED
    trailing_sides = getattr(bot, "_orchestrator_trailing_unavailable_psides", {})
    reasons = (
        getattr(bot, "_orchestrator_trailing_unavailable_reasons", {}).get(symbol, ())
        if status == "close_unavailable" and pside in trailing_sides.get(symbol, ())
        else ()
    )
    if isinstance(reasons, str):
        reasons = (reasons,)
    return {
        "close_available": (
            False if unavailable else True if policy_blocked or status.startswith("evaluated_") else None
        ),
        "close_availability_status": status,
        "close_availability_reason": (
            (reasons[0] if reasons else status) if unavailable or policy_blocked else None
        ),
        "close_availability_input_reasons": list(reasons)[:6],
        "degraded_threshold_only": transition is not None and transition[1],
    }


def observe_close_deferral(bot, reason, orders=None):
    """Retain the latest explicit defer for each affected held side."""
    from time import monotonic

    deferred = getattr(bot, "_held_close_deferrals", None)
    if deferred is None:
        deferred = bot._held_close_deferrals = {}
    if orders is None:
        scopes = {
            (symbol, pside)
            for symbol, sides in bot.positions.items()
            for pside, pos in sides.items()
            if pos["size"]
        }
    else:
        scopes = {(order["symbol"], order["position_side"]) for order in orders}
    now = monotonic()
    for scope in scopes:
        deferred[scope] = now, reason


def clear_close_deferrals(bot, scopes, *, before):
    from live.event_bus import ReasonCodes
    from live.reconciler import UNSCOPED_OPEN_ORDERS

    deferred = getattr(bot, "_held_close_deferrals", {})
    malformed = getattr(bot, "_malformed_actual_order_symbols", ())
    for scope in scopes:
        if scope in deferred and deferred[scope][0] <= before and not (
            deferred[scope][1] == ReasonCodes.MALFORMED_OPEN_ORDER_SNAPSHOT
            and (scope[0] in malformed or UNSCOPED_OPEN_ORDERS in malformed)
        ):
            del deferred[scope]


def _held_side_is_manual(bot, symbol, pside) -> bool:
    pb_modes = getattr(bot, "PB_modes", None)
    if isinstance(pb_modes, dict):
        pside_modes = pb_modes.get(pside)
        if isinstance(pside_modes, dict) and symbol in pside_modes:
            mode = pside_modes[symbol]
            if mode is not None:
                return str(mode).strip().lower() in {"m", "manual"}
    mode_override = getattr(bot, "_orchestrator_mode_override", None)
    if callable(mode_override):
        try:
            mode = mode_override(pside, symbol)
        except Exception:
            mode = None
        if mode is not None:
            return str(mode).strip().lower() in {"m", "manual"}
    config_get = getattr(bot, "config_get", None)
    if callable(config_get):
        try:
            forced = config_get(["live", "modes", pside], symbol)
        except Exception:
            forced = None
        if forced:
            return str(forced).strip().lower() in {"m", "manual"}
    return False


def observe_held_close_liveness(bot, *, now=None):
    from time import monotonic
    from live import event_emitters, reconciler
    now = monotonic() if now is None else now
    held = {
        (symbol, pside)
        for symbol, sides in bot.positions.items()
        for pside, pos in sides.items()
        if abs(pos["size"]) > 0
    }
    resting_qty = dict.fromkeys(held, 0.0)
    pending = getattr(bot, "_authoritative_pending_confirmations", {})
    ledger = getattr(bot, "freshness_ledger", None)
    resting_orders = bot.fetched_open_orders
    if ledger is not None and ledger.surface_epoch("open_orders") < pending.get(
        "open_orders", 0
    ):
        resting_orders = ()
    malformed = getattr(bot, "_malformed_actual_order_symbols", ())
    for row in resting_orders:
        if not isinstance(row, dict):
            continue
        pair = row.get("symbol"), row.get("position_side")
        if pair not in held or row.get("side") != (
            "sell" if pair[1] == "long" else "buy"
        ):
            continue
        if pair[0] in malformed and not (
            reconciler.extract_order_exchange_id(row)
            and _finite_non_negative_float(row.get("price"))
        ):
            continue
        if bot._canonical_open_order_reduce_only(row) is True:
            remaining = reconciler.extract_order_remaining_qty(row)
            if remaining is not None:
                resting_qty[pair] += float(remaining)

    deferrals = {
        pair: deferred
        for pair, deferred in getattr(bot, "_held_close_deferrals", {}).items()
        if pair in held and resting_qty[pair] == 0
    }
    prior = getattr(bot, "_held_close_stalls", {})
    current = {}
    for symbol, pside in sorted(held):
        pair = symbol, pside
        if resting_qty[pair] > 0 or _held_side_is_manual(bot, symbol, pside):
            continue
        availability = _close_availability(bot, symbol, pside)
        available = availability["close_available"]
        if available is False:
            reason = availability["close_availability_reason"]
        elif pair in deferrals:
            reason = deferrals[pair][1]
        elif availability["close_availability_status"] in {
            "waiting_threshold", "evaluated_none", ReasonCodes.REALIZED_LOSS_GATE_BLOCKED
        }:
            continue
        else:
            reason = ReasonCodes.NO_RESTING_CLOSE
        started, last_alarm = prior.get(pair, (now, None))
        stalled = now - started
        if stalled > CLOSE_STALL_SECONDS and (
            last_alarm is None or now - last_alarm >= CLOSE_STALL_SECONDS
        ):
            event_emitters.emit_close_liveness_alarm(
                bot,
                EventTypes.HELD_POSITION_UNCOVERED_CLOSE_STALLED,
                symbol=symbol,
                pside=pside,
                level="error",
                reason_code=reason,
                data={
                    "stalled_seconds": stalled,
                    "blocking_reason": reason,
                    "resting_close_qty": resting_qty[pair],
                    "close_available": available,
                },
            )
            last_alarm = now
        current[pair] = started, last_alarm
    bot._held_close_stalls = current
    bot._held_close_deferrals = deferrals


def _build_monitor_market_section(self) -> dict[str, dict]:
    strategy_cache = {}
    active_symbols = set(getattr(self, "active_symbols", []) or [])
    symbols = (
        active_symbols
        | set(getattr(self, "positions", {}).keys())
        | set(getattr(self, "open_orders", {}).keys())
        | set(getattr(self, "trailing_prices", {}).keys())
        | set(getattr(self, "effective_min_cost", {}).keys())
    )
    approved_minus_ignored = getattr(self, "approved_coins_minus_ignored_coins", {})
    approved = getattr(self, "approved_coins", {})
    ignored = getattr(self, "ignored_coins", {})
    for pside in ("long", "short"):
        symbols |= set(approved_minus_ignored.get(pside, set()) or set())
        symbols |= set(approved.get(pside, set()) or set())
        symbols |= set(ignored.get(pside, set()) or set())
    market_snapshot_cache = getattr(
        getattr(self, "market_snapshot_provider", None), "_cache", {}
    )
    runtime_hints = getattr(self, "_monitor_runtime_market_hints", {})
    ema_unavailable_symbols = set(
        getattr(self, "_orchestrator_ema_unavailable_symbols", set()) or set()
    )
    candidate_ema_unavailable_symbols = set(
        getattr(
            self,
            "_orchestrator_candidate_ema_unavailable_symbols",
            set(),
        )
        or set()
    )
    ema_unavailable_reasons = (
        getattr(self, "_orchestrator_ema_unavailable_reasons", {}) or {}
    )
    rank_feature_unavailable_by_side = (
        getattr(self, "_forager_rank_feature_unavailable_by_side", {}) or {}
    )
    ranking_required_by_side = (
        getattr(self, "_forager_ranking_required_by_side", {}) or {}
    )
    ema_bundle_completed = bool(
        getattr(self, "_orchestrator_ema_bundle_completed", False)
    )
    ema_bundle_symbols = set(
        getattr(self, "_orchestrator_ema_bundle_symbols", set()) or set()
    )
    trailing_unavailable_symbols = set(
        getattr(self, "_orchestrator_trailing_unavailable_symbols", set()) or set()
    )
    trailing_unavailable_psides = (
        getattr(self, "_orchestrator_trailing_unavailable_psides", {}) or {}
    )
    fill_confirmation_diagnostics = (
        getattr(self, "_trailing_fill_confirmation_diagnostics", {}) or {}
    )
    now_ms = int(utc_ms())
    exchange_symbol_cooldowns = {
        str(symbol): int(until_ms)
        for symbol, until_ms in (
            getattr(self, "_exchange_symbol_unavailable_until_ms", {}) or {}
        ).items()
        if int(until_ms or 0) > now_ms
    }
    exchange_symbol_cooldown_reasons = (
        getattr(self, "_exchange_symbol_unavailable_reason_by_symbol", {}) or {}
    )
    out: dict[str, dict] = {}
    for symbol in sorted(symbols):
        market_active = bool(
            getattr(self, "markets_dict", {}).get(symbol, {}).get("active", True)
        )
        tradability_reasons = []
        if not market_active:
            tradability_reasons.append("market_inactive")
        if symbol in ema_unavailable_symbols:
            tradability_reasons.append(
                "forager_candidate_required_ema_unavailable"
                if symbol in candidate_ema_unavailable_symbols
                else "required_ema_unavailable"
            )
        has_position = bool(self.has_position(symbol=symbol))
        exchange_cooldown_blocks_symbol = bool(
            symbol in exchange_symbol_cooldowns and not has_position
        )
        if exchange_cooldown_blocks_symbol:
            tradability_reasons.append("exchange_symbol_unavailable_cooldown")
        entry: dict[str, Any] = {
            "active_symbol": symbol in active_symbols,
            "tradable": bool(
                market_active
                and symbol not in ema_unavailable_symbols
                and not exchange_cooldown_blocks_symbol
            ),
            "tradable_basis": "market_and_prepared_inputs_only",
            "tradability_reasons": sorted(set(tradability_reasons)),
            "close_availability": {
                pside: _close_availability(self, symbol, pside)
                for pside in ("long", "short")
            },
            "approved": {
                "long": symbol
                in set(approved_minus_ignored.get("long", set()) or set()),
                "short": symbol
                in set(approved_minus_ignored.get("short", set()) or set()),
            },
            "ignored": {
                "long": symbol in set(ignored.get("long", set()) or set()),
                "short": symbol in set(ignored.get("short", set()) or set()),
            },
            "effective_min_cost": float(
                getattr(self, "effective_min_cost", {}).get(symbol, 0.0) or 0.0
            ),
            "min_cost": float(getattr(self, "min_costs", {}).get(symbol, 0.0) or 0.0),
            "min_qty": float(getattr(self, "min_qtys", {}).get(symbol, 0.0) or 0.0),
            "price_step": float(
                getattr(self, "price_steps", {}).get(symbol, 0.0) or 0.0
            ),
            "qty_step": float(getattr(self, "qty_steps", {}).get(symbol, 0.0) or 0.0),
            "c_mult": float(getattr(self, "c_mults", {}).get(symbol, 0.0) or 0.0),
            "has_open_orders": bool(getattr(self, "open_orders", {}).get(symbol)),
            "has_position": has_position,
        }
        if symbol in exchange_symbol_cooldowns:
            entry["exchange_symbol_unavailable"] = {
                "reason": str(
                    exchange_symbol_cooldown_reasons.get(
                        symbol, "exchange_symbol_unavailable"
                    )
                ),
                "until_ms": int(exchange_symbol_cooldowns[symbol]),
                "entry_blocked": True,
            }
        forager_candidate_psides = []
        for pside in ("long", "short"):
            try:
                forager_side = bool(self.is_forager_mode(pside))
            except Exception:
                forager_side = False
            try:
                age_eligible_approved = bool(self.is_approved(pside, symbol))
            except Exception:
                age_eligible_approved = False
            try:
                min_cost_eligible = bool(
                    self.effective_min_cost_is_low_enough(pside, symbol)
                )
            except Exception:
                min_cost_eligible = False
            if forager_side and age_eligible_approved and min_cost_eligible:
                forager_candidate_psides.append(pside)
        if forager_candidate_psides:
            raw_rank_feature_psides = sorted(
                pside
                for pside in forager_candidate_psides
                if symbol
                in set(rank_feature_unavailable_by_side.get(pside, set()) or set())
            )
            rank_feature_psides = sorted(
                pside
                for pside in raw_rank_feature_psides
                if bool(ranking_required_by_side.get(pside, False))
            )
            conditional_rank_feature_psides = sorted(
                set(raw_rank_feature_psides) - set(rank_feature_psides)
            )
            rankability_reasons = []
            if not ema_bundle_completed or symbol not in ema_bundle_symbols:
                rankability_reasons.append("ema_bundle_unevaluated")
            if rank_feature_psides:
                rankability_reasons.append("ranking_features_unavailable")
            if symbol in candidate_ema_unavailable_symbols:
                rankability_reasons.append("required_ema_unavailable")
            if symbol in exchange_symbol_cooldowns:
                rankability_reasons.append("exchange_symbol_unavailable_cooldown")
            matching_ema_reasons = sorted(
                str(reason)
                for reason, reason_symbols in ema_unavailable_reasons.items()
                if symbol in set(reason_symbols or set())
            )
            entry["forager"] = {
                "candidate_psides": sorted(forager_candidate_psides),
                "rankable": not rankability_reasons,
                "rankability_reasons": sorted(set(rankability_reasons)),
                "ranking_feature_unavailable_psides": rank_feature_psides,
                "conditional_ranking_feature_unavailable_psides": (
                    conditional_rank_feature_psides
                ),
                "ranking_required_psides": sorted(
                    pside
                    for pside in forager_candidate_psides
                    if bool(ranking_required_by_side.get(pside, False))
                ),
                "ema_unavailable_reasons": matching_ema_reasons,
            }
        if symbol in trailing_unavailable_symbols:
            entry["trailing_unavailable_psides"] = sorted(
                str(pside)
                for pside in trailing_unavailable_psides.get(symbol, [])
                if pside
            )
        confirmation_by_pside = {
            pside: dict(fill_confirmation_diagnostics[(symbol, pside)])
            for pside in ("long", "short")
            if (symbol, pside) in fill_confirmation_diagnostics
        }
        if confirmation_by_pside:
            entry["trailing_fill_confirmation"] = confirmation_by_pside
        cached = market_snapshot_cache.get(symbol)
        if cached is not None:
            try:
                entry["last_price"] = float(cached.last)
                entry["last_price_ts_ms"] = int(cached.fetched_ms)
                entry["last_price_source"] = str(cached.source)
            except Exception as exc:
                logging.debug(
                    "[monitor] invalid cached market snapshot | symbol=%s error_type=%s error=%s",
                    symbol,
                    type(exc).__name__,
                    exc,
                )
        try:
            entry["last_refresh_ms"] = int(self.cm.get_last_refresh_ms(symbol))
            entry["last_final_candle_ts_ms"] = int(self.cm.get_last_final_ts(symbol))
        except Exception:
            pass
        trailing = getattr(self, "trailing_prices", {}).get(symbol, {})
        if trailing:
            entry["trailing"] = {
                pside: {k: float(v) for k, v in trailing.get(pside, {}).items()}
                for pside in ("long", "short")
                if trailing.get(pside)
            }
        hint = runtime_hints.get(symbol, {})
        if isinstance(hint, dict):
            ema_bands = hint.get("ema_bands")
            if isinstance(ema_bands, dict):
                entry["ema_bands"] = deepcopy(ema_bands)
        entry_log_range_ema_1h: dict[str, Optional[float]] = {}
        indicator_inputs = {}
        for pside in ("long", "short"):
            indicator_inputs[pside] = _monitor_logrange_inputs(
                self, pside, symbol, strategy_cache=strategy_cache, now_ms=now_ms
            )
            entry_log_range_ema_1h[pside] = indicator_inputs[pside]["h1_log_range"]["value"]
        entry["entry_log_range_ema_1h"] = entry_log_range_ema_1h
        entry["strategy_inputs"] = indicator_inputs
        out[symbol] = entry
    return out


async def _build_monitor_forager_section(self) -> dict[str, dict]:
    out: dict[str, dict] = {}
    approved_minus_ignored = getattr(self, "approved_coins_minus_ignored_coins", {})
    approved = getattr(self, "approved_coins", {})
    ignored = getattr(self, "ignored_coins", {})
    for pside in ("long", "short"):
        candidate_universe = sorted(approved_minus_ignored.get(pside, set()) or set())
        approved_symbols = sorted(approved.get(pside, set()) or set())
        ignored_symbols = sorted(ignored.get(pside, set()) or set())
        current_n = int(self.get_current_n_positions(pside))
        max_n = int(self.get_max_n_positions(pside))
        selected_symbols = sorted(
            set(getattr(self, "PB_modes", {}).get(pside, {}).keys())
            | {
                sym
                for sym in getattr(self, "positions", {})
                if self.has_position(pside, sym)
            }
        )
        held_symbols = {
            sym
            for sym in getattr(self, "positions", {})
            if self.has_position(pside, sym)
        }
        entry_order_symbols = set()
        for symbol in getattr(self, "open_orders", {}):
            for order in self.open_orders.get(symbol, []):
                if str(order.get("position_side", "")) != pside:
                    continue
                side = str(order.get("side", ""))
                reduce_only = (pside == "long" and side == "sell") or (
                    pside == "short" and side == "buy"
                )
                if not reduce_only:
                    entry_order_symbols.add(symbol)
                    break
        pending_symbols = [
            sym
            for sym in selected_symbols
            if sym not in held_symbols and sym not in entry_order_symbols
        ]
        out[pside] = {
            "enabled": bool(self.is_pside_enabled(pside)),
            "forager_mode": bool(self.is_forager_mode(pside)),
            "forced_mode": self.live_value(f"forced_mode_{pside}"),
            "slots": {
                "current": current_n,
                "max": max_n,
                "open": max(0, max_n - current_n),
            },
            "approved_symbols": approved_symbols,
            "ignored_symbols": ignored_symbols,
            "candidate_universe": candidate_universe,
            "selected_symbols": selected_symbols,
            "active_symbols": sorted(
                sym
                for sym in set(getattr(self, "active_symbols", []) or [])
                if sym in candidate_universe or sym in selected_symbols
            ),
            "pending_symbols": pending_symbols,
            "next_symbol": pending_symbols[0] if pending_symbols else None,
            "score_weights": dict(self.bot_value(pside, "forager_score_weights") or {}),
        }
        health = getattr(self, "_forager_health_state", {}).get(pside, {})
        if health.get("stall_warning"):
            out[pside]["entry_stall"] = {
                "reason": ReasonCodes.NO_ENTRIES_WITH_FREE_SLOTS,
                "duration_ms": health["stall_ms"],
            }
        if float(out[pside]["score_weights"].get("rms_directionality", 0.0)) > 0.0:
            # Enabled RMS totals come from the same Rust selection that placed
            # orders, including pruning, normalization and tie ordering. Never
            # synthesize a three-component total while its fourth input is absent.
            hint = getattr(self, "_monitor_runtime_forager_hints", {}).get(pside)
            if (
                hint
                and hint["weights"] == out[pside]["score_weights"]
                and hint["span"] == float(self.bot_value(pside, "rms_directionality_ema_span_minutes"))
            ):
                out[pside]["ranking"] = deepcopy(hint["ranking"])
            continue
        if not out[pside]["forager_mode"] or not candidate_universe:
            continue
        if not hasattr(self, "build_forager_candidate_payload"):
            continue
        try:
            min_cost_flags = {
                sym: bool(self.effective_min_cost_is_low_enough(pside, sym))
                for sym in candidate_universe
            }
        except Exception:
            min_cost_flags = {sym: True for sym in candidate_universe}
        try:
            candidate_payload = await self.build_forager_candidate_payload(
                pside,
                candidate_universe,
                min_cost_flags,
                max_age_ms=60_000,
                max_network_fetches=0,
            )
        except Exception:
            continue
        if not isinstance(candidate_payload, list):
            continue
        features: list[dict[str, Any]] = []
        weights = out[pside]["score_weights"]
        for symbol, candidate in zip(candidate_universe, candidate_payload):
            if not isinstance(candidate, dict):
                continue
            enabled = bool(candidate.get("enabled", False))
            volume_ema = float(candidate.get("volume_ema", 0.0) or 0.0)
            log_range_ema = float(candidate.get("log_range_ema", 0.0) or 0.0)
            ema_readiness_raw = None
            entry_trigger_price = None
            try:
                entry_initial_ema_distance_fraction = float(
                    candidate.get("entry_initial_ema_distance_fraction", 0.0) or 0.0
                )
                if pside == "long":
                    ema_lower = float(candidate.get("ema_lower", 0.0) or 0.0)
                    bid = float(candidate.get("bid", 0.0) or 0.0)
                    if ema_lower > 0.0 and bid > 0.0:
                        entry_trigger_price = ema_lower * (1.0 - entry_initial_ema_distance_fraction)
                        ema_readiness_raw = bid / entry_trigger_price - 1.0
                else:
                    ema_upper = float(candidate.get("ema_upper", 0.0) or 0.0)
                    ask = float(candidate.get("ask", 0.0) or 0.0)
                    if ema_upper > 0.0 and ask > 0.0:
                        entry_trigger_price = ema_upper * (1.0 + entry_initial_ema_distance_fraction)
                        ema_readiness_raw = 1.0 - ask / entry_trigger_price
            except Exception:
                ema_readiness_raw = None
            features.append(
                {
                    "symbol": symbol,
                    "enabled": enabled,
                    "volume_ema": volume_ema,
                    "log_range_ema": log_range_ema,
                    "ema_entry_price_gap_fraction": ema_readiness_raw,
                    "entry_trigger_price": entry_trigger_price,
                }
            )
        enabled_features = [feature for feature in features if feature["enabled"]]
        if not enabled_features:
            continue
        volume_norm = _normalize_higher_is_better(
            [float(feature["volume_ema"]) for feature in enabled_features]
        )
        log_range_scores = _normalize_higher_is_better(
            [float(feature["log_range_ema"]) for feature in enabled_features]
        )
        ema_norm = _normalize_lower_is_better(
            [
                (
                    float(feature["ema_entry_price_gap_fraction"])
                    if feature["ema_entry_price_gap_fraction"] is not None
                    else float("nan")
                )
                for feature in enabled_features
            ]
        )
        for feature, vol_norm, vola_norm, ema_score_norm in zip(
            enabled_features, volume_norm, log_range_scores, ema_norm
        ):
            feature["volume_score_normalized"] = vol_norm
            feature["log_range_score"] = vola_norm
            feature["ema_readiness_score_normalized"] = ema_score_norm
            feature["total_score"] = (
                float(weights.get("volume", 0.0) or 0.0) * vol_norm
                + float(weights.get("log_range", 0.0) or 0.0) * vola_norm
                + float(weights.get("ema_readiness", 0.0) or 0.0) * ema_score_norm
            )
        top_total = max(
            enabled_features,
            key=lambda feature: (feature["total_score"], feature["symbol"]),
        )
        top_volume = max(
            enabled_features,
            key=lambda feature: (feature["volume_ema"], feature["symbol"]),
        )
        top_log_range = max(
            enabled_features,
            key=lambda feature: (feature["log_range_ema"], feature["symbol"]),
        )
        top_ema = None
        ema_candidates = [
            feature
            for feature in enabled_features
            if feature["ema_entry_price_gap_fraction"] is not None
            and math.isfinite(float(feature["ema_entry_price_gap_fraction"]))
        ]
        if ema_candidates:
            top_ema = min(
                ema_candidates,
                key=lambda feature: (
                    feature["ema_entry_price_gap_fraction"],
                    feature["symbol"],
                ),
            )

        def _ranking_payload(
            feature: Optional[dict[str, Any]],
            raw_key: str,
            normalized_key: str,
        ) -> Optional[dict[str, Any]]:
            if feature is None:
                return None
            payload = {
                "symbol": str(feature["symbol"]),
                "raw_score": (
                    float(feature[raw_key])
                    if feature.get(raw_key) is not None
                    else None
                ),
                "normalized_score": float(feature.get(normalized_key, 0.0) or 0.0),
            }
            if "total_score" in feature:
                payload["total_score"] = float(feature["total_score"])
            if feature.get("entry_trigger_price") is not None:
                payload["entry_trigger_price"] = float(feature["entry_trigger_price"])
            return payload

        out[pside]["ranking"] = {
            "top_total": _ranking_payload(top_total, "total_score", "total_score"),
            "top_volume": _ranking_payload(
                top_volume, "volume_ema", "volume_score_normalized"
            ),
            "top_log_range": _ranking_payload(
                top_log_range, "log_range_ema", "log_range_score"
            ),
            "top_ema_readiness": _ranking_payload(
                top_ema, "ema_entry_price_gap_fraction", "ema_readiness_score_normalized"
            ),
        }
        if out[pside]["next_symbol"] is not None:
            next_symbol = str(out[pside]["next_symbol"])
            next_feature = next(
                (
                    feature
                    for feature in enabled_features
                    if feature["symbol"] == next_symbol
                ),
                None,
            )
            if next_feature is not None:
                if next_feature.get("entry_trigger_price") is not None:
                    out[pside]["next_entry_trigger_price"] = float(
                        next_feature["entry_trigger_price"]
                    )
                if next_feature.get("ema_entry_price_gap_fraction") is not None:
                    out[pside]["next_entry_price_gap_fraction"] = float(
                        next_feature["ema_entry_price_gap_fraction"]
                    )
    return out


def _build_monitor_unstuck_section(self) -> dict[str, Any]:
    has_open = bool(self.has_open_unstuck_order())
    # When unstuck is enabled, allowances are pure budget facts and stay real
    # while an unstuck order is open. Disabled unstuck has no PnL-derived
    # allowance to report.
    unstuck_uses_realized_pnl = self._unstuck_uses_realized_pnl()
    out: dict[str, Any] = {
        "has_open_order": has_open,
        "open_orders": [],
        "sides": {},
    }
    runtime_hints = getattr(self, "_monitor_runtime_unstuck_hints", {})
    for symbol in sorted(getattr(self, "open_orders", {})):
        for order in self.open_orders.get(symbol, []):
            try:
                pb_order_type = str(order.get("custom_id", "")).lower()
            except Exception:
                pb_order_type = ""
            if "unstuck" not in pb_order_type and "unstuck" not in str(
                self._resolve_pb_order_type(order)
            ):
                continue
            payload = self._monitor_order_payload(order, source="REST")
            payload["symbol"] = symbol
            out["open_orders"].append(payload)
    for pside in ("long", "short"):
        info = (
            self._calc_unstuck_allowance_for_logging(pside)
            if unstuck_uses_realized_pnl
            else {"status": "unstuck_disabled"}
        )
        allowance_raw = info.get("allowance")
        side_payload: dict[str, Any] = {
            "status": info.get("status"),
            "allowance_live": (
                max(0.0, float(allowance_raw))
                if allowance_raw is not None
                else (0.0 if unstuck_uses_realized_pnl else None)
            ),
            "configured_loss_allowance_fraction": float(
                self.bot_value(pside, "unstuck_loss_allowance_fraction") or 0.0
            ),
            "configured_exposure_trigger_ratio": float(
                self.bot_value(pside, "unstuck_exposure_trigger_ratio") or 0.0
            ),
        }
        for key in ("allowance", "peak", "change_from_peak_percent"):
            if key in info:
                side_payload[key] = float(info[key])
        if "loss_allowance_fraction" in info:
            side_payload["configured_loss_allowance_fraction"] = float(
                info["loss_allowance_fraction"]
            )
        override_fractions = info.get("override_loss_allowance_fractions")
        if isinstance(override_fractions, dict) and override_fractions:
            side_payload["override_loss_allowance_fractions"] = {
                str(symbol): float(fraction) for symbol, fraction in override_fractions.items()
            }
        override_allowances = info.get("override_allowances")
        if isinstance(override_allowances, dict) and override_allowances:
            side_payload["override_allowances"] = {
                str(symbol): float(allowance)
                for symbol, allowance in override_allowances.items()
            }
        hint = runtime_hints.get(pside, {})
        if isinstance(hint, dict):
            for key in (
                "next_symbol",
                "next_target_price",
                "next_target_price_offset_fraction",
                "next_unstuck_trigger_price_offset_fraction",
            ):
                if key in hint and hint[key] is not None:
                    side_payload[key] = hint[key]
            ema_bands = hint.get("ema_bands")
            if isinstance(ema_bands, dict):
                side_payload["ema_bands"] = deepcopy(ema_bands)
        out["sides"][pside] = side_payload
    from live.unstuck_diagnostics import snapshot
    out["decision"] = snapshot(self, utc_ms())
    from config.risk_memory import require_loss_realization_policy
    span, enabled, cap = require_loss_realization_policy(self.config)
    memory = getattr(self, "_realized_loss_memory_diagnostics", None)
    out["loss_realization"] = {
        "memory_ema_span_minutes": span,
        "loss_gate_enabled": enabled,
        "loss_gate_max_drawdown_fraction": cap,
        "drawdown": memory["drawdown"] if memory is not None else None,
    }
    out["close_allocation"] = deepcopy(getattr(self, "_monitor_close_allocation", None))
    return out


def _build_monitor_runtime_market_hints(
    self,
    symbols: Iterable[str],
    last_prices: dict[str, float],
    m1_close_emas: dict[str, dict[float, float]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    strategy_cache = {}
    for symbol in symbols:
        hint: dict[str, Any] = {}
        per_side: dict[str, dict[str, float]] = {}
        last_price = last_prices.get(symbol)
        for pside in ("long", "short"):
            side_hint: dict[str, float] = {}
            emas = m1_close_emas.get(symbol, {})
            for family in ("strategy", "unstuck"):
                try:
                    if family == "unstuck":
                        if not (
                            self.bp(pside, "unstuck_enabled", symbol)
                            and self.bp(pside, "unstuck_ema_gating_enabled", symbol)
                        ):
                            continue
                        distance_key = "unstuck_ema_distance_fraction"
                    else:
                        distance_key = "entry_initial_ema_distance_fraction"
                    span_keys = (
                        ("unstuck_ema_span_0_minutes", "unstuck_ema_span_1_minutes")
                        if family == "unstuck"
                        else ("entry_ema_span_0_minutes", "entry_ema_span_1_minutes")
                    )
                    if family == "strategy":
                        kind = getattr(self, "config", {}).get("bot", {}).get("portfolio", {}).get("strategy_kind")
                        if kind == "ema_anchor":
                            span_keys = ("ema_span_0_minutes", "ema_span_1_minutes")
                        span0 = _monitor_strategy_value(self, pside, span_keys[0], symbol, strategy_cache=strategy_cache)
                        span1 = _monitor_strategy_value(self, pside, span_keys[1], symbol, strategy_cache=strategy_cache)
                        distance = (_monitor_strategy_value(self, pside, distance_key, symbol, strategy_cache=strategy_cache)
                                    if kind != "ema_anchor" else 0.0)
                    else:
                        span0 = float(self.bp(pside, span_keys[0], symbol))
                        span1 = float(self.bp(pside, span_keys[1], symbol))
                        distance = float(self.bp(pside, distance_key, symbol))
                    if (
                        not all(math.isfinite(v) for v in (span0, span1, distance))
                        or min(span0, span1) <= 0.0
                    ):
                        continue
                    values = [
                        emas.get(span)
                        for span in (span0, span1, (span0 * span1) ** 0.5)
                    ]
                    if not all(
                        v is not None and math.isfinite(v) and v > 0.0 for v in values
                    ):
                        continue
                except Exception:
                    # Monitor hints are optional; absence in one family does not hide the other.
                    continue
                lower, upper = min(values), max(values)
                if family == "strategy":
                    side_hint.update(lower=lower, upper=upper)
                    if kind != "ema_anchor":
                        side_hint["entry_trigger_price"] = (
                            lower * (1.0 - distance)
                            if pside == "long"
                            else upper * (1.0 + distance)
                        )
                else:
                    side_hint.update(
                        unstuck_lower=lower,
                        unstuck_upper=upper,
                        unstuck_trigger_price=(
                            upper * (1.0 + distance)
                            if pside == "long"
                            else lower * (1.0 - distance)
                        ),
                    )
            if side_hint:
                if last_price is not None and float(last_price) > 0.0:
                    side_hint["last_price"] = float(last_price)
                per_side[pside] = side_hint
        if per_side:
            hint["ema_bands"] = per_side
            out[symbol] = hint
    return out


def _build_monitor_runtime_unstuck_hints(
    self,
    idx_to_symbol: dict[int, str],
    orders: list[dict[str, Any]],
    last_prices: dict[str, float],
    market_hints: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {"long": {}, "short": {}}
    for order in orders:
        order_type_str = str(order.get("order_type", ""))
        if "close_unstuck" not in order_type_str:
            continue
        symbol = idx_to_symbol.get(int(order.get("symbol_idx", -1)))
        if symbol is None:
            continue
        pside = "long" if "long" in order_type_str else "short"
        target_price = float(order.get("price", 0.0) or 0.0)
        current_price = float(last_prices.get(symbol, 0.0) or 0.0)
        target_price_offset_fraction = None
        if current_price > 0.0 and target_price > 0.0:
            target_price_offset_fraction = float(target_price / current_price - 1.0)
        hint = {
            "next_symbol": symbol,
            "next_target_price": target_price,
            "next_target_price_offset_fraction": target_price_offset_fraction,
        }
        market_hint = market_hints.get(symbol, {})
        if isinstance(market_hint, dict):
            ema_bands = market_hint.get("ema_bands", {})
            if isinstance(ema_bands, dict) and isinstance(ema_bands.get(pside), dict):
                market_bands = ema_bands[pside]
                side_ema_bands = {
                    target: deepcopy(market_bands[source])
                    for target, source in (
                        ("lower", "unstuck_lower"),
                        ("upper", "unstuck_upper"),
                        ("unstuck_trigger_price", "unstuck_trigger_price"),
                    )
                    if source in market_bands
                }
                hint["ema_bands"] = side_ema_bands
                trigger_price = float(
                    side_ema_bands.get("unstuck_trigger_price", 0.0) or 0.0
                )
                if current_price > 0.0 and trigger_price > 0.0:
                    hint["next_unstuck_trigger_price_offset_fraction"] = float(
                        trigger_price / current_price - 1.0
                    )
        out[pside] = hint
        break
    return out


def _update_monitor_runtime_hints(
    self,
    *,
    symbols: Iterable[str],
    last_prices: dict[str, float],
    m1_close_emas: dict[str, dict[float, float]],
    m1_log_range_emas: dict[str, dict[float, float]],
    h1_log_range_emas: dict[str, dict[float, float]],
    idx_to_symbol: dict[int, str],
    orders: list[dict[str, Any]],
    diagnostics: Optional[dict[str, Any]] = None,
) -> None:
    captured_at_ms = int(utc_ms())
    ordinary_diagnostics.observe_plan(self, diagnostics, idx_to_symbol, now_ms=captured_at_ms)
    market_hints = self._build_monitor_runtime_market_hints(
        symbols, last_prices, m1_close_emas
    )
    self._monitor_runtime_market_hints = market_hints
    self._monitor_runtime_m1_log_range_emas = deepcopy(m1_log_range_emas)
    self._monitor_runtime_h1_log_range_emas = deepcopy(h1_log_range_emas)
    self._monitor_runtime_indicator_captured_at_ms = captured_at_ms
    allocations = (diagnostics or {}).get("close_allocations", [])
    self._monitor_close_allocation = {
        "count": len(allocations),
        "sample": [
            {**row, "symbol": idx_to_symbol[row["symbol_idx"]]} for row in allocations[:12]
        ],
    }
    self._monitor_runtime_unstuck_hints = self._build_monitor_runtime_unstuck_hints(
        idx_to_symbol,
        orders,
        last_prices,
        market_hints,
    )

    self._monitor_runtime_forager_hints = {}
    for selection in (diagnostics or {}).get("forager_selections", []):
        pside = selection["pside"]
        top_scores = selection.get("top_scores", [])
        if not selection.get("ranking_required") or not top_scores:
            continue
        weights = dict(self.bot_value(pside, "forager_score_weights"))
        if float(weights.get("rms_directionality", 0.0)) <= 0.0:
            continue
        top = top_scores[0]
        score = float(top["score"])
        self._monitor_runtime_forager_hints[pside] = {
            "weights": weights,
            "span": float(self.bot_value(pside, "rms_directionality_ema_span_minutes")),
            "ranking": {
                "source": "rust_orchestrator",
                "observed_at_ms": int(utc_ms()),
                "top_total": {
                    "symbol": idx_to_symbol[int(top["symbol_idx"])],
                    "raw_score": score,
                    "normalized_score": score,
                    "total_score": score,
                    **{
                        key: float(top[key])
                        for key in (
                            "volume_component",
                            "log_range_component",
                            "ema_readiness_component",
                            "rms_directionality_component",
                        )
                    },
                },
            },
        }


def _build_monitor_recent_section(self) -> dict[str, Any]:
    return {
        "order_executions": self._monitor_recent_orders_payload(
            getattr(self, "recent_order_executions", [])
        ),
        "order_cancellations": self._monitor_recent_orders_payload(
            getattr(self, "recent_order_cancellations", [])
        ),
    }


def _monitor_strategy_params(self, pside, symbol, strategy_cache=None):
    key = (pside, symbol)
    if strategy_cache is not None and key in strategy_cache:
        return strategy_cache[key]
    params = self._strategy_params_to_rust_dict(pside, symbol)
    if strategy_cache is not None:
        strategy_cache[key] = params
    return params


def _monitor_strategy_value(
    self, pside: str, key: str, symbol: str, *, strategy_cache=None
) -> float:
    legacy_map = {
        "entry_grid_reentry_qty_multiplier": "entry.reentry_qty_multiplier",
        "entry_trailing_reentry_qty_multiplier": "entry.reentry_qty_multiplier",
        "entry_grid_threshold_base": "entry.threshold_base",
        "entry_trailing_threshold_base": "entry.threshold_base",
        "entry_trailing_retracement_base": "entry.retracement_base",
        "entry_initial_ema_distance_fraction": "entry.initial_ema_distance_fraction",
        "entry_ema_span_0_minutes": "entry.ema_span_0_minutes",
        "entry_ema_span_1_minutes": "entry.ema_span_1_minutes",
        "entry_initial_qty_fraction": "entry.initial_qty_fraction",
        "entry_retracement_log_range_1h_slope": "entry.retracement_log_range_1h_slope",
        "entry_retracement_log_range_1m_slope": "entry.retracement_log_range_1m_slope",
        "entry_retracement_exposure_ratio_slope": "entry.retracement_exposure_ratio_slope",
        "entry_log_range_1h_slope": "entry.threshold_log_range_1h_slope",
        "entry_log_range_1m_slope": "entry.threshold_log_range_1m_slope",
        "entry_exposure_ratio_slope": "entry.threshold_exposure_ratio_slope",
        "entry_log_range_ema_span_1h_candles": "log_range_ema_span_1h_candles",
        "entry_log_range_ema_span_minutes": "log_range_ema_span_minutes",
        "close_grid_qty_fraction": "close.qty_fraction",
        "close_trailing_qty_fraction": "close.qty_fraction",
        "close_trailing_threshold_base": "close.threshold_base",
        "close_trailing_retracement_base": "close.retracement_base",
        "close_log_range_1h_slope": "close.threshold_log_range_1h_slope",
        "close_log_range_1m_slope": "close.threshold_log_range_1m_slope",
        "close_threshold_exposure_ratio_slope": "close.threshold_exposure_ratio_slope",
        "close_retracement_log_range_1h_slope": "close.retracement_log_range_1h_slope",
        "close_retracement_log_range_1m_slope": "close.retracement_log_range_1m_slope",
    }
    strategy_getter = getattr(self, "_strategy_params_to_rust_dict", None)
    if callable(strategy_getter):
        strategy_cfg = _monitor_strategy_params(self, pside, symbol, strategy_cache)
        if key in strategy_cfg:
            return float(strategy_cfg[key])
        mapped_key = legacy_map.get(key, key)
        current = strategy_cfg
        try:
            for part in mapped_key.split("."):
                current = current[part]
            return float(current)
        except (KeyError, TypeError, ValueError):
            pass
    return float(self.bp(pside, key, symbol))


def _monitor_logrange_for_span(self, symbol: str, span: float, timeframe: str) -> Optional[float]:
    cache = getattr(self, f"_monitor_runtime_{timeframe}_log_range_emas", {})
    try:
        if not isinstance(cache, dict) or not isinstance(cache.get(symbol), dict):
            return None
        value = cache[symbol].get(float(span))
        if value is None or isinstance(value, bool):
            return None
        value = float(value)
        return value if math.isfinite(value) and value >= 0.0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _monitor_logrange_inputs(self, pside, symbol, *, strategy_cache=None, now_ms=None, branch=None):
    """Describe the actual canonical strategy spans and last prepared values."""
    captured = getattr(self, "_monitor_runtime_indicator_captured_at_ms", None)
    now_ms = int(utc_ms()) if now_ms is None else now_ms
    age = now_ms - captured if type(captured) is int and 0 < captured <= now_ms else None
    strategy_cache = {} if strategy_cache is None else strategy_cache
    result = {}
    for timeframe, keys, unit in (
        ("m1", ("log_range_ema_span_minutes", "offset_log_range_ema_span_minutes"), "minutes"),
        ("h1", ("log_range_ema_span_1h_candles", "offset_log_range_ema_span_1h_candles"), "hour_candles"),
    ):
        row = dict(value=None, status="unavailable", reason="strategy_span_unavailable", required=None,
                   span=None, span_unit=unit, captured_at_ms=captured, age_ms=age)
        try:
            params = _monitor_strategy_params(self, pside, symbol, strategy_cache)
            required = log_range_input_required(params, timeframe, branch=branch)
            row["required"] = required
            if required is False:
                row.update(status="not_required", reason="zero_strategy_slopes")
            span = next(float(params[key]) for key in keys if key in params)
            if not math.isfinite(span) or span <= 0:
                raise ValueError("invalid diagnostic span")
            row["span"] = span
            value = _monitor_logrange_for_span(self, symbol, span, timeframe)
            if value is not None:
                row.update(value=value, status="available", reason=None)
            elif required is not False:
                row.update(reason="prepared_value_unavailable")
        except Exception:
            # This optional projection cannot affect planning or hide another side's inputs.
            pass
        result[f"{timeframe}_log_range"] = row
    return result


def _monitor_diagnostic_logrange_values(inputs):
    # Only proven unused dimensions receive inert native transport. They remain
    # null/not_required in observed data; a required missing value never gets zero.
    return tuple(0.0 if row["status"] == "not_required" and row["required"] is False
                 else row["value"] for row in (inputs["h1_log_range"], inputs["m1_log_range"]))


def _monitor_trailing_extrema(bundle: dict[str, Any]) -> dict[str, float]:
    return normalize_trailing_extrema(bundle)


def _monitor_optional_payload(builder, *args, **kwargs):
    try:
        return builder(*args, **kwargs)
    except Exception:
        # A native diagnostic or config projection failure cannot discard the rest of a snapshot.
        return None


def _build_monitor_trailing_entry_payload(
    self,
    symbol: str,
    pside: str,
    *,
    balance_raw: float,
    current_price: float,
    position_size: float,
    position_price: float,
    trailing_bundle: dict[str, float],
    market_entry: dict[str, Any],
    strategy_cache=None,
) -> Optional[dict[str, Any]]:
    ema_bands = (
        market_entry.get("ema_bands", {}) if isinstance(market_entry, dict) else {}
    )
    side_ema_bands = ema_bands.get(pside, {}) if isinstance(ema_bands, dict) else {}
    if not isinstance(side_ema_bands, dict) or not all(
        isinstance(side_ema_bands.get(key), (int, float))
        and math.isfinite(side_ema_bands[key]) and side_ema_bands[key] > 0
        for key in ("lower", "upper")
    ):
        return None
    logrange = _monitor_logrange_inputs(self, pside, symbol, strategy_cache=strategy_cache, branch="entry")
    h1, m1 = _monitor_diagnostic_logrange_values(logrange)
    if h1 is None or m1 is None:
        return None
    inputs = {
        "symbol": symbol,
        "pside": pside,
        "balance_raw": float(balance_raw),
        "current_price": float(current_price),
        "position_size": float(position_size),
        "position_price": float(position_price),
        "qty_step": float(self.qty_steps[symbol]),
        "price_step": float(self.price_steps[symbol]),
        "min_qty": float(self.min_qtys[symbol]),
        "min_cost": float(
            max(
                getattr(self, "effective_min_cost", {}).get(symbol, 0.0) or 0.0,
                getattr(self, "min_costs", {}).get(symbol, 0.0) or 0.0,
            )
        ),
        "c_mult": float(self.c_mults[symbol]),
        "ema_lower": float(side_ema_bands["lower"]),
        "ema_upper": float(side_ema_bands["upper"]),
        "h1_log_range_ema": h1,
        "m1_log_range_ema": m1,
        **dict(trailing_bundle),
    }
    for key in (
        "entry_grid_reentry_qty_multiplier",
        "entry_grid_threshold_base",
        "entry_initial_ema_distance_fraction",
        "entry_initial_qty_fraction",
        "entry_trailing_reentry_qty_multiplier",
        "entry_trailing_retracement_base",
        "entry_trailing_threshold_base",
        "entry_retracement_log_range_1h_slope",
        "entry_retracement_log_range_1m_slope",
        "entry_retracement_exposure_ratio_slope",
        "entry_log_range_1h_slope",
        "entry_log_range_1m_slope",
        "entry_exposure_ratio_slope",
    ):
        inputs[key] = _monitor_strategy_value(
            self, pside, key, symbol, strategy_cache=strategy_cache
        )
    for key in (
        "wallet_exposure_limit_ratio",
        "risk_we_excess_allowance_fraction",
    ):
        inputs[key] = float(self.bp(pside, key, symbol))
    inputs["total_wallet_exposure_limit_ratio"] = float(
        self.bot_value(pside, "total_wallet_exposure_limit_ratio") or 0.0
    )
    payload = build_trailing_entry_diagnostic(inputs)
    if payload is None:
        return None
    payload["strategy_inputs"] = logrange
    return payload


def _build_monitor_trailing_close_payload(
    self,
    symbol: str,
    pside: str,
    *,
    balance_raw: float,
    balance_strategy: float,
    current_price: float,
    position_size: float,
    position_price: float,
    trailing_bundle: dict[str, float],
    strategy_cache=None,
) -> Optional[dict[str, Any]]:
    logrange = _monitor_logrange_inputs(self, pside, symbol, strategy_cache=strategy_cache, branch="close")
    h1, m1 = _monitor_diagnostic_logrange_values(logrange)
    if h1 is None or m1 is None:
        return None
    strategy_kind = (
        str(
            getattr(self, "config", {}).get("bot", {}).get("portfolio", {}).get("strategy_kind")
            or ""
        )
        .strip()
        .lower()
    )
    if strategy_kind == "trailing_martingale":
        strategy_params = _monitor_strategy_params(self, pside, symbol, strategy_cache)
        inputs = {
            "symbol": symbol,
            "pside": pside,
            "current_price": float(current_price),
            "exchange": self._orchestrator_exchange_params(symbol),
            "state": {
                "balance": float(balance_strategy),
                "order_book": {
                    "bid": float(current_price),
                    "ask": float(current_price),
                },
                "ema_bands": {"upper": 0.0, "lower": 0.0},
                "log_range_ema_1m": m1,
                "log_range_ema_1h": h1,
            },
            "bot_params": self._bot_params_to_rust_dict(pside, symbol),
            "runtime": {
                "effective_wallet_exposure_limit_ratio": float(
                    self.bp(pside, "wallet_exposure_limit_ratio", symbol)
                )
            },
            "close_params": dict(strategy_params["close"]),
            "position": {
                "size": float(position_size),
                "price": float(position_price),
            },
            "trailing": dict(trailing_bundle),
        }
        payload = build_trailing_martingale_close_diagnostic(inputs)
        if payload is not None:
            payload["strategy_inputs"] = logrange
        return payload

    inputs = {
        "symbol": symbol,
        "pside": pside,
        "balance_raw": float(balance_raw),
        "current_price": float(current_price),
        "position_size": float(position_size),
        "position_price": float(position_price),
        "qty_step": float(self.qty_steps[symbol]),
        "price_step": float(self.price_steps[symbol]),
        "min_qty": float(self.min_qtys[symbol]),
        "min_cost": float(
            max(
                getattr(self, "effective_min_cost", {}).get(symbol, 0.0) or 0.0,
                getattr(self, "min_costs", {}).get(symbol, 0.0) or 0.0,
            )
        ),
        "c_mult": float(self.c_mults[symbol]),
        "h1_log_range_ema": h1,
        "m1_log_range_ema": m1,
        **dict(trailing_bundle),
    }
    for key in (
        "close_grid_qty_fraction",
        "close_trailing_qty_fraction",
        "close_trailing_retracement_base",
        "close_trailing_threshold_base",
        "close_log_range_1h_slope",
        "close_log_range_1m_slope",
    ):
        inputs[key] = _monitor_strategy_value(
            self, pside, key, symbol, strategy_cache=strategy_cache
        )
    for key, fallback in (
        ("close_threshold_exposure_ratio_slope", 0.0),
        ("close_retracement_log_range_1h_slope", inputs["close_log_range_1h_slope"]),
        ("close_retracement_log_range_1m_slope", inputs["close_log_range_1m_slope"]),
    ):
        try:
            inputs[key] = _monitor_strategy_value(
                self, pside, key, symbol, strategy_cache=strategy_cache
            )
        except KeyError:
            inputs[key] = float(fallback)
    for key in (
        "wallet_exposure_limit_ratio",
        "risk_we_excess_allowance_fraction",
        "risk_wel_enforcer_threshold_ratio",
    ):
        inputs[key] = float(self.bp(pside, key, symbol))
    inputs["total_wallet_exposure_limit_ratio"] = float(
        self.bot_value(pside, "total_wallet_exposure_limit_ratio") or 0.0
    )
    payload = build_trailing_close_diagnostic(inputs)
    if payload is None:
        return None
    payload["strategy_inputs"] = logrange
    return payload


def _build_monitor_trailing_section(
    self,
    *,
    balance_raw: float,
    market: dict[str, dict[str, Any]],
    balance_strategy: Optional[float] = None,
) -> dict[str, dict[str, Any]]:
    if balance_strategy is None:
        balance_strategy = balance_raw
    config = getattr(self, "config", {})
    portfolio_cfg = config.get("bot", {}).get("portfolio", {}) if isinstance(config, dict) else {}
    strategy_kind = (
        str(portfolio_cfg.get("strategy_kind") or "trailing_martingale").strip().lower()
    )
    if strategy_kind != "trailing_martingale":
        reason = (
            "strategy_has_no_trailing_diagnostics"
            if strategy_kind == "ema_anchor"
            else "strategy_not_supported_by_trailing_monitor"
        )
        return {
            "_meta": {
                "diagnostics_supported": False,
                "strategy_kind": strategy_kind,
                "reason": reason,
            }
        }
    # The whole section is synchronous. Discard resolved settings afterward so
    # the next snapshot observes current config and symbol overrides.
    strategy_cache = {}
    out: dict[str, dict[str, Any]] = {}
    # The planning universe also contains flat candidates rejected by forager.
    active_symbols = getattr(self, "_monitor_active_symbols", ())
    open_orders = getattr(self, "open_orders", {})
    for symbol, market_entry in sorted(market.items()):
        if not isinstance(market_entry, dict):
            continue
        pos_entry = self.positions.get(symbol)
        if not isinstance(pos_entry, dict):
            pos_entry = {}
        trailing_entry = market_entry.get("trailing")
        if not isinstance(trailing_entry, dict):
            trailing_entry = {}
        if (
            symbol not in active_symbols
            and not open_orders.get(symbol)
            and not any(isinstance(pos, dict) and pos.get("size", 0) for pos in pos_entry.values())
            and not any(
                0 < bundle.get("max_since_open", 0.0) < sys.float_info.max
                for bundle in trailing_entry.values()
                if isinstance(bundle, dict)
            )
        ):
            continue
        last_price_raw = market_entry.get("last_price")
        try:
            current_price = float(last_price_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(current_price) or current_price <= 0.0:
            continue
        symbol_payload: dict[str, Any] = {}
        for pside in ("long", "short"):
            trailing_bundle_raw = (
                trailing_entry.get(pside, {})
                if isinstance(trailing_entry.get(pside), dict)
                else {}
            )
            trailing_bundle = _monitor_trailing_extrema(trailing_bundle_raw)
            pos = (
                pos_entry.get(pside, {})
                if isinstance(pos_entry.get(pside), dict)
                else {}
            )
            position_size = float(pos.get("size", 0.0) or 0.0)
            position_price = float(pos.get("price", 0.0) or 0.0)
            side_payload: dict[str, Any] = {
                "extrema": dict(trailing_bundle),
                "strategy_inputs": _monitor_logrange_inputs(self, pside, symbol, strategy_cache=strategy_cache),
            }
            entry_payload = _monitor_optional_payload(
                _build_monitor_trailing_entry_payload,
                self,
                symbol,
                pside,
                balance_raw=balance_raw,
                current_price=current_price,
                position_size=position_size,
                position_price=position_price,
                trailing_bundle=trailing_bundle,
                market_entry=market_entry,
                strategy_cache=strategy_cache,
            )
            if entry_payload is not None:
                side_payload["entry"] = entry_payload
            close_payload = _monitor_optional_payload(
                _build_monitor_trailing_close_payload,
                self,
                symbol,
                pside,
                balance_raw=balance_raw,
                balance_strategy=balance_strategy,
                current_price=current_price,
                position_size=position_size,
                position_price=position_price,
                trailing_bundle=trailing_bundle,
                strategy_cache=strategy_cache,
            )
            if close_payload is not None:
                side_payload["close"] = close_payload
            side_payload["entry_diagnostic_status"] = "available" if entry_payload is not None else "unavailable"
            side_payload["close_diagnostic_status"] = "available" if close_payload is not None else "unavailable"
            symbol_payload[pside] = side_payload
        if symbol_payload:
            out[symbol] = symbol_payload
    return out


def _build_monitor_position_side_payload(
    self,
    symbol: str,
    pside: str,
    pos: dict[str, Any],
    *,
    balance_raw: float,
    last_price: Optional[float],
    total_we_by_pside: dict[str, float],
) -> dict[str, Any]:
    size = float(pos.get("size", 0.0) or 0.0)
    price = float(pos.get("price", 0.0) or 0.0)
    wallet_exposure = 0.0
    if size != 0.0 and balance_raw > 0.0 and symbol in self.c_mults:
        wallet_exposure = float(
            pbr.qty_to_cost(size, price, self.c_mults[symbol]) / balance_raw
        )
    wel = float(self.bp(pside, "wallet_exposure_limit_ratio", symbol))
    allowance_fraction = float(self.bp(pside, "risk_we_excess_allowance_fraction", symbol))
    twel = float(self.bot_value(pside, "total_wallet_exposure_limit_ratio") or 0.0)
    effective_allowance_fraction = effective_we_excess_allowance_fraction(
        wallet_exposure_limit_ratio=wel,
        risk_we_excess_allowance_fraction=allowance_fraction,
        total_wallet_exposure_limit_ratio=twel,
    )
    effective_wel = wel * (1.0 + effective_allowance_fraction)

    payload: dict[str, Any] = {
        "size": size,
        "price": price,
        "wallet_exposure": wallet_exposure,
        "wallet_exposure_limit_ratio": wel,
        "effective_wallet_exposure_limit_ratio": effective_wel,
        "wel_ratio": wallet_exposure / wel if wel > 0.0 else 0.0,
        "wele_ratio": wallet_exposure / effective_wel if effective_wel > 0.0 else 0.0,
        "total_wallet_exposure": float(total_we_by_pside.get(pside, 0.0) or 0.0),
        "total_wallet_exposure_limit_ratio": twel,
        "twel_ratio": (
            float(total_we_by_pside.get(pside, 0.0) or 0.0) / twel
            if twel > 0.0
            else 0.0
        ),
    }
    if last_price is None:
        return payload

    payload["last_price"] = float(last_price)
    if size != 0.0 and math.isfinite(size):
        signed_entry_distance = observe_signed_entry_distance_fraction(
            pside, price, last_price
        )
        if signed_entry_distance is not None:
            payload["signed_entry_distance_fraction"] = signed_entry_distance
    if size == 0.0 or price == 0.0 or symbol not in self.c_mults:
        payload["upnl"] = 0.0
        return payload
    payload["upnl"] = float(
        _calc_monitor_pnl(pside, price, last_price, size, self.c_mults[symbol])
    )
    return payload


def _build_monitor_positions_section(
    self,
    *,
    balance_raw: float,
    market: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    positions: dict[str, dict[str, Any]] = {}
    total_we_by_pside = {"long": 0.0, "short": 0.0}
    for symbol, pos in self.positions.items():
        for pside in ("long", "short"):
            side_pos = pos.get(pside, {})
            if not isinstance(side_pos, dict):
                continue
            size = float(side_pos.get("size", 0.0) or 0.0)
            price = float(side_pos.get("price", 0.0) or 0.0)
            if size != 0.0 and balance_raw > 0.0 and symbol in self.c_mults:
                total_we_by_pside[pside] += (
                    pbr.qty_to_cost(size, price, self.c_mults[symbol]) / balance_raw
                )

    for symbol in sorted(self.positions):
        pos = self.positions[symbol]
        market_entry = (
            market.get(symbol, {}) if isinstance(market.get(symbol), dict) else {}
        )
        last_price_raw = market_entry.get("last_price")
        last_price = float(last_price_raw) if last_price_raw is not None else None
        long_pos = pos.get("long", {}) if isinstance(pos.get("long"), dict) else {}
        short_pos = pos.get("short", {}) if isinstance(pos.get("short"), dict) else {}
        positions[symbol] = {
            "long": self._build_monitor_position_side_payload(
                symbol,
                "long",
                long_pos,
                balance_raw=balance_raw,
                last_price=last_price,
                total_we_by_pside=total_we_by_pside,
            ),
            "short": self._build_monitor_position_side_payload(
                symbol,
                "short",
                short_pos,
                balance_raw=balance_raw,
                last_price=last_price,
                total_we_by_pside=total_we_by_pside,
            ),
        }
    return positions


async def _build_monitor_snapshot(self, *, now_ms: Optional[int] = None) -> dict:
    now_ms = utc_ms() if now_ms is None else int(now_ms)
    balance_raw = float(self.get_raw_balance())
    balance_snapped = float(self.get_hysteresis_snapped_balance())
    equity = _monitor_equity(self, balance_raw=balance_raw, now_ms=now_ms)
    account = {
        "balance_raw": balance_raw,
        "balance_snapped": balance_snapped,
        "equity": equity,
    }
    try:
        account["realized_pnl_cumsum"] = {
            "current": float(self._equity_hard_stop_realized_pnl_now()),
        }
    except Exception:
        pass
    market = self._build_monitor_market_section()
    positions = self._build_monitor_positions_section(
        balance_raw=balance_raw, market=market
    )

    open_orders: dict[str, list[dict]] = {}
    for symbol in sorted(self.open_orders):
        symbol_orders = []
        for order in self.open_orders.get(symbol, []):
            try:
                symbol_orders.append(
                    {
                        "id": order.get("id"),
                        "custom_id": order.get("custom_id"),
                        "side": order["side"],
                        "position_side": order["position_side"],
                        "qty": abs(float(order["qty"])),
                        "price": float(order["price"]),
                        "reduce_only": bool(
                            (
                                order["position_side"] == "long"
                                and order["side"] == "sell"
                            )
                            or (
                                order["position_side"] == "short"
                                and order["side"] == "buy"
                            )
                        ),
                        "pb_order_type": self._resolve_pb_order_type(order),
                    }
                )
            except Exception:
                continue
        open_orders[symbol] = symbol_orders

    return {
        "meta": {
            "exchange": self.exchange,
            "user": self.user,
            "quote": self.quote,
            "pid": os.getpid(),
            "bot_start_ts_ms": self.start_time_ms,
            "ts_ms": now_ms,
            "current_cycle_ts_ms": getattr(self, "_console_ordinary_outer_completed_ms", None),
            "runtime": (
                getattr(self, "runtime_identity", None).to_dict()
                if getattr(self, "runtime_identity", None) is not None
                else {}
            ),
        },
        "account": account,
        "health": self._build_health_summary_payload(now_ms=now_ms),
        "positions": positions,
        "open_orders": open_orders,
        "modes": {
            "source": "last_applied_rust_symbol_states",
            "captured_at_ms": (getattr(self, "_monitor_ordinary_observation", None) or {}).get("captured_at_ms"),
            "effective": {
                "long": dict(self.PB_modes.get("long", {})),
                "short": dict(self.PB_modes.get("short", {})),
            },
            "runtime_forced": {
                "long": dict(self._runtime_forced_modes.get("long", {})),
                "short": dict(self._runtime_forced_modes.get("short", {})),
            },
        },
        "hsl": _monitor_hsl_section(self, now_ms=now_ms),
        "ordinary": ordinary_diagnostics.snapshot(self, now_ms=now_ms),
        "market": market,
        "trailing": self._build_monitor_trailing_section(
            balance_raw=balance_raw,
            balance_strategy=balance_snapped,
            market=market,
        ),
        "forager": await self._build_monitor_forager_section(),
        "unstuck": self._build_monitor_unstuck_section(),
        "recent": self._build_monitor_recent_section(),
    }


async def _monitor_flush_snapshot(
    self, *, force: bool = False, ts: Optional[int] = None
) -> bool:
    publisher = getattr(self, "monitor_publisher", None)
    if publisher is None:
        return False
    lock = getattr(self, "_monitor_snapshot_flush_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        self._monitor_snapshot_flush_lock = lock
    async with lock:
        try:
            snapshot = await self._build_monitor_snapshot(now_ms=ts)
            cancelled = Event()
            write = asyncio.create_task(
                asyncio.to_thread(
                    publisher.write_snapshot, snapshot, ts=ts, force=force, cancelled=cancelled
                )
            )
            try:
                return await asyncio.shield(write)
            except asyncio.CancelledError:
                cancelled.set()
                await write
                raise
        except Exception as exc:
            logging.error("[monitor] snapshot flush failed | error_type=%s", bounded_exception_type(exc))
            return False
