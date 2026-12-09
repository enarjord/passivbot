from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import sys
import time
from collections import Counter
from typing import Iterable

from config.access import get_optional_live_value
from live.diagnostic_safety import bounded_exception_type
from live.event_bus import EventTypes, ReasonCodes
from live.market_snapshot import (
    DEGRADED_QUOTE_SOURCES,
    DEGRADED_QUOTE_SOURCE_LIVE_WS,
    DEGRADED_QUOTE_SOURCE_RECENT_1M,
    MarketSnapshot,
    MarketSnapshotPayloadError,
    MarketSnapshotUnavailable,
    RECENT_1M_CANDLE_FALLBACK_MAX_AGE_MS,
    bind_quote_probe_guard,
    effective_snapshot_max_age_ms,
    is_owner_directed_backoff,
    is_quote_probe_expired,
    reset_quote_probe_guard,
)
from ccxt.base.errors import NetworkError
from utils import utc_ms


_DEGRADED_QUOTE_WARN_INTERVAL_SECONDS = 60.0


def _utc_ms() -> int:
    passivbot_module = sys.modules.get("passivbot")
    time_fn = getattr(passivbot_module, "utc_ms", None)
    if callable(time_fn):
        return int(time_fn())
    return int(utc_ms())


def _passivbot_module():
    module = sys.modules.get("passivbot")
    if module is None:
        import passivbot as module  # type: ignore
    return module


def _bounded_pre_create_skip_details(details: list[dict] | None) -> list[dict]:
    bounded: list[dict] = []
    for item in list(details or [])[:8]:
        if not isinstance(item, dict):
            continue
        compact = {}
        for key in (
            "surface",
            "reason",
            "symbol",
            "age_ms",
            "max_age_ms",
            "epoch",
            "min_epoch",
        ):
            value = item.get(key)
            if value is not None:
                compact[key] = value
        if compact:
            bounded.append(compact)
    return bounded


def _pre_create_skip_structured_console_available(bot) -> bool:
    pipeline = getattr(bot, "_live_event_pipeline", None)
    return bool(
        callable(getattr(bot, "_emit_execution_create_filter_event", None))
        and getattr(bot, "live_event_console_enabled", False)
        and callable(getattr(pipeline, "emit", None))
        and getattr(pipeline, "console_sink", None) is not None
    )


def _emit_pre_create_skip_event(
    bot,
    *,
    reason_code: str,
    orders: list[dict],
    symbols: list[str],
    stage: str,
    message: str,
    details: list[dict] | None = None,
    error_type: str | None = None,
) -> bool:
    emit_filter_event = getattr(bot, "_emit_execution_create_filter_event", None)
    if not callable(emit_filter_event):
        return False
    structured_console_available = _pre_create_skip_structured_console_available(bot)
    details_count = len(details or [])
    try:
        emitted = emit_filter_event(
            event_type=EventTypes.EXECUTION_CREATE_SKIPPED,
            status="skipped",
            reason_code=reason_code,
            order_count=len(orders),
            symbols=symbols,
            level="warning",
            message=message,
            data={
                "stage": stage,
                "details": _bounded_pre_create_skip_details(details),
                "details_count": details_count,
                "details_truncated": details_count > 8,
                "error_type": error_type,
            },
        )
    except Exception as exc:
        logging.debug(
            "[event] failed to emit pre-create skip event | stage=%s "
            "error_type=%s action=use_legacy_warning",
            stage,
            bounded_exception_type(exc),
        )
        return False
    return structured_console_available and bool(emitted)


def _accepts_kwarg(fn, name: str) -> bool:
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _market_snapshot_shutting_down(bot) -> bool:
    if bool(getattr(bot, "stop_signal_received", False)):
        return True
    shutdown_fn = getattr(bot, "_shutdown_requested", None)
    if callable(shutdown_fn) and bool(shutdown_fn()):
        return True
    provider = getattr(bot, "market_snapshot_provider", None)
    return bool(getattr(provider, "_closing", False))


def _order_eligible_for_degraded_quote(bot, order: dict) -> bool:
    """Return True only for closes/reduces or held-position management orders.

    Fresh initial entries on flat sides must always use a primary market quote,
    whereas held-position completions (including ``entry_initial_partial_*``
    emitted when an existing position is below 80% of initial qty) follow the
    held-position management policy.
    """
    if bool(order.get("reduce_only")):
        return True
    symbol = str(order.get("symbol") or "")
    pside = str(order.get("position_side") or order.get("pside") or "").lower()
    if not symbol or pside not in ("long", "short"):
        return False
    positions = getattr(bot, "positions", None)
    if not isinstance(positions, dict):
        return False
    pos = (positions.get(symbol) or {}).get(pside)
    if not isinstance(pos, dict):
        return False
    try:
        return abs(float(pos.get("size") or 0.0)) > 0.0
    except (TypeError, ValueError):
        return False


def record_bulk_ticker_fallback_event(bot, payload: dict) -> None:
    """Emit bounded structured telemetry when bulk fetch_tickers falls back to per-symbol tickers."""
    data = dict(payload or {})
    emit_event = getattr(bot, "_emit_live_event", None)
    structured_console = _risk_input_structured_console_available(bot)
    emitted = False
    if callable(emit_event):
        try:
            emitted = bool(
                emit_event(
                    EventTypes.RISK_INPUT_STATUS,
                    component="market.quotes",
                    level="warning",
                    status="degraded",
                    reason_code=ReasonCodes.MARKET_QUOTE_DEGRADED_FALLBACK,
                    message=(
                        f"bulk ticker snapshot failed ({data.get('error_type') or 'unavailable'}); "
                        f"falling back to per-symbol tickers for {data.get('symbols', 0)} symbols"
                    ),
                    data={
                        "exchange": str(data.get("exchange") or getattr(bot, "exchange", "") or ""),
                        "symbols": int(data.get("symbols") or 0),
                        "error_type": str(data.get("error_type") or "unavailable")[:64],
                        "action": "fallback_symbols",
                    },
                )
            )
        except Exception as exc:
            logging.debug(
                "[event] failed to emit bulk ticker fallback event | error_type=%s",
                bounded_exception_type(exc),
            )
            emitted = False
    if not (structured_console and emitted):
        logging.warning(
            "[market] bulk ticker snapshot fetch failed; falling back to per-symbol tickers | "
            "exchange=%s symbols=%s error_type=%s action=fallback_symbols",
            str(data.get("exchange") or getattr(bot, "exchange", "") or ""),
            int(data.get("symbols") or 0),
            str(data.get("error_type") or "unavailable"),
        )


async def _populate_hyperliquid_primary_fallback_quotes(
    bot,
    missing: list[str],
    snapshots: dict[str, MarketSnapshot],
    *,
    context: str,
) -> None:
    """Populate valid primary quotes from Hyperliquid allMids and symbol tickers in place."""
    if not missing:
        return
    cca = getattr(bot, "cca", None)
    hl_info_url = getattr(bot, "_hl_info_url", None)
    if cca is None or not callable(getattr(cca, "fetch", None)) or not callable(hl_info_url):
        return
    if is_quote_probe_expired():
        return
    try:
        fetched = await cca.fetch(
            hl_info_url(),
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"type": "allMids"}),
        )
        coin_to_sym = (
            {v: k for k, v in bot.symbol_ids.items()} if bot.symbol_ids else {}
        )
        fetched_ms = _utc_ms()
        for coin, mid_str in fetched.items():
            sym = coin_to_sym.get(coin)
            if sym not in missing:
                continue
            price = float(mid_str)
            snap = MarketSnapshot(
                symbol=sym,
                bid=price,
                ask=price,
                last=price,
                fetched_ms=fetched_ms,
                source="hyperliquid_all_mids",
            )
            if snap.is_valid():
                snapshots[sym] = snap
    except (MarketSnapshotUnavailable, NetworkError, OSError) as exc:
        if is_owner_directed_backoff(exc):
            raise
        logging.debug(
            "[market] hyperliquid allMids snapshot failed | "
            "context=%s symbols=%s error_type=%s action=try_symbol_tickers",
            context,
            len(missing),
            bounded_exception_type(exc),
        )
    if _market_snapshot_shutting_down(bot):
        raise MarketSnapshotUnavailable("market snapshot provider closing")
    if is_quote_probe_expired():
        return
    still_missing = [
        symbol
        for symbol in missing
        if symbol not in snapshots or not snapshots[symbol].is_valid()
    ]
    if still_missing and hasattr(bot, "fetch_tickers_for_symbols"):
        try:
            fetched_symbol_tickers = await bot.fetch_tickers_for_symbols(still_missing)
            fetched_ms = _utc_ms()
            for symbol, ticker in fetched_symbol_tickers.items():
                if symbol not in still_missing or not isinstance(ticker, dict):
                    continue
                try:
                    last = float(ticker.get("last") or ticker.get("close"))
                    bid = float(ticker.get("bid"))
                    ask = float(ticker.get("ask"))
                except (TypeError, ValueError):
                    continue
                source = ticker.get("source")
                if not (last > 0.0 and bid > 0.0 and ask > 0.0):
                    continue
                snap = MarketSnapshot(
                    symbol=symbol,
                    bid=bid,
                    ask=ask,
                    last=last,
                    fetched_ms=fetched_ms,
                    source=str(source or "hyperliquid_symbol_tickers"),
                )
                if snap.is_valid():
                    snapshots[symbol] = snap
        except (MarketSnapshotUnavailable, NetworkError, OSError) as exc:
            if is_owner_directed_backoff(exc):
                raise
            logging.debug(
                "[market] hyperliquid symbol ticker snapshot failed | "
                "context=%s symbols=%s error_type=%s action=fail_if_incomplete",
                context,
                len(still_missing),
                bounded_exception_type(exc),
            )


def managed_market_symbols(bot) -> set[str]:
    """Return symbols with an active position or resting open orders."""
    managed: set[str] = set()
    positions = getattr(bot, "positions", None)
    if isinstance(positions, dict):
        for symbol, sides in positions.items():
            if not symbol or not isinstance(sides, dict):
                continue
            for position in sides.values():
                if not isinstance(position, dict):
                    continue
                size = position.get("size")
                try:
                    if size is not None and float(size) != 0.0:
                        managed.add(str(symbol))
                        break
                except (TypeError, ValueError):
                    continue
    open_orders = getattr(bot, "open_orders", None)
    if isinstance(open_orders, dict):
        for symbol, orders in open_orders.items():
            if symbol and orders:
                managed.add(str(symbol))
    return managed


def _live_safety_ttl_ms(bot, default_ms: int = 10_000) -> int:
    getter = getattr(bot, "_live_market_snapshot_max_age_ms", None)
    if callable(getter):
        return max(1_000, int(getter()))
    return max(1_000, int(default_ms))


def _resolve_degraded_managed_quote_fallbacks(
    bot,
    symbols: Iterable[str],
    *,
    now_ms: int,
) -> tuple[dict[str, MarketSnapshot], dict[str, dict]]:
    """Resolve bounded degraded quotes for managed symbols from live WS or recent 1m closes."""
    cm = getattr(bot, "cm", None)
    if cm is None:
        return {}, {}
    safety_ttl_ms = _live_safety_ttl_ms(bot)
    get_ws_price = getattr(cm, "get_recent_live_ws_price", None)
    get_recent_1m = getattr(cm, "get_recent_completed_1m_close", None)
    fallbacks: dict[str, MarketSnapshot] = {}
    meta: dict[str, dict] = {}
    for symbol in symbols:
        if callable(get_ws_price):
            try:
                ws_obs = get_ws_price(symbol, now_ms=now_ms, max_age_ms=safety_ttl_ms)
            except Exception as exc:
                logging.debug(
                    "[market] live WS quote fallback read failed | symbol=%s error_type=%s",
                    symbol,
                    bounded_exception_type(exc),
                )
                ws_obs = None
            if ws_obs is not None:
                price, observed_ms, candle_ts = ws_obs
                snap = MarketSnapshot(
                    symbol=symbol,
                    bid=float(price),
                    ask=float(price),
                    last=float(price),
                    fetched_ms=int(observed_ms),
                    source=DEGRADED_QUOTE_SOURCE_LIVE_WS,
                    exchange_timestamp_ms=int(candle_ts),
                )
                if snap.is_valid() and snap.is_fresh(now_ms, safety_ttl_ms):
                    fallbacks[symbol] = snap
                    meta[symbol] = {
                        "age_ms": int(now_ms - int(observed_ms)),
                        "max_age_ms": int(safety_ttl_ms),
                        "candle_ts": int(candle_ts),
                    }
                    continue
        if callable(get_recent_1m):
            try:
                candle_obs = get_recent_1m(
                    symbol,
                    now_ms=now_ms,
                    max_age_ms=RECENT_1M_CANDLE_FALLBACK_MAX_AGE_MS,
                )
            except Exception as exc:
                logging.debug(
                    "[market] recent 1m candle quote fallback read failed | symbol=%s error_type=%s",
                    symbol,
                    bounded_exception_type(exc),
                )
                candle_obs = None
            if candle_obs is not None:
                price, candle_ts = candle_obs
                bar_close_ms = int(candle_ts) + 60_000
                close_age_ms = int(now_ms - bar_close_ms)
                if 0 <= close_age_ms <= RECENT_1M_CANDLE_FALLBACK_MAX_AGE_MS:
                    snap = MarketSnapshot(
                        symbol=symbol,
                        bid=float(price),
                        ask=float(price),
                        last=float(price),
                        fetched_ms=bar_close_ms,
                        source=DEGRADED_QUOTE_SOURCE_RECENT_1M,
                        exchange_timestamp_ms=int(candle_ts),
                    )
                    if snap.is_valid() and snap.is_fresh(now_ms, safety_ttl_ms):
                        fallbacks[symbol] = snap
                        meta[symbol] = {
                            "age_ms": close_age_ms,
                            "max_age_ms": int(RECENT_1M_CANDLE_FALLBACK_MAX_AGE_MS),
                            "candle_ts": int(candle_ts),
                        }
                        continue
    return fallbacks, meta


def _risk_input_structured_console_available(bot) -> bool:
    pipeline = getattr(bot, "_live_event_pipeline", None)
    return bool(
        callable(getattr(bot, "_emit_live_event", None))
        and getattr(bot, "live_event_console_enabled", False)
        and callable(getattr(pipeline, "emit", None))
        and getattr(pipeline, "console_sink", None) is not None
    )


def _record_degraded_quote_fallback_usage(
    bot,
    fallbacks: dict[str, MarketSnapshot],
    meta: dict[str, dict],
    *,
    context: str,
    error_type: str | None = None,
) -> None:
    if not fallbacks:
        return
    state = getattr(bot, "_degraded_market_quote_state", None)
    if not isinstance(state, dict):
        state = {}
        try:
            bot._degraded_market_quote_state = state
        except Exception:
            pass
    now_mono = time.monotonic()
    emit_event = getattr(bot, "_emit_live_event", None)
    structured_console = _risk_input_structured_console_available(bot)
    for symbol in sorted(fallbacks):
        snap = fallbacks[symbol]
        info = meta.get(symbol, {})
        prev = state.get(symbol)
        consecutive_uses = int(prev.get("count", 0)) + 1 if isinstance(prev, dict) else 1
        source_changed = not isinstance(prev, dict) or prev.get("source") != snap.source
        last_warn = float(prev.get("last_warn_monotonic", 0.0)) if isinstance(prev, dict) else 0.0
        should_emit = (
            consecutive_uses == 1
            or source_changed
            or (now_mono - last_warn >= _DEGRADED_QUOTE_WARN_INTERVAL_SECONDS)
        )
        state[symbol] = {
            "count": consecutive_uses,
            "source": snap.source,
            "last_warn_monotonic": now_mono if should_emit else last_warn,
        }
        if not should_emit:
            continue
        age_ms = int(info.get("age_ms", 0))
        max_age_ms = int(info.get("max_age_ms", 0))
        data = {
            "symbol": symbol,
            "context": str(context),
            "reason": "primary_ticker_unavailable",
            "source": snap.source,
            "age_ms": age_ms,
            "max_age_ms": max_age_ms,
            "consecutive_uses": consecutive_uses,
            "error_type": error_type,
        }
        emitted = False
        if callable(emit_event):
            try:
                emitted = bool(
                    emit_event(
                        EventTypes.RISK_INPUT_STATUS,
                        component="market.quotes",
                        level="warning",
                        status="degraded",
                        reason_code=ReasonCodes.MARKET_QUOTE_DEGRADED_FALLBACK,
                        symbol=symbol,
                        message=(
                            f"using degraded {snap.source} quote for {symbol} "
                            f"(age_ms={age_ms}, consecutive_uses={consecutive_uses})"
                        ),
                        data=data,
                    )
                )
            except Exception as exc:
                logging.debug(
                    "[event] failed to emit degraded quote fallback event | symbol=%s "
                    "error_type=%s action=use_legacy_warning",
                    symbol,
                    bounded_exception_type(exc),
                )
                emitted = False
        if not (structured_console and emitted):
            logging.warning(
                "[market] using degraded market quote fallback | symbol=%s context=%s "
                "reason=primary_ticker_unavailable source=%s age_ms=%d max_age_ms=%d "
                "consecutive_uses=%d error_type=%s",
                symbol,
                context,
                snap.source,
                age_ms,
                max_age_ms,
                consecutive_uses,
                error_type or "unavailable",
            )


def _record_primary_quote_recovery(
    bot,
    symbols: Iterable[str],
    *,
    context: str,
) -> None:
    state = getattr(bot, "_degraded_market_quote_state", None)
    if not isinstance(state, dict) or not state:
        return
    emit_event = getattr(bot, "_emit_live_event", None)
    structured_console = _risk_input_structured_console_available(bot)
    for symbol in sorted(set(str(s) for s in symbols if s)):
        prev = state.pop(symbol, None)
        if not isinstance(prev, dict):
            continue
        prev_source = str(prev.get("source") or "unknown")
        prev_count = int(prev.get("count", 0))
        data = {
            "symbol": symbol,
            "context": str(context),
            "previous_source": prev_source,
            "previous_consecutive_uses": prev_count,
        }
        emitted = False
        if callable(emit_event):
            try:
                emitted = bool(
                    emit_event(
                        EventTypes.RISK_INPUT_STATUS,
                        component="market.quotes",
                        level="info",
                        status="succeeded",
                        reason_code=ReasonCodes.MARKET_QUOTE_DEGRADED_FALLBACK,
                        symbol=symbol,
                        message=(
                            f"recovered primary ticker quotes for {symbol} "
                            f"(previous_source={prev_source}, uses={prev_count})"
                        ),
                        data=data,
                    )
                )
            except Exception as exc:
                logging.debug(
                    "[event] failed to emit quote recovery event | symbol=%s error_type=%s",
                    symbol,
                    bounded_exception_type(exc),
                )
                emitted = False
        if not (structured_console and emitted):
            logging.info(
                "[market] recovered primary market quotes | symbol=%s context=%s "
                "previous_source=%s previous_consecutive_uses=%d",
                symbol,
                context,
                prev_source,
                prev_count,
            )


def _record_fresh_entry_blocks(bot, orders: list[dict], reason: str) -> None:
    """Observe an existing pre-create filter without affecting its decision."""
    trace = getattr(bot, "_fresh_entry_eligibility_trace", None)
    recorder = getattr(trace, "record_blocked_orders", None)
    if not callable(recorder):
        return
    try:
        recorder(orders, reason)
    except Exception as exc:
        bot._fresh_entry_eligibility_trace = None
        logging.debug(
            "[entry] fresh-entry eligibility trace disabled during market filter | "
            "reason=%s error_type=%s action=disable_trace",
            reason,
            bounded_exception_type(exc),
        )


def market_snapshot_ticker_strategy(bot) -> str:
    """Choose the cheapest safe ticker endpoint shape for market snapshots."""
    explicit = get_optional_live_value(
        bot.config, "market_snapshot_ticker_strategy", None
    )
    if explicit is not None:
        mode = str(explicit).lower()
        if mode == "auto":
            explicit = None
        elif mode in {"bulk", "symbols"}:
            return mode
        else:
            logging.warning(
                "[market] invalid live.api.market_snapshot_ticker_strategy=%r; using exchange default",
                explicit,
            )
    if str(getattr(bot, "exchange", "") or "").lower() == "bitget":
        return "symbols"
    if str(getattr(bot, "exchange", "") or "").lower() == "hyperliquid":
        return "symbols"
    if str(getattr(bot, "exchange", "") or "").lower() == "kucoin":
        return "symbols"
    if str(getattr(bot, "exchange", "") or "").lower() == "bitunix":
        # Its bulk websocket reader waits for every active market, including
        # unrelated quiet markets. Refresh only the quotes this action needs.
        return "symbols"
    return "bulk"


async def partition_market_quotes(
    symbols,
    read,
    *,
    max_age_ms,
    priority_symbols=(),
    partial_value=None,
    partial_meta_out=None,
    on_retired_task=None,
):
    """Retry an incomplete cohort per symbol within half the quote lifetime."""
    from live.market_snapshot import combine_quote_failures, is_owner_directed_backoff

    snapshots = {}
    harvested_snaps = {}
    priority_set = set(priority_symbols or ())
    try:
        return await read(symbols)
    except MarketSnapshotUnavailable as exc:
        probe_cap_s = max(0.01, float(max_age_ms) / 2000.0)
        priority_deadline_mono = time.monotonic() + probe_cap_s
        optional_deadline_mono = priority_deadline_mono
        if callable(partial_value):
            partial = getattr(exc, "partial_snapshots", None)
            if isinstance(partial, dict):
                now_ms = _utc_ms()
                harvested_symbols: set[str] = set()
                min_priority_remaining_s: float | None = None
                for symbol in symbols:
                    snap = partial.get(symbol)
                    if (
                        snap is not None
                        and snap.is_valid()
                        and snap.is_fresh(
                            now_ms,
                            effective_snapshot_max_age_ms(snap.source, max_age_ms),
                        )
                    ):
                        projected = partial_value(snap)
                        if projected is not None:
                            snapshots[symbol] = projected
                            harvested_snaps[symbol] = snap
                            harvested_symbols.add(symbol)
                            if symbol in priority_set:
                                eff_ttl_ms = effective_snapshot_max_age_ms(
                                    snap.source, max_age_ms
                                )
                                snap_age_s = max(
                                    0.0, (now_ms - int(snap.fetched_ms)) / 1000.0
                                )
                                snap_rem_s = max(
                                    0.0, (float(eff_ttl_ms) / 1000.0) - snap_age_s
                                )
                                if (
                                    min_priority_remaining_s is None
                                    or snap_rem_s < min_priority_remaining_s
                                ):
                                    min_priority_remaining_s = snap_rem_s
                if harvested_symbols and isinstance(partial_meta_out, dict):
                    partial_meta_out["symbols"] = harvested_symbols
                    partial_meta_out["meta"] = dict(
                        getattr(exc, "partial_degraded_meta", None) or {}
                    )
                    partial_meta_out["error_type"] = getattr(exc, "primary_error_type", None)
                if min_priority_remaining_s is not None:
                    # Optional (non-priority / flat) retries must not outlive an already-quoted
                    # priority symbol's TTL, while missing priority symbols keep the full bounded
                    # probe budget so an aging sibling cannot starve their recovery.
                    optional_deadline_mono = min(
                        priority_deadline_mono,
                        time.monotonic() + min_priority_remaining_s * 0.5,
                    )
        remaining = [symbol for symbol in symbols if symbol not in snapshots]
        if not remaining:
            return snapshots
        if len(symbols) < 2:
            raise

    # A bulk outage must not fan out into unbounded concurrent connector calls.
    slots = asyncio.Semaphore(8)
    ordered = sorted(remaining, key=lambda symbol: symbol not in priority_symbols)
    abort_exc: BaseException | None = None
    tasks: list[asyncio.Task] = []
    already_cancelled: set[asyncio.Task] = set()
    retired_tasks: set[asyncio.Task] = set()

    def _cancel_once(task: asyncio.Task) -> None:
        if not task.done() and not task.cancelling() and task not in already_cancelled:
            already_cancelled.add(task)
            task.cancel()

    def _abort_all(exc: BaseException) -> None:
        nonlocal abort_exc
        current = asyncio.current_task()
        if current in retired_tasks:
            return
        if abort_exc is None:
            abort_exc = exc
        for task in tasks:
            if task is not current and task not in retired_tasks:
                _cancel_once(task)

    async def probe(symbol):
        if abort_exc is not None:
            return {}
        sym_deadline_mono = (
            priority_deadline_mono if symbol in priority_set else optional_deadline_mono
        )
        if sym_deadline_mono - time.monotonic() <= 0.0:
            return {}
        try:
            async with slots:
                current_task = asyncio.current_task()

                def _probe_expired() -> bool:
                    sym_deadline_now = (
                        priority_deadline_mono
                        if symbol in priority_set
                        else optional_deadline_mono
                    )
                    return (
                        abort_exc is not None
                        or sym_deadline_now - time.monotonic() <= 0.0
                        or (current_task is not None and current_task in retired_tasks)
                    )

                if _probe_expired():
                    return {}
                guard_token = bind_quote_probe_guard(_probe_expired)
                try:
                    return await read([symbol])
                finally:
                    reset_quote_probe_guard(guard_token)
        except asyncio.CancelledError:
            if abort_exc is not None:
                return {}
            raise
        except (MarketSnapshotUnavailable, TimeoutError):
            return {}
        except Exception as exc:
            _abort_all(exc)
            raise

    def _tighten_optional_deadline_for_priority_value(val) -> None:
        nonlocal optional_deadline_mono
        fetched_ms = getattr(val, "fetched_ms", None)
        source = getattr(val, "source", None)
        if fetched_ms is None or source is None:
            return
        eff_ttl_ms = effective_snapshot_max_age_ms(source, max_age_ms)
        snap_age_s = max(0.0, (_utc_ms() - int(fetched_ms)) / 1000.0)
        snap_rem_s = max(0.0, (float(eff_ttl_ms) / 1000.0) - snap_age_s)
        optional_deadline_mono = min(
            optional_deadline_mono,
            time.monotonic() + snap_rem_s * 0.5,
        )

    task_to_symbol: dict[asyncio.Task, str] = {}
    deadline_cancelled: set[asyncio.Task] = set()
    for symbol in ordered:
        t = asyncio.create_task(probe(symbol))
        tasks.append(t)
        task_to_symbol[t] = symbol

    def _retire_stalled(stalled_tasks) -> None:
        for stalled in stalled_tasks:
            if stalled in retired_tasks:
                continue
            retired_tasks.add(stalled)
            if callable(on_retired_task):
                on_retired_task(stalled)
            else:
                stalled.add_done_callback(
                    lambda t: None if t.cancelled() else t.exception()
                )

    pending: set[asyncio.Task] = set(tasks)
    try:
        while pending:
            if abort_exc is not None:
                done, still_pending = await asyncio.wait(pending, timeout=0.05)
                if still_pending:
                    _retire_stalled(still_pending)
                pending = set()
                break
            now_mono = time.monotonic()
            pending_priority = [
                t for t in pending if task_to_symbol[t] in priority_set
            ]
            pending_optional = [
                t for t in pending if task_to_symbol[t] not in priority_set
            ]
            # Expire optional probes promptly at optional_deadline_mono even while
            # priority probes remain active, so optional work cannot outlive its
            # cutoff or abort active priority recovery.
            if pending_optional and now_mono >= optional_deadline_mono:
                for opt_task in pending_optional:
                    deadline_cancelled.add(opt_task)
                    _cancel_once(opt_task)
                    pending.discard(opt_task)
                _retire_stalled(pending_optional)
                continue
            if pending_priority and now_mono >= priority_deadline_mono:
                for ptask in list(pending):
                    deadline_cancelled.add(ptask)
                    _cancel_once(ptask)
                _retire_stalled(pending)
                pending = set()
                break
            deadlines = []
            if pending_priority:
                deadlines.append(priority_deadline_mono)
            if pending_optional:
                deadlines.append(optional_deadline_mono)
            wait_s = max(0.0, min(deadlines) - now_mono)
            done, pending = await asyncio.wait(
                pending,
                timeout=wait_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for finished in done:
                if finished.cancelled():
                    continue
                if finished.exception() is not None:
                    continue
                sym = task_to_symbol[finished]
                res = finished.result()
                if isinstance(res, dict) and sym in res:
                    snapshots[sym] = res[sym]
                    if sym in priority_set:
                        _tighten_optional_deadline_for_priority_value(res[sym])
        if deadline_cancelled and abort_exc is None:
            await asyncio.sleep(0)
    except asyncio.CancelledError:
        for t in tasks:
            _cancel_once(t)
        try:
            unfinished = [t for t in tasks if not t.done()]
            if unfinished:
                await asyncio.wait(unfinished, timeout=0.05)
        finally:
            _retire_stalled(tasks)
        raise

    completed_failures: list[BaseException] = []
    seen_failure_ids: set[int] = set()
    for t in tasks:
        if t in retired_tasks:
            continue
        if t.done() and not t.cancelled():
            exc = t.exception()
            if exc is not None and id(exc) not in seen_failure_ids:
                seen_failure_ids.add(id(exc))
                completed_failures.append(exc)
    if abort_exc is not None and id(abort_exc) not in seen_failure_ids:
        completed_failures.insert(0, abort_exc)
    if abort_exc is not None or completed_failures:
        # Yield once so newly cancelled unwatched provider-owned fallback tasks
        # process their CancelledError before the caller observes backoff.
        # Keep this yield inside the cancellation ownership boundary so a parent
        # cancel here still transfers every completed and unfinished probe task.
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            _retire_stalled(tasks)
            raise
        unfinished = [t for t in tasks if not t.done()]
        if unfinished:
            _retire_stalled(unfinished)
        raise combine_quote_failures(completed_failures)
    for t in tasks:
        if t in retired_tasks:
            continue
        if not t.done():
            if t in deadline_cancelled:
                continue
        if t.cancelled():
            if t in deadline_cancelled:
                continue
            raise asyncio.CancelledError()
    if harvested_snaps:
        post_ms = _utc_ms()
        expired_harvested: set[str] = set()
        for sym, snap in harvested_snaps.items():
            if not snap.is_fresh(
                post_ms,
                effective_snapshot_max_age_ms(snap.source, max_age_ms),
            ):
                snapshots.pop(sym, None)
                expired_harvested.add(sym)
        if expired_harvested and isinstance(partial_meta_out, dict):
            meta_syms = partial_meta_out.get("symbols")
            if isinstance(meta_syms, set):
                meta_syms.difference_update(expired_harvested)
    return snapshots


async def filter_fresh_market_snapshot_creations(
    bot,
    orders: list[dict],
    *,
    planning_snapshot=None,
) -> list[dict]:
    """Block staged order creations unless live market snapshots are still fresh."""
    if not orders:
        return orders
    symbols = sorted({str(order["symbol"]) for order in orders if order.get("symbol")})
    if not symbols:
        return orders
    if planning_snapshot is None:
        planning_snapshot_invalid = (
            bot._current_planning_snapshot_invalid_for_creations(symbols)
        )
    else:
        from live import planning_gates

        planning_snapshot_invalid = (
            planning_gates.current_planning_snapshot_invalid_for_creations(
                bot, symbols, snapshot=planning_snapshot
            )
        )

    if planning_snapshot_invalid:
        blocked_symbols = set()
        for row in planning_snapshot_invalid:
            category = (row.get("surface"), row.get("reason")) if isinstance(row, dict) else None
            if category == ("market_snapshot", "snapshot_too_old"):
                continue
            if category in {
                ("market_snapshot", "missing_symbols"),
                ("planning_snapshot", "creation_symbols_not_in_snapshot"),
            } and row.get("symbols"):
                blocked_symbols.update(row["symbols"])
            else:
                blocked_symbols.update(symbols)
        if blocked_symbols:
            skipped = [order for order in orders if order["symbol"] in blocked_symbols]
            structured_console_owned = _emit_pre_create_skip_event(
                bot,
                reason_code=ReasonCodes.PRE_CREATE_PLANNING_SNAPSHOT_INVALID,
                orders=skipped,
                symbols=sorted(blocked_symbols),
                stage="planning_snapshot",
                message="create orders skipped because planning snapshot is invalid before create",
                details=planning_snapshot_invalid,
            )
            if not structured_console_owned:
                logging.warning(
                    "[market] skipping order creation; planning snapshot invalid before create | symbols=%s details=%s",
                    bot._log_symbols(sorted(blocked_symbols), limit=12),
                    bot._log_compact_symbol_payload(planning_snapshot_invalid[:8]),
                )
            _record_fresh_entry_blocks(
                bot, skipped, "pre_create_planning_snapshot_invalid"
            )
            orders = [order for order in orders if order["symbol"] not in blocked_symbols]
            symbols = sorted(set(symbols) - blocked_symbols)
            if not orders:
                return []
        else:
            logging.info(
                "[market] refreshing stale planning market snapshot before create | symbols=%s stale=%s",
                bot._log_symbols(symbols, limit=12),
                len(planning_snapshot_invalid),
            )

    degraded_eligible_symbols = {
        str(order["symbol"])
        for order in orders
        if order.get("symbol") and _order_eligible_for_degraded_quote(bot, order)
    }

    async def read(group):
        options = {}
        if group != symbols and _accepts_kwarg(
            bot._get_live_market_snapshots, "prefer_symbols"
        ):
            options["prefer_symbols"] = True
        eligible_in_group = degraded_eligible_symbols & set(group)
        if eligible_in_group and _accepts_kwarg(
            bot._get_live_market_snapshots, "allow_managed_candle_fallback"
        ):
            if _accepts_kwarg(
                bot._get_live_market_snapshots, "managed_candle_fallback_symbols"
            ):
                options["allow_managed_candle_fallback"] = True
                options["managed_candle_fallback_symbols"] = eligible_in_group
            elif set(group).issubset(degraded_eligible_symbols):
                options["allow_managed_candle_fallback"] = True
        return await bot._get_live_market_snapshots(
            group,
            max_age_ms=bot._live_market_snapshot_max_age_ms(),
            context="pre_create",
            allow_completed_candle_fallback=False,
            **options,
        )

    partial_meta_out: dict = {}
    try:
        snapshots = await partition_market_quotes(
            symbols,
            read,
            max_age_ms=bot._live_market_snapshot_max_age_ms(),
            priority_symbols={
                order["symbol"]
                for order in orders
                if order.get("symbol") and _order_eligible_for_degraded_quote(bot, order)
            },
            partial_value=lambda snap: snap,
            partial_meta_out=partial_meta_out,
            on_retired_task=getattr(
                getattr(bot, "market_snapshot_provider", None),
                "_register_retired_connector_task",
                None,
            ),
        )
        bot._record_market_snapshot_surface(symbols, snapshots)
        invalid = bot._market_snapshot_signature_invalid(symbols)
    except Exception as exc:
        if (
            is_owner_directed_backoff(exc)
            or getattr(exc, "_market_snapshot_retained_structural", False)
            or isinstance(exc, (ExceptionGroup, MarketSnapshotPayloadError))
            or not isinstance(
                exc,
                (
                    MarketSnapshotUnavailable,
                    NetworkError,
                    OSError,
                    TimeoutError,
                    RuntimeError,
                ),
            )
        ):
            raise
        error_type = bounded_exception_type(exc)
        structured_console_owned = _emit_pre_create_skip_event(
            bot,
            reason_code=ReasonCodes.PRE_CREATE_MARKET_SNAPSHOT_UNAVAILABLE,
            orders=orders,
            symbols=symbols,
            stage="market_snapshot_refresh",
            message="create orders skipped because pre-create market snapshot refresh failed",
            error_type=error_type,
        )
        if not structured_console_owned:
            logging.warning(
                "[market] skipping order creation; failed pre-create market snapshot refresh | "
                "symbols=%s error_type=%s action=skip_create",
                bot._log_symbols(symbols, limit=12),
                error_type,
            )
        _record_fresh_entry_blocks(
            bot, orders, "pre_create_market_snapshot_unavailable"
        )
        return []
    if invalid:
        rejected = {row["symbol"] for row in invalid if "symbol" in row}
        if any("symbol" not in row for row in invalid):
            rejected = set(symbols)
        skipped = [order for order in orders if order["symbol"] in rejected]
        structured_console_owned = _emit_pre_create_skip_event(
            bot,
            reason_code=ReasonCodes.PRE_CREATE_MARKET_SNAPSHOT_UNAVAILABLE,
            orders=skipped,
            symbols=sorted(rejected),
            stage="market_snapshot_validation",
            message="create orders skipped because pre-create market snapshots are stale",
            details=invalid,
        )
        if not structured_console_owned:
            logging.warning(
                "[market] skipping order creation; stale pre-create market snapshots | symbols=%s details=%s",
                bot._log_symbols(sorted(rejected), limit=12),
                bot._log_compact_symbol_payload(invalid[:8]),
            )
        _record_fresh_entry_blocks(
            bot, skipped, "pre_create_market_snapshot_unavailable"
        )
        orders = [order for order in orders if order["symbol"] not in rejected]
        snapshots = {symbol: snap for symbol, snap in snapshots.items() if symbol not in rejected}
        if not orders:
            return []
    degraded_blocked_orders = [
        order
        for order in orders
        if (
            order.get("symbol") in snapshots
            and snapshots[order["symbol"]].source in DEGRADED_QUOTE_SOURCES
            and not _order_eligible_for_degraded_quote(bot, order)
        )
    ]
    if degraded_blocked_orders:
        degraded_blocked_symbols = sorted(
            {str(order["symbol"]) for order in degraded_blocked_orders if order.get("symbol")}
        )
        structured_console_owned = _emit_pre_create_skip_event(
            bot,
            reason_code=ReasonCodes.PRE_CREATE_MARKET_SNAPSHOT_UNAVAILABLE,
            orders=degraded_blocked_orders,
            symbols=degraded_blocked_symbols,
            stage="degraded_quote_fresh_entry",
            message="fresh entry creations skipped because only degraded candle fallback quotes are available",
        )
        if not structured_console_owned:
            logging.warning(
                "[market] skipping fresh entry creation; primary quote required | symbols=%s",
                bot._log_symbols(degraded_blocked_symbols, limit=12),
            )
        _record_fresh_entry_blocks(
            bot, degraded_blocked_orders, "pre_create_market_snapshot_unavailable"
        )
        blocked_ids = {id(order) for order in degraded_blocked_orders}
        orders = [order for order in orders if id(order) not in blocked_ids]
        if not orders:
            return []
    partial_symbols = partial_meta_out.get("symbols") or set()
    if partial_symbols:
        admitted_symbols = {str(order["symbol"]) for order in orders if order.get("symbol")}
        admitted_partials = partial_symbols & admitted_symbols & set(snapshots)
        accepted_degraded = {
            symbol: snapshots[symbol]
            for symbol in admitted_partials
            if snapshots[symbol].source in DEGRADED_QUOTE_SOURCES
        }
        if accepted_degraded:
            now_ms = _utc_ms()
            fallback_meta = {
                symbol: {
                    "age_ms": max(0, now_ms - int(snap.fetched_ms)),
                    "max_age_ms": effective_snapshot_max_age_ms(
                        snap.source, bot._live_market_snapshot_max_age_ms()
                    ),
                }
                for symbol, snap in accepted_degraded.items()
            }
            _record_degraded_quote_fallback_usage(
                bot,
                accepted_degraded,
                fallback_meta,
                context="pre_create",
                error_type=partial_meta_out.get("error_type"),
            )
        accepted_primary = [
            symbol
            for symbol in admitted_partials
            if snapshots[symbol].source not in DEGRADED_QUOTE_SOURCES
            and snapshots[symbol].source != "completed_candle_fallback"
        ]
        if accepted_primary:
            _record_primary_quote_recovery(bot, accepted_primary, context="pre_create")
    from live import hsl_live

    hsl_live.owner(bot).quotes.update(snapshots)
    orders = _filter_limit_order_creations_by_market_distance(bot, orders, snapshots)
    return orders


def _limit_order_create_max_market_distance_fraction(bot) -> float:
    raw = get_optional_live_value(
        bot.config, "limit_order_create_max_market_distance_fraction", 0.8
    )
    try:
        threshold = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "live.execution.limit_order_create_max_market_distance_fraction must be numeric"
        ) from exc
    if not math.isfinite(threshold) or threshold < 0.0 or threshold >= 1.0:
        raise ValueError(
            "live.execution.limit_order_create_max_market_distance_fraction must be finite and >= 0.0 and < 1.0"
        )
    return threshold


def _filter_limit_order_creations_by_market_distance(
    bot, orders: list[dict], snapshots: dict[str, MarketSnapshot]
) -> list[dict]:
    threshold = _limit_order_create_max_market_distance_fraction(bot)
    order_market_diff = getattr(_passivbot_module(), "order_market_diff")
    kept: list[dict] = []
    skipped: list[dict] = []
    skipped_symbols: set[str] = set()
    min_mult = 1.0 - threshold
    max_mult = 1.0 + threshold
    for order in orders:
        if str(order.get("type", "limit")).lower() == "market":
            kept.append(order)
            continue
        symbol = str(order.get("symbol") or "")
        snapshot = snapshots.get(symbol)
        if snapshot is None or not snapshot.is_valid():
            kept.append(order)
            continue
        side = str(order.get("side") or "").lower()
        price = float(order["price"])
        market_price = float(snapshot.last)
        dist = float(order_market_diff(side, price, market_price))
        order["_churn_gate_market_distance"] = dist
        if threshold > 0.0 and dist > threshold:
            skipped.append(
                {
                    "order": order,
                    "market_price": market_price,
                    "dist": dist,
                }
            )
            skipped_symbols.add(symbol)
            continue
        kept.append(order)
    if skipped:
        _record_fresh_entry_blocks(
            bot,
            [item["order"] for item in skipped],
            "limit_order_create_market_distance",
        )
        _log_limit_order_distance_skips(
            bot,
            skipped,
            skipped_symbols=skipped_symbols,
            threshold=threshold,
            min_mult=min_mult,
            max_mult=max_mult,
        )
    return kept


def _log_limit_order_distance_skips(
    bot,
    skipped: list[dict],
    *,
    skipped_symbols: set[str],
    threshold: float,
    min_mult: float,
    max_mult: float,
) -> None:
    grouped: Counter[tuple[str, str, str, str]] = Counter()
    for item in skipped:
        order = item["order"]
        grouped[
            (
                str(order.get("symbol") or ""),
                str(order.get("position_side") or ""),
                str(order.get("side") or ""),
                str(order.get("pb_order_type") or ""),
            )
        ] += 1
    if not hasattr(bot, "_limit_order_distance_guard_log_state"):
        bot._limit_order_distance_guard_log_state = {}
    now_ms = _utc_ms()
    should_info = False
    for key in grouped:
        last_info_ms = int(bot._limit_order_distance_guard_log_state.get(key, 0) or 0)
        if now_ms - last_info_ms >= 60 * 60 * 1000:
            should_info = True
            bot._limit_order_distance_guard_log_state[key] = now_ms
    samples: list[str] = []
    for item in skipped[:8]:
        order = item["order"]
        samples.append(
            (
                f"{bot._log_symbol(order.get('symbol'))}:{order.get('side')}:"
                f"{float(order.get('price')):.10g}/market={item['market_price']:.10g}"
            )
        )
    summary = ", ".join(
        (f"{bot._log_symbol(symbol)} {side} {pside} {pb_type or 'unknown'}={count}")
        for (symbol, pside, side, pb_type), count in grouped.items()
    )
    log_fn = logging.info if should_info else logging.debug
    emit_filter_event = getattr(bot, "_emit_execution_create_filter_event", None)
    if callable(emit_filter_event):
        grouped_sample = [
            {
                "symbol": symbol,
                "pside": pside or None,
                "side": side or None,
                "pb_order_type": pb_type or "unknown",
                "count": int(count),
            }
            for (symbol, pside, side, pb_type), count in grouped.most_common(12)
        ]
        order_sample = []
        for item in skipped[:8]:
            order = item["order"]
            order_sample.append(
                {
                    "symbol": str(order.get("symbol") or ""),
                    "pside": str(order.get("position_side") or "") or None,
                    "side": str(order.get("side") or "") or None,
                    "pb_order_type": str(order.get("pb_order_type") or "unknown"),
                    "price": float(order.get("price")),
                    "market_price": float(item["market_price"]),
                    "distance": float(item["dist"]),
                }
            )
        emit_filter_event(
            event_type=EventTypes.EXECUTION_CREATE_SKIPPED,
            status="skipped",
            reason_code=ReasonCodes.LIMIT_ORDER_CREATE_MARKET_DISTANCE,
            order_count=len(skipped),
            symbols=skipped_symbols,
            level="info" if should_info else "debug",
            message="limit order creates skipped because prices are too far from live market",
            data={
                "threshold": float(threshold),
                "min_multiplier": float(min_mult),
                "max_multiplier": float(max_mult),
                "groups": grouped_sample,
                "sample": order_sample,
                "suppressed_text_log": not should_info,
            },
        )
    log_fn(
        "[order] skipped far-from-market limit order creates | "
        "skipped=%d symbols=%s threshold=%.4f min_multiplier=%.4f "
        "max_multiplier=%.4f groups=%s samples=%s "
        "reason=limit_order_create_market_distance",
        len(skipped),
        bot._log_symbols(sorted(skipped_symbols), limit=12),
        threshold,
        min_mult,
        max_mult,
        summary,
        samples,
    )


async def get_live_market_snapshots(
    bot,
    symbols: Iterable[str],
    *,
    max_age_ms: int = 10_000,
    context: str = "live",
    allow_completed_candle_fallback: bool = False,
    allow_managed_candle_fallback: bool = False,
    managed_candle_fallback_symbols: Iterable[str] | None = None,
    prefer_symbols: bool = False,
) -> dict[str, MarketSnapshot]:
    """Return live market snapshots without using in-progress candles."""
    ordered_symbols = list(dict.fromkeys(str(s) for s in symbols if s))
    if not ordered_symbols:
        return {}
    provider = getattr(bot, "market_snapshot_provider", None)
    snapshots: dict[str, MarketSnapshot] = {}
    primary_exc: Exception | None = None
    is_hyperliquid = str(getattr(bot, "exchange", "") or "").lower() == "hyperliquid"
    if provider is not None:
        provider_options = {}
        if prefer_symbols and _accepts_kwarg(
            getattr(provider, "get_snapshots", None), "prefer_symbols"
        ):
            provider_options["prefer_symbols"] = True
        try:
            snapshots = await provider.get_snapshots(
                ordered_symbols, max_age_ms=max_age_ms, **provider_options
            )
        except MarketSnapshotUnavailable as exc:
            if bool(getattr(provider, "_closing", False)):
                raise
            primary_exc = exc
            if (
                not is_hyperliquid
                and not allow_managed_candle_fallback
                and not allow_completed_candle_fallback
            ):
                raise
            if is_hyperliquid:
                logging.debug(
                    "[market] hyperliquid primary ticker snapshot path failed | "
                    "context=%s symbols=%s error_type=%s action=try_all_mids",
                    context,
                    len(ordered_symbols),
                    bounded_exception_type(exc),
                )
            else:
                logging.debug(
                    "[market] primary ticker snapshot path failed | "
                    "context=%s symbols=%s error_type=%s action=try_bounded_fallback",
                    context,
                    len(ordered_symbols),
                    bounded_exception_type(exc),
                )
            snapshots = {}
            partial_from_provider = getattr(exc, "partial_snapshots", None)
            if isinstance(partial_from_provider, dict):
                now_partial = _utc_ms()
                for symbol in ordered_symbols:
                    snap = partial_from_provider.get(symbol)
                    if (
                        snap is not None
                        and snap.is_valid()
                        and snap.is_fresh(now_partial, max_age_ms)
                    ):
                        snapshots[symbol] = snap
            get_cached = getattr(provider, "get_cached", None)
            if callable(get_cached):
                now_cached = _utc_ms()
                for symbol in ordered_symbols:
                    if symbol in snapshots:
                        continue
                    cached = get_cached(symbol, now_ms=now_cached, max_age_ms=max_age_ms)
                    if cached is not None and cached.is_valid():
                        snapshots[symbol] = cached

    missing = [
        symbol
        for symbol in ordered_symbols
        if symbol not in snapshots or not snapshots[symbol].is_valid()
    ]
    hyperliquid_all_mids_attempted = False
    if missing and is_hyperliquid:
        if _market_snapshot_shutting_down(bot):
            raise MarketSnapshotUnavailable("market snapshot provider closing")
        if is_quote_probe_expired():
            raise MarketSnapshotUnavailable("market quote probe expired")
        hyperliquid_all_mids_attempted = True
        await _populate_hyperliquid_primary_fallback_quotes(
            bot, missing, snapshots, context=context
        )
        if _market_snapshot_shutting_down(bot):
            raise MarketSnapshotUnavailable("market snapshot provider closing")
        if is_quote_probe_expired():
            raise MarketSnapshotUnavailable("market quote probe expired")
        missing = [
            symbol
            for symbol in ordered_symbols
            if symbol not in snapshots or not snapshots[symbol].is_valid()
        ]

    degraded_fallbacks: dict[str, MarketSnapshot] = {}
    degraded_meta: dict[str, dict] = {}
    if missing and allow_managed_candle_fallback:
        if _market_snapshot_shutting_down(bot):
            raise MarketSnapshotUnavailable("market snapshot provider closing")
        managed = managed_market_symbols(bot)
        eligible_set = (
            managed & set(managed_candle_fallback_symbols)
            if managed_candle_fallback_symbols is not None
            else managed
        )
        fallback_targets = [symbol for symbol in missing if symbol in eligible_set]
        if fallback_targets:
            degraded_fallbacks, degraded_meta = _resolve_degraded_managed_quote_fallbacks(
                bot, fallback_targets, now_ms=_utc_ms()
            )
            snapshots.update(degraded_fallbacks)
            missing = [
                symbol
                for symbol in ordered_symbols
                if symbol not in snapshots or not snapshots[symbol].is_valid()
            ]

    if missing and allow_completed_candle_fallback:
        if is_quote_probe_expired():
            raise MarketSnapshotUnavailable("market quote probe expired")
        completed_prices = await bot.cm.get_last_prices(missing, max_age_ms=max_age_ms)
        now_ms = _utc_ms()
        for symbol in missing:
            raw = completed_prices.get(symbol)
            try:
                price = float(raw)
            except (TypeError, ValueError):
                continue
            snap = MarketSnapshot(
                symbol=symbol,
                bid=price,
                ask=price,
                last=price,
                fetched_ms=now_ms,
                source="completed_candle_fallback",
            )
            if snap.is_valid():
                snapshots[symbol] = snap

    missing = [
        symbol
        for symbol in ordered_symbols
        if symbol not in snapshots or not snapshots[symbol].is_valid()
    ]
    if missing:
        err = MarketSnapshotUnavailable(
            f"missing live market snapshots for {context}: {bot._log_symbols(missing, limit=12)}"
        )
        valid_partial = {
            symbol: snap
            for symbol, snap in snapshots.items()
            if snap is not None and snap.is_valid()
        }
        if valid_partial:
            err.partial_snapshots = valid_partial
            partial_degraded_meta = {
                symbol: degraded_meta[symbol]
                for symbol in valid_partial
                if symbol in degraded_meta
            }
            if partial_degraded_meta:
                err.partial_degraded_meta = partial_degraded_meta
            if primary_exc is not None:
                err.primary_error_type = bounded_exception_type(primary_exc)
        if hyperliquid_all_mids_attempted:
            err.hyperliquid_all_mids_attempted = True
        if primary_exc is not None:
            raise err from primary_exc
        raise err
    if degraded_fallbacks:
        _record_degraded_quote_fallback_usage(
            bot,
            degraded_fallbacks,
            degraded_meta,
            context=context,
            error_type=bounded_exception_type(primary_exc) if primary_exc is not None else None,
        )
    primary_symbols = [
        symbol
        for symbol in ordered_symbols
        if snapshots[symbol].source not in DEGRADED_QUOTE_SOURCES
        and snapshots[symbol].source != "completed_candle_fallback"
    ]
    if primary_symbols:
        _record_primary_quote_recovery(bot, primary_symbols, context=context)
    return {symbol: snapshots[symbol] for symbol in ordered_symbols}


async def get_orchestrator_market_snapshots(
    bot,
    symbols: list[str],
    *,
    refresh: bool = False,
    prefer_symbols: bool = False,
    defer_quote_telemetry: bool = False,
    telemetry_meta_out: dict | None = None,
) -> dict[str, MarketSnapshot]:
    """Acquire current bid/ask/last snapshots without publishing planner state."""
    fetch_ttl_ms = bot._live_market_snapshot_fetch_max_age_ms()
    provider = getattr(bot, "market_snapshot_provider", None)
    snapshots: dict[str, MarketSnapshot] = {}
    primary_exc: Exception | None = None
    is_hyperliquid = str(getattr(bot, "exchange", "") or "").lower() == "hyperliquid"
    if provider is not None:
        logging.debug(
            "[state] staged orchestrator requesting market snapshots | symbols=%s | fetch_ttl=%sms",
            len(symbols),
            fetch_ttl_ms,
        )
        provider_options = {}
        if refresh:
            provider_options["refresh"] = True
        if prefer_symbols and _accepts_kwarg(
            getattr(provider, "get_snapshots", None), "prefer_symbols"
        ):
            provider_options["prefer_symbols"] = True
        try:
            snapshots = await provider.get_snapshots(
                symbols, max_age_ms=fetch_ttl_ms, **provider_options
            )
        except MarketSnapshotUnavailable as exc:
            if bool(getattr(provider, "_closing", False)):
                raise
            primary_exc = exc
            if is_hyperliquid:
                logging.debug(
                    "[state] staged hyperliquid primary market snapshots failed | "
                    "symbols=%s error_type=%s action=try_explicit_fallback",
                    len(symbols),
                    bounded_exception_type(exc),
                )
            else:
                logging.debug(
                    "[state] staged primary market snapshots failed | "
                    "exchange=%s symbols=%s error_type=%s action=try_managed_fallback",
                    getattr(bot, "exchange", ""),
                    len(symbols),
                    bounded_exception_type(exc),
                )
            snapshots = {}
            partial_from_provider = getattr(exc, "partial_snapshots", None)
            if isinstance(partial_from_provider, dict):
                now_partial = _utc_ms()
                for symbol in symbols:
                    snap = partial_from_provider.get(symbol)
                    if (
                        snap is not None
                        and snap.is_valid()
                        and snap.is_fresh(now_partial, fetch_ttl_ms)
                    ):
                        snapshots[symbol] = snap
            if not refresh:
                get_cached = getattr(provider, "get_cached", None)
                if callable(get_cached):
                    now_cached = _utc_ms()
                    for symbol in symbols:
                        if symbol in snapshots:
                            continue
                        cached = get_cached(
                            symbol, now_ms=now_cached, max_age_ms=fetch_ttl_ms
                        )
                        if cached is not None and cached.is_valid():
                            snapshots[symbol] = cached
    invalid = [
        symbol
        for symbol in symbols
        if symbol not in snapshots or not snapshots[symbol].is_valid()
    ]
    degraded_fallbacks: dict[str, MarketSnapshot] = {}
    degraded_meta: dict[str, dict] = {}
    if invalid:
        suffix = " | attempting hyperliquid fallback" if is_hyperliquid else ""
        logging.debug(
            "[state] staged bulk market snapshots incomplete | symbols=%s | missing=%s%s",
            len(symbols),
            bot._log_symbols(invalid, limit=12),
            suffix,
        )
        if is_hyperliquid:
            if _market_snapshot_shutting_down(bot):
                raise MarketSnapshotUnavailable("market snapshot provider closing")
            if is_quote_probe_expired():
                raise MarketSnapshotUnavailable("market quote probe expired")
            try:
                hl_snapshots = await bot._get_live_market_snapshots(
                    invalid,
                    max_age_ms=fetch_ttl_ms,
                    context="orchestrator",
                    allow_completed_candle_fallback=False,
                )
                snapshots.update(hl_snapshots)
            except MarketSnapshotUnavailable as exc:
                primary_exc = exc
                if _market_snapshot_shutting_down(bot) or is_quote_probe_expired():
                    raise
                partial = getattr(exc, "partial_snapshots", None)
                if isinstance(partial, dict):
                    for sym, snap in partial.items():
                        if snap is not None and snap.is_valid() and sym not in snapshots:
                            snapshots[sym] = snap
                if not getattr(exc, "hyperliquid_all_mids_attempted", False):
                    remaining_hl = [
                        sym
                        for sym in invalid
                        if sym not in snapshots or not snapshots[sym].is_valid()
                    ]
                    if remaining_hl and not is_quote_probe_expired():
                        await _populate_hyperliquid_primary_fallback_quotes(
                            bot, remaining_hl, snapshots, context="orchestrator"
                        )
            if _market_snapshot_shutting_down(bot):
                raise MarketSnapshotUnavailable("market snapshot provider closing")
            if is_quote_probe_expired():
                raise MarketSnapshotUnavailable("market quote probe expired")
            invalid = [
                symbol
                for symbol in symbols
                if symbol not in snapshots or not snapshots[symbol].is_valid()
            ]
        if invalid:
            if _market_snapshot_shutting_down(bot):
                raise MarketSnapshotUnavailable("market snapshot provider closing")
            managed = managed_market_symbols(bot)
            managed_missing = [symbol for symbol in invalid if symbol in managed]
            if managed_missing:
                degraded_fallbacks, degraded_meta = _resolve_degraded_managed_quote_fallbacks(
                    bot, managed_missing, now_ms=_utc_ms()
                )
                snapshots.update(degraded_fallbacks)
                invalid = [
                    symbol
                    for symbol in symbols
                    if symbol not in snapshots or not snapshots[symbol].is_valid()
                ]
        if invalid:
            valid_partial = {
                symbol: snap
                for symbol, snap in snapshots.items()
                if snap is not None and snap.is_valid()
            }
            if is_hyperliquid and primary_exc is not None:
                err = MarketSnapshotUnavailable(
                    "staged market snapshots incomplete after hyperliquid fallback "
                    f"| missing={bot._log_symbols(invalid, limit=12)} "
                    f"| fallback_error={bounded_exception_type(primary_exc)}"
                )
                if valid_partial:
                    err.partial_snapshots = valid_partial
                    partial_degraded_meta = {
                        symbol: degraded_meta[symbol]
                        for symbol in valid_partial
                        if symbol in degraded_meta
                    }
                    if partial_degraded_meta:
                        err.partial_degraded_meta = partial_degraded_meta
                    err.primary_error_type = bounded_exception_type(primary_exc)
                raise err from primary_exc
            err = MarketSnapshotUnavailable(
                "staged market snapshots incomplete "
                f"| exchange={getattr(bot, 'exchange', '')} "
                f"| symbols={len(symbols)} "
                f"| missing={bot._log_symbols(invalid, limit=12)}"
            )
            if valid_partial:
                err.partial_snapshots = valid_partial
                partial_degraded_meta = {
                    symbol: degraded_meta[symbol]
                    for symbol in valid_partial
                    if symbol in degraded_meta
                }
                if partial_degraded_meta:
                    err.partial_degraded_meta = partial_degraded_meta
                if primary_exc is not None:
                    err.primary_error_type = bounded_exception_type(primary_exc)
            if primary_exc is not None:
                raise err from primary_exc
            raise err
    if defer_quote_telemetry:
        if isinstance(telemetry_meta_out, dict):
            telemetry_meta_out.setdefault("symbols", set()).update(snapshots)
            if degraded_fallbacks:
                err_types = telemetry_meta_out.setdefault("error_types", {})
                err_name = bounded_exception_type(primary_exc) if primary_exc is not None else None
                for sym in degraded_fallbacks:
                    err_types[sym] = err_name
    else:
        if degraded_fallbacks:
            _record_degraded_quote_fallback_usage(
                bot,
                degraded_fallbacks,
                degraded_meta,
                context="orchestrator",
                error_type=bounded_exception_type(primary_exc) if primary_exc is not None else None,
            )
        primary_symbols = [
            symbol
            for symbol in symbols
            if snapshots[symbol].source not in DEGRADED_QUOTE_SOURCES
        ]
        if primary_symbols:
            _record_primary_quote_recovery(bot, primary_symbols, context="orchestrator")
    sources = Counter(snap.source for snap in snapshots.values())
    logging.debug(
        "[state] staged market snapshots ready | symbols=%s | ok=%s | invalid=0 | sources=%s",
        len(symbols),
        len(symbols),
        ",".join(f"{k}:{v}" for k, v in sorted(sources.items())),
    )
    return snapshots


def live_market_snapshot_max_age_ms(bot) -> int:
    del bot
    return 10_000


def live_market_snapshot_fetch_max_age_ms(bot) -> int:
    """Use a stricter fetch TTL than the hard safety TTL to leave planning headroom."""
    max_age_ms = int(bot._live_market_snapshot_max_age_ms())
    return max(1_000, min(max_age_ms, int(max_age_ms * 0.5)))


def market_snapshot_signature(
    bot, symbols: Iterable[str], snapshots: dict[str, MarketSnapshot]
) -> tuple:
    del bot
    expected = tuple(sorted(dict.fromkeys(str(symbol) for symbol in symbols if symbol)))
    return tuple(
        sorted(
            (
                symbol,
                round(float(snapshots[symbol].bid), 12),
                round(float(snapshots[symbol].ask), 12),
                round(float(snapshots[symbol].last), 12),
                int(snapshots[symbol].fetched_ms),
                snapshots[symbol].source,
            )
            for symbol in expected
            if symbol in snapshots and snapshots[symbol].is_valid()
        )
    )


def record_market_snapshot_surface(
    bot, symbols: Iterable[str], snapshots: dict[str, MarketSnapshot]
) -> None:
    bot._ensure_freshness_ledger().stamp(
        "market_snapshot",
        bot._market_snapshot_signature(symbols, snapshots),
        now_ms=_utc_ms(),
    )


def market_snapshot_signature_invalid(bot, symbols: Iterable[str]) -> list[dict]:
    expected = tuple(sorted(dict.fromkeys(str(symbol) for symbol in symbols if symbol)))
    if not expected:
        return []
    ledger = bot._ensure_freshness_ledger()
    signature = ledger.surface_signature("market_snapshot")
    if not isinstance(signature, tuple):
        return [{"reason": "missing_signature", "symbols": list(expected)}]
    by_symbol = {}
    for item in signature:
        if not isinstance(item, (list, tuple)) or len(item) < 6:
            continue
        by_symbol[str(item[0])] = item
    now = _utc_ms()
    max_age_ms = bot._live_market_snapshot_max_age_ms()
    invalid = []
    for symbol in expected:
        item = by_symbol.get(symbol)
        if item is None:
            invalid.append({"symbol": symbol, "reason": "missing"})
            continue
        fetched_ms = int(item[4])
        source = item[5] if len(item) > 5 else None
        effective_max_age_ms = effective_snapshot_max_age_ms(source, max_age_ms)
        age_ms = int(now - fetched_ms)
        if fetched_ms <= 0 or age_ms < 0 or age_ms > effective_max_age_ms:
            invalid.append(
                {
                    "symbol": symbol,
                    "reason": "stale",
                    "age_ms": age_ms,
                    "max_age_ms": effective_max_age_ms,
                }
            )
    return invalid
