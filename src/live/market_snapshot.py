from __future__ import annotations

import asyncio
from contextvars import ContextVar, Token
import inspect
import logging
import math
import weakref
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Optional

from ccxt.base.errors import (
    DDoSProtection,
    InvalidNonce,
    NetworkError,
    NotSupported,
    OnMaintenance,
    RateLimitExceeded,
)

from live.diagnostic_safety import bounded_exception_type
from utils import utc_ms


SHARED_QUOTE_CLEANUP_SECONDS = 10.0
SHARED_QUOTE_CANCEL_GRACE_SECONDS = 1.0
DEGRADED_QUOTE_SOURCE_LIVE_WS = "live_ws_candle_fallback"
DEGRADED_QUOTE_SOURCE_RECENT_1M = "recent_1m_candle_fallback"
DEGRADED_QUOTE_SOURCES = frozenset(
    {
        DEGRADED_QUOTE_SOURCE_LIVE_WS,
        DEGRADED_QUOTE_SOURCE_RECENT_1M,
    }
)
# One completed 1m candle period (60s) plus the canonical 20s minute-rollover grace.
RECENT_1M_CANDLE_FALLBACK_MAX_AGE_MS = 80_000
_OWNER_DIRECTED_BACKOFF_ERRORS = (
    DDoSProtection,
    InvalidNonce,
    OnMaintenance,
    RateLimitExceeded,
)
_QUOTE_PROBE_GUARD: ContextVar[Optional[Callable[[], bool]]] = ContextVar(
    "market_snapshot_quote_probe_guard", default=None
)


def is_quote_probe_expired() -> bool:
    """Return True when the active quote probe has been retired or passed its deadline."""
    guard = _QUOTE_PROBE_GUARD.get()
    return bool(guard()) if callable(guard) else False


def bind_quote_probe_guard(
    guard: Optional[Callable[[], bool]],
) -> Token[Optional[Callable[[], bool]]]:
    """Bind a probe expiry/retirement predicate to the current async context."""
    return _QUOTE_PROBE_GUARD.set(guard)


def reset_quote_probe_guard(token: Token[Optional[Callable[[], bool]]]) -> None:
    """Restore the previous quote probe guard in the current async context."""
    _QUOTE_PROBE_GUARD.reset(token)


def _backoff_retry_after_seconds(exc: BaseException) -> float:
    retry_after = getattr(exc, "retry_after_seconds", 0.0)
    if (
        isinstance(retry_after, (int, float))
        and not isinstance(retry_after, bool)
        and math.isfinite(float(retry_after))
        and float(retry_after) > 0.0
    ):
        return float(retry_after)
    return 0.0


def is_owner_directed_backoff(exc: BaseException) -> bool:
    """Return True when an exception requires owner-level backoff or time-sync recovery."""
    if isinstance(exc, _OWNER_DIRECTED_BACKOFF_ERRORS):
        return True
    return _backoff_retry_after_seconds(exc) > 0.0


def effective_snapshot_max_age_ms(source: Optional[str], default_max_age_ms: int) -> int:
    """Return the authoritative freshness ceiling for a market snapshot source."""
    if source == DEGRADED_QUOTE_SOURCE_RECENT_1M:
        return RECENT_1M_CANDLE_FALLBACK_MAX_AGE_MS
    return int(default_max_age_ms)


class MarketSnapshotPayloadError(RuntimeError):
    """Provider-generated structural error with a safe actionable diagnostic."""


class MarketSnapshotUnavailable(RuntimeError):
    """Transient ticker fetch failure or incomplete current quotes."""


@dataclass(frozen=True)
class MarketSnapshot:
    symbol: str
    bid: float
    ask: float
    last: float
    fetched_ms: int
    source: str
    exchange_timestamp_ms: Optional[int] = None

    def is_valid(self) -> bool:
        return (
            math.isfinite(float(self.bid))
            and math.isfinite(float(self.ask))
            and math.isfinite(float(self.last))
            and float(self.bid) > 0.0
            and float(self.ask) >= float(self.bid)
            and float(self.last) > 0.0
        )

    def is_fresh(self, now_ms: int, max_age_ms: int) -> bool:
        limit_ms = effective_snapshot_max_age_ms(self.source, max_age_ms)
        return 0 < self.fetched_ms <= now_ms and now_ms - self.fetched_ms <= limit_ms


TickerFetcher = Callable[[], Awaitable[dict[str, Any]]]
SymbolTickerFetcher = Callable[[list[str]], Awaitable[dict[str, Any]]]
MarketTickerFetcher = Callable[..., Awaitable[dict[str, Any]]]
CacheSink = Callable[[str, float, int], None]


def combine_quote_failures(failures: list[BaseException]) -> BaseException:
    """Select the dominant typed backoff or combine concurrent quote failures."""
    if len(failures) == 1:
        return failures[0]
    backoffs = [exc for exc in failures if is_owner_directed_backoff(exc)]
    structural = [exc for exc in failures if not is_owner_directed_backoff(exc)]
    if backoffs and not structural:
        return max(
            backoffs,
            key=lambda exc: (
                _backoff_retry_after_seconds(exc),
                isinstance(exc, InvalidNonce),
            ),
        )
    return ExceptionGroup("concurrent quote request failures", failures)


class MarketSnapshotProvider:
    """Fetch and cache live bid/ask/last snapshots independently of candle state."""

    def __init__(
        self,
        *,
        exchange_name: str,
        fetch_tickers: Optional[TickerFetcher],
        fetch_tickers_for_symbols: Optional[SymbolTickerFetcher] = None,
        fetch_market_tickers_for_symbols: Optional[MarketTickerFetcher] = None,
        fetch_fallback_tickers_for_symbols: Optional[SymbolTickerFetcher] = None,
        supports_distinct_symbol_fallback: Optional[bool] = None,
        ticker_strategy: str = "bulk",
        cache_sink: Optional[CacheSink] = None,
        fallback_observer: Optional[Callable[[dict[str, Any]], None]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.exchange_name = str(exchange_name or "").lower()
        self._fetch_tickers = fetch_tickers
        self._fetch_tickers_for_symbols = fetch_tickers_for_symbols
        self._fetch_market_tickers_for_symbols = fetch_market_tickers_for_symbols
        self._fetch_fallback_tickers_for_symbols = fetch_fallback_tickers_for_symbols
        self._supports_distinct_symbol_fallback = supports_distinct_symbol_fallback
        self._ticker_strategy = str(ticker_strategy or "bulk").lower()
        if self._ticker_strategy not in {"bulk", "symbols"}:
            self._ticker_strategy = "bulk"
        self._cache_sink = cache_sink
        self._fallback_observer = fallback_observer
        self._log = logger or logging.getLogger("passivbot.market_snapshot")
        self._cache: dict[str, MarketSnapshot] = {}
        self._fetch_task: Optional[asyncio.Task] = None
        self._symbol_fetch_tasks: dict[tuple, asyncio.Task] = {}
        self._pending_failures: dict[asyncio.Task, Exception] = {}
        self._observed_tasks = weakref.WeakSet()
        self._active_readers: dict[asyncio.Task, int] = {}
        self._cancelling_tasks: set[asyncio.Task] = set()
        self._backoff_abort_gen: int = 0
        self._last_failed_bulk_task_id: Optional[int] = None
        self._reported_bulk_failure_task_id: Optional[int] = None
        self._closing = False
        self._shutdown_tasks: tuple[asyncio.Task, ...] = ()

    def get_cached(self, symbol: str, *, now_ms: int, max_age_ms: int) -> Optional[MarketSnapshot]:
        snap = self._cache.get(symbol)
        if snap is not None and snap.is_fresh(now_ms, max_age_ms) and snap.is_valid():
            return snap
        return None

    def get_cached_snapshots(
        self, symbols: Iterable[str], *, max_age_ms: int
    ) -> dict[str, MarketSnapshot] | None:
        """Return the complete cached quote cohort without starting a fetch."""
        self._ensure_open()
        ordered_symbols = list(dict.fromkeys(str(s) for s in symbols if s))
        if not ordered_symbols:
            return {}
        self.raise_pending_failure()

        now = int(utc_ms())
        snapshots = {}
        for symbol in ordered_symbols:
            snap = self.get_cached(symbol, now_ms=now, max_age_ms=max_age_ms)
            if snap is None:
                return None
            snapshots[symbol] = snap
        return snapshots

    async def get_snapshots(
        self,
        symbols: Iterable[str],
        *,
        max_age_ms: int = 10_000,
        refresh: bool = False,
        prefer_symbols: bool = False,
    ) -> dict[str, MarketSnapshot]:
        self._ensure_open()
        ordered_symbols = list(dict.fromkeys(str(s) for s in symbols if s))
        if not ordered_symbols:
            return {}

        # A previous reader timeout must not erase a connector/programming error,
        # including when this read could otherwise use the cache.
        self.raise_pending_failure()

        now = int(utc_ms())
        refresh_started_ms = now
        refresh_seq = self._next_flight_seq()
        out: dict[str, MarketSnapshot] = {}
        if not refresh:
            for symbol in ordered_symbols:
                snap = self.get_cached(symbol, now_ms=now, max_age_ms=max_age_ms)
                if snap is not None:
                    out[symbol] = snap

        missing = [s for s in ordered_symbols if s not in out]
        if not missing:
            return out
        if self._fetch_tickers is None and not self._has_symbol_fetcher():
            raise RuntimeError(
                f"[market] ticker snapshot fetch unavailable | exchange={self.exchange_name} "
                f"missing={len(missing)}"
            )

        flight_meta: dict[str, Any] = {}
        try:
            fetched, source = await self._fetch_tickers_for_missing(
                missing,
                max_age_ms=max_age_ms,
                refresh=refresh,
                prefer_symbols=prefer_symbols,
                flight_meta=flight_meta,
            )
        except Exception as exc:
            if is_owner_directed_backoff(exc) or getattr(
                exc, "_market_snapshot_retained_structural", False
            ):
                raise
            self._log.warning(
                "[market] ticker snapshot fetch failed | exchange=%s symbols=%s "
                "error_type=%s action=propagate",
                self.exchange_name,
                len(missing),
                bounded_exception_type(exc),
            )
            if isinstance(exc, MarketSnapshotPayloadError):
                raise
            if not isinstance(exc, (NetworkError, OSError, RuntimeError)):
                raise
            error_type = (MarketSnapshotUnavailable if isinstance(exc, (MarketSnapshotUnavailable, NetworkError, OSError))
                          else RuntimeError)
            err = error_type(
                f"[market] ticker snapshot fetch failed for {self.exchange_name}; "
                f"missing={len(missing)}"
            )
            if error_type is RuntimeError:
                try:
                    setattr(err, "_market_snapshot_retained_structural", True)
                except Exception:
                    pass
            if isinstance(err, MarketSnapshotUnavailable) and out:
                now_fail = int(utc_ms())
                fresh_partial = {
                    symbol: snap
                    for symbol, snap in out.items()
                    if snap is not None and snap.is_valid() and snap.is_fresh(now_fail, max_age_ms)
                }
                if fresh_partial:
                    err.partial_snapshots = fresh_partial
            raise err from exc

        self._ensure_open()
        fetched_ms = int(utc_ms())
        received = self._remember_tickers(fetched, fetched_ms, source)
        joined_pre_refresh = bool(
            refresh
            and flight_meta.get("task_seq") is not None
            and int(flight_meta["task_seq"]) < refresh_seq
        )
        refreshed_snapshots: dict[str, MarketSnapshot] = {
            symbol: snap
            for symbol, snap in received.items()
            if snap.is_valid()
            and (not joined_pre_refresh or int(snap.fetched_ms) >= refresh_started_ms)
        }
        for symbol in missing:
            if refresh:
                returned = refreshed_snapshots.get(symbol)
                if returned is None or not returned.is_fresh(fetched_ms, max_age_ms):
                    continue
                out[symbol] = returned
                continue
            snap = self.get_cached(symbol, now_ms=fetched_ms, max_age_ms=max_age_ms)
            if snap is None:
                continue
            out[symbol] = snap

        missing_after = [symbol for symbol in missing if symbol not in out]
        if (
            missing_after
            and source != "fetch_tickers_symbols"
            and self._has_symbol_fetcher()
            and not is_quote_probe_expired()
        ):
            retry_meta: dict[str, Any] = {}
            try:
                symbol_fetched = await self._fetch_tickers_for_symbols_shared(
                    missing_after, max_age_ms=max_age_ms, flight_meta=retry_meta
                )
            except Exception as exc:
                if is_owner_directed_backoff(exc) or getattr(
                    exc, "_market_snapshot_retained_structural", False
                ):
                    raise
                self._log.warning(
                    "[market] ticker missing-symbol retry failed | exchange=%s symbols=%s "
                    "error_type=%s action=propagate",
                    self.exchange_name,
                    len(missing_after),
                    bounded_exception_type(exc),
                )
                if isinstance(exc, MarketSnapshotPayloadError):
                    raise
                if not isinstance(exc, (NetworkError, OSError, RuntimeError)):
                    raise
                error_type = (MarketSnapshotUnavailable if isinstance(exc, (MarketSnapshotUnavailable, NetworkError, OSError))
                              else RuntimeError)
                err = error_type(
                    f"[market] ticker missing-symbol retry failed for {self.exchange_name}; "
                    f"missing={len(missing_after)}"
                )
                if error_type is RuntimeError:
                    try:
                        setattr(err, "_market_snapshot_retained_structural", True)
                    except Exception:
                        pass
                if isinstance(err, MarketSnapshotUnavailable) and (refreshed_snapshots if refresh else out):
                    now_fail = int(utc_ms())
                    partial_pool = refreshed_snapshots if refresh else out
                    fresh_partial = {
                        symbol: snap
                        for symbol, snap in partial_pool.items()
                        if snap is not None
                        and snap.is_valid()
                        and snap.is_fresh(now_fail, max_age_ms)
                    }
                    if fresh_partial:
                        err.partial_snapshots = fresh_partial
                raise err from exc
            self._ensure_open()
            retry_ms = int(utc_ms())
            requested = set(missing_after)
            retry_received = self._remember_tickers(
                {symbol: ticker for symbol, ticker in symbol_fetched.items() if str(symbol) in requested},
                retry_ms,
                "fetch_tickers_symbols",
            )
            retry_joined_pre_refresh = bool(
                refresh
                and retry_meta.get("task_seq") is not None
                and int(retry_meta["task_seq"]) < refresh_seq
            )
            for symbol, snap in retry_received.items():
                if snap.is_valid() and (
                    not retry_joined_pre_refresh or int(snap.fetched_ms) >= refresh_started_ms
                ):
                    refreshed_snapshots[symbol] = snap
            for symbol in missing_after:
                if refresh:
                    returned = refreshed_snapshots.get(symbol)
                    if returned is None or not returned.is_fresh(retry_ms, max_age_ms):
                        continue
                    out[symbol] = returned
                    continue
                snap = self.get_cached(symbol, now_ms=retry_ms, max_age_ms=max_age_ms)
                if snap is None:
                    continue
                out[symbol] = snap
            retry_misses = [symbol for symbol in missing_after if symbol not in out]
            self._log.debug(
                "[market] ticker missing-symbol retry complete | exchange=%s requested=%s hits=%s misses=%s cached=%s source=fetch_tickers_symbols",
                self.exchange_name,
                len(missing_after),
                max(0, len(missing_after) - len(retry_misses)),
                len(retry_misses),
                len(retry_received),
            )

        self._log.debug(
            "[market] ticker snapshots ready | exchange=%s requested=%s hits=%s misses=%s cached=%s source=%s",
            self.exchange_name,
            len(ordered_symbols),
            sum(1 for symbol in missing if symbol in out),
            sum(1 for symbol in missing if symbol not in out),
            len(received),
            source,
        )
        # A hit selected before the fetch may expire while other symbols are in flight.
        now = int(utc_ms())
        missing_after = [
            symbol for symbol in ordered_symbols
            if symbol not in out or not out[symbol].is_fresh(now, max_age_ms)
        ]
        if missing_after:
            err = MarketSnapshotUnavailable(
                f"[market] ticker snapshots incomplete | exchange={self.exchange_name} "
                f"missing={len(missing_after)} symbols={','.join(missing_after[:12])}"
            )
            partial_pool = refreshed_snapshots if refresh else out
            fresh_partial = {
                symbol: snap
                for symbol, snap in partial_pool.items()
                if snap is not None
                and snap.is_valid()
                and snap.is_fresh(now, max_age_ms)
            }
            if fresh_partial:
                err.partial_snapshots = fresh_partial
            raise err
        self._ensure_open()
        return out

    def _next_flight_seq(self) -> int:
        seq = int(self.__dict__.get("_flight_seq", 0)) + 1
        self.__dict__["_flight_seq"] = seq
        return seq

    def _has_symbol_fetcher(self) -> bool:
        return (
            self._fetch_market_tickers_for_symbols is not None
            or self._fetch_tickers_for_symbols is not None
        )

    def _has_distinct_symbol_fallback(self) -> bool:
        if self._fetch_fallback_tickers_for_symbols is not None:
            return True
        if self._fetch_market_tickers_for_symbols is not None:
            return True
        if self._supports_distinct_symbol_fallback is not None:
            return bool(self._supports_distinct_symbol_fallback) and self._has_symbol_fetcher()
        return self._fetch_tickers_for_symbols is not None

    def _emit_bulk_fallback_diagnostic(self, *, symbol_count: int, exc: BaseException) -> None:
        flight_id = self._last_failed_bulk_task_id
        if flight_id is not None and flight_id == self._reported_bulk_failure_task_id:
            return
        self._reported_bulk_failure_task_id = flight_id
        err_type = bounded_exception_type(exc)
        observer = self._fallback_observer
        if callable(observer):
            try:
                observer(
                    {
                        "exchange": self.exchange_name,
                        "symbols": int(symbol_count),
                        "error_type": err_type,
                        "action": "fallback_symbols",
                    }
                )
                return
            except Exception:
                pass
        self._log.warning(
            "[market] bulk ticker snapshot fetch failed; falling back to per-symbol tickers | "
            "exchange=%s symbols=%s error_type=%s action=fallback_symbols",
            self.exchange_name,
            symbol_count,
            err_type,
        )

    async def _fetch_fallback_validated(self, fetcher, *args, **kwargs) -> dict[str, Any]:
        """Translate NotSupported inside the shared fallback task before failure retention."""
        try:
            return await self._fetch_validated(fetcher, *args, **kwargs)
        except NotSupported as exc:
            err = MarketSnapshotUnavailable(
                f"[market] per-symbol ticker fallback unsupported | exchange={self.exchange_name}"
            )
            err.unsupported_fallback = True
            raise err from exc

    async def _fetch_fallback_tickers_for_symbols_shared(
        self,
        symbols: list[str],
        *,
        max_age_ms: int,
        flight_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        self.raise_pending_failure()
        requested = tuple(dict.fromkeys(str(symbol) for symbol in symbols if symbol))
        if self._fetch_fallback_tickers_for_symbols is not None:
            fetcher = self._fetch_fallback_tickers_for_symbols
            accepts_max_age = False
            accepts_retired_cb = False
            try:
                sig = inspect.signature(fetcher)
                params = sig.parameters.values()
                has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
                accepts_max_age = has_var_kw or any(p.name == "max_age_ms" for p in params)
                accepts_retired_cb = has_var_kw or any(p.name == "on_retired_task" for p in params)
            except (TypeError, ValueError):
                accepts_max_age = False
                accepts_retired_cb = False
            options: dict[str, Any] = {}
            if accepts_max_age:
                options["max_age_ms"] = max_age_ms
            if accepts_retired_cb:
                options["on_retired_task"] = self._register_retired_connector_task
            key: tuple[Any, ...] = (
                ("fallback", requested, max_age_ms) if accepts_max_age else ("fallback", requested)
            )
        else:
            fetcher = self._fetch_market_tickers_for_symbols or self._fetch_tickers_for_symbols
            if fetcher is None:
                return {}
            options = (
                {"max_age_ms": max_age_ms}
                if self._fetch_market_tickers_for_symbols is not None
                else {}
            )
            key = (
                ("fallback_symbols", requested, max_age_ms)
                if options
                else ("fallback_symbols", requested)
            )
        task = self._symbol_fetch_tasks.get(key)
        task_seqs = self.__dict__.setdefault("_task_seqs", {})
        if task is None or task.done() or task.cancelling():
            if is_quote_probe_expired():
                raise MarketSnapshotUnavailable("market quote probe expired")
            task = asyncio.create_task(
                self._fetch_fallback_validated(fetcher, list(requested), **options)
            )
            self._symbol_fetch_tasks[key] = task
            task_seqs[task] = self._next_flight_seq()

            def finished(done):
                if self._symbol_fetch_tasks.get(key) is done:
                    self._symbol_fetch_tasks.pop(key, None)
                task_seqs.pop(done, None)
                self._record_completed_failure(done)

            task.add_done_callback(finished)
        if flight_meta is not None:
            flight_meta["task_seq"] = task_seqs.get(task)
        return await self._await_shared(task)

    async def _fetch_tickers_for_missing(
        self,
        missing: list[str],
        *,
        max_age_ms: int,
        refresh: bool,
        prefer_symbols: bool = False,
        flight_meta: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], str]:
        targeted_refresh = refresh and self._fetch_market_tickers_for_symbols is not None
        if (self._ticker_strategy == "symbols" or targeted_refresh) and self._has_symbol_fetcher():
            fetched = await self._fetch_tickers_for_symbols_shared(
                missing, max_age_ms=max_age_ms, flight_meta=flight_meta
            )
            return fetched, "fetch_tickers_symbols"
        if prefer_symbols and self._has_distinct_symbol_fallback():
            try:
                fetched = await self._fetch_fallback_tickers_for_symbols_shared(
                    missing, max_age_ms=max_age_ms, flight_meta=flight_meta
                )
                self._ensure_open()
                return fetched, "fetch_tickers_symbols"
            except NotSupported as exc:
                self._log.debug(
                    "[market] per-symbol ticker probe unsupported; returning unavailable | "
                    "exchange=%s symbols=%s action=propagate_unavailable",
                    self.exchange_name,
                    len(missing),
                )
                raise MarketSnapshotUnavailable(
                    f"[market] per-symbol ticker fallback unsupported | exchange={self.exchange_name}"
                ) from exc
        if self._fetch_tickers is not None:
            try:
                fetched = await self._fetch_tickers_shared(flight_meta=flight_meta)
                self._ensure_open()
                return fetched, "fetch_tickers"
            except (MarketSnapshotUnavailable, NetworkError, OSError) as exc:
                if (
                    self._closing
                    or is_owner_directed_backoff(exc)
                    or is_quote_probe_expired()
                    or not self._has_distinct_symbol_fallback()
                ):
                    raise
                self._emit_bulk_fallback_diagnostic(symbol_count=len(missing), exc=exc)
                try:
                    fetched = await self._fetch_fallback_tickers_for_symbols_shared(
                        missing, max_age_ms=max_age_ms, flight_meta=flight_meta
                    )
                    self._ensure_open()
                    return fetched, "fetch_tickers_symbols"
                except MarketSnapshotUnavailable as fb_exc:
                    if getattr(fb_exc, "unsupported_fallback", False):
                        self._log.debug(
                            "[market] per-symbol ticker fallback unsupported; propagating bulk failure | "
                            "exchange=%s symbols=%s action=propagate_bulk_failure",
                            self.exchange_name,
                            len(missing),
                        )
                        raise exc from fb_exc
                    raise
                except NotSupported:
                    self._log.debug(
                        "[market] per-symbol ticker fallback unsupported; propagating bulk failure | "
                        "exchange=%s symbols=%s action=propagate_bulk_failure",
                        self.exchange_name,
                        len(missing),
                    )
                    raise exc
        fetched = await self._fetch_tickers_for_symbols_shared(
            missing, max_age_ms=max_age_ms, flight_meta=flight_meta
        )
        self._ensure_open()
        return fetched, "fetch_tickers_symbols"

    async def _fetch_validated(self, fetcher, *args, **kwargs) -> dict[str, Any]:
        # Result-shape validation belongs to the shared owner too: readers may
        # all time out before a connector returns a malformed result. Clear any
        # caller-scoped probe guard because shared flights can serve multiple
        # readers with independent deadlines.
        token = _QUOTE_PROBE_GUARD.set(None)
        try:
            fetched = await fetcher(*args, **kwargs)
        finally:
            _QUOTE_PROBE_GUARD.reset(token)
        if not isinstance(fetched, dict):
            raise MarketSnapshotPayloadError(
                f"[market] ticker snapshot fetch returned non-dict for {self.exchange_name}: "
                f"{type(fetched).__name__}"
            )
        return fetched

    async def _fetch_tickers_shared(
        self, *, flight_meta: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self._ensure_open()
        self.raise_pending_failure()
        if self._fetch_tickers is None:
            return {}
        task = self._fetch_task
        task_seqs = self.__dict__.setdefault("_task_seqs", {})
        if task is None or task.done() or task.cancelling():
            if is_quote_probe_expired():
                raise MarketSnapshotUnavailable("market quote probe expired")
            task = asyncio.create_task(self._fetch_validated(self._fetch_tickers))
            self._fetch_task = task
            task_seqs[task] = self._next_flight_seq()
            def finished(done):
                if self._fetch_task is done:
                    self._fetch_task = None
                task_seqs.pop(done, None)
                self._record_completed_failure(done)
            task.add_done_callback(finished)
        if flight_meta is not None:
            flight_meta["task_seq"] = task_seqs.get(task)
        # A protection reader's deadline belongs to that reader, not to another
        # planning reader sharing the same underlying exchange request.
        try:
            return await self._await_shared(task)
        except Exception:
            self._last_failed_bulk_task_id = id(task)
            raise

    async def _fetch_tickers_for_symbols_shared(
        self,
        symbols: list[str],
        *,
        max_age_ms: int,
        flight_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        self.raise_pending_failure()
        fetcher = self._fetch_market_tickers_for_symbols or self._fetch_tickers_for_symbols
        if fetcher is None:
            return {}
        requested = tuple(dict.fromkeys(str(symbol) for symbol in symbols if symbol))
        options = {}
        key = (requested,)
        if self._fetch_market_tickers_for_symbols is not None:
            options = dict(max_age_ms=max_age_ms)
            key = (requested, max_age_ms)
        task = self._symbol_fetch_tasks.get(key)
        task_seqs = self.__dict__.setdefault("_task_seqs", {})
        if task is None or task.done() or task.cancelling():
            if is_quote_probe_expired():
                raise MarketSnapshotUnavailable("market quote probe expired")
            task = asyncio.create_task(self._fetch_validated(fetcher, list(requested), **options))
            self._symbol_fetch_tasks[key] = task
            task_seqs[task] = self._next_flight_seq()
            def finished(done):
                if self._symbol_fetch_tasks.get(key) is done:
                    self._symbol_fetch_tasks.pop(key, None)
                task_seqs.pop(done, None)
                self._record_completed_failure(done)
            task.add_done_callback(finished)
        if flight_meta is not None:
            flight_meta["task_seq"] = task_seqs.get(task)
        return await self._await_shared(task)

    def _record_completed_failure(self, task: asyncio.Task) -> None:
        if task in self._observed_tasks or not task.done():
            return
        self._observed_tasks.add(task)
        if task.cancelled():
            return
        failure = task.exception()
        if failure is None:
            return
        if is_owner_directed_backoff(failure):
            self._backoff_abort_gen += 1
            self._cancel_unwatched_symbol_tasks()
            if self._closing:
                self._log.error(
                    "[market] quote request failed during shutdown | error_type=%s action=report_cleanup_failure",
                    bounded_exception_type(failure),
                )
            self._pending_failures[task] = failure
            return
        if not isinstance(
            failure, (NetworkError, OSError, MarketSnapshotUnavailable)
        ):
            if self._closing:
                # Also visible if bounded teardown has already abandoned this task.
                self._log.error(
                    "[market] quote request failed during shutdown | error_type=%s action=report_cleanup_failure",
                    bounded_exception_type(failure),
                )
            self._pending_failures[task] = failure

    def _register_retired_connector_task(self, task: asyncio.Task) -> None:
        """Retain ownership of a retired connector child task so late backoff/structural errors reach the owner."""
        if task.done():
            self._record_completed_failure(task)
            return
        self._cancelling_tasks.add(task)

        def _done(done_task: asyncio.Task) -> None:
            self._cancelling_tasks.discard(done_task)
            self._record_completed_failure(done_task)

        task.add_done_callback(_done)

    def _retire_cancelled_symbol_task(self, task: asyncio.Task) -> None:
        """Remove a cancelling symbol task from reader coalescing while keeping ownership."""
        for key, existing in list(self._symbol_fetch_tasks.items()):
            if existing is task:
                self._symbol_fetch_tasks.pop(key, None)
        if not task.done():
            self._cancelling_tasks.add(task)
            task.add_done_callback(self._cancelling_tasks.discard)
            if not task.cancelling():
                task.cancel()

    def _cancel_unwatched_symbol_tasks(self) -> None:
        """Cancel provider-owned symbol tasks that have no active readers remaining."""
        for task in list(self._symbol_fetch_tasks.values()):
            if not task.done() and self._active_readers.get(task, 0) <= 0:
                self._retire_cancelled_symbol_task(task)

    async def _await_shared(self, task: asyncio.Task) -> dict[str, Any]:
        enter_backoff_gen = self._backoff_abort_gen
        self._active_readers[task] = self._active_readers.get(task, 0) + 1
        try:
            # wait() isolates reader cancellation without shield() logging an
            # abandoned connector exception (including its private text) on Python 3.14.
            await asyncio.wait({task})
            self._record_completed_failure(task)
            return task.result()
        except Exception as exc:
            if not self._closing:
                self._pending_failures.pop(task, None)  # delivered to this active reader
            if is_owner_directed_backoff(exc):
                self._cancel_unwatched_symbol_tasks()
            raise
        finally:
            remaining = self._active_readers[task] - 1
            if remaining:
                self._active_readers[task] = remaining
            else:
                self._active_readers.pop(task)
                if (
                    self._backoff_abort_gen > enter_backoff_gen
                    and not task.done()
                    and task in self._symbol_fetch_tasks.values()
                ):
                    self._retire_cancelled_symbol_task(task)

    def raise_pending_failure(self) -> None:
        """Observe completed outcomes before callbacks, then deliver each failure once."""
        for task in (
            self._fetch_task,
            *self._symbol_fetch_tasks.values(),
            *self._cancelling_tasks,
            *self._shutdown_tasks,
        ):
            if task is not None:
                self._record_completed_failure(task)
        # Active waiters own their request's result. Only abandoned outcomes
        # belong to unrelated reads; teardown must report all retained failures.
        eligible = [task for task in self._pending_failures
                    if self._closing or not self._active_readers.get(task)]
        if eligible:
            failures = [self._pending_failures.pop(task) for task in eligible]
            if len(failures) == 1:
                if not is_owner_directed_backoff(failures[0]):
                    try:
                        setattr(failures[0], "_market_snapshot_retained_structural", True)
                    except Exception:
                        pass
                raise failures[0]
            backoffs = [exc for exc in failures if is_owner_directed_backoff(exc)]
            structural = [exc for exc in failures if not is_owner_directed_backoff(exc)]
            if backoffs and not structural:
                # Preserve typed owner-directed backoff classification and the longest
                # retry delay rather than wrapping concurrent backoffs in ExceptionGroup.
                dominant = max(
                    backoffs,
                    key=lambda exc: (
                        _backoff_retry_after_seconds(exc),
                        isinstance(exc, InvalidNonce),
                    ),
                )
                raise dominant
            # A reader or lifecycle boundary receives every concurrent outcome.
            # Keep diagnostics bounded and free of connector exception text.
            error_types = sorted({bounded_exception_type(exc) for exc in failures})
            self._log.error(
                "[market] concurrent quote requests failed | failure_count=%d error_types=%s action=propagate",
                len(failures), ",".join(error_types[:12]),
            )
            raise ExceptionGroup("concurrent quote request failures", failures)

    def _ensure_open(self) -> None:
        if self._closing:
            raise MarketSnapshotUnavailable("[market] quote provider is shutting down")

    def begin_shutdown(self) -> None:
        """Atomically reject new requests before cancelling the existing owned I/O."""
        if not self._closing:
            # Retain even already-done tasks whose completion callbacks have not run yet.
            self._shutdown_tasks = tuple(
                dict.fromkeys(
                    task
                    for task in (
                        self._fetch_task,
                        *self._symbol_fetch_tasks.values(),
                        *self._cancelling_tasks,
                    )
                    if task is not None
                )
            )
            self._closing = True
        self.cancel_pending()

    def pending_tasks(self) -> tuple[asyncio.Task, ...]:
        """Expose owned I/O so lifecycle cleanup can wait before closing clients."""
        return tuple(
            dict.fromkeys(
                task
                for task in (
                    self._fetch_task,
                    *self._symbol_fetch_tasks.values(),
                    *self._cancelling_tasks,
                )
                if task is not None and not task.done()
            )
        )

    def cancel_pending(self) -> None:
        """Owner shutdown, unlike an individual read timeout, cancels shared I/O."""
        for task in self.pending_tasks():
            if not task.cancelling():
                task.cancel()

    async def wait_pending(self, *, timeout_seconds: float = SHARED_QUOTE_CLEANUP_SECONDS) -> None:
        """Bounded cleanup for direct client-close paths after cancellation."""
        tasks = self._shutdown_tasks if self._closing else self.pending_tasks()
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=max(0.0, timeout_seconds))
            if pending:
                self._log.warning("[market] shared quote cleanup timed out | task_count=%d action=cancel_remaining", len(pending))
                for task in pending:
                    task.cancel()
                _, pending = await asyncio.wait(pending, timeout=SHARED_QUOTE_CANCEL_GRACE_SECONDS)
                if pending:
                    self._log.warning("[market] shared quote cancellation grace expired | task_count=%d action=abandon_pending", len(pending))
        try:
            self.raise_pending_failure()
        finally:
            if self._closing:
                self._shutdown_tasks = tuple(task for task in tasks if not task.done())
        # Callbacks report any fatal outcome arriving after bounded abandonment.

    @staticmethod
    def _coerce_positive(value: Any) -> Optional[float]:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(out) or out <= 0.0:
            return None
        return out

    def _remember_tickers(self, tickers, now_ms: int, source: str) -> dict[str, MarketSnapshot]:
        received = {}
        for raw_symbol, ticker in tickers.items():
            symbol = str(raw_symbol)
            snap = self._snapshot_from_ticker(symbol, ticker, fetched_ms=now_ms, source=source)
            if snap is None:
                continue
            received[symbol] = snap
            previous = self._cache.get(symbol)
            if previous is not None and snap.fetched_ms < previous.fetched_ms <= now_ms:
                continue
            self._cache[symbol] = snap
            if self._cache_sink is not None:
                try:
                    self._cache_sink(symbol, float(snap.last), snap.fetched_ms)
                except Exception as exc:
                    self._log.debug(
                        "[market] snapshot cache sink failed | symbol=%s "
                        "error_type=%s action=preserve_snapshot",
                        symbol,
                        bounded_exception_type(exc),
                    )
        return received

    def _snapshot_from_ticker(
        self, symbol: str, ticker: Any, *, fetched_ms: int, source: str = "fetch_tickers"
    ) -> Optional[MarketSnapshot]:
        if not isinstance(ticker, dict):
            return None
        # Cached and compound connector reads supply the original local receipt.
        # A venue timestamp describes the payload and cannot certify local age.
        received_ms = ticker.get("snapshot_received_ms", fetched_ms)
        if type(received_ms) is not int or not 0 < received_ms <= fetched_ms:
            return None
        last = self._coerce_positive(ticker.get("last"))
        if last is None:
            last = self._coerce_positive(ticker.get("close"))
        bid = self._coerce_positive(ticker.get("bid"))
        ask = self._coerce_positive(ticker.get("ask"))
        if last is None or bid is None or ask is None:
            return None
        ticker_source = ticker.get("source")
        if isinstance(ticker_source, str) and ticker_source.strip():
            source = ticker_source.strip()
        exchange_ts = None
        try:
            raw_ts = ticker.get("timestamp")
            if raw_ts is not None:
                exchange_ts = int(raw_ts)
        except Exception:
            exchange_ts = None
        snap = MarketSnapshot(
            symbol=symbol,
            bid=float(bid),
            ask=float(ask),
            last=float(last),
            fetched_ms=received_ms,
            source=str(source),
            exchange_timestamp_ms=exchange_ts,
        )
        return snap if snap.is_valid() else None
