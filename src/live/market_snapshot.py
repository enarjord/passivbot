from __future__ import annotations

import asyncio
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
_OWNER_DIRECTED_BACKOFF_ERRORS = (
    DDoSProtection,
    InvalidNonce,
    OnMaintenance,
    RateLimitExceeded,
)


def is_owner_directed_backoff(exc: BaseException) -> bool:
    """Return True for exchange-directed backoff errors that must propagate directly to the owner."""
    if isinstance(exc, _OWNER_DIRECTED_BACKOFF_ERRORS):
        return True
    retry_after = getattr(exc, "retry_after_seconds", None)
    return (
        isinstance(retry_after, (int, float))
        and not isinstance(retry_after, bool)
        and math.isfinite(float(retry_after))
        and float(retry_after) > 0.0
    )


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
        return 0 < self.fetched_ms <= now_ms and now_ms - self.fetched_ms <= max_age_ms


TickerFetcher = Callable[[], Awaitable[dict[str, Any]]]
SymbolTickerFetcher = Callable[[list[str]], Awaitable[dict[str, Any]]]
MarketTickerFetcher = Callable[..., Awaitable[dict[str, Any]]]
CacheSink = Callable[[str, float, int], None]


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
        self._fallback_tasks = weakref.WeakSet()
        self._fallback_lock = asyncio.Lock()
        self._next_wave_id: int = 0
        self._primary_task_wave_ids: dict[asyncio.Task, int] = {}
        self._wave_readers: dict[int, int] = {}
        self._wave_backoffs: dict[int, BaseException] = {}
        self._wave_requests: dict[int, int] = {}
        self._fallback_task_readers: dict[asyncio.Task, int] = {}
        self._fallback_task_waves: dict[asyncio.Task, set[int]] = {}
        self._fallback_reported_symbols: dict[asyncio.Task, set[str]] = {}
        self._fallback_counted_tasks: set[asyncio.Task] = set()
        self._fallback_consecutive_count: int = 0
        self._fallback_active_symbols: set[str] = set()
        self._active_readers: dict[asyncio.Task, int] = {}
        self._closing = False
        self._shutdown_tasks: tuple[asyncio.Task, ...] = ()

    def set_fallback_observer(
        self, observer: Optional[Callable[[dict[str, Any]], None]]
    ) -> None:
        self._fallback_observer = observer

    def _emit_fallback_event(self, payload: dict[str, Any]) -> None:
        observer = self._fallback_observer
        if callable(observer):
            try:
                observer(dict(payload))
                return
            except Exception as exc:
                self._log.debug(
                    "[market] fallback observer failed | error_type=%s action=log_direct",
                    bounded_exception_type(exc),
                )
        status = str(payload.get("status") or "degraded")
        level_fn = self._log.info if status == "recovered" else self._log.warning
        level_fn(
            "[market] snapshot fallback %s | exchange=%s reason=%s primary=%s "
            "requested=%s recovered=%s consecutive=%s error_type=%s",
            status,
            payload.get("exchange", self.exchange_name),
            payload.get("reason_code", ""),
            payload.get("primary_source", ""),
            payload.get("requested_count", 0),
            payload.get("recovered_count", 0),
            payload.get("consecutive_count", 0),
            payload.get("error_type", "none"),
        )

    def _usable_requested_tickers(
        self,
        fetched: dict[str, Any],
        symbols: Iterable[str],
        *,
        now_ms: int,
        max_age_ms: int,
        source: str,
    ) -> set[str]:
        usable: set[str] = set()
        for symbol in symbols:
            if symbol not in fetched:
                continue
            snap = self._snapshot_from_ticker(
                symbol, fetched[symbol], fetched_ms=now_ms, source=source
            )
            if snap is not None and snap.is_fresh(now_ms, max_age_ms):
                usable.add(symbol)
        return usable

    def _record_fallback_used(
        self,
        *,
        primary_source: str,
        requested_count: int,
        recovered_symbols: Iterable[str],
        max_age_ms: int,
        error_type: str,
    ) -> None:
        recovered_set = set(recovered_symbols)
        if not recovered_set:
            return
        self._fallback_active_symbols.update(recovered_set)
        self._fallback_consecutive_count += 1
        self._emit_fallback_event(
            {
                "status": "degraded",
                "reason_code": "market_snapshot_fallback_used",
                "exchange": self.exchange_name,
                "primary_source": primary_source,
                "fallback_source": "fetch_fallback_tickers_symbols",
                "requested_count": int(requested_count),
                "recovered_count": len(recovered_set),
                "consecutive_count": self._fallback_consecutive_count,
                "max_age_ms": int(max_age_ms),
                "error_type": error_type,
            }
        )

    def _record_primary_recovery(
        self, primary_source: str, usable_symbols: Iterable[str]
    ) -> None:
        if not self._fallback_active_symbols:
            return
        self._fallback_active_symbols.difference_update(usable_symbols)
        if not self._fallback_active_symbols and self._fallback_consecutive_count > 0:
            prior = self._fallback_consecutive_count
            self._fallback_consecutive_count = 0
            self._emit_fallback_event(
                {
                    "status": "recovered",
                    "reason_code": "market_snapshot_fallback_recovered",
                    "exchange": self.exchange_name,
                    "primary_source": primary_source,
                    "fallback_source": "fetch_fallback_tickers_symbols",
                    "requested_count": 0,
                    "recovered_count": 0,
                    "consecutive_count": prior,
                    "error_type": "none",
                }
            )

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
        self, symbols: Iterable[str], *, max_age_ms: int = 10_000, refresh: bool = False
    ) -> dict[str, MarketSnapshot]:
        self._ensure_open()
        ordered_symbols = list(dict.fromkeys(str(s) for s in symbols if s))
        if not ordered_symbols:
            return {}

        # A previous reader timeout must not erase a connector/programming error,
        # including when this read could otherwise use the cache.
        self.raise_pending_failure()

        now = int(utc_ms())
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

        try:
            fetched, source = await self._fetch_tickers_for_missing(
                missing, max_age_ms=max_age_ms, refresh=refresh
            )
        except Exception as exc:
            if is_owner_directed_backoff(exc):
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
            raise error_type(
                f"[market] ticker snapshot fetch failed for {self.exchange_name}; "
                f"missing={len(missing)}"
            ) from exc

        fetched_ms = int(utc_ms())
        received = self._remember_tickers(fetched, fetched_ms, source)
        require_returned_quote = refresh and self._fetch_market_tickers_for_symbols is not None

        for symbol in missing:
            if require_returned_quote:
                returned = received.get(symbol)
                if returned is None or not returned.is_fresh(fetched_ms, max_age_ms):
                    continue
            snap = self.get_cached(symbol, now_ms=fetched_ms, max_age_ms=max_age_ms)
            if snap is None:
                continue
            out[symbol] = snap

        missing_after = [symbol for symbol in missing if symbol not in out]
        if (
            missing_after
            and source not in {"fetch_tickers_symbols", "fetch_fallback_tickers_symbols"}
            and self._has_symbol_fetcher()
        ):
            try:
                symbol_fetched, retry_source = await self._fetch_symbol_batch_with_fallback(
                    missing_after, max_age_ms=max_age_ms
                )
            except Exception as exc:
                if is_owner_directed_backoff(exc):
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
                raise error_type(
                    f"[market] ticker missing-symbol retry failed for {self.exchange_name}; "
                    f"missing={len(missing_after)}"
                ) from exc
            retry_ms = int(utc_ms())
            requested = set(missing_after)
            retry_received = self._remember_tickers(
                {symbol: ticker for symbol, ticker in symbol_fetched.items() if str(symbol) in requested},
                retry_ms,
                retry_source,
            )
            for symbol in missing_after:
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
            raise MarketSnapshotUnavailable(
                f"[market] ticker snapshots incomplete | exchange={self.exchange_name} "
                f"missing={len(missing_after)} symbols={','.join(missing_after[:12])}"
            )
        return out

    def _has_symbol_fetcher(self) -> bool:
        return (
            self._fetch_market_tickers_for_symbols is not None
            or self._fetch_tickers_for_symbols is not None
        )

    def _release_wave(self, wave_id: Optional[int]) -> None:
        if wave_id is None:
            return
        remaining = self._wave_readers.get(wave_id, 0) - 1
        if remaining > 0:
            self._wave_readers[wave_id] = remaining
        else:
            self._wave_readers.pop(wave_id, None)
            self._wave_backoffs.pop(wave_id, None)
            self._wave_requests.pop(wave_id, None)

    def _cleanup_fallback_task(self, task: asyncio.Task) -> None:
        if task.done() and self._fallback_task_readers.get(task, 0) <= 0:
            self._fallback_task_readers.pop(task, None)
            self._fallback_task_waves.pop(task, None)
            self._fallback_reported_symbols.pop(task, None)
            self._fallback_counted_tasks.discard(task)

    async def _fetch_fallback_tickers_for_symbols_shared(
        self,
        symbols: list[str],
        *,
        max_age_ms: int,
        primary_source: str,
        error_type: str,
        wave_id: Optional[int] = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        self.raise_pending_failure()
        fetcher = self._fetch_fallback_tickers_for_symbols
        if fetcher is None:
            return {}
        requested = tuple(dict.fromkeys(str(symbol) for symbol in symbols if symbol))
        if wave_id is not None:
            prior_backoff = self._wave_backoffs.get(wave_id)
            if prior_backoff is not None:
                raise prior_backoff
        key = ("fallback", requested)
        task = self._symbol_fetch_tasks.get(key)
        if task is None or task.done():
            used_requests = (
                self._wave_requests.get(wave_id, 0) if wave_id is not None else 0
            )
            combined_count = used_requests + len(requested)
            if combined_count > 20:
                self._emit_fallback_event(
                    {
                        "status": "skipped",
                        "reason_code": "market_snapshot_fallback_blocked",
                        "exchange": self.exchange_name,
                        "primary_source": primary_source,
                        "fallback_source": "fetch_fallback_tickers_symbols",
                        "requested_count": combined_count,
                        "recovered_count": 0,
                        "budget_limit": 20,
                        "consecutive_count": self._fallback_consecutive_count,
                        "error_type": error_type,
                    }
                )
                raise MarketSnapshotUnavailable(
                    f"[market] refusing single-symbol ticker fan-out for {self.exchange_name}; "
                    f"symbols={combined_count}"
                )
            if wave_id is not None:
                self._wave_requests[wave_id] = combined_count

            async def _run_guarded() -> dict[str, Any]:
                current_task = asyncio.current_task()
                async with self._fallback_lock:
                    waves = (
                        tuple(self._fallback_task_waves.get(current_task, ()))
                        if current_task is not None
                        else ()
                    )
                    for wid in waves:
                        prior = self._wave_backoffs.get(wid)
                        if prior is not None:
                            for other_wid in waves:
                                if other_wid in self._wave_readers:
                                    self._wave_backoffs.setdefault(other_wid, prior)
                            raise prior
                    try:
                        return await self._fetch_validated(fetcher, list(requested))
                    except BaseException as exc:
                        if is_owner_directed_backoff(exc):
                            waves_now = (
                                tuple(self._fallback_task_waves.get(current_task, ()))
                                if current_task is not None
                                else ()
                            )
                            for wid in waves_now:
                                if wid in self._wave_readers:
                                    self._wave_backoffs[wid] = exc
                        raise

            task = asyncio.create_task(_run_guarded())
            self._symbol_fetch_tasks[key] = task
            self._fallback_tasks.add(task)

            def finished(done):
                if self._symbol_fetch_tasks.get(key) is done:
                    self._symbol_fetch_tasks.pop(key, None)
                self._record_completed_failure(done)
                self._cleanup_fallback_task(done)

            task.add_done_callback(finished)
        if wave_id is not None:
            self._fallback_task_waves.setdefault(task, set()).add(wave_id)
        self._fallback_task_readers[task] = self._fallback_task_readers.get(task, 0) + 1
        try:
            fetched = await self._await_shared(task)
            reported = self._fallback_reported_symbols.setdefault(task, set())
            usable = self._usable_requested_tickers(
                fetched,
                requested,
                now_ms=int(utc_ms()),
                max_age_ms=max_age_ms,
                source="fetch_fallback_tickers_symbols",
            )
            newly_usable = usable - reported
            if newly_usable:
                reported.update(newly_usable)
                if task in self._fallback_counted_tasks:
                    self._fallback_active_symbols.update(newly_usable)
                else:
                    self._fallback_counted_tasks.add(task)
                    self._record_fallback_used(
                        primary_source=primary_source,
                        requested_count=len(requested),
                        recovered_symbols=newly_usable,
                        max_age_ms=max_age_ms,
                        error_type=error_type,
                    )
            return fetched
        finally:
            remaining = self._fallback_task_readers.get(task, 0) - 1
            if remaining > 0:
                self._fallback_task_readers[task] = remaining
            else:
                self._fallback_task_readers.pop(task, None)
                self._cleanup_fallback_task(task)

    async def _fetch_symbol_batch_with_fallback(
        self, symbols: list[str], *, max_age_ms: int
    ) -> tuple[dict[str, Any], str]:
        wave_id: Optional[int] = None
        try:
            fetched, wave_id = await self._fetch_tickers_for_symbols_shared_with_wave(
                symbols, max_age_ms=max_age_ms
            )
            if self._fallback_active_symbols:
                usable = self._usable_requested_tickers(
                    fetched,
                    set(symbols) | self._fallback_active_symbols,
                    now_ms=int(utc_ms()),
                    max_age_ms=max_age_ms,
                    source="fetch_tickers_symbols",
                )
                if usable:
                    self._record_primary_recovery("fetch_tickers_symbols", usable)
            return fetched, "fetch_tickers_symbols"
        except (MarketSnapshotUnavailable, NetworkError, OSError) as exc:
            wave_id = getattr(exc, "_failed_wave_id", wave_id)
            if (
                self._closing
                or is_owner_directed_backoff(exc)
                or self._fetch_fallback_tickers_for_symbols is None
            ):
                raise
            err_type = bounded_exception_type(exc)
            self._log.debug(
                "[market] symbol-batch ticker snapshot fetch failed; trying per-symbol fallback | "
                "exchange=%s symbols=%s error_type=%s",
                self.exchange_name,
                len(symbols),
                err_type,
            )
            try:
                fetched = await self._fetch_fallback_tickers_for_symbols_shared(
                    symbols,
                    max_age_ms=max_age_ms,
                    primary_source="fetch_tickers_symbols",
                    error_type=err_type,
                    wave_id=wave_id,
                )
            except NotSupported:
                raise exc
            return fetched, "fetch_fallback_tickers_symbols"
        finally:
            self._release_wave(wave_id)

    async def _fetch_tickers_for_missing(
        self, missing: list[str], *, max_age_ms: int, refresh: bool
    ) -> tuple[dict[str, Any], str]:
        targeted_refresh = refresh and self._fetch_market_tickers_for_symbols is not None
        if (self._ticker_strategy == "symbols" or targeted_refresh) and self._has_symbol_fetcher():
            return await self._fetch_symbol_batch_with_fallback(
                missing, max_age_ms=max_age_ms
            )
        if self._fetch_tickers is not None:
            wave_id: Optional[int] = None
            try:
                fetched, wave_id = await self._fetch_tickers_shared_with_wave()
                if self._fallback_active_symbols:
                    usable = self._usable_requested_tickers(
                        fetched,
                        set(missing) | self._fallback_active_symbols,
                        now_ms=int(utc_ms()),
                        max_age_ms=max_age_ms,
                        source="fetch_tickers",
                    )
                    if usable:
                        self._record_primary_recovery("fetch_tickers", usable)
                return fetched, "fetch_tickers"
            except (MarketSnapshotUnavailable, NetworkError, OSError) as exc:
                wave_id = getattr(exc, "_failed_wave_id", wave_id)
                if (
                    self._closing
                    or is_owner_directed_backoff(exc)
                    or self._fetch_fallback_tickers_for_symbols is None
                ):
                    raise
                err_type = bounded_exception_type(exc)
                self._log.debug(
                    "[market] bulk ticker snapshot fetch failed; trying per-symbol fallback | "
                    "exchange=%s symbols=%s error_type=%s",
                    self.exchange_name,
                    len(missing),
                    err_type,
                )
                try:
                    fetched = await self._fetch_fallback_tickers_for_symbols_shared(
                        missing,
                        max_age_ms=max_age_ms,
                        primary_source="fetch_tickers",
                        error_type=err_type,
                        wave_id=wave_id,
                    )
                except NotSupported:
                    raise exc
                return fetched, "fetch_fallback_tickers_symbols"
            finally:
                self._release_wave(wave_id)
        return await self._fetch_symbol_batch_with_fallback(
            missing, max_age_ms=max_age_ms
        )

    async def _fetch_validated(self, fetcher, *args, **kwargs) -> dict[str, Any]:
        # Result-shape validation belongs to the shared owner too: readers may
        # all time out before a connector returns a malformed result.
        fetched = await fetcher(*args, **kwargs)
        if not isinstance(fetched, dict):
            raise MarketSnapshotPayloadError(
                f"[market] ticker snapshot fetch returned non-dict for {self.exchange_name}: "
                f"{type(fetched).__name__}"
            )
        return fetched

    async def _fetch_tickers_shared(self) -> dict[str, Any]:
        fetched, wave_id = await self._fetch_tickers_shared_with_wave()
        self._release_wave(wave_id)
        return fetched

    async def _fetch_tickers_shared_with_wave(self) -> tuple[dict[str, Any], Optional[int]]:
        self._ensure_open()
        self.raise_pending_failure()
        if self._fetch_tickers is None:
            return {}, None
        task = self._fetch_task
        if task is None or task.done():
            task = asyncio.create_task(self._fetch_validated(self._fetch_tickers))
            self._fetch_task = task
            self._next_wave_id += 1
            self._primary_task_wave_ids[task] = self._next_wave_id
            def finished(done):
                if self._fetch_task is done:
                    self._fetch_task = None
                self._primary_task_wave_ids.pop(done, None)
                self._record_completed_failure(done)
            task.add_done_callback(finished)
        wave_id = self._primary_task_wave_ids.get(task)
        if wave_id is not None:
            self._wave_readers[wave_id] = self._wave_readers.get(wave_id, 0) + 1
        # A protection reader's deadline belongs to that reader, not to another
        # planning reader sharing the same underlying exchange request.
        try:
            return await self._await_shared(task), wave_id
        except BaseException as exc:
            if isinstance(exc, Exception) and wave_id is not None:
                try:
                    setattr(exc, "_failed_wave_id", wave_id)
                except Exception:
                    pass
                raise
            self._release_wave(wave_id)
            raise

    async def _fetch_tickers_for_symbols_shared(
        self, symbols: list[str], *, max_age_ms: int
    ) -> dict[str, Any]:
        fetched, wave_id = await self._fetch_tickers_for_symbols_shared_with_wave(
            symbols, max_age_ms=max_age_ms
        )
        self._release_wave(wave_id)
        return fetched

    async def _fetch_tickers_for_symbols_shared_with_wave(
        self, symbols: list[str], *, max_age_ms: int
    ) -> tuple[dict[str, Any], Optional[int]]:
        self._ensure_open()
        self.raise_pending_failure()
        fetcher = self._fetch_market_tickers_for_symbols or self._fetch_tickers_for_symbols
        if fetcher is None:
            return {}, None
        requested = tuple(dict.fromkeys(str(symbol) for symbol in symbols if symbol))
        options = {}
        key = (requested,)
        if self._fetch_market_tickers_for_symbols is not None:
            options = dict(max_age_ms=max_age_ms)
            key = (requested, max_age_ms)
        task = self._symbol_fetch_tasks.get(key)
        if task is None or task.done():
            task = asyncio.create_task(self._fetch_validated(fetcher, list(requested), **options))
            self._symbol_fetch_tasks[key] = task
            self._next_wave_id += 1
            self._primary_task_wave_ids[task] = self._next_wave_id
            def finished(done):
                if self._symbol_fetch_tasks.get(key) is done:
                    self._symbol_fetch_tasks.pop(key, None)
                self._primary_task_wave_ids.pop(done, None)
                self._record_completed_failure(done)
            task.add_done_callback(finished)
        wave_id = self._primary_task_wave_ids.get(task)
        if wave_id is not None:
            self._wave_readers[wave_id] = self._wave_readers.get(wave_id, 0) + 1
        try:
            return await self._await_shared(task), wave_id
        except BaseException as exc:
            if isinstance(exc, Exception) and wave_id is not None:
                try:
                    setattr(exc, "_failed_wave_id", wave_id)
                except Exception:
                    pass
                raise
            self._release_wave(wave_id)
            raise

    def _record_completed_failure(self, task: asyncio.Task) -> None:
        if task in self._observed_tasks or not task.done():
            return
        self._observed_tasks.add(task)
        if task.cancelled():
            return
        failure = task.exception()
        ignored_errors = (
            (NetworkError, OSError, MarketSnapshotUnavailable, NotSupported)
            if task in self._fallback_tasks
            else (NetworkError, OSError, MarketSnapshotUnavailable)
        )
        if failure is not None and (
            is_owner_directed_backoff(failure)
            or not isinstance(failure, ignored_errors)
        ):
            if (
                task in self._fallback_tasks
                and is_owner_directed_backoff(failure)
                and any(existing is failure for existing in self._pending_failures.values())
            ):
                return
            if self._closing:
                # Also visible if bounded teardown has already abandoned this task.
                self._log.error(
                    "[market] quote request failed during shutdown | error_type=%s action=report_cleanup_failure",
                    bounded_exception_type(failure),
                )
            self._pending_failures[task] = failure

    async def _await_shared(self, task: asyncio.Task) -> dict[str, Any]:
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
            raise
        finally:
            remaining = self._active_readers[task] - 1
            if remaining:
                self._active_readers[task] = remaining
            else:
                self._active_readers.pop(task)

    def raise_pending_failure(self) -> None:
        """Observe completed outcomes before callbacks, then deliver each failure once."""
        for task in (self._fetch_task, *self._symbol_fetch_tasks.values(), *self._shutdown_tasks):
            if task is not None:
                self._record_completed_failure(task)
        # Active waiters own their request's result. Only abandoned outcomes
        # belong to unrelated reads; teardown must report all retained failures.
        eligible = [task for task in self._pending_failures
                    if self._closing or not self._active_readers.get(task)]
        if eligible:
            failures = [self._pending_failures.pop(task) for task in eligible]
            if len(failures) == 1:
                raise failures[0]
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
                task for task in (self._fetch_task, *self._symbol_fetch_tasks.values())
                if task is not None
            )
            self._closing = True
        self.cancel_pending()

    def pending_tasks(self) -> tuple[asyncio.Task, ...]:
        """Expose owned I/O so lifecycle cleanup can wait before closing clients."""
        return tuple(task for task in (self._fetch_task, *self._symbol_fetch_tasks.values())
                     if task is not None and not task.done())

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
