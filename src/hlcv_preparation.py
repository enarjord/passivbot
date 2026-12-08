from simulation_data import (
    OfflineDataError, acquisition_mode, is_offline, record_range, require_online,
    simulation_data_scope, snapshot_file,
)
import asyncio
import hashlib
from types import SimpleNamespace
import json
import logging
import os
import inspect
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from uuid import uuid4

import numpy as np
import pandas as pd

from candlestick_manager import (
    CandlestickManager,
    OhlcvTerminalEmptyPage,
    sanitize_remote_fetch_diagnostic,
)
from binance_ohlcv_archive import (
    BinanceArchiveRequest,
    BinanceArchiveResult,
    BinanceOhlcvArchiveClient,
    plan_binance_archive_requests,
    symbol_to_archive_code,
)
from backtest_dataset_materializer import BacktestDatasetMaterializer, materialize_frames
from ohlcv_catalog import KNOWN_GAP_RETRY_MS, OhlcvCatalog
from ohlcv_planner import plan_local_symbol_range
from ohlcv_store import OhlcvStore, timeframe_to_interval_ms


class HlcvsDataIntegrityError(ValueError):
    pass


class SourceHistoryUnavailable(ValueError):
    """A source's required candle coverage remains unverified after repair."""


def _pct_log(level: str, pct: int, msg: str, *args, **kwargs) -> None:
    """Log with percentage prefix: '12% | message here'."""
    pct_str = f"{pct:3d}%" if pct < 100 else "100%"
    full_msg = f"{pct_str} | {msg}"
    getattr(logging, level)(full_msg, *args, **kwargs)


class ProgressTracker:
    """Track progress and emit percentage-prefixed logs periodically."""

    def __init__(self, total: int, context: str, log_interval_seconds: float = 10.0):
        self.total = max(1, total)
        self.context = context
        self.log_interval = log_interval_seconds
        self.processed = 0
        self.started = time.monotonic()
        self.last_logged = self.started

    def update(self, n: int = 1) -> None:
        self.processed += n

    def pct(self) -> int:
        return min(100, int(100 * self.processed / self.total))

    def maybe_log(self, current_item: str = "", force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self.last_logged) < self.log_interval:
            return
        self.last_logged = now
        elapsed = max(0.1, now - self.started)
        rate = self.processed / elapsed
        remaining = max(0, self.total - self.processed)
        eta_s = int(remaining / rate) if rate > 0 else 0
        eta_str = f"ETA {eta_s}s" if eta_s > 0 else ""
        item_str = f"current={current_item}" if current_item else ""
        parts = [f"{self.context} {self.processed}/{self.total}"]
        if item_str:
            parts.append(item_str)
        if eta_str:
            parts.append(eta_str)
        _pct_log("info", self.pct(), " ".join(parts))

    def log_done(self) -> None:
        elapsed = round(time.monotonic() - self.started, 1)
        _pct_log("info", 100, f"{self.context} done {self.processed}/{self.total} in {elapsed}s")


from config.access import require_config_value, require_live_value
from ohlcv_utils import get_days_in_between, load_ohlcv_data
from external_ohlcv_source import source_directory_candidates
from procedures import get_first_timestamps_unified
from utils import (
    MarketIdentifierExchangeMismatch,
    UnknownMarketIdentifier,
    coin_to_symbol,
    heuristic_symbol_to_coin,
    looks_like_exact_market_identifier,
    to_standard_exchange_name,
    format_end_date,
    get_quote,
    load_ccxt_instance,
    load_markets,
    make_get_filepath,
    market_denomination_identity,
    split_exchange_qualified_market_identifier,
    to_ccxt_exchange_id,
    symbol_to_coin,
    ts_to_date,
    utc_ms,
    date_to_ts,
)
from warmup_utils import compute_backtest_warmup_minutes, compute_per_coin_warmup_minutes
from backtest_universe import effective_backtest_data_coins


HLCV_PREPARATION_ALGORITHM_VERSION = 14
VOLUME_NORMALIZATION_LOOKBACK_DAYS = 60
VOLUME_NORMALIZATION_MIN_COMMON_FRACTION = 0.95
VOLUME_NORMALIZATION_MIN_ELIGIBLE_DAYS_FRACTION = 0.80
VOLUME_NORMALIZATION_MIN_CONTRIBUTORS = 3


def _reconcile_exchange_sources_for_coins(
    sources: Dict[str, str],
    coins: Sequence[str],
    *,
    field_name: str,
    defer_unavailable: bool = False,
) -> Dict[str, str]:
    def canonical_alias(identifier: str) -> str:
        _qualified_exchange, unqualified = split_exchange_qualified_market_identifier(
            str(identifier)
        )
        return heuristic_symbol_to_coin(unqualified)

    for source_coin, exchange in sources.items():
        qualified_exchange, _ = split_exchange_qualified_market_identifier(source_coin)
        if (
            qualified_exchange is not None
            and qualified_exchange != to_standard_exchange_name(exchange)
        ):
            raise MarketIdentifierExchangeMismatch(
                f"market identifier {source_coin!r} targets {qualified_exchange}, "
                f"not {to_standard_exchange_name(exchange)}"
            )
    active_aliases: set[str] = set()
    for raw_coin in coins:
        coin = str(raw_coin)
        active_aliases.add(coin)
        if coin.startswith("xyz:"):
            active_aliases.add(coin[4:])
        else:
            active_aliases.add(f"xyz:{coin}")
    filtered = {
        coin: sources[coin]
        for coin in sorted(sources)
        if coin in active_aliases
    }
    active_coins = [str(coin) for coin in coins]
    for source_coin in sorted(sources):
        if source_coin in active_aliases:
            continue
        exchange = sources[source_coin]
        if not (
            looks_like_exact_market_identifier(source_coin)
            or any(looks_like_exact_market_identifier(coin) for coin in active_coins)
        ):
            continue
        try:
            source_symbol = coin_to_symbol(source_coin, exchange, verbose=False)
        except UnknownMarketIdentifier as exc:
            if defer_unavailable:
                filtered[source_coin] = exchange
            elif canonical_alias(source_coin) in {
                canonical_alias(active_coin) for active_coin in active_coins
            }:
                raise UnknownMarketIdentifier(
                    f"{field_name} key {source_coin!r} is unavailable on {exchange} "
                    "but corresponds to an active backtest coin"
                ) from exc
            continue
        matches = []
        for active_coin in active_coins:
            try:
                if coin_to_symbol(active_coin, exchange, verbose=False) == source_symbol:
                    matches.append(active_coin)
            except (MarketIdentifierExchangeMismatch, UnknownMarketIdentifier):
                continue
        if len(matches) > 1:
            raise ValueError(
                f"{field_name} key {source_coin!r} matches multiple active coins "
                f"on {exchange}: {sorted(matches)}"
            )
        if not matches:
            continue
        active_coin = matches[0]
        existing = filtered.get(active_coin)
        if existing is not None and existing != exchange:
            raise ValueError(
                f"{field_name} maps conflicting exchanges for {active_coin}: "
                f"{existing} and {exchange}"
            )
        filtered[active_coin] = exchange
    return {coin: filtered[coin] for coin in sorted(filtered)}


def _filter_forced_sources_for_coins(
    forced_sources: Dict[str, str],
    coins: Sequence[str],
    *,
    defer_unavailable: bool = False,
) -> Dict[str, str]:
    return _reconcile_exchange_sources_for_coins(
        forced_sources,
        coins,
        field_name="backtest.coin_sources",
        defer_unavailable=defer_unavailable,
    )


def _filter_market_settings_sources_for_coins(
    market_settings_sources: Dict[str, str],
    coins: Sequence[str],
    *,
    defer_unavailable: bool = False,
) -> Dict[str, str]:
    return _reconcile_exchange_sources_for_coins(
        market_settings_sources,
        coins,
        field_name="backtest.market_settings_sources",
        defer_unavailable=defer_unavailable,
    )


async def _load_and_reconcile_combined_sources(
    forced_sources: Dict[str, str],
    market_settings_sources: Dict[str, str],
    coins: Sequence[str],
    configured_exchanges: Sequence[str] = (),
) -> tuple[Dict[str, str], Dict[str, str]]:
    """Load override venues before deciding which ones participate in preparation."""
    source_exchanges = sorted(
        (set(forced_sources.values()) | set(market_settings_sources.values()))
        - set(configured_exchanges)
    )
    await asyncio.gather(
        *[load_markets(exchange, verbose=False) for exchange in source_exchanges]
    )
    return (
        _filter_forced_sources_for_coins(forced_sources, coins),
        _filter_market_settings_sources_for_coins(market_settings_sources, coins),
    )


def _partition_combined_exchange_roles(
    configured_exchanges: Sequence[str],
    forced_sources: Dict[str, str],
    market_settings_sources: Dict[str, str],
) -> tuple[list[str], list[str]]:
    """Separate source-selection exchanges from per-coin override managers."""
    candidate_exchanges = list(dict.fromkeys(configured_exchanges))
    candidate_exchange_set = set(candidate_exchanges)
    override_only_exchanges = sorted(
        (set(forced_sources.values()) | set(market_settings_sources.values()))
        - candidate_exchange_set
    )
    return candidate_exchanges, override_only_exchanges


def _complete_utc_day_window_end_exclusive(last_timestamp: int) -> int:
    """Return the exclusive end of the latest complete 1m UTC day."""
    minute_ms = 60_000
    day_ms = 24 * 60 * minute_ms
    day_start = int(last_timestamp // day_ms * day_ms)
    if int(last_timestamp) >= day_start + day_ms - minute_ms:
        return day_start + day_ms
    return day_start


def _normalization_candidate_start_ts(effective_start_ts: int, end_ts: int) -> int:
    day_ms = 24 * 60 * 60 * 1000
    latest_complete_day_end_exclusive = _complete_utc_day_window_end_exclusive(end_ts)
    return max(
        int(effective_start_ts),
        latest_complete_day_end_exclusive - VOLUME_NORMALIZATION_LOOKBACK_DAYS * day_ms,
    )


@dataclass(frozen=True)
class CombinedCoinPlan:
    coin: str
    effective_start_ts: int
    forced_exchange: Optional[str]
    selection_exchanges: tuple[str, ...]
    candidate_exchanges: tuple[str, ...]


@dataclass(frozen=True)
class CombinedCandidateSummary:
    coin: str
    exchange: str
    symbol: Optional[str]
    status: str
    rows: int
    coverage_count: int
    gap_count: int
    total_volume: float
    first_ts: Optional[int]
    last_ts: Optional[int]
    source_layers_used: tuple[str, ...]
    repaired_windows: tuple[dict, ...] = ()
    remaining_gaps: tuple[dict, ...] = ()
    reason: Optional[str] = None
    gap_class: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "coin": self.coin,
            "exchange": self.exchange,
            "symbol": self.symbol,
            "status": self.status,
            "rows": int(self.rows),
            "coverage_count": int(self.coverage_count),
            "gap_count": int(self.gap_count),
            "total_volume": float(self.total_volume),
            "first_ts": self.first_ts,
            "last_ts": self.last_ts,
            "source_layers_used": list(self.source_layers_used),
            "repaired_windows": list(self.repaired_windows),
            "remaining_gaps": list(self.remaining_gaps),
            "reason": self.reason,
            "gap_class": self.gap_class,
        }


@dataclass(frozen=True)
class V2FetchResult:
    ok: bool
    reason: str
    wrote_rows: int = 0
    first_ts: Optional[int] = None
    last_ts: Optional[int] = None
    leading_missing_bars: int = 0
    trailing_missing_bars: int = 0
    max_internal_missing_bars: int = 0

    def __bool__(self) -> bool:
        return bool(self.ok)


def _conflicting_duplicate_ohlcv_timestamps(df: pd.DataFrame) -> tuple[int, list[int]]:
    duplicate_mask = df["timestamp"].duplicated(keep=False)
    if not bool(duplicate_mask.any()):
        return 0, []
    value_cols = ["high", "low", "close", "volume"]
    conflicts: list[int] = []
    for timestamp, group in df.loc[duplicate_mask, ["timestamp", *value_cols]].groupby(
        "timestamp", sort=True
    ):
        values = group[value_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if values.size == 0:
            continue
        if not np.all(values == values[0]):
            conflicts.append(int(timestamp))
    return len(conflicts), conflicts[:20]


@dataclass(frozen=True)
class CombinedExchangeCandidate:
    exchange: str
    df: pd.DataFrame
    coverage_count: int
    gap_count: int
    total_volume: float
    full_range: bool = True
    summary: Optional[CombinedCandidateSummary] = None
    trailing_gap_count: int = 0


@dataclass(frozen=True)
class CombinedCoinResolution:
    coin: str
    best_exchange: str
    best_df: pd.DataFrame
    market_settings: dict
    candidates: tuple[CombinedExchangeCandidate, ...]
    selection_reason: str


def _has_tradfi_provider_config() -> bool:
    try:
        with open("api-keys.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        tradfi = data.get("tradfi") if isinstance(data, dict) else None
        return isinstance(tradfi, dict) and bool(tradfi.get("provider"))
    except Exception:
        return False


def _has_explicit_ohlcv_source_dir(config: dict) -> bool:
    backtest = config.get("backtest", {}) if isinstance(config, dict) else {}
    return bool(str(backtest.get("ohlcv_source_dir") or "").strip())


def _has_stock_perp_calendar_context(ohlcv_source_dir: Optional[str] = None) -> bool:
    return _has_tradfi_provider_config() or bool(str(ohlcv_source_dir or "").strip())


class HLCVManager:
    """Backtest-oriented OHLCV manager using CandlestickManager for fetching/caching."""

    def __init__(
        self,
        exchange: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        cc=None,
        gap_tolerance_ohlcvs_minutes: float = 120.0,
        verbose: bool = True,
        cm_debug_level: int = 0,
        cm_progress_log_interval_seconds: float = 10.0,  # Log progress every 10s by default
        force_refetch_gaps: bool = False,
        ohlcv_source_dir: Optional[str] = None,
    ):
        self.exchange = to_ccxt_exchange_id(exchange)
        self.acquisition_mode = acquisition_mode()
        self.quote = get_quote(self.exchange)
        self.start_date = "2020-01-01" if start_date is None else format_end_date(start_date)
        self.end_date = format_end_date("now" if end_date is None else end_date)
        self.start_ts = int(date_to_ts(self.start_date))
        self.end_ts = int(date_to_ts(self.end_date))
        self.cc = cc
        # Use standard exchange name for cache paths (e.g., "binance" not "binanceusdm")
        cache_exchange = to_standard_exchange_name(self.exchange)
        self.cache_filepaths = {
            "markets": os.path.join("caches", cache_exchange, "markets.json"),
            "first_timestamps": os.path.join("caches", cache_exchange, "first_timestamps.json"),
        }
        self.markets = None
        self.verbose = bool(verbose)
        self.gap_tolerance_ohlcvs_minutes = float(gap_tolerance_ohlcvs_minutes)
        self.cm_debug_level = int(cm_debug_level)
        try:
            self.cm_progress_log_interval_seconds = max(0.0, float(cm_progress_log_interval_seconds))
        except Exception:
            self.cm_progress_log_interval_seconds = 0.0
        self.force_refetch_gaps = bool(force_refetch_gaps)
        self.cm: Optional[CandlestickManager] = None
        self.binance_archive_client: Optional[BinanceOhlcvArchiveClient] = None
        self.ohlcv_source_dir = str(ohlcv_source_dir) if ohlcv_source_dir else None
        self.tradfi_for_stock_perps = _has_stock_perp_calendar_context(self.ohlcv_source_dir)

    def update_date_range(self, new_start_date=None, new_end_date=None):
        if new_start_date is not None:
            if isinstance(new_start_date, (float, int)):
                self.start_date = ts_to_date(new_start_date)
            elif isinstance(new_start_date, str):
                self.start_date = new_start_date
            else:
                raise ValueError(f"invalid start date {new_start_date}")
            self.start_ts = int(date_to_ts(self.start_date))
        if new_end_date is not None:
            if isinstance(new_end_date, (float, int)):
                self.end_date = ts_to_date(new_end_date)
            elif isinstance(new_end_date, str):
                self.end_date = new_end_date
            else:
                raise ValueError(f"invalid end date {new_end_date}")
            self.end_date = format_end_date(self.end_date)
            self.end_ts = int(date_to_ts(self.end_date))

    def update_timestamp_range(self, new_start_ts: int, new_end_ts: int):
        self.start_ts = int(new_start_ts)
        self.end_ts = int(new_end_ts)
        self.start_date = ts_to_date(self.start_ts)
        self.end_date = ts_to_date(self.end_ts)

    def load_cc(self):
        if self.cc is None:
            self.cc = load_ccxt_instance(self.exchange, enable_rate_limit=True)
        if self.cm is None:
            # Limit concurrent ccxt requests per exchange to reduce timeouts under heavy parallelism.
            # Bybit tends to be more sensitive.
            max_concurrent_requests = 3 if self.exchange == "bybit" else 5
            # Use standard name for cache paths (e.g., "binance" not "binanceusdm")
            self.cm = CandlestickManager(
                exchange=self.cc,
                exchange_name=to_standard_exchange_name(self.exchange),
                debug=int(self.cm_debug_level),
                progress_log_interval_seconds=float(self.cm_progress_log_interval_seconds),
                max_concurrent_requests=max_concurrent_requests,
                remote_fetch_callback=self._remote_fetch_log,
                gap_tolerance_ohlcvs_minutes=self.gap_tolerance_ohlcvs_minutes,
                # Backtest HLCV preparation may share the same cache directory as live trading.
                # Force-disable disk retention here to avoid deleting shards created/needed by other processes.
                max_disk_candles_per_symbol_per_tf=0,
                archive_enabled=self.acquisition_mode == "auto",
            )

    async def aclose(self) -> None:
        """Close CandlestickManager resources (not the ccxt exchange)."""
        if self.binance_archive_client is not None:
            try:
                await self.binance_archive_client.aclose()
            finally:
                self.binance_archive_client = None
        if self.cm is None:
            return
        try:
            await self.cm.aclose()
        except Exception:
            pass
        self.cm = None

    def get_binance_archive_client(self) -> BinanceOhlcvArchiveClient:
        require_online("Binance archive download")
        if self.acquisition_mode != "auto" or acquisition_mode() != "auto":
            raise ValueError("Binance archives are disabled by backtest.acquisition_mode='rest'")
        if self.binance_archive_client is None:
            self.binance_archive_client = BinanceOhlcvArchiveClient()
        return self.binance_archive_client

    async def fetch_leading_history_page(self, symbol, query):
        """Fetch one explicit public source-history interval without pagination guesses."""
        require_online(f"bounded leading candle history {self.exchange}/{symbol}")
        self.load_cc()
        assert self.cm is not None
        venue = to_standard_exchange_name(self.exchange)
        expected = {"binance": "fapiPublicGetKlines", "bybit": "publicGetV5MarketKline"}.get(venue)
        if expected is None or query.get("method") != expected or self.get_symbol(symbol.split("/", 1)[0]) != symbol:
            raise ValueError("Leading history probe source does not match the market owner")
        async with self.cm._acquire_fetch_lock(symbol, "1m"):
            await self.cm._apply_rate_limit_backoff()
            await self.cm._apply_remote_fetch_spacing(symbol=symbol, tf="1m")
            return await getattr(self.cc, expected)(query["params"])

    def close(self) -> None:
        """Best-effort sync close for CandlestickManager resources."""
        if self.cm is None:
            return
        try:
            self.cm.close()
        except Exception:
            pass
        self.cm = None

    def _remote_fetch_log(self, payload: dict) -> None:
        """Log a concise view of download progress (CCXT + archive).

        CandlestickManager uses its own logger which is often set to WARNING when
        cm_debug_level=0. This callback lets hlcv_preparation surface progress at
        INFO level without changing CandlestickManager verbosity globally.
        """

        payload = sanitize_remote_fetch_diagnostic(payload)

        # Throttle per (kind, symbol, tf/stage) to avoid log spam.
        if not hasattr(self, "_download_log_last"):
            self._download_log_last = {}
        now = time.monotonic()

        kind = payload.get("kind")
        stage = payload.get("stage")
        symbol = payload.get("symbol")
        tf = payload.get("tf")

        if kind == "ccxt_fetch_ohlcv":
            attempt = int(payload.get("attempt", 1) or 1)
            if stage == "start":
                # Only show attempt 1, and at most once per 10 seconds per symbol/tf.
                key = ("ccxt", symbol, tf, "start")
                if (now - float(self._download_log_last.get(key, 0.0))) < 10.0:
                    return
                self._download_log_last[key] = now

                since_ms = payload.get("since_ts")
                since_iso = None
                try:
                    if since_ms is not None:
                        since_iso = datetime.fromtimestamp(
                            int(since_ms) / 1000, tz=timezone.utc
                        ).strftime("%Y-%m-%dT%H:%M:%SZ")
                except Exception:
                    since_iso = None

                logging.info(
                    "[%s] download ccxt start symbol=%s tf=%s since=%s since_ms=%s limit=%s param_keys=%s",
                    self.exchange,
                    symbol,
                    payload.get("tf"),
                    since_iso if since_iso is not None else since_ms,
                    since_ms,
                    payload.get("limit"),
                    payload.get("param_keys"),
                )
                return

            if stage == "ok":
                # Throttle OK logs to once per 10 seconds per symbol/tf.
                key = ("ccxt", symbol, tf, "ok")
                if (now - float(self._download_log_last.get(key, 0.0))) < 10.0:
                    return
                self._download_log_last[key] = now
                first_ts = payload.get("first_ts")
                last_ts = payload.get("last_ts")
                first_iso = None
                last_iso = None
                try:
                    if first_ts is not None:
                        first_iso = datetime.fromtimestamp(
                            int(first_ts) / 1000, tz=timezone.utc
                        ).strftime("%Y-%m-%dT%H:%M:%SZ")
                except Exception:
                    first_iso = None
                try:
                    if last_ts is not None:
                        last_iso = datetime.fromtimestamp(
                            int(last_ts) / 1000, tz=timezone.utc
                        ).strftime("%Y-%m-%dT%H:%M:%SZ")
                except Exception:
                    last_iso = None
                logging.info(
                    "[%s] download ccxt ok symbol=%s tf=%s rows=%s first=%s last=%s elapsed_ms=%s",
                    self.exchange,
                    symbol,
                    payload.get("tf"),
                    payload.get("rows"),
                    first_iso if first_iso is not None else first_ts,
                    last_iso if last_iso is not None else last_ts,
                    payload.get("elapsed_ms"),
                )
                return

            if stage == "error":
                # Let CandlestickManager warnings show the details; keep this concise.
                if attempt == 1:
                    logging.warning(
                        "[%s] download ccxt error symbol=%s tf=%s attempt=%s "
                        "elapsed_ms=%s error_type=%s",
                        self.exchange,
                        symbol,
                        tf,
                        payload.get("attempt"),
                        payload.get("elapsed_ms"),
                        payload.get("error_type"),
                    )
                return

        if kind == "archive_prefetch":
            if stage == "start":
                logging.info(
                    "[%s] download archive start symbol=%s days=%s parallel=%s range=%s",
                    self.exchange,
                    symbol,
                    payload.get("days_to_fetch"),
                    payload.get("parallel"),
                    payload.get("date_range"),
                )
                return
            if stage == "skip":
                logging.info(
                    "[%s] download archive skip symbol=%s reasons=%s",
                    self.exchange,
                    symbol,
                    payload.get("reasons"),
                )
                return
            if stage == "progress":
                key = ("archive", symbol, "progress")
                if (now - float(self._download_log_last.get(key, 0.0))) < 10.0:
                    return
                self._download_log_last[key] = now
                logging.info(
                    "[%s] download archive progress symbol=%s %s/%s (%s%%) batch=%s",
                    self.exchange,
                    symbol,
                    payload.get("completed"),
                    payload.get("total"),
                    payload.get("pct"),
                    payload.get("batch"),
                )
                return
            if stage == "done":
                logging.info(
                    "[%s] download archive done symbol=%s fetched=%s skipped=%s total=%s elapsed_s=%s",
                    self.exchange,
                    symbol,
                    payload.get("fetched"),
                    payload.get("skipped"),
                    payload.get("total"),
                    payload.get("elapsed_s"),
                )
                return

    async def load_markets(self):
        self.load_cc()
        self.markets = await load_markets(self.exchange, verbose=False)
        try:
            if hasattr(self.cc, "set_markets"):
                self.cc.set_markets(self.markets)
        except Exception:
            pass

    @staticmethod
    def _market_lookup_forms(value: str) -> set[str]:
        normalized = str(value or "").strip().lower()
        if not normalized:
            return set()
        return {
            normalized,
            normalized.replace("-", ":"),
            normalized.replace(":", "-"),
        }

    def get_symbol(self, coin: str) -> str:
        assert self.markets, "needs to call load_markets() first"
        try:
            symbol = coin_to_symbol(coin, self.exchange)
        except MarketIdentifierExchangeMismatch:
            # Exchange-qualified identities are intentionally unavailable on
            # every other source in combined-exchange preparation.
            return ""
        except UnknownMarketIdentifier:
            # The manager's in-memory market metadata is authoritative even
            # when a disk-backed symbol map has not yet been generated.
            symbol = ""
        if symbol in self.markets:
            return symbol

        coin_forms = self._market_lookup_forms(coin)
        symbol_forms = self._market_lookup_forms(symbol)
        for market_symbol, market in self.markets.items():
            market_forms = self._market_lookup_forms(market_symbol)
            base_forms = self._market_lookup_forms(market.get("base", ""))
            if market_forms & symbol_forms:
                return market_symbol
            if base_forms & coin_forms:
                return market_symbol
            if base_forms & symbol_forms:
                return market_symbol
        return symbol

    def has_coin(self, coin: str) -> bool:
        symbol = self.get_symbol(coin)
        # Also verify symbol exists in markets (fallback symbols won't be present)
        return symbol and symbol in self.markets

    def get_market_specific_settings(self, coin: str) -> dict:
        mss = dict(self.markets[self.get_symbol(coin)])
        mss["hedge_mode"] = True
        mss["maker_fee"] = mss.get("maker")
        mss["taker_fee"] = mss.get("taker")
        mss["c_mult"] = mss.get("contractSize")
        if self.exchange == "lighter":
            mss["hedge_mode"] = False
            mss["c_mult"] = 1.0
        mss["min_cost"] = (
            mc if (mc := mss.get("limits", {}).get("cost", {}).get("min")) is not None else 0.01
        )
        mss["price_step"] = mss.get("precision", {}).get("price")
        mss["min_qty"] = max(
            lm if (lm := mss.get("limits", {}).get("amount", {}).get("min")) is not None else 0.0,
            pm if (pm := mss.get("precision", {}).get("amount")) is not None else 0.0,
        )
        mss["qty_step"] = mss.get("precision", {}).get("amount")
        if self.exchange == "bybit":
            # ccxt reports incorrect fees for bybit perps
            mss["maker"] = mss["maker_fee"] = 0.0002
            mss["taker"] = mss["taker_fee"] = 0.00055
        elif self.exchange in ("kucoin", "kucoinfutures"):
            # ccxt reports incorrect fees for kucoin futures. Assume VIP0
            mss["maker"] = mss["maker_fee"] = 0.0002
            mss["taker"] = mss["taker_fee"] = 0.0006
        elif self.exchange == "gateio":
            # ccxt reports incorrect fees for gateio perps. Assume VIP0
            mss["maker"] = mss["maker_fee"] = 0.0002
            mss["taker"] = mss["taker_fee"] = 0.0005
        return mss

    def load_first_timestamp(self, coin: str):
        fpath = self.cache_filepaths["first_timestamps"]
        if os.path.exists(fpath):
            try:
                ftss = json.load(open(fpath))
                if coin in ftss:
                    snapshot_file(fpath)
                    return ftss[coin]
            except Exception as e:
                logging.error(f"Error loading {fpath} {e}")

    def dump_first_timestamp(self, coin: str, fts: float):
        fpath = self.cache_filepaths["first_timestamps"]
        try:
            if os.path.exists(fpath):
                try:
                    ftss = json.load(open(fpath))
                except Exception:
                    ftss = {}
            else:
                make_get_filepath(fpath)
                ftss = {}
            ftss[coin] = fts
            json.dump(ftss, open(fpath, "w"), indent=True, sort_keys=True)
        except Exception as e:
            logging.error(f"Error dumping {fpath}: {e}")

    async def get_first_timestamp(self, coin: str) -> float:
        if fts := self.load_first_timestamp(coin):
            return float(fts)
        require_online(f"listing timestamp for {self.exchange}/{coin}; caches/{self.exchange}/first_timestamps.json")
        if not self.markets:
            await self.load_markets()
        self.load_cc()
        if self.exchange == "lighter":
            candle = await self.cc.fetch_first_candle(self.get_symbol(coin))
            fts = float(candle[0]) if candle else 0.0
            self.dump_first_timestamp(coin, fts)
            return fts
        try:
            ohlcvs = await self.cc.fetch_ohlcv(
                self.get_symbol(coin),
                since=int(date_to_ts("2018-01-01")),
                timeframe="1d",
            )
            if not ohlcvs:
                ohlcvs = await self.cc.fetch_ohlcv(
                    self.get_symbol(coin),
                    since=int(date_to_ts("2020-01-01")),
                    timeframe="1d",
                )
            fts = float(ohlcvs[0][0]) if ohlcvs else 0.0
        except Exception:
            fts = 0.0
        self.dump_first_timestamp(coin, fts)
        return float(fts)

    def _try_load_ohlcvs_from_source_dir(
        self, coin: str, symbol: str, start_ts: int, end_ts: int
    ) -> Optional[pd.DataFrame]:
        if not self.ohlcv_source_dir:
            return None
        source_root = Path(self.ohlcv_source_dir)
        if not source_root.exists():
            return None

        exchange_dir = to_standard_exchange_name(self.exchange)
        exchange_root = source_root / exchange_dir / "1m"

        start_day = ts_to_date(start_ts)
        end_day = ts_to_date(end_ts)
        days = get_days_in_between(start_day, end_day)

        frames = []
        candidates = source_directory_candidates(coin, symbol)
        for day in days:
            loaded = False
            present = False
            for name in candidates:
                base_dir = exchange_root / name
                if not base_dir.exists():
                    continue
                for ext in (".npz", ".npy"):
                    filepath = base_dir / f"{day}{ext}"
                    if not filepath.exists():
                        continue
                    present = True
                    try:
                        df = load_ohlcv_data(str(filepath), repair_duplicates_on_disk=False)
                    except Exception as exc:
                        logging.warning(
                            "[%s] source dir load failed for %s %s: %s",
                            self.exchange,
                            coin,
                            filepath,
                            exc,
                        )
                        continue
                    if not df.empty:
                        frames.append(df)
                        loaded = True
                        break
                if loaded:
                    break
            if present and not loaded:
                raise HlcvsDataIntegrityError(
                    f"Invalid external OHLCV day: {self.exchange}/{coin} {day}; "
                    "no readable, nonempty candle file"
                )

        if not frames:
            return None

        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        df = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)]
        if df.empty:
            return None

        ts = df["timestamp"].astype(np.int64, copy=False).values
        if ts.size > 1:
            intervals = np.diff(ts)
            if not np.all(intervals == 60_000):
                is_tradfi_stock_perp = coin.startswith("xyz:") and self.tradfi_for_stock_perps
                gap_tolerance_ms = int(self.gap_tolerance_ohlcvs_minutes * 60_000)
                if is_tradfi_stock_perp:
                    gap_tolerance_ms = max(gap_tolerance_ms, 4 * 24 * 60 * 60_000)

                greatest_gap_ms = int(intervals.max(initial=60_000))
                if greatest_gap_ms > gap_tolerance_ms:
                    logging.warning(
                        "[%s] source dir non-contiguous data for %s; greatest gap %.1f minutes. Falling back.",
                        self.exchange,
                        coin,
                        greatest_gap_ms / 60_000.0,
                    )
                    return None

        return df.reset_index(drop=True)

    async def get_ohlcvs(
        self, coin: str, start_date=None, end_date=None, *, source_dir_only: bool = False
    ) -> pd.DataFrame:
        empty_df = pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume", "valid"]
        )
        if start_date is not None or end_date is not None:
            self.update_date_range(start_date, end_date)
        if not self.markets:
            await self.load_markets()
        if not self.has_coin(coin):
            logging.debug("[%s] get_ohlcvs: coin %s not found in markets", self.exchange, coin)
            return empty_df
        symbol = self.get_symbol(coin)
        start_ts = int(self.start_ts)
        end_ts = int(self.end_ts)
        if start_ts > end_ts:
            logging.debug(
                "[%s] get_ohlcvs: invalid range start_ts=%s > end_ts=%s",
                self.exchange,
                start_ts,
                end_ts,
            )
            return empty_df

        if self.ohlcv_source_dir:
            df = self._try_load_ohlcvs_from_source_dir(coin, symbol, start_ts, end_ts)
            if df is not None and not df.empty:
                requested_start_ts = start_ts
                first_row_ts = int(df.timestamp.iloc[0])
                if first_row_ts > start_ts:
                    # An explicitly selected directory defines the caller's data
                    # window. Its first row is not evidence of market inception.
                    # Keep the original request in offline snapshots and do not invent
                    # prices before the first real candle for this coin/source.
                    logging.warning(
                        "[%s] %s external OHLCV starts at %s after requested %s; "
                        "missing leading candles are excluded",
                        self.exchange, coin, ts_to_date(first_row_ts), ts_to_date(start_ts),
                    )
                    start_ts = first_row_ts
                last_row_ts = int(df.timestamp.iloc[-1])
                if is_offline():
                    if last_row_ts < end_ts:
                        raise OfflineDataError(
                            f"Incomplete source directory candles: {self.exchange}/{coin} "
                            f"{requested_start_ts}..{end_ts}; {self.ohlcv_source_dir}"
                        )
                self.load_cc()
                assert self.cm is not None

                src = np.zeros(
                    len(df),
                    dtype=[
                        ("ts", "i8"),
                        ("o", "f8"),
                        ("h", "f8"),
                        ("l", "f8"),
                        ("c", "f8"),
                        ("bv", "f8"),
                    ],
                )
                src["ts"] = df["timestamp"].astype(np.int64, copy=False).values
                src["o"] = df["open"].astype(float, copy=False).values
                src["h"] = df["high"].astype(float, copy=False).values
                src["l"] = df["low"].astype(float, copy=False).values
                src["c"] = df["close"].astype(float, copy=False).values
                src["bv"] = df["volume"].astype(float, copy=False).values

                filled = self.cm.standardize_gaps(
                    src, start_ts=start_ts, end_ts=end_ts, strict=False, assume_sorted=True
                )
                if filled.size == 0:
                    return empty_df
                real_ts = src["ts"].astype(np.int64, copy=False)
                filled_ts = filled["ts"].astype(np.int64, copy=False)

                df = pd.DataFrame(
                    {
                        "timestamp": filled_ts,
                        "open": filled["o"].astype(float),
                        "high": filled["h"].astype(float),
                        "low": filled["l"].astype(float),
                        "close": filled["c"].astype(float),
                        "volume": filled["bv"].astype(float),
                        "valid": np.isin(filled_ts, real_ts),
                    }
                )
                df.attrs["external_source_window"] = {
                    "requested_start_ms": requested_start_ts,
                    "requested_end_ms": end_ts,
                    "actual_start_ms": first_row_ts,
                    "actual_end_ms": last_row_ts,
                }
                logging.info(
                    "[%s] get_ohlcvs: using source dir for %s",
                    self.exchange,
                    coin,
                )
                record_range(self.exchange, symbol, requested_start_ts, end_ts, SimpleNamespace(
                    timestamps=filled_ts, values=df[["high", "low", "close", "volume"]].to_numpy(),
                    valid=df["valid"].to_numpy(),
                ))
                return df.reset_index(drop=True)
            if source_dir_only:
                if is_offline():
                    raise OfflineDataError(f"Offline source candles missing: {self.exchange}/{coin} {start_ts}..{end_ts}; {self.ohlcv_source_dir}")
                logging.info(
                    "[%s] get_ohlcvs: source_dir_only had no data for %s",
                    self.exchange,
                    coin,
                )
                return empty_df
            logging.debug(
                "[%s] get_ohlcvs: source dir had no data for %s; falling back to candlestick manager",
                self.exchange,
                coin,
            )

        self.load_cc()
        assert self.cm is not None

        require_online(f"candles {self.exchange}/{coin} {start_ts}..{end_ts}; caches/ohlcvs")
        # Fetch strict (real) candles first to detect large gaps.
        real = await self.cm.get_candles(
            symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            max_age_ms=0,
            strict=True,
            timeframe="1m",
            force_refetch_gaps=self.force_refetch_gaps,
        )
        if real.size == 0:
            logging.warning(
                "[%s] get_ohlcvs: cm.get_candles returned empty for %s range %s to %s",
                self.exchange,
                symbol,
                ts_to_date(start_ts),
                ts_to_date(end_ts),
            )
            return empty_df

        ts = real["ts"].astype(np.int64, copy=False)
        if int(ts[0]) > start_ts:
            listing = await _corroborated_source_listing_boundary(self, self.exchange, coin, symbol)
            if listing is None or int(ts[0]) != listing // 60_000 * 60_000:
                logging.warning(
                    "[%s] unverified leading source history for %s (%s -> %s); unavailable",
                    self.exchange, symbol, ts_to_date(start_ts), ts_to_date(int(ts[0])),
                )
                return empty_df
            start_ts = int(ts[0])
        if ts.size > 1:
            is_tradfi_stock_perp = coin.startswith("xyz:") and self.tradfi_for_stock_perps
            gap_tolerance_ms = int(self.gap_tolerance_ohlcvs_minutes * 60_000)
            if is_tradfi_stock_perp:
                # Allow expected stock-market closures (weekends/holidays) for TradFi-backed data.
                # Keep configured tolerance when it's already stricter.
                gap_tolerance_ms = max(gap_tolerance_ms, 4 * 24 * 60 * 60_000)

            intervals = np.diff(ts)
            greatest_gap_ms = int(intervals.max(initial=60_000))
            if greatest_gap_ms > gap_tolerance_ms:
                # Helpful diagnostics: locate the exact gap boundaries
                gap_start_ts = None
                gap_end_ts = None
                try:
                    imax = int(np.argmax(intervals))
                    if 0 <= imax < ts.size - 1:
                        gap_start_ts = int(ts[imax])
                        gap_end_ts = int(ts[imax + 1])
                except Exception:
                    gap_start_ts = None
                    gap_end_ts = None

                # Give CandlestickManager one chance to self-heal (legacy merge / refetch gaps)
                # before returning empty.
                if not self.force_refetch_gaps:
                    real = await self.cm.get_candles(
                        symbol,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        max_age_ms=0,
                        strict=True,
                        timeframe="1m",
                        force_refetch_gaps=True,
                    )
                    if real.size == 0:
                        return empty_df
                    ts = real["ts"].astype(np.int64, copy=False)
                    if ts.size > 1:
                        intervals = np.diff(ts)
                        greatest_gap_ms = int(intervals.max(initial=60_000))
                    else:
                        # Single or zero timestamp implies no measurable gaps;
                        # don't reuse stale greatest_gap_ms from the initial fetch.
                        greatest_gap_ms = 0
                if greatest_gap_ms > gap_tolerance_ms:
                    if self.verbose:
                        logging.warning(
                            "[%s] gaps detected in %s OHLCV data; greatest gap: %.1f minutes. Returning empty.",
                            self.exchange,
                            coin,
                            greatest_gap_ms / 60_000.0,
                        )
                        if gap_start_ts is not None and gap_end_ts is not None:
                            gap_start_iso = datetime.fromtimestamp(
                                int(gap_start_ts) / 1000, tz=timezone.utc
                            ).strftime("%Y-%m-%dT%H:%M:%SZ")
                            gap_end_iso = datetime.fromtimestamp(
                                int(gap_end_ts) / 1000, tz=timezone.utc
                            ).strftime("%Y-%m-%dT%H:%M:%SZ")
                            logging.warning(
                                "[%s] largest_gap_window %s -> %s (%.1f minutes)",
                                self.exchange,
                                gap_start_iso,
                                gap_end_iso,
                                (gap_end_ts - gap_start_ts) / 60_000.0,
                            )
                    return empty_df

        # Fill to the full requested window (bfill/ffill inside CM).
        # Data from get_candles is already sorted, so skip redundant sort
        filled = self.cm.standardize_gaps(
            real, start_ts=start_ts, end_ts=end_ts, strict=False, assume_sorted=True
        )
        if filled.size == 0:
            return empty_df
        real_ts = real["ts"].astype(np.int64, copy=False)
        filled_ts = filled["ts"].astype(np.int64, copy=False)
        df = pd.DataFrame(
            {
                "timestamp": filled_ts,
                "open": filled["o"].astype(float),
                "high": filled["h"].astype(float),
                "low": filled["l"].astype(float),
                "close": filled["c"].astype(float),
                "volume": filled["bv"].astype(float),
                "valid": np.isin(filled_ts, real_ts),
            }
        )
        return df.reset_index(drop=True)

    async def fetch_ohlcvs_for_v2_store(
        self, coin: str, *, start_ts: int, end_ts: int
    ) -> pd.DataFrame:
        """Fetch 1m candles for the v2 store without writing legacy daily shards."""
        require_online(f"candles {self.exchange}/{coin} {start_ts}..{end_ts}; caches/ohlcvs")
        empty_df = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        if not self.markets:
            await self.load_markets()
        if not self.has_coin(coin):
            logging.debug("[%s] v2 fetch: coin %s not found in markets", self.exchange, coin)
            return empty_df
        if int(start_ts) > int(end_ts):
            logging.debug(
                "[%s] v2 fetch: invalid range start_ts=%s > end_ts=%s",
                self.exchange,
                start_ts,
                end_ts,
            )
            return empty_df

        symbol = self.get_symbol(coin)
        if self.ohlcv_source_dir:
            df = self._try_load_ohlcvs_from_source_dir(coin, symbol, int(start_ts), int(end_ts))
            if df is not None and not df.empty:
                logging.info(
                    "[%s] v2 fetch: using source dir for %s",
                    self.exchange,
                    coin,
                )
                return df.reset_index(drop=True)
            logging.debug(
                "[%s] v2 fetch: source dir had no data for %s; fetching remote",
                self.exchange,
                coin,
            )

        self.load_cc()
        assert self.cm is not None

        async with self.cm._acquire_fetch_lock(symbol, "1m"):
            fetched = await self.cm._fetch_ohlcv_paginated(
                symbol,
                int(start_ts),
                int(end_ts) + 60_000,
                timeframe="1m",
                raise_on_partial_empty_page=True,
            )
        real = (
            self.cm._slice_ts_range(fetched, int(start_ts), int(end_ts))
            if fetched.size
            else fetched
        )
        if real.size == 0:
            logging.warning(
                "[%s] v2 fetch returned empty for %s range %s to %s",
                self.exchange,
                symbol,
                ts_to_date(start_ts),
                ts_to_date(end_ts),
            )
            return empty_df

        return pd.DataFrame(
            {
                "timestamp": real["ts"].astype(np.int64),
                "open": real["o"].astype(float),
                "high": real["h"].astype(float),
                "low": real["l"].astype(float),
                "close": real["c"].astype(float),
                "volume": real["bv"].astype(float),
            }
        ).reset_index(drop=True)


def _btc_candidate_covers_range(frame, exchange, start_ts, end_ts):
    if frame.empty:
        return False
    timestamps = frame["timestamp"].to_numpy(copy=False)
    if "valid" in frame:
        observed = frame["valid"].eq(True).to_numpy(dtype=bool, copy=False)
        if observed.any():
            first_ts = timestamps[int(observed.argmax())]
            last_ts = timestamps[-1 - int(observed[::-1].argmax())]
        else:
            first_ts, last_ts = None, None
    else:
        first_ts, last_ts = timestamps[0], timestamps[-1]
    if first_ts is not None and first_ts <= start_ts and last_ts >= end_ts:
        return True
    logging.warning(
        "BTC/USD candidate %s does not cover requested range %s to %s; trying next source",
        exchange, ts_to_date(start_ts), ts_to_date(end_ts),
    )
    return False


def _external_stock_perp_gap_coins(config: dict, exchange: str, coins: Iterable[str]) -> set[str]:
    if exchange == "hyperliquid" and config.get("backtest", {}).get("ohlcv_source_dir"):
        return {coin for coin in coins if coin.startswith("xyz:")}
    return set()


async def _try_direct_btc_candidate(om, start_ts, end_ts):
    om.update_timestamp_range(start_ts, end_ts)
    try:
        frame = await om.get_ohlcvs("BTC")
    except OfflineDataError as exc:
        logging.info("[offline] BTC candidate unavailable on %s: %s", om.exchange, exc)
        return pd.DataFrame()
    return frame if _btc_candidate_covers_range(frame, om.exchange, start_ts, end_ts) else pd.DataFrame()


def _requires_btc_collateral(config):
    """Only a BTC-funded wallet needs BTC prices to simulate USD trading."""
    return config.get("backtest", {}).get("btc_collateral_target_ratio", 0.0) > 0.0


def _unavailable_btc_prices(n_steps):
    """Explicit absence, never a fabricated or future-filled conversion rate."""
    return np.full(n_steps, np.nan, dtype=np.float64)


def _align_btc_prices(frame, timestamps):
    prices = (
        frame.set_index("timestamp")["close"]
        .reindex(timestamps, method="ffill")
        .to_numpy(dtype=np.float64)
    )
    if not np.isfinite(prices).all() or np.any(prices <= 0.0):
        raise HlcvsDataIntegrityError("Invalid BTC/USD prices within the prepared range")
    return prices


@simulation_data_scope
async def prepare_hlcvs(
    config: dict,
    exchange: str,
    *,
    force_refetch_gaps: bool = False,
    skip_v2_local: bool = False,
):
    if _has_explicit_ohlcv_source_dir(config):
        skip_v2_local = True
    if not skip_v2_local:
        try:
            local_v2 = await try_prepare_hlcvs_v2_local(
                config, exchange, force_refetch_gaps=force_refetch_gaps
            )
        except Exception as e:
            raise ValueError(f"{exchange} deterministic HLCV materialization failed: {e}") from e
        if local_v2 is not None:
            return local_v2
        logging.info("[%s] local v2 HLCV preparation unavailable; using direct fetch path", exchange)

    coins = effective_backtest_data_coins(config)
    orig_coins = list(coins)
    exchange = to_ccxt_exchange_id(exchange)
    requested_start_date = require_config_value(config, "backtest.start_date")
    requested_start_ts = int(date_to_ts(requested_start_date))
    end_date = format_end_date(require_config_value(config, "backtest.end_date"))
    end_ts = int(date_to_ts(end_date))

    warmup_minutes = compute_backtest_warmup_minutes(config)
    minute_ms = 60_000
    warmup_ms = warmup_minutes * minute_ms
    effective_start_ts = max(0, requested_start_ts - warmup_ms)
    effective_start_ts = (effective_start_ts // minute_ms) * minute_ms
    effective_start_date = ts_to_date(effective_start_ts)

    if warmup_minutes > 0:
        logging.info(
            f"{exchange} applying warmup: {warmup_minutes} minutes -> fetch start {effective_start_date}, "
            f"requested start {requested_start_date}"
        )

    om = HLCVManager(
        exchange,
        effective_start_date,
        end_date,
        gap_tolerance_ohlcvs_minutes=require_config_value(
            config, "backtest.gap_tolerance_ohlcvs_minutes"
        ),
        cm_debug_level=int(config.get("backtest", {}).get("cm_debug_level", 0) or 0),
        cm_progress_log_interval_seconds=float(
            config.get("backtest", {}).get("cm_progress_log_interval_seconds", 10.0) or 10.0
        ),
        force_refetch_gaps=force_refetch_gaps,
        ohlcv_source_dir=config.get("backtest", {}).get("ohlcv_source_dir"),
    )

    try:
        mss, timestamps, prepared_hlcvs = await prepare_hlcvs_internal(
            config,
            coins,
            exchange,
            effective_start_ts,
            requested_start_ts,
            end_ts,
            om,
        )

        btc_start_ts, btc_end_ts = int(timestamps[0]), int(timestamps[-1])
        btc_df = await _try_direct_btc_candidate(om, btc_start_ts, btc_end_ts)
        btc_source_exchange = exchange

        if btc_df.empty and exchange != "binanceusdm":
            logging.warning(
                "BTC/USD coverage unavailable on %s, retrying with binanceusdm",
                exchange,
            )
            btc_fallback_om = HLCVManager(
                "binanceusdm",
                effective_start_date,
                end_date,
                gap_tolerance_ohlcvs_minutes=require_config_value(
                    config, "backtest.gap_tolerance_ohlcvs_minutes"
                ),
            )
            if is_offline():
                btc_fallback_om.ohlcv_source_dir = config.get("backtest", {}).get("ohlcv_source_dir")
            try:
                btc_df = await _try_direct_btc_candidate(btc_fallback_om, btc_start_ts, btc_end_ts)
                if not btc_df.empty:
                    btc_source_exchange = "binanceusdm"
            finally:
                await btc_fallback_om.aclose()
                if btc_fallback_om.cc:
                    await btc_fallback_om.cc.close()

        if btc_df.empty and _requires_btc_collateral(config):
            require_online(
                f"BTC benchmark {ts_to_date(int(timestamps[0]))}..{ts_to_date(int(timestamps[-1]))} "
                f"on {exchange} and binanceusdm; cache=caches/ohlcvs or backtest.ohlcv_source_dir"
            )
            raise ValueError(
                f"Failed to fetch BTC/USD prices from {exchange} (and binanceusdm fallback)"
            )

        if btc_df.empty:
            btc_source_exchange = None
            btc_usd_prices = _unavailable_btc_prices(len(timestamps))
        else:
            logging.info("using BTC/USD benchmark source: %s", btc_source_exchange)
            btc_usd_prices = _align_btc_prices(btc_df, timestamps)

        warmup_provided = max(0, int(max(0, requested_start_ts - int(timestamps[0])) // minute_ms))
        candidate_report = mss.pop("__candidate_report__", [])
        mss["__meta__"] = {
            "requested_start_ts": int(requested_start_ts),
            "requested_start_date": ts_to_date(requested_start_ts),
            "effective_start_ts": int(timestamps[0]),
            "effective_start_date": ts_to_date(int(timestamps[0])),
            "warmup_minutes_requested": int(warmup_minutes),
            "warmup_minutes_provided": int(warmup_provided),
            "btc_source_exchange": btc_source_exchange,
            "candidate_report": candidate_report,
        }

        if isinstance(prepared_hlcvs, dict):
            coins_sorted = sorted([coin for coin in mss.keys() if not coin.startswith("__")])
            synthetic_gap_tradable_coins = _external_stock_perp_gap_coins(
                config, to_standard_exchange_name(exchange), coins_sorted
            )
            handle = materialize_frames(
                output_root=Path("caches") / "ohlcvs" / "materialized",
                exchange=to_standard_exchange_name(exchange),
                coins=coins_sorted,
                timestamps=timestamps,
                aligned_values_by_coin=prepared_hlcvs,
                btc_usd_prices=btc_usd_prices,
                mss={coin: mss[coin] for coin in coins_sorted},
                run_id=f"{to_standard_exchange_name(exchange)}_{uuid4().hex[:12]}",
                synthetic_gap_tradable_coins=synthetic_gap_tradable_coins,
            )
            enriched_mss = handle.mss
            enriched_mss["__meta__"] = mss["__meta__"]
            return (
                enriched_mss,
                handle.open_timestamps(),
                handle.open_hlcvs(),
                handle.open_btc_usd_prices(),
            )

        return mss, timestamps, prepared_hlcvs, btc_usd_prices
    finally:
        await om.aclose()
        if om.cc:
            await om.cc.close()


@simulation_data_scope
async def try_prepare_hlcvs_v2_local(
    config: dict, exchange: str, *, force_refetch_gaps: bool = False
) -> Optional[tuple[dict, np.ndarray, np.memmap, np.memmap]]:
    if exchange == "combined":
        return None


    coins = effective_backtest_data_coins(config)
    if any(coin.startswith("xyz:") for coin in coins):
        return None

    exchange = to_ccxt_exchange_id(exchange)
    store_exchange = to_standard_exchange_name(exchange)
    requested_start_date = require_config_value(config, "backtest.start_date")
    requested_start_ts = int(date_to_ts(requested_start_date))
    end_date = format_end_date(require_config_value(config, "backtest.end_date"))
    end_ts = int(date_to_ts(end_date))
    warmup_minutes = compute_backtest_warmup_minutes(config)
    minute_ms = 60_000
    warmup_ms = warmup_minutes * minute_ms
    effective_start_ts = max(0, requested_start_ts - warmup_ms)
    effective_start_ts = (effective_start_ts // minute_ms) * minute_ms
    effective_start_date = ts_to_date(effective_start_ts)
    logging.info(
        "[%s] starting local v2 HLCV preparation for %d candidate coins (%s -> %s)",
        exchange,
        len(coins),
        effective_start_date,
        end_date,
    )

    om = HLCVManager(
        exchange,
        effective_start_date,
        end_date,
        gap_tolerance_ohlcvs_minutes=require_config_value(
            config, "backtest.gap_tolerance_ohlcvs_minutes"
        ),
        cm_debug_level=int(config.get("backtest", {}).get("cm_debug_level", 0) or 0),
        cm_progress_log_interval_seconds=float(
            config.get("backtest", {}).get("cm_progress_log_interval_seconds", 10.0) or 10.0
        ),
        force_refetch_gaps=force_refetch_gaps,
        ohlcv_source_dir=config.get("backtest", {}).get("ohlcv_source_dir"),
    )

    try:
        await om.load_markets()
        catalog = OhlcvCatalog(Path("caches") / "ohlcvs" / "catalog.sqlite")
        store = OhlcvStore(Path("caches") / "ohlcvs", catalog)
        mss = {}
        coin_symbols = {}
        coin_source_windows = {}
        global_start_ts = None

        for coin in coins:
            if not om.has_coin(coin):
                logging.info("[%s] v2 local skip missing coin %s", exchange, coin)
                continue
            # Cached first observations may reflect retention, not inception.
            # Preserve the authored request until source-bound range validation.
            adjusted_start_ts = int(effective_start_ts)

            symbol = om.get_symbol(coin)
            rng = await _resolve_v2_store_range(
                om=om,
                catalog=catalog,
                store=store,
                exchange=store_exchange,
                coin=coin,
                symbol=symbol,
                start_ts=adjusted_start_ts,
                end_ts=end_ts,
                allow_remote_fetch=not is_offline(),
                local_hit_log_label="v2 local hit",
                remote_fetch_log_label="v2 local fetching missing range",
            )
            if rng is None:
                logging.info("[%s] v2 local incomplete local range for %s; falling back", exchange, coin)
                return None

            coin_symbols[coin] = symbol
            coin_source_windows[coin] = (int(rng.timestamps[0]), int(rng.timestamps[-1]))
            mss[coin] = om.get_market_specific_settings(coin)
            global_start_ts = adjusted_start_ts if global_start_ts is None else min(global_start_ts, adjusted_start_ts)

        if not coin_symbols:
            return None

        btc_candidates = [(store_exchange, om)]
        if store_exchange != "binance":
            btc_candidates.append(("binance", None))

        btc_prices = None
        btc_source_exchange = None
        for btc_exchange, btc_om in btc_candidates:
            owned_om = btc_om is None
            if owned_om:
                btc_om = HLCVManager(
                    btc_exchange,
                    ts_to_date(global_start_ts),
                    end_date,
                    gap_tolerance_ohlcvs_minutes=require_config_value(
                        config, "backtest.gap_tolerance_ohlcvs_minutes"
                    ),
                )
            try:
                if owned_om:
                    await btc_om.load_markets()
                if not btc_om.has_coin("BTC"):
                    continue
                btc_symbol = btc_om.get_symbol("BTC")
                btc_rng = await _resolve_v2_store_range(
                    om=btc_om,
                    catalog=catalog,
                    store=store,
                    exchange=btc_exchange,
                    coin="BTC",
                    symbol=btc_symbol,
                    start_ts=global_start_ts,
                    end_ts=end_ts,
                    allow_remote_fetch=not is_offline(),
                    local_hit_log_label="v2 local BTC hit",
                    remote_fetch_log_label="v2 local fetching missing BTC range",
                )
                if btc_rng is None:
                    continue
                btc_df, _btc_gap_count = _dense_hlcv_frame_from_sparse_v2_range(btc_rng)
                if not _btc_candidate_covers_range(
                    btc_df, btc_exchange, global_start_ts, end_ts
                ):
                    continue
                # Align only observed rows: tolerated internal gaps may carry the
                # previous close, but missing edges must try the next candidate.
                btc_df = btc_df.loc[btc_df["valid"].eq(True)]
                btc_prices = _align_btc_prices(
                    btc_df, np.arange(global_start_ts, end_ts + minute_ms, minute_ms)
                )
                btc_source_exchange = btc_exchange
                break
            except OfflineDataError as exc:
                logging.info("[offline] BTC candidate unavailable on %s: %s", btc_exchange, exc)
            finally:
                if owned_om:
                    await btc_om.aclose()
                    if btc_om.cc:
                        await btc_om.cc.close()

        if btc_prices is None:
            if _requires_btc_collateral(config):
                require_online(
                    f"BTC benchmark {ts_to_date(global_start_ts)}..{ts_to_date(end_ts)} "
                    f"on {[ex for ex, _ in btc_candidates]}; cache=caches/ohlcvs"
                )
                return None
            btc_prices = _unavailable_btc_prices((end_ts - global_start_ts) // minute_ms + 1)

        run_id = f"{store_exchange}_{uuid4().hex[:12]}"
        synthetic_gap_tradable_coins = _external_stock_perp_gap_coins(
            config, store_exchange, coin_symbols
        )
        handle = BacktestDatasetMaterializer(
            store, Path("caches") / "ohlcvs" / "materialized"
        ).materialize(
            exchange=store_exchange,
            coins=sorted(coin_symbols),
            symbols_by_coin=coin_symbols,
            source_windows_by_coin={
                coin: coin_source_windows[coin] for coin in sorted(coin_symbols)
            },
            start_ts=int(global_start_ts),
            end_ts=int(end_ts),
            btc_usd_prices=btc_prices,
            mss={coin: mss[coin] for coin in sorted(coin_symbols)},
            run_id=run_id,
            fill_edge_gaps=True,
            synthetic_gap_tradable_coins=synthetic_gap_tradable_coins,
        )
        enriched_mss = handle.mss
        warmup_provided = max(0, int(max(0, requested_start_ts - int(global_start_ts)) // minute_ms))
        enriched_mss["__meta__"] = {
            "requested_start_ts": int(requested_start_ts),
            "requested_start_date": ts_to_date(requested_start_ts),
            "effective_start_ts": int(global_start_ts),
            "effective_start_date": ts_to_date(int(global_start_ts)),
            "warmup_minutes_requested": int(warmup_minutes),
            "warmup_minutes_provided": int(warmup_provided),
            "btc_source_exchange": btc_source_exchange,
        }
        logging.info(
            "[%s] prepared HLCVs from local v2 store for %d coins (%s -> %s)",
            exchange,
            len(coin_symbols),
            ts_to_date(int(global_start_ts)),
            ts_to_date(int(end_ts)),
        )
        return enriched_mss, handle.open_timestamps(), handle.open_hlcvs(), handle.open_btc_usd_prices()
    finally:
        await om.aclose()
        if om.cc:
            await om.cc.close()


async def _resolve_v2_store_range(**kwargs):
    if is_offline():
        kwargs["allow_remote_fetch"] = False
        kwargs["allow_partial_window"] = False
    rng = await _resolve_v2_store_range_impl(**kwargs)
    exchange, symbol = kwargs["exchange"], kwargs["symbol"]
    start, end = kwargs["start_ts"], kwargs["end_ts"]
    if not is_offline():
        if rng is None or not rng.valid.any():
            return None
        first_valid = int(rng.timestamps[int(np.flatnonzero(rng.valid)[0])])
        if first_valid > start:
            # Validate the original source prefix, not a later window selected
            # by the existing internal-gap coverage policy.
            source_first = first_valid
            source_control = rng.values[int(np.flatnonzero(rng.valid)[0])]
            if int(rng.timestamps[0]) > start:
                earlier = kwargs["store"].read_range(exchange, "1m", symbol, start, first_valid - 60_000)
                earlier_valid = np.flatnonzero(earlier.valid)
                if earlier_valid.size:
                    source_first = int(earlier.timestamps[int(earlier_valid[0])])
                    source_control = earlier.values[int(earlier_valid[0])]
            if source_first == start:
                return rng
            proven_end = _confirmed_catalog_prefix_end(
                kwargs["catalog"], exchange, symbol, start, source_first - 60_000,
                om=kwargs["om"], coin=kwargs["coin"], control_values=source_control,
                allow_remote_fetch=kwargs["allow_remote_fetch"],
            )
            if proven_end != source_first:
                evidence = await _collect_first_timestamp_evidence(
                    om=kwargs["om"], exchange=exchange, coin=kwargs["coin"], symbol=symbol,
                )
                listing = _source_history_boundary(evidence)
                if listing is None or source_first != listing // 60_000 * 60_000:
                    verified = kwargs["allow_remote_fetch"] and await _verify_source_leading_unavailable(
                        om=kwargs["om"], catalog=kwargs["catalog"], store=kwargs["store"],
                        exchange=exchange, coin=kwargs["coin"], symbol=symbol,
                        start_ts=start, first_valid_ts=source_first,
                        control_values=source_control,
                    )
                    if verified == "repaired":
                        return await _resolve_v2_store_range(**kwargs)
                    if verified == "verified":
                        return rng
                    logging.warning("[%s] unverified leading history for %s; unavailable",
                                    exchange, symbol)
                    return None
                kwargs["catalog"].mark_gap(
                    exchange=exchange, timeframe="1m", symbol=symbol, start_ts=start,
                    end_ts=source_first - 60_000, reason="pre_inception", persistent=True,
                    retry_count=0, note="verified_source_history_boundary_v2",
                )
        return rng
    if rng is None:
        raise OfflineDataError(
            f"Offline candles unavailable: {exchange}/{kwargs['coin']} ({symbol}) "
            f"{ts_to_date(start)}..{ts_to_date(end)} including warmup; cache=caches/ohlcvs. "
            "Refresh/copy this range from a connected host."
        )
    omitted_edges = []
    valid_indices = np.flatnonzero(rng.valid)
    first_valid = int(rng.timestamps[int(valid_indices[0])])
    last_valid = int(rng.timestamps[int(valid_indices[-1])])
    if first_valid > start:
        omitted_edges.append((start, first_valid - 60_000, "pre_inception"))
    if last_valid < end:
        omitted_edges.append((last_valid + 60_000, end, "trailing_unavailable"))
    for left, right, reason in omitted_edges:
        if reason == "pre_inception" and _confirmed_catalog_prefix_end(
            kwargs["catalog"], exchange, symbol, left, right,
            om=kwargs["om"], coin=kwargs["coin"], control_values=rng.values[int(valid_indices[0])],
            allow_remote_fetch=False,
        ) == right + 60_000:
            continue
        cursor = left
        gaps = kwargs["catalog"].get_persistent_gaps(exchange, "1m", symbol, left, right)
        for gap in sorted(gaps, key=lambda g: g.start_ts):
            proven = reason != "pre_inception" or _pre_inception_gap_confirms_discovered_boundary(gap)
            if gap.reason == reason and proven and int(gap.start_ts) <= cursor:
                cursor = max(cursor, int(gap.end_ts) + 60_000)
        if cursor <= right or (reason == "pre_inception" and cursor != right + 60_000):
            raise OfflineDataError(
                f"Unverified offline candle boundary: {exchange}/{kwargs['coin']} "
                f"{ts_to_date(left)}..{ts_to_date(right)}; cache=caches/ohlcvs. "
                "Refresh/copy candles and coverage catalog from a connected host."
            )
    record_range(exchange, symbol, start, end, rng)
    return rng


async def _resolve_v2_store_range_impl(
    *,
    om: HLCVManager,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    exchange: str,
    coin: str,
    symbol: str,
    start_ts: int,
    end_ts: int,
    allow_remote_fetch: bool,
    allow_partial_window: bool = False,
    local_hit_log_label: str,
    remote_fetch_log_label: str,
):
    plan = plan_local_symbol_range(
        catalog=catalog,
        exchange=exchange,
        timeframe="1m",
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
    )
    rng = await _read_v2_range_repairing_corrupt_chunk(
        om=om,
        catalog=catalog,
        store=store,
        exchange=exchange,
        coin=coin,
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
        allow_remote_fetch=allow_remote_fetch,
    )
    if rng is None:
        return None
    if rng.valid.all():
        logging.info(
            "[%s] %s for %s (%s -> %s)",
            exchange,
            local_hit_log_label,
            coin,
            ts_to_date(start_ts),
            ts_to_date(end_ts),
        )
        return rng
    invalid_windows = (
        _iter_invalid_windows(rng.timestamps, rng.valid)
        if rng.valid.any()
        else [(int(start_ts), int(end_ts))]
    )

    async def refresh_after_unconfirmed_tail_retry(
        current_rng, current_plan, *, retry_results_out=None, raise_on_malformed: bool = True
    ):
        current_invalid_windows = (
            _iter_invalid_windows(current_rng.timestamps, current_rng.valid)
            if current_rng.valid.any()
            else [(int(start_ts), int(end_ts))]
        )
        local_results: list[V2FetchResult] = []
        next_rng, next_plan, next_invalid_windows, blocked = (
            await _retry_unconfirmed_short_tail_range(
                om=om, catalog=catalog, store=store, exchange=exchange, coin=coin, symbol=symbol,
                start_ts=start_ts, end_ts=end_ts, allow_remote_fetch=allow_remote_fetch,
                rng=current_rng, plan=current_plan, invalid_windows=current_invalid_windows,
                retry_results_out=local_results,
            )
        )
        if retry_results_out is not None:
            retry_results_out.extend(local_results)
        if raise_on_malformed and blocked:
            _raise_if_malformed_v2_fetch_results(
                local_results, exchange=exchange, coin=coin, symbol=symbol,
                start_ts=start_ts, end_ts=end_ts, context="v2 trailing tail confirmation",
            )
        return next_rng, next_plan, next_invalid_windows, blocked

    rng, plan, invalid_windows, blocked_by_unconfirmed_tail = (
        await refresh_after_unconfirmed_tail_retry(rng, plan)
    )
    if blocked_by_unconfirmed_tail:
        return None
    if rng.valid.all():
        return rng

    async def resolve_single_leading_prefix(current_rng):
        if not _has_single_leading_invalid_prefix(current_rng):
            return False, None
        first_valid_ts = int(current_rng.timestamps[int(np.flatnonzero(current_rng.valid)[0])])
        proven_end = _confirmed_catalog_prefix_end(
            catalog, exchange, symbol, int(start_ts), first_valid_ts - 60_000,
            om=om, coin=coin, control_values=current_rng.values[int(np.flatnonzero(current_rng.valid)[0])],
            allow_remote_fetch=allow_remote_fetch,
        )
        if proven_end == first_valid_ts:
            # Current proof already binds this exact source/range. Reusing it
            # does not require a new metadata request or a new birthdate guess.
            return True, _extract_single_valid_window(current_rng)
        if is_offline():
            # Preserve legacy evidence bytes. Offline reuse consumes a prior
            # versioned verification; it does not upgrade observation-only notes.
            return True, None
        first_ts_evidence = await _collect_first_timestamp_evidence(
            om=om, exchange=exchange, coin=coin, symbol=symbol
        )
        authoritative_rng = _extract_authoritative_pre_inception_window(
            current_rng, first_ts_evidence
        )
        if authoritative_rng is not None:
            prefix_end_ts = int(authoritative_rng.timestamps[0]) - 60_000
            if prefix_end_ts >= int(start_ts):
                catalog.clear_gap_range(
                    exchange=exchange,
                    timeframe="1m",
                    symbol=symbol,
                    start_ts=int(start_ts),
                    end_ts=int(end_ts),
                    reason="pre_inception",
                )
                catalog.mark_gap(
                    exchange=exchange,
                    timeframe="1m",
                    symbol=symbol,
                    start_ts=int(start_ts),
                    end_ts=prefix_end_ts,
                    reason="pre_inception",
                    persistent=True,
                    retry_count=0,
                    note="verified_source_history_boundary_v2",
                )
            logging.info(
                "[%s] using authoritative pre-inception boundary for %s (%s -> %s)",
                exchange,
                coin,
                ts_to_date(int(authoritative_rng.timestamps[0])),
                ts_to_date(int(authoritative_rng.timestamps[-1])),
            )
            return True, authoritative_rng
        leading_result = allow_remote_fetch and await _verify_source_leading_unavailable(
            om=om, catalog=catalog, store=store, exchange=exchange, coin=coin, symbol=symbol,
            start_ts=start_ts, first_valid_ts=first_valid_ts,
            control_values=current_rng.values[int(np.flatnonzero(current_rng.valid)[0])],
        )
        if leading_result == "repaired":
            return True, await _resolve_v2_store_range_impl(
                om=om, catalog=catalog, store=store, exchange=exchange, coin=coin, symbol=symbol,
                start_ts=start_ts, end_ts=end_ts, allow_remote_fetch=allow_remote_fetch,
                allow_partial_window=allow_partial_window, local_hit_log_label=local_hit_log_label,
                remote_fetch_log_label=remote_fetch_log_label,
            )
        if leading_result == "verified":
            return True, _extract_single_valid_window(current_rng)
        return False, None

    handled_leading_prefix, leading_prefix_rng = await resolve_single_leading_prefix(rng)
    if handled_leading_prefix:
        return leading_prefix_rng
    if _range_has_tolerable_internal_sparse_gaps(
        rng, getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)
    ) and not _persistent_gaps_overlap_windows(plan.persistent_gaps, invalid_windows):
        logging.info(
            "[%s] %s sparse-valid for %s (%s -> %s)",
            exchange,
            local_hit_log_label,
            coin,
            ts_to_date(start_ts),
            ts_to_date(end_ts),
        )
        return rng
    overlapping_persistent_gaps = _persistent_gaps_overlapping_windows(
        plan.persistent_gaps, invalid_windows
    )
    uncovered_windows = (
        _uncovered_invalid_windows(overlapping_persistent_gaps, invalid_windows)
        if overlapping_persistent_gaps
        else invalid_windows
    )
    defer_to_pre_inception_branch = (
        bool(overlapping_persistent_gaps)
        and all(str(gap.reason) == "pre_inception" for gap in overlapping_persistent_gaps)
        and not _pre_inception_gaps_confirm_discovered_boundary(overlapping_persistent_gaps)
        and any(_gap_retry_due(gap, om) for gap in overlapping_persistent_gaps)
        and (not rng.valid.any() or not uncovered_windows)
    )
    targeted_fetch_windows = (
        _build_targeted_fetch_windows(overlapping_persistent_gaps, invalid_windows, om)
        if overlapping_persistent_gaps and not defer_to_pre_inception_branch
        else []
    )
    retried_persistent_gaps = False
    if (
        overlapping_persistent_gaps
        and allow_remote_fetch
        and targeted_fetch_windows
        and not defer_to_pre_inception_branch
    ):
        attempted_windows = list(targeted_fetch_windows)
        retried_persistent_gaps = any(
            str(gap.reason) != "pre_inception" and _gap_retry_due(gap, om)
            for gap in overlapping_persistent_gaps
        )
        logging.info(
            "[%s] %s for %s: %d targeted invalid local window(s) within %s -> %s",
            exchange, remote_fetch_log_label, coin, len(attempted_windows),
            ts_to_date(start_ts), ts_to_date(end_ts),
        )
        pre_targeted_valid = np.asarray(rng.valid, dtype=np.bool_).copy()
        targeted_window_results: list[tuple[tuple[int, int], V2FetchResult]] = []
        targeted_results = await _fetch_invalid_windows_results_or_legacy(
            om=om, catalog=catalog, store=store, exchange=exchange, coin=coin, symbol=symbol,
            timestamps=rng.timestamps, valid=rng.valid,
            target_windows=attempted_windows, window_results_out=targeted_window_results,
        )
        plan = plan_local_symbol_range(
            catalog=catalog, exchange=exchange, timeframe="1m", symbol=symbol,
            start_ts=start_ts, end_ts=end_ts,
        )
        rng = await _read_v2_range_repairing_corrupt_chunk(
            om=om, catalog=catalog, store=store, exchange=exchange, coin=coin, symbol=symbol,
            start_ts=start_ts, end_ts=end_ts, allow_remote_fetch=allow_remote_fetch,
        )
        if rng is None:
            return None
        if rng.valid.all():
            logging.info(
                "[%s] %s for %s after targeted fetch (%s -> %s)",
                exchange, local_hit_log_label, coin, ts_to_date(start_ts), ts_to_date(end_ts),
            )
            return rng
        tail_confirm_results: list[V2FetchResult] = []
        rng, plan, invalid_windows, blocked_by_unconfirmed_tail = (
            await refresh_after_unconfirmed_tail_retry(
                rng, plan, retry_results_out=tail_confirm_results, raise_on_malformed=False
            )
        )
        _raise_if_malformed_v2_fetch_results(
            list(targeted_results) + list(tail_confirm_results),
            exchange=exchange, coin=coin, symbol=symbol,
            start_ts=start_ts, end_ts=end_ts, context="targeted v2 fetch",
        )
        if blocked_by_unconfirmed_tail:
            return None
        if rng.valid.all():
            return rng
        if not np.array_equal(rng.valid, pre_targeted_valid):
            handled_leading_prefix, leading_prefix_rng = await resolve_single_leading_prefix(rng)
            if handled_leading_prefix:
                return leading_prefix_rng
        if _range_has_tolerable_internal_sparse_gaps(
            rng, getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)
        ) and not _persistent_gaps_overlap_windows(plan.persistent_gaps, invalid_windows):
            logging.info(
                "[%s] %s sparse-valid for %s after targeted fetch (%s -> %s)",
                exchange, local_hit_log_label, coin, ts_to_date(start_ts), ts_to_date(end_ts),
            )
            return rng
        overlapping_persistent_gaps = _persistent_gaps_overlapping_windows(
            plan.persistent_gaps, invalid_windows
        )
        if _persist_confirmed_short_gaps(
            catalog=catalog, exchange=exchange, symbol=symbol, om=om,
            start_ts=start_ts, end_ts=end_ts, rng=rng, invalid_windows=invalid_windows,
            overlapping_persistent_gaps=overlapping_persistent_gaps,
            attempted_windows=attempted_windows, targeted_results=targeted_results,
            targeted_window_results=targeted_window_results,
        ):
            plan = plan_local_symbol_range(
                catalog=catalog, exchange=exchange, timeframe="1m", symbol=symbol,
                start_ts=start_ts, end_ts=end_ts,
            )
            overlapping_persistent_gaps = _persistent_gaps_overlapping_windows(
                plan.persistent_gaps, invalid_windows
            )
        uncovered_windows = (
            _uncovered_invalid_windows(overlapping_persistent_gaps, invalid_windows)
            if overlapping_persistent_gaps
            else invalid_windows
        )
    if overlapping_persistent_gaps:
        if all(str(gap.reason) == "pre_inception" for gap in overlapping_persistent_gaps):
            partial_rng = (
                _extract_single_valid_window(rng)
                if not uncovered_windows
                and _has_single_leading_invalid_prefix(rng)
                and _pre_inception_gaps_confirm_discovered_boundary(overlapping_persistent_gaps)
                and _confirmed_catalog_prefix_end(
                    catalog, exchange, symbol, int(start_ts), int(end_ts), om=om, coin=coin,
                    allow_remote_fetch=allow_remote_fetch,
                ) == int(rng.timestamps[int(np.flatnonzero(rng.valid)[0])])
                else None
            )
            if partial_rng is not None:
                logging.info(
                    "[%s] using confirmed v2 pre-inception boundary for %s (%s -> %s)",
                    exchange,
                    coin,
                    ts_to_date(int(partial_rng.timestamps[0])),
                    ts_to_date(int(partial_rng.timestamps[-1])),
                )
                return partial_rng
            first_ts_evidence = await _collect_first_timestamp_evidence(
                om=om, exchange=exchange, coin=coin, symbol=symbol
            )
            retryable_pre_inception_gaps = [
                gap for gap in overlapping_persistent_gaps if _gap_retry_due(gap, om)
            ]
            if (
                allow_remote_fetch
                and retryable_pre_inception_gaps
                and (
                    _pre_inception_gaps_are_stale(overlapping_persistent_gaps, first_ts_evidence)
                    or _source_history_boundary(first_ts_evidence) is not None
                )
            ):
                logging.info(
                    "[%s] retrying stale pre-inception v2 gap(s) for %s (%s -> %s); evidence=%s",
                    exchange,
                    coin,
                    ts_to_date(start_ts),
                    ts_to_date(end_ts),
                    _format_first_timestamp_evidence(first_ts_evidence),
                )
                fetch_results = await _fetch_invalid_windows_into_v2_store_results(
                    om=om,
                    catalog=catalog,
                    store=store,
                    exchange=exchange,
                    coin=coin,
                    symbol=symbol,
                    timestamps=rng.timestamps,
                    valid=rng.valid,
                    allow_pre_inception_prefix=True,
                )
                if any(result.ok for result in fetch_results):
                    for result in fetch_results:
                        if not result.ok or result.first_ts is None or result.last_ts is None:
                            continue
                        clear_start_ts = (
                            start_ts
                            if result.reason == "pre_inception_boundary"
                            else int(result.first_ts)
                        )
                        catalog.clear_gap_range(
                            exchange=exchange,
                            timeframe="1m",
                            symbol=symbol,
                            start_ts=clear_start_ts,
                            end_ts=int(result.last_ts),
                            reason="pre_inception",
                        )
                        if result.reason == "pre_inception_boundary":
                            catalog.mark_gap(
                                exchange=exchange,
                                timeframe="1m",
                                symbol=symbol,
                                start_ts=start_ts,
                                end_ts=int(result.first_ts) - 60_000,
                                reason="pre_inception",
                                persistent=True,
                                retry_count=0,
                                note="corroborated_source_history_boundary_v2",
                            )
                    rng = await _read_v2_range_repairing_corrupt_chunk(
                        om=om,
                        catalog=catalog,
                        store=store,
                        exchange=exchange,
                        coin=coin,
                        symbol=symbol,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        allow_remote_fetch=allow_remote_fetch,
                    )
                    if rng is None:
                        return None
                    if rng.valid.all():
                        logging.info(
                            "[%s] %s for %s after stale pre-inception repair (%s -> %s)",
                            exchange,
                            local_hit_log_label,
                            coin,
                            ts_to_date(start_ts),
                            ts_to_date(end_ts),
                        )
                        return rng
                    invalid_windows = (
                        _iter_invalid_windows(rng.timestamps, rng.valid)
                        if rng.valid.any()
                        else [(int(start_ts), int(end_ts))]
                    )
                    rng, plan, invalid_windows, blocked_by_unconfirmed_tail = (
                        await refresh_after_unconfirmed_tail_retry(rng, plan)
                    )
                    if blocked_by_unconfirmed_tail:
                        return None
                    if rng.valid.all():
                        return rng
                    remaining_persistent_gaps = _persistent_gaps_overlapping_windows(
                        catalog.get_persistent_gaps(
                            exchange, "1m", symbol, int(start_ts), int(end_ts)
                        ),
                        invalid_windows,
                    )
                    if _range_has_tolerable_internal_sparse_gaps(
                        rng, getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)
                    ) and not remaining_persistent_gaps:
                        logging.info(
                            "[%s] %s sparse-valid for %s after stale pre-inception repair (%s -> %s)",
                            exchange,
                            local_hit_log_label,
                            coin,
                            ts_to_date(start_ts),
                            ts_to_date(end_ts),
                        )
                        return rng
                    if any(result.reason == "pre_inception_boundary" for result in fetch_results):
                        partial_rng = _extract_valid_suffix_window(rng)
                        if partial_rng is not None:
                            logging.info(
                                "[%s] using discovered v2 pre-inception boundary for %s (%s -> %s)",
                                exchange,
                                coin,
                                ts_to_date(int(partial_rng.timestamps[0])),
                                ts_to_date(int(partial_rng.timestamps[-1])),
                            )
                            return partial_rng
                    overlapping_persistent_gaps = remaining_persistent_gaps
                # A successful empty repair says only this source's required
                # history is unavailable. Malformed result classifications keep
                # their fatal error path and must not become source fallback.
                failure_type = (
                    SourceHistoryUnavailable
                    if fetch_results and all(result.ok or result.reason == "empty"
                                             for result in fetch_results)
                    else ValueError
                )
                raise failure_type(
                    _format_stale_pre_inception_failure(
                        catalog=catalog,
                        exchange=exchange,
                        coin=coin,
                        symbol=symbol,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        invalid_windows=invalid_windows,
                        gaps=overlapping_persistent_gaps,
                        first_ts_evidence=first_ts_evidence,
                    )
                )
            return None
        retryable_persistent_gaps = [
            gap
            for gap in overlapping_persistent_gaps
            if str(gap.reason) != "pre_inception" and _gap_retry_due(gap, om)
        ]
        if allow_remote_fetch and retryable_persistent_gaps and not retried_persistent_gaps:
            logging.info(
                "[%s] retrying %d persistent v2 gap window(s) for %s (%s -> %s)",
                exchange,
                len(invalid_windows),
                coin,
                ts_to_date(start_ts),
                ts_to_date(end_ts),
            )
            retry_results = await _fetch_invalid_windows_results_or_legacy(
                om=om,
                catalog=catalog,
                store=store,
                exchange=exchange,
                coin=coin,
                symbol=symbol,
                timestamps=rng.timestamps,
                valid=rng.valid,
            )
            _raise_if_malformed_v2_fetch_results(
                retry_results,
                exchange=exchange,
                coin=coin,
                symbol=symbol,
                start_ts=start_ts,
                end_ts=end_ts,
                context="persistent-gap v2 retry",
            )
            plan = plan_local_symbol_range(
                catalog=catalog,
                exchange=exchange,
                timeframe="1m",
                symbol=symbol,
                start_ts=start_ts,
                end_ts=end_ts,
            )
            rng = await _read_v2_range_repairing_corrupt_chunk(
                om=om,
                catalog=catalog,
                store=store,
                exchange=exchange,
                coin=coin,
                symbol=symbol,
                start_ts=start_ts,
                end_ts=end_ts,
                allow_remote_fetch=allow_remote_fetch,
            )
            if rng is None:
                return None
            if rng.valid.all():
                return rng
            invalid_windows = (
                _iter_invalid_windows(rng.timestamps, rng.valid)
                if rng.valid.any()
                else [(int(start_ts), int(end_ts))]
            )
            rng, plan, invalid_windows, blocked_by_unconfirmed_tail = (
                await refresh_after_unconfirmed_tail_retry(rng, plan)
            )
            if blocked_by_unconfirmed_tail:
                return None
            if rng.valid.all():
                return rng
            if _range_has_tolerable_internal_sparse_gaps(
                rng, getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)
            ) and not _persistent_gaps_overlap_windows(plan.persistent_gaps, invalid_windows):
                return rng
        if _persistent_gaps_overlap_windows(plan.persistent_gaps, invalid_windows):
            partial_rng = _usable_partial_coverage_window(
                rng, getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)
            )
            if partial_rng is not None:
                valid_idx = np.flatnonzero(partial_rng.valid)
                logging.info(
                    "[%s] using verified partial v2 coverage for %s despite known gap(s) (%s -> %s)",
                    exchange,
                    coin,
                    ts_to_date(int(partial_rng.timestamps[int(valid_idx[0])])),
                    ts_to_date(int(partial_rng.timestamps[int(valid_idx[-1])])),
                )
                return partial_rng
            partial_rng = _extract_single_valid_window(rng) if allow_partial_window else None
            if partial_rng is not None:
                logging.info(
                    "[%s] using partial v2 local window for %s despite persistent gap (%s -> %s)",
                    exchange,
                    coin,
                    ts_to_date(int(partial_rng.timestamps[0])),
                    ts_to_date(int(partial_rng.timestamps[-1])),
                )
                return partial_rng
            logging.info(
                "[%s] v2 local blocked by persistent gap for %s (%s -> %s)",
                exchange,
                coin,
                ts_to_date(start_ts),
                ts_to_date(end_ts),
            )
            return None

    if not allow_remote_fetch:
        return None

    if rng.valid.any():
        logging.info(
            "[%s] %s for %s: %d invalid local window(s) within %s -> %s",
            exchange,
            remote_fetch_log_label,
            coin,
            len(invalid_windows),
            ts_to_date(start_ts),
            ts_to_date(end_ts),
        )
        ordinary_fetch_results = await _fetch_invalid_windows_results_or_legacy(
            om=om,
            catalog=catalog,
            store=store,
            exchange=exchange,
            coin=coin,
            symbol=symbol,
            timestamps=rng.timestamps,
            valid=rng.valid,
        )
        _raise_if_malformed_v2_fetch_results(
            ordinary_fetch_results,
            exchange=exchange,
            coin=coin,
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            context="v2 fetch",
        )
        rng = await _read_v2_range_repairing_corrupt_chunk(
            om=om,
            catalog=catalog,
            store=store,
            exchange=exchange,
            coin=coin,
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            allow_remote_fetch=allow_remote_fetch,
        )
        if rng is None:
            return None
        if rng.valid.all():
            logging.info(
                "[%s] %s for %s after targeted fetch (%s -> %s)",
                exchange,
                local_hit_log_label,
                coin,
                ts_to_date(start_ts),
                ts_to_date(end_ts),
            )
            return rng
        rng, plan, invalid_windows, blocked_by_unconfirmed_tail = (
            await refresh_after_unconfirmed_tail_retry(rng, plan)
        )
        if blocked_by_unconfirmed_tail:
            return None
        if rng.valid.all():
            return rng
        if _range_has_tolerable_internal_sparse_gaps(
            rng, getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)
        ):
            logging.info(
                "[%s] %s sparse-valid for %s after targeted fetch (%s -> %s)",
                exchange,
                local_hit_log_label,
                coin,
                ts_to_date(start_ts),
                ts_to_date(end_ts),
            )
            return rng
        partial_rng = _usable_partial_coverage_window(
            rng, getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)
        )
        if partial_rng is not None:
            valid_idx = np.flatnonzero(partial_rng.valid)
            logging.info(
                "[%s] %s partial coverage for %s after targeted fetch (%s -> %s)",
                exchange,
                local_hit_log_label,
                coin,
                ts_to_date(int(partial_rng.timestamps[int(valid_idx[0])])),
                ts_to_date(int(partial_rng.timestamps[int(valid_idx[-1])])),
            )
            return partial_rng
        if allow_partial_window:
            partial_rng = _extract_single_valid_window(rng)
            if partial_rng is not None:
                logging.info(
                    "[%s] using partial v2 local window for %s after targeted fetch (%s -> %s)",
                    exchange,
                    coin,
                    ts_to_date(int(partial_rng.timestamps[0])),
                    ts_to_date(int(partial_rng.timestamps[-1])),
                )
                return partial_rng
        return None

    logging.info(
        "[%s] %s for %s (%s -> %s)",
        exchange,
        remote_fetch_log_label,
        coin,
        ts_to_date(start_ts),
        ts_to_date(end_ts),
    )
    if not await _fetch_coin_range_into_v2_store(
        om=om,
        catalog=catalog,
        store=store,
        exchange=exchange,
        coin=coin,
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
    ):
        return None
    rng = await _read_v2_range_repairing_corrupt_chunk(
        om=om,
        catalog=catalog,
        store=store,
        exchange=exchange,
        coin=coin,
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
        allow_remote_fetch=allow_remote_fetch,
    )
    if rng is None:
        return None
    if not rng.valid.all():
        rng, plan, invalid_windows, blocked_by_unconfirmed_tail = (
            await refresh_after_unconfirmed_tail_retry(rng, plan)
        )
        if blocked_by_unconfirmed_tail:
            return None
        if rng.valid.all():
            return rng
        if _range_has_tolerable_internal_sparse_gaps(
            rng, getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)
        ):
            logging.info(
                "[%s] %s sparse-valid for %s after fetch (%s -> %s)",
                exchange,
                local_hit_log_label,
                coin,
                ts_to_date(start_ts),
                ts_to_date(end_ts),
            )
            return rng
        partial_rng = _usable_partial_coverage_window(
            rng, getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)
        )
        if partial_rng is not None:
            valid_idx = np.flatnonzero(partial_rng.valid)
            logging.info(
                "[%s] %s partial coverage for %s after fetch (%s -> %s)",
                exchange,
                local_hit_log_label,
                coin,
                ts_to_date(int(partial_rng.timestamps[int(valid_idx[0])])),
                ts_to_date(int(partial_rng.timestamps[int(valid_idx[-1])])),
            )
            return partial_rng
        if allow_partial_window:
            partial_rng = _extract_single_valid_window(rng)
            if partial_rng is not None:
                logging.info(
                    "[%s] using partial v2 local window for %s after fetch (%s -> %s)",
                    exchange,
                    coin,
                    ts_to_date(int(partial_rng.timestamps[0])),
                    ts_to_date(int(partial_rng.timestamps[-1])),
                )
                return partial_rng
        logging.info(
            "[%s] v2 store still incomplete for %s after fetch (%s -> %s)",
            exchange,
            coin,
            ts_to_date(start_ts),
            ts_to_date(end_ts),
        )
        return None
    return rng


async def _read_v2_range_repairing_corrupt_chunk(
    *,
    om: HLCVManager,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    exchange: str,
    coin: str,
    symbol: str,
    start_ts: int,
    end_ts: int,
    allow_remote_fetch: bool,
):
    try:
        return store.read_range(exchange, "1m", symbol, start_ts, end_ts)
    except ValueError as exc:
        if not _is_repairable_chunk_integrity_error(exc) or not allow_remote_fetch:
            raise
        corrupt_chunks = []
        for chunk in catalog.list_chunks(exchange, "1m", symbol, start_ts, end_ts):
            try:
                store.verify_chunk_checksum(chunk)
            except ValueError as chunk_exc:
                if not _is_repairable_chunk_integrity_error(chunk_exc):
                    raise
                corrupt_chunks.append((chunk, chunk_exc))
        if not corrupt_chunks:
            raise
        logging.warning(
            "[%s] corrupt v2 chunk(s) for %s; repairing %d chunk(s) from remote before replacing local rows: %s",
            exchange,
            coin,
            len(corrupt_chunks),
            exc,
        )
        for chunk, chunk_exc in corrupt_chunks:
            repair_start_ts = int(chunk.start_ts)
            repair_end_ts = int(chunk.end_ts)
            catalog.mark_gap(
                exchange=exchange,
                timeframe="1m",
                symbol=symbol,
                start_ts=int(chunk.start_ts),
                end_ts=int(chunk.end_ts),
                reason="local_corrupt_chunk",
                persistent=False,
                note=str(chunk_exc),
            )
            repaired = await _fetch_coin_range_into_v2_store(
                om=om,
                catalog=catalog,
                store=store,
                exchange=exchange,
                coin=coin,
                symbol=symbol,
                start_ts=repair_start_ts,
                end_ts=repair_end_ts,
                allow_unbounded_edge_gaps=True,
                clear_valid_range_ms=(repair_start_ts, repair_end_ts),
            )
            if not repaired:
                return None
        return store.read_range(exchange, "1m", symbol, start_ts, end_ts)


def _extract_single_valid_window(rng):
    valid_idx = np.flatnonzero(rng.valid)
    if valid_idx.size == 0:
        return None
    start_idx = int(valid_idx[0])
    end_idx = int(valid_idx[-1])
    if not rng.valid[start_idx : end_idx + 1].all():
        return None
    return type(rng)(
        timestamps=rng.timestamps[start_idx : end_idx + 1].copy(),
        values=rng.values[start_idx : end_idx + 1].copy(),
        valid=np.ones(end_idx - start_idx + 1, dtype=np.bool_),
    )


def _extract_valid_suffix_window(rng):
    valid_idx = np.flatnonzero(rng.valid)
    if valid_idx.size == 0:
        return None
    start_idx = int(valid_idx[0])
    end_idx = int(valid_idx[-1])
    if end_idx != len(rng.valid) - 1:
        return None
    return type(rng)(
        timestamps=rng.timestamps[start_idx:].copy(),
        values=rng.values[start_idx:].copy(),
        valid=rng.valid[start_idx:].copy(),
    )


def _extract_authoritative_pre_inception_window(rng, first_ts_evidence: dict[str, int]):
    valid_idx = np.flatnonzero(rng.valid)
    if valid_idx.size == 0:
        return None
    first_valid_idx = int(valid_idx[0])
    last_valid_idx = int(valid_idx[-1])
    if first_valid_idx == 0 or last_valid_idx != len(rng.valid) - 1:
        return None
    if not rng.valid[first_valid_idx:].all():
        return None
    first_valid_ts = int(rng.timestamps[first_valid_idx])
    boundary = _source_history_boundary(first_ts_evidence)
    if boundary is None or first_valid_ts != boundary // 60_000 * 60_000:
        return None
    return _extract_single_valid_window(rng)


def _has_single_leading_invalid_prefix(rng) -> bool:
    valid_idx = np.flatnonzero(rng.valid)
    if valid_idx.size == 0:
        return False
    first_valid_idx = int(valid_idx[0])
    if first_valid_idx == 0:
        return False
    return int(valid_idx[-1]) == len(rng.valid) - 1 and bool(rng.valid[first_valid_idx:].all())


def _usable_partial_coverage_window(rng, gap_tolerance_minutes: float):
    valid_idx = np.flatnonzero(rng.valid)
    if valid_idx.size == 0:
        return None
    if not _has_large_internal_sparse_gap(rng, gap_tolerance_minutes):
        return rng
    return _extract_longest_contiguous_valid_window(rng)


def _has_large_internal_sparse_gap(rng, gap_tolerance_minutes: float) -> bool:
    valid_idx = np.flatnonzero(rng.valid)
    if valid_idx.size == 0:
        return False
    first_valid_ts = int(rng.timestamps[int(valid_idx[0])])
    last_valid_ts = int(rng.timestamps[int(valid_idx[-1])])
    max_gap_bars = max(0, int(float(gap_tolerance_minutes)))
    for window_start, window_end in _iter_invalid_windows(rng.timestamps, rng.valid):
        if int(window_end) < first_valid_ts or int(window_start) > last_valid_ts:
            continue
        window_bars = int((int(window_end) - int(window_start)) // 60_000) + 1
        if window_bars > max_gap_bars:
            return True
    return False


def _extract_longest_contiguous_valid_window(rng):
    valid = np.asarray(rng.valid, dtype=bool)
    if not valid.any():
        return None
    padded = np.concatenate(([False], valid, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    if starts.size == 0:
        return None
    lengths = ends - starts
    best = int(np.argmax(lengths))
    start_idx = int(starts[best])
    end_idx = int(ends[best])
    return type(rng)(
        timestamps=rng.timestamps[start_idx:end_idx].copy(),
        values=rng.values[start_idx:end_idx].copy(),
        valid=np.ones(end_idx - start_idx, dtype=np.bool_),
    )


def _iter_invalid_windows(timestamps: np.ndarray, valid: np.ndarray) -> list[tuple[int, int]]:
    invalid_ts = np.asarray(timestamps)[~np.asarray(valid, dtype=bool)]
    if invalid_ts.size == 0:
        return []
    windows: list[tuple[int, int]] = []
    start = prev = int(invalid_ts[0])
    for raw_ts in invalid_ts[1:]:
        ts = int(raw_ts)
        if ts == prev + 60_000:
            prev = ts
            continue
        windows.append((start, prev))
        start = prev = ts
    windows.append((start, prev))
    return windows


def _range_has_tolerable_internal_sparse_gaps(rng, gap_tolerance_minutes: float) -> bool:
    if rng.valid.all():
        return True
    if not rng.valid.any():
        return False
    max_gap_bars = max(0, int(float(gap_tolerance_minutes)))
    for window_start, window_end in _iter_invalid_windows(rng.timestamps, rng.valid):
        window_bars = int((int(window_end) - int(window_start)) // 60_000) + 1
        if window_bars > max_gap_bars:
            return False
    return True


def _dense_hlcv_frame_from_sparse_v2_range(rng) -> tuple[pd.DataFrame, int]:
    valid = np.asarray(rng.valid, dtype=bool)
    df = pd.DataFrame(
        {
            "timestamp": rng.timestamps.astype(np.int64),
            "high": rng.values[:, 0].astype(np.float64, copy=False),
            "low": rng.values[:, 1].astype(np.float64, copy=False),
            "close": rng.values[:, 2].astype(np.float64, copy=False),
            "volume": rng.values[:, 3].astype(np.float64, copy=False),
            "valid": valid,
        }
    )
    gap_count = int((~valid).sum())
    if gap_count:
        df.loc[~valid, ["high", "low", "close", "volume"]] = np.nan
    return df.reset_index(drop=True), gap_count


def _persistent_gaps_overlap_windows(gaps, windows: list[tuple[int, int]]) -> bool:
    return bool(_persistent_gaps_overlapping_windows(gaps, windows))


def _persistent_gaps_overlapping_windows(gaps, windows: list[tuple[int, int]]) -> list:
    overlaps = []
    for gap in gaps:
        if not bool(gap.persistent):
            continue
        gap_start = int(gap.start_ts)
        gap_end = int(gap.end_ts)
        for window_start, window_end in windows:
            if gap_start <= int(window_end) and gap_end >= int(window_start):
                overlaps.append(gap)
                break
    return overlaps


async def _maybe_await(value):
    if hasattr(value, "__await__"):
        return await value
    return value


def _coerce_positive_ts(value) -> int | None:
    if value is None:
        return None
    try:
        ts = int(float(value))
    except (TypeError, ValueError):
        return None
    return ts if ts > 0 else None


async def _collect_first_timestamp_evidence(
    *,
    om: HLCVManager,
    exchange: str,
    coin: str,
    symbol: str,
) -> dict[str, int]:
    evidence: dict[str, int] = {}
    listing = _venue_listing_boundary(om, exchange, coin, symbol)
    if listing is not None:
        evidence["venue_listing_timestamp"] = listing
    loader = getattr(om, "load_first_timestamp", None)
    if callable(loader):
        try:
            ts = _coerce_positive_ts(await _maybe_await(loader(coin)))
            if ts is not None:
                evidence["local_first_timestamp"] = ts
        except Exception as exc:
            logging.debug("[%s] failed loading local first timestamp for %s: %s", exchange, coin, exc)

    cm = getattr(om, "cm", None)
    cm_loader = getattr(cm, "_get_authoritative_start_ts", None)
    if callable(cm_loader):
        try:
            ts = _coerce_positive_ts(await _maybe_await(cm_loader(symbol)))
            if ts is not None:
                evidence["cm_authoritative_start_ts"] = ts
        except Exception as exc:
            logging.debug(
                "[%s] failed loading CandlestickManager authoritative start for %s: %s",
                exchange,
                symbol,
                exc,
            )

    # Without independent launch metadata, another first-OHLCV query cannot
    # resolve inception. Avoid turning unknown provenance into unbounded probes.
    for key, exchange_arg in (
        [("unified_exchange_first_timestamp", to_ccxt_exchange_id(exchange))]
        if listing is not None else []
    ):
        try:
            first_timestamps = await get_first_timestamps_unified([coin], exchange=exchange_arg)
            ts = _coerce_positive_ts(first_timestamps.get(coin) if first_timestamps else None)
            if ts is not None:
                evidence[key] = ts
        except Exception as exc:
            logging.debug(
                "[%s] failed loading %s for %s: %s",
                exchange,
                key,
                coin,
                exc,
            )
    return evidence


def _pre_inception_gaps_are_stale(gaps, first_ts_evidence: dict[str, int]) -> bool:
    authoritative_keys = (
        "local_first_timestamp",
        "cm_authoritative_start_ts",
        "unified_exchange_first_timestamp",
    )
    authoritative_ts = [
        int(first_ts_evidence[key])
        for key in authoritative_keys
        if key in first_ts_evidence
    ]
    if not authoritative_ts:
        return False
    earliest_authoritative_ts = min(authoritative_ts)
    return any(
        earliest_authoritative_ts <= int(gap.end_ts)
        and not _pre_inception_gap_confirms_discovered_boundary(gap)
        for gap in gaps
    )


_CONFIRMED_PRE_INCEPTION_BOUNDARY_NOTES = {
    "verified_source_history_boundary_v2",
    "corroborated_source_history_boundary_v2",
}


def _venue_listing_boundary(om, exchange, coin, symbol):
    """Return independently published contract launch metadata, never an OHLCV observation.

    Only the two explicitly supported venue fields are interpreted. Market metadata
    must already have been loaded by its owner; this helper performs no I/O.
    """
    venue = to_standard_exchange_name(str(exchange))
    if to_standard_exchange_name(str(getattr(om, "exchange", ""))) != venue:
        return None
    resolver = getattr(om, "get_symbol", None)
    if not callable(resolver) or resolver(coin) != symbol:
        return None
    markets = getattr(om, "markets", None)
    market = markets.get(symbol) if isinstance(markets, dict) else None
    if not isinstance(market, dict) or market.get("symbol") != symbol:
        return None
    info = market.get("info")
    if not isinstance(info, dict) or info.get("symbol") != market.get("id"):
        return None
    field = {"binance": "onboardDate", "bybit": "launchTime"}.get(venue)
    value = info.get(field) if field else None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    try:
        timestamp = int(value)
    except (TypeError, ValueError):
        return None
    return timestamp if timestamp > 0 else None


async def _corroborated_source_listing_boundary(om, exchange, coin, symbol):
    if _venue_listing_boundary(om, exchange, coin, symbol) is None:
        return None
    evidence = await _collect_first_timestamp_evidence(
        om=om, exchange=exchange, coin=coin, symbol=symbol,
    )
    return _source_history_boundary(evidence)


def _source_history_boundary(evidence):
    # A retained OHLCV response, even when cached under the correct symbol,
    # proves only observed availability. It cannot establish market inception.
    listing = evidence.get("venue_listing_timestamp")
    if listing is None:
        return None
    # A daily first-candle observation may be rounded to the launch day's start.
    # An earlier day is contradictory evidence and must not be hidden.
    listing_day = int(listing) // 86_400_000 * 86_400_000
    if any(int(evidence[key]) < listing_day for key in (
        "cm_authoritative_start_ts", "unified_exchange_first_timestamp",
    ) if key in evidence):
        return None
    return int(listing)


def _pre_inception_gap_confirms_discovered_boundary(gap) -> bool:
    return str(getattr(gap, "note", "") or "") in _CONFIRMED_PRE_INCEPTION_BOUNDARY_NOTES


def _pre_inception_gaps_confirm_discovered_boundary(gaps) -> bool:
    return bool(gaps) and all(_pre_inception_gap_confirms_discovered_boundary(gap) for gap in gaps)


def _gap_retry_due(gap, om=None) -> bool:
    if bool(getattr(om, "force_refetch_gaps", False)):
        return True
    next_retry_at = getattr(gap, "next_retry_at", None)
    if next_retry_at is None:
        return True
    try:
        retry_ts = int(next_retry_at)
    except (TypeError, ValueError):
        return True
    return retry_ts <= int(time.time() * 1000)


def _format_first_timestamp_evidence(first_ts_evidence: dict[str, int]) -> str:
    if not first_ts_evidence:
        return "{}"
    parts = [
        f"{key}={ts_to_date(int(value))}"
        for key, value in sorted(first_ts_evidence.items())
    ]
    return "{" + ", ".join(parts) + "}"


def _format_gap_ranges(gaps) -> str:
    if not gaps:
        return "[]"
    return "[" + ", ".join(
        (
            f"{gap.reason}:{ts_to_date(int(gap.start_ts))}"
            f"->{ts_to_date(int(gap.end_ts))}"
            f":persistent={bool(gap.persistent)}"
            f":retry_count={int(gap.retry_count or 0)}"
        )
        for gap in gaps
    ) + "]"


def _format_windows(windows: list[tuple[int, int]]) -> str:
    if not windows:
        return "[]"
    return "[" + ", ".join(
        f"{ts_to_date(int(start_ts))}->{ts_to_date(int(end_ts))}"
        for start_ts, end_ts in windows
    ) + "]"


def _format_fetch_attempts(attempts) -> str:
    if not attempts:
        return "[]"
    return "[" + ", ".join(
        (
            f"{attempt.outcome}:{ts_to_date(int(attempt.start_ts))}"
            f"->{ts_to_date(int(attempt.end_ts))}"
            f":note={attempt.note or ''}"
        )
        for attempt in attempts[-5:]
    ) + "]"


def _format_stale_pre_inception_failure(
    *,
    catalog: OhlcvCatalog,
    exchange: str,
    coin: str,
    symbol: str,
    start_ts: int,
    end_ts: int,
    invalid_windows: list[tuple[int, int]],
    gaps,
    first_ts_evidence: dict[str, int],
) -> str:
    attempts = catalog.list_fetch_attempts(exchange, "1m", symbol, start_ts, end_ts)
    return (
        f"{exchange} strict v2 HLCV repair failed for stale pre-inception gap "
        f"coin={coin} symbol={symbol} "
        f"requested={ts_to_date(int(start_ts))}->{ts_to_date(int(end_ts))} "
        f"invalid_windows={_format_windows(invalid_windows)} "
        f"persistent_gaps={_format_gap_ranges(gaps)} "
        f"first_timestamp_evidence={_format_first_timestamp_evidence(first_ts_evidence)} "
        f"recent_fetch_attempts={_format_fetch_attempts(attempts)}"
    )


def _is_repairable_chunk_integrity_error(exc: ValueError) -> bool:
    message = str(exc)
    return (
        "checksum mismatch" in message
        or "checksum missing" in message
    )




def _mask_valid_to_target_windows(
    timestamps: np.ndarray,
    valid: np.ndarray,
    target_windows: Sequence[tuple[int, int]],
) -> np.ndarray:
    masked = np.ones(len(timestamps), dtype=np.bool_)
    if len(timestamps) == 0 or not target_windows:
        return masked
    actual_valid = np.asarray(valid, dtype=np.bool_)
    for w_start, w_end in target_windows:
        lo = int(np.searchsorted(timestamps, int(w_start), side="left"))
        hi = int(np.searchsorted(timestamps, int(w_end), side="right"))
        if lo < hi:
            masked[lo:hi] = actual_valid[lo:hi]
    return masked


def _uncovered_invalid_windows(
    gaps,
    windows: list[tuple[int, int]],
    *,
    step_ms: int = 60_000,
) -> list[tuple[int, int]]:
    persistent_intervals = sorted(
        (int(gap.start_ts), int(gap.end_ts))
        for gap in gaps
        if bool(gap.persistent)
    )
    if not persistent_intervals:
        return [(int(w_start), int(w_end)) for w_start, w_end in windows]
    uncovered: list[tuple[int, int]] = []
    for raw_start, raw_end in windows:
        w_start = int(raw_start)
        w_end = int(raw_end)
        cursor = w_start
        for gap_start, gap_end in persistent_intervals:
            if gap_end < cursor:
                continue
            if gap_start > w_end:
                break
            if gap_start > cursor:
                left_end = ((gap_start - 1) // step_ms) * step_ms
                if left_end >= cursor:
                    uncovered.append((cursor, min(left_end, w_end)))
            next_cursor = ((gap_end // step_ms) + 1) * step_ms
            if next_cursor > cursor:
                cursor = next_cursor
            if cursor > w_end:
                break
        if cursor <= w_end:
            uncovered.append((cursor, w_end))
    return uncovered


def _build_targeted_fetch_windows(
    overlapping_persistent_gaps,
    invalid_windows: list[tuple[int, int]],
    om,
) -> list[tuple[int, int]]:
    skipped_persistent_gaps = [
        gap
        for gap in overlapping_persistent_gaps
        if str(gap.reason) == "pre_inception" or not _gap_retry_due(gap, om)
    ]
    if skipped_persistent_gaps:
        return _uncovered_invalid_windows(skipped_persistent_gaps, invalid_windows)
    return list(invalid_windows)


_NON_MALFORMED_V2_FETCH_FAILURE_REASONS = {
    "empty",
    "trailing_unavailable_unconfirmed",
    "terminal_empty_unconfirmed",
    "failed",
}


def _raise_if_malformed_v2_fetch_results(
    results: Sequence[V2FetchResult],
    *,
    exchange: str,
    coin: str,
    symbol: str,
    start_ts: int,
    end_ts: int,
    context: str = "v2 fetch",
) -> None:
    malformed = [
        result
        for result in results
        if not result.ok and result.reason not in _NON_MALFORMED_V2_FETCH_FAILURE_REASONS
    ]
    if malformed:
        reasons = ",".join(str(result.reason) for result in malformed)
        raise ValueError(
            f"{exchange} {context} returned malformed response "
            f"for coin={coin} symbol={symbol} "
            f"range={ts_to_date(start_ts)}->{ts_to_date(end_ts)} reasons={reasons}"
        )


def _persist_confirmed_short_gaps(
    *, catalog: OhlcvCatalog, exchange: str, symbol: str, om, start_ts: int, end_ts: int,
    rng, invalid_windows: list[tuple[int, int]], overlapping_persistent_gaps,
    attempted_windows: Sequence[tuple[int, int]], targeted_results: Sequence[V2FetchResult],
    targeted_window_results: Sequence[tuple[tuple[int, int], V2FetchResult]],
) -> bool:
    if not rng.valid.any():
        return False
    fresh_gaps = [
        gap for gap in overlapping_persistent_gaps
        if str(gap.reason) == "pre_inception" or not _gap_retry_due(gap, om)
    ]
    unrearmed = _uncovered_invalid_windows(fresh_gaps, invalid_windows) if fresh_gaps else list(invalid_windows)
    confirmed_attempted = (
        [win for win, res in targeted_window_results if res.ok or res.reason == "empty"]
        if targeted_window_results
        else (list(attempted_windows) if targeted_results and all(r.ok or r.reason == "empty" for r in targeted_results) else [])
    )
    ok_attempted = (
        [win for win, res in targeted_window_results if res.ok]
        if targeted_window_results
        else (list(attempted_windows) if targeted_results and all(r.ok for r in targeted_results) else [])
    )
    if not unrearmed or not confirmed_attempted:
        return False
    valid_idx = np.flatnonzero(rng.valid)
    first_valid_ts, last_valid_ts = int(rng.timestamps[int(valid_idx[0])]), int(rng.timestamps[int(valid_idx[-1])])
    gap_tol = max(0, int(float(getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0))))
    now_ms = int(utc_ms())
    marked_any = False
    for sub_start, sub_end in unrearmed:
        sub_bars = int((int(sub_end) - int(sub_start)) // 60_000) + 1
        if int(sub_start) > first_valid_ts and int(sub_end) < last_valid_ts:
            if not any(int(a) <= int(sub_start) and int(sub_end) <= int(b) for a, b in confirmed_attempted):
                continue
            reason = "internal_gap"
        elif int(sub_start) > last_valid_ts and int(sub_end) == int(end_ts) and sub_bars <= gap_tol:
            # Only certify a trailing gap after a fetch that returned valid rows in the padded window
            # (never from a zero-row empty response that failed to return even known-good control candles).
            if not any(int(a) <= int(sub_start) and int(sub_end) <= int(b) for a, b in ok_attempted):
                continue
            reason = "trailing_unavailable"
        else:
            continue
        existing_retries = max(
            (int(g.retry_count or 0) for g in overlapping_persistent_gaps
             if str(g.reason) == reason and int(g.start_ts) <= int(sub_end) and int(g.end_ts) >= int(sub_start)),
            default=0,
        )
        corroborated = _gap_observation_corroborated(
            catalog, exchange=exchange, timeframe="1m", symbol=symbol,
            start_ts=int(sub_start), end_ts=int(sub_end), reason=reason, now_ms=now_ms,
        )
        retry_ms = KNOWN_GAP_RETRY_MS if corroborated else GAP_FIRST_OBSERVATION_RETRY_MS
        catalog.mark_gap(
            exchange=exchange, timeframe="1m", symbol=symbol,
            start_ts=int(sub_start), end_ts=int(sub_end), reason=reason,
            persistent=True, retry_count=existing_retries + 1,
            next_retry_at=now_ms + retry_ms, note="confirmed_by_v2_fetch",
        )
        marked_any = True
    return marked_any


async def _fetch_invalid_windows_into_v2_store(
    *, om: HLCVManager, catalog: OhlcvCatalog, store: OhlcvStore, exchange: str, coin: str,
    symbol: str, timestamps: np.ndarray, valid: np.ndarray,
    target_windows: Sequence[tuple[int, int]] | None = None,
) -> bool:
    results = await _fetch_invalid_windows_into_v2_store_results(
        om=om, catalog=catalog, store=store, exchange=exchange, coin=coin, symbol=symbol,
        timestamps=timestamps, valid=valid, target_windows=target_windows,
    )
    return any(result.ok for result in results)


_DEFAULT_FETCH_INVALID_WINDOWS_INTO_V2_STORE = _fetch_invalid_windows_into_v2_store


async def _fetch_invalid_windows_results_or_legacy(
    *, om: HLCVManager, catalog: OhlcvCatalog, store: OhlcvStore, exchange: str, coin: str,
    symbol: str, timestamps: np.ndarray, valid: np.ndarray,
    allow_pre_inception_prefix: bool = False,
    target_windows: Sequence[tuple[int, int]] | None = None,
    window_results_out: Optional[list[tuple[tuple[int, int], V2FetchResult]]] = None,
) -> list[V2FetchResult]:
    if allow_pre_inception_prefix or _fetch_invalid_windows_into_v2_store is _DEFAULT_FETCH_INVALID_WINDOWS_INTO_V2_STORE:
        return await _fetch_invalid_windows_into_v2_store_results(
            om=om, catalog=catalog, store=store, exchange=exchange, coin=coin, symbol=symbol,
            timestamps=timestamps, valid=valid, allow_pre_inception_prefix=allow_pre_inception_prefix,
            target_windows=target_windows, window_results_out=window_results_out,
        )
    params = inspect.signature(_fetch_invalid_windows_into_v2_store).parameters
    kwargs = dict(om=om, catalog=catalog, store=store, exchange=exchange, coin=coin,
                  symbol=symbol, timestamps=timestamps, valid=valid)
    if target_windows is not None and (
        "target_windows" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    ):
        kwargs["target_windows"] = target_windows
    raw = await _fetch_invalid_windows_into_v2_store(**kwargs)
    if isinstance(raw, V2FetchResult):
        return [raw]
    if isinstance(raw, (list, tuple)) and all(isinstance(item, V2FetchResult) for item in raw):
        return list(raw)
    return [V2FetchResult(True, "ok")] if raw else []


async def _fetch_invalid_windows_into_v2_store_results(
    *,
    om: HLCVManager,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    exchange: str,
    coin: str,
    symbol: str,
    timestamps: np.ndarray,
    valid: np.ndarray,
    allow_pre_inception_prefix: bool = False,
    target_windows: Sequence[tuple[int, int]] | None = None,
    window_results_out: Optional[list[tuple[tuple[int, int], V2FetchResult]]] = None,
) -> list[V2FetchResult]:
    results: list[V2FetchResult] = []
    raw_valid = np.asarray(valid, dtype=np.bool_)
    archive_capable = _binance_archives_enabled(om, exchange) and callable(
        getattr(om, "get_binance_archive_client", None)
    )
    archive_rows = (
        await _fetch_binance_archives_into_v2_store(
            om=om,
            catalog=catalog,
            store=store,
            exchange=exchange,
            coin=coin,
            symbol=symbol,
            timestamps=timestamps,
            valid=raw_valid,
            target_windows=target_windows,
        )
        if archive_capable
        else 0
    )
    if archive_rows:
        refreshed = store.read_range(
            exchange,
            "1m",
            symbol,
            int(timestamps[0]),
            int(timestamps[-1]),
        )
        timestamps = refreshed.timestamps
        raw_valid = np.asarray(refreshed.valid, dtype=np.bool_)
    effective_valid = (
        _mask_valid_to_target_windows(timestamps, raw_valid, target_windows)
        if target_windows is not None
        else raw_valid
    )
    if archive_rows and effective_valid.all():
        return [
            V2FetchResult(
                True,
                "binance_archive_ok",
                wrote_rows=int(archive_rows),
                first_ts=int(timestamps[0]),
                last_ts=int(timestamps[-1]),
            )
        ]
    full_start_ts = int(timestamps[0])
    full_end_ts = int(timestamps[-1])
    context_ms = max(
        60_000,
        int(float(getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)) * 60_000),
    )
    for window_start_ts, window_end_ts in _iter_invalid_windows(timestamps, effective_valid):
        fetch_start_ts = max(full_start_ts, int(window_start_ts) - context_ms)
        fetch_end_ts = min(full_end_ts, int(window_end_ts) + context_ms)
        if target_windows is not None:
            lo_idx = int(np.searchsorted(timestamps, int(window_start_ts), side="left"))
            hi_idx = int(np.searchsorted(timestamps, int(window_end_ts), side="right")) - 1
            prev_invalid = np.flatnonzero(~raw_valid[:lo_idx])
            if prev_invalid.size:
                min_context_start_ts = int(timestamps[int(prev_invalid[-1]) + 1])
                fetch_start_ts = max(fetch_start_ts, min_context_start_ts)
            next_invalid = np.flatnonzero(~raw_valid[hi_idx + 1 :])
            if next_invalid.size:
                max_context_end_ts = int(timestamps[hi_idx + int(next_invalid[0])])
                fetch_end_ts = min(fetch_end_ts, max_context_end_ts)
        fetch_range = (
            _fetch_coin_range_via_ccxt_into_v2_store
            if archive_capable
            else _fetch_coin_range_into_v2_store
        )
        raw_result = await fetch_range(
            om=om,
            catalog=catalog,
            store=store,
            exchange=exchange,
            coin=coin,
            symbol=symbol,
            start_ts=fetch_start_ts,
            end_ts=fetch_end_ts,
            allow_pre_inception_prefix=allow_pre_inception_prefix,
        )
        result = (
            raw_result
            if isinstance(raw_result, V2FetchResult)
            else V2FetchResult(bool(raw_result), "ok" if raw_result else "failed")
        )
        results.append(result)
        if window_results_out is not None:
            window_results_out.append(((int(window_start_ts), int(window_end_ts)), result))
        if not result:
            if target_windows is not None and result.reason in {
                "empty",
                "trailing_unavailable_unconfirmed",
                "terminal_empty_unconfirmed",
            }:
                continue
            break
    return results


def _archive_attempt_number(
    catalog: OhlcvCatalog,
    *,
    exchange: str,
    symbol: str,
    request: BinanceArchiveRequest,
) -> int:
    exact_attempts = [
        item.attempt
        for item in catalog.list_fetch_attempts(
            exchange,
            "1m",
            symbol,
            int(request.start_ts),
            int(request.end_ts),
        )
        if int(item.start_ts) == int(request.start_ts)
        and int(item.end_ts) == int(request.end_ts)
    ]
    return max(exact_attempts, default=0) + 1


def _record_binance_archive_result(
    catalog: OhlcvCatalog,
    *,
    exchange: str,
    symbol: str,
    result: BinanceArchiveResult,
    latency_ms: int,
) -> None:
    request = result.request
    frame_rows = int(len(result.frame)) if result.frame is not None else 0
    note_parts = [
        f"source=binance_{request.kind}_archive",
        f"period={request.period_key}",
        f"missing_candles={request.missing_candles}",
        f"archive_rows={frame_rows}",
    ]
    if result.error:
        note_parts.append(f"error={result.error}")
    catalog.record_fetch_attempt(
        exchange=exchange,
        timeframe="1m",
        symbol=symbol,
        start_ts=int(request.start_ts),
        end_ts=int(request.end_ts),
        attempt=_archive_attempt_number(
            catalog,
            exchange=exchange,
            symbol=symbol,
            request=request,
        ),
        outcome=f"archive_{request.kind}_{result.status}",
        latency_ms=int(latency_ms),
        note=" ".join(note_parts),
    )


def _write_binance_archive_results(
    *,
    store: OhlcvStore,
    exchange: str,
    symbol: str,
    results: Sequence[BinanceArchiveResult],
) -> int:
    successful = [
        result
        for result in results
        if result.status == "ok" and result.frame is not None and not result.frame.empty
    ]
    if not successful:
        return 0

    frames_by_month: dict[tuple[int, int], list[pd.DataFrame]] = defaultdict(list)
    for result in successful:
        assert result.frame is not None
        frame = result.frame.copy()
        month_keys = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
        for (year, month), indices in frame.groupby(
            [month_keys.dt.year, month_keys.dt.month], sort=True
        ).groups.items():
            frames_by_month[(int(year), int(month))].append(frame.loc[indices])

    rows_written = 0
    for (year, month), frames in sorted(frames_by_month.items()):
        frame = (
            pd.concat(frames, ignore_index=True)
            .sort_values("timestamp", kind="mergesort")
            .drop_duplicates(subset=["timestamp"], keep="last")
            .reset_index(drop=True)
        )
        month_start = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp() * 1000)
        if month == 12:
            next_month = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            next_month = datetime(year, month + 1, 1, tzinfo=timezone.utc)
        month_end = int(next_month.timestamp() * 1000) - 60_000
        existing = store.read_range(exchange, "1m", symbol, month_start, month_end)
        offsets = ((frame["timestamp"].to_numpy(dtype=np.int64) - month_start) // 60_000).astype(
            np.int64,
            copy=False,
        )
        in_bounds = (offsets >= 0) & (offsets < len(existing.valid))
        if not bool(in_bounds.any()):
            continue
        frame = frame.loc[in_bounds].reset_index(drop=True)
        offsets = offsets[in_bounds]
        missing_only = ~existing.valid[offsets]
        if not bool(missing_only.any()):
            continue
        frame = frame.loc[missing_only].reset_index(drop=True)
        timestamps_ms = frame["timestamp"].to_numpy(dtype=np.int64, copy=False)
        values = np.column_stack(
            [
                frame["high"].to_numpy(dtype=np.float32, copy=False),
                frame["low"].to_numpy(dtype=np.float32, copy=False),
                frame["close"].to_numpy(dtype=np.float32, copy=False),
                frame["volume"].to_numpy(dtype=np.float32, copy=False),
            ]
        )
        store.write_rows(exchange, "1m", symbol, timestamps_ms, values)
        rows_written += int(len(timestamps_ms))
    return rows_written


def _binance_archives_enabled(om, exchange):
    return (
        to_standard_exchange_name(exchange) == "binance"
        and acquisition_mode() == "auto"
        and getattr(om, "acquisition_mode", "auto") == "auto"
    )


# Discovery limits transport work only. It never turns an unverified prefix
# into confirmed pre-inception coverage or changes a candle validity bitmap.
_BINANCE_UNKNOWN_PREFIX_ARCHIVE_PROBES = 4


async def _verify_source_leading_unavailable(
    *, om, catalog, store, exchange, coin, symbol, start_ts, first_valid_ts, control_values,
):
    """Observe a bounded source gap without promoting it to inception or no trading."""
    from source_leading_history import collect, plan, note, prior_gap_provenance, MAX_PROBE_ATTEMPTS

    listing = _venue_listing_boundary(om, exchange, coin, symbol)
    fetch = getattr(om, "fetch_leading_history_page", None)
    if listing is None or not callable(fetch) or control_values is None:
        return False
    evidence = await _collect_first_timestamp_evidence(
        om=om, exchange=exchange, coin=coin, symbol=symbol,
    )
    if _source_history_boundary(evidence) != listing:
        return False
    market = om.markets[symbol]
    try:
        plan(exchange, market["id"], int(listing), int(first_valid_ts))
    except ValueError:
        return False  # This transport budget does not waive longer unknown history.
    key = (exchange, symbol, int(start_ts))
    attempted = getattr(om, "_leading_history_probes", None)
    if attempted is None:
        attempted = om._leading_history_probes = {}
    source_boundaries = [boundary for source, boundaries in attempted.items()
                         if source[:2] == key[:2] for boundary in boundaries]
    if (len(source_boundaries) >= MAX_PROBE_ATTEMPTS
            or (source_boundaries and int(first_valid_ts) >= min(source_boundaries))):
        return False
    # Genuine earlier rows may move the first-valid boundary. Permit a bounded
    # monotonic continuation, but never loop at the same or a later boundary.
    attempted.setdefault(key, []).append(int(first_valid_ts))

    async def public_page(query):
        return await fetch(symbol, query)

    try:
        proof, earlier = await collect(
            exchange=exchange, symbol=symbol, market_id=market["id"],
            listing_timestamp=int(listing), first_valid=int(first_valid_ts),
            control_values=control_values, observed_at_ms=int(time.time() * 1000),
            fetch=public_page,
        )
    except Exception as exc:
        logging.warning("[%s] bounded leading history proof unavailable for %s: %s",
                        exchange, symbol, type(exc).__name__)
        return False  # A failed proof supplies neither candles nor boundary facts.
    if earlier:
        store.write_rows(
            exchange, "1m", symbol, np.asarray([row[0] for row in earlier], dtype=np.int64),
            np.asarray([row[1] for row in earlier], dtype=np.float32),
        )
        # Actual rows repair ordinary coverage. An incomplete observation never
        # creates an absence certificate or expands a first-candle boundary.
        for timestamp, _values in earlier:
            catalog.clear_gap_range(exchange=exchange, timeframe="1m", symbol=symbol,
                                    start_ts=timestamp, end_ts=timestamp,
                                    reason="leading_unavailable")
        return "repaired"
    if proof is None:
        return False
    fact_start = min(int(start_ts), int(listing) // 60_000 * 60_000)
    old = catalog.get_persistent_gaps(exchange, "1m", symbol, fact_start, int(first_valid_ts) - 60_000)
    proof["previous_gap_provenance"] = prior_gap_provenance(old)
    proof_note = note(proof)
    catalog.mark_gap(
        exchange=exchange, timeframe="1m", symbol=symbol, start_ts=fact_start,
        end_ts=int(first_valid_ts) - 60_000, reason="leading_unavailable", persistent=True,
        retry_count=0, note=proof_note,
    )
    verified = getattr(om, "_leading_history_verified_notes", None)
    if verified is None:
        verified = om._leading_history_verified_notes = set()
    verified.add((exchange, symbol, hashlib.sha256(proof_note.encode()).hexdigest()))
    logging.info("[%s] verified bounded source-leading unavailability for %s (%s -> %s); not inception",
                 exchange, symbol, ts_to_date(int(listing)), ts_to_date(int(first_valid_ts)))
    return "verified"


def _confirmed_catalog_prefix_end(catalog, exchange, symbol, start_ts, end_ts, *,
                                  om=None, coin=None, control_values=None,
                                  allow_remote_fetch=False):
    cursor = int(start_ts)
    gaps = catalog.get_persistent_gaps(exchange, "1m", symbol, cursor, int(end_ts))
    for gap in sorted(gaps, key=lambda item: item.start_ts):
        if gap.reason == "leading_unavailable" and int(gap.start_ts) <= cursor <= int(gap.end_ts):
            from source_leading_history import from_note, validates
            boundary = int(gap.end_ts) + 60_000
            proof = from_note(gap.note)
            if (validates(proof, exchange=exchange, symbol=symbol, first_valid=boundary,
                          control_values=control_values)
                    and int(gap.start_ts) <= proof["published_listing_timestamp_ms"] // 60_000 * 60_000
                    and (om is None or _venue_listing_boundary(om, exchange, coin, symbol)
                         == proof["published_listing_timestamp_ms"])
                    and boundary == int(end_ts) + 60_000):
                if allow_remote_fetch and not is_offline() and _gap_retry_due(gap, om):
                    key = (exchange, symbol, hashlib.sha256(gap.note.encode()).hexdigest())
                    # Force refresh applies to preexisting facts, not the exact
                    # proof just collected in this preparation. Real expiry is
                    # still due even if the owner happens to remain alive.
                    if (_gap_retry_due(gap)
                            or key not in getattr(om, "_leading_history_verified_notes", ())):
                        continue
                cursor = boundary
        if (gap.reason == "pre_inception"
                and _pre_inception_gap_confirms_discovered_boundary(gap)
                and int(gap.start_ts) <= cursor <= int(gap.end_ts)):
            cursor = int(gap.end_ts) + 60_000
    return cursor if cursor > int(start_ts) else None


def _binance_archive_source_boundary(om, catalog, exchange, coin, symbol, timestamps, valid):
    """Read existing source-specific proof; never refresh metadata here."""
    candidates = []
    listing = _venue_listing_boundary(om, exchange, coin, symbol)
    if listing is not None:
        candidates.append(listing)
    proven_end = _confirmed_catalog_prefix_end(
        catalog, exchange, symbol, int(timestamps[0]), int(timestamps[-1]),
        om=om, coin=coin, allow_remote_fetch=not is_offline(),
    )
    if proven_end is not None:
        candidates.append(proven_end)
    if not candidates:
        return None
    # Older genuine candles contradict a later listing/proof. Leave this edge
    # unknown rather than promoting the earliest local observation to inception.
    boundary = min(candidates)
    actual = np.flatnonzero(valid)
    if actual.size and int(timestamps[int(actual[0])]) < boundary:
        return None
    return boundary


def _bound_unknown_prefix_archive_requests(om, exchange, symbol, timestamps, valid, requests,
                                          *, boundary, coin):
    if boundary is not None:
        return requests
    actual = np.flatnonzero(valid)
    if not actual.size or int(actual[0]) == 0:
        # An entirely absent dataset is ordinary bulk acquisition; a leading
        # edge is identified only when an existing suffix anchors it.
        return requests
    prefix_end = int(timestamps[int(actual[0])]) - 60_000
    key = (exchange, symbol, int(timestamps[0]), prefix_end)
    used_by_prefix = getattr(om, "_archive_prefix_probes", None)
    if used_by_prefix is None:
        used_by_prefix = {}
        om._archive_prefix_probes = used_by_prefix
    used = int(used_by_prefix.get(key, 0))
    selected = []
    skipped = 0
    for request in requests:
        if int(request.end_ts) <= prefix_end:
            if used >= _BINANCE_UNKNOWN_PREFIX_ARCHIVE_PROBES:
                skipped += 1
                continue
            used += 1
        selected.append(request)
    used_by_prefix[key] = used
    if skipped:
        logging.info(
            "[%s] bounded archive discovery for %s: skipped=%d prefix_probes=%d; "
            "unverified leading history still requires REST validation",
            exchange, coin, skipped, used,
        )
    return selected


async def _fetch_binance_archives_into_v2_store(
    *,
    om: HLCVManager,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    exchange: str,
    coin: str,
    symbol: str,
    timestamps: np.ndarray,
    valid: np.ndarray,
    target_windows: Sequence[tuple[int, int]] | None = None,
) -> int:
    if not _binance_archives_enabled(om, exchange):
        return 0
    get_client = getattr(om, "get_binance_archive_client", None)
    if not callable(get_client):
        return 0
    plan_valid = (
        _mask_valid_to_target_windows(timestamps, valid, target_windows)
        if target_windows is not None
        else valid
    )
    if len(timestamps) == 0 or bool(np.asarray(plan_valid, dtype=np.bool_).all()):
        return 0

    require_online("Binance archive acquisition")
    boundary = _binance_archive_source_boundary(
        om, catalog, exchange, coin, symbol, timestamps, valid,
    )
    plan_start = 0 if boundary is None else int(np.searchsorted(timestamps, boundary, side="left"))
    if plan_start >= len(timestamps):
        return 0
    now_ms = utc_ms()
    symbol_code = symbol_to_archive_code(symbol)
    monthly_requests, _ = plan_binance_archive_requests(
        timestamps[plan_start:],
        plan_valid[plan_start:],
        symbol_code=symbol_code,
        now_ms=now_ms,
    )
    monthly_requests = _bound_unknown_prefix_archive_requests(
        om, exchange, symbol, timestamps, valid, monthly_requests,
        boundary=boundary, coin=coin,
    )
    client = get_client()
    total_rows_written = 0
    successful_months: set[str] = set()

    if monthly_requests:
        started = time.perf_counter()
        monthly_results = await client.fetch_many(monthly_requests)
        elapsed_ms = int(round((time.perf_counter() - started) * 1000.0))
        per_request_latency_ms = max(0, elapsed_ms // max(1, len(monthly_results)))
        for result in monthly_results:
            _record_binance_archive_result(
                catalog,
                exchange=exchange,
                symbol=symbol,
                result=result,
                latency_ms=per_request_latency_ms,
            )
            if result.status == "ok":
                successful_months.add(result.request.period_key)
        written = _write_binance_archive_results(
            store=store,
            exchange=exchange,
            symbol=symbol,
            results=monthly_results,
        )
        total_rows_written += written
        logging.info(
            "[%s] Binance monthly archive fetch for %s: requested=%d ok=%d rows_written=%d",
            exchange,
            coin,
            len(monthly_results),
            sum(result.status == "ok" for result in monthly_results),
            written,
        )

    refreshed = store.read_range(
        exchange,
        "1m",
        symbol,
        int(timestamps[0]),
        int(timestamps[-1]),
    )
    refreshed_plan_valid = (
        _mask_valid_to_target_windows(refreshed.timestamps, refreshed.valid, target_windows)
        if target_windows is not None
        else refreshed.valid
    )
    daily_start = 0 if boundary is None else int(np.searchsorted(refreshed.timestamps, boundary, side="left"))
    _, daily_requests = plan_binance_archive_requests(
        refreshed.timestamps[daily_start:],
        refreshed_plan_valid[daily_start:],
        symbol_code=symbol_code,
        now_ms=now_ms,
        monthly_min_missing_candles=sys.maxsize,
    )
    if successful_months:
        daily_requests = [
            request
            for request in daily_requests
            if request.period_key[:7] not in successful_months
        ]
    daily_requests = _bound_unknown_prefix_archive_requests(
        om, exchange, symbol, timestamps, valid, daily_requests,
        boundary=boundary, coin=coin,
    )

    if daily_requests:
        started = time.perf_counter()
        daily_results = await client.fetch_many(daily_requests)
        elapsed_ms = int(round((time.perf_counter() - started) * 1000.0))
        per_request_latency_ms = max(0, elapsed_ms // max(1, len(daily_results)))
        for result in daily_results:
            _record_binance_archive_result(
                catalog,
                exchange=exchange,
                symbol=symbol,
                result=result,
                latency_ms=per_request_latency_ms,
            )
        written = _write_binance_archive_results(
            store=store,
            exchange=exchange,
            symbol=symbol,
            results=daily_results,
        )
        total_rows_written += written
        logging.info(
            "[%s] Binance daily archive fetch for %s: requested=%d ok=%d rows_written=%d",
            exchange,
            coin,
            len(daily_results),
            sum(result.status == "ok" for result in daily_results),
            written,
        )

    return total_rows_written


def _terminal_empty_page_last_ts(exc: OhlcvTerminalEmptyPage) -> int | None:
    rows = exc.partial_rows
    if rows.size == 0:
        return None
    return int(rows[-1]["ts"])


def _terminal_empty_page_note(exc: OhlcvTerminalEmptyPage) -> str:
    last_ts = _terminal_empty_page_last_ts(exc)
    return (
        "terminal_empty_page "
        f"boundary={int(exc.terminal_start_ts)} "
        f"requested_end={int(exc.requested_end_ts)} "
        f"rows={int(exc.partial_rows.size)} "
        f"last_ts={last_ts if last_ts is not None else 'none'} "
        f"pages={int(exc.pages)}"
    )


def _has_matching_terminal_empty_attempt(
    previous_attempts,
    *,
    start_ts: int,
    end_ts: int,
    terminal_start_ts: int,
    requested_end_ts: int,
    last_ts: int | None,
) -> bool:
    required_tokens = [
        f"boundary={int(terminal_start_ts)}",
        f"requested_end={int(requested_end_ts)}",
        f"last_ts={last_ts if last_ts is not None else 'none'}",
    ]
    for attempt in previous_attempts:
        if getattr(attempt, "outcome", None) != "terminal_empty_page":
            continue
        if int(getattr(attempt, "start_ts", -1)) != int(start_ts):
            continue
        if int(getattr(attempt, "end_ts", -1)) != int(end_ts):
            continue
        note = str(getattr(attempt, "note", "") or "")
        if all(token in note for token in required_tokens):
            return True
    return False


def _short_tail_return_note(
    *,
    request_end_ts: int,
    ts: np.ndarray,
    interval_ms: int,
    trailing_missing_bars: int,
) -> str:
    last_ts = int(ts[-1])
    return (
        "short_tail_return "
        f"boundary={last_ts + int(interval_ms)} "
        f"request_end={int(request_end_ts)} "
        f"rows={int(ts.size)} "
        f"last_ts={last_ts} "
        f"trailing_missing_bars={int(trailing_missing_bars)}"
    )


def _has_matching_short_tail_attempt(
    previous_attempts,
    *,
    start_ts: int,
    end_ts: int,
    boundary_ts: int,
    request_end_ts: int,
    last_ts: int,
) -> bool:
    required_tokens = [
        f"boundary={int(boundary_ts)}",
        f"request_end={int(request_end_ts)}",
        f"last_ts={int(last_ts)}",
    ]
    for attempt in previous_attempts:
        if int(getattr(attempt, "start_ts", -1)) != int(start_ts):
            continue
        if int(getattr(attempt, "end_ts", -1)) != int(end_ts):
            continue
        note = str(getattr(attempt, "note", "") or "")
        if "short_tail_return" in note and all(token in note for token in required_tokens):
            return True
    return False


def _terminal_empty_page_df(exc: OhlcvTerminalEmptyPage) -> pd.DataFrame:
    rows = exc.partial_rows
    if rows.size == 0:
        return pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
    return pd.DataFrame(
        {
            "timestamp": rows["ts"].astype(np.int64, copy=False),
            "open": rows["o"].astype(float, copy=False),
            "high": rows["h"].astype(float, copy=False),
            "low": rows["l"].astype(float, copy=False),
            "close": rows["c"].astype(float, copy=False),
            "volume": rows["bv"].astype(float, copy=False),
        }
    ).reset_index(drop=True)


def _fetch_attempt_note_int(note: str | None, key: str) -> int | None:
    if not note:
        return None
    prefix = f"{key}="
    for token in str(note).split():
        if token.startswith(prefix):
            try:
                return int(token[len(prefix):])
            except ValueError:
                return None
    return None


def _unconfirmed_short_tail_still_uncovered(rng, attempt, *, end_ts: int) -> bool:
    note = getattr(attempt, "note", None)
    boundary_ts = _fetch_attempt_note_int(note, "boundary")
    request_end_ts = _fetch_attempt_note_int(note, "request_end")
    if boundary_ts is None or request_end_ts is None:
        return True
    tail_end_ts = min(int(request_end_ts), int(end_ts))
    if int(boundary_ts) > tail_end_ts:
        return False
    timestamps = np.asarray(rng.timestamps, dtype=np.int64)
    valid = np.asarray(rng.valid, dtype=bool)
    tail_mask = (timestamps >= int(boundary_ts)) & (timestamps <= tail_end_ts)
    if not bool(tail_mask.any()):
        return True
    return not bool(valid[tail_mask].all())


def _latest_unconfirmed_short_tail_attempt(
    *,
    catalog: OhlcvCatalog,
    exchange: str,
    timeframe: str,
    symbol: str,
    start_ts: int,
    end_ts: int,
    rng,
):
    latest_by_key = {}
    attempts = catalog.list_fetch_attempts(exchange, timeframe, symbol, start_ts, end_ts)
    for idx, attempt in enumerate(attempts):
        note = str(getattr(attempt, "note", "") or "")
        if "short_tail_return" not in note:
            continue
        key = (
            int(getattr(attempt, "start_ts", -1)),
            int(getattr(attempt, "end_ts", -1)),
            _fetch_attempt_note_int(note, "boundary"),
            _fetch_attempt_note_int(note, "request_end"),
            _fetch_attempt_note_int(note, "last_ts"),
        )
        latest_by_key[key] = (idx, attempt)
    latest_attempts = [
        attempt for _, attempt in sorted(latest_by_key.values(), key=lambda item: item[0])
    ]
    for attempt in reversed(latest_attempts):
        note = str(getattr(attempt, "note", "") or "")
        if (
            "unconfirmed_short_tail_return" not in note
            and getattr(attempt, "outcome", None) != "trailing_unavailable_unconfirmed"
        ):
            continue
        if _unconfirmed_short_tail_still_uncovered(rng, attempt, end_ts=end_ts):
            return attempt
    return None


async def _retry_unconfirmed_short_tail_range(
    *,
    om,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    exchange: str,
    coin: str,
    symbol: str,
    start_ts: int,
    end_ts: int,
    allow_remote_fetch: bool,
    rng,
    plan,
    invalid_windows: list[tuple[int, int]],
    retry_results_out: Optional[list[V2FetchResult]] = None,
):
    unconfirmed_tail_attempt = _latest_unconfirmed_short_tail_attempt(
        catalog=catalog,
        exchange=exchange,
        timeframe="1m",
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
        rng=rng,
    )
    if unconfirmed_tail_attempt is None:
        return rng, plan, invalid_windows, False
    if not allow_remote_fetch:
        logging.info(
            "[%s] v2 local blocked by unconfirmed trailing tail for %s (%s -> %s)",
            exchange,
            coin,
            ts_to_date(start_ts),
            ts_to_date(end_ts),
        )
        return rng, plan, invalid_windows, True
    fetch_start_ts = int(getattr(unconfirmed_tail_attempt, "start_ts"))
    fetch_end_ts = int(getattr(unconfirmed_tail_attempt, "end_ts"))
    logging.info(
        "[%s] retrying unconfirmed trailing tail boundary for %s (%s -> %s)",
        exchange,
        coin,
        ts_to_date(fetch_start_ts),
        ts_to_date(fetch_end_ts),
    )
    raw_result = await _fetch_coin_range_into_v2_store(
        om=om,
        catalog=catalog,
        store=store,
        exchange=exchange,
        coin=coin,
        symbol=symbol,
        start_ts=fetch_start_ts,
        end_ts=fetch_end_ts,
    )
    result = (
        raw_result
        if isinstance(raw_result, V2FetchResult)
        else V2FetchResult(bool(raw_result), "ok" if raw_result else "failed")
    )
    if retry_results_out is not None:
        retry_results_out.append(result)
    if not result:
        return rng, plan, invalid_windows, True
    plan = plan_local_symbol_range(
        catalog=catalog,
        exchange=exchange,
        timeframe="1m",
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
    )
    rng = await _read_v2_range_repairing_corrupt_chunk(
        om=om,
        catalog=catalog,
        store=store,
        exchange=exchange,
        coin=coin,
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
        allow_remote_fetch=allow_remote_fetch,
    )
    if rng is None:
        return rng, plan, invalid_windows, True
    invalid_windows = (
        _iter_invalid_windows(rng.timestamps, rng.valid)
        if not rng.valid.all() and rng.valid.any()
        else ([] if rng.valid.all() else [(int(start_ts), int(end_ts))])
    )
    unconfirmed_tail_attempt = _latest_unconfirmed_short_tail_attempt(
        catalog=catalog,
        exchange=exchange,
        timeframe="1m",
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
        rng=rng,
    )
    if unconfirmed_tail_attempt is not None:
        logging.info(
            "[%s] v2 local still blocked by unconfirmed trailing tail for %s (%s -> %s)",
            exchange,
            coin,
            ts_to_date(start_ts),
            ts_to_date(end_ts),
        )
        return rng, plan, invalid_windows, True
    return rng, plan, invalid_windows, False


async def _fetch_coin_range_into_v2_store(
    *,
    om: HLCVManager,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    exchange: str,
    coin: str,
    symbol: str,
    start_ts: int,
    end_ts: int,
    allow_unbounded_edge_gaps: bool = False,
    allow_pre_inception_prefix: bool = False,
    clear_valid_range_ms: tuple[int, int] | None = None,
) -> V2FetchResult:
    if not _binance_archives_enabled(om, exchange) or not callable(
        getattr(om, "get_binance_archive_client", None)
    ):
        return await _fetch_coin_range_via_ccxt_into_v2_store(
            om=om,
            catalog=catalog,
            store=store,
            exchange=exchange,
            coin=coin,
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            allow_unbounded_edge_gaps=allow_unbounded_edge_gaps,
            allow_pre_inception_prefix=allow_pre_inception_prefix,
            clear_valid_range_ms=clear_valid_range_ms,
        )
    if (
        clear_valid_range_ms is not None
        or allow_unbounded_edge_gaps
        or allow_pre_inception_prefix
    ):
        return await _fetch_coin_range_via_ccxt_into_v2_store(
            om=om,
            catalog=catalog,
            store=store,
            exchange=exchange,
            coin=coin,
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            allow_unbounded_edge_gaps=allow_unbounded_edge_gaps,
            allow_pre_inception_prefix=allow_pre_inception_prefix,
            clear_valid_range_ms=clear_valid_range_ms,
        )

    existing = store.read_range(exchange, "1m", symbol, int(start_ts), int(end_ts))
    archive_rows = await _fetch_binance_archives_into_v2_store(
        om=om,
        catalog=catalog,
        store=store,
        exchange=exchange,
        coin=coin,
        symbol=symbol,
        timestamps=existing.timestamps,
        valid=existing.valid,
    )
    refreshed = store.read_range(exchange, "1m", symbol, int(start_ts), int(end_ts))
    if refreshed.valid.all():
        return V2FetchResult(
            True,
            "binance_archive_ok",
            wrote_rows=int(archive_rows),
            first_ts=int(refreshed.timestamps[0]),
            last_ts=int(refreshed.timestamps[-1]),
        )

    invalid_windows = _iter_invalid_windows(refreshed.timestamps, refreshed.valid)
    results: list[V2FetchResult] = []
    for window_start_ts, window_end_ts in invalid_windows:
        result = await _fetch_coin_range_via_ccxt_into_v2_store(
            om=om,
            catalog=catalog,
            store=store,
            exchange=exchange,
            coin=coin,
            symbol=symbol,
            start_ts=int(window_start_ts),
            end_ts=int(window_end_ts),
        )
        results.append(result)
        if not result.ok:
            return V2FetchResult(
                False,
                result.reason,
                wrote_rows=int(archive_rows + sum(item.wrote_rows for item in results)),
                first_ts=result.first_ts,
                last_ts=result.last_ts,
                leading_missing_bars=result.leading_missing_bars,
                trailing_missing_bars=result.trailing_missing_bars,
                max_internal_missing_bars=result.max_internal_missing_bars,
            )

    final = store.read_range(exchange, "1m", symbol, int(start_ts), int(end_ts))
    remaining = int((~final.valid).sum())
    total_written = int(archive_rows + sum(item.wrote_rows for item in results))
    return V2FetchResult(
        remaining == 0 or any(item.ok for item in results),
        "ok" if remaining == 0 else "internal_gaps",
        wrote_rows=total_written,
        first_ts=(
            int(final.timestamps[np.flatnonzero(final.valid)[0]]) if final.valid.any() else None
        ),
        last_ts=(
            int(final.timestamps[np.flatnonzero(final.valid)[-1]]) if final.valid.any() else None
        ),
        max_internal_missing_bars=remaining,
    )


async def _fetch_coin_range_via_ccxt_into_v2_store(
    *,
    om: HLCVManager,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    exchange: str,
    coin: str,
    symbol: str,
    start_ts: int,
    end_ts: int,
    allow_unbounded_edge_gaps: bool = False,
    allow_pre_inception_prefix: bool = False,
    clear_valid_range_ms: tuple[int, int] | None = None,
) -> V2FetchResult:
    interval_ms = 60_000
    if hasattr(om, "update_timestamp_range"):
        om.update_timestamp_range(start_ts, end_ts)
    else:
        om.update_date_range(start_ts, end_ts)
    boundary_before_fetch = None
    if allow_pre_inception_prefix:
        evidence = await _collect_first_timestamp_evidence(
            om=om, exchange=exchange, coin=coin, symbol=symbol,
        )
        boundary_before_fetch = _source_history_boundary(evidence)
    fetch_started = time.perf_counter()
    previous_attempts = catalog.list_fetch_attempts(exchange, "1m", symbol, start_ts, end_ts)
    attempt = len(previous_attempts) + 1
    latency_ms: int | None = None
    terminal_empty_confirmed = False
    terminal_empty_note: str | None = None
    try:
        v2_fetcher = getattr(om, "fetch_ohlcvs_for_v2_store", None)
        if callable(v2_fetcher):
            df = await v2_fetcher(coin, start_ts=start_ts, end_ts=end_ts)
        else:
            df = await om.get_ohlcvs(coin)
    except OhlcvTerminalEmptyPage as exc:
        latency_ms = int(round((time.perf_counter() - fetch_started) * 1000.0))
        terminal_empty_note = _terminal_empty_page_note(exc)
        last_ts = _terminal_empty_page_last_ts(exc)
        if not _has_matching_terminal_empty_attempt(
            previous_attempts,
            start_ts=start_ts,
            end_ts=end_ts,
            terminal_start_ts=exc.terminal_start_ts,
            requested_end_ts=exc.requested_end_ts,
            last_ts=last_ts,
        ):
            catalog.record_fetch_attempt(
                exchange=exchange,
                timeframe="1m",
                symbol=symbol,
                start_ts=start_ts,
                end_ts=end_ts,
                attempt=attempt,
                outcome="terminal_empty_page",
                latency_ms=latency_ms,
                note=terminal_empty_note,
            )
            return V2FetchResult(
                False,
                "terminal_empty_unconfirmed",
                first_ts=int(exc.partial_rows[0]["ts"]) if exc.partial_rows.size else None,
                last_ts=last_ts,
            )
        terminal_empty_confirmed = True
        df = _terminal_empty_page_df(exc)
    except Exception as exc:
        latency_ms = int(round((time.perf_counter() - fetch_started) * 1000.0))
        catalog.record_fetch_attempt(
            exchange=exchange,
            timeframe="1m",
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            attempt=attempt,
            outcome="exception",
            latency_ms=latency_ms,
            note=f"{type(exc).__name__}: {exc}",
        )
        _sync_persistent_cm_gaps_to_v2_catalog(
            catalog=catalog,
            om=om,
            symbol=symbol,
            exchange=exchange,
            timeframe="1m",
            start_ts=start_ts,
            end_ts=end_ts,
        )
        raise
    if latency_ms is None:
        latency_ms = int(round((time.perf_counter() - fetch_started) * 1000.0))
    if df.empty:
        catalog.record_fetch_attempt(
            exchange=exchange,
            timeframe="1m",
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            attempt=attempt,
            outcome="empty",
            latency_ms=latency_ms,
        )
        _sync_persistent_cm_gaps_to_v2_catalog(
            catalog=catalog,
            om=om,
            symbol=symbol,
            exchange=exchange,
            timeframe="1m",
            start_ts=start_ts,
            end_ts=end_ts,
        )
        logging.info(
            "[%s] v2 fetch returned empty for %s (%s -> %s)",
            exchange,
            coin,
            ts_to_date(start_ts),
            ts_to_date(end_ts),
        )
        return V2FetchResult(False, "empty")
    ts_raw = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy()
    if ts_raw.size == 0:
        ts = np.array([], dtype=np.int64)
    elif not np.all(np.isfinite(ts_raw)):
        catalog.record_fetch_attempt(
            exchange=exchange,
            timeframe="1m",
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            attempt=attempt,
            outcome="gaps",
            latency_ms=latency_ms,
            note="invalid_timestamp_values",
        )
        return V2FetchResult(False, "invalid_timestamp_values")
    else:
        ts = ts_raw.astype(np.int64, copy=False)
    if ts.size == 0:
        catalog.record_fetch_attempt(
            exchange=exchange,
            timeframe="1m",
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            attempt=attempt,
            outcome="empty",
            latency_ms=latency_ms,
            note="empty_timestamp_array",
        )
        return V2FetchResult(False, "empty_timestamp_array")
    request_start_ts = int(start_ts)
    request_end_ts = int(end_ts)
    gap_tolerance_bars = max(
        0, int(float(getattr(om, "gap_tolerance_ohlcvs_minutes", 120.0)))
    )
    if np.any(ts % interval_ms != 0):
        unaligned_count = int(np.count_nonzero(ts % interval_ms != 0))
        catalog.record_fetch_attempt(
            exchange=exchange,
            timeframe="1m",
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            attempt=attempt,
            outcome="gaps",
            latency_ms=latency_ms,
            note=f"unaligned_timestamps count={unaligned_count} first={ts[:10].tolist()} last={ts[-10:].tolist()}",
        )
        return V2FetchResult(False, "unaligned_timestamps")

    raw_intervals = np.diff(ts) if ts.size > 1 else np.array([], dtype=np.int64)
    raw_duplicate_count = int(pd.Series(ts).duplicated().sum()) if ts.size else 0
    raw_descending_count = int(np.count_nonzero(raw_intervals < 0))
    clipped_count = int(np.count_nonzero((ts < request_start_ts) | (ts > request_end_ts)))
    if raw_duplicate_count or raw_descending_count or clipped_count:
        df = df.copy()
        df["timestamp"] = ts
        df["_fetch_order"] = np.arange(len(df), dtype=np.int64)
        df = df[(df["timestamp"] >= request_start_ts) & (df["timestamp"] <= request_end_ts)]
        conflicting_duplicate_count, conflicting_duplicate_samples = (
            _conflicting_duplicate_ohlcv_timestamps(df)
        )
        if conflicting_duplicate_count:
            catalog.record_fetch_attempt(
                exchange=exchange,
                timeframe="1m",
                symbol=symbol,
                start_ts=start_ts,
                end_ts=end_ts,
                attempt=attempt,
                outcome="gaps",
                latency_ms=latency_ms,
                note=(
                    "conflicting_duplicate_timestamps "
                    f"count={conflicting_duplicate_count} samples={conflicting_duplicate_samples}"
                ),
            )
            _sync_persistent_cm_gaps_to_v2_catalog(
                catalog=catalog,
                om=om,
                symbol=symbol,
                exchange=exchange,
                timeframe="1m",
                start_ts=start_ts,
                end_ts=end_ts,
            )
            logging.info(
                "[%s] v2 fetch returned conflicting duplicate timestamps for %s (%s -> %s)",
                exchange,
                coin,
                ts_to_date(start_ts),
                ts_to_date(end_ts),
            )
            return V2FetchResult(
                False,
                "conflicting_duplicate_timestamps",
                first_ts=int(df["timestamp"].min()) if not df.empty else None,
                last_ts=int(df["timestamp"].max()) if not df.empty else None,
            )
        df = df.sort_values(["timestamp", "_fetch_order"], kind="mergesort")
        df = df.drop_duplicates(subset=["timestamp"], keep="last")
        df = df.drop(columns=["_fetch_order"]).reset_index(drop=True)
        ts = df["timestamp"].astype(np.int64, copy=False).to_numpy()
        if ts.size == 0:
            catalog.record_fetch_attempt(
                exchange=exchange,
                timeframe="1m",
                symbol=symbol,
                start_ts=start_ts,
                end_ts=end_ts,
                attempt=attempt,
                outcome="empty",
                latency_ms=latency_ms,
                note=(
                    "empty_after_timestamp_normalization "
                    f"duplicates={raw_duplicate_count} descending={raw_descending_count} clipped={clipped_count}"
                ),
            )
            return V2FetchResult(False, "empty_after_timestamp_normalization")
        logging.info(
            "[%s] normalized v2 fetch timestamps for %s: duplicates=%d descending=%d clipped=%d rows=%d",
            exchange,
            coin,
            raw_duplicate_count,
            raw_descending_count,
            clipped_count,
            len(ts),
        )
    if ts[0] < request_start_ts or ts[-1] > request_end_ts:
        catalog.record_fetch_attempt(
            exchange=exchange,
            timeframe="1m",
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            attempt=attempt,
            outcome="range_mismatch",
            latency_ms=latency_ms,
            note=f"got {int(ts[0])} -> {int(ts[-1])}",
        )
        _sync_persistent_cm_gaps_to_v2_catalog(
            catalog=catalog,
            om=om,
            symbol=symbol,
            exchange=exchange,
            timeframe="1m",
            start_ts=start_ts,
            end_ts=end_ts,
        )
        logging.info(
            "[%s] v2 fetch range mismatch for %s expected %s -> %s got %s -> %s",
            exchange,
            coin,
            ts_to_date(start_ts),
            ts_to_date(end_ts),
            ts_to_date(int(ts[0])),
            ts_to_date(int(ts[-1])),
        )
        return V2FetchResult(
            False,
            "range_mismatch",
            first_ts=int(ts[0]),
            last_ts=int(ts[-1]),
        )
    leading_missing_bars = int((int(ts[0]) - request_start_ts) // interval_ms)
    trailing_missing_bars = int((request_end_ts - int(ts[-1])) // interval_ms)
    sparse_missing_bars = leading_missing_bars + trailing_missing_bars
    max_missing_bars = 0
    has_internal_gaps = False
    if ts.size > 1:
        intervals = np.diff(ts)
        if np.any(intervals <= 0) or np.any(intervals % interval_ms != 0):
            duplicate_count = int(np.count_nonzero(intervals == 0))
            descending_count = int(np.count_nonzero(intervals < 0))
            unaligned_step_count = int(np.count_nonzero(intervals % interval_ms != 0))
            largest_steps = sorted(
                (int(step) for step in intervals if step > interval_ms),
                reverse=True,
            )[:20]
            catalog.record_fetch_attempt(
                exchange=exchange,
                timeframe="1m",
                symbol=symbol,
                start_ts=start_ts,
                end_ts=end_ts,
                attempt=attempt,
                outcome="gaps",
                latency_ms=latency_ms,
                note=(
                    "non_monotonic_or_unaligned_timestamps "
                    f"duplicates={duplicate_count} descending={descending_count} "
                    f"unaligned_steps={unaligned_step_count} "
                    f"first={ts[:20].tolist()} last={ts[-20:].tolist()} largest_steps={largest_steps}"
                ),
            )
            _sync_persistent_cm_gaps_to_v2_catalog(
                catalog=catalog,
                om=om,
                symbol=symbol,
                exchange=exchange,
                timeframe="1m",
                start_ts=start_ts,
                end_ts=end_ts,
            )
            logging.info(
                "[%s] v2 fetch returned malformed timestamps for %s (%s -> %s)",
                exchange,
                coin,
                ts_to_date(start_ts),
                ts_to_date(end_ts),
            )
            return V2FetchResult(
                False,
                "non_monotonic_or_unaligned_timestamps",
                first_ts=int(ts[0]),
                last_ts=int(ts[-1]),
                leading_missing_bars=leading_missing_bars,
                trailing_missing_bars=trailing_missing_bars,
            )
        missing_by_gap = np.maximum((intervals // interval_ms) - 1, 0)
        sparse_missing_bars += int(missing_by_gap.sum())
        max_missing_bars = int(missing_by_gap.max(initial=0))
        has_internal_gaps = bool(max_missing_bars > 0)
        if max_missing_bars > gap_tolerance_bars:
            catalog.record_fetch_attempt(
                exchange=exchange,
                timeframe="1m",
                symbol=symbol,
                start_ts=start_ts,
                end_ts=end_ts,
                attempt=attempt,
                outcome="gaps",
                latency_ms=latency_ms,
                note=f"max_missing_bars={max_missing_bars} tolerance={gap_tolerance_bars}",
            )
            _sync_persistent_cm_gaps_to_v2_catalog(
                catalog=catalog,
                om=om,
                symbol=symbol,
                exchange=exchange,
                timeframe="1m",
                start_ts=start_ts,
                end_ts=end_ts,
            )
            logging.info(
                "[%s] v2 fetch returned internal gaps for %s (%s -> %s); writing available rows",
                exchange,
                coin,
                ts_to_date(start_ts),
                ts_to_date(end_ts),
            )

    pre_inception_prefix_boundary = (
        allow_pre_inception_prefix
        and leading_missing_bars > gap_tolerance_bars
        and trailing_missing_bars == 0
        and boundary_before_fetch is not None
        and int(ts[0]) == boundary_before_fetch // interval_ms * interval_ms
    )
    leading_unavailable = leading_missing_bars > gap_tolerance_bars and not pre_inception_prefix_boundary
    if leading_unavailable:
        logging.info(
            "[%s] v2 fetch has leading unavailable rows for %s (%s -> %s); writing available rows",
            exchange,
            coin,
            ts_to_date(start_ts),
            ts_to_date(end_ts),
        )
    has_unbounded_trailing_tail = (
        trailing_missing_bars > gap_tolerance_bars and not allow_unbounded_edge_gaps
    )
    trailing_unavailable = (
        has_unbounded_trailing_tail
        and not has_internal_gaps
        and not leading_unavailable
        and not pre_inception_prefix_boundary
    )
    short_tail_confirmed = False
    short_tail_note: str | None = None
    if has_unbounded_trailing_tail and not terminal_empty_confirmed:
        tail_boundary_ts = int(ts[-1]) + interval_ms
        short_tail_note = _short_tail_return_note(
            request_end_ts=request_end_ts,
            ts=ts,
            interval_ms=interval_ms,
            trailing_missing_bars=trailing_missing_bars,
        )
        if not _has_matching_short_tail_attempt(
            previous_attempts,
            start_ts=start_ts,
            end_ts=end_ts,
            boundary_ts=tail_boundary_ts,
            request_end_ts=request_end_ts,
            last_ts=int(ts[-1]),
        ):
            if trailing_unavailable:
                catalog.record_fetch_attempt(
                    exchange=exchange,
                    timeframe="1m",
                    symbol=symbol,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    attempt=attempt,
                    outcome="trailing_unavailable_unconfirmed",
                    latency_ms=latency_ms,
                    note=short_tail_note,
                )
                return V2FetchResult(
                    False,
                    "trailing_unavailable_unconfirmed",
                    first_ts=int(ts[0]),
                    last_ts=int(ts[-1]),
                    trailing_missing_bars=trailing_missing_bars,
                )
        else:
            short_tail_confirmed = True
    values = np.column_stack(
        [
            df["high"].astype(np.float32, copy=False).to_numpy(),
            df["low"].astype(np.float32, copy=False).to_numpy(),
            df["close"].astype(np.float32, copy=False).to_numpy(),
            df["volume"].astype(np.float32, copy=False).to_numpy(),
        ]
    )
    store.write_rows(
        exchange,
        "1m",
        symbol,
        ts,
        values,
        clear_valid_range_ms=clear_valid_range_ms,
    )
    if sparse_missing_bars:
        _mark_sparse_fetch_gaps(
            catalog=catalog,
            exchange=exchange,
            timeframe="1m",
            symbol=symbol,
            request_start_ts=request_start_ts,
            request_end_ts=request_end_ts,
            ts=ts,
            attempt=attempt,
            leading_reason="pre_inception" if pre_inception_prefix_boundary else "leading_unavailable",
            mark_leading_unavailable=leading_missing_bars > gap_tolerance_bars,
            mark_trailing_unavailable=not allow_unbounded_edge_gaps,
            trailing_note=(
                terminal_empty_note
                if terminal_empty_confirmed
                else short_tail_note if short_tail_confirmed else None
            ),
        )
    outcome = "sparse_ok" if sparse_missing_bars else "ok"
    reason = "ok"
    if pre_inception_prefix_boundary:
        outcome = "pre_inception_boundary"
        reason = "pre_inception_boundary"
    elif leading_unavailable:
        outcome = "leading_unavailable"
        reason = "leading_unavailable"
    elif trailing_unavailable:
        outcome = "trailing_unavailable"
        reason = "trailing_unavailable"
    elif has_internal_gaps:
        reason = "internal_gaps"
    note_parts = [
        f"rows={len(ts)} missing_bars={sparse_missing_bars}",
        f"edge_missing_bars={leading_missing_bars},{trailing_missing_bars}",
        f"normalized_duplicates={raw_duplicate_count}",
        f"normalized_descending={raw_descending_count} clipped_rows={clipped_count}",
    ]
    if terminal_empty_confirmed and terminal_empty_note:
        note_parts.append(f"confirmed_{terminal_empty_note}")
    if short_tail_confirmed and short_tail_note:
        note_parts.append(f"confirmed_{short_tail_note}")
    elif short_tail_note:
        note_parts.append(f"unconfirmed_{short_tail_note}")
    catalog.record_fetch_attempt(
        exchange=exchange,
        timeframe="1m",
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
        attempt=attempt,
        outcome=outcome,
        latency_ms=latency_ms,
        note=" ".join(note_parts),
    )
    return V2FetchResult(
        True,
        reason,
        wrote_rows=int(len(ts)),
        first_ts=int(ts[0]),
        last_ts=int(ts[-1]),
        leading_missing_bars=leading_missing_bars,
        trailing_missing_bars=trailing_missing_bars,
        max_internal_missing_bars=max_missing_bars,
    )


# A persistent gap keeps the full KNOWN_GAP_RETRY_MS window only once the
# identical gap has been observed on two fetches separated in time; a single
# observation could be an exchange publishing delay, an outage, or a transient
# partial response, so it gets a short re-verification window instead.
GAP_FIRST_OBSERVATION_RETRY_MS = 60 * 60 * 1000
GAP_CORROBORATION_MIN_SEPARATION_MS = 30 * 60 * 1000


def _gap_observation_corroborated(
    catalog: OhlcvCatalog,
    *,
    exchange: str,
    timeframe: str,
    symbol: str,
    start_ts: int,
    end_ts: int,
    reason: str,
    now_ms: int,
) -> bool:
    for gap in catalog.get_gaps(exchange, timeframe, symbol, start_ts, end_ts):
        if int(gap.start_ts) != int(start_ts) or int(gap.end_ts) != int(end_ts):
            continue
        if str(gap.reason) != str(reason):
            continue
        if gap.last_attempt_at is None:
            continue
        if now_ms - int(gap.last_attempt_at) >= GAP_CORROBORATION_MIN_SEPARATION_MS:
            return True
    return False


def _mark_sparse_fetch_gaps(
    *,
    catalog: OhlcvCatalog,
    exchange: str,
    timeframe: str,
    symbol: str,
    request_start_ts: int,
    request_end_ts: int,
    ts: np.ndarray,
    attempt: int,
    leading_reason: str,
    mark_leading_unavailable: bool = True,
    mark_trailing_unavailable: bool = True,
    trailing_note: str | None = None,
) -> None:
    interval_ms = 60_000 if str(timeframe) == "1m" else timeframe_to_interval_ms(timeframe)
    sorted_ts = np.asarray(ts, dtype=np.int64)
    if sorted_ts.size == 0:
        return
    gaps: list[tuple[int, int, str]] = []
    first_ts = int(sorted_ts[0])
    last_ts = int(sorted_ts[-1])
    if first_ts > int(request_start_ts) and (
        str(leading_reason) == "pre_inception" or bool(mark_leading_unavailable)
    ):
        gaps.append((int(request_start_ts), first_ts - interval_ms, leading_reason))
    if sorted_ts.size > 1:
        intervals = np.diff(sorted_ts)
        gap_indices = np.flatnonzero(intervals > interval_ms)
        for idx in gap_indices:
            gap_start = int(sorted_ts[int(idx)] + interval_ms)
            gap_end = int(sorted_ts[int(idx) + 1] - interval_ms)
            if gap_end >= gap_start:
                gaps.append((gap_start, gap_end, "internal_gap"))
    if mark_trailing_unavailable and trailing_note and last_ts < int(request_end_ts):
        gaps.append((last_ts + interval_ms, int(request_end_ts), "trailing_unavailable"))
    now_ms = int(utc_ms())
    for gap_start, gap_end, reason in gaps:
        if gap_end < gap_start:
            continue
        corroborated = _gap_observation_corroborated(
            catalog,
            exchange=exchange,
            timeframe=timeframe,
            symbol=symbol,
            start_ts=gap_start,
            end_ts=gap_end,
            reason=reason,
            now_ms=now_ms,
        )
        retry_window_ms = KNOWN_GAP_RETRY_MS if corroborated else GAP_FIRST_OBSERVATION_RETRY_MS
        catalog.mark_gap(
            exchange=exchange,
            timeframe=timeframe,
            symbol=symbol,
            start_ts=gap_start,
            end_ts=gap_end,
            reason=reason,
            persistent=True,
            retry_count=int(attempt),
            next_retry_at=now_ms + retry_window_ms,
            note=trailing_note if reason == "trailing_unavailable" and trailing_note else "confirmed_by_v2_fetch",
        )


def _sync_persistent_cm_gaps_to_v2_catalog(
    *,
    catalog: OhlcvCatalog,
    om: HLCVManager,
    symbol: str,
    exchange: str,
    timeframe: str,
    start_ts: int,
    end_ts: int,
) -> None:
    cm = getattr(om, "cm", None)
    if cm is None or not hasattr(cm, "get_gap_summary"):
        return
    try:
        summary = cm.get_gap_summary(symbol)
    except Exception:
        return
    for gap in summary.get("gaps", []):
        if not gap.get("persistent"):
            continue
        gap_start = max(int(start_ts), int(gap["start_ts"]))
        gap_end = min(int(end_ts), int(gap["end_ts"]))
        if gap_end < gap_start:
            continue
        catalog.mark_gap(
            exchange=exchange,
            timeframe=timeframe,
            symbol=symbol,
            start_ts=gap_start,
            end_ts=gap_end,
            reason=str(gap.get("reason") or "persistent_gap"),
            persistent=True,
            retry_count=int(gap.get("retry_count", 0)),
            note="mirrored_from_candlestick_manager",
        )


@simulation_data_scope
async def prepare_hlcvs_internal(
    config,
    coins,
    exchange,
    effective_start_ts,
    requested_start_ts,
    end_ts,
    om: HLCVManager,
):
    interval_ms = 60_000

    per_coin_warmups = compute_per_coin_warmup_minutes(config)
    default_warm = int(per_coin_warmups.get("__default__", 0))

    valid_coin_data = {}
    external_source_windows = {}
    global_start_time = float("inf")
    global_end_time = float("-inf")
    await om.load_markets()
    tradfi_for_stock_perps = _has_stock_perp_calendar_context(
        config.get("backtest", {}).get("ohlcv_source_dir")
    )

    progress = ProgressTracker(len(coins), f"{exchange} fetching candles")
    progress.maybe_log(force=True)

    # Async helper to fetch a single coin's data with all validation
    async def fetch_coin_data(coin: str, sem: asyncio.Semaphore):
        """Fetch validated rows, time bounds and optional external provenance for a coin."""
        async with sem:  # Rate limiting
            fetch_stage = "validation"
            try:
                adjusted_start_ts = int(effective_start_ts)
                is_stock_perp_coin = coin.startswith("xyz:")

                # Validation: check if coin exists
                if not om.has_coin(coin):
                    _pct_log("info", progress.pct(), f"{exchange} coin {coin} missing, skipping")
                    return None

                # Fetch OHLCV data
                fetch_stage = "get_ohlcvs"
                om.update_date_range(adjusted_start_ts)
                df = await om.get_ohlcvs(coin)
                data = df[["timestamp", "high", "low", "close", "volume"]].values
                if "valid" in df.columns:
                    valid_mask = df["valid"].eq(True).to_numpy(dtype=bool)
                else:
                    valid_mask = np.ones(len(data), dtype=bool)

                if len(data) == 0:
                    return None
                if valid_mask.shape[0] != len(data):
                    raise HlcvsDataIntegrityError(
                        f"{exchange} invalid HLCV valid mask length for {coin}: "
                        f"{valid_mask.shape[0]} != {len(data)}"
                    )
                finite_values = np.isfinite(data[:, 1:].astype(np.float64, copy=False)).all(axis=1)
                valid_mask &= finite_values
                if not valid_mask.any():
                    return None

                diffs = np.diff(data[:, 0].astype(np.int64, copy=False))
                bad_steps = np.flatnonzero(diffs != interval_ms)
                if bad_steps.size:
                    first_bad_idx = int(bad_steps[0])
                    raise HlcvsDataIntegrityError(
                        f"{exchange} non-contiguous HLCV data for {coin}: "
                        f"first_bad_step={first_bad_idx} "
                        f"ts={int(data[first_bad_idx, 0])}->{int(data[first_bad_idx + 1, 0])} "
                        f"step_ms={int(diffs[first_bad_idx])} expected_ms={interval_ms} "
                        f"bad_steps={int(bad_steps.size)}"
                    )

                data = data.astype(np.float64, copy=True)
                data[~valid_mask, 1:] = np.nan
                data_bounds = (data[0, 0], data[-1, 0])

                return coin, data, data_bounds, df.attrs.get("external_source_window")

            except HlcvsDataIntegrityError:
                raise
            except Exception as e:
                _pct_log("error", progress.pct(), f"error with {fetch_stage} for {coin} {e}")
                raise RuntimeError(f"{exchange} {fetch_stage} failed for {coin}: {e}") from e

    # Parallelize coin fetching with rate limiting.
    # Bybit is more sensitive to bursts; keep concurrency lower to reduce timeouts.
    COIN_CONCURRENCY = 3 if str(exchange).lower() == "bybit" else 6
    sem = asyncio.Semaphore(COIN_CONCURRENCY)

    tasks = [fetch_coin_data(coin, sem) for coin in coins]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Process results
    for result in results:
        progress.maybe_log()

        if isinstance(result, HlcvsDataIntegrityError):
            raise result
        if isinstance(result, Exception):
            raise result
        if result is None:
            progress.update()
            continue

        coin, data, data_bounds, external_window = result
        if external_window is not None:
            external_source_windows[coin] = external_window
        valid_coin_data[coin] = data
        global_start_time = min(global_start_time, data_bounds[0])
        global_end_time = max(global_end_time, data_bounds[1])
        progress.update()

    progress.log_done()

    if not valid_coin_data:
        logging.error(
            "[%s] no valid coins found with data for %s -> %s (coins=%s)",
            exchange,
            ts_to_date(effective_start_ts),
            ts_to_date(end_ts),
            ",".join(coins),
        )
        raise ValueError("No valid coins found with data")

    n_timesteps = int((global_end_time - global_start_time) / interval_ms) + 1
    timestamps = np.arange(global_start_time, global_end_time + interval_ms, interval_ms)
    valid_index_ranges = {}
    aligned_values_by_coin = {}

    logging.info(
        f"{exchange} Aligning data for {len(valid_coin_data)} coin{'s' if len(valid_coin_data) > 1 else ''} into shared payload..."
    )
    for coin in valid_coin_data:
        ohlcv = valid_coin_data[coin]
        start_idx = int((ohlcv[0, 0] - global_start_time) / interval_ms)
        end_idx = start_idx + len(ohlcv)
        coin_data = ohlcv[:, 1:]
        aligned = np.full((n_timesteps, 4), np.nan, dtype=np.float64)
        aligned[start_idx:end_idx, :] = coin_data
        aligned_values_by_coin[coin] = aligned
        valid_mask = np.isfinite(coin_data[:, 0])
        valid_idx = np.flatnonzero(valid_mask)
        if valid_idx.size == 0:
            continue
        first_idx = int(start_idx + int(valid_idx[0]))
        last_idx = int(start_idx + int(valid_idx[-1]))
        warm_minutes = int(per_coin_warmups.get(coin, default_warm))
        trade_start_idx = first_idx + warm_minutes
        if trade_start_idx > last_idx:
            trade_start_idx = last_idx
        valid_index_ranges[coin] = (first_idx, last_idx)
    mss = {}
    for coin in sorted(valid_coin_data):
        meta = om.get_market_specific_settings(coin)
        first_idx, last_idx = valid_index_ranges.get(
            coin, (n_timesteps, n_timesteps)
        )
        meta["first_valid_index"] = first_idx
        meta["last_valid_index"] = last_idx
        if coin in external_source_windows:
            meta["external_source_window"] = external_source_windows[coin]
        warm_minutes = int(per_coin_warmups.get(coin, default_warm))
        meta["warmup_minutes"] = warm_minutes
        meta["warmup_minutes_source"] = "history"
        trade_start_idx = first_idx + warm_minutes
        if trade_start_idx > last_idx:
            trade_start_idx = last_idx
        meta["trade_start_index"] = trade_start_idx
        mss[coin] = meta
    return mss, timestamps, aligned_values_by_coin


@simulation_data_scope
async def prepare_hlcvs_combined(
    config,
    forced_sources=None,
    market_settings_sources=None,
    *,
    force_refetch_gaps: bool = False,
):
    use_v2_local = not _has_explicit_ohlcv_source_dir(config)
    backtest_exchanges = require_config_value(config, "backtest.exchanges")
    exchanges_to_consider = [to_ccxt_exchange_id(e) for e in backtest_exchanges]
    forced_sources = forced_sources or {}
    normalized_forced_sources = {
        str(coin): to_ccxt_exchange_id(exchange)
        for coin, exchange in forced_sources.items()
        if exchange
    }
    market_settings_sources = market_settings_sources or {}
    normalized_mss_sources = {
        str(coin): to_ccxt_exchange_id(exchange)
        for coin, exchange in market_settings_sources.items()
        if exchange
    }
    normalized_forced_sources, normalized_mss_sources = (
        await _load_and_reconcile_combined_sources(
            normalized_forced_sources,
            normalized_mss_sources,
            effective_backtest_data_coins(config),
            exchanges_to_consider,
        )
    )
    # Only configured exchanges may be selected for unforced coins. Exchanges used
    # solely by a per-coin override still need managers and normalization overlap
    # candidates, but must not enter unrelated source selection. Sort those extras
    # so mapping insertion order cannot affect work.
    ohlcv_exchanges, extra_exchanges = _partition_combined_exchange_roles(
        exchanges_to_consider,
        normalized_forced_sources,
        normalized_mss_sources,
    )
    normalization_candidate_exchanges = list(
        dict.fromkeys(
            [
                *ohlcv_exchanges,
                *sorted(set(normalized_forced_sources.values()) - set(ohlcv_exchanges)),
            ]
        )
    )
    if not bool(config.get("backtest", {}).get("volume_normalization", True)):
        normalization_candidate_exchanges = []

    requested_start_date = require_config_value(config, "backtest.start_date")
    requested_start_ts = int(date_to_ts(requested_start_date))
    end_date = format_end_date(require_config_value(config, "backtest.end_date"))
    end_ts = int(date_to_ts(end_date))

    warmup_minutes = compute_backtest_warmup_minutes(config)
    minute_ms = 60_000
    warmup_ms = warmup_minutes * minute_ms
    effective_start_ts = max(0, requested_start_ts - warmup_ms)
    effective_start_ts = (effective_start_ts // minute_ms) * minute_ms
    effective_start_date = ts_to_date(effective_start_ts)

    if warmup_minutes > 0:
        logging.info(
            f"combined applying warmup: {warmup_minutes} minutes -> fetch start {effective_start_date}, "
            f"requested start {requested_start_date}"
        )
    logging.info(
        "combined starting v2-aware candle preparation across %d exchange(s) for %d candidate coin(s)",
        len(ohlcv_exchanges) + len(extra_exchanges),
        len(
            effective_backtest_data_coins(config)
        ),
    )

    om_dict: Dict[str, HLCVManager] = {}
    for ex in ohlcv_exchanges:
        om_dict[ex] = HLCVManager(
            ex,
            effective_start_date,
            end_date,
            gap_tolerance_ohlcvs_minutes=require_config_value(
                config, "backtest.gap_tolerance_ohlcvs_minutes"
            ),
            cm_debug_level=int(config.get("backtest", {}).get("cm_debug_level", 0) or 0),
            cm_progress_log_interval_seconds=float(
                config.get("backtest", {}).get("cm_progress_log_interval_seconds", 10.0) or 10.0
            ),
            force_refetch_gaps=force_refetch_gaps,
            ohlcv_source_dir=config.get("backtest", {}).get("ohlcv_source_dir"),
        )
    for ex in extra_exchanges:
        om_dict[ex] = HLCVManager(
            ex,
            effective_start_date,
            end_date,
            gap_tolerance_ohlcvs_minutes=require_config_value(
                config, "backtest.gap_tolerance_ohlcvs_minutes"
            ),
            cm_debug_level=int(config.get("backtest", {}).get("cm_debug_level", 0) or 0),
            cm_progress_log_interval_seconds=float(
                config.get("backtest", {}).get("cm_progress_log_interval_seconds", 10.0) or 10.0
            ),
            force_refetch_gaps=force_refetch_gaps,
            ohlcv_source_dir=config.get("backtest", {}).get("ohlcv_source_dir"),
        )
    btc_om: Optional[HLCVManager] = None
    catalog = OhlcvCatalog(Path("caches") / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(Path("caches") / "ohlcvs", catalog)

    try:
        mss, timestamps, aligned_values_by_coin = await _prepare_hlcvs_combined_impl(
            config,
            om_dict,
            effective_start_ts,
            requested_start_ts,
            end_ts,
            normalized_forced_sources,
            normalized_mss_sources,
            force_refetch_gaps=force_refetch_gaps,
            ohlcv_exchanges=ohlcv_exchanges,
            normalization_candidate_exchanges=normalization_candidate_exchanges,
            catalog=catalog,
            store=store,
            use_v2_local=use_v2_local,
        )

        btc_df, btc_source_exchange = await _load_combined_btc_prices(
            exchanges_to_consider=exchanges_to_consider,
            timestamps=timestamps,
            effective_start_date=effective_start_date,
            end_date=end_date,
            ohlcv_source_dir=config.get("backtest", {}).get("ohlcv_source_dir"),
            use_v2_local=use_v2_local,
            gap_tolerance_ohlcvs_minutes=require_config_value(
                config, "backtest.gap_tolerance_ohlcvs_minutes"
            ),
            force_refetch_gaps=force_refetch_gaps,
            catalog=catalog,
            store=store,
            required=_requires_btc_collateral(config),
        )
        btc_om = None

        if btc_df.empty and _requires_btc_collateral(config):
            primary = exchanges_to_consider[0] if len(exchanges_to_consider) == 1 else "binanceusdm"
            raise ValueError(f"Failed to fetch BTC/USD prices from {primary} (and binanceusdm fallback)")

        if btc_df.empty:
            btc_usd_prices = _unavailable_btc_prices(len(timestamps))
        else:
            logging.info("using BTC/USD benchmark source: %s", btc_source_exchange)
            btc_usd_prices = _align_btc_prices(btc_df, timestamps)

        warmup_provided = max(0, int(max(0, requested_start_ts - int(timestamps[0])) // minute_ms))
        candidate_report = mss.pop("__candidate_report__", [])
        preparation_meta = mss.pop("__preparation_meta__", {})
        mss["__meta__"] = {
            "requested_start_ts": int(requested_start_ts),
            "requested_start_date": ts_to_date(requested_start_ts),
            "effective_start_ts": int(timestamps[0]),
            "effective_start_date": ts_to_date(int(timestamps[0])),
            "warmup_minutes_requested": int(warmup_minutes),
            "warmup_minutes_provided": int(warmup_provided),
            "btc_source_exchange": btc_source_exchange,
            "candidate_report": candidate_report,
            **preparation_meta,
        }

        run_id = f"combined_{uuid4().hex[:12]}"
        handle = materialize_frames(
            output_root=Path("caches") / "ohlcvs" / "materialized",
            exchange="combined",
            coins=sorted([coin for coin in mss.keys() if not coin.startswith("__")]),
            timestamps=timestamps,
            aligned_values_by_coin=aligned_values_by_coin,
            btc_usd_prices=btc_usd_prices,
            mss={coin: mss[coin] for coin in sorted([c for c in mss.keys() if not c.startswith('__')])},
            run_id=run_id,
        )
        enriched_mss = handle.mss
        enriched_mss["__meta__"] = mss["__meta__"]
        return (
            enriched_mss,
            handle.open_timestamps(),
            handle.open_hlcvs(),
            handle.open_btc_usd_prices(),
        )
    finally:
        for om in om_dict.values():
            await om.aclose()
            if om.cc:
                await om.cc.close()
        if btc_om:
            await btc_om.aclose()
        if btc_om and btc_om.cc:
            await btc_om.cc.close()


async def _prepare_hlcvs_combined_impl(
    config,
    om_dict: Dict[str, HLCVManager],
    base_start_ts: int,
    _requested_start_ts: int,
    end_ts: int,
    forced_sources: Dict[str, str],
    market_settings_sources: Optional[Dict[str, str]] = None,
    *,
    force_refetch_gaps: bool,
    ohlcv_exchanges: Optional[Sequence[str]] = None,
    normalization_candidate_exchanges: Optional[Sequence[str]] = None,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    use_v2_local: bool = True,
):
    market_settings_sources = market_settings_sources or {}
    coins = effective_backtest_data_coins(config)
    orig_coins = list(coins)
    if ohlcv_exchanges is not None:
        exchanges_to_consider = [ex for ex in ohlcv_exchanges if ex in om_dict]
    else:
        exchanges_to_consider = sorted(list(om_dict.keys()))
    normalization_candidate_exchanges = list(normalization_candidate_exchanges or ())
    interval_ms = 60_000
    tradfi_for_stock_perps = _has_stock_perp_calendar_context(
        config.get("backtest", {}).get("ohlcv_source_dir")
    )

    per_coin_warmups = compute_per_coin_warmup_minutes(config)
    default_warm = int(per_coin_warmups.get("__default__", 0))

    chosen_data_per_coin = {}
    chosen_mss_per_coin = {}
    chosen_candidates_per_coin: dict[str, tuple[CombinedExchangeCandidate, ...]] = {}
    source_selection: dict[str, dict] = {}
    candidate_report: list[dict] = []

    # Preload markets
    await asyncio.gather(*[om.load_markets() for om in om_dict.values()])
    forced_sources = _filter_forced_sources_for_coins(forced_sources, coins)
    market_settings_sources = _filter_market_settings_sources_for_coins(
        market_settings_sources, coins
    )
    coins = _normalize_combined_coins(coins, forced_sources, om_dict)

    progress = ProgressTracker(len(coins), "combined fetching candles")
    progress.maybe_log(force=True)

    # Parallelize coin processing with rate limiting
    # Use semaphore of 6 to respect API rate limits across all exchanges
    COIN_CONCURRENCY = 6
    sem = asyncio.Semaphore(COIN_CONCURRENCY)

    tasks = [
        _resolve_combined_coin(
            coin=coin,
            sem=sem,
            base_start_ts=base_start_ts,
            end_ts=end_ts,
            tradfi_for_stock_perps=tradfi_for_stock_perps,
            forced_sources=forced_sources,
            market_settings_sources=market_settings_sources,
            exchanges_to_consider=exchanges_to_consider,
            normalization_candidate_exchanges=normalization_candidate_exchanges,
            om_dict=om_dict,
            per_coin_warmups=per_coin_warmups,
            default_warm=default_warm,
            force_refetch_gaps=force_refetch_gaps,
            catalog=catalog,
            store=store,
            use_v2_local=use_v2_local,
            candidate_report=candidate_report,
        )
        for coin in coins
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Process results
    for result in results:
        progress.maybe_log()

        if isinstance(result, Exception):
            raise result
        if result is None:
            progress.update()
            continue

        chosen_data_per_coin[result.coin] = result.best_df
        chosen_mss_per_coin[result.coin] = result.market_settings
        external_window = result.best_df.attrs.get("external_source_window")
        if external_window is not None:
            chosen_mss_per_coin[result.coin]["external_source_window"] = external_window
        chosen_candidates_per_coin[result.coin] = result.candidates
        selected_candidate = next(
            candidate
            for candidate in result.candidates
            if candidate.exchange == result.best_exchange
        )
        source_selection[result.coin] = {
            "selected_exchange": to_standard_exchange_name(result.best_exchange),
            "selection_reason": result.selection_reason,
            "forced": result.selection_reason == "forced_exchange",
            "configured_priority": [
                to_standard_exchange_name(exchange) for exchange in exchanges_to_consider
            ],
            "selected_quality": {
                "full_range": bool(selected_candidate.full_range),
                "coverage_count": int(selected_candidate.coverage_count),
                "gap_count": int(selected_candidate.gap_count),
                "first_ts": (
                    selected_candidate.summary.first_ts if selected_candidate.summary else None
                ),
                "last_ts": (
                    selected_candidate.summary.last_ts if selected_candidate.summary else None
                ),
            },
        }
        progress.update()

    progress.log_done()

    # The gather result duplicates references already retained in the chosen
    # data/settings/candidate maps. Drop it before allocating dense frames.
    results.clear()
    tasks.clear()
    result = None
    # Let asyncio discard completed gather/task result references before the
    # normalization and dense-alignment allocations that follow.
    await asyncio.sleep(0)

    if not chosen_data_per_coin:
        raise ValueError("No coin data found on any exchange for the requested date range.")

    global_start_time = min(df.timestamp.iloc[0] for df in chosen_data_per_coin.values())
    global_end_time = max(df.timestamp.iloc[-1] for df in chosen_data_per_coin.values())

    timestamps = np.arange(global_start_time, global_end_time + interval_ms, interval_ms)
    n_timesteps = len(timestamps)
    valid_coins = sorted(chosen_data_per_coin.keys())
    n_coins = len(valid_coins)

    # Use OHLCV sources for volume ratio calculation, not market settings sources
    exchanges_counts = defaultdict(int)
    for coin in chosen_mss_per_coin:
        # Use OHLCV source for volume normalization, not market settings source
        ohlcv_exchange = chosen_mss_per_coin[coin].get(
            "ohlcv_source", chosen_mss_per_coin[coin]["exchange"]
        )
        exchanges_counts[ohlcv_exchange] += 1

    configured_exchange_priority = list(
        dict.fromkeys(to_standard_exchange_name(exchange) for exchange in exchanges_to_consider)
    )
    exchanges_with_data = [
        exchange for exchange in configured_exchange_priority if exchange in exchanges_counts
    ]
    exchanges_with_data.extend(
        sorted(set(exchanges_counts).difference(exchanges_with_data))
    )
    reference_exchange = _select_volume_reference_exchange(
        exchanges_counts, configured_exchange_priority
    )

    normalization_enabled = bool(config.get("backtest", {}).get("volume_normalization", True))
    day_ms = 24 * 60 * 60 * 1000
    normalization_end_ts_exclusive = _complete_utc_day_window_end_exclusive(
        int(global_end_time)
    )
    normalization_start_ts = max(
        int(global_start_time),
        normalization_end_ts_exclusive - VOLUME_NORMALIZATION_LOOKBACK_DAYS * day_ms,
    )
    normalization_start_ts = int((normalization_start_ts + day_ms - 1) // day_ms * day_ms)

    if normalization_enabled and len(exchanges_counts) > 1:
        exchange_volume_ratios, normalization_diagnostics = (
            compute_exchange_volume_ratios_with_diagnostics(
                exchanges_with_data,
                valid_coins,
                chosen_candidates_per_coin,
                normalization_start_ts,
                normalization_end_ts_exclusive,
            )
        )
        exchange_volume_ratios_mapped = _build_exchange_volume_ratio_map(
            exchange_volume_ratios,
            exchanges_counts.keys(),
            reference_exchange,
            valid_coins=valid_coins,
        )
    else:
        exchange_volume_ratios = {}
        exchange_volume_ratios_mapped = defaultdict(dict)
        for exchange in exchanges_counts:
            exchange_volume_ratios_mapped[exchange][exchange] = 1.0
            exchange_volume_ratios_mapped[exchange][reference_exchange] = 1.0
        normalization_diagnostics = {
            "method": "disabled" if not normalization_enabled else "single_exchange_identity",
            "window_start_ts": normalization_start_ts,
            "window_end_ts_exclusive": normalization_end_ts_exclusive,
            "pair_estimates": {},
        }

    normalization_provenance = {
        "enabled": normalization_enabled,
        "reference_exchange": reference_exchange,
        "reference_selection_reason": "configured_exchange_priority",
        "exchange_counts": {
            exchange: int(count) for exchange, count in sorted(exchanges_counts.items())
        },
        "scale_factors_to_reference": {
            exchange: float(exchange_volume_ratios_mapped[exchange][reference_exchange])
            for exchange in sorted(exchanges_counts)
        },
        **normalization_diagnostics,
    }

    # Log volume normalization ratios (used to scale volumes when combining multi-exchange data)
    if normalization_enabled and len(exchanges_counts) > 1:
        ratio_summary = ", ".join(
            f"{ex}={exchange_volume_ratios_mapped[ex][reference_exchange]:.3f}"
            for ex in sorted(exchanges_counts.keys())
            if ex != reference_exchange and ex in exchange_volume_ratios_mapped
        )
        logging.info(
            "volume normalization: reference=%s ratios=[%s] (coins per exchange: %s)",
            reference_exchange,
            ratio_summary,
            ", ".join(f"{ex}={cnt}" for ex, cnt in sorted(exchanges_counts.items())),
        )
    elif len(exchanges_counts) > 1:
        logging.info(
            "volume normalization disabled; preserving native exchange volumes (%s)",
            ", ".join(f"{ex}={cnt}" for ex, cnt in sorted(exchanges_counts.items())),
        )

    # Log exchange assignment summary (which exchange was chosen for which coins)
    if len(exchanges_counts) > 1:
        coins_by_exchange = defaultdict(list)
        for coin in valid_coins:
            # Use OHLCV source for grouping, not market settings source
            ohlcv_ex = chosen_mss_per_coin[coin].get(
                "ohlcv_source", chosen_mss_per_coin[coin]["exchange"]
            )
            coins_by_exchange[ohlcv_ex].append(symbol_to_coin(coin))
        for ex in sorted(coins_by_exchange.keys()):
            coins_list = coins_by_exchange[ex]
            logging.info(
                "[combined] chose %s for %d coins: %s",
                ex,
                len(coins_list),
                ", ".join(sorted(coins_list)),
            )

    # Candidate frames are needed through normalization only. Candidate report
    # entries contain summaries, so unselected source frames can now be freed.
    chosen_candidates_per_coin.clear()

    aligned_values_by_coin = {}

    for i, coin in enumerate(valid_coins):
        # Consume each selected frame as its dense replacement is materialized.
        df = chosen_data_per_coin.pop(coin)
        df = df.set_index("timestamp").reindex(timestamps)
        # Use OHLCV source for volume normalization, not market settings source
        exchange_for_this_coin = chosen_mss_per_coin[coin].get(
            "ohlcv_source", chosen_mss_per_coin[coin]["exchange"]
        )
        scaling_factor = exchange_volume_ratios_mapped[exchange_for_this_coin][reference_exchange]
        df["volume"] *= scaling_factor

        coin_data = df[["high", "low", "close", "volume"]].values
        aligned_values_by_coin[coin] = np.asarray(coin_data, dtype=np.float64)
        if "valid" in df.columns:
            valid_mask = df["valid"].eq(True).to_numpy(dtype=bool)
        else:
            valid_mask = ~np.isnan(coin_data[:, 0])
        valid_idx = np.flatnonzero(valid_mask)
        if valid_idx.size == 0:
            raise ValueError(f"combined selected {coin} with no valid HLCV rows")
        start_idx = int(valid_idx[0])
        end_idx = int(valid_idx[-1])
        chosen_mss_per_coin[coin]["first_valid_index"] = start_idx
        chosen_mss_per_coin[coin]["last_valid_index"] = end_idx
        first_idx = int(start_idx)
        last_idx = int(end_idx)
        warm_minutes = int(chosen_mss_per_coin[coin].get("warmup_minutes", 0))
        trade_start_idx = first_idx + warm_minutes
        if trade_start_idx > last_idx:
            trade_start_idx = last_idx
        chosen_mss_per_coin[coin]["trade_start_index"] = trade_start_idx

    for item in candidate_report:
        coin_selection = source_selection.get(str(item.get("coin")))
        selected = bool(
            coin_selection
            and to_standard_exchange_name(str(item.get("exchange")))
            == coin_selection["selected_exchange"]
        )
        item["selected"] = selected
        item["selection_reason"] = (
            coin_selection["selection_reason"] if selected and coin_selection else None
        )

    chosen_mss_per_coin["__candidate_report__"] = sorted(
        candidate_report,
        key=lambda item: (
            str(item.get("coin", "")),
            str(item.get("exchange", "")),
            str(item.get("status", "")),
        ),
    )
    chosen_mss_per_coin["__preparation_meta__"] = {
        "preparation_algorithm_version": HLCV_PREPARATION_ALGORITHM_VERSION,
        "source_selection": source_selection,
        "volume_normalization": normalization_provenance,
    }
    return chosen_mss_per_coin, timestamps, aligned_values_by_coin


def _forced_hyperliquid_stock_perp_alias(coin: str, forced_sources: Dict[str, str]) -> str | None:
    """Return the possible reader alias for a bare coin forced to Hyperliquid."""
    if coin.startswith("xyz:"):
        return None
    alias = f"xyz:{coin}"
    forced_exchange = forced_sources.get(coin)
    if forced_exchange is None:
        forced_exchange = forced_sources.get(alias)
    return alias if to_standard_exchange_name(forced_exchange) == "hyperliquid" else None


def _normalize_combined_coins(
    coins: Sequence[str],
    forced_sources: Dict[str, str],
    om_dict: Dict[str, HLCVManager],
) -> list[str]:
    hl_om = om_dict.get("hyperliquid")
    normalized_coins = []
    for coin in coins:
        alias = _forced_hyperliquid_stock_perp_alias(coin, forced_sources)
        if alias and hl_om and hl_om.markets:
            symbol = coin_to_symbol(alias, "hyperliquid")
            if symbol and symbol in hl_om.markets:
                logging.info("Normalizing stock perp coin: %s -> %s", coin, alias)
                coin = alias
        normalized_coins.append(coin)
    return sorted(set(normalized_coins))


def _plan_combined_coin(
    *,
    coin: str,
    base_start_ts: int,
    end_ts: int,
    tradfi_for_stock_perps: bool,
    forced_sources: Dict[str, str],
    exchanges_to_consider: Sequence[str],
    normalization_candidate_exchanges: Sequence[str] = (),
) -> Optional[CombinedCoinPlan]:
    # Listing/source availability still bounds actual rows; admission age is
    # applied independently by Rust and must not crop either side's history.
    effective_start_ts = int(base_start_ts)
    if effective_start_ts > end_ts:
        return None

    forced_exchange = forced_sources.get(coin)
    if forced_exchange is None and coin.startswith("xyz:"):
        forced_exchange = forced_sources.get(coin[4:])
    selection_exchanges = (
        (forced_exchange,) if forced_exchange is not None else tuple(exchanges_to_consider)
    )
    candidate_exchanges = tuple(
        dict.fromkeys([*selection_exchanges, *normalization_candidate_exchanges])
    )
    return CombinedCoinPlan(
        coin=coin,
        effective_start_ts=int(effective_start_ts),
        forced_exchange=forced_exchange,
        selection_exchanges=tuple(selection_exchanges),
        candidate_exchanges=tuple(candidate_exchanges),
    )


def _candidate_trailing_gap_count(candidate: CombinedExchangeCandidate) -> int:
    if int(candidate.trailing_gap_count) > 0:
        return int(candidate.trailing_gap_count)
    summary = candidate.summary
    if summary is not None and summary.last_ts is not None and summary.remaining_gaps:
        last_ts = int(summary.last_ts)
        for gap in summary.remaining_gaps:
            start_ts = int(gap["start_ts"])
            end_ts = int(gap["end_ts"])
            if start_ts == last_ts + 60_000 and end_ts >= start_ts:
                return int((end_ts - last_ts) // 60_000)
    return 0


def _combined_candidate_tail_rank(candidate: CombinedExchangeCandidate) -> int:
    trailing = _candidate_trailing_gap_count(candidate)
    if trailing <= 0:
        return 0
    if trailing > 24 * 60:
        return 1
    return 2


def _pick_best_combined_candidate(
    coin: str,
    forced_exchange: Optional[str],
    candidates: list[CombinedExchangeCandidate],
    exchange_priority: Optional[Sequence[str]] = None,
) -> CombinedExchangeCandidate:
    if not candidates:
        raise ValueError(f"No exchange data found at all for coin {coin}. Skipping.")
    if forced_exchange:
        chosen = [candidate for candidate in candidates if candidate.exchange == forced_exchange]
        if not chosen:
            raise ValueError(
                f"Forced exchange {forced_exchange} returned no usable data for coin {coin}."
            )
        return chosen[0]
    if len(candidates) == 1:
        return candidates[0]
    ordered_priority = list(exchange_priority or [candidate.exchange for candidate in candidates])
    priority_rank = {
        to_standard_exchange_name(exchange): rank
        for rank, exchange in enumerate(ordered_priority)
    }

    full_range = [candidate for candidate in candidates if candidate.full_range]
    if full_range:
        return min(
            full_range,
            key=lambda candidate: priority_rank.get(
                to_standard_exchange_name(candidate.exchange), len(priority_rank)
            ),
        )

    # Partial candidates still compete on data integrity: prefer candidates that
    # cover through requested end over trailing gaps, and prefer clean >24h
    # delisting tails over unclosed short trailing holes. Configuration order
    # only breaks exact quality ties; volume must never choose the candle source.
    return min(
        candidates,
        key=lambda candidate: (
            _combined_candidate_tail_rank(candidate),
            -int(candidate.coverage_count),
            int(candidate.gap_count),
            priority_rank.get(to_standard_exchange_name(candidate.exchange), len(priority_rank)),
        ),
    )


def _combined_candidate_selection_reason(
    chosen: CombinedExchangeCandidate,
    forced_exchange: Optional[str],
    candidates: Sequence[CombinedExchangeCandidate],
) -> str:
    if forced_exchange:
        return "forced_exchange"
    if len(candidates) == 1:
        return "only_usable_candidate"
    if chosen.full_range:
        return "configured_priority_among_full_range_candidates"
    best_tail_rank = min(_combined_candidate_tail_rank(candidate) for candidate in candidates)
    tail_peers = [
        candidate
        for candidate in candidates
        if _combined_candidate_tail_rank(candidate) == best_tail_rank
    ]
    if len(tail_peers) < len(candidates) and len(tail_peers) == 1:
        return (
            "covers_requested_end_over_trailing_gap"
            if best_tail_rank == 0
            else "delisting_tail_over_unclosed_trailing_gap"
        )
    best_coverage = max(int(candidate.coverage_count) for candidate in tail_peers)
    coverage_peers = [
        candidate for candidate in tail_peers if int(candidate.coverage_count) == best_coverage
    ]
    if len(coverage_peers) == 1:
        return "highest_partial_coverage"
    best_gap_count = min(int(candidate.gap_count) for candidate in coverage_peers)
    if sum(int(candidate.gap_count) == best_gap_count for candidate in coverage_peers) == 1:
        return "fewest_gaps_at_best_partial_coverage"
    return "configured_priority_after_partial_quality_tie"


def _combined_summary_from_result(
    *,
    coin: str,
    exchange: str,
    symbol: Optional[str],
    result,
    effective_start_ts: int,
    end_ts: int,
    source_layer: str,
) -> tuple[CombinedExchangeCandidate, CombinedCandidateSummary]:
    ex, df, coverage_count, gap_count, total_volume = result
    if not df.empty:
        timestamps = df["timestamp"].to_numpy(copy=False)
        if "valid" in df:
            observed = df["valid"].eq(True).to_numpy(dtype=bool, copy=False)
            if observed.any():
                first_ts = int(timestamps[int(observed.argmax())])
                last_ts = int(timestamps[-1 - int(observed[::-1].argmax())])
            else:
                first_ts, last_ts = None, None
        else:
            first_ts = int(timestamps[0])
            last_ts = int(timestamps[-1])
    else:
        first_ts, last_ts = None, None
    requested_rows = int((int(end_ts) - int(effective_start_ts)) // 60_000) + 1
    remaining_gap_count = max(0, requested_rows - int(coverage_count))
    if last_ts is None:
        trailing_gap_count = requested_rows
    elif last_ts < int(end_ts):
        trailing_gap_count = int((int(end_ts) - int(last_ts)) // 60_000)
    else:
        trailing_gap_count = 0
    full_range = (
        first_ts == int(effective_start_ts)
        and last_ts == int(end_ts)
        and int(gap_count) == 0
        and remaining_gap_count == 0
    )
    effective_gap_count = int(gap_count) if full_range else max(int(gap_count), remaining_gap_count)
    status = "eligible" if full_range else "partial"
    remaining_gaps = ()
    if not full_range:
        gaps = []
        if first_ts is not None and first_ts > int(effective_start_ts):
            gaps.append({"start_ts": int(effective_start_ts), "end_ts": int(first_ts - 60_000)})
        if last_ts is not None and last_ts < int(end_ts):
            gaps.append({"start_ts": int(last_ts + 60_000), "end_ts": int(end_ts)})
        remaining_gaps = tuple(gaps)
    summary = CombinedCandidateSummary(
        coin=coin,
        exchange=ex,
        symbol=symbol,
        status=status,
        rows=int(len(df)),
        coverage_count=int(coverage_count),
        gap_count=effective_gap_count,
        total_volume=float(total_volume),
        first_ts=first_ts,
        last_ts=last_ts,
        source_layers_used=(source_layer,),
        remaining_gaps=remaining_gaps,
        reason=None if full_range else "partial_window",
        gap_class=None if full_range else "remote_fetch_gap",
    )
    candidate = CombinedExchangeCandidate(
        exchange=ex,
        df=df,
        coverage_count=int(coverage_count),
        gap_count=effective_gap_count,
        total_volume=float(total_volume),
        full_range=full_range,
        summary=summary,
        trailing_gap_count=trailing_gap_count,
    )
    return candidate, summary


def _ineligible_combined_summary(
    *,
    coin: str,
    exchange: str,
    symbol: Optional[str],
    reason: str,
    gap_class: str,
    effective_start_ts: int,
    end_ts: int,
) -> CombinedCandidateSummary:
    return CombinedCandidateSummary(
        coin=coin,
        exchange=exchange,
        symbol=symbol,
        status="ineligible",
        rows=0,
        coverage_count=0,
        gap_count=int((int(end_ts) - int(effective_start_ts)) // 60_000) + 1,
        total_volume=0.0,
        first_ts=None,
        last_ts=None,
        source_layers_used=(),
        remaining_gaps=({"start_ts": int(effective_start_ts), "end_ts": int(end_ts)},),
        reason=reason,
        gap_class=gap_class,
    )


def _resolve_combined_market_settings(
    *,
    coin: str,
    best_exchange: str,
    market_settings_sources: Dict[str, str],
    om_dict: Dict[str, HLCVManager],
    per_coin_warmups: dict,
    default_warm: int,
) -> dict:
    settings_exchange = market_settings_sources.get(coin, best_exchange)
    if settings_exchange != best_exchange:
        settings_om = om_dict.get(settings_exchange)
        if settings_om is None:
            logging.warning(
                f"{coin}: market_settings_sources exchange '{settings_exchange}' not available, "
                f"falling back to OHLCV source '{best_exchange}'"
            )
            settings_exchange = best_exchange
        else:
            try:
                if not settings_om.has_coin(coin):
                    raise LookupError("market identifier unavailable on settings source")
                best_symbol = om_dict[best_exchange].get_symbol(coin)
                settings_symbol = settings_om.get_symbol(coin)
                best_market = om_dict[best_exchange].get_market_specific_settings(coin)
                settings_market = settings_om.get_market_specific_settings(coin)
                if market_denomination_identity(
                    settings_symbol,
                    exchange=settings_exchange,
                    market=settings_market,
                ) != market_denomination_identity(
                    best_symbol,
                    exchange=best_exchange,
                    market=best_market,
                ):
                    raise LookupError(
                        "market denomination differs from OHLCV source "
                        f"({settings_symbol} vs {best_symbol})"
                    )
            except LookupError as exc:
                logging.warning(
                    f"{coin}: cannot use market_settings_sources exchange "
                    f"'{settings_exchange}' ({exc}); falling back to OHLCV source "
                    f"'{best_exchange}'"
                )
                settings_exchange = best_exchange
            except (MarketIdentifierExchangeMismatch, UnknownMarketIdentifier):
                logging.warning(
                    f"{coin}: not listed on market_settings_sources exchange '{settings_exchange}', "
                    f"falling back to OHLCV source '{best_exchange}'"
                )
                settings_exchange = best_exchange

    mss = om_dict[settings_exchange].get_market_specific_settings(coin)
    mss["exchange"] = to_standard_exchange_name(settings_exchange)
    if settings_exchange != best_exchange:
        mss["ohlcv_source"] = to_standard_exchange_name(best_exchange)
        logging.info(f"{coin}: OHLCV from {best_exchange}, market settings from {settings_exchange}")
    mss["warmup_minutes"] = int(per_coin_warmups.get(coin, default_warm))
    mss["warmup_minutes_source"] = "history"
    return mss


async def _resolve_combined_coin(
    *,
    coin: str,
    sem: asyncio.Semaphore,
    base_start_ts: int,
    end_ts: int,
    tradfi_for_stock_perps: bool,
    forced_sources: Dict[str, str],
    market_settings_sources: Dict[str, str],
    exchanges_to_consider: Sequence[str],
    normalization_candidate_exchanges: Sequence[str],
    om_dict: Dict[str, HLCVManager],
    per_coin_warmups: dict,
    default_warm: int,
    force_refetch_gaps: bool,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    use_v2_local: bool = True,
    candidate_report: list[dict] | None = None,
) -> Optional[CombinedCoinResolution]:
    async with sem:
        plan = _plan_combined_coin(
            coin=coin,
            base_start_ts=base_start_ts,
            end_ts=end_ts,
            tradfi_for_stock_perps=tradfi_for_stock_perps,
            forced_sources=forced_sources,
            exchanges_to_consider=exchanges_to_consider,
            normalization_candidate_exchanges=normalization_candidate_exchanges,
        )
        if plan is None:
            return None
        for ex in plan.candidate_exchanges:
            if ex not in om_dict:
                raise ValueError(f"Unknown exchange '{ex}' requested for coin {coin}")

        try:
            candidates = await _load_combined_coin_candidates(
                plan=plan,
                om_dict=om_dict,
                end_ts=end_ts,
                force_refetch_gaps=force_refetch_gaps,
                catalog=catalog,
                store=store,
                exchanges_to_consider=exchanges_to_consider,
                use_v2_local=use_v2_local,
                candidate_report=candidate_report,
            )
            selection_exchange_set = set(plan.selection_exchanges)
            selection_candidates = [
                candidate
                for candidate in candidates
                if candidate.exchange in selection_exchange_set
            ]
            if not selection_candidates:
                if is_offline():
                    raise OfflineDataError(
                        f"Offline candles unavailable for {coin} on {list(plan.selection_exchanges)}; "
                        f"{ts_to_date(plan.effective_start_ts)}..{ts_to_date(end_ts)}; cache=caches/ohlcvs"
                    )
                if plan.forced_exchange:
                    raise ValueError(
                        f"No exchange data found for coin {coin} on forced exchange {plan.forced_exchange}."
                    )
                logging.info(f"No exchange data found at all for coin {coin}. Skipping.")
                return None

            best_candidate = _pick_best_combined_candidate(
                coin,
                plan.forced_exchange,
                selection_candidates,
                exchange_priority=plan.selection_exchanges,
            )
            selection_reason = _combined_candidate_selection_reason(
                best_candidate, plan.forced_exchange, selection_candidates
            )
            logging.info(
                f"{coin} exchange preference: "
                f"{[candidate.exchange for candidate in selection_candidates]}"
            )
            market_settings = _resolve_combined_market_settings(
                coin=coin,
                best_exchange=best_candidate.exchange,
                market_settings_sources=market_settings_sources,
                om_dict=om_dict,
                per_coin_warmups=per_coin_warmups,
                default_warm=default_warm,
            )
            return CombinedCoinResolution(
                coin=coin,
                best_exchange=best_candidate.exchange,
                best_df=best_candidate.df,
                market_settings=market_settings,
                candidates=tuple(candidates),
                selection_reason=selection_reason,
            )
        except Exception as e:
            logging.error(f"Error processing coin {coin}: {e}")
            traceback.print_exc()
            raise


async def _load_combined_coin_candidates(
    *,
    plan: CombinedCoinPlan,
    om_dict: Dict[str, HLCVManager],
    end_ts: int,
    force_refetch_gaps: bool,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    exchanges_to_consider: Sequence[str],
    use_v2_local: bool = True,
    candidate_report: list[dict] | None = None,
) -> list[CombinedExchangeCandidate]:
    tasks = []
    position_map = {ex0: (1 + i) for i, ex0 in enumerate(exchanges_to_consider)}
    selection_exchange_set = set(plan.selection_exchanges)
    normalization_start_ts = _normalization_candidate_start_ts(
        plan.effective_start_ts,
        end_ts,
    )
    start_ts_by_exchange = {
        ex: (
            plan.effective_start_ts
            if ex in selection_exchange_set
            else normalization_start_ts
        )
        for ex in plan.candidate_exchanges
    }
    for ex in plan.candidate_exchanges:
        tasks.append(
            asyncio.create_task(
                fetch_data_for_coin_and_exchange(
                    plan.coin,
                    ex,
                    om_dict[ex],
                    start_ts_by_exchange[ex],
                    end_ts,
                    progress_position=position_map.get(ex, 1),
                    catalog=catalog,
                    store=store,
                    use_v2_local=use_v2_local,
                )
            )
        )
    results = await asyncio.gather(*tasks, return_exceptions=True)
    if plan.forced_exchange:
        forced_idx = plan.candidate_exchanges.index(plan.forced_exchange)
        forced_result = results[forced_idx]
        if isinstance(forced_result, Exception):
            raise RuntimeError(
                f"Forced exchange {plan.forced_exchange} failed for coin {plan.coin}"
            ) from forced_result

    candidates: list[CombinedExchangeCandidate] = []
    for ex, result in zip(plan.candidate_exchanges, results):
        source_unavailable = isinstance(result, SourceHistoryUnavailable)
        symbol = None
        try:
            symbol = om_dict[ex].get_symbol(plan.coin) if om_dict[ex].has_coin(plan.coin) else None
        except Exception:
            symbol = None
        if isinstance(result, Exception):
            if is_offline():
                raise result
            if source_unavailable:
                logging.warning("%s: candle source %s has unverified history; unavailable",
                                plan.coin, ex)
                result = None
            elif ex in selection_exchange_set:
                raise RuntimeError(f"Exchange {ex} failed for coin {plan.coin}") from result
            else:
                summary = _ineligible_combined_summary(
                    coin=plan.coin,
                    exchange=ex,
                    symbol=symbol,
                    reason=f"normalization_candidate_fetch_failed:{type(result).__name__}",
                    gap_class="unknown",
                    effective_start_ts=start_ts_by_exchange[ex],
                    end_ts=end_ts,
                )
                if candidate_report is not None:
                    candidate_report.append(summary.to_dict())
                logging.warning(
                    "%s: optional normalization candidate %s failed (%s)",
                    plan.coin,
                    ex,
                    type(result).__name__,
                )
                continue
        if result is None:
            summary = _ineligible_combined_summary(
                coin=plan.coin,
                exchange=ex,
                symbol=symbol,
                reason="unverified_source_history" if source_unavailable else "unavailable",
                gap_class="unknown",
                effective_start_ts=start_ts_by_exchange[ex],
                end_ts=end_ts,
            )
            if candidate_report is not None:
                candidate_report.append(summary.to_dict())
            continue
        source_layer = "v2_store" if use_v2_local else "source_dir"
        candidate, summary = _combined_summary_from_result(
            coin=plan.coin,
            exchange=ex,
            symbol=symbol,
            result=result,
            effective_start_ts=start_ts_by_exchange[ex],
            end_ts=end_ts,
            source_layer=source_layer,
        )
        candidates.append(candidate)
        if candidate_report is not None:
            candidate_report.append(summary.to_dict())
    return candidates


async def _load_combined_btc_prices(
    *,
    exchanges_to_consider: Sequence[str],
    timestamps: np.ndarray,
    effective_start_date: str,
    end_date: str,
    gap_tolerance_ohlcvs_minutes: float,
    force_refetch_gaps: bool,
    catalog: OhlcvCatalog,
    store: OhlcvStore,
    ohlcv_source_dir: str | None = None,
    use_v2_local: bool = True,
    required: bool = True,
) -> tuple[pd.DataFrame, Optional[str]]:
    # Preserve Binance priority when selected, but use other configured venues
    # before the fallback in both online and offline preparation.
    configured = list(dict.fromkeys(exchanges_to_consider))
    btc_candidates = (["binanceusdm"] if "binanceusdm" in configured else [])
    btc_candidates.extend(exchange for exchange in configured if exchange != "binanceusdm")
    if "binanceusdm" not in btc_candidates:
        btc_candidates.append("binanceusdm")

    btc_source_exchange = None
    for btc_exchange in btc_candidates:
        btc_om = HLCVManager(
            btc_exchange,
            effective_start_date,
            end_date,
            gap_tolerance_ohlcvs_minutes=gap_tolerance_ohlcvs_minutes,
            force_refetch_gaps=force_refetch_gaps,
            ohlcv_source_dir=ohlcv_source_dir if not use_v2_local else None,
        )
        try:
            btc_om.update_timestamp_range(int(timestamps[0]), int(timestamps[-1]))
            logging.info(
                "loading BTC/USD prices from %s for range %s to %s",
                btc_exchange,
                ts_to_date(int(timestamps[0])),
                ts_to_date(int(timestamps[-1])),
            )
            await btc_om.load_markets()
            if not btc_om.has_coin("BTC"):
                continue
            if not use_v2_local:
                btc_df = await btc_om.get_ohlcvs("BTC", source_dir_only=True)
                if btc_df.empty:
                    continue
            else:
                btc_symbol = btc_om.get_symbol("BTC")
                btc_rng = await _resolve_v2_store_range(
                    om=btc_om,
                    catalog=catalog,
                    store=store,
                    exchange=to_standard_exchange_name(btc_exchange),
                    coin="BTC",
                    symbol=btc_symbol,
                    start_ts=int(timestamps[0]),
                    end_ts=int(timestamps[-1]),
                    allow_remote_fetch=not is_offline(),
                    local_hit_log_label="combined BTC v2 local hit",
                    remote_fetch_log_label="combined BTC fetching missing range",
                )
                btc_df = (
                    pd.DataFrame(
                        {
                            "timestamp": btc_rng.timestamps,
                            "close": btc_rng.values[:, 2].astype(np.float64, copy=False),
                            "valid": btc_rng.valid,
                        }
                    )
                    if btc_rng is not None
                    else pd.DataFrame()
                )
            if not btc_df.empty:
                if not _btc_candidate_covers_range(
                    btc_df, btc_exchange, int(timestamps[0]), int(timestamps[-1])
                ):
                    continue
                if "valid" in btc_df:
                    btc_df = btc_df.loc[btc_df["valid"].eq(True)]
                btc_source_exchange = btc_exchange
                return btc_df.loc[:, ["timestamp", "close"]], btc_source_exchange
            logging.warning(
                "BTC/USD fetch returned empty for %s (start=%s end=%s)",
                btc_exchange,
                btc_om.start_date,
                btc_om.end_date,
            )
        except OfflineDataError as exc:
            logging.info("[offline] BTC candidate unavailable on %s: %s", btc_exchange, exc)
        finally:
            await btc_om.aclose()
            if btc_om.cc:
                await btc_om.cc.close()
    if required:
        require_online(
            f"BTC benchmark {ts_to_date(int(timestamps[0]))}..{ts_to_date(int(timestamps[-1]))} "
            f"on {btc_candidates}; cache=caches/ohlcvs or backtest.ohlcv_source_dir"
        )
    return pd.DataFrame(), btc_source_exchange


async def fetch_data_for_coin_and_exchange(
    coin: str,
    ex: str,
    om: HLCVManager,
    effective_start_ts: int,
    end_ts: int,
    *,
    progress_position: int = 1,
    catalog: OhlcvCatalog | None = None,
    store: OhlcvStore | None = None,
    use_v2_local: bool = False,
):
    t0 = time.monotonic()
    # Calculate approximate number of days for better visibility
    days_approx = max(1, (end_ts - effective_start_ts) // (24 * 60 * 60 * 1000))

    # Stock perps (xyz:*) are only available on Hyperliquid
    if coin.startswith("xyz:") and ex != "hyperliquid":
        logging.debug(
            "%s candles fetch skip coin=%s reason=stock_perp_only_on_hyperliquid",
            ex,
            coin,
        )
        return None

    logging.info(
        "%s candles load start coin=%s range=%s..%s (~%d days)",
        ex,
        coin,
        ts_to_date(effective_start_ts),
        ts_to_date(end_ts),
        days_approx,
    )

    if not om.has_coin(coin):
        logging.info(
            "%s candles load skip coin=%s reason=missing_market elapsed_s=%.1f",
            ex,
            coin,
            time.monotonic() - t0,
        )
        return None
    if use_v2_local and catalog is not None and store is not None:
        symbol = om.get_symbol(coin)
        rng = await _resolve_v2_store_range(
            om=om,
            catalog=catalog,
            store=store,
            exchange=to_standard_exchange_name(ex),
            coin=coin,
            symbol=symbol,
            start_ts=effective_start_ts,
            end_ts=end_ts,
            allow_remote_fetch=not is_offline(),
            allow_partial_window=True,
            local_hit_log_label="combined v2 local hit",
            remote_fetch_log_label="combined v2 fetching missing range",
        )
        if rng is None:
            logging.info(
                "%s candles load unavailable coin=%s elapsed_s=%.1f",
                ex,
                coin,
                time.monotonic() - t0,
            )
            return None
        df, gap_count = _dense_hlcv_frame_from_sparse_v2_range(rng)
        coverage_count = int(rng.valid.sum())
        total_volume = float(df["volume"].sum())
        logging.info(
            "%s candles load ok coin=%s rows=%d gaps=%d source=v2_store elapsed_s=%.1f",
            ex,
            coin,
            coverage_count,
            gap_count,
            time.monotonic() - t0,
        )
        return (ex, df, coverage_count, gap_count, total_volume)
    om.update_date_range(effective_start_ts, end_ts)
    df = await om.get_ohlcvs(
        coin, source_dir_only=bool(getattr(om, "ohlcv_source_dir", None) and not use_v2_local)
    )
    if df.empty:
        logging.info(
            "%s candles load empty coin=%s elapsed_s=%.1f",
            ex,
            coin,
            time.monotonic() - t0,
        )
        return None
    df = df[(df.timestamp >= effective_start_ts) & (df.timestamp <= end_ts)].reset_index(drop=True)
    if df.empty:
        logging.info(
            "%s candles load empty_after_clip coin=%s elapsed_s=%.1f",
            ex,
            coin,
            time.monotonic() - t0,
        )
        return None
    coverage_count = len(df)
    intervals = np.diff(df["timestamp"].values)
    gap_count = sum((gap // 60_000) - 1 for gap in intervals if gap > 60_000)
    total_volume = df["volume"].sum()
    source_layer = "source_dir" if getattr(om, "ohlcv_source_dir", None) else "remote"
    logging.info(
        "%s candles load ok coin=%s rows=%d gaps=%d source=%s elapsed_s=%.1f",
        ex,
        coin,
        coverage_count,
        gap_count,
        source_layer,
        time.monotonic() - t0,
    )
    return (ex, df, coverage_count, gap_count, total_volume)


async def compute_exchange_volume_ratios(
    exchanges: List[str],
    coins: List[str],
    start_date: str,
    end_date: str,
    om_dict: Dict[str, HLCVManager] = None,
) -> Dict[Tuple[str, str], float]:
    if om_dict is None:
        om_dict = {ex: HLCVManager(ex, start_date, end_date) for ex in exchanges}
        await asyncio.gather(*[om_dict[ex].load_markets() for ex in om_dict])
    assert all([ex in om_dict for ex in exchanges])
    exchange_pairs = []
    for i, ex0 in enumerate(sorted(exchanges)):
        for ex1 in exchanges[i + 1 :]:
            exchange_pairs.append((ex0, ex1))

    all_data = {}

    for coin in coins:
        if not all(om_dict[ex].has_coin(coin) for ex in exchanges):
            continue

        tasks = []
        for ex in exchanges:
            om = om_dict[ex]
            om.update_date_range(start_date, end_date)
            tasks.append(om.get_ohlcvs(coin))

        dfs = await asyncio.gather(*tasks)
        for i, df in enumerate(dfs):
            if df is None or df.empty:
                dfs[i] = pd.DataFrame()

        if any(df.empty for df in dfs):
            continue

        daily_volumes = []
        for df in dfs:
            df["day"] = df["timestamp"] // 86_400_000
            grouped = df.groupby("day", as_index=False)["volume"].sum()
            daily_dict = dict(zip(grouped["day"], grouped["volume"]))
            daily_volumes.append(daily_dict)

        sets_of_days = [set(dv.keys()) for dv in daily_volumes]
        common_days = set.intersection(*sets_of_days)
        if not common_days:
            continue

        coin_data = {}
        for ex0, ex1 in exchange_pairs:
            i0 = exchanges.index(ex0)
            i1 = exchanges.index(ex1)
            sum0 = sum(daily_volumes[i0][day] for day in common_days)
            sum1 = sum(daily_volumes[i1][day] for day in common_days)
            ratio = (sum0 / sum1) if sum1 > 0 else 0.0
            coin_data[(ex0, ex1)] = ratio

        if coin_data:
            all_data[coin] = coin_data

    averages = {}
    if not all_data:
        return averages

    used_pairs = set()
    for coin in all_data:
        for pair in all_data[coin]:
            used_pairs.add(pair)

    for pair in used_pairs:
        ratios_for_pair = []
        for coin in all_data:
            if pair in all_data[coin]:
                ratios_for_pair.append(all_data[coin][pair])
        averages[pair] = float(np.mean(ratios_for_pair)) if ratios_for_pair else 0.0

    return averages


def _timestamp_volume_dict_from_candidate_df(
    df: pd.DataFrame,
    *,
    start_ts: int,
    end_ts: int,
) -> dict[int, float]:
    if df is None or df.empty:
        return {}
    mask = (df["timestamp"] >= int(start_ts)) & (df["timestamp"] <= int(end_ts))
    if "valid" in df.columns:
        mask &= df["valid"].eq(True)
    clipped = df.loc[mask, ["timestamp", "volume"]].dropna(subset=["volume"]).copy()
    if clipped.empty:
        return {}
    grouped = clipped.groupby("timestamp", as_index=False)["volume"].sum()
    return {
        int(timestamp): float(volume)
        for timestamp, volume in zip(
            grouped["timestamp"].to_numpy(), grouped["volume"].to_numpy()
        )
    }


def compute_exchange_volume_ratios_from_candidates(
    exchanges: Sequence[str],
    coins: Sequence[str],
    candidates_by_coin: Dict[str, Sequence[CombinedExchangeCandidate]],
    start_ts: int,
    end_ts: int,
) -> Dict[Tuple[str, str], float]:
    """Compatibility wrapper whose ``end_ts`` remains inclusive."""
    ratios, _diagnostics = compute_exchange_volume_ratios_with_diagnostics(
        exchanges,
        coins,
        candidates_by_coin,
        int(start_ts),
        int(end_ts) + 60_000,
    )
    return ratios


def _select_volume_reference_exchange(
    exchange_counts: Dict[str, int], configured_priority: Sequence[str]
) -> str:
    selected = {to_standard_exchange_name(exchange) for exchange in exchange_counts}
    for exchange in configured_priority:
        normalized = to_standard_exchange_name(exchange)
        if normalized in selected:
            return normalized
    if selected:
        return sorted(selected)[0]
    raise ValueError("cannot select volume normalization reference without a selected exchange")


def compute_exchange_volume_ratios_with_diagnostics(
    exchanges: Sequence[str],
    coins: Sequence[str],
    candidates_by_coin: Dict[str, Sequence[CombinedExchangeCandidate]],
    start_ts: int,
    end_ts_exclusive: int,
) -> tuple[Dict[Tuple[str, str], float], dict]:
    """Estimate exchange quote-volume ratios from robust complete-day overlap.

    Each coin contributes the median of its eligible daily log ratios. The pair
    estimate is the median across coin estimates, preventing one high-volume or
    anomalous market from dominating the normalization factor.
    """
    minute_ms = 60_000
    day_ms = 24 * 60 * minute_ms
    window_start_ts = int((int(start_ts) + day_ms - 1) // day_ms * day_ms)
    window_end_ts_exclusive = int(int(end_ts_exclusive) // day_ms * day_ms)
    window_days = max(0, (window_end_ts_exclusive - window_start_ts) // day_ms)
    if window_days <= 0:
        raise ValueError(
            "cannot normalize volumes: no complete UTC days in estimation window "
            f"[{start_ts}, {end_ts_exclusive})"
        )

    ordered_exchanges = sorted({to_standard_exchange_name(ex) for ex in exchanges})
    exchange_pairs: list[tuple[str, str]] = []
    for i, ex0 in enumerate(ordered_exchanges):
        for ex1 in ordered_exchanges[i + 1 :]:
            exchange_pairs.append((ex0, ex1))

    pair_coin_logs: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    pair_daily_logs: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(dict)
    pair_excluded: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    pair_overlap_windows: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    pair_potential_counts: dict[tuple[str, str], int] = defaultdict(int)
    minimum_common_rows = int(np.ceil(1440 * VOLUME_NORMALIZATION_MIN_COMMON_FRACTION))

    for coin in coins:
        candidate_map = {
            to_standard_exchange_name(candidate.exchange): candidate
            for candidate in candidates_by_coin.get(coin, ())
        }

        timestamp_volumes = {}
        for ex in sorted(set(ordered_exchanges).intersection(candidate_map)):
            volume_by_timestamp = _timestamp_volume_dict_from_candidate_df(
                candidate_map[ex].df,
                start_ts=window_start_ts,
                end_ts=window_end_ts_exclusive - minute_ms,
            )
            if volume_by_timestamp:
                timestamp_volumes[ex] = volume_by_timestamp

        for ex0, ex1 in exchange_pairs:
            pair = (ex0, ex1)
            if ex0 in candidate_map and ex1 in candidate_map:
                pair_potential_counts[pair] += 1
            if ex0 not in timestamp_volumes or ex1 not in timestamp_volumes:
                if ex0 in candidate_map and ex1 in candidate_map:
                    pair_excluded[pair][coin] = "no_valid_volume_in_window"
                continue
            pair_common_timestamps = set(timestamp_volumes[ex0]).intersection(
                timestamp_volumes[ex1]
            )
            if not pair_common_timestamps:
                pair_excluded[pair][coin] = "no_common_valid_timestamps"
                continue

            pair_first_ts = max(
                min(timestamp_volumes[ex0]),
                min(timestamp_volumes[ex1]),
                window_start_ts,
            )
            pair_last_ts = min(
                max(timestamp_volumes[ex0]),
                max(timestamp_volumes[ex1]),
                window_end_ts_exclusive - minute_ms,
            )
            pair_window_start_ts = int(
                (pair_first_ts + day_ms - 1) // day_ms * day_ms
            )
            pair_window_end_ts_exclusive = _complete_utc_day_window_end_exclusive(
                pair_last_ts
            )
            pair_window_days = max(
                0,
                (pair_window_end_ts_exclusive - pair_window_start_ts) // day_ms,
            )
            minimum_eligible_days = (
                max(
                    1,
                    int(
                        np.ceil(
                            pair_window_days
                            * VOLUME_NORMALIZATION_MIN_ELIGIBLE_DAYS_FRACTION
                        )
                    ),
                )
                if pair_window_days > 0
                else 0
            )
            pair_overlap_windows[pair][coin] = {
                "window_start_ts": pair_window_start_ts,
                "window_end_ts_exclusive": pair_window_end_ts_exclusive,
                "window_days": int(pair_window_days),
                "minimum_eligible_days": int(minimum_eligible_days),
            }
            if pair_window_days <= 0:
                pair_excluded[pair][coin] = "no_complete_overlap_days"
                continue

            daily: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
            for timestamp in pair_common_timestamps:
                day_start = int(timestamp // day_ms * day_ms)
                bucket = daily[day_start]
                bucket[0] += 1.0
                bucket[1] += float(timestamp_volumes[ex0][timestamp])
                bucket[2] += float(timestamp_volumes[ex1][timestamp])

            daily_logs = []
            for day_start in range(
                pair_window_start_ts, pair_window_end_ts_exclusive, day_ms
            ):
                common_count, sum0, sum1 = daily.get(day_start, [0.0, 0.0, 0.0])
                if (
                    int(common_count) < minimum_common_rows
                    or not np.isfinite(sum0)
                    or not np.isfinite(sum1)
                    or sum0 <= 0.0
                    or sum1 <= 0.0
                ):
                    continue
                daily_logs.append(float(np.log(sum0 / sum1)))

            if len(daily_logs) < minimum_eligible_days:
                pair_excluded[pair][coin] = (
                    f"insufficient_complete_days:{len(daily_logs)}/{minimum_eligible_days}"
                )
                continue
            pair_coin_logs[pair][coin] = float(np.median(daily_logs))
            pair_daily_logs[pair][coin] = daily_logs

    ratios: Dict[Tuple[str, str], float] = {}
    pair_estimates = {}
    for pair in exchange_pairs:
        potential_count = int(pair_potential_counts.get(pair, 0))
        required_contributors = min(VOLUME_NORMALIZATION_MIN_CONTRIBUTORS, len(coins))
        contributor_logs = pair_coin_logs.get(pair, {})
        pair_key = f"{pair[0]}/{pair[1]}"
        pair_payload = {
            "potential_contributors": potential_count,
            "required_contributors": required_contributors,
            "contributors": {
                coin: {
                    "ratio": float(np.exp(log_ratio)),
                    "eligible_days": len(pair_daily_logs[pair][coin]),
                    **pair_overlap_windows[pair][coin],
                    "daily_log_ratio_mad": float(
                        np.median(
                            np.abs(
                                np.asarray(pair_daily_logs[pair][coin], dtype=np.float64)
                                - np.median(pair_daily_logs[pair][coin])
                            )
                        )
                    ),
                }
                for coin, log_ratio in sorted(contributor_logs.items())
            },
            "excluded": dict(sorted(pair_excluded.get(pair, {}).items())),
            "overlap_windows": dict(sorted(pair_overlap_windows.get(pair, {}).items())),
        }
        if required_contributors > 0 and len(contributor_logs) >= required_contributors:
            logs = np.asarray(list(contributor_logs.values()), dtype=np.float64)
            pair_log_median = float(np.median(logs))
            ratio = float(np.exp(pair_log_median))
            ratios[pair] = ratio
            pair_payload.update(
                {
                    "ratio": ratio,
                    "coin_log_ratio_median": pair_log_median,
                    "coin_log_ratio_mad": float(
                        np.median(np.abs(logs - pair_log_median))
                    ),
                }
            )
        else:
            pair_payload["rejection_reason"] = (
                "no_shared_candidate_coins"
                if potential_count == 0
                else f"insufficient_contributors:{len(contributor_logs)}/{required_contributors}"
            )
        pair_estimates[pair_key] = pair_payload

    diagnostics = {
        "method": "median_log_daily_quote_volume_ratio",
        "lookback_days": VOLUME_NORMALIZATION_LOOKBACK_DAYS,
        "window_start_ts": window_start_ts,
        "window_end_ts_exclusive": window_end_ts_exclusive,
        "window_days": int(window_days),
        "minimum_daily_common_fraction": VOLUME_NORMALIZATION_MIN_COMMON_FRACTION,
        "minimum_eligible_days_fraction": VOLUME_NORMALIZATION_MIN_ELIGIBLE_DAYS_FRACTION,
        "minimum_eligible_days_basis": "per_coin_exchange_pair_complete_overlap",
        "minimum_common_rows_per_day": minimum_common_rows,
        "pair_estimates": pair_estimates,
    }
    return ratios, diagnostics


def _find_exchange_volume_scale_factor(
    adjacency: dict[str, dict[str, float]],
    source_exchange: str,
    target_exchange: str,
) -> Optional[float]:
    if source_exchange == target_exchange:
        return 1.0
    queue: list[tuple[str, float]] = [(source_exchange, 1.0)]
    seen = {source_exchange}
    while queue:
        exchange, factor = queue.pop(0)
        for next_exchange, next_factor in adjacency.get(exchange, {}).items():
            if next_exchange in seen:
                continue
            combined_factor = factor * next_factor
            if next_exchange == target_exchange:
                return combined_factor
            seen.add(next_exchange)
            queue.append((next_exchange, combined_factor))
    return None


def _build_exchange_volume_ratio_map(
    exchange_volume_ratios: Dict[Tuple[str, str], float],
    selected_exchanges: Sequence[str],
    reference_exchange: str,
    *,
    valid_coins: Sequence[str] | None = None,
) -> defaultdict[str, dict[str, float]]:
    exchanges = sorted({to_standard_exchange_name(ex) for ex in selected_exchanges})
    reference_exchange = to_standard_exchange_name(reference_exchange)
    exchange_volume_ratios_mapped: defaultdict[str, dict[str, float]] = defaultdict(dict)
    for ex in exchanges:
        exchange_volume_ratios_mapped[ex][ex] = 1.0

    adjacency: dict[str, dict[str, float]] = defaultdict(dict)
    for (raw_ex0, raw_ex1), raw_ratio in exchange_volume_ratios.items():
        ex0 = to_standard_exchange_name(raw_ex0)
        ex1 = to_standard_exchange_name(raw_ex1)
        ratio = float(raw_ratio)
        if ex0 not in exchanges or ex1 not in exchanges:
            continue
        if not np.isfinite(ratio) or ratio <= 0.0:
            continue
        # Stored ratio is volume(ex0) / volume(ex1). Scale factors are target/source.
        adjacency[ex0][ex1] = 1.0 / ratio
        adjacency[ex1][ex0] = ratio

    missing_exchanges = []
    for ex in exchanges:
        factor = _find_exchange_volume_scale_factor(adjacency, ex, reference_exchange)
        if factor is None:
            missing_exchanges.append(ex)
            continue
        exchange_volume_ratios_mapped[ex][reference_exchange] = factor

    if missing_exchanges:
        available_pairs = sorted(
            f"{to_standard_exchange_name(ex0)}:{to_standard_exchange_name(ex1)}"
            for ex0, ex1 in exchange_volume_ratios
        )
        raise ValueError(
            "cannot normalize volumes: no overlapping valid candidate candles connecting "
            f"exchange(s) {missing_exchanges} to reference {reference_exchange} "
            f"(selected exchanges: {exchanges}; available ratio pairs: {available_pairs}; "
            f"coins: {list(valid_coins or [])})"
        )

    return exchange_volume_ratios_mapped


__all__ = [
    "HLCV_PREPARATION_ALGORITHM_VERSION",
    "HLCVManager",
    "prepare_hlcvs",
    "prepare_hlcvs_combined",
    "compute_exchange_volume_ratios",
    "compute_exchange_volume_ratios_from_candidates",
    "compute_exchange_volume_ratios_with_diagnostics",
]
