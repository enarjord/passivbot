from __future__ import annotations

import calendar
from contextlib import contextmanager
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np
import portalocker  # type: ignore

from ohlcv_catalog import OhlcvCatalog, ChunkRecord


BACKTEST_OHLCV_DTYPE = np.float32
BACKTEST_OHLCV_FIELDS = ("high", "low", "close", "volume")


def timeframe_to_interval_ms(timeframe: str) -> int:
    normalized = str(timeframe).strip().lower()
    if normalized == "1m":
        return 60_000
    if normalized == "1h":
        return 60 * 60_000
    raise ValueError(f"unsupported timeframe {timeframe!r}")


def month_start_ts(year: int, month: int) -> int:
    dt = datetime(year, month, 1, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def rows_in_month(year: int, month: int, timeframe: str) -> int:
    interval_ms = timeframe_to_interval_ms(timeframe)
    n_days = calendar.monthrange(year, month)[1]
    return (n_days * 24 * 60 * 60_000) // interval_ms


def month_key_for_ts(ts_ms: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(int(ts_ms) / 1000, tz=timezone.utc)
    return dt.year, dt.month


def month_end_ts(year: int, month: int, timeframe: str) -> int:
    return month_start_ts(year, month) + rows_in_month(year, month, timeframe) * timeframe_to_interval_ms(
        timeframe
    ) - timeframe_to_interval_ms(timeframe)


def month_offset(ts_ms: int, year: int, month: int, timeframe: str) -> int:
    start = month_start_ts(year, month)
    interval_ms = timeframe_to_interval_ms(timeframe)
    delta = int(ts_ms) - start
    if delta < 0 or delta % interval_ms != 0:
        raise ValueError(f"timestamp {ts_ms} is not aligned to {timeframe} in {year:04d}-{month:02d}")
    offset = delta // interval_ms
    max_rows = rows_in_month(year, month, timeframe)
    if not 0 <= offset < max_rows:
        raise ValueError(f"timestamp {ts_ms} out of month bounds for {year:04d}-{month:02d}")
    return int(offset)


def _sanitize_symbol(symbol: str) -> str:
    out = str(symbol).strip()
    for ch in ("/", ":", "\\"):
        out = out.replace(ch, "_")
    return out


@dataclass(frozen=True)
class MonthChunkPaths:
    body_path: Path
    valid_path: Path


@dataclass(frozen=True)
class OhlcvRange:
    timestamps: np.ndarray
    values: np.ndarray
    valid: np.ndarray


class OhlcvStore:
    def __init__(self, root: str | Path, catalog: OhlcvCatalog):
        self.root = Path(root)
        self.catalog = catalog
        self._verified_checksums: set[tuple] = set()
        self.root.mkdir(parents=True, exist_ok=True)

    def month_paths(self, exchange: str, timeframe: str, symbol: str, year: int, month: int) -> MonthChunkPaths:
        base = (
            self.root
            / "data"
            / str(exchange)
            / str(timeframe)
            / _sanitize_symbol(symbol)
            / f"{int(year):04d}"
        )
        base.mkdir(parents=True, exist_ok=True)
        stem = f"{int(month):02d}"
        return MonthChunkPaths(body_path=base / f"{stem}.npy", valid_path=base / f"{stem}.valid.npy")

    def ensure_month(
        self,
        exchange: str,
        timeframe: str,
        symbol: str,
        year: int,
        month: int,
        *,
        status: str = "open",
    ) -> MonthChunkPaths:
        paths = self.month_paths(exchange, timeframe, symbol, year, month)
        with self._chunk_write_lock(paths):
            return self._ensure_month_unlocked(exchange, timeframe, symbol, year, month, status=status)

    def _ensure_month_unlocked(
        self, exchange: str, timeframe: str, symbol: str, year: int, month: int,
        *, status: str = "open", replace: bool = False,
    ) -> MonthChunkPaths:
        """Initialize and register a chunk while its write lock is held."""
        paths = self.month_paths(exchange, timeframe, symbol, year, month)
        n_rows = rows_in_month(year, month, timeframe)
        fresh = not (
            paths.body_path.exists() or paths.valid_path.exists()
            or self.catalog.list_chunks(
                exchange, timeframe, symbol, month_start_ts(year, month), month_end_ts(year, month, timeframe)
            )
        )
        if replace or not paths.body_path.exists():
            body = np.lib.format.open_memmap(
                paths.body_path, mode="w+", dtype=BACKTEST_OHLCV_DTYPE, shape=(n_rows, 4)
            )
            body[:] = np.nan
            body.flush()
            del body
        if replace or not paths.valid_path.exists():
            valid = np.lib.format.open_memmap(
                paths.valid_path, mode="w+", dtype=np.bool_, shape=(n_rows,)
            )
            valid[:] = False
            valid.flush()
            del valid
        self.catalog.register_chunk(
            exchange=exchange,
            timeframe=timeframe,
            symbol=symbol,
            year=year,
            month=month,
            body_path=str(paths.body_path.resolve()),
            valid_path=str(paths.valid_path.resolve()),
            start_ts=month_start_ts(year, month),
            end_ts=month_end_ts(year, month, timeframe),
            rows=n_rows,
            status=status,
            checksum=self._compute_chunk_checksum(paths) if fresh else None,
        )
        return paths

    def _checksum_cache_keys_for_paths(self, paths: MonthChunkPaths, checksum: str) -> tuple:
        body_stat = paths.body_path.stat()
        valid_stat = paths.valid_path.stat()
        return (
            str(paths.body_path),
            str(checksum),
            int(body_stat.st_mtime_ns),
            int(body_stat.st_size),
            int(valid_stat.st_mtime_ns),
            int(valid_stat.st_size),
        )

    def _invalidate_verified_checksum_cache(self, body_path: str | Path) -> None:
        body_path_str = str(body_path)
        self._verified_checksums = {
            key for key in self._verified_checksums if key[0] != body_path_str
        }

    @contextmanager
    def _chunk_write_lock(self, paths: MonthChunkPaths) -> Iterator[None]:
        with portalocker.Lock(str(paths.body_path) + ".lock", timeout=30):
            yield

    def invalidate_chunk(self, chunk: ChunkRecord) -> None:
        paths = MonthChunkPaths(body_path=Path(chunk.body_path), valid_path=Path(chunk.valid_path))
        with self._chunk_write_lock(paths):
            self._invalidate_verified_checksum_cache(paths.body_path)
            body = np.load(paths.body_path, mmap_mode="r+")
            valid = np.load(paths.valid_path, mmap_mode="r+")
            try:
                body[:] = np.nan
                valid[:] = False
                body.flush()
                valid.flush()
            finally:
                del body
                del valid
            checksum = self._compute_chunk_checksum(paths)
            self.catalog.register_chunk(
                exchange=chunk.exchange,
                timeframe=chunk.timeframe,
                symbol=chunk.symbol,
                year=chunk.year,
                month=chunk.month,
                body_path=chunk.body_path,
                valid_path=chunk.valid_path,
                start_ts=chunk.start_ts,
                end_ts=chunk.end_ts,
                rows=chunk.rows,
                status=chunk.status,
                schema_version=chunk.schema_version,
                checksum=checksum,
            )

    def write_rows(
        self,
        exchange: str,
        timeframe: str,
        symbol: str,
        timestamps_ms: np.ndarray,
        values: np.ndarray,
        *,
        status: str = "open",
        clear_valid_range_ms: tuple[int, int] | None = None,
        preserve_existing: bool = False,
    ) -> int:
        """Write rows; explicit imports can preserve current valid rows under the lock."""
        if preserve_existing and clear_valid_range_ms is not None:
            raise ValueError("preserving existing rows cannot clear a valid range")
        ts_arr = np.asarray(timestamps_ms, dtype=np.int64)
        val_arr = np.asarray(values, dtype=np.float32)
        if ts_arr.ndim != 1:
            raise ValueError("timestamps_ms must be a 1D array")
        if val_arr.ndim != 2 or val_arr.shape[1] != 4:
            raise ValueError("values must have shape [n, 4]")
        if len(ts_arr) != len(val_arr):
            raise ValueError("timestamps_ms and values must have the same length")
        if len(ts_arr) == 0:
            return 0
        if np.any(np.diff(ts_arr) < 0):
            raise ValueError("timestamps_ms must be sorted ascending")
        interval_ms = timeframe_to_interval_ms(timeframe)
        if np.any(ts_arr % interval_ms != 0):
            raise ValueError(f"timestamps must align to {timeframe}")
        clear_start_ms: int | None = None
        clear_end_ms: int | None = None
        if clear_valid_range_ms is not None:
            clear_start_ms = int(clear_valid_range_ms[0])
            clear_end_ms = int(clear_valid_range_ms[1])
            if clear_end_ms < clear_start_ms:
                raise ValueError("clear_valid_range_ms end must be >= start")
            if clear_start_ms % interval_ms != 0 or clear_end_ms % interval_ms != 0:
                raise ValueError(f"clear_valid_range_ms must align to {timeframe}")

        grouped: dict[tuple[int, int], list[int]] = {}
        for idx, ts_ms in enumerate(ts_arr):
            grouped.setdefault(month_key_for_ts(int(ts_ms)), []).append(idx)

        written_rows = 0
        for (year, month), indices in grouped.items():
            paths = self.month_paths(exchange, timeframe, symbol, year, month)
            month_start = month_start_ts(year, month)
            month_end = month_end_ts(year, month, timeframe)
            max_rows = rows_in_month(year, month, timeframe)
            idx_arr = np.asarray(indices, dtype=np.int64)
            offsets = (ts_arr[idx_arr] - month_start) // interval_ms
            touched = np.zeros(max_rows, dtype=np.bool_)
            touched[offsets] = True
            clear_slice = None
            if clear_start_ms is not None and clear_end_ms is not None:
                clear_start = max(month_start, clear_start_ms)
                clear_end = min(month_end, clear_end_ms)
                if clear_start <= clear_end:
                    first = month_offset(clear_start, year, month, timeframe)
                    stop = month_offset(clear_end, year, month, timeframe) + 1
                    clear_slice = slice(first, stop)
                    touched[clear_slice] = True
            replaces_month = not preserve_existing and touched.all()
            with self._chunk_write_lock(paths):
                # Check the bytes being carried forward, even after a cached read.
                self._invalidate_verified_checksum_cache(paths.body_path)
                existing = self.catalog.list_chunks(exchange, timeframe, symbol, month_start, month_end)
                has_orphan_files = not existing and (paths.body_path.exists() or paths.valid_path.exists())
                replace_month = replaces_month or (has_orphan_files and not preserve_existing)
                if not replace_month:
                    for chunk in existing:
                        self._verify_chunk_checksum_unlocked(chunk, paths, use_cache=False)
                    if has_orphan_files:
                        raise ValueError("uncatalogued current OHLCV chunk; repair the catalog before import")
                if replace_month or not existing:
                    self._ensure_month_unlocked(
                        exchange, timeframe, symbol, year, month, status=status, replace=replace_month,
                    )
                body = np.load(paths.body_path, mmap_mode="r+")
                valid = np.load(paths.valid_path, mmap_mode="r+")
                try:
                    if clear_slice is not None and not replace_month:
                        body[clear_slice] = np.nan
                        valid[clear_slice] = False
                    if preserve_existing:
                        missing = ~np.asarray(valid[offsets], dtype=np.bool_)
                        idx_arr = idx_arr[missing]
                        offsets = offsets[missing]
                        indices = list(idx_arr)
                        if len(offsets) == 0:
                            continue
                    written_rows += len(offsets)
                    if len(np.unique(offsets)) != len(offsets):
                        for src_idx in indices:
                            offset = month_offset(int(ts_arr[src_idx]), year, month, timeframe)
                            body[offset] = val_arr[src_idx]
                            valid[offset] = True
                    else:
                        body[offsets] = val_arr[idx_arr]
                        valid[offsets] = True
                    body.flush()
                    valid.flush()
                finally:
                    del body
                    del valid
                checksum = self._compute_chunk_checksum(paths)
                self.catalog.register_chunk(
                    exchange=exchange,
                    timeframe=timeframe,
                    symbol=symbol,
                    year=year,
                    month=month,
                    body_path=str(paths.body_path.resolve()),
                    valid_path=str(paths.valid_path.resolve()),
                    start_ts=month_start,
                    end_ts=month_end,
                    rows=max_rows,
                    status=status,
                    checksum=checksum,
                )

        if written_rows:
            self.catalog.upsert_symbol_bounds(exchange, timeframe, symbol, int(ts_arr.min()), int(ts_arr.max()))
        return written_rows

    def read_range(
        self, exchange: str, timeframe: str, symbol: str, start_ts: int, end_ts: int
    ) -> OhlcvRange:
        if end_ts < start_ts:
            raise ValueError("end_ts must be >= start_ts")
        interval_ms = timeframe_to_interval_ms(timeframe)
        if start_ts % interval_ms != 0 or end_ts % interval_ms != 0:
            raise ValueError(f"range must align to {timeframe}")

        timestamps = np.arange(start_ts, end_ts + interval_ms, interval_ms, dtype=np.int64)
        values = np.full((len(timestamps), 4), np.nan, dtype=np.float32)
        valid = np.zeros(len(timestamps), dtype=np.bool_)
        for chunk in self.catalog.list_chunks(exchange, timeframe, symbol, start_ts, end_ts):
            self._copy_chunk_into_range(chunk, timeframe, start_ts, end_ts, values, valid)
        return OhlcvRange(timestamps=timestamps, values=values, valid=valid)

    def copy_range_into(
        self,
        exchange: str,
        timeframe: str,
        symbol: str,
        start_ts: int,
        end_ts: int,
        out_values: np.ndarray,
        out_valid: np.ndarray,
    ) -> None:
        if out_values.ndim != 2 or out_values.shape[1] != 4:
            raise ValueError("out_values must have shape [n, 4]")
        if out_valid.ndim != 1 or out_valid.shape[0] != out_values.shape[0]:
            raise ValueError("out_valid must be 1D and match out_values length")
        for chunk in self.catalog.list_chunks(exchange, timeframe, symbol, start_ts, end_ts):
            self._copy_chunk_into_range(chunk, timeframe, start_ts, end_ts, out_values, out_valid)

    def iter_overlapping_chunks(
        self, exchange: str, timeframe: str, symbol: str, start_ts: int, end_ts: int
    ) -> Iterator[ChunkRecord]:
        yield from self.catalog.list_chunks(exchange, timeframe, symbol, start_ts, end_ts)

    def _copy_chunk_into_range(
        self,
        chunk: ChunkRecord,
        timeframe: str,
        start_ts: int,
        end_ts: int,
        out_values: np.ndarray,
        out_valid: np.ndarray,
    ) -> None:
        overlap_start = max(int(chunk.start_ts), int(start_ts))
        overlap_end = min(int(chunk.end_ts), int(end_ts))
        if overlap_end < overlap_start:
            return
        year = int(chunk.year)
        month = int(chunk.month)
        src_start = month_offset(overlap_start, year, month, timeframe)
        src_end = month_offset(overlap_end, year, month, timeframe) + 1
        interval_ms = timeframe_to_interval_ms(timeframe)
        dest_start = int((overlap_start - start_ts) // interval_ms)
        dest_end = dest_start + (src_end - src_start)

        paths = MonthChunkPaths(body_path=Path(chunk.body_path), valid_path=Path(chunk.valid_path))
        with self._chunk_write_lock(paths):
            self._verify_chunk_checksum_unlocked(chunk, paths)
            body = np.load(chunk.body_path, mmap_mode="r")
            valid = np.load(chunk.valid_path, mmap_mode="r")
            try:
                out_values[dest_start:dest_end] = body[src_start:src_end]
                out_valid[dest_start:dest_end] = valid[src_start:src_end]
            finally:
                del body
                del valid

    @staticmethod
    def _chunk_array_checksum(body: np.ndarray, valid: np.ndarray) -> str:
        hasher = hashlib.sha256()
        for array in (body, valid):
            contiguous = np.ascontiguousarray(array)
            hasher.update(str(contiguous.dtype).encode("utf-8"))
            hasher.update(str(contiguous.shape).encode("utf-8"))
            hasher.update(contiguous.data)
        return hasher.hexdigest()

    def _compute_chunk_checksum(self, paths: MonthChunkPaths) -> str:
        body = np.load(paths.body_path, mmap_mode="r")
        valid = np.load(paths.valid_path, mmap_mode="r")
        return self._chunk_array_checksum(body, valid)

    def read_verified_chunk(self, chunk: ChunkRecord) -> tuple[np.ndarray, np.ndarray]:
        """Read a bounded immutable chunk copy without creating a store lock.

        A catalog checksum must match the arrays in this snapshot, so a partial
        concurrent write can only make the evidence unavailable.
        """
        body = np.load(chunk.body_path)
        valid = np.load(chunk.valid_path)
        expected_rows = rows_in_month(chunk.year, chunk.month, chunk.timeframe)
        if (
            chunk.rows != expected_rows
            or chunk.start_ts != month_start_ts(chunk.year, chunk.month)
            or chunk.end_ts != month_end_ts(chunk.year, chunk.month, chunk.timeframe)
            or body.shape != (expected_rows, len(BACKTEST_OHLCV_FIELDS))
            or valid.shape != (expected_rows,)
            or body.dtype != BACKTEST_OHLCV_DTYPE
            or valid.dtype != np.bool_
            or not chunk.checksum
            or self._chunk_array_checksum(body, valid) != chunk.checksum
        ):
            raise ValueError("OHLCV chunk does not match its catalog snapshot")
        return body, valid

    def _validate_chunk_files(self, chunk: ChunkRecord, paths: MonthChunkPaths) -> None:
        body = np.load(paths.body_path, mmap_mode="r")
        valid = np.load(paths.valid_path, mmap_mode="r")
        try:
            expected_rows = int(chunk.rows)
            expected_body_shape = (expected_rows, len(BACKTEST_OHLCV_FIELDS))
            expected_valid_shape = (expected_rows,)
            if tuple(body.shape) != expected_body_shape:
                raise ValueError(
                    f"body shape {tuple(body.shape)} != expected {expected_body_shape}"
                )
            if tuple(valid.shape) != expected_valid_shape:
                raise ValueError(
                    f"valid shape {tuple(valid.shape)} != expected {expected_valid_shape}"
                )
            if body.dtype != BACKTEST_OHLCV_DTYPE:
                raise ValueError(f"body dtype {body.dtype} != expected {BACKTEST_OHLCV_DTYPE}")
            if valid.dtype != np.bool_:
                raise ValueError(f"valid dtype {valid.dtype} != expected bool")
        finally:
            del body
            del valid

    def _verify_chunk_checksum_unlocked(
        self, chunk: ChunkRecord, paths: MonthChunkPaths, *, use_cache: bool = True
    ) -> None:
        if not chunk.checksum:
            raise ValueError(
                f"OHLCV chunk checksum missing for {chunk.exchange} {chunk.symbol} "
                f"{chunk.year:04d}-{chunk.month:02d}"
            )
        cache_key = self._checksum_cache_keys_for_paths(paths, str(chunk.checksum))
        if use_cache and cache_key in self._verified_checksums:
            return
        actual = self._compute_chunk_checksum(paths)
        if actual != chunk.checksum:
            raise ValueError(
                f"OHLCV chunk checksum mismatch for {chunk.exchange} {chunk.symbol} "
                f"{chunk.year:04d}-{chunk.month:02d}: expected {chunk.checksum} got {actual}"
            )
        if use_cache:
            self._verified_checksums.add(cache_key)

    def verify_chunk_checksum(self, chunk: ChunkRecord) -> None:
        paths = MonthChunkPaths(body_path=Path(chunk.body_path), valid_path=Path(chunk.valid_path))
        with self._chunk_write_lock(paths):
            self._verify_chunk_checksum_unlocked(chunk, paths)
