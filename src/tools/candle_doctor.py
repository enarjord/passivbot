"""
Candlestick Doctor: audit and repair OHLCV shard caches.

Scans ``caches/ohlcv/{exchange}/{timeframe}/{symbol}/`` directories for
corrupted files, stale index entries, legacy formats, and data anomalies.

Examples
--------
Report-only scan of all caches::

    python -m src.tools.candle_doctor --progress

Filtered scan with JSON output::

    python -m src.tools.candle_doctor --exchange binance --json

Apply automatic fixes::

    python -m src.tools.candle_doctor --fix --progress
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Add src/ to path so we can import candlestick_manager
SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from candle_index import CandleIndexError, load_index  # noqa: E402
from candlestick_manager import CANDLE_DTYPE, ONE_MIN_MS  # noqa: E402

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

SHARD_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class Issue:
    exchange: str
    timeframe: str
    symbol: str
    shard: str  # date key or "index.json"
    check: str  # machine-readable check name
    severity: str  # "error" | "warning"
    message: str
    fixable: bool
    fixed: bool = False


@dataclass
class DoctorSummary:
    exchanges_scanned: int
    symbols_scanned: int
    shards_scanned: int
    issues_found: int
    issues_fixed: int
    by_check: Dict[str, int] = field(default_factory=dict)
    by_severity: Dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Atomic write helpers (mirrors candlestick_manager patterns)
# ---------------------------------------------------------------------------


def _atomic_save_npy(path: str, arr: np.ndarray) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_save_json(path: str, data: dict) -> None:
    payload = json.dumps(data, sort_keys=True).encode("utf-8")
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _compute_crc(arr: np.ndarray) -> int:
    """CRC32 matching candlestick_manager: sorted by ts, then tobytes."""
    sorted_arr = np.sort(arr, order="ts")
    return int(zlib.crc32(sorted_arr.tobytes()) & 0xFFFFFFFF)


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def check_corrupted(path: str) -> tuple[np.ndarray | None, str | None]:
    """Try to load a .npy file. Returns (arr, None) on success or (None, msg) on failure."""
    try:
        with open(path, "rb") as f:
            arr = np.load(f, allow_pickle=False)
    except Exception as exc:
        return None, f"Failed to load: {exc}"
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr.close()
        return None, "Expected an NPY shard, found an NPZ archive"
    return arr, None


def is_legacy_format(arr: np.ndarray) -> bool:
    """Recognize numeric legacy timestamp/OHLCV matrices."""
    return (
        arr.ndim == 2
        and arr.shape[1] >= 6
        and arr.dtype.kind in "iuf"
        and bool(np.isfinite(arr[:, 0]).all())
    )


def convert_legacy_to_dtype(arr: np.ndarray) -> np.ndarray:
    """Convert a legacy 2D float array to CANDLE_DTYPE structured array."""
    raw = np.asarray(arr[:, :6], dtype=np.float64)
    out = np.empty((raw.shape[0],), dtype=CANDLE_DTYPE)
    out["ts"] = raw[:, 0].astype(np.int64)
    out["o"] = raw[:, 1].astype(np.float32)
    out["h"] = raw[:, 2].astype(np.float32)
    out["l"] = raw[:, 3].astype(np.float32)
    out["c"] = raw[:, 4].astype(np.float32)
    out["bv"] = raw[:, 5].astype(np.float32)
    return out


def check_timestamp_alignment(arr: np.ndarray) -> np.ndarray:
    """Return mask of rows where ts is not aligned to minute boundaries."""
    ts = arr["ts"]
    return (ts % ONE_MIN_MS) != 0


def check_duplicate_timestamps(arr: np.ndarray) -> bool:
    """Return True if any timestamp is duplicated."""
    ts = arr["ts"]
    return len(np.unique(ts)) < len(ts)


def check_shard_date_mismatch(arr: np.ndarray, date_key: str) -> bool:
    """Return True if any timestamps fall outside the UTC day indicated by filename."""
    try:
        day_start = int(
            datetime.strptime(date_key, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000
        )
    except ValueError:
        return True
    day_end = day_start + 24 * 60 * 60 * 1000  # exclusive
    ts = arr["ts"]
    return bool(np.any(ts < day_start) or np.any(ts >= day_end))


def check_ohlc_sanity(arr: np.ndarray) -> List[tuple]:
    """Return list of (severity, message) for OHLC anomalies."""
    issues = []
    for col in ("o", "h", "l", "c", "bv"):
        if np.any(np.isnan(arr[col])):
            issues.append(("error", f"NaN values in {col}"))
        if np.any(np.isinf(arr[col])):
            issues.append(("error", f"Inf values in {col}"))
    h, l, c = arr["h"], arr["l"], arr["c"]
    if np.any(h < l):
        issues.append(("warning", "high < low detected"))
    # close outside [low, high] range (allow float32 epsilon)
    eps = np.float32(1e-7)
    if np.any((c < l - eps) | (c > h + eps)):
        issues.append(("warning", "close outside [low, high] range"))
    if np.any(arr["o"] == 0) or np.any(arr["c"] == 0):
        issues.append(("warning", "Zero price detected"))
    return issues


def check_gap_inside_shard(arr: np.ndarray) -> Optional[str]:
    """Check for non-continuous minute spacing within a shard."""
    if arr.size < 2:
        return None
    ts = np.sort(arr["ts"])
    diffs = np.diff(ts)
    non_one_min = diffs[diffs != ONE_MIN_MS]
    if len(non_one_min) > 0:
        gap_count = len(non_one_min)
        max_gap_min = int(np.max(non_one_min)) // ONE_MIN_MS
        return f"{gap_count} gap(s), max {max_gap_min} min"
    return None


# ---------------------------------------------------------------------------
# Fix operations
# ---------------------------------------------------------------------------


def delete_shard(path: str, index: dict, date_key: str) -> None:
    """Delete a corrupt shard so it can be fetched again."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    shards = index.get("shards", {})
    shards.pop(date_key, None)


def fix_wrong_format(path: str, arr: np.ndarray) -> np.ndarray:
    """Convert legacy array and save atomically. Returns the converted array."""
    converted = convert_legacy_to_dtype(arr)
    converted = np.sort(converted, order="ts")
    _atomic_save_npy(path, converted)
    return converted


def _shard_metadata(path: str, arr: np.ndarray) -> dict:
    return {
        "path": path,
        "min_ts": int(arr["ts"].min()),
        "max_ts": int(arr["ts"].max()),
        "count": int(arr.size),
        "crc32": _compute_crc(arr),
    }


def _same_shard_file(stored_path: object, scanned_path: str) -> bool:
    if not isinstance(stored_path, str) or not os.path.isfile(stored_path):
        return False
    try:
        return os.path.samefile(stored_path, scanned_path)
    except (FileNotFoundError, NotADirectoryError):
        return False


def fix_timestamp_alignment(path: str, arr: np.ndarray) -> np.ndarray:
    """Floor timestamps to minute boundary, dedup, resave."""
    arr["ts"] = (arr["ts"] // ONE_MIN_MS) * ONE_MIN_MS
    # dedup keeping last occurrence
    _, idx = np.unique(arr["ts"][::-1], return_index=True)
    arr = arr[::-1][idx][::-1]
    arr = np.sort(arr, order="ts")
    _atomic_save_npy(path, arr)
    return arr


def fix_duplicate_timestamps(path: str, arr: np.ndarray) -> np.ndarray:
    """Dedup keeping last occurrence per timestamp, resave."""
    _, idx = np.unique(arr["ts"][::-1], return_index=True)
    arr = arr[::-1][idx][::-1]
    arr = np.sort(arr, order="ts")
    _atomic_save_npy(path, arr)
    return arr


# ---------------------------------------------------------------------------
# Symbol scanner
# ---------------------------------------------------------------------------


def scan_symbol(
    symbol_dir: str,
    exchange: str,
    timeframe: str,
    symbol: str,
    do_fix: bool,
) -> tuple:
    """Scan one symbol directory. Returns (issues, shards_scanned)."""
    issues: List[Issue] = []
    shards_scanned = 0

    # Discover .npy files
    npy_files: Dict[str, str] = {}  # date_key -> path
    try:
        for entry in os.scandir(symbol_dir):
            if entry.is_file() and entry.name.endswith(".npy"):
                stem = entry.name[:-4]
                if SHARD_DATE_RE.match(stem):
                    npy_files[stem] = entry.path
    except OSError:
        issues.append(
            Issue(exchange, timeframe, symbol, "*", "shard_scan", "error",
                  "Could not list shard directory", False)
        )
        return issues, 0

    index_path = os.path.join(symbol_dir, "index.json")
    index = {}
    index_modified = False
    if os.path.exists(index_path):
        try:
            with open(index_path, "rb") as f:
                index = load_index(f)
            if not isinstance(index, dict) or not isinstance(index.get("shards", {}), dict):
                raise ValueError("expected an object with a shards mapping")
        except CandleIndexError as exc:
            # Do not let --fix replace undecodable proof with an empty index.
            return [Issue(exchange, timeframe, symbol, "index.json", "index_inconsistency",
                          "error", str(exc), False)], 0
        except (ValueError, OSError) as exc:
            issues.append(
                Issue(exchange, timeframe, symbol, "index.json", "index_inconsistency",
                      "error", f"Invalid index: {exc}", True, do_fix)
            )
            index = {}
            index_modified = do_fix

    shards_meta = index.setdefault("shards", {})
    meta = index.get("meta")
    last_final_ts = meta.get("last_final_ts") if isinstance(meta, dict) else None
    recompute_final_ts = False
    realigned_maxima = {}
    verified_max_ts = 0
    orphan_keys = shards_meta.keys() - npy_files.keys()
    if orphan_keys:
        issues.append(
            Issue(exchange, timeframe, symbol, "index.json", "index_inconsistency",
                  "error", f"{len(orphan_keys)} orphan index entries (missing files)", True, do_fix)
        )
        if do_fix:
            for key in orphan_keys:
                del shards_meta[key]
            index_modified = True

    # Collect volume data for suspicious_volume check
    all_bv: List[np.ndarray] = []
    all_close: List[np.ndarray] = []

    # --- Per-shard checks ---
    for date_key, npy_path in sorted(npy_files.items()):
        shards_scanned += 1

        # Try load
        result = check_corrupted(npy_path)
        raw_arr, err_msg = result

        if err_msg is not None:
            issue = Issue(
                exchange=exchange,
                timeframe=timeframe,
                symbol=symbol,
                shard=date_key,
                check="corrupted_file",
                severity="error",
                message=err_msg,
                fixable=True,
            )
            if do_fix:
                delete_shard(npy_path, index, date_key)
                issue.fixed = True
                index_modified = True
            issues.append(issue)
            continue

        arr = raw_arr
        legacy = is_legacy_format(arr)
        native = arr.ndim == 1 and arr.dtype == CANDLE_DTYPE
        if not (native or legacy) or arr.size == 0:
            issues.append(
                Issue(exchange, timeframe, symbol, date_key, "wrong_format", "error",
                      f"Unexpected shard shape or dtype: {arr.shape}, {arr.dtype}", False)
            )
            continue

        if legacy:
            issue = Issue(
                exchange=exchange,
                timeframe=timeframe,
                symbol=symbol,
                shard=date_key,
                check="wrong_format",
                severity="error",
                message=f"Legacy numeric array shape={arr.shape}",
                fixable=True,
            )
            if do_fix:
                arr = fix_wrong_format(npy_path, arr)
                issue.fixed = True
            else:
                arr = convert_legacy_to_dtype(arr)
            issues.append(issue)

        # Check timestamp alignment
        misaligned = check_timestamp_alignment(arr)
        if np.any(misaligned):
            count = int(np.sum(misaligned))
            issue = Issue(
                exchange=exchange,
                timeframe=timeframe,
                symbol=symbol,
                shard=date_key,
                check="timestamp_misalignment",
                severity="error",
                message=f"{count} timestamps not aligned to minute boundary",
                fixable=True,
            )
            if do_fix:
                previous_max_ts = int(arr["ts"].max())
                arr = fix_timestamp_alignment(npy_path, arr)
                if previous_max_ts == last_final_ts and previous_max_ts % ONE_MIN_MS != 0:
                    recompute_final_ts = True
                    realigned_maxima[date_key] = int(arr["ts"].max())
                issue.fixed = True
                index_modified = True
            issues.append(issue)

        # Check duplicate timestamps
        if check_duplicate_timestamps(arr):
            n_unique = len(np.unique(arr["ts"]))
            issue = Issue(
                exchange=exchange,
                timeframe=timeframe,
                symbol=symbol,
                shard=date_key,
                check="duplicate_timestamps",
                severity="error",
                message=f"{arr.size - n_unique} duplicate timestamps",
                fixable=True,
            )
            if do_fix:
                arr = fix_duplicate_timestamps(npy_path, arr)
                issue.fixed = True
                index_modified = True
            issues.append(issue)

        # Check shard date mismatch
        date_mismatch = check_shard_date_mismatch(arr, date_key)
        if date_mismatch:
            ts_min = int(arr["ts"].min())
            ts_max = int(arr["ts"].max())
            issue = Issue(
                exchange=exchange,
                timeframe=timeframe,
                symbol=symbol,
                shard=date_key,
                check="shard_date_mismatch",
                severity="error",
                message=f"Timestamps outside {date_key} UTC day (ts range {ts_min}-{ts_max})",
                fixable=False,
            )
            issues.append(issue)

        # Check OHLC sanity
        ohlc_issues = check_ohlc_sanity(arr)
        has_nan_inf = any("NaN" in msg or "Inf" in msg for _, msg in ohlc_issues)
        for severity, msg in ohlc_issues:
            fixable = "NaN" in msg or "Inf" in msg
            issue = Issue(
                exchange=exchange,
                timeframe=timeframe,
                symbol=symbol,
                shard=date_key,
                check="ohlc_sanity",
                severity=severity,
                message=msg,
                fixable=fixable,
            )
            issues.append(issue)

        if do_fix and has_nan_inf:
            delete_shard(npy_path, index, date_key)
            realigned_maxima.pop(date_key, None)
            index_modified = True
            # Mark all NaN/Inf issues as fixed
            for iss in issues:
                if (
                    iss.shard == date_key
                    and iss.check == "ohlc_sanity"
                    and iss.fixable
                    and not iss.fixed
                ):
                    iss.fixed = True
            continue

        canonical_path = os.path.join(
            os.path.realpath(os.path.dirname(npy_path)), os.path.basename(npy_path)
        )
        expected_meta = _shard_metadata(canonical_path, arr)
        if not date_mismatch:
            verified_max_ts = max(verified_max_ts, expected_meta["max_ts"])
        shard_meta = shards_meta.get(date_key)
        if not isinstance(shard_meta, dict):
            changed_fields = list(expected_meta)
        else:
            stored_path = shard_meta.get("path")
            if stored_path in (npy_path, expected_meta["path"]) or _same_shard_file(
                stored_path, npy_path
            ):
                expected_meta["path"] = stored_path
            changed_fields = [
                name for name, value in expected_meta.items() if shard_meta.get(name) != value
            ]
        if changed_fields:
            check = "crc_mismatch" if changed_fields == ["crc32"] else "index_inconsistency"
            issues.append(
                Issue(exchange, timeframe, symbol, date_key, check, "error",
                      f"Stale or missing shard metadata: {', '.join(changed_fields)}", True, do_fix)
            )
            if do_fix:
                shards_meta[date_key] = expected_meta
                index_modified = True

        # Check gaps inside shard
        gap_msg = check_gap_inside_shard(arr)
        if gap_msg is not None:
            issues.append(
                Issue(
                    exchange=exchange,
                    timeframe=timeframe,
                    symbol=symbol,
                    shard=date_key,
                    check="gap_inside_shard",
                    severity="warning",
                    message=gap_msg,
                    fixable=False,
                )
            )

        # Accumulate volume data
        all_bv.append(arr["bv"])
        all_close.append(arr["c"])

    # --- Check suspicious volume (across all shards) ---
    if all_bv and all_close:
        bv_cat = np.concatenate(all_bv)
        close_cat = np.concatenate(all_close)
        # Filter out zeros
        mask = close_cat > 0
        if np.any(mask):
            med_bv = float(np.median(bv_cat[mask]))
            med_close = float(np.median(close_cat[mask]))
            if med_close > 0 and med_bv / med_close > 100:
                issues.append(
                    Issue(
                        exchange=exchange,
                        timeframe=timeframe,
                        symbol=symbol,
                        shard="*",
                        check="suspicious_volume",
                        severity="warning",
                        message=f"median(bv)/median(close) = {med_bv/med_close:.1f} (>100, likely quote-vol)",
                        fixable=False,
                    )
                )

    # --- Save modified index ---
    if do_fix and index_modified:
        # Recompute the tail when alignment changed the shard that supplied it.
        # History-start metadata can describe candles outside these shards.
        if recompute_final_ts:
            meta["last_final_ts"] = max(verified_max_ts, max(realigned_maxima.values(), default=0))
        _atomic_save_json(index_path, index)

    return issues, shards_scanned


# ---------------------------------------------------------------------------
# Top-level scanner
# ---------------------------------------------------------------------------


def scan_all(
    cache_dir: str,
    do_fix: bool,
    exchange_filter: Optional[str],
    symbol_filter: Optional[str],
    show_progress: bool,
) -> tuple:
    """Scan all caches. Returns (all_issues, summary)."""
    ohlcv_root = os.path.join(cache_dir, "ohlcv")
    if not os.path.isdir(ohlcv_root):
        print(f"No OHLCV cache directory found at {ohlcv_root}", file=sys.stderr)
        return [], DoctorSummary(0, 0, 0, 0, 0)

    # Collect work items: (exchange, timeframe, symbol, symbol_dir)
    work: List[tuple] = []
    exchanges = set()

    for exchange_entry in sorted(os.scandir(ohlcv_root), key=lambda e: e.name):
        if not exchange_entry.is_dir():
            continue
        ex_name = exchange_entry.name
        if exchange_filter and ex_name != exchange_filter:
            continue
        exchanges.add(ex_name)

        for tf_entry in sorted(os.scandir(exchange_entry.path), key=lambda e: e.name):
            if not tf_entry.is_dir():
                continue
            tf_name = tf_entry.name

            for sym_entry in sorted(os.scandir(tf_entry.path), key=lambda e: e.name):
                if not sym_entry.is_dir():
                    continue
                sym_name = sym_entry.name
                if symbol_filter and sym_name != symbol_filter:
                    continue
                work.append((ex_name, tf_name, sym_name, sym_entry.path))

    iterator = work
    if show_progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(work, desc="Scanning symbols", unit="sym")
        except ImportError:
            pass

    all_issues: List[Issue] = []
    total_shards = 0
    symbols_scanned = 0

    for ex_name, tf_name, sym_name, sym_dir in iterator:
        symbol_issues, n_shards = scan_symbol(sym_dir, ex_name, tf_name, sym_name, do_fix)
        all_issues.extend(symbol_issues)
        total_shards += n_shards
        symbols_scanned += 1

    # Build summary
    by_check: Dict[str, int] = {}
    by_severity: Dict[str, int] = {}
    fixed_count = 0

    for iss in all_issues:
        by_check[iss.check] = by_check.get(iss.check, 0) + 1
        by_severity[iss.severity] = by_severity.get(iss.severity, 0) + 1
        if iss.fixed:
            fixed_count += 1

    summary = DoctorSummary(
        exchanges_scanned=len(exchanges),
        symbols_scanned=symbols_scanned,
        shards_scanned=total_shards,
        issues_found=len(all_issues),
        issues_fixed=fixed_count,
        by_check=by_check,
        by_severity=by_severity,
    )

    return all_issues, summary


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def print_human(all_issues: List[Issue], summary: DoctorSummary) -> None:
    # Count fixed per check for summary line
    fixed_per_check: Dict[str, int] = {}
    for iss in all_issues:
        if iss.fixed:
            fixed_per_check[iss.check] = fixed_per_check.get(iss.check, 0) + 1

    for iss in all_issues:
        tag = "FIXED" if iss.fixed else "FOUND"
        loc = f"{iss.exchange}/{iss.timeframe}/{iss.symbol}/{iss.shard}"
        print(f"[{tag}] {loc} :: {iss.check} :: {iss.message}")

    print()
    print("=== Doctor Summary ===")
    print(
        f"Exchanges: {summary.exchanges_scanned}  "
        f"Symbols: {summary.symbols_scanned}  "
        f"Shards: {summary.shards_scanned}"
    )
    print(f"Issues found: {summary.issues_found}  Fixed: {summary.issues_fixed}")
    for check, count in sorted(summary.by_check.items()):
        fixed = fixed_per_check.get(check, 0)
        suffix = f" ({fixed} fixed)" if fixed else ""
        print(f"  {check}: {count}{suffix}")


def print_json(all_issues: List[Issue], summary: DoctorSummary) -> None:
    output = {
        "summary": asdict(summary),
        "issues": [asdict(iss) for iss in all_issues],
    }
    print(json.dumps(output, indent=2, sort_keys=True))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Candlestick Doctor: audit and repair OHLCV shard caches.",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Attempt to repair fixable issues (default: report only).",
    )
    parser.add_argument(
        "--exchange",
        type=str,
        default=None,
        help="Only scan this exchange.",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Only scan this symbol (directory name, e.g. BTC_USDT:USDT).",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Show tqdm progress bar.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Machine-readable JSON output.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="caches",
        help="Root cache directory (default: caches).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    all_issues, summary = scan_all(
        cache_dir=args.cache_dir,
        do_fix=args.fix,
        exchange_filter=args.exchange,
        symbol_filter=args.symbol,
        show_progress=args.progress,
    )

    if args.json_output:
        print_json(all_issues, summary)
    else:
        print_human(all_issues, summary)
    return int(any(issue.severity == "error" and not issue.fixed for issue in all_issues))


if __name__ == "__main__":
    raise SystemExit(main())
