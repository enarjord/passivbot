"""
Utility for inspecting and validating cached HLCVs datasets.

Examples
--------
Summarise every dataset located under the default cache directory::

    python -m src.tools.verify_hlcvs_data summarize

Summarise a specific dataset and return the output in JSON format::

    python -m src.tools.verify_hlcvs_data summarize caches/hlcvs_data/binance__BTC_ETH__2024-01-01_to_2025-01-01__68153d270ccd83d4 --json

Compare two datasets and list each metric that differs::

    python -m src.tools.verify_hlcvs_data compare path/to/datasetA path/to/datasetB
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import stat
import sys
import textwrap
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm.auto import tqdm

if __package__ in (None, "", "src.tools"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hlcvs_manifest import (
    hash_logical_array,
    numpy_artifact_loader,
    verify_hlcvs_manifest,
    verify_hlcvs_manifest_metadata,
)

HISTORICAL_HASH_VERSION = 2
DEFAULT_ROOT = Path("caches/hlcvs_data")


@dataclass
class DatasetSummary:
    path: Path
    hlcvs_hash: str
    hlcvs_shape: Optional[tuple[int, ...]]
    hlcvs_nan_count: Optional[int]
    timestamps_hash: str
    timestamps_len: Optional[int]
    timestamp_start: Optional[int]
    timestamp_end: Optional[int]
    timestamp_monotonic: bool
    btc_prices_hash: str
    coins_count: Optional[int]

    def to_display_dict(self) -> Dict[str, Any]:
        display = asdict(self)
        display["path"] = str(self.path)
        display["status"] = "verified"
        return display


@dataclass
class HistoricalCoinSummary:
    exchange: str
    coin: str
    files: int
    rows: int
    nan_count: int
    first_ts: Optional[int]
    last_ts: Optional[int]
    per_file_rows_ok: bool
    monotonic_within_files: bool
    contiguous_across_files: bool
    data_hash: Optional[str]

    def to_display_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProblemFile:
    exchange: str
    coin: str
    file: Path
    rows: int
    reason: str


@dataclass
class DatasetProblem:
    path: Path
    status: str
    error: str

    def to_display_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "path": str(self.path)}


def _looks_like_dataset(path: Path) -> bool:
    return any(
        (path / name).exists()
        for name in (
            "manifest.json", "coins.json", "market_specific_settings.json",
            "hlcvs.npy", "hlcvs.npy.gz", "timestamps.npy", "timestamps.npy.gz",
            "btc_usd_prices.npy", "btc_usd_prices.npy.gz",
        )
    )


def _load_prepared_array(path: Path) -> np.ndarray:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            array = np.load(stream, allow_pickle=False)
    else:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    if isinstance(array, np.lib.npyio.NpzFile):
        array.close()
        raise ValueError(f"expected an NPY array in {path}, found an NPZ archive")
    return array


def _summarize_dataset(path: Path, skip_stats: bool) -> DatasetSummary:
    arrays = {}
    with numpy_artifact_loader(_load_prepared_array):
        manifest = verify_hlcvs_manifest(path, out_arrays=arrays)
    files = manifest["files"]
    hlcvs = arrays["hlcvs"]
    timestamps = arrays["timestamps"]
    prices = arrays["btc_usd_prices"]
    if timestamps.ndim != 1 or not np.issubdtype(timestamps.dtype, np.integer):
        raise ValueError("expected a one-dimensional integer timestamp array")
    if not np.all(timestamps[1:] > timestamps[:-1]):
        raise ValueError("timestamps are not strictly increasing")
    if hlcvs.ndim != 3 or prices.ndim != 1:
        raise ValueError("expected three-dimensional HLCVs and one-dimensional BTC prices")
    if hlcvs.shape[0] != timestamps.size or prices.size != timestamps.size:
        raise ValueError("HLCVs, BTC prices and timestamps disagree on row count")
    coins = verify_hlcvs_manifest_metadata(path, manifest)["coins"]
    if hlcvs.shape[1] != len(coins):
        raise ValueError("HLCVs and coins metadata disagree on coin count")
    return DatasetSummary(
        path=path,
        hlcvs_hash=files["hlcvs"]["sha256"],
        hlcvs_shape=None if skip_stats else hlcvs.shape,
        hlcvs_nan_count=None if skip_stats else int(np.isnan(hlcvs).sum()),
        timestamps_hash=files["timestamps"]["sha256"],
        timestamps_len=None if skip_stats else timestamps.size,
        timestamp_start=int(timestamps[0]) if timestamps.size and not skip_stats else None,
        timestamp_end=int(timestamps[-1]) if timestamps.size and not skip_stats else None,
        timestamp_monotonic=True,
        btc_prices_hash=files["btc_usd_prices"]["sha256"],
        coins_count=None if skip_stats else len(coins),
    )


def _verify_dataset(path: Path, fast: bool) -> DatasetSummary | DatasetProblem:
    try:
        return _summarize_dataset(path, skip_stats=fast)
    except Exception as exc:
        # A corrupt artifact must be visible without suppressing reports for other datasets.
        return DatasetProblem(path, "invalid", str(exc))


def summarize(paths: List[Path], fast: bool) -> List[DatasetSummary | DatasetProblem]:
    summaries = []
    for path in paths:
        if not path.is_dir():
            summaries.append(DatasetProblem(path, "skipped", "directory not found"))
        elif _looks_like_dataset(path):
            summaries.append(_verify_dataset(path, fast))
        else:
            try:
                children = sorted(child for child in path.iterdir() if child.is_dir())
            except OSError as exc:
                summaries.append(DatasetProblem(path, "skipped", str(exc)))
                continue
            if not children:
                summaries.append(DatasetProblem(path, "skipped", "no prepared datasets found"))
            for child in children:
                if _looks_like_dataset(child):
                    summaries.append(_verify_dataset(child, fast))
                else:
                    summaries.append(DatasetProblem(child, "skipped", "no prepared dataset artifacts"))
    return summaries


def print_summaries(summaries: List[DatasetSummary | DatasetProblem], json_output: bool) -> None:
    if json_output:
        print(json.dumps([summary.to_display_dict() for summary in summaries], indent=2, sort_keys=True))
        return

    col_headers = [
        "path",
        "rows",
        "cols",
        "hlcvs_hash",
        "timestamps_hash",
        "btc_hash",
        "nan_count",
        "start_ts",
        "end_ts",
        "monotonic",
    ]
    print("\t".join(col_headers))
    for summary in summaries:
        if isinstance(summary, DatasetProblem):
            print(f"[{summary.status.upper()}] {summary.path}: {summary.error}", file=sys.stderr)
            continue
        rows = summary.hlcvs_shape[0] if summary.hlcvs_shape else "-"
        cols = summary.hlcvs_shape[1] if summary.hlcvs_shape and len(summary.hlcvs_shape) > 1 else "-"
        line = [
            str(summary.path),
            str(rows),
            str(cols),
            summary.hlcvs_hash[:16],
            summary.timestamps_hash[:16],
            summary.btc_prices_hash[:16],
            str(summary.hlcvs_nan_count) if summary.hlcvs_nan_count is not None else "-",
            str(summary.timestamp_start or "-"),
            str(summary.timestamp_end or "-"),
            "yes" if summary.timestamp_monotonic else "no",
        ]
        print("\t".join(line))


def compare(path_a: Path, path_b: Path, fast: bool) -> int:
    a, b = (_verify_dataset(path, fast) for path in (path_a, path_b))
    if isinstance(a, DatasetProblem) or isinstance(b, DatasetProblem):
        print_summaries([a, b], json_output=False)
        return 1
    print(f"Comparing {a.path} ↔ {b.path}")
    differences = []
    for field in asdict(a):
        if field == "path":
            continue
        val_a = getattr(a, field)
        val_b = getattr(b, field)
        if val_a != val_b:
            differences.append((field, val_a, val_b))
    if not differences:
        print("Datasets are identical across all tracked metrics.")
        return 0
    for field, val_a, val_b in differences:
        print(f"- {field}: {val_a} ≠ {val_b}")
    return 0


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect and verify cached HLCVS datasets.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=textwrap.dedent("""
            Commonly used flags:
              summarize                  --fast  --json
              compare                    --fast
              summarize-historical       --progress  --hash  --json
              clean-historical           --progress  --apply
              hash-historical            --progress  --output PATH
              compare-historical-hashes  --apply  --local-root PATH

            Tip: every sub-command also supports -h/--help for full details.
            """).strip(),
    )
    subparsers = parser.add_subparsers(dest="command", metavar="command")

    summary_parser = subparsers.add_parser(
        "summarize",
        help="Summarise one or more datasets (--fast for hashes only, --json for machine output).",
    )
    summary_parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[DEFAULT_ROOT],
        help="Dataset directories or a root directory containing cached dataset directories.",
    )
    summary_parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip expensive statistics (still verify manifest hashes).",
    )
    summary_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit summary data as JSON.",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare two cached HLCVS datasets (use --fast to skip full stats).",
    )
    compare_parser.add_argument("path_a", type=Path)
    compare_parser.add_argument("path_b", type=Path)
    compare_parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip expensive statistics (still verify manifest hashes).",
    )

    historical_parser = subparsers.add_parser(
        "summarize-historical",
        help="Summarise raw historical OHLCV files (--progress, --hash, --json).",
    )
    historical_parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[Path("historical_data/ohlcvs_binanceusdm")],
        help="Historical dataset directories (exchange roots).",
    )
    historical_parser.add_argument(
        "--hash",
        action="store_true",
        help="Compute a hash across each coin's files (slower).",
    )
    historical_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit output in JSON format.",
    )
    historical_parser.add_argument(
        "--fast",
        action="store_true",
        help="Placeholder flag for parity; currently still loads arrays to compute statistics.",
    )
    historical_parser.add_argument(
        "--progress",
        action="store_true",
        help="Show a progress bar while scanning coins.",
    )

    clean_parser = subparsers.add_parser(
        "clean-historical",
        help="Scan/remove problematic historical OHLCV files (--progress, --apply).",
    )
    clean_parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[Path("historical_data/ohlcvs_binanceusdm")],
        help="Historical dataset directories (exchange roots).",
    )
    clean_parser.add_argument(
        "--apply",
        action="store_true",
        help="Delete files instead of only reporting them.",
    )
    clean_parser.add_argument(
        "--progress",
        action="store_true",
        help="Show a progress bar while scanning coins.",
    )

    hash_parser = subparsers.add_parser(
        "hash-historical",
        help="Compute lossless array hashes for historical files (--progress, --output).",
    )
    hash_parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[Path("historical_data")],
        help="Root directories to scan (e.g. historical_data).",
    )
    hash_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write the JSON manifest.",
    )
    hash_parser.add_argument(
        "--progress",
        action="store_true",
        help="Show progress while hashing files.",
    )

    compare_hash_parser = subparsers.add_parser(
        "compare-historical-hashes",
        help="Compare two hash manifests (--apply deletes mismatched local files).",
    )
    compare_hash_parser.add_argument("manifest_a", type=Path)
    compare_hash_parser.add_argument("manifest_b", type=Path)
    compare_hash_parser.add_argument(
        "--local-root",
        type=Path,
        help="Local historical_data root for deleting mismatched files when --apply is set.",
    )
    compare_hash_parser.add_argument(
        "--apply",
        action="store_true",
        help="Delete mismatched files that still match the first manifest (version 2 required).",
    )

    return parser


def _summarize_coin_dir(
    exchange: str,
    coin_dir: Path,
    fast: bool,
    include_hash: bool,
) -> HistoricalCoinSummary:
    files = sorted([p for p in coin_dir.iterdir() if p.suffix == ".npy" and p.is_file()])
    total_rows = 0
    nan_count = 0
    per_file_rows_ok = True
    monotonic_within = True
    contiguous = True
    first_ts = None
    last_ts = None
    prev_last_ts = None
    digest = hashlib.sha256() if include_hash else None
    minute_ms = 60_000

    for file in files:
        data = file.read_bytes()
        if digest is not None:
            digest.update(data)
        arr = _load_historical_array(io.BytesIO(data))
        ts = arr[:, 0].astype(np.int64)
        if ts.size == 0:
            continue
        total_rows += ts.size
        nan_count += int(np.isnan(arr).sum())
        if arr.shape[0] != 1440:
            per_file_rows_ok = False
        diffs = np.diff(ts)
        if diffs.size and not np.all(diffs == minute_ms):
            monotonic_within = False
        if prev_last_ts is not None and ts[0] != prev_last_ts + minute_ms:
            contiguous = False
        prev_last_ts = ts[-1]
        if first_ts is None:
            first_ts = int(ts[0])
        last_ts = int(ts[-1])

    data_hash = digest.hexdigest() if digest is not None else None

    return HistoricalCoinSummary(
        exchange=exchange,
        coin=coin_dir.name,
        files=len(files),
        rows=total_rows,
        nan_count=nan_count,
        first_ts=first_ts,
        last_ts=last_ts,
        per_file_rows_ok=per_file_rows_ok,
        monotonic_within_files=monotonic_within,
        contiguous_across_files=contiguous,
        data_hash=data_hash,
    )


def _scan_problem_files(
    exchange: str,
    coin_dir: Path,
    show_progress: bool,
) -> List[ProblemFile]:
    files = sorted([p for p in coin_dir.iterdir() if p.suffix == ".npy" and p.is_file()])
    problems: List[ProblemFile] = []
    minute_ms = 60_000
    iterator = files if not show_progress else tqdm(files, desc=f"{exchange}/{coin_dir.name}")
    for file in iterator:
        try:
            if file.is_symlink():
                raise ValueError("historical shard is a symlink")
            arr = _load_historical_array(file, mmap_mode="r")
        except Exception as exc:
            problems.append(
                ProblemFile(exchange, coin_dir.name, file, rows=0, reason=f"failed to load: {exc}")
            )
            continue
        reasons: List[str] = []
        rows = arr.shape[0]
        if rows != 1440:
            reasons.append(f"rows={rows}")
        if rows > 1:
            ts = arr[:, 0].astype(np.int64)
            diffs = np.diff(ts)
            if np.any(diffs <= 0):
                reasons.append("non-monotonic ts")
            elif np.any(diffs % minute_ms != 0):
                reasons.append("irregular spacing")
        if reasons:
            problems.append(
                ProblemFile(exchange, coin_dir.name, file, rows=rows, reason=", ".join(reasons))
            )
    return problems


def summarize_historical(
    paths: List[Path],
    fast: bool,
    include_hash: bool,
    show_progress: bool,
) -> List[HistoricalCoinSummary]:
    summaries: List[HistoricalCoinSummary] = []
    for root in paths:
        if not root.is_dir():
            raise FileNotFoundError(f"Historical data directory not found: {root}")
        exchange = root.name
        coin_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
        iterator = tqdm(coin_dirs, desc=f"{exchange}", disable=not show_progress)
        for coin_dir in iterator:
            try:
                summaries.append(
                    _summarize_coin_dir(exchange, coin_dir, fast=fast, include_hash=include_hash)
                )
            except Exception as exc:
                print(f"[ERROR] Failed to summarise {coin_dir}: {exc}")
    return summaries


def clean_historical(
    paths: List[Path],
    apply_changes: bool,
    show_progress: bool,
) -> List[ProblemFile]:
    all_problems: List[ProblemFile] = []
    for root in paths:
        if not root.is_dir():
            raise FileNotFoundError(f"Historical data directory not found: {root}")
        if root.is_symlink():
            raise ValueError(f"Historical root is a symlink: {root}")
        exchange = root.name
        coin_dirs = sorted([p for p in root.iterdir() if p.is_dir() and not p.is_symlink()])
        iterator = tqdm(coin_dirs, desc=f"{exchange}", disable=not show_progress)
        for coin_dir in iterator:
            problems = _scan_problem_files(exchange, coin_dir, show_progress=False)
            for problem in problems:
                if apply_changes:
                    key = problem.file.relative_to(root).as_posix()
                    with _open_historical_parent(root, key) as (parent_fd, name):
                        os.unlink(name, dir_fd=parent_fd)
                action = "REMOVED" if apply_changes else "FOUND"
                print(
                    f"[{action}] {problem.exchange}/{problem.coin}/{problem.file.name} -> {problem.reason}"
                )
                all_problems.append(problem)
    if apply_changes:
        print(f"Deleted {len(all_problems)} files in total.")
    else:
        print(f"Identified {len(all_problems)} problematic files (dry run).")
    return all_problems


def _load_historical_array(source, *, mmap_mode=None) -> np.ndarray:
    arr = np.load(source, allow_pickle=False, mmap_mode=mmap_mode)
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr.close()
        raise ValueError("expected an NPY array, found an NPZ archive")
    if arr.ndim != 2 or arr.shape[1] < 6 or arr.dtype.kind not in "iuf":
        raise ValueError(f"unexpected historical shard shape or dtype: {arr.shape}, {arr.dtype}")
    return arr


def _historical_key_parts(key: str) -> tuple[str, ...]:
    parts = tuple(key.split("/"))
    if (
        any(part in {"", ".", ".."} for part in parts)
        or "\\" in key
        or PureWindowsPath(key).drive
        or not parts[-1].endswith(".npy")
    ):
        raise ValueError(f"Unsafe historical manifest key: {key!r}")
    return parts


@contextmanager
def _open_historical_parent(root: Path, key: str):
    *parents, name = _historical_key_parts(key)
    if root.is_symlink():
        raise ValueError(f"Historical root is a symlink: {root}")
    root = root.resolve(strict=True)
    parent = root.joinpath(*parents)
    if not parent.resolve().is_relative_to(root):
        raise ValueError(f"Historical path escapes the local root: {key}")
    # Pin the directories and refuse symlinks at each component, even if a path
    # changes between validation and the filesystem operation.
    if not all(hasattr(os, name) for name in ("O_DIRECTORY", "O_NOFOLLOW")):
        raise ValueError("Applying historical changes requires POSIX directory handles")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        fd = os.open(root, flags)
        stack.callback(os.close, fd)
        for part in parents:
            fd = os.open(part, flags, dir_fd=fd)
            stack.callback(os.close, fd)
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Historical path is not a regular file: {key}")
        yield fd, name


def hash_historical(paths: List[Path], show_progress: bool) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for root in paths:
        if not root.is_dir() or root.is_symlink():
            raise ValueError(f"Historical root must be a directory: {root}")
        files = sorted(root.rglob("*.npy"))
        iterator = tqdm(files, desc=f"hash {root.name}", disable=not show_progress)
        for file in iterator:
            relative = file.relative_to(root)
            # A parent root already includes the exchange in exchange/coin/day.
            key = (Path(root.name) / relative if len(relative.parts) == 2 else relative).as_posix()
            _historical_key_parts(key)
            if key in mapping:
                raise ValueError(f"Duplicate historical manifest key: {key}")
            if file.is_symlink() or not file.is_file():
                raise ValueError(f"Historical path is not a regular file: {file}")
            arr = _load_historical_array(file, mmap_mode="r")
            mapping[key] = hash_logical_array(arr)
    return mapping


def save_hash_manifest(output: Path, roots: List[Path], mapping: Dict[str, str]) -> None:
    data = {
        "hash_version": HISTORICAL_HASH_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "roots": [str(p.resolve()) for p in roots],
        "files": mapping,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
    print(f"Wrote {len(mapping)} hashes to {output}")


def load_hash_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise ValueError(f"Invalid manifest format: {path}")
    for key in data["files"]:
        _historical_key_parts(key)
    return data


def compare_historical_hashes(
    manifest_a: Path,
    manifest_b: Path,
    local_root: Optional[Path],
    apply_changes: bool,
) -> None:
    data_a = load_hash_manifest(manifest_a)
    data_b = load_hash_manifest(manifest_b)
    version = data_a.get("hash_version")
    if version != data_b.get("hash_version"):
        raise ValueError("Hash manifest versions differ. Regenerate them with the same tool version.")
    files_a = data_a["files"]
    files_b = data_b["files"]

    keys_a = set(files_a.keys())
    keys_b = set(files_b.keys())
    common = keys_a & keys_b
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)

    mismatched = sorted([key for key in common if files_a[key] != files_b[key]])

    print(f"Common files with differing hashes: {len(mismatched)}")
    for key in mismatched:
        print(f"DIFF {key}")
    if only_a:
        print(f"Files only in {manifest_a}: {len(only_a)}")
    if only_b:
        print(f"Files only in {manifest_b}: {len(only_b)}")

    if apply_changes:
        if local_root is None:
            raise ValueError("--local-root is required when --apply is used")
        if version != HISTORICAL_HASH_VERSION:
            raise ValueError("--apply requires two current hash manifests. Regenerate them first.")
        targets = []
        for key in mismatched:
            try:
                with _open_historical_parent(local_root, key) as (parent_fd, name):
                    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
                    with os.fdopen(fd, "rb") as stream:
                        info = os.fstat(stream.fileno())
                        if not stat.S_ISREG(info.st_mode):
                            raise ValueError(f"Historical path is not a regular file: {key}")
                        if hash_logical_array(_load_historical_array(stream)) != files_a[key]:
                            raise ValueError(f"Local file differs from the first manifest: {key}")
                        targets.append((key, info))
            except FileNotFoundError:
                print(f"[WARN] {key} not found locally")
        for key, info in targets:
            with _open_historical_parent(local_root, key) as (parent_fd, name):
                current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
                if (current.st_dev, current.st_ino, current.st_ctime_ns) != (
                    info.st_dev, info.st_ino, info.st_ctime_ns
                ):
                    raise ValueError(f"Local file changed during comparison: {key}")
                os.unlink(name, dir_fd=parent_fd)
                print(f"Deleted {local_root / key}")
        print(f"Deleted {len(targets)} files locally.")


def print_historical_summaries(summaries: List[HistoricalCoinSummary], json_output: bool) -> None:
    if json_output:
        payload = [summary.to_display_dict() for summary in summaries]
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if not summaries:
        print("No historical datasets summarised.")
        return
    rows = []
    headers = [
        "exchange",
        "coin",
        "files",
        "rows",
        "nan_count",
        "first_ts",
        "last_ts",
        "per_file_rows_ok",
        "monotonic_within",
        "contiguous",
        "hash",
    ]
    rows.append(headers)
    for summary in summaries:
        rows.append(
            [
                summary.exchange,
                summary.coin,
                str(summary.files),
                str(summary.rows),
                str(summary.nan_count),
                str(summary.first_ts or "-"),
                str(summary.last_ts or "-"),
                "yes" if summary.per_file_rows_ok else "no",
                "yes" if summary.monotonic_within_files else "no",
                "yes" if summary.contiguous_across_files else "no",
                summary.data_hash[:16] if summary.data_hash else "-",
            ]
        )

    col_widths = [max(len(row[i]) for row in rows) for i in range(len(headers))]

    def format_row(row: List[str]) -> str:
        return "  ".join(cell.ljust(col_widths[i]) for i, cell in enumerate(row))

    print(format_row(rows[0]))
    for row in rows[1:]:
        print(format_row(row))


def _run(args: argparse.Namespace) -> int:
    if args.command in (None, "summarize"):
        paths = args.paths if hasattr(args, "paths") else [DEFAULT_ROOT]
        summaries = summarize(paths, fast=getattr(args, "fast", False))
        print_summaries(summaries, json_output=getattr(args, "json", False))
        return int(any(isinstance(item, DatasetProblem) for item in summaries))

    if args.command == "compare":
        return compare(args.path_a, args.path_b, fast=args.fast)

    if args.command == "summarize-historical":
        summaries = summarize_historical(
            args.paths,
            fast=getattr(args, "fast", False),
            include_hash=getattr(args, "hash", False),
            show_progress=getattr(args, "progress", False),
        )
        print_historical_summaries(summaries, json_output=getattr(args, "json", False))
        return 0

    if args.command == "clean-historical":
        clean_historical(
            args.paths,
            apply_changes=getattr(args, "apply", False),
            show_progress=getattr(args, "progress", False),
        )
        return 0

    if args.command == "hash-historical":
        mapping = hash_historical(args.paths, show_progress=getattr(args, "progress", False))
        save_hash_manifest(args.output, args.paths, mapping)
        return 0

    if args.command == "compare-historical-hashes":
        compare_historical_hashes(
            args.manifest_a,
            args.manifest_b,
            local_root=getattr(args, "local_root", None),
            apply_changes=getattr(args, "apply", False),
        )
        return 0

    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argument_parser().parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
