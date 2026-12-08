from __future__ import annotations

import gzip
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
import zlib
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np

from backtest_universe import effective_backtest_approved_coins_by_side
from config.access import get_optional_config_value, require_config_value
from utils import date_to_ts, format_end_date, utc_ms
from preparation_identity import CACHE_REQUEST_SCHEMA_VERSION, gap_tolerance_minutes


HLCVS_MANIFEST_SCHEMA_VERSION = 1
HLCVS_MATERIALIZATION_SCHEMA_VERSION = 1
REQUIRED_HLCVS_MANIFEST_FILES = (
    "hlcvs",
    "btc_usd_prices",
    "timestamps",
    "coins",
    "market_specific_settings",
)
_numpy_artifact_loader = ContextVar("hlcvs_numpy_artifact_loader", default=None)


@contextmanager
def numpy_artifact_loader(loader, *, preflight=None):
    """Select a run-owned loader without changing ordinary cache-loading defaults.

    An optional preflight receives (path, shape, dtype) from the NPY header before
    the loader reads the array payload. No device dependencies are imported.
    """
    token = _numpy_artifact_loader.set((loader, preflight))
    try:
        yield
    finally:
        _numpy_artifact_loader.reset(token)


class HlcvsManifestError(RuntimeError):
    pass


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _new_logical_array_hasher(array: np.ndarray):
    hasher = hashlib.sha256()
    hasher.update(str(array.dtype).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(json.dumps(list(array.shape), separators=(",", ":")).encode("utf-8"))
    hasher.update(b"\0")
    return hasher


def hash_logical_array(array: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(array))
    hasher = _new_logical_array_hasher(arr)
    # arr is C-contiguous, so its buffer is byte-identical to tobytes(order="C")
    # without materializing a full copy.
    hasher.update(arr.data)
    return hasher.hexdigest()


class _NpyDataHashingWriter:
    """Forward an NPY stream while hashing only its logical array payload."""

    def __init__(self, destination, array: np.ndarray):
        self.destination = destination
        self.hasher = _new_logical_array_hasher(array)
        self.expected_data_bytes = int(array.nbytes)
        self.hashed_data_bytes = 0
        self.header_bytes = bytearray()
        self.data_offset: int | None = None

    def write(self, payload: bytes) -> int:
        written = self.destination.write(payload)
        if written is None:
            written = len(payload)
        if int(written) != len(payload):
            raise OSError(
                f"short NPY artifact write: expected {len(payload)} bytes, wrote {written}"
            )
        self._hash_npy_stream_bytes(payload)
        return int(written)

    def _hash_npy_stream_bytes(self, payload: bytes) -> None:
        if self.data_offset is not None and not self.header_bytes:
            self.hasher.update(payload)
            self.hashed_data_bytes += len(payload)
            return

        self.header_bytes.extend(payload)
        if len(self.header_bytes) < 8:
            return
        if self.header_bytes[:6] != b"\x93NUMPY":
            raise HlcvsManifestError("invalid NPY magic while hashing cache artifact")
        major_version = int(self.header_bytes[6])
        if major_version == 1:
            length_field_end = 10
            length_field_start = 8
        elif major_version in {2, 3}:
            length_field_end = 12
            length_field_start = 8
        else:
            raise HlcvsManifestError(
                f"unsupported NPY version while hashing cache artifact: {major_version}"
            )
        if len(self.header_bytes) < length_field_end:
            return
        header_length = int.from_bytes(
            self.header_bytes[length_field_start:length_field_end], "little"
        )
        if self.data_offset is None:
            self.data_offset = length_field_end + header_length
        if len(self.header_bytes) < self.data_offset:
            return
        data = self.header_bytes[self.data_offset :]
        if data:
            self.hasher.update(data)
            self.hashed_data_bytes += len(data)
        self.header_bytes.clear()

    def hexdigest(self) -> str:
        if self.data_offset is None or self.header_bytes:
            raise HlcvsManifestError("incomplete NPY header while hashing cache artifact")
        if self.hashed_data_bytes != self.expected_data_bytes:
            raise HlcvsManifestError(
                "incomplete NPY data while hashing cache artifact: "
                f"expected {self.expected_data_bytes} bytes, hashed {self.hashed_data_bytes}"
            )
        return self.hasher.hexdigest()


def save_numpy_artifact_with_hash(destination, array: Any) -> str:
    """Write one numeric NPY artifact and return its unchanged logical-array hash."""

    arr = np.ascontiguousarray(np.asarray(array))
    writer = _NpyDataHashingWriter(destination, arr)
    np.save(writer, arr, allow_pickle=False)
    return writer.hexdigest()


def hash_json_value(value: Any) -> str:
    return _sha256_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def load_numpy_artifact(path: Path) -> np.ndarray:
    selected = _numpy_artifact_loader.get()
    if selected is not None:
        loader, preflight = selected
        if preflight is not None:
            from shared_arrays import numpy_artifact_header

            shape, dtype, _fortran_order = numpy_artifact_header(path)
            preflight(Path(path), shape, dtype)
        return loader(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return np.load(f)
    return np.load(path)


def _array_file_entry(
    path: str, array: Any, *, sha256: str | None = None
) -> dict[str, Any]:
    arr = np.asarray(array)
    return {
        "path": path,
        "sha256": hash_logical_array(arr) if sha256 is None else str(sha256),
        "shape": [int(x) for x in arr.shape],
        "dtype": str(arr.dtype),
    }


def _json_file_entry(path: str, value: Any) -> dict[str, Any]:
    return {"path": path, "sha256": hash_json_value(value)}


def _ts_from_config_date(value: Any) -> int:
    return int(date_to_ts(str(value)))


def _git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _ccxt_version() -> str | None:
    try:
        import ccxt  # type: ignore
    except Exception:
        return None
    return str(getattr(ccxt, "__version__", "")) or None


def _side_membership(config: dict, coins: list[str]) -> dict[str, list[str]]:
    coin_set = set(coins)
    approved = effective_backtest_approved_coins_by_side(config)
    return {
        pside: sorted([coin for coin in side_coins if coin in coin_set])
        for pside, side_coins in approved.items()
    }


def build_hlcvs_manifest(
    *,
    config: dict,
    exchange: str,
    cache_hash: str,
    coins: list[str],
    hlcvs: Any,
    mss: dict,
    btc_usd_prices: Any,
    timestamps: Any | None,
    warmup_minutes: int,
    compressed: bool,
    precomputed_array_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    if timestamps is None:
        raise HlcvsManifestError("HLCV manifests require timestamps artifact data")
    ts_arr = np.asarray(timestamps)
    effective_start_ts = int(ts_arr[0]) if ts_arr.size else None
    effective_end_ts = int(ts_arr[-1]) if ts_arr.size else None

    requested_end_date = format_end_date(require_config_value(config, "backtest.end_date"))
    precomputed_array_hashes = precomputed_array_hashes or {}
    files = {
        "hlcvs": _array_file_entry(
            "hlcvs.npy.gz" if compressed else "hlcvs.npy",
            hlcvs,
            sha256=precomputed_array_hashes.get("hlcvs"),
        ),
        "btc_usd_prices": _array_file_entry(
            "btc_usd_prices.npy.gz" if compressed else "btc_usd_prices.npy",
            btc_usd_prices,
            sha256=precomputed_array_hashes.get("btc_usd_prices"),
        ),
        "coins": _json_file_entry("coins.json", coins),
        "market_specific_settings": _json_file_entry("market_specific_settings.json", mss),
    }
    files["timestamps"] = _array_file_entry(
        "timestamps.npy.gz" if compressed else "timestamps.npy",
        timestamps,
        sha256=precomputed_array_hashes.get("timestamps"),
    )
    candidate_report = None
    if isinstance(mss, dict):
        candidate_report = (mss.get("__meta__", {}) or {}).get("candidate_report")
    if candidate_report is not None:
        files["candidate_report"] = _json_file_entry("candidate_report.json", candidate_report)

    meta = mss.get("__meta__", {}) if isinstance(mss, dict) else {}
    source_selection = meta.get("source_selection", {}) if isinstance(meta, dict) else {}
    sources = {}
    for coin in coins:
        coin_meta = mss.get(coin, {}) if isinstance(mss, dict) else {}
        selection = source_selection.get(coin, {}) if isinstance(source_selection, dict) else {}
        sources[coin] = {
            "ohlcv_exchange": coin_meta.get("ohlcv_source") or coin_meta.get("exchange"),
            "market_settings_exchange": coin_meta.get("exchange"),
            "symbol": coin_meta.get("symbol"),
            "first_valid_index": coin_meta.get("first_valid_index"),
            "last_valid_index": coin_meta.get("last_valid_index"),
            "selection_reason": selection.get("selection_reason"),
        }

    build_side_membership = _side_membership(config, coins)
    manifest = {
        "schema_version": HLCVS_MANIFEST_SCHEMA_VERSION,
        "materialization_schema_version": HLCVS_MATERIALIZATION_SCHEMA_VERSION,
        "dataset_kind": "hlcvs_data",
        "config_hash": str(cache_hash),
        "built_at": utc_ms(),
        "requested": {
            "cache_request_schema_version": CACHE_REQUEST_SCHEMA_VERSION,
            "exchange": exchange,
            "exchanges": list(require_config_value(config, "backtest.exchanges")),
            "start_ts": _ts_from_config_date(require_config_value(config, "backtest.start_date")),
            "end_ts": _ts_from_config_date(requested_end_date),
            "warmup_minutes": int(warmup_minutes),
            "gap_tolerance_ohlcvs_minutes": gap_tolerance_minutes(config),
            "ohlcv_source_dir": get_optional_config_value(config, "backtest.ohlcv_source_dir"),
            "volume_normalization": bool(
                get_optional_config_value(config, "backtest.volume_normalization", True)
            ),
            "hlcv_preparation_algorithm_version": meta.get(
                "preparation_algorithm_version"
            ),
        },
        "effective": {
            "coins": list(coins),
            # Side eligibility is run-specific and is not part of the content-cache key.
            # Keep the build request for explicit dataset replay and provenance.
            "build_side_membership": build_side_membership,
            "side_membership": build_side_membership,
            "start_ts": effective_start_ts,
            "end_ts": effective_end_ts,
        },
        "files": files,
        "sources": sources,
        "preparation": {
            "source_selection": source_selection,
            "volume_normalization": meta.get("volume_normalization", {}),
        },
        "btc_benchmark": {
            "exchange": meta.get("btc_source_exchange"),
            "symbol": "BTC/USDT:USDT",
            "sha256": files["btc_usd_prices"]["sha256"],
        },
        "environment": {
            "passivbot_git_commit": _git_commit(),
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "ccxt": _ccxt_version(),
        },
    }
    return manifest


def write_hlcvs_manifest(cache_dir: Path, manifest: dict[str, Any]) -> Path:
    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_path


def load_hlcvs_manifest(cache_dir: Path) -> dict[str, Any] | None:
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    with manifest_path.open() as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict):
        raise HlcvsManifestError(f"HLCV manifest must be a JSON object: {manifest_path}")
    return manifest


def manifest_has_required_schema(manifest: dict[str, Any] | None) -> bool:
    if not isinstance(manifest, dict):
        return False
    return (
        int(manifest.get("schema_version", 0) or 0) == HLCVS_MANIFEST_SCHEMA_VERSION
        and int(manifest.get("materialization_schema_version", 0) or 0)
        == HLCVS_MATERIALIZATION_SCHEMA_VERSION
    )


def _verify_array_artifact(cache_dir: Path, name: str, entry: dict[str, Any]) -> np.ndarray:
    rel_path = entry.get("path")
    if not rel_path:
        raise HlcvsManifestError(f"HLCV manifest file entry {name!r} is missing path")
    cache_root = cache_dir.resolve()
    path = (cache_root / str(rel_path)).resolve()
    try:
        path.relative_to(cache_root)
    except ValueError as exc:
        raise HlcvsManifestError(
            f"HLCV manifest file entry {name!r} escapes dataset directory: {rel_path}"
        ) from exc
    if not path.exists():
        raise HlcvsManifestError(f"HLCV manifest file is missing: {path}")
    try:
        actual = load_numpy_artifact(path)
    except (EOFError, zlib.error) as exc:
        raise HlcvsManifestError(f"HLCV manifest array artifact cannot be decoded: {name}") from exc
    actual_hash = hash_logical_array(actual)
    if actual_hash != entry.get("sha256"):
        raise HlcvsManifestError(
            f"HLCV manifest hash mismatch for {name}: expected {entry.get('sha256')} got {actual_hash}"
        )
    expected_shape = entry.get("shape")
    if expected_shape is not None and [int(x) for x in actual.shape] != list(expected_shape):
        raise HlcvsManifestError(
            f"HLCV manifest shape mismatch for {name}: expected {expected_shape} got {list(actual.shape)}"
        )
    expected_dtype = entry.get("dtype")
    if expected_dtype is not None and str(actual.dtype) != str(expected_dtype):
        raise HlcvsManifestError(
            f"HLCV manifest dtype mismatch for {name}: expected {expected_dtype} got {actual.dtype}"
        )
    return actual


def _verify_json_artifact(cache_dir: Path, name: str, entry: dict[str, Any]) -> Any:
    if not isinstance(entry, dict):
        raise HlcvsManifestError(f"HLCV manifest file entry {name!r} must be an object")
    rel_path = entry.get("path")
    if not rel_path:
        raise HlcvsManifestError(f"HLCV manifest file entry {name!r} is missing path")
    cache_root = cache_dir.resolve()
    path = (cache_root / str(rel_path)).resolve()
    try:
        path.relative_to(cache_root)
    except ValueError as exc:
        raise HlcvsManifestError(
            f"HLCV manifest file entry {name!r} escapes dataset directory: {rel_path}"
        ) from exc
    if not path.exists():
        raise HlcvsManifestError(f"HLCV manifest file is missing: {path}")
    with path.open() as f:
        value = json.load(f)
    actual_hash = hash_json_value(value)
    if actual_hash != entry.get("sha256"):
        raise HlcvsManifestError(
            f"HLCV manifest hash mismatch for {name}: expected {entry.get('sha256')} got {actual_hash}"
        )
    return value


def verify_hlcvs_manifest_metadata(
    cache_dir: Path,
    manifest: dict[str, Any] | None = None,
    *,
    expected_cache_hash: str | None = None,
    expected_exchange: str | None = None,
) -> dict[str, Any]:
    """Return verified small JSON artifacts without materializing candle arrays."""
    manifest = load_hlcvs_manifest(cache_dir) if manifest is None else manifest
    if manifest is None:
        raise HlcvsManifestError(f"HLCV manifest missing from {cache_dir}")
    if not manifest_has_required_schema(manifest):
        raise HlcvsManifestError(f"HLCV manifest schema is missing or unsupported in {cache_dir}")
    if expected_cache_hash is not None and manifest.get("config_hash") != expected_cache_hash:
        raise HlcvsManifestError(f"HLCV manifest cache identity differs in {cache_dir}")
    requested = manifest.get("requested")
    if expected_exchange is not None and (
        not isinstance(requested, dict) or requested.get("exchange") != expected_exchange
    ):
        raise HlcvsManifestError(f"HLCV manifest exchange identity differs in {cache_dir}")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise HlcvsManifestError(f"HLCV manifest files section is missing in {cache_dir}")
    missing = [name for name in REQUIRED_HLCVS_MANIFEST_FILES if name not in files]
    if missing:
        raise HlcvsManifestError(
            f"HLCV manifest is missing required file entries in {cache_dir}: {missing}"
        )
    metadata = {
        name: _verify_json_artifact(cache_dir, name, files[name])
        for name in ("coins", "market_specific_settings", "candidate_report")
        if name in files
    }
    coins, mss = metadata["coins"], metadata["market_specific_settings"]
    if not isinstance(coins, list) or any(not isinstance(coin, str) for coin in coins):
        raise HlcvsManifestError(f"HLCV coins metadata must be a list of strings in {cache_dir}")
    if not isinstance(mss, dict) or any(not isinstance(mss.get(coin), dict) for coin in coins):
        raise HlcvsManifestError(f"HLCV market metadata must contain settings for every coin in {cache_dir}")
    return metadata


def verify_hlcvs_btc_artifacts(cache_dir, manifest=None, *, expected_cache_hash=None, expected_exchange=None):
    """Verify cached benchmark/clock evidence without materializing the independent candle payload."""
    manifest = load_hlcvs_manifest(cache_dir) if manifest is None else manifest
    metadata = verify_hlcvs_manifest_metadata(
        cache_dir, manifest, expected_cache_hash=expected_cache_hash, expected_exchange=expected_exchange,
    )
    files = manifest["files"]
    return (
        metadata,
        _verify_array_artifact(cache_dir, "btc_usd_prices", files["btc_usd_prices"]),
        _verify_array_artifact(cache_dir, "timestamps", files["timestamps"]),
    )


def verify_hlcvs_manifest(
    cache_dir: Path,
    manifest: dict[str, Any] | None = None,
    out_arrays: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Verify every artifact; optionally retain arrays to avoid decompression twice."""
    start = time.perf_counter()
    manifest = load_hlcvs_manifest(cache_dir) if manifest is None else manifest
    verify_hlcvs_manifest_metadata(cache_dir, manifest)
    files = manifest["files"]
    for name in ("hlcvs", "btc_usd_prices", "timestamps"):
        array = _verify_array_artifact(cache_dir, name, files[name])
        if out_arrays is not None:
            out_arrays[name] = array
    logging.info(
        "[hlcvs] verified manifest for %s in %.2fs",
        cache_dir,
        time.perf_counter() - start,
    )
    return manifest
