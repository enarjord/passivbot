"""Optional, self-contained compression for large candle gap histories."""

import base64
import json
import os
from pathlib import Path
import stat
import tempfile
import zlib

FORMAT = "candle-gaps-zlib-v1"
MARKER = ".compress-known-gaps"
_MIN_BYTES = 64 * 1024
_MAX_BYTES = 16 * 1024 * 1024


class CandleIndexError(ValueError):
    """The index contains metadata we cannot safely interpret."""


def encode_gaps(raw: str) -> str:
    """Return a JSON array or a smaller JSON string containing that exact array."""
    # The gap serializer uses ensure_ascii, so character and byte lengths agree.
    if not _MIN_BYTES <= len(raw) <= _MAX_BYTES:
        return raw
    compressed = zlib.compress(raw.encode("ascii"), level=1)
    encoded = json.dumps(base64.b64encode(compressed).decode("ascii"))
    return encoded if len(encoded) < len(raw) else raw


def load_index(handle):
    """Preserve the existing plain index recovery policy for untagged JSON."""
    raw = handle.read()
    try:
        index = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        if FORMAT.encode() in raw:
            raise CandleIndexError("Damaged compressed candle index") from exc
        raise
    return expand_index(index)


def expand_index(index):
    """Decode before any migration, default insertion, repair or gap filtering."""
    if not isinstance(index, dict):
        return index
    for key, value in index.items():
        if key != "meta" and isinstance(value, list) and value and value[0] == FORMAT:
            raise CandleIndexError("Misplaced compressed candle metadata")
    if not isinstance(index.get("meta"), list):
        return index
    if not isinstance(index.get("shards", {}), dict):
        raise CandleIndexError("Invalid shard mapping in compressed candle index")
    envelope = index["meta"]
    if len(envelope) != 2 or envelope[0] != FORMAT or not isinstance(envelope[1], dict):
        raise CandleIndexError("Unsupported candle index metadata envelope")
    meta = envelope[1]
    encoded = meta.get("known_gaps")
    if not isinstance(encoded, str) or len(encoded) > _MAX_BYTES:
        raise CandleIndexError("Invalid compressed candle gap field")
    try:
        compressed = base64.b64decode(encoded, validate=True)
        stream = zlib.decompressobj()
        raw = stream.decompress(compressed, _MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES or not stream.eof or stream.unused_data:
            raise ValueError("Invalid or oversized stream")
        gaps = json.loads(raw.decode("ascii"))
        if not isinstance(gaps, list):
            raise ValueError("Expected a gap list")
    except (ValueError, zlib.error, RecursionError) as exc:
        raise CandleIndexError("Invalid compressed candle gap history") from exc
    return {**index, "meta": {**meta, "known_gaps": gaps}}


def expand_file(path: Path) -> bool:
    """Restore one tagged index offline, preserving the original on failure."""
    import portalocker

    if path.is_symlink():
        raise CandleIndexError("Refusing to replace a symlink")
    with path.open("rb") as source:
        original = os.fstat(source.fileno())
        index = json.load(source)
    expanded = expand_index(index)
    if expanded is index:
        return False
    with portalocker.Lock(str(path) + ".lock", timeout=0, fail_when_locked=True):
        current = path.lstat()
        if (
            not os.path.samestat(original, current)
            or original.st_ctime_ns != current.st_ctime_ns
            or original.st_mtime_ns != current.st_mtime_ns
        ):
            raise CandleIndexError("Index changed before expansion")
        staged = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with staged:
                payload = json.dumps(expanded, separators=(",", ":"), sort_keys=True)
                staged.write(payload.encode("utf-8"))
                staged.flush()
                # Replacement must leave the previous account able to read its proof.
                fd = staged.fileno()
                target = os.fstat(fd)
                if (target.st_uid, target.st_gid) != (original.st_uid, original.st_gid):
                    if not hasattr(os, "fchown"):
                        raise CandleIndexError("Cannot preserve candle index owner")
                    os.fchown(fd, original.st_uid, original.st_gid)
                os.chmod(staged.name, stat.S_IMODE(original.st_mode))
                os.fsync(fd)
            os.replace(staged.name, path)
        finally:
            Path(staged.name).unlink(missing_ok=True)
        return True


def expand_tree(root: Path) -> int:
    """Traverse the exchange/timeframe/symbol layout without hiding scan errors."""
    import portalocker

    failures = []

    def directories(parent):
        with os.scandir(parent) as entries:
            for entry in entries:
                if entry.is_symlink():
                    failures.append(f"{entry.path} (symlink, restore the real directory before expansion)")
                elif entry.is_dir():
                    yield Path(entry.path)
                elif entry.name == "index.json":
                    failures.append(f"{entry.path} (unexpected depth, specify the OHLCV root)")

    count = 0
    for exchange in directories(root):
        for timeframe in directories(exchange):
            for symbol in directories(timeframe):
                path = symbol / "index.json"
                try:
                    path.lstat()
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    failures.append(f"{path} ({type(exc).__name__})")
                    continue
                try:
                    count += expand_file(path)
                except (ValueError, OSError, RecursionError, portalocker.LockException) as exc:
                    failures.append(f"{path} ({type(exc).__name__})")
    if failures:
        raise CandleIndexError("Failed to expand candle indexes:\n" + "\n".join(failures))
    return count


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Expand candle indexes with all cache users stopped")
    parser.add_argument("--expand", type=Path, required=True, metavar="OHLCV_ROOT")
    root = parser.parse_args().expand
    if not root.is_dir() or (root / MARKER).exists():
        parser.error(f"Specify an existing OHLCV root and remove {MARKER} before expanding")
    count = expand_tree(root)
    print(f"Expanded {count} candle indexes")
