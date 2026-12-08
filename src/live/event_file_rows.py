from __future__ import annotations

import gzip
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


def event_segment_logical_key(path: Path) -> tuple[Path, str]:
    """Return a stable logical segment identity pairing plain and .gz siblings."""
    name = path.name
    if name.endswith(".ndjson.gz"):
        base_name = name[:-3]
        if base_name != "current.ndjson" and not base_name.endswith(".current.ndjson"):
            return path.parent, base_name
    return path.parent, name


def event_segment_sibling(path: Path) -> Path | None:
    """Return the plain/gzip handoff sibling for a rotated monitor NDJSON segment."""
    name = path.name
    if name == "current.ndjson" or name.endswith(".current.ndjson"):
        return None
    if name.endswith(".ndjson.gz"):
        plain_name = name[:-3]
        if plain_name == "current.ndjson" or plain_name.endswith(".current.ndjson"):
            return None
        return path.with_name(plain_name)
    if name.endswith(".ndjson"):
        return path.with_name(name + ".gz")
    return None


def resolve_event_segment_file(path: Path) -> Path | None:
    """Return path if it is an existing file, or its plain/gzip rotated sibling after handoff."""
    if path.is_file():
        return path
    sibling = event_segment_sibling(path)
    if sibling is not None and sibling.is_file():
        return sibling
    return None


def deduplicate_event_segments(paths: Iterable[Path]) -> list[Path]:
    """Collapse plain/gzip rotated sibling pairs into one logical segment, preferring .gz."""
    chosen: dict[tuple[Path, str], Path] = {}
    order: list[tuple[Path, str]] = []
    for path in paths:
        key = event_segment_logical_key(path)
        existing = chosen.get(key)
        if existing is None:
            chosen[key] = path
            order.append(key)
        elif path.name.endswith(".gz") and not existing.name.endswith(".gz"):
            chosen[key] = path
    return [chosen[key] for key in order]


@dataclass
class EventRowWindow:
    limited: bool = False
    skipped_lines: int | None = None
    skipped_lines_exact: bool = True
    skipped_bytes: int = 0
    line_numbers_exact: bool = True
    method: str = "full_scan"
    physical_bytes_read: int | None = None
    decoded_bytes_read: int | None = None
    resolved_path: Path | None = None


def _open_text(path: Path):
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _stream_position(stream) -> int | None:
    tell = getattr(stream, "tell", None)
    if not callable(tell):
        return None
    try:
        position = int(tell())
    except (OSError, TypeError, ValueError):
        return None
    return position if position >= 0 else None


def _full_scan_read_positions(path: Path, stream) -> tuple[int | None, int | None]:
    buffer = getattr(stream, "buffer", None)
    if path.name.endswith(".gz"):
        return (
            _stream_position(getattr(buffer, "fileobj", None)),
            _stream_position(buffer),
        )
    position = _stream_position(buffer)
    return position, position


def _plain_tail_rows(path: Path, *, max_lines: int) -> tuple[list[tuple[int, str]], EventRowWindow]:
    if max_lines <= 0:
        return [], EventRowWindow()
    size = path.stat().st_size
    if size <= 0:
        return [], EventRowWindow(
            limited=True,
            skipped_lines=0,
            skipped_lines_exact=True,
            skipped_bytes=0,
            line_numbers_exact=True,
            method="seek_tail",
            physical_bytes_read=0,
            decoded_bytes_read=0,
        )

    chunk_size = 64 * 1024
    chunks: list[bytes] = []
    pos = size
    newline_count = 0
    with open(path, "rb") as stream:
        while pos > 0 and newline_count <= max_lines:
            read_size = min(chunk_size, pos)
            pos -= read_size
            stream.seek(pos)
            chunk = stream.read(read_size)
            chunks.append(chunk)
            newline_count += chunk.count(b"\n")

    reached_start = pos == 0
    data = b"".join(reversed(chunks))
    raw_lines = data.splitlines()
    if not reached_start:
        raw_lines = raw_lines[-max_lines:]
    elif len(raw_lines) > max_lines:
        raw_lines = raw_lines[-max_lines:]

    decoded = [line.decode("utf-8", errors="replace") for line in raw_lines]
    skipped_lines = None
    if reached_start:
        skipped_lines = max(0, len(data.splitlines()) - len(decoded))
    skipped_bytes = max(0, pos)
    line_numbers_exact = skipped_lines is not None
    line_offset = int(skipped_lines or 0)
    rows = [(line_offset + idx, line) for idx, line in enumerate(decoded, start=1)]
    return rows, EventRowWindow(
        limited=True,
        skipped_lines=skipped_lines,
        skipped_lines_exact=skipped_lines is not None,
        skipped_bytes=skipped_bytes,
        line_numbers_exact=line_numbers_exact,
        method="seek_tail",
        physical_bytes_read=len(data),
        decoded_bytes_read=len(data),
    )


def _gzip_tail_rows(
    path: Path, *, max_lines: int
) -> tuple[deque[tuple[int, str]], EventRowWindow]:
    physical_bytes_read = int(path.stat().st_size)
    with _open_text(path) as stream:
        rows = deque(enumerate(stream, start=1), maxlen=max_lines)
        decoded_bytes_read = int(stream.buffer.tell())
    skipped_lines = max(0, int(rows[0][0]) - 1) if rows else 0
    return rows, EventRowWindow(
        limited=True,
        skipped_lines=skipped_lines,
        skipped_lines_exact=True,
        skipped_bytes=0,
        line_numbers_exact=True,
        method="sequential_gzip_tail",
        physical_bytes_read=physical_bytes_read,
        decoded_bytes_read=decoded_bytes_read,
    )


@contextmanager
def event_file_rows(path: Path, *, max_tail_lines: int = 0, text_opener=None):
    tail_lines = max(0, int(max_tail_lines))
    opener = _open_text if text_opener is None else text_opener
    if tail_lines <= 0:
        window = EventRowWindow()
        active_path = path
        try:
            stream = opener(active_path)
        except FileNotFoundError:
            sibling = event_segment_sibling(active_path)
            if sibling is None:
                raise
            active_path = sibling
            stream = opener(active_path)
        window.resolved_path = active_path
        with stream:
            yield enumerate(stream, start=1), window
            window.physical_bytes_read, window.decoded_bytes_read = _full_scan_read_positions(
                active_path, stream
            )
        return
    if not path.name.endswith(".gz"):
        active_path = path
        try:
            rows, window = _plain_tail_rows(path, max_lines=tail_lines)
        except FileNotFoundError:
            sibling = event_segment_sibling(path)
            if sibling is None:
                raise
            active_path = sibling
            rows, window = _gzip_tail_rows(sibling, max_lines=tail_lines)
        window.resolved_path = active_path
        yield rows, window
        return
    active_path = path
    try:
        rows, window = _gzip_tail_rows(path, max_lines=tail_lines)
    except FileNotFoundError:
        sibling = event_segment_sibling(path)
        if sibling is None:
            raise
        active_path = sibling
        rows, window = _plain_tail_rows(sibling, max_lines=tail_lines)
    window.resolved_path = active_path
    yield rows, window
