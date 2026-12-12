"""Compact known-gap persistence and empty-refresh checkpoint identity."""

import asyncio
import json
import random
import threading
from pathlib import Path

import pytest

import candlestick_manager as candle
from candlestick_manager import (
    CandlestickManager,
    GAP_REASON_AUTO,
    GAP_REASON_FETCH_FAILED,
    GAP_REASON_MANUAL,
    GAP_REASON_NO_TRADES,
    ONE_MIN_MS,
    _GapMetadataList,
    _dump_candle_index,
)

SYMBOL = "SYN/USDT:USDT"
NOW = 1_800_000_000_000
BASE = 1_700_000_000_000 // ONE_MIN_MS * ONE_MIN_MS
GAP_KEYS = {
    "start_ts", "end_ts", "retry_count", "reason",
    "added_at", "last_retry_at", "last_contextual_retry_at",
}


def make_manager(tmp_path, clock=None):
    manager = CandlestickManager(exchange=None, exchange_name="synthetic", cache_dir=str(tmp_path))
    manager._now_ms_callback = clock or (lambda: NOW)
    return manager


def minute(offset):
    return BASE + offset * ONE_MIN_MS


def gap(start, end, reason, *, retry=3, added=NOW - 10, last=None, contextual=0):
    return {
        "start_ts": minute(start), "end_ts": minute(end), "retry_count": retry,
        "reason": reason, "added_at": added,
        "last_retry_at": added if last is None else last,
        "last_contextual_retry_at": contextual,
    }


def disk_gaps(manager):
    with open(manager._index_path(SYMBOL), encoding="utf-8") as f:
        return json.load(f)["meta"]["known_gaps"]


def reads(manager, windows):
    return {
        "enhanced": manager._get_known_gaps_enhanced(SYMBOL),
        "ranges": [manager._get_known_gaps_in_range(SYMBOL, lo, hi) for lo, hi in windows],
        "summary": manager.get_gap_summary(SYMBOL),
    }


def write_legacy_index(manager, gaps):
    path = Path(manager._index_path(SYMBOL))
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "known_gaps": gaps, "last_refresh_ms": NOW - ONE_MIN_MS, "last_final_ts": 0,
        "observed_start_ts": None, "authoritative_start_ts": None,
    }
    # The previous writer's verbose layout: default separators, every key present.
    path.write_text(json.dumps({"meta": meta, "shards": {}}, sort_keys=True), encoding="utf-8")
    return path


def mixed_gaps():
    rng = random.Random(11)
    out = []
    cursor = 0
    reasons = [GAP_REASON_NO_TRADES, GAP_REASON_AUTO, GAP_REASON_FETCH_FAILED, GAP_REASON_MANUAL]
    for i in range(200):
        width = rng.randrange(1, 4)
        added = NOW - rng.randrange(10**9)
        out.append(gap(
            cursor, cursor + width - 1, rng.choice(reasons), retry=rng.randrange(0, 4),
            added=added, last=added if i % 3 else added + rng.randrange(1, 10**6),
            contextual=0 if i % 4 else NOW - rng.randrange(10**7),
        ))
        cursor += width + rng.randrange(1, 5)
    return out


def test_legacy_verbose_index_loads_and_reads_identically_after_compact_rewrite(tmp_path):
    legacy = mixed_gaps() + [
        # Legacy shapes keep their read-time defaults and are written unchanged.
        {"start_ts": minute(5000), "end_ts": minute(5001), "reason": GAP_REASON_AUTO},
        {"start_ts": minute(5010), "end_ts": minute(5010), "retry_count": 3,
         "reason": GAP_REASON_NO_TRADES, "added_at": NOW - 5},
        [minute(5020), minute(5021)],
    ]
    manager = make_manager(tmp_path)
    write_legacy_index(manager, legacy)
    windows = [(minute(lo), minute(lo + 40)) for lo in range(-5, 5050, 37)]
    before = reads(manager, windows)
    raw_before = json.loads(json.dumps(manager._ensure_symbol_index(SYMBOL)["meta"]["known_gaps"]))

    assert manager._save_index(SYMBOL)
    restarted = make_manager(tmp_path)
    assert reads(restarted, windows) == before
    raw_after = json.loads(json.dumps(restarted._ensure_symbol_index(SYMBOL)["meta"]["known_gaps"]))
    assert raw_after[:-3] == raw_before[:-3]
    # The six-key legacy record gains only defaults equal to its read-time values.
    assert raw_after[-3] == raw_before[-3]
    assert raw_after[-2] == {**raw_before[-2], "last_retry_at": NOW - 5,
                             "last_contextual_retry_at": 0}
    assert raw_after[-1] == raw_before[-1]

    on_disk = disk_gaps(restarted)
    for record, original in zip(on_disk[:200], legacy[:200]):
        assert ("last_retry_at" in record) == (original["last_retry_at"] != original["added_at"])
        assert ("last_contextual_retry_at" in record) == (original["last_contextual_retry_at"] != 0)
        assert {"start_ts", "end_ts", "retry_count", "reason", "added_at"} <= set(record)
    assert on_disk[-3] == legacy[-3] and on_disk[-1] == legacy[-1]


def test_compacted_records_are_canonical_after_load(tmp_path):
    manager = make_manager(tmp_path)
    manager._save_known_gaps_enhanced(SYMBOL, mixed_gaps())
    restarted = make_manager(tmp_path)
    records = restarted._ensure_symbol_index(SYMBOL)["meta"]["known_gaps"]
    assert all(set(record) == GAP_KEYS and record.is_canonical() for record in records)
    assert [dict(record) for record in records] == [
        dict(record) for record in manager._ensure_symbol_index(SYMBOL)["meta"]["known_gaps"]
    ]


def test_index_serializer_matches_sorted_json_and_tracks_owned_mutations():
    gaps = _GapMetadataList([gap(0, 1, GAP_REASON_NO_TRADES), gap(3, 3, GAP_REASON_AUTO, retry=1)])
    index = {"shards": {"d": {"count": 1, "path": "x"}}, "meta": {"known_gaps": gaps, "z": [1]}}

    def reference():
        compact = [candle._compact_persisted_gap(record) for record in index["meta"]["known_gaps"]]
        payload = {**index, "meta": {**index["meta"], "known_gaps": compact}}
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()

    assert _dump_candle_index(index) == reference()
    cached = gaps.persisted_json()
    assert gaps.persisted_json() is cached
    gaps[1]["last_contextual_retry_at"] = 7
    assert gaps.persisted_json() is not cached
    assert _dump_candle_index(index) == reference()

    external = {"start_ts": minute(9), "end_ts": minute(9), "reason": GAP_REASON_MANUAL}
    gaps.append(external)  # Adopting an external container disables reuse.
    assert _dump_candle_index(index) == reference()
    external["end_ts"] = minute(12)
    assert _dump_candle_index(index) == reference()
    assert _dump_candle_index(None) == b"null"


def test_clear_range_miss_uses_current_owned_index(tmp_path, monkeypatch):
    manager = make_manager(tmp_path)
    manager._save_known_gaps_enhanced(SYMBOL, [
        gap(i, i, GAP_REASON_NO_TRADES) for i in range(0, 4000, 2)
    ])
    window = (minute(21), minute(21))
    with monkeypatch.context() as patch:
        def unexpected(*args):
            pytest.fail("a disjoint clear must not normalize or save history")

        patch.setattr(manager, "_normalize_gap_entries", unexpected)
        patch.setattr(manager, "_save_index", unexpected)
        assert manager.clear_known_gaps(SYMBOL, date_range=window) == 0

    # A peer replaced the index since the cached miss. A partial overlap
    # clears the complete proof record and invalidates the dependent EMA.
    peer = make_manager(tmp_path)
    peer._save_known_gaps_enhanced(SYMBOL, [gap(20, 22, GAP_REASON_NO_TRADES)])
    invalidations = []
    monkeypatch.setattr(manager, "_invalidate_ema_cache",
                        lambda symbol, timeframe: invalidations.append((symbol, timeframe)))
    assert manager.clear_known_gaps(SYMBOL, date_range=window) == 1
    assert (SYMBOL, "1m") in invalidations
    assert disk_gaps(manager) == []


@pytest.mark.parametrize("difference", [
    {}, {"added_at": NOW}, {"last_retry_at": NOW}, {"last_contextual_retry_at": NOW},
    {"retry_count": 2}, {"reason": GAP_REASON_FETCH_FAILED},
])
def test_linear_gap_coalescing_matches_boundary_sweep(tmp_path, monkeypatch, difference):
    manager = make_manager(tmp_path)
    first = gap(0, 2, GAP_REASON_AUTO)
    second = {**gap(3, 5, GAP_REASON_AUTO), **difference}
    # Reversed inputs force the overlap sweep without changing the winners.
    manager._save_known_gaps_enhanced(SYMBOL, [second, first])
    expected = disk_gaps(manager)
    assert len(expected) == (2 if difference else 1)

    def unexpected(*args):
        pytest.fail("ordered disjoint gaps should not rebuild the boundary heap")

    monkeypatch.setattr(manager, "_resolve_gap_overlaps", unexpected)
    manager._save_known_gaps_enhanced(SYMBOL, [first, second])
    assert disk_gaps(manager) == expected
    assert first["end_ts"] == minute(2)
    assert make_manager(tmp_path)._get_known_gaps_enhanced(SYMBOL) == (
        [first, second] if difference else [gap(0, 5, GAP_REASON_AUTO)]
    )


def test_ordered_overlaps_and_subminute_offsets_keep_sweep_precedence(tmp_path):
    manager = make_manager(tmp_path)
    first = gap(0, 5, GAP_REASON_AUTO)
    proof = gap(1, 3, GAP_REASON_NO_TRADES)
    later = gap(2, 4, GAP_REASON_FETCH_FAILED)
    manager._save_known_gaps_enhanced(SYMBOL, [first, proof, later])
    assert manager._get_known_gaps_enhanced(SYMBOL) == [
        gap(0, 0, GAP_REASON_AUTO), proof, gap(4, 4, GAP_REASON_FETCH_FAILED),
        gap(5, 5, GAP_REASON_AUTO),
    ]
    off_grid = {**gap(6, 8, GAP_REASON_MANUAL), "start_ts": minute(6) - 1}
    manager._save_known_gaps_enhanced(SYMBOL, [first, off_grid])
    expected = disk_gaps(manager)
    manager._save_known_gaps_enhanced(SYMBOL, [off_grid, first])
    assert disk_gaps(manager) == expected


def test_partial_clear_keeps_adjacent_proof_from_another_epoch(tmp_path):
    """Records from different epochs stay separate, so a range clear keeps its neighbour."""
    manager = make_manager(tmp_path)
    manager._save_known_gaps_enhanced(SYMBOL, [
        gap(1, 1, GAP_REASON_NO_TRADES, added=NOW - 20),
        gap(2, 3, GAP_REASON_NO_TRADES, added=NOW - 10),
    ])
    assert manager.clear_known_gaps(SYMBOL, date_range=(minute(2), minute(3))) == 1
    assert [
        (r["start_ts"], r["end_ts"]) for r in make_manager(tmp_path)._get_known_gaps_enhanced(SYMBOL)
    ] == [(minute(1), minute(1))]


def test_isolated_no_trade_holes_remain_exact(tmp_path):
    manager = make_manager(tmp_path)
    for offset in range(0, 60, 3):
        manager._record_verified_gap(SYMBOL, minute(offset), minute(offset + 1))
    stored = make_manager(tmp_path)._get_known_gaps_enhanced(SYMBOL)
    assert [(r["start_ts"], r["end_ts"]) for r in stored] == [
        (minute(offset), minute(offset + 1)) for offset in range(0, 60, 3)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interruption",
    [None, "competing_writer", "gap_record_mutation", "gap_write", "unowned_gap_mutation"],
)
@pytest.mark.parametrize("compressed", [False, True])
async def test_empty_refresh_checkpoint_detects_gap_metadata_changes(
    tmp_path, monkeypatch, interruption, compressed,
):
    if compressed:
        import candle_index
        monkeypatch.setattr(candle_index, "_MIN_BYTES", 1)
        (tmp_path / "ohlcv").mkdir(exist_ok=True)
        (tmp_path / "ohlcv" / candle_index.MARKER).touch()
    owner = make_manager(tmp_path)
    successor = make_manager(tmp_path)
    owner._save_known_gaps_enhanced(SYMBOL, mixed_gaps())
    owner._set_last_refresh_meta(SYMBOL, 1000)
    if interruption == "unowned_gap_mutation":
        meta = owner._ensure_symbol_index(SYMBOL)["meta"]
        meta["known_gaps"] = [dict(record) for record in meta["known_gaps"]]
    path = Path(owner._index_path(SYMBOL))
    expected_gaps = owner._get_known_gaps_enhanced(SYMBOL)
    staging_started = asyncio.Event()
    unblock_fsync = threading.Event()
    loop = asyncio.get_running_loop()
    original_fsync = candle.os.fsync
    event_loop_thread = threading.get_ident()

    def delayed_fsync(fd):
        if threading.get_ident() != event_loop_thread:
            loop.call_soon_threadsafe(staging_started.set)
            assert unblock_fsync.wait(timeout=10)
        original_fsync(fd)

    monkeypatch.setattr(candle.os, "fsync", delayed_fsync)
    task = asyncio.create_task(owner._save_empty_refresh_checkpoint(SYMBOL, 2000))
    try:
        await asyncio.wait_for(staging_started.wait(), timeout=2)
        gaps = owner._ensure_symbol_index(SYMBOL)["meta"]["known_gaps"]
        if interruption == "competing_writer":
            successor._set_last_refresh_meta(SYMBOL, 3000)
        elif interruption == "gap_record_mutation":
            assert isinstance(gaps, _GapMetadataList)
            gaps[0]["reason"] = "exchange_downtime"
        elif interruption == "unowned_gap_mutation":
            assert not isinstance(gaps, _GapMetadataList)
            gaps[0]["end_ts"] += ONE_MIN_MS
        elif interruption == "gap_write":
            monkeypatch.setattr(owner, "_save_index", lambda *args, **kwargs: True)
            owner._record_verified_gap(SYMBOL, minute(9000), minute(9000))
    finally:
        unblock_fsync.set()

    published = await task
    assert published is (interruption is None)
    restarted = make_manager(tmp_path)
    assert restarted.get_last_refresh_ms(SYMBOL) == {None: 2000, "competing_writer": 3000}.get(
        interruption, 1000
    )
    if interruption in {None, "competing_writer"}:
        assert restarted._get_known_gaps_enhanced(SYMBOL) == expected_gaps
    assert list(path.parent.glob(".index-*.tmp")) == []
