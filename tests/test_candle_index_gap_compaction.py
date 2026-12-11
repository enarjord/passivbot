"""Compact known-gap persistence and empty-refresh checkpoint identity."""

import asyncio
import json
import random
import threading
from pathlib import Path

import numpy as np
import pytest

import candlestick_manager as candle
from candlestick_manager import (
    CANDLE_DTYPE,
    CandlestickManager,
    GAP_REASON_AUTO,
    GAP_REASON_FETCH_FAILED,
    GAP_REASON_MANUAL,
    GAP_REASON_NO_ARCHIVE,
    GAP_REASON_NO_TRADES,
    ONE_MIN_MS,
    _GapMetadataList,
    _KnownGapIndex,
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


def coverage(gaps, manager, now):
    """Per-minute (reason, retry decision, contextual-proof decision)."""
    out = {}
    for record in gaps:
        for ts in range(record["start_ts"], record["end_ts"] + 1, ONE_MIN_MS):
            assert ts not in out
            out[ts] = (
                record["reason"],
                manager._should_retry_gap(record, now_ms=now),
                manager._kucoin_contextual_retry_due(record, now_ms=now),
            )
    return out


def test_only_persistent_terminal_fragments_merge_across_epochs(tmp_path):
    manager = make_manager(tmp_path)
    fragments = [
        # Adjacent persistent terminal fragments with distinct epochs merge.
        gap(0, 0, GAP_REASON_NO_TRADES, added=NOW - 50, last=NOW - 40),
        gap(1, 2, GAP_REASON_NO_TRADES, added=NOW - 30, contextual=NOW - 99),
        gap(3, 3, GAP_REASON_NO_TRADES, retry=4, added=NOW - 20),
        # A different terminal reason is a proof boundary.
        gap(4, 5, GAP_REASON_MANUAL, added=NOW - 10),
        gap(6, 6, GAP_REASON_MANUAL, added=NOW - 5),
        # Retryable neighbours keep independent retry clocks.
        gap(7, 7, GAP_REASON_FETCH_FAILED, retry=1, added=NOW - 1),
        gap(8, 8, GAP_REASON_FETCH_FAILED, retry=1, added=NOW - 2),
        gap(9, 9, GAP_REASON_NO_TRADES, added=NOW - 3),
        gap(10, 10, GAP_REASON_AUTO, retry=3, added=NOW - 7 * 24 * 60 * ONE_MIN_MS),
        gap(11, 11, GAP_REASON_AUTO, retry=3, added=NOW - 4),
        # A terminal reason below the retry limit is still retryable.
        gap(12, 12, GAP_REASON_NO_ARCHIVE, retry=1, added=NOW - 6),
        gap(13, 13, GAP_REASON_NO_ARCHIVE, retry=1, added=NOW - 8),
        # Non-adjacent proof never bridges the unresolved minute between.
        gap(15, 15, GAP_REASON_NO_TRADES, added=NOW - 9),
    ]
    manager._save_known_gaps_enhanced(SYMBOL, [dict(record) for record in fragments])
    stored = manager._get_known_gaps_enhanced(SYMBOL)

    assert [(r["start_ts"], r["end_ts"], r["reason"]) for r in stored] == [
        (minute(0), minute(3), GAP_REASON_NO_TRADES),
        (minute(4), minute(6), GAP_REASON_MANUAL),
        (minute(7), minute(7), GAP_REASON_FETCH_FAILED),
        (minute(8), minute(8), GAP_REASON_FETCH_FAILED),
        (minute(9), minute(9), GAP_REASON_NO_TRADES),
        (minute(10), minute(10), GAP_REASON_AUTO),
        (minute(11), minute(11), GAP_REASON_AUTO),
        (minute(12), minute(12), GAP_REASON_NO_ARCHIVE),
        (minute(13), minute(13), GAP_REASON_NO_ARCHIVE),
        (minute(15), minute(15), GAP_REASON_NO_TRADES),
    ]
    assert stored[0]["retry_count"] == 4
    assert stored[0]["added_at"] == NOW - 50
    assert stored[0]["last_retry_at"] == NOW - 20
    for now in (NOW, NOW + 10 * ONE_MIN_MS, NOW + 8 * 24 * 60 * ONE_MIN_MS):
        assert coverage(stored, manager, now) == coverage(fragments, manager, now)
    assert manager._get_known_gaps_in_range(SYMBOL, minute(14), minute(14)) == []


@pytest.mark.parametrize("pattern", ["sliding_start", "sliding_end", "sliding_both"])
def test_re_recording_terminal_range_with_moving_boundary_does_not_fragment(tmp_path, pattern):
    clock = [NOW]
    manager = make_manager(tmp_path, clock=lambda: clock[0])
    for i in range(40):
        clock[0] += ONE_MIN_MS
        start = i if pattern != "sliding_end" else 0
        end = 500 + (i if pattern != "sliding_start" else 0)
        if pattern == "sliding_start":
            manager._add_known_gap(
                SYMBOL, minute(start), minute(end), reason="pre_inception", retry_count=3
            )
        else:
            manager._record_verified_gap(
                SYMBOL, minute(start), minute(end), reason=GAP_REASON_NO_ARCHIVE
            )
    stored = make_manager(tmp_path)._get_known_gaps_enhanced(SYMBOL)
    assert len(stored) == 1
    assert stored[0]["start_ts"] == minute(0)
    assert stored[0]["end_ts"] == minute(500 if pattern == "sliding_start" else 539)
    assert not manager._should_retry_gap(stored[0], now_ms=clock[0] + 10**12)


@pytest.mark.parametrize("exchange_name", ["kucoin", "hyperliquid"])
def test_fragmented_and_merged_gaps_give_identical_reader_decisions(tmp_path, exchange_name):
    merged_records = 0
    for seed in range(25):
        rng = random.Random(seed)
        fragments, offset = [], -600
        while offset < -40:
            offset += rng.randrange(1, 12) if rng.random() < 0.45 else 0
            width = rng.randrange(1, 8)
            fragments.append(gap(
                offset, offset + width - 1,
                rng.choice([GAP_REASON_NO_TRADES] * 3 + [
                    GAP_REASON_MANUAL, GAP_REASON_NO_ARCHIVE,
                    GAP_REASON_AUTO, GAP_REASON_FETCH_FAILED,
                ]),
                retry=rng.choice([3, 3, 3, 1]), added=BASE - rng.randrange(10**9),
                contextual=rng.choice([0, BASE - 10**5, BASE - 10**7]),
            ))
            offset += width
        covered = {
            ts for record in fragments
            for ts in range(record["start_ts"], record["end_ts"] + 1, ONE_MIN_MS)
        }
        timestamps = [minute(i) for i in range(-600, 0) if minute(i) not in covered]
        rows = np.ones(len(timestamps), dtype=CANDLE_DTYPE)
        rows["ts"] = timestamps

        def build(name):
            manager = make_manager(tmp_path / f"{seed}-{name}", clock=lambda: BASE)
            manager._ex_id = exchange_name
            manager._cache[SYMBOL] = rows.copy()
            return manager

        raw, merged = build("raw"), build("merged")
        # Install the pre-merge records directly, as an existing index supplies them.
        raw._ensure_symbol_index(SYMBOL)["meta"]["known_gaps"] = _GapMetadataList(fragments)
        merged._save_known_gaps_enhanced(SYMBOL, fragments)
        merged_records += len(fragments) - len(merged._get_known_gaps_enhanced(SYMBOL))

        def decisions(manager, lo, hi):
            records = _KnownGapIndex(manager._get_known_gaps_in_range(SYMBOL, lo, hi))
            return (
                manager._fetch_start_after_deferred_gap_prefix(SYMBOL, lo, hi),
                manager._fetch_ranges_excluding_deferred_gaps(SYMBOL, lo, hi),
                manager._kucoin_contextual_verification_due(
                    records.overlapping(lo, hi), lo, hi, now_ms=BASE
                ),
                manager._unverified_candle_gap_ranges(SYMBOL, lo, hi),
                manager._unverified_uncovered_gap_ranges(SYMBOL, lo, hi),
                manager._rms_no_trade_spans(SYMBOL),
            )

        for _ in range(20):
            lo = rng.randrange(-600, -10)
            window = minute(lo), minute(lo + rng.randrange(120))
            assert decisions(raw, *window) == decisions(merged, *window)
    assert merged_records > 0


def test_range_clear_drops_whole_merged_terminal_record(tmp_path):
    """A partial forced refetch drops whole records, so a merged one loses its full proof."""
    manager = make_manager(tmp_path)
    manager._save_known_gaps_enhanced(SYMBOL, [
        gap(0, 4, GAP_REASON_NO_TRADES, added=NOW - 20),
        gap(5, 9, GAP_REASON_NO_TRADES, added=NOW - 10),
        gap(20, 20, GAP_REASON_NO_TRADES),
    ])
    assert manager.clear_known_gaps(SYMBOL, date_range=(minute(7), minute(8))) == 1
    assert [r["start_ts"] for r in manager._get_known_gaps_enhanced(SYMBOL)] == [minute(20)]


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
async def test_empty_refresh_checkpoint_detects_gap_metadata_changes(
    tmp_path, monkeypatch, interruption,
):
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
