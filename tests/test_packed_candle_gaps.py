"""Public index bytes, mutable aliases and range selection across storage modes."""

import random
from pathlib import Path

import pytest

import candlestick_manager as cm

SYMBOL = "TEST/USDT:USDT"


def records(count=600):
    return [
        dict(start_ts=i * 180000, end_ts=i * 180000 + 60000,
             reason="no_trades" if i % 2 else "auto_detected",
             retry_count=i % 4, added_at=i, last_retry_at=i + i % 2,
             last_contextual_retry_at=i % 7)
        for i in range(count)
    ]


def manager(root):
    return cm.CandlestickManager(exchange_name="synthetic", cache_dir=str(root))


@pytest.mark.parametrize("compress", [True, False])
def test_range_projection_and_checkpoint_bytes_survive_restart(tmp_path, compress):
    owner = manager(tmp_path)
    owner._compress_gaps = compress
    expected = records(1500)
    owner._save_known_gaps_enhanced(SYMBOL, expected)
    for bot in (owner, manager(tmp_path)):
        index = bot._ensure_symbol_index(SYMBOL)
        gaps = index["meta"]["known_gaps"]
        assert isinstance(gaps, cm._PackedGaps)
        plain = {**index, "meta": {**index["meta"], "known_gaps": expected}}
        assert bot._ema_index_content(index) == bot._ema_index_content(plain)
        for mode in (compress, not compress, compress):
            assert cm._dump_candle_index(index, compress=mode) == cm._dump_candle_index(
                plain, compress=mode
            )
        assert bot._get_known_gaps_enhanced(SYMBOL) == expected
        rng = random.Random(42)
        for i in range(100):
            row = rng.choice(expected)
            start = row["start_ts"] + rng.choice([-1, 0, 60000, 60001])
            end = start + rng.randrange(5) * 60000
            matches = [r for r in expected if r["start_ts"] <= end and r["end_ts"] >= start]
            result = bot._get_known_gaps_in_range(SYMBOL, start, end)
            assert result == matches
            if result:
                result[0]["reason"] = "manual"
        assert bot._projection_shared_content_signature(SYMBOL, 0, 1, timeframe="1m")[1] == (
            (0, 1, "auto_detected"),
        )
        assert bot._get_known_gaps_enhanced(SYMBOL) == expected
        assert gaps._mutable is None


@pytest.mark.parametrize("fault", ["big", "missing", "extra", "type", "reversed", "overlap", "order", "legacy"])
def test_noncanonical_or_overlapping_rows_keep_original_representation(fault):
    rows = records()
    row = rows[-1]
    if fault == "big":
        row["retry_count"] = 2**100
    elif fault == "missing":
        del row["added_at"]
    elif fault == "extra":
        row["other"] = []
    elif fault == "type":
        row["added_at"] = True
    elif fault == "reversed":
        row["end_ts"] = 0
    elif fault == "overlap":
        row["start_ts"] = rows[-2]["end_ts"]
    elif fault == "order":
        rows.reverse()
    else:
        rows.append([1, 2])
    gaps = cm._own_gaps(rows)
    assert isinstance(gaps, cm._GapMetadataList)
    assert gaps == rows


def test_materialize_once_and_honor_external_aliases(tmp_path):
    bot = manager(tmp_path)
    bot._save_known_gaps_enhanced(SYMBOL, records())
    index = bot._ensure_symbol_index(SYMBOL)
    gaps = index["meta"]["known_gaps"]
    bot._index["alias"] = index
    assert bot.gap_memory_counts() == {"gap_rows": 600, "packed_gap_rows": 600}
    assert gaps._mutable is None
    before = cm._dump_candle_index(index)
    alias = gaps[0]
    assert bot.gap_memory_counts() == {"gap_rows": 600, "packed_gap_rows": 0}
    assert gaps._mutable is not None
    assert cm._dump_candle_index(index) == before
    alias["reason"] = "manual"
    assert bot._get_known_gaps_in_range(SYMBOL, 0, 0)[0]["reason"] == "manual"
    external = records(1)[0]
    gaps[1:2] = [external]
    bot._save_index(SYMBOL)
    external["reason"] = "no_trades"
    bot._save_index(SYMBOL)
    actual = manager(tmp_path)._get_known_gaps_enhanced(SYMBOL)
    assert actual[1] == external
    assert actual[0] == alias


@pytest.mark.asyncio
async def test_alias_during_staging_supersedes_checkpoint(monkeypatch, tmp_path):
    bot = manager(tmp_path)
    bot._save_known_gaps_enhanced(SYMBOL, records())
    fn = Path(bot._index_path(SYMBOL))
    before = fn.read_bytes()
    gaps = bot._ensure_symbol_index(SYMBOL)["meta"]["known_gaps"]
    stage = cm._stage_candle_index

    def change_after_stage(*args):
        path = stage(*args)
        gaps[0]["last_retry_at"] += 123
        return path

    monkeypatch.setattr(cm, "_stage_candle_index", change_after_stage)
    assert not await bot._save_empty_refresh_checkpoint(SYMBOL, 987)
    assert fn.read_bytes() == before
    assert not list(fn.parent.glob(".index-*.tmp"))


def test_large_disjoint_clear_and_terminal_proof_invalidation(tmp_path, monkeypatch):
    bot = manager(tmp_path)
    rows = records()
    bot._save_known_gaps_enhanced(SYMBOL, rows)
    calls = []
    monkeypatch.setattr(bot, "_invalidate_ema_cache", lambda *a, **k: calls.append(a))
    assert bot.clear_known_gaps(SYMBOL, date_range=(60001, 179999)) == 0
    assert not calls
    assert bot.clear_known_gaps(SYMBOL, date_range=(180000, 180000)) == 1
    assert calls
    assert manager(tmp_path)._get_known_gaps_enhanced(SYMBOL) == rows[:1] + rows[2:]


def test_direct_mutable_access_keeps_original_key_order():
    rows = [dict(sorted(row.items())) for row in records()]
    gaps = cm._own_gaps(rows)
    assert gaps[-1].popitem() == rows[-1].popitem()
    assert gaps == rows
