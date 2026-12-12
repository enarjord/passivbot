"""Lossless candle metadata persistence across refreshes and reader versions."""

import base64
import json
from pathlib import Path
import zlib

import pytest

import candle_index as codec
import candlestick_manager as cm
from tools import cache_integrity_doctor, candle_doctor

SYMBOL = "TEST/USDT:USDT"


def manager(root):
    return cm.CandlestickManager(exchange_name="synthetic", cache_dir=str(root))


def enable(root):
    marker = root / "ohlcv" / codec.MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    return marker


def records():
    return [
        dict(start_ts=i * 120000, end_ts=i * 120000, reason="no_trades",
             added_at=1700000000000 + i, retry_count=i % 4,
             last_retry_at=1700000000000 + i, last_contextual_retry_at=i % 2)
        for i in range(1, 1501)
    ]


@pytest.mark.asyncio
async def test_mixed_writers_empty_poll_restart_and_downgrade(tmp_path):
    legacy = manager(tmp_path)
    legacy._save_known_gaps_enhanced(SYMBOL, records())
    path = Path(legacy._index_path(SYMBOL))
    raw = path.read_bytes()
    expected = legacy._get_known_gaps_enhanced(SYMBOL)
    assert isinstance(json.loads(raw)["meta"], dict)
    marker = enable(tmp_path)
    packed = manager(tmp_path)
    assert await packed._save_empty_refresh_checkpoint(SYMBOL, 789)
    assert path.stat().st_size < len(raw) / 3
    assert json.loads(path.read_bytes())["meta"][0] == codec.FORMAT
    assert legacy.get_last_refresh_ms(SYMBOL) == 789
    assert legacy._get_known_gaps_enhanced(SYMBOL) == expected
    assert manager(tmp_path)._get_known_gaps_enhanced(SYMBOL) == expected
    report = cache_integrity_doctor._inspect_metadata_artifact(path, "candles")
    assert report["no_trade_known_gap_count"] == len(expected)
    assert candle_doctor.scan_symbol(str(path.parent), "synthetic", "1m", SYMBOL, False) == ([], 0)
    legacy._set_last_refresh_meta(SYMBOL, 790)
    assert isinstance(json.loads(path.read_bytes())["meta"], dict)
    assert packed.get_last_refresh_ms(SYMBOL) == 790
    packed._set_last_refresh_meta(SYMBOL, 791)
    marker.unlink()
    assert manager(tmp_path)._get_known_gaps_enhanced(SYMBOL) == expected
    assert codec.expand_tree(marker.parent) == 1
    assert codec.expand_tree(marker.parent) == 0
    assert json.loads(path.read_bytes())["meta"]["last_refresh_ms"] == 791
    assert manager(tmp_path)._get_known_gaps_enhanced(SYMBOL) == expected


def test_cache_key_includes_mode_and_mutations(monkeypatch):
    gaps = cm._GapMetadataList(records() + [[3, 5], {"reason": "ß", "extra": ["α"]}])
    index = {"meta": {"known_gaps": gaps, "other": 1}, "shards": {}, "untouched": 3}
    plain = cm._dump_candle_index(index)
    packed = cm._dump_candle_index(index, compress=True)
    assert codec.expand_index(json.loads(packed)) == json.loads(plain)
    with monkeypatch.context() as patch:
        patch.setattr(codec.zlib, "compress", lambda *a, **k: pytest.fail("recompressed"))
        assert cm._dump_candle_index(index, compress=True) == packed
    gaps[0]["retry_count"] += 1
    assert cm._dump_candle_index(index, compress=True) != packed
    gaps[-1]["extra"].append(42)
    assert codec.expand_index(json.loads(cm._dump_candle_index(index, compress=True))) == json.loads(
        cm._dump_candle_index(index)
    )
    small = {"meta": {"known_gaps": records()[:1]}}
    assert cm._dump_candle_index(small, compress=True) == cm._dump_candle_index(small)


@pytest.mark.parametrize("bad", [
    ["future", {}], [codec.FORMAT, {}], [codec.FORMAT, {"known_gaps": "!!"}],
    *[[codec.FORMAT, {"known_gaps": base64.b64encode(payload).decode()}] for payload in (
        zlib.compress(b"{}"), zlib.compress(b"[]")[:-1], zlib.compress(b"[]") + b"extra",
    )],
])
def test_bad_stream_cannot_erase_proof(tmp_path, bad):
    bot = manager(tmp_path)
    path = Path(bot._index_path(SYMBOL))
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"meta": bad})
    path.write_text(raw)
    with pytest.raises(codec.CandleIndexError):
        bot._ensure_symbol_index(SYMBOL)
    with pytest.raises(codec.CandleIndexError):
        codec.expand_file(path)
    issues, _ = candle_doctor.scan_symbol(str(path.parent), "synthetic", "1m", SYMBOL, True)
    assert len(issues) == 1 and not issues[0].fixable
    report = cache_integrity_doctor.build_cache_integrity_report([tmp_path])
    assert "candle_index_invalid" in json.dumps(report)
    assert path.read_text() == raw


def test_inflate_bound(monkeypatch):
    monkeypatch.setattr(codec, "_MAX_BYTES", 256)
    value = base64.b64encode(zlib.compress(b"[" + b" " * 255 + b"]")).decode()
    with pytest.raises(codec.CandleIndexError):
        codec.expand_index({"meta": [codec.FORMAT, {"known_gaps": value}]})


def test_tagged_outer_json_truncation_preserves_file(tmp_path):
    enable(tmp_path)
    bot = manager(tmp_path)
    bot._save_known_gaps_enhanced(SYMBOL, records())
    path = Path(bot._index_path(SYMBOL))
    raw = path.read_bytes()[:-10]
    path.write_bytes(raw)
    with pytest.raises(codec.CandleIndexError):
        manager(tmp_path)._ensure_symbol_index(SYMBOL)
    issues, _ = candle_doctor.scan_symbol(str(path.parent), "synthetic", "1m", SYMBOL, True)
    assert not issues[0].fixable
    assert path.read_bytes() == raw


def test_failed_expansion_leaves_original(tmp_path, monkeypatch):
    enable(tmp_path)
    bot = manager(tmp_path)
    bot._save_known_gaps_enhanced(SYMBOL, records())
    path = Path(bot._index_path(SYMBOL))
    raw = path.read_bytes()
    before = set(path.parent.iterdir())

    def fail(_):
        raise OSError("fsync failed")

    monkeypatch.setattr(codec.os, "fsync", fail)
    with pytest.raises(OSError, match="fsync failed"):
        codec.expand_file(path)
    assert set(path.parent.iterdir()) == before
    assert path.read_bytes() == raw


@pytest.mark.parametrize("damage", ["misplaced", "shards"])
def test_tagged_proof_cannot_be_ignored_or_repaired_away(tmp_path, damage):
    enable(tmp_path)
    bot = manager(tmp_path)
    bot._save_known_gaps_enhanced(SYMBOL, records())
    path = Path(bot._index_path(SYMBOL))
    index = json.loads(path.read_bytes())
    if damage == "misplaced":
        index["mdta"] = index.pop("meta")
    else:
        index["shards"] = []
    raw = json.dumps(index)
    path.write_text(raw)
    issues, _ = candle_doctor.scan_symbol(str(path.parent), "synthetic", "1m", SYMBOL, True)
    assert path.read_text() == raw
    assert len(issues) == 1 and not issues[0].fixable
    with pytest.raises(codec.CandleIndexError):
        manager(tmp_path)._ensure_symbol_index(SYMBOL)
    with pytest.raises(codec.CandleIndexError):
        codec.expand_file(path)


def test_expansion_preserves_access(tmp_path):
    enable(tmp_path)
    bot = manager(tmp_path)
    bot._save_known_gaps_enhanced(SYMBOL, records())
    path = Path(bot._index_path(SYMBOL))
    path.chmod(0o640)
    before = path.stat()
    assert codec.expand_file(path)
    after = path.stat()
    assert (after.st_uid, after.st_gid, after.st_mode) == (
        before.st_uid, before.st_gid, before.st_mode
    )


def test_downgrade_reports_damage_and_converts_other_files(tmp_path):
    marker = enable(tmp_path)
    bot = manager(tmp_path)
    bot._save_known_gaps_enhanced(SYMBOL, records())
    path = Path(bot._index_path(SYMBOL))
    damaged = path.parent.parent / "BROKEN" / "index.json"
    damaged.parent.mkdir()
    damaged.write_bytes(b"{")
    marker.unlink()
    with pytest.raises(codec.CandleIndexError, match="BROKEN"):
        codec.expand_tree(marker.parent)
    assert isinstance(json.loads(path.read_bytes())["meta"], dict)
    assert damaged.read_bytes() == b"{"


def test_downgrade_rejects_symlink_and_incomplete_tree(tmp_path):
    marker = enable(tmp_path)
    bot = manager(tmp_path)
    bot._save_known_gaps_enhanced(SYMBOL, records())
    path = Path(bot._index_path(SYMBOL))
    raw = path.read_bytes()
    marker.unlink()
    exchange = marker.parent / "synthetic"
    target = tmp_path / "external"
    exchange.rename(target)
    exchange.symlink_to(target, target_is_directory=True)
    with pytest.raises(codec.CandleIndexError, match="symlink"):
        codec.expand_tree(marker.parent)
    for partial in (target, path.parent.parent, path.parent):
        with pytest.raises(codec.CandleIndexError, match="OHLCV root"):
            codec.expand_tree(partial)
    assert path.read_bytes() == raw
    exchange.unlink()
    target.rename(exchange)
    assert codec.expand_tree(marker.parent) == 1
    assert isinstance(json.loads(path.read_bytes())["meta"], dict)
