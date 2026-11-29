import json

import numpy as np
import pytest

from tools import candle_doctor


def _shard_path(tmp_path):
    path = tmp_path / "ohlcv" / "bybit" / "1m" / "BTC" / "2025-01-01.npy"
    path.parent.mkdir(parents=True)
    return path


def test_repair_builds_index_metadata_from_final_array(tmp_path, capsys, monkeypatch):
    path = _shard_path(tmp_path)
    monkeypatch.chdir(tmp_path)
    day = 1_735_689_600_000
    arr = np.array(
        [
            [day + 500, 10, 10, 10, 10, 1],
            [day + 1_000, 20, 20, 20, 20, 1],
            [day + 60_500, 30, 30, 30, 30, 1],
        ]
    )
    np.save(path, arr)
    index = path.with_name("index.json")
    index.write_text(
        json.dumps(
            {
                "shards": {
                    path.stem: {
                        "path": str(path),
                        "count": 3,
                        "min_ts": day + 500,
                        "max_ts": 0,
                        "crc32": 0,
                    }
                },
                "meta": {"last_final_ts": day + 60_500, "inception_ts": day - 60_000},
            }
        )
    )

    args = ["--cache-dir", ".", "--json"]
    assert candle_doctor.main(args) == 1
    capsys.readouterr()
    assert candle_doctor.main([*args, "--fix"]) == 0
    assert all(issue["fixed"] for issue in json.loads(capsys.readouterr().out)["issues"])
    repaired = np.load(path)
    assert repaired.dtype == candle_doctor.CANDLE_DTYPE
    assert repaired["ts"].tolist() == [day, day + 60_000]
    assert repaired["c"].tolist() == [20, 30]
    repaired_index = json.loads(index.read_text())
    assert repaired_index["shards"][path.stem] == {
        "path": str(path),
        "min_ts": day,
        "max_ts": day + 60_000,
        "count": 2,
        "crc32": candle_doctor._compute_crc(repaired),
    }
    assert repaired_index["meta"] == {
        "last_final_ts": day + 60_000,
        "inception_ts": day - 60_000,
    }
    assert candle_doctor.main(args) == 0
    assert json.loads(capsys.readouterr().out)["issues"] == []


@pytest.mark.parametrize("stored_path_kind", ["same", "alias", "missing", "different", "alias_missing", "alias_shard_symlink"])
def test_scan_shard_index_path_from_relative_cache_dir(
    tmp_path, capsys, monkeypatch, stored_path_kind
):
    monkeypatch.chdir(tmp_path)
    path = _shard_path(tmp_path / "cache")
    arr = np.array([(1_735_689_600_000, 10, 10, 10, 10, 1)], dtype=candle_doctor.CANDLE_DTYPE)
    np.save(path, arr)
    stored_path = path if stored_path_kind in {"same", "alias"} else tmp_path / "other.npy"
    if stored_path_kind == "different":
        np.save(stored_path, arr)
    index_path = path.with_name("index.json")
    entry = {
        "path": str(stored_path),
        "min_ts": int(arr["ts"][0]),
        "max_ts": int(arr["ts"][0]),
        "count": 1,
        "crc32": candle_doctor._compute_crc(arr),
    }
    index_path.write_text(json.dumps({"shards": {path.stem: entry}}))

    cache_dir = "cache"
    if stored_path_kind == "alias_shard_symlink":
        external_shard = tmp_path / "external.npy"
        path.rename(external_shard)
        path.symlink_to(external_shard)
    if stored_path_kind.startswith("alias"):
        (tmp_path / "alias").symlink_to(cache_dir, target_is_directory=True)
        cache_dir = "alias"
    args = ["--cache-dir", cache_dir, "--json"]
    expected_checks = [] if stored_path_kind in {"same", "alias"} else ["index_inconsistency"]
    assert candle_doctor.main(args) == int(bool(expected_checks))
    assert [issue["check"] for issue in json.loads(capsys.readouterr().out)["issues"]] == (
        expected_checks
    )
    assert candle_doctor.main([*args, "--fix"]) == 0
    issues = json.loads(capsys.readouterr().out)["issues"]
    assert [issue["check"] for issue in issues] == expected_checks
    assert all(issue["fixed"] for issue in issues)
    assert json.loads(index_path.read_text())["shards"][path.stem]["path"] == str(path)


@pytest.mark.parametrize("kind", ["numeric_1d", "strings_2d", "structured_2d", "npz"])
def test_bad_shards_are_reported_and_return_nonzero(tmp_path, capsys, kind):
    path = _shard_path(tmp_path)
    if kind == "npz":
        with path.open("wb") as stream:
            np.savez(stream, array=np.zeros((3, 6)))
    else:
        arrays = {
            "numeric_1d": np.zeros(3),
            "strings_2d": np.full((3, 6), "bad"),
            "structured_2d": np.zeros((3, 6), dtype=candle_doctor.CANDLE_DTYPE),
        }
        np.save(path, arrays[kind])

    assert candle_doctor.main(["--cache-dir", str(tmp_path), "--json"]) == 1
    [issue] = json.loads(capsys.readouterr().out)["issues"]
    assert issue["check"] == ("corrupted_file" if kind == "npz" else "wrong_format")
    assert issue["severity"] == "error"
    assert path.is_file()


@pytest.mark.parametrize("tail_date_mismatch", [False, True])
def test_realign_tail_updates_final_ts_with_invalid_shards(tmp_path, tail_date_mismatch):
    path = _shard_path(tmp_path)
    day = 1_735_689_600_000
    old_final = day + 60_500
    if tail_date_mismatch:
        path = path.with_name("2025-01-02.npy")
    else:
        np.save(path.with_name("2025-01-03.npy"), np.zeros(3))
    np.save(path, np.array([(old_final, 10, 10, 10, 10, 1)], dtype=candle_doctor.CANDLE_DTYPE))

    # This readable sibling has a higher maximum outside its named day.
    other = np.array([(day + 120_000, 10, 10, 10, 10, 1)], dtype=candle_doctor.CANDLE_DTYPE)
    np.save(path.with_name("2025-01-04.npy"), other)
    index = path.with_name("index.json")
    index.write_text(json.dumps({"meta": {"last_final_ts": old_final, "inception_ts": day}}))

    assert candle_doctor.main(["--cache-dir", str(tmp_path), "--fix", "--json"]) == 1
    assert np.load(path)["ts"].tolist() == [day + 60_000]
    assert json.loads(index.read_text())["meta"] == {
        "last_final_ts": day + 60_000,
        "inception_ts": day,
    }


@pytest.mark.parametrize("keep_older_shard", [True, False], ids=["older-shard", "empty-cache"])
def test_fix_recomputes_final_ts_after_deleting_realigned_tail(tmp_path, keep_older_shard):
    tail = _shard_path(tmp_path)
    older = tail.with_name("2024-12-31.npy")
    day = 1_735_689_600_000
    old_final = day + 60_500
    older_max = day - 60_000
    np.save(tail, np.array([(old_final, 10, 10, 10, np.nan, 1)], dtype=candle_doctor.CANDLE_DTYPE))
    shards = {tail.stem: {"path": str(tail), "max_ts": old_final}}
    if keep_older_shard:
        candles = np.array([(older_max, 10, 10, 10, 10, 1)], dtype=candle_doctor.CANDLE_DTYPE)
        np.save(older, candles)
        shards[older.stem] = candle_doctor._shard_metadata(str(older), candles)
    index = tail.with_name("index.json")
    index.write_text(json.dumps({"shards": shards, "meta": {"last_final_ts": old_final}}))

    assert candle_doctor.main(["--cache-dir", str(tmp_path), "--fix", "--json"]) == 0

    repaired = json.loads(index.read_text())
    assert not tail.exists()
    assert tail.stem not in repaired["shards"]
    assert older.exists() == keep_older_shard
    assert repaired["meta"]["last_final_ts"] == (older_max if keep_older_shard else 0)
