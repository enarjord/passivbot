import json

import numpy as np
import pytest

from tools import candle_doctor


def _shard_path(tmp_path):
    path = tmp_path / "ohlcv" / "bybit" / "1m" / "BTC" / "2025-01-01.npy"
    path.parent.mkdir(parents=True)
    return path


def test_repair_builds_index_metadata_from_final_array(tmp_path, capsys):
    path = _shard_path(tmp_path)
    day = 1_735_689_600_000
    arr = np.array(
        [
            [day + 500, 10, 10, 10, 10, 1],
            [day + 1_000, 20, 20, 20, 20, 1],
            [day + 60_000, 30, 30, 30, 30, 1],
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
                }
            }
        )
    )

    args = ["--cache-dir", str(tmp_path), "--json"]
    assert candle_doctor.main(args) == 1
    capsys.readouterr()
    assert candle_doctor.main([*args, "--fix"]) == 0
    assert all(issue["fixed"] for issue in json.loads(capsys.readouterr().out)["issues"])
    repaired = np.load(path)
    assert repaired.dtype == candle_doctor.CANDLE_DTYPE
    assert repaired["ts"].tolist() == [day, day + 60_000]
    assert repaired["c"].tolist() == [20, 30]
    assert json.loads(index.read_text())["shards"][path.stem] == {
        "path": str(path),
        "min_ts": day,
        "max_ts": day + 60_000,
        "count": 2,
        "crc32": candle_doctor._compute_crc(repaired),
    }
    assert candle_doctor.main(args) == 0
    assert json.loads(capsys.readouterr().out)["issues"] == []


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
