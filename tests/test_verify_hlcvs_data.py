import numpy as np
import pytest

from tools import verify_hlcvs_data as verifier


def _write_daily(root, timestamp, *, dtype):
    path = root / "BTC" / "2025-01-01.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.array([[timestamp, 10, 10, 10, 10, 1]], dtype=dtype))
    return path


@pytest.mark.parametrize("dtype", [np.int64, np.float64])
def test_historical_hash_preserves_one_minute_difference_and_exchange_namespace(tmp_path, dtype):
    exchanges = [tmp_path / name for name in ("ohlcvs_binanceusdm", "ohlcvs_bybit")]
    for i, exchange in enumerate(exchanges):
        _write_daily(exchange, 1_735_689_600_000 + i * 60_000, dtype=dtype)

    hashes = verifier.hash_historical(exchanges, show_progress=False)
    assert len(hashes) == 2
    assert len(set(hashes.values())) == 2
    assert hashes == verifier.hash_historical([tmp_path], show_progress=False)


@pytest.mark.parametrize("bad_key", ["../outside.npy", "/outside.npy", "C:/outside.npy"])
def test_historical_compare_rejects_unsafe_keys_even_if_only_in_one_manifest(
    tmp_path, capsys, bad_key
):
    a, b = (tmp_path / name for name in ("a.json", "b.json"))
    verifier.save_hash_manifest(a, [], {})
    verifier.save_hash_manifest(b, [], {bad_key: "bad"})
    assert verifier.main(["compare-historical-hashes", str(a), str(b)]) == 1
    assert "Unsafe historical manifest key" in capsys.readouterr().err


@pytest.mark.parametrize("link_kind", ["parent-outside", "parent-inside", "file", "root"])
def test_historical_apply_refuses_symlinks(tmp_path, link_kind):
    root = tmp_path / "history"
    root.mkdir()
    outside = tmp_path / "outside"
    a, b = (tmp_path / name for name in ("a.json", "b.json"))
    exchange = "ohlcvs_bybit"
    actual_exchange = (root if link_kind == "parent-inside" else outside) / "actual"
    actual_file = _write_daily(actual_exchange, 1_735_689_600_000, dtype=np.int64)
    key = f"{exchange}/BTC/{actual_file.name}"
    if link_kind.startswith("parent"):
        (root / exchange).symlink_to(actual_exchange, target_is_directory=True)
    elif link_kind == "file":
        target = root / key
        target.parent.mkdir(parents=True)
        target.symlink_to(actual_file)
    else:
        (outside / exchange).symlink_to(actual_exchange, target_is_directory=True)
        root.rmdir()
        root.symlink_to(outside, target_is_directory=True)
    digest = next(iter(verifier.hash_historical([actual_exchange], False).values()))
    verifier.save_hash_manifest(a, [], {key: digest})
    verifier.save_hash_manifest(b, [], {key: "different"})

    assert (
        verifier.main(
            ["compare-historical-hashes", str(a), str(b), "--local-root", str(root), "--apply"]
        )
        == 1
    )
    assert actual_file.is_file()


def test_historical_apply_requires_local_contents_to_match_first_manifest(tmp_path):
    root = tmp_path / "history"
    exchange = root / "ohlcvs_bybit"
    target = _write_daily(exchange, 1_735_689_600_000, dtype=np.int64)
    a, b = (tmp_path / name for name in ("a.json", "b.json"))
    hashes = verifier.hash_historical([root], False)
    verifier.save_hash_manifest(a, [root], hashes)
    verifier.save_hash_manifest(b, [root], {key: "different" for key in hashes})
    args = ["compare-historical-hashes", str(a), str(b), "--local-root", str(root), "--apply"]

    assert verifier.main(args) == 0
    assert not target.exists()
    target = _write_daily(exchange, 1_735_689_660_000, dtype=np.int64)
    assert verifier.main(args) == 1
    assert target.exists()


def test_clean_historical_reports_bad_shape_and_npy_named_archive(tmp_path, capsys):
    coin = tmp_path / "exchange" / "BTC"
    coin.mkdir(parents=True)
    np.save(coin / "1d.npy", [1, 2, 3])
    with (coin / "archive.npy").open("wb") as stream:
        np.savez(stream, array=np.ones((2, 6)))

    assert verifier.main(["clean-historical", str(coin.parent)]) == 0
    output = capsys.readouterr().out
    assert "unexpected historical shard shape or dtype" in output
    assert "expected an NPY array" in output
    assert len(list(coin.glob("*.npy"))) == 2
