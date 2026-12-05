import gzip
import io
import json

import numpy as np
import pytest

from hlcvs_manifest import (
    HlcvsManifestError,
    _NpyDataHashingWriter,
    build_hlcvs_manifest,
    hash_logical_array,
    save_numpy_artifact_with_hash,
    verify_hlcvs_manifest,
    write_hlcvs_manifest,
)


def _minimal_config():
    return {
        "backtest": {
            "end_date": "2025-01-02",
            "exchanges": ["binance", "bybit"],
            "gap_tolerance_ohlcvs_minutes": 120,
            "ohlcv_source_dir": None,
            "start_date": "2025-01-01",
        },
        "bot": {
            "long": {
                "enabled": True,
                "n_positions": 1,
                "total_wallet_exposure_limit_ratio": 1.0,
                "universe": {"approved_coins": ["BTC", "ETH"]},
            },
            "short": {
                "enabled": True,
                "n_positions": 1,
                "total_wallet_exposure_limit_ratio": 1.0,
                "universe": {"approved_coins": ["BTC"]},
            },
        },
        "live": {},
    }


def _write_cache_files(cache_dir, *, hlcvs, timestamps, btc_usd_prices, coins, mss):
    cache_dir.mkdir(parents=True)
    np.save(cache_dir / "hlcvs.npy", hlcvs)
    np.save(cache_dir / "timestamps.npy", timestamps)
    np.save(cache_dir / "btc_usd_prices.npy", btc_usd_prices)
    (cache_dir / "coins.json").write_text(json.dumps(coins))
    (cache_dir / "market_specific_settings.json").write_text(json.dumps(mss))


def test_build_hlcvs_manifest_hashes_logical_arrays_and_side_membership(tmp_path):
    cache_dir = tmp_path / "hlcvs"
    coins = ["BTC", "ETH"]
    hlcvs = np.arange(24, dtype=np.float64).reshape(3, 2, 4)
    timestamps = np.array([1735689600000, 1735689660000, 1735689720000], dtype=np.int64)
    btc_usd_prices = np.array([100.0, 101.0, 102.0], dtype=np.float64)
    mss = {
        "BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2},
        "ETH": {"exchange": "bybit", "first_valid_index": 0, "last_valid_index": 2},
        "__meta__": {
            "btc_source_exchange": "binanceusdm",
            "preparation_algorithm_version": 2,
            "source_selection": {
                "BTC": {
                    "selected_exchange": "binance",
                    "selection_reason": "configured_priority_among_full_range_candidates",
                }
            },
            "volume_normalization": {
                "enabled": True,
                "reference_exchange": "binance",
                "scale_factors_to_reference": {"binance": 1.0, "bybit": 1.23456789},
            },
        },
    }
    _write_cache_files(
        cache_dir,
        hlcvs=hlcvs,
        timestamps=timestamps,
        btc_usd_prices=btc_usd_prices,
        coins=coins,
        mss=mss,
    )

    manifest = build_hlcvs_manifest(
        config=_minimal_config(),
        exchange="combined",
        cache_hash="abc123",
        coins=coins,
        hlcvs=hlcvs,
        mss=mss,
        btc_usd_prices=btc_usd_prices,
        timestamps=timestamps,
        warmup_minutes=0,
        compressed=False,
    )
    write_hlcvs_manifest(cache_dir, manifest)

    assert manifest["files"]["hlcvs"]["sha256"] == hash_logical_array(hlcvs)
    assert manifest["btc_benchmark"]["sha256"] == hash_logical_array(btc_usd_prices)
    assert manifest["effective"]["side_membership"] == {
        "long": ["BTC", "ETH"],
        "short": ["BTC"],
    }
    assert manifest["effective"]["build_side_membership"] == {
        "long": ["BTC", "ETH"],
        "short": ["BTC"],
    }
    assert manifest["sources"]["BTC"]["selection_reason"] == (
        "configured_priority_among_full_range_candidates"
    )
    assert manifest["preparation"]["volume_normalization"][
        "scale_factors_to_reference"
    ]["bybit"] == 1.23456789
    assert manifest["requested"]["hlcv_preparation_algorithm_version"] == 2
    assert verify_hlcvs_manifest(cache_dir)["config_hash"] == "abc123"

    changed_btc = btc_usd_prices.copy()
    changed_btc[0] += 1.0
    changed_manifest = build_hlcvs_manifest(
        config=_minimal_config(),
        exchange="combined",
        cache_hash="abc123",
        coins=coins,
        hlcvs=hlcvs,
        mss=mss,
        btc_usd_prices=changed_btc,
        timestamps=timestamps,
        warmup_minutes=0,
        compressed=False,
    )
    assert changed_manifest["btc_benchmark"]["sha256"] != manifest["btc_benchmark"]["sha256"]


def test_build_hlcvs_manifest_requires_timestamps():
    coins = ["BTC"]
    hlcvs = np.ones((2, 1, 4), dtype=np.float64)
    btc_usd_prices = np.array([100.0, 101.0], dtype=np.float64)
    mss = {"BTC": {"exchange": "binance"}, "__meta__": {"btc_source_exchange": "binanceusdm"}}

    with pytest.raises(HlcvsManifestError, match="require timestamps"):
        build_hlcvs_manifest(
            config=_minimal_config(),
            exchange="binance",
            cache_hash="abc123",
            coins=coins,
            hlcvs=hlcvs,
            mss=mss,
            btc_usd_prices=btc_usd_prices,
            timestamps=None,
            warmup_minutes=0,
            compressed=False,
        )


def test_verify_hlcvs_manifest_rejects_modified_file(tmp_path):
    cache_dir = tmp_path / "hlcvs"
    coins = ["BTC"]
    hlcvs = np.ones((2, 1, 4), dtype=np.float64)
    timestamps = np.array([1735689600000, 1735689660000], dtype=np.int64)
    btc_usd_prices = np.array([100.0, 101.0], dtype=np.float64)
    mss = {"BTC": {"exchange": "binance"}, "__meta__": {"btc_source_exchange": "binanceusdm"}}
    _write_cache_files(
        cache_dir,
        hlcvs=hlcvs,
        timestamps=timestamps,
        btc_usd_prices=btc_usd_prices,
        coins=coins,
        mss=mss,
    )
    manifest = build_hlcvs_manifest(
        config=_minimal_config(),
        exchange="binance",
        cache_hash="abc123",
        coins=coins,
        hlcvs=hlcvs,
        mss=mss,
        btc_usd_prices=btc_usd_prices,
        timestamps=timestamps,
        warmup_minutes=0,
        compressed=False,
    )
    write_hlcvs_manifest(cache_dir, manifest)
    tampered = hlcvs.copy()
    tampered[0, 0, 0] = 999.0
    np.save(cache_dir / "hlcvs.npy", tampered)

    with pytest.raises(HlcvsManifestError, match="hash mismatch"):
        verify_hlcvs_manifest(cache_dir)


def test_verify_hlcvs_manifest_rejects_missing_required_file_entry(tmp_path):
    cache_dir = tmp_path / "hlcvs"
    coins = ["BTC"]
    hlcvs = np.ones((2, 1, 4), dtype=np.float64)
    timestamps = np.array([1735689600000, 1735689660000], dtype=np.int64)
    btc_usd_prices = np.array([100.0, 101.0], dtype=np.float64)
    mss = {"BTC": {"exchange": "binance"}, "__meta__": {"btc_source_exchange": "binanceusdm"}}
    _write_cache_files(
        cache_dir,
        hlcvs=hlcvs,
        timestamps=timestamps,
        btc_usd_prices=btc_usd_prices,
        coins=coins,
        mss=mss,
    )
    manifest = build_hlcvs_manifest(
        config=_minimal_config(),
        exchange="binance",
        cache_hash="abc123",
        coins=coins,
        hlcvs=hlcvs,
        mss=mss,
        btc_usd_prices=btc_usd_prices,
        timestamps=timestamps,
        warmup_minutes=0,
        compressed=False,
    )
    del manifest["files"]["hlcvs"]
    write_hlcvs_manifest(cache_dir, manifest)

    with pytest.raises(HlcvsManifestError, match="missing required file entries"):
        verify_hlcvs_manifest(cache_dir)


def test_hash_logical_array_matches_tobytes_reference():
    """Digest format is a compatibility contract with existing on-disk manifests:
    it must equal the original tobytes(order="C")-based formula exactly."""
    import hashlib

    def reference_hash(array):
        arr = np.ascontiguousarray(np.asarray(array))
        hasher = hashlib.sha256()
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(json.dumps(list(arr.shape), separators=(",", ":")).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(arr.tobytes(order="C"))
        return hasher.hexdigest()

    arrays = [
        np.arange(24, dtype=np.float64).reshape(2, 3, 4),
        np.arange(6, dtype=np.float32).reshape(3, 2),
        np.array([1735689600000, 1735689660000], dtype=np.int64),
        np.arange(24, dtype=np.float64).reshape(2, 3, 4)[:, :2, :],  # non-contiguous
        np.asfortranarray(np.arange(6, dtype=np.float64).reshape(2, 3)),  # F-order
    ]
    for arr in arrays:
        assert hash_logical_array(arr) == reference_hash(arr)


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize(
    "array",
    [
        np.arange(24, dtype=np.float64).reshape(2, 3, 4),
        np.arange(24, dtype=np.float64).reshape(2, 3, 4)[:, :2, :],
        np.asfortranarray(np.arange(6, dtype=np.float64).reshape(2, 3)),
        np.array([1735689600000, 1735689660000], dtype=np.int64),
        np.empty((0, 2, 4), dtype=np.float64),
    ],
)
def test_save_numpy_artifact_with_hash_matches_logical_hash(tmp_path, compressed, array):
    path = tmp_path / ("array.npy.gz" if compressed else "array.npy")
    opener = gzip.open if compressed else open
    with opener(path, "wb") as f:
        digest = save_numpy_artifact_with_hash(f, array)

    with opener(path, "rb") as f:
        loaded = np.load(f)

    np.testing.assert_array_equal(loaded, array)
    assert digest == hash_logical_array(array)


def test_npy_data_hashing_writer_handles_fragmented_header():
    array = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    encoded = io.BytesIO()
    np.save(encoded, array, allow_pickle=False)

    destination = io.BytesIO()
    writer = _NpyDataHashingWriter(destination, array)
    payload = encoded.getvalue()
    for offset in range(0, len(payload), 3):
        writer.write(payload[offset : offset + 3])

    assert destination.getvalue() == payload
    assert writer.hexdigest() == hash_logical_array(array)


def test_build_hlcvs_manifest_uses_precomputed_array_hashes(monkeypatch):
    coins = ["BTC"]
    hlcvs = np.ones((2, 1, 4), dtype=np.float64)
    timestamps = np.array([1735689600000, 1735689660000], dtype=np.int64)
    btc_usd_prices = np.array([100.0, 101.0], dtype=np.float64)
    mss = {"BTC": {"exchange": "binance"}, "__meta__": {}}
    expected = {
        "hlcvs": hash_logical_array(hlcvs),
        "timestamps": hash_logical_array(timestamps),
        "btc_usd_prices": hash_logical_array(btc_usd_prices),
    }

    def fail_if_rehashed(_array):
        raise AssertionError("precomputed array hash must avoid a second array pass")

    monkeypatch.setattr("hlcvs_manifest.hash_logical_array", fail_if_rehashed)
    manifest = build_hlcvs_manifest(
        config=_minimal_config(),
        exchange="binance",
        cache_hash="abc123",
        coins=coins,
        hlcvs=hlcvs,
        mss=mss,
        btc_usd_prices=btc_usd_prices,
        timestamps=timestamps,
        warmup_minutes=0,
        compressed=False,
        precomputed_array_hashes=expected,
    )

    assert manifest["files"]["hlcvs"]["sha256"] == expected["hlcvs"]
    assert manifest["files"]["timestamps"]["sha256"] == expected["timestamps"]
    assert manifest["files"]["btc_usd_prices"]["sha256"] == expected["btc_usd_prices"]


def test_verify_hlcvs_manifest_returns_verified_arrays(tmp_path):
    cache_dir = tmp_path / "hlcvs"
    coins = ["BTC"]
    hlcvs = np.arange(8, dtype=np.float64).reshape(2, 1, 4)
    timestamps = np.array([1735689600000, 1735689660000], dtype=np.int64)
    btc_usd_prices = np.array([100.0, 101.0], dtype=np.float64)
    mss = {"BTC": {"exchange": "binance"}, "__meta__": {"btc_source_exchange": "binanceusdm"}}
    _write_cache_files(
        cache_dir,
        hlcvs=hlcvs,
        timestamps=timestamps,
        btc_usd_prices=btc_usd_prices,
        coins=coins,
        mss=mss,
    )
    manifest = build_hlcvs_manifest(
        config=_minimal_config(),
        exchange="binance",
        cache_hash="abc123",
        coins=coins,
        hlcvs=hlcvs,
        mss=mss,
        btc_usd_prices=btc_usd_prices,
        timestamps=timestamps,
        warmup_minutes=0,
        compressed=False,
    )
    write_hlcvs_manifest(cache_dir, manifest)

    out_arrays = {}
    verify_hlcvs_manifest(cache_dir, out_arrays=out_arrays)

    assert set(out_arrays) == {"hlcvs", "btc_usd_prices", "timestamps"}
    np.testing.assert_array_equal(out_arrays["hlcvs"], hlcvs)
    np.testing.assert_array_equal(out_arrays["timestamps"], timestamps)
    np.testing.assert_array_equal(out_arrays["btc_usd_prices"], btc_usd_prices)


def _prepared_verification_fixture(path, *, compressed, duplicate=False):
    coins = ["BTC"]
    hlcvs = np.ones((2, 1, 4), dtype=np.float64)
    timestamps = np.array([1_735_689_600_000, 1_735_689_660_000], dtype=np.int64)
    if duplicate:
        timestamps[1] = timestamps[0]
    prices = np.array([100.0, 101.0])
    mss = {"BTC": {"exchange": "binance"}}
    _write_cache_files(
        path, hlcvs=hlcvs, timestamps=timestamps, btc_usd_prices=prices, coins=coins, mss=mss
    )
    if compressed:
        for source in path.glob("*.npy"):
            source.with_suffix(".npy.gz").write_bytes(gzip.compress(source.read_bytes()))
            source.unlink()
    manifest = build_hlcvs_manifest(
        config=_minimal_config(),
        exchange="binance",
        cache_hash="fixture",
        coins=coins,
        hlcvs=hlcvs,
        mss=mss,
        btc_usd_prices=prices,
        timestamps=timestamps,
        warmup_minutes=0,
        compressed=compressed,
    )
    write_hlcvs_manifest(path, manifest)
    return manifest


@pytest.mark.parametrize("fast", [False, True])
def test_verifier_reads_both_encodings_and_reports_every_result(tmp_path, capsys, fast):
    from tools.verify_hlcvs_data import main

    plain = tmp_path / "plain"
    manifest = _prepared_verification_fixture(plain, compressed=False)
    zipped = tmp_path / "zipped"
    _prepared_verification_fixture(zipped, compressed=True)
    duplicate = tmp_path / "duplicate"
    _prepared_verification_fixture(duplicate, compressed=True, duplicate=True)
    corrupt = tmp_path / "corrupt"
    _prepared_verification_fixture(corrupt, compressed=False)
    (corrupt / "timestamps.npy").unlink()
    (tmp_path / "skipped").mkdir()

    args = ["summarize", str(tmp_path), "--json"]
    assert main([*args, *(["--fast"] if fast else [])]) == 1
    rows = {entry["path"]: entry for entry in json.loads(capsys.readouterr().out)}
    for path in (plain, zipped):
        row = rows[str(path)]
        assert row["status"] == "verified"
        assert row["timestamp_monotonic"] is True
        assert row["hlcvs_hash"] == manifest["files"]["hlcvs"]["sha256"]
    assert rows[str(duplicate)]["status"] == "invalid"
    assert "strictly increasing" in rows[str(duplicate)]["error"]
    assert rows[str(corrupt)]["status"] == "invalid"
    assert rows[str(tmp_path / "skipped")]["status"] == "skipped"
    assert main(["compare", str(plain), str(zipped)]) == 0
    assert "identical" in capsys.readouterr().out


def test_verifier_checks_metadata_hashes_in_fast_mode(tmp_path, capsys):
    from tools.verify_hlcvs_data import main

    dataset = tmp_path / "prepared"
    _prepared_verification_fixture(dataset, compressed=False)
    (dataset / "coins.json").write_text('["ETH"]')
    assert main(["summarize", str(dataset), "--json", "--fast"]) == 1
    assert "hash mismatch for coins" in json.loads(capsys.readouterr().out)[0]["error"]
