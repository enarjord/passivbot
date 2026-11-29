from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path

import pytest

import runtime_identity as runtime_identity_module
from runtime_identity import (
    RuntimeIdentity,
    build_runtime_identity,
    config_sha256,
    write_runtime_manifest,
)
from passivbot_version import __version__


def _identity(**overrides) -> RuntimeIdentity:
    values = {
        "schema_version": 1,
        "run_id": "a" * 32,
        "started_at_ms": 1_700_000_000_000,
        "passivbot_version": "8.0.0",
        "python_git_commit": "b" * 40,
        "python_git_dirty": False,
        "config_sha256": "c" * 64,
        "rust_crate_version": "0.1.0",
        "rust_source_sha256": "d" * 64,
        "rust_artifact_sha256": "e" * 64,
    }
    values.update(overrides)
    return RuntimeIdentity(**values)


def test_config_sha256_is_canonical_and_content_sensitive():
    left = {"z": {3, 1, 2}, "nested": {"b": 2, "a": [1, 2]}}
    right = {"nested": {"a": [1, 2], "b": 2}, "z": {2, 3, 1}}
    assert config_sha256(left) == config_sha256(right)
    assert config_sha256(left) != config_sha256({**right, "extra": True})


def test_config_sha256_is_stable_across_timestamped_live_projection(monkeypatch):
    from config.project import project_config
    from config.transform_log import record_transform

    config = {
        "bot": {"long": {"risk": {"n_positions": 3}}},
        "live": {"account": {"user": "example"}},
    }
    monkeypatch.setattr("config.transform_log.time.time", lambda: 1000.0)
    record_transform(config, "load_config")
    first = project_config(config, "live")
    monkeypatch.setattr("config.transform_log.time.time", lambda: 2000.0)
    second = project_config(config, "live")

    assert first["_transform_log"] != second["_transform_log"]
    assert config_sha256(first) == config_sha256(second)
    assert config_sha256(first) == config_sha256({"bot": config["bot"], "live": config["live"]})
    second["bot"]["long"]["risk"]["n_positions"] = 4
    assert config_sha256(first) != config_sha256(second)


def test_config_sha256_ignores_only_top_level_transform_provenance():
    config = {
        "live": {"_transform_log": "user_content", "account": {"user": "example"}},
        "_raw": {"x": 1},
    }
    assert config_sha256(config) != config_sha256({**config, "_raw": {"x": 2}})
    assert config_sha256(config) != config_sha256(
        {**config, "live": {"account": {"user": "example"}}}
    )


def test_build_runtime_identity_records_loaded_binary_without_exposing_config(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        runtime_identity_module,
        "git_identity",
        lambda _root: ("f" * 40, False),
    )
    monkeypatch.setattr(
        runtime_identity_module,
        "_rust_build_info",
        lambda: {"crate_version": "0.2.0", "source_fingerprint": "1" * 64},
    )
    monkeypatch.setattr(
        runtime_identity_module,
        "collect_runtime_provenance",
        lambda: {"runtime_module_sha256": "2" * 64},
    )
    config = {"api_secret": "must-not-be-recorded", "threshold": 0.1}
    identity = build_runtime_identity(config, started_at_ms=123, repo_root=tmp_path)

    assert identity.passivbot_version == __version__
    assert identity.python_git_commit == "f" * 40
    assert identity.python_git_dirty is False
    assert identity.rust_source_sha256 == "1" * 64
    assert identity.rust_artifact_sha256 == "2" * 64
    assert "must-not-be-recorded" not in json.dumps(identity.to_dict())
    with pytest.raises(FrozenInstanceError):
        identity.run_id = "changed"


def test_runtime_manifest_is_exclusive_and_fill_attribution_is_precise(tmp_path):
    identity = _identity()
    path = write_runtime_manifest(identity, root=tmp_path)
    assert json.loads(path.read_text()) == identity.to_dict()
    assert identity.fill_provenance()["attribution"] == "first_ingested_by_runtime"
    with pytest.raises(FileExistsError):
        write_runtime_manifest(identity, root=tmp_path)


def test_runtime_identity_collection_failure_degrades_to_unknown(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime_identity_module, "git_identity", lambda _root: (None, None))
    monkeypatch.setattr(runtime_identity_module, "_rust_build_info", lambda: {})
    monkeypatch.setattr(
        runtime_identity_module,
        "collect_runtime_provenance",
        lambda: (_ for _ in ()).throw(OSError("unreadable artifact")),
    )
    monkeypatch.setattr(
        runtime_identity_module,
        "config_sha256",
        lambda _config: (_ for _ in ()).throw(TypeError("unhashable config")),
    )

    identity = build_runtime_identity({}, started_at_ms=123, repo_root=tmp_path)

    assert identity.python_git_commit == "unknown"
    assert identity.python_git_dirty is None
    assert identity.config_sha256 == "unknown"
    assert identity.rust_source_sha256 == "unknown"
    assert identity.rust_artifact_sha256 == "unknown"



def test_runtime_identity_uses_wheel_git_stamp_when_checkout_is_absent(tmp_path, monkeypatch):
    stamp = tmp_path / runtime_identity_module.WHEEL_GIT_IDENTITY
    stamp.parent.mkdir()
    stamp.write_text(json.dumps({"commit": "a" * 40, "dirty": True}))
    monkeypatch.setattr(runtime_identity_module, "__file__", str(tmp_path / "runtime_identity.py"))

    identity = build_runtime_identity({}, started_at_ms=123, repo_root=tmp_path)
    assert (identity.python_git_commit, identity.python_git_dirty) == ("a" * 40, True)


@pytest.mark.skipif(
    os.getenv("PASSIVBOT_VERIFY_RUST_SOURCE") != "1",
    reason="requires a native extension built from the current Rust sources",
)
def test_direct_rust_build_fingerprint_matches_python():
    from rust_utils import source_fingerprint

    rust_root = Path(__file__).resolve().parents[1] / "passivbot-rust"
    assert runtime_identity_module._rust_build_info()["source_fingerprint"] == source_fingerprint(
        rust_root
    )
