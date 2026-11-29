import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools import capture_optimize_memory, pad_historical_daily, streamline_json


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "script",
    [
        "capture_ccxt_contracts",
        "diff_ccxt_contracts",
        "merge_paretos",
        "pareto_plot",
        "probe_ccxt_ticker_endpoints",
    ],
)
def test_direct_script_help_resolves_application_imports(script):
    result = subprocess.run(
        [sys.executable, f"src/tools/{script}.py", "--help"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_optimizer_memory_capture_explains_unsupported_platform(tmp_path, monkeypatch):
    output = tmp_path / "new-dir" / "memory.json"
    monkeypatch.setattr(sys, "argv", ["capture_optimize_memory", "--output", str(output)])
    monkeypatch.setattr(capture_optimize_memory.sys, "platform", "darwin")
    with pytest.raises(SystemExit, match="requires Linux"):
        capture_optimize_memory.main()
    assert not output.parent.exists()


def test_legacy_daily_padding_requires_apply(tmp_path):
    path = tmp_path / "2025-01-01.npy"
    np.save(path, [[1_735_689_660_000, 1, 1, 1, 1, 1]])
    original = path.read_bytes()
    pad_historical_daily.main([str(tmp_path)])
    assert path.read_bytes() == original
    pad_historical_daily.main([str(tmp_path), "--dry-run"])
    assert path.read_bytes() == original
    pad_historical_daily.main([str(tmp_path), "--apply"])
    assert np.load(path).shape[0] == 1440


def test_streamline_json_preserves_original_if_publish_fails(tmp_path, monkeypatch):
    from tools import clean_config

    target = tmp_path / "data.json"
    original = '{"a":    1}'
    target.write_text(original)

    def fail_replace(*args, **kwargs):
        raise OSError("publish failed")

    with monkeypatch.context() as patch:
        patch.setattr(clean_config.os, "replace", fail_replace)
        with pytest.raises(OSError, match="publish failed"):
            streamline_json.main([str(target)])
    assert target.read_text() == original
    assert list(tmp_path.iterdir()) == [target]
    assert streamline_json.main([str(target), "--separators", ",:"]) == 0
    assert target.read_text() == '{"a":1}'


@pytest.mark.parametrize(
    "script",
    [
        "capture_ccxt_contracts",
        "diff_ccxt_contracts",
        "fetch_balance",
        "fill_events_dash",
        "generate_mcap_list",
        "merge_paretos",
        "pareto_dash",
        "pareto_plot",
        "pareto_transform",
        "probe_ccxt_ticker_endpoints",
        "streamline_json",
        "verify_hlcvs_data",
    ],
)
def test_source_package_module_help_without_pythonpath(script):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-m", f"src.tools.{script}", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
