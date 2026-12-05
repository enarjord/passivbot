import os
import sys
import json
from pathlib import Path
import asyncio

import pytest

from passivbot_cli import main as cli_main
from cli_utils import expand_help_all_argv, help_requested
import ohlcv_download
from passivbot_version import __version__


def test_root_help_lists_primary_commands(capsys):
    assert cli_main.main(["-h"]) == 0

    out = capsys.readouterr().out
    assert "live" in out
    assert "backtest" in out
    assert "optimize" in out
    assert "download" in out
    assert "tool" in out
    assert 'python3 -m pip install -e ".[full]"' in out


@pytest.mark.parametrize("flag", ["-V", "--version"])
def test_root_version_flags_print_package_version(flag, capsys):
    assert cli_main.main([flag]) == 0

    captured = capsys.readouterr()
    assert captured.out == f"passivbot {__version__}\n"
    assert captured.err == ""


def test_dispatch_core_command_forwards_module_and_prog(monkeypatch):
    captured = {}
    original_argv = sys.argv[:]

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["optimize", "--suite", "y"]) == 0

    assert captured["module_name"] == "optimize"
    assert captured["argv"] == ["passivbot optimize", "--suite", "y"]
    assert captured["prog_env"] == "passivbot optimize"
    assert sys.argv == original_argv
    assert os.environ.get("PASSIVBOT_CLI_PROG") is None


def test_download_dispatch_forwards_new_module_and_prog(monkeypatch):
    captured = {}
    original_argv = sys.argv[:]

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["download", "configs/examples/default_trailing_martingale_long.json"]) == 0

    assert captured["module_name"] == "ohlcv_download"
    assert captured["argv"] == [
        "passivbot download",
        "configs/examples/default_trailing_martingale_long.json",
    ]
    assert captured["prog_env"] == "passivbot download"
    assert sys.argv == original_argv
    assert os.environ.get("PASSIVBOT_CLI_PROG") is None


def test_download_help_is_scoped_to_download_flags(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["passivbot download", "-h"],
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(ohlcv_download.main())

    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--symbols" in out
    assert "--exchanges" in out
    assert "--start-date" in out
    assert "--end-date" in out
    assert "--user" not in out
    assert "--iters" not in out
    assert "--monitor.enabled" not in out


def test_help_subcommand_forwards_to_command_help(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: ["pymoo"])

    assert cli_main.main(["help", "backtest"]) == 0

    assert captured["module_name"] == "backtest"
    assert captured["argv"] == ["passivbot backtest", "-h"]


def test_help_all_request_skips_full_install_gate(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: ["aiohttp"])

    assert cli_main.main(["backtest", "--help-all"]) == 0

    assert captured["module_name"] == "backtest"
    assert captured["argv"] == ["passivbot backtest", "--help-all"]


def test_tool_help_lists_supported_tools(capsys):
    assert cli_main.main(["tool", "-h"]) == 0

    out = capsys.readouterr().out
    assert "crash-finder" in out
    assert "hyperliquid-abstraction-probe" not in out
    assert "hyperliquid-balance-probe" not in out
    assert "hyperliquid-order-margin-probe" not in out
    assert "hyperliquid-position-probe" not in out
    assert "inspect-ohlcvs" in out
    assert "live-event-query" in out
    assert "log-secret-inventory" in out
    assert "runtime-attribution" in out
    assert "merge-paretos" in out
    assert "monitor-dev" in out
    assert "monitor-relay" in out
    assert "monitor-web" in out
    assert "monitor-tui" in out
    assert "pareto" in out
    assert "pareto-dash" in out
    assert "pareto-explorer" not in out
    assert "pareto-analysis" not in out
    assert "ticker-probe" not in out
    assert "ticker-endpoint-probe" not in out
    assert "streamline-json" in out
    assert "trailing-inspect" in out
    assert "compare-backtests" in out
    assert "compose-coin-overrides" in out
    assert "verify-hlcvs-data" in out
    assert "requires full install" in out


@pytest.mark.parametrize("alias", ["pareto-explorer", "pareto-analysis"])
def test_duplicate_pareto_tool_routes_are_removed(alias, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main.main(["tool", alias, "--help"])
    assert exc.value.code == 2
    assert "unknown tool" in capsys.readouterr().err


def test_trailing_inspect_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)

    assert cli_main.main(["tool", "trailing-inspect", "--position-price", "20"]) == 0

    assert captured["module_name"] == "tools.trailing_inspect"
    assert captured["argv"] == [
        "passivbot tool trailing-inspect",
        "--position-price",
        "20",
    ]


def test_console_main_reexecs_into_active_virtualenv(monkeypatch, tmp_path):
    venv_prefix = tmp_path / "venv"
    python_path = venv_prefix / "bin" / "python"
    script_path = venv_prefix / "bin" / "passivbot"
    script_path.parent.mkdir(parents=True)
    python_path.write_text("", encoding="utf-8")
    script_path.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setenv("VIRTUAL_ENV", str(venv_prefix))
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv(cli_main.ENV_REEXEC_GUARD_ENV, raising=False)
    monkeypatch.delenv(cli_main.ENV_MISMATCH_IGNORE_ENV, raising=False)
    monkeypatch.setattr(cli_main.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(cli_main.sys, "argv", ["passivbot", "backtest", "cfg.json"])

    captured = {}

    def fake_execv(path, argv):
        captured["path"] = path
        captured["argv"] = argv
        raise SystemExit(0)

    monkeypatch.setattr(cli_main.os, "execv", fake_execv)

    with pytest.raises(SystemExit) as exc:
        cli_main.console_main()

    assert exc.value.code == 0
    assert captured["path"] == str(python_path.resolve())
    assert captured["argv"] == [str(python_path.resolve()), str(script_path.resolve()), "backtest", "cfg.json"]
    assert os.environ.get(cli_main.ENV_REEXEC_GUARD_ENV) == "1"


def test_console_main_fails_loudly_when_active_env_has_no_passivbot(monkeypatch, tmp_path):
    venv_prefix = tmp_path / "venv"
    (venv_prefix / "bin").mkdir(parents=True)

    monkeypatch.setenv("VIRTUAL_ENV", str(venv_prefix))
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv(cli_main.ENV_REEXEC_GUARD_ENV, raising=False)
    monkeypatch.delenv(cli_main.ENV_MISMATCH_IGNORE_ENV, raising=False)
    monkeypatch.setattr(cli_main.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(cli_main.sys, "argv", ["passivbot", "backtest", "cfg.json"])

    with pytest.raises(SystemExit) as exc:
        cli_main.console_main()

    message = str(exc.value)
    assert "active environment mismatch" in message
    assert str(venv_prefix.resolve()) in message
    assert "/usr/bin/python3" in message
    assert f"{venv_prefix / 'bin' / 'passivbot'}" in message
    assert f"{venv_prefix / 'bin' / 'python'} -m pip install -e \".[full]\"" in message


def test_console_main_accepts_symlinked_virtualenv_python(monkeypatch, tmp_path):
    venv_prefix = tmp_path / "venv"
    (venv_prefix / "bin").mkdir(parents=True)

    monkeypatch.setenv("VIRTUAL_ENV", str(venv_prefix))
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv(cli_main.ENV_REEXEC_GUARD_ENV, raising=False)
    monkeypatch.delenv(cli_main.ENV_MISMATCH_IGNORE_ENV, raising=False)
    monkeypatch.setattr(cli_main.sys, "executable", str(venv_prefix / "bin" / "python"))
    monkeypatch.setattr(cli_main.sys, "argv", ["passivbot", "-h"])
    monkeypatch.setattr(cli_main, "main", lambda argv=None: 0)

    with pytest.raises(SystemExit) as exc:
        cli_main.console_main()

    assert exc.value.code == 0


def test_console_main_accepts_venv_with_base_interpreter_realpath(monkeypatch, tmp_path):
    venv_prefix = tmp_path / "venv"
    python_path = venv_prefix / "bin" / "python"
    script_path = venv_prefix / "bin" / "passivbot"
    script_path.parent.mkdir(parents=True)
    python_path.write_text("", encoding="utf-8")
    script_path.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setenv("VIRTUAL_ENV", str(venv_prefix))
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv(cli_main.ENV_REEXEC_GUARD_ENV, raising=False)
    monkeypatch.delenv(cli_main.ENV_MISMATCH_IGNORE_ENV, raising=False)
    monkeypatch.setattr(cli_main.sys, "executable", "/usr/bin/python3")
    monkeypatch.setattr(cli_main.sys, "prefix", str(venv_prefix))
    monkeypatch.setattr(cli_main.sys, "exec_prefix", str(venv_prefix))
    monkeypatch.setattr(cli_main.sys, "argv", [str(script_path), "-h"])
    monkeypatch.setattr(cli_main, "main", lambda argv=None: 0)

    with pytest.raises(SystemExit) as exc:
        cli_main.console_main()

    assert exc.value.code == 0


def test_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "pareto-dash", "--data-root", "optimize_results"]) == 0

    assert captured["module_name"] == "tools.pareto_dash"
    assert captured["argv"] == [
        "passivbot tool pareto-dash",
        "--data-root",
        "optimize_results",
    ]
    assert captured["prog_env"] == "passivbot tool pareto-dash"


def test_live_event_query_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "live-event-query", "monitor", "--cycle-id", "cy_1"]) == 0

    assert captured["module_name"] == "tools.live_event_query"
    assert captured["argv"] == [
        "passivbot tool live-event-query",
        "monitor",
        "--cycle-id",
        "cy_1",
    ]
    assert captured["prog_env"] == "passivbot tool live-event-query"


def test_runtime_attribution_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)

    assert cli_main.main(["tool", "runtime-attribution", "--trailing-only"]) == 0
    assert captured == {
        "module_name": "tools.runtime_attribution",
        "argv": ["passivbot tool runtime-attribution", "--trailing-only"],
        "prog_env": "passivbot tool runtime-attribution",
    }


def test_live_smoke_report_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "live-smoke-report", "monitor", "--compact"]) == 0

    assert captured["module_name"] == "tools.live_smoke_report"
    assert captured["argv"] == [
        "passivbot tool live-smoke-report",
        "monitor",
        "--compact",
    ]
    assert captured["prog_env"] == "passivbot tool live-smoke-report"


def test_live_restart_smoke_evidence_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert (
        cli_main.main(
            [
                "tool",
                "live-restart-smoke-evidence",
                "target.json",
                "smoke.json",
                "--expected-repository-head",
                "a" * 40,
                "--expected-supervisor-fingerprint",
                "b" * 64,
                "--expected-targets",
                "2",
            ]
        )
        == 0
    )

    assert captured["module_name"] == "tools.live_restart_smoke_evidence"
    assert captured["argv"] == [
        "passivbot tool live-restart-smoke-evidence",
        "target.json",
        "smoke.json",
        "--expected-repository-head",
        "a" * 40,
        "--expected-supervisor-fingerprint",
        "b" * 64,
        "--expected-targets",
        "2",
    ]
    assert captured["prog_env"] == "passivbot tool live-restart-smoke-evidence"


def test_live_restart_smoke_collect_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert (
        cli_main.main(
            [
                "tool",
                "live-restart-smoke-collect",
                "supervisor.yaml",
                "monitor",
                "--session-name",
                "passivbot",
                "--expected-repository-head",
                "a" * 40,
                "--expected-supervisor-fingerprint",
                "b" * 64,
                "--expected-targets",
                "2",
                "--since-ms",
                "1752789600123",
                "--until-ms",
                "1752789660456",
            ]
        )
        == 0
    )

    assert captured["module_name"] == "tools.live_restart_smoke_collection"
    assert captured["argv"] == [
        "passivbot tool live-restart-smoke-collect",
        "supervisor.yaml",
        "monitor",
        "--session-name",
        "passivbot",
        "--expected-repository-head",
        "a" * 40,
        "--expected-supervisor-fingerprint",
        "b" * 64,
        "--expected-targets",
        "2",
        "--since-ms",
        "1752789600123",
        "--until-ms",
        "1752789660456",
    ]
    assert captured["prog_env"] == "passivbot tool live-restart-smoke-collect"


def test_live_process_report_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "live-process-report", "--samples", "4"]) == 0

    assert captured["module_name"] == "tools.live_process_report"
    assert captured["argv"] == [
        "passivbot tool live-process-report",
        "--samples",
        "4",
    ]
    assert captured["prog_env"] == "passivbot tool live-process-report"


def test_live_incident_bundle_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert (
        cli_main.main(
            ["tool", "live-incident-bundle", "monitor", "--cycle-id", "cy_1"]
        )
        == 0
    )

    assert captured["module_name"] == "tools.live_incident_bundle"
    assert captured["argv"] == [
        "passivbot tool live-incident-bundle",
        "monitor",
        "--cycle-id",
        "cy_1",
    ]
    assert captured["prog_env"] == "passivbot tool live-incident-bundle"


def test_pareto_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "pareto", "optimize_results/example/pareto", "-m", "knee"]) == 0

    assert captured["module_name"] == "tools.pareto_explorer"
    assert captured["argv"] == [
        "passivbot tool pareto",
        "optimize_results/example/pareto",
        "-m",
        "knee",
    ]
    assert captured["prog_env"] == "passivbot tool pareto"


def test_pareto_analyze_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}
    original_argv = sys.argv[:]

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "pareto-analyze", "optimize_results/example/pareto"]) == 0

    assert captured["module_name"] == "tools.pareto_analyzer"
    assert captured["argv"] == [
        "passivbot tool pareto-analyze",
        "optimize_results/example/pareto",
    ]
    assert captured["prog_env"] == "passivbot tool pareto-analyze"
    assert sys.argv == original_argv
    assert os.environ.get("PASSIVBOT_CLI_PROG") is None


def test_pareto_compress_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}
    original_argv = sys.argv[:]

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "pareto-compress", "optimize_results/example/pareto", "8"]) == 0

    assert captured["module_name"] == "tools.pareto_compress"
    assert captured["argv"] == [
        "passivbot tool pareto-compress",
        "optimize_results/example/pareto",
        "8",
    ]
    assert captured["prog_env"] == "passivbot tool pareto-compress"
    assert sys.argv == original_argv
    assert os.environ.get("PASSIVBOT_CLI_PROG") is None


def test_merge_paretos_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "merge-paretos", "long_run", "short_run", "merged"]) == 0

    assert captured["module_name"] == "tools.merge_paretos"
    assert captured["argv"] == [
        "passivbot tool merge-paretos",
        "long_run",
        "short_run",
        "merged",
    ]
    assert captured["prog_env"] == "passivbot tool merge-paretos"


def test_monitor_relay_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "monitor-relay", "--port", "9000"]) == 0

    assert captured["module_name"] == "tools.monitor_relay"
    assert captured["argv"] == ["passivbot tool monitor-relay", "--port", "9000"]
    assert captured["prog_env"] == "passivbot tool monitor-relay"


def test_inspect_ohlcvs_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "inspect-ohlcvs", "--exchange", "binance"]) == 0

    assert captured["module_name"] == "tools.inspect_ohlcvs"
    assert captured["argv"] == ["passivbot tool inspect-ohlcvs", "--exchange", "binance"]
    assert captured["prog_env"] == "passivbot tool inspect-ohlcvs"


def test_monitor_dev_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "monitor-dev", "--exchange", "bitget"]) == 0

    assert captured["module_name"] == "tools.monitor_dev"
    assert captured["argv"] == ["passivbot tool monitor-dev", "--exchange", "bitget"]
    assert captured["prog_env"] == "passivbot tool monitor-dev"


def test_monitor_web_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "monitor-web", "--open-browser"]) == 0

    assert captured["module_name"] == "tools.monitor_web"
    assert captured["argv"] == ["passivbot tool monitor-web", "--open-browser"]
    assert captured["prog_env"] == "passivbot tool monitor-web"


def test_monitor_tui_tool_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "monitor-tui", "--focus-symbol", "BTC"]) == 0

    assert captured["module_name"] == "tools.monitor_tui"
    assert captured["argv"] == ["passivbot tool monitor-tui", "--focus-symbol", "BTC"]
    assert captured["prog_env"] == "passivbot tool monitor-tui"


def test_hyperliquid_position_probe_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert (
        cli_main.main(
            [
                "tool",
                "hyperliquid-position-probe",
                "--user",
                "hyperliquid_01",
                "--symbol",
                "XYZ-SP500/USDC:USDC",
                "--yes",
            ]
        )
        == 0
    )

    assert captured["module_name"] == "tools.probe_hyperliquid_position_balance"
    assert captured["argv"] == [
        "passivbot tool hyperliquid-position-probe",
        "--user",
        "hyperliquid_01",
        "--symbol",
        "XYZ-SP500/USDC:USDC",
        "--yes",
    ]
    assert captured["prog_env"] == "passivbot tool hyperliquid-position-probe"


def test_hyperliquid_abstraction_probe_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "hyperliquid-abstraction-probe", "--user", "hyperliquid_01"]) == 0

    assert captured["module_name"] == "tools.probe_hyperliquid_abstraction"
    assert captured["argv"] == [
        "passivbot tool hyperliquid-abstraction-probe",
        "--user",
        "hyperliquid_01",
    ]
    assert captured["prog_env"] == "passivbot tool hyperliquid-abstraction-probe"


def test_ticker_probe_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert (
        cli_main.main(
            [
                "tool",
                "ticker-probe",
                "--user",
                "ebybitsub03",
                "--symbols",
                "BTC/USDT:USDT",
            ]
        )
        == 0
    )

    assert captured["module_name"] == "tools.probe_ticker_capabilities"
    assert captured["argv"] == [
        "passivbot tool ticker-probe",
        "--user",
        "ebybitsub03",
        "--symbols",
        "BTC/USDT:USDT",
    ]
    assert captured["prog_env"] == "passivbot tool ticker-probe"


def test_ticker_endpoint_probe_dispatch_forwards_module_and_prog(monkeypatch):
    captured = {}

    def fake_invoke_module_main(module_name):
        captured["module_name"] = module_name
        captured["argv"] = sys.argv[:]
        captured["prog_env"] = os.environ.get("PASSIVBOT_CLI_PROG")
        return True, 0

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["tool", "ticker-endpoint-probe", "--users", "ebybitsub03"]) == 0

    assert captured["module_name"] == "tools.probe_ccxt_ticker_endpoints"
    assert captured["argv"] == [
        "passivbot tool ticker-endpoint-probe",
        "--users",
        "ebybitsub03",
    ]
    assert captured["prog_env"] == "passivbot tool ticker-endpoint-probe"


@pytest.mark.parametrize("tool", ["gpu-proxy-benchmark", "gpu-suite-benchmark", "migrate-hsl",
                                  "migrate-config-v7", "migrate-historical-data"])
def test_removed_tools_are_rejected_before_module_dispatch(monkeypatch, tool, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("removed tool reached a module")
    monkeypatch.setattr(cli_main, "_invoke_module_main", forbidden)
    with pytest.raises(SystemExit) as error:
        cli_main.main(["tool", tool])
    assert error.value.code == 2
    assert "unknown tool" in capsys.readouterr().err


def test_unknown_command_exits_with_error():
    with pytest.raises(SystemExit) as exc:
        cli_main.main(["unknown"])

    assert exc.value.code == 2


def test_full_install_hint_is_shown_for_missing_optional_dependency(monkeypatch, capsys):
    error = ModuleNotFoundError("No module named 'pymoo'")
    error.name = "pymoo"

    def fake_invoke_module_main(module_name):
        raise error

    monkeypatch.setattr(cli_main, "_invoke_module_main", fake_invoke_module_main)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(["optimize", "--iters", "10"]) == 2

    captured = capsys.readouterr()
    assert 'python3 -m pip install -e ".[full]"' in captured.err
    assert "passivbot optimize requires the full Passivbot install." in captured.err


def test_requires_full_command_fails_immediately_without_full_install(monkeypatch, capsys):
    def fail_if_called(module_name):
        raise AssertionError("_invoke_module_main should not be called without the full install")

    monkeypatch.setattr(cli_main, "_invoke_module_main", fail_if_called)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: ["aiohttp"])

    assert cli_main.main(["backtest", "-s", "XMR"]) == 2

    captured = capsys.readouterr()
    assert 'python3 -m pip install -e ".[full]"' in captured.err
    assert "passivbot backtest requires the full Passivbot install." in captured.err


def test_requires_full_command_runs_without_removed_dependencies(monkeypatch):
    removed_dependencies = {"colorama", "dictdiffer", "pyecharts", "websockets"}

    def find_spec(name):
        return None if name in removed_dependencies else object()

    def invoke_module_main(module_name):
        assert module_name == "backtest"
        return True, 0

    monkeypatch.setattr(cli_main.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(cli_main, "_invoke_module_main", invoke_module_main)

    assert cli_main.main(["backtest", "-s", "XMR"]) == 0


def test_run_module_falls_back_to_runpy_when_module_has_no_main(monkeypatch):
    captured = {}

    class ModuleWithoutMain:
        pass

    def fake_import_module(module_name):
        captured["module_name"] = module_name
        return ModuleWithoutMain()

    def fake_run_module(module_name, run_name):
        captured["runpy_module_name"] = module_name
        captured["run_name"] = run_name
        raise SystemExit(0)

    monkeypatch.setattr(cli_main.importlib, "import_module", fake_import_module)
    monkeypatch.setattr(cli_main.runpy, "run_module", fake_run_module)

    assert cli_main._run_module("tools.generate_mcap_list", "passivbot tool generate-mcap-list", []) == 0

    assert captured["module_name"] == "tools.generate_mcap_list"
    assert captured["runpy_module_name"] == "tools.generate_mcap_list"
    assert captured["run_name"] == "__main__"


def test_generate_mcap_list_tool_uses_main_without_runpy(monkeypatch, tmp_path):
    from tools import generate_mcap_list

    output_path = tmp_path / "approved.json"

    monkeypatch.setattr(
        generate_mcap_list,
        "get_top_market_caps",
        lambda n_coins, minimum_market_cap_millions, exchange=None: {
            "BTC": {"symbol": "btc", "market_cap": 1_000_000_000}
        },
    )
    monkeypatch.setattr(
        cli_main.runpy,
        "run_module",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("generate-mcap-list should use main(), not runpy")
        ),
    )

    assert (
        cli_main._run_module(
            "tools.generate_mcap_list",
            "passivbot tool generate-mcap-list",
            ["-n", "1", "-o", str(output_path)],
        )
        == 0
    )

    assert json.loads(output_path.read_text(encoding="utf-8")) == ["BTC"]
    assert json.loads(output_path.with_name("approved_full.json").read_text(encoding="utf-8"))[
        "BTC"
    ]["symbol"] == "btc"


def test_generate_mcap_list_supports_weex_filter():
    from tools.generate_mcap_list import EXCHANGE_MAP

    assert EXCHANGE_MAP["weex"] == ("weex", "USDT")


def test_invoke_module_main_runs_async_entrypoint(monkeypatch):
    class AsyncModule:
        async def main(self):
            return 7

    monkeypatch.setattr(cli_main.importlib, "import_module", lambda module_name: AsyncModule())

    assert cli_main._invoke_module_main("optimize") == (True, 7)


def test_expand_help_all_argv_appends_help_when_needed():
    assert expand_help_all_argv(["--help-all"]) == ["--help-all", "--help"]
    assert expand_help_all_argv(["--help-all", "-s", "XMR"]) == ["--help-all", "-s", "XMR", "--help"]


def test_expand_help_all_argv_preserves_explicit_help():
    assert expand_help_all_argv(["--help-all", "-h"]) == ["--help-all", "-h"]


def test_help_requested_treats_help_all_as_help():
    assert help_requested(["--help-all"]) is True
    assert help_requested(["-h"]) is True
    assert help_requested(["--help"]) is True
    assert help_requested(["--iters", "10"]) is False


def _configure_real_cli_module_test(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SKIP_RUST_COMPILE", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mplconfig"))


@pytest.mark.parametrize(
    ("argv", "expected_text"),
    [
        (
            [
                "live",
                "--bot.long.universe.approved_coins",
                "BTC,ETH",
                "--bot.short.universe.ignored_coins",
                "DOGE",
                "--bot.long.universe.minimum_coin_age_days",
                "5",
                "--bot.long.universe.filter_by_min_effective_cost",
                "y",
                "--bot.portfolio.hedge_mode",
                "n",
                "--live_account_leverage",
                "3",
                "-h",
            ],
            "usage: passivbot live [config_path] [options]",
        ),
        (
            [
                "backtest",
                "--backtest.exchanges",
                "bybit",
                "--backtest_start_date",
                "2025",
                "--backtest.end_date",
                "now",
                "--backtest_starting_balance",
                "1000",
                "--bot.long.universe.approved_coins",
                "BTC",
                "-h",
            ],
            "usage: passivbot backtest [config_path] [options]",
        ),
        (
            [
                "optimize",
                "--optimize.iters",
                "10",
                "--optimize_n_cpus",
                "2",
                "--optimize.scoring",
                "cagr_fraction_strategy_equity",
                "--backtest_start_date",
                "2025",
                "--optimizer-backend",
                "pymoo",
                "-h",
            ],
            "usage: passivbot optimize [config_path] [options]",
        ),
    ],
)
def test_canonical_and_unchanged_aliases_work_through_real_command_modules(
    monkeypatch, tmp_path, capsys, argv, expected_text
):
    _configure_real_cli_module_test(monkeypatch, tmp_path)
    monkeypatch.setattr(cli_main, "_missing_full_install_markers", lambda: [])

    assert cli_main.main(argv) == 0

    captured = capsys.readouterr()
    assert expected_text in captured.out
