import asyncio
import subprocess
import sys

import pytest

from monitor_web import build_dashboard_url, run_monitor_web


def test_build_dashboard_url_defaults_to_dashboard_path():
    url = build_dashboard_url("http://127.0.0.1:8765")
    assert url == "http://127.0.0.1:8765/dashboard"


def test_build_dashboard_url_keeps_initial_focus_query():
    url = build_dashboard_url(
        "http://127.0.0.1:8765",
        exchange="bybit",
        user="ebybitsub03",
        focus_symbol="XMR/USDT:USDT",
    )
    assert "exchange=bybit" in url
    assert "user=ebybitsub03" in url
    assert "symbol=XMR%2FUSDT%3AUSDT" in url


@pytest.mark.asyncio
async def test_run_monitor_web_uses_existing_relay_and_prints_dashboard_url(monkeypatch, capsys):
    monkeypatch.setattr("monitor_web.relay_healthcheck", lambda relay_url: True)
    monkeypatch.setattr("monitor_web.launch_relay_subprocess", lambda **kwargs: None)
    monkeypatch.setattr("monitor_web.wait_for_relay", lambda *args, **kwargs: None)
    monkeypatch.setattr("monitor_web.stop_relay_subprocess", lambda process: None)

    async def fake_sleep(_seconds):
        raise KeyboardInterrupt()

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    with pytest.raises(KeyboardInterrupt):
        await run_monitor_web(relay_url="http://127.0.0.1:8765")

    out = capsys.readouterr().out
    assert "http://127.0.0.1:8765/dashboard" in out


def test_monitor_web_tool_help_runs_without_import_errors():
    result = subprocess.run(
        [sys.executable, "src/tools/monitor_web.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--relay-url" in result.stdout
    assert "--open-browser" in result.stdout


def _patch_web_with_launched_relay(monkeypatch, stopped):
    sentinel = object()
    monkeypatch.setattr("monitor_web.relay_healthcheck", lambda relay_url: False)
    monkeypatch.setattr("monitor_web.launch_relay_subprocess", lambda **kwargs: sentinel)
    monkeypatch.setattr("monitor_web.stop_relay_subprocess", lambda process: stopped.append(process))

    async def ok_wait(*args, **kwargs):
        return None

    monkeypatch.setattr("monitor_web.wait_for_relay", ok_wait)
    return sentinel


@pytest.mark.asyncio
@pytest.mark.parametrize("exc_type", [asyncio.CancelledError, KeyboardInterrupt, ValueError])
async def test_run_monitor_web_stops_relay_when_wait_for_relay_aborts(monkeypatch, exc_type):
    stopped = []
    sentinel = _patch_web_with_launched_relay(monkeypatch, stopped)

    async def aborting_wait(*args, **kwargs):
        raise exc_type()

    monkeypatch.setattr("monitor_web.wait_for_relay", aborting_wait)

    with pytest.raises(exc_type):
        await run_monitor_web(relay_url="http://127.0.0.1:8765")

    assert stopped == [sentinel]


@pytest.mark.asyncio
async def test_run_monitor_web_stops_relay_when_browser_launch_fails(monkeypatch):
    stopped = []
    sentinel = _patch_web_with_launched_relay(monkeypatch, stopped)

    def failing_open(*args, **kwargs):
        raise RuntimeError("browser boom")

    monkeypatch.setattr("monitor_web.webbrowser.open", failing_open)

    with pytest.raises(RuntimeError, match="browser boom"):
        await run_monitor_web(relay_url="http://127.0.0.1:8765", open_browser=True)

    assert stopped == [sentinel]


@pytest.mark.asyncio
async def test_run_monitor_web_stops_relay_when_print_fails(monkeypatch):
    stopped = []
    sentinel = _patch_web_with_launched_relay(monkeypatch, stopped)

    def failing_print(*args, **kwargs):
        raise BrokenPipeError("stdout closed")

    monkeypatch.setattr("builtins.print", failing_print)

    with pytest.raises(BrokenPipeError):
        await run_monitor_web(relay_url="http://127.0.0.1:8765")

    assert stopped == [sentinel]


@pytest.mark.asyncio
async def test_run_monitor_web_preserves_cancellation_and_closes_log_when_stop_times_out(
    tmp_path, monkeypatch, caplog
):
    log_handle = open(tmp_path / "relay.log", "a", encoding="utf-8")

    class StubbornProcess:
        def __init__(self):
            self._passivbot_log_handle = log_handle
            self.terminated = False
            self.killed = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="relay", timeout=timeout)

    proc = StubbornProcess()
    monkeypatch.setattr("monitor_web.relay_healthcheck", lambda relay_url: False)
    monkeypatch.setattr("monitor_web.launch_relay_subprocess", lambda **kwargs: proc)

    async def cancelling_wait(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr("monitor_web.wait_for_relay", cancelling_wait)

    with caplog.at_level("WARNING"):
        with pytest.raises(asyncio.CancelledError):
            await run_monitor_web(relay_url="http://127.0.0.1:8765")

    assert proc.terminated
    assert proc.killed
    assert log_handle.closed
    assert any("failed to stop relay during cleanup" in r.getMessage() for r in caplog.records)
