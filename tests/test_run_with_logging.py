import importlib.util
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT = ROOT_DIR / "run_with_logging.py"
LOG_PATH_PREFIX = "Logging output to: "

posix_only = pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals")


def _run_wrapper(args, cwd):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONUTF8"] = "1"
    # -S skips site-packages, so an installed copy of src/ cannot mask a broken import.
    return subprocess.run(
        [sys.executable, "-S", str(SCRIPT), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )


def _reported_log_path(result, cwd):
    first_line = result.stdout.partition("\n")[0]
    assert first_line.startswith(LOG_PATH_PREFIX), result.stdout + result.stderr
    return Path(cwd) / first_line[len(LOG_PATH_PREFIX) :]


@pytest.fixture
def run_logged():
    """Run the wrapper and remove the logs it creates, including those under the repo root."""
    created = []
    root_logs_existed = (ROOT_DIR / "logs").exists()

    def run(args, cwd):
        result = _run_wrapper(args, cwd)
        log_path = _reported_log_path(result, cwd)
        created.append(log_path)
        return result, log_path

    yield run

    for log_path in created:
        log_path.unlink(missing_ok=True)
    if not root_logs_existed:
        try:
            (ROOT_DIR / "logs").rmdir()
        except OSError:
            pass  # never created, or something else is using it


@pytest.mark.parametrize("exit_code", [0, 7])
@pytest.mark.parametrize("from_repo_root", [True, False])
def test_direct_execution_logs_output_and_propagates_exit_code(
    run_logged, tmp_path, from_repo_root, exit_code
):
    cwd = ROOT_DIR if from_repo_root else tmp_path
    child = (
        "import sys; print('child-stdout', flush=True); "
        "print('child-stderr', file=sys.stderr, flush=True); "
        "print(sys.argv[1:], flush=True); "
        f"sys.exit({exit_code})"
    )
    flags = ["--config", "a b.json", "-S", "--", "--help"]

    result, log_path = run_logged([sys.executable, "-c", child, *flags], cwd)

    assert result.returncode == exit_code, result.stderr
    assert result.stderr == ""
    assert log_path.parent == cwd / "logs"
    log_text = log_path.read_text(encoding="utf-8")
    for expected in ("child-stdout", "child-stderr", str(flags)):
        assert expected in result.stdout
        assert expected in log_text
    assert f"Process completed with return code: {exit_code}" in result.stdout
    assert "=== Log ended at " in log_text


def test_undecodable_child_output_is_escaped(run_logged, tmp_path):
    child = "import sys; sys.stdout.buffer.write(b'bad \\xff byte\\n'); sys.exit(3)"

    result, log_path = run_logged([sys.executable, "-c", child], tmp_path)

    assert result.returncode == 3, result.stderr
    assert "bad \\xff byte" in result.stdout
    assert "bad \\xff byte" in log_path.read_text(encoding="utf-8")


@posix_only
def test_signal_killed_child_exits_with_shell_convention(run_logged, tmp_path):
    child = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"

    result, _ = run_logged([sys.executable, "-c", child], tmp_path)

    assert result.returncode == 128 + signal.SIGKILL, result.stderr


def test_no_arguments_prints_usage(tmp_path):
    result = _run_wrapper([], tmp_path)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "Usage: python3 run_with_logging.py <command> [args...]" in result.stderr
    assert not (tmp_path / "logs").exists()


@pytest.fixture
def wrapper_module(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("run_with_logging", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("log_file_path", ["out.log", "nested/deeper/out.log"])
def test_logging_wrapper_accepts_bare_and_nested_paths(
    wrapper_module, monkeypatch, tmp_path, log_file_path
):
    monkeypatch.chdir(tmp_path)

    with wrapper_module.LoggingWrapper(
        [sys.executable, "-c", "print('hello')"], log_file_path
    ) as wrapper:
        assert wrapper.run() == 0

    assert wrapper.process.stdout.closed
    assert "hello\n" in (tmp_path / log_file_path).read_text(encoding="utf-8")


@posix_only
def test_keyboard_interrupt_is_forwarded_to_child(wrapper_module, monkeypatch, tmp_path):
    child = (
        "import signal, sys, time; "
        "signal.signal(signal.SIGINT, lambda *_: sys.exit(5)); "
        "print('ready', flush=True); time.sleep(30)"
    )
    original_write = sys.stdout.write

    def interrupt_once(text):
        if text == "ready\n":
            monkeypatch.setattr(sys.stdout, "write", original_write)
            raise KeyboardInterrupt
        return original_write(text)

    monkeypatch.setattr(sys.stdout, "write", interrupt_once)
    log_path = tmp_path / "out.log"

    with wrapper_module.LoggingWrapper([sys.executable, "-c", child], log_path) as wrapper:
        assert wrapper.run() == 5

    assert wrapper.process.stdout.closed
    assert "Child process exited gracefully with code: 5" in log_path.read_text(encoding="utf-8")
