"""Git identity shared by wheel builds and source runtimes."""

import subprocess
from pathlib import Path
from typing import Optional

WHEEL_GIT_IDENTITY = "tools/passivbot-build-git.json"


def _git_value(repo_root: Path, *args: str) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def git_identity(repo_root: Path) -> tuple[Optional[str], Optional[bool]]:
    if not (repo_root / ".git").exists():
        return None, None
    commit = _git_value(repo_root, "rev-parse", "HEAD")
    status = _git_value(repo_root, "status", "--porcelain", "--untracked-files=no")
    return commit, None if status is None else bool(status)
