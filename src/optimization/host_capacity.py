"""Process-visible scheduler capacity and effective host memory headroom."""

import os
from pathlib import Path, PurePosixPath
import re
import sys


def _mount_path(value):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def _cgroup_root(lines, mounts, *, filesystem, controller):
    for line in lines:
        _group, names, path = line.split(":", 2)
        if controller in names.split(","):
            member = PurePosixPath(path)
            if ".." in member.parts:
                raise OSError(f"Cannot resolve the current process's {filesystem} {controller} hierarchy")
            break
    else:
        return None
    for line in mounts:
        before, after = line.split(" - ", 1)
        fs_type, _source, options = after.split()
        if fs_type != filesystem or (controller and controller not in options.split(",")):
            continue
        _id, _parent, _device, root, mount, *_ = before.split()
        root = PurePosixPath(_mount_path(root))
        if member.is_relative_to(root):
            mount = Path(_mount_path(mount))
            return mount, mount.joinpath(*member.relative_to(root).parts)
    raise OSError(f"Cannot resolve the current process's {filesystem} {controller} hierarchy")


def _ancestors(root):
    if root is None:
        return
    mount, current = root
    while True:
        yield current
        if current == mount:
            return
        current = current.parent


def _read_optional(path):
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return None  # An undelegated controller has no limit at this level.


def _read_cgroup_limits(proc):
    lines = (proc / "cgroup").read_text().splitlines()
    mounts = (proc / "mountinfo").read_text().splitlines()
    cpu_v1 = _cgroup_root(lines, mounts, filesystem="cgroup", controller="cpu")
    memory_v1 = _cgroup_root(lines, mounts, filesystem="cgroup", controller="memory")
    # A controller belongs to at most one hierarchy. Verified v1 CPU and
    # memory roots therefore leave no CPU/memory limits in cgroup v2.
    unified = (
        None if cpu_v1 is not None and memory_v1 is not None
        else _cgroup_root(lines, mounts, filesystem="cgroup2", controller="")
    )
    cpu_limits, memory_limits = [], []
    for directory in _ancestors(unified):
        cpu = _read_optional(directory / "cpu.max")
        if cpu is not None:
            quota, period = cpu.split()
            if quota != "max":
                cpu_limits.append(int(quota) / int(period))
        limits = [_read_optional(directory / name) for name in ("memory.max", "memory.high")]
        numeric = [int(limit) for limit in limits if limit not in (None, "max")]
        if numeric:
            memory_limits.append(min(numeric) - int((directory / "memory.current").read_text()))
    for directory in _ancestors(cpu_v1):
        quota = _read_optional(directory / "cpu.cfs_quota_us")
        if quota is not None and int(quota) >= 0:
            cpu_limits.append(int(quota) / int((directory / "cpu.cfs_period_us").read_text()))
    for directory in _ancestors(memory_v1):
        limit = _read_optional(directory / "memory.limit_in_bytes")
        if limit is not None:
            memory_limits.append(int(limit) - int((directory / "memory.usage_in_bytes").read_text()))
    return (min(cpu_limits) if cpu_limits else None,
            max(0, min(memory_limits)) if memory_limits else None)


def _host_limits():
    import psutil

    quota, cgroup_available = (
        _read_cgroup_limits(Path("/proc/self")) if sys.platform.startswith("linux") else (None, None)
    )
    available = int(psutil.virtual_memory().available)
    return quota, min(available, cgroup_available) if cgroup_available is not None else available


def effective_host_headroom_bytes():
    """Read the transport allowance from the same host and cgroup sample as admission."""
    return _host_limits()[1]


def host_capacity():
    """Return current scheduler/RAM headroom, or None if telemetry is unavailable."""
    import psutil

    try:
        if hasattr(os, "sched_getaffinity"):
            affinity = len(os.sched_getaffinity(0))
        else:
            affinity = os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()
        quota, available = _host_limits()
        if not affinity or available < 0 or (quota is not None and not 0 < quota):
            return None
        cpu = min(affinity, int(quota)) if quota is not None else affinity
        return cpu, available
    except (OSError, psutil.Error, ValueError, ZeroDivisionError):
        return None
