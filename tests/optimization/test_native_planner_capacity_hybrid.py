"""Regression coverage for verified v1 limits with an unmounted unified hierarchy."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from optimization import host_capacity as host
from optimization import native_planner_capacity as capacity
GIB = 2 ** 30


def v1_fixture(tmp_path, *, unified=True, cpu=True, memory=True):
    """Build the observed hybrid topology entirely below a temporary directory."""
    cpu_mount = tmp_path / 'cpu'
    memory_mount = tmp_path / 'memory'
    cpu_mount.mkdir()
    memory_mount.mkdir()
    lines = []
    mounts = []
    if cpu:
        lines.append('3:cpu,cpuacct:/docker/test')
        mounts.append(f'35 27 0:32 /docker/test {cpu_mount} rw - cgroup cgroup rw,cpu,cpuacct')
        (cpu_mount / 'cpu.cfs_quota_us').write_text('1600000')
        (cpu_mount / 'cpu.cfs_period_us').write_text('100000')
    if memory:
        lines.append('9:memory:/docker/test')
        mounts.append(f'36 27 0:33 /docker/test {memory_mount} rw - cgroup cgroup rw,memory')
        (memory_mount / 'memory.limit_in_bytes').write_text(str(8 * GIB))
        (memory_mount / 'memory.usage_in_bytes').write_text(str(GIB))
    if unified:
        lines.append('0::/docker/test')
    (tmp_path / 'cgroup').write_text('\n'.join(lines) + '\n')
    (tmp_path / 'mountinfo').write_text('\n'.join(mounts) + '\n')
    return (cpu_mount, memory_mount)


@pytest.mark.parametrize('unified', [False, True])
def test_hybrid_keeps_v1_cpu_and_memory_limits(tmp_path, unified):
    """An unmounted unified entry must not hide verified controller-specific limits."""
    v1_fixture(tmp_path, unified=unified)
    assert host._read_cgroup_limits(tmp_path) == (16, 7 * GIB)


def test_hybrid_can_admit_parallel_cuda_preparation(tmp_path, monkeypatch):
    """Verified hybrid headroom can admit bounded parallel preparation workers."""
    import psutil
    v1_fixture(tmp_path)
    real_path = Path
    monkeypatch.setattr(host, 'Path', lambda value: tmp_path if str(value) == '/proc/self' else real_path(value))
    monkeypatch.setattr(host.sys, 'platform', 'linux')
    monkeypatch.setattr(host.os, 'sched_getaffinity', lambda _: range(16), raising=False)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=64 * GIB))
    assert capacity._host_capacity() == (16, 7 * GIB)
    workers = capacity.cuda_plan_worker_count(SimpleNamespace(bindings=()), admission_slots=512, available_rows=512)
    assert 0 < workers <= 16


@pytest.mark.parametrize('controller', ['cpu', 'memory'])
def test_missing_v1_controller_mount_remains_an_error(tmp_path, controller):
    """The correction must not ignore an advertised v1 quota or memory controller."""
    v1_fixture(tmp_path)
    lines = (tmp_path / 'mountinfo').read_text().splitlines()
    lines = [line for line in lines if not line.endswith(',memory' if controller == 'memory' else ',cpu,cpuacct')]
    (tmp_path / 'mountinfo').write_text('\n'.join(lines) + '\n')
    with pytest.raises(OSError):
        host._read_cgroup_limits(tmp_path)


def test_unmounted_pure_v2_remains_an_error(tmp_path):
    """Unknown unified limits cannot become host-wide RAM or CPU assumptions."""
    (tmp_path / 'cgroup').write_text('0::/docker/test\n')
    (tmp_path / 'mountinfo').write_text('')
    with pytest.raises(OSError):
        host._read_cgroup_limits(tmp_path)


def test_split_v1_cpu_and_v2_memory_keeps_both(tmp_path):
    """Mixed controller ownership still reads unified limits when memory needs them."""
    v1_fixture(tmp_path, memory=False)
    unified = tmp_path / 'unified'
    unified.mkdir()
    (unified / 'memory.max').write_text(str(8 * GIB))
    (unified / 'memory.current').write_text(str(2 * GIB))
    with (tmp_path / 'mountinfo').open('a') as f:
        f.write(f'37 27 0:34 /docker/test {unified} rw - cgroup2 cgroup rw\n')
    assert host._read_cgroup_limits(tmp_path) == (16, 6 * GIB)


def test_v1_ancestor_limits_are_not_skipped(tmp_path):
    """The smallest visible CPU and memory headroom still bounds preparation."""
    cpu, memory = v1_fixture(tmp_path)
    for mount in (cpu, memory):
        (mount / 'child').mkdir()
    (cpu / 'child/cpu.cfs_quota_us').write_text('3200000')
    (cpu / 'child/cpu.cfs_period_us').write_text('100000')
    (memory / 'child/memory.limit_in_bytes').write_text(str(16 * GIB))
    (memory / 'child/memory.usage_in_bytes').write_text(str(3 * GIB))
    (memory / 'memory.usage_in_bytes').write_text(str(6 * GIB))
    (tmp_path / 'cgroup').write_text('3:cpu,cpuacct:/docker/test/child\n9:memory:/docker/test/child\n0::/docker/test/child\n')
    assert host._read_cgroup_limits(tmp_path) == (16, 2 * GIB)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("max_throughput", [False, True])
def test_cuda_transport_budget_uses_ancestor_memory(tmp_path, monkeypatch, version, max_throughput):
    import psutil
    from optimization.gpu.residency import capture_cuda_input_memory_budget

    if version == 1:
        _, mount = v1_fixture(tmp_path, cpu=False)
        # The process lists a CPU controller with no visible mount.
        (mount / "child").mkdir()
        (tmp_path / "cgroup").write_text("3:cpu,cpuacct:/docker/test\n9:memory:/docker/test/child\n")
    else:
        mount = tmp_path / "unified"
        (mount / "child").mkdir(parents=True)
        (tmp_path / "cgroup").write_text("0::/child\n")
        (tmp_path / "mountinfo").write_text(f"35 27 0:32 / {mount} rw - cgroup2 cgroup rw\n")
        (mount / "cpu.max").write_text("malformed")
        (mount / "memory.high").write_text(str(8 * GIB))
        (mount / "memory.max").write_text("max")
        (mount / "memory.current").write_text(str(GIB))
    monkeypatch.setattr(host, "Path", lambda value: tmp_path if value == "/proc/self" else Path(value))
    monkeypatch.setattr(host.sys, "platform", "linux")
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=64 * GIB))
    torch = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=lambda: (16 * GIB, 24 * GIB)))
    budget = capture_cuda_input_memory_budget(torch, max_throughput=max_throughput)
    assert budget.host_bytes == int(7 * GIB * (0.85 if max_throughput else 0.7))
    assert budget.initial_free_bytes == 16 * GIB


@pytest.mark.parametrize("failure", ["unmounted", "missing_usage", "malformed_limit"])
def test_cuda_transport_budget_fails_closed_on_unknown_memory(tmp_path, monkeypatch, caplog, failure):
    from optimization.gpu.residency import capture_cuda_input_memory_budget

    (tmp_path / "cgroup").write_text("0::/\n")
    mount = tmp_path / "unified"
    mount.mkdir()
    (tmp_path / "mountinfo").write_text(
        "" if failure == "unmounted" else f"35 27 0:32 / {mount} rw - cgroup2 cgroup rw\n"
    )
    (mount / "memory.max").write_text("bad" if failure == "malformed_limit" else str(GIB))
    monkeypatch.setattr(host, "Path", lambda value: tmp_path if value == "/proc/self" else Path(value))
    monkeypatch.setattr(host.sys, "platform", "linux")
    torch = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=lambda: (16 * GIB, 24 * GIB)))
    host._warn_memory_unavailable.cache_clear()
    for max_throughput in (False, True):
        budget = capture_cuda_input_memory_budget(torch, max_throughput=max_throughput)
        assert budget.host_bytes == 0
    assert caplog.messages.count("Cannot read host memory headroom; using zero CUDA resident-input allowance") == 1
