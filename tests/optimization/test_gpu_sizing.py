"""Sizing intent survives CLI normalization and reaches native dispatch as integers."""

import argparse
import sys
from types import SimpleNamespace

import pytest

from config import prepare_config
from config.schema import get_template_config
from config.gpu import resolve_gpu_sizing
from config_utils import add_config_arguments, clean_config, update_config_with_args
from test_native_backend import execute, guard_cpu, inputs, managed_arrays, FakeService


@pytest.mark.parametrize("sm_count,blocks_per_sm,expected", [
    (12, 16, 1024),
    (46, 16, 1024),
    (82, 16, 1312),
    (128, 24, 2048),
    (170, 24, 2720),
    (600, 32, 8192),
])
def test_cuda_max_starts_with_packed_replay_demand(monkeypatch, sm_count, blocks_per_sm, expected):
    from optimization.gpu import native, runtime

    attributes = {"MultiProcessorCount": sm_count, "MaxBlocksPerMultiprocessor": blocks_per_sm}

    def device(index):
        assert index == 2
        return SimpleNamespace(attributes=attributes)

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=device)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 2)))
    monkeypatch.setattr(runtime, "gpu_device", lambda _torch: "cuda")
    assert native.cuda_initial_candidate_width() == expected


@pytest.mark.parametrize("sm_count", [46, 82, 128, 170])
def test_cuda_initial_candidate_width_matches_packed_replay_block_threshold(monkeypatch, sm_count):
    import optimization.gpu as gpu_pkg
    from optimization.gpu import native, runtime
    from optimization.gpu.model import CUDA_MAX_PACKED_REPLAY_THREADS

    fake_cuda = SimpleNamespace(
        current_device=lambda: 0,
        get_device_properties=lambda _device: SimpleNamespace(multi_processor_count=sm_count),
    )
    fake_torch = SimpleNamespace(cuda=fake_cuda, version=SimpleNamespace(hip=None))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(Device=lambda _index: SimpleNamespace(attributes={"MultiProcessorCount": sm_count})),
    ))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(runtime, "gpu_device", lambda _torch: "cuda")

    width = native.cuda_initial_candidate_width()
    runner = SimpleNamespace(
        hip_replay_lanes=1,
        cuda_global_replay_side_state=True,
        cuda_global_replay_block_size=None,
        cuda_dense_replay_block_size=None,
        replay_sides=1,
        bars=SimpleNamespace(device=0),
    )
    was_loaded = "optimization.gpu.mps_kernel" in sys.modules
    if was_loaded:
        mps_kernel = sys.modules["optimization.gpu.mps_kernel"]
        monkeypatch.setattr(mps_kernel, "torch", fake_torch)
        assert mps_kernel._MulticoinReplayRunner._cuda_temporal_block_size(runner, width) == CUDA_MAX_PACKED_REPLAY_THREADS
        assert mps_kernel._MulticoinReplayRunner._cuda_temporal_block_size(runner, width - 1) < CUDA_MAX_PACKED_REPLAY_THREADS
    else:
        try:
            import optimization.gpu.mps_kernel as mps_kernel

            assert mps_kernel._MulticoinReplayRunner._cuda_temporal_block_size(runner, width) == CUDA_MAX_PACKED_REPLAY_THREADS
            assert mps_kernel._MulticoinReplayRunner._cuda_temporal_block_size(runner, width - 1) < CUDA_MAX_PACKED_REPLAY_THREADS
        finally:
            sys.modules.pop("optimization.gpu.mps_kernel", None)
            if hasattr(gpu_pkg, "mps_kernel"):
                delattr(gpu_pkg, "mps_kernel")


@pytest.mark.parametrize("bad_sm_count", [0, -1, True, False, 1.5, "128"])
def test_cuda_packed_replay_min_blocks_rejects_invalid_sm_count(bad_sm_count):
    from optimization.gpu.model import cuda_packed_replay_min_blocks

    with pytest.raises(ValueError, match="MultiProcessorCount"):
        cuda_packed_replay_min_blocks(bad_sm_count)


@pytest.mark.parametrize("cli_value,expected", [("128", 128), ("auto", None)])
def test_cuda_search_cohort_size_parses_from_cli_and_config(cli_value, expected):
    config = get_template_config()
    config["optimize"]["gpu"]["tuning_mode"] = "max"
    parser = argparse.ArgumentParser()
    allowed = add_config_arguments(parser, config, command="optimize", help_all=True)
    args = parser.parse_args(["--optimize.gpu.search_cohort_size", cli_value])
    update_config_with_args(config, args, allowed_keys=allowed)
    prepared = prepare_config(config, verbose=False)
    assert prepared["optimize"]["gpu"]["search_cohort_size"] == expected
    if expected is not None:
        config["optimize"]["gpu"]["tuning_mode"] = "conservative"
        with pytest.raises(ValueError, match="search_cohort_size.*requires"):
            prepare_config(config, verbose=False)


@pytest.mark.parametrize("batch", ["64", "64.0", "auto"])
@pytest.mark.parametrize("dispatch", ["2000000", "auto"])
def test_cli_sizing_reaches_native_evolution(monkeypatch, tmp_path, batch, dispatch):
    guard_cpu(monkeypatch)
    import optimization.gpu.native as native
    observed = []
    class ObserveSizing(FakeService):
        def __init__(self, **kwargs):
            observed.append((kwargs["batch_size"], kwargs["max_dispatch_candidate_bars"]))
            # The device facade resolves automatic widths; this offline replay
            # harness uses a fixed executor after observing the facade input.
            if kwargs["batch_size"] is None:
                kwargs["batch_size"] = 64
            super().__init__(**kwargs)
    monkeypatch.setattr(native, "NativeBacktestService", ObserveSizing)
    with managed_arrays() as manager:
        base = inputs(manager)
        # Canonical defaults for both fields are nullable; test that surface.
        base.config["optimize"]["gpu"].update(batch_size=None, max_dispatch_candidate_bars=None)
        parser = argparse.ArgumentParser()
        allowed = add_config_arguments(parser, base.config, command="optimize", help_all=True)
        args = parser.parse_args(["--optimize.gpu.batch_size", batch,
                                  "--optimize.gpu.max_dispatch_candidate_bars", dispatch])
        update_config_with_args(base.config, args, allowed_keys=allowed)
        prepared = prepare_config(clean_config(base.config), verbose=False)
        # The cleaner omits prepared candle columns from the authored view.
        prepared["backtest"]["coins"] = base.config["backtest"]["coins"]
        # Bind the normalized source and bounds together before execution.
        base = type(base)(base.hlcvs_specs, base.btc_usd_specs, base.msss, prepared,
                          timestamps=base.timestamps)
        records = []
        execute(base, SimpleNamespace(record=records.append), tmp_path / "checkpoint.pkl")
        assert len(records) == 8
        expected = (None if batch == "auto" else 64, 500_000_000 if dispatch == "auto" else 2_000_000)
        assert observed == [expected]
        assert type(observed[0][1]) is int
        assert observed[0][0] is None or type(observed[0][0]) is int


@pytest.mark.parametrize("field", ["batch_size", "max_dispatch_candidate_bars"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 1.9, float("nan"), float("inf"), "64", [], {}])
def test_invalid_sizing_fails_before_device_construction(field, value):
    with pytest.raises(ValueError, match=f"optimize.gpu.{field}.*positive integer or auto"):
        resolve_gpu_sizing(value, field=field)


@pytest.mark.parametrize("value,expected", [(None, None), (" auto ", None), (64.0, 64), (64, 64)])
def test_config_sizing_preserves_auto_or_normalizes_integer_values(value, expected):
    assert resolve_gpu_sizing(value, field="batch_size") == expected
