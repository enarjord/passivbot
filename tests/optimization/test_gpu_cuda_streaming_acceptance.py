"""Real CUDA input streaming preserves replay values, state and ownership."""

from copy import deepcopy
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from test_gpu_metal_tick_windows import (
    TICK_WINDOW_METRICS,
    _assert_tick_window_output_exact,
    _tick_window_fixture,
)


def _cuda_tick_window_fixture(sides, hsl, strategy_kind="trailing_martingale", *, bars=2737):
    # A tail longer than one day forces the delisted coin's remaining positions
    # closed on its last valid candle. Keep the original non-hour-aligned start.
    return _tick_window_fixture(sides, hsl, strategy_kind, bars=bars)


def test_cuda_tick_window_fixture_has_a_delisting_tail():
    _config, candles, markets, _btc, timestamps = _cuda_tick_window_fixture("both", "coin")
    market = markets["COIN01"]
    assert market["first_valid_index"] == 103 and np.isnan(candles[:103, 1]).all()
    last = market["last_valid_index"]
    assert np.isfinite(candles[last, 1]).all() and np.isnan(candles[last + 1:, 1]).all()
    assert int(timestamps[-1] - timestamps[last]) > 24 * 60 * 60_000
    assert int(timestamps[0] // 60_000 % 60) == 23


@pytest.fixture
def cuda_streaming_runtime(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("NVIDIA CUDA required")
    from rust_utils import verify_loaded_runtime_extension
    import backtest

    verified = verify_loaded_runtime_extension()
    assert not verified.get("skipped")

    def forbidden(*args, **kwargs):
        pytest.fail("CUDA input transport qualification must not invoke CPU simulations")

    for owner, name in ((backtest, "execute_backtest"), (backtest, "run_backtest"),
                        (backtest.pbr, "run_backtest_bundle")):
        monkeypatch.setattr(owner, name, forbidden)
    return torch


@pytest.mark.parametrize("strategy", ["trailing_martingale", "ema_anchor"])
@pytest.mark.parametrize("sides,hsl,block_size", [
    ("long", "disabled", 1),
    ("short", "coin", 1),
    ("both", "portfolio", 1),
    ("both", "portfolio", 8),
])
def test_cuda_global_replay_preserves_candidate_packets_and_reuse(
    cuda_streaming_runtime, monkeypatch, strategy, sides, hsl, block_size,
):
    from optimization.gpu import mps_kernel, residency, service
    from optimization.gpu.executor import BacktestRequest
    from optimization.gpu.native import CudaBacktestService
    from tools.gpu_parity import _native_dataset

    torch = cuda_streaming_runtime
    construct_runner = service.SharedAccountReplay._construct_runner
    run = mps_kernel._MulticoinReplayRunner.run
    use_global = False
    captures = []

    def construct(replay, *args, **kwargs):
        runner = construct_runner(replay, *args, **kwargs)
        assert runner.cuda_global_replay_side_state
        runner.cuda_global_replay_side_state = use_global
        runner.cuda_global_replay_block_size = block_size
        return runner

    def capture(runner, *args, **kwargs):
        assert runner.bars.device.type == "cuda"
        raw = run(runner, *args, **{**kwargs, "decode_outputs": True})
        assert runner._last_temporal_dispatch["dispatch_count"] > 1
        assert runner._last_temporal_dispatch["threads_per_threadgroup"] == (block_size if use_global else 1)
        captures.append({key: (value.detach().cpu().clone() if isinstance(value, torch.Tensor)
                               else deepcopy(value)) for key, value in raw.items()})
        return raw

    monkeypatch.setattr(residency, "prefer_streamed_ticks", lambda *args, **kwargs: False)
    monkeypatch.setattr(service.SharedAccountReplay, "_construct_runner", construct)
    monkeypatch.setattr(mps_kernel._MulticoinReplayRunner, "run", capture)
    inputs = _cuda_tick_window_fixture(sides, hsl, strategy)
    width = 9  # Exercise more than one block and a partially populated block.
    sides_count = 2 if sides == "both" else 1
    param_side = "short" if sides == "short" else "long"
    quantity = "base_qty_fraction" if strategy == "ema_anchor" else "entry_initial_qty_fraction"
    results = []
    with _native_dataset(inputs, "binance", TICK_WINDOW_METRICS) as dataset:
        for use_global in (False, True):
            with CudaBacktestService(
                batch_size=width, max_pending=width, tuning_mode="max", max_batch_delay=1,
                max_dispatch_candidate_bars=61 * width * 2 * sides_count,
            ) as worker:
                worker.register_dataset("market", dataset)
                for cycle in range(2):
                    requests = [BacktestRequest(
                        f"{cycle}-{i}", "market", {f"{param_side}_{quantity}": .04 + i * .004},
                    ) for i in range(width)]
                    futures = [worker.submit(request) for request in requests]
                    outcomes = [future.result(timeout=180) for future in futures]
                    assert [(row.request_id, row.dataset_id) for row in outcomes] == [
                        (request.request_id, request.dataset_id) for request in requests
                    ]
                    results.append([(row.metrics, row.liquidated, row.metadata) for row in outcomes])

    assert len(captures) == 4
    for raw in captures[1:]:
        _assert_tick_window_output_exact(torch, captures[0], raw)
        for key, value in captures[0].items():
            if isinstance(value, torch.Tensor):
                assert value.contiguous().numpy().tobytes() == raw[key].contiguous().numpy().tobytes(), key
    for other in results[1:]:
        assert other == results[0]


@pytest.mark.parametrize("strategy,sides,hsl,chunk_bars", [
    ("trailing_martingale", "long", "disabled", 17),
    ("trailing_martingale", "short", "disabled", 61),
    ("trailing_martingale", "both", "disabled", 17),
    ("trailing_martingale", "long", "coin", 61),
    ("trailing_martingale", "both", "coin", 17),
    ("trailing_martingale", "short", "portfolio", 17),
    ("trailing_martingale", "both", "portfolio", 61),
    ("ema_anchor", "long", "disabled", 17),
    ("ema_anchor", "short", "coin", 61),
    ("ema_anchor", "both", "portfolio", 17),
])
@pytest.mark.parametrize("tuning_mode", ["off", "max"])
def test_cuda_streamed_ticks_and_compact_hours_preserve_every_output_and_reset(
    cuda_streaming_runtime, monkeypatch, strategy, sides, hsl, chunk_bars, tuning_mode,
):
    from optimization.gpu import mps_kernel, residency, service as replay_module
    from optimization.gpu.executor import BacktestRequest
    from optimization.gpu.native import CudaBacktestService
    from tools.gpu_parity import _native_dataset

    torch = cuda_streaming_runtime
    inputs = _cuda_tick_window_fixture(sides, hsl, strategy)
    assert int(inputs[4][0] // 60_000 % 60) != 0
    snapshots = [array.copy() for array in (inputs[1], inputs[3], inputs[4])]
    original_prepare = replay_module._prepared_multicoin_data
    original_run = mps_kernel._MulticoinReplayRunner.run
    mode = {"streamed": False}
    prepared_modes, raw_outputs, dispatches, spill_directories = [], [], [], []

    def prepare(*args, **kwargs):
        # Force the constrained-memory choice on this small, identical fixture.
        # The reference disables transport only, retaining every replay input.
        assert kwargs["stream_tick_inputs"] is True
        if not mode["streamed"]:
            kwargs["stream_tick_inputs"] = False
            kwargs["compact_hourly_ranges"] = False
        result = original_prepare(*args, **kwargs)
        prepared_modes.append(bool(result["stream_tick_inputs"]))
        relation = np.load(result["touch_min_qty_relation"], mmap_mode="r", allow_pickle=False)
        try:
            assert relation.dtype == np.int8
        finally:
            relation._mmap.close()
        return result

    def capture(runner, *args, **kwargs):
        assert runner.bars.device.type == "cuda"
        result = original_run(runner, *args, **{**kwargs, "decode_outputs": True})
        raw_outputs.append({key: (value.detach().cpu().clone() if isinstance(value, torch.Tensor)
                                 else deepcopy(value)) for key, value in result.items()})
        dispatches.append(deepcopy(runner._last_temporal_dispatch))
        assert bool(runner._streamed_tick_paths) is mode["streamed"]
        assert runner.compact_hourly_ranges is mode["streamed"]
        owner = residency.current_cuda_residency()
        spill_directories.append(owner._directory.name)
        return result

    monkeypatch.setattr(residency, "prefer_streamed_ticks", lambda *args, **kwargs: True)
    monkeypatch.setattr(replay_module, "_prepared_multicoin_data", prepare)
    monkeypatch.setattr(mps_kernel._MulticoinReplayRunner, "run", capture)
    sides_count = 2 if sides == "both" else 1
    results = []
    with _native_dataset(inputs, "binance", TICK_WINDOW_METRICS) as dataset:
        for streamed in (False, True):
            mode["streamed"] = streamed
            with CudaBacktestService(
                batch_size=1, max_pending=1, tuning_mode=tuning_mode,
                max_dispatch_candidate_bars=chunk_bars * 2 * sides_count,
            ) as worker:
                worker.register_dataset("market", dataset)
                for cycle in range(2):
                    results.append(worker.submit(BacktestRequest(
                        f"{streamed}-{cycle}", "market", {},
                    )).result(timeout=180))
            assert worker._residency is None and not worker._prepared_cache
            assert not worker._executor._thread.is_alive()
        with dataset.attach() as arrays:
            for observed, snapshot in zip(arrays, snapshots, strict=True):
                np.testing.assert_array_equal(observed, snapshot)
    assert prepared_modes == [False, True]
    assert len(raw_outputs) == 4
    for other in raw_outputs[1:]:
        _assert_tick_window_output_exact(torch, raw_outputs[0], other)
    for other in results[1:]:
        assert other.liquidated is results[0].liquidated
        assert {key: float(value).hex() for key, value in other.metrics.items()} == {
            key: float(value).hex() for key, value in results[0].metrics.items()
        }
        assert other.metadata == results[0].metadata
    assert all(item["dispatch_count"] > 1 for item in dispatches)
    assert all(item["temporal_chunk_bars"] == chunk_bars for item in dispatches)
    assert all(not item.get("streamed_tick_inputs", False) for item in dispatches[:2])
    assert all(item["streamed_tick_inputs"] is True for item in dispatches[2:])
    bytes_per_coin = 16 if strategy == "ema_anchor" else 25
    assert all(item["tick_window_bytes"] == (chunk_bars + 2) * 2 * bytes_per_coin
               for item in dispatches[2:])
    assert all(not Path(directory).exists() for directory in spill_directories)


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("hsl", ["disabled", "coin"])
def test_cuda_max_pressure_reuses_dense_packing_and_preserves_replay(
    cuda_streaming_runtime, monkeypatch, strategy, hsl,
):
    from optimization.gpu import mps_kernel, residency, service
    from optimization.gpu.executor import BacktestRequest
    from optimization.gpu.native import CudaBacktestService
    from tools.gpu_parity import _native_dataset

    torch = cuda_streaming_runtime
    original_mem_info = torch.cuda.mem_get_info
    original_prepare = service._prepared_multicoin_data
    original_run = mps_kernel._MulticoinReplayRunner.run
    captures, packed = [], []
    pressure = False
    pressure_reads = 0

    def mem_get_info(*args, **kwargs):
        nonlocal pressure_reads
        free, total = original_mem_info(*args, **kwargs)
        if pressure and len(captures) == 1:
            owner = residency.current_cuda_residency()
            entry = owner._active
            if entry is not None and not entry["data"]["stream_tick_inputs"]:
                pressure_reads += 1
                return 0, total
        return free, total

    def prepare(*args, **kwargs):
        data = original_prepare(*args, **kwargs)
        packed.append(data)
        assert not data["stream_tick_inputs"] and not data["compact_hourly_ranges"]
        return data

    def capture(runner, *args, **kwargs):
        raw = original_run(runner, *args, **{**kwargs, "decode_outputs": True})
        captures.append((bool(runner._streamed_tick_paths), runner.compact_hourly_ranges,
                         {key: (value.detach().cpu().clone() if isinstance(value, torch.Tensor)
                                else deepcopy(value)) for key, value in raw.items()}))
        return raw

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(residency, "prefer_streamed_ticks", lambda *args, **kwargs: False)
    monkeypatch.setattr(service, "_prepared_multicoin_data", prepare)
    monkeypatch.setattr(mps_kernel._MulticoinReplayRunner, "run", capture)
    # A shorter history cannot release tick-input capacity because the maximum
    # streamed window already covers it. Retain the non-hour phase and delist.
    inputs = _cuda_tick_window_fixture("both", hsl, strategy, bars=9_217)
    with _native_dataset(inputs, "binance", TICK_WINDOW_METRICS) as dataset:
        with CudaBacktestService(batch_size=1, max_pending=1, tuning_mode="max",
                                 max_dispatch_candidate_bars=128 * 2 * 2) as worker:
            worker.register_dataset("market", dataset)
            first = worker.submit(BacktestRequest("resident", "market", {})).result(timeout=180)
            pressure = True
            second = worker.submit(BacktestRequest("pressure", "market", {})).result(timeout=180)
            third = worker.submit(BacktestRequest("sticky", "market", {})).result(timeout=180)

    assert pressure_reads >= 1 and len(packed) == 1
    assert [(streamed, compact) for streamed, compact, _ in captures] == [(False, False), (True, False), (True, False)]
    for result, (_, _, raw) in zip((second, third), captures[1:], strict=True):
        _assert_tick_window_output_exact(torch, captures[0][2], raw)
        assert result.metrics == first.metrics
        assert result.liquidated is first.liquidated and result.metadata == first.metadata


@pytest.mark.parametrize("tuning_mode", ["off", "max"])
def test_cuda_streaming_interruption_preserves_completed_result_and_releases_owner(
    cuda_streaming_runtime, monkeypatch, tuning_mode,
):
    from optimization.gpu import mps_kernel, residency
    from optimization.gpu.executor import BacktestRequest
    from optimization.gpu.native import CudaBacktestService
    from tools.gpu_parity import _native_dataset

    requested = Event()
    active = False
    completed_chunks = 0
    spill_directory = None
    original_observe = mps_kernel.record_replay_chunk

    def interrupt_check():
        if requested.is_set():
            raise KeyboardInterrupt("completed CUDA input-window boundary")

    def observe(*args, **kwargs):
        nonlocal completed_chunks, spill_directory
        original_observe(*args, **kwargs)
        if active:
            completed_chunks += 1
            owner = residency.current_cuda_residency()
            spill_directory = owner._directory.name
            requested.set()

    monkeypatch.setattr(residency, "prefer_streamed_ticks", lambda *args, **kwargs: True)
    monkeypatch.setattr(mps_kernel, "record_replay_chunk", observe)
    inputs = _cuda_tick_window_fixture("both", "portfolio")
    snapshots = [array.copy() for array in (inputs[1], inputs[3], inputs[4])]
    with _native_dataset(inputs, "binance", TICK_WINDOW_METRICS) as dataset:
        worker = CudaBacktestService(
            batch_size=1, max_pending=1, tuning_mode=tuning_mode, max_batch_delay=0,
            max_dispatch_candidate_bars=17 * 2 * 2, interrupt_check=interrupt_check,
        )
        try:
            worker.register_dataset("market", dataset)
            first = worker.submit(BacktestRequest("completed", "market", {}))
            retained = first.result(timeout=180)
            saved_metrics = dict(retained.metrics)
            active = True
            interrupted = worker.submit(BacktestRequest("interrupted", "market", {}))
            with pytest.raises(KeyboardInterrupt, match="input-window boundary"):
                interrupted.result(timeout=180)
            assert requested.is_set() and completed_chunks == 1
            assert isinstance(interrupted.exception(), KeyboardInterrupt)
            assert first.result() is retained and dict(retained.metrics) == saved_metrics
        finally:
            requested.set()
            worker.close(cancel_pending=True)
        assert not worker._executor._thread.is_alive()
        assert worker._residency is None and not worker._prepared_cache
        assert spill_directory is not None and not Path(spill_directory).exists()
        with dataset.attach() as arrays:
            for observed, snapshot in zip(arrays, snapshots, strict=True):
                np.testing.assert_array_equal(observed, snapshot)
