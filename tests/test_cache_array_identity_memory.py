"""NaN-aware prepared-cache identity checks use bounded temporary working memory."""

import asyncio
import tracemalloc

import numpy as np
import pytest

import backtest


def test_candle_identity_is_blocked_nan_equal_and_exits_on_late_mismatch(monkeypatch):
    """Large arrays and a mismatch past the first block cannot trigger a full-array comparison."""
    left = np.ones((25000, 20, 4), dtype=np.float64)
    right = left.copy()
    left.flat[70000] = right.flat[70000] = np.nan
    prices = np.ones(25000)
    clock = np.arange(25000, dtype=np.int64)
    existing = {"hlcvs": left, "btc_usd_prices": prices, "timestamps": clock}
    original = np.array_equal
    calls = []

    def checked(a, b, **kwargs):
        """Record only scalar block sizes, not references that could inflate measured memory."""
        calls.append(a.size)
        assert a.size <= 65536 and b.size <= 65536
        return original(a, b, **kwargs)

    monkeypatch.setattr(backtest.np, "array_equal", checked)
    assert backtest._cached_arrays_match_run(existing, right, prices, clock)
    full_calls = len(calls)
    calls.clear()
    right.flat[140000] = 2.0
    assert not backtest._cached_arrays_match_run(existing, right, prices, clock)
    assert 1 < len(calls) < full_calls


def test_array_identity_peak_memory_is_independent_of_payload_size():
    """Two 16 MB arrays must not require payload-sized masks or flattened copies."""
    left = np.ones((25000, 20, 4), dtype=np.float64)
    right = left.copy()
    tracemalloc.start()
    try:
        baseline = tracemalloc.get_traced_memory()[0]
        assert backtest._arrays_equal_in_blocks(left, right, equal_nan=True)
        peak = tracemalloc.get_traced_memory()[1] - baseline
    finally:
        tracemalloc.stop()
    assert peak < 5 * 1024 * 1024


def test_array_identity_handles_strides_shapes_and_empty_arrays():
    """Non-contiguous input is compared in blocks rather than copied wholesale by reshape/ravel."""
    left = np.arange(600000.0).reshape(-1, 3, 4)[::2]
    right = left.copy()
    left.flat[150000] = right.flat[150000] = np.nan
    assert not left.flags.c_contiguous
    assert backtest._arrays_equal_in_blocks(left, right, equal_nan=True)
    assert not backtest._arrays_equal_in_blocks(left, right.reshape(3, -1), equal_nan=True)
    assert backtest._arrays_equal_in_blocks(np.empty((0, 3)), np.empty((0, 3)), equal_nan=True)
    assert not backtest._arrays_equal_in_blocks(np.array([np.nan]), np.array([np.nan]))


def test_array_identity_observes_cancellation_between_blocks(monkeypatch):
    """A long comparison retains the existing cancellation boundary."""
    calls = []

    def cancel(_stage):
        """Cancel only after the first block has been examined."""
        calls.append(True)
        if len(calls) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(backtest, "raise_if_backtest_cancel_requested", cancel)
    left = np.ones(150000)
    with pytest.raises(asyncio.CancelledError):
        backtest._arrays_equal_in_blocks(left, left.copy(), equal_nan=True)
    assert len(calls) == 2
