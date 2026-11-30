"""Check compact replay completion and the native GPU array boundaries."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from optimization.gpu import mps_kernel
from test_gpu_chunk_admission import _dispatch


_FATAL_STATUSES = [
    (-9.0, RuntimeError, "non-finite RMS score"),
    (-8.0, ValueError, "invalid risk inputs"),
    (-3.0, RuntimeError, "fill-PnL history overflow"),
    (-5.0, RuntimeError, "close-admission invariant"),
    (-7.0, RuntimeError, "malformed factual history"),
    (-4.0, ValueError, "HSL controller inputs; candidate rows"),
    (-2.0, ValueError, "held-position valuation"),
    (-6.0, mps_kernel.HslFactHistoryOverflow, "HSL factual history overflow"),
]


@pytest.mark.parametrize("failed_chunk", [1, 2])
@pytest.mark.parametrize("higher,lower", list(zip(_FATAL_STATUSES, _FATAL_STATUSES[1:])))
def test_each_chunk_checks_only_status_column_in_fatal_precedence(
    monkeypatch, failed_chunk, higher, lower,
):
    sentinel, error, message = higher
    seen = []
    validate = mps_kernel._validate_replay_status

    def check(status):
        assert status.device.type == "cpu"
        assert status.shape == (2,)
        seen.append(status.tolist())
        validate(status)

    monkeypatch.setattr(mps_kernel, "_validate_replay_status", check)
    statuses = [[lower[0], sentinel], [-9., -8.]]
    if failed_chunk == 2:
        statuses.insert(0, [-1., 0.])
    _, calls, run = _dispatch(monkeypatch, lambda chunk: statuses[chunk - 1], stop=5)
    with pytest.raises(error, match=message):
        run()
    assert len(calls) == failed_chunk
    assert seen == [[-1., 0.]] * (failed_chunk - 1) + [[lower[0], sentinel]]


def test_temporal_capacity_overflow_deferral_preserves_cancellation(monkeypatch):
    runner, calls, run = _dispatch(monkeypatch, [-6., -1.], stop=5)
    runner._defer_hsl_overflow = True

    def cancel_after_final_dispatch():
        if len(calls) == 2:
            raise InterruptedError("cancelled")

    runner.interrupt_check = cancel_after_final_dispatch
    with pytest.raises(InterruptedError, match="cancelled"):
        run()
    calls.clear()
    runner.interrupt_check = lambda: None
    with pytest.raises(mps_kernel.HslFactHistoryOverflow):
        run()
    assert len(calls) == 2


def _native():
    import passivbot_rust
    from rust_utils import verify_loaded_runtime_extension

    assert not getattr(passivbot_rust, "__is_stub__", False)
    verify_loaded_runtime_extension()
    return passivbot_rust


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Metal required")
@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("temporal", [False, True])
def test_metal_core_only_reuses_terminal_validation_and_returns_identical_bits(
    monkeypatch, strategy, temporal,
):
    from test_gpu_hsl_multicoin import make_proxy, raw

    _native()
    proxy = make_proxy("portfolio", strategy, enabled=False)
    proxy.profile_enabled = False
    runner = proxy.fused_runner
    runner.max_dispatch_candidate_bars = 512 if temporal else None
    candidates = [{}, {"long_entry_initial_qty_fraction": 0.03}]
    checked, decoded = [], []
    validate = mps_kernel._validate_replay_status
    decode = mps_kernel._decode_outputs

    def check(status):
        assert status.shape == (len(candidates),) and status.device.type == "cpu"
        checked.append(status)
        validate(status)

    def decode_full(*args, **kwargs):
        decoded.append(True)
        return decode(*args, **kwargs)

    monkeypatch.setattr(mps_kernel, "_validate_replay_status", check)
    monkeypatch.setattr(mps_kernel, "_decode_outputs", decode_full)
    _, full = raw(proxy, candidates)
    dispatches = runner._last_temporal_dispatch["dispatch_count"] if temporal else 1
    assert (dispatches > 1) == temporal
    assert len(checked) == dispatches
    assert decoded == [True] and "balance" in full

    checked.clear()
    _, core = raw(proxy, candidates, decode_outputs=False)
    assert len(checked) == dispatches
    assert decoded == [True]
    assert set(core) == {"core_observations"}
    assert torch.equal(
        full["core_observations"].cpu().view(torch.int32),
        core["core_observations"].cpu().view(torch.int32),
    )

    rows = proxy.evaluate(candidates)
    assert decoded == [True]
    proxy.profile_enabled = True
    assert proxy.evaluate(candidates) == rows
    assert decoded == [True, True]


def test_decimal_metadata_array_matches_legacy_tuples_exactly():
    from optimization.gpu.decimal import _tm_decimal_metadata

    native = _native()
    values = np.array([
        0.0, -0.0, 1.0, -0.044, 0.001, 1e-18, 1e-19, 1e18, 1e19,
        np.nan, np.inf, -np.inf, 1e-300, -1e300, 0.12345678901234567, 123_456_789.01234567,
    ])
    for operands in (values, values[::-2], values[:0]):
        expected = np.array(
            native.gpu_decimal_metadata_py(operands.tolist()), dtype=np.float32,
        ).reshape(-1, 4)
        actual = native.gpu_decimal_metadata_array_py(operands)
        assert actual.dtype == np.float32 and actual.flags.c_contiguous
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(
        _tm_decimal_metadata(values.reshape(2, -1)).reshape(-1, 4),
        native.gpu_decimal_metadata_array_py(values),
    )


def test_core_metric_dictionary_preserves_keys_types_nulls_and_pruning():
    from config.metrics import CORE_METRIC_DEFINITION_VERSION
    from test_gpu_core_metrics import _flat_packet

    native = _native()
    packet, fields = _flat_packet()
    packet = np.repeat(packet, 4, axis=0)
    # Begin one minute after midnight so the one-minute run has no daily close.
    packet[:, fields.index("realized_loss")] = [0, 1, np.inf, 2]
    packet[:, fields.index("realized_profit")] = [0, 0, 1, 4]
    packet[:, fields.index("liquidated")] = [0, 0, 0, 1]
    packet[:, fields.index("net_profit_long")] = np.nan
    names = ["short_net_profit_contribution_fraction", "loss_profit_ratio", "loss_profit_ratio"]
    rows = native.core_metrics_from_gpu_observations(packet, names, 60_000, 60_000, 120_000)
    metadata = {
        "actual_end_timestamp_ms": 120_000,
        "definition_version": CORE_METRIC_DEFINITION_VERSION,
        "equity_observation_count": 2,
        "fill_count": 0,
        "hsl_enabled": False,
        "hsl_execution_episode_count": 0,
        "hsl_trigger_count": 0,
        "intended_end_timestamp_ms": 120_000,
        "observation_interval_ms": 60_000,
        "start_timestamp_ms": 60_000,
        "year_days": 365.25,
    }
    statuses = [
        {"reason": "zero_over_zero", "status": "undefined"},
        {"status": "positive_infinity"},
        {"reason": "invalid_realized_cashflow", "status": "invalid"},
        None,
    ]
    for row, status in zip(rows, statuses, strict=True):
        expected_statuses = {
            "short_net_profit_contribution_fraction": {"reason": "invalid_side_pnl", "status": "invalid"},
        }
        if status is not None:
            expected_statuses["loss_profit_ratio"] = status
        expected = {
            "loss_profit_ratio": None if status is not None else 0.5,
            "short_net_profit_contribution_fraction": None,
            "metric_status": expected_statuses,
            "metric_metadata": metadata,
            "liquidated": status is None,
        }
        assert row == expected
        assert list(row) == list(expected)
        assert list(row["metric_metadata"]) == list(metadata)
        assert all(type(row[key]) is type(value) for key, value in expected.items())
        assert all(type(row["metric_metadata"][key]) is type(value) for key, value in metadata.items())

    packet[0, fields.index("equity_invalid")] = 1
    selected = native.core_metrics_from_gpu_observations(packet[:1], [
        "volatility_annual_fraction_strategy_equity",
        "position_held_max_days",
        "peak_recovery_max_days_strategy_equity",
        "cagr_fraction_strategy_equity_ew",
    ], 60_000, 60_000, 120_000, 42.0)[0]["metric_metadata"]
    assert selected == {
        **metadata,
        "daily_first_close_timestamp_ms": None,
        "daily_last_close_timestamp_ms": None,
        "daily_return_count": 0,
        "ew_half_life_days": 42.0,
        "holding_episode_count": 0,
        "peak_recovery_tail_censored": None,
    }


def test_core_metric_negative_infinity_has_no_reason_or_scalar():
    from test_gpu_core_metrics import _flat_packet

    packet, fields = _flat_packet()
    for name, value in {
        "end_step": 1440,
        "minute_count": 1441,
        "daily_first_step": 0,
        "daily_last_step": 1440,
        "daily_count": 1,
        "daily_mean": -0.01,
    }.items():
        packet[0, fields.index(name)] = value
    name = "sortino_ratio_strategy_equity"
    row = _native().core_metrics_from_gpu_observations(packet, [name], 0, 60_000, 86_400_000)[0]
    assert row[name] is None
    assert row["metric_status"] == {name: {"status": "negative_infinity"}}
