"""Open-tail EMA readiness with a bounded, incomplete bootstrap prefix."""

import math

import numpy as np
import pytest

from candlestick_manager import (
    CANDLE_DTYPE,
    GAP_REASON_FETCH_FAILED,
    ONE_MIN_MS,
    CandlestickManager,
)


def _bootstrap_manager(tmp_path, monkeypatch, *, gap_kind, exchange="hyperliquid", count=5_000):
    """Build synthetic history without any exchange or production-cache access."""
    latest_expected = 1_800_000_000_000
    last_cached = latest_expected - ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (latest_expected + ONE_MIN_MS) / 1000.0)
    cm = CandlestickManager(
        exchange=None,
        exchange_name=exchange,
        cache_dir=str(tmp_path / "caches"),
        archive_enabled=False,
    )
    symbol = "BOOTSTRAP/USDC:USDC"
    first = last_cached - (count - 1) * ONE_MIN_MS
    timestamps = np.arange(first, last_cached + ONE_MIN_MS, ONE_MIN_MS)
    if gap_kind == "required_prefix":
        timestamps = timestamps[-2_000:]
    gap_bounds = None
    if gap_kind in {"optional_internal", "required_internal"}:
        offset = 1_000 if gap_kind == "optional_internal" else 3_000
        gap_start = first + offset * ONE_MIN_MS
        gap_end = gap_start + 19 * ONE_MIN_MS
        timestamps = timestamps[(timestamps < gap_start) | (timestamps > gap_end)]
        gap_bounds = (gap_start, gap_end)
    closes = 100.0 + np.arange(timestamps.size) * 0.001
    rows = np.array(
        [
            (int(ts), close, close + 1.0, close - 1.0, close, 2.0)
            for ts, close in zip(timestamps, closes)
        ],
        dtype=CANDLE_DTYPE,
    )
    cm._persist_batch(
        symbol, rows, timeframe="1m", merge_cache=True, last_refresh_ms=last_cached
    )
    if gap_kind in {"optional_prefix", "required_prefix"}:
        gap_bounds = (
            latest_expected - 6_401 * ONE_MIN_MS,
            int(timestamps[0]) - ONE_MIN_MS,
        )
    if gap_bounds is not None:
        cm._add_known_gap(
            symbol, *gap_bounds, reason=GAP_REASON_FETCH_FAILED, retry_count=3
        )
    return cm, symbol, rows, latest_expected, last_cached


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [999, 3_199, 3_200])
@pytest.mark.parametrize("older_gap", [False, True])
async def test_weex_projection_requires_aligned_coverage_per_span(
    tmp_path, monkeypatch, count, older_gap
):
    cm, symbol, rows, end, anchor = _bootstrap_manager(
        tmp_path, monkeypatch, gap_kind="none", exchange="weex", count=count
    )
    if older_gap:
        # Only the optional history has metadata. The required leading shortage
        # is unmarked, as it can be after a truncated recent-candles response.
        cm._add_known_gap(
            symbol,
            end - 6_401 * ONE_MIN_MS,
            end - 4_000 * ONE_MIN_MS,
            reason=GAP_REASON_FETCH_FAILED,
            retry_count=3,
        )
    metrics = {"close": [100.0, 3_200.5], "qv": [3_200.5]}
    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        metrics,
        latest_expected_ts=end,
        last_cached_ts=anchor,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    assert math.isfinite(projected["close"][100.0])
    assert not cm._ema_cache.get(symbol)

    # Compare against an ordinary read after the identical flat minute arrives.
    price = float(rows[-1]["c"])
    real = np.array([(end, price, price, price, price, 0.0)], dtype=CANDLE_DTYPE)
    cm._persist_batch(symbol, real, timeframe="1m", merge_cache=True, last_refresh_ms=end)
    ordinary = await cm.get_latest_ema_metric_spans(symbol, metrics, allow_remote_fetch=False)
    for metric, spans in metrics.items():
        for span in spans:
            if count + 1 >= math.ceil(span):
                assert math.isfinite(ordinary[metric][span])
                assert projected[metric][span] == pytest.approx(ordinary[metric][span])
            else:
                assert math.isnan(ordinary[metric][span])
                assert math.isnan(projected[metric][span])


@pytest.mark.asyncio
@pytest.mark.parametrize("clock_advance", [0, 1])
async def test_open_tail_budget_uses_captured_cutoff_across_rollover(
    tmp_path, monkeypatch, clock_advance
):
    cm, symbol, rows, _, anchor = _bootstrap_manager(
        tmp_path, monkeypatch, gap_kind="none", exchange="bybit", count=49
    )
    end = anchor + 2 * ONE_MIN_MS
    # The caller captured the same two-minute tail in both cases. Processing
    # another symbol first can move the clock past the next minute boundary.
    now = end + (1 + clock_advance) * ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: now / 1000.0)
    metrics = {"close": [20.0], "qv": [20.0]}
    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        metrics,
        latest_expected_ts=end,
        last_cached_ts=anchor,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    assert math.isfinite(projected["close"][20.0])
    assert not cm._synthetic_timestamps.get(symbol)
    assert int(cm._cache[symbol][-1]["ts"]) == anchor
    # A true tail uses flat closes and zero volume, even at the later clock.
    close = rows[-1]["c"]
    flat = np.array(
        [(ts, close, close, close, close, 0.0) for ts in (end - ONE_MIN_MS, end)],
        dtype=CANDLE_DTYPE,
    )
    cm._persist_batch(symbol, flat, timeframe="1m", merge_cache=True, last_refresh_ms=end)
    monkeypatch.setattr("time.time", lambda: (end + ONE_MIN_MS) / 1000.0)
    ordinary = await cm.get_latest_ema_metric_spans(symbol, metrics, allow_remote_fetch=False)
    for metric in metrics:
        assert projected[metric][20.0] == pytest.approx(ordinary[metric][20.0])


@pytest.mark.asyncio
async def test_late_row_turns_part_of_projected_tail_into_internal_gap(tmp_path, monkeypatch):
    cm, symbol, rows, _, anchor = _bootstrap_manager(
        tmp_path, monkeypatch, gap_kind="none", count=80
    )
    # A newer row arrives after the caller recorded the anchor. Two missing
    # minutes are now internal. Only the final minute is still an open tail.
    end = anchor + 4 * ONE_MIN_MS
    monkeypatch.setattr("time.time", lambda: (end + ONE_MIN_MS) / 1000.0)
    late = rows[-1:].copy()
    late["ts"] = end - ONE_MIN_MS
    cm._persist_batch(symbol, late, timeframe="1m", merge_cache=True, last_refresh_ms=end)
    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"close": [20.0, 40.0]},
        latest_expected_ts=end,
        last_cached_ts=anchor,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    assert math.isnan(projected["close"][20.0])
    assert math.isfinite(projected["close"][40.0])


@pytest.mark.asyncio
async def test_required_gap_for_long_metric_preserves_short_projection(tmp_path, monkeypatch):
    cm, symbol, _, end, anchor = _bootstrap_manager(
        tmp_path, monkeypatch, gap_kind="required_internal"
    )
    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        {"qv": [3_200.5], "close": [100.0]},
        latest_expected_ts=end,
        last_cached_ts=anchor,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    assert math.isnan(projected["qv"][3_200.5])
    assert math.isfinite(projected["close"][100.0])


@pytest.mark.asyncio
@pytest.mark.parametrize("gap_kind", ["none", "optional_prefix", "optional_internal"])
async def test_open_tail_uses_available_bootstrap_without_requiring_two_spans(
    tmp_path, monkeypatch, gap_kind
):
    """A valid long EMA stays available across rollover with only 5,000 rows."""
    cm, symbol, rows, latest_expected, last_cached = _bootstrap_manager(
        tmp_path, monkeypatch, gap_kind=gap_kind
    )
    spans = [3_000.0, 3_200.5]
    metrics = {"close": spans, "qv": spans}
    monkeypatch.setattr(
        "time.time", lambda: (last_cached + ONE_MIN_MS + 10_000) / 1000.0
    )
    ordinary = await cm.get_latest_ema_metric_spans(
        symbol, metrics, allow_remote_fetch=False
    )
    assert all(
        math.isfinite(value)
        for values in ordinary.values()
        for value in values.values()
    )
    cache_before = dict(cm._ema_cache[symbol])
    inputs_before = {key: value.copy() for key, value in cm._ema_inputs[symbol].items()}

    monkeypatch.setattr("time.time", lambda: (latest_expected + ONE_MIN_MS) / 1000.0)
    projected = await cm.get_projected_open_tail_ema_metrics(
        symbol,
        metrics,
        latest_expected_ts=latest_expected,
        last_cached_ts=last_cached,
        max_tail_gap_ms=10 * ONE_MIN_MS,
    )
    for span in spans:
        alpha = 2.0 / (span + 1.0)
        assert projected["close"][span] == pytest.approx(
            (1.0 - alpha) * ordinary["close"][span] + alpha * float(rows[-1]["c"])
        )
        assert projected["qv"][span] == pytest.approx(
            (1.0 - alpha) * ordinary["qv"][span]
        )
    assert cm._ema_cache[symbol] == cache_before
    assert all(
        np.array_equal(cm._ema_inputs[symbol][key], value)
        for key, value in inputs_before.items()
    )
    assert latest_expected not in cm._synthetic_timestamps.get(symbol, set())
    assert int(cm._cache[symbol][-1]["ts"]) == last_cached

    # A late authoritative candle must replace the temporary flat/no-trade row.
    real_close = float(rows[-1]["c"]) + 5.0
    real = np.array(
        [
            (
                latest_expected,
                real_close,
                real_close + 1,
                real_close - 1,
                real_close,
                2.0,
            )
        ],
        dtype=CANDLE_DTYPE,
    )
    cm._persist_batch(
        symbol, real, timeframe="1m", merge_cache=True, last_refresh_ms=latest_expected
    )
    recovered = await cm.get_latest_ema_metric_spans(
        symbol, metrics, allow_remote_fetch=False
    )
    assert all(
        math.isfinite(value)
        for values in recovered.values()
        for value in values.values()
    )
    assert all(recovered["close"][span] > projected["close"][span] for span in spans)


@pytest.mark.asyncio
@pytest.mark.parametrize("gap_kind", ["required_prefix", "required_internal"])
async def test_open_tail_still_rejects_unknown_gaps_in_required_span(
    tmp_path, monkeypatch, gap_kind
):
    """Ignoring optional bootstrap history must not invent required EMA inputs."""
    cm, symbol, _rows, latest_expected, last_cached = _bootstrap_manager(
        tmp_path, monkeypatch, gap_kind=gap_kind
    )
    with pytest.raises(RuntimeError, match="unverified internal candle gap"):
        await cm.get_projected_open_tail_ema_metrics(
            symbol,
            {"close": [3_200.5]},
            latest_expected_ts=latest_expected,
            last_cached_ts=last_cached,
            max_tail_gap_ms=10 * ONE_MIN_MS,
        )
