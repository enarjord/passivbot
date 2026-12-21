from copy import deepcopy
import math

import numpy as np
import pytest

import candlestick_manager as candles
from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS


@pytest.fixture
def cm(tmp_path, monkeypatch):
    # This suite exercises the independent Python arithmetic/cache contract.
    monkeypatch.setattr(candles, "_RUST_EMA_LAST", None)
    monkeypatch.setattr(candles, "_RUST_LOG_RANGE_STATE", None)
    return CandlestickManager(exchange=None, exchange_name="test", cache_dir=str(tmp_path))


def rows(values, *, period=ONE_MIN_MS, start=ONE_MIN_MS):
    return np.array([(start + i * period, value, value, value, value, 1.0)
                     for i, value in enumerate(values)], dtype=CANDLE_DTYPE)


def value(cm, arr, *, span=3.0, metric="close", period=ONE_MIN_MS, commit=True):
    return cm._ema_from_completed_window("COIN", (metric, span, str(period)), arr,
                                         span, int(arr[-1]["ts"]), 100, commit=commit)


def test_normalized_short_bootstrap_then_scalar_suffix_once(cm):
    first = rows([2.0, 4.0])
    assert value(cm, first) == pytest.approx(10.0 / 3.0)
    following = rows([2.0, 4.0, 8.0])
    assert value(cm, following) == pytest.approx(17.0 / 3.0)
    assert value(cm, following) == pytest.approx(17.0 / 3.0)
    assert cm._ema(following["c"], 3.0) == pytest.approx(6.0)


@pytest.mark.parametrize("span", [0.5, 1.0, 2.25, 3.0, 10.75])
def test_bootstrap_caps_history_and_preserves_fractional_span(cm, span):
    data = np.arange(1.0, 100.0)
    tail = data[-max(1, math.ceil(2.0 * span)):]
    decay = 1.0 - min(1.0, 2.0 / (span + 1.0))
    weights = decay ** np.arange(len(tail) - 1, -1, -1)
    assert cm._ema(data, span) == pytest.approx(float(np.sum(weights * tail) / weights.sum()))
    assert cm._ema(np.asarray([2.0]), span) == 2.0


def test_correction_removal_and_changed_span_rebootstrap(cm):
    original = rows([2.0, 4.0, 8.0])
    value(cm, original[:2])
    assert value(cm, original) == pytest.approx(17.0 / 3.0)
    corrected = rows([3.0, 4.0, 8.0])
    assert value(cm, corrected) == pytest.approx(cm._ema(corrected["c"], 3.0))
    removed = corrected[1:]
    assert value(cm, removed) == pytest.approx(cm._ema(removed["c"], 3.0))
    assert value(cm, original, span=2.25) == pytest.approx(cm._ema(original["c"], 2.25))


def test_preview_is_cloned_and_does_not_advance_committed_state(cm):
    value(cm, rows([2.0, 4.0]))
    saved = deepcopy(cm._ema_cache)
    source = cm._ema_inputs["COIN"][("close", 3.0, str(ONE_MIN_MS))].copy()
    assert value(cm, rows([2.0, 4.0, 8.0]), commit=False) == pytest.approx(17.0 / 3.0)
    assert cm._ema_cache == saved
    np.testing.assert_array_equal(cm._ema_inputs["COIN"][("close", 3.0, str(ONE_MIN_MS))], source)
    assert value(cm, rows([2.0, 4.0, 10.0])) == pytest.approx(20.0 / 3.0)


def test_restart_uses_declared_available_history_approximation(cm, tmp_path):
    data = rows([2.0, 4.0, 8.0])
    value(cm, data[:2])
    running = value(cm, data)
    fresh = CandlestickManager(exchange=None, exchange_name="test", cache_dir=str(tmp_path / "restart"))
    restarted = value(fresh, data)
    assert running == pytest.approx(17.0 / 3.0)
    assert restarted == pytest.approx(6.0)
    assert value(fresh, data) == restarted


def test_persisted_append_retains_prior_but_old_correction_invalidates(cm, monkeypatch):
    data = rows([2.0, 4.0])
    cm._cache["COIN"] = data.copy()
    value(cm, data)
    monkeypatch.setattr(cm, "_save_range_incremental", lambda *args, **kwargs: None)
    appended = rows([2.0, 4.0, 8.0])
    cm._persist_batch("COIN", appended[-1:], merge_cache=True)
    assert "COIN" in cm._ema_cache
    assert value(cm, appended) == pytest.approx(17.0 / 3.0)
    cm._persist_batch("COIN", rows([3.0]), merge_cache=True)
    assert "COIN" not in cm._ema_cache
    assert "COIN" not in cm._ema_inputs


def test_shared_index_correction_invalidates_processed_history(cm, tmp_path):
    data = rows([2.0, 4.0])
    cm._persist_batch("COIN", data, merge_cache=True)
    value(cm, data)
    writer = CandlestickManager(exchange=None, exchange_name="test", cache_dir=str(tmp_path))
    writer._persist_batch("COIN", rows([3.0]), merge_cache=True)
    cm._ensure_symbol_index("COIN")
    assert "COIN" not in cm._ema_cache
    assert "COIN" not in cm._ema_inputs


def test_shared_metadata_refresh_preserves_committed_ema(cm, tmp_path):
    data = rows([2.0, 4.0])
    cm._persist_batch("COIN", data, merge_cache=True)
    value(cm, data)
    saved = deepcopy(cm._ema_cache)
    writer = CandlestickManager(exchange=None, exchange_name="test", cache_dir=str(tmp_path))
    index = writer._ensure_symbol_index("COIN")
    index["meta"]["last_refresh_ms"] = 123456
    writer._save_index("COIN")
    cm._ensure_symbol_index("COIN")
    assert cm._ema_cache == saved


@pytest.mark.asyncio
async def test_latest_reader_keeps_scalar_across_append_and_ttl_expiry(cm, monkeypatch):
    data = rows([2.0, 4.0, 8.0])
    now = [int(data[1]["ts"]) + ONE_MIN_MS]
    monkeypatch.setattr(cm, "_now_ms", lambda: now[0])
    async def read(symbol, *, start_ts, end_ts, **kwargs):
        return data[(data["ts"] >= start_ts) & (data["ts"] <= end_ts)].copy()
    monkeypatch.setattr(cm, "get_candles", read)
    assert await cm.get_latest_ema_close("COIN", 3.0, max_age_ms=1) == pytest.approx(10.0 / 3.0)
    now[0] += ONE_MIN_MS
    assert await cm.get_latest_ema_close("COIN", 3.0, max_age_ms=1) == pytest.approx(17.0 / 3.0)
    now[0] += 10
    assert await cm.get_latest_ema_close("COIN", 3.0, max_age_ms=1) == pytest.approx(17.0 / 3.0)


@pytest.mark.asyncio
async def test_hourly_reader_uses_completed_buckets_and_one_span_readiness(cm, monkeypatch):
    hour = 60 * ONE_MIN_MS
    data = rows([2.0, 4.0, 8.0, 100.0], period=hour, start=0)
    now = [3 * hour + 10 * ONE_MIN_MS]
    monkeypatch.setattr(cm, "_now_ms", lambda: now[0])
    async def read(symbol, *, start_ts, end_ts, **kwargs):
        return data[(data["ts"] >= start_ts) & (data["ts"] <= end_ts)].copy()
    monkeypatch.setattr(cm, "get_candles", read)
    assert await cm.get_latest_ema_volume("COIN", 3.0, timeframe="1h") == 1.0
    assert await cm.get_latest_ema_close("COIN", 3.0, timeframe="1h") == pytest.approx(6.0)
    now[0] = 4 * hour + 10 * ONE_MIN_MS
    assert await cm.get_latest_ema_close("COIN", 3.0, timeframe="1h") == pytest.approx(53.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("period,timeframe", [(ONE_MIN_MS, "1m"), (60 * ONE_MIN_MS, "1h")])
async def test_incremental_log_range_and_series_match_closed_form(cm, monkeypatch, period, timeframe):
    from unittest.mock import AsyncMock

    span = 2600.0
    alpha = 2 / (span + 1)
    data = rows([1, 1, 1, 1], period=period)
    data["h"] = [1, 4, 2, 8]
    ranges = np.log(data["h"].astype(float))
    expected = []
    for n in range(1, 5):
        weights = (1 - alpha) ** np.arange(n - 1, -1, -1)
        expected.append(alpha * (weights @ ranges[:n]) / (1 - (1 - alpha) ** n))
        if n >= 2:
            arr = data[:n]
            assert value(cm, arr, span=span, metric="log_range", period=period) == pytest.approx(expected[-1])
            monkeypatch.setattr(cm, "get_candles", AsyncMock(return_value=arr))
            series = await cm.get_ema_log_range_series("COIN", span, timeframe=timeframe)
            np.testing.assert_allclose(series["ema"], expected, rtol=1e-6)


@pytest.mark.parametrize("period", [ONE_MIN_MS, 60 * ONE_MIN_MS])
def test_native_log_range_matches_python_state_across_suffixes_and_corrections(
    tmp_path, monkeypatch, period
):
    import passivbot_rust as pbr
    from rust_utils import verify_loaded_runtime_extension

    if getattr(pbr, "__is_stub__", False):
        pytest.skip("current native Rust EMA required")
    verify_loaded_runtime_extension()
    native = candles._RUST_LOG_RANGE_STATE
    assert native is pbr.log_range_ema_state
    sizes = []

    def observe(samples, *args):
        sizes.append(len(samples))
        return native(samples, *args)

    reference, actual = [
        CandlestickManager(exchange=None, exchange_name="test", cache_dir=str(tmp_path / name))
        for name in ("python", "native")
    ]
    span = 64.25
    key = ("log_range", span, str(period))
    arr = rows(np.ones(97), period=period, start=period)
    series = np.linspace(0.0, 0.1, 194)[::2]
    series[[4, 22, 42]] = [np.nan, np.inf, -np.inf]
    synthetic = {8 * period, 61 * period}

    def compare(n, commit=True):
        before = deepcopy(actual._ema_bias_state)
        results = []
        for manager, implementation in [(reference, None), (actual, observe)]:
            monkeypatch.setattr(candles, "_RUST_LOG_RANGE_STATE", implementation)
            results.append(manager._ema_from_completed_window(
                "COIN", key, arr[:n], span, n * period, 100,
                values=series[:n], commit=commit, synthesized_ts=synthetic,
            ))
        assert results[0] == results[1]
        assert actual._ema_bias_state == reference._ema_bias_state
        if not commit:
            assert actual._ema_bias_state == before

    compare(15)
    compare(31)
    compare(68)
    compare(96, commit=False)
    compare(96)
    compare(97)
    compare(97)
    arr["h"][10] = 2.0
    series[10] = math.log(2.0)
    compare(97)
    assert sizes == [16, 37, 28, 28, 97]


@pytest.mark.asyncio
async def test_forager_log_range_uses_ordinary_recurrence_separate_from_strategy(cm, monkeypatch):
    span = 10.0
    alpha = 2.0 / (span + 1.0)
    data = rows([1, 1, 1, 1], period=ONE_MIN_MS)
    data["h"] = [1.0, 4.0, 2.0, 8.0]
    ranges = np.log(data["h"].astype(float))
    now = [int(data[1]["ts"]) + ONE_MIN_MS]
    monkeypatch.setattr(cm, "_now_ms", lambda: now[0])

    async def read(symbol, *, start_ts, end_ts, **kwargs):
        return data[(data["ts"] >= start_ts) & (data["ts"] <= end_ts)].copy()

    monkeypatch.setattr(cm, "get_candles", read)
    # First 2 bars bootstrap both; on bar 3 Forager advances with ordinary scalar
    # recurrence (matching CPU/Metal) while strategy keeps bias-corrected (num, den).
    forager_boot = await cm.get_latest_ema_forager_log_range("COIN", span, max_age_ms=1)
    strategy_boot = await cm.get_latest_ema_log_range("COIN", span, max_age_ms=1)
    assert forager_boot == pytest.approx(strategy_boot)

    now[0] = int(data[2]["ts"]) + ONE_MIN_MS
    forager_next = await cm.get_latest_ema_forager_log_range("COIN", span, max_age_ms=1)
    strategy_next = await cm.get_latest_ema_log_range("COIN", span, max_age_ms=1)
    expected_forager = (1.0 - alpha) * forager_boot + alpha * ranges[2]
    weights = (1.0 - alpha) ** np.arange(2, -1, -1)
    expected_strategy = alpha * (weights @ ranges[:3]) / (1.0 - (1.0 - alpha) ** 3)
    assert forager_next == pytest.approx(expected_forager)
    assert strategy_next == pytest.approx(expected_strategy)
    assert forager_next != pytest.approx(strategy_next)


@pytest.mark.asyncio
async def test_held_hour_preview_matches_native_without_committing(cm, monkeypatch):
    hour = 60 * ONE_MIN_MS
    now = [5 * hour + 20_000]
    monkeypatch.setattr(cm, "_now_ms", lambda: now[0])
    native = rows([1, 1, 1, 1], period=hour, start=0)
    native["h"] = [2, 3, 4, 5]
    minutes = rows([1] * 61, start=4 * hour)
    minutes["h"][5] = 9
    minutes["h"][-1] = 100  # forming hour must be ignored
    cm._cache["COIN"] = minutes

    async def read(symbol, **kwargs):
        return native.copy()

    monkeypatch.setattr(cm, "get_candles", read)
    observed = {}

    async def get(**kwargs):
        result = await cm.get_latest_ema_metric_spans(
            "COIN", {"log_range": [3.0]}, timeframe="1h", **kwargs
        )
        return result["log_range"][3.0]

    assert math.isnan(await get())
    preview = await get(held_hour_rollups=observed)
    assert math.isfinite(preview)
    assert observed == {"COIN": (4 * hour, 20_000)}
    assert "COIN" not in cm._ema_cache
    assert "COIN" not in cm._ema_inputs
    assert not cm._ema_bias_state
    assert preview == await get(held_hour_rollups={})
    native = np.append(native, rows([1], period=hour, start=4 * hour))
    native["h"][-1] = 9
    observed.clear()
    assert await get(held_hour_rollups=observed) == pytest.approx(preview)
    assert observed == {}
    assert cm._ema_cache["COIN"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing", "synthetic", "invalid", "late", "history", "cache_only"])
async def test_held_hour_preview_needs_complete_proven_inputs(cm, monkeypatch, case):
    hour = 60 * ONE_MIN_MS
    age = 120_000 if case == "late" else 10_000
    monkeypatch.setattr(cm, "_now_ms", lambda: 5 * hour + age)
    minutes = rows([1] * 60, start=4 * hour)
    if case == "synthetic":
        cm._synthetic_timestamps["COIN"] = {4 * hour + ONE_MIN_MS}
    if case == "invalid":
        minutes["l"][2] = 0
    cm._cache["COIN"] = np.delete(minutes, 4) if case == "missing" else minutes

    async def read(symbol, **kwargs):
        return rows([1] if case == "history" else [1, 1, 1], start=3 * hour if case == "history" else hour, period=hour)

    monkeypatch.setattr(cm, "get_candles", read)
    observed = {}
    result = await cm.get_latest_ema_metric_spans(
        "COIN", {"log_range": [3.0]}, timeframe="1h",
        held_hour_rollups=observed, allow_remote_fetch=case != "cache_only",
    )
    assert math.isnan(result["log_range"][3.0])
    assert not observed
