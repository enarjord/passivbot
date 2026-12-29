"""Real native retention checks; run only against a source-verified extension."""

import json
import struct

import pytest

import passivbot_rust as pbr


@pytest.fixture(scope="module", autouse=True)
def verified_native_runtime():
    if getattr(pbr, "__is_stub__", False):
        pytest.skip("requires the source-verified Rust extension")
    from rust_utils import verify_loaded_runtime_extension
    verify_loaded_runtime_extension()


MINUTE = 60_000
HORIZON = 3 * MINUTE


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def facts(minute, *, start=None, slots=1, size=1.0, mark=90.0):
    now = minute * MINUTE + 1
    if start is None:
        start = max(0, now - HORIZON)
    return {
        "snapshot": {
            "now": now, "start": start, "balance": 1000.0, "balance_at": now,
            "config_at": now, "max_current_age_ms": MINUTE, "mode": "coin",
            "pside": "long", "symbol": "A",
            "pairs": [{
                "symbol": "A", "position": {
                    "size": size, "basis": 100.0 if size else 0.0, "mark": mark,
                    "multiplier": 1.0, "inverse": False, "pside": "long",
                },
                "position_at": now, "mark_at": now, "fills_started_at": None,
                "fills_at": None, "prices_at": now, "prices": {
                    str(at * MINUTE): mark for at in range(minute + 1)
                    if at * MINUTE >= start
                },
                "fills": [], "revisions": [0, 0, 0, 0], "fills_position_anchor": None,
            }],
        },
        "slots": slots, "scale_budget_with_excess_allowance": False,
        "exposure_budget": None, "memory_ema_span_minutes": 7.0,
        "drawdown_fraction_ema_span_minutes": 1.0, "drawdown_threshold_fraction": 0.001,
        "cooldown_ms": HORIZON,
        "budget_observations": [{
            "timestamp": 0, "order": -1, "balance": 1000.0, "slots": slots,
            "scale_budget_with_excess_allowance": False,
            "exposure_budget": None, "estimated": True,
        }],
    }


def evaluate(replay, value):
    return json.loads(replay.evaluate(json.dumps(value, allow_nan=False)))


def test_long_active_episode_matches_independent_f32_decay_and_bounded_counts():
    replay = pbr.HslV9Replay()
    expected = f32(10.0)
    # Establish the actually observed exposed seed in minute zero. Historical
    # marks before a first account observation do not prove earlier exposure.
    initial = evaluate(replay, facts(0))
    assert initial["risk"]["drawdown_memory_usd"] == expected
    boundary = None
    for minute in range(1, 81):
        value = facts(minute)
        expected = f32(expected * f32(0.75))
        output = evaluate(replay, value)
        assert output["risk"]["drawdown_memory_usd"] == expected
        assert output["continuity"]["bootstrap_origin_ms"] == 0
        assert output["continuity"]["reconstruction"] == "bounded_bootstrap"
        before = replay.cache_info()
        # Only a new checkpoint invalidates this sequence's cursor. The
        # baseline at the cutoff is already part of the boundary state.
        pruned = output["continuity"]["boundary_at_ms"] != boundary
        boundary = output["continuity"]["boundary_at_ms"]
        assert evaluate(replay, value) == output
        work = before["committed_events"] - 1 if pruned else 0
        after = replay.cache_info()
        assert after["advanced_events"] == before["advanced_events"] + work
        assert after["rebuilds"] == before["rebuilds"] + int(pruned)
        assert evaluate(replay, value) == output
        assert replay.cache_info() == after
        if minute % 7 == 0:
            replay.clear_derived_cache()
            assert evaluate(replay, value) == output
        counts = replay.cache_info()
        assert counts["retained_prices"] <= 8
        assert counts["retained_positions"] <= 8
        assert counts["retained_position_clocks"] <= 8
        assert counts["committed_events"] <= 20
        assert counts["retained_events"] <= 4
        assert counts["retained_budgets"] <= 1
    assert output["continuity"]["boundary_at_ms"] is not None


def test_discarded_prefix_reconstruction_is_visible_and_current_loss_has_no_warmup():
    replay = pbr.HslV9Replay()
    for minute in range(1, 18):
        evaluate(replay, facts(minute))
    old = facts(17)
    boundary = evaluate(replay, old)["continuity"]["boundary_at_ms"]
    old["snapshot"]["start"] = boundary - MINUTE
    old["snapshot"]["pairs"][0]["prices"] = {}
    old["drawdown_fraction_ema_span_minutes"] = 1_000_000.0
    output = evaluate(replay, old)
    assert output["continuity"]["reconstruction"] == "policy_changed_beyond_retained_support"
    assert output["continuity"]["boundary_at_ms"] is None
    assert output["continuity"]["bootstrap_origin_ms"] == boundary - MINUTE
    assert output["risk"]["drawdown_memory_usd"] > 0
    assert output["risk"]["signal_ema_fraction"] >= output["risk"]["signal_raw_fraction"]
    assert output["risk"]["action"] == "panic"
    assert "unknown_prefix_current_basis_seed" in output["reasons"]


def test_compacted_fill_below_request_start_is_clipped_but_requested_correction_rebuilds():
    replay = pbr.HslV9Replay()
    fill_at = 3 * MINUTE - 1
    fill = {
        "identity": "boundary-close", "timestamp": fill_at, "delta": -0.25,
        "price": 100.0, "realized": -7.0, "fee": 0.0, "sequence": 0, "revision": 0,
    }
    for minute in range(1, 8):
        value = facts(minute, size=0.75 if minute >= 3 else 1.0)
        if value["snapshot"]["start"] <= fill_at <= value["snapshot"]["now"]:
            value["snapshot"]["pairs"][0]["fills"] = [fill]
        output = evaluate(replay, value)
    assert output["continuity"]["boundary_at_ms"] == fill_at
    assert value["snapshot"]["start"] > fill_at
    # Re-establish the cursor after pruning, then verify the clipped
    # transport row cannot invalidate it or affect risk.
    assert evaluate(replay, value) == output
    before = replay.cache_info()["advanced_events"]

    # The native API clips transport rows outside the requested cohort. An
    # execution already summarized at the boundary must not debit risk again.
    value["snapshot"]["pairs"][0]["fills"] = [fill]
    assert evaluate(replay, value) == output
    assert replay.cache_info()["advanced_events"] == before
    replay.clear_derived_cache()
    assert evaluate(replay, value) == output

    value["snapshot"]["start"] = fill_at
    status = evaluate(replay, value)["continuity"]
    assert status["reconstruction"] == "request_before_retained_support"
    assert status["bootstrap_origin_ms"] == fill_at
    assert status["boundary_at_ms"] is None


def test_native_initializer_status_distinguishes_inactive_then_ready():
    replay = pbr.HslV9Replay()
    output = evaluate(replay, facts(1, slots=0, size=0.0))
    assert not output["continuity"]["initialized"]
    assert replay.cache_info()["initialized"] == 0
    ready = facts(2, start=MINUTE)
    output = evaluate(replay, ready)
    assert output["continuity"]["initialized"]
    assert output["continuity"]["bootstrap_origin_ms"] == MINUTE
    assert output["continuity"]["bootstrap_observed_ms"] == 2 * MINUTE + 1


def test_failed_reconstruction_does_not_replace_retained_initializer_or_boundary():
    replay = pbr.HslV9Replay()
    for minute in range(1, 18):
        evaluate(replay, facts(minute))
    current = facts(17)
    before = evaluate(replay, current)
    counts = replay.cache_info()
    malformed = facts(17, start=0)
    malformed["snapshot"]["pairs"][0]["position"]["basis"] = -1.0
    with pytest.raises(ValueError):
        evaluate(replay, malformed)
    assert replay.cache_info() == counts
    assert evaluate(replay, current) == before


@pytest.mark.parametrize("portfolio", [False, True])
def test_moving_grids_match_full_replay_across_corrections_and_checkpoints(portfolio):
    replay, reference = pbr.HslV9Replay(), pbr.HslV9Replay()
    for minute in range(1, 25):
        for offset in (500, 1500, 2500):
            now = minute * MINUTE + offset
            start = max(0, now - HORIZON)
            value = facts(minute, start=start, mark=90.0 + offset / 100)
            snapshot = value["snapshot"]
            snapshot.update(now=now, balance_at=now - 100, config_at=now)
            if portfolio:
                snapshot.update(mode="portfolio", pside=None, symbol=None)
                if minute >= 3 and minute != 10:
                    second = facts(minute)["snapshot"]["pairs"][0]
                    second["symbol"] = "B"
                    snapshot["pairs"].append(second)
            grids = []
            for index, pair in enumerate(snapshot["pairs"]):
                pair.update(prices={}, position_at=now - 200, mark_at=now - 10, prices_at=now)
                rows = [
                    (t, 1, 100.0, 120.0, 70.0, 90.0 + index + (t // MINUTE) % 4, now)
                    for t in range(max(0, minute - 4) * MINUTE, minute * MINUTE, MINUTE)
                ]
                if minute % 5 == 0 and offset == 1500:
                    rows[-2] = (
                        (minute - 2) * MINUTE, 1, 100.0, 120.0, 70.0, 75.0, now
                    )
                if minute == 13 and offset == 2500:
                    value["invalidated_price_symbols"] = ["A"]
                    rows = []
                grids.append(pbr.HslCandleSource(rows).project(start, now, 0)[0])
            metadata = json.dumps(value, allow_nan=False)
            reference.clear_derived_cache()
            assert replay.evaluate_grids(metadata, grids) == reference.evaluate_grids(metadata, grids)
            for key, count in replay.cache_info().items():
                if key not in {"advanced_events", "rebuilds"}:
                    assert count == reference.cache_info()[key]
