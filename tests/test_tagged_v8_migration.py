"""Migration behavior for defaults and stop policies from the actual v8 tags."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess

import hjson
import pytest

from config import prepare_config
from config.migrations.released_v8 import get_released_v8_defaults
from config.migrations.v9 import migrate_v8_to_v9
from tools.migrate_config_v9 import main, migrate


def sparse(version="v8.1.0"):
    return {
        "config_version": version,
        "bot": {"long": {}, "short": {}},
        "live": {"hsl_signal_mode": "coin"},
        "backtest": {},
        "optimize": {"scoring": [], "limits": []},
    }


@pytest.mark.parametrize("version,positions,repair,unstuck,initial,span,count_bounds", [
    ("v8.0.0", 5, True, 0.105, 0.0727, 120.0, [4, 12, 1]),
    ("v8.1.0", 7, False, 0.041, 0.0081, 790.0, [7, 7, 1]),
    ("v8.2.0", 7, False, 0.041, 0.0081, 790.0, [7, 7, 1]),
    ("v8.3.0", 7, False, 0.041, 0.0081, 790.0, [7, 7, 1]),
    ("v8.4.0", 7, False, 0.041, 0.0081, 790.0, [7, 7, 1]),
    ("v8.5.0", 7, False, 0.041, 0.0081, 790.0, [7, 7, 1]),
    ("v8.6.0", 7, False, 0.041, 0.0081, 790.0, [7, 7, 1]),
])
def test_sparse_config_uses_its_source_trading_defaults_and_domains(
    version, positions, repair, unstuck, initial, span, count_bounds,
):
    source = sparse(version)
    before = deepcopy(source)
    result = migrate(source, memory_span_minutes=123.5)
    prepared = prepare_config(result.config, verbose=False)
    assert source == before
    long = prepared["bot"]["long"]
    assert long["risk"]["max_positions"] == positions
    assert long["risk"]["total_exposure_enforcer"]["enabled"] is repair
    assert long["risk"]["unstuck"]["enabled"] is True
    assert "close_fraction" not in long["risk"]["unstuck"]
    assert any(row["old"] == unstuck and "retired quantity sizing" in row["reason"]
               for row in result.changes)
    assert long["risk"]["unstuck"]["ema_span_0_minutes"] == span
    for side in ("long", "short"):
        cooldown = prepared["bot"][side]["entry_cooldown"]
        assert cooldown["weights_minutes"] == {
            "adverse_directionality": 0.0, "exposure_ratio": 0.0,
        }
        assert cooldown["min_duration_minutes"] == 0.0
        assert cooldown["max_duration_minutes"] is None
        forager = prepared["bot"][side]["forager"]
        assert forager["score_weights"]["rms_directionality"] == 0.0
        assert forager["rms_directionality_ema_span_minutes"] == 60.0
    assert prepared["backtest"]["start_date"] == "2021-04-20"
    assert prepared["backtest"]["ew_half_life_days"] == 180.0
    assert prepared["backtest"]["limit_order_fill_buffer_fraction"] == 0.0
    assert prepared["backtest"]["scenarios"] == []
    assert prepared["optimize"]["iters"] == 200000
    assert prepared["optimize"]["population_size"] is None
    assert prepared["optimize"]["round_to_n_significant_digits"] == 3
    entry = long["strategy"]["trailing_martingale"]["entry"]
    assert entry["initial_qty_fraction"] == initial
    assert entry["ema_span_0_minutes"] == span
    assert prepared["optimize"]["bounds"]["long"]["risk"]["max_positions"] == count_bounds
    short_spans = prepared["optimize"]["bounds"]["short"]["strategy"]["trailing_martingale"]["entry"]
    assert short_spans["ema_span_0_minutes"] == [100, 2880 if version == "v8.0.0" else 1440, 10]
    if version != "v8.6.0":
        frozen = get_released_v8_defaults(schema_version=version)
        assert frozen["config_version"] == version
        assert frozen["bot"]["long"]["hsl"]["restart_after_red_policy"] == "threshold"


def test_sparse_migration_keeps_previous_optimizer_metric_fallbacks():
    source = sparse("v8.6.0")
    source["optimize"] = {}
    migrated = migrate(source, memory_span_minutes=123.5).config
    assert migrated["optimize"]["scoring"] == [
        {"goal": "max", "metric": "cagr_fraction_strategy_equity"},
        {"goal": "min", "metric": "ulcer_index_fraction_strategy_equity"},
    ]
    assert migrated["optimize"]["limits"] == [
        {"enabled": True, "metric": "drawdown_max_fraction_strategy_equity",
         "penalize_if": "greater_than", "reducer": "mean", "value": 0.8},
        {"enabled": True, "metric": "backtest_completion_fraction",
         "penalize_if": "less_than", "value": 0.99},
    ]


@pytest.mark.parametrize("version", ["v8.7.0", "v8.99.0"])
def test_unverified_schema_fails_before_opening_overrides(version):
    source = sparse(version)
    source["coin_overrides"] = {"AAA": {"override_config_path": "missing.json"}}
    with pytest.raises(ValueError, match="not a verified versioned v8 schema.*original runtime"):
        migrate(source, best_effort=True)


@pytest.mark.parametrize("version", ["v8.2.0", "v8.3.0", "v8.4.0", "v8.5.0"])
def test_intermediate_v8_schema_defaults_and_best_effort_cli(version, tmp_path):
    frozen = get_released_v8_defaults(schema_version=version)
    assert frozen["config_version"] == version
    assert frozen["bot"]["long"]["hsl"]["restart_after_red_policy"] == "threshold"
    assert frozen["bot"]["long"]["risk"]["we_excess_allowance_mode"] == "bounded"
    assert ("ema_span_0" in frozen["bot"]["long"]["unstuck"]) is (version >= "v8.3.0")
    assert ("ema_span_0" in frozen["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]) is (
        version >= "v8.4.0"
    )
    assert ("entry_cooldown" in frozen["bot"]["long"]) is (version >= "v8.5.0")
    assert ("entry_cooldown_minutes" in frozen["bot"]["long"]["risk"]) is (version < "v8.5.0")

    source = sparse(version)
    source["bot"]["long"]["risk"] = {
        "n_positions": 5,
        "total_wallet_exposure_limit": 1.2,
        "we_excess_allowance_mode": "bounded",
        "we_excess_allowance_pct": 0.25,
    }
    if version < "v8.5.0":
        source["bot"]["long"]["risk"]["entry_cooldown_minutes"] = 12.5
    else:
        source["bot"]["long"]["entry_cooldown"] = {"base_duration_minutes": 12.5}
    if version >= "v8.4.0":
        source["live"].update({
            "hsl_engine": "legacy",
            "hsl_unavailable_grace_seconds": 120.0,
            "risk_input_max_attempts": 10,
        })
        source["bot"]["long"]["strategy"] = {
            "trailing_martingale": {"entry": {"ema_span_0": 500.0, "ema_span_1": 900.0}}
        }
    else:
        source["bot"]["long"]["strategy"] = {
            "trailing_martingale": {"ema_span_0": 500.0, "ema_span_1": 900.0}
        }
    source["bot"]["long"]["hsl"] = {
        "enabled": False,
        "red_threshold": 0.15,
        "restart_after_red_policy": "threshold",
        "no_restart_drawdown_threshold": 1.0,
        "orange_tier_mode": "tp_only_with_active_entry_cancellation",
        "tier_ratios": {"orange": 0.75, "yellow": 0.5},
    }

    input_path = tmp_path / f"input_{version}.json"
    output_path = tmp_path / f"output_{version}.json"
    input_path.write_text(json.dumps(source))
    assert main([str(input_path), str(output_path), "--best-effort"]) == 0
    migrated = json.loads(output_path.read_text())
    prepared = prepare_config(migrated, verbose=False)
    assert prepared["config_version"] == "v9.0.0"
    assert prepared["bot"]["long"]["risk"]["max_positions"] == 5
    assert prepared["bot"]["long"]["entry_cooldown"]["base_duration_minutes"] == 12.5
    assert prepared["bot"]["long"]["strategy"]["trailing_martingale"]["entry"]["ema_span_0_minutes"] == 500.0
    assert prepared["bot"]["long"]["risk"]["unstuck"]["ema_span_0_minutes"] == 500.0
    assert "restart_after_red_policy" not in json.dumps(migrated)
    assert "we_excess_allowance_mode" not in json.dumps(migrated)


@pytest.mark.parametrize("version", ["v8.2.0", "v8.3.0", "v8.4.0", "v8.5.0"])
def test_intermediate_v8_active_hsl_requires_permanent_stop_ack(version):
    source = sparse(version)
    source["bot"]["long"]["hsl"] = {"enabled": True, "no_restart_drawdown_threshold": 0.3}
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(source, best_effort=True)
    result = migrate(source, best_effort=True, acknowledge_never_removal=True)
    assert result.config["bot"]["long"]["risk"]["hsl"]["enabled"] is True


@pytest.mark.parametrize("version", ["v8.2.0", "v8.4.0"])
def test_legacy_threshold_ack_is_scoped_to_each_policy_target(version, tmp_path):
    # Active long "always" + disabled short "threshold" needs no permanent-stop ack.
    source = sparse(version)
    source["bot"]["long"]["hsl"] = {"enabled": True, "restart_after_red_policy": "always"}
    source["bot"]["short"]["hsl"] = {"enabled": False, "restart_after_red_policy": "threshold"}
    result = migrate(source, memory_span_minutes=123.5)
    assert result.config["bot"]["long"]["risk"]["hsl"]["enabled"] is True
    assert result.config["bot"]["short"]["risk"]["hsl"]["enabled"] is False
    assert "restart_after_red_policy" not in json.dumps(result.config)

    # Disabled root "threshold" + enabled coin explicitly selecting "always" needs no ack.
    coin_always = sparse(version)
    coin_always["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "threshold"}
    coin_always["coin_overrides"] = {
        "AAA": {"bot": {"long": {"hsl": {"enabled": True, "restart_after_red_policy": "always"}}}}
    }
    migrated = migrate(coin_always, memory_span_minutes=123.5)
    assert migrated.config["coin_overrides"]["AAA"]["bot"]["long"]["risk"]["hsl"]["enabled"] is True

    # Coin file "threshold" under root "always" REQUIRES ack (coin file wins over root).
    thresh_file = tmp_path / f"thresh_{version}.json"
    thresh_file.write_text(json.dumps({
        "bot": {"long": {"hsl": {"enabled": True, "restart_after_red_policy": "threshold"}}}
    }))
    coin_file_thresh = sparse(version)
    coin_file_thresh["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "always"}
    coin_file_thresh["coin_overrides"] = {"AAA": {"override_config_path": thresh_file.name}}
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(coin_file_thresh, memory_span_minutes=123.5, base_config_path=str(tmp_path / "src.json"))
    assert migrate(
        coin_file_thresh, memory_span_minutes=123.5, acknowledge_never_removal=True,
        base_config_path=str(tmp_path / "src.json"),
    ).config["config_version"] == "v9.0.0"

    # Inline "threshold" over coin file "always" REQUIRES ack (inline wins over file).
    always_file = tmp_path / f"always_{version}.json"
    always_file.write_text(json.dumps({
        "bot": {"long": {"hsl": {"enabled": True, "restart_after_red_policy": "always"}}}
    }))
    inline_over_file = sparse(version)
    inline_over_file["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "always"}
    inline_over_file["coin_overrides"] = {
        "AAA": {
            "override_config_path": always_file.name,
            "bot": {"long": {"hsl": {"restart_after_red_policy": "threshold"}}},
        }
    }
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(inline_over_file, memory_span_minutes=123.5, base_config_path=str(tmp_path / "src.json"))

    # Inline "always" relaxing a coin file's "threshold" needs no permanent-stop ack.
    inline_relaxes_file = sparse(version)
    inline_relaxes_file["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "always"}
    inline_relaxes_file["coin_overrides"] = {
        "AAA": {
            "override_config_path": thresh_file.name,
            "bot": {"long": {"hsl": {"restart_after_red_policy": "always"}}},
        }
    }
    assert migrate(
        inline_relaxes_file, memory_span_minutes=123.5, base_config_path=str(tmp_path / "src.json")
    ).config["config_version"] == "v9.0.0"

    # Side-relative scenario selector ("long.hsl.enabled") is canonicalized under bot,
    # including when activating a referenced coin file's threshold policy.
    side_relative = sparse(version)
    side_relative["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "threshold"}
    side_relative["backtest"]["scenarios"] = [
        {"label": "side-rel-on", "overrides": {"long.hsl.enabled": True}}
    ]
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(side_relative, memory_span_minutes=123.5)

    file_only_thresh = tmp_path / f"file_only_thresh_{version}.json"
    file_only_thresh.write_text(json.dumps({
        "bot": {"long": {"hsl": {"restart_after_red_policy": "threshold"}}}
    }))
    side_rel_file = sparse(version)
    side_rel_file["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "always"}
    side_rel_file["coin_overrides"] = {"AAA": {"override_config_path": file_only_thresh.name}}
    side_rel_file["backtest"]["scenarios"] = [
        {"label": "side-rel-on", "overrides": {"long.hsl.enabled": True}}
    ]
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(side_rel_file, memory_span_minutes=123.5, base_config_path=str(tmp_path / "src.json"))

    # Whitespace-padded override keys are normalized identically to trimmed keys.
    padded_scenario = sparse(version)
    padded_scenario["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "threshold"}
    padded_scenario["backtest"]["scenarios"] = [
        {"label": "padded-on", "overrides": {" bot.long.hsl.enabled ": True}}
    ]
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(padded_scenario, memory_span_minutes=123.5)

    # Nested-dict scenario and fixed overrides flatten leaf-by-leaf and still inherit root threshold.
    nested_scenario = sparse(version)
    nested_scenario["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "threshold"}
    nested_scenario["backtest"]["scenarios"] = [
        {"label": "nested-on", "overrides": {"bot": {"long": {"hsl": {"enabled": True}}}}}
    ]
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(nested_scenario, memory_span_minutes=123.5)

    nested_fixed = sparse(version)
    nested_fixed["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "threshold"}
    nested_fixed["optimize"]["fixed_runtime_overrides"] = {"bot": {"long": {"hsl": {"enabled": True}}}}
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(nested_fixed, memory_span_minutes=123.5)

    # Optimizer mirror_short_from_long activates inline short coin threshold.
    mirrored = sparse(version)
    mirrored["bot"]["long"]["hsl"] = {"enabled": True, "restart_after_red_policy": "always"}
    mirrored["bot"]["short"]["hsl"] = {"enabled": False, "restart_after_red_policy": "always"}
    mirrored["optimize"]["enable_overrides"] = ["mirror_short_from_long"]
    mirrored["coin_overrides"] = {
        "AAA": {"bot": {"short": {"hsl": {"restart_after_red_policy": "threshold"}}}}
    }
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(mirrored, memory_span_minutes=123.5)
    assert migrate(
        mirrored, memory_span_minutes=123.5, acknowledge_never_removal=True
    ).config["config_version"] == "v9.0.0"

    # Per-coin replacement ("coin_overrides.AAA") must also stop inheriting discarded root coin enabled=False.
    per_coin_replace = sparse(version)
    per_coin_replace["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "always"}
    per_coin_replace["coin_overrides"] = {"AAA": {"bot": {"long": {"hsl": {"enabled": False}}}}}
    per_coin_replace["backtest"]["scenarios"] = [{
        "label": "replace-one-coin",
        "overrides": {
            "bot.long.hsl.enabled": True,
            "coin_overrides.AAA": {"bot": {"long": {"hsl": {"restart_after_red_policy": "threshold"}}}},
        },
    }]
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(per_coin_replace, memory_span_minutes=123.5)
    assert migrate(
        per_coin_replace, memory_span_minutes=123.5, acknowledge_never_removal=True
    ).config["config_version"] == "v9.0.0"

    # Scenario whole-map coin_overrides replacement must NOT inherit discarded root coin enabled=False.
    map_replace = sparse(version)
    map_replace["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "always"}
    map_replace["coin_overrides"] = {"AAA": {"bot": {"long": {"hsl": {"enabled": False}}}}}
    map_replace["backtest"]["scenarios"] = [{
        "label": "replace-map",
        "overrides": {
            "bot.long.hsl.enabled": True,
            "coin_overrides": {
                "AAA": {"bot": {"long": {"hsl": {"restart_after_red_policy": "threshold"}}}}
            },
        },
    }]
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(map_replace, memory_span_minutes=123.5)
    assert migrate(
        map_replace, memory_span_minutes=123.5, acknowledge_never_removal=True
    ).config["config_version"] == "v9.0.0"

    # Root inline coin "threshold" activated by a scenario enabling parent side REQUIRES ack.
    coin_threshold_via_scenario = sparse(version)
    coin_threshold_via_scenario["bot"]["long"]["hsl"] = {
        "enabled": False, "restart_after_red_policy": "always",
    }
    coin_threshold_via_scenario["coin_overrides"] = {
        "AAA": {"bot": {"long": {"hsl": {
            "restart_after_red_policy": "threshold", "no_restart_drawdown_threshold": 0.3,
        }}}}
    }
    coin_threshold_via_scenario["backtest"]["scenarios"] = [
        {"label": "enable-long", "overrides": {"bot.long.hsl.enabled": True}}
    ]
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(coin_threshold_via_scenario, memory_span_minutes=123.5)
    assert migrate(
        coin_threshold_via_scenario, memory_span_minutes=123.5, acknowledge_never_removal=True
    ).config["config_version"] == "v9.0.0"

    # Scenario "threshold" activated by fixed_runtime_overrides enabling parent side REQUIRES ack.
    scenario_via_fixed = sparse(version)
    scenario_via_fixed["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "always"}
    scenario_via_fixed["optimize"]["fixed_runtime_overrides"] = {"bot.long.hsl.enabled": True}
    scenario_via_fixed["backtest"]["scenarios"] = [
        {"label": "thresh", "overrides": {"bot.long.hsl.restart_after_red_policy": "threshold"}}
    ]
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(scenario_via_fixed, memory_span_minutes=123.5)
    assert migrate(
        scenario_via_fixed, memory_span_minutes=123.5, acknowledge_never_removal=True
    ).config["config_version"] == "v9.0.0"


@pytest.mark.parametrize("version", ["v8.4.0", "v8.5.0"])
@pytest.mark.parametrize("best_effort", [False, True])
def test_revised_hsl_engine_uses_v86_restart_semantics(version, best_effort, tmp_path):
    kwargs = {"best_effort": True} if best_effort else {"memory_span_minutes": 123.5}

    # Active long "always" with omitted short migrates cleanly without permanent-stop ack.
    valid_omitted = sparse(version)
    valid_omitted["live"]["hsl_engine"] = "revised"
    valid_omitted["bot"] = {"long": {"hsl": {"enabled": True, "restart_after_red_policy": "always"}}}
    migrated = migrate(valid_omitted, **kwargs)
    assert migrated.config["bot"]["long"]["risk"]["hsl"]["enabled"] is True
    assert any(row["path"] == "live.hsl_engine" and "retired HSL engine selector" in row["reason"]
               for row in migrated.changes)

    # Active long "always" with explicitly disabled short null migrates cleanly without ack.
    valid_disabled_null = sparse(version)
    valid_disabled_null["live"]["hsl_engine"] = "revised"
    valid_disabled_null["bot"]["long"]["hsl"] = {"enabled": True, "restart_after_red_policy": "always"}
    valid_disabled_null["bot"]["short"]["hsl"] = {"enabled": False, "restart_after_red_policy": None}
    migrated = migrate(valid_disabled_null, **kwargs)
    assert migrated.config["bot"]["long"]["risk"]["hsl"]["enabled"] is True
    assert migrated.config["bot"]["short"]["risk"]["hsl"]["enabled"] is False

    # Omitted root HSL with scenario / inline coin / coin file explicitly selecting "always" succeeds.
    omitted_root_scenario = sparse(version)
    omitted_root_scenario["live"]["hsl_engine"] = "revised"
    omitted_root_scenario["backtest"]["scenarios"] = [{
        "label": "active",
        "overrides": {"bot.long.hsl.enabled": True, "bot.long.hsl.restart_after_red_policy": "always"},
    }]
    assert migrate(omitted_root_scenario, **kwargs).config["config_version"] == "v9.0.0"

    omitted_root_coin = sparse(version)
    omitted_root_coin["live"]["hsl_engine"] = "revised"
    omitted_root_coin["coin_overrides"] = {
        "AAA": {"bot": {"long": {"hsl": {"enabled": True, "restart_after_red_policy": "always"}}}}
    }
    assert migrate(omitted_root_coin, **kwargs).config["config_version"] == "v9.0.0"

    valid_coin_file = tmp_path / f"coin_always_{version}_{best_effort}.json"
    valid_coin_file.write_text(json.dumps({
        "bot": {"long": {"hsl": {"enabled": True, "restart_after_red_policy": "always"}}}
    }))
    omitted_root_coin_file = sparse(version)
    omitted_root_coin_file["live"]["hsl_engine"] = "revised"
    omitted_root_coin_file["coin_overrides"] = {"AAA": {"override_config_path": valid_coin_file.name}}
    assert migrate(
        omitted_root_coin_file, base_config_path=str(tmp_path / "src.json"), **kwargs
    ).config["config_version"] == "v9.0.0"

    # Disabled root null/omitted activated downstream without explicit policy is REJECTED.
    for activator in ("scenario", "suite", "coin", "fixed"):
        inherited_null = sparse(version)
        inherited_null["live"]["hsl_engine"] = "revised"
        inherited_null["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": None}
        if activator == "scenario":
            inherited_null["backtest"]["scenarios"] = [
                {"label": "on", "overrides": {"bot.long.hsl.enabled": True}}
            ]
        elif activator == "suite":
            inherited_null["backtest"]["suite"] = {
                "enabled": True,
                "scenarios": [{"label": "on", "overrides": {"bot.long.hsl.enabled": True}}],
            }
        elif activator == "coin":
            inherited_null["coin_overrides"] = {"AAA": {"bot": {"long": {"hsl": {"enabled": True}}}}}
        else:
            inherited_null["optimize"]["fixed_runtime_overrides"] = {"bot.long.hsl.enabled": True}
        with pytest.raises(ValueError, match="no v9 policy equivalent"):
            migrate(inherited_null, acknowledge_never_removal=True, **kwargs)

    # Active revised null, threshold, or omitted policy is rejected even with permanent-stop ack.
    for policy in (None, "threshold", "OMITTED"):
        invalid = sparse(version)
        invalid["live"]["hsl_engine"] = "revised"
        hsl = {"enabled": True}
        if policy != "OMITTED":
            hsl["restart_after_red_policy"] = policy
        invalid["bot"]["long"]["hsl"] = hsl
        with pytest.raises(ValueError, match="no v9 policy equivalent"):
            migrate(invalid, acknowledge_never_removal=True, **kwargs)

    # Unified revised-engine config with explicit bot.hsl "always" ignores dormant side HSL omissions,
    # even when a strategy-only referenced coin file is present.
    unified_coin_file = tmp_path / f"unified_strat_{version}_{best_effort}.json"
    unified_coin_file.write_text(json.dumps({
        "live": {"hsl_signal_mode": "coin"},
        "bot": {"long": {"wallet_exposure_limit": 0.4}},
    }))
    unified_revised = sparse(version)
    unified_revised["live"].update(hsl_engine="revised", hsl_signal_mode="unified")
    unified_revised["bot"]["hsl"] = {
        "enabled": True, "red_threshold": 0.2, "ema_span_minutes": 60.0,
        "cooldown_minutes_after_red": 20.0, "panic_close_order_type": "limit",
        "restart_after_red_policy": "always",
    }
    unified_revised["bot"]["long"]["hsl"] = {"enabled": True}
    unified_revised["bot"]["short"]["hsl"] = {"enabled": True, "restart_after_red_policy": None}
    unified_revised["coin_overrides"] = {"AAA": {"override_config_path": unified_coin_file.name}}
    assert migrate(
        unified_revised, base_config_path=str(tmp_path / "src.json"), **kwargs
    ).config["bot"]["portfolio"]["risk"]["hsl"]["enabled"] is True

    # Revised config with mirror_short_from_long + strategy-only coin file mirrors long "always" to short.
    mirrored_revised = sparse(version)
    mirrored_revised["live"]["hsl_engine"] = "revised"
    mirrored_revised["bot"]["long"]["hsl"] = {"enabled": True, "restart_after_red_policy": "always"}
    mirrored_revised["bot"]["short"]["hsl"] = {"enabled": False, "restart_after_red_policy": None}
    mirrored_revised["optimize"]["enable_overrides"] = ["mirror_short_from_long"]
    mirrored_revised["coin_overrides"] = {"AAA": {"override_config_path": unified_coin_file.name}}
    assert migrate(
        mirrored_revised, base_config_path=str(tmp_path / "src.json"), **kwargs
    ).config["config_version"] == "v9.0.0"

    # Nested-dict scenario enabling revised HSL inherits root "always" cleanly.
    nested_revised = sparse(version)
    nested_revised["live"]["hsl_engine"] = "revised"
    nested_revised["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": "always"}
    nested_revised["backtest"]["scenarios"] = [
        {"label": "nested-on", "overrides": {"bot": {"long": {"hsl": {"enabled": True}}}}}
    ]
    assert migrate(nested_revised, **kwargs).config["config_version"] == "v9.0.0"

    # Revised strategy-only coin file + inline enabled "always" succeeds.
    strategy_only_file = tmp_path / f"strat_only_{version}_{best_effort}.json"
    strategy_only_file.write_text(json.dumps({
        "bot": {"long": {"wallet_exposure_limit": 0.4}}
    }))
    strat_file_inline_always = sparse(version)
    strat_file_inline_always["live"]["hsl_engine"] = "revised"
    strat_file_inline_always["coin_overrides"] = {
        "AAA": {
            "override_config_path": strategy_only_file.name,
            "bot": {"long": {"hsl": {"enabled": True, "restart_after_red_policy": "always"}}},
        }
    }
    assert migrate(
        strat_file_inline_always, base_config_path=str(tmp_path / "src.json"), **kwargs
    ).config["config_version"] == "v9.0.0"

    # Coin override file with explicit "always" under disabled root null succeeds.
    root_null_coin_file = sparse(version)
    root_null_coin_file["live"]["hsl_engine"] = "revised"
    root_null_coin_file["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": None}
    root_null_coin_file["coin_overrides"] = {"AAA": {"override_config_path": valid_coin_file.name}}
    assert migrate(
        root_null_coin_file, base_config_path=str(tmp_path / "src.json"), **kwargs
    ).config["config_version"] == "v9.0.0"

    # Scenario whole-map coin_overrides replacement must NOT inherit discarded root coin "always".
    revised_map_replace = sparse(version)
    revised_map_replace["live"]["hsl_engine"] = "revised"
    revised_map_replace["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": None}
    revised_map_replace["coin_overrides"] = {
        "AAA": {"bot": {"long": {"hsl": {"enabled": False, "restart_after_red_policy": "always"}}}}
    }
    revised_map_replace["backtest"]["scenarios"] = [{
        "label": "replace-map-no-policy",
        "overrides": {
            "coin_overrides": {"AAA": {"bot": {"long": {"hsl": {"enabled": True}}}}}
        },
    }]
    with pytest.raises(ValueError, match="no v9 policy equivalent"):
        migrate(revised_map_replace, acknowledge_never_removal=True, **kwargs)

    # Coin override file inherits revised engine semantics too.
    coin_file = tmp_path / f"coin_{version}_{best_effort}.json"
    coin_file.write_text(json.dumps({"bot": {"long": {"hsl": {"enabled": True, "restart_after_red_policy": None}}}}))
    with_coin = sparse(version)
    with_coin["live"]["hsl_engine"] = "revised"
    with_coin["bot"]["long"]["hsl"] = {"enabled": False, "restart_after_red_policy": None}
    with_coin["coin_overrides"] = {"AAA": {"override_config_path": coin_file.name}}
    with pytest.raises(ValueError, match="no v9 policy equivalent"):
        migrate(with_coin, acknowledge_never_removal=True, base_config_path=str(tmp_path / "src.json"), **kwargs)


@pytest.mark.parametrize("location", ["root", "legacy_flags", "core_legacy_flags", "scenario", "fixed"])
@pytest.mark.parametrize("best_effort", [False, True])
def test_v8_0_coin_files_require_materialization_before_opening(location, best_effort, monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail("v8.0.0 file opened before rejecting its hydrated semantics")

    monkeypatch.setattr("config.overrides.load_override_config", unexpected_load)
    source = sparse("v8.0.0")
    patch = {"AAA": {"override_config_path": "coin.json"}}
    if location == "root":
        source["coin_overrides"] = patch
    elif location in {"legacy_flags", "core_legacy_flags"}:
        source["live"]["coin_flags"] = {"AAA": "-lc coin.json"}
    elif location == "scenario":
        source["backtest"]["scenarios"] = [
            {"label": "coin files", "overrides": {"coin_overrides": patch}}
        ]
    else:
        source["optimize"]["fixed_runtime_overrides"] = {
            "coin_overrides.AAA.override_config_path": "coin.json"
        }
    converter = migrate_v8_to_v9 if location == "core_legacy_flags" else migrate
    with pytest.raises(ValueError, match="hydrated coin-file semantics.*Materialize the effective inline"):
        converter(source, memory_span_minutes=123.5, best_effort=best_effort)


@pytest.mark.parametrize("settings", [
    {"hsl": {"enabled": True}},
    {"hsl_enabled": True},
    {"risk_entry_cooldown_minutes": 5.0},
    {"unstuck_ema_gating_enabled": False},
    {"unstuck": {"ema_span_0": 2.0}},
])
@pytest.mark.parametrize("best_effort", [False, True])
def test_v8_0_ignored_inline_coin_policy_cannot_become_active(settings, best_effort):
    source = sparse("v8.0.0")
    source["coin_overrides"] = {"AAA": {"bot": {"long": settings}}}
    with pytest.raises(ValueError, match="not an effective coin override in v8.0.0"):
        migrate(source, memory_span_minutes=123.5, best_effort=best_effort)


def test_v8_0_materialized_inline_coin_override_migrates():
    source = sparse("v8.0.0")
    source["coin_overrides"] = {"AAA": {"bot": {"long": {"wallet_exposure_limit": 0.43}}}}
    result = migrate_v8_to_v9(source, memory_span_minutes=123.5)
    assert result.config["coin_overrides"]["AAA"]["bot"]["long"]["wallet_exposure_limit_ratio"] == 0.43


@pytest.mark.parametrize("location", ["root", "scenario", "fixed", "file"])
@pytest.mark.parametrize("best_effort", [False, True])
@pytest.mark.parametrize("authored_null", [False, True])
def test_tagged_threshold_halt_requires_explicit_acknowledgment(
    location, best_effort, authored_null, tmp_path,
):
    source = sparse()
    source["bot"]["long"]["hsl"] = {"enabled": False, "no_restart_drawdown_threshold": 0.3}
    source["bot"]["short"]["hsl"] = {"enabled": False, "restart_after_red_policy": "always"}
    if authored_null and location != "file":
        source["bot"]["long"]["hsl"]["restart_after_red_policy"] = None
    base = str(tmp_path / "source.json")
    if location == "root":
        source["bot"]["long"]["hsl"]["enabled"] = True
    elif location == "scenario":
        source["backtest"]["scenarios"] = [
            {"label": "protected", "overrides": {"bot.long.hsl.enabled": True}}
        ]
    elif location == "fixed":
        source["optimize"]["fixed_runtime_overrides"] = {"bot.long.hsl.enabled": True}
    else:
        path = tmp_path / "coin.json"
        policy = {"enabled": True}
        if authored_null:
            policy["restart_after_red_policy"] = None
        path.write_text(json.dumps({"bot": {"long": {"hsl": policy}}}))
        source["coin_overrides"] = {"AAA": {"override_config_path": "coin.json"}}
    kwargs = dict(memory_span_minutes=123.5, base_config_path=base, best_effort=best_effort)
    before = deepcopy(source)
    with pytest.raises(ValueError, match="threshold requires --acknowledge-permanent-stop-removal"):
        migrate(source, **kwargs)
    result = migrate(source, acknowledge_never_removal=True, **kwargs)
    assert source == before
    assert "restart_after_red_policy" not in json.dumps(result.config)
    assert any(
        item["old"] in ("threshold", None) and "explicitly acknowledged" in item["reason"]
        for item in result.changes
    )


def test_tagged_unified_does_not_select_one_side_controller_or_its_bounds():
    source = sparse()
    source["live"]["hsl_signal_mode"] = "unified"
    source["optimize"]["bounds"] = {"long": {"hsl": {"red_threshold": [0.05, 0.20]}}}
    with pytest.raises(ValueError, match="unified HSL requires an explicit bot.hsl portfolio policy"):
        migrate(source, best_effort=True)

    source["bot"]["hsl"] = {
        "enabled": False, "red_threshold": 0.2, "ema_span_minutes": 60.0,
        "cooldown_minutes_after_red": 20.0, "panic_close_order_type": "limit",
    }
    with pytest.raises(ValueError, match="inactive in portfolio mode"):
        migrate(source, best_effort=True)
    source["optimize"]["bounds"] = {"hsl": {"red_threshold": [0.05, 0.20]}}
    source["optimize"]["fixed_params"] = ["bot.long.hsl.red_threshold"]
    with pytest.raises(ValueError, match="inactive in portfolio mode"):
        migrate(source, best_effort=True)
    del source["optimize"]["fixed_params"]
    result = migrate(source, best_effort=True)
    assert result.config["bot"]["portfolio"]["risk"]["hsl"]["enabled"] is False
    assert result.config["optimize"]["bounds"]["portfolio"]["risk"]["hsl"]["drawdown_threshold_fraction"] == [0.05, 0.20]


def test_tagged_btc_example_stale_limit_requires_explicit_metric_decision():
    source = sparse()
    source["optimize"]["limits"] = [
        {"metric": "flat_btc_balance_hours", "penalize_if": "greater_than", "value": 672},
    ]
    with pytest.raises(ValueError, match="flat_btc_balance_hours.*requires --metric-replacement"):
        migrate(source, best_effort=True)


def test_cli_acknowledges_inherited_tagged_threshold_in_best_effort(tmp_path):
    source = sparse()
    source["bot"]["long"]["hsl"] = {"enabled": True, "no_restart_drawdown_threshold": 0.3}
    original = tmp_path / "source.json"
    original.write_text(json.dumps(source))
    output = tmp_path / "v9.json"
    assert main([str(original), str(output), "--best-effort", "--acknowledge-permanent-stop-removal"]) == 0
    assert json.loads(original.read_text()) == source
    assert json.loads(output.read_text())["bot"]["long"]["risk"]["hsl"]["enabled"] is True


@pytest.fixture(scope="module", params=[
    pytest.param("a0897f83932db5e6888c1c96f8f1c668d452013f", id="v8.0.0"),
    pytest.param("7af64f3e930f4cf0cbb5fb88f31e9ce9594b0eb9", id="v8.1.0"),
])
def tagged_checkout(request):
    # Read public tag examples directly from Git without duplicating them.
    explicit = os.environ.get("PASSIVBOT_V8_FIXTURE_GIT_REPO")
    repo = Path(explicit) if explicit else Path(__file__).resolve().parents[1]
    commit = request.param
    try:
        subprocess.run(
            ["git", "-C", str(repo), "cat-file", "-e", f"{commit}^{{commit}}"],
            check=True, capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        if explicit:
            pytest.fail("PASSIVBOT_V8_FIXTURE_GIT_REPO is missing the tagged v8 source")
        pytest.skip("fetch the public v8.0.0 and v8.1.0 tags to run the original examples")
    return repo, commit


@pytest.mark.parametrize("name,decision", [
    ("default_trailing_martingale_long", None),
    ("ema_anchor", None),
    ("BTC_ETH_XRP_SOL_ADA_long", "unified HSL requires an explicit bot.hsl"),
    ("suite_example", "unified HSL requires an explicit bot.hsl"),
    ("xmr_long_short", "unified HSL requires an explicit bot.hsl"),
    ("hsl_npos1", "threshold requires --acknowledge-permanent-stop-removal"),
    ("btc_long", "flat_btc_balance_hours.*requires --metric-replacement"),
])
def test_original_tagged_example_disposition(tagged_checkout, name, decision):
    repo, commit = tagged_checkout
    source = hjson.loads(subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{commit}:configs/examples/{name}.json"],
        text=True,
    ))
    original = deepcopy(source)
    if decision is None:
        converted = migrate(source, best_effort=True)
        assert converted.config["bot"]["long"]["risk"]["hsl"]["enabled"] is False
        assert source == original
        return

    with pytest.raises(ValueError, match=decision):
        migrate(source, best_effort=True)
    assert source == original
    # Simulate a maintainer's explicit portfolio choice for this test. Each
    # tagged example has identical side values for the selected fields.
    fields = (
        "enabled", "red_threshold", "ema_span_minutes",
        "cooldown_minutes_after_red", "panic_close_order_type",
    )
    chosen = {key: source["bot"]["long"]["hsl"][key] for key in fields}
    assert chosen == {key: source["bot"]["short"]["hsl"][key] for key in fields}
    source["bot"]["hsl"] = chosen
    for side in ("long", "short"):
        source["optimize"]["bounds"][side].pop("hsl")
    if name == "btc_long":
        # A new search requires freshly authored objectives and thresholds.
        source["optimize"].update(scoring=[], limits=[])
    converted = migrate(
        source, best_effort=True, acknowledge_never_removal=name == "hsl_npos1",
    )
    assert converted.config["bot"]["portfolio"]["risk"]["hsl"]["enabled"] is chosen["enabled"]
    assert converted.config["bot"]["portfolio"]["risk"]["hsl"]["scope"] == "portfolio"
