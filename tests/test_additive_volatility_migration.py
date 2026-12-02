"""Frozen pre-change fixtures and independent distance equations for migration."""

from copy import deepcopy
from pathlib import Path
import random
import runpy

import pytest

# Like other frozen-schema regressions, exercise the converter without importing
# config.__init__, which initializes the current native strategy/metric catalog.
MODULE = runpy.run_path(str(Path(__file__).parents[1] / "src/config/migrations/additive_volatility.py"))
convert = MODULE["convert_pre_additive_volatility_config"]
detect = MODULE["find_pre_additive_volatility_paths"]
reject = MODULE["reject_pre_additive_volatility_fields"]


TM = "trailing_martingale"
EA = "ema_anchor"
GROUPS = [
    (TM, "entry", "threshold", 3),
    (TM, "entry", "retracement", 3),
    (TM, "close", "threshold", 3),
    (TM, "close", "retracement", 2),
    (EA, "", "offset", 2),
]
TERMS = ["log_range_1h", "log_range_1m", "exposure_ratio"]
BASE = "threshold_base_fraction"
BASE_NEW = "threshold_base"
COEFF = "threshold_log_range_1h_coefficient"
SLOPE = "threshold_log_range_1h_slope"
PREFIX = "bot.long.strategy.trailing_martingale.entry."
GLOBAL_PREFIX = "bot.global.strategy.trailing_martingale.entry."


def packet(fields, kind=TM, section="entry"):
    return {"strategy": {kind: {section: fields} if kind == TM else fields}}


def entry(container):
    return container["strategy"][TM]["entry"]


@pytest.mark.parametrize("kind,section,prefix,n", GROUPS)
def test_formula_equivalence(kind, section, prefix, n):
    rng = random.Random(349)
    signed = (section, prefix) == ("close", "threshold")
    for i in range(300):
        b = [0, 1e-14, 3.5, rng.uniform(.001, .1)][i % 4]
        if signed and i % 2:
            b = -b
        coefficients = [rng.uniform(-20, 20) for _ in range(n)]
        inputs = [0 if i % 3 == 0 else rng.random(), 0 if i % 5 == 0 else rng.random(),
                  0 if i % 7 == 0 else rng.uniform(0, 3)]
        fields = {prefix + ("_fraction" if kind == EA else "_base_fraction"): b}
        fields.update({f"{prefix}_{term}_coefficient": c for term, c in zip(TERMS, coefficients)})
        result = convert({"bot": {"long": packet(fields, kind, section)}})[0]
        converted = result["bot"]["long"]["strategy"][kind]
        if section:
            converted = converted[section]
        delta = sum(c * x for c, x in zip(coefficients, inputs))
        scaled = sum(converted[f"{prefix}_{t}_slope"] * x for t, x in zip(TERMS[:n], inputs))
        old = b + delta if signed else b * max(1, 1 + delta)
        new = converted[prefix + "_base"] + (scaled if signed else max(0, scaled))
        assert new == pytest.approx(old, rel=1e-12, abs=1e-15)


def test_frozen_sparse_template_defaults_and_worked_example():
    src = {"bot": {"global": packet({COEFF: 5.2149163, "retracement_base_fraction": .00087551751})}}
    fields = entry(convert(src)[0]["bot"]["global"])
    for prefix, expected in (("threshold", .0814109), ("retracement", .00129994)):
        delta = sum(fields[f"{prefix}_{t}_slope"] * x for t, x in zip(TERMS, [.012, .0013, .5]))
        assert fields[prefix + "_base"] + delta == pytest.approx(expected, rel=5e-6)


def test_side_coin_and_override_resolution():
    global_bot = packet({BASE: .1, COEFF: -2, "threshold_log_range_1m_coefficient": 5})
    global_bot["strategy"][EA] = {"offset_fraction": .2, "offset_log_range_1h_coefficient": 4,
                                  "entry_qty_exposure_coefficient": 8}
    source = {
        "bot": {"global": global_bot, "long": packet({BASE: .3})},
        "coin_overrides": {
            "BTC": {"bot": {"long": packet({BASE: .4})}},
            "ETH": {"bot": {"long": packet({COEFF: 6})}},
            "SOL": {"bot": {"long": packet({"offset_fraction": .5}, EA)}},
            "XRP": {"bot": {"global": packet({COEFF: 7})}},
        },
        "optimize": {"fixed_runtime_overrides": {PREFIX + COEFF: 10}},
    }
    out = convert(source)[0]
    assert entry(out["bot"]["global"])[SLOPE] == -.2
    assert entry(out["bot"]["long"])[SLOPE] == -.6
    coins = out["coin_overrides"]
    assert entry(coins["BTC"]["bot"]["long"])[SLOPE] == -.8
    eth_entry = entry(coins["ETH"]["bot"]["long"])
    assert eth_entry[SLOPE] == pytest.approx(1.8)
    assert BASE_NEW not in eth_entry
    assert "threshold_log_range_1m_slope" not in eth_entry
    assert entry(coins["XRP"]["bot"]["long"])[SLOPE] == 2.1
    assert BASE_NEW not in entry(coins["XRP"]["bot"]["long"])
    assert coins["SOL"]["bot"]["long"]["strategy"][EA] == {
        "offset_base": .5, "offset_log_range_1h_slope": 2}
    assert out["bot"]["global"]["strategy"][EA]["entry_qty_exposure_coefficient"] == 8
    fixed = out["optimize"]["fixed_runtime_overrides"]
    assert fixed[PREFIX + SLOPE] == 3
    assert fixed["coin_overrides.BTC." + PREFIX + SLOPE] == 4
    assert not detect(out)

    # Standalone backtest & suite scenarios without conflicting fixed_runtime_overrides.
    standalone = deepcopy(source)
    standalone.pop("optimize")
    standalone["backtest"] = {
        "scenarios": [{"overrides": {"bot": {"long": packet({BASE: .6})}}}],
        "suite": {"scenarios": [{"overrides": {"coin_overrides.BTC." + PREFIX + COEFF: -5}}]},
    }
    standalone_out = convert(standalone)[0]
    assert entry(standalone_out["backtest"]["scenarios"][0]["overrides"]["bot"]["long"])[SLOPE] == -1.2
    suite = standalone_out["backtest"]["suite"]["scenarios"][0]["overrides"]
    assert suite["coin_overrides.BTC." + PREFIX + SLOPE] == -2
    assert not detect(standalone_out)


@pytest.mark.parametrize("location", ["bot.long", "bot.global", "coin_overrides.BTC.bot.long",
                                      "optimize.bounds.short", "scenario", "fixed", "selectors"])
def test_mixed_names_report_both_paths(location):
    old = "strategy.trailing_martingale.entry." + COEFF
    new = "strategy.trailing_martingale.entry.threshold_log_range_1m_slope"
    if location in ("scenario", "fixed", "selectors"):
        a, b = "bot.long." + old, "bot.long." + new
        patch = {a: 1, b: 2}
        if location == "scenario":
            source = {"backtest": {"scenarios": [{"overrides": patch}]}}
        elif location == "fixed":
            source = {"optimize": {"fixed_runtime_overrides": patch}}
        else:
            source = {"optimize": {"fixed_params": [a, b]}}
    else:
        source = {}
        node = source
        for part in location.split("."):
            node = node.setdefault(part, {})
        node.update(packet({COEFF: 1, "threshold_log_range_1m_slope": 2}))
        a, b = location + "." + old, location + "." + new
    with pytest.raises(ValueError) as err:
        convert(source)
    assert a in str(err.value) and b in str(err.value)


@pytest.mark.parametrize("kind,section,prefix,n", [GROUPS[i] for i in (0, 1, 3, 4)])
@pytest.mark.parametrize("bad", [-.01, float("nan"), float("inf"), True])
@pytest.mark.parametrize("bound", [True, False])
def test_bad_bases_name_path(kind, section, prefix, n, bad, bound):
    base = prefix + ("_fraction" if kind == EA else "_base_fraction")
    node = packet({base: [bad, 1] if bound else bad,
                   prefix + "_log_range_1h_coefficient": [1, 2] if bound else 1}, kind, section)
    src = {"optimize": {"bounds": {"long": node}}} if bound else {"bot": {"long": node}}
    if not bound and prefix == "retracement" and bad == -.01:
        out, changes, _, _ = convert(src)
        converted = out["bot"]["long"]["strategy"][kind][section]
        assert converted[prefix + "_base"] == 0.0
        assert converted[prefix + "_log_range_1h_slope"] == 0.0
        assert any("grid mode" in row["reason"] for row in changes)
        return
    with pytest.raises(ValueError) as err:
        convert(src)
    path = ".".join(filter(None, ["optimize.bounds" if bound else "bot", "long.strategy",
                                  kind, section, base]))
    assert path in str(err.value)


@pytest.mark.parametrize("kind,section,prefix,n", GROUPS)
def test_template_bound_table(kind, section, prefix, n):
    # Frozen long bounds from the plan's public-template envelope table.
    if section == "close" and prefix == "threshold":
        base, coeffs = [-.03, .03], [[.01, 10, .1], [.01, 25], [-.1, 0]]
        expected = coeffs
    elif kind == EA:
        base, coeffs, expected = [.001, .04], [[0, 120, .5]] * 2, [[0, 4.8]] * 2
    else:
        base = [.001, .05] if prefix == "threshold" else [.0001, .02 if section == "entry" else .01]
        coeffs = [[.01, 100, .1], [.01, 100], [0, 5]][:n]
        expected = ([[1e-5, 5], [1e-5, 5], [0, .25]] if prefix == "threshold" else
                    [[1e-6, 2], [1e-6, 2], [0, .1]] if section == "entry" else [[1e-6, 1]] * 2)
    fields = {prefix + ("_fraction" if kind == EA else "_base_fraction"): base}
    fields.update({f"{prefix}_{t}_coefficient": v for t, v in zip(TERMS, coeffs)})
    out, changes, warnings, _ = convert({"optimize": {"bounds": {"global": packet(fields, kind, section)}}})
    node = out["optimize"]["bounds"]["global"]["strategy"][kind]
    if section:
        node = node[section]
    assert node[prefix + "_base"] == base
    for term, interval in zip(TERMS, expected):
        assert node[f"{prefix}_{term}_slope"] == pytest.approx(interval)
    approximate = section != "close" or prefix != "threshold"
    assert any("product-envelope" in w for w in warnings) == approximate
    assert any("best_effort_bounds" in row["reason"] for row in changes) == approximate


@pytest.mark.parametrize("base_bound", [None, [.25, .25], [0, 0]])
def test_flat_bounds_exact_step(base_bound):
    flat = {"long_entry_" + COEFF: [-2, 4, .5]}
    if base_bound:
        flat["long_entry_" + BASE] = base_bound
    out, _, warnings, _ = convert({"bot": {"long": packet({BASE: .25})}, "optimize": {"bounds": flat}})
    assert out["optimize"]["bounds"]["long_entry_" + SLOPE] == (
        [0, 0] if base_bound == [0, 0] else [-.5, 1, .125])
    assert not any("approximation" in w for w in warnings)


def test_varying_base_and_fixed_negative_coefficient():
    src = {"bot": {"long": packet({COEFF: -3})}, "optimize": {"bounds": {
        "global": packet({BASE: [.1, .5], "threshold_log_range_1m_coefficient": [-4, 6, 1]}),
        "short": packet({BASE: [.2, .2]}),
    }}}
    out, _, warnings, _ = convert(src)
    bounds = out["optimize"]["bounds"]
    assert entry(bounds["long"])[SLOPE] == pytest.approx([-1.5, -.3])
    assert entry(bounds["global"])["threshold_log_range_1m_slope"] == [-2, 3]
    assert entry(bounds["short"])["threshold_log_range_1m_slope"] == pytest.approx([-.8, 1.2, .2])
    assert any("product-envelope" in w for w in warnings)


def test_reports_selectors_idempotence_and_rejection():
    selectors = [COEFF, "long_entry_" + COEFF, PREFIX + COEFF,
                 "short_offset_fraction", "next_target_price_offset_fraction"]
    src = {"bot": {"long": packet({BASE: .25, COEFF: -2})}, "optimize": {"fixed_params": selectors}}
    original = deepcopy(src)
    paths = detect({}, additional_inputs=(src,))
    assert PREFIX + COEFF in paths
    with pytest.raises(ValueError) as err:
        reject({}, additional_inputs=(src,), resume=True)
    for part in (*paths, "multiplicative coefficients to additive slopes",
                 "passivbot tool migrate-config-v9 <input.json> <output.json>", "backtest",
                 "before live use", "fresh optimization"):
        assert part in str(err.value)
    out, changes, warnings, did = convert(src)
    assert src == original and did
    assert out["optimize"]["fixed_params"] == [SLOPE, "long_entry_" + SLOPE, PREFIX + SLOPE,
                                                "short_offset_base", selectors[-1]]
    rows = {r["path"]: r for r in changes}
    for key, value in entry(out["bot"]["long"]).items():
        assert rows[PREFIX + key]["new"] == value
    row = rows[PREFIX + SLOPE]
    assert row["old"] == -2 and row["new"] == -.5 and COEFF in row["reason"]
    assert any(all(term in w.lower() for term in ("bias-correction", "1m", "1h", "warmup",
                                                  "backtest", "live")) for w in warnings)
    again, changes, warnings, did = convert(out)
    assert again == out and again is not out and not did and not warnings and not changes


def test_v8_chaining_converts_base_only_group_with_historical_defaults():
    src = {"bot": {"short": packet({BASE: .4})}}
    for from_v8 in (False, True):
        out, _, _, did = convert(src, from_v8=from_v8)
        assert did
        short = entry(out["bot"]["short"])
        assert short[BASE_NEW] == .4
        assert short[SLOPE] == pytest.approx(.4 * 5.2149163)


def test_unrelated_fields_and_metadata_are_preserved():
    fields = {"entry_qty_exposure_coefficient": 4, "inventory_offset_exposure_coefficient": 5,
              "offset_log_range_ema_span_minutes": 60, "offset_log_range_ema_span_1h_candles": 24}
    src = {"bot": {"long": packet(fields, EA)}, "metadata": {"offset_fraction": -1},
           "backtest": {"scenarios": [{"overrides": {"next_target_price_offset_fraction": .2,
                                                    "next_unstuck_trigger_price_offset_fraction": .4}}]}}
    assert detect(src) == []
    assert convert(src) == (src, [], [], False)


def test_dotted_coin_patch_with_base_only_inherits_root_side_coefficients():
    src = {"bot": {"long": packet({BASE: .25, COEFF: -2})},
           "optimize": {"fixed_runtime_overrides": {
               "coin_overrides.BTC." + PREFIX + BASE: .5}}}
    out = convert(src)[0]
    assert out["optimize"]["fixed_runtime_overrides"]["coin_overrides.BTC." + PREFIX + SLOPE] == -1
    # Standalone scenario on coin_overrides inherits root side base cleanly.
    scen_src = {"bot": {"long": packet({BASE: .25, COEFF: -2})},
                "backtest": {"scenarios": [{"overrides": {
                    "coin_overrides": {"BTC": {"bot": {"long": packet({COEFF: 4})}}}}}]}}
    scen_out = convert(scen_src)[0]
    btc = scen_out["backtest"]["scenarios"][0]["overrides"]["coin_overrides"]["BTC"]
    assert entry(btc["bot"]["long"])[SLOPE] == 1
    # Combining both in one config conflicts (standalone 0.25*4=1.0 vs optimizer 0.5*4=2.0).
    conflict = {**src, "backtest": scen_src["backtest"]}
    with pytest.raises(ValueError, match="Conflicting scenario conversion"):
        convert(conflict)


def test_cross_section_selectors_reject_only_overlapping_groups():
    src = {"optimize": {"fixed_params": ["*.entry." + COEFF, PREFIX + SLOPE]}}
    with pytest.raises(ValueError) as err:
        convert(src)
    assert "*.entry." + COEFF in str(err.value) and PREFIX + SLOPE in str(err.value)
    src["optimize"]["fixed_params"][0] = "*.close." + COEFF
    assert convert(src)[0]["optimize"]["fixed_params"] == ["*.close." + SLOPE, PREFIX + SLOPE]


def test_unbounded_base_uses_effective_optimizer_runtime_pin():
    src = {"bot": {"global": packet({BASE: .1})}, "optimize": {
        "fixed_runtime_overrides": {PREFIX + BASE: .5},
        "bounds": {"long_entry_" + COEFF: [-1, 5, .2]},
    }}
    out, _, warnings, _ = convert(src)
    assert out["optimize"]["bounds"]["long_entry_" + SLOPE] == [-.5, 2.5, .1]
    assert not any("approximation" in w for w in warnings)
    # Searched slope MUST NOT be pinned by fixed_runtime_overrides; unsearched siblings ARE scaled.
    fixed = out["optimize"]["fixed_runtime_overrides"]
    assert PREFIX + BASE_NEW in fixed and fixed[PREFIX + BASE_NEW] == .5
    assert PREFIX + SLOPE not in fixed
    assert fixed[PREFIX + "threshold_log_range_1m_slope"] == pytest.approx(.5 * 18.159537)
    assert fixed[PREFIX + "threshold_exposure_ratio_slope"] == pytest.approx(.5 * 2.1248844)


def pre_change_v9():
    return {"config_version": "v9.0.0", "bot": {"long": packet({BASE: .02, COEFF: 7})}}


@pytest.mark.parametrize("version", [f"v8.{minor}.0" for minor in range(7)])
def test_released_volatility_through_both_migration_entry_points(version):
    from config import prepare_config
    from config.migrations.v9 import migrate_v8_to_v9
    from tools.migrate_config_v9 import migrate

    fields = {"threshold_base_pct": .02, "threshold_volatility_1h_weight": 7}
    bounds = {"threshold_base_pct": [.01, .04], "threshold_volatility_1h_weight": [-2, 5]}
    source = {"config_version": version, "bot": {"long": packet(fields), "short": {}},
              "live": {"hsl_signal_mode": "coin"}, "backtest": {},
              "optimize": {"scoring": [], "limits": [], "bounds": {"long": packet(bounds)}}}
    for migrate_source in (migrate_v8_to_v9, migrate):
        result = migrate_source(source, memory_span_minutes=123.5)
        prepared = prepare_config(result.config, verbose=False)
        assert prepared["config_version"] == "v9.0.0"
        short = entry(prepared["bot"]["short"])
        for suffix in ("base", "exposure_ratio_slope", "log_range_1m_slope", "log_range_1h_slope"):
            assert short["retracement_" + suffix] == 0.0
        assert entry(prepared["bot"]["long"])[SLOPE] == .02 * 7
        assert entry(prepared["optimize"]["bounds"]["long"])[SLOPE] == [-.08, .2]
        assert any("bias-correction" in w.lower() for w in result.warnings)
        assert any("product-envelope" in w for w in result.warnings)


def test_cli_volatility_report_write_reload_and_second_conversion(tmp_path):
    import json
    from config.load import load_prepared_config
    from tools.migrate_config_v9 import main

    source, output, report, again = [tmp_path / (name + ".json")
                                     for name in ("source", "output", "report", "again")]
    source.write_text(json.dumps(pre_change_v9()))
    args = [str(source), str(output)]
    assert main([*args, "--report", str(report), "--dry-run"]) == 0
    assert not output.exists()
    detail = json.loads(report.read_text())
    assert any("bias-correction" in w.lower() for w in detail["warnings"])
    assert any(row["path"] == PREFIX + SLOPE and row["new"] == .02 * 7
               for row in detail["changes"])
    assert main(args) == 0
    assert entry(load_prepared_config(str(output))["bot"]["long"])[SLOPE] == .02 * 7
    assert main([str(output), str(again)]) == 0
    assert json.loads(again.read_text()) == json.loads(output.read_text())


def assert_migration_guidance(error, old_field):
    for text in (old_field, "volatility-scaling formula changed",
                 "passivbot tool migrate-config-v9 <input.json> <output.json>",
                 "backtest the converted config before live use"):
        assert text in str(error.value)


@pytest.mark.parametrize("location", ["root", "coin", "bound", "scenario", "ea"])
def test_normal_load_rejects_pre_change_fields(tmp_path, location):
    import json
    from config.load import load_prepared_config, prepare_config

    config = {"config_version": "v9.0.0"}
    field = "offset_fraction" if location == "ea" else COEFF
    patch = packet({COEFF: 2})
    if location == "coin":
        config["coin_overrides"] = {"BTC": {"bot": {"long": patch}}}
    elif location == "bound":
        config["optimize"] = {"bounds": {"long": packet({COEFF: [1, 2]})}}
    elif location == "scenario":
        config["backtest"] = {"scenarios": [{"label": "old", "overrides": {PREFIX + COEFF: 2}}]}
    else:
        config["bot"] = {"long": patch if location == "root" else packet({field: .02}, EA)}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(config))
    for load, arg in ((load_prepared_config, str(path)), (prepare_config, config)):
        with pytest.raises(ValueError) as err:
            load(arg, verbose=False)
        assert_migration_guidance(err, field)


@pytest.mark.parametrize("backend", ["pymoo", "native", "results"])
def test_optimizer_resume_rejects_pre_change_volatility(tmp_path, backend):
    import msgpack
    import pickle
    from config import get_template_config, prepare_config
    from optimization import native_checkpoint, pymoo_checkpoint
    from optimize import _validate_resume_results

    current = prepare_config(get_template_config(), verbose=False)
    old = pre_change_v9()
    if backend == "results":
        (tmp_path / "all_results.bin").write_bytes(msgpack.packb(old))
        with pytest.raises(ValueError) as err:
            _validate_resume_results(str(tmp_path), current)
    else:
        module = native_checkpoint if backend == "native" else pymoo_checkpoint
        path = tmp_path / "checkpoint.pkl"
        path.write_bytes(pickle.dumps({"resume_config": old}))
        with pytest.raises(ValueError) as err:
            module.load_checkpoint(path, current)
    assert_migration_guidance(err, COEFF)
    assert "fresh optimization" in str(err.value)


def test_review_migration_regressions_overlays_bounds_validation_and_files(tmp_path):
    import json
    from config import prepare_config
    from optimization.warmup import _finalize_optimizer_vector_config
    from tools.migrate_config_v9 import migrate

    # 1. Base-only fixed_runtime_overrides + searched coefficient: candidate evaluation reaches both endpoints.
    base_pin_cfg = {
        "config_version": "v9.0.0",
        "bot": {"long": packet({BASE: 0.1, COEFF: 2.0})},
        "optimize": {
            "fixed_runtime_overrides": {PREFIX + BASE: 0.5},
            "bounds": {"long": packet({COEFF: [1.0, 5.0]})},
        },
    }
    converted, _, warnings, _ = convert(base_pin_cfg)
    assert converted["optimize"]["bounds"]["long"]["strategy"][TM]["entry"][SLOPE] == [0.5, 2.5]
    assert PREFIX + SLOPE not in converted["optimize"]["fixed_runtime_overrides"]
    for endpoint in (0.5, 2.5):
        cand = prepare_config(converted, verbose=False)
        cand["bot"]["long"]["strategy"][TM]["entry"][SLOPE] = endpoint
        finalized = _finalize_optimizer_vector_config(cand)
        assert finalized["bot"]["long"]["strategy"][TM]["entry"][BASE_NEW] == pytest.approx(0.5)
        assert finalized["bot"]["long"]["strategy"][TM]["entry"][SLOPE] == pytest.approx(endpoint)

    # 2. fixed_runtime_overrides base pin wins over optimize.bounds base range when computing slope bounds.
    pin_over_bound = {
        "bot": {"long": packet({BASE: 0.1, COEFF: 2.0})},
        "optimize": {
            "fixed_runtime_overrides": {PREFIX + BASE: 0.5},
            "bounds": {"long": packet({BASE: [0.01, 0.05], COEFF: [1.0, 10.0]})},
        },
    }
    out_pob, _, _, _ = convert(pin_over_bound)
    assert entry(out_pob["optimize"]["bounds"]["long"])[SLOPE] == [0.5, 5.0]

    # 3. Coefficient-only fixed_runtime_overrides + searched base: does NOT pin base, emits approximation warning.
    coeff_pin_cfg = {
        "bot": {"long": packet({BASE: 0.03, COEFF: 5.0})},
        "optimize": {
            "fixed_runtime_overrides": {PREFIX + COEFF: 7.0},
            "bounds": {"long": packet({BASE: [0.01, 0.05]})},
        },
    }
    out_cp, _, cp_warnings, _ = convert(coeff_pin_cfg)
    assert PREFIX + BASE_NEW not in out_cp["optimize"]["fixed_runtime_overrides"]
    assert out_cp["optimize"]["fixed_runtime_overrides"][PREFIX + SLOPE] == pytest.approx(0.21)
    assert any("best_effort_bounds" in w for w in cp_warnings)

    # 4. Equal-endpoint fixed base bound differing from stored base emits exact [lo*c, lo*c] without warning.
    fixed_base_bound = {
        "bot": {"long": packet({BASE: 0.1, COEFF: 2.0})},
        "optimize": {"bounds": {"long": packet({BASE: [0.5, 0.5]})}},
    }
    out_fbb, _, fbb_warnings, _ = convert(fixed_base_bound)
    assert entry(out_fbb["optimize"]["bounds"]["long"])[SLOPE] == [1.0, 1.0]
    assert not any("best_effort_bounds" in w for w in fbb_warnings)

    # 5. Scenario base differing from optimizer base while coefficient is searched preserves
    # standalone scenario slopes and warns that optimizer suite search cannot scale them.
    scen_search_warn = {
        "bot": {"global": packet({BASE: 0.1, COEFF: 2.0})},
        "optimize": {
            "fixed_runtime_overrides": {PREFIX + BASE: 0.5},
            "bounds": {"long": packet({COEFF: [-1.0, 5.0]})},
        },
        "backtest": {"scenarios": [{"overrides": {PREFIX + BASE: 0.2}}]},
    }
    out_ssw, _, ssw_warnings, _ = convert(scen_search_warn)
    assert out_ssw["backtest"]["scenarios"][0]["overrides"][PREFIX + SLOPE] == pytest.approx(0.4)
    assert any("best_effort_bounds" in w for w in ssw_warnings)

    # 6. Cross-layer mixed old/new names are rejected with both paths.
    cross_mix = {
        "bot": {
            "global": packet({COEFF: 5.0}),
            "long": packet({"threshold_log_range_1m_slope": 0.2}),
        }
    }
    with pytest.raises(ValueError) as err:
        convert(cross_mix)
    assert "bot.global" in str(err.value) and "bot.long" in str(err.value)

    # 7. Scalar, 1-element, and [lo, hi, None] bounds are accepted.
    bound_shapes = {
        "bot": {"long": packet({BASE: 0.1, COEFF: 2.0})},
        "optimize": {
            "bounds": {
                "long": packet({
                    BASE: 0.2,
                    COEFF: [1.0, 5.0, None],
                    "threshold_log_range_1m_coefficient": [3.0],
                })
            }
        },
    }
    out_bs, _, _, _ = convert(bound_shapes)
    assert entry(out_bs["optimize"]["bounds"]["long"])[SLOPE] == pytest.approx([0.2, 1.0])
    assert entry(out_bs["optimize"]["bounds"]["long"])["threshold_log_range_1m_slope"] == pytest.approx([0.6, 0.6])

    # 8. Boolean coefficient is rejected before multiplying.
    bool_coeff = {"bot": {"long": packet({BASE: 0.01, COEFF: True})}}
    with pytest.raises(ValueError, match="finite numeric"):
        convert(bool_coeff)

    # 9. Split global coefficient bound across differing side bases + fixed_params with searched base warn.
    split_global = {
        "bot": {"global": packet({BASE: 0.03}), "long": packet({BASE: 0.01})},
        "optimize": {"bounds": {"global": packet({COEFF: [1.0, 10.0]})}},
    }
    _, _, split_warnings, _ = convert(split_global)
    assert any("best_effort_bounds" in w for w in split_warnings)

    fixed_param_approx = {
        "bot": {"long": packet({BASE: 0.02, COEFF: 5.0})},
        "optimize": {
            "fixed_params": ["bot.long.strategy.trailing_martingale.entry." + COEFF],
            "bounds": {"long": packet({BASE: [0.01, 0.05], COEFF: [1.0, 10.0]})},
        },
    }
    _, _, fp_warnings, _ = convert(fixed_param_approx)
    assert any("best_effort_bounds" in w for w in fp_warnings)

    # 10. Released v8.6 coin override file with short -0.01 retracement sentinel AND v9 scenario file materialize cleanly.
    v8_coin_path = tmp_path / "btc_v8.json"
    v8_coin_path.write_text(json.dumps({
        "config_version": "v8.6.0",
        "bot": {
            "short": {
                "strategy": {
                    "trailing_martingale": {
                        "entry": {
                            "retracement_base_pct": -0.01,
                            "retracement_volatility_1h_weight": 5.0,
                        }
                    }
                }
            }
        },
    }))
    v8_root = {
        "config_version": "v8.6.0",
        "bot": {"long": {}, "short": {}},
        "live": {"hsl_signal_mode": "coin"},
        "backtest": {},
        "optimize": {"scoring": [], "limits": [], "bounds": {}},
        "coin_overrides": {"BTC": {"override_config_path": str(v8_coin_path)}},
    }
    v8_res = migrate(v8_root, base_config_path=str(tmp_path / "root.json"), memory_span_minutes=60.0)
    assert not detect(v8_res.config)
    btc_short_entry = entry(v8_res.config["coin_overrides"]["BTC"]["bot"]["short"])
    assert btc_short_entry["retracement_base"] == 0.0
    assert btc_short_entry["retracement_log_range_1h_slope"] == 0.0

    v9_scen_coin = tmp_path / "eth_v9.json"
    v9_scen_coin.write_text(json.dumps({
        "config_version": "v9.0.0",
        "bot": {"long": packet({BASE: 0.02, COEFF: 4.0})},
    }))
    v9_with_scen_file = {
        "config_version": "v9.0.0",
        "bot": {"long": packet({BASE: 0.01, COEFF: 2.0})},
        "backtest": {
            "scenarios": [{
                "label": "eth_file",
                "overrides": {"coin_overrides": {"ETH": {"override_config_path": str(v9_scen_coin)}}},
            }]
        },
    }
    v9_res = migrate(v9_with_scen_file, base_config_path=str(tmp_path / "v9_root.json"))
    assert not detect(v9_res.config)
    eth_scen = v9_res.config["backtest"]["scenarios"][0]["overrides"]["coin_overrides"]["ETH"]
    assert entry(eth_scen["bot"]["long"])[SLOPE] == pytest.approx(0.08)

    # 11. Inherited scenario conflict (global scenario base vs long fixed coeff) rejects.
    inherited_conflict = {
        "bot": {"global": packet({BASE: 0.1, COEFF: 2.0})},
        "optimize": {"fixed_runtime_overrides": {PREFIX + COEFF: 5.0}},
        "backtest": {"scenarios": [{"overrides": {"bot": {"global": packet({BASE: 0.3})}}}]},
    }
    with pytest.raises(ValueError, match="Conflicting scenario conversion"):
        convert(inherited_conflict)

    # 12. v9 fixed_runtime_overrides coin file reference flattens to leaf keys and passes migrate().
    v9_root_eth = tmp_path / "eth_v9_root.json"
    v9_root_eth.write_text(json.dumps({
        "config_version": "v9.0.0",
        "bot": {"long": packet({BASE: 0.01, COEFF: 2.0})},
    }))
    v9_fixed_file = {
        "config_version": "v9.0.0",
        "bot": {"long": packet({BASE: 0.01, COEFF: 2.0})},
        "coin_overrides": {"ETH": {"override_config_path": str(v9_root_eth)}},
        "optimize": {
            "fixed_runtime_overrides": {
                "coin_overrides.ETH.override_config_path": str(v9_scen_coin),
            }
        },
    }
    v9_fixed_res = migrate(v9_fixed_file, base_config_path=str(tmp_path / "v9_fixed_root.json"))
    assert not detect(v9_fixed_res.config)
    fixed_overrides = v9_fixed_res.config["optimize"]["fixed_runtime_overrides"]
    assert "coin_overrides" not in fixed_overrides
    assert fixed_overrides["coin_overrides.ETH." + PREFIX + SLOPE] == pytest.approx(0.08)

    # 13. Mixed old coefficient in optimize.bounds + new slope in scenario rejects.
    bounds_scen_mix = {
        "optimize": {"bounds": {"long": packet({COEFF: [1.0, 2.0]})}},
        "backtest": {"scenarios": [{"overrides": {"bot": {"long": packet({SLOPE: 0.2})}}}]},
    }
    with pytest.raises(ValueError, match="Mixed volatility field names"):
        convert(bounds_scen_mix)

    # 14. Negative retracement base still validates boolean/non-numeric coefficients.
    neg_retrace_bad_coeff = {
        "bot": {
            "long": packet({
                "retracement_base_fraction": -0.01,
                "retracement_log_range_1h_coefficient": True,
            })
        }
    }
    with pytest.raises(ValueError, match="finite numeric"):
        convert(neg_retrace_bad_coeff)


def test_reconciler_allows_dynamic_zero_base_retracement_grid_and_trailing_orders():
    from live.reconciler import (
        FatalBotException,
        _validate_rust_order_family_for_submitted_strategy,
        strategy_retracement_enabled,
        strategy_retracement_mode,
    )

    # Dynamic zero-base retracement: positive exposure slope, negative 1m slope.
    dynamic_strategy = {
        "log_range_ema_span_1h_candles": 24.0,
        "log_range_ema_span_minutes": 10.0,
        "entry": {
            "retracement_base": 0.0,
            "retracement_exposure_ratio_slope": 0.001,
            "retracement_log_range_1h_slope": 0.0,
            "retracement_log_range_1m_slope": -1.0,
        },
        "close": {
            "retracement_base": 0.0,
            "retracement_log_range_1h_slope": 1.0,
            "retracement_log_range_1m_slope": -2.0,
        },
    }
    entry_mode = strategy_retracement_mode(dynamic_strategy, "entry", context="test")
    close_mode = strategy_retracement_mode(dynamic_strategy, "close", context="test")
    assert entry_mode == "dynamic"
    assert close_mode == "dynamic"
    assert strategy_retracement_enabled(dynamic_strategy, "entry", context="test") is True
    assert strategy_retracement_enabled(dynamic_strategy, "close", context="test") is True
    # Both grid and trailing families must be accepted when mode is dynamic.
    for order_type in (
        "entry_grid_normal_long",
        "entry_trailing_normal_long",
        "close_grid_long",
        "close_trailing_long",
    ):
        _validate_rust_order_family_for_submitted_strategy(
            order_type, "trailing_martingale", entry_mode, close_mode, "test"
        )

    # Positive base stays strictly 'trailing' and still rejects grid orders.
    trailing_strategy = {
        **dynamic_strategy,
        "entry": {**dynamic_strategy["entry"], "retracement_base": 0.001},
    }
    assert strategy_retracement_mode(trailing_strategy, "entry", context="test") == "trailing"
    with pytest.raises(FatalBotException):
        _validate_rust_order_family_for_submitted_strategy(
            "entry_grid_normal_long", "trailing_martingale", "trailing", "grid", "test"
        )
    # Zero base with non-positive slopes stays strictly 'grid' and still rejects trailing orders.
    grid_strategy = {
        **dynamic_strategy,
        "entry": {"retracement_base": 0.0, "retracement_exposure_ratio_slope": 0.0},
    }
    assert strategy_retracement_mode(grid_strategy, "entry", context="test") == "grid"
    with pytest.raises(FatalBotException):
        _validate_rust_order_family_for_submitted_strategy(
            "entry_trailing_normal_long", "trailing_martingale", "grid", "grid", "test"
        )


def _eval_pre_change_distance(base, c1h, c1m, cwe, l1h, l1m, we):
    return base * max(1.0, 1.0 + c1h * l1h + c1m * l1m + cwe * we)


def _eval_additive_distance(entry_cfg, l1h, l1m, we):
    return entry_cfg["threshold_base"] + max(
        0.0,
        entry_cfg["threshold_log_range_1h_slope"] * l1h
        + entry_cfg["threshold_log_range_1m_slope"] * l1m
        + entry_cfg["threshold_exposure_ratio_slope"] * we,
    )


def _effective_coin_entry(prepared_cfg, coin, side):
    resolved = dict(entry(prepared_cfg["bot"][side]))
    coin_bot = prepared_cfg.get("coin_overrides", {}).get(coin, {}).get("bot", {})
    for layer in ("global", side):
        layer_entry = (
            coin_bot.get(layer, {})
            .get("strategy", {})
            .get(TM, {})
            .get("entry", {})
        )
        resolved.update(layer_entry)
    return resolved


def test_sparse_base_only_rejects_load_and_migrates_across_all_surfaces(tmp_path):
    import json
    from config.load import load_prepared_config, prepare_config
    from tools.migrate_config_v9 import migrate

    # Every retired base name is rejected on normal load and migrates cleanly without coefficients.
    cases = [
        (TM, "entry", "threshold_base_fraction", "threshold_base", 0.04),
        (TM, "entry", "retracement_base_fraction", "retracement_base", 0.002),
        (TM, "close", "threshold_base_fraction", "threshold_base", -0.005),
        (TM, "close", "retracement_base_fraction", "retracement_base", 0.008),
        (EA, "", "offset_fraction", "offset_base", 0.004),
    ]
    for kind, section, old_base, new_base, val in cases:
        cfg = {"config_version": "v9.0.0", "bot": {"long": packet({old_base: val}, kind, section)}}
        if kind == EA:
            cfg["bot"]["portfolio"] = {"strategy_kind": EA}
        with pytest.raises(ValueError) as err:
            prepare_config(deepcopy(cfg), verbose=False)
        assert_migration_guidance(err, old_base)
        migrated = migrate(cfg).config
        assert not detect(migrated)
        prepared = prepare_config(migrated, verbose=False)
        sec = prepared["bot"]["long"]["strategy"][kind]
        if section:
            sec = sec[section]
        assert sec[new_base] == pytest.approx(val)

    # Sparse pre-change referenced coin file containing only threshold_base_fraction.
    coin_file = tmp_path / "btc_sparse.json"
    coin_file.write_text(json.dumps({
        "config_version": "v9.0.0",
        "bot": {"long": packet({BASE: 0.4})},
    }))
    root_cfg = {
        "config_version": "v9.0.0",
        "bot": {"global": packet({BASE: 0.1, COEFF: 2.0})},
        "coin_overrides": {"BTC": {"override_config_path": str(coin_file)}},
    }
    root_path = tmp_path / "root.json"
    root_path.write_text(json.dumps(root_cfg))
    with pytest.raises(ValueError) as err:
        load_prepared_config(str(root_path), verbose=False)
    assert_migration_guidance(err, BASE)

    migrated = migrate(root_cfg, base_config_path=str(root_path)).config
    assert not detect(migrated)
    btc_entry = entry(migrated["coin_overrides"]["BTC"]["bot"]["long"])
    assert btc_entry[BASE_NEW] == pytest.approx(0.4)
    assert btc_entry[SLOPE] == pytest.approx(0.8)


def test_scenario_coin_file_switch_preserves_unrelated_coins_and_inline_risk(tmp_path):
    import json
    from config.load import prepare_config
    from suite_runner import apply_scenario_overrides
    from tools.migrate_config_v9 import migrate

    btc_root_file = tmp_path / "btc_root.json"
    btc_root_file.write_text(json.dumps({
        "config_version": "v9.0.0",
        "bot": {"long": packet({BASE: 0.1, COEFF: 2.0})},
    }))
    btc_scen_file = tmp_path / "btc_scen.json"
    btc_scen_file.write_text(json.dumps({
        "config_version": "v9.0.0",
        "bot": {"long": packet({BASE: 0.4})},
    }))
    root_cfg = {
        "config_version": "v9.0.0",
        "bot": {"global": packet({BASE: 0.05, COEFF: 3.0})},
        "coin_overrides": {
            "BTC": {
                "override_config_path": str(btc_root_file),
                "bot": {"long": {"wallet_exposure_limit_ratio": 0.25}},
            },
            "ETH": {
                "bot": {"long": {"wallet_exposure_limit_ratio": 0.3}},
            },
        },
        "backtest": {
            "scenarios": [{
                "label": "switch_btc",
                "overrides": {
                    "coin_overrides.BTC.override_config_path": str(btc_scen_file),
                },
            }]
        },
    }
    res = migrate(root_cfg, base_config_path=str(tmp_path / "root.json"))
    assert not detect(res.config)
    prepared = prepare_config(res.config, verbose=False)
    scen_overrides = res.config["backtest"]["scenarios"][0]["overrides"]
    apply_scenario_overrides(prepared, scen_overrides)

    # ETH and BTC inline risk overrides MUST survive the scenario file switch.
    assert prepared["coin_overrides"]["ETH"]["bot"]["long"]["wallet_exposure_limit_ratio"] == pytest.approx(0.3)
    assert prepared["coin_overrides"]["BTC"]["bot"]["long"]["wallet_exposure_limit_ratio"] == pytest.approx(0.25)
    btc_eff = _effective_coin_entry(prepared, "BTC", "long")
    assert btc_eff[BASE_NEW] == pytest.approx(0.4)
    assert btc_eff[SLOPE] == pytest.approx(1.2)


def test_side_coeff_only_preserves_base_inheritance_for_fixed_runtime_overrides():
    from config.load import prepare_config
    from optimization.warmup import _finalize_optimizer_vector_config

    # Exact review case: global base=0.02, long authors only 1h coeff=2,
    # fixed_runtime_overrides sets global base=0.04.
    g_c1h, g_c1m, g_cwe = 5.2149163, 18.159537, 2.1248844
    l_c1h = 2.0
    src = {
        "config_version": "v9.0.0",
        "bot": {
            "global": packet({BASE: 0.02}),
            "long": packet({COEFF: l_c1h}),
        },
        "optimize": {
            "fixed_runtime_overrides": {GLOBAL_PREFIX + BASE: 0.04},
        },
    }
    converted, _, _, did = convert(src)
    assert did and not detect(converted)

    # Long layer MUST NOT materialize an inherited base pin or unauthored sibling slopes.
    long_root = entry(converted["bot"]["long"])
    assert BASE_NEW not in long_root
    assert "threshold_log_range_1m_slope" not in long_root
    assert "threshold_exposure_ratio_slope" not in long_root
    assert long_root[SLOPE] == pytest.approx(0.02 * l_c1h)

    prepared = prepare_config(converted, verbose=False)
    finalized = _finalize_optimizer_vector_config(prepared)

    long_eff = entry(finalized["bot"]["long"])
    short_eff = entry(finalized["bot"]["short"])
    assert long_eff[BASE_NEW] == pytest.approx(0.04)
    assert short_eff[BASE_NEW] == pytest.approx(0.04)

    for l1h, l1m, we in ((0.0, 0.0, 0.0), (0.015, 0.002, 0.5), (0.04, 0.005, 1.2)):
        assert _eval_additive_distance(long_eff, l1h, l1m, we) == pytest.approx(
            _eval_pre_change_distance(0.04, l_c1h, g_c1m, g_cwe, l1h, l1m, we), rel=1e-12
        )
        assert _eval_additive_distance(short_eff, l1h, l1m, we) == pytest.approx(
            _eval_pre_change_distance(0.04, g_c1h, g_c1m, g_cwe, l1h, l1m, we), rel=1e-12
        )


def test_side_coeff_only_preserves_base_inheritance_for_scenarios():
    from config.load import prepare_config
    from suite_runner import apply_scenario_overrides

    g_c1h, g_c1m, g_cwe = 5.2149163, 18.159537, 2.1248844
    l_c1h = 2.0
    src = {
        "config_version": "v9.0.0",
        "bot": {
            "global": packet({BASE: 0.02}),
            "long": packet({COEFF: l_c1h}),
        },
        "backtest": {
            "scenarios": [{
                "label": "wider_global_base",
                "overrides": {GLOBAL_PREFIX + BASE: 0.04},
            }]
        },
    }
    converted, _, _, did = convert(src)
    assert did and not detect(converted)
    assert BASE_NEW not in entry(converted["bot"]["long"])

    prepared = prepare_config(converted, verbose=False)
    apply_scenario_overrides(prepared, converted["backtest"]["scenarios"][0]["overrides"])

    long_eff = entry(prepared["bot"]["long"])
    short_eff = entry(prepared["bot"]["short"])
    assert long_eff[BASE_NEW] == pytest.approx(0.04)
    assert short_eff[BASE_NEW] == pytest.approx(0.04)

    for l1h, l1m, we in ((0.0, 0.0, 0.0), (0.015, 0.002, 0.5), (0.04, 0.005, 1.2)):
        assert _eval_additive_distance(long_eff, l1h, l1m, we) == pytest.approx(
            _eval_pre_change_distance(0.04, l_c1h, g_c1m, g_cwe, l1h, l1m, we), rel=1e-12
        )
        assert _eval_additive_distance(short_eff, l1h, l1m, we) == pytest.approx(
            _eval_pre_change_distance(0.04, g_c1h, g_c1m, g_cwe, l1h, l1m, we), rel=1e-12
        )


def test_coin_override_coeff_only_preserves_base_inheritance_and_scales_under_overlays():
    from config.load import prepare_config
    from optimization.warmup import _finalize_optimizer_vector_config
    from suite_runner import apply_scenario_overrides

    g_c1h, g_c1m, g_cwe = 5.2149163, 18.159537, 2.1248844
    l_c1h = 2.0
    btc_c1h = 3.0

    # Variant A: coin override authors only 1h coeff; fixed_runtime_overrides overrides global base
    # even while optimize.bounds searches bot.long's 1h coefficient (bounds must not block coin scaling).
    fixed_src = {
        "config_version": "v9.0.0",
        "bot": {
            "global": packet({BASE: 0.02}),
            "long": packet({COEFF: l_c1h}),
        },
        "coin_overrides": {
            "BTC": {"bot": {"long": packet({COEFF: btc_c1h})}},
        },
        "optimize": {
            "fixed_runtime_overrides": {GLOBAL_PREFIX + BASE: 0.04},
            "bounds": {"long": packet({COEFF: [1.0, 5.0]})},
        },
    }
    fixed_conv, _, _, _ = convert(fixed_src)
    assert not detect(fixed_conv)
    btc_root = entry(fixed_conv["coin_overrides"]["BTC"]["bot"]["long"])
    assert BASE_NEW not in btc_root
    assert "threshold_log_range_1m_slope" not in btc_root
    assert "threshold_exposure_ratio_slope" not in btc_root
    assert btc_root[SLOPE] == pytest.approx(0.02 * btc_c1h)

    fixed_prep = prepare_config(fixed_conv, verbose=False)
    fixed_prep["bot"]["long"]["strategy"][TM]["entry"][SLOPE] = 0.04 * 4.0  # candidate searches long 1h slope
    fixed_final = _finalize_optimizer_vector_config(fixed_prep)
    btc_fixed_eff = _effective_coin_entry(fixed_final, "BTC", "long")
    sol_fixed_eff = _effective_coin_entry(fixed_final, "SOL", "long")
    assert btc_fixed_eff[BASE_NEW] == pytest.approx(0.04)
    assert btc_fixed_eff[SLOPE] == pytest.approx(0.04 * btc_c1h)
    assert sol_fixed_eff[SLOPE] == pytest.approx(0.04 * 4.0)
    for l1h, l1m, we in ((0.0, 0.0, 0.0), (0.015, 0.002, 0.5), (0.04, 0.005, 1.2)):
        assert _eval_additive_distance(btc_fixed_eff, l1h, l1m, we) == pytest.approx(
            _eval_pre_change_distance(0.04, btc_c1h, g_c1m, g_cwe, l1h, l1m, we), rel=1e-12
        )

    # Variant B: coin override authors only 1h coeff; scenario overrides global base.
    scen_src = {
        "config_version": "v9.0.0",
        "bot": {
            "global": packet({BASE: 0.02}),
            "long": packet({COEFF: l_c1h}),
        },
        "coin_overrides": {
            "BTC": {"bot": {"long": packet({COEFF: btc_c1h})}},
        },
        "backtest": {
            "scenarios": [{
                "label": "wider_global_base",
                "overrides": {GLOBAL_PREFIX + BASE: 0.04},
            }]
        },
    }
    scen_conv, _, _, _ = convert(scen_src)
    assert not detect(scen_conv)
    assert BASE_NEW not in entry(scen_conv["coin_overrides"]["BTC"]["bot"]["long"])

    scen_prep = prepare_config(scen_conv, verbose=False)
    apply_scenario_overrides(scen_prep, scen_conv["backtest"]["scenarios"][0]["overrides"])
    btc_scen_eff = _effective_coin_entry(scen_prep, "BTC", "long")
    sol_scen_eff = _effective_coin_entry(scen_prep, "SOL", "long")
    assert btc_scen_eff[BASE_NEW] == pytest.approx(0.04)
    for l1h, l1m, we in ((0.0, 0.0, 0.0), (0.015, 0.002, 0.5), (0.04, 0.005, 1.2)):
        assert _eval_additive_distance(btc_scen_eff, l1h, l1m, we) == pytest.approx(
            _eval_pre_change_distance(0.04, btc_c1h, g_c1m, g_cwe, l1h, l1m, we), rel=1e-12
        )
        assert _eval_additive_distance(sol_scen_eff, l1h, l1m, we) == pytest.approx(
            _eval_pre_change_distance(0.04, l_c1h, g_c1m, g_cwe, l1h, l1m, we), rel=1e-12
        )

    # Variant C: sparse coin-authored base with zero global coeff + scenario activating global coeff
    # must backfill only the targeted coin slope so runtime apply_scenario_overrides succeeds.
    zero_coeff_src = {
        "config_version": "v9.0.0",
        "bot": {"global": packet({BASE: 0.02, COEFF: 0.0})},
        "coin_overrides": {
            "ETH": {"bot": {"long": packet({BASE: 0.05})}},
        },
        "backtest": {
            "scenarios": [{
                "label": "enable_1h_coeff",
                "overrides": {GLOBAL_PREFIX + COEFF: 2.0},
            }]
        },
    }
    zc_conv, _, _, _ = convert(zero_coeff_src)
    assert not detect(zc_conv)
    zc_prep = prepare_config(zc_conv, verbose=False)
    apply_scenario_overrides(zc_prep, zc_conv["backtest"]["scenarios"][0]["overrides"])
    eth_eff = _effective_coin_entry(zc_prep, "ETH", "long")
    non_eth_eff = entry(zc_prep["bot"]["long"])
    for l1h, l1m, we in ((0.0, 0.0, 0.0), (0.02, 0.001, 0.4)):
        assert _eval_additive_distance(eth_eff, l1h, l1m, we) == pytest.approx(
            _eval_pre_change_distance(0.05, 2.0, g_c1m, g_cwe, l1h, l1m, we), rel=1e-12
        )
        assert _eval_additive_distance(non_eth_eff, l1h, l1m, we) == pytest.approx(
            _eval_pre_change_distance(0.02, 2.0, g_c1m, g_cwe, l1h, l1m, we), rel=1e-12
        )
