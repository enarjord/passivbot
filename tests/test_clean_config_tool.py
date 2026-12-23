"""Offline cleanup contracts and safe file/directory publication."""
from config.universe import require_side_universe_sources
from config.universe import set_side_universe_sources

from copy import deepcopy
import json
import os
from pathlib import Path
import random
import stat
import subprocess
import sys

import pytest

from config.hsl import generated_template
from config.load import prepare_config
from config.project import project_config
from config.result_records import build_result_record
from config.schema import CONFIG_SCHEMA_VERSION, get_expanded_config_prototype, get_template_config
from config_utils import sanitize_prepared_config_for_dump
from json_utils import json_dumps_streamlined, reformat_json_text
from passivbot_cli.main import main as cli_main
from tools.clean_config import (
    atomic_write,
    cleanup_config,
    discover_files,
    main,
    normalize_export_numbers,
    render_source,
)
from tools.migrate_config_v9 import main as migrate_config_v9_main

EXAMPLE_CONFIGS = sorted(
    (Path(__file__).resolve().parents[1] / "configs" / "examples").glob("*.json")
)


def write_config(path, cfg=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(get_template_config() if cfg is None else cfg), encoding="utf-8"
    )
    return path


def pareto_record():
    config = {
        "config_version": CONFIG_SCHEMA_VERSION,
        "bot": {
            "long": {
                "enabled": True,
                "risk": {"max_positions": 3, "total_wallet_exposure_limit_ratio": 1.25},
                "strategy": {"trailing_martingale": {"entry": {"ema_span_0_minutes": 423.5}}},
            },
        },
        "coin_overrides": {
            "ETH": {"bot": {"long": {"risk": {"unstuck": {"ema_span_0_minutes": 790.0}}}}},
        },
        "backtest": {
            "scenarios": [{
                "label": "base", "coins": ["BTC"],
                "overrides": {"bot.long.risk.unstuck.loss_allowance_fraction": 0.12},
            }],
        },
        "optimize": {
            "bounds": {"long": {"risk": {"unstuck": {"ema_span_0_minutes": [17.5, 35.0]}}}},
            "scoring": [{"metric": "cagr_fraction_strategy_equity", "goal": "max"}],
        },
    }
    return build_result_record(
        config, metrics={"objectives": {}}, suite_metrics={"base": {}},
        provenance={"backtest_coins": {"combined": ["SOL"]}},
    )


@pytest.mark.parametrize("mode", ["full", "live", "backtest", "optimize", "compact", "resolved"])
def test_pareto_without_live_in_place_roundtrip(tmp_path, mode):
    record = pareto_record()
    cfg = record["config"]
    path = write_config(tmp_path / "pareto.json", record)
    args = ["tool", "clean-config", str(path)]
    if mode != "full":
        args.extend(["--mode", mode])
    assert cli_main([*args, "--in-place"]) == 0
    result = json.loads(path.read_text())
    assert result.keys().isdisjoint(record)
    assert result["bot"]["long"] == cfg["bot"]["long"]
    assert result["coin_overrides"] == cfg["coin_overrides"]
    if mode == "compact":
        assert "live" not in result
    else:
        assert result["live"]["account"] == get_template_config()["live"]["account"]
    if mode != "live":
        assert result["backtest"]["scenarios"] == cfg["backtest"]["scenarios"]
    else:
        assert "backtest" not in result
    if mode in {"live", "backtest"}:
        assert "optimize" not in result
    else:
        for field in ("bounds", "scoring"):
            assert result["optimize"][field] == cfg["optimize"][field]
    prepared = prepare_config(result, live_only=True, verbose=False)
    assert prepared["bot"]["short"]["enabled"] is False
    assert prepared["bot"]["long"]["universe"]["approved_coins"] == []
    assert cli_main([*args, "--check"]) == 0


def test_missing_live_matches_empty_live_across_config_and_result_forms():
    cfg = pareto_record()["config"]
    cfg["bot"]["global"] = {"universe": {"approved_coins": ["BTC"]}}
    expected = cleanup_config({**cfg, "live": {}})
    assert expected["bot"]["global"]["universe"]["approved_coins"] == ["BTC"]
    for source in (cfg, {"config": cfg}, {**cfg, "metrics": {}}, {"config": cfg, "analysis": {}}):
        assert cleanup_config(source) == expected
    assert "live" not in cfg


@pytest.mark.parametrize("patch", [
    {"result_version": 2}, {"provenance": None}, {"unexpected": True},
    {"config": {"config_version": CONFIG_SCHEMA_VERSION}},
    {"config": {"bot": {}}},
    {"config": {"config_version": CONFIG_SCHEMA_VERSION, "bot": []}},
    {"config": {"config_version": CONFIG_SCHEMA_VERSION, "bot": {}, "live": None}},
    {"config": {"config_version": CONFIG_SCHEMA_VERSION, "bot": {}, "optimize": {"typo": 1}}},
])
def test_invalid_pareto_prevents_in_place_batch_replacement(tmp_path, patch):
    good = write_config(tmp_path / "a.json", pareto_record())
    bad = write_config(tmp_path / "b.json", {**pareto_record(), **patch})
    before = good.read_bytes(), bad.read_bytes()
    assert cli_main(["tool", "clean-config", str(tmp_path), "--in-place"]) == 2
    assert (good.read_bytes(), bad.read_bytes()) == before


@pytest.mark.parametrize("mode", ["full", "compact", "resolved"])
@pytest.mark.parametrize("extra", [{"live": {"account": {"user": "example"}}}, {"unrelated": 1}])
def test_unmarked_wrapper_cannot_discard_sibling_data(tmp_path, mode, extra):
    source = {"config": pareto_record()["config"], **extra}
    path = write_config(tmp_path / "mixed.json", source)
    original = path.read_bytes()
    with pytest.raises(SystemExit):
        main([str(path), "--in-place", "--mode", mode])
    assert path.read_bytes() == original


@pytest.mark.parametrize("mode", ["full", "compact", "resolved"])
def test_cleanup_rejects_nested_wrappers(mode):
    with pytest.raises(ValueError, match="nested config"):
        cleanup_config({"config": pareto_record()}, mode=mode)


@pytest.mark.parametrize("source", EXAMPLE_CONFIGS, ids=lambda path: path.name)
@pytest.mark.parametrize("mode", ["full", "live"])
def test_public_example_exports_are_reusable_and_idempotent(source, mode, tmp_path):
    original = source.read_bytes()
    destination = tmp_path / source.name
    assert main([str(source), str(destination), "--mode", mode]) == 0
    output = destination.read_text()
    assert render_source(output, source=destination, mode=mode) == output
    assert source.read_bytes() == original
    prepared = prepare_config(json.loads(output), live_only=True, verbose=False)
    assert (
        prepared['bot']["portfolio"]['strategy_kind']
        == json.loads(original)['bot']["portfolio"]['strategy_kind']
    )
    if mode == "live":
        assert "optimize" not in json.loads(output)
        assert "backtest" not in json.loads(output)


def test_full_cleanup_normalizes_result_envelope_and_preserves_authored_sources(
    tmp_path,
):
    cfg = get_template_config()
    set_side_universe_sources(cfg, 'approved_coins', "missing-coin-list.json")
    set_side_universe_sources(cfg, 'ignored_coins', "missing-ignored-list.json")
    cfg["backtest"]["end_date"] = "now"
    cfg["backtest"]["filter_by_min_effective_cost"] = None
    cfg["bot"]["long"]["risk"] = {"max_positions": 4.0}
    cfg["metrics"] = {"cagr_fraction_strategy_equity": 1.0}
    cfg["suite_metrics"] = {"base": {"cagr_fraction_strategy_equity": 1.0}}
    cfg["optimizer_anchor"] = {"seed": 7}
    cfg["optimizer_evaluation_contract"] = {"version": 5}
    cfg["backtest"]["coins"] = {"binance": ["BTCUSDT"]}
    cfg["live"]["base_config_path"] = "old-runtime-path"
    cfg["optimize"]["fixed_runtime_overrides"] = {
        "bot.long.risk.total_wallet_exposure_limit_ratio": 2.5
    }
    cfg["coin_overrides"] = {"BTC": {"live": {"account": {"leverage": 3.0}}}}
    cfg["_raw"] = {"bad": "metadata"}
    wrapper = {"config": cfg, "analysis": {"adg_fraction": 123}, "timestamp": 456}
    original = deepcopy(wrapper)
    result = cleanup_config(wrapper, base_config_path=str(tmp_path / "input.json"))
    assert wrapper == original
    assert result["config_version"] == CONFIG_SCHEMA_VERSION
    assert set(result) == {
        "config_version",
        "bot",
        "live",
        "coin_overrides",
        "backtest",
        "optimize",
        "logging",
        "monitor",
    }
    assert require_side_universe_sources(result, 'approved_coins') == {side: str(tmp_path / "missing-coin-list.json") for side in ('long', 'short')}
    assert require_side_universe_sources(result, 'ignored_coins') == {side: str(tmp_path / "missing-ignored-list.json") for side in ('long', 'short')}
    assert result["backtest"]["end_date"] == "now"
    assert result["backtest"]["filter_by_min_effective_cost"] is None
    assert result["bot"]["long"]["risk"]["max_positions"] == 4
    assert "metrics" not in result["backtest"]
    assert "coins" not in result["backtest"]
    assert "base_config_path" not in result["live"]
    assert set(result["bot"]["global"]["strategy"]) == {"trailing_martingale"}
    assert "strategy" not in result["bot"]["long"]
    assert result["coin_overrides"]["BTC"] == {"live": {"account": {"leverage": 3.0}}}
    assert (
        result["bot"]["global"]["risk"]["total_wallet_exposure_limit_ratio"]
        == cfg["bot"]["global"]["risk"]["total_wallet_exposure_limit_ratio"]
    )
    assert (
        result["optimize"]["fixed_runtime_overrides"]
        == cfg["optimize"]["fixed_runtime_overrides"]
    )
    assert cleanup_config(result) == result


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("path,value", [
    (("typo",), 1),
    (("bot", "long", "risk", "dead"), 777),
    (("bot", "long", "risk", "_raw"), {"ignored": 1}),
    (("bot", "long", "risk", "excess_allowance_mode"), "bounded"),
    (("backtest", "metrics"), {"cagr_fraction_strategy_equity": 1.0}),
    (("coin_overrides", "BTC", "_note"), "unknown"),
    (("optimize", "backend"), "deap"),
    (("live", "strategy_kind"), "trailing_grid_v7"),
])
def test_cleanup_rejects_unsupported_authored_fields_without_mutation(wrapped, path, value):
    cfg = get_template_config()
    target = cfg
    for part in path[:-1]:
        target = target.setdefault(part, {})
    target[path[-1]] = value
    source = {"config": cfg, "analysis": {}} if wrapped else cfg
    original = deepcopy(source)
    with pytest.raises((ValueError, TypeError)):
        cleanup_config(source)
    assert source == original


def test_cleanup_extracts_prepared_membership_only_from_result_records():
    cfg = get_template_config()
    cfg["backtest"]["coins"] = {"binance": ["BTCUSDT"]}
    with pytest.raises(ValueError, match="unknown configuration field"):
        cleanup_config(cfg)
    cfg["optimizer_evaluation_contract"] = {"version": 5}
    original = deepcopy(cfg)
    assert "coins" not in cleanup_config(cfg)["backtest"]
    assert cfg == original


@pytest.mark.parametrize("selector", [
    "bot.long.unstuck_ema_span_0_minutes", "long.unstuck_ema_span_0_minutes",
    "bot.long.n_positions", "bot.long.strategy.trailing_martingale.ema_span_0_minutes",
])
@pytest.mark.parametrize("container", ["pins", "scenario"])
def test_cleanup_rejects_retired_override_selectors(selector, container):
    cfg = get_template_config()
    if container == "pins":
        cfg["optimize"]["fixed_runtime_overrides"] = {selector: 7}
    else:
        cfg["backtest"]["scenarios"] = [{"label": "base", "overrides": {selector: 7}}]
    with pytest.raises((ValueError, TypeError)):
        cleanup_config(cfg)


@pytest.mark.parametrize("field,value", [
    ("threshold", 1), ("bound", 1), ("values", [0, 1]),
    ("bounds", {"min": 0, "max": 1}), ("metadata", {"value": 1}),
])
def test_cleanup_rejects_unknown_limit_fields(field, value):
    cfg = get_template_config()
    cfg["optimize"]["limits"] = [{
        "metric": "cagr_fraction_strategy_equity", "penalize_if": "less_than", "value": 0,
        field: value,
    }]
    with pytest.raises(ValueError, match="unknown configuration field"):
        cleanup_config(cfg)


@pytest.mark.parametrize("field,value", [
    ("maker", 0.001), ("taker", 0.001), ("maker_fee", 0.001),
    ("taker_fee", 0.001), ("exchange", "binance"), ("active", True),
    ("metadata", {"price_step": 1}),
])
@pytest.mark.parametrize("per_exchange", [False, True])
def test_cleanup_rejects_unknown_market_fields(field, value, per_exchange):
    cfg = get_template_config()
    settings = {"price_step": 1, field: value}
    cfg["backtest"]["market_settings"] = (
        {"overrides_by_exchange": {"binance": {"BTC": settings}}}
        if per_exchange else {"overrides": {"BTC": settings}}
    )
    with pytest.raises(ValueError, match="unknown configuration field"):
        cleanup_config(cfg)


def test_cleanup_preserves_only_declared_nullable_coin_patch_leaves():
    cfg = get_template_config()
    cfg["coin_overrides"] = {
        "BTC": {"bot": {"long": {"entry_cooldown": {"max_duration_minutes": None}}}}
    }
    original = deepcopy(cfg)
    assert cleanup_config(cfg)["coin_overrides"] == cfg["coin_overrides"]
    assert cfg == original
    cfg["coin_overrides"]["BTC"]["bot"]["long"]["entry_cooldown"]["min_duration_minutes"] = None
    with pytest.raises(TypeError, match="null"):
        cleanup_config(cfg)


@pytest.mark.parametrize("mode", ["full", "live", "backtest", "optimize"])
@pytest.mark.parametrize("input_format", ["json", "hjson"])
@pytest.mark.parametrize("max_inline", [0, 10000])
def test_cleanup_numeric_spellings_follow_field_types(mode, input_format, max_inline):
    outputs = []
    for number in (int, float):
        cfg = get_expanded_config_prototype()
        close = {"retracement_log_range_1h_slope": number(0)}
        cfg["bot"]["long"]["strategy"]["trailing_martingale"]["close"].update(close)
        cfg["bot"]["long"]["risk"]["unstuck"]["ema_span_0_minutes"] = number(60)
        cfg["bot"]["long"]["risk"]["max_positions"] = number(7)
        cfg["backtest"]["balance_sample_divider"] = number(60)
        cfg["backtest"]["starting_balance"] = 1000.25
        cfg["coin_overrides"] = {
            "BTC": {
                "bot": {
                    "long": {
                        "entry_cooldown": {
                            "max_duration_minutes": number(60),
                            "min_duration_minutes": 0.0,
                        },
                        "strategy": {"trailing_martingale": {"close": close}},
                    }
                },
                "live": {"account": {"leverage": number(3)}},
            }
        }
        cfg["backtest"]["scenarios"] = [
            {
                "label": "base",
                "overrides": {"bot.long.risk.unstuck.ema_span_0_minutes": number(60)},
            }
        ]
        cfg["optimize"]["fixed_runtime_overrides"] = {
            "bot.long.risk.unstuck.ema_span_0_minutes": number(60)
        }
        cfg["optimize"]["bounds"]["long"]["strategy"]["trailing_martingale"]["close"][
            "retracement_log_range_1h_slope"
        ] = [number(0), number(1), 0.01]
        output = render_source(
            json.dumps(cfg),
            source=Path("input.json"),
            mode=mode,
            input_format=input_format,
            max_inline=max_inline,
        )
        assert (
            render_source(
                output, source=Path("output.json"), mode=mode, max_inline=max_inline
            )
            == output
        )
        outputs.append(output)
    assert outputs[0] == outputs[1]
    result = json.loads(outputs[0])
    assert type(result["bot"]["long"]["risk"]["unstuck"]["ema_span_0_minutes"]) is float
    assert type(result["bot"]["long"]["risk"]["max_positions"]) is int
    patch = result["coin_overrides"]["BTC"]
    assert patch["bot"]["long"]["entry_cooldown"] == {
        "max_duration_minutes": 60.0,
        "min_duration_minutes": 0.0,
    }
    assert type(patch["bot"]["long"]["entry_cooldown"]["max_duration_minutes"]) is float
    assert set(patch["bot"]["long"]["strategy"]["trailing_martingale"]["close"]) == {
        "retracement_log_range_1h_slope"
    }
    assert type(patch["live"]["account"]["leverage"]) is int
    assert '"retracement_log_range_1h_slope": 0.0' in outputs[0]
    if "backtest" in result:
        assert type(result["backtest"]["balance_sample_divider"]) is int
        assert result["backtest"]["starting_balance"] == 1000.25
        overrides = result["backtest"]["scenarios"][0]["overrides"]
        assert type(overrides["bot.long.risk.unstuck.ema_span_0_minutes"]) is float
    if "optimize" in result:
        pins = result["optimize"]["fixed_runtime_overrides"]
        assert type(pins["bot.long.risk.unstuck.ema_span_0_minutes"]) is float
        bounds = result["optimize"]["bounds"]["long"]
        weight_bounds = bounds["strategy"]["trailing_martingale"]["close"][
            "retracement_log_range_1h_slope"
        ]
        assert all(type(value) is float for value in weight_bounds)
        assert all(type(value) is int for value in bounds["risk"]["max_positions"])


def test_cli_check_and_in_place_standardize_numeric_spelling(tmp_path):
    source = tmp_path / "config.json"
    cfg = get_template_config()
    close = {"retracement_log_range_1h_slope": 0}
    cfg["coin_overrides"] = {
        "BTC": {
            "bot": {"long": {"strategy": {"trailing_martingale": {"close": close}}}}
        }
    }
    expected = render_source(json.dumps(cfg), source=source, mode="full")
    noncanonical = json.loads(expected)
    noncanonical["coin_overrides"] = cfg["coin_overrides"]
    original = json_dumps_streamlined(noncanonical, max_inline=72, sort_keys=True) + "\n"
    assert original != expected
    source.write_text(original)
    assert main([str(source), "--check"]) == 1
    assert source.read_text() == original
    assert main([str(source), "--in-place"]) == 0
    assert source.read_text() == expected
    assert main([str(source), "--check"]) == 0


@pytest.mark.parametrize("mode", ["full", "backtest", "optimize"])
@pytest.mark.parametrize(
    "selector,value,expected_type",
    [
        ("bot.long.risk.unstuck.ema_span_0_minutes", 60, float),
        ("bot.portfolio.risk.loss_realization.memory_ema_span_minutes", 60, float),
        ("bot.portfolio.risk.loss_realization.loss_gate.max_realized_drawdown_fraction", 0, float),
        ("bot.long.risk.max_positions", 7, int),
        ("bot.long.strategy.trailing_martingale.entry.ema_span_0_minutes", 60, float),
        ("coin_overrides.BTC.bot.long.risk.unstuck.ema_span_0_minutes", 60, float),
        ("coin_overrides.BTC.live.account.leverage", 3, int),
    ],
)
def test_cleanup_resolves_override_selector_numeric_types(
    mode, selector, value, expected_type
):
    outputs = []
    for number in (int, float):
        cfg = get_template_config()
        cfg["coin_overrides"] = {
            "BTC": {
                "bot": {"long": {"risk": {"unstuck": {"ema_span_0_minutes": 60.25}}}},
                "live": {"account": {"leverage": 3}},
            }
        }
        cfg["optimize"]["fixed_runtime_overrides"] = {selector: number(value)}
        cfg["backtest"]["scenarios"] = [
            {"label": "base", "overrides": {selector: number(value)}}
        ]
        output = render_source(json.dumps(cfg), source=Path("input.json"), mode=mode)
        result = json.loads(output)
        exported_selector = selector
        overrides = result["backtest"]["scenarios"][0]["overrides"]
        assert type(overrides[exported_selector]) is expected_type
        if "optimize" in result:
            pins = result["optimize"]["fixed_runtime_overrides"]
            assert type(pins[exported_selector]) is expected_type
        assert render_source(output, source=Path("input.json"), mode=mode) == output
        outputs.append(output)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("mode", ["full", "backtest", "optimize"])
def test_cleanup_normalizes_dynamic_market_setting_numeric_types(mode):
    outputs = []
    fields = (
        "price_step", "qty_step", "min_qty", "min_cost", "c_mult",
    )
    for number in (int, float):
        cfg = get_template_config()
        settings = {field: number(1) for field in fields}
        cfg["backtest"]["market_settings"] = {
            "overrides": {"BTC": settings},
            "overrides_by_exchange": {"binance": {"BTC/USDT:USDT": settings}},
        }
        output = render_source(json.dumps(cfg), source=Path("input.json"), mode=mode)
        market = json.loads(output)["backtest"]["market_settings"]
        for result in (
            market["overrides"]["BTC"],
            market["overrides_by_exchange"]["binance"]["BTC/USDT:USDT"],
        ):
            assert all(type(result[field]) is float for field in fields)
            assert set(result) == set(fields)
        assert render_source(output, source=Path("input.json"), mode=mode) == output
        outputs.append(output)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("mode", ["full", "optimize"])
@pytest.mark.parametrize("max_inline", [0, 10000])
@pytest.mark.parametrize("reverse", [False, True])
def test_cleanup_normalizes_numeric_limit_lists(mode, max_inline, reverse):
    outputs = []
    for number in (int, float):
        cfg = get_template_config()
        limits = [
            {
                "metric": "backtest_completion_fraction",
                "penalize_if": "less_than",
                "value": number(1),
                "enabled": True,
            },
            {
                "metric": "cagr_fraction_strategy_equity",
                "penalize_if": "outside_range",
                "range": [number(0), number(1)],
            },
            {"metric": "gross_turnover_ratio_per_day", "penalize_if": "greater_than", "value": number(10)},
            {
                "metric": "drawdown_max_fraction_strategy_equity",
                "penalize_if": "greater_than",
                "value": 0.125,
            },
            {
                "metric": "cagr_fraction_strategy_equity",
                "penalize_if": "inside_range",
                "range": [0.125, number(1)],
            },
        ]
        cfg["optimize"]["limits"] = list(reversed(limits)) if reverse else limits
        output = render_source(
            json.dumps(cfg), source=Path("input.json"), mode=mode, max_inline=max_inline
        )
        result = json.loads(output)["optimize"]["limits"]
        assert result == cfg["optimize"]["limits"]
        for limit in result:
            for field in ("value",):
                if field in limit:
                    assert type(limit[field]) is float
            for field in ("range",):
                if field in limit:
                    assert all(type(endpoint) is float for endpoint in limit[field])
        assert (
            render_source(output, source=Path("input.json"), mode=mode, max_inline=max_inline)
            == output
        )
        outputs.append(output)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("mode", ["full", "optimize"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("field", ["rms_directionality", "ema_readiness"])
def test_cleanup_resolves_shared_optimizer_bound_numeric_types(mode, side, field):
    outputs = []
    for number in (int, float):
        cfg = get_expanded_config_prototype()
        cfg["optimize"]["bounds"][side]["forager"]["score_weights"][field] = [number(0), number(1), 0.01]
        output = render_source(json.dumps(cfg), source=Path("input.json"), mode=mode)
        bound = json.loads(output)["optimize"]["bounds"][side]["forager"]["score_weights"][field]
        assert all(type(value) is float for value in bound)
        assert render_source(output, source=Path("input.json"), mode=mode) == output
        outputs.append(output)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("mode", ["full", "optimize"])
@pytest.mark.parametrize("field", [
    "drawdown_threshold_fraction", "drawdown_fraction_ema_span_minutes", "memory_ema_span_minutes",
    "cooldown_after_red_minutes",
])
def test_cleanup_resolves_global_portfolio_hsl_bound_numeric_types(mode, field):
    outputs = []
    for number in (int, float):
        cfg = generated_template(get_template_config(), "portfolio")
        cfg["optimize"]["bounds"].setdefault("portfolio", {}).setdefault("risk", {}).setdefault("hsl", {})[field] = [
            number(1), number(1), 0.01
        ]
        output = render_source(json.dumps(cfg), source=Path("input.json"), mode=mode)
        bounds = json.loads(output)["optimize"]["bounds"]["portfolio"]["risk"]["hsl"][field]
        assert all(type(value) is float for value in bounds)
        assert render_source(output, source=Path("input.json"), mode=mode) == output
        outputs.append(output)
    assert outputs[0] == outputs[1]


def test_export_numeric_normalization_preserves_values_and_non_numeric_leaves():
    cfg = {
        "bot": {"long": {"risk": {"unstuck": {"ema_span_0_minutes": 60.25, "enabled": False}}}},
        "backtest": {"starting_balance": 1000.25, "end_date": "now"},
        "monitor": {"max_total_bytes": 2**60 + 1},
        "coin_overrides": {"BTC": {"live": {"modes": {"long": "0.0"}}}},
    }
    original = deepcopy(cfg)
    result = normalize_export_numbers(cfg)
    assert result == original
    assert cfg == original
    assert result["bot"]["long"]["risk"]["unstuck"]["enabled"] is False
    assert type(result["monitor"]["max_total_bytes"]) is int


@pytest.mark.parametrize("value", [2**53 + 1, 10**400])
def test_export_numeric_normalization_rejects_lossy_float_conversion(value):
    with pytest.raises(ValueError, match="bot.long.risk.unstuck.ema_span_0_minutes.*float"):
        normalize_export_numbers({"bot": {"long": {"risk": {"unstuck": {"ema_span_0_minutes": value}}}}})


@pytest.mark.parametrize("mode", ["full", "live", "backtest", "optimize"])
@pytest.mark.parametrize("hsl_mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize(
    "strategy", ["trailing_martingale", "ema_anchor"]
)
def test_varied_configs_match_canonical_pipeline_and_roundtrip(
    mode, hsl_mode, strategy
):
    rng = random.Random(711)
    cfg = generated_template(get_expanded_config_prototype(), hsl_mode)
    cfg['bot']["portfolio"]['strategy_kind'] = strategy
    set_side_universe_sources(cfg, 'approved_coins', {"long": ["BTC", "ETH"], "short": []})
    cfg["backtest"]["scenarios"] = [{"label": "base"}]
    cfg["backtest"]["coin_sources"] = {"BTC": "binance"}
    cfg["backtest"]["reducer"] = {"default": "mean", "cagr_fraction_strategy_equity": "min"}
    cfg["optimize"]["fixed_runtime_overrides"] = {}
    for side in ("long", "short"):
        cfg["bot"][side]["risk"]["total_wallet_exposure_limit_ratio"] = rng.uniform(0.1, 2.0)
        cfg["bot"][side]["risk"]["max_positions"] = rng.randint(1, 10)
        cfg["bot"][side]["risk"]["hsl"].update(enabled=True, cooldown_after_red_minutes=17.5)
        cfg["bot"][side]["risk"]["unstuck"]["ema_span_0_minutes"] = rng.uniform(5.1, 1000.9)
    if hsl_mode == "portfolio":
        cfg["bot"]["portfolio"]["risk"]["hsl"].update(enabled=True, cooldown_after_red_minutes=23.5)
    target = "canonical" if mode == "full" else mode
    projected = project_config(cfg, target, record_step=False)
    expected = project_config(
        sanitize_prepared_config_for_dump(
            prepare_config(projected, live_only=True, verbose=False)
        ),
        target,
        record_step=False,
    )
    result = cleanup_config(cfg, mode=mode)
    assert result == expected
    assert cleanup_config(result, mode=mode) == result
    assert result["bot"]["portfolio"]["risk"]["hsl"]["scope"] == hsl_mode
    policies = [result["bot"][side]["risk"]["hsl"] for side in ("long", "short")]
    if hsl_mode == "portfolio":
        policies.append(result["bot"]["portfolio"]["risk"]["hsl"])
        assert result["bot"]["portfolio"]["risk"]["hsl"]["cooldown_after_red_minutes"] == 23.5
    assert all(policy["cooldown_after_red_minutes"] == 17.5 for policy in policies[:2])
    assert all("restart_after_red_policy" not in policy for policy in policies)
    assert all(policy["cooldown_after_red_minutes"] >= 0.0 for policy in policies)
    assert (
        result["bot"]["long"]["risk"]["unstuck"]["ema_span_0_minutes"]
        == cfg["bot"]["long"]["risk"]["unstuck"]["ema_span_0_minutes"]
    )
    if mode == "live":
        assert set(result) == {
            "config_version",
            "bot",
            "live",
            "logging",
            "monitor",
            "coin_overrides",
        }


@pytest.mark.parametrize("section", ["backtest", "optimize"])
@pytest.mark.parametrize("mode", ["full", "live", "backtest", "optimize"])
def test_projection_rejects_unknown_authored_fields_in_every_section(section, mode):
    cfg = get_template_config()
    cfg[section]["typo"] = 1
    with pytest.raises(ValueError, match=rf"config\.{section}\.typo.*unknown"):
        cleanup_config(cfg, mode=mode)


@pytest.mark.parametrize("section", ["backtest", "optimize"])
def test_live_projection_rejects_malformed_unused_sections(section):
    cfg = get_template_config()
    cfg[section] = "unused garbage"
    with pytest.raises(TypeError, match=rf"config\.{section}"):
        cleanup_config(cfg, mode="live")


def test_live_projection_rejects_retired_optimizer_authority():
    cfg = get_template_config()
    cfg["optimize"]["fixed_runtime_overrides"] = {"bot.long.risk.n_positions": 2}
    with pytest.raises(ValueError, match="n_positions.*retired"):
        cleanup_config(cfg, mode="live")


def test_live_projection_keeps_omitted_side_disabled():
    cfg = get_template_config()
    del cfg["bot"]["long"]
    result = cleanup_config(cfg, mode="live")
    assert "backtest" not in result and "optimize" not in result
    assert result["bot"]["long"] == {}
    prepared = prepare_config(result, live_only=True, verbose=False)
    assert prepared["bot"]["long"]["enabled"] is False
    assert prepared["bot"]["long"]["risk"] == get_template_config()["bot"]["global"]["risk"]


@pytest.mark.parametrize(
    "source",
    [
        None,
        [],
        {},
        {"bot": {}},
        {"bot": "bad", "live": {}},
        {"universal_live_config": {}},
    ],
)
def test_non_configs_fail_instead_of_becoming_defaults(source):
    with pytest.raises((ValueError, TypeError)):
        cleanup_config(source)


@pytest.mark.parametrize("enabled", [False, True])
def test_legacy_schema_requires_explicit_migration_even_when_hsl_disabled(enabled):
    cfg = get_template_config()
    cfg["config_version"] = "v8.5.0"
    cfg["bot"]["long"].setdefault("risk", {})["hsl"] = {"enabled": enabled}
    original = deepcopy(cfg)
    with pytest.raises(ValueError, match="migrate-config-v9"):
        cleanup_config(cfg)
    assert cfg == original


def test_explicit_v9_migration_produces_reusable_cleanup_input(tmp_path):
    cfg = {
        "config_version": "v8.6.0",
        "bot": {
            side: {"hsl": {"enabled": False, "restart_after_red_policy": "always"}}
            for side in ("long", "short")
        },
        "live": {"pnls_max_lookback_days": 30.0},
    }
    source = write_config(tmp_path / "input.v8.json", cfg)
    original = source.read_bytes()
    destination = tmp_path / "input.v9.json"
    with pytest.raises(ValueError, match="migrate-config-v9"):
        cleanup_config(cfg)
    assert migrate_config_v9_main([
        str(source), str(destination), "--lookback-ema-span-minutes", "21600.5"
    ]) == 0
    assert source.read_bytes() == original
    result = cleanup_config(json.loads(destination.read_text()))
    assert result["config_version"] == CONFIG_SCHEMA_VERSION
    assert result["bot"]["portfolio"]["risk"]["loss_realization"]["memory_ema_span_minutes"] == 21600.5
    assert result["bot"]["long"]["risk"]["hsl"]["memory_ema_span_minutes"] == 21600.5
    assert "realized_loss_gate_lookback_minutes" not in result["live"]
    assert "pnls_max_lookback_days" not in result["live"]
    assert "restart_after_red_policy" not in result["bot"]["long"]["risk"]["hsl"]
    assert cleanup_config(result) == result


def test_full_cleanup_normalizes_optimizer_policy_without_resolving_inputs():
    cfg = get_template_config()
    set_side_universe_sources(cfg, 'approved_coins', ["BTC", "ETH"])
    set_side_universe_sources(cfg, 'ignored_coins', "unreadable-coins.json")
    cfg["optimize"]["backend"] = " PyMoO "
    cfg["optimize"]["population_size"] = "42"
    cfg["optimize"]["seed"] = "123"
    cfg["optimize"]["limits"] = []
    result = cleanup_config(cfg)
    assert require_side_universe_sources(result, 'approved_coins') == {side: ["BTC", "ETH"] for side in ('long', 'short')}
    assert require_side_universe_sources(result, 'ignored_coins') == {side: str(Path.cwd() / "unreadable-coins.json") for side in ('long', 'short')}
    assert result["optimize"]["backend"] == "pymoo"
    assert result["optimize"]["population_size"] == 42
    assert result["optimize"]["seed"] == 123
    assert result["optimize"]["limits"] == []
    assert cleanup_config(result) == result


@pytest.mark.parametrize("mode", ["full", "backtest", "optimize"])
@pytest.mark.parametrize("value", [[], ["BTC"], "binance", 17, True])
def test_invalid_backtest_coin_sources_fail_before_batch_publication(
    tmp_path, mode, value
):
    source = tmp_path / "src"
    valid = write_config(source / "a.json")
    cfg = get_template_config()
    cfg["backtest"]["coin_sources"] = value
    malformed = write_config(source / "z.json", cfg)
    original_valid, original_malformed = valid.read_bytes(), malformed.read_bytes()
    destination = tmp_path / "out"
    for args in [[str(source), str(destination)], [str(source), "--in-place"]]:
        with pytest.raises(SystemExit) as error:
            main([*args, "--mode", mode])
        assert error.value.code == 2
        assert valid.read_bytes() == original_valid
        assert malformed.read_bytes() == original_malformed
        assert not destination.exists()


@pytest.mark.parametrize("mode", ["full", "backtest", "optimize"])
def test_backtest_coin_sources_follow_shared_routing_validation(mode):
    cfg = get_template_config()
    cfg["backtest"]["coin_sources"] = {" BTC ": "binance", "ETH": "bybit"}
    result = cleanup_config(cfg, mode=mode)
    assert result["backtest"]["coin_sources"] == {"BTC": "binance", "ETH": "bybit"}
    cfg["backtest"]["coin_sources"] = {"BTC": "binance", " BTC ": "bybit"}
    with pytest.raises(ValueError, match="conflicting exchanges"):
        cleanup_config(cfg, mode=mode)
    cfg["backtest"]["coin_sources"] = None
    with pytest.raises(TypeError, match="coin_sources"):
        cleanup_config(cfg, mode=mode)
    cfg["backtest"]["coin_sources"] = []
    with pytest.raises(TypeError, match="coin_sources"):
        cleanup_config(cfg, mode="live")


@pytest.mark.parametrize(
    "section", ["backtest", "optimize", "logging", "monitor", "coin_overrides"]
)
def test_invalid_selected_section_reports_its_path(section):
    cfg = get_template_config()
    cfg[section] = "malformed"
    with pytest.raises(TypeError, match=f"config.{section} must be an object"):
        cleanup_config(cfg)


@pytest.mark.parametrize("max_inline", [0, 20, 10000])
def test_format_only_preserves_numbers_duplicate_members_and_arbitrary_payload(
    max_inline,
):
    text = '{"z": [0, 0.0, 1, 1.0, 1.234567890123456789, -0, 1e400, 1E-9999], "z": null, "s": "☃", "_raw": {"analysis": 3}, "yes": true}'
    formatted = render_source(
        text, source=Path("result.json"), mode="format", max_inline=max_inline
    )

    def decode(value):
        return json.loads(value, parse_int=str, parse_float=str, object_pairs_hook=list)

    assert decode(formatted) == decode(text)
    assert "1.234567890123456789" in formatted
    assert formatted.count('"z"') == 2
    assert formatted.endswith("\n")
    assert (
        render_source(
            formatted, source=Path("result.json"), mode="format", max_inline=max_inline
        )
        == formatted
    )


def test_formatter_sorts_only_when_requested():
    text = '{"z": 0, "a": {"y": 1, "x": 2}, "a": 3}'
    assert reformat_json_text(text).startswith('{"z":')
    assert (
        reformat_json_text(text, sort_keys=True)
        == '{"a": {"x": 2, "y": 1}, "a": 3, "z": 0}'
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"bot": {}, "bot": {}, "live": {}}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": 1,}',
    ],
)
def test_invalid_json_cleanup_does_not_write(tmp_path, text):
    source = tmp_path / "source.json"
    source.write_text(text)
    destination = tmp_path / "out.json"
    with pytest.raises(SystemExit) as error:
        main([str(source), str(destination)])
    assert error.value.code == 2
    assert source.read_text() == text
    assert not destination.exists()


@pytest.mark.parametrize("text", ['{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'])
def test_format_rejects_non_json_constants(text):
    with pytest.raises(ValueError, match="valid JSON"):
        reformat_json_text(text)


def test_cli_full_default_and_explicit_in_place(tmp_path):
    source = write_config(tmp_path / "source.json")
    original = source.read_bytes()
    destination = tmp_path / "nested" / "clean.json"
    assert cli_main(["tool", "clean-config", str(source), str(destination)]) == 0
    assert source.read_bytes() == original
    output = json.loads(destination.read_text())
    assert output == cleanup_config(json.loads(original))
    assert main([str(destination), "--check"]) == 0
    source.chmod(0o640)
    before_stat = source.stat()
    assert main([str(source), "--in-place"]) == 0
    after_stat = source.stat()
    assert stat.S_IMODE(after_stat.st_mode) == 0o640
    assert (after_stat.st_uid, after_stat.st_gid) == (
        before_stat.st_uid,
        before_stat.st_gid,
    )
    assert source.read_bytes() == destination.read_bytes()
    before_stat = source.stat()
    assert main([str(source), "--in-place"]) == 0
    assert source.stat().st_mtime_ns == before_stat.st_mtime_ns


@pytest.mark.parametrize(
    "tail",
    [
        [],
        ["--overwrite"],
        ["--in-place", "destination.json"],
        ["--check", "destination.json"],
        ["--max-depth", "0", "--dry-run"],
        ["--indent", "-1", "--dry-run"],
    ],
)
def test_invalid_cli_combinations(tmp_path, tail):
    source = write_config(tmp_path / "source.json")
    original = source.read_bytes()
    with pytest.raises(SystemExit) as error:
        main([str(source), *tail])
    assert error.value.code == 2
    assert source.read_bytes() == original


def test_destination_protection_and_explicit_overwrite(tmp_path):
    source = write_config(tmp_path / "source.json")
    destination = tmp_path / "out.json"
    destination.write_text("old")
    destination.chmod(0o600)
    with pytest.raises(SystemExit):
        main([str(source), str(destination)])
    assert destination.read_text() == "old"
    assert main([str(source), str(destination), "--overwrite"]) == 0
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    with pytest.raises(SystemExit):
        main([str(source), str(source), "--overwrite"])


def test_directory_depth_structure_and_hjson(tmp_path):
    source = tmp_path / "src"
    one = write_config(source / "a.json")
    two = write_config(source / "sub" / "b.JSON")
    three = write_config(source / "sub" / "deeper" / "c.json")
    hjson_path = source / "sparse.hjson"
    hjson_path.write_text(
        f'{{config_version: "{CONFIG_SCHEMA_VERSION}", bot: {{long: {{}}, short: {{}}}}, live: {{}}}}'
    )
    assert discover_files(source) == [one]
    assert discover_files(source, max_depth=2) == [one, two]
    assert discover_files(source, max_depth=3) == [one, two, three]
    destination = tmp_path / "out"
    assert (
        main(
            [
                str(source),
                str(destination),
                "--max_depth",
                "2",
                "--include-hjson",
                "--mode",
                "live",
            ]
        )
        == 0
    )
    assert (destination / "a.json").exists()
    assert (destination / "sub" / "b.JSON").exists()
    assert not (destination / "sub" / "deeper").exists()
    assert (
        json.loads((destination / "sparse.hjson").read_text())["config_version"]
        == CONFIG_SCHEMA_VERSION
    )
    assert json.loads(one.read_text()) == get_template_config()


def test_bulk_preflight_failure_leaves_every_input_and_destination_untouched(tmp_path):
    source = tmp_path / "src"
    valid = write_config(source / "a.json")
    broken = source / "z.json"
    broken.write_text("broken JSON")
    before = valid.read_bytes()
    destination = tmp_path / "out"
    for args in [[str(source), str(destination)], [str(source), "--in-place"]]:
        with pytest.raises(SystemExit):
            main(args)
        assert valid.read_bytes() == before
        assert broken.read_text() == "broken JSON"
        assert not destination.exists()


def test_bulk_existing_output_preflight_does_not_create_other_outputs(tmp_path):
    source = tmp_path / "src"
    write_config(source / "a.json")
    write_config(source / "b.json")
    destination = tmp_path / "out"
    write_config(destination / "b.json", {"existing": True})
    with pytest.raises(SystemExit):
        main([str(source), str(destination)])
    assert not (destination / "a.json").exists()
    assert json.loads((destination / "b.json").read_text()) == {"existing": True}


def test_readonly_modes_and_empty_directory(tmp_path):
    source = write_config(tmp_path / "source.json")
    original = source.read_bytes()
    destination = tmp_path / "out" / "result.json"
    assert main([str(source), str(destination), "--dry-run"]) == 0
    assert main([str(source), "--dry-run"]) == 0
    assert main([str(source), "--check"]) == 1
    assert not destination.parent.exists()
    assert source.read_bytes() == original
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit):
        main([str(empty), "--check"])


def test_symlinks_hardlinks_and_directory_overlap(tmp_path):
    source = tmp_path / "src"
    actual = write_config(source / "a.json")
    link = source / "link.json"
    link.symlink_to(actual)
    (source / "loop").symlink_to(source, target_is_directory=True)
    assert discover_files(source, max_depth=20) == [actual]
    assert main([str(link), "--in-place"]) == 0
    assert link.is_symlink()
    hardlink = tmp_path / "hard.json"
    os.link(actual, hardlink)
    with pytest.raises(SystemExit):
        main([str(actual), str(hardlink), "--overwrite"])
    with pytest.raises(SystemExit):
        main([str(actual), str(link), "--overwrite"])
    for destination in (source, source / "out", tmp_path):
        with pytest.raises(SystemExit):
            main([str(source), str(destination), "--dry-run"])


def test_atomic_failure_preserves_original_and_removes_temporary(tmp_path, monkeypatch):
    target = tmp_path / "source.json"
    target.write_text("original")

    def fail(*args):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        atomic_write(target, b"new", overwrite=True)
    assert target.read_text() == "original"
    assert list(tmp_path.iterdir()) == [target]


def test_exclusive_atomic_publish_keeps_existing_target(tmp_path):
    target = tmp_path / "source.json"
    target.write_text("original")
    with pytest.raises(FileExistsError):
        atomic_write(target, b"new", overwrite=False)
    assert target.read_text() == "original"
    assert list(tmp_path.iterdir()) == [target]


def test_hjson_selection_and_json_override(tmp_path):
    source = write_config(tmp_path / "source.hjson")
    destination = tmp_path / "result.json"
    assert (
        main(
            [
                str(source),
                str(destination),
                "--mode",
                "format",
                "--input-format",
                "json",
            ]
        )
        == 0
    )
    assert json.loads(destination.read_text()) == get_template_config()
    with pytest.raises(SystemExit):
        main([str(source), "--mode", "format", "--dry-run"])
    source.write_text("{bot: {}, live: {}, bot: {}}")
    with pytest.raises(SystemExit):
        main([str(source), "--dry-run"])


def test_public_cli_without_optional_dependencies_or_network(tmp_path):
    source = write_config(tmp_path / "source.json")
    cfg = json.loads(source.read_text())
    cfg["optimize"]["backend"] = "gpu"
    write_config(source, cfg)
    destination = tmp_path / "out.json"
    root = Path(__file__).resolve().parents[1]
    code = r"""
import importlib.abc
import socket
import sys
blocked = {"optimization.backends", "deap", "pymoo", "torch", "matplotlib", "plotly", "dash", "dictdiffer"}
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, BlockOptional())
def deny_network(*args, **kwargs):
    raise AssertionError("cleanup attempted network access")
socket.socket.connect = deny_network
socket.getaddrinfo = deny_network
from passivbot_cli.main import main
raise SystemExit(main(sys.argv[1:]))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "tool",
            "clean-config",
            str(source),
            str(destination),
        ],
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        cwd=root,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(destination.read_text())["optimize"]["backend"] == "gpu"


def test_direct_script_help_and_dependency_free_format_mode(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = root / "src" / "tools" / "clean_config.py"
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-S", str(script), "--help"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--max-depth" in result.stdout
    source = tmp_path / "source.json"
    source.write_text('{"a": 1e400}')
    destination = tmp_path / "out.json"
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(script),
            str(source),
            str(destination),
            "--mode",
            "format",
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert destination.read_text() == '{"a": 1e400}\n'
