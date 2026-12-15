"""Offline editor contracts, including strict authoring and sparse authority."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest
from jsonschema import Draft202012Validator, ValidationError

from config import prepare_config
from config.field_registry import (
    describe_field, get_coin_override_paths, get_field_registry,
    get_shared_optimizer_bindings, get_special_optimizer_bindings,
)
from config.field_spec import CoinOverridePolicy
from config.hsl import generated_template
from config.optimize_bounds import flatten_optimize_bounds
from config.overrides import get_allowed_modifications, parse_overrides
from config.param_paths import OPTIMIZABLE_BOT_KEY_PATHS, resolve_optimizer_key_path
from config.schema import get_template_config
from config.json_schema import generate_schema
from tools.config_schema import DEFAULT_OUTPUT, main, render_schema


@pytest.fixture(scope="module")
def validator():
    schema = generate_schema()
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def source(**sections):
    return {"config_version": "v9.0.0", **sections}


def test_generated_schema_is_current_and_checks_do_not_write(tmp_path, capsys):
    assert DEFAULT_OUTPUT.read_text() == render_schema()
    assert main(["--check"]) == 0
    destination = tmp_path / "schema.json"
    assert main(["--output", str(destination)]) == 0
    original = destination.read_bytes()
    assert main(["--check", "--output", str(destination)]) == 0
    assert destination.read_bytes() == original
    destination.write_text("{}\n")
    assert main(["--check", "--output", str(destination)]) == 1
    assert destination.read_text() == "{}\n"


def test_all_schema_references_are_local_and_resolve(validator):
    schema = validator.schema
    def visit(value):
        if isinstance(value, dict):
            if "$ref" in value:
                pointer = value["$ref"]
                assert pointer.startswith("#/")
                target = schema
                for part in pointer[2:].split("/"):
                    target = target[part.replace("~1", "/").replace("~0", "~")]
                assert isinstance(target, (dict, bool))
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(schema)


def test_schema_generation_and_metadata_are_offline(monkeypatch):
    import socket

    def forbidden(*args, **kwargs):
        raise AssertionError("editor metadata must not access the network")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    schema = generate_schema()
    Draft202012Validator(schema).validate(get_template_config())
    assert describe_field("bot.portfolio.risk.hsl.enabled")["default"] == {"declared": False}


def test_all_intentional_examples_match_editor_schema(validator):
    for path in sorted(Path("configs/examples").glob("*.json")):
        payload = json.loads(path.read_text())
        validator.validate(payload)


@pytest.mark.parametrize("strategy", ["trailing_martingale", "ema_anchor"])
@pytest.mark.parametrize("scope", ["coin", "position_side", "portfolio"])
def test_templates_and_canonical_roundtrips_match_schema(validator, strategy, scope):
    payload = generated_template(get_template_config(), scope)
    payload["bot"]["portfolio"]["strategy_kind"] = strategy
    validator.validate(payload)
    prepared = prepare_config(payload, verbose=False)
    prepared = {key: value for key, value in prepared.items() if not key.startswith("_")}
    prepared["live"].pop("base_config_path", None)
    validator.validate(prepared)


@pytest.mark.parametrize("payload", [
    source(), source(bot={}), source(bot={"long": {}}),
    source(backtest={"filter_by_min_effective_cost": None, "scenarios": [{
        "label": None, "start_date": None, "end_date": None, "exchanges": "bybit",
        "coins": {"long": ["BTC"], "short": None}, "ignored_coins": "ETH",
        "coin_sources": {"BTC": None},
    }]}),
    source(optimize={"scoring": ["cagr_fraction_strategy_equity", {"metric": "sortino_ratio_strategy_equity", "goal": "max", "scenario": None}],
                     "limits": [{"metric": "cagr_fraction_strategy_equity", "penalize_if": "less_than", "value": 0.0}]}),
    source(live={"startup": {"startup_phase_budgets": {"account": {"elapsed_milliseconds": 123, "since_previous_milliseconds": 0}}}}),
    source(backtest={"market_settings": {"overrides": {"BTC": {"min_cost": 0.1}},
                                        "overrides_by_exchange": {"bybit": {"ETH": {"c_mult": 1.0}}}}}),
])
def test_sparse_dynamic_forms_validate_without_default_insertion(validator, payload):
    original = deepcopy(payload)
    validator.validate(payload)
    assert payload == original


@pytest.mark.parametrize("payload", [
    {}, {"config_version": "v8.6.0"}, source(unknown=1), source(fitness=0.5),
    {"config": source()}, source(_raw={}), source(bot={"risk": {}}),
    source(bot={"long": {"not_a_field": 1.0}}),
    source(live={"startup": {"startup_phase_budgets": {"wrong_phase": {"elapsed_milliseconds": 1}}}}),
    source(live={"startup": {"startup_phase_budgets": {"account": {"elapsed_milliseconds": 1.5}}}}),
    source(live={"startup": {"startup_phase_budgets": {"account": {"bad_key": 1}}}}),
    source(bot={"long": {"universe": {"approved_coins": {"long": ["BTC"], "wrong_side": []}}}}),
    source(optimize={"scoring": [{"metric": "adg_fraction", "surprise": True}]}),
    source(backtest={"scenarios": [{"unknown": True}]}),
    source(backtest={"market_settings": {"overrides": {"BTC": {"minimum_cost": 1}}}}),
])
def test_editor_schema_rejects_unknown_fields_results_and_wrong_record_types(validator, payload):
    with pytest.raises(ValidationError):
        validator.validate(payload)


@pytest.mark.parametrize("invalid", ["false", "true", 0, 1, None, {}, []])
def test_authored_monitor_flags_agree_with_editor_boolean_types(validator, invalid):
    payload = source(monitor={"enabled": True, "include_raw_fill_payloads": invalid})
    with pytest.raises(ValidationError):
        validator.validate(payload)
    with pytest.raises(TypeError, match=r"config\.monitor\.include_raw_fill_payloads must be a boolean"):
        prepare_config(payload, verbose=False)


@pytest.mark.parametrize(("payload", "match"), [
    (source(backtest={"suite_enabled": "false"}), r"config\.backtest\.suite_enabled"),
    (source(live={"startup": {"force_cold_startup": 1}}), r"config\.live\.startup\.force_cold_startup"),
    (source(bot={"global": {"risk": {"hsl": {"enabled": None}}}}), r"config\.bot\.global\.risk\.hsl\.enabled"),
    (
        source(optimize={"limits": [{"enabled": "false", "metric": "loss_profit_ratio",
                                     "penalize_if": "greater_than", "value": 0.5}]}),
        r"config\.optimize\.limits\[0\]\.enabled",
    ),
    (
        source(optimize={"prefilter": {"checks": [
            {"enabled": "false", "metric": "grid_span_fraction"},
        ]}}),
        r"config\.optimize\.prefilter\.checks\[0\]\.enabled",
    ),
    (
        source(backtest={"scenarios": [{"overrides": {"backtest": {"compress_cache": "false"}}}]}),
        r"config\.backtest\.scenarios\[0\]\.overrides\.backtest\.compress_cache",
    ),
    (
        source(backtest={"scenarios": [{"overrides": {"backtest": {"compress_cache": {}}}}]}),
        r"config\.backtest\.scenarios\[0\]\.overrides\.backtest\.compress_cache",
    ),
    (
        source(optimize={"fixed_runtime_overrides": {"backtest.compress_cache": "false"}}),
        r"config\.optimize\.fixed_runtime_overrides\.backtest\.compress_cache",
    ),
    (
        source(coin_overrides={"BTC": {"bot": {"long": {"risk": {"unstuck": {"ema_gating_enabled": "false"}}}}}}),
        r"coin_overrides\.BTC\.bot\.long\.risk\.unstuck\.ema_gating_enabled",
    ),
    (
        source(backtest={"scenarios": [{"overrides": {
            "coin_overrides.BTC.bot.long.risk.unstuck.ema_gating_enabled": "false",
        }}]}),
        r"coin_overrides\.BTC\.bot\.long\.risk\.unstuck\.ema_gating_enabled",
    ),
])
def test_authored_layers_reject_non_boolean_values_before_normalization(validator, payload, match):
    with pytest.raises(ValidationError):
        validator.validate(payload)
    with pytest.raises(TypeError, match=match + r" must be a boolean"):
        prepare_config(payload, verbose=False)


def test_real_and_nullable_booleans_and_disabled_cli_limit_keep_their_values(validator):
    from config.limits import parse_limit_cli_entry
    from limit_utils import expand_limit_checks

    limit = parse_limit_cli_entry("loss_profit_ratio > 0.5 enabled=false")
    payload = source(
        backtest={"filter_by_min_effective_cost": None, "suite_enabled": False},
        monitor={"enabled": True, "include_raw_fill_payloads": False},
        optimize={"limits": [limit]},
    )
    validator.validate(payload)
    prepared = prepare_config(payload, verbose=False)
    assert prepared["backtest"]["filter_by_min_effective_cost"] is None
    assert prepared["backtest"]["suite_enabled"] is False
    assert prepared["monitor"]["enabled"] is True
    assert prepared["monitor"]["include_raw_fill_payloads"] is False
    assert prepared["optimize"]["limits"][0]["enabled"] is False
    assert not expand_limit_checks(prepared["optimize"]["limits"], {}, penalty_weight=1.0)


def test_structured_cli_limit_requires_a_boolean():
    from config.limits import parse_limit_cli_entry

    with pytest.raises(TypeError, match="Limit enabled flag .* must be a boolean"):
        parse_limit_cli_entry(
            '{"metric": "loss_profit_ratio", "penalize_if": "greater_than", "value": 0.5, "enabled": "false"}'
        )


def test_sidecars_reject_quoted_booleans_before_extracting_policy(tmp_path):
    from suite_runner import load_suite_override_config

    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"scenarios": [], "volume_normalization": "false"}))
    with pytest.raises(TypeError, match=r"config\.backtest\.volume_normalization must be a boolean"):
        load_suite_override_config(suite)

    coin = tmp_path / "coin.json"
    coin.write_text(json.dumps(source(
        bot={"global": {"risk": {"unstuck": {"ema_gating_enabled": "false"}}}},
    )))
    with pytest.raises(
        ValueError,
        match=r"coin_overrides\.BTC\.override_config_path .*ema_gating_enabled must be a boolean",
    ):
        prepare_config(
            source(coin_overrides={"BTC": {"override_config_path": str(coin)}}), verbose=False
        )


@pytest.mark.parametrize("value", [0.5, [0.5], [0.0, 1.0], [0.0, 1.0, None], [0.0, 1.0, 0.01]])
def test_canonical_nested_bounds_support_documented_forms(validator, value):
    validator.validate(source(optimize={"bounds": {"long": {"forager": {"score_weights": {"volume": value}}}}}))


@pytest.mark.parametrize("bounds", [
    {"risk": {}}, {"risk": {"unstuck": {}}}, {"long_forager_score_weights_volume": [0, 1]},
    {"long": {"forager": {"score_weights_volume": [0, 1]}}},
    {"long": {"risk": {"position_exposure_enforcer.enabled": [0, 1]}}},
    {"long": {"forager": {"score_weights": {"volume": []}}}},
])
def test_bounds_do_not_open_aliases_or_non_numeric_genes(validator, bounds):
    with pytest.raises(ValidationError):
        validator.validate(source(optimize={"bounds": bounds}))


@pytest.mark.parametrize("patch", [
    {"bot.long.risk.unstuck.ema_span_0_minutes": 60.5},
    {"coin_overrides.BTC.bot.long.risk.unstuck.ema_span_0_minutes": 60.5},
    {"bot.long.entry_cooldown.max_duration_minutes": None},
])
@pytest.mark.parametrize("owner", ["scenario", "fixed"])
def test_literal_and_nested_overrides_reuse_known_fields(validator, patch, owner):
    payload = source(**({"backtest": {"scenarios": [{"overrides": patch}]}} if owner == "scenario"
                       else {"optimize": {"fixed_runtime_overrides": patch}}))
    validator.validate(payload)


def test_nested_scenario_overrides_remain_supported(validator):
    validator.validate(source(backtest={"scenarios": [{"overrides": {
        "bot": {"long": {"risk.unstuck.ema_span_0_minutes": 60.5}},
    }}]}))
    validator.validate(source(backtest={"scenarios": [{"overrides": {
        "bot": {"portfolio": {"risk": {"loss_realization": {"memory_ema_span_minutes": 123.5}}}},
    }}]}))


@pytest.mark.parametrize(("selector", "gate_path"), [
    ("bot.portfolio", ("risk", "loss_realization", "loss_gate")),
    ("bot.portfolio.risk", ("loss_realization", "loss_gate")),
    ("bot.portfolio.risk.loss_realization", ("loss_gate",)),
    ("bot.portfolio.risk.loss_realization.loss_gate", ()),
])
def test_atomic_scenario_replacement_requires_explicit_gate_authority(validator, selector, gate_path):
    value = gate = {}
    config = source(backtest={"scenarios": [{"overrides": {selector: value}}]})
    with pytest.raises(ValidationError):
        validator.validate(config)
    for part in gate_path:
        gate = gate.setdefault(part, {})
    gate["enabled"] = False
    validator.validate(config)


@pytest.mark.parametrize("patch", [
    {"bot.long.not_a_field": 1}, {"long.risk.unstuck.ema_span_0_minutes": 1},
    {"coin_overrides.BTC.bot.long.risk.max_positions": 1},
    {"coin_overrides.BTC.bot.portfolio.risk.loss_realization.loss_gate.max_realized_drawdown_fraction": 0.5},
    {"coin_overrides.BTC.override_config_path": "policy.json"},
])
def test_overrides_cannot_expand_canonical_paths_or_coin_permissions(validator, patch):
    with pytest.raises(ValidationError):
        validator.validate(source(backtest={"scenarios": [{"overrides": patch}]}))


@pytest.mark.parametrize("patch", [
    {"bot": {"long": {"risk.unstuck.ema_span_0_minutes": 60.5}}},
    {"bot": {}},
    {"live": {"account.leverage": 2}},
    {"backtest": {"starting_balance": 1000.0}},
    {"bot.long.risk.unstuck": {"close_pct": 0.1}},
    {"bot": {"long.risk.unstuck": {"close_pct": 0.1}}},
    {"optimize.prefilter.penalty_weight": 1.0},
    {"optimize": {"prefilter": {"penalty_weight": 1.0}}},
    {"coin_overrides": {"BTC": {"live": {"account": {"leverage": 2}}}}},
    {"coin_overrides.BTC": {"live": {"account": {"leverage": 2}}}},
    {"coin_overrides.BTC.bot.long.risk.unstuck": {"close_pct": 0.1}},
])
def test_fixed_runtime_schema_reuses_paths_but_rejects_object_pins_and_prefilter_policy(validator, patch):
    with pytest.raises(ValidationError):
        validator.validate(source(optimize={"fixed_runtime_overrides": patch}))


def test_nested_fixed_pin_is_rejected_by_schema_and_runtime(validator):
    payload = source(optimize={"fixed_runtime_overrides": {
        "bot": {"long": {"risk.unstuck.ema_span_0_minutes": 60.5}},
    }})
    with pytest.raises(ValidationError):
        validator.validate(payload)
    with pytest.raises(TypeError, match="must target leaf"):
        prepare_config(payload, verbose=False)


@pytest.mark.parametrize("coin", ["BTC", "bybit::BTC/USDT:USDT"])
def test_atomic_scenario_coin_objects_match_runtime_permissions(validator, coin):
    from config.load import prepare_config

    payload = source(
        coin_overrides={coin: {"bot": {"long": {"risk": {"unstuck": {"loss_allowance_fraction": 0.1}}}}}},
        backtest={"scenarios": [{"label": "atomic", "overrides": {
            f"coin_overrides.{coin}": {"bot": {"long": {"risk": {"unstuck": {"ema_span_0_minutes": 42.5}}}}},
        }}]},
    )
    validator.validate(payload)
    prepare_config(payload, verbose=False)
    payload["backtest"]["scenarios"][0]["overrides"][f"coin_overrides.{coin}"] = {
        "override_config_path": "policy.json",
    }
    validator.validate(payload)
    payload["backtest"]["scenarios"][0]["overrides"][f"coin_overrides.{coin}"] = {
        "bot": {"long": {"risk": {"max_positions": 2}}},
    }
    with pytest.raises(ValidationError):
        validator.validate(payload)


def test_inline_coin_permissions_and_hsl_context_remain_narrow(validator):
    payload = source(coin_overrides={"BTC": {"override_config_path": "policy.json", "bot": {"long": {
        "wallet_exposure_limit_ratio": 0.5,
        "risk": {"hsl": {"enabled": False}, "unstuck": {"ema_span_0_minutes": 15.5}},
    }}}})
    validator.validate(payload)
    for scope in ("position_side", "portfolio"):
        payload["bot"] = {"portfolio": {"risk": {"hsl": {"scope": scope}}}}
        with pytest.raises(ValidationError):
            validator.validate(payload)
    payload = source(coin_overrides={"BTC": {"bot": {"long": {"risk": {"max_positions": 2}}}}})
    with pytest.raises(ValidationError):
        validator.validate(payload)


def test_shared_metadata_matches_adapters_without_changing_special_validation_membership():
    registry = get_field_registry()
    assert get_special_optimizer_bindings() == OPTIMIZABLE_BOT_KEY_PATHS
    assert "long_unstuck_ema_span_0_minutes" not in OPTIMIZABLE_BOT_KEY_PATHS
    for scope in ("coin", "position_side", "portfolio"):
        config = generated_template(get_template_config(), scope)
        for key, path in get_shared_optimizer_bindings().items():
            if key.startswith("hsl_") and scope != "portfolio":
                continue
            assert resolve_optimizer_key_path(config, key) == path
            field = registry.find(path)
            assert field.optimize_key == key
            assert field.optimizable
    field = registry.find(("bot", "long", "risk", "hsl", "drawdown_threshold_fraction"))
    assert field.recommended_bounds == (0.15, 0.15, 0.001)
    assert field.domain.minimum == 0 and field.domain.maximum == 1
    assert field.domain.exclusive_minimum
    assert field.coin_override is CoinOverridePolicy.COIN_HSL_ONLY
    assert field.denominator == "scope equity plus remembered drawdown"
    assert registry.find(("bot", "long", "risk", "total_wallet_exposure_limit_ratio")).coin_override is CoinOverridePolicy.FORBIDDEN


def test_metadata_report_is_separate_and_optional_authority_has_no_default(capsys):
    report = describe_field("bot.portfolio.risk.hsl.enabled")
    assert report["default"] == {"declared": False}
    assert report["optimizer"]["eligible"] is False
    assert main(["--field", "bot.portfolio.risk.hsl.enabled"]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(report))
    with pytest.raises(KeyError):
        describe_field("bot.global.unknown")
    patch = describe_field("coin_overrides.BTC.bot.long.risk.unstuck.ema_span_0_minutes")
    assert patch["default"] == {"declared": False}
    assert patch["unit"] == "minutes"
    assert patch["optimizer"]["eligible"] is False
    with pytest.raises(KeyError):
        describe_field("coin_overrides.BTC.bot.long.risk.max_positions")


def test_schema_cli_is_offline_and_registered():
    completed = subprocess.run([sys.executable, "-c", "from passivbot_cli.main import main; raise SystemExit(main())",
                                "tool", "config-schema", "--check"],
                               text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("path", [
    "bot.portfolio.strategy_kind", "bot.portfolio.hedge_mode",
    "bot.long.universe.minimum_coin_age_days", "bot.long.universe.filter_by_min_effective_cost",
    "bot.portfolio.execution.market_orders_allowed", "bot.portfolio.execution.market_order_near_touch_fraction",
    "bot.global.forager.score_hysteresis_margin", "bot.portfolio.warmup.activation_span_fraction", "bot.portfolio.warmup.max_minutes",
    "bot.long.universe.approved_coins", "bot.short.universe.ignored_coins",
    "bot.long.forager.always_include",
])
def test_shared_policy_relocation_does_not_grant_search_or_coin_authority(path):
    report = describe_field(path)
    assert report["optimizer"]["eligible"] is False
    assert report["optimizer"]["key"] is None
    assert report["coin_override"] == "forbidden"


def test_side_owned_coin_sources_and_persistent_selection_have_distinct_shapes(validator):
    validator.validate(source(bot={"long": {
        "universe": {"approved_coins": "coins.json", "ignored_coins": None},
        "forager": {"always_include": ["BTC", "bybit::ETH/USDT:USDT"]},
    }}))
    for patch in (
        {"universe": {"approved_coins": {"long": ["BTC"]}}},
        {"forager": {"always_include": "coins.json"}},
        {"forager": {"always_include": [True]}},
    ):
        with pytest.raises(ValidationError):
            validator.validate(source(bot={"long": patch}))


def test_grouped_operational_metadata_reuses_runtime_consumers_and_permissions():
    from config.field_registry import describe_field, LIVE_OPERATIONAL_PATHS
    from config.field_policies import get_live_coin_override_paths

    allowed = {LIVE_OPERATIONAL_PATHS[field] for field in
               ('forced_mode_long', 'forced_mode_short', 'leverage')}
    assert get_live_coin_override_paths() == allowed
    for field, path in LIVE_OPERATIONAL_PATHS.items():
        metadata = describe_field(path)
        assert metadata['coin_override'] == ('allowed' if path in allowed else 'forbidden')
    for field in ('fallback_fee_fraction', 'max_abs_fee_fraction'):
        metadata = describe_field(LIVE_OPERATIONAL_PATHS[field])
        assert metadata['consumers'] == ['live', 'backtest', 'optimize']
    sparse = describe_field(('coin_overrides', 'BTC', *LIVE_OPERATIONAL_PATHS['leverage']))
    assert sparse['types'] == ['integer']
    assert sparse['default'] == {'declared': False}
    assert sparse['optimizer']['eligible'] is False


def test_grouped_operational_coin_permissions_are_closed(validator):
    validator.validate(source(coin_overrides={'BTC': {'live': {
        'account': {'leverage': 2}, 'modes': {'long': 'normal', 'short': 'manual'},
    }}}))
    for group, field, value in (
        ('account', 'user', 'example'), ('modes', 'disapproved_position', 'manual'),
        ('execution', 'execution_delay_seconds', 3.0),
    ):
        assert list(validator.iter_errors(source(coin_overrides={
            'BTC': {'live': {group: {field: value}}},
        })))


@pytest.mark.parametrize("value", [None, [], ["adg_fraction_strategy_equity"]])
def test_editor_schema_rejects_removed_visible_metrics_field(validator, value):
    payload = source(backtest={"visible_metrics": value})
    with pytest.raises(ValidationError, match="visible_metrics"):
        validator.validate(payload)


@pytest.mark.parametrize("patch", [
    {"backtest.median_window_days": 14}, {"backtest": {"median_window_days": 14}},
])
def test_median_window_is_global_in_editor_and_loader(validator, patch):
    payload = source(backtest={"scenarios": [{"label": "other", "overrides": patch}]})
    with pytest.raises(ValidationError):
        validator.validate(payload)
    with pytest.raises(ValueError, match="median_window_days"):
        prepare_config(payload, verbose=False)
