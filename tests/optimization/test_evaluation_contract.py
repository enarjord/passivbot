from config.universe import set_side_universe_sources
from copy import deepcopy
import json

import pytest

from config import prepare_config
from config.schema import get_expanded_config_prototype
from config_utils import clean_config
from optimization.evaluation_contract import CONTRACT_KEY, build_evaluation_contract
from optimization.fine_tune_anchors import ANCHOR_PLAN_KEY


def _config():
    config = get_expanded_config_prototype()
    config["backtest"]["start_date"] = "2024-01-01"
    config["backtest"]["end_date"] = "2024-01-10"
    return prepare_config(config, verbose=False)


def _record(config):
    return {**clean_config(config), CONTRACT_KEY: build_evaluation_contract(config)}


@pytest.mark.parametrize(
    "key,value",
    [
        ("hedge_mode", True),
        ("market_orders_allowed", True),
        ("market_order_near_touch_threshold", 0.03),
        ("warmup_ratio", 0.7),
        ("max_warmup_minutes", 200),
        ("minimum_coin_age_days", 17),
        ("forager_score_hysteresis_pct", 0.07),
    ],
)
def test_resume_rejects_changed_shared_bot_simulation_inputs(key, value):
    from optimize import _resume_config_mismatches

    config = _config()
    old = _record(config)
    from config.migrations.shared_policy import LIVE_POLICY_PATHS
    node = config
    parts = ("bot.long.universe.minimum_coin_age_days" if key == "minimum_coin_age_days" else LIVE_POLICY_PATHS[key]).split(".")
    for part in parts[:-1]:
        node = node[part]
    assert node[parts[-1]] != value
    node[parts[-1]] = value
    assert any(
        "evaluation.bot" in item for item in _resume_config_mismatches(old, config)
    )



@pytest.mark.parametrize("side", ["long", "short"])
def test_resume_rejects_changed_independent_hysteresis_margin(side):
    from optimize import _resume_config_mismatches

    config = _config()
    old = _record(config)
    config["bot"][side]["forager"]["score_hysteresis_margin"] = 0.07
    policy = build_evaluation_contract(config)["forager_hysteresis"]["policy"]
    assert policy[side] == 0.07
    other = "short" if side == "long" else "long"
    assert policy[other] == old[CONTRACT_KEY]["forager_hysteresis"]["policy"][other]
    assert any("evaluation.forager_hysteresis" in item for item in _resume_config_mismatches(old, config))


def test_resume_ignores_candidate_values_but_rejects_fixed_bot_policy():
    from optimize import _resume_config_mismatches

    config = _config()
    old = _record(config)
    old["bot"]["long"]["entry_cooldown"]["base_duration_minutes"] = 37.0
    assert _resume_config_mismatches(old, config) == []
    config["bot"]["long"]["risk"]["hsl"]["enabled"] = not config["bot"]["long"]["risk"]["hsl"][
        "enabled"
    ]
    assert any(
        "evaluation.bot" in item for item in _resume_config_mismatches(old, config)
    )


def test_resume_compares_resolved_coin_override_values_not_file_paths(tmp_path):
    from optimize import _resume_config_mismatches

    config = _config()
    config["coin_overrides"] = {
        "BTC": {"bot": {"long": {"entry_cooldown": {"base_duration_minutes": 5.0}}}}
    }
    old = _record(config)
    path = tmp_path / "override.json"
    path.write_text(
        json.dumps({"bot": {"long": {"entry_cooldown": {"base_duration_minutes": 5.0}}}})
    )
    config["coin_overrides"] = {"BTC": {"override_config_path": str(path)}}
    assert _resume_config_mismatches(old, config) == []
    path.write_text(
        json.dumps({"bot": {"long": {"entry_cooldown": {"base_duration_minutes": 9.0}}}})
    )
    assert any(
        "evaluation.coin_overrides" in item
        for item in _resume_config_mismatches(old, config)
    )


@pytest.mark.parametrize("coin", ["kPEPE", "1000PEPE"])
def test_resume_preserves_prepared_override_target_when_alias_map_changes(monkeypatch, coin):
    import utils
    from backtest import build_backtest_payload
    from config.overrides import parse_overrides
    from optimization.gpu.coin_parameters import build_coin_override_parameters
    from optimization.native_checkpoint import (
        CHECKPOINT_VERSION, checkpoint_config, validate_checkpoint,
    )
    from optimization.resume_compat import _resume_config_mismatches
    from tools.gpu_parity import build_parser, fixture_inputs

    config, candles, markets, btc, timestamps = fixture_inputs(
        build_parser().parse_args(["--fixture", "ema_anchor", "--coins", "1", "--bars", "128"])
    )
    config["backtest"]["coins"] = {"binance": [coin]}
    set_side_universe_sources(config, "approved_coins", {"long": [coin], "short": []})
    markets[coin] = markets.pop("COIN00")
    markets[coin]["symbol"] = f"{coin}/USDT:USDT"
    patch = {"bot": {"long": {"entry_cooldown": {"base_duration_minutes": 37.0}}}}
    config["coin_overrides"] = {coin: patch}
    monkeypatch.setattr(utils, "_load_symbol_to_coin_map", lambda: {coin: coin})
    prepared = parse_overrides(config, verbose=False)

    # Re-running the fallback heuristic now would strip the prepared column's prefix.
    monkeypatch.setattr(utils, "_load_symbol_to_coin_map", lambda: {})
    moved = deepcopy(prepared)
    moved["coin_overrides"] = {"PEPE": patch}
    for run, cooldown, expected_patch in ((prepared, 37.0, patch), (moved, 0.0, {})):
        payload = build_backtest_payload(candles, markets, run, "binance", btc, timestamps)
        assert payload.bot_params_list[0]["long"]["risk_entry_cooldown_minutes"] == cooldown
        _, encoded = build_coin_override_parameters(
            config=run, mss=markets, exchange="binance", coins=[coin], payload=payload,
            side="long", strategy_kind="ema_anchor",
        )
        assert encoded["exact_overrides"] == [expected_patch]

    contract = build_evaluation_contract(prepared)
    saved = checkpoint_config(prepared, contract)
    assert _resume_config_mismatches(saved, prepared) == []
    assert any("evaluation.coin_overrides" in diff for diff in _resume_config_mismatches(saved, moved))
    assert contract["coin_overrides"] == {coin: patch}

    prepared["optimize"]["backend"] = moved["optimize"]["backend"] = "gpu"
    gpu_contract = build_evaluation_contract(prepared)
    state = {
        "backend": "gpu", "version": CHECKPOINT_VERSION, CONTRACT_KEY: gpu_contract,
        "resume_config": checkpoint_config(prepared, gpu_contract),
        "phase": "idle", "algorithm": object(), "sequence": 0, "completed": 0, "screened": 0,
    }
    assert validate_checkpoint(state, prepared) is state
    with pytest.raises(ValueError, match="evaluation contract changed"):
        validate_checkpoint(state, moved)


def test_resume_retains_authored_alias_resolution_and_qualified_overrides(monkeypatch):
    import utils
    from config.overrides import parse_overrides

    monkeypatch.setattr(utils, "_load_symbol_to_coin_map", lambda: {})
    config = _config()
    patch = {"bot": {"long": {"entry_cooldown": {"base_duration_minutes": 37.0}}}}
    config["coin_overrides"] = {"1000PEPE": patch, "binance::1000PEPEUSDT": patch}
    prepared = parse_overrides(config, verbose=False)
    assert build_evaluation_contract(prepared)["coin_overrides"] == {
        "PEPE": patch, "binance::1000PEPEUSDT": patch,
    }
    config["coin_overrides"]["PEPE"] = patch
    with pytest.raises(ValueError, match="both normalize to"):
        parse_overrides(config, verbose=False)


def test_contract_rejects_blank_prepared_coin():
    config = _config()
    config["coin_overrides"] = {"   ": {}}
    with pytest.raises(ValueError, match="not a valid coin or symbol"):
        build_evaluation_contract(config)


def test_resume_ignores_machine_settings_and_overridden_source_values():
    from optimize import _resume_config_mismatches

    config = _config()
    config["optimize"]["fixed_runtime_overrides"] = {"bot.long.risk.hsl.enabled": False}
    old = _record(config)
    config["bot"]["long"]["risk"]["hsl"]["enabled"] = True
    config["live"]["execution"]["execution_delay_seconds"] = 17
    config["optimize"]["n_cpus"] += 1
    assert _resume_config_mismatches(old, config) == []


@pytest.mark.parametrize("path,value", [
    ("bot.long.risk.hsl.drawdown_threshold_fraction", 0.123),
    ("bot.long.risk.max_positions", 3),
    ("bot.portfolio.risk.loss_realization.memory_ema_span_minutes", 1000.5),
    ("bot.portfolio.risk.loss_realization.loss_gate.max_realized_drawdown_fraction", 0.017),
])
def test_fixed_canonical_override_builds_contract_without_lowering_public_config(path, value):
    from config.migrations.v9 import require_v9_runtime_config
    from optimization.warmup import _apply_config_overrides

    config = _config()
    config["optimize"]["fixed_runtime_overrides"] = {path: value}
    original = deepcopy(config)
    contract = build_evaluation_contract(config)
    assert contract["version"] >= 5
    assert config == original
    _apply_config_overrides(config, {path: value})
    require_v9_runtime_config(config)
    assert "n_positions" not in config["bot"]["long"]
    policy = config
    for key in path.split("."):
        policy = policy[key]
    assert policy == value


def test_optimizer_data_config_remains_public_canonical_for_suite_preparation():
    from config_utils import format_config
    from optimization.warmup import build_optimizer_data_config

    config = _config()
    config["optimize"]["fixed_runtime_overrides"] = {"bot.long.risk.max_positions": 2}
    original = deepcopy(config)
    data = build_optimizer_data_config(config)
    assert "n_positions" not in data["bot"]["long"]
    prepared = format_config(data, verbose=False)
    assert prepared["bot"]["long"]["risk"]["max_positions"] == 2
    assert config == original


def test_resume_validates_all_anchor_fixed_values_and_rejects_unprovable_legacy():
    from optimize import _resume_config_mismatches

    config = _config()
    path = ["bot", "long", "strategy", "trailing_martingale", "entry", "initial_ema_distance_fraction"]
    config[ANCHOR_PLAN_KEY] = {
        "anchors": [
            {"source": "first.json", "fixed_values": [{"path": path, "value": 0.01}]},
            {"source": "second.json", "fixed_values": [{"path": path, "value": 0.02}]},
        ],
        "key_paths": [["bot", "long", "entry_cooldown", "base_duration_minutes"]],
    }
    old = _record(config)
    old["optimizer_anchor"] = {"id": 0}
    assert ANCHOR_PLAN_KEY not in old
    assert _resume_config_mismatches(old, config) == []
    config[ANCHOR_PLAN_KEY]["anchors"][1]["source"] = "moved.json"
    assert _resume_config_mismatches(old, config) == []
    config[ANCHOR_PLAN_KEY]["anchors"][1]["fixed_values"][0]["value"] = 0.03
    assert any(
        "evaluation.anchors" in item for item in _resume_config_mismatches(old, config)
    )
    old.pop(CONTRACT_KEY)
    assert any(
        "legacy anchored" in item for item in _resume_config_mismatches(old, config)
    )


def test_changed_contract_blocks_checkpoint_fitness_reuse(tmp_path):
    import msgpack
    from optimize import _validate_resume_results

    config = _config()
    old = _record(config)
    old["metrics"] = {"objectives": {"w_0": -1.0}}
    (tmp_path / "all_results.bin").write_bytes(msgpack.packb(old, use_bin_type=True))
    config["bot"]["portfolio"]["risk"]["hsl"]["scope"] = "position_side"
    with pytest.raises(ValueError, match="critical parameters have changed"):
        _validate_resume_results(str(tmp_path), config)


def test_raw_limit_penalties_cannot_be_resumed_as_relative_distances(tmp_path):
    """A pre-scaling checkpoint must never supply fitness to a new search."""
    import msgpack
    from optimize import _validate_resume_results

    config = _config()
    old = _record(config)
    assert old[CONTRACT_KEY].pop("limit_violation") == "relative_to_threshold_v1"
    old[CONTRACT_KEY]["version"] = 14
    old["metrics"] = {"objectives": {"w_0": -1.0}, "constraint_violation": 1000.0}
    (tmp_path / "all_results.bin").write_bytes(msgpack.packb(old, use_bin_type=True))
    with pytest.raises(ValueError, match="critical parameters have changed"):
        _validate_resume_results(str(tmp_path), config)


def test_previous_hsl_metric_definition_cannot_reuse_saved_or_cached_fitness(tmp_path):
    import msgpack
    from optimize import _resume_config_mismatches, _validate_resume_results
    from optimization.evaluation_contract import (
        CONTRACT_CACHE_KEY,
        recorded_evaluation_contract,
    )

    config = _config()
    old = _record(config)
    old[CONTRACT_KEY]["core_metric_definition_version"] = 1
    old["metrics"] = {"definition_version": 1, "objectives": {
        "hsl_panic_episode_loss_max_fraction": 0.0,
    }}
    assert _resume_config_mismatches(old, config)
    (tmp_path / "all_results.bin").write_bytes(msgpack.packb(old, use_bin_type=True))
    with pytest.raises(ValueError, match="critical parameters have changed"):
        _validate_resume_results(str(tmp_path), config)

    config[CONTRACT_CACHE_KEY] = old[CONTRACT_KEY]
    with pytest.raises(ValueError, match="stale metric semantics"):
        recorded_evaluation_contract(config)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_pre_shared_gate_contract_version_cannot_reuse_saved_fitness(tmp_path, version):
    import msgpack
    from optimize import _resume_config_mismatches, _validate_resume_results

    config = _config()
    old = _record(config)
    old[CONTRACT_KEY]["version"] = version
    old[CONTRACT_KEY].pop("risk_model", None)
    old["metrics"] = {"objectives": {"w_0": -1.0}}
    assert any("unsupported or malformed" in item for item in _resume_config_mismatches(old, config))
    (tmp_path / "all_results.bin").write_bytes(msgpack.packb(old, use_bin_type=True))
    with pytest.raises(ValueError, match="critical parameters have changed"):
        _validate_resume_results(str(tmp_path), config)


@pytest.mark.parametrize("backend", ["pymoo"])
@pytest.mark.parametrize("mode", ["disabled", "coin", "position_side", "portfolio"])
@pytest.mark.parametrize("suite", [False, True])
def test_result_writers_persist_contract_before_candidate_projection(
    backend, mode, suite, monkeypatch
):
    from types import SimpleNamespace
    import optimize
    from optimization.callback import build_pymoo_record_entry

    config = _config()
    if mode != "disabled":
        from config.hsl import generated_template

        config = prepare_config(generated_template(clean_config(config), mode), verbose=False)
    config["backtest"]["coins"] = {"binance": ["BTC", "ETH"]}
    metrics = {"suite_metrics": {"scenario": {}}} if suite else {}
    candidate = deepcopy(config)
    candidate["bot"]["long"]["entry_cooldown"]["base_duration_minutes"] = 37.0
    build = lambda *args, **kwargs: deepcopy(candidate)
    if backend == "pymoo":
        entry = build_pymoo_record_entry(
            vector=[37.0],
            metrics=metrics,
            template=config,
            build_config_fn=build,
            overrides_fn=None,
        )
    else:
        monkeypatch.setattr(optimize, "individual_to_config", build)
        entries = []
        optimize._record_individual_result(
            SimpleNamespace(evaluation_metrics=metrics),
            config,
            [],
            SimpleNamespace(record=entries.append),
        )
        entry = entries[0]
    assert entry["provenance"][CONTRACT_KEY] == build_evaluation_contract(config)
    assert optimize._resume_config_mismatches(entry, config) == []
    assert "coins" not in entry["config"]["backtest"]
    if suite:
        assert "backtest_coins" not in entry["provenance"]
    else:
        assert entry["provenance"]["backtest_coins"] == config["backtest"]["coins"]
        config["backtest"]["coins"]["binance"].remove("ETH")
        assert any(
            "backtest.coins" in diff
            for diff in optimize._resume_config_mismatches(entry, config)
        )


def test_added_fixed_backtest_settings_do_not_evade_legacy_comparison():
    from optimize import _resume_config_mismatches

    old = _config()
    old["backtest"].pop("market_settings")
    new = deepcopy(old)
    new["backtest"]["market_settings"] = {"overrides": {"BTC": {"price_step": 0.1}}}
    assert any(
        "backtest.market_settings" in item
        for item in _resume_config_mismatches(old, new)
    )


@pytest.mark.parametrize("snapshot", ["invalid", {"version": 0}])
def test_resume_rejects_unrecognized_contract_snapshot(snapshot):
    from optimize import _resume_config_mismatches

    config = _config()
    old = {**deepcopy(config), CONTRACT_KEY: snapshot}
    assert any(
        "unsupported or malformed" in item
        for item in _resume_config_mismatches(old, config)
    )


def test_new_fixed_runtime_override_cannot_evade_legacy_key_comparison():
    from optimize import _resume_config_mismatches

    old = _config()
    old["optimize"].pop("fixed_runtime_overrides", None)
    new = deepcopy(old)
    new["optimize"]["fixed_runtime_overrides"] = {
        "bot.long.entry_cooldown.base_duration_minutes": 17.0,
    }
    assert any(
        "optimize.fixed_runtime_overrides" in item
        for item in _resume_config_mismatches(old, new)
    )


def test_real_anchored_candidate_record_preserves_other_anchor_policy():
    from optimization.callback import build_pymoo_record_entry
    from optimize import _resume_config_mismatches, individual_to_config
    from optimizer_overrides import optimizer_overrides

    config = _config()
    fixed_path = [
        "bot",
        "long",
        "strategy",
        "trailing_martingale",
        "entry",
        "threshold_base",
    ]
    config[ANCHOR_PLAN_KEY] = {
        "anchors": [
            {"fixed_values": [{"path": fixed_path, "value": 0.01}]},
            {"fixed_values": [{"path": fixed_path, "value": 0.02}]},
        ],
        "key_paths": [["bot", "long", "entry_cooldown", "base_duration_minutes"]],
        "tunable_keys": ["bot.long.entry_cooldown.base_duration_minutes"],
    }
    entry = build_pymoo_record_entry(
        vector=[1.0, 37.0],
        metrics={},
        template=config,
        build_config_fn=individual_to_config,
        overrides_fn=optimizer_overrides,
    )
    assert entry["provenance"]["optimizer_anchor"]["id"] == 1
    assert (
        entry["config"]["bot"]["long"]["strategy"]["trailing_martingale"]["entry"][
            "threshold_base"
        ]
        == 0.02
    )
    assert entry["config"]["bot"]["long"]["entry_cooldown"]["base_duration_minutes"] == 37.0
    assert _resume_config_mismatches(entry, config) == []
    config[ANCHOR_PLAN_KEY]["anchors"][0]["fixed_values"][0]["value"] = 0.03
    assert any(
        "evaluation.anchors" in item
        for item in _resume_config_mismatches(entry, config)
    )


@pytest.mark.parametrize(
    "key,old_value,new_value",
    [
        ("market_settings_sources", {"BTC": "binance"}, {"BTC": "bybit"}),
        ("ohlcv_source_dir", "dataset-a", "dataset-b"),
        ("hlcvs_data_dir", "prepared-a", "prepared-b"),
    ],
)
@pytest.mark.parametrize("record_snapshot", [False, True])
def test_resume_rejects_changed_data_source_selectors(
    tmp_path, key, old_value, new_value, record_snapshot
):
    import msgpack
    from optimize import _resume_config_mismatches, _validate_resume_results

    config = _config()
    config["backtest"][key] = old_value
    old = _record(config) if record_snapshot else deepcopy(config)
    if record_snapshot:
        assert _resume_config_mismatches(old, config) == []
    else:
        assert any(
            "historical evaluator" in x for x in _resume_config_mismatches(old, config)
        )
    old["metrics"] = {"objectives": {"w_0": -1.0}}
    (tmp_path / "all_results.bin").write_bytes(msgpack.packb(old, use_bin_type=True))
    config["backtest"][key] = new_value
    assert any(key in item for item in _resume_config_mismatches(old, config))
    with pytest.raises(ValueError, match="critical parameters have changed"):
        _validate_resume_results(str(tmp_path), config)


def test_gpu_runtime_settings_retain_documented_strict_resume_comparison():
    from optimize import _resume_config_mismatches

    config = _config()
    config["optimize"]["backend"] = "gpu"
    old = _record(config)
    config["optimize"]["gpu"]["batch_size"] = 987
    assert any("gpu" in item for item in _resume_config_mismatches(old, config))




@pytest.mark.parametrize("backend", ["pymoo"])
@pytest.mark.parametrize("token", ["now", "today", "", None])
def test_prepared_dynamic_end_date_rollover_rejects_saved_fitness(
    monkeypatch, backend, token
):
    import utils
    from config import prepare_config
    from optimize import _resume_config_mismatches

    config = _config()
    config["optimize"]["backend"] = backend
    config["backtest"]["end_date"] = token
    monkeypatch.setattr(
        utils, "utc_ms", lambda: utils.date_to_ts("2026-08-21T12:00:00")
    )
    previous = prepare_config(deepcopy(config), verbose=False)
    old = _record(previous)
    assert previous["backtest"]["end_date"] == "2026-08-19"
    assert (
        _resume_config_mismatches(old, prepare_config(deepcopy(config), verbose=False))
        == []
    )
    monkeypatch.setattr(
        utils, "utc_ms", lambda: utils.date_to_ts("2026-08-22T12:00:00")
    )
    current = prepare_config(deepcopy(config), verbose=False)
    assert current["backtest"]["end_date"] == "2026-08-20"
    assert any(
        "backtest.end_date" in item for item in _resume_config_mismatches(old, current)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["pymoo"])
async def test_main_resolves_override_file_before_cpu_candidate_and_rust_payload(
    tmp_path, monkeypatch, backend
):
    import numpy as np
    import optimize

    config = _config()
    config["bot"]["long"]["enabled"] = True
    config["optimize"].update(backend=backend, limits=[])
    config["bot"]["portfolio"]["warmup"]["max_minutes"] = 1.0
    config["backtest"].update(exchanges=["binance"], filter_by_min_effective_cost=False)
    set_side_universe_sources(config, 'approved_coins', {'long': ['BTC'], 'short': []})
    config["coin_overrides"] = {"BTC": {"override_config_path": "coin.json"}}
    (tmp_path / "coin.json").write_text(
        json.dumps(
            {
                "bot": {"long": {"entry_cooldown": {"base_duration_minutes": 37.0}}},
            }
        )
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(optimize.sys, "argv", ["passivbot optimize", str(path)])
    real_execute = optimize.execute_backtest
    observed = []

    class EvaluatedOffline(BaseException):
        pass

    def execute_and_capture(payload, candidate):
        assert payload.bot_params_list[0]["long"]["risk_entry_cooldown_minutes"] == 37.0
        assert (
            candidate["coin_overrides"]["BTC"]["bot"]["long"]["entry_cooldown"][
                "base_duration_minutes"
            ]
            == 37.0
        )
        observed.append(real_execute(payload, candidate))
        raise EvaluatedOffline

    async def evaluate_before_data_download(run_config, *args, **kwargs):
        # Enter the real CPU candidate/evaluation path using only synthetic data,
        # stopping before the CLI attempts market discovery or downloads.
        run_config["backtest"]["coins"] = {"binance": ["BTC"]}
        timestamps = 1704067200000 + np.arange(4, dtype=np.int64) * 60_000
        candles = np.tile([101.0, 99.0, 100.0, 1.0], (4, 1, 1))
        market = {
            "BTC": {
                "qty_step": 0.001,
                "price_step": 0.01,
                "min_qty": 0.001,
                "min_cost": 1.0,
                "c_mult": 1.0,
                "maker": 0.0,
                "taker": 0.0,
                "exchange": "binance",
                "first_valid_index": 0,
                "last_valid_index": 3,
            }
        }
        evaluator = optimize.Evaluator(
            hlcvs_specs={"binance": None},
            btc_usd_specs={},
            msss={"binance": market},
            config=run_config,
            timestamps={"binance": timestamps},
        )
        evaluator.shared_hlcvs_np["binance"] = candles
        evaluator.shared_btc_np["binance"] = np.full(4, 50_000.0)
        vector = optimize.config_to_individual(run_config, evaluator.bounds)
        evaluator.evaluate(vector, [])

    async def metadata(*_args, **_kwargs):
        return None

    monkeypatch.setattr(optimize, "load_markets", metadata)
    monkeypatch.setattr(optimize, "execute_backtest", execute_and_capture)
    monkeypatch.setattr(
        optimize, "format_approved_ignored_coins", evaluate_before_data_download
    )
    with pytest.raises(EvaluatedOffline):
        await optimize.main()
    assert len(observed) == 1


@pytest.mark.parametrize("backend", ["pymoo"])
@pytest.mark.parametrize("token", ["now", "today"])
def test_prepared_cpu_suite_date_rollover_rejects_saved_fitness(
    monkeypatch, backend, token
):
    import utils
    from types import SimpleNamespace
    from config import prepare_config
    from optimize import (
        _materialize_suite_run_contract,
        _materialize_resolved_suite_dates,
        _resume_config_mismatches,
    )
    from suite_runner import apply_scenario, build_scenarios

    config = _config()
    config["optimize"]["backend"] = backend
    suite = {
        "enabled": True,
        "exchanges": ["binance"],
        "scenarios": [
            {"label": "rolling", "start_date": "2026-08-01", "end_date": token},
        ],
    }

    def prepared_on(day):
        monkeypatch.setattr(utils, "utc_ms", lambda: utils.date_to_ts(day))
        run = prepare_config(deepcopy(config), verbose=False)
        _materialize_suite_run_contract(run, suite)
        scenarios, _ = build_scenarios(suite, base_exchanges=["binance"])
        raw, _ = apply_scenario(
            run, scenarios[0], ["BTC"], [], ["binance"], {"BTC"}, quiet=True
        )
        for key in ("coins", "cache_dir"):
            raw["backtest"].pop(key, None)
        prepared = prepare_config(raw, verbose=False)
        metadata = {
            f"requested_{key}": prepared["backtest"][key]
            for key in ("start_date", "end_date")
        }
        _materialize_resolved_suite_dates(
            run,
            [
                SimpleNamespace(
                    label="rolling", msss={"binance": {"__meta__": metadata}}
                )
            ],
        )
        return run

    old = _record(prepared_on("2026-08-21T12:00:00"))
    assert _resume_config_mismatches(old, prepared_on("2026-08-21T18:00:00")) == []
    current = prepared_on("2026-08-22T12:00:00")
    assert old["backtest"]["end_date"] == current["backtest"]["end_date"]
    assert any(
        "backtest.scenarios" in item for item in _resume_config_mismatches(old, current)
    )


@pytest.mark.parametrize("backend", ["pymoo"])
@pytest.mark.parametrize("file_present", [False, True])
def test_legacy_file_override_results_require_historical_policy_evidence(
    tmp_path, backend, file_present
):
    import msgpack
    from config.overrides import parse_overrides
    from optimize import _resume_config_mismatches, _validate_resume_results

    config = _config()
    config["optimize"]["backend"] = backend
    patch = {"bot": {"long": {"entry_cooldown": {"base_duration_minutes": 37.0}}}}
    path = tmp_path / "coin.json"
    if file_present:
        path.write_text(json.dumps(patch))
    config["coin_overrides"] = {"BTC": patch}
    current = parse_overrides(config, verbose=False)
    old = deepcopy(config)
    old["coin_overrides"] = {"BTC": {"override_config_path": str(path)}}
    old["metrics"] = {"objectives": {"w_0": -1.0}}
    (tmp_path / "all_results.bin").write_bytes(msgpack.packb(old, use_bin_type=True))
    mismatches = _resume_config_mismatches(old, current)
    assert any(
        "legacy results reference unresolved coin override files" in x
        for x in mismatches
    )
    with pytest.raises(ValueError, match="critical parameters have changed"):
        _validate_resume_results(str(tmp_path), current)
    # Resolving config values still cannot prove a legacy evaluator implementation.
    old["coin_overrides"] = deepcopy(current["coin_overrides"])
    assert any(
        "historical evaluator" in x for x in _resume_config_mismatches(old, current)
    )


def test_resume_requires_matching_historical_implementation_identity(monkeypatch):
    import optimization.evaluation_contract as contracts
    from optimize import _resume_config_mismatches

    config = _config()
    old = _record(config)
    assert _resume_config_mismatches(old, config) == []
    changed = deepcopy(old[CONTRACT_KEY]["implementation"])
    changed["python_source_sha256"] = "changed-evaluator"
    monkeypatch.setattr(
        contracts, "evaluation_implementation_identity", lambda: changed
    )
    assert any(
        "evaluation.implementation" in x for x in _resume_config_mismatches(old, config)
    )
    old[CONTRACT_KEY].pop("implementation")
    assert any(
        "historical evaluator" in x for x in _resume_config_mismatches(old, config)
    )
    old.pop(CONTRACT_KEY)
    assert any(
        "historical evaluator" in x for x in _resume_config_mismatches(old, config)
    )


@pytest.mark.parametrize(
    "change",
    ["fixed_policy", "implementation", "remove_contract", "remove_implementation"],
)
def test_resume_checks_each_reconstructed_record_contract(tmp_path, change):
    import msgpack
    from opt_utils import generate_incremental_diff
    from optimize import _validate_resume_results

    config = _config()
    first = _record(config)
    second = deepcopy(first)
    if change == "fixed_policy":
        second["bot"]["portfolio"]["risk"]["hsl"]["scope"] = "position_side"
        second[CONTRACT_KEY] = build_evaluation_contract(prepare_config(clean_config(second), verbose=False))
    elif change == "implementation":
        second[CONTRACT_KEY]["implementation"][
            "rust_artifact_sha256"
        ] = "other-artifact"
    elif change == "remove_contract":
        second.pop(CONTRACT_KEY)
    else:
        second[CONTRACT_KEY].pop("implementation")
    packer = msgpack.Packer(use_bin_type=True)
    (tmp_path / "all_results.bin").write_bytes(
        packer.pack(first) + packer.pack(generate_incremental_diff(first, second))
    )
    with pytest.raises(ValueError, match="Mismatches detected at result 2"):
        _validate_resume_results(str(tmp_path), config)


def test_uniform_compressed_contract_history_allows_candidate_changes(tmp_path):
    import msgpack
    from opt_utils import generate_incremental_diff
    from optimize import _validate_resume_results

    config = _config()
    first = _record(config)
    second = deepcopy(first)
    second["bot"]["long"]["entry_cooldown"]["base_duration_minutes"] = 37.0
    second["metrics"] = {"objectives": {"w_0": 0.5}}
    packer = msgpack.Packer(use_bin_type=True)
    (tmp_path / "all_results.bin").write_bytes(
        packer.pack(first) + packer.pack(generate_incremental_diff(first, second))
    )
    state = {}
    assert _validate_resume_results(str(tmp_path), config, resume_state=state) == 2
    assert state["previous_data"] == second


@pytest.mark.parametrize("change", ["missing", "implementation", "prepared_data"])
def test_empty_gpu_seed_scores_require_the_same_evaluation_identity(tmp_path, change):
    import pickle
    from optimize import _validate_resume_results
    from optimization.native_checkpoint import CHECKPOINT_VERSION

    config = _config()
    config["optimize"]["backend"] = "gpu"
    config["_optimizer_prepared_dataset_identity"] = {"version": 1, "digest": "data"}
    stored = build_evaluation_contract(config)
    if change == "missing":
        stored = None
    elif change == "implementation":
        stored["implementation"]["rust_artifact_sha256"] = "older-artifact"
    else:
        stored["prepared_data"] = {"version": 1, "digest": "older-data"}
    checkpoint = {
        CONTRACT_KEY: stored,
        "backend": "gpu", "version": CHECKPOINT_VERSION, "completed": 0,
    }
    (tmp_path / "all_results.bin").write_bytes(b"")
    path = tmp_path / "checkpoint.pkl"
    path.write_bytes(pickle.dumps(checkpoint))
    with pytest.raises(ValueError, match="checkpoint evaluation contract changed"):
        _validate_resume_results(str(tmp_path), config, checkpoint_path=str(path))
