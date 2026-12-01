from pathlib import Path
import json
from copy import deepcopy
import os
import subprocess
import sys

import pytest

from config import CONFIG_SCHEMA_VERSION
from trailing_diagnostics import (
    build_trailing_diagnostic,
    build_trailing_inputs_from_snapshot,
    build_trailing_martingale_close_diagnostic,
    selected_mode_from_order_type,
)
from trailing_diagnostics_tool import (
    TrailingDiagnosticsState,
    WIZARD_CORE_KEYS,
    create_state_from_sources,
    execute_command,
    render_screen,
)


@pytest.fixture
def require_real_passivbot_rust_module():
    import passivbot_rust as pbr

    if getattr(pbr, "__is_stub__", False):
        pytest.fail(
            "trailing-martingale parity tests require the real passivbot_rust extension"
        )


def _sample_config():
    params = {
        "entry_grid_reentry_qty_multiplier": 1.0,
        "entry_log_range_1h_slope": 0.0,
        "entry_log_range_1m_slope": 0.0,
        "entry_exposure_ratio_slope": 0.0,
        "entry_grid_threshold_base_fraction": 0.01,
        "entry_initial_ema_distance_fraction": 0.01,
        "entry_initial_qty_fraction": 0.1,
        "entry_trailing_reentry_qty_multiplier": 1.0,
        "entry_trailing_retracement_base_fraction": 0.01,
        "entry_trailing_threshold_base_fraction": 0.01,
        "risk_we_excess_allowance_fraction": 0.0,
        "close_grid_qty_fraction": 1.0,
        "close_trailing_qty_fraction": 1.0,
        "close_trailing_retracement_base_fraction": 0.01,
        "close_trailing_threshold_base_fraction": 0.01,
        "risk_wel_enforcer_threshold_ratio": 0.0,
        "total_wallet_exposure_limit_ratio": 2.0,
        "n_positions": 10,
    }
    # Snapshot fixtures omit M1 metadata: declare that dimension canonically unused.
    params["strategy"] = {"trailing_martingale": {branch: {
        "threshold_log_range_1m_slope": 0., "retracement_log_range_1m_slope": 0.
    } for branch in ("entry", "close")}}
    return {"bot": {"portfolio": {"strategy_kind": "trailing_martingale"},
                    "long": deepcopy(params), "short": deepcopy(params)}}


def _sample_snapshot():
    return {
        "payload": {
            "account": {"balance_raw": 1000.0},
            "positions": {
                "BTC/USDT:USDT": {
                    "long": {"size": 0.001, "price": 100000.0},
                    "short": {"size": 0.0, "price": 0.0},
                }
            },
            "market": {
                "BTC/USDT:USDT": {
                    "last_price": 100500.0,
                    "qty_step": 0.001,
                    "price_step": 0.1,
                    "min_qty": 0.001,
                    "min_cost": 1.0,
                    "effective_min_cost": 5.0,
                    "c_mult": 1.0,
                    "entry_log_range_ema_1h": {"long": 0.0, "short": 0.0},
                    "ema_bands": {
                        "long": {"lower": 100200.0, "upper": 100400.0},
                        "short": {"lower": 100200.0, "upper": 100400.0},
                    },
                    "trailing": {
                        "long": {
                            "min_since_open": 99500.0,
                            "max_since_min": 100800.0,
                            "max_since_open": 100900.0,
                            "min_since_max": 100100.0,
                        }
                    },
                }
            },
            "trailing": {
                "BTC/USDT:USDT": {
                    "long": {
                        "extrema": {
                            "min_since_open": 99500.0,
                            "max_since_min": 100800.0,
                            "max_since_open": 100900.0,
                            "min_since_max": 100100.0,
                        }
                    }
                }
            },
        }
    }


@pytest.fixture
def ema_anchor_config_path(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "config_version": CONFIG_SCHEMA_VERSION,
        "bot": {"portfolio": {"strategy_kind": "ema_anchor"}},
    }))
    return path


def test_ema_anchor_snapshot_requires_explicit_trailing_wizard(tmp_path, ema_anchor_config_path):
    snapshot = _sample_snapshot()
    snapshot["payload"]["trailing"] = {
        "_meta": {
            "diagnostics_supported": False,
            "strategy_kind": "ema_anchor",
            "reason": "strategy_has_no_trailing_diagnostics",
        }
    }
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=(
            "snapshot trailing diagnostics are not supported for strategy "
            "'ema_anchor'.*use --wizard"
        ),
    ):
        create_state_from_sources(
            config_path=str(ema_anchor_config_path),
            monitor_root=None,
            exchange=None,
            user=None,
            snapshot_path=str(snapshot_path),
            symbol=None,
            pside="long",
            wizard=False,
        )


def test_ema_anchor_wizard_state_cannot_reload_unsupported_snapshot(
    tmp_path, monkeypatch, ema_anchor_config_path
):
    snapshot = _sample_snapshot()
    snapshot["payload"]["trailing"] = {
        "_meta": {
            "diagnostics_supported": False,
            "strategy_kind": "ema_anchor",
            "reason": "strategy_has_no_trailing_diagnostics",
        }
    }
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    monkeypatch.setattr(
        "trailing_diagnostics_tool.prompt_manual_wizard", lambda defaults: defaults
    )

    state = create_state_from_sources(
        config_path=str(ema_anchor_config_path),
        monitor_root=None,
        exchange=None,
        user=None,
        snapshot_path=str(snapshot_path),
        symbol=None,
        pside="long",
        wizard=True,
    )

    assert state.can_reload_from_snapshot() is False
    assert execute_command(state, "side short") is False
    assert state.pside == "short"
    assert state.status_lines == ["Updated side to short in manual mode."]
    assert execute_command(state, "symbol BTC") is False
    assert state.symbol == "BTC/USDT:USDT"
    assert state.status_lines == [
        "symbol switching requires a supported snapshot + config source"
    ]


def _hype_trailing_martingale_close_inputs():
    return {"minimum_coin_age_days": 0.0,
        "symbol": "HYPE/USDT:USDT",
        "pside": "long",
        "current_price": 60.6695,
        "exchange": {
            "qty_step": 0.1,
            "price_step": 0.001,
            "min_qty": 0.1,
            "min_cost": 1.0,
            "c_mult": 1.0,
            "maker_fee_fraction": 0.0002,
            "taker_fee_fraction": 0.00055,
        },
        "state": {
            "balance": 99.88140021,
            "order_book": {"bid": 60.6695, "ask": 60.6695},
            "ema_bands": {"upper": 60.6695, "lower": 60.6695},
            "log_range_ema_1m": 0.0014553489538740175,
            "log_range_ema_1h": 0.013108943219306139,
        },
        "bot_params": {
            "wallet_exposure_limit_ratio": 0.5,
            "total_wallet_exposure_limit_ratio": 1.5,
            "n_positions": 3,
            "risk_we_excess_allowance_fraction": 0.66,
            "risk_wel_enforcer_enabled": False,
            "risk_wel_enforcer_threshold_ratio": 1.0,
        },
        "runtime": {"effective_wallet_exposure_limit_ratio": 0.5},
        "close_params": {
            "qty_fraction": 0.23,
            "threshold_base_fraction": -0.0143,
            "threshold_exposure_ratio_slope": -0.0278,
            "threshold_log_range_1h_slope": 0.19,
            "threshold_log_range_1m_slope": 7.93,
            "retracement_base_fraction": 0.0001,
            "retracement_log_range_1h_slope": 0.001211,
            "retracement_log_range_1m_slope": 0.000449,
        },
        "position": {"size": 0.1, "price": 60.675},
        "trailing": {
            "min_since_open": sys.float_info.max,
            "max_since_min": 0.0,
            "max_since_open": 0.0,
            "min_since_max": sys.float_info.max,
        },
    }


def test_trailing_martingale_close_diagnostic_uses_rust_dynamic_terms(
    require_real_passivbot_rust_module,
):
    inputs = _hype_trailing_martingale_close_inputs()

    diagnostic = build_trailing_martingale_close_diagnostic(inputs)

    wallet_exposure = 0.1 * 60.675 / inputs["state"]["balance"]
    effective_wel = 0.5 * 1.66
    wallet_exposure_ratio = wallet_exposure / effective_wel
    expected_threshold = (
        -0.0143
        + wallet_exposure_ratio * -0.0278
        + inputs["state"]["log_range_ema_1m"] * 7.93
        + inputs["state"]["log_range_ema_1h"] * 0.19
    )
    expected_retracement = (
        0.0001
        + inputs["state"]["log_range_ema_1m"] * 0.000449
        + inputs["state"]["log_range_ema_1h"] * 0.001211
    )

    assert diagnostic is not None
    assert diagnostic["threshold_fraction"] == pytest.approx(expected_threshold)
    assert diagnostic["retracement_fraction"] == pytest.approx(expected_retracement)
    assert sum(diagnostic["threshold_terms"].values()) == pytest.approx(expected_threshold)
    assert diagnostic["effective_wallet_exposure_limit_ratio"] == pytest.approx(effective_wel)
    assert diagnostic["wallet_exposure_ratio"] == pytest.approx(wallet_exposure_ratio)
    assert diagnostic["log_range_ema_1m"] == pytest.approx(
        inputs["state"]["log_range_ema_1m"]
    )
    assert diagnostic["log_range_ema_1h"] == pytest.approx(
        inputs["state"]["log_range_ema_1h"]
    )
    assert diagnostic["threshold_fraction"] != pytest.approx(-0.014500652114747214)


def test_trailing_martingale_reset_extrema_cannot_emit_ordinary_trailing_close(
    require_real_passivbot_rust_module,
):
    inputs = _hype_trailing_martingale_close_inputs()

    reset = build_trailing_martingale_close_diagnostic(inputs)
    inputs["trailing"] = {
        "min_since_open": 60.0,
        "max_since_min": 61.0,
        "max_since_open": 61.0,
        "min_since_max": 60.0,
    }
    seeded = build_trailing_martingale_close_diagnostic(inputs)

    assert reset is not None
    assert reset["order_type"] == "close_trailing_long"
    assert reset["qty"] == pytest.approx(0.0)
    assert reset["triggered"] is False
    assert reset["status"] == "unavailable"
    assert reset["retracement_price"] is None
    assert reset["retracement_price_reason"] == "trailing_extremum_uninitialized"
    assert reset["retracement_met"] is None
    assert seeded is not None
    assert seeded["order_type"] == "close_trailing_long"
    assert seeded["qty"] < 0.0
    assert seeded["triggered"] is True
    assert seeded["status"] == "triggered"


def test_build_trailing_inputs_from_snapshot_extracts_required_fields():
    inputs = build_trailing_inputs_from_snapshot(
        _sample_config(),
        _sample_snapshot(),
        symbol="BTC/USDT:USDT",
        pside="long",
    )

    assert inputs["symbol"] == "BTC/USDT:USDT"
    assert inputs["pside"] == "long"
    assert inputs["balance_raw"] == pytest.approx(1000.0)
    assert inputs["current_price"] == pytest.approx(100500.0)
    assert inputs["c_mult"] == pytest.approx(1.0)
    assert inputs["wallet_exposure_limit_ratio"] == pytest.approx(0.2)
    assert inputs["total_wallet_exposure_limit_ratio"] == pytest.approx(2.0)
    assert inputs["h1_log_range_ema"] == pytest.approx(0.0)
    assert inputs["ema_lower"] == pytest.approx(100200.0)
    assert inputs["min_since_open"] == pytest.approx(99500.0)


@pytest.mark.parametrize("pside", ["long", "short"])
def test_hourly_log_range_snapshot_uses_current_field_without_rescaling(pside):
    snapshot = _sample_snapshot()
    market = snapshot["payload"]["market"]["BTC/USDT:USDT"]
    market["entry_log_range_ema_1h"][pside] = .025
    market["entry_volatility_logrange_ema"] = {pside: .99}
    inputs = build_trailing_inputs_from_snapshot(
        _sample_config(), snapshot, symbol="BTC/USDT:USDT", pside=pside
    )
    assert inputs["h1_log_range_ema"] == .025


def test_snapshot_requires_current_hourly_log_range_field():
    snapshot = _sample_snapshot()
    market = snapshot["payload"]["market"]["BTC/USDT:USDT"]
    market["entry_volatility_logrange_ema"] = market.pop("entry_log_range_ema_1h")
    with pytest.raises(KeyError, match=r"entry_log_range_ema_1h.long"):
        build_trailing_inputs_from_snapshot(
            _sample_config(), snapshot, symbol="BTC/USDT:USDT", pside="long"
        )


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), "invalid", True])
@pytest.mark.parametrize("field", ["h1_log_range_ema", "ema_lower", "ema_upper"])
def test_snapshot_import_rejects_unavailable_indicators(value, field):
    snapshot = _sample_snapshot()
    market = snapshot["payload"]["market"]["BTC/USDT:USDT"]
    if field == "h1_log_range_ema":
        market["entry_log_range_ema_1h"]["long"] = value
    else:
        market["ema_bands"]["long"]["lower" if field == "ema_lower" else "upper"] = value
    with pytest.raises(ValueError, match="snapshot indicator unavailable"):
        build_trailing_inputs_from_snapshot(_sample_config(), snapshot,
            symbol="BTC/USDT:USDT", pside="long")


def test_snapshot_import_retains_current_m1_value_and_rejects_unavailable_status():
    snapshot = _sample_snapshot()
    market = snapshot["payload"]["market"]["BTC/USDT:USDT"]
    market["strategy_inputs"] = {"long": {
        "m1_log_range": {"status": "available", "value": .025},
        "h1_log_range": {"status": "available", "value": 0.0},
    }}
    inputs = build_trailing_inputs_from_snapshot(_sample_config(), snapshot,
        symbol="BTC/USDT:USDT", pside="long")
    assert inputs["m1_log_range_ema"] == .025
    assert inputs["h1_log_range_ema"] == 0.0
    market["strategy_inputs"]["long"]["m1_log_range"] = {"status": "unavailable", "value": None}
    with pytest.raises(ValueError, match=r"strategy_inputs.long.m1_log_range"):
        build_trailing_inputs_from_snapshot(_sample_config(), snapshot,
            symbol="BTC/USDT:USDT", pside="long")


@pytest.mark.parametrize("value", [None, 0.0])
def test_snapshot_cli_state_distinguishes_missing_from_real_zero(tmp_path, value):
    snapshot = _sample_snapshot()
    market = snapshot["payload"]["market"]["BTC/USDT:USDT"]
    market["entry_log_range_ema_1h"]["long"] = value
    market["strategy_inputs"] = {"long": {"h1_log_range": {
        "status": "unavailable" if value is None else "available", "value": value}}}
    market["strategy_inputs"]["long"]["m1_log_range"] = {"status": "available", "value": 0.}
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(snapshot))
    config_path = Path(__file__).parents[1] / "configs/examples/default_trailing_martingale_long.json"
    kwargs = dict(config_path=str(config_path), monitor_root=None, exchange=None, user=None,
                  snapshot_path=str(path), symbol="BTC", pside="long", wizard=False)
    if value is None:
        with pytest.raises(ValueError, match=r"(entry_log_range_ema_1h|strategy_inputs).long"):
            create_state_from_sources(**kwargs)
    else:
        state = create_state_from_sources(**kwargs)
        assert state.inputs["h1_log_range_ema"] == 0.0


@pytest.mark.parametrize("override_key", [None, "BTC", "BTC/USDT:USDT"])
def test_not_required_snapshot_transport_needs_resolved_current_config(override_key):
    from config.load import load_prepared_config
    config = load_prepared_config(str(Path(__file__).parents[1] / "configs/examples/default_trailing_martingale_long.json"),
        live_only=True, target="canonical", verbose=False, log_info=False)
    for branch in ("entry", "close"):
        for consumer in ("threshold", "retracement"):
            config["bot"]["long"]["strategy"]["trailing_martingale"][branch][f"{consumer}_log_range_1h_slope"] = 0.
    if override_key:
        config["coin_overrides"] = {override_key: {"bot": {"long": {"strategy": {
            "trailing_martingale": {"close": {"retracement_log_range_1h_slope": .25}}}}}}}
    snapshot = _sample_snapshot()
    market = snapshot["payload"]["market"]["BTC/USDT:USDT"]
    market["entry_log_range_ema_1h"]["long"] = None
    market["strategy_inputs"] = {"long": {"h1_log_range": {
        "status": "not_required", "required": False, "value": None}}}
    market["strategy_inputs"]["long"]["m1_log_range"] = {"status": "available", "value": 0.}
    if override_key:
        with pytest.raises(ValueError, match="snapshot indicator unavailable"):
            build_trailing_inputs_from_snapshot(config, snapshot, symbol="BTC/USDT:USDT", pside="long")
    else:
        inputs = build_trailing_inputs_from_snapshot(config, snapshot, symbol="BTC/USDT:USDT", pside="long")
        assert inputs["h1_log_range_ema"] == 0.
        assert inputs["not_required_indicators"] == ["h1_log_range"]


@pytest.mark.parametrize("policy", ["required", "unused", "unknown"])
def test_legacy_snapshot_cli_never_defaults_missing_required_m1(tmp_path, monkeypatch, policy):
    import trailing_diagnostics_tool as tool

    source_config = Path(__file__).parents[1] / "configs/examples/default_trailing_martingale_long.json"
    config = json.loads(source_config.read_text())
    if policy == "unused":
        for branch in ("entry", "close"):
            for consumer in ("threshold", "retracement"):
                config["bot"]["global"]["strategy"]["trailing_martingale"][branch][f"{consumer}_log_range_1m_slope"] = 0.
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    path = tmp_path / "legacy-snapshot.json"
    snapshot = _sample_snapshot()
    assert "strategy_inputs" not in snapshot["payload"]["market"]["BTC/USDT:USDT"]
    path.write_text(json.dumps(snapshot))
    if policy == "unknown":
        load = tool.load_prepared_config
        def incomplete_config(*args, **kwargs):
            result = load(*args, **kwargs)
            result["bot"]["long"].pop("strategy")
            return result
        monkeypatch.setattr(tool, "load_prepared_config", incomplete_config)
    kwargs = dict(config_path=str(config_path), monitor_root=None, exchange=None, user=None,
                  snapshot_path=str(path), symbol="BTC", pside="long", wizard=False)
    if policy != "unused":
        with pytest.raises(ValueError, match=r"strategy_inputs.long.m1_log_range"):
            create_state_from_sources(**kwargs)
    else:
        state = create_state_from_sources(**kwargs)
        assert state.inputs["m1_log_range_ema"] == 0.
        assert state.inputs["not_required_indicators"] == ["m1_log_range"]


def test_snapshot_trailing_diagnostic_caps_excess_by_total_wallet_exposure_limit_ratio():
    config = _sample_config()
    side_cfg = config["bot"]["long"]
    side_cfg.pop("total_wallet_exposure_limit_ratio")
    side_cfg.pop("n_positions")
    side_cfg.pop("risk_we_excess_allowance_fraction")
    side_cfg["risk"] = {
        "total_wallet_exposure_limit_ratio": 0.2,
        "max_positions": 1,
        "we_excess_allowance_fraction": 0.5,
    }
    inputs = build_trailing_inputs_from_snapshot(
        config,
        _sample_snapshot(),
        symbol="BTC/USDT:USDT",
        pside="long",
    )

    diagnostic = build_trailing_diagnostic(inputs)

    assert inputs["wallet_exposure_limit_ratio"] == pytest.approx(0.2)
    assert inputs["total_wallet_exposure_limit_ratio"] == pytest.approx(0.2)
    assert diagnostic["allowed_wallet_exposure_limit_ratio"] == pytest.approx(0.2)
    assert diagnostic["entry"]["limit_cap"] == pytest.approx(0.2)


def test_snapshot_trailing_diagnostic_excess_is_always_bounded():
    config = _sample_config()
    side_cfg = config["bot"]["long"]
    side_cfg.pop("total_wallet_exposure_limit_ratio")
    side_cfg.pop("n_positions")
    side_cfg.pop("risk_we_excess_allowance_fraction")
    side_cfg["risk"] = {
        "total_wallet_exposure_limit_ratio": 0.2,
        "max_positions": 1,
        "we_excess_allowance_fraction": 0.5,
    }
    inputs = build_trailing_inputs_from_snapshot(
        config,
        _sample_snapshot(),
        symbol="BTC/USDT:USDT",
        pside="long",
    )

    diagnostic = build_trailing_diagnostic(inputs)

    assert "risk_we_excess_allowance_mode" not in inputs
    assert diagnostic["allowed_wallet_exposure_limit_ratio"] == pytest.approx(0.2)
    assert diagnostic["entry"]["limit_cap"] == pytest.approx(0.2)


def test_build_trailing_diagnostic_matches_monitor_slice():
    inputs = build_trailing_inputs_from_snapshot(
        _sample_config(),
        _sample_snapshot(),
        symbol="BTC/USDT:USDT",
        pside="long",
    )

    diagnostic = build_trailing_diagnostic(inputs)

    assert diagnostic["entry"]["order_type"] == "entry_trailing_normal_long"
    assert diagnostic["entry"]["threshold_met"] is False
    assert diagnostic["entry"]["retracement_met"] is True
    assert diagnostic["close"]["order_type"] == "close_trailing_long"
    assert diagnostic["close"]["selected_mode"] == "trailing"
    assert diagnostic["close"]["threshold_met"] is False


def test_trailing_diagnostic_keeps_threshold_state_when_next_close_is_grid():
    config = _sample_config()
    config["bot"]["long"]["close_trailing_retracement_base_fraction"] = 0.0
    inputs = build_trailing_inputs_from_snapshot(
        config,
        _sample_snapshot(),
        symbol="BTC/USDT:USDT",
        pside="long",
    )

    diagnostic = build_trailing_diagnostic(inputs)

    assert diagnostic["close"] is not None
    assert diagnostic["close"]["order_type"] == "close_grid_long"
    assert diagnostic["close"]["selected_mode"] == "grid"
    assert diagnostic["close"]["triggered"] is False
    assert diagnostic["close"]["status"] == "waiting_threshold"
    assert diagnostic["close"]["threshold_met"] is False
    assert diagnostic["close"]["threshold_price"] == pytest.approx(101000.0)
    assert diagnostic["close"]["retracement_fraction"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("order_type", "has_order", "expected"),
    [
        ("close_trailing_long", True, "trailing"),
        ("close_auto_reduce_wel_long", True, "auto_reduce"),
        ("close_unstuck_long", True, "unstuck"),
        ("close_grid_long", True, "grid"),
        ("empty", False, "none"),
        ("unknown_custom_order", True, "other"),
    ],
)
def test_selected_mode_from_order_type_uses_specific_non_trailing_labels(
    order_type, has_order, expected
):
    assert selected_mode_from_order_type(order_type, has_order=has_order) == expected


def test_trailing_diagnostics_tool_commands_render_and_set_values(tmp_path, monkeypatch):
    inputs = build_trailing_inputs_from_snapshot(
        _sample_config(),
        _sample_snapshot(),
        symbol="BTC/USDT:USDT",
        pside="long",
    )
    state = TrailingDiagnosticsState(
        source_label="test",
        symbol="BTC/USDT:USDT",
        pside="long",
        baseline_inputs=dict(inputs),
        inputs=dict(inputs),
    )

    rendered = render_screen(state, width=140)
    assert "Entry" in rendered
    assert "Close" in rendered
    assert "Config Inputs" in rendered
    assert "total_wallet_exposure_limit_ratio=2" in rendered
    assert "set <key> <value>" in rendered

    assert execute_command(state, "set current_price 99999") is False
    assert state.inputs["current_price"] == pytest.approx(99999.0)
    assert "Set current_price=99999.0" in state.status_lines[0]
    assert execute_command(state, "edit current_price 100001") is False
    assert state.inputs["current_price"] == pytest.approx(100001.0)

    monkeypatch.chdir(tmp_path)
    assert execute_command(state, "dump") is False
    dump_files = list((tmp_path / "tmp").glob("trailing_diagnostics_dump_*.json"))
    assert dump_files
    assert execute_command(state, "reset") is False
    assert state.inputs["current_price"] == pytest.approx(inputs["current_price"])


def test_wizard_core_keys_do_not_repeat_shared_params():
    assert WIZARD_CORE_KEYS.count("wallet_exposure_limit_ratio") == 1
    assert WIZARD_CORE_KEYS.count("risk_we_excess_allowance_fraction") == 1


def test_trailing_diagnostics_tool_help_runs_without_import_errors():
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    src_path = str(repo_root / "src")
    env["PYTHONPATH"] = (
        src_path if not env.get("PYTHONPATH") else f"{src_path}{os.pathsep}{env['PYTHONPATH']}"
    )
    result = subprocess.run(
        [sys.executable, "src/tools/trailing_diagnostics.py", "--help"],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Interactive trailing diagnostics explorer" in result.stdout
    assert "--wizard" in result.stdout
    assert "--snapshot-path" in result.stdout


def test_trailing_diagnostics_separate_retracement_slopes_and_deferred_mode(
    require_real_passivbot_rust_module,
):
    from trailing_diagnostics import (
        build_trailing_close_diagnostic,
        entry_trailing_limit_cap,
    )

    # Flat-series zero-base retracement with positive vol slope reports 'deferred', not 'grid_only'.
    cap_def, mode_def = entry_trailing_limit_cap(
        wallet_exposure_limit_ratio=0.5,
        risk_we_excess_allowance_fraction=0.0,
        total_wallet_exposure_limit_ratio=1.0,
        entry_trailing_retracement_base_fraction=0.0,
        wallet_exposure=0.1,
        entry_retracement_log_range_1h_slope=1.0,
        h1_log_range_ema=0.0,
    )
    assert (cap_def, mode_def) == (None, "deferred")

    # Intentional zero-base zero-slope grid remains 'grid_only'.
    cap_grid, mode_grid = entry_trailing_limit_cap(
        wallet_exposure_limit_ratio=0.5,
        risk_we_excess_allowance_fraction=0.0,
        total_wallet_exposure_limit_ratio=1.0,
        entry_trailing_retracement_base_fraction=0.0,
        wallet_exposure=0.1,
    )
    assert (cap_grid, mode_grid) == (None, "grid_only")

    # Close diagnostic uses distinct close_retracement slopes and close_threshold_exposure_ratio_slope.
    close_diag = build_trailing_close_diagnostic({
        "symbol": "BTC/USDT:USDT",
        "pside": "long",
        "balance_raw": 1000.0,
        "current_price": 102.0,
        "position_size": 5.0,
        "position_price": 100.0,
        "qty_step": 0.1,
        "price_step": 0.01,
        "min_qty": 0.1,
        "min_cost": 5.0,
        "c_mult": 1.0,
        "close_grid_qty_fraction": 0.5,
        "close_trailing_qty_fraction": 0.5,
        "close_trailing_retracement_base_fraction": 0.005,
        "close_trailing_threshold_base_fraction": 0.01,
        "close_log_range_1h_slope": 0.5,
        "close_log_range_1m_slope": 2.0,
        "close_threshold_exposure_ratio_slope": -0.01,
        "close_retracement_log_range_1h_slope": 0.1,
        "close_retracement_log_range_1m_slope": 0.2,
        "h1_log_range_ema": 0.02,
        "m1_log_range_ema": 0.005,
        "wallet_exposure_limit_ratio": 1.0,
        "risk_we_excess_allowance_fraction": 0.0,
        "total_wallet_exposure_limit_ratio": 1.0,
        "risk_wel_enforcer_threshold_ratio": 1.0,
        "max_since_open": 103.0,
        "min_since_max": 102.0,
        "min_since_open": 99.0,
        "max_since_min": 102.0,
    })
    assert close_diag is not None
    # threshold = 0.01 + 0.5*(-0.01) + 0.02*0.5 + 0.005*2.0 = 0.025
    # retracement = 0.005 + max(0, 0.02*0.1 + 0.005*0.2) = 0.008 (NOT 0.025!)
    assert close_diag["threshold_fraction"] == pytest.approx(0.025)
    assert close_diag["retracement_fraction"] == pytest.approx(0.008)

    # Flat-series deferred close reports status='deferred' instead of 'armed'.
    deferred_close = build_trailing_close_diagnostic({
        "symbol": "BTC/USDT:USDT",
        "pside": "long",
        "balance_raw": 1000.0,
        "current_price": 101.0,
        "position_size": 5.0,
        "position_price": 100.0,
        "qty_step": 0.1,
        "price_step": 0.01,
        "min_qty": 0.1,
        "min_cost": 5.0,
        "c_mult": 1.0,
        "close_grid_qty_fraction": 0.5,
        "close_trailing_qty_fraction": 0.5,
        "close_trailing_retracement_base_fraction": 0.0,
        "close_trailing_threshold_base_fraction": 0.0,
        "close_log_range_1h_slope": 0.0,
        "close_log_range_1m_slope": 0.0,
        "close_retracement_log_range_1h_slope": 1.0,
        "close_retracement_log_range_1m_slope": 0.0,
        "h1_log_range_ema": 0.0,
        "m1_log_range_ema": 0.0,
        "wallet_exposure_limit_ratio": 1.0,
        "risk_we_excess_allowance_fraction": 0.0,
        "total_wallet_exposure_limit_ratio": 1.0,
        "risk_wel_enforcer_threshold_ratio": 1.0,
        "max_since_open": 101.0,
        "min_since_max": 101.0,
        "min_since_open": 100.0,
        "max_since_min": 101.0,
    })
    assert deferred_close is not None
    assert deferred_close["selected_mode"] == "none"
    assert deferred_close["status"] == "deferred"
    assert deferred_close["qty"] == 0.0
