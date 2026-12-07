from config.schema import get_expanded_config_prototype
import asyncio
from copy import deepcopy
import json
from pathlib import Path

import pytest

from tools import iterative_backtester as ib


def test_result_files_preserve_values_with_compact_scenarios(tmp_path):
    session = ib.IterativeBacktestSession(Path("config.json"), None, False)
    session.session_dir = tmp_path
    cfg = {"backtest": {"scenarios": [
        {"label": "base"}, {"label": "recent", "start_date": "2025-10-02"},
    ]}}
    folder = session._write_results(
        1, 1_700_000_000_000, {"binance": {"score": 1.0}}, {"score": 1.0},
        cfg, (1.0, 2.0), 1.0,
    )
    rendered = (folder / "config_used.json").read_text()
    assert json.loads(rendered) == cfg
    assert '{"label": "base"}' in rendered
    assert '{"label": "recent", "start_date": "2025-10-02"}' in rendered
    report = json.loads((folder / "analysis.json").read_text())
    assert report["score_vector"] == [1.0, 2.0]
    assert report["analysis_per_exchange"] == {"binance": {"score": 1.0}}
    assert (folder / "analysis.json").read_text() == json.dumps(report, indent=2, sort_keys=True)


def test_iteration_directory_never_reuses_existing_files(tmp_path):
    session = ib.IterativeBacktestSession(Path("config.json"), None, False)
    session.session_dir = tmp_path
    args = (1, 1_700_000_000_000, {}, {}, {}, (), 0.0)
    folder = session._write_results(*args)
    original = (folder / "analysis.json").read_bytes()
    with pytest.raises(FileExistsError):
        session._write_results(*args)
    assert (folder / "analysis.json").read_bytes() == original


def test_dataset_reload_allocates_new_session_without_overwriting_old_runs(
    tmp_path, monkeypatch
):
    from copy import deepcopy
    from types import SimpleNamespace
    import numpy as np

    cfg = get_expanded_config_prototype()
    cfg["backtest"].update(
        base_dir=str(tmp_path),
        exchanges=["binance"],
        start_date="2026-01-01",
        end_date="2026-01-02",
    )
    dataset = SimpleNamespace(
        coins=["BTC"],
        hlcvs=np.ones((3, 1, 4)),
        btc_usd_prices=np.ones(3),
        timestamps=np.arange(3),
        mss={"BTC": {}},
    )

    async def load(self):
        return deepcopy(cfg)

    async def prepare(self, config):
        assert self.backtest_exchanges == config["backtest"]["exchanges"]
        assert self.combine_ohlcvs == (len(self.backtest_exchanges) > 1)
        return {"combined" if self.combine_ohlcvs else "binance": dataset}

    monkeypatch.setattr(ib.IterativeBacktestSession, "_load_config", load)
    monkeypatch.setattr(ib.IterativeBacktestSession, "_prepare_datasets", prepare)
    monkeypatch.setattr(
        ib, "evaluation_implementation_identity", lambda: {"test": True}
    )
    session = ib.IterativeBacktestSession(tmp_path / "config.json", None, False)
    asyncio.run(session.initialize())
    first_session = session.session_dir
    first = session._write_results(1, 1_700_000_000_000, {}, {}, cfg, (), 0.0)
    old_bytes = (first / "config_used.json").read_bytes()
    session.history.append(SimpleNamespace(index=1))
    cfg["backtest"].update(
        start_date="2026-01-02", end_date="2026-01-03", exchanges=["binance", "bybit"]
    )
    asyncio.run(session.reload_datasets(cfg))
    assert session.history == []
    assert session.session_dir != first_session
    second = session._write_results(1, 1_700_000_060_000, {}, {}, cfg, (), 0.0)
    assert first != second
    assert (first / "config_used.json").read_bytes() == old_bytes
    assert json.loads((second / "config_used.json").read_text()) == cfg
    assert (
        json.loads((first_session / "session.json").read_text())["setup_sha256"]
        != json.loads((session.session_dir / "session.json").read_text())[
            "setup_sha256"
        ]
    )


def test_parse_override_value_supports_common_scalar_types():
    assert ib.parse_override_value("true") is True
    assert ib.parse_override_value("false") is False
    assert ib.parse_override_value("null") is None
    assert ib.parse_override_value("7") == 7
    assert ib.parse_override_value("1.25") == pytest.approx(1.25)
    assert ib.parse_override_value('{"x": 1}') == {"x": 1}
    assert ib.parse_override_value("[1, 2]") == [1, 2]
    assert ib.parse_override_value("now") == "now"


def test_limit_history_uses_canonical_reducer_key(tmp_path):
    session = ib.IterativeBacktestSession(Path("config.json"), None, False)
    session.session_dir = tmp_path
    limit = ib.LimitInfo(
        metric="drawdown_max_fraction_strategy_equity",
        reducer="max",
        mode="greater_than",
        metric_key="drawdown_max_fraction_strategy_equity_max",
        value=0.4,
        bound=0.5,
    )
    run = ib.RunSummary(
        index=1,
        timestamp=1.0,
        score_vector=(0.1,),
        modifier=0.0,
        combined_analysis={},
        analyses_per_exchange={},
        scoring_metrics={},
        limit_metrics=[limit],
        results_path=tmp_path / "results",
        config_hash="hash",
    )

    session._append_history_log(run)

    payload = json.loads((tmp_path / "history.jsonl").read_text())
    assert payload["limits"][0]["reducer"] == "max"
    assert "stat" not in payload["limits"][0]


def test_apply_cli_overrides_updates_nested_config_paths():
    config = {
        "backtest": {"start_date": "2023-01-01", "end_date": "2024-01-01"},
        "bot": {
            "long": {"risk": {"n_positions": 1}, "strategy": {"ema_anchor": {"offset_base": 0.003}}},
            "short": {"risk": {"n_positions": 1}, "strategy": {"ema_anchor": {"offset_base": 0.003}}},
        },
    }

    overridden = ib.apply_cli_overrides(
        config,
        [
            "backtest.start_date=2022-01-01",
            "backtest.end_date=now",
            "bot.long.strategy.ema_anchor.offset_base=0.01",
            "bot.short.risk.n_positions=0",
        ],
    )

    assert overridden["backtest"]["start_date"] == "2022-01-01"
    assert overridden["backtest"]["end_date"] == "now"
    assert overridden["bot"]["long"]["strategy"]["ema_anchor"]["offset_base"] == pytest.approx(0.01)
    assert overridden["bot"]["short"]["risk"]["n_positions"] == 0
    assert config["backtest"]["start_date"] == "2023-01-01"


def test_apply_cli_overrides_uses_backtest_cli_type_parsing_for_known_fields():
    config = {
        "backtest": {"exchanges": ["binance"], "combine_ohlcvs": True},
        "live": {},
        "bot": {
            "long": {"universe": {"approved_coins": ["BTC"]}},
            "short": {"universe": {"approved_coins": []}},
        },
    }

    overridden = ib.apply_cli_overrides(
        config,
        [
            "backtest.exchanges=binance,bybit",
            "backtest.combine_ohlcvs=false",
        ],
    )

    assert overridden["backtest"]["exchanges"] == ["binance", "bybit"]
    assert overridden["backtest"]["combine_ohlcvs"] is False


def test_parse_cli_override_rejects_missing_equals():
    with pytest.raises(ValueError, match="expected dotted.path=value"):
        ib.parse_cli_override("backtest.start_date")


def test_async_main_rejects_quit_after_run_without_auto_run(monkeypatch):
    monkeypatch.setattr(
        ib.sys,
        "argv",
        ["iterative_backtester.py", "configs/examples/default_trailing_martingale_long.json", "--quit-after-run"],
    )

    with pytest.raises(SystemExit):
        asyncio.run(ib.async_main())


def test_async_main_passes_cli_overrides_to_session(monkeypatch):
    captured = {}

    class FakeSession:
        def __init__(self, config_path, log_level, auto_run, *, cli_overrides, quit_after_run):
            captured["config_path"] = config_path
            captured["log_level"] = log_level
            captured["auto_run"] = auto_run
            captured["cli_overrides"] = cli_overrides
            captured["quit_after_run"] = quit_after_run

        async def initialize(self):
            captured["initialized"] = True

        async def interactive_loop(self):
            captured["looped"] = True

    monkeypatch.setattr(ib, "IterativeBacktestSession", FakeSession)
    monkeypatch.setattr(
        ib.sys,
        "argv",
        [
            "iterative_backtester.py",
            "configs/examples/default_trailing_martingale_long.json",
            "--auto-run",
            "--quit-after-run",
            "--override",
            "backtest.start_date=2022-01-01",
            "--override",
            "backtest.end_date=now",
        ],
    )

    asyncio.run(ib.async_main())

    assert captured["config_path"] == Path("configs/examples/default_trailing_martingale_long.json")
    assert captured["auto_run"] is True
    assert captured["quit_after_run"] is True
    assert captured["cli_overrides"] == [
        "backtest.start_date=2022-01-01",
        "backtest.end_date=now",
    ]
    assert captured["initialized"] is True
    assert captured["looped"] is True


def test_dataset_signature_changes_for_dataset_affecting_config():
    base = {
        "backtest": {
            "start_date": "2023-01-01",
            "coins": {"combined": ["BTC"]},
            "cache_dir": {},
            "ohlcv_source_dir": "/tmp/source-a",
        },
        "bot": {
            "long": {
                "strategy": {
                    "ema_anchor": {
                        "ema_span_0_minutes": 48,
                        "ema_span_1_minutes": 60,
                        "offset_log_range_ema_span_1h_candles": 12,
                        "offset_base": 0.003,
                    }
                },
                "universe": {"minimum_coin_age_days": 365, "approved_coins": ["BTC"]},
            },
            "short": {
                "strategy": {
                    "ema_anchor": {
                        "ema_span_0_minutes": 48,
                        "ema_span_1_minutes": 60,
                        "offset_log_range_ema_span_1h_candles": 12,
                        "offset_base": 0.003,
                    }
                },
                "universe": {"minimum_coin_age_days": 365, "approved_coins": []},
            },
            "portfolio": {"strategy_kind": "ema_anchor", "warmup": {"activation_span_fraction": 1.0, "max_minutes": None}}, "global": {"universe": {}},
        },
        "live": {},
        "optimize": {"scoring": [{"metric": "cagr_fraction_strategy_equity", "goal": "max"}]},
    }
    base["bot"]["long"]["enabled"] = True
    base["bot"]["short"]["enabled"] = False

    same = {
        **base,
        "backtest": {
            **base["backtest"],
            "start_date": "2023-01-01",
            "coins": {"combined": ["ETH"]},
            "cache_dir": {"combined": "x"},
        },
    }
    warmup_changed = deepcopy(base)
    warmup_changed["bot"]["portfolio"]["warmup"]["max_minutes"] = 720
    bot_quote_changed = deepcopy(base)
    bot_quote_changed["bot"]["long"]["strategy"]["ema_anchor"]["offset_base"] = 0.01
    universe_changed = deepcopy(base)
    universe_changed["bot"]["long"]["universe"]["approved_coins"] = ["BTC", "SOL"]
    optimize_changed = {
        **base,
        "optimize": {"scoring": [{"metric": "sharpe_ratio_strategy_equity", "goal": "max"}]},
    }
    source_dir_changed = {
        **base,
        "backtest": {**base["backtest"], "ohlcv_source_dir": "/tmp/source-b"},
    }

    assert ib.make_dataset_signature(base) == ib.make_dataset_signature(same)
    assert ib.make_dataset_signature(base) != ib.make_dataset_signature(warmup_changed)
    assert ib.make_dataset_signature(base) == ib.make_dataset_signature(bot_quote_changed)
    assert ib.make_dataset_signature(base) != ib.make_dataset_signature(universe_changed)
    assert ib.make_dataset_signature(base) == ib.make_dataset_signature(optimize_changed)
    assert ib.make_dataset_signature(base) != ib.make_dataset_signature(source_dir_changed)


def test_run_signature_changes_for_optimize_changes():
    base = {
        "backtest": {
            "start_date": "2023-01-01",
            "coins": {"combined": ["BTC"]},
            "cache_dir": {},
        },
        "bot": {
            "long": {
                "strategy": {"ema_anchor": {"ema_span_0_minutes": 48}},
                "universe": {"minimum_coin_age_days": 365, "approved_coins": ["BTC"]},
            },
            "short": {"universe": {"minimum_coin_age_days": 365, "approved_coins": []}},
            "portfolio": {"strategy_kind": "ema_anchor", "warmup": {"activation_span_fraction": 0.0, "max_minutes": None}}, "global": {"universe": {}},
        },
        "live": {},
        "optimize": {"scoring": [{"metric": "cagr_fraction_strategy_equity", "goal": "max"}]},
    }
    optimize_changed = {
        **base,
        "optimize": {"scoring": [{"metric": "sharpe_ratio_strategy_equity", "goal": "max"}]},
    }

    assert ib.make_run_signature(base) != ib.make_run_signature(optimize_changed)


def test_session_initialize_infers_combined_mode_from_exchange_count(monkeypatch, tmp_path):
    config_path = tmp_path / "cfg.json"
    config_path.write_text("{}", encoding="utf-8")

    async def fake_load_config(self):
        from config_utils import get_template_config

        config = get_template_config()
        config["backtest"].update(
            exchanges=["binance", "bybit"],
            base_dir=str(tmp_path),
            start_date="2026-01-01",
            end_date="2026-01-02",
        )
        return config

    async def fake_prepare_datasets(self, config):
        assert config["backtest"]["exchanges"] == ["binance", "bybit"]
        return {}

    monkeypatch.setattr(ib.IterativeBacktestSession, "_load_config", fake_load_config)
    monkeypatch.setattr(ib.IterativeBacktestSession, "_prepare_datasets", fake_prepare_datasets)
    monkeypatch.setattr(ib, "make_backtest_signature", lambda config: "sig")
    monkeypatch.setattr(ib, "make_get_filepath", lambda path: path)
    monkeypatch.setattr(
        ib, "evaluation_implementation_identity", lambda: {"test": True}
    )

    session = ib.IterativeBacktestSession(config_path, None, False)
    asyncio.run(session.initialize())

    assert session.backtest_exchanges == ["binance", "bybit"]
    assert session.combine_ohlcvs is True


def test_load_config_rejects_scenario_limits_before_loading_markets(
    monkeypatch, tmp_path
):
    config_path = tmp_path / "cfg.json"
    config_path.write_text("{}", encoding="utf-8")
    config = {
        "backtest": {"exchanges": ["binance"]},
        "optimize": {
            "scoring": [{"metric": "cagr_fraction_strategy_equity", "goal": "max"}],
            "limits": [
                {
                    "metric": "drawdown_max_fraction_strategy_equity",
                    "penalize_if": "greater_than",
                    "scenario": "base",
                    "value": 0.5,
                }
            ],
        },
    }
    market_loads = []

    monkeypatch.setattr(ib, "load_prepared_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(ib, "parse_overrides", lambda loaded, **kwargs: loaded)

    async def fake_load_markets(exchange, **kwargs):
        market_loads.append(exchange)

    monkeypatch.setattr(ib, "load_markets", fake_load_markets)

    session = ib.IterativeBacktestSession(config_path, None, False)
    with pytest.raises(
        ValueError,
        match="iterative-backtester cannot resolve scenario label\\(s\\): base",
    ):
        asyncio.run(session._load_config())

    assert market_loads == []


@pytest.mark.parametrize(
    "scoring",
    [
        [{"metric": "cagr_fraction_strategy_equity", "goal": "max", "scenario": "base"}],
        [
            {"metric": "cagr_fraction_strategy_equity", "goal": "max", "reducer": "min"},
            {"metric": "cagr_fraction_strategy_equity", "goal": "max", "scenario": "base"},
        ],
    ],
    ids=["single", "repeated"],
)
def test_load_config_rejects_scenario_objectives_before_loading_markets(
    monkeypatch, tmp_path, scoring
):
    config_path = tmp_path / "cfg.json"
    config_path.write_text("{}", encoding="utf-8")
    config = {
        "backtest": {"exchanges": ["binance"]},
        "optimize": {"scoring": scoring, "limits": []},
    }
    market_loads = []

    monkeypatch.setattr(ib, "load_prepared_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(ib, "parse_overrides", lambda loaded, **kwargs: loaded)

    async def fake_load_markets(exchange, **kwargs):
        market_loads.append(exchange)

    monkeypatch.setattr(ib, "load_markets", fake_load_markets)

    session = ib.IterativeBacktestSession(config_path, None, False)
    with pytest.raises(ValueError, match="requires suite mode.*iterative-backtester"):
        asyncio.run(session._load_config())
    with pytest.raises(ValueError, match="requires suite mode"):
        ib.iterative_objective_specs(config)

    assert market_loads == []
