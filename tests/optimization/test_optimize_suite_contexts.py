from config.universe import require_side_universe_sources
from config.universe import set_side_universe_sources
import pickle
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import optimize_suite
from config.authored import validate_authored_config
from config.schema import get_template_config, get_expanded_config_prototype
from config.shared_bot import FLAT_BOT_KEY_TO_GROUP_PATH
from suite_runner import ExchangeDataset


class _NoSharedArrayManager:
    def create_from(self, _array):
        raise AssertionError("test dataset should use lazy master specs")


class _FakeAttachment:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


@pytest.mark.asyncio
async def test_prepare_suite_contexts_skips_missing_historical_coins(monkeypatch):
    """Scenario contexts tolerate missing coins and an unavailable current-run cache."""
    from config.load import prepare_config
    from config.schema import get_template_config
    from config.universe import universe_source_view

    _stub_market_identity_validation(monkeypatch)
    raw = get_template_config()
    raw["bot"]["long"]["enabled"] = True
    raw["bot"]["global"]["universe"].update(
        approved_coins=["AAA", "BBB", "CCC"], ignored_coins=[], minimum_coin_age_days=0.0,
    )
    raw["backtest"].update(
        start_date="2024-01-01", end_date="2024-01-02", exchanges=["binance"],
        suite_enabled=True, scenarios=[
            {"label": "base"},
            {"label": "subset", "coins": ["BBB", "AAA"]},
            {"label": "ignored", "ignored_coins": ["CCC", "BBB"]},
        ],
    )
    config = prepare_config(raw, verbose=False)

    async def fake_load_markets(*_args, **_kwargs):
        return {}

    async def fake_format_approved_ignored_coins(*_args, **_kwargs):
        return None

    async def fake_prepare_master_datasets(*_args, **_kwargs):
        dataset = _make_lazy_dataset(
            coins=("AAA", "CCC"), coin_exchange={"AAA": "binance", "CCC": "binance"},
            available_exchanges=["binance"],
        )
        dataset.cache_dir = None
        return {"combined": dataset}

    monkeypatch.setattr(optimize_suite, "load_markets", fake_load_markets)
    monkeypatch.setattr(optimize_suite, "format_approved_ignored_coins", fake_format_approved_ignored_coins)
    monkeypatch.setattr(optimize_suite, "prepare_master_datasets", fake_prepare_master_datasets)
    report = {"datasets": []}
    contexts, _ = await optimize_suite.prepare_suite_contexts(
        config, optimize_suite.extract_suite_config(config, suite_override=None),
        shared_array_manager=_NoSharedArrayManager(),
        preparation_report=report,
    )

    assert report["datasets"][0]["cache_dir"] is None
    assert report["datasets"][0]["manifest_present"] is False
    assert report["datasets"][0]["manifest_sha256"] is None
    assert [context.label for context in contexts] == ["base", "subset", "ignored"]
    for context in contexts:
        columns = ["AAA"] if context.label == "subset" else ["AAA", "CCC"]
        assert context.config["backtest"]["coins"]["combined"] == columns
        assert context.coin_slice_indices["combined"] == ([0] if context.label == "subset" else [0, 1])
        assert require_side_universe_sources(context.config, "approved_coins") == {
            side: columns if context.label == "base" else ["AAA"] for side in ("long", "short")}
    subset_source = universe_source_view(contexts[1].config)
    ignored_source = universe_source_view(contexts[2].config)
    for side in ("long", "short"):
        assert subset_source["bot"][side]["universe"]["approved_coins"] == ["BBB", "AAA"]
        assert ignored_source["bot"][side]["universe"]["ignored_coins"] == ["CCC", "BBB"]


def _stub_market_identity_validation(monkeypatch):
    async def fake_reject_cross_exchange_market_identifier_collisions(
        _identifiers, _exchanges, **_kwargs
    ):
        return None

    monkeypatch.setattr(
        optimize_suite,
        "reject_cross_exchange_market_identifier_collisions",
        fake_reject_cross_exchange_market_identifier_collisions,
    )


def _make_lazy_dataset(
    *,
    exchange="combined",
    coins=("HYPE",),
    coin_exchange=None,
    available_exchanges=None,
):
    timestamps = np.arange(1441, dtype=np.int64) * 60_000 + 1704067200000
    coins = list(coins)
    coin_exchange = coin_exchange or {coin: exchange for coin in coins}
    return ExchangeDataset(
        exchange=exchange,
        coins=coins,
        coin_index={coin: idx for idx, coin in enumerate(coins)},
        coin_exchange=coin_exchange,
        available_exchanges=available_exchanges or [exchange],
        hlcvs=np.ones((len(timestamps), len(coins), 4), dtype=np.float64),
        mss={
            **{
                coin: {
                    "exchange": coin_exchange.get(coin, exchange),
                    "first_valid_index": 0,
                    "last_valid_index": len(timestamps) - 1,
                }
                for coin in coins
            },
            "__meta__": {"data_interval_minutes": 1},
        },
        btc_usd_prices=np.ones(len(timestamps), dtype=np.float64),
        timestamps=timestamps,
        cache_dir="",
        hlcvs_spec=object(),
        btc_spec=object(),
    )


@pytest.mark.asyncio
async def test_lazy_suite_uses_scenario_start_with_master_override(monkeypatch):
    from backtest import build_backtest_payload, execute_backtest

    _stub_market_identity_validation(monkeypatch)
    config = get_expanded_config_prototype()
    config["bot"]["portfolio"]["warmup"].update(activation_span_fraction=0.0, max_minutes=10)
    config["bot"]["long"]["enabled"] = True
    config["backtest"].update(
        start_date="2024-01-01",
        end_date="2024-01-02",
        exchanges=["binance"],
        suite_enabled=True,
        scenarios=[{"label": "later", "start_date": "2024-01-01T03:00:00",
                    "end_date": "2024-01-02"}],
    )
    set_side_universe_sources(config, "approved_coins", {"long": ["HYPE"], "short": ["HYPE"]})
    set_side_universe_sources(config, "ignored_coins", {"long": [], "short": []})
    dataset = _make_lazy_dataset(
        coin_exchange={"HYPE": "binance"}, available_exchanges=["binance"]
    )
    dataset.mss["HYPE"].update(
        qty_step=0.001, price_step=0.01, min_qty=0.001, min_cost=1.0,
        c_mult=1.0, maker=0.0, taker=0.0,
    )
    master_start = int(dataset.timestamps[0])
    scenario_start = int(dataset.timestamps[180])
    scenario_end = int(dataset.timestamps[-1])
    dataset.mss["__meta__"]["effective_requested_start_ts"] = master_start
    # Keep a usable candle prefix before the requested start.
    monkeypatch.setattr("suite_runner.compute_backtest_warmup_minutes", lambda _: 10)

    async def offline(*_args, **_kwargs):
        return None

    async def prepared(*_args, **_kwargs):
        return {"combined": dataset}

    monkeypatch.setattr(optimize_suite, "load_markets", offline)
    monkeypatch.setattr(optimize_suite, "format_approved_ignored_coins", offline)
    monkeypatch.setattr(optimize_suite, "prepare_master_datasets", prepared)
    contexts, _ = await optimize_suite.prepare_suite_contexts(
        config, optimize_suite.extract_suite_config(config, None),
        shared_array_manager=_NoSharedArrayManager(),
    )
    context, = contexts
    start, end = context.time_slice["combined"]
    assert int(dataset.timestamps[start]) < scenario_start
    payload = build_backtest_payload(
        dataset.hlcvs[start:end], context.msss["combined"], context.config, "combined",
        dataset.btc_usd_prices[start:end], context.timestamps["combined"], metrics_only=True,
        metric_requests=["backtest_completion_fraction"],
    )
    assert payload.backtest_params["requested_start_timestamp_ms"] == scenario_start
    _, _, analysis = execute_backtest(payload, context.config)
    assert analysis["metric_metadata"]["start_timestamp_ms"] == scenario_start
    assert analysis["metric_metadata"]["actual_end_timestamp_ms"] == scenario_end
    assert analysis["backtest_completion_fraction"] == 1.0
    assert dataset.mss["__meta__"]["effective_requested_start_ts"] == master_start


@pytest.mark.asyncio
@pytest.mark.parametrize("rms_search", [False, True])
@pytest.mark.parametrize("interval", [1, 5])
async def test_prepare_suite_contexts_keeps_directional_scenarios_with_reachable_sides(
    monkeypatch, rms_search, interval,
):
    _stub_market_identity_validation(monkeypatch)
    config = get_expanded_config_prototype()
    config["bot"]["long"]["enabled"] = True
    config["backtest"]["candle_interval_minutes"] = interval
    config["backtest"]["start_date"] = "2024-01-01"
    config["backtest"]["end_date"] = "2024-01-02"
    config["backtest"]["exchanges"] = ["binance", "bybit"]
    config["backtest"]["suite_enabled"] = True
    config["backtest"]["scenarios"] = [
        {"label": "base"},
        {
            "label": "long_only",
            "overrides": {"bot.short.risk.total_wallet_exposure_limit_ratio": 0},
        },
        {
            "label": "short_only",
            "overrides": {"bot.long.risk.total_wallet_exposure_limit_ratio": 0},
        },
    ]
    set_side_universe_sources(config, 'approved_coins', {"long": ["HYPE"], "short": ["HYPE"]})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    # The data view covers both reachable sides; directional scenarios must
    # retain their distinct runtime gates instead of deduplicating against base.
    config["bot"]["short"]["enabled"] = True
    for side in ("long", "short"):
        # Isolate ranking as the only possible RMS consumer.
        config["bot"][side]["entry_cooldown"]["weights_minutes"]["adverse_directionality"] = 0.0
        bounds = config["optimize"]["bounds"][side]
        bounds["entry_cooldown"].setdefault("weights_minutes", {})["adverse_directionality"] = [0.0, 0.0]
        config["bot"][side]["forager"]["score_weights"]["rms_directionality"] = 0.0
        bounds["forager"]["score_weights"]["rms_directionality"] = [0.0, 0.0]
    if rms_search:
        config['bot']["portfolio"]['warmup']['max_minutes'] = 3
        forager = config["optimize"]["bounds"]["long"]["forager"]
        forager["rms_directionality_ema_span_minutes"] = [1.0, 60.0]
        forager["score_weights"]["rms_directionality"] = [0.0, 1.0]

    async def fake_load_markets(_exchange, verbose=False):
        return {}

    async def fake_format_approved_ignored_coins(
        _config, _exchanges, verbose=False, **_kwargs
    ):
        return None

    captured = {}

    async def fake_prepare_master_datasets(*_args, **kwargs):
        captured["allow_internal_nan_gaps"] = kwargs["allow_internal_nan_gaps"]
        datasets = {
            "combined": _make_lazy_dataset(
                coins=("HYPE",),
                coin_exchange={"HYPE": "binance"},
                available_exchanges=["binance", "bybit"],
            )
        }
        datasets["combined"].mss["HYPE"].update(
            qty_step=0.001, price_step=0.01, min_qty=0.001, min_cost=1.0,
            c_mult=1.0, maker=0.0, taker=0.0,
        )
        return datasets

    monkeypatch.setattr(optimize_suite, "load_markets", fake_load_markets)
    monkeypatch.setattr(
        optimize_suite,
        "format_approved_ignored_coins",
        fake_format_approved_ignored_coins,
    )
    monkeypatch.setattr(
        optimize_suite, "prepare_master_datasets", fake_prepare_master_datasets
    )

    suite_cfg = optimize_suite.extract_suite_config(config, suite_override=None)
    # One eligible coin cannot require ranking, even while RMS weights are searched.
    contexts, _reducer_cfg = await optimize_suite.prepare_suite_contexts(
        config,
        suite_cfg,
        shared_array_manager=_NoSharedArrayManager(),
        allow_internal_nan_gaps=True,
    )

    assert [ctx.label for ctx in contexts] == ["base", "long_only", "short_only"]
    assert captured["allow_internal_nan_gaps"] is True
    if rms_search:
        for mss in contexts[0].msss.values():
            assert mss["HYPE"]["warmup_minutes"] == 3
            assert mss["HYPE"]["trade_start_index"] == 3
            # Searching RMS scores cannot create competition for one eligible
            # coin, so requested history remains the non-RMS strategy warmup.
            assert mss["__meta__"]["warmup_minutes_requested"] == 3


def test_suite_evaluator_close_releases_context_and_master_attachments():
    from optimize import SuiteEvaluator

    context_hlcvs = _FakeAttachment()
    context_btc = _FakeAttachment()
    master_hlcvs = _FakeAttachment()
    master_btc = _FakeAttachment()

    evaluator = object.__new__(SuiteEvaluator)
    evaluator.contexts = [
        SimpleNamespace(
            attachments={
                "hlcvs": {"binance": context_hlcvs},
                "btc": {"binance": context_btc},
            }
        )
    ]
    evaluator._master_attachments = {
        "hlcvs": {"master-hlcvs": master_hlcvs},
        "btc": {"master-btc": master_btc},
    }
    evaluator._master_arrays = {
        "hlcvs": {"master-hlcvs": np.empty((1,))},
        "btc": {"master-btc": np.empty((1,))},
    }

    evaluator.close()
    evaluator.close()

    assert context_hlcvs.closed == 1
    assert context_btc.closed == 1
    assert master_hlcvs.closed == 1
    assert master_btc.closed == 1
    assert evaluator.contexts[0].attachments == {"hlcvs": {}, "btc": {}}
    assert evaluator._master_attachments == {"hlcvs": {}, "btc": {}}
    assert evaluator._master_arrays == {"hlcvs": {}, "btc": {}}


def test_suite_evaluator_pickle_strips_attached_and_cached_arrays():
    from optimize import SuiteEvaluator

    large = np.ones((1024, 1024), dtype=np.float64)
    context = optimize_suite.ScenarioEvalContext(
        label="base",
        config={},
        exchanges=["bybit"],
        hlcvs_specs={},
        btc_usd_specs={},
        msss={"bybit": {}},
        timestamps={"bybit": None},
        shared_hlcvs_np={"bybit": large},
        shared_btc_np={"bybit": large[:, 0]},
        attachments={"hlcvs": {"bybit": _FakeAttachment()}, "btc": {}},
        coin_indices={"bybit": [0]},
        overrides={},
    )
    evaluator = object.__new__(SuiteEvaluator)
    evaluator.base = None
    evaluator.contexts = [context]
    evaluator.reducer_cfg = {"default": "mean"}
    evaluator._master_attachments = {
        "hlcvs": {"master": _FakeAttachment()},
        "btc": {},
    }
    evaluator._master_arrays = {"hlcvs": {"master": large}, "btc": {}}

    payload = pickle.dumps(evaluator)
    restored = pickle.loads(payload)

    assert len(payload) < 100_000
    assert context.shared_hlcvs_np["bybit"] is large
    assert restored.contexts[0].shared_hlcvs_np == {}
    assert restored.contexts[0].shared_btc_np == {}
    assert restored.contexts[0].attachments == {"hlcvs": {}, "btc": {}}
    assert restored._master_arrays == {"hlcvs": {}, "btc": {}}
    assert restored._master_attachments == {"hlcvs": {}, "btc": {}}


@pytest.mark.asyncio
async def test_prepare_suite_contexts_master_universe_keeps_base_and_scenario_coins(
    monkeypatch,
):
    _stub_market_identity_validation(monkeypatch)
    config = get_expanded_config_prototype()
    config["bot"]["long"]["enabled"] = True
    config["backtest"]["start_date"] = "2024-01-01"
    config["backtest"]["end_date"] = "2024-01-02"
    config["backtest"]["exchanges"] = ["binance"]
    config["backtest"]["suite_enabled"] = True
    config["backtest"]["scenarios"] = [
        {"label": "explicit", "coins": ["DOGE"]},
        {"label": "default"},
    ]
    set_side_universe_sources(config, 'approved_coins', {"long": ["HYPE"], "short": ["HYPE"]})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    captured = {}
    format_scenario = optimize_suite.format_config

    def capture_public_scenario_format(scenario_config, **kwargs):
        # Dataset selection may carry these internal values, but public
        # formatting must receive only canonical authored configuration.
        assert "coins" not in scenario_config["backtest"]
        assert "cache_dir" not in scenario_config["backtest"]
        for side in ("long", "short"):
            assert not set(scenario_config["bot"][side]) & set(FLAT_BOT_KEY_TO_GROUP_PATH)
        validate_authored_config(scenario_config, get_template_config())
        captured.setdefault("formatted_approved", []).append(
            deepcopy(require_side_universe_sources(scenario_config, 'approved_coins'))
        )
        return format_scenario(scenario_config, **kwargs)

    async def fake_load_markets(_exchange, verbose=False):
        return {}

    async def fake_format_approved_ignored_coins(
        _config, _exchanges, verbose=False, **_kwargs
    ):
        return None

    async def fake_prepare_master_datasets(base_config, exchanges, *_args, **_kwargs):
        captured["approved"] = list(base_config['bot']["long"]['universe']['approved_coins'])
        captured["exchanges"] = list(exchanges)
        return {
            "combined": _make_lazy_dataset(
                coins=("DOGE", "HYPE"),
                coin_exchange={"DOGE": "binance", "HYPE": "binance"},
                available_exchanges=["binance"],
            )
        }

    monkeypatch.setattr(optimize_suite, "load_markets", fake_load_markets)
    monkeypatch.setattr(
        optimize_suite,
        "format_approved_ignored_coins",
        fake_format_approved_ignored_coins,
    )
    monkeypatch.setattr(
        optimize_suite, "prepare_master_datasets", fake_prepare_master_datasets
    )
    monkeypatch.setattr(optimize_suite, "format_config", capture_public_scenario_format)

    suite_cfg = optimize_suite.extract_suite_config(config, suite_override=None)
    contexts, _reducer_cfg = await optimize_suite.prepare_suite_contexts(
        config,
        suite_cfg,
        shared_array_manager=_NoSharedArrayManager(),
    )

    assert captured["approved"] == ["DOGE", "HYPE"]
    assert captured["exchanges"] == ["binance"]
    assert [ctx.label for ctx in contexts] == ["explicit", "default"]
    assert captured["formatted_approved"] == [
        {"long": ["DOGE"], "short": ["DOGE"]},
        {"long": ["HYPE"], "short": ["HYPE"]},
    ]
    assert [ctx.config["backtest"]["coins"] for ctx in contexts] == [
        {"combined": ["DOGE"]}, {"combined": ["HYPE"]},
    ]
    assert [ctx.candle_coins for ctx in contexts] == [
        {"combined": ("DOGE", "HYPE")}, {"combined": ("DOGE", "HYPE")},
    ]
    assert contexts[0].coin_slice_indices["combined"] == [0]
    assert contexts[1].coin_slice_indices["combined"] == [1]


@pytest.mark.asyncio
async def test_prepare_suite_contexts_expands_scenario_required_exchanges(monkeypatch):
    _stub_market_identity_validation(monkeypatch)
    config = get_expanded_config_prototype()
    config["bot"]["long"]["enabled"] = True
    config["backtest"]["start_date"] = "2024-01-01"
    config["backtest"]["end_date"] = "2024-01-02"
    config["backtest"]["exchanges"] = ["binance"]
    config["backtest"]["suite_enabled"] = True
    config["backtest"]["scenarios"] = [
        {"label": "bybit_only", "exchanges": ["bybit"], "coins": ["HYPE"]},
    ]
    set_side_universe_sources(config, 'approved_coins', {"long": ["HYPE"], "short": ["HYPE"]})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    loaded_exchanges = []
    captured = {}

    async def fake_load_markets(exchange, verbose=False):
        loaded_exchanges.append(exchange)
        return {}

    async def fake_format_approved_ignored_coins(
        _config, exchanges, verbose=False, **_kwargs
    ):
        captured["formatted_exchanges"] = list(exchanges)
        return None

    async def fake_prepare_master_datasets(_base_config, exchanges, *_args, **kwargs):
        captured["dataset_exchanges"] = list(exchanges)
        captured["needed"] = sorted(kwargs["needed_individual_exchanges"])
        return {"bybit": _make_lazy_dataset(exchange="bybit", coins=("HYPE",))}

    monkeypatch.setattr(optimize_suite, "load_markets", fake_load_markets)
    monkeypatch.setattr(
        optimize_suite,
        "format_approved_ignored_coins",
        fake_format_approved_ignored_coins,
    )
    monkeypatch.setattr(
        optimize_suite, "prepare_master_datasets", fake_prepare_master_datasets
    )

    suite_cfg = optimize_suite.extract_suite_config(config, suite_override=None)
    contexts, _reducer_cfg = await optimize_suite.prepare_suite_contexts(
        config,
        suite_cfg,
        shared_array_manager=_NoSharedArrayManager(),
    )

    assert loaded_exchanges == ["binance", "bybit"]
    assert captured["formatted_exchanges"] == ["binance", "bybit"]
    assert captured["dataset_exchanges"] == ["binance", "bybit"]
    assert captured["needed"] == ["bybit"]
    assert contexts[0].exchanges == ["bybit"]


@pytest.mark.asyncio
async def test_prepare_suite_contexts_keeps_combined_pool_with_scenario_only_exchange(
    monkeypatch,
):
    _stub_market_identity_validation(monkeypatch)
    config = get_expanded_config_prototype()
    config["bot"]["long"]["enabled"] = True
    config["backtest"].update(
        start_date="2024-01-01",
        end_date="2024-01-02",
        exchanges=["binance", "bybit"],
        suite_enabled=True,
        scenarios=[
            {"label": "base_pool", "coins": ["ETH"]},
            {
                "label": "bitget_only",
                "coins": ["BTC"],
                "exchanges": ["bitget"],
                "coin_sources": {"BTC": "bitget"},
            },
        ],
    )
    set_side_universe_sources(
        config, "approved_coins", {"long": ["ETH"], "short": ["ETH"]}
    )
    set_side_universe_sources(config, "ignored_coins", {"long": [], "short": []})
    combined = _make_lazy_dataset(
        coins=("ETH",),
        coin_exchange={"ETH": "binance"},
        available_exchanges=["binance", "bybit"],
    )
    bitget = _make_lazy_dataset(exchange="bitget", coins=("BTC",))
    captured = {}

    async def noop(*_args, **_kwargs):
        return None

    async def prepare(_base_config, exchanges, **kwargs):
        captured["exchanges"] = exchanges
        captured["needed"] = kwargs["needed_individual_exchanges"]
        captured["prepared_universes"] = kwargs["prepared_universes"]
        return {"combined": combined, "bitget": bitget}

    monkeypatch.setattr(optimize_suite, "load_markets", noop)
    monkeypatch.setattr(optimize_suite, "format_approved_ignored_coins", noop)
    monkeypatch.setattr(optimize_suite, "prepare_master_datasets", prepare)

    contexts, _ = await optimize_suite.prepare_suite_contexts(
        config,
        optimize_suite.extract_suite_config(config, suite_override=None),
        shared_array_manager=_NoSharedArrayManager(),
    )

    assert captured["exchanges"] == ["binance", "bitget", "bybit"]
    assert captured["needed"] == {"bitget"}
    assert [context.label for context in contexts] == ["base_pool", "bitget_only"]
    assert [context.exchanges for context in contexts] == [["combined"], ["bitget"]]
    assert contexts[0].config["backtest"]["coins"] == {"combined": ["ETH"]}
    assert contexts[0].msss["combined"]["ETH"]["exchange"] == "binance"
    assert contexts[0].master_hlcvs_specs == {"combined": combined.hlcvs_spec}
    assert contexts[1].config["backtest"]["coins"] == {"bitget": ["BTC"]}
    assert contexts[1].config["backtest"]["coin_sources"] == {"BTC": "bitget"}
    assert contexts[1].master_hlcvs_specs == {"bitget": bitget.hlcvs_spec}
    assert [context.candle_coins for context in contexts] == [
        {"combined": ("ETH",)}, {"bitget": ("BTC",)},
    ]
    for context, coin in zip(contexts, ("ETH", "BTC")):
        assert require_side_universe_sources(context.config, "approved_coins") == {
            side: [coin] for side in ("long", "short")
        }
        prepared = captured["prepared_universes"][context.label]
        assert {
            entry.side: entry.members
            for entry in prepared.membership if entry.field == "approved_coins"
        } == {side: (coin,) for side in ("long", "short")}
    assert require_side_universe_sources(config, "approved_coins") == {
        side: ["ETH"] for side in ("long", "short")
    }


@pytest.mark.asyncio
async def test_prepare_suite_contexts_keeps_explicit_exchange_out_of_combined_dataset(
    monkeypatch,
):
    _stub_market_identity_validation(monkeypatch)
    config = get_expanded_config_prototype()
    config["bot"]["long"]["enabled"] = True
    config["backtest"]["start_date"] = "2024-01-01"
    config["backtest"]["end_date"] = "2024-01-02"
    config["backtest"]["exchanges"] = ["binance", "bybit"]
    config["backtest"]["suite_enabled"] = True
    config["backtest"]["scenarios"] = [
        {"label": "bybit_only", "exchanges": ["bybit"], "coins": ["HYPE"]},
    ]
    set_side_universe_sources(config, 'approved_coins', {"long": ["HYPE"], "short": ["HYPE"]})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})

    async def fake_load_markets(_exchange, verbose=False):
        return {}

    async def fake_format_approved_ignored_coins(
        _config, _exchanges, verbose=False, **_kwargs
    ):
        return None

    async def fake_prepare_master_datasets(*_args, **_kwargs):
        return {
            "combined": _make_lazy_dataset(
                coins=("HYPE",),
                coin_exchange={"HYPE": "binance"},
                available_exchanges=["binance", "bybit"],
            ),
            "bybit": _make_lazy_dataset(
                exchange="bybit",
                coins=("HYPE",),
                coin_exchange={"HYPE": "bybit"},
                available_exchanges=["bybit"],
            ),
        }

    monkeypatch.setattr(optimize_suite, "load_markets", fake_load_markets)
    monkeypatch.setattr(
        optimize_suite,
        "format_approved_ignored_coins",
        fake_format_approved_ignored_coins,
    )
    monkeypatch.setattr(
        optimize_suite, "prepare_master_datasets", fake_prepare_master_datasets
    )

    suite_cfg = optimize_suite.extract_suite_config(config, suite_override=None)
    contexts, _reducer_cfg = await optimize_suite.prepare_suite_contexts(
        config,
        suite_cfg,
        shared_array_manager=_NoSharedArrayManager(),
    )

    assert contexts[0].exchanges == ["bybit"]
    assert contexts[0].msss["bybit"]["HYPE"]["exchange"] == "bybit"


@pytest.mark.asyncio
async def test_prepare_suite_contexts_keeps_individual_exchange_with_other_market_settings(
    monkeypatch,
):
    _stub_market_identity_validation(monkeypatch)
    config = get_expanded_config_prototype()
    config["bot"]["long"]["enabled"] = True
    config["backtest"].update(
        start_date="2024-01-01",
        end_date="2024-01-02",
        exchanges=["binance"],
        market_settings_sources={"BTC": "bybit"},
        suite_enabled=True,
        scenarios=[{"label": "binance_only", "exchanges": ["binance"]}],
    )
    set_side_universe_sources(
        config, "approved_coins", {"long": ["BTC"], "short": ["BTC"]}
    )
    set_side_universe_sources(config, "ignored_coins", {"long": [], "short": []})
    dataset = _make_lazy_dataset(
        exchange="binance",
        coins=("BTC",),
        coin_exchange={"BTC": "bybit"},
        available_exchanges=["bybit"],
    )

    async def noop(*_args, **_kwargs):
        return None

    async def prepare(*_args, **_kwargs):
        return {"binance": dataset}

    monkeypatch.setattr(optimize_suite, "load_markets", noop)
    monkeypatch.setattr(optimize_suite, "format_approved_ignored_coins", noop)
    monkeypatch.setattr(optimize_suite, "prepare_master_datasets", prepare)

    contexts, _ = await optimize_suite.prepare_suite_contexts(
        config,
        optimize_suite.extract_suite_config(config, suite_override=None),
        shared_array_manager=_NoSharedArrayManager(),
    )

    assert len(contexts) == 1
    assert contexts[0].exchanges == ["binance"]
    assert contexts[0].config["backtest"]["coins"] == {"binance": ["BTC"]}
    assert contexts[0].msss["binance"]["BTC"]["exchange"] == "bybit"
    assert contexts[0].master_hlcvs_specs == {"binance": dataset.hlcvs_spec}
    assert contexts[0].candle_coins == {"binance": ("BTC",)}
    assert require_side_universe_sources(contexts[0].config, "approved_coins") == {
        side: ["BTC"] for side in ("long", "short")
    }


@pytest.mark.asyncio
async def test_prepare_suite_contexts_rejects_unavailable_scenario_exchange(
    monkeypatch,
):
    _stub_market_identity_validation(monkeypatch)
    config = get_expanded_config_prototype()
    config["bot"]["long"]["enabled"] = True
    config["backtest"]["start_date"] = "2024-01-01"
    config["backtest"]["end_date"] = "2024-01-02"
    config["backtest"]["exchanges"] = ["binance"]
    config["backtest"]["suite_enabled"] = True
    config["backtest"]["scenarios"] = [
        {"label": "bybit_only", "exchanges": ["bybit"], "coins": ["HYPE"]},
    ]
    set_side_universe_sources(config, 'approved_coins', {"long": ["HYPE"], "short": ["HYPE"]})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})

    async def fake_load_markets(_exchange, verbose=False):
        return {}

    async def fake_format_approved_ignored_coins(
        _config, _exchanges, verbose=False, **_kwargs
    ):
        return None

    async def fake_prepare_master_datasets(*_args, **_kwargs):
        return {"binance": _make_lazy_dataset(exchange="binance", coins=("HYPE",))}

    monkeypatch.setattr(optimize_suite, "load_markets", fake_load_markets)
    monkeypatch.setattr(
        optimize_suite,
        "format_approved_ignored_coins",
        fake_format_approved_ignored_coins,
    )
    monkeypatch.setattr(
        optimize_suite, "prepare_master_datasets", fake_prepare_master_datasets
    )

    suite_cfg = optimize_suite.extract_suite_config(config, suite_override=None)
    with pytest.raises(ValueError, match="requests unavailable exchange"):
        await optimize_suite.prepare_suite_contexts(
            config,
            suite_cfg,
            shared_array_manager=_NoSharedArrayManager(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("canonical", [False, True])
async def test_prepare_suite_contexts_rejects_scenario_with_no_usable_coins(
    monkeypatch, canonical,
):
    config = get_expanded_config_prototype()
    config["bot"]["long"]["enabled"] = True
    config["backtest"]["start_date"] = "2024-01-01"
    config["backtest"]["end_date"] = "2024-01-02"
    config["backtest"]["exchanges"] = ["binance"]
    config["backtest"]["suite_enabled"] = True
    config["backtest"]["scenarios"] = [{"label": "missing_coin", "coins": ["MISSING"]}]
    set_side_universe_sources(config, 'approved_coins', {"long": ["HYPE"], "short": ["HYPE"]})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})

    async def fake_load_markets(_exchange, verbose=False):
        return {}

    async def fake_format_approved_ignored_coins(
        _config, _exchanges, verbose=False, **_kwargs
    ):
        return None

    async def fake_prepare_master_datasets(*_args, **_kwargs):
        return {
            "combined": _make_lazy_dataset(
                coins=("HYPE",), available_exchanges=["binance"]
            )
        }

    monkeypatch.setattr(optimize_suite, "load_markets", fake_load_markets)
    monkeypatch.setattr(
        optimize_suite,
        "format_approved_ignored_coins",
        fake_format_approved_ignored_coins,
    )
    monkeypatch.setattr(
        optimize_suite, "prepare_master_datasets", fake_prepare_master_datasets
    )

    if canonical:
        from config.load import prepare_config
        config = prepare_config(config, verbose=False)
    suite_cfg = optimize_suite.extract_suite_config(config, suite_override=None)
    with pytest.raises(ValueError, match="missing_coin could not be prepared"):
        await optimize_suite.prepare_suite_contexts(
            config,
            suite_cfg,
            shared_array_manager=_NoSharedArrayManager(),
        )


@pytest.mark.asyncio
async def test_prepare_suite_contexts_rejects_asymmetric_side_coin_lists(monkeypatch):
    config = get_expanded_config_prototype()
    config["bot"]["long"]["enabled"] = True
    config["backtest"]["start_date"] = "2024-01-01"
    config["backtest"]["end_date"] = "2024-01-02"
    config["backtest"]["exchanges"] = ["binance"]
    config["backtest"]["suite_enabled"] = True
    config["backtest"]["scenarios"] = [{"label": "base"}]
    set_side_universe_sources(config, 'approved_coins', {"long": ["BTC"], "short": ["ETH"]})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})

    async def fake_load_markets(_exchange, verbose=False):
        return {}

    async def fake_format_approved_ignored_coins(
        _config, _exchanges, verbose=False, **_kwargs
    ):
        return None

    monkeypatch.setattr(optimize_suite, "load_markets", fake_load_markets)
    monkeypatch.setattr(
        optimize_suite,
        "format_approved_ignored_coins",
        fake_format_approved_ignored_coins,
    )

    suite_cfg = optimize_suite.extract_suite_config(config, suite_override=None)
    with pytest.raises(ValueError, match=r"asymmetric bot\.<side>\.universe\.approved_coins"):
        await optimize_suite.prepare_suite_contexts(
            config,
            suite_cfg,
            shared_array_manager=_NoSharedArrayManager(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["pymoo", "gpu"])
async def test_scenario_file_override_is_frozen_in_candidates_and_resume_contract(
    tmp_path, monkeypatch, backend
):
    import json
    from copy import deepcopy
    from optimize import (
        SuiteEvaluator,
        _materialize_suite_run_contract,
        _materialize_resolved_suite_dates,
        _resume_config_mismatches,
        build_backtest_payload,
        execute_backtest,
    )
    from optimization.evaluation_contract import CONTRACT_KEY, build_evaluation_contract

    _stub_market_identity_validation(monkeypatch)
    config = get_expanded_config_prototype()
    config["bot"]["portfolio"]["warmup"].update(activation_span_fraction=1.0, max_minutes=3)
    config["bot"]["long"]["enabled"] = True
    config["optimize"]["backend"] = backend
    config["backtest"].update(
        start_date="2024-01-01",
        end_date="2024-01-02",
        exchanges=["binance"],
        suite_enabled=True,
    )
    set_side_universe_sources(config, 'approved_coins', {"long": ["HYPE"], "short": ["HYPE"]})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    path = tmp_path / "scenario-coin.json"
    config["backtest"]["scenarios"] = [
        {
            "label": "file-policy",
            "overrides": {
                "coin_overrides": {"HYPE": {"override_config_path": str(path)}}
            },
        }
    ]
    dataset = _make_lazy_dataset(
        coin_exchange={"HYPE": "binance"}, available_exchanges=["binance"]
    )
    dataset.mss["HYPE"].update(
        qty_step=0.001,
        price_step=0.01,
        min_qty=0.001,
        min_cost=1.0,
        c_mult=1.0,
        maker=0.0,
        taker=0.0,
    )

    async def noop(*args, **kwargs):
        return None

    async def datasets(*args, **kwargs):
        return {"combined": dataset}

    monkeypatch.setattr(optimize_suite, "load_markets", noop)
    monkeypatch.setattr(optimize_suite, "format_approved_ignored_coins", noop)
    monkeypatch.setattr(optimize_suite, "prepare_master_datasets", datasets)

    async def prepare(value):
        path.write_text(
            json.dumps({"bot": {"long": {"entry_cooldown": {"base_duration_minutes": value}}}})
        )
        run = deepcopy(config)
        suite = optimize_suite.extract_suite_config(run, suite_override=None)
        _materialize_suite_run_contract(run, suite)
        contexts, _ = await optimize_suite.prepare_suite_contexts(
            run, suite, shared_array_manager=_NoSharedArrayManager()
        )
        _materialize_resolved_suite_dates(run, contexts)
        return run, contexts[0]

    previous, old_ctx = await prepare(37.0)
    old = {**deepcopy(previous), CONTRACT_KEY: build_evaluation_contract(previous)}
    path = tmp_path / "relocated-scenario-coin.json"
    config["backtest"]["scenarios"][0]["overrides"]["coin_overrides"]["HYPE"][
        "override_config_path"
    ] = str(path)
    unchanged, _ = await prepare(37.0)
    assert _resume_config_mismatches(old, unchanged) == []
    current, _ = await prepare(71.0)
    assert any(
        "backtest.scenarios" in x for x in _resume_config_mismatches(old, current)
    )
    assert "override_config_path" not in json.dumps(old["backtest"]["scenarios"])
    # A prepared run uses its frozen policy even after the source file changes/disappears.
    path.unlink()
    evaluator = object.__new__(SuiteEvaluator)
    evaluator.base = SimpleNamespace(scoring_specs=[], limit_checks=[])
    evaluator.objective_bases = []
    candidate = evaluator.build_scenario_candidate_config(previous, old_ctx)
    assert (
        candidate["coin_overrides"]["HYPE"]["bot"]["long"]["entry_cooldown"][
            "base_duration_minutes"
        ]
        == 37.0
    )
    exchange = old_ctx.exchanges[0]
    payload = build_backtest_payload(
        dataset.hlcvs,
        old_ctx.msss[exchange],
        candidate,
        exchange,
        dataset.btc_usd_prices,
        dataset.timestamps,
        metrics_only=True,
    )
    assert payload.bot_params_list[0]["long"]["risk_entry_cooldown_minutes"] == 37.0
    execute_backtest(payload, candidate)


@pytest.mark.asyncio
async def test_suite_only_normalizes_new_scenario_coin_maps(monkeypatch):
    import utils
    from config.load import prepare_config
    from config.overrides import parse_overrides

    _stub_market_identity_validation(monkeypatch)
    raw = get_template_config()
    raw["bot"]["long"]["enabled"] = True
    raw["bot"]["global"]["universe"].update(approved_coins=["HYPE"], ignored_coins=[])
    patch = {"bot": {"long": {"entry_cooldown": {"base_duration_minutes": 37.0}}}}
    raw["coin_overrides"] = {"kPEPE": patch}
    raw["backtest"].update(
        start_date="2024-01-01", end_date="2024-01-02", exchanges=["binance"],
        suite_enabled=True, scenarios=[
            {"label": "inherited"},
            {"label": "dotted", "overrides": {
                "coin_overrides.kPEPE.bot.long.entry_cooldown.base_duration_minutes": 41.0,
            }},
            {"label": "replacement", "overrides": {"coin_overrides": {"1000PEPE": patch}}},
        ],
    )
    monkeypatch.setattr(utils, "_load_symbol_to_coin_map", lambda: {"kPEPE": "kPEPE"})
    config = parse_overrides(prepare_config(raw, verbose=False), verbose=False)
    monkeypatch.setattr(utils, "_load_symbol_to_coin_map", lambda: {})

    async def noop(*args, **kwargs):
        return None

    async def datasets(*args, **kwargs):
        return {"combined": _make_lazy_dataset(
            coin_exchange={"HYPE": "binance"}, available_exchanges=["binance"],
        )}

    monkeypatch.setattr(optimize_suite, "load_markets", noop)
    monkeypatch.setattr(optimize_suite, "format_approved_ignored_coins", noop)
    monkeypatch.setattr(optimize_suite, "prepare_master_datasets", datasets)
    suite = optimize_suite.extract_suite_config(config, suite_override=None)
    contexts, _ = await optimize_suite.prepare_suite_contexts(
        config, suite, shared_array_manager=_NoSharedArrayManager(),
    )
    assert [list(ctx.config["coin_overrides"]) for ctx in contexts] == [
        ["kPEPE"], ["kPEPE"], ["PEPE"],
    ]
    assert contexts[1].overrides["coin_overrides"]["kPEPE"]["bot"]["long"][
        "entry_cooldown"
    ]["base_duration_minutes"] == 41.0
    assert contexts[2].overrides["coin_overrides"] == {"PEPE": patch}

    suite["scenarios"][2]["overrides"]["coin_overrides"]["PEPE"] = patch
    with pytest.raises(ValueError, match="both normalize to"):
        await optimize_suite.prepare_suite_contexts(
            config, suite, shared_array_manager=_NoSharedArrayManager(),
        )
