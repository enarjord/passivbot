"""V9 forward HSL dispatch, candidate isolation and temporal replay structure."""

from config.universe import set_side_universe_sources
from copy import deepcopy
import numpy as np
import pytest
from config import prepare_config
from config.hsl import generated_template
from config.schema import get_expanded_config_prototype
from optimization.gpu.service import SharedAccountReplay
from tools.synthetic_backtest_data import synthetic_hlcvs as _synthetic_hlcvs

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (torch.backends.mps.is_available() or torch.cuda.is_available()),
    reason="GPU unavailable",
)


def make_proxy(
    mode,
    strategy="trailing_martingale",
    sides=("long", "short"),
    minutes=256,
    enabled=True,
    override=None,
    chunk=False,
    memory_span=1440.0,
    coin_count=2,
    prepared_data_cache=None,
    interrupt_check=None,
    factual_hsl=True,
    override_side="long",
    dispatch_budget=1000000,
    batch_size=3,
    tuning_mode="conservative",
):
    config = generated_template(get_expanded_config_prototype(), mode)
    config["optimize"]["bounds"] = {}
    config["optimize"]["gpu"]["tuning_mode"] = tuning_mode
    assert coin_count >= 1
    coins = (["AAA", "BBB"] + [f"COIN{i}" for i in range(2, coin_count)])[:coin_count]
    config['bot']["portfolio"]['strategy_kind'] = strategy
    set_side_universe_sources(config, 'approved_coins', {s: coins if s in sides else [] for s in ('long', 'short')})
    set_side_universe_sources(config, 'ignored_coins', {'long': [], 'short': []})
    config['bot']["portfolio"]['warmup']['max_minutes'] = 60
    config["backtest"].update(
        starting_balance=1000.0,
        btc_collateral_target_ratio=0.0,
        limit_order_fill_buffer_fraction=0.0,
    )
    for side in ("long", "short"):
        bot = config["bot"][side]
        bot["enabled"] = side in sides
        bot["risk"]["unstuck"]["enabled"] = False
        bot["universe"]["minimum_coin_age_days"] = 0.0
        # The short fixture exercises HSL without adaptive cooldown or RMS history.
        bot["entry_cooldown"].update(
            base_duration_minutes=24.1,
            min_duration_minutes=0.0,
            max_duration_minutes=None,
            weights_minutes={"adverse_directionality": 0.0, "exposure_ratio": 0.0},
        )
        bot["forager"]["score_weights"]["rms_directionality"] = 0.0
        config['bot'][side]['risk'].update({'max_positions': 1 if side in sides else 0, 'total_wallet_exposure_limit_ratio': 2 if side in sides else 0, 'position_exposure_enforcer': {**config['bot'][side]['risk']['position_exposure_enforcer'], 'enabled': False}})
        config["bot"][side]["risk"]["hsl"].update(
            enabled=enabled and mode != "portfolio",
            drawdown_threshold_fraction=0.02,
            drawdown_fraction_ema_span_minutes=2.5,
            memory_ema_span_minutes=memory_span,
            cooldown_after_red_minutes=5,
        )
    if mode == "portfolio":
        config["bot"]["portfolio"]["risk"]["hsl"].update(
            enabled=enabled,
            drawdown_threshold_fraction=0.02,
            drawdown_fraction_ema_span_minutes=2.5,
            memory_ema_span_minutes=memory_span,
            cooldown_after_red_minutes=5,
        )
    config["bot"]["portfolio"]["risk"]["loss_realization"]["memory_ema_span_minutes"] = memory_span
    if override:
        config["coin_overrides"] = {"AAA": {"bot": {override_side: {"risk": {"hsl": override}}}}}
    config = prepare_config(config, verbose=False, target="canonical", runtime=None)
    config["backtest"]["coins"] = {"binance": coins}
    candles, timestamps = _synthetic_hlcvs(minutes, len(coins), 43)
    markets = {
        c: dict(
            qty_step=0.001,
            price_step=0.01,
            min_qty=0.001,
            min_cost=1.0,
            c_mult=1.0,
            maker=0.0002,
            taker=1e-6,
            exchange="binance",
        )
        for c in coins
    }
    proxy = SharedAccountReplay(
        config=config,
        hlcvs=candles,
        mss=markets,
        btc=np.full(minutes, 50000.0),
        timestamps=timestamps,
        exchange="binance",
        batch_size=batch_size,
        tuning_mode=tuning_mode,
        needed_metrics={"cagr_fraction_strategy_equity"},
        prepared_data_cache=prepared_data_cache,
        interrupt_check=interrupt_check,
        factual_hsl=factual_hsl,
        max_dispatch_candidate_bars=(
            minutes * len(coins) * len(sides) if chunk else dispatch_budget
        ),
    )
    if chunk:
        runners = [proxy.fused_runner] if proxy.fused_runner else list(proxy.runners.values())
        for runner in runners:
            runner.max_dispatch_candidate_bars = 500
    return proxy


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("sides", [("long",), ("short",), ("long", "short")])
def test_multicoin_hsl_service_dispatch(strategy, mode, sides):
    proxy = make_proxy(mode, strategy, sides)
    rows = proxy.evaluate([{}])
    assert len(rows) == 1
    assert np.isfinite(rows[0]["cagr_fraction_strategy_equity"])
    runners = (
        [proxy.fused_runner] if proxy.fused_runner else list(proxy.runners.values())
    )
    assert all(r.hsl_capacity > 0 for r in runners)


def raw(proxy, candidates, **kwargs):
    if proxy.fused_runner:
        runner = proxy.fused_runner
        matrix = np.concatenate(
            [proxy._parameter_matrix(candidates, s) for s in ("long", "short")], axis=1
        )
    else:
        side = proxy.sides[0]
        runner = proxy.runners[side]
        matrix = proxy._parameter_matrix(candidates, side)
    return runner, {
        k: v.clone() if isinstance(v, torch.Tensor) else v
        for k, v in runner.run(matrix, **kwargs).items()
    }


def compare(a, b):
    assert set(a) == set(b)
    for key in a:
        if isinstance(a[key], torch.Tensor):
            np.testing.assert_allclose(
                a[key].cpu(),
                b[key].cpu(),
                rtol=3e-5,
                atol=2e-5,
                equal_nan=True,
                err_msg=key,
            )
        else:
            assert a[key] == b[key]


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("sides", [("long",), ("short",), ("long", "short")])
def test_disabled_multicoin_hsl_policy_does_not_change_strategy(strategy, mode, sides):
    proxy = make_proxy(mode, strategy, sides, enabled=False)
    runner, baseline = raw(proxy, [{}])
    _, changed = raw(
        proxy,
        [
            {
                "long_hsl_drawdown_threshold_fraction": 1e-6,
                "short_hsl_drawdown_threshold_fraction": 1e-6,
                "hsl_drawdown_threshold_fraction": 1e-6,
            }
        ],
    )
    assert runner.dispatch_hsl_disabled is (mode != "coin")
    compare(baseline, changed)
    assert float(baseline["fill_count"].sum()) > 0
    assert not (baseline["hsl_triggers_long"] + baseline["hsl_triggers_short"]).any()


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_multicoin_temporal_replay_and_scratch_batches(mode):
    candidates = [
        {f"long_hsl_drawdown_threshold_fraction": 1e-6, "hsl_drawdown_threshold_fraction": 1e-6},
        {"long_hsl_drawdown_threshold_fraction": 0.002, "hsl_drawdown_threshold_fraction": 0.002},
        {"long_hsl_drawdown_threshold_fraction": 0.006, "hsl_drawdown_threshold_fraction": 0.006},
    ]
    full = make_proxy(mode, sides=("long",))
    _, expected = raw(full, candidates)
    chunks = make_proxy(mode, sides=("long",), chunk=True)
    runner, actual = raw(chunks, candidates)
    compare(expected, actual)
    assert float(actual["fill_count"].sum()) > 0
    runner.hsl_scratch_budget_bytes = runner._history_batch_bytes(2)
    _, split = raw(chunks, candidates, profile=True)
    compare(actual, split)
    assert runner.last_profile["candidate_batch_count"] == 2
    _, repeated = raw(chunks, candidates)
    compare(split, repeated)


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_multicoin_candidates_do_not_share_history(strategy, mode):
    p = make_proxy(mode, strategy)
    candidates = [
        {},
        {
            "long_hsl_drawdown_threshold_fraction": 1e-6,
            "short_hsl_drawdown_threshold_fraction": 1e-6,
            "hsl_drawdown_threshold_fraction": 1e-6,
        },
    ]
    runner, first = raw(p, candidates)
    _, reordered = raw(p, candidates[::-1])
    compare(
        {k: v.flip(0) if isinstance(v, torch.Tensor) else v for k, v in first.items()},
        reordered,
    )
    runner.hsl_scratch_budget_bytes = runner._history_batch_bytes(1)
    _, split = raw(p, candidates)
    compare(first, split)


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_multicoin_hsl_threshold_controls_actual_panics(strategy, mode):
    p = make_proxy(mode, strategy)
    _, r = raw(
        p,
        [
            {
                "long_hsl_drawdown_threshold_fraction": 1e-6,
                "short_hsl_drawdown_threshold_fraction": 1e-6,
                "hsl_drawdown_threshold_fraction": 1e-6,
            },
            {},
        ],
    )
    triggers = r["hsl_triggers_long"] + r["hsl_triggers_short"]
    assert triggers[0] > 0
    assert triggers[1] == 0
    assert r["alive"].all()
    if mode == "portfolio":
        assert (r["hsl_triggers_short"] == 0).all()  # one portfolio owner


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
def test_multicoin_static_policy_does_not_replace_other_coin_base(strategy):
    p = make_proxy("coin", strategy, override={"enabled": False, "drawdown_threshold_fraction": 0.7})
    assert p.base_params["long"]["hsl_enabled"] == 1.0
    assert p.base_params["long"]["hsl_drawdown_threshold_fraction"] == pytest.approx(0.02)
    _, r = raw(p, [{"long_hsl_drawdown_threshold_fraction": 1e-6, "short_hsl_drawdown_threshold_fraction": 1e-6}])
    assert r["alive"].all()


@pytest.mark.parametrize(
    "strategy,chunk,sides",
    [
        ("ema_anchor", False, ("long",)),
        ("ema_anchor", False, ("long", "short")),
        ("trailing_martingale", False, ("long",)),
        ("trailing_martingale", False, ("long", "short")),
        ("trailing_martingale", True, ("long",)),
    ],
)
def test_scratch_profiles_count_each_candidate_once(strategy, chunk, sides):
    from optimization.gpu.service import _new_gpu_proxy_profile, _add_gpu_runner_profile

    p = make_proxy("coin", strategy, sides=sides, chunk=chunk)
    candidates = [{}, {}, {}]
    runner, _ = raw(p, candidates)
    runner.hsl_scratch_budget_bytes = runner._history_batch_bytes(2)
    ends = np.array([runner.n, runner.n // 2, runner.n // 4], dtype=np.int32)
    runner, _ = raw(p, candidates, end_steps=ends, profile=True)
    steps = int((np.clip(ends, 1, runner.n - 1) - 1).sum())
    assert runner.last_profile["kernel_candidate_steps"] == steps
    assert runner.last_profile["candidate_batch_sizes"] == [2, 1]
    if chunk:
        assert runner.last_profile["dispatch_count"] > 2
    profile = _new_gpu_proxy_profile(
        p, candidates, [runner], coin_count=2, side_count=len(sides)
    )
    _add_gpu_runner_profile(profile, runner, side_count=len(sides))
    assert profile["kernel_candidate_bars"] == steps * 2 * len(sides)
    assert profile["actual_dispatch_batch_sizes"] == [2, 1]


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Metal specialization"
)
@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("sides", [("long",), ("long", "short")])
def test_metal_hsl_capacity_matches_full_arrays(strategy, mode, sides):
    candidates = [
        {},
        {
            "long_hsl_drawdown_threshold_fraction": 1e-6,
            "short_hsl_drawdown_threshold_fraction": 1e-6,
            "hsl_drawdown_threshold_fraction": 1e-6,
        },
    ]
    small = make_proxy(mode, strategy, sides, coin_count=3)
    runner, actual = raw(small, candidates)
    assert runner.mps_coin_capacity == 4
    full = make_proxy(mode, strategy, sides, coin_count=3)
    full_runner = full.fused_runner if full.fused_runner else full.runners["long"]
    full_runner.mps_coin_capacity = 64
    _, expected = raw(full, candidates)
    compare(actual, expected)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Metal specialization"
)
def test_metal_capacity_replay_layout_matches_compiled_variant():
    small = make_proxy("coin", sides=("long",), coin_count=3, chunk=True)
    runner, actual = raw(small, [{}])
    full = make_proxy("coin", sides=("long",), coin_count=3, chunk=True)
    full_runner = full.runners["long"]
    full_runner.mps_coin_capacity = 64
    _, expected = raw(full, [{}])
    compare(actual, expected)
    assert 0 < runner._replay_state_bytes < full_runner._replay_state_bytes
