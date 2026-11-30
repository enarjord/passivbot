"""GPU replay layout, dispatch proofs, and bit-for-bit Metal regressions."""

from inspect import signature

import numpy as np
import pytest


@pytest.fixture(scope="module", autouse=True)
def verify_shader_source():
    from rust_utils import verify_loaded_runtime_extension

    verify_loaded_runtime_extension()


STRATEGIES = ["ema_anchor", "trailing_martingale"]
SIDES = [("long",), ("short",), ("long", "short")]


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("sides", SIDES)
@pytest.mark.parametrize("layout", ["disabled", "aggregate", "coin"])
@pytest.mark.parametrize("overrides_absent", [False, True])
@pytest.mark.parametrize("global_side_state", [False, True])
def test_state_layout_lowers_to_cuda(
    monkeypatch, strategy, sides, layout, overrides_absent, global_side_state,
):
    pytest.importorskip("torch")
    from optimization.gpu import mps_kernel
    from optimization.gpu.cuda_kernel import cuda_source

    def lower(source, *, cuda_coin_capacity):
        return cuda_source(source, coin_capacity=cuda_coin_capacity)

    monkeypatch.setattr(mps_kernel, "gpu_device", lambda _: "cuda")
    monkeypatch.setattr(mps_kernel, "compile_shader", lower)
    load = getattr(mps_kernel, f"_{strategy}_multicoin_shader_library").__wrapped__
    lowered = load(
        side=sides[0] if len(sides) == 1 else None,
        cuda_coin_capacity=40,
        temporal_chunking=True,
        hsl_factual_only=True,
        hsl_disabled=layout == "disabled",
        hsl_coin_scopes=layout == "coin",
        coin_overrides_absent=overrides_absent,
        cuda_global_replay_side_state=global_side_state,
    )
    assert "constexpr int MAX_COINS = 40;" in lowered
    assert "[[" not in lowered
    assert f"#define PASSIVBOT_COIN_OVERRIDES_ABSENT {int(overrides_absent)}" in lowered
    assert ("#define PASSIVBOT_HSL_DISABLED 1" in lowered) == (layout == "disabled")
    assert ("#define PASSIVBOT_HSL_COIN_SCOPES 0" in lowered) == (layout == "aggregate")


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_hsl_layout_proofs_cover_every_candidate_and_side(strategy):
    pytest.importorskip("torch")
    from optimization.gpu.mps_kernel import (
        MpsEmaAnchorMulticoinFusedRunner,
        MpsTrailingMartingaleMulticoinFusedRunner,
    )

    runner_cls = (MpsEmaAnchorMulticoinFusedRunner if strategy == "ema_anchor"
                  else MpsTrailingMartingaleMulticoinFusedRunner)
    runner = object.__new__(runner_cls)
    runner.coin_hsl_may_enable = False
    keys = runner.parameter_keys
    mode = keys.index("hsl_signal_mode")
    enabled = keys.index("hsl_enabled")
    matrix = np.zeros((2, len(keys) * 2), dtype=np.float32)
    assert runner._use_disabled_hsl_specialization(matrix)
    assert not runner._use_hsl_coin_scopes(matrix)

    matrix[1, len(keys) + enabled] = 1
    assert not runner._use_disabled_hsl_specialization(matrix)
    assert not runner._use_hsl_coin_scopes(matrix)

    matrix[1, len(keys) + enabled] = 0
    matrix[1, mode::len(keys)] = 2
    assert not runner._use_disabled_hsl_specialization(matrix)
    assert runner._use_hsl_coin_scopes(matrix)

    matrix[1, mode::len(keys)] = 1
    runner.coin_hsl_may_enable = True
    assert not runner._use_disabled_hsl_specialization(matrix)
    assert not runner._use_hsl_coin_scopes(matrix)


@pytest.fixture
def metal():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("actual Metal execution required")
    return torch


def assert_same_bits(expected, actual, torch):
    assert expected.keys() == actual.keys()
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            left = value.cpu().numpy()
            right = actual[key].cpu().numpy()
            assert left.dtype == right.dtype, key
            if left.dtype == np.float32:
                left, right = left.view(np.uint32), right.view(np.uint32)
            np.testing.assert_array_equal(left, right, err_msg=key)
        else:
            assert actual[key] == value, key


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("sides", SIDES)
@pytest.mark.parametrize(
    "mode,enabled,override",
    [
        ("portfolio", False, None),
        ("portfolio", True, None),
        ("position_side", True, None),
        ("coin", False, {"enabled": True}),
    ],
)
def test_metal_state_specializations_preserve_replay_bits(metal, strategy, sides, mode, enabled, override):
    from test_gpu_hsl_multicoin import make_proxy, raw

    # For fused replay place the only override on the short side.
    proxy = make_proxy(mode, strategy, sides, enabled=enabled, override=override,
                       override_side=sides[-1], coin_count=5, chunk=True)
    runner, specialized = raw(proxy, [{}])
    assert specialized["fill_count"].item() > 0
    assert runner._last_temporal_dispatch["dispatch_count"] > 1
    loader, args = runner._library_cache_call()
    selected = signature(loader).bind(*args).arguments
    assert selected["hsl_disabled"] is (mode == "portfolio" and not enabled)
    assert selected["hsl_coin_scopes"] is (mode == "coin")
    assert selected["coin_overrides_absent"] is (override is None)
    assert selected["side"] == (sides[0] if len(sides) == 1 else None)
    if override is not None:
        assert specialized[f"hsl_{sides[-1]}_enabled"].item() == 1.0

    # Evaluate each compile-time change against its general path in isolation.
    variants = [("mps_coin_capacity", 16)]
    if selected["hsl_disabled"]:
        variants.append(("hsl_disabled_specialization", False))
    elif not selected["hsl_coin_scopes"]:
        variants.append(("hsl_coin_scope_specialization", False))
    if selected["coin_overrides_absent"]:
        variants.append(("coin_overrides_absent", False))
    if selected["side"] is not None:
        variants.append(("side_specialization", False))
    for attr, general in variants:
        before = getattr(runner, attr)
        setattr(runner, attr, general)
        _, output = raw(proxy, [{}])
        assert_same_bits(specialized, output, metal)
        setattr(runner, attr, before)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_metal_37_coin_bucket_preserves_fused_replay_bits(metal, strategy):
    from test_gpu_hsl_multicoin import make_proxy, raw

    sides = ("long", "short")
    proxy = make_proxy("portfolio", strategy, sides, coin_count=37, chunk=True)
    runner, specialized = raw(proxy, [{}])
    specialized_bytes = runner._replay_state_bytes
    assert runner.mps_coin_capacity == 40
    assert specialized["fill_count"].item() > 0

    runner.mps_coin_capacity = 64
    _, full_capacity = raw(proxy, [{}])
    assert specialized_bytes < runner._replay_state_bytes
    assert_same_bits(specialized, full_capacity, metal)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("sides", SIDES)
@pytest.mark.parametrize("signal_mode", [0, 2])
def test_metal_delisting_preserves_replay_bits(metal, strategy, sides, signal_mode):
    from optimization.gpu import mps_kernel
    from test_gpu_mps import ProxyMarket, _multicoin_exposure_fixture

    last_valid = 6
    count = last_valid + 1442
    closes = np.full((count, 2), 100.0)
    highs = closes.copy()
    lows = closes.copy()
    highs[3, 0], lows[3, 0] = 101.0, 99.0
    runner, row, run, data = _multicoin_exposure_fixture(
        strategy, sides[0], count=count, closes=closes, highs=highs, lows=lows,
        last_valid_indices=(last_valid, count - 1), return_context=True,
        markets=[ProxyMarket(0.001, 0.01, 0.001, 0.0, 1.0, 0.0, 0.02)] * 2,
        collect_coin_fill_counts=True,
        core_metrics=("backtest_completion_fraction",),
    )
    if len(sides) == 2:
        runner_cls = (mps_kernel.MpsEmaAnchorMulticoinFusedRunner if strategy == "ema_anchor"
                      else mps_kernel.MpsTrailingMartingaleMulticoinFusedRunner)
        runner = runner_cls(
            run, data, loss_gate_enabled=False, loss_gate_max_drawdown_fraction=0.0,
            collect_coin_fill_counts=True, core_metric_mask=runner.core_metric_mask,
            side_activation={"long": True, "short": True},
            filter_by_min_effective_cost={"long": False, "short": False},
            forager_score_hysteresis={"long": 0.0, "short": 0.0},
        )
    row[runner.parameter_keys.index("hsl_signal_mode")] = signal_mode
    params = np.asarray([row * len(sides)], dtype=np.float64)
    specialized = {key: value.clone() if isinstance(value, metal.Tensor) else value
                   for key, value in runner.run(params).items()}
    assert runner.dispatch_hsl_disabled is (signal_mode == 0)
    assert runner.dispatch_hsl_coin_scopes is (signal_mode == 2)
    assert specialized["fill_count_entry"].item() > 0
    assert specialized["fill_count"].item() > specialized["fill_count_entry"].item()
    assert specialized["open_positions"].item() == 0.0
    assert specialized["hsl_panic_close_loss_sum"].item() == 0.0

    runner.hsl_disabled_specialization = False
    runner.hsl_coin_scope_specialization = False
    runner.side_specialization = False
    runner.coin_overrides_absent = False
    assert_same_bits(specialized, runner.run(params), metal)
