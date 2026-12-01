"""Frozen pre-v8.6 schema defaults as deltas from the next supported schema.

Sources are the verified v8 schema.py and optimize_bounds.py producers, using
the matching Rust strategies/spec.rs metadata. The explicit deltas preserve
omissions as well as numeric values. No current native metadata participates.

v8.0.0: a0897f83932db5e6888c1c96f8f1c668d452013f
v8.1.0: 7af64f3e930f4cf0cbb5fb88f31e9ce9594b0eb9
v8.2.0: 2dde1d3682b23c8bb08ddd18570e9f7da0e05502
v8.3.0: 018ecb9f2bfdaff6a2687783103751e60001a034
v8.4.0: 449eebdf6dcf8232be7d6cebc4c22463692c2856
v8.5.0: 7db2a41e1a9c274df21f28eb0026f7962c0d237d
"""

from copy import deepcopy


_V85_REMOVED = (
    'bot.long.hsl.scale_budget_with_excess_allowance',
    'bot.short.hsl.scale_budget_with_excess_allowance',
)

_V85_REPLACEMENTS = {
    'bot.long.hsl.no_restart_drawdown_threshold': 1,
    'bot.long.hsl.orange_tier_mode': 'tp_only_with_active_entry_cancellation',
    'bot.long.hsl.restart_after_red_policy': 'threshold',
    'bot.long.hsl.tier_ratios': {'orange': 0.75, 'yellow': 0.5},
    'bot.long.risk.we_excess_allowance_mode': 'bounded',
    'bot.short.hsl.no_restart_drawdown_threshold': 1,
    'bot.short.hsl.orange_tier_mode': 'tp_only_with_active_entry_cancellation',
    'bot.short.hsl.restart_after_red_policy': 'threshold',
    'bot.short.hsl.tier_ratios': {'orange': 0.75, 'yellow': 0.5},
    'bot.short.risk.we_excess_allowance_mode': 'bounded',
    'config_version': 'v8.5.0',
    'live.hsl_accept_incomplete_history': False,
    'live.hsl_engine': 'legacy',
    'live.hsl_position_during_cooldown_policy': 'panic',
    'live.hsl_unavailable_grace_seconds': 120.0,
    'live.risk_input_max_attempts': 10,
}


_V84_REMOVED = (
    'bot.long.entry_cooldown',
    'bot.long.forager.unilateralness_ema_span_1m',
    'bot.long.forager.score_weights.unilateralness',
    'bot.short.entry_cooldown',
    'bot.short.forager.unilateralness_ema_span_1m',
    'bot.short.forager.score_weights.unilateralness',
    'optimize.bounds.long.entry_cooldown',
    'optimize.bounds.short.entry_cooldown',
)

_V84_REPLACEMENTS = {
    'bot.long.risk.entry_cooldown_minutes': 24.1,
    'bot.short.risk.entry_cooldown_minutes': 0.0,
    'config_version': 'v8.4.0',
    'optimize.bounds.long.risk.entry_cooldown_minutes': [0, 60, 0.1],
    'optimize.bounds.short.risk.entry_cooldown_minutes': [0, 60, 0.1],
    'optimize.gpu.exact_workers': 0,
    'optimize.gpu.max_pending_exact': 0,
}


_V83_REMOVED = (
    'backtest.hsl_detailed_report',
    'backtest.limit_order_fill_buffer_pct',
    'backtest.offline',
    'bot.long.strategy.trailing_martingale.entry.ema_span_0',
    'bot.long.strategy.trailing_martingale.entry.ema_span_1',
    'bot.short.strategy.trailing_martingale.entry.ema_span_0',
    'bot.short.strategy.trailing_martingale.entry.ema_span_1',
    'live.hsl_engine',
    'live.hsl_unavailable_grace_seconds',
    'live.risk_input_max_attempts',
    'optimize.bounds.long.strategy.trailing_martingale.entry.ema_span_0',
    'optimize.bounds.long.strategy.trailing_martingale.entry.ema_span_1',
    'optimize.bounds.short.strategy.trailing_martingale.entry.ema_span_0',
    'optimize.bounds.short.strategy.trailing_martingale.entry.ema_span_1',
    'optimize.gpu.drift_objective_tolerance',
    'optimize.gpu.drift_rank_halt',
    'optimize.gpu.screening',
    'optimize.gpu.tuning_mode',
)

_V83_REPLACEMENTS = {
    'bot.long.strategy.trailing_martingale.ema_span_0': 790.0,
    'bot.long.strategy.trailing_martingale.ema_span_1': 1080.0,
    'bot.short.strategy.trailing_martingale.ema_span_0': 60.0,
    'bot.short.strategy.trailing_martingale.ema_span_1': 60.0,
    'config_version': 'v8.3.0',
    'optimize.bounds.long.strategy.trailing_martingale.ema_span_0': [100.0, 2880.0, 10.0],
    'optimize.bounds.long.strategy.trailing_martingale.ema_span_1': [100.0, 2880.0, 10.0],
    'optimize.bounds.short.strategy.trailing_martingale.ema_span_0': [100.0, 1440.0, 10.0],
    'optimize.bounds.short.strategy.trailing_martingale.ema_span_1': [100.0, 1440.0, 10.0],
    'optimize.gpu.successive_halving': {
        'enabled': False,
        'history_fractions': [0.25, 0.5, 1.0],
        'min_survivors': 64,
        'survival_fraction': 0.5,
    },
}


_V82_REMOVED = (
    'bot.long.unstuck.ema_span_0',
    'bot.long.unstuck.ema_span_1',
    'bot.short.unstuck.ema_span_0',
    'bot.short.unstuck.ema_span_1',
    'optimize.bounds.long.unstuck.ema_span_0',
    'optimize.bounds.long.unstuck.ema_span_1',
    'optimize.bounds.short.unstuck.ema_span_0',
    'optimize.bounds.short.unstuck.ema_span_1',
)

_V82_REPLACEMENTS = {
    'config_version': 'v8.2.0',
}


_V81_REMOVED = (
    'backtest.reducer',
    'optimize.gpu',
    'optimize.pymoo.shared.mutation_prob',
    'optimize.pymoo.shared.mutation_prob_per_variable',
)

_V81_REPLACEMENTS = {
    'backtest.aggregate': {'default': 'mean'},
    'config_version': 'v8.1.0',
    'optimize.limits': [{'enabled': True,
                         'metric': 'drawdown_worst_strategy_eq',
                         'penalize_if': 'greater_than',
                         'stat': 'mean',
                         'value': 0.8},
                        {'enabled': True,
                         'metric': 'backtest_completion_ratio',
                         'penalize_if': 'less_than',
                         'value': 0.99}],
    'optimize.pymoo.shared.mutation_prob_var': 'auto',
}


_V80_REMOVED = ('live.enable_forager_ws_candles',
 'live.exchange_symbol_unavailable_cooldown_hours',
 'live.forager_ws_candle_rest_audit_minutes',
 'live.order_replacement_churn_gate_activation_count',
 'live.order_replacement_churn_gate_market_dist_pct',
 'live.order_replacement_churn_gate_stability_minutes',
 'live.order_replacement_churn_gate_window_minutes',
 'live.startup_phase_budgets',
 'optimize.objective_scenario')

_V80_REPLACEMENTS = {'bot.long.forager.score_weights.ema_readiness': 0.18,
 'bot.long.forager.score_weights.volatility': 0.36,
 'bot.long.forager.score_weights.volume': 0.46,
 'bot.long.forager.volatility_ema_span_1m': 360.0,
 'bot.long.forager.volume_drop_pct': 0.06,
 'bot.long.forager.volume_ema_span_1m': 1400.0,
 'bot.long.risk.entry_cooldown_minutes': 7.4,
 'bot.long.risk.n_positions': 5.0,
 'bot.long.risk.total_exposure_enforcer_enabled': True,
 'bot.long.risk.we_excess_allowance_pct': 0.5,
 'bot.long.strategy.trailing_martingale.close.qty_pct': 0.55,
 'bot.long.strategy.trailing_martingale.close.retracement_base_pct': 0.0002,
 'bot.long.strategy.trailing_martingale.close.retracement_volatility_1h_weight': 17.79,
 'bot.long.strategy.trailing_martingale.close.retracement_volatility_1m_weight': 36.11,
 'bot.long.strategy.trailing_martingale.close.threshold_base_pct': -0.014,
 'bot.long.strategy.trailing_martingale.close.threshold_volatility_1h_weight': 0.37,
 'bot.long.strategy.trailing_martingale.close.threshold_volatility_1m_weight': 7.94,
 'bot.long.strategy.trailing_martingale.close.threshold_we_weight': -0.0282,
 'bot.long.strategy.trailing_martingale.ema_span_0': 120.0,
 'bot.long.strategy.trailing_martingale.ema_span_1': 120.0,
 'bot.long.strategy.trailing_martingale.entry.double_down_factor': 0.67,
 'bot.long.strategy.trailing_martingale.entry.initial_ema_dist': 0.019,
 'bot.long.strategy.trailing_martingale.entry.initial_qty_pct': 0.0727,
 'bot.long.strategy.trailing_martingale.entry.retracement_base_pct': 0.0011,
 'bot.long.strategy.trailing_martingale.entry.retracement_volatility_1h_weight': 22.09,
 'bot.long.strategy.trailing_martingale.entry.retracement_volatility_1m_weight': 23.1,
 'bot.long.strategy.trailing_martingale.entry.retracement_we_weight': 0.998,
 'bot.long.strategy.trailing_martingale.entry.threshold_base_pct': 0.0248,
 'bot.long.strategy.trailing_martingale.entry.threshold_volatility_1h_weight': 1.67,
 'bot.long.strategy.trailing_martingale.entry.threshold_volatility_1m_weight': 25.76,
 'bot.long.strategy.trailing_martingale.entry.threshold_we_weight': 4.066,
 'bot.long.strategy.trailing_martingale.volatility_ema_span_1h': 784.0,
 'bot.long.strategy.trailing_martingale.volatility_ema_span_1m': 1131.0,
 'bot.long.unstuck.close_pct': 0.105,
 'bot.long.unstuck.ema_dist': -0.0809,
 'bot.long.unstuck.loss_allowance_pct': 0.0071,
 'bot.long.unstuck.threshold': 0.425,
 'config_version': 'v8.0.0',
 'live.approved_coins.long': ['BTC',
                              'ETH',
                              'BNB',
                              'XRP',
                              'SOL',
                              'TRX',
                              'HYPE',
                              'DOGE',
                              'XLM',
                              'XMR',
                              'ADA',
                              'CC',
                              'ZEC',
                              'LINK',
                              'BCH',
                              'GRAM',
                              'HBAR',
                              'LTC',
                              'AVAX',
                              'SUI',
                              'CRO',
                              'NEAR',
                              'TAO',
                              'MNT',
                              'ASTER',
                              'WLD',
                              'DOT',
                              'ONDO',
                              'UNI',
                              'MORPHO',
                              'AAVE',
                              'ATOM',
                              'RENDER',
                              'KAS',
                              'ALGO',
                              'POL',
                              'ENA',
                              'FIL',
                              'APT',
                              'ARB',
                              'INJ'],
 'live.approved_coins.short': ['BTC',
                               'ETH',
                               'BNB',
                               'XRP',
                               'SOL',
                               'TRX',
                               'HYPE',
                               'DOGE',
                               'XLM',
                               'XMR',
                               'ADA',
                               'CC',
                               'ZEC',
                               'LINK',
                               'BCH',
                               'GRAM',
                               'HBAR',
                               'LTC',
                               'AVAX',
                               'SUI',
                               'CRO',
                               'NEAR',
                               'TAO',
                               'MNT',
                               'ASTER',
                               'WLD',
                               'DOT',
                               'ONDO',
                               'UNI',
                               'MORPHO',
                               'AAVE',
                               'ATOM',
                               'RENDER',
                               'KAS',
                               'ALGO',
                               'POL',
                               'ENA',
                               'FIL',
                               'APT',
                               'ARB',
                               'INJ'],
 'live.initial_entry_exec_max_market_dist_pct': 0.005,
 'optimize.bounds.long.forager.volatility_ema_span_1m': [10, 1440, 1],
 'optimize.bounds.long.hsl.cooldown_minutes_after_red': [2160, 4320, 10],
 'optimize.bounds.long.hsl.ema_span_minutes': [1, 720, 1],
 'optimize.bounds.long.hsl.red_threshold': [0.01, 0.15, 0.001],
 'optimize.bounds.long.risk.n_positions': [4, 12, 1],
 'optimize.bounds.long.risk.total_exposure_enforcer_threshold': [0.8, 1.01, 0.001],
 'optimize.bounds.long.risk.we_excess_allowance_pct': [0, 3, 0.01],
 'optimize.bounds.long.strategy.trailing_martingale.close.retracement_volatility_1h_weight': [0.01,
                                                                                              40.0,
                                                                                              0.01],
 'optimize.bounds.long.strategy.trailing_martingale.close.retracement_volatility_1m_weight': [0.01,
                                                                                              40.0,
                                                                                              0.01],
 'optimize.bounds.long.strategy.trailing_martingale.close.threshold_base_pct': [-0.02, 0.02, 0.0001],
 'optimize.bounds.long.strategy.trailing_martingale.close.threshold_volatility_1h_weight': [0.01,
                                                                                            40.0,
                                                                                            0.01],
 'optimize.bounds.long.strategy.trailing_martingale.close.threshold_volatility_1m_weight': [0.01,
                                                                                            40.0,
                                                                                            0.01],
 'optimize.bounds.long.strategy.trailing_martingale.close.threshold_we_weight': [-0.1, 0.1, 0.0001],
 'optimize.bounds.long.strategy.trailing_martingale.entry.double_down_factor': [0.2, 1.0, 0.01],
 'optimize.bounds.long.strategy.trailing_martingale.entry.initial_ema_dist': [-0.1, 0.02, 0.0001],
 'optimize.bounds.long.strategy.trailing_martingale.entry.retracement_volatility_1h_weight': [0.01,
                                                                                              40.0,
                                                                                              0.01],
 'optimize.bounds.long.strategy.trailing_martingale.entry.retracement_volatility_1m_weight': [0.01,
                                                                                              40.0,
                                                                                              0.01],
 'optimize.bounds.long.strategy.trailing_martingale.entry.threshold_volatility_1h_weight': [0.01,
                                                                                            40.0,
                                                                                            0.01],
 'optimize.bounds.long.strategy.trailing_martingale.entry.threshold_volatility_1m_weight': [0.01,
                                                                                            40.0,
                                                                                            0.01],
 'optimize.bounds.long.strategy.trailing_martingale.volatility_ema_span_1m': [5.0, 1440.0, 1.0],
 'optimize.bounds.short.risk.n_positions': [4, 12, 1],
 'optimize.bounds.short.risk.position_exposure_enforcer_threshold': [1, 1, 0.001],
 'optimize.bounds.short.risk.we_excess_allowance_pct': [0, 3, 0.01],
 'optimize.bounds.short.strategy.trailing_martingale.close.retracement_volatility_1h_weight': [0.01,
                                                                                               40.0,
                                                                                               0.01],
 'optimize.bounds.short.strategy.trailing_martingale.close.retracement_volatility_1m_weight': [0.01,
                                                                                               40.0,
                                                                                               0.01],
 'optimize.bounds.short.strategy.trailing_martingale.close.threshold_base_pct': [-0.02, 0.02, 0.0001],
 'optimize.bounds.short.strategy.trailing_martingale.close.threshold_volatility_1h_weight': [0.01,
                                                                                             40.0,
                                                                                             0.01],
 'optimize.bounds.short.strategy.trailing_martingale.close.threshold_volatility_1m_weight': [0.01,
                                                                                             40.0,
                                                                                             0.01],
 'optimize.bounds.short.strategy.trailing_martingale.ema_span_0': [100.0, 2880.0, 10.0],
 'optimize.bounds.short.strategy.trailing_martingale.ema_span_1': [100.0, 2880.0, 10.0],
 'optimize.bounds.short.strategy.trailing_martingale.entry.double_down_factor': [0.2, 1.0, 0.01],
 'optimize.bounds.short.strategy.trailing_martingale.entry.retracement_base_pct': [0.0001, 0.01, 0.0001],
 'optimize.bounds.short.strategy.trailing_martingale.entry.retracement_volatility_1h_weight': [0.01,
                                                                                               40.0,
                                                                                               0.01],
 'optimize.bounds.short.strategy.trailing_martingale.entry.retracement_volatility_1m_weight': [0.01,
                                                                                               40.0,
                                                                                               0.01],
 'optimize.bounds.short.strategy.trailing_martingale.entry.threshold_base_pct': [0.001, 0.035, 0.0001],
 'optimize.bounds.short.strategy.trailing_martingale.entry.threshold_volatility_1h_weight': [0.01,
                                                                                             40.0,
                                                                                             0.01],
 'optimize.bounds.short.strategy.trailing_martingale.entry.threshold_volatility_1m_weight': [0.01,
                                                                                             40.0,
                                                                                             0.01],
 'optimize.bounds.short.strategy.trailing_martingale.volatility_ema_span_1h': [168.0, 2016.0, 1.0],
 'optimize.bounds.short.strategy.trailing_martingale.volatility_ema_span_1m': [5.0, 1440.0, 1.0]}


_DELTA_CHAIN = (
    ("v8.5.0", _V85_REMOVED, _V85_REPLACEMENTS),
    ("v8.4.0", _V84_REMOVED, _V84_REPLACEMENTS),
    ("v8.3.0", _V83_REMOVED, _V83_REPLACEMENTS),
    ("v8.2.0", _V82_REMOVED, _V82_REPLACEMENTS),
    ("v8.1.0", _V81_REMOVED, _V81_REPLACEMENTS),
    ("v8.0.0", _V80_REMOVED, _V80_REPLACEMENTS),
)


def apply_tag_defaults(defaults, schema_version):
    """Project an independent v8.6 default tree to the requested pre-v8.6 schema."""
    known = {version for version, _, _ in _DELTA_CHAIN}
    if schema_version not in known:
        raise ValueError(f"unsupported pre-v8.6 schema version: {schema_version!r}")

    for version, removed, replacements in _DELTA_CHAIN:
        for path in removed:
            target, key = _owner(defaults, path)
            del target[key]
        for path, value in replacements.items():
            target, key = _owner(defaults, path)
            target[key] = deepcopy(value)
        if version == schema_version:
            break


def _owner(defaults, path):
    *parents, key = path.split(".")
    target = defaults
    for parent in parents:
        target = target[parent]
    return target, key
