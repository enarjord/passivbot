"""Frozen released-v8 authoring defaults for explicit migration only.

Source: public master 772abadc10a5bbf258a84aa8209a9084699fa1bd,
``src/config/schema.py``, ``optimize_bounds.py``, ``gpu.py``, and native
``strategies/spec.rs``. These values must not follow the current v9 template or
loaded Rust metadata: omitted released settings belong to the released schema.
"""

from copy import deepcopy

RELEASED_V8_SCHEMA_VERSION = "v8.6.0"
RELEASED_V8_SOURCE_COMMIT = "772abadc10a5bbf258a84aa8209a9084699fa1bd"
PRE_V86_SCHEMA_VERSIONS = ("v8.0.0", "v8.1.0", "v8.2.0", "v8.3.0", "v8.4.0", "v8.5.0")
RELEASED_V8_SCHEMA_VERSIONS = (*PRE_V86_SCHEMA_VERSIONS, RELEASED_V8_SCHEMA_VERSION)

_RELEASED_V8_DEFAULTS = {'config_version': 'v8.6.0',
 'backtest': {'reducer': {'default': 'mean'},
              'balance_sample_divider': 60,
              'base_dir': 'backtests',
              'btc_collateral_cap': 0.0,
              'btc_collateral_ltv_cap': None,
              'candle_interval_minutes': 1,
              'coin_sources': {},
              'compress_cache': True,
              'dynamic_wel_by_tradability': True,
              'end_date': 'now',
              'exchanges': ['binance', 'bybit'],
              'filter_by_min_effective_cost': False,
              'gap_tolerance_ohlcvs_minutes': 120,
              'hsl_detailed_report': False,
              'hlcvs_data_dir': None,
              'hlcvs_data_override_mode': 'intersection',
              'liquidation_threshold': 0.05,
              'maker_fee_override': 0.0004,
              'market_order_slippage_pct': 0.0005,
              'limit_order_fill_buffer_pct': 0.0,
              'market_settings': {'overrides': {}, 'overrides_by_exchange': {}},
              'market_settings_sources': {},
              'offline': False,
              'ohlcv_source_dir': None,
              'scenarios': [{'label': 'base'},
                            {'label': 'subset_1_top',
                             'coins': ['BTC',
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
                                       'LINK']},
                            {'label': 'subset_2_mid1',
                             'coins': ['BCH',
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
                                       'DOT']},
                            {'label': 'subset_3_bottom',
                             'coins': ['ONDO',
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
                                       'INJ']},
                            {'label': 'subset_4_mix',
                             'coins': ['BTC',
                                       'XRP',
                                       'HYPE',
                                       'XMR',
                                       'ZEC',
                                       'GRAM',
                                       'AVAX',
                                       'NEAR',
                                       'ASTER',
                                       'ONDO',
                                       'AAVE',
                                       'KAS',
                                       'ENA',
                                       'ARB']},
                            {'label': 'subset_5_mix',
                             'coins': ['ETH',
                                       'SOL',
                                       'DOGE',
                                       'ADA',
                                       'LINK',
                                       'HBAR',
                                       'SUI',
                                       'TAO',
                                       'WLD',
                                       'UNI',
                                       'ATOM',
                                       'ALGO',
                                       'FIL',
                                       'INJ']},
                            {'label': 'subset_6_mix',
                             'coins': ['BNB',
                                       'TRX',
                                       'XLM',
                                       'CC',
                                       'BCH',
                                       'LTC',
                                       'CRO',
                                       'MNT',
                                       'DOT',
                                       'MORPHO',
                                       'RENDER',
                                       'POL',
                                       'APT']}],
              'start_date': '2021-04-20',
              'starting_balance': 100000,
              'suite_enabled': False,
              'taker_fee_override': 0.00055,
              'visible_metrics': ['adg_strategy_eq',
                                  'adg_strategy_eq_w',
                                  'mdg_strategy_eq',
                                  'strategy_eq_recovery_days_max',
                                  'position_held_days_max',
                                  'drawdown_worst_strategy_eq',
                                  'volume_pct_per_day_avg',
                                  'sortino_ratio_strategy_eq',
                                  'sharpe_ratio_strategy_eq',
                                  'loss_profit_ratio',
                                  'strategy_eq_underwater_pct_mean',
                                  'hard_stop_restarts_per_year',
                                  'hard_stop_panic_close_loss_drawdown_pct_mean'],
              'volume_normalization': True},
 'bot': {'long': {'forager': {'score_weights': {'unilateralness': 0.0,
                                                'ema_readiness': 0.21,
                                                'volatility': 0.61,
                                                'volume': 0.18},
                              'unilateralness_ema_span_1m': 60.0,
                              'volatility_ema_span_1m': 2274.0,
                              'volume_drop_pct': 0.04,
                              'volume_ema_span_1m': 310.0},
                  'hsl': {'cooldown_minutes_after_red': 2160.0,
                          'ema_span_minutes': 720.0,
                          'enabled': False,
                          'scale_budget_with_excess_allowance': False,
                          'panic_close_order_type': 'limit',
                          'red_threshold': 0.15,
                          'restart_after_red_policy': 'always'},
                  'entry_cooldown': {'base_duration_minutes': 24.1,
                                     'min_duration_minutes': 0.0,
                                     'max_duration_minutes': None,
                                     'weights_minutes': {'exposure_ratio': 0.0,
                                                         'adverse_directionality': 0.0}},
                  'risk': {'n_positions': 7.0,
                           'position_exposure_enforcer_enabled': False,
                           'position_exposure_enforcer_threshold': 1.0,
                           'total_exposure_enforcer_enabled': False,
                           'total_exposure_enforcer_policy': 'reduce_overweight',
                           'total_exposure_enforcer_threshold': 1.0,
                           'total_exposure_entry_gate_enabled': True,
                           'total_wallet_exposure_limit': 1.5,
                           'we_excess_allowance_pct': 0.37},
                  'unstuck': {'close_pct': 0.041,
                              'ema_dist': -0.0269,
                              'ema_gating_enabled': True,
                              'ema_span_0': 790.0,
                              'ema_span_1': 1080.0,
                              'enabled': True,
                              'loss_allowance_pct': 0.0052,
                              'threshold': 0.466},
                  'strategy': {'trailing_martingale': {'entry': {'ema_span_0': 790.0,
                                                                 'ema_span_1': 1080.0,
                                                                 'double_down_factor': 0.94,
                                                                 'initial_qty_pct': 0.0081,
                                                                 'initial_ema_dist': 0.0028,
                                                                 'threshold_base_pct': 0.019,
                                                                 'threshold_we_weight': 1.007,
                                                                 'threshold_volatility_1h_weight': 4.58,
                                                                 'threshold_volatility_1m_weight': 17.68,
                                                                 'retracement_base_pct': 0.0008,
                                                                 'retracement_we_weight': 0.334,
                                                                 'retracement_volatility_1h_weight': 15.5,
                                                                 'retracement_volatility_1m_weight': 50.42,
                                                                 'ema_gate_mode': 'all'},
                                                       'volatility_ema_span_1h': 683.0,
                                                       'volatility_ema_span_1m': 604.0,
                                                       'close': {'qty_pct': 0.84,
                                                                 'threshold_base_pct': -0.0027,
                                                                 'threshold_we_weight': -0.0001,
                                                                 'threshold_volatility_1h_weight': 0.48,
                                                                 'threshold_volatility_1m_weight': 3.22,
                                                                 'retracement_base_pct': 0.0005,
                                                                 'retracement_volatility_1h_weight': 22.95,
                                                                 'retracement_volatility_1m_weight': 52.34}},
                               'ema_anchor': {'base_qty_pct': 0.01,
                                              'ema_span_0': 200.0,
                                              'ema_span_1': 800.0,
                                              'entry_double_down_factor': 0.0,
                                              'offset': 0.002,
                                              'offset_volatility_ema_span_1m': 60.0,
                                              'offset_volatility_1m_weight': 0.0,
                                              'offset_volatility_ema_span_1h': 24.0,
                                              'offset_volatility_1h_weight': 0.0,
                                              'offset_psize_weight': 0.1},
                               'trailing_grid_v7': {'ema_span_0': 385.0,
                                                    'ema_span_1': 620.0,
                                                    'entry': {'grid_double_down_factor': 1.39,
                                                              'grid_spacing_pct': 0.02312,
                                                              'grid_spacing_we_weight': 0.6766,
                                                              'grid_spacing_volatility_weight': 17.8,
                                                              'initial_ema_dist': 0.0078,
                                                              'initial_qty_pct': 0.0122,
                                                              'trailing_double_down_factor': 1.0,
                                                              'trailing_grid_ratio': -0.32,
                                                              'trailing_retracement_pct': 0.01498,
                                                              'trailing_retracement_we_weight': 4.958,
                                                              'trailing_retracement_volatility_weight': 37.9,
                                                              'trailing_threshold_pct': 0.00215,
                                                              'trailing_threshold_we_weight': 4.243,
                                                              'trailing_threshold_volatility_weight': 15.2,
                                                              'volatility_ema_span_hours': 1909.0},
                                                    'close': {'grid_markup_start': 0.01041,
                                                              'grid_markup_end': 0.00241,
                                                              'grid_qty_pct': 0.88,
                                                              'trailing_grid_ratio': -0.07,
                                                              'trailing_qty_pct': 0.89,
                                                              'trailing_retracement_pct': 0.00413,
                                                              'trailing_threshold_pct': 0.0125}}}},
         'short': {'forager': {'score_weights': {'unilateralness': 0.0,
                                                 'ema_readiness': 0.0,
                                                 'volatility': 0.0,
                                                 'volume': 0.0},
                               'unilateralness_ema_span_1m': 60.0,
                               'volatility_ema_span_1m': 10.0,
                               'volume_drop_pct': 0.02,
                               'volume_ema_span_1m': 60.0},
                   'hsl': {'cooldown_minutes_after_red': 1.0,
                           'ema_span_minutes': 1.0,
                           'enabled': False,
                           'scale_budget_with_excess_allowance': False,
                           'panic_close_order_type': 'limit',
                           'red_threshold': 0.01,
                           'restart_after_red_policy': 'always'},
                   'entry_cooldown': {'base_duration_minutes': 0.0,
                                      'min_duration_minutes': 0.0,
                                      'max_duration_minutes': None,
                                      'weights_minutes': {'exposure_ratio': 0.0,
                                                          'adverse_directionality': 0.0}},
                   'risk': {'n_positions': 1.0,
                            'position_exposure_enforcer_enabled': True,
                            'position_exposure_enforcer_threshold': 0.8,
                            'total_exposure_enforcer_enabled': True,
                            'total_exposure_enforcer_policy': 'reduce_overweight',
                            'total_exposure_enforcer_threshold': 0.8,
                            'total_exposure_entry_gate_enabled': True,
                            'total_wallet_exposure_limit': 0.0,
                            'we_excess_allowance_pct': 0.0},
                   'unstuck': {'close_pct': 0.01,
                               'ema_dist': -0.2,
                               'ema_gating_enabled': True,
                               'ema_span_0': 60.0,
                               'ema_span_1': 60.0,
                               'enabled': True,
                               'loss_allowance_pct': 0.005,
                               'threshold': 0.3},
                   'strategy': {'trailing_martingale': {'entry': {'ema_span_0': 60.0,
                                                                  'ema_span_1': 60.0,
                                                                  'double_down_factor': 0.2,
                                                                  'initial_qty_pct': 0.005,
                                                                  'initial_ema_dist': -0.1,
                                                                  'threshold_base_pct': 0.001,
                                                                  'threshold_we_weight': 0.0,
                                                                  'threshold_volatility_1h_weight': 0.01,
                                                                  'threshold_volatility_1m_weight': 0.01,
                                                                  'retracement_base_pct': -0.01,
                                                                  'retracement_we_weight': 0.0,
                                                                  'retracement_volatility_1h_weight': 0.01,
                                                                  'retracement_volatility_1m_weight': 0.01,
                                                                  'ema_gate_mode': 'all'},
                                                        'volatility_ema_span_1h': 672.0,
                                                        'volatility_ema_span_1m': 5.0,
                                                        'close': {'qty_pct': 0.05,
                                                                  'threshold_base_pct': -0.02,
                                                                  'threshold_we_weight': -0.1,
                                                                  'threshold_volatility_1h_weight': 0.01,
                                                                  'threshold_volatility_1m_weight': 0.01,
                                                                  'retracement_base_pct': 0.0,
                                                                  'retracement_volatility_1h_weight': 0.01,
                                                                  'retracement_volatility_1m_weight': 0.01}},
                                'ema_anchor': {'base_qty_pct': 0.01,
                                               'ema_span_0': 200.0,
                                               'ema_span_1': 800.0,
                                               'entry_double_down_factor': 0.0,
                                               'offset': 0.002,
                                               'offset_volatility_ema_span_1m': 60.0,
                                               'offset_volatility_1m_weight': 0.0,
                                               'offset_volatility_ema_span_1h': 24.0,
                                               'offset_volatility_1h_weight': 0.0,
                                               'offset_psize_weight': 0.1},
                                'trailing_grid_v7': {'ema_span_0': 300.0,
                                                     'ema_span_1': 700.0,
                                                     'entry': {'grid_double_down_factor': 1.0,
                                                               'grid_spacing_pct': 0.02,
                                                               'grid_spacing_we_weight': 1.0,
                                                               'grid_spacing_volatility_weight': 10.0,
                                                               'initial_ema_dist': 0.01,
                                                               'initial_qty_pct': 0.01,
                                                               'trailing_double_down_factor': 1.0,
                                                               'trailing_grid_ratio': -0.7,
                                                               'trailing_retracement_pct': 0.01,
                                                               'trailing_retracement_we_weight': 1.0,
                                                               'trailing_retracement_volatility_weight': 10.0,
                                                               'trailing_threshold_pct': 0.002,
                                                               'trailing_threshold_we_weight': 1.0,
                                                               'trailing_threshold_volatility_weight': 10.0,
                                                               'volatility_ema_span_hours': 1000.0},
                                                     'close': {'grid_markup_start': 0.00402,
                                                               'grid_markup_end': 0.00223,
                                                               'grid_qty_pct': 0.5,
                                                               'trailing_grid_ratio': -0.03,
                                                               'trailing_qty_pct': 0.5,
                                                               'trailing_retracement_pct': 0.005,
                                                               'trailing_threshold_pct': 0.005}}}}},
 'coin_overrides': {},
 'live': {'approved_coins': {'long': ['BTC',
                                      'ETH',
                                      'BNB',
                                      'XRP',
                                      'SOL',
                                      'TRX',
                                      'HYPE',
                                      'DOGE',
                                      'ZEC',
                                      'XLM',
                                      'ADA',
                                      'LINK',
                                      'XMR',
                                      'CC',
                                      'BCH',
                                      'TON',
                                      'GRAM',
                                      'LTC',
                                      'HBAR',
                                      'SUI',
                                      'AVAX',
                                      'NEAR',
                                      'UNI',
                                      'TAO',
                                      'ASTER',
                                      'ONDO',
                                      'AAVE',
                                      'DOT',
                                      'WLD',
                                      'MNT',
                                      'MORPHO',
                                      'POL',
                                      'ATOM',
                                      'RENDER',
                                      'KAS',
                                      'ENA',
                                      'ALGO',
                                      'FIL',
                                      'ARB',
                                      'APT',
                                      'INJ'],
                             'short': ['BTC',
                                       'ETH',
                                       'BNB',
                                       'XRP',
                                       'SOL',
                                       'TRX',
                                       'HYPE',
                                       'DOGE',
                                       'ZEC',
                                       'XLM',
                                       'ADA',
                                       'LINK',
                                       'XMR',
                                       'CC',
                                       'BCH',
                                       'TON',
                                       'GRAM',
                                       'LTC',
                                       'HBAR',
                                       'SUI',
                                       'AVAX',
                                       'NEAR',
                                       'UNI',
                                       'TAO',
                                       'ASTER',
                                       'ONDO',
                                       'AAVE',
                                       'DOT',
                                       'WLD',
                                       'MNT',
                                       'MORPHO',
                                       'POL',
                                       'ATOM',
                                       'RENDER',
                                       'KAS',
                                       'ENA',
                                       'ALGO',
                                       'FIL',
                                       'ARB',
                                       'APT',
                                       'INJ']},
          'auto_gs': True,
          'balance_hysteresis_snap_pct': 0.01,
          'balance_override': None,
          'candle_lock_timeout_seconds': 10,
          'custom_endpoints_path': None,
          'defer_broad_candle_warmup': True,
          'enable_archive_candle_fetch': False,
          'enable_forager_ws_candles': True,
          'execution_delay_seconds': 2,
          'exchange_symbol_unavailable_cooldown_hours': 6.0,
          'fee_conversion_max_age_ms': 86400000,
          'fee_pct_fallback': 0.0002,
          'fee_pct_sanity_abs_max': 0.001,
          'fills_confirmation_overlap_minutes': 60,
          'fills_recent_overlap_minutes': 10,
          'filter_by_min_effective_cost': True,
          'forager_score_hysteresis_pct': 0.02,
          'forager_ws_candle_rest_audit_minutes': 30,
          'force_cold_startup': False,
          'forced_mode_long': '',
          'forced_mode_short': '',
          'hedge_mode': False,
          'hsl_signal_mode': 'coin',
          'ignored_coins': {'long': [], 'short': []},
          'inactive_coin_candle_ttl_minutes': 10,
          'leverage': 10,
          'limit_order_create_max_market_dist_pct': 0.8,
          'margin_mode_preference': 'cross',
          'market_order_near_touch_threshold': 0.001,
          'market_orders_allowed': False,
          'market_snapshot_ticker_strategy': 'auto',
          'max_active_candle_tail_gap_minutes': 10,
          'max_concurrent_api_requests': None,
          'max_disk_candles_per_symbol_per_tf': 2000000,
          'max_forager_candle_refresh_seconds': 45,
          'max_forager_candle_staleness_minutes': None,
          'max_memory_candles_per_symbol': 200000,
          'max_n_cancellations_per_batch': 5,
          'max_n_creations_per_batch': 3,
          'max_n_restarts_per_day': 10,
          'max_ohlcv_fetches_per_minute': 30,
          'max_realized_loss_pct': 1,
          'max_warmup_minutes': 0,
          'minimum_coin_age_days': 60,
          'order_match_tolerance_pct': 0.0002,
          'order_replacement_churn_gate_activation_count': 10,
          'order_replacement_churn_gate_market_dist_pct': 0.005,
          'order_replacement_churn_gate_stability_minutes': 2.0,
          'order_replacement_churn_gate_window_minutes': 10.0,
          'pnls_max_lookback_days': 30.0,
          'recv_window_ms': 5000,
          'startup_phase_budgets': {},
          'strategy_kind': 'trailing_martingale',
          'time_in_force': 'good_till_cancelled',
          'user': 'bybit_01',
          'warmup_concurrency': 0,
          'warmup_jitter_seconds': 30,
          'warmup_ratio': 0.3},
 'logging': {'backup_count': 5,
             'dir': 'logs',
             'level': 1,
             'live_event_debug_profiles': [],
             'max_bytes_mb': 10.0,
             'memory_snapshot_interval_minutes': 30,
             'persist_to_file': True,
             'rotation': True,
             'volume_refresh_info_threshold_seconds': 30},
 'monitor': {'checkpoint_interval_minutes': 10.0,
             'compress_rotated_segments': True,
             'emit_completed_candles': True,
             'enabled': True,
             'event_rotation_mb': 128.0,
             'event_rotation_minutes': 60.0,
             'include_raw_fill_payloads': False,
             'max_total_bytes': 1073741824,
             'price_tick_min_interval_ms': 500,
             'retain_candles': True,
             'retain_days': 7.0,
             'retain_fills': True,
             'retain_price_ticks': True,
             'root_dir': 'monitor',
             'snapshot_interval_seconds': 1.0},
 'optimize': {'bounds': {'long': {'forager': {'score_weights_ema_readiness': [0, 1, 0.01],
                                              'score_weights_volatility': [0, 1, 0.01],
                                              'score_weights_volume': [0, 1, 0.01],
                                              'volatility_ema_span_1m': [10, 2880, 1],
                                              'volume_drop_pct': [0.02, 1, 0.01],
                                              'volume_ema_span_1m': [180, 2880, 1]},
                                  'hsl': {'cooldown_minutes_after_red': [2160, 2160, 10],
                                          'ema_span_minutes': [720, 720, 1],
                                          'red_threshold': [0.15, 0.15, 0.001]},
                                  'entry_cooldown': {'base_duration_minutes': [0, 60, 0.1]},
                                  'risk': {'n_positions': [7, 7, 1],
                                           'position_exposure_enforcer_threshold': [1, 1, 0.001],
                                           'total_exposure_enforcer_threshold': [1, 1, 0.001],
                                           'total_wallet_exposure_limit': [1.5, 1.5, 0.01],
                                           'we_excess_allowance_pct': [0, 0.4, 0.01]},
                                  'unstuck': {'close_pct': [0.01, 0.12, 0.001],
                                              'ema_dist': [-0.2, 0.01, 0.0001],
                                              'ema_span_0': [60, 2880, 10],
                                              'ema_span_1': [60, 2880, 10],
                                              'loss_allowance_pct': [0.005, 0.2, 0.0001],
                                              'threshold': [0.4, 0.9, 0.001]},
                                  'strategy': {'trailing_martingale': {'entry': {'ema_span_0': [100.0,
                                                                                                2880.0,
                                                                                                10.0],
                                                                                 'ema_span_1': [100.0,
                                                                                                2880.0,
                                                                                                10.0],
                                                                                 'double_down_factor': [0.2,
                                                                                                        1.2,
                                                                                                        0.01],
                                                                                 'initial_qty_pct': [0.005,
                                                                                                     0.1,
                                                                                                     0.0001],
                                                                                 'initial_ema_dist': [-0.05,
                                                                                                      0.005,
                                                                                                      0.0001],
                                                                                 'threshold_base_pct': [0.001,
                                                                                                        0.035,
                                                                                                        0.0001],
                                                                                 'threshold_we_weight': [0.0,
                                                                                                         5.0,
                                                                                                         0.001],
                                                                                 'threshold_volatility_1h_weight': [0.01,
                                                                                                                    80.0,
                                                                                                                    0.01],
                                                                                 'threshold_volatility_1m_weight': [0.01,
                                                                                                                    80.0,
                                                                                                                    0.01],
                                                                                 'retracement_base_pct': [0.0001,
                                                                                                          0.01,
                                                                                                          0.0001],
                                                                                 'retracement_we_weight': [0.0,
                                                                                                           5.0,
                                                                                                           0.001],
                                                                                 'retracement_volatility_1h_weight': [0.01,
                                                                                                                      80.0,
                                                                                                                      0.01],
                                                                                 'retracement_volatility_1m_weight': [0.01,
                                                                                                                      80.0,
                                                                                                                      0.01]},
                                                                       'volatility_ema_span_1h': [168.0,
                                                                                                  2016.0,
                                                                                                  1.0],
                                                                       'volatility_ema_span_1m': [5.0,
                                                                                                  2880.0,
                                                                                                  1.0],
                                                                       'close': {'qty_pct': [0.05,
                                                                                             1.0,
                                                                                             0.01],
                                                                                 'threshold_base_pct': [-0.005,
                                                                                                        0.01,
                                                                                                        0.0001],
                                                                                 'threshold_we_weight': [-0.05,
                                                                                                         0.05,
                                                                                                         0.0001],
                                                                                 'threshold_volatility_1h_weight': [0.01,
                                                                                                                    80.0,
                                                                                                                    0.01],
                                                                                 'threshold_volatility_1m_weight': [0.01,
                                                                                                                    80.0,
                                                                                                                    0.01],
                                                                                 'retracement_base_pct': [0.0001,
                                                                                                          0.01,
                                                                                                          0.0001],
                                                                                 'retracement_volatility_1h_weight': [0.01,
                                                                                                                      80.0,
                                                                                                                      0.01],
                                                                                 'retracement_volatility_1m_weight': [0.01,
                                                                                                                      80.0,
                                                                                                                      0.01]}},
                                               'ema_anchor': {'base_qty_pct': [0.001, 0.05, 0.0001],
                                                              'ema_span_0': [20.0, 1440.0, 1.0],
                                                              'ema_span_1': [20.0, 1440.0, 1.0],
                                                              'entry_double_down_factor': [0.0,
                                                                                           2.0,
                                                                                           0.01],
                                                              'offset': [0.0, 0.05, 0.0001],
                                                              'offset_volatility_ema_span_1m': [5.0,
                                                                                                720.0,
                                                                                                1.0],
                                                              'offset_volatility_1m_weight': [0.0,
                                                                                              40.0,
                                                                                              0.1],
                                                              'offset_volatility_ema_span_1h': [1.0,
                                                                                                672.0,
                                                                                                1.0],
                                                              'offset_volatility_1h_weight': [0.0,
                                                                                              40.0,
                                                                                              0.1],
                                                              'offset_psize_weight': [0.0, 2.0, 0.001]},
                                               'trailing_grid_v7': {'ema_span_0': [200.0, 1440.0, 1.0],
                                                                    'ema_span_1': [200.0, 1440.0, 1.0],
                                                                    'entry': {'grid_double_down_factor': [0.0,
                                                                                                          2.0,
                                                                                                          0.01],
                                                                              'grid_spacing_pct': [0.001,
                                                                                                   0.03,
                                                                                                   0.0001],
                                                                              'grid_spacing_we_weight': [0.0,
                                                                                                         10.0,
                                                                                                         0.001],
                                                                              'grid_spacing_volatility_weight': [0.0,
                                                                                                                 50.0,
                                                                                                                 0.01],
                                                                              'initial_ema_dist': [-0.1,
                                                                                                   0.02,
                                                                                                   0.0001],
                                                                              'initial_qty_pct': [0.005,
                                                                                                  0.1,
                                                                                                  0.0001],
                                                                              'trailing_double_down_factor': [0.0,
                                                                                                              2.0,
                                                                                                              0.01],
                                                                              'trailing_grid_ratio': [-0.8,
                                                                                                      -0.2,
                                                                                                      0.01],
                                                                              'trailing_retracement_pct': [0.0,
                                                                                                           0.1,
                                                                                                           0.0001],
                                                                              'trailing_retracement_we_weight': [0.0,
                                                                                                                 10.0,
                                                                                                                 0.001],
                                                                              'trailing_retracement_volatility_weight': [0.0,
                                                                                                                         50.0,
                                                                                                                         0.01],
                                                                              'trailing_threshold_pct': [0.0,
                                                                                                         0.1,
                                                                                                         0.0001],
                                                                              'trailing_threshold_we_weight': [0.0,
                                                                                                               10.0,
                                                                                                               0.001],
                                                                              'trailing_threshold_volatility_weight': [0.0,
                                                                                                                       50.0,
                                                                                                                       0.01],
                                                                              'volatility_ema_span_hours': [672.0,
                                                                                                            2016.0,
                                                                                                            1.0]},
                                                                    'close': {'grid_markup_start': [0.0015,
                                                                                                    0.012,
                                                                                                    1e-05],
                                                                              'grid_markup_end': [-0.1,
                                                                                                  0.012,
                                                                                                  1e-05],
                                                                              'grid_qty_pct': [0.05,
                                                                                               1.0,
                                                                                               0.01],
                                                                              'trailing_grid_ratio': [-1.0,
                                                                                                      1.0,
                                                                                                      0.01],
                                                                              'trailing_qty_pct': [0.05,
                                                                                                   1.0,
                                                                                                   0.01],
                                                                              'trailing_retracement_pct': [0.0,
                                                                                                           0.1,
                                                                                                           0.0001],
                                                                              'trailing_threshold_pct': [-0.05,
                                                                                                         0.1,
                                                                                                         0.0001]}}}},
                         'short': {'forager': {'score_weights_ema_readiness': [0, 1, 0.01],
                                               'score_weights_volatility': [0, 1, 0.01],
                                               'score_weights_volume': [0, 1, 0.01],
                                               'volatility_ema_span_1m': [10, 1440, 1],
                                               'volume_drop_pct': [0.02, 1, 0.01],
                                               'volume_ema_span_1m': [180, 2880, 1]},
                                   'hsl': {'cooldown_minutes_after_red': [2160, 4320, 10],
                                           'ema_span_minutes': [1, 720, 1],
                                           'red_threshold': [0.01, 0.15, 0.001]},
                                   'entry_cooldown': {'base_duration_minutes': [0, 60, 0.1]},
                                   'risk': {'n_positions': [5, 5, 1],
                                            'position_exposure_enforcer_threshold': [0.8, 1.01, 0.001],
                                            'total_exposure_enforcer_threshold': [0.8, 1.01, 0.001],
                                            'total_wallet_exposure_limit': [0, 0],
                                            'we_excess_allowance_pct': [0, 0.5, 0.01]},
                                   'unstuck': {'close_pct': [0.01, 0.12, 0.001],
                                               'ema_dist': [-0.2, 0.01, 0.0001],
                                               'ema_span_0': [60, 2880, 10],
                                               'ema_span_1': [60, 2880, 10],
                                               'loss_allowance_pct': [0.005, 0.2, 0.0001],
                                               'threshold': [0.4, 0.9, 0.001]},
                                   'strategy': {'trailing_martingale': {'entry': {'ema_span_0': [100.0,
                                                                                                 1440.0,
                                                                                                 10.0],
                                                                                  'ema_span_1': [100.0,
                                                                                                 1440.0,
                                                                                                 10.0],
                                                                                  'double_down_factor': [0.2,
                                                                                                         2.0,
                                                                                                         0.01],
                                                                                  'initial_qty_pct': [0.005,
                                                                                                      0.1,
                                                                                                      0.0001],
                                                                                  'initial_ema_dist': [-0.1,
                                                                                                       0.02,
                                                                                                       0.0001],
                                                                                  'threshold_base_pct': [0.0,
                                                                                                         0.04,
                                                                                                         0.0001],
                                                                                  'threshold_we_weight': [0.0,
                                                                                                          5.0,
                                                                                                          0.001],
                                                                                  'threshold_volatility_1h_weight': [0.01,
                                                                                                                     70.0,
                                                                                                                     0.01],
                                                                                  'threshold_volatility_1m_weight': [0.01,
                                                                                                                     70.0,
                                                                                                                     0.01],
                                                                                  'retracement_base_pct': [0.0001,
                                                                                                           0.015,
                                                                                                           0.0001],
                                                                                  'retracement_we_weight': [0.0,
                                                                                                            5.0,
                                                                                                            0.001],
                                                                                  'retracement_volatility_1h_weight': [0.01,
                                                                                                                       70.0,
                                                                                                                       0.01],
                                                                                  'retracement_volatility_1m_weight': [0.01,
                                                                                                                       70.0,
                                                                                                                       0.01]},
                                                                        'volatility_ema_span_1h': [672.0,
                                                                                                   2016.0,
                                                                                                   1.0],
                                                                        'volatility_ema_span_1m': [5.0,
                                                                                                   720.0,
                                                                                                   1.0],
                                                                        'close': {'qty_pct': [0.05,
                                                                                              1.0,
                                                                                              0.01],
                                                                                  'threshold_base_pct': [-0.05,
                                                                                                         0.02,
                                                                                                         0.0001],
                                                                                  'threshold_we_weight': [-0.1,
                                                                                                          0.1,
                                                                                                          0.0001],
                                                                                  'threshold_volatility_1h_weight': [0.01,
                                                                                                                     70.0,
                                                                                                                     0.01],
                                                                                  'threshold_volatility_1m_weight': [0.01,
                                                                                                                     70.0,
                                                                                                                     0.01],
                                                                                  'retracement_base_pct': [0.0001,
                                                                                                           0.01,
                                                                                                           0.0001],
                                                                                  'retracement_volatility_1h_weight': [0.01,
                                                                                                                       70.0,
                                                                                                                       0.01],
                                                                                  'retracement_volatility_1m_weight': [0.01,
                                                                                                                       70.0,
                                                                                                                       0.01]}},
                                                'ema_anchor': {'base_qty_pct': [0.001, 0.05, 0.0001],
                                                               'ema_span_0': [20.0, 1440.0, 1.0],
                                                               'ema_span_1': [20.0, 1440.0, 1.0],
                                                               'entry_double_down_factor': [0.0,
                                                                                            2.0,
                                                                                            0.01],
                                                               'offset': [0.0, 0.05, 0.0001],
                                                               'offset_volatility_ema_span_1m': [5.0,
                                                                                                 720.0,
                                                                                                 1.0],
                                                               'offset_volatility_1m_weight': [0.0,
                                                                                               40.0,
                                                                                               0.1],
                                                               'offset_volatility_ema_span_1h': [1.0,
                                                                                                 672.0,
                                                                                                 1.0],
                                                               'offset_volatility_1h_weight': [0.0,
                                                                                               40.0,
                                                                                               0.1],
                                                               'offset_psize_weight': [0.0,
                                                                                       2.0,
                                                                                       0.001]},
                                                'trailing_grid_v7': {'ema_span_0': [200.0, 1440.0, 1.0],
                                                                     'ema_span_1': [200.0, 1440.0, 1.0],
                                                                     'entry': {'grid_double_down_factor': [0.0,
                                                                                                           2.0,
                                                                                                           0.01],
                                                                               'grid_spacing_pct': [0.001,
                                                                                                    0.03,
                                                                                                    0.0001],
                                                                               'grid_spacing_we_weight': [0.0,
                                                                                                          10.0,
                                                                                                          0.001],
                                                                               'grid_spacing_volatility_weight': [0.0,
                                                                                                                  50.0,
                                                                                                                  0.01],
                                                                               'initial_ema_dist': [-0.1,
                                                                                                    0.02,
                                                                                                    0.0001],
                                                                               'initial_qty_pct': [0.005,
                                                                                                   0.1,
                                                                                                   0.0001],
                                                                               'trailing_double_down_factor': [0.0,
                                                                                                               2.0,
                                                                                                               0.01],
                                                                               'trailing_grid_ratio': [-0.8,
                                                                                                       -0.2,
                                                                                                       0.01],
                                                                               'trailing_retracement_pct': [0.0,
                                                                                                            0.1,
                                                                                                            0.0001],
                                                                               'trailing_retracement_we_weight': [0.0,
                                                                                                                  10.0,
                                                                                                                  0.001],
                                                                               'trailing_retracement_volatility_weight': [0.0,
                                                                                                                          50.0,
                                                                                                                          0.01],
                                                                               'trailing_threshold_pct': [0.0,
                                                                                                          0.1,
                                                                                                          0.0001],
                                                                               'trailing_threshold_we_weight': [0.0,
                                                                                                                10.0,
                                                                                                                0.001],
                                                                               'trailing_threshold_volatility_weight': [0.0,
                                                                                                                        50.0,
                                                                                                                        0.01],
                                                                               'volatility_ema_span_hours': [672.0,
                                                                                                             2016.0,
                                                                                                             1.0]},
                                                                     'close': {'grid_markup_start': [0.0015,
                                                                                                     0.012,
                                                                                                     1e-05],
                                                                               'grid_markup_end': [-0.1,
                                                                                                   0.012,
                                                                                                   1e-05],
                                                                               'grid_qty_pct': [0.05,
                                                                                                1.0,
                                                                                                0.01],
                                                                               'trailing_grid_ratio': [-1.0,
                                                                                                       1.0,
                                                                                                       0.01],
                                                                               'trailing_qty_pct': [0.05,
                                                                                                    1.0,
                                                                                                    0.01],
                                                                               'trailing_retracement_pct': [0.0,
                                                                                                            0.1,
                                                                                                            0.0001],
                                                                               'trailing_threshold_pct': [-0.05,
                                                                                                          0.1,
                                                                                                          0.0001]}}}}},
              'backend': 'pymoo',
              'compress_results_file': True,
              'crossover_eta': 20,
              'crossover_probability': 0.64,
              'enable_overrides': [],
              'fixed_params': [],
              'fixed_runtime_overrides': {'bot.long.hsl.restart_after_red_policy': 'always',
                                          'bot.short.hsl.restart_after_red_policy': 'always'},
              'iters': 200000,
              'mutation_eta': 20,
              'mutation_indpb': 0.0135135135,
              'mutation_probability': 0.34,
              'n_cpus': 4,
              'objective_scenario': None,
              'offspring_multiplier': 1,
              'pareto_max_size': 1000,
              'population_size': None,
              'seed': None,
              'gpu': {'tuning_mode': 'auto',
                      'auto_lean_parallelism': True,
                      'batch_size': None,
                      'max_dispatch_candidate_bars': None,
                      'checkpoint_interval_seconds': 5.0,
                      'drift_halt': 0.6,
                      'drift_rank_halt': None,
                      'drift_objective_tolerance': 1e-06,
                      'drift_min_samples': 32,
                      'drift_probes': 4,
                      'drift_window': 128,
                      'exact_workers': None,
                      'max_pending_exact': None,
                      'population_size': None,
                      'seed_bootstrap': {'max_exact': 128, 'mode': 'auto'},
                      'screening': {'scenarios': [], 'survival_fraction': 0.1, 'min_survivors': 64},
                      'validate_per_generation': 8},
              'pymoo': {'algorithm': 'auto',
                        'algorithms': {'nsga2': {},
                                       'nsga3': {'ref_dirs': {'method': 'das_dennis',
                                                              'n_partitions': 'auto'}}},
                        'shared': {'crossover_eta': 20.0,
                                   'crossover_prob_var': 0.5,
                                   'eliminate_duplicates': True,
                                   'mutation_eta': 20.0,
                                   'mutation_prob': 'auto',
                                   'mutation_prob_per_variable': 'auto'}},
              'round_to_n_significant_digits': 3,
              'write_all_results': True,
              'limits': [{'enabled': True,
                          'metric': 'drawdown_worst_strategy_eq',
                          'penalize_if': 'greater_than',
                          'reducer': 'mean',
                          'value': 0.8},
                         {'enabled': True,
                          'metric': 'backtest_completion_ratio',
                          'penalize_if': 'less_than',
                          'value': 0.99}],
              'scoring': [{'goal': 'max', 'metric': 'adg_strategy_eq'},
                          {'goal': 'max', 'metric': 'adg_strategy_eq_w'},
                          {'goal': 'max', 'metric': 'mdg_strategy_eq'},
                          {'goal': 'max', 'metric': 'sortino_ratio_strategy_eq'},
                          {'goal': 'max', 'metric': 'volume_pct_per_day_avg'},
                          {'goal': 'max', 'metric': 'sharpe_ratio_strategy_eq'},
                          {'goal': 'min', 'metric': 'strategy_eq_recovery_days_max'},
                          {'goal': 'min', 'metric': 'position_held_days_max'},
                          {'goal': 'min', 'metric': 'drawdown_worst_strategy_eq'},
                          {'goal': 'min', 'metric': 'loss_profit_ratio'},
                          {'goal': 'min', 'metric': 'strategy_eq_underwater_pct_mean'}]}}


def require_released_v8_schema_version(version):
    """Select only source schemas whose authored defaults have been verified."""
    normalized = "v" + version.strip().lower().removeprefix("v") if isinstance(version, str) else None
    if normalized not in RELEASED_V8_SCHEMA_VERSIONS:
        supported = ", ".join(RELEASED_V8_SCHEMA_VERSIONS)
        raise ValueError(
            f"config_version {version!r} is not a verified versioned v8 schema. "
            f"Supported schemas: {supported}. Use the original runtime to materialize the "
            "configuration and follow docs/v8_to_v9_migration.md for an explicit upgrade."
        )
    return normalized


def get_released_v8_defaults(*, strategy_kind=None, schema_version=RELEASED_V8_SCHEMA_VERSION):
    """Return independent copies of the selected v8 schema and search defaults.

    Passing a strategy kind projects the same active-strategy subtrees that the
    released loader retained. Omitting it returns the complete released schema,
    including removed strategies for inspecting their original policy.
    """
    schema_version = require_released_v8_schema_version(schema_version)
    result = deepcopy(_RELEASED_V8_DEFAULTS)
    if schema_version in PRE_V86_SCHEMA_VERSIONS:
        from .released_v8_tag_defaults import apply_tag_defaults

        apply_tag_defaults(result, schema_version)
    if strategy_kind is not None:
        if strategy_kind not in result["bot"]["long"]["strategy"]:
            raise ValueError(f"unsupported released-v8 strategy kind {strategy_kind!r}")
        result["live"]["strategy_kind"] = strategy_kind
        for side in ("long", "short"):
            for target in (result["bot"][side], result["optimize"]["bounds"][side]):
                target["strategy"] = {strategy_kind: target["strategy"][strategy_kind]}
    return result


def resolve_released_v8_minimum_cost_policy(config):
    """Resolve released missing/default versus explicit-null inheritance.

    This is a local configuration calculation. It performs no market lookups
    and does not replace an authored null with a fixed value in the source.
    """
    defaults = _RELEASED_V8_DEFAULTS
    live = config.get("live", {}).get(
        "filter_by_min_effective_cost", defaults["live"]["filter_by_min_effective_cost"]
    )
    backtest = config.get("backtest", {}).get(
        "filter_by_min_effective_cost", defaults["backtest"]["filter_by_min_effective_cost"]
    )
    if not isinstance(live, bool):
        raise TypeError("live.filter_by_min_effective_cost must be a boolean")
    if backtest is not None and not isinstance(backtest, bool):
        raise TypeError("backtest.filter_by_min_effective_cost must be a boolean or null")
    return {"live": live, "backtest": live if backtest is None else backtest}


def materialize_released_v8_minimum_cost_defaults(config, *, changes):
    """Pin omitted v8 fields while retaining explicit null as inheritance.

    The caller owns its working copy and change list. Sparse coin/scenario
    patches must not pass through this root-default operation.
    """
    resolve_released_v8_minimum_cost_policy(config)
    for section in ("live", "backtest"):
        target = config.setdefault(section, {})
        key = "filter_by_min_effective_cost"
        if key not in target:
            value = _RELEASED_V8_DEFAULTS[section][key]
            target[key] = value
            changes.append(dict(
                path=f"{section}.{key}", old=None, new=value,
                reason="materialized released-v8 default; missing differs from explicit null inheritance",
            ))


def resolve_released_v8_defaults(source):
    """Hydrate canonical released-v8 authoring fields from frozen defaults.

    This reusable migration stage is deliberately separate from v8 alias
    conversion, validation, runtime compilation and I/O. Callers must resolve
    released aliases/conflicts first. Unknown authored fields survive for the
    caller's strict validation; list contents and sparse override maps retain
    authored authority. The returned bounds are the released template ranges;
    optional adaptive dimensions still need their released freezing rules.
    """
    if not isinstance(source, dict):
        raise TypeError("configuration must be a mapping")
    version = require_released_v8_schema_version(source.get("config_version"))
    result = deepcopy(source)
    for section in ("bot", "live", "backtest", "optimize"):
        if not isinstance(result.setdefault(section, {}), dict):
            raise TypeError(f"{section} must be a mapping")
    default_kind = _RELEASED_V8_DEFAULTS["live"]["strategy_kind"]
    kind = str(result["live"].get("strategy_kind") or default_kind).strip().lower() or default_kind
    defaults = get_released_v8_defaults(strategy_kind=kind, schema_version=version)
    # The released loader deliberately disabled a fully omitted side and did
    # not inherit the schema's example coin universe into a sparse document.
    for side in ("long", "short"):
        if side not in result["bot"]:
            result["bot"][side] = deepcopy(defaults["bot"][side])
            result["bot"][side]["risk"]["total_wallet_exposure_limit"] = 0.0
    for key in ("approved_coins", "ignored_coins"):
        target = result["live"].setdefault(key, {"long": [], "short": []})
        if isinstance(target, dict) and set(target).issubset({"long", "short"}):
            for side in ("long", "short"):
                target.setdefault(side, [])

    preserve = {("backtest", "reducer"), ("backtest", "aggregate"), ("live", "startup_phase_budgets"),
                ("optimize", "fixed_runtime_overrides")}

    def fill(target, template, path=()):
        if path in preserve:
            return
        for key, value in template.items():
            if key not in target:
                target[key] = deepcopy(value)
            elif isinstance(value, dict) and isinstance(target[key], dict):
                fill(target[key], value, (*path, key))

    fill(result, defaults)
    resolve_released_v8_minimum_cost_policy(result)
    return result


def materialize_released_v8_bot_defaults(config, *, changes, revised_hsl_engine=False, enablement=None):
    """Pin root omissions to historical policy before current v9 consumers run.

    Alias conflicts are audited by the caller first. Canonical leaf presence
    prevents a frozen default from competing with an explicitly authored alias.
    On present sides, missing unstuck spans remain owned by the coupled-span
    migration, which reads these historical strategy horizons before freezing
    new dimensions. Fully omitted sides retain the complete released profile.
    Sparse coin files and replacement patches must never use this root stage.
    """
    from .final_v9 import canonical_released_v8_path

    bot = config["bot"]
    if not isinstance(bot, dict):
        raise TypeError("bot must be a mapping")
    omitted_sides = {side for side in ("long", "short") if side not in bot}
    kind = (config.get("live", {}).get("strategy_kind")
            or _RELEASED_V8_DEFAULTS["live"]["strategy_kind"])
    defaults = resolve_released_v8_defaults(
        {
            "config_version": config.get("config_version", RELEASED_V8_SCHEMA_VERSION),
            "bot": {side: {} for side in ("long", "short") if side in bot},
            "live": {"strategy_kind": kind},
        }
    )["bot"]
    if revised_hsl_engine:
        enablement_facts = enablement or {}
        for side in ("long", "short"):
            hsl_defaults = defaults[side].get("hsl", {})
            for legacy_key in ("no_restart_drawdown_threshold", "orange_tier_mode", "tier_ratios"):
                hsl_defaults.pop(legacy_key, None)
            target = ("bot", side, "hsl", "enabled")
            may_be_active = any(
                value is not False
                for key, facts in enablement_facts.items()
                if key[-len(target):] == target
                for value in facts
            )
            if may_be_active:
                hsl_defaults["restart_after_red_policy"] = None
            else:
                hsl_defaults.pop("restart_after_red_policy", None)
    present = set()

    def remember(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                remember(value, (*path, *key.split(".")))
        else:
            present.add(canonical_released_v8_path(path))

    for side in ("long", "short"):
        if side in bot:
            if not isinstance(bot[side], dict):
                raise TypeError(f"bot.{side} must be a mapping")
            remember(bot[side], ("bot", side))

    def fill(target, frozen, path):
        for key, value in frozen.items():
            selected = (*path, key)
            canonical = canonical_released_v8_path(selected)
            if path[1] not in omitted_sides and canonical[-2:] in {
                ("unstuck", "ema_span_0_minutes"), ("unstuck", "ema_span_1_minutes"),
            }:
                continue
            if any(canonical[: len(authored)] == authored for authored in present):
                continue
            if isinstance(value, dict):
                child = target.setdefault(key, {})
                if isinstance(child, dict):
                    fill(child, value, selected)
                continue
            target[key] = deepcopy(value)
            changes.append(dict(
                path=".".join(selected), old=None, new=deepcopy(value),
                reason="materialized frozen released-v8 root bot default before v9 inheritance",
            ))

    for side in ("long", "short"):
        # Tagged versions predate adaptive cooldown and RMS ranking. Preserve
        # their inactive policy when new v9 configs default to active inputs.
        frozen = _RELEASED_V8_DEFAULTS["bot"][side]
        cooldown = defaults[side].setdefault("entry_cooldown", {})
        for key in ("min_duration_minutes", "max_duration_minutes", "weights_minutes"):
            cooldown.setdefault(key, frozen["entry_cooldown"][key])
        forager = defaults[side]["forager"]
        forager.setdefault(
            "unilateralness_ema_span_1m", frozen["forager"]["unilateralness_ema_span_1m"],
        )
        forager["score_weights"].setdefault(
            "unilateralness", frozen["forager"]["score_weights"]["unilateralness"],
        )
        fill(bot.setdefault(side, {}), defaults[side], ("bot", side))


def materialize_released_v8_research_defaults(config, *, changes, schema_version):
    """Pin research fallbacks whose normal v9 defaults now belong to the new starter."""
    released = get_released_v8_defaults(schema_version=schema_version)
    defaults = {
        "backtest": {
            "start_date": released["backtest"]["start_date"],
            "limit_order_fill_buffer_fraction": released["backtest"].get(
                "limit_order_fill_buffer_pct", 0.0,
            ),
            "ew_half_life_days": 180.0,
        },
        "optimize": {
            **{
                key: released["optimize"][key]
                for key in ("iters", "population_size", "round_to_n_significant_digits")
            },
            # Missing metric selections used these canonical v9 fallbacks.
            # Authored v8 selections already passed through formula migration.
            "scoring": [
                {"goal": "max", "metric": "cagr_fraction_strategy_equity"},
                {"goal": "min", "metric": "ulcer_index_fraction_strategy_equity"},
            ],
            "limits": [
                {"enabled": True, "metric": "drawdown_max_fraction_strategy_equity",
                 "penalize_if": "greater_than", "reducer": "mean", "value": 0.8},
                {"enabled": True, "metric": "backtest_completion_fraction",
                 "penalize_if": "less_than", "value": 0.99},
            ],
        },
    }
    for section, entries in defaults.items():
        target = config.setdefault(section, {})
        for key, value in entries.items():
            if key not in target:
                target[key] = value
                changes.append(dict(
                    path=f"{section}.{key}", old=None, new=deepcopy(value),
                    reason="materialized research fallback for sparse released-v8 conversion",
                ))


def normalize_released_v8_position_counts(config, *, changes):
    """Retain released count rounding after aliases, before strict v9 loading.

    Only root policy and supported fixed/scenario replacements own counts.
    Search domains retain their original endpoints and steps.
    """
    from config.bot import normalize_position_count

    def count_policy(path):
        if (len(path) < 4 or path[-4] != "bot" or path[-3] not in {"long", "short"}
                or path[-2:] != ("risk", "max_positions")):
            return False
        prefix = path[:-4]
        return (not prefix or prefix == ("optimize", "fixed_runtime_overrides")
                or (len(prefix) == 4 and prefix[:2] == ("backtest", "scenarios")
                    and type(prefix[2]) is int and prefix[3] == "overrides"))

    def label(path):
        result = ""
        for part in path:
            result += f"[{part}]" if type(part) is int else ("." if result else "") + part
        return result

    def visit(node, path=()):
        if isinstance(node, list):
            for index, item in enumerate(node):
                visit(item, (*path, index))
        elif isinstance(node, dict):
            for key, value in node.items():
                selected = (*path, *key.split("."))
                if value is not None and count_policy(selected):
                    rounded = normalize_position_count(value, path=label(selected))
                    if type(value) is not int or value != rounded:
                        node[key] = rounded
                        changes.append(dict(
                            path=label(selected), old=deepcopy(value), new=rounded,
                            reason="released-v8 position count rounded to the nearest integer (ties to even)",
                        ))
                else:
                    visit(value, selected)

    visit(config)


def materialize_released_v8_optimizer_bounds(
    config, *, changes, schema_version=RELEASED_V8_SCHEMA_VERSION,
):
    """Preserve released implicit search ranges after explicit structural conversion.

    This stage consumes the converter's canonical paths. Authored and migrated
    coupled-EMA bounds win over frozen released template ranges. Optional
    adaptive dimensions are deliberately absent here: canonical hydration fixes
    them at their configured values, as the released loader did.
    """
    from config.optimize_bounds import flatten_optimize_bounds

    kind = config.get("bot", {}).get("portfolio", {}).get(
        "strategy_kind", _RELEASED_V8_DEFAULTS["live"]["strategy_kind"]
    )
    # Use only the released default resolver, never the evolving v9 template or
    # loaded native metadata, for the ranges that v8 supplied implicitly.
    released = resolve_released_v8_defaults({
        "config_version": schema_version, "bot": {},
        "live": {"strategy_kind": kind},
    })
    defaults = released["optimize"]["bounds"]
    from .entry_cooldown import migrate_entry_cooldown_tree
    from .entry_ema import migrate_entry_ema_tree

    migrate_entry_cooldown_tree(defaults)
    migrate_entry_ema_tree(defaults)
    portfolio = config.get("bot", {}).get("portfolio", {}).get("hsl", {}).get("scope") == "portfolio"
    for side in ("long", "short"):
        shared = defaults[side]
        shared["strategy"] = {kind: shared["strategy"][kind]}
        shared["risk"]["max_positions"] = shared["risk"].pop("n_positions")
        for owner in ("position_exposure_enforcer", "total_exposure_enforcer"):
            shared["risk"][owner] = {"threshold_ratio": shared["risk"].pop(f"{owner}_threshold")}
        shared["unstuck"]["exposure_trigger_ratio"] = shared["unstuck"].pop("threshold")
        shared["unstuck"]["ema_distance_fraction"] = shared["unstuck"].pop("ema_dist")
        shared["forager"].pop("volume_drop_pct", None)
        shared["forager"]["score_weights"] = {
            name: shared["forager"].pop(f"score_weights_{name}")
            for name in ("volume", "volatility", "ema_readiness")
        }
        if portfolio:
            shared.pop("hsl", None)
        else:
            shared["hsl"]["drawdown_ratio_threshold"] = shared["hsl"].pop("red_threshold")
            shared["hsl"]["drawdown_ratio_ema_span_minutes"] = shared["hsl"].pop("ema_span_minutes")
    from .released_public_names import rewrite_released_public_names

    rewrite_released_public_names({"optimize": {"bounds": defaults}})
    original = config.setdefault("optimize", {}).get("bounds", {})
    rebuilt = deepcopy(original)

    def overlay_missing(target, template):
        if not isinstance(target, dict):
            return
        for key, value in template.items():
            if key not in target:
                target[key] = deepcopy(value)
            elif isinstance(value, dict):
                overlay_missing(target[key], value)

    # Preserve every authored field and malformed container for the strict
    # schema gate. Rebuilding from a flattened projection would erase unknown
    # nested/global fields and could silently turn invalid input into success.
    overlay_missing(rebuilt, defaults)
    config["optimize"]["bounds"] = rebuilt
    if rebuilt != original:
        authored = flatten_optimize_bounds(original, strategy_kind=kind)
        added = sorted(set(flatten_optimize_bounds(defaults, strategy_kind=kind)) - set(authored))
        changes.append(dict(
            path="optimize.bounds", old=deepcopy(original), new=deepcopy(rebuilt),
            reason="materialized released-v8 inherited search ranges before explicit-only v9 bounds",
            materialized_bound_keys=added,
        ))
