"""Explicit common starter policy, independent of authored side presence.

Both position sides inherit the starter values. Activation is a separate
explicit permission. Released-v8
conversion owns its frozen asymmetric defaults and does not consult this file.
"""

def get_common_bot_defaults():
    from .strategy_spec import get_common_strategy_defaults

    return {
        "universe": {
            "approved_coins": [],
            "ignored_coins": [],
            "filter_by_min_effective_cost": True,
            "minimum_coin_age_days": 60.0,
        },
        "forager": {
            "always_include": [],
            "score_hysteresis_margin": 0.02,
            # Unit-sum weights as used by the effective bot configuration.
            "score_weights": {
                "rms_directionality": 0.3400807261519631,
                "ema_readiness": 0.2507558664120906,
                "log_range": 0.37884053117342475,
                "volume": 0.030322876262521534,
            },
            "rms_directionality_ema_span_minutes": 2048.5569,
            "log_range_ema_span_minutes": 2409.4896,
            "volume_ema_span_minutes": 575.61706,
        },
        "entry_cooldown": {
            "base_duration_minutes": 2.6510446,
            "min_duration_minutes": 1.0,
            "max_duration_minutes": 360.0,
            "weights_minutes": {
                "exposure_ratio": 15.471979,
                "adverse_directionality": 12.430166,
            },
        },
        "risk": {
            "hsl": {
                "memory_ema_span_minutes": 43200.0,
                "cooldown_after_red_minutes": 2160.0,
                "drawdown_fraction_ema_span_minutes": 720.0,
                "enabled": False,
                "scale_budget_with_excess_allowance": False,
                "panic_close_order_type": "limit",
                "drawdown_threshold_fraction": 0.15,
            },
            "unstuck": {
                "ema_distance_fraction": -0.031389495,
                "ema_gating_enabled": True,
                "ema_span_0_minutes": 286.95597,
                "ema_span_1_minutes": 1929.9828,
                "enabled": True,
                "loss_allowance_fraction": 0.0044512679,
                "exposure_trigger_ratio": 0.45552533,
            },
            "max_positions": 10,
            "total_wallet_exposure_limit_ratio": 1.5,
            "we_excess_allowance_fraction": 0.3902516,
            "position_exposure_enforcer": {"enabled": False, "threshold_ratio": 1.0},
            "total_exposure_enforcer": {
                "enabled": False,
                "policy": "reduce_overweight",
                "threshold_ratio": 1.0,
            },
        },
        "strategy": get_common_strategy_defaults(),
    }
