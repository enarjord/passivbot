# Suite Examples

This page shows practical examples of Passivbot's flattened suite configuration under `backtest`.

Suite mode is **off by default** in both:

- `src/config/schema.py`
- `configs/examples/default_trailing_martingale_long.json`

That is intentional. A fresh user should start with a single backtest or optimize run, then enable
suite mode when they specifically want multi-scenario evaluation. The shipped starter template
includes seven ready-to-use suite scenarios (`base`, three disjoint coin partitions `subset_1`–`subset_3`,
`bear_2022`, `twel_stress`, and `cost_stress_2x`). When running GPU suite optimization against that
template, you can also enable screening on the stress windows via
`--suite --optimize.gpu.screening.scenarios bear_2022,twel_stress`.

## When To Use Suite Mode

Use suite mode when you want to evaluate the same config across multiple scenarios in one run, for
example:

- compare the same config across different exchanges
- compare different date windows
- compare different approved-coin sets
- compare a base config against a few targeted parameter overrides

Do not use suite mode by default just because it exists. It increases runtime and adds result
structure that is unnecessary for simple one-off backtests.

## Basic Shape

Suite configuration lives directly under `backtest`:

```json
{
  "backtest": {
    "suite_enabled": true,
    "reducer": {
      "default": "mean"
    },
    "scenarios": [
      {"label": "base"}
    ]
  }
}
```

Supported scenario keys:

- `label`
- `start_date`
- `end_date`
- `coins`
- `ignored_coins`
- `exchanges`
- `coin_sources`
- `overrides`

## Example 1: Exchange Comparison

Compare the same bot config against different exchanges:

```json
{
  "backtest": {
    "suite_enabled": true,
    "reducer": {"default": "mean"},
    "exchanges": ["binance", "bybit", "gateio"],
    "scenarios": [
      {"label": "binance_only", "exchanges": ["binance"]},
      {"label": "bybit_only", "exchanges": ["bybit"]},
      {"label": "gateio_only", "exchanges": ["gateio"]}
    ]
  }
}
```

Use this when you want to see whether one exchange's data/feed quality or market behavior changes
the result materially.

## Example 2: Date-Window Comparison

Compare one config across different market regimes:

```json
{
  "backtest": {
    "suite_enabled": true,
    "reducer": {"default": "mean"},
    "scenarios": [
      {"label": "bull_2021", "start_date": "2021-01-01", "end_date": "2021-12-31"},
      {"label": "bear_2022", "start_date": "2022-01-01", "end_date": "2022-12-31"},
      {"label": "mixed_2024", "start_date": "2024-01-01", "end_date": "2024-12-31"}
    ]
  }
}
```

This is useful when a config looks strong overall but may only be good in one regime.

## Example 3: Coin-Set Comparison

Compare a large-cap basket against a smaller custom subset:

```json
{
  "backtest": {
    "suite_enabled": true,
    "reducer": {"default": "mean"},
    "scenarios": [
      {
        "label": "large_caps",
        "coins": ["BTC", "ETH", "SOL", "BNB", "XRP"]
      },
      {
        "label": "alts",
        "coins": ["XMR", "LINK", "AVAX", "SUI", "DOT"]
      }
    ]
  }
}
```

## Example 4: Parameter Sensitivity

Compare a base config against a small number of targeted runtime overrides:

```json
{
  "backtest": {
    "suite_enabled": true,
    "reducer": {"default": "mean"},
    "scenarios": [
      {"label": "base"},
      {
        "label": "twel_1_5",
        "overrides": {
          "bot.long.risk.total_wallet_exposure_limit_ratio": 1.5
        }
      },
      {
        "label": "npos_5",
        "overrides": {
          "bot.long.risk.max_positions": 5
        }
      }
    ]
  }
}
```

This is useful for directional exploration before a larger optimize run.

## Example 5: External Suite Config File

Keep your main config simple and layer suite scenarios only when needed:

```bash
passivbot backtest configs/live/my_config.json --suite y --suite-config configs/suites/regimes.json
```

This is often the cleanest workflow when:

- the same live/backtest config is reused in many contexts
- suite definitions are large or experimental
- you want to keep the base config focused on one normal run

## Aggregation Guidance

`backtest.reducer` controls how scenario metrics are combined in `suite_summary.json` and in
optimizer suite scoring.

Good defaults:

```json
{
  "reducer": {
    "default": "mean",
    "drawdown_max_fraction_strategy_equity": "max",
    "ulcer_index_fraction_strategy_equity": "max",
    "peak_recovery_max_days_strategy_equity": "max",
    "position_held_max_days": "max"
  }
}
```

Interpretation:

- use `mean` for general performance metrics
- use `max` for risk and recovery metrics where the worst scenario matters more than the average

`optimize.objective_scenario` sets the default source for scoring objectives. Individual scoring
entries may select a named `scenario`, set `scenario` explicitly to `null` to use suite
reduction, and optionally set an objective-only `reducer`. For example:

```json
{
  "optimize": {
    "objective_scenario": "base",
    "scoring": [
      {"metric": "cagr_fraction_strategy_equity", "goal": "max"},
      {
        "metric": "pain_index_fraction_strategy_equity",
        "goal": "min",
        "scenario": null
      }
    ]
  }
}
```

Here CAGR uses `base`, while Pain Index uses the configured suite reduction.

Limits choose their basis independently. This example applies a tighter drawdown threshold to the
base scenario and a looser worst-scenario threshold across the whole suite:

```json
{
  "optimize": {
    "limits": [
      {
        "metric": "drawdown_max_fraction_strategy_equity",
        "penalize_if": "greater_than",
        "scenario": "base",
        "value": 0.5
      },
      {
        "metric": "drawdown_max_fraction_strategy_equity",
        "penalize_if": "greater_than",
        "reducer": "max",
        "value": 0.7
      }
    ]
  }
}
```

The two limits are independent and both penalties apply when both thresholds are exceeded.

## Recommended Workflow

1. Start with a single backtest or optimize run.
2. Only enable suite mode once you know what comparison you want to make.
3. Keep scenario labels short and meaningful.
4. Keep the number of scenarios small at first.
5. Use suite mode to answer a concrete question, not as a default habit.

Related docs:

- [Backtesting](backtesting.md)
- [Optimizing](optimizing.md)
- [Configuration](configuration.md)
- [Config Workflow](config_workflow.md)
