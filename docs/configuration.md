# Passivbot Parameters Explanation

For editor completion and early structure/type checks, see the generated
[v9 JSON Schema](https://github.com/enarjord/passivbot/blob/master/schemas/config-v9.schema.json) and the
[editor setup guide](config_editor.md). Runtime validators still enforce context-dependent
trading, dataset and optimizer rules.

This document explains the canonical config schema used by Passivbot.

- The canonical schema defaults hydrate omitted fields in explicit configs.
- The runnable starter in `src/config/schema.py` matches the
  [shipped example](https://github.com/enarjord/passivbot/blob/master/configs/examples/default_trailing_martingale_long.json). It supplies
  the full policy for bare `backtest` and `optimize`, and for bare `live` after local account setup.

For the recommended user workflow, examples, and best practices, see [Config Workflow](config_workflow.md).

## Config version

`config_version` is a top-level schema field, not a backtest setting or package version.
Current configs use the final `v9.0.0` layout. Released v8 inputs require
[explicit migration](v8_to_v9_migration.md), semantic choices and fresh backtests.
Normal loading rejects unknown/retired fields and applies documented defaults. Pre-v8,
`pb_multi` and unreleased intermediate layouts are unsupported. See [release status](releases.md)
for the distinction between schema, package version and tags.

## Backtest Settings

- **base_dir**: Location to save backtest results.
- **compress_cache**: Set to `true` to save disk space. Set to `false` for faster loading.
- **median_window_days** sets the rolling return window for [median CAGR](metrics.md#rolling-median-cagr). Supply a positive integer in days, default `30`. One value applies across exchanges and scenarios. Scenario overrides and explicit null are rejected. The CLI accepts `--backtest.median_window_days 60`.
- **ew_half_life_days**: Positive finite half-life in days for `cagr_fraction_strategy_equity_ew`. Omission defaults to `900`. Explicit `null` selects the native fallback of `180`. Fractional values below one day are allowed. One resolved value applies across exchanges and scenarios; scenario overrides are rejected. CLI: `--backtest.ew_half_life_days 180.5`. See the [metric definitions](metrics.md).
- **end_date**: End date of backtest, e.g., `2024-06-23`. The default `"now"` uses a
  rolling cutoff two UTC calendar days before the run date.
- **exchanges**: Exchanges from which to fetch 1m OHLCV data for backtesting and optimizing. The most exercised choices are `binance` and `bybit`, which are also the current default profile. `bitget` and `gateio` are supported, with the GateIO history caveat below. `kucoin` has archive-fetch support but should be treated as experimental for backtesting until broader real-data smoke coverage is collected. Use short exchange names in configs; Passivbot converts to CCXT-specific IDs such as `binanceusdm` and `kucoinfutures` only when it talks to CCXT.
  Binance backtests fill missing v2 1m data from Binance Vision monthly archives first, eligible
  daily archives second, and CCXT last. Monthly archives are used only for closed, published months
  with more than seven days of missing candles; daily archives are used for older days with more
  than 1,000 missing candles. Recent or small gaps and gaps inside archive data fall back to CCXT.
  Archive downloads run concurrently within each tier and are verified against Binance's SHA-256
  sidecars before being written to the v2 store.
  **GateIO note:** If you already have `caches/ohlcv/gateio` data on disk, delete it before a fresh run so Passivbot rebuilds the cache with base-volume-normalized data.
  GateIO's public 1m OHLCV endpoint only serves a recent window of roughly 10,000 candles; use `backtest.ohlcv_source_dir` or another candle source for older GateIO backtests.
- **coin_sources**: Optional mapping of `coin -> exchange` used to override the automatic exchange selection when multiple exchanges are configured. Scenarios may add more overrides; conflicting assignments raise an error.
- **market_settings_sources**: Optional mapping of `coin -> exchange` used specifically for exchange metadata such as `price_step`, `qty_step`, fees, and min-size rules. This is separate from `coin_sources`: you may source candles from one exchange while borrowing market settings from another.
- **ohlcv_source_dir**: Optional path to a pre-populated OHLCV directory to read directly before using Passivbot's v2 raw OHLCV store or exchange archives. Expected structure: `<dir>/<exchange>/1m/<coin_or_symbol>/YYYY-MM-DD.npz` or `.npy`. Coin keys are normalized to base coins, but CCXT-style symbol folder names are accepted (e.g., `ETH_USDC:USDC`). Passivbot still writes the final prepared HLCV dataset cache for the run, but it does not mirror explicit source-dir raw candles into `caches/ohlcvs/`. The explicitly selected folder defines the simulation data window: each coin/source begins at its first available real candle, online or offline, even when the requested warmup starts earlier. The first stored candle does not assert market inception. Missing leading data is logged, and prepared market settings record each selected external coin's requested and available ranges in online and offline runs. Offline snapshots also retain range proofs. BTC benchmark data must cover the full prepared range before alignment. Internal-gap checks and complete offline tails remain required. An existing daily file that is unreadable or empty is an integrity error unless another healthy same-day source variant is available. Prepared caches include a filesystem revision of the selected coin and eligible BTC source files, so additions, edits, removals, or replacements invalidate prior automatic cache reuse. A source change during preparation or cache loading fails with a retry message rather than returning a mixed snapshot. Revision checks use filesystem metadata, including file identity, to detect same-size replacements with preserved modification times. Moving or copying the source to another filesystem may require rebuilding the prepared cache.
- **hlcvs_data_dir**: Optional path to a prepared final HLCV dataset under
  `caches/hlcvs_data/`. The dataset must have a valid manifest whose hashes
  verify `hlcvs`, `timestamps`, `btc_usd_prices`, `coins`, and
  `market_specific_settings`.
- **hlcvs_data_override_mode**: How `hlcvs_data_dir` is matched to the current
  config. `intersection` (default) keeps the config's requested coins/date
  window clipped to the verified dataset. `dataset` adopts the dataset's
  effective coins and timestamp window for exact artifact replay.
- **volume_normalization**: When `true` (default), normalize volume data across exchanges using
  the median of per-coin median daily log-volume ratios over each coin/exchange pair's latest
  complete-overlap UTC days. Daily estimates require at least 95% common minute coverage, and
  underdetermined exchange links fail loudly instead of silently using an unstable factor. Forced
  source exchanges contribute normalization-only overlap candidates, bounded to the normalization
  lookback, without entering unrelated source selection. `coin_sources` overrides outside the
  effective coin universe do not trigger candle preparation. Set to `false` to preserve each selected
  exchange's native volume. The first selected exchange in `backtest.exchanges` is the stable
  normalization reference. Equivalent full-range candle sources are also selected by that
  configured order; total volume is never a source-selection tie-breaker. Cache manifests and
  backtest `dataset.json` artifacts record the chosen sources, reasons, estimation window,
  contributors, dispersion, exclusions, reference exchange, and full-precision scale factors.
- **start_date**: Start date of backtest.
- **starting_balance**: Starting balance in USD at the beginning of the backtest.
- **filter_by_min_effective_cost**: `null` (default) independently inherits `bot.long.universe.filter_by_min_effective_cost` and `bot.short.universe.filter_by_min_effective_cost`; explicit `true` or `false` overrides both sides for simulation. When enabled, skip coins whose projected initial entry
  (balance × wallet_exposure_limit_ratio × the active strategy initial sizing fraction, including WE
  excess allowance)
  would fall below the exchange’s effective minimum cost.
- **dynamic_wel_by_tradability**: Backtest-only WEL denominator mode.
  - `true` (default): `wallet_exposure_limit_ratio = total_wallet_exposure_limit_ratio / min(max_positions, n_tradable_max)` where `n_tradable_max` is the highest number of coins that have had real candles at any timestep so far (non-shrinking).
  - `false`: fixed denominator, same as live: `wallet_exposure_limit_ratio = total_wallet_exposure_limit_ratio / max_positions`.
- **candle_interval_minutes**: Aggregates raw 1m OHLCVs into coarser candles before replay. `1` keeps minute observations; higher values lose intra-interval fill ordering. Minute-only drawdown, Ulcer, Pain, recovery, CAGR EW and exposure quantities become explicitly unavailable at coarser cadence, and optimizer-selected requests for them fail preflight. Daily-return quantities require a cadence supplying complete UTC daily closes. Passivbot does not interpolate missing minute or daily support.
- **gap_tolerance_ohlcvs_minutes**: Maximum internal hole size that can be filled in prepared OHLCV data. Larger or persistent gaps are repaired from local v2 data, legacy shards, and targeted remote fetches; if a large internal gap remains, it is excluded from the returned tradable window rather than made tradable with synthetic candles. Verified exchange-side late starts and early ends do not by themselves abort a run, but local corruption, malformed candles, missing BTC benchmark data, or no tradable candles still fail loudly.
- **equity_floor_fraction**: Backtest equity-floor guard relative to starting balance.
  With `starting_balance = 1000` and `equity_floor_fraction = 0.05`, replay stops at
  equity `<= 50`. The value must satisfy `0.0 <= equity_floor_fraction < 1.0`.
  Completion measures observation coverage and can equal `1.0` when replay stops
  at the final observation. Check liquidation status separately.
- **maker_fee_override_fraction**: Optional signed maker fee override (scale one; negative values are rebates; use `0.0002` for 0.02%). Defaults to `0.0004`. Set `null` to use exchange-derived per-coin maker fees. CLI: `--maker-fee-override-fraction`.
- **taker_fee_override_fraction**: Optional signed taker fee override (scale one; negative values are rebates; use `0.00055` for 0.055%). Defaults to `0.00055`. Set `null` to use exchange-derived per-coin taker fees. CLI: `--taker-fee-override-fraction`.
- **limit_order_fill_buffer_fraction**: Backtest-only fill buffer, expressed as a fraction of the limit price (`0.0001` = 0.01%). A buy fills only when `low < limit_price * (1 - buffer)`; a sell fills only when `high > limit_price * (1 + buffer)`. Equality does not fill. Successful fills retain the original limit price and maker fee. Applies to all limit entries and closes, including protective limit closes, but not market execution. Defaults to `0.0005`. Use `0.0` for strict crossing with no buffer. Must be finite and in `[0, 1)`. CPU and GPU optimization support this fixed simulation setting. GPU screening precomputes buffered fill boundaries without altering raw candles or adding per-candidate kernel work. Higher values may skip losing entries as well as profitable exits, so they do not guarantee worse performance.
- **market_order_slippage_fraction**: Backtest-only slippage for simulated market orders.
  This applies to ordinary orders promoted by `bot.portfolio.execution.market_orders_allowed`
  and to panic closes when the effective HSL policy uses `panic_close_order_type: "market"`.
  A sell fills at `close * (1 - market_order_slippage_fraction)` rounded down to `price_step`.
  A buy fills at `close * (1 + market_order_slippage_fraction)` rounded up.
  Simulated market fills use taker fees. The default is `0.0005` (5 bps).
  Live orders follow the exchange adapter's order semantics and slippage controls.
  Core activity quantities include `fills_gap_max_days` and `gross_turnover_ratio_per_day`; supporting clocks and counts belong to metric metadata.
- **balance_sample_divider**: Plot-only minutes per balance/equity bucket. `1` keeps every observed point in plots; higher values thin plots. The default `balance_and_equity.npz` and the optional `balance_and_equity.csv.gz` written with `--equity-csv` retain full-precision values at every native observation, including USD/BTC account balances and collateral-agnostic `strategy_equity`. This setting does not change metric populations or export precision.
- **btc_collateral_target_ratio**: Target BTC collateral value divided by total wallet value in USD: current BTC market value plus USD cash, excluding unrealized trading PnL. `0` keeps the account fully in USD; `1.0` targets fully-BTC collateral; values `>1` allow leveraged BTC collateral, accepting negative USD balances. Backtests initialize the BTC collateral position at the first active trading step, not during EMA warmup.
- **max_usd_debt_to_wallet_value_ratio**: Optional USD debt divided by the same total wallet value, enforced when topping up BTC. `null` (default) or a nonpositive value leaves top-up debt uncapped. A positive value such as `0.6` limits additional BTC purchases using `max(-USD cash, 0) ÷ total wallet value`; the initial collateral allocation still follows the target ratio.
### Suite Scenarios

Suite configuration uses a flattened structure directly under `backtest`:

- **backtest.suite_enabled**: Master switch for suite runs (`--suite [y/n]` overrides it at runtime). Default `false` in the canonical schema and example config.
- **backtest.scenarios**: List of scenario dicts. Supported per-scenario keys:
  - `label`: Directory name under `backtests/suite_runs/<timestamp>/`.
  - `start_date`, `end_date`: Override the global date window.
  - `coins`, `ignored_coins`: Restrict or skip symbols.
  - `exchanges`: Exchanges that can contribute data to this scenario. Scenario-only exchanges are added to the suite preparation set before the run starts.
  - `coin_sources`: Scenario-specific overrides for `coin_sources`.
  - `overrides`: Arbitrary config path overrides (e.g., `{"bot.long.risk.total_wallet_exposure_limit_ratio": 2}`).
- **backtest.reducer**: Dict of metric-specific reduction modes (default `mean`). Keys fall back to the `default` entry if unspecified.

`reducer` is the canonical field name for suite reduction in `backtest`, `optimize.scoring`, and
`optimize.limits`. Final v9 configs use `reducer` and `metric` explicitly; normal loading rejects
retired structural aliases such as `aggregate`, `stat`, `scenario_stat`, and limit `field`.
The explicit released-v8 converter normalizes supported historical spellings and reports the
changes; conflicting values are rejected.

See [Suite Examples](suite_examples.md) for practical examples and suggested usage.

Example per-metric aggregation:

```json
"backtest": {
  "reducer": {
    "default": "mean",
    "cagr_fraction_strategy_equity": "median",
    "sharpe_ratio_strategy_equity": "std",
    "drawdown_max_fraction_strategy_equity": "max"
  }
}
```

## Logging

- **level**: Controls global verbosity for Passivbot and tooling.
  - Accepted values: `0` (warnings), `1` (info), `2` (debug), `3` (trace).
  - The CLI flag `--log-level` on `passivbot live` and `passivbot backtest` overrides the configured value for a single run. It accepts `warning`, `info`, `debug`, `trace`, or `0-3`.
  - Components such as the CandlestickManager inherit this level, so EMA warm-up and candle maintenance logs follow the same verbosity.
- **persist_to_file**: When `true`, `passivbot live` also writes the console log stream to a timestamped file on disk and refreshes `logs/{user}.log` as a stable alias to the current run. On Windows without symlink privileges, this alias is a text pointer containing the absolute path to the current run log; Passivbot's monitor tooling follows it automatically. The canonical default is `true`, so live runs write to `logs/` unless you disable it explicitly. In this first integrated version, backtest/optimize still use console logging unless you wrap them externally.
- **dir**: Directory used for persisted live log files and the stable current-run alias when `persist_to_file` is enabled. Default `logs`.
- **rotation**: Enables rotating live log files instead of appending to one file per process. Default `true`.
- **max_bytes_mib**: Maximum size in mebibytes (MiB) for each live log file before rotation. Used only when `rotation = true`. Default `10`.
- **backup_count**: Number of rotated backup files to keep when rotation is enabled. Default `5`.
- **memory_snapshot_interval_minutes**: Interval between `_log_memory_snapshot` telemetry entries (RSS, cache footprint, asyncio task counts). Default `30`; lower values surface leaks sooner, higher values reduce noise.
- **volume_refresh_info_threshold_seconds**: Minimum duration a bulk volume-EMA refresh must take before it is promoted to an INFO log. Runs that finish faster emit only DEBUG output (when debug logging is enabled). Set `0` to log every refresh at INFO.
- **logging.forager_no_entries_warning_minutes**: Time in minutes before warning about a side
  with free slots and candidates but no working initial entry or newly opened position.
  If all selected candidates are in cooldown, the timer resets. Defaults to `15`. Set it to `0`
  to disable the warning.

## Monitor

The monitor publisher writes a read-only dashboard data root to disk when enabled.

- **enabled**: Master switch for monitor publication. Default `true`.
- **root_dir**: Base directory for monitor output. Per-bot data is written under `root_dir/{exchange}/{user}`.
- **snapshot_interval_seconds**: Best-effort minimum interval between `state.latest.json` writes.
- **checkpoint_interval_minutes**: Interval between compressed checkpoint snapshots. Set `0` to disable checkpoints.
- **event_rotation_mib**: Rotate `events/current.ndjson` and each `history/*.current.ndjson` stream after it exceeds this size in mebibytes (MiB).
- **event_rotation_minutes**: Rotate `events/current.ndjson` and each `history/*.current.ndjson` stream after this elapsed time even if size threshold is not reached.
- **retain_days**: Age-based retention for rotated event/history/checkpoint files.
- **max_total_bytes**: Retention target in bytes for each bot's monitor directory. Pruning removes older
  rotated event, history, and checkpoint files. Protected current files may leave the root
  above the target.
- **retain_price_ticks**, **retain_candles**, **retain_fills**: Enable or disable the current history streams for price ticks, completed candles, and normalized fills.
- **compress_rotated_segments**: If `true`, gzip rotated event and history segments and checkpoints.
- **price_tick_min_interval_milliseconds**: Minimum per-symbol interval for emitting `history/price_ticks.current.ndjson` entries.
- **emit_completed_candles**: Enable or disable completed 1m/1h candle history publication.
- **include_raw_fill_payloads**: If `true`, include exchange/raw fill payloads alongside the normalized fill history payload.

See [monitor.md](monitor.md) for current output files and event kinds.

## Bot Settings

### Inherited Defaults and Portfolio Policy

`bot.global` supplies defaults for registered inheritable directional settings, including
`strategy.<strategy_kind>.*`, risk, selection, universe filters and local HSL/unstuck
parameters. `bot.long` and `bot.short` contain optional overrides. Resolution follows
schema defaults → authored global defaults → explicit side values → eligible coin overrides.
Absent and empty side objects are equivalent. Side activation is the exception to inheritance:
each side must be enabled explicitly. One portfolio strategy kind applies to both sides.

Inheritance is per leaf. Explicit `false`, `0`, `[]` and values equal to the current common
value remain side pins; lists replace rather than merge. Null handling is field-specific:
side `approved_coins: null` inherits, while `ignored_coins: null` clears the ignore list.
Unknown fields are rejected. Runtime/scenario object replacements still obey their complete-object
validation contracts, including normalized score-weight groups.

`bot.portfolio` owns strategy selection, hedge mode, execution, warmup, portfolio HSL policy,
and the realized-loss policy. Unstuck and the loss gate share one account-wide realized
drawdown and decay span. Directional unstuck settings can inherit from `bot.global.risk.unstuck`.

For example, this authored config enables long with a common profile:

```json
{
  "config_version": "v9.0.0",
  "bot": {
    "portfolio": {"strategy_kind": "trailing_martingale", "hedge_mode": true},
    "global": {
      "universe": {"approved_coins": ["BTC", "ETH"]},
      "risk": {"max_positions": 2, "total_wallet_exposure_limit_ratio": 1.0},
      "strategy": {"trailing_martingale": {"entry": {
        "ema_span_0_minutes": 60.0, "ema_span_1_minutes": 240.0
      }}}
    },
    "long": {"enabled": true},
    "short": {"enabled": false}
  }
}
```

Setting `short.enabled` to `true` gives it the same profile. Hedge/one-way behavior also depends
on portfolio policy and venue support. Exposure and position limits remain **per side**: enabling
both does not divide one account-wide budget. Either side object may be omitted when that side
should remain disabled. Schema defaults use the shared numerical starter profile.
Omitted activation flags default to false independently for each side.

For authored profiles, use `global` when the same base settings are intended for reuse across
directions, with side blocks containing activation and intentional differences. Keep a profile
under `long` or `short` when those settings belong specifically to that direction. Both layouts
are valid for a one-sided config: enabling the other side later inherits the common profile in
the first layout and schema/global defaults in the second. Moving values between these scopes
changes which future edits and global optimizer bounds affect a side; it is an explicit
refactoring rather than redundant-value removal. See the optional
[config refactoring flags](tools.md#optional-directional-refactoring).

### Side Activation

`bot.long.enabled` and `bot.short.enabled` are strict booleans, each defaulting to `false`.
Only an explicit `true` enables that side. Omitted flags and absent or empty side objects
leave the corresponding side disabled, while its other parameters still inherit normally.
There is no shared activation switch: `bot.global.enabled` is rejected with an error directing
you to the two side flags. Other nested feature switches, such as `bot.global.risk.unstuck.enabled`,
remain inheritable. Enable the intended sides explicitly before live trading, backtesting or
optimization. A config with both sides disabled remains valid for managing existing positions.

`enabled=false` forbids initial entries and DCA, including forced-normal and
always-include selection. Positive exposure capacity, position capacity, approvals,
readiness and risk gates are still required when enabled. Zero capacity does not
rewrite the activation flag. The flag is fixed policy, not an optimizer gene, and
cannot be overridden per coin. Fixed runtime and scenario declarations retain
their normal precedence; numeric search bounds cannot enable a disabled side.

Disabling a side does not imply panic or manual mode. Held closes and protection
continue under their existing operational, sizing and risk gates; a zero sizing
allocation can still produce no ordinary close. Bot-managed normal/graceful-stop
entry orders are reconciled away. Explicit manual and ordinary take-profit-only
modes retain their standing-order ownership; the activation flag does not authorize
cancelling operator-owned orders. Genuine removal from the approved universe still
uses `live.modes.disapproved_position`.

Compact and resolved-source exports retain explicit pins and omission. Expanded inspection
shows effective values and their sources separately; it does not turn inherited values into pins.
Released-v8 migration by default reports both sides as enabled while preserving frozen old
parameters, capacities, modes and search ranges. Zero capacity still prevents entries,
but no longer implicitly suppresses held-position management through manual mode.

### Equity Hard Stop Loss

Local HSL settings inherit from `bot.global.risk.hsl`, with optional `bot.long.risk.hsl` and
`bot.short.risk.hsl` pins for coin/position_side modes,
and explicit `bot.portfolio.risk.hsl` for portfolio mode. Supported leaves are `enabled`,
`drawdown_threshold_fraction`, `drawdown_fraction_ema_span_minutes`, `memory_ema_span_minutes`,
`cooldown_after_red_minutes`, and `panic_close_order_type`. Coin scope also supports
`scale_budget_with_excess_allowance`.
HSL has one implementation; obsolete engine selectors are not runtime options. See the
[configuration migration rules](#hsl-configuration) before using older settings.

`bot.portfolio.risk.hsl.scope` selects `coin` (default), `position_side`, or `portfolio` signal construction.

For parameter definitions, RED handling, cooldown/restart rules, per-coin overrides, and
backtest behavior, see [Equity Hard Stop Loss](equity_hard_stop_loss.md) and the
[HSL reference](equity_hard_stop_loss_reference.md). The [metrics reference](metrics.md)
describes HSL analysis outputs. These focused guides are the maintained reference for HSL
behavior.

### General Parameters for Long and Short

- **strategy.trailing_martingale.entry.ema_span_0_minutes**, **entry.ema_span_1_minutes**:
  - Spans are given in minutes.
  - Formula: `next_EMA = prev_EMA * (1 - alpha) + new_val * alpha`. For a base candle interval
    of `c` minutes, `alpha = min(1, 2 / (span_minutes / c + 1))`; live price candles use `c = 1`.
  - An additional EMA span is calculated as `(ema_span_0_minutes * ema_span_1_minutes)**0.5`.
  - The three EMAs form an upper and lower EMA band:
    - `ema_band_lower = min(emas)`
    - `ema_band_upper = max(emas)`
  - These bands govern entry gating, forager entry readiness, and one-way entry arbitration.
  - Auto-unstuck uses its own `unstuck.ema_span_0_minutes` and `unstuck.ema_span_1_minutes`; ordinary trailing-martingale closes do not use the entry price band.
  - Final v9 loading requires these entry paths. The explicit released-v8 converter moves old
    strategy-root spans into `entry` and rejects conflicting authored values.
- **max_positions**: Maximum number of positions to open. `0` prevents entries without changing `enabled` or held-position operational modes.
- **total_wallet_exposure_limit_ratio**: Maximum exposure allowed.
  - Example: `total_wallet_exposure_limit_ratio = 0.75` means 75% of (unleveraged) wallet balance is used.
  - Example: `total_wallet_exposure_limit_ratio = 1.6` means 160% of (unleveraged) wallet balance is used.
  - Live denominator is fixed: `wallet_exposure_limit_ratio = total_wallet_exposure_limit_ratio / max_positions`.
  - Backtest denominator is controlled by `backtest.dynamic_wel_by_tradability`.
  - See more: `docs/risk_management.md`.

### EMA-Anchor Exposure Coefficients

`strategy.ema_anchor.entry_qty_exposure_coefficient` scales additional entry quantity by
`max(1, 1 + same_side_exposure_ratio * coefficient)`. The ratio uses signed position exposure
at the order-book midpoint divided by the effective per-position exposure limit. This sizing
adjustment uses `max(0, signed_ratio)` for long and `max(0, -signed_ratio)` for short.

`strategy.ema_anchor.inventory_offset_exposure_coefficient` multiplies that signed exposure
ratio without the same-side clamp. The resulting price fraction is subtracted from both bid
and ask EMA anchor factors. Exchange rounding, sizing floors, and exposure caps still apply.

### Trailing Martingale Entries

The retained strategy kinds are `trailing_martingale` and `ema_anchor`.
Trailing Martingale uses threshold/retracement fields: with retracement disabled the threshold
acts as recursive DCA spacing; with retracement enabled it is the required excursion before
confirmation. The v7 strategy and its dedicated migration command have been removed.
Released v8 inputs require the [explicit v9 converter](v8_to_v9_migration.md).

- **strategy.trailing_martingale.entry.reentry_qty_multiplier**:
  - Additional re-entry quantity starts from absolute current position size times this multiplier, before minimum/initial sizing floors, exchange rounding, and exposure caps.
  - Example: Absolute position size `1.4` and multiplier `0.9` give `1.4 * 0.9 = 1.26` before those safeguards; multiplier `1.0` adds the current position quantity.
- **strategy.trailing_martingale.entry.threshold_base**:
  - Re-entry threshold from the current position price.
  - If entry retracement is disabled:
    - `next_reentry_price_long = pos_price * (1 - effective_threshold)`
    - `next_reentry_price_short = pos_price * (1 + effective_threshold)`
  - If entry retracement is enabled, price must first move at least this far in the favorable direction before the retracement condition may place an order.
- **strategy.trailing_martingale.entry.threshold_exposure_ratio_slope**, **threshold_log_range_1h_slope**, **threshold_log_range_1m_slope**:
  - Entry threshold is widened additively:
    - `effective_threshold = threshold_base + max(0, we_ratio * threshold_exposure_ratio_slope + log_range_1h * threshold_log_range_1h_slope + log_range_1m * threshold_log_range_1m_slope)`
  - `we_ratio = wallet_exposure / effective_wallet_exposure_limit_ratio`.
  - Positive slopes add price distance as exposure or log range rises.
- **strategy.trailing_martingale.entry.retracement_base**:
  - Base entry retracement fraction.
  - When `effective_retracement <= 0.0`, trailing confirmation is disabled and entries are passive recursive limit orders.
  - When `effective_retracement > 0.0` (including `retracement_base == 0.0` with a positive slope), the bot waits for a favorable excursion past the threshold and then for a pullback by the effective retracement before placing the entry.
- **strategy.trailing_martingale.entry.retracement_exposure_ratio_slope**, **retracement_log_range_1h_slope**, **retracement_log_range_1m_slope**:
  - Entry retracement is widened additively with the same `base + max(0, ...)` form as entry threshold.
- **strategy.trailing_martingale.log_range_ema_span_1h_candles**, **log_range_ema_span_minutes**:
  - Volatility is the true bias-corrected EMA (`num / den` starting from `0 / 0`) of per-candle log range `ln(high / low)` on 1h and 1m candles.
  - The hourly horizon is a floating count of calendar-hour candle samples. The minute horizon
    is converted to base-candle periods when backtests aggregate their input candles.
  - A log-range slope of `0` disables that horizon for the affected threshold or retracement.
  - Known limitation: when `candle_interval_minutes > 1`, the 1m log-range EMA tracks base-candle ranges rather than 1m ranges; compare runs only at the same candle interval.
- **strategy.trailing_martingale.entry.initial_ema_distance_fraction**:
  - Offset from lower/upper EMA band.
  - Long initial entries use the lower EMA band times `1 - initial_ema_distance_fraction`.
  - Short initial entries use the upper EMA band times `1 + initial_ema_distance_fraction`.
  - See `ema_span_0_minutes`/`ema_span_1_minutes`.
- **strategy.trailing_martingale.entry.ema_gate_mode**:
  - Fixed enum, not optimized. Allowed values are `disabled`, `all`, `initial`, and `reentry`.
  - `initial` is the default: normal initial and partial initial entries are EMA-gated; re-entries are not.
  - `disabled` places initial/partial-initial entries at best bid/ask and leaves re-entries to normal threshold/retracement logic.
  - `all` gates initial, partial-initial, and re-entry orders. `reentry` gates re-entries only.
  - In one-way mode, when both sides are flat and otherwise eligible, EMA bands are still required for the long-vs-short tie-break even if entry EMA gating is disabled.
- **strategy.trailing_martingale.entry.initial_qty_fraction**:
  - `initial_entry_cost = balance * wallet_exposure_limit_ratio * initial_qty_fraction`
  - This is the initial sizing fraction used by min-effective-cost checks when
    `bot.portfolio.strategy_kind = "trailing_martingale"`.

### Trailing Martingale Closes

Close threshold/retracement mirrors entries, but close threshold is additive so it can intentionally move through break-even or negative markup as wallet exposure rises.

- **strategy.trailing_martingale.close.qty_fraction**:
  - Fraction of the budget-derived full position at the position entry price, plus any over-budget remainder; rounding, minimums and the actual position cap still apply.
  - When close retracement is disabled and the close threshold does not depend on wallet exposure, recursive closes collapse to the same price. Rust intentionally emits one full-position close in that case because multiple same-price slices are redundant.
  - When close threshold depends on wallet exposure, `qty_fraction` controls the recursive ladder: each synthetic close fill lowers `we_ratio`, then the next close is recomputed.
- **strategy.trailing_martingale.close.threshold_base**:
  - Base close distance from position price.
  - With retracement disabled, this acts as the resting close markup:
    - `close_price_long = pos_price * (1 + effective_threshold)`
    - `close_price_short = pos_price * (1 - effective_threshold)`
  - With retracement enabled, this is the first trailing condition: market price must first reach the threshold before retracement can trigger the close.
- **strategy.trailing_martingale.close.threshold_exposure_ratio_slope**:
  - Close threshold is adjusted additively and remains signed and unclamped:
    - `effective_threshold = threshold_base + we_ratio * threshold_exposure_ratio_slope + log_range_1h * threshold_log_range_1h_slope + log_range_1m * threshold_log_range_1m_slope`
  - Negative values make closes more eager as position exposure grows, including break-even or negative-markup closes.
  - Positive values make closes less eager as exposure grows.
- **strategy.trailing_martingale.close.threshold_log_range_1h_slope**, **threshold_log_range_1m_slope**:
  - Positive values shift close thresholds farther from position price during volatile periods.
- **strategy.trailing_martingale.close.retracement_base**:
  - Base close retracement fraction.
  - When `effective_retracement <= 0.0`, close trailing is disabled and closes are resting limit orders.
  - When `effective_retracement > 0.0` (including `retracement_base == 0.0` with a positive slope), the bot waits for price to reach the close threshold and then retrace by the effective retracement.
- **strategy.trailing_martingale.close.retracement_log_range_1h_slope**, **retracement_log_range_1m_slope**:
  - Close retracement is widened additively by log range only: `retracement_base + max(0, log_range_1h * retracement_log_range_1h_slope + log_range_1m * retracement_log_range_1m_slope)`. There is intentionally no close retracement wallet-exposure slope.

The v9 `trailing_martingale` schema is a clean break from the v7 `trailing_grid` schema. Removed concepts include `entry_trailing_grid_ratio`, `close_trailing_grid_ratio`, `close_grid_markup_start`, and `close_grid_markup_end`. The old `markup_start`/`markup_end` linear TP grid is not part of `trailing_martingale` behavior; recursive closes are now driven by `close.threshold_*`, `close.retracement_*`, and `close.qty_fraction`. The v7 compatibility strategy is removed.

### Unstuck Parameters

If a position is stuck, the bot can spend its realized-loss allowance to reduce the position.
Auto-unstuck uses `bot.<side>.risk.unstuck`. When the controller is enabled,
an eligible held position must exceed the exposure trigger and have positive
unstuck allowance. The optional EMA check tests the configured band using
floating-point minute spans and `ema_distance_fraction`. It leaves the close
quote and order type to the existing execution policy.

- **loss_allowance_fraction** multiplies applicable TWEL. With raw balance `B`,
  shared remembered drawdown `D`, and the scaled fraction `p`, the remaining
  allowance is `max(0, p * (B + D) - D)`. Per-coin overrides can pin the fraction.
  The resulting allowance still uses the shared account memory.
- **exposure_trigger_ratio** is the strict eligibility threshold and the minimum
  projected post-fill exposure for an unstuck proposal. Sizing includes net
  realized PnL and the resulting balance. Rust rounds down to the exposure
  bound and skips orders when even the minimum size would breach it.
- **ema_gating_enabled** controls EMA readiness and the price-band check.
  When false, allowance, exposure, market readiness and order sizing still apply.

Rust evaluates protective reducers at their admissible quantities and selects
at most one per position, then reserves position capacity for that reducer
before sizing regular closes. Panic remains exclusive. Lossy candidates share
the available account allowance across sides when the loss gate is enabled.

### Filter Parameters

Forager ranks eligible candidates using volume, EMA readiness, log range and RMS directionality.
The old volume-drop filter is removed; volume continues to contribute through its configured weight.

- **forager.log_range_ema_span_minutes / forager.volume_ema_span_minutes**: Floating-point spans in minutes for the log-range and quote-volume EMAs used by forager mode.
  - The log-range component is the EMA of `ln(high / low)` from completed candles.
  - These spans control the raw inputs to forager ranking; they are separate from strategy log-range spans such as `log_range_ema_span_1h_candles` and `offset_log_range_ema_span_1h_candles`.
- **forager.score_weights**: Final weighted forager ranking weights.
  - Required keys: `volume`, `ema_readiness`, `log_range`, `rms_directionality`.
  - The starter uses a positive RMS directionality weight, which requires completed one-minute
    candles when ranking uses that input.
  - Positive weights are relative and normalized to unit sum before use.
  - If all weights are `0.0`, Passivbot normalizes them to EMA-readiness-only ranking.
  - `ema_readiness` ranks by distance to the actual offset initial-entry threshold, not raw EMA bands.

See [docs/forager.md](forager.md) for a full description of motivation, ranking rules, caveats, and usage examples.

## Coin Overrides
- **coin_overrides**:
  - Specify full or partial configs for individual coins, overriding values from the master config.
  - Format: `{"COIN1": overrides1, "COIN2": overrides2}`.
  - Whole or lean configs may be loaded with `override_config_path`. Only explicitly authored eligible global/side leaves are projected into that coin patch; missing file defaults do not become coin pins. Global defaults in a referenced file do not grant new override permissions. Inline coin patches remain side-scoped. This may be a full path or a filename for an alternate config file in the same directory as the master config file.
  - Specific override parameters take precedence over override parameters loaded from an external config.
  - Only a subset of config parameters are eligible for overriding master config:
    - `config.bot.long/short.strategy.trailing_martingale`:
      ```text
      entry.ema_span_0_minutes
      entry.ema_span_1_minutes
      entry.reentry_qty_multiplier
      entry.initial_qty_fraction
      entry.initial_ema_distance_fraction
      entry.threshold_base
      entry.threshold_exposure_ratio_slope
      entry.threshold_log_range_1h_slope
      entry.threshold_log_range_1m_slope
      entry.retracement_base
      entry.retracement_exposure_ratio_slope
      entry.retracement_log_range_1h_slope
      entry.retracement_log_range_1m_slope
      entry.ema_gate_mode
      log_range_ema_span_1h_candles
      log_range_ema_span_minutes
      close.qty_fraction
      close.threshold_base
      close.threshold_exposure_ratio_slope
      close.threshold_log_range_1h_slope
      close.threshold_log_range_1m_slope
      close.retracement_base
      close.retracement_log_range_1h_slope
      close.retracement_log_range_1m_slope
      ```
    - `config.bot.long/short.strategy.ema_anchor`:
      ```text
      base_qty_fraction
      ema_span_0_minutes
      ema_span_1_minutes
      entry_qty_exposure_coefficient
      offset_base
      offset_log_range_ema_span_minutes
      offset_log_range_1m_slope
      offset_log_range_ema_span_1h_candles
      offset_log_range_1h_slope
      inventory_offset_exposure_coefficient
      ```
    - `config.bot.long/short` shared fields:
      ```text
      entry_cooldown.base_duration_minutes
      entry_cooldown.max_duration_minutes
      entry_cooldown.min_duration_minutes
      entry_cooldown.weights_minutes.adverse_directionality
      entry_cooldown.weights_minutes.exposure_ratio
      risk.hsl.cooldown_after_red_minutes
      risk.hsl.drawdown_fraction_ema_span_minutes
      risk.hsl.drawdown_threshold_fraction
      risk.hsl.enabled
      risk.hsl.memory_ema_span_minutes
      risk.hsl.panic_close_order_type
      risk.hsl.scale_budget_with_excess_allowance
      risk.position_exposure_enforcer.enabled
      risk.position_exposure_enforcer.threshold_ratio
      risk.unstuck.ema_distance_fraction
      risk.unstuck.ema_gating_enabled
      risk.unstuck.ema_span_0_minutes
      risk.unstuck.ema_span_1_minutes
      risk.unstuck.enabled
      risk.unstuck.exposure_trigger_ratio
      risk.unstuck.loss_allowance_fraction
      risk.we_excess_allowance_fraction
      wallet_exposure_limit_ratio
      ```
      The `risk.hsl.*` entries are eligible only when the main config's global
      `bot.portfolio.risk.hsl.scope` is `"coin"`. Set the signal scope on the main config.
    - `config.live`:
    ```
    [live.modes.long, live.modes.short, live.account.leverage]
    ```
  - Examples:
    - `{"COIN1": {"override_config_path": "path/to/override_config.json"}}` -- Loads the required file and applies all explicitly present eligible parameters from it for COIN1
    - `{"COIN2": {"override_config_path": "path/to/other_override_config.json", "bot": {"long": {"strategy": {"trailing_martingale": {"close": {"threshold_base": 0.005}}}}}}}` -- Will attempt to load `"path/to/other_override_config.json"` first, and apply the given close threshold override after.
    - `{"COIN3": {"bot": {"short": {"strategy": {"trailing_martingale": {"entry": {"initial_qty_fraction": 0.01}}}}}, "live": {"modes": {"long": "panic"}}}}` -- Will apply given overrides for COIN3.
- **live.modes.long** / **live.modes.short**:
  - Choices: `[n (normal), m (manual), gs (graceful_stop), t (tp_only), p (panic)]`.
    - **Normal mode**: Passivbot manages the position as normal.
    - **Manual mode**: Passivbot ignores the position.
    - **Graceful stop**: If there is a position, Passivbot manages it; otherwise, no new positions are opened.
    - **Take Profit Only mode**: Passivbot only manages closing orders.
    - **Panic mode**: Passivbot closes the position immediately.

## Shared Bot Policy

Behavior shared by live trading, backtests and optimization belongs in `bot`.
`bot.global` supplies inherited directional defaults; `bot.portfolio` owns account-wide policy;
`bot.long` and `bot.short` optionally pin individual fields. `live` contains operational
execution, exchange I/O and startup settings.

### Universe and selection

- **bot.global.universe.approved_coins**: A shared coin list, `"all"`, or a reloadable file
  containing one common list (JSON/HJSON or comma/newline-separated text).
  Directional objects in a shared file are rejected; use explicit
  side sources for existing directional-list files. An unused shared source is not read by entry
  eligibility when both sides have explicit replacements.
- **bot.<side>.universe.approved_coins**: Omission or `null` inherits the shared source. An
  explicit list, `"all"`, or file replaces it completely; `[]` approves no entries. Lists are
  never merged. An explicit list stays pinned even if it equals the shared list today.
  Shared omission means `[]`; global `null` is invalid. An omitted side inherits these parameters
  but remains disabled until its own `enabled` flag is explicitly true.
  Refresh rereads files and blocks affected new-entry eligibility when a source is unavailable;
  independent pinned sides and protective position management retain their existing policies.

- **bot.global.universe.ignored_coins**: A common coin list or external coin-list file.
  Side omission inherits it; a side list/file replaces it, and side `null` or `[]` clears it.
  Global `null` also clears to an empty list. The side's tradable universe is its approved
  coins minus ignored coins, subject to age/market checks.
- **bot.<side>.forager.always_include**: Ordered, deduplicated coin/market identifiers that
  remain selected by Forager. They must still pass approval, ignored-coin, minimum-age,
  market-availability, risk, HSL and operational mode checks. This list does not add coins to
  the approved universe and does not override a live forced mode.

Coin lists contain literal identifiers, including singleton lists. Use explicit file syntax such as
`"./coinlist"`, `"coins.json"`, or an absolute path when wrapping a file reference in a singleton
list. A bare scalar string may select an existing file during initial preparation; otherwise it
becomes a literal token list. Later file creation cannot reinterpret those prepared tokens.
Initial file selection checks the config directory before project/CWD and legacy-alias fallbacks.
Prepared configurations retain the selected absolute location, including an unavailable explicit
reference's intended location; refresh or re-preparation cannot switch to a fallback file later.
Lossless format mode keeps the authored spelling. The released-v8 converter also anchors historical
singleton-list file bindings explicitly.

The `--symbols`/`-s` and `--ignored-coins`/`-ic` conveniences accept JSON/HJSON objects containing
only `long`/`short` keys; side-specific flags win in the same command. Canonical source paths keep
their literal rules.

```json
"bot": {
    "global": {"universe": {"approved_coins": ["BTC", "ETH"]}},
    "long": {"universe": {"approved_coins": null, "ignored_coins": []}},
    "short": {"universe": {"approved_coins": "all", "ignored_coins": ["BTC"]}}
}
```

CLI `--symbols`/`-s` and `--ignored-coins`/`-ic` deliberately set both side sources.
Use `--bot.long.universe.approved_coins BTC,ETH` or the corresponding short/ignored path to
change one side. A per-side option takes precedence over a both-side convenience in the same
command. Retired `--live...` policy paths are rejected. Setting only
`--bot.global.universe.approved_coins` changes inheriting sides and preserves explicit side pins.
A side flag accepts `null` to resume inheritance. Both-side convenience flags replace both sides;
they are not aliases for the shared source. Convenience and global source flags reject `null`,
including null directional values. Use an empty CLI value for no coins, a concrete list/file,
or an explicit side approved-source flag to resume inheritance.

Compact and full exports preserve source bindings and explicit side pins. Resolved export inlines
local files while retaining side `null` inheritance. Semantic exports moved to another directory
rebase retained source references; `--mode format` only formats the original JSON values.
Prepared optimizer datasets separately freeze effective per-side memberships for replay. Their
identity includes those memberships; changing a source file requires fresh data preparation,
rather than changing an already prepared search's eligibility midway through execution.
Suite scenarios retain those effective prepared approvals when no approval source is replaced.
Changing an ignored source may exclude more members; clearing it cannot reconstruct a previously
excluded approval or acquire another scenario's preloaded coins. Wider eligibility requires an
explicit scenario coin/approval replacement and preparation of that context. Source bindings
remain reloadable policy in saved configs, separately from the frozen execution membership.
An explicit source assignment replaces authority even when equal to its previous value. In a new
scenario context it resolves that source again; an unavailable explicitly rebound file fails,
while untouched prepared files are not reopened. Independent side pins do not read an unused
shared source.


- **bot.<side>.universe.minimum_coin_age_days**: Initial-entry age gate for that side in every
  live, backtest and optimizer selection mode, including static lists and forced-normal selection.
  Default `60.0`; any finite nonnegative fractional number of days is allowed. `0.0` disables
  the gate. Age follows the earliest verified price observation for the same asset across venues,
  including reviewed migrations. Pre-launch prices are excluded. A positive threshold requires known
  inception and admits the side when elapsed time is at least the threshold. Unknown or future
  inception remains ineligible. Held-position DCA, exits and protection use their existing gates. Pre-eligibility history may warm indicators;
  there is no added age-plus-warmup waiting period. This is fixed policy, outside optimizer bounds
  and coin overrides; fixed runtime and scenario overrides can set either side independently.
  Automatic shared-data caches retry missing inception facts when any assigned scenario needs
  a positive gate, including a dormant side that an optimizer candidate can activate. This
  acquisition requirement leaves the configured ages unchanged. Automatic caches can refresh age
  metadata while reusing candle arrays. Explicit dataset overrides remain immutable. Older
  inception metadata in an override is unresolved under the current policy.
  Live acquisition requests only approved markets on enabled sides with positive ages. Automatic
  cache rebuilds retain verified known inception for the same market when a fresh lookup is
  unresolved; a fresh positive fact corrects an existing positive fact on publication, even
  when the cached candles already cover warmup. Metadata is checked before large cache arrays load,
  and unused combined suite datasets do not inherit individual scenarios' fact requirements.
  A zero-age context may still reuse a sufficient cache with unknown inception without refreshing
  that unused fact; it does not force a rebuild merely because a new fact is available.

- **bot.global.forager.score_hysteresis_margin**: Inherited absolute normalized-score margin for forager incumbent selection; either side may override it. Default is `0.02`, meaning an already-selected flat forager coin is kept if a challenger beats it by no more than 2.0 percentage points of final forager score. Applies to live, backtest, and optimizer.

### Strategy, execution and warmup

- **bot.portfolio.strategy_kind**: Selects the active strategy subtree on both sides.

- **bot.portfolio.hedge_mode**: Requests simultaneous long and short positions on the same coin when the exchange supports it. Effective behavior is `config.bot.portfolio.hedge_mode AND exchange_capability`; on one-way-only venues the live bot will still run one-way even if this is `true`.

- **bot.<side>.universe.filter_by_min_effective_cost**: Each side defaults to `true` and disallows flat initial entries where
  `balance * allowed_wallet_exposure_limit_ratio * strategy_initial_sizing_fraction < min_effective_cost`.
  For `trailing_martingale`, the sizing fraction is
  `bot.<side>.strategy.trailing_martingale.entry.initial_qty_fraction`; for `ema_anchor`, it is
  `bot.<side>.strategy.ema_anchor.base_qty_fraction`.
  - Example: If the exchange's effective minimum cost for a coin is `$5`, but the bot wants to make an order of `$2`, disallow an initial entry on that side. Set only the desired side to `false` to allow exchange-minimum-sized entries. Actual exchange minima and held-position management are unchanged. Selection and one-way arbitration apply each side's effective flag before choosing an entry. The nullable backtest override inherits both independently.

- **bot.portfolio.execution.market_orders_allowed**: When `true`, ordinary orders at
  or near the market can be promoted to market orders. The default `false` keeps ordinary
  orders as limits. HSL panic closes use the effective controller's `panic_close_order_type`
  independently. Live market orders execute as taker orders and may fill away from the
  reference price during fast moves or thin liquidity. Exchange adapter and CCXT slippage controls apply.

- **bot.portfolio.execution.market_order_near_touch_fraction**: Promotion threshold used
  when ordinary market orders are allowed. The reference price is the midpoint of the
  best bid and ask when both are valid. The default threshold is `0.001`. Live and
  backtest share the promotion rule. Execution price and slippage have separate controls.
  - Decision rules:
    - non-panic buy with `price >= market_price` => `market`
    - non-panic sell with `price <= market_price` => `market`
    - otherwise, if `abs(order_price_diff) <= market_order_near_touch_fraction` => `market`
    - otherwise => `limit`
    - panic closes use the configured HSL controller's `panic_close_order_type`
  - Ownership is `config.bot.portfolio.execution`. Backtests always inherit `bot.portfolio.execution.market_orders_allowed` and `bot.portfolio.execution.market_order_near_touch_fraction`; `config.backtest` does not accept overrides for either field.

- **bot.portfolio.warmup.max_minutes**: Cap on span-based historical warm-up for backtests and live warm-ups. Use `null` for no cap, or a positive finite number of minutes. Zero is rejected. Both modes round up only at the whole-minute acquisition boundary: `0.5` allows one minute and `5.5` allows six. Every positive cap, including an integer cap, is a maximum rather than a minimum request: a `3.25`-minute requirement acquires four candles under either a `5.5` or `60` cap. Uncapped background candidate refresh retains its default minimum window. The authored cap and EMA spans remain floats; live ranking readers use those fractional spans directly. Native hourly reads retain whole-hour alignment, and independently required RMS history is unchanged.

- **bot.portfolio.warmup.activation_span_fraction**: Controls the span-based warmup terms. Live history acquisition uses the deepest required indicator span times `1 + activation_span_fraction`; backtest warmup and trade activation use the span times `activation_span_fraction`. For example, `0.2` adds a 20% acquisition buffer in live mode (120% of the span), while the activation/backtest term is 20% of the span. These terms remain subject to `bot.portfolio.warmup.max_minutes` and other history requirements.

## Live Trading Settings

Operational controls use eight groups. Shared strategy and selection policy lives under
[`bot`](#shared-bot-policy).

| Group | Purpose |
|---|---|
| `live.account` | Account selection, balance presentation, leverage and margin mode |
| `live.api` | Endpoint, request and ticker acquisition settings |
| `live.candles` | Candle acquisition, retention and freshness |
| `live.startup` | Startup scheduling, phase budgets and risk-history acquisition |
| `live.fills` | Fill-history overlap and fee conversion |
| `live.execution` | Order submission, matching and replacement controls |
| `live.recovery` | Process recovery and temporary symbol suspension |
| `live.modes` | Root long/short mode and disapproved-position policy |

- **live.modes.disapproved_position**: Policy for existing positions on disapproved coins.
  `graceful_stop` keeps managing the current position and prevents reopening after flat;
  `manual` delegates management to the operator. Default is `graceful_stop`.
- **live.candles.enable_archive_candle_fetch**: Enables the archive-candle fallback path in live mode. Keep `false` unless you specifically want the live bot to supplement its local candle state from exchange archive endpoints.
- **live.candles.enable_forager_ws_candles**: Persists proven-final public 1m WebSocket candles for urgent symbols and flat forager candidates when the exchange supports CCXT Pro `watchOHLCV`. Up to 300 subscriptions prioritize held positions and resting orders, then other urgent symbols and flat forager candidates. The first nonempty snapshot of each watcher session only primes provenance. Changed values may correct an existing canonical timestamp, but extending canonical history requires fresh-successor proof, and persistence is read-verified before cache/EMA exposure. REST remains the complete fallback for startup basis, gaps, reconnect recovery, prolonged silence, and forced periodic integrity overlaps. WebSocket silence never proves a no-trade candle, and unstable streams cool down while REST maintenance continues. The lightweight reconciler handles runtime transitions into forager mode. Default is `true`. Set `false` to use REST-only candle maintenance. A zero `max_ohlcv_fetches_per_minute` disables this network path too.
- **live.execution.execution_delay_seconds**: Wait `x` seconds after executing to exchange.
- **live.recovery.exchange_symbol_unavailable_cooldown_hours**: RAM-only, per-symbol entry cooldown after a connector proves from an exact exchange-specific error code that API trading is temporarily unavailable for that symbol. Default is `6.0` hours; `0` disables the cooldown; the maximum is `876600` hours (100 years). Flat affected symbols are excluded from new planning, while held symbols retain close and panic management with normal entries suppressed. Expiry retries the symbol automatically, a repeated qualifying response starts a fresh cooldown, and restarting the bot deliberately clears all cooldowns so the symbol is tried immediately. WEEX currently classifies only structured error code `-1058`; other exchanges require their own exact, fixture-tested classifier before using this policy.
- **live.candles.max_memory_candles_per_symbol**: Maximum number of 1m candles retained in RAM per symbol. Older entries are trimmed once this cap is exceeded. Default is `200_000`.
- **live.candles.max_disk_candles_per_symbol_per_tf**: Maximum number of candles persisted on disk per symbol and timeframe. Oldest shards are pruned once the limit is hit (default `2_000_000`).
- **live.candles.candle_lock_timeout_seconds**: Seconds to wait when another process holds the CandlestickManager per-symbol candle fetch lock (default `10`). Increase when running many bots sharing the same cache directory to avoid spurious timeouts during slow API calls.
- **live.candles.inactive_coin_candle_ttl_minutes**: How long 1m candles for inactive symbols may stay in RAM before the live bot refreshes them. Lower values keep inactive symbols fresher at the cost of more network/disk churn.
- **live.modes.long**, **live.modes.short**: Force all coins long/short to a given mode, or use `null` (default) to leave the mode unforced. A per-coin `null` clears the root forced mode; omission inherits it. Empty strings are rejected. CLI `--live.modes.long null` clears the setting explicitly.
  - Modes: `normal` (`n`), `manual` (`m`), `graceful_stop` (`gs`, `graceful-stop`), `panic` (`p`), and `tp_only` (`t`, `tp`, `tp-only`). Mode inputs ignore case and surrounding whitespace; loader and editor validation accept the same spellings.
- **live.account.leverage**: Leverage set on the exchange. Default is `10`.
- **live.account.margin_mode_preference**: Preferred live margin mode when a symbol supports both cross and isolated.
  - `auto` / `auto_cross`: prefer cross when both modes are available.
  - `auto_isolated`: prefer isolated when both modes are available.
  - `cross`: require cross for new entries; isolated-only symbols are skipped for new entries but existing positions/orders remain manageable.
  - `isolated`: require isolated for new entries; cross-only symbols are skipped for new entries but existing positions/orders remain manageable.
  - If the exchange reports an already-open live position or open orders on a symbol, the live bot preserves that symbol's actual live margin mode for state management instead of forcing the configured preference mid-position.
  - Hyperliquid HIP-3 exception: isolated HIP-3 live trading is currently unsupported. Cross-capable HIP-3 markets are forced to cross for new entries, isolated-only HIP-3 markets are skipped for new entries, and existing isolated HIP-3 live state causes startup to fail loudly.
- **live.api.market_snapshot_ticker_strategy**: Selects the live market-snapshot ticker path. `auto` lets Passivbot choose the exchange-appropriate default, `bulk` requests one broad ticker snapshot when the exchange supports it, and `symbols` fetches tickers symbol by symbol.
- **live.api.custom_endpoints_path**: Optional live-config path to a custom endpoint override JSON file. Set to `null` to use the default auto-discovery behavior, set to a path such as `configs/custom_endpoints.json` to force that file, or set to `"none"` to disable endpoint overrides even if the default file exists. See [Running live](live.md#custom-exchange-endpoints).
- **live.candles.forager_ws_candle_rest_audit_minutes**: Maximum time a healthy WebSocket-advanced 1m tail (both active/held symbols and flat forager candidates) may defer its next periodic REST integrity audit. Default is `30`; accepted values are greater than `0` and at most `60`. Missing basis, internal gaps, WebSocket silence, and reconnect gaps use REST repair, and urgent active-symbol reads also allow a two-second grace poll for a newly finalized candle.
- **live.execution.order_match_tolerance_fraction**: Fractional relative tolerance used to match near-identical cancel/create pairs and avoid order churn. The accepted range is `0.0` through `0.01` inclusive (0% through 1%). Default is `0.0002`, meaning 0.02% relative price/quantity tolerance. When a newly proposed order is within this tolerance of an existing open order, Passivbot may keep the existing order instead of cancelling/replacing it. When realized PnL is unavailable and the configured loss cap temporarily drops to zero, a smaller resting strategy close can also stay at the exact price of a matching blocked proposal. The bot keeps at most one per proposal within the remaining position size. This exception never creates orders or applies to protective reducers.
- **live.execution.order_replacement_churn_gate_activation_count**: Account-wide connector-bound create-attempt count in the rolling window below which far churn-evidenced ordinary orders may still be placed. Default `10`; `0` disables only this economy deferral. Exact reconciliation and cancel-confirm-refresh-replan safety remain active. Market, risk-critical, and near-market creates never wait for economy capacity but still count. An admitted ordinary limit close for a confirmed uncovered position can bypass economy deferral. Bitunix requires a sole planned close in hedge mode.
- **live.execution.order_replacement_churn_gate_window_minutes**: Window for per-symbol Rust-ideal history and account-wide create-attempt accounting. Default `10.0` minutes. State is RAM-only and resets on bot restart.
- **live.execution.order_replacement_churn_gate_stability_minutes**: Minimum observed duration needed to prove sustained monotonic price or quantity drift, or repeated exclusive reappearance of the same semantic order cohort. Exclusive switching requires at least three appearances of the current cohort while every recurring cohort retains its ladder cardinality; its duration is fixed from the preceding appearance to the current run's start, while first appearance and first reappearance remain fail-open. A newest contiguous tight-match duration of the same length clears older evidence and its completed stable prefix becomes the symbol's observable switching-history boundary. Default `2.0` minutes.
- **live.execution.order_replacement_churn_gate_market_distance_fraction**: Final side-aware market-distance threshold inside which a current limit order is always exempt from churn-allowance waiting. Default `0.005` (0.5%). This never preserves a stale actual order or bypasses cancel-first sequencing.
  - Churn history uses `order_match_tolerance_fraction`; there is no wider churn-only tolerance.
    Normal loading rejects the retired `order_replacement_churn_gate_tracking_tolerance_pct`
    and `initial_entry_exec_max_market_dist_pct` fields.
  - The explicit released-v8 converter removes the retired tracking tolerance. A positive old
    distance becomes `order_replacement_churn_gate_market_distance_fraction`; a `null` or non-positive
    value becomes `order_replacement_churn_gate_activation_count = 0`. Conflicting authored
    values fail. The pre-v8 `pb_multi` root shape is unsupported.
- **live.execution.max_n_cancellations_per_batch**: Cancels up to `n` open orders per execution. Must be greater than `max_n_creations_per_batch` so the bot can make room before posting replacement orders. An entry blocking an uncovered close takes priority over unrelated reprices. When repricing the only resting strategy close without reducing coverage or spending loss headroom, the bot cancels a conflicting entry first. It checks the exchange and plans again before replacing the close.
- **live.execution.max_n_creations_per_batch**: Creates `n` new orders per execution. Must be lower than `max_n_cancellations_per_batch`.
- **live.recovery.max_n_restarts_per_day**: If the bot crashes, restart up to `n` times per day before stopping completely.


- **live.candles.max_active_candle_tail_gap_minutes**: Maximum open-ended 1m candle tail gap tolerated for active symbols before staged live planning blocks that symbol's trading-critical candle surface. Default is `10`. Within this bound, Passivbot projects provisional no-trade EMA inputs for close, quote-volume, and log-range without persisting synthetic candles or normal EMA cache entries. Real candles returned later always replace prior projections on the next read; bounded historical gaps still need real candles before and after before synthetic no-trade candles are replayed.
- **live.candles.max_ohlcv_fetches_per_minute**: Live OHLCV network budget for background forager candidate refresh. The default is `30`. Lower it to reduce REST pressure. Set it to `0` for cache-only candidate ranking and to disable the background candidate REST and WebSocket paths. Urgent active-symbol candle reads may still fetch remotely.
- **live.candles.max_forager_candle_staleness_minutes**: Optional cap on acceptable completed-candle staleness for broad forager-candidate ranking and refresh budgeting. `null` lets Passivbot derive the target from `max_ohlcv_fetches_per_minute` and candidate count, with `max_active_candle_tail_gap_minutes` as the minimum grace period so the refresh budget cannot make flat candidates nontradable earlier than active symbols. Setting an explicit positive value is an operator override and may shorten that grace period.
  - Within the cap, stale flat candidates remain rankable: close EMA readiness may use bounded flat-close projection, while quote-volume and log-range EMA inputs should carry forward the latest known values rather than append synthetic zero-volume or zero-range tails.
  - Beyond the cap, or without any prior feature basis, a candidate is unavailable for new forager entries until refreshed.
- **live.candles.max_forager_candle_refresh_seconds**: Wall-time cap for one best-effort broad forager-candidate candle refresh task. Default is `45`. When the cap is reached, Passivbot pauses the broad refresh and retries remaining stale candidates later; active position/open-order candle refreshes are not capped by this setting.
- **live.startup.defer_broad_candle_warmup**: If `true`, startup warms only trading-critical symbols first and catches up broad approved-coin candles in the background. Set `false` to block startup until broad candle warmup completes.
- **live.account.balance_override**: Optional numeric override for wallet balance used by the live bot (useful for dry-runs and debugging). When set, the bot will not fetch balance from the exchange. Can also be useful when using BTC collateral and you want to keep an effectively “fixed USD balance” for sizing, instead of having the USD-denominated balance fluctuate with the BTC/USD price.
- **live.account.balance_hysteresis_snap_fraction**: Relative change from the absolute previous hysteresis balance required to snap to a new balance. Set `0.0` to disable hysteresis. Snapped balance is used for sizing and entry-gating surfaces where hysteresis is intentional; raw balance remains the basis for exact exposure-repair surfaces such as WEL/TWEL auto-reduce. Values above roughly `0.05` can make near-boundary behavior less intuitive and are surfaced by `passivbot tool live-config-preflight`.
- **live.api.recv_window_milliseconds**: Millisecond tolerance for authenticated REST calls (default `5000`). Increase if your exchange intermittently rejects requests with `invalid request ... recv_window` errors due to clock drift.
- Candlestick management is handled by the CandlestickManager with on-disk caching and TTL-based refresh. Legacy settings `ohlcvs_1m_rolling_window_days` and `ohlcvs_1m_update_after_minutes` are no longer used.
- **live.fills.fills_recent_overlap_minutes**: Time overlap used for routine incremental live fill refreshes once the fill cache is warm. Default is `10.0`, which keeps ordinary minute-by-minute fill checks narrow to reduce private REST load.
- **live.fills.fills_confirmation_overlap_minutes**: Time overlap used when fills are explicitly required to confirm an account-critical state change, such as a suspected fill or pending staged confirmation. Default is `60.0`, preserving the wider safety window for confirmation refreshes. Failed or deferred confirmation attempts retain this window. A request received during a fetch keeps the wider overlap for the next incremental read, even if the earlier fetch finishes in the requested epoch. After confirmation, routine refreshes use `fills_recent_overlap_minutes` until another fills confirmation is requested.
- HSL uses its policy's `memory_ema_span_minutes` under `bot.<side>.risk.hsl`
  or `bot.portfolio.risk.hsl`. Unstuck and the loss gate share
  `bot.portfolio.risk.loss_realization.memory_ema_span_minutes`, which defaults
  to 85,511.137 minutes. Set 43,200 explicitly to retain the development gate's
  previous default decay. HSL smoothing uses `drawdown_fraction_ema_span_minutes`.
  All spans retain fractional minutes.
- **live.startup.risk_bootstrap_max_lookback_minutes**: Live-only reconstruction cap, default/maximum `129600.0` minutes (90 days). Live targets five slow spans and retains the required active cooldown horizon, capped here, with unknown/truncated history reported. Enabled cooldowns exceeding the cap fail live capability validation. This is acquisition policy, not exponential forgetting. Ordinary CPU/GPU backtesting advances forward without historical rescans.
- **position_exposure_enforcer.threshold_ratio**: Per-position multiplier that triggers the position exposure enforcer. When a bot-managed position’s exposure exceeds `wallet_exposure_limit_ratio * (1 + effective_we_excess_allowance_fraction) * position_exposure_enforcer.threshold_ratio`, the bot emits a reduce-only order to bring it back under control. Set <1.0 for continual trimming or `1.0` for a hard cap; use `position_exposure_enforcer.enabled = false` to disable.
- **entry_cooldown.base_duration_minutes**: Time-based cooldown after the last position-increasing fill for that coin+position_side. Full simultaneous entry ladders are emitted only when the effective cooldown is zero and entry retracement is disabled. Any positive value enforces a cooldown of that many minutes and limits staged position-adding entries to one order, including fractional values such as `0.05` for roughly three seconds. Backtests evaluate entries on one-minute steps, so any positive sub-minute cooldown prevents a same-minute replacement/add and effectively waits until the next backtest decision minute; live trading enforces the actual millisecond duration between intra-minute checks.
  This field may be overridden per coin+side as
  `coin_overrides.<coin>.bot.<side>.entry_cooldown.base_duration_minutes`.
  Normal loading requires this canonical path and rejects `risk.entry_cooldown_minutes`.
  The explicit released-v8 converter moves the old leaf and rejects conflicting authored values.
  Supported CLI spellings write the canonical destination. Optimizer bounds use
  `optimize.bounds.<side>.entry_cooldown.base_duration_minutes`; the internal optimizer key
  `long/short_risk_entry_cooldown_minutes` remains stable. In `fixed_params` and fine-tune
  matching, documented `risk` group selectors still include the original cooldown leaf;
  `entry_cooldown` selects the cooldown block. Authored fixed/runtime and scenario patches use
  literal full canonical paths.
  Optional additive exposure and adverse-RMS weights, a floor and a ceiling live in the same
  `entry_cooldown` block. See [adaptive entry cooldown](adaptive_entry_cooldown.md) for formulas,
  zero-base behavior, per-coin overrides, shared EMA span and GPU screening support.
- The total-exposure entry cap always applies. Bot-generated entries are blocked or cropped
  before projected snapped-balance TWE, including existing same-side positions, exceeds
  `min(total_wallet_exposure_limit_ratio, total_wallet_exposure_limit_ratio * total_exposure_enforcer.threshold_ratio)`.
- **total_exposure_enforcer.enabled**: Enables TWEL auto-reduce repair for already-over-target same-side exchange exposure. Manual and panic exposure counts toward the trigger, but only managed positions can receive TWEL auto-reduce orders. Disabling repair leaves the unconditional entry cap active.
- **total_exposure_enforcer.policy**: TWEL auto-reduce candidate policy. `reduce_overweight` trims managed positions whose WE is above `total_wallet_exposure_limit_ratio * total_exposure_enforcer.threshold_ratio / effective_n_positions`, where live `effective_n_positions` follows the current dynamic tradable-slot count and falls back to the current held-position count when no symbols are entry-eligible. `reduce_portfolio` can trim any managed open position on that side. Both policies prefer profitable/breakeven reductions before shallow adverse-loss reductions and stop once projected TWE reaches the repair target. Default: `reduce_overweight`.
- **total_exposure_enforcer.threshold_ratio**: Fraction of the configured `total_wallet_exposure_limit_ratio` used by the unconditional entry cap and TWEL auto-reduce. Values below `1.0` cap entries below raw TWEL; values above `1.0` keep the entry cap at raw TWEL while delaying auto-reduce until the thresholded repair target is exceeded.
- **risk.we_excess_allowance_fraction**: Per-symbol allowance above the configured wallet exposure limit that per-position logic tolerates before trimming. The effective allowance is capped at `max(0, total_wallet_exposure_limit_ratio / wallet_exposure_limit_ratio - 1)`, so it cannot expand a single symbol above the side's configured total exposure limit. Useful for smoothing reductions; leave at `0.0` for a hard cap.
- **bot.portfolio.risk.loss_realization.loss_gate.enabled** controls portfolio
  admission for lossy closes across both sides. Default `false`. Panic orders
  bypass admission, and their fills update realized memory.
- **bot.portfolio.risk.loss_realization.loss_gate.max_realized_drawdown_fraction**
  is required when enabled and must be finite in `[0, 1)` whenever authored.
  With raw balance `B`, shared drawdown `D`, and cap `r`, headroom is
  `max(0, r * (B + D) - D)`. Zero blocks lossy non-panic closes. With positive
  headroom, Rust can trim a proposed close to the first legal lot that reaches
  the allowance. One lot or a venue minimum can overshoot and exhaust the batch
  budget. See the [risk model](v9_risk_model.md).
- **live.fills.fallback_fee_fraction**: Fallback fee fraction of absolute quote notional used when a live fill has no usable quote-currency fee after reported-fee parsing and non-quote fee conversion. Default `0.0002` (0.02%). Set `0.0` to make the fallback fee exactly zero, so net realized PnL equals gross realized PnL for fallback-priced fills.
- **live.fills.max_abs_fee_fraction**: Absolute fee/notional sanity threshold for live fill accounting. Default `0.001` (0.1%). Reported or converted fees outside this range are replaced by `fallback_fee_fraction`. Replay checks retained fee amounts against the current limit. If a historical estimate still needs a conversion price that is unavailable, it keeps its stored amount and quality.
- **live.fills.fee_conversion_max_age_milliseconds**: Maximum timestamp distance allowed when using ticker data to convert a non-quote fee token to quote currency. Default `86400000` (24 hours).
- **live.startup.warmup_jitter_seconds**: Random startup delay spread applied before warm-up work begins. This helps multiple bots sharing one machine or cache avoid stampeding the same files and APIs at the same second.
- **live.startup.warmup_concurrency**: Concurrency cap for live warm-up tasks. `"auto"` (default) retains the context/exchange policy; a positive integer sets an explicit cap. Zero, null and booleans are rejected.
- **live.api.max_concurrent_api_requests**: Optional global live REST concurrency cap. Leave `null` to use exchange/default behavior; set an integer to throttle authenticated and public request fan-out more aggressively.
- **warmup_minutes**: Not a config key. This is a derived per-coin warm-up window computed internally from `bot.portfolio.warmup.activation_span_fraction`, indicator spans, and `bot.portfolio.warmup.max_minutes`.
- **live.execution.time_in_force**: Default is Good-Till-Cancelled.
- **live.account.user**: Fetch API key/secret from `api-keys.json`.

## Optimization Settings

### Bounds

When optimizing, parameter values are constrained within the lower and upper bounds. Bounds support an optional third element specifying a discrete step size for grid-based optimization.

Bounds mirror bot paths under `optimize.bounds`, with scopes `global`, `portfolio`, `long`
and `short`. A global numeric bound owns **one coordinate** whose value feeds its inheriting
sides. An explicit side bound, including a fixed range, takes precedence. Otherwise an authored
side value stays fixed even when equal to the common value. Without a side pin, a global bound
applies; without either bound, the effective value stays fixed. Portfolio bounds own one
account-wide coordinate. Boolean activation and other fixed-policy fields are not genes.

For example, `optimize.bounds.global.strategy.trailing_martingale.entry.ema_span_0_minutes`
searches one common span. Adding a short side value pins short; adding a short side bound gives
short a separate coordinate. A fixed/fine-tune selector matching either inheriting side matches
the whole shared coordinate. Use explicit side bounds when independent variation is intended.

Only explicitly listed v9 bounds authorize independent search dimensions. An omitted parameter,
side, `bounds`, or `optimize` section fixes every omitted numeric optimizer gene at its configured
value after canonical normalization. Expanded inspection can show fixed runtime ranges;
reusable source exports retain authored domains. A null cooldown ceiling remains outside the
numeric genome unless a finite bound is explicitly provided. Sorting, cleaning and reloading
must not add recommended search ranges.

The lean authored schema starter has no search ranges. Maintained examples declare their own
visible ranges. To deliberately replace a config's search space with recommended domains,
write a separate file:

```bash
passivbot tool optimizer-bounds input.json search.json --preset recommended
```

This offline authoring command replaces `optimize.bounds`, keeps other configuration policy,
and refuses to overwrite an existing output. Review its visible ranges before optimizing.
Released-v8 migration materializes its formerly inherited ranges before adopting v9 omission
semantics; previously optional adaptive bounds still freeze at configured values.

Explicit `optimize.enable_overrides` relationships still apply after candidate genes are assigned.
Their targets are derived effective values: `mirror_short_from_long` can change omitted short
parameters, `couple_unstuck_ema_spans` derives unstuck spans from strategy spans, and
`lossless_close_trailing` derives the close threshold from its retracement constraint. A fixed
range or fixed-parameter selector on such a target fixes its independent gene, not the derived
result. Review these authored relationships together with bounds and runtime/scenario pins.

Forager score weights form one normalized group. A varying weight must not renormalize an omitted,
constant, runtime-pinned, scenario-pinned, or `fixed_params` positive weight. Search all participating positive
weights explicitly or freeze the whole `forager.score_weights` group. Omitted zero weights may
remain zero, but a reachable all-zero vector also requires authority for the `ema_readiness`
normalization fallback, or a positive lower bound. These checks also apply to fine-tune selectors
and anchors, and validate active scenario pins before market or dataset preparation. A complete
scenario weight-object pin freezes the whole group; partial object replacements must use leaf
overrides or supply every required weight. Migration rejects an incompatible legacy group rather than silently widening its
optional bounds, including in best-effort mode.

**Bounds Formats:**

- `[low, high]` - Continuous optimization between `low` and `high` (current behavior, unchanged)
- `[low, high, step]` - Discrete optimization with values constrained to the grid: `low`, `low + step`, `low + 2*step`, ..., `high`
- `[low, high, 0]` or `[low, high, null]` - Treated as continuous (equivalent to `[low, high]`)
- Single value (e.g., `0.5`) - Fixed parameter (not optimized)

**Step Behavior:**

When a step is defined, the optimizer only explores values on the discrete grid. The genetic algorithm performs crossover and mutation in *index space* (i.e., the indices of valid grid values) to ensure offspring values always land on the grid.

For example, with bounds `[0.01, 0.10, 0.02]`:
- Valid values are: 0.01, 0.03, 0.05, 0.07, 0.09
- The optimizer will never produce values like 0.02 or 0.04

**When to Use Stepped Bounds:**

- **Integer parameters**: Use step `1` for parameters that should be integers (e.g., `max_positions`)
- **Coarse search**: Use larger steps to reduce search space and speed up optimization
- **Known granularity**: When you know the parameter only makes sense at certain intervals

**Example Configuration:**

```json
"optimize": {
    "bounds": {
        "long": {
            "risk": {
                "max_positions": [1, 20, 1],
                "total_wallet_exposure_limit_ratio": [0.1, 2.0, 0.1]
            },
            "forager": {"score_weights": {
                "volume": [0.0, 1.0, 0.01],
                "log_range": [0.0, 1.0, 0.01],
                "ema_readiness": [0.0, 1.0, 0.01]
            }},
            "strategy": {
                "trailing_martingale": {
                    "entry": {"ema_span_0_minutes": [100, 10000], "ema_span_1_minutes": [200, 20000]}
                }
            }
        }
    }
}
```

In this example:
- `max_positions`: Integers from 1 to 20
- `total_wallet_exposure_limit_ratio`: Values 0.1, 0.2, 0.3, ..., 2.0
- `forager.score_weights.volume`: Values 0.0, 0.01, 0.02, ..., 1.0
- `ema_span_0_minutes` and `ema_span_1_minutes`: Continuous optimization (no step defined)

Directional HSL bounds use `optimize.bounds.<side>.risk.hsl` in coin and position_side modes, with
`drawdown_threshold_fraction`, `drawdown_fraction_ema_span_minutes`, `memory_ema_span_minutes`, and
`cooldown_after_red_minutes` leaves. Portfolio HSL uses `optimize.bounds.portfolio.risk.hsl`.
For unstuck and the loss gate, use one portfolio bound at
`optimize.bounds.portfolio.risk.loss_realization.memory_ema_span_minutes`. HSL has no
restart-policy field. Compare ordinary account equity across versions. HSL signal metrics
depend on the risk model. Recompute fitness after migration.

**Validation:**

- Step must be positive; negative or zero steps are treated as continuous
- Step must not exceed the range (`high - low`); if it does, a warning is logged and the parameter is treated as continuous

### Other Optimization Parameters

- **compress_results_file**: If `true`, compresses optimize output results file to save space.
- **enable_overrides**: List of constraint overrides applied during optimization to enforce specific parameter relationships. The optimizer applies the selected overrides before each backtest (defaults to none):
  - **"lossless_close_trailing"**: Raises each trailing-martingale side’s `close.threshold_base` to at least its `close.retracement_base`.
  - **"forward_tp_grid"**, **"backward_tp_grid"**: Legacy v7 override names. They are not part of the v9 `trailing_martingale` close contract because `close_grid_markup_start` / `close_grid_markup_end` no longer define a linear TP grid. These retired overrides are rejected.
  - **"mirror_short_from_long"**: Mirrors `bot.short` from `bot.long` for the shared side groups (`entry_cooldown`, `risk`, and `forager`) plus the active strategy selected by `bot.portfolio.strategy_kind`. The short side keeps its own `forager.always_include` list.
  - **"couple_unstuck_ema_spans"**: Derives the effective `risk.unstuck.ema_span_*_minutes` for each coin and side from its active strategy EMA spans, including strategy coin overrides.
- **fixed_params**: List of dotted config-path selectors to freeze at the current config value for the whole run. A selector matching one effective target of a shared coordinate freezes that entire coordinate; independent side variation requires explicit side bounds. Selectors match full path segments by prefix or suffix, not partial substrings. The leading `bot.` may be omitted for side-local paths, so `long.strategy` freezes `bot.long.strategy.<active_strategy>.*` and leaves `bot.long.risk` and `bot.long.forager` tunable. A leaf selector such as `we_excess_allowance_fraction` matches every optimizer bound whose config path ends with that parameter name. A `*` path segment is a one-segment wildcard. `--fine-tune-params` uses the same selector contract for the inverse operation.
- **fixed_runtime_overrides**: Runtime-only overrides applied during optimize evaluations without mutating the stored config. Use canonical config paths for evaluation-only settings while retaining the stored proposal.
- **iters**: Nominal evaluation budget for an optimize session. Default is `2048`.
- **n_cpus**: Number of CPU cores utilized in parallel.
- **pareto_max_size**: Maximum number of Pareto-optimal configs kept on disk under `optimize_results/.../pareto/`. Members are pruned by crowding (least diverse removed first, while per-objective extremes are preserved), not by age. Default is `1000`.
- **population_size**: Size of population for genetic optimization algorithm. Default is `128`. With the `pymoo` backend, `null` means auto: NSGA-II resolves to `250`, while NSGA-III resolves to a default population budget of `500` and chooses the finest auto reference-direction grid that fits inside that budget. Set an explicit integer to change the NSGA-III per-generation evaluation budget and auto reference-direction coarseness.
- **backend**: `pymoo` (default) or `gpu`; both use pymoo NSGA-II/NSGA-III search.
  `optimize.pymoo.algorithm="auto"` selects NSGA-II for at most three objectives and NSGA-III
  for four or more. Operator controls live under `optimize.pymoo.shared`. GPU execution uses
  supported shared-account native replay and fails explicitly for unsupported capabilities.
  See [optimizing](optimizing.md) for device scope and checkpoint compatibility.
- **round_to_n_significant_digits**: Quantization precision used when hashing configs, deduplicating candidates, and writing optimizer artifacts. Lower values collapse near-identical candidates more aggressively; higher values preserve more distinct variants.
- **scoring**:
  - Each entry names one current BASE metric, a `goal` of `min` or `max`, and optional
    suite-only `scenario` and `reducer` fields. An omitted `scenario` inherits
    `optimize.objective_scenario`; a name selects that scenario; explicit `null`
    selects suite aggregation. `reducer` supports `mean`, `min`, `max`, `std` and
    `median`, and is invalid with a named scenario.
  - The default profile maximizes mean and worst-case (`min`) `cagr_fraction_strategy_equity_ew`
    and minimizes worst-case `ulcer_index_fraction_strategy_equity` and
    `position_held_time_weighted_mean_hours`. With suite mode off, these apply to the single run.
    String shorthand uses the catalog's recommended scoring direction. Primarily useful limit
    metrics, such as maximum drawdown, require an explicit goal if used as objectives.
  - The optimizer reduces raw values before applying its common bounded objective
    adapter. Saved objective values retain raw units and explicit statuses; penalties
    remain separate. Selected unavailable values or infinite limit violations make
    the candidate explicitly infeasible with finite optimizer transport.
  - Current metric names and roles come from the native catalog. Use [metrics](metrics.md)
    for definitions. Every numeric metric supports lower and upper limits independently
    or together; scoring roles are recommendations.
  - Authored selectors have no currency or outer-statistic suffix aliases. Use
    `"metric": "cagr_fraction_strategy_equity", "reducer": "min"`, rather than
    adding `_min` to the metric. Internal result statistic keys are not authored aliases.
  - Example: `[{"metric":"cagr_fraction_strategy_equity","goal":"max"},{"metric":"ulcer_index_fraction_strategy_equity","goal":"min"}]`.
  - Annualized values use 365.25 days per year. Volatility, Sharpe, Sortino and Omega
    use complete UTC daily returns. Passivbot subtracts no risk-free return.
  - With `pymoo`, the default algorithm is `nsga2` for up to three objectives and
    `nsga3` for four or more, unless explicitly overridden.

- **write_all_results**: Controls whether every evaluated candidate is appended to `all_results.bin`. Keep `true` for full replay/analysis history; set `false` to reduce disk writes and store only the maintained Pareto/state artifacts.

### Optimizer Suites

The optimizer reuses the backtest suite configuration when `--suite [y/n]` is enabled.

- **backtest.suite_enabled**: Can be toggled for optimizer runs via `--suite [y/n]` on `passivbot optimize`.
- **backtest.reducer**: Per-metric aggregation rules applied to scenario results before feeding into `optimize.scoring` and `optimize.limits`.
- **backtest.scenarios**: Scenario dictionaries. Each one may override `coins`, `ignored_coins`, `start_date`, `end_date`, `exchanges`, `coin_sources`, and `overrides` (arbitrary config path overrides).
  `overrides` accepts either dotted config paths or nested config fragments; nested fragments are
  flattened to leaf paths, while a top-level `coin_overrides` mapping remains an atomic scenario
  replacement so scenarios may introduce coin-specific entries absent from the base config.
- **optimize.objective_scenario**: Default scoring scenario. Set it to a unique scenario label to
  score objectives from that scenario by default, or to `null` to use suite aggregation by
  default. Individual `optimize.scoring` entries may override the default with a named `scenario`
  or explicit `scenario: null`, and suite-reduced entries may set their own `reducer`.
  Individual `optimize.limits` entries independently select either a named scenario or a suite
  reduced statistic.

Use `--suite-config path/to/file.json` to layer additional scenario definitions at runtime.

### Optimization Limits

The optimizer applies the chosen lower and upper penalty conditions to raw metric
values. Both directions may be set for the same quantity. Finite violations add
penalties [relative to their thresholds](optimizing.md#optimization-limits); selected unavailable quantities and infinite violations make a candidate
explicitly infeasible.

Any current numeric selector can be a limit. Examples include maximum drawdown,
`hsl_panic_episode_loss_max_fraction`, `hsl_red_time_fraction`,
`short_net_profit_contribution_fraction` and `backtest_completion_fraction`.
Each limit entry is a dictionary with:

- `metric`: exact current BASE name, such as `drawdown_max_fraction_strategy_equity`,
  `loss_profit_ratio` or `peak_recovery_max_days_strategy_equity`. Strategy metrics
  use one strategy-equity basis; `_usd` and `_btc` copies are retired.
- `penalize_if`: one of `<`, `<=`, `>`, `>=`, `==`, `outside_range`, or `inside_range` (aliases like `less_than`, `greater_than`, `auto`, etc. are also accepted). Use `outside_range` to keep a metric within `[low, high]`, and `inside_range` to forbid a specific band.
- `value`: numeric threshold for `<`/`>` modes.
- `range`: two-value list `[low, high]` for the range modes.
- Optional `enabled`: set to `false` to disable a default limit without deleting it. This prevents config normalization from re-adding that metric's default limit later.
- Optional `scenario`: a named suite scenario to evaluate for this limit. Omitted or explicit
  `null` uses suite aggregation. A named scenario uses that scenario's metric value and cannot be
  combined with `reducer`; unknown labels and scenario limits outside suite optimization are rejected.
- Optional `reducer`: for suite-aggregate limits, the statistic to compare against (`min`, `max`,
  `mean`, `std`, or `median`). If omitted, Passivbot uses the metric's `backtest.reducer` rule,
  then `backtest.reducer.default`, then `mean`.

The `auto` alias derives its penalty direction from a scoring objective for the
same metric: the objective on the limit's own basis (scenario or reducer) decides; without one,
every objective scoring that metric must share one goal. Conflicting `min` and `max` goals require
an explicit direction. For a metric that no objective scores, `auto` uses the metric's default
catalog direction when it has one (for example, `omega_ratio_strategy_equity` is penalized when
below the threshold); a metric without a default catalog direction is rejected, so choose an
explicit `penalize_if` direction for a quantity used only as a limit.

#### Format

Define limits in `optimize.limits` as a list:

```json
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
  },
  {"metric": "loss_profit_ratio", "penalize_if": "outside_range", "range": [0.05, 0.7]},
  {"metric": "cagr_fraction_strategy_equity", "penalize_if": "<", "value": 0.10, "reducer": "mean"},
  {"metric": "hsl_red_time_fraction", "penalize_if": ">", "value": 0.02},
  {"metric": "backtest_completion_fraction", "penalize_if": "<", "value": 1.0}
]
```

To intentionally opt out of a default limit, keep the metric name but disable it:

```json
{"metric": "backtest_completion_fraction", "enabled": false}
```

For CLI overrides you can replace the full list with a JSON/HJSON payload:

```
passivbot optimize path/to/config.json \
  --limits '[{"metric":"drawdown_max_fraction_strategy_equity","penalize_if":">","value":0.35}]'
```

For repeatable one-off entries, use `--limit`. Symbolic scalar operators in `--limit` are
written as keep conditions, matching `pareto_store.py` filtering:

```bash
passivbot optimize path/to/suite-config.json --suite y \
  --clear-limits \
  --limit 'drawdown_max_fraction_strategy_equity <= 0.35' \
  --limit 'drawdown_max_fraction_strategy_equity <= 0.5 scenario=base' \
  --limit 'backtest_completion_fraction>=1.0' \
  --limit 'loss_profit_ratio outside_range [0.05,0.7]' \
  --limit 'cagr_fraction_strategy_equity > 0.10 reducer=mean'
```

CLI replacement rules:

- `--limits` replaces `config.optimize.limits` for that run.
- `--limit` appends one parsed limit entry and may be repeated.
- `--limit` string expressions use keep-condition semantics for scalar operators (`>`, `>=`, `<`,
  `<=`, `==`). Explicit JSON/HJSON limit objects still use direct `penalize_if` semantics.
- `--clear-limits` starts from an empty limit list before any `--limits` or `--limit` entries are applied.

## Configuration Internals

The [generated field reference](ai/generated/config_fields.md) lists declared serialization
types and defaults. Numeric export follows each field's type rather than the spelling of its
template default; fractional values are preserved. Field validators continue to define accepted
inputs and constraints.

Passivbot stores a few metadata keys alongside the normalized config:

- `_raw` retains the exact user input as it appeared on disk before formatting/normalization. It is
  meant for inspection and diffing—callers should treat it as read-only.
- `_coins_sources` records where approved/ignored coin lists originated (inline strings, external
  files, CLI overrides). Future overrides update both the normalized lists and their
  `_coins_sources` entries so live reloads honour the latest intent.
- `_transform_log` captures a chronological record of high-level configuration mutations (load,
  formatting, CLI overrides, etc.). Each entry stores a `step`, optional `details`, and a timestamp,
  making it easier to audit how the runtime config diverged from `_raw`.

Additional reserved keys may appear in future releases; all keys beginning with an underscore are
ignored by persistence helpers to keep user configs tidy.

## Retired excess allowance selector

Excess allowance is always bounded. Final v9 loading rejects the retired
`we_excess_allowance_mode` field and its flat risk spelling. Remove this selector explicitly
before converting a released-v8 config. An input using `"legacy_raw"` also requires a policy
review: bounded sizing can reduce exposure headroom, and raw sizing cannot be preserved
automatically. Re-backtest the resulting policy before use.
The same check includes coin overrides, external override files, optimizer fixed
overrides and suite scenarios.

## HSL configuration

V9 requires `config_version="v9.0.0"` and the explicit
[v8-to-v9 migration](v8_to_v9_migration.md) before using older configurations. Relabeling a
v8 file does not convert its policy. Main configs reject retired fields in root, CLI,
coin/scenario overrides and optimizer policy. There is no engine selector or restart policy.

Use `bot.long.risk.hsl` and `bot.short.risk.hsl` in `coin`/`position_side` modes. `portfolio` requires an
explicit `bot.portfolio.risk.hsl` block with `enabled`, `drawdown_threshold_fraction`, `drawdown_fraction_ema_span_minutes`,
`memory_ema_span_minutes`, `panic_close_order_type` and `cooldown_after_red_minutes`. Side policy is never silently
promoted to portfolio authority. `scale_budget_with_excess_allowance` defaults to `false`
and may vary per coin in coin scope.

Each HSL policy's slow `memory_ema_span_minutes` drives decaying currency drawdown. Its
`drawdown_fraction_ema_span_minutes` independently smooths its sampled ratio, starting from zero at a known
new episode. Both spans preserve fractional minutes and require a finite supported f32
recurrence. The [risk reference](v9_risk_model.md) specifies sampling, arithmetic,
bootstrap and malformed-input behavior; the [HSL guide](equity_hard_stop_loss.md) explains
scopes and finite cooldown.

`cooldown_after_red_minutes` measures the wait from the factual fill that takes the
whole configured scope from exposed to flat. The latest assessment before that fill
or the final accounting assessment, including realized PnL and fees, must be RED.
Once qualified, later signal or budget changes leave the deadline intact. New actual
exposure starts a new episode. A value of `0` gives no waiting period, and ordinary
entry checks still apply. See [qualified finite cooldown](equity_hard_stop_loss.md#qualified-finite-cooldown).

Portfolio HSL bounds use `optimize.bounds.portfolio.risk.hsl`. Local HSL
bounds live under the corresponding directional risk policies. An omitted
`optimize.bounds.portfolio.risk.loss_realization.memory_ema_span_minutes` range
fixes the effective configured span. The loss-gate cap is a coordinate only
with explicit bounds and at least one enabled scenario. Each enabled scenario
requires an authored cap and uses the candidate cap when searched. The flag is
fixed policy. Prior checkpoints require a fresh search and seed evaluation.

Backtests automatically retain native HSL summaries, transitions and columnar plot traces,
and render an HSL overview. Set `backtest.hsl_detailed_report=true` only for additional
verbose diagnostic dictionaries. Metrics-only optimizer replay omits diagnostic arrays.
Core strategy-equity metric requests are independent of HSL reporting. See
[reports](backtesting.md#saved-facts-and-reports), [metrics](metrics.md) and [qualification](hsl_testing.md).

Rollback requires version-matched source/runtime and the original config backup. Offline
validation and migration authorize no bot startup, deployment or account action.
