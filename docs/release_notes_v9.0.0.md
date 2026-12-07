# Passivbot v9.0.0

Released 2026-12-05.

V9 changes the authored config, volatility-distance scaling, live risk behavior, and the inputs and
metrics that define a backtest or optimizer run. Follow [release status](releases.md) when selecting
a revision.

## Highlights

- **Config schema and additive volatility-distance scaling.** The `v9.0.0` config schema groups
  inherited directional defaults under `bot.global` and account-wide policy under `bot.portfolio`,
  makes side activation and the per-side coin universe explicit, and enforces strict validation on
  authored files and overrides. Trailing Martingale entries, Trailing Martingale close retracements,
  and EMA Anchor offsets replace multiplicative volatility scaling with one additive formula
  (`distance = base + max(0, s1h * L1h + s1m * L1m + sWE * w)`), renaming bases to `threshold_base`,
  `retracement_base`, and `offset_base` and sensitivities to `*_slope`. The 1h and 1m strategy
  log-range EMAs use bias-corrected accumulation, and normal loading and optimizer resume reject
  legacy pre-additive field names with migration instructions.
  [Configuration workflow](config_workflow.md) and [strategy parameters](config.bot.md)
- **Exponential-decay risk model and shared realized-loss accounting.** Fixed lookback rolling
  windows from v8 (equity peak windows and rolling realized-PnL sums such as
  `pnls_max_lookback_days`) are replaced with minute-clocked exponential decay
  (`D = max(0, beta * D_prev + loss)`, parameterized by EMA spans in minutes) across both HSL
  and realized-loss controls, eliminating rolling-window expiry cliffs. Each scoped HSL policy
  tracks its own decaying currency drawdown (`memory_ema_span_minutes`) and smoothed drawdown
  ratio (`drawdown_fraction_ema_span_minutes`). Auto-unstuck and the portfolio loss gate share
  one account-wide decaying net-realized drawdown state from net-realized fills and one decay
  span at `bot.portfolio.risk.loss_realization.memory_ema_span_minutes`. Unstuck scales its
  allowance by the applicable total wallet exposure limit, while the gate applies its cap
  directly to the account. Unstuck sizes a close toward its exposure trigger, subject to
  available allowance and venue quantity rules. Panic closes bypass the gate. Live cold starts
  can have incomplete loss history.
  [Risk model](v9_risk_model.md) and [HSL validation](hsl_live_validation.md)
- **Universe selection, Forager, and examples.** Initial entries use the earliest verified price
  evidence for an asset when evaluating minimum coin age. Forager can use RMS directionality
  alongside volume, EMA readiness, and log range. Trailing Martingale and EMA Anchor ship with
  maintained public examples.
  [Forager](forager.md)
- **Live execution, fill coverage, and exchange hardening.** Live execution uses fresh account
  cohorts, scoped readiness checks, and protective HSL actions while fill history settles.
  Acknowledged limit creates and clean cancels without fill evidence confirm through open orders
  without invalidating fill history, while profitable passive closes stay eligible when fill
  history or realized PnL is delayed. Connector-derived post-only close policy ensures KuCoin GTC
  limit closes reserve taker fees when crossing and cannot bypass realized-loss admission when
  `live.execution.time_in_force` is `post_only`. Bybit, Bitget (classic and UTA), OKX, and
  Hyperliquid omit `postOnly` and `timeInForce` on market orders so market and HSL panic closes
  execute cleanly under `post_only`. Additional exchange hardening reconciles Hyperliquid partial
  closes and zero-crossing flips with exact fee conservation (`open_fee = total - close_fee`),
  proves working Gate.io partial closes without failing fill refreshes, rejects `history_scope=all`
  on bounded-window venues, repairs benign OHLC envelope drift across REST and WebSocket ingress,
  decouples hot-path EMA loading for held and open-order symbols from flat forager candidate
  fetches, and preserves Bitunix durable create recovery across restarts. Live containers mount the
  state directory, and structured diagnostics expose readiness and recovery.
  [Live guide](live.md), [container state](container_deployment.md#persistent-live-state),
  and [monitoring](monitor.md)
- **Backtesting, data preparation, GPU optimization, and tooling.** Backtests report native core
  metrics with explicit definitions and observation windows, research sessions record evaluator
  and dataset identity, and suites select and reduce scenarios. Data preparation repairs
  uncovered v2 OHLCV trailing gaps, ranks combined-exchange partial candidates by tail health
  ahead of coverage count, enforces GPU startup preflight rejection for exposure-eligible
  symbols with unclosed `<=24h` trailing gaps, and bumps `HLCV_PREPARATION_ALGORITHM_VERSION` to
  `14` so automatic prepared caches rebuild cleanly. Opt-in GPU optimization
  (`--optimizer-backend gpu`) is now authoritative during the run (replacing v8's GPU screening
  plus CPU validation/fallback) and runs faster across Metal, CUDA, and ROCm; see
  [GPU optimization](#gpu-optimization). The unused legacy `interactive_plot` module and its
  `pyecharts` dependency are removed from install profiles and CLI checks. CPU remains the
  default optimizer backend.
  [Metrics](metrics.md), [backtesting](backtesting.md), and [optimization](optimizing.md)

## Upgrade from v8

1. Keep the exact running commit or tag, its environment and launch command, the original
   config and any referenced files, and the live data directory. Record the package version,
   source commit, and native runtime identity from startup.
2. Install v9 in a separate environment. Use the explicit converter on a copy of any supported
   `v8.0.0`–`v8.6.0` config (the same command also converts pre-additive v9 configs authored before
   the additive volatility-distance change; see
   [Pre-additive v9 configurations](v8_to_v9_migration.md#pre-additive-v9-configurations)):

   ```sh
   passivbot tool migrate-config-v9 input.v8.json output.v9.json --best-effort
   ```

3. Review the migration report. Confirm side activation, the coin universe, overrides, fees,
   exposure, and any converted additive distance slopes or product-envelope optimizer bounds.
   Choose the HSL scope, its decay spans, and the shared realized-loss span. An active v8 loss gate
   requires an explicit span choice and `--acknowledge-realized-loss-gate-memory-change` even in
   best-effort mode. Review the removed unstuck close-size setting and the exposure trigger used
   for sizing. A v8 rolling window has no unique equivalent EMA span, and bias-corrected 1h/1m
   log-range EMAs change warmup behavior compared to pre-additive v9 builds.
   [Supported schemas and migration choices](v8_to_v9_migration.md)
4. Backtest the migrated policy on the intended data and scenarios. Start a fresh optimizer run
   and migrate any v8 or pre-additive v9 candidate configs before reusing them as seeds. Previous
   fitness and checkpoints are tied to the old evaluation contract.
   [Backtesting](backtesting.md) and [optimization](optimizing.md)
5. Qualify the separately installed runtime using the [offline fake-live guide](fake_live.md)
   and the [HSL validation procedure](hsl_live_validation.md). When switching live versions,
   preserve the persistent data root. Check exchange positions, resting orders, and readiness
   against the intended policy.

## Validation

Check the installed package with `passivbot --version` and record the source revision and
native runtime identity. Run the [offline fake-live smoke](fake_live.md), then backtest the
migrated configuration on the intended markets and data. Follow the
[HSL validation procedure](hsl_live_validation.md) for configurations that enable HSL.

## Rollback

Use the exact v8 revision that last ran the account, together with its matching native extension,
configuration, launch command, and environment. The [final v8 release](releases.md#v8-rollback-reference) is `v8.2.1`
(commit `b3e2d0dca4147ae37dc38ffa28d271adf0707097`). Resolve outstanding Bitunix create
attempts before returning to a build that cannot read the journal, and verify positions, resting
orders, and protection readiness during rollback.
[Bitunix recovery](ai/features/exchanges/bitunix.md#recovery-of-ordinary-creations)

## GPU optimization

GPU optimization (`--optimizer-backend gpu`) is opt-in and experimental, and is now
authoritative during optimization rather than v8's GPU screening plus CPU validation/fallback:
full GPU replay results directly feed scoring, limits, selection, Pareto archives, and result
files (including starting configs and resume). EMA Anchor and Trailing Martingale support
exposure-targeted unstuck, the portfolio loss gate, Rust automatic warmup
(`global_warmup_bars == 0`), and Organillo graceful-stop parity (counting rotated-out symbols
toward Forager active-set caps and dynamic-WEL TWEL `reduce_overweight` targets) across Apple
Metal, NVIDIA CUDA, and AMD ROCm. Throughput is improved via opt-in `max`-mode tuning across
Metal, CUDA, and bounded AMD ROCm replay, adaptive slicing (50 ms desktop targets vs 1 s
`max`-mode slices), Metal input residency and wide-cohort screening-row retention, packed-wave
NVIDIA CUDA search cohort sizing bounded by per-suite dispatch ceilings, compact chunk/metric
decoding, and startup preflight checks rejecting exposure-eligible symbols with unclosed `<=24h`
trailing OHLCV gaps. The
[ROCm qualification](rocm_close_sizing_validation.md) covers close-sizing fixtures on gfx1030.
Device precision (float32 accumulation) can change scores and feasibility near boundaries. Run
the [GPU/CPU parity tool](gpu_parity.md) on representative setups and verify finalists with the
Rust CPU backtest.
