# Bot Configuration Deep Dive

Account-wide strategy selection, hedge mode, execution, warmup, HSL scope and portfolio policy,
and realized-loss policy live under `bot.portfolio`. `bot.global` supplies
defaults for registered inheritable directional leaves, including the active strategy, local risk,
universe, forager, HSL and unstuck parameters. Sparse `bot.long`/`bot.short` objects override
individual leaves; omission inherits and explicit equal values remain pins. Each HSL policy
tracks its own equity drawdown. Unstuck and the portfolio loss gate share one account-wide
realized drawdown and one decay span at `bot.portfolio.risk.loss_realization.memory_ema_span_minutes`.
Portfolio HSL requires an explicit policy.
Optimizer bounds mirror these scopes. A global bound is one coordinate for inheriting sides;
a side bound creates its own coordinate, while an explicit side value without a side bound
stays fixed. Omitted domains never open recommended ranges. Exposure limits remain per side,
including when both sides use one common value.

Side activation is explicit and never inherits: `bot.long.enabled` and `bot.short.enabled`
each default to false; only an explicit true enables a side. Omitted or empty side objects stay
disabled. `bot.global.enabled` is unsupported and rejected with a corrective error. Nested feature
switches such as `bot.global.risk.unstuck.enabled` still inherit. Both-disabled configs remain valid for
held-position management. Disabled sides cannot open or DCA, even in forced-normal mode; capacity, approvals and readiness still gate enabled
sides. Held closes and protection keep their existing sizing, risk and operational gates.
Zero capacity does not set manual mode or fabricate a replacement budget. Numeric optimizer
bounds do not grant boolean activation; fixed/scenario declarations retain their precedence.

This note explains how the parameters under `config.bot.{long,short}` are consumed by
Passivbot’s Rust core.  For brevity we omit rounding to exchange precision, guard rails,
and boolean checks; the pseudo-code below mirrors the algebra in
`passivbot-rust/src/entries.rs`, `closes.rs`, and `risk.rs`.

Throughout:

* `pside ∈ {long, short}`
* `EMA_low, EMA_high` are the minima / maxima of the three EMA spans
  (`ema_span_0_minutes`, `ema_span_1_minutes`, `sqrt(ema_span_0_minutes * ema_span_1_minutes)`).
  Strategy logic uses the active strategy's spans; auto-unstuck uses `unstuck.ema_span_0_minutes` and `unstuck.ema_span_1_minutes`.
* `pos.price`, `pos.size` are the current average entry price and signed quantity
  (`>0` long, `<0` short).
* `wallet_exposure(balance, size, price, c_mult)` returns `abs(size) * price * c_mult / balance`
  (written `wallet_exposure` below for the current position).
* `wel_base` abbreviates `wallet_exposure_limit_ratio` for the symbol and pside.
  In live mode this is derived from a fixed denominator (`max_positions`); in backtests it may be
  fixed or tradability-driven depending on `backtest.dynamic_wel_by_tradability`.
* Excess allowance is always bounded:
  `we_excess_effective = min(max(0, risk.we_excess_allowance_fraction),
  max(0, total_wallet_exposure_limit_ratio / wel_base - 1))`.
  If `wel_base` is non-positive/non-finite, Passivbot treats the effective
  allowance and allowed exposure as zero. If `total_wallet_exposure_limit_ratio` is
  non-positive/non-finite, Passivbot grants no excess headroom.
* `wel_allowed = wel_base * (1 + we_excess_effective)`, so per-position excess allowance never
  expands a base WEL past the side's configured `total_wallet_exposure_limit_ratio`.
  An authored base WEL already above TWEL receives no excess headroom; the headroom
  clamp does not reduce that authored base itself.

Age admission is side-owned at `bot.long.universe.minimum_coin_age_days` and the corresponding
short path. Both default to `60.0` days. Rust applies this fixed initial-entry gate in static,
Forager and forced-normal selection. Fractional days are preserved; zero bypasses the gate,
positive thresholds require price evidence, and equality admits the side. Age follows the asset's
earliest verified price history across venues. A verified migration can inherit earlier history.
Pre-launch prices and ambiguous ticker matches are excluded. For markets outside the reviewed
asset catalog, the resolver needs a verified regular-trading boundary and price observation on the
venue. An unverified market remains age-ineligible until evidence is available. Held-position
management and indicator warmup are independent of this gate.
Unresolved inception remains retryable in live operation and automatic prepared caches. Live
lookup runs in a bounded background task; missing facts block new initial entries without delaying
held-position planning. Automatic caches request facts only for enabled positive-age sides and
their approved, non-ignored markets. Optimizer preparation includes enabled sides whose candidate
capacity bounds can permit entries. Suite contexts freeze source memberships once and request only their applicable
coins; a zero-age scenario does not make unrelated coins require inception. A supplied
dataset override remains immutable. Regenerate its age metadata with the current policy to use
positive age gates. Missing or older age metadata leaves inception unresolved.

## Trailing Martingale Entries

Price EMA horizons are `bot.<side>.strategy.trailing_martingale.entry.ema_span_0_minutes`
and `entry.ema_span_1_minutes`. They govern entry gating, forager entry readiness, and the one-way
entry tie-break. Ordinary closes do not consume this band. The shared
`log_range_ema_span_minutes` and `log_range_ema_span_1h_candles` remain at strategy level because both entries and closes use them.

The explicit released-v8 converter moves old strategy-root spans into canonical `entry`
paths across values, bounds and overrides, preserving floating-point precision and rejecting
conflicting aliases. Normal v9 loading accepts the final paths only. Selecting
`long.strategy.entry` includes the entry EMA horizons. `couple_unstuck_ema_spans` continues
to derive unstuck horizons from
each coin's effective entry spans during optimization.

The additive distance bases (`threshold_base`, `retracement_base`, and EMA Anchor’s
`offset_base`) are fractional price distances. A base of `0.01` represents 1%.

```text
alpha(span)         = 2 / (span + 1)
entry_threshold_vol_term =
    log_range_ema_1h * entry.threshold_log_range_1h_slope
  + log_range_ema_1m * entry.threshold_log_range_1m_slope
entry_threshold_we_term = (wallet_exposure / wel_allowed) * entry.threshold_exposure_ratio_slope

entry_retracement_vol_term =
    log_range_ema_1h * entry.retracement_log_range_1h_slope
  + log_range_ema_1m * entry.retracement_log_range_1m_slope
entry_retracement_we_term = (wallet_exposure / wel_allowed) * entry.retracement_exposure_ratio_slope

initial_price(pside) =
    if entry.ema_gate_mode gates initial entries:
        long  : min(best_bid, EMA_low * (1 - entry.initial_ema_distance_fraction))
        short : max(best_ask, EMA_high * (1 + entry.initial_ema_distance_fraction))
    else:
        long  : best_bid
        short : best_ask

initial_qty(balance) =
    max(min_qty,
        balance * wel_allowed * entry.initial_qty_fraction / (initial_price * c_mult))

effective_entry_threshold =
    entry.threshold_base + max(0, entry_threshold_vol_term + entry_threshold_we_term)

effective_entry_retracement =
    entry.retracement_base + max(0, entry_retracement_vol_term + entry_retracement_we_term)

next_entry_price(pside) =
    long  : pos.price * (1 - effective_entry_threshold)
    short : pos.price * (1 + effective_entry_threshold)

if entry.ema_gate_mode gates re-entries:
    next_entry_price(long)  = min(next_entry_price(long), EMA_low * (1 - entry.initial_ema_distance_fraction))
    next_entry_price(short) = max(next_entry_price(short), EMA_high * (1 + entry.initial_ema_distance_fraction))

next_entry_qty(pos.size) =
    max(min_entry_qty,
        initial_entry_qty_at_reentry_price,
        abs(pos.size) * entry.reentry_qty_multiplier)
```

* Re-entry orders are generated until the wallet exposure implied by the next order would exceed
  `wel_allowed` (base WEL plus the TWEL-capped excess allowance, plus safeguards).
* `entry.reentry_qty_multiplier` scales the additional re-entry quantity from the absolute
  current position quantity. One adds a quantity equal to the current position, before the
  minimum/initial sizing floors, exchange rounding, and exposure cap.
* When `effective_entry_retracement <= 0`, re-entries are passive recursive limit orders.
* When `effective_entry_retracement > 0` (including `entry.retracement_base == 0` with a
  positive slope), the threshold condition must be reached first and the order is emitted after
  retracement confirmation.
* With `base <= 0` and a positive active log-range slope, a finite zero log-range EMA from a
  genuinely flat series collapses the effective distance to zero and defers only the
  volatility-dependent entry intent (`StrategyInputUnavailable`) until the next positive range.
* Re-entries are only normal or cropped. Near the effective exposure cap, the bot keeps the
  current order literal instead of pulling future size forward into an inflated terminal step.
* `entry.ema_gate_mode` is fixed config, not optimized. `initial` is the default and preserves the
  previous behavior. `disabled` gates no entries, `all` gates initial, partial-initial, and
  re-entry orders, and `reentry` gates re-entries only.
* In one-way mode, if both sides are flat and otherwise eligible, the long-vs-short tie-break still
  uses EMA-band distance even when `entry.ema_gate_mode = "disabled"`. Missing EMA inputs fail.

Trailing extrema are reset for the coin+pside after any fill. Passivbot tracks its own trailing
state from 1m OHLCVs and does not use exchange-native trailing order types.

## Trailing Martingale Closes

```text
close_threshold =
    close.threshold_base
  + (wallet_exposure / wel_allowed) * close.threshold_exposure_ratio_slope
  + log_range_ema_1h * close.threshold_log_range_1h_slope
  + log_range_ema_1m * close.threshold_log_range_1m_slope

close_retracement =
    close.retracement_base
  + max(0,
        log_range_ema_1h * close.retracement_log_range_1h_slope
      + log_range_ema_1m * close.retracement_log_range_1m_slope)
```

```text
if close_retracement <= 0:
    close_price(long)  = max(best_bid, pos.price * (1 + close_threshold))
    close_price(short) = min(best_ask, pos.price * (1 - close_threshold))
else:
    triggered_when(long):
        high_since_open >= pos.price * (1 + close_threshold)
        and
        low_since_high <= high_since_open * (1 - close_retracement)
```

Close orders are recursive when `close.threshold_exposure_ratio_slope != 0`: compute a slice up to
`close.qty_fraction`, simulate it filled, recompute `wallet_exposure / wel_allowed`, then repeat until the position is
exhausted or the close ladder is complete. If `close_retracement <= 0` and
`close.threshold_exposure_ratio_slope == 0`, all recursive closes would have the same price, so Rust emits one
full-position close instead of redundant same-price slices. The removed v7
`close_grid_markup_start` / `close_grid_markup_end` linear TP grid is intentionally not part of the
v9 strategy contract.

## Auto-Unstucking

Auto unstuck is controlled by `bot.<side>.risk.unstuck.enabled`. When disabled, the
unstuck thresholds remain in the config but do not create orders.

`bot.<side>.risk.unstuck.ema_gating_enabled` controls only the EMA trigger/readiness check for
auto-unstuck. It defaults to `true`. When false, auto-unstuck may trigger without EMA bands, but it
still requires loss allowance, exposure threshold, close sizing, and valid market/exchange inputs.
The field may be overridden for an individual coin+side through `coin_overrides`.

`bot.<side>.risk.unstuck.ema_span_0_minutes` and `ema_span_1_minutes` are positive floating-point EMA spans in
minutes, independent of the active strategy spans. The band contains these two close-price EMAs
and the EMA at their geometric-mean span. Long unstucking requires price at or above the upper
band times `1 + ema_distance_fraction` (rounded up to the price tick); short unstucking requires price at or
below the lower band times `1 - ema_distance_fraction` (rounded down). These are eligibility gates; the other
unstuck conditions and account-wide candidate selection still apply.

Both spans support coin overrides and optimizer bounds under
`optimize.bounds.<side>.risk.unstuck` or `optimize.bounds.global.risk.unstuck`. For a composed portfolio with a shared unstucker, set global
unstuck spans and leave these leaves out of the coin overrides.

During explicit released-v8 conversion, missing spans are copied from each side's effective active strategy,
including individual coin strategy overrides and file/inline precedence. The converter preserves
the starting band horizons and saves the independent spans explicitly. Normal loading rejects old
schemas. Explicit new
unstuck spans always win. An inactive legacy side with zero strategy spans receives positive
strategy defaults with a warning to review them before enabling the side.

A former optimizer search with varying strategy spans cannot be migrated one-to-one: those genes
previously moved both bands. Migration copies fixed legacy bounds exactly; for varying ranges it
warns and fixes missing new unstuck bounds at the starting values. Set new bounds explicitly to tune them independently, or add
`couple_unstuck_ema_spans` to `optimize.enable_overrides` to restore coupled search. Migrated per-coin unstuck span overrides remain
pinned; remove those leaves deliberately to tune a shared global pair. Restart optimizer searches
rather than resuming old checkpoints after this schema change.

Auto-unstuck requires positive remaining loss allowance. It shares the
portfolio's account-wide net-realized drawdown with the loss gate. The memory
includes fees, rebates, ordinary closes and panic fills. Elapsed minutes decay
the memory even when no fills occur.

```text
alpha = 2 / (bot.portfolio.risk.loss_realization.memory_ema_span_minutes + 1)
D_realized = (1 - alpha) * D_realized
D_realized = max(0, D_realized - net_realized_pnl)
p = unstuck.loss_allowance_fraction * applicable_total_wallet_exposure_limit_ratio
remaining_allowance = max(0, p * (raw_balance + D_realized) - D_realized)
```

The portfolio gate uses its cap as `p` with the same drawdown snapshot and no
TWEL weighting. An unstuck close with both policies active spends its full
estimated net loss from both headrooms. A per-coin pin at
`coin_overrides.<coin>.bot.<side>.risk.unstuck.loss_allowance_fraction` changes
the unstuck fraction for that coin and side.

Let `Q` be absolute position size, `E` average entry price times contract
multiplier, `W` effective per-position WEL (including bounded excess
allowance), `B` raw balance, and `T` the exposure trigger. A position
qualifies only when `Q * E / (B * W) > T`. For an ordinary partial unstuck
fill of size `q`, Rust evaluates:

```text
B_after = B + projected_net_close_pnl(q)
R_after = (Q - q) * E / (B_after * W)
```

The greatest legal quantity must have positive `B_after` and reduce exposure
without taking it below `T`. The loss budget can reduce the executable quantity
further. The planner skips a proposal whose venue minimum would cross the
exposure bound. It evaluates the actual quote, execution route and applicable
fee and checks that the selected order remains a partial close.

Only one unstuck close can survive reducer arbitration per planning batch.
Lossy reducers and ordinary closes use the fillability and price priority
described in the [risk model](v9_risk_model.md).

Metal, NVIDIA CUDA and AMD ROCm optimizer replays support exposure-targeted unstuck and
the active portfolio loss gate for EMA Anchor and Trailing Martingale. Keep ROCm parity
fixtures green: they are the gate for this support.

`unstuck.ema_distance_fraction` must keep the EMA-derived trigger price positive:
- `bot.long.risk.unstuck.ema_distance_fraction > -1.0`
- `bot.short.risk.unstuck.ema_distance_fraction < 1.0`

Configs that cross those boundaries now hard-fail during validation instead of silently
disabling auto-unstuck. For near-always-on EMA triggering on either side, use a value like
`-0.99`, not `-1.0`.

## Exposure enforcer objects

Each side groups its control flag and numeric policy together:

```json
"risk": {
  "position_exposure_enforcer": {"enabled": true, "threshold_ratio": 1.0},
  "total_exposure_enforcer": {
    "enabled": true, "threshold_ratio": 1.0, "policy": "reduce_overweight"
  }
}
```

Optimizer bounds follow the same path, for example
`optimize.bounds.long.risk.position_exposure_enforcer.threshold_ratio`. The thresholds
retain their existing units and denominators; this grouping does not rescale values.

## Position Exposure Enforcer

The position exposure enforcer trims individual bot-managed positions whenever
their exposure rises above the allowance-adjusted per-position cap:

```text
if not position_exposure_enforcer.enabled:
    disabled

allowed_i    = wel_base_i * (1 + we_excess_effective_i)
target_i     = allowed_i * position_exposure_enforcer.threshold_ratio
```

If `exposure_i > target_i`, the bot submits a reduce-only order sized just large
enough (with step rounding and minimum-qty guards) to bring the position back to
`target_i`. These orders are emitted as `CloseAutoReduceWel{Long,Short}` and are
returned directly from `calc_next_close_*`/`calc_closes_*`.

Setting `position_exposure_enforcer.enabled = false` disables this enforcer. When
it is enabled, `position_exposure_enforcer.threshold_ratio` must be finite and greater
than zero. Values below `1.0` force continuous trimming; values above `1.0`
create an additional grace margin.

This is both a risk control and a possible strategy mechanism. For example, a
user may deliberately set `position_exposure_enforcer.threshold_ratio = 0.95` with
aggressive entries. The strategy can refill toward the per-position limit, and
the enforcer can repeatedly trim back to `95%` of that limit. Unlike auto
unstuck, this trim is not gated by EMA distance or loss allowance.

## Total Exposure Enforcer

The total exposure enforcer repairs same-side portfolio exposure when the sum of
all open same-side exchange positions exceeds
`total_wallet_exposure_limit_ratio * total_exposure_enforcer.threshold_ratio`. Manual and
panic positions count toward this same-side exposure measurement, but they are
not repair candidates and never receive TWEL auto-reduce orders. For each
position:

```text
if not total_exposure_enforcer.enabled:
    disabled

exposure_i      = wallet_exposure(...)
overweight_i       = total_wallet_exposure_limit_ratio * total_exposure_enforcer.threshold_ratio
                     / max_positions
overweight_psize_i = overweight_i * balance / (price_i * c_mult_i)
```

While same-side `Σ exposure_i` exceeds the threshold:

1. Build the current-TWE measurement from all same-side exchange positions.
2. Build the repair candidate set from managed open positions only: `normal`,
   `graceful_stop`, and `tp_only`.
3. Under `reduce_overweight`, keep only candidates above `overweight_i`. Under
   `reduce_portfolio`, any managed open candidate can be reduced.
4. Prefer profitable or breakeven reductions first, then shallowest adverse-loss
   reductions, with stable symbol tie-breaks.
5. Emit TWEL auto-reduce orders only until projected raw-balance TWE is at or
   below the repair target.

The final reduce-only order is:

```text
qty  = sign(pside) * min(reduced_psize, |pos.size|)
price ≈ market_price
order_type = CloseAutoReduceTwel{Long,Short}
```

By construction the quantity never exceeds the live position size.
TWEL auto-reduce is computed before WEL auto-reduce. If a position receives a
TWEL auto-reduce order, the WEL enforcer skips that position for the same
scheduling cycle.

`reduce_overweight` respects the thresholded per-position target as a candidate
filter. `reduce_portfolio` is the broader deleveraging policy and may reduce a
managed position below that target when needed to bring same-side TWE back to the
repair target. Exchange min-qty, min-cost, rounding, or a lack of managed
candidates can leave the account above target.

Setting `total_exposure_enforcer.enabled = false` disables this enforcer. When it
is enabled, `risk.total_exposure_enforcer.threshold_ratio` must be finite and greater than
zero.

Manual and panic positions are outside normal bot management: the bot does not
create or cancel ordinary orders for them, and they do not count toward active
slots, auto unstuck, or WEL/TWEL candidate selection. They still count toward
same-side TWEL measurement and toward the TWEL entry-gate baseline.

## Close Reducer Compatibility

Passivbot selects at most one protective reducer for each coin+pside in one
ideal-order batch. Competing panic, TWEL/WEL auto-reduce, and auto-unstuck
intents are consolidated by keeping the largest loss-admissible final absolute
reduction after position/minimum sizing, not their sum. If the realized-loss
gate blocks the largest non-panic intent, Passivbot tries the next-largest
intent. Equal-size ties keep panic first and otherwise prefer the
closest-to-fill candidate. A full-position panic close remains exclusive.

Ordinary strategy closes are independent reduction intent and may coexist with
the selected non-panic reducer. The reducer quantity is reserved first; ordinary
grid, trailing, or EMA-anchor closes are kept within the remaining position
quantity and trimmed furthest-from-fill first if necessary. The aggregate remains
reduce-only and capped to the position, and the realized-loss gate evaluates
the final reducer quantities largest-first across the batch before ordinary
closes in the resulting mixed close set. Live reconciliation preserves the same
reducer-first reservation if the position shrinks between planning and order
submission.

## Risk-Control Stack

Risk controls are layered from ordinary position management to emergency
intervention:

1. Close logic and negative markup handle normal position reduction.
2. Auto unstuck reduces stuck positions only when loss allowance and EMA gating permit it.
3. Position exposure enforcer trims individual positions to enforce or actively recycle per-position exposure.
4. Total exposure enforcer repairs same-side portfolio exposure using managed candidates.
5. HSL is the equity-level circuit breaker.

## Parameter Interactions at a Glance

Paths are relative to the bot profile. The `entry.*` and `close.*` rows are relative
to `strategy.trailing_martingale` within that profile.

| Parameter                                      | Primary effect                                             | Key equations |
| ---------------------------------------------- | -----------------------------------------------------------| ------------- |
| `strategy.trailing_martingale.entry.ema_span_*_minutes`, `strategy.ema_anchor.ema_span_*_minutes`                    | Defines the strategy's price EMA band                      | `EMA_low`, `EMA_high` |
| `risk.unstuck.ema_span_*_minutes`                            | Defines the independent auto-unstuck EMA band              | `EMA_low`, `EMA_high` |
| `entry.threshold_base`, `entry.reentry_qty_multiplier` | Controls grid spacing and growth of re-entry quantities | `next_grid_price`, `next_grid_qty` |
| `entry.retracement_base`, `entry.*_exposure_ratio_slope`                             | Adjust trailing entry triggers via exposure & volatility  | `exposure_trigger_ratio`, `retracement` |
| `close.threshold_base`, `close.qty_fraction`    | Sizes and places recursive closes                                          | `tp_prices`, `tp_qty` |
| `close.retracement_base`, `close.threshold_exposure_ratio_slope`                             | Mirrors trailing entries but for exits                    | `threshold_close`, `retracement_close` |
| `risk.unstuck.*`                 | Loss realization rules                                    | `unstuck_allowed`, `close_price` |
| `risk.position_exposure_enforcer.threshold_ratio`, `risk.we_excess_allowance_fraction` | Per-position exposure cap                                | `target_i`, `qty` |
| `risk.total_exposure_enforcer.threshold_ratio`             | Same-side portfolio exposure repair target               | `overweight_i`, `qty` |

For worked examples on a per-parameter basis, see the comments sprinkled in
`passivbot-rust/src/entries.rs` and the optimiser notebooks under `notebooks/`.
