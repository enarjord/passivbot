# Volatility-Scaled Distances Plan

Status: proposal. No runtime behavior changes until implementation PRs land. This plan does not
override [the strategy runtime contract](../ai/features/strategy_runtime.md).

## Summary

Trailing Martingale (TM) and EMA Anchor (EA) widen price distances with EMAs of 1h and 1m log
ranges. The current form is affine: a fixed base fraction times `1 + c1h * L1h + c1m * L1m + ...`.
Distances therefore grow much more slowly than a coin's volatility.

Public 1m candle data shows that future price excursions scale almost exactly in proportion to a
coin's slow 1h volatility. So one universal config behaves very differently on calm and volatile
coins. With the public TM template, an entry threshold that equals 5.9 typical hourly ranges on
BTC equals only 2.1 on ENA.

This plan adds an opt-in `proportional` volatility-scaling mode, in which every volatility-scaled
distance is a multiple of the coin's own slow hourly range:

```text
S = L1h   (bias-corrected EMA of hourly ln(high / low), the strategy's existing 1h span)
distance = range_multiple * S   (exposure terms as specified below)
```

The existing `affine` mode stays the default and keeps its exact behavior for released configs.

A short-term regime term, a tunable scale exponent and a close-side fee floor were evaluated.
Each is deferred until a strategy-level experiment justifies it (see [Deferred
Extensions](#deferred-extensions)).

## Current Behavior

Definitions:

- The 1m log range is `ln(high / low)` of each base candle.
- The 1h log range is `ln(high / low)` of each hourly bucket.
- `L1m` and `L1h` are their EMAs, over `log_range_ema_span_minutes` and
  `log_range_ema_span_1h_candles`.
- EA has separate spans: `offset_log_range_ema_span_minutes` and
  `offset_log_range_ema_span_1h_candles`.

`calc_dynamic_distance_multiplier` (`passivbot-rust/src/dynamic.rs`) returns:

```text
M = max(1, 1 + c1h * L1h + c1m * L1m + cWE * we_ratio)
```

| Distance | Current formula |
|---|---|
| TM entry threshold | `threshold_base_fraction * M(threshold coefficients, threshold_exposure_ratio_coefficient)` |
| TM entry retracement | `retracement_base_fraction * M(retracement coefficients, retracement_exposure_ratio_coefficient)` |
| TM close threshold | `threshold_base_fraction + threshold_exposure_ratio_coefficient * we_ratio + c1m * L1m + c1h * L1h` (additive, signed, computed in `closes.rs` without `M`) |
| TM close retracement | `retracement_base_fraction * M(retracement coefficients)` |
| EA offset | `offset_fraction * M(offset coefficients)` |
| EA inventory shift | `inventory_offset_exposure_coefficient * signed_we_ratio` (absolute price fraction, not volatility-scaled) |

Branch semantics that any new mode must preserve:

- **Trailing close:** a close threshold at or below zero waives the threshold gate (trailing
  starts immediately). The reversal is still required.
- **Grid close:** with a close retracement at or below zero, the dispatcher selects a grid close.
  The signed threshold then sets a limit price relative to the position average. An exposure
  coefficient of exactly zero selects the full close quantity.
- **Passive entries:** an entry retracement at or below zero means passive recursive entries.
- **Recomputation:** distances are recomputed from the current position average and exposure
  after every fill.

## Why The Affine Form Underscales

These figures use the public template `configs/examples/default_trailing_martingale_long.json`
at the measured mean log ranges of BTC and ENA. Data: Binance USDT perpetuals, 2023-05-26 to
2026-05-26, exposure ratio 0.

| | BTC | ENA | ENA / BTC |
|---|---|---|---|
| Mean hourly log range | 0.0068 | 0.0204 | 3.0 |
| Mean `L1m` | 0.00070 | 0.00241 | 3.4 |
| Entry threshold multiplier | 1.048 | 1.150 | 1.10 |
| Entry threshold, in mean hourly ranges | 5.9 | 2.1 | |
| Entry retracement multiplier | 1.18 | 1.56 | 1.32 |
| Close threshold fraction | 0.0044 | 0.0193 | 4.4 |
| Close retracement multiplier | 1.18 | 1.57 | 1.33 |

Causes:

1. **Entry multipliers cannot become proportional within their bounds.** `1 + c * L` is
   proportional to `L` only when `c * L >> 1`. The long-side bound for the entry coefficients is
   100. At that cap, BTC's volatility term is still about 0.75, so the `1` dominates. The
   `max(1, ...)` floor also means volatility can only widen distances, never tighten them.
2. **The additive close threshold can already be proportional.** It needs a zero base, a zero 1m
   coefficient and `c1h = k`, which fits inside the 1h coefficient bound of 10. The public
   template is more than proportional because its base is negative. Measured as a calibrated
   touch rate (E3), it is too wide on volatile coins relative to calm ones.
3. **1m and 1h are nearly collinear across coins.**
   - The ratio `L1m / L1h` averages 0.110 with CV 0.047.
   - It rises slightly with volatility: correlation +0.67 with `L1h`, so `L1m ~ L1h^1.12`.
   - Across coins, both coefficients act on nearly the same signal. They are weakly identified
     for the optimizer.

## Evidence

Data: Binance USDT-margined perpetual 1m candles for 25 coins (AAVE, ADA, ATOM, AVAX, BCH, BNB,
BTC, DOGE, DOT, ENA, ETH, FIL, HBAR, HYPE, INJ, LINK, LTC, NEAR, SOL, SUI, TRX, UNI, XLM, XRP,
ZEC). Evaluation window 2023-05-26 to 2026-05-26, with a 120-day warmup. Each coin is used from 60
days after its first candle.

Notation:
- `sigma_slow` is an EMA of hourly log range with a span of 2,600 hours.
- Forward excursions start at the hour after each hourly close, so predictors never see the
  target:
  - MAE (maximum adverse excursion, downside): `ln(close / min low)` over the next `h` hours.
  - MFE (maximum favorable excursion, upside): `ln(max high / close)` over the next `h` hours.

Limitations:
- All coins are surviving large-caps with shared market shocks. The results describe this
  universe, not memecoins or delisted markets.
- The experimental EMAs skip zero-range pre-listing hours and seed from the first positive range.
  A sensitivity check keeps flat hours after listing and uses a bias-corrected EMA. It gives a
  24h MAE `beta` of 0.954 (versus 0.955) and an E3 entry CV of 0.055 (unchanged).

### E1. Scale structure

- Mean hourly log range spans 0.0053 (TRX) to 0.0204 (ENA), a 3.8x spread.
- Variance of `ln(sigma_slow)` is 0.087 across coins and 0.041 within a coin over time.
  Cross-coin differences dominate.
- `L1m / L1h` is 0.110 with CV 0.047. Its correlation with `L1h` is +0.67, and the slope of
  `ln(L1m)` on `ln(L1h)` across coins is 1.12.

### E2. Elasticities

**Cross-coin elasticity `beta`.** This is the slope of `ln(mean excursion)` on
`ln(mean sigma_slow)` across 25 coins, using non-overlapping samples with a stride equal to the
horizon:

| Horizon | MAE `beta` (SE) | MFE `beta` (SE) | First / second half, MAE |
|---|---|---|---|
| 4h | 0.97 (0.016) | 0.99 (0.015) | 0.96 / 0.96 |
| 24h | 0.95 (0.026) | 0.93 (0.025) | 0.95 / 0.94 |
| 72h | 0.98 (0.025) | 0.88 (0.029) | 0.96 / 0.96 |

**Intercept.** A linear fit `mean X = a + b * sigma_slow` across coins has R² 0.98–0.995. The
intercept ranges from −2.8% to +7.3% of the mean excursion. A fixed fractional intercept has no
material cross-coin support.

**Within-coin regime response.** This is the slope of `ln(excursion / coin mean)` on
`ln(fast / slow)` in binned means, with coin fixed effects:

| Horizon | `L1h` span 24 | `L1h` span 168 | `L1m` span 400 |
|---|---|---|---|
| MAE 4h | 0.84 | 1.00 | 0.77 |
| MAE 24h | 0.56 | 0.73 | 0.51 |
| MAE 72h | 0.30 | 0.44 | 0.26 |

- The response is real and horizon-dependent.
- Explained variance of individual hourly observations is only 0.02–0.12.
- These slopes normalize by each coin's full-window mean. They do not directly estimate an
  exponent on a ratio to the current `L1h`, so they motivate further testing rather than a
  shipped coefficient.

### E3. Barrier-touch equivalence

E3 measures one-sided barrier touches over 24h, not order fills. Each rule's global constant is
calibrated so that the pooled touch probability is 0.30. A coin-invariant rule gives every coin
the same probability.

**Entry-side scale** (MAE):

| Rule | Touch probability across coins | CV |
|---|---|---|
| Fixed fraction | 0.07–0.52 | 0.323 |
| Template entry-threshold multiplier | 0.08–0.50 | 0.303 |
| Illustrative large affine coefficients (`c1h = 38`, `c1m = 25`) | 0.11–0.44 | 0.238 |
| `sigma_ref * (S / sigma_ref)^0.5` | 0.15–0.42 | 0.185 |
| `sigma_ref * (S / sigma_ref)^0.75` | 0.21–0.37 | 0.106 |
| **`S = L1h`, span 2,600** | **0.24–0.32** | **0.055** |
| `S = L1h`, span 168 | | 0.045 |
| `sigma_ref * (S / sigma_ref)^1.25` | 0.21–0.36 | 0.115 |
| `L1h * clamp(L1m / (0.11 * L1h), 0.25, 4)^0.5` | | 0.060 |
| `L1h * clamp(L1m / (0.11 * L1h), 0.25, 4)^1` | | 0.097 |

**Close threshold** (fractional upside move). The template uses its actual additive close
formula at exposure ratio `w`:

| Rule | `w = 0` | `w = 0.5` | `w = 1` |
|---|---|---|---|
| Template additive close: touch probability (CV) | 0.24–0.57 (0.231) | 0.23–0.61 (0.267) | 0.23–0.66 (0.306) |
| Proportional to `L1h`: touch probability (CV) | 0.27–0.33 (0.054) | same | same |

- With proportional entries, BTC and ENA both touch at about 0.30. With the template's entry
  multiplier, BTC touches at 0.11 and ENA at 0.50.
- With the template close, BTC touches at 0.43 and ENA at 0.25.
- A 1m regime term built on a fixed `L1m / L1h` constant worsens cross-coin invariance, because
  `L1m / L1h` itself rises with volatility. MFE CV rises from 0.054 to 0.082 at exponent 0.5 and
  to 0.121 at exponent 1.

### E4. Fixed-template backtests

#### Setup

- Public TM long template, 12 coins (TRX, BTC, BNB, ETH, LTC, XRP, DOT, AVAX, AAVE, NEAR, INJ,
  ZEC), single-coin scenarios, 2023-05-26 to 2026-05-26.
- Single position, `total_wallet_exposure_limit_ratio = 0.3`, unstuck disabled.
- Proportional scaling is emulated with existing code: 1h coefficient 1e4 and a reduced base.
- All four TM distances are scaled by `k` ∈ {0.5, 0.7, 1.0, 1.4, 2.0}.

#### Results

- **Activity.** Fill-count CV across coins is 0.13–0.26 for affine, 0.05–0.23 for static
  proportional (span 2,600), and 0.06–0.25 for proportional with span 168. Proportional scaling
  equalizes activity only at the wider settings: CV 0.05 at `k = 2`, but 0.23 at `k = 0.5`.
- **Return per ulcer.** With the template's other parameters fixed, proportional variants do not
  beat affine. The best affine setting reaches mean EW CAGR 0.041 at mean ulcer 0.0026. The best
  proportional setting reaches 0.025 at 0.0037.
- **This test cannot validate the proposal:**
  - The template's other parameters were co-tuned with affine distances.
  - The emulation removes the entry exposure response. With `1 + 1e4 * L1h + cWE * w`, full
    exposure widens the entry threshold by about 1.6% instead of about 210%.
  - The emulated close keeps a fractional exposure slope.

### E5. Equal-budget optimization

- An emulated equal-budget optimizer comparison was started and then stopped. No emulation built
  from existing parameters reproduces `k * L1h * (1 + c * w)` across coins:
  - Rescaling the exposure coefficient matches it only at one reference volatility.
  - The exposure part of `base * (1 + A * L1h + cWE * w)` stays a fixed fraction across coins.
- The decisive comparison therefore requires the native implementation. It is a rollout gate
  below.

## Is The Optimal Formula Self-Evident?

Only for the cross-coin part.

- **Cross-coin scale.** If two coins' price paths differ mainly by a volatility scale factor,
  identical behavior requires every distance to be a constant multiple of that scale. E1–E3
  confirm this for the measured universe:
  - `beta` is 0.88–0.99 and stable across halves.
  - The intercept is near zero.
  - The fixed-`L1h`-multiple rule equalizes touch rates.

  So proportionality to `L1h` is the principled form, and `beta` is fixed at 1.
- **Short-term regime response.** This is not self-evident. Its strength depends on the horizon,
  and the 1m-based form needs a same-unit normalization to avoid leaking cross-coin elasticity.
  The `L1h` span already acts as a regime control: a short span reacts faster.
- **Fees.** A fixed round-trip fee matters most for small close distances on calm coins. That is
  a property of the close exit, not of the scale. It should be handled by an explicit close-only
  floor if experiments show a need, not by lowering `beta`.

## Proposed Design

### Scale

```text
S = L1h_bc
```

- `L1h_bc` is the bias-corrected EMA of hourly `ln(high / low)` over the strategy's
  `log_range_ema_span_1h_candles`.
- `beta` is fixed at 1.
- There is no `sigma_ref`, `kappa`, clamp or 1m dependency.
- The 1h span stays tunable. Proposed `proportional` bounds are [24, 3000] hourly candles.

**Bias correction is required.** The runtime log-range EMAs start at numerator 0 and denominator
1, and the update keeps the denominator at 1. They are plain zero-seeded EMAs. Affine mode hides
this inside its `1 + ...` term. In proportional mode a zero-seeded scale would open distances
too tight. At the public warmup `activation_span_fraction` of 0.3, about 55% of the EMA weight
still sits on the zero seed when trading starts.

Proportional mode must use a bias-corrected value, for example a denominator that starts at 0,
or division by `1 - (1 - alpha)^n` with a sample counter. It should keep the existing warmup
gate. Released affine behavior must not change.

### Trailing Martingale

`w` is the existing exposure ratio, the wallet exposure divided by the effective wallet exposure
limit.

| Distance | `proportional` formula | Fields |
|---|---|---|
| Entry threshold | `threshold_range_multiple * S * (1 + threshold_exposure_ratio_coefficient * w)` | new multiple; existing dimensionless exposure coefficient |
| Entry retracement | `retracement_range_multiple * S * (1 + retracement_exposure_ratio_coefficient * w)` | new multiple; existing exposure coefficient |
| Close threshold | `S * (threshold_range_multiple + threshold_exposure_ratio_range_multiple * w)` | new signed multiple; renamed exposure slope in range-multiple units |
| Close retracement | `retracement_range_multiple * S` | new multiple |

Rules:

- **No `max(1, ...)` floor** in proportional mode. Distances can tighten in calm regimes.
- **Branches are preserved:**
  - A close threshold at or below zero means immediate trailing when retracement is positive. It
    sets a signed grid limit when retracement is at or below zero.
  - A retracement multiple at or below zero means passive or grid behavior.
  - `threshold_exposure_ratio_range_multiple == 0` keeps the existing full-close-quantity rule.
  - Trailing-enabled predicates test the range multiples instead of the base fractions.
- **Position averaging stays scale-free.** All price distances use the same `S` and the
  quantity multipliers are dimensionless, so a calm coin and a volatile coin trace the same grid
  in units of `S`.

Proposed initial optimizer bounds for the long side, to be confirmed in the implementation PR:

| Field | Bounds |
|---|---|
| entry `threshold_range_multiple` | [0.5, 20] |
| entry `retracement_range_multiple` | [0, 5] |
| close `threshold_range_multiple` | [-2, 4] |
| close `threshold_exposure_ratio_range_multiple` | [-4, 0] |
| close `retracement_range_multiple` | [0, 3] |

The entry exposure coefficients keep their current bounds.

Per side, TM's volatility parameters drop from 4 base fractions, 8 log-range coefficients and a
fractional close exposure slope to 4 range multiples and 1 close exposure multiple.

### EMA Anchor

EA quotes are offsets from EMA bands. Two terms move them:

```text
offset          = offset_range_multiple * S_EA
inventory_shift = inventory_offset_exposure_range_multiple * S_EA * signed_we_ratio
```

- `S_EA` is the bias-corrected EMA over `offset_log_range_ema_span_1h_candles`.
- In the public EA template, the inventory shift at full exposure is 0.258. The effective offset
  is about 0.027 on BTC and 0.041 on ENA, from `0.0195 * (1 + 52 * L1h + 7.5 * L1m)` at mean
  ranges. The inventory term dominates once a position is open. Scaling only the offset would
  leave quotes coin-dependent, so in proportional mode both terms must scale with `S_EA`.
- Every site that reads `offset_fraction` directly must use the effective offset `offset_range_multiple * S_EA`:
  - Forager EMA-readiness scoring
  - one-way long/short arbitration
  - the EA Metal kernel's equivalents
- For `offset_log_range_ema_span_1h_candles`, the Rust parameter seed bounds are [1, 672]. The
  public EA template uses 3,452, with optimizer bounds [24, 3600]. The implementation PR must
  reconcile these.
- EA ships after TM, and only after an EA-specific measurement (rollout step 5).

### Out Of Scope

These distances stay as they are:

- the TM initial-entry EMA gate (`initial_ema_distance_fraction`)
- unstuck EMA distances
- the Forager `log_range` score weight

They can be considered after proportional mode is validated. The Forager weight was tuned when a
larger log range meant a tighter relative grid, so it needs retuning if templates switch.

## Readiness And Error Handling

Follow [the error contract](../ai/error_contract.md).

- **Required inputs.** Proportional mode requires a positive 1h span and a ready, bias-corrected
  `L1h` for every volatility-scaled distance. It does not require `L1m` for distances.
- **Validation.** The scale function rejects negative or non-finite `L1h` before use.
- **Flat input.** A finite `L1h == 0` after warmup, from a genuinely flat series, defers only the
  volatility-dependent order intents, with an observable `StrategyInputUnavailable` reason.
  - Protective and risk paths, such as unstuck, equity hard stop and exposure enforcers, continue
    unchanged.
  - Backtests must not abort on a flat hour. They record the deferral.
  - Orders resume on the next positive range.
- **Live warmup.** Live warmup and candle requirements are derived from the mode, not from the
  presence of affine coefficients. Spans up to 3,000 hours must work with exchange pagination.

## Config Schema

```json
"trailing_martingale": {
  "volatility_scaling": {"mode": "proportional"},
  "log_range_ema_span_1h_candles": 720,
  "entry": {
    "threshold_range_multiple": 4.0,
    "threshold_exposure_ratio_coefficient": 2.0,
    "retracement_range_multiple": 0.2,
    "retracement_exposure_ratio_coefficient": 0.3
  },
  "close": {
    "threshold_range_multiple": 0.6,
    "threshold_exposure_ratio_range_multiple": 0.0,
    "retracement_range_multiple": 0.4
  }
}
```

- **The mode belongs to the strategy side.** Omitted means `affine`. Coin overrides may change
  range multiples and exposure terms, but not the mode.
- **Hydration is mode-aware.** Hydration resolves global and side inheritance, then inserts only
  the active mode's defaults. The inactive mode's fields and optimizer bounds are rejected with
  their full field path.
- **Affine is untouched.** Released v9 configs and migrated v8 configs keep `affine` and
  byte-identical behavior. `migrate-config-v9` is unchanged.
- **No automatic conversion.** No exact affine-to-proportional mapping exists. A helper may
  suggest starting multiples from a config's distances at a chosen reference volatility.
- **Optimizer and caches.** Optimizer candidate encoding, GPU parameter packing, cache keys and
  result resume include the mode.

## Implementation Surface

- **Rust runtime:**
  - `dynamic.rs`: a proportional scale helper.
  - `entries.rs`: entry distances and trailing/passive predicates.
  - `closes.rs`: threshold and retracement, the grid/trailing dispatcher, close quantity
    selection, and the threshold-term diagnostics.
  - `strategies/mod.rs`: EMA requirement and trailing predicates, and the effective initial
    entry offset.
  - `strategies/ema_anchor.rs`: offset and inventory shift.
  - `strategies/spec.rs`: parameters, defaults and bounds by mode.
  - `orchestrator.rs`: readiness, Forager EA readiness and one-way arbitration.
  - `backtest.rs`: bias-corrected log-range EMA state for proportional mode.
  - `config_prefilter.rs`: distance estimates, and requiring a positive probe `L1h` in
    proportional mode.
  - `types.rs`, `python.rs`: plumbing and quote-series helpers.
- **GPU:**
  - TM Metal kernel: inline threshold, retracement and close formulas, the static decimal-proof
    masks, and the parameter and override column layouts.
  - EA Metal kernel: offset, inventory shift and readiness.
  - `src/optimization/gpu/model.py`: packing.
  - CUDA is generated from the Metal source by `src/optimization/gpu/cuda_kernel.py`.
- **Python:**
  - config field registry and metadata, strategy hydration and inheritance, prefilter defaults
  - live warmup requirement derivation in `src/passivbot.py`
  - monitor and trailing inspection or diagnostics tools
  - `src/ema_anchor_analysis.py`
- **Docs:** the strategy runtime contract, the generated config reference, the configuration
  guide and `CHANGELOG.md`.

## Validation

- **Unit tests** for the scale helper:
  - proportionality
  - bias correction against a reference EMA
  - zero and non-finite handling
  - exposure terms
  - close sign and branch semantics, including grid close and full-close-quantity selection
- **Affine regression.** Golden fixtures from released configs must stay byte-identical.
- **Parity.** CPU, Metal and generated-CUDA parity must match on order type, rounded price,
  quantity and fill sequence. Fixtures cover both strategies, the supported sides, near-equality
  thresholds, zero retracement, exposure above one and a young EMA. Unsupported combinations are
  rejected explicitly.
- **Config tests:**
  - omitted-mode v9 configs
  - migrated v8 configs
  - mode inheritance and coin overrides
  - round-trips
  - optimizer encoding and resume

## Rollout

1. **This plan.**
2. **TM long proportional mode** in Rust, with bias-corrected `L1h`, readiness and the tests
   above.
3. **GPU kernels, optimizer bounds and the prefilter** for TM.
4. **Equal-budget optimization A/B.** This gate is required before any template switch:
   - Native `affine` against native `proportional`, with identical coins, windows, objectives,
     limits and evaluation budgets, and repeated optimizer seeds.
   - Report full return/risk fronts and per-coin dispersion (min and IQR of CAGR, ulcer, fill
     count) on the training window, on held-out coins, and once on a sealed later window.
   - Include portfolio scenarios with Forager and several positions.
   - Switch the TM template only if `proportional` wins.
5. **EA proportional mode.** First measure, across the same coins:
   - lower-band distance in hourly ranges
   - the inventory share of quote shift

   Then implement, and run the same A/B for EA.
6. **Short side** after long-side validation.
7. **Move durable rules** into the strategy runtime contract and generated config reference.
   Mark this plan historical.

## Deferred Extensions

Each extension needs a strategy-level out-of-sample win over plain `S = L1h` before it is added.

- **Regime term.** `S = L1h * clamp(R, 0.25, 4)^gamma`, where `R` is a same-unit ratio:
  - either `L1m_fast / L1m_slow`, which needs an additional slow 1m EMA,
  - or `L1h_fast / L1h_slow`.

  Requirements:
  - Use separate `gamma_entry` and `gamma_close`, defaulting to 0. Shared widening of closes
    during spikes raises the rebound needed to exit at peak exposure.
  - Hold the `L1h` span matched across arms so the span cannot imitate `gamma`.
  - Do not use the fixed `L1m / (0.11 * L1h)` ratio. It leaks cross-coin elasticity (E3), and it
    is biased when `candle_interval_minutes > 1`, because the "1m" EMA then measures base-candle
    ranges.
- **Tunable `beta`.** Add it only if a free `beta` beats `beta = 1` out of sample. Do not allow
  it as a coin override.
- **Close fee floor.** An optional close-only floor applied only when the configured threshold is
  positive, so it preserves immediate-trailing and signed grid semantics. If a guaranteed net
  profit is required, the check must use the rounded executable price after retracement and
  fees.
- **Robust scale.** A rolling median or quantile of hourly range, to resist single crash candles.
  This needs new state in live, backtest and GPU code. The slow EMA span already damps single
  candles.

## Rejected Alternatives

- **Per-coin parameter overrides fitted to each coin's history.** These capture scale with many
  free values, overfit, and go stale when a coin's volatility changes.
- **A new strategy kind.** The order logic is unchanged and only distance scaling differs.
- **Wider affine coefficient bounds.** These can approximate proportional entries with a tiny
  base and huge coefficients. They keep weakly identified coefficient pairs and cannot scale the
  exposure terms with volatility.
- **The first draft's power law** `sigma_ref * (L1h / sigma_ref)^beta * clamp(L1m / (kappa *
  L1h))^gamma`. It has more parameters than the evidence supports, and its fixed `kappa` worsens
  cross-coin invariance.
