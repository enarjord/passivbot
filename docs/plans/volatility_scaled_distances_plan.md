# Volatility-Scaled Distances Plan

Status: partially implemented on `v9` — rollout steps 2–3 (additive distance formula, field
renames, bias-corrected strategy log-range EMAs, and v8/v9 config migration) have landed; follow-up
steps 4–5 (template/bounds re-optimization gate and EA measurement) remain open. This plan does not
override [the strategy runtime contract](../ai/features/strategy_runtime.md).

## Summary

Trailing Martingale (TM) and EMA Anchor (EA) widen price distances with EMAs of 1h and 1m log
ranges. Today each multiplicative distance is a base fraction times
`1 + c1h * L1h + c1m * L1m + cWE * w`. Multiplied out, this is already an additive formula:

```text
base * (1 + c1h * L1h + c1m * L1m + cWE * w)
  = base + (base * c1h) * L1h + (base * c1m) * L1m + (base * cWE) * w
```

The slopes are tied to the base. A config cannot have a small base and a steep volatility slope
without huge coefficients, and the public bounds cannot reach the distances that scale with a
coin's volatility. Public 1m candle data shows that future price excursions scale almost exactly
in proportion to a coin's slow 1h volatility (E1–E3, E6–E7). Distances that grow much more slowly
than volatility make one universal config behave very differently on calm and volatile coins. With
the public TM template, an entry threshold of 5.9 typical hourly ranges on BTC is only 2.1 on ENA.

This plan replaces the multiplicative form with **one additive formula**, with independent
absolute slopes:

```text
distance = base + max(0, s1h * L1h + s1m * L1m + sWE * w)
```

- **Applies to TM entry thresholds and retracements, the TM close retracement and the EA offset.**
  The TM close threshold is already additive and signed. Only its fields are renamed.
- **No modes and no legacy runtime path.** The current formula is an exact special case. Every
  existing config converts by algebra: `slope = coefficient * base`.
- **Proportional scaling becomes reachable:** set `base = 0` and `s1m = 0`, and the distance is
  `s1h * L1h`. Decoupled intercepts, which E5 favored on held-out coins, need no new parameters.
- **Both 1h and 1m terms stay,** so migration is exact. Bounds of `[0, 0]` disable the 1m term.
- **Affected fields are renamed.** Coefficients become `*_slope` and all five distance bases use
  `*_base`. A config written for either
  formula can then be identified from its field names alone. One shipped converter,
  `migrate-config-v9`, handles released v8 configs and v9 configs written before this change.
- **Log-range EMAs become truly bias-corrected.** This is a deliberate, documented behavior
  change for every config during EMA warmup.
- **Optimizer bounds convert best effort,** because a slope's range is a product of two
  optimized ranges.

The strategy-level evidence is mixed (E5: CPU, 512 evaluations per arm, 2 seeds):

- **Cross-coin consistency.** Volatility-scaled settings roughly halve fill-count CV on every
  split. Per-coin CAGR IQR improves on most splits, but not all: `proportional` widens it on the 16
  held-out coins (0.059 vs 0.050), and narrows it only slightly on the 4 held-out coins.
- **Portfolio stability.** In a 4-position Forager check on held-out coins, every config with free
  intercepts and 5 of 6 with zero intercepts had positive EW CAGR, versus 3 of 6 for today's
  settings.
- **Return/risk hypervolume.** Today's settings keep the larger hypervolume at the looser ulcer
  cap (`u <= 0.20`) on 4 of 5 evaluation splits.

Because the new formula contains today's behavior exactly, the open question is no longer which
formula ships. It is which **bounds and template** to use. The rollout gate re-optimizes the
template inside the new bounds and switches it only on an out-of-sample win over the migrated
current template.

Short-term regime terms, a tunable scale exponent, an exposure-volatility interaction and a
close-side fee floor stay deferred (see [Deferred Extensions](#deferred-extensions)).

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

Branch semantics that the new formula must preserve:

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

### E5. Native prototype equal-budget optimization (3-arm A/B/C)

An earlier emulated optimizer comparison was stopped because no emulation built from existing affine
parameters reproduces `k * L1h * (1 + c * w)` across coins. To obtain a direct strategy-level test,
a minimal CPU-only Rust prototype implemented a unified bias-corrected `L1h` mode (no `L1m` term, no
`max(1, ...)` floor, preserving `<= 0` trailing/grid and `b == 0` full-close-quantity semantics)
supporting two arms through one code path alongside untouched `affine`:

- **`affine`**: existing runtime formulas and public template bounds, with 1h span bounds matched to
  `[24, 3000]`.
- **`proportional` (`a = 0`)**: `entry = k * S * (1 + c * w)`, `close_thr = S * (k + b * w)`,
  `close_ret = k * S`, with bounds `k_et in [0.5, 20]`, `k_er in [0, 5]`, `k_ct in [-2, 4]`,
  `b_ct in [-4, 0]`, `k_cr in [0, 3]` and current exposure-coefficient bounds.
- **`additive` (decoupled intercept + slope)**: `entry_thr = (a_et + k_et * S) * (1 + c_et * w)`,
  `entry_ret = (a_er + k_er * S) * (1 + c_er * w)`, `close_thr = a_ct + S * (k_ct + b_ct * w)`,
  `close_ret = a_cr + k_cr * S`, with identical `k`, `c`, `b` and span bounds plus `a_et in [0, 0.05]`,
  `a_er in [0, 0.02]`, `a_cr in [0, 0.01]` and signed `a_ct in [-0.03, 0.03]`.

In this experiment, `affine` is today's formula with today's bounds. That is exactly the additive
formula with converted values and product-envelope bounds, apart from bias correction. The
`proportional` and `additive` arms used a prototype formula with an exposure interaction, which
this plan defers (see [Deferred Extensions](#deferred-extensions)).

#### Setup

- Training: 8 Binance USDT perpetuals (`TRX, BTC, BNB, ETH, XRP, AVAX, NEAR, ZEC`), single-coin
  scenarios, `2024-05-26` to `2026-05-26`, `max_positions = 1`, `total_wallet_exposure_limit_ratio =
  0.5`, unstuck disabled.
- Optimizer: CPU pymoo NSGA-II, `population_size = 64`, equal budget of `512` evaluations (8
  generations) per arm, repeated across 2 independent seeds (`20261201`, `20261202`).
- Objectives: maximize mean EW CAGR, minimize mean ulcer. Limits: `backtest_completion_fraction >=
  1.0` (min), `drawdown_max_fraction_strategy_equity <= 0.6` (max).
- Out-of-sample evaluation on 5–6 representative Pareto configs per run (spanning lowest ulcer,
  matched ulcer caps `0.005`, `0.01`, `0.02`, `0.05`, and highest CAGR; 11–12 configs per arm across
  both seeds):
  - **Earlier year (`2023-05-26` to `2024-05-26`)** on the 8 training coins.
  - **4 held-out Binance coins** (`AAVE, DOT, INJ, LTC`) on both `2024–2026` and `2023–2024`.
  - **16 held-out Binance coins** (`AAVE, ADA, ATOM, BCH, DOGE, DOT, ENA, FIL, HBAR, INJ, LINK, LTC,
    SOL, SUI, UNI, XLM`) on `2024–2026`.
  - **4-position Forager portfolio** (`max_positions = 4`, `total_wallet_exposure_limit_ratio = 1.0`,
    unstuck disabled) on the 16 held-out coins (`2024–2026`), tested on 3 representative configs
    (low/mid/high risk) per seed (6 per arm).

#### Fronts and out-of-sample comparison

2D hypervolume `HV` is measured over `(mean EW CAGR > 0, mean ulcer < ref)` pooled as the mean
across seeds (individual seeds in parentheses). `fillCV` and `IQR_EW` are medians across each arm's
representative configs; zero liquidations occurred in any arm or split.

| Evaluation split | Arm | `HV(u<=0.05)` (s1, s2) | `HV(u<=0.10)` (s1, s2) | `HV(u<=0.20)` | `fillCV` | `IQR_EW` |
|---|---|---|---|---|---|---|
| In-sample: 8 train coins (`2024–2026`) | `affine` | **0.00624** (0.00608, 0.00640) | **0.01528** (0.01462, 0.01595) | **0.03364** | 0.337 | 0.102 |
| | `proportional` | 0.00361 (0.00401, 0.00321) | 0.00977 (0.01011, 0.00944) | 0.02345 | **0.137** | **0.047** |
| | `additive` | 0.00404 (0.00379, 0.00428) | 0.01201 (0.00984, 0.01417) | 0.02946 | 0.197 | 0.048 |
| OOS time: 8 train coins (`2023–2024`) | `affine` | 0.00444 (0.00466, 0.00422) | 0.01273 (0.01184, 0.01362) | **0.05277** | 0.269 | 0.077 |
| | `proportional` | 0.00482 (0.00455, 0.00510) | **0.01410** (0.01435, 0.01386) | 0.03266 | **0.186** | **0.037** |
| | `additive` | **0.00499** (0.00553, 0.00445) | 0.01363 (0.01673, 0.01053) | 0.03091 | 0.210 | 0.042 |
| OOS coins: 4 Binance (`2024–2026`) | `affine` | **0.00548** (0.00413, 0.00683) | **0.01290** (0.00901, 0.01679) | **0.02805** | 0.178 | 0.044 |
| | `proportional` | 0.00372 (0.00306, 0.00439) | 0.00811 (0.00653, 0.00969) | 0.01689 | **0.098** | 0.040 |
| | `additive` | 0.00410 (0.00449, 0.00371) | 0.00915 (0.01034, 0.00796) | 0.01961 | 0.142 | **0.020** |
| Double OOS: 4 Binance (`2023–2024`) | `affine` | **0.00773** (0.00804, 0.00741) | 0.01642 (0.01714, 0.01569) | **0.04907** | 0.174 | 0.072 |
| | `proportional` | 0.00630 (0.00537, 0.00722) | 0.01660 (0.01702, 0.01618) | 0.03819 | **0.097** | **0.019** |
| | `additive` | 0.00568 (0.00602, 0.00534) | **0.01691** (0.01871, 0.01512) | 0.04047 | 0.158 | 0.021 |
| OOS coins: 16 Binance (`2024–2026`) | `affine` | 0.00316 (0.00344, 0.00289) | 0.00758 (0.00769, 0.00748) | 0.01643 | 0.238 | 0.050 |
| | `proportional` | 0.00213 (0.00230, 0.00197) | 0.00630 (0.00532, 0.00727) | 0.01464 | 0.131 | 0.059 |
| | `additive` | **0.00334** (0.00334, 0.00334) | **0.00797** (0.00835, 0.00758) | **0.01785** | **0.123** | **0.027** |

Mid-front generalization (`0.002 <= IS ulcer <= 0.06`, 8 configs per arm) and 4-position Forager
portfolio evaluation on the 16 held-out coins (6 configs per arm):

| Arm | IS med `EW/Ulcer` | OOS-16 med `EW/Ulcer` (med Ulcer) | Portfolio positive | Portfolio med EW CAGR | Portfolio med Ulcer | Portfolio med maxDD |
|---|---|---|---|---|---|---|
| `affine` | 9.46 | 2.52 (0.0295) | 3 / 6 | +0.0275 | 0.1387 | 0.452 |
| `proportional` | 5.79 | 2.33 (0.0231) | 5 / 6 | +0.0952 | 0.0428 | 0.280 |
| `additive` | 6.79 | **4.64** (**0.0165**) | **6 / 6** | **+0.0985** | **0.0353** | **0.151** |

#### Where the additive optimizer puts the intercepts

Across both seeds, the `additive` optimizer did **not** drive intercepts to zero. Using each
training coin's `2024–2026` mean hourly log range `S` (`TRX 0.0054`, `BTC 0.0068`, `BNB 0.0079`,
`AVAX 0.0133`, `NEAR 0.0156`, `ZEC 0.0190`), the median Pareto-front intercept `a` and its share
`a / (a + k * mean S)` (or `|a| / (|a| + |k * mean S|)` for signed close threshold) are:

| Distance | Seed 1 / Seed 2 med `a` (min..max) | Seed 1 / Seed 2 med `k` | Calm share (`TRX, BTC, BNB`) | Volatile share (`AVAX, NEAR, ZEC`) |
|---|---|---|---|---|
| Entry threshold | `+0.028` / `+0.032` (`+0.010..+0.045`) | `8.8` / `7.7` | 0.31 / 0.34 (`TRX 0.38–0.40`, `BTC 0.33–0.35`, `BNB 0.30–0.32`) | 0.15 / 0.18 (`AVAX 0.20–0.21`, `NEAR 0.17–0.19`, `ZEC 0.15–0.16`) |
| Entry retracement | `+0.0061` / `+0.0080` (`+0.0015..+0.0182`) | `1.3` / `2.2` | 0.38 / 0.37 (`TRX 0.41–0.44`, `BTC 0.36–0.39`, `BNB 0.33–0.35`) | 0.21 / 0.20 (`AVAX 0.22–0.24`, `NEAR 0.20–0.21`, `ZEC 0.17–0.18`) |
| Close threshold | `+0.0089` / `+0.0217` (`-0.0089..+0.0286`) | `3.8` / `1.6` | 0.35 / 0.56 (`TRX 0.41–0.59`, `BTC 0.35–0.53`, `BNB 0.32–0.49`) | 0.18 / 0.34 (`AVAX 0.22–0.36`, `NEAR 0.19–0.33`, `ZEC 0.16–0.29`) |
| Close retracement | `+0.0040` / `+0.0005` (`+0.00001..+0.0083`) | `0.47` / `1.38` | 0.56 / 0.04 (seed-dependent) | 0.34 / 0.02 (seed-dependent) |

#### Interpretation and caveats

- **Return/risk is mixed. `affine` is not dominated.**
  - `affine` has the larger hypervolume in sample at every cap.
  - At the loosest cap (`u <= 0.20`) it also leads on the earlier year (`0.0528` vs
    `0.0327`/`0.0309`), on both 4-coin held-out splits, and in sample. Only on the 16 held-out
    coins does `additive` lead at that cap (`0.0179` vs `0.0164`).
  - The volatility-scaled arms lead only at tighter caps on some splits: the earlier year at
    `u <= 0.05` and `0.10`, and the 16 held-out coins.
  - Against `affine` on the 16 held-out coins, `additive` wins on seed 2 but not seed 1 at
    `u <= 0.05` (`0.00334` vs `0.00344` / `0.00289`). Its per-cap advantages there are small.
- **Fill-count dispersion improves consistently.** Both volatility-scaled arms roughly halve
  fill-count CV on every split, which matches E3 and E6. Per-coin `IQR_EW` is mixed:
  - `additive` narrows it on every split.
  - `proportional` narrows it on 4 of 5 splits. It widens it on the 16 held-out coins (0.059 vs
    0.050), and on the 4 held-out coins it narrows it only slightly (0.040 vs 0.044).
- **A plausible reading of the affine in-sample lead:** `affine` underscales volatile coins. In
  sample, `ZEC`, `NEAR` and `XRP` run aggressive grids (+16% to +61% CAGR) while calm coins sit
  near 0–2%. That lifts unweighted mean CAGR at the cost of high dispersion. In the held-out
  4-position Forager check, 3 of 6 `affine` configs were negative (median ulcer 0.139, median max
  DD 0.452). 5 of 6 `proportional` and 6 of 6 `additive` configs were positive. The portfolio
  check has only 6 configs per arm, so it is suggestive, not conclusive.
- **Free intercepts versus `a = 0`.**
  - On the 16 held-out coins, `additive` beats `proportional` on both seeds at every cap,
    including +57% at `u <= 0.05`.
  - On the earlier year, the two are essentially tied.
  - The optimizer kept positive intercepts: about 30–40% of the distance on calm coins and
    15–20% on volatile coins. That is consistent with fixed costs and minimum spacing mattering
    on calm coins, but E5 does not establish that cause.
- **Budget caveat.** 512 CPU evaluations (8 generations) per arm and 2 seeds is far below full
  optimizer runs. Training used single-coin scenarios without unstuck. These results are
  directional only. Full-budget validation remains required before any template switch.

### E6. Two-leg 1m trailing simulation

E3 measured single-barrier touches on hourly bars. To test actual threshold-then-retracement
trailing fills and time-to-fill, Passivbot's exact 1m trailing state machine was simulated over the
25 Binance coins (`2023-05-26` to `2026-05-26`, 6h start stride, ~4,370 starts per full-history
coin) across exposure buckets `w` ∈ {0.0, 0.5, 1.0}. Proportional rules match the public template's
retracement-to-threshold and exposure ratios at median volatility (`S_ref = 0.0134`), calibrated at
`w = 0` to pooled fill probability `0.50` (72h) or `0.30` (24h). Uncertainties are 95% CIs from
1,000 joint 14-day calendar block bootstrap replicates.

| Scenario (shared `w=0` calibration) | `w` | Fixed CV [95% CI] | Template affine CV [95% CI] | `prop_2600` CV [95% CI] | `prop_168` CV [95% CI] |
|---|---|---|---|---|---|
| Entry 72h, template ret/thr: fill P | 0.0 | 0.230 [0.210, 0.255] | 0.217 [0.197, 0.241] | **0.041** [0.034, 0.067] | **0.034** [0.030, 0.058] |
| Entry 72h, template ret/thr: fill P | 0.5 | 0.390 [0.352, 0.436] | 0.370 [0.334, 0.413] | 0.110 [0.089, 0.165] | **0.089** [0.076, 0.141] |
| Entry 72h, template ret/thr: fill P | 1.0 | 0.473 [0.407, 0.572] | 0.447 [0.387, 0.533] | 0.204 [0.165, 0.295] | **0.179** [0.145, 0.260] |
| Entry 72h, template ret/thr: mean TTF | 0.0 | 0.128 (BTC 34.3h, ENA 20.1h) | 0.118 (BTC 34.2h, ENA 21.0h) | 0.041 (BTC 26.9h, ENA 29.7h) | **0.036** (BTC 27.2h, ENA 30.1h) |
| Entry 72h, deep `ret/thr = 0.25`: fill P | 0.0 | 0.232 [0.212, 0.256] | 0.219 [0.199, 0.243] | 0.041 [0.035, 0.067] | **0.033** [0.029, 0.056] |
| Entry 24h, template ret/thr: fill P | 0.0 | 0.323 [0.297, 0.352] | 0.303 [0.278, 0.330] | 0.057 [0.044, 0.093] | **0.049** [0.039, 0.079] |
| Close 72h, template ret/thr: fill P | 0.0 | 0.244 [0.226, 0.264] | 0.050 [0.046, 0.074] | 0.046 [0.044, 0.075] | **0.041** [0.039, 0.066] |
| Close 72h, template ret/thr: mean TTF | 0.0 | 0.176 (BTC 39.9h, ENA 19.0h) | 0.061 (BTC 36.5h, ENA 28.8h) | **0.027** (BTC 30.2h, ENA 29.6h) | 0.030 (BTC 30.7h, ENA 30.7h) |
| Close 24h, template ret/thr: fill P | 0.0 | 0.379 [0.349, 0.408] | 0.109 [0.095, 0.133] | 0.059 [0.054, 0.098] | **0.054** [0.050, 0.080] |

- **Entries:** proportional scaling cuts two-leg entry fill-probability CV by 5–6x at `w = 0` and
  over 2x at `w = 1.0`, and cuts conditional mean time-to-fill CV by 3x. Results are identical for
  deep entry retracement (`ret/thr = 0.25`). Under per-bucket calibration (holding pooled P constant
  across `w`), `affine_template` CV worsens from `0.217` (`w=0`) to `0.226` (`w=1.0`) as `cWE * w`
  dilutes volatility scaling, while `prop_2600` stays flat at `0.041` across all `w`. At shared
  `w = 1.0` (deep tail, pooled `P = 0.07`), proportional slightly inverts (`BTC 0.08` vs `ENA 0.04`),
  reflecting mildly sub-linear tail excursions.
- **Closes (important nuance vs E3):** in the full two-leg trailing close at 72h, `affine_template`'s
  overscaled threshold (negative base) and underscaled retracement partially cancel, yielding
  near-tied 72h fill-probability CV (`0.050` vs `0.046` for `prop_2600`). Even so, proportional
  still cuts close 72h time-to-fill CV in half (`0.027` vs `0.061`) and halves 24h close
  fill-probability CV (`0.059` vs `0.109`, and `0.057` vs `0.091` at `w = 1.0`).

### E7. Robustness and generalization of scale results

All checks use bias-corrected `L1h` on data strictly before `2026-05-26 00:00 UTC`.

- **Calendar block bootstrap CIs (Binance 25 coins, 14-day moving blocks resampled jointly across
  coins, `B = 2,000`, accounting for shared market shocks):**
  - Cross-coin `beta` 95% CIs (30-day block CIs match within `±0.007`):
    - MAE: 4h `0.968` `[0.916, 1.012]`, 24h `0.953` `[0.883, 1.028]`, 72h `0.974` `[0.875, 1.080]`.
    - MFE: 4h `0.993` `[0.943, 1.031]`, 24h `0.934` `[0.864, 0.987]`, 72h `0.882` `[0.787, 0.955]`.
    - Joint block SEs (`0.023–0.052`) are 1.5–2x wider than naive cross-coin OLS SEs (`0.014–0.028`);
      MAE CIs include `1.0` at all horizons, while 24h/72h MFE CIs sit slightly below `1.0`.
  - E3 24h entry CV 95% CIs: `fixed` `0.323` `[0.306, 0.341]`, `affine_template` `0.303`
    `[0.287, 0.322]`, `pow0.75` `0.105` `[0.094, 0.126]`, `prop_2600` `0.055` `[0.042, 0.089]`,
    `prop_168` `0.045` `[0.037, 0.070]`, `pow1.25` `0.116` `[0.100, 0.144]`.
  - Paired CV differences (95% CI): `affine_template - prop_2600 = +0.242` `[+0.210, +0.270]`;
    `pow0.75 - prop_2600 = +0.047` `[+0.027, +0.066]`; `pow1.25 - prop_2600 = +0.059`
    `[+0.044, +0.072]`. The difference `prop_2600 - prop_168 = +0.011` `[-0.007, +0.034]` is not
    statistically distinguishable from zero.
  - E3 24h close CV 95% CIs: `template_close` `0.231` `[0.215, 0.253]` (`w=0`) to `0.306`
    `[0.287, 0.331]` (`w=1`) vs `prop_2600` `0.053` `[0.050, 0.088]` (paired difference at `w=0`:
    `+0.166`, CI `[+0.142, +0.188]`).
- **Cross-exchange replication (Bybit, 22 USDT perpetuals, `2023-05-26` to `2026-05-26`):**
  - Hourly log range spans `0.0068` (BTC) to `0.0203` (ENA), a 3.0x spread; log-scale variance is
    `0.063` cross-coin vs `0.050` within-coin.
  - `beta` (14d block 95% CI): MAE 4h `0.935` `[0.891, 0.975]`, 24h `0.950` `[0.885, 1.020]`, 72h
    `0.978` `[0.891, 1.076]`; MFE 4h `0.989` `[0.940, 1.030]`, 24h `0.957` `[0.890, 1.014]`, 72h
    `0.913` `[0.820, 0.993]`.
  - E3 24h entry CV: `fixed` `0.308`, `affine_template` `0.287` `[0.269, 0.307]` vs `prop_2600`
    `0.049` `[0.041, 0.069]` and `prop_168` `0.049` `[0.042, 0.067]`. Close CV: `template_close`
    `0.152–0.195` vs `prop_2600` `0.051` `[0.047, 0.082]`.
- **Out-of-sample coins (`MORPHO, ONDO, WLD, XMR`, frozen `k` calibrated on the 25 Binance coins):**
  - Entry 24h MAE (target `0.30`): `affine_template` gives pooled `P = 0.358`, CV `0.284`, mean
    `|P - 0.30| = 0.121` (`XMR 0.20`, `MORPHO 0.39`, `ONDO 0.42`, `WLD 0.48`); `prop_2600` gives
    pooled `P = 0.268`, CV `0.073`, mean `|P - 0.30| = 0.033` (`XMR 0.24`, `MORPHO 0.26`, `ONDO
    0.27`, `WLD 0.30`).
  - Close 24h fractional MFE: `template_close` (`w=0..1`) gives CV `0.101–0.127` (MAE `0.036–0.047`)
    vs `prop_2600` CV `0.027` (MAE `0.016`, per-coin `0.28–0.30`).
- **Leave-one-coin-out (Binance 25 coins):** dropping any single coin keeps 24h MAE `beta` in
  `[0.932, 0.969]` (most influential: TRX / HYPE), 24h MFE `beta` in `[0.923, 0.972]`, E3 entry
  `prop_2600` CV in `[0.042, 0.056]` and E3 close CV in `[0.049, 0.054]`.
- **Chronological half-split (fit `k` and `beta` on `2023-05-26` to `2024-11-25`, test frozen on
  `2024-11-25` to `2026-05-26`):**
  - 24h MAE `beta` is `0.955` in Half 1 and `0.950` in Half 2.
  - On Half 2 with frozen Half-1 `k`, entry `affine_template` gives CV `0.278` (range `0.10–0.52`,
    MAE `0.088`), `prop_2600` gives CV `0.059` (range `0.23–0.31`, MAE `0.021`), `prop_720` gives CV
    `0.048` (MAE `0.012`), and `prop_168` gives CV `0.046` (pooled `P = 0.300`, MAE `0.010`). Fitting
    `beta = 0.955` on Half 1 gives Half-2 CV `0.060` (MAE `0.019`), no meaningful gain over fixed
    `beta = 1`.

### E8. Deferred-extension and warmup evidence

- **Same-unit regime ratios out of sample (Binance 25 coins, fit `(k, gamma)` on Half 1, evaluate
  conditional touch-rate calibration across 5 volatility-regime quintiles of `L1h_24 / L1h_2600` on
  Half 2):**
  - Compared to slow `plain_1h_2600` (`gamma = 0`), a same-unit ratio `S_2600 * clamp(R, 0.25,
    4)^gamma` substantially reduces conditional regime spread without breaking cross-coin invariance
    at 4h (`entry MAE` regime spread drops from `0.301` to `0.015` with `R = L1h_24 / L1h_2600`,
    `gamma = 0.80`; `close MFE` drops from `0.293` to `0.044`, `gamma = 0.90`) and 72h (`entry MAE`
    spread `0.133 -> 0.028` at `gamma = 0.30`).
  - **However, tuning the single `L1h` span alone beats every two-span ratio at 24h:** `plain_1h_168`
    (`gamma = 0`) achieves out-of-sample `entry MAE` regime CV `0.045` (spread `0.037`, coin CV
    `0.046`) and `close MFE` regime CV `0.035` (spread `0.030`, coin CV `0.060`), outperforming both
    `L1h_24 / L1h_2600` (`entry regCV 0.055`, `close regCV 0.120`) and `L1m_400 / L1m_2600h` (`entry
    regCV 0.058`, `close regCV 0.138`).
  - Optimal `gamma` differs between entry MAE and close MFE (`0.60` vs `0.80` at 24h; `0.30` vs
    `0.65` at 72h), and same-unit `1h` ratios preserve lower cross-coin MFE CV than `1m` ratios
    (`0.060–0.094` vs `0.074–0.112` at 24h–72h). This supports deferring any regime ratio in favor
    of the tunable `L1h` span.
- **Calm-coin close fee floor (`TRX, BTC, BNB` at 5th–10th percentile of `L1h` vs round-trip maker
  fees of 4 bps VIP0, 8 bps template default, 12 bps cost-stress):**
  - 5th–10th percentile of `L1h` (span 2,600 / 720 / 168): `TRX` `35.8–38.5` / `31.5–33.4` /
    `28.2–30.5` bps; `BTC` `48.4–51.3` / `43.3–46.5` / `39.4–44.0` bps; `BNB` `55.2–58.9` /
    `45.6–50.5` / `39.8–45.0` bps.
  - At net close markup multiple `m >= 0.4`, **0.0%** of hours fall below the 8 bps round-trip
    template fee on any of the three coins (even at span 168, `p5` is `11.3` bps on TRX and `15.8`
    bps on BTC; only `8.7%` of TRX hours at span 168 dip below the 12 bps stress fee).
  - At tight net multiple `m = 0.2` (for example, `threshold = 0.6` minus `retracement = 0.4`), `TRX`
    falls to `5.6–7.2` bps at `p5` (below 8 bps RT in `14.1%–33.6%` of hours and below 12 bps in
    `74%–78%` of hours), while `BTC` and `BNB` dip below 8 bps in `0%–5.4%` of hours (below 12 bps
    in `12%–43%`). Thus a fee floor matters only for very tight net close multiples (`<= 0.2`), or
    via the more general decoupled intercept tested in E5.
- **EMA bias correction at warmup (cold-start ratios relative to converged EMA across 25 coins,
  spans 168 / 720 / 2,600):**
  - At `activation_span_fraction = 0.3` (55% weight on initial state):
    - **Zero-seeded** (current runtime `num = 0, den = 1`): mean ratio `0.413–0.437`, p10–p90
      `[0.35, 0.50]`, relative RMSE `0.565–0.589` (distances open less than half intended width).
      Even at `fraction = 1.0`, mean ratio is still `0.845–0.862` (relRMSE `0.141–0.158`).
    - **First-value-seeded** (`den` jumping to `1.0` on observation 1): unbiased on average
      (`mean 1.01–1.05`), but high variance because 55% of weight stays on hour 1: p10–p90
      `[0.68, 1.53]`, relRMSE `0.334–0.469`.
    - **True bias-corrected** (`num = alpha * x + (1 - alpha) * num`, `den = alpha + (1 - alpha) *
      den` from `num = 0, den = 0`): mean ratio `0.916–0.969`, p10–p90 `[0.78, 1.12]`, relRMSE
      `0.115–0.139` (3–4x lower RMSE than first-value seeding), tightening to relRMSE `0.033–0.040`
      at `fraction = 1.0`.

## Is The Optimal Formula Self-Evident?

Only for the cross-coin volatility slope (`beta = 1` on `L1h`), not for forcing every intercept to
zero.

- **Cross-coin scale.** If two coins' price paths differ mainly by a volatility scale factor,
  identical barrier-touch and two-leg trailing behavior requires distances proportional to that
  scale. E1–E3 and E6–E7 confirm this across exchanges (Binance and Bybit), held-out coins,
  chronological splits and leave-one-coin-out checks:
  - `beta` is `0.88–0.99` (joint block bootstrap CIs include `1.0` for all MAE horizons) and stable
    across halves (`0.955` vs `0.950`).
  - The fixed-`L1h`-multiple rule equalizes both barrier touches and two-leg trailing fill rates
    and times-to-fill.
  - Fixing `beta = 1` matches or beats a Half-1-fitted `beta` out of sample.
- **Intercepts.** Zero intercepts are not self-evidently optimal at the strategy level.
  - Pure proportional distances (`base = 0`) minimize fill-count dispersion.
  - In E5's small-budget runs, a free intercept beat `base = 0` on 16 held-out coins: +57% at
    `HV(u<=0.05)` and +27% at `HV(u<=0.10)`.
  - The optimizer placed about 30–40% intercept share on calm coins (TRX, BTC, BNB) and about
    15–20% on volatile coins (AVAX, NEAR, ZEC).
  - Fixed trading costs, minimum grid spacing on calm coins and mildly sub-linear tail excursions
    are plausible explanations, not established ones.
  - The additive formula keeps the base as a free parameter, so the optimizer decides. Bounds
    that include `base = 0` make the proportional corner reachable.
- **Return/risk versus today's settings.** This is not established. In E5, today's settings keep
  the larger return/ulcer hypervolume at the loosest cap on 4 of 5 splits. The robust advantage of
  volatility-scaled settings is cross-coin consistency and lower dispersion, plus a suggestive
  portfolio-stability result. Because the new formula contains today's behavior exactly, this
  question is settled by bounds and template selection (rollout step 4), not by the formula.
- **Short-term regime response.** E8 confirms this should remain deferred. At 24h, simply tuning
  the single `L1h` span (`168h`) beats every two-span same-unit regime ratio out of sample on both
  entry MAE and close MFE.
- **Fees.** E8 shows that calm-coin close distances stay safely above 8 bps round-trip maker fees
  for net close multiples `>= 0.4`, breaching 8 bps only at very tight net multiples (`<= 0.2`,
  such as `0.6 - 0.4`, in `14%–34%` of TRX hours). The free base already acts as a floor. A
  separate close-only fee floor is deferred.

## Proposed Design

### One formula

Every volatility-scaled distance becomes a base plus independent absolute slopes:

```text
distance = base + max(0, s1h * L1h + s1m * L1m + sWE * w)
```

- `L1h` and `L1m` are the bias-corrected log-range EMAs (see [Bias correction](#bias-correction)).
- `w` is the existing exposure ratio: wallet exposure divided by the effective wallet exposure
  limit.
- Slopes are in absolute distance units: the price fraction added per unit of log range or
  exposure ratio.
- `max(0, ...)` reproduces today's `max(1, ...)` multiplier floor exactly. For any `base >= 0`,
  `base * max(1, 1 + X) = base + max(0, base * X)`. Every current bound and template keeps
  multiplicative coefficients non-negative, so the floor never binds for them. It only preserves
  exact conversion of configs with negative coefficients. It adds no restriction the current
  formula does not already have.
- The TM close threshold keeps its existing signed, unclamped form. It is already additive, and
  only its fields are renamed.
- Proportional scaling is the corner `base = 0, s1m = 0`, which gives `distance = s1h * L1h`.
- `beta` is fixed at 1. There is no `sigma_ref`, `kappa`, regime ratio or exposure-volatility
  interaction (see [Deferred Extensions](#deferred-extensions)).

### Trailing Martingale

| Distance | New formula |
|---|---|
| Entry threshold | `threshold_base + max(0, threshold_log_range_1h_slope * L1h + threshold_log_range_1m_slope * L1m + threshold_exposure_ratio_slope * w)` |
| Entry retracement | `retracement_base + max(0, retracement_log_range_1h_slope * L1h + retracement_log_range_1m_slope * L1m + retracement_exposure_ratio_slope * w)` |
| Close threshold | `threshold_base + threshold_log_range_1h_slope * L1h + threshold_log_range_1m_slope * L1m + threshold_exposure_ratio_slope * w` (signed, unclamped, unchanged apart from names) |
| Close retracement | `retracement_base + max(0, retracement_log_range_1h_slope * L1h + retracement_log_range_1m_slope * L1m)` |

Branch semantics are preserved unchanged:

- A close threshold at or below zero means immediate trailing when retracement is positive. It
  sets a signed grid limit when retracement is at or below zero.
- A retracement at or below zero means passive or grid behavior.
- A close exposure slope of exactly zero keeps the existing full-close-quantity rule.
- Trailing-enabled predicates test the effective distance instead of only the base fraction.
  With `base = 0`, a positive slope must still enable trailing. Today a zero base disables it,
  and conversion preserves that: a zero base converts to zero slopes.

### EMA Anchor

| Term | New formula |
|---|---|
| Offset | `offset_base + max(0, offset_log_range_1h_slope * L1h_EA + offset_log_range_1m_slope * L1m_EA)` |
| Inventory shift | `inventory_offset_exposure_coefficient * signed_we_ratio` (unchanged) |

- `L1h_EA` and `L1m_EA` use the existing EA spans and become bias-corrected.
- Every site that reads `offset_fraction` directly must use the effective offset:
  - Forager EMA-readiness scoring
  - one-way long/short arbitration
  - the EA Metal kernel's equivalents
- The inventory shift stays an absolute price fraction. At full exposure it dominates the public
  EA template's offset (0.258 versus about 0.027 on BTC and 0.041 on ENA). Scaling it with
  volatility would need a new term. That is deferred until an EA-specific measurement shows it
  helps (rollout step 5).
- For `offset_log_range_ema_span_1h_candles`, the Rust parameter seed bounds are [1, 672]. The
  public EA template uses 3,452, with optimizer bounds [24, 3600]. The implementation PR must
  reconcile these.

### Bias correction

E8 quantifies three EMA initializations: zero-seeded, first-value-seeded and truly
bias-corrected. The runtimes do not all match one of them, so the implementation must audit each
path:

- **Live.** The live path obtains both log-range timeframes through the candle manager's
  normalized bootstrap. Numerator and denominator start at zero there, and the ratio is returned.
  Later samples then use a plain scalar recurrence. Live starts and restarts therefore do not show
  E8's zero-seed attenuation of about 0.42. The remaining live gap is the discarded denominator
  after bootstrap.
- **Backtest and GPU.** These paths have state initialized with denominator 1, and fall back to
  first-value seeding when the denominator is 0. They can show the zero-seeded or first-value
  behavior that E8 measures. At the public warmup `activation_span_fraction` of 0.3, about 55% of
  the EMA weight is still on the initial state when trading starts.

All 1h and 1m log-range EMAs, for TM and EA, live, backtest and GPU, switch to **one** truly
bias-corrected recurrence. That recurrence continues through any existing bounded bootstrap, so
live, backtest and GPU share the same state from the first sample:

- `new_num = alpha * x + (1 - alpha) * num` and `new_den = alpha + (1 - alpha) * den`, starting from
  `num = 0, den = 0` and returning `new_num / new_den`.
- Equivalently, divide a zero-seeded EMA by `1 - (1 - alpha)^n`.
- The existing `update_adjusted_ema` helper in `passivbot-rust/src/backtest.rs` has an early branch
  `if *denominator <= 0.0 { *numerator = value; *denominator = 1.0; return value; }`. That gives
  first-value seeding, not bias correction (relRMSE `0.33–0.47` versus `0.12–0.14` at warmup
  fraction `0.3`, E8). The implementation must not reuse that shortcut.
- The existing warmup gate stays.

This is a deliberate behavior change for every config. Converted configs reproduce today's
distances exactly once the initial state's weight has decayed, not during warmup. How large the
warmup difference is depends on each runtime's current initialization. The changelog and
the migration report must say so.

### Out Of Scope

These distances stay as they are:

- the TM initial-entry EMA gate (`initial_ema_distance_fraction`)
- unstuck EMA distances
- the Forager `log_range` score weight

The Forager weight was tuned when a larger log range meant a tighter relative grid, so it needs
retuning if templates switch to steeper slopes.

### Known limitation: candle intervals above 1 minute

When `candle_interval_minutes > 1`, the "1m" EMA measures base-candle ranges. These are larger
than 1m ranges, and not by a fixed factor across coins. A `*_log_range_1m_slope` tuned on 1m
candles therefore does not transfer to coarser backtests, and the reverse is also true. This
limitation exists today and this plan does not fix it. It needs a follow-up, either per-interval
normalization of the 1m term or rejecting non-zero 1m slopes above a 1-minute interval. Until
then, compare results only between runs with the same candle interval.

## Field Renames

Fields are renamed so that the field names alone identify which formula a config was written
for. Each generation has distinct names: v8 used `*_weight`, v9 before this change uses
`*_coefficient`, and v9 after this change uses `*_slope`. Each of the five bases also has a new name
and retains its fractional units.

| Section | Current field | New field | Conversion |
|---|---|---|---|
| TM entry | `threshold_base_fraction` | `threshold_base` | copy |
| TM entry | `threshold_log_range_1h_coefficient` | `threshold_log_range_1h_slope` | `× threshold_base_fraction` |
| TM entry | `threshold_log_range_1m_coefficient` | `threshold_log_range_1m_slope` | `× threshold_base_fraction` |
| TM entry | `threshold_exposure_ratio_coefficient` | `threshold_exposure_ratio_slope` | `× threshold_base_fraction` |
| TM entry | `retracement_base_fraction` | `retracement_base` | copy |
| TM entry | `retracement_log_range_1h_coefficient` | `retracement_log_range_1h_slope` | `× retracement_base_fraction` |
| TM entry | `retracement_log_range_1m_coefficient` | `retracement_log_range_1m_slope` | `× retracement_base_fraction` |
| TM entry | `retracement_exposure_ratio_coefficient` | `retracement_exposure_ratio_slope` | `× retracement_base_fraction` |
| TM close | `threshold_base_fraction` | `threshold_base` | copy |
| TM close | `threshold_log_range_1h_coefficient` | `threshold_log_range_1h_slope` | copy (already additive) |
| TM close | `threshold_log_range_1m_coefficient` | `threshold_log_range_1m_slope` | copy (already additive) |
| TM close | `threshold_exposure_ratio_coefficient` | `threshold_exposure_ratio_slope` | copy (already additive) |
| TM close | `retracement_base_fraction` | `retracement_base` | copy |
| TM close | `retracement_log_range_1h_coefficient` | `retracement_log_range_1h_slope` | `× retracement_base_fraction` |
| TM close | `retracement_log_range_1m_coefficient` | `retracement_log_range_1m_slope` | `× retracement_base_fraction` |
| EA | `offset_fraction` | `offset_base` | copy |
| EA | `offset_log_range_1h_coefficient` | `offset_log_range_1h_slope` | `× offset_fraction` |
| EA | `offset_log_range_1m_coefficient` | `offset_log_range_1m_slope` | `× offset_fraction` |

Unchanged:
- `inventory_offset_exposure_coefficient`, which is already an absolute shift
- all log-range EMA span fields
- other `*_coefficient` fields that are not distance terms, such as `entry_qty_exposure_coefficient`

The same renames apply to optimizer bound keys and to coin-override paths. The TM close threshold
is renamed even though its value is copied, so that every additive distance term in the schema
reads the same way.

Example: the public TM template's long entry, converted.

| Field | Before | After |
|---|---|---|
| `threshold_base` | 0.037889696 | 0.037889696 |
| threshold 1h | `coefficient` 5.2149163 | `slope` 0.19759159 |
| threshold 1m | `coefficient` 18.159537 | `slope` 0.68805934 |
| threshold exposure ratio | `coefficient` 2.1248844 | `slope` 0.080511224 |
| `retracement_base` | 0.00087551751 | 0.00087551751 |
| retracement 1h | `coefficient` 23.252683 | `slope` 0.020358131 |
| retracement 1m | `coefficient` 33.653735 | `slope` 0.029464434 |
| retracement exposure ratio | `coefficient` 0.32397689 | `slope` 0.00028364744 |

With `L1h = 0.012`, `L1m = 0.0013` and `w = 0.5`, both forms give an entry threshold of 0.0814109
and an entry retracement of 0.00129994.

## Migration

One shipped converter, `migrate-config-v9`, handles every supported input:

1. **Released v8 configs.** These go through the existing v8 conversion to the pre-change v9
   layout, then step 2. Users see one command and one report.
2. **v9 configs written before this change.** Users may already have optimized v9 configs with the
   `*_coefficient` names, so this conversion ships inside the same tool instead of as a separate
   development script.

Conversion rules:

- **Detection is by field names.** Normal loading rejects even a sparse root or referenced coin file
  containing only a pre-change base. The converter recognizes every old base and coefficient. A
  section that mixes pre-change and new names for the same distance is rejected with both field
  paths. `config_version` stays `v9.0.0`. The field names are the discriminator, so no second
  version axis is needed.
- **Values.** Each multiplicative coefficient is multiplied by its own base, as in the table
  above. Close-threshold terms are renamed only.
- **Inheritance and coin overrides.** A slope depends on its base. When global, side or coin
  layers override a base or a coefficient independently, the converter resolves the effective
  base and coefficients per layer. It writes the full converted distance group (base and slopes)
  into every layer that touched any member of that group. This keeps per-coin behavior exact when,
  for example, a coin overrides only its base.
- **Negative coefficients.** These convert exactly through the `max(0, ...)` floor. A negative
  entry threshold or EA offset base cannot be converted and is rejected with its field path. A
  negative TM entry or close retracement base (used by released v8 short defaults to disable
  retracement via `.max(0)`) is normalized to `0.0` with zero slopes to preserve historical grid
  mode.
- **Optimizer bounds (best effort).** Slope bounds become the envelope of the four corner products
  of the base bounds and the coefficient bounds. That covers every config the old bounds could
  produce. A fixed base (equal bounds) gives exact slope bounds. Otherwise the report warns that
  the new bounds are an approximation to review before optimizing.
- **Report.** The change report lists every converted field with its old and new value. It flags
  the bias-correction behavior change and recommends fresh backtests.
- **Exactness.** The conversion is exact in real arithmetic. In floating point,
  `base * (1 + X)` and `base + base * X` can differ in the last bit. A price exactly on a rounding
  boundary can therefore round differently in rare cases. Regression tests compare distances
  within a tight relative tolerance, and backtests are compared on metrics, not bytes.

Normal loading never converts. A config with pre-change field names fails to load, and the error
prints:

- which fields use the pre-change formula
- that the volatility-scaling formula changed
- the exact `migrate-config-v9` command to run
- a reminder to backtest the converted config before live use

This follows [the error contract](../ai/error_contract.md): it fails loudly with actionable
instructions and has no silent fallback.

Stored optimizer results and Pareto configs are ordinary configs and convert the same way.
Resuming an optimization started before the change is not supported. The optimizer rejects it
with the same instructions.

## Optimizer Bounds

Converted bounds for the public TM and EA templates, using the product envelope, are the starting
point. The rollout gate also tests bounds that admit `base = 0` and the steeper `L1h` slopes the
evidence supports:

| Field (long side) | Product envelope of current bounds | Gate candidate |
|---|---|---|
| entry `threshold_base` | [0.001, 0.05] | [0, 0.05] |
| entry `threshold_log_range_1h_slope` | [1e-5, 5] | [0, 20] |
| entry `threshold_log_range_1m_slope` | [1e-5, 5] | [0, 5] |
| entry `threshold_exposure_ratio_slope` | [0, 0.25] | [0, 0.25] |
| entry `retracement_base` | [0.0001, 0.02] | [0, 0.02] |
| entry `retracement_log_range_1h_slope` | [1e-6, 2] | [0, 5] |
| entry `retracement_log_range_1m_slope` | [1e-6, 2] | [0, 2] |
| entry `retracement_exposure_ratio_slope` | [0, 0.1] | [0, 0.1] |
| close threshold fields | unchanged (renamed) | unchanged |
| close `retracement_base` | [0.0001, 0.01] | [0, 0.01] |
| close `retracement_log_range_1h_slope` | [1e-6, 1] | [0, 3] |
| close `retracement_log_range_1m_slope` | [1e-6, 1] | [0, 1] |
| EA `offset_base` | [0.001, 0.04] | [0, 0.04] |
| EA `offset_log_range_1h_slope` | [0, 4.8] | [0, 4.8] |
| EA `offset_log_range_1m_slope` | [0, 4.8] | [0, 4.8] |

The gate-candidate `L1h` slope ranges come from the proportional multiples measured in E2–E7 and
E5. Final template bounds are set by the rollout gate. Bounds of `[0, 0]` on a 1m slope disable the
1m term.

## Readiness And Error Handling

Follow [the error contract](../ai/error_contract.md).

- **Required inputs.** A ready, bias-corrected `L1h` is required when any 1h slope is non-zero. A
  ready `L1m` is required when any 1m slope is non-zero. Live warmup and candle requirements derive
  from the non-zero slopes, not from field presence. Spans up to 3,000 hours must work with
  exchange pagination.
- **Validation.** Negative or non-finite log-range EMAs are rejected before use.
- **Zero distance.** With `base = 0`, a finite zero log range from a genuinely flat series gives a
  zero entry distance or retracement. That defers only the volatility-dependent order intents, with
  an observable `StrategyInputUnavailable` reason.
  - Protective and risk paths, such as unstuck, equity hard stop and exposure enforcers, continue
    unchanged.
  - Backtests must not abort on a flat hour. They record the deferral.
  - Orders resume on the next positive range.

## Implementation Surface

- **Rust runtime:**
  - `dynamic.rs`: replace the multiplier with the additive distance helper.
  - `entries.rs`: entry distances and trailing/passive predicates.
  - `closes.rs`: retracement, renamed threshold terms, the grid/trailing dispatcher, close quantity
    selection and the threshold-term diagnostics.
  - `strategies/mod.rs`: EMA requirement and trailing predicates, and the effective initial entry
    offset.
  - `strategies/ema_anchor.rs`: offset.
  - `strategies/spec.rs`: parameter names, defaults and bounds.
  - `orchestrator.rs`: readiness, Forager EA readiness and one-way arbitration.
  - `backtest.rs` and the live EMA state: true bias-corrected log-range EMAs.
  - `config_prefilter.rs`: distance estimates.
  - `types.rs`, `python.rs`: plumbing and quote-series helpers.
- **GPU:**
  - TM Metal kernel: inline threshold, retracement and close formulas, the static decimal-proof
    masks, and the parameter and override column layouts.
  - EA Metal kernel: offset and readiness.
  - Bias-corrected EMA state in both kernels.
  - `src/optimization/gpu/model.py`: packing.
  - CUDA is generated from the Metal source by `src/optimization/gpu/cuda_kernel.py`.
- **Python:**
  - config field registry and metadata, hydration and inheritance, prefilter defaults
  - `src/config/migrations/`: the pre-change v9 conversion, chained after the v8 conversion
  - the normal-load rejection message for pre-change field names
  - optimizer resume rejection
  - live warmup requirement derivation in `src/passivbot.py`
  - monitor and trailing inspection or diagnostics tools
  - `src/ema_anchor_analysis.py`
- **Configs and docs:**
  - converted public templates and examples
  - the strategy runtime contract, the generated config reference, the configuration guide,
    `docs/v8_to_v9_migration.md` and `CHANGELOG.md`

## Validation

- **Formula equivalence.** Property tests over random bases, coefficients (including negative
  ones), log ranges and exposure ratios check that the old formula on old values matches the new
  formula on converted values. They compare within a tight relative tolerance for TM entry, TM
  close and EA.
- **Converter tests:**
  - released v8 configs (all supported source schemas)
  - pre-change v9 configs
  - inheritance and coin overrides that change only a base or only a coefficient
  - mixed-name rejection
  - negative-base rejection
  - bounds envelopes
  - report content
  - idempotence: converting an already-converted config is a no-op
- **Loading.** A pre-change config fails with the documented message, and the optimizer rejects
  resume across the change.
- **Bias correction.** Unit tests compare the EMAs against a reference bias-corrected EMA, cover
  zero and non-finite handling, and fail if first-value seeding is reintroduced.
- **Branch semantics.** Tests cover close sign, grid close, full-close-quantity selection, passive
  entries and trailing predicates with `base = 0`.
- **Backtest regression.** Converted public templates are backtested against the pre-change build
  with EMA warmup long enough for the zero seed to decay. Metrics must match within tolerance.
  Differences during warmup are documented, not hidden.
- **Parity.** CPU, Metal and generated CUDA must match on order type, rounded price, quantity and
  fill sequence. Fixtures cover both strategies, the supported sides, near-equality thresholds,
  zero retracement, exposure above one, `base = 0` and a young EMA.

## Implementation Notes

- **First implementation PR scope:** rollout steps 2 and 3. That covers the runtime formula, the
  renames, bias-corrected EMAs, the converter and load-time rejection, the GPU kernels, the
  prefilter, converted public templates and examples, docs and tests. Converted templates keep their
  converted values and use product-envelope bounds. The template gate (step 4) and EA measurement
  (step 5) are separate follow-ups.
- **Verify before relying on these statements:**
  - Where trailing-enabled predicates read base fractions, and whether a zero base disables
    trailing today.
  - Where live log-range EMA state is held and updated, in Rust and in Python, and which helper
    each path uses.
  - That the Implementation Surface list is complete. Search for every reader of the renamed fields
    and of `calc_dynamic_distance_multiplier`, including tools, diagnostics, fixtures and docs.
  - That every released v8 source schema reaches the pre-change v9 names before the new
    conversion runs.
- **Verification findings recorded during rollout steps 2–3 implementation:**
  - **Trailing-enabled predicates:** confirmed `entries.rs`, `closes.rs`, `strategies/mod.rs`, `src/live/reconciler.py`, `src/tools/trailing_inspect.py`, `src/trailing_diagnostics.py`, `src/optimization/gpu/decimal.py`, `src/optimization/gpu/mps_kernel.py`, and the TM Metal kernel all tested the retracement base alone; all were updated so `base = 0` with a positive slope enables trailing while preserving zero-base conversion (`base = 0` converts to zero slopes).
  - **Bias-corrected EMA baseline deviation:** in current `v9`, live (`src/candlestick_manager.py`), CPU backtest (`backtest.rs::bootstrap_ordinary_emas`), and GPU (`mps_multicoin_common.metal::bootstrap_market_ema`) had already introduced a bounded `ceil(2 * span)` normalized bootstrap at the first planning boundary, rather than pure zero-seeded EMAs throughout. However, all three still discarded the accumulated denominator afterward (resetting `den = 1.0` / scalar forward recurrence), `Backtest::new` and `python.rs` quote-series helpers still initialized `den = 1.0`, `backtest.rs` fell back to `update_adjusted_ema`'s first-value-seeding shortcut whenever `den == 0.0`, and GPU shaders had no `(num, den)` state. All three runtimes now preserve true bias-corrected `(num, den)` state from `(0, 0)` (including through bounded bootstrap) without first-value seeding.
  - **Additional implementation surface discovered:** `passivbot-rust/src/strategies/trailing_martingale.rs`, `passivbot-rust/src/gpu/mps_multicoin_common.metal`, `passivbot-rust/src/gpu.rs`, `src/candlestick_manager.py`, `src/live/reconciler.py`, `src/trailing_diagnostics.py`, `src/passivbot_monitor.py`, `src/optimization/warmup.py`, `src/optimization/evaluation_contract.py`, `src/optimization/pymoo_checkpoint.py`, `src/optimization/native_checkpoint.py`, `src/optimize.py`, `src/optimization/gpu/{decimal.py,ema_bootstrap.py,mps_kernel.py,service.py}`, `src/tools/optimizer_benchmark/workloads.py`, `.github/ci/smoke_installed_research.py`, `tests/fixtures/fake_live_hsl.json`, and `schemas/config-v9.schema.json`.
  - **Released v8 schemas & negative retracement bases:** verified all 7 supported schemas (`v8.0.0` through `v8.6.0`) reach the pre-change v9 names before the additive conversion stage runs; standalone referenced coin files (including under `fixed_runtime_overrides` and scenarios) stay in pre-change v9 names until inlined so full inheritance (`bot.global` -> `bot.<side>` -> `coin_overrides`) resolves before multiplying slopes by bases. Because released v8 short defaults used `-0.01` to disable retracement and the pre-change runtime clamped retracement bases with `.max(0)` into the grid branch, negative TM entry/close retracement bases convert cleanly to `0.0` with zero slopes while negative entry threshold and EA offset bases remain rejected.
  - All five distance bases use distinct additive names. A base-only coin override converts using the coin’s base and the effective inherited coefficients, including historical defaults.
  - **Live Forager log-range EMA isolation:** `CandlestickManager` isolates Forager's `log_range` EMA under its own metric/cache identity (`forager_log_range`) so Forager retains the normalized-bootstrap-then-scalar recurrence matching CPU and Metal while strategy 1h/1m log-range EMAs use true bias-corrected `(num, den)` continuation.
- **Ordering:** implement the converter and the formula-equivalence property tests first. They
  pin down exactness before the runtime and GPU changes.

## Rollout

1. **This plan.**
2. **Runtime change** in Rust, for TM and EA on both sides at once: the additive formula, the
   renames and bias-corrected EMAs, with the tests above. The formula change is a
   reparameterization, so there is no reason to stage it by strategy or side.
3. **Converter, load-time message, GPU kernels, prefilter and converted templates.** Steps 2 and 3
   land together or behind one release boundary, so no build accepts the new names without the
   converter.
4. **Template gate:** an equal-budget GPU optimization comparison before any template switch.
   - Arms:
     - the converted current template, unchanged
     - re-optimization within the product-envelope bounds
     - re-optimization within the gate-candidate bounds, which make `base = 0` and steeper `L1h`
       slopes reachable
   - Use identical coins, windows, objectives, limits and full GPU budgets, with repeated
     optimizer seeds.
   - Report full return/risk fronts and per-coin dispersion (min and IQR of CAGR, ulcer, fill
     count) on the training window, on held-out coins, on an earlier out-of-sample window, and
     once on a sealed later window.
   - Include portfolio scenarios with Forager and several positions, and unstuck enabled.
   - Switch template values and bounds only if a re-optimized arm beats the converted template out
     of sample.
5. **EA measurement.** Across the same coins, measure lower-band distance in hourly ranges and the
   inventory share of quote shift. Then run the same gate for the EA template and decide whether a
   volatility-scaled inventory term is worth adding.
6. **Move durable rules** into the strategy runtime contract and the generated config reference.
   Mark this plan historical.

## Deferred Extensions

Each extension needs a strategy-level out-of-sample win before it is added.

- **Exposure-volatility interaction.** E5's free-intercept arm used `(a + k * S) * (1 + c * w)` on
  entries, so the exposure escalation itself scaled with volatility. The additive formula's
  `sWE * w` term does not. An interaction slope, `x * L1h * w`, would contain both forms. Today's
  configs convert with `x = 0`, so it can be added later without breaking conversion. Test it
  only if the rollout gate shows calm and volatile coins need different exposure escalation.
- **Regime term.** `S = L1h * clamp(R, 0.25, 4)^gamma`, where `R` is a same-unit ratio:
  - either `L1m_fast / L1m_slow`, which needs an additional slow 1m EMA,
  - or `L1h_fast / L1h_slow`.

  Requirements:
  - Use separate `gamma_entry` and `gamma_close`, defaulting to 0. Shared widening of closes during
    spikes raises the rebound needed to exit at peak exposure.
  - Hold the `L1h` span matched across arms so the span cannot imitate `gamma`.
  - Do not use the fixed `L1m / (0.11 * L1h)` ratio. It leaks cross-coin elasticity (E3), and it is
    biased when `candle_interval_minutes > 1`.
- **Tunable `beta`.** Add it only if a free `beta` beats `beta = 1` out of sample. Do not allow it
  as a coin override.
- **Volatility-scaled EA inventory shift.** Decided after the EA measurement in rollout step 5.
- **Close fee floor.** E8 shows that tight close multiples (`<= 0.2`) breach 8 bps round-trip maker
  fees in 14%–34% of calm TRX hours when `base = 0`. The free base covers this. If an explicit
  floor is still wanted, apply it only when the configured threshold is positive. That preserves
  immediate-trailing and signed grid semantics. When a guaranteed net profit is required, base the
  floor on the rounded executable price after retracement and fees.
- **1m term with coarser candles.** Normalize the 1m term per candle interval, or reject non-zero 1m
  slopes above a 1-minute interval (see
  [Known limitation](#known-limitation-candle-intervals-above-1-minute)).
- **Robust scale.** A rolling median or quantile of hourly range, to resist single crash candles.
  This needs new state in live, backtest and GPU code. The slow EMA span already damps single
  candles.

## Rejected Alternatives

- **A separate opt-in `proportional` mode alongside today's formula.** An earlier draft of this
  plan proposed it. It keeps two code paths, mode-aware hydration and a permanent legacy runtime.
  The additive formula contains both today's behavior and proportional scaling, so no mode is
  needed.
- **Lossy conversion** to a proportional or decoupled formula without a 1m term, fitted at a
  reference volatility. Converted configs would trade differently. The `L1m / L1h` ratio drifts
  with volatility (correlation +0.67), so no fixed fold of the 1m term into the 1h term is exact.
- **Keeping the field names with the new meaning.** A config that was not converted would load
  with slopes `1 / base` times too large, with no error. For the public template's entry
  threshold, that is about 26 times too large.
- **Refusing to convert** configs with non-zero volatility coefficients. Exact conversion exists,
  so forcing re-optimization is unnecessary.
- **Per-coin parameter overrides fitted to each coin's history.** These capture scale with many
  free values, overfit, and go stale when a coin's volatility changes.
- **A new strategy kind.** The order logic is unchanged and only distance scaling differs.
- **Wider multiplicative coefficient bounds.** These can approximate proportional entries with a
  tiny base and huge coefficients, but they keep weakly identified, base-coupled parameters.
- **The first draft's power law** `sigma_ref * (L1h / sigma_ref)^beta * clamp(L1m / (kappa *
  L1h))^gamma`. It has more parameters than the evidence supports, and its fixed `kappa` worsens
  cross-coin invariance.
