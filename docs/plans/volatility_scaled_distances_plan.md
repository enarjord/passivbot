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

This plan evaluates an opt-in `proportional` volatility-scaling mode, in which every
volatility-scaled distance is a multiple of the coin's own slow hourly range:

```text
S = L1h   (bias-corrected EMA of hourly ln(high / low), the strategy's existing 1h span)
distance = range_multiple * S   (exposure terms as specified below)
```

Follow-up experiments confirm `S = L1h` with `beta = 1` for barrier-touch and two-leg trailing
invariance across exchanges, held-out coins and time splits (E6–E7). They also support deferring a
short-term regime term (E8).

A small native prototype optimization (E5: CPU, 512 evaluations per arm, 2 seeds) is mixed at the
strategy level:

- **Cross-coin consistency.** Both volatility-scaled arms reliably reduce per-coin dispersion.
  Fill-count CV and the IQR of per-coin CAGR are roughly halved on every split.
- **Portfolio stability.** In a 4-position Forager check on held-out coins, every `additive`
  config and 5 of 6 `proportional` configs had positive EW CAGR, versus 3 of 6 for `affine`.
- **Return/risk hypervolume.** `affine` keeps the larger hypervolume at the looser ulcer cap
  (`u <= 0.20`) on 4 of 5 evaluation splits, including the earlier year. The volatility-scaled
  arms win only at tighter caps on some splits.
- **Intercepts.** The decoupled `additive` form contains `proportional` at `a = 0`:
  `(a + k * S) * (1 + c * w)` on entries, and `a + S * (k + b * w)` or `a + k * S` on closes. It
  beats `a = 0` on the 16 held-out coins at every cap, and its optimizer kept non-zero intercepts.

So `beta = 1` scaling is well supported as a consistency property. A return/risk advantage over
`affine` is not yet established. The rollout gate compares all three arms at full budget before
any template switch, and before fixing whether intercepts are kept.

The existing `affine` mode stays the default and keeps its exact behavior for released configs.

A short-term regime term, a tunable scale exponent and a close-side fee floor were evaluated.
The regime term and tunable `beta` remain deferred; the intercept evidence in E5 and calm-coin fee
evidence in E8 motivate testing decoupled intercepts alongside `a = 0` in the rollout gate (see
[Deferred Extensions](#deferred-extensions)).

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

### E5. Native prototype equal-budget optimization (3-arm A/B/C)

An earlier emulated optimizer comparison was stopped because no emulation built from existing affine
parameters reproduces `k * L1h * (1 + c * w)` across coins. To obtain a direct strategy-level test,
a minimal CPU-only Rust prototype implemented a unified bias-corrected `L1h` mode (no `L1m` term, no
`max(1, ...)` floor, preserving `<= 0` trailing/grid and `b == 0` full-close-quantity semantics)
supporting two arms through one code path alongside untouched `affine`:

- **`affine`**: existing runtime formulas and public template bounds, with 1h span bounds matched to
  `[24, 3000]`.
- **`proportional` (`a = 0`)**: `entry = k * S * (1 + c * w)`, `close_thr = S * (k + b * w)`,
  `close_ret = k * S`, with the proposed bounds below.
- **`additive` (decoupled intercept + slope)**: `entry_thr = (a_et + k_et * S) * (1 + c_et * w)`,
  `entry_ret = (a_er + k_er * S) * (1 + c_er * w)`, `close_thr = a_ct + S * (k_ct + b_ct * w)`,
  `close_ret = a_cr + k_cr * S`, with identical `k`, `c`, `b` and span bounds plus `a_et in [0, 0.05]`,
  `a_er in [0, 0.02]`, `a_cr in [0, 0.01]` and signed `a_ct in [-0.03, 0.03]`.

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
- **Dispersion improves consistently.** Both volatility-scaled arms roughly halve fill-count CV
  and per-coin `IQR_EW` on every split. This matches E3 and E6.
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
- **Intercepts (`a = 0` vs decoupled `additive`).** Zero intercepts are not self-evidently
  optimal at the strategy level.
  - Pure `proportional` (`a = 0`) minimizes fill-count dispersion.
  - In E5's small-budget runs, a free decoupled intercept beat `a = 0` on 16 held-out coins: +57%
    at `HV(u<=0.05)` and +27% at `HV(u<=0.10)`. The intercept form is `(a + k * S) * (1 + c * w)`
    on entries, and `a_ct + S * (k_ct + b_ct * w)` or `a_cr + k_cr * S` on closes.
  - The optimizer placed about 30–40% intercept share on calm coins (TRX, BTC, BNB) and about
    15–20% on volatile coins (AVAX, NEAR, ZEC).
  - Fixed trading costs, minimum grid spacing on calm coins and mildly sub-linear tail excursions
    are plausible explanations, not established ones.
  - The full-budget rollout gate decides whether the shipped mode keeps optional intercepts or
    fixes `a = 0`.
- **Return/risk versus `affine`.** This is not established. In E5, `affine` keeps the larger
  return/ulcer hypervolume at the loosest cap on 4 of 5 splits. The robust advantage of
  volatility-scaled arms is cross-coin consistency and lower dispersion, plus a suggestive
  portfolio-stability result.
- **Short-term regime response.** E8 confirms this should remain deferred. At 24h, simply tuning
  the single `L1h` span (`168h`) beats every two-span same-unit regime ratio out of sample on both
  entry MAE and close MFE.
- **Fees.** E8 shows that calm-coin close distances stay safely above 8 bps round-trip maker fees
  for net close multiples `>= 0.4`, breaching 8 bps only at very tight net multiples (`<= 0.2`,
  such as `0.6 - 0.4`, in `14%–34%` of TRX hours). Any floor belongs either in a close-only floor
  or in the decoupled intercept tested in E5, not in lowering `beta`.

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

Proportional mode must use a **true** bias-corrected value: `new_num = alpha * x + (1 - alpha) *
num`, `new_den = alpha + (1 - alpha) * den` starting from `num = 0, den = 0`, returning `new_num /
new_den` (equivalently dividing a zero-seeded EMA by `1 - (1 - alpha)^n`). Note that the existing
`update_adjusted_ema` helper in `passivbot-rust/src/backtest.rs` has an early branch `if
*denominator <= 0.0 { *numerator = value; *denominator = 1.0; return value; }`, which produces
first-value seeding rather than bias correction (relRMSE `0.33–0.47` vs `0.12–0.14` at warmup
fraction `0.3`, E8). The implementation must not reuse that shortcut. It should keep the existing
warmup gate, and released affine behavior must not change.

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
4. **Equal-budget GPU optimization A/B/C.** This gate is required before any template switch or
   finalizing whether intercepts stay free:
   - Native `affine` against native `proportional` (`a = 0`) and native decoupled `additive`
     (free intercepts on the same bias-corrected `L1h` code path, motivated by E5), with identical
     coins, windows, objectives, limits and full GPU evaluation budgets, and repeated optimizer
     seeds.
   - Report full return/risk fronts and per-coin dispersion (min and IQR of CAGR, ulcer, fill
     count) on the training window, on held-out coins, on an earlier out-of-sample window, and once
     on a sealed later window.
   - Include portfolio scenarios with Forager and several positions, and unstuck enabled.
   - Switch the TM template only if the winning volatility-scaled arm beats `affine` out of sample.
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
- **Decoupled intercepts (`additive` generalization) and close fee floor.** E5 provides initial
  CPU-budget evidence that free decoupled intercepts (`(a + k * S) * (1 + c * w)` on entries,
  `a_ct + S * (k_ct + b_ct * w)` and `a_cr + k_cr * S` on closes) beat `a = 0` out of sample on 16
  held-out coins and in 4-position Forager portfolios, and E8 shows that tight close multiples
  (`<= 0.2`) otherwise breach 8 bps round-trip maker fees in 14%–34% of calm TRX hours. Rollout
  step 4 tests decoupled intercepts directly against `a = 0` at full GPU budget. If an explicit
  close-only fee floor is instead used with `a = 0`, apply it only when the configured threshold is
  positive so immediate-trailing and signed grid semantics are preserved, using the rounded
  executable price after retracement and fees when a guaranteed net profit is required.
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
