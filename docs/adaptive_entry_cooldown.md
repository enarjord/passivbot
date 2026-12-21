# RMS directionality and adaptive entry cooldown

The starter uses RMS directionality for Forager ranking and adaptive entry cooldown.
CPU backtests, CPU optimization and live planning share the Rust calculations. GPU screening
supports both features for EMA Anchor and Trailing Martingale on Metal and CUDA, with the same
configuration, optimizer dimensions, and per-coin cooldown overrides. GPU arithmetic is float32.
See [optimizer checkpoint compatibility](optimizing.md) before reusing saved fitness.

## One indicator, two consumers

For completed one-minute closes, let `r = log(close_t) - log(close_previous)` and
`a = 2 / (span + 1)`. Update two zero-seeded accumulators:

```
mean   += a * (r - mean)
square += a * (r*r - square)
signed_rms_directionality = mean / sqrt(square)
U = abs(signed_rms_directionality)
```

An entirely flat window has U = 0. U ranges from 0 to 1 and measures sustained,
consistent one-way movement. Upward and downward trends receive the same Forager
penalty. Small two-way moves cancel; isolated shocks receive less penalty than
consistent trends. This is directionality, not absolute price-move magnitude.

`bot.<side>.forager.rms_directionality_ema_span_minutes` is the shared floating-point span,
defaulting to 2179.8856 minutes. Both consumers on that side use it. The supported range
is 1–100000.
For deterministic restart reconstruction, both runtimes use exactly
`ceil(20 * span)` returns, requiring one more completed close, with exponential
weights throughout. Live reconstructs the window; CPU backtests maintain its
weighted moments incrementally. Their scores agree within floating-point roundoff. Older information is discarded only after twenty spans;
this bounded initialization is separate from a simple moving average. A flat
tail makes RMS decay approximately by `(1-a)^(minutes/2)` until the prior movement
leaves the replay history. At span 60 its flat-tail half-life is about 42 minutes.

The starter sets a positive `bot.<side>.forager.score_weights.rms_directionality` weight.
Cross-candidate lower-is-better normalization converts U into a higher-is-better
component, then combines it with the other relative weights. An absolute `1-U`
score is not substituted for that existing normalization. With insufficient
competition to require ranking, this input is not required for selection. CPU backtests
request its history without postponing unrelated trading. An incomplete scoring window
defers the entire ranking decision while a compared candidate lacks its required score;
ready candidates are not ranked as a smaller substitute universe.

Live ranking may carry the latest complete, contiguous RMS observation within the
same per-symbol age allowance used by other Forager ranking metrics. Debug logs
identify the source, span and age. When cooldown needs a score, it requires the
current completed window.
Unknown gaps and stale tails are never turned into zero returns to make RMS fade.
An unavailable enabled input defers the affected entry/ranking consumer while
independent closes and protective actions continue. Invalid prices are errors.

For an open position, `strategy.held_entry_availability` warns when Rust cannot
evaluate the next entry because a required input is unavailable. The warning
identifies the side's RMS span when that input caused the deferral. A running
cooldown can leave no entry even when a separate close warning appears. That
combination alone does not trigger an entry warning.

## Additive minutes

Under `bot.<side>.entry_cooldown`:

```json
{
  "base_duration_minutes": 5.0,
  "min_duration_minutes": 0.0,
  "max_duration_minutes": 60.0,
  "weights_minutes": {
    "exposure_ratio": 10.0,
    "adverse_directionality": 20.0
  }
}
```

These are illustrative settings, not tuned defaults. Duration is:

```
clamp(base + exposure_ratio * exposure_weight
           + adverse_score * adverse_weight, min, max)
```

Exposure uses the existing position wallet exposure divided by its effective wallet
exposure limit; it is not capped at one. A flat position contributes zero. If a
held position has a zero effective limit, the exposure modifier saturates the
configured ceiling. Long adverse score is
`max(0, -signed_rms_directionality)`; short adverse score is
`max(0, signed_rms_directionality)`. Favorable movement adds no directionality delay.
With base 5, exposure ratio 0.8, and adverse score 0.75, the example gives
`5 + 0.8*10 + 0.75*20 = 28` minutes. A zero base and adverse weight 20 alone
would give 15 minutes. At fixed positive base, additive minutes can express the
same policies as `base * (1 + score * weight)` after rescaling the weight.

All values and weights are finite and nonnegative. The starter uses a one-minute floor
and a 360-minute ceiling. Positive modifier weights require a finite ceiling, with
`floor <= ceiling`, to bound fill-history coverage. A null ceiling is valid with both
modifier weights set to zero.
Each cooldown leaf can be overridden per coin and side. A partial weight override
inherits the other weight. Zero weights do not require their input.

The effective duration is recalculated at each decision and compared with elapsed
time since the latest position-increasing fill. It is not a newly started timer
at each decision, or a deadline latched at the fill. Improving conditions can
shorten the wait. Fill history and restart anchors cover the maximum possible
configured duration, including when base is zero. Quiet conditions return toward
the base plus the exposure contribution, subject to the bounds.

Positive effective duration stages at most one add. At zero effective duration,
the existing strategy's simultaneous-ladder/retracement rules apply. Each execution that
adds to the position updates the actual cooldown immediately.

If the current RMS score is unavailable, Passivbot checks whether every possible
score gives the same decision for an open position. For example, with a delay
between zero and ten minutes, EMA Anchor can add after ten minutes. A grid can
still need RMS then, because zero delay may allow several orders while a positive
delay allows only one. This check excludes partial orders on that side. It requires
a known last increase or confirmed fill history showing no increase throughout
the maximum cooldown. That history can prove expiry after restart without a saved
timer. The check never substitutes a score or changes Forager
ranking, warmup, fill-history requirements or close handling.

## Partially filled limit orders

Suppose an entry for 10 fills 9. The original 1 may stay on the book during
cooldown if the strategy still wants that exact remainder at that price and
only this order's executions triggered the wait. An independent increase can
block it. A canceled order cannot be recreated through this exception, even
with the same quantity and price. All new entries and replacements obey the
actual cooldown.

For both entries and exits, Passivbot checks the working order against current
market conditions and settings on every decision. It reconstructs the affected
strategy calculation without that order's executions, including the earlier
trailing history, then credits the executions once. A target of 10 with 3
filled leaves 7. If the target falls to 8, only 5 remain to be executed.
A changed signal, a risk limit or a protective action can still release the order.
There is no timer and no promise of completion. Passivbot never crosses the
spread simply to finish a partial fill.

Outside cooldown, normal price tolerance can preserve the original order
when a single target moves slightly and the remaining quantity is unchanged.
The match cannot raise entry cost or spend protected loss headroom. Grid
levels still need the same price tick.

This requires a working bot limit, its exchange order ID, consistent execution
and position history, and any required candles. If those facts cannot be proved,
ordinary planning applies. The live event stream reports decisions under
`order.partial_fill`. Standard historical backtests still use their configured
limit crossing and fill buffer. They do not predict queue position.

## Optimization and evaluation

The starter searches adaptive cooldown weights and all four Forager ranking weights
together. An explicit config can set its own bounds under matching nested paths, such as
`optimize.bounds.long.entry_cooldown.weights_minutes.exposure_ratio`
or `optimize.bounds.long.forager.score_weights.rms_directionality`. Author these fields under their nested paths. Missing
RMS directionality weight/span and cooldown weight/minimum-duration bounds are hydrated
as `[configured_value, configured_value]`. A missing maximum-duration bound is
hydrated only when the configured ceiling is finite; a null ceiling remains unbounded
and has no numeric optimizer bound. Explicit bounds are preserved. Keep a
finite ceiling in the base config, or supply numeric ceiling bounds, when a searched
modifier can become positive. A ceiling search can start from a config with a null ceiling.
The unbounded starting-config ceiling projects to the upper search bound. History loading covers positive consumer weights and
maximum float spans reachable through optimizer bounds, even when fixed weights are zero.
This history budget does not impose a delay on candidates that do not consume RMS.
Ordinary backtest, optimizer and suite metadata stamp only the shared non-RMS activation budget;
each candidate retains its own Rust RMS entry/ranking readiness.
Search ranges for floor and ceiling must satisfy `highest floor <= lowest ceiling`,
including a fixed bound when only the other is optimized and every effective coin override.
Coin-pinned cooldown leaves supersede their global search dimensions, including zero
modifier pins with a null ceiling. Released-v8 flat bounds require explicit migration. The CLI accepts `null` to clear a ceiling; omitting the option keeps its current value.
Dormant RMS weights on a statically disabled side do not require history or one-minute
candles. After selecting a dataset, optimizer preflight checks reachable RMS consumers
against finalized per-coin eligibility and overrides. When selected coins are known,
RMS history follows their effective, entry-eligible coin-side policies; an unused global
policy, opposite ineligible side, or unselected override does not extend it. Inheriting coins and unresolved selections retain the
default requirement. Entry-ineligible sides neither
restrict the candle interval nor extend RMS trade activation.
Live cooldown fill-history coverage includes globally enabled sides' approved symbols
and held positions. A removed or ignored held coin can still DCA under graceful stop,
so live still requests its cooldown history and adverse RMS input. Held policies
are retained conservatively even before per-cycle modes are resolved on restart;
Rust decides whether a position may add entries. An explicit resolved universe uses
these symbols' effective policies; inheriting symbols and unresolved or `all` universes
retain the default horizon. Flat unapproved sides impose no adverse RMS load.
RMS requires one-minute backtest candles and its full replay window for
each consuming decision. An incomplete window defers only the entry side that uses
adverse cooldown, leaving closes and unrelated sides/coins available. N returns need
N+1 closes and become ready at index first_valid + N. Score-only RMS warmup is scoped
to required ranking. Compare one modifier at a time before combinations across distinct
periods and markets.

Lower fill counts alone do not establish an improvement. Assess drawdown, exposure,
underwater time, missed recoveries, fees and returns. Changing the span or weights
can change all of these. The implementation's regression tests establish semantics
and disabled-feature parity, not profitability.

CPU backtests maintain a rolling window with two aggregate stacks. Each return is
processed on arrival and transferred at most once, giving amortized constant work
per candle and memory proportional to the window, per enabled coin/span. Both sides
share a tracker when their spans match. This preserves finite-window expiry and
exact zero for an entirely flat window without subtracting nearly equal moments.
Live reconstructs each new completed window with a full replay and reuses complete
results at the same cutoff. Cache-only Forager candidates may also reuse an older
complete window within their age allowance; its original source timestamp is retained.
A newer partial segment after a gap does not hide an older complete window: each span
uses its latest contiguous window within the allowance. Age is rechecked per span if
the completed-minute cutoff changes during loading or cache reuse.
Cooldown still requires the current completed window, and remote-enabled consumers
can refresh stale history. Canonical candle repairs and gap evidence invalidate
that cache; incomplete windows remain retryable. Cache loss recomputes the same score
from candles, so neither live nor CPU cache state is restart state.
When an approved universe fits its slot budget, holding an eligible coin consumes one
candidate and one slot equally and does not activate RMS scoring. Held coins outside
the eligible set can still force ranking of the remaining flat candidates.

A reproducible synthetic comparison against the replay reference is available:

```sh
cargo test --release --no-default-features --manifest-path passivbot-rust/Cargo.toml \
  rms_directionality::tests::benchmark_rolling_against_replay -- --ignored --nocapture
```

The test reports both timings and maximum score error for the same fixed input.
Record CPU, compiler, OS, system load and repeated runs when comparing performance;
this indicator benchmark does not establish whole-optimizer throughput or profitability.

CPU backtests require one-minute candles only when RMS can be consumed. A
score-only side with one eligible coin, or a fixed position-slot budget covering
its eligible universe, leaves RMS inactive and can use aggregated candles.
Multi-coin dynamic-tradability budgets retain the requirement: held positions can
occupy slots while new coins become tradable. Adverse cooldown requires
one-minute candles on an entry-eligible, enabled side unless the clamp makes the
duration constant. Equal floor and ceiling, or a base already at/above the ceiling,
needs no modifier inputs. Optimizer preflight also checks corners where a lower
base/floor or higher ceiling makes those inputs necessary again.
