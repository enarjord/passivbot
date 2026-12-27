# Strategy Runtime Contracts

Public scale-one shares and relative price offsets use `_fraction`; these names do not rescale
values. Native and authored strategy trees use one canonical spelling, without runtime path
translation. Strategy metadata and runtime trees are independent copies; duplicate metadata
paths are rejected. Optimizer IDs flatten the canonical field owner, including TM
`entry_ema_span_0_minutes` and EMA-anchor `ema_span_0_minutes`. Explicit released-v8 conversion
owns its frozen source vocabulary independently of current Rust names and reports path changes
across all authored layers. Normal loading accepts one public spelling.

Candle-range inputs use `log_range`: the indicator is the true bias-corrected EMA (`num / den` from
`0 / 0`) of `ln(high / low)`, not a return standard deviation. Additive distance sensitivities use
`_slope` (while EMA Anchor `entry_qty_exposure_coefficient` and
`inventory_offset_exposure_coefficient` keep `_coefficient`); forager `score_weights.log_range`
remains a relative ranking weight.

Fraction denominators are declared in the generated configuration reference. In particular,
Trailing Martingale `close.qty_fraction` uses a budget-derived full-position quantity at the
position entry price, plus any over-budget remainder, rounded and capped by the actual position.
Unstuck sizes toward the configured exposure trigger while respecting loss allowances and venue
limits. Forager `score_hysteresis_margin` is an absolute normalized-score gap.

## Native Forager Quantities

Raw selector inputs are `volume_ema`, `log_range_ema` (the EMA of `ln(high / low)`), and
`ema_entry_price_gap_fraction`. The price gap is long `bid / threshold - 1` or short
`1 - ask / threshold`; positive means the initial-entry threshold has not been reached.
Cross-candidate normalization produces the existing score components. `weights.log_range`
is a relative ranking weight, while `score_hysteresis_margin` is an absolute gap in normalized
score units. Neither raw EMAs nor the margin acquire a `[0, 1]` bound through naming changes;
the RMS directionality score retains its existing unit-interval validation.

Native forager volume and log-range durations use `_ema_span_minutes`. GPU parameter packing
divides these floating durations by the replay interval exactly once. Decoded shader fields use
`_ema_span_candles` for the resulting floating candle counts; column positions and EMA arithmetic
remain unchanged. Native `rms_directionality_ema_span_minutes` retains the floating one-minute
exponential RMS span and its existing 20-span observation window; enabled consumers still require
completed one-minute candles. Released-v8 conversion owns the old span and weight vocabulary
independently of current native bindings.

## Inherited Directional Defaults

The paired directional field registry defines inheritability; side activation is excluded. Resolve
schema fallback, authored `bot.global`, explicit side leaf pins and permitted coin patches before
runtime hydration.
False, zero, empty lists and equal values retain explicit side authority; approval null inherits
and ignored null clears. Whole-side omission equals an empty side object. One portfolio strategy
kind selects the engine. Directional numerical fallbacks share the starter profile.
Budgets remain per side, not an implicitly divided portfolio allocation.

`bot.portfolio` owns account-wide settings/state, including the shared realized-loss memory. Typed source,
normalized execution values, explicit optimizer derivations and frozen source memberships remain
separate. JSON metadata and hydration cannot create source pins. Reusable exports retain common
defaults and declared pins; expanded effective inspection is a separate view. Candidate results
materialize necessary derived leaves for ordinary replay, while resume retains validated source
and binding authority separately.

Offline migration and cleanup may explicitly refactor directional source policy through
`--disabled-sides` and `--bot-layout`; both default to `preserve`. Ordinary exports retain pins.
Opt-in refactoring reports discarded policy, rejects conflicting reachable fixed/scenario/search
contexts, and never merges independent optimizer coordinates merely because values are equal.
Dormant-side omission may change held-position management and must report that consequence.

## Explicit Side Activation

`bot.long.enabled` and `bot.short.enabled` are strict booleans, each defaulting to false.
Activation never inherits: only an explicit true enables the corresponding side, and omitted or
empty side objects stay disabled. Reject `bot.global.enabled` with an actionable error; do not
ignore or migrate it. Other nested feature switches remain inheritable. Both-disabled policy is
valid for held-position management. Activation is fixed policy, separate from capacity, selection
and operational modes. The no-path CLI starter explicitly declares long activation and shared
approval, as does the shipped example. Explicit config omissions keep their schema semantics.

Simulation entry points require a runnable effective universe: at least one explicitly enabled
side with positive exposure/position capacity and approved coins remaining after resolution.
Apply CLI, fixed optimizer policy, reachable optimizer capacity, and scenario overrides before
checking their respective execution views. Reject known empty runs before candle acquisition with
an actionable configuration error and a nonzero exit; this does not invalidate both-disabled live
position management or change schema defaults.

The native `side_activation` packet requires exactly long/short booleans. Disabled sides cannot
generate or fill initial entries or DCA, including forced-normal selection and one-way arbitration.
Held closes, reducers, trailing state, fills and HSL continue under their existing inputs, sizing
and risk gates. Do not infer Manual from zero capacity or fabricate a positive sizing budget.
Explicit Manual and ordinary TpOnly retain their standing-order ownership at reconciliation.

Prepared activation declarations share the immutable typed bot-policy authority on the exact
prepared mapping. JSON metadata cannot grant that authority. Actual fixed/scenario/CLI patch owners
record equal-value declarations and parent replacement; changed direct effective values survive
reprepare. Authored projection retains omission; full effective JSON is a resolved policy snapshot.
Optimizer boolean reachability follows fixed/scenario declarations while numeric ranges remain
unable to grant activation. Released-v8 conversion by default explicitly enables both sides and
retains the frozen released numeric defaults and ranges; optional offline refactoring is separate
from that conversion policy.

GPU activation uses appended directional slot 15 and fused long/short slots 18/19; existing
minimum-cost, factual-HSL and age slots remain unchanged. Replay/evaluation identities include
activation and reject incompatible cached policy.

## Side-Specific Minimum-Cost Admission

`bot.long.universe.filter_by_min_effective_cost` and its short counterpart are independent booleans,
both defaulting to true. Live uses the authored side flag. A null scalar
`backtest.filter_by_min_effective_cost` inherits each respective flag; an explicit boolean overrides
both. Native packets require the complete `{long: bool, short: bool}` pair. CPU and supported GPU
selection, flat initial-entry checks and one-way arbitration apply the corresponding flag, without
combining sides. Held positions retain ordinary management; disabling the filter never relaxes
exchange minimum quantity/notional rules. Evaluation and replay identities include both flags.
Explicit released-v8 conversion copies a shared policy to both sides and reports the change;
a global default now inherits through the same registered field contract as other directional leaves.

## Canonical And Legacy Strategy Schemas

The canonical strategy kind is `trailing_martingale`. The released v7 `trailing_grid` schema is not
aliased to it. Do not add compatibility migrations, duplicate strategy names, or silent shims for
removed fields unless the user explicitly asks for released-version compatibility.

Only `trailing_martingale` and `ema_anchor` are supported. The v7 strategy, dedicated migration
command and `pb_multi` compatibility path are removed. Normal loading accepts the final v9
schema only. Released v8 conversion is explicit and reported; conflicting aliases and unknown
fields fail before hydration. Do not infer runtime compatibility from historical release notes.

Removed v7 trailing-grid concepts:

- `entry_trailing_grid_ratio`
- `close_trailing_grid_ratio`
- `close_grid_markup_start`
- `close_grid_markup_end`
- linear `markup_start` to `markup_end` TP grids
- separate entry grid spacing vs trailing threshold knobs

Canonical config path:

```text
bot.<side>.strategy.trailing_martingale
```

Removed v7 config path (rejected by normal loading):

```text
bot.<side>.strategy.trailing_grid_v7
```

Optimizer selector contract:

- `optimize.fixed_params` and `--fine_tune_params` use dotted config-path selectors.
- `long.*` / `short.*` selectors are aliases for `bot.long.*` / `bot.short.*`.
- Selectors match path segments by prefix or suffix, not partial substring. Use `long.strategy`
  to match the whole active strategy subtree, `long.strategy.close` to match only
  `bot.long.strategy.<active_strategy>.close.*`, or a leaf selector such as
  `we_excess_allowance_fraction` to match every bound ending with that parameter name.
- `*` is allowed as a one-segment wildcard, for example `*.strategy.close`.
- Authored `fixed_runtime_overrides` and scenario patches use literal full canonical paths;
  optimizer selector shorthand does not authorize alternate configuration spellings.
- Do not use flattened underscore selector names such as `long_entry_*` in current user-facing docs
  or agent instructions.
- When `--fine_tune_params` is combined with `--start`, the starting configs are anchor configs:
  non-tuned optimizer-bound bot params are fixed from the selected anchor, while the fine-tune
  selectors remain tunable. Base-config policy fields, including boolean toggles such as
  `bot.<side>.risk.hsl.enabled`, still win over anchors. Anchor and seed values outside
  `optimize.bounds` are clamped into bounds with aggregated source/key logging. Without
  `--fine_tune_params`, `--start` remains seed-only.

Approval source authority:

- `bot.global.universe.approved_coins` is the common source. Side omission/null inherits;
  an explicit side source replaces it, and `[]` approves nothing. Ignored sources also inherit
  from global on omission; null explicitly clears them. Global approval null is invalid.
- Source restoration precedes scenario/fixed edits and reloadable export. Explicit equal lists
  remain pins. Provenance metadata never grants membership; live refresh rereads actual sources.
- Prepared datasets retain source policy for identity/results and a separate immutable per-side
  membership snapshot for execution. Both participate in matching; candidate replay does not
  reread mutable files or weaken explicit-pin equality.

Seed evaluation contract:

- Shared ingestion normalizes, clamps, quantizes and deduplicates starting configs.
  Canonical CPU preparation resolves bounds, anchors, fixed/runtime/scenario overrides and
  effective side-enable views before compact GPU request encoding.
- CPU optimizers evaluate every deduplicated seed with Rust CPU backtests. GPU optimization
  evaluates every deduplicated seed and initial parent with its authoritative CUDA service.
  Seed work is additional to the evolutionary `optimize.iters` budget.
- Explicitly enabled `optimize.prefilter` checks may instead complete a seed or offspring with
  a graded constraint and signed numerical penalty defaults, without replay. Such records carry
  `backtest_performed=false`; they are terminal optimizer evaluations, not simulator evidence.
  Disabled checks perform no strategy probing. Rust owns hypothetical geometry and grid sizing;
  Python owns normalized policy violations and ordinary evolutionary F/G transport.
- Partial scenario-screening observations may select later offspring for full-suite evaluation;
  they must never supply complete fitness, result records or Pareto membership.
- CPU and GPU fitness snapshots retain prepared coin override keys verbatim. Authored alias
  resolution belongs to preparation. A scenario that replaces the coin map supplies new
  authored keys. Inherited maps and dotted edits retain their keys through coupled unstuck
  span materialization, replay and checkpoint comparison. A prepared override may follow
  a shortened dataset label only when the frozen venue map points both names uniquely to
  the same symbol, the dataset symbol agrees and the original key has no separate column.
  Suite preloads retain this evidence for history sizing before venue selection. Replacement
  approvals retain confirmed routes for selected markets. Unrelated missing symbols cannot
  invalidate a unique pair. Newly introduced columns still require their own approval.
  Fixed GPU worker configs materialize the resolved column pin before dropping routing metadata.
  This projection leaves the source configuration and checkpoint identity unchanged.
- Incomplete GPU checkpoints own normalized CPU search/cohort state and anchors, without
  device handles or borrowed-memory names. Resume does not require original seed files.

Public price, unstuck and base-stream log-range/volume EMA horizons use `_minutes`, including
`ema_span_0_minutes`, `ema_span_1_minutes` and `forager.volume_ema_span_minutes`. Backtests divide
these floating minute horizons by `candle_interval_minutes` to obtain sample spans; longer base
candles do not reinterpret the configured horizon as a larger number of minutes. RMS directionality
also uses minutes and requires completed one-minute candles. Hourly log-range indicators use
`log_range_ema_span_1h_candles` or `offset_log_range_ema_span_1h_candles`: these are floating
counts of calendar-hour candle samples, independent of the base candle interval. Renaming does
not rescale values or round derived spans; native strategy IDs use the same explicit units.

The native CPU backtest initializes both price EMA bands for every coin, including disabled
sides. Both configured spans and their computed geometric mean must be finite and positive.
Parse each side once with the Rust strategy parser and validate the spans before sorting.
Raw and bundled calls report span validation and strategy parser errors as `ValueError` before simulation.
Omitting `entry.ema_gate_mode` from a native Trailing Martingale packet retains `initial`.

## Side Age Admission

`bot.<side>.universe.minimum_coin_age_days` is fixed, finite nonnegative policy, with float
values preserved. Rust owns the initial-entry predicate: zero bypasses it; otherwise inception
must be known, positive, not in the future, and elapsed factual time must be at least the
configured days. Apply admission before static/Forager/forced-normal selection and one-way
side arbitration. It must not mark a whole symbol nontradable or disapprove an existing
position; held DCA, closes and risk protection retain their existing gates. Pre-eligibility
history may warm indicators. Backtest and GPU preparation transport inception separately from
shared candle validity and warmup. GPU side admission indices are derived by the same Rust
predicate on the native decision clock and must have an exact integer representation.

All modes use the best available first observed price for the same asset across venues. Resolve
the venue instrument to a reviewed asset identity before joining price sources. A ticker alone
cannot link instruments, and only verified migrations inherit predecessor history. Pre-launch
trading, IOUs, genesis dates, and dates earlier than a verified trading boundary cannot establish
asset inception. The resolver uses reviewed public price evidence, validated local observations,
and verified regular trading on the selected venue as a conservative fallback. A candle's
bucket-open timestamp may precede the actual first trade. Keep asset inception separate from
venue candle coverage and warmup. Extend the reviewed asset catalog with public evidence for
exact venue market IDs, asset identity, and any predecessor history. Bump the age policy version
when earlier decisions become invalid. Unmapped instruments can use a local or venue observation
only where the venue establishes the regular-trading boundary for that exact instrument.

Live inception acquisition is an owned, bounded background maintainer and must not await network
lookup on the protective planning path. Automatic cache fact demand is the enabled positive-age
side's prepared approved-minus-ignored membership; optimizer preparation supplies reachable-side
sizing. Suite acquisition unions only assigned contexts, preserving their once-resolved source
memberships through execution. This volatile acquisition context grants no trading permission.

## Forager Readiness Stages

Live health distinguishes three stages:

1. The candidate universe contains approved, age-eligible, cost-eligible symbols.
2. A rankable candidate has the required real-candle quote-volume and log-range
   features.
3. Each Rust-plannable action has the strategy, trailing, and risk inputs it
   consumes; availability may differ by position side and entry/close branch.

A flat candidate with unavailable ranking features remains visible as a forager
candidate but is marked `forager.rankable=false`; this is distinct from an
active symbol losing a required strategy input. The Rust payload still fails
closed for an unrankable candidate. Monitor health must preserve that stage
distinction so operators do not mistake a bounded candidate-ranking exclusion
for an exchange market becoming intrinsically nontradable. Before the current
EMA bundle completes—or after a replacement bundle fails—eligible candidates
remain visible with `forager.rankable=false` and
`ema_bundle_unevaluated`; monitor health must not infer readiness from empty
failure sets. Bundle readiness is scoped to the exact evaluated symbol set, so
a newly age- or cost-eligible candidate remains unevaluated until a subsequent
bundle includes it. Forager candidate ranking continues to use completed-candle
metrics; held and explicitly normal symbols nevertheless retain any open-tail
log-range projections required by their active strategy. Live orchestration
passes completed-candle forager metrics separately from strategy EMA maps so a
shared span cannot leak a projected strategy value into coin ranking.

## Trailing Martingale Semantics

Trailing-martingale price spans belong to `entry.ema_span_0_minutes` and `entry.ema_span_1_minutes`.
Final v9 loading rejects the old
strategy-root leaves. The explicit released-v8 converter moves them before independently
authored file/inline patches merge and rejects conflicting values within one authored layer.
Public optimizer bounds share the nested paths. Native optimizer IDs use `entry_ema_span_0_minutes` / `entry_ema_span_1_minutes` for Trailing Martingale and
`ema_span_0_minutes` / `ema_span_1_minutes` for EMA Anchor. Entry subtree selectors include
the Trailing Martingale horizons. EMA Anchor price spans retain their strategy-root paths.
Log-range horizons remain shared by entries and closes. GPU preparation scales minute-valued
horizons to candle counts for kernels that consume them; decoded Metal fields use
`entry_ema_span_0_candles` / `entry_ema_span_1_candles` or `ema_span_0_candles` /
`ema_span_1_candles` accordingly, preserving the parameter-column positions.

Entries and closes use threshold/retracement fields with one additive volatility-scaling formula:
`distance = base + max(0, s1h * L1h + s1m * L1m + sWE * w)` for TM entry threshold, TM entry
retracement, TM close retracement (no exposure term), and EMA Anchor offset (no exposure term).
TM close threshold remains additive, signed, and unclamped (`base + sWE * w + s1m * L1m + s1h * L1h`).

- Effective retracement `<= 0.0`: trailing disabled, use passive recursive limit-order behavior.
- Effective retracement `> 0.0` (including `retracement_base == 0.0` with a positive slope):
  threshold is the required excursion, retracement is the confirmation move.
- When a volatility-dependent distance (`base <= 0.0` with an active positive log-range slope)
  collapses to `<= 0.0` on a genuinely flat series, defer only the affected ordinary order intent
  with `StrategyInputUnavailable` (protective and risk paths continue unchanged, backtests record
  the deferral without aborting, and orders resume on the next positive range).
- Trailing extrema reset after any fill for the same coin+pside.
- Passivbot tracks trailing state itself from candle inputs; exchange-native trailing order types are not part of the core contract.

Live trailing availability is a Rust planning input. Python sets `trailing_available=false` only
for the affected coin+position-side while retaining a structurally valid but inert bundle. Rust
omits a trailing-dependent entry and evaluates the close branch separately. Panic and independent
risk reducers continue when their own inputs are complete.

A held side's close branch has a three-way live outcome, reported per side in the live-only
`diagnostics.close_availability` rows (`evaluated_with_orders`, `evaluated_none`,
`close_unavailable`):

- Trailing close unavailable: Rust evaluates a degraded passive threshold-only close with every
  close retracement term removed: long `max(ask, round_up(pprice * (1 + thr)))`, short
  `min(bid, round_dn(pprice * (1 - thr)))`, with `pprice` the exchange position price. It is
  emitted as `close_grid` and flagged `degraded_threshold_only` only when the effective threshold
  is strictly positive at the current held exposure. Only the next close is staged. An independent WEL
  reduction may coexist with that passive close. Both consume the same position quantity budget.
- `close_unavailable`: the threshold is not strictly positive, or a required close input (a
  trailing bundle with no safe fallback, or a required close or threshold EMA) is explicitly
  unavailable. Rust emits no strategy close and suppresses entries on that side only
  (`entries_suppressed`); the opposite side, other symbols, panic, and independent risk reducers
  continue.
- `evaluated_none`: the branch requested no ordinary close, including a known flat-volatility
  deferral. Normal reconciliation applies.

Reconciliation treats `close_unavailable` as "not evaluated", not "no close desired": it preserves
valid resting strategy reduce-only closes for that side instead of cancelling them. Independent
protective reducers (WEL, TWEL, unstuck, and panic) remain evaluated by Rust and are not preserved
by the `close_unavailable` fallback. Preservation requires
that the side is not in panic or manual mode and that Rust planned no panic close for it. The
matching position must be held with the expected sign, and each order must be reduce-only on the
closing side. The cumulative preserved quantity must also fit within the held size after resting
closes Rust kept and reduce-only creates it planned. Entries and excess or conflicting closes are
still cancelled. Every other outcome keeps the Rust ideal set authoritative. Backtests never mark
trailing unavailable or tolerate missing EMAs, so their orders are unchanged.

Entry thresholds and retracements are additive distances (`base + max(0, ...)`). Positive log-range
or wallet exposure slopes widen them independently of the base fraction. EMA Anchor Forager
readiness and one-way arbitration use the effective additive offset rather than `offset_base`
alone.

`bot.<side>.strategy.trailing_martingale.entry.ema_gate_mode` controls which entry orders are
capped/floored by the EMA entry band:

- `disabled`: no emitted entry order is capped/floored by EMA. Flat initial entries rest at current
  best bid/ask; re-entries use normal threshold/retracement logic.
- `all`: initial entries, partial initial entries, and re-entries are capped/floored by EMA.
- `initial`: normal initial and partial initial entries are capped/floored by EMA. Re-entries are
  not EMA capped/floored. This is the default and preserves the previous canonical behavior.
- `reentry`: flat initial entries are not capped/floored by EMA; re-entries are capped/floored by
  EMA.

The value is fixed config, not an optimizer parameter. In one-way mode, if both sides are flat and
both long and short are otherwise eligible, the long-vs-short tie-break still uses the EMA entry
band distance even when `ema_gate_mode = "disabled"`. Candles and EMA bands are therefore required
for that tie-break, and missing EMA inputs must fail loudly.

Close thresholds are additive so they can intentionally cross through break-even or negative markup
as wallet exposure rises. Close retracement is scaled additively by log-range slopes and intentionally has no
wallet-exposure modifier.

TM grid and trailing re-entry/close distance targets use a fused base-plus-distance expression.
A representation residual is corrected only when checked decimal arithmetic proves exact venue
alignment; genuine off-grid targets keep directional rounding. Quantity-unit recovery requires exact
decimal divisibility below 2^53 units and distinguishable neighbors in the operation's direction.
Ambiguous counts, unproven alignment, and checked-arithmetic overflow keep physical-unit rounding.
Near-half quantity products use checked decimal operand arithmetic, including products rounded
onto the boundary. Unproven products retain physical-unit rounding.
Venue rounding converts the chosen integer count directly to its decimal step value, avoiding
another physical-value rescaling. Nearest rounding resolves quotient ties with checked decimal
arithmetic when possible; directional rounding only recovers provably aligned inputs and keeps
physical rounding for other intermediate values.

Compound trailing-price targets retain the two effective threshold/retracement operands through
an exact decimal venue-alignment proof. For example, `43.2 * (1 + 0.1 - 0.09375)` proves `43.47`
before the subtraction introduces a binary residual. Only exact divisibility overrides rounding;
non-aligned pairs retain the existing composed-f64 distance and fused physical target. A failed
compound proof must not retry alignment using the already-rounded sum; a physical target equal
to the canonical venue value remains exact independently of any distance proof. Genuine
authored offsets remain directional inputs, not candidates for tolerance snapping.

GPU TM replay transports original decimal DDF and base threshold/retracement operands from Rust
as finite integer limbs, separately from the ordinary float32 parameters. Checked unit arithmetic
resolves near-half quantities only for uniquely recoverable counts below 2^24. Static price-distance
proofs additionally require a passive initial-fill tick lineage; partial closes retain that lineage,
while every weighted increase, market fill, and full flatten invalidates it. Recursive snapshots
and temporal replay preserve the same proof state. Per-modifier masks preserve original-precision nonzero values and explicit coin pins, so an
effective static group remains provable when pinned zeros replace nonzero global modifiers. Coefficients outside 60 bits, decimal exponents outside [-18, 18], checked
integer overflow, weighted prices, and dynamic distances retain fused physical float32 arithmetic.
Non-aligned rational price proofs additionally decline remainders within a conservative f64
operand/FMA/tick-conversion envelope, where Rust's fused rounding may cross the decimal boundary.
Exact aligned proofs and authored offsets outside that envelope retain their existing decision.
These bounded proofs do not establish general GPU numerical acceptance or native migration readiness.

Auto-unstuck uses `bot.<side>.risk.unstuck.ema_gating_enabled`, which defaults to `true`.
Disabling EMA gating removes the price-band readiness dependency. The order still requires an
enabled unstuck policy, positive allowance, exposure above its trigger, and valid execution inputs.

The account-wide state uses `bot.portfolio.risk.loss_realization.memory_ema_span_minutes`.
It accumulates canonical net-realized fills once in economic order, including fees, rebates,
ordinary closes, and panic fills. HSL has separate equity memory. The gate's required native
`loss_gate_enabled` boolean controls activation. Its `loss_gate_max_drawdown_fraction` is
required when enabled and may be null when disabled. Rust computes the unstuck and gate allowances from the same
raw balance and drawdown using the checked binary32 arithmetic in the
[risk model](../../v9_risk_model.md). The unstuck fraction retains its TWEL multiplier.
The gate fraction applies directly at account scale.

Rust bounds unstuck size at the largest legal partial close that lowers the exposure ratio
while preserving its trigger floor. The projection holds effective WEL fixed and applies
estimated net close PnL to raw balance. Allowance may reduce quantity further. One eligible
unstuck proposal can survive per account allocation. Diagnostic rows report eligibility,
pre- and projected post-fill exposure, quantity, estimated PnL, and whether the order
survived selection.

The two unstuck price spans under `bot.<side>.risk.unstuck` share the strategy HLCV time base
and use their own unrounded geometric-mean third span. Long eligibility uses the upper band
and short eligibility uses the lower band. Live acquisition loads the unstuck-only spans
for held sides when their policy consumes them. Missing required spans follow scoped
input unavailability and leave available strategy inputs intact. Monitor bands retain
each consumer's effective spans.

Explicit released-v8 conversion materializes missing unstuck price spans from the effective active
strategy before default hydration, including coin overrides and external-file/inline precedence.
Explicit unstuck spans win. Converted optimizer bounds copy fixed legacy bounds, or freeze at the migrated starting values for
varying legacy ranges unless supplied; a warning explains that independent genes cannot preserve
the old coupled search. New defaults expose tunable spans.
Metal, NVIDIA CUDA and AMD ROCm replay support exposure-targeted unstuck and the
portfolio realized-loss gate for EMA Anchor and Trailing Martingale. The GPU optimizer
validates effective scenario and coin policies against its selected backend.

The opt-in optimizer override `couple_unstuck_ema_spans` derives each side/coin's unstuck pair
from its effective strategy, after mirroring and fixed/scenario overrides. It removes redundant
unstuck span genes and materializes explicit runtime spans in saved candidates and scenarios.
Candidate finalization retains strategy coin pins and materializes the resulting spans
before replay.

## Working limit remainders

A partial execution alone must not change an otherwise valid strategy objective.
Compare the original strategy intent with the current market, effective balance,
configuration and permissions on every decision. Rust remains stateless. There
is no commitment timer, forced completion, chase or journal of previous ideals.

1. Supply optional `partial_fills` groups by symbol, position side and entry or
   close branch. [Order facts](exchange_integrations.md#partial-limit-evidence)
   must agree with the [deduplicated execution history](fill_events_manager.md#execution-identity).
   Replay a covered suffix against the real position and basis. Keep completed
   siblings, remove only the credited executions, and use the preceding anchor
   through the same completed candles and current quote for trailing signals.
   Reject ambiguous ties, contradictory sizes, an intervening opposite action
   or an unprovable boundary. A verified flat starting position is valid for an
   initial entry. A reduction keeps the actual average entry price.
2. Run the same strategy for the affected branch. Other branches, balances,
   PnL, selection, budgets and protective orders remain factual. Match a single
   objective by compatible role, grid levels by role and exact tick. Restore
   disappeared grid members and reevaluate the remaining group monotonically.
   Never concatenate independent ladders. Debit each objective in quantity
   steps as `max(0, target - credited executions)`. A retained physical slice
   consumes its own leaves once. Protective reducers already use net exposure
   and never receive this second debit.
3. Apply actual risk limits and loss admission. The Rust output may bind a
   limit to `keep_order_ref` only for unchanged physical leaves and price. A
   still-working slice can be smaller than a new order minimum. During active
   cooldown, require proof that removing this one entry's fills clears the
   wait. New orders, amendments and replacements receive no exemption. No
   binding may override a stop, unavailable input or protective priority.
   If a deeper grid level fills first on a flat reference, an unbound
   initial order must use the held-side initial-partial role. With grid
   staging and no cooldown, the original initial remainder and distinct
   deeper levels can each retain their own execution credit.
4. Python validates the complete batch and consumes exact bindings one-to-one
   before ordinary matching. No bound row may reach submission. Replan on
   disappearance or changed terms. Missing historical evidence uses ordinary
   planning after bounded account synchronization. A repriced single
   objective can carry a nonbinding `residual_order_ref` after ordinary
   new-order admission. Allow price tolerance only against that source,
   at equal leaves and role, without increasing entry notional or spending
   loss headroom. No sibling may substitute for a changed partial. Observe
   transitions in `order.partial_fill`. Restart reconstructs from the same
   evidence with no saved decision.

Open orders can show a new execution before either the position or the fill
history reflects it. A change in working leaves, or a first observation with
unproven history, invokes [bounded account settling](equity_hard_stop_loss.md#budgets-history-and-admission)
for ordinary creates and cancels on that symbol and position side. Require a
later position observation and a successful fill-tail fetch begun at least
five seconds after the latest change. The wait ends after 15 seconds from
the first unsettled observation even if history remains unavailable. Repeated
observations of unchanged leaves cannot restart it. This delay grants no
continuation credit. Dedicated HSL protection remains available. A real
position change retains the normal aggregate HSL dependencies.

Rust test fixtures script partial executions through the shared decision path.
This is test-only. It exposes no setting, optimizer dimension or alternate GPU
mode and makes no execution-probability claim.

## Backtest Limit Fill Buffer

`backtest.limit_order_fill_buffer_fraction` is a simulation-only fraction with a canonical config
default of `0.0005` (raw native payloads omitting the field still fall back to `0.0` below).
Limit buys require `low < price * (1 - buffer)` and limit sells require
`high > price * (1 + buffer)`. Equality never fills. The buffer changes eligibility only:
filled limit orders retain the original order price and maker fees. Market execution bypasses it.
Native exchange, backtest and coin-metadata fee rates use `maker_fee_fraction` and
`taker_fee_fraction`: signed scale-one fractions of the existing fill-notional basis. Negative
values remain rebates and zero remains an explicit zero fee. Exchange/cache source keys retain
their existing spellings and precedence at the Python adapters; monetary fill fees retain their
existing fields and sign convention. Retired native fee keys are rejected, including beside the
current keys; required native fee inputs remain required.
The actual fill and next-candle ladder-expansion hint share the same Rust predicate; raw candles
used for indicators, trailing extrema, equity, and risk remain unchanged. Live inputs do not
forward this setting. CPU and GPU optimization treat it as fixed evaluation policy. GPU screening
encodes buffered strict crossings as immutable integer tick boundaries during data preparation; kernels retain
the same fill comparisons and original candle/touch inputs. Prepared-data cache keys and
checkpoint execution identity include the buffer.
Thresholds above all representable order ticks saturate at the maximum tick: this preserves
all-sell/no-buy eligibility without rejecting large valid buffers. Executable price range checks
remain unchanged.
The native backtest payload loader accepts an absent buffer as `0.0` for payloads from before
this setting existed; explicit invalid values still fail. Canonical Python loading always supplies
the field. Orchestrator next-candle hints likewise default absence to zero and reject non-finite
values or ratios outside `[0, 1)` before order construction.

## Live/Backtest Market Slippage Boundary

`backtest.market_order_slippage_fraction` is a backtest simulation knob only. Live orchestrator input
must not read or forward it; live callers intentionally omit `market_order_slippage_fraction` and rely
on Rust's `0.0` serde default for live loss projections. Live market-order execution uses the
current bid/ask snapshot plus exchange-side behavior, controlled by `bot.portfolio.execution.market_orders_allowed`
and `bot.portfolio.execution.market_order_near_touch_fraction`.

Native execution inputs use `equity_floor_fraction`, `market_order_near_touch_fraction`,
`market_order_slippage_fraction` and `limit_order_fill_buffer_fraction`. Values and buffer
positions are unchanged. The raw backtest boundary rejects retired execution keys and
`max_realized_loss_pct`, even when the corresponding current key is also supplied; an old
policy must not silently disappear into an optional default. Omitted current optional fields
retain their existing defaults. Released-v8 config conversion remains a separate explicit step.

## BTC Collateral Ratios

Native and configured backtest inputs share `btc_collateral_target_ratio` and
`max_usd_debt_to_wallet_value_ratio`. Their common denominator is current total wallet value in USD:
BTC holdings marked at the current BTC price plus USD cash, excluding unrealized trading PnL.
The target numerator is BTC market value; the debt numerator is `max(-USD cash, 0)`.
Targets above one remain leveraged allocations. Initial allocation uses the target directly;
the separate debt ceiling limits subsequent top-ups. Null, zero and negative debt ceilings remain
uncapped. Omitting the native debt ceiling retains null, while the native target remains required.
The raw boundary rejects retired collateral keys, including the unpublished equity-denominator
spelling, even if the current key is also supplied. These rejections do not add migration aliases.
GPU backtests continue to require a zero collateral target; nonzero collateral uses the CPU.

## Close Recursion Contract

Close orders are computed recursively when the close threshold depends on wallet exposure:

1. Compute the next close from current position exposure.
2. Size it up to `close.qty_fraction`.
3. Simulate that close as filled.
4. Recompute wallet-exposure ratio.
5. Repeat until the position is exhausted or the ladder is complete.

If effective `close` retracement `<= 0.0` and `close.threshold_exposure_ratio_slope == 0.0`, recursive closes all
have the same price. Rust intentionally emits one full-position close in that case; `close.qty_fraction`
is effectively moot because multiple same-price slices would be redundant.

## GPU Price EMA Precision

EMA Anchor and Trailing Martingale share the price update and bootstrap.
Bootstrap each entry price EMA from its Rust-supplied sample count with normalized
weight mass and a compensated running mean. Discard the mass after bootstrap and
carry the price residual into the scalar recurrence. Constant prices must remain constant.

EMA Anchor keeps a residual for each of the three band prices on each side,
including across dispatch boundaries. Volatility, volume and unstuck EMA
inputs retain their own update rules.

EMA Anchor keeps a quote's integer tick count apart from its remainder. The band
residual and the offset and inventory shift are added in tick units before
directional rounding. Multiplying at price magnitude first can round a nearby quote
onto the integer, after which floor or ceil selects the adverse neighbor. Price steps
with an integer reciprocal, such as `0.01`, use that integer. A flat band with zero residual equal to an
on-tick close uses the prepared tick for both band and shift. Nonpositive bid
targets cannot become positive through rounding. The shift also keeps its fractional
ticks separate, with rounding tolerance capped at 0.0001 tick. Float32 candles, offsets and other steps
still limit resolution, so quotes extremely close to a tick can differ from Rust.

EMA Anchor GPU fitness and service checkpoints identify this price arithmetic as
`compensated_f32_v2`.

## GPU Trailing Martingale Entry Precision

Directional NVIDIA CUDA replay with ordinary market orders disabled carries passive
position costs and joint cash in f64. The non-recursive entry gate compares whole
quantity steps against the original total exposure limit and threshold, including
the Rust strict exposure margin. Passive reductions remove proportional cost.
Actual net fills enter the existing binary32 realized-memory recurrence once.
An exit without a passive tick or loss of unambiguous quantity units ends the
passive cost history. Subsequent gates use the usual f32 calculation. A candidate
whose quantity cannot be decoded uses the f32 gate for that decision. The recursive
gate, fused sides and other vendors retain their existing gate arithmetic.

## GPU Market Execution Price Preparation

Native GPU preparation asks Rust to choose market SELL and BUY tick counts from the original
f64 candle closes, f64 slippage and venue price steps before packing replay inputs as f32.
The helper uses the CPU market-price rounding and minimum-price rules. Every active result
must prove a unique positive int32 tick count at the canonical decimal step; ambiguous or
out-of-range results fail preparation. Zero is reserved for inactive candle/coin cells and
must never become an active execution price.

Shared Metal/CUDA replay consumes those immutable counts for ordinary market fills, HSL
panic fills and delisting closes at their declared execution indices. Touch eligibility,
quantity sizing, marking and fee policy retain their existing inputs. GPU state and decoded
physical prices remain f32, so matching tick decisions do not establish exact financial
trajectory equality for every configuration.

## Close Reducer Compatibility

Rust reserves at most one protective reducer per coin and position side. Panic manages its
position independently and bypasses the gate. For TWEL/WEL repair and auto-unstuck, Rust
compares the admissible quantities and commits the winning quantity and reservation together.
Remaining alternatives are re-evaluated against the shared headroom after each reservation.

Within the reducer tier and the ordinary tier, immediately executable closes take priority,
followed by favorable signed entry distance at executable touch. Passive closes are ranked
by normalized distance to their resting touch, then signed entry distance. The rank keys
round these binary32 fractions to the nearest multiple of `2^-20`, with halfway values
rounded away from zero. Canonical order identity resolves equal keys across sides and
symbols. CPU risk planning uses completed market observations. The projected route determines fees and loss, while subsequent candles
determine simulated fills. Limit fills in the candle simulator use its resting-maker contract.

Ordinary grid, trailing and EMA-anchor closes share the remaining position capacity. The
allocator rechecks quantity and venue minimums after normalizing the close wave. Loss-sized
closes keep their price and route. A positive allowance can fund a single upward quantity-step
or minimum-order overrun, which exhausts that budget for the rest of the allocation. Final
allocation diagnostics carry proposed and admitted quantities, route, loss and headroom.
Live execution also reserves outstanding exchange orders and unresolved transport attempts
using native loss projections. Conflicting replacements wait for confirmation and a fresh plan.

## Adaptive entry timing and RMS directionality

Rust owns signed RMS directionality, its use as a lower-is-better Forager component,
and additive cooldown minutes. The shared side-level float span lives under
`forager.rms_directionality_ema_span_minutes`. CPU backtests strictly require the last
`ceil(20 * span) + 1` completed one-minute closes with zero-seeded exponential weights,
using rolling aggregate stacks with amortized constant work per candle that agree with
replay within floating-point roundoff; all-flat windows are exactly zero. Healthy complete
live 1m windows replay the identical window (bit-identical to Rust), while incomplete live
history uses the best-effort resolution-ladder and bias-corrected short-run policy in
[the error contract](../error_contract.md) and
[the candlestick manager contract](candlestick_manager.md). No RAM-only indicator state is
needed for restart. Missing history without an authoritative basis is absent, never a
neutral score. CPU candle intervals other than one minute are rejected
when an RMS consumer is enabled. Dormant weights on a statically disabled side do
not request RMS history, allocate CPU trackers, or restrict candle intervals. Optimizer
dataset preflight checks finalized per-coin eligibility and overrides across reachable
boundary configs. Entry-ineligible sides do not restrict intervals or RMS activation.

Canonical runtime binding plans represent omitted numeric dimensions as fixed effective values;
reusable exports retain authored domains. A side bound wins, else a side value is fixed, else a
global bound owns one coordinate fanning out to inheriting targets, else the effective value is
fixed. Portfolio domains own one coordinate. Source/binding identities distinguish equal-valued
pins and canonically order prepared source entries. A selector matching an inheriting side fixes
the shared coordinate; incompatible anchor target values require explicit side bounds. The lean
starter has no ranges; maintained examples and the explicit recommended preset declare domains.
A missing maximum-duration bound is hydrated only for a finite ceiling; null remains
unbounded. Released-v8 conversion materializes its inherited mandatory domains from
frozen released defaults while retaining previously optional adaptive freezing.

Authored `enable_overrides` remain explicit derivation policy after gene assignment. Mirrored
short parameters, coupled unstuck spans and the lossless-close threshold may therefore move with
their source parameters despite omitted/fixed target genes. A fixed target domain or selector
constrains the independent genome, not the result of an authored derivation. Preserve existing
transformation and runtime/scenario precedence; describe derived targets separately from fixed genes.

Forager normalization may not move an omitted, constant, selector-fixed, runtime-pinned, scenario-pinned,
or anchor-fixed positive weight while siblings vary. Such partial searches fail before
evaluation; require explicit authority for every participating positive coordinate or
freeze the entire group. An omitted zero may remain zero only when the reachable all-zero
fallback does not activate that coordinate while siblings vary. Full-group search retains shared normalization.
Fixing every raw weight to zero preserves those independent genes; it does not disable ranking.
Rust retains its existing all-zero fallback to EMA-readiness-only ranking. An active canonical
reload can display `ema_readiness=1.0` while retaining the same authored bounds and pins and
native economic behavior. Result cleaning preserves raw bot values; validate a detached,
normalized effective view without rewriting candidate genes or optimizer authority in place.
Validate root and active scenario pin authority in application order before market/data preparation,
including scenarios supplied externally. A complete atomic weight-object pin freezes the group;
an incomplete replacement fails rather than inheriting missing coordinates.

Forager may carry a cached observation (exact or live best-effort, with remote-enabled
reads upgrading cache-only degraded memos) only within the existing candidate age budget
checked at the final cutoff, including when a symbol moves from cache-only to
remote-enabled planning. After a remote candle timeout, try the canonical local window.
Canonical 1m updates (and, for coarse-dependent degraded memos, 15m/1h updates) invalidate
affected observations and all ages are rechecked at the final decision cutoff. Cooldown requires an authoritative-ending window at the latest completed minute—allowing a bounded
20-second minute-rollover grace window after `:00` where the immediately preceding closed minute
(`end - 60s`) remains acceptable while the newly closed 1m candle is in flight, failing closed once
grace expires (using the same live best-effort ladder when full 1m history is incomplete). Their
values remain separate in the input envelope. Missing
RMS is scoped to the consuming entry or ranking branch; closes remain independent.
Live `rms_directionality_unavailable` carries separate `current` and `forager` span
lists. RMS transport failures must not set the generic missing-strategy-input
permission. A valid cached ranking value does not satisfy current cooldown input.
CPU history requests include RMS only for reachable consumers; scoring alone needs no
history when a known eligible side universe fits fixed slots with dynamic WEL disabled,
or has at most one coin. Shared trade activation does not wait for RMS.
Per-coin `warmup_minutes_source` distinguishes producer-stamped `history` from
`activation` budgets. Only known history metadata may be replaced by a candidate's
non-RMS activation budget; optimizer activation stamps and untyped external budgets
remain authoritative. Rust's zero global warmup retains its automatic non-RMS
fallback. Python sends the minimum positive budget when it explicitly computes a
zero activation budget for an adverse-RMS consumer.
When ranking is required, each candidate must have every weighted feature at the decision
cutoff under its feature's readiness policy. Rust excludes candidates with explicitly
unavailable inputs and selects from those that remain. If the remaining candidates fit the
free slots, Rust can select them without scoring. Live defers a side's first ranking until
the startup refresh has attempted each candidate or confirmed its local coverage. Once the
sweep completes, ranking decisions use the candle evidence for each cutoff, and candidates
rejoin as soon as their features are available.

CPU backtests mark exact spans still warming from known listing history in
`rms_directionality_warmup_spans`. Warmup excludes only the affected candidate when ranking
is required. Adverse cooldown still defers the specific entry branch that needs the score.
The marker clears once enough closes exist. Closes and protective reducers remain independent.
Unmarked missing RMS and malformed scores remain fatal. Backtest preparation may accept gaps
up to `gap_tolerance_ohlcvs_minutes`. Healthy live RMS replays a continuous completed-minute
window (using flat closes for verified no-trade minutes with a known prior close and for
internal gaps within the shared [live EMA gap limits](../error_contract.md)); when no
complete exact window exists, live RMS falls back best-effort through in-memory 15m/1h
supplementation and bias-corrected short-run replay per [the error contract](../error_contract.md)
and [the candlestick manager contract](candlestick_manager.md), always requiring an
authoritative 1m endpoint within scope age. Ranking uses an authoritative-ending window
whose end is within the existing forager age allowance checked at the final cutoff.
Current-scope cooldown requires the latest completed minute (within its bounded 20-second
minute-rollover grace window after `:00`) and reads a scope-specific cache.
Degraded-input transition alerts (`ema.rms_degraded_inputs`) debounce transient `degraded -> unavailable`
flickers for 30 seconds and bridged-only kind flaps (including sole-`bridged` entry blips and `bridged`
additions/clearances on already degraded windows) for 90 seconds, while keeping non-bridged kind changes,
sustained bridged degradation, sustained unavailability, and full recoveries from reported degradation immediate.
The Python output validator evaluates the submitted cooldown inputs through the
same pure Rust policy, rather than trusting a producer-echoed duration.

When live marks the current span unavailable, Rust can still evaluate a held add
with no partial-fill group and no warmup for that span. Require a positive
last-increase timestamp no later than the decision, or no increase found over
confirmed fill coverage through the decision spanning the full cooldown ceiling.
Live supplies the verified window start in `cooldown_history_start_ms`. An
expired position-delta guard may disappear on restart without changing this
decision. A recent position increase observed after its fill can still delay a
running process until the effective cooldown from that observation expires,
as with a complete score. Restart reconstructs timing from fills. Missing
coverage cannot prove expiry. With factual exposure fixed,
evaluate the ordinary duration at adverse scores zero and one. Nonnegative weights,
clamps, rounding up to milliseconds and saturating deadline addition preserve
monotonicity. The action can only narrow from full ladder to one add to blocked.
EMA Anchor and sequential retracement staging already limit adds to one.
Use the common action only when both endpoints agree. Otherwise retain scoped
`rms_unavailable`. Neither bound supplies an observation, a duration for a partial
reference or a ranking score. Recompute from the current input on every decision.

Cooldown uses nonnegative additive weights for existing exposure ratio (without a
unit cap) and adverse signed RMS. Apply floor/ceiling once after composition.
A validated policy whose base/floor already reaches its ceiling is constant and
requires no modifier inputs. Inactive adverse modifiers impose no RMS history or
interval requirement; optimizer bounds must account for nonconstant corners.
Enabled weights require a finite ceiling; structural fill coverage, pair activation
and restart anchors use that horizon even at base zero. Live approval gates initial
entries, not DCA on held graceful-stop positions. Keep held-side cooldown history and
adverse inputs conservatively; effective trading modes remain Rust's decision.
Current effective duration,
not base alone, governs elapsed-time gating and entry-ladder staging. At effective
zero retain existing strategy rules. Partial entry fills start cooldown immediately. Only the [unchanged working remainder](#working-limit-remainders) may be exempt from its own wait.
All new weights default to zero. Metal/CUDA screening supports these settings for
EMA Anchor and Trailing Martingale, including directional and fused portfolios.
GPU RMS uses a finite exponential recurrence, reads the expiring return from immutable
candles, and periodically rebuilds to bound float32 subtraction error. Replay checkpoints
preserve each candidate/coin/side accumulator; exact Rust validation remains authoritative.
The GPU parameter-layout revision invalidates older optimizer checkpoints.

## Source Of Truth

Rust owns strategy dispatch and order behavior. If Python docs, adapters, or tests imply old
`trailing_grid` behavior, update those surfaces to match Rust rather than adding Python-side
behavior patches.

## Validation

- Rust unit tests cover strategy dispatch, entries, closes, recursion, risk, and unstuck behavior.
- Python tests use the verified real extension when asserting Rust output.
- Live/backtest parity tests compare optimized behavior with a simple reference contract.
- Config schema tests reject removed fields and strategy kinds before hydration; released-v8
  conversion tests cover explicit transformations, conflicts and file/inline precedence.
- Behaviorally relevant changes include a bounded real backtest smoke.

## Key Code And Tests

- `passivbot-rust/src/orchestrator.rs`
- `passivbot-rust/src/entries.rs`
- `passivbot-rust/src/closes.rs`
- `tests/test_orchestrator_json_api.py`
- `tests/test_orchestrator_integration.py`
- `tests/test_auto_unstuck_allowance.py`
