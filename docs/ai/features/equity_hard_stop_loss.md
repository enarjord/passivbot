# Equity Hard Stop Loss contract

Live and CPU backtests share Rust’s forward `ScopeState`. GPU replay maintains an
independent device recurrence in the Metal shader source. Changes to either
implementation require device parity verification.
Python acquires immutable facts and enforces execution admission. The
[numerical contract](../../v9_risk_model.md) freezes arithmetic, sampling and bootstrap;
the [user guide](../../equity_hard_stop_loss.md) covers configuration.

## Signal authority

- `coin` is one symbol/position-side scope; `position_side` is every position on one side;
  `portfolio` has one explicit `bot.portfolio.risk.hsl` policy across both sides.
- Slow decaying currency drawdown uses scoped UPNL deltas and ordered net realized
  cashflows, including fees and signed rebates. Balance/slot changes are budget facts,
  never scoped trading PnL. The independent fast EMA smooths the contemporaneous ratio,
  rather than currency drawdown normalized against a later budget.
- Current RED is strict `min(raw_ratio, ratio_ema) > drawdown_threshold_fraction`. Finite nonpositive
  equity or denominator is immediate RED with diagnostic ratio 1. Nonfinite or
  overflowing required inputs are errors. GREEN retires unfinished panic intent.
- Completed minute marks, genuine fill boundaries, observed budget changes and factual
  account reconciliations commit economic samples.
  Backtest fill accounting, conversions and risk budgets use the last completed BTC
  collateral close. The next close revalues the wallet at the completed-bar boundary.
  Completed marks precede next-bar executions at equal timestamps. A current quote
  previews cloned state and cannot become a later D/EMA baseline. Repeated queries
  never reapply fees or decay. Terminal completed marks remain observations even
  when their equity triggers liquidation; a depleted fill does not consume a future close.
- The new risk arithmetic follows the explicit binary32/FMA graph. Inventory and
  fee/PnL accounting retain their existing precision and conservation contracts.

## Episodes and finite cooldown

A proven flat-to-exposed transition initializes drawdown and fast EMA to zero before
entry economics. Partial closes and aggregate constituent changes retain the episode.
Flatness means zero gross inventory, including a hedged portfolio.

A final close qualifies when its latest causal pre-fill assessment OR its post-fill
accounting assessment is RED. The integer deadline is flatten time plus the configured
finite duration. Manual closes qualify identically. Later GREEN, balance changes and
flat queries cannot cancel, renew or recreate that event. Corrected facts require
reconstruction. Zero duration permits immediate restart. Actual new exposure clears
an old terminal record. No `never` policy or local permission journal exists.

Rust's reconciler owns missing or ambiguous historical facts and reports its estimates.
With an unknown exposed prefix, observed current size/basis/mark/budget initialize an
explicit approximate seed with M=R, avoiding a new fast-EMA warmup that conceals current
loss. This is not proof of an infinite history. Missing current facts remain unavailable.
A delayed or missing final fill may use the documented causal timestamp estimate;
without retained causal fill evidence it cannot invent a historical cooldown.

## Budgets, history and admission

Current HSL observations expose `signal_raw_fraction = D / (E + D)` and its fast
`signal_ema_fraction`; `trigger_signal_fraction` is their minimum. `D` is the USD drawdown
memory and `E` is the applicable scope budget plus unrealized PnL. The explicit insolvency
diagnostic remains `1.0`. The native risk observation names its currency amount
`drawdown_memory_usd`; the private realized-loss memory is a separate accounting surface.
`drawdown_threshold_fraction` is the existing configured threshold.
Detailed report summaries use `signal_raw_max_fraction`, `signal_ema_max_fraction` and
`panic_fill_loss_sum_usd`, the loss-only sum of net panic-fill PnL.
Current smoke reports expose `red_threshold_gap_fraction = threshold - trigger_signal`:
positive is below RED and negative is beyond the threshold. `red_threshold_proximity_percent`
is `100 * trigger_signal / threshold`; `ema_red_threshold_gap_percent` is
`100 * (threshold - signal_ema) / threshold`. These are scale-100 observations with unchanged
rounding, not scale-one fractions. Historical top-level event-tape keys remain isolated readers.

Coin budgets divide raw balance by configured applicable slots. Flat zero-slot scopes
are inactive; an enabled coin scope holding inventory with zero slots fails explicitly.
Aggregate budgets use raw balance. Coin-only excess-allowance scaling uses
configured WEL/TWEL headroom through the same bounded entry-sizing policy. Actual
exposure never sets that multiplier. Reject aggregate scaling; coin policies may override the scaling switch. Historical ratios retain observed contemporaneous budgets;
missing historical budgets require an explicit estimate diagnostic.

Each effective HSL policy uses its own `memory_ema_span_minutes` and independent
`drawdown_fraction_ema_span_minutes`. Bootstrap targets five memory spans, capped by `live.startup.risk_bootstrap_max_lookback_minutes` (at most 90 days), and retains
the full finite HSL cooldown horizon. Live policies whose cooldown exceeds the supported
cap fail explicitly. Acquisition coverage is distinct from exponential memory.
Historical candle gaps/coarse projections follow the numerical contract and disclose
approximations. An empty flat pair needs no invented mark or contract multiplier.

Fresh account balance, complete positions, orders and acted-on quotes remain mandatory
before writes. A [stale position after a fill](../../v9_risk_model.md#bootstrap-correction-and-restart)
can make the affected scope unavailable even on first entry or final exit. Rust returns
`causal_position_snapshot_precedes_fill` without a decision, risk sample or lifecycle events.
Re-evaluate on the next account read under the existing refresh schedule.
Historical uncertainty does not create a second fallback controller or
preserve old permission. Keep protection-first scheduling, shutdown checks, plan receipts
and connector admission. Bounded position/fill settling applies to history acquisition
and ordinary writes. Dedicated HSL cancels and reduce-only panic closes use the latest
confirmed account observation without waiting for retrospective fill history. Confirm
account state after the batch. Keep current account and permission checks at submission.
An acknowledged close may already have reduced the exchange position. The remaining
bound actions may use the same confirmed observation until a newer account fact,
invalidation or uncertain response is observed. Only the bound protection actions use that allowance.
Cancel resting entries and same-position orders before market panic creates.
If an entry cancellation remains unacknowledged, including when the batch
cap defers it, wait before flattening its risk scope. A still-resting
same-position reduce-only order also blocks the affected market create.
Same-position limit replacements still wait for cancellation confirmation.
The [ordinary wave rules](../error_contract.md#live-action-readiness) recheck
HSL permission before each submission and stop when new protection applies.
The execution owner returns to its normal refresh and protection path after
the wave. Bitunix's venue-specific waves require all HSL scopes to be disabled,
including coin overrides.
Routine account-change reporting
runs after protection in one owned background task with one coalesced pending receipt;
slow or failed diagnostics cannot become a protective prerequisite. Ordinary strategy, auto-unstuck
and the realized-loss gate retain their own readiness requirements. Unstuck and the gate use
one account-wide realized-loss memory under `bot.portfolio.risk.loss_realization`. Each
canonical net-realized fill enters that memory and the economic ledger once. The gate's
explicit enablement controls its use of the shared memory and its cap applies at account
scale. Panic orders bypass the gate and their fills still contribute to realized-loss memory. A bounded authoritative
suffix starts from an explicitly unknown-prefix zero initializer unless a known
origin is factually proven. Attenuation is a disclosed estimate, not exact-history
or safety proof; losing the initializer declares a new bounded bootstrap.
Passive per-symbol HSL quote reads update the owner's factual quote cache without stamping the
planner's market-snapshot surface. A protective wave stamps its cohort when it has panic or
retired-order work, under the same input validation and write admission rules.
Schedule candle reads from the protective capture's held positions and in-window
canonical fills, including cached fills before a successful remote receipt. Order-only
and approved flat symbols do not expand this cohort. Freeze each request before
protective writes. One owner shares a bounded reader across local and remote work.
For new symbols, check held positions first and then flat symbols by most recent
in-window fill across both sides, breaking ties by symbol. This ordering is only an
acquisition hint. Rust determines gross flattening and cooldown qualification.

A remote sweep follows its initial local batch. While that sweep runs, a protective
capture can start one cache-only batch for newly relevant symbols. Further additions
coalesce at the next capture after that cache batch finishes. Keep the remote cohort
fixed and prune departed symbols when both tasks are idle. Publish each symbol's
resolutions together. A concurrent local batch that cannot acquire reader slots
remains eligible on a later capture. While timed-out reads resist cancellation,
skip new overlapping batches. Only the background sweep may wait for an existing
cache batch before starting another symbol. A refresh whose cache fallback cannot start
because the reader is busy retains the previous tapes for those resolutions with
their original clocks. Empty or failed manager reads count as attempts until the next routine
refresh. Only scheduling a nonempty remote cohort advances the 60-second deadline.
Acquisition never gates protection or certifies that a reconstructed cooldown is complete.

With HSL enabled, one owned background task prepares the ordinary symbol universe,
remote candle data, EMA inputs and quotes. It can join an account refresh already in flight
before giving the current owned fill task up to two seconds. Early trailing work only preloads
factual candles under one bounded remote budget. On Hyperliquid a new routine fill refresh can
share the order limiter and replace an ordinary plan's consumed receipt while its write is queued.
When ordinary preparation is available or in progress and fill inputs are ready, run protection
and the ordinary attempt against the latest published history, then start a due routine refresh in
the same pass. Schedule it after recoverable I/O failures too, except when exchange backpressure
or an explicit retry delay requires waiting. Keep bootstrap, history-window repair, pending fill
confirmation and in-flight reads on their existing schedule.

If a preparation is ready at entry and the previous account cohort is still current,
the owner can run protection before the scheduled read. The serialized owner then refreshes
balance, positions and open orders and runs protection on that cohort. When a write requires
account confirmation, start new preparation from the confirming cohort.
After protection it can consume one ready preparation, including work that completed during
the same pass. It verifies that the just-refreshed account cohort survived protection
and that the prepared positions, open orders, sizing balance, required fill facts,
universe and modes still match. Rust sees the current exact raw balance. Ordinary
plan freeze and connector admission require unchanged snapped balance and tolerate
sub-tolerance raw-balance jitter (below 0.1%, capped by
`live.account.balance_hysteresis_snap_fraction`, with no threshold or sign crossing) only for
independent ordinary writes (entries, cancels, and non-loss-spending or zero-loss closes);
loss-spending creates, unstuck creates, TWEL auto-reduce creates (`close_auto_reduce_twel_*`),
and protective waves require exact raw-balance equality
with the bound plan and allocation until a fresh Rust plan confirms eligibility.

Select the complete quote cohort at the canonical fetch age and retain its factual
acquisition timestamps. Preparation and quote retries leave planner surface publication
to the owner. When quotes expire, one full-cohort quote retry can overlap the scheduled
account read. Reusing the strategy with renewed quotes (including shared cache hits)
requires the same completed minute and no Forager cache-dependent readiness. For
carried close EMAs, freeze the earliest original observation deadline across spans and
symbols. Check the minute and deadline before scheduling each renewal and again
when it starts. Check the deadline at consumption even with the original quotes.
A renewal cannot extend that deadline.

On repeated expiry before acceptance, give one ordinary task up to one second after
protection. An expired concurrent quote retry can still use one post-protection
renewal for that strategy. Otherwise rebuild the full preparation if renewal is
ineligible or already spent. The task must return against the exact cohort that
ran protection. A change to its sizing balance also rules out close-only rebase. Work
that outlasts the wait remains owned across passes. A recovery ready at the next
pass can run immediately after pre-read protection, before another slow account
read ages its quotes. This requires the original, still-current account cohort,
no pending confirmations, no detected changes or protective writes, the same
completed minute, valid close EMAs and current prepared quotes. Recheck the
completed minute, close EMA deadlines and the quotes used in the calculation
before service. A newer cached quote cannot extend the plan's lifetime.
Keep normal account, universe, trailing anchor and receipt checks. If the account
expires during calculation, discard this recovery plan. Do not retry it against
a later account read, even if the account facts appear unchanged.
Keep the scheduled account read, its protection pass and the normal inter-cycle wait.
When preparation consistently finishes during the next slow account read,
[ordinary planning can still stall](../../troubleshooting.md#ordinary-planning-stalls-during-slow-account-reads).
See [expiry escalation](../error_contract.md#live-action-readiness).
The planner, venue order caps and reconciliation ranking use the same accepted
quote cohort.

For held trailing positions, read the current local candles after protection. Confirm the
account cohort, current quotes and trailing anchors after that read. Freeze the actual HSL
candle-source and fill receipts, then derive trailing inputs and pending confirmations
from current canonical fills and the acquired candles without yielding after the first
fill or confirmation read. Revalidate prior trailing evidence under the
[canonical fill-confirmation contract](fill_events_manager.md). Same-ID corrections
require current after-state and replay facts. Missing cached coverage stays explicitly
unavailable. A receipt renewed before consumption can supply the new factual inputs.
A replacement after consumption invalidates reconciliation, ordinary acceptance and
connector admission, including equal payloads and empty plans.

The active plan strongly owns consumed receipts through execution. Per-order wave
history keeps weak references. Retire receipt identities on completion or discard.
Expired or retired references fail closed. Record bounded defer reasons and the
post-protection calculation duration without raw input payloads.

With HSL disabled, ordinary preparation retains initial receipt and readiness checks.
Periodic fill-history polling backs off from 5 seconds to 60 seconds once HSL is disabled and
fill history is confirmed, covered, and idle, waking immediately back to the 5-second cadence
(while respecting explicit retry-after deadlines) when fill confirmation, coverage recovery,
position/fill settling, trailing anchor confirmation, a missing acknowledged entry, unresolved
write/close recovery, or a failed fill refresh requires prompt polling.
A due poll blocked by position settling or an in-flight read stays due for the next eligible
pass. If a slow read already satisfied the confirmation, resume normal polling. A newer
position revision or overlap request still needs its own read. Respect exchange retry
deadlines and keep strict history coverage checks on the fast cadence during repair backoff.
It can join an account refresh already in flight before native calculation and
reacquires canonical quotes after the wait. If another refresh starts during quote
renewal or the final local candle read, the background task can join it once and
repeat those reads after checking the prepared facts against the completed account
cohort. The retry wait is bounded by the account age limit and leaves the owner's
refresh running. The serialized owner can recheck a ready plan once after the scheduled
refresh and protection if account age alone blocked it. The plan retains its original
snapshot and acquisition times. Admission requires exact account facts, valid clocks,
no pending confirmations and current consumed receipts.

The offline fake runner settles reads started during market initialization before candle
warmup so their completion order cannot change the first warmup capture. It uses the same
bounded startup drain as a skipped initial trading cycle. Failed reads retain their error
contract and unresolved acquisition stops replay. This adds no live wait or fill requirement.

The offline fake runner drains unmet account confirmations, owner-required fill readiness and
ordinary execution changes before advancing a bar. After a typed create/cancel connector deferral
or an ordinary account-confirmation request, a fresh accepted ordinary plan must complete without
another write or deferral, with its real planning account generation still current. Protective
plans cannot clear that receipt. An accepted empty or policy-filtered nonwriting plan can settle
when its generation is current. Each pass uses the normal owner and fresh planning. The eight-pass
readiness budget permits one additional eight-pass drain after actual ordinary execution progress;
generation changes alone do not extend it. Exhaustion is explicit and cannot certify a completed
bar. Optional fill debt does not create a new readiness requirement.

## Configuration and validation

Normal backtest reporting retains native typed plot observations while exposed or in
cooldown, plus the first inactive boundary. This is independent of verbose diagnostic
dictionary retention and never supplies trading inputs or metric support. Preserve
native ordering at equal timestamps, immediate insolvency flags, and all lifecycle
events. Report-only gaps indicate omitted idle periods, not fabricated observations.
Executed-episode records use the same native owner, loss-only net cashflows and causal
account-balance anchor as the core metric accumulator. Actual HSL order fills retain
their originating controller episode through later GREEN observations; this accounting
identity never preserves trading permission. See `backtest_metrics.md` for execution
attribution, exclusions and definition-version requirements. Metrics-only optimizer runs
retain neither plot observations nor verbose rows.

Released-v8 configs require explicit migration to config schema v9.0.0, including CLI mutations, overrides,
scenarios, seeds and optimizer bounds. Mode `unified`, rolling-day memory and restart
selectors and the separate realized-loss gate window are migration inputs only.
Active gate contexts require explicit acknowledgment of decaying realized-loss memory and a shared EMA span.
`portfolio` policy is never inferred from a side.
The offline converter requires explicit acknowledgment for authored `never` and
potentially active tagged `threshold` restart policies, including in best-effort
mode. See [migration policy](../../v8_to_v9_migration.md).
New memory span/allowance semantics require
retuning; migrated optimizer fitness and old checkpoints are invalid evidence.

CPU/GPU replay retains constant risk state per scope and never scans historical candles
after a fill or query. Live startup/correction may replay factual history. Disposable
derived-cache rebuild reproduces intent from the same retained boundary and ordered facts.
Bound factual history using the acquisition horizon, full supported cooldown and at least
one minute. Once history exceeds twice this horizon, checkpoint just before the completed
minute at `now - horizon`; retain compact D/M, clocks, lifecycle/deadline, causal inventory
and marks, the later factual suffix and one predecessor budget. Discard older raw grids,
steps, initializer duplicates and diagnostic event vectors. Routine pruning never resets
remembered drawdown or renews/cancels a known cooldown. A time horizon bounds age, not bytes
under arbitrary event rates.

A disposable live replay cursor can resume after the last capture when the
admitted prefix is unchanged. Check overlapping prices and raw fill revisions,
including identity conflicts, before resuming. Apply later cohorts through the
same forward replay as a full rebuild. Retain every actual source read needed for
later corrections. Refresh admission diagnostics, current budget and quote preview
on every capture. Publish appended prices and event counts only after validation
succeeds. Uncertain ordering, changed support and cache loss use full factual replay.

Discard the economic tape after evaluation. Only the verified cursor can
extend the existing fold. On a miss, including the first capture after pruning,
refold the current tape once from the boundary or initializer. Work counters
include refolded events but exclude the already applied boundary baseline.
Count committed events using timestamp runs so an unavailable capture can
prune the previous count without committing its new events.

Retained prices store one exact close per observation and a start timestamp per
run of consecutive minutes. Gaps and off-grid timestamps remain distinct.
Missing input rows leave prior observations intact unless explicitly invalidated
within the source capture interval. An invalidated interval can resume only
when the replacement matches all retained rows in that overlap, including
both endpoints. Submitted corrections win at equal timestamps.

Live account reads share size and basis in source-ordered blocks. Keep the actual
position and mark clocks, with capture order breaking source ties. Unchanged
inventory can still reconcile a late or corrected execution at the first qualifying
read. Never interpolate a read between endpoints or commit a preview quote.
Native cache counts distinguish inventory blocks (`retained_positions`) from
source endpoints (`retained_position_clocks`). Exact clock storage still scales
with distinct reads inside the retention horizon.

Live capture can reuse strict JSON encodings of retained budget rows within a bounded in-memory
memo. Replacement and pruning release the corresponding encodings. Captures beyond the memo's
limits still encode the complete budget facts with the same wire format.

Expire dormant owners and their budget maps after their horizon. Partial capture absence
is not proof of flatness. Restart, owner loss, incompatible policy or a correction requiring
discarded support uses explicit bounded approximate reconstruction, which may shift timing
in either direction. Exact unknown historical RED qualification cannot be promised after a
cold restart. Supported factual corrections and intentional policy changes may change a
deadline; routine pruning and cache rebuilding may not. Keep no persisted panic latch.
Corrections inside support rebuild exactly from the compact boundary. Native diagnostics
report initializer status/clocks, retained support, boundary, horizon and reconstruction
reason. Cache counts cover facts, committed events, event vectors and owners. Do
not mark a no-ledger unavailable/inactive result as initialized. Account
reconciliation cannot use a later mark as an earlier causal valuation.

Backtest stop counts describe observed current permissions and same-capture lifecycle
transitions. A newly reconstructed historical breach cannot add a stop or restart when
the current permission is GREEN. Same-time execution sequences remain observable even
when their elapsed RED duration is zero.

Require independent arithmetic fixtures, Rust/property tests, source-verified native
callers, real fake-live planning/reconciliation, history corrections, restart cuts,
pre-RED/post-GREEN flattening, cooldown boundaries and HSL-disabled controls. Supported
GPU numerical acceptance requires actual Metal/CUDA execution; absent hardware is missing
evidence. V8 is an economic/performance control, not the v9 correctness oracle. Account
return/drawdown and recovery metrics remain independent of the HSL signal. Useful-search
acceptance includes required CPU confirmation, held-out scenarios and durable export.
Live trials and merges need separate authorization.

## Code map

- `passivbot-rust/src/hsl_decay.rs`: shared forward arithmetic and lifecycle.
- `passivbot-rust/src/hsl_v9_live.rs`: factual reconstruction and live native API.
- `passivbot-rust/src/hsl_v9_continuity.rs`: retained facts, forward fold and correction rebuild.
- `passivbot-rust/src/hsl_retained_prices.rs`: ordered price runs and correction merge.
- `passivbot-rust/src/hsl_position_history.rs`: source-ordered inventory observations and fill crossings.
- `passivbot-rust/src/hsl_{history,snapshot,prices,support,intent}.rs`: factual support and envelopes.
- `passivbot-rust/src/backtest_hsl_runtime.rs`: forward CPU integration.
- `passivbot-rust/src/backtest_hsl_report.rs`: detailed observational reporting and core episode facts.
- `passivbot-rust/src/backtest_core_metrics.rs`: causal selected performance observations.
- `src/live/hsl_*`: capture, acquisition, admission and diagnostics.
- `src/live/hsl_continuity.py`: bounded factual ownership and transactional initialization.
- `src/config/hsl.py`, `src/config/risk_memory.py`: canonical validation.
