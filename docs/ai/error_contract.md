# Trading-Critical Failure And Degradation Contract

This contract applies to exchange state, strategy indicators, risk inputs, fill/PnL history, order
construction, and exchange writes. It distinguishes failure of one operation from failure of the
whole bot.

## Failure Vocabulary

- **propagate**: a lower layer preserves the exception and actionable context for caller policy.
- **unavailable**: a required surface is explicitly absent or unusable; no neutral value is invented.
- **defer**: only the affected action or order class is postponed pending required inputs.
- **fail closed**: an action that cannot be evaluated safely is prevented.
- **degraded**: a documented bounded fallback is active and observable.
- **fatal**: startup or the process must stop because no safe caller policy remains.

“Fail loudly” means propagate, expose unavailability, or stop at the contract boundary appropriate
to the caller. It does not mean every failed symbol fetch must crash the whole bot.

## Liveness Versus Input Perfection

Acting on uncertain, stale, or incomplete data is undesirable, but blocking the live bot from
emitting orders because of overly strict completeness gates is worse. Passivbot trades leveraged
martingale mean-reversion with equity hard stop loss; in that regime, stalling closes, DCA,
protective actions, or routine minute-boundary order updates is far more dangerous than submitting
an order whose price, quantity, or timing is slightly off.

- Treat "good enough to act safely" as the design target for live readiness, not perfect input
  completeness.
- Do not add a new blocking gate or broaden a deferral unless concrete evidence shows that acting
  without it causes a worse trading or accounting failure than withholding orders.
- Scope every live deferral that can stall order emission to the affected symbol and order class
  unless a documented account-critical surface is missing (`Required Behavior` item 3) or a
  documented gate protects shared account-level safety or accounting state (such as Bitunix's
  unresolved-create entry hold or account-wide realized-loss headroom). Waits for recoverable
  readiness or confirmation must carry both a finite bound and a defined outcome on expiry
  (degraded tier, recovery transition, or explicit fatal stop) rather than renewing indefinitely.
  Documented fail-closed holds on persistent invalid exchange state or durable write-proof
  obligations (such as a malformed resting open order on a known symbol, missing account-critical
  facts, or an unresolved create or close write lacking authoritative disposition) persist through
  observable recovery and escalation until trustworthy reconciliation resolves them.
- Prefer bounded, observable best-effort continuity (such as canonical candle projections, bounded
  internal gap tolerance, or finite confirmation deadlines) over silent stalls, while still never
  fabricating neutral values (`0.0`, `None`, empty collections) or relaxing atomic validation of
  malformed Rust output.

## Required Behavior

1. Required inputs must satisfy their consumer's canonical readiness contract (including any
   documented bounded continuity or degraded tier) before the consumer runs; do not require
   stricter raw completeness than the consumer actually needs.
2. Exchange fetch methods propagate exceptions; their callers own retry, restart, or scoped-defer
   policy.
3. Missing inputs block only the symbols and order classes that require them unless an
   account-critical surface is missing.
4. A fallback is permitted only when this contract or a task-approved feature contract defines its
   source, bounds, observability, and tests.
5. If an allowed fallback source is itself unavailable, fail closed or propagate according to the
   consumer boundary.
6. Validate a produced trading decision before downstream policy consumes it. A malformed Rust
   ideal-order batch is fatal before reconciliation; prior ideals, actual orders, and partial output
   are not fallbacks. When submitted inputs deterministically define an output field, validate the
   exact result against the full input policy. Reuse native arithmetic for exact numeric checks
   that share order sizing or rounding formulas. Python checks the result against the submitted
   input and owns fatal batch rejection.

## Forbidden Patterns

In trading-critical paths, do not:

- swallow exceptions with `pass`, `continue`, or an ignored `return_exceptions=True` result
- catch and return neutral defaults such as `0.0`, `None`, `{}`, `[]`, or `False` for required data
- use `dict.get(required_key, default)` to hide a missing required configuration or input
- pass fabricated defaults to Rust, reconciliation, a risk gate, or the executor
- reinterpret malformed or partial Rust output as current strategy intent
- treat a producer-echoed diagnostic as independent proof of a field that is deterministic from the
  submitted input; validate the echo and the decision against that input

These shapes may be valid in optional or observability-only code. Classify the consumer before
changing a match.

## Live Action Readiness

Account-critical surfaces are required before any exchange action:

1. positions
2. balance
3. open orders

The reduced Rust full-position close API does not need balance to size a close: it
accepts signed size, book, tick size and execution policy. This numerical API does
not waive live admission requirements. All writes need fresh account facts,
including balance. A dedicated HSL protection batch can submit its bound
cancellations and reduce-only panic closes against the same confirmed account
observation. Recheck that observation and current Rust permission before each
submission. If a changed fact or permission is observed, defer affected actions. An
unacknowledged or ambiguous outcome stops the batch and requires a fresh account
read, as does completion of a submitted batch. Malformed or incomplete close
batches are fatal.

When a malformed resting open order belongs to a known symbol, defer reconciliation
writes only on that symbol. This includes panic on the affected symbol because an
unidentified resting order may add exposure after the close or reserve close quantity.
Healthy symbols retain ordinary and protective admission. A malformed account container,
an order bucket without a trustworthy symbol, or a row without an explicit symbol matching
its bucket makes the account open-order surface unavailable. Report bounded counts and
symbols through `order.malformed_open_orders`
and record close deferral for each affected held side under bot management. The affected
symbol remains blocked while the defect is present. The held-close watchdog escalates
an uncovered side after ten minutes.

Ordinary creates and cancels recheck current write admission at guarded
transport boundaries after connector queueing. A denial before submission
does not record an attempt or itself request post-write confirmation.
A later denial cannot erase a prior submission attempt or its confirmation
requirement.

A confirmed uncovered held position can take the first ordinary write ahead of unrelated
cancellations and entries. Priority applies only to an existing Rust reduce-only limit close.
Same-scope cancellations, realized-loss allocation for loss-spending closes, protection and
unresolved submission reservations retain precedence. Non-loss-spending uncovered closes retain
close-first and batch-capacity priority when the realized-loss gate is enabled, and uncovered
reduce-only limit closes are not deferred by missing churn-gate market distance. Postponed
cancellations may proceed from the same current plan when every priority close was withheld before
submission or explicitly rejected. An acknowledged or uncertain submission retains the confirmation
barrier.

Before ranking cancellations, sequence ordinary multi-level `close_grid` replacements
from the confirmed position and open orders. A pending background fills refresh
alone must not disable sequencing. Keep fill-dependent admission, priority and
duplicate checks intact. Require unfilled reduce-only limits on
the correct side, profitable after fees and rounding, with no projected loss spending.
Every resting level must map uniquely to a distinct current Rust level within the
configured price tolerance. Charge tolerance substitutions against held size.
When all levels are present, retire one changed level, largest reduction first.
When exactly one is missing and fits beside all resting leaves, submit only that
level for the grid. Recompute from scratch after each confirmation. Pending close
writes reserve the slot under their existing recovery windows. Partial bindings,
withdrawals, ambiguous mappings, unproven coverage, protective reducers and mode
restrictions retain normal reconciliation. Never synthesize a replacement or
carry one forward. All submission gates still apply.

For ordinary strategy limit closes, a unique current zero-fill open order matching
the acknowledged write by identity and terms cannot delay a distinct price tick
or quantity lot under the recent-create guard. Retain the 15-second guard for
duplicates and uncertain writes. Independent proof obligations still apply.

Rank ordinary cancellations before selecting independent scopes and applying capacity.
Keep priority for close withdrawals, size reductions, partial closes, unproven
replacements and mode-required entry retirements (panic, active entry cancellation
and the authorized manual EMA exception). Next clear entries blocking an eligible uncovered
close. For a confirmed sole resting strategy limit and a single replacement of the
same role and position side, cancel conflicting entries before the close when neither
close spends loss headroom and the replacement covers at least the resting quantity.
A reprice without a conflicting entry shares priority with those entry cancellations.
Preserve market-distance order within each tier. All planned cancels, including unsent
ones, still count toward the same-scope barrier. Ordering grants no permission to keep
an order, create a replacement or reuse a previous plan. Dedicated protection retains
its own precedence.

An acknowledged limit create or a clean cancel with no fill evidence normally requires
only fresh open orders. Check cumulative execution against raw fill fields and remaining quantity.
A last fill increment may be smaller than the cumulative fill. A terminal cancellation can
retire all leaves without execution. Accept zero leaves as consistent with zero execution
only with an explicit zero filled quantity. Without a reported total, a difference between
amount and remaining requires full confirmation. Missing quantities alone prove nothing.

The following outcomes require balance, positions, open orders and fills.

- unacknowledged, raised or fill-bearing outcomes, including cancellation of a known partial
- invalid or contradictory quantity evidence
- replies that carry an ID but report a failed, filled, or contradictory state or symbol/identity
- market, panic and risk-critical creates
- creates or cancels of closes that can spend realized-loss headroom, and unstuck closes
- every write in a dedicated HSL protection batch

The protective account read and panic admission do not wait for that fill confirmation.

Each such write records a proof obligation. The first open-order snapshot taken after the write,
including the owner's three-surface read, must discharge it by exact order identity, however long
that snapshot takes:
- A cancelled order must be absent.
- A created order's row must report zero fill.
- A row without fill fields counts only for a create the connector submitted post-only.

A shape-matched order, a partial identity match with a conflicting venue or client ID, or a different write cannot discharge it. An unproven write requests full
confirmation, as do positions that changed without a fill refresh. A WebSocket order update counts as a self-echo only without fill evidence; any other
order or account update requires full confirmation. An exact echo of a create still awaiting its
reply or batch record is a self-echo; a conflicting client ID or an unacknowledged reply ends that. While only an open-order confirmation is
unmet, the live owner waits at most one second before its next protective read.

Successful reads can still show the pre-fill position and no fills. Track acknowledged entries
by symbol and exact order identity beyond the first open-order proof, including orders that were
visible before disappearing. Include identified creates that partially filled before cancellation
or expiry. On Lighter, retain positive execution evidence from the identified inactive order
even if CCXT classifies the remaining quantity as rejected. This cannot turn a failed create
into an accepted write. Starting with the first unexplained absence, defer new entries in the exchange position
scope before capacity selection and at transport. In hedge mode this is one side of the symbol.
In one-way mode it covers both directions. Leave cancellation, close and independent entry
admission intact. Cooldown settings and pending or repeated successful fill refreshes cannot
independently clear the deferral.

An exact resting zero-fill row (including the post-only exception above) or a consistent
partial row ends that absence. Keep tracking the order and retain fill evidence in case it
disappears again. A terminal zero-fill cancel resolves on subsequent absence. Accept consistent
raw and normalized cancellation states, including Bybit partial cancellation reported as
closed. Pending cancellation and contradictory quantities cannot establish a terminal fill.
A cancel reporting less than an observed execution, including an explicit zero, cannot use
the sparse-cancel exception. A zero-fill open order with inconsistent remaining quantity
cannot use the post-only exception. A confirmed full execution reflected in the position
supersedes a smaller cancel quantity.
A connector-confirmed targeted cancel with sparse fields can use the last explicit resting
quantity when no disappearance intervened. Never settle below the largest consistent cumulative
execution seen in a create reply, cancel reply, resting order or matched fill history. A stale
zero before disappearance cannot erase a known partial. Wait for a fill fetch started after
the latest cancel reply and any later sighting, including conflicting rows, even for zero fill. Discard earlier
cancellation evidence when the exact order returns after an absence, reports a full or
inconclusive execution, or contradicts an explicit terminal quantity. Retain the execution
evidence and require a new cancellation or a confirmed full fill to settle before expiry.
An omitted reply ID is acceptable if the connector confirms the target and no ID conflicts.
Preserve full confirmation for venues that require it. Without resting evidence,
a sparse cancel with no sign of a fill requires three distinct covered open-order and fill
refresh pairs without matching or ambiguous activity. When a venue confirms only removal,
require three covered pairs for both zero and partial execution. Each must agree on the exact
matched quantity with no ambiguous fills. A changed or missing partial, a conflicting fill,
or a position that disagrees with the partial restarts the count. A confirmed full fill settles
normally. Unresolved absences keep periodic fill polling on its active cadence.

For a fill, require exact order fills totaling the order quantity or the canceled partial
quantity. After a sparse cancel of a known resting order, include additional matched fills that
raced cancellation. Require post-write position and fill reads and satisfy pending confirmations.
Compare the position change with net contract fills, including closes. Use the recent trade IDs
known at the position read to exclude previously observed fills in the 60-second overlap before
submission. Absolute reconstructed fill size can have a contract multiplier or incomplete opening
history. Scan unchanged history once for newly acknowledged orders to cover early fills.

At the first open-order refresh at or after 300 seconds of unresolved absence, report degraded
expiry and release this check. A longer lag can still permit a duplicate. The in-memory evidence
survives internal bot replacement and resets on process restart. It grants no trading permission
and never substitutes an order or position for current exchange facts and Rust intent.

One confirmed ordinary Rust plan may submit a bounded serial wave of cancels or
limit creates. Admit one write per independent exchange position scope, using
symbol and position side in hedge mode and symbol in one-way mode. The configured
batch capacity still applies. Before each request enters transport, recheck current
account facts and expiry, the order's quote, write permission and HSL protection.
Requests must enter within one configured execution-delay interval. Requests
already in transport retain the connector's normal timeout.

Stop the wave at the first unacknowledged, ambiguous, rejected, fill-bearing or
contradictory response, changed required facts, denied admission or newly applicable
HSL protection. Continuing after a limit create with no explicit zero-fill proof
requires actual post-only submission. A create reply that names its submitted order
remains an acknowledged create when it stops the wave, including a reply without fill
fields or with fill evidence. A reply is ambiguous when it names no order, another
order, an order resting before the wave, or a venue ID that an open-order row
observed since then gives a different client ID. A reply reporting an error or
failure status, or a canceled or expired state without fill evidence, is also
ambiguous. The sustained create failure guard counts an ambiguous reply as
unconfirmed. Request the union of confirmation surfaces
once after the wave for the requests that entered transport. Every narrow confirmation
still requires the exact per-order fill proof described above.

An ordinary wave may run only when the plan has no panic or risk-critical create.
Writes that can spend realized-loss headroom keep their existing admission and
confirmation barriers. Confirm cancellations before further ordinary writes.
A create in a cancelled scope always needs a fresh plan. Bitunix uses its
[venue-specific cancellation and journaled close wave rules](features/exchanges/bitunix.md#recovery-of-ordinary-creations)
with their stricter acknowledgement, capacity and protection constraints.

The owner starts ordinary preparation once the required account confirmation has
cleared. In-flight preparation can wake the next normal cycle early after a
successful pass. Idle passes and repeated preparation deferrals preserve the
execution-delay cadence, and exchange retry backoff takes precedence.

An ordinary plan uses the current HSL decision for each planned symbol. Replacement of a fill or
candle receipt alone does not invalidate an unchanged decision. Sub-tolerance raw-balance jitter
(below 0.1%, capped by `live.account.balance_hysteresis_snap_fraction`) does not invalidate
independent ordinary writes (entries, cancels, and non-loss-spending or zero-loss closes) when
snapped balance, positions, open orders, low-balance threshold state, and applicable permissions
remain unchanged; any snapped-balance change invalidates as `account_facts_changed`, and a
material raw-balance change invalidates as `raw_balance_changed`. Loss-spending creates (positive
projected loss under an enabled realized-loss gate), unstuck creates (`close_unstuck_*`), and
TWEL auto-reduce creates (`close_auto_reduce_twel_*`) still
require exact raw-balance equality with the bound plan and allocation until a fresh Rust plan
confirms eligibility.
An ordinary reduce-only limit close can survive a material raw balance tick when snapped balance,
its position and orders, and applicable loss budget remain valid. After three churn deferrals or
30 seconds, retain only eligible independent closes from the deferred Rust plan. Drop entries and
cancels. Recheck account freshness, scoped position and order facts, HSL permission, and the quote
at the connector boundary. An unavailable HSL scope can admit native take-profit intent and
cancellation of entries with current inputs when manual mode is absent. Fill-dependent entries and
loss-spending closes require current fill facts at submission.

An enabled realized-loss gate reserves projected loss across symbols and sides. Native close
projection supplies the loss of each remaining resting order and unresolved create. Live binding
uses the venue-executable close: when exchange finalization changes a close price or reduce-only
quantity, projection is repeated at that submitted price and size before the exact order key is
recorded. The planned order keeps its price until that exchange finalization, which applies the
rounding once. A later order that differs in symbol, position side, order type, quantity, price, or
execution type fails closed. A standalone post-only strategy close can bypass the allocation when
the current exchange position basis and a
conservative fee and tick calculation prove the limit profitable. A loss-spending, unstuck, or TWEL auto-reduce create rechecks
its allocation (when applicable) and exact bound raw balance under the connector write lock. A conflicting replacement waits for cancellation,
account and fill confirmation, and a new plan. An already satisfied ideal and its working exchange
order use one reservation. Zero-loss non-unstuck closes that require no headroom do not record
transport reservation attempts. Exact working, terminal or fill evidence can reconcile a
reservation, and regular recovery prunes settled working and confirmed terminal attempts without
waiting for a subsequent loss-spending create. A clean cancellation carrying explicit terminal fill
proof records that terminal quantity on any matching tracked attempt, while sparse cancellations
without fill proof retain lookup recovery. Terminal evidence requires subsequent authoritative
account and fill confirmation. An ambiguous
completed submission can expire after 600 seconds and three distinct clean open-order and fill
refresh pairs. When testing absence, an unidentified fill cannot match a close if it predates
submission or proves incompatible direction or scope. Exact identity evidence still takes
precedence. At 1,800 seconds from submission, release a remaining ambiguous reservation even
when fill coverage cannot prove absence. An exact working order still consumes its reservation
and known terminal evidence retains its confirmation requirement. Expiry is reported in
`risk.realized_close_reservation_expired`, including which rule released the reservation.
Current position, fill readiness and account-wide loss accounting remain required by their
respective gates. Malformed evidence that prevents accounting for shared headroom or the
account's unstuck slot defers actions that need it and emits a bounded reason and symbol when
available. Panic follows its independent admission path.

Bitunix records the exact wire request before placement and rechecks transport admission after
persisting it. A pending attempt blocks ordinary entries account-wide and ordinary creates in its
position scope. Independent reduce-only closes can reserve their own durable slots. A proven
pre-send denial or definitive placement rejection releases a slot. Authoritative account evidence
can adopt an exact working order. Terminal evidence requires subsequent account and fill
confirmation with cumulative executed quantity accounted for. An unresolved hold may expire after
900 seconds and three distinct clean open-order and fill refresh pairs with no matching order or
fill. Count each pair after submission or startup adoption and require covered fill history.
Conflicting venue identities and positive execution evidence require factual reconciliation.
Cancellation and dedicated protection use their own readiness checks. See
[Bitunix Futures](features/exchanges/bitunix.md).

Bitunix may submit two leading ordinary post-only, reduce-only limit closes serially from one
current Rust plan. Require distinct positions on different symbols, sufficient account order
capacity, and enough position size for each new close plus authoritative resting close
remainders. The original plan must have no cancels, panic, unstuck, or risk-critical creates.
Both HSL and the portfolio realized-loss gate must be disabled. Use the existing admission and
create-only churn gates. Recheck the bound account cohort, position IDs, planning snapshot,
quote freshness, and wire fields at transport. The second member also has a deadline of at
most one configured execution-delay interval from wave start. Any invalidation, pre-send
denial, or uncertain, inexact, or rejected placement stops the wave. Request full confirmation
after the wave if any member entered transport. On restart recover each submitted member
independently and hold ordinary creates until all pending attempts are resolved.

The live execution owner backs off transport failures, including exchange backpressure and
classified transient upstream read-surface `ExchangeError` glitches (with explicit `Retry-After`
or transient server/availability evidence, strictly isolated to read boundaries and never write
paths or malformed-payload errors),
with an interruptible bounded schedule and logs persistent outages. Sustained consecutive
transient `ExchangeError` read failures on account refresh, startup protection, or ordinary
preparation emit a structured `risk.input.status` (`transient_exchange_error_retry_exhausted`)
escalation event and escalate to the outer restart policy after bounded retries, while
authentication/permission (`AuthenticationError`, `PermissionDenied`, `AccountSuspended`,
`AccountNotEnabled`), request/contract (`BadRequest`, `ValueError`, `RuntimeError`), write-path,
and malformed-output failures continue to fail fast. A valid request-local
HTTP `Retry-After` on a current I/O transport failure can extend that wait. The owner
uses a monotonic deadline and does not retry the failed cycle before it expires. Ordinary
readiness deferrals keep their existing cadence. An outage does not authorize action on an
expired cohort.
During startup preparation the same deadline gates current-account refreshes for protection.
The independent preparation task can complete while that deadline is pending.
Ordinary preparation may omit a flat symbol without resting orders when its quote is unavailable.
The minimum-cost eligibility refresh clears the missing symbol's previous value and uses the
available prices for the rest. Missing quotes for held symbols or resting orders defer the
ordinary plan. Portfolio HSL still requires current quotes for its scope. Protection refreshes its own inputs on schedule.
Exchange backpressure, explicit request-local retry delays and nonce/time-sync errors retain their
owner-level recovery policies.

A missing, invalid or stale pre-create quote defers creations for its symbol.
Recheck the current quote for a standalone ordinary create at guarded transport after
queueing, even when HSL needs no mark. A valid pre-create refresh can supply this
quote without changing the captured planning snapshot. On expiry, leave the order
for normal replanning. This check does not apply to cancels, panic or risk-critical
orders.

Account preconditions still apply across the batch. Candles and EMAs are required only for
order classes whose strategy or risk decision consumes them. Stale flat-symbol candles must not
block protective management of held symbols.

Ordinary staged planning requires account surfaces to meet their pending confirmation epochs.
The market snapshot must have a positive observation time and an epoch of at least one. Each
required quote must be present, valid, and within the live quote safety TTL at capture and at
subsequent snapshot checks. Advancing the account refresh epoch does not by itself expire quotes.
A captured planning snapshot that fails its readiness checks becomes unavailable input.
The live owner defers before submitting that order
calculation to Rust or executing its exchange actions, then retries through normal scheduling.
Preserve the rejected immutable cohort's readiness details even if a mutable provider has since
refreshed. Direct protective planning scopes this known input failure to unavailable protective
inputs. Never renew the captured facts or extend their freshness limits; unrelated structural
failures and malformed native output continue to propagate to their existing failure boundary.

Repeated prepared quote or strategy expiry in the HSL-enabled handoff triggers
[bounded recovery](features/equity_hard_stop_loss.md). Count missed quote-retry
minutes too. During an active episode, count a previously observed account
snapshot expiring during preparation or consumption, even if a newer refresh
finishes before the owner collects the task. Missing or future timestamps
and pending confirmations, including fills, do not qualify as account expiry.
Count the initial expiry and its same-pass recovery at most once. Keep this count independent
of the churn exception for scoped closes. Ordinary acceptance, interrupted account
reads, acquisition outages and account confirmation waits end the expiry episode.
Warn on the third unresolved expiry. At or beyond five minutes from the first expiry
(minimum three expiries), emit an error on the next failed handoff. Repeat at most
once per five minutes of continued expiry. Keep running protection and ordinary
recovery without consuming the restart budget. Never trade on an expired cohort.

A failed urgent candle refresh is therefore an availability observation, not an account-wide
planning barrier. Live Python may explicitly mark a symbol's known missing EMA inputs or one
position side's trailing extrema as unavailable. Rust remains strict by default, including
backtests, and may scope only that explicit live absence to forager selection, one-way arbitration,
strategy, or unstuck consumers that need it. A position side that becomes held after its EMA bundle
was requested is such known missing input for that plan; the next preparation requests its
held-side spans. A live `MissingEmaError` from Rust is unavailable input on its first occurrence:
the owner discards that ordinary plan as `prepared_strategy_inputs_unavailable` and re-prepares it
through normal scheduling; a repeat on the immediately following fresh preparation escalates through
the runtime failure policy rather than deferring unrelated ordinary orders indefinitely. A structurally required trailing bundle paired with
`trailing_available=false` is inert transport data and must be rejected before any consuming
strategy branch can read it.
CPU backtests may explicitly mark only known, incomplete RMS Forager replay windows
as described in `features/strategy_runtime.md`; this does not relax other backtest inputs.
Missing ordinary strategy input produces no ideal orders for the entry or close branch that
consumes it, so normal Rust-authoritative reconciliation removes any now-stale resting orders from
that branch. A held side's unavailable close branch is the exception: Rust first tries a degraded
threshold-only close, otherwise reports `close_unavailable`, suppresses that side's entries, and
reconciliation preserves its valid resting reduce-only closes (see `features/strategy_runtime.md`).
The other strategy branch, independent Rust risk reducers, and panic actions continue
when their own inputs are complete. Malformed or non-finite producer output is never covered by
this degradation and remains fatal. Here, producer output means the Rust ideal-order/result
envelope. A documented live input-reader availability sentinel must be classified before its
strategy consumer and retains only its explicitly bounded recovery and scoped-defer policies.

For candle-dependent actions, gate on canonical strategy-input readiness rather than raw REST
candle arrival. A proven no-trade gap may use explicitly synthesized zero-volume continuity when
the previous close is known, overlap repair is scheduled, and the gap is within policy. Unknown
stale tails must not be persisted or treated as verified zero-volume or zero-range history. Within
the configured active-tail bound, an explicitly supported provisional in-memory projection may use
flat zero-volume rows for active strategy inputs while authoritative overlap repair continues.
Deferrals that block T0/T1 protection or closes require a finite deadline and an explicit
degraded tier, or a fatal failure. A structurally invalid open order in a known symbol follows
the scoped deferral and watchdog contract above. Trailing anchor confirmation waits at most
15 seconds for a post-snapshot fill refresh and matching position size. At expiry use the
latest available fill, exchange position or first-observation timestamp and report degradation.
This anchor stays provisional until [fill confirmation](features/fill_events_manager.md)
can restore the actual reset, even if it predates the fallback. Confirmed anchors never rewind.
The fill's reconstructed entry price is diagnostic only. Compute trailing extrema over available
finalized post-anchor rows and the live last price. The price alone seeds a fresh window.
Report incomplete coverage and continue candle repair. Without either input the side is unavailable.
Forager ranking quote-volume and log-range inputs (for both remote-enabled and cache-only
candidates) tolerate later-bounded unverified internal gaps when every individual gap is within
`live.candles.max_active_candle_tail_gap_minutes` and total unverified internal missing minutes stay
within 5% of the required span window (minimum 1 minute when span >= 3). Rather than injecting
synthetic zeros, `volume`, `qv`, `log_range`, and `forager_log_range` EMAs skip unverified internal
gap rows (verified `no_trades` gaps retain authoritative zero values). This is an explicitly
approximate ranking-continuity policy, not proof that the missing rows were fetched. The rows remain
unresolved and retryable, are never persisted, and are replaced by delayed authoritative candles.
Existing known-gap and refresh diagnostics expose the underlying repair state. A compact
per-symbol/metric transition diagnostic additionally marks when ranking-input calculation consumes
bounded continuity and later resumes from authoritative candles; it does not retain per-span
contexts or consecutive-use counters.

For a held symbol only, the hourly log-range EMA may preview the newest missing native
hour from all 60 observed minutes during the first two minutes after rollover. The preview
does not advance native state. See [candle coverage](features/candlestick_manager.md).

Live RMS directionality uses the same per-gap and missing-minute limits over each full RMS
replay window. A bounded internal gap repeats the previous close on the minute grid. Unverified
trailing gaps and synthetic-only windows supply no RMS basis: every selected window must end on an
authoritative 1m minute within its scope's age (checked against the final cutoff for Forager
scope; `current` scope allows a bounded 20-second minute-rollover grace window after `:00` and
single-boundary read straddles where the immediately preceding closed minute `end - 60s` remains
acceptable while the newly closed 1m candle is in flight, failing closed once grace expires or the
cache is older than one minute past rollover). When no complete exact window exists, live RMS is best-effort rather than unavailable.
Missing history before that newest minute, including leading history and internal gaps beyond the
bounded-gap limits, is supplemented in memory from complete 15m and then 1h candles; exact 1m
rows always win and synthetic rows are never persisted. If the supplemented series is still short,
its newest contiguous run ending on an authoritative 1m minute (at least two closes, starting after
any over-budget bridged minute) is replayed with front-padding and closed-form short-window bias
correction `1 / sqrt(1 - (1 - alpha)^k)` clamped to `[-1, 1]` so short histories do not gain an
attenuation advantage in Forager ranking. Healthy complete 1m windows read no coarse tier and remain
bit-identical to Rust. Backtests are unchanged. Best-effort and provisional scores leave background
1m repair and coarse supplementation eligible, canonical 1m and coarse updates invalidate affected
degraded scores (and concurrent 1m repairs prevent publishing stale pre-await snapshots), and the
event stream reports each degraded window's source breakdown and lookback (debouncing brief
`degraded -> unavailable` transitions for 30 seconds before clearing or warning on unavailability, and
bridged-only kind flaps—including sole-`bridged` blips and `bridged` additions/clearances on degraded
windows—for 90 seconds while preserving immediate reporting for non-bridged kind transitions and full
recoveries from reported degradation).

Protective panic and reduce-only actions may proceed when their own account-critical and
symbol-scoped requirements are fresh, even if unrelated strategy surfaces are unavailable.
For ordinary creates, pending per-symbol leverage or margin setup defers exposure-increasing
orders. An explicitly reduce-only create can proceed through its normal admission checks.
Connectors with an explicit close prerequisite retain their documented scope, including
[Bitunix symbol configuration](features/exchanges/bitunix.md).

Current HSL fact availability and best-effort historical reconstruction follow
`features/equity_hard_stop_loss.md`. Fresh current balance, positions and required marks
remain mandatory. Historical ambiguity is reconciled by the shared Rust evaluator with
observable approximations; it does not start a separate grace/fallback controller or
retain a panic commitment. Current nonpositive equity is a loss signal, not missing data.
Ordinary strategy and unrelated risk consumers retain their own required inputs.
Malformed configuration and producer output remain fatal at their owning boundary.

## Forager And Eligibility Inputs

Flat-symbol forager candidates may remain rankable within
`live.candles.max_forager_candle_staleness_minutes`. Close EMA readiness may use bounded flat-close
projection. Quote-volume and log-range ranking inputs (both remote-enabled and cache-only) skip
later-bounded unverified internal gaps within `live.candles.max_active_candle_tail_gap_minutes` and
the 5% total missing-minute window cap rather than injecting synthetic zeros.
Cache-only ranking inputs carry forward their latest known EMA with age/source metadata;
they do not receive invented zero tails.
When the forager setting is unset, its budget-derived acceptable age must not be shorter than
`live.candles.max_active_candle_tail_gap_minutes`; the refresh budget must not silently reduce the active
tail grace period. An explicit positive forager cap is an operator override.

Candidates with no prior feature basis, non-finite carried values, or excessive feature age are
unavailable for new entries. At live startup, defer ranking until the sweep has attempted
each candidate's due refreshes, including any due history repair. After that, an
explicitly unavailable required ranking feature excludes only its candidate at that cutoff.
A candidate returns to selection as soon as its required features are available. Rust can select
without scoring when all eligible candidates fit the free slots. Unused ranking-feature absence
cannot become a symbol-wide restriction or current ranking warning. Missing cooldown inputs
remain scoped to the entry branch that requires them.

Approved and ignored coin state is an entry-eligibility input. Stale or unreadable eligibility
blocks affected initial entries but not protective management. With
`live.modes.disapproved_position=graceful_stop`, removal of a held coin is handled as graceful stop.

## Sustained Create Failure

Count individual create outcomes after actual transport admission, independent of the hourly
failed-batch restart counter and event delivery. An acknowledged create or an authoritative
open order/fill matching the exact submitted symbol and client ID clears the failure streak.
Internal replacements of the bot preserve the streak for the current process. Cancellation
and read outcomes do not advance or clear it. Skipped and never-submitted orders are excluded.
Bybit entry code 110007 and Bitget UTA entry code 25203 use scoped margin backoff.
These definitive entry rejections neither advance nor clear the streak and do not consume
the hourly restart budget.

A failed create at least 60 minutes after the first failure is fatal if five or more creates
have failed in the streak. An inconclusive transport result or missing acknowledgement can
contribute after allowing up to 60 seconds for positive confirmation on the regular account
and fill refreshes. Preserve the difference between a rejection and an unconfirmed outcome.
Once the threshold is reached, further ambiguous attempts cannot extend that deadline.
An exact Hyperliquid rejection of the configured API wallet on create or cancel is immediately
fatal. Both fatal paths emit actionable execution health diagnostics and exit unsuccessfully
after local process cleanup, bypassing internal restart.

## Fill And PnL Inputs

Structural fill history and realized-PnL quality are separate readiness facts. Fill-dependent
planning may use the configured lookback only when the cache proves `history_scope=all` or a
`covered_start_ms` at or before the configured lookback start. Unknown coverage triggers observable
refresh or deferral, never a neutral history.

Ordinary planning requires current balance, positions, and open orders. An unconfirmed fill
surface or unproven cooldown horizon pauses new entries on the affected symbol and position side
in take-profit-only mode. Resting entries admitted with proven cooldown history are not cancelled.
Pending, degraded, or uncovered realized PnL disables auto-unstuck and sets an enabled
realized-loss gate's loss budget to zero. Rust continues to evaluate non-loss-making closes. While a positive configured loss-gate cap is temporarily degraded to zero by unavailable realized
PnL, Rust marks at most one preferred protective reducer per position side as
`loss_gate_exhausted` (superseding competing reducers with the same precedence used when headroom
is available), and reconciliation preserves already-resting reduce-only limit closes that match
Rust's `loss_gate_exhausted` candidates one-to-one in cohort within
`order_match_tolerance_fraction` (excluding panic, manual, flat, and unstuck scopes).
After these matches, an unmatched grid, trailing or EMA Anchor proposal can retain one smaller
resting close of the same cohort at its exact executable price. This covers a prior loss-budget
trim without increasing quantity, admitting new orders or relaxing protective reducer matching. While
realized PnL is transiently unavailable and auto-unstuck is configured, Rust marks eligible held
non-panic, non-manual unstuck sides as `planning_disabled`, and reconciliation preserves at most one
already-admitted bot-owned resting reduce-only limit `close_unstuck_*` order across the account on
such a side when no panic, WEL, or TWEL reducer (admitted, kept, or blocked as
`loss_gate_exhausted`) supersedes it. `close_unavailable`, degraded-cap, and degraded-unstuck
preservation share one per-side remaining held-size budget that charges kept actual closes, planned
creates, and post-reconciliation `order_match_tolerance_fraction` substitutions so combined resting
and created closes never exceed `abs(pos_size)`. `close_unavailable` preserves resting strategy
closes only; protective reducers (WEL, TWEL, unstuck, and panic) remain under current Rust
single-reducer authority across all preservation passes. Resting closes whose price or quantity
drifted outside tolerance (except the smaller slice above) or that exceed the remaining held-size
budget or single-slot unstuck constraint are cancelled normally. A contradictory cache or invalid
native result remains a contract failure.

Unavailable HSL permission selects take-profit-only planning with active entry cancellation.
Explicit manual mode remains operator-owned. HSL uses its best-effort historical reconstruction
contract when fill history is damaged.

Corrupt or unavailable fills use bounded repair/retry and explicit degraded decisions. Valid
manual or external exchange fills without Passivbot client IDs are exchange truth unless they
violate an explicit ownership or safety policy.

## Allowed Fallback Matrix

| Input/path | Default | Allowed fallback | Required evidence |
|---|---|---|---|
| Optional [working-limit evidence](features/strategy_runtime.md#working-limit-remainders) | No continuation without proof | Use ordinary factual planning on missing history, ambiguous attribution or an unverified basis. New working progress may lead both positions and fills. Bound the affected ordinary write hold to 15 seconds, preserve dedicated protection, and do not renew it for unchanged leaves. A stale bound order invalidates that decision. Malformed Rust bindings are fatal. | `order.partial_fill`, restart, ambiguity, settling and stale-order tests |
| Rust ideal-order batch | Fatal before reconciliation | None | Producer-boundary regression test |
| Exchange fetch methods | Propagate | None in fetch method | Caller policy tests |
| Live market quote snapshots | Fail closed (`MarketSnapshotUnavailable`) | Bounded sequential per-symbol ticker fallback on transient primary bulk or symbol-batch failure only when the venue supplies valid native quotes (generic CCXT requires native market ID match and positive finite `bid`, `ask`, and `last` with `bid <= ask`; Binance `bookTicker` uses the venue's native `bid`/`ask` midpoint as `last`, matching its primary bulk policy; venues whose single-ticker responses lack real book quotes, such as WEEX and Lighter, opt out); capped at 20 symbols per failed primary wave and serialized (`asyncio.Lock`) with immediate propagation of exchange-directed backoffs (`RateLimitExceeded`, `DDoSProtection`, `OnMaintenance`, `InvalidNonce`, or positive `Retry-After`) to the bot owner, requiring valid age-eligible local receipts, and recovering per affected symbol when primary fetches return usable quotes | `market.snapshot_fallback` events (`used` / `blocked` / `recovered` with consecutive count, console-throttled on unchanged repeats), `docs/ai/generated/live_event_registry.md`, and regression tests |
| Required EMA | Unavailable/raise | Previous EMA for the same symbol/span only when explicitly implemented | `[ema]` warning, source/age/count, regression tests |
| Risk-gating input | Fail closed for orders that require the input | Unproven cooldown history restricts affected entries. Unavailable realized PnL disables auto-unstuck and sets an enabled realized-loss gate's loss budget to zero. Non-loss-making closes remain eligible, matching resting reduce-only limit closes within tolerance or smaller exact-price strategy slices are preserved while a positive loss-gate cap is transiently degraded to zero, and at most one already-admitted bot-owned resting reduce-only limit `close_unstuck_*` order is preserved account-wide on an eligible side while configured auto-unstuck is transiently deferred by unavailable realized PnL. | `risk.input.status`, `order.resting_close_preserved` events and regression tests |
| Live fill fee normalization | Best-effort contract | Quote fee → fresh conversion → exchange rate → `live.fills.fallback_fee_fraction` | Per-fill metadata, warning summary, policy tests |
| Legacy fill-event cache | Repair or rebuild | Safe metadata repair or known exchange repair; otherwise quarantine and exchange rebuild | Backup path, startup migration tests |
| Other required trading input | Unavailable/raise | Only a documented, approved fallback | Visibility, bounds, regression tests |

Fallback visibility includes the relevant symbol/input, reason, source, age when applicable, and
consecutive-use count.

## Tests For Any New Fallback

1. The fallback activates only when the primary source is unavailable.
2. Use is visible with bounded context.
3. The consumer fails closed or propagates when the fallback source is unavailable.
4. Unsafe substitutions are rejected.
5. Recovery to the primary source does not leave decision-changing hidden state.
