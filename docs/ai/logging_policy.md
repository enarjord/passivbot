# Logging And Observability Policy

This document owns stable logging, redaction, and sink behavior. Event values are generated in
`generated/live_event_registry.md`; event-family payload contracts live in
`features/live_events.md`. Migration progress belongs under `docs/plans/`.

## Event Stream First

The centralized event stream is the source of truth for runtime telemetry. The console and
human-readable text logs show a selected projection of that stream.

Record every new or changed diagnostic fact as bounded, queryable event data before exposing it
to a sink. Reuse the event that owns the observation when one exists. Make display-only changes
in the sink using the event's fields and visibility signals. Direct logging from a producer must
never be the only source for a diagnostic fact, even in code that still uses legacy logging.
Console suppression must not suppress the event.

Pure presentation such as a decorative startup banner may be console-only. Startup phases,
configuration failures, decisions, observed state, and retry context are telemetry. A documented
fallback may display the same facts when the structured console or event pipeline is unavailable.
It must not add information missing from the event or run alongside a healthy console projection.

Telemetry changes require a regression check that asserts the diagnostic fields in the event
stream independently of console output. When the console changes, also check the sink's
projection. Reject a change if any new diagnostic fact can only be found in console or text logs.

## Audiences And Levels

| Level | Audience | Content |
|---|---|---|
| INFO | Operators | Durable state changes and actionable operational summaries |
| DEBUG | Developers | Bounded decision context and diagnostics |
| TRACE | Deep debugging | High-volume detail that is still subject to secret policy |

INFO includes order actions, fills, material position/balance/mode changes, startup readiness,
degraded health, and unexpected failures. Keep unchanged polling, cache maintenance chatter, and
full API payloads out of INFO.

Ordinary planning starvation and expiration of unresolved write reservations project at
WARNING. Persistent [ordinary expiry](error_contract.md#live-action-readiness)
projects at ERROR at most once per five minutes. Held-position close liveness projects at
ERROR once the stall exceeds ten minutes, with repeat alarms spaced by ten minutes and
scope state cleared on recovery.

Use stable text tags such as `[order]`, `[fill]`, `[pos]`, `[balance]`, `[health]`, `[candle]`,
`[ws]`, `[risk]`, and `[ema]`. Structured producers use code-owned `EventTypes`, `EventTags`, and
`ReasonCodes` rather than repeated string literals.

## Redaction And Boundedness

No sink may retain credentials, signatures, private keys, authorization headers, arbitrary URLs,
raw exchange/account payloads, or unbounded row collections. Treat exception messages and
tracebacks as potentially containing request or account data.

Runtime console, text logs, and structured/monitor artifacts are private operator surfaces. They
may retain account state and detailed operational diagnostics needed to investigate a normal bot
run; console selection is about human readability and volume, not public-release privacy. Public
issues, pull requests, commits, and other repository publications are a separate boundary and must
never receive private runtime artifacts. The credential prohibition applies to every boundary:
authentication material must not be copied from its configured credential store into any sink.

- Connector-local and structured execution events retain stable classifications, bounded context,
  and exception type. For known exchange response fields, retain an actionable rejection
  reason in the event and project it to the console. Redact values that grant access or
  authorize or replay actions, including authentication headers, session values, keys, signatures,
  and signed payload fragments. Credential-related words alone do not make a reason sensitive.
  Preserve stock rejection wording that cannot include echoed values. Public wallet addresses
  in the canonical 40-hex-digit format can appear as diagnostic identifiers. Mask opaque values
  whose safety cannot be established. Never retain raw responses, exception text, or tracebacks.
- Unexpected failures that abort startup or a running bot emit a bounded traceback at ERROR in
  the console and text log. Reuse the diagnostic frame formatter: retain exception classes,
  cause/context chains, file names, functions, and line numbers, without locals, source lines,
  or raw exception text. A missing market key may be shown only when its syntax is bounded and
  it independently exists in the bot's market, override, position, or open-order map; arbitrary
  exception arguments are not safe merely because the exception is a built-in Python type.
  This boundary includes configuration preparation, initial public metadata loading, and bot
  construction before the restart loop. Failures there retain a nonzero terminal exit, with a
  process incident ID and phase, rather than leaking a second interpreter traceback. CLI help,
  argument-parser exits, and requested interruption retain their normal behavior.
- Unexpected runtime incidents must retain a correlated, bounded frame chain in a private durable
  diagnostic event at normal logging levels. Frame diagnostics exclude exception text, locals, and
  source lines unless a producer has an explicitly reviewed sanitizer for those values; a rare
  incident must not require reproducing the failure after restarting with DEBUG.
- Structured event debug profiles add bounded shapes, counts, keys, correlation IDs, and samples;
  they do not enable raw-payload persistence.
- Exchange-config response formatting permits only canonical status, finite numeric leverage,
  bounded response code, and response type/presence.

## Sink Isolation

Observability-only failures must not change trading behavior. Structured, monitor, console,
dashboard, and relay failures remain isolated from the trading path unless the sink is itself an
explicitly required durability contract.

The disk monitor root is authoritative for monitor data. Relays and dashboards are read-only views.
Malformed monitor lines may be skipped with a warning because relay failure must not affect the bot.

## Console Projection

The console is local and operator-facing. It prioritizes information that explains whether the bot
is trading, waiting, degraded, or protecting an existing position:

- fills, position/balance changes, and risk-mode transitions
- create/cancel outcomes and bounded anomalies
- entry/risk gates that explain omitted actions
- health summaries and startup readiness milestones
- held-position trailing, unstuck, and HSL state
- throttled forager-selection summaries

Routine flat-universe diagnostics, high-frequency progress, and debug payload shapes stay in
structured or debug sinks. Account magnitudes can appear on the local console; do not forward
stdout to shared aggregation without a deliberate redaction policy.

Legacy console fallbacks follow [Event Stream First](#event-stream-first).

### Admission Rules

Default INFO console admission is based on operator value, not merely on the producer's level.

- Emit exchange writes and outcomes, fills, position changes, safety actions, and new fatal
  failures immediately.
- Emit gates, fallbacks, connectivity, readiness, mode, and risk state on transition: entered,
  materially changed, recovered, or cleared. Unchanged repeats stay in structured/debug sinks.
- Emit one initial account snapshot. Thereafter, emit balance only for a material wallet/account
  change or an attributable settlement such as realized PnL, funding, fee, deposit, or withdrawal.
  Mark-to-market equity jitter and unchanged snapshot anchors are not console changes.
- Emit startup work as phase milestones. While a phase blocks readiness, bounded progress may appear
  at most once every 30 seconds. Per-symbol warmup, candle-index rebuild, cache maintenance, and
  successful refresh detail are DEBUG after readiness; post-ready maintenance must not use `[boot]`.
- Emit forager selection when the selected set or its availability materially changes. Persistent
  churn receives at most one aggregate every five minutes; candidate and feature detail stays off
  the console.
- Emit one periodic healthy summary per bot at most every 15 minutes. Degradation and recovery are
  immediate and do not wait for that cadence.
- Emit held-position trailing, unstuck, HSL, WEL, and TWEL state on transition or material threshold
  movement, not on every planning cycle. Unstuck additionally prints an initial observation and a
  20-minute unchanged reminder; candidate/numeric churn is coalesced over five minutes. Its detailed
  materiality and plan-age rules are in `features/live_events.md`.

The structured event remains durable even when its console projection is suppressed. Suppression
must not alter event production, trading decisions, counters, or monitor history.
Each family that uses numeric materiality or hysteresis must define that boundary explicitly and
test values on both sides; the console sink must not invent a generic threshold after emission.

HSL console state includes every scope's identity, action/tier, availability and unavailable
reason, plus whether estimates are in use. Estimation-reason churn and ordinary numeric/timestamp
movement remain structured detail. Current-observation freshness, account availability and severity changes print
immediately. Pure expiry can stay off the console when a fresh replacement represents the same
scope state. Account-generation changes and concurrent input or scope warnings keep their warning
severity, including in the console fallback. Both observations remain durable. Equivalent degraded
observations get an event-driven repeat summary at most every five minutes. No reminder is generated
without a new observation. Presentation state is bounded,
resets on restart, and advances its delivery checkpoint only when the sink write returns without raising
(errors handled internally by standard Python `logging` handlers via `Handler.handleError()` follow
normal stdlib logging semantics without per-handler replay tracking; structured and monitor sinks
remain durable).

### Incident Projection

Recoverable incidents use a bounded signature. Unexpected failures that abort a run additionally
show diagnostic frames:

1. Emit the first occurrence immediately with component, operation, exception class, status/code
   when safe, affected scope, action, and correlation id. Failed exchange writes may also include
   a bounded sanitized reason extracted from the exchange's structured error payload.
2. Aggregate equivalent repeats and emit a compact count at most every five minutes. Emit recovery
   once when the condition clears.
3. Keep bounded frame chains in the durable diagnostic path at normal logging levels. For an
   unexpected run-aborting failure, also print the frame chain on the console, with the original
   failing phase, stop/restart action, and the startup incident ID when available. Preserve phase
   context before teardown changes observer state. Identical restart failures share suppression
   across bot instances: print the first trace, then a repeat count at most every five minutes.
   A changed failure prints immediately. Startup readiness alone does not clear suppression;
   report recovery once an admitted ordinary plan returns from execution (including a no-op plan).
   Distinguish runtime failures from startup failures and retain the last bounded failure type,
   phase, and failure span when the restart budget is exhausted.
   Expected restart control flow does not need a traceback. Do not change retry or stop policy
   merely to improve diagnostics.

Distinct safety transitions and distinct failed exchange writes are never coalesced merely to meet
a volume target.

### Shape And Volume Budget

A normal console record should fit in 240 visible characters and no more than two terminal rows at
160 columns. Summaries use counts, maxima, and at most three samples plus `+N more`; tables, banners,
tracebacks, and unbounded symbol lists are not normal steady-state records.

After readiness, a healthy bot should target:

- at most 60 INFO records and 90 displayed rows per hour
- at most 10 INFO records in any minute, excluding direct exchange actions/outcomes, fills,
  position changes, and safety transitions
- no non-action family above 20% of steady-state INFO without an explicit operator-value rationale

These are review and VPS-smoke acceptance budgets, not hard runtime drop limits. Measure both
timestamped logical records and terminal rows after wrapping. If the budget is exceeded, change the
producer's transition, aggregation, routing, or formatting policy; do not add a global sampler that
can hide unrelated events. Startup is assessed separately because readiness milestones are bursty.

## Optimizer Console

Every accepted Pareto member prints immediately, including tradeoffs that improve none of the
objective extremes. Include exact evaluation count, front size, feasible members, additions/removals,
constraint range, and the full range of every configured objective in ascending `[min,max]` order. Split
metrics into bounded, individually timestamped records with evaluation count and goal; never hide
configured objectives behind a `+N metrics` abbreviation. `*` marks only the goal-directed best
endpoint (minimum for min goals, maximum for max goals) when it improves relative to the preceding
update in that scope, including its initial baseline. Widening the worse endpoint does not earn a
marker. These are independent metric extrema, which may come from different configs; they do not
describe the distribution inside the range. Derive both endpoints from the same scope: prefer the
feasible front and explicitly label an infeasible front until feasibility is found. Historical
reconstruction emits no updates and primes the restored best-value baseline; resumed updates use
the restored evaluation count. Per-candidate objectives and duplicate rejection detail are DEBUG.
Explicit flushes emit no additional updates.
Seed clamps print one warning per collected context with counts and at most three key samples;
original values, bounds, adjusted values and source details are DEBUG.

GPU optimizer summaries identify the current cohort phase, generation, complete candidate
count, screened count, pending requests and elapsed time. Phase changes are immediate;
unchanged summaries are at most once per minute. `completed/s` and `screened/s` divide the
additional complete suite or screening candidates since the first summary by elapsed run
time; restored checkpoint counts are excluded. These observed rates include waiting and
other orchestration time. These are completed attempts, including prefilter/cache/alias work,
and are not unique vectors or physical GPU rows. Completed candidates and Pareto members
remain independently durable; log cadence never controls persistence.

One compact cohort summary at each evaluation-stage exit distinguishes completed attempts and
fresh collector-validated GPU request rows per stage wall second, with phase and complete/failed/
interrupted status. Screening attempts remain explicitly partial. DEBUG detail supplies bounded
transport counts, disjoint main-thread wall/CPU spans, serial search boundaries, overlapping owner
timing, and fixed-size completed tuner context. It retains no candidate history and adds no device
queries or synchronization. Stage wall excludes startup and ask/tell; owner replay time includes
host reduction/validation and overlaps CPU wall, so neither is a kernel-only or whole-command rate.
Disabled diagnostics and optional snapshot/console failures do not change authoritative outcomes.

Temporal replay start/update/completion records carry a replay ID, historical-bar progress,
actual command count and a scoped `eta_batch`. Bar counts are batch-wide time steps, not
candidate evaluations. `est_backtests/s` is the current scenario batch width times
the bar rate since the preceding delivered INFO update divided by the total history bars.
`avg_backtests/s` uses the average rate since replay start. ETA uses the recent rate so an
early fast prefix does not conceal a later slowdown. Both estimates exclude compilation,
host metric reduction and other scenarios; it never counts completed optimizer candidates. Replay INFO updates are at most once per minute; intermediate
updates are DEBUG. Scenario/group context appears when supplied by a direct replay caller.
The async service's worker progress must not pretend to know CPU search policy or generation.
Auto-tune logs distinguish trial, accepted and retained widths with completed-work evidence
and reasons. Command-duration targets are observational, not preemption guarantees.
Presentation state is transient and never affects selection, persistence, checkpoints,
interruption or worker failure policy.

## Fallback Visibility

Trading-critical fallbacks follow `error_contract.md` and include the relevant input/symbol,
reason, source, age when applicable, and consecutive-use count. Unknown debug-profile names fail
visibly rather than being ignored.

## Review Questions

1. Does every new diagnostic fact originate in the event stream and reach the console only
   through its projection or documented fallback?
2. Can operators tail INFO for long periods without noise overload?
3. Can they distinguish waiting, degraded operation, and failure?
4. Can developers correlate a decision without exposing secrets or unbounded payloads?
5. Does sink failure remain isolated from trading behavior?
6. Is each INFO record a new operator fact, transition, action, or bounded summary?
7. Do steady-state logical-record and displayed-row measurements satisfy the console budget?

Numbered failures that advance the finite risk-input recovery budget each emit one warning (the
final attempt emits an error), even within five minutes. Readiness polls during backoff do not
advance this budget or repeat the warning. First and final failures include bounded frame-only
tracebacks. See `features/equity_hard_stop_loss.md` for the episode and terminal-stop contract.

## Console Health And Refresh Boundaries

Fill refreshes lasting at least 30 seconds and close submissions deferred by realized-close admission each warn at most once per 15 minutes. Unchanged `risk.realized_loss_gate_status` summaries repeat at most once every 30 minutes (emitting immediately on initial block or material policy change and resetting when cleared), and degraded realized-loss-gate resting-close preservations (`order.resting_close_preserved` with `reason_code=realized_loss_gate_blocked`) emit at INFO to structured and monitor sinks while console and text projection throttle unchanged full-set preservation signatures for 30 minutes. Order-wave summaries include bounded filter counts and symbol samples.

The periodic heartbeat reports current open orders, last-loop duration, account observation age,
and held close coverage (resting, waiting on a proven native trailing diagnostic, blocked by
trailing-input unavailability or the realized-loss gate, or unknown). Realized-loss policy blocks
do not increment trailing-input wait counters. A zero order count never implies either waiting or failure. Account age is unknown while
required observations or confirmations are missing. Summary scheduling lateness of at least one second is labelled
`summary_late`; reconnect/rate-limit counts are process totals. `execution_errors_1h`
counts only failures charged to the execution restart budget; `async_errors_total` separately
counts asyncio background failures without changing that budget. Asyncio diagnostics use the
same bounded frame projection as process failures, never the default raw context formatter.
`cycle_completed_age` is time since the last completed cycle, not cycle execution duration.
Balance and cumulative trading activity remain in the durable health event and dedicated action/position records. Long health
summaries split into bounded, individually timestamped records. Diagnostic projection failure must
leave the base heartbeat visible with readiness unavailable.

Ordinary-plan observations remain separate from fast protective HSL status and point market/input
tradability. Periodic health labels the last validated ordinary plan's freshness/age and held
restriction count, with one bounded effective-mode/cause example. Strategy close-wait conditions
do not imply ordinary order permission. Pending confirmation epochs describe current waits;
historical cancel-first outcomes retain their own age and cannot be displayed as active gates.

The heartbeat also reports `ordinary_accepted_age`. The ordinary-planning wait spans completed
outer cycles, including gaps of five minutes or more. A pending preparation at least five
minutes old establishes a stall even without an observed defer. The first stalled
`cycle.completed` event supplies the console warning and includes the last observed deferral
when available. Acceptance clears the episode, with one recovery line after a reported stall.

An [explicit ordinary discard](features/live_events/lifecycle_and_health.md#planning-snapshot-readiness)
always submits its bounded structured deferral. Recurring staged readiness diagnostics keep the
15-second same-key throttle. Ordinary delay notices, reminders, and console throttles retain
their existing cadence.

A prior GREEN/inactive HSL observation may expire immediately before an unchanged fresh observation
replaces it. The producer marks only this proven replacement case; the superseded sample remains durable
with its original freshness fields at DEBUG and non-degraded (`succeeded`) status. Its console projection uses DEBUG for replaced samples and retains a bounded count and maximum sample age until the next visible transition. This age is not an outage duration. Unreplaced stale
observations, RED, raw-RED-pending scopes, unavailable scopes, account-generation changes, unavailable account inputs, candle source failures, and changed semantic state retain WARNING/degraded severity and remain immediate. Estimation
provenance is labelled separately from freshness reasons. No trading authority uses these fields.

Mode changes into and out of protective or unavailable-input states remain immediate;
identical transitions across symbols may share a bounded count/sample record. A reminder
throttle must not suppress recovery behind an earlier transition on the same symbol.

Trailing-input warnings get an immediate recovery/clear notice without waiting for the periodic
trailing diagnostic. Recovery means the input blocker cleared, not that a close order must exist.
Order `submit` messages describe connector submission attempts, not exchange acknowledgement;
execution outcomes own the accepted, deferred, skipped and failed counts.
Routine refresh statistics and cancel-first mechanics stay in DEBUG; action outcomes and abnormal
slow refreshes remain visible. A recognized self-generated websocket hint can use DEBUG only for
presentation: required account refresh and fill-progress visibility remain unchanged.
