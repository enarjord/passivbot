# Fill Events Manager

## Contract

Ordinary writes share the [bounded position-to-fill settling gate](equity_hard_stop_loss.md#budgets-history-and-admission).
Dedicated HSL protection uses fresh account observations while fill history settles.
The gate schedules tail fetches after position changes and temporarily defers affected coin-sides;
it is not the trailing reconstruction or historical-PnL proof described below. A successful
qualifying fetch need not contain the expected fill. Its 15-second maximum cannot be renewed by
repeated changes, failures or a hung request. Expiry releases the settling gate, not required
strategy inputs; HSL still uses the Rust best-effort reconciler independently.

1. Build a deduplicated fill-event stream per exchange/account.
2. Preserve source data needed for realized PnL reconstruction.
3. Keep fetch behavior explicit and observable during investigations.
4. Canonical event accounting uses `pnl_contract = gross_pnl_quote_fee_best_effort_v2`:
   `pnl` is gross price PnL excluding fees, `fee_paid` is signed quote-currency
   balance impact (paid fees negative, rebates positive), and net realized PnL
   is derived as `pnl + fee_paid`.
5. Fee resolution is best-effort but observable: reported quote fee, reported
   non-quote fee converted by a fresh ticker, reported fee rate, then
   `live.fills.fallback_fee_fraction`. Every fill is sanity-checked by fee/notional ratio
   against `live.fills.max_abs_fee_fraction`; outliers use the fallback percentage.
   Explicit finite zero fees and fully resolved zero-sum fee lists are authoritative amounts.
   Constructing a current event preserves the manager's fee decision. Replay rechecks retained
   amounts for fallback and rate estimates under the active policy and persists corrections.
   When a non-quote fee still lacks a conversion price, replay and exact repeats of
   the execution retain the stored conversion or estimate, including its quality.
   The current sanity limit still applies. Changed evidence or a fresh conversion
   triggers normal resolution. Same-currency offsetting fees need no ticker when
   their net amount is zero.
   Coalescing preserves missing or malformed fee amounts for fallback resolution.
   A zero non-quote fee needs no ticker and records `fee_conversion_source=zero_amount`.
   Cached conversion quotes remain subject to `live.fills.fee_conversion_max_age_milliseconds` against the
   current time, fetch time, and each fill timestamp. Failed conversion lookups retry after
   at most one minute, bounded further by that same configured age. A batch reuses an identical
   pair/fill-time lookup, including an unavailable result. A quote rejected only for one fill
   timestamp must not create a pair-wide failed lookup.
6. Do not mix legacy/missing-contract cache rows with current rows. Repair or
   rebuild legacy fill-event caches before using trading-critical accounting.
7. Newly discovered fills may carry immutable `provenance` with attribution
   `first_ingested_by_runtime`. This identifies the Passivbot runtime that first
   persisted the fill locally; it does not claim that runtime created the order
   or caused the exchange fill. Refresh and deduplication preserve an existing
   provenance record, including the absence of provenance on legacy cache rows.
   Historical rows are never retroactively attributed.
8. `last_refresh_ms` records a completed tail-capable exchange fetch, not local cache
   loading, normalization, doctor repair, or a bounded historical range repair.
   Preserving that distinction ensures the next incremental refresh covers fills
   after a repaired historical range and fills which occurred while the bot was
   offline.
9. On first observing a held trailing side or a change to its size or entry price, request a
   post-snapshot fill refresh. Its latest positive fill timestamp confirms the trailing anchor
   when the reconstructed size matches within quantity tolerance. A price discrepancy over one
   executable tick emits an accounting diagnostic. Rust prices orders from the exchange position.
   A price correction with unchanged size requires a new receipt but can confirm the same
   execution. It does not move the recovery boundary or permit a rewind past a confirmed fill.
   A size change or flat interval ends that continuity. Do not renew a pending wait on further
   changes.
   After 15 seconds, use the latest of the first observation, exchange position timestamp and
   available fill timestamp. Log this provisional anchor and continue normal refresh scheduling.
   A subsequent successful fetch started after the observation can confirm the latest matching
   fill even when it adds no executions. A newer fill advances the anchor. Only a provisional
   anchor can be replaced by an older or equal fill timestamp.

   To expand the provisional window, require a unique terminal fill, structural coverage from
   the fill and no unresolved partial-order progress. Reject fills before an explicit position
   opening, the execution known at fallback or the last applied snapshot with different size
   (including flat). Snapshot application can lag acquisition, so this conservative boundary
   can exclude a fill during that interval. A generic position update time alone does not
   establish a fill. A prompt matching refresh after a size change still uses the normal size
   test and can temporarily see an earlier equal-size execution until the new fill arrives.

   Preload the working window and any plausible matching fill or earlier partial-order
   reference in one request per symbol. Check coverage and partial progress at consumption
   so proof arriving during the read can use the earlier candles immediately. A fill first
   seen during the read may require another pass for its full window. A restart with
   unconfirmed history starts a new wait. No working order is carried forward by this rule.
10. A degraded synthetic PnL row inside the configured live risk lookback is not
    authoritative merely because cache metadata proves time coverage. Refetch bounded
    windows around each such row, preserving the pre-repair incremental checkpoint and
    processing at most four independently bounded execution ranges per authoritative
    cycle. Rotate remaining events across backed-off cycles so one unresolved row cannot
    starve the others. Connectors whose authoritative PnL endpoint uses a timestamp
    different from execution time must search that timestamp independently in bounded,
    advancing windows while retaining the narrow execution lookup. Preserve ordinary
    recent-fill overlap for routine ingestion. When an enabled PnL consumer requires
    authoritative history, defer that planning without consuming restart budget until
    every in-lookback row is authoritatively replaced. Report every successful
    replacement before attempting later fallible fetches. Uptime health PnL counts
    authoritative net realized PnL only: pending and synthetic values remain visible in
    fill diagnostics but do not enter the health counter, and later enrichment adds the
    full authoritative amount. A process-local map holds only the ID, gross PnL and signed
    fee of credited rows while they remain in retained history. For the same ID and source
    set, later authoritative revisions add the net difference once. A changed source set
    retires attribution. Pre-existing completed rows receive no retroactive credit.
    This map has no trading, persistence or restart role.
    PnL- or fee-only enrichment changes local accounting evidence and does not request
    another account-wide confirmation. New source identities and structural fill changes
    still confirm account surfaces because they may represent a new exchange-state transition.
    Structured `cycle.degraded` diagnostics preserve bounded `pending_pnl_count` and
    `degraded_pnl_count` fields through the centralized payload sanitizer.
11. `FillEventsManager` owns the canonical fill-history coverage verdict used by
    refresh, staged readiness, HSL reconstruction, and realized-PnL consumers. Orchestration
    may choose retry timing or whether a proven-incomplete history is explicitly
    allowed, but it must not reinterpret cache metadata or known gaps. Metadata
    claiming cached rows when no rows loaded, and malformed known-gap bounds, are
    contradictory cache evidence: they are unavailable rather than proof of
    coverage. A window with no fills remains valid when zero oldest/newest metadata
    and `covered_start_ms` prove that empty result. Fill spacing is never gap
    evidence because executions are irregular. Only a failed bounded exchange
    fetch records an unproven range; every such range remains retryable under the
    execution loop's backoff regardless of attempt count, and a successful bounded
    traversal clears it even when the response contains no fills.
12. Live coverage requirements follow the enabled consumer. Auto-unstuck and the
    realized-loss gate require authoritative PnL across their shared retained suffix
    from its declared continuous-memory bootstrap origin. An unknown-prefix zero
    initializer and attenuation remain explicit; finite suffix coverage does not
    prove complete infinite-history memory or make its initial allowance safe.
    Entry cooldown independently requires structural fill coverage across its maximum
    configured horizon. The horizon calculation reads authored approval bindings and
    uses current eligible and held symbols when evaluating effective cooldown policy.
    When both consumers are enabled, acquire and prove the earlier boundary. Check
    PnL quality and replay realized memory only from its fixed origin. Older
    structural fills do not rebase that origin. Trailing reconstruction retains
    its symbol/position-side confirmation and bounded recovery. With no historical
    consumer enabled, routine ingestion starts from a bounded recent fetch rather
    than proving an unrelated PnL window. HSL separately acquires its bounded
    bootstrap history and full finite cooldown horizon using its best-effort Rust
    reconciliation contract. HSL alone does not require strict authoritative PnL
    across the separate shared realized-memory suffix required by unstuck or the gate.
    Coin scopes use their effective per-coin HSL policy and cooldown. Recompute both coverage and PnL
    requirements after fetching so delayed fills cannot be accepted under the
    earlier boundary and older discarded episodes cannot remain PnL blockers.

## Execution identity

Persist a proven exchange `order_id` separately from the execution `id`,
`source_ids` and client marker. Older records can use retained raw attribution.
An absent or contradictory link cannot earn a credit. It never removes the
fill from position, PnL, fee, cooldown or protection accounting. Group within
one account, symbol and position side. Fill quantity is in contracts and the
annotated position size is in base units. Apply the multiplier once.
See [working limit remainders](strategy_runtime.md#working-limit-remainders).

## Realized-loss replay reuse

Rust may retain an immutable, in-memory checkpoint at the last canonical fill.
Python checks history coverage, PnL quality and confirmation on every query. Reuse
requires the same manager, origin, span and identical frozen fill objects in prefix
order. Only exact built-in strings qualify for the frozen PnL status and source proof.
An identity match proves the prefix still has the validated quality. Scan every remaining
row and continue to check full interval coverage even for an empty suffix.
Recheck raw position chains for same-time, same-pair fills, including
duplicate copies and absent chains. Raw evidence can change in place even when
the event object is frozen. Compare immutable compact raw storage by identity
without decompressing it on reuse. Materializing that storage or changing a
mutable chain invalidates the checkpoint.
Rust advances a copy to the query clock. No query advances the checkpoint.

An appended suffix can be canonicalized independently only when all its fills
are strictly later than the prefix and no identity repeats across the boundary.
Otherwise replay the complete canonical input, preserving conflict detection,
same-time ordering evidence and duplicate diagnostics. Corrections, removals,
reloads and policy changes require a fresh replay. Only a validated result can
publish a checkpoint. Restart uses ordinary history reconstruction.

## Migrating legacy adapter callers

Live planning reads fills through `FillEventsManager`. Legacy exchange-adapter
methods such as `fetch_pnls` and `gather_fill_events` are compatibility paths.
They do not establish the manager's coverage, fee quality, or replay state.

For existing bot integrations, use the manager initialized by the live fill
owner and reuse its cache. For independent consumers, construct a
`FillEventsManager` with the venue's `BaseFetcher` implementation and an
explicit cache location. Await `ensure_loaded()` to read existing local data.
If the caller needs fresh exchange facts, await `refresh_for_lookback(start_ms)`
and require `manager.get_coverage_status(start_ms=...)["ready"]` before reading
`get_events(start_ms=...)`.
The read accessor filters loaded rows and does not prove interval coverage by
itself. Consumers that require realized PnL must also check pending or degraded
PnL under the contract above.

Use each event's signed quantity and position side, and read net realized PnL
through `fill_event_net_pnl(event)`. Keep the manager as the sole writer of its fill
cache. Legacy method removal should follow migration of their callers.

## Refresh day persistence

Refreshes serialize per manager. Bulk day-file reads and atomic writes run off the event loop.
A refresh awaits those writes before publishing new in-memory events or advancing coverage and
refresh metadata. A cancelled refresh drains its current disk write before another refresh can
start. Failed writes propagate to the existing caller policy.

## Fill refresh replay reuse

Cache loading, full-history reconstruction, and proof checks run in a worker thread.
Replay writes to new accounting records and treats shared raw and fee evidence as read-only.
Readers can still read the last published tape during replay. Cancellation drains the worker
before releasing the lock. The refresh owner publishes the tape and its proof after
persistence and metadata updates succeed.

Cache ingestion and replay store supported raw payloads as compressed, process-local
marshal v2 data. Cache files and pickled fill records carry expanded values. Unsupported
evidence, including aliased mutable containers, stays expanded. Internal comparisons,
serialization, and replay can read the stored raw evidence without changing the event.
Public `event.raw` access materializes and retains a mutable plain list on that event.
Its in-place changes are visible to later replay proof checks.

Cache load and refresh share accounting reconstruction. A matching ID only locates a
candidate for compressed storage reuse. After normalization and alias checks across raw
evidence and fees, the SHA-256 digest of the encoded raw tree must match before reusing
the immutable bytes. This never authorizes skipping accounting or a confirmation read.
Position replay rounds only the annotated size to 12 decimal places. Subsequent fills
and the returned final state use the unrounded size.

An empty or exact-duplicate-only fetch can reuse a proven replay under the same fee policy
and Hyperliquid replay suffix. Check duplicate rows after normalization, fee enrichment,
source-ID replacement and provenance handling. Only omitted position annotations may be
copied from a matching cached row for comparison. An ordinary proof requires identical
ordered inputs and outputs. The disposable SHA-256 digest covers every field of each
length-framed event in order, followed by the event count. Immutable compact raw and runtime
snapshots supply their own digests. Unsupported evidence uses a deep copy and exact recursive
comparison. NaN prevents proof reuse.

A strictly later append can extend an existing digest proof. Revalidate the old rows and
replay positions over the entire history. Reuse the normalized prefix only if its ordered
replay payloads remain byte-identical, including nested evidence. New rows must omit both
position annotations and retain every other field in replay order. Within a new
millisecond, compare the original rows in the same native position-chain order as
replay, retaining arrival order for ambiguous chains. Extend the proof with the actual
annotated rows, including both size and price. Pending PnL, PnL observations,
corrections, source replacements, ignored overlaps and additions to an existing timestamp
cohort take the ordinary path. The append itself always runs reconstruction and the usual
day and checkpoint writes. Only a subsequent fresh fetch can report replay reuse.

When `update_pnls` completes an unchanged `replay_reused` refresh with a matching proof digest,
it may reuse the cached fill-surface signature and skip redundant new/enrichment full-tape scans.
Duplicate days are verified once using final annotated rows, so a missing or partially published
file can be repaired without rewriting unchanged data. Fetches, failure propagation, coverage repair,
metadata, and refresh checkpoints still run. Restart or loss of the proof requires a full replay
before reuse.

A completed Hyperliquid lookback or structural gap repair supplies coverage for its own replay.
Unresolved gaps are half-open intervals `[start_ts, end_ts)`. The usable suffix begins at the
later of the covered start and the latest unresolved gap’s `end_ts`. Persist affected days, including later cached fills, before committing
coverage and publishing the normalized tape. If publication fails, synchronous readers keep
the previous tape. The next load reconstructs durable rows using committed coverage.

## Runtime Provenance

The optional fill provenance record contains the runtime run id, Passivbot
version, Python Git commit and tracked-dirty state, canonical config hash, Rust
crate version, embedded Rust source fingerprint, loaded extension artifact hash,
runtime start timestamp, and the local first-ingestion timestamp. It contains
hashes rather than raw config, paths, commands, API payloads, or credentials.

Fills can share an immutable in-memory snapshot of a small, flat runtime identity
through a bounded cache. Public provenance access materializes a plain dictionary
owned by that fill. Serialization returns detached provenance, and replay proofs
still compare the original fields, scalar types, and signed zero. Unsupported
runtime shapes retain their original structure and are copied independently.

The runtime identity proves which local runtime first ingested a fill after this
contract was introduced. Determining which historical runtime submitted an
order remains a separate attribution exercise using client-order identifiers,
logs, runtime windows, and immutable manifests.

## Exchange Endpoint Map (Quick Lookup)

| Exchange | Primary Fills Source | PnL/Close Source |
|----------|----------------------|------------------|
| Binance | `fetch_my_trades` | income history |
| Bybit | `fetch_my_trades` | closed-pnl (explicit time windows + cursor pagination) |
| Bitget | Classic `fill-history` or UTA `trade/fills` | embedded in trade payload |
| Hyperliquid | fill events | embedded |
| OKX | `fills` / `fills-history` | gross `fillPnl` on each fill |
| KuCoin | trades + positions history | positions history |
| Gate.io | `fetch_my_trades` | finished-order pnl |
| Lighter | account-wide perpetual trades with cursor pagination | account-side PnL and raw pre-fill position evidence |
| WEEX | `fetch_my_trades` in seven-day windows | embedded `realizedPnl` |

## Non-Obvious Details

1. Exchanges split fill/PnL data across different endpoints.
2. Bybit closed-PnL history is fetched in contiguous windows shorter than the
   endpoint's seven-day maximum. Every window is cursor-paginated to exhaustion
   before moving to the next older window; sparse pages do not determine window
   boundaries.
   Read CCXT's `info.nextPageCursor` for pagination and omit only that page
   metadata from the stored execution. Other raw changes still require replay.
   Executions remain separate through persistence and risk capture. When refresh splits
   a cached Bybit aggregate, each execution inherits its first-ingestion provenance. For a saturated
   timestamp without a usable cursor, defer coverage. KuCoin pages trades and
   position history within fixed inclusive windows. OKX exhausts the bill cursor
   across the inclusive start and requires finite gross PnL on reductions. The OKX
   rate-limit retry budget resets after each successful page.
   Gate.io certifies reducing-fill PnL only from an explicit finite finished-order
   `pnl`, including zero. A reducing fill (nonzero `close_size` or reduce-only) whose
   finished order is still missing after an empty page, a short page, or the
   closed-order pagination cap is unavailable, unless working-order evidence proves
   it is still resting. The pinned CCXT scan lists only finished orders, so a
   reduce-only order with a partial fill and a resting remainder is absent. A
   per-order lookup on the fill's one symbol must return the same id, the same
   symbol, unified and raw `open` status, and finite raw `size`/`left` with a
   nonzero filled quantity and a nonzero resting `left`. `left` must be zero or
   share the sign of `size`; an opposite sign proves no fill quantity. Its fills are then published as pending, never
   authoritative zero, so structural fill history stays current and the ordinary
   pending-PnL reconstruction and blocker rules apply. Not-found, finished, cancelled, unfilled, mismatched, or
   unlooked-up orders and more than twenty missing reducing orders remain
   unavailable; a failed lookup is unavailable with a bounded error type. Once the
   order finishes, a refresh certifies its explicit `pnl`. Finished-order PnL is
   split by the order's raw filled quantity (`|size| - |left|`, never less than the
   window's fill total), so a window holding only some of its fills receives only
   their share. Gate.io reports a long close with a
   negative `close_size` and a short close with a positive `close_size`. A matched
   order with missing, blank, malformed, or non-finite `pnl` stays pending and is
   not authoritative zero.
   Existing coverage certificates from before these checks require a fresh lookback.
3. Historical retention limits can make old PnL records unavailable.
4. WEEX trade-detail queries are limited to 100 rows and seven days per request,
   with up to 365 days of retention; its client order id may require an order-detail lookup.
   Full responses are recursively split into disjoint time windows because the endpoint does not
   guarantee row ordering or expose a stable cursor. Saturation within one millisecond is unavailable
   rather than silently treated as complete.
5. Old synthetic rows remain outside ordinary recent-fill overlap to avoid repeatedly
   widening every routine refresh. Risk-blocking degraded rows use a separate bounded
   repair path when an enabled HSL, auto-unstuck, or realized-loss consumer requires
   authoritative PnL. With all such consumers disabled, covered structural fill history
   remains ready while degraded rows stay visible for later repair. Repair-only calls do
   not advance `last_refresh_ms`; the subsequent
   ordinary recent refresh must still cover downtime from the prior successful
   checkpoint. Bybit keeps the execution-time range narrow while rotating a separate
   closed-PnL `updatedTime` range toward the present; each auxiliary range spans at most
   one day.
6. KuCoin position-history PnL is authoritative for a completed position cycle. Overlapping trade
   refreshes may return the same close as pending again; they must preserve an already reconciled
   cycle value. Reapplying an unchanged cycle observation is a no-op, while a changed authoritative
   total is redistributed across that lifecycle and persisted. Classify trade reductions from
   `side` and `position_side` before optional order-label enrichment; trade-window estimates
   are pending until reconstruction against the cached basis or cycle reconciliation.
   On ordinary current-contract cache load, use the KuCoin doctor to back up and repair
   trade-derived reductions mislabeled as `authoritative`, including nonzero estimates.
   Reject retained explicit position sides that contradict reduce-only evidence, as with fresh fills.
   Preserve explicit synthetic and cycle-reconciled sources, raw data, provenance, coverage,
   and the incremental refresh checkpoint. This accounting normalization is automatic;
   standalone doctor check mode remains read-only. An incomplete basis remains degraded
   and blocks enabled PnL risk consumers. Repeated loads do not create another backup once
   the mislabeled rows have been repaired.
7. Fills sharing one millisecond carry no execution order in exchange responses or caches, yet
   position reconstruction replays them in list order. When the exchange reports the position size
   preceding each fill (Hyperliquid `startPosition`), retain each execution boundary and reorder an
   unambiguous cohort along that chain before annotation. Expand older coalesced Hyperliquid cache
   rows back into their raw components, and propagate a basis recovered from a reduction through
   chained additions in the same nonzero timestamp cohort only when the raw close component
   explicitly reports PnL. A normalized default of zero does not prove zero realized PnL. A matching
   position size at a later timestamp does not prove continuity across a potentially incomplete
   history window. An explicitly covered suffix can carry a raw flat opening's basis through
   consecutive additive fills with matching exchange sizes and complete raw components.
   A covered partial close can also keep that proof. Every raw component must be a reduction
   with consecutive exact native sizes, and the components must sum to the event quantity. A
   partial close does not change the average entry. Each nonzero native `closedPnl` implies
   an entry of `px - closedPnl / sz` for long positions and `px + closedPnl / sz` for short
   positions. Its interval half-width is Hyperliquid's fixed 1e-6 quote precision divided by
   the size, plus a relative slack of 1e-9. How the string spells trailing zeros does not
   change it. When the closing execution starts exactly at the proven size, the carried basis
   is kept if it lies in the intersection of those intervals. A reported zero confirms a
   carried basis only at breakeven. When native PnL is absent or empty, explicit CCXT PnL
   can price a flip or support replay within the same timestamp. Without a carried proof, or on
   disagreement, the basis comes from the exchange's `closedPnl`. That source requires every
   component to report a nonzero value with a positive implied entry and the intervals
   to intersect. The quantity-weighted
   implied entry is clamped into that intersection and must be positive. This also works when
   the cache starts mid-position. Component after-sizes use exact native arithmetic for
   component and same-millisecond chain ordering. The proof records the exact remaining
   native size, which replaces float arithmetic for the annotated size. A later addition
   continues only from that exact size. Missing or zero `closedPnl` without a carried
   proof, a value contradicting the CCXT PnL, an uncovered or ambiguous cohort, an
   incomplete or mixed component, a size mismatch, or a quantity mismatch breaks the proof.
   A full close ends it; the next basis starts at a raw flat opening.
   If the chain is ambiguous, keep the existing order and do not choose a different
   anchor from mutable exchange position state. Hyperliquid's incremental overlap counts timestamp
   cohorts rather than individual executions and uses the earlier of that cohort anchor and the
   time-based refresh checkpoint. A same-millisecond burst or an older cohort therefore cannot be
   clamped out of the recent-fill window and strand a late-arriving component. Expand a legacy
   coalesced row only when its composite ID, canonical `source_ids`, component identities, and
   cohort fields match, position-chain data is finite, and weighted price, signed effective
   quantity, gross PnL, and signed fees reconcile to the aggregate. For an estimated parent,
   reconcile the reported charges before applying policy to individual fills. Each non-quote
   currency must net to zero on both sides of that comparison. An unreconciled aggregate is a
   cache-contract failure: quarantine the cache and rebuild the configured lookback before
   accepting individually fetched components.

### Hyperliquid one-way execution attribution

Hyperliquid's account fill feed can contain spot and perpetual executions. Only perpetual
executions enter this ledger. Use the signed native `startPosition`, execution side and size to
distinguish an addition, reduction, or position flip. Accept an explicit, side-consistent
opening or closing action on older rows without a signed position. A reduction needs explicit
finite realized PnL. A full page that stalls on a timestamp cannot certify coverage.

A flip yields two components of the same raw execution with distinct event and source IDs.
Allocate gross realized PnL to the close and the reported fee in proportion to each leg's
quantity at the common execution price, assigning the fee remainder to the opening leg. The native
Hyperliquid fee already includes the builder fee. Missing fees continue through the existing best-effort fee policy. Retain raw
evidence and component roles for same-millisecond position replay. On cache load, reconstruct a
legacy single-row flip only when its original execution reconciles to the retained identity,
timestamp, market, side, price, total quantity and gross PnL. Missing or contradictory split
legs and unreconciled cache aggregates require the existing quarantine/rebuild path.

[Hyperliquid account fill payloads](https://hyperliquid.gitbook.io/Hyperliquid-docs/for-developers/api/info-endpoint#retrieve-a-users-fills)

## Failure Semantics And Risks

1. Missing records from pagination assumptions.
2. Duplicate events from multi-source merge logic.
3. PnL mismatch between trade feed and positions-history feed.

Exchange fetch methods propagate endpoint failures. The manager or caller may repair, retry,
quarantine, rebuild, or defer according to `../error_contract.md`; it must not attach neutral PnL
merely because an auxiliary endpoint failed.

Bitget classic and UTA, Bybit executions, Hyperliquid, OKX, and Binance propagate pagination
cap exhaustion when another page would be required. A failed bounded traversal leaves the
interval retryable and does not advance coverage or the refresh checkpoint.

Binance income and user-trade pages certify a window only when the page is short of its
limit. That completes the requested window even when its last row precedes the end. A full
page resumes at that page's maximum timestamp, including an unsorted page,
and deduplicates rows already seen. A repeated parameter set, a cursor that does not
advance, or a full page saturated on one millisecond is unavailable. An omitted time
range that returns a short page is the endpoint's complete default recent window. A full
omitted-range page is re-read from seven days before now through now plus one hour,
because that page may be the newest slice rather than the oldest. A full omitted page
that is saturated, lacks a timestamp, or falls outside that window stays unavailable.
Neither result sets `history_scope=all`. A positions or open-orders symbol-provider
failure is unavailable. An exception while shutdown is requested propagates
instead of returning an empty complete history. Unsupported market symbols still
contribute no trades. None of these failures advance `covered_start_ms` or clear
known gaps.

`FillEventsManager.set_history_scope("all")` is refused when an omitted `since_ms`
cannot prove full account history. The check uses the stripped, lowercased scope,
so `ALL` and surrounding whitespace are the same request. The venue check uses
the canonical exchange name (`to_standard_exchange_name`, including `gate` and
`binanceusdm`), and falls back to the stripped lowercase name. The refusal is
`AuthoritativeSurfaceUnavailable` and does not change the cached scope. `window`
and `unknown` remain valid. Omitted-range limits: Binance, the last seven days;
Bitget, the endpoint default window; Bybit, `overlap_days` (three days unless
overridden); Gate.io, thirty days; Hyperliquid, the recent `userFills` cap and
then forward pages only; KuCoin, the last twenty-four hours; OKX, `/fills` for
the last three days, skipping `fills-history`; WEEX, the last seven days. `fake`
returns the requested ledger range. Bitunix pages by `skip` to the reported trade
total with no default start. Lighter pages by cursor and fails closed when a full
page has no continuation. Those three may record `all`.

A cache upgraded with `history_scope=all` already on disk is not a certificate
for a bounded-window venue. `get_history_scope()`, `get_coverage_status()`, and
`get_coverage_summary()` treat that persisted value as `unknown`, so it does
not make coverage `ready` with reason `full_history`. A finite window is ready
only when `covered_start_ms` proves it. Loading the cache does not rewrite the
stored field. `fake`, Bitunix, and Lighter still honor a persisted `all`.

Bitget requires a successful envelope with an explicit fill list. UTA also accepts an explicit
null list paired with an explicit null cursor as a terminal empty page. Bounded Classic requests
traverse contiguous seven-day windows using `endId`/`idLessThan`. UTA uses windows up to thirty
days and its opaque `cursor`. The UTA endpoint requires distinct start and end timestamps. The
reader widens single-millisecond queries by one millisecond and excludes the extra timestamp
from its result. Saturated windows retain their bounds until the cursor is exhausted. A missing
or stalled continuation leaves coverage unproven, including at the inclusive start millisecond.
Previously cached Bitget executions remain available, while their old traversal claims and
incremental checkpoints are cleared before a new lookback can be certified. A request without a
start time can fetch recent events but its endpoint-default window cannot certify all history.
Bitget UTA verifies requests within 90 days of the acquisition observation. A cold 90-day
bootstrap uses that same clock for its start and end. An earlier prefix requires a previously
certified contiguous interval reaching the retained window. Routine refreshes bridge from its
last proven timestamp, including after restart. A longer unverified gap blocks coverage even
when the venue returns an empty list. Bounded repairs do not advance this checkpoint.
[Classic fill history](https://www.bitget.com/docs/catalog/classic-contract-trade/classic-contract-trade#get-historical-transaction-details) · [UTA fill history](https://www.bitget.com/docs/catalog/trading/order-management#get-fill-history)

Position replay requires a resolved long or short side. The OKX fill reader requires the venue's
explicit long, short, or net position mode and buy or sell execution side. Binance income-only
realized PnL and commission records with zero quantity and price may retain an explicit unknown
side for accounting. They carry no position change.

Unproven required coverage is a controlled live-planning deferral. The execution loop owns its
bounded, reason-aware retry cadence, and failed coverage ranges do not consume the generic
process-restart budget or become terminal after an independent manager retry limit. A change
between coverage and PnL block reasons restarts that reason's backoff at its configured base.
Current HSL protection continues from fresh account facts and its explicit best-effort
reconstruction while strict-consumer coverage repair proceeds. A prior RED is not permission.
Manager-owned failed-range state remains evidence about coverage, not a second
orchestration timer.

## Validation

1. Deduplication correctness.
2. Pagination completeness for high-activity windows.
3. PnL attachment behavior when auxiliary endpoints fail.
4. Provenance round-trip, preservation during refresh/deduplication, and legacy
   rows remaining unattributed.
5. Old degraded synthetic PnL is refetched in bounded windows when an enabled
   authoritative-PnL consumer requires it, authoritative replacement is persisted, and
   unresolved rows defer those consumers without restarts. With every PnL consumer
   disabled, unresolved PnL does not block covered structural fill history.
6. Coverage verdicts fail closed for contradictory metadata and malformed failed
   ranges. Failed bounded fetches remain retryable, successful empty traversals
   prove their ranges, fill spacing creates no gap, and legacy
   confirmed-legitimate metadata retains its explicit semantics.

## Key Code

- `src/fill_events_manager.py`
- `exchange_integrations.md`
- `../case_studies/debugging.md`
