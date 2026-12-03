# Fill Events Manager

## Contract

All trading writes also share the [bounded position-to-fill settling gate](equity_hard_stop_loss.md#inputs-and-execution).
It schedules tail fetches after position changes and temporarily defers affected coin-sides;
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
   `live.fee_pct_fallback`. Every fill is sanity-checked by fee/notional ratio
   against `live.fee_pct_sanity_abs_max`; outliers use the fallback percentage.
   Explicit finite zero fees and fully resolved zero-sum fee lists are authoritative amounts.
   Loading a cached fallback or rate estimate rechecks retained amounts and persists a resolved fee;
   unresolved historical estimates retain their original policy. Same-currency offsetting
   fees need no ticker when their net amount is zero.
   Coalescing preserves missing or malformed fee amounts for fallback resolution.
   A zero non-quote fee needs no ticker and records `fee_conversion_source=zero_amount`.
   Cached conversion quotes remain subject to `live.fee_conversion_max_age_ms` against the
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
9. Trailing-dependent ordinary planning requires its latest fill identity and reconstructed
   after-state to match the authoritative exchange position. Live orchestration
   retries from the position/fill anchor with bounded in-memory backoff. Direction,
   quantity, and price alone do not prove a flat-to-position transition when truncated
   history has polluted reconstructed `psize`/`pprice`. An explicit exchange position
   opening timestamp may prove a zero-state boundary only for a singleton opening-fill
   cohort: after a successful post-snapshot fill refresh, require the exact identified
   fill timestamp to equal both the opening timestamp and the authoritative latest
   position-update timestamp, then require its zero-state replay to match the
   authoritative position. Multi-fill cohorts and later position updates remain pending
   because final size/VWAP equality cannot prove omitted round trips are absent. Generic
   and update-only position timestamps alone do not establish this boundary.
   For connectors implementing the explicit complete-cohort query capability
   (currently Binance USDT-M), an alternative proof is a fresh inclusive trade
   query with both bounds equal to the authoritative position update timestamp.
   Its unsaturated response must identify exactly one fill for the coin-side;
   that fill must also be the singleton cached cohort and exact anchor identity,
   with matching execution fields. Its additive replay from flat must reproduce
   current size and price at half-tick tolerance. The anchor timestamp must equal
   the update time and any explicit opening time. This proves only the trailing
   reset point: it never rebases historical fills, PnL or coverage metadata.
   Acquisition uses the existing fill single-flight lock after the mandatory
   post-snapshot refresh. Each recovery pass rotates through at most four
   unresolved coin-sides; losing a receipt, restarting, replacing the manager,
   or observing another position state requires fresh evidence. A failed query
   leaves the affected trailing input unavailable without revoking ordinary
   fills/PnL readiness. Successful use emits a warning and structured fallback
   diagnostic only after every confirmation predicate, including the required
   post-snapshot fill generation, has cleared.
   Ordinary recorded after-state price comparison accepts at most one effective
   executable price tick because exchanges may round or truncate a sub-tick reconstructed
   VWAP. The effective tick is connector-aware, including Hyperliquid's decimal and
   significant-digit price ladder. It is derived from both compared prices so the
   narrower, lower-side interval governs discrepancies that cross a power-of-ten
   boundary; the inclusive boundary admits only floating-point representation slack.
   Quantity and fill identity remain strict. The explicit position-opening replay retains
   the ordinary half-tick comparison because it has no reconstructed VWAP rounding
   evidence. Acceptance outside that comparison but within one full tick emits one
   warning and `fill.position_price_tolerance_used` with bounded numeric discrepancy
   context after confirmation clears; larger discrepancies remain pending.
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
    full authoritative amount without retaining fill-identity accounting state.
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
12. Live coverage requirements follow the enabled consumer. Realized-PnL risk
    features require the configured PnL lookback and authoritative PnL quality.
    Entry cooldown without a PnL consumer requires structural fill coverage only
    across its maximum configured cooldown horizon. Trailing reconstruction retains
    its symbol/position-side confirmation and bounded recovery. With no historical
    consumer enabled, routine ingestion starts from a bounded recent fetch rather
    than proving an unrelated PnL window. Coin HSL with
    `restart_after_red_policy=always` uses its canonical fill-proven held-episode
    boundary plus the flat-scope RED cooldown horizon; a recent fill for a flat
    scope, ambiguous reconstruction, another restart policy, or a broader HSL
    signal mode preserves the configured PnL lookback. Coin scopes use their
    effective per-coin HSL policy and cooldown. Recompute both coverage and PnL
    requirements after fetching so delayed fills cannot be accepted under the
    earlier boundary and older discarded episodes cannot remain PnL blockers.

## Empty-refresh replay reuse

A successful empty fetch may skip reconstruction only after a full replay proved the same history
was unchanged, with the same fee policy and no new PnL observations. The disposable proof owns a
deep copy including mutable raw/fee/provenance data. Fetched duplicates and all enrichment still
use the full path. Fetches, failure propagation, coverage repair, metadata and refresh checkpoints
remain unconditional; restart or loss of the proof simply repeats full reconstruction.

## Runtime Provenance

The optional fill provenance record contains the runtime run id, Passivbot
version, Python Git commit and tracked-dirty state, canonical config hash, Rust
crate version, embedded Rust source fingerprint, loaded extension artifact hash,
runtime start timestamp, and the local first-ingestion timestamp. It contains
hashes rather than raw config, paths, commands, API payloads, or credentials.

The runtime identity proves which local runtime first ingested a fill after this
contract was introduced. Determining which historical runtime submitted an
order remains a separate attribution exercise using client-order identifiers,
logs, runtime windows, and immutable manifests.

## Exchange Endpoint Map (Quick Lookup)

| Exchange | Primary Fills Source | PnL/Close Source |
|----------|----------------------|------------------|
| Binance | `fetch_my_trades` | income history |
| Bybit | `fetch_my_trades` | closed-pnl (explicit time windows + cursor pagination) |
| Bitget | `fetch_my_trades` | embedded in trade payload |
| Hyperliquid | fill events | embedded |
| OKX | `fetch_my_trades` | positions history |
| KuCoin | trades + positions history | positions history |
| Gate.io | `fetch_my_trades` | embedded |
| Lighter | account-wide perpetual trades with cursor pagination | account-side PnL and raw pre-fill position evidence |
| WEEX | `fetch_my_trades` in seven-day windows | embedded `realizedPnl` |

## Non-Obvious Details

1. Exchanges split fill/PnL data across different endpoints.
2. Bybit closed-PnL history is fetched in contiguous windows shorter than the
   endpoint's seven-day maximum. Every window is cursor-paginated to exhaustion
   before moving to the next older window; sparse pages do not determine window
   boundaries.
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
   history window. Within an explicitly covered suffix, matching exchange sizes, complete raw components,
   and unambiguous order let subsequent additions use the basis from a flat opening or an
   explicitly priced reduction. Use the exact native remaining size after a partial close.
   Preserve a proven entry price when it agrees with every reported component. Each nonzero
   native `closedPnl` implies an entry interval with tolerance `1e-6 / component_size` plus
   `1e-9 * abs(implied_entry)`. A reported zero confirms a carried basis only at breakeven.
   To replace a conflicting basis, every component must provide nonzero native PnL, a positive
   implied entry and a common interval. Clamp their size-weighted estimate into that interval.
   Contradictory native and CCXT PnL break the proof. A full close clears the basis. Split executions
   crossing zero into a close and an opening on opposite sides, allocating realized PnL to the close. Allocate the ordinary normalized execution fee by
   leg size, assigning its remainder to the opening leg. Restore legacy flip rows from
   retained execution evidence when loading the cache.
   If the chain is ambiguous, keep the existing order and do not choose a different
   anchor from mutable exchange position state. Hyperliquid's incremental overlap counts timestamp
   cohorts rather than individual executions and uses the earlier of that cohort anchor and the
   time-based refresh checkpoint. A same-millisecond burst or an older cohort therefore cannot be
   clamped out of the recent-fill window and strand a late-arriving component. Expand a legacy
   coalesced row only when its composite ID, canonical `source_ids`, component identities, and
   cohort fields match, position-chain data is finite, and weighted price, signed effective
   quantity, gross PnL, and signed fees reconcile to the aggregate. An unreconciled aggregate is a
   cache-contract failure: quarantine the cache and rebuild the configured lookback before
   accepting individually fetched components.

## Failure Semantics And Risks

1. Missing records from pagination assumptions.
2. Duplicate events from multi-source merge logic.
3. PnL mismatch between trade feed and positions-history feed.

Exchange fetch methods propagate endpoint failures. The manager or caller may repair, retry,
quarantine, rebuild, or defer according to `../error_contract.md`; it must not attach neutral PnL
merely because an auxiliary endpoint failed.

Unproven required coverage is a controlled live-planning deferral. The execution loop owns its
bounded, reason-aware retry cadence, and failed coverage ranges do not consume the generic
process-restart budget or become terminal after an independent manager retry limit. A change
between coverage and PnL block reasons restarts that reason's backoff at its configured base.
Already-latched HSL RED supervisors continue protective management without fills while coverage
repair proceeds. Manager-owned failed-range state remains evidence about coverage, not a second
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
