# Candlestick Manager

## Contract

1. Prefer existing local data before remote calls. Backtest/optimization `backtest.offline`
   forbids every remote preparation path, including metadata and listing refreshes. Accept
   valid stale metadata, preserve confirmed exchange-side coverage boundaries, and fail on
   missing required local inputs. The task-local policy must never enable offline behavior
   in live callers. Verified prepared datasets retain input provenance.
2. Backtest preparation reads the current OHLCV store first, then uses targeted remote fetches
   when offline policy permits them. Importing legacy historical data is an explicit offline
   `import-historical-data` command with separate dry-run and execute modes; startup does not
   convert or silently consume a legacy store. Imports preserve sources and already-valid target
   rows. Dry runs leave the target tree unchanged, including locks and SQLite sidecars. Validate
   sources and all overlapping destination chunks before the first row write, then revalidate each
   chunk under its write lock; this is not a transaction across months. Reject historical inputs
   whose volume units are ambiguous. Current-store integrity and recovery checks remain active.
   For missing Binance futures 1m data in the current v2 path, remote source priority is Binance
   Vision monthly archives, Binance Vision daily archives, then CCXT. More than seven days of
   missing bars in an eligible closed month selects the monthly archive. Eligible days with more
   than 1,000 missing bars select daily archives. Small gaps, recent days, archive failures, and
   any gaps remaining inside a successful archive are repaired through CCXT.
   Simulation-only `backtest.acquisition_mode=rest` skips both archive owners without
   changing validation, coverage or dates; `auto` retains the tiered transport. The policy is
   task-local and does not change live acquisition or waive offline no-network admission.
   Archive scheduling clips only to independently published source/symbol launch metadata or
   current confirmed catalog history boundaries. A known suffix with an unverified prefix gets at most four archive probes wholly
   within that prefix per source/range/preparation; remaining history still requires strict REST
   repair. Archive absence/errors never create confirmed pre-inception facts. Fully missing
   datasets remain normal bulk acquisition, not an inferred listing edge.

   Explicit offline `data-cache` export/import provides a versioned portable snapshot.
   Catalog locations are relative only inside the bundle; runtime catalog semantics stay
   unchanged. Export uses a database backup and chunk locks and rejects changing sources.
   Import verifies and stages artifacts before a catalog transaction, preserves source
   facts and genuine refresh clocks, keeps unrelated target rows, and refuses conflicts.
   It requires an offline destination; it does not switch caches for active consumers.
   Existing prepared/cache/evaluation identities are not relabeled by relocation.
3. Treat exchange-side late starts and early ends as coverage metadata, not local corruption.
   For simulation leading edges, a first returned candle, retry count, archive 404, retention-limited
   response, or legacy `authoritative_start_ts` name does not prove market inception. Confirmation
   requires the matching contract's independently published Binance `onboardDate` or Bybit
   `launchTime` and a real candle in that timestamp's UTC minute. Older contradictory source history
   blocks confirmation. Unsupported or missing independent evidence leaves the edge unavailable.
   When that administrative launch precedes the first source candle, Binance/Bybit linear USDT
   preparation may separately attest observed `leading_unavailable` history: all explicit closed
   intervals from the published launch minute to that candle must return successful empty lists,
   with at most four 1,000-minute pages, followed by an adjacent positive historical control
   matching the cached canonical HLCV row. Bind the versioned fact to venue, symbol, exact queries,
   raw responses and hashes, launch bound, observation time and bounded prior-note provenance
   (count, aggregate digest and at most eight dated note-hash summaries, never nested certificates). Incomplete evidence,
   changed controls or contradictory earlier candles fail closed. Genuine earlier rows repair
   ordinary coverage. This is not market inception, no-trade proof or a coin-age update.
   After genuine row repair, continuation requires a strictly earlier first-valid boundary and
   shares a maximum four attempts per owner/source/symbol across ranges. Unchanged/later boundaries
   do not restart probing; budget exhaustion preserves rows and leaves unknown coverage unavailable.
   Raw online, remote-enabled resolution honors catalog retry deadlines and forced gap refresh;
   failure cannot fall through to the old proof. Offline/cache-only reuse performs no probes.
   A forced refresh accepts the exact proof collected during that preparation, while genuine
   expiry still requires retry. Immutable prepared-cache reuse retains its recorded snapshot;
   explicit forced gap refresh bypasses that automatic cache before raw revalidation.
   An explicitly selected external OHLCV directory instead defines the caller's
   simulation data window. A late first real row bounds that coin/source window
   online and offline; it is not market inception or a cached absence certificate.
   Warn when leading candles are missing and record requested and actual ranges
   in prepared market settings for offline and online runs. Offline snapshots
   retain their separate range proofs. Never synthesize a leading prefix. BTC
   benchmark candidates must cover the prepared timestamp range before alignment.
   If none covers it, USD-only replay keeps the coin timeline and marks the entire
   BTC denomination unavailable (all NaN), while BTC collateral still requires
   complete coverage. Never invent BTC prices or backfill from a future close.
   V2 candidates retain their validity mask for coverage checks; align only real
   rows so tolerated internal gaps carry the preceding close. Automatic prepared
   caches without BTC may be reused for offline USD-only replay. Online or BTC-funded
   preparation retries BTC acquisition, and a complete newly acquired benchmark
   replaces a BTC-less cache without downgrading an existing complete benchmark.
   This protection also applies to forced, offline, and larger-warmup refreshes.
   Under the publication lock, verify only the cached BTC and timestamp artifacts,
   not the independent large candle array. If that benchmark has an exact real row
   for every incoming timestamp, publish fresh candles and metadata with those BTC
   prices. Never interpolate or invent a missing prefix. Otherwise retain the prior
   bundle and its warmup/clock, but apply newer positive inception facts for matching
   markets. If that optional facts-only publication fails, warn and retain the existing
   bundle; cancellation still propagates. The current USD replay still uses its newly
   prepared arrays; no cached benchmark is substituted into its missing-denomination
   output. Borrowed BTC prices must not inherit the incoming coin-only offline proof;
   omit that proof from both settings and manifest. If preserved clocks, candles or BTC
   prices differ from this replay, return no current-run cache reference, including ordinary
   cache reuse. Compare numeric arrays in bounded blocks, preserving NaN equality and
   cancellation without payload-sized temporary masks. CLI, download, suite, iterative
   and reproduction preparation consumers preserve the absent cache reference as
   null, so dataset.json contains no paths or hashes belonging to another replay. Result data remains usable,
   but dataset-dependent candle replay is unavailable for that uncached run.
   Truncated or deflate-corrupt compressed artifacts are manifest integrity errors.
   Invalid optional BTC evidence may be replaced with the freshly prepared USD-only bundle;
   independent valid BTC/clock evidence remains usable even if old candles are corrupt.
   Normal cache loads continue to verify
   the complete bundle.
   Retain internal-gap and offline-tail checks. An existing empty/unreadable daily file
   is an integrity error unless a healthy same-day variant can be loaded.
   Deduplicate external candle rows in memory without rewriting the source files.
   Automatic external-source cache keys include daily file metadata revisions for
   selected coin and eligible BTC directories. Reject source changes across raw
   preparation, cache publication, and cache loading. These revisions use device,
   file identity and change time to detect same-size replacements with preserved
   modification times. Moving or copying a source to a different filesystem can
   invalidate its automatic prepared cache. Native store/download
   admission continues to require the independent evidence above.
   Store current confirmation under versioned v2 catalog notes. Offline use leaves old
   observation-only notes untouched and cannot accept them as coverage proof. Online corroboration
   may replace covered weak notes. Preserve the authored warmup start through local-store
   validation; cached first observations may not crop the request before validation.
   A known source-specific inability to verify history is unavailable input, distinct from a
   parser or integrity failure. Online combined selection may retain another approved usable
   source; forced-source and offline failures remain strict. Unexpected selection-source errors
   propagate instead of silently removing an entire coin. Existing no-history filters are unchanged.
   Preparation algorithm 13 and offline proof version 3 invalidate older prepared-cache
   attestations without relabeling existing input facts. Offline use consumes completed proof
   without issuing discovery probes; cache-only requests cannot collect new evidence.
4. Fill only internal gaps within the configured tolerance. Larger internal gaps must be repaired,
   excluded from the returned tradable window, or fail; do not make them tradable via synthetic rows.
   The external Hyperliquid stock-perp schedule admits synthetic continuity only for each eligible
   `xyz:` symbol. Other coins in the same preparation retain their real-coverage tradeable bounds.
5. Synthesize zero-candles only for verified gaps where the downstream consumer requires a dense array.
6. Remote-fetch diagnostics retain only bounded exception type, URL hash, parameter keys,
   operation/stage, symbol/timeframe, attempt/status/timing, and correlation. Manager callbacks,
   HLCV progress logs, archive fetch/day logs, structured events, and fake-live traces do not retain
   exception text or repr, raw request URLs, or request-parameter values. Local caller-budget
   expiry during CCXT OHLCV fetches emits `stage=budget_expired` (`budget_expired=True`) without
   starting transport failure cooldown, while genuine exchange/transport timeouts retain
   `stage=error`; see `live_events/market_data.md`. This diagnostic boundary
   must not alter retry, rate-limit classification, exception propagation, or cache behavior.
7. Local storage diagnostics for migration, cleanup, locks, indexes, shards, disk/cache health,
   inception metadata, and deferred index writes retain bounded exception type instead of exception
   text, repr, or exception-value traceback. Redaction must not alter cache contents, migration and
   cleanup behavior, lock handling, retries, fallbacks, or exception propagation.
   The periodic disk-coverage audit uses the required health windows. For N completed buckets
   it starts N−1 steps before the latest completed bucket. Tail slack trims only the end,
   rounded down to a bucket boundary. Skip empty windows. Inspect disk rows without merging
   runtime candles. Only explicit 1m `no_trades` proof with a disk predecessor and a later
   disk row through the audited end explains an absence. Unknown gaps remain unresolved even
   during retry cooldown. If compressed proof is unreadable, log its error type, leave
   the absences unresolved and continue the audit without rewriting the index.
   This diagnostic leaves raw health and live readiness unchanged.
   The audit stamps its check timestamp before auditing, deduplicates
   unchanged persistent historical gaps per `(symbol, timeframe)` (see `live_events/market_data.md`),
   and an audit failure is type-only and does not prevent the regular market refresh or normal cycle
   sleep.
8. Direct live lifecycle diagnostics for completed-close fallback, startup/index/background
   warmup, forager refresh, active refresh, and refresh-cap handling retain bounded exception type
   instead of exception text or exception-value traceback. Redaction must not alter warmup,
   cancellation, lock retry, refresh scheduling, fallback values, readiness, or trading behavior.
9. Direct live health and trailing diagnostics retain bounded exception type instead of exception
   text in health-window construction, health summaries, trailing fetch failures, freshness
   readiness, and tail-gap projection logging. Redaction must not alter fallback values,
   symbol/position-side availability, trailing deferral, readiness results, or trading behavior.

## Non-Obvious Details

Span-based warmup acquisition rounds positive `bot.portfolio.warmup.max_minutes` caps upward to
whole minutes in live and backtest paths; `0.5` means one minute, never uncapped. Null remains
uncapped. Round only the acquisition window, preserving fractional EMA spans and naturally shorter
requirements. Native hourly acquisition retains whole-hour alignment, and independent RMS history
requirements are unchanged. Positive integer and fractional caps are ceilings rather than minimum
requests; only uncapped background candidate refresh retains its default minimum window. Direct
live ranking readers pass floating EMA spans through to the candle manager without rounding them.

The resolution ladder normally supplements only the leading prefix before the first exact 1m
minute. With `fill_internal_gaps` it fills every missing minute from complete coarser buckets,
requests a coarser tier only while minutes remain missing, and returns each row's source
timeframe. Coarse-to-1m expansion is vectorized for buckets of four or more minutes and
matches the scalar path row for row.

For native hourly strategy log range, combine only the weighted spans of explicitly
enabled sides and sides holding a position on that symbol. Apply the same rule to
startup and broad warmup, current disk audit windows, candidate refresh and planning.
A resting order alone does not activate a disabled side. Keep enabled candidates
eligible for warmup independently of the previous Forager selection and temporary
mode restrictions. Preserve distinct spans for planning, and size acquisition windows
from their maximum. Price bands, ranking inputs and RMS supplementation remain separate.

Ordinary native higher-timeframe reads reuse verified persisted rows and fetch only missing spans,
with one source bucket of overlap on each side. Overlapping requests are coalesced; the overlap
retains within-response evidence for KuCoin's no-tick gaps. Pages persisted before a deadline or
cancellation remain useful to the next acquisition, including after manager restart.
Pagination stops when a nonempty response tail repeats or regresses. Best-effort reads
retain all successful pages, including corrections in the stalled page. Accumulated output
is sorted and unique by timestamp, with later pages winning corrections. Forced strict
reads report the incomplete acquisition through the
existing terminal-page failure contract. A moving request cursor alone is not progress.
A complete native range can serve detached copies after checking the index and daily shard file
identities, including absent days, without reopening candle files. Source changes trigger canonical
disk validation, and corrections invalidate affected EMA continuation. Windows uses canonical disk
reads because file change times do not detect all in-place corrections there.

Ordinary native reads defer repeated REST requests for an attempted missing leading interval
per symbol and timeframe. A response that reaches its requested end with later-starting history,
or an empty prefix with a later cached basis, can defer that prefix for 24 hours. An empty result
without a cached basis, an incomplete result, or the cold OKX tail acquisition uses a five-minute
retry. These clocks are in memory. Newly finalized candles and unrelated gaps remain fetchable.
`force_refetch_gaps=True` bypasses the cooldown for missing spans, and `max_age_ms=0` refetches the
full requested range. Missing buckets remain unavailable and required EMA coverage is unchanged.

Warmup for newly selected Forager symbols forces the 1m refresh and uses ordinary native
reads for required 1h windows. An explicit warmup `ttl_ms=0` still forces both timeframes.

For held positions, the batched live hourly log-range reader first requests native rows.
If only the last required hour is absent, a contiguous observed in-memory minute window
can supply its high and low for less than 120 seconds after that hour closes. The preview
requires the preceding native bucket, the normal per-span history checks and 60 observed
minutes with finite positive, ordered ranges. It excludes synthetic minutes, needs no extra
fetch, and writes neither native candles nor EMA continuation. Each new read tries native
data again. This does not apply to flat symbols or cache-only selection.

On a held hourly acquisition timeout or transport failure, check local native rows once
for all requested spans, including pages saved before the failure. This read may use the
same minute preview even after the remote budget expires. Retry only unresolved spans
individually through the same reader while the original budget permits, respecting normal
backoff. Retain covered spans for Rust and report the remaining spans as missing. Malformed
results and cancellation propagate.

1. Runtime synthetic candles are not always persisted to disk shards.
2. Real candles replacing synthetic candles must trigger EMA cache invalidation.
3. Gap semantics differ within-page vs between-page boundaries.
4. Staged-live open-ended tail gaps use bounded, provisional in-memory EMA projection for close,
   log-range, and quote-volume inputs. Projection computes temporary values as if missing tail
   minutes were no-trade candles, but does not persist open-tail synthetic candles or normal EMA
   cache entries.
5. That projection contract is for paths where no-trade tail projection is explicitly allowed. Live
   forager candidate ranking has a narrower stale-tail contract: close EMA readiness may use
   bounded flat-close projection, but quote-volume and log-range ranking inputs should carry
   forward the latest known EMA value with age/source metadata instead of appending unknown
   zero-volume or zero-range tail minutes. Zero volume/log-range is valid for verified no-trade
   continuity gaps, not for unknown stale tails caused by refresh budget or REST delay.
6. Projection is stateless per read. Real candles always win on the next read, and bounded internal
   gaps use the non-persistent synthetic gap path with replacement/invalidation tracking for EMA
   reads while remaining unavailable to ordinary candle consumers. Unresolved gap metadata wholly
   inside the configured open-tail projection interval does not invalidate that projection.
   Internal eligibility is measured from the complete still-uncovered contiguous span, including
   portions outside the current EMA query. Authoritative or verified-zero rows inside older broad
   retry metadata split the original outage into its remaining uncovered spans; stale metadata
   bounds alone must not make a short residual gap unavailable.
   As in ordinary EMA reads, the older part of a two-span bootstrap is optional: unresolved
   history before the required one-span window must not block a bounded tail projection.
   Validate each span with the ordinary coverage rules on the temporary window, including
   exact aligned coverage on WEEX. A longer unavailable span leaves shorter valid spans usable.
   Only gaps bounded by later real rows count toward the internal gap budget, even when those
   rows arrived after the caller observed the anchor. Only the projection fills the remaining
   tail, even if the caller's cutoff becomes historical while processing other symbols.
   The open-tail age bound applies uniformly, including stock perps; venue category must not create
   an unbounded synthetic tail exception.
   Trailing-extrema reconstruction may append the same temporary flat rows only after proving dense
   coverage from the first whole minute following the latest fill through the last cached candle.
   Missing leading, internal, or out-of-bound tail minutes are skipped with a degraded-extrema warning. Available finalized rows and the current quote supply the extrema. The
   temporary rows never enter candle shards or manager caches, so a delayed real high or low
   replaces the projection on the next cycle. Each trailing consumer records structured projection
   context by symbol and position side, including the authoritative and projected bounds, projected
   candle count, and consecutive-use count; authoritative recovery clears that runtime context.
7. Binance monthly and daily archive requests are parallel within each tier, verify the published
   SHA-256 sidecar before parsing, and write only invalid v2 rows. Monthly archives are attempted
   only after Binance's first-Monday publication window plus a buffer; daily archives exclude the
   current day and two preceding complete UTC days.
8. Live forager planning is cache-only for inactive candidates. Its background refresher must warm
   every consumed native candle surface, including 1m inputs and native 1h log-range inputs with a
   nonzero strategy weight, using the same per-symbol requirements and explicit warmup cap as the
   live EMA bundle.
   Cache-only EMA carry-forward must read the index and candle range for the requested native
   timeframe. When the newest native 1h bucket has only just become due, the previous cached 1h
   EMA may remain eligible only for the candidate staleness window computed from the same
   refreshable surface count used by the background refresher and measured on the candle manager's
   active live/replay clock; the one-hour bucket interval itself is not counted as one hour of
   refresh lateness. Cached carry-forward requires leading-basis coverage back to the start of the
   requested window and must not populate the normal active-strategy EMA cache.
   Tail-only gaps remain eligible within the configured candidate staleness window, and 1m cached
   carry-forward shares the unified bounded internal-gap tolerance below (missing basis, gaps
   wider than the per-gap cap, or windows exceeding the 5% total unverified missing cap remain
   unavailable). A known-gap retry cooldown suppresses only the recorded missing
   prefix; newly finalized candles after that gap and unrelated internal gaps remain fetchable,
   while every fetch path excludes the deferred prefix. Unknown `auto_detected` and
   `fetch_failed` rows remain absent until authoritative candles replace them, including when a
   retry is due or the current request disallows remote fetching, and must not become synthetic
   zero-volume continuity candles. Historical 1m REST requests intersect physical holes with
   retryable intervals before batching. Combine nearby work within a page, including across UTC
   midnight. Retain eligible real neighbours on both edges of sparse holes even when
   the hole spans multiple pages. Never request a page solely for cached context during
   ordinary repair. Limit each batch to a page so an empty response cannot strand later
   work. In a sparse response, retain the last real candle as context for the next page
   within the same due range. Proof of an omission requires both bounds in the same response.
   Record unresolved minutes after each completed batch, including successful empty
   responses. A timeout or cancellation in a later batch preserves those retries.
   Exclude covered rows, deferred gaps and unprobed minutes. In a live window keep up to
   one page of the open suffix eligible for delayed publication regardless of batch alignment.
   As each page arrives, apply normal retry
   limits to gaps bounded by newer rows. When historical repair is active, the same planner
   splits even a single-page live tail around deferred gaps. The normal completion pass
   must not repeat this work. Contextual proof remains independent. Forced
   audits keep their UTC-day boundaries and terminal-page errors. After an empty first
   page, continue at the next page before recording retries for the remainder.
   Forced 1m and native higher-timeframe candidate
   refreshes use best-effort stale reads so a successful partial sparse response can continue into
   gap repair. A terminal empty page, or a successful refresh which leaves an empty or unchanged
   open tail, applies a bounded per-surface retry delay; these expected background outcomes are
   DEBUG diagnostics, while required active reads and unexpected refresh failures remain loud. An
   overlap page that already covers the requested end is complete, not terminal-empty. Partial authoritative
   recovery stamps the unresolved remainder with a new retry time, and deferred exclusions remain
   compact timestamp intervals even for large historical gaps.
   Live 1m EMA reads (both remote-enabled and cache-only, including cached carry-forward and
   open-tail projection) are the deliberate exception for gaps already bounded by later
   authoritative candles: close EMAs retain non-persistent flat carry-forward continuity across
   bounded internal gaps, while `volume`, `qv`, `log_range`, and `forager_log_range` EMAs skip
   unverified internal gap rows rather than injecting synthetic zeros (verified `no_trades` gaps
   retain authoritative zeros). Every individual unverified internal gap must stay within
   `live.candles.max_active_candle_tail_gap_minutes`, and total unverified internal missing minutes
   must stay within 5% of the required span window (minimum 1 minute when span >= 3). The timestamps
   remain unresolved and retryable; delayed authoritative rows (including shared-cache disk
   repairs) replace the provisional values and invalidate affected EMA caches. This is approximate
   ranking continuity, not evidence that the missing rows were fetched. Synthetic replacement tracking follows the manager's live/replay
   clock so delayed authoritative rows invalidate provisional replay EMAs deterministically.
   Existing known-gap and refresh diagnostics expose repair state. Live orchestration derives
   ranking-input consumption from canonical gap state and emits activation/recovery transitions
   per symbol and metric without a second per-span provenance state machine or use counter.
   Open-ended tails use the separate bounded projection policy below.
   Refresh budgets count
   symbol/timeframe fetches, health scans are bounded and rotated across cycles, interleave each
   candidate's 1m and native 1h health surfaces,
   keep discovered-but-unfetched stale surfaces pending, and charge one token immediately before
   each actual fetch attempt rather than reserving tokens for a batch which may be cut short by
   the wall-time cap. The remaining wall time is divided across the remaining selected surfaces;
   a fast refresh leaves its unused share available to later work, while one slow sparse-history
   refresh cannot consume the entire cycle and starve the rest of the batch. A timed-out candidate
   surface receives a short in-memory retry delay so one blocked symbol cannot monopolize
   successive refresh cycles. Exhausting an assigned scheduler time share is an expected DEBUG
   yield; a timeout raised by the candle operation itself remains a warning.
   Candidate REST repair has an independent data-maintainer owner; successful ordinary
   planning, account admission, order intent, and exchange writes are not scheduling
   prerequisites. With a positive candle network budget, the owner checks at 15-second
   intervals and coalesces with executor-requested refreshes. An exhausted token bucket
   does not spawn a worker. Existing per-surface budgets, retry delays and full candidate
   cohorts remain authoritative. Shutdown cancels and drains its registered worker;
   an old owner's cancellation must not touch a replacement maintainer registry.
   Forager RMS reads the canonical completed 1m store with the Rust 20-span
   history requirement. It synthesizes flat closes for verified `no_trades` minutes with a
   contiguous seed close and for internal gaps that meet the shared
   [live EMA gap limits](../error_contract.md). Backtest preparation has a separate, configured internal
   gap tolerance (`backtest.gap_tolerance_ohlcvs_minutes`).
   Only when no complete window qualifies, and the newest exact minute is within the scope's
   age, live RMS calls the resolution ladder with `fill_internal_gaps`: exact and verified
   no-trade 1m rows are authoritative, every selected window must end on an authoritative 1m
   minute within its scope's age, and missing minutes before the newest exact minute come
   from complete 15m, then 1h, buckets expanded in memory. Remote coarse reads are spaced at
   most once per 15 minutes per symbol and timeframe (retained across symbol removals until TTL
   expiry under an LRU bound); between them the persisted native rows are reused, and coarse
   failures leave the exact series unchanged. A still-short series replays its newest
   authoritative-ending contiguous run best-effort with closed-form bias correction (see the
   [error contract](../error_contract.md)). Memos record the window's exact, 15m, 1h and bridged
   minutes and its lookback, so a degraded memo keeps history repair eligible, allows a
   remote-enabled caller to upgrade a cache-only observation at the same cutoff, is invalidated by
   canonical 1m updates (and by 15m/1h updates when short or coarse-supplemented), validates
   physical shard discovery before reusing degraded memos, and rebuilds rather than caching a
   stale pre-await snapshot if a concurrent 1m repair lands during coarse I/O.
   Forager ranking uses the newest complete authoritative-ending window that meets the gap limits
   and the candidate staleness allowance checked at the final cutoff. A cache-only ranking read can
   carry it to a later cutoff without loading the window again when the shared index, runtime
   tail and gap proofs show that no new minute is available.
   Current-scope cooldown requires a window through the latest completed minute—with a bounded
   20-second minute-rollover grace window after `:00` (and single-boundary read straddles) where
   the immediately preceding closed minute `end - 60s` remains acceptable while the newly closed 1m
   candle is in flight, extending the 1m lookback by one minute when active and failing closed once
   grace expires—and has its own cache namespace, even at the same cutoff. During rollover grace,
   `current` scope always tries the full resolution ladder at the newest endpoint `end` before
   falling back to `end - 60s`. Canonical candle appends and corrections invalidate both namespaces
   against memo cutoff so a late-arriving candle immediately replaces any rollover-grace memo, and
   when a grace observation is invalidated in-flight during a multi-symbol read at the same minute
   cutoff, live RMS collection performs one bounded cache-only re-read for the affected `current`
   scope under the final age allowance before final validation.
   RMS ranking history, coarse 15m/1h supplementation, and the ordinary 1m tail have independent
   scheduling under the candidate fetch budget. Each 1m history attempt uses a single page
   sized to the venue and persists through the canonical store without advancing
   the tail refresh clock; when 1m history remains incomplete or venue-bounded, optional background
   coarse supplementation uses at most one native 15m/1h REST page per token only from spare
   capacity after required-surface scans and startup readiness complete, so cache-only planning
   reads warmed coarse shards locally without delaying required 1m refreshes. Repair can fetch the missing price seed immediately
   preceding a verified no-trade run that overlaps the start of the window,
   even when the seed lies outside the window. With the background candidate maintainer enabled,
   approved forager candidates read RMS from that store without deep repair
   in the ordinary planning lane. Subsequent scans resume from persisted
   coverage across retries and restart.
   This acquisition work is never awaited by the protective lane. Completed-candle health reports
   whether missing minutes are currently refreshable separately
   from raw coverage. Verified internal `no_trades` continuity and unresolved known gaps whose retry
   cooldown is active do not spend background REST budget. This scheduler classification never
   turns an unresolved gap into tradable coverage: raw `coverage_ok` remains false, and a newly
   finalized suffix outside the deferred range remains refreshable. Adjacent missing ranges with
   different retry epochs remain separate, even when their reason matches, so fresh evidence never
   inherits an older range's retry cooldown. Refresh scheduling prioritizes
   never-attempted 1m fetches before native 1h backfills. Staleness targets count the
   ordinary 1m and required native 1h surfaces refreshed in the background. Historical
   RMS pages share the fetch budget without extending the freshness target. Coverage
   inspections keep long disk windows out of the runtime candle cache. Charge one
   candidate turn at its first REST request. A cache hit, reused poll or handled
   failure before REST costs no token but advances the startup sweep and rotation.
   Cancellation before a request and budget refusal keep the turn pending.
   No turn grants coverage. The manager reports
   each bounded page separately. A forward jump leaves the skipped range
   eligible and ends the contiguous checked prefix.
   Never infer an attempted range from the number of merged rows. The manager can
   defer checked native holes for five minutes for candidate reads. Apply the
   longer prefix delay above only to the part still preceding the earliest real
   row. On rejection, pace only the attempted pages for five minutes. If a real
   row exists, limit that wait to the prefix before it. Rejection never supports
   the longer delay. Candidate delays never gate held hourly reads. A stale tail probe that
   makes no progress can wait up to 15 minutes, bounded by the next hourly rollover
   for 1h. A rejected page can pace the candidate without establishing an empty
   result, coverage or native gap proof. Keep fresh tails on their staleness target and unprobed ranges eligible.
   KuCoin health, live reads and RMS repair require the same real neighbours and a
   single bounded page for contextual proof. Preserve the full proof window when
   only part of a gap is already verified. A due contextual repair uses its
   own clock even during a quiet tail wait or before ordinary retries run out.
   Offer untried proof pages first, then the least recently attempted page.
   Never infer no trades from a rejected row.
   Dense post-listing history which is shorter than the configured 1h
   warmup remains unavailable until enough real buckets exist; pre-listing hours are never
   synthesized. A zero OHLCV network budget disables candidate fetches even when entry slots are
   open.
   When enabled and supported by CCXT Pro, proven-final public 1m WebSocket rows for urgent symbols
   and flat forager candidates are persisted through the same canonical candle path as REST rows.
   Because CCXT may repeat a sliding cache, the first nonempty snapshot of each watcher session only primes
   provenance. A changed row may correct its existing canonical timestamp, but extending canonical
   history requires a fresh successor timestamp proving a trusted preceding bucket closed;
   processing time is not post-boundary transport provenance. The current in-progress minute is
   rejected, an existing canonical basis is required, and WebSocket silence and reconnect gaps remain
   missing. A later changed row for the same timestamp overwrites the candle and invalidates affected
   EMA state. WebSocket canonical reads, merge-before-write reads, and persistence verification
   propagate shard read failures, including failures masked by another legacy or primary source.
   Missing shards are distinct from unreadable history. Strict canonical reads refresh source
   discovery; strict merges read the actual write target under the fetch lock rather than trusting
   a cached directory listing. WebSocket shard persistence must be read-verified before the row is
   exposed to cache and EMA readers, including where an immutable legacy shard shadows primary storage. REST remains
   the complete fallback for startup basis, historical and internal gaps,
   prolonged silence, reconnect recovery, and a configured periodic integrity audit. Audits force a
   bounded REST overlap even while the persisted WebSocket tail is current; a successful REST
   omission alone does not disprove a validated WebSocket candle. Repeated stream or ingestion errors
   enter a bounded cooldown while REST continues, then retry automatically. The subscription
   reconciler remains alive when no side is in forager mode. The 300-subscription cap gives held
   positions and resting orders first priority, followed by other urgent symbols and approved
   candidates on sides using forager mode. A watched symbol keeps its subscription when it moves
   between these groups and remains selected. Removal requests the CCXT Pro unsubscribe while the
   watcher still owns its pending `watch_ohlcv` future, lets that watcher consume the transport's
   unsubscribe wake-up, and uses cancellation only as a bounded fallback. Restart cleanup awaits
   this owner-managed teardown before closing exchange clients. An internal restart request only
   unwinds to that cleanup owner; it does not pre-cancel maintainers and then cancel them again.
   Removed watchers remain in the owner task map until retirement returns, so cancellation cannot
   detach them from outer cleanup. Restart cleanup then closes the manager's archive HTTP session
   and unregisters its process-exit hook, releasing any held fetch locks, so the retired manager
   and its caches can be collected before the replacement bot is constructed.
   Bulk and singleton unsubscribe calls, the graceful watcher wait, and the post-cancellation wait
   all use hard deadlines which do not await cancellation-resistant connector work. An uncooperative
   unsubscribe task is cancelled, retained for exception consumption, and abandoned without
   blocking teardown. A cancellation-resistant watcher is likewise abandoned without
   blocking reconciliation and remains marked retiring until it actually terminates, preventing
   it from resuming ingestion beside its replacement.
   A forced native higher-timeframe refresh bypasses in-memory range and complete-disk
   short-circuits so a partial cached range cannot consume budget without retrying the exchange.
   Fresh remote rows overwrite matching disk rows, but partial remote results retain any existing
   disk coverage without entering the reusable range or EMA caches. Affected higher-timeframe EMA
   cache entries are invalidated by changes to processed history. Higher-timeframe EMAs require
   full coverage of their required one-span window; an older optional bootstrap prefix is separate.

   A flat symbol selected by forager remains eligible for symbol-scoped required-EMA degradation
   even while one of its entry orders is resting. The unavailable symbol is sent to Rust as
   nontradable for that planning cycle, which removes its ideal orders and lets normal
   reconciliation cancel the resting entry. An open order alone must not promote a flat,
   dynamically selected symbol into the account-fatal required-input path. This degradation is
   side-aware: every normal side must be dynamically forager-selected; fixed or explicitly normal
   sides retain their strict readiness contract. A side disabled by zero entry capacity is not an
   implicit normal side merely because the symbol is active on the opposite side. Strategy EMA
   maps and Rust's `tradable` flag are
   nevertheless symbol-scoped: once every normal side is proven dynamically managed, any missing
   required strategy EMA degrades the whole flat symbol rather than fabricating a partial bundle.
   Missing forager ranking features remain side-scoped because their affected side is authoritative
   and carried separately from strategy EMA maps. They remain conditional diagnostics, rather than
   symbol-wide EMA-unavailable state, until Rust reports that ranking was required for that side.
   Dynamic-management eligibility is retained in
   memory independently of side-scoped cancellation permission when Rust's symbol-level
   nontradable result changes both sides to the configured manual stop mode. This lets the next
   identical missing-ranking cycle remain degraded without authorizing cancellation of an
   unaffected side's resting entry; an explicit operator `manual` or ordinary `tp_only` override
   still revokes the retained eligibility. Reconciliation preserves only the affected side's
   proven forager entry cancellation, identified by exchange or client order ID. Every entry
   observed while the side is fully managed is bot-owned under the live ownership contract, even
   if the user originally submitted it. Authorization survives EMA recovery and is rederived on
   later cycles only while the same order ID remains, so a rejected or ambiguous first
   cancellation is retried. Orders which first appear after the side enters `manual` or ordinary
   `tp_only` are not authorized by matching symbol/side, price, or quantity. It does not weaken
   manual ownership for other sides, closes, or creations.
   Eligibility does not depend on prior membership in `active_symbols`: Rust evaluates the flat
   forager universe before selecting active coins. A temporary bot-managed entry override such as
   HSL `graceful_stop`, `panic`, or `tp_only_with_active_entry_cancellation` retains this
   degradation/cancellation behavior; `manual` and ordinary `tp_only` continue to protect
   operator-owned entries. Held positions
   retain their stricter readiness contract.
9. WEEX live warmups use exchange-specific hybrid pagination: bounded 100-row historical windows
   followed by the recent endpoint only when its 999 finalized-row tail covers the remainder. This
   supports deep-enough 1m and 1h live EMA, trailing, and HSL restart windows without enabling WEEX
   bulk backtest-data download.
10. Native higher-timeframe EMAs require full coverage of their required one-span window on every
    exchange; an optional older bootstrap prefix may be shorter. WEEX additionally requires exact
    aligned coverage for the required 1m EMA window because its recent endpoint
    silently tail-anchors responses. HSL restart and live trailing restart reconstruction may fetch
    1m candles first, then cover only the older leading prefix with 5m, 15m, and 1h candles. The
    finest available source wins and source counts remain visible. Normally only coarse buckets
    ending at or before the first available 1m candle are eligible. One coarse bucket may straddle
    that boundary when every overlapping exact 1m minute is already present; only synthetic rows
    before the precision boundary are eligible, while exact 1m rows retain precedence. The missing
    prefix is expanded separately, ending at the first exact candle's open clamped to the normalized
    coarse range. Full-bucket and boundary expansion share finite-value checks, reversed-extrema
    normalization and endpoint clamping. Coarse extrema outside
    the complete overlap and already-selected finer rows' ranges must belong to the missing prefix
    and are preserved in its remaining synthetic rows. Extrema already present in finer rows are
    not moved backward; whether they also occurred in the missing prefix is unknown. Coarse volume
    retains its proportional approximation. This bridges retention-boundary seams without allowing
    coarse data to conceal an internal exact-era gap.

    Trailing uses available finalized rows under the [live fallback contract](../error_contract.md).
    The first whole minute after the anchor remains the reset boundary. The
    deterministic expansion may clip the beginning of a coarse bucket there but never emits an
    earlier timestamp. Coarse OHLC preserves the old prefix's highs and lows, while the dependent
    `min_since_max` and `max_since_min` values are explicitly approximate because a higher-timeframe
    candle cannot prove whether its high or low occurred first. A window with no exact 1m
    suffix can still supply approximate extrema.
11. Quote-volume EMA is derived from normalized CCXT base volume and typical price
    (`base_volume * (high + low + close) / 3`). It is an approximation when an exchange, including
    WEEX, does not expose raw quote turnover through unified OHLCV.
12. Persisting an authoritative 1m row trims that timestamp from any stale
    `known_gaps` range, splitting partially covered ranges while preserving the
    retained retry metadata. Hyperliquid may publish authoritative flat,
    zero-volume candles after an initially sparse recent response. Recent
    bounded tail-sized Hyperliquid gaps therefore retry on a time-spaced schedule
    rather than exhausting the ordinary retry count in consecutive live cycles.
    Large missing-basis ranges retain the ordinary persistent-gap schedule. The
    known-gap retry decision runs before refresh, ordinary present, tail-completion,
    and targeted gap fetches so a deferred tail cannot consume REST calls through
    an earlier path. Explicit `refresh(force_overlap=True)` integrity audits fetch the full bounded
    overlap even with a current tail or deferred internal gaps. They still honor transport cooldown.
    A failed retry of a persistent recent gap retains the persistent retry
    cadence, and all retry metadata uses the manager's active live/replay clock.
    Missing rows remain unavailable to ordinary candle consumers until an authoritative row
    arrives. Live 1m EMA reads (both remote-enabled and cache-only, including cached forager
    carry-forward) tolerate later-bracketed unverified internal gaps when every individual gap is
    no wider than `live.candles.max_active_candle_tail_gap_minutes` and total unverified internal
    missing minutes stay within 5% of the required span window (minimum 1 minute when span >= 3).
    Close EMAs retain flat carry-forward continuity across those bounded gaps, while `volume`,
    `qv`, `log_range`, and `forager_log_range` EMAs skip unverified internal gap rows instead of
    injecting synthetic zeros (verified `no_trades` gaps retain authoritative zero volume and zero
    log-range). Windows exceeding the per-gap cap, the 5% total missing cap, or tail staleness
    fail closed (`NaN`).
    Complete rows in the supplied EMA window remain
    authoritative even if stale known-gap metadata still names their timestamps. Recording or
    extending a 1m gap invalidates cached 1m EMA and open-tail projection values. An overlap refresh
    which retries a due gap
    stamps every unresolved remainder before later repair stages run, preventing a
    second attempt in the same request. Historical pagination flushes deferred
    partial-page index writes before propagating terminal-empty failure.
    Historical 1m reads retain loaded and successfully persisted archive and REST rows for
    the result and its gap scan, even when RAM and disk retention evict them during the read.
    Gap normalization also preserves proof-specific subranges: verified terminal
    reasons never expand into adjacent retryable minutes, and an overlap gives
    terminal evidence authority only over the timestamps it actually covers.
    Repeated terminal empty-page failures and successful refreshes which make no
    open-tail progress for a forager candle surface use a bounded in-memory retry
    delay without converting missing data into candles. Expected background
    sparse-tail outcomes are DEBUG diagnostics; unexpected failures remain loud.
    A partial authoritative response similarly defers and excludes its unresolved
    remainder until the next eligible retry.
13. Open-tail projection requests only the metrics its caller may consume.
    Forager projection requests close EMAs only; quote-volume and log-range
    ranking inputs continue to come from current or bounded cached real candles.
    Identical projections within one finalized bucket reuse a bounded in-memory
    result keyed by the cached-tail timestamp, requested spans, and projection
    horizon. The key also includes the content-bearing index state and the actual
    shard file identities for the requested window. An atomic shard replacement
    invalidates stale projections even if its index commit fails. Candle content,
    synthetic provenance, or known-gap coverage changes invalidate local entries.
    A metadata-only refresh retains an unchanged shard and its projection.
    Compatible current and bounded cache-only EMA spans share one candle-window
    load per metric policy. Cache-only coverage is validated independently per
    span, preserving complete shorter spans when a longer requested window is
    incomplete. Complete windows use a vectorized continuity check instead of
    rebuilding every unchanged real row in Python.
    Latest-value EMA calculations use a scalar recurrence rather than allocating
    a full output series. For strategy log-range EMAs, Rust can advance the
    numerator and denominator over 16 or more samples after window validation
    and synthetic masking. Shorter updates and source-only runs use the same
    recurrence in Python. Full EMA series remain available to callers that need
    every intermediate value. Live provisional internal-gap tolerance is separate from the
    simulation-only backtest gap tolerance.
14. KuCoin omits kline buckets with no ticks. For native timeframes above 1m, gaps bounded by real
    candles in the same successful payload, absent from that raw payload, and no wider than the
    fixed 120-minute live connector policy are materialized as flat zero-volume candles before
    persistence. The simulation-only `backtest.gap_tolerance_ohlcvs_minutes` setting remains owned
    by historical data preparation and does not alter live readiness. A bucket present in the raw
    payload but rejected by candle validation is a
    continuity barrier: it and later omitted buckets remain unavailable until another accepted real
    candle establishes the close. A rejected row whose timestamp cannot be identified disables
    synthesis for that payload page and evicts cached placeholders between the page's accepted
    bounds. If fewer than two accepted timestamps exist, the remaining requested range is treated as
    unavailable. Expansion is bounded to the requested range, and a later real exchange candle
    always overwrites a persisted synthetic bucket. If a later payload contains a rejected real row
    at a cached sparse-placeholder timestamp, the placeholder is evicted so the bucket becomes
    unavailable and the timeframe index bounds are recomputed from the remaining shards. Leading,
    trailing, failed-fetch, oversized, and unproven between-page gaps remain unavailable. For 1m
    gaps initially classified as `auto_detected` or `fetch_failed`, a targeted retry may expand to
    the nearest cached real candle on each side as soon as those boundaries are available; this
    proof does not wait for the ordinary retry count to become persistent. Only when one successful
    raw payload returns both boundaries while omitting the intervening timestamps may that exact
    range be promoted to verified `no_trades` continuity. Empty, one-sided, terminal, or rejected
    payloads do not prove the gap and start a separate five-minute contextual-proof cooldown. A
    contiguous missing span may be covered by multiple adjacent retry records; verification requires
    complete metadata coverage and every unverified fragment's contextual retry to be due. Verified
    no-trade fragments may share the proof window, but terminal and uncovered fragments cannot.
    Ordinary historical repair recognizes the union of deferred records without merging their
    independent retry clocks or refetching the surrounding cached history. Coverage uses one sorted
    metadata snapshot per check. Live present and historical scans index overlapping
    records without merging their retry clocks, and rebuild the read index when canonical
    metadata changes locally or through a shared-cache writer. Contextual proof is scheduled only when both real bounds and the
    overlap fit one request page; wider gaps remain unavailable under ordinary retry policy. Ordinary
    missing-range retries retain their existing independent schedule.
15. Urgent active-candle refresh records and reports incomplete symbol coverage but does not itself
    gate the whole planner cycle. Canonical EMA consumers determine symbol/order-class readiness;
    unavailable values remain absent, never neutralized. Account surfaces and fresh market
    snapshots retain their separate execution barriers.
16. A `NaN` returned by a completed-candle EMA API represents an empty or incomplete EMA window.
    The live consumer may recover it only through the explicitly bounded open-tail projection or
    carry-forward policies above; without such a recovery, it becomes symbol- or action-scoped
    unavailability. It is never passed to Rust or replaced by an unbounded or fabricated value.
    Positive or negative infinity is not an availability sentinel and remains a fatal invalid
    calculation result before any fallback.

Cache paths use `to_standard_exchange_name()` rather than raw CCXT identifiers such as
`binanceusdm` or `kucoinfutures`.

## Source-resolution reads for HSL

`get_candles(standardize=False)` retains normal source acquisition and caching but
returns sparse source rows without the 1m gap-standardization or outside-range
price seed. The 1m returned array is detached from the mutable cache. Native coarse
cache reads remain native even with no exchange object; they must not relabel 1m
rows as 5m/15m/1h. Existing callers retain standardization by default.

The staged `live.hsl_candles.CandleSourceReader.acquire` reader requests supported
1m/5m/15m/1h sources over the full estimator window. A real 1m close at the inclusive
left edge belongs to the window although its source bucket opened one minute earlier.
Rust rejects earlier closes and coarse buckets straddling the boundary, selects the
finest available source, and applies estimator-local gap carrying. Manager-persisted
verified no-trade observations remain usable under the existing cache contract.

Each source read has a caller-supplied deadline which does not await resistant
cancellation. Expected exchange/transport/read failures retain type-only diagnostics
and attempt a bounded cache-only read; independent resolutions survive. The caller
reuses one `CandleSourceReader` per manager across scopes and cycles. It retains
unfinished reads, refuses another read of the same symbol/timeframe/source kind,
and caps total pending reads (eight by default, configurable on construction).
A timed-out coroutine's return value is never consumed or allowed to extend its
read deadline. Cache fallback is a separate fresh observation: it may include
canonical cache updates completed meanwhile, including an update from the timed-out
fetch. Rows are copied and stamped at that actual cache capture time. There is no
shared atomic cutoff across resolutions; Rust rejects sources unavailable at the
chosen evaluation time, and the eventual runtime caller owns final snapshot
revalidation. Freezing a pre-fetch cache is not required. Pending-read count is
diagnostic; it never supplies a trading decision.

Invalid producer shapes, programming errors and cancellation propagate. Acquisition
wrappers are cancelled and awaited; underlying cancellation-resistant reads remain
tracked within the fixed capacity until completion. Late exceptions are consumed;
unexpected late programming failures surface on the next owner input poll or
acquisition, even when the symbol has left the cohort. No source projection is
written into factual caches. The caller owns
background scheduling and coherent current-state capture; this staged reader alone
does not activate hsl trading.

HSL owns an immutable packed copy of each resolution's timestamps and OHLC
components, with one observation clock per nonempty tape. A busy cache read
can retain that tape with its original clock. Source batches may retain a native
copy for repeated evaluations. Replacing a source batch replaces that native copy.
The copy contains no projected window or trading permission: every projection
reapplies its exact lookback bounds and current exchange/UTC observation offset,
and every risk evaluation still consumes current account and mark facts.

## Physical gap evidence and cache health

An internal hole in canonical candle rows is unknown even when gap metadata is
absent. Only an explicit `no_trades` record proves omitted trading activity;
partial proof covers only its recorded minutes. Ordinary reads and EMA consumers
leave other physical internal holes unavailable. Explicit provisional continuity
still uses the complete physical outage width, including real bounds outside a
narrower query. KuCoin source rows rejected by validation cannot prove no-trade
omission between their accepted neighbours.

Returned runtime synthetic rows are tracked for replacement and diagnostics;
that tracking count does not assert that those rows were persisted. Periodic
`scope=warmup_cache` reports count candle surfaces by timeframe (`unhealthy_tf`),
including background candidates. They are distinct from current account/order
readiness, active-position trailing availability, and action blockers.

## Live acquisition deadlines

Ordinary live EMA preparation shares a ten-second remote acquisition budget across
all symbols and metric families. Warmup shares ten seconds per timeframe pass,
or 45 seconds for a background warmup pass. Child tasks inherit the caller's
monotonic deadline; nested scopes cannot renew it. Network requests, request
spacing/backoff (including contended spacing-lock acquisition), pagination,
archive session/connect/read I/O, and fetch-lock waits honor the remaining budget.
Archive prefetch stops scheduling new batches at expiry, drains cancelled children,
and flushes already completed days so they remain usable after restart.
Expired acquisition raises `TimeoutError` through existing per-input availability
handling. Complete cache reads remain available after expiry; a missing member
stays in the planning cohort with explicit missing inputs for Rust's consumer and
ranking policy. No neutral value, partial ranking universe, or candle is invented.

Hourly warmup gives held consumers first access to one shared deadline. A slow
read can use all remaining remote time. Local reads remain available after expiry.
Ordinary preparation rotates the first held hourly consumer between bundles so
later symbols get a turn even when warmup stalls. This in-memory scheduling offset
can reset at restart and grants no input readiness.

Pages persisted before timeout remain useful to later reads. File-lock acquisition
and release are nonblocking operations in the owning task, with no worker-thread
handoff that can complete acquisition after cancellation. Historical callers keep
their existing unbounded acquisition policy unless they explicitly install a budget.
Protective HSL scheduling retains its independent current-fact requirements.
A contended candle index write lock (verified contention at lock acquisition via `AlreadyLocked`
or `EAGAIN`/`EWOULDBLOCK`, inspecting wrapped OS causes) does not block the event loop or crash
live callers: synchronous `_save_index` skips the cache-index write immediately, emits a bounded
structured `cache.flush.completed` (`candle_index_write_contended`) warning event and throttled
warning, while the lock holder retains its atomic write and already-persisted `.npy` shards remain
independently discoverable and safely merged at their canonical shard path under the fetch lock.
Non-contention OS errors (such as wrapped `EIO`) and write-body failures still propagate and clean
up staged temporary files.
Fetch-lock backoff applies only to acquiring that lock. Errors in the protected operation
propagate after its fetch lock is released.
Fetch-lock files persist across release and restart. The OS releases ownership on process
exit. Removing a lock file while another process has it open lets a third process lock a
different inode for the same symbol. Apply this rule to every writer sharing the directory.

Under the 1m fetch lock, ordinary live refresh, tail completion and the final
page of a long read may share a successful empty poll for less than 2,000 ms
on the manager clock. Keep one volatile result per symbol. Require the same
latest finalized endpoint and a requested range wholly within the checked
range. Page limits bound the evidence. A valid forming-only response or a
short intentional overlap repeating the last row can complete an empty tail
after persisting corrections. Rejected rows, unprobed suffixes, other stalls,
failures and cancellation cannot establish reuse. Strict reads, forced refresh
or gap repair, urgent symbols, boundary polls and overlap audits bypass it.
A hit neither extends the interval nor advances a checkpoint, retry count or
coverage. Keep older repair work eligible. Within one read, share retry accounting
across overlap refresh, tail completion and targeted repair. Count an
unresolved minute once, including gaps already recorded between KuCoin
pages. A forward cursor jump ends the checked prefix. Count the requested
pages on both sides without charging the skipped interval. Count the
attempted part of a bounded hole even when it has only
partial retry history or the response contains only the preceding candle.
Short targeted repairs can extend an existing unverified record only within
the same unresolved gap, including at the window boundary. Check each remainder
after persistence. A deferred prefix still counts as history, but only requested,
due minutes can be charged. A wholly unrecorded gap stays eligible for late
publication without starting a persistent retry clock.
An invalid, duplicate or stale response still counts as a repair attempt
within its page bounds. It cannot certify an empty poll, advance an
empty-refresh checkpoint or defer an unrequested suffix. Never infer
no-trade proof from an empty poll.

An empty REST refresh stages its final refresh-time checkpoint on a bounded worker.
The worker writes only a temporary file. The owning task publishes under the index
lock with tiny bounded async retries on brief lock contention after checking both the disk
revision and the in-memory index, whose serialized content identity reuses the
owned gap serialization. Refresh peers and restarts read the published
`last_refresh_ms`, so every uncontended empty refresh still publishes it. Cancellation discards the staged file, a competing update
remains authoritative and skips publication cleanly, and sustained lock contention skips with a
throttled `index_write_contended` warning rather than crashing the refresh. Gap repair
and shard writes use their existing persistence paths.

Trailing reconstruction excludes the anchor minute. A live last price can seed the
window before the first eligible candle finalizes. Do not project across a missing
reset boundary. Report gaps, use available finalized rows and continue repair.
Without either rows or a live price, the affected side is unavailable.

## Live EMA preparation pacing

Live urgent 1m reads with a regular refresh TTL can poll for a single missing newly finalized
candle two seconds after the minute boundary, even when the previous REST checkpoint is within the
TTL. A canonical WebSocket candle is available as soon as it is verified and persisted. Concurrent
boundary polls recheck the checkpoint under the fetch lock. A completed poll with no new candle
returns to the regular retry policy. Cache-only reads and older gaps retain their existing policy.

Live EMA preparation keeps serial symbol loading when candle fetch pacing is positive and parallel
loading when it is zero. After urgent active-minute refresh, paced preparation gives each held
hourly consumer in rotation at most one page for its missing native tail before per-symbol
history and ranking work. Lock waits, pacing and transport share the original bundle deadline.
One slow request can exhaust it. A failed first turn leaves retries to the ordinary
held reader after the other turns. While budget remains, that attempt alone cannot
start the overlapping-range failure cooldown. Global backoff still applies immediately.
At consumption the native reader revalidates shared file identities. Exclude the attempted suffix from deeper repair unless the hour window or
local generation changed. Check minute preview eligibility after the current close read. Both stages count
as one symbol for timing. Serial preparation yields without adding a delay between symbols.

Concurrent reads, including startup warmup, share one manager's CCXT OHLCV pacing.
Acquire any configured request slot before spacing starts on the monotonic clock.
Recheck global backoff after queue and spacing waits, even without a concurrency cap.
Keep paced starts separated when a backoff ends. Only the request slot is held during
transport, so responses can overlap. Zero spacing still honors backoff and the slot limit.
Waiting consumes the caller's existing remote budget.
See [EMA preparation timings](live_events/market_data.md#ema-preparation-timings) for structured attribution.

An optional one-minute log-range EMA read for a cache-only symbol can serve forager
ranking when its primary batch produced every ranking span. Both consumers
then request the same finalized window and policy. The strategy's required read is
independent. Overlapping required spans, incomplete batches, and projected or
fallback results continue through their existing consumer paths.

## Parsed disk-row reuse

A manager may retain immutable parsed source rows for up to 256 shard selections and
8 MiB of row arrays. Requests selecting the same ordered whole shards with the same
legacy/primary precedence can reuse those rows across candle windows. Each consumer
still slices and validates its own requested window. Every reuse rechecks the selected
source paths and index using file identity, size, modification time and change time,
including atomic replacements and in-place corrections whose modification time is
restored. Failed/empty shard
reads and changes during parsing are not certified. For a legacy/primary overlay,
every constituent must return nonempty rows before the merged result is certified;
a surviving source cannot mask a failed or empty constituent. Strict audits always
read the source again. Native Windows bypasses parsed-row reuse because its stat
ctime currently reports creation time, which cannot detect same-size in-place
corrections with restored mtime. Ordinary disk reads remain authoritative there.
Clearing the cache or restarting reconstructs identical rows.

When window selections differ, non-strict range reads may reuse individual
nonempty, decoded one-dimensional candle shards in a separate per-manager LRU
of at most 256 paths and 8 MiB of row arrays. Each hit opens the source and
checks its file identity. A new entry is retained only if the path still
identifies the file after decoding. Failed, empty, or changed reads do not
produce entries. Strict reads, legacy format conversion, and Windows keep
their usual disk read paths.

Canonical one-dimensional candle NPY reads may reuse up to 128 validated headers,
keyed by the complete header bytes and format version read on that call. Each
header is bounded to NumPy's default 10,000-byte limit. The header cache still
reads and validates the payload on every decode. Other NPY shapes/dtypes/formats
retain NumPy's loader and its no-pickle policy. This metadata cache does not
certify any source rows.

Only factual source rows are cached. Mutable consumer arrays and the one-minute
memory cache never alias retained immutable rows. One-minute reads still merge
against the current memory state. An identical sorted subset can return a detached
copy. If an entire incoming timestamp window is contiguous in the existing array,
the merge can replace that slice in a detached copy. Both retain the existing
last-write-wins behavior. Disk merges return the requested history in a detached query buffer
and keep only the configured newest rows in the persistent one-minute RAM cache. Projections,
synthetic gaps, EMA values and trading
permissions are not part of this cache.

## Historical gap range views

JSON-loaded and newly persisted gap lists own a single lazily built interval view.
The view indexes only factual interval bounds, preserves source record order,
and invalidates on list/record mutations or shared index replacement. It lives
with its metadata cohort; no per-window views accumulate. Injected unowned lists
retain conservative full-scan behavior instead of assuming identity/length proves
unchanged content.

Index files use compact JSON separators. A complete canonical gap record omits
`last_retry_at` when it equals `added_at` and `last_contextual_retry_at` when it is
`0`. Loading restores omitted defaults, so a legacy record that already matches this
shape may be rewritten in it; every other record is written unchanged. Readers that
apply the existing defaults read either form identically. An owned gap list reuses
its serialized form until a list or record mutation changes its revision;
unowned lists are serialized on every write.

The manager packs newly loaded or merged lists of at least 256 complete,
ordered, disjoint rows into signed 64-bit columns with shared reason strings.
This private representation is independent of disk compression. Overlap reads
bisect both monotone endpoint columns and retain inclusive record bounds.
Direct mutable access permanently restores tracked rows for that container.
Noncanonical, overlapping, out-of-order and out-of-range data keep the
existing tracked representation. Injected lists retain full-scan behavior.

A regular `.compress-known-gaps` marker in the OHLCV root at manager startup
opts writers into [gap compression](../../live.md#optional-candle-index-compression).
For a compact gap array of 64 KiB through 16 MiB, use zlib level 1 and base64
only if the resulting JSON string is smaller. Store that string in the metadata
mapping's `known_gaps` field and wrap the mapping as
`"meta": ["candle-gaps-zlib-v1", {...}]`. The tagged pair prevents an older
manager from interpreting a string as missing gap evidence. All other fields
and the single-file commit protocol are unchanged. Cache only the latest
serialization per owned list, keyed by revision and compression mode.
The same representation drives empty-refresh supersede checks.

Every updated manager reads either representation without needing the marker.
Decode before setting defaults, interpreting coverage or repairing files.
Reject unknown envelopes, incomplete or trailing streams, decoded content
over 16 MiB and non-array payloads. A tagged decoding error propagates from
the manager and prevents automatic repair by the candle doctor. Offline
expansion holds the index lock and fsyncs a temporary file before replacement.

Recent-range checks and projection signatures select overlapping records before
normalizing metadata. Owned records with a complete canonical scalar shape can
reuse that validation while the metadata revision still matches. Legacy defaults
are evaluated at read time, returned enhanced records remain detached, and retry
eligibility is always computed from current clocks. Unknown-gap coverage retains
full missing interval widths and excludes
synthetic candles when determining real coverage. A window without unknown gaps
skips copying/sorting the retained candle history. This optimization neither
deletes stale historical gaps nor changes fetch, synthesis, retry or trading policy.
Full metadata reads still scale with total history, as does gap serialization
after a gap mutation or for an unowned list.
Completed-candle health computes aggregate known-gap counts from current metadata and retry
clocks. The detailed gap summary includes per-gap rows.
Provisional candle reads build their width-sensitive gap mask directly from current metadata
and physical cache holes.

Deferred-prefix and range-splitting queries, candle read-cohort indexes, and health
coverage masks select overlapping factual records before enhancing retry metadata.
Building a read-cohort gap index selects records from the same freshly checked shard
index used to identify the metadata. The existing checks after asynchronous work still
observe external index replacement and missing canonical shards.
Nonoverlapping row ingestion and disjoint forced range clears skip full gap
normalization on owned indexes. A forced clear removes whole overlapping records,
while authoritative row ingestion trims only covered minutes. Ordered, disjoint
minute ranges coalesce in one pass only when reason and all retry metadata agree.
Overlaps, out-of-order inputs and sub-minute separations retain the boundary sweep
and terminal proof precedence.
Selections retain complete outage bounds and the existing owned-record revision,
external-index replacement and conservative unowned-list behavior. No retry or
trading permission is cached, and payload/index durability ordering is unchanged.

The present-candle refresh decision reads the last refresh and last finalized
timestamps from one checked index. Final candle gap classification shares one
index between metadata and physical-hole checks. Each historical missing-span
pass and each synchronous present gap fetch decision use one checked gap index.
Batched one-minute EMA spans share one newly checked index after fetching candles
and retain each span's coverage bounds. Each physical-hole check still reads
proof over the full hole.

Unknown-gap coverage checks build one contiguous timestamp index after copying,
sorting and excluding provisional synthetic candles. All gap slices in that
synchronous cohort share the index, avoiding NumPy's repeated materialization of
the strided structured-array timestamp field. The index is never retained across
calls: corrections, RAM eviction/replacement and synthetic-set changes remain
visible immediately. Full outage widths and candle/EMA policies are unchanged.

## Ordinary market EMA initialization and continuation

Ordinary price, quote/base volume and log-range indicators use floating sample spans. For a new
indicator, normalize exponential weights over at most `ceil(2 * span)` available completed samples:
`numerator = value + decay * numerator`, `denominator = 1 + decay * denominator`, then finalize
`ema = numerator / denominator`. Here `alpha = min(1, 2 / (span + 1))` and `decay = 1 - alpha`.
Prefer one span of history; two spans are a bootstrap cap, never a universal readiness requirement.
Existing strict one-span coverage rules and scoped missing-data policies still apply. A missing
optional older prefix must not become fabricated candles. Bootstrap uses the available contiguous
completed suffix, subject to those policies.

After bootstrap, retain only the finalized value as arithmetic state and advance each new completed
sample once with `ema = decay * previous_ema + alpha * value`. Do not continue the normalized-weight
bootstrap denominator into ordinary operation. Full-series APIs normalize their initial bounded
prefix and then use the same ordinary recurrence. Latest scalar bootstrap helpers fold their
bounded suffix without allocating an output series.

Live cache TTL controls candle refresh, not EMA age or repeated consumption. The same completed
source prefix and end timestamp reuse the finalized value. Appended completed rows advance only
the new suffix; changed/removed processed rows invalidate affected cached values, including
canonical corrections older than the retained bootstrap window. A changed span/timeframe has a
separate initializer. Quote and unknown-tail projections use a temporary copy and cannot advance
committed state. Cache loss or restart uses the available completed bootstrap window; equality to
an unknown infinite past is neither required nor claimed.

On same-minute replans the batched reader still loads candles and checks coverage for each
requested span. When the complete 1m window matches the retained rows and end time exactly,
it can return the finite scalar without rebuilding arrays. This requires known, empty synthesis
metadata and any required bias state. Corrections invalidate affected history as usual. The
planner evaluates cache-only Forager readiness, projections and fallback deadlines on each
new pass. No strategy bundle, account receipt, quote or order permission travels with the scalar.

CPU backtests initialize each coin at its first usable planning boundary, after the global warmup
and requested-start guards and once the coin is tradeable. Selection and order construction run
after that initializer. Bootstrap includes completed candle `k` and its preceding bounded warmup,
never `k + 1`. Newly eligible coins can use a shorter available prefix. Subsequent candles advance
once. Native GPU replay follows the same boundary. Hourly range indicators include only completed
hour buckets, retain their hourly alpha and advance on hour boundaries rather than every minute.

For example, span `3` and completed values `[2, 4]` initialize to `10/3`; the next completed value
`8` advances to `17/3`. Continuing normalized weights would instead produce `6`, which is a distinct
formula. This policy does not change deliberate HSL zero initialization, realized-loss memory,
risk-history/refold contracts or the existing exposure RMS model.

- Strategy `log_range` EMAs (`metric_key="log_range"`) are an explicit exception to ordinary
  scalar continuation: they retain bias-corrected `(num, den)` state in `_ema_bias_state` (updated
  with `alpha * value + (1 - alpha) * num` and `alpha + (1 - alpha) * den`, and invalidated
  alongside `_ema_cache` on candle replacement). Forager `log_range` EMAs stay isolated under
  `metric_key="forager_log_range"` and continue using the ordinary normalized-bootstrap-then-scalar
  recurrence above.

## Failure Semantics And Risks

1. Cache path mismatch by exchange naming.
2. REST and WebSocket candles require a timestamp aligned to the requested timeframe, explicit
   non-negative volume, finite positive OHLC values, `low <= high`, and finite storage values.
   When `open` or `close` sits slightly outside `[low, high]` within a 5% relative sanity bound
   (e.g., venues setting `open[t] = close[t-1]` while computing `high`/`low` from intra-minute
   trades), `sanitize_ohlc_envelope` expands `high = max(o, h, c)` and `low = min(o, l, c)` while
   leaving `open`, `close`, and `base_volume` untouched and emitting a throttled repair counter.
   Inverted bounds (`low > high`), gross envelope distortion (`> 5%`), non-positive prices, or
   negative volume are hard-dropped. Rejected buckets cannot prove a KuCoin no-trade interval and
   can invalidate earlier sparse proof.
3. Exhausted REST transport retries defer overlapping requests for the same symbol and timeframe
   for 15 seconds. The fetch lock protects the cooldown check and update across refresh, repair
   and EMA reads. Durable successful pages remain available. Typed rate limits and request-local
   Retry-After hints apply manager-wide backpressure, including when an acquisition deadline expires.
   The manager caps the Retry-After hint at 60 seconds. The background candidate scheduler also
   cools down the affected surface on typed fetch failures.
4. Persistent lock or stale data artifacts.
5. Stale known-gap metadata should guide retries but must expire; the current default retry horizon is 7 days.
   Recently missing bounded Hyperliquid tail rows use a shorter, time-spaced live
   retry policy because the venue may publish an authoritative no-trade row later.
6. Forager ranking drift if projected open-tail EMA values are accidentally cached or reused after
   late real candles arrive.
7. Forager ranking bias if unknown stale candidate tails are converted into zero quote-volume or
   zero log-range instead of carrying forward the latest known ranking EMA within policy.

## Validation

1. Gap fill behavior and continuity.
2. Replacement/invalidation behavior when real data arrives.
3. Pagination boundary correctness per exchange.
   WEEX validation must cover both 1m and 1h ranges that cross the recent/history boundary and
   assert that every historical request spans no more than 100 aligned candles.
4. Backtest/live parity for live tail-gap EMA projection behavior.
5. Binance archive threshold, publication-lag, checksum, source-order, non-overwrite, and CCXT
   fallback behavior, including public unauthenticated download smokes.
6. Hostile remote-fetch diagnostics are redacted at the manager callback boundary and remain
   redacted after repeated sanitization by direct consumers. Concurrent archive requests preserve
   correlation through URL hashes rather than raw URLs.
7. Hostile local-storage failures retain bounded exception classification without exception values
   while preserving the original cache, migration, lock, and fallback outcomes.
8. Hostile live lifecycle failures retain bounded exception classification without exception values
   or traceback text while preserving completed-close fallback, warmup, cancellation, lock retry,
   refresh scheduling, readiness, and return behavior.
9. Hostile live health and trailing failures retain bounded exception classification without
   exception values while preserving fallback values, affected symbol/position-side unavailability,
   trailing deferral, readiness results, and unaffected consumers.
10. Check actual CCXT starts during concurrent warmup, slot contention, new and extended
    rate-limit backoff, queued timeout and cancellation, and zero-spacing overlap.

## Key Code

- `src/candlestick_manager.py`
- `src/binance_ohlcv_archive.py`
- `src/hlcv_preparation.py`
- `src/tools/verify_hlcvs_data.py`
- `exchange_integrations.md`
