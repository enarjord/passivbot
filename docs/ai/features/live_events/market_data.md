# Market Data, Candle, And EMA Events

Topic file for [structured live events](../live_events.md). The envelope, payload budget,
redaction, and validation rules there apply to every event below.

## Hourly EMA preview

`ema.fallback_used` includes `held_hour_rollups` when held hourly log-range inputs
use completed minutes. It reports source, reason, symbol count and up to 12 samples
of symbol, hour open, milliseconds since completion and consecutive uses in that hour.

## Candle Persistence Observer Diagnostics

Candle disk-load and persisted-batch observer diagnostics retain only their code-owned stage, a
bounded exception type, and stable control-flow action: `return_from_cache_load_observer`,
`continue_to_cache_flush_observer`, `return_from_persist_observer`, or
`return_from_cache_flush_observer`. They never retain exception messages, unsafe class names, URLs,
credentials, tokens, or tracebacks. Monitor persistence and cache-flush reporting remain
independently best-effort; redaction does not change callback placement, throttling, suppression,
completed disk persistence/load behavior, event schemas, or trading behavior.

## Market Snapshot Diagnostic Skips

`market.snapshot_diagnostic_skipped` records noncritical position-change and balance diagnostics
that could not obtain the required live market snapshot. The event retains only bounded context,
exception type, cycle correlation, and its stable status/reason; it never retains arbitrary
exception text, request details, account values, credentials, URLs, payloads, or tracebacks.

The event is the sole normal console/text warning when the structured console is available. Its
projection is bounded to the normal 240-character record budget. One bounded stdlib warning remains
only when the event emitter or structured console owner is unavailable. The structured event,
legacy warning, and emitter-failure DEBUG diagnostic use the same hostile-metadata-safe bounded
exception type and retain neither the raw class name nor exception text. Event or sink failure must
not alter position/balance refresh, state mutation, scheduling, retries, planning, orders, risk, or
the caller's existing decision to continue after this noncritical diagnostic failure.

## Market Quote Diagnostics

`market.quote_diagnostic` records connector-local quote rejections (`status=skipped`) and
skipped invalid higher-priority reference fields (`status=degraded`) at `DEBUG` level with bounded
venue, symbol, reason classification, and allowlisted reference field names (`skipped_fields`,
`selected_field`). It never retains raw exchange asset-context payloads or unvalidated price text.
Console and text sinks project the `[market]` diagnostic from the event, with a bounded legacy
`DEBUG` fallback only when the structured console pipeline is absent or disabled.

Adjacent market-snapshot provider primary-fetch, missing-symbol retry, cache-sink, fallback,
pre-create gate, event-emitter, and eligibility-trace diagnostics retain only bounded exception types
and stable code-owned actions. They never retain exception messages, unsafe exception class names,
tracebacks, request details, credentials, or arbitrary payload fragments. Redaction must not change
provider fallback order, optional completed candle fallback, fail-closed create filtering,
entry-block attribution, cache-sink suppression, trace isolation, or exception cause chaining.

Observer-only position and balance diagnostics follow the same rule. A non-market-snapshot balance
equity observer failure records only a bounded exception type and the
`preserve_balance_anchors_and_schedule` action. A position-change observer failure records only a
bounded exception type and a stable continuation action: `return_updated_positions` for a
standalone positions refresh, `continue_balance_reconciliation` for a combined positions/balance
refresh, or `continue_balance_update` for staged refresh. A non-cancellation progress logger
failure records only a bounded type and `stop_progress_logger`; explicit cancellation still
propagates. These diagnostics do not change refresh propagation, balance anchors, scheduling,
reconciliation, balance handling, cleanup, timing, fallback values, or event schemas.

## Coin-List Refresh Failure Diagnostics

The outer approved/ignored coin-list refresh failure diagnostic retains only a bounded exception
type and the `return_from_coin_list_refresh` action. It never retains exception messages, unsafe
exception class names, URLs, credentials, tokens, or tracebacks. This redaction does not alter the
existing return, list/universe/eligibility update semantics, scheduling, risk, HSL, or trading
behavior.

When unrealized-PnL aggregation cannot calculate a fetched position, its ERROR diagnostic retains
only a bounded exception type and the `return_zero` action. It immediately returns the existing
`0.0` fallback without retaining exception text, unsafe class metadata, URLs, credentials, or a
traceback; price fetching, iteration, balance/equity handling, state, scheduling, risk, HSL, and
trading behavior are unchanged.

Foreign-writer safety shutdown keeps its terminal stop behavior when best-effort data-maintainer
cleanup fails. The ERROR diagnostic retains only a bounded exception type and the stable
`continue_foreign_writer_stop` action; it never retains exception text, unsafe exception class
names, URLs, credentials, or tracebacks. This diagnostic redaction does not alter stop flags,
maintainer invocation, foreign-writer detection, or the terminal exception.

## EMA Diagnostic Redaction

`ema.unavailable` and `ema.fallback_used` retain only code-owned reason classifications, bounded
EMA types (`m1_close`, `m1_volume`, `m1_log_range`, or `h1_log_range`), exception types, symbols,
spans, ages, fallback counts, and cycle correlation. Their normal and debug payloads never retain
arbitrary exception messages, URLs, credentials, raw fallback reasons, or reason fragments parsed
from exception text. Console formatting derives EMA identity from an explicit safe field rather
than inspecting an exception message. Malformed symbols and classifications normalize to bounded
sentinels, unsupported metric names are omitted, and non-finite spans are omitted. Adjacent EMA
failure logs retain only code-owned context and exception type.

The structured event owns the normal warning only after its emitter reports success and the
structured console owner is available. Success requires queue admission and no synchronous console
sink failure; these owner events defer console/text projection until after queue admission so a
rejected event cannot produce both projections. Otherwise, the bounded legacy warning remains and
follows the same redaction boundary. Event or sink failure must not alter EMA calculation, cached
fallback selection, candidate availability, scheduling, retries, planning, orders, risk, or caller
control flow. Downstream smoke and incident redaction remains defense in depth, not the primary
payload boundary.

Unselected flat forager candidate unavailability (`cache_only_fetch_failed` and
`candidate_required_ema_unavailable`, excluding held positions and resting open orders) is
partitioned (`scope=flat_candidates` vs `scope=managed`) and transition-driven on `ema.unavailable`
independently of managed/active diagnostics: the first observation (`transition=entered`), any set
or reason change (`transition=changed`), and full recovery once every outstanding previously warned
in-scope candidate has been reevaluated with no remaining unavailability (`level=info`,
`status=recovered`, `transition=cleared` with a bounded `cleared` symbol sample; stale-skipped
`never_fetched_cache_only` symbols stay in the outstanding episode across cycles even when other
candidates fail or recover, while out-of-scope departures emit a debug `transition=retired` event
to clear flat readiness snapshots without claiming recovery) emit immediately
across structured, console, and text sinks, while an unchanged set is suppressed for 30 minutes
before emitting one periodic reminder (`transition=reminder` with bounded `suppressed_cycles`).
Flat-candidate transition and cooldown checkpoints advance only after structured queue admission
succeeds (or in legacy-only mode without a pipeline) rather than on console-sink delivery, so
transient queue rejections retry on the next observation without duplicating already-queued
transitions when only the console sink fails; legacy clear fallbacks reuse the bounded structured
console formatter. Identical debug-only flat-candidate observations follow the same 30-minute
unchanged suppression without emitting recovery notices. Held-position, open-order, and
active-symbol EMA unavailability is never suppressed by the flat-candidate throttle and keeps
independent console throttle keys so flat candidates cannot mask managed-symbol warnings.

The generated value reference is `../../generated/live_event_registry.md`.

## Candle Remote-Fetch Diagnostics

Candle manager callbacks are sanitized before any live-event, HLCV, or fake-live consumer receives
them. CCXT and archive diagnostics retain code-owned stage, symbol/timeframe, attempt/status/timing,
bounded exception type, parameter keys, and a SHA-256 URL hash where needed for correlation. They
exclude exception text and repr, raw request URLs, and request-parameter values.

`remote_call.started`, `remote_call.succeeded`, `remote_call.failed`, and
`remote_call.throttled` preserve start/result correlation after this redaction, including concurrent
archive calls keyed by URL hash. For CCXT OHLCV, the start event and request elapsed time
begin after waiting for a concurrency slot, spacing and backoff. A queued read that expires
or is cancelled before admission emits no request events. Local caller-budget expiry after
the start event emits
`stage=budget_expired` (`budget_expired=True`), which maps to `remote_call.throttled`
(`level=debug`, `status=deferred`) instead of `remote_call.failed` (`level=warning`), while genuine
exchange or transport timeouts (`not budget_expired`) retain `stage=error` and
`remote_call.failed` (`level=warning`). Budget expiry before request start emits no orphan terminal
event. Repeated consumer-side sanitization must be idempotent. Redaction and sink failure cannot
change fetches, retries, backoff, rate-limit classification, archive availability, cache behavior,
or trading decisions.

## Required Candle Disk-Coverage Audits

Periodic `required_disk_audit` checks emit `candle.coverage_checked` per audited `(symbol, timeframe)`
scope (`console=False`, `text=False`). `raw_missing_candles` counts absent disk rows, including
`verified_no_trade_missing_candles` explained by [bounded proof](../candlestick_manager.md).
`missing_candles`, `missing_span_count` and `missing_spans_preview` describe only unresolved
absences. `coverage_ok` means no unresolved absences remain in the audited window.
Unhealthy states are deduplicated per `(symbol, timeframe)` using normalized unresolved spans:

- The first unhealthy observation (`transition=entered`), any new or expanded missing span
  (`transition=changed`), any missing span touching the audited window tail (`end_ts`), or an
  unhealthy report without spans emits `level=warning`, `status=degraded` immediately.
- Subsequent audits whose missing spans remain wholly within the previously reported spans and do
  not touch `end_ts` (including unchanged internal historical outages and leading-prefix gaps
  narrowing as `start_ts` advances) emit `level=debug`, `status=degraded`, `transition=unchanged`
  with bounded `suppressed_audits`, updating tracked spans to the narrowed set so regressions warn
  immediately.
- Full recovery (`coverage_ok=True` after an unhealthy state) clears the scope and emits
  `level=info`, `status=recovered`, `transition=cleared` with `suppressed_audits`. Ongoing healthy
  audits continue emitting `level=debug`, `status=succeeded`. Full audits (`symbols=None`) prune
  unhealthy state for scopes no longer in the audited universe.

## WebSocket Reconnect Diagnostics

`websocket.reconnect` retains bounded reconnect count, retry delay, reason classification,
rate-limit state, warning visibility, DEBUG stack-frame-emission state, and optional exception type.
The human warning/debug projection may retain the same classifications and bounded stack depth, but
must not render frame labels, line values, the exception value, raw reason text, request URLs,
responses, or formatted exception-value traceback. A stack diagnostic is marked emitted only when
DEBUG logging accepts it. Reconnect cadence, retry behavior, and connector control flow are
independent of observability delivery.

## RMS Provisional Gaps

`ema.rms_provisional_gaps_used` reports accepted live RMS windows that used flat closes across
bounded unverified internal gaps. It counts current and forager windows separately and records
the largest unverified minute count in any accepted window. The structured event appears at
most once every five minutes per runtime.

## RMS Degraded Inputs

`ema.rms_degraded_inputs` reports accepted live RMS windows replayed from degraded inputs:
synthetic 15m or 1h minutes, bridged unverified minutes, or a lookback shorter than the ideal
20-span window. `kinds` aggregates those causes across current windows. Each of at most three
samples (current scope first) carries the symbol, scope, span, exact 1m, synthetic 15m and 1h,
bridged and lookback minutes, the ideal lookback, and bounded coarse-read failure types;
`more_windows` counts the rest. A window entering or changing its non-bridged kinds emits a warning
immediately; bridged-only kind transitions (including sole-`bridged` entry from exact 1m and adding
or clearing `bridged` on an already degraded window) are debounced for 90 seconds so brief or
single-minute `bridged` flaps do not churn warnings while sustained `bridged` degradation reports
once the window persists past 90 seconds. An unchanged set repeats at most every 15 minutes, recovery
from reported degradation to complete exact-1m inputs emits one info record immediately
(`status=recovered`), sustained loss of availability emits a warning (`status=unavailable`)
after a 30-second debounce window (so brief `degraded -> unavailable -> degraded` flickers with
unchanged kinds do not churn warnings, while genuine recoveries and scope drops emit immediately as
partial-clear info records with `transition=partial_cleared`, `status=degraded`, and
`pending_unavailable_windows` without claiming all tracked inputs are complete while another
degraded window is still debounced), and scope removal emits info
(`transition=dropped`) without claiming complete inputs. Both levels project to the console and
text log.

## EMA Preparation Timings

`ema.bundle.completed` includes an optional `timings` object, without changing its DEBUG,
structured/monitor-only routing. `elapsed_ms` measures bundle wall time since the start event;
`symbol_elapsed_ms` sums symbol preparation durations, and `symbol_count` counts attempted symbols.
`slowest_symbols` retains at most eight rows in descending elapsed time (symbol breaks ties), with
`symbols_omitted` reporting the remainder. `stage_totals` includes all attempted symbols, not just
that sample. Older producers omit `timings`; consumers must not interpret its absence as zero.

Rows and totals use `<stage>_ms` and `<stage>_calls` for candle loading (`candles`), disk loading
(`disk_load`), fetch-lock acquisition (`fetch_lock_wait`, excluding held work and release), projected
open-tail metrics (`projection`), EMA arithmetic (`ema_compute`), and remote page-fetch
operations including internal retries (`remote_fetch`). `remote_spacing_sleep` also records `_requested_ms`, separately from
observed elapsed sleep. Stages absent from a completed symbol were not attempted; failed attempts
contribute elapsed time and counts if the bundle subsequently completes. A failed/cancelled bundle
does not emit a completion event.

These are inclusive, potentially nested measurements, not an additive partition. Concurrent symbol
work can exceed bundle wall time; candle loading includes nested disk, lock, and remote work, and
remote fetch time includes spacing and other retry/rate-limit waits inside that call. Timers do not
profile every operation or explain unmeasured time. Timing state is scoped to the current bundle's
symbol tasks, bounded independently of span/candle counts, and never controls scheduling, readiness,
EMA values, or order construction.
