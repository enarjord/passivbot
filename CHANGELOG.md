# Changelog

Notable user-facing changes, grouped by tagged release. `Unreleased` records changes on this branch since the latest release tag. A tagged release has
its own version heading. See [release status](docs/releases.md).

## Unreleased

- Reduce duplicate [one-minute candle requests](docs/live.md#candle-request-pacing) when an exchange has no new finalized candle. Ordinary reads can share the same empty poll for two seconds. Forager leaves unchecked pages eligible and spends a refresh token only when a request starts. Its hourly retry delays no longer block a newly held position. Missing candles remain unavailable.

- Let CUDA `max` optimization with automatic expandable batches tune sooner on long full-width replays. Growth doubles below 4,096 and adds 2,048 thereafter. The tuner narrows failed growth intervals by bisection and skips repeating severe throughput drops across comparable scenarios.

- Automatic polynomial mutation now selects each offspring with probability 0.9 and scales the per-variable probability by the number of parameters that can actually vary. Explicit probabilities keep their meaning. See [optimizer settings](docs/optimizing.md#shared-pymoo-hyperparameters) for the previous rates.
- Optimizer limit violations now use relative distances so a change of units does not dominate candidate ranking. Feasibility thresholds are unchanged. Earlier violation scores use a different scale. Start a new optimization after upgrading and use previous candidate configs as seeds if needed. Existing optimizer checkpoints are incompatible with the new evaluation contract.
- The full install now requires pymoo 0.6.2 or newer. With pymoo 0.6.1.5, a resumed CPU optimizer run lost its random state and silently diverged from an uninterrupted run. Update existing environments by [refreshing the full install](docs/installation.md#6-keeping-it-up-to-date).

- Restore [trailing highs and lows](docs/live.md#trailing-after-a-delayed-fill-refresh) when a delayed fill refresh confirms the position after the 15-second fallback, even if the refresh finds no new fills.

- [Clean v9 configs and Pareto results](docs/tools.md#config-cleanup-and-formatting) that omit `live` using the normal schema defaults. Cleanup rejects nested wrappers and unrelated fields alongside `config` to prevent silent data loss.

- Reduce CPU work during same-minute replanning after [close cancellations](docs/live.md#take-profit-grid-updates) by reusing validated one-minute EMAs when the completed candles are unchanged. Replacements still require confirmation and a fresh plan.

- Reuse complete [hourly candle history](docs/live.md#hourly-strategy-inputs) when Forager selects a symbol for normal trading. Warmup still refreshes one-minute candles and requests missing hours with neighboring candles, subject to the existing retry delay for missing older history.
  Skip hourly requests for disabled sides without a position on the symbol. Give held positions priority during hourly warmup and rotate fetch order across planning passes. On paced exchanges, check missing held hours before deep history repair. Batch nearby minute gaps without refetching whole days. Keep retry progress across timeouts so empty history does not repeatedly delay other symbols.

- Fix false [candle disk coverage warnings](docs/live.md#checking-candle-gaps-on-disk) from extra history and verified no-trade intervals. The audit now checks disk rows independently of memory and still warns on unresolved gaps and missing tails.

- [Replace confirmed take-profit grids one level at a time](docs/live.md#take-profit-grid-updates) when prices still pair uniquely and the position can fund the replacements. A confirmed unfilled strategy close no longer delays a nearby distinct level as a duplicate.

- Keep the configured fallback fee in realized PnL when a reported or converted fill fee exceeds the sanity limit. Refreshes and restarts now preserve the replacement and its quality label.

- Keep the live event loop responsive during fill-cache loading, full-history replay and replay proof checks. Reduce memory retained by pre-refresh fill comparisons. Speed up cache loading and fill confirmation by avoiding repeated compression of unchanged exchange evidence. After new fills are appended, a fresh confirmation that finds only duplicates can skip another full replay.

- Fix unnecessary five-minute waits after cancelling unfilled Bitget UTA futures entries. Passivbot now checks the order size and cumulative fills separately from the quote amount before [confirming cancellation](docs/live.md#missing-entry-orders).

- Keep a held entry eligible when current RMS is unavailable and every possible score gives the same cooldown and order-count decision. Entries still defer if the score can change timing or grid staging, timing is unproven, or a partial fill needs evaluation. Confirmed history with no increase throughout the maximum cooldown proves expiry even after restart.

- Fix false `strategy.held_entry_availability` warnings when only a close defers on a flat price range and a running cooldown leaves no entry. The warning now follows the actual entry decision and identifies RMS only when it caused the deferral.

- Cancel a conflicting entry before repricing the only resting strategy close when the replacement keeps or increases coverage without spending loss headroom. If the position is already uncovered, clear the entry blocking its close ahead of unrelated reprices. Each replacement still waits for confirmation and a fresh plan.

- Keep concurrent candle requests spaced after a slow response frees a request slot. Queued reads also respect rate-limit backoff that begins while they wait, even without a concurrency cap.

- Avoid interrupting independent live cancellations when the exchange confirms an exact [zero-fill cancellation](docs/live.md#cancellation-updates) with zero remaining quantity. Conflicting execution evidence still triggers a full account and fill refresh.

- Start a due fill confirmation as soon as position settling and the previous read allow it, avoiding an extra polling interval before the bot can act on a changed position.

- Live [Hard Stop Loss](docs/equity_hard_stop_loss.md#live-reconstruction-and-availability) checks local candles for newly held symbols and symbols found in fill history without waiting for the next one-minute remote refresh. New symbols can use cached candles during an ongoing remote refresh. Local checks prioritize held symbols and then recent fills. An empty startup pass no longer delays the first refresh. The offline fake runner also settles pending startup reads before candle warmup for repeatable HSL traces.

- Avoid replaying and rewriting unchanged Bybit fills when only the trade history page cursor changes.

- Keep the remaining quantity of a partially filled live limit order when the strategy still wants it and current risk limits permit it. This includes trailing orders whose own fills would otherwise reset the signal. Only the exact resting entry can continue through its own [entry cooldown](docs/adaptive_entry_cooldown.md#partially-filled-limit-orders).

- Keep bounded live EMA tail projections available when only older, optional bootstrap history is missing, including on fresh Hyperliquid caches. Check each span independently so truncated WEEX history cannot supply a long EMA and valid shorter spans remain available.

- Defer repeat live entries for up to five minutes when an acknowledged order disappears and position or fill data may still be stale. The hold covers one position side in hedge mode and both directions on the symbol in one-way mode. Closes, cancellations and independent entries remain eligible.

- Give ordinary planning another chance after HSL protection when slow account reads outlast quotes. Discard late recovery plans if their account snapshot expires. [Planning can still stall](docs/troubleshooting.md#ordinary-planning-stalls-during-slow-account-reads) when full preparation takes 3.5 seconds and account reads take 12 seconds or more at the default execution delay. After five minutes of repeated expiry the bot reports an error and keeps running protection.

- Back off Bybit entries for 60 seconds on the affected symbol and position side after an insufficient available balance rejection (`110007`). Repeated rejections no longer trigger bot-wide restarts or stops. Closes remain eligible.

- Fix Trailing Martingale GPU entry drift during long price EMA warmups. Directional NVIDIA CUDA replays with ordinary market orders disabled also retain higher precision for passive fills and portfolio exposure limits, preventing eligible quantity steps from being lost near the cap.

- Add `cagr_fraction_strategy_equity_median` to backtests, optimizer scores and limits. It annualizes the median return over rolling UTC windows. Set `backtest.median_window_days` once per campaign (default 30). Existing default objectives are unchanged.

- Avoid cancelling a smaller resting strategy close when a temporarily unavailable realized-loss budget blocks the larger proposal at exactly the same price.

- Refresh the long-only EMA Anchor example with updated order sizing, price offsets, Forager weights, entry cooldown and loss gate. The example now uses 37 coins, a 60-day minimum coin age and a 900-day half-life for weighted backtest metrics.

- Keep held hourly log-range EMAs available during a late hour rollover when all 60 completed minutes are observed, including after an hourly request times out. Covered spans remain available when a longer span lacks history. The temporary calculation leaves native candle and EMA caches unchanged.

- Reduce RAM for large, ordered candle gap histories without changing cache files or retry behavior. Routine live memory events now include available proportional memory, swap and retained row counts without extra console output.

- Report signed fill fees and their source in live telemetry. Correct uptime PnL when an already credited fill receives revised income or fees, and emit `fill.corrected` without counting another fill.

- Keep dense fills visible on the interactive backtest price chart, align flow bars with candles and keep dashed position prices continuous through partial closes. The legend calls ordinary exits strategy closes because they can realize losses.

- Show monitor relay parse failures separately for live polling and replay in `/health`, including the last skipped row location without exposing row contents.

- Fix a live HSL crash when a first entry or final exit arrives after the position read. The affected scope reports unavailable until account facts reconcile. A qualifying exit keeps its original cooldown deadline.

- Reduce live planning work on long fill histories by reusing validated PnL status for unchanged frozen fills. History coverage, confirmation and ordering checks still run on every query.

- Restore the routine fill refresh window (10 minutes by default) once fills confirmation succeeds. Failed, deferred or renewed confirmation requests keep the wider window (60 minutes by default).

- CPU backtests now report the coin index and side in a `ValueError` for nonpositive strategy price EMA spans or unknown Trailing Martingale entry EMA gate modes, including on disabled sides.

- Skip full gap normalization on disjoint forced candle refreshes and coalesce ordered, disjoint ranges without sorting interval boundaries. Shrink and speed up candle `index.json` persistence for symbols with large `known_gaps` histories: omit default-valued `last_retry_at`/`last_contextual_retry_at` keys and use compact JSON separators on write while loading legacy verbose files unchanged; and reuse a revision-bound serialization of the gap list across `_save_index` and the empty-refresh checkpoint's staging and supersede checks. Large gap histories can now use [optional index compression](docs/live.md#optional-candle-index-compression) to reduce repeated writes. Upgrade every cache reader before enabling it and expand indexes before downgrading.

- Explain live entry pauses by showing the fill-history reason on cooldown-driven `tp_only` transitions and reporting `selection_unavailable` when ranking excludes every forager candidate. Entry permissions and resting-order handling are unchanged (#2483).

- Speed up live strategy log-range EMA warmup and catch-up by processing longer candle windows in Rust. Keep the same bias correction, gap handling and incremental state.

- Stream EMA Anchor tick inputs and compact one-minute hourly ranges on Apple Silicon Metal when needed to fit long optimizer histories within the existing GPU memory limit.
- Reduce live monitor CPU and disk use: `state.latest.json`, checkpoints and `manifest.json` are encoded about three times faster with byte-identical content, and persisted `payload._live_event` envelopes omit null fields and null `ids`, shrinking typical event rows by about 18%. Nulls inside event `data` stay explicit, every event and level is still persisted, and the event query, smoke, performance and incident tools read old, new and mixed segments identically. Custom readers of `payload._live_event` should treat an absent field as null.
- Reduce live process memory and per-cycle planning CPU without changing trading inputs: `import passivbot` and the live exchange connectors no longer load `pandas` (an unused module-level import in `procedures.py` pulled it in), and the native strategy parameter keys and default trees are now derived once per cached Rust strategy spec instead of on every `build_runtime_strategy_side` call. Strategy and bot planner parameters are still rebuilt from the current config and coin overrides on every call.
- Reduce CPU use for live auto-unstuck and the realized-loss gate on long fill histories. Rust retains the validated state at the last canonical fill, advances a copy on each query and accepts strictly later fills with new identities incrementally. Same-time additions, corrections, replaced histories and changed origins or spans trigger full replay. Coverage, PnL quality, confirmation and output validation still run on each query. Rebuild the Rust extension when updating.
- Prevent one-sided Hyperliquid HIP-3 `impactPxs` fallbacks from producing crossed `bid > ask` quotes and bind `$10` minimum-cost error adjustments to the rejected order: pin a synthesized fallback side (`midPx`, `markPx`, or `oraclePx`) to the known finite impact price when it would cross (`hyperliquid_hip3_mid_fallback`) while skipping unusable reference fields and failing closed (`None`) only when a present `impactPxs` side is invalid, two-sided `impactPxs` are crossed, or no finite positive reference remains; validate all word-boundary `asset=` occurrences against the submitted market's wire `baseId` (falling back to the submitted order's symbol only for a single untagged rejection, and emitting structured market/execution diagnostic events with console projections for quote rejections, skipped invalid references, minimum-cost updates, and ignored malformed, conflicting, unknown, or ambiguous rejections).
- Live market quote snapshots now fall back to bounded sequential per-symbol ticker fetches (max 20 symbols per failed primary wave, serialized provider-wide, opted out on WEEX/Lighter) when bulk or symbol-batch ticker reads fail transiently, propagating exchange-directed backoffs immediately to the owner and emitting structured `market.snapshot_fallback` (`used`/`blocked`/`recovered`) events.
- Improve live execution-loop crash resilience and terminal failure visibility: handle multi-bot candle-index lock contention (`LockException` / `BlockingIOError`) non-fatally in `CandlestickManager` (`_save_index`, `_save_empty_refresh_checkpoint`, and `_persist_rest_minute_batch`) with bounded non-blocking retries/skips and throttled `index_write_contended` warnings instead of crashing live refresh tasks; route transient non-authentication read-surface `ExchangeError` glitches in `hsl_live.Owner` through `CurrentIoRetry` bounded interruptible backoff (escalating to restart only on sustained failure while preserving time-sync recovery for `InvalidNonce` / timestamp errors and immediate fail-fast for `AuthenticationError` / `PermissionDenied` / request/contract errors); and emit failed `bot.stopped` events (`startup_error` / `runtime_error`, `status="failed"`) at `level="error"` while keeping normal and skipped stops at `level="info"`.
- Reduce steady-state live observability noise without altering trading, risk, or confirmation policy: summarize blocked and trimmed closes once per affected plan with 30-minute unchanged reminders, show configured and effective loss caps, memory availability and projected allowance, retain per-order block events, give the approximate memory initializer a UTC date and avoid repeating it after fill reconfirmation, downgrade degraded realized-loss-gate `order.resting_close_preserved` (`realized_loss_gate_blocked`) to `INFO` while keeping structured/monitor events intact and throttling unchanged full-set console/text repeats across transient fill-reconfirmation flaps to 30 minutes, align the `fills.refresh_summary` slow-warning and console-visibility threshold to the shared 30-second (`30_000ms`) slow-refresh constant, and extend `forager_health` TWEL saturation suppression to near-TWEL states where remaining effective TWEL headroom (after held positions and closer planned held-position entries, when no flat-symbol entry is planned) is strictly below every candidate's price-independent exchange minimum notional exposure (`min_cost / balance`).
- Debounce transient `bridged`-only kind transitions in `ema.rms_degraded_inputs` for 90 seconds (`DEGRADED_BRIDGED_DEBOUNCE_SECONDS`) so single-minute `bridged` flaps on already degraded windows (such as `synthetic_15m` ↔ `synthetic_15m,bridged`) and brief sole-`bridged` entry-to-exact blips no longer churn repeated warnings, while sustained `bridged` degradation reports cleanly past debounce and non-bridged kind transitions (`synthetic_15m`, `synthetic_1h`, `short_lookback`), sustained unavailability, and full recoveries from reported degradation remain immediate.
- Reduce live candle observability false-warning noise: classify local caller-budget timeouts in `CandlestickManager._ccxt_fetch_ohlcv_once` (`stage=budget_expired`, `budget_expired=True`) as `DEBUG` `remote_call.throttled` (`status=deferred`) instead of `WARNING` `remote_call.failed` (while preserving `WARNING` `remote_call.failed` and transport cooldown for genuine exchange timeouts), and deduplicate unchanged or leading-edge-narrowed persistent historical disk gaps per `(symbol, timeframe)` in periodic `candle.coverage_checked` audits (`DEBUG` `transition=unchanged` with `suppressed_audits`, immediate `WARNING` on first observation, changed/expanded spans, or tail gaps, and `INFO` `status=recovered` / `transition=cleared` on full recovery).
- Offload `MonitorPublisher` rotated segment gzip compression to a bounded single-worker background thread so hourly event, history, and checkpoint rotations no longer stall the synchronous event worker; preserve atomic `.tmp` -> `.gz` publication without holding publisher locks across blocking compression or retention unlink I/O, deduplication (including logical plain/`.gz` sibling deduplication and handoff fallback across rotated segment readers), per-task filesystem error isolation, deferred byte-cap retention recheck until pending compression settles, structured `sink.degraded` (`monitor_compression_queue_full`) with idle `LiveEventPipeline` wakeup and `health_stats()` backpressure telemetry, and bounded drain/abort cleanup in `close()` and `flush()`.
- Back off periodic live fill-history polling from 5s to 60s when HSL is disabled and fills are confirmed, covered, and idle (waking immediately to 5s on fill confirmation, position/fill settling, coverage recovery, trailing anchor confirmation, or refresh failure while honoring `Retry-After`), and avoid decompressing compacted raw payloads or recomputing fill signatures during unchanged no-op fill-cache refreshes.
- Prevent multi-currency/unified mark-to-market raw-balance rounding jitter (such as Gate.io `multi_currency` ~0.01%–0.05% ticks between reads) from starving ordinary planning with repeated `raw_balance_changed` deferrals: compute Gate.io's four-component wallet reconstruction with exact `Decimal` arithmetic to avoid binary floating-point subtraction residue, and tolerate sub-0.1% raw-balance jitter (capped by `live.account.balance_hysteresis_snap_fraction`) for independent ordinary writes (entries, cancels, and non-loss-spending or zero-loss closes) while snapped balance, positions, open orders, low-balance threshold state, and HSL permissions remain unchanged (loss-spending creates, unstuck creates, TWEL auto-reduce creates, material raw-balance changes, snapped-balance changes, and protective waves still require exact raw-balance authority and invalidate immediately until a fresh Rust plan confirms eligibility).
- Downgrade durable `hsl.status` events for pure observation expiries that are immediately superseded by an equivalent current observation (`console_replaced_observation=True`) from `WARNING`/`degraded` to `DEBUG`/`succeeded`, while preserving `WARNING`/`degraded` for unreplaced staleness, RED, raw-RED-pending, or unavailable states, account-generation changes, candle source failures, and state transitions.
- Add a bounded 20-second minute-rollover grace window for live `current`-scope RMS directionality so the immediately preceding closed 1m candle remains acceptable while exchanges publish the newly closed candle after `:00`, eliminating per-minute `strategy.held_entry_availability` suppression flaps while still failing closed once grace expires or when history is older than one minute, and immediately upgrading when the new candle arrives; also debounce transient `degraded -> unavailable -> degraded` transitions in `ema.rms_degraded_inputs` for 30 seconds while preserving immediate reporting of genuine recoveries, kind changes, scope drops, and sustained unavailability.
- Stop zero-loss non-unstuck GTC closes on realized-loss-gated bots from leaking unresolved `realized_close_attempts` records, prune settled working and confirmed terminal close reservations during regular recovery, and record explicit terminal fill evidence from clean cancellations on matching tracked attempts so cancelled closes do not linger as phantom unstuck reservations. While realized PnL is transiently unavailable and auto-unstuck is configured, preserve at most one already-admitted bot-owned resting reduce-only limit `close_unstuck_*` order across the account on an eligible side—sharing the per-side held-size budget and single-reducer precedence with `close_unavailable` and degraded-cap preservation (panic, WEL, and TWEL still supersede)—to break self-cancellation loops while keeping full account and fill confirmation on loss-spending and unstuck writes.
- Reduce live observability false alarms: suppress `forager.selection|no_entries_with_free_slots` warnings while per-side wallet exposure is already at or above the effective native TWEL entry cap (`min(raw_twel, raw_twel * risk_twel_enforcer_threshold_ratio)` when `threshold_ratio > 0`, including when the TWEL reducer is disabled, restarting the stall timer if headroom reopens), classify held positions whose closes are withheld by the realized-loss gate (`realized_loss_gate_blocked`) under `close_coverage.blocked` instead of `unknown` without inflating trailing-input wait counts, and apply a 30-second `debug` grace window per `(consumer, reason)` only while `fills` confirmation is pending (`fills_unconfirmed` `risk.input.status` events across realized-loss memory and entry cooldown, resetting on recovery while keeping immediate `warning`s for confirmed `fill_history_coverage_unavailable` and other non-transient fill-risk errors).
- Allow USD-only backtests and optimizations to replay historical coin data without a complete BTC/USD benchmark, including external HIP3 stock history. Preserve the full coin window and USD metrics; mark BTC denomination unavailable instead of inventing prices. BTC-collateral simulations still require complete BTC history. Apply the same coverage checks to v2 BTC candidates, causally align tolerated internal gaps, and refresh BTC-less prepared caches online or for BTC funding. A newly acquired complete benchmark replaces a BTC-less cache. Preserve verified BTC references during forced, offline and warmup cache refreshes without discarding aligned fresh candles or positive inception corrections. Keep borrowed BTC prices separate from current-run dataset references and offline coverage proofs, recover from truncated or deflate-corrupt compressed artifacts, bound array-comparison scratch memory, and preserve absent cache references in download, iterative and reproduction consumers.
- Throttle repeated identical `ema.unavailable` warnings and structured events for unchanged unselected flat forager candidates (such as newly listed or short-history coins under long 1h EMA spans): emit immediately on first observation, set/reason changes, and full recovery (`INFO` cleared notice), and repeat unchanged persistent candidate sets at most once every 30 minutes (`reminder`). Held-position, open-order, and active-symbol EMA unavailability remains immediately visible and independent of the flat-candidate throttle.
- Keep exchange-accepted ordinary limit creates acknowledged when a multi-scope create wave stops after a reply without fill fields or with fill evidence, instead of reporting them as ambiguous failures. A sparse reply still stops the wave unless the create was submitted post-only, and a private stream or open-order echo of the submitted order no longer marks its own reply as a conflicting pre-existing order. A reply that reports an error or failure status, ends canceled or expired without a fill, or names a venue ID that an open order shows with a different client ID stays ambiguous and keeps the sustained create failure streak, and a malformed open-orders bucket for an unrelated symbol no longer aborts the wave.
- Update the default long trailing-martingale starter parameters across `configs/examples/default_trailing_martingale_long.json`, `passivbot-rust/src/strategies/spec.rs`, `src/config/bot_defaults.py`, and `src/config/risk_memory.py` to the multi-scenario and unseen-coin OOS-validated preset (`ew_half_life_days: 900.0`, 7-scenario starter suite adding `bear_2022`, `twel_stress`, and `cost_stress_2x`, 4-objective starter scoring using `cagr_fraction_strategy_equity_ew` `mean`/`min` plus `ulcer_index_fraction_strategy_equity` and `position_held_time_weighted_mean_hours`, 5 starter limits with opt-in disabled DD/recovery/held/gap guardrails, and `optimize.gpu.screening.survival_fraction: 0.2`).
- Preserve uncovered-close batch capacity and close-first priority for non-loss-spending closes when the realized-loss gate is enabled (while keeping native allocation order for loss-spending closes), and exempt uncovered reduce-only limit closes from missing churn-gate market-distance deferrals. Keep full account and fill confirmation on cancels of loss-spending and unstuck closes as well as replies or open-order rows with conflicting symbol or venue/client order identities, while preserving matching already-resting reduce-only limit closes within `order_match_tolerance_fraction`—sharing one per-side held-size budget with `close_unavailable` preservation and preserving at most the single Rust-selected protective reducer—when a positive realized-loss gate cap is temporarily degraded to zero by unconfirmed or degraded fill history.
- Keep live RMS directionality available when 1m history is bounded by the venue or has an unrepairable gap. When no complete exact 1m window exists, missing history before the newest exact minute is filled in memory from 15m, then 1h, candles (never written to 1m candle storage, warmed in the background for managed Forager candidates under the existing fetch budget), every selected window requires an authoritative 1m endpoint within its scope age (checked at the final cutoff for Forager), and a still-short series is replayed best-effort from its newest contiguous run of at least two closes with closed-form short-window bias correction instead of blocking flat candidates and held-position DCA re-entries for weeks. Complete 1m windows read no coarse candles, and backtests are unchanged. A one-minute boundary crossed during the read no longer discards current-scope values. Degraded windows emit a throttled `ema.rms_degraded_inputs` warning with their exact/15m/1h/bridged minutes and actual versus ideal lookback (distinguishing recovery to complete inputs from loss of availability), and an entry-eligible held side whose entries Rust skips for unavailable strategy inputs emits `strategy.held_entry_availability`; both project to the console.
- Stop a position that opens while ordinary planning inputs are being prepared from restarting the live bot. Its held-side EMAs, which were not part of the flat-symbol bundle, are marked unavailable for that one plan and emitted on structured `ema.unavailable` diagnostics so Rust degrades only the strategy consumers that need them; the next preparation loads them. A transient `MissingEmaError` that still reaches the planner discards that plan once as `prepared_strategy_inputs_unavailable` and re-prepares instead of restarting, while a repeat on the immediately following fresh preparation escalates rather than deferring indefinitely. Malformed Rust output remains fatal. An in-process restart now includes pending HSL owner inputs in bounded teardown, releases the asyncio exception handler's strong bot reference, unregisters the candle manager's process-exit hook, and runs full GC before and after cooldown so retired bot heaps are reclaimed before replacement construction.
- Defer reconciliation for malformed resting open orders on their confirmed symbol while healthy symbols can still reconcile and submit HSL panic closes. Missing or contradictory row attribution requires a fresh account-wide open-order snapshot. Report affected symbols and track uncovered held closes.
- Admit provably profitable post-only strategy closes without a realized-loss allocation. Expire unresolved close reservations and Bitunix create holds after their waiting windows and three clean authoritative refresh pairs. An ambiguous realized-close submission also has a 30-minute cap when fill coverage cannot prove absence. Bitunix holds preserve duplicate protection for the affected position while independent reduce-only closes can proceed.
- Submit independent ordinary live cancels or limit creates together from one confirmed plan and confirm the submitted orders once per wave. Keep the cancel-before-replace barrier, risk and HSL admission, and Bitunix journal limits. Wake the next execution cycle when fresh order preparation completes while retaining the configured idle cadence.
- Prioritize live 1m candle WebSocket subscriptions for held positions and resting orders, and retry a missing close after a two-second finalization grace. Keep ordinary planner quotes eligible through their safety TTL across account refresh epochs. End each Binance fill-history request window on its first short page.
- Speed up GPU optimizer age-admission preparation: compile per-coin/per-side first-eligible indices by validating the shared decision clock once and binary-searching Rust's `coin_age_eligible` predicate instead of rescanning the full clock for every coin and side. Indices and rejections are unchanged.
- Verify the existing OHLCV v2 monthly checksum before a partial write so an update cannot certify corruption in untouched rows.
- Report monitor queue overflow from the event worker and let event appends continue during snapshot checkpoint writes. Report stale trading cycles and uncovered held closes, signal relay stream gaps, and suppress immaterial balance updates.
- Serve unchanged native higher-timeframe candle ranges from memory after checking file metadata, and space out REST retries for missing leading history while continuing to fetch newly finalized candles.
- Emit bounded per-side permission, effective entry activity, and inactive reasons on `bot.started` before rendering the live startup banner from the same observation, so an enabled side with zero `max_positions` or zero `total_wallet_exposure_limit_ratio` no longer displays as active in `Mode`, `Max positions`, or `TWEL` and its inactive reason is queryable in structured startup history as well as projected to the console.
- Reduce memory used by cached and replayed fills with slotted records, shared categorical strings, bounded sharing of immutable runtime metadata, and compressed raw evidence expanded on demand.
- Allow `optimize.scoring` to score the same metric from several bases, such as different suite reducers, named scenarios or a mix of both. Every entry for a repeated metric must set a named `scenario` or a `reducer`. Repeated objectives are keyed `metric.reducer` or `metric@scenario` in result records, optimizer logs and the Pareto tools (`pareto`, `pareto-plot`, compress, analyze, merge, dash and transform), while metrics scored once keep their bare names. `pareto --scenario` collapses such objectives to one per metric and drops `std` objectives, including a `std` reducer inherited from `backtest.reducer`. Limits now target the objective whose basis matches exactly, and each violated limit counts once in the constraint violation, even when it targets several objectives. A `penalize_if: auto` limit follows the goal of the scoring objective on its own basis, resolved with the configured suite reducer, both in the optimizer and in `--filter-starting-configs` seed filtering, and conflicting goals require an explicit direction. Scoring objectives with a named `scenario` require suite optimization and are rejected before replay otherwise, including by the iterative backtester, which now also ranks runs by limit violation before objective values.
- Reduce memory used by unchanged fill refreshes with a streaming SHA-256 replay proof. Fill histories with unsupported evidence still use exact comparison.
- Fix the monitor relay dropping a whole poll batch when an events or history line is valid JSON but not an object (it is now skipped with a warning), and ensure `monitor_web` / `monitor_dev` attempt relay shutdown and close the relay log handle on startup, browser-launch, TUI, spawn, or cancellation failures while reporting cleanup errors without masking the active launcher error.
- Classify Hyperliquid read-only `POST /info` requests and CCXT preflight `POST /exchange` actions (`approveBuilderFee`, `setReferrer`) as non-order transport requests so they do not prematurely trip `position_fill_sync` / `realized_close_admission` before the actual order `POST`, while failing safe on unknown or unparseable `/exchange` writes.

## v9.0.0 - 2026-12-05

- Derive close post-only policy from each exchange connector's actual submission semantics so KuCoin GTC limit closes reserve taker fees when crossing and cannot bypass realized-loss admission when `live.execution.time_in_force` is `post_only`.
- Omit `postOnly` and `timeInForce` parameters on market orders for Bybit, Bitget (classic and UTA), OKX, and Hyperliquid so market closes and HSL panic market closes execute cleanly when `live.execution.time_in_force` is `post_only`, while preserving limit-order parameters and broker attribution.
- Fix v2 OHLCV store resolution skipping unfetched trailing or uncovered invalid windows when another invalid window overlaps a confirmed `pre_inception` or cooldown persistent gap: online resolution now fetches only the uncovered sub-windows (without refetching confirmed `pre_inception` prefixes or cooldown gaps, continuing across window-local empty responses, failing loudly on malformed fetch results, and persisting confirmed short leftover internal/trailing gaps), and the `pre_inception` early-return path requires a contiguous valid suffix reaching the requested end timestamp. In combined-exchange selection, partial candidates are ranked by tail health (covering `end_ts` > clean `>24h` delisting tail > unclosed `<=24h` trailing hole) ahead of coverage count, candidate summaries derive `first_ts`/`last_ts` from observed `valid` rows, and `HLCV_PREPARATION_ALGORITHM_VERSION` is bumped to `14` so automatic prepared caches rebuild cleanly. Also add GPU optimization startup preflight rejecting tradable exposure-eligible symbols with unclosed `<=24h` trailing gaps before replay starts, and align raw HLCV forced-delist endpoint validation with the canonical 24-hour (`1440` minute) cutoff.
- On Hyperliquid, reserve realized-close loss at the significant-figure price that will be submitted, and round the order only once, during exchange finalization. Unstuck and loss-gated closes stay admissible after that rounding. A reduce-only close trimmed to the open position reserves loss for the trimmed quantity. An order at any other price or size still fails closed.
- Accept OKX's single instrument-scoped cross-margin leverage readback row (`posSide=""`) alongside explicit side-specific rows during `59107` / `MarginModeAlreadySet` confirmation while keeping strict side-specific validation for isolated margin, preventing resting cross orders from blocking entries when existing cross leverage already matches.
- Include standalone Binance income and commission records in the account-wide realized-loss memory used by auto-unstuck and the realized-loss gate. Their realized PnL and signed fees count without attributing them to either position side.
- Recognize a private WebSocket echo of the bot's own limit create that arrives before the create reply, or before the batch records the acknowledged create. A fill-free row exactly matching the submitted symbol, side, position side, price and quantity, without a conflicting client ID, no longer invalidates the account plan or requests fill confirmation. A rejected, failed or cancelled create stops matching at once. WEEX `pending` and `canceling` echoes of the bot's own fill-free creates and cancels now request only fresh open orders. Fill-bearing, inexact and unrecognized updates still request full account and fill confirmation.
- Overlap Binance staged balance, position, open-order, and scheduled fill reads after the initial open-order sweep. Fetch orders for newly discovered positions in the bot's market scope and include newly discovered position or order symbols in the same fill-history window.
- Confirm an acknowledged limit create or a clean cancel with no fill evidence through open orders only. These no longer mark fill history unconfirmed. The live owner waits at most one second before its next protective balance, position and open-order read. The first open-order read taken after the write must prove it by exact order identity, however long that read takes: a cancelled order must be gone, and a created order's row must report zero fill. A row without fill fields counts only for a create the connector submitted post-only. Otherwise a full account and fill confirmation is requested. These still require balance, positions, open orders and fills: unacknowledged, raised or fill-bearing replies (including remaining that differs from amount when no filled quantity is reported), and replies with an ID that report a failed, filled or contradictory state. So do market, panic and risk-critical creates, loss-spending or unstuck closes, every HSL protection batch write, and WebSocket order updates that report a fill. Unproven entry-cooldown history now pauses new entries in `tp_only` mode instead of cancelling resting entries. Unavailable HSL permission still cancels them. An ordinary cancellation wave withholds only creates in its cancelled symbol and position-side scopes, unless a cancellation spends realized-loss headroom.
- Decouple hot-path live EMA bundle loading from flat forager candidate remote fetching: held positions and symbols with open orders are now fetched in a dedicated first phase ahead of flat targets (for both standard EMAs and RMS directionality, across serial and concurrent exchanges), while unselected flat forager candidates (including at startup before `PB_modes` is populated) are served cache-only (`allow_remote_fetch=False`), fail closed per candidate when unavailable, and trigger asynchronous background candle refresh instead of exhausting the 10-second hot-path `remote_fetch_budget`. Also stop `_urgent_active_candle_symbols()` from claiming flat forager candidates as urgent at startup so flat bots immediately populate candidates via background refresh.
- Keep live RMS directionality available across bounded internal 1m candle gaps using the shared EMA gap limits and flat closes, while rejecting unverified internal gaps at the leading edge of live RMS EMA windows. Unresolved gaps remain eligible for repair, and ranking and cooldown enforce their existing completed-candle freshness limits.
- Accept ordinary live quotes through the 10s market-snapshot safety limit. The 5s fetch limit remains only the proactive refresh used while acquiring quotes. Quotes still inside the safety limit are no longer rejected as unavailable, and benign pre-plan input deferrals no longer clear order-replacement churn history. Churn history still resets on exchange or order divergence, a planning failure, or restart.
- Match Rust in Organillo GPU replay: symbols rotated out of the schedule run in graceful stop but still count toward the Forager active-set cap and the dynamic-WEL TWEL `reduce_overweight` target, so a newly allowed symbol can open while a disallowed one is still held.
- Fail closed on incomplete Bybit open-order pagination instead of returning a truncated snapshot when a cursor is dropped, repeated, conflicting, or stalled, including a short page that still has another page.
- Repair benign OHLC envelope drift (`open`/`close` within 5% outside `[low, high]`, e.g., exchanges setting `open[t] = close[t-1]` while computing `high`/`low` from intra-minute trades) via a shared `sanitize_ohlc_envelope` helper across REST and Bitunix WebSocket candle ingress instead of dropping valid candles into repeated `fetch_failed` gaps and WS fallback storms, while still hard-dropping genuinely corrupt rows (`<= 0`, `low > high`, `> 5%` distortion, negative volume, or non-finite values). Decouple `allow_provisional_internal_gaps` from `allow_remote_fetch` so cache-only 1m EMA reads share the same bounded internal-gap tolerance (per-gap cap plus a 5% window missing-minute cap), and skip unverified internal gap rows in `volume`/`qv`/`log_range`/`forager_log_range` EMAs instead of injecting synthetic zeros.
- Size automatic NVIDIA CUDA `max`-mode search cohorts (`optimize.gpu.search_cohort_size: null`) from the eight-thread packed-block threshold (`max(128, 2 * SM) * 8`, capped at 8,192) instead of multiplying by `MaxBlocksPerMultiprocessor`, avoiding 8,192-candidate startup cohorts on GPUs that already select eight-thread packed blocks at 1,024–2,720 candidates. Also bound automatic `max`-mode producer cohort widths and per-dataset tuner ceilings across CUDA, ROCm, and Metal suites by the lowest physical dispatch ceiling (`history_dispatch_ceiling`) discovered across prepared datasets, restarting wider sibling controllers when that ceiling drops.
- Refuse `history_scope=all` for Binance, Bitget, Bybit, Gate.io, Hyperliquid, KuCoin, OKX, and WEEX fill caches. An omitted time range on those venues covers only a default window or a non-exhaustive recent page, so that scope cannot certify full account history. Case and surrounding whitespace are refused the same way and do not change the cached scope. A persisted `history_scope=all` on those bounded-window venues is treated as unproven on read and does not certify coverage. Binance still paginates a full omitted income or trade page by re-reading the last seven days through now plus one hour. A short omitted-range page still returns in one request. Stalled pagination, a full page that cannot prove its boundary millisecond, a saturated millisecond, a missing timestamp, a row outside that window, a truncated unbounded fetch, a shutdown during trade history, or a symbol-provider failure stay unproven and do not mark full history. Ordinary advancing multi-page fetches still certify their window.
- Make GPU replay honor `global_warmup_bars == 0` as Rust's automatic warmup instead of trading after one bar. It resolves that warmup from the submitted payload, including unstuck spans unless every coin and side already stores the matching price spans. A candidate that changes a warmup input, or that would activate the first adverse-RMS cooldown consumer or deactivate the last one and restore the automatic sentinel, fails closed. Span aggregates saturate the way Rust casts to `usize`, and a warmup that leaves no evaluated interval is reported that way instead of overflowing int32 shader arguments. Missing, negative, or non-integer `global_warmup_bars` still fails closed.
- Fix `python3 run_with_logging.py <command>` failing to import `logging_setup`; the wrapper now also logs undecodable child output as backslash escapes and exits `128+N` when the child is killed by signal `N`.
- Keep profitable ordinary closes eligible when fill history is unconfirmed or realized PnL is unavailable. Restrict cooldown entries, disable auto-unstuck and apply a zero loss budget to an enabled realized-loss gate. Unavailable HSL scopes plan in take-profit-only mode with active entry cancellation. A missing flat-symbol quote no longer blocks minimum-cost and ordinary quote preparation for held symbols. Both paths report new quote outages immediately and repeat unchanged warnings at most once per minute. A missing pre-create quote skips orders for its symbol.
- Keep eligible reduce-only closes moving through routine balance and HSL receipt churn. After sustained planning deferrals, allow unchanged position scopes to submit independently and emit a starvation warning.
- Report per-side close availability independently of symbol tradability and raise an alarm when a held position has unavailable closes, or lacks a confirmed resting close while continuously deferred, for more than ten minutes. When the configured realized-loss gate withholds all planned closes for a side, keep its risk warning visible and start a fresh watchdog interval once a close becomes eligible again.
- Certify fill-history `covered_start_ms` (promoting `history_scope` from `unknown` to `window` while preserving `all`) after clean open-ended `since_ms` refreshes in `Passivbot.update_pnls()`, respecting Bitget UTA retention/observation semantics, known-gap repair, and fail-closed error handling. Skip redundant full-window backfills during periodic HSL history refreshes once canonical fill-history coverage already proves the HSL horizon with no overlapping gaps, while still triggering window repair whenever coverage is unproven or gaps exist.
- When trailing extrema are unavailable, place a passive take-profit close if the current threshold is positive. If required close inputs or a positive fallback threshold are unavailable, suppress new entries on the affected position side and preserve valid resting reduce-only closes up to the held size. Panic flattening retains priority.
- Bound live trailing anchor confirmation to 15 seconds and keep trailing available across historical entry-price discrepancies and gaps in finalized candles.
- Remove the unused legacy interactive HTML plotting module and its `pyecharts` requirement from
  the full and development install profiles and the CLI dependency checks.
- Compile GPU optimizer replay on AMD ROCm with compatible PyTorch and CuPy builds,
  defaulting to conservative tuning, and enable bounded opt-in AMD ROCm `max` replay
  with vendor-specific candidate limits, scratch-pressure narrowing and streaming, and
  guarded four-lane gfx1030 single-side Trailing Martingale replay, while preserving
  conservative ROCm and NVIDIA shared-state code generation. Use `-O1` for HIP whole-range
  native replay shaders to prevent hipRTC illegal-address faults, and treat missing PyTorch
  or accelerator availability probes as unavailable so CPU-only installations and
  lightweight runtimes do not fail during runner construction.
- Make the legacy `src/pareto_store.py` inspector reject invalid `-l` expressions with exit 2 (including empty metric names and non-finite thresholds) instead of skipping them, and exit 1 when any entry file fails to load (naming the file) or no Pareto points remain, including for an empty directory or a fully filtered front.
- Preserve coin-aligned `inception_timestamps_ms` when subsetting or reordering backtest payloads via `subset_backtest_payload()`, rejecting misaligned or non-sequence inception vectors so subset and permuted backtests apply each coin's actual minimum-age eligibility.
- Keep Gate.io reducing close fills from storing missing finished-order PnL as authoritative zero. A reducing close is a nonzero `close_size` (long closes are negative; short closes are positive) or reduce-only. An incomplete closed-order scan is unavailable, and a matched order without an explicit finite PnL stays pending. Explicit zero remains authoritative. A reduce-only order still resting with a partial fill no longer blocks fill refreshes: a per-order lookup that proves it open and partially filled keeps its fills pending until it finishes, while a reducing order that is neither finished nor proven open, or whose lookup fails, still makes the refresh unavailable. Finished-order PnL is now split by the order's total filled quantity, so a refresh holding only some of its fills cannot over-attribute PnL.
- Replace multiplicative volatility-distance scaling with one additive formula (`distance = base + max(0, s1h * L1h + s1m * L1m + sWE * w)`) across Trailing Martingale entries, Trailing Martingale close retracements, and EMA Anchor offsets (CPU, Metal, and generated CUDA). The four TM entry and close bases become `threshold_base` and `retracement_base`, EMA Anchor `offset_fraction` becomes `offset_base`, and the affected `*_coefficient` fields become `*_slope`. Normal loading and optimizer resume reject pre-change names with migration instructions, including configs that set only an old base. `passivbot tool migrate-config-v9` converts released v8 and pre-change v9 configs using inherited per-coin values and product-envelope optimizer bounds. EMA Anchor 1h log-range span seed bounds are `[1, 3600]`. The 1h and 1m strategy log-range EMAs accumulate bias-corrected `(num, den)` values, changing warmup behavior. Trailing activation, EMA Anchor readiness, and one-way arbitration use effective distances. A volatility-dependent zero distance on a flat series defers the affected intent with `StrategyInputUnavailable`.
- Support verified intermediate v8 config schemas (`v8.2.0`, `v8.3.0`, `v8.4.0`, and `v8.5.0`)
  directly in `passivbot tool migrate-config-v9`, including `--best-effort` conversions.
- Target 50 ms GPU replay slices for desktop use on Metal and CUDA and one-second
  slices in max mode. Reuse slice calibration within each compiled kernel variant and
  cap the predicted rate for narrower batches at the measured rate. Pack wide CUDA
  desktop batches, admit Metal max scratch from live memory headroom, and try at most
  one Metal max midpoint after a failed growth trial.
- Let Metal `max` retain larger GPU inputs while leaving room for upload staging,
  preparation, and scratch when choosing resident transport. Size parallel preparation using
  performance cores and shared metadata, narrowing the startup window only when no parallel
  pool fits and guarding growth beyond that window when the pool cannot fit at the ceiling.
  Batch Metal dataset upload waits into staging windows of up to 64 MiB.
- Improve GPU backtest executor throughput with bounded active-dataset locality that gives ready
  full batches precedence over partial resident batches within a cross-switch bypass cap,
  active-stream coalescing that absorbs brief host jitter while preserving the ordinary
  arrival-gap tail for fresh single requests, and fast flat-scalar
  snapshots that preserve aliases and cycles when copying nested request or result data.
- Reduce Metal and CUDA replay memory for EMA Anchor and Trailing Martingale with smaller
  coin capacity buckets and compact state for aggregate or disabled equity hard stops.
  Specialize single-side Metal replays and omit EMA Anchor coin override lookups when all
  overrides are absent.
- Reduce GPU optimizer replay overhead with compact chunk status transfers, core-only result
  decoding, and native array-based decimal and metric processing.
- Reduce Metal and CUDA replay work for coin-level equity hard stops, decimal rounding,
  adaptive timing, recursive closes, and continuation chunks.
- Preserve validated screening-stage rows across wide GPU screening cohorts until promotion
  consumes them. Retain up to 32,768 rows and an estimated 64 MiB per cohort, prune to
  survivors at promotion, and release retained rows after full-stage evaluation. Promotion
  replays any missing rows. The two session caches each default to 1,024 entries.
- Live console summaries show delayed fill refreshes, deferred close submissions and heartbeat anomalies. Routine order and startup diagnostics are quieter, and fill telemetry includes available exchange order IDs.
- Reduce monitor probe, WebSocket replay, and archive maintenance overhead. Keep aggregate
  WebSockets subscribed as bots come online, and bound completed-candle catch-up to 48 hours.
  Record build-time Git identity in installed wheels and Rust source fingerprints in direct builds.

- Protect Pareto inputs and existing market-cap lists during tool failures, keep
  the requested number of valid Pareto members during pruning, and rank dashboard
  results by their configured metric goals. Verify prepared HLCV manifests and
  historical shard hashes, and rebuild candle index metadata during repair while
  preserving valid shard paths and recalculating the final timestamp when repair
  realigns and deletes its source shard. Route fill refresh and futures balance lookups to
  the correct account APIs, cancel active fill refreshes on dashboard shutdown,
  and fix direct and source-module tool launches. Legacy candle padding
  now requires `--apply`, and legacy Pareto metrics require replay.
- Back off repeated OHLCV transport failures and Bitunix candle WebSocket reconnects. Reject malformed
  REST candles, honor native candle corrections and 1m RAM retention, preserve historical request
  coverage through cache pruning, and scope synthetic gap tradeability to eligible Hyperliquid
  stock perps.

- Prioritize uncovered position closes during ordinary execution and preserve reduce-only orders when venue order caps bind. Keep postponed cancels behind account confirmation when a priority create may have placed or filled an order. Reuse prepared market inputs across compatible account updates.
- Tighten fill-history coverage checks and preserve individual Bybit executions and their first-ingestion provenance for risk accounting.
  Retry OKX rate limits per page and reject contradictory KuCoin reduce-only cache evidence.
- Retry unfinished monitor rows after append, including split UTF-8 characters. Preserve row
  boundaries on relay startup and resume rotated event and history files from the beginning even
  when the filesystem reuses an inode. The publisher recreates current files before compression.

- Ship the monitor dashboard and fills-report assets in wheel and Docker builds. Native wheels
  declare the stable Python 3.12 ABI.

- Align CUDA input budgeting with ancestor memory cgroup headroom independently of CPU quotas, use a zero resident-input allowance when memory limits cannot be read, retry preparation worker admission after transient pressure, and distinguish ROCm in saved GPU fitness.

- Value BTC collateral at the last completed quote for backtest fills, index coin HSL scopes, and align live and GPU cooldown rounding with Rust. Recursive GPU closes retain proven venue ticks. GPU parity checks now compare liquidation outcomes and optimizer benchmarks apply singleton limit reducers.

- Fix OKX hedge-close attribution and keep failed leverage or margin setup retryable on Binance,
  Bitget, OKX, and KuCoin while allowing eligible reduce-only closes. Recognize the OKX
  Portfolio Margin cross-leverage restriction. Validate Bitget and Hyperliquid positions,
  use Bitget's realized wallet balance, and include flat-position unrealized PnL in the
  Hyperliquid unified wallet calculation. Reject incomplete KuCoin order or CCXT candle
  pages, invalid KuCoin balances, and missing Bitunix fill quantities. Use Binance book
  midpoints and report Hyperliquid minimum-cost rejections after adjusting the next plan.

- Report the time since the last accepted ordinary plan and distinguish slow preparation from a
  stall. Record each discarded ordinary attempt in diagnostics while keeping staged readiness
  reminders throttled.

- Preserve Hyperliquid’s weighted entry price across fills when verified history connects them to a flat opening. Lookback and gap repairs also update affected later cache days. A verified partial close keeps that entry price for later additions (preserving proven `pprice` across tiny remainders), confirms reported zero native `closedPnl` only at breakeven, and falls back to explicit CCXT `pnl` when native `closedPnl` is empty. When the cache starts mid-position, the partial close's reported realized PnL can establish the entry price instead, so the bot no longer falls back to a drifted price. Split zero-crossing flips into separate close and opening legs with exact fee conservation (`open_fee = total - close_fee`), expand legacy coalesced flip rows from retained execution evidence, and automatically migrate exact legacy proportional split-leg cache fees on load.

- When Hyperliquid candidates exceed the create batch cap, prioritize admitted limit
  closes for confirmed uncovered positions after risk-critical orders. The realized-loss
  gate preserves native allocation ordering. Capacity events explain deferred ordinary closes.

- Reduce native GPU CPU-preparation overhead by sharing exact immutable declarations and bindings, avoiding discarded policy-origin projections, and reusing operation-scoped universe views. Preserve mutable/foreign copy isolation, including custom resolvers before inactive-strategy pruning, and source reconciliation.

- Own canonical export declarations per native GPU run and prepare optional validated result sources on the existing CPU planners. Compact record transport retains parent-side authority, fallback/error behavior, ordered records, counters and checkpoints.

- Recognize mounted legacy CPU/memory controls when a hybrid cgroup host exposes an unmounted unified hierarchy. Admit up to twelve CUDA preparation workers when CPU, memory and candidate demand allow, without shrinking previously qualified admission windows.

- Ctrl-C now interrupts a running native backtest within about 1,024 simulated bars
  instead of after the whole simulation.

- Add the `fills` backtest report group (`--plots fills`). It writes
  `reports/fills.html`, a self-contained interactive page showing candles, fills,
  position prices, wallet exposure, position episodes, exit anatomy and a grouped fill
  ledger. It adapts to dense, multi-coin and hedge-mode runs. Regenerate it for saved
  results with `passivbot tool backtest-report RUN --plots fills`, and narrow it with
  `--fills-coins`, `--fills-start` and `--fills-end`.

- Keep HSL account-generation changes and concurrent input warnings visible in
  the console and its fallback. Compact replaced observations only for pure expiry.

- On Binance, Bitunix, and OKX, prioritize eligible limit closes for confirmed
  uncovered positions ahead of ordinary entries even when the plan fits the
  creation cap. Bitunix requires a sole close in the original plan. Serial
  confirmation, risk-critical priority, and native loss allocation still apply.

- Fix Bitget UTA fill-history traversal at the 90-day boundary and accept the
  exchange's successful empty-page response with explicit null fills and cursor.

- Seed a cold OKX hourly candle cache with one finalized tail request when its
  first live history page is empty. Required hourly EMAs still need complete
  coverage.

- On Hyperliquid, round the derived account balance (equity minus uPnL) to the
  exchange's 8-decimal USDC precision. Floating-point residue from the
  subtraction previously made an unchanged balance differ between reads by about
  1e-11, which discarded otherwise valid ordinary plans as `raw_balance_changed`.

- Let monitor WebSocket writers drain between live poll batches so a ready client
  can receive event and history bursts without a spurious resync.

- Preserve `CloseAutoReduceWelLong` and `CloseAutoReduceWelShort` order types when
  a Trailing Martingale grid close merges at the same price as a WEL auto-reduce
  close (in both CPU Rust and GPU replay), so merged WEL reductions retain
  protective reducer semantics.

- Let live and replay foragers exclude individual candidates with unavailable RMS
  history, so healthy candidates can fill open slots. Live ranking waits for the
  initial candidate refresh pass and reports feature exclusions and sustained
  free slots without entries.
- Read RMS through the canonical one-minute candle cache. Verified no-trade minutes
  can contribute zero returns, and deep repair uses venue-sized pages under the
  forager request budget. The RMS window still spans 20 times the configured EMA span.
  OKX one-minute requests use the CCXT adapter's 300-candle limit.

- Refresh `configs/examples/ema_anchor_long.json` with updated EMA Anchor,
  forager, entry-cooldown, risk (`max_positions: 3`, tighter
  `we_excess_allowance_fraction: 0.185`), and portfolio loss-gate parameters
  (`max_realized_drawdown_fraction: 0.002`), raise `minimum_coin_age_days` to
  `180`, remove `BTW` from the universe and suite subsets, align backtest fill
  buffer (`0.0005`), min-cost filtering, and cost-stress maker fee (`0.0008`),
  and broaden optimizer bounds, limits, and search budget (`iters: 8192`,
  `population_size: 256`).

- Preserve explicit null values for nullable settings in cleaned configurations
  and optimizer results so runs with automatic population sizing can resume.

- On Hyperliquid with HSL enabled, schedule routine fill refreshes after prepared
  ordinary order attempts when fill inputs are ready. This prevents the bot's own
  refresh from repeatedly invalidating entry creates queued for submission.

- Finalize v9 risk configuration under `bot.*.risk`. Unstuck and the optional
  portfolio loss gate share one realized-loss memory. Enable the gate explicitly
  and supply a cap in `[0, 1)`. Atomic overrides of the gate or an enclosing object also
  require explicit enablement. The v8 converter emits the final layout directly.
- Size close orders in Rust against available loss allowance and venue limits.
  Unstuck targets the exposure threshold. Live admission reserves outstanding
  close losses across symbols and sides, and reconciles conflicting replacements
  before creating them. Bounded exchange lookups can recover closes canceled
  before the open-order refresh. A warning identifies ambiguous or contradictory close
  reservation evidence when it defers a write. Zero-loss limit closes retain order-match
  tolerance when both projections agree. Metal, NVIDIA CUDA and AMD ROCm replay support
  v9 close sizing for EMA Anchor and Trailing Martingale, including exposure-targeted
  unstuck and the portfolio loss gate.
  Close allocation uses the same rounded priority ranks and stable tie-breaks on CPU and GPU.

- Update the Trailing Martingale starter universe and suite subsets. Add ETC and
  TRX and remove ATOM, BTW, CC, KAS, and RENDER. Resolve verified TRX asset age
  for Binance and Bybit perpetuals.

- Recognize reviewed Hyperliquid crypto assets when CCXT returns numeric market
  IDs. Validate the matching instrument metadata before resolving coin-age
  evidence, including offline, so positive minimum-age filters can admit them.

- Coalesce repeated live RMS candle-read warnings and staged account-refresh
  progress messages while retaining detailed diagnostics. Use a compact warning
  for HSL input expiry without an additional unavailable or RED condition.

- Label pre-submit live order summaries as create candidates, including market orders.
  Use execution outcomes to see which orders were acknowledged, skipped, or deferred.

- Back off Bitget UTA entry submissions for 60 seconds after an insufficient-margin
  rejection for that symbol and position side, while keeping the bot online to
  manage existing positions. Deferred entries leave create-batch slots available
  for other orders. Structured execution events report the retry interval and the
  time remaining on skipped submissions.

- Apply the same punctuation boundaries to Bearer and Basic authentication values
  and other credential echoes. Drop diagnostic reasons when a payload delimiter
  interrupts an unfinished quoted value.

- Prevent credential values starting with punctuation or containing a payload delimiter
  from appearing in live exchange diagnostics.

- Redact ambiguously quoted credentials and credentials echoed before negative validity
  messages in live exchange diagnostics.

- Redact authorization and cookie values echoed without field separators in exchange errors.
  Bound credential-label matching on long reasons and preserve common stock rejection messages.

- Include sanitized Hyperliquid rejection reasons in live order events, including an
  unrecognized API wallet. Preserve useful rejection wording and redact authentication
  values and embedded request payloads.

- Stop the live process after sustained order creation failure. Five or more failed creates
  with a failed attempt at least one hour into the streak trigger a nonzero exit, with bounded
  confirmation for ambiguous results. A confirmed Hyperliquid API-wallet rejection stops
  immediately with an actionable event.

- Use each suite scenario’s start for trading and scoring when reusing a
  prepared OHLCV dataset.

- Reduce CPU spent matching finalized live websocket candle candidates against
  canonical history. Preserve strict disk verification and successor proof.

- Keep live forager RMS ranking available from complete local candles or a
  recent valid score when remote candle work times out. Repair missing RMS
  candle history in the background even when the latest candle is fresh.

- Let explicitly selected OHLCV directories define each coin's simulation window.
  Warn and record the requested and available starts when history begins late.
  BTC benchmarks still require coverage across the full prepared range.

- Reject unreadable or empty external daily candle files unless a healthy
  same-day alternative is available. Invalidate prepared caches when selected
  external coin or BTC candle files change.

- Warn when an individual coin lacks enough candles to trade after warmup.

- Retry a KuCoin Futures private read once with a fresh signature when KuCoin
  rejects its request timestamp. Persistent timestamp errors still surface to the bot.

- Verify KuCoin Futures hedge mode with a read before changing it. Skip the
  configuration write when hedge mode is already active and verify any switch.

- Answer WebSocket heartbeats while monitor streams are idle and release subscriptions
  when their clients disconnect.

- Buffer live monitor messages during connection replay so events published while
  initial data is being sent reach the connected client.

- Keep hourly monitor candle history current from complete cached minute windows when
  native hourly candles have not been published. Tag these observations as minute rollups
  and keep late native hours available.

- Select backtest plots with `--plots` and cap the optimizer seed shortlist with
  `--compress-starting-configs`. Remove the duplicate flags.

- Use `reducer` in CLI limit expressions and objects, and a JSON or HJSON list
  with `--limits`. Use `passivbot tool pareto` and `passivbot tool pareto-analyze`
  for Pareto selection and analysis. Developer exchange probes remain directly
  callable and have their own section in the tools guide.

- Include RMS directionality candle reads in the ordinary live planner's shared
  ten-second remote acquisition budget. Complete cached inputs remain usable after expiry.

- Show signed Entry Distance % in position logs and monitors, with positive values for favorable
  price moves on either side. Position telemetry uses the new scale-one
  `signed_entry_distance_fraction` field. Auto-unstuck preserves its order selection under the
  new sign convention.

- Include a wallet exposure plot in default backtest reports, with separate
  long and short series and a time-weighted exposure summary.

- Export compiled per-coin overrides in their authored form so the configuration
  can be loaded again without runtime fields.

- Use the maintained EMA when a CPU backtest or exact optimizer evaluation has
  an unused volume or log-range EMA with the same span. Affected backtests can
  produce different fills and metrics.

- Show disabled sides explicitly in the live startup banner’s position and exposure limits.

- Identify v9 development builds as `9.0.0.dev0` in package metadata, the CLI, and
  runtime manifests.

- Retain small Trailing Martingale entry EMA updates in native GPU replay to
  reduce one-tick differences in entry prices.

- Preserve completed planning, ordinary execution and protective work across the
  internal passes of an offline fake-live replay step.

- Recheck ordinary live order admission after connector queueing so a stale
  create or cancel is deferred before it reaches the exchange.

- Let Bitunix submit several planned cancellations from one fresh account read
  when hard-stop-loss protection is disabled. Cancels run serially, stop on an
  uncertain result or changed facts, and confirm account state before replanning.

- Recover Bitunix creates by exact client order ID after an uncertain response or restart.
  Defer further ordinary creates while a submitted attempt remains unresolved.

- Allow two eligible Bitunix post-only closes on separate symbols to share one fresh
  plan and one account confirmation. Journal each submission independently.

- Record ordinary close replacement timing in structured live events, from cancel
  acknowledgment through account confirmation, replanning, and create submission.

- Distinguish confirmed full close coverage from partial and unconfirmed
  coverage in close replacement diagnostics. Keep recording account
  observations after a replacement is submitted.

- Let Bitunix submit the sole planned reduce-only limit close in a confirmed
  uncovered cancel-first scope when the order churn allowance is exhausted.
  Preserve native loss-gate priority and count the attempt in rolling usage.

- Recover Binance USDⓈ-M trailing resets from a complete trade query at the exact
  position update millisecond when cached replay retains stale position residue.
  Keep trailing confirmation pending when the boundary has multiple fills or
  other conflicting evidence. The recovery leaves historical fills and PnL intact.

- Reuse validated candle shards across overlapping EMA windows and reduce work when
  merging contiguous candle rows into the live cache.

- Reuse unchanged daily candle data across different disk windows to avoid
  repeated decoding of overlapping shards.

- Persist the Bitunix pending-create journal in the documented live container
  setups so unresolved submissions survive container replacement.

- Support opt-in `optimize.gpu.tuning_mode = "max"` on Apple Silicon Metal.
  It evaluates wider seed and offspring cohorts, retains the configured parent
  population size, and checks shared memory before allocating replay scratch.
  It can prepare candidates in parallel when shared headroom permits.
  Metal users can set an explicit search cohort limit independently of dispatch sizing.

- Keep the second directional replay workspace thread-private on ROCm to avoid
  corrupted fused GPU optimizer metrics.

- Start automatic CUDA max with an admission window that preserves parallel
  candidate preparation when host memory allows. Use 16-thread blocks
  for intermediate single-sided EMA Anchor dispatches that can fill enough blocks.

- Adapt GPU warmup chunk lengths separately from active trading during automatic
  CUDA max optimization.

- Use the earliest verified price history for the asset when applying minimum coin age in live
  trading, backtests, and optimization. Recognize reviewed token migrations and exclude pre-launch
  prices. Refresh old automatic age metadata while reusing cached candles.

- Let CUDA max users cap generated search cohorts independently of GPU dispatch sizing.

- Use more CUDA lanes for wide temporal replay batches in GPU optimizer max mode.

- Add opt-in `optimize.gpu.tuning_mode = "max"` for unattended CUDA optimizations.
  It uses wider GPU batches, larger seed and offspring cohorts, and more available
  RAM and VRAM. It prepares candidates in parallel when host capacity allows.
  The default is now `"conservative"`,
  and existing `"auto"` configs still work.

- Keep prepared suite membership in a stable order across optimizer restarts.

- Let dedicated live HSL protection cancel resting entries and submit reduce-only
  panic closes while fill history settles. A protective batch can share one fresh
  account read, with current permission checked at each submission.

- Preserve the original receipt time of Bitunix and Lighter market quotes for live
  order planning and HSL. Targeted Bitunix refreshes can repair expired quotes with
  bounded depth reads, and Lighter defers when the oldest quote input has expired.

- Reduce copying when assembling candle history from cached shards.

- Reuse saved optimizer results as base configs for `passivbot optimize` and
  `passivbot download`. Saved metrics and runtime metadata are ignored, and
  config validation still rejects unknown settings.

- Require Boolean values for Boolean settings in v9 configs and overrides. Quoted
  values such as `"false"` now fail validation instead of enabling monitoring,
  raw fill payload retention, suite mode, or optimizer limits.

- Reduce CPU use when verifying unchanged fill history during empty and duplicate-only refreshes.

- Refresh the Trailing Martingale starter and inherited bot defaults for entry and close
  sizing and trailing, forager ranking, adaptive entry cooldown, excess exposure allowance,
  and unstuck. Reevaluate saved optimizer fitness against the updated native fingerprint.

- Give Pareto scatter plots a near-square plotting area. Use `pareto-plot --open` to
  recompute the CLI pick across checked scoring objectives after slider limits, export the
  retained candidates as optimizer seeds, and copy the matching selection, backtest, and
  optimization commands. For plotted metrics without a known direction, use the enabled
  floor or ceiling to orient the axis and rank the visible points.

- Restrict suite candle preparation to the configured coin universe when a source override
  names an unapproved coin.

- Show a bordered Pareto CLI comparison with exact metric keys, raw objective values, the
  next-ranked alternative, and the observed best and worst values. The report includes utility
  and normalized weights where applicable, plus copyable backtest and browser commands. Use
  `--front` for objective ranges and leaders or `--list-metrics` to find metric keys and units.

- Refit both 2D Pareto plot axes when filters change. Explore filtered candidates with metric
  profiles, bot parameter correlations, and interactive selectors for the plotted axes. Download
  the plotted-axis ranking and its settings as JSON.

- Bind the fill-events dashboard to loopback by default. Use `--host` to opt into another address.

- Omit short profit contribution from the terminal metrics table in long-only and short-only
  backtests.

- Distinguish HSL observation freshness from unavailable scopes in the console and suppress
  obsolete freshness changes already replaced by an equivalent current observation.

- Preserve live HSL marks through transient quote refresh failures until their original freshness limit.

- Run `passivbot backtest` and `passivbot optimize` without a config path using the refreshed
  long-only Trailing Martingale starter. The shipped example and in-code starter share a
  40-coin universe, adaptive cooldowns, and explicit CPU search ranges. Suite mode remains
  opt-in. Bare `passivbot live` uses the starter after the operator adds a local account
  entry named `passivbot_default`. Explicit configs still require side activation and coin
  approval for new entries. The changed native fingerprint requires reevaluation of saved optimizer
  fitness.

- Ship a long-only EMA Anchor example with an opt-in five-scenario suite and CPU optimizer bounds.

- Measure the backtest and GPU replay delisting cutoff in elapsed time. Tails longer than 24
  hours trigger the existing final-candle close policy across candle intervals.

- Skip the canonical candle index lookup when a websocket update has no finalized candle to process.

- Aggregate repeated Bitunix malformed candle warnings across websocket subscriptions.

- Keep the first Bitunix malformed-candle fallback visible and use the connector's
  periodic summary for repeats. Other receive failures retain their own warnings.

- Stream EMA Anchor tick inputs on CUDA when needed to fit long optimizer histories
  within the existing GPU memory limit.

- Keep GPU replay running when an inactive realized-loss or auto-unstuck policy carries
  an unused decay span.

- Avoid copying unrelated configuration when calculating how much fill history live entry cooldowns require.

- Omit raw open-order failures and full order payloads from live minimum-cost adjustment logs.

- Move the manual TradFi provider probe to `src/tools/probe_tradfi_providers.py` and keep
  historical depth and multi-symbol probes on the selected provider.

- Skip constructing unused per-gap detail rows when reporting completed-candle health.

- Reduce CPU work when finding missing minute candles and reading known-gap metadata.

- Fail fast on candle index write contention so another cache writer cannot block the live loop.
- Preserve candle index write contention errors during fetch-lock cleanup so callers can handle
  the underlying persistence failure.

- Batch one-minute REST candle index updates, keep unchanged shards, and reuse
  the index during each candle health read.

- Preserve candle fetch-lock file identity across releases and restarts so shared-cache writers
  keep using the same lock.

- Stage the final index checkpoint of an empty REST candle refresh off the event loop and reject
  publication if the index changed while staging.

- Skip an unused gap scan when preparing provisional candle continuity.

- Summarize sustained ordinary planning delays and their recovery in the live console.

- Let ordinary live planning briefly join an in-flight required fill
  confirmation before deferring for missing fills.

- Skip formatting and caller lookup for suppressed candle logs.

- Move routine listing-age cache progress to debug logs and keep fetch failures visible.

- Keep live HSL protection scheduled when an ordinary planning task encounters missing
  quotes or a transient connection failure.

- Let ordinary planning with HSL disabled rejoin an in-flight account refresh once if
  it overlaps final input preparation, with the existing freshness and protection checks.

- Show maximum strategy-equity recovery time in days alongside maximum drawdown in the equity report.

- Make live health summaries easier to scan and log the first accepted plan separately from startup checks.

- Avoid a duplicate shard index scan when checking deferred candle gaps in a read cohort.

- Reduce repeated candle index checks within EMA preparation and candle reads.

- Clarify partial order-wave outcomes and move routine order-plan and websocket refresh detail to debug logs.

- Report the order-churn blocker when the live console warns about a delayed close replacement.

- Preserve tagged v8.0 and v8.1 defaults and search domains during explicit v9 migration.
  Require a verified source schema, an explicit unified HSL portfolio policy, and
  acknowledgment before removing a permanent-stop policy. Require materialization or
  explicit re-authoring for v8.0 coin file references and previously ignored coin controls.

- Verify the installed wheel's Rust source fingerprint and binary against the package build
  record. Offline backtests and optimization can record native provenance outside a checkout.

- Let Pareto tools minimize saved peak recovery days when requested as an objective, even when
  the optimizer did not score it. Honor any direction explicitly recorded in the saved scoring.

- Preserve the original epoch, missing quote, or quote age in staged planning deferral diagnostics
  when market data recovers before the execution loop handles the failure.

- Let ordinary planning with HSL disabled join a pending account refresh before calculating
  orders, so an in-flight raw balance update does not immediately invalidate the new plan.

- Calculate ordinary live orders after the current account refresh and protective pass when
  HSL is enabled. Prepare candle and EMA inputs in the background to reduce deferrals caused
  by account updates and renewed input receipts.

- Honor request-local HTTP `Retry-After` in live current-I/O recovery, including date values,
  and keep inline transport retries from resubmitting the failed request early.

- Move the direct `packaging` dependency from the full install profile to development.
  Retiring the old dependency walker changes the evaluator source fingerprint, so saved optimizer
  fitness needs reevaluation when adopting this revision.

- Remove the unused Rust `memmap` crate from native builds. The changed native fingerprint
  requires fresh evaluation when adopting the new build for an optimizer run.

- Sign Lighter cancels and modifications with the exact order index. Indexes above the
  binary64 integer range are no longer rounded before they reach the signer.

- Fix the live Docker wheel build by copying the Rust lockfile, build script, and pinned toolchain
  into the builder stage.

- Handle SIGTERM in live runs and return a failure status for fatal errors and exhausted restart
  budgets. The shipped Compose configurations allow 60 seconds for shutdown and leave stopped
  containers for operator review.

- Force live shutdown on a second SIGINT or SIGTERM even when the event loop is blocked.

- Restrict Docker build inputs to application files. Mount credentials, configs, and runtime
  data after building. The full image uses the locked Python package build and retains its
  source-script entrypoints.

- Remove unused `colorama`, `dictdiffer`, and `websockets` requirements from the full and
  development install profiles and the CLI dependency checks.

- Defer live decisions when a CCXT position snapshot lacks valid size, entry price, or position
  side. Preserve unknown PnL in generic trade history and require explicit fill position sides.

- Validate the CCXT version for installed wheels using Passivbot's package metadata.

- Drop the unused Numba dependency from Python 3.12 installations.

- Reduce repeated candle shard parsing in larger live cohorts by retaining more parsed
  ranges within the existing 8 MiB row budget.

- Keep monitor output valid strict JSON: report unavailable trailing diagnostic prices explicitly
  instead of publishing infinity from uninitialized extrema or arithmetic overflow. Reject other
  non-finite snapshot, event and history writes visibly while preserving the previous valid data
  and allowing subsequent writes to recover. Preserve native trading inputs and order behavior.

- Reduce live HSL CPU use for long retained histories. Replay reuses typed price, fill, and
  risk-budget facts, avoids repeated JSON decoding, and keeps the encoded cache bounded.
  The changed native fingerprint requires reevaluating saved optimizer fitness.

- Select suite datasets using executable exchange identities and each combined
  dataset's configured source pool. Preserve single-exchange history, combined
  portfolios, and saved input fingerprints when scenarios add exchanges or use
  market settings from another venue. Align preload dates, coins, and scenario
  history demand with the selected portfolios.

- Compute the live initial-entry minimum cost from the plan's current quote and exchange rules.

- Defer ordinary planning when its captured quotes expire or required snapshot inputs are absent,
  preserving the failed cohort's diagnostic details and retrying without restarting the bot.
  Preserve failure propagation for unrelated errors and malformed native results, including in
  protective planning.

- Pause new entries only on a Bitunix market returning structured product-admission error `710003`,
  using the existing configurable symbol cooldown. Preserve the failed write's error accounting
  and reconciliation, other markets, and management of existing positions.

- Preserve the ordinary planning quote cohort when a passive single-symbol HSL quote read finishes.

- Service an ordinary plan that finishes during account refresh or protection before the
  execution loop waits for its next cycle, with the same receipt and order-admission checks.

- Recheck a ready ordinary plan blocked only by account receipt expiry after the scheduled
  account refresh and protective pass, with the same exact facts and admission requirements.

- Identify which account facts changed when live ordinary order planning defers.

- Join an in-flight account refresh before choosing which HSL fill task ordinary preparation
  can wait for. Give that task a bounded opportunity to finish before acquiring quotes.
  Record the handoff route, account receipt freshness and confirmation status, and reconciled
  create and cancel counts when a ready plan is rejected or aged.

- Keep ordinary HSL planning live when unchanged fill observations renew during slow market-data
  preparation. Derive trailing inputs from the current cohort after remote acquisition, preserve
  strict receipt checks through execution, release retired plan history, and report discard reasons.

- Correct Bitget Classic hedge closes and one-way forced closes so position sizes and
  trailing confirmation follow the affected position. Reconstruct cached fills from retained
  exchange executions on startup.

- Require position-side evidence for break-even OKX net-mode fills before confirming fill
  history. Recheck cached net-mode fill attribution from the original exchange rows.

- Keep Bitget, Bybit, Hyperliquid, and OKX fill history retryable when the pagination limit
  leaves the requested range unproven. Reject fills with unresolved position sides before
  replay, while preserving Binance income-only accounting records.

- Traverse Bitget Classic and UTA fills by cursor within each requested time window, including
  executions sharing the same millisecond. Malformed pages defer fill-dependent actions. Existing
  Bitget caches retain their rows and recheck their lookback coverage on the next request.
  Use a bounded lookback for Bitget coverage. UTA can verify 90 days on a cold start and extend
  previously certified history when its retained window still covers the intervening gap.

- Reuse proven fill history when a refresh returns only exact duplicates, while still checking
  disk state, coverage, and fresh exchange receipts.

- Attribute Hyperliquid perpetual fills from the signed exchange position before execution.
  Preserve both legs of a position flip with one allocation of reported PnL and fees, and
  exclude spot fills from perpetual replay.

- Skip the missing-PnL replay when all refreshed fills already have resolved realized PnL.

- Reduce native HSL replay CPU on dense retained fill and account histories by indexing execution
  clocks for causal replay. The changed native fingerprint requires reevaluation of saved optimizer
  fitness.

- Back off after live exchange transport errors and report prolonged outages without repeatedly
  rebuilding the bot during a rate limit or maintenance window.

- Report asynchronous background failures separately from the execution restart budget,
  redact callback diagnostics, and label health cycle timestamps as observation ages.
  Preserve immediate mode recovery messages with bounded grouped transitions and HSL
  unavailability reasons, suppress empty forager selection chatter caused only by slot changes,
  and label pre-acknowledgement order messages as submissions.
- Cap allowance-scaled auto-unstuck closes at the remaining position size on both sides.

- Show live unstuck diagnostics after startup, on meaningful state changes, and every
  20 minutes: native loss allowance, eligibility and waiting reasons, selected closes,
  and open-order state. Keep repeated observations quiet and label stale plans.

- Distinguish unavailable monitor indicators from observed zero values, retain canonical fractional
  spans and input capture ages, and show ordinary computation modes/permissions separately from
  protective HSL observations. Include current confirmation epochs and dated cancel-first outcomes.
  Reject unavailable snapshot indicators in the trailing diagnostic tool instead of using zeros,
  including required 1m values omitted by older snapshots.
  Keep unused log-range dimensions explicitly optional per branch and derive ordinary computation
  expiry from its consumed account and complete quote receipts under their respective freshness limits.
  Distinguish completed ordinary execution paths from skipped plans even when integer timing is zero.

- Add optional `--disabled-sides` and `--bot-layout` refactoring to `migrate-config-v9`
  and `clean-config`, allowing dormant profiles to be retained or omitted and directional
  settings to use shared or side-owned layouts. Preserve existing output by default and
  reject refactoring that conflicts with reachable scenarios or optimizer policy.

- Compute explicitly requested Pareto limit reducers from saved scenario values, so
  limits such as worst-scenario drawdown work even when only mean statistics were saved.
  Reject incomplete scenario inputs instead of falling back to an aggregate.

- Share the Pareto CLI ranking with the offline HTML viewer and distinguish it from the
  closest point on the plotted axes. Add fixed raw scales, directional aspiration targets,
  preference sensitivity, and a versioned ranking record with optional native CPU replay evidence.

- Use 24-character hash prefixes for new Pareto result filenames, with longer names on collision.
  Show the same names in the CLI and HTML viewer and abbreviate older names without renaming files.

- Remove the empty `legacy_config_paths` and `mirror_from` fields from native
  strategy parameter metadata and retire `filter_volatility_drop_pct` from the
  native order-planning input.

- Speed up `migrate-config-v9` validation of scenario-heavy configs with inline coin
  strategy overrides and show progress during slow conversions.

- Let `migrate-config-v9 --best-effort` report and remove redundant backtest coin
  snapshots from plain v8 configs and discard known runtime metadata from saved results,
  including referenced coin files.

- Allow `compose-coin-overrides` to load saved optimizer and backtest results directly
  as single-coin inputs or master configs, removing known result metadata before strict validation.

- Reject Bybit and OKX position snapshots with missing held-position size, side,
  or entry price so incomplete account data cannot reach live planning. Bybit
  follows position cursors even when a page has no new held positions.

- Use port 443 for official OKX production and demo WebSocket URLs, avoiding
  retired-port notices that disrupt private authentication and candle streams.
  Explicit custom endpoint overrides remain authoritative.
- Cancel and await listing-history child tasks before closing their clients on
  cancellation or timeout, and close clients whose market discovery failed. Reuse
  loaded market snapshots and page Gate daily history forward to discover contracts
  listed beyond the first bounded page.

- Use elapsed monotonic time for live execution and retry waits so delayed event-loop
  wakeups count toward the requested delay. Keep the existing shutdown checks.

- Include bounded structural reasons when rejecting malformed Bitunix candle
  updates, without exposing raw field contents or relaxing candle validation.
- Fetch real KuCoin futures bid/ask quotes and last trades from the bulk ticker
  endpoint instead of substituting contract statistics or last price for missing quotes.

- Verify bounded source-leading candle unavailability with explicit public intervals and
  a matching historical control, without treating missing candles as market inception
  or changing coin-age facts. Unknown prefixes and incomplete offline proofs still fail closed.
  Combined online preparation retains a usable approved source when another source has
  unverified history; unexpected selection-source errors propagate instead of silently dropping coins.
  Raw online verification respects catalog retry deadlines and forced refresh; offline/cache-only
  proof reuse and verified prepared input snapshots remain available.
  Prior proof provenance stays bounded, and genuine earlier-row repairs permit only bounded,
  monotonic continuation of remaining source-history verification.

- Stream large CUDA Trailing Martingale tick inputs in bounded time chunks and
  compact one-minute hourly observations, allowing longer histories within the
  existing memory guard while preserving continuous account state and replay values.

- Verify an optional completed preparation manifest before optimizer evaluation and
  record input preparation plus the actual search algorithm, population and seed facts
  in new sessions, without changing fitness identity or backfilling legacy runs.

- Give the automatic GPU optimizer room to queue the scenario requests for its bounded
  candidate window, reducing fragmented replays in suites while keeping dispatch limits.

- Bound archive discovery for unknown leading candle gaps, respect source-bound
  history limits before archive scheduling, and support public REST-only simulation
  acquisition without relaxing coverage checks or offline behavior. Simulation listing boundaries
  now require independent venue/contract launch metadata rather than a first observed candle;
  versioned preparation and offline proofs prevent reuse of older weak boundary attestations.

- Leave unrecorded internal candle outages unavailable instead of interpreting
  missing gap metadata as no-trade history. Keep bounded provisional continuity
  explicit, and reject malformed KuCoin source rows as no-trade evidence.
- Break periodic candle-cache health counts down by timeframe so hourly rollover
  gaps remain distinguishable from missing one-minute history.
- Reduce recent candle-gap query overhead by limiting metadata normalization to
  overlapping history, preserving complete outage bounds, current retry epochs
  and externally updated indexes.

- Bound live EMA and warmup remote-candle acquisition passes so slow pagination,
  retries, and lock contention leave missing inputs scoped to their consumers
  instead of indefinitely delaying ordinary planning. Preserve completed pages
  for retry and keep nonblocking fetch-lock ownership cancellation-safe.
- Keep background candidate candle repair running when ordinary planning cannot
  reach order admission, preserving fetch budgets, strict input readiness and the
  complete ranking cohort.

- Add offline portable data-cache snapshots with verified artifact transfer, catalog path relocation, conflict refusal, and rollback-protected imports.

- Prepare optimizer suites and maximum searched warmup with `download --for-optimize`,
  inspect requirements without fetching through `--plan`, and save preparation manifests.
  Version candle-cache requests and normalize numeric gap tolerance so integer and float
  spellings share one new cache identity; historical fitness and cache identities are not migrated.

- Lock Rust dependency resolution for native extension, package and CI builds so
  separate checkouts use the same declared dependencies and stale locks fail visibly.

- Clean up Rust build warnings by updating age-admission PyO3 bindings, removing
  obsolete helpers and keeping test utilities out of production builds.

- Attribute executed HSL closes to their originating controller episode on CPU,
  Metal and CUDA even when the signal recovers before fill accounting. Preserve
  trading decisions, fills and equity while correcting execution counts and
  fee-inclusive episode losses. Core metric definition version 2 requires fresh
  evaluation of saved metrics and optimizer fitness.

- Keep coins with no overlapping history inactive in backtest suite scenarios,
  instead of treating a missing edge candle as valid and failing replay.

- Save exact backtest equity and native HSL plot traces in lossless binary files,
  with automatic HSL reports and phase timings. Default to a log-scale equity and
  extrema-preserving drawdown overview; select linear scale, BTC views, fill plots
  and CSV exports explicitly. Remove cumulative PnL from backtest reports. Regenerate
  reports with `backtest-report` or inspect saved results with the local `backtest-dash`
  tool. Existing CSV result readers remain supported.

- Reduce candle-cache filesystem overhead by checking historical shard presence once per
  directory, while still detecting external deletions on the next read.

- Reduce repeated candle shard parsing by reusing bounded validated NPY headers,
  while reading current payload bytes and preserving corruption checks.

- Reduce CPU time spent synthesizing sparse one-minute candle windows. Preserve real rows,
  excluded gaps, synthetic candle provenance, and the existing readiness policy.

- Reduce standalone setup overhead with a conservative source and installed-runtime
  identity manifest. The versioned identity deliberately invalidates prior evaluation
  reuse when any Python source or installed distribution metadata changes.

- Avoid redundant full-config copies when validating ordinary HSL override paths,
  preserving selector changes, validation failures and foreign-input handling.

- Reduce GPU optimizer CPU preparation by keeping static-identity shortcuts active with
  recording metadata and avoiding redundant snapshot copies. Compare automatic batch widths
  using the fullest observed batch shape, so small cohort tails do not dilute capacity
  estimates, and require throughput preservation in either tuning direction.

- Restore `fills_gap_time_weighted_mean_hours` as a core backtest/optimizer score and limit,
  including evaluation boundaries, duplicate-timestamp neutrality, and native GPU support.

- Admit GPU starting-config cohorts independently of the later evolutionary population
  size, within the existing 1,024-candidate collection bound. Restore the population-based
  admission window after seed selection, including on resumed runs.

- Allow Metal replay batches of up to 1,024 candidates within existing scratch and work
  budgets. Shorten temporal chunks before reducing parallel candidates, and distinguish
  batch capacity from actual replay geometry in startup logs.

- Reduce repeated JSON decoding in live HSL evaluation while preserving native
  replay inputs, initializer retries, full output validation and decision payloads.

- Confirm fresh, unchanged account facts after slow ordinary HSL preparation and
  reacquire quotes for the confirmed cohort, preventing expired inputs from leaving
  ordinary management in manual mode. Changed facts or failed confirmation still defer
  the plan, while protective scheduling and write-admission checks remain independent.

- Add `hsl_execution_episode_count` as a backtest metric and optimizer limit on CPU and GPU.
  Require executed hard-stop episodes without requiring realized losses or counting unfilled triggers.

- Best-effort v8 migration infers close growth, turnover, drawdown, holding-duration and
  profit-contribution replacements, reporting unit, direction and reducer transformations.
  Remove verified unsupported objectives, limits and stale reducer rules with full warnings;
  preserve explicit replacements, strict conversion and errors for unknown or malformed policy.

- Let best-effort v8 migration infer the portfolio recovery-day maximum's core replacement,
  preserving limit thresholds and reducers while reporting changed peak-tie and flat-equity
  semantics. Strict conversion and explicit metric choices retain priority.

- Show standard backtest metrics in an aligned terminal table with five significant digits
  and percentage fractions. Omit inactive side/HSL rows only when explicitly disabled with no
  observed activity; retain full-precision values, statuses and metadata in saved results.

- Submit already-prepared GPU optimizer requests before sealing a CPU preparation window,
  avoiding unnecessary partial batches with automatic request coalescing. Preserve bounded
  admission, first-candidate streaming and explicit fixed-delay scheduling.

- Assess genuine infinite metric values against finite limits in GPU parity diagnostics.
  Preserve undefined observations as unassessed and serialize infinite violations with explicit
  mathematical status.

- Replace broad backtest/optimizer analysis with 24 versioned core metric quantities and
  requested-only bounded accumulation. Use a 365.25-day year, complete UTC daily returns for
  volatility/Sharpe/Sortino/Omega, minute path risk, unsmoothed endpoint CAGR and a single CAGR EW
  with a 180-day default half-life. No risk-free or benchmark subtraction is applied.
  Include balance-normalized daily turnover, HSL execution-episode loss maximum/mean and RED
  time, gross strategy exposure, fee-inclusive realized loss/profit and signed short profit
  contribution. Retire redundant metric families/variants; preserve both penalty directions.
  Raw statuses and definition versions guard scoring, limits and saved fitness; re-evaluate
  prior objectives and thresholds. Keep unavailable selected metrics infeasible even without
  numeric limits. Preserve factual full-precision equity exports and causal BTC quotes at
  pre-fill and early-terminal boundaries, with plot downsampling separate from saved observations.

- Remove `backtest.visible_metrics` and its console-only metric filtering. Backtests display
  their emitted analysis directly; explicit released-v8 conversion drops the retired presentation
  field, and current configs reject it.

- The offline fake runner settles ordinary writes and typed create/cancel admission deferrals
  through fresh current-account plans before advancing a market bar. It reports bounded exhaustion
  explicitly; protective passes and live execution admission remain unchanged.

- Preserve released-v8 flat strategy search bounds when unstuck EMA spans are omitted;
  convert frozen optimizer IDs before inferring the missing spans.

- Preserve released-v8 scenario-specific unstuck EMA inheritance after strategy path conversion,
  including EMA Anchor and inactive zero-span fallbacks. Explicit unstuck overrides retain precedence.

- Preserve named reducer rules when converting released-v8 `backtest.aggregate` and legacy
  suite aggregation maps. Rename supported metric selectors without changing reducer methods,
  retain custom rules, and require the existing consent for retired metric formulas.

- Name the raw GPU initial-entry allocation `initial_entry_balance_fraction`, matching the
  directional analysis metrics without changing scalar columns, values or allocation math.

- Name benchmark GPU utilization samples `global_gpu_utilization_max_percent`, preserving
  integer percentage values and the maximum across devices in each sample.

- Best-effort released-v8 migration has explicit ordinary fallbacks for four retired weighted
  metric families without EW counterparts. Report the changed recency formula and any resulting
  duplicate-objective consolidation; strict conversion and explicit formula choices retain priority.

- Hyperliquid diagnostic probes name price-distance inputs `--distance-fraction` and
  `--close-order-distance-fraction`. Values remain scale-one fractions; probe execution and
  its explicit live-mutation acknowledgement are unchanged.

- Name the monitor snapshot's hourly entry log-range EMA `entry_log_range_ema_1h`,
  matching the trailing inspector and snapshot validator. The underlying indicator is unchanged.

- Give current HSL observations explicit units: raw and smoothed signal fractions, the selected
  trigger fraction, USD drawdown memory, and signed threshold gaps. Current report percentages
  use `_percent` names without rescaling. Update native reports, live diagnostics, previews,
  plots and monitors together; trading formulas are unchanged and historical event tapes remain readable.

- Make analysis metric units explicit and put curve, position side and exponential weighting
  modifiers in a consistent order. Consolidate equivalent duration, long-PnL-share and maximum
  strategy-recovery outputs; update scoring, limits, result tools and GPU consumers without
  changing calculations or value scales. Explicit released-v8 migration emits the current names;
  best-effort EW formula choices preserve supported outer aggregate statistics.

- Align native BTC collateral inputs with `btc_collateral_target_ratio` and
  `max_usd_debt_to_wallet_value_ratio`. Preserve leveraged targets, initial allocation, top-up limits,
  uncapped debt sentinels and CPU replay values; reject retired native packet keys explicitly.
  Both ratios use total marked wallet value (USD cash plus BTC market value), excluding unrealized
  trading PnL. Released-v8 conversion emits the wallet-value name directly.

- Name native maker and taker rates explicitly as fee fractions across CPU and GPU execution.
  Preserve signed rebates, zero fees, exchange fallback and external market-cache formats;
  reject retired native fee fields without changing monetary fee outputs.

- Align native execution inputs with explicit equity-floor, near-touch, slippage and fill-buffer
  fractions. Preserve execution math, native buffer layouts and omitted optional defaults;
  reject retired raw backtest packet keys instead of silently using different defaults.

- Give native price helpers explicit fraction names, distinguish absolute relative differences
  from position-side adverse changes and order-side gaps, and use one canonical adverse-change
  helper instead of three native aliases. Calculations and invalid-input behavior are unchanged.

- Identify signed diagnostic price changes and target offsets as scale-one fractions,
  preserving monitor/trailing values and percentage display.

- Name native forager inputs by their quantities: volume and log-range EMAs, signed EMA entry
  price gaps, and absolute score-hysteresis margins. Align native ranking weights, optimizer IDs,
  replay spans and monitor fields without changing
  ranking, normalization, limits or GPU slots.
  Released-v8 native span and optimizer identifiers remain confined to explicit conversion.

- Align native unstuck fields and optimizer IDs with explicit fractions, exposure ratios and
  minute spans; name the native account loss gate `loss_gate_max_drawdown_fraction`.
  Unstuck status fields use matching fraction names. Numeric behavior, signed fees and GPU
  layouts are unchanged; explicit released-v8 migration retains its own frozen vocabulary.

- Use canonical minute and one-hour-candle EMA horizons and `log_range` sensitivities throughout
  the native strategies, optimizer coordinates and CPU/GPU packets. Remove the redundant runtime
  strategy path translation; explicit released-v8 conversion retains its own frozen names.
  Values, floating spans, initialization, formulas and parameter-column order are unchanged.
  Trailing-inspector inputs now use `--log-range-ema-1m`, `--log-range-ema-1h` and
  `--log-range-scenarios`; sensitivity flags use `--*-log-range-*-coefficient`, with the same
  numeric values.

- Align native strategy sizing, price fractions and exposure coefficients with the authored
  configuration names, including optimizer IDs, calculator keywords and trailing diagnostics.
  Trailing-inspector exposure sensitivities use `--*-exposure-ratio-coefficient` flags.
  Numeric values, calculator argument positions and GPU parameter columns are unchanged.
  Released-v8 conversion retains its frozen source vocabulary; earlier dev-v9 native names
  are unsupported.

- Align native exposure budgets, enforcer thresholds and optimizer IDs with explicit `_ratio`
  names, and excess allowances with `_fraction`. Update replay packets, GPU parameter labels,
  diagnostics and monitoring together without changing sizing, bounds or parameter slots.
  Released-v8 conversion preserves values and reports final paths; retired native names have
  no aliases.

- Name benchmark account fractions, ratios, counts and log returns explicitly; advance the
  account metric/discovery identities without changing economic calculations or converting old results.

- Align native HSL policy fields, replay inputs, optimizer IDs and GPU fixture options with
  explicit drawdown fractions and minute spans. Public configuration values and risk arithmetic
  stay unchanged; retired native names are not accepted as aliases.

- Align operational runtime IDs, balance hysteresis and fill-fee policy arguments with their
  public `_fraction` names; preserve released-v8 conversion through explicit source-name metadata.

- Make backtest quantity units explicit: BTC collateral target and USD-debt/wallet-value ratios,
  signed fee override fractions, and the starting-balance equity floor fraction. Warmup
  now uses `activation_span_fraction`; live acquisition still uses `span * (1 + r)` and
  backtest/activation still uses `span * r`, with fractional-minute caps preserved.
  Released-v8 migration emits the final names without rescaling values.

- Make optimizer prefilter assumptions explicit with `exposure_probe_fractions`,
  `adverse_directionality_score` and log-range EMA inputs. Geometry checks use `_fraction`
  metric names; measurements, rule arithmetic and the native probe protocol are unchanged.

- Spell pymoo crossover and mutation controls explicitly with `_probability`,
  `_probability_per_variable`, and `_distribution_index`. Values, automatic defaults, and
  external pymoo arguments are unchanged; released-v8 conversion reports the final paths.

- Name public candle-range indicators `log_range` across strategy horizons, forager ranking,
  and strategy distance sensitivities (using `_slope` under the additive volatility-distance
  formula above). The indicator measures the bias-corrected EMA of `ln(high / low)`.
  Released-v8 conversion emits the final public paths; earlier dev-v9 names are rejected.

- Describe strategy sizing and exposure sensitivities explicitly: trailing-martingale uses
  `reentry_qty_multiplier` and `_exposure_ratio_slope` leaves (under the additive distance
  formula above); EMA-anchor uses `entry_qty_exposure_coefficient` and
  `inventory_offset_exposure_coefficient`. Explicit v8 conversion emits the
  final names; earlier development-v9 spellings are unsupported.

- Make public risk units explicit: HSL uses `drawdown_threshold_fraction` and
  `drawdown_fraction_ema_span_minutes`, the loss gate uses `max_drawdown_fraction`, and wallet
  exposure limits use `_ratio` names. Defaults, numeric values, bounds, and native execution
  remain unchanged. Released-v8 migration reports the final names; unpublished v9 spellings
  are rejected instead of silently aliased.

- Publish immutable analysis quantity metadata and a generated reference covering units,
  denominators, observation populations, aggregation and weighting without changing formulas.

- Rename optimizer polish to `--polish-bounds-fraction`: `0.25` still narrows bounds by a
  relative half-width of 25%, without rescaling values. Perturbation helpers now distinguish
  relative fractions from probabilities of retaining an unchanged parameter.

- Use explicit `_fraction` names in backtest comparison JSON and plotting range arguments.
  Comparison values and plot slicing stay unchanged; human summaries still display percentages.
- Name crash-finder thresholds and event fields explicitly as log returns or log ratios;
  report and CSV values retain natural-log units and existing directional ranking.
- Spell scale-100 diagnostic and telemetry values with `_percent`; preserve values, rounding,
  missing-value behavior and human percentage formatting across producers and report consumers.

- Require complete config-override long-option spellings in the live, backtest and optimizer
  command parsers. Explicit short aliases remain supported; an undeclared prefix cannot silently
  select a renamed field.

- Replace `strategy_eq_underwater_pct_mean` with `pain_index_fraction_strategy_equity`, the mean
  drawdown across all recorded strategy-equity samples, and add `ulcer_index_fraction_strategy_equity`,
  their root mean square. Both use minute-level samples with standard one-minute candles,
  include zero drawdowns, and support backtest results, optimizer scoring and limits,
  suites, and GPU screening. Remove `strategy_eq_underwater_pct_median` without aliases;
  re-evaluate old thresholds and optimizer results under the new definitions.

- Automatically stream local integer tick inputs for large Metal trailing-martingale histories.
  Keep historical bars and exact bootstrap inputs available, compact one-minute hourly ranges
  without changing their values, and admit the bounded device footprint against the safety budget.

- Improve GPU width tuning for long replays using actual compilation evidence and
  bounded shorter evidence windows. Metal starts within its prepared replay ceiling
  and checks available system RAM before growing the batch.

- Skip automatic GPU width reductions that would fit every observed warm batch.
  Retain the prior width when trial batches lack evidence that the width changed dispatch size.

- Let GPU request batching learn from the first completed replay and wait for declared
  CPU preparation across cold starts, with finite accumulation deadlines and prompt sealing.

- Fix optimizer coin-override validation when dataset metadata, result paths and other
  runtime bookkeeping are present, while retaining strict rejection of unknown authored fields.

- Classify optimizer candidates with no evaluated replay interval by a native exception type.
  Unexpected native failures propagate without being mistaken for invalid candidates.

- Reduce GPU optimizer host-memory peaks with read-only file-backed candle inputs and
  bounded validation buffers. Check exact cached input sizes before decoding or packing,
  and stop memory admission failures without retrying historical downloads.

- Fix backtest and optimizer suite preparation when historical data lacks coins
  requested by a scenario. Preserve declared approval and ignore sources while
  restricting execution to available dataset columns.

- Reject backtests and optimizer runs with no active trading universe before candle preparation,
  with actionable configuration guidance instead of a traceback. Validate effective suite scenarios
  after their overrides; schema defaults and live position management remain unchanged.

- Add GPU optimizer cohort throughput diagnostics that separate candidate attempts from fresh
  request rows, CPU preparation and collection, overlapping replay work, and tuner evidence.

- Extend opt-in GPU phase profiles with host submission and synchronization-wait timing,
  requested launch shapes and compiled pipeline limits. Existing phase timings remain
  host-wall measurements rather than hardware kernel timings.

- Reduce configuration preparation copying by reusing immutable internal policy payloads;
  candidate values and exported configurations retain independent mutable state.

- Validate each referenced coin override file once per default override parse while
  preserving inline override precedence.

- Keep GPU host ADG and dependent growth metrics stable across CPU float64 batch sizes by
  evaluating each candidate's power with the same scalar arithmetic.

- Allow automatic GPU batch tuning to try a wider batch when compatible request demand falls
  between the current width and its doubled target. Physical limits, memory checks and trial
  rollback still apply.

- Accumulate GPU optimizer requests while CPU preparation is actively supplying compatible
  work, using bounded warm replay cost and producer readiness. Release partial batches when
  preparation finishes or needs results, while retaining queue pressure, cancellation and fixed-delay behavior.

- Report explicit long/short activation in the live startup banner instead of inferring it from
  exposure capacity. Both-disabled configurations report that entries are disabled while existing
  position management follows configured modes.

- Reduce repeated field-path scans during configuration validation and optimizer preparation
  with immutable catalog indexes. Each candidate still resolves and validates its own policy values.

- Resolve inheritable directional bot settings from common `bot.global` defaults and sparse
  `bot.long`/`bot.short` leaf overrides. Explicit equal values, false, zero and empty lists
  remain pins; ignored null clears while side approval null inherits. Both sides share the
  deliberately retained long starter profile, with activation still disabled by default and
  exposure budgets remaining per side. Authored exports retain inheritance and source bindings;
  optimizer results additionally retain derived values needed for ordinary replay.
  A global optimizer range owns one coordinate feeding its inheriting sides; explicit side
  ranges are independent, and omitted ranges stay fixed. Resume and execution identities retain
  this binding authority, including equal-valued side pin ownership. Prepared approvals retain
  acquisition and routing facts before ignored-coin filtering; ignore-only patches recompute
  eligibility within prepared venue and column limits without rereading source files during replay.
  Forager hysteresis now honors each resolved side policy in live,
  native backtests and supported GPU replay, with directional margins validated during config
  loading. Preflight and config diffs resolve inherited side policy, validate directional HSL in
  every scope and retain explicit declaration changes. Direct released-v8 migration materializes its
  historical directional profiles and search ranges rather than adopting the common profile.

- Require side-only activation: `bot.long.enabled` and `bot.short.enabled` each default false;
  only explicit true enables a side. Reject `bot.global.enabled` with a corrective error instead
  of inheriting activation. Other nested feature switches still inherit, and both-disabled configs
  remain valid for held-position management. Disabled sides cannot open or increase
  exposure; numeric capacities, operational modes and held-position close/protection policy remain
  separate. Zero capacity no longer implies manual mode, and existing sizing/risk gates still apply.
  Live, Rust backtests and supported GPU replay transport both strict booleans and include them in
  evaluation/replay identity. Released-v8 conversion reports both sides enabled while retaining
  frozen numeric defaults and search ranges; no unpublished-v9 migration is provided.

- Group account-wide trading controls under `bot.portfolio`: strategy selection, hedge mode,
  execution, warmup, HSL scope and explicit portfolio policy, realized-loss gate, and unstuck
  realized-memory span. Shared approval sources and forager hysteresis remain under `bot.global`.
  Optimizer bounds mirror the portfolio namespace; values, native optimizer IDs and execution
  behavior are unchanged. Released-v8 conversion reports the final paths directly, and normal
  loading rejects retired global portfolio paths.

- Move minimum coin age to `bot.long.universe.minimum_coin_age_days` and the matching short
  path. Both default to `60.0`; fractional days and zero bypass are preserved. Rust now gates
  new initial entries consistently across live/backtest/optimizer selection modes, including
  static and forced-normal selection, with exact threshold equality and unknown inception
  failing positive gates while live lookups and automatic prepared caches retry unresolved facts,
  including positive gates enabled by assigned suite scenarios after shared data preparation.
  Fact acquisition covers only approved, non-ignored coins on reachable positive-age sides;
  disjoint zero-age scenarios do not require unused listing facts. Scenario source memberships
  resolve once and remain frozen through preload and execution. Live lookup runs as a tracked,
  bounded background task so held-position planning does not wait for missing listing facts.
  Verified known inception survives unrelated
  candle-cache rebuilds, and rejected caches do not materialize large arrays first.
  Held-position management remains available. Shared history retains
  pre-eligibility warmup rather than adding age and warmup delays. Direct released-v8 migration
  copies the old live age to both sides and reports the changed admission semantics.

- Configure minimum-effective-cost filtering independently under each side's `bot.<side>.universe`.
  Both flags default to true. A null backtest override inherits them independently; an explicit
  boolean still overrides both. Live, Rust backtests and supported GPU replay use the corresponding
  flag before flat-entry selection and one-way arbitration, while held-position management and
  exchange minima are preserved. Released-v8 conversion copies and reports the shared flag to both sides.

- Add shared approval sources under `bot.global.universe.approved_coins`. Side omission/null inherits; explicit side sources replace the shared selection and empty lists approve nothing. File refresh, scenario/fixed overrides and reloadable exports preserve source binding and explicit pins; released-v8 conversion reports the final shared or directional ownership.

- Round positive fractional warmup caps upward to whole acquisition minutes in live mode,
  matching backtests: `0.5` stays capped at one minute and `5.5` allows six. Null remains uncapped;
  positive caps limit rather than extend a shorter candidate-refresh request. Live ranking
  readers now use authored fractional EMA spans instead of rounding them; uncapped candidate
  refresh retains its default minimum window.
  Native hourly alignment and independently required RMS history are unchanged.

- Preserve released-v8 example migration by discarding reported, unused backtest warmup caps
  without changing the shared live cap.
  Convert numeric fee strings to the same finite numeric values. Editor validation now accepts
  the existing `visible_metrics: null` policy for derived metrics.

- Name the live log and monitor event rotation limits `logging.max_bytes_mib`
  and `monitor.event_rotation_mib`. Both still use 1,048,576 bytes per MiB.
  The v8 migration tool converts the old field names without rescaling.

- Give EMA horizon fields and inspection context explicit `_minutes` or `_1h_candles` units, spell
  millisecond controls `_milliseconds`, and use HSL `cooldown_after_red_minutes`.
  Preserve floating values, native identifiers and candle-interval behavior;
  explicit released-v8 conversion reports the new paths.
- Name scale-one configuration shares and price offsets with `_fraction`, including strategy
  sizing, unstuck allowances, simulated fills and live fee/execution policy. Name the absolute
  Forager score gap `score_hysteresis_margin`. Values, native optimizer IDs and trading packets
  are unchanged; explicit released-v8 migration reports the new paths in every authored layer.

- Use explicit control values: `null` leaves long/short modes unforced and warmup uncapped;
  `live.startup.warmup_concurrency: "auto"` retains automatic scheduling. CLI, coin patches
  and scenario/fixed overrides share the strict domains; released-v8 migration reports
  replacement of the old empty-string and zero sentinels. Editor validation accepts the same
  supported mode shorthand, case and surrounding whitespace as the loader.

- Make public units explicit with exposure-enforcer `threshold_ratio`, warmup
  `span_multiplier` and `market_order_near_touch_fraction`. Preserve numeric values,
  native parameter identifiers and search authority; convert released v8 inputs directly.

- Add compact authored configs, resolved local policy snapshots and offline `config-explain`
  reports with declared field metadata, value sources and optimizer treatment. Preserve sparse
  search/override authority and rebase relative coin override files when compact exports move.
  Inline scoped local file sources in resolved exports and omit runtime source-path metadata
  from migrated configuration files.
- Name HSL's configured trigger `drawdown_ratio_threshold`, unstuck's EMA offset
  `ema_distance_fraction`, and HSL's aggregate side scope `position_side`. Preserve
  existing units, values and native engine identifiers through explicit adapters;
  released-v8 migration converts fields, bounds, overrides and fixed selectors.
- Group operational live configuration by account, API, candles, startup, fills, execution,
  recovery and modes. Canonical consumers, CLI flags, coin patches and diagnostics use the
  nested paths; the explicit released-v8 converter reports every relocation.

- Declare configuration field types explicitly and publish a generated field reference.
  Config exports use float spelling for balances and fractional durations independently
  of template spelling, while preserving values, sparse overrides, and integer counts.
- Add a generated v9 JSON Schema and VS Code completion for intentional config examples,
  with closed objects, sparse overrides and canonical nested optimizer bounds. Field metadata
  now documents shared optimizer bindings, coin permissions, units and validator domains;
  `passivbot tool config-schema` prints/checks the schema or describes one field, including
  from installed wheels. Fixed-runtime editor pins require dotted leaf keys, matching runtime.
- Freeze independent optimizer genes omitted from authored v9 bounds at their configured values.
  Add `tool optimizer-bounds` for explicit recommended ranges, preserve released-v8 inherited ranges
  during migration, and reject partial normalized-weight searches that would move fixed weights.
  Explicit optimizer relationships retain authority over their derived effective values.
  Validate mirrored weight domains and pins, preserve fixed raw weights with existing native
  normalization, and keep local override references valid when preset output files move.

- Pin released-v8 migration defaults independently of the current schema, distinguish omitted
  minimum-cost filtering from explicit inheritance, and preserve that inheritance in migrated exports.
- Group each side's exposure-enforcer switch, threshold, and policy under
  `risk.position_exposure_enforcer` and `risk.total_exposure_enforcer`, with matching
  optimizer-bound paths and explicit released-v8 conversion, preserving inline coin-policy
  precedence over referenced files. Native trading values are unchanged.
- Move shared strategy, universe, execution, Forager selection and warmup policy into
  `bot.portfolio`, `bot.global` and directional `bot.<side>` scopes. Keep side-specific coin-list sources
  reloadable, add `forager.always_include`, and preserve nullable simulation minimum-cost
  inheritance. Released-v8 conversion preserves forced selections through scenario and fixed
  mode replacements. Update canonical CLI paths, cleanup/preflight tools and public examples.
- Treat missing authored v9 coin-list paths as unavailable. Restrict historical
  `approved_coins_topmcap` filename substitution to the released-v8 converter and report its choice.

- Organize account-wide bot policy under `bot.portfolio`, with shared directional defaults under
  `bot.global` alongside `bot.long` and `bot.short`,
  and mirror bot parameter paths exactly in optimizer bounds, including nested forager
  score weights. Released v8 migration emits this layout; obsolete development-v9
  paths are rejected.

- Rebuild Pareto selection fronts on the active objectives after limits, normalize on that
  front, and report loaded, post-limit, and active-front counts separately. Exclude zero-weight
  metrics from weighted selection and preserve closest-target reference selection on the full pool.

- Reuse validated GPU optimizer execution identities when every registered
  scenario/exchange variant replays exactly one selected coin and a bounded
  planner-local guard proves that only finite request-owned numeric values
  changed. Preserve full cleaning for other views, changed policies and external callers.

- Generate optimizer benchmark default bounds for the selected HSL scope, so frozen
  portfolio-HSL populations can reconstruct valid search bounds without inactive side parameters.

- Preserve valid minimum-sized EMA Anchor close remainders in native GPU replay
  by subtracting uniquely recoverable venue-step counts before checking dust.

- Align prepared optimizer benchmarks with the current CPU backend interface and
  prepare the recording evaluation contract once, matching production search setup.
  Permit local Unix-domain multiprocessing IPC while retaining network rejection in
  the benchmark and its fresh CPU search workers.

- Load saved optimizer and backtest result files as backtest inputs by separating known result
  metadata from authored settings before validation. Commands printed by Pareto can
  load the selected candidate while unknown configuration fields remain errors.

- Remove the deprecated Python exchange-name wrappers. Use `to_ccxt_exchange_id`
  and `to_standard_exchange_name` for exchange-name conversion.

- Add opt-in `migrate-config-v9 --best-effort` to infer supported `_ew` replacements,
  EMA spans and changed migration policies, warning and reporting every guess while
  preserving explicit choices and strict normal loading. Preserve metric options
  when reporting a missing migration memory span.

- Preserve canonical per-coin unstuck exposure triggers in native GPU replay, including
  zero-valued overrides, while unpinned coins inherit the candidate policy.

- Assess retained HSL exposure at a sparse account-only flattening boundary before
  applying the flat account fact, so an older RED signal cannot create a cooldown
  after carried-minute recovery. Preserve causal marks, budgets and existing deadlines.

- Reduce requested GPU HSL EMA tails one scope at a time, retaining exact observed
  samples while allowing larger replay batches within the existing scratch budget.

- Speed up GPU market data preparation by reusing each coin's exact price-step conversion
  across candles and avoiding decimal formatting for representable tick counts.

- Prepare GPU market execution tick counts in Rust from original-precision candle prices
  and slippage, preventing f32 packing from selecting an adjacent venue tick for ordinary,
  HSL panic and delisting market fills. Reject unrepresentable active prices, invalidate
  older prepared layouts, and keep replay stop limits fresh when a batch shape is reused.

- Convert released v8 shared bot fields inside scenario and fixed overrides to canonical
  grouped paths, preserving authored values and strategy selectors while rejecting
  unknown fields and conflicting aliases.

- Convert released v8 GPU optimizer controls with explicit retirement reports while preserving
  current GPU settings and population precedence. Reject unknown fields and retired optimizer
  selectors instead of discarding their authority.

- Authorize routine, evidence-backed replies in existing PR review threads for assigned
  implementation and review work without per-reply approval, preserving explicit user restrictions,
  privacy boundaries and disputed-thread resolution requirements.

- Distinguish runtime crashes from startup failures, report recovery only after ordinary execution resumes, and show the last bounded failure context when the restart budget is exhausted. Retry limits and terminal-stop behavior are unchanged.

- Build one contiguous timestamp index per synchronous unknown-gap coverage check instead of repeatedly copying the retained candle history for each gap. Preserve full missing-span widths, synthetic-candle exclusion and exact candle/EMA results; never reuse the index across mutable reads.

- Index owned historical candle-gap metadata by range and mutation revision, avoiding full-history normalization and candle copies on unrelated recent reads and warm EMA projection hits. Preserve overlapping coverage, retry clocks, legacy timestamp defaults and external-writer invalidation.

- Reuse unchanged parsed candle shards with bounded memory and file-identity invalidation, and avoid sorting the full retained history when overlapping source rows are identical. Partial reads that lose either a legacy shard or its primary overlay remain retryable. Native Windows keeps ordinary disk reads because its file creation clock cannot safely invalidate in-place corrections. Corrections, strict audits, mutable consumer arrays and restart reconstruction retain their existing behavior.
- Avoid a second HSL history reconstruction when a complete native minute grid lacks only the non-minute current endpoint. Preserve current-fact validation, decisions, lifecycle events and estimator diagnostics in live and simulator evaluation.

- Version saved backtest, suite, and optimizer records with authored configuration kept
  separately from metrics and provenance. Existing saved v9 candidates remain readable.

- Reuse prepared GPU optimizer candidate configs when recording results, avoiding
  repeated materialization while preserving exact candidate and checkpoint semantics.

- Avoid a redundant full configuration copy when cleaning optimizer candidates and
  exported configs, while preserving validation and independent output values.

- Initialize every member of a fresh GPU optimizer population randomly, matching the CPU backends, instead of implicitly inserting the input bot as the first candidate. Explicit `--start` configs and checkpoint resume remain supported.

- Preserve valid minimum-sized close remainders through EMA Anchor sizing and final
  order trimming. Validate venue-step counts for each order before repairing
  subtraction or close-wave sum noise; genuinely undersized remainders still close
  in full.

- HSL tracks equity drawdown per policy and separately smooths its drawdown ratio.
  Unstuck and the portfolio loss gate consume each net-realized fill once through shared
  account-wide memory, including when only one policy is enabled. The GPU parity and
  cohort fixtures expose its span as `--realized-loss-memory-ema-span-minutes`.

- Remove trailing-grid-v7 and its migration command, Defx/Paradex adapters, DEAP search,
  legacy `_w` formulas and dependent aliases, obsolete GPU proxy/directional/layout interfaces,
  volume-drop filtering and the optional entry exposure cap. Keep volume ranking, unconditional
  entry exposure limits, ordinary/explicit `_ew` metrics and pymoo NSGA-II/NSGA-III on CPU/GPU.
  Reject incompatible checkpoints; pymoo resume preserves generation and RNG progression.

- Bootstrap ordinary price, volume and range EMAs with normalized weights over up to two spans
  of available completed samples, then advance the scalar recurrence. Reuse valid live state
  and consume appended samples once; invalidate corrections/span/source changes, keeping quote
  previews separate. Preserve hourly observation cadence and reject required hourly inputs
  without a measured basis. Preserve risk zero initialization and exposure RMS definitions.

- Import legacy historical candles only through explicit `import-historical-data` dry-run/execute
  commands with exclusive end bounds and established exchange-directory aliases. Validate source
  order, cross-shard overlaps and destination chunks before writing; reject ambiguous historical
  GateIO volume. Preserve source files and valid current-store rows, keep dry runs read-only,
  and retain startup integrity checks.

- Qualify a fixed finite HSL cooldown from the latest pre-final-fill RED or final
  accounting RED. Later flat queries and balance changes cannot renew or cancel
  its deadline. Remove permanent restart selectors; external operation policy
  owns permanent shutdown.

- Bound live HSL factual support while preserving compact forward drawdown, lifecycle and known
  cooldown state across ordinary pruning. Refold supported corrections from the retained boundary;
  expose approximate reconstruction when restart, policy changes or older corrections need a
  discarded prefix. Approximation can shift timing in either direction. Current quotes preview
  cloned state; current account/position/mark readiness remains mandatory. Bound dormant owners
  and duplicate bootstrap storage as well as active ledgers, without a persistent panic latch.

- Bind offline fake HSL input receipts to their scenario times so asynchronous
  acquisition does not change repeated risk decisions. Refuse to advance a replay
  bar while its input reads remain unsettled; keep UTC freshness checks separate.

- Add explicit v8-to-v9 configuration migration with chosen memory spans,
  acknowledgement of removed `never` policies and active-gate memory changes, explicit metric/search
  formula choices, dry-run diffs and atomic in-place
  replacement with backups. Materialize legacy coin flags and file references,
  preserving scenario and file-then-inline precedence across legacy strategy EMA
  and entry-cooldown paths, including effective-scenario policy audits. Resolve
  disabled HSL policy inheritance in legacy suite scenarios and referenced files
  before removing null restart selectors.
  Require schema `v9.0.0` and fresh optimizer fitness/checkpoints;
  old numeric configurations may seed newly evaluated runs after migration.
  Remove hidden legacy strategy EMA/cooldown CLI flags and optimizer selectors;
  retain canonical path matching and explicit conversion of released v8 fields.
  Preserve numeric slow-span suggestions in imported seeds and fine-tuning anchors.
  Validate file-backed scenario coin policies without false reference cycles, preserving
  fixed cooldown settings, and keep optimizer finalization canonical through file resolution.
  See the [migration guide](docs/v8_to_v9_migration.md).

- Use the forward risk model in CPU and shared-account native Metal/CUDA replay.
  Reject overflowing unstuck allowance intermediates instead of admitting an
  infinite allowance, including on the final replay bar.
  Retire directional single-coin GPU replay in favor of the native service.
  Retire v8-only standalone HSL benchmark scripts; retain pinned historical sources
  and use the current benchmark/parity tools for new measurements.

- Preserve the dataset timestamp origin when restoring native GPU equity clocks, keeping fill-gap and time-dependent metrics on the same clock.

- Allow frozen optimizer benchmarks to select existing RNG seeds for targeted reruns without resampling candidates.

- Use the same elapsed-time origin for optimizer benchmark tuning windows and
  cohort completions, reporting parameter preparation and service setup separately.

- Bound whole-history multicoin Metal dispatch groups by the candidate batch and
  pipeline execution width, preventing zeroed replay results on large coin-state layouts.

- Exclude newly reconstructed historical HSL breaches from observed stop/restart
  counts when the current permission is GREEN; retain same-time lifecycle events.

- Observe native multicoin GPU HSL time-in-red at flat execution boundaries, avoiding
  an extra RED minute when final accounting restores GREEN before the next bar close.

- Preserve native GPU equity observation clocks as candle indices until float64
  host decoding, avoiding long-history duration and annualized-metric drift.

- Reduce GPU trailing-martingale entry quantities at strict exposure-cap boundaries
  without losing an extra venue step to binary rounding. Above float32's exact unit-count
  range, retain a representably smaller quantity so the reduction cannot round away.
  Recheck the final strict-cap cost after clipping; a bounded search handles
  cases where one quantity decrement still rounds onto the exposure cap.

- Preserve venue-aligned trailing-martingale entry/close prices and reentry quantities
  without snapping genuinely off-grid or below-half values. Use fused relative-price
  expressions, checked decimal boundary arithmetic, unique unit-count recovery and
  direct decimal count conversion. Keep threshold/retracement operands separate through
  compound alignment proofs so their subtraction cannot lose a valid authored tick. GPU replay preserves original factors and static
  distances through candidate and coin-override packing; price proofs require a known
  passive initial-fill tick. Unsupported proofs retain physical arithmetic. Partial
  initial top-ups preserve recoverable quantity steps, including power-of-two boundaries.

- Preserve unfilled native GPU TM entries through forager hysteresis, reduce
  Metal pipeline preparation cost, reuse immutable TM rung settings, and expose
  opt-in replay phase and production-search host profiling in the repeatable
  optimizer benchmark suite. Preserve continuous search bounds without null-step
  warnings. Reuse config templates and immutable Rust metadata projections while
  retaining owned return values and metadata reload behavior.

- Standardize `clean-config` numeric output by field type, including sparse coin overrides and optimizer bounds, so equivalent values such as `0` and `0.0` produce the same cleaned text. Preserve fractional values and lossless `--mode format` output.

- Add an offline optimizer benchmark suite with frozen random candidate populations,
  feature and pairwise case coverage, bounded CPU/GPU measurements, production-search
  timing, and correctness-aware comparisons between pinned checkouts.

- Add opt-in optimizer config prefilters for entry/close span, trailing confirmation,
  effective cooldown and normalized initial-to-last-reentry grid span. Rejected
  candidates skip CPU/native GPU replay and return graded constraints to evolution.
  Every check is disabled unless explicitly enabled.

- Skip backtest orchestrator clock reads when optional profiling is disabled, while preserving profiling stages and replay output.

- Simplify backtest unstuck debug traversal by avoiding temporary position-index vectors on each order refresh.

- Size automatic native CUDA replay history and shared metric workspace from available VRAM after market tensors are loaded. Release completed scratch before changing allocation shape. Preserve device headroom, dispatch limits, fixed-width execution and Metal budgets.
- Native fused trailing-martingale replay now excludes sides with zero exposure or zero position slots from entry generation and one-way arbitration, preventing inactive sides from delaying the active side.
- GPU optimizer logs now show completed and screened candidates per second, plus recent and average estimated full-history backtests per second for each scenario replay. Batch ETA follows recent replay speed so an early fast prefix does not conceal a later slowdown.

- Fix native GPU optimizer sizing overrides and EW scenario-subset screening.
  Preserve analysis metadata when promoted candidates reuse screened simulations.
  Reject unsupported EMA Anchor position-exposure enforcers and search spaces
  that can disable both sides before GPU execution or evolution.

- GPU Trailing Martingale replay skips repeated coin-override lookups when the prepared dataset contains only inherited values, without changing candidate parameters or HSL behavior.

- Accelerate trailing-martingale GPU portfolio replay by skipping order construction for unselected flat coins after clearing pending orders and updating cooldowns. Preserve held-position handling, coin selection and HSL behavior.

- Accelerate native temporal CUDA portfolio replay with bounded shared-memory side state. Keep independent candidate and directional ownership, and retain private storage for oversized states and other replay paths.

- Compute native CUDA and Metal backtest completion from exact candle endpoints. Fully replayed candidates report exactly 1.0, while early liquidation and explicitly truncated replay remain incomplete.

- Add optional Organillo daily eligibility CSVs for CPU backtests and optimization and native GPU optimization. Historical eligibility applies graceful stop, follows existing dynamic-WEL accounting, requires coverage for consumed candles without extending it to unused lookahead, includes initially ineligible days in equity and HSL observation periods, and leaves ordinary simulation paths unchanged when disabled.

- Support experimental native GPU optimization on Apple Silicon through Metal/MPS,
  including both strategies, suites, HSL, weighted and exponential equity metrics,
  bounded dataset residency, interruption and device-specific checkpoint identity.

- Add candle-level long/short portfolio and budget-weighted position utilization RMS
  objectives, plus absolute long/short/gross exposure RMS diagnostics and optimizer
  limits, on Rust CPU and native NVIDIA/CUDA backtests. Nominal budgets exclude
  excess allowance; default objectives remain unchanged.

- Spread CUDA temporal candidates across independent blocks and share weighted
  equity reduction workspace across the replay batch, preserving metric formulas.

- Add opt-in exponential recency weighting for ADG, Sharpe, Sortino and Omega on
  strategy, USD and BTC equity, configured by `backtest.ew_half_life_days`.
  Existing `_w` metrics and default scoring remain unchanged. CPU/CUDA optimization
  skips legacy nested analysis when objectives and active limits do not request it;
  CUDA also omits its full-history buffers and reduction workspace. EW results
  include availability/sample metadata and half-life/version fitness compatibility.
  Enabling EW requires a candle interval dividing a UTC day; invalid intervals
  are rejected before replay.
- Stop candle pagination when an exchange repeats or regresses its response tail, avoiding repeated sparse-page requests while holding the fetch lock. Keep already fetched rows and leave unresolved tails unavailable.

- Preserve venue-aligned trailing-martingale entry/close prices and reentry quantities
  without snapping genuinely off-grid or below-half values. Use fused relative-price
  expressions, checked decimal boundary arithmetic, unique unit-count recovery and
  direct decimal count conversion. Keep threshold/retracement operands separate through
  compound alignment proofs so their subtraction cannot lose a valid authored tick. GPU replay preserves original factors and static
  distances through candidate and coin-override packing; price proofs require a known
  passive initial-fill tick. Unsupported proofs retain physical arithmetic. Partial
  initial top-ups preserve recoverable quantity steps, including power-of-two boundaries.

- Bound whole-history multicoin Metal dispatch groups by the candidate batch and
  pipeline execution width, preventing zeroed replay results on large coin-state layouts.

- Exclude newly reconstructed historical HSL breaches from observed stop/restart
  counts when the current permission is GREEN; retain same-time lifecycle events.

- Replay multicoin GPU trailing-martingale passive entry and close ladders when
  market orders are disabled. Market permission governs execution promotion;
  reachable passive recursive fills remain part of the strategy. Preserve an
  unfilled gated entry until Forager applies incumbent score hysteresis.

- Reduce GPU trailing-martingale entry quantities at strict exposure-cap boundaries
  without losing an extra venue step to binary rounding. Above float32's exact unit-count
  range, retain a representably smaller quantity so the reduction cannot round away.
  Recheck the final strict-cap cost after clipping; a bounded search handles
  cases where one quantity decrement still rounds onto the exposure cap.

- Keep runtime config fingerprints stable across restarts with identical config content by excluding the timestamped loader transformation audit trail. Existing runtime manifests retain their original hashes.

- Add opt-in Binance Portfolio Margin support for debt-free USDT collateral and USDT-settled UM perpetuals. Preserve wallet balance separately from unrealized PnL, validate unsupported collateral and COIN-M exposure, route native positions and income through PAPI, and retain Binance broker attribution with REST order polling. See [the PM guide](docs/exchanges/binance_portfolio_margin.md).

- Fix historical candle-resolution seams when retained 1m history begins inside a higher-timeframe bucket. A straddling coarse bucket may now reconstruct the missing pre-boundary minutes when the overlapping exact 1m interval is complete, preserving extrema known to belong to the missing prefix and leaving exact rows unchanged. Genuine internal 1m gaps remain unavailable.

- Reject individual GPU suite candidates with invalid aggregated metrics, matching the CPU optimizer, instead of terminating the entire optimization batch.

- Fix live-only editable installs failing during config loading: cooldown and EMA
  migrations no longer import backtest/optimizer runtimes. Declare the optimizer
  fingerprinting dependency in full installs.

- Replace GPU optimizer screening plus CPU validation with an authoritative asynchronous
  CUDA/Metal backtest service and CPU-owned search, scenario screening, scoring and persistence.
  Preserve CPU optimization and standalone backtests/plots. Remove obsolete validation,
  drift and screened-seed controls; earlier GPU checkpoints require a fresh run.
  GPU configs migrate explicit legacy `optimize.gpu.population_size` to the general
  population setting when it is unset; concrete new settings win with a warning,
  and invalid legacy values are rejected.
  Retire successive-halving controls: disabled legacy settings migrate with a warning,
  while enabled settings fail with explicit scenario-screening migration instructions.

- Native GPU Trailing Martingale initial-entry interval metrics use exact
  integer bar-gap counts and device percentile reduction instead of logarithmic
  bin edges. Requested histories and reduction scratch are budgeted; only compact
  metrics leave the replay. Histories exceeding the existing float32 bar-index
  precision bound are rejected.

- Requested native GPU HSL EMA drawdown tails use eligible per-bar device
  observations instead of logarithmic cutoff-bin averages. Histories stay on
  the device, scratch admission includes their reduction, and unrequested or
  disabled HSL work does not allocate them. Native EMA maxima and tails share
  the bar-reporting clock, including cooldown observations; controller refreshes
  at fill boundaries do not add report samples, while mark-driven liquidation
  retains its final bar signal. Portfolio HSL reports its EMA
  maximum and tail only at portfolio scope, with zero long/short values.

- EMA Anchor partial closes preserve valid minimum-size remainders when floating
  subtraction differs only by representation noise, including at representable
  power-of-two quantity boundaries. Genuinely undersized remainders still close in full.

- Native CUDA EMA Anchor backtests retain complete replay state across temporal
  dispatches, allowing interruption between history chunks. Native CUDA EMA/TM
  adjust chunk lengths from completed dispatch durations within their work ceilings.
  Shared admission includes the compiled state size alongside replay histories.

- One-side CUDA multicoin backtests compile their prepared long or short direction
  into the kernel, allowing the compiler to omit the unused directional path.

- Multicoin GPU backtests compile away unstuck selection and exclusive close state
  when every effective candidate, coin override and active side disables it;
  shared realized-loss and HSL consumers remain independently enabled.

- Compare automatic GPU batch widths using actual candidate counts and observed batch
  frequencies, smoothing durations within each count to avoid misranking mixed partial
  batches. Keep cold-shape exclusion, bounds, cooldowns and rollback.

- Start automatic Metal GPU optimizer batches at 256 candidates within prepared work,
  scratch and service admission limits, retaining CUDA's initial width of 64 and
  existing explicit-width and tuning-off behavior.

- Assess native GPU optimizer batch-width trials after six successful warm observations and
  three seconds of completed work, retaining cold-shape exclusion, prepared work and scratch
  limits, demand and memory checks, cooldowns and rollback.

- Native GPU batch tuning retains compatible queued demand through each scenario
  evidence window, so a cohort tail does not hide opportunities to test a larger width.

- Align the offline GPU cohort benchmark's direct reference with the native
  service and identify the replay policy in reports, so HSL comparisons use the
  same simulation contract.

- Add an offline native CUDA service benchmark for shared-data scenarios, result latency, resource use and completed default tuning windows.

- Reduce native recovery histories to compact metrics before sub-batch results
  are combined. Earlier native fitness checkpoints require a fresh run; saved
  configurations remain usable as seeds after any required migration.

- Trailing-martingale partial initial entries preserve aligned quantity differences instead of losing one step to floating-point subtraction; genuine fractional differences still round down.

- GPU multicoin replay retains small fee/profit contributions with compensated f32 cash-balance accumulation, including across temporal dispatches.

- GPU multicoin trailing-martingale recursive ladders update the initial sizing
  price with the simulated order-book touch, avoiding oversized short reentries.

- Native GPU batch tuning learns from warm partial request cohorts and can probe
  smaller widths when queued demand or memory headroom prevents growth.

- GPU EMA/TM portfolio replays compile out unstuck EMA state and updates when
  no effective candidate or coin-side override uses EMA gating.

- Long CUDA trailing-martingale multicoin replays retain both sides and shared
  account state across bounded history chunks, allowing interruption between
  dispatches without returning partial backtest metrics.

- Offline GPU parity and cohort tools accept explicit synthetic HSL policies and
  repeatable price shocks for reproducible risk and selection comparisons.

- GPU long/short strategy-equity worst-1% drawdown metrics retain the actual worst
  daily values instead of averaging a histogram cutoff. Optional tail state is
  sized automatically from the prepared date range.

- Native GPU strategy recovery distributions use factual realized and unrealized
  trading PnL, retaining terminal losses below the account liquidation floor.
  Recovery-only requests use the same strategy curve as weighted raw metrics.

- Prepare native GPU requests and offline parity fixtures without importing GPU
  runtime or legacy benchmark modules. Synthetic candle generation is shared by
  the comparison tools without changing fixture values.

- Native CUDA optimization can fill the first backtest dispatch with queued compatible
  requests after worker-owned data preparation discovers its safe capacity, avoiding
  a forced single-candidate simulation for every new dataset.

- GPU shared-account backtests now reduce portfolio HSL EMA tails from simultaneous
  bar signals, preserving stresses on different sides instead of taking the maximum
  of separately reduced side tails.

- Shared GPU raw strategy ADG, MDG, growth-quality and risk-adjusted growth
  metrics use raw daily equity closes and minima, retaining terminal losses beyond
  account liquidation clamping. Capture only requested daily summaries and preserve
  ordinary account metrics and exposure normalization.

- Reduce shared CUDA weighted equity ADG, MDG, Sharpe, Sortino, Omega, Calmar and
  Sterling metrics from factual raw strategy and account histories, including
  partial-day suffixes and liquidation. Keep histories on the GPU, return compact
  results, and include requested capture/reduction memory in batch admission.

- Shared GPU replay reports portfolio raw strategy drawdown, daily worst tail and
  underwater mean independently of account liquidation clamping, preserving ordinary
  USD account metrics and requested-feature ablation.

- Sample shared GPU side strategy-equity metrics independently of HSL protection,
  retaining each side's net PnL in portfolio mode and the recovery horizon of an
  inactive side. Use the exact maximum when the worst drawdown tail contains
  one daily observation.

- Match CPU EMA Anchor entry sizing in shared GPU backtests: use per-coin allocation
  to size clips while retaining portfolio exposure admission and HSL blocking.

- Count GPU HSL lifecycle metrics from observed RED and restart transitions, including
  GREEN recovery, retriggers and unfinished panic durations. Preserve portfolio
  attribution and factual fill, mark and forced-delisting reporting endpoints.

- Correct GPU optimizer HSL halt-to-restart loss metrics to use panic-close loss,
  matching CPU reporting instead of returning a dormant scalar.

- Calculate shared GPU HSL time-in-red from elapsed observations, including
  dispatch resumption and liquidation/fill boundaries, instead of bar-sample counts.

- Refresh shared GPU EMA flat-coin rankings every bar and derive hysteresis priority
  from outstanding entry orders, removing deferred-selection caches.

- Refresh scoped HSL before constructing the next orders in shared GPU backtests,
  correcting delayed panic closes. Keep equity and HSL reporting after forced
  delisting, preserve factual terminal times, and retain disabled-feature ablation.

- Let offline GPU cohort comparisons use an explicit objective vector, with requested
  metric collection, min/max directions, Pareto membership and per-objective CPU regret.
  Preserve the default ADG/drawdown comparison and separate diagnostic limit checks.

- Refine GPU fill-gap histograms from 128 to 512 bins so neighbouring short gaps
  remain distinguishable in percentile objectives. Keep fixed per-candidate storage,
  restored same-candle zeros and streamed time-weighted gaps; preserve the separate
  initial-entry interval format.

- Extend offline GPU cohort measurements with requested metrics, explicit comparison
  policies and repeatable canonical diagnostic limits. Measure opt-in reductions;
  keep undefined tolerances unassessed and request limit metrics from both simulators.
  Report bounded float64 rounding separately in native/direct GPU checks and
  diagnose larger discrepancies without changing CPU/GPU comparison policies.

- Include zero-length gaps between fills in the same candle in GPU fill-gap
  percentiles. Recover their multiplicity from compact counts without exporting
  fill histories; preserve time-weighted gap calculations and logarithmic bins.

- Match CPU traded-volume definitions in shared-account GPU backtests, including
  native single-coin runs: normalize actual fill quantities without an additional
  contract-multiplier factor, and include partial UTC days in weighted suffixes.
  Reduce opt-in volume histories on the GPU and return only compact metrics.

- Measure requested GPU strategy-equity recovery distributions at every simulation
  step instead of hourly, preserving short recoveries and terminal timestamps.
  Account for their history and reduction scratch in service dispatch limits and
  keep mutable reduction buffers local to each dispatch.

- Use the configured realized-loss allowance for shared-account Trailing Martingale
  GPU backtests, including native single-coin runs. Reserve generated close losses
  across coins and sides, honor finite fill-PnL history, and consume admitted orders
  without repeating their loss checks at fill time.

- Honor finite fill-PnL lookback in shared-account EMA Anchor GPU realized-loss
  admission, including native single-coin and long/short runs. Reuse the existing
  bounded history buffer and prepare it even when auto-unstuck is disabled.

- Adapt native CUDA request accumulation to CPU submission bursts and successful
  warm replay cost, with bounded idle and total waiting. Honor explicit service
  delays and tuning-off mode; keep search and simulation semantics unchanged.

- Reduce optimizer CPU preparation overhead by reusing strategy path metadata
  within each bounds/execution projection and constructing fallback templates only
  when needed. Preserve current-config path resolution and validation.

- Add an offline `gpu-cohort-benchmark` tool for serial CPU, direct GPU and native
  CUDA service measurements, with completion latency, strict metric comparisons,
  Pareto/feasibility diagnostics and observed batch/tuning evidence.

- Allow native GPU optimization to vary coupled unstuck EMA spans with fixed coin
  patches. Preserve strategy coin pins and prepare optimizer-free backtest views
  on the CPU before registering them with the GPU service. Compare coupled suite
  resume recipes against saved candidate spans so generated overrides do not
  prevent resuming an unchanged run.

- Include terminal cooldown in GPU hard-stop time-in-red reporting, while keeping
  the panic signal and simulation behavior separate from reporting state.

- Prepare finite side-enable and fine-tune anchor variants for native GPU optimization
  over shared market data. Restore checkpoint-owned anchors on resume without the
  original seed files; retain explicit errors for unprepared continuous coin patches.

- Add `gpu-parity --gpu-engine native` to compare CPU backtests with the actual
  native CUDA service, including its shared-account single-coin replay. Label
  engine/replay identity and keep unavailable native preparation timings and
  worker diagnostics explicit.

- Support scenario screening in native GPU optimization using the existing
  screening settings. Fully evaluate seeds and initial parents, then promote a
  feasibility/Pareto-diverse subset of offspring to full-suite GPU evaluation.
  Only full-suite results enter evolutionary fitness, result storage and Pareto.
  Resume partial screening safely; start a fresh run for older experimental
  native checkpoints, or reuse their saved result configs as seeds.

- Reuse validated native GPU scenario results when a screened candidate advances
  to its full suite. Keep partial scores separate, require every full-suite slot,
  and reject results bound to another submitted request before caching them.

- Start native GPU work after the first prepared candidate and interleave bounded
  CPU preparation with result scoring/storage. Adapt completion grouping to CPU
  processing cost while keeping suite fan-in and evolutionary cohorts independent.

- Tune native GPU optimizer batch widths from successful production work when the
  batch setting is automatic. Keep tuning inside the service and honor prepared
  work/scratch limits so oversized serial replays do not delay returned completions.

- Keep GPU multicoin global strategy defaults separate from coin-specific overrides,
  preventing the first coin's patch from changing unpatched coins' simulations.

- Expand GPU multicoin Trailing Martingale recursive entry and close ladders for
  passive execution as well as market execution. Keep market promotion separate from
  ladder generation, preserving cooldown, exposure-gate and shared-account behavior.

- Use current simulated cash and candle-price exchange minima for GPU multicoin
  minimum-effective-cost filtering. Remove permanent screening-only flat-slot rejection,
  while preserving per-coin overrides and held-position management.

- Add `passivbot tool gpu-parity` for offline CPU/GPU backtest comparisons with
  explicit per-metric tolerances, canonical limit-feasibility checks, reproducible
  synthetic fixtures and prepared dataset inputs. Reject noncanonical coin-column order
  and inconsistent prepared exchange/source metadata before comparison. GPU optimizer
  behavior is unchanged.
- Name optimizer, backtest, suite and iterative sessions with UTC dates, readable coin
  labels, deterministic setup fingerprints and unique run IDs. Record generated optimizer
  seeds for comparison and resume, and freeze selected starting configs before execution.
  Suite scenarios now write artifacts directly under their scenario directory, keeping
  exchange subdirectories only for multiple results. Suite summaries expose layout version,
  relative artifact paths and actual scenario timing. This changes generated output paths;
  existing results are preserved and optimizer resume retains its original directory.

- Add `passivbot tool clean-config` for full canonical cleanup, lean live/backtest/optimizer
  exports and formatting-only JSON. Support explicit source/destination paths, opt-in atomic
  in-place replacement, bounded directory scans, dry-run/check modes and overwrite protection.

- Make excess allowance always bounded by side TWEL, removing its policy selector.
  Older explicit bounded selectors are removed with a warning; explicit raw policies
  stop configuration loading with a field path and revalidation instructions, including
  overrides and scenarios. Add global per-side `hsl.scale_budget_with_excess_allowance`
  (default `false`) for coin HSL: optionally scale current and terminal balance budgets
  by each coin's bounded headroom across live, CPU backtests and GPU optimization.

- Add optimizer `-ltwel` and `-stwel` aliases for wallet exposure bounds, accepting fixed
  values or ranges. GPU setup now uses the bounds-clamped seed, allowing bounds to enable
  or disable a side relative to the input config and preparing reachable side-enable
  views before the search.

- Expose HSL candle-source failure types and fetch/cache stages in bounded status diagnostics,
  with a compact console cause and transitions when failures change or recover.

- Resume incomplete native candle history from missing spans with a small overlap, so bounded
  reads retain progress across deadlines and restarts instead of repeating a cached prefix.

- Keep offline configuration migration available on live-only installations,
  with static validation independent of optional optimizer and GPU runtime imports.

- Format generated configs, dashboard config exports and crash-suite configs more compactly,
  keeping short objects and lists on one line while retaining indentation for larger sections.
  Preserve serialization policies, including strict JSON validation in
  configuration migration; internal analysis, metadata and diagnostic reports retain
  ordinary JSON formatting.
- Reduce CUDA optimizer suite preparation memory by streaming packed market inputs and coin subsets to run-local files instead of allocating full copies in host RAM.

- Observe terminal completed marks before GPU liquidation, and assess depleted
  fills at their causal execution boundary. Keep malformed valuation inputs fatal
  rather than replacing them with neutral risk.

- Name the Forager score weight `rms_directionality` and its one-minute EMA span
  `rms_directionality_ema_span_minutes`. Optimizer fields, native inputs and
  diagnostics use the same terminology. The score and trading behavior are unchanged.

- Hydrate missing Forager RMS directionality weight/span and adaptive entry cooldown
  weight/minimum-duration optimizer bounds as fixed ranges at each side's configured
  value. Also expose a fixed maximum-duration bound when a finite ceiling is configured;
  a null ceiling remains unbounded. Parsed and cleaned configs expose these parameters
  without opening new search ranges; explicit bounds are preserved.

- Bound CUDA multicoin suite memory by keeping only the active market dataset resident on the
  GPU and spilling inactive immutable packing to temporary files. Release inactive proxies'
  replay buffers even when they share that dataset. Preserve scenario grouping,
  screening, and complete candidate scoring. Apply the 45% invariant-memory cap to initial free VRAM and
  check current availability on every activation, avoiding failures from accumulating datasets
  or repeatedly shrinking the budget after CUDA workspace allocation. Keep the original error
  or interrupt when secondary cleanup fails.

- Make HSL balance reporting passive and retryable: show one initial snapshot even when equity
  inputs are unavailable, retain failed publications for retry, and keep unchanged/raw-only
  updates off the console without adding fetches or affecting trading decisions.

- Show each Pareto objective's full range at INFO in ascending `[min,max]` order, with `*` on
  an improved goal-directed best endpoint. Keep new tradeoffs visible when no best improves,
  and derive both endpoints from the same feasible or explicitly labelled infeasible front.

- Validate public examples through effective optimizer policies. The BTC example
  uses BTC equity peak-recovery hours for its 28-day recovery limit and the
  currency-independent realized loss/profit ratio metric.

- Keep HSL protection and reporting scoped to current factual inputs. Enforce
  aggregate balance-override restrictions before credential lookup; include resting
  orders so flat, unselected scopes can retire stale panic orders without ordinary
  planning or unnecessary flat-symbol quotes. Skip protective quotes when HSL is
  disabled, and restore account-change reporting without blocking protection.
  Preflight uses the explicit portfolio policy. Smoke/dashboard views and offline
  previews expose scoped observations, stale captures and omitted evidence.
  Keep panic-loss reporting separate from trading state, including completed,
  recovered and unfinished panic segments.

- Report when a held position waits over a minute for a planned close replacement after
  cancellation, and when the wait clears.

- Live console health now distinguishes active trailing input waits, fill freshness, recent cycle/write activity, and pending HSL preparation. Recovery records show observed blocker phases; candle cache notices identify their warmup scope. HSL reasons remain readable, shared candle receive failures are coalesced with durable per-symbol details, and routine KuCoin history re-fetches stay at DEBUG.
- Command log archives use unique run suffixes so simultaneous starts and long shared command prefixes cannot select the same file. Live log prefixes include the configured user.
- Structured cycle timings retain numeric authoritative refresh durations and report finite HSL protective passes separately from overlapping ordinary preparation.
- Fix slow GPU automatic batch calibration on long histories: preserve the existing bounded
  dispatch width when memory headroom permits it and gather rolling evidence from completed
  temporal chunks, applying trials between successful full candidate replays rather than waiting
  for dozens of full-history batches.
  Consume at most one tuning/cooldown window per replay to bound repeated unproductive trials.

- Add opt-in adaptive entry cooldown and Forager RMS directionality scoring for
  sustained one-way price action. Cooldown uses additive exposure-ratio and adverse-directionality
  weights with a floor/ceiling; RMS shares a floating-point EMA span across both consumers and
  decays during flat prices. Keep the base duration under `bot.<side>.entry_cooldown`,
  preserving numeric defaults and disabled-feature behavior in the canonical v9 layout.
  New weights and optimizer dimensions remain opt-in. Metal/CUDA GPU replay supports both
  features for EMA Anchor and Trailing Martingale, including per-coin cooldown overrides;
  start a fresh GPU search because the parameter layout changed.
  Replay completed-candle windows consistently in live/CPU, wait for all compared scores before
  ranking, and scope unavailable inputs to their consumers so closes remain independent.
  Constant clamps, including effective GPU coin overrides, need no modifier inputs. Validate optimizer bounds, coin overrides and candle
  intervals against reachable consumers while keeping RMS history separate from shared activation.
  Size history from eligible coin-side consumers and finalized optimizer pins; omit unused global
  cooldown horizons for explicit resolved or empty universes while retaining held graceful-stop
  policies. Skip dormant RMS scoring and history when each side's eligible universe fits
  fixed slots without dynamic WEL, including aggregated GPU candles. Retry GPU EMA Anchor
  ranking after newly eligible coins finish warming up. Keep omitted adaptive optimizer
  bounds fixed at their configured values.
  Defer cooldown inputs
  that become stale during loading. Reuse live RMS replay within a completed minute, invalidating
  results on candle repairs or gap evidence; cache-only ranking uses the latest complete
  contiguous window within its original source-age allowance, including before an internal gap.
  Report enabled RMS directionality ranking totals from Rust diagnostics in the monitor.
  Document all four scoring weights, configuration, benchmarks, effective cooldown inspection,
  and unchanged partial-fill semantics.

- Report every accepted Pareto member with all configured objective bests, respecting max/min
  goals and marking new bests while retaining tradeoffs that improve no extremes. GPU logs now
  identify generations, phases, candidate batches and bounded history/kernel progress.

- Reduce optimizer console noise with minute-spaced GPU replay summaries,
  replay percentage, throughput and ETA. Aggregate
  seed-clamp warnings and retain per-candidate metrics and clamp details at DEBUG. Resumed
  Pareto updates exclude historical reconstruction and use restored evaluation counts.

- Improve GPU optimizer parity with exact Rust: apply the same forager-weight
  normalization and bound quantization, refresh Trailing Martingale flat-coin rankings
  each candle, grant selection hysteresis only to existing entry orders, and size
  raw-touch entries before executable-price finalization.
  Start a fresh GPU run after this update; older GPU checkpoints contain incompatible
  fitness contracts. Existing result configs remain usable as starting configs.

- Use configured BTC price sources for multi-exchange backtests and optimizations in both online and offline modes, retaining Binance priority when configured and Binance as the final fallback otherwise. This can change BTC-denominated results; offline runs no longer require unrelated Binance candles. Prepared caches are rebuilt for the new policy, and candidates lacking the full requested BTC history are skipped.

- Reduce repeated fill-history reconstruction after successful empty refreshes once full replay
  proves the history unchanged; keep fetches, coverage, checkpoints and enrichment processing intact.

- Reduce repeated strategy resolution during live warmup and market diagnostics, keeping reuse
  local to each synchronous calculation so subsequent calculations observe current settings.

- Reduce live candle ingestion CPU use for ordered appends and open-candle replacements, and
  avoid searching historical gaps outside incoming rows while preserving overwrite and retry rules.

- Fix forager WebSocket candle ingestion at UTC day rollover when the new day's shard
  does not exist yet. Reject unavailable existing shards, preserve finality and verified
  persistence, and distinguish receive
  failures from local ingestion failures in fallback warnings.

- Remove redundant per-symbol sleeps during live EMA preparation while preserving remote candle
  request pacing. Add bounded per-symbol and stage timings to structured EMA completion events.

- Orient 2D Pareto plot axes so the ideal point is always toward the lower-left,
  reversing maximization axes while preserving metric values and 3D orientation.

- Let `pareto-plot` use the latest populated optimizer front when PATH is omitted, and save
  default plots under `pareto_plots/` with names derived from the input run or file.

- Highlight the Pareto member closest to the normalized ideal with a star in the plot
  explorer, while retaining the theoretical ideal as an open diamond. Both update with limits.

- Expand the Pareto plot HTML into an offline explorer with all saved metrics, 2D/3D
  axis selectors, persistent floor/ceiling sliders, and a highlighted theoretical ideal
  that updates from the filtered candidates.

- Add `passivbot tool pareto-plot` for offline interactive 2D and rotatable 3D objective
  scatter plots, with candidate hover details, metric discovery, and PNG export.

- Make `merge-paretos` output reusable v9 optimizer seeds. Each selected side retains its
  inherited settings and explicit activation, and merge provenance stays outside the config.

- Make live console health easier to interpret: report trailing-input recovery, current close
  coverage and account age, label summary delay and reconnect totals explicitly, and keep routine
  timing and order-refresh mechanics in DEBUG. Summarize replaced HSL observations without hiding
  current outages or RED transitions; retain detailed structured events and concise warnings.

- Reduce repeated HSL console summaries with bounded transition-aware admission,
  retaining immediate scope/risk/availability changes and full structured events. Console summaries
  identify estimated inputs explicitly and aggregate equivalent updates at most every five minutes;
  estimate-free recovery events now use a valid registered status.

- Batch compatible GPU optimization suite scenarios even when scenario screening is disabled,
  preserving complete scenario scoring and existing dispatch limits.

- Reduce live monitor CPU use by resolving strategy settings once per symbol and side within each snapshot.

- Reduce live candle-gap scan CPU use by reusing indexed metadata within each read cohort while preserving retry and shared-cache freshness behavior.

- Avoid repeated sorting of already ordered live candle arrays while preserving duplicate ordering and detached read results.

- Add Lighter USDC perpetual trading through CCXT, including existing API-key authentication,
  one-way and reduce-only orders, cross/isolated margin, leverage, live and historical market data, and
  paginated fill/PnL history with restart reconstruction. See the Lighter setup guide.

- Retain immutable native candle source rows for HSL fact projection, avoiding
  per-minute temporary allocations while preserving source and coverage diagnostics.

- Add `backtest.limit_order_fill_buffer_pct` (default `0.0`) to require a strict additional price
  crossing before limit fills. The buffer uses a fraction of the order price, leaves market
  execution unchanged, and is supported by CPU backtests and CPU/GPU optimization, including
  suite overrides. GPU fill boundaries are prepared once without changing kernels; caches and
  checkpoints distinguish fill assumptions.

- Default Bitunix live quote refreshes to the requested symbols so unrelated quiet markets cannot
  delay protective or ordinary order planning. Explicit bulk overrides remain supported.

- Reconcile incomplete HSL fill history locally, preserving completed episodes when a
  new position arrives before its entry fill and retaining losses from partial-close histories.
- Share a coin-side position/fill settling gate across trading actions: start qualifying fill
  reads at least five seconds after a noticed position change, with a 15-second hard cap per
  unresolved burst so failed requests or repeated changes cannot indefinitely block this gate.

- Make HSL per-minute backtest diagnostics opt-in with `backtest.hsl_detailed_report=true`. Default backtests retain summaries and RED/flat/restart events with lower runtime and memory use; enable the option for full traces and HSL drawdown plots. Trading results and analysis metrics are unchanged.

- Speed up HSL backtests by converting diagnostic samples directly to Python, without an intermediate JSON tree; preserve complete reports and skip unused sample construction during optimizer evaluations. Compute worst-percentile statistics by selecting and sorting only the required tail, and avoid unused EMA suffix statistics.

- Make offline HSL replay comparisons insensitive to async scheduler pass counts,
  while retaining raw diagnostics and strict trading/readiness comparisons. Settle pending
  history reads within the existing bounded fake-cycle loop before advancing scenario time.

- Size Trailing Martingale Metal private arrays to the prepared coin count,
  preserving full-capacity results and temporal replay.

- Support HSL in shared-account Metal/CUDA optimization for both strategy
  families, `coin`, `pside` and `portfolio` modes, one or both position sides,
  static coin-policy overrides and compatible checkpoint resume. Independent Rust
  parity comparisons remain separate from optimization.

- Report bounded optimizer population and starting-config progress every five minutes while CPU
  evaluations are still pending, including completed, pending, elapsed, rate and estimated time.

- HSL services completed ordinary plans before the next account refresh can invalidate
  them. Slow preparation tolerates raw-balance drift while preserving its strategy inputs;
  final Rust calculation and connector admission still require the same raw balance, so
  realized-loss, exposure and HSL risk checks remain authoritative. Empty plans retain their
  account/fill receipt, and shutdown prevents further protective or ordinary submissions.
  Ordinary preparation also retains immutable HSL candle-source and fill acquisitions;
  replacement receipts invalidate completed plans, including empty plans. The offline fake
  runner settles required account confirmations before advancing its bounded market clock.

- HSL now uses one best-effort fill reconciliation path for drawdown and cooldown.
  Known fill quantities are preserved with minimum feasible opening inventory and explicit
  current-position adjustments. Missing or ambiguous history and read ordering produce
  diagnostics instead of a second veto on estimated flats. Fresh flat positions complete
  missing closes at an estimated last-fill time; delayed history rebuilds the result.

- Keep shared quote requests alive when one reader times out, so HSL quote deadlines
  cannot cancel ordinary planning and repeatedly restart the bot. Shutdown still cancels shared
  requests and awaits their cleanup before closing clients through every close path. Late non-transient
  failures, including malformed result shapes, reach
  the next reader even after all original readers time out; freshness requirements remain unchanged.
  Outer shutdown deadlines include quote cleanup time before the client-close allowance.
  Replacing maintainers leaves shared quote requests alive; client and event cleanup is still
  attempted when an earlier client close fails. Cleanup preserves the first failure and completes
  its bounded quote wait even when the close caller is cancelled. Teardown prevents new quote
  requests, and connector failures during cleanup remain visible and propagate from direct close.
  Completed failures are delivered before cache reads or replacement requests even if their callback
  has not run. Concurrent abandoned failures are retained separately and delivered together, so
  one failed request cannot hide another. Active waiters retain ownership of their own errors;
  unrelated reads receive only abandoned outcomes. Restart and graceful shutdown also report retained failures; independent client
  cleanup stays bounded when a client suppresses cancellation. Abandoned readers do not leak
  connector exception text through Python 3.14 shield diagnostics.

- Report HSL account and health equity from current balances, positions and cached
  quotes instead of retaining the startup placeholder. Missing or stale inputs show unavailable
  equity; reporting does not fetch data or affect trading.

- Let fresh exchange-flat positions complete HSL protection when closing fills are
  missing or ambiguous. If the final boundary cannot be reconstructed, use the latest retained
  fill in that scope as a disclosed cooldown timestamp estimate; repeated reads and restarts
  do not renew it. Delayed history can correct the anchor.

- Reduce HSL write-admission cost by reevaluating the order's authorizing scope: one
  coin-side, one whole position side or the whole portfolio. Complete current-account
  confirmation and freshness checks remain required.

- Reduce HSL live snapshot overhead by retaining immutable projected minute prices in
  Rust across capture and evaluation, preserving factual freshness requirements.

- Reduce HSL historical price-projection overhead while preserving source selection,
  conflict handling, gap filling and diagnostics.

- Preserve explicit HSL portfolio policies and optimizer bounds when cleaning or
  exporting configs and recording fitness contracts. Reject retired policy fields
  and require an explicit portfolio policy. Preserve prepared coin membership in
  single-run CPU optimizer results so unchanged runs can resume.

- Reject HSL optimizer objectives and limits that refer to nonexistent portfolio-mode side
  controllers or disabled policies, including portfolio metrics when every controller is disabled.
  Coin mode resolves overrides for actual dataset
  members, including combined-dataset market identities; scenario selection remains respected.
  General side-performance metrics remain available.

- Add HSL lifecycle diagnostics and separate simulator reports, including
  instantaneous zero-cooldown stops, replay deduplication and one portfolio counter
  in portfolio mode. Reports do not supply trading state.

- Preserve Bitget UTA linear fill quantities when reported quote values are rounded.
  Repair previously inferred contract multipliers on cache reload so fully closed positions
  leave no phantom dust that can block trailing fill confirmation after a new entry.

- Identify GPU temporal replays with suite scenario labels, suite-pass position, history
  fraction, and a replay ID. Explicit start and completion messages distinguish new
  scenario or candidate-batch passes from a stalled or restarting evaluation.

- Increase NVIDIA Trailing Martingale multi-coin temporal replay batches to at most
  1,024 candidates, with shorter history chunks preserving per-dispatch work limits.
  Apple GPU batches and strategy calculations retain their existing behavior.

- Reduce GPU optimizer memory use by sharing full coin selections across suite
  scenarios and losslessly packing CUDA minimum-quantity relations into signed bytes.
  Apple GPU input packing and GPU memory safety limits are unchanged.

- Add `backtest.offline` / `--offline y` for backtests and optimization: reuse cached
  metadata regardless of age, prohibit remote data fetching, verify local coverage,
  and retain data snapshot fingerprints. Live behavior is unchanged.
- Repair KuCoin sparse candle gaps across adjacent retry records, and retry failed
  boundary verification after five minutes so trailing inputs can recover. Avoid
  refetching already cached history when adjacent records jointly defer a gap. Bound
  coverage scanning and skip proof requests whose boundaries exceed one page.

- Preserve missing Bitunix fill fees as unavailable so the configured fee fallback
  applies; explicit zero fees and rebates retain their reported values.

- Apply the shared 30-second request timeout to KuCoin clients and honor explicit
  timeout overrides and native CCXT credential names while preserving broker signing.

- Improve NVIDIA Trailing Martingale multi-coin screening throughput with smaller CUDA
  thread blocks for unchunked replays. Apple GPU dispatch and strategy arithmetic are unchanged.

- Quantize single trailing-martingale close prices before backtest fill peeks, matching
  expanded close bundles and preventing off-tick simulated fills.

- Reduce CPU usage during long NVIDIA GPU optimizer screening waits,
  preserving GPU calculations and Apple GPU synchronization behavior.

- Reduce NVIDIA multi-coin GPU optimizer memory and screening overhead by compiling
  per-candidate coin storage to a capacity matched to the dataset. Apple GPU compilation is unchanged.

- Reduce GPU optimizer candidate-packing overhead by assembling parameter columns directly,
  preserving side-specific values, fixed coin overrides, and EMA coupling.

- Add experimental NVIDIA CUDA GPU optimization on Linux and Windows WSL2 with the
  `gpu-cuda` install extra and the native GPU backtest service.

- Keep the Trailing Martingale template as the sole shipped trading configuration.
  Move the offline fake-live HSL input into test fixtures and update quickstarts
  and operational guides for the v9 configuration and risk contracts.

Changes since [v8.1.0](https://github.com/enarjord/passivbot/releases/tag/v8.1.0).
The earlier incremental entries are preserved in the
[detailed development history](https://github.com/enarjord/passivbot/blob/0acfeaae6d70dc5527dc1e6ff56cb6e2ace06655/docs/development_history_since_v8.1.0.md).

### Upgrade notes

- Current configs use schema `v9.0.0`; package/release versions and config-schema
  versions are separate. V8 configurations require explicit
  `passivbot tool migrate-config-v9` migration with a chosen slow memory span,
  followed by retuning and fresh backtests. `migrate-hsl` is retired. Do not relabel
  old configurations to bypass migration; see the [v9 guide](docs/v8_to_v9_migration.md).
- Auto-unstuck owns independent `bot.<side>.unstuck.ema_span_0_minutes` and
  `ema_span_1_minutes` horizons. Migration derives missing values from the effective strategy
  where possible. Trailing Martingale entry spans use the same minute-qualified names under
  `bot.<side>.strategy.trailing_martingale.entry`. Use the explicit converter for released-v8 selectors.
- Start a fresh optimizer run when upgrading from results/checkpoints without the current
  evaluation identity or GPU parameter layout. Resume now verifies policy, resolved overrides,
  prepared data, dependencies, and Rust source/binary identity before reusing fitness. Existing
  configs can still seed a fresh run; see [optimizer compatibility](docs/optimizing.md).
- Stop older backtest/optimizer workers before sharing caches with the new concurrent-writer
  lock protocol. Ambiguous legacy locks require explicit cleanup after those workers stop.
- Bitget fill caches missing external fills require a history refresh covering the omitted fills.
  KuCoin caches with trade-derived PnL mislabeled as authoritative are backed up and reconstructed
  on load. Legacy Hyperliquid aggregates with unknown component fees require cache repair.

### Optimization and analysis

- Added an experimental Apple Silicon MPS optimizer for EMA Anchor and Trailing Martingale,
  including long/short, shared-account multi-coin, compatible suites, and modeled coin overrides.
  Complete native GPU evaluations directly supply fitness, accepted results and the Pareto
  store; independent Rust parity tools assess the documented numerical contract.
- GPU replay covers modeled HSL, auto-unstuck, supported exposure repair, realized-loss gates, ordinary
  market execution, aggregated candles, and supported incomplete-history windows. Unsupported
  settings fail explicitly. CPU optimization remains available without PyTorch. Current limits
  include 64 coins per prepared scenario, zero BTC collateral, supported metrics/override paths,
  and no `trailing_grid_v7`; see the [GPU guide](docs/optimizing.md#apple-mps-gpu-backend-experimental).
- Bounded GPU dispatches and temporal replay improve long-history throughput and interruption
  handling. Shared market tensors, strategy-specific kernels and reuse of completed screened
  scenario rows reduce repeated work. Optional profiling, service/cohort benchmarks and
  independent parity tools support performance and numerical investigation.
- GPU seed bootstrap fully evaluates every deduplicated seed on the GPU before population
  trimming. CPU optimizers evaluate every deduplicated starting config with Rust CPU backtests.
  GPU bootstrap work is additional to `optimize.iters`.
- Added `couple_unstuck_ema_spans` for joint strategy and unstuck horizon searches. Independent
  search remains the default. Pymoo exposes separate per-candidate `mutation_probability`
  and `mutation_probability_per_variable` settings.
- The versioned core metric catalog includes duration-weighted fill-gap and position-holding
  objectives. Result payloads include effective UTC analysis dates and support for each metric.
  See the [metrics reference](docs/metrics.md).
- Corrected balance/equity sample alignment after warmup, side-specific approved-coin eligibility,
  per-coin zero-exposure entry disabling, suite exchange routing, and nested scenario overrides.
  Suite configuration requires `reducer`; released-v8 aliases use the explicit converter.

### Live trading, risk, and exchanges

- KuCoin partial closes contribute realized PnL before the whole position closes. KuCoin and
  Gate.io reject incomplete fill-history pagination; OKX reads every pending-order page before
  reconciliation. Bitget retains fills without client order IDs. KuCoin also refreshes expired
  private WebSocket tokens and uses millisecond ranges for market-age discovery.
- Bitunix balance handling distinguishes realized wallet funds, unrealized PnL, and locked funds;
  inconsistent account snapshots defer exchange actions. Live balance overrides must be positive
  finite numbers.
- Fee accounting preserves explicit zero fees and resolved zero-sum fee lists, retries stale or
  temporarily unavailable conversion quotes, and retains observability of fallback accounting.
- Live startup skips unavailable coin overrides with a bounded notice and retries on market
  refresh while preserving inactive-market and held-position protection. Forager ranking inputs
  are required only when selection needs ranking; bounded continuity remains explicit.
- Resolve plain underlying coin names across recognized venue denomination conventions such as
  `1000SHIB`, `SHIB1000`, and `kSHIB`, while preserving exact contract identifiers and compatible
  candle/market-setting denominations. This change landed after the v8.1.0 tag and was previously
  listed under that release in error.

### Tools, data, and operations

- Added `compose-coin-overrides` with external master selection, lean/verbose output, selected
  parameter pinning, and optional backtest/optimizer settings. Expanded `trailing-inspect` with a
  config-first overview of both sides, price examples, and exposure/volatility scenarios. Pareto
  selection can save the selected member or filtered set. See [tools](docs/tools.md).
- Restored `-ltwel`/`-stwel` and `-lnp`/`-snp` CLI shortcuts for grouped risk settings.
- Strengthened concurrent OHLCV publication and scratch-cache locks; bounded validation scans
  and hashing during cache writes reduce data-preparation work. Normal backtests reject
  non-finite prices inside declared valid windows and require held-position valuation candles.
- External NumPy candle loading rejects pickle objects, and archive extraction filters unsafe
  paths and links. The monitor relay rejects foreign or malformed browser WebSocket origins.
- Windows live logging uses a pointer file when symlinks are unavailable. Aborted runs report
  bounded traceback context and the failing phase, with suppression for repeated startup errors.
  Wrapped configs preserve CLI overrides.
- Clarified tagged releases versus `master`, corrected current schema and installation guidance,
  and consolidated the changelog's superseded implementation entries.

- Reuse available position-log prices for passive balance equity diagnostics, including
  the existing 60-second candle fallback. Label older/candle valuations as estimates and
  explain unavailable equity without changing trading or risk freshness requirements.

## v8.2.1 - 2026-12-05

Final v8 patch release on `master` before the v9.0.0 cutover. Package version is `8.2.1`;
config schema remains `v8.6.0` (drop-in upgrade from `v8.2.0`). See the
[v8.2.1 release notes](docs/release_notes_v8.2.1.md).

- Fix Hyperliquid position replay after flips and partial closes. Reconcile partial-close
  basis against explicit native `closedPnl` evidence (confirming reported zero only at
  breakeven and falling back to CCXT `pnl` when native `closedPnl` is empty), split
  zero-crossing flips into close and open legs with exact fee conservation, and restore
  legacy flip rows from retained execution evidence. Incorrect entry prices could previously
  keep close orders waiting for position confirmation.

## v8.2.0 - 2026-11-29

The final v8 feature release ships package `8.2.0` and config schema `v8.6.0`. Supported
v8.0.0–v8.5.0 configs migrate on load, with explicit `passivbot tool migrate-hsl`
conversion required for older configs with HSL enabled. Config loading rejects
`we_excess_allowance_mode: "legacy_raw"`. Re-backtest after either change and
reevaluate saved HSL optimizer fitness. See the
[v8.2.0 release notes](docs/release_notes_v8.2.0.md) for the upgrade checklist.
Earlier post-v8.1.0 changes are recorded in the
[development history](https://github.com/enarjord/passivbot/blob/v8.2.0/docs/development_history_since_v8.1.0.md).

This release adds a shared Rust HSL controller, Lighter and Binance Portfolio Margin support,
stricter live execution safeguards, and experimental
[Apple Silicon and NVIDIA GPU screening](https://github.com/enarjord/passivbot/blob/v8.2.0/docs/optimizing.md#gpu-backend-experimental).
External NumPy candle loading rejects pickle objects, archive extraction filters unsafe paths
and links, and the monitor relay rejects foreign or malformed browser WebSocket origins.

### Detailed changes

- Limit each supplied live Docker Compose service to five restarts after a failed exit.

- Speed up CPU backtests with HSL enabled when a scope stays exposed longer than
  `live.pnls_max_lookback_days`. Minutes without a selected fill entering or leaving the
  lookback window now reuse the previous minute's exact HSL trace instead of rebuilding
  every pair's price history. Results are unchanged.

- Ctrl-C now interrupts a running native backtest within about 1,024 simulated bars
  instead of after the whole simulation.

- Bound repeated HSL observation-expiry warnings when scope and input status are unchanged.
  Preserve actual input warnings, visible recovery and the full structured event history.

- On Hyperliquid, prioritize eligible reduce-only limit orders for positions without
  confirmed resting close coverage ahead of ordinary entries when the create batch
  is full. Risk-critical orders and realized-loss allocation retain priority.
  When batch capacity defers a limit close, `execution.create_deferred` includes
  bounded `uncovered_close_priority` diagnostics for account proof, close coverage,
  and selected priority tiers.

- Preserve the entry price of a Hyperliquid position opened from a raw flat boundary when
  later additions are proven by covered fill history and matching exchange position sizes.

- Normalize derived Hyperliquid balances to eight decimals so rounding noise
  does not invalidate otherwise unchanged ordinary plans.

- Keep the last valid HSL quote after a transient refresh failure until its
  original freshness deadline.

- Service completed ordinary plans before the live loop sleeps and recheck plans blocked only
  by account age after the scheduled refresh. Console health reports slow preparation,
  reconciliation stalls and recovery.

- Correct Bitget Classic hedge closes and one-way forced closes so position sizes and
  trailing confirmation follow the affected position. Reconstruct cached fills from retained
  exchange executions on startup.

- Answer WebSocket heartbeats while monitor streams are idle and release subscriptions
  when their clients disconnect. Buffer live publications during snapshot and replay sends.

- Label pre-submit live order summaries as create candidates, including market orders.
  Use execution outcomes to see which orders were acknowledged, skipped, or deferred.

- Preserve completed planning, ordinary execution and protective work across all
  bounded internal passes of an offline fake-live replay step. This prevents
  scheduler-dependent repeatability failures while retaining strict readiness,
  pending-work and exchange-result comparisons. Live execution is unchanged.

- Stop CPU backtests and exact optimizer evaluations from reading a never-updated
  volume or volatility EMA when two settings share the same span. A strategy
  volatility span equal to the other side's unused forager volatility span, or equal
  spans where only one side uses the forager volume, forager volatility, or strategy
  volatility input, previously resolved to the idle side's stale value. Such
  backtests now use the maintained EMA, as live trading does; affected results
  change. GPU optimizer candidates whose strategy volatility span lands on the
  other side's unused forager volatility span no longer count as proxy/exact
  constraint disagreement.

- Apply the same punctuation boundaries to Bearer and Basic authentication values
  and other credential echoes. Drop diagnostic reasons when a payload delimiter
  interrupts an unfinished quoted value.

- Prevent credential values starting with punctuation or containing a payload delimiter
  from appearing in live exchange diagnostics.

- Redact ambiguously quoted credentials and credentials echoed before negative validity
  messages in live exchange diagnostics.

- Redact authorization and cookie values echoed without field separators in exchange errors.
  Bound credential-label matching on long reasons and preserve common stock rejection messages.

- Include sanitized Hyperliquid rejection reasons in live order events, including an
  unrecognized API wallet. Preserve useful rejection wording and redact authentication
  values and embedded request payloads.

- Sign Lighter cancels and modifications with the exact order index. Indexes above the
  binary64 integer range are no longer rounded before they reach the signer.

- Stop the live process after sustained order creation failure. Five or more failed creates
  with a failed attempt at least one hour into the streak trigger a nonzero exit, with bounded
  confirmation for ambiguous results. A confirmed Hyperliquid API-wallet rejection stops
  immediately with an actionable event.

- Select suite datasets using their real source exchanges, so a single-exchange
  scenario uses its own history when a combined dataset is also prepared. Preserve
  the combined portfolio for scenarios matching its source pool, even when other
  scenarios add exchanges, with partial coverage, aggregated candles and matching
  saved dataset fingerprints. Align each portfolio's preloaded dates and coins
  with its scenarios, and preserve individual data-exchange identities when
  market settings come from another venue.

- Recover trailing confirmation on Binance USDT-M when stale cached position
  residue prevents replay from matching the exchange. Recovery requires a fresh,
  complete trade query at the exact position update millisecond, one identified
  additive fill matching the position, and post-snapshot confirmation. Later
  updates, conflicting opening times, incomplete or multi-fill cohorts remain
  pending. Historical fills and PnL are preserved; successful recovery emits
  `fill.position_open_boundary_recovery_used` with
  `recovery=position_update_fresh_single_fill`.

- Distinguish runtime crashes from startup failures, report recovery only after ordinary execution resumes, and show the last bounded failure context when the restart budget is exhausted. Retry limits and terminal-stop behavior are unchanged.

- Build one contiguous timestamp index per synchronous unknown-gap coverage check instead of repeatedly copying the retained candle history for each gap. Preserve full missing-span widths, synthetic-candle exclusion and exact candle/EMA results; never reuse the index across mutable reads.

- Index owned historical candle-gap metadata by range and mutation revision, avoiding full-history normalization and candle copies on unrelated recent reads and warm EMA projection hits. Preserve overlapping coverage, retry clocks, legacy timestamp defaults and external-writer invalidation.

- Reuse unchanged parsed candle shards with bounded memory and file-identity invalidation, and avoid sorting the full retained history when overlapping source rows are identical. Partial reads that lose either a legacy shard or its primary overlay remain retryable. Native Windows keeps ordinary disk reads because its file creation clock cannot safely invalidate in-place corrections. Corrections, strict audits, mutable consumer arrays and restart reconstruction retain their existing behavior.
- Avoid a second HSL history reconstruction when a complete native minute grid lacks only the non-minute current endpoint. Preserve current-fact validation, decisions, lifecycle events and estimator diagnostics in live and simulator evaluation.

- Initialize every member of a fresh GPU optimizer population randomly, matching the CPU backends, instead of implicitly inserting the input bot as the first candidate. Explicit `--start` configs and checkpoint resume remain supported.

- Preserve valid minimum-sized close remainders through EMA Anchor sizing and final
  order trimming. Validate venue-step counts for each order before repairing
  subtraction or close-wave sum noise; genuinely undersized remainders still close
  in full.

- Stop candle pagination when an exchange repeats or regresses its response tail, avoiding repeated sparse-page requests while holding the fetch lock. Keep already fetched rows and leave unresolved tails unavailable.

- Preserve venue-aligned trailing-martingale entry/close prices and reentry quantities
  without snapping genuinely off-grid or below-half values. Use fused relative-price
  expressions, checked decimal boundary arithmetic, unique unit-count recovery and
  direct decimal count conversion. Keep threshold/retracement operands separate through
  compound alignment proofs so their subtraction cannot lose a valid authored tick. GPU replay preserves original factors and static
  distances through candidate and coin-override packing; price proofs require a known
  passive initial-fill tick. Unsupported proofs retain physical arithmetic. Partial
  initial top-ups preserve recoverable quantity steps, including power-of-two boundaries.

- Bound whole-history multicoin Metal dispatch groups by the candidate batch and
  pipeline execution width, preventing zeroed replay results on large coin-state layouts.

- Exclude newly reconstructed historical HSL breaches from observed stop/restart
  counts when the current permission is GREEN; retain same-time lifecycle events.

- Replay multicoin GPU trailing-martingale passive entry and close ladders when
  market orders are disabled. Market permission governs execution promotion;
  reachable passive recursive fills remain part of the strategy. Preserve an
  unfilled gated entry until Forager applies incumbent score hysteresis.

- Reduce GPU trailing-martingale entry quantities at strict exposure-cap boundaries
  without losing an extra venue step to binary rounding. Above float32's exact unit-count
  range, retain a representably smaller quantity so the reduction cannot round away.
  Recheck the final strict-cap cost after clipping; a bounded search handles
  cases where one quantity decrement still rounds onto the exposure cap.

- Keep runtime config fingerprints stable across restarts with identical config content by excluding the timestamped loader transformation audit trail. Existing runtime manifests retain their original hashes.

- Add opt-in Binance Portfolio Margin support for debt-free USDT collateral and USDT-settled UM perpetuals. Preserve wallet balance separately from unrealized PnL, validate unsupported collateral and COIN-M exposure, route native positions and income through PAPI, and retain Binance broker attribution with REST order polling. See [the PM guide](docs/exchanges/binance_portfolio_margin.md).

- Fix historical candle-resolution seams when retained 1m history begins inside a higher-timeframe bucket. A straddling coarse bucket may now reconstruct the missing pre-boundary minutes when the overlapping exact 1m interval is complete, preserving extrema known to belong to the missing prefix and leaving exact rows unchanged. Genuine internal 1m gaps remain unavailable.

- Reject individual GPU suite candidates with invalid aggregated metrics, matching the CPU optimizer, instead of terminating the entire optimization batch.

- Fix live-only editable installs failing during config loading: cooldown and EMA
  migrations no longer import backtest/optimizer runtimes. Declare the optimizer
  fingerprinting dependency in full installs.

- Name optimizer, backtest, suite and iterative sessions with UTC dates, readable coin
  labels, deterministic setup fingerprints and unique run IDs. Record generated optimizer
  seeds for comparison and resume, and freeze selected starting configs before execution.
  Suite scenarios now write artifacts directly under their scenario directory, keeping
  exchange subdirectories only for multiple results. Suite summaries expose layout version,
  relative artifact paths and actual scenario timing. This changes generated output paths;
  existing results are preserved and optimizer resume retains its original directory.

- Add `passivbot tool clean-config` for full canonical cleanup, lean live/backtest/optimizer
  exports and formatting-only JSON. Support explicit source/destination paths, opt-in atomic
  in-place replacement, bounded directory scans, dry-run/check modes and overwrite protection.

- Make excess allowance always bounded by side TWEL, removing its policy selector.
  Older explicit bounded selectors are removed with a warning; explicit raw policies
  stop configuration loading with a field path and revalidation instructions, including
  overrides and scenarios. Add global per-side `hsl.scale_budget_with_excess_allowance`
  (default `false`) for coin HSL: optionally scale current and terminal balance budgets
  by each coin's bounded headroom across live, CPU backtests and GPU optimization.

- Add optimizer `-ltwel` and `-stwel` aliases for wallet exposure bounds, accepting fixed
  values or ranges. GPU setup now uses the bounds-clamped seed, allowing bounds to enable
  or disable a side relative to the input config while keeping side topology fixed throughout
  the search.

- Expose HSL candle-source failure types and fetch/cache stages in bounded status diagnostics,
  with a compact console cause and transitions when failures change or recover.

- Resume incomplete native candle history from missing spans with a small overlap, so bounded
  reads retain progress across deadlines and restarts instead of repeating a cached prefix.

- Avoid repeated unrelated execution-history scans when reconstructing backtest HSL scopes.
- Apply GPU exact worker auto-tuning during seed validation, draining admitted work before pool changes and accounting for observed private worker memory.


- Fix HSL migration on live-only installations when the config selects the GPU optimizer,
  keeping static HSL validation independent of optional optimizer and GPU runtime imports.

- Allow disabled legacy HSL configurations to load with a warning after CLI changes,
  clearing retired engine selection and dormant restart authorization. Enabled legacy HSL
  still requires migration, including override files, optimizer fixed overrides and suite
  scenarios. Fresh optimizer seeds accept legacy HSL parameter values best effort under
  the main config's current policy and reevaluate fitness.

- Format generated configs, dashboard config exports and crash-suite configs more compactly,
  keeping short objects and lists on one line while retaining indentation for larger sections.
  Preserve serialization policies, including strict JSON validation in
  `passivbot tool migrate-hsl`; internal analysis, metadata and diagnostic reports retain
  ordinary JSON formatting.
- Reduce CUDA optimizer suite preparation memory by streaming packed market inputs and coin subsets to run-local files instead of allocating full copies in host RAM.

- Allow `optimize.n_cpus: null` with GPU automatic worker sizing, and show exact-validation
  queue activity, oldest pending age, next-result estimates and elapsed phase time in the
  bounded optimizer progress summaries. Overdue or uncalibrated estimates remain unknown.

- Avoid rebuilding minute-by-minute HSL valuation history for an observed flat coin/side
  with no retained fills. This speeds up exact validation in single-side optimization suites
  while preserving held-position protection, retained episode replay, and detailed HSL exports.

- Improve default GPU auto tuning for long single-coin HSL optimizations: gather temporal
  evidence on both directional and one-sided replays, release inactive suite scratch, and size
  active history buffers from available memory. Trial CPU worker counts from completed exact
  work, coordinating with GPU/queue trials and draining validations before pool changes. Show
  applied workers and a scoped generation ETA from recent completed generations.
- Let GPU replay liquidate finite depleted cash before another HSL observation, avoiding a
  false missing-valuation error after terminal closes. Keep genuine valuation and controller
  failures distinct and fatal. Reduce exact HSL reconstruction allocations by borrowing immutable
  snapshot prices and projecting ordered simulator closes without general candle arbitration;
  historical clipping, diagnostics, and trading results remain unchanged.
- Hydrate missing Forager unilateralness weight/span and adaptive entry cooldown
  weight/minimum-duration optimizer bounds as fixed ranges at each side's configured
  value. Also expose a fixed maximum-duration bound when a finite ceiling is configured;
  a null ceiling remains unbounded. Parsed and cleaned configs expose these parameters
  without opening new search ranges; explicit bounds are preserved.

- Bound CUDA multicoin suite memory by keeping only the active market dataset resident on the
  GPU and spilling inactive immutable packing to temporary files. Release inactive proxies'
  replay buffers even when they share that dataset. Preserve scenario grouping,
  screening, and exact validation. Apply the 45% invariant-memory cap to initial free VRAM and
  check current availability on every activation, avoiding failures from accumulating datasets
  or repeatedly shrinking the budget after CUDA workspace allocation. Keep the original error
  or interrupt when secondary cleanup fails.

- Make HSL balance reporting passive and retryable: show one initial snapshot even when equity
  inputs are unavailable, retain failed publications for retry, and keep unchanged/raw-only
  updates off the console without adding fetches or affecting trading decisions.

- Show each Pareto objective's full range at INFO in ascending `[min,max]` order, with `*` on
  an improved goal-directed best endpoint. Keep new tradeoffs visible when no best improves,
  and derive both endpoints from the same feasible or explicitly labelled infeasible front.

- GPU optimization now defaults to hardware/RAM-aware initial exact-validation worker sizing and
  continuous exact-queue tuning for omitted, null, or `"auto"` worker/queue settings. Queue trials
  use bounded evidence windows including queue-induced admission stalls, adapt sooner for expensive
  validations, coordinate with GPU batch tuning, and reuse compatible local measurements. Worker
  sizing includes lazy suite views and physical cores within CPU affinity; unfinished one-shot GPU
  trials cannot block queue calibration. Positive numbers remain fixed; explicit zero retains legacy sizing.

- Replace legacy HSL with one Rust-owned, best-effort equity-drawdown controller
  for live, fake, backtest and optimizer paths. Current RED authorizes panic;
  recovery cancels it. Terminal RED starts cooldown, renewed exposure clears it,
  and all retained history is bounded by lookback. Remove obsolete tiers, engine
  selection, terminal-threshold and recovery-grace controls and their implementations.
  Update public examples, migration guidance, tests and HSL documentation. Migrate
  and re-backtest existing HSL configurations; saved optimizer fitness is invalidated.
  The v8 package line does not imply compatibility with previous HSL semantics.
  Validate public examples through effective optimizer policies; the BTC example now
  uses supported BTC equity peak-recovery hours for its 28-day recovery limit
  and the currency-independent realized loss/profit ratio metric.
  Enforce the documented aggregate HSL balance-override restriction before live
  credential lookup and capture. Reject explicit retired engine selectors and pre-v8.6 HSL inputs that omit them;
  require explicit semantic migration before schema hydration, including referenced
  file-backed coin overrides and legacy `-lc` references. Reject runtime schema-version
  overrides before any CLI mutation. External suite files use
  the raw base schema for the same migration gate before normalization. Explicit
  migration materializes legacy root coin flags so their file policies survive conversion. Include resting
  orders in HSL scopes so flat, unselected coins can retire stale panic orders
  without ordinary planning or flat-symbol quotes when only unusable history rows remain;
  retain their diagnostics. Keep the fake HSL example on automatic GPU exact sizing. Restore account-change
  reporting after protection without letting slow diagnostics block subsequent passes.
  Skip protective quote requests when HSL
  is disabled. Preflight uses the active portfolio policy in unified mode, and
  smoke/dashboard views consume scoped status observations with stale and omitted
  evidence explicit.
  Remove retired replay diagnostic panels; offline HSL previews now read scoped
  observations and mark expired captures stale. GPU panic-loss ratios include completed,
  recovered and unfinished panic segments without consuming reporting state.
- Live console health now distinguishes active trailing input waits, fill freshness, recent cycle/write activity, and pending HSL preparation. Recovery records show observed blocker phases; candle cache notices identify their warmup scope. HSL reasons remain readable, shared candle receive failures are coalesced with durable per-symbol details, and routine KuCoin history re-fetches stay at DEBUG.
- Command log archives use unique run suffixes so simultaneous starts and long shared command prefixes cannot select the same file. Live log prefixes include the configured user.
- Structured cycle timings retain numeric authoritative refresh durations and report finite HSL protective passes separately from overlapping ordinary preparation.
- Fix slow GPU automatic batch calibration on long histories: preserve the existing bounded
  dispatch width when memory headroom permits it and gather rolling evidence from completed
  temporal chunks, applying trials between successful full candidate replays rather than waiting
  for dozens of full-history batches.
  Consume at most one tuning/cooldown window per replay to bound repeated unproductive trials.

- Add opt-in adaptive entry cooldown and Forager RMS unilateralness scoring for
  sustained one-way price action. Cooldown uses additive exposure-ratio and adverse-directionality
  weights with a floor/ceiling; RMS shares a floating-point EMA span across both consumers and
  decays during flat prices. Move the base duration to `bot.<side>.entry_cooldown` (schema v8.5.0),
  retaining legacy config/CLI/optimizer aliases, numeric defaults, and disabled-feature behavior.
  New weights and optimizer dimensions remain opt-in. Metal/CUDA GPU screening supports both
  features for EMA Anchor and Trailing Martingale, including per-coin cooldown overrides;
  start a fresh GPU search because the parameter layout changed.
  Replay completed-candle windows consistently in live/CPU, wait for all compared scores before
  ranking, and scope unavailable inputs to their consumers so closes remain independent.
  Constant clamps, including effective GPU coin overrides, need no modifier inputs. Validate optimizer bounds, coin overrides and candle
  intervals against reachable consumers while keeping RMS history separate from shared activation.
  Size history from eligible coin-side consumers and finalized optimizer pins; omit unused global
  cooldown horizons for explicit resolved or empty universes while retaining held graceful-stop
  policies. Skip dormant RMS scoring and history when each side's eligible universe fits
  fixed slots without dynamic WEL, including aggregated GPU candles. Retry GPU EMA Anchor
  ranking after newly eligible coins finish warming up. Keep omitted adaptive optimizer
  bounds fixed at their configured values.
  Defer cooldown inputs
  that become stale during loading. Reuse live RMS replay within a completed minute, invalidating
  results on candle repairs or gap evidence; cache-only ranking uses the latest complete
  contiguous window within its original source-age allowance, including before an internal gap.
  Report enabled unilateralness ranking totals from Rust diagnostics in the monitor.
  Document all four scoring weights, configuration, benchmarks, effective cooldown inspection,
  and unchanged partial-fill semantics.

- Report every accepted Pareto member with all configured objective bests, respecting max/min
  goals and marking new bests while retaining tradeoffs that improve no extremes. GPU logs now
  identify generations, phases, scenario groups, candidate batches and history/kernel work, with
  periodic run/Pareto/exact progress, readable scoped ETAs and clearer auto-tune evidence. Coalesce
  repeated drift warnings without changing validation or safety halt decisions.

- Reduce optimizer console noise with minute-spaced GPU replay summaries,
  replay percentage, throughput and ETA, and exact seed-validation progress. Aggregate
  seed-clamp warnings and retain per-candidate metrics and clamp details at DEBUG. Resumed
  Pareto updates exclude historical reconstruction and use restored evaluation counts.

- GPU optimization now tunes automatic candidate batch sizes during actual screening, using rolling
  throughput evidence, bounded trials, memory headroom, and reusable local calibration records.
  Numeric batch sizes remain fixed; `optimize.gpu.tuning_mode` supports `auto`, `refresh`, and `off`.
  GPU population, batch, and dispatch-envelope settings accept `"auto"` alongside `null`.

- Reject HSL configuration migration when optimizer mirroring would overwrite an explicitly chosen restart policy. Matching policies remain supported. Preserve canonically normalized restart choices supplied by unified portfolio policy files when reconciling fixed optimizer overrides, and support scenario paths into file-derived coin policy fields without changing file/inline precedence. Validate migrated optimizer metrics against effective scenario policies, retain ordered coin-mapping replacements, and reject unsupported GPU candle intervals before writing output.

- Improve GPU optimizer parity with exact Rust: apply the same forager-weight
  normalization and bound quantization, refresh Trailing Martingale flat-coin rankings
  each candle, grant selection hysteresis only to existing entry orders, and size
  raw-touch entries before executable-price finalization. Multi-coin Trailing Martingale
  auto-unstuck now honors the configured rolling PnL lookback, including fees and shared
  long/short accounting.
  Start a fresh GPU run after this update; older GPU checkpoints contain incompatible
  screening scores. Existing result configs remain usable as starting configs.

- Use configured BTC price sources for multi-exchange backtests and optimizations in both online and offline modes, retaining Binance priority when configured and Binance as the final fallback otherwise. This can change BTC-denominated results; offline runs no longer require unrelated Binance candles. Prepared caches are rebuilt for the new policy, and candidates lacking the full requested BTC history are skipped.

- Record completed GPU optimizer CPU validations during the following GPU proxy pass and report exact progress immediately, while keeping resumable checkpoints at completed generation boundaries.

- Reduce repeated fill-history reconstruction after successful empty refreshes once full replay
  proves the history unchanged; keep fetches, coverage, checkpoints and enrichment processing intact.

- Reduce repeated strategy resolution during live warmup and market diagnostics, keeping reuse
  local to each synchronous calculation so subsequent calculations observe current settings.

- Reduce live candle ingestion CPU use for ordered appends and open-candle replacements, and
  avoid searching historical gaps outside incoming rows while preserving overwrite and retry rules.

- Add the offline `passivbot tool migrate-hsl` helper. It validates the converted config
  before writing a separate output without overwriting it, or atomically updating the input
  with `--in-place`. In-place replacement preserves ownership and permissions.
  Require explicit replacements for unsupported enabled restart policies. Resolve file-backed
  coin policies into inline overrides, including scenario-local patches. Validate effective
  optimizer and scenario policies, preserve explicit restart choices through optimization,
  and reject inactive fixed parameter selectors.

- Fix forager WebSocket candle ingestion at UTC day rollover when the new day's shard
  does not exist yet. Reject unavailable existing shards, preserve finality and verified
  persistence, and distinguish receive
  failures from local ingestion failures in fallback warnings.

- Remove redundant per-symbol sleeps during live EMA preparation while preserving remote candle
  request pacing. Add bounded per-symbol and stage timings to structured EMA completion events.

- Orient 2D Pareto plot axes so the ideal point is always toward the lower-left,
  reversing maximization axes while preserving metric values and 3D orientation.

- Let `pareto-plot` use the latest populated optimizer front when PATH is omitted, and save
  default plots under `pareto_plots/` with names derived from the input run or file.

- Highlight the Pareto member closest to the normalized ideal with a star in the plot
  explorer, while retaining the theoretical ideal as an open diamond. Both update with limits.

- Expand the Pareto plot HTML into an offline explorer with all saved metrics, 2D/3D
  axis selectors, persistent floor/ceiling sliders, and a highlighted theoretical ideal
  that updates from the filtered candidates.

- Add `passivbot tool pareto-plot` for offline interactive 2D and rotatable 3D objective
  scatter plots, with candidate hover details, metric discovery, and PNG export.

- Make live console health easier to interpret: report trailing-input recovery, current close
  coverage and account age, label summary delay and reconnect totals explicitly, and keep routine
  timing and order-refresh mechanics in DEBUG. Summarize replaced HSL observations without hiding
  current outages or RED transitions; retain detailed structured events and concise warnings.

- Reduce repeated HSL console summaries with bounded transition-aware admission,
  retaining immediate scope/risk/availability changes and full structured events. Console summaries
  identify estimated inputs explicitly and aggregate equivalent updates at most every five minutes;
  estimate-free recovery events now use a valid registered status.

- Batch compatible GPU optimization suite scenarios even when scenario screening is disabled,
  preserving scenario scoring, exact validation, and existing dispatch limits.

- Reduce live monitor CPU use by resolving strategy settings once per symbol and side within each snapshot.

- Reduce live candle-gap scan CPU use by reusing indexed metadata within each read cohort while preserving retry and shared-cache freshness behavior.

- Avoid repeated sorting of already ordered live candle arrays while preserving duplicate ordering and detached read results.

- Add Lighter USDC perpetual trading through CCXT, including existing API-key authentication,
  one-way and reduce-only orders, cross/isolated margin, leverage, live and historical market data, and
  paginated fill/PnL history with restart reconstruction. See the Lighter setup guide.

- Reduce live HSL candle-processing CPU use by retaining immutable native source rows and avoiding per-minute temporary allocations; every projection and risk decision still uses the current observation window and account inputs.

- Replace GPU successive halving with one scenario-based screening pass: select
  `optimize.gpu.screening.scenarios`, promote a Pareto-diverse subset, then evaluate survivors
  across the full suite before exact Rust validation. Remove implicit history fractions;
  disabled legacy configs migrate with a warning, while enabled legacy configs fail early
  with explicit migration instructions. Active halving checkpoints require a fresh run.

- Add `backtest.limit_order_fill_buffer_pct` (default `0.0`) to require a strict additional price
  crossing before limit fills. The buffer uses a fraction of the order price, leaves market
  execution unchanged, and is supported by CPU backtests and CPU/GPU optimization, including
  suite overrides. GPU fill boundaries are prepared once without changing kernels; caches and
  checkpoints distinguish fill assumptions.

- Default Bitunix live quote refreshes to the requested symbols so unrelated quiet markets cannot
  delay protective or ordinary order planning. Explicit bulk overrides remain supported.

- Reconcile incomplete HSL fill history locally, preserving completed episodes when a
  new position arrives before its entry fill and retaining losses from partial-close histories.
- Share a coin-side position/fill settling gate across trading actions: start qualifying fill
  reads at least five seconds after a noticed position change, with a 15-second hard cap per
  unresolved burst so failed requests or repeated changes cannot indefinitely block this gate.

- Make HSL per-minute backtest diagnostics opt-in with `backtest.hsl_detailed_report=true`. Default backtests retain summaries and RED/flat/restart events with lower runtime and memory use; enable the option for full traces and HSL drawdown plots. Trading results and analysis metrics are unchanged.

- Speed up HSL backtests by converting diagnostic samples directly to Python, without an intermediate JSON tree; preserve complete reports and skip unused sample construction during optimizer evaluations. Compute worst-percentile statistics by selecting and sorting only the required tail, and avoid unused EMA suffix statistics.

- Make offline HSL replay comparisons insensitive to async scheduler pass counts,
  while retaining raw diagnostics and strict trading/readiness comparisons. Settle pending
  history reads within the existing bounded fake-cycle loop before advancing scenario time.

- Reduce HSL CPU allocations by streaming the shared numerical signal into
  its controller and reusing validated simulator buffers and policy references.
  Diagnostic output, current decisions, and reconstruction fallbacks are preserved.
- Reduce HSL Trailing Martingale Metal optimizer overhead by sizing private arrays to
  the prepared coin count, preserving full-capacity results and temporal replay.

- Support HSL in multi-coin Metal/CUDA optimization for both strategy families,
  all signal modes and one or both position sides, with bounded independent history,
  static coin-policy overrides, exact Rust validation and checkpoint resume.

- Further reduce HSL replay allocations by reading bounded episode samples
  directly, preserving duplicate-minute observations and the numerical reference.

- Reduce HSL GPU history memory by storing compact minute samples and
  summaries of completed blocks, preserving same-minute peak/EMA updates and
  bounded-lookback behavior while allowing larger candidate batches.

- Support HSL single-coin GPU optimization on Metal and CUDA in coin, pside
  and unified modes, including canonical policy bounds, exact Rust validation and resume.
  GPU history scratch is bounded
  and current-equity signal arithmetic has parity coverage.


- Further accelerate HSL backtests and CPU optimization by retaining factual
  PNL/UPNL traces between ordinary fills and balance changes, while reevaluating the shared
  controller against the current inputs. Episode/window changes still rebuild history.

- Accelerate HSL backtests and CPU optimization by replaying only the latest
  relevant episode and incrementally evaluating unchanged observations. Fills, budget/slot
  changes, lookback clipping and sensitive numeric comparisons rebuild the shared reference.

- Report bounded optimizer population and starting-config progress every five minutes while CPU
  evaluations are still pending, including completed, pending, elapsed, rate and estimated time.

- Reduce HSL replay allocations and repeated exact-cashflow summation without
  changing reconstructed signals, lifecycle decisions, or diagnostics.

- HSL services completed ordinary plans before the next account refresh can invalidate
  them. Slow preparation tolerates raw-balance drift while preserving its strategy inputs;
  final Rust calculation and connector admission still require the same raw balance, so
  realized-loss, exposure and HSL risk checks remain authoritative. Empty plans retain their
  account/fill receipt, and shutdown prevents further protective or ordinary submissions.

- HSL now uses one best-effort fill reconciliation path for drawdown and cooldown.
  Known fill quantities are preserved with minimum feasible opening inventory and explicit
  current-position adjustments. Missing or ambiguous history and read ordering produce
  diagnostics instead of a second veto on estimated flats. Fresh flat positions complete
  missing closes at an estimated last-fill time; delayed history rebuilds the result.

- Keep shared quote requests alive when one reader times out, so HSL quote deadlines
  cannot cancel ordinary planning and repeatedly restart the bot. Shutdown still cancels shared
  requests and awaits their cleanup before closing clients through every close path. Late non-transient
  failures, including malformed result shapes, reach
  the next reader even after all original readers time out; freshness requirements remain unchanged.
  Outer shutdown deadlines include quote cleanup time before the client-close allowance.
  Replacing maintainers leaves shared quote requests alive; client and event cleanup is still
  attempted when an earlier client close fails. Cleanup preserves the first failure and completes
  its bounded quote wait even when the close caller is cancelled. Teardown prevents new quote
  requests, and connector failures during cleanup remain visible and propagate from direct close.
  Completed failures are delivered before cache reads or replacement requests even if their callback
  has not run. Concurrent abandoned failures are retained separately and delivered together, so
  one failed request cannot hide another. Active waiters retain ownership of their own errors;
  unrelated reads receive only abandoned outcomes. Restart and graceful shutdown also report retained failures; independent client
  cleanup stays bounded when a client suppresses cancellation. Abandoned readers do not leak
  connector exception text through Python 3.14 shield diagnostics.

- Report HSL account and health equity from current balances, positions and cached
  quotes instead of retaining the startup placeholder. Missing or stale inputs show unavailable
  equity; reporting does not fetch data or affect trading.

- Let fresh exchange-flat positions complete HSL protection when closing fills are
  missing or ambiguous. If the final boundary cannot be reconstructed, use the latest retained
  fill in that scope as a disclosed cooldown timestamp estimate; repeated reads and restarts
  do not renew it. Delayed history can correct the anchor.

- Reduce HSL write-admission cost by reevaluating the order's authorizing scope: one
  coin-side, one whole position side or the whole unified portfolio. Complete current-account
  confirmation and freshness checks remain required.

- Reduce HSL live snapshot overhead by retaining immutable projected minute prices in
  Rust across capture and evaluation, with unchanged reconstruction and freshness requirements.

- Reduce HSL historical price-projection overhead while preserving source selection,
  conflict handling, gap filling and diagnostics.

- Preserve explicit HSL portfolio policies and optimizer bounds when cleaning or exporting
  configs and recording fitness contracts. Do not restore removed legacy tier fields or invent
  missing unified/restart choices. Preserve prepared coin membership in single-run CPU optimizer
  results so unchanged runs can resume.

- Avoid duplicate HSL snapshot reconstruction when selected prices already have the
  required minute grid. Each evaluation still rebuilds from current facts; sparse and damaged
  histories keep their existing approximation path.

- Reject HSL optimizer objectives and limits that refer to nonexistent unified-mode side
  controllers or disabled policies, including portfolio metrics when every controller is disabled.
  Coin mode resolves overrides for actual dataset
  members, including combined-dataset market identities; scenario selection remains respected.
  General side-performance metrics remain available.

- Add HSL lifecycle diagnostics and separate simulator reports, including
  instantaneous zero-cooldown stops, replay deduplication and one portfolio counter
  in unified mode. Reports do not supply trading state.

- Preserve Bitget UTA linear fill quantities when reported quote values are rounded.
  Repair previously inferred contract multipliers on cache reload so fully closed positions
  leave no phantom dust that can block trailing fill confirmation after a new entry.

- Identify GPU temporal replays with suite scenario labels, suite-pass position, and a
  replay ID. Explicit start and completion messages distinguish new
  scenario or candidate-batch passes from a stalled or restarting evaluation.

- Increase NVIDIA Trailing Martingale multi-coin temporal replay batches to at most
  1,024 candidates, with shorter history chunks preserving per-dispatch work limits.
  Apple GPU batches and strategy calculations retain their existing behavior.

- Prevent GPU optimizer rank halts caused by near-ties or opposing objectives cancelling in
  scalar scores when complete per-objective evidence confirms agreement. Preserve constraint
  gates and material rank-disagreement checks, add a separate `drift_rank_halt` override, and
  persist objective evidence with score-spread and error diagnostics for reproducible recovery.

- Reduce GPU optimizer memory use by sharing full coin selections across suite
  scenarios and losslessly packing CUDA minimum-quantity relations into signed bytes.
  Apple GPU input packing and GPU memory safety limits are unchanged.

- Add `backtest.offline` / `--offline y` for backtests and optimization: reuse cached
  metadata regardless of age, prohibit remote data fetching, verify local coverage,
  and retain data snapshot fingerprints. Live behavior is unchanged.
- Repair KuCoin sparse candle gaps across adjacent retry records, and retry failed
  boundary verification after five minutes so trailing inputs can recover. Avoid
  refetching already cached history when adjacent records jointly defer a gap. Bound
  coverage scanning and skip proof requests whose boundaries exceed one page.

- Preserve missing Bitunix fill fees as unavailable so the configured fee fallback
  applies; explicit zero fees and rebates retain their reported values.

- Apply the shared 30-second request timeout to KuCoin clients and honor explicit
  timeout overrides and native CCXT credential names while preserving broker signing.

- Improve NVIDIA Trailing Martingale multi-coin screening throughput with smaller CUDA
  thread blocks for unchunked replays. Apple GPU dispatch and strategy arithmetic are unchanged.

- Quantize single trailing-martingale close prices before backtest fill peeks, matching
  expanded close bundles and preventing off-tick simulated fills.

- Reduce CPU usage during long NVIDIA GPU optimizer screening waits,
  preserving GPU calculations and Apple GPU synchronization behavior.

- Reduce NVIDIA multi-coin GPU optimizer memory and screening overhead by compiling
  per-candidate coin storage to a capacity matched to the dataset. Apple GPU compilation is unchanged.

- Reduce GPU optimizer candidate-packing overhead by assembling parameter columns directly,
  preserving side-specific values, fixed coin overrides, and EMA coupling.

- Add experimental NVIDIA CUDA GPU optimization on Linux and Windows WSL2 with the
  `gpu-cuda` install extra, sharing the existing GPU strategy kernels and exact Rust validation.

- Accept `long_short_profit_ratio` as an alias for `pnl_ratio_long_short` in optimizer scoring
  and limits, including GPU optimization, reusing the existing metric calculation.

- Reuse available position-log prices for passive balance equity diagnostics, including
  the existing 60-second candle fallback. Label older/candle valuations as estimates and
  explain unavailable equity without changing trading or risk freshness requirements.

## v8.1.0 - 2026-08-10

- Scope coin-mode HSL fill-history readiness for `restart_after_red_policy=always` to the
  fill-proven held episode plus the flat-scope cooldown horizon. Recent fills for a currently flat
  scope, ambiguous held reconstruction, `threshold`/`never`, and pside/unified modes retain the full
  configured lookback; effective per-coin HSL settings are honored, pending/degraded PnL blockers
  use each pair's own active episode, and the requirement is rechecked after refresh so delayed or
  side-ambiguous fills fail closed. Coin finalization no longer requests unused account-wide PnL.

- Gate.io multi-currency futures balance events now publish bounded settle-currency
  composition diagnostics (wallet amount, available margin, reserved IM/order
  margin, unrealized PnL) and select the quote-matched futures-account row instead
  of blindly using `info[0]`. Trading wallet balance continues to reconstruct from
  available + position IM + order margin − unrealized PnL so resting-order
  reservations do not resize risk inputs.
- Prevent unrelated spot or unloaded-DEX rows in Hyperliquid's public `allMids` payload from
  aborting live ticker snapshots. Unknown exchange-returned identifiers are filtered at the
  connector boundary, while requested-market completeness and malformed known-market prices
  remain fail-closed.

- Allow the complete per-side HSL group in coin overrides when the global
  `live.hsl_signal_mode` is `"coin"`. Resolved per-coin HSL settings now drive both live
  supervision and Rust backtests; inline HSL patches fail in `pside` or `unified` mode, while HSL
  fields from complete override files are warned about and ignored outside coin mode. The signal
  mode remains global and cannot be changed by a coin override.

- Refine the coin-override policy: allow per-coin
  `bot.<side>.risk.entry_cooldown_minutes` and
  `bot.<side>.unstuck.ema_gating_enabled`, retain
  `bot.<side>.unstuck.loss_allowance_pct`, and stop allowing per-coin
  `bot.<side>.risk.we_excess_allowance_mode`. Configure the allowance mode globally.

- Make coin overrides explicit, typed patches instead of hydrated config diffs. File values now
  precede inline values without losing intentional resets to defaults, false, or zero; each resolved
  per-coin config is validated before use; normalized symbol collisions and strategy-kind mismatches
  are rejected; and configured override files fail closed when missing, unreadable, malformed, or
  invalid. Live and backtest consumers now resolve canonical grouped bot fields consistently.

- Refresh hardcoded schema defaults and the mirrored example config from the latest
  long-only trailing-martingale canon candidate: update `bot.long` parameters,
  `optimize.bounds`, and `live.approved_coins` (replace CRO with TON; reorder coin
  list). Backtest suite scenarios and unrelated defaults are unchanged.

- Stop inferring missing fill history from long periods without executions. Fill lookback
  coverage is now proven by successful exchange-endpoint traversal; only actual failed bounded
  fetches create unproven ranges, which remain retryable under the live execution loop's backoff
  until a successful response (including an empty response) clears them.
- TWEL-gated market entries and their final minimum-order guard use executable touch, and next-only
  short entry quantities are re-cropped after directional price quantization.
- Directionally quantize passive WEL auto-reducer prices away from off-tick executable touches so
  limit reducers cannot become crossing orders merely through price-step rounding.
- Resolve exchange market identifiers without lossy pre-normalization: exact CCXT symbols,
  native market IDs, multiplier-prefixed bases, and `exchange::<native-id>` identities now take
  precedence on every exchange. Convenience aliases that match multiple markets fail closed with
  their candidates instead of selecting an order-dependent first match, missing exact identifiers
  and namespaced HIP-3 aliases fail closed instead of normalizing to another market,
  suffix-bearing native IDs remain lossless,
  contradictory qualified source mappings are rejected, unqualified native IDs that identify
  different contracts across configured exchanges require venue scope, and the same scaled-contract
  identity check applies to ordinary convenience aliases; suite scenario identifiers
  are validated and reconciled after union, inception discovery is limited to requested/live
  venues and uses the offline fake timeline locally,
  source and approved-market aliases are coalesced before dataset preparation, conflicting
  duplicate coin and market-settings overrides are rejected consistently, unresolved delisted
  fill IDs preserve their raw historical symbol, resolver changes invalidate old HLCV and
  first-timestamp/inception caches now retain and revalidate resolved-symbol provenance, prepared
  HLCV cache keys track current resolved venue symbols
  after refreshing configured and source-only venue metadata,
  unknown combined-market inception cannot satisfy positive minimum-age rules,
  backtest-only coin sources cannot rewrite live approvals,
  invalid live identifiers disable only their own eligibility while unresolved ignored IDs retain
  only their own prior restrictions, `approved_coins="all"`
  unifies quote variants and equivalent `k`/`1000` scaled contracts while keeping scaled and
  unscaled markets distinct, rejects unavailable exact source overrides for active coins,
  emits exchange-scoped identities for remaining collisions, and generated symbol maps plus durable
  per-exchange ambiguity tombstones remain deterministic across cache refresh order. Live coin
  overrides are rebuilt atomically so a failed metadata refresh cannot expose a partial override map.

- Reconstruct trailing extrema for positions older than an exchange's retained 1m candles with
  the shared 1m, 5m, 15m, then 1h historical-resolution ladder. Coarser candles are limited to
  the old leading prefix, their source counts and exact-1m boundary are logged, and a real recent
  1m suffix remains mandatory; missing or internally sparse recent data still makes only the
  affected trailing input unavailable.
- Move live trailing-input availability into Rust's side-scoped planning contract. Missing
  trailing extrema now suppress only entry or close branches that actually consume them while the
  other branch, other position side, panic, and independent reducers remain available. Remove the
  Python post-reconciliation exception matrix so stale orders absent from current Rust intent are
  cancelled normally.
- Make HSL restart price reconstruction portable across exchanges with limited candle retention.
  Replay now uses the finest available historical resolution in a fixed 1m, 5m, 15m, then 1h
  ladder for the older leading prefix, reports approximate source counts, and never uses coarser
  candles to conceal gaps inside the available 1m era. Fill-based episode boundaries, realized
  PnL, and fees remain exact.
- Route Bitget public OHLCV requests through the complete classic futures history endpoint even
  when the authenticated account uses UTA/Elite v3, preventing older available candles from being
  omitted from live EMA windows while retaining UTA routing for private account and order calls.
- Recognize repeated exclusive switching between complete order cohorts as live
  order-churn evidence. Alternating long/short or order-type intent can now use
  the existing account-wide far-order allowance without merging position-side
  identity; first appearances, isolated switches, uncertain history, and
  recently stable orders remain fail-open. Switching duration stops advancing
  when the current run begins, and a completed stable run prevents an older
  switching episode from being resurrected by one later transition while
  emitting the existing history-reset telemetry. Short switching intervals do
  not mask later sustained price or quantity drift, and ladder cardinality must
  remain consistent for every recurring cohort.
- Short market entries and promoted partial market closes are sized and trimmed from their
  executable touch so
  minimum-notional validation remains consistent across Rust planning, live execution, and
  backtesting, including after TWEL entry gating. Blocked
  loss-gate closes use that same execution price when validating their diagnostic exchange minimum.
  Limit-close minimums use each emitted limit price, drop below-minimum legs from mixed ladders before
  absorbing the remaining position dust, preserve an exact below-step remaining position when that is
  the only executable full close, and clamp short close prices to the minimum positive tick. Live
  execution-policy validation also canonicalizes only representation-noisy, tick-aligned
  submitted books to the same float Rust decodes from JSON.
  Off-tick trailing-strategy entry prices now quantize away from the spread in both next-only and
  expanded-grid paths so a passive bid is never rounded up and a passive ask is never rounded down.
- WEEX now recognizes exact structured error code `-1058` as a temporary per-symbol API-trading
  suspension. The affected symbol enters a configurable RAM-only cooldown (six hours by default):
  flat symbols use graceful stop, held symbols use TP-only while retaining close and panic
  management, and protective closes bypass failed entry-only leverage setup. The initial failure
  remains restart-budget-visible without charging skipped retry-backoff cycles; expiry retries
  automatically, each repeated qualifying response refreshes the deadline, and bot restart retries
  immediately. Cooldown duration validation is bounded so an extreme numeric value cannot overflow
  and mask the original exchange failure.
  The shared policy is available to future connectors only through their own exact exchange-code
  classifiers.
- Prevent symbols retained for existing positions or open-order reconciliation from becoming live
  forager candidates after removal from a side's approved set. Disapproved symbols now remain in
  graceful-stop or manual mode according to `live.auto_gs` while their existing state is managed.
- Reduce peak memory during combined candle preparation by releasing exchange-candidate frames
  after volume normalization and consuming selected frames as dense arrays are materialized.
- Scope live candle/EMA readiness to the Rust actions that consume it instead of deferring the
  entire planner cycle when one active symbol lacks a completed candle. Known missing EMA inputs
  remain explicit and value-free; backtests and unannotated Rust inputs stay strict, stale resting
  strategy orders are cancelled through normal Rust-authoritative reconciliation, entry and close
  strategy branches remain independent when their input needs differ, and independent panic,
  WEL, and TWEL reducers may continue when their own inputs are complete. The live producer-boundary
  validator accepts and strictly validates Rust's corresponding scoped-unavailability warning. A
  `NaN` returned by the completed-candle EMA API now follows that unavailable-input path instead of
  restarting the whole execution cycle; positive or negative infinity remains fatal.
- Harden combined-exchange HLCV preparation across independently downloaded datasets: equivalent
  full-range sources now follow configured exchange priority instead of total volume, robust
  complete-day median-log estimates replace arithmetic volume averaging, and underdetermined
  normalization fails loudly. `backtest.volume_normalization` now controls scaling and cache
  identity, while cache manifests and backtest dataset artifacts retain source-selection and
  normalization provenance.
- Reduce optimizer-suite startup time and peak memory by copying materialized candle datasets
  directly into shared memory instead of creating a redundant full-size intermediate array.
- Speed up combined backtest and optimizer-suite candle materialization by writing bounded
  time-major chunks instead of repeatedly sweeping the full memmap once per coin.
- Prevent unproven fill-history coverage from consuming the generic live restart budget; one reason-aware execution-loop backoff owns fill retries while planning remains fail-closed, and already-latched HSL RED supervision continues during coverage repair.
- Stop refetching every account surface when a known fill only gains authoritative PnL or revised fee evidence, while retaining confirmation for new source identities or structural fill changes; validate realized-PnL history once per Rust planning cycle instead of rescanning it for unstuck eligibility.
- Scope live fill-history readiness to enabled consumers: PnL risk keeps its configured lookback, entry cooldown proves only its structural-fill horizon, and bots without historical consumers use bounded recent ingestion.

- Live fill-history coverage now has one canonical verdict owned by
  `FillEventsManager`. Refresh, staged readiness, HSL replay, and realized-PnL
  consumers no longer duplicate cache/gap interpretation. Metadata that claims
  missing cached rows and malformed known-gap bounds fail closed and trigger
  repair or deferral, while confirmed empty windows remain valid.
- Prepared HLCV caches now key direction-agnostic candle data by the effective
  long/short coin union, allowing long-only, short-only, and both-side runs with
  matching data inputs to reuse one verified cache. Backtest artifacts report
  the current run's side membership separately from cache-build provenance, and
  optimizer data preparation derives reachable sides from optimization bounds
  so fixed-bound starts and Pareto restarts resolve consistently.
- Live Rust orchestrator output now fails fatally before diagnostics or reconciliation when its JSON
  (including duplicate keys, non-standard numeric constants, exponent-overflow floats, or decoder failures), required order
  batch, order fields, aggregate
  close quantity relative to the submitted position using representation-scale tolerance even for
  tiny contracts, conversion identities, complete per-symbol
  mode state, or required consumed diagnostic collections are missing or malformed. Diagnostic
  validation rejects impossible realized-loss blocks. Order-field validation includes overflowing
  numeric values, execution type
  inconsistent with the submitted market policy, order book, and near-touch threshold, and priority
  inconsistent with Rust's order and submitted-mode rule. It also rejects order families forbidden
  by the submitted mode or flat-side eligibility, rejects all orders for globally disabled sides,
  requires each flat-side entry batch to contain the strategy's valid initial family while
  preserving Rust's recursive initial-plus-grid ladders,
  rejects initial-normal entries for held trailing-strategy sides, multiple initial-partial entries,
  and multiple EMA Anchor entries for one symbol-side,
  enforces flat active-set caps, forced-normal active-slot reservations, and one-way initial-side
  exclusion, requires flat entries to agree
  with their active/allow-initial diagnostics, rejects foreign-strategy families and competing
  protective reducers, rejects protective reducers whose direct submitted unstuck, WEL, or TWEL
  enablement is disabled, requires panic reducers to close the full submitted position, rejects
  entry quantities below the submitted effective exchange minimum or
  outside the submitted quantity step, rejects close quantities below their effective minimum or
  outside the submitted quantity step except for an exact remaining position, rejects limit
  prices outside the submitted price step, requires diagnostic effective modes to match Rust's
  submitted mode/position/global-enable rule,
  requires order-type names to round-trip through Rust's
  canonical ID mapping, rejects legacy inflated-entry enum variants which have no Rust producer,
  and validates active-state diagnostics in both directions for ineligible
  sides and eligible managed positions, while preserving Rust's
  held-position DCA and configured HSL panic market closes as explicit Rust
  behavior (the latter is the protective exception to `live.market_orders_allowed`). The bot no longer
  converts a fabricated empty batch or usable subset which could cancel existing orders. Normal
  live calls emit a correlated failed-return event before propagating the error, and HSL RED
  supervisors no longer swallow fatal producer failures. Impossible loss-gate blocks are rejected
  when Rust bypasses that gate for panic reducers, the submitted policy disables the gate, or the
  block reports a different loss percentage than the submitted policy, and when the submitted
  side is flat, manual, panic, globally disabled, or uses a different strategy family. They are
  also rejected for reducer families disabled by their submitted unstuck, WEL, or TWEL gates,
  including the global auto-unstuck gate, or when their quantities violate the submitted close
  step, effective minimum, or position cap. Rust now
  also quantizes effective minimum quantities to the submitted quantity step without overshooting
  already aligned floating-point values, including valid quantities below ten decimal places, or
  collapsing a positive sub-step minimum to zero, including when an aligned step multiplication is
  represented one ULP below the exchange minimum, while quantities genuinely above a step still
  round up, preserves exchange-step precision in all shared Rust rounding paths while retaining
  ten-decimal cleanup for ordinary steps, and recomputes minimum entry quantity after the final
  strategy price is quantized so minimum-cost orders remain valid. Live validation scales cost
  tolerance to floating-point precision instead of admitting orders below tiny exchange minimum
  costs, and quantity-minimum
  tolerance is likewise restricted to floating representation error for both entries and partial
  closes. Market-entry minimum cost is validated against the submitted executable touch rather
  than the producer's reference price. Positive entry cooldowns retain Rust's single-entry staging
  rule after the time window expires, and positive trailing-martingale entry retracement retains
  Rust's single-entry staging rule even when cooldown is zero, canonical martingale entry and close
  families must match their submitted grid-versus-retracement branches, and EMA Anchor emits at
  most one entry and one close per symbol-side. EMA Anchor closes promoted to market execution are
  resized from the executable touch before aggregate-close and realized-loss gating. Canonical
  trailing-martingale retracement emits at
  most one trailing close per symbol-side, and close minimum-cost validation uses the emitted limit
  price or executable market touch. Held positions in enabled panic mode require Rust's
  full-position panic close. Loss-gate diagnostic prices must match the submitted exchange step.
  WEL and auto-unstuck limit prices are
  directionally quantized from off-tick book quotes before minimum sizing and
  loss projection. It quantizes EMA Anchor
  touch prices in the protective direction without moving float-noisy aligned touches, preserves
  positive bid and ask ticks below ten decimal places, keeps the minimum positive tick for short
  closes while suppressing long entries when no positive tick exists at or below the selected bid,
  restricts aligned-tick snapping to floating representation error, and keeps panic limit prices
  valid when the submitted top-of-book quote itself is off tick, including low-priced books at or
  near one price step and valid tiny increments, without skipping a tick because of ordinary
  floating-point noise. Quantity-step and price-step validation admit only floating representation
  error, so genuinely off-step values cannot hide inside a fixed fraction of the increment. Close validation rejects
  positions at or below Rust's final
  close-trimming dust threshold before applying the exact-position exception, and panic-limit
  prices must match Rust's exact one-tick protective formula for the submitted book. Full-position
  close checks tolerate only floating representation noise between Rust's step-rounded quantity
  and the submitted position. Entries are
  rejected when the submitted fill timestamp and cooldown make Rust's deterministic add-order gate
  active. The complete
  serialized diagnostic envelope now requires and
  validates every Rust warning variant. Enum-shaped producer fields fail fatally even when
  malformed as JSON arrays or objects, including loss-gate warning policies, and graceful-stop
  mode uses Rust's exact nonzero-position rule. Unstuck reducers must agree with Rust's submitted
  global auto-unstuck gate. Forager selections and flat active state must agree in both directions:
  selected symbols are flat and active, and every non-forced active flat symbol appears in the
  corresponding selection, while allowing Rust's later one-way tie-break to disable initial entry
  on one selected side.
- Live fill readiness now separates proven structural fill history from realized-PnL
  quality. Pending or synthetic PnL continues to block and repair before enabled HSL,
  auto-unstuck, or realized-loss logic can run, but no longer defers all fill-dependent
  planning when every authoritative-PnL consumer is disabled. Zero-exposure unstuck
  configurations follow Rust's disabled behavior, monitor snapshots leave disabled
  unstuck allowances unavailable instead of reading unsafe PnL, and coverage failures
  retain their coverage-specific diagnostics and retry classification.
- Live health-summary PnL now counts authoritative net realized PnL only.
  Pending and synthetic fill estimates remain visible in fill diagnostics but
  no longer create temporary fill-identity bookkeeping solely to correct the
  uptime metric after enrichment.
- Flat forager candidates can now persist proven-final public 1m WebSocket
  candles through the canonical candle path, reducing routine candle REST
  pressure while retaining REST for startup basis, gaps, reconnect recovery,
  prolonged silence, and periodic integrity audits. CCXT cache provenance and
  successor timestamps prove finality; each watcher session primes its first
  snapshot without persisting replayed rows, integrity audits force a REST
  overlap even when the WebSocket tail is fresh, and WebSocket silence never
  creates a synthetic no-trade candle. Changed values may correct an existing
  canonical timestamp, while extending the tail requires fresh-successor proof;
  shard persistence is read-verified before a WebSocket candle is exposed to
  cache and EMA readers, including on immutable legacy-backed days. Unstable
  streams cool down to REST-only maintenance before retrying automatically, and
  the subscription reconciler remains ready for runtime transitions into
  forager mode.
- Dynamic candle WebSocket removal now lets the owning watcher consume CCXT
  Pro's unsubscribe wake-up before cancellation, avoiding orphaned-future error
  spam, and reconciliation retires a removed symbol batch with one supported
  bulk unsubscribe. Bulk and singleton unsubscribe calls, watcher cancellation,
  and post-cancellation waits are hard-bounded even when connector coroutines
  suppress cancellation. Removed watchers remain owned until retirement returns,
  and abandoned watchers remain marked retiring until they actually stop.
  Internal bot restarts delegate the single maintainer cancellation to outer cleanup,
  then await teardown and close event,
  monitor, and exchange-client resources before constructing the replacement
  bot; cancellation-resistant tasks cannot extend cleanup beyond the bounded
  grace deadline, and an incomplete event-pipeline shutdown no longer permits a
  blocking monitor-publisher close to stall replacement. Correlated private
  incident records retain bounded full frame chains at normal log level while
  excluding exception text, locals, source lines, and credentials; hostile
  traceback accessors degrade only the optional diagnostic projection.
  Background forager refresh
  also distinguishes currently fetchable missing candles from verified
  no-trade continuity and retry-deferred gaps, preventing sparse KuCoin markets
  from repeatedly consuming REST budget while raw coverage remains honestly
  unavailable where proof is incomplete. Gap normalization preserves those
  proof- and retry-epoch-specific ranges so adjacent unverified or newly
  finalized minutes remain refreshable, using log-linear sweep normalization
  for large sparse histories.
- Coin-mode HSL startup now bounds and rebases `always`-policy held-pair
  replay at a fill-proven current episode plus any cooldown-linked predecessor
  episodes,
  so exchanges with limited recent 1m history do not strand a protected open
  position on irrelevant older closed episodes without carrying their realized
  PnL into the current episode. Startup failures also retain a
  correlated private bounded frame chain at normal log level while the console
  remains compact.
- Bitget UTA private order updates now use the native `holdSide` field for
  hedge position attribution. Hyperliquid briefly retries a sparse order-open
  event when a concurrent local create is still awaiting its exchange ID, then
  accepts it only through the existing exact acknowledged-ID contract. These
  fixes avoid unnecessary authoritative REST refreshes without weakening
  foreign or ambiguous order handling.
- Background forager candle refresh now charges its REST budget per attempted
  symbol/timeframe fetch instead of reserving a whole batch before execution.
  Wall-time or lock timeouts briefly defer only the affected surface, preventing
  one slow symbol from consuming the batch budget and starving other candidates.
  The remaining cycle time is also shared across the remaining selected surfaces,
  so sparse-history pagination cannot consume the entire wall-time allowance before
  later candidates receive a refresh attempt.
- Added production Bitunix USDT perpetual-futures support through a native signed REST and
  WebSocket connector, including complete market metadata and top-of-book coverage, live-candle
  pagination, hedge-mode order and position reconciliation, account configuration, realized-PnL
  fill events, long/short reduce-only order lifecycles, honest identifier-only market-order
  acknowledgements, strict complete open-order pagination, and bounded REST ticker snapshots when
  WebSockets are explicitly disabled. The connector rejects invalid order quantities and
  case-insensitive authentication-header collisions, isolates malformed order-detail rows, retains
  synthetic ticker provenance, refreshes public ticker subscriptions as markets change, times
  ticker-cache freshness locally, reconciles malformed private-WebSocket rows, sends the venue's
  JSON keepalive on idle private streams, supplies conservative documented VIP0 futures fees to
  live planning, retries transient native market-discovery failures, and uses native public REST
  market loading during cold-cache CLI startup instead of falling through to CCXT.
- Fills sharing a single millisecond are now ordered by the position chain the exchange reports
  with each fill instead of by arbitrary response order. Hyperliquid executions retain their
  individual `startPosition` boundaries, and older coalesced cache rows are expanded back into those
  components before reconstruction. Within the same timestamp cohort, a recovered close basis is
  propagated through a following add only when the raw close component explicitly reports PnL, so
  both the terminal size and VWAP can confirm the authoritative position without inventing a zero
  PnL or carrying an unproven basis across a history gap. If a position chain is ambiguous, trailing
  anchor selection keeps the existing fill order independently of mutable position state.
  Hyperliquid's recent-fill overlap counts timestamp cohorts and is not clamped forward by the
  time-based refresh checkpoint, preventing a same-millisecond execution burst or older cohort
  from excluding a late-arriving component. Legacy coalesced cache rows are split only when
  composite and canonical source identities, cohort fields, finite position-chain data, weighted
  price, quantity, PnL, and fees reconcile. An unreconciled aggregate triggers a recoverable cache
  quarantine and exchange rebuild before components are accepted.

- WEEX Futures orders now carry Passivbot's registered broker ID in the required
  `newClientOrderId` prefix while preserving Passivbot order-type markers for
  reconciliation and fill diagnostics.
- Retired the diagnostic-only Python planning-availability Cartesian product
  and its routine `planning.symbol_state` event. Snapshot provenance, actual
  planning deferrals, EMA degradation, Rust results, reconciliation, and
  initial-entry outcomes remain available through their canonical structured
  events; live trading and readiness enforcement are unchanged.
- Optimizer suites may now select the scoring basis independently for each objective. A scoring
  entry may set `scenario` to a named suite scenario, set it explicitly to `null` to use suite
  aggregation, and optionally set `aggregate` to `mean`, `min`, `max`, `std`, or `median`.
  Omitting `scenario` inherits `optimize.objective_scenario`; aggregate objectives without an
  explicit reducer inherit the metric-specific or default `backtest.aggregate` rule.
- Optimizer suite limits may now select a named `scenario` independently of scoring. Limits with
  an omitted or null `scenario` keep using suite aggregation and their explicit `stat` or
  `backtest.aggregate` fallback. Named-scenario limits use that scenario's metric value and reject
  an accompanying `stat`. Scenario labels are normalized consistently and retain generated labels
  after filtering. Named-scenario limits are validated against the active labels before data
  preparation, including when suite mode is disabled. The Pareto dashboard also applies forbidden
  `inside_range` bands and optimizer-compatible `auto` directions to scenario-specific limit
  columns, quotes scenario labels containing its boolean separator, honors disabled limits, and
  parses generated not-equal filters. Pareto CLI filtering likewise resolves `auto` limits with
  the optimizer's default metric directions. Iterative backtesting rejects unsupported
  scenario-specific limits before loading markets or preparing datasets.
- Optimizer starting configs may now be pre-filtered from stored Pareto metrics with
  `--filter-starting-configs` and optionally reduced with the same `anchors-farthest` selection as
  `pareto-compress` via `--compress-starting-configs N` (`--starting-configs-max N`). The optimizer
  warns that stored metrics are not verified against the new run and fails loudly when metric
  artifacts are missing, malformed, or all rejected. Active-scenario aggregate preselection matches
  suite runtime behavior by aggregating each metric over the selected scenarios that emitted it.
- Live EMA preparation now batches compatible spans per symbol and metric family, including bounded
  cache-only fallbacks for stale forager candidates, and complete candle windows bypass redundant
  Python gap reconstruction. A failed combined read retries each span through its primary reader
  before using bounded fallback, preserving shorter complete EMA windows. Batched cache-only
  fallbacks likewise validate coverage per span so a missing long-window prefix does not discard a
  complete shorter fallback. Metadata-only candle refreshes no longer invalidate otherwise
  identical open-tail projections, while candle-content and known-gap changes written by another
  bot process invalidate the affected cached projection. This removes repeated candle-window loads
  and projection recomputation. The final scalar EMA recurrence now runs in the Rust extension with
  the same sequential floating-point and non-finite-sample semantics, without changing
  completed-candle freshness, gap handling, or EMA math.
- KuCoin aggregate position-cycle PnL reconciliation is now idempotent across overlapping fill
  refreshes: a pending trade row no longer discards an already reconciled authoritative value, while
  a genuinely revised position-history total still updates the affected lifecycle.
- The in-memory order replacement churn gate now emits a compact account-wide admission-reason
  summary every ten minutes, distinguishing allowed near-market, stable/new, risk-critical, and
  allowance-backed creations from deferred candidates.
- Gate multi-currency futures balance now remains stable while resting orders reserve and release
  margin, preventing balance-driven ideal-order resizing and reconciliation churn. Passivbot
  reconstructs account margin balance from Gate's available, position-margin, and order-margin
  fields instead of treating available margin as equity.
- KuCoin 1m sparse-gap repair now immediately includes the nearest real candle on both sides of an
  unresolved interval, allowing one successful exchange payload to prove and materialize genuine
  no-trade minutes without first exhausting empty-range retries or waiting seven days. Empty,
  one-sided, malformed, or partially recovered responses are never converted into candles. Failed
  contextual verification preserves the unresolved gap and starts an independent bounded proof
  cooldown instead of consuming REST capacity on every candle read. Background forager
  refreshes also back off unchanged empty tails without ERROR spam while unexpected failures
  remain loud.
- Trailing extrema now use the configured bounded active-candle tail projection for a missing open
  1m tail after otherwise dense post-fill coverage. The temporary flat zero-volume rows are not
  persisted, delayed real candles replace them on the next cycle, and leading, internal, or
  over-limit gaps still make trailing state unavailable. Structured diagnostics identify the
  trailing consumer, symbol, position side, projection bounds, and consecutive fallback uses.

- Flat forager-selected symbols with resting entries now degrade to nontradable when required EMA
  inputs are temporarily unavailable, allowing normal reconciliation to cancel the stale entry
  instead of repeatedly crashing and restarting the whole live bot. Held positions and explicitly
  configured normal modes retain their strict required-input behavior. Bounded open-ended 1m gaps
  continue using provisional in-memory EMA projection even when retry metadata records the missing
  tail, so symbols remain tradable through the configured active-tail grace period and recover
  immediately when authoritative candles arrive. The same bounded open-tail policy now applies to
  stock perps instead of granting them an unbounded no-trade-tail exception. EMA reads also
  provisionally bridge unresolved gaps already bounded by later authoritative candles without
  persisting them, recompute when delayed real rows arrive, and refuse gaps wider than the live
  active-tail bound. Cache-only forager ranking carry-forward does not project unresolved internal
  gaps. Mixed fixed/forager sides retain strict readiness for the fixed side, and a dynamically
  managed resting entry is still cancelled if close, strategy, or ranking EMA degradation changes
  its side to the configured manual stop mode. A disabled opposite side no longer misclassifies an
  otherwise dynamic forager symbol as fixed-normal. Ranking degradation retires entries only on
  the affected side, while dynamic-forager eligibility survives the resulting symbol-level manual
  stop so a later identical ranking gap does not become an account-wide error. Failed or ambiguous
  cancellation attempts are retried only for the exact proven
  exchange/client order ID, including when an exchange ID appears after the client ID and after EMA
  recovery, without weakening ownership for orders first observed after the side enters manual or
  ordinary tp-only mode. Cache-only candidate close EMAs and completed-candle forager ranking
  metrics cannot reuse provisional active-strategy cache values; active-symbol quote-volume and
  log-range ranking reads are equally strict and remain separate from provisional strategy
  log-range inputs. Temporary bot-managed entry
  overrides such as HSL graceful-stop retain the same flat-symbol degradation behavior instead of
  promoting missing EMA inputs into an account-wide restart loop. Budget-derived forager ranking
  staleness also retains the active-tail grace period (10 minutes by default), so a large refresh
  budget cannot make flat candidates nontradable after only one or two missing completed candles.

- Supported CCXT private order streams now isolate malformed semantic rows from websocket
  transport health: unnormalizable rows are discarded with a bounded warning and force an
  authoritative account-state refresh, while valid rows in the same message are processed without
  reconnecting. Bitget side-attribution failures now use this path without logging raw payloads.
- Hyperliquid sparse private order updates now recover mandatory one-way position-side and
  close-only semantics by exact exchange order ID from the current authoritative REST open-order
  snapshot. Orders already resting at bot startup therefore avoid repeated semantic-rejection REST
  refreshes. A bounded recent copy covers terminal updates arriving just after reconciliation
  removes the order. Exchange-ID and client-ID aliases must agree, authoritative contradictions
  invalidate older cached semantics and cannot fall back to local acknowledgements, and
  snapshot-recovered rows still force account refresh because the snapshot proves semantics rather
  than local ownership. Missing, ambiguous, stale, and contradictory identities remain fail-closed.
- Binance's explicit `MarginModeAlreadySet` response is now treated as a successful configuration
  no-op at DEBUG instead of an ERROR; unknown margin-mode failures retain their existing loud
  handling.

- KuCoin private order updates now use the connector's actual exchange hedge mode for mandatory
  long/short attribution even when `live.hedge_mode=false` disables simultaneous strategy
  exposure, preventing valid updates without one-way `reduceOnly` metadata from reconnecting the
  watcher. Hedge-mode close-only effect now follows KuCoin's authoritative side plus position-side
  tuple when `reduceOnly` is omitted. KuCoin native higher-timeframe no-tick gaps are materialized
  only when bounded by real candles, absent from one successful raw payload, and no wider than the
  fixed 120-minute live connector policy, restoring required 1h volatility EMA readiness without
  allowing the simulation-only backtest gap setting to alter live behavior. Rejected or
  unidentifiable rows break payload continuity, expansion is bounded to the requested range, and
  later real candles deterministically replace persisted synthetic buckets. A later rejected real
  payload row evicts a cached sparse placeholder at the same timestamp; an unidentifiable rejection
  evicts cached placeholders between accepted page bounds or across the remaining requested range
  when those bounds are unavailable. Eviction also recomputes native-timeframe cache index bounds.

- Hyperliquid recent candle gaps now retry on a time-spaced schedule instead of
  exhausting the persistent-gap budget in consecutive live cycles while the
  venue may still publish an authoritative no-trade row. Accelerated retries are
  limited to bounded tail-sized gaps, and the retry decision now precedes ordinary
  present and tail-completion fetches without suppressing newly finalized candles
  beyond the deferred gap or repair of unrelated internal gaps. Deferred
  unverified rows remain absent from returned candle continuity rather than
  becoming synthetic zero-volume candles even when their retry is due or remote
  fetching is disabled. Targeted retries and day-coalesced historical fetches
  split around deferred ranges. Forced 1m candidate refreshes now detect partial
  pagination followed by an empty terminal page, allowing repeated failures to
  use the bounded in-memory retry delay without misclassifying complete
  overlap-pagination fetches. Persisted 1m rows trim or split stale known-gap
  metadata; unresolved remainders are deferred after partial recovery. Missing
  rows remain unavailable and are never fabricated by this recovery path, and
  large deferred ranges remain interval-based rather than expanding into one
  Python object per minute. Failed recent Hyperliquid persistent-gap retries
  retain the persistent retry cadence, and forced overlap refreshes split around
  deferred internal gaps. Gap retry metadata follows the manager's replay/live
  clock, partial historical pages flush their deferred index before propagating
  failure, and unresolved internal gaps keep dependent EMA windows unavailable.
  Overlap refreshes now stamp any attempted-but-unresolved known-gap remainder
  before later repair stages can retry it in the same request. Newly recorded
  1m gaps invalidate affected EMA/projection caches, while complete authoritative
  rows remain usable if stale gap metadata has not yet been trimmed.

- Binance and KuCoin private order streams now recover sparse Passivbot-owned
  hedge-mode updates only when the encoded client-order position side has an
  exact identity in this process's emitted-order registry, native position-side
  metadata is absent, and all supplied order identities agree with the same
  emitted record. Acknowledged identities remain registered while their orders
  are open, including orders resting longer than the normal foreign-writer
  lookback. Recovered updates force an authoritative account refresh without
  weakening strict REST open-order reconciliation. Genuine transport failures
  retain the existing bounded reconnect backoff.

- Forager monitor health now distinguishes approved candidates that are
  temporarily unrankable because volume/log-range or required candidate EMA
  inputs are unavailable from active-symbol trading degradation. Ranking-feature
  health is populated by the active Rust-orchestrator preparation path, candidate
  labels use the same market-age and effective-minimum-cost eligibility as live
  selection, all EMA health is cleared before a failed replacement bundle can
  leave stale state behind, candidates remain explicitly unrankable until a
  bundle completes, and active-symbol EMA failures retain their active
  degradation reason. Open-tail forager projection computes only close EMAs
  because ranking metrics must come from real candles, and latest-value EMA
  calculations avoid allocating an unused full series.

- Live trailing fill confirmation now accepts reconstructed position-price
  differences of at most one effective executable price tick to accommodate
  exchange rounding or truncation of sub-tick VWAPs, including Hyperliquid's
  significant-digit price ladder and its asymmetric spacing across powers of
  ten. Fill identity and reconstructed position size remain strict, the explicit
  position-opening replay retains its ordinary half-tick requirement, larger
  discrepancies remain fail-closed, and acceptance beyond the ordinary half-tick
  comparison emits one warning plus a structured diagnostic when confirmation
  clears.

- Live order-write failures now include bounded, sanitized exchange status, code,
  label, and reason fields when CCXT exposes a structured rejection payload through
  either an exception or a terminal result mapping, including OKX per-order
  `sCode`/`sMsg` details. Successful outcomes retain ordinary result summaries
  without misclassifying native success codes/messages as errors.
  Sensitive-marked values and long identifier-like tokens remain redacted; the
  existing bot restart error budget is unchanged.

- Gate.io now applies the configured leverage and margin mode before a symbol's
  first order creation. This refreshes Gate's leverage-derived position risk limit
  after contract risk-table changes instead of repeatedly failing valid orders
  with a zero risk limit. An hourly market refresh invalidates the configured
  marker when the effective leverage cap changes so the next entry refreshes
  the exchange configuration.
  A failed refresh blocks entries and advances the existing restart budget,
  while reduce-only closes remain eligible. Churn admission and the later
  configuration write now share one retry-eligibility timestamp so a backoff
  expiring mid-wave cannot introduce an unreserved signed action. Missing or
  invalid leverage-cap metadata is isolated to the affected symbol: entries
  remain pending and restart-visible, but market initialization and protective
  closes continue.

- Binance and Bitget private order updates now use the connector's actual exchange hedge mode for
  mandatory long/short attribution even when `live.hedge_mode=false` disables simultaneous
  strategy exposure. Valid hedge-account updates no longer enter the one-way normalization path
  and reconnect their watchers merely because native `reduceOnly` metadata is absent.

- Live trailing fill confirmation can now recover from a polluted historical
  `psize`/`pprice` residue when the exchange supplies an explicit position
  opening timestamp. Recovery is restricted to a single identified opening fill
  exactly matching both the opening and latest position-update timestamps, still
  requires its zero-state after-state to match the authoritative position, and
  emits an operator-visible fallback diagnostic only when confirmation actually
  clears. Multi-fill cohorts, later updates, proximity-only matches, and generic
  or update-only timestamps remain insufficient.

- KuCoin REST and private WebSocket clients now use IPv4 transport so API keys
  restricted to a host's stable public IPv4 address are not rejected when the
  host also has IPv6 connectivity.

- Simplified the live order-replacement churn gate to a recent Rust-ideal
  behavior filter. It now requires sustained monotonic price or quantity drift,
  measures stability from the current drift run, bounds the universal
  order-match tolerance to 0% through 1% (default 0.02%), rejects malformed Rust
  ideal orders before reconciliation, reuses the existing fresh market
  snapshot, performs one final churn-admission pass after exchange configuration
  and the fresh-market guard, then applies risk-first batch capacity only to
  admitted candidates. Removed
  account/config/list epochs, the wider tracking
  tolerance, flow-cost optimization, Hyperliquid request-budget reservations,
  and signed-action bookkeeping. Churn evidence remains economy-only: unmatched
  actual orders are still cancelled and near-market or risk-critical orders are
  never deferred. Symbols rotated out of the active universe release their RAM
  history even when position normalization retains flat zero-sized placeholders.

- Gate.io live configuration now accepts CCXT's `gate` exchange label as an alias,
  logs its normalization to Passivbot's canonical `gateio` identity, and consistently
  selects the dedicated Gate.io connector. Standalone market loading now also
  translates `gateio` to CCXT's renamed `gate` client without changing canonical
  cache, broker, event, or persisted-state paths. Gate's numeric REST account UID
  is normalized to the string required by CCXT Pro, while missing or invalid UIDs
  remain unavailable instead of becoming a cached `"None"` placeholder, preventing
  private order WebSocket reconnect loops after otherwise successful startup.

- Scope cancel-first create deferral to the symbol and position side of stale-order cancellations
  in hedge mode, or the whole symbol in one-way mode, while retaining conservative account-wide
  deferral for malformed unscoped cancellations.

- Monitor `state.latest.json` snapshots now refresh from a serialized background
  maintainer at least every five seconds, independently of successful planning
  cycles. Prolonged authoritative-data or planning degradation therefore remains
  visible without concurrent snapshot builds or any change to trading behavior.

- Live fill recovery now performs bounded historical refetches around degraded
  synthetic realized-PnL rows even when cache metadata already proves the configured
  lookback. Repair-only fetches preserve the incremental checkpoint and rotate through
  at most four independently bounded execution ranges per authoritative cycle. Bybit
  repair also advances a separately bounded closed-PnL update-time window so delayed
  records remain discoverable. Authoritative replacements are reported before later
  fallible refresh work; uptime health adds the full authoritative PnL for cached rows
  not previously counted by this process and applies a delta against the exact synthetic
  amount counted at runtime. Outstanding synthetic accounting is discarded after
  enrichment. Unresolved degraded rows defer risk planning with exponential backoff,
  retain pending/degraded PnL counts in structured cycle diagnostics, and do not consume
  the generic bot restart budget.

- WEEX REST and private WebSocket clients now use IPv4 transport so API keys
  bound to the host's public IPv4 address do not fail with `-1056 ILLEGAL_IP`
  when a dual-stack host would otherwise select IPv6.

- Documented Python 3.12 and 3.14 support, explicitly excluding Python 3.13 until its dependency
  set is supported and bounding package metadata to those validated minor versions, and fixed
  reentrant candle fetch-lock
  cleanup so a missing bookkeeping record no longer suppresses an exception raised by the
  protected operation. CI now builds the Rust extension and runs the Python suite on both Python
  3.12 and 3.14. Reentrancy is now restricted to the owning asyncio task, so parallel requests
  sharing one candle manager serialize same-symbol/timeframe fetches correctly. Installation
  examples now create the venv with the explicitly selected supported interpreter instead of
  assuming the system `python3` points to it.

- Reduced Hyperliquid account-state refresh churn by recovering websocket order-update semantics
  from Passivbot's own acknowledged order record when the exchange order id matches exactly.
  Every supplied native, unified, and client identity must agree, along with existing websocket
  side, raw side, raw status, position-side, and reduce-only metadata. This includes
  Hyperliquid-native `oid` and `cloid` identities, with `cloid` retained in acknowledged-order
  records. Recovered partial-fill updates force an authoritative refresh; ambiguous,
  contradictory, and foreign updates still fail closed.

- Backtests now treat a finite balance depleted by fills as liquidation before recomputing orders,
  so extreme optimizer candidates terminate normally instead of panicking an optimizer worker.
  Other invalid orchestrator inputs now propagate as backtest errors without unwinding Rust.

- Live fill confirmation now preserves the last successful exchange-refresh timestamp while
  loading or repairing local fill caches, widens fill-history fetches with bounded backoff when a
  position remains tied to a stale or mismatched fill, starting before the earliest available
  position/open timestamp even when that predates the configured PnL window. Affected trailing
  positions remain fail-closed until refreshed history reconstructs a post-fill state matching
  exchange state; price and quantity alone cannot prove a flat-to-position transition. Id-less
  fills use stable content-based identities rather than history-list indices. Position snapshots
  preserve distinct exchange opening times, while timestamp-free positions retry with
  progressively wider history windows outside the account-wide execution barrier, so only the
  affected trailing coin and position side remain nontradable between attempts.
  Widening starts only in background recovery after the required recent post-snapshot confirmation,
  tracks progress per coin and position side, and is capped by connector pagination capacity
  (two years on Bybit, otherwise one year) to avoid unbounded exchange pagination. Sparse Bybit
  trade history now traverses empty recent windows instead of stopping before older fills, while
  stale fill state remains part of the blocking authoritative refresh rather than being displaced
  by a background recovery.

- Bybit closed-PnL refreshes now cover requested history with explicit,
  contiguous sub-seven-day windows and cursor pagination inside each window.
  Sparse pages no longer create gaps in older realized-PnL history, and endpoint
  or pagination failures propagate instead of returning a partial result as a
  successful refresh.

- Unexpected PyMoo worker failures and process exits now abort optimization visibly instead of
  leaving the optimizer polling forever for a lost result.

- Live candle orchestration now reads bounded cache-only native 1h EMA carry-forward from the 1h
  index, requires a complete native window, isolates carried values from the active EMA cache, and
  applies the background refresher's surface-count staleness limit using the active live/replay
  clock. A minute-boundary open-tail projection is also retried before reusing a previous close
  EMA, avoiding transient candidate drops and unnecessary close-EMA fallback on WEEX and other
  exchanges without weakening active-symbol fail-closed behavior.

- Optimizer suites may set `optimize.objective_scenario` (or
  `--objective-scenario LABEL`) to score performance objectives on one named scenario while
  continuing to enforce limits against configured suite aggregates. Suite scenario labels must
  now be unique. Dataset preparation restricts exchange-specific preloads to the union of
  explicitly requested scenario coins when every assigned scenario names its coins. Resume
  validation rejects objective-scenario changes, including old results that predate the setting.

- `passivbot tool crash-finder` can discover ordered low-to-later-high pumps as well as
  high-to-later-low crashes via `--direction up|both`. Generated idiosyncratic stress scenarios
  may use `--scenario-force-normal adverse` to isolate long exposure during crashes and short
  exposure during pumps. CSV regeneration preserves all stored directions unless explicitly
  filtered with `--direction`.

- Canonical live-event payloads now make a bounded JSON-compatible copy at construction time,
  revalidate that copy at persistence boundaries, redact sensitive keys before retention, and
  record aggregate truncation metadata only when a limit applies. Event identity, routing, monitor
  envelope structure, and trading behavior are unchanged; legacy direct monitor history, order,
  and raw-fill storage remain outside this payload boundary.

- Event-bus degradation diagnostics now retain bounded exception types and canonical dropped-event
  labels only. Sink isolation, queue behavior, counters for registered events, timing, return
  values, event routing, and trading behavior are unchanged.

- Failed Rust-orchestrator return events now retain bounded exception types instead of persisted
  exception text. Existing timing and correlation metadata, event delivery, orchestration, and
  trading behavior are unchanged.

- Executor churn-admission and fresh-entry eligibility diagnostics now retain bounded exception
  types only. Existing admission/defer reasons, batch limits, fail-closed behavior, trace handling,
  event delivery isolation, scheduling, and trading behavior are unchanged.

- Ambiguous create diagnostics now retain bounded exception types only. Existing ambiguous
  bookkeeping, restart behavior, acknowledgement handling, event emission, and trading behavior
  are unchanged.

- Executor cancellation-priority/capacity and create/cancel acknowledgement diagnostics now
  retain bounded exception types only. Existing priority fallback, emitter isolation,
  acknowledgement/confirmation, and trading behavior are unchanged.

- Terminal and ambiguous execution-order events now retain bounded exception types instead of
  persisted exception text. Existing envelope correlation, result summaries, debug profiles,
  routing, executor behavior, exchange calls, and trading behavior are unchanged.

- Exchange-configuration refresh failure events now retain bounded exception types instead of
  exception text. Periodic and connector-local payloads continue to preserve their existing
  outcome and response metadata, best-effort delivery, and configuration control flow.

- Candle disk-load and persistence observer diagnostics now retain only code-owned stages, bounded
  exception types, and stable control-flow actions. Monitor persistence and cache-flush reporting
  remain independently best-effort; callback ordering, throttling, completed disk persistence/load
  behavior, event schemas, and trading behavior are unchanged.

- Startup monitor-publisher and live-event-pipeline installation diagnostics now retain bounded
  exception types and stable continuation actions without exception messages, unsafe class names,
  URLs, credentials, tokens, or tracebacks. Monitor enablement, pipeline installation, startup
  continuation, and trading behavior are unchanged.

- Order-sort market-price fetch failure diagnostics now retain bounded symbol context, a bounded
  exception type, and the stable `preserve_original_order` action. The existing empty-price
  fallback, original-order preservation, reconciliation, planning, and trading behavior are
  unchanged.

- Approved/ignored coin-list refresh failure diagnostics now retain only a bounded exception type
  and the stable `return_from_coin_list_refresh` action. Existing refresh return, list/universe and
  eligibility update semantics, scheduling, risk, HSL, and trading behavior are unchanged.

- Unrealized-PnL aggregation failure diagnostics now retain only a bounded exception type and the
  stable `return_zero` action. The existing immediate `0.0` fallback, price fetching, balance and
  equity handling, scheduling, risk, HSL, and trading behavior are unchanged.

- Shared live diagnostic-event fallback and diagnostic-step failures now log only their stable
  context and a bounded exception type. Their existing return values, isolation, routing, retry,
  scheduling, and trading behavior are unchanged.

- HSL history-replay candle-fetch and passive cache-observer diagnostics now retain bounded
  exception types only. Candle fallback and degraded replay outputs, retries, cache behavior, and
  trading state are unchanged.

- Reconciliation diagnostics for trace recording, order-churn evidence, and malformed open-order
  snapshots now retain only bounded exception types. This diagnostic-only redaction does not change
  order planning, churn availability, malformed-order guardrails, or exchange-action gating.

- Foreign-writer safety shutdown diagnostics now retain only bounded maintainer-cleanup failure
  types and a stable continuation action. Stop flags, cleanup invocation, and terminal
  foreign-writer stop behavior are unchanged.

- Redact observer-only balance and position refresh diagnostic fallbacks, including their shared
  market-snapshot structured and legacy projections, while preserving existing refresh
  continuation behavior.

- State-refresh position-change and progress-observer fallback diagnostics now retain only bounded
  exception types and stable actions. Balance handling, cancellation propagation, staged refresh
  cleanup, timing, fallback values, and event schemas are unchanged.

- Market-snapshot provider primary-fetch, missing-symbol retry, cache-sink, fallback, pre-create
  gate, event-emitter, and eligibility-trace diagnostics now retain only bounded exception types and
  stable actions. Snapshot fallback order, fail-closed order filtering, block attribution, cache-sink
  suppression, trace isolation, and exception cause chaining are unchanged.

- Hourly candle disk-audit, maintenance-cycle, and exchange-config event-emitter fallback
  diagnostics now retain only bounded exception types. Audit continuation, maintenance retry,
  market refresh, and exchange-config result behavior are unchanged.

- HSL replay cache and replay-lifecycle diagnostics now retain bounded exception types without
  exception messages, tracebacks, or unsafe exception class names. Cache write failures remain
  nonfatal, cache reuse still falls back to authoritative replay, and HSL readiness and protection
  behavior are unchanged.

- Fixed Bitget UTA open-order normalization recursively deriving position side from close-only
  effect and close-only effect from position side in effective one-way mode. UTA orders with an
  explicit `posSide` now derive close-only effect directly from the authoritative `side` plus
  `posSide` tuple.
- Fixed live order-churn evidence treating the execution loop's normal 30-second scheduled wait as
  a provenance gap, which could prevent the account-wide churn gate from activating for slowly
  moving EMA-based orders.
- Fixed WEEX V3 live reconciliation rejecting valid `COMBINED`-mode close orders when the response
  reported `reduceOnly=false`; WEEX close-only effect now follows its authoritative `side` plus
  `positionSide` action tuple. WEEX account equity is also normalized to realized wallet balance by
  excluding unrealized PnL, restoring live/backtest risk-input parity. Repeated unchanged churn
  deferrals and history-reset diagnostics remain durable in structured events while INFO output is
  summarized at most every five minutes.
- Configs using the retired `live.initial_entry_exec_max_market_dist_pct` now migrate automatically
  to the account-wide replacement-churn gate. Positive values preserve the market-distance
  threshold and hydrate the other new settings from canonical defaults; null and non-positive values
  preserve the old disabled intent through `order_replacement_churn_gate_activation_count = 0`.
  Explicit conflicting old and new settings still fail for manual resolution. This compatibility
  applies to V8 config shapes; legacy `pb_multi` input remains unsupported.
- Replaced the initial-entry-only market-distance posting gate with a strategy-agnostic,
  account-wide Rust-ideal churn-evidence gate. Moving distant entries and closes may be deferred
  after sustained create traffic, while market, risk-critical, and near-market orders remain
  allowance-exempt. On audited supported connectors, stale actual orders are removed in managed
  modes, malformed account-critical open-order snapshots block exchange writes, and any
  cancellation requests full authoritative confirmation while deferring ordinary creates in its
  affected symbol/position scope until Rust replans.
  One-way position-side and native close-only normalization is now deterministic across the
  supported connectors, including OKX long/short mode, KuCoin open orders, and Gate.io's native
  `is_reduce_only` field. Supported hedge-mode adapters no longer substitute client-order metadata
  for a missing exchange-native position side, and untrusted Hyperliquid WebSocket order rows
  trigger authoritative account-state refresh instead of reconnect churn. Churn distance is
  rechecked from a still-valid cached market snapshot after configuration before any create call. Malformed
  Rust ideal orders fail fatally before reconciliation or any exchange action; malformed
  actual-order identity and missing or malformed position sides retain their account-critical
  exchange-write barriers. Failed required margin-mode writes leave dependent creates pending
  instead of marking the symbol configured.
- Protective reducer arbitration now keeps the largest loss-admissible final absolute
  reduction among active panic, TWEL/WEL auto-reduce, and auto-unstuck intents for each position
  instead of using a fixed type priority or summing quantities. If the realized-loss gate blocks
  the largest non-panic intent, Passivbot tries the next-largest intent before giving up protective
  reduction. Equal-size ties keep panic first and otherwise prefer the closest-to-fill candidate,
  so a tiny auto-reduce can no longer suppress a materially larger unstuck close. Reducer sizing is
  finalized before its loss is checked, and a shared batch loss allowance is spent on finalized
  reducers largest-first rather than in symbol iteration order.
- Non-panic protective reducers may now coexist with compatible ordinary grid, trailing, or
  EMA-anchor closes for the same position. Passivbot still selects only one protective reducer,
  keeps panic close exclusive, reserves reducer quantity before trimming ordinary closes, and caps
  aggregate reduce-only quantity to the position in Rust planning and live reconciliation. The
  realized-loss gate evaluates the selected reducer first. This restores simultaneous unstuck plus
  trailing close behavior for `trailing_grid_v7` without a strategy-specific exemption.

- `trailing_grid_v7` with zero entry cooldown now preserves v7's simultaneous grid-entry ladder
  when a later trailing leg uses retracement. Positive entry cooldowns and canonical
  `trailing_martingale` retracement staging remain unchanged.

- Shutdown-stage failure diagnostics now retain bounded exception types alongside existing stage,
  task-count, timeout, and elapsed-time context without arbitrary exception messages, request URLs,
  response text, or credentials. Event-delivery and event-pipeline-close fallback logs use the
  same classification, as do per-maintainer cancellation and legacy cleanup failures.
  Maintainer cancellation, execution-loop waits, session closing, shutdown timing, and process
  control are unchanged.

- Candle remote-fetch callbacks, HLCV progress logs, archive fetch/day diagnostics, structured
  remote-call events, and fake-live candle traces now retain bounded exception types, URL hashes,
  parameter keys, stage, attempt, timing, and correlation without arbitrary exception messages,
  request URLs, or request-parameter values. Fetches, retry/backoff and rate-limit classification,
  archive availability, cache behavior, and trading behavior are unchanged.

- Local candle migration, cleanup, lock, index, disk/cache, health, inception-metadata, and
  deferred-index diagnostics now retain bounded exception types without arbitrary exception
  messages, repr values, or exception-value tracebacks. Cache contents, migration and cleanup
  behavior, lock handling, retries, fallbacks, and trading behavior are unchanged.

- Live candle completed-close fallback, startup/index/background warmup, forager refresh, active
  refresh, and refresh-cap diagnostics now retain bounded exception types without arbitrary
  exception messages or exception-value tracebacks. Warmup, cancellation, lock retry, refresh
  scheduling, fallback values, readiness, and trading behavior are unchanged.

- Live candle health-window, health-summary, trailing-fetch, freshness-readiness, and tail-gap
  diagnostics now retain bounded exception types without arbitrary exception messages. Health
  fallbacks, symbol/position-side availability, trailing deferral, readiness results, and trading
  behavior are unchanged.

- Fill-history refresh failure diagnostics now retain bounded exception types alongside existing
  source, coverage, retry, timing, count, and endpoint context without arbitrary exception
  messages or exception-value tracebacks. This includes exchange-specific fill fetchers, cache
  reads and doctor repair, staged remote-call events, startup/process handling, HSL flatten
  confirmation, and direct refresh callers. Validated numeric status/code and code-owned endpoint
  labels remain available. Publication and time-sync classification cannot replace the original
  refresh failure through hostile exception metadata, and wrapped timestamp failures remain
  recoverable through a bounded cause/context graph check. Code-owned recovery markers are scanned
  across complete exception text using bounded temporary chunks, preserving existing retry
  classification and caller-specific marker case rules without retaining that text. Legacy
  class-name recovery markers are inspected without projecting untrusted names. Exception
  propagation, fill accounting, refresh cadence, planning, risk, and trading behavior are unchanged.

- Best-effort live event emitter failure diagnostics, including HSL event emitters and the
  event-adjacent HSL coin-status human-log fallback, now retain bounded exception types instead of
  arbitrary exception messages that may contain request URLs, response text, or credentials.
  Event payloads, routing, sink isolation, retries, HSL behavior, and trading behavior are
  unchanged.

- Legacy monitor error events and WebSocket reconnect diagnostics now retain bounded exception
  classifications without arbitrary exception messages, request URLs, response text, or formatted
  exception-value tracebacks. Monitor error context is restricted to known code-owned
  classifications, and reconnect DEBUG output retains only bounded stack depth rather than frame
  labels or line values. Reconnect cadence, retry behavior, monitor persistence, and trading
  behavior are unchanged.

- The `ema.unavailable` and `ema.fallback_used` events and their dedicated legacy summaries now
  retain only code-owned reason classifications, bounded EMA/error types, symbols, spans, ages,
  and counts. Malformed typed values are normalized or omitted, adjacent EMA failure logs retain
  only exception type, and a bounded legacy warning remains when the structured event was not
  emitted. These paths no longer retain arbitrary exception or fallback-reason text; EMA
  calculation, fallback selection, candidate availability, and trading behavior are unchanged.

- Noncritical market-snapshot diagnostic skips now use the existing
  `market.snapshot_diagnostic_skipped` event as the sole normal warning when the structured console
  is available. The bounded event and legacy fallback retain only stable context and exception type;
  position/balance refresh behavior is unchanged, and arbitrary exception text is no longer stored
  or projected.

- Pre-create planning and market-snapshot skips now use the existing
  `execution.create_skipped` event as the sole normal warning when the structured console is
  available. The bounded event retains the stable reason, stage, count, symbols, and exception
  type without raw exception text; the legacy warning remains a fallback, and create filtering is
  unchanged.

- Large open-order snapshot deltas now emit one bounded `open_orders.snapshot_delta` INFO event per
  added or removed direction, with only the direction and order count. The event reaches structured,
  monitor, console, and text sinks with the `[order]` tag; reconciliation and order behavior are
  unchanged, and a bounded legacy INFO fallback remains when the structured console is unavailable.

- Incident bundle manifest and command-result summaries now retain the
  embedded live smoke report's text-log `scan_cost` metadata. The archive's
  full smoke report, log reads, matching, redaction, filtering, verdicts,
  exchange access, and live behavior are unchanged.

- `live-smoke-report` log scans now include bounded `scan_cost` metadata in
  full, summary, and brief output. The metadata reports elapsed time,
  successfully read files and selected tail lines, read methods, and known
  physical-versus-decoded bytes without changing log discovery, sequential
  reads, matching, redaction, window filtering, smoke verdicts, exchange
  access, or live behavior.

- Incident bundles now include bounded `scan_cost` metadata for their
  independent time-window event scan in the full report, manifest, and command
  result. The metadata uses the same elapsed-time, successful file/record,
  read-method, and physical-versus-decoded byte contract as the other live
  artifact reports; event matching, truncation, archive contents, verdicts,
  exchange access, and live behavior are unchanged.

- `live-smoke-report` now includes bounded monitor `scan_cost` metadata in
  full, summary, and brief output, matching the elapsed time, successfully
  read files and records, read methods, and physical-versus-decoded byte
  semantics exposed by the event query and performance report. This is
  diagnostic-only and does not change smoke verdicts, event selection,
  parsing, logs, process inspection, exchange access, or live behavior.

- `live-event-query` and `live-performance-report` now include bounded
  `scan_cost` metadata for elapsed artifact-scan time, successfully read files
  and records, read methods, and physical versus decoded byte totals. Explicit
  known flags prevent failed or unmeasurable reads from appearing complete;
  query selection, results, monitor data, exchange access, and live behavior
  are unchanged.

- EMA Anchor live monitor snapshots now mark trailing diagnostics as not
  applicable instead of requesting unrelated trailing-martingale parameters
  and repeatedly failing snapshot publication. The trailing diagnostics tool
  rejects snapshots that explicitly mark those diagnostics unsupported unless
  the operator selects explicit wizard mode.

- Gate.io live startup now selects CCXT 4.5.66's `gate` REST and WebSocket
  clients at session construction while retaining canonical `gateio` identity
  for user-facing configuration, market settings, caches, and logs.

- Window-bounded live smoke collection now accepts a monitor with only
  `current.ndjson` when the bounded monitor manifest proves that segment covers
  the requested window start; missing or invalid coverage evidence still fails
  closed.

- Generic staged balance refreshes now retain the actual exchange response for
  account data-packet provenance while carrying bounded balance composition as
  a separate diagnostic, including Binance's sequenced account cohort and
  legacy raw/normalized balance pairs. Packet hashes therefore reflect raw
  response changes without exposing raw payloads.

- HSL cooldown re-panic confirmation now remains protective after the original
  cooldown deadline until the exact scope-flattening fill is available. The
  confirmation path refreshes the fill cache and reconstructs durable fills
  from unambiguous order side and position side when no transient action field
  is present, including flattening fills stamped in the same exchange
  millisecond as the non-flat intervention snapshot.

- Hardened WEEX live reconciliation by requiring explicit combined/separated
  position mode and long/short open-order sides, and by adaptively splitting
  full fill-history windows so endpoint ordering cannot silently omit fills.
  Empty private order-channel heartbeat messages no longer trigger CCXT Pro's
  symbol resolver with an empty symbol set.

- Added live WEEX USDT perpetual-futures support through CCXT, including
  authenticated account state, simultaneous long/short order placement and
  cancellation, per-symbol combined-position/margin/leverage setup, live
  bid/ask pricing, positions, open orders, and fill/PnL ingestion. Because the
  V3 book ticker has no last-trade field, live last-price consumers use its
  top-of-book midpoint with the explicit `weex_book_ticker_mid` source label.
  WEEX historical 1m backtest-data downloading is not included.

- WEEX live 1m and 1h candle warmups now page through bounded historical
  windows before using the recent tail, so long EMA windows, trailing extrema,
  and HSL restart reconstruction are not silently truncated at 999 finalized
  candles. Indicator/trailing/HSL consumers fail closed on incomplete windows;
  WEEX bulk historical backtest downloading remains intentionally unsupported.

- Updated the live CCXT dependency from 4.5.48 to 4.5.66. WEEX uses a narrowly
  scoped compatibility handler for its documented successful configuration
  response, which upstream CCXT 4.5.66 otherwise raises as an exchange error.
  The Requests and aiohttp pins are aligned with CCXT 4.5.66's declared
  dependencies.

- Planning snapshot diagnostics now include a bounded completed-1m-candle
  freshness summary when that surface is required. The summary is derived only
  from the frozen planning signature and reports expected/real close ages plus
  bounded tail-gap fallback counts; `live-performance-report` validates and
  aggregates the same proof. Public row-count fields avoid secret-key redaction
  so the persisted evidence remains machine-readable. It does not reread
  candles or change planning, exchange access, orders, strategy, or risk
  behavior.

- `passivbot tool hsl-replay-benchmark` now reports exclusive timing profiles
  for fixture construction, replay internals, final-state projection, candidate
  and dense-reference runs, equivalence comparison, and residual orchestration.
  Compact-history benchmarks retain the dense-reference timing evidence they
  use for equivalence, while timeline-reference runs avoid double-counting the
  same execution. This is offline diagnostic output only; HSL state, replay
  behavior, exchange access, orders, and risk are unchanged.

- Trailing fill-confirmation watermarks now advance only when a fill fetch
  actually completes. Exhausted historical fill-gap retries still perform a
  recent-fill refresh, keeping trailing confirmation live while historical PnL
  coverage remains independently fail-closed.

- Trailing-position fill confirmation now treats exchange position-update
  timestamps as advisory and proves readiness with a successful post-position
  fill refresh, a new fill identity for runtime changes, and matching fill
  after-state. This prevents Bybit's later `updatedTime` from leaving valid
  trailing positions permanently nontradable. Repeated unavailable warnings are
  bounded, and monitor market state now exposes the actual planner tradability
  plus fill-confirmation predicates and watermarks.

- `passivbot tool runtime-attribution` now reconciles the producer's exact
  12-character lowercase-hex startup-log run-id prefix with one complete
  manifest or startup-event identity when exchange, user, prefix, and start time
  agree within two seconds. Ambiguous, incomplete, malformed, or out-of-bound
  observations remain separate. Monitor ingestion reads the canonical
  `_live_event` envelope while retaining legacy input compatibility; the
  read-only tool still does not contact exchanges or control bots.

- Shutdown evidence in live smoke reports now distinguishes complete and
  incomplete latest shutdown lifecycles per bot. Restart smoke validation uses
  distinct complete bots instead of aggregate event counts, so duplicate
  stopping or stopped events from one bot cannot satisfy a multi-bot restart
  gate; general smoke verdicts and live runtime behavior remain unchanged.

- Live smoke reports now include a bounded diagnostics-only event-pipeline
  integrity verdict from each bot's latest health snapshot. Cumulative drops,
  sink errors, and workers unexpectedly absent outside orderly pipeline shutdown
  are explicit attention evidence; existing smoke, process, trading, and
  top-level attention verdicts remain unchanged.

- Fake-live scenario-time callbacks now retain their original offline fake
  client through graceful shutdown. The final monitor snapshot can therefore
  complete after the bot releases its public-session reference, without a
  spurious `NoneType.now_ms` error or any change to live timekeeping, exchange
  sessions, trading behavior, or event payloads.

- Offline fake-live runs now retain the already-emitted redacted structured
  event envelopes as a run artifact. The coin-mode HSL RED regression uses that
  evidence to prove a panic fill is followed by an available planning snapshot
  without a post-panic `planning.unavailable` handoff, while leaving live event
  production, HSL behavior, exchange calls, orders, and risk unchanged.

- Hyperliquid `balance.changed` composition diagnostics now parse only proven
  unified-account `info.balances` coin and signed total fields from the
  already-fetched balance response. Non-unified payloads remain explicitly
  unavailable; malformed unified shapes remain diagnostic failures. The bounded
  rows add no exchange calls, valuation inference, scalar-balance changes,
  planning, order, or risk behavior, and raw connector payloads remain excluded.

- Binance `balance.changed` composition diagnostics now normalize only CCXT's
  documented unified `total`, `free`, `used`, and explicit `debt` maps from the
  already-fetched balance response. The bounded rows add no exchange calls,
  valuation inference, scalar-balance changes, planning, order, or risk
  behavior; raw connector payloads remain excluded.

- Calculate the OKX wallet balance in USD by converting each currency's cross and
  isolated unrealized PnL using its equity values from the same account snapshot.
  Incomplete snapshots make the trading balance unavailable.

- `balance.changed` now carries a bounded optional asset-composition diagnostic
  from the same authoritative balance response. The first connector parser is
  OKX: it reports only documented account-detail amount, USD value, unrealized
  PnL, explicit liability, collateral state, and field provenance. Equal-total
  collateral substitutions are durable through a separate composition
  signature, while console admission remains snapped-balance based and shows at
  most two sanitized assets. Generic paths report a stable unavailable
  diagnostic until their own parsers are added; balance calculation, API calls,
  refresh cadence, planning, orders, and risk are unchanged.

- Live forager background refresh now schedules the native 1h candle windows required by inactive
  candidates in addition to their 1m inputs. Candidate refresh budgeting operates per
  symbol/timeframe surface, bounds and rotates cache-health scans, honors configured warmup and
  stale-tail limits, interleaves 1m and 1h health checks while prioritizing cold 1m fetches, backs
  off unavailable native-1h leading-prefix retries only after successful fetches, keeps known-stale
  unfetched surfaces pending, and derives staleness from the actually refreshable universe. Forced
  native higher-timeframe reads bypass partial range-cache hits, preserve complete disk coverage
  when a retry returns only a partial range, keep incomplete ranges out of reusable EMA state, and
  invalidate the refreshed timeframe's EMA cache and overlapping range-cache entries. Backoff is
  scoped to the requested window and
  begins only after a nonempty fetch still proves its leading gap. Health-only scans do not consume
  fetch tokens, and native 1h work is scheduled only for nonzero strategy weights. Zero-budget
  cycles perform no fetches or per-symbol warmup computation even with open slots. This prevents
  cache-only planning from freezing the selection universe around incumbents whose 1h log-range
  cache alone remained fresh.

- Live startups now persist an immutable, non-secret runtime manifest and expose
  the same Python commit, config hash, embedded Rust source fingerprint, loaded
  Rust artifact hash, version, and run id through bounded startup events and
  monitor state. Newly discovered fill events retain which runtime first
  ingested them without falsely claiming that runtime created the order;
  refreshes preserve existing attribution and leave legacy fills unattributed.

- Added `passivbot tool runtime-attribution`, a bounded, read-only local report
  that correlates fill caches and monitor fill history with immutable runtime
  manifests, structured startup events, and legacy startup logs. It keeps
  recorded first-ingestion identity separate from non-proving producer-window
  candidates, leaves legacy fills unattributed, supports trailing-only and
  account/symbol/time filters, and can fail when selected fills lack recorded
  provenance without contacting exchanges or controlling bots.

- Full live smoke reports now retain a separately bounded sample of hard
  structured problem events, with authoritative total, retained, and truncated
  counts. Later warning-level attention can no longer hide every classification
  behind a nonzero hard-problem count. Concise summary, brief, and incident
  bundle smoke metadata now retain the same bounded hard-only evidence; the
  existing mixed latest-event sample and all runtime behavior remain unchanged.

- HSL replay now recognizes every ordered, fill-derived scope flatten as an
  episode boundary, including multiple close-and-reentry transitions within
  one replay minute and compact coin replay without historical unrealized PnL.
  RED cooldowns anchor to an episode-bounded flattening fill regardless of
  close order type; when an initial or cooldown-repanic flatten fill is
  temporarily unavailable, live supervision performs a rate-limited,
  episode-bounded fill refresh and otherwise defers instead of using stale
  pre-episode evidence, intervention entries, partial closes, or an invented
  current-time timestamp. Intra-minute replay also reconstructs the account
  balance at each ordered episode boundary so later fills cannot change an
  earlier episode's drawdown or no-restart outcome.

- `sink.degraded` events no longer retain raw sink exception text. They preserve
  the stable sink-failure reason, sink name, exception type, health counters,
  and pipeline timings while keeping request URLs, credentials, response data,
  and other exception-message content out of degraded-event and monitor sinks.

- `cycle.degraded` structured events no longer retain raw exception text or
  request URLs from generic execution-loop failures or fill-history coverage
  deferrals. A strict payload allow-list also drops nested spelling variants and
  unknown caller fields. Stable reason codes, bounded exception types, cycle
  correlation, safe operational details, and phase timings remain available;
  retry, recovery, restart, and trading behavior are unchanged.

- Added `passivbot tool live-restart-smoke-run`, an explicit local orchestrator
  that requires exact repository, Rust-source, supervisor-command, and target
  contracts before invoking the existing exact-pane graceful restart executor.
  After a successful restart it waits one caller-bounded observation interval
  and runs the existing bounded in-memory smoke collector over the exact
  restart-through-observation window. It emits aggregate restart counts and
  sanitized smoke evidence only, never pulls or builds code, SSHes, applies
  force escalation or broad process-pattern signals, or writes report files;
  post-action smoke failures leave the relaunched bots running and fail red for
  operator follow-up.

- Added `passivbot tool live-repository-prepare`, an explicit local executor
  that fetches only the pinned public canonical `origin/master`, requires exact
  caller-confirmed
  current and target commits, a tracked-clean `master` checkout with no Git
  operation in progress, and a hook-disabled true fast-forward before moving
  the worktree.
  It then verifies or rebuilds the Rust extension in a fresh bounded child
  process and requires an exact caller-confirmed source fingerprint before the
  checkout is restart-ready. It preserves untracked files and never SSHes,
  contacts exchanges, signals or starts live bots, force-checks out, or rolls
  back a target whose Rust preparation failed.

- Added `passivbot tool live-restart-smoke-evidence`, a pure fail-closed
  evaluator for already-generated full restart target and smoke JSON reports.
  It binds stable exact-target evidence and bounded post-restart monitor/log,
  shutdown, startup, and repository evidence to the expected head, supervisor
  fingerprint, and target count without executing report producers or
  controlling processes. Event and log windows retain and compare exact bounded
  epoch-millisecond values, and dropped hard-looking log evidence fails closed.

- Added `passivbot tool live-restart-smoke-collect` to collect the existing exact
  local target and bounded smoke reports in memory and immediately evaluate the
  sanitized restart evidence contract. It performs only local filesystem and
  bounded `tmux`/`ps`/`git` inventory reads; it does not write intermediate
  reports, pull or build code, contact exchanges, or control processes. Exact
  historical event windows select only managed rotation segments whose encoded
  intervals overlap the requested bounds, require retained predecessor coverage,
  and fail closed before content scanning when names, per-bot counts, global
  counts, or selected bytes exceed the bounded policy. Sanitized output reports
  aggregate selection completeness, counts, scan bytes, and code-owned issues.

- Live trailing restart reconciliation now preserves authoritative position-update
  timestamps from CCXT and raw exchange payloads and no longer
  treats position creation time as proof that fill history is current. Exchanges
  without an update timestamp remain fail-closed until a successful fill refresh
  after the position snapshot reports an after-state matching the live position.
  Unchanged position snapshots no longer associate a prefetched fill with the old
  position state, preventing a later real position change from waiting for an
  additional fill.

- Added `passivbot tool live-restart-executor`, an explicit local executor for
  exact tmux targets that already pass the bounded stable target report. It
  requires the expected Git commit, a tracked-clean checkout, an
  operator-confirmed Rust build-input fingerprint, a Rust extension stamped
  with that same fingerprint, a final rehash that detects ignored build-input
  drift during verification, the expected full supervisor-command fingerprint,
  and `--execute`,
  sends one Ctrl-C round only to verified panes, waits a bounded time for exact
  process exits, rechecks repository/runtime artifacts plus the private
  supervisor snapshot and pane/process identity before typing launch commands,
  and verifies stable replacements. It never pulls or builds code or applies
  an automatic force signal; partial or changed state fails closed for manual
  recovery.

- Exact live restart target sampling now binds pane/PID stability to an opaque
  fingerprint of the complete parsed supervisor command contract before
  report redaction or truncation, failing closed when that contract changes or
  is unavailable without exposing command content.

- Live trailing extrema now latch an affected position side unavailable as soon
  as an authoritative position change is observed, including the first
  position snapshot after restart, and remain unavailable until a newer fill
  identity at or after the authoritative position timestamp plus complete
  finalized 1m coverage is present. Fill refreshes that arrive before the
  matching position snapshot confirm against the prior snapshot's fill epoch.
  Side-scoped trailing failures and panic plans no longer suppress valid
  reconciliation on the unaffected hedge side.

- Live trailing extrema now reset independently per symbol and position side
  after every confirmed fill. Ordinary trailing closes are withheld and stale
  trailing orders retired until post-fill candles establish fresh extrema,
  while panic/HSL exits remain available. Trailing-martingale monitor
  diagnostics now use the Rust close formula and report its exact wallet
  exposure and volatility inputs.

- Exact live restart targets now classify whether the bot is a child of its
  tmux pane parent and therefore has a bounded candidate relaunch path after a
  required post-stop pane recheck. The report exposes only method/proof
  metadata, never the configured command, and restart plans require every
  resolved target to be relaunch-ready.

- `passivbot tool live-restart-smoke-plan` can now bind an explicitly
  confirmed tmux session into its pre-restart readiness phase with
  `--target-session-name`. The generated local-only target preflight requires
  2-5 stable identity samples, remains non-executing, and makes the missing
  target gate visible when no session is configured.

- Added bounded `--samples` and `--interval-s` stability checks to
  `passivbot tool live-restart-target-report`. Multi-sample reports fail if any
  local preflight is hard-red or if a window's canonical pane ID, pane PID,
  matched bot PID, or ownership proof changes during the sample window. Restart
  execution and process control remain unavailable.

- Added `passivbot tool live-restart-target-report`, a bounded local-only
  preflight that joins supervisor-config window names with canonical tmux pane
  IDs and proves ownership by matching each bot process PID or parent PID to
  its pane PID. It fails on missing, duplicate, unconfigured, or mismatched
  panes and never signals, starts, or controls a process, contacts a network
  or exchange, loads credentials, or writes files.

- Added `passivbot tool live-process-report`, a bounded local-only process
  sampler that does not read monitor events or text logs, access credential
  stores, contact networks or exchanges, control processes, or write files.
  It can compare the local process table with an optional supervisor config
  and sample process-state persistence/recovery using the existing smoke-report
  process contract. Use `--brief` for aggregate-only process, config, resource,
  state, and sampling counters without command, account, path, PID, or
  per-process rows.

- Live smoke reports can now opt into bounded repeated process-table sampling
  to distinguish observed, persistent, and recovered uninterruptible-sleep
  states while reporting stable PIDs, command/PID churn, and aggregate state
  observations. The default remains one process snapshot, the final sample
  retains the existing liveness/config verdict contract, and the sampler never
  signals or restarts a process.

- Added `passivbot tool trailing-inspect`, an offline one-shot explanation of effective
  `trailing_martingale` entry and close thresholds, retracements, and analytical prices from a
  config or explicit parameter overrides.

- V7 trailing-grid migration now disables the v8 TWEL entry gate when a non-positive v7 TWEL
  threshold disables its enforcer, collapses compatible v7 live/backtest warmup caps into the
  shared v8 field, and validates the complete canonical result before writing. The CLI now writes
  a durable JSON report by default while showing a concise action summary, and the new
  `compare-backtests` tool reports dataset, metric, equity-path, and fill-event differences between
  completed v7 and v8 artifacts without assigning a safety verdict.

- Live smoke reports now expose bounded cycle terminal-outcome health from
  existing `cycle.completed` and `cycle.degraded` events. The projection shows
  latest successful/degraded outcomes, successful completion after the latest
  observed degradation, elapsed time, order-change presence, and allowlisted
  phase maxima without copying arbitrary payload details or exception text.
  Existing hard-failure verdicts, cycle execution, exchange access, and trading
  behavior are unchanged.

- Live smoke reports now expose bounded latest-per-bot planning-snapshot health
  from existing `snapshot.built` events: required-surface and age coverage,
  market-snapshot freshness and missing counts, availability status counts,
  packet counts, and correlation IDs. Symbol lists, packet rows, raw references,
  hashes, values, and embedded availability records remain query-only; smoke
  verdicts, snapshot construction, exchange access, and trading behavior are
  unchanged.

- Live smoke reports now expose bounded latest-per-bot-and-kind health from
  existing `data_packet.updated` events: packet kinds, quality, freshness,
  source, revision, safe coverage counts, and warning/error counts. Raw packet
  references, hashes, timestamps, values, and warning/error text remain
  query-only; smoke verdicts, exchange access, and trading behavior are
  unchanged.

- Binance backtest OHLCV downloads now fill the current v2 store from checksum-verified Binance
  Vision monthly archives first, parallel daily archives second, and CCXT last. Monthly archives
  are limited to sufficiently incomplete published months, recent days stay on CCXT, existing
  valid rows are never overwritten, and CCXT repairs archive failures or real gaps within archive
  data. The legacy downloader path is not re-enabled.

- Live smoke reports now include bounded latest-per-bot planning-output health
  from existing `rust_orchestrator.returned` and `action.planned` events. The
  projection correlates cycle and remote-call IDs, Rust timing and order
  counts, planned order classifications, redacted symbol samples, truncation,
  and count mismatches without copying raw orders, quantities, prices, or
  hashes. Smoke verdicts, planning, exchange access, and trading behavior are
  unchanged.

- Staged-readiness smoke reports now include bounded latest-per-bot
  `entry.initial_eligibility` aggregates: evaluated and record totals, outcome
  and reason counts, truncation coverage, and correlation IDs. Raw per-symbol
  records remain query-only, and smoke verdicts, entry eligibility, exchange
  access, and trading behavior are unchanged.

- Staged-readiness smoke reports now include bounded latest-per-bot
  `planning.symbol_state` evidence across full, summary, brief, and selected
  output. The projection reports availability counts, unavailable reasons,
  order classes, surfaces, and redacted symbol samples without changing smoke
  verdicts, console output, planning, exchange access, or trading behavior.

- Time-bounded live smoke reports now scope monitor event-type inventory and
  sampled cycle IDs to the requested event window. Full-file validation and
  scanned-record counters remain unchanged.

- Live smoke reports now expose bounded existing
  `forager.eligibility_changed` evidence across full, summary, brief, and
  section-selective output, including approved/ignored add/remove counts,
  source kind, position side, and redacted symbol samples. The projection does
  not change smoke verdicts, console output, eligibility, or trading behavior.

- Staged-readiness smoke summaries now include bounded existing
  `planning.defer_summary` evidence such as defer counts, windows, required
  surfaces, retry mode, and redacted symbol samples. Registered optional
  section selectors also remain valid when their event family is naturally
  absent from the selected window.

- Live smoke reports now expose bounded existing
  `forager.feature_unavailable` evidence across full, summary, brief, and
  section-selective output. The projection does not change smoke verdicts,
  console output, forager selection, readiness, or trading behavior.

- Live configs may now define optional diagnostic `startup_phase_budgets` for
  canonical startup timing phases. Existing `bot.startup_timing` events carry
  configured elapsed and phase budgets, and live smoke reports prefer those
  explicit values over historical p95 projections. Live performance reports
  now retain bounded latest-lifecycle configured-budget assessments and
  aggregate their status. The budgets are reporting metadata only and do not
  gate startup, readiness, exchange access, or trading.

- `log-secret-inventory --summary` now emits bounded aggregate scan evidence
  without the per-file paths, ages, or hashes retained by the full report.

- The read-only log secret inventory now detects credential-like query
  parameters in scheme-less request paths and query fragments as well as full
  URLs, without returning matched values.

- Brief live smoke reports now summarize startup elapsed/phase budget status
  coverage, distinguishing unavailable and no-baseline assessments from
  within-budget phases without changing startup behavior or thresholds.

- A new read-only `log-secret-inventory` tool scans bounded current and rotated
  text-log input for secret-like artifact classes without returning matched
  values or source lines. Reports contain only aggregate class counts, bounded
  root-relative file identity, age, size, scan status, and stable hashes. The
  tool never rewrites, deletes, quarantines, copies, or uploads log artifacts.

- Successful maintainer cancellation summaries and hourly scheduler-jitter
  detail now remain available at DEBUG instead of adding routine INFO lines.
  Maintainer cancellation failures remain ERROR. Task cancellation, scheduler
  timing, exchange calls, and trading behavior are unchanged.

- Startup lifecycle output now has one normal human-ready signal: structured
  startup timing. `bot.started` keeps its structured console/text projection
  with a legacy fallback only when that projection is unavailable, while
  durable `bot.ready` stays out of console/text. Decorative READY banners,
  duplicate execution-loop startup lines, and routine warmup/maintainer detail
  no longer add INFO noise. Background candle-warmup success detail is DEBUG
  under `[candle]`; failure remains immediate ERROR. Startup timing, task
  scheduling, monitor persistence, and trading behavior are unchanged.

- The startup HSL safety warning now uses compact mode/budget/threshold wording
  so its complete deposit, withdrawal, balance-override, configuration-change,
  and history-reinterpretation warning fits the normal console record budget.
  Warning admission, HSL configuration, risk behavior, and trading behavior are
  unchanged.

- Approved/ignored coin membership changes now use one bounded structured
  console/text projection with per-side counts and symbol samples instead of
  unbounded legacy symbol lists. Existing structured event data, membership
  calculation, list mutation, and trading behavior are unchanged.

- Exchange clock-offset recovery warnings and durable time-sync diagnostics no
  longer retain raw exception text. They keep the stable exception class,
  source, recovery status, and bounded client outcome details within the normal
  rendered console record budget.

- Candle-fetch retry and exhaustion warnings now fit the normal rendered
  console record budget while retaining exchange, symbol/timeframe, attempt,
  elapsed time, exception class, and action. Structured diagnostics, redaction,
  retry behavior, candle readiness, and trading behavior are unchanged.

- Required-EMA-unavailable warnings now use a bounded structured console/text
  projection with counts, classified cause, nontradable-until-fresh action,
  and compact symbol/error/EMA identity. The complete structured payload,
  existing fifteen-minute human cadence, EMA readiness decisions, and trading
  behavior are unchanged.

- Periodic health summaries now use compact operator labels and separators so
  uptime, loop, position, balance, order/fill/error, resource, and slow-phase
  context fit the normal console record budget. Complete structured payloads,
  cadence, health calculations, and trading behavior are unchanged.

- Forager selection transitions now use a bounded operator summary with slot,
  selected/incumbent, hysteresis, reason, ranking, and replacement context.
  Complete structured and DEBUG diagnostics, transition cadence, Rust-owned
  selection behavior, and trading behavior are unchanged.

- Candle-health transition summaries now retain their aggregate counts and
  bounded missing-candle examples within the normal console record budget.
  Complete debug diagnostics, candle-health calculations, fetch behavior,
  readiness checks, and trading behavior are unchanged.

- Initial-entry distance-gate blocked events now retain every existing
  per-symbol structured/monitor record while limiting console/text and legacy
  fallback output to one bot-level representative per five minutes, with
  bounded active/suppressed counts. Cleared transitions remain immediate; entry
  eligibility, distance calculation, gate decisions, order creation, and
  trading behavior are unchanged.

- Close-EMA carry-forward warnings now use a bounded structured console/text
  projection with counts, symbol/span examples, age, fallback streak, and a
  classified reason. The existing fifteen-minute warning cadence, complete
  event payload, legacy fallback, EMA calculations, and trading behavior are
  unchanged.

- Slow staged account-refresh timings and periodic timing summaries now use a
  compact structured console/text projection. The existing ten-second detail
  threshold, complete event payloads, legacy fallback, refresh calls, and
  trading behavior are unchanged.

- HSL startup settings now use a compact INFO projection that retains the
  configured thresholds, spans, mode, tier ratios, actions, and restart policy
  within the normal console line budget. HSL validation, state reconstruction,
  risk decisions, and trading behavior are unchanged.

- Candle fetch-lock hold warnings now retain the affected exchange, symbol,
  timeframe, and compact local-holder identity/timing without repeating the
  deterministic lock path, duplicated owner scope, configured timeout, or
  implied action. Watchdog timing, lock behavior, and warning cadence are
  unchanged.

- CLI overrides of `live.approved_coins` now use a bounded startup log summary
  with per-side counts and three-symbol samples instead of printing the full
  old and new collections. Config application and non-target config-change
  logging are unchanged.

- Visible `trailing.status` console/text records now use a compact operator
  projection that fits the normal line budget while retaining status, position
  identity, mode, trigger gates, material threshold/retracement values, current
  price, and correlation. Structured and monitor payloads, visibility
  admission, cadence, trailing calculations, and trading behavior are
  unchanged.

- Five-minute `trailing.status` and `unstuck.status` snapshots now remain
  complete in structured and monitor sinks while normal console/text output is
  limited to first observations, qualitative or material numeric transitions,
  and hourly reminders. Unstuck allowance movement uses five-percent relative
  hysteresis; trailing ratio and price movement use explicit 0.05 percentage-
  point and 0.5-percent boundaries. Trading, risk, planning, and event cadence
  are unchanged.

- Material live memory snapshots now emit a bounded `resource.memory_snapshot`
  event and one compact operator line instead of a 457-525 character cache and
  task diagnostic. The complete bounded samples remain available in structured
  and monitor sinks, detailed diagnostics remain at DEBUG, and collection,
  cadence, admission, and trading behavior are unchanged.

- Execution-loop failures now use a bounded incident signature in normal
  console, monitor, and structured burst output instead of retaining raw
  exception text, request URLs, and unconditional tracebacks. Stack frames
  remain available at DEBUG without the exception value, and the error-budget
  summary is compact and tagged; retry, restart, and trading behavior are
  unchanged.

- Intermediate HSL coin-history replay progress now appears on the normal live
  console at most once every 30 seconds. The first progress update, completion,
  complete structured progress events, replay behavior, and safety readiness
  are unchanged.

- OKX per-symbol margin-mode/leverage configuration now emits bounded structured
  outcome events. Explicit already-configured responses stay available at DEBUG
  instead of appearing as routine INFO, while confirmed responses and failures
  retain their existing operator visibility and exchange behavior.

- Successful fill-refresh and fetcher-request timing detail now stays at DEBUG
  instead of appearing in the normal live console. Fetcher request errors,
  actual fills, degraded warnings, structured refresh summaries, refresh
  behavior, and failure propagation are unchanged.

- Completed staged account-refresh timing lines now stay at DEBUG unless the
  cohort takes at least ten seconds. Interesting sub-ten-second samples remain
  available as structured INFO events, and periodic timing summaries,
  readiness, exchange calls, and trading behavior are unchanged.

- Candle-fetch retry and exhaustion warnings now use bounded operator
  signatures instead of retaining raw request parameters and exception text.
  Their first occurrence is emitted even during the process's initial
  five-minute throttle window.
  Structured remote-call events omit raw exception text and replace explicit
  request URLs with a redacted marker plus stable hash; retries, callback
  invocation, and candle behavior are unchanged.

- Routine open-tail EMA projection-context aggregates now remain available at
  DEBUG instead of printing thousand-character diagnostics in the normal live
  console. Compact active-tail transitions and warnings, EMA projection,
  readiness, and trading behavior are unchanged.

- Rust-orchestrated forager selection changes now have one normal console/text
  owner: the producer's materiality-aware INFO summary. Their complete
  `forager.selection` events remain available in structured and monitor sinks
  without printing a second independently throttled summary. Python-filter
  selection events retain their existing console/text projection.

- Successful background forager candle-refresh completions now remain available
  at DEBUG instead of repeating in the normal live console. Refresh scheduling,
  wall-time-cap notices, failures, and candle behavior are unchanged.

- Successful candle-index maintenance now stays available at DEBUG under the
  `[candle]` tag instead of appearing as repeated `[boot]` INFO output after
  readiness. Index rebuild behavior and failure visibility are unchanged.

- Routine successful candle-warmup details now remain available at DEBUG
  instead of filling the normal live console. Startup readiness milestones,
  degraded/failure visibility, structured cache decisions, and warmup behavior
  are unchanged.

- Backtests now write `drawdown.png` alongside the existing summary plots,
  showing drawdown from the running peak of collateral-agnostic strategy equity.

- Raw-only wallet-balance jitter no longer appears on the normal live console
  when the hysteresis-snapped balance is unchanged. The complete
  `balance.changed` event remains available in structured, monitor, and durable
  text sinks; snapped changes and events without valid materiality metadata
  remain console-visible.

- Realized-loss gate blocks now use their structured warning as the sole normal
  console/text line when a live-event console sink is available. The legacy
  warning remains the fallback; gate decisions, diagnostics, and throttling are
  unchanged.

## v8.0.0 - 2026-07-14

- Restored the documented offline HSL restart smoke by pinning its fixture to
  the intended per-side HSL contract and updating its post-flatten drawdown
  assertion to the current panic-fill-anchored finalization semantics. Coin-mode
  fake-live RED handling now exercises the production protective supervisor
  instead of falling through normal planning while confirmations are pending.

- Detailed min-effective-cost entry blocks now use their structured events as
  the sole normal console/text lines when a live-event console sink is
  available. Legacy detail lines remain the fallback, while the distinct
  throttled aggregate summary and all gate behavior are unchanged.

- Initial-entry distance-gate blocked and cleared transitions now use their
  structured events as the sole normal console/text lines when a live-event
  console sink is available. The throttled legacy summaries remain the
  fallback; gate state, eligibility, and order filtering are unchanged.

- Ambiguous-cancel terminal states now use the structured execution warning as
  the sole normal console/text line when a live-event console sink is
  available, with an explicit full-account-confirmation cue in its compact
  projection. The legacy summary remains the fallback; cancellation and
  authoritative-confirmation behavior are unchanged.

- Execution-loop error bursts now use the structured `health.summary` console
  projection as the sole normal console/text line when a live-event console sink
  is available. The legacy warning remains the fallback when that projection or
  its emitter is unavailable; error thresholds, redaction, restart/backoff, and
  trading behavior are unchanged.

- Periodic health console/text output now projects the structured
  `health.summary` event as one compact line when the live event console is
  available, while retaining the same legacy fallback when it is disabled or
  absent. Health payloads now include quote, error-budget, bounded slow-phase,
  and correct RSS fields without changing trading behavior.

- Live fill console/text output now projects structured `fill.ingested` events,
  avoiding duplicate legacy lines when the structured console is available.
  Large fill batches emit one `fills.ingested_summary` console/text event while
  retaining every per-fill structured and monitor event; fill accounting,
  history, and PnL semantics are unchanged.

- Monitor retention now builds the same complete recursive inventory with one
  healthy-path `os.scandir` traversal and one explicit `DirEntry.stat` per
  visited entry, avoiding the duplicate directory scans performed by the prior
  `Path.rglob` path. A failed directory scan gets one bounded immediate retry;
  persistent errors still isolate that subtree. Cadence, symlink handling,
  protected paths, accounting, and deletion policy are unchanged.

- Periodic structured health summaries now split monitor retention work into
  fixed inventory, age-unlink, and byte-cap-unlink timings plus bounded work
  counts. Live smoke and performance reports project the same fields without
  changing retention cadence, policy, failure handling, report verdicts, or
  trading behavior.

- Balance-change console and text lines now show exact raw and snapped
  before/after transitions with signed deltas, equity, and source in one compact
  human-readable line. The complete structured event remains unchanged.

- Monitor retention pruning now inventories retained files once per due run and
  reuses the same size/mtime snapshot for age and byte-cap deletion. Retention
  cadence, protected files, recursive byte accounting, direct-only deletion,
  and oldest-first policy are unchanged.

- Position-change console and text lines now use a compact aligned transition
  with old/new size and price plus WE, base-WEL, effective-WEL, TWEL, and uPnL.
  The complete structured event remains unchanged for queries and incident
  reconstruction.

- Periodic structured health summaries now separate event-path manifest
  checkpoint and retention run counts and service totals/maxima within the
  existing inclusive monitor maintenance timing. Live smoke and performance
  reports project the fixed fields without changing persistence cadence,
  retention policy, event delivery, verdicts, or trading behavior.

- Monitor event and history appends now coalesce the best-effort manifest
  checkpoint to the existing snapshot cadence while forcing it at lifecycle
  and rotation boundaries. Startup also recovers the event sequence from a
  fixed-memory scan of checksummed current-segment recovery trailers when an
  unclean exit leaves the manifest stale, preventing sequence reuse or payload
  marker confusion without changing NDJSON append durability or trading
  behavior.

- Periodic structured health summaries now split real monitor-sink service time
  into fixed event-conversion, publisher lock-wait, rotation, persistence, and
  maintenance totals/maxima. Live smoke and performance reports project the
  same bounded fields without changing monitor persistence, event delivery,
  verdicts, or trading behavior.

- Periodic structured health summaries now attribute queued worker sink time to
  fixed structured and monitor sink classes with bounded per-window write
  counts and service totals/maxima. Live smoke and performance reports project
  the same fields without changing routing, delivery, verdicts, or trading
  behavior.

- Periodic structured health summaries now expose bounded event-pipeline queue
  wait and worker sink-service timing windows. Live smoke and performance
  reports project the processed counts, totals, and maxima without changing
  event delivery, smoke verdicts, or trading behavior.

- Reorganized AI-facing engineering documentation around a compact mandatory instruction set,
  explicit live/authenticated-operation approval boundaries, task-routed feature contracts and
  runbooks, generated live-event references, and warning-only documentation size/structure checks.
  The local fake-live harness is now explicitly distinguished from public-network and authenticated
  exchange validation. Temporary compatibility routes preserve active external review automations
  while they migrate to the canonical Markdown principles, validation matrix, and PR-review runbook.

- `live-performance-report` now correlates current-startup fill-cache loading
  with exact post-start fill-history coverage proof. Cache presence alone never
  claims proof, cache/proof ordering is explicit, and incomplete or absent
  lifecycle evidence remains unknown.

- Live order writes now emit bounded structured/monitor evidence immediately
  before concrete connector create and cancel calls. The events distinguish
  local connector-call arrival from pre-call submission intent and exchange
  acknowledgement without changing order payloads or execution behavior.

- `live-performance-report` now derives the current lifecycle's first
  connector-bound initial-entry eligibility milestone from
  `entry.initial_eligibility`. Blocked, candidate-free, protective-only, and
  malformed eligibility events do not claim fresh-entry readiness.

- Completed normal live order plans now emit one bounded structured/monitor
  `entry.initial_eligibility` event. It distinguishes fresh initial entries
  that were absent, already satisfied, blocked by an existing local gate,
  accompanied only by protective actions, or selected for the final
  connector-bound create batch immediately before invocation. The event
  observes existing reconciliation
  and execution decisions only; it does not add a gate, change order batches,
  or claim exchange acknowledgement.

- Startup readiness reporting now uses one canonical phase parser across
  performance and smoke consumers, rejects conflicting `phase`/legacy `stage`
  records, rejects stale rotated lifecycle data after any incomplete current
  tail, preserves bounded HSL replay context across sparse terminal events, and
  keeps prior restart samples available for smoke timing budgets.

- `live-performance-report` now derives bounded current-lifecycle startup
  milestones for the first cycle, first Rust call, and first submitted
  exchange write from existing structured events. Missing observations remain
  explicitly unknown; submitted write events do not claim connector success
  or fresh-entry eligibility.

- Capped rotated `live-performance-report` scans now keep each bot's startup
  readiness snapshot on the latest observed lifecycle even though recent-file
  selection reads `current.ndjson` before older segments. Historical aggregate
  startup distributions remain unchanged.

- Existing `bot.startup_timing` events now include bounded machine-readable
  readiness scope and trading-impact labels for account, HSL protective,
  execution-loop, first-market-state, and background-candle milestones. The
  best-effort active-candle phase remains timing-only. Live performance and
  smoke reports expose per-bot and aggregate readiness SLA timing without
  changing startup sequencing, readiness gates, exchange calls, or trading
  behavior.

- Coin-mode HSL replay progress now separates scanned candidate rows from
  applied state-update rows. Live performance and smoke reports use scan
  throughput for remaining-work estimates when available, retain explicit
  legacy applied-row fallback labeling for older events, use the dense upper
  bound for the generic active replay estimate while keeping required-pair
  estimates separate, preserve exact terminal candidate-work estimates, and
  keep legacy terminal events without candidate totals from reporting active
  remaining work. These report semantics do not change HSL replay ordering,
  readiness, or trading behavior.

- Isolated-only markets excluded from new entries by cross-margin preference
  now emit bounded per-side `config.market_compatibility` events while
  preserving the existing filter and warning behavior.

- Hyperliquid non-unified HIP-3 startup rejection now emits a bounded terminal
  `config.market_compatibility` event before preserving the existing fatal
  error. The event records only redacted account/capability counts and symbol
  samples and does not change market, margin, or startup policy.

- Unsupported configured markets now emit bounded
  `config.market_compatibility` structured and monitor events with list,
  position-side, count, redacted symbol sample, and stable reason context.
  Existing coin filtering and text-log warnings are unchanged.

- Added `passivbot tool pareto --scenario LABEL` for rebuilding and selecting from a
  scenario-specific nondominated sub-front of a suite optimization's saved aggregate Pareto
  members. Scenario metrics are used consistently for limits, objectives, and ranking, and output
  explicitly notes that candidates discarded from the original aggregate front are not recoverable.

- `passivbot tool live-performance-report` now retains each bot's explicit HSL
  protective-ready replay milestone and summarizes replay history formats,
  protective-ready elapsed time, and completed full-replay elapsed time from
  existing structured events. If the earlier milestone has rotated out of the
  selected event files, its aggregate elapsed value is recovered from the
  retained completion event. This is read-only reporting and does not change
  HSL startup or trading behavior.

- Cold coin-mode HSL history reconstruction now uses a private compact
  NumPy-backed replay payload instead of retaining the full nested per-minute,
  per-symbol timeline. Public balance/equity history output, pside/unified HSL,
  cache authority, episode/cooldown rules, and Rust risk math are unchanged.
  The offline replay benchmark can now separate held and background work, opt
  into a 30-day local-scale fixture, compare rich and compact history formats,
  and report Python allocation peaks.

- `passivbot tool live-smoke-report --processes` now includes bounded current
  live-process state counts, uninterruptible-sleep count, and CPU, memory, and
  RSS totals/maxima/reporting counts in full, summary, and brief output. These
  read-only fields remain observational and unavailable metrics stay null.

- Coin-mode HSL startup now reconstructs currently held pairs before declaring
  protective readiness, then continues cooldown-affected and remaining flat
  pairs in one shutdown-owned background replay. Initial entries remain
  blocked per coin and position side until that pair is reconstructed, while
  cancellations and panic/reduce-only protection remain available. Replay
  events and smoke reports distinguish protective-ready time from full replay.
  After protective readiness, replay now yields in smaller bounded chunks with
  a short cooperative pause so live exchange I/O is not starved; held-position
  reconstruction retains the faster startup cadence.

- Coin-mode HSL drawdown normalization now uses one Rust-owned live/backtest
  contract: account balance divided by the applicable slot count. TWEL still
  enables the side but no longer scales the HSL denominator, so increasing an
  exposure allowance cannot silently weaken the configured RED threshold.

- HSL RED episode finalization now uses one Rust-owned live/backtest contract
  for caller-supplied persistent no-restart peaks, restart policy, and cooldown
  deadlines. Coin-mode live restart now retains that no-restart peak like
  pside live and backtest instead of discarding it with the episode tracker.
  Python remains responsible for exchange/history proof and supplies the exact
  scope-flattening fill timestamp; backtests retain the exact configured
  deadline instead of extending sub-bar cooldowns to a full candle interval.

- Added `passivbot tool hsl-replay-benchmark`, a bounded offline benchmark for
  the current coin-HSL history initializer. It emits deterministic fixture and
  final-state hashes, explicit timeline-row and pair-row throughput, profiled
  stage timings, replay counters, and side-effect counters without contacting
  exchanges or reading/writing live cache and state artifacts.

- Approved and ignored forager-eligibility membership changes now emit bounded
  `forager.eligibility_changed` structured and monitor events. Each aggregate
  event identifies the list, add/remove operation, source kind, and per-side
  count with at most 12 sorted symbols; existing eligibility behavior and text
  logs are unchanged.

- `passivbot tool crash-finder` can now regenerate scenario suites from an existing
  `crash_clusters.csv` without rescanning local OHLCV data, emit market-wide/coin-focused/single-coin
  filtered suites, merge overlapping stress windows, and add per-coin forced-normal overrides for
  idiosyncratic non-market-wide crash stress scenarios, capped at two forced coins per scenario.
  When scanned range metadata is available, generated suites now drop coins with no cached data
  overlap in the scenario date window and omit targeted scenarios when no coins remain. Full
  discovery now efficiently groups 1m source rows into parameterized crash candles (`1h` by default)
  without rescanning the full minute array for every candle, while preserving the ordered
  high-to-later-low metric.

- Websocket reconnect attempts now emit bounded `websocket.reconnect`
  structured events with retry timing, fixed reason classification, text-log
  visibility, traceback cadence, and exception type. Existing reconnect timing,
  warning throttling, traceback logging, and exchange behavior are unchanged.

- Connector-local exchange-config failure logs in Binance, Bitget, Defx,
  Hyperliquid, KuCoin, and OKX, plus the parent per-symbol retry log, now keep
  bounded operation, symbol, retry, canonical known-code, and exception-type
  context without rendering arbitrary exception messages or partial API
  responses. Existing connector catches, fail-loud behavior, retries, and
  per-symbol success/failure handling are unchanged.

- Exchange-config success logs now use one bounded, value-safe formatter across
  the shared CCXT connector and Binance, Bitget, Bybit, KuCoin, and OKX. Raw API
  response values are replaced by canonical status, finite numeric leverage,
  bounded numeric code, or response type/presence labels; exchange calls and
  failure behavior are unchanged.

- Live executor create/cancel anomalies, including lower-level base/CCXT order
  write failures, no longer print raw order dictionaries, exchange responses,
  exception messages, or tracebacks. Existing bounded structured execution
  events remain authoritative; when their console projection is unavailable,
  fallback logs contain only safe action/symbol/type/reason context. Exchange
  behavior is unchanged.

- Live performance timing groups now expose their latest bounded report-safe
  canonical event IDs, including in `operation_durations` and
  `slowest_blockers`, so an operator can correlate a slow row with the
  structured event stream without exposing free-form event payloads. Existing
  legacy snapshot IDs are normalized consistently with `live-event-query`, and
  equal-timestamp samples use persistent event ordering.

- Backtests now warn when interior data gaps split a coin's history and real
  data outside the longest contiguous run is excluded from the backtest
  (previously silent). Stock-perps (`xyz:`) coins instead log their
  synthetic-flat-candle share at INFO level. The synthetic-candle backtesting
  model for stock perps (tradable flat candles during underlying-market
  closure) is now documented in docs/stock_perps.md with its accepted
  modeling caveats.

- Hardened OHLCV gap classification against transient exchange conditions. A
  persistent gap (missing tail, leading, or internal range) now gets a short
  one-hour re-verification window on its first observation and keeps the full
  seven-day window only once the identical gap is observed again at least 30
  minutes later — so an exchange publishing delay or partial response can no
  longer silently clip a coin's backtest data for a week. KuCoin pagination
  holes between pages are now recorded as expiring auto-detected gaps
  (retried on later fetches) instead of permanent no-trade gaps; holes inside
  a single exchange response remain verified no-trade minutes.

- Faster backtest startup on hlcvs cache hits: the multi-GB hlcvs artifact is
  now decompressed once instead of twice (manifest verification hands its
  arrays to the loader), array/chunk hashing no longer materializes a full
  copy of the data, and the OHLCV catalog reuses its sqlite connection instead
  of reconnecting per query. Cache formats, hashes, and outputs are unchanged;
  manifest verification now logs its elapsed time separately.

- Fixed Alpha Vantage stock-perps data provider misfiling candles by 4-5 hours:
  its US-Eastern timestamps were interpreted in the host's local timezone
  (DST-dependent) instead of America/New_York. Backtest data fetched with
  `tradfi.provider = "alphavantage"` before this fix should be re-downloaded.

- Live auto-unstuck emission is no longer gated in Python by whether an
  unstuck order is already resting on the exchange. Rust owns whether an
  unstuck ideal order is emitted from the realized-PnL cumsum facts; duplicate
  order risk now rides the same live reconciliation path as every other order
  type.

- HSL flat detection now uses a shared half-qty-step epsilon where symbol
  precision is available, including replay cache extension, pside/unified cache
  synthesis, current-episode proof, and coin replay episode transitions. This
  keeps dust below half a step from extending or restarting HSL episodes.

- Plan tracker: closed the Python-simplification item, the final open item
  of the risk/unstuck/HSL action plan. Removed live-path policy
  re-decisions: execution type, the redundant unstuck-suppression channel,
  and the per-cycle unstuck-allowance computation. The remaining
  Python-side order handling is documented as intentionally Python-owned
  reconciliation or live-only execution/data guards. Docs-only change.

- The live path no longer computes unstuck allowances for the Rust
  orchestrator input. Rust has always derived the unstuck allowance
  internally from the realized-pnl cumsum facts (risk.rs); the
  unstuck_allowance_long/short input fields were consumed only as a legacy
  fallback for the auto_unstuck_allowed flag, which live callers always set
  explicitly. The fields are now optional (serde defaults) and documented
  as legacy/diagnostic; live inputs and recorded planning snapshots omit
  them, removing the last per-cycle duplicate of the allowance formula from
  the hot path. The monitor still computes allowances on demand for
  diagnostics. Behavior unchanged.

- Optimizer defaults now keep HSL restarts enabled by setting
  `bot.long/short.hsl.restart_after_red_policy=always` in
  `optimize.fixed_runtime_overrides` instead of forcing
  `no_restart_drawdown_threshold=1`. This avoids permanent optimizer halts
  while preserving the live/default no-restart threshold values for configs
  that use `restart_after_red_policy=threshold`.

- Live unstuck-allowance inputs to the Rust orchestrator are no longer
  zeroed while an unstuck order is resting on the exchange. The allowance
  values are pure budget facts derived from fill history; suppression of
  new unstuck emission rides solely on the existing auto_unstuck_allowed
  flag, which the Rust orchestrator consumes as the sole gate. Behavior is
  unchanged (Rust emitted no unstuck either way); this removes a redundant
  second suppression channel that made the allowance inputs diverge from
  the backtest for reasons unrelated to budget.

- Live order conversion no longer re-decides execution type in Python. The
  Rust orchestrator is the single source of execution-type truth
  (`should_use_market_execution` owns the panic market-vs-limit choice from
  `hsl_panic_close_order_type`); the Python fallback that re-derived it for
  short order tuples was dead on every live path and is replaced by
  fail-loud validation - a tuple without a valid `limit`/`market`
  execution type now raises instead of silently defaulting to a limit
  order, which could have downgraded a panic market close.

- Plan tracker: closed the canonical HSL equity-history signal design item.
  The one-raw-per-minute data-store goal is realized by the shared
  authoritative timeline plus the cache-primitive store (pair matrices +
  per-pside account series) consumed by all three signal modes, with
  sample-parity tests at every trust boundary; the originally sketched five
  named dataframes are superseded by these primitives. Docs-only change.

- Plan tracker: closed the HSL replay performance/readiness item. All
  sub-items are implemented (persisted npz+manifest checkpoints with
  watermark extension for all three signal modes, fail-closed reuse gates,
  doctor coverage, phased timing evidence); dense per-minute replay
  stepping remains Python->PyO3 by explicit choice, amortized to
  first-boot-only by cache reuse, with batch vectorization noted as
  optional future work contingent on production startup timings.

- HSL pside/unified startup replay now attempts cache reuse before the full
  history fetch, completing the replay-cache arc for all signal modes. The
  gate shares the coin-mode core (fresh fill-coverage proof, strict
  write-time-proven expected metadata, account/pair watermark agreement,
  gap panic-fill rejection, watermark extension from exchange fills/candles,
  current-position reconciliation) and adds the pair-completeness proof the
  aggregate synthesis requires: any fill inside the covered window or the
  extension gap belonging to a pair that is not currently held (and thus
  not cached) rejects reuse, because per-pside unrealized/flatness
  aggregates are summed from cached pair matrices alone. Any rejection or
  unexpected error falls back to the authoritative full replay. End-to-end
  test proves the cache-fed unified boot reaches state identical to the
  full replay with the fetch provably skipped.

- HSL pside/unified startup replay now derives cooldown and no-restart
  evidence from canonical reconstructed RED episodes, matching the coin-mode
  behavior shipped earlier: an episode that crossed RED and was flattened by
  an ordinary (non-panic) close now latches its cooldown anchored at the
  scope-flattening fill (falling back to the flatten row minute when no fill
  evidence exists) and evaluates restart_after_red_policy/no-restart at that
  stop via the persistent cross-episode tracker. Previously such episodes
  were silently dropped, so a restart during an active cooldown resumed
  trading. RED-free ordinary flattenings now perform a plain episode reset
  (clearing the episode's RED memory) instead of carrying state into the
  next episode.

- HSL: new pure, unwired synthesis helper
  `_hsl_replay_pside_timeline_rows_from_cache` converts persisted held-pair
  matrices plus the schema-v5 account series into the aggregate timeline
  rows the pside/unified startup replay consumes, with fail-loud
  span/continuity/alignment checks. Parity tests prove the synthesized rows
  equal the authoritative history timeline field-for-field (long and short
  pairs, realized events on both sides, flatness transitions) and that
  contract-shaped rows drive the pside/unified initializer to a state
  identical to authoritative-shaped rows. The helper is not yet consumed:
  the pside/unified reuse gate is a follow-up slice, and it must prove from
  fills that cached pairs were the only pairs with in-window positions
  before trusting these aggregates.

- HSL replay cache schema v5: the persisted account-level realized-PnL
  series now carries per-minute per-pside deltas (`pnl_long`, `pnl_short`)
  alongside the account-level `pnl`, collected from the authoritative
  per-pside running totals during the history replay and reproduced exactly
  by the watermark-extension helper (which now requires an explicit position
  side on every extension fill and rejects the cache otherwise). This is
  groundwork for the future pside/unified cache-reuse gate, whose timeline
  synthesis needs per-pside realized PnL. Existing v4 caches fail schema
  validation and are rebuilt by the next full replay, by design.

- HSL pside/unified startup replay now persists the same write-only replay
  cache as coin mode after a successful replay (held-pair raw matrices plus
  the account-level realized-PnL series). The cache config digest includes
  the HSL signal mode, so caches written by one mode can never be reused by
  another, and cache-write failures only warn - they never affect the
  completed replay. The caches are not yet read back on pside/unified boot;
  the reuse gate for those modes is a follow-up slice.

- Live coin-HSL startup replay now derives cooldown and no-restart evidence
  from canonical reconstructed RED episodes, not only from bot-emitted panic
  order markers. An episode that crossed RED and was flattened by an ordinary
  (non-panic) close fill - including a manual close - now latches its
  cooldown anchored at the scope-flattening fill timestamp and evaluates the
  no-restart policy at that stop, exactly like a confirmed panic marker.
  Previously such episodes were silently reset with no stop accounting, so a
  restart during an active cooldown (or after a terminal-drawdown episode)
  would resume trading. RED-free ordinary flattenings keep the plain episode
  reset. The Rust backtest already finalizes cooldown/no-restart for such
  episodes (its per-episode tier latch keeps the stop path armed after the
  sample recovers); new Rust regression tests pin that parity for both the
  pside and coin scopes.

- Repaired three stale Rust hard_stop unit tests that pinned pre-B2.1/A2.2
  mode-override behavior and were never run by CI: ORANGE tp-only now forces
  flat sides too (A2.2), and RED only authorizes panic while the current
  sample is actively RED - a recovered sample downgrades to tp-only (B2.1
  red split). The repaired red test now pins both branches; no behavior
  changes.

- HSL startup now applies the clarified incomplete-history policy: with
  `restart_after_red_policy=always`, missing pre-episode fill coverage
  degrades to a loud warning when the coin scope's current-episode start is
  provable from covered fills (the `always` policy ignores historical
  no-restart evidence); `threshold` and `never` still require full
  configured lookback coverage. A new dangerous per-run CLI flag
  `--hsl-accept-incomplete-history` lets an operator explicitly start on
  incomplete evidence for any policy, with a critical startup banner and
  per-use critical logs warning that panic/cooldown/no-restart may be wrong.
  The override is enforced as per-run only: values persisted in config
  files are stripped at load time (with a critical log) before CLI
  overrides are applied, so it can never survive a restart. Corrupt
  (pending/degraded) PnL data still always hard-fails.

- HSL RED cooldown now anchors at the fill that actually flattened the
  affected scope, by any means, instead of the latest bot-emitted panic
  fill. If a position is finished off manually (or by any non-panic close)
  after the last panic fill, the cooldown window starts at that flattening
  fill rather than earlier, so cooldowns can no longer expire prematurely
  for manually-completed flattens.

- Backtest ORANGE `tp_only_with_active_entry_cancellation` now forces flat
  symbols in the affected HSL scope too, blocking initial entries exactly
  like live has since the A2.2 contract change; previously backtests allowed
  new initial entries during ORANGE for symbols without a position, so
  backtest results could overstate entry activity near the orange tier.

- HSL panic orders are now authorized only while the CURRENT drawdown sample
  is in RED (`red_active_now`), in both live and backtest. Previously a
  latched RED episode kept emitting panic closes until the scope was flat
  even after the drawdown recovered; now a recovered sample pauses panic
  emission for the remainder of the episode while entries stay blocked
  (`tp_only_with_active_entry_cancellation`), and panic resumes if RED
  re-activates. Flat-scope stop finalization, cooldown, and no-restart
  accounting are unchanged and still use the episode's RED evidence.

- The HSL no-restart (permanent halt) trigger now evaluates
  `max(drawdown_raw, drawdown_ema)` against
  `hsl_no_restart_drawdown_threshold` in both live and backtest, instead of
  raw drawdown only. The permanent halt is intentionally conservative: it now
  also trips on sustained smoothed damage even when the instantaneous
  drawdown at the stop sample has partially recovered. The RED/panic-now
  trigger is unchanged (`min(raw, ema)` crossing `hsl_red_threshold`).
- `passivbot tool live-smoke-report` now summarizes existing cache load, flush,
  and warmup-decision events as `cache_health` in full/summary output and
  `cache` in brief output.
- Live coin-mode HSL startup can now reuse its persisted replay cache: when
  the cached series pass every trust gate (proven fill coverage at write and
  load time, config digest identity, watermark agreement, gap extension from
  exchange fills/candles, and current-position reconciliation), the bot
  replays from the cache plus the gap instead of re-fetching the full
  lookback. Any gate failure falls back to the full exchange-derived replay;
  the cache never becomes authoritative trading state, and a fresh VPS
  reconstructs identical decisions.
- HSL-enabled startup and live-config preflight now surface a history
  reinterpretation caveat and point operators to a dedicated HSL risks doc for
  deposits, withdrawals, balance overrides, and HSL config changes.
- Rust close-reducer pruning now keeps only the closest-to-fill reducer when
  multiple same-priority protective reducers target one coin+pside in the same
  ideal-order batch; ordinary grid/trailing close ladders remain preserved.
- Bounded `we_excess_allowance_mode` now treats non-positive or non-finite base
  WEL as zero allowed exposure and non-positive/non-finite TWEL as zero excess
  headroom instead of falling back to the raw excess percentage.
- Rust protective reducers now suppress lower-priority same-position ordinary
  close orders in the same ideal-order batch, so panic, TWEL/WEL auto-reduce,
  and auto-unstuck no longer stack with grid/trailing closes for one coin+pside.
- Rust WEL auto-reduce now takes priority over same-position auto-unstuck
  reducers in the same ideal-order batch, matching the documented reducer
  priority before auto-unstuck is admitted.
- Rust TWEL auto-reduce now takes priority over same-position auto-unstuck
  reducers in the same ideal-order batch, preventing two reducer closes from
  stacking on one coin+pside when portfolio exposure enforcement is active.
- Rust TWEL `reduce_overweight` auto-reduce now uses the dynamic currently
  tradable slot count when deciding which positions are overweight, matching
  dynamic WEL sizing instead of the configured `n_positions` floor. If no
  symbols are eligible for new entries but positions remain open, TWEL repair
  falls back to the held-position count so protective reduce-only closes can
  still be emitted.
- `passivbot tool live-config-preflight` now reports
  `balance_hysteresis_snap_pct` and warns when it is invalid or above `0.05`,
  where snapped-balance entry sizing/gating can diverge noticeably from
  raw-balance exposure repair near risk boundaries.
- Entry ladder throttling now uses `entry_cooldown_minutes` as the single
  control: full simultaneous ladders are allowed only when
  `entry_cooldown_minutes = 0.0` and entry retracement is disabled. Any
  positive cooldown, including fractional sub-minute values, stages at most one
  position-adding entry order and blocks further adds until the exact cooldown
  window expires.
- Live and backtest HSL runtime paths now require normalized
  `live.hsl_signal_mode` instead of silently treating a missing raw key as
  `unified`; raw-config diagnostics now report the schema default `coin`.
- The Rust orchestrator JSON boundary now rejects invalid account/risk globals
  such as non-positive raw balance, negative realized-loss limits, and negative
  unstuck allowances before risk gates or order planning can silently skip.
- HSL/risk/unstuck config validation now clamps HSL EMA spans below `1.0`
  during config preparation and rejects malformed HSL, risk, and unstuck
  numeric inputs at the Rust orchestrator JSON boundary before order planning.
- HSL panic close execution now preserves side-local
  `bot.long/short.hsl.panic_close_order_type` in live and backtests; configuring
  one side as `market` no longer market-promotes panic closes for the other side
  when that side is configured as `limit`.
- HSL restart behavior after RED is now controlled by explicit
  `bot.long/short.hsl.restart_after_red_policy` values: `threshold` preserves
  the previous no-restart-threshold behavior, `never` makes any RED terminal,
  and `always` restarts after cooldown while disabling the no-restart safety
  latch for that HSL scope.
- Live TWEL auto-reduce now honors configured
  `risk_twel_enforcer_policy` when building Rust orchestrator payloads instead
  of always falling back to `reduce_overweight`, aligning live behavior with
  backtests for configs using `reduce_portfolio`.
- Live coin-mode HSL now computes slot drawdown from configured
  `n_positions` and current raw balance only, so TWEL or excess allowance no
  longer makes the configured RED drawdown threshold tolerate a larger
  percentage loss. Compared with the previous TWEL-scaled denominator, this
  makes TWEL > 1 coin-HSL stops trigger sooner and TWEL < 1 stops trigger later.
- DEAP optimizer generation evaluations now honor
  `optimize.max_pending_starting_evals_per_cpu`, bounding queued offspring
  evaluations with the same memory-control cap used for starting seeds.
- Pymoo optimizer starting configs now reuse their precomputed seed evaluations
  during initial population setup instead of backtesting the same seed vectors a
  second time.
- Optimizer Pareto storage now checks candidate/front dominance in a single
  pass, reducing per-candidate overhead without changing Pareto semantics.
- Optimizer vector-shape extraction now rejects empty `config.optimize.bounds`
  instead of generating key paths that fail later without matching bounds.
- Compressed `all_results.bin` optimizer history now preserves deleted keys
  during replay, preventing stale fields such as prior candidate errors from
  leaking into later entries.
- Pareto limit filters now fail loudly when a configured limit metric is missing
  instead of silently retaining candidates that cannot be checked.
- Suite optimizer workers now close lazy-slicing master shared-memory attachments when the
  evaluator is cleaned up, avoiding attachment churn across evaluations.
- Pareto pruning now rejects non-finite objective matrices before selecting
  required extremes, preventing NaN values from being retained as best/worst axes.
- Pareto bootstrap now uses non-empty scoring metadata from existing entries
  before rebuilding the front, preventing legacy unscored files from forcing
  minimize-all dominance for scored results.
- Suite scenarios now reject unknown scenario fields before running, catching
  typos such as `coin` instead of silently ignoring them.
- Resumed pymoo optimizer checkpoints now refresh the active problem,
  termination target, and checkpoint callback before continuing, so increasing
  `optimize.iters` on resume takes effect.
- Optimizer overrides now reject unknown `optimize.enable_overrides` names before
  the run starts, and `forward_tp_grid` / `backward_tp_grid` now reorder
  `trailing_grid_v7` close-grid markup bounds as intended.
- Anchored fine-tune optimizer seed conversion now preserves each anchor's
  original id when an earlier starting seed is skipped.
- Optimizer SIGINT handling now safely no-ops before a worker pool exists and
  terminates an active pool without referencing backend-local shutdown state.
- `passivbot optimize --suite-config` now enables suite mode when `--suite` is
  omitted, while explicit `--suite n` still disables suite mode.
- Partial suite override files that define scenarios without `aggregate` now
  preserve the base config's `backtest.aggregate` instead of resetting to mean.
- Optimizer stepped bounds now stay on the configured grid for fractional steps
  such as `0.25`, `0.125`, and `0.0025`, avoiding off-grid candidate values in
  DEAP, pymoo repair, seed conversion, and result hashing.
- Fixed DEAP optimizer candidate recording so duplicate-guard perturbations and
  evaluated starting seeds keep the fitness attached to the actual evaluated
  parameter vector.
- Suite optimizer context preparation now matches suite-runner exchange and
  coin-universe setup, and fails loudly when a scenario cannot be prepared
  instead of silently dropping scenarios or falling back to other exchanges.
- Added optional `optimize.seed`; the default `null` randomizes optimizer
  population and worker RNGs, including replacing pymoo's previous fixed
  default seed, while an integer seed opts into deterministic seeding for
  diagnostics.
- Optimizer Pareto recording now fails loudly on corrupt existing Pareto files
  or invalid objective payloads instead of silently skipping store errors or
  pruning files that were never loaded.
- The `cache` live-event debug profile now enriches existing cache load,
  flush, and warmup-decision events with bounded key/count/source metadata
  without changing default event payloads or console output.
- `passivbot tool live-incident-bundle --restart-smoke-plan` now exposes the
  embedded restart plan's compact timeout-escalation ladder summary in the
  returned report and bundle manifest.
- `passivbot tool live-incident-bundle --restart-smoke-plan` now exposes the
  embedded restart plan's compact warning and issue summaries in the returned
  report and bundle manifest.
- `passivbot tool live-incident-bundle --restart-smoke-plan` now exposes the
  embedded restart plan's compact process-signal safety and execution-policy
  summaries in the returned report and bundle manifest.
- `passivbot tool live-incident-bundle --restart-smoke-plan` now exposes the
  embedded restart plan's planned smoke and follow-up incident-bundle command
  summaries in the returned report and bundle manifest.
- `passivbot tool live-incident-bundle --restart-smoke-plan` now exposes the
  embedded restart plan's smoke/performance section filters in the returned
  report and bundle manifest summary.
- `passivbot tool live-incident-bundle --restart-smoke-plan` now passes
  `--performance-section` filters into the embedded restart plan's planned
  failure-bundle command when performance sections are selected.
- `passivbot tool live-restart-smoke-plan` now supports
  `--performance-section`, passing selected performance-report sections to the
  planned failure incident-bundle command.
- `passivbot tool live-smoke-report --section` now accepts base smoke metadata
  selectors such as `repository`, `monitor`, and `event_window`, so repeated
  smoke loops can request checkout or scan-window evidence directly.
- `passivbot tool live-incident-bundle --performance-report` now supports
  `--performance-section`, so embedded performance evidence can be scoped to
  selected top-level sections while keeping common metadata.
- `passivbot tool live-restart-smoke-plan` now includes
  `live-incident-bundle --performance-report` in its planned failure evidence
  command, so restart-smoke incident bundles capture bounded performance timing
  and readiness summaries by default.
- `passivbot tool live-incident-bundle --performance-report` now embeds an
  opt-in `live-performance-report` artifact and compact manifest summary using
  compatible bundle time, bot/exchange/user, debug-profile, and event-file
  bounds.
- `passivbot tool live-performance-report` now supports `--debug-profile`, so
  performance summaries can be scoped to events enriched by one live-event
  debug profile.
- `passivbot tool live-incident-bundle` now supports `--debug-profile`, passing
  the first-class debug-profile filter through its embedded event, problem-event,
  and time-window reports plus the bundle manifest.
- `passivbot tool live-event-query` now supports `--debug-profile`, a
  first-class filter for events whose structured data has a matching
  `debug_profile` value.
- The `startup` live-event debug profile now enriches existing startup timing
  events with bounded phase, timing, and details-shape metadata without
  changing default event payloads or console output.
- The `state` live-event debug profile now enriches existing state refresh
  timing and progress events with bounded plan, pending-surface, and slowest
  surface metadata without changing default event payloads or console output.
- The `forager` live-event debug profile now enriches existing forager
  selection and feature-unavailable events with bounded count/key-shape
  metadata without changing default event payloads or console output.
- `passivbot tool live-smoke-report --brief` now includes allowlisted
  `latest_data` for risk-event groups, exposing compact state such as HSL mode
  transitions and unstuck over-budget summaries while still excluding raw
  balances, drawdown internals, and per-side allowance details.
- `passivbot tool live-smoke-report --summary` and `--brief` now include
  bounded dropped-unparsed log samples when `--log-window-unparsed-policy drop`
  suppresses contextless hard or attention-looking log lines.
- `passivbot tool live-event-query` now emits a warning issue when filtered
  current-only queries skip rotated monitor event segments, making empty
  incident queries less likely to be mistaken for complete history.
- `passivbot tool live-incident-bundle` now includes the compact time-window
  query summary in `manifest.json`, so archived bundles expose matched-event,
  truncation, and scan-bound evidence without opening `time_window_report.json`.
- `passivbot tool live-incident-bundle` now includes the bundle-level result
  verdict in `manifest.json`, so archived incident bundles expose total
  `ok`/`hard_failures` without opening the command output.
- `passivbot tool live-incident-bundle` now includes top-level smoke verdict
  fields in `manifest.json`, making the bundle manifest self-contained for
  `ok`, `attention`, and smoke failure/count triage.
- `passivbot tool live-incident-bundle` now includes bounded repository and
  monitor smoke summaries in the returned report and `manifest.json`, making
  checkout cleanliness and monitor event-count context visible in bundle-level
  triage.
- `passivbot tool live-incident-bundle` now includes bounded text-log and
  event-window smoke summaries in `manifest.json`, so bundle manifests can
  explain log-sourced hard or attention verdicts without opening the embedded
  full smoke report.
- `passivbot tool live-incident-bundle` now includes the bounded process
  smoke summary in the returned report and manifest, making missing,
  duplicate, or unexpected live-bot process evidence visible without opening
  the embedded full smoke report.
- `passivbot tool live-incident-bundle` now includes smoke verdict source
  breakdowns and recovered problem-event counts in the returned report and
  manifest, making red or attention incidents easier to attribute without
  opening the embedded full smoke report.
- `passivbot tool live-incident-bundle` now includes the bounded
  `problem_events` smoke summary in the returned report and manifest, including
  hard and non-hard problem-event type histograms for quicker incident triage.
- `passivbot tool live-smoke-report --summary` and `--brief` now split
  structured problem-event type counts into hard and non-hard histograms,
  making mixed smoke attention easier to triage without opening grouped event
  rows.
- `passivbot tool live-smoke-report --summary` and `--brief` now include
  `problem_events.non_hard`, making non-fatal structured attention easier to
  distinguish from hard problem events at a glance.
- `passivbot tool live-smoke-report --section` and
  `passivbot tool live-incident-bundle --smoke-section` now accept the brief
  smoke-summary names such as `fill_refresh`, `hsl_replay`, and
  `remote_calls` as aliases for their embedded full-report sections, reducing
  CLI friction when moving between brief smoke output and incident bundles.
- `passivbot tool live-incident-bundle` now includes bounded data-plane smoke
  summaries for remote calls, account-critical remote calls, fill refresh,
  startup timings, and HSL replay in the returned report and manifest, making
  common exchange/data-readiness and startup-latency evidence visible without
  opening the full embedded smoke report.
- `passivbot tool live-incident-bundle` now includes bounded operational smoke
  summaries for exchange config refresh, staged readiness, event-pipeline
  health, and shutdown events in the returned report and manifest, so common
  live-smoke attention sources are visible without opening the full embedded
  smoke report.
- `passivbot tool live-incident-bundle` now includes the bounded EMA-readiness
  smoke summary in the returned report and manifest, so incident bundles expose
  current EMA unavailable reason counts without requiring operators to open the
  full embedded smoke report.
- `passivbot tool live-incident-bundle` now includes a bounded risk-event
  smoke summary in the returned report and manifest, so incident bundles expose
  HSL RED/cooldown/raw-red context without requiring operators to open the full
  embedded smoke report.
- `passivbot tool live-smoke-report --brief` now includes bounded risk
  attention groups, prioritizing HSL RED/cooldown/raw-red and risk panic-mode
  context even when newer routine risk status events would otherwise bury them
  in latest-event ordering.
- `passivbot tool live-smoke-report --brief` now includes bounded latest risk
  event samples, making HSL RED/cooldown/mode-change smoke context visible
  without dumping verbose risk event payloads.
- `passivbot tool live-smoke-report --brief` now includes bounded hard and
  attention log-match samples, so hard smoke verdicts can be attributed without
  rerunning the larger summary report.
- `passivbot tool live-smoke-report --brief` now adds dense and required HSL
  replay max remaining-work aggregates alongside the existing primary
  remaining-work max fields.
- `passivbot tool live-smoke-report --brief` now distinguishes dense and
  required HSL replay remaining-work estimates in active replay samples, so
  dense pair replay is not hidden when required-position replay is already
  complete.
- `passivbot tool live-smoke-report --brief` now includes bounded active HSL
  replay samples with bot, stage, symbol, elapsed age, progress, and remaining
  work estimates, making long-running HSL startup replay easier to attribute.
- `passivbot tool live-smoke-report` now summarizes staged-readiness reason
  codes, defer reasons, contexts, and bounded max timing fields in concise
  output, making current-epoch planning delays easier to attribute without a
  separate event query.
- `passivbot tool live-smoke-report --brief` now includes bounded slowest
  remote-call latency samples, making slow exchange/account/candle surfaces
  visible without dumping the full summary.
- `passivbot tool live-smoke-report` now includes bounded EMA-readiness symbol
  samples by unavailable reason in summary and brief output, so operators can
  see which symbols are affected without a separate event query.
- `passivbot tool live-smoke-report` now summarizes HSL raw-red-pending
  targets in concise risk output, including bounded red-proximity and
  EMA-gap-to-red percentages without exposing raw drawdown internals.
- `passivbot tool live-smoke-report` now names staged-readiness missing and
  invalid surfaces in summary and brief output, so issues like stale
  `completed_candles` are visible without a separate event query.
- `passivbot tool live-smoke-report` now lists active HSL cooldown targets in
  concise risk summaries, so RED cooldown symbols are visible even when they do
  not have current drawdown-distance metrics.
- `passivbot tool live-smoke-report` now includes normalized HSL red-proximity
  percentages in concise closest-to-red risk summaries, making current HSL
  proximity visible without exposing raw drawdown-space thresholds.
- `passivbot tool live-smoke-report` now summarizes failed remote-call
  reasons, surfaces, kinds, and error types in concise smoke output, making
  transient exchange failures easier to identify without a separate event
  query.
- `passivbot tool live-smoke-report` now attaches the timestamped log context
  line to unparseable traceback/error matches, making hard text-log matches
  easier to attribute without changing smoke verdict policy.
- `passivbot tool live-smoke-report` now summarizes EMA-readiness unavailable
  reasons and candidate error types in concise smoke output, making
  `cache_only_fetch_failed` vs `never_fetched_cache_only` visible without a
  separate event query.
- Forager monitor readiness is now scoped to the exact symbols evaluated by the
  latest EMA bundle, optional cache-only metric gaps are classified as
  candidate health failures, and open-tail projection preserves log-range
  inputs required by held or explicitly normal strategies. Completed-candle
  forager ranking metrics now have a distinct Rust input channel so coincident
  strategy and ranking spans cannot reuse projected values for coin selection.
- `passivbot tool live-smoke-report` now reports timestamp/nonce
  `cycle.degraded` events recovered by a subsequent successful
  `exchange.time_sync` event as recovered problem events instead of hard smoke
  failures, while unrecovered timestamp/nonce errors remain hard.
- Coin-mode HSL startup reconstruction now limits candle-price replay and
  strict historical UPnL validation to current-position symbols and historical
  panic-close cooldown symbols. Flat non-panic historical fill symbols no
  longer block startup or force broad candle replay, while runtime coin-HSL
  still evaluates them from fill history after startup.
- `passivbot tool live-smoke-report` now labels active HSL startup replay
  groups as stale or long-running when existing monitor events show no recent
  progress or prolonged replay elapsed time, making startup-blocked bots easier
  to spot without changing trading behavior.
- Low-balance exposure-increasing create skips now appear through the
  structured live event console as `execution.create_skipped` summaries, and
  the legacy `[balance] too low` line is only a fallback when that path is
  unavailable or disabled.
- Legacy balance and position-change console lines are now suppressed when the
  structured live event console path is active, leaving `balance.changed` and
  `position.changed` projections as the default operator output while
  preserving legacy lines as fallback.
- Flat coin-mode HSL cooldown finalizations now emit their
  `hsl.red_triggered` event as informational instead of critical when no
  exchange close was needed, so smoke reports no longer treat cooldown-only
  flat symbols as hard panic failures.
- Legacy order-wave complete/settled console lines are now suppressed when the
  structured live event console path is active, leaving structured execution
  wave summaries as the default operator output while preserving the legacy
  lines as fallback.
- Legacy unstuck status/selection console lines are now suppressed when the
  structured live event console path is active, leaving the structured
  `[unstuck]` projection as the default operator output while preserving a
  fallback if that path is disabled.
- Legacy startup timing console lines are now suppressed when the structured
  live event console path is active, leaving the structured `[boot]` projection
  as the default operator output while preserving a fallback if that path is
  disabled.
- Startup timing events now appear in the live event console projection by
  default, making account-ready, candle-ready, HSL-ready, market-ready, and
  startup-ready phase durations visible from the structured event stream.
- Live event console summaries are now enabled by default for `passivbot live`;
  set `logging.live_event_console=false` or `PASSIVBOT_LIVE_EVENT_CONSOLE=0`
  to opt out while legacy console logs are still being migrated.
- Improved opt-in live event console summaries for trailing and unstuck
  positions, including threshold/retracement prices and unstuck selection
  details from existing structured events.
- Added `--level` filtering to `passivbot tool live-event-query`, so operator
  event, timeline, trace-summary, order-trace, and cycle-trace reports can be
  scoped by live-event severity.
- `passivbot tool live-smoke-report --brief` now includes the structured event
  window `enabled` flag, matching the full report and making unwindowed brief
  smoke output explicit.
- `passivbot tool live-smoke-report --brief` now includes bounded text-log
  window counters, making it clear when hard/attention log counts came from a
  time-windowed scan and how many log lines were skipped.
- `passivbot tool live-smoke-report --summary` and `--brief` now expose
  existing startup timing evidence, making slow restart phases visible in the
  concise smoke-loop projections.
- Added opt-in `passivbot tool live-event-query --event-tail-lines` to bound
  monitor event parsing for repeated recent-window queries while leaving full
  event validation as the default.
- Added opt-in `passivbot tool live-smoke-report --event-tail-lines` to bound
  monitor event parsing for repeated recent-window smoke checks while leaving
  full monitor-event validation as the default.
- Added structured `hsl.raw_red_pending` diagnostics when HSL raw drawdown is
  already beyond red but EMA-confirmed drawdown has not crossed yet, helping
  operators spot pending RED risk without changing trading behavior.
- HSL history replay now ignores historical `close_panic_*` markers that cannot
  be confirmed as RED by reconstructed HSL metrics at the marker timestamp, so
  an old or erroneous panic fill does not recreate RED cooldown or supervisor
  state on restart.
- `passivbot tool live-smoke-report --processes` now performs a read-only
  local config check for running/expected live commands and reports a hard
  smoke failure when account-level HSL (`unified`/`pside`) is combined with an
  active balance override.
- `passivbot tool live-config-preflight` now flags active
  `balance_override` plus account-level HSL signal modes (`unified`/`pside`)
  before live startup, including an optional `--balance-override` argument for
  preflighting runs that will pass `-bo`.
- Added a live HSL safety guard: `hsl_signal_mode=unified` or `pside` now
  fails before account-level equity replay when `balance_override` is active,
  preventing synthetic historical peaks from triggering false RED panic orders
  until an explicit HSL baseline/checkpoint exists. HSL history replay also
  zero-anchors realized-PnL timeline fields at the configured lookback boundary
  so replayed peaks match the live runtime lookback contract.
- Added root-level `passivbot -V` and `passivbot --version` output.
- Added `hsl_replay_health` summaries to
  `passivbot tool live-smoke-report`, so smoke reports show active,
  completed, and failed HSL startup replay state from existing
  `hsl.replay.*` events.
- Added structured `risk.entry_cooldown_delta_anchored` events when live
  entry cooldown is anchored from an exchange position-size increase, including
  cases where the legacy text warning is throttled.
- Updated the canonical v8 trailing-martingale default config profile, including
  the 41-coin universe, per-coin HSL signal mode, refreshed optimizer
  scoring/limits/bounds, `bot.long.risk.n_positions = 5`, and
  `entry.ema_gate_mode = "all"` for default-reliant configs.
- Added `--tag` filtering to `passivbot tool live-event-query`, so operator
  event, timeline, trace-summary, order-trace, and cycle-trace reports can be
  scoped by structured live-event tags.
- Corrected `passivbot tool live-performance-report` `snapshot_to_rust`
  correlation so planning snapshot epochs are no longer mistaken for live
  cycle IDs; legacy snapshot events now use the latest preceding snapshot in
  the same bot/restart scope and expose match counters.
- Added `operation_durations` summaries to
  `passivbot tool live-performance-report`, collating existing startup, cycle,
  state-refresh, remote-call, HSL replay, cache, decision-boundary,
  input-staleness, execution, and shutdown timing groups into one bounded
  trading-impact-ranked table without adding new live events or exchange calls.
- Added `forager_ema_readiness` summaries to
  `passivbot tool live-performance-report`, deriving bounded forager selection,
  forager feature-unavailable, EMA unavailable, and EMA fallback evidence from
  existing events without exposing raw EMA errors, top-score payloads, account
  values, or cache paths.
- Added `cache_warmup` summaries to
  `passivbot tool live-performance-report`, deriving bounded warm-cache reuse,
  cold-path, candle cache load, and candle cache flush evidence from existing
  cache events without exposing raw cache paths or payloads.
- Added `hsl_replay_profile` summaries to
  `passivbot tool live-performance-report`, deriving bounded HSL replay
  work/progress and startup-blocking timing context from existing
  `hsl.replay.*` events.
- Added snapshot surface and market-snapshot age breakdowns to
  `passivbot tool live-performance-report`, using bounded metadata from
  existing `snapshot.built` events without exposing market prices or raw
  payloads.
- Added `execution_timing` summaries to
  `passivbot tool live-performance-report`, deriving bounded exchange-action
  latency groups from existing order-wave, create/cancel, and confirmation
  events without exposing raw order payloads.
- Added `shutdown_latency` summaries to
  `passivbot tool live-performance-report`, projecting existing lifecycle
  shutdown events into per-stage and total shutdown timing groups without
  copying shutdown error text.
- Added `resource_pressure` summaries to
  `passivbot tool live-performance-report`, projecting whitelisted
  `health.summary` process and event-pipeline fields with count, min, mean,
  median, p95, max, and latest values without raw account or financial
  payloads.
- Added `exchange_config_refresh` summaries and elapsed timing groups to
  `passivbot tool live-performance-report`, projecting existing structured
  refresh success/failure events without copying raw exchange error text or
  making new exchange calls.
- Exchange-config refresh summaries in `live-smoke-report` and
  `live-performance-report` now distinguish historical failures from each
  bot's latest status and count recovered bots after a later successful refresh.
- Improved cold `passivbot backtest` materialization by batching legacy OHLCV
  imports by month, vectorizing chunk writes, staging HLCV cache writes with
  rollback on publish failure, and honoring Ctrl+C between expensive
  materializer/cache stages.
- Added explicit hard-failure and attention source breakdowns to
  `passivbot tool live-smoke-report`, so red or attention smokes identify
  monitor parse errors, invalid rows, structured events, log matches, and
  process liveness contributions without changing verdict logic.
- Added risk/HSL log-match counters to `passivbot tool live-smoke-report`, so
  CRITICAL risk-state log lines can be distinguished from non-risk hard log
  matches without changing smoke verdict logic.
- Added event-pipeline health summaries to
  `passivbot tool live-smoke-report`, projecting existing `health.summary`
  queue/drop/sink-error counters into full, summary, and brief reports.
- Added bounded staged-readiness health summaries to
  `passivbot tool live-smoke-report`, projecting existing staged
  `cycle.degraded` events into latest missing/invalid surface counts and
  completed-candle mismatch evidence.
- Added bounded EMA readiness health summaries to
  `passivbot tool live-smoke-report`, projecting existing `ema.unavailable`
  events into latest candidate/unavailable counts plus reason/error evidence.
- Added no-extra-call `exchange_surface_health` summaries to
  `passivbot tool ticker-endpoint-probe`, interpreting already-recorded endpoint
  outcomes into exchange/user-level notes for open-orders fallback, time-sync
  support, fill-history pagination, and OHLCV tail shape.
- Added no-extra-call endpoint latency health summaries to
  `passivbot tool ticker-endpoint-probe`, derived from existing probe outcomes.
- Added opt-in bounded fill-history pagination sampling to
  `passivbot tool ticker-endpoint-probe` via `--fill-history-pages`, while
  preserving the default single-call `fetch_my_trades(first symbol)` behavior.
- Added no-extra-call rate-limit pressure estimates to
  `passivbot tool ticker-endpoint-probe`, derived from existing probe outcomes
  and CCXT rate-limit metadata.
- Added no-extra-call fill-history sample health summaries to
  `passivbot tool ticker-endpoint-probe`, derived from the existing
  `fetch_my_trades(first symbol)` probe result without raw trade/order ids.
- Added no-extra-call 1m candle freshness health summaries to
  `passivbot tool ticker-endpoint-probe`, derived from the existing OHLCV tail
  probe results.
- Added read-only `fetch_time` clock-skew health summaries to
  `passivbot tool ticker-endpoint-probe`, with `--skip-time-sync` for operators
  who want to omit the extra time-sync call.
- Added process-signal safety guidance to
  `passivbot tool live-restart-smoke-plan`, warning future restart automation
  away from broad `pkill -f`/`pgrep -f` live-bot matches and toward exact tmux
  panes or exact canonical process rows.
- Added report-only startup phase budget projections to
  `passivbot tool live-smoke-report`, comparing latest startup timings with
  prior local p95 baselines from existing monitor events.
- Hardened forager active-symbol EMA readiness by allowing required
  qv/log-range ranking features to carry forward bounded cached real-candle EMA
  values for active/normal symbols during fill handoff.
- Added optional `--compare` diff reporting to
  `passivbot tool live-config-preflight` for local, read-only HSL, universe,
  forager, identity, and cache-setting changes between two configs.
- Added config-only cache readiness/root-hint reporting to
  `passivbot tool live-config-preflight`, including derived compare-mode
  readiness deltas without scanning cache artifacts or enforcing startup
  policy.
- Added report-only warm-cache readiness evidence to
  `passivbot tool cache-integrity-doctor`, derived from already-scanned local
  candle, fill, and HSL/risk cache metadata.
- Added interior/boundary candle gap summaries to
  `passivbot tool cache-integrity-doctor` and its report-only warm-cache
  readiness projection, clarifying leading missing rows and trailing shortfall
  gaps without repair or startup enforcement.
- Added fill-cache and HSL/risk-state metadata summaries to
  `passivbot tool cache-integrity-doctor`, including local fill
  `pnl_contract` compatibility counts and coverage timestamps.
- Hardened recent live-ops tooling and debug-profile diagnostics by redacting
  shareable path fields consistently, keeping Rust debug sample construction
  best-effort, and scoping EMA debug enrichment to the `ema` profile only.
- Hardened read-only live-ops tools so `live-config-preflight` and
  `hsl-startup-preview` resolve both grouped and flat bot-side config keys, and
  HSL preview output keeps allowlisted event details scalar-only.
- Added a `fills` live-event debug profile with bounded fill refresh and fill
  ingestion shape metadata, without raw fill/source payloads or default console
  changes.
- Added an `hsl` live-event debug profile with bounded HSL event key, metric
  key, and latch/cooldown state-shape metadata, without changing default HSL
  events, console output, or trading behavior.
- Added an `execution` live-event debug profile with bounded order-wave,
  order-write, and confirmation key-shape metadata, without raw order payloads
  or default console changes.
- Added v2 candle coverage windows and suspicious interior gap samples to
  `passivbot tool cache-integrity-doctor`, derived only from local `.valid.npy`
  cache artifacts.
- Added `passivbot tool live-restart-smoke-plan` for read-only dry-run restart
  smoke planning from a tmuxp-style supervisor config, with explicit
  non-execution metadata and rejected execution flags.
- Added `passivbot tool hsl-startup-preview` for read-only offline HSL
  startup previews from config and local monitor events, with explicit
  unavailable fields for current drawdown and panic-order prediction.
- Added `logging.live_event_debug_profiles` and
  `PASSIVBOT_LIVE_EVENT_DEBUG_PROFILES` for opt-in structured live-event
  enrichment, starting with bounded Rust orchestrator input/output samples.
- Added the `ema` live-event debug profile, which enriches structured
  `ema.unavailable` events with bounded parsed readiness detail without
  changing console output or trading behavior.
- Added the `remote_calls` live-event debug profile, which enriches structured
  remote-call events with bounded payload-shape and correlation details without
  adding raw payloads or console output.
- Added the `candles` live-event debug profile enrichment for candle tail and
  disk-coverage events, exposing bounded key-shape and timing/counter details
  without raw candle payloads or console output.
- Added `passivbot tool live-config-preflight` for read-only offline summaries
  of risk-relevant live config facts before startup.
- Added shutdown-event summaries to `passivbot tool live-smoke-report`, including
  `bot.stopping`, shutdown stage, and `bot.stopped` events in full, summary, and
  brief reports.
- Added structured `exchange.time_sync` live events for CCXT timestamp/nonce
  recovery diagnostics without changing recovery behavior or console volume.
- Added structured `fills.refresh_summary` startup cache-ready events for fill
  history cache load diagnostics without adding console noise.
- Added `passivbot tool live-smoke-report --brief` for top-level VPS smoke
  counters without event groups or log match details.
- Added periodic console status lines for coin-mode HSL positions, including
  distance to RED, drawdown, slot budget, realized PnL peak, and unrealized PnL.
- Added `passivbot tool live-smoke-report --summary` for concise smoke evidence
  that keeps high-signal process, log, problem-event, risk, repository, and
  remote-call health fields without emitting the full verbose report.
- Added account-critical remote-call health summaries to
  `passivbot tool live-smoke-report`, isolating balance, position, and
  open-order endpoint health from broader candle/fill traffic.
- Added top-level success, failure, and throttle totals to remote-call health
  summaries in `passivbot tool live-smoke-report`.
- Added remote-call health rollups to `passivbot tool live-smoke-report`,
  grouping successes, failures, throttles, latency, and affected symbols by
  bot/component/kind/surface.
- Added remote-call elapsed-time summaries to `passivbot tool live-smoke-report`
  so slow exchange/API calls can be inspected even when they eventually succeed.
- Added repository branch/head metadata to `passivbot tool live-smoke-report`
  so VPS smoke evidence records the deployed code revision without counting
  local untracked artifacts as dirty.
- Added grouped problem-event summaries to `passivbot tool live-smoke-report`
  so repeated structured degradation can be inspected by bot, event type,
  reason, and hard/non-hard status without reading every event sample.
- Changed `passivbot tool live-smoke-report --log-window-unparsed-policy drop`
  to skip contextless unparsed log lines inside time-windowed scans, avoiding
  stale traceback matches when the tail starts in the middle of an old
  traceback.
- Added structured `state.refresh_timing` and `state.refresh_progress` live
  events for staged authoritative refresh timing/progress diagnostics, with
  bounded smoke-report context for slow pending refresh surfaces.
- Added live-event trace summary and order-trace sections to
  `passivbot tool live-incident-bundle` event reports, with
  `--no-trace-report` for compact bundles.
- Added `passivbot tool cache-integrity-doctor` for read-only local cache smoke
  reports covering root presence, file counts/sizes, and empty or corrupt
  JSON/NDJSON/NPY artifacts.
- Improved `passivbot backtest --help-all` descriptions for high-impact
  runtime/config overrides, including plot groups, suite aggregation,
  HLCV dataset replay modes, HSL modes, and TWEL/WEL policy flags.
- Added `passivbot tool live-event-query --cycle-trace` for offline cycle
  reconstruction grouped by cycle id, including bounded timeline samples,
  aggregate event summaries, and nested order traces.
- Added `passivbot tool live-event-query --order-trace` for offline order
  lifecycle reconstruction grouped by order wave and action ids.
- Added startup phase timing baselines to `passivbot tool live-smoke-report`,
  showing latest phase timings with rolling median/p95 context from local
  monitor events.
- Added `passivbot tool live-event-query --trace-summary` for compact aggregate
  summaries of matched live event traces, including event types, statuses,
  reason codes, ids, symbols, and order-wave coverage.
- Improved event-projected live console summaries for cycle/order execution
  events, including compact wave, order, confirmation, and Rust planning
  details without increasing console event volume.
- Added structured `health.summary` live events for periodic health and
  resource summaries without adding console noise.
- Added process/system/event-pipeline resource-pressure fields to structured
  `health.summary` events, including load average, open file count, queue depth,
  event drops, and sink error counters when available.
- Added `passivbot tool live-incident-bundle` for collecting local monitor
  events, smoke summaries, redacted log excerpts, monitor snapshots, config
  hashes, runtime metadata, and bounded event segments into a tarball.
- Added `passivbot tool live-event-query` filters and timeline ids for bot id,
  snapshot id, plan id, action id, and remote call group id so operators can
  trace non-cycle live event scopes.
- Added `passivbot tool live-smoke-report` for local smoke-test summaries from
  monitor event NDJSON and recent text logs.
- Added `passivbot tool live-event-query` filters for order wave id, remote
  call id, symbol, position side, reason code, and status, plus optional
  timeline rows for matched structured live events.
- Added structured `cache.load.completed` live events for candle disk-cache load
  summaries.
- Throttled repeated `cache.load.completed` live events per symbol/timeframe and
  added `suppressed_count` so warmup/HSL replay does not flood monitor storage.
- Added throttled structured `cache.flush.completed` live events for candle
  disk-cache write summaries.
- Added structured `risk.mode_changed` live events for HSL runtime forced-mode
  changes such as panic, graceful-stop, tp-only, and clear transitions.
- Added off-console structured `unstuck.status` and `unstuck.selection` live
  events alongside existing `[unstuck]` logs, and included them in
  `live-smoke-report` risk-event summaries.
- Added structured `hsl.red_triggered` live events for HSL stop finalization
  paths that reconstruct or finalize RED state without a fresh threshold-crossing
  sample.
- Added structured `bot.startup_timing` live events for startup phase timing
  diagnostics.
- Added structured `cache.warmup_decision` live events for candle warmup cache
  reuse/cold-path summaries.
- Added `passivbot tool live-event-query --event-type`/`--kind` filters for
  inspecting specific structured live events without grepping monitor files.
- Added structured `candle.tail_projected` live events for open-tail EMA
  projection decisions, preserving per-symbol candle-tail context without
  default console noise.
- Added structured `candle.coverage_checked` live events for required candle
  disk-coverage audits, including bounded missing-span summaries.
- Added structured `fills.refresh_summary` live events for fill/PnL refresh
  timing, coverage, retry, and failure summaries without exposing raw fill ids.
- Reduced default console/file noise for candidate-only forager EMA and
  open-tail projection diagnostics; detailed per-symbol internals remain in
  structured/debug events while active-symbol failures still fail loudly.
- Changed `passivbot tool live-event-query` directory scans to inspect
  `current.ndjson` segments by default; use `--include-rotated` for full
  rotated history validation.
- Added `live.limit_order_create_max_market_dist_pct` with a default of `0.8`
  so live skips limit-order creations far outside fresh market price bands
  instead of repeatedly submitting exchange-invalid deep orders.
- Added `passivbot tool live-event-query` to validate monitor event NDJSON and
  reconstruct one live event chain by `cycle_id`.
- Added staged live shutdown progress events/logs, made candle fetch-lock waits
  abort promptly once shutdown is requested, and shortened the post-cancel
  background execution-loop grace from 5s to 1s.
- Fixed Bitget UTA / Elite close-order placement by omitting the one-way-only
  `reduceOnly` flag from hedge-mode v3 orders that already send `posSide`.
- Fixed Bitget UTA / Elite open-order normalization so hedge-mode close orders
  keep their exchange-reported `side` instead of being misread as entries.
- Fixed Rust extension freshness detection for Python abi3 builds so
  `passivbot_rust.abi3.so` artifacts are discovered, source-stamped, and reused
  instead of triggering repeated rebuilds followed by stale-extension failures.
- Fixed v8 backtests/optimizer runs so candidates with depleted raw wallet
  balance terminate through the normal liquidation path and emit incomplete
  `backtest_completion_ratio` metrics instead of crashing coin-HSL slot-budget
  evaluation.
- Implemented the v8 TWEL policy contract: TWEL entry gating is now controlled
  separately from TWEL auto-reduce, entry gating uses the capped thresholded
  portfolio cap, and TWEL auto-reduce supports `reduce_overweight` and
  `reduce_portfolio` policies while remaining subject to the realized-loss gate.
  Manual and panic exposure now counts toward same-side TWEL measurement while
  remaining excluded from TWEL auto-reduce candidate selection.
- Fixed live forager EMA readiness for flat approved-universe and transient
  forager-selected symbols: missing close/required EMA data now marks the flat
  symbol nontradable for that planning cycle instead of restarting the execution
  loop, while explicit normal symbols and held/open-order symbols remain
  fail-loud.
- Fixed two live restart/minute-boundary edge cases: required 1m log-range EMA
  loads now retry bounded open-tail projection when a fresh one-candle tail
  appears after projection precompute without clearing candidate-only forager
  qv/log-range maps to `None`, and coin-HSL balance/equity replay now emits
  explicit zero coin-UPnL for replay-proven flat symbols with realized history.
- Hardened live forager promotion readiness: newly selected normal forager
  symbols now get targeted candle warmup before normal order planning, and
  missing required forager ranking EMAs still fail loudly for active/normal
  symbols instead of silently making them nontradable.
- Fixed live HSL restart replay so historical drawdown threshold crossings no
  longer create a fresh RED panic after recovery; startup now panics only when
  current drawdown is RED or when exchange-derived panic/cooldown markers
  reconstruct an active prior HSL stop.
- Hardened v8 live startup after overnight VPS probes: deterministic coin-HSL
  validation errors stop as terminal startup failures instead of restart loops,
  stale candle fetch locks now include owner diagnostics and local hold-timeout
  warnings, partial fill-history gap repairs persist correctly, true secondary
  forager symbols with unavailable required EMA inputs are marked nontradable
  until fresh data is available, active/normal EMA inputs remain fail-loud, and
  Gateio history replay uses single-fetch concurrency by default.
- Hardened v8 live restart behavior by clearing successfully retried empty
  fill-history gaps, failing loudly on ambiguous coin-HSL carry-in replay,
  avoiding duplicate coin-HSL startup replay, keeping active/normal forager
  EMA inputs fail-loud, and summarizing close-EMA fallbacks.
- Reduced v8 live startup noise and CPU pressure by summarizing flat forager
  candidate EMA readiness failures, optimizing coin-HSL restart replay, adding
  coin-HSL replay progress logs, and suppressing known websocket timeout futures.
- Reduced live Kucoin fill-history churn by keeping old synthetic PnL records out of
  routine/latest repair windows, and made flat forager candidates with unavailable
  required EMA volatility inputs non-tradable for that planning cycle instead of
  restarting the execution loop.
- Fixed v8 live fill-history startup/restart behavior so unproven
  `pnls_max_lookback_days` coverage triggers a blocking lookback refresh and
  retry/defer instead of sending neutral PnL inputs or repeatedly restarting the
  execution loop.
- Reduced repeated live fill-history repair work when coverage remains blocked
  by the same unresolved gap, and made live execution-loop retry delays respond
  promptly to shutdown.
- Hardened live candle EMA inputs by filtering invalid OHLCV rows at ingestion and
  preventing a leading non-finite candle sample from poisoning log-range EMAs.
- Added `strategy_eq_underwater_pct_mean` and `strategy_eq_underwater_pct_median`
  backtest metrics for average and median daily-worst strategy-equity drawdown.
- Added `bot.<side>.strategy.trailing_martingale.entry.ema_gate_mode` with
  `disabled`, `all`, `initial`, and `reentry` modes for controlling which entry
  orders are EMA-gated. The fixed enum is not optimized; one-way flat
  long-vs-short tie-breaking still requires EMA bands even when emitted entry
  EMA gating is disabled.
- Added `bot.<side>.unstuck.ema_gating_enabled` as a fixed auto-unstuck toggle.
  When false, auto-unstuck skips the EMA trigger while keeping loss allowance,
  exposure threshold, and sizing checks intact.
- Changed the v8 default backtest candle interval to 1 minute and added
  `bot.<side>.risk.we_excess_allowance_mode`. V8 defaults to bounded excess
  allowance; migrated v7 trailing-grid configs also force v7-absent entry
  cooldowns to `0.0`, warn when v7 raw excess allowance would be clamped, and
  report inserted v8 defaults for review.
- Coin overrides can now set `bot.<side>.unstuck.loss_allowance_pct`. When an
  overridden coin+side is selected for auto-unstucking, Rust uses that percentage
  in the existing account-wide allowance formula while preserving the one-position
  global unstuck selection behavior.
- Added Bitget UTA / Elite copy-trading account support with v3 API routing for
  balance, orders, and fill-event history while keeping classic Bitget accounts
  on the existing v2/mix paths.
- Fixed Hyperliquid balance on unified/portfolio-margin accounts. The unified
  `total[USDC]` payload is the cross-margined account *equity* (it already
  includes perp unrealized PnL for core and every HIP-3 dex), but Passivbot was
  using it directly as `balance`, then recomputing `equity = balance + uPNL` —
  double-counting unrealized PnL. Balance now subtracts the exchange-reported
  uPNL across all perp positions (core + HIP-3), matching the non-unified path
  and the Passivbot `balance = equity - uPNL` contract. Missing/invalid uPNL on
  a counted position hard-fails rather than defaulting.
- Added `backtest.market_settings` overrides for historical/rebranded market metadata, including
  exchange-specific overrides before Rust backtests receive market parameters; backtests now warn
  and default missing `c_mult` to 1.0 instead of hard-failing.
- Fixed live `[pos]` logging so short position size increases are labeled as
  `added` and short size decreases as `reduced`, matching exposure magnitude
  instead of signed numeric ordering.
- Fixed live ignored-coin handling so ignored symbols are sent to the Rust
  orchestrator as `graceful_stop`, preventing new initial entries after a
  previously open ignored position becomes fully flat.
- Added a v8 TWEL/total exposure enforcer policy-contract plan for the future
  portfolio governor redesign, based on the known v7 threshold/refill behavior
  but without changing current v8 runtime behavior.
- Hardened v8 live-safety review follow-ups: ambiguous order-create responses are
  remembered before retry, protective panic bypasses stale normal-mode filters
  while requiring fresh account-critical balance/position/order state, PnL risk
  gates require explicit fill-history coverage including coin HSL, Bitget keeps
  multiple fills per order, and OKX net-mode accounts fail loudly.
- Added optimizer polish bounds via `--polish-pct`/`--polish-bounds-pct`, which narrows
  existing optimize bounds around the current config values while preserving positive steps.
  `--polish-bounds-mode` can now choose the default clamped behavior, allow tunable
  polished bounds to escape the original bounds, or expand fixed bounds too.
- Fixed Pareto-member replay drift when a reusable HLCV cache contains more warmup than
  the selected config's own indicators require. Backtests now preserve the optimizer's
  bounds-aware warmup window and requested-start trade floor, so replaying an optimizer
  Pareto JSON matches its recorded metrics when the same dataset is used.
- Hardened v8 audit follow-ups: live HSL cooldowns now reset from flat-confirmed
  panic fills, suite metric medians are real/fail-loud, malformed foreign
  client-order ids decode to `unknown`, partial OHLCV fetches no longer bless
  stale gaps/chunk rows, live realized-loss gate zero values and fee metadata are
  preserved, trailing-anchor-unavailable symbols keep existing orders untouched,
  and unsupported live fill-event exchanges now fail with an explicit startup error.
- Fixed v8 backtests so delisted open positions are realized at the last valid candle, and
  next-candle close-ladder peeking expands recursive close grids when any ladder rung can fill.
- Fixed live v8 trailing state handling so missing fill anchors or candle failures preserve
  the last known trailing bundle and mark affected symbols non-tradable for the planning cycle.
- Tightened optimizer fail-loud behavior: non-finite scenario metrics now invalidate the
  candidate instead of scoring as zero, median limit stats are emitted, malformed
  `optimize.limits` fail config loading, and fatal optimizer exceptions exit non-zero.
- Fixed fill-event attribution edge cases: Bitget hedge-mode bare close fills now map
  buy closes to shorts and sell closes to longs, fill normalization no longer falls back
  to raw client ids or long-side defaults on helper import failures, and Bybit refreshes
  avoid double-counting overlapping coalesced execution ids.
- Tightened OHLCV fetch failure handling so exhausted CCXT retries now fail instead of
  masquerading as an empty page that can persist a false trailing-unavailable gap.
- Fixed live HSL no-restart latching to preserve the persistent stop-episode peak
  across auto-restart cooldowns and restart history replay, matching v8 backtest behavior.
- Tightened Bitget fill normalization so ambiguous side/position-side payloads fail
  loudly instead of defaulting fills to the long side.
- Backtests now use exchange-derived per-coin maker/taker fees by default, while
  `backtest.maker_fee_override` and `backtest.taker_fee_override` remain explicit
  global overrides and are exposed as visible backtest/optimize CLI flags.
- Suite backtests and optimizer suites now reject asymmetric per-side approved/ignored
  coin lists instead of silently converting them to a long/short union.
- Live execution now skips both order cancellations and creations while the raw wallet
  balance is below the configured threshold, avoiding entry-grid cancellation from a
  transient near-zero balance snapshot.
- Live order reconciliation now blocks a symbol and requests a full account refresh
  when an open order snapshot is malformed, instead of dropping the bad actual order
  and creating a duplicate.
- Rust live/backtest orchestration now rejects missing or invalid exchange metadata
  and requires the realized-loss gate parameter instead of accepting neutral serde/PyO3
  defaults.
- Exchange configuration and test doubles now fail loudly on unsafe setup gaps:
  Binance/Bitget/KuCoin hedge-mode failures propagate, KuCoin order side inference
  prefers explicit hedge-side payloads, custom endpoint override errors raise, and
  the fake exchange rejects invalid reduce-only orders instead of silently clipping them.
- OHLCV cache integrity handling now retries expired persistent gaps after the documented
  seven-day horizon, avoids stealing active fetch locks by unlinking lock files, serializes
  v2 chunk writes with per-chunk locks, and no longer wipes corrupt chunks before a remote
  repair succeeds.
- Backtest HLCV preparation now preserves real-row validity through source-dir/direct fetches,
  dataset overrides, and archive day imports, preventing edge-filled listing/delisting gaps
  from becoming tradable candles.
- Changed optimizer candidate canonicalization so disabled trailing-martingale close
  retracement params collapse to bounded canonical values before evaluation, duplicate
  detection, and Pareto/result persistence.
- Fixed suite backtests so scenario data preparation always includes the base
  `live.approved_coins` universe even when other scenarios define explicit
  coin subsets, and so `coin_overrides.<coin>.live.forced_mode_<side>=normal`
  is carried into Rust backtests as a forced normal active slot.
- Tightened fail-loud handling for live cancellations, current fill-event caches, and
  single-exchange HLCV preparation: unexpected cancel failures now propagate through
  restart/error handling, unreadable current fill-cache day files fail cache loading, and
  per-coin HLCV fetch errors no longer silently shrink the requested backtest universe.
- Added HSL `coin` signal mode, which tracks per-coin realized drawdown plus current UPnL
  against the configured slot budget and panic-closes only the affected `coin+pside`. Live
  uses configured `n_positions`; backtests use configured `n_positions` in fixed-WEL mode and
  the effective tradability-aware denominator when `dynamic_wel_by_tradability=true`.
- Hardened HSL `coin` restart reconstruction and backtest artifacts: live replay now restores
  active RED panic state from per-coin history, and coin-mode backtests emit side strategy-equity
  and drawdown series with one sample per bar.
- Fixed backtest HSL setup so enabling HSL on one side no longer implicitly enables the disabled
  opposite side through the common HSL config.
- Hardened live coin-HSL restart replay so open positions and panic/cooldown history require
  exchange-derived per-coin timeline PnL, panic-flatten markers are reconstructed per coin, and
  active cooldown intervention/residue state survives restart.
- Exposed `live.hsl_signal_mode` on the backtest/optimize CLI as `--hsl-signal-mode`,
  so HSL signal mode can be changed without editing the config file.
- Added HSL backtest metrics for per-event panic-close realized-loss drawdown severity:
  min, mean, and max loss as a fraction of equity before each panic-close episode.
- Reduced suite-optimizer seed-evaluation memory pressure by passing lazy-sliced coin
  columns to Rust as active indices instead of materializing per-worker HLCV coin-subset
  copies.
- Fixed live Hyperliquid `xyz:*` stock-perp EMA reads during off-hours/no-trade
  tails by allowing stock-perp-only flat zero-volume tail candles from the last
  real close, while preserving fail-loud behavior when no real candle seed exists.
- Tightened optimizer starting-config semantics: seed and fine-tune anchor values outside
  `optimize.bounds` are clamped with aggregated source/key logging, while base-config runtime
  policy fields such as HSL/unstuck boolean toggles now win over anchor configs.
- Added a Metric/Metric Correlations table to `passivbot tool pareto-analyze`,
  limited to metrics already shown in Metric Distributions, and wrote the full
  selected metric-correlation set to `metric_correlations.csv` when using
  `--output-dir`.
- Changed pymoo NSGA-III `population_size: null` to use a default population
  budget of `500` while auto-selecting the finest compatible reference-direction
  grid, so adding objectives no longer drops the per-generation population
  because of Das-Dennis grid jumps.
- Added `passivbot tool ohlcvs-doctor` to audit v2 OHLCV chunk caches and
  rebuild `caches/ohlcvs/catalog.sqlite` metadata from copied `data/` chunks.
- Capped loss/profit-ratio analysis metrics at a finite value for losing-only
  backtests while keeping no-PnL runs neutral, preventing optimizer scoring on
  `loss_profit_ratio` from failing after JSON/Python metric aggregation.
- Capped `risk_we_excess_allowance_pct` by the side's `total_wallet_exposure_limit`
  before per-position sizing, WEL enforcement, unstuck, threshold weighting, and
  min-effective-cost projections use it, so `n_positions = 1` no longer allows
  per-symbol exposure above TWEL through excess allowance.
- Changed v8 optimizer fine-tuning so combining `--fine-tune-params` with `--start`
  treats the starting configs as fixed-parameter anchors, letting one run tune selected
  params across multiple Pareto candidates while preserving plain `--start` as seed-only.
- Canonicalized live fill-event accounting: cached fills now store gross `pnl`,
  signed quote-currency `fee_paid`, fee-quality metadata, and a
  `gross_pnl_quote_fee_best_effort_v2` cache contract. Non-quote fees are
  converted when a fresh ticker is available, otherwise estimated from reported
  fee rates or `live.fee_pct_fallback`; every fill is sanity-checked against
  `live.fee_pct_sanity_abs_max`.
- Fee-policy warnings now deduplicate repeated overlapping-refresh examples
  and include the original rejected fee ratio/source when sanity replacement
  uses `live.fee_pct_fallback`.
- Live realized-loss gates, unstuck allowances, fill health summaries, and
  backtest rolling realized-PnL risk windows now use net realized PnL
  (`pnl + fee_paid`) consistently. KuCoin positions-history net cycle PnL is
  converted back to gross close-fill PnL before reconciliation, and
  legacy/missing-contract caches are repaired when safe or quarantined and
  rebuilt automatically from exchange fills on startup.
- Fixed live bots so non-shutdown `asyncio.CancelledError` failures from CCXT
  account-state or candle fetches are logged, counted, and routed through the
  existing restart/backoff path instead of silently exiting without countdown.
- Fixed live orchestrator order calculation so live bots no longer require
  `backtest.market_order_slippage_pct`; backtest-only market slippage remains
  confined to backtest simulation.
- Backtest and optimizer runs now automatically clean stale `caches/ohlcvs/materialized/`
  scratch payloads while preserving materialized directories locked by active processes.
- `live.custom_endpoints_path` is now part of the canonical config schema, so normalized
  live configs preserve endpoint override files instead of dropping the documented setting.
- Updated user-facing docs for current CLI logging flags, custom endpoint setup,
  backtest exchange naming, suite exchange expansion, uncovered tool commands, and
  current Forager/indicator wording.
- Changed the v8 strategy runtime to use Rust-owned `trailing_martingale` and `ema_anchor`
  strategy parameters end-to-end, with no production fallback bridge from removed v7
  `trailing_grid` fields.
- Added deprecated v8 compatibility strategy kind `trailing_grid_v7` plus
  `passivbot tool migrate-config-v7` for explicitly converting v7 trailing-grid configs into
  canonical v8 shape without reinterpreting them as `trailing_martingale`.
- Fixed live v8 EMA warmup sizing to fail loudly on malformed strategy/forager span values
  instead of silently shrinking the warmup window and risking missing orchestrator EMA inputs.
- Hardened `trailing_martingale` close recursion against non-finite close prices before
  sorting recursive close ladders.
- Updated the canonical v8 schema defaults and mirrored example config to the new
  `trailing_martingale` long-only `n_positions = 4` profile at
  `configs/examples/default_trailing_martingale_long.json`.
- Fixed Hyperliquid `xyz:*` stock-perp backtest/optimizer startup so explicit
  `backtest.ohlcv_source_dir` data can use the direct source-dir preparation path when
  strict local v2 materialization is unavailable.
- Added optimizer `--resume` checkpoint recovery safeguards: resume now requires a
  readable checkpoint plus prior `all_results.bin` metadata, rejects changed optimizer
  search domains before appending results, and exits non-zero on fatal optimizer errors.
- Changed explicit `backtest.ohlcv_source_dir` backtest/optimizer runs to read that
  caller-managed OHLCV tree directly instead of first importing it into PB7's v2 raw
  `caches/ohlcvs` store; the final prepared HLCV cache is still written normally.

## v7.12.0 - 2026-05-27

- Changed backtest/optimizer HLCV preparation to treat normal market availability limits as coverage metadata: late coin starts and unavailable tails are logged and persisted in artifacts instead of aborting the whole run; large internal gaps are repaired or excluded from the tradable window so synthetic spans do not become tradable. Corruption, malformed candles, missing BTC benchmark data, and no tradable candles still fail loudly.
- Final `caches/hlcvs_data/` caches now require valid manifests and old manifest-less final caches rebuild by default; explicit override datasets require valid manifests/checksums.
- Added per-coin HLCV coverage metadata to materialized datasets, including requested range, valid start/end, leading/trailing missing minutes, internal gap counts/windows, and synthetic fill count/source.
- Capped omega-ratio analysis metrics at a finite value when a backtest has positive returns with no losing days, and reports flat/no-movement windows as `0.0`, preventing optimizer scoring metrics from disappearing during JSON/Python aggregation.
- The `v8` branch is versioned as the next major release, `v8.0.0`.
- Increased the pymoo NSGA3 auto reference-direction cap from `330` to `500`, giving 9-objective auto-population optimizer runs `495` reference directions instead of `165`.
- Fixed v8 strategy min-effective-cost gating so live and backtest use the active strategy's initial sizing parameter instead of legacy flat `BotParams.entry_initial_qty_pct`.
- Fixed flat shared bot keys to override grouped defaults during config canonicalization, and changed flat strategy coin overrides to fail loudly instead of being silently discarded.
- Added a live-only entry cooldown guard that can anchor `entry_cooldown_minutes` from exchange-observed position increases when fill-event data is temporarily delayed.
- Fixed optimizer/backtest HLCV universe preparation for canonical v8 grouped bot config, so side enablement reads `bot.<side>.risk.total_wallet_exposure_limit` and `bot.<side>.risk.n_positions` without requiring runtime flat aliases.
- Fixed strict v2 HLCV materialization so a leading invalid prefix is accepted as pre-inception when the first valid candle matches authoritative first-timestamp metadata, even if an older persistent gap starts inside that prefix.
- Fixed strict v2 HLCV gap cleanup so overlapping persistent pre-inception records no longer crash materialization with a SQLite unique-constraint error while normalizing authoritative first-candle boundaries.
- Fixed suite HLCV preparation so individual exchange datasets use the date windows of the scenarios that consume them instead of inheriting the global combined-suite window.
- Fixed `position_held_*` and `position_unchanged_*` backtest metrics so still-open positions are measured through the backtest end timestamp instead of stopping at the last fill.
- Changed optimizer `fixed_params` and `--fine_tune_params` to v8 dotted config-path selectors, with path-prefix matching such as `long.strategy` for `bot.long.strategy.<active_strategy>.*` and sorted multi-line logs showing each selector expansion in compact dotted form.
- Extended optimizer `fixed_params` and `--fine_tune_params` selectors to match config-path suffixes, so leaf selectors such as `we_excess_allowance_pct` expand to all matching long/short bounds while still avoiding partial-substring matches.
- Added fill-activity backtest analysis metrics covering fill counts, per-day rates, long/short and entry/close splits, no-fill gap durations, slot-normalized activity, active fill days, analysis duration, active symbols, and top-symbol fill concentration.
- Fixed `passivbot tool pareto -o/--objectives` so stored fill-activity metrics such as `fills_gap_p95_hours` can be used for candidate selection even when they were not part of the optimizer run's original `optimize.scoring`.
- Added `passivbot tool pareto-compress` for selecting a compact, non-destructive representative subset from a Pareto front, with optional copied JSON output and a selection manifest. When writing to a non-empty output directory, the tool now leaves unrelated files in place and overwrites only selected output filenames plus `selection.json`.
- Changed optimizer scoring and limit handling to fail loudly when a configured metric is absent from backtest analysis instead of silently treating it as zero or no violation.
- Restored `backtest_completion_ratio` in backtest analysis and optimizer suite metrics so default optimizer limits can reject early-stopped backtests without failing on a missing metric.
- Replaced the v7 `trailing_grid` strategy schema with the v8 `trailing_martingale` strategy. Entries and closes now use unified threshold/retracement parameters with 1h/1m volatility scaling; entries also support wallet-exposure scaling, while closes support additive wallet-exposure threshold shifts for recursive reduce ladders.
- Bumped the canonical config schema to `v8.0.0`, added shared dynamic distance multiplier logic for `trailing_martingale` and `ema_anchor`, changed `ema_anchor` inventory sensitivity to signed wallet-exposure ratio, and added explicit runtime toggles for the position exposure enforcer, total exposure enforcer, and auto-unstuck.
- Renamed timeframe-specific EMA span config fields to use explicit `1m` / `1h` suffixes, including forager `volume_ema_span_1m` / `volatility_ema_span_1m`, trailing martingale `volatility_ema_span_1m` / `volatility_ema_span_1h`, and ema anchor volatility span fields.
- Changed v8 risk handling so manual-mode positions are outside bot-managed active slots and bot-scope TWEL accounting, renamed user-facing WEL/TWEL enforcer config keys to `position_exposure_enforcer_*` / `total_exposure_enforcer_*`, and gave total exposure enforcement a second reduction pass that can trim least-stuck bot-scope positions below their per-position floor when required to bring total exposure back under the configured threshold.
- Added canonical strategy-equity recovery-duration metrics: `strategy_eq_recovery_days_mean`, `strategy_eq_recovery_days_median`, `strategy_eq_recovery_days_p95`, `strategy_eq_recovery_days_p99`, `strategy_eq_recovery_days_mean_worst_5pct`, `strategy_eq_recovery_days_mean_worst_1pct`, and `strategy_eq_recovery_days_max`; `peak_recovery_days_strategy_eq` remains as a backwards-compatible alias for the max.
- Changed pymoo NSGA-II optimization so `optimize.population_size: null` now auto-resolves to `250`, avoiding startup failures when `optimize.pymoo.algorithm: "auto"` selects NSGA-II for small objective sets.
- Added backtest `entry_interval_hours_mean`, `entry_interval_hours_median`, `entry_interval_hours_p95`, `entry_interval_hours_p99`, and `entry_interval_hours_max` analysis metrics, measuring gaps between normal initial entries per coin and side.
- Fixed CCXT live startup so malformed metadata on unrelated ineligible exchange markets no longer blocks the bot, while executable symbols still fail loudly when required qty sizing metadata is missing.
- Fixed Bybit UTA live balance parsing so Passivbot uses account equity minus perpetual UPNL as raw balance instead of double-applying UPNL from collateral `usdValue` fields.
- Fixed KuCoin aggregate realized-PnL enrichment so positions-history rows are reconciled as cycle observations against reconstructed fill lifecycles only when unambiguous, preventing rapid or delayed position cycles from being assigned to the wrong close fill while ambiguous rows stay synthetic and refreshable.
- Changed staged live bounded active 1m tail gaps to project provisional no-trade EMA inputs for close, quote-volume, and log-range instead of carrying forward latest-real EMA values; projected rows and EMA values are not persisted or reused once real candles arrive.
- Live fill events now synthesize missing realized PnL from canonical fill history when exchange enrichment remains unavailable, with explicit synthetic/degraded provenance and later authoritative replacement when enriched data is fetched.
- Added exponential backoff while live account refresh is blocked by pending realized-PnL enrichment, so stale KuCoin close fills no longer trigger continuous fill-history polling while PnL-dependent logic remains blocked.
- Fixed OHLCV v2 backtest/data-download fetches so newly downloaded rows are written directly to `caches/ohlcvs` instead of repopulating deprecated `caches/ohlcv` daily shards.
- Cleaned up `passivbot tool generate-mcap-list` startup output by routing through its normal CLI entrypoint and suppressing noisy symbol-map lock maintenance warnings.
- Fixed live fill refreshes so cached close fills with pending realized PnL keep extending the incremental refresh window until exchange enrichment catches up, KuCoin positions-history enrichment uses a bounded delayed-record lookahead, and pending-PnL account refresh blocks no longer burn the generic restart budget.
- Fixed backtest/data-downloader startup when the legacy `caches/ohlcv` path is a dangling symlink after moving to the v2 `caches/ohlcvs` store.
- Increased the pymoo NSGA3 auto reference-direction cap from `330` to `500`, giving 9-objective auto-population optimizer runs `495` reference directions instead of `165`.
- Restored `backtest_completion_ratio` in backtest analysis and optimizer suite metrics so default optimizer limits can reject early-stopped backtests without failing on a missing metric.
- Changed optimizer scoring and limit handling to fail loudly when a configured metric is absent from backtest analysis instead of silently treating it as zero or no violation.
- Fixed `passivbot tool pareto -o/--objectives` so stored fill-activity metrics such as `fills_gap_p95_hours` can be used for candidate selection even when they were not part of the optimizer run's original `optimize.scoring`.
- Fixed `position_held_*` and `position_unchanged_*` backtest metrics so still-open positions are measured through the backtest end timestamp instead of stopping at the last fill.
- Added `passivbot tool pareto-analyze` and `passivbot tool pareto-compress` for inspecting Pareto-front metric/config distributions and selecting compact representative subsets with optional copied JSON output. When `pareto-compress` writes to a non-empty output directory, it leaves unrelated files in place and overwrites only selected output filenames plus `selection.json`.

## v7.11.0 - 2026-05-13

- Fixed backtests with asymmetric `approved_coins` so long-only and short-only coin lists remain side-specific, disabled sides no longer inflate HLCV data preparation, and dynamic WEL-by-tradability counts side-eligible coins separately.
- Fixed Rust extension auto-rebuild coordination so simultaneous bot startups share one compile, waiters re-check freshness after the lock, stale lock timeouts fail closed, and stale shadow artifacts are no longer stamped as current.
- Live fill events now distinguish detected fills from realized-PnL enrichment: close fills whose exchange PnL details are not yet available log `pnl=pending`, block PnL-dependent logic until enriched, and emit an enrichment log once the authoritative PnL arrives.
- Fixed TWEL auto-reduce dead zones where positions sitting at raw per-position WEL could block reductions even though `risk_twel_enforcer_threshold < 1.0` required total exposure below TWEL.
- Changed the HSL config default `live.hsl_signal_mode` to `unified`, making account-level strategy drawdown the canonical HSL signal while keeping `pside` available for side-local HSL tuning, and clarified that HSL RED waits for all positions on that side to be fully closed rather than waiting for PnL recovery.
- Added `passivbot tool merge-paretos` for combining two or more Pareto run/front directories into capped long/short starting-config sets.
- Changed optimizer `fixed_params` and `--fine_tune_params` from exact-only bounds keys to literal bounds-key selectors, with sorted multi-line logs showing each selector expansion and the resulting fixed/tunable bounds.
- Changed no-path `passivbot tool pareto` discovery to choose the lexicographically latest `optimize_results/<run>/pareto` directory containing at least one `*.json` candidate instead of using directory modified time.
- Fixed Gate.io live order creation with current CCXT/Gate.io by passing Passivbot custom ids as `clientOrderId`, letting CCXT emit Gate.io's required `t-`-prefixed order `text` while preserving the embedded Passivbot order-type marker.
- Fixed live foreign-writer detection so a bot's own freshly acknowledged orders can be recognized by exchange order id, canonical Passivbot custom id, or a strict recent order fingerprint instead of relying only on raw client-id string equality.
- Fixed OHLCV v2 planning so persistent gaps are not bypassed by sparse store bounds, and single-exchange backtest preparation no longer attempts the same v2 local path twice before falling back.
- Hyperliquid HIP-3 ticker fallback now uses dex inference from market metadata instead of relying only on CCXT `info.hip3`, and ticker probe coin resolution now accepts HIP-3 aliases such as `SP500`, `xyz:SP500`, and `XYZ-SP500`.
- Hyperliquid live startup now detects and logs account abstraction mode, treats `portfolioMargin` as unified-compatible for HIP-3/non-standard perps, limits non-unified `dexAbstraction` accounts to vanilla perps, and adds `passivbot tool hyperliquid-abstraction-probe`.
- Hyperliquid staged live state now uses one coherent positions+balance snapshot without the earlier exchange-specific HIP-3 reserve-reconciliation layer, reducing `REST`/`REST+open_orders` balance oscillation and order-size churn.
- Live candle fetching now applies the configured candle fetch delay inside `CandlestickManager` before each CCXT OHLCV call, reducing paginated startup/refresh bursts across exchanges instead of only sleeping after symbol-level refresh loops.
- Live background candle warmup now runs as lower-priority work by default, with one-symbol concurrency and minimum pacing, so broad cache catch-up is less likely to compete with account-state refreshes and order execution.
- Live fill refreshes now distinguish routine recent-fill checks from explicit account-state confirmations: routine incremental refreshes default to a narrower `live.fills_recent_overlap_minutes=10.0`, while confirmation refreshes keep `live.fills_confirmation_overlap_minutes=60.0`.
- Staged live routine fill refreshes now prefetch in a single-flight background lane after the initial fill stamp, so ordinary minute-boundary fill checks no longer block account refresh/order planning unless fills fall behind or an explicit confirmation is pending.
- Live forager INFO logs now report actual selected-set/slot changes, hysteresis replacements, and periodic heartbeats; rank-only score movement is kept at DEBUG to reduce log noise.
- Live active-candle refresh gaps that look like one-candle exchange publication lag now log at INFO with slower throttling instead of recurring WARNING lines; larger/actionable gaps still warn.
- Live initial entry creations now have an optional executor-side market-distance gate (`live.initial_entry_exec_max_market_dist_pct`, default `0.005`) to avoid posting far-from-market EMA-drifting initial orders. Blocked initial entries are visible at INFO when first blocked or when price/qty drift exceeds `live.order_match_tolerance_pct`.
- Increased the default `live.forager_score_hysteresis_pct` from `0.005` to `0.02` to reduce forager selection flip-flop observed in live multi-exchange testing.
- Tightened the default live OHLCV budget from `30` to `24` fetches/minute and increased default `live.recv_window_ms` from `5000` to `10000` to reduce public-data pressure and Binance timestamp drift rejects.
- Detailed per-symbol min-effective-cost entry blocks now log at INFO at most once per hour per symbol/side, summary counts are INFO with explicit blocked/detailed/suppressed totals, and unchanged repeated blocks are suppressed to DEBUG to keep normal logs actionable.
- Routine empty fill-refresh timing, KuCoin empty fill-history fetch chatter, and clean fast order-settlement confirmations now log at DEBUG; INFO is reserved for new fills, blocking fill confirmations, very slow fill refreshes, non-open-order confirmation changes, or slow settlement.
- Live staged completed-candle freshness now keys the ledger by required completed minute per symbol instead of mutable cache internals, reducing unnecessary safe deferrals after background candle refreshes improve the cache.
- Live websocket reconnect logs are now throttled: early reconnects and persistent reconnect storms remain visible at WARNING, while repeated reconnect chatter and tracebacks move to DEBUG.
- Live forager candle refresh now prioritizes symbols with positions or open orders and budgets forager-only active symbols with `live.max_ohlcv_fetches_per_minute`, reducing broad approved-coin OHLCV refresh bursts.
- Live forager candle refresh now has a wall-time cap (`live.max_forager_candle_refresh_seconds`, default `45`) so best-effort broad candidate candle catch-up yields and retries later instead of monopolizing runtime on slow or sparse exchanges.
- Staged live active-symbol candle freshness now tolerates bounded open-ended 1m tail gaps with `live.max_active_candle_tail_gap_minutes` (default `10`), carrying forward the latest real candle/EMA state with warning-visible diagnostics instead of blocking immediately; gaps beyond the threshold still block the affected trading-critical candle surface.
- Added `passivbot tool ticker-probe`, a read-only exchange capability probe for `fetch_ticker`, `fetch_tickers(symbols)`, `fetch_tickers()`, and optional top-of-book data to support separating live price truth from candle fetching.
- Added `passivbot tool ticker-endpoint-probe`, a multi-user read-only CCXT timing probe for ticker variants, bids/asks, order book, 1m OHLCV tail behavior, market metadata, and private account-state endpoints.
- Staged live order planning now sources bid/ask/last from a dedicated market snapshot provider before falling back to candle-manager last prices, moving current price truth out of incomplete candle paths.
- Live authoritative refresh now always uses the staged account-state pipeline. The legacy live refresh path and `live.authoritative_refresh_mode` config selector were removed; older branches such as `v7.10` remain the comparison point for legacy behavior.
- Live market snapshots now cache all valid symbols returned by a bulk ticker response and coalesce concurrent cache misses behind one in-flight `fetch_tickers()` request, reducing redundant remote calls during staged planning.
- Live market snapshots now strictly retry missing symbols with the exchange's symbol-scoped ticker endpoint before failing, avoiding unnecessary execution-loop aborts when a bulk ticker response omits a few requested symbols.
- Live market snapshots now use an explicit ticker strategy: broad `fetch_tickers()` remains the default, Hyperliquid keeps its custom `allMids` path, and Bitget defaults to `fetch_tickers(symbols)` because Bitget's broad CCXT ticker response can omit requested USDC perp symbols.
- Live foreign-writer detection now treats create-order timeouts/errors as ambiguous bot-owned attempts for a bounded recent window, preventing the bot from falsely flagging its own orders as foreign when the exchange accepted an order but the create call timed out.
- Staged live execution now records account, candle, and market-data freshness in an explicit ledger and blocks new order creation for a symbol when a bot-created order disappears before a follow-up account-state refresh can rule out a fill.
- Staged live order planning now hard-fails before Rust order calculation if the current authoritative epoch is missing required account, completed-candle, or market-snapshot freshness stamps.
- Staged live order sorting now preserves the original deterministic order with a visible warning when market prices are unavailable, instead of silently assigning missing prices a neutral distance.
- CandlestickManager now has a completed-candle-only contract: compatibility latest-close helpers no longer fetch tickers, current-minute OHLCV, or persist in-progress candles; live current price reads use market snapshots instead.
- Live candle health diagnostics now report required completed-candle coverage for active symbols, including 1m/15m/1h freshness, missing spans, known gaps, and runtime synthetic candles, with detailed output at `DEBUG` and `INFO` only when interesting.
- Live forager candle budgeting now ranks refresh candidates by latest completed-candle staleness, keeps position/open-order symbols outside non-critical budget limits, and supports `live.max_forager_candle_staleness_minutes` to cap acceptable eligible-coin staleness.
- Live startup now performs only a minimal trading-ready candle warmup for symbols with positions/open orders before entering the main loop, then runs broad approved-coin candle catch-up in a cancellable background task. Set `live.defer_broad_candle_warmup=false` to keep the old blocking broad warmup behavior.
- Live shutdown now interrupts candle/EMA warmup and cancels a stuck execution loop before closing exchange sessions, reducing Ctrl-C/shutdown hangs during broad market-data refresh.
- Live startup warmup now reuses already-fresh 1m candle cache windows when local coverage and refresh metadata prove the required completed-candle range, with `live.force_cold_startup=true` available to force the existing cold fetch path.
- Removed the deprecated broad `live.price_distance_threshold` setting. Rust-owned order generation and the live `order_match_tolerance_pct` replacement tolerance now define normal order placement/churn behavior; stale `price_distance_threshold` keys are stripped during config normalization. Use `live.initial_entry_exec_max_market_dist_pct` for the narrower live-only initial-entry posting economy gate.
- Live startup logs one-shot readiness timings for account state, active candles, optional HSL history replay, first market refresh, startup readiness, and broad candle warmup completion.
- Rust order orchestration now emits only the next most-likely flat entry order for live symbols without a position, while preserving full entry-grid expansion once a position exists and preserving backtest next-candle expansion behavior.
- Added `live.forager_score_hysteresis_pct` to keep already-selected flat forager coins when challenger scores are only marginally better, reducing selection flip-flop in live, backtest, and optimizer.
- Live forager diagnostics now include Rust-owned selection score logs: `INFO` reports selected/incumbent coins and top scores only on selection/hysteresis changes or periodic heartbeat, while `DEBUG` includes top-score component detail.
- Live config validation now requires `live.max_n_cancellations_per_batch > live.max_n_creations_per_batch`, making the intended cancel-before-create batch capacity contract explicit at config load.
- Fixed OHLCV v2 local preparation so sparse invalid v2 windows are repaired from existing legacy daily shards first, then fetched with exact intraday ranges instead of triggering full-range archive downloads or collapsing same-day repair windows to empty fetches.

## v7.10.0 - 2026-04-22

- Updated the hardcoded schema defaults and mirrored example config to a new trailing-grid `n_positions = 7` profile from `tmp/candidate.json`; the canonical example file is now `configs/examples/default_trailing_grid_long_npos7.json`. Default approved coins, suite scenarios, optimizer bounds, and optimizer scoring/limit templates were refreshed with canonical `*_strategy_eq` metric names and day-based duration metrics while keeping backtest defaults at `candle_interval_minutes = 1`, `end_date = "now"`, and `suite_enabled = false`.
- Removed inflated grid re-entry behavior from current live/backtest/runtime paths. Grid re-entries are now always normal-or-cropped, config loading strips deprecated `bot.{long,short}.entry_grid_inflation_enabled` flags after warning when they were set `true`, and legacy inflated order-type ids remain decodable for historical fills and live restart compatibility.
- Added day-denominated backtest analysis metrics mirroring the existing duration metrics: high exposure, peak recovery, position held, and position unchanged outputs now keep their `*_hours*` fields and also expose equivalent `*_days*` fields.
- Backtest `drawdown_worst_mean_1pct` and `drawdown_worst_mean_1pct_strategy_eq` now compute drawdowns from the full-resolution equity curve first, then average the worst 1% of daily worst drawdowns. This better distinguishes isolated max-drawdown spikes from sustained drawdown regimes.
- Backtest BTC collateral is now initialized at the first active trading step instead of at the beginning of EMA warmup data, so warmup-period BTC price movement no longer changes starting account equity.
- Added `strategy_equity` to backtest `balance_and_equity.csv.gz` artifacts so the collateral-agnostic strategy-equity curve is available alongside balance and USD/BTC equity.
- Added backtest artifact helpers for loading a run's config, analysis, fills, balance/equity data, HLCVs, timestamps, BTC/USD prices, and market settings into notebooks, plus a single-coin fill plot helper backed by the loaded artifact data.
- Added `passivbot tool inspect-ohlcvs` for diagnosing the v2 OHLCV store under `caches/ohlcvs/`. The tool can summarize catalog counts and symbols, or inspect one symbol's bounds, chunk validity, persistent gaps, and recent fetch attempts.
- Renamed collateral-agnostic strategy-equity analysis metrics to canonical `*_strategy_eq` names and deprecated the old `*_strategy_pnl_rebased` / `*_hsl` metric names as input aliases. New `analysis.json` output uses canonical names, while optimizer, Pareto, limits, aggregate config, and visibility filters still resolve old stored result keys. `peak_recovery_hours_pnl` now uses net realized PnL (`pnl + fee_paid`) and includes the open tail from the last realized-PnL peak to the end of the backtest.
- Fixed suite-mode limit semantics so `passivbot optimize` and `passivbot tool pareto` now resolve omitted `stat=` the same way: explicit `stat=` still wins, otherwise both defer to `backtest.aggregate.<metric>`, then `backtest.aggregate.default`, then `mean`. This removes the old optimizer-only behavior where `>` silently implied `min` and `<` silently implied `max`.
- Fixed GateIO 1m OHLCV backfills older than GateIO's recent public history window. Passivbot now clips unsupported GateIO fetches, records those spans as unavailable, and avoids repeated `Candlestick too long ago` API failures; use `backtest.ohlcv_source_dir` or another candle source for older GateIO backtests.
- Reduced optimizer startup memory pressure when warming from large starting-config sets. Starting configs now stream into quantization instead of being fully materialized up front, and pymoo worker evaluations now reuse per-worker evaluator state plus metrics-only backtests instead of serializing full evaluator payloads and full backtest histories for every candidate.
- Upgraded the pinned `ccxt` dependency from `4.5.22` to `4.5.48` and added a dedicated CCXT upgrade validation workflow with live snapshot capture/diff tooling plus offline contract fixtures for upgrade drift.
- Fixed backtest `pnls_max_lookback_days` rolling realized-PnL reconstruction to match live semantics exactly: both now derive peak/current PnL stats from the active lookback window only by filtering in-window fills and recomputing cumulative realized PnL from that filtered sequence. This fixes overstated auto-unstuck allowance and related risk gating drift caused by the old rebased rolling-peak implementation.
- Fixed all-zero `forager_score_weights` configs to normalize to EMA-readiness-only ranking consistently across Python config prep, Rust selection, and optimizer inputs instead of drifting into ambiguous fallback behavior.
- Stopped hydrating omitted `config.bot.{long,short}` fields from schema-tuned bot defaults in legacy/current configs. Newly omitted feature-style params now hydrate to explicit off/compatibility values with config logs, sparse disabled sides remain loadable, legacy `n_closes` and `min_markup` aliases are preserved, and the Rust parser now fails loudly instead of silently supplying bot-key fallbacks.
- Hyperliquid live balance reconciliation no longer republishes bot-managed resting-order reserve after `fetch_open_orders()`. This removes the old `REST`/`REST+open_orders` balance oscillation path that could trigger self-induced order-size churn.
- Live balance/equity replay now skips unsupported historical fill symbols that have no current position, and coin-mode HSL restart reconstruction accepts realized-only rows only when fill replay proves that coin side is flat. This avoids restart loops from stale delisted/unsupported history while preserving hard failures for open or ambiguous risk inputs.
- New/generated live configs now enable bounded text log rotation by default while preserving explicit `logging.rotation = false` in existing configs.
- Fixed OHLCV cache backfills so earlier requested ranges are no longer silently suppressed just because later shards already exist on disk. CandlestickManager now separates earliest observed cached candles from authoritative exchange-history lower bounds, migrates stale legacy `pre_inception` gaps out of old indexes, and warns when a requested span is clipped by an authoritative start boundary.
- Live bots now watch for newer Passivbot-managed open orders they did not emit during the current runtime and stop after repeated detections within a rolling window. This ignores manual/non-Passivbot orders and older inherited orders, reducing the chance of two Passivbot instances silently competing on the same account indefinitely.
- Staged live bots now route orchestrator latest-price reads through `CandlestickManager`, and `CandlestickManager.get_last_prices()` now uses cheap cache hits plus one bulk ticker snapshot when safe before any per-symbol fallback. This materially reduces staged live market-data call bursts on exchanges like Bybit.
- Live runtime shutdown is now cleaner: Ctrl-C and stop-signal paths stop execution sooner, await cancelled maintainer tasks during shutdown, exit restart cooldowns promptly, and classify Bybit `110001 / order not exists or too late to cancel` as the expected benign cancel race instead of logging a noisy error traceback.
- Fixed CLI `live.approved_coins` / `live.ignored_coins` file overrides so live reload keeps the original file path in `_coins_sources` instead of freezing the first parsed snapshot. Mid-run edits to `-s path/to/file` coin lists now take effect correctly.
- Fixed optimizer Pareto artifact persistence so saved `pareto/*.json` candidates now preserve the exact evaluated bot parameter values instead of being re-rounded again inside `ParetoStore`. This restores replay fidelity between `passivbot tool pareto` selections and standalone `passivbot backtest` runs of the selected file.
- Fixed `passivbot optimize/backtest -cim/--candle-interval-minutes` type handling so integral values stay integers through the Python/Rust backtest boundary. This fixes crashes like `TypeError: 'float' object cannot be interpreted as an integer` when using `-cim 2`.
- Hyperliquid non-unified (`dexAbstraction`) accounts now hard-fail if any HIP-3/non-standard perp symbol appears in effective `approved_coins` or live exchange state. Those symbols now require `unifiedAccount` mode instead of being partially skipped or partially supported.

## v7.9.1 - 2026-04-13
- Removed the legacy `python src/downloader.py ...` entrypoint. Use `passivbot download ...` for OHLCV cache warming.
- Added formal top-level `config_version` schema tagging starting at `v7.9.0`. Canonical defaults and the mirrored example config now carry the schema version, older configs log a migration attempt during load, and the loader upgrades them to the current schema version.
- Backtests now read `market_orders_allowed`, `market_order_near_touch_threshold`, and `pnls_max_lookback_days` from `config.live` only. `config.backtest` no longer accepts those fields, which avoids silent drift between live and backtest behavior.
- Pre-v7.9 backtests did not correctly observe `pnls_max_lookback_days`, and they also did not simulate ordinary market-order execution. v7.9+ treats both as backtest correctness fixes rather than preserving bug-compatibility via migrated `backtest` overrides.
- `live.pnls_max_lookback_days` now uses one consistent contract across live risk logic, HSL, plotting, and backtests: `0` means the minimal effective lookback for that path's native sampling resolution, positive numbers mean that many rolling days, and `"all"` means full available history. Full-history live fill refreshes also stay incremental once the cache is warm instead of forcing a full refetch every cycle.
- `passivbot optimize --help-all` now exposes fixed per-side bot runtime overrides for `hsl_enabled`, `hsl_orange_tier_mode`, and `hsl_panic_close_order_type` without making them optimizer dimensions, and `optimize.bounds` now rejects trying to tune those non-numeric bot fields.
- Restored `backtest.visible_metrics` for standalone backtest terminal output filtering. `null` now shows optimize-derived metrics, `[]` shows all, and explicit lists add extra metrics without affecting the full saved `analysis.json`.
- Fixed `CCXTBot.create_ccxt_sessions()` using the generic exchange name (e.g. `binance`) instead of the futures-specific CCXT id (`binanceusdm`). This caused `load_markets()` to unnecessarily fetch COIN-margined markets from `dapi.binance.com`, and a timeout on that endpoint would cascade-fail all symbol trade fetches and open order updates.
- Fixed `BinanceFetcher._fetch_symbol_trades` sending future `endTime` (now+1h) and using a tight 7-day safety margin (0.1%), causing Binance `-4181 "Invalid start time"` errors for symbols with sparse trades. Removed the +1h extension and widened the margin to 1%.
- Hyperliquid live sizing now compensates for missing cross-margin reserve in `fetch_balance()`: HIP-3 stock-perp positions can restore their hidden `marginUsed`, and Passivbot-managed resting non-reduce-only entry orders can restore reserved margin on both HIP-3 and flat standard perps. This prevents the bot from misreading its own reserved margin as equity loss and churning order sizes in cancel/replace loops, while still ignoring external/manual orders.
- Backtest/optimizer HLCV dataset caches under `caches/hlcvs_data/` now use descriptive directory names with exchange, coin label/count, actual dataset date range, and the cache hash suffix. Existing legacy hash-only cache directories still load unchanged.
- Config validation now hard-fails invalid `bot.long.unstuck_ema_dist <= -1.0` and `bot.short.unstuck_ema_dist >= 1.0` instead of silently disabling auto-unstuck with a non-positive EMA trigger price. The same guard now rejects optimize bounds that would generate those invalid values.
- Fixed Bybit `closed-pnl` pagination storms that caused retCode:10006 rate-limit errors every ~15 minutes. Fill lookback coverage is now derived from `FillEventsManager` cache metadata instead of a session-local flag, so once an open-ended lookback has been checked successfully the bot reuses incremental refreshes across restarts even when the early lookback window legitimately contains no fills.
- Applied exchange-aware EMA bundle pacing in `_load_orchestrator_ema_bundle`. Strict exchanges use the configured inter-symbol delay to avoid hour-boundary candle bursts, while exchanges with zero pacing keep the original concurrent `asyncio.gather` behavior instead of being globally serialized.
- Added random jitter (0–120s) to the hourly `init_markets` cycle so multiple bots on the same VPS don't fire heavy API bursts simultaneously.
- `passivbot live` now persists logs to a timestamped file under `logs/` by default, using `config.logging` for the on/off switch and file-rotation settings, and also refreshes `logs/{user}.log` as a stable alias to the current run for monitor tooling. This makes the built-in live workflow self-logging without needing `run_with_logging.py`.
- Added a canonical live-container runtime contract around `Dockerfile_live`, a thin `container/entrypoint.sh` wrapper, env-generated `api-keys.json` support, env-driven config overrides, and a documented Compose/Railway deployment path that reuses the normal `passivbot live` CLI instead of maintaining platform-specific baked configs.
- Restored `passivbot live --user` / `-u` as the curated shorthand for `live.user`, so existing live-run workflows using `-u account_name` work again and the alias is visible in the default live help output.
- `passivbot live -h` now shows a curated shorthand for `live.pnls_max_lookback_days` as `--pnls-max-lookback-days` / `-pmld` in the default help output instead of exposing it only via `--help-all` and the raw dotted config flag, and the flag now accepts either a non-negative float or `"all"`.
- Added `passivbot tool pareto`, a CLI Pareto front explorer that filters JSON Pareto members with optimizer-style limit expressions, defaults to the newest local `optimize_results/.../pareto` when no path is given, accepts either a run dir or `pareto/` dir, and selects a single candidate using knee, reference-point, ideal-point, weighted utility, lexicographic, or outranking methods with optional shortlist and JSON output. It now also shows the retained front's ideal point, and `-o` / `--objectives` can use stored metrics outside the original `optimize.scoring` list when their min/max direction is known.
- Changed `passivbot tool pareto` to default to the `ideal` selection method instead of `knee`.
- Fixed backtest post-processing for zero-fill runs. When a period produces no fills but still has equity samples, balance/equity resampling now keeps a `DatetimeIndex` and no longer crashes during analysis/plot generation with larger `backtest.balance_sample_divider` values.
- Fixed first-ohlcv timestamp cache handling for newly listed coins. Cached `0.0` entries are now treated as unresolved and refreshed, so optimize/backtest candle downloads correctly clamp fetch start to the coin's actual listing history instead of wasting time paging from much earlier dates.
- Fixed optimizer/backtest liquidation reporting to use an explicit Rust-provided `analysis.liquidated` flag instead of inferring liquidation from `drawdown_worst`, avoiding false positives after runs that made a new equity peak before hitting the liquidation floor.
- Added trade-level backtest metrics for completed positions: `win_rate`, `win_rate_w`, and `trade_loss_{max,mean,median}`. These measure completed-trade outcomes from open-to-flat realized PnL and normalize loss metrics by balance at trade open.
- Added optimizer-facing backtest ratio metrics `paper_loss_ratio`, `paper_loss_mean_ratio`, `exposure_ratio`, and `exposure_mean_ratio`, plus weighted `_w` variants. These measure growth relative to unrealized equity-vs-balance drawdown and actual wallet exposure.
- `live.approved_coins` now supports explicit per-side `"all"` entries such as `{"long": ["BTC"], "short": "all"}`. Missing or explicit empty side values now stay disabled instead of being backfilled from schema defaults. `live.empty_means_all_approved` is no longer part of the canonical config shape; older configs still migrate with a deprecation warning, and globally empty legacy inputs are converted to `approved_coins = "all"`.

### Upgrade Notes
- Reinstall after pulling this release. `passivbot` now validates the active environment and the loaded Rust extension more aggressively, so stale editable installs or stale shell shims are more likely to fail loudly instead of continuing silently. Use `python3 -m pip install -e .` for live-only setups or `python3 -m pip install -e ".[full]"` for backtest/optimize setups, and rebuild with `maturin develop --release` if needed.
- `optimize.backend` now defaults to `pymoo`, so optimization users need the full install profile with the new `pymoo` dependency.
- `configs/template.json` is no longer the canonical starting point. Use `configs/examples/default_trailing_grid_long_npos7.json` or omit the config path to start from the in-code defaults in `src/config/schema.py`.
- The local monitor publisher now ships enabled by default in the canonical schema. Set `monitor.enabled = false` if you do not want snapshot/event files written under `monitor/`.
- `live.max_realized_loss_pct` now defaults to `1.0`, which effectively disables the realized-loss gate unless you set a tighter value explicitly.

### Added
- **Pymoo optimizer backend** - Optimization can now run with `optimize.backend: pymoo` in addition to DEAP, with shared backend dispatch and dedicated backend coverage.
- **Pymoo NSGA-III config is now live** - `optimize.pymoo.algorithm`, nested `optimize.pymoo.shared.*`, and NSGA-III reference-direction settings are now actually honored at runtime, with auto-sized NSGA-III reference directions and `"auto"` per-variable mutation probability support.
- **Repro and sync sidecar tools** - Added `src/repro_harness.py`, `src/analysis_visibility.py`, `src/tools/capture_optimize_memory.py`, root-level `sync_tar.py`, and `vpssync.sh` for replay/debug/VPS workflows.
- **Standalone trailing diagnostics explorer** - Added `src/tools/trailing_diagnostics.py` plus reusable helpers for recomputing next-entry and next-close trailing behavior from `config + monitor snapshot` or manual inputs.
- **HSL events per-year metrics** - Backtest HSL analysis now also exports `hard_stop_triggers_per_year` and `hard_stop_restarts_per_year` so runs with different date ranges can be compared more directly without losing the absolute trigger/restart counts.
- **Fake-live exchange harness for HSL replay** - Added a deterministic `fake` exchange, `src/tools/run_fake_live.py`, and scenario-driven tests/docs so live HSL RED, cooldown restart, terminal halt, and cooldown-position policies can be replayed locally against scripted candles and manual interventions.
- **Opt-in live monitor publisher** - Added a local monitor publisher with on-disk snapshots, event streams, and retained fill/price/candle history, plus basic live bot integration for startup, balance, order, fill, and shutdown events.
- **Read-only monitor relay** - Added a local `monitor-relay` tool exposing monitor snapshots and streamed event/history tails over HTTP and websocket, including recent-message replay on connect.
- **Browser monitor dashboard** - The monitor relay now also serves `GET /dashboard` with a read-only web dashboard that bootstraps from `/snapshot`, stays live via `/ws`, shows summary/focus/positions/trailing/forager/unstuck/recent activity panels, and supports quick focus changes by clicking symbol-bearing rows.
- **Monitor web wrapper** - Added `passivbot tool monitor-web` to reuse or launch the local relay and keep the browser dashboard available from one command.
- **Terminal monitor TUI** - Added a local `monitor-tui` tool consuming the relay for current-state panels, live recent activity, focus cycling, pause/resume, and screen dumps.
- **Monitor dev wrapper** - Added a `monitor-dev` helper that reuses or launches the local relay and opens the terminal monitor with the newest bot log tailed by default.

### Changed
- **Optimizer scoring now has explicit min/max goals** - `optimize.scoring` is normalized to `{metric, goal}` entries, optimizer engines receive minimization-space values internally, and user-facing logging/Pareto tools now show raw metric values with named objectives instead of signed `w_i` fields. Legacy string-list scoring configs and legacy Pareto result files remain readable.
- **Config loading now uses a canonical staged pipeline** - Defaults now come only from in-code schema, omitted CLI configs instantiate schema defaults directly, `load_config()` / `format_config()` normalize to canonical user-facing keys without leaking runtime `filter_*` aliases, runtime aliasing moved into explicit compilation helpers, and the named example profile now lives at `configs/examples/default_trailing_grid_long_npos7.json`.
- **Realized-loss gate now ships disabled by default** - `live.max_realized_loss_pct` now defaults to `1.0`, so the gate is opt-in unless the operator explicitly chooses a tighter peak-relative realized-loss floor.
- **Executable min-cost filtering now matches actual order sizing** - `filter_by_min_effective_cost` now uses the executable minimum entry qty after `qty_step` rounding instead of raw `min_qty/min_cost` metadata, and CCXT markets reporting nonpositive `min_qty` now clamp it to `qty_step`. This fixes GateIO symbols such as `SOL/USDT:USDT` being admitted when the smallest executable order would exceed the intended initial entry size.
- **BTC-denominated backtest metrics now always use BTC equity** - `*_btc` metrics are now computed from BTC-denominated balance/equity even when `backtest.btc_collateral_cap = 0`, instead of mirroring the USD analysis. This makes metrics like `adg_btc` and `gain_btc` informative as BTC-relative performance measures for cash-collateral runs as well.
- **ADG terminal smoothing simplified** - Backtest `gain`/`adg` now smooth the terminal value by taking the mean of the last up to 3 daily equity samples instead of running an EMA over the full daily-equity series. This preserves end-of-run drawdown smoothing while reducing computation.
- **Pymoo NSGA-III population defaults are now auto-sized** - `optimize.population_size: null` now means “use the NSGA-III reference-direction count” for pymoo/NSGA-III runs, and template/config defaults now leave that field null instead of forcing a fixed 500/1000 population.
- **Unified `passivbot` CLI added** - Passivbot now installs a `passivbot` command with subcommands such as `passivbot live`, `passivbot backtest`, `passivbot optimize`, `passivbot download`, and `passivbot tool ...`. Existing direct script entrypoints like `python3 src/main.py ...` remain supported for backwards compatibility.
- **CLI help is now task-oriented by default** - `passivbot live -h`, `passivbot backtest -h`, and `passivbot optimize -h` now show curated, grouped common flags by default, while `--help-all` exposes the full advanced/raw override surface.
- **Install profiles split into `live`, `full`, and `dev`** - `pip install -e .` now targets a lightweight live-trading environment, while `pip install -e ".[full]"` adds backtesting/optimization/tooling dependencies and `pip install -e ".[dev]"` adds contributor-focused docs/lint extras on top.
- **Equity hard-stop config moved under `bot.common`** - Shared HSL settings now live at `bot.common.equity_hard_stop_loss`, with config formatting migrating legacy `live.equity_hard_stop_loss` inputs and optimizer bounds to the new location.
- **Live HSL cooldown interventions are now configurable** - RED cooldown no longer blocks the runtime in one wait path. Live now keeps the halt active while enforcing `live.hsl_position_during_cooldown_policy` (`panic`, `normal`, `manual`, `tp_only`, or `graceful_stop`) until cooldown expires or trading is resumed.
- **Browser monitor is now multi-bot first-class** - The web dashboard now consumes the multiplexed relay feed directly, shows a dense overview for all active bots in one page, and lets operators switch focused bot detail views without separate relay instances or per-bot dashboard sessions.
- **Monitor relay presence is now sticky** - Auto-discovered bots now degrade from `active` to `stale` before being pruned, and the browser overview keeps a stable bot order instead of reshuffling on every freshness blip.
- **HSL cooldown contracts are now documented explicitly** - Added a dedicated cooldown-contract reference covering RED replay, restart, and cooldown-position intervention behavior so operator/runtime expectations are easier to verify against logs.

### Fixed
- **Backtest rolling `pnls_max_lookback_days` peaks now actually expire** - Backtest risk consumers such as auto-unstuck and the realized-loss gate no longer compare the current rolling realized-PnL window against a stale all-time maximum of that rolling series. The Rust backtest now ages rolling realized-PnL state out by time even during fill droughts and uses the true in-window peak/current pair for `pnls_max_lookback_days > 0`.
- **Exchange config refresh now retries per symbol** - Live bots no longer mark exchange-config updates as complete when a symbol fails or hits a rate limit; failed symbols now back off and retry while successful symbols continue to progress.
- **Live forager key mapping** - Live runtime now consistently reads canonical `forager_*` config keys while still exporting Rust orchestrator payload fields under the internal `filter_*` names expected at the Python/Rust boundary.
- **Pymoo optimizer now records results incrementally during each generation** - Completed pymoo evaluations are now drained in the main process as workers finish, immediately written to `all_results.bin` / Pareto storage, and stripped from the generation payload before pymoo continues. This improves progress visibility and avoids retaining full metrics payloads until the entire generation completes.
- **Optimizer multiprocessing now works under the unified CLI on spawn-based platforms** - `passivbot optimize ...` no longer fails at pool startup with a pickling error for the SIGINT worker initializer when launched through the unified CLI on macOS/Python spawn multiprocessing.
- **CLI now guards against wrong-environment `passivbot` launches** - When `VIRTUAL_ENV` or `CONDA_PREFIX` is active but the resolved `passivbot` command is running under a different Python interpreter, the console entrypoint now re-execs into the active environment's `passivbot` script when available, or fails loudly with explicit mismatch diagnostics and install guidance instead of silently running the wrong install.
- **Startup exchange-config timeout handling** - Live startup now gives CCXT exchange sessions a 30s default timeout and retries `update_exchange_config()` on transient network/request timeouts during `init_markets()`, reducing cold-boot failures without suppressing non-retryable errors.
- **Hyperliquid HIP-3 margin-mode detection for `XYZ-...` symbols** - Hyperliquid stock perps exposed by CCXT as `XYZ-...` or `XYZ:...` now correctly force isolated margin mode, preventing erroneous cross-margin config calls that could lead to repeated duplicate entry submissions on stock-perp markets such as `XYZ100`.
- **Hyperliquid HIP-3 state sync for positions and open orders** - Hyperliquid stock-perp positions and open orders now use dex-scoped CCXT queries for HIP-3 symbols instead of relying only on the default `fetch_balance()` / global open-orders routes. This fixes bots repeatedly re-entering because filled HIP-3 positions or resting HIP-3 orders were invisible to local state reconciliation.
- **Hyperliquid HIP-3 isolated trading disabled for now** - Passivbot now treats Hyperliquid HIP-3 as cross-only for live trading until isolated-margin support is properly designed. Cross-capable HIP-3 markets remain tradable in cross mode, isolated-only HIP-3 markets are skipped with warnings, and existing isolated HIP-3 positions or open orders fail startup loudly instead of running in a risky partial-support mode.
- **Stock-perp source-dir resolution in HLCV preparation** - Hyperliquid stock-perp backtests now resolve source-dir symbols against loaded market metadata instead of failing on cache-map casing mismatches such as `xyz:AAPL` vs `XYZ-AAPL/USDC:USDC`.
- **Editable-install Rust freshness checks now find `maturin develop` outputs reliably** - The stale-extension safety check now detects root-level `site-packages/passivbot_rust...so` installs created by `maturin develop`, so `passivbot ...` no longer loops on “stale even after recompilation” while still using an old `src/passivbot_rust...so` shadow copy.
- **Backtest HSL panic execution and metrics export** - Account-level RED panic now forces panic mode on all symbols/sides in Rust backtests, `panic_close_order_type="market"` is simulated as next-bar taker execution instead of limit-only behavior, and `hard_stop_*` analysis metrics are exported once as shared metrics rather than duplicated into `_usd`/`_btc` variants.
- **Rust-owned market-vs-limit execution intent** - Rust orchestrator now decides whether eligible non-panic orders should be emitted as `limit` or `market` using one shared near-touch threshold and market-crossing rules. Live now consumes that Rust execution intent directly, and backtests use the same intent for guaranteed market fills with slippage and taker fees.
- **Backtest taker-fee execution for market fills** - Backtest market executions now charge taker fees instead of maker fees, respect optional `backtest.taker_fee_override`, and record a `liquidity` column (`maker` / `taker`) in `fills.csv`. Simulated market fills remain guaranteed once selected, with execution price shifted by `backtest.panic_market_slippage_pct`.
- **Backtest HSL drawdown visualization** - Backtests now output `hard_stop_drawdown.png` alongside the existing summary plots when account-level HSL is enabled. The new plot shows raw drawdown, EMA-smoothed drawdown, the active HSL trigger score, tier thresholds, and RED-threshold proximity over time. `--disable_plotting` also supports a dedicated `hard_stop` plot group.
- **Backtest HSL EMA span fallback** - Backtests no longer fail when `bot.common.equity_hard_stop_loss.ema_span_minutes` is smaller than `backtest.candle_interval_minutes`. Sub-interval spans now fall back to a one-sample EMA, which disables smoothing and makes the HSL score follow raw drawdown.
- **HSL no-restart threshold semantics** - Values of `bot.common.equity_hard_stop_loss.no_restart_drawdown_threshold` below `red_threshold` are now clamped up to `red_threshold` in live, backtest, and optimizer flows. Stop events now treat `drawdown_raw >= no_restart_drawdown_threshold` as terminal, so setting both thresholds equal makes the first RED halt non-restarting.
- **Backtest HSL analysis metrics expanded and clarified** - Added account-level HSL metrics for yellow/orange/red time share, RED halt duration, trigger drawdown, panic-close realized loss, flatten time, and restart-to-retrigger rate. Also renamed the old ambiguous halt-loss metric to `hard_stop_halt_to_restart_equity_loss_pct`.
- **HLCV fetch logging and cache-root hygiene** - CCXT candle fetch progress logs now include the actual returned candle range (`first`/`last`) instead of only the requested `since`, and CandlestickManager now quarantines invalid root-level daily shard files or `index.json` debris found directly under `caches/ohlcv/{exchange}/{timeframe}` so mixed/corrupt cache roots stop masquerading as symbol data.

## v7.8.4 - 2026-03-06

### Changed
- **Dual balance routing (raw vs hysteresis-snapped)** - Live and orchestrator flows now carry both `balance_raw` (raw wallet balance) and `balance` (hysteresis-snapped balance). Sizing/order-shaping paths use snapped balance, while risk/accounting paths use raw balance (including realized-loss gate peak/floor checks, TWEL entry/auto-reduce gating, and auto-unstuck allowance calculations). This applies consistently across live and backtest via Rust orchestrator input.
- **WEL denominator behavior split by mode** - Live now uses a hard fixed denominator for per-symbol WEL (`total_wallet_exposure_limit / config.bot.{pside}.n_positions`), removing runtime denominator drift from open-position count. Backtests now expose `backtest.dynamic_wel_by_tradability` (default `true`): when enabled, WEL uses tradability-aware denominator growth (`min(n_positions, n_tradable_max)`) based on coins with real candles, and does not shrink after delistings; when disabled, backtests use the same fixed denominator as live.
- **Bulk price fetch for Hyperliquid** - `calc_ideal_orders` now uses a single `allMids` API call to get prices for all symbols instead of individual `get_current_close` calls per symbol (1 call vs ~70). Falls back to per-symbol fetches for non-Hyperliquid exchanges or on error.
- **Sequential margin mode setting for Hyperliquid** - Margin mode and leverage API calls are now sequential with a small delay instead of being fired in parallel, reducing API burst on coin changes.
- **Equity hard-stop framework (live+backtest)** - Added nested equity hard-stop config (now under `bot.common.equity_hard_stop_loss`) with threshold, EMA span in minutes, configurable yellow/orange tier ratios, orange mode selector, panic close order type, plus Rust drawdown/tier state machine module, backtest rolling-peak enforcement using `pnls_max_lookback_days`, and live runtime hooks for tier tracking/latching with RED supervisory flatten-until-confirmed-flat behavior.

### Fixed
- **Bybit fill-event qty inflation on duplicate pages** - `BybitFetcher` now deduplicates `fetch_my_trades` rows by exec id before canonicalization/coalescing, preventing duplicate pagination rows from inflating canonical `qty`, `fees`, and close PnL.
- **Balance peak drift in wrong direction under hysteresis** - Peak reconstruction (`balance + (pnl_cumsum_max - pnl_cumsum_last)`) previously used hysteresis-snapped balance in some paths. Since snapped balance can stay stale while `pnl_cumsum_last` changes fill-by-fill, this made reconstructed peak drift down after profits and up after losses. Peak/PnL-accuracy-sensitive paths now use raw balance (`balance_raw`) consistently.
- **Pytest Rust-module bootstrap fallback** - Test bootstrap now tries the project venv `passivbot_rust` package before falling back to the lightweight stub when tests are launched outside the venv, reducing false failures from missing/incorrect Rust module resolution.
- **`max_ohlcv_fetches_per_minute` ignored when forager slots open** - The rate limit config was only applied when all position slots were full. With open slots (the common case), all candidate symbols were fetched without rate limiting, causing 429 errors on Hyperliquid.
- **Hyperliquid positions+balance double fetch** - `fetch_positions` and `fetch_balance` now share a single API call via a dedup lock instead of making two identical `clearinghouseState` requests per execution cycle.
- **Thundering herd on minute boundary** - `get_candles` no longer force-refreshes all symbols simultaneously when a new minute boundary crosses. A 1-candle staleness tolerance prevents the TTL override that caused all symbols to fetch at once.
- **Candle refresh TTLs aligned to 1-minute finalization** - Active candle refresh TTL raised from 10s to 60s and EMA close TTL from 30s to 60s, matching the actual 1-minute candle finalization interval.
- **Boot stagger for multi-bot setups** - Added `boot_stagger_seconds` config (default 30s for Hyperliquid) to randomize startup delay, preventing simultaneous API bursts when multiple bots share the same IP.
- **Warmup and refresh fetch pacing** - Added configurable `warmup_fetch_delay_ms` (default 200ms for Hyperliquid) with delays between individual symbol fetches during warmup, forager refresh, and active candle refresh loops.
- **Exponential backoff on 429 errors** - WebSocket `watch_orders` uses exponential backoff (up to 30s) on rate limit errors. Execution loop backs off 5s on `RateLimitExceeded`. Hourly `init_markets` catches rate limits with 10s recovery.
- **Fill events pagination abort on repeated rate limits** - `HyperliquidFetcher` now aborts after 5 consecutive rate limit retries with exponential backoff instead of retrying indefinitely.
- **EMA bundle and active candle sweep abort on rate limit** - Both `_load_orchestrator_ema_bundle` and `update_ohlcvs_1m_for_actives` skip remaining symbols when the CandlestickManager's global rate limit backoff is active.
- **Live close-EMA failure handling in orchestrator feed** - `_load_orchestrator_ema_bundle()` no longer silently drops failed/non-finite close EMA spans. It now fails loudly when no prior EMA exists, and otherwise reuses the last successfully computed close EMA for that exact symbol/span with explicit `[ema]` warning logs (including reason, age, and consecutive fallback count).
- **Required 1h log-range EMA handling in orchestrator feed** - `_load_orchestrator_ema_bundle()` now fails loudly when required `h1` log-range spans (from `entry_volatility_ema_span_hours`) are missing or non-finite, instead of deferring to downstream Rust `MissingEma` errors.
- **EMA bundle fetch stability under lock contention** - Orchestrator EMA bundle loading now fetches per-symbol spans serially and drains all symbol task outcomes before re-raising, reducing same-symbol candle-lock contention and eliminating unretrieved sibling-task exception noise.

### Added
- **Fill events doctor tool** - Added `src/tools/fill_events_doctor.py` to audit cached fill events and auto-repair known Bybit duplicate-fill anomalies without requiring exchange API calls. Bybit startup now runs doctor by default (can be disabled with `PASSIVBOT_FILL_EVENTS_DOCTOR=off`).

## v7.8.3 - 2026-02-24

### Added
- **Global realized-loss gate for close orders** - Added `live.max_realized_loss_pct` (default `0.05`) to block any close order (including WEL/TWEL auto-reduce and unstuck) that would realize losses beyond a peak-balance-relative threshold. Panic closes remain exempt. Live bot now emits `[risk]` warnings when orders are blocked by this gate.

### Fixed
- **False-positive stale Rust extension after identical rebuild** - `sync_installed_extension_into_src()` now updates the local `src/` `.so` mtime when its content (SHA256) already matches the installed site-packages build. Previously the old mtime was preserved, causing `check_and_maybe_compile` to report the extension as stale in a loop even though the binary was current.
- **Peak recovery hours PnL metric** - `peak_recovery_hours_pnl` now computes directly from fill events using gross PnL with strict peak detection (`>` instead of `>=`), instead of reconstructing a cumulative series over the equity index. Fixes inaccurate recovery times when fills were sparse relative to the equity series.
- **Combined OHLCV normalization source selection** - Volume normalization in combined backtests now uses each coin's OHLCV source exchange (`ohlcv_source`) instead of the market-settings exchange when `backtest.market_settings_sources` differs from OHLCV routing.
- **Config template/format preservation** - Added `live.enable_archive_candle_fetch` to the template defaults and ensured `backtest.market_settings_sources` is preserved during config formatting.
- **Live no-fill minute EMA continuity** - When finalized 1m candles are missing because no trades occurred, live runtime now materializes synthetic zero-candles in memory (not on disk), preventing avoidable `MissingEma` loop errors on illiquid symbols. If real candles arrive later, they overwrite synthetic runtime candles and invalidate EMA cache automatically.
- **Suite base scenario inherited all scenario coins** - Scenarios without explicit `coins` (e.g. the `"base"` scenario) fell back to `master_coins` — the union of every scenario's coin list — instead of the original `approved_coins` from the config. Now `apply_scenario` falls back to `base_coins` (the config's `approved_coins`) when a scenario omits its own coin list.
- **Aggregate methods ignored in optimizer scoring and Pareto analysis** - `calc_fitness` always looked up the `_mean` stat for every scoring metric, ignoring the `backtest.aggregate` config (e.g. `"high_exposure_hours_max_long": "max"`). The optimizer now overrides `flat_stats` with correctly aggregated values before computing objectives. The standalone `pareto_store.py` script reads the aggregate config for suite-metric extraction and limit filtering while leaving stored objectives unchanged.
- **Backtest HLCV cache reuse across configs** - Configs that differ only in trading parameters (EMA spans, warmup ratio) now share the same HLCV cache slot. Previously, different EMA spans produced different `warmup_minutes`, which was included in the cache hash, causing unnecessary re-downloads. The cache now uses a ratchet-up strategy: warmup sufficiency is checked at load time, and the cache is overwritten only when a larger warmup is needed.
- **Backtest cache warmup downgrade guard** - Cache saves now keep the highest recorded `warmup_minutes` for a cache slot and skip writes that would downgrade it, reducing refetch churn when multiple runs touch the same cache concurrently.

## v7.8.2 - 2026-02-09

### Added
- **Configurable candle interval** - New `backtest.candle_interval_minutes` setting (default 1) aggregates 1m candles to coarser intervals (e.g., 5m) for faster backtests and optimizer iterations. EMA alphas are automatically adjusted for the interval. Trade-off: intra-interval fill ordering is lost.
- **High-exposure duration metrics** - New backtest metrics `high_exposure_hours_{mean,max}_{long,short}` measuring continuous durations where total wallet exposure exceeded its daily average. Available for optimization scoring and limit checks.
- **Total wallet exposure plot** - Backtests now output `total_wallet_exposure.png` showing long TWE (positive, blue) and short TWE (negative, red) over time.
- **External OHLCV source dir** - New `backtest.ohlcv_source_dir` config option to load 1m candle data from a pre-populated directory tree before falling back to exchange archives. Supports both `.npy` and `.npz` file formats.

### Fixed
- **OHLCV source-dir fallback behavior** - Non-contiguous source-dir candle data now falls back to CandlestickManager instead of propagating gappy series into downstream strict continuity checks.

### Fixed
- **Short-only exposure metrics** - `total_wallet_exposure_max` and related metrics now use absolute values, correctly reporting exposure magnitude for short-only configs where `twe_net` is negative.
- **Timestamp day bucketing** - Backtest analysis now initializes daily bucketing from the first timestamp, preventing a phantom first-day sample when using aggregated candle intervals.
- **Forager fills plots with aggregated candles** - `fills_plots` now use the effective candle stream from the executed backtest, keeping fills aligned when `backtest.candle_interval_minutes > 1`.

### Changed
- **Template config tuning** - Updated `configs/template.json` optimization bounds/scenarios and backtest defaults (`btc_collateral_cap`, `maker_fee_override`, optimize limits).

## v7.8.1 - 2026-02-07

### Fixed
- **Gate.io cache cutoff** - Set `GATEIO_CACHE_CUTOFF_DATE` to 2026-02-07 so stale Gate.io caches are quarantined on startup.

## v7.8.0 - 2026-02-07

### Fixed
- **Live bot candle cache** - Rebuilds candlestick index metadata for the required warmup ranges on startup, preventing stale `index.json` metadata from suppressing candle refreshes.
- **Windows backtest startup** - Avoids importing `resource` at module load, preventing crashes on Windows during backtest/optimizer startup.
- **Legacy cache migration** - Migration now runs once globally and covers all exchanges on first init (not just the first exchange to start), and legacy data is resolved relative to the cache root to avoid unintended copies.
- **Combined OHLCV selection** - `market_settings_sources` no longer expands OHLCV candidates; combined data now uses `backtest.exchanges` plus forced coin sources only.

### Changed
- **Logging** - Reduced INFO/WARNING noise (unsupported market notices now INFO with `[config]`, hedge-mode success logs moved to DEBUG, Bitget OHLCV limit probes moved to DEBUG, KuCoin PnL discrepancy warnings further throttled, large zero-candle warnings now only trigger above 1000). Added `[order]` tag to order plan summaries and extra context for MissingEma errors.

## v7.7.1 - 2026-02-07

### Added
- **Stock perps (HIP-3) support** - Hyperliquid stock perpetuals are now supported, including symbol normalization and routing in combined mode.
- **Pareto host** - Added a lightweight host mode for serving Pareto outputs.

### Fixed
- **Combined HLCV prep** - Fixed `orig_coins` NameError during combined data preparation.

### Changed
- **Logging refinements** - Further reduced INFO noise and improved context across rounds 8–10.
- **Agent docs** - Updated guidance and pitfalls documentation for cross-platform portability.

## v7.7.0 - 2026-01-26

### Fixed
- **Bybit: Missing PnL on some close fills** - Fixed pagination bug in `BybitFetcher._fetch_positions_history()` that caused closed-pnl records to be skipped when >100 records existed in a time window. Now uses hybrid pagination: cursor-based for recent records (no gaps), time-based sliding window for older records.

### Added
- **Fill events now include psize/pprice** - Each fill event is annotated with position size (`psize`) and VWAP entry price (`pprice`) after the fill. Values are computed using a two-phase algorithm and persisted to cache for all exchanges.
- **Logging best practices documentation** - New `docs/ai/log_analysis_prompt.md` with comprehensive logging guidelines, level definitions, and improvement tracking.
- **Exchange API quirks documentation** - New `docs/ai/exchange_api_quirks.md` documenting known exchange-specific limitations and workarounds.
- **Debugging case studies** - New `docs/ai/debugging_case_studies.md` with detailed debugging sessions as reference.

### Changed
- **Logging improvements (7 rounds of refinement)**:
  - Standardized log tags: `[memory]`, `[warmup]`, `[hourly]`, `[fills]`, `[mapping]`, `[candle]`, `[ranking]`, `[mode]`
  - Moved routine API/cache messages from INFO to DEBUG level (CCXT fetch details, cache updates)
  - Moved CCXT API payloads from DEBUG to TRACE level
  - EMA ranking logs now throttled to every 5 minutes (was every cycle)
  - Mode changes throttled to 2 minutes per symbol (reduces forager oscillation noise)
  - KucoinFetcher PnL discrepancy warnings throttled to 1 hour with delta-based deduplication
  - WebSocket reconnection now logs explicit `[ws] reconnecting...` messages
  - Strict mode gaps changed from WARNING to DEBUG (expected for illiquid markets)
  - Persistent gaps changed from WARNING to INFO with throttling
  - Zero-candle synthesis warnings aggregated and rate-limited
- **PnL tracking now uses FillEventsManager exclusively** - Legacy `update_pnls` path removed. FillEventsManager provides more accurate fill tracking with proper event deduplication, canonical schemas, and exchange-specific fetchers for all supported exchanges.
- Fill events are now stored in `caches/fill_events/{exchange}/{user}/` instead of the old `caches/{exchange}/{user}_pnls.json` format. Existing legacy cache files are ignored; FillEventsManager will rebuild from exchange API on first run.
- Unstuck allowances now computed from FillEventsManager data instead of legacy pnls list.
- Trailing position change timestamps now derived from FillEventsManager events.

### Removed
- `--shadow-mode` CLI flag (no longer needed; FillEventsManager is production-ready)
- `live.pnls_manager_shadow_mode` config option
- Legacy `init_pnls`, `update_pnls`, `fetch_pnls` methods in passivbot.py
- Legacy `init_fill_events`, `update_fill_events`, `fetch_fill_events` methods (dead code)
- Shadow mode comparison logging (`_compare_pnls_shadow`, etc.)

### Migration Notes
- **No action required** - FillEventsManager automatically fetches and caches fill data
- Old `{user}_pnls.json` cache files can be safely deleted after upgrading
- If using custom exchange configurations, ensure the exchange's fill fetcher is supported (Binance, Bybit, Bitget, GateIO, Hyperliquid, KuCoin, OKX)

## v7.6.2 - 2026-01-20

### Fixed
- One-way mode now respects disabled sides when choosing initial entry side, preventing a disabled side from blocking entries.
- Startup banner now dynamically calculates width to prevent misaligned borders.
- Bybit leverage/margin mode "not modified" errors now handled gracefully instead of logging full tracebacks.
- Large warmup spans (>2 days) now properly trigger gap-filling via CCXT even when end_ts touches present, fixing issue where thousands of zero-candles were synthesized for historical gaps.
- Windows compatibility: cache folder names now replace `:` with `_` on Windows or when `WINDOWS_COMPATIBILITY=1` env var is set (#547, thanks @FelixJongleur42). **Note:** Existing Windows caches will be orphaned and re-downloaded.
- Pareto dashboard: fixed JavaScript callback errors when switching between tabs (#550, thanks @646826).

### Changed
- Config modification logs now prefixed with `[config]` for easier filtering (e.g., `[config] changed live.user bybit_01 -> gateio_01`).
- Zero-candle synthesis logs are now rate-limited to at most once per minute per symbol, reducing log spam.
- Zero-candle logs now include human-readable UTC timestamps showing which candles were synthesized (e.g., `synthesized 3 zero-candles at 2026-01-19T22:15 to 2026-01-19T22:17`).
- Synthetic candles are now tracked at runtime; when real data arrives for a previously-synthetic timestamp, the EMA cache is automatically invalidated and will be recomputed on next cycle.
- FillEventsManager logs now prefixed with `[fills]` for easier filtering; verbose refresh logs consolidated into single summary line (e.g., `[fills] refresh: events=1311 (+1) | persisted 2 days (2026-01-19, 2026-01-20)`).
- BybitFetcher residual PnL warnings reduced to debug level with compact summary (was logging all order IDs every cycle at WARNING level).
- Health summary now includes realized PnL sum when fills > 0 (e.g., `fills=3 (pnl=+12.50)`).
- Startup banner now shows "TWEL" (Total Wallet Exposure Limit) instead of "Exposure" to clarify it's a limit, not current exposure; long+short mode shows both limits (e.g., `TWEL: L:125% S:85%`).
- Synthetic candle replacement logs now prefixed with `[candle]` for easier filtering.

### Added
- `openpyxl` added to `requirements-live.txt` (required for Bitget archive XLSX parsing).
- `CandlestickManager.needs_ema_recompute(symbol)`: check if EMAs should be recomputed due to synthetic→real data replacement.
- `CandlestickManager.clear_synthetic_tracking(symbol)`: clear synthetic timestamp tracking after warmup completes.
- `live.warmup_jitter_seconds` (default 30): random delay before warmup to prevent API rate limit storms when multiple bots start simultaneously.
- `live.max_concurrent_api_requests` (default null): optional global concurrency limit for CCXT API calls via CandlestickManager's network semaphore.
- `backtest.maker_fee_override` (default null): optional backtest/optimizer maker fee override (part-per-one) to replace exchange-derived fees.
- `live.enable_archive_candle_fetch` (default false): opt-in to use exchange archive data for candle fetching in live bots; disabled by default to avoid potential timeout issues. Backtester always enables archive fetching regardless of this setting.

## v7.6.1 - 2026-01-03

### Testing
- Added comprehensive test coverage for HLCV preparation module (16 tests covering 1,017 lines of production code)
- Added comprehensive orchestrator integration tests (19 tests for order accuracy, edge cases, multi-symbol coordination)
- Added warmup utilities test coverage (20 tests for EMA warmup calculations and edge cases)
- Improved Rust stub in conftest.py with correct parameter signatures and orchestrator JSON API support
- Total: 55 new tests, bringing test suite from ~420 to 477 passing tests

## v7.6.0 - 2026-01-03

### Added
- Shared Pareto core (`pareto_core.py`) with constraint-aware dominance, crowding, and extreme-preserving pruning; reused by ParetoStore.
- Canonical suite metrics payload now shared by backtest and optimizer; suite summaries include the same schema as Pareto members.
- Targeted Pareto tests to ensure consistency.
- KuCoin exchange-config regression tests covering hedge-mode setup and leverage/margin configuration (guards CCXT upgrades).
- Pareto explorer: added configurable “Closest config metrics” dropdown so users can choose which metrics are shown in the Closest Config table, defaulting to scoring/limit metrics.
- `live.balance_override` setting/CLI flag to pin balance to a fixed value instead of fetching from the exchange (off by default).
- Fill events manager: added Gate.io support via ccxt trade fetcher.
- Rust build pipeline: pre-import staleness checks with skip/force/fail flags, shared helpers, and a `scripts/check_rust_extension.py` reporter; added tests for staleness detection.
- Rust compile flow now less noisy in normal operation (debug lock prints removed); compile attempts still logged when rebuilding.
- Balance hysteresis now applied centrally in core bot update_balance; exchange fetch_balance implementations return raw balances.
- Added configurable `live.balance_hysteresis_snap_pct` (default 0.02); set 0.0 to disable balance hysteresis entirely.
- Optimizer: bounds now support optional step size `[low, high, step]` for grid-based optimization; stepped parameters stay on-grid through sampling, crossover/mutation, and Pareto storage.
- Live: added `live.candle_lock_timeout_seconds` to control how long CandlestickManager waits for per-symbol candle locks when multiple bot instances share the same cache (default 10s).
- Rust orchestrator JSON API for unified order planning across live and backtest.
- Backtest HLCV preparation pipeline now routes through CandlestickManager with shared warmup utilities.

### Changed
- Backtest fills now include signed `wallet_exposure` and `twe_long`/`twe_short`/`twe_net` (replacing the previous `total_wallet_exposure` fill column).
- Pareto explorer: default metrics for X/Y/histogram, scenario comparison, param scatter, correlation heatmap, and Closest Config now derive from `config.optimize.scoring` and `config.optimize.limits` instead of first-alphabetical metrics; Closest Config table no longer shows raw *_mean/_min/_max/_std stat columns by default.
- Suite summaries are leaner: redundant metric dumps removed; canonical metrics schema persisted alongside per-scenario timing.
- Pareto pruning preserves per-objective extremes when enforcing max size.
- Hyperliquid combined balance/position caching test isolated stubs to avoid polluting the rest of the suite.
- Separated `fetch_positions` and `fetch_balance` responsibilities across all exchange wrappers (each now returns only positions or only balance) and added `update_positions_and_balance()` helper in the core bot to refresh both concurrently.
- `update_positions_and_balance()` now runs balance and positions concurrently, logs position changes after both complete, and then emits a single balance-change event so equity logging always uses fresh positions.
- KuCoin `get_order_execution_params` now aligns with the latest CCXT payload requirements so orders always include the correct margin/position parameters after the CCXT upgrade.
- Added Pareto regression test to ensure per-metric extremes remain present after front pruning.
- Metric adg_pnl now includes fees paid, effectively making it net pnl instead of gross pnl.
- Risk management docs refreshed and consolidated; new notes on unstucking, WEL/TWEL enforcers, and conditional stop-loss concepts.
- Balance updates now keep the previous value on fetch failures (no more transient zero balances); warnings are logged and the standard restart-on-errors flow handles persistent issues.
- EMA log spam reduced: volume/log-range EMA summaries only emit when rankings change, keeping live logs quieter.
- Suite configuration is canonical under `backtest.suite` for both backtesting and optimizer runs; `optimize.suite` (if present) is ignored and removed during config normalization.
- Live orchestrator compare mode now derives all EMA inputs from a single per-symbol candle snapshot (1m + 1h), reducing redundant candle-lock contention and false compare failures in multi-bot deployments.
- Live order generation now runs exclusively through the Rust orchestrator; legacy Python order planning paths are removed.
