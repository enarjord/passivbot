# Hyperliquid Exchange Contract

Venue-specific contract. Shared exchange rules, validation, and broker attribution live in
[exchange integrations](../exchange_integrations.md); trading-critical failure semantics live
in [the error contract](../../error_contract.md).


## Fill replay

The [fill events manager](../fill_events_manager.md#fill-refresh-replay-reuse) uses native
execution boundaries and verified history coverage to reconstruct weighted entry prices.
A raw flat opening can establish the basis of later additions on the same position side.
A verified partial close keeps that basis. Without one, its native `closedPnl` can
prove the basis, which then continues through later additions.

## Authoritative positions and minimum order value

Validate unified core and HIP-3 CCXT position rows before using exposure or unrealized PnL.
Explicit zero-contract rows contribute their required finite unrealized PnL to the unified
wallet calculation and are omitted from exposure. Held rows require positive finite contracts
and entry price and an explicit long or short side. Duplicate positions for the same symbol
and side make the snapshot unavailable.

When Hyperliquid rejects an order for its $10 minimum value, validate every word-boundary
`asset=` occurrence across the rejection status before updating the cached minimum cost for
subsequent plans. Update `min_costs` only when all explicit `asset=` tags parse to the same
full non-negative integer matching the submitted market's wire `baseId` (or for a single
untagged rejection unambiguously bound to a known submitted order), emitting
`execution.min_cost_attribution`. Malformed, conflicting, unknown, or unattributed/multi-status
untagged rejections emit a warning event without mutating `min_costs`, and the current
submission is reported as a failed create.

## HIP-3 asset-context quotes

HIP-3 quotes reconstructed from `metaAndAssetCtxs` use finite positive `impactPxs` `[bid, ask]`
when both sides are present and `bid <= ask`, labeled `hyperliquid_hip3_asset_ctx`. When one or
both impact sides are absent or zero, synthesize the missing side from the first finite positive
reference price in priority order (`midPx`, then `markPx`, then `oraclePx`), stopping once a
usable reference is selected, and label the quote `hyperliquid_hip3_mid_fallback`. Unusable
higher-priority reference fields (`bool`, negative, non-finite, or unparseable) are skipped with
a `DEBUG` `market.quote_diagnostic` event when a later reference rescues the quote, and unused
lower-priority reference fields do not suppress a valid quote. If a synthesized side on a finite
one-sided book would cross the known impact price (`bid > ask`), pin the synthesized side to
that known impact price while preserving the reference price as `last` (`last` may stay outside
`[bid, ask]`; the market snapshot and Rust planner consume the repaired `bid` and `ask` while
`last` remains the reported reference). A present invalid `impactPxs` side, a two-sided crossed
`impactPxs` pair (`impactPxs[0] > impactPxs[1]`), or an exhausted reference ladder with no
finite positive reference remaining fails closed (`None`) and emits a `DEBUG`
`market.quote_diagnostic` rejection event.

## Delayed sparse-tail candles

Hyperliquid may initially omit a recent no-trade minute and later publish an
authoritative flat candle with zero volume for that same timestamp. Passivbot
must not synthesize or permanently classify the initially absent row. Recent
tail gaps use time-spaced retries, remain unavailable meanwhile, and are removed
from `known_gaps` as soon as the authoritative row is persisted.

## Candle retention and held trailing positions

Hyperliquid's `candleSnapshot` endpoint exposes only the most recent 5,000
candles. A trailing position whose latest fill predates that 1m window therefore
cannot reconstruct its extrema from a fresh host. Preserve and transfer the
existing 1m candle cache when migrating such a live position. Passivbot must
keep trailing state unavailable if the exact range from the first whole minute
after the fill is not locally present; wider-timeframe candles or an
earliest-available reset are not parity-safe substitutes. Once that range is
dense, only the bounded non-persistent open-tail projection described in the
candlestick-manager contract may bridge delayed current candles.

## Create batch capacity

Hyperliquid selects risk-critical
orders first, then eligible ordinary reduce-only limit closes for uncovered positions, then
the remaining orders. Each tier retains its input order. An uncovered close needs a finite,
nonzero held size and position/fill synchronization permission for creation. Coverage uses
committed fetched open orders and the one-way symbol scope. Any resting close or ambiguous
order direction in that scope blocks priority.

Priority requires the captured account generation, epoch, and confirmed positions and
open-orders stamps to match the current account state, with required confirmations satisfied.
With the realized-loss gate enabled, native allocation determines the ordinary order.
The reservation uses the significant-figure price exchange finalization will submit.
Sell limits round up and buy limits round down, then to the price step. That rounding is
applied to the order once, during exchange finalization. The reserved loss and the exact
admission identity both use that executable price, including an unstuck close while the
loss gate is off. An order at any other price fails closed.
Same-scope cancels retain precedence. An uncovered close can use the first ordinary write ahead of unrelated cancels. Capacity applies after local admission. Selected orders still pass
the final transport checks. Postponed unrelated cancels can proceed before write confirmation
only when every priority create was deferred or its result proves no execution. Canceled and
expired creates require explicit zero executed quantity. Duplicate IDs, pending connector
recovery and uncertain execution keep the confirmation barrier in place. See [execution events](../live_events/execution.md#order-replacement-churn)
for deferred-close diagnostics.
