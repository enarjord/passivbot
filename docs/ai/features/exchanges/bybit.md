# Bybit Exchange Contract

Venue-specific contract. Shared exchange rules, validation, and broker attribution live in
[exchange integrations](../exchange_integrations.md); trading-critical failure semantics live
in [the error contract](../../error_contract.md).


## Insufficient available balance on entry

A CCXT `InsufficientFunds` with Bybit [V5 `retCode` 110007](https://bybit-exchange.github.io/docs/v5/error)
on an explicit position-increasing order is a definitive rejection. Report it and defer
entries for that symbol and position side for 60 seconds. Check the in-memory deadline
before allocating batch capacity and again under the connector write lock. After expiry
or bot replacement, only a current plan can submit an entry. Never resize or replay it.

The submitted rejection requires account confirmation but does not consume the restart
budget or change the sustained create-failure streak. Retain normal handling for closes,
cancellations, ambiguous failures and all other codes.

## Broker referer header

Problem: Bybit broker attribution depends on the `Referer` header on order POST requests. CCXT derives this from `options["brokerId"]`, whose default may not be Passivbot.

Handling:

1. Set Bybit CCXT client `options["brokerId"]` from `broker_codes.hjson`.
2. Test that a signed `v5/order/create` request contains `Referer: passivbotbybit`.

## Closed-PnL pagination mismatch

Problem:

1. Supplying only `endTime` makes Bybit search the preceding seven days.
2. Deriving the next window from a sparse page's oldest row can skip records
   between that row and the current window boundary.
3. A time window may still contain more than one page.

Handling in Passivbot:

1. Partition the requested range into explicit contiguous windows shorter than
   seven days, passing both `startTime` and `endTime`.
2. Cursor-paginate each window to exhaustion before moving to the next older
   window.
3. Deduplicate by `orderId`.
4. Propagate endpoint and pagination-progress failures; incomplete closed-PnL
   history must not be treated as a successful fetch.

Primary reference: `src/fill_events_manager.py` (`BybitFetcher._fetch_positions_history`).

## Open-order pagination

Problem:

1. CCXT attaches Bybit `nextPageCursor` to one raw order before it sorts the
   parsed page, so the cursor can sit on an order already returned earlier.
2. A page shorter than the request limit can still carry a cursor.
3. Treating a repeated cursor, or a cursor that adds no orders, as completion
   publishes a partial open-order snapshot.

Handling in Passivbot:

1. Read every row's `nextPageCursor` before skipping duplicate order IDs.
   Follow one non-empty cursor even when the page is short. Stop on an empty
   page or when the page has no cursor, including a final overlapping page.
2. Request each page with `paginate` false so CCXT does not paginate again.
3. Require a list of dict rows with non-empty string order IDs. A non-string or
   blank cursor, two different non-empty cursors, a repeated cursor, a cursor
   that adds no new orders, or more than 1000 pages makes open orders
   unavailable.

Primary reference: `src/exchanges/bybit.py` (`BybitBot._do_fetch_open_orders`).
