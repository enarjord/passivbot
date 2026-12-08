# Binance Exchange Contract

Venue-specific contract. Shared exchange rules, validation, and broker attribution live in
[exchange integrations](../exchange_integrations.md); trading-critical failure semantics live
in [the error contract](../../error_contract.md).

## USD-M book quotes and symbol setup

Use the midpoint of the finite positive bid and ask from the book-ticker endpoint as the
reference price. A row without two valid endpoints does not supply a book reference price.

Apply the requested margin mode before setting leverage. Accept CCXT's explicit
`MarginModeAlreadySet` outcome and propagate other margin-mode and leverage failures so
the symbol remains eligible for configuration retry.

## Portfolio Margin

`account_type=portfolio_margin` (or `pm`) selects the Binance PM adapter while
retaining the canonical exchange identity `binance`. Its supported domain is
USDT collateral and USDT-settled UM perpetuals, without margin debt, interest,
negative balances, other collateral/settlement assets, or CM positions.

Every balance snapshot requires complete raw PAPI balance rows and an independent
all-CM-position-risk response. Within that domain, return USDT `totalWalletBalance`
only after validating its debt-free wallet components. USD-valued account equity
is not a wallet balance and must not be passed to Rust as one. Missing, malformed,
non-finite, inconsistent, or unsupported facts propagate or fail explicitly.

Raw UM position rows feed Binance normalization; realized-PnL and commission
income queries use PAPI UM history. Private orders use existing REST polling.
Preserve Binance broker fields, hedge position sides, and required configuration
failure propagation at the actual CCXT request boundary. See the
[PM guide](../../../exchanges/binance_portfolio_margin.md) for validation and limitations.

## Staged account reads

The startup sweep reads positions before discovering open orders. Later staged
reads overlap balance, positions, and orders for known symbols. A newly held
symbol within the order market scope gets a targeted order read if the first
batch did not cover it. The open-order packet spans from the first batch through
completion of the symbol scope and any follow-up order batch.

Scheduled fills can overlap the account reads. Resolve newly observed position
and order symbols through the fill symbol resolver and fetch omitted trade
symbols within the original time window before publishing the fill batch.

## Fill history

USD-M income and user-trade history certify coverage only for a proven page. A
short page completes its requested window. The next request, if needed, begins
one millisecond after that window ends. A full page overlaps its maximum timestamp
and deduplicates. An omitted time range
that returns a short page is the endpoint's complete default recent window. A
full omitted-range page is not trusted as a prefix: the fetcher re-reads an
explicit window from seven days before now through now plus one hour. A
saturated millisecond, a missing timestamp, a row outside that window, stalled
pagination, a symbol-provider failure, and a shutdown error stay unproven. An
omitted range does not prove `history_scope=all`. `set_history_scope("all")`
is refused for Binance, including case and surrounding whitespace, and does not
change the cached scope. A persisted `history_scope=all` is also ignored on
read and reported as `unknown`, so it does not certify full history. After a
completed trade sweep, routine idle incremental polls that observe no unseen
income events and no staged symbols may skip per-symbol `fetch_my_trades`
sweeps while preserving provider-error propagation; startup, lookback proofs,
bounded gap repairs, confirmation refreshes, pending position/fill settling,
and any unseen income event still sweep all live symbols. See
[fill events](../fill_events_manager.md).
