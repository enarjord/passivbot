# Passivbot v8.2.1

Released 2026-12-05.

`v8.2.1` is the final v8 patch release on `master` before the v9.0.0 cutover. The package version
is `8.2.1` and the config schema remains `v8.6.0`, making this a drop-in upgrade from `v8.2.0`.

## Fixes

- **Hyperliquid position flip and partial-close basis reconciliation (PR #2413).**
  - Within an explicitly covered fill suffix, carried and reduction-implied entry prices are now
    reconciled against explicit native `closedPnl` evidence using exact native remaining sizes
    after partial closes, preventing inaccurate reconstructed entry prices from leaving close
    orders waiting for position confirmation.
  - A reported zero realized PnL confirms a carried basis only at breakeven.
  - When native `closedPnl` is empty or omitted, replay falls back to the CCXT `pnl` value within
    the execution cohort while rejecting contradictory native and CCXT PnL values and requiring
    consistent native evidence to seed later timestamps.
  - Zero-crossing Hyperliquid executions are split into separate close and opposite-side opening
    legs with realized PnL on the close leg. Ordinary normalized execution fees are allocated by
    leg size with the exact remainder assigned to the opening leg so total fees are conserved,
    and legacy unsplit flip rows are restored from retained execution evidence when loading the
    fill cache.

## Compatibility And Upgrade

- **Drop-in from `v8.2.0`.** Config schema stays at `v8.6.0`. Existing `v8.2.0` configs,
  overrides, and caches require no schema migration or re-backtest.
- **Upgrading from `v8.1.0` or earlier.** Review the
  [v8.2.0 release notes](release_notes_v8.2.0.md) and follow its
  [upgrade checklist](release_notes_v8.2.0.md#upgrade-checklist) for the HSL and wallet-exposure
  changes introduced in `v8.2.0`.

## Rollback And Moving To V9

- `v8.2.1` supersedes `v8.2.0` as the latest tagged v8 release and recommended v8 rollback tag.
- Moving to v9 uses v9's explicit `passivbot tool migrate-config-v9` converter, which accepts the
  final `v8.6.0` schema (as well as tagged `v8.0.0` and `v8.1.0` schemas).

The complete v8 changelog and earlier release notes are listed in the
[release history](releases.md#release-history).
