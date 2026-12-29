# Monitor Relay

Passivbot's monitor stack is split into two layers:

1. The live bot can publish local monitor artifacts under `monitor/<exchange>/<user>/`.
2. The relay can auto-discover those artifacts and expose them over a read-only HTTP/websocket interface for local tools.

## Reading fill amounts

Add the signed quote `fee` to gross `pnl` to obtain net realized PnL. Paid fees
are negative and rebates positive. The initial fill can precede a final income or
fee update. For a revision to a fill credited during this run, match the structured
`fill.corrected` event by `fill_id_hash`. Use the latest amounts for that fill.
The initial history row remains unchanged. Health totals apply the difference once.

## Start The Relay

```bash
passivbot tool monitor-relay --monitor-root monitor
```

Direct script usage also works:

```bash
python src/tools/monitor_relay.py --monitor-root monitor
```

Default bind address is `127.0.0.1:8765`.

Browser WebSocket connections must use an allowed origin (scheme, host, and port). By default,
the relay allows localhost, loopback addresses, and the configured bind host on its bind port.
For an authenticated HTTPS reverse proxy, add `--allowed-origin https://monitor.example.com`
and preserve the public `Host` header. Repeat this option for additional public origins.
Forwarded headers do not grant trust. HTTP requests also require an allowed host to prevent
DNS rebinding. Native clients without an `Origin` header remain supported on allowed hosts.
The relay does not authenticate clients. Keep it on loopback or behind authenticated access.
Monitor files and the relay feed can contain account, position, and order details. Keep these
operator data private and share sanitized reproductions for public issue reports.

The relay is intended to be a single long-running process per repo checkout:

1. Start it before or after any bot.
2. It auto-detects active monitor publishers under `monitor/`.
3. It keeps relaying as bots start, go briefly quiet, stop, or restart.
4. One relay can fan in any number of bots from the same repo.
5. Bot presence is sticky: bots move from `active` to `stale` before they are pruned, so short quiet periods do not flicker the feed or dashboard.

## Endpoints

- `GET /health`
  - Returns discovered monitor roots, relay presence status (`active`, `stale`, `offline`), and relay health metadata.
  - `stream_reads` separates `poll` and `replay` since relay startup. Each reports decoded object rows, invalid JSON and non-object counts, plus the latest skipped row location. The zero-based byte offset refers to the reported file identity. The previous valid sequence is local to that read and can be null. Replay can count the same row repeatedly. These counters do not confirm downstream delivery.
  - `last_cycle_age_ms` and `trading_stalled` describe the last completed trading cycle independently of monitor file activity. Trading is stalled after five minutes. Both fields are null when there is no usable cycle timestamp.
- `GET /snapshot`
  - Returns the latest snapshot envelope for one selected bot when `exchange` and `user` are provided.
  - Otherwise returns a `snapshot_bundle` containing the latest snapshot envelopes for all visible bots (`active` + sticky `stale`).
- `GET /dashboard`
  - Serves a static browser dashboard bootstrapped from the same relay contract.
- `GET /ws`
  - With `exchange` and `user`, streams one selected bot.
  - Without filters, sends startup snapshots for all visible bots, replays recent messages across all visible bots, then streams live updates from all visible bots on one websocket.
  - All snapshot, event, and history messages carry `exchange` and `user` so consumers can differentiate bots.
  - The relay waits for a newline before delivering each event or history row. If the newline arrives after the relay checks the file size, the row waits for the next poll.
  - A replaced current stream can send `resync_required` before continuing with the new segment. Consult rotated files for missed history.

## Notes

- The relay is read-only. It does not mutate monitor artifacts.
- The websocket stream is intended for local dashboards, TUIs, replay tooling, and other fan-in consumers.
- The browser dashboard and TUI both consume the same read-only `/snapshot` + `/ws` surface.

## Web Dashboard

The relay also serves the main browser monitor:

```bash
passivbot tool monitor-web
```

If you prefer to manage the relay yourself:

```bash
passivbot tool monitor-relay --monitor-root monitor
```

Current behavior:

1. Connects to the aggregate `/snapshot` + `/ws` relay feed for all visible bots
2. Shows a dense overview card for every visible bot discovered by the relay
3. Lets operators click any bot card to focus it without restarting the dashboard
4. Keeps a focused-bot detail view for summary, focus, positions, trailing, forager, unstuck, recent events, recent ticks, and recent orders
5. Preserves a separate symbol focus inside the currently selected bot
6. Marks temporarily quiet bots as `stale` instead of dropping them immediately, and only prunes them after a longer offline timeout
7. Accepts optional `exchange`, `user`, and `symbol` query params for initial focus only; the dashboard still consumes the multiplexed relay feed

Example initial-focus URL:

```text
http://127.0.0.1:8765/dashboard?exchange=bitget&user=bitget_01&symbol=BTC/USDT:USDT
```

### Entry Distance %

The browser monitor and TUI display signed price change from average entry. For either side,
a favorable move is positive and an adverse move is negative. The monitor uses its snapshot
last price and carries the scale-one `signed_entry_distance_fraction` in each measured position row.
Rows without usable prices omit the field. A value of `-0.02` displays as `-2.00%`. Historical
records named `price_action_distance` use the former adverse-positive sign. See
[numeric names and units](ai/numeric_conventions.md#quantities).

### Reading trade readiness

When a bot appears to wait, compare the observations for the same bot and symbol.

1. Check the last ordinary Rust computation's status and input age in the `ordinary` snapshot.
   A computed plan precedes write admission. Its captured quote and account inputs may have
   expired or been superseded even if the relay remains active.
2. Check `hsl` separately for the most recent protective observation. An HSL reading can come
   from a different capture than the ordinary plan. An unavailable reading and a current GREEN
   assessment represent different states.
3. Check `ordinary.pending_confirmations` for the account surfaces still awaiting a refresh.
   For a connector skip with `state_change_detected`, check the `execution.create_skipped`
   event's `denial_stage` and `denial_predicate` when available. A quote can expire while
   an unrelated fill confirmation is pending.
   Order submission, authoritative order acknowledgement, and a fill are distinct events.
   Use the account and fill observations to confirm what actually happened.

See [monitor persistence](ai/features/monitor_persistence.md) for field semantics and
[monitor tools](tools.md#monitor-tooling) for local event queries and smoke reports.

## Terminal TUI

The repo also includes a minimal terminal reader against the relay:

```bash
passivbot tool monitor-tui --relay-url http://127.0.0.1:8765
```

When multiple monitor roots are available on the relay, select one bot explicitly:

```bash
passivbot tool monitor-tui \
  --relay-url http://127.0.0.1:8765 \
  --exchange bitget \
  --user bitget_01 \
  --focus-symbol BTC/USDT:USDT
```

Current behavior:

1. Bootstraps current-state panels from `/snapshot`
2. Keeps recent events and price ticks live through `/ws`
3. Supports `focus`, `pause`, `resume`, `dump`, `clear`, `help`, `quit`, and `exit`
4. Renders a lightweight boxed terminal dashboard without reading bot memory or raw monitor files directly

## Monitor Dev Wrapper

For local monitor iteration there is also a convenience wrapper:

```bash
passivbot tool monitor-dev --exchange bitget --user bitget_01
```

Current behavior:

1. Reuses an existing relay if one is already healthy at the target `--relay-url`
2. Otherwise launches the relay automatically for local relay URLs
3. Selects the newest `logs/*.log` file by default unless `--log-file` is provided
4. Passes the selected bot log into the TUI for local tailing

Live bots now keep both:

- a timestamped per-run logfile under `logs/`
- a stable `logs/{user}.log` alias to the current run; without Windows symlink privileges this is a
  text pointer which the built-in monitor follows automatically

So local monitor tooling can either follow the stable per-user path explicitly or let `monitor-dev`
pick the newest logfile automatically.
