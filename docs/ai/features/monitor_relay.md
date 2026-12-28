# Monitor Relay

## Contract

The relay is a read-only network view of [monitor files](monitor_persistence.md).
Keep relay failures contained to its process and bot behavior independent of relay availability.
The [operator guide](../../monitor.md) owns endpoints, origin configuration, and dashboard usage.

Before loading or sending data, require HTTP Host to match an allowed origin authority and any
WebSocket Origin to match an allowed origin. This prevents DNS rebinding and still permits
originless native clients. Configure proxy origins explicitly. Ignore forwarded headers for these
checks, which are separate from authentication.

## Delivery

Send the available snapshot envelopes first, then replay, then live event and history messages.
Prime existing current files through the last complete row at startup. Read the connection replay
tail with backward block reads from current files, independently of live poll offsets. Tail newly discovered and
rotated current files from the beginning. Skip unchanged files using identity, size, and modification
and change times. Before resuming a live byte offset, verify the opened file's identity and bounded
content samples at the start and just before the offset. When a previously tracked current
segment changes or its cursor becomes invalid, send `resync_required` with reason
`current_segment_changed` before sending rows from byte zero of the replacement. The monitor root
is authoritative for any rows in the rotated predecessor.

Presence checks reuse parsed manifests and snapshots until their file identity, modification time,
or size changes. An aggregate WebSocket stays subscribed to newly discovered bots even if only one
bot is present at connection time. Health and snapshot relay metadata expose
`last_cycle_age_ms` and `trading_stalled` independently of file-activity presence. Five minutes
without a completed outer cycle marks trading stalled. Unknown cycle timestamps give null for
both fields. Legacy snapshots can use the recorded ordinary-progress age when available.
The relay CLI disables per-request access logs.

Register the bounded live queue before sending snapshots and replay. Buffer new publications during
those sends and release the subscription on every exit. Replay and queued live delivery may overlap.
Queue overflow retains the existing resync-required signal during connection setup.
The request handler consumes WebSocket control frames while a separate sender publishes messages.
A disconnected client releases its subscription even if no new rows are available.

Warn and skip invalid JSON and non-object rows. Relay health separates live poll and replay
read counts. Each mode retains only its last parse failure with read time, stream path relative
to the monitor root, opened file identity, byte offset and the last valid sequence in the same
read if observed. Never retain row content or exception text in these diagnostics.
Replay counts include repeated reads and cannot establish subscriber delivery.

Log relay poll failures and continue because the monitor root on
disk remains authoritative.

Frame rows on LF within the size observed on the opened file at the start of each read.
An unterminated final row is an unfinished append, even if its bytes parse as JSON. Retain
its live byte offset and retry on the next poll after the file grows. Startup priming and
replay use the same boundary. Scan backwards in bounded blocks so a large unfinished append
does not need to be buffered. Split UTF-8 characters do not prevent delivery of preceding
complete rows.

Poll batches yield between groups of live messages to let subscriber writers drain during
event and history bursts. A subscriber that still overflows receives the resync-required signal.

The dashboard uses the aggregate feed. Query parameters only set initial client-side bot and symbol
focus. Keep its static reader small, read-only, and independent of bot internals.

## Validation

- snapshot, health, and static asset handlers without binding sockets
- aggregate snapshot and WebSocket without exchange and user selectors
- snapshot, replay, and live update ordering
- delivery of first entries in files created after relay startup
- multi-bot dashboard with initial-focus query parameters

## Key Code

- `src/monitor_relay.py`
- `src/monitor_dashboard_static/`
- `src/tools/monitor_relay.py`
- `tests/test_monitor_relay.py`
