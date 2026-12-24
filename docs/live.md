# Running the bot live

Start with a private copy of the [maintained config template](config_workflow.md). Set
`live.account.user` to the account entry in your local credential file. Review which sides are
enabled, their approved coins and exposure limits, and the intended live position modes.

```bash
passivbot tool live-config-preflight configs/private/live.json
```

This offline check summarizes effective settings. Backtest the intended config, then use
`passivbot live configs/private/live.json` when ready for live exchange access. A live run can
change account settings and submit or cancel orders. For an offline smoke test use the
[fake live harness](fake_live.md).

Exchange-specific setup is available for [Lighter](exchanges/lighter.md),
[Binance Portfolio Margin](exchanges/binance_portfolio_margin.md), and
[Hyperliquid](hyperliquid_guide.md), including [stock perpetuals](stock_perps.md).
For HSL-enabled deployments, follow the [HSL live checklist](hsl_live_validation.md).

## Candle request pacing

Concurrent candle reads share the bot's exchange-specific pacing and rate-limit
backoff. Increasing `live.startup.warmup_concurrency` can overlap slow responses,
but queued requests still wait for the next permitted start. Queue time counts
toward the candle acquisition budget.

## Checking candle gaps on disk

In `candle.coverage_checked` events, `raw_missing_candles` counts absent rows on disk.
Subtract `verified_no_trade_missing_candles` to get `missing_candles`, the unresolved
count behind the warning. A missing tail still warns even with a no-trade marker.
Tail slack skips the newest buckets without extending the required history.
This audit does not change order eligibility.

## Hourly strategy inputs

A disabled side only needs hourly strategy candles while it holds a position on
that symbol. Its inherited settings alone no longer trigger hourly downloads or
disk coverage warnings. Startup gives held positions first access to the hourly
request budget, ahead of flat symbols with resting orders. Warmup can finish
before all inputs are available. Planning checks the actual values and rotates
which held symbol gets the first hourly request on subsequent passes.
On exchanges with request spacing, each held symbol that needs the latest hour
gets a turn for one page before deeper history repair, while the shared request
budget lasts. If the first request fails, the bot can retry after the other
symbols get a turn. Exchange rate limits still apply. The bot checks for
corrections to shared hourly files before using them.

Ordinary minute repairs batch nearby gaps without expanding a small gap
to the whole UTC day. A timeout preserves progress on earlier empty pages so
unavailable history need not consume the budget every cycle. Up to one page
of missing minutes after the last observation stays eligible for late publication.
Older gaps still follow the usual retry limits.

When Forager selects a new symbol for normal trading, warmup refreshes its
one-minute candles. If the strategy needs hourly candles, warmup reuses
complete local history and requests missing hours with adjacent candles
for overlap. If the exchange previously returned only newer history,
the bot can wait up to 24 hours before retrying the missing start of
the window. If earlier candles arrive, any part of that gap now between
observed candles becomes eligible five minutes after the original request.
The bot retries other internal gaps after five minutes. It also
uses five minutes if an empty response covers an hour already in the cache.
If a check finds no newer hourly candle, Forager can wait up to 15 minutes
for the latest hour while continuing to request other hours as they become due. The bot can still
request newer pages and newly closed hours. If earlier hourly history exists,
the bot can retry the latest closed hour immediately, even when the previous
request covered only that hour.
For held positions, the first hourly request can start partway through
the window. If that page starts with missing hours and returns later candles,
the next pass can request the gap with an earlier candle to check for a
no-trade interval before applying the retry delay.
The missing hours do not count toward required EMA coverage.

When a successful poll finds no candle for the latest closed minute,
ordinary reads can share that result for two seconds. The bot still
saves corrections to earlier candles. A new minute or an urgent
boundary poll can trigger another request sooner. Routine overlap lets
the bot pick up late candles. During historical repair, the original
poll counts gaps it checked between observed candles, even if both were
already cached. The same read skips those gaps during the next repair step.
Sharing a poll uses no additional retries.

Forager can wait up to 15 minutes before checking a quiet candidate again.
The check must cover the missing tail without finding a newer candle. If the
exchange returns new candles but the latest one is still late, Forager keeps
its usual refresh schedule. Unchecked gaps and recorded gaps due for retry
can trigger a check sooner. Held positions skip the wait.

A missing minute supplies no price or volume. On KuCoin, the bot can use
the candle just before the ranking window to check a gap at the start.
The exchange must return both surrounding candles together to confirm
a no-trade interval.

If the newest hourly candle is late, a held symbol can use the full set of 60 observed
minutes for its hourly log-range EMA during the first two minutes after the hour.
If the hourly request times out, the bot checks local history once without extending
the request budget. A missing longer span leaves covered shorter spans available.
The next read checks for the native candle again. Look for `held_hour_rollups` in
`ema.fallback_used` events. Missing or synthetic minutes cannot supply this preview.

## Checking live memory

The bot automatically stores large, ordered candle gap histories compactly
in memory. This needs no marker or cache migration. At the configured
`logging.memory_snapshot_interval_minutes` interval, inspect structured
`resource.memory_snapshot` events. The optional `footprint` object shows
how many retained gap rows are packed and how many fills are loaded. On
Linux, compare proportional resident memory and proportional swap over
time. A flat RSS can hide increasing swap. Routine samples stay off the
console unless RSS changes by at least 25 percent.

## Optional candle index compression

Large one-minute gap histories can dominate disk writes even when a refresh
changes only a timestamp. Compression is off by default. It affects how the
cache stores gap metadata and leaves the candle shards and retry rules unchanged.

**Upgrade all readers and writers sharing this cache first.** Older versions
cannot read compressed indexes. Custom tools can call `candle_index.expand_index`
on the parsed JSON to recover the ordinary mapping.

To enable compression, create an empty file named `.compress-known-gaps` in
the OHLCV root (normally `caches/ohlcv`) before starting the bot. Each manager
checks once at startup. Existing files are converted on their next ordinary
save if the gap array is between 64 KiB and 16 MiB and compression saves space.
Removing the file and restarting turns off compression for future writes.

Before downgrading, stop all users of the cache, remove the marker and use
the current version to expand any remaining compressed indexes. From a source
checkout, run

```bash
PYTHONPATH=src python -m candle_index --expand caches/ohlcv
```

Specify the OHLCV root containing the exchange directories. The converter
does not follow links inside that root. For a linked exchange, timeframe or
symbol directory, restore the real directory at its usual depth for conversion
and restore the link layout afterward. Passing an exchange directory as the
root would miss its indexes. Wait for successful completion before starting
older software. If interrupted, rerun the command. It skips plain
indexes and replaces each compressed file atomically. Use the same account
as the cache writer. The converter preserves file mode and ownership. If an
index fails to convert, the command reports the path, continues with other
indexes and exits unsuccessfully. Restore damaged metadata from a trusted
matching cache backup or rebuild it from verified history before retrying.
Do not discard gap records to force a downgrade.

## Logging

`passivbot live` now writes its console log stream to a timestamped file under `logs/` by default.
It also refreshes `logs/{user}.log` as a stable alias to the current run's logfile, which is useful
for monitor tooling that wants a fixed path per bot. This behavior is controlled from
`config.logging`:

On Windows without symlink privileges, the stable path is a small text pointer containing the
absolute timestamped-log path. Passivbot's monitor tooling resolves that pointer automatically and
continues following it when a later run refreshes the stable path.

- `logging.persist_to_file = true` keeps on-disk live logs enabled
- `logging.dir` chooses the target directory for both the timestamped archive and the stable alias
- `logging.rotation`, `logging.max_bytes_mib`, and `logging.backup_count`
  control file rotation, which is enabled by default for new/generated configs

Disable file persistence only if you explicitly want console-only live logging:

```json
"logging": {
  "persist_to_file": false
}
```

## Concurrent Passivbot Protection

The live bot now watches for newer open orders that look like Passivbot-managed orders but were not
emitted by the current runtime. Manual/non-Passivbot orders are ignored, and older inherited orders
are ignored as well.

If this detection fires repeatedly within its rolling window, the bot stops itself to avoid two
Passivbot instances silently competing on the same account.

If you see this stop condition, first check for:

- another Passivbot process on the same machine (`tmux`, `screen`, background shell, `systemd`, etc.)
- another host or VPS using the same exchange user / API key
- an old bot instance that was restarted elsewhere and is still running

## Take-profit grid updates

When the bot redistributes a profitable grid across nearby prices, it can replace
one level at a time. Each resting level must correspond to exactly one current grid
price within `order_match_tolerance_fraction`. The bot starts with the largest
quantity reduction, checks exchange orders again and refills the missing level
before retiring another. A distinct price tick or quantity lot no longer triggers
the 15-second duplicate delay against a confirmed, unfilled strategy close.

This can take more refreshes to finish. Other levels can remain available while an
update waits for confirmation. A fill, changed strategy, ambiguous pairing or risk
action can change the next plan. A single level can still leave a gap between
cancellation and replacement.

For a single trailing close, the bot confirms cancellation and checks the account
before placing a replacement. Within the same minute it can reuse an EMA after
checking the completed candles again. The bot requests current quotes and reruns
the strategy and risk checks. A fill or a change in risk limits can change the
replacement or rule it out.

## Cancellation updates

An exchange can report zero remaining quantity when it cancels an unfilled order.
If the private order stream also reports zero filled and the update matches the bot’s
cancellation, the bot can continue independent writes while it waits for the next
open-order snapshot to confirm removal. A partial fill, conflicting quantities or
uncertain identity still trigger a full account and fill refresh.

## Fill confirmation

Passivbot still fetches fresh fills after a position change. When new fills follow the
known history and the next fetch only repeats them, the bot can reuse the position and
PnL calculations. A correction to an earlier fill, including its fee or realized PnL,
triggers reconstruction.

### Trailing after a delayed fill refresh

When Passivbot first sees a held position or its size or entry price changes, it
waits up to 15 seconds for fill confirmation. It then uses a provisional start
time for trailing extrema. A later refresh can confirm a cached execution even
if it finds no new fills. A correction to the entry price alone can still
confirm the same fill. When the evidence matches the same position, the bot
rebuilds extrema from the first whole minute after the fill, including earlier
highs and lows that the provisional window skipped. Missing candles can still
make the result approximate. Orders follow the current strategy and risk checks
throughout, so a resting order can change before confirmation.

## Missing entry orders

An exchange can acknowledge an entry and then omit it from open orders before its fill and
position update arrive. Passivbot pauses new entries for up to five minutes from the first
unexplained absence, even with entry cooldown disabled. In hedge mode this affects only that
side of the symbol. In one-way mode it affects both directions on the symbol. Closes,
cancellations and independent entries keep their usual checks.

Look for `execution.entry_confirmation` events. A matching resting order, confirmed cancellation
or matching fills reflected in the position can end the wait early. An unresolved absence keeps
fill polling on its active schedule. When an exchange omits canceled quantities, a successful
targeted cancel can use the reported resting quantity after a fill check started after the
latest cancel reply and any later sighting. The bot retains the largest confirmed fill even
if later order or fill data shows less. If the order disappears and then returns, a
subsequent disappearance needs a new cancellation or confirmation of a full fill.
On Bitget UTA futures, the bot checks the resting size (`qty`) and cumulative fills
(`cumExecQty`). A zero quote amount alone does not delay a replacement.

On Lighter, the bot checks reported partial fills even if the remaining quantity was rejected.
A Lighter cancel confirms only removal. For an unfilled or partially filled entry, three consecutive
order and fill refreshes must agree on the executed quantity. If the position disagrees with a
partial fill, the count starts over. A fill racing a cancel may
still arrive late. An order removed by the venue without a matching cancel or fill, including a
late post-only rejection, can pause entries for the full five minutes.

An `expired` warning means the next eligible plan can proceed using current exchange data.
Check the exchange's order and fill history if this recurs. A process restart loses this
in-memory check.

## Stops after order creation failures

The bot exits with status 1 after sustained create failures or an explicit Hyperliquid
API-wallet rejection. See the `execution.create_health` event for the stop reason.

Bybit `110007` (insufficient available balance) and Bitget UTA `25203` (insufficient
margin) pause entries for the affected symbol and position side for 60 seconds.
These entry rejections count toward neither the restart budget nor the sustained
failure streak. Closes and cancellations remain eligible. The bot checks the current
plan again after the delay. If warnings persist, check available margin, including
margin reserved by open orders.

A supervisor configured to restart on failure can still launch another process. Configure
a restart delay and a retry limit so a persistent authorization failure does not cause
an endless restart loop.

## Custom Exchange Endpoints

Some integrations require routing REST traffic through an intermediate service
before it reaches the exchange. Passivbot supports this via a JSON configuration
file located at `configs/custom_endpoints.json`.

### 1. Create the config file

Copy the example file and edit it:

```sh
cp configs/custom_endpoints.json.example configs/custom_endpoints.json
```

Populate the file with the proxy endpoints. A minimal Binance USDT‑margined
futures override might look like:

```json
{
  "defaults": {
    "disable_ws": false,
    "rest": {
      "rewrite_domains": {},
      "url_overrides": {},
      "extra_headers": {}
    }
  },
  "exchanges": {
    "binanceusdm": {
      "disable_ws": true,
      "rest": {
        "rewrite_domains": {
          "https://fapi.binance.com": "https://proxy.example.exchange"
        }
      }
    }
  }
}
```

- `rewrite_domains` swaps the original host while preserving the API path. Any
  ccxt URL starting with `https://fapi.binance.com` will be routed through the proxy.
- `disable_ws` prevents websocket initialisation if the proxy does not provide
  matching websocket endpoints.

### 2. Start the bot

When `configs/custom_endpoints.json` exists, the overrides are loaded automatically.
The CLI also accepts an explicit path or can disable overrides entirely:

```sh
# Use custom endpoints from a specific file
passivbot live --custom-endpoints configs/custom_endpoints.json configs/your_config.hjson

# Disable overrides even if the file exists
passivbot live --custom-endpoints none configs/your_config.hjson
```

Set `live.api.custom_endpoints_path` in your existing v9 config to select the same file by default.
A CLI argument overrides this field. Relative paths are interpreted from the launch directory.

```json
"live": {
  "api": {
    "custom_endpoints_path": "configs/custom_endpoints.json"
  }
}
```

### 3. Confirm during startup

Check the startup summary for the selected config source and WebSocket mode. A proxy can
receive authenticated REST traffic. Use an endpoint you trust and keep private headers and
URLs out of public diagnostics.

> **Note:** The override file only affects REST endpoints. Websocket sessions are
> skipped when `disable_ws` is `true`; otherwise Passivbot continues to connect
> directly to the exchange websocket hosts. When websockets are disabled the bot
> still refreshes orders and positions on its normal schedule via REST polling,
> so trading continues—only the `watch_orders` push updates are suppressed.
