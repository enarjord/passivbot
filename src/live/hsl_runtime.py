"""Live factual snapshot -> shared Rust HSL decisions.

This adapter does no I/O and has no previous-decision input. Capture and evaluation
run without an await; async acquisition belongs before capture, execution after it.
Public runtime activation remains separately gated while orchestration is integrated.
"""

from dataclasses import dataclass, field, replace
from collections import Counter
import json
import math
import struct

import passivbot_rust as pbr

from config.hsl import FIELDS, engine, minutes_to_ms_half_up, native_hsl_mode, require_live_balance_support, require_live_runtime_support
from config.risk_memory import risk_bootstrap_horizon_minutes
from live.hsl_budget import BudgetObservations
from live.hsl_continuity import FactualReplays, continuity_status_decoded
from live.hsl_inputs import FillTape, capture_fills
from passivbot_exceptions import FatalBotException


@dataclass(frozen=True)
class PositionObservation:
    """An actual complete position read, never a reconstructed timestamp.

    A later identical account read need not erase an earlier still-fresh read
    which precedes a fill-tail fetch. The owner must discard this factual cache
    on account invalidation; the adapter also checks values and observation times.
    Omitted flat rows and the planner's explicit zero-size rows mean the same
    thing in a complete account response.
    """

    payload: str
    observed_ms: int
    generation: int
    revision: int = 0


def observe_positions(bot):
    source = bot._ensure_freshness_ledger().surfaces["positions"]
    return PositionObservation(
        json.dumps(
            sorted(
                (symbol, side, position["size"], position["price"])
                for symbol, sides in bot.positions.items()
                for side, position in sides.items()
                if position["size"] != 0
            )
        ),
        source.updated_ms,
        int(getattr(bot, "_account_invalidation_generation", 0)),
        source.revision,
    )


_ORDER_FACT_FIELDS = frozenset((
    "id order_id orderId orderID ordId custom_id customId client_order_id clientOrderId "
    "client_oid clientOid order_link_id orderLinkId clOrdId cloid text symbol side "
    "position_side positionSide qty size amount remaining filled price reduceOnly reduce_only "
    "type execution_type execution_priority order_type pb_order_type status timeInForce postOnly triggerPrice stopPrice "
    "posSide positionIdx ps is_reduce_only posMode holdMode holdSide positionId tradeQty dealAmount executedQty leavesQty clientId positionMode orderType tradeSide effect ctime orderStatus"
).split())


def known_open_order_buckets(bot):
    open_orders = getattr(bot, "open_orders", None)
    if isinstance(open_orders, dict):
        for symbol, orders in open_orders.items():
            if isinstance(symbol, str) and symbol and symbol == symbol.strip():
                yield symbol, orders


def resting_open_order_symbols(bot):
    return {
        symbol for symbol, orders in known_open_order_buckets(bot)
        if not isinstance(orders, list) or orders
    }


def _encode_open_order_fact(value):
    def fallback(value, parents):
        identity = id(value)
        if identity in parents:
            return ("reference", identity)
        if isinstance(value, dict):
            parents = parents | {identity}
            entries = sorted(
                (fallback(key, parents), fallback(item, parents)) for key, item in value.items()
            )
            return ("mapping", entries)
        if isinstance(value, (list, tuple)):
            parents = parents | {identity}
            return ("sequence", [fallback(item, parents) for item in value])
        try:
            return ("json", json.dumps(value))
        except (TypeError, ValueError, OverflowError):
            return ("opaque", identity)

    try:
        return json.dumps(value, sort_keys=True)
    except (TypeError, ValueError, RecursionError, OverflowError):
        # Preserve readable facts around malformed values without calling their
        # string conversion. Opaque objects are comparable within this process.
        try:
            return "fallback:" + repr(fallback(value, set()))
        except RecursionError:
            return f"opaque:{id(value)}"


def _order_fact(value):
    """Keep JSON's distinctions between scalar types and signed zero."""
    kind = type(value)
    if kind is str:
        return 0, value
    if kind is int:
        return 1, value
    if kind is float and math.isfinite(value):
        return 2, repr(value)
    if kind is bool:
        return 3, value
    if value is None:
        return 4, None
    # Non-finite floats and unusual/malformed nested aliases stay comparable
    # and still reach the reconciler for validation.
    return 5, _encode_open_order_fact(value)


def _order_fact_items(row):
    return tuple(
        (key, _order_fact(row[key])) for key in sorted(_ORDER_FACT_FIELDS.intersection(row))
    )


def observe_open_orders(bot):
    """Compare normalized order facts and the raw aliases used by reconciliation."""

    def projection(order):
        if not isinstance(order, dict):
            return (1, _encode_open_order_fact(order))
        info = order.get("info")
        return (
            0,
            _order_fact(order.get("timestamp")),
            _order_fact_items(order),
            isinstance(info, dict) and bool(info),
            _order_fact_items(info) if isinstance(info, dict) else (),
        )

    open_orders = getattr(bot, "open_orders", {})
    if not isinstance(open_orders, dict):
        return ((None, (2, _encode_open_order_fact({"invalid_container": open_orders}))),)

    facts = []
    for symbol, orders in open_orders.items():
        if not isinstance(symbol, str):
            facts.append((None, (3, _encode_open_order_fact({"invalid_key": (symbol, orders)}))))
        elif not isinstance(orders, list):
            facts.append((symbol, (4, _encode_open_order_fact({"invalid_bucket": orders}))))
        else:
            # Non-finite values still reach the reconciler for validation.
            facts.extend((symbol, projection(order)) for order in orders)
    return tuple(sorted(facts, key=lambda fact: (fact[0] is not None, fact[0] or "", fact[1])))


@dataclass(frozen=True)
class FillObservation:
    """Immutable normalized facts copied at successful remote-fetch completion."""

    manager: object
    start_ms: int
    tape: FillTape
    interval: tuple[int, int]


def enabled(bot):
    """Whether any configured scope can use HSL, including resolved overrides.

    Disabled HSL must not acquire or constrain history for ordinary trading.
    Check overrides even for currently unselected or flat coins: their history
    may still contribute a cooldown when they next become eligible.
    """
    mode = native_hsl_mode(bot.config["bot"]["portfolio"]["risk"]["hsl"]["scope"])
    if mode == "portfolio":
        return bot.config["bot"]["portfolio"]["risk"]["hsl"]["enabled"]
    if mode not in {"coin", "pside"}:
        raise ValueError("invalid HSL signal mode")
    for side in ("long", "short"):
        if bot.config["bot"][side]["risk"]["hsl"]["enabled"]:
            return True
        if mode == "coin" and any(
            value.get("bot", {}).get(side, {}).get("risk", {}).get("hsl", {}).get("enabled", False)
            for value in bot.coin_overrides.values()
        ):
            return True
    return False


def observe_fills(bot, interval):
    if not enabled(bot):
        return None
    now = int(bot.get_exchange_time())
    start = history_start_ms(bot, now)
    manager = bot._pnls_manager
    return FillObservation(
        manager,
        start,
        capture_fills(manager.get_events(start_ms=start), bot.c_mults),
        interval,
    )


def history_start_ms(bot, now):
    # Acquisition and factual retention are bounded. Compact native accounting
    # and lifecycle checkpoints preserve normal forward continuity.
    minutes, _ = risk_bootstrap_horizon_minutes(bot.config)
    minutes = max(minutes, require_live_runtime_support(bot.config))
    return max(0, int(now) - minutes_to_ms_half_up(minutes))


def observed_fill_interval(bot, tape, start, now):
    observation = getattr(bot, "_hsl_fill_observation", None)
    if (
        observation is None
        or observation.manager is not bot._pnls_manager
        or bot._pnls_manager is None
        or start < observation.start_ms
    ):
        return None

    def retained_facts(value):
        # Event order is not execution sequence. Expired facts cannot invalidate
        # the receipt of retained facts. Completeness diagnostics are facts too:
        # undated/unattributed rows and quality-only corrections cannot inherit a
        # successful acquisition interval from a different canonical tape.
        return (
            value.reasons,
            {
                (pair.symbol, pair.pside): (
                    pair.reasons,
                    Counter(
                        fill for fill in pair.fills if start <= fill.timestamp <= now
                    ),
                )
                for pair in value.pairs
                if pair.reasons
                or any(start <= fill.timestamp <= now for fill in pair.fills)
            },
        )

    return (
        observation.interval
        if retained_facts(tape) == retained_facts(observation.tape)
        else None
    )


@dataclass(frozen=True)
class Scope:
    mode: str
    pside: str | None = None
    symbol: str | None = None


@dataclass(frozen=True, slots=True)
class _SubmittedFacts:
    metadata: str
    start_ms: int
    now_ms: int
    slots: int
    exposed: bool
    drawdown_threshold_fraction: float
    cooldown_ms: int

    @classmethod
    def from_payload(cls, metadata, payload):
        snapshot = payload["snapshot"]
        return cls(
            metadata,
            snapshot["start"],
            snapshot["now"],
            payload["slots"],
            any(pair["position"]["size"] != 0 for pair in snapshot["pairs"]),
            payload["drawdown_threshold_fraction"],
            payload["cooldown_ms"],
        )


@dataclass(frozen=True)
class Request:
    scope: Scope
    metadata: str
    execution_type: str
    reasons: tuple[str, ...]
    price_grids: tuple[object, ...]
    mark_observed_ms: tuple[int, ...]
    replay: object = None
    _submitted: _SubmittedFacts | None = field(default=None, repr=False, compare=False)

    @property
    def payload(self):
        """Materialize a standalone reference/debug snapshot only on demand."""
        value = json.loads(self.metadata)
        for pair, grid in zip(
            value["snapshot"]["pairs"], self.price_grids, strict=True
        ):
            pair["prices"] = grid.values()
        return json.dumps(value, allow_nan=False)


@dataclass(frozen=True)
class Unavailable:
    scope: Scope
    reason: str


@dataclass(frozen=True)
class Decision:
    drawdown_threshold_fraction: float
    scope: Scope
    action: str | None
    execution_type: str
    payload: str
    reasons: tuple[str, ...]


class InvalidHslOutput(FatalBotException):
    """Malformed native intent is a fatal producer error, never unavailability."""


def _finite(value, *, positive=False):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and (not positive or value > 0)
    )


def _source_reasons(source):
    if source is None:
        return set()
    return {reason for tape in source.tapes for reason in tape.reasons} | {
        "candle_" + failure.stage + "_unavailable:" + failure.timeframe
        for failure in source.failures
    }


def _policies(bot, pairs):
    mode = native_hsl_mode(bot.config["bot"]["portfolio"]["risk"]["hsl"]["scope"])
    if mode == "portfolio":
        policy = dict(bot.config["bot"]["portfolio"]["risk"]["hsl"])
        if policy["enabled"]:
            yield Scope(mode), policy, 1
    elif mode in {"coin", "pside"}:
        for side in ("long", "short"):
            for symbol in (
                sorted(s for s, pside in pairs if pside == side)
                if mode == "coin"
                else (None,)
            ):
                policy = {key: bot.config["bot"][side]["risk"]["hsl"][key] for key in FIELDS}
                if symbol is not None:
                    # init_coin_overrides resolves authored identifiers to
                    # exchange symbols. Merge its canonical partial HSL block;
                    # bp's legacy global fallback expects removed flat keys.
                    policy.update(
                        bot.coin_overrides.get(symbol, {})
                        .get("bot", {})
                        .get(side, {})
                        .get("risk", {}).get("hsl", {})
                    )
                if policy["enabled"]:
                    # Coin budgets use configured slots, not current open bags or
                    # the number of symbols whose history happened to arrive.
                    slots = (
                        int(round(bot.bot_value(side, "n_positions")))
                        if mode == "coin"
                        else 1
                    )
                    yield Scope(mode, side, symbol), policy, slots
    else:
        raise ValueError("invalid HSL signal mode")


def capture(
    bot,
    quotes,
    candle_sources,
    *,
    symbols,
    now_ms,
    utc_now_ms,
    max_current_age_ms,
    fills_started_ms=None,
    fills_completed_ms=None,
    position_observation=None,
    use_observed_fills=False,
    target=None,
    observation_clock_offset_ms=0,
    account_clock_projector=None,
    fact_clock_projector=None,
    on_source_symbols=None,
):
    """Copy a current account cohort and canonical history into immutable requests.

    ``quotes`` are factual MarketSnapshots (UTC fetch times). Candle open and
    fill event times use the exchange clock; candle capture times use UTC. The optional fill interval is an
    observed remote fetch interval in UTC, never synthesized from a cache read.
    Missing interval evidence degrades lifecycle proof, not numeric evaluation.
    ``symbols`` maps each position side to its currently eligible symbols; it
    cannot grant a symbol eligibility on the opposite side.
    ``target`` optionally selects the one symbol/position side whose order needs
    permission; an aggregate scope still retains every contributing pair.
    ``positions`` must be the complete successfully committed account snapshot;
    an omitted symbol in that complete response is an observed flat position.
    Observation clocks share UTC by default. A synthetic harness may explicitly
    supply ``observation_clock_offset_ms``; two sampled wall-clock values never
    establish a clock-domain difference.
    An optional harness ``account_clock_projector(surface, revision, utc_ms)``
    maps independently recorded account receipts, preserving cached read identity.

    Missing current quotes are scoped before Rust. No part of a malformed Rust
    result can become a partial decision batch. Callers must not await between
    capture/evaluation and installing the resulting current permissions.
    """
    engine(bot.config)
    if (
        not isinstance(symbols, dict)
        or set(symbols) != {"long", "short"}
        or any(
            not isinstance(selected, (list, tuple, set, frozenset))
            or any(not isinstance(symbol, str) or not symbol for symbol in selected)
            for selected in symbols.values()
        )
    ):
        raise ValueError("HSL symbols require explicit long/short membership")
    if (
        any(type(x) is not int for x in (now_ms, utc_now_ms, max_current_age_ms, observation_clock_offset_ms))
        or max_current_age_ms < 0
        or (account_clock_projector is not None and not callable(account_clock_projector))
        or (fact_clock_projector is not None and not callable(fact_clock_projector))
    ):
        raise ValueError("invalid HSL capture clock")
    replays = getattr(bot, "_hsl_factual_replays", None)
    if replays is not None:
        retained = replays.prune(now_ms)
        budgets = getattr(bot, "_hsl_budget_observations", None)
        if budgets is not None:
            budgets.retain_scopes(retained)
    if not enabled(bot):
        return (), ()
    require_live_balance_support(bot.config, getattr(bot, "balance_override", None))
    start = history_start_ms(bot, now_ms)
    _, truncated = risk_bootstrap_horizon_minutes(bot.config)
    # Real account observations and exchange events both use UTC. Processing
    # between two clock reads is not a timebase offset. Synthetic harnesses
    # must provide their distinct observation projection explicitly.
    offset = observation_clock_offset_ms
    # An offset-only synthetic capture keeps quote freshness in UTC. Live
    # captures and individually projected receipts use the native clock too.
    check_native_mark_age = offset == 0 or fact_clock_projector is not None

    def fact_time(kind, receipt, observed_utc):
        if fact_clock_projector is None:
            return observed_utc + offset
        projected = fact_clock_projector(kind, receipt, observed_utc)
        if type(projected) is not int or not 0 < projected <= now_ms:
            raise ValueError("invalid projected HSL fact clock")
        return projected

    ledger = bot._ensure_freshness_ledger()
    balance_state, position_state = (
        ledger.surfaces[key] for key in ("balance", "positions")
    )
    if position_observation is not None:
        current = observe_positions(bot)
        if (
            not isinstance(position_observation, PositionObservation)
            or position_observation.payload != current.payload
            or position_observation.generation != current.generation
            or type(position_observation.observed_ms) is not int
            or not 0 < position_observation.observed_ms <= current.observed_ms
            or type(position_observation.revision) is not int
            or not 0 <= position_observation.revision <= current.revision
        ):
            raise ValueError(
                "position observation does not match current account facts"
            )
        position_state = replace(
            position_state, updated_ms=position_observation.observed_ms,
            revision=position_observation.revision,
        )
    balance = bot.get_raw_balance()
    events = (
        bot._pnls_manager.get_events(start_ms=start)
        if bot._pnls_manager is not None
        else []
    )
    tape = capture_fills(events, bot.c_mults)
    if use_observed_fills:
        if fills_started_ms is not None or fills_completed_ms is not None:
            raise ValueError(
                "cannot combine observed fills with a supplied fill interval"
            )
        interval = observed_fill_interval(bot, tape, start, now_ms)
        if interval is not None:
            fills_started_ms, fills_completed_ms = interval
    by_pair = {(p.symbol, p.pside): p for p in tape.pairs}
    # Old flat history is intentionally outside the configured authority window.
    relevant = {
        (p.symbol, p.pside)
        for p in tape.pairs
        if any(start <= f.timestamp <= now_ms for f in p.fills)
    }
    held = {
        (symbol, side)
        for symbol, sides in bot.positions.items()
        for side, position in sides.items()
        if position["size"] != 0
    }
    # Keep held symbols first. For flat history, recency orders cache work
    # only. Rust still determines gross flattening and cooldown qualification.
    if on_source_symbols is not None:
        active = {symbol for symbol, _ in held}
        latest = {symbol: 0 for symbol, _ in relevant if symbol not in active}
        for key in relevant:
            symbol, _ = key
            if symbol in active or symbol in candle_sources:
                continue
            # Only first-time local reads need a priority. Skip rescanning
            # already acquired symbols on each protective pass.
            for fill in by_pair[key].fills:
                if latest[symbol] < fill.timestamp <= now_ms and fill.timestamp >= start:
                    latest[symbol] = fill.timestamp
        on_source_symbols(sorted(active) + sorted(latest, key=lambda s: (-latest[s], s)))
    relevant.update(held)
    # Exchange orders are current scope evidence even after selection/history
    # loses a now-flat pair. Capture it so current Rust permission can retire a
    # resting panic without waiting for ordinary planning.
    relevant.update(
        (symbol, pside)
        for symbol, orders in known_open_order_buckets(bot)
        if isinstance(orders, list)
        for order in orders
        if isinstance(order, dict)
        and isinstance((pside := order.get("position_side")), str)
        and pside in {"long", "short"}
    )
    global_reasons = set(tape.reasons)
    if truncated:
        global_reasons.add("bootstrap_target_truncated")
    if fills_started_ms is None or fills_completed_ms is None:
        global_reasons.add("fill_capture_unknown")
    if any(f.timestamp > now_ms for p in tape.pairs for f in p.fills):
        global_reasons.add("future_fill_outside_evaluation")
    if bot.config["bot"]["portfolio"]["risk"]["hsl"]["scope"] == "coin":
        relevant.update(
            (symbol, side) for side, selected in symbols.items() for symbol in selected
        )
    if target is not None and (
        not isinstance(target, tuple)
        or len(target) != 2
        or not isinstance(target[0], str)
        or not target[0]
        or target[1] not in {"long", "short"}
    ):
        raise ValueError("invalid HSL permission target")
    policies = tuple(
        (scope, policy, slots)
        for scope, policy, slots in _policies(bot, relevant)
        if target is None
        or (
            (scope.symbol is None or scope.symbol == target[0])
            and (scope.pside is None or scope.pside == target[1])
        )
    )

    def fresh(timestamp):
        return (
            type(timestamp) is int
            and timestamp > 0
            and 0 <= utc_now_ms - timestamp <= max_current_age_ms
        )

    pending = getattr(bot, "_authoritative_pending_confirmations", {})
    balance_invalidated = int(pending.get("balance", 0)) > balance_state.epoch
    positions_invalidated = int(pending.get("positions", 0)) > position_state.epoch
    problem = None
    if (
        balance_invalidated
        or not _finite(balance)
        or not fresh(balance_state.updated_ms)
    ):
        problem = "current_balance_unavailable"
    elif positions_invalidated or not fresh(position_state.updated_ms):
        problem = "current_positions_unavailable"
    if problem:
        return (), tuple(Unavailable(scope, problem) for scope, _, _ in policies)
    account_times = {}
    for state in (balance_state, position_state):
        projected = (
            state.updated_ms + offset if account_clock_projector is None
            else account_clock_projector(state.name, state.revision, state.updated_ms)
        )
        if type(projected) is not int or not 0 < projected <= now_ms:
            raise ValueError("invalid projected HSL account clock")
        if now_ms - projected > max_current_age_ms:
            return (), tuple(
                Unavailable(scope, f"current_{state.name}_unavailable")
                for scope, _, _ in policies
            )
        account_times[state.name] = projected
    for timestamp in (fills_started_ms, fills_completed_ms):
        if timestamp is not None and (
            type(timestamp) is not int or timestamp <= 0 or timestamp > utc_now_ms
        ):
            raise ValueError("invalid observed fill capture interval")
    if (
        fills_started_ms is not None
        and fills_completed_ms is not None
        and fills_started_ms > fills_completed_ms
    ):
        raise ValueError("reversed observed fill capture interval")
    fill_receipt = getattr(bot, "_hsl_fill_observation", None)
    fill_start = (
        None if fills_started_ms is None
        else fact_time("fill_start", fill_receipt, fills_started_ms)
    )
    fill_end = (
        None if fills_completed_ms is None
        else fact_time("fill_end", fill_receipt, fills_completed_ms)
    )
    if fill_start is not None and fill_end is not None and fill_start > fill_end:
        raise ValueError("reversed projected fill capture interval")

    scoped_keys = {}
    for scope, _, _ in policies:
        keys = []
        for symbol, side in sorted(relevant):
            if (scope.symbol is None or scope.symbol == symbol) and (
                scope.pside is None or scope.pside == side
            ):
                keys.append((symbol, side))
        scoped_keys[scope] = keys

    pairs, pair_problems, pair_reasons, flat_coins = {}, {}, {}, {}
    projected, empty_flat_pairs, mark_observations = {}, set(), {}
    for scope, _, _ in policies:
        for symbol, side in scoped_keys[scope]:
            key = (symbol, side)
            if key in pairs or key in pair_problems or key in empty_flat_pairs:
                continue
            # Complete account snapshot absence means flat; no price/basis is
            # invented for exposure. Flat pairs still retain their cashflows.
            position = bot.positions.get(symbol, {}).get(
                side, {"size": 0.0, "price": 0.0}
            )
            size, basis = position["size"], position["price"]
            if (
                not _finite(size)
                or (size != 0 and not _finite(basis, positive=True))
                or (side == "long" and size < 0)
                or (side == "short" and size > 0)
            ):
                pair_problems[key] = "current_position_unavailable"
                continue
            history = by_pair.get(key)
            quote = quotes.get(symbol)
            source = candle_sources.get(symbol)
            if (
                size == 0
                and quote is None
                and (source is None or not any(t.candles for t in source.tapes))
                and (history is None or not history.fills)
            ):
                # A fresh complete position snapshot proves flatness. With no
                # usable retained history this pair contributes no cashflows or
                # UPNL, so neither a quote nor contract metadata is consumed.
                # Keep its scope and actual fill-observation provenance.
                empty_flat_pairs.add(key)
                if scope.mode == "coin":
                    flat_coins[scope] = dict(
                        symbol=symbol,
                        pside=side,
                        position_at=account_times["positions"],
                        fills_at=fill_end,
                        history_start=start,
                    )
                reasons = global_reasons | _source_reasons(source)
                if history is not None:
                    reasons.update(history.reasons)
                if fills_started_ms is None or fills_completed_ms is None:
                    reasons.add("fill_capture_unknown")
                elif (
                    (fill_end != account_times["positions"])
                    if fact_clock_projector is not None
                    else (fills_completed_ms != position_state.updated_ms)
                ):
                    reasons.add("snapshot_skew")
                pair_reasons[key] = reasons
                continue
            multiplier = bot.c_mults.get(symbol)
            if not _finite(multiplier, positive=True):
                pair_problems[key] = "current_contract_metadata_unavailable"
                continue
            if symbol not in projected:
                source = candle_sources.get(symbol)
                if source is not None and fact_clock_projector is not None:
                    # Offline harnesses bind each immutable acquisition receipt.
                    # Prices/source periods remain exact; only availability is
                    # projected, while the original UTC tapes remain unchanged.
                    native_source = pbr.HslCandleSource([
                        (c.start, c.minutes, c.open, c.high, c.low, c.close,
                         fact_time("candle", tape, c.available_at))
                        for tape in source.tapes for c in tape.candles
                    ])
                    projected[symbol] = native_source.project(start, now_ms, 0)
                else:
                    projected[symbol] = (
                        source.native_source.project(start, now_ms, offset)
                        if source is not None
                        else pbr.hsl_native_price_grid(start, now_ms, [])
                    )
            _grid, last_price, price_reasons = projected[symbol]
            quote = quotes.get(symbol)
            flat_fill_prices = (
                [
                    (fill.timestamp, fill.price)
                    for fill in history.fills
                    if start <= fill.timestamp <= now_ms
                    and _finite(fill.price, positive=True)
                ]
                if history
                else []
            )
            quote_valid = (
                quote is not None
                and quote.is_valid()
                and 0 < quote.fetched_ms <= utc_now_ms
            )
            if quote_valid and (size == 0 or fresh(quote.fetched_ms)):
                mark, mark_at = quote.last, fact_time("quote", quote, quote.fetched_ms)
                # A held mark must still be current at the native capture time.
                if (
                    size != 0
                    and check_native_mark_age
                    and not 0 <= now_ms - mark_at <= max_current_age_ms
                ):
                    pair_problems[key] = "current_mark_unavailable"
                    continue
                mark_observations[key] = quote.fetched_ms
                flat_price_reason = None
            elif size == 0 and last_price is not None:
                # Flat UPNL is zero. A retained source close can value this
                # history without requiring a live quote from a delisted market.
                mark, mark_at = last_price
                flat_price_reason = "flat_historical_close"
            elif size == 0 and flat_fill_prices:
                # A flat position has zero current UPNL. Its latest factual fill
                # price suffices for sparse replay when a delisted market has
                # neither quotes nor candles. The tie-break selects a price,
                # never an execution ordering or a mark for held exposure.
                mark_at, mark = max(flat_fill_prices)
                flat_price_reason = "flat_historical_fill_price"
            else:
                pair_problems[key] = "current_mark_unavailable"
                continue
            fills = by_pair.get(key)
            reasons = global_reasons | set(price_reasons)
            if flat_price_reason:
                reasons.add(flat_price_reason)
            if fills is not None:
                reasons.update(fills.reasons)
            reasons.update(_source_reasons(source))
            pair_reasons[key] = reasons
            pairs[key] = dict(
                symbol=symbol,
                position=dict(
                    size=size,
                    basis=basis if size != 0 else 0.0,
                    mark=mark,
                    multiplier=multiplier,
                    inverse=bot.inverse,
                    pside=side,
                    quantity_step=bot.qty_steps.get(symbol),
                ),
                position_at=account_times["positions"],
                mark_at=mark_at,
                fills_started_at=fill_start,
                fills_at=fill_end,
                prices_at=now_ms,
                prices={},
                fills=fills.payload() if fills is not None else [],
                revisions=[position_state.revision, 0, 0, 0],
                fills_position_anchor=None,
            )
    requests, unavailable = [], []
    for scope, policy, slots in policies:
        keys = scoped_keys[scope]
        problems = sorted({pair_problems[key] for key in keys if key in pair_problems})
        if problems:
            unavailable.append(Unavailable(scope, ",".join(problems)))
            continue
        snapshot = dict(
            now=now_ms,
            start=start,
            balance=balance,
            balance_at=account_times["balance"],
            config_at=now_ms,
            max_current_age_ms=max_current_age_ms,
            mode=scope.mode,
            pside=scope.pside,
            symbol=scope.symbol,
            pairs=[pairs[key] for key in keys if key in pairs],
        )
        if scope in flat_coins:
            snapshot["flat_coin"] = flat_coins[scope]
        payload = dict(
            snapshot=snapshot,
            slots=slots,
            memory_ema_span_minutes=policy["memory_ema_span_minutes"],
            drawdown_fraction_ema_span_minutes=policy["drawdown_fraction_ema_span_minutes"],
            drawdown_threshold_fraction=policy["drawdown_threshold_fraction"],
            cooldown_ms=minutes_to_ms_half_up(policy["cooldown_after_red_minutes"]),
        )
        payload["scale_budget_with_excess_allowance"] = policy[
            "scale_budget_with_excess_allowance"
        ]
        if policy["scale_budget_with_excess_allowance"]:
            side_config = bot.config["bot"][scope.pside]
            override = (
                bot.coin_overrides.get(scope.symbol, {})
                .get("bot", {}).get(scope.pside, {})
            )
            payload["exposure_budget"] = dict(
                wallet_exposure_limit_ratio=override.get(
                    "wallet_exposure_limit_ratio", side_config.get("wallet_exposure_limit_ratio", -1.0)
                ),
                total_wallet_exposure_limit_ratio=side_config["risk"]["total_wallet_exposure_limit_ratio"],
                we_excess_allowance_fraction=override.get("risk", {}).get(
                    "we_excess_allowance_fraction", side_config["risk"]["we_excess_allowance_fraction"]
                ),
            )
        else:
            payload["exposure_budget"] = None
        budgets = getattr(bot, "_hsl_budget_observations", None)
        if budgets is None:
            budgets = BudgetObservations()
            bot._hsl_budget_observations = budgets
        budget_rows = budgets._capture_rows(
            scope, start=start, now=now_ms, balance=balance, slots=slots,
            scale=policy["scale_budget_with_excess_allowance"],
            exposure=payload["exposure_budget"],
            balance_at=snapshot["balance_at"],
        )
        invalidated_price_symbols = sorted({
            key[0] for key in keys if key in pairs
            and {"candle_conflict", "unusable_historical_candle"}.intersection(
                projected[key[0]][2]
            )
        })
        reasons = set(global_reasons)
        # An attributed row may have no usable timestamp and therefore cannot
        # establish a price-bearing contributor. Its quality still belongs to
        # the known aggregate scope, without inventing market requirements.
        if scope.mode != "coin":
            for pair in tape.pairs:
                if scope.pside is None or pair.pside == scope.pside:
                    reasons.update(pair.reasons)
        for key in keys:
            reasons.update(pair_reasons.get(key, ()))
        # Keep the standard encoder's field order and separators. The budget
        # rows belong to this synchronous capture and are encoded in place.
        metadata = (
            json.dumps(payload, allow_nan=False)[:-1]
            + ', "budget_observations": ' + budgets._encode_rows(budget_rows)
            + ', "invalidated_price_symbols": '
            + json.dumps(invalidated_price_symbols, allow_nan=False) + "}"
        )
        submitted = _SubmittedFacts.from_payload(metadata, payload)
        grids = tuple(projected[key[0]][0] for key in keys if key in pairs)
        if replays is None:
            replays = FactualReplays()
            bot._hsl_factual_replays = replays
        replay = replays.scope_from_capture(
            scope, metadata, grids, start=snapshot["start"], now=snapshot["now"],
            cooldown_ms=payload["cooldown_ms"],
        )
        requests.append(
            Request(
                scope,
                metadata,
                policy["panic_close_order_type"],
                tuple(sorted(reasons)),
                grids,
                tuple(
                    mark_observations[(pair["symbol"], pair["position"]["pside"])]
                    for pair in snapshot["pairs"]
                    if pair["position"]["size"] != 0
                ),
                replay,
                submitted,
            )
        )
    return tuple(requests), tuple(unavailable)


def evaluate(requests):
    """Evaluate the entire captured batch before exposing any current intent."""
    try:
        return _evaluate(requests)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise InvalidHslOutput("invalid HSL native evaluation") from exc


def _evaluate(requests):
    decisions = []
    for request in requests:
        submitted = request._submitted
        # Standalone requests and requests carrying replaced metadata still
        # validate against the exact JSON submitted to Rust.
        if submitted is None or submitted.metadata is not request.metadata:
            submitted = _SubmittedFacts.from_payload(
                request.metadata, json.loads(request.metadata)
            )
        if request.replay is None:
            output = json.loads(
                pbr.hsl_v9_evaluate_grids(request.metadata, request.price_grids)
            )
        else:
            output = request.replay.evaluate_decoded_grids(
                request.metadata, request.price_grids, now=submitted.now_ms
            )
        # Preserve the full-envelope non-finite check, including inactive and
        # unavailable results, and the existing canonical Decision payload.
        payload = json.dumps(output, allow_nan=False)
        continuity_status_decoded(output, now=submitted.now_ms)
        decision = output["decision"]
        unavailable = output["unavailable_reason"]
        if unavailable is not None:
            if (
                unavailable not in {
                    "causal_position_mark_unavailable",
                    "causal_position_snapshot_precedes_fill",
                    "causal_scope_inventory_unavailable",
                }
                or decision is not None
                or output["risk"] is not None
                or output["events"] != []
                or type(output["observations"]) is not int
                or output["observations"] != 0
                or type(output["episodes"]) is not int
                or output["episodes"] != 0
                or not isinstance(output["reasons"], list)
                or any(not isinstance(reason, str) or not reason for reason in output["reasons"])
            ):
                raise InvalidHslOutput("incoherent HSL unavailable envelope")
            decisions.append(Unavailable(request.scope, unavailable))
            continue
        inactive = request.scope.mode == "coin" and submitted.slots == 0
        if (decision is None) != inactive:
            raise InvalidHslOutput("unexpected HSL scope activity")
        if decision is not None:
            risk = output["risk"]
            threshold = struct.unpack("f", struct.pack("f", submitted.drawdown_threshold_fraction))[0]
            deadline = risk["cooldown_until"]
            if (
                type(risk["timestamp_ms"]) is not int or risk["timestamp_ms"] != submitted.now_ms
                or type(risk["exposed"]) is not bool or risk["exposed"] != submitted.exposed
                or type(risk["red"]) is not bool
                or type(risk["nonpositive_equity"]) is not bool
                or any(not _finite(risk[key]) or risk[key] < 0 for key in ("signal_raw_fraction", "signal_ema_fraction", "drawdown_memory_usd"))
                or risk["signal_raw_fraction"] != decision["signal_raw_fraction"] or risk["signal_ema_fraction"] != decision["signal_ema_fraction"]
                or risk["action"] != decision["action"]
                or risk["red"] != (risk["nonpositive_equity"] or min(risk["signal_raw_fraction"], risk["signal_ema_fraction"]) > threshold)
                or (deadline is not None and (type(deadline) is not int or deadline < 0))
                or (submitted.exposed and decision["action"] != ("panic" if risk["red"] else "normal"))
                or (not submitted.exposed and decision["action"] != ("halted" if deadline is not None and submitted.now_ms < deadline else "normal"))
            ):
                raise InvalidHslOutput("incoherent v9 risk decision envelope")
            red, flat = decision["red_at"], decision["flat_at"]
            if (
                type(decision["timestamp"]) is not int
                or decision["timestamp"] != submitted.now_ms
                or decision["action"] not in {"normal", "panic", "halted"}
                or any(
                    not _finite(decision[key]) or decision[key] < 0
                    for key in ("signal_raw_fraction", "signal_ema_fraction")
                )
                or any(
                    t is not None
                    and (
                        type(t) is not int
                        or not (
                            submitted.start_ms if request.replay is None
                            else request.replay.anchor.origin_ms
                        ) <= t <= submitted.now_ms
                    )
                    for t in (red, flat)
                )
                or not isinstance(decision["reason"], str)
                or not decision["reason"]
                or type(decision["numeric_range_approximation"]) is not bool
                or (
                    decision["action"] == "normal"
                    and (red is not None or flat is not None)
                )
                or (decision["action"] != "normal" and red is None)
                or (decision["action"] == "panic" and (not submitted.exposed or flat is not None))
                or (decision["action"] == "halted" and submitted.exposed)
                or (flat is not None and (red is None or flat < red))
                or (decision["action"] == "halted" and deadline != flat + submitted.cooldown_ms)
            ):
                raise InvalidHslOutput("invalid HSL decision envelope")
        reasons = tuple(sorted(set(request.reasons) | set(output["reasons"])))
        decisions.append(
            Decision(
                submitted.drawdown_threshold_fraction,
                request.scope,
                None if decision is None else decision["action"],
                request.execution_type,
                payload,
                reasons,
            )
        )
    return tuple(decisions)
