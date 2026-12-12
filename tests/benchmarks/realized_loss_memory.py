"""Synthetic offline cost of one live realized-loss memory query; no network or live claim.

PYTHONPATH=src python tests/benchmarks/realized_loss_memory.py [--fills N ...] [--known-origin]

``unchanged`` repeats the query over the same published fill objects with an advancing
clock (a cycle with no new fills). ``changed`` alternates between two equal-valued
copies of the tape, so canonical input must be rebuilt on every call (a cycle after a
fill refresh published new objects). ``append`` publishes one strictly later fill on
the same frozen prefix per call. The default origin lies one minute before the first
fill, as for a bot whose bounded origin was fixed at startup. ``--known-origin`` uses origin 0.
"""
import argparse
import logging
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fill_events_manager import FillEvent, FillEventsManager  # noqa: E402
from test_realized_loss_gate import _RiskCache, _make_bot_with_events  # noqa: E402


def synthetic_tape(count, seed=0):
    rng = random.Random(seed)
    symbols = [f"S{i:02d}/USDT:USDT" for i in range(12)]
    timestamp = 1_700_000_000_000
    events = []
    for index in range(count):
        if rng.random() > 0.2:  # About one fifth share the previous timestamp.
            timestamp += rng.randint(1, 120_000)
        events.append(FillEvent.from_dict({
            "id": f"fill-{index:08d}", "timestamp": timestamp, "symbol": rng.choice(symbols),
            "side": rng.choice(("buy", "sell")), "qty": 1.0, "price": 100.0,
            "pnl": rng.uniform(-5.0, 5.0), "fee_paid": -rng.uniform(0.0, 0.1),
            "pb_order_type": "close_grid_long", "client_order_id": f"order-{index}",
            "position_side": rng.choice(("long", "short")), "raw": [],
        }))
    return events


def bot_for(events, origin):
    bot = _make_bot_with_events([])
    manager = bot._pnls_manager
    manager._events = list(events)
    manager.get_events.side_effect = (
        lambda **kwargs: FillEventsManager.get_events(manager, **kwargs)
    )
    manager.cache = _RiskCache(
        covered_start_ms=1, history_scope="all", oldest_event_ts=events[0].timestamp
    )
    manager.get_history_scope.side_effect = manager.cache.get_history_scope
    bot._realized_memory_origin_ms = origin  # Every fill lies inside the replay window.
    return bot, manager


def paired_tape(count):
    """Same-time sell pairs with a unique position chain on each timestamp."""
    events = synthetic_tape(count)
    for index, event in enumerate(events):
        row = event.to_dict()
        row.update(
            timestamp=1_700_000_000_000 + 1_000 * (index // 2),
            symbol="A/USDT:USDT", position_side="long", side="sell",
            raw=[{"source": "fetch_my_trades", "data": {
                "side": "sell", "amount": 1.0, "price": 100.0,
                "info": {"startPosition": str(3 - index % 2)},
            }}],
        )
        events[index] = FillEvent.from_dict(row)
    return events


def measure(count, repeats, known_origin, paired=False):
    events = paired_tape(count) if paired else synthetic_tape(count)
    copy = [FillEvent.from_dict(event.to_dict()) for event in events]
    bot, manager = bot_for(events, 0 if known_origin else events[0].timestamp - 60_000)
    clock = [events[-1].timestamp + 60_000]
    bot.get_exchange_time = lambda: clock[0]
    expected = bot._get_realized_loss_memory()
    if paired:
        assert expected["proven_pair_chain_count"] == count // 2
    result = {}
    for name, tapes in (("unchanged", [events]), ("changed", [copy, events])):
        samples = []
        for index in range(repeats):
            manager._events = tapes[index % len(tapes)]
            clock[0] += 60_000
            began = time.perf_counter()
            memory = bot._get_realized_loss_memory()
            samples.append(time.perf_counter() - began)
            assert memory["fills"] == expected["fills"] == count
        result[name] = statistics.mean(samples) * 1e3
    samples = []
    for index in range(repeats):
        row = events[-1].to_dict()
        row.update(id=f"append-{index}", timestamp=clock[0] + 1)
        manager._events = manager._events + [FillEvent.from_dict(row)]
        clock[0] += 60_000
        began = time.perf_counter()
        memory = bot._get_realized_loss_memory()
        samples.append(time.perf_counter() - began)
        assert memory["fills"] == count + index + 1
    result["append"] = statistics.mean(samples) * 1e3
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fills", type=int, nargs="+", default=[10_000, 50_000])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--known-origin", action="store_true")
    parser.add_argument("--paired", action="store_true",
                        help="Use same-time pairs with raw position evidence")
    args = parser.parse_args()
    if min(args.fills + [args.repeats]) <= 0:
        parser.error("counts must be positive")
    logging.disable(logging.WARNING)
    for count in args.fills:
        result = measure(count, args.repeats, args.known_origin, args.paired)
        print(f"fills={count} unchanged_ms={result['unchanged']:.1f} "
              f"changed_ms={result['changed']:.1f} append_ms={result['append']:.1f}")


if __name__ == "__main__":
    main()
