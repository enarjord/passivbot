"""Offline byte and serialization comparison for a synthetic gap-heavy index."""

import json
from statistics import median
from time import process_time_ns

from candle_index import expand_index
from candlestick_manager import _GapMetadataList, _dump_candle_index


def measure(compress):
    gaps = _GapMetadataList(
        dict(start_ts=t, end_ts=t, reason="no_trades", retry_count=0,
             added_at=t + 60000, last_retry_at=t + 60000, last_contextual_retry_at=0)
        for t in range(1700000040000, 1700000040000 + 120000 * 16000, 120000)
    )
    index = {"meta": {"known_gaps": gaps}, "shards": {}}
    cold, warm = [], []
    for i in range(50):
        if i % 10 == 0:
            gaps[i]["retry_count"] += 1
        index["meta"]["last_refresh_ms"] = i
        start = process_time_ns()
        data = _dump_candle_index(index, compress=compress)
        (cold if i % 10 == 0 else warm).append((process_time_ns() - start) / 1e6)
    print(f"{compress=} bytes={len(data)} changed_ms={median(cold):.3f} reused_ms={median(warm):.3f}")
    return expand_index(json.loads(data))


if __name__ == "__main__":
    plain = measure(False)
    compressed = measure(True)
    assert compressed == plain
