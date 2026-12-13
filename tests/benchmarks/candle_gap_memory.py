"""Offline retained Python allocations and warm range lookup for canonical gaps."""

import gc
import json
from time import process_time_ns
import tracemalloc

from candlestick_manager import CandlestickManager, _GapMetadataList, _own_gaps


def measure(factory, raw, compress):
    gc.collect()
    tracemalloc.start()
    gaps = factory(json.loads(raw))
    gaps.persisted_json(compress=compress)
    index = {"meta": {"known_gaps": gaps}}
    lookup = CandlestickManager._gap_records_in_range
    assert not lookup(index, 0, 1)
    gc.collect()
    retained, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    start = process_time_ns()
    for _ in range(10_000):
        assert len(lookup(index, 1700000040000, 1700000040000)) == 1
    elapsed = process_time_ns() - start
    print(f"{factory.__name__} {compress=} retained_MiB={retained / 2**20:.2f} "
          f"peak_MiB={peak / 2**20:.2f} lookup_us={elapsed / 1e7:.2f}")
    return gaps.persisted_json(compress=compress)


if __name__ == "__main__":
    data = json.dumps([
        dict(start_ts=t, end_ts=t, reason="no_trades", retry_count=0,
             added_at=t + 60000, last_retry_at=t + 60000, last_contextual_retry_at=0)
        for t in range(1700000040000, 1700000040000 + 120000 * 16000, 120000)
    ])
    for flag in (False, True):
        original = measure(_GapMetadataList, data, flag)
        assert measure(_own_gaps, data, flag) == original
