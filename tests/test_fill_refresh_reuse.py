"""Fill-refresh replay equivalence and invalidation, without exchange access."""
import asyncio
import json
import math
import pickle
from copy import deepcopy
from dataclasses import asdict, fields, replace
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

import fill_events_manager as fem


class Fetcher:
    def __init__(self):
        self.events = [dict(id='open', timestamp=1_700_000_000_000, symbol='A/USDT:USDT',
                            side='buy', qty=2., price=100., pnl=0., pb_order_type='entry',
                            position_side='long', client_order_id='entry', raw=[])]
        self.observations = []
        self.calls = []
        self.error = None

    async def fetch(self, start, end, details, on_batch=None):
        self.calls.append((start, end, deepcopy(details)))
        if self.error:
            raise self.error
        self.pnl_observations = deepcopy(self.observations)
        result = deepcopy(self.events)
        if on_batch:
            on_batch(result)
        return result


async def ready(path):
    fetcher = Fetcher()
    manager = fem.FillEventsManager(exchange='example', user='test', fetcher=fetcher, cache_path=path)
    await manager.refresh()
    fetcher.events = []
    await manager.refresh()
    assert manager._empty_refresh_proof is not None
    return manager


@pytest.mark.asyncio
async def test_empty_refresh_skips_replay_but_preserves_fetch_and_metadata(tmp_path, monkeypatch):
    manager = await ready(tmp_path)
    before = deepcopy(manager.get_events())
    checkpoint = manager.cache.load_metadata()['last_refresh_ms']
    start, end = 1_700_000_000_000, 1_700_000_001_000
    manager.cache.add_known_gap(start, end, reason=fem.GAP_REASON_FETCH_FAILED)
    monkeypatch.setattr(fem, 'compute_psize_pprice', lambda *args: pytest.fail('redundant replay'))
    for _ in range(3):
        await manager.refresh(start_ms=start, end_ms=end, mark_refreshed=False)
        assert manager.get_events() == before
        assert manager.cache.load_metadata()['last_refresh_ms'] == checkpoint
    assert len(manager.fetcher.calls) == 5
    assert manager.cache.load_metadata()['known_gaps'] == []
    await manager.refresh()
    assert manager.cache.load_metadata()['last_refresh_ms'] >= checkpoint


@pytest.mark.asyncio
@pytest.mark.parametrize("with_overlap", [False, True])
async def test_digest_proof_avoids_tape_copy_and_comparison(tmp_path, monkeypatch, with_overlap):
    def copy_without_tape(value):
        if isinstance(value, list) and any(isinstance(row, fem.FillEvent) for row in value):
            pytest.fail("full fill tape deepcopy")
        return deepcopy(value)

    monkeypatch.setattr(fem, "deepcopy", copy_without_tape)
    monkeypatch.setattr(fem, "_same_fill_tape", lambda *_: pytest.fail("recursive tape comparison"))
    manager = await ready(tmp_path)
    proof = manager._empty_refresh_proof
    assert isinstance(proof.digest, bytes) and len(proof.digest) == 32
    assert proof.fallback_tape is None
    if with_overlap:
        manager.fetcher.events = [manager.get_events()[0].to_dict()]
    work = await manager.refresh()
    assert work.replay_reused
    assert work.duplicate_rows == int(with_overlap)
    assert work.day_replacements == 0


@pytest.mark.asyncio
async def test_encoding_failure_uses_exact_replay_and_recursive_fallback(tmp_path, monkeypatch):
    manager = await ready(tmp_path)
    assert manager._empty_refresh_proof.digest is not None

    def unavailable(*_):
        raise ValueError("unsupported evidence encoding")

    monkeypatch.setattr(
        fem, "marshal", SimpleNamespace(dumps=unavailable, loads=fem.marshal.loads)
    )
    work = await manager.refresh()
    assert not work.replay_reused
    proof = manager._empty_refresh_proof
    assert proof.digest is None
    assert proof.fallback_tape is not None
    assert proof.fallback_tape[0] is not manager.get_events()[0]
    assert (await manager.refresh()).replay_reused

    manager.get_events()[0].raw.append({"changed": True})
    assert not (await manager.refresh()).replay_reused


class _PretendsToBeList(type):
    __hash__ = type.__hash__

    def __eq__(self, other):
        return other is list


class _ListSubclass(list, metaclass=_PretendsToBeList):
    def __buffer__(self, _flags):
        return memoryview(b"list")


class _BufferEvidence(int):
    def __buffer__(self, _flags):
        return memoryview(b"1")


@pytest.mark.asyncio
async def test_unsupported_container_seed_keeps_recursive_tape_proof(tmp_path):
    manager = await ready(tmp_path)
    manager.get_events()[0].raw.append({"nested": _ListSubclass([True])})
    assert not (await manager.refresh()).replay_reused
    assert manager._empty_refresh_proof.digest is None
    assert manager._empty_refresh_proof.fallback_tape is not None
    assert (await manager.refresh()).replay_reused

    manager.get_events()[0].raw[0]["nested"][0] = 1
    assert not (await manager.refresh()).replay_reused


@pytest.mark.asyncio
async def test_encoded_tape_ignores_equivalent_evidence_sharing(tmp_path):
    manager = await ready(tmp_path)
    shared = [1, False]
    manager.get_events()[0].raw.append({"first": shared, "second": shared})
    assert not (await manager.refresh()).replay_reused
    assert manager._empty_refresh_proof.digest is not None

    manager.get_events()[0].raw[0]["second"] = list(shared)
    assert (await manager.refresh()).replay_reused


@pytest.mark.parametrize("field_name", [member.name for member in fields(fem.FillEvent)])
def test_digest_includes_every_fill_field(field_name):
    original = fem.FillEvent.from_dict(Fetcher().events[0])
    changed_value = [] if getattr(original, field_name) is None else None
    changed = replace(original, **{field_name: changed_value})
    before = fem._fill_tape_digest([original])
    after = fem._fill_tape_digest([changed])
    assert before is not None and after is not None
    assert before != after


def test_slotted_fill_supports_dataclass_copy_helpers():
    payload = {**Fetcher().events[0], "provenance": {"runtime": {"run_id": "test-run"}}}
    original = fem.FillEvent.from_dict(payload)
    snapshot = fem._stored_fill_provenance(original)["runtime"]
    copied = deepcopy(original)
    assert not hasattr(original, "__dict__")
    assert copied == original and copied is not original
    assert fem._stored_fill_provenance(copied)["runtime"] is snapshot
    assert fem._stored_fill_provenance(original)["runtime"] is snapshot
    assert asdict(copied)["provenance"] == payload["provenance"]

    changed = replace(original, id="replacement-fill")
    assert changed.id == "replacement-fill"
    changed.provenance["runtime"]["run_id"] = "changed"
    assert original.provenance == payload["provenance"]
    assert copied.provenance == payload["provenance"]


def test_compact_raw_read_paths_and_copy_helpers(tmp_path):
    raw = [{"source": "example", "data": {"details": [1, 2]}}]
    original = fem.FillEvent.from_dict({**Fetcher().events[0], "raw": raw})
    compact = fem._stored_fill_raw(original)
    assert type(compact) is fem._CompactFillRaw
    expanded = replace(original, raw=deepcopy(raw))
    assert type(fem._stored_fill_raw(expanded)) is list

    digest = fem._fill_tape_digest([original])
    assert digest is not None
    assert digest == fem._fill_tape_digest([expanded])
    policy = (0.0002, 0.001)
    proof = fem._FillReplayProof(policy, 0, digest, None)
    assert proof.matches([original], policy, 0)
    assert proof.matches([expanded], policy, 0)
    assert original == expanded
    assert fem._same_fill_payload(original, expanded)
    assert original.to_dict() == expanded.to_dict()
    original.to_dict()["raw"][0]["data"]["details"].append(3)

    cache = fem.FillEventCache(tmp_path)
    cache.metadata_path.write_text(json.dumps({"pnl_contract": fem.PNL_CONTRACT_CURRENT}))
    cache.save([original])
    cached, = cache.load()
    assert type(fem._stored_fill_raw(cached)) is fem._CompactFillRaw
    assert cached == original

    copied = deepcopy(original)
    restored = pickle.loads(pickle.dumps(original))
    for event in (copied, restored):
        assert event == original
        assert type(fem._stored_fill_raw(event)) is list
        assert asdict(event) == asdict(expanded)
        assert proof.matches([event], policy, 0)
        event.raw[0]["data"]["details"].append(3)
        assert not proof.matches([event], policy, 0)
    assert fem._stored_fill_raw(original) is compact

    # Dataclass helpers expose the public list and retain their shallow/deep behavior.
    changed = replace(original, price=101.0)
    assert changed.raw is original.raw
    assert original.raw is not cached.raw
    snapshot = asdict(original)
    snapshot["raw"][0]["data"]["details"].append(4)
    assert original.raw == raw
    assert proof.matches([original], policy, 0)


def test_compact_raw_cannot_restore_codec_bytes_from_pickle():
    event = fem.FillEvent.from_dict({**Fetcher().events[0], "raw": [{"fact": True}]})
    compact = fem._stored_fill_raw(event)
    values, provenance = event.__getstate__()
    assert type(values[fem._FILL_RAW_INDEX]) is list
    with pytest.raises(TypeError, match="cannot be pickled"):
        pickle.dumps(compact)
    with pytest.raises(TypeError, match="cannot be unpickled"):
        object.__new__(fem._CompactFillRaw).__setstate__([b"arbitrary bytes"])
    values = list(values)
    values[fem._FILL_RAW_INDEX] = compact
    with pytest.raises(TypeError, match="expanded raw evidence"):
        object.__new__(fem.FillEvent).__setstate__((values, provenance))


def test_compact_raw_preserves_exact_types_and_dict_order():
    def parse(value, *, reversed_order=False):
        item = {"source": "example", "data": value}
        if reversed_order:
            item = dict(reversed(list(item.items())))
        return fem.FillEvent.from_dict({**Fetcher().events[0], "raw": [item]})

    values = (True, 1, 1.0, -0.0, 0.0, [1, True], (1, True))
    digests = []
    for value in values:
        event = parse(value)
        assert type(fem._stored_fill_raw(event)) is fem._CompactFillRaw
        before = fem._fill_tape_digest([event])
        assert before is not None
        digests.append(before)
        result = event.raw[0]["data"]
        assert type(result) is type(value)
        assert result == value
        if type(value) is float:
            assert math.copysign(1, result) == math.copysign(1, value)
        assert before == fem._fill_tape_digest([event])
    assert len(set(digests)) == len(values)

    ordered, reordered = parse(True), parse(True, reversed_order=True)
    assert ordered == reordered
    assert fem._same_fill_payload(ordered, reordered)
    assert list(reordered.to_dict()["raw"][0]) == ["data", "source"]
    assert fem._fill_tape_digest([ordered]) != fem._fill_tape_digest([reordered])


def test_compact_raw_keeps_none_distinct_from_empty():
    payload = Fetcher().events[0]
    empty = fem.FillEvent.from_dict({**payload, "raw": None})
    absent = replace(empty, raw=None)
    assert type(fem._stored_fill_raw(empty)) is fem._CompactFillRaw
    assert fem._stored_fill_raw(absent) is None
    assert absent.raw is None
    assert absent != empty
    assert not fem._same_fill_payload(absent, empty)
    assert fem._fill_tape_digest([absent]) != fem._fill_tape_digest([empty])
    assert absent.to_dict() == empty.to_dict()
    assert asdict(absent)["raw"] is None
    assert deepcopy(absent).raw is None
    assert pickle.loads(pickle.dumps(absent)).raw is None
    assert fem.FillEvent.from_dict(absent.to_dict()) == empty
    assert empty.raw == []


def test_compact_raw_retains_unsupported_values_and_aliases():
    class Text(str):
        pass

    deep = []
    for _ in range(1000):
        deep = [deep]
    shared = [1]
    cycle = []
    cycle.append(cycle)
    for value in (float("nan"), Text("example"), object(), deep, cycle, [shared, shared]):
        event = fem.FillEvent.from_dict({**Fetcher().events[0], "raw": [{"data": value}]})
        assert type(fem._stored_fill_raw(event)) is list
        assert event.raw[0]["data"] is value
        assert event.to_dict()["raw"] is event.raw


def test_compact_raw_retains_fee_aliases():
    fee = {"currency": "USDT", "cost": 0.01}
    event = fem.FillEvent.from_dict(
        {**Fetcher().events[0], "fees": [fee], "raw": [{"data": {"fee": fee}}]}
    )
    assert type(fem._stored_fill_raw(event)) is list
    event.raw[0]["data"]["fee"]["cost"] = 0.02
    assert event.fees[0]["cost"] == 0.02


def test_compact_raw_marshal_failure_keeps_plain_evidence(monkeypatch):
    def unavailable(*_):
        raise ValueError("unsupported evidence encoding")

    monkeypatch.setattr(
        fem, "marshal", SimpleNamespace(dumps=unavailable, loads=fem.marshal.loads)
    )
    raw = [{"data": {"example": 1}}]
    event = fem.FillEvent.from_dict({**Fetcher().events[0], "raw": raw})
    assert fem._stored_fill_raw(event) is event.raw
    assert event.raw == raw
    assert event.raw[0]["data"] is raw[0]["data"]


@pytest.mark.asyncio
async def test_refresh_recompacts_raw_and_proof_detects_mutation(tmp_path):
    fetcher = Fetcher()
    raw = [{"data": {"details": [1, 2]}}]
    fetcher.events[0]["raw"] = raw
    fetcher.events.append({
        **fetcher.events[0], "id": "second", "timestamp": 1_700_000_000_001
    })
    manager = fem.FillEventsManager(
        exchange="example", user="test", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh()
    before = manager.get_events()[0]
    assert type(fem._stored_fill_raw(before)) is fem._CompactFillRaw
    assert all(
        type(fem._stored_fill_raw(event)) is fem._CompactFillRaw
        for event in manager.cache.load()
    )
    fetcher.events = []
    assert not (await manager.refresh()).replay_reused
    first, second = manager.get_events()
    assert first is not before
    assert all(
        type(fem._stored_fill_raw(event)) is fem._CompactFillRaw
        for event in (before, first, second)
    )
    assert (await manager.refresh()).replay_reused
    assert manager._empty_refresh_proof is not None
    assert manager._empty_refresh_proof.digest is not None
    assert manager._empty_refresh_proof.fallback_tape is None
    first.raw.append({"changed": True})
    first.raw[0]["data"]["details"].append(3)
    assert second.raw == raw
    assert not (await manager.refresh()).replay_reused
    assert manager.get_events()[0].raw == [
        {"data": {"details": [1, 2, 3]}}, {"changed": True}
    ]


@pytest.mark.asyncio
async def test_replay_matches_recompression_through_correction_and_restart(tmp_path, monkeypatch):
    async def exercise(path):
        fetcher = Fetcher()
        entry = fetcher.events[0]
        entry.update(raw=[{"source": "example", "data": {"value": False}}])
        manager = fem.FillEventsManager(
            exchange="example", user="test", fetcher=fetcher, cache_path=path
        )
        await manager.refresh()
        original = fem._stored_fill_raw(manager.get_events()[0])
        close = {
            **entry, "id": "close", "timestamp": entry["timestamp"] + 1,
            "side": "sell", "price": 102.0, "pnl_status": "pending",
            "raw": [{"source": "example", "data": {"value": 2}}],
        }
        results = []
        for batch in (
            [close], [close], [close],
            [{**entry, "qty": 3.0, "raw": [{"source": "example", "data": {"value": 0}}]}],
            [{**close, "pnl": 5.0, "pnl_status": "complete",
              "fees": [{"cost": 0.02, "currency": "USDT"}]}],
        ):
            fetcher.events = batch
            work = await manager.refresh()
            events = manager.get_events()
            persisted = fem._fill_tape_digest(manager.cache.load())
            results.append((work, fem._fill_tape_digest(events), persisted))
            if len(results) == 1:
                retained = fem._stored_fill_raw(events[0]) is original
        restarted = fem.FillEventsManager(
            exchange="example", user="test", fetcher=fetcher, cache_path=path
        )
        with monkeypatch.context() as patch:
            loaded = restarted.cache.load()
            patch.setattr(restarted.cache, "load", lambda **kwargs: loaded)
            await restarted.ensure_loaded()
        assert restarted.get_events() == manager.get_events()
        for cached, replayed in zip(loaded, restarted.get_events(), strict=True):
            assert (fem._stored_fill_raw(cached) is fem._stored_fill_raw(replayed)) == retained
        return retained, results, fem._fill_tape_digest(restarted.get_events())

    retained, results, digest = await exercise(tmp_path / "reuse")
    assert retained
    assert [work.replay_reused for work, _, _ in results] == [False, False, True, False, False]
    compact = fem._compact_fill_raw
    monkeypatch.setattr(
        fem, "_compact_fill_raw", lambda raw, fees, previous=None: compact(raw, fees)
    )
    reused, reference, reference_digest = await exercise(tmp_path / "rebuild")
    assert not reused
    assert results == reference
    assert digest == reference_digest is not None


@pytest.mark.asyncio
async def test_replay_rechecks_expanded_evidence_before_reusing_compact_raw(tmp_path, monkeypatch):
    fetcher = Fetcher()
    fetcher.events[0]["raw"] = [{"data": {"cost": 0.01, "flag": True}}]
    manager = fem.FillEventsManager(
        exchange="example", user="test", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh()
    before, = manager.get_events()
    fetcher.events = []
    annotate = fem.compute_psize_pprice

    def mutate(rows):
        annotate(rows)
        rows[0]["raw"][0]["data"]["flag"] = 1

    monkeypatch.setattr(fem, "compute_psize_pprice", mutate)
    await manager.refresh()
    after, = manager.get_events()
    assert manager._empty_refresh_proof is None
    assert before.to_dict()["raw"][0]["data"]["flag"] is True
    assert type(after.to_dict()["raw"][0]["data"]["flag"]) is int

    # Even byte-identical raw data cannot be compacted if fees now alias it.
    row = after.to_dict()
    row["fees"] = [row["raw"][0]["data"]]
    aliased = fem.FillEvent.from_dict(row, previous=after)
    assert aliased.raw[0]["data"] is aliased.fees[0]


def test_position_annotations_round_only_the_output():
    first = {**Fetcher().events[0], "qty": 1.0 / 3.0}
    second = {**first, "price": 120.0, "timestamp": first["timestamp"] + 1}
    key = (first["symbol"], "long")
    state = fem.compute_psize_pprice([second, first], {key: (1.0, 100.0)})
    size = 1.0 + first["qty"]
    final = size + second["qty"]
    basis = (size * first["pprice"] + second["qty"] * second["price"]) / final
    assert first["psize"] == round(size, 12) != size
    assert second["psize"] == round(final, 12)
    assert state[key] == (final, basis)


def test_fill_event_interns_only_categorical_fields():
    payload = {
        **Fetcher().events[0],
        "datetime": "2023-11-14T22:13:20",
        "source_ids": ["trade-001"],
        "pnl_status": "COMPLETE",
        "pnl_source": "AUTHORITATIVE",
        "pnl_synthetic_reason": "example_reason",
        "pnl_contract": fem.PNL_CONTRACT_CURRENT,
        "fees": [{"cost": 0.02, "currency": "USDT"}],
    }
    encoded = json.dumps(payload)
    first, second = (fem.FillEvent.from_dict(json.loads(encoded)) for _ in range(2))
    for field in (
        "symbol",
        "side",
        "pnl_status",
        "pnl_source",
        "pnl_synthetic_reason",
        "pnl_contract",
        "fee_source",
        "fee_quality",
        "fee_currency",
        "fee_conversion_source",
        "pb_order_type",
        "position_side",
    ):
        assert getattr(first, field) is getattr(second, field), field
    for field in ("id", "client_order_id", "datetime"):
        assert getattr(first, field) == getattr(second, field)
        assert getattr(first, field) is not getattr(second, field), field
    assert first.source_ids == second.source_ids
    assert first.source_ids[0] is not second.source_ids[0]


def test_compact_runtime_preserves_exact_evidence_and_mutation_isolation():
    def parse(value, order_reversed=False):
        runtime = {"run_id": "example-runtime", "value": value}
        if order_reversed:
            runtime = dict(reversed(list(runtime.items())))
        payload = {
            **Fetcher().events[0],
            "provenance": {
                "attribution": "first_ingested_by_runtime",
                "runtime": runtime,
            },
        }
        return fem.FillEvent.from_dict(json.loads(json.dumps(payload)))

    values = (True, 1, 1.0, -0.0, 0.0)
    events = [parse(value) for value in values]
    snapshots = [fem._stored_fill_provenance(event)["runtime"] for event in events]
    assert len({id(snapshot) for snapshot in snapshots}) == len(values)
    assert len({fem._fill_tape_digest([event]) for event in events}) == len(values)
    for value, event in zip(values, events):
        serialized = event.to_dict()["provenance"]
        assert type(serialized) is dict and type(serialized["runtime"]) is dict
        result = serialized["runtime"]["value"]
        assert type(result) is type(value)
        if type(value) is float:
            assert math.copysign(1, result) == math.copysign(1, value)

    first = events[0]
    second = parse(True)
    reordered = parse(True, order_reversed=True)
    assert fem._stored_fill_provenance(second)["runtime"] is snapshots[0]
    assert list(reordered.to_dict()["provenance"]["runtime"]) == ["value", "run_id"]
    assert fem._fill_tape_digest([reordered]) != fem._fill_tape_digest([first])
    assert (
        fem._stored_fill_provenance(first)["attribution"]
        is fem._stored_fill_provenance(second)["attribution"]
    )

    digest = fem._fill_tape_digest([first])
    policy = (0.0002, 0.001)
    proof = fem._FillReplayProof(policy, 0, digest, None)
    first.to_dict()["provenance"]["runtime"]["value"] = 1
    assert proof.matches([first], policy, 0)
    first.provenance["runtime"]["value"] = 1
    assert not proof.matches([first], policy, 0)
    assert proof.matches([second], policy, 0)
    assert proof.matches([parse(True)], policy, 0)


def test_compact_runtime_cache_is_bounded():
    cache = fem._intern_runtime_snapshot
    maxsize = cache.cache_info().maxsize
    assert maxsize == 256
    payload = Fetcher().events[0]
    first = fem.FillEvent.from_dict(
        {**payload, "provenance": {"runtime": {"run_id": "old-run"}}}
    )
    old_snapshot = fem._stored_fill_provenance(first)["runtime"]
    for index in range(maxsize):
        fem.FillEvent.from_dict(
            {**payload, "provenance": {"runtime": {"run_id": f"run-{index}"}}}
        )
    assert cache.cache_info().currsize == maxsize
    second = fem.FillEvent.from_dict({**payload, **first.to_dict()})
    assert fem._stored_fill_provenance(second)["runtime"] is not old_snapshot
    assert first.provenance == second.provenance == {"runtime": {"run_id": "old-run"}}


def test_unusual_runtime_evidence_remains_uncached_and_detached():
    class DictSubclass(dict):
        pass

    class IntSubclass(int):
        pass

    payload = Fetcher().events[0]
    for runtime in (
        {"nested": [1]},
        {"nested": {"flag": True}},
        DictSubclass(flag=True),
        {"value": IntSubclass(1)},
        {"value": float("nan")},
    ):
        provenance = {"runtime": runtime}
        first = fem.FillEvent.from_dict({**payload, "provenance": provenance})
        second = fem.FillEvent.from_dict({**payload, "provenance": provenance})
        stored = fem._stored_fill_provenance(first)
        assert type(stored["runtime"]) is type(runtime)
        first.provenance["runtime"]["changed"] = True
        assert "changed" not in second.provenance["runtime"]
        assert "changed" not in runtime

    runtime = {"run_id": "aliased"}
    original = fem.FillEvent.from_dict(
        {**payload, "provenance": {"runtime": runtime, "alias": runtime}}
    )
    assert original.provenance["runtime"] is original.provenance["alias"]
    original.provenance["event"] = original
    copied = deepcopy(original)
    assert copied.provenance["event"] is copied


@pytest.mark.asyncio
async def test_cached_runtime_survives_full_replay_and_invalidates_on_mutation(
    tmp_path,
):
    fetcher = Fetcher()
    runtime = {"run_id": "test-runtime", "flag": True}
    manager = fem.FillEventsManager(
        exchange="example",
        user="test",
        fetcher=fetcher,
        cache_path=tmp_path,
        runtime_identity=runtime,
    )
    await manager.refresh()
    (cached,) = manager.cache.load()
    snapshot = fem._stored_fill_provenance(cached)["runtime"]
    (event,) = manager.get_events()
    assert fem._stored_fill_provenance(event)["runtime"] is snapshot
    registered_provenance = event.to_dict()["provenance"]

    fetcher.events = []
    assert not (await manager.refresh()).replay_reused
    assert (await manager.refresh()).replay_reused
    (event,) = manager.get_events()
    assert fem._stored_fill_provenance(event)["runtime"] is snapshot
    assert event.to_dict()["provenance"] == registered_provenance

    event.provenance["runtime"]["flag"] = 1
    assert not (await manager.refresh()).replay_reused
    assert type(manager.get_events()[0].provenance["runtime"]["flag"]) is int
    assert cached.provenance["runtime"]["flag"] is True
    assert runtime["flag"] is True


def test_digest_serializes_one_event_at_a_time_in_tape_order(monkeypatch):
    first = fem.FillEvent.from_dict(Fetcher().events[0])
    second = replace(first, id="second", source_ids=["second"])
    calls = []
    dumps = fem.marshal.dumps

    def record(values, version):
        calls.append((values[0], version))
        return dumps(values, version)

    monkeypatch.setattr(fem, "marshal", SimpleNamespace(dumps=record))
    digest = fem._fill_tape_digest([first, second])
    assert calls == [(first.id, 2), (second.id, 2)]
    assert digest != fem._fill_tape_digest([second, first])
    assert digest != fem._fill_tape_digest([first])


@pytest.mark.parametrize("field_name", ["raw", "fees", "provenance"])
@pytest.mark.parametrize("old, new", [(True, 1), (True, 1.0), (1, 1.0), (-0.0, 0.0)])
def test_in_place_evidence_mutation_invalidates_digest_proof(field_name, old, new):
    nested = {"fact": [old]}
    evidence = nested if field_name == "provenance" else [nested]
    original = fem.FillEvent.from_dict(Fetcher().events[0])
    tape = [replace(original, **{field_name: evidence})]
    policy = (0.0002, 0.001)
    digest = fem._fill_tape_digest(tape)
    assert digest is not None
    proof = fem._FillReplayProof(
        fee_policy=policy, flat_replay_start_ms=0, digest=digest, fallback_tape=None
    )
    assert proof.matches(tape, policy, 0)
    event_evidence = getattr(tape[0], field_name)
    event_nested = event_evidence if field_name == "provenance" else event_evidence[0]
    event_nested["fact"][0] = new
    assert not proof.matches(tape, policy, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("field_name", ["pnl", "raw"])
async def test_nan_refuses_digest_and_fallback_proofs(tmp_path, field_name):
    manager = await ready(tmp_path)
    event, = manager.get_events()
    nan = float("nan")
    evidence = nan if field_name == "pnl" else [{"nested": [nan]}]
    event = replace(event, **{field_name: evidence})
    manager._events[0] = event
    assert fem._fill_tape_digest([event]) is None
    # Deepcopy preserves the identity of the float, which container equality can accept.
    assert not fem._same_fill_tape([event], deepcopy([event]))

    for _ in range(2):
        assert not (await manager.refresh()).replay_reused
        assert manager._empty_refresh_proof is None


@pytest.mark.asyncio
async def test_in_place_evidence_mutation_during_replay_prevents_proof(tmp_path, monkeypatch):
    manager = await ready(tmp_path)
    manager.get_events()[0].raw.append({"nested": [1]})
    replay = fem.compute_psize_pprice

    def mutate(payload):
        replay(payload)
        payload[0]["raw"][0]["nested"].append(2)

    monkeypatch.setattr(fem, "compute_psize_pprice", mutate)
    assert not (await manager.refresh()).replay_reused
    assert manager.get_events()[0].raw == [{"nested": [1, 2]}]
    assert manager._empty_refresh_proof is None


@pytest.mark.asyncio
@pytest.mark.parametrize("old, new", [(False, 0), (1, 1.0), (-0.0, 0.0)])
async def test_same_id_evidence_correction_replays_and_persists(tmp_path, old, new):
    manager = await ready(tmp_path)
    event, = manager.get_events()
    manager.fetcher.events = [{**event.to_dict(), "raw": [{"fact": old}]}]
    await manager.refresh()
    manager.fetcher.events = []
    await manager.refresh()
    assert manager._empty_refresh_proof.digest is not None

    manager.fetcher.events = [{**event.to_dict(), "raw": [{"fact": new}]}]
    work = await manager.refresh()
    assert not work.replay_reused and work.changed_overlap_rows == 1
    for saved in (manager.get_events()[0], manager.cache.load()[0]):
        result = saved.raw[0]["fact"]
        assert type(result) is type(new)
        if type(new) is float:
            assert math.copysign(1, result) == math.copysign(1, new)


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['fee_policy', 'raw', 'fees', 'provenance', 'source_ids',
                                  'position', 'pending', 'late_fill', 'explicit_position',
                                  'raw_type', 'observation'])
async def test_changed_inputs_match_full_replay(tmp_path, monkeypatch, change):
    cached = await ready(tmp_path / 'cached')
    reference = await ready(tmp_path / 'reference')
    for manager in (cached, reference):
        event = manager._events[0]
        if change == 'fee_policy':
            manager.max_abs_fee_fraction = .00001
        elif change == 'raw':
            event.raw.append({'startPosition': '4', 'dir': 'Open Long'})
        elif change == 'fees':
            manager._events[0] = replace(event, fees=[{'cost': .1, 'currency': 'USDT'}])
        elif change == 'provenance':
            event.provenance['test'] = {'nested': [1]}
        elif change == 'source_ids':
            event.source_ids.append('additional-component')
        elif change == 'position':
            manager._events[0] = replace(event, psize=999., pprice=999.)
        elif change == 'pending':
            manager._events[0] = replace(event, pnl_status='pending')
        elif change == 'late_fill':
            # A late execution in the same timestamp cohort changes replay.
            manager.fetcher.events = [{**event.to_dict(), 'id': 'late', 'source_ids': ['late'], 'price': 110.}]
        elif change == 'explicit_position':
            manager.fetcher.events = [{**event.to_dict(), 'psize': 999.0}]
        elif change == 'raw_type':
            event.raw.append({'nested': {'reported': True}})
            # True == 1 in Python, but they are distinct raw evidence.
            manager.fetcher.events = [{**event.to_dict(), 'raw': [
                {'nested': {'reported': 1}},
            ]}]
        else:
            manager.fetcher.observations = [fem.PnlObservation(
                symbol=event.symbol, position_side='long', scope='position_cycle',
                realized_pnl=5., source='test', source_id='cycle', close_time=event.timestamp,
            )]
    calls = []
    original = fem.compute_psize_pprice
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(fem, 'compute_psize_pprice', counted)
    reference._empty_refresh_proof = None
    await cached.refresh(mark_refreshed=False)
    await reference.refresh(mark_refreshed=False)
    assert len(calls) == 2
    assert cached.get_events() == reference.get_events()
    assert cached.fetcher.calls == reference.fetcher.calls
    for name in ('oldest_event_ts', 'newest_event_ts', 'known_gaps', 'pnl_contract'):
        assert cached.cache.load_metadata().get(name) == reference.cache.load_metadata().get(name)


@pytest.mark.asyncio
@pytest.mark.parametrize("as_batch", [True, False])
async def test_duplicate_overlap_skips_replay_and_verifies_disk_once(tmp_path, monkeypatch, as_batch):
    manager = await ready(tmp_path)
    event, = manager.get_events()
    day = fem._day_key(event.timestamp)
    path = tmp_path / f"{day}.json"
    assert event.psize > 0 and event.pprice > 0
    raw = event.to_dict()
    raw.pop("psize")
    raw.pop("pprice")
    manager.fetcher.events = [raw]
    if not as_batch:
        fetch = manager.fetcher.fetch

        async def returns_rows(start, end, details, on_batch=None):
            return await fetch(start, end, details)

        monkeypatch.setattr(manager.fetcher, "fetch", returns_rows)

    checked = []
    original = manager.cache._stage_day_writes

    def stage(days):
        checked.append(list(days))
        return original(days)

    monkeypatch.setattr(manager.cache, "_stage_day_writes", stage)
    monkeypatch.setattr(fem, "compute_psize_pprice", lambda *_: pytest.fail("redundant replay"))
    before = path.stat()
    start, end = event.timestamp, event.timestamp + 1_000
    manager.cache.add_known_gap(start, end, reason=fem.GAP_REASON_FETCH_FAILED)
    checkpoint = manager.cache.load_metadata()["last_refresh_ms"]
    work = await manager.refresh(start_ms=start, end_ms=end, mark_refreshed=False)
    assert work == fem.FillRefreshWork(
        received_rows=1,
        duplicate_rows=1,
        changed_overlap_rows=0,
        ignored_overlap_rows=0,
        pnl_observations=0,
        duplicate_days_checked=1,
        day_replacements=0,
        replay_reused=True,
    )
    assert checked == [[day]]
    assert (path.stat().st_ino, path.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert manager.get_events() == [event]
    assert manager.cache.load_metadata()["last_refresh_ms"] == checkpoint
    assert manager.cache.load_metadata()["known_gaps"] == []
    assert len(manager.fetcher.calls) == 3

    # An identical exchange row also repairs missing on-disk coverage.
    path.unlink()
    assert (await manager.refresh()).day_replacements == 1
    assert manager.cache.load() == [event]


@pytest.mark.asyncio
async def test_duplicate_repairs_durable_raw_evidence_type(tmp_path):
    fetcher = Fetcher()
    fetcher.events[0]["raw"] = [{"reported": False}]
    manager = fem.FillEventsManager(
        exchange="example", user="test", fetcher=fetcher, cache_path=tmp_path,
    )
    await manager.refresh()
    raw = deepcopy(fetcher.events)
    fetcher.events = []
    await manager.refresh()
    event, = manager.get_events()
    path = tmp_path / f"{fem._day_key(event.timestamp)}.json"
    incorrect = json.loads(path.read_text())
    incorrect[0]["raw"][0]["reported"] = 0
    assert incorrect == [event.to_dict()]
    path.write_text(json.dumps(incorrect))

    fetcher.events = raw
    work = await manager.refresh()
    assert work.duplicate_rows == 1 and work.replay_reused
    assert work.day_replacements == 1
    assert manager.cache.load()[0].raw[0]["reported"] is False


def partial_close(opening, **overrides):
    return {
        **opening, "id": "partial", "timestamp": opening["timestamp"] + 86_400_000,
        "side": "sell", "qty": 0.5, "price": 102.0, "pnl": 1.0,
        "fees": [{"currency": "USDT", "cost": 0.01}],
        "raw": [{"source": "fetch_my_trades", "data": {"id": "partial", "maker": True}}],
        **overrides,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("exchange", ["bybit", "hyperliquid", "example"])
async def test_clean_append_proves_next_duplicate_against_full_replay(tmp_path, exchange):
    cached, reference = [
        fem.FillEventsManager(exchange=exchange, user="test", fetcher=Fetcher(), cache_path=path)
        for path in (tmp_path / "cached", tmp_path / "reference")
    ]
    opening = Fetcher().events[0]
    close = partial_close(opening)
    if exchange == "hyperliquid":
        # Native evidence includes a unit held before the local history.
        close["raw"][0]["data"].update(
            side="sell", info={"startPosition": "3", "sz": "0.5", "px": "102", "closedPnl": "1"}
        )
    for manager in (cached, reference):
        await manager.refresh()
        await manager.refresh()
        assert manager._empty_refresh_proof is not None

    for index, batch in enumerate((
        [opening, close],
        [close, opening],
        [{**close, "pnl": 1.25}],
        [{**close, "pnl": 1.25, "fees": [{"currency": "USDT", "cost": 0.03}]}],
    )):
        reference._empty_refresh_proof = None
        for manager in (cached, reference):
            manager.fetcher.events = batch
        work = await cached.refresh()
        full = await reference.refresh()
        assert work.replay_reused == (index == 1)
        assert not full.replay_reused
        assert replace(work, replay_reused=False) == full
        if index == 0:
            assert cached._empty_refresh_proof.digest == fem._fill_tape_digest(cached.get_events())
        if index == 1:
            assert work.duplicate_rows == 2 and work.day_replacements == 0
        assert len(cached.fetcher.calls) == index + 3
        assert fem._same_fill_tape(cached.get_events(), reference.get_events())
        assert cached.reconstruct_equity_curve(1000) == reference.reconstruct_equity_curve(1000)
        assert fem._same_fill_tape(cached.cache.load(), reference.cache.load())
        for day in (fem._day_key(row["timestamp"]) for row in (opening, close)):
            file = f"{day}.json"
            assert (tmp_path / "cached" / file).read_bytes() == (
                tmp_path / "reference" / file
            ).read_bytes()
    remaining = 2.5 if exchange == "hyperliquid" else 1.5
    assert [(ev.id, ev.psize, ev.pprice) for ev in cached.get_events()] == [
        ("open", 2.0, 100.0), ("partial", remaining, 100.0)
    ]
    assert cached.get_pnl_sum() == pytest.approx(cached.get_events()[0].fee_paid + 1.25 - 0.03)


@pytest.mark.asyncio
@pytest.mark.parametrize("ambiguous", [False, True])
async def test_same_ms_append_proves_replay_order_against_full_replay(tmp_path, ambiguous):
    cached, reference = [
        fem.FillEventsManager(exchange="hyperliquid", user="test", fetcher=Fetcher(), cache_path=path)
        for path in (tmp_path / "cached", tmp_path / "reference")
    ]
    opening = Fetcher().events[0]

    def close(name, start):
        row = partial_close(opening, id=name, provenance={"runtime": {"run_id": name}})
        row["raw"][0]["data"].update(
            id=name, side="sell",
            info={"startPosition": start, "sz": "0.5", "px": "102", "closedPnl": "1"},
        )
        return row

    # The native chain is 2 -> 1.5 -> 1. Equal starts give no ordering evidence.
    batch = [close("second", "2" if ambiguous else "1.5"), close("first", "2")]
    for manager in (cached, reference):
        await manager.refresh()
        await manager.refresh()
        assert manager._empty_refresh_proof is not None
        manager.fetcher.events = batch

    for duplicate in (False, True):
        reference._empty_refresh_proof = None
        work = await cached.refresh()
        full = await reference.refresh()
        assert not full.replay_reused
        assert replace(work, replay_reused=False) == full
        assert len(cached.fetcher.calls) == (4 if duplicate else 3)
        assert fem._same_fill_tape(cached.get_events(), reference.get_events())
        assert fem._same_fill_tape(cached.cache.load(), reference.cache.load())
        assert cached.reconstruct_equity_curve(1000) == reference.reconstruct_equity_curve(1000)
        assert work.replay_reused == duplicate
        assert cached._empty_refresh_proof.digest == fem._fill_tape_digest(cached.get_events())
        if duplicate:
            assert work.duplicate_rows == 2 and work.day_replacements == 0
    expected = (
        [("second", 1.5), ("first", 1.5)] if ambiguous else [("first", 1.5), ("second", 1.0)]
    )
    tail = cached.get_events()[1:]
    assert [(ev.id, ev.psize) for ev in tail] == expected
    for event in tail:
        assert event.provenance["runtime"]["run_id"] == event.id
        assert event.fee_paid == -0.01


@pytest.mark.asyncio
async def test_successive_appends_keep_a_complete_proof_without_rehashing_history(tmp_path, monkeypatch):
    manager = await ready(tmp_path)
    opening = Fetcher().events[0]
    close = partial_close(opening)
    second = {**close, "id": "second", "timestamp": close["timestamp"] + 1, "raw": []}
    third = {**second, "id": "third", "timestamp": second["timestamp"] + 1}
    manager.fetcher.events = [second, close]
    assert not (await manager.refresh()).replay_reused
    assert manager._empty_refresh_proof.digest == fem._fill_tape_digest(manager.get_events())

    histories = []
    extend = fem._extend_fill_digest

    def counted(digest, tape, **kwargs):
        histories.append([event.id for event in tape])
        return extend(digest, tape, **kwargs)

    manager.fetcher.events = [third]
    with monkeypatch.context() as patch:
        patch.setattr(fem, "_extend_fill_digest", counted)
        assert not (await manager.refresh()).replay_reused
    assert [rows for rows in histories if "open" in rows] == [["open", "partial", "second"]]
    assert manager._empty_refresh_proof.digest == fem._fill_tape_digest(manager.get_events())
    assert (await manager.refresh()).replay_reused
    assert [(ev.id, ev.psize) for ev in manager.get_events()] == [
        ("open", 2.0), ("partial", 1.5), ("second", 1.0), ("third", 0.5)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["late", "equal", "explicit", "policy", "regroup", "prefix"])
async def test_uncertain_append_cannot_seed_proof(tmp_path, change):
    manager = await ready(tmp_path)
    opening = Fetcher().events[0]
    close = partial_close(opening)
    if change in ("late", "equal"):
        close["timestamp"] = opening["timestamp"] - int(change == "late")
    elif change == "explicit":
        close["pprice"] = 123.0
    elif change == "policy":
        manager.max_abs_fee_fraction = 0.00001
    elif change == "regroup":
        close["source_ids"] = ["open", "partial"]
    else:
        manager.get_events()[0].raw.append({"fact": True})
    manager.fetcher.events = [close]
    assert not (await manager.refresh()).replay_reused
    assert manager._empty_refresh_proof is None
    manager.fetcher.events = []
    assert not (await manager.refresh()).replay_reused


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["psize", "pprice", "raw", "fees"])
async def test_append_proof_includes_annotations_and_nested_evidence(tmp_path, field):
    manager = await ready(tmp_path)
    manager.fetcher.events = [partial_close(Fetcher().events[0])]
    await manager.refresh()
    assert manager._empty_refresh_proof is not None
    event = manager._events[-1]
    if field == "raw":
        event.raw[0]["data"]["maker"] = 1
    elif field == "fees":
        event.fees[0]["cost"] = 0.02
    else:
        manager._events[-1] = replace(event, **{field: 99.0})
    manager.fetcher.events = []
    assert not (await manager.refresh()).replay_reused
    assert manager.get_events()[-1].psize == 1.5
    assert manager.get_events()[-1].pprice == 100.0


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [0, 1])
async def test_append_rejects_mutation_during_annotation(tmp_path, monkeypatch, index):
    manager = await ready(tmp_path)
    manager.fetcher.events = [partial_close(Fetcher().events[0])]
    annotate = fem.compute_psize_pprice

    def mutate(rows):
        annotate(rows)
        rows[index]["raw"].append({"changed": True})

    monkeypatch.setattr(fem, "compute_psize_pprice", mutate)
    await manager.refresh()
    assert manager.get_events()[index].raw[-1] == {"changed": True}
    assert manager._empty_refresh_proof is None


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [OSError, asyncio.CancelledError])
async def test_append_proof_waits_for_final_day_publication(tmp_path, monkeypatch, error):
    manager = await ready(tmp_path)
    manager.fetcher.events = [partial_close(Fetcher().events[0])]
    save = manager._save_refresh_days

    async def fail_final(days):
        if any(row.psize > 0 for rows in days.values() for row in rows):
            raise error()
        return await save(days)

    monkeypatch.setattr(manager, "_save_refresh_days", fail_final)
    with pytest.raises(error):
        await manager.refresh()
    assert manager._empty_refresh_proof is None
    assert [row.id for row in manager.get_events()] == ["open"]
    monkeypatch.setattr(manager, "_save_refresh_days", save)
    assert not (await manager.refresh()).replay_reused
    assert manager.cache.load() == manager.get_events()
    restarted = fem.FillEventsManager(
        exchange="example", user="test", fetcher=manager.fetcher, cache_path=tmp_path
    )
    assert not (await restarted.refresh()).replay_reused
    assert restarted.get_events() == manager.get_events()


@pytest.mark.asyncio
async def test_duplicate_only_refresh_can_establish_proof_without_empty_fetch(tmp_path):
    manager = await ready(tmp_path)
    manager._empty_refresh_proof = None
    event, = manager.get_events()
    manager.fetcher.events = [event.to_dict()]
    first = await manager.refresh()
    second = await manager.refresh()
    assert first.duplicate_rows == second.duplicate_rows == 1
    assert first.replay_reused is False and second.replay_reused is True
    assert first.day_replacements == second.day_replacements == 0


@pytest.mark.asyncio
async def test_changed_fill_replays_duplicate_day_and_preserves_same_timestamp_order(tmp_path):
    manager = await ready(tmp_path)
    entry, = manager.get_events()
    later = [
        {**entry.to_dict(), "id": key, "source_ids": [key],
         "timestamp": entry.timestamp + 86_400_000, "datetime": "", "qty": qty}
        for key, qty in (("second", 1.0), ("third", 3.0))
    ]
    manager.fetcher.events = later
    await manager.refresh()
    manager.fetcher.events = []
    await manager.refresh()
    assert manager._empty_refresh_proof is not None
    original = manager.get_events()

    duplicates = [event.to_dict() for event in reversed(original[1:])]
    for event in duplicates:
        event.pop("psize")
        event.pop("pprice")
    correction = {**entry.to_dict(), "qty": 4.0}
    manager.fetcher.events = [*duplicates, correction]
    work = await manager.refresh()
    assert work.duplicate_rows == 2 and work.changed_overlap_rows == 1
    assert work.replay_reused is False
    expected = manager.get_events()
    assert [(ev.id, ev.psize) for ev in expected] == [
        ("open", 4.0), ("second", 5.0), ("third", 8.0),
    ]
    assert manager.cache.load() == expected
    restarted = fem.FillEventsManager(
        exchange="example", user="test", fetcher=Fetcher(), cache_path=tmp_path,
    )
    await restarted.ensure_loaded()
    assert restarted.get_events() == expected


@pytest.mark.asyncio
async def test_duplicate_after_failed_correction_repairs_day_before_checkpoint(tmp_path, monkeypatch):
    manager = await ready(tmp_path)
    event, = manager.get_events()
    checkpoint = manager.cache.load_metadata()["last_refresh_ms"]
    save_metadata = manager.cache.save_metadata

    def fail_metadata(_metadata):
        raise OSError("failed refresh checkpoint")

    manager.fetcher.events = [{**event.to_dict(), "price": 101.0}]
    monkeypatch.setattr(manager.cache, "save_metadata", fail_metadata)
    with pytest.raises(OSError, match="failed refresh checkpoint"):
        await manager.refresh()
    assert manager.cache.load_metadata()["last_refresh_ms"] == checkpoint
    assert manager.cache.load()[0].price == 101.0
    assert manager.get_events() == [event]
    assert manager._empty_refresh_proof is None

    monkeypatch.setattr(manager.cache, "save_metadata", save_metadata)
    manager.fetcher.events = [event.to_dict()]
    work = await manager.refresh()
    assert work.duplicate_rows == 1 and work.day_replacements == 1
    assert work.replay_reused is False
    assert manager.cache.load() == [event]


@pytest.mark.asyncio
async def test_nested_mutation_does_not_alias_proof(tmp_path, monkeypatch):
    manager = await ready(tmp_path)
    manager._events[0].raw.append({'nested': {'value': [1]}})
    await manager.refresh()
    assert manager._empty_refresh_proof is not None
    manager.get_events()[0].raw[0]['nested']['value'].append(2)
    calls = []
    original = fem.compute_psize_pprice
    def counted(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(fem, 'compute_psize_pprice', counted)
    await manager.refresh()
    assert calls == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("before, after", [
    (False, 0),
    (1, 1.0),
    (-0.0, 0.0),
    ([1], (1,)),
    ([1], _ListSubclass([1])),
    (1, _BufferEvidence(1)),
])
async def test_nested_type_change_outside_overlap_invalidates_replay_proof(
    tmp_path, monkeypatch, before, after
):
    manager = await ready(tmp_path)
    prior, = manager.get_events()
    prior.raw.append({"raw_fact": before})
    later = {**prior.to_dict(), "id": "later", "source_ids": ["later"],
             "timestamp": prior.timestamp + 1000, "raw": []}
    manager.fetcher.events = [later]
    await manager.refresh()
    manager.fetcher.events = []
    await manager.refresh()
    assert manager._empty_refresh_proof.digest is not None

    prior, later = manager.get_events()
    prior.raw[0]["raw_fact"] = after
    manager.fetcher.events = [later.to_dict()]
    calls = []
    replay = fem.compute_psize_pprice

    def counted(payload):
        calls.append(1)
        return replay(payload)

    monkeypatch.setattr(fem, "compute_psize_pprice", counted)
    work = await manager.refresh()
    assert work.duplicate_rows == 1 and work.replay_reused is False
    assert calls == [1]


@pytest.mark.asyncio
async def test_fetch_failure_and_checkpoint_failure_do_not_become_success(tmp_path, monkeypatch):
    manager = await ready(tmp_path)
    checkpoint = manager.cache.load_metadata()['last_refresh_ms']
    manager.fetcher.error = RuntimeError('offline synthetic failure')
    with pytest.raises(RuntimeError, match='synthetic failure'):
        await manager.refresh(start_ms=10, end_ms=20)
    assert manager.cache.load_metadata()['last_refresh_ms'] == checkpoint
    assert manager.cache.load_metadata()['known_gaps']
    manager.fetcher.error = None
    monkeypatch.setattr(manager.cache, 'update_metadata_from_events', lambda *a, **k: (_ for _ in ()).throw(OSError('disk failure')))
    with pytest.raises(OSError, match='disk failure'):
        await manager.refresh()
    assert manager._empty_refresh_proof is None


@pytest.mark.asyncio
async def test_restart_reconstructs_without_proof(tmp_path, monkeypatch):
    manager = await ready(tmp_path)
    events = manager.get_events()
    restarted = fem.FillEventsManager(exchange='example', user='test', fetcher=Fetcher(), cache_path=tmp_path)
    restarted.fetcher.events = []
    assert restarted._empty_refresh_proof is None
    await restarted.refresh()
    assert restarted.get_events() == events
    assert restarted._empty_refresh_proof is not None


@pytest.mark.asyncio
async def test_pnl_only_enrichment_after_cached_empty_refresh(tmp_path, monkeypatch):
    manager = await ready(tmp_path)
    synthesized = []
    original_synthesize = manager._synthesize_missing_pnls

    def count_synthesis(payload):
        synthesized.append([row['id'] for row in payload if row['pnl_status'] == 'pending'])
        return original_synthesize(payload)

    monkeypatch.setattr(manager, '_synthesize_missing_pnls', count_synthesis)
    opened = manager._events[0]
    manager.fetcher.events = [{**opened.to_dict(), 'id': 'close', 'source_ids': ['close'], 'timestamp': opened.timestamp+1000,
                               'qty': -2., 'side': 'sell', 'price': 110., 'pb_order_type': 'close',
                               'pnl': 0., 'pnl_status': 'pending'}]
    await manager.refresh()
    assert synthesized == [['close']]
    manager.fetcher.events = [manager.get_events()[-1].to_dict()]
    await manager.refresh()
    assert synthesized == [['close']]
    manager.fetcher.events = []
    await manager.refresh()
    await manager.refresh()
    assert manager._empty_refresh_proof is not None
    assert manager.get_events()[-1].pnl == 20.
    manager.fetcher.observations = [fem.PnlObservation(
        scope='position_cycle', source='test', symbol=opened.symbol, position_side='long',
        realized_pnl=25., source_id='cycle', open_time=opened.timestamp,
        close_time=opened.timestamp+1000, close_size=2.,
    )]
    await manager.refresh()
    assert sum(event.pnl + event.fee_paid for event in manager.get_events()) == pytest.approx(25.)
    assert manager.get_events()[-1].pnl_source == fem.PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED
    assert manager._empty_refresh_proof is None
    assert synthesized == [['close']]


@pytest.mark.asyncio
async def test_cancelled_fetch_preserves_checkpoint(tmp_path):
    manager = await ready(tmp_path)
    checkpoint = manager.cache.load_metadata()['last_refresh_ms']
    manager.fetcher.error = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await manager.refresh()
    assert manager.cache.load_metadata()['last_refresh_ms'] == checkpoint


class _WorkerPause:
    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.loop_thread = get_ident()
        self.entered = asyncio.Event()
        self.release = Event()

    def wait_in_worker(self):
        assert get_ident() != self.loop_thread
        self.loop.call_soon_threadsafe(self.entered.set)
        assert self.release.wait(5), "worker never released"


@pytest.mark.asyncio
async def test_worker_digest_does_not_replace_concurrently_expanded_raw(tmp_path, monkeypatch):
    manager = await ready(tmp_path)
    event, = manager.get_events()
    compact = fem._stored_fill_raw(event)
    assert type(compact) is fem._CompactFillRaw
    pause = _WorkerPause()
    expand = fem._CompactFillRaw.expand
    worker_expansions = []

    def forbid_worker_expand(raw):
        if raw is compact and get_ident() != pause.loop_thread:
            worker_expansions.append(raw)
        return expand(raw)

    original_digest = fem._fill_tape_digest

    def paused_digest(tape, *, validate=True):
        if get_ident() != pause.loop_thread:
            pause.wait_in_worker()
        return original_digest(tape, validate=validate)

    monkeypatch.setattr(fem._CompactFillRaw, "expand", forbid_worker_expand)
    monkeypatch.setattr(fem, "_fill_tape_digest", paused_digest)
    work = asyncio.create_task(manager.refresh())
    try:
        await asyncio.wait_for(pause.entered.wait(), 2)
        assert fem._stored_fill_raw(event) is compact
        public = event.raw
        assert type(public) is list
        assert fem._stored_fill_raw(event) is public
    finally:
        pause.release.set()
        result = await work
    assert result.replay_reused
    assert worker_expansions == []
    assert event.raw is public


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["cache_load", "cache_replay", "proof_match", "proof_build"])
async def test_fill_tape_work_leaves_event_loop_responsive(tmp_path, monkeypatch, stage):
    manager = await ready(tmp_path)
    if stage in {"cache_load", "cache_replay"}:
        manager = fem.FillEventsManager(
            exchange="example", user="test", fetcher=Fetcher(), cache_path=tmp_path
        )
        operation = manager.ensure_loaded
    else:
        operation = manager.refresh
    if stage == "cache_load":
        owner, attr = manager.cache, "load"
    elif stage == "cache_replay":
        owner, attr = fem, "compute_psize_pprice"
    else:
        owner, attr = fem, "_fill_tape_digest"
        if stage == "proof_build":
            manager._empty_refresh_proof = None

    pause = _WorkerPause()
    original = getattr(owner, attr)
    calls = []

    def paused(*args, **kwargs):
        calls.append(1)
        pause.wait_in_worker()
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, attr, paused)
    heartbeat_ticks = 0

    async def heartbeat():
        nonlocal heartbeat_ticks
        while not pause.release.is_set():
            await asyncio.sleep(0)
            heartbeat_ticks += 1

    pulse = asyncio.create_task(heartbeat())
    work = asyncio.create_task(operation())
    try:
        await asyncio.wait_for(pause.entered.wait(), 2)
        start_ticks = heartbeat_ticks
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert heartbeat_ticks > start_ticks
        assert not work.done()
    finally:
        pause.release.set()
        try:
            result = await work
        finally:
            await pulse
    assert len(calls) == (2 if stage == "proof_build" else 1)
    if stage == "proof_match":
        assert result.replay_reused
    assert manager._empty_refresh_proof is not None or stage.startswith("cache_")


@pytest.mark.asyncio
async def test_cancelled_cache_load_drains_before_retry(tmp_path, monkeypatch):
    await ready(tmp_path)
    manager = fem.FillEventsManager(
        exchange="example", user="test", fetcher=Fetcher(), cache_path=tmp_path
    )
    pause = _WorkerPause()
    load = manager.cache.load
    calls = []

    def paused_load(**kwargs):
        calls.append(1)
        pause.wait_in_worker()
        return load(**kwargs)

    monkeypatch.setattr(manager.cache, "load", paused_load)
    first = asyncio.create_task(manager.ensure_loaded())
    retry = None
    try:
        await asyncio.wait_for(pause.entered.wait(), 2)
        first.cancel()
        retry = asyncio.create_task(manager.ensure_loaded())
        await asyncio.sleep(0)
        assert not first.done()
        assert calls == [1]
        assert not manager._loaded
        assert manager.get_events() == []
    finally:
        pause.release.set()
        try:
            if first.cancelling():
                with pytest.raises(asyncio.CancelledError):
                    await first
            else:
                await first
        finally:
            if retry is not None:
                await retry

    assert calls == [1, 1]
    assert manager._loaded
    assert len(manager.get_events()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_refresh_replay_keeps_published_tape_stable(tmp_path, monkeypatch, cancel):
    fetcher = Fetcher()
    fetcher.events[0].update(
        raw=[{"source": "example", "data": {"details": [1, 2]}}],
        fees=[{"currency": "USDT", "cost": 0.01}],
    )
    manager = fem.FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=fetcher, cache_path=tmp_path,
        runtime_identity={"run_id": "test-run"},
    )
    await manager.refresh()
    (before,) = manager.get_events()
    compact = fem._stored_fill_raw(before)
    assert type(compact) is fem._CompactFillRaw
    before_payload = deepcopy(before.to_dict())
    checkpoint = manager.cache.load_metadata()["last_refresh_ms"]
    next_price = before.price + 1
    fetcher.events = [
        {**fetcher.events[0], "id": "next", "timestamp": before.timestamp + 1, "price": next_price}
    ]
    pause = _WorkerPause()
    replay = fem.compute_psize_pprice

    def paused(payload):
        replay(payload)
        assert payload[0]["raw"] == before_payload["raw"]
        assert payload[0]["fees"] == before_payload["fees"]
        assert payload[1]["pprice"] != before.pprice
        pause.wait_in_worker()
        if cancel:
            raise ValueError("worker failed during cancellation")

    monkeypatch.setattr(fem, "compute_psize_pprice", paused)
    work = asyncio.create_task(manager.refresh())
    try:
        await asyncio.wait_for(pause.entered.wait(), 2)
        assert manager._refresh_lock.locked()
        assert manager.get_events()[0] is before
        assert fem._stored_fill_raw(before) is compact
        # Public access can materialize evidence while replay is suspended.
        public_raw = before.raw
        assert public_raw == before_payload["raw"]
        assert before.raw is public_raw
        assert before.provenance == before_payload["provenance"]
        assert before.to_dict() == before_payload
        assert manager.cache.load_metadata()["last_refresh_ms"] == checkpoint
        if cancel:
            work.cancel()
            await asyncio.sleep(0)
            work.cancel()
            await asyncio.sleep(0)
            assert manager._refresh_lock.locked()
            assert not work.done()
    finally:
        pause.release.set()
        if cancel and work.cancelling():
            with pytest.raises(asyncio.CancelledError):
                await work
        else:
            await work

    assert not manager._refresh_lock.locked()
    assert before.to_dict() == before_payload
    if cancel:
        assert manager.get_events()[0] is before
        assert not manager._loaded
        assert manager.cache._metadata is None
        assert manager._empty_refresh_proof is None
        assert manager.cache.load_metadata()["last_refresh_ms"] == checkpoint
        monkeypatch.setattr(fem, "compute_psize_pprice", replay)
        await manager.refresh()
        assert manager._loaded
    first, second = manager.get_events()
    assert first.to_dict() == before_payload
    assert second.pprice == (before.price + next_price) / 2


@pytest.mark.asyncio
async def test_hyperliquid_noop_refresh_skips_raw_expansion_and_preserves_accounting(
    tmp_path, monkeypatch
):
    base_ts = 1_700_000_000_000
    trades = [
        {
            "id": "hl-1",
            "order": "5001",
            "timestamp": base_ts,
            "symbol": "BTC/USDC:USDC",
            "side": "buy",
            "amount": 2.0,
            "price": 100.0,
            "fee": {"currency": "USDC", "cost": 0.04},
            "info": {
                "tid": "hl-1",
                "oid": 5001,
                "coin": "BTC",
                "px": "100.0",
                "sz": "2.0",
                "side": "B",
                "time": base_ts,
                "startPosition": "0.0",
                "dir": "Open Long",
                "closedPnl": "0.0",
                "fee": "0.04",
                "feeToken": "USDC",
                "cloid": "0x00000000000000000000000000000001",
            },
        },
        {
            "id": "hl-2",
            "order": "5002",
            "timestamp": base_ts + 1_000,
            "symbol": "BTC/USDC:USDC",
            "side": "sell",
            "amount": 1.0,
            "price": 110.0,
            "fee": {"currency": "USDC", "cost": 0.02},
            "info": {
                "tid": "hl-2",
                "oid": 5002,
                "coin": "BTC",
                "px": "110.0",
                "sz": "1.0",
                "side": "A",
                "time": base_ts + 1_000,
                "startPosition": "2.0",
                "dir": "Close Long",
                "closedPnl": "10.0",
                "fee": "0.02",
                "feeToken": "USDC",
                "cloid": "0x00000000000000000000000000000002",
            },
        },
    ]

    class _HyperliquidApi:
        async def fetch_my_trades(self, since=None, limit=500, params=None):
            return [deepcopy(t) for t in trades if since is None or t["timestamp"] >= since]

    fetcher = fem.HyperliquidFetcher(_HyperliquidApi(), symbol_resolver=lambda s: s)
    manager = fem.FillEventsManager(
        exchange="hyperliquid",
        user="test",
        fetcher=fetcher,
        cache_path=tmp_path,
        runtime_identity={"run_id": "hl-run", "passivbot_version": "9.0.0"},
    )
    assert await manager.refresh_for_lookback(base_ts - 1_000) is True
    manager.set_history_scope("window")

    # Reload from disk so raw evidence is compacted into _CompactFillRaw and runtime into _FillRuntimeSnapshot.
    reloaded = fem.FillEventsManager(
        exchange="hyperliquid",
        user="test",
        fetcher=fetcher,
        cache_path=tmp_path,
        runtime_identity={"run_id": "hl-run", "passivbot_version": "9.0.0"},
    )
    await reloaded.ensure_loaded()
    assert all(
        type(fem._stored_fill_raw(ev)) is fem._CompactFillRaw for ev in reloaded.get_events()
    )
    # Establish proof on first refresh after reload.
    first_work = await reloaded.refresh_latest(overlap=20)
    assert first_work.duplicate_rows == 2
    assert reloaded._empty_refresh_proof is not None
    expected_events = deepcopy(reloaded.get_events())
    expected_coverage = reloaded.get_coverage_status(start_ms=base_ts - 1_000, end_ms=base_ts + 5_000)
    assert expected_coverage["ready"] is True

    # Empty no-op refresh must reuse proof WITHOUT expanding any _CompactFillRaw in _fill_tape_digest.
    expansions = []
    original_expand = fem._CompactFillRaw.expand

    def counted_expand(raw):
        expansions.append(raw)
        return original_expand(raw)

    monkeypatch.setattr(fem._CompactFillRaw, "expand", counted_expand)
    monkeypatch.setattr(fem, "compute_psize_pprice", lambda *_: pytest.fail("redundant replay"))

    class _EmptyApi:
        async def fetch_my_trades(self, since=None, limit=500, params=None):
            return []

    reloaded.fetcher.api = _EmptyApi()
    noop_work = await reloaded.refresh_latest(overlap=20)
    assert noop_work.replay_reused is True
    assert noop_work.day_replacements == 0
    assert expansions == []
    assert reloaded.get_events() == expected_events
    assert reloaded.get_coverage_status(start_ms=base_ts - 1_000, end_ms=base_ts + 5_000) == expected_coverage
    assert [(ev.id, ev.psize, ev.pprice, ev.pnl, ev.fee_paid) for ev in reloaded.get_events()] == [
        ("hl-1", 2.0, 100.0, 0.0, -0.04),
        ("hl-2", 1.0, 100.0, 10.0, -0.02),
    ]


@pytest.mark.asyncio
async def test_passivbot_update_pnls_reuses_fill_signature_on_unchanged_proof_and_logs_new_fills(
    tmp_path, monkeypatch
):
    from unittest.mock import AsyncMock
    from config import prepare_config
    from config.hsl import generated_template
    from config.schema import get_expanded_config_prototype
    from passivbot import Passivbot

    now_ms = 1_700_000_100_000
    fetcher = Fetcher()
    manager = fem.FillEventsManager(
        exchange="hyperliquid", user="test", fetcher=fetcher, cache_path=tmp_path
    )
    await manager.refresh_for_lookback(now_ms - 3_600_000)
    manager.set_history_scope("window")
    fetcher.events = []
    await manager.refresh_latest(overlap=20)
    assert manager._empty_refresh_proof is not None

    config = generated_template(get_expanded_config_prototype(), "coin")
    for side in ("long", "short"):
        config["bot"][side]["risk"]["hsl"]["enabled"] = False
        config["bot"][side]["risk"]["unstuck"]["enabled"] = False
    config["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"]["enabled"] = False
    config = prepare_config(config, verbose=False, target="canonical", runtime=None)

    bot = Passivbot.__new__(Passivbot)
    bot.config = config
    bot.exchange = "hyperliquid"
    bot.c_mults = {"A/USDT:USDT": 1.0}
    bot.coin_overrides = {}
    bot.positions = {}
    bot.open_orders = {}
    bot.stop_signal_received = False
    bot._pnls_manager = manager
    bot.init_pnls = AsyncMock()
    bot.get_exchange_time = lambda: now_ms
    bot._live_risk_uses_authoritative_pnl = lambda: False
    bot._max_configured_entry_cooldown_minutes = lambda: 0.0
    logged_new: list[list[str]] = []
    bot._log_new_fill_events = lambda evs: logged_new.append([ev.id for ev in evs])
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0
    bot._authoritative_pending_confirmations = {}

    sig_calls = []
    original_sig = Passivbot._fill_events_signature

    def counted_sig(self, events):
        sig_calls.append(len(events))
        return original_sig(self, events)

    monkeypatch.setattr(Passivbot, "_fill_events_signature", counted_sig)

    # First no-op update_pnls computes & caches signature.
    assert await bot.update_pnls(source="hsl") is True
    assert sig_calls == [1]
    sig_first = bot._ensure_freshness_ledger().surfaces["fills"].signature

    # Second no-op update_pnls reuses cached signature without rescanning all events.
    assert await bot.update_pnls(source="hsl") is True
    assert sig_calls == [1]
    assert bot._ensure_freshness_ledger().surfaces["fills"].signature == sig_first
    assert logged_new == []

    # When a new fill arrives, update_pnls invalidates cache, logs the new fill, and updates signature.
    fetcher.events = [
        {
            **Fetcher().events[0],
            "id": "second-fill",
            "source_ids": ["second-fill"],
            "timestamp": 1_700_000_005_000,
        }
    ]
    assert await bot.update_pnls(source="hsl") is True
    assert sig_calls == [1, 2]
    assert logged_new == [["second-fill"]]
    assert bot._ensure_freshness_ledger().surfaces["fills"].signature != sig_first
