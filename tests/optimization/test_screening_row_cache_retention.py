from concurrent.futures import Future
from copy import deepcopy
from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

from config import prepare_config
from config.schema import get_expanded_config_prototype
from optimization.gpu.executor import BacktestRequest, BacktestResult
from optimization.native_checkpoint import load_checkpoint
from optimization.native_planning import CandidatePlan
from optimization.native_results import CanonicalResultScorer, ResultSlot
from optimization.native_session import (
    DEFAULT_CACHE_SIZE,
    DEFAULT_MAX_SCREENING_BYTES,
    DEFAULT_MAX_SCREENING_ROWS,
    NativeEvaluationSession,
)
from optimize import Evaluator, SuiteEvaluator
from test_native_backend import FakeService, execute, guard_cpu, inputs, managed_arrays
from test_native_datasets import contexts


METRICS = ("cagr_fraction_strategy_equity", "drawdown_max_fraction_strategy_equity")


class ImmediateService:
    """Synchronous in-memory backtest service tracking every submitted row."""

    def __init__(self):
        self.submitted = []

    def submit(self, request):
        self.submitted.append(request)
        seed = float(request.parameters.get("seed", 0.0))
        dataset_offset = 0.001 if request.dataset_id.startswith("stress:") else 0.0
        future = Future()
        future.set_result(
            BacktestResult(
                request.request_id,
                request.dataset_id,
                {
                    "cagr_fraction_strategy_equity": 0.01 + seed * 1e-5 + dataset_offset,
                    "drawdown_max_fraction_strategy_equity": 0.05 + (seed % 7) * 0.001,
                },
                False,
                {
                    "metric_metadata": {
                        "definition_version": 2,
                        "dataset": request.dataset_id,
                        "seed": seed,
                    }
                },
            )
        )
        return future


def _make_suite_scorer(labels=("base", "stress"), exchanges=("binance", "bybit")):
    config = get_expanded_config_prototype()
    config["optimize"]["scoring"] = [{"metric": "cagr_fraction_strategy_equity", "goal": "max"}]
    config["optimize"]["limits"] = []
    base = Evaluator(
        {venue: None for venue in exchanges},
        {},
        {},
        prepare_config(config, verbose=False),
    )
    suite = SuiteEvaluator(
        base,
        [SimpleNamespace(label=label, exchanges=list(exchanges)) for label in labels],
        {"default": "mean"},
    )
    return CanonicalResultScorer(suite)


def _make_suite_plan(
    candidate_id,
    *,
    effective_key,
    vector_value,
    labels,
    full_labels,
    exchanges=("binance", "bybit"),
    parameters=None,
    namespace="",
):
    slots = tuple(
        ResultSlot(
            f"{candidate_id}:{label}:{venue}",
            f"{namespace}{label}:{venue}",
            label,
            venue,
            METRICS,
        )
        for label in labels
        for venue in exchanges
    )
    params = {"seed": float(vector_value)} if parameters is None else dict(parameters)
    requests = tuple(BacktestRequest(slot.request_id, slot.dataset_id, params) for slot in slots)
    stage = "full" if tuple(labels) == tuple(full_labels) else "screening"
    return CandidatePlan(
        str(candidate_id),
        (float(vector_value),),
        str(effective_key),
        stage,
        requests,
        slots,
    )


def _drain_session(session):
    completions = []
    while session.active_candidate_ids or session.pending_request_count:
        batch = session.poll(max_results=1024, max_completions=1024)
        assert batch or session.pending_request_count
        completions.extend(batch)
    return completions


@pytest.mark.parametrize(
    "cohort_size,screening_labels",
    [
        (1500, ("base",)),
        (3072, ("base", "mid")),
    ],
)
def test_wide_screening_cohort_retains_early_survivor_rows_without_gpu_resimulation(
    cohort_size,
    screening_labels,
):
    full_labels = ("base", "mid", "stress") if "mid" in screening_labels else ("base", "stress")
    exchanges = ("binance", "bybit")
    screening_rows_per_candidate = len(screening_labels) * len(exchanges)
    remaining_rows_per_candidate = (len(full_labels) - len(screening_labels)) * len(exchanges)

    service = ImmediateService()
    scorer = _make_suite_scorer(labels=full_labels, exchanges=exchanges)
    # Explicit small LRU cache_size=1024 proves retention works even when LRU evicts early rows.
    session = NativeEvaluationSession(service, scorer, max_candidates=128, cache_size=1024)

    session.begin_screening_retention()
    screening_completions = {}
    for index in range(cohort_size):
        plan = _make_suite_plan(
            f"screen:{index}",
            effective_key=f"cand:{index}",
            vector_value=index,
            labels=screening_labels,
            full_labels=full_labels,
            exchanges=exchanges,
        )
        session.admit(plan)
        if len(session.active_candidate_ids) >= session.max_candidates:
            for item in _drain_session(session):
                screening_completions[item.candidate_id] = item
    for item in _drain_session(session):
        screening_completions[item.candidate_id] = item

    assert len(screening_completions) == cohort_size
    assert len(service.submitted) == cohort_size * screening_rows_per_candidate
    assert len(session._row_cache) == 1024
    assert session.retained_screening_row_count == cohort_size * screening_rows_per_candidate

    # Promote survivors from the very beginning of the cohort (long evicted from _row_cache),
    # plus middle and tail candidates.
    survivor_indices = [0, 1, 2, 17, 64, cohort_size // 2, cohort_size - 1]
    survivor_keys = {f"cand:{index}" for index in survivor_indices}
    retained = session.retain_screening_rows(survivor_keys)
    assert retained == len(survivor_indices) * screening_rows_per_candidate
    assert session.retained_screening_row_count == len(survivor_indices) * screening_rows_per_candidate

    submitted_before_full = len(service.submitted)
    full_completions = {}
    for index in survivor_indices:
        plan = _make_suite_plan(
            f"full:{index}",
            effective_key=f"cand:{index}",
            vector_value=index,
            labels=full_labels,
            full_labels=full_labels,
            exchanges=exchanges,
        )
        session.admit(plan)
    for item in _drain_session(session):
        full_completions[item.candidate_id] = item.require_full()

    full_submissions = service.submitted[submitted_before_full:]
    assert len(full_submissions) == len(survivor_indices) * remaining_rows_per_candidate
    screening_prefixes = tuple(f"{label}:" for label in screening_labels)
    assert not any(req.dataset_id.startswith(screening_prefixes) for req in full_submissions)

    diagnostics = session.diagnostics_snapshot()
    assert diagnostics["reused_rows"] == len(survivor_indices) * screening_rows_per_candidate
    assert diagnostics["replay_rows"] == len(service.submitted)

    # Verify exact parity against a fresh uncached session.
    reference_service = ImmediateService()
    reference_session = NativeEvaluationSession(reference_service, scorer)
    for index in survivor_indices:
        reference_session.admit(
            _make_suite_plan(
                f"full:{index}",
                effective_key=f"cand:{index}",
                vector_value=index,
                labels=full_labels,
                full_labels=full_labels,
                exchanges=exchanges,
            )
        )
    reference_completions = {
        item.candidate_id: item.require_full() for item in _drain_session(reference_session)
    }
    assert full_completions == reference_completions

    session.release_screening_rows()
    assert session.retained_screening_row_count == 0


def test_screening_retention_releases_memory_across_multiple_generations():
    full_labels = ("base", "stress")
    exchanges = ("binance", "bybit")
    service = ImmediateService()
    scorer = _make_suite_scorer(labels=full_labels, exchanges=exchanges)
    session = NativeEvaluationSession(service, scorer, max_candidates=128, cache_size=1024)

    cohort_size = 1300
    survivor_count = 16
    for generation in range(3):
        session.begin_screening_retention()
        for index in range(cohort_size):
            key = f"gen{generation}:cand:{index}"
            session.admit(
                _make_suite_plan(
                    f"g{generation}:s:{index}",
                    effective_key=key,
                    vector_value=generation * 10000 + index,
                    labels=("base",),
                    full_labels=full_labels,
                    exchanges=exchanges,
                )
            )
            if len(session.active_candidate_ids) >= session.max_candidates:
                _drain_session(session)
        _drain_session(session)

        assert session.retained_screening_row_count == cohort_size * 2
        survivors = list(range(survivor_count))
        survivor_keys = {f"gen{generation}:cand:{index}" for index in survivors}
        assert session.retain_screening_rows(survivor_keys) == survivor_count * 2
        assert session.retained_screening_row_count == survivor_count * 2

        submitted_before = len(service.submitted)
        for index in survivors:
            session.admit(
                _make_suite_plan(
                    f"g{generation}:f:{index}",
                    effective_key=f"gen{generation}:cand:{index}",
                    vector_value=generation * 10000 + index,
                    labels=full_labels,
                    full_labels=full_labels,
                    exchanges=exchanges,
                )
            )
        completed = _drain_session(session)
        assert len(completed) == survivor_count
        new_submissions = service.submitted[submitted_before:]
        assert len(new_submissions) == survivor_count * 2
        assert all(req.dataset_id.startswith("stress:") for req in new_submissions)

        session.release_screening_rows()
        assert session.retained_screening_row_count == 0
        assert len(session._cache) <= session.cache_size
        assert len(session._row_cache) <= session.cache_size


def test_max_screening_rows_safety_cap_bounds_memory_and_falls_back_cleanly():
    full_labels = ("base", "stress")
    exchanges = ("binance", "bybit")
    service = ImmediateService()
    scorer = _make_suite_scorer(labels=full_labels, exchanges=exchanges)
    # Cap screening retention at 4 rows (2 candidates x 2 exchanges).
    session = NativeEvaluationSession(
        service, scorer, max_candidates=16, cache_size=2, max_screening_rows=4
    )
    assert session.max_screening_rows == 4

    session.begin_screening_retention()
    for index in range(5):
        session.admit(
            _make_suite_plan(
                f"s:{index}",
                effective_key=f"cand:{index}",
                vector_value=index,
                labels=("base",),
                full_labels=full_labels,
                exchanges=exchanges,
            )
        )
        _drain_session(session)

    # Strictly bounded to the safety cap (candidates 3 and 4 retained; 0..2 evicted).
    assert session.retained_screening_row_count == 4
    session.retain_screening_rows({"cand:0", "cand:3"})
    assert session.retained_screening_row_count == 2  # Only cand:3 remained in cap.

    submitted_before = len(service.submitted)
    for index in (0, 3):
        session.admit(
            _make_suite_plan(
                f"f:{index}",
                effective_key=f"cand:{index}",
                vector_value=index,
                labels=full_labels,
                full_labels=full_labels,
                exchanges=exchanges,
            )
        )
    completions = {item.candidate_id: item.require_full() for item in _drain_session(session)}
    new_submissions = service.submitted[submitted_before:]
    # cand:0 replays base + stress (4 rows); cand:3 reuses base and replays only stress (2 rows).
    assert len(new_submissions) == 6
    assert not any(req.request_id.startswith("f:3:base:") for req in new_submissions)
    assert len(completions) == 2
    session.release_screening_rows()
    assert session.retained_screening_row_count == 0


def test_wide_cohort_keeps_the_default_completion_and_row_cache_bounds():
    scorer = _make_suite_scorer(labels=("base",), exchanges=("binance",))
    service = ImmediateService()

    # Constructor defaults remain backward compatible.
    default_session = NativeEvaluationSession(service, scorer)
    assert default_session.max_candidates == 128
    assert default_session.cache_size == DEFAULT_CACHE_SIZE == 1024
    assert default_session.max_screening_rows == DEFAULT_MAX_SCREENING_ROWS
    assert default_session.max_screening_bytes == DEFAULT_MAX_SCREENING_BYTES == 64 * 1024 * 1024

    # Explicit cache_size stays pinned even when max_candidates grows.
    explicit_session = NativeEvaluationSession(service, scorer, max_candidates=256, cache_size=64)
    explicit_session.max_candidates = 4096
    assert explicit_session.cache_size == 64

    wide_session = NativeEvaluationSession(service, scorer, max_candidates=1600)
    assert wide_session.cache_size == DEFAULT_CACHE_SIZE

    for index in range(DEFAULT_CACHE_SIZE + 1):
        wide_session.admit(
            _make_suite_plan(
                f"c:{index}",
                effective_key=f"k:{index}",
                vector_value=index,
                labels=("base",),
                full_labels=("base",),
                exchanges=("binance",),
            )
        )
        _drain_session(wide_session)

    for window in (1600, 8192, 64):
        wide_session.max_candidates = window
        assert wide_session.cache_size == DEFAULT_CACHE_SIZE
        assert len(wide_session._cache) == DEFAULT_CACHE_SIZE
        assert len(wide_session._row_cache) == DEFAULT_CACHE_SIZE


@pytest.mark.parametrize(
    "param", ["max_candidates", "cache_size", "max_screening_rows", "max_screening_bytes"]
)
@pytest.mark.parametrize("bad_value", [0, -1, True, 1.5])
def test_session_rejects_invalid_capacity_bounds(param, bad_value):
    scorer = _make_suite_scorer(labels=("base",), exchanges=("binance",))
    with pytest.raises(ValueError, match=param):
        NativeEvaluationSession(ImmediateService(), scorer, **{param: bad_value})


def test_screening_retention_preserves_immutability_identity_and_stop_cleanup():
    full_labels = ("base", "stress")
    exchanges = ("binance", "bybit")
    service = ImmediateService()
    scorer = _make_suite_scorer(labels=full_labels, exchanges=exchanges)
    session = NativeEvaluationSession(service, scorer, max_candidates=16, cache_size=1)

    session.begin_screening_retention()
    session.admit(
        _make_suite_plan(
            "s:0",
            effective_key="cand:0",
            vector_value=0,
            labels=("base",),
            full_labels=full_labels,
            exchanges=exchanges,
        )
    )
    screening = _drain_session(session)[0]
    # Mutate returned screening payload; pinned rows must stay isolated.
    screening.payload["metrics"]["analysis_metadata"]["base"]["binance"]["metric_metadata"]["seed"] = -999
    assert session.retained_screening_row_count == 2

    # Identical identity reuses both pinned base rows with uncorrupted metadata.
    session.retain_screening_rows({"cand:0"})
    submitted_before = len(service.submitted)
    session.admit(
        _make_suite_plan(
            "f:0:exact",
            effective_key="cand:0",
            vector_value=0,
            labels=full_labels,
            full_labels=full_labels,
            exchanges=exchanges,
        )
    )
    exact = _drain_session(session)[0].require_full()
    assert len(service.submitted) - submitted_before == 2
    assert exact["metrics"]["analysis_metadata"]["base"]["binance"]["metric_metadata"]["seed"] == 0.0

    # Different parameters must NOT match the pinned screening row key.
    param_service = ImmediateService()
    param_session = NativeEvaluationSession(param_service, scorer, max_candidates=16, cache_size=1)
    param_session.begin_screening_retention()
    param_session.admit(
        _make_suite_plan(
            "s:0",
            effective_key="cand:0",
            vector_value=0,
            labels=("base",),
            full_labels=full_labels,
            exchanges=exchanges,
        )
    )
    _drain_session(param_session)
    param_session.retain_screening_rows({"cand:0"})
    submitted_before = len(param_service.submitted)
    param_session.admit(
        _make_suite_plan(
            "f:0:mutated",
            effective_key="cand:0",
            vector_value=0,
            labels=full_labels,
            full_labels=full_labels,
            exchanges=exchanges,
            parameters={"seed": 123.0},
        )
    )
    _drain_session(param_session)
    assert len(param_service.submitted) - submitted_before == 4  # All 4 rows replayed due to changed params.

    # stop_admission immediately drops retained screening rows.
    assert session.retained_screening_row_count == 2
    session.stop_admission()
    assert session.retained_screening_row_count == 0


def test_screening_duplicate_reuses_and_pins_rows_through_promotion():
    full_labels = ("base", "stress")
    exchanges = ("binance", "bybit")
    service = ImmediateService()
    scorer = _make_suite_scorer(labels=full_labels, exchanges=exchanges)
    session = NativeEvaluationSession(service, scorer, max_candidates=16, cache_size=4)

    # First generation screens cand:0 (enters _cache and _row_cache) without promoting it.
    session.begin_screening_retention()
    session.admit(
        _make_suite_plan(
            "g0:s:0",
            effective_key="cand:0",
            vector_value=0,
            labels=("base",),
            full_labels=full_labels,
            exchanges=exchanges,
        )
    )
    _drain_session(session)
    session.retain_screening_rows(set())
    assert session.retained_screening_row_count == 0

    # Second generation sees cand:0 via _cache hit, then screens many other candidates
    # that evict cand:0 from _row_cache (cache_size=4). Because admit() re-pins rows from
    # _row_cache into _screening_rows on screening cache hits, cand:0 still avoids re-sim.
    session.begin_screening_retention()
    session.admit(
        _make_suite_plan(
            "g1:s:0",
            effective_key="cand:0",
            vector_value=0,
            labels=("base",),
            full_labels=full_labels,
            exchanges=exchanges,
        )
    )
    _drain_session(session)
    for index in range(1, 10):
        session.admit(
            _make_suite_plan(
                f"g1:s:{index}",
                effective_key=f"cand:{index}",
                vector_value=index,
                labels=("base",),
                full_labels=full_labels,
                exchanges=exchanges,
            )
        )
        _drain_session(session)

    session.retain_screening_rows({"cand:0"})
    assert session.retained_screening_row_count == 2
    submitted_before = len(service.submitted)
    session.admit(
        _make_suite_plan(
            "g1:f:0",
            effective_key="cand:0",
            vector_value=0,
            labels=full_labels,
            full_labels=full_labels,
            exchanges=exchanges,
        )
    )
    _drain_session(session)
    new_submissions = service.submitted[submitted_before:]
    assert len(new_submissions) == 2
    assert all(req.dataset_id.startswith("stress:") for req in new_submissions)


def test_screening_score_cache_hit_replays_evicted_rows_only_on_promotion():
    full_labels = ("base", "stress")
    scorer = _make_suite_scorer(labels=full_labels)
    service = ImmediateService()
    session = NativeEvaluationSession(service, scorer)
    last_index = DEFAULT_CACHE_SIZE // 2

    def plan(candidate_id, index, labels=("base",)):
        return _make_suite_plan(
            candidate_id,
            effective_key=f"cand:{index}",
            vector_value=index,
            labels=labels,
            full_labels=full_labels,
        )

    session.begin_screening_retention()
    for index in range(last_index + 1):
        session.admit(plan(f"first:{index}", index))
        (completion,) = _drain_session(session)
        if index == 0:
            first_score = completion.payload
    assert len(service.submitted) == session.retained_screening_row_count == DEFAULT_CACHE_SIZE + 2

    assert session.retain_screening_rows({f"cand:{last_index}"}) == 2
    submitted_before = len(service.submitted)
    session.admit(plan("last:full", last_index, full_labels))
    _drain_session(session)
    assert [request.dataset_id for request in service.submitted[submitted_before:]] == [
        "stress:binance", "stress:bybit"
    ]
    session.release_screening_rows()

    session.begin_screening_retention()
    submitted_before = len(service.submitted)
    session.admit(plan("second:0", 0))
    (cached,) = _drain_session(session)
    assert cached.payload == first_score
    assert session.diagnostics_snapshot()["cache_attempts"] == 1
    assert len(service.submitted) == submitted_before
    assert session.retained_screening_row_count == 0

    assert session.retain_screening_rows({"cand:0"}) == 0
    full = plan("second:full", 0, full_labels)
    session.admit(full)
    (promoted,) = _drain_session(session)
    assert service.submitted[submitted_before:] == list(full.requests)

    reference = NativeEvaluationSession(ImmediateService(), scorer)
    reference.admit(full)
    (uncached,) = _drain_session(reference)
    assert promoted.require_full() == uncached.require_full()


def test_screening_byte_budget_evicts_old_rows_and_skips_oversized_rows():
    class WideMetadataService(ImmediateService):
        def submit(self, request):
            row = super().submit(request).result()
            size = request.parameters["metadata_size"]
            future = Future()
            future.set_result(replace(row, metadata={**row.metadata, "details": ["x" * size]}))
            return future

    labels = ("base", "stress")
    scorer = _make_suite_scorer(labels=labels, exchanges=("binance",))
    service = WideMetadataService()
    session = NativeEvaluationSession(service, scorer, cache_size=1, max_screening_bytes=12_000)
    session.begin_screening_retention()

    for index, size in enumerate((7_000, 7_000, 20_000)):
        session.admit(_make_suite_plan(
            f"screen:{index}",
            effective_key=f"cand:{index}",
            vector_value=index,
            labels=("base",),
            full_labels=labels,
            exchanges=("binance",),
            parameters={"seed": index, "metadata_size": size},
        ))
        _drain_session(session)
        assert session.retained_screening_row_count == 1
        assert 7_000 < session._screening_bytes <= session.max_screening_bytes

    assert session.retain_screening_rows({"cand:0", "cand:2"}) == 0
    assert session._screening_bytes == 0


def test_gpu_backend_wide_screening_cohort_avoids_resimulating_promoted_survivors(monkeypatch, tmp_path):
    """End-to-end backend test with >1,024 screened candidates and promotion."""
    import optimization.backends.gpu_backend as gpu_backend
    import optimization.gpu.native as native
    import optimize
    from optimization.native_planning import NativeCandidatePlanner

    guard_cpu(monkeypatch)

    # Keep preparation fast for 1,200 candidates while preserving real effective keys and slots.
    original_prepare = NativeCandidatePlanner.prepare
    prepared_template = {}

    def fast_prepare(planner, candidate_id, vector, *, scenarios=None):
        key = None if scenarios is None else tuple(scenarios)
        if key not in prepared_template:
            prepared_template[key] = original_prepare(planner, "template", template_vector, scenarios=scenarios)
        template = prepared_template[key]
        rounded = tuple(round(float(v), 6) for v in vector)
        eff_key = f"eff:{rounded}"
        long_qty = rounded[long_col]
        short_qty = rounded[short_col]
        slots = tuple(
            replace(slot, request_id=f"{candidate_id}:{idx}")
            for idx, slot in enumerate(template.slots)
        )
        requests = tuple(
            BacktestRequest(
                slot.request_id,
                slot.dataset_id,
                {
                    **dict(req.parameters),
                    "long_entry_initial_qty_fraction": long_qty,
                    "short_entry_initial_qty_fraction": short_qty,
                },
            )
            for slot, req in zip(slots, template.requests, strict=True)
        )
        return replace(
            template,
            candidate_id=candidate_id,
            vector=tuple(float(v) for v in vector),
            effective_key=eff_key,
            requests=requests,
            slots=slots,
        )

    monkeypatch.setattr(NativeCandidatePlanner, "prepare", fast_prepare)

    submitted_by_phase = {"seeds": [], "screening": [], "generation": []}
    phase_holder = {"phase": "seeds"}
    dataset_scenarios = {}

    class PhaseTrackingService(FakeService):
        def __init__(self, **kwargs):
            kwargs.setdefault("max_pending", 4096)
            super().__init__(**kwargs)

        def submit(self, request):
            submitted_by_phase[phase_holder["phase"]].append(request.dataset_id)
            return super().submit(request)

    monkeypatch.setattr(native, "NativeBacktestService", PhaseTrackingService)
    # Avoid 1,200 full config cleans for synthetic seed records; real recording is covered by test_native_screening.py.
    monkeypatch.setattr(gpu_backend, "build_pymoo_record_entry", lambda **kwargs: kwargs)

    # Force a deterministic wide screening cohort of 1,200 candidates where the very
    # earliest candidates (including index 0) are selected as promoted survivors.
    cohort_size = 1200
    original_evaluate = gpu_backend._Search.evaluate_population
    original_promote = gpu_backend._Search.promote_screening
    retained_counts = {}
    promoted_vectors = []

    def observed_evaluate(search):
        phase = search.state["phase"]
        phase_holder["phase"] = phase
        for binding in search.registry.bindings:
            dataset_scenarios[binding.dataset_id] = binding.scenario
        try:
            return original_evaluate(search)
        finally:
            retained_counts[f"after_{phase}"] = search.session.retained_screening_row_count

    def observed_promote(search):
        retained_counts["before_promote"] = search.session.retained_screening_row_count
        original_promote(search)
        retained_counts["after_promote"] = search.session.retained_screening_row_count
        promoted_vectors.extend(
            tuple(float(v) for v in ind.X) for ind in search.state["population"]
        )

    monkeypatch.setattr(gpu_backend._Search, "evaluate_population", observed_evaluate)
    monkeypatch.setattr(gpu_backend._Search, "promote_screening", observed_promote)
    # Disable worker pool spawning in this synthetic fast-prepare test.
    monkeypatch.setattr(gpu_backend, "_open_preparation_workers", lambda *a, **kw: None)

    with managed_arrays() as manager:
        base = inputs(manager, n_obj=2)
        # 2 screening scenarios ("base", "mid") x 1,200 candidates = 2,400 screening rows,
        # which exceeds the 1,024-entry row LRU. Early survivors use retained screening rows.
        base.config["backtest"]["scenarios"] = [{"label": "base"}, {"label": "mid"}, {"label": "stress"}]
        base.config["optimize"]["limits"] = []
        base.build_limit_checks()
        # Allocate 1 full seed cohort (1,196 generated + 4 authored) + 1 wide screening cohort (1,200).
        base.config["optimize"].update(population_size=4, iters=2 * cohort_size - 4)
        base.config["optimize"]["gpu"].update(
            tuning_mode="max",
            batch_size=cohort_size,
            search_cohort_size=cohort_size,
            checkpoint_interval_seconds=60.0,
            screening={"scenarios": ["base", "mid"], "survival_fraction": 0.01, "min_survivors": 12},
        )
        base_contexts = contexts(base, base.timestamps["binance"], lazy=True)
        mid_context = SimpleNamespace(**{**base_contexts[0].__dict__, "label": "mid", "config": deepcopy(base_contexts[0].config)})
        suite_contexts = [base_contexts[0], mid_context, base_contexts[1]]
        suite = optimize.SuiteEvaluator(base, suite_contexts, {"default": "mean"})

        template_vector = optimize.config_to_individual(
            base.config, base.bounds, optimization_shape=base.optimization_shape
        )
        key_names = [key for key, _path in base.key_paths]
        long_col = key_names.index("bot.long.strategy.trailing_martingale.entry.initial_qty_fraction")
        short_col = key_names.index("bot.short.strategy.trailing_martingale.entry.initial_qty_fraction")

        # Ensure the screening cohort has 1,200 distinct candidates (disjoint from seeds)
        # so index 0 and other early candidates are selected as promoted survivors.
        from pymoo.algorithms.moo.nsga2 import NSGA2

        original_ask = NSGA2.ask
        ask_calls = [0]

        def deterministic_ask(algo):
            ask_calls[0] += 1
            pop = original_ask(algo)
            if ask_calls[0] == 2:
                from pymoo.core.population import Population

                rows = np.tile(np.asarray(template_vector, dtype=np.float64), (cohort_size, 1))
                rows[:, long_col] = np.linspace(0.05, 0.01, cohort_size)
                rows[:, short_col] = np.linspace(0.049999, 0.010001, cohort_size)
                return Population.new("X", rows)
            return pop

        monkeypatch.setattr(NSGA2, "ask", deterministic_ask)

        starts = []
        for idx in range(4):
            row = list(template_vector)
            row[long_col] = 0.015 + idx * 0.001
            row[short_col] = 0.015 + idx * 0.001
            starts.append(row)
        records = []
        checkpoint = tmp_path / "wide_screening.pkl"
        execute(base, SimpleNamespace(record=records.append), checkpoint, evaluator=suite, starts=starts)

        # Screening submitted 2,400 rows for `base` and `mid`.
        screening_scenarios = [dataset_scenarios[ds] for ds in submitted_by_phase["screening"]]
        assert len(screening_scenarios) == cohort_size * 2
        assert set(screening_scenarios) == {"base", "mid"}

        # Confirm the very first screening candidate (index 0, long evicted from _row_cache) was promoted.
        first_candidate = list(template_vector)
        first_candidate[long_col] = 0.05
        first_candidate[short_col] = 0.049999
        assert tuple(float(v) for v in first_candidate) in promoted_vectors

        # Promotion pruned pinned rows from 2,400 down to the 12 promoted survivors x 2 scenarios = 24.
        assert retained_counts["before_promote"] == cohort_size * 2
        assert retained_counts["after_promote"] == 24
        # Full-stage evaluation released all pinned rows upon completion.
        assert retained_counts["after_generation"] == 0

        # Promoted survivors submitted ZERO `base` or `mid` rows during full-stage generation!
        generation_scenarios = [dataset_scenarios[ds] for ds in submitted_by_phase["generation"]]
        assert len(generation_scenarios) == 12
        assert set(generation_scenarios) == {"stress"}

        # Checkpoint stays clean without ephemeral screening maps.
        state = load_checkpoint(checkpoint, base.config)
        assert state["phase"] == "idle"
        assert state["screened"] == cohort_size
        assert state["completed"] == len(records) == cohort_size + 12
        assert "_screening_effective_keys" not in state
