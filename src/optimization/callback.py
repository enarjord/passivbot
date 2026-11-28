from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import logging
from typing import Sequence

import numpy as np

from config.result_records import build_result_record
from config.universe import anchored_universe_source_view
from config_utils import clean_config, strip_config_metadata
from optimization.evaluation_contract import CONTRACT_KEY, recorded_evaluation_contract


@dataclass(frozen=True)
class _PreparedRecordSource:
    """Ephemeral worker-owned source, never a metric or persistence authority."""
    owner: dict
    vector: tuple
    authored: dict
    catalog: str
    exporter: tuple


def _record_source(config, cleaner):
    """Keep canonical source projection and every export validation together."""
    return cleaner(strip_config_metadata(anchored_universe_source_view(config, candidate=True)))


def _record_source_identity():
    """Retain the exporter's code identity across the trusted process wire."""
    code = getattr(_record_source, "__code__", None)
    if code is None:
        return None
    return (_record_source.__module__, _record_source.__qualname__, code.co_code,
            code.co_consts, code.co_names)


def _prepare_record_source(config, vector, cleaner):
    """Prepare an optional source hint on an existing CPU worker."""
    catalog = getattr(cleaner, "_native_catalog_token", None)
    if catalog is None:
        return None
    authored = _record_source(config, cleaner)
    return _PreparedRecordSource(config, tuple(vector), authored, catalog, _record_source_identity())


@dataclass(frozen=True)
class _RecordEnvelope:
    """Run-local, canonical CPU export and only its original provenance facts."""
    vector: tuple
    exporter: tuple
    catalog: str
    contract: str
    overrides: tuple
    authored: dict
    coins_present: bool
    coins: object
    anchor: object


def _record_contract_fingerprint(contract):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


_ENVELOPE_REJECTIONS = 0


def _note_envelope_rejection() -> None:
    """Record a compact-envelope fallback so systematic mismatches stay observable."""
    global _ENVELOPE_REJECTIONS
    _ENVELOPE_REJECTIONS += 1
    if _ENVELOPE_REJECTIONS == 1:
        logging.debug(
            "Native optimizer rejected a compact record envelope; falling back to parent config rebuild."
        )


def _compact_record_plan(plan, cleaner, contract, overrides, *, verify_picklable=True):
    """Speculative optimization: any failure preserves the complete old wire."""
    from dataclasses import replace
    import pickle
    try:
        source = plan.record_source
        config = plan.record_config
        if not (type(source) is _PreparedRecordSource and source.owner is config
                and source.vector == tuple(plan.vector) and source.exporter is not None
                and source.exporter == _record_source_identity()
                and source.catalog == getattr(cleaner, "_native_catalog_token", None)
                and type(contract) is str and len(contract) == 64):
            return plan
        backtest = config.get("backtest", {})
        if type(backtest) is not dict:
            return plan
        envelope = _RecordEnvelope(tuple(plan.vector), source.exporter, source.catalog,
            contract, tuple(overrides), deepcopy(source.authored), "coins" in backtest,
            deepcopy(backtest.get("coins")), deepcopy(config.get("_optimizer_anchor")))
        compact = replace(plan, record_config=None, record_source=envelope)
        if verify_picklable:
            pickle.dumps(compact.record_source, protocol=pickle.HIGHEST_PROTOCOL)
        return compact
    except Exception:
        return plan


def _envelope_context_matches(source, vector, cleaner, build_config_fn, overrides_fn, overrides_list):
    if type(source) is not _RecordEnvelope:
        return False
    import math
    from optimize import individual_to_config
    from optimizer_overrides import optimizer_overrides
    return (type(source.authored) is dict
            and type(source.coins_present) is bool and type(source.vector) is tuple
            and all(type(x) in (int, float) and math.isfinite(x) for x in source.vector)
            and source.vector == tuple(vector) and source.exporter is not None
            and source.exporter == _record_source_identity()
            and type(source.catalog) is str
            and source.catalog == getattr(cleaner, "_native_catalog_token", None)
            and type(source.contract) is str and len(source.contract) == 64
            and type(source.overrides) is tuple and source.overrides == tuple(overrides_list or [])
            and build_config_fn is individual_to_config and overrides_fn is optimizer_overrides)


def build_pymoo_record_entry(
    *,
    vector,
    metrics,
    template: dict,
    build_config_fn,
    overrides_fn,
    overrides_list: Sequence[str] | None = None,
    prepared_config: dict | None = None,
    clean_config_fn=None,
    prepared_source=None,
) -> dict:
    """Build a result entry from a vector or its exact prepared config."""
    if isinstance(vector, np.ndarray):
        vector = vector.tolist()
    metrics = dict(metrics or {})
    suite_metrics = metrics.pop("suite_metrics", None)
    cleaner = clean_config if clean_config_fn is None else clean_config_fn
    source = prepared_source
    envelope_contract = None
    if _envelope_context_matches(source, vector, cleaner, build_config_fn, overrides_fn, overrides_list):
        try:
            candidate_contract = recorded_evaluation_contract(template)
            if source.contract == _record_contract_fingerprint(candidate_contract):
                envelope_contract = candidate_contract
        except Exception:
            pass  # The existing rebuild/export path retains its original error order.
    if envelope_contract is not None:
        authored = deepcopy(source.authored)
        config = {"backtest": {"coins": deepcopy(source.coins)} if source.coins_present else {}}
        if source.anchor is not None:
            config["_optimizer_anchor"] = deepcopy(source.anchor)
    else:
        if type(source) is _RecordEnvelope:
            _note_envelope_rejection()
        config = prepared_config if prepared_config is not None else build_config_fn(
            vector, overrides_fn, list(overrides_list or []), template,
        )
        if (type(source) is _PreparedRecordSource and source.owner is config
                and source.vector == tuple(vector) and source.exporter is not None and source.exporter == _record_source_identity()
                and source.catalog == getattr(cleaner, "_native_catalog_token", None)):
            authored = deepcopy(source.authored)
        else:
            authored = _record_source(config, cleaner)
    provenance = {CONTRACT_KEY: (envelope_contract if envelope_contract is not None
                                else recorded_evaluation_contract(template))}
    backtest = config.get("backtest", {})
    if suite_metrics is None and "coins" in backtest:
        provenance["backtest_coins"] = deepcopy(backtest["coins"])
    anchor_meta = config.get("_optimizer_anchor")
    if anchor_meta is not None:
        provenance["optimizer_anchor"] = deepcopy(anchor_meta)
    if callable(overrides_fn):
        authored = overrides_fn(list(overrides_list or []), authored, None)
    return build_result_record(
        authored, provenance=provenance, metrics=metrics or None, suite_metrics=suite_metrics,
    )
