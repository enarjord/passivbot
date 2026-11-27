from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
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
    config = prepared_config if prepared_config is not None else build_config_fn(
        vector, overrides_fn, list(overrides_list or []), template,
    )
    cleaner = clean_config if clean_config_fn is None else clean_config_fn
    source = prepared_source
    if (type(source) is _PreparedRecordSource and source.owner is config
            and source.vector == tuple(vector) and source.exporter is not None and source.exporter == _record_source_identity()
            and source.catalog == getattr(cleaner, "_native_catalog_token", None)):
        authored = deepcopy(source.authored)
    else:
        authored = _record_source(config, cleaner)
    provenance = {CONTRACT_KEY: recorded_evaluation_contract(template)}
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
