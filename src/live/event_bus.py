from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
import hashlib
import itertools
import json
import logging
import math
import queue
import re
import sys
import threading
import time
from types import MappingProxyType
import uuid
import weakref
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from live.balance_composition import balance_delta_is_material, format_balance_composition_sample
from live.console_admission import ConsoleAdmission
from live.diagnostic_safety import bounded_exception_type

SCHEMA_VERSION = 1
REDACTED = "[redacted]"
LIVE_EVENT_MONITOR_PAYLOAD_KEY = "_live_event"
LIVE_EVENT_BUDGET_METADATA_KEY = "_live_event_budget"
LIVE_EVENT_BUDGET_VERSION = 1
LIVE_EVENT_MAX_DATA_DEPTH = 6
LIVE_EVENT_MAX_LIST_ITEMS = 64
LIVE_EVENT_MAX_MAPPING_KEYS = 128
LIVE_EVENT_MAX_MAPPING_INSPECTIONS = 256
LIVE_EVENT_MAX_STRING_CHARS = 512
LIVE_EVENT_MAX_KEY_CHARS = 128
LIVE_EVENT_MAX_DATA_BYTES = 32 * 1024
LIVE_EVENT_MAX_NODES = 4_096
LIVE_EVENT_BUDGET_COUNTER_MAX = 1_000_000
LIVE_EVENT_ID_KEYS = (
    "bot_id",
    "cycle_id",
    "snapshot_id",
    "plan_id",
    "action_id",
    "order_wave_id",
    "remote_call_id",
    "remote_call_group_id",
)
LIVE_EVENT_DEBUG_PROFILE_ENV = "PASSIVBOT_LIVE_EVENT_DEBUG_PROFILES"
LIVE_EVENT_CONSOLE_ENV = "PASSIVBOT_LIVE_EVENT_CONSOLE"
LIVE_EVENT_DEBUG_PROFILES = (
    "cache",
    "candles",
    "ema",
    "execution",
    "fills",
    "forager",
    "hsl",
    "remote_calls",
    "rust",
    "startup",
    "state",
)
_LIVE_EVENT_DEBUG_PROFILE_SET = frozenset(LIVE_EVENT_DEBUG_PROFILES)
_LIVE_EVENT_DEBUG_PROFILE_ALIASES = {
    "warmup": "cache",
    "candle": "candles",
    "caches": "cache",
    "emas": "ema",
    "ema-readiness": "ema",
    "ema_readiness": "ema",
    "remote": "remote_calls",
    "remote_call": "remote_calls",
    "remote-call": "remote_calls",
    "remote-calls": "remote_calls",
}
_MONITOR_PUBLISHER_PHASE_TIMING_KEYS = (
    "lock_wait_ns",
    "rotation_ns",
    "persist_ns",
    "maintenance_ns",
    "manifest_checkpoint_count",
    "manifest_checkpoint_ns_total",
    "manifest_checkpoint_ns_max",
    "retention_run_count",
    "retention_ns_total",
    "retention_ns_max",
    "retention_thread_cpu_ns_total",
    "retention_thread_cpu_ns_max",
    "retention_non_cpu_ns_total",
    "retention_non_cpu_ns_max",
    "retention_inventory_ns_total",
    "retention_inventory_ns_max",
    "retention_age_filter_ns_total",
    "retention_age_filter_ns_max",
    "retention_cap_prune_ns_total",
    "retention_cap_prune_ns_max",
    "retention_age_unlink_ns_total",
    "retention_age_unlink_ns_max",
    "retention_cap_unlink_ns_total",
    "retention_cap_unlink_ns_max",
    "retention_inventory_entries_visited",
    "retention_inventory_candidates",
    "retention_age_deleted",
    "retention_cap_deleted",
)
_MONITOR_PHASE_TIMING_KEYS = ("prepare_ns", *_MONITOR_PUBLISHER_PHASE_TIMING_KEYS)
_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_CONTROL_CHARACTER_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _empty_monitor_phase_timing() -> dict[str, int]:
    return {key: 0 for key in _MONITOR_PHASE_TIMING_KEYS}


_STARTUP_PHASE_READINESS_CONTRACTS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "account": ("account_critical", "protective_blocker"),
        "hsl": ("held_position_protective", "protective_blocker"),
        "startup": ("execution_loop", "protective_blocker"),
        "market": ("first_market_state", "cycle_delay"),
        "full-warmup": ("background_candles_complete", "entry_blocker"),
    }
)
STARTUP_TIMING_PHASES = frozenset(
    {
        "account",
        "active-candle",
        "full-warmup",
        "hsl",
        "market",
        "startup",
    }
)


def startup_phase_readiness_contract(phase: object) -> dict[str, str] | None:
    """Return bounded readiness metadata for a known startup phase."""
    if not isinstance(phase, str):
        return None
    values = _STARTUP_PHASE_READINESS_CONTRACTS.get(phase)
    if values is None:
        return None
    return {
        "readiness_scope": values[0],
        "trading_impact": values[1],
    }


def startup_timing_phase(data: object) -> str | None:
    """Return canonical startup phase, with stage accepted only as legacy fallback."""
    if not isinstance(data, Mapping):
        return None
    phase = str(data.get("phase") or "").strip()
    stage = str(data.get("stage") or "").strip()
    if phase and stage and phase != stage:
        return None
    value = phase or stage
    if not value:
        return None
    return value if value in STARTUP_TIMING_PHASES else "other"


class EventTypes:
    RUNTIME_STARTED = "runtime.started"
    BOT_STARTED = "bot.started"
    BOT_READY = "bot.ready"
    BOT_STARTUP_TIMING = "bot.startup_timing"
    BOT_STOPPING = "bot.stopping"
    BOT_SHUTDOWN_STAGE = "bot.shutdown.stage"
    BOT_STOPPED = "bot.stopped"
    HEALTH_SUMMARY = "health.summary"
    RESOURCE_MEMORY_SNAPSHOT = "resource.memory_snapshot"
    MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED = "market.snapshot_diagnostic_skipped"
    MARKET_QUOTE_DIAGNOSTIC = "market.quote_diagnostic"
    CYCLE_STARTED = "cycle.started"
    CYCLE_COMPLETED = "cycle.completed"
    CYCLE_DEGRADED = "cycle.degraded"
    RISK_INPUT_STATUS = "risk.input.status"
    DATA_PACKET_UPDATED = "data_packet.updated"
    SNAPSHOT_BUILT = "snapshot.built"
    OPEN_ORDERS_SNAPSHOT_DELTA = "open_orders.snapshot_delta"
    PLANNING_UNAVAILABLE = "planning.unavailable"
    PLANNING_DEFER_SUMMARY = "planning.defer_summary"
    FORAGER_SELECTION = "forager.selection"
    FORAGER_FEATURE_UNAVAILABLE = "forager.feature_unavailable"
    FORAGER_ELIGIBILITY_CHANGED = "forager.eligibility_changed"
    CONFIG_MARKET_COMPATIBILITY = "config.market_compatibility"
    EMA_BUNDLE_STARTED = "ema.bundle.started"
    EMA_BUNDLE_COMPLETED = "ema.bundle.completed"
    EMA_FALLBACK_USED = "ema.fallback_used"
    EMA_UNAVAILABLE = "ema.unavailable"
    EMA_RMS_READ_FAILED = "ema.rms_read_failed"
    EMA_RMS_PROVISIONAL_GAPS_USED = "ema.rms_provisional_gaps_used"
    EMA_RMS_DEGRADED_INPUTS = "ema.rms_degraded_inputs"
    CANDLE_COVERAGE_CHECKED = "candle.coverage_checked"
    CANDLE_OHLC_ENVELOPE_REPAIRED = "candle.ohlc_envelope_repaired"
    CANDLE_TAIL_PROJECTED = "candle.tail_projected"
    CANDLE_WEBSOCKET_STATUS = "candle.websocket_status"
    CACHE_LOAD_COMPLETED = "cache.load.completed"
    CACHE_FLUSH_COMPLETED = "cache.flush.completed"
    CACHE_WARMUP_DECISION = "cache.warmup_decision"
    EXCHANGE_CONFIG_REFRESH = "exchange.config_refresh"
    EXCHANGE_TIME_SYNC = "exchange.time_sync"
    WEBSOCKET_RECONNECT = "websocket.reconnect"
    REMOTE_CALL_STARTED = "remote_call.started"
    REMOTE_CALL_SUCCEEDED = "remote_call.succeeded"
    REMOTE_CALL_FAILED = "remote_call.failed"
    REMOTE_CALL_THROTTLED = "remote_call.throttled"
    STATE_REFRESH_PROGRESS = "state.refresh_progress"
    STATE_REFRESH_TIMING = "state.refresh_timing"
    RUST_ORCHESTRATOR_CALLED = "rust_orchestrator.called"
    RUST_ORCHESTRATOR_RETURNED = "rust_orchestrator.returned"
    ACTION_PLANNED = "action.planned"
    ORDER_WAVE_STARTED = "order_wave.started"
    ORDER_WAVE_COMPLETED = "order_wave.completed"
    EXECUTION_CREATE_SENT = "execution.create_sent"
    EXECUTION_CREATE_HEALTH = "execution.create_health"
    EXECUTION_CREATE_CONNECTOR_CALL_STARTED = "execution.create_connector_call_started"
    EXECUTION_CREATE_SUCCEEDED = "execution.create_succeeded"
    EXECUTION_CREATE_FAILED = "execution.create_failed"
    EXECUTION_CREATE_REJECTED = "execution.create_rejected"
    EXECUTION_CREATE_DEFERRED = "execution.create_deferred"
    EXECUTION_CREATE_SKIPPED = "execution.create_skipped"
    EXECUTION_MIN_COST_ATTRIBUTION = "execution.min_cost_attribution"
    ORDER_CLOSE_REPLACEMENT_TIMING = "order.close_replacement_timing"
    ENTRY_INITIAL_ELIGIBILITY = "entry.initial_eligibility"
    ORDER_CHURN_EVIDENCE = "order.churn_evidence"
    ORDER_CHURN_ADMISSION = "order.churn_admission"
    ORDER_CHURN_ACTIONS_ACCOUNTED = "order.churn_actions_accounted"
    EXECUTION_CANCEL_FIRST_BARRIER = "execution.cancel_first_barrier"
    EXECUTION_CANCEL_DEFERRED = "execution.cancel_deferred"
    ENTRY_MIN_EFFECTIVE_COST_BLOCKED = "entry.min_effective_cost_blocked"
    EXECUTION_CANCEL_SENT = "execution.cancel_sent"
    EXECUTION_CANCEL_CONNECTOR_CALL_STARTED = "execution.cancel_connector_call_started"
    EXECUTION_CANCEL_SUCCEEDED = "execution.cancel_succeeded"
    EXECUTION_CANCEL_FAILED = "execution.cancel_failed"
    EXECUTION_CANCEL_AMBIGUOUS_TERMINAL = "execution.cancel_ambiguous_terminal"
    EXECUTION_AMBIGUOUS = "execution.ambiguous"
    EXECUTION_CONFIRMATION_REQUESTED = "execution.confirmation_requested"
    EXECUTION_CONFIRMATION_SATISFIED = "execution.confirmation_satisfied"
    EXECUTION_CONFIRMATION_TIMEOUT = "execution.confirmation_timeout"
    FILLS_REFRESH_SUMMARY = "fills.refresh_summary"
    FILL_INGESTED = "fill.ingested"
    FILLS_INGESTED_SUMMARY = "fills.ingested_summary"
    FILL_POSITION_OPEN_BOUNDARY_RECOVERY_USED = (
        "fill.position_open_boundary_recovery_used"
    )
    FILL_POSITION_PRICE_TOLERANCE_USED = "fill.position_price_tolerance_used"
    POSITION_CHANGED = "position.changed"
    BALANCE_CHANGED = "balance.changed"
    RISK_MODE_CHANGED = "risk.mode_changed"
    REALIZED_CLOSE_RECOVERY = "risk.realized_close_recovery"
    HELD_POSITION_UNCOVERED_CLOSE_STALLED = (
        "health.held_position_uncovered_close_stalled"
    )
    BITUNIX_CREATE_RECOVERY_EXPIRED = "execution.bitunix_create_recovery_expired"
    REALIZED_CLOSE_RESERVATION_EXPIRED = "risk.realized_close_reservation_expired"
    ORDINARY_PLANNING_STARVED = "planning.ordinary_planning_starved"
    HSL_TRANSITION = "hsl.transition"
    HSL_STATUS = "hsl.status"
    HSL_RAW_RED_PENDING = "hsl.raw_red_pending"
    HSL_RED_TRIGGERED = "hsl.red_triggered"
    HSL_RED_FINALIZED_WITHOUT_ORDER = "hsl.red_finalized_without_order"
    HSL_COOLDOWN_STARTED = "hsl.cooldown_started"
    HSL_COOLDOWN_ENDED = "hsl.cooldown_ended"
    CLOSE_AVAILABILITY = "strategy.close_availability"
    HELD_ENTRY_AVAILABILITY = "strategy.held_entry_availability"
    RESTING_CLOSE_PRESERVED = "order.resting_close_preserved"
    MALFORMED_OPEN_ORDERS = "order.malformed_open_orders"
    TRAILING_STATUS = "trailing.status"
    UNSTUCK_STATUS = "unstuck.status"
    UNSTUCK_SELECTION = "unstuck.selection"
    RISK_ENTRY_COOLDOWN_DELTA_ANCHORED = "risk.entry_cooldown_delta_anchored"
    REALIZED_LOSS_GATE_BLOCKED = "risk.realized_loss_gate_blocked"
    SINK_DEGRADED = "sink.degraded"


class EventTags:
    ACCOUNT = "account"
    ACTION = "action"
    AUTHORITATIVE = "authoritative"
    AVAILABILITY = "availability"
    BALANCE = "balance"
    BUNDLE = "bundle"
    CACHE = "cache"
    CANDLE = "candle"
    CONFIRMATION = "confirmation"
    COVERAGE = "coverage"
    CYCLE = "cycle"
    DEFER = "defer"
    DEGRADED = "degraded"
    EMA = "ema"
    ENTRY = "entry"
    EXECUTION = "execution"
    EXCHANGE = "exchange"
    FALLBACK = "fallback"
    FILL = "fill"
    FILLS = "fills"
    FLUSH = "flush"
    FORAGER = "forager"
    GATE = "gate"
    HEALTH = "health"
    LOAD = "load"
    LOGGING = "logging"
    MARKET = "market"
    MEMORY = "memory"
    MODE = "mode"
    ORDER = "order"
    PLANNING = "planning"
    POSITION = "position"
    REFRESH = "refresh"
    REMOTE_CALL = "remote_call"
    RESOURCE = "resource"
    RISK = "risk"
    RUST = "rust"
    SELECTION = "selection"
    SINK = "sink"
    SNAPSHOT = "snapshot"
    STATE = "state"
    SUMMARY = "summary"
    TAIL = "tail"
    TIMEOUT = "timeout"
    TIME_SYNC = "time_sync"
    TRAILING = "trailing"
    UNAVAILABLE = "unavailable"
    UNSTUCK = "unstuck"
    WARMUP = "warmup"
    WAVE = "wave"
    WEBSOCKET = "websocket"


class ReasonCodes:
    STARTUP_ERROR = "startup_error"
    RUNTIME_ERROR = "runtime_error"
    CURRENT_BALANCE_UNAVAILABLE = "current_balance_unavailable"
    HSL_SIGNAL_UNAVAILABLE = "hsl_signal_unavailable"
    AUTHORITATIVE_CONFIRMATION = "authoritative_confirmation"
    AUTHORITATIVE_CONFIRMATION_TIMEOUT = "authoritative_confirmation_timeout"
    BALANCE_CHANGED = "balance_changed"
    CANDLE_DISK_FLUSH_COMPLETED = "candle_disk_flush_completed"
    CANDLE_INDEX_WRITE_CONTENDED = "candle_index_write_contended"
    CANDLE_DISK_LOAD_COMPLETED = "candle_disk_load_completed"
    OHLC_ENVELOPE_REPAIRED = "ohlc_envelope_repaired"
    CONNECTOR_CALL_STARTED = "connector_call_started"
    EMA_FALLBACK_USED = "ema_fallback_used"
    EXCHANGE_ACKNOWLEDGED = "exchange_acknowledged"
    EXCHANGE_CONFIG_REFRESH = "exchange_config_refresh"
    EXCHANGE_CONFIG_REFRESH_FAILED = "exchange_config_refresh_failed"
    EXCHANGE_EXCEPTION = "exchange_exception"
    EXCHANGE_TIME_SYNC = "exchange_time_sync"
    EXCHANGE_TIME_SYNC_UNAVAILABLE = "exchange_time_sync_unavailable"
    WEBSOCKET_RECONNECT = "websocket_reconnect"
    EXECUTION_LOOP_ERROR_BURST = "execution_loop_error_burst"
    FRESH_ENTRY_ELIGIBILITY = "fresh_entry_eligibility"
    FILL_CACHE_DOCTOR_REPORT = "fill_cache_doctor_report"
    FILL_CACHE_QUARANTINED = "fill_cache_quarantined"
    FILL_CACHE_READY = "fill_cache_ready"
    FILL_CACHE_REBUILD_STARTED = "fill_cache_rebuild_started"
    ORDER_CHURN_HISTORY = "order_churn_history"
    ORDER_CHURN_ADMISSION = "order_churn_admission"
    ORDER_CHURN_ACTION_ATTEMPT = "order_churn_action_attempt"
    ORDER_CHURN_ALLOWANCE_EXHAUSTED = "order_churn_allowance_exhausted"
    ORDER_CHURN_MARKET_DATA_UNAVAILABLE = "order_churn_market_data_unavailable"
    ACCOUNT_CANCEL_FIRST_BARRIER = "account_cancel_first_barrier"
    UNRESOLVED_CREATE_ATTEMPT = "unresolved_create_attempt"
    ORDINARY_CREATE_WAVE_STOPPED = "ordinary_create_wave_stopped"
    EXCHANGE_MARGIN_RETRY = "exchange_margin_retry"
    CANCEL_BATCH_CAPACITY = "cancel_batch_capacity"
    BATCH_CAPACITY = "batch_capacity"
    LENGTH_MISMATCH = "length_mismatch"
    LIMIT_ORDER_CREATE_MARKET_DISTANCE = "limit_order_create_market_distance"
    LOW_BALANCE = "low_balance"
    MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED = "market_snapshot_diagnostic_skipped"
    HIP3_QUOTE_INVALID_CONTEXT = "hip3_quote_invalid_context"
    HIP3_QUOTE_MALFORMED_IMPACT_PXS = "hip3_quote_malformed_impact_pxs"
    HIP3_QUOTE_INVALID_IMPACT_PXS = "hip3_quote_invalid_impact_pxs"
    HIP3_QUOTE_CROSSED_IMPACT_PXS = "hip3_quote_crossed_impact_pxs"
    HIP3_QUOTE_INVALID_REFERENCE_PRICE = "hip3_quote_invalid_reference_price"
    HIP3_QUOTE_MISSING_USABLE_PRICE = "hip3_quote_missing_usable_price"
    HIP3_QUOTE_INVALID_REFERENCE_SKIPPED = "hip3_quote_invalid_reference_skipped"
    EXCHANGE_MIN_COST_ADJUSTED = "exchange_min_cost_adjusted"
    MIN_COST_MALFORMED_ASSET_TAG = "min_cost_malformed_asset_tag"
    MIN_COST_CONFLICTING_ASSET_TAGS = "min_cost_conflicting_asset_tags"
    MIN_COST_ASSET_ID_MISMATCH = "min_cost_asset_id_mismatch"
    MIN_COST_UNKNOWN_ASSET_ID = "min_cost_unknown_asset_id"
    MIN_COST_AMBIGUOUS_UNTAGGED_MULTI_STATUS = "min_cost_ambiguous_untagged_multi_status"
    MIN_COST_UNATTRIBUTED_UNTAGGED = "min_cost_unattributed_untagged"
    MIN_EFFECTIVE_COST_BLOCKED = "min_effective_cost_blocked"
    MEMORY_SNAPSHOT = "memory_snapshot"
    NEW_FILL = "new_fill"
    NEW_FILL_BATCH = "new_fill_batch"
    OPEN_ORDERS_SNAPSHOT_DELTA = "open_orders_snapshot_delta"
    OPEN_TAIL_PROJECTION = "open_tail_projection"
    OPTIONAL_EMA_DROPPED = "optional_ema_dropped"
    PENDING_EXCHANGE_CONFIG = "pending_exchange_config"
    PERIODIC_HEALTH_SUMMARY = "periodic_health_summary"
    PRE_CREATE_MARKET_SNAPSHOT_UNAVAILABLE = "pre_create_market_snapshot_unavailable"
    PRE_CREATE_PLANNING_SNAPSHOT_INVALID = "pre_create_planning_snapshot_invalid"
    MONITOR_COMPRESSION_QUEUE_FULL = "monitor_compression_queue_full"
    QUEUE_FULL = "queue_full"
    RANKING_FEATURES_UNAVAILABLE = "ranking_features_unavailable"
    STARTUP_REFRESH_PENDING = "startup_refresh_pending"
    PERSISTENT_FEATURE_EXCLUSION = "persistent_feature_exclusion"
    NO_ENTRIES_WITH_FREE_SLOTS = "no_entries_with_free_slots"
    NO_RESTING_CLOSE = "no_resting_close"
    FORAGER_ELIGIBILITY_MEMBERSHIP_CHANGED = "forager_eligibility_membership_changed"
    CONFIG_MARKET_UNSUPPORTED = "config_market_unsupported"
    CONFIG_ISOLATED_ONLY_MARKET_BLOCKED = "config_isolated_only_market_blocked"
    CONFIG_STOCK_PERP_WRONG_EXCHANGE = "config_stock_perp_wrong_exchange"
    CONFIG_STOCK_PERP_UNAVAILABLE_MARKET = "config_stock_perp_unavailable_market"
    CONFIG_HIP3_ACCOUNT_MODE_UNSUPPORTED = "config_hip3_account_mode_unsupported"
    RECENT_EXECUTION = "recent_execution"
    REMOTE_FETCH = "remote_fetch"
    RISK_ENTRY_COOLDOWN_POSITION_DELTA = "entry_cooldown_position_delta"
    STRATEGY_INPUT_UNAVAILABLE = "strategy_input_unavailable"
    REQUIRED_CANDLE_DISK_COVERAGE = "required_candle_disk_coverage"
    REQUIRED_EMA_UNAVAILABLE = "required_ema_unavailable"
    HSL_BALANCE_OVERRIDE_ACCOUNT_LEVEL_REPLAY_UNSAFE = (
        "hsl_balance_override_account_level_replay_unsafe"
    )
    HSL_HISTORY_EMPTY = "hsl_history_empty"
    HSL_HISTORY_INPUTS_LOADED = "hsl_history_inputs_loaded"
    HSL_HELD_PROTECTIVE_READY = "hsl_held_protective_ready"
    HSL_PRICE_HISTORY_FETCH_COMPLETED = "hsl_price_history_fetch_completed"
    HSL_PRICE_HISTORY_FETCH_STARTED = "hsl_price_history_fetch_started"
    HSL_PRICE_HISTORY_SYMBOL_FETCH_COMPLETED = (
        "hsl_price_history_symbol_fetch_completed"
    )
    HSL_PRICE_HISTORY_SYMBOL_FETCH_STARTED = "hsl_price_history_symbol_fetch_started"
    HSL_RAW_RED_PENDING_EMA_CONFIRMATION = "hsl_raw_red_pending_ema_confirmation"
    HSL_RED_FINALIZED_WITHOUT_EXCHANGE_ORDER = (
        "hsl_red_finalized_without_exchange_order"
    )
    HSL_TIMELINE_REPLAY_COMPLETED = "hsl_timeline_replay_completed"
    HSL_TIMELINE_REPLAY_STARTED = "hsl_timeline_replay_started"
    RUST_OUTPUT_ACTIONS = "rust_output_actions"
    SINK_PIPELINE_CLOSING = "pipeline_closing"
    STARTUP_PHASE_READY = "startup_phase_ready"
    STAGED_REFRESH_PROGRESS = "staged_refresh_progress"
    STAGED_REFRESH_TIMING = "staged_refresh_timing"
    WRITE_CONFIRMATION_PENDING = "write_confirmation_pending"
    STATE_CHANGE_DETECTED = "state_change_detected"
    SUBMITTED_TO_EXCHANGE = "submitted_to_exchange"
    CREATE_FAILURE_STREAK = "create_failure_streak"
    ORDER_WRITE_SIGNER_REJECTED = "order_write_signer_rejected"
    TRANSPORT_WRITE_RETRY_DEFERRED = "transport_write_retry_deferred"
    TRANSPORT_WRITE_CLASSIFIER_FAILED = "transport_write_classifier_failed"
    TRANSIENT_EXCHANGE_ERROR_RETRY_EXHAUSTED = (
        "transient_exchange_error_retry_exhausted"
    )
    REALIZED_LOSS_GATE_BLOCKED = "realized_loss_gate_blocked"
    REALIZED_CLOSE_ADMISSION_DEFERRED = "realized_close_admission_deferred"
    REALIZED_CLOSE_ORDER_EVIDENCE_UNAVAILABLE = "realized_close_order_evidence_unavailable"
    REALIZED_CLOSE_LOOKUP_UNAVAILABLE = "realized_close_lookup_unavailable"
    REALIZED_CLOSE_LOOKUP_UNSUPPORTED = "realized_close_lookup_unsupported"
    REALIZED_CLOSE_DUPLICATE_EXCHANGE_ORDER_ID = "realized_close_duplicate_exchange_order_id"
    REALIZED_CLOSE_CONFLICTING_FILL_IDENTITY = "realized_close_conflicting_fill_identity"
    REALIZED_CLOSE_AMBIGUOUS_FILL_IDENTITY = "realized_close_ambiguous_fill_identity"
    REALIZED_CLOSE_CONFLICTING_FILL_QUANTITY = "realized_close_conflicting_fill_quantity"
    REALIZED_CLOSE_UNKNOWN_REDUCE_ONLY = "realized_close_unknown_reduce_only"
    REALIZED_CLOSE_MISSING_REMAINING_QTY = "realized_close_missing_remaining_qty"
    REALIZED_CLOSE_DUPLICATE_CLIENT_ORDER_ID = "realized_close_duplicate_client_order_id"
    REALIZED_CLOSE_CONFLICTING_RESTING_SIDE = "realized_close_conflicting_resting_side"
    REALIZED_CLOSE_UNKNOWN_RESTING_EXECUTION_TYPE = "realized_close_unknown_resting_execution_type"
    REALIZED_CLOSE_INVALID_RESTING_ORDER = "realized_close_invalid_resting_order"
    MALFORMED_OPEN_ORDER_SNAPSHOT = "malformed_open_order_snapshot"
    TRAILING_STATUS = "trailing_status"
    UNSTUCK_SELECTION = "unstuck_selection"
    UNSTUCK_STATUS = "unstuck_status"
    WARMUP_CACHE_DECISION = "warmup_cache_decision"


def authoritative_reason_code(surface: object) -> str:
    return f"authoritative_{surface}"


def sink_failed_reason_code(name: object) -> str:
    return f"{name}_sink_failed"


def _split_debug_profile_string(value: str) -> list[str]:
    return [part for part in re.split(r"[\s,;]+", value.strip()) if part]


def normalize_live_event_debug_profiles(value: Any) -> tuple[str, ...]:
    """Normalize live-event debug profile config/env values.

    The special profile ``all`` expands to all currently known profiles. Empty,
    false-like, or ``none`` values disable profile enrichment.
    """
    if value is None or value is False:
        return ()
    if value is True:
        raw_values: list[Any] = ["all"]
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"0", "false", "no", "none", "off"}:
            return ()
        raw_values = _split_debug_profile_string(stripped)
    elif isinstance(value, (list, tuple, set, frozenset)):
        raw_values = list(value)
    else:
        raw_values = [value]

    normalized: list[str] = []
    unknown: list[str] = []
    for raw in raw_values:
        item = str(raw).strip().lower().replace("-", "_")
        if not item or item in {"0", "false", "no", "none", "off"}:
            continue
        if item == "all":
            normalized.extend(LIVE_EVENT_DEBUG_PROFILES)
            continue
        item = _LIVE_EVENT_DEBUG_PROFILE_ALIASES.get(item, item)
        if item not in _LIVE_EVENT_DEBUG_PROFILE_SET:
            unknown.append(str(raw))
            continue
        normalized.append(item)
    if unknown:
        allowed = ", ".join((*LIVE_EVENT_DEBUG_PROFILES, "all"))
        raise ValueError(
            f"unknown live event debug profile(s): {', '.join(unknown)}; "
            f"allowed values: {allowed}"
        )
    return tuple(sorted(set(normalized)))


def live_event_debug_profile_enabled(holder: Any, profile: str) -> bool:
    item = str(profile).strip().lower().replace("-", "_")
    item = _LIVE_EVENT_DEBUG_PROFILE_ALIASES.get(item, item)
    profiles = getattr(holder, "live_event_debug_profiles", None)
    if profiles is None:
        pipeline = getattr(holder, "_live_event_pipeline", None)
        profiles = getattr(pipeline, "debug_profiles", ())
    return item in set(profiles or ())


def normalize_live_event_console_enabled(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in {"", "0", "false", "no", "none", "off"}:
            return False
        if cleaned in {"1", "true", "yes", "on", "console"}:
            return True
    return bool(value)


def resolve_live_event_console_enabled(
    *,
    config_value: Any = None,
    env_value: Any = None,
    default: bool = True,
) -> bool:
    if env_value is not None:
        return normalize_live_event_console_enabled(env_value)
    if config_value is not None:
        return normalize_live_event_console_enabled(config_value)
    return bool(default)


PHASE1_EVENT_TYPES = {
    EventTypes.RUNTIME_STARTED,
    EventTypes.BOT_STARTED,
    EventTypes.BOT_READY,
    EventTypes.BOT_STARTUP_TIMING,
    EventTypes.BOT_STOPPING,
    EventTypes.BOT_SHUTDOWN_STAGE,
    EventTypes.BOT_STOPPED,
    EventTypes.HEALTH_SUMMARY,
    EventTypes.RESOURCE_MEMORY_SNAPSHOT,
    EventTypes.MARKET_QUOTE_DIAGNOSTIC,
    EventTypes.CYCLE_STARTED,
    EventTypes.CYCLE_COMPLETED,
    EventTypes.CYCLE_DEGRADED,
    EventTypes.DATA_PACKET_UPDATED,
    EventTypes.SNAPSHOT_BUILT,
    EventTypes.OPEN_ORDERS_SNAPSHOT_DELTA,
    EventTypes.PLANNING_UNAVAILABLE,
    EventTypes.PLANNING_DEFER_SUMMARY,
    EventTypes.FORAGER_SELECTION,
    EventTypes.FORAGER_FEATURE_UNAVAILABLE,
    EventTypes.FORAGER_ELIGIBILITY_CHANGED,
    EventTypes.CONFIG_MARKET_COMPATIBILITY,
    EventTypes.EMA_BUNDLE_STARTED,
    EventTypes.EMA_BUNDLE_COMPLETED,
    EventTypes.EMA_FALLBACK_USED,
    EventTypes.EMA_UNAVAILABLE,
    EventTypes.EMA_RMS_READ_FAILED,
    EventTypes.EMA_RMS_PROVISIONAL_GAPS_USED,
    EventTypes.EMA_RMS_DEGRADED_INPUTS,
    EventTypes.CANDLE_COVERAGE_CHECKED,
    EventTypes.CANDLE_OHLC_ENVELOPE_REPAIRED,
    EventTypes.CANDLE_TAIL_PROJECTED,
    EventTypes.CANDLE_WEBSOCKET_STATUS,
    EventTypes.CACHE_LOAD_COMPLETED,
    EventTypes.CACHE_FLUSH_COMPLETED,
    EventTypes.CACHE_WARMUP_DECISION,
    EventTypes.EXCHANGE_CONFIG_REFRESH,
    EventTypes.EXCHANGE_TIME_SYNC,
    EventTypes.WEBSOCKET_RECONNECT,
    EventTypes.REMOTE_CALL_STARTED,
    EventTypes.REMOTE_CALL_SUCCEEDED,
    EventTypes.REMOTE_CALL_FAILED,
    EventTypes.REMOTE_CALL_THROTTLED,
    EventTypes.RUST_ORCHESTRATOR_CALLED,
    EventTypes.RUST_ORCHESTRATOR_RETURNED,
    EventTypes.ACTION_PLANNED,
    EventTypes.ORDER_WAVE_STARTED,
    EventTypes.ORDER_WAVE_COMPLETED,
    EventTypes.EXECUTION_CREATE_SENT,
    EventTypes.EXECUTION_CREATE_HEALTH,
    EventTypes.EXECUTION_CREATE_CONNECTOR_CALL_STARTED,
    EventTypes.EXECUTION_CREATE_SUCCEEDED,
    EventTypes.EXECUTION_CREATE_FAILED,
    EventTypes.EXECUTION_CREATE_REJECTED,
    EventTypes.EXECUTION_CREATE_DEFERRED,
    EventTypes.EXECUTION_CREATE_SKIPPED,
    EventTypes.EXECUTION_MIN_COST_ATTRIBUTION,
    EventTypes.ORDER_CLOSE_REPLACEMENT_TIMING,
    EventTypes.ENTRY_INITIAL_ELIGIBILITY,
    EventTypes.ORDER_CHURN_EVIDENCE,
    EventTypes.ORDER_CHURN_ADMISSION,
    EventTypes.ORDER_CHURN_ACTIONS_ACCOUNTED,
    EventTypes.EXECUTION_CANCEL_FIRST_BARRIER,
    EventTypes.EXECUTION_CANCEL_DEFERRED,
    EventTypes.ENTRY_MIN_EFFECTIVE_COST_BLOCKED,
    EventTypes.EXECUTION_CANCEL_SENT,
    EventTypes.EXECUTION_CANCEL_CONNECTOR_CALL_STARTED,
    EventTypes.EXECUTION_CANCEL_SUCCEEDED,
    EventTypes.EXECUTION_CANCEL_FAILED,
    EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL,
    EventTypes.EXECUTION_AMBIGUOUS,
    EventTypes.EXECUTION_CONFIRMATION_REQUESTED,
    EventTypes.EXECUTION_CONFIRMATION_SATISFIED,
    EventTypes.EXECUTION_CONFIRMATION_TIMEOUT,
    EventTypes.FILLS_REFRESH_SUMMARY,
    EventTypes.FILL_INGESTED,
    EventTypes.FILLS_INGESTED_SUMMARY,
    EventTypes.FILL_POSITION_OPEN_BOUNDARY_RECOVERY_USED,
    EventTypes.FILL_POSITION_PRICE_TOLERANCE_USED,
    EventTypes.POSITION_CHANGED,
    EventTypes.BALANCE_CHANGED,
    EventTypes.RISK_MODE_CHANGED,
    EventTypes.REALIZED_CLOSE_RECOVERY,
    EventTypes.HELD_POSITION_UNCOVERED_CLOSE_STALLED,
    EventTypes.BITUNIX_CREATE_RECOVERY_EXPIRED,
    EventTypes.REALIZED_CLOSE_RESERVATION_EXPIRED,
    EventTypes.ORDINARY_PLANNING_STARVED,
    EventTypes.HSL_TRANSITION,
    EventTypes.HSL_STATUS,
    EventTypes.HSL_RED_TRIGGERED,
    EventTypes.HSL_RED_FINALIZED_WITHOUT_ORDER,
    EventTypes.HSL_COOLDOWN_STARTED,
    EventTypes.HSL_COOLDOWN_ENDED,
    EventTypes.CLOSE_AVAILABILITY,
    EventTypes.HELD_ENTRY_AVAILABILITY,
    EventTypes.RESTING_CLOSE_PRESERVED,
    EventTypes.MALFORMED_OPEN_ORDERS,
    EventTypes.TRAILING_STATUS,
    EventTypes.UNSTUCK_STATUS,
    EventTypes.UNSTUCK_SELECTION,
    EventTypes.RISK_ENTRY_COOLDOWN_DELTA_ANCHORED,
    EventTypes.REALIZED_LOSS_GATE_BLOCKED,
    EventTypes.SINK_DEGRADED,
}


LEGACY_EVENT_TYPE_ALIASES = {
    "planning_unavailable": EventTypes.PLANNING_UNAVAILABLE,
}
_REGISTERED_EVENT_TYPES = frozenset(
    value
    for name, value in vars(EventTypes).items()
    if name.isupper() and type(value) is str
)
_DIAGNOSTIC_EVENT_TYPE_MAX_LEN = 120
_DIAGNOSTIC_EVENT_TYPE_SENSITIVE_RE = re.compile(
    r"(?i)(?:api_?key|apikey|authorization|cookie|passphrase|password|private_?key|"
    r"privatekey|secret|signature|token|wallet_?address|walletaddress)"
)
_UNKNOWN_DIAGNOSTIC_EVENT_TYPE = "unknown_event"


VALID_LEVELS = {"trace", "debug", "info", "warning", "error", "critical"}
VALID_STATUSES = {
    "started",
    "succeeded",
    "failed",
    "deferred",
    "skipped",
    "recovered",
    "degraded",
}


_SENSITIVE_KEY_FRAGMENTS = {
    "apikey",
    "api_key",
    "api-key",
    "authorization",
    "auth",
    "cookie",
    "passphrase",
    "password",
    "privatekey",
    "private_key",
    "private-key",
    "secret",
    "signature",
    "token",
    "walletaddress",
    "wallet_address",
    "wallet-address",
    "x-mbx-apikey",
}
_NON_SENSITIVE_KEY_EXACT = {"authoritative_epoch"}


def utc_ms() -> int:
    return int(time.time() * 1000)


def monotonic_ms() -> int:
    return int(time.monotonic() * 1000)


def normalize_event_type(event_type: object) -> str:
    raw = str(event_type)
    return LEGACY_EVENT_TYPE_ALIASES.get(raw, raw)


def bounded_diagnostic_event_type(event_type: object) -> str:
    """Return a public-safe event type for failure and degradation diagnostics."""
    if type(event_type) is not str:
        return _UNKNOWN_DIAGNOSTIC_EVENT_TYPE
    normalized = LEGACY_EVENT_TYPE_ALIASES.get(event_type, event_type)
    if (
        len(normalized) > _DIAGNOSTIC_EVENT_TYPE_MAX_LEN
        or _DIAGNOSTIC_EVENT_TYPE_SENSITIVE_RE.search(normalized)
        or normalized not in _REGISTERED_EVENT_TYPES
    ):
        return _UNKNOWN_DIAGNOSTIC_EVENT_TYPE
    return normalized


def payload_hash(payload: Any) -> str:
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def payload_hash_raw(payload: bytes | str) -> str:
    raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    return hashlib.sha256(raw).hexdigest()


def _is_sensitive_key(key: object) -> bool:
    cleaned = "".join(ch for ch in str(key).lower() if ch.isalnum() or ch in "_-")
    if cleaned in _NON_SENSITIVE_KEY_EXACT:
        return False
    compact = cleaned.replace("-", "").replace("_", "")
    return any(
        fragment in cleaned or fragment.replace("-", "").replace("_", "") in compact
        for fragment in _SENSITIVE_KEY_FRAGMENTS
    )


def _public_authoritative_timing(parent_key: str, key: object, value: Any) -> bool:
    # Only this bounded numeric duration is public; auth-like strings/maps stay secret.
    return (parent_key == "timings_ms" and key == "authoritative"
            and type(value) in (int, float) and 0 <= value <= 2**63 - 1)


def redact_payload(value: Any, *, _parent_key: str = "") -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): (
                item if _public_authoritative_timing(_parent_key, key, item)
                else REDACTED if _is_sensitive_key(key)
                else redact_payload(item, _parent_key=str(key))
            ) for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_payload(item) for item in value]
    if isinstance(value, tuple):
        return [redact_payload(item) for item in value]
    return value


_LIVE_EVENT_TRUNCATION_SUFFIX = "...<truncated>"
_LIVE_EVENT_DEPTH_LIMITED = "[depth-limited]"
_LIVE_EVENT_CYCLE_LIMITED = "[cycle-limited]"
_LIVE_EVENT_NODE_LIMITED = "[node-limited]"
_LIVE_EVENT_UNSUPPORTED = "[unsupported]"
_LIVE_EVENT_UNSUPPORTED_KEY = "[unsupported-key]"
_LIVE_EVENT_MAX_INTEGER_BITS = 4_096
_LIVE_EVENT_OMIT_LIST_ITEM = object()
_LIVE_EVENT_BUDGET_COUNTER_FIELDS = (
    "omitted_keys",
    "omitted_items",
    "truncated_strings",
    "truncated_keys",
    "depth_limited",
    "cycle_limited",
    "byte_limited",
    "unsupported_values",
    "node_limited",
    "reserved_keys",
)


class _CanonicalLiveEventData(dict[str, Any]):
    """Private marker for data normalized by this module."""


# Weakref callbacks can run during garbage collection on the registering thread.
_LIVE_EVENT_DATA_REGISTRY_LOCK = threading.RLock()
_LIVE_EVENT_DATA_REGISTRY: dict[
    int,
    tuple[
        weakref.ReferenceType[_CanonicalLiveEventData],
        dict[str, Any],
        tuple[int, ...] | None,
    ],
] = {}


def _discard_registered_live_event_data(
    data_id: int,
    data_ref: weakref.ReferenceType[_CanonicalLiveEventData],
) -> None:
    with _LIVE_EVENT_DATA_REGISTRY_LOCK:
        current = _LIVE_EVENT_DATA_REGISTRY.get(data_id)
        if current is not None and current[0] is data_ref:
            _LIVE_EVENT_DATA_REGISTRY.pop(data_id, None)


def _canonical_live_event_data(
    baseline: dict[str, Any],
    *,
    budget_counters: tuple[int, ...] | None = None,
) -> _CanonicalLiveEventData:
    canonical = _CanonicalLiveEventData(_copy_canonical_live_event_value(baseline))
    canonical_id = id(canonical)
    canonical_ref = weakref.ref(
        canonical,
        lambda data_ref: _discard_registered_live_event_data(
            canonical_id,
            data_ref,
        ),
    )
    with _LIVE_EVENT_DATA_REGISTRY_LOCK:
        _LIVE_EVENT_DATA_REGISTRY[canonical_id] = (
            canonical_ref,
            baseline,
            budget_counters,
        )
    return canonical


def _copy_canonical_live_event_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _copy_canonical_live_event_value(item) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_copy_canonical_live_event_value(item) for item in value]
    return value


def _matches_canonical_live_event_value(value: Any, baseline: Any) -> bool:
    # Compare only built-in containers and scalar identities. Caller mutations
    # can introduce cycles, custom equality, or values equal across JSON types.
    if type(value) in (dict, _CanonicalLiveEventData) and type(baseline) is dict:
        try:
            return len(value) == len(baseline) and all(
                key is expected_key and _matches_canonical_live_event_value(item, expected)
                for (key, item), (expected_key, expected) in zip(value.items(), baseline.items())
            )
        except RuntimeError:
            return False  # The caller changed the dictionary during comparison.
    if type(value) is list and type(baseline) is list:
        return len(value) == len(baseline) and all(
            _matches_canonical_live_event_value(item, expected)
            for item, expected in zip(value, baseline)
        )
    return value is baseline


@dataclass
class _LiveEventBudgetState:
    omitted_keys: int = 0
    omitted_items: int = 0
    truncated_strings: int = 0
    truncated_keys: int = 0
    depth_limited: int = 0
    cycle_limited: int = 0
    byte_limited: int = 0
    unsupported_values: int = 0
    node_limited: int = 0
    reserved_keys: int = 0
    nodes: int = 0

    def add(self, field_name: str, amount: int = 1) -> None:
        current = getattr(self, field_name)
        setattr(
            self,
            field_name,
            min(LIVE_EVENT_BUDGET_COUNTER_MAX, current + max(0, int(amount))),
        )

    def changed(self) -> bool:
        return any(
            getattr(self, field_name)
            for field_name in _LIVE_EVENT_BUDGET_COUNTER_FIELDS
        )


def _truncate_live_event_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return (
        value[: limit - len(_LIVE_EVENT_TRUNCATION_SUFFIX)]
        + _LIVE_EVENT_TRUNCATION_SUFFIX
    )


def _bounded_live_event_key(key: object) -> tuple[str, bool, bool]:
    """Return key text, whether it was shortened, and whether its value must redact."""
    if isinstance(key, str):
        value = str.__str__(key)
    elif key is None:
        value = "None"
    elif type(key) is bool:
        value = "True" if key else "False"
    elif type(key) is int:
        if key.bit_length() > _LIVE_EVENT_MAX_INTEGER_BITS:
            return _LIVE_EVENT_UNSUPPORTED_KEY, False, True
        value = str(key)
    elif type(key) is float:
        value = str(key)
    else:
        return _LIVE_EVENT_UNSUPPORTED_KEY, False, True
    if len(value) > LIVE_EVENT_MAX_KEY_CHARS:
        return _truncate_live_event_text(value, LIVE_EVENT_MAX_KEY_CHARS), True, True
    return value, False, False


def _live_event_collection_omitted_count(value: object, retained: int) -> int:
    try:
        return max(1, len(value) - retained)
    except Exception:
        return 1


def _live_event_mapping_omitted_count(
    value: Mapping[Any, Any],
    *,
    processed_keys: int,
    root_budget_key_present: bool,
) -> int:
    try:
        total_keys = dict.__len__(value) if isinstance(value, dict) else len(value)
    except Exception:
        return 1
    caller_key_count = total_keys - int(root_budget_key_present)
    return max(1, caller_key_count - processed_keys)


def _bounded_live_event_value(
    value: Any,
    *,
    depth: int,
    ancestors: set[int],
    state: _LiveEventBudgetState,
    is_root: bool = False,
    omit_on_limit: bool = False,
    existing_budget_metadata: Mapping[str, int] | None = None,
    parent_key: str = "",
) -> Any:
    if state.nodes >= LIVE_EVENT_MAX_NODES:
        state.add("node_limited")
        return _LIVE_EVENT_OMIT_LIST_ITEM if omit_on_limit else _LIVE_EVENT_NODE_LIMITED
    state.nodes += 1
    if depth > LIVE_EVENT_MAX_DATA_DEPTH:
        state.add("depth_limited")
        return (
            _LIVE_EVENT_OMIT_LIST_ITEM if omit_on_limit else _LIVE_EVENT_DEPTH_LIMITED
        )
    if value is None or type(value) is bool:
        return value
    if isinstance(value, str):
        value = str.__str__(value)
        if len(value) > LIVE_EVENT_MAX_STRING_CHARS:
            state.add("truncated_strings")
            return _truncate_live_event_text(value, LIVE_EVENT_MAX_STRING_CHARS)
        return value
    if type(value) is int:
        if value.bit_length() <= _LIVE_EVENT_MAX_INTEGER_BITS:
            return value
        state.add("unsupported_values")
        return _LIVE_EVENT_OMIT_LIST_ITEM if omit_on_limit else _LIVE_EVENT_UNSUPPORTED
    if type(value) is float:
        if math.isfinite(value):
            return value
        state.add("unsupported_values")
        return _LIVE_EVENT_OMIT_LIST_ITEM if omit_on_limit else _LIVE_EVENT_UNSUPPORTED
    if isinstance(value, Mapping):
        value_id = id(value)
        if value_id in ancestors:
            state.add("cycle_limited")
            return (
                _LIVE_EVENT_OMIT_LIST_ITEM
                if omit_on_limit
                else _LIVE_EVENT_CYCLE_LIMITED
            )
        ancestors.add(value_id)
        normalized: dict[str, Any] = {}
        processed_keys = 0
        root_budget_key_present = False
        if is_root:
            if isinstance(value, dict):
                root_budget_key_present = dict.__contains__(
                    value,
                    LIVE_EVENT_BUDGET_METADATA_KEY,
                )
            else:
                try:
                    value[LIVE_EVENT_BUDGET_METADATA_KEY]
                    root_budget_key_present = True
                except KeyError:
                    pass
                except Exception:
                    state.add("unsupported_values")
        if root_budget_key_present and existing_budget_metadata is None:
            state.add("reserved_keys")
        try:
            items = iter(value.items())
            for index in range(LIVE_EVENT_MAX_MAPPING_INSPECTIONS):
                try:
                    item = next(items)
                except StopIteration:
                    break
                try:
                    key, child = item
                except (TypeError, ValueError):
                    state.add("unsupported_values")
                    continue
                normalized_key, key_truncated, force_redaction = (
                    _bounded_live_event_key(key)
                )
                if is_root and normalized_key == LIVE_EVENT_BUDGET_METADATA_KEY:
                    if existing_budget_metadata is None and not root_budget_key_present:
                        state.add("reserved_keys")
                    continue
                if processed_keys >= LIVE_EVENT_MAX_MAPPING_KEYS:
                    state.add(
                        "omitted_keys",
                        _live_event_mapping_omitted_count(
                            value,
                            processed_keys=processed_keys,
                            root_budget_key_present=root_budget_key_present,
                        ),
                    )
                    break
                processed_keys += 1
                if key_truncated:
                    state.add("truncated_keys")
                if normalized_key == _LIVE_EVENT_UNSUPPORTED_KEY:
                    state.add("unsupported_values")
                if normalized_key in normalized and (key_truncated or force_redaction):
                    state.add("omitted_keys")
                    continue
                if not force_redaction and _public_authoritative_timing(parent_key, normalized_key, child):
                    normalized[normalized_key] = child
                elif force_redaction or _is_sensitive_key(normalized_key):
                    normalized[normalized_key] = REDACTED
                else:
                    normalized[normalized_key] = _bounded_live_event_value(
                        child,
                        depth=depth + 1,
                        ancestors=ancestors,
                        state=state,
                        parent_key=normalized_key,
                    )
            else:
                state.add(
                    "omitted_keys",
                    _live_event_mapping_omitted_count(
                        value,
                        processed_keys=processed_keys,
                        root_budget_key_present=root_budget_key_present,
                    ),
                )
        except Exception:
            state.add("unsupported_values")
        finally:
            ancestors.remove(value_id)
        return normalized
    if isinstance(value, (list, tuple)):
        value_id = id(value)
        if value_id in ancestors:
            state.add("cycle_limited")
            return (
                _LIVE_EVENT_OMIT_LIST_ITEM
                if omit_on_limit
                else _LIVE_EVENT_CYCLE_LIMITED
            )
        ancestors.add(value_id)
        normalized_items: list[Any] = []
        try:
            for index, child in enumerate(value):
                if index >= LIVE_EVENT_MAX_LIST_ITEMS:
                    state.add(
                        "omitted_items",
                        _live_event_collection_omitted_count(value, index),
                    )
                    break
                normalized_child = _bounded_live_event_value(
                    child,
                    depth=depth + 1,
                    ancestors=ancestors,
                    state=state,
                    omit_on_limit=True,
                )
                if normalized_child is _LIVE_EVENT_OMIT_LIST_ITEM:
                    state.add(
                        "omitted_items",
                        _live_event_collection_omitted_count(value, index),
                    )
                    break
                normalized_items.append(normalized_child)
        except Exception:
            state.add("unsupported_values")
        finally:
            ancestors.remove(value_id)
        return normalized_items
    state.add("unsupported_values")
    return _LIVE_EVENT_OMIT_LIST_ITEM if omit_on_limit else _LIVE_EVENT_UNSUPPORTED


def _live_event_budget_metadata(state: _LiveEventBudgetState) -> dict[str, int]:
    return {
        "version": LIVE_EVENT_BUDGET_VERSION,
        "omitted_keys": state.omitted_keys,
        "omitted_items": state.omitted_items,
        "truncated_strings": state.truncated_strings,
        "truncated_keys": state.truncated_keys,
        "depth_limited": state.depth_limited,
        "cycle_limited": state.cycle_limited,
        "byte_limited": state.byte_limited,
        "unsupported_values": state.unsupported_values,
        "node_limited": state.node_limited,
        "reserved_keys": state.reserved_keys,
    }


def _existing_live_event_data(
    value: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, tuple[int, ...] | None]:
    if type(value) is not _CanonicalLiveEventData:
        return None, None
    with _LIVE_EVENT_DATA_REGISTRY_LOCK:
        registered = _LIVE_EVENT_DATA_REGISTRY.get(id(value))
    if registered is None or registered[0]() is not value:
        return None, None
    return registered[1], registered[2]


def _live_event_json_size(value: Mapping[str, Any]) -> int:
    return len(
        json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def bounded_live_event_data(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the canonical, non-mutating JSON-safe data payload for one LiveEvent."""
    normalized, budget_counters = _validated_live_event_data(value)
    return _canonical_live_event_data(normalized, budget_counters=budget_counters)


def _live_event_output_data(value: Mapping[str, Any]) -> dict[str, Any]:
    normalized, _ = _validated_live_event_data(value)
    return _copy_canonical_live_event_value(normalized)


def _validated_live_event_data(
    value: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], tuple[int, ...] | None]:
    baseline, budget_counters = _existing_live_event_data(value)
    if baseline is not None and _matches_canonical_live_event_value(value, baseline):
        return baseline, budget_counters
    return _normalize_live_event_data(value, budget_counters)


def _normalize_live_event_data(
    value: Mapping[str, Any] | None, budget_counters: tuple[int, ...] | None,
) -> tuple[dict[str, Any], tuple[int, ...] | None]:
    state = _LiveEventBudgetState()
    existing_budget_metadata = (
        dict(zip(_LIVE_EVENT_BUDGET_COUNTER_FIELDS, budget_counters, strict=True))
        if budget_counters is not None
        else None
    )
    if isinstance(value, Mapping):
        normalized = _bounded_live_event_value(
            value,
            depth=0,
            ancestors=set(),
            state=state,
            is_root=True,
            existing_budget_metadata=existing_budget_metadata,
        )
    elif value is None:
        normalized = {}
    else:
        state.add("unsupported_values")
        normalized = {}
    assert isinstance(normalized, dict)
    if existing_budget_metadata is not None:
        for field_name in _LIVE_EVENT_BUDGET_COUNTER_FIELDS:
            state.add(field_name, existing_budget_metadata[field_name])
    if (
        existing_budget_metadata is None
        and not state.changed()
        and _live_event_json_size(normalized) <= LIVE_EVENT_MAX_DATA_BYTES
    ):
        return normalized, None
    payload = dict(normalized)
    metadata = _live_event_budget_metadata(state)
    payload[LIVE_EVENT_BUDGET_METADATA_KEY] = metadata
    if _live_event_json_size(payload) <= LIVE_EVENT_MAX_DATA_BYTES:
        return payload, tuple(metadata[field] for field in _LIVE_EVENT_BUDGET_COUNTER_FIELDS)

    state.add("byte_limited")
    keys = list(normalized)
    base_omitted_keys = state.omitted_keys
    low = 0
    high = len(keys)
    retained_count = 0
    while low <= high:
        candidate_count = (low + high) // 2
        metadata = _live_event_budget_metadata(state)
        metadata["omitted_keys"] = min(
            LIVE_EVENT_BUDGET_COUNTER_MAX,
            base_omitted_keys + len(keys) - candidate_count,
        )
        candidate = {key: normalized[key] for key in keys[:candidate_count]}
        candidate[LIVE_EVENT_BUDGET_METADATA_KEY] = metadata
        if _live_event_json_size(candidate) <= LIVE_EVENT_MAX_DATA_BYTES:
            retained_count = candidate_count
            low = candidate_count + 1
        else:
            high = candidate_count - 1

    state.add("omitted_keys", len(keys) - retained_count)
    payload = {key: normalized[key] for key in keys[:retained_count]}
    metadata = _live_event_budget_metadata(state)
    payload[LIVE_EVENT_BUDGET_METADATA_KEY] = metadata
    if _live_event_json_size(payload) > LIVE_EVENT_MAX_DATA_BYTES:
        state.add("omitted_keys", retained_count)
        metadata = _live_event_budget_metadata(state)
        payload = {LIVE_EVENT_BUDGET_METADATA_KEY: metadata}
    return payload, tuple(metadata[field] for field in _LIVE_EVENT_BUDGET_COUNTER_FIELDS)


@dataclass(frozen=True)
class LiveEvent:
    event_type: str
    level: str = "info"
    source: str = "live"
    component: str | None = None
    tags: tuple[str, ...] = ()
    exchange: str | None = None
    user: str | None = None
    bot_id: str | None = None
    symbol: str | None = None
    pside: str | None = None
    side: str | None = None
    order_id: str | None = None
    client_order_id: str | None = None
    cycle_id: str | None = None
    snapshot_id: str | None = None
    plan_id: str | None = None
    action_id: str | None = None
    order_wave_id: str | None = None
    remote_call_id: str | None = None
    remote_call_group_id: str | None = None
    status: str | None = None
    reason_code: str | None = None
    message: str | None = None
    data: Mapping[str, Any] = field(default_factory=dict)
    raw_ref: str | None = None
    raw_hash: str | None = None
    schema_version: int = SCHEMA_VERSION
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ts_ms: int = field(default_factory=utc_ms)
    monotonic_ms: int = field(default_factory=monotonic_ms)

    def __post_init__(self) -> None:
        level = str(self.level).lower()
        if level not in VALID_LEVELS:
            raise ValueError(f"invalid live event level: {self.level}")
        object.__setattr__(self, "level", level)
        if self.status is not None:
            status = str(self.status).lower()
            if status not in VALID_STATUSES:
                raise ValueError(f"invalid live event status: {self.status}")
            object.__setattr__(self, "status", status)
        object.__setattr__(self, "event_type", normalize_event_type(self.event_type))
        object.__setattr__(self, "tags", tuple(str(tag) for tag in self.tags))
        object.__setattr__(self, "data", bounded_live_event_data(self.data))

    def with_context(self, context: "LiveEventContext") -> "LiveEvent":
        return context.apply(self)

    def to_dict(self) -> dict[str, Any]:
        data = {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if item.name != "data"
        }
        data["tags"] = list(self.tags)
        data["data"] = _live_event_output_data(self.data)
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def to_monitor_event(self) -> tuple[str, tuple[str, ...], dict[str, Any]]:
        canonical_data = _live_event_output_data(self.data)
        payload = dict(canonical_data)
        payload[LIVE_EVENT_MONITOR_PAYLOAD_KEY] = {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "event_type": self.event_type,
            "level": self.level,
            "source": self.source,
            "component": self.component,
            "exchange": self.exchange,
            "user": self.user,
            "bot_id": self.bot_id,
            "symbol": self.symbol,
            "pside": self.pside,
            "side": self.side,
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "status": self.status,
            "reason_code": self.reason_code,
            "message": self.message,
            "data": canonical_data,
            "raw_ref": self.raw_ref,
            "raw_hash": self.raw_hash,
            "ids": {key: getattr(self, key) for key in LIVE_EVENT_ID_KEYS},
        }
        return self.event_type, self.tags, payload


@dataclass(frozen=True)
class LiveEventContext:
    exchange: str | None = None
    user: str | None = None
    bot_id: str | None = None
    cycle_id: str | None = None
    snapshot_id: str | None = None
    plan_id: str | None = None
    action_id: str | None = None
    order_wave_id: str | None = None
    remote_call_id: str | None = None
    remote_call_group_id: str | None = None

    def with_ids(self, **kwargs: str | None) -> "LiveEventContext":
        valid = {key: value for key, value in kwargs.items() if hasattr(self, key)}
        unknown = set(kwargs) - set(valid)
        if unknown:
            raise KeyError(f"unknown live event context fields: {sorted(unknown)}")
        return replace(self, **valid)

    def apply(self, event: LiveEvent) -> LiveEvent:
        updates: dict[str, str | None] = {}
        for item in fields(self):
            key = item.name
            value = getattr(self, key)
            if value is not None and getattr(event, key) is None:
                updates[key] = value
        return replace(event, **updates) if updates else event


@dataclass(frozen=True)
class EventRoute:
    structured: bool = True
    monitor: bool = True
    console: bool = False
    text: bool = False
    throttle_interval_ms: int = 0
    raw_payload_policy: str = "summary_hash_only"


DEFAULT_ROUTE = EventRoute(structured=True, monitor=True, console=False, text=False)
DEFAULT_ROUTES: dict[str, EventRoute] = {
    EventTypes.RUNTIME_STARTED: EventRoute(console=False, text=False),
    EventTypes.BOT_STARTED: EventRoute(console=True, text=True),
    EventTypes.BOT_READY: EventRoute(),
    EventTypes.BOT_STARTUP_TIMING: EventRoute(console=True, text=True),
    EventTypes.BOT_STOPPING: EventRoute(console=True, text=True),
    EventTypes.BOT_SHUTDOWN_STAGE: EventRoute(console=True, text=True),
    EventTypes.BOT_STOPPED: EventRoute(console=True, text=True),
    EventTypes.HEALTH_SUMMARY: EventRoute(console=True, text=True),
    EventTypes.RESOURCE_MEMORY_SNAPSHOT: EventRoute(console=True, text=True),
    EventTypes.MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED: EventRoute(console=True, text=True),
    EventTypes.MARKET_QUOTE_DIAGNOSTIC: EventRoute(console=True, text=True),
    EventTypes.CYCLE_STARTED: EventRoute(
        console=True, text=True, throttle_interval_ms=60_000
    ),
    EventTypes.CYCLE_COMPLETED: EventRoute(
        console=True, text=True, throttle_interval_ms=60_000
    ),
    EventTypes.CYCLE_DEGRADED: EventRoute(console=True, text=True),
    EventTypes.RISK_INPUT_STATUS: EventRoute(console=True, text=True),
    EventTypes.DATA_PACKET_UPDATED: EventRoute(console=False),
    EventTypes.SNAPSHOT_BUILT: EventRoute(console=False),
    EventTypes.OPEN_ORDERS_SNAPSHOT_DELTA: EventRoute(console=True, text=True),
    EventTypes.PLANNING_UNAVAILABLE: EventRoute(
        console=True, text=True, throttle_interval_ms=60_000
    ),
    EventTypes.PLANNING_DEFER_SUMMARY: EventRoute(console=False, text=False),
    EventTypes.FORAGER_SELECTION: EventRoute(
        console=True, text=True, throttle_interval_ms=5 * 60 * 1000
    ),
    EventTypes.FORAGER_FEATURE_UNAVAILABLE: EventRoute(console=False, text=False),
    EventTypes.FORAGER_ELIGIBILITY_CHANGED: EventRoute(console=True, text=True),
    EventTypes.CONFIG_MARKET_COMPATIBILITY: EventRoute(console=False, text=False),
    EventTypes.EMA_BUNDLE_STARTED: EventRoute(console=False, text=False),
    EventTypes.EMA_BUNDLE_COMPLETED: EventRoute(console=False, text=False),
    EventTypes.EMA_FALLBACK_USED: EventRoute(
        console=True, text=True, throttle_interval_ms=15 * 60 * 1000
    ),
    EventTypes.EMA_UNAVAILABLE: EventRoute(
        console=True, text=True, throttle_interval_ms=15 * 60 * 1000
    ),
    EventTypes.EMA_RMS_READ_FAILED: EventRoute(console=True, text=True),
    EventTypes.EMA_RMS_PROVISIONAL_GAPS_USED: EventRoute(console=False, text=False),
    EventTypes.EMA_RMS_DEGRADED_INPUTS: EventRoute(console=True, text=True),
    EventTypes.CANDLE_COVERAGE_CHECKED: EventRoute(console=False, text=False),
    EventTypes.CANDLE_OHLC_ENVELOPE_REPAIRED: EventRoute(console=False, text=False),
    EventTypes.CANDLE_TAIL_PROJECTED: EventRoute(console=False, text=False),
    EventTypes.CANDLE_WEBSOCKET_STATUS: EventRoute(console=False, text=False),
    EventTypes.CACHE_LOAD_COMPLETED: EventRoute(console=False, text=False),
    EventTypes.CACHE_FLUSH_COMPLETED: EventRoute(console=False, text=False),
    EventTypes.CACHE_WARMUP_DECISION: EventRoute(console=False, text=False),
    EventTypes.EXCHANGE_CONFIG_REFRESH: EventRoute(console=False, text=False),
    EventTypes.EXCHANGE_TIME_SYNC: EventRoute(console=False, text=False),
    EventTypes.WEBSOCKET_RECONNECT: EventRoute(console=False, text=False),
    EventTypes.REMOTE_CALL_STARTED: EventRoute(console=False),
    EventTypes.REMOTE_CALL_SUCCEEDED: EventRoute(console=False),
    EventTypes.REMOTE_CALL_FAILED: EventRoute(console=False),
    EventTypes.REMOTE_CALL_THROTTLED: EventRoute(console=False),
    EventTypes.STATE_REFRESH_TIMING: EventRoute(console=True, text=True),
    EventTypes.RUST_ORCHESTRATOR_CALLED: EventRoute(console=False),
    EventTypes.RUST_ORCHESTRATOR_RETURNED: EventRoute(
        console=True, text=True, throttle_interval_ms=60_000
    ),
    EventTypes.ACTION_PLANNED: EventRoute(console=False, text=False),
    EventTypes.ORDER_WAVE_STARTED: EventRoute(console=False),
    EventTypes.ORDER_WAVE_COMPLETED: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_CREATE_SENT: EventRoute(console=False),
    EventTypes.EXECUTION_CREATE_HEALTH: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_CREATE_CONNECTOR_CALL_STARTED: EventRoute(
        console=False, text=False
    ),
    EventTypes.EXECUTION_CREATE_SUCCEEDED: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_CREATE_FAILED: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_CREATE_REJECTED: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_CREATE_DEFERRED: EventRoute(console=False, text=False),
    EventTypes.EXECUTION_CREATE_SKIPPED: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_MIN_COST_ATTRIBUTION: EventRoute(console=True, text=True),
    EventTypes.ORDER_CLOSE_REPLACEMENT_TIMING: EventRoute(console=False, text=False),
    EventTypes.ENTRY_INITIAL_ELIGIBILITY: EventRoute(console=False, text=False),
    EventTypes.ORDER_CHURN_EVIDENCE: EventRoute(console=False, text=False),
    EventTypes.ORDER_CHURN_ADMISSION: EventRoute(console=False, text=False),
    EventTypes.ORDER_CHURN_ACTIONS_ACCOUNTED: EventRoute(console=False, text=False),
    EventTypes.EXECUTION_CANCEL_FIRST_BARRIER: EventRoute(console=False, text=False),
    EventTypes.EXECUTION_CANCEL_DEFERRED: EventRoute(console=False, text=False),
    EventTypes.ENTRY_MIN_EFFECTIVE_COST_BLOCKED: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_CANCEL_SENT: EventRoute(console=False),
    EventTypes.EXECUTION_CANCEL_CONNECTOR_CALL_STARTED: EventRoute(
        console=False, text=False
    ),
    EventTypes.EXECUTION_CANCEL_SUCCEEDED: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_CANCEL_FAILED: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_AMBIGUOUS: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_CONFIRMATION_REQUESTED: EventRoute(console=False),
    EventTypes.EXECUTION_CONFIRMATION_SATISFIED: EventRoute(console=True, text=True),
    EventTypes.EXECUTION_CONFIRMATION_TIMEOUT: EventRoute(console=True, text=True),
    EventTypes.FILLS_REFRESH_SUMMARY: EventRoute(
        console=True, text=False, throttle_interval_ms=900_000
    ),
    EventTypes.FILL_INGESTED: EventRoute(console=True, text=True),
    EventTypes.FILLS_INGESTED_SUMMARY: EventRoute(console=True, text=True),
    EventTypes.FILL_POSITION_OPEN_BOUNDARY_RECOVERY_USED: EventRoute(
        console=True, text=True
    ),
    EventTypes.FILL_POSITION_PRICE_TOLERANCE_USED: EventRoute(
        console=False, text=False
    ),
    EventTypes.POSITION_CHANGED: EventRoute(console=True, text=True),
    EventTypes.BALANCE_CHANGED: EventRoute(console=True, text=True),
    EventTypes.RISK_MODE_CHANGED: EventRoute(console=True, text=True),
    EventTypes.REALIZED_CLOSE_RECOVERY: EventRoute(console=True, text=True),
    EventTypes.HELD_POSITION_UNCOVERED_CLOSE_STALLED: EventRoute(
        console=True, text=True
    ),
    EventTypes.BITUNIX_CREATE_RECOVERY_EXPIRED: EventRoute(console=True, text=True),
    EventTypes.REALIZED_CLOSE_RESERVATION_EXPIRED: EventRoute(console=True, text=True),
    EventTypes.ORDINARY_PLANNING_STARVED: EventRoute(console=True, text=True),
    EventTypes.HSL_TRANSITION: EventRoute(console=True, text=True),
    EventTypes.HSL_STATUS: EventRoute(console=True, text=True),
    EventTypes.HSL_RAW_RED_PENDING: EventRoute(console=False, text=False),
    EventTypes.HSL_RED_TRIGGERED: EventRoute(console=False, text=False),
    EventTypes.HSL_RED_FINALIZED_WITHOUT_ORDER: EventRoute(console=False, text=False),
    EventTypes.HSL_COOLDOWN_STARTED: EventRoute(console=False, text=False),
    EventTypes.HSL_COOLDOWN_ENDED: EventRoute(console=False, text=False),
    EventTypes.CLOSE_AVAILABILITY: EventRoute(console=True, text=True),
    EventTypes.HELD_ENTRY_AVAILABILITY: EventRoute(console=True, text=True),
    EventTypes.RESTING_CLOSE_PRESERVED: EventRoute(console=True, text=True),
    EventTypes.MALFORMED_OPEN_ORDERS: EventRoute(console=True, text=True),
    EventTypes.TRAILING_STATUS: EventRoute(console=True, text=True),
    EventTypes.UNSTUCK_STATUS: EventRoute(console=True, text=True),
    EventTypes.UNSTUCK_SELECTION: EventRoute(console=True, text=True),
    EventTypes.RISK_ENTRY_COOLDOWN_DELTA_ANCHORED: EventRoute(
        console=False, text=False
    ),
    EventTypes.REALIZED_LOSS_GATE_BLOCKED: EventRoute(console=True, text=True),
    EventTypes.SINK_DEGRADED: EventRoute(console=True, text=True),
}


class LiveEventSink(Protocol):
    def write(self, event: LiveEvent) -> Any: ...


class _MonitorEventPrepareError(Exception):
    def __init__(self, error: Exception, timing: dict[str, int]):
        super().__init__(str(error))
        self.error = error
        self.timing = timing


class MonitorEventSink:
    def __init__(self, publisher: Any, *, publisher_phase_timing: bool = False):
        self.publisher = publisher
        self.publisher_phase_timing = bool(publisher_phase_timing)

    def write(self, event: LiveEvent) -> Any:
        try:
            result, _timing = self._write_with_timing(event)
        except _MonitorEventPrepareError as exc:
            raise exc.error from exc
        if result is None:
            raise RuntimeError(
                f"monitor publisher returned None for {event.event_type}"
            )
        return result

    def _write_with_timing(
        self,
        event: LiveEvent,
        *,
        allow_rotation: bool = True,
    ) -> tuple[Any, dict[str, int]]:
        timing = _empty_monitor_phase_timing()
        prepare_started_ns = time.monotonic_ns()
        try:
            kind, tags, payload = event.to_monitor_event()
        except Exception as exc:
            raise _MonitorEventPrepareError(exc, timing) from exc
        finally:
            timing["prepare_ns"] = max(0, time.monotonic_ns() - prepare_started_ns)

        call_kwargs: dict[str, Any] = {
            "ts": event.ts_ms,
            "symbol": event.symbol,
            "pside": event.pside,
        }
        if not allow_rotation:
            call_kwargs["allow_rotation"] = False

        if self.publisher_phase_timing:
            record_event_timed = getattr(self.publisher, "_record_event_timed", None)
            if not callable(record_event_timed):
                raise TypeError(
                    "monitor publisher phase timing requires _record_event_timed()"
                )
            result, publisher_timing = record_event_timed(
                kind,
                tags,
                payload,
                **call_kwargs,
            )
            for key in _MONITOR_PUBLISHER_PHASE_TIMING_KEYS:
                timing[key] = max(0, int(publisher_timing.get(key, 0)))
            return result, timing

        result = self.publisher.record_event(
            kind,
            tags,
            payload,
            **call_kwargs,
        )
        return result, timing


class ListEventSink:
    def __init__(self) -> None:
        self.events: list[LiveEvent] = []

    def write(self, event: LiveEvent) -> LiveEvent:
        self.events.append(event)
        return event


_CONSOLE_EVENT_TAGS = {
    EventTypes.BOT_STARTED: "bot",
    EventTypes.BOT_READY: "bot",
    EventTypes.BOT_STARTUP_TIMING: "boot",
    EventTypes.BOT_STOPPING: "bot",
    EventTypes.BOT_SHUTDOWN_STAGE: "shutdown",
    EventTypes.BOT_STOPPED: "bot",
    EventTypes.HEALTH_SUMMARY: "health",
    EventTypes.MARKET_QUOTE_DIAGNOSTIC: "market",
    EventTypes.CYCLE_STARTED: "cycle",
    EventTypes.CYCLE_COMPLETED: "cycle",
    EventTypes.CYCLE_DEGRADED: "cycle",
    EventTypes.RISK_INPUT_STATUS: "risk",
    EventTypes.PLANNING_UNAVAILABLE: "gate",
    EventTypes.OPEN_ORDERS_SNAPSHOT_DELTA: "order",
    EventTypes.FORAGER_SELECTION: "forager",
    EventTypes.RUST_ORCHESTRATOR_RETURNED: "rust",
    EventTypes.ORDER_WAVE_COMPLETED: "execute",
    EventTypes.EXECUTION_CREATE_SUCCEEDED: "order",
    EventTypes.EXECUTION_CREATE_HEALTH: "order",
    EventTypes.EXECUTION_CREATE_FAILED: "order",
    EventTypes.EXECUTION_CREATE_REJECTED: "order",
    EventTypes.EXECUTION_MIN_COST_ATTRIBUTION: "order",
    EventTypes.EXECUTION_CREATE_DEFERRED: "gate",
    EventTypes.EXECUTION_CREATE_SKIPPED: "gate",
    EventTypes.ENTRY_MIN_EFFECTIVE_COST_BLOCKED: "entry",
    EventTypes.EXECUTION_CANCEL_SUCCEEDED: "order",
    EventTypes.EXECUTION_CANCEL_FAILED: "order",
    EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL: "order",
    EventTypes.EXECUTION_AMBIGUOUS: "order",
    EventTypes.EXECUTION_CONFIRMATION_SATISFIED: "execute",
    EventTypes.EXECUTION_CONFIRMATION_TIMEOUT: "execute",
    EventTypes.FILL_INGESTED: "fill",
    EventTypes.FILLS_INGESTED_SUMMARY: "fill",
    EventTypes.POSITION_CHANGED: "pos",
    EventTypes.BALANCE_CHANGED: "balance",
    EventTypes.RESOURCE_MEMORY_SNAPSHOT: "memory",
    EventTypes.EMA_FALLBACK_USED: "ema",
    EventTypes.EMA_UNAVAILABLE: "ema",
    EventTypes.EMA_RMS_READ_FAILED: "ema",
    EventTypes.EMA_RMS_DEGRADED_INPUTS: "ema",
    EventTypes.RISK_MODE_CHANGED: "risk",
    EventTypes.REALIZED_CLOSE_RECOVERY: "risk",
    EventTypes.HSL_TRANSITION: "risk",
    EventTypes.HSL_STATUS: "risk",
    EventTypes.TRAILING_STATUS: "trailing",
    EventTypes.UNSTUCK_STATUS: "unstuck",
    EventTypes.UNSTUCK_SELECTION: "unstuck",
    EventTypes.REALIZED_LOSS_GATE_BLOCKED: "risk",
    EventTypes.SINK_DEGRADED: "logging",
}


def _console_tag(event: LiveEvent) -> str:
    return _CONSOLE_EVENT_TAGS.get(event.event_type, event.event_type)


def _data_int(data: Mapping[str, Any], key: str) -> int | None:
    try:
        value = data.get(key)
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _data_str(data: Mapping[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None or value == "":
        return None
    return str(value)


def _data_float(data: Mapping[str, Any], key: str) -> str | None:
    try:
        value = data.get(key)
        if value is None:
            return None
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return f"{number:.10g}"


def _data_number(data: Mapping[str, Any], key: str) -> float | None:
    try:
        value = data.get(key)
        if value is None:
            return None
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _compact_csv(values: Any, *, limit: int = 4) -> str | None:
    if not isinstance(values, (list, tuple, set)):
        return None
    items = [str(item) for item in values if item is not None and str(item) != ""]
    if not items:
        return None
    shown = items[:limit]
    suffix = f",+{len(items) - len(shown)}" if len(items) > len(shown) else ""
    return ",".join(shown) + suffix


def _count_pair(data: Mapping[str, Any], done_key: str, planned_key: str) -> str | None:
    done = _data_int(data, done_key)
    planned = _data_int(data, planned_key)
    if done is None and planned is None:
        return None
    if planned is None:
        return str(done or 0)
    return f"{done or 0}/{planned}"


def _console_order_wave_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    if event.order_wave_id:
        parts.append(f"wave={event.order_wave_id}")
    cancel = _count_pair(data, "cancel_posted", "planned_cancel")
    create = _count_pair(data, "create_posted", "planned_create")
    if cancel is not None:
        parts.append(f"cancel={cancel}")
    if create is not None:
        parts.append(f"create={create}")
    for key in ("deferred_create", "skipped_create", "skipped_cancel"):
        value = _data_int(data, key)
        if value:
            parts.append(f"{key}={value}")
    counts = data.get("filter_counts")
    if isinstance(counts, Mapping):
        for reason, label in (
            (ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED, "rcad"),
            (ReasonCodes.BATCH_CAPACITY, "batch_cap"),
            (ReasonCodes.ACCOUNT_CANCEL_FIRST_BARRIER, "cancel_first"),
            (ReasonCodes.STATE_CHANGE_DETECTED, "state_chg"),
            (ReasonCodes.WRITE_CONFIRMATION_PENDING, "write_confirm"),
        ):
            count = _data_int(counts, reason)
            if count:
                parts.append(f"{label}={count}")
    elapsed = _data_int(data, "elapsed_ms")
    if elapsed is not None:
        parts.append(f"elapsed={elapsed}ms")
    symbols = _compact_csv(data.get("symbols"), limit=2)
    if symbols and len(" ".join(parts)) + len(symbols) <= 220:
        parts.append(f"symbols={symbols}")
    return parts


def _console_order_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    if event.event_type == EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL:
        parts.append("confirmation=full_account_required")
    if event.order_wave_id:
        parts.append(f"wave={event.order_wave_id}")
    if event.side:
        parts.append(f"side={event.side}")
    order_type = _data_str(data, "order_type")
    if order_type:
        parts.append(f"type={order_type}")
    qty = _data_float(data, "qty")
    price = _data_float(data, "price")
    if qty:
        parts.append(f"qty={qty}")
    if price:
        parts.append(f"price={price}")
    if data.get("reduce_only") is True:
        parts.append("reduce_only=true")
    result_status = _data_str(data, "result_status")
    if result_status:
        parts.append(f"exchange_status={result_status}")
    order_id = _data_str(data, "result_order_id_short") or _data_str(
        data, "order_id_short"
    )
    if order_id:
        parts.append(f"order_id={order_id}")
    client_id = _data_str(data, "result_client_order_id_short") or _data_str(
        data, "client_order_id_short"
    )
    if client_id:
        parts.append(f"client_id={client_id}")
    error_type = _data_str(data, "error_type")
    if error_type:
        parts.append(f"error_type={error_type}")
    retry_delay = _data_float(data, "retry_delay_seconds")
    if retry_delay is not None:
        parts.append(f"retry_delay={retry_delay}s")
    for key in ("error_status", "error_code", "error_label", "error_reason"):
        value = _data_str(data, key)
        if value:
            if key == "error_reason" and len(value) > 96:
                value = f"{value[:93]}..."
            parts.append(f"{key.removeprefix('error_')}={value}")
    return parts


def _console_create_filter_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    if event.order_wave_id:
        parts.append(f"wave={event.order_wave_id}")
    count = _data_int(data, "order_count")
    if count is not None:
        parts.append(f"orders={count}")
    symbols = _compact_csv(data.get("symbols"), limit=4)
    if symbols:
        parts.append(f"symbols={symbols}")
    if event.reason_code == ReasonCodes.EXCHANGE_MARGIN_RETRY:
        position_side = _data_str(data, "position_side")
        if position_side:
            parts.append(f"pside={position_side}")
        retry_remaining = _data_number(data, "retry_remaining_seconds")
        if retry_remaining is not None:
            parts.append(f"retry_remaining={retry_remaining:.3g}s")
    raw_balance = _data_number(data, "raw_balance")
    quote = _data_str(data, "quote")
    if raw_balance is not None:
        suffix = f" {quote}" if quote else ""
        parts.append(f"balance={raw_balance:g}{suffix}")
    balance_threshold = _data_number(data, "balance_threshold")
    if balance_threshold is not None:
        suffix = f" {quote}" if quote else ""
        parts.append(f"threshold={balance_threshold:g}{suffix}")
    allowed_cancel = _data_int(data, "allowed_cancel")
    if allowed_cancel is not None:
        parts.append(f"allow_cancel={allowed_cancel}")
    allowed_protective_create = _data_int(data, "allowed_protective_create")
    if allowed_protective_create is not None:
        parts.append(f"allow_protective_create={allowed_protective_create}")
    error_type = _data_str(data, "error_type")
    if error_type:
        parts.append(f"error_type={error_type[:64]}")
    return parts


_PRE_CREATE_SKIP_CONSOLE_RECORD_LIMIT = 188
_PRE_CREATE_SKIP_REASON_CODES = {
    ReasonCodes.PRE_CREATE_MARKET_SNAPSHOT_UNAVAILABLE,
    ReasonCodes.PRE_CREATE_PLANNING_SNAPSHOT_INVALID,
}

_MARKET_SNAPSHOT_DIAGNOSTIC_CONSOLE_RECORD_LIMIT = 188


def _bounded_pre_create_skip_console_token(value: object, *, limit: int) -> str:
    cleaned = _format_console_label(value)
    token = "".join(
        (
            char
            if char.isascii()
            and char.isprintable()
            and not char.isspace()
            and char not in {",", "=", "|", "[", "]"}
            else "_"
        )
        for char in cleaned
    )
    return token[:limit] or "-"


def _format_pre_create_skip_console(event: LiveEvent) -> str:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts = ["[gate]", "skipped"]
    if event.cycle_id:
        parts.append(
            "cycle=" + _bounded_pre_create_skip_console_token(event.cycle_id, limit=32)
        )
    order_count = _data_int(data, "order_count")
    if order_count is not None:
        parts.append(f"orders={min(999_999_999, max(0, order_count))}")
    raw_symbols = data.get("symbols")
    if isinstance(raw_symbols, (list, tuple, set)):
        symbols = [
            _bounded_pre_create_skip_console_token(
                _format_position_console_coin(symbol), limit=8
            )
            for symbol in list(raw_symbols)[:2]
        ]
        if symbols:
            omitted = min(999, max(0, len(raw_symbols) - len(symbols)))
            suffix = f",+{omitted}" if omitted else ""
            parts.append("symbols=" + ",".join(symbols) + suffix)
    error_type = _data_str(data, "error_type")
    if error_type:
        parts.append(
            "error_type=" + _bounded_pre_create_skip_console_token(error_type, limit=24)
        )
    if event.reason_code:
        parts.append(
            "reason="
            + _bounded_pre_create_skip_console_token(event.reason_code, limit=48)
        )
    stage_message = {
        "planning_snapshot": "planning snapshot invalid before create",
        "market_snapshot_refresh": "pre-create market snapshot refresh failed",
        "market_snapshot_validation": "pre-create market snapshots are stale",
    }.get(_data_str(data, "stage"))
    if stage_message:
        candidate = " ".join((*parts, stage_message))
        if len(candidate) <= _PRE_CREATE_SKIP_CONSOLE_RECORD_LIMIT:
            parts.append(stage_message)
    return " ".join(parts)[:_PRE_CREATE_SKIP_CONSOLE_RECORD_LIMIT]


def format_market_snapshot_diagnostic_console(
    *,
    context: object,
    error_type: object,
    status: object = "skipped",
    reason_code: object = ReasonCodes.MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED,
    cycle_id: object = None,
) -> str:
    """Project a bounded market-snapshot diagnostic without exception text."""
    parts = ["[market]"]
    safe_status = _bounded_pre_create_skip_console_token(status, limit=16)
    if safe_status:
        parts.append(safe_status)
    if cycle_id:
        parts.append(
            "cycle=" + _bounded_pre_create_skip_console_token(cycle_id, limit=32)
        )
    parts.append("context=" + _bounded_pre_create_skip_console_token(context, limit=32))
    parts.append(
        "error_type=" + _bounded_pre_create_skip_console_token(error_type, limit=24)
    )
    parts.append(
        "reason=" + _bounded_pre_create_skip_console_token(reason_code, limit=64)
    )
    return " ".join(parts)[:_MARKET_SNAPSHOT_DIAGNOSTIC_CONSOLE_RECORD_LIMIT]


_ALLOWED_HIP3_QUOTE_REFERENCE_FIELDS = ("midPx", "markPx", "oraclePx")
_ALLOWED_MIN_COST_ATTRIBUTIONS = frozenset(
    {"explicit_asset_tag", "single_untagged_order"}
)


def format_market_quote_diagnostic_console(
    *,
    symbol: object = None,
    status: object = "skipped",
    reason_code: object = None,
    venue: object = "hyperliquid",
    skipped_fields: object = None,
    selected_field: object = None,
    cycle_id: object = None,
) -> str:
    """Project a bounded market-quote diagnostic without raw exchange payloads."""
    safe_venue = _bounded_pre_create_skip_console_token(venue, limit=24)
    headline = (
        "HIP-3 invalid reference skipped"
        if str(status or "").lower() == "degraded"
        else "HIP-3 quote rejected"
    )
    parts = [f"[market] {safe_venue} {headline} |"]
    if cycle_id:
        parts.append(
            "cycle=" + _bounded_pre_create_skip_console_token(cycle_id, limit=32)
        )
    parts.append("symbol=" + _bounded_pre_create_skip_console_token(symbol, limit=48))
    if isinstance(skipped_fields, (list, tuple)):
        safe_skipped = [
            field
            for field in skipped_fields
            if field in _ALLOWED_HIP3_QUOTE_REFERENCE_FIELDS
        ]
        if safe_skipped:
            parts.append("skipped_fields=" + ",".join(safe_skipped))
    if selected_field in _ALLOWED_HIP3_QUOTE_REFERENCE_FIELDS:
        parts.append(f"selected_field={selected_field}")
    parts.append(
        "reason=" + _bounded_pre_create_skip_console_token(reason_code, limit=64)
    )
    return " ".join(parts)[:_MARKET_SNAPSHOT_DIAGNOSTIC_CONSOLE_RECORD_LIMIT]


def format_min_cost_attribution_console(
    *,
    status: object,
    reason_code: object,
    symbol: object = None,
    attribution: object = None,
    old_min_cost: object = None,
    new_min_cost: object = None,
    expected_asset_id: object = None,
    reported_asset_id: object = None,
    status_count: object = None,
    cycle_id: object = None,
) -> str:
    """Project a bounded minimum-cost attribution diagnostic without raw error text."""
    adjusted = (
        str(reason_code or "") == ReasonCodes.EXCHANGE_MIN_COST_ADJUSTED
        or str(status or "").lower() == "succeeded"
    )
    if adjusted:
        parts = ["[order] increased exchange minimum cost |"]
        if cycle_id:
            parts.append(
                "cycle=" + _bounded_pre_create_skip_console_token(cycle_id, limit=32)
            )
        parts.append(
            "symbol=" + _bounded_pre_create_skip_console_token(symbol, limit=48)
        )
        if (
            isinstance(old_min_cost, (int, float))
            and not isinstance(old_min_cost, bool)
            and math.isfinite(old_min_cost)
        ):
            parts.append(f"old={float(old_min_cost):g}")
        if (
            isinstance(new_min_cost, (int, float))
            and not isinstance(new_min_cost, bool)
            and math.isfinite(new_min_cost)
        ):
            parts.append(f"new={float(new_min_cost):g}")
        if attribution in _ALLOWED_MIN_COST_ATTRIBUTIONS:
            parts.append(f"attribution={attribution}")
        if (
            isinstance(reported_asset_id, int)
            and not isinstance(reported_asset_id, bool)
            and reported_asset_id >= 0
        ):
            parts.append(f"reported_asset_id={reported_asset_id}")
        return " ".join(parts)[:_MARKET_SNAPSHOT_DIAGNOSTIC_CONSOLE_RECORD_LIMIT]

    parts = ["[order] ignoring minimum-cost rejection |"]
    if cycle_id:
        parts.append(
            "cycle=" + _bounded_pre_create_skip_console_token(cycle_id, limit=32)
        )
    if symbol is not None:
        parts.append(
            "symbol=" + _bounded_pre_create_skip_console_token(symbol, limit=48)
        )
    if (
        isinstance(expected_asset_id, int)
        and not isinstance(expected_asset_id, bool)
        and expected_asset_id >= 0
    ):
        parts.append(f"expected_asset_id={expected_asset_id}")
    if (
        isinstance(reported_asset_id, int)
        and not isinstance(reported_asset_id, bool)
        and reported_asset_id >= 0
    ):
        parts.append(f"reported_asset_id={reported_asset_id}")
    if (
        isinstance(status_count, int)
        and not isinstance(status_count, bool)
        and status_count >= 0
    ):
        parts.append(f"status_count={status_count}")
    parts.append(
        "reason=" + _bounded_pre_create_skip_console_token(reason_code, limit=64)
    )
    return " ".join(parts)[:_MARKET_SNAPSHOT_DIAGNOSTIC_CONSOLE_RECORD_LIMIT]


def _console_min_effective_cost_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    action = _data_str(data, "action")
    if action:
        parts.append(f"action={action}")
    wanted = _data_float(data, "projected_initial_cost")
    required = _data_float(data, "effective_min_cost")
    if wanted and required:
        parts.append(f"notional={wanted}/{required}")
    else:
        if wanted:
            parts.append(f"wanted={wanted}")
        if required:
            parts.append(f"required={required}")
    effective_limit = _data_number(data, "effective_limit")
    if effective_limit is not None:
        parts.append(f"effective_limit={effective_limit * 100.0:.4f}%")
    entry_qty_fraction = _data_number(data, "entry_initial_qty_fraction")
    if entry_qty_fraction is not None:
        parts.append(f"initial_qty={entry_qty_fraction * 100.0:.4f}%")
    return parts


def _console_realized_loss_gate_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    order_type = _data_str(data, "order_type")
    if order_type:
        parts.append(f"type={order_type}")
    qty = _data_float(data, "qty")
    price = _data_float(data, "price")
    if qty:
        parts.append(f"qty={qty}")
    if price:
        parts.append(f"price={price}")
    projected_pnl = _data_float(data, "projected_pnl")
    if projected_pnl:
        parts.append(f"projected_pnl={projected_pnl}")
    projected_balance = _data_float(data, "projected_balance_after")
    if projected_balance:
        parts.append(f"projected_balance={projected_balance}")
    balance_floor = _data_float(data, "balance_floor")
    if balance_floor:
        parts.append(f"floor={balance_floor}")
    enabled = data.get("loss_gate_enabled")
    if type(enabled) is bool:
        parts.append(f"enabled={str(enabled).lower()}")
    max_loss = _data_number(data, "loss_gate_max_drawdown_fraction")
    if max_loss is not None:
        parts.append(f"max_loss={max_loss * 100.0:.4f}%")
    return parts


def _console_confirmation_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    if event.order_wave_id:
        parts.append(f"wave={event.order_wave_id}")
    surfaces = _compact_csv(data.get("fresh_surfaces"), limit=4)
    if surfaces:
        parts.append(f"fresh={surfaces}")
    pending = _compact_csv(data.get("pending_surfaces"), limit=4)
    if pending:
        parts.append(f"pending={pending}")
    elapsed = _data_int(data, "elapsed_ms")
    timeout = _data_int(data, "timeout_ms")
    if elapsed is not None:
        parts.append(f"elapsed={elapsed}ms")
    if timeout is not None:
        parts.append(f"timeout={timeout}ms")
    return parts


def _console_rust_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    elapsed = _data_int(data, "elapsed_ms")
    order_count = _data_int(data, "order_count")
    if order_count is not None:
        parts.append(f"orders={order_count}")
    if elapsed is not None:
        parts.append(f"elapsed={elapsed}ms")
    error_type = _data_str(data, "error_type")
    if error_type:
        parts.append(f"error_type={error_type}")
    missing_symbol = _data_str(data, "missing_ema_symbol")
    if missing_symbol:
        parts.append(f"symbol={missing_symbol}")
    action = _data_str(data, "action")
    if action:
        parts.append(f"action={action}")
    return parts


def _format_fill_console_timestamp(value: object) -> str | None:
    try:
        timestamp = int(value)
    except (TypeError, ValueError):
        return None
    if timestamp <= 0:
        return None
    try:
        return datetime.fromtimestamp(timestamp / 1000.0, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    except (OverflowError, OSError, ValueError):
        return None


def _format_console_fill_ingested(event: LiveEvent) -> str:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts = ["[fill]"]
    timestamp = _format_fill_console_timestamp(data.get("timestamp"))
    if timestamp:
        parts.append(timestamp)
    parts.append(_format_position_console_coin(event.symbol))
    parts.append(_format_console_label(event.pside))
    order_type = _format_console_label(_data_str(data, "pb_order_type"))
    parts.append(order_type)

    qty = _data_number(data, "qty")
    signed_qty = qty
    if qty is not None and str(event.side or "").lower() == "sell":
        signed_qty = -abs(qty)
    elif qty is not None and str(event.side or "").lower() == "buy":
        signed_qty = abs(qty)
    qty_rendered = _format_console_number(signed_qty)
    if signed_qty is not None and str(event.side or "").lower() == "buy":
        qty_rendered = f"+{qty_rendered}"
    parts.append(qty_rendered)
    parts.extend(("@", _format_console_number(_data_number(data, "price"))))

    is_close = "close" in str(_data_str(data, "pb_order_type") or "").lower()
    pnl = _data_number(data, "pnl")
    pnl_status = str(_data_str(data, "pnl_status") or "complete").lower()
    if is_close or (pnl is not None and pnl != 0.0):
        if pnl_status == "pending":
            parts.append(", pnl=pending")
        elif pnl is not None:
            pnl_rendered = _format_console_number(pnl)
            pnl_sign = "+" if pnl >= 0.0 else ""
            parts.append(f", pnl={pnl_sign}{pnl_rendered} USDT")
    fee = _data_number(data, "fee")
    if fee is not None and fee != 0.0:
        parts.append(f", fee={_format_console_number(fee)} USDT")
    if order_type == "unknown":
        client_id = _data_str(data, "client_order_id_short")
        if client_id:
            parts.append(f"(coid={_format_console_label(client_id)})")
    fill_id_hash = _data_str(data, "fill_id_hash")
    if fill_id_hash:
        parts.append(f"id={fill_id_hash[:12]}")
    return " ".join(parts).replace(" ,", ",")


def _format_console_fills_ingested_summary(event: LiveEvent) -> str:
    data = event.data if isinstance(event.data, Mapping) else {}
    count = _data_int(data, "count")
    total_pnl = _data_number(data, "known_net_realized_pnl")
    known_pnl_count = _data_int(data, "known_pnl_count")
    pending_pnl_count = _data_int(data, "pending_pnl_count")
    count_label = "-" if count is None else str(count)
    if known_pnl_count == 0:
        message = f"[fill] {count_label} fills, pnl=-"
    else:
        pnl_label = "-" if total_pnl is None else _format_console_number(total_pnl)
        pnl_sign = "+" if total_pnl is not None and total_pnl >= 0.0 else ""
        message = f"[fill] {count_label} fills, pnl={pnl_sign}{pnl_label} USDT"
    if known_pnl_count is not None:
        message += f", pnl_known={known_pnl_count}"
    if pending_pnl_count:
        message += f", pnl_pending={pending_pnl_count}"
    return message


def _format_console_number(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    if value == 0.0:
        return "0"
    return f"{value:.10g}"


def _format_balance_console_delta(value: float | None) -> str:
    rendered = _format_console_number(value)
    if value is not None and math.isfinite(value) and value > 0.0:
        return f"+{rendered}"
    return rendered


def _format_balance_console_transition(
    previous: float | None, current: float | None, delta: float | None
) -> str:
    if (
        previous is None
        or current is None
        or not math.isfinite(previous)
        or not math.isfinite(current)
    ):
        return "unavailable"
    return (
        f"{_format_console_number(previous)} -> {_format_console_number(current)} "
        f"({_format_balance_console_delta(delta)})"
    )


def _format_position_console_percentage(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    percentage = value * 100.0
    if not math.isfinite(percentage):
        return "-"
    if percentage == 0.0:
        percentage = 0.0
    return f"{percentage:.4f}%"


def format_entry_distance_percent(value: float | None) -> str:
    if not isinstance(value, (int, float)):
        return "-"
    percentage = value * 100.0
    if not math.isfinite(percentage):
        return "-"
    if percentage == 0.0:
        return "0.00%"
    return f"{percentage:+.2f}%"


def _format_console_label(value: object) -> str:
    text = _ANSI_ESCAPE_RE.sub("", str(value or ""))
    text = _CONTROL_CHARACTER_RE.sub(" ", text)
    return " ".join(text.split()) or "-"


def _format_position_console_coin(symbol: object) -> str:
    coin = str(symbol or "").partition("/")[0]
    if "1000" in coin:
        start = coin.find("1000")
        end = start + 1
        while end < len(coin) and coin[end] == "0":
            end += 1
        coin = coin[:start] + coin[end:]
    if coin.startswith("k") and coin[1:].isupper():
        coin = coin[1:]
    return _format_console_label(coin)


def _format_console_position_changed(event: LiveEvent) -> str:
    data = event.data if isinstance(event.data, Mapping) else {}
    action = _format_console_label(_data_str(data, "action"))
    coin = _format_position_console_coin(event.symbol)
    pside = _format_console_label(event.pside)
    old_leg = (
        f"{_format_console_number(_data_number(data, 'old_size'))} @ "
        f"{_format_console_number(_data_number(data, 'old_price'))}"
    )
    new_leg = (
        f"{_format_console_number(_data_number(data, 'new_size'))} @ "
        f"{_format_console_number(_data_number(data, 'new_price'))}"
    )
    metrics = " ".join(
        (
            "WE="
            f"{_format_position_console_percentage(_data_number(data, 'wallet_exposure'))}",
            "WEL="
            f"{_format_position_console_percentage(_data_number(data, 'wel_ratio'))}",
            "eWEL="
            f"{_format_position_console_percentage(_data_number(data, 'wele_ratio'))}",
            "TWEL="
            f"{_format_position_console_percentage(_data_number(data, 'twel_ratio'))}",
            "uPnL=" f"{_format_console_number(_data_number(data, 'upnl'))}",
        )
    )
    entry_distance = format_entry_distance_percent(
        _data_number(data, "signed_entry_distance_fraction")
    )
    if entry_distance != "-":
        metrics += f" entry_dist={entry_distance}"
    return (
        f"[pos] {action:>7} {coin:<10} {pside:<5} {old_leg:<22} "
        f"-> {new_leg:<22} | {metrics}"
    )


def _format_console_balance_changed(event: LiveEvent) -> str:
    data = event.data if isinstance(event.data, Mapping) else {}
    raw_transition = _format_balance_console_transition(
        _data_number(data, "previous_balance_raw"),
        _data_number(data, "balance_raw"),
        _data_number(data, "balance_raw_delta"),
    )
    snapped_transition = _format_balance_console_transition(
        _data_number(data, "previous_balance_snapped"),
        _data_number(data, "balance_snapped"),
        _data_number(data, "balance_snapped_delta"),
    )
    equity = _format_console_number(_data_number(data, "equity"))
    source = _format_console_label(_data_str(data, "source"))
    rendered = (
        f"[balance] {'raw':<5}{raw_transition} | "
        f"{'snap':<5}{snapped_transition} | "
        f"equity={equity} source={source}"
    )
    if data.get("initial_snapshot") is True:
        rendered = (
            f"[balance] initial raw={_format_console_number(_data_number(data, 'balance_raw'))} | "
            f"snap={_format_console_number(_data_number(data, 'balance_snapped'))} | "
            f"equity={equity} source={source}"
        )
    if data.get("equity_estimated") is True:
        rendered += (
            " estimate"
            f" valuation={_format_console_label(_data_str(data, 'equity_valuation_source'))}"
            f" observed_age_ms={_data_int(data, 'equity_observation_age_ms')}"
        )
    reason = _data_str(data, "equity_unavailable_reason")
    if reason:
        rendered += f" equity_reason={_format_console_label(reason)}"
    sample = format_balance_composition_sample(data.get("balance_composition"))
    return f"{rendered} assets={sample}" if sample else rendered


def _format_startup_inactive_reason(reason: str, side_data: Mapping[str, Any]) -> str:
    if reason == "max_positions_zero":
        return "max_positions=0"
    if reason == "max_positions_non_positive":
        max_positions = _data_int(side_data, "max_positions")
        return (
            f"max_positions={max_positions}"
            if max_positions is not None
            else "max_positions<=0"
        )
    if reason == "max_positions_non_finite":
        return "max_positions=non-finite"
    if reason == "twel_zero":
        return "TWEL=0%"
    if reason == "twel_non_positive":
        twel = _data_number(side_data, "total_wallet_exposure_limit_ratio")
        return f"TWEL={twel:.0%}" if twel is not None and math.isfinite(twel) else "TWEL<=0%"
    if reason == "twel_non_finite":
        return "TWEL=non-finite"
    return _format_console_label(reason)


def format_startup_side_activity_summary(side_activity: Mapping[str, Any]) -> str | None:
    """Format a bounded startup side-activity observation for console/text projection."""
    sides = side_activity.get("sides")
    if not isinstance(sides, Mapping):
        return None
    parts = []
    for side, title in (("long", "Long"), ("short", "Short")):
        entry = sides.get(side)
        if not isinstance(entry, Mapping):
            return None
        enabled = entry.get("enabled")
        active = entry.get("active")
        if type(enabled) is not bool or type(active) is not bool:
            return None
        if not enabled:
            parts.append(f"{title}: disabled")
        elif active:
            parts.append(f"{title}: enabled")
        else:
            raw_reasons = entry.get("inactive_reasons")
            reasons = [
                _format_startup_inactive_reason(str(reason), entry)
                for reason in (
                    raw_reasons if isinstance(raw_reasons, (list, tuple)) else ()
                )
                if str(reason) != "side_disabled"
            ]
            if reasons:
                parts.append(f"{title}: enabled (inactive: {', '.join(reasons)})")
            else:
                parts.append(f"{title}: enabled (inactive)")
    return "; ".join(parts)


def format_bot_started_console(data: Mapping[str, Any]) -> str:
    """Project `bot.started` with optional bounded side-activity summary."""
    side_activity = data.get("side_activity")
    if not isinstance(side_activity, Mapping):
        return "[bot] started"
    summary = format_startup_side_activity_summary(side_activity)
    if not summary:
        return "[bot] started"
    rendered = f"[bot] started | {summary}"
    if side_activity.get("entries_active") is False:
        rendered += "; entries disabled on both sides; held-position management follows configured modes"
    return rendered


def format_memory_snapshot_console(data: Mapping[str, Any]) -> str:
    """Project a bounded memory snapshot without retaining diagnostic samples."""
    rss_bytes = _data_int(data, "rss_bytes")
    delta_pct = _data_number(data, "rss_delta_percent")
    cache = data.get("cache") if isinstance(data.get("cache"), Mapping) else {}
    timeframe_cache = (
        data.get("timeframe_cache")
        if isinstance(data.get("timeframe_cache"), Mapping)
        else {}
    )
    tasks = data.get("tasks") if isinstance(data.get("tasks"), Mapping) else {}

    parts = ["[memory]"]
    if rss_bytes is not None:
        parts.append(f"rss={rss_bytes / 1024.0 / 1024.0:.1f}MiB")
    if delta_pct is not None and math.isfinite(delta_pct):
        parts.append(f"delta={delta_pct:+.1f}%")
    cache_bytes = _data_int(cache, "bytes")
    cache_symbols = _data_int(cache, "symbols")
    if cache_bytes is not None:
        cache_part = f"cache={cache_bytes / 1024.0 / 1024.0:.1f}MiB"
        if cache_symbols is not None:
            cache_part += f"/{cache_symbols}sym"
        parts.append(cache_part)
    tf_bytes = _data_int(timeframe_cache, "bytes")
    tf_ranges = _data_int(timeframe_cache, "ranges")
    if tf_bytes is not None:
        tf_part = f"tf={tf_bytes / 1024.0 / 1024.0:.1f}MiB"
        if tf_ranges is not None:
            tf_part += f"/{tf_ranges}rng"
        parts.append(tf_part)
    total_tasks = _data_int(tasks, "total")
    pending_tasks = _data_int(tasks, "pending")
    if total_tasks is not None:
        task_part = f"tasks={total_tasks}"
        if pending_tasks is not None:
            task_part += f"/{pending_tasks}"
        parts.append(task_part)
    return " ".join(parts)[:240]


def _console_risk_mode_changed_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    source = _data_str(data, "source")
    if source:
        parts.append(f"source={source}")
    action = _data_str(data, "action")
    if action:
        parts.append(f"action={action}")
    previous = _data_str(data, "previous_mode")
    mode = _data_str(data, "mode")
    if previous and mode:
        parts.append(f"mode={previous}->{mode}")
    elif mode:
        parts.append(f"mode={mode}")
    symbols = data.get("symbols")
    if isinstance(symbols, Mapping):
        count = _data_int(symbols, "count")
        sample = _compact_csv(symbols.get("sample"), limit=4)
        if count is not None:
            bit = f"symbols={count}"
            if sample:
                bit += f":{sample}"
            parts.append(bit)
    prev_counts = data.get("previous_mode_counts")
    if isinstance(prev_counts, Mapping) and prev_counts:
        parts.append(
            "previous_counts="
            + ",".join(f"{key}:{prev_counts[key]}" for key in sorted(prev_counts))
        )
    mode_counts = data.get("mode_counts")
    if isinstance(mode_counts, Mapping) and mode_counts:
        parts.append(
            "mode_counts="
            + ",".join(f"{key}:{mode_counts[key]}" for key in sorted(mode_counts))
        )
    return parts


def _console_hsl_transition_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    signal_mode = _data_str(data, "signal_mode")
    if signal_mode:
        parts.append(f"mode={signal_mode}")
    previous = _data_str(data, "previous_tier")
    tier = _data_str(data, "tier")
    if previous and tier:
        parts.append(f"tier={previous}->{tier}")
    elif tier:
        parts.append(f"tier={tier}")
    for label, key in (
        ("dist_to_red", "dist_to_red"),
        ("drawdown_score", "drawdown_score"),
        ("drawdown_threshold_fraction", "drawdown_threshold_fraction"),
    ):
        value = _format_console_ratio(_data_float(data, key))
        if value is not None:
            parts.append(f"{label}={value}")
    timestamp_ms = _data_int(data, "timestamp_ms")
    if timestamp_ms is not None:
        parts.append(f"ts={timestamp_ms}")
    return parts


def _console_forager_selection_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    selected = _data_int(data, "selected_count")
    candidate = _data_int(data, "candidate_count")
    eligible = _data_int(data, "eligible_count")
    if selected is not None and candidate is not None:
        if eligible is not None and eligible != candidate:
            parts.append(f"selected={selected}/{eligible}/{candidate}")
        else:
            parts.append(f"selected={selected}/{candidate}")
    elif selected is not None:
        parts.append(f"selected={selected}")
    slots_to_fill = _data_int(data, "slots_to_fill")
    max_positions = _data_int(data, "max_n_positions")
    if slots_to_fill is not None:
        if max_positions is not None:
            parts.append(f"slots={slots_to_fill}/{max_positions}")
        else:
            parts.append(f"slots={slots_to_fill}")
    unavailable = _data_int(data, "feature_unavailable_count")
    if unavailable:
        parts.append(f"unavailable={unavailable}")
    dropped = _data_int(data, "volatility_dropped_count")
    if dropped:
        parts.append(f"volatility_dropped={dropped}")
    selected_symbols = _compact_csv(data.get("selected_symbols"), limit=4)
    if selected_symbols:
        parts.append(f"symbols={selected_symbols}")
    incumbent_symbols = _compact_csv(data.get("incumbent_symbols"), limit=4)
    if incumbent_symbols:
        parts.append(f"incumbents={incumbent_symbols}")
    max_age_ms = _data_int(data, "max_age_ms")
    if max_age_ms is not None:
        parts.append(f"max_age={max_age_ms / 1000.0:.0f}s")
    fetch_budget = _data_int(data, "fetch_budget")
    if fetch_budget is not None:
        parts.append(f"fetch_budget={fetch_budget}")
    hysteresis_events = _data_int(data, "hysteresis_event_count")
    if hysteresis_events:
        parts.append(f"hysteresis_events={hysteresis_events}")
    if event.reason_code == ReasonCodes.NO_ENTRIES_WITH_FREE_SLOTS:
        stall_ms = _data_int(data, "entry_stall_ms")
        if stall_ms is not None:
            parts.append(f"no_entry_for={stall_ms / 60_000:.1f}m")
    persistent = data.get("persistent_exclusions")
    if isinstance(persistent, list) and persistent:
        sample = ",".join(
            ":".join(str(row.get(key, "-"))[:32] for key in ("symbol", "feature", "reason"))
            for row in persistent[:3] if isinstance(row, Mapping)
        )
        parts.append(f"excluded={sample}")
    source = _data_str(data, "source")
    if source:
        parts.append(f"source={source}")
    return parts


def _console_health_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    if event.reason_code == ReasonCodes.EXECUTION_LOOP_ERROR_BURST:
        count = _data_int(data, "count")
        window = _data_int(data, "window_s")
        if count is not None:
            if window is not None:
                parts.append(f"errors={count}/{window}s")
            else:
                parts.append(f"errors={count}")
        endpoints = data.get("top_endpoints")
        if isinstance(endpoints, list):
            shown = []
            for item in endpoints[:3]:
                if not isinstance(item, Mapping):
                    continue
                endpoint = _data_str(item, "endpoint")
                endpoint_count = _data_int(item, "count")
                if endpoint and endpoint_count is not None:
                    shown.append(f"{endpoint}:{endpoint_count}")
            if shown:
                parts.append("top=" + ",".join(shown))
        latest_type = _data_str(data, "latest_error_type")
        if latest_type:
            parts.append(f"latest={latest_type}")
        latest_status = _data_str(data, "latest_status")
        if latest_status:
            parts.append(f"status={latest_status}")
        latest_code = _data_str(data, "latest_code")
        if latest_code:
            parts.append(f"code={latest_code}")
        return parts

    uptime_ms = _data_int(data, "uptime_ms")
    if uptime_ms is not None:
        parts.append(f"uptime={uptime_ms // 1000}s")
    loop_ms = _data_int(data, "last_loop_duration_ms")
    if loop_ms is not None:
        parts.append(f"loop={loop_ms / 1000.0:.1f}s")
    summary_lag_ms = _data_int(data, "health_summary_lag_ms")
    if summary_lag_ms:
        parts.append(f"health_lag={summary_lag_ms / 1000.0:.1f}s")
    long_count = _data_int(data, "positions_long")
    short_count = _data_int(data, "positions_short")
    if long_count is not None or short_count is not None:
        parts.append(f"positions={long_count or 0}L/{short_count or 0}S")
    balance = _data_float(data, "balance_raw")
    if balance:
        parts.append(f"balance={balance}")
    equity = _data_float(data, "equity")
    if equity:
        parts.append(f"equity={equity}")
    placed = _data_int(data, "orders_placed")
    cancelled = _data_int(data, "orders_cancelled")
    if placed is not None or cancelled is not None:
        parts.append(f"orders=+{placed or 0}/-{cancelled or 0}")
    fills = _data_int(data, "fills")
    if fills is not None:
        fill_part = f"fills={fills}"
        pnl = _data_float(data, "pnl")
        if pnl and fills:
            fill_part += f":pnl={pnl}"
        parts.append(fill_part)
    errors = _data_int(data, "errors_last_hour")
    if errors is not None:
        parts.append(f"errors={errors}/h")
    ws = _data_int(data, "ws_reconnects")
    if ws:
        parts.append(f"ws_reconnects_total={ws}")
    rate_limits = _data_int(data, "rate_limits")
    if rate_limits:
        parts.append(f"rate_limits={rate_limits}")
    rss_bytes = _data_int(data, "rss_bytes")
    if rss_bytes is not None:
        parts.append(f"rss={rss_bytes / 1024.0 / 1024.0:.1f}MiB")
    queue_depth = _data_int(data, "event_queue_depth")
    if queue_depth:
        queue_max = _data_int(data, "event_queue_maxsize")
        if queue_max:
            parts.append(f"event_q={queue_depth}/{queue_max}")
        else:
            parts.append(f"event_q={queue_depth}")
    dropped = _data_int(data, "event_dropped_total")
    if dropped:
        parts.append(f"event_dropped={dropped}")
    sink_errors = _data_int(data, "event_sink_error_total")
    if sink_errors:
        parts.append(f"sink_errors={sink_errors}")
    if data.get("event_pipeline_worker_alive") is False:
        parts.append("event_worker=dead")
    return parts


def split_health_console(message: str, prefix: str = "[health]") -> list[str]:
    parts, line = [], prefix
    for word in message.removeprefix(prefix + ' ').split():
        word = word[:max(1, 170 - len(prefix) - 1)]
        if len(line) + len(word) + 1 > 170:
            parts.append(line)
            line = prefix
        line += " " + word
    parts.append(line)
    return parts


def format_periodic_health_summary(data: Mapping[str, Any]) -> str:
    """Render the bounded operator projection for a periodic health summary."""
    progress = data.get("ordinary_progress")
    progress = progress if isinstance(progress, Mapping) else {}
    accepted_age = _data_number(progress, "last_accepted_age_ms")
    ack_age = _data_number(data, "last_order_ack_age_ms")
    long_count = _data_int(data, "positions_long")
    short_count = _data_int(data, "positions_short")
    parts = [
        f"last_accepted_plan={accepted_age / 1000.:.1f}s" if accepted_age is not None else "last_accepted_plan=?",
        f"last_order_ack={ack_age / 1000.:.1f}s" if ack_age is not None else "last_order_ack=?",
        f"pos={long_count or 0}L/{short_count or 0}S",
    ]
    for key, label in (("open_order_count", "orders"), ("ws_reconnects", "ws_reconn"), ("rate_limits", "rl")):
        value = _data_int(data, key)
        if value or (value == 0 and label == "orders"):
            parts.append(f"{label}={value}")
    for key, label, minimum in (
        ("last_loop_duration_ms", "loop", 0), ("account_age_ms", "acct_age", 0),
        ("health_summary_lag_ms", "summary_late", 1000), ("event_queue_wait_ms_max", "ev_stall", 1000),
    ):
        value = _data_int(data, key)
        if value is not None and value >= minimum:
            parts.append(f"{label}={value / 1000:.1f}s")
        elif key == "account_age_ms" and key in data and value is None:
            parts.append("acct_age=?")
    if data.get("ordinary_plan_status") == "stale":
        parts.append("plan=stale")
    if "equity" in data and data["equity"] is None:
        parts.append("equity=unavail")
    coverage = data.get("close_coverage")
    if isinstance(coverage, Mapping):
        parts.append(
            "close=" + "/".join(
                f"{key}:{_data_int(coverage, key) or 0}"
                for key in ("resting", "waiting", "blocked", "unknown")
            )
        )
    if progress.get("stalled") is True:
        stalled_for = _data_number(progress, "without_acceptance_ms")
        parts.append(
            "ordinary_progress=stalled"
            + (f"/{stalled_for / 1000.:.1f}s" if stalled_for is not None else "")
        )
    if data.get("console_readiness") == "unavailable":
        parts.append("readiness=unavailable")
    pending = data.get("account_pending")
    if isinstance(pending, list) and pending:
        parts.append("account_pending=" + ",".join(str(x) for x in pending[:3]))
    if data.get("fills_pending") is True:
        parts.append("fills_pending=yes")
    restricted = _data_int(data, "ordinary_restricted_held_count")
    if restricted:
        parts.append(f"ordinary_held_restricted={restricted}")
        samples = data.get("ordinary_restricted_sample")
        if isinstance(samples, list) and samples and isinstance(samples[0], Mapping):
            row = samples[0]
            label = ":".join(
                re.sub(r"[^a-zA-Z0-9_./:-]", "_", str(row.get(key, "?")))[:32]
                for key in ("symbol", "pside", "effective_mode")
            )
            parts.append("ordinary_scope=" + label)
            reason = row.get("hsl_unavailable_reason")
            if reason:
                parts.append("ordinary_hsl_cause=" + re.sub(r"[^a-z_]", "_", str(reason))[:64])
    waits = _data_int(data, "trailing_wait_count")
    if waits:
        age = _data_number(data, "trailing_wait_max_ms")
        parts.append(f"trailing_input_wait={waits}" + (f"/{age / 1000.:.1f}s" if age is not None else ""))
    overflow = _data_int(data, "trailing_wait_overflow_count")
    if overflow:
        parts.append(f"wait_untracked={overflow}")
    samples = data.get("trailing_wait_samples")
    if waits and isinstance(samples, list) and samples and isinstance(samples[0], Mapping):
        row = samples[0]
        parts.append("wait_scope=" + re.sub(r"[^a-zA-Z0-9_./:-]", "_", str(row.get("symbol", "?")))[:32]
                     + ":" + re.sub(r"[^a-zA-Z0-9_]", "_", str(row.get("phase", "?")))[:24])
    errors = _data_int(data, "errors_last_hour")
    if errors:
        error_budget_max = _data_int(data, "error_budget_max")
        parts.append(f"execution_errors_1h={errors}/{error_budget_max or 10}")
    async_errors = _data_int(data, "async_errors_total")
    if async_errors:
        parts.append(f"async_errors_total={async_errors}")

    slow_phases = data.get("slow_phases")
    if isinstance(slow_phases, list):
        shown = []
        for item in slow_phases[:3]:
            if not isinstance(item, Mapping):
                continue
            phase = _data_str(item, "phase")
            duration_ms = _data_int(item, "duration_ms")
            if phase and duration_ms and duration_ms > 0:
                shown.append(f"{phase}:{duration_ms / 1000.0:.1f}s")
        if shown:
            parts.append("slow=" + ",".join(shown))

    dropped = _data_int(data, "event_dropped_total")
    if dropped:
        parts.append(f"event_drop={dropped}")
    sink_errors = _data_int(data, "event_sink_error_total")
    if sink_errors:
        parts.append(f"sink_err={sink_errors}")
    if data.get("event_pipeline_worker_alive") is False:
        parts.append("event_worker=dead")
    return "[health] " + " ".join(parts)


def _format_console_ratio(value: Any) -> str | None:
    if value is None:
        return None
    return f"{float(value):.6f}"


def _console_hsl_status_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    if data.get("engine") == "hsl":
        counts = data.get("counts", {})
        return [
            "engine=hsl",
            f"mode={data.get('signal_mode', '-')}",
            f"observation={data.get('observation_status', '-')}",
            *(
                f"{key}={counts.get(key, 0)}"
                for key in ("green", "red", "inactive", "unavailable", "estimated")
            ),
        ]
    parts: list[str] = []
    signal_mode = _data_str(data, "signal_mode")
    if signal_mode:
        parts.append(f"mode={signal_mode}")
    tier = _data_str(data, "tier")
    if tier:
        parts.append(f"tier={tier}")
    for label, key in (
        ("dist_to_red", "dist_to_red"),
        ("drawdown_score", "drawdown_score"),
        ("drawdown_threshold_fraction", "drawdown_threshold_fraction"),
    ):
        value = _format_console_ratio(_data_float(data, key))
        if value is not None:
            parts.append(f"{label}={value}")
    cooldown = _data_str(data, "cooldown_remaining")
    if not cooldown:
        seconds = _data_number(data, "cooldown_remaining_seconds")
        if seconds is not None:
            cooldown = f"{seconds:.0f}s"
    if cooldown:
        parts.append(f"cooldown={cooldown}")
    last_red_ts = _data_int(data, "last_red_ts")
    if last_red_ts is not None:
        parts.append(f"last_red_ts={last_red_ts}")
    pending_red_since_ms = _data_int(data, "pending_red_since_ms")
    if pending_red_since_ms is not None:
        parts.append(f"pending_red_since_ms={pending_red_since_ms}")
    return parts


def _console_startup_timing_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    phase = _data_str(data, "phase")
    if phase:
        parts.append(f"phase={phase}-ready")
    elapsed_ms = _data_number(data, "elapsed_ms")
    if elapsed_ms is not None:
        parts.append(f"elapsed={elapsed_ms / 1000.0:.2f}s")
    since_previous_ms = _data_number(data, "since_previous_ms")
    if since_previous_ms is not None:
        parts.append(f"since_previous={since_previous_ms / 1000.0:.2f}s")
    details = _data_str(data, "details")
    if details:
        parts.append(f"details={details}")
    return parts


def _console_trailing_status_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    kind = _data_str(data, "kind")
    if kind:
        parts.append(f"kind={kind}")
    if data.get("diagnostics_supported") is False:
        strategy_kind = _data_str(data, "strategy_kind")
        if strategy_kind:
            parts.append(f"strategy={strategy_kind}")
        reason = _data_str(data, "unsupported_reason")
        if reason:
            parts.append(f"unsupported={reason}")
    return parts


def _compact_trailing_console_label(value: object, *, limit: int) -> str:
    label = _format_console_label(value)
    if len(label) <= limit:
        return label
    return label[: limit - 3] + "..."


def _format_console_trailing_status(event: LiveEvent) -> str | None:
    data = event.data if isinstance(event.data, Mapping) else {}
    if data.get("diagnostics_supported") is False:
        return None

    parts = ["[trailing]"]
    if event.symbol:
        parts.append(f"symbol={_compact_trailing_console_label(event.symbol, limit=48)}")
    if event.pside:
        parts.append(f"pside={_compact_trailing_console_label(event.pside, limit=8)}")
    # The strategy status already communicates success. Correlation stays durable.
    if event.status and event.status != "succeeded":
        parts.append(event.status)

    kind = _data_str(data, "kind")
    trailing_status = _data_str(data, "trailing_status")
    if kind and trailing_status:
        parts.append(
            f"{_compact_trailing_console_label(kind, limit=12)}/"
            f"{_compact_trailing_console_label(trailing_status, limit=24)}"
        )
    elif kind:
        parts.append(f"kind={_compact_trailing_console_label(kind, limit=12)}")
    elif trailing_status:
        parts.append(
            f"status={_compact_trailing_console_label(trailing_status, limit=24)}"
        )

    selected_mode = _data_str(data, "selected_mode")
    if selected_mode:
        parts.append(f"mode={_compact_trailing_console_label(selected_mode, limit=20)}")

    gate_states: list[str] = []
    threshold_met = data.get("threshold_met")
    if threshold_met is not None:
        gate_states.append(f"t:{'y' if bool(threshold_met) else 'n'}")
    retracement_met = data.get("retracement_met")
    if retracement_met is not None:
        gate_states.append(f"r:{'y' if bool(retracement_met) else 'n'}")
    if gate_states:
        parts.append(f"gates={'/'.join(gate_states)}")

    threshold_fraction = _data_number(data, "threshold_fraction")
    threshold_price = _data_number(data, "threshold_price")
    if threshold_fraction is not None and threshold_price:
        parts.append(f"threshold={threshold_fraction * 100.0:.4f}%@{threshold_price:g}")
    elif threshold_fraction is not None:
        parts.append(f"threshold={threshold_fraction * 100.0:.4f}%")
    elif threshold_price:
        parts.append(f"threshold={threshold_price:g}")

    retracement_fraction = _data_number(data, "retracement_fraction")
    retracement_price = _data_number(data, "retracement_price")
    if retracement_fraction is not None and retracement_price:
        parts.append(
            f"retracement={retracement_fraction * 100.0:.4f}%@{retracement_price:g}"
        )
    elif retracement_fraction is not None:
        parts.append(f"retracement={retracement_fraction * 100.0:.4f}%")
    elif retracement_price:
        parts.append(f"retracement={retracement_price:g}")

    current_price = _data_number(data, "current_price")
    if current_price:
        parts.append(f"cur={current_price:g}")
    return " ".join(parts)


def _console_unstuck_status_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    sides = data.get("sides")
    if isinstance(sides, Mapping):
        side_parts = []
        for pside in ("long", "short"):
            info = sides.get(pside)
            if not isinstance(info, Mapping):
                continue
            status = str(info.get("status") or "unknown")
            bit = f"{pside}:{status}"
            allowance = _data_number(info, "allowance")
            if allowance is not None:
                bit += f" allowance={allowance:g}"
            if info.get("over_budget") is True:
                bit += " over_budget"
            next_symbol = _data_str(info, "next_symbol")
            if next_symbol:
                bit += f" candidate={next_symbol}"
            target_price = _data_number(info, "next_target_price")
            if target_price:
                bit += f" target={target_price:g}"
            target_dist = _data_number(info, "next_target_price_offset_fraction")
            if target_dist is not None:
                bit += f" target_dist={target_dist * 100.0:.4f}%"
            trigger_dist = _data_number(info, "next_unstuck_trigger_price_offset_fraction")
            if trigger_dist is not None:
                bit += f" ema_gate_dist={trigger_dist * 100.0:.4f}%"
            side_parts.append(bit)
        if side_parts:
            parts.append(" ".join(side_parts))
    over_budget = _compact_csv(data.get("over_budget_sides"), limit=2)
    if over_budget:
        parts.append(f"over_budget={over_budget}")
    if data.get("changed") is True:
        parts.append("changed=true")
    return parts


def _console_unstuck_selection_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    parts: list[str] = []
    entry_price = _data_number(data, "entry_price")
    if entry_price:
        parts.append(f"entry={entry_price:g}")
    current_price = _data_number(data, "current_price")
    if current_price:
        parts.append(f"current={current_price:g}")
    entry_distance = format_entry_distance_percent(
        _data_number(data, "signed_entry_distance_fraction")
    )
    if entry_distance != "-":
        parts.append(f"entry_dist={entry_distance}")
    allowance = _data_number(data, "allowance")
    if allowance is not None:
        parts.append(f"allowance={allowance:g}")
    if data.get("changed") is True:
        parts.append("changed=true")
    return parts


_OPEN_ORDERS_SNAPSHOT_DELTA_CONSOLE_COUNT_LIMIT = 999_999_999


def _console_open_orders_snapshot_delta_summary(event: LiveEvent) -> list[str]:
    data = event.data if isinstance(event.data, Mapping) else {}
    direction = str(data.get("direction") or "unknown")
    if direction not in {"added", "removed"}:
        direction = "unknown"
    count = _data_int(data, "order_count")
    if count is None:
        count = 0
    count = min(_OPEN_ORDERS_SNAPSHOT_DELTA_CONSOLE_COUNT_LIMIT, max(0, count))
    return [f"direction={direction}", f"order_count={count}"]


def _console_data_summary(event: LiveEvent) -> list[str]:
    if event.event_type == EventTypes.EXECUTION_CREATE_HEALTH:
        return _console_order_summary(event) + [
            f"{key}={event.data[key]}"
            for key in (
                "action", "next_action", "failed_creates", "unconfirmed_creates",
                "elapsed_seconds",
            )
            if key in event.data
        ]
    if event.event_type == EventTypes.BOT_STARTUP_TIMING:
        return _console_startup_timing_summary(event)
    if event.event_type == EventTypes.FILLS_REFRESH_SUMMARY:
        return [f"elapsed={(_data_int(event.data, 'elapsed_ms') or 0) / 1000:.1f}s"]
    if event.event_type == EventTypes.ORDER_WAVE_COMPLETED:
        return _console_order_wave_summary(event)
    if event.event_type == EventTypes.OPEN_ORDERS_SNAPSHOT_DELTA:
        return _console_open_orders_snapshot_delta_summary(event)
    if event.event_type in {
        EventTypes.EXECUTION_CREATE_DEFERRED,
        EventTypes.EXECUTION_CREATE_SKIPPED,
    }:
        return _console_create_filter_summary(event)
    if event.event_type == EventTypes.ENTRY_MIN_EFFECTIVE_COST_BLOCKED:
        return _console_min_effective_cost_summary(event)
    if event.event_type in {
        EventTypes.EXECUTION_CREATE_SUCCEEDED,
        EventTypes.EXECUTION_CREATE_FAILED,
        EventTypes.EXECUTION_CREATE_REJECTED,
        EventTypes.EXECUTION_CANCEL_SUCCEEDED,
        EventTypes.EXECUTION_CANCEL_FAILED,
        EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL,
        EventTypes.EXECUTION_AMBIGUOUS,
    }:
        return _console_order_summary(event)
    if event.event_type in {
        EventTypes.EXECUTION_CONFIRMATION_SATISFIED,
        EventTypes.EXECUTION_CONFIRMATION_TIMEOUT,
    }:
        return _console_confirmation_summary(event)
    if event.event_type == EventTypes.RUST_ORCHESTRATOR_RETURNED:
        return _console_rust_summary(event)
    if event.event_type == EventTypes.FORAGER_SELECTION:
        return _console_forager_selection_summary(event)
    if event.event_type == EventTypes.HEALTH_SUMMARY:
        return _console_health_summary(event)
    if event.event_type == EventTypes.RISK_MODE_CHANGED:
        return _console_risk_mode_changed_summary(event)
    if event.event_type == EventTypes.HSL_TRANSITION:
        return _console_hsl_transition_summary(event)
    if event.event_type == EventTypes.HSL_STATUS:
        return _console_hsl_status_summary(event)
    if event.event_type == EventTypes.TRAILING_STATUS:
        return _console_trailing_status_summary(event)
    if event.event_type == EventTypes.UNSTUCK_STATUS:
        return _console_unstuck_status_summary(event)
    if event.event_type == EventTypes.UNSTUCK_SELECTION:
        return _console_unstuck_selection_summary(event)
    if event.event_type == EventTypes.REALIZED_LOSS_GATE_BLOCKED:
        return _console_realized_loss_gate_summary(event)
    return []


def _hsl_status_operator_visible(event: LiveEvent) -> bool:
    data = event.data if isinstance(event.data, Mapping) else {}
    if event.symbol is None:
        return True
    if data.get("has_open_position") is True:
        return True
    if str(event.reason_code or "") == "cooldown_active":
        return True
    return str(data.get("tier") or "").lower() == "red"


FILLS_REFRESH_SLOW_WARNING_MS = 30_000
RESTING_CLOSE_PRESERVED_REMINDER_MS = 30 * 60 * 1000
_THROTTLE_STATE_MAX_KEYS = 512


def _operator_sink_event_visible(event: LiveEvent) -> bool:
    data = event.data if isinstance(event.data, Mapping) else {}
    if data.get("operator_visible") is False:
        return False
    if event.event_type == EventTypes.FILLS_REFRESH_SUMMARY:
        return (_data_int(data, "elapsed_ms") or 0) >= FILLS_REFRESH_SLOW_WARNING_MS
    if event.event_type == EventTypes.STATE_REFRESH_TIMING:
        return (
            data.get("summary") is True or _state_refresh_timing_wall_ms(data) >= 10_000
        )
    if event.event_type == EventTypes.FILL_INGESTED:
        return True
    if event.event_type == EventTypes.FORAGER_SELECTION:
        return event.level == "warning" or data.get("source") != "rust_orchestrator"
    if event.event_type == EventTypes.HSL_STATUS:
        return _hsl_status_operator_visible(event)
    if event.event_type == EventTypes.EMA_FALLBACK_USED:
        return (_data_int(data, "close_fallback_count") or 0) > 0
    if event.event_type == EventTypes.EMA_UNAVAILABLE:
        if data.get("transition") == "cleared" or event.status == "recovered":
            return True
        candidate_unavailable = data.get("candidate_unavailable")
        return isinstance(candidate_unavailable, Mapping) and (
            (_data_int(candidate_unavailable, "count") or 0) > 0
        )
    return True


def _console_sink_event_visible(event: LiveEvent) -> bool:
    if not _operator_sink_event_visible(event):
        return False
    if event.event_type == EventTypes.BALANCE_CHANGED:
        data = event.data if isinstance(event.data, Mapping) else {}
        snapped_delta = _data_number(data, "balance_snapped_delta")
        # Missing or malformed materiality metadata must remain operator-visible.
        if data.get("initial_snapshot") is True or snapped_delta is None:
            return True
        previous = _data_number(data, "previous_balance_snapped")
        current = _data_number(data, "balance_snapped")
        if previous is None or current is None:
            return snapped_delta != 0.0
        return balance_delta_is_material(previous, current)
    return True


_STATE_REFRESH_CONSOLE_LABELS = {
    "balance": "bal",
    "fills": "fills",
    "open_orders": "orders",
    "positions": "pos",
    "positions_balance": "pos+bal",
}
_STATE_REFRESH_CONSOLE_LABEL_MAX = 7
_STATE_REFRESH_CONSOLE_MAX_MS = (1 << 63) - 1


def _state_refresh_timing_wall_ms(data: Mapping[str, Any]) -> int:
    try:
        value = int(data.get("wall_ms", 0))
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0, min(value, _STATE_REFRESH_CONSOLE_MAX_MS))


def _format_state_refresh_console_label(value: object) -> str:
    label = _STATE_REFRESH_CONSOLE_LABELS.get(str(value), None)
    if label is not None:
        return label
    label = _format_console_label(value)
    return label[:_STATE_REFRESH_CONSOLE_LABEL_MAX]


def _format_state_refresh_console_ms(value: object) -> str:
    try:
        milliseconds = int(value)
    except (TypeError, ValueError, OverflowError):
        return "-"
    milliseconds = max(0, min(milliseconds, _STATE_REFRESH_CONSOLE_MAX_MS))
    if milliseconds < 1_000_000:
        return str(milliseconds)
    return f"{milliseconds:.4g}"


def _format_state_refresh_console_stats(value: object) -> str:
    if not isinstance(value, Mapping):
        return "-"
    return "/".join(
        _format_state_refresh_console_ms(value.get(key))
        for key in ("min", "mean", "max")
    )


def _format_state_refresh_console_labels(value: object) -> str:
    if not isinstance(value, (list, tuple, set, frozenset)):
        return "-"
    labels = [_format_state_refresh_console_label(item) for item in value]
    labels = [label for label in labels if label and label != "-"]
    if len(labels) <= 4:
        return ",".join(labels) or "-"
    return ",".join(labels[:3]) + ",+more"


def _format_state_refresh_console_timings(value: object) -> str:
    if not isinstance(value, Mapping):
        return "-"
    timings = [
        (
            _format_state_refresh_console_label(surface),
            _format_state_refresh_console_ms(elapsed),
        )
        for surface, elapsed in value.items()
    ]
    timings.sort(key=lambda item: item[0])
    if len(timings) <= 4:
        shown = timings
        suffix = ""
    else:
        shown = timings[:3]
        suffix = ",+more"
    return (
        ",".join(f"{surface}:{elapsed}" for surface, elapsed in shown) + suffix or "-"
    )


def _format_state_refresh_console_slowest_surface(value: object) -> str:
    if not isinstance(value, Mapping) or not value:
        return "-"
    candidates: list[tuple[int, str, Mapping[str, Any]]] = []
    for surface, stats in value.items():
        if not isinstance(stats, Mapping):
            continue
        try:
            maximum = int(stats.get("max", 0))
        except (TypeError, ValueError, OverflowError):
            maximum = 0
        candidates.append(
            (max(0, maximum), _format_state_refresh_console_label(surface), stats)
        )
    if not candidates:
        return "-"
    _maximum, surface, stats = max(candidates, key=lambda item: (item[0], item[1]))
    return f"{surface}:{_format_state_refresh_console_stats(stats)}"


def format_state_refresh_timing_console(data: Mapping[str, Any]) -> str:
    """Render bounded operator projections for staged-refresh timing events."""
    plan = _format_state_refresh_console_labels(data.get("plan"))
    if data.get("summary") is True:
        try:
            count = max(0, int(data.get("count", 0)))
        except (TypeError, ValueError, OverflowError):
            count = 0
        count_label = str(min(count, 1_000_000))
        if count > 1_000_000:
            count_label += "+"
        return " ".join(
            (
                "[state] refresh summary",
                f"plan={plan}",
                f"n={count_label}",
                f"wall_ms={_format_state_refresh_console_stats(data.get('wall_ms'))}",
                f"slow={_format_state_refresh_console_slowest_surface(data.get('surfaces_ms'))}",
                f"resid_ms={_format_state_refresh_console_stats(data.get('residual_ms'))}",
            )
        )

    parts = [
        "[state] refresh",
        f"plan={plan}",
        f"wall={_format_state_refresh_console_ms(data.get('wall_ms'))}ms",
        f"surfaces_ms={_format_state_refresh_console_timings(data.get('timings_ms'))}",
    ]
    if data.get("parallel") is True:
        parts.append("parallel")
    residual_ms = _state_refresh_timing_wall_ms({"wall_ms": data.get("residual_ms")})
    if residual_ms >= 500:
        parts.append(f"residual={_format_state_refresh_console_ms(residual_ms)}ms")
    return " ".join(parts)


_EMA_FALLBACK_CONSOLE_TOKEN_LIMIT = 16
_EMA_FALLBACK_CONSOLE_REASON_LIMIT = 18
_EMA_FALLBACK_CONSOLE_SAMPLE_LIMIT = 2
_EMA_FALLBACK_CONSOLE_EXAMPLE_LIMIT = 2
_EMA_FALLBACK_CONSOLE_RECORD_LIMIT = 188
_EMA_FALLBACK_CONSOLE_COUNT_LIMIT = 999_999_999


def _bounded_ema_console_text(value: object, *, limit: int) -> str:
    """Return a compact token without exposing arbitrary payload text."""
    cleaned = re.sub(r"\s+", "-", str(value or "").strip())
    bounded = "".join(
        char for index, char in enumerate(cleaned) if index < max(0, int(limit))
    )
    return bounded or "-"


def _bounded_ema_console_count(value: object) -> str:
    try:
        count = max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return "-"
    if count > _EMA_FALLBACK_CONSOLE_COUNT_LIMIT:
        return f"{_EMA_FALLBACK_CONSOLE_COUNT_LIMIT}+"
    return str(count)


def _bounded_ema_console_span(value: object) -> str:
    try:
        span = float(value)
    except (TypeError, ValueError, OverflowError):
        return "-"
    if not math.isfinite(span):
        return "-"
    return f"{span:.6g}"


def _ema_fallback_examples(data: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    examples = data.get("examples")
    if not isinstance(examples, Mapping):
        return []
    close_fallback = examples.get("close_fallback")
    if not isinstance(close_fallback, (list, tuple)):
        return []
    return [item for item in close_fallback if isinstance(item, Mapping)]


def _format_ema_fallback_console_example(
    example: Mapping[str, Any],
    *,
    symbol_limit: int = _EMA_FALLBACK_CONSOLE_TOKEN_LIMIT,
    span_limit: int = _EMA_FALLBACK_CONSOLE_SAMPLE_LIMIT,
    reason_limit: int = _EMA_FALLBACK_CONSOLE_REASON_LIMIT,
) -> str:
    spans = example.get("spans")
    if isinstance(spans, (list, tuple)):
        span_text = ",".join(
            _bounded_ema_console_span(span)
            for index, span in enumerate(spans)
            if index < span_limit
        )
    else:
        span_text = "-"
    if not span_text:
        span_text = "-"
    return "".join(
        (
            _bounded_ema_console_text(example.get("symbol"), limit=symbol_limit),
            f"[{span_text}]",
            f" age={_bounded_ema_console_count(example.get('max_age_ms'))}ms",
            f" n={_bounded_ema_console_count(example.get('max_fallbacks'))}",
            " ema="
            + _bounded_ema_console_text(example.get("ema_type"), limit=reason_limit),
            " why="
            + _bounded_ema_console_text(example.get("reason_code"), limit=reason_limit),
            " err="
            + _bounded_ema_console_text(example.get("error_type"), limit=reason_limit),
        )
    )


def format_ema_fallback_console(data: Mapping[str, Any]) -> str:
    """Render the close-EMA fallback warning without generic event decoration."""
    examples = _ema_fallback_examples(data)
    ema_type = next(
        (
            str(example.get("ema_type"))
            for example in examples
            if example.get("ema_type")
            in {"m1_close", "m1_volume", "m1_log_range", "h1_log_range"}
        ),
        None,
    )
    max_age_ms = max(
        (_data_int(example, "max_age_ms") or 0 for example in examples), default=0
    )
    max_fallbacks = max(
        (_data_int(example, "max_fallbacks") or 0 for example in examples), default=0
    )
    symbols = data.get("close_fallback_symbols")
    if isinstance(symbols, Mapping):
        sample_values = symbols.get("sample")
        symbol_count = _bounded_ema_console_count(symbols.get("count"))
    else:
        sample_values = ()
        symbol_count = "-"
    if isinstance(sample_values, (list, tuple, set, frozenset)):
        sample = ",".join(
            _bounded_ema_console_text(value, limit=_EMA_FALLBACK_CONSOLE_TOKEN_LIMIT)
            for index, value in enumerate(sample_values)
            if index < _EMA_FALLBACK_CONSOLE_SAMPLE_LIMIT
        )
    else:
        sample = "-"
    parts = [
        "[ema] close fallback",
        f"n={_bounded_ema_console_count(data.get('close_fallback_count'))}",
        f"sym={symbol_count}({sample or '-'})",
        f"age={_bounded_ema_console_count(max_age_ms)}ms",
        f"streak={_bounded_ema_console_count(max_fallbacks)}",
    ]
    if ema_type:
        parts.append(f"ema={ema_type}")
    emitted_examples = 0
    for example in examples:
        if emitted_examples >= _EMA_FALLBACK_CONSOLE_EXAMPLE_LIMIT:
            break
        candidate = f"ex={_format_ema_fallback_console_example(example)}"
        if len(" ".join((*parts, candidate))) > _EMA_FALLBACK_CONSOLE_RECORD_LIMIT:
            candidate = "ex=" + _format_ema_fallback_console_example(
                example, symbol_limit=8, span_limit=1, reason_limit=8
            )
        if len(" ".join((*parts, candidate))) > _EMA_FALLBACK_CONSOLE_RECORD_LIMIT:
            break
        parts.append(candidate)
        emitted_examples += 1
    if not emitted_examples:
        parts.append("ex=-")
    return " ".join(parts)


_EMA_UNAVAILABLE_CONSOLE_GROUP_LIMIT = 36
_EMA_UNAVAILABLE_CONSOLE_ERROR_LIMIT = 24
_EMA_UNAVAILABLE_CONSOLE_SAMPLE_LIMIT = 2
_EMA_UNAVAILABLE_CONSOLE_RECORD_LIMIT = 188
_EMA_UNAVAILABLE_COMPACT_GROUP_LIMIT = 19
_EMA_UNAVAILABLE_COMPACT_ERROR_LIMIT = 13
_EMA_UNAVAILABLE_COMPACT_SYMBOL_LIMIT = 14


def _ema_unavailable_console_group(data: Mapping[str, Any]) -> Mapping[str, Any]:
    groups = data.get("candidate_unavailable_groups")
    if not isinstance(groups, (list, tuple)):
        return {}
    mappings = [group for group in groups if isinstance(group, Mapping)]
    if not mappings:
        return {}
    for group in mappings:
        if str(group.get("reason") or "") not in {
            "cache_only_fetch_failed",
            "candidate_required_ema_unavailable",
        }:
            return group
    return mappings[0]


def _ema_unavailable_console_symbol_preview(
    group: Mapping[str, Any], *, symbol_limit: int = _EMA_FALLBACK_CONSOLE_TOKEN_LIMIT
) -> str:
    symbols = group.get("symbols")
    if not isinstance(symbols, Mapping):
        return "-"
    count = _bounded_ema_console_count(symbols.get("count"))
    sample_values = symbols.get("sample")
    if not isinstance(sample_values, (list, tuple, set, frozenset)):
        return f"{count}(-)"
    sample = [
        _bounded_ema_console_text(
            _format_position_console_coin(value), limit=symbol_limit
        )
        for index, value in enumerate(sample_values)
        if index < _EMA_UNAVAILABLE_CONSOLE_SAMPLE_LIMIT
    ]
    try:
        omitted = max(0, int(symbols.get("count", 0)) - len(sample))
    except (TypeError, ValueError, OverflowError):
        omitted = 0
    if omitted:
        sample.append(f"+{_bounded_ema_console_count(omitted)}")
    return f"{count}({','.join(sample) or '-'})"


def _ema_unavailable_console_ema_type(group: Mapping[str, Any]) -> str | None:
    ema_types = group.get("ema_types")
    if not isinstance(ema_types, (list, tuple)):
        return None
    for item in ema_types:
        if isinstance(item, Mapping):
            value = item.get("ema_type")
        else:
            value = item
        if value in {"m1_close", "m1_volume", "m1_log_range", "h1_log_range"}:
            return _bounded_ema_console_text(
                value, limit=_EMA_UNAVAILABLE_CONSOLE_ERROR_LIMIT
            )
    return None


def format_rms_read_failed_console(data: Mapping[str, Any]) -> str:
    symbol = _bounded_ema_console_text(str(data.get("sample") or "unknown"), limit=32)
    error = _bounded_ema_console_text(str(data.get("error_type") or "Exception"), limit=32)
    failures = _data_int(data, "failures") or 1
    return (
        f"[ema] RMS directionality unavailable | sample={symbol} "
        f"error_type={error} failures={failures}"
    )


def format_rms_degraded_inputs_console(data: Mapping[str, Any]) -> str:
    """Project one best-effort RMS window sample with its source breakdown."""
    windows = _data_int(data, "degraded_windows") or 0
    cleared = _data_int(data, "cleared_windows") or 0
    samples = data.get("samples")
    sample = samples[0] if isinstance(samples, list) and samples else None
    if not windows or not isinstance(sample, Mapping):
        cleared_samples = data.get("cleared_samples")
        first = (
            cleared_samples[0]
            if isinstance(cleared_samples, list) and cleared_samples
            and isinstance(cleared_samples[0], Mapping)
            else {}
        )
        symbol = _bounded_ema_console_text(str(first.get("symbol") or "unknown"), limit=32)
        transition = data.get("transition")
        unavailable_windows = _data_int(data, "unavailable_windows") or 0
        recovered_windows = _data_int(data, "recovered_windows") or 0
        dropped_windows = _data_int(data, "dropped_windows") or 0
        pending_unavailable_windows = _data_int(data, "pending_unavailable_windows") or 0
        pending_bridged_windows = _data_int(data, "pending_bridged_windows") or 0
        if transition == "unavailable" or (unavailable_windows > 0 and recovered_windows == 0):
            return (
                f"[ema] RMS directionality best-effort windows now unavailable | "
                f"unavailable={unavailable_windows or cleared} sample={symbol}"
            )
        if (
            transition == "partial_cleared"
            or pending_unavailable_windows > 0
            or pending_bridged_windows > 0
        ):
            parts = []
            if recovered_windows:
                parts.append(f"recovered={recovered_windows}")
            if dropped_windows:
                parts.append(f"dropped={dropped_windows}")
            if not parts:
                parts.append(f"cleared={cleared}")
            if pending_unavailable_windows:
                parts.append(f"pending_unavailable={pending_unavailable_windows}")
            if pending_bridged_windows:
                parts.append(f"pending_bridged={pending_bridged_windows}")
            parts.append(f"sample={symbol}")
            return (
                "[ema] RMS directionality best-effort windows partially cleared | "
                + " ".join(parts)
            )
        if transition == "dropped":
            return (
                f"[ema] RMS directionality best-effort tracking cleared | "
                f"dropped={dropped_windows or cleared} sample={symbol}"
            )
        return (
            f"[ema] RMS directionality inputs complete again | "
            f"cleared={recovered_windows or cleared} sample={symbol}"
        )

    def count(name: str) -> int:
        value = sample.get(name)
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0

    symbol = _bounded_ema_console_text(str(sample.get("symbol") or "unknown"), limit=32)
    scope = _bounded_ema_console_text(str(sample.get("scope") or "unknown"), limit=8)
    span = sample.get("span_minutes")
    span_text = f"{float(span):g}" if isinstance(span, (int, float)) else "?"
    kinds = data.get("kinds")
    kind_text = _bounded_ema_console_text(
        ",".join(str(kind) for kind in kinds[:4]) if isinstance(kinds, list) else "",
        limit=64,
    )
    more = _data_int(data, "more_windows") or 0
    line = (
        f"[ema] RMS directionality best-effort | windows={windows} kinds={kind_text} | "
        f"{symbol} {scope} span={span_text} 1m={count('exact_1m_minutes')} "
        f"15m={count('synthetic_15m_minutes')} 1h={count('synthetic_1h_minutes')} "
        f"bridged={count('bridged_minutes')} "
        f"lookback={count('lookback_minutes')}/{count('ideal_lookback_minutes')}m"
    )
    if more:
        line += f" +{more} more"
    return line


def format_held_entry_availability_console(
    symbol: Any, pside: Any, data: Mapping[str, Any]
) -> str:
    prefix = (
        f"[entry] {_bounded_ema_console_text(str(symbol or 'unknown'), limit=32)} "
        f"{_bounded_ema_console_text(str(pside or 'unknown'), limit=8)}"
    )
    minutes = _data_number(data, "suppressed_seconds")
    duration = f" for {minutes / 60.0:.0f}m" if minutes else ""
    if data.get("status") == "resumed":
        return f"{prefix} held entries resumed after suppression{duration}"
    if data.get("status") != "suppressed":
        transition = data.get("transition")
        if transition == "entries_disabled":
            return f"{prefix} held entry suppression cleared (entries disabled){duration}"
        if transition == "close_suppressed":
            return (
                f"{prefix} held entry suppression cleared "
                f"(close availability still suppresses entries){duration}"
            )
        return f"{prefix} held entry suppression cleared (position closed){duration}"
    spans = data.get("rms_current_unavailable_spans")
    cause = (
        " (RMS directionality unavailable)"
        if isinstance(spans, list) and spans
        else ""
    )
    return f"{prefix} held entries suppressed: strategy inputs unavailable{cause}{duration}"


def format_ema_unavailable_console(data: Mapping[str, Any]) -> str:
    """Project required EMA unavailability without reducing structured diagnostics."""
    transition = data.get("transition")
    if transition == "cleared":
        cleared = data.get("cleared")
        parts = [
            "[ema] unavailable cleared",
            f"sym={_ema_unavailable_console_symbol_preview({'symbols': cleared})}",
        ]
        suppressed = _data_int(data, "suppressed_cycles")
        if suppressed and suppressed > 0:
            parts.append(f"suppressed={_bounded_ema_console_count(suppressed)}")
        message = " ".join(parts)
        if len(message) <= _EMA_UNAVAILABLE_CONSOLE_RECORD_LIMIT:
            return message
        parts[1] = "sym=" + _ema_unavailable_console_symbol_preview(
            {"symbols": cleared}, symbol_limit=_EMA_UNAVAILABLE_COMPACT_SYMBOL_LIMIT
        )
        return " ".join(parts)
    candidate_unavailable = data.get("candidate_unavailable")
    count = (
        _bounded_ema_console_count(candidate_unavailable.get("count"))
        if isinstance(candidate_unavailable, Mapping)
        else "-"
    )
    group = _ema_unavailable_console_group(data)
    reason = group.get("reason")
    action_raw = data.get("action")
    action = (
        _bounded_ema_console_text(action_raw, limit=32)
        if isinstance(action_raw, str) and action_raw
        else (
            "scope_consumers_in_rust"
            if reason == "position_opened_after_preparation"
            else "mark_nontradable_until_fresh"
        )
    )
    parts = [
        "[ema] unavailable",
        f"n={count}",
        "group="
        + _bounded_ema_console_text(reason, limit=_EMA_UNAVAILABLE_CONSOLE_GROUP_LIMIT),
        f"action={action}",
        f"sym={_ema_unavailable_console_symbol_preview(group)}",
    ]
    error_types = group.get("error_types")
    if isinstance(error_types, (list, tuple)) and error_types:
        parts.append(
            "err="
            + _bounded_ema_console_text(
                error_types[0], limit=_EMA_UNAVAILABLE_CONSOLE_ERROR_LIMIT
            )
        )
    ema_type = _ema_unavailable_console_ema_type(group)
    if ema_type:
        parts.append(f"ema={ema_type}")
    if transition == "reminder":
        parts.append("reminder")
        suppressed = _data_int(data, "suppressed_cycles")
        if suppressed and suppressed > 0:
            parts.append(f"suppressed={_bounded_ema_console_count(suppressed)}")
    message = " ".join(parts)
    if len(message) <= _EMA_UNAVAILABLE_CONSOLE_RECORD_LIMIT:
        return message

    parts[2] = "group=" + _bounded_ema_console_text(
        reason, limit=_EMA_UNAVAILABLE_COMPACT_GROUP_LIMIT
    )
    parts[4] = "sym=" + _ema_unavailable_console_symbol_preview(
        group, symbol_limit=_EMA_UNAVAILABLE_COMPACT_SYMBOL_LIMIT
    )
    for index, part in enumerate(parts):
        if part.startswith("err="):
            parts[index] = "err=" + _bounded_ema_console_text(
                error_types[0], limit=_EMA_UNAVAILABLE_COMPACT_ERROR_LIMIT
            )
            break
    compact = " ".join(parts)
    if len(compact) <= _EMA_UNAVAILABLE_CONSOLE_RECORD_LIMIT:
        return compact
    trimmed = [part for part in parts if not part.startswith("suppressed=")]
    compact = " ".join(trimmed)
    if len(compact) <= _EMA_UNAVAILABLE_CONSOLE_RECORD_LIMIT:
        return compact
    trimmed[2] = "group=" + _bounded_ema_console_text(reason, limit=14)
    trimmed[4] = "sym=" + _ema_unavailable_console_symbol_preview(
        group, symbol_limit=10
    )
    return " ".join(trimmed)


_FORAGER_ELIGIBILITY_CONSOLE_RECORD_LIMIT = 188
_FORAGER_ELIGIBILITY_CONSOLE_TOKEN_LIMIT = 16
_FORAGER_ELIGIBILITY_CONSOLE_SAMPLE_LIMIT = 3
_FORAGER_ELIGIBILITY_CONSOLE_COUNT_LIMIT = 999_999_999


def _bounded_forager_eligibility_console_token(value: object, *, limit: int) -> str:
    """Return a one-field, sanitized token for a coin-list console projection."""
    cleaned = _ANSI_ESCAPE_RE.sub("", str(value or ""))
    token = "".join(
        (
            char
            if char.isascii()
            and char.isprintable()
            and not char.isspace()
            and char not in {",", "=", "|", "[", "]"}
            else "_"
        )
        for char in cleaned
    )
    token = token[:limit]
    return token or "-"


def _forager_eligibility_console_count(value: object) -> int:
    try:
        return min(_FORAGER_ELIGIBILITY_CONSOLE_COUNT_LIMIT, max(0, int(value)))
    except (TypeError, ValueError, OverflowError):
        return 0


def _format_forager_eligibility_console_count(value: int) -> str:
    if value >= _FORAGER_ELIGIBILITY_CONSOLE_COUNT_LIMIT:
        return f"{_FORAGER_ELIGIBILITY_CONSOLE_COUNT_LIMIT}+"
    return str(value)


def format_forager_eligibility_console(data: Mapping[str, Any]) -> str:
    """Project eligibility membership changes without exposing unbounded symbol lists."""
    counts = {"long": 0, "short": 0}
    samples: list[str] = []
    changes = data.get("changes") if isinstance(data, Mapping) else None
    if isinstance(changes, (list, tuple)):
        for change in changes:
            if not isinstance(change, Mapping):
                continue
            pside = str(change.get("pside") or "")
            if pside not in counts:
                continue
            counts[pside] = min(
                _FORAGER_ELIGIBILITY_CONSOLE_COUNT_LIMIT,
                counts[pside] + _forager_eligibility_console_count(change.get("count")),
            )
            symbols = change.get("symbols")
            if isinstance(symbols, (list, tuple)):
                samples.extend(
                    _bounded_forager_eligibility_console_token(
                        _format_position_console_coin(symbol),
                        limit=_FORAGER_ELIGIBILITY_CONSOLE_TOKEN_LIMIT,
                    )
                    for symbol in symbols[:12]
                )
    samples = sorted(samples)[:_FORAGER_ELIGIBILITY_CONSOLE_SAMPLE_LIMIT]
    total = min(
        _FORAGER_ELIGIBILITY_CONSOLE_COUNT_LIMIT, counts["long"] + counts["short"]
    )
    omitted = max(0, total - len(samples))
    message = " ".join(
        (
            "[forager]",
            "list="
            + _bounded_forager_eligibility_console_token(
                data.get("list_kind") if isinstance(data, Mapping) else None,
                limit=_FORAGER_ELIGIBILITY_CONSOLE_TOKEN_LIMIT,
            ),
            "op="
            + _bounded_forager_eligibility_console_token(
                data.get("operation") if isinstance(data, Mapping) else None,
                limit=_FORAGER_ELIGIBILITY_CONSOLE_TOKEN_LIMIT,
            ),
            "counts=long:"
            + _format_forager_eligibility_console_count(counts["long"])
            + ",short:"
            + _format_forager_eligibility_console_count(counts["short"]),
            "samples=" + (",".join(samples) or "-"),
            "omitted=" + _format_forager_eligibility_console_count(omitted),
        )
    )
    return message[:_FORAGER_ELIGIBILITY_CONSOLE_RECORD_LIMIT]


def _hsl_candle_source_console(data: Mapping) -> str | None:
    """One bounded source cause, shared by structured and fallback consoles."""
    sources = data.get("candle_sources")
    failures = sources.get("failures") if isinstance(sources, Mapping) else None
    if not (
        isinstance(failures, list) and failures and isinstance(failures[0], Mapping)
    ):
        return None
    failure = next(
        (
            row
            for row in failures
            if isinstance(row, Mapping) and row.get("stage") == "cache"
        ),
        failures[0],
    )

    def token(value: Any, limit: int) -> str:
        return re.sub(r"[^a-zA-Z0-9_./:-]", "_", str(value or "-"))[:limit]

    return (
        "candle="
        + token(failure.get("symbol"), 24)
        + ":"
        + token(failure.get("timeframe"), 4)
        + "/"
        + token(failure.get("stage"), 5)
        + "/"
        + token(failure.get("error_type"), 32)
    )


def _hsl_input_console(data: Mapping) -> tuple[Mapping | None, str | None]:
    """Preserve required-input priority on both console paths."""
    scopes = data.get("scopes")
    rows = (
        [row for row in scopes if isinstance(row, Mapping)]
        if isinstance(scopes, list)
        else []
    )
    row = next(
        (row for row in rows if row.get("unavailable_reason")),
        rows[0] if rows else None,
    )
    unavailable = data.get("unavailable_scope")
    if isinstance(unavailable, Mapping) and unavailable.get("unavailable_reason"):
        row = unavailable
    if row is not None and row.get("unavailable_reason"):
        reason = re.sub(r"[^a-zA-Z0-9_./:-]", "_", str(row["unavailable_reason"]))[:64]
        return row, "unavailable_reason=" + reason
    return row, _hsl_candle_source_console(data)


def format_hsl_status_console(data: Mapping) -> str:
    # Explicit input quality rather than an ambiguous generic "degraded" label.
    # Cycle correlation and individual estimation reasons remain in the event.
    def token(value: Any, limit: int) -> str:
        return re.sub(r"[^a-zA-Z0-9_./:-]", "_", str(value or "-"))[:limit]

    counts = data.get("counts")
    counts = counts if isinstance(counts, Mapping) else {}

    def count(key: str) -> str:
        value = _data_int(counts, key)
        return "?" if value is None or value < 0 else str(min(value, 999_999))

    parts = [
        "[risk] HSL",
        "observation=" + token(data.get("observation_status"), 22),
        "mode=" + token(data.get("signal_mode"), 13),
        *(f"{key}={count(key)}" for key in ("green", "red", "inactive")),
        f"unavailable_scopes={count('unavailable')}",
        f"estimated={count('estimated')}",
    ]
    row, input_cause = _hsl_input_console(data)
    if not input_cause and count("unavailable") == "0" and hsl_observation_can_be_superseded(data):
        # Keep a real freshness loss visible in one compact record. Earlier
        # scope details remain in the structured observation.
        return " ".join((
            "[risk] HSL observation=stale",
            "mode=" + token(data.get("signal_mode"), 13),
            "stale_reason=" + token(data["stale_reasons"][0], 26),
            f"last_green={count('green')}",
            f"last_inactive={count('inactive')}",
            f"estimated={count('estimated')}",
        ))
    if input_cause:
        parts.append(input_cause)

    def optional(value: str) -> None:
        if len(" ".join((*parts, value))) <= 240:
            parts.append(value)

    missing = data.get("account_unavailable")
    if isinstance(missing, list) and missing:
        optional("account=" + ",".join(token(value, 12) for value in missing[:3]))
    stale_reasons = data.get("stale_reasons")
    if isinstance(stale_reasons, list) and stale_reasons:
        cause = (
            "account_generation_changed"
            if "account_generation_changed" in stale_reasons
            else stale_reasons[0]
        )
        optional("stale_reason=" + token(cause, 64))
    if row is not None:
        optional(
            "scope=" + token(row.get("symbol"), 24) + "/" + token(row.get("pside"), 5)
        )
        reasons = row.get("estimates")
        if not input_cause and isinstance(reasons, list) and reasons:
            optional("estimate=" + token(reasons[0], 64))
    return " ".join(parts)


def format_console_event(event: LiveEvent) -> str:
    if event.event_type == EventTypes.MALFORMED_OPEN_ORDERS:
        data = event.data
        sample = ",".join(
            f"{row['symbol']}:{row['count']}" for row in data["symbols"]
        )
        scope = "account" if data["account_wide"] else "affected symbols"
        return (
            f"[order] malformed open order snapshot; deferring {scope} | "
            f"affected_symbols={data['symbol_count']} malformed={data['order_count']} "
            f"symbols={sample} error_type={','.join(data['error_types'])}"
        )
    if event.event_type == EventTypes.ORDINARY_PLANNING_STARVED:
        return (
            f"[risk] ordinary planning starved | deferrals={event.data['deferral_count']} "
            f"elapsed={event.data['stalled_seconds']:.1f}s reason={event.reason_code}"
        )
    if event.event_type in {
        EventTypes.REALIZED_CLOSE_RESERVATION_EXPIRED,
        EventTypes.BITUNIX_CREATE_RECOVERY_EXPIRED,
    }:
        hold = (
            "Bitunix create hold"
            if event.event_type == EventTypes.BITUNIX_CREATE_RECOVERY_EXPIRED
            else "realized-close reservation"
        )
        return (
            f"[risk] {event.symbol} {event.pside} {hold} expired | "
            f"clean_refreshes={event.data['clean_refreshes']} age={event.data['age_seconds']:.1f}s"
            + (f" expiry={event.data['expiry']}" if "expiry" in event.data else "")
        )
    if event.event_type == EventTypes.HELD_POSITION_UNCOVERED_CLOSE_STALLED:
        return (
            f"[risk] {event.symbol} {event.pside} held position close stalled | "
            f"elapsed={event.data['stalled_seconds']:.1f}s reason={event.data['blocking_reason']} "
            f"resting_close_qty={event.data['resting_close_qty']} "
            f"close_available={event.data['close_available']}"
        )
    if event.event_type == EventTypes.CLOSE_AVAILABILITY:
        prefix = f"[risk] {event.symbol} {event.pside}"
        if event.data.get("degraded_threshold_only"):
            return f"{prefix} trailing unavailable; using passive threshold-only close"
        if event.data.get("status") == "close_unavailable":
            suffix = "; suppressing entries" if event.data.get("entries_suppressed") else ""
            return f"{prefix} close inputs unavailable{suffix}"
        return f"{prefix} degraded close handling ended"
    if event.event_type == EventTypes.HELD_ENTRY_AVAILABILITY:
        return format_held_entry_availability_console(
            event.symbol, event.pside, event.data
        )
    if event.event_type == EventTypes.RESTING_CLOSE_PRESERVED:
        cause = (
            "realized-loss budget degraded"
            if event.reason_code == ReasonCodes.REALIZED_LOSS_GATE_BLOCKED
            else "realized-PnL unavailable (unstuck)"
            if event.reason_code == ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED
            else "close unavailable"
        )
        return (
            f"[order] {event.symbol} {event.pside} {cause}; preserving "
            f"{event.data.get('order_count')} resting closes totaling "
            f"{event.data.get('remaining_qty')} of position {event.data.get('position_qty')}"
        )
    if event.event_type == EventTypes.UNSTUCK_STATUS:
        sides = event.data.get("sides", {})
        if isinstance(sides, Mapping) and any(
            isinstance(v, Mapping) and v.get("native") is True for v in sides.values()
        ):
            from live.unstuck_diagnostics import format_sides

            return "\n".join(format_sides(sides))
    if event.event_type == EventTypes.HSL_STATUS and event.data.get("engine") == "hsl":
        return format_hsl_status_console(event.data)
    if event.event_type == EventTypes.CYCLE_COMPLETED:
        stall = event.data.get("ordinary_stall")
        if isinstance(stall, Mapping):
            elapsed = (_data_int(stall, "without_acceptance_ms") or 0) / 1000.0
            surfaces = stall.get("missing_surfaces")
            missing = ",".join(
                _format_console_label(surface)
                for surface in surfaces[:6] if isinstance(surface, str)
            ) if isinstance(surfaces, list) else ""
            return (
                f"[health] ordinary planning stalled | no_accepted_plan={elapsed:.1f}s"
                f" last_defer_phase={_format_console_label(_data_str(stall, 'phase') or 'unknown')}"
                f" reason={_format_console_label(_data_str(stall, 'reason') or 'unknown')}"
                f" missing={missing or '-'}"
            )
    if (
        event.event_type == EventTypes.HEALTH_SUMMARY
        and event.reason_code == ReasonCodes.PERIODIC_HEALTH_SUMMARY
    ):
        return format_periodic_health_summary(event.data)
    if event.event_type == EventTypes.BOT_STARTED:
        return format_bot_started_console(event.data)
    if event.event_type == EventTypes.BOT_READY:
        return "[boot] startup checks complete"
    if event.event_type == EventTypes.FILL_INGESTED:
        return _format_console_fill_ingested(event)
    if event.event_type == EventTypes.FILLS_INGESTED_SUMMARY:
        return _format_console_fills_ingested_summary(event)
    if event.event_type == EventTypes.POSITION_CHANGED:
        return _format_console_position_changed(event)
    if event.event_type == EventTypes.BALANCE_CHANGED:
        return _format_console_balance_changed(event)
    if event.event_type == EventTypes.RESOURCE_MEMORY_SNAPSHOT:
        return format_memory_snapshot_console(event.data)
    if event.event_type == EventTypes.MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED:
        data = event.data if isinstance(event.data, Mapping) else {}
        return format_market_snapshot_diagnostic_console(
            context=data.get("context"),
            error_type=data.get("error_type"),
            status=event.status,
            reason_code=event.reason_code,
            cycle_id=event.cycle_id,
        )
    if event.event_type == EventTypes.MARKET_QUOTE_DIAGNOSTIC:
        data = event.data if isinstance(event.data, Mapping) else {}
        return format_market_quote_diagnostic_console(
            symbol=data.get("display_symbol") or event.symbol,
            status=event.status,
            reason_code=event.reason_code,
            venue=data.get("venue") or event.exchange or "hyperliquid",
            skipped_fields=data.get("skipped_fields"),
            selected_field=data.get("selected_field"),
            cycle_id=event.cycle_id,
        )
    if event.event_type == EventTypes.EXECUTION_MIN_COST_ATTRIBUTION:
        data = event.data if isinstance(event.data, Mapping) else {}
        return format_min_cost_attribution_console(
            status=event.status,
            reason_code=event.reason_code,
            symbol=data.get("display_symbol") or event.symbol,
            attribution=data.get("attribution"),
            old_min_cost=data.get("old_min_cost"),
            new_min_cost=data.get("new_min_cost"),
            expected_asset_id=data.get("expected_asset_id"),
            reported_asset_id=data.get("reported_asset_id"),
            status_count=data.get("status_count"),
            cycle_id=event.cycle_id,
        )
    if event.event_type == EventTypes.EMA_FALLBACK_USED:
        return format_ema_fallback_console(event.data)
    if event.event_type == EventTypes.EMA_RMS_READ_FAILED:
        return format_rms_read_failed_console(event.data)
    if event.event_type == EventTypes.EMA_RMS_DEGRADED_INPUTS:
        return format_rms_degraded_inputs_console(event.data)
    if event.event_type == EventTypes.EMA_UNAVAILABLE:
        return format_ema_unavailable_console(event.data)
    if event.event_type == EventTypes.FORAGER_ELIGIBILITY_CHANGED:
        return format_forager_eligibility_console(event.data)
    if (
        event.event_type == EventTypes.EXECUTION_CREATE_SKIPPED
        and event.reason_code in _PRE_CREATE_SKIP_REASON_CODES
    ):
        return _format_pre_create_skip_console(event)
    if event.event_type == EventTypes.STATE_REFRESH_TIMING:
        data = event.data if isinstance(event.data, Mapping) else {}
        return format_state_refresh_timing_console(data)
    if event.event_type == EventTypes.TRAILING_STATUS:
        trailing_status = _format_console_trailing_status(event)
        if trailing_status is not None:
            return trailing_status
    base = f"[{_console_tag(event)}]"
    status = event.status
    order_wave = event.event_type == EventTypes.ORDER_WAVE_COMPLETED
    if order_wave and status in {"deferred", "skipped"} and any(
        (_data_int(event.data, field) or 0) > 0
        for field in ("cancel_posted", "create_posted")
    ):
        status = "partially executed"
    if status:
        base += f" {status}"
    if order_wave and event.reason_code:
        base += f" reason={event.reason_code}"
    if event.cycle_id and not order_wave:
        base += f" cycle={event.cycle_id}"
    for part in _console_data_summary(event):
        base += f" {part}"
    if event.symbol:
        base += f" symbol={event.symbol}"
    if event.pside:
        base += f" pside={event.pside}"
    if event.reason_code and not order_wave:
        base += f" reason={event.reason_code}"
    if event.message:
        base += f" {event.message}"
    return base


def hsl_observation_can_be_superseded(data: Mapping) -> bool:
    """Recognize expiry without a concurrent account, candle, or scope warning."""
    counts = data.get("counts")
    sources = data.get("candle_sources")
    raw_pending = data.get("raw_pending_scope_count", 0)
    return (
        data.get("observation_status") == "stale"
        and data.get("stale_reasons") == ["input_expired"]
        and data.get("account_unavailable") == []
        and data.get("unavailable_scope") is None
        and isinstance(counts, Mapping)
        and type(counts.get("red")) is int
        and counts["red"] == 0
        and type(counts.get("unavailable")) is int
        and counts["unavailable"] == 0
        and type(raw_pending) is int
        and raw_pending == 0
        and isinstance(sources, Mapping)
        and type(sources.get("failure_count")) is int
        and sources["failure_count"] == 0
    )


def _hsl_console_state(event: LiveEvent) -> tuple | None:
    """Opt in only complete producer-owned state; old/unknown payloads stay visible."""
    if event.event_type != EventTypes.HSL_STATUS or event.data.get("engine") != "hsl":
        return None
    data = event.data
    token = data.get("console_state")
    observation = data.get("observation_status")
    missing = data.get("account_unavailable")
    if (
        not isinstance(token, str)
        or re.fullmatch(r"[a-f0-9]{64}", token) is None
        or not isinstance(observation, str)
        or observation not in {"current", "stale", "diagnostic_unavailable"}
        or not isinstance(missing, list)
        or any(
            not isinstance(value, str)
            or value not in {"balance", "positions", "open_orders"}
            for value in missing
        )
    ):
        return None
    return (
        token,
        observation,
        tuple(sorted(missing)),
        event.level,
        event.status,
        hsl_observation_can_be_superseded(data),
    )


_HANDLER_WRITE_SEQ = itertools.count(1)


class _ConsoleDeliveryFailed(Exception):
    """Internal sentinel preventing ConsoleAdmission from advancing when every handler failed."""


class ConsoleSummarySink:
    def __init__(
        self,
        logger: logging.Logger | None = None,
        *,
        admission: ConsoleAdmission | None = None,
    ):
        self.logger = logger or logging.getLogger(__name__)
        self.admission = admission if admission is not None else ConsoleAdmission()
        self._replaced_hsl: OrderedDict[tuple, tuple[int, int]] = OrderedDict()

    @staticmethod
    def _apply_filter_record(
        filterer: logging.Filterer, record: logging.LogRecord
    ) -> logging.LogRecord | None:
        """Apply Python 3.12+ filter semantics, preserving replacement LogRecords."""
        result = filterer.filter(record)
        if not result:
            return None
        if isinstance(result, logging.LogRecord):
            return result
        return record

    @staticmethod
    def _emit_record_to_handler(
        handler: logging.Handler,
        record: logging.LogRecord,
        *,
        on_error: Callable[[logging.Handler, Exception], None] | None = None,
    ) -> tuple[bool, int]:
        """Emit one record to a single handler, returning (delivered, lock_ordered_write_seq)."""
        if record.levelno < handler.level:
            return False, 0
        try:
            target_record = ConsoleSummarySink._apply_filter_record(handler, record)
        except Exception as exc:
            if on_error is not None:
                on_error(handler, exc)
            return False, 0
        if target_record is None:
            return False, 0
        if not hasattr(handler, "__dict__"):
            try:
                handler.handle(target_record)
                return True, next(_HANDLER_WRITE_SEQ)
            except Exception as exc:
                if on_error is not None:
                    on_error(handler, exc)
                return False, 0
        errored = False
        raised_exc: Exception | None = None
        write_seq = 0
        handler.acquire()
        try:
            had_instance_attr = "handleError" in handler.__dict__
            prev_instance_attr = handler.__dict__.get("handleError")
            orig_handle_error = handler.handleError

            def _safe_orig_handle_error(rec):
                try:
                    orig_handle_error(rec)
                except Exception:
                    pass

            def _track_handle_error(rec):
                nonlocal errored, raised_exc
                errored = True
                active_exc = sys.exc_info()[1]
                if isinstance(active_exc, Exception) and raised_exc is None:
                    raised_exc = active_exc
                if on_error is None:
                    _safe_orig_handle_error(rec)

            handler.handleError = _track_handle_error
            try:
                handler.emit(target_record)
            except RecursionError:
                raise
            except Exception as exc:
                errored = True
                raised_exc = exc
            finally:
                if not errored:
                    write_seq = next(_HANDLER_WRITE_SEQ)
                if had_instance_attr:
                    handler.__dict__["handleError"] = prev_instance_attr
                else:
                    handler.__dict__.pop("handleError", None)
        finally:
            handler.release()
        if errored and on_error is not None:
            on_error(
                handler,
                raised_exc if raised_exc is not None else RuntimeError("console handler failed"),
            )
        return (not errored), write_seq

    def _attached_handlers(self) -> tuple[logging.Handler, ...]:
        """Return ordered attached logger handlers before per-handler level filtering."""
        logger = self.logger
        if not isinstance(logger, logging.Logger) or "log" in logger.__dict__:
            return ()
        if logger.disabled:
            return ()
        found = 0
        attached: list[logging.Handler] = []
        cur: logging.Logger | None = logger
        while cur is not None:
            for handler in cur.handlers:
                found += 1
                attached.append(handler)
            if not cur.propagate:
                break
            cur = cur.parent
        if found == 0:
            last_resort = logging.lastResort
            if last_resort is not None:
                attached.append(last_resort)
        return tuple(attached)

    def _log_checked_to_handlers(
        self,
        level: int,
        text: str,
        handlers: Sequence[logging.Handler],
    ) -> tuple[dict[int, bool], dict[int, int], bool]:
        """Emit one console record to explicit handlers after logger filtering."""
        logger = self.logger
        if not handlers or logger.disabled or not logger.isEnabledFor(level):
            return (
                {id(handler): False for handler in handlers},
                {id(handler): 0 for handler in handlers},
                False,
            )
        record = logger.makeRecord(logger.name, level, "(live_event)", 0, text, (), None)
        filtered = self._apply_filter_record(logger, record)
        if filtered is None:
            return (
                {id(handler): False for handler in handlers},
                {id(handler): 0 for handler in handlers},
                False,
            )
        results: dict[int, bool] = {}
        seqs: dict[int, int] = {}
        any_failed = False
        for handler in handlers:
            if filtered.levelno < handler.level:
                results[id(handler)] = False
                seqs[id(handler)] = 0
                continue
            ok, seq = self._emit_record_to_handler(handler, filtered)
            results[id(handler)] = ok
            seqs[id(handler)] = seq
            if not ok:
                any_failed = True
        return results, seqs, any_failed

    def _log_checked(self, level: int, text: str) -> bool:
        """Emit one console log record and report whether eligible handler delivery succeeded."""
        logger = self.logger
        if not isinstance(logger, logging.Logger) or "log" in logger.__dict__:
            logger.log(level, text)
            return True
        if logger.disabled or not logger.isEnabledFor(level):
            return False
        handlers = self._attached_handlers()
        if not handlers:
            return False
        results, _seqs, any_failed = self._log_checked_to_handlers(level, text, handlers)
        return any(results.values()) and not any_failed

    def _write_impl(
        self,
        event: LiveEvent,
        *,
        target_handlers: Sequence[logging.Handler] | None = None,
        on_handler_done: Callable[[int, bool, int], None] | None = None,
        on_error: Callable[[logging.Handler, Exception], None] | None = None,
    ) -> tuple[str | None, dict[int, int]]:
        key = (event.exchange, event.user, event.bot_id, event.event_type)
        state = _hsl_console_state(event)
        delivered_ok = True
        delivered_seqs: dict[int, int] = {}
        prepared_cache: dict[tuple[int, str], logging.LogRecord | None] = {}

        def _prepare_line(level: int, line: str) -> logging.LogRecord | None:
            cache_key = (level, line)
            if cache_key in prepared_cache:
                return prepared_cache[cache_key]
            logger = self.logger
            if (
                not isinstance(logger, logging.Logger)
                or "log" in logger.__dict__
                or logger.disabled
                or not logger.isEnabledFor(level)
            ):
                prepared_cache[cache_key] = None
                return None
            record = logger.makeRecord(
                logger.name, level, "(live_event)", 0, line, (), None
            )
            filtered = self._apply_filter_record(logger, record)
            prepared_cache[cache_key] = filtered
            return filtered

        def _deliver_aux_lines(
            lines: list[tuple[int, str]],
            handlers: Sequence[logging.Handler],
        ) -> None:
            logger = self.logger
            if not isinstance(logger, logging.Logger) or "log" in logger.__dict__:
                return
            prepared: list[logging.LogRecord | None] = []
            for level, line in lines:
                try:
                    prepared.append(_prepare_line(level, line))
                except Exception:
                    prepared.append(None)
            for handler in handlers:
                for filtered in prepared:
                    if filtered is None or filtered.levelno < handler.level:
                        continue
                    try:
                        self._emit_record_to_handler(
                            handler,
                            filtered,
                            on_error=lambda _h, _exc: None,
                        )
                    except Exception:
                        continue

        if (
            state is not None
            and (
                (event.level == "debug" and event.status == "succeeded")
                or (event.level == "warning" and event.status == "degraded")
            )
            and event.data.get("console_replaced_observation") is True
            and hsl_observation_can_be_superseded(event.data)
        ):
            age_ms = _data_int(event.data, "age_ms") or 0
            replaced_keys = (
                [(*key, id(handler)) for handler in target_handlers]
                if target_handlers is not None
                else [key]
            )
            max_entries = max(256, 256 * max(1, len(replaced_keys)))
            for r_key in replaced_keys:
                count, age = self._replaced_hsl.get(r_key, (0, 0))
                self._replaced_hsl[r_key] = (
                    min(count + 1, 999999),
                    max(age, age_ms),
                )
                self._replaced_hsl.move_to_end(r_key)
            while len(self._replaced_hsl) > max_entries:
                self._replaced_hsl.popitem(last=False)
            superseded_line = format_console_event(event)
            if target_handlers is not None:
                _deliver_aux_lines([(logging.DEBUG, superseded_line)], target_handlers)
            elif isinstance(self.logger, logging.Logger) and "log" not in self.logger.__dict__:
                _deliver_aux_lines([(logging.DEBUG, superseded_line)], self._attached_handlers())
            else:
                try:
                    self.logger.log(logging.DEBUG, superseded_line)
                except Exception:
                    pass
            return None, {}
        message = format_console_event(event)

        def _deliver_lines(
            lines: list[tuple[int, str]],
            *,
            handlers_override: Sequence[logging.Handler] | None = None,
        ) -> bool:
            nonlocal delivered_ok
            if not lines:
                return False
            effective_handlers = (
                handlers_override if handlers_override is not None else target_handlers
            )
            if effective_handlers is None:
                all_ok = True
                for level, line in lines:
                    if not self._log_checked(level, line):
                        all_ok = False
                        delivered_ok = False
                return all_ok
            logger = self.logger
            if not isinstance(logger, logging.Logger) or "log" in logger.__dict__:
                return False
            # Run logger-level admission & replacement filters once per unique
            # rendered line (shared across handlers in this write), then deliver
            # all lines per handler so each handler finalizes immediately with
            # its lock-ordered write sequence.
            prepared = [_prepare_line(level, line) for level, line in lines]
            any_handler_delivered = False
            for handler in effective_handlers:
                hid = id(handler)
                handler_ok = True
                last_seq = 0
                for filtered in prepared:
                    if filtered is None or filtered.levelno < handler.level:
                        handler_ok = False
                        continue
                    ok, seq = self._emit_record_to_handler(
                        handler, filtered, on_error=on_error
                    )
                    if not ok:
                        handler_ok = False
                    else:
                        last_seq = max(last_seq, seq)
                if handler_ok and last_seq > 0:
                    delivered_seqs[hid] = last_seq
                    any_handler_delivered = True
                else:
                    delivered_ok = False
                if on_handler_done is not None:
                    on_handler_done(hid, bool(handler_ok and last_seq > 0), last_seq)
            return any_handler_delivered

        def emit(text):
            if state is not None:
                # Equivalent historical replacement churn remains durable detail.
                # Keep reminder repeat suffixes on the primary line; auxiliary
                # replacement counts are emitted after admission commits.
                lines = [
                    (_logging_level(event.level), line)
                    for line in split_health_console(text, '[risk]')
                ]
                any_delivered = _deliver_lines(lines)
                if not any_delivered:
                    raise _ConsoleDeliveryFailed()
            else:
                if len(text) > 170 and event.level not in ('debug', 'trace'):
                    prefix = text.split(' ', 1)[0]
                    lines = [
                        (_logging_level(event.level), line)
                        for line in split_health_console(text, prefix)
                    ]
                else:
                    lines = [(_logging_level(event.level), text)]
                _deliver_lines(lines)

        if state is not None:
            key = (event.exchange, event.user, event.bot_id, event.event_type)
            if target_handlers is not None:
                any_written = False
                for handler in target_handlers:
                    hid = id(handler)
                    h_key = (*key, hid)

                    def _emit_for_handler(text, _handler=handler):
                        lines = [
                            (_logging_level(event.level), line)
                            for line in split_health_console(text, "[risk]")
                        ]
                        if not _deliver_lines(lines, handlers_override=(_handler,)):
                            raise _ConsoleDeliveryFailed()

                    try:
                        written = self.admission.write(
                            h_key,
                            state,
                            message,
                            _emit_for_handler,
                            reminder_seconds=(
                                300.0 if event.status == "degraded" else None
                            ),
                        )
                    except _ConsoleDeliveryFailed:
                        written = None
                    if written is not None and hid in delivered_seqs:
                        any_written = True
                        replaced = self._replaced_hsl.pop(h_key, None)
                        if replaced is not None:
                            count, age = replaced
                            _deliver_aux_lines(
                                [
                                    (
                                        logging.DEBUG,
                                        f"[risk] prior observations replaced; count={count} max_sample_age={age / 1000.:.1f}s",
                                    )
                                ],
                                (handler,),
                            )
                    elif on_handler_done is not None:
                        on_handler_done(hid, False, 0)
                return (message if delivered_ok and any_written else None), delivered_seqs
            try:
                written = self.admission.write(
                    key,
                    state,
                    message,
                    emit,
                    reminder_seconds=(
                        300.0
                        if event.status == "degraded"
                        else None
                    ),
                )
            except _ConsoleDeliveryFailed:
                return None, {}
            if written is not None:
                replaced = self._replaced_hsl.pop(key, None)
                if replaced is not None:
                    count, age = replaced
                    replaced_line = f"[risk] prior observations replaced; count={count} max_sample_age={age / 1000.:.1f}s"
                    if isinstance(self.logger, logging.Logger) and "log" not in self.logger.__dict__:
                        _deliver_aux_lines([(logging.DEBUG, replaced_line)], self._attached_handlers())
                    else:
                        try:
                            self.logger.log(logging.DEBUG, replaced_line)
                        except Exception:
                            pass
            return (written if delivered_ok else None), (delivered_seqs if written is not None else {})
        counts = event.data.get("filter_counts")
        cancel_first_only = (
            event.event_type == EventTypes.ORDER_WAVE_COMPLETED
            and isinstance(counts, Mapping)
            and counts == {ReasonCodes.ACCOUNT_CANCEL_FIRST_BARRIER: event.data.get("deferred_create")}
            and not any(event.data.get(key) for key in ("create_posted", "cancel_posted", "skipped_create", "skipped_cancel"))
        )
        if cancel_first_only or (
            event.event_type == EventTypes.STATE_REFRESH_TIMING
            and event.data.get("summary") is True
        ):
            _deliver_lines([(logging.DEBUG, message)])
        elif (
            event.event_type == EventTypes.HEALTH_SUMMARY
            and event.reason_code == ReasonCodes.PERIODIC_HEALTH_SUMMARY
        ):
            all_lines: list[tuple[int, str]] = []
            for chunk in split_health_console(message):
                if len(chunk) > 170 and event.level not in ('debug', 'trace'):
                    prefix = chunk.split(' ', 1)[0]
                    all_lines.extend(
                        (_logging_level(event.level), line)
                        for line in split_health_console(chunk, prefix)
                    )
                else:
                    all_lines.append((_logging_level(event.level), chunk))
            _deliver_lines(all_lines)
        elif event.event_type == EventTypes.UNSTUCK_STATUS:
            all_lines = []
            for chunk in message.splitlines():
                if len(chunk) > 170 and event.level not in ('debug', 'trace'):
                    prefix = chunk.split(' ', 1)[0]
                    all_lines.extend(
                        (_logging_level(event.level), line)
                        for line in split_health_console(chunk, prefix)
                    )
                else:
                    all_lines.append((_logging_level(event.level), chunk))
            _deliver_lines(all_lines)
        else:
            emit(message)
        return (message if delivered_ok else None), delivered_seqs

    def write(self, event: LiveEvent) -> str | None:
        written, _ = self._write_impl(event)
        return written

    def write_to_handlers(
        self,
        event: LiveEvent,
        handlers: Sequence[logging.Handler],
        *,
        on_handler_done: Callable[[int, bool, int], None] | None = None,
        on_error: Callable[[logging.Handler, Exception], None] | None = None,
    ) -> dict[int, int]:
        """Write one event only to the specified handlers and return delivered handler write_seqs."""
        _, delivered_seqs = self._write_impl(
            event,
            target_handlers=handlers,
            on_handler_done=on_handler_done,
            on_error=on_error,
        )
        return delivered_seqs


def _logging_level(level: str) -> int:
    if level == "critical":
        return logging.CRITICAL
    if level == "error":
        return logging.ERROR
    if level == "warning":
        return logging.WARNING
    if level == "debug":
        return logging.DEBUG
    trace_level = getattr(logging, "TRACE", 5)
    if level == "trace":
        return int(trace_level)
    return logging.INFO


@dataclass(frozen=True)
class _QueuedLiveEvent:
    event: LiveEvent
    enqueued_ns: int


@dataclass(frozen=True)
class _EventPipelineTimingWindow:
    started_ns: int
    ended_ns: int
    processed_count: int
    queue_wait_ns_total: int
    queue_wait_ns_max: int
    worker_service_ns_total: int
    worker_service_ns_max: int
    structured_sink_write_count: int
    structured_sink_service_ns_total: int
    structured_sink_service_ns_max: int
    monitor_sink_write_count: int
    monitor_sink_service_ns_total: int
    monitor_sink_service_ns_max: int
    monitor_prepare_ns_total: int
    monitor_prepare_ns_max: int
    monitor_publisher_lock_wait_ns_total: int
    monitor_publisher_lock_wait_ns_max: int
    monitor_publisher_rotation_ns_total: int
    monitor_publisher_rotation_ns_max: int
    monitor_publisher_persist_ns_total: int
    monitor_publisher_persist_ns_max: int
    monitor_publisher_maintenance_ns_total: int
    monitor_publisher_maintenance_ns_max: int
    monitor_publisher_manifest_checkpoint_count: int
    monitor_publisher_manifest_checkpoint_ns_total: int
    monitor_publisher_manifest_checkpoint_ns_max: int
    monitor_publisher_retention_run_count: int
    monitor_publisher_retention_ns_total: int
    monitor_publisher_retention_ns_max: int
    monitor_publisher_retention_thread_cpu_ns_total: int
    monitor_publisher_retention_thread_cpu_ns_max: int
    monitor_publisher_retention_non_cpu_ns_total: int
    monitor_publisher_retention_non_cpu_ns_max: int
    monitor_publisher_retention_inventory_ns_total: int
    monitor_publisher_retention_inventory_ns_max: int
    monitor_publisher_retention_age_filter_ns_total: int
    monitor_publisher_retention_age_filter_ns_max: int
    monitor_publisher_retention_cap_prune_ns_total: int
    monitor_publisher_retention_cap_prune_ns_max: int
    monitor_publisher_retention_age_unlink_ns_total: int
    monitor_publisher_retention_age_unlink_ns_max: int
    monitor_publisher_retention_cap_unlink_ns_total: int
    monitor_publisher_retention_cap_unlink_ns_max: int
    monitor_publisher_retention_inventory_entries_visited: int
    monitor_publisher_retention_inventory_candidates: int
    monitor_publisher_retention_age_deleted: int
    monitor_publisher_retention_cap_deleted: int


@dataclass
class _EventPipelineSinkWriteTiming:
    structured_sink_write_count: int = 0
    structured_sink_service_ns_total: int = 0
    structured_sink_service_ns_max: int = 0
    monitor_sink_write_count: int = 0
    monitor_sink_service_ns_total: int = 0
    monitor_sink_service_ns_max: int = 0
    monitor_prepare_ns_total: int = 0
    monitor_prepare_ns_max: int = 0
    monitor_publisher_lock_wait_ns_total: int = 0
    monitor_publisher_lock_wait_ns_max: int = 0
    monitor_publisher_rotation_ns_total: int = 0
    monitor_publisher_rotation_ns_max: int = 0
    monitor_publisher_persist_ns_total: int = 0
    monitor_publisher_persist_ns_max: int = 0
    monitor_publisher_maintenance_ns_total: int = 0
    monitor_publisher_maintenance_ns_max: int = 0
    monitor_publisher_manifest_checkpoint_count: int = 0
    monitor_publisher_manifest_checkpoint_ns_total: int = 0
    monitor_publisher_manifest_checkpoint_ns_max: int = 0
    monitor_publisher_retention_run_count: int = 0
    monitor_publisher_retention_ns_total: int = 0
    monitor_publisher_retention_ns_max: int = 0
    monitor_publisher_retention_thread_cpu_ns_total: int = 0
    monitor_publisher_retention_thread_cpu_ns_max: int = 0
    monitor_publisher_retention_non_cpu_ns_total: int = 0
    monitor_publisher_retention_non_cpu_ns_max: int = 0
    monitor_publisher_retention_inventory_ns_total: int = 0
    monitor_publisher_retention_inventory_ns_max: int = 0
    monitor_publisher_retention_age_filter_ns_total: int = 0
    monitor_publisher_retention_age_filter_ns_max: int = 0
    monitor_publisher_retention_cap_prune_ns_total: int = 0
    monitor_publisher_retention_cap_prune_ns_max: int = 0
    monitor_publisher_retention_age_unlink_ns_total: int = 0
    monitor_publisher_retention_age_unlink_ns_max: int = 0
    monitor_publisher_retention_cap_unlink_ns_total: int = 0
    monitor_publisher_retention_cap_unlink_ns_max: int = 0
    monitor_publisher_retention_inventory_entries_visited: int = 0
    monitor_publisher_retention_inventory_candidates: int = 0
    monitor_publisher_retention_age_deleted: int = 0
    monitor_publisher_retention_cap_deleted: int = 0

    def record(self, sink_name: str, service_ns: int) -> None:
        service_ns = max(0, int(service_ns))
        if sink_name == "structured":
            self.structured_sink_write_count += 1
            self.structured_sink_service_ns_total += service_ns
            self.structured_sink_service_ns_max = max(
                self.structured_sink_service_ns_max, service_ns
            )
        elif sink_name == "monitor":
            self.monitor_sink_write_count += 1
            self.monitor_sink_service_ns_total += service_ns
            self.monitor_sink_service_ns_max = max(
                self.monitor_sink_service_ns_max, service_ns
            )

    def record_monitor_phase_timing(self, timing: Mapping[str, int]) -> None:
        for source_key, field_prefix in (
            ("prepare_ns", "monitor_prepare_ns"),
            ("lock_wait_ns", "monitor_publisher_lock_wait_ns"),
            ("rotation_ns", "monitor_publisher_rotation_ns"),
            ("persist_ns", "monitor_publisher_persist_ns"),
            ("maintenance_ns", "monitor_publisher_maintenance_ns"),
        ):
            value_ns = max(0, int(timing.get(source_key, 0)))
            total_field = f"{field_prefix}_total"
            max_field = f"{field_prefix}_max"
            setattr(self, total_field, int(getattr(self, total_field)) + value_ns)
            setattr(self, max_field, max(int(getattr(self, max_field)), value_ns))
        for source_key, field_name in (
            (
                "manifest_checkpoint_count",
                "monitor_publisher_manifest_checkpoint_count",
            ),
            ("retention_run_count", "monitor_publisher_retention_run_count"),
            (
                "retention_inventory_entries_visited",
                "monitor_publisher_retention_inventory_entries_visited",
            ),
            (
                "retention_inventory_candidates",
                "monitor_publisher_retention_inventory_candidates",
            ),
            ("retention_age_deleted", "monitor_publisher_retention_age_deleted"),
            ("retention_cap_deleted", "monitor_publisher_retention_cap_deleted"),
        ):
            setattr(
                self,
                field_name,
                int(getattr(self, field_name)) + max(0, int(timing.get(source_key, 0))),
            )
        for source_key, field_prefix in (
            ("manifest_checkpoint_ns", "monitor_publisher_manifest_checkpoint_ns"),
            ("retention_ns", "monitor_publisher_retention_ns"),
            (
                "retention_thread_cpu_ns",
                "monitor_publisher_retention_thread_cpu_ns",
            ),
            (
                "retention_non_cpu_ns",
                "monitor_publisher_retention_non_cpu_ns",
            ),
            ("retention_inventory_ns", "monitor_publisher_retention_inventory_ns"),
            ("retention_age_filter_ns", "monitor_publisher_retention_age_filter_ns"),
            ("retention_cap_prune_ns", "monitor_publisher_retention_cap_prune_ns"),
            ("retention_age_unlink_ns", "monitor_publisher_retention_age_unlink_ns"),
            ("retention_cap_unlink_ns", "monitor_publisher_retention_cap_unlink_ns"),
        ):
            total_field = f"{field_prefix}_total"
            max_field = f"{field_prefix}_max"
            value_total_ns = max(0, int(timing.get(f"{source_key}_total", 0)))
            value_max_ns = max(0, int(timing.get(f"{source_key}_max", 0)))
            setattr(self, total_field, int(getattr(self, total_field)) + value_total_ns)
            setattr(self, max_field, max(int(getattr(self, max_field)), value_max_ns))


_QUEUE_DROP_REPORT_INTERVAL_SECONDS = 5.0
_QUEUE_DROP_REPORT_TYPE_LIMIT = 16
_COMPRESSION_BACKPRESSURE_WAKEUP = object()


class LiveEventPipeline:
    def __init__(
        self,
        *,
        context: LiveEventContext | None = None,
        routes: Mapping[str, EventRoute] | None = None,
        structured_sinks: Iterable[LiveEventSink] = (),
        monitor_sinks: Iterable[LiveEventSink] = (),
        console_sink: LiveEventSink | None = None,
        text_sink: LiveEventSink | None = None,
        queue_maxsize: int = 10_000,
        debug_profiles: Iterable[str] = (),
        start: bool = True,
    ):
        self.context = context or LiveEventContext()
        self.routes = dict(DEFAULT_ROUTES)
        if routes:
            self.routes.update(routes)
        self.structured_sinks = tuple(structured_sinks)
        self.monitor_sinks = tuple(monitor_sinks)
        self.console_sink = console_sink
        self.text_sink = text_sink
        self.debug_profiles = normalize_live_event_debug_profiles(debug_profiles)
        self.drop_counters: Counter[str] = Counter()
        self._unreported_queue_drops: Counter[str] = Counter()
        self.sink_error_counters: Counter[str] = Counter()
        self.degraded_events: deque[LiveEvent] = deque(maxlen=1_000)
        self._console_delivery_by_event_id: OrderedDict[str, bool] = OrderedDict()
        self._throttle_last_emit_ms: dict[tuple[Any, ...], int] = {}
        self._throttle_last_signature: dict[tuple[Any, ...], Any] = {}
        self._throttle_last_write_seq: dict[tuple[Any, ...], int] = {}
        self._throttle_inflight: dict[tuple[Any, ...], list[tuple[object, int, Any]]] = {}
        self._queue: queue.Queue[_QueuedLiveEvent | object | None] = queue.Queue(
            maxsize=queue_maxsize
        )
        self._stop = threading.Event()
        self._enqueue_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._compression_wakeup_queued = False
        self._timing_window_started_ns = time.monotonic_ns()
        self._timing_processed_count = 0
        self._timing_queue_wait_ns_total = 0
        self._timing_queue_wait_ns_max = 0
        self._timing_worker_service_ns_total = 0
        self._timing_worker_service_ns_max = 0
        self._timing_structured_sink_write_count = 0
        self._timing_structured_sink_service_ns_total = 0
        self._timing_structured_sink_service_ns_max = 0
        self._timing_monitor_sink_write_count = 0
        self._timing_monitor_sink_service_ns_total = 0
        self._timing_monitor_sink_service_ns_max = 0
        self._timing_monitor_prepare_ns_total = 0
        self._timing_monitor_prepare_ns_max = 0
        self._timing_monitor_publisher_lock_wait_ns_total = 0
        self._timing_monitor_publisher_lock_wait_ns_max = 0
        self._timing_monitor_publisher_rotation_ns_total = 0
        self._timing_monitor_publisher_rotation_ns_max = 0
        self._timing_monitor_publisher_persist_ns_total = 0
        self._timing_monitor_publisher_persist_ns_max = 0
        self._timing_monitor_publisher_maintenance_ns_total = 0
        self._timing_monitor_publisher_maintenance_ns_max = 0
        self._timing_monitor_publisher_manifest_checkpoint_count = 0
        self._timing_monitor_publisher_manifest_checkpoint_ns_total = 0
        self._timing_monitor_publisher_manifest_checkpoint_ns_max = 0
        self._timing_monitor_publisher_retention_run_count = 0
        self._timing_monitor_publisher_retention_ns_total = 0
        self._timing_monitor_publisher_retention_ns_max = 0
        self._timing_monitor_publisher_retention_thread_cpu_ns_total = 0
        self._timing_monitor_publisher_retention_thread_cpu_ns_max = 0
        self._timing_monitor_publisher_retention_non_cpu_ns_total = 0
        self._timing_monitor_publisher_retention_non_cpu_ns_max = 0
        self._timing_monitor_publisher_retention_inventory_ns_total = 0
        self._timing_monitor_publisher_retention_inventory_ns_max = 0
        self._timing_monitor_publisher_retention_age_filter_ns_total = 0
        self._timing_monitor_publisher_retention_age_filter_ns_max = 0
        self._timing_monitor_publisher_retention_cap_prune_ns_total = 0
        self._timing_monitor_publisher_retention_cap_prune_ns_max = 0
        self._timing_monitor_publisher_retention_age_unlink_ns_total = 0
        self._timing_monitor_publisher_retention_age_unlink_ns_max = 0
        self._timing_monitor_publisher_retention_cap_unlink_ns_total = 0
        self._timing_monitor_publisher_retention_cap_unlink_ns_max = 0
        self._timing_monitor_publisher_retention_inventory_entries_visited = 0
        self._timing_monitor_publisher_retention_inventory_candidates = 0
        self._timing_monitor_publisher_retention_age_deleted = 0
        self._timing_monitor_publisher_retention_cap_deleted = 0
        self._pending_timing_windows: dict[int, _EventPipelineTimingWindow] = {}
        self._next_timing_snapshot_token = 1
        self._worker: threading.Thread | None = None
        self._managed_compression_publishers: list[Any] = []
        for sink in self.monitor_sinks:
            if not isinstance(sink, MonitorEventSink):
                continue
            setter = getattr(
                sink.publisher, "_set_compression_backpressure_managed", None
            )
            if callable(setter):
                try:
                    setter(
                        True,
                        wake_callback=self._wake_for_compression_backpressure,
                    )
                except TypeError:
                    setter(True)
                self._managed_compression_publishers.append(sink.publisher)
        if start:
            self.start()

    def _wake_for_compression_backpressure(self) -> None:
        with self._enqueue_lock:
            if self._stop.is_set() or self._worker is None:
                return
            if self._compression_wakeup_queued:
                return
            try:
                self._queue.put_nowait(_COMPRESSION_BACKPRESSURE_WAKEUP)
            except queue.Full:
                return
            self._compression_wakeup_queued = True

    def _detach_managed_compression_publishers(self) -> None:
        with self._state_lock:
            publishers = list(self._managed_compression_publishers)
            self._managed_compression_publishers.clear()
        for publisher in publishers:
            setter = getattr(publisher, "_set_compression_backpressure_managed", None)
            if callable(setter):
                try:
                    setter(
                        False,
                        wake_callback=self._wake_for_compression_backpressure,
                    )
                except TypeError:
                    try:
                        setter(False)
                    except Exception:
                        pass
                except Exception:
                    pass

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._drain,
            name="live-event-pipeline",
            daemon=True,
        )
        self._worker.start()
        for publisher in self._managed_compression_publishers:
            checker = getattr(
                publisher, "has_unreported_compression_backpressure", None
            )
            if callable(checker) and checker():
                self._wake_for_compression_backpressure()
                break

    def route_for(self, event: LiveEvent) -> EventRoute:
        return self.routes.get(event.event_type, DEFAULT_ROUTE)

    def with_context_ids(self, **kwargs: str | None) -> LiveEventContext:
        self.context = self.context.with_ids(**kwargs)
        return self.context

    @staticmethod
    def _timing_ms(value_ns: int) -> float:
        return round(max(0, int(value_ns)) / 1_000_000.0, 3)

    def health_snapshot(self) -> dict[str, Any]:
        """Return best-effort operational counters for periodic health events."""
        snapshot, _token = self._health_snapshot(consume_timing=False)
        return snapshot

    def consume_timing_snapshot(self) -> tuple[dict[str, Any], int]:
        snapshot, token = self._health_snapshot(consume_timing=True)
        assert token is not None
        return snapshot, token

    def _health_snapshot(
        self, *, consume_timing: bool
    ) -> tuple[dict[str, Any], int | None]:
        try:
            queue_depth = int(self._queue.qsize())
        except (AttributeError, NotImplementedError, TypeError, ValueError):
            queue_depth = None
        try:
            unfinished_tasks = int(self._queue.unfinished_tasks)
        except (AttributeError, TypeError, ValueError):
            unfinished_tasks = None
        try:
            queue_maxsize = int(getattr(self._queue, "maxsize", 0) or 0)
        except (TypeError, ValueError):
            queue_maxsize = None
        with self._state_lock:
            drop_counts = dict(self.drop_counters)
            sink_error_counts = dict(self.sink_error_counters)
            degraded_count = len(self.degraded_events)
            timing_now_ns = time.monotonic_ns()
            timing_window = _EventPipelineTimingWindow(
                started_ns=int(self._timing_window_started_ns),
                ended_ns=int(timing_now_ns),
                processed_count=int(self._timing_processed_count),
                queue_wait_ns_total=int(self._timing_queue_wait_ns_total),
                queue_wait_ns_max=int(self._timing_queue_wait_ns_max),
                worker_service_ns_total=int(self._timing_worker_service_ns_total),
                worker_service_ns_max=int(self._timing_worker_service_ns_max),
                structured_sink_write_count=int(
                    self._timing_structured_sink_write_count
                ),
                structured_sink_service_ns_total=int(
                    self._timing_structured_sink_service_ns_total
                ),
                structured_sink_service_ns_max=int(
                    self._timing_structured_sink_service_ns_max
                ),
                monitor_sink_write_count=int(self._timing_monitor_sink_write_count),
                monitor_sink_service_ns_total=int(
                    self._timing_monitor_sink_service_ns_total
                ),
                monitor_sink_service_ns_max=int(
                    self._timing_monitor_sink_service_ns_max
                ),
                monitor_prepare_ns_total=int(self._timing_monitor_prepare_ns_total),
                monitor_prepare_ns_max=int(self._timing_monitor_prepare_ns_max),
                monitor_publisher_lock_wait_ns_total=int(
                    self._timing_monitor_publisher_lock_wait_ns_total
                ),
                monitor_publisher_lock_wait_ns_max=int(
                    self._timing_monitor_publisher_lock_wait_ns_max
                ),
                monitor_publisher_rotation_ns_total=int(
                    self._timing_monitor_publisher_rotation_ns_total
                ),
                monitor_publisher_rotation_ns_max=int(
                    self._timing_monitor_publisher_rotation_ns_max
                ),
                monitor_publisher_persist_ns_total=int(
                    self._timing_monitor_publisher_persist_ns_total
                ),
                monitor_publisher_persist_ns_max=int(
                    self._timing_monitor_publisher_persist_ns_max
                ),
                monitor_publisher_maintenance_ns_total=int(
                    self._timing_monitor_publisher_maintenance_ns_total
                ),
                monitor_publisher_maintenance_ns_max=int(
                    self._timing_monitor_publisher_maintenance_ns_max
                ),
                monitor_publisher_manifest_checkpoint_count=int(
                    self._timing_monitor_publisher_manifest_checkpoint_count
                ),
                monitor_publisher_manifest_checkpoint_ns_total=int(
                    self._timing_monitor_publisher_manifest_checkpoint_ns_total
                ),
                monitor_publisher_manifest_checkpoint_ns_max=int(
                    self._timing_monitor_publisher_manifest_checkpoint_ns_max
                ),
                monitor_publisher_retention_run_count=int(
                    self._timing_monitor_publisher_retention_run_count
                ),
                monitor_publisher_retention_ns_total=int(
                    self._timing_monitor_publisher_retention_ns_total
                ),
                monitor_publisher_retention_ns_max=int(
                    self._timing_monitor_publisher_retention_ns_max
                ),
                monitor_publisher_retention_thread_cpu_ns_total=int(
                    self._timing_monitor_publisher_retention_thread_cpu_ns_total
                ),
                monitor_publisher_retention_thread_cpu_ns_max=int(
                    self._timing_monitor_publisher_retention_thread_cpu_ns_max
                ),
                monitor_publisher_retention_non_cpu_ns_total=int(
                    self._timing_monitor_publisher_retention_non_cpu_ns_total
                ),
                monitor_publisher_retention_non_cpu_ns_max=int(
                    self._timing_monitor_publisher_retention_non_cpu_ns_max
                ),
                monitor_publisher_retention_inventory_ns_total=int(
                    self._timing_monitor_publisher_retention_inventory_ns_total
                ),
                monitor_publisher_retention_inventory_ns_max=int(
                    self._timing_monitor_publisher_retention_inventory_ns_max
                ),
                monitor_publisher_retention_age_filter_ns_total=int(
                    self._timing_monitor_publisher_retention_age_filter_ns_total
                ),
                monitor_publisher_retention_age_filter_ns_max=int(
                    self._timing_monitor_publisher_retention_age_filter_ns_max
                ),
                monitor_publisher_retention_cap_prune_ns_total=int(
                    self._timing_monitor_publisher_retention_cap_prune_ns_total
                ),
                monitor_publisher_retention_cap_prune_ns_max=int(
                    self._timing_monitor_publisher_retention_cap_prune_ns_max
                ),
                monitor_publisher_retention_age_unlink_ns_total=int(
                    self._timing_monitor_publisher_retention_age_unlink_ns_total
                ),
                monitor_publisher_retention_age_unlink_ns_max=int(
                    self._timing_monitor_publisher_retention_age_unlink_ns_max
                ),
                monitor_publisher_retention_cap_unlink_ns_total=int(
                    self._timing_monitor_publisher_retention_cap_unlink_ns_total
                ),
                monitor_publisher_retention_cap_unlink_ns_max=int(
                    self._timing_monitor_publisher_retention_cap_unlink_ns_max
                ),
                monitor_publisher_retention_inventory_entries_visited=int(
                    self._timing_monitor_publisher_retention_inventory_entries_visited
                ),
                monitor_publisher_retention_inventory_candidates=int(
                    self._timing_monitor_publisher_retention_inventory_candidates
                ),
                monitor_publisher_retention_age_deleted=int(
                    self._timing_monitor_publisher_retention_age_deleted
                ),
                monitor_publisher_retention_cap_deleted=int(
                    self._timing_monitor_publisher_retention_cap_deleted
                ),
            )
            timing_snapshot_token = None
            if consume_timing:
                timing_snapshot_token = int(self._next_timing_snapshot_token)
                self._next_timing_snapshot_token += 1
                self._pending_timing_windows[timing_snapshot_token] = timing_window
                self._timing_window_started_ns = int(timing_now_ns)
                self._timing_processed_count = 0
                self._timing_queue_wait_ns_total = 0
                self._timing_queue_wait_ns_max = 0
                self._timing_worker_service_ns_total = 0
                self._timing_worker_service_ns_max = 0
                self._timing_structured_sink_write_count = 0
                self._timing_structured_sink_service_ns_total = 0
                self._timing_structured_sink_service_ns_max = 0
                self._timing_monitor_sink_write_count = 0
                self._timing_monitor_sink_service_ns_total = 0
                self._timing_monitor_sink_service_ns_max = 0
                self._timing_monitor_prepare_ns_total = 0
                self._timing_monitor_prepare_ns_max = 0
                self._timing_monitor_publisher_lock_wait_ns_total = 0
                self._timing_monitor_publisher_lock_wait_ns_max = 0
                self._timing_monitor_publisher_rotation_ns_total = 0
                self._timing_monitor_publisher_rotation_ns_max = 0
                self._timing_monitor_publisher_persist_ns_total = 0
                self._timing_monitor_publisher_persist_ns_max = 0
                self._timing_monitor_publisher_maintenance_ns_total = 0
                self._timing_monitor_publisher_maintenance_ns_max = 0
                self._timing_monitor_publisher_manifest_checkpoint_count = 0
                self._timing_monitor_publisher_manifest_checkpoint_ns_total = 0
                self._timing_monitor_publisher_manifest_checkpoint_ns_max = 0
                self._timing_monitor_publisher_retention_run_count = 0
                self._timing_monitor_publisher_retention_ns_total = 0
                self._timing_monitor_publisher_retention_ns_max = 0
                self._timing_monitor_publisher_retention_thread_cpu_ns_total = 0
                self._timing_monitor_publisher_retention_thread_cpu_ns_max = 0
                self._timing_monitor_publisher_retention_non_cpu_ns_total = 0
                self._timing_monitor_publisher_retention_non_cpu_ns_max = 0
                self._timing_monitor_publisher_retention_inventory_ns_total = 0
                self._timing_monitor_publisher_retention_inventory_ns_max = 0
                self._timing_monitor_publisher_retention_age_filter_ns_total = 0
                self._timing_monitor_publisher_retention_age_filter_ns_max = 0
                self._timing_monitor_publisher_retention_cap_prune_ns_total = 0
                self._timing_monitor_publisher_retention_cap_prune_ns_max = 0
                self._timing_monitor_publisher_retention_age_unlink_ns_total = 0
                self._timing_monitor_publisher_retention_age_unlink_ns_max = 0
                self._timing_monitor_publisher_retention_cap_unlink_ns_total = 0
                self._timing_monitor_publisher_retention_cap_unlink_ns_max = 0
                self._timing_monitor_publisher_retention_inventory_entries_visited = 0
                self._timing_monitor_publisher_retention_inventory_candidates = 0
                self._timing_monitor_publisher_retention_age_deleted = 0
                self._timing_monitor_publisher_retention_cap_deleted = 0
        snapshot: dict[str, Any] = {
            "event_queue_depth": queue_depth,
            "event_queue_maxsize": queue_maxsize,
            "event_queue_unfinished_tasks": unfinished_tasks,
            "event_dropped_total": int(sum(drop_counts.values())),
            "event_drop_counts": drop_counts,
            "event_sink_error_total": int(sum(sink_error_counts.values())),
            "event_sink_error_counts": sink_error_counts,
            "event_degraded_count": int(degraded_count),
            "event_pipeline_stopping": bool(self._stop.is_set()),
            "event_pipeline_worker_alive": bool(
                self._worker is not None and self._worker.is_alive()
            ),
            "event_pipeline_timing_window_ms": self._timing_ms(
                max(0, timing_window.ended_ns - timing_window.started_ns)
            ),
            "event_pipeline_processed_count": timing_window.processed_count,
            "event_queue_wait_ms_total": self._timing_ms(
                timing_window.queue_wait_ns_total
            ),
            "event_queue_wait_ms_max": self._timing_ms(timing_window.queue_wait_ns_max),
            "event_worker_service_ms_total": self._timing_ms(
                timing_window.worker_service_ns_total
            ),
            "event_worker_service_ms_max": self._timing_ms(
                timing_window.worker_service_ns_max
            ),
            "event_structured_sink_write_count": timing_window.structured_sink_write_count,
            "event_structured_sink_service_ms_total": self._timing_ms(
                timing_window.structured_sink_service_ns_total
            ),
            "event_structured_sink_service_ms_max": self._timing_ms(
                timing_window.structured_sink_service_ns_max
            ),
            "event_monitor_sink_write_count": timing_window.monitor_sink_write_count,
            "event_monitor_sink_service_ms_total": self._timing_ms(
                timing_window.monitor_sink_service_ns_total
            ),
            "event_monitor_sink_service_ms_max": self._timing_ms(
                timing_window.monitor_sink_service_ns_max
            ),
            "event_monitor_prepare_ms_total": self._timing_ms(
                timing_window.monitor_prepare_ns_total
            ),
            "event_monitor_prepare_ms_max": self._timing_ms(
                timing_window.monitor_prepare_ns_max
            ),
            "event_monitor_publisher_lock_wait_ms_total": self._timing_ms(
                timing_window.monitor_publisher_lock_wait_ns_total
            ),
            "event_monitor_publisher_lock_wait_ms_max": self._timing_ms(
                timing_window.monitor_publisher_lock_wait_ns_max
            ),
            "event_monitor_publisher_rotation_ms_total": self._timing_ms(
                timing_window.monitor_publisher_rotation_ns_total
            ),
            "event_monitor_publisher_rotation_ms_max": self._timing_ms(
                timing_window.monitor_publisher_rotation_ns_max
            ),
            "event_monitor_publisher_persist_ms_total": self._timing_ms(
                timing_window.monitor_publisher_persist_ns_total
            ),
            "event_monitor_publisher_persist_ms_max": self._timing_ms(
                timing_window.monitor_publisher_persist_ns_max
            ),
            "event_monitor_publisher_maintenance_ms_total": self._timing_ms(
                timing_window.monitor_publisher_maintenance_ns_total
            ),
            "event_monitor_publisher_maintenance_ms_max": self._timing_ms(
                timing_window.monitor_publisher_maintenance_ns_max
            ),
            "event_monitor_publisher_manifest_checkpoint_count": (
                timing_window.monitor_publisher_manifest_checkpoint_count
            ),
            "event_monitor_publisher_manifest_checkpoint_ms_total": self._timing_ms(
                timing_window.monitor_publisher_manifest_checkpoint_ns_total
            ),
            "event_monitor_publisher_manifest_checkpoint_ms_max": self._timing_ms(
                timing_window.monitor_publisher_manifest_checkpoint_ns_max
            ),
            "event_monitor_publisher_retention_run_count": (
                timing_window.monitor_publisher_retention_run_count
            ),
            "event_monitor_publisher_retention_ms_total": self._timing_ms(
                timing_window.monitor_publisher_retention_ns_total
            ),
            "event_monitor_publisher_retention_ms_max": self._timing_ms(
                timing_window.monitor_publisher_retention_ns_max
            ),
            "event_monitor_publisher_retention_thread_cpu_ms_total": self._timing_ms(
                timing_window.monitor_publisher_retention_thread_cpu_ns_total
            ),
            "event_monitor_publisher_retention_thread_cpu_ms_max": self._timing_ms(
                timing_window.monitor_publisher_retention_thread_cpu_ns_max
            ),
            "event_monitor_publisher_retention_non_cpu_ms_total": self._timing_ms(
                timing_window.monitor_publisher_retention_non_cpu_ns_total
            ),
            "event_monitor_publisher_retention_non_cpu_ms_max": self._timing_ms(
                timing_window.monitor_publisher_retention_non_cpu_ns_max
            ),
            "event_monitor_publisher_retention_inventory_ms_total": self._timing_ms(
                timing_window.monitor_publisher_retention_inventory_ns_total
            ),
            "event_monitor_publisher_retention_inventory_ms_max": self._timing_ms(
                timing_window.monitor_publisher_retention_inventory_ns_max
            ),
            "event_monitor_publisher_retention_age_filter_ms_total": self._timing_ms(
                timing_window.monitor_publisher_retention_age_filter_ns_total
            ),
            "event_monitor_publisher_retention_age_filter_ms_max": self._timing_ms(
                timing_window.monitor_publisher_retention_age_filter_ns_max
            ),
            "event_monitor_publisher_retention_cap_prune_ms_total": self._timing_ms(
                timing_window.monitor_publisher_retention_cap_prune_ns_total
            ),
            "event_monitor_publisher_retention_cap_prune_ms_max": self._timing_ms(
                timing_window.monitor_publisher_retention_cap_prune_ns_max
            ),
            "event_monitor_publisher_retention_age_unlink_ms_total": self._timing_ms(
                timing_window.monitor_publisher_retention_age_unlink_ns_total
            ),
            "event_monitor_publisher_retention_age_unlink_ms_max": self._timing_ms(
                timing_window.monitor_publisher_retention_age_unlink_ns_max
            ),
            "event_monitor_publisher_retention_cap_unlink_ms_total": self._timing_ms(
                timing_window.monitor_publisher_retention_cap_unlink_ns_total
            ),
            "event_monitor_publisher_retention_cap_unlink_ms_max": self._timing_ms(
                timing_window.monitor_publisher_retention_cap_unlink_ns_max
            ),
            "event_monitor_publisher_retention_inventory_entries_visited": (
                timing_window.monitor_publisher_retention_inventory_entries_visited
            ),
            "event_monitor_publisher_retention_inventory_candidates": (
                timing_window.monitor_publisher_retention_inventory_candidates
            ),
            "event_monitor_publisher_retention_age_deleted": (
                timing_window.monitor_publisher_retention_age_deleted
            ),
            "event_monitor_publisher_retention_cap_deleted": (
                timing_window.monitor_publisher_retention_cap_deleted
            ),
        }
        compression_queue_depth = 0
        compression_queue_maxsize = 0
        compression_active = False
        compression_skipped_total = 0
        compression_skipped_by_category: dict[str, int] = {}
        has_compression_stats = False
        for sink in self.monitor_sinks:
            if not isinstance(sink, MonitorEventSink):
                continue
            stats_fn = getattr(sink.publisher, "health_stats", None)
            if not callable(stats_fn):
                continue
            try:
                stats = stats_fn()
            except Exception:
                continue
            if not isinstance(stats, Mapping):
                continue
            has_compression_stats = True
            compression_queue_depth += max(
                0, int(stats.get("compression_queue_depth", 0) or 0)
            )
            compression_queue_maxsize += max(
                0, int(stats.get("compression_queue_maxsize", 0) or 0)
            )
            compression_active = compression_active or bool(
                stats.get("compression_active", False)
            )
            compression_skipped_total += max(
                0, int(stats.get("compression_skipped_total", 0) or 0)
            )
            raw_cats = stats.get("compression_skipped_by_category")
            if isinstance(raw_cats, Mapping):
                for cat, cnt in raw_cats.items():
                    key = str(cat)
                    compression_skipped_by_category[key] = (
                        compression_skipped_by_category.get(key, 0)
                        + max(0, int(cnt or 0))
                    )
        if has_compression_stats:
            snapshot["event_monitor_compression_queue_depth"] = compression_queue_depth
            snapshot["event_monitor_compression_queue_maxsize"] = (
                compression_queue_maxsize
            )
            snapshot["event_monitor_compression_active"] = compression_active
            snapshot["event_monitor_compression_skipped_total"] = (
                compression_skipped_total
            )
            snapshot["event_monitor_compression_skipped_by_category"] = dict(
                sorted(compression_skipped_by_category.items())
            )
        return (
            {key: value for key, value in snapshot.items() if value is not None},
            timing_snapshot_token,
        )

    def confirm_timing_snapshot(self, token: int) -> None:
        with self._state_lock:
            self._pending_timing_windows.pop(int(token), None)

    def restore_timing_snapshot(self, token: int) -> None:
        with self._state_lock:
            pending = self._pending_timing_windows.pop(int(token), None)
            if pending is not None:
                self._restore_timing_window_locked(pending)

    def _restore_timing_window_locked(
        self, pending: _EventPipelineTimingWindow
    ) -> None:
        self._timing_window_started_ns = min(
            int(pending.started_ns), int(self._timing_window_started_ns)
        )
        self._timing_processed_count += int(pending.processed_count)
        self._timing_queue_wait_ns_total += int(pending.queue_wait_ns_total)
        self._timing_queue_wait_ns_max = max(
            self._timing_queue_wait_ns_max, int(pending.queue_wait_ns_max)
        )
        self._timing_worker_service_ns_total += int(pending.worker_service_ns_total)
        self._timing_worker_service_ns_max = max(
            self._timing_worker_service_ns_max, int(pending.worker_service_ns_max)
        )
        self._timing_structured_sink_write_count += int(
            pending.structured_sink_write_count
        )
        self._timing_structured_sink_service_ns_total += int(
            pending.structured_sink_service_ns_total
        )
        self._timing_structured_sink_service_ns_max = max(
            self._timing_structured_sink_service_ns_max,
            int(pending.structured_sink_service_ns_max),
        )
        self._timing_monitor_sink_write_count += int(pending.monitor_sink_write_count)
        self._timing_monitor_sink_service_ns_total += int(
            pending.monitor_sink_service_ns_total
        )
        self._timing_monitor_sink_service_ns_max = max(
            self._timing_monitor_sink_service_ns_max,
            int(pending.monitor_sink_service_ns_max),
        )
        for field_name in (
            "monitor_prepare_ns_total",
            "monitor_publisher_lock_wait_ns_total",
            "monitor_publisher_rotation_ns_total",
            "monitor_publisher_persist_ns_total",
            "monitor_publisher_maintenance_ns_total",
            "monitor_publisher_manifest_checkpoint_count",
            "monitor_publisher_manifest_checkpoint_ns_total",
            "monitor_publisher_retention_run_count",
            "monitor_publisher_retention_ns_total",
            "monitor_publisher_retention_thread_cpu_ns_total",
            "monitor_publisher_retention_non_cpu_ns_total",
            "monitor_publisher_retention_inventory_ns_total",
            "monitor_publisher_retention_age_filter_ns_total",
            "monitor_publisher_retention_cap_prune_ns_total",
            "monitor_publisher_retention_age_unlink_ns_total",
            "monitor_publisher_retention_cap_unlink_ns_total",
            "monitor_publisher_retention_inventory_entries_visited",
            "monitor_publisher_retention_inventory_candidates",
            "monitor_publisher_retention_age_deleted",
            "monitor_publisher_retention_cap_deleted",
        ):
            setattr(
                self,
                f"_timing_{field_name}",
                int(getattr(self, f"_timing_{field_name}"))
                + int(getattr(pending, field_name)),
            )
        for field_name in (
            "monitor_prepare_ns_max",
            "monitor_publisher_lock_wait_ns_max",
            "monitor_publisher_rotation_ns_max",
            "monitor_publisher_persist_ns_max",
            "monitor_publisher_maintenance_ns_max",
            "monitor_publisher_manifest_checkpoint_ns_max",
            "monitor_publisher_retention_ns_max",
            "monitor_publisher_retention_thread_cpu_ns_max",
            "monitor_publisher_retention_non_cpu_ns_max",
            "monitor_publisher_retention_inventory_ns_max",
            "monitor_publisher_retention_age_filter_ns_max",
            "monitor_publisher_retention_cap_prune_ns_max",
            "monitor_publisher_retention_age_unlink_ns_max",
            "monitor_publisher_retention_cap_unlink_ns_max",
        ):
            setattr(
                self,
                f"_timing_{field_name}",
                max(
                    int(getattr(self, f"_timing_{field_name}")),
                    int(getattr(pending, field_name)),
                ),
            )

    def emit(
        self,
        event: LiveEvent | Mapping[str, Any],
        *,
        require_enqueue: bool = False,
        defer_sync_sinks_until_enqueued: bool = False,
        **overrides: Any,
    ) -> LiveEvent | None:
        require_enqueue = bool(require_enqueue or defer_sync_sinks_until_enqueued)
        if isinstance(event, LiveEvent):
            live_event = event
            revalidated = False
        else:
            live_event = LiveEvent(**dict(event))
            revalidated = True
        if overrides:
            live_event = replace(live_event, **overrides)
            revalidated = True
        contextual_event = live_event.with_context(self.context)
        if contextual_event is not live_event:
            revalidated = True
        live_event = contextual_event
        if not revalidated:
            live_event = replace(live_event, data=live_event.data)
        route = self.route_for(live_event)
        if not defer_sync_sinks_until_enqueued:
            self._emit_sync_sinks(live_event, route)
        enqueued = True
        if route.structured or route.monitor:
            with self._enqueue_lock:
                if self._stop.is_set():
                    enqueued = False
                    dropped_event_type = bounded_diagnostic_event_type(
                        live_event.event_type
                    )
                    with self._state_lock:
                        self.drop_counters[dropped_event_type] += 1
                    self._record_degraded(
                        reason_code=ReasonCodes.SINK_PIPELINE_CLOSING,
                        message=(
                            "live event pipeline closing; dropped "
                            f"{dropped_event_type}"
                        ),
                        data={"dropped_event_type": dropped_event_type},
                    )
                else:
                    try:
                        self._queue.put_nowait(
                            _QueuedLiveEvent(
                                event=live_event,
                                enqueued_ns=time.monotonic_ns(),
                            )
                        )
                    except queue.Full:
                        enqueued = False
                        dropped_event_type = bounded_diagnostic_event_type(
                            live_event.event_type
                        )
                        with self._state_lock:
                            self.drop_counters[dropped_event_type] += 1
                            self._unreported_queue_drops[dropped_event_type] += 1
        if require_enqueue and not enqueued:
            return None
        if defer_sync_sinks_until_enqueued:
            self._emit_sync_sinks(live_event, route)
        return live_event

    def _record_console_delivery(self, event_id: str, delivered: bool) -> None:
        with self._state_lock:
            self._console_delivery_by_event_id[event_id] = bool(delivered)
            self._console_delivery_by_event_id.move_to_end(event_id)
            while len(self._console_delivery_by_event_id) > 256:
                self._console_delivery_by_event_id.popitem(last=False)

    def was_delivered_to_console(self, event: LiveEvent | str | None) -> bool:
        """Return whether a specific emitted event reached the console sink."""
        if event is None:
            return False
        event_id = event.event_id if isinstance(event, LiveEvent) else str(event)
        with self._state_lock:
            return bool(self._console_delivery_by_event_id.get(event_id, False))

    def _emit_sync_sinks(self, live_event: LiveEvent, route: EventRoute) -> None:
        console_delivered = False
        if (
            route.console
            and self.console_sink is not None
            and _console_sink_event_visible(live_event)
        ):
            use_per_handler = (
                isinstance(self.console_sink, ConsoleSummarySink)
                and type(self.console_sink).write is ConsoleSummarySink.write
            )
            attached_handlers = (
                self.console_sink._attached_handlers()
                if use_per_handler
                else ()
            )
            if attached_handlers:
                allowed_entries: list[
                    tuple[logging.Handler, Callable[..., None] | None]
                ] = []
                for handler in attached_handlers:
                    allowed, finish_handler = self._prepare_throttled_sink(
                        f"console:handler:{id(handler)}", live_event, route
                    )
                    if allowed:
                        allowed_entries.append((handler, finish_handler))
                if allowed_entries:
                    finish_by_hid = {
                        id(handler): finish_handler
                        for handler, finish_handler in allowed_entries
                    }
                    finalized_hids: set[int] = set()

                    def _on_handler_done(hid: int, delivered: bool, write_seq: int) -> None:
                        nonlocal console_delivered
                        if hid in finalized_hids:
                            return
                        finalized_hids.add(hid)
                        if delivered:
                            console_delivered = True
                        fn = finish_by_hid.get(hid)
                        if fn is not None:
                            fn(delivered, write_seq)

                    delivered_seqs: dict[int, int] = {}
                    try:
                        delivered_seqs = self._write_console_sink_to_handlers(
                            live_event,
                            [handler for handler, _ in allowed_entries],
                            on_handler_done=_on_handler_done,
                        )
                    finally:
                        for handler, finish_handler in allowed_entries:
                            hid = id(handler)
                            if hid in finalized_hids:
                                continue
                            finalized_hids.add(hid)
                            seq = delivered_seqs.get(hid, 0)
                            delivered = seq > 0
                            if delivered:
                                console_delivered = True
                            if finish_handler is not None:
                                finish_handler(delivered, seq)
            else:
                allowed, finish_console = self._prepare_throttled_sink(
                    "console", live_event, route
                )
                if allowed:
                    try:
                        console_delivered = self._write_console_sink(live_event)
                    finally:
                        if finish_console is not None:
                            finish_console(console_delivered)
        self._record_console_delivery(live_event.event_id, console_delivered)
        if (
            route.text
            and self.text_sink is not None
            and _operator_sink_event_visible(live_event)
        ):
            allowed, finish_text = self._prepare_throttled_sink("text", live_event, route)
            if allowed:
                text_delivered = False
                try:
                    text_delivered = self._write_text_sink(live_event)
                finally:
                    if finish_text is not None:
                        finish_text(text_delivered)

    def _should_emit_throttled_sink(
        self, sink_name: str, event: LiveEvent, route: EventRoute
    ) -> bool:
        allowed, finish = self._prepare_throttled_sink(sink_name, event, route)
        if allowed and finish is not None:
            finish(True)
        return allowed

    def _prepare_throttled_sink(
        self, sink_name: str, event: LiveEvent, route: EventRoute
    ) -> tuple[bool, Callable[[bool], None] | None]:
        interval_ms = int(route.throttle_interval_ms or 0)
        if event.event_type == EventTypes.EXECUTION_CREATE_SKIPPED and event.reason_code == ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED:
            interval_ms = 900_000
        is_loss_gate_resting_close = bool(
            event.event_type == EventTypes.RESTING_CLOSE_PRESERVED
            and event.reason_code == ReasonCodes.REALIZED_LOSS_GATE_BLOCKED
        )
        if is_loss_gate_resting_close:
            interval_ms = RESTING_CLOSE_PRESERVED_REMINDER_MS
        is_ema_managed_or_held = bool(
            event.event_type == EventTypes.EMA_UNAVAILABLE
            and (
                event.data.get("action") == "scope_consumers_in_rust"
                or event.data.get("scope") in {"managed", "held_post_prep"}
            )
        )
        ema_transition = (
            event.data.get("transition")
            if event.event_type == EventTypes.EMA_UNAVAILABLE
            else None
        )
        if (
            interval_ms <= 0
            or (
                event.event_type == EventTypes.FORAGER_SELECTION
                and event.level == "warning"
            )
            or (
                event.event_type == EventTypes.RUST_ORCHESTRATOR_RETURNED
                and event.level == "error"
            )
            or (
                event.event_type == EventTypes.CYCLE_COMPLETED
                and "ordinary_stall" in event.data
            )
            or (
                event.event_type == EventTypes.EMA_UNAVAILABLE
                and not is_ema_managed_or_held
                and ema_transition in {"entered", "changed", "cleared", "reminder"}
            )
        ):
            # These observers already limit warnings by episode or condition,
            # and error-level Rust orchestrator failures must never be hidden.
            return True, None
        change_sig: Any = None
        if event.event_type == EventTypes.RUST_ORCHESTRATOR_RETURNED:
            key = (
                str(sink_name),
                event.event_type,
                event.level,
                str(event.data.get("action") or ""),
            )
        elif is_loss_gate_resting_close:
            key = (
                str(sink_name),
                event.event_type,
                str(event.symbol or ""),
                str(event.pside or ""),
                str(event.reason_code or ""),
            )
            if "orders_digest" in event.data:
                orders_sig: Any = str(event.data.get("orders_digest") or "")
            else:
                orders_sig = tuple(sorted(
                    (
                        (
                            row.get("id"),
                            _data_number(row, "qty"),
                            _data_number(row, "price"),
                        )
                        for row in (event.data.get("orders") or ())
                        if isinstance(row, Mapping)
                    ),
                    key=lambda r: (
                        r[0] is None,
                        "" if r[0] is None else str(r[0]),
                        r[1] is None,
                        0.0 if r[1] is None else float(r[1]),
                        r[2] is None,
                        0.0 if r[2] is None else float(r[2]),
                    ),
                ))
            change_sig = (
                _data_number(event.data, "position_qty"),
                _data_int(event.data, "order_count"),
                _data_number(event.data, "remaining_qty"),
                orders_sig,
            )
        elif event.event_type == EventTypes.EMA_UNAVAILABLE:
            primary_group = _ema_unavailable_console_group(event.data)
            key = (
                str(sink_name),
                event.event_type,
                str(event.data.get("action") or ""),
                str(primary_group.get("reason") or ""),
            )
            if is_ema_managed_or_held:
                cand = event.data.get("candidate_unavailable")
                if isinstance(cand, Mapping):
                    change_sig = (
                        int(cand.get("count") or 0),
                        tuple(str(s) for s in (cand.get("sample") or ())[:12]),
                    )
        else:
            key = (str(sink_name), event.event_type)
        now_ms = int(event.ts_ms)
        _MISSING = object()
        is_ema_transition = bool(
            is_ema_managed_or_held
            and ema_transition in {"entered", "changed", "cleared", "reminder"}
        )
        effective_sig: Any = (
            ("transition_changed", change_sig[0])
            if is_ema_transition and change_sig is not None
            else (change_sig if change_sig is not None else _MISSING)
        )

        def _blocked_by(prior_ms: int, prior_sig: Any) -> bool:
            if now_ms - int(prior_ms) >= interval_ms:
                return False
            if change_sig is None or prior_sig == change_sig:
                return True
            if (
                is_ema_managed_or_held
                and isinstance(prior_sig, tuple)
                and len(prior_sig) == 2
                and prior_sig[0] == "transition_changed"
                and prior_sig[1] == change_sig[0]
            ):
                return True
            return False

        token = object()
        with self._state_lock:
            if not is_ema_transition:
                last_ms = self._throttle_last_emit_ms.get(key)
                if last_ms is not None and _blocked_by(
                    last_ms, self._throttle_last_signature.get(key)
                ):
                    return False, None
                for _tok, inflight_ms, inflight_sig in self._throttle_inflight.get(
                    key, ()
                ):
                    if _blocked_by(
                        inflight_ms,
                        None if inflight_sig is _MISSING else inflight_sig,
                    ):
                        return False, None
            self._throttle_inflight.setdefault(key, []).append(
                (token, now_ms, effective_sig)
            )

        def _finish_emit(delivered: bool, write_seq: int = 0) -> None:
            with self._state_lock:
                inflight = self._throttle_inflight.get(key)
                if inflight:
                    remaining = [entry for entry in inflight if entry[0] is not token]
                    if remaining:
                        self._throttle_inflight[key] = remaining
                    else:
                        self._throttle_inflight.pop(key, None)
                if not delivered:
                    return
                if write_seq > 0:
                    prev_seq = self._throttle_last_write_seq.get(key, 0)
                    if write_seq < prev_seq:
                        # A strictly newer write already finalized on this handler;
                        # do not regress the checkpoint to an earlier emission.
                        return
                if (
                    key not in self._throttle_last_emit_ms
                    and len(self._throttle_last_emit_ms) >= _THROTTLE_STATE_MAX_KEYS
                ):
                    oldest_key = min(
                        self._throttle_last_emit_ms,
                        key=lambda k: self._throttle_last_emit_ms[k],
                    )
                    self._throttle_last_emit_ms.pop(oldest_key, None)
                    self._throttle_last_signature.pop(oldest_key, None)
                    self._throttle_last_write_seq.pop(oldest_key, None)
                self._throttle_last_emit_ms[key] = now_ms
                if write_seq > 0:
                    self._throttle_last_write_seq[key] = write_seq
                if effective_sig is not _MISSING:
                    self._throttle_last_signature[key] = effective_sig

        return True, _finish_emit

    def flush(self, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return self._queue.unfinished_tasks == 0

    def close(self, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._enqueue_lock:
            self._stop.set()
        try:
            if self._worker is None:
                self._report_monitor_compression_backpressure(0.0)
                return self.flush(timeout=max(0.0, deadline - time.monotonic()))
            sentinel_queued = False
            while time.monotonic() < deadline:
                try:
                    with self._enqueue_lock:
                        self._queue.put(
                            None,
                            timeout=min(0.05, max(0.0, deadline - time.monotonic())),
                        )
                        sentinel_queued = True
                        break
                except queue.Full:
                    continue
            if not sentinel_queued:
                logging.warning(
                    "[event] live event pipeline close timed out before sentinel"
                )
                return False
            if self._worker is not None:
                self._worker.join(timeout=max(0.0, deadline - time.monotonic()))
                closed = not self._worker.is_alive()
                if not closed:
                    logging.warning(
                        "[event] live event pipeline close timed out while draining"
                    )
                return closed
            return True
        finally:
            self._detach_managed_compression_publishers()

    @staticmethod
    def _min_optional_timeout(*values: float | None) -> float | None:
        present = [value for value in values if value is not None]
        return min(present) if present else None

    def _drain(self) -> None:
        next_drop_report = 0.0
        next_compression_report = 0.0
        timeout = None
        while True:
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                next_drop_report, drop_timeout = self._report_queue_drops(
                    next_drop_report
                )
                next_compression_report, compression_timeout = (
                    self._report_monitor_compression_backpressure(
                        next_compression_report
                    )
                )
                timeout = self._min_optional_timeout(drop_timeout, compression_timeout)
                continue
            try:
                if item is None:
                    self._report_queue_drops(0.0)
                    self._report_monitor_compression_backpressure(0.0)
                    return
                if item is _COMPRESSION_BACKPRESSURE_WAKEUP:
                    with self._enqueue_lock:
                        self._compression_wakeup_queued = False
                    next_drop_report, drop_timeout = self._report_queue_drops(
                        next_drop_report
                    )
                    next_compression_report, compression_timeout = (
                        self._report_monitor_compression_backpressure(
                            next_compression_report
                        )
                    )
                    timeout = self._min_optional_timeout(
                        drop_timeout, compression_timeout
                    )
                    continue
                service_started_ns = time.monotonic_ns()
                sink_write_timing = _EventPipelineSinkWriteTiming()
                live_event = item.event
                route = self.route_for(live_event)
                if route.structured:
                    for sink in self.structured_sinks:
                        self._write_sink_in_worker(
                            "structured", sink, live_event, sink_write_timing
                        )
                if route.monitor:
                    for sink in self.monitor_sinks:
                        self._write_monitor_sink_in_worker(
                            sink, live_event, sink_write_timing
                        )
                next_drop_report, drop_timeout = self._report_queue_drops(
                    next_drop_report, sink_write_timing
                )
                next_compression_report, compression_timeout = (
                    self._report_monitor_compression_backpressure(
                        next_compression_report, sink_write_timing
                    )
                )
                timeout = self._min_optional_timeout(drop_timeout, compression_timeout)
            finally:
                if isinstance(item, _QueuedLiveEvent):
                    service_finished_ns = time.monotonic_ns()
                    queue_wait_ns = max(
                        0, int(service_started_ns) - int(item.enqueued_ns)
                    )
                    service_ns = max(
                        0, int(service_finished_ns) - int(service_started_ns)
                    )
                    with self._state_lock:
                        self._timing_processed_count += 1
                        self._timing_queue_wait_ns_total += queue_wait_ns
                        self._timing_queue_wait_ns_max = max(
                            self._timing_queue_wait_ns_max, queue_wait_ns
                        )
                        self._timing_worker_service_ns_total += service_ns
                        self._timing_worker_service_ns_max = max(
                            self._timing_worker_service_ns_max, service_ns
                        )
                        self._timing_structured_sink_write_count += (
                            sink_write_timing.structured_sink_write_count
                        )
                        self._timing_structured_sink_service_ns_total += (
                            sink_write_timing.structured_sink_service_ns_total
                        )
                        self._timing_structured_sink_service_ns_max = max(
                            self._timing_structured_sink_service_ns_max,
                            sink_write_timing.structured_sink_service_ns_max,
                        )
                        self._timing_monitor_sink_write_count += (
                            sink_write_timing.monitor_sink_write_count
                        )
                        self._timing_monitor_sink_service_ns_total += (
                            sink_write_timing.monitor_sink_service_ns_total
                        )
                        self._timing_monitor_sink_service_ns_max = max(
                            self._timing_monitor_sink_service_ns_max,
                            sink_write_timing.monitor_sink_service_ns_max,
                        )
                        self._timing_monitor_prepare_ns_total += (
                            sink_write_timing.monitor_prepare_ns_total
                        )
                        self._timing_monitor_prepare_ns_max = max(
                            self._timing_monitor_prepare_ns_max,
                            sink_write_timing.monitor_prepare_ns_max,
                        )
                        self._timing_monitor_publisher_lock_wait_ns_total += (
                            sink_write_timing.monitor_publisher_lock_wait_ns_total
                        )
                        self._timing_monitor_publisher_lock_wait_ns_max = max(
                            self._timing_monitor_publisher_lock_wait_ns_max,
                            sink_write_timing.monitor_publisher_lock_wait_ns_max,
                        )
                        self._timing_monitor_publisher_rotation_ns_total += (
                            sink_write_timing.monitor_publisher_rotation_ns_total
                        )
                        self._timing_monitor_publisher_rotation_ns_max = max(
                            self._timing_monitor_publisher_rotation_ns_max,
                            sink_write_timing.monitor_publisher_rotation_ns_max,
                        )
                        self._timing_monitor_publisher_persist_ns_total += (
                            sink_write_timing.monitor_publisher_persist_ns_total
                        )
                        self._timing_monitor_publisher_persist_ns_max = max(
                            self._timing_monitor_publisher_persist_ns_max,
                            sink_write_timing.monitor_publisher_persist_ns_max,
                        )
                        self._timing_monitor_publisher_maintenance_ns_total += (
                            sink_write_timing.monitor_publisher_maintenance_ns_total
                        )
                        self._timing_monitor_publisher_maintenance_ns_max = max(
                            self._timing_monitor_publisher_maintenance_ns_max,
                            sink_write_timing.monitor_publisher_maintenance_ns_max,
                        )
                        self._timing_monitor_publisher_manifest_checkpoint_count += (
                            sink_write_timing.monitor_publisher_manifest_checkpoint_count
                        )
                        self._timing_monitor_publisher_manifest_checkpoint_ns_total += (
                            sink_write_timing.monitor_publisher_manifest_checkpoint_ns_total
                        )
                        self._timing_monitor_publisher_manifest_checkpoint_ns_max = max(
                            self._timing_monitor_publisher_manifest_checkpoint_ns_max,
                            sink_write_timing.monitor_publisher_manifest_checkpoint_ns_max,
                        )
                        self._timing_monitor_publisher_retention_run_count += (
                            sink_write_timing.monitor_publisher_retention_run_count
                        )
                        self._timing_monitor_publisher_retention_ns_total += (
                            sink_write_timing.monitor_publisher_retention_ns_total
                        )
                        self._timing_monitor_publisher_retention_ns_max = max(
                            self._timing_monitor_publisher_retention_ns_max,
                            sink_write_timing.monitor_publisher_retention_ns_max,
                        )
                        for field_name in (
                            "monitor_publisher_retention_thread_cpu_ns_total",
                            "monitor_publisher_retention_non_cpu_ns_total",
                            "monitor_publisher_retention_inventory_ns_total",
                            "monitor_publisher_retention_age_filter_ns_total",
                            "monitor_publisher_retention_cap_prune_ns_total",
                            "monitor_publisher_retention_age_unlink_ns_total",
                            "monitor_publisher_retention_cap_unlink_ns_total",
                            "monitor_publisher_retention_inventory_entries_visited",
                            "monitor_publisher_retention_inventory_candidates",
                            "monitor_publisher_retention_age_deleted",
                            "monitor_publisher_retention_cap_deleted",
                        ):
                            timing_field = f"_timing_{field_name}"
                            setattr(
                                self,
                                timing_field,
                                int(getattr(self, timing_field))
                                + int(getattr(sink_write_timing, field_name)),
                            )
                        for field_name in (
                            "monitor_publisher_retention_thread_cpu_ns_max",
                            "monitor_publisher_retention_non_cpu_ns_max",
                            "monitor_publisher_retention_inventory_ns_max",
                            "monitor_publisher_retention_age_filter_ns_max",
                            "monitor_publisher_retention_cap_prune_ns_max",
                            "monitor_publisher_retention_age_unlink_ns_max",
                            "monitor_publisher_retention_cap_unlink_ns_max",
                        ):
                            timing_field = f"_timing_{field_name}"
                            setattr(
                                self,
                                timing_field,
                                max(
                                    int(getattr(self, timing_field)),
                                    int(getattr(sink_write_timing, field_name)),
                                ),
                            )
                self._queue.task_done()

    def _report_queue_drops(
        self, next_report: float, sink_write_timing: _EventPipelineSinkWriteTiming | None = None,
    ) -> tuple[float, float | None]:
        with self._state_lock:
            if not self._unreported_queue_drops:
                return next_report, None
            now = time.monotonic()
            if now < next_report:
                return next_report, next_report - now
            drops = self._unreported_queue_drops
            self._unreported_queue_drops = Counter()
        dropped_count = drops.total()
        top_types = drops.most_common(_QUEUE_DROP_REPORT_TYPE_LIMIT)
        self._record_degraded(
            reason_code=ReasonCodes.QUEUE_FULL,
            message=f"live event queue full; dropped {dropped_count} events",
            data={
                "dropped_event_type": top_types[0][0],
                "dropped_count": dropped_count,
                "dropped_event_types": [
                    {"event_type": event_type, "count": count} for event_type, count in top_types
                ],
            },
            sink_write_timing=sink_write_timing,
        )
        return time.monotonic() + _QUEUE_DROP_REPORT_INTERVAL_SECONDS, None

    def _report_monitor_compression_backpressure(
        self,
        next_report: float,
        sink_write_timing: _EventPipelineSinkWriteTiming | None = None,
    ) -> tuple[float, float | None]:
        has_pending = False
        for sink in self.monitor_sinks:
            if not isinstance(sink, MonitorEventSink):
                continue
            checker = getattr(
                sink.publisher, "has_unreported_compression_backpressure", None
            )
            if callable(checker) and checker():
                has_pending = True
                break
        if not has_pending:
            return next_report, None
        now = time.monotonic()
        if now < next_report:
            return next_report, next_report - now
        reported = False
        for sink in self.monitor_sinks:
            if not isinstance(sink, MonitorEventSink):
                continue
            consumer = getattr(
                sink.publisher, "consume_compression_backpressure", None
            )
            if not callable(consumer):
                continue
            summary = consumer()
            if not isinstance(summary, Mapping):
                continue
            reported = True
            skipped_count = int(summary.get("skipped_count", 0) or 0)
            queue_depth = int(summary.get("queue_depth", 0) or 0)
            queue_maxsize = int(summary.get("queue_maxsize", 0) or 0)
            self._record_degraded(
                reason_code=ReasonCodes.MONITOR_COMPRESSION_QUEUE_FULL,
                message=(
                    f"monitor compression queue full ({queue_depth}/{queue_maxsize}); "
                    f"left {skipped_count} segments uncompressed"
                ),
                data=dict(summary),
                sink_write_timing=sink_write_timing,
            )
        if not reported:
            return next_report, None
        return time.monotonic() + _QUEUE_DROP_REPORT_INTERVAL_SECONDS, None

    def _write_console_sink_to_handlers(
        self,
        event: LiveEvent,
        handlers: Sequence[logging.Handler],
        *,
        on_handler_done: Callable[[int, bool, int], None] | None = None,
    ) -> dict[int, int]:
        if not isinstance(self.console_sink, ConsoleSummarySink):
            return {}
        def _on_handler_error(h: logging.Handler, exc: Exception) -> None:
            try:
                self._handle_sink_failure("console", exc, failed_handler=h)
            except Exception:
                pass

        try:
            return self.console_sink.write_to_handlers(
                event,
                handlers,
                on_handler_done=on_handler_done,
                on_error=_on_handler_error,
            )
        except Exception as exc:
            self._handle_sink_failure("console", exc)
            if event.event_type == EventTypes.RISK_INPUT_STATUS:
                logging.log(_logging_level(event.level), format_console_event(event))
            return {}

    def _write_console_sink(self, event: LiveEvent) -> bool:
        if self.console_sink is None:
            return False
        try:
            result = self.console_sink.write(event)
        except Exception as exc:
            self._handle_sink_failure("console", exc)
            if event.event_type == EventTypes.RISK_INPUT_STATUS:
                # Finite recovery attempts must remain visible even when the
                # configured sink fails internally and emit() still succeeds.
                logging.log(_logging_level(event.level), format_console_event(event))
            return False
        if isinstance(self.console_sink, ConsoleSummarySink):
            return result is not None
        return True

    def _write_text_sink(self, event: LiveEvent) -> bool:
        if self.text_sink is None:
            return False
        try:
            self.text_sink.write(event)
        except Exception as exc:
            self._handle_sink_failure("text", exc)
            return False
        return True

    def _write_sink(self, name: str, sink: LiveEventSink, event: LiveEvent) -> Any:
        try:
            return sink.write(event)
        except Exception as exc:
            self._handle_sink_failure(name, exc)
            if name == "console" and event.event_type == EventTypes.RISK_INPUT_STATUS:
                # Finite recovery attempts must remain visible even when the
                # configured sink fails internally and emit() still succeeds.
                logging.log(_logging_level(event.level), format_console_event(event))
            return None

    def _write_sink_in_worker(
        self,
        name: str,
        sink: LiveEventSink,
        event: LiveEvent,
        sink_write_timing: _EventPipelineSinkWriteTiming,
    ) -> Any:
        sink_started_ns = time.monotonic_ns()
        try:
            try:
                return sink.write(event)
            finally:
                sink_write_timing.record(name, time.monotonic_ns() - sink_started_ns)
        except Exception as exc:
            self._handle_sink_failure(name, exc, sink_write_timing=sink_write_timing)
            return None

    def _write_monitor_sink_in_worker(
        self,
        sink: LiveEventSink,
        event: LiveEvent,
        sink_write_timing: _EventPipelineSinkWriteTiming,
    ) -> Any:
        if not isinstance(sink, MonitorEventSink):
            return self._write_sink_in_worker("monitor", sink, event, sink_write_timing)

        sink_started_ns = time.monotonic_ns()
        try:
            result, phase_timing = sink._write_with_timing(event)
            sink_write_timing.record_monitor_phase_timing(phase_timing)
            if result is None:
                raise RuntimeError(
                    f"monitor publisher returned None for {event.event_type}"
                )
            return result
        except _MonitorEventPrepareError as exc:
            sink_write_timing.record_monitor_phase_timing(exc.timing)
            self._handle_sink_failure(
                "monitor", exc.error, sink_write_timing=sink_write_timing
            )
            return None
        except Exception as exc:
            self._handle_sink_failure(
                "monitor", exc, sink_write_timing=sink_write_timing
            )
            return None
        finally:
            sink_write_timing.record("monitor", time.monotonic_ns() - sink_started_ns)

    def _handle_sink_failure(
        self,
        name: str,
        exc: Exception,
        *,
        sink_write_timing: _EventPipelineSinkWriteTiming | None = None,
        failed_handler: logging.Handler | None = None,
    ) -> None:
        with self._state_lock:
            self.sink_error_counters[name] += 1
        error_type = bounded_exception_type(exc)
        self._record_degraded(
            reason_code=sink_failed_reason_code(name),
            message=f"{name} sink failed: {error_type}",
            data={"sink": name, "error_type": error_type},
            sink_write_timing=sink_write_timing,
            failed_handler=failed_handler,
        )

    def _record_degraded(
        self,
        *,
        reason_code: str,
        message: str,
        data: Mapping[str, Any] | None = None,
        sink_write_timing: _EventPipelineSinkWriteTiming | None = None,
        failed_handler: logging.Handler | None = None,
    ) -> None:
        degraded = LiveEvent(
            EventTypes.SINK_DEGRADED,
            level="warning",
            source="live",
            component="event_bus",
            tags=(EventTags.LOGGING, EventTags.SINK),
            status="degraded",
            reason_code=reason_code,
            message=message,
            data=data or {},
        ).with_context(self.context)
        with self._state_lock:
            self.degraded_events.append(degraded)
        def _bump_console_error(_h: logging.Handler, _exc: Exception) -> None:
            with self._state_lock:
                self.sink_error_counters["console"] += 1

        def _emit_safe_to_handlers(
            logger: logging.Logger,
            level: int,
            text: str,
            handlers: Sequence[logging.Handler],
        ) -> set[int]:
            delivered: set[int] = set()
            if not handlers or logger.disabled or not logger.isEnabledFor(level):
                return delivered
            try:
                record = logger.makeRecord(
                    logger.name, level, "(live_event)", 0, text, (), None
                )
                filtered = ConsoleSummarySink._apply_filter_record(logger, record)
                if filtered is None:
                    return delivered
                for handler in handlers:
                    if filtered.levelno < handler.level:
                        continue
                    try:
                        ok, _seq = ConsoleSummarySink._emit_record_to_handler(
                            handler,
                            filtered,
                            on_error=lambda _h, _exc: None,
                        )
                        if ok:
                            delivered.add(id(handler))
                    except Exception:
                        continue
            except Exception:
                return delivered
            return delivered

        def _emit_root_warning_safe(
            text: str, *, exclude_ids: set[int] | None = None
        ) -> None:
            skip = exclude_ids or set()
            root_logger = logging.getLogger()
            handlers = tuple(
                h
                for h in root_logger.handlers
                if h is not failed_handler and id(h) not in skip
            )
            if handlers:
                _emit_safe_to_handlers(root_logger, logging.WARNING, text, handlers)
            elif not skip and failed_handler is None and logging.lastResort is not None:
                _emit_safe_to_handlers(
                    root_logger, logging.WARNING, text, (logging.lastResort,)
                )

        def _emit_monitor_degraded_breadcrumb(err_type: str) -> None:
            breadcrumb = f"[event] failed to emit sink.degraded to monitor: {err_type}"
            emitted_handlers: set[int] = set()
            if isinstance(self.console_sink, ConsoleSummarySink):
                logger = self.console_sink.logger
                if isinstance(logger, logging.Logger) and "log" not in logger.__dict__:
                    healthy_handlers = tuple(
                        h
                        for h in self.console_sink._attached_handlers()
                        if h is not failed_handler
                    )
                    if healthy_handlers:
                        emitted_handlers.update(
                            _emit_safe_to_handlers(
                                logger, logging.WARNING, breadcrumb, healthy_handlers
                            )
                        )
            root_logger = logging.getLogger()
            extra_root = tuple(
                h
                for h in root_logger.handlers
                if h is not failed_handler and id(h) not in emitted_handlers
            )
            if extra_root:
                _emit_safe_to_handlers(root_logger, logging.WARNING, breadcrumb, extra_root)
            elif not emitted_handlers and failed_handler is None and logging.lastResort is not None:
                _emit_safe_to_handlers(
                    root_logger, logging.WARNING, breadcrumb, (logging.lastResort,)
                )

        console_delivered_ids: set[int] = set()
        if self.console_sink is not None:
            try:
                if isinstance(self.console_sink, ConsoleSummarySink):
                    healthy_handlers = tuple(
                        h
                        for h in self.console_sink._attached_handlers()
                        if h is not failed_handler
                    )
                    if healthy_handlers:
                        delivered_seqs = self.console_sink.write_to_handlers(
                            degraded,
                            healthy_handlers,
                            on_error=_bump_console_error,
                        )
                        console_delivered_ids.update(delivered_seqs)
                else:
                    self.console_sink.write(degraded)
            except Exception:
                with self._state_lock:
                    self.sink_error_counters["console"] += 1
        _emit_root_warning_safe(
            f"[event] {message} | reason={reason_code}",
            exclude_ids=console_delivered_ids,
        )
        if reason_code != "monitor_sink_failed":
            disable_rotation = (
                reason_code == ReasonCodes.MONITOR_COMPRESSION_QUEUE_FULL
            )
            for sink in self.monitor_sinks:
                sink_started_ns = (
                    time.monotonic_ns() if sink_write_timing is not None else 0
                )
                try:
                    if isinstance(sink, MonitorEventSink):
                        if disable_rotation:
                            result, phase_timing = sink._write_with_timing(
                                degraded,
                                allow_rotation=False,
                            )
                        else:
                            result, phase_timing = sink._write_with_timing(degraded)
                        if sink_write_timing is not None:
                            sink_write_timing.record_monitor_phase_timing(phase_timing)
                        if result is None:
                            raise RuntimeError(
                                f"monitor publisher returned None for {degraded.event_type}"
                            )
                    else:
                        sink.write(degraded)
                except _MonitorEventPrepareError as exc:
                    if sink_write_timing is not None:
                        sink_write_timing.record_monitor_phase_timing(exc.timing)
                    with self._state_lock:
                        self.sink_error_counters["monitor"] += 1
                    _emit_monitor_degraded_breadcrumb(bounded_exception_type(exc.error))
                except Exception as exc:
                    with self._state_lock:
                        self.sink_error_counters["monitor"] += 1
                    _emit_monitor_degraded_breadcrumb(bounded_exception_type(exc))
                finally:
                    if sink_write_timing is not None:
                        sink_write_timing.record(
                            "monitor", time.monotonic_ns() - sink_started_ns
                        )


def emit_event(
    bot: Any,
    event: LiveEvent | Mapping[str, Any],
    *,
    require_enqueue: bool = False,
    defer_sync_sinks_until_enqueued: bool = False,
    **overrides: Any,
) -> Any:
    pipeline = getattr(bot, "_live_event_pipeline", None)
    if pipeline is None:
        pipeline = getattr(bot, "live_event_pipeline", None)
    if pipeline is None or not callable(getattr(pipeline, "emit", None)):
        return None
    try:
        emit_kwargs = {"require_enqueue": require_enqueue, **overrides}
        if defer_sync_sinks_until_enqueued:
            emit_kwargs["defer_sync_sinks_until_enqueued"] = True
        return pipeline.emit(event, **emit_kwargs)
    except Exception as exc:
        try:
            raw_event_type = (
                event.event_type
                if isinstance(event, LiveEvent)
                else event.get("event_type") if isinstance(event, Mapping) else None
            )
        except Exception:
            raw_event_type = None
        event_type = bounded_diagnostic_event_type(raw_event_type)
        try:
            root_logger = logging.getLogger()
            if not root_logger.disabled and root_logger.isEnabledFor(logging.DEBUG):
                msg = (
                    f"[event] failed to emit {event_type} "
                    f"error_type={bounded_exception_type(exc)}"
                )
                record = root_logger.makeRecord(
                    root_logger.name, logging.DEBUG, "(live_event)", 0, msg, (), None
                )
                filtered = ConsoleSummarySink._apply_filter_record(root_logger, record)
                if filtered is not None:
                    handlers = tuple(root_logger.handlers) or (
                        (logging.lastResort,) if logging.lastResort is not None else ()
                    )
                    for handler in handlers:
                        if filtered.levelno < handler.level:
                            continue
                        try:
                            ConsoleSummarySink._emit_record_to_handler(
                                handler,
                                filtered,
                                on_error=lambda _h, _exc: None,
                            )
                        except Exception:
                            continue
        except Exception:
            pass
        return None
