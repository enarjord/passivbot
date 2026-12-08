"""Passive, bounded views of HSL observations; never execution authority."""

from collections import Counter
from copy import deepcopy
import hashlib
import json
import logging

from live.diagnostic_safety import bounded_exception_type
from live.event_bus import (
    EventTags,
    EventTypes,
    format_hsl_status_console,
    hsl_observation_can_be_superseded,
    split_health_console,
)
from live.event_emitters import _safe_emit, _console_sink_error_count

SCOPE_LIMIT = 128
SAMPLE_LIMIT = 3
SOURCE_FAILURE_LIMIT = 16


def _source_failures(bot):
    """Describe the latest source acquisitions, independently of decision freshness."""
    owner = getattr(bot, "_hsl_live", None)
    rows = [
        dict(
            symbol=symbol,
            timeframe=failure.timeframe,
            stage=failure.stage,
            error_type=failure.error_type,
        )
        for symbol, source in sorted(getattr(owner, "sources", {}).items())
        for failure in source.failures
    ]
    rows.sort(
        key=lambda row: (
            row["stage"] != "cache",
            row["symbol"],
            row["timeframe"],
            row["error_type"],
        )
    )
    signature = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return (
        dict(
            failure_count=len(rows),
            failures=rows[:SOURCE_FAILURE_LIMIT],
            omitted_failures=max(0, len(rows) - SOURCE_FAILURE_LIMIT),
        ),
        signature,
    )


def _account_unavailable(bot, now):
    ledger = getattr(bot, "freshness_ledger", None)
    pending = getattr(bot, "_authoritative_pending_confirmations", {})
    max_age = bot._live_market_snapshot_max_age_ms()
    missing = []
    for name in ("balance", "positions", "open_orders"):
        state = getattr(ledger, "surfaces", {}).get(name)
        if (
            state is None
            or state.updated_ms <= 0
            or not 0 <= now - state.updated_ms <= max_age
            or int(pending.get(name, 0)) > state.epoch
        ):
            missing.append(name)
    return missing


def _row(scope, *, action=None, reason=None, decision=None):
    native = json.loads(decision.payload)["decision"] if decision is not None else None
    estimates = list(decision.reasons) if decision is not None else []
    return dict(
        signal_mode=scope.mode,
        symbol=scope.symbol,
        pside=scope.pside,
        action=action,
        tier=(
            None
            if reason
            else (
                "inactive"
                if action is None
                else "green" if action == "normal" else "red"
            )
        ),
        availability="unavailable" if reason else "available",
        unavailable_reason=reason,
        estimated=bool(estimates),
        estimates=estimates[:32],
        omitted_estimates=max(0, len(estimates) - 32),
        signal_raw_fraction=None if native is None else native["signal_raw_fraction"],
        signal_ema_fraction=None if native is None else native["signal_ema_fraction"],
        trigger_signal_fraction=None if native is None else min(native["signal_raw_fraction"], native["signal_ema_fraction"]),
        drawdown_threshold_fraction=None if decision is None else decision.drawdown_threshold_fraction,
        red_at=None if native is None else native["red_at"],
        flat_at=None if native is None else native["flat_at"],
    )


def _raw_pending(row):
    return (
        row["action"] == "normal"
        and row["signal_raw_fraction"] is not None
        and row["signal_raw_fraction"] > row["drawdown_threshold_fraction"]
        and row["trigger_signal_fraction"] <= row["drawdown_threshold_fraction"]
    )


def _priority(row):
    rank = (
        0
        if row["tier"] == "red"
        else (
            1
            if row["availability"] == "unavailable"
            else 2 if _raw_pending(row) else 3 if row["estimated"] else 4
        )
    )
    return rank, row["signal_mode"], row["pside"] or "", row["symbol"] or ""


def record(bot, wave):
    """Report a completed protective wave and emit bounded status changes."""
    try:
        from utils import utc_ms

        rows = [_row(d.scope, action=d.action, decision=d) for d in wave.decisions]
        rows += [_row(item.scope, reason=item.reason) for item in wave.unavailable]
        rows.sort(key=_priority)
        candle_sources, source_signature = _source_failures(bot)
        counts = Counter(row["tier"] or "unavailable" for row in rows)
        counts["estimated"] = sum(row["estimated"] for row in rows)
        counts = {
            key: counts[key]
            for key in ("green", "red", "inactive", "unavailable", "estimated")
        }
        stamps = [wave.captured_ms, wave.position_observed_ms, *wave.mark_observed_ms]
        ledger = getattr(bot, "freshness_ledger", None)
        stamps += [
            state.updated_ms
            for name, state in getattr(ledger, "surfaces", {}).items()
            if name in ("balance", "open_orders")
        ]
        observation = dict(
            engine="hsl",
            schema_version=1,
            signal_mode=bot.config["bot"]["portfolio"]["risk"]["hsl"]["scope"],
            captured_at_ms=wave.captured_ms,
            input_expires_at_ms=min(stamps)
            + int(bot._live_market_snapshot_max_age_ms()),
            account_generation=wave.generation,
            counts=counts,
            scope_count=len(rows),
            action_counts=dict(
                Counter(row["action"] for row in rows if row["action"] is not None)
            ),
            raw_pending_scope_count=sum(_raw_pending(row) for row in rows),
            # Existing risk reports consume one aggregate tier. Keep RED visible
            # without fabricating a portfolio score from distinct coin signals.
            tier=(
                "red"
                if counts["red"]
                else (
                    "unavailable"
                    if counts["unavailable"]
                    else "green" if counts["green"] else "inactive"
                )
            ),
            scopes=rows[:SCOPE_LIMIT],
            omitted_scopes=max(0, len(rows) - SCOPE_LIMIT),
            candle_sources=candle_sources,
            unavailable_scope=next(
                (
                    {
                        key: row[key]
                        for key in (
                            "signal_mode",
                            "symbol",
                            "pside",
                            "unavailable_reason",
                        )
                    }
                    for row in rows
                    if row["unavailable_reason"]
                ),
                None,
            ),
        )
        # Human materiality ignores estimator-reason churn, numeric movement and
        # cycle timestamps. Include every scope before either payload sample cap:
        # equal aggregate counts must not hide a different affected position.
        observation["console_state"] = hashlib.sha256(
            json.dumps(
                [
                    source_signature,
                    sorted(
                        [
                            (
                                r["signal_mode"],
                                r["symbol"] or "",
                                r["pside"] or "",
                                r["action"] or "",
                                r["tier"] or "",
                                r["availability"],
                                r["unavailable_reason"] or "",
                                r["estimated"],
                                _raw_pending(r),
                            )
                            for r in rows
                        ]
                    ),
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        scope_signature = hashlib.sha256(
            json.dumps(
                [
                    source_signature,
                    [
                        (
                            r["signal_mode"],
                            r["symbol"],
                            r["pside"],
                            r["action"],
                            r["availability"],
                            r["unavailable_reason"],
                            r["estimates"],
                            _raw_pending(r),
                        )
                        for r in rows
                    ],
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        # A skipped account-refresh wave may let the previous observation expire.
        # Preserve the transition in durable history, retaining its compact
        # all-scope signature; this diagnostic state is never execution authority.
        previous = getattr(bot, "_hsl_diagnostic_event", None)
        pending = getattr(bot, "_hsl_pending_diagnostic_samples", None)
        prior_signature = previous[0][0] if previous else None
        if pending:
            prior_signature = pending[-1][1]
        prior = snapshot(bot, now_ms=int(utc_ms())) if prior_signature is not None else None
        bot._hsl_diagnostic_observation = observation
        bot._hsl_diagnostic_failed = False
        replacement = snapshot(bot, now_ms=int(utc_ms()))
        if prior is not None and "captured_at_ms" in prior:
            # Only downgrade pure expiry to DEBUG after an equivalent current
            # observation exists; both events remain durable with original freshness.
            if (
                hsl_observation_can_be_superseded(prior)
                and replacement["observation_status"] == "current"
                and prior["console_state"] == replacement["console_state"]
            ):
                prior["console_replaced_observation"] = True
            _report_sample(bot, prior, prior_signature)
        # Recheck after the prior sink write: a slow sink must not fabricate freshness.
        _report_sample(bot, snapshot(bot, now_ms=int(utc_ms())), scope_signature, latest=True)
    except Exception as exc:
        # Optional diagnostics must never inhibit or fabricate a trading decision.
        bot._hsl_diagnostic_failed = True
        logging.debug(
            "[risk] HSL diagnostic projection failed | error_type=%s",
            bounded_exception_type(exc),
        )


def flush_pending_samples(bot, replacement=None):
    samples = getattr(bot, "_hsl_pending_diagnostic_samples", None)
    if samples is None:
        return
    if replacement is None:
        del bot._hsl_pending_diagnostic_samples
    for data, signature in samples:
        if (
            hsl_observation_can_be_superseded(data)
            and replacement is not None
            and replacement["observation_status"] == "current"
            and replacement["console_state"] == data["console_state"]
        ):
            data["console_replaced_observation"] = True
        _emit_status(bot, data, signature)
    samples.clear()


def _report_sample(bot, data, signature, *, latest=False):
    samples = getattr(bot, "_hsl_pending_diagnostic_samples", None)
    if samples is not None:
        if hsl_observation_can_be_superseded(data):
            samples.append((data, signature))
            return
        flush_pending_samples(bot, data)
        # Earlier sink writes may have aged the current observation.
        if latest and data["observation_status"] == "current":
            from utils import utc_ms
            data = snapshot(bot, now_ms=int(utc_ms()))
    _emit_status(bot, data, signature)


def _emit_status(bot, data, scope_signature):
    signature = (
        scope_signature,
        data["observation_status"],
        tuple(data["account_unavailable"]),
        data.get("console_replaced_observation") is True,
    )
    previous = getattr(bot, "_hsl_diagnostic_event", None)
    if previous is not None and previous[0] == signature:
        return
    bot._hsl_diagnostic_event = (signature, data["captured_at_ms"] + data["age_ms"])
    counts = data["counts"]
    unavailable = bool(counts["unavailable"] or data["observation_status"] != "current")
    superseded_pure_expiry = (
        data.get("console_replaced_observation") is True
        and hsl_observation_can_be_superseded(data)
    )
    data["scopes"] = data["scopes"][:SAMPLE_LIMIT]
    data["omitted_scopes"] = max(0, data["scope_count"] - SAMPLE_LIMIT)
    console_errors_before = _console_sink_error_count(bot)
    emitted = _safe_emit(
        bot,
        EventTypes.HSL_STATUS,
        component="risk.hsl",
        tags=(EventTags.RISK, EventTags.SUMMARY),
        level=(
            "debug"
            if superseded_pure_expiry
            else "warning" if unavailable else "info"
        ),
        status=(
            "degraded"
            if (unavailable and not superseded_pure_expiry)
            or data["candle_sources"]["failure_count"]
            or (counts["estimated"] and (counts["red"] or data.get("raw_pending_scope_count")))
            else "succeeded"
        ),
        cycle_id=getattr(bot, "_live_event_current_cycle_id", None),
        data=data,
    )
    console_errors_after = _console_sink_error_count(bot)
    console_failed = (
        console_errors_before is not None
        and console_errors_after is not None
        and console_errors_after > console_errors_before
    )
    if emitted is None or console_failed:
        level = (
            logging.DEBUG
            if superseded_pure_expiry
            else logging.WARNING if unavailable else logging.INFO
        )
        for line in split_health_console(format_hsl_status_console(data), "[risk]"):
            logging.log(level, "%s", line)


def snapshot(bot, *, now_ms):
    """Read prior observations without creating owners, refreshing inputs or evaluating risk."""
    try:
        observed = getattr(bot, "_hsl_diagnostic_observation", None)
        if observed is None:
            return dict(
                engine="hsl",
                schema_version=1,
                signal_mode=bot.config["bot"]["portfolio"]["risk"]["hsl"]["scope"],
                observation_status=(
                    "diagnostic_unavailable"
                    if getattr(bot, "_hsl_diagnostic_failed", False)
                    else "not_evaluated"
                ),
                scopes=[],
                counts={},
                scope_count=0,
                omitted_scopes=0,
            )
        result = deepcopy(observed)
        missing = _account_unavailable(bot, now_ms)
        result["account_unavailable"] = missing
        age = now_ms - observed["captured_at_ms"]
        stale_reasons = []
        if age < 0:
            stale_reasons.append("clock_before_capture")
        if now_ms > observed["input_expires_at_ms"]:
            stale_reasons.append("input_expired")
        if missing:
            stale_reasons.append("account_unavailable")
        if observed["account_generation"] != int(
            getattr(bot, "_account_invalidation_generation", 0)
        ):
            stale_reasons.append("account_generation_changed")
        stale = bool(stale_reasons)
        result["stale_reasons"] = stale_reasons
        result["age_ms"] = max(0, age)
        result["observation_status"] = (
            "diagnostic_unavailable"
            if getattr(bot, "_hsl_diagnostic_failed", False)
            else "stale" if stale else "current"
        )
        # Older bounded report/preview consumers retain only the aggregate tier.
        # Keep last RED attention, but never present stale GREEN as current GREEN.
        if result["observation_status"] != "current" and result["tier"] != "red":
            result["tier"] = result["observation_status"]
        return result
    except Exception as exc:
        logging.debug(
            "[risk] HSL diagnostic read failed | error_type=%s",
            bounded_exception_type(exc),
        )
        return dict(
            engine="hsl",
            schema_version=1,
            observation_status="diagnostic_unavailable",
            scopes=[],
            counts={},
            scope_count=0,
            omitted_scopes=0,
        )
