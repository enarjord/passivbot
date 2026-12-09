"""Live consumer policy and diagnostics for completed-candle RMS directionality."""

import asyncio
import logging
import time

import ccxt
from candlestick_manager import ONE_MIN_MS, OhlcvFetchError
from config.entry_cooldown import uses_adverse_rms
from live.console_health import token
from live.diagnostic_safety import bounded_exception_type
from live.event_bus import (
    EventTags,
    EventTypes,
    emit_event,
    format_rms_degraded_inputs_console,
    format_rms_read_failed_console,
)
from live.events import run_diagnostic_step


def scoring_enabled(bot, side, symbols):
    if bot.bot_value(side, "forager_score_weights")["rms_directionality"] <= 0:
        return False
    if bot.is_forager_mode(side):
        return True
    # With a fixed universe that fits the cap, an ordinary eligible held coin
    # consumes one candidate and one slot equally. Only held coins outside that
    # set can force ranking of the remaining flat candidates. Keep a conservative
    # superset here; Rust retains exact modes, costs and final slot decisions.
    held = {
        symbol for symbol in symbols
        if bot.positions.get(symbol, {}).get(side, {}).get("size", 0.0) != 0.0
    }
    if not held or len(symbols) - len(held) <= 1:
        return False
    approved = bot.approved_coins_minus_ignored_coins[side]
    unavailable = getattr(bot, "_orchestrator_ema_unavailable_symbols", set())
    markets = getattr(bot, "markets_dict", {})
    return any(
        symbol not in approved
        or bot.bp(side, "wallet_exposure_limit_ratio", symbol) == 0.0
        or not markets.get(symbol, {}).get("active", True)
        or symbol in unavailable
        for symbol in held
    )


def adverse_enabled(bot, side, symbol):
    weights = bot.bp(side, "entry_cooldown_weights_minutes", symbol)
    if weights["adverse_directionality"] <= 0:
        return False
    held = getattr(bot, "positions", {}).get(symbol, {}).get(side, {}).get("size", 0.0) != 0.0
    # Approval only governs initials. Held graceful-stop positions still DCA;
    # conservatively supply their inputs while Rust decides effective modes.
    if not held and not bot.is_approved(side, symbol):
        return False
    return uses_adverse_rms({
        "entry_cooldown_weights_minutes": weights,
        **{key: bot.bp(side, key, symbol) for key in (
            "risk_entry_cooldown_minutes", "entry_cooldown_min_duration_minutes",
            "entry_cooldown_max_duration_minutes",
        )},
    })


def _log_read_failure(bot, symbol, exc):
    error_type = bounded_exception_type(exc)
    states = getattr(bot, "_rms_read_warning_state", None)
    if states is None:
        states = {}
        bot._rms_read_warning_state = states
    now = time.monotonic()
    last, repeats = states.get(error_type, (None, 0))
    show_warning = last is None or now - last >= 300
    states[error_type] = (now, 0) if show_warning else (last, min(repeats + 1, 999_998))
    data = {
        "sample": token(symbol, 32),
        "error_type": error_type,
        "failures": repeats + 1 if show_warning else 1,
    }
    event = emit_event(bot, {
        "event_type": EventTypes.EMA_RMS_READ_FAILED,
        "level": "warning" if show_warning else "debug",
        "component": "ema.rms",
        "tags": [EventTags.EMA, EventTags.UNAVAILABLE],
        "status": "degraded",
        "data": data,
    })
    console = getattr(bot, "_live_event_console_available", None)
    if event is None or not (callable(console) and console()):
        logging.log(
            logging.WARNING if show_warning else logging.DEBUG,
            format_rms_read_failed_console(data),
        )


def _record_provisional_gaps(bot, windows, max_missing_minutes):
    now = time.monotonic()
    last = getattr(bot, "_rms_provisional_gap_event_at", None)
    if last is not None and now - last < 300:
        return
    bot._rms_provisional_gap_event_at = now
    emit_event(bot, {
        "event_type": EventTypes.EMA_RMS_PROVISIONAL_GAPS_USED,
        "level": "warning",
        "component": "ema.rms",
        "tags": [EventTags.EMA, EventTags.FALLBACK],
        "status": "degraded",
        "data": {
            "current_windows": windows["current"],
            "forager_windows": windows["forager"],
            "max_unverified_minutes": max_missing_minutes,
            "source": "previous_completed_close",
        },
    })


DEGRADED_REMINDER_SECONDS = 15 * 60
DEGRADED_UNAVAILABLE_DEBOUNCE_SECONDS = 30.0
DEGRADED_BRIDGED_DEBOUNCE_SECONDS = 90.0
CURRENT_ROLLOVER_GRACE_MS = 20_000
_DEGRADED_SAMPLE_LIMIT = 3


def _current_rollover_max_age_ms(now_ms: int, end_ts: int) -> int:
    """Allow the immediately preceding closed minute briefly after :00."""
    elapsed_ms = now_ms - (end_ts + ONE_MIN_MS)
    return ONE_MIN_MS if 0 <= elapsed_ms < CURRENT_ROLLOVER_GRACE_MS else 0


def _current_final_max_age_ms(now_ms: int, final_end: int, read_end: int) -> int:
    """Return the allowed current-scope age at final validation."""
    # Values were computed for `read_end` (allowing `read_end - ONE_MIN_MS` for
    # `current` briefly after `:00` while exchanges publish the newly closed 1m
    # candle). Accept a one-minute lag against `final_end` only when a single
    # minute boundary was crossed during the read or `now_ms` is still inside
    # the rollover grace window (never accepting data two minutes old).
    if final_end - read_end == ONE_MIN_MS:
        return ONE_MIN_MS
    if final_end == read_end:
        return _current_rollover_max_age_ms(now_ms, final_end)
    return 0


def _degradation_kinds(quality):
    kinds = []
    if quality["synthetic_15m_minutes"]:
        kinds.append("synthetic_15m")
    if quality["synthetic_1h_minutes"]:
        kinds.append("synthetic_1h")
    if quality["bridged_minutes"]:
        kinds.append("bridged")
    if quality["lookback_minutes"] < quality["ideal_lookback_minutes"]:
        kinds.append("short_lookback")
    return tuple(kinds)


def _non_bridged_kinds(kinds):
    return tuple(kind for kind in kinds if kind != "bridged")


def _degraded_sample(key, quality, kinds, failures):
    symbol, scope, span = key
    sample = {
        "symbol": token(symbol, 32),
        "scope": scope,
        "span_minutes": float(span),
        "kinds": list(kinds),
        **{name: int(value) for name, value in quality.items()},
    }
    if failures:
        sample["supplement_failures"] = {
            token(timeframe, 8): token(error_type, 32)
            for timeframe, error_type in sorted(failures.items())[:3]
        }
    return sample


def _sample_order(key):
    symbol, scope, span = key
    # Current-scope windows feed held and approved entry decisions.
    return scope != "current", symbol, span


def _record_degraded_inputs(
    bot, degraded, failures_by_symbol, *, complete=(), unavailable=()
):
    """Report best-effort RMS windows on transition, with a bounded reminder."""
    state = getattr(bot, "_rms_degraded_input_state", None) or {}
    previous = state.get("kinds", {})
    pending_unavailable = dict(state.get("pending_unavailable", {}))
    pending_bridged = state.get("pending_bridged", {})
    pending_bridged_unavailable = state.get("pending_bridged_unavailable", {})
    visible_pending_bridged = set(state.get("visible_pending_bridged", ()))
    warned_at = state.get("warned_at")
    now = time.monotonic()
    complete_set = set(complete)
    unavailable_set = set(unavailable)

    observed_kinds = {
        key: _degradation_kinds(quality) for key, quality in degraded.items()
    }
    current = {}
    next_pending_bridged = {}
    for key, raw_kinds in observed_kinds.items():
        unavail_since = pending_unavailable.pop(key, None)
        outage_expired = (
            unavail_since is not None
            and now - unavail_since >= DEGRADED_UNAVAILABLE_DEBOUNCE_SECONDS
        )
        prev_kinds = previous.get(key)
        prev_tuple = prev_kinds or ()
        if (
            raw_kinds != prev_tuple
            and _non_bridged_kinds(raw_kinds) == _non_bridged_kinds(prev_tuple)
        ):
            pending = (
                None
                if outage_expired
                else (pending_bridged.get(key) or pending_bridged_unavailable.get(key))
            )
            first_seen_at = (
                pending[1] if pending is not None and pending[0] == raw_kinds else now
            )
            if now - first_seen_at < DEGRADED_BRIDGED_DEBOUNCE_SECONDS:
                next_pending_bridged[key] = (raw_kinds, first_seen_at)
                if prev_kinds is not None:
                    current[key] = prev_kinds
                continue
        current[key] = raw_kinds
    entered = sorted(
        (key for key in current if previous.get(key) != current[key]),
        key=_sample_order,
    )
    recovered = []
    lost_availability = []
    dropped = []
    held_previous = {}
    for key, prev_kinds in previous.items():
        if key in current:
            continue
        if key in complete_set:
            pending_unavailable.pop(key, None)
            recovered.append(key)
        elif key in unavailable_set:
            first_unavail_at = pending_unavailable.get(key)
            if first_unavail_at is None:
                pending_unavailable[key] = now
                held_previous[key] = prev_kinds
                if key in pending_bridged:
                    next_pending_bridged[key] = pending_bridged[key]
            elif now - first_unavail_at >= DEGRADED_UNAVAILABLE_DEBOUNCE_SECONDS:
                pending_unavailable.pop(key, None)
                lost_availability.append(key)
            else:
                held_previous[key] = prev_kinds
                if key in pending_bridged:
                    next_pending_bridged[key] = pending_bridged[key]
        else:
            pending_unavailable.pop(key, None)
            dropped.append(key)
    next_pending_bridged_unavailable = {}
    prior_pending_only = {
        key: entry
        for key, entry in {**pending_bridged_unavailable, **pending_bridged}.items()
        if key not in previous and key not in current and key not in next_pending_bridged
    }
    for key, pending_entry in prior_pending_only.items():
        if key in unavailable_set:
            first_unavail_at = pending_unavailable.get(key)
            if first_unavail_at is None:
                pending_unavailable[key] = now
                next_pending_bridged_unavailable[key] = pending_entry
            elif now - first_unavail_at >= DEGRADED_UNAVAILABLE_DEBOUNCE_SECONDS:
                pending_unavailable.pop(key, None)
                lost_availability.append(key)
            else:
                next_pending_bridged_unavailable[key] = pending_entry
        else:
            pending_unavailable.pop(key, None)
            if key in visible_pending_bridged:
                if key in complete_set:
                    recovered.append(key)
                else:
                    dropped.append(key)
    pending_unavailable = {
        key: ts
        for key, ts in pending_unavailable.items()
        if key in held_previous or key in next_pending_bridged_unavailable
    }
    recovered.sort(key=_sample_order)
    lost_availability.sort(key=_sample_order)
    dropped.sort(key=_sample_order)
    cleared = sorted(recovered + lost_availability + dropped, key=_sample_order)
    next_kinds = {**held_previous, **current}
    reminder_due = bool(current) and (
        warned_at is None or now - warned_at >= DEGRADED_REMINDER_SECONDS
    )
    should_emit = bool(entered or cleared or reminder_due)
    if should_emit and current:
        warned_at = now
    pending_bridged_only = {
        key: entry
        for key, entry in next_pending_bridged.items()
        if key not in current and key not in held_previous
    }
    next_visible_pending_bridged = {
        key
        for key in visible_pending_bridged
        if key in pending_bridged_only or key in next_pending_bridged_unavailable
    }
    if should_emit and not current and not lost_availability and (
        held_previous or pending_bridged_only or next_pending_bridged_unavailable
    ):
        next_visible_pending_bridged.update(pending_bridged_only)
        next_visible_pending_bridged.update(next_pending_bridged_unavailable)
    bot._rms_degraded_input_state = {
        "kinds": next_kinds,
        "pending_unavailable": pending_unavailable,
        "pending_bridged": next_pending_bridged,
        "pending_bridged_unavailable": next_pending_bridged_unavailable,
        "visible_pending_bridged": next_visible_pending_bridged,
        "warned_at": warned_at,
    }
    if not should_emit:
        return
    sample_keys = entered + sorted(
        (key for key in current if key not in set(entered)), key=_sample_order
    )
    samples = [
        _degraded_sample(
            key, degraded[key], observed_kinds[key], failures_by_symbol.get(key[0], {})
        )
        for key in sample_keys[:_DEGRADED_SAMPLE_LIMIT]
    ]
    pending_unavailable_count = len(held_previous) + len(
        next_pending_bridged_unavailable
    )
    if current:
        transition = "entered" if entered else "cleared" if cleared else "reminder"
        level = "warning"
        status = "degraded"
        cleared_sample_keys = cleared
    elif lost_availability:
        # Never claim inputs are complete again when a previously degraded
        # window became stale or unavailable instead of recovering to exact 1m.
        transition = "unavailable"
        level = "warning"
        status = "unavailable"
        cleared_sample_keys = lost_availability
    elif held_previous or pending_bridged_only or next_pending_bridged_unavailable:
        # Preserve immediate reporting of genuine recoveries and scope drops
        # without claiming all tracked inputs are complete while another
        # accepted degraded window remains inside debounce.
        transition = "partial_cleared"
        level = "info"
        status = "degraded"
        cleared_sample_keys = cleared
    elif recovered:
        transition = "cleared"
        level = "info"
        status = "recovered"
        cleared_sample_keys = recovered
    else:
        transition = "dropped"
        level = "info"
        status = "cleared"
        cleared_sample_keys = dropped
    data = {
        "transition": transition,
        "degraded_windows": len(current),
        "entered_windows": len(entered),
        "cleared_windows": len(cleared),
        "recovered_windows": len(recovered),
        "unavailable_windows": len(lost_availability),
        "dropped_windows": len(dropped),
        "pending_unavailable_windows": pending_unavailable_count,
        "pending_bridged_windows": len(pending_bridged_only),
        "kinds": sorted({kind for key in current for kind in observed_kinds[key]}),
        "samples": samples,
        "more_windows": max(0, len(current) - len(samples)),
        "cleared_samples": [
            {"symbol": token(symbol, 32), "scope": scope, "span_minutes": float(span)}
            for symbol, scope, span in cleared_sample_keys[:_DEGRADED_SAMPLE_LIMIT]
        ],
    }
    event = emit_event(bot, {
        "event_type": EventTypes.EMA_RMS_DEGRADED_INPUTS,
        "level": level,
        "component": "ema.rms",
        "tags": [EventTags.EMA, EventTags.FALLBACK],
        "status": status,
        "data": data,
    })
    console = getattr(bot, "_live_event_console_available", None)
    if event is None or not (callable(console) and console()):
        logging.log(
            logging.WARNING if level == "warning" else logging.INFO,
            format_rms_degraded_inputs_console(data),
        )


async def read_required(bot, symbols, cache_only_symbols, forager_age_by_symbol=None):
    """Collect the strict cooldown and bounded-age ranking RMS inputs."""
    current = {symbol: {} for symbol in symbols}
    ranking = {symbol: {} for symbol in symbols}
    active_sides = [side for side in ("long", "short") if bot.is_pside_enabled(side)]
    side_spans = {
        side: float(bot.bot_value(side, "rms_directionality_ema_span_minutes"))
        for side in active_sides
    }
    ranking_spans = {
        side_spans[side] for side in active_sides if scoring_enabled(bot, side, symbols)
    }
    required = {
        symbol: {
            "current": {
                side_spans[side] for side in active_sides if adverse_enabled(bot, side, symbol)
            },
            "forager": ranking_spans,
        }
        for symbol in symbols
    }
    bot.cm.prune_rms_emas(required)
    ages = {
        symbol: max(0, int((forager_age_by_symbol or {}).get(symbol, 0)))
        for symbol in symbols
    }
    start_now_ms = int(bot.get_exchange_time())
    end = start_now_ms // ONE_MIN_MS * ONE_MIN_MS - ONE_MIN_MS
    current_max_age_ms = _current_rollover_max_age_ms(start_now_ms, end)
    observations = {}
    for symbol, spans in required.items():
        if not any(spans.values()):
            continue
        try:
            observations[symbol] = await bot.cm.get_rms_emas(
                symbol,
                spans,
                end_ts=end,
                forager_max_age_ms=ages[symbol],
                allow_remote_fetch=symbol not in cache_only_symbols,
                current_max_age_ms=current_max_age_ms,
            )
        except (ccxt.NetworkError, OhlcvFetchError, OSError, TimeoutError) as exc:
            run_diagnostic_step(
                "record RMS candle read failure",
                lambda exc=exc: _log_read_failure(bot, symbol, exc),
            )
        await asyncio.sleep(0)

    final_now_ms = int(bot.get_exchange_time())
    final_end = final_now_ms // ONE_MIN_MS * ONE_MIN_MS - ONE_MIN_MS
    # Forager scope is always checked strictly against `final_end`.
    current_final_max_age_ms = _current_final_max_age_ms(final_now_ms, final_end, end)
    # If a current-scope rollover-grace observation was invalidated in-flight
    # (for example because that symbol's newly closed candle arrived while
    # reading later symbols) and the minute cutoff is still unchanged, perform
    # one bounded cache-only re-read with `current_final_max_age_ms` (`0` once
    # grace expires) so final validation can consume an already-stored fresh
    # candle without a one-cycle missing-input flap and still fail closed if
    # none is cached.
    reread_current = {}
    if final_end == end:
        for symbol in required:
            current_values = observations.get(symbol, {}).get("current", {})
            invalidated_grace_spans = {
                span
                for span, observation in current_values.items()
                if observation[1] < end
                and bot.cm.cached_rms_ema(symbol, "current", span) != observation
            }
            if invalidated_grace_spans:
                reread_current[symbol] = invalidated_grace_spans
    if reread_current:
        for symbol, spans in reread_current.items():
            try:
                refreshed = await bot.cm.get_rms_emas(
                    symbol,
                    {"current": spans},
                    end_ts=final_end,
                    forager_max_age_ms=0,
                    allow_remote_fetch=False,
                    current_max_age_ms=current_final_max_age_ms,
                )
            except (ccxt.NetworkError, OhlcvFetchError, OSError, TimeoutError) as exc:
                run_diagnostic_step(
                    "record RMS candle read failure",
                    lambda exc=exc, symbol=symbol: _log_read_failure(bot, symbol, exc),
                )
            else:
                current_obs = observations.setdefault(symbol, {}).setdefault("current", {})
                for span in spans:
                    current_obs.pop(span, None)
                current_obs.update(refreshed.get("current", {}))
            await asyncio.sleep(0)
        final_now_ms = int(bot.get_exchange_time())
        final_end = final_now_ms // ONE_MIN_MS * ONE_MIN_MS - ONE_MIN_MS
        current_final_max_age_ms = _current_final_max_age_ms(final_now_ms, final_end, end)
    quality_of = getattr(bot.cm, "rms_input_quality", None)
    degraded = {}
    complete_windows = set()
    unavailable_windows = set()
    missing = {}
    provisional_windows = {"current": 0, "forager": 0}
    max_missing_minutes = 0
    for symbol, spans in required.items():
        for scope, values in observations.get(symbol, {}).items():
            output = current[symbol] if scope == "current" else ranking[symbol]
            age_ms = current_final_max_age_ms if scope == "current" else ages[symbol]
            for span, observation in values.items():
                value, source_end = observation
                # Earlier symbols may have been corrected during a later read.
                if (
                    0 <= final_end - source_end <= age_ms
                    and bot.cm.cached_rms_ema(symbol, scope, span) == observation
                ):
                    output[span] = value
                    unverified = bot.cm.rms_unverified_gap_minutes(symbol, scope, span)
                    provisional_windows[scope] += int(unverified > 0)
                    max_missing_minutes = max(max_missing_minutes, unverified)
                    quality = quality_of(symbol, scope, span) if callable(quality_of) else None
                    if quality is not None:
                        degraded[(symbol, scope, span)] = quality
                    else:
                        complete_windows.add((symbol, scope, span))
        unavailable = {
            "current": sorted(spans["current"] - current[symbol].keys()),
            "forager": sorted(spans["forager"] - ranking[symbol].keys()),
        }
        for scope, missing_spans in unavailable.items():
            for span in missing_spans:
                unavailable_windows.add((symbol, scope, span))
        if any(unavailable.values()):
            missing[symbol] = unavailable
    if max_missing_minutes:
        run_diagnostic_step(
            "record provisional RMS gaps",
            lambda: _record_provisional_gaps(bot, provisional_windows, max_missing_minutes),
        )
    failures_of = getattr(bot.cm, "rms_supplement_failures", None)
    failures_by_symbol = {
        symbol: failures_of(symbol) if callable(failures_of) else {}
        for symbol in {key[0] for key in degraded}
    }
    run_diagnostic_step(
        "record degraded RMS inputs",
        lambda: _record_degraded_inputs(
            bot,
            degraded,
            failures_by_symbol,
            complete=complete_windows,
            unavailable=unavailable_windows,
        ),
    )
    return current, ranking, missing
