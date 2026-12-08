"""Operator health/recovery contracts, entirely offline."""
import logging
from types import SimpleNamespace

from live.console_health import readiness_payload, log_trailing_recovery
from live.event_bus import format_periodic_health_summary, split_health_console
from live.freshness import FreshnessLedger


def test_health_does_not_infer_waiting_from_absent_orders():
    ledger = FreshnessLedger(now_ms=10_000)
    for name in ('positions', 'balance', 'open_orders'):
        ledger.stamp(name, now_ms=9_000)
    bot = SimpleNamespace(user='example', freshness_ledger=ledger,
        positions={symbol: {'long': {'size': 1}, 'short': {'size': 0}}
                   for symbol in ('REST', 'WAIT', 'BLOCK', 'UNKNOWN')},
        open_orders={'REST': [dict(symbol='REST', position_side='long', side='sell')]},
        _orchestrator_trailing_unavailable_reasons={'BLOCK': ['missing_candles']},
        _build_trailing_status_items=lambda: [dict(symbol='WAIT', pside='long', kind='close',
            payload=dict(status='waiting_threshold'))])
    result = readiness_payload(bot, 10_000)
    assert result['close_coverage'] == dict(resting=1, waiting=1, blocked=1, unknown=1)
    assert result['account_age_ms'] == 1000
    bot._authoritative_pending_confirmations = {'positions': ledger.epoch + 1}
    result = readiness_payload(bot, 10_000)
    assert result['account_age_ms'] is None
    assert result['account_pending'] == ['positions']


def test_recovery_is_immediate_once_and_flat_is_not_called_ready(caplog):
    bot = SimpleNamespace(positions={'BTC': {'long': {'size': 1}}})
    with caplog.at_level(logging.INFO):
        log_trailing_recovery(bot, {'BTC': ['pending'], 'ETH': ['candles']}, 1000)
        log_trailing_recovery(bot, {'BTC': ['candles']}, 3000)
        log_trailing_recovery(bot, {}, 5000)
        log_trailing_recovery(bot, {}, 6000)
    messages = [r.message for r in caplog.records]
    assert len(messages) == 2
    assert 'blocker cleared symbol=ETH' in messages[0]
    assert 'inputs recovered symbol=BTC wait=4.0s' in messages[1]
    assert 'trailing_evaluation_resumed' in messages[1]


def test_recovery_sink_failure_isolated_and_retried(monkeypatch):
    bot = SimpleNamespace(positions={'BTC': {'long': {'size': 1}}})
    log_trailing_recovery(bot, {'BTC': ['pending']}, 1000)
    def fail(*args):
        raise OSError('sink failed')
    monkeypatch.setattr(logging, 'info', fail)
    log_trailing_recovery(bot, {}, 3000)
    assert 'BTC' in bot._console_trailing_blocked_since


def test_heartbeat_labels_unknowns_and_preserves_anomalies_with_bounded_rows():
    data = dict(bot_label='example', uptime_ms=86400000, last_loop_duration_ms=26000,
        positions_long=10, positions_short=2, open_order_count=4,
        close_coverage=dict(resting=4, waiting=6, blocked=1, unknown=1),
        ordinary_plan_status="stale", equity=None, rate_limits=2, event_queue_wait_ms_max=1000,
        account_age_ms=None, account_pending=['positions'], cpu_percent=88.,
        errors_last_hour=1, ws_reconnects=3, health_summary_lag_ms=71000,
        event_queue_depth=8, event_queue_maxsize=128, event_dropped_total=2,
        event_sink_error_total=1, event_pipeline_worker_alive=False)
    message = format_periodic_health_summary(data)
    assert message.startswith('[health] last_accepted_plan=? last_order_ack=? pos=10L/2S')
    for expected in ('orders=4', 'loop=26.0s', 'acct_age=?', 'plan=stale',
                     'equity=unavail', 'rl=2', 'ws_reconn=3', 'ev_stall=1.0s',
                     'summary_late=71.0s', 'account_pending=positions', 'execution_errors_1h=1/10',
                     'event_drop=2', 'sink_err=1', 'event_worker=dead'):
        assert expected in message
    assert 'rss=' not in message and 'last_loop=' not in message
    lines = split_health_console(message)
    assert all(len('2026-01-01T00:00:00Z WARNING  [hyperliquid] ' + line) <= 240 for line in lines)
    assert 'event_worker=dead' in lines[-1]


def test_ws_console_echo_classification_never_hides_fill_progress_or_mutates_batch(monkeypatch):
    from live.console_health import ws_presentation_self_echo
    import utils
    monkeypatch.setattr(utils, 'utc_ms', lambda: 1_000_000)
    order = dict(id='one', symbol='BTC', side='buy', price=100, qty=1,
                 status='open', filled=0, remaining=1, amount=1,
                 _pb_order_update_requires_authoritative_refresh=True)
    recent = [{**order, 'execution_timestamp': 999_000}]
    bot = SimpleNamespace(recent_order_executions=recent)
    assert ws_presentation_self_echo(bot, [order]) is True
    assert order['_pb_order_update_requires_authoritative_refresh'] is True
    assert bot.recent_order_executions is recent
    bot.exchange = "weex"
    bot.recent_order_cancellations = recent
    for status in ("pending", "canceling"):
        assert ws_presentation_self_echo(bot, [{**order, "status": status}])
        assert not ws_presentation_self_echo(bot, [{**order, "status": status, "filled": .25}])
    assert ws_presentation_self_echo(bot, [{**order, 'filled': .25}]) is False
    assert ws_presentation_self_echo(bot, [{**order, 'remaining': .75}]) is False
    assert ws_presentation_self_echo(bot, [{**order, 'filled': 'invalid'}]) is False
    assert ws_presentation_self_echo(bot, [{**order, 'price': 101}]) is False
    assert ws_presentation_self_echo(bot, [{**order, 'id': 'external'}]) is False


def test_normalized_short_close_is_resting_without_reduce_only_flag():
    bot = SimpleNamespace(positions={'BTC': {'short': {'size': -1}}},
        open_orders={'BTC': [dict(symbol='BTC', position_side='short', side='buy')]})
    assert readiness_payload(bot, 1000)['close_coverage'] == dict(
        resting=1, waiting=0, blocked=0, unknown=0)


def test_phase_breakdown_and_current_fill_readiness_are_observations(caplog):
    ledger = FreshnessLedger(now_ms=1000)
    for name in ('positions', 'balance', 'open_orders', 'fills'):
        ledger.stamp(name, now_ms=1000)
    bot = SimpleNamespace(user='example', freshness_ledger=ledger,
        positions={'BTC': {'long': {'size': 1}}},
        _authoritative_pending_confirmations={'fills': ledger.epoch + 1},
        recent_order_executions=[{'execution_timestamp': 1000}],
        _console_last_write_ms=1000,
        _console_last_cycle_completed_ms=2000)
    with caplog.at_level(logging.INFO):
        log_trailing_recovery(bot, {'BTC': ['position_fill_confirmation_pending']}, 1000)
        log_trailing_recovery(bot, {'BTC': ['missing_candles']}, 3000)
        payload = readiness_payload(bot, 5000)
        assert payload['trailing_wait_samples'] == [dict(symbol='BTC', phase='candle_input', age_ms=4000)]
        assert payload['fills_pending'] is True
        assert payload['account_surface_ages_ms']['fills'] == 4000
        assert payload['last_cycle_completed_age_ms'] == 3000
        assert payload['last_write_age_ms'] == 4000
        log_trailing_recovery(bot, {}, 5000)
    assert 'fill=2.0s candles=2.0s other=0.0s polls=2' in caplog.text
    assert bot.positions == {'BTC': {'long': {'size': 1}}}
    assert readiness_payload(bot, 6000)['trailing_wait_count'] == 0


def test_readiness_observer_is_bounded():
    bot = SimpleNamespace(positions={})
    log_trailing_recovery(bot, {str(i): ['missing_candles'] for i in range(1000)}, 1000)
    assert len(bot._console_trailing_waits) == 256
    assert len(bot._console_trailing_blocked_since) == 256


def test_console_retry_freezes_observed_recovery_time(monkeypatch, caplog):
    bot = SimpleNamespace(positions={'BTC': {'long': {'size': 1}}})
    log_trailing_recovery(bot, {'BTC': ['position_fill_confirmation_pending']}, 1000)
    with monkeypatch.context() as patch:
        patch.setattr(logging, 'info', lambda *args: (_ for _ in ()).throw(OSError('sink')))
        log_trailing_recovery(bot, {}, 3000)
    with caplog.at_level(logging.INFO):
        log_trailing_recovery(bot, {}, 10000)
    assert 'wait=2.0s fill=2.0s' in caplog.text


def test_wait_cap_retains_ages_and_reports_untracked_held_symbols():
    symbols = {str(i): ['missing_candles'] for i in range(1000)}
    bot = SimpleNamespace(positions={symbol: {'long': {'size': 1}} for symbol in symbols},
                          _orchestrator_trailing_unavailable_reasons=symbols)
    log_trailing_recovery(bot, symbols, 1000)
    tracked = set(bot._console_trailing_waits)
    log_trailing_recovery(bot, symbols, 11000)
    assert set(bot._console_trailing_waits) == tracked
    assert all(row['since_ms'] == 1000 and row['polls'] == 2
               for row in bot._console_trailing_waits.values())
    payload = readiness_payload(bot, 11000)
    assert payload['trailing_wait_count'] == 1000
    assert payload['trailing_wait_overflow_count'] == 744
    assert payload['trailing_wait_max_ms'] == 10000
    assert 'wait_untracked=744' in format_periodic_health_summary(payload)
    log_trailing_recovery(bot, {symbol: symbols[symbol] for symbol in tracked}, 12000)
    assert bot._console_trailing_wait_overflow == 0


def test_last_write_survives_retry_cache_pruning(monkeypatch):
    from live import reconciler
    bot = SimpleNamespace(recent_order_executions=[], recent_order_cancellations=[])
    clock = [1000]
    monkeypatch.setattr(reconciler, '_utc_ms', lambda: clock[0])
    reconciler.add_to_recent_order_executions(bot, {'id': 'create'})
    bot.recent_order_executions.clear()
    assert readiness_payload(bot, 901000)['last_write_age_ms'] == 900000
    clock[0] = 901000
    reconciler.add_to_recent_order_cancellations(bot, {'id': 'cancel'})
    bot.recent_order_cancellations.clear()
    assert readiness_payload(bot, 1801000)['last_write_age_ms'] == 900000


def test_health_labels_execution_budget_and_passive_async_failures_separately():
    message = format_periodic_health_summary(dict(errors_last_hour=0, async_errors_total=4,
        last_cycle_completed_age_ms=0, last_write_age_ms=None))
    assert 'execution_errors_1h=' not in message
    assert 'async_errors_total=4' in message
    assert 'last_order_ack=?' in message


def test_health_ack_tracks_only_acknowledged_connector_results(monkeypatch):
    from live.event_bus import EventTypes, ReasonCodes
    from live.event_emitters import emit_execution_order_event

    bot = SimpleNamespace(
        _emit_live_event=lambda *args, **kwargs: None,
        _current_live_event_cycle_id=lambda: None,
    )
    monkeypatch.setattr("live.event_emitters.utc_ms", lambda: 1_000)
    emit_execution_order_event(
        bot, event_type=EventTypes.EXECUTION_CREATE_FAILED, order=None,
        action="create", status="failed",
    )
    assert readiness_payload(bot, 2_000)["last_order_ack_age_ms"] is None
    emit_execution_order_event(
        bot, event_type=EventTypes.EXECUTION_CREATE_SUCCEEDED, order=None,
        action="create", status="succeeded", reason_code=ReasonCodes.EXCHANGE_ACKNOWLEDGED,
    )
    assert "last_order_ack=1.0s" in format_periodic_health_summary(readiness_payload(bot, 2_000))


def test_first_plan_is_logged_once_after_startup(caplog):
    from live.console_health import observe_ordinary_acceptance
    from live.event_bus import EventTypes, LiveEvent, format_console_event

    assert format_console_event(LiveEvent(EventTypes.BOT_READY)) == "[boot] startup checks complete"
    bot = SimpleNamespace(_bot_ready=True)
    with caplog.at_level(logging.INFO):
        observe_ordinary_acceptance(bot, 1_000)
        observe_ordinary_acceptance(bot, 2_000)
    assert caplog.messages.count("[boot] first ordinary plan accepted") == 1


def test_stuck_ordinary_preparation_without_defer_reports_stall_and_recovery(caplog):
    from live.console_health import (
        observe_ordinary_acceptance,
        observe_ordinary_outer_cycle,
        ordinary_progress_payload,
    )
    from live.event_bus import ConsoleSummarySink, ListEventSink, LiveEvent, LiveEventPipeline
    from live.event_emitters import emit_live_cycle_completed

    owner = SimpleNamespace(_ordinary=SimpleNamespace(done=lambda: False), _ordinary_started_ms=1_000)
    structured = ListEventSink()
    pipeline = LiveEventPipeline(structured_sinks=[structured], console_sink=ConsoleSummarySink())
    bot = SimpleNamespace(
        _hsl_live=owner,
        _live_event_pipeline=pipeline,
        _emit_live_event=lambda kind, **fields: pipeline.emit(LiveEvent(kind, **fields)),
    )
    caplog.set_level(logging.INFO)
    observe_ordinary_outer_cycle(bot, 1_000, accepted=False)
    assert not ordinary_progress_payload(bot, 300_999)["ordinary_progress"]["stalled"]
    stall = observe_ordinary_outer_cycle(bot, 301_000, accepted=False)
    assert observe_ordinary_outer_cycle(bot, 310_000, accepted=False) is None
    assert ordinary_progress_payload(bot, 310_000)["ordinary_progress"]["stalled"]
    assert readiness_payload(bot, 310_000)["ordinary_pending_age_ms"] == 309_000
    emit_live_cycle_completed(
        bot, cycle_id="cy_1", loop_start_ms=310_000, timings_ms={},
        ordinary_pending=True, ordinary_pending_age_ms=309_000, ordinary_stall=stall,
    )
    assert pipeline.close()
    assert caplog.text.count("ordinary planning stalled") == 1
    assert "reason=preparation_pending" in caplog.text
    [event] = structured.events
    assert event.level == "warning"
    assert event.data["ordinary_stalled"] is True
    assert event.data["ordinary_pending_age_ms"] == 309_000
    assert event.data["ordinary_stall"] == {
        "without_acceptance_ms": 300_000,
        "phase": "unknown",
        "reason": "preparation_pending",
        "missing_surfaces": [],
    }

    observe_ordinary_acceptance(bot, 315_000)
    observe_ordinary_acceptance(bot, 316_000)
    assert caplog.text.count("ordinary planning recovered") == 1
    assert not ordinary_progress_payload(bot, 316_000)["ordinary_progress"]["stalled"]


def test_pending_ordinary_stall_reports_true_pending_age_without_prior_wait_start():
    from live.console_health import observe_ordinary_outer_cycle, ordinary_progress_payload

    owner = SimpleNamespace(_ordinary=SimpleNamespace(done=lambda: False), _ordinary_started_ms=1_000)
    bot = SimpleNamespace(_hsl_live=owner)
    stall = observe_ordinary_outer_cycle(bot, 305_000, accepted=False)
    assert stall == {
        "without_acceptance_ms": 304_000,
        "phase": "unknown",
        "reason": "preparation_pending",
        "missing_surfaces": [],
    }
    assert ordinary_progress_payload(bot, 305_000)["ordinary_progress"]["without_acceptance_ms"] == 304_000


def test_startup_default_and_weight_details_stay_at_debug(caplog):
    from config.log_output import log_config_message

    with caplog.at_level(logging.DEBUG):
        log_config_message(True, logging.INFO, "Adding missing key -> val %s -> %s to config", "example", 1)
        log_config_message(True, logging.INFO, "normalizing bot.long.forager.score_weights to relative unit-sum weights")
        log_config_message(True, logging.WARNING, "example warning")
    assert [record.levelno for record in caplog.records] == [
        logging.DEBUG, logging.DEBUG, logging.WARNING,
    ]


def test_realized_loss_gate_blocked_position_counts_as_blocked_not_unknown_or_trailing_wait():
    from live.event_bus import ReasonCodes
    from passivbot_monitor import observe_planned_close_availability

    bot = SimpleNamespace(
        positions={
            "LOSS": {"long": {"size": 2.0}, "short": {"size": 0.0}},
            "REST": {"long": {"size": 1.0}, "short": {"size": 0.0}},
            "UNKN": {"long": {"size": 1.0}, "short": {"size": 0.0}},
        },
        open_orders={"REST": [dict(symbol="REST", position_side="long", side="sell", reduce_only=True)]},
    )
    out = {
        "orders": [],
        "diagnostics": {
            "close_availability": [
                {"symbol_idx": 0, "pside": "long", "status": "evaluated_with_orders"},
                {"symbol_idx": 1, "pside": "long", "status": "evaluated_with_orders"},
            ],
            "loss_gate_blocks": [
                {"symbol_idx": 0, "pside": "long"},
                {"symbol_idx": 1, "pside": "long"},
            ],
        },
    }
    observe_planned_close_availability(
        bot, out, {0: "LOSS", 1: "REST"}, realized_loss_budget_degraded=False
    )
    assert bot._monitor_close_availability[("LOSS", "long")] == ReasonCodes.REALIZED_LOSS_GATE_BLOCKED
    payload = readiness_payload(bot, 10_000)
    # LOSS is policy-blocked -> blocked (not unknown), REST still has a resting close -> resting,
    # UNKN has no resting/waiting/blocked signal -> unknown.
    assert payload["close_coverage"] == dict(resting=1, waiting=0, blocked=1, unknown=1)
    # Policy-blocked closes must not inflate trailing input wait counters.
    assert payload["trailing_wait_count"] == 0
    assert payload["trailing_wait_overflow_count"] == 0
    summary = format_periodic_health_summary(payload)
    assert "close=resting:1/waiting:0/blocked:1/unknown:1" in summary
    assert "wait_untracked=" not in summary

    # When the loss gate reopens and admits a close, policy_blocked clears on the next plan.
    out_reopened = {
        "orders": [{"symbol_idx": 0, "pside": "long", "order_type": "close_grid_long"}],
        "diagnostics": {
            "close_availability": [{"symbol_idx": 0, "pside": "long", "status": "evaluated_with_orders"}],
            "loss_gate_blocks": [],
        },
    }
    observe_planned_close_availability(
        bot, out_reopened, {0: "LOSS"}, realized_loss_budget_degraded=False
    )
    payload_after = readiness_payload(bot, 11_000)
    assert payload_after["close_coverage"] == dict(resting=1, waiting=0, blocked=0, unknown=2)
