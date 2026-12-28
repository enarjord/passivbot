"""Bounded, scope-local position/fill settling shared by fetch and write admission.

This is observation scheduling, never a certificate of fill completeness or risk
permission. Expiry releases only this gate. Current account/quote and Rust intent
checks still apply. A failed/missing fill can never renew the deadline.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import logging
import time
from typing import Callable
from urllib.parse import urlsplit

SETTLE_SECONDS = 5.0
MAX_WAIT_SECONDS = 15.0


class FetchSkipped(Exception):
    """No exchange fetch occurred; do not renew any acquisition receipt."""


class WriteDeferred(Exception):
    """Observation changed while a connector request was queued."""

    def __init__(self, *, predicate=None):
        super().__init__()
        self.predicate = predicate


_write_context = ContextVar("position_fill_write", default=None)
_denial = ContextVar("write_denial", default=None)


def deny_write(predicate: str) -> bool:
    """Return False and label the first failure inside an observed check."""
    if _denial.get() == "":
        _denial.set(predicate)
    return False


def observe_admission(check, *args):
    """Keep the original boolean and capture detail for this synchronous call only."""
    token = _denial.set("")
    try:
        allowed = check(*args)
        return allowed, _denial.get() or None
    finally:
        _denial.reset(token)


@dataclass
class WriteContext:
    bot: object
    order: dict
    guarded: bool
    action: str | None
    recheck: Callable[[dict], bool] | None
    submitted: bool = False
    callbacks: list = field(default_factory=list)


def defer_submission(callback):
    """Queue provenance until the transport has admitted the actual write."""
    context = _write_context.get()
    if context is None or not context.guarded or context.submitted:
        return False
    context.callbacks.append(callback)
    return True


def _format_transport_request(url, method) -> str:
    verb = str(method or "GET").upper()
    if not url:
        return verb
    try:
        path = urlsplit(str(url)).path or "/"
    except ValueError:
        return verb
    return f"{verb} {path}"


def _emit_transport_diagnostic(
    bot,
    *,
    reason_code: str,
    status: str,
    action,
    data: dict,
    fallback_fmt: str,
    fallback_args: tuple,
) -> None:
    emit = getattr(bot, "_emit_live_event", None)
    if callable(emit):
        try:
            from live.event_bus import EventTags, EventTypes

            tags = [EventTags.EXECUTION, EventTags.ORDER]
            if isinstance(action, str) and action:
                tags.append(action)
            emitted = emit(
                EventTypes.EXECUTION_AMBIGUOUS,
                level="warning",
                component="execution.order_write",
                tags=tuple(tags),
                status=status,
                reason_code=reason_code,
                data=data,
            )
            if emitted is not None:
                return
        except Exception:
            pass
    try:
        logging.warning(fallback_fmt, *fallback_args)
    except Exception:
        pass


def _is_transport_write(
    bot, *, url=None, method="GET", headers=None, body=None, action=None
) -> bool:
    classifier = getattr(bot, "_is_transport_write_request", None)
    if callable(classifier):
        try:
            result = classifier(url=url, method=method, headers=headers, body=body)
        except Exception as exc:
            from live.event_bus import ReasonCodes

            req = _format_transport_request(url, method)
            err_type = type(exc).__name__
            _emit_transport_diagnostic(
                bot,
                reason_code=ReasonCodes.TRANSPORT_WRITE_CLASSIFIER_FAILED,
                status="degraded",
                action=action,
                data={
                    "error_type": err_type,
                    "request": req,
                    "fallback": "treat_as_write",
                },
                fallback_fmt=(
                    "[order] transport write classifier failed; treating request as write | "
                    "error_type=%s request=%s"
                ),
                fallback_args=(err_type, req),
            )
            return True
        return True if result is None else bool(result)
    return str(method or "GET").upper() != "GET"


def check_transport_admission(*, is_write=True, prepare_write=None, request_summary=None):
    """Check admission and finish any synchronous transport preparation."""
    context = _write_context.get()
    if context is None:
        if prepare_write is not None:
            prepare_write(None)
        return
    settling = not permits(context.bot, context.order, context.action)
    allowed, predicate = True, None
    if not settling and is_write and context.recheck is not None:
        allowed, predicate = observe_admission(context.recheck, context.order)
    if settling or not allowed:
        if context.submitted:
            # A prior attempt may already exist at the exchange. Preserve its
            # ambiguous submission provenance instead of reporting "never sent".
            from ccxt.base.errors import NetworkError
            from live.event_bus import ReasonCodes

            reason = "position/fill settling" if settling else "current write admission"
            summary = (request_summary() if callable(request_summary) else request_summary) or "unknown"
            symbol = context.order.get("symbol")
            pside = context.order.get("position_side") or context.order.get("pside")
            _emit_transport_diagnostic(
                context.bot,
                reason_code=ReasonCodes.TRANSPORT_WRITE_RETRY_DEFERRED,
                status="deferred",
                action=context.action,
                data={
                    "defer_reason": reason,
                    "action": context.action,
                    "symbol": symbol,
                    "position_side": pside,
                    "request": summary,
                },
                fallback_fmt=(
                    "[order] transport write retry deferred after submission | "
                    "reason=%s action=%s symbol=%s pside=%s request=%s"
                ),
                fallback_args=(reason, context.action, symbol, pside, summary),
            )
            raise NetworkError(f"{reason} deferred a submitted request retry")
        raise WriteDeferred(
            predicate="position_fill_settling" if settling else predicate
        )
    if is_write and context.submitted and prepare_write is not None:
        from ccxt.base.errors import NetworkError

        raise NetworkError("durably tracked request cannot be retried in place")
    if is_write and not context.submitted:
        if prepare_write is not None:
            undo = prepare_write(context)
            # A durable write can spend time on disk after the initial check.
            if undo is not None and context.recheck is not None:
                allowed, predicate = observe_admission(context.recheck, context.order)
                if not allowed:
                    undo()
                    raise WriteDeferred(predicate=predicate)
        context.submitted = True
        callbacks, context.callbacks = context.callbacks, []
        for callback in callbacks:
            callback()


@contextmanager
def connector_context(bot, order, action=None, *, recheck=None):
    client = getattr(bot, "cca", None)
    # CCXT fetch2 awaits its limiter before entering fetch. Install once; task
    # context keeps unrelated account reads and sibling writes independent.
    fetch = getattr(client, "fetch", None)
    if callable(fetch) and not getattr(client, "_position_fill_transport_guard", False):

        @wraps(fetch)
        async def guarded_fetch(*args, **kwargs):
            context = _write_context.get()
            if context is None:
                return await fetch(*args, **kwargs)
            url = kwargs.get("url", args[0] if len(args) > 0 else None)
            method = kwargs.get("method", args[1] if len(args) > 1 else "GET")
            headers = kwargs.get("headers", args[2] if len(args) > 2 else None)
            body = kwargs.get("body", args[3] if len(args) > 3 else None)
            is_write = _is_transport_write(
                context.bot,
                url=url,
                method=method,
                headers=headers,
                body=body,
                action=context.action,
            )
            check_transport_admission(
                is_write=is_write,
                request_summary=lambda: _format_transport_request(url, method),
            )
            return await fetch(*args, **kwargs)

        client.fetch = guarded_fetch
        client._position_fill_transport_guard = True
    context = WriteContext(
        bot,
        order,
        bool(getattr(client, "_position_fill_transport_guard", False)),
        action,
        recheck,
    )
    token = _write_context.set(context)
    try:
        yield context
    finally:
        _write_context.reset(token)


class Settling(Exception):
    """A position changed while an asynchronous history refresh was preparing."""


@dataclass
class Pending:
    first: float
    changed: float
    revision: int
    expired_reported: bool = False
    order_only: bool = False
    awaiting_position: bool = False


class PositionFillSync:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.positions = None
        self.pending = {}
        self.revision = 0
        self.partial_leaves = None
        self.deferred_leaves = {}

    def _changed(self, key, now, *, order_only):
        self.revision += 1
        old = self.pending.get(key)
        self.pending[key] = Pending(
            old.first if old else now,
            now,
            self.revision,
            old.expired_reported if old else False,
            order_only=order_only and (old is None or old.order_only),
            awaiting_position=order_only,
        )

    def defer_partial(self, identity, leaves):
        # A stale prefix or unavailable history must not repeatedly restart
        # settling for an unchanged order, even after a successful tail read.
        if self.deferred_leaves.get(identity) == leaves:
            return
        self.deferred_leaves[identity] = leaves
        self._changed(identity[:2], self.clock(), order_only=True)

    def observe_partials(self, current):
        # Seed startup without delaying a coherent restart. The planner also
        # calls defer_partial on an uncorroborated first observation.
        if self.partial_leaves is not None:
            for identity, leaves in current.items():
                if self.partial_leaves.get(identity) != leaves:
                    self.defer_partial(identity, leaves)
        self.partial_leaves = current
        for identity in self.deferred_leaves.keys() - current.keys():
            del self.deferred_leaves[identity]

    def observe(self, positions):
        now = self.clock()
        positions = dict(positions)
        for pending in self.pending.values():
            pending.awaiting_position = False
        if self.positions is not None:
            for key in self.positions.keys() | positions.keys():
                if self.positions.get(key, (0.0, 0.0)) == positions.get(
                    key, (0.0, 0.0)
                ):
                    continue
                self._changed(key, now, order_only=False)
        self.positions = positions

    def expired(self, key):
        pending = self.pending.get(key)
        if pending is None or self.clock() - pending.first < MAX_WAIT_SECONDS:
            return False
        if not pending.expired_reported:
            logging.warning(
                "[state] position/fill synchronization expired | symbol=%s pside=%s "
                "wait_seconds=%s action=use_current_inputs_with_best_effort_history",
                *key,
                MAX_WAIT_SECONDS
            )
            pending.expired_reported = True
        return True

    def blocked(self, key):
        return key in self.pending and not self.expired(key)

    def fetch_ready(self):
        # A shared account endpoint may also fetch unrelated scopes. Only receipts
        # whose capture starts after a scope's settling time can release it.
        return not self.pending or any(
            p.order_only or self.expired(key) or self.clock() - p.changed >= SETTLE_SECONDS
            for key, p in self.pending.items()
        )

    def begin_fetch(self):
        now = self.clock()
        return {
            key: p.revision
            for key, p in self.pending.items()
            if self.expired(key) or (not p.awaiting_position and now - p.changed >= SETTLE_SECONDS)
        }

    def finish_fetch(self, receipt):
        for key, revision in receipt.items():
            if key in self.pending and self.pending[key].revision == revision:
                del self.pending[key]


def state(bot):
    value = getattr(bot, "_position_fill_sync", None)
    if value is None:
        value = bot._position_fill_sync = PositionFillSync()
    return value


def observe(bot, positions):
    state(bot).observe(positions)


def observe_open_orders(bot, orders):
    """Notice open-order progress even when concurrent positions and fills lag."""
    from live.partial_fills import physical_partial_leaves

    exchange = getattr(bot, "exchange", None)
    if not exchange:
        return
    gate = state(bot)
    current = {}
    for order in orders:
        if not isinstance(order, dict):
            continue
        symbol, pside, ref = order.get("symbol"), order.get("position_side"), order.get("id")
        if not isinstance(symbol, str) or pside not in ("long", "short") or ref is None:
            continue
        leaves = physical_partial_leaves(order, exchange)
        identity = symbol, pside, str(ref)
        if leaves is not None:
            current[identity] = leaves
            if gate.partial_leaves is None and order.get("amount") is None:
                # A sparse first snapshot may never reach strategy proof.
                gate.defer_partial(identity, leaves)
        elif gate.partial_leaves and identity in gate.partial_leaves:
            # The order still exists. Do not treat missing progress fields
            # as a disappearance followed by a new execution on every refresh.
            current[identity] = gate.partial_leaves[identity]
    gate.observe_partials(current)


def fetch_ready(bot):
    return state(bot).fetch_ready()


def permits(bot, order, action=None):
    # A current HSL protection plan does not need fill history to stop or
    # reduce exposure. Recognition is by identity within the active dispatch.
    batch = getattr(getattr(bot, "_hsl_live", None), "_protective_batch", None)
    if batch is not None and batch.contains(order, action):
        return True
    gate = getattr(bot, "_position_fill_sync", None)
    if gate is None:
        return True
    key = (order.get("symbol"), order.get("position_side", order.get("pside")))
    # Aggregate HSL decisions consume every contributing position on that scope.
    # An order leading its position affects only that symbol and position side
    # until an actual position change establishes the aggregate dependency.
    keys = {key}
    config = bot.config
    policy = config["bot"]["portfolio"]["risk"]["hsl"]
    mode = policy["scope"]
    if not isinstance(mode, str) or mode not in {"coin", "position_side", "portfolio"}:
        raise ValueError("invalid HSL scope in bot.portfolio.risk.hsl.scope")
    if mode == "portfolio" and policy["enabled"]:
        keys.update(k for k, p in gate.pending.items() if not p.order_only)
    elif mode == "position_side" and config["bot"][key[1]]["risk"]["hsl"]["enabled"]:
        keys.update(k for k, p in gate.pending.items() if not p.order_only and k[1] == key[1])
    return not any(gate.blocked(k) for k in keys)
