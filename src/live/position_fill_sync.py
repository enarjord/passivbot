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


_write_context = ContextVar("position_fill_write", default=None)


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


def _is_transport_write(
    bot, *, url=None, method="GET", headers=None, body=None
) -> bool:
    classifier = getattr(bot, "_is_transport_write_request", None)
    if callable(classifier):
        try:
            result = classifier(url=url, method=method, headers=headers, body=body)
        except Exception as exc:
            logging.warning(
                "[order] transport write classifier failed; treating request as write | "
                "error_type=%s request=%s",
                type(exc).__name__,
                _format_transport_request(url, method),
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
    if settling or (
        is_write and context.recheck is not None and not context.recheck(context.order)
    ):
        if context.submitted:
            # A prior attempt may already exist at the exchange. Preserve its
            # ambiguous submission provenance instead of reporting "never sent".
            from ccxt.base.errors import NetworkError

            reason = "position/fill settling" if settling else "current write admission"
            summary = request_summary() if callable(request_summary) else request_summary
            logging.warning(
                "[order] transport write retry deferred after submission | "
                "reason=%s action=%s symbol=%s pside=%s request=%s",
                reason,
                context.action,
                context.order.get("symbol"),
                context.order.get("position_side") or context.order.get("pside"),
                summary or "unknown",
            )
            raise NetworkError(f"{reason} deferred a submitted request retry")
        raise WriteDeferred()
    if is_write and context.submitted and prepare_write is not None:
        from ccxt.base.errors import NetworkError

        raise NetworkError("durably tracked request cannot be retried in place")
    if is_write and not context.submitted:
        if prepare_write is not None:
            undo = prepare_write(context)
            # A durable write can spend time on disk after the initial check.
            if (
                undo is not None
                and context.recheck is not None
                and not context.recheck(context.order)
            ):
                undo()
                raise WriteDeferred()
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


class PositionFillSync:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.positions = None
        self.pending = {}
        self.revision = 0

    def observe(self, positions):
        now = self.clock()
        positions = dict(positions)
        if self.positions is not None:
            for key in self.positions.keys() | positions.keys():
                if self.positions.get(key, (0.0, 0.0)) == positions.get(
                    key, (0.0, 0.0)
                ):
                    continue
                self.revision += 1
                old = self.pending.get(key)
                self.pending[key] = Pending(
                    old.first if old else now,
                    now,
                    self.revision,
                    old.expired_reported if old else False,
                )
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
            self.expired(key) or self.clock() - p.changed >= SETTLE_SECONDS
            for key, p in self.pending.items()
        )

    def begin_fetch(self):
        now = self.clock()
        return {
            key: p.revision
            for key, p in self.pending.items()
            if self.expired(key) or now - p.changed >= SETTLE_SECONDS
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
    keys = {key}
    config = bot.config
    policy = config["bot"]["portfolio"]["risk"]["hsl"]
    mode = policy["scope"]
    if not isinstance(mode, str) or mode not in {"coin", "position_side", "portfolio"}:
        raise ValueError("invalid HSL scope in bot.portfolio.risk.hsl.scope")
    if mode == "portfolio" and policy["enabled"]:
        keys.update(gate.pending)
    elif mode == "position_side" and config["bot"][key[1]]["risk"]["hsl"]["enabled"]:
        keys.update(k for k in gate.pending if k[1] == key[1])
    return not any(gate.blocked(k) for k in keys)
