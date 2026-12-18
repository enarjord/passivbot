"""Scoped entry backoff for connectors with a definitive margin rejection."""

from time import monotonic

from exchanges.ccxt_bot import CCXTBot
from live.event_bus import ReasonCodes
from live.executor import DeferredOrderCreation


_ENTRY_MARGIN_RETRY_SECONDS = 60.0


class EntryMarginBackoffBot(CCXTBot):
    def __init__(self, config: dict):
        super().__init__(config)
        self._entry_margin_retry_after: dict[tuple[str, str], float] = {}

    def _entry_margin_retry_scope(self, order: dict) -> tuple[str, str] | None:
        direction = (order.get("side"), order.get("position_side"))
        if order.get("reduce_only") is False and direction in {("buy", "long"), ("sell", "short")}:
            return order["symbol"], direction[1]
        return None

    def _entry_margin_rejection_code(self, error: Exception) -> str | None:
        """Only the connector knows which errors prove an entry was rejected."""
        raise NotImplementedError

    def _create_order_deferral(self, order: dict) -> DeferredOrderCreation | None:
        scope = self._entry_margin_retry_scope(order)
        if scope is None:
            return None
        retry_after = self._entry_margin_retry_after.get(scope)
        if retry_after is None:
            return None
        remaining = retry_after - monotonic()
        if remaining <= 0:
            del self._entry_margin_retry_after[scope]
            return None
        return DeferredOrderCreation(
            ReasonCodes.EXCHANGE_MARGIN_RETRY, retry_remaining_seconds=remaining
        )

    def _normalize_scoped_create_rejection(
        self, order: dict, error: Exception
    ) -> dict | None:
        """Handle a definitive entry rejection before bot-wide accounting."""
        scope = self._entry_margin_retry_scope(order)
        if scope is None:
            return None
        code = self._entry_margin_rejection_code(error)
        if code is None:
            return None
        self._entry_margin_retry_after[scope] = monotonic() + _ENTRY_MARGIN_RETRY_SECONDS
        return {
            "status": "rejected",
            "info": {"code": code, "msg": "Insufficient margin"},
            "_retry_delay_seconds": _ENTRY_MARGIN_RETRY_SECONDS,
        }
