"""
CCXTBot: Universal exchange connector using CCXT unified API.

This is a base class for quickly onboarding new exchanges. Subclass this
and override only the methods that need exchange-specific behavior.

See docs/plans/2026-01-02-ccxtbot-design.md for design rationale.

Hook Taxonomy
=============
CCXTBot uses a consistent naming convention for extension points:

    can_*        - Capability checks (return bool)
                   Example: can_watch_orders() -> True if WebSocket supported

    _do_*        - Async actions that call the exchange API
                   Example: _do_fetch_balance() -> dict from CCXT

    _get_*       - Value extraction from API responses
                   Example: _get_balance(fetched) -> float

    _normalize_* - Data transformation to passivbot format
                   Example: _normalize_positions(fetched) -> list[dict]

    _build_*     - Config/parameter construction
                   Example: _build_order_params(order) -> dict for CCXT

To customize behavior for a new exchange:
1. Subclass CCXTBot
2. Override only the hooks that need exchange-specific logic
3. Template methods (fetch_balance, fetch_positions, etc.) orchestrate the hooks
"""

import asyncio
import math
import time
from copy import deepcopy

from passivbot import (
    Passivbot,
    custom_id_has_explicit_passivbot_marker,
    custom_id_to_snake,
    logging,
)
import ccxt.pro as ccxt_pro
import ccxt.async_support as ccxt_async
from procedures import assert_correct_ccxt_version
from config.access import get_optional_live_value, require_live_value
from live.state_refresh import AuthoritativeSurfaceUnavailable

assert_correct_ccxt_version(ccxt=ccxt_async)


def format_exchange_config_response(res: object) -> str:
    """Return a bounded, value-safe summary of an exchange config response."""
    if not isinstance(res, dict):
        return f"result_type={type(res).__name__[:40]}"

    code = res.get("code")
    if code is None:
        code = res.get("retCode")
    status = res.get("status")

    if code in (0, "0", "200000", 200000) or status == "ok":
        return "ok"

    msg = res.get("msg")
    if msg is None:
        msg = res.get("retMsg")
    if msg is None:
        msg = res.get("message")
    if isinstance(msg, str) and "no need" in msg.lower():
        return "ok (unchanged)"

    leverage = res.get("leverage")
    if leverage is None:
        leverage = res.get("lever")
    if isinstance(leverage, (int, float, str)) and not isinstance(leverage, bool):
        try:
            leverage_value = float(leverage)
        except (TypeError, ValueError, OverflowError):
            leverage_value = None
        if leverage_value is not None and math.isfinite(leverage_value):
            return f"leverage={leverage_value:g}x"

    if (
        isinstance(code, int)
        and not isinstance(code, bool)
        and -999_999_999_999 <= code <= 999_999_999_999
    ):
        return f"code={code}"
    if (
        isinstance(code, str)
        and len(code) <= 12
        and code.removeprefix("-").isdigit()
    ):
        return f"code={code}"
    if code is not None:
        return "code_present"
    if msg is not None:
        return "message_present"
    return "response=dict"


class CCXTBot(Passivbot):
    """Generic exchange bot using CCXT unified API.

    See module docstring for hook taxonomy and extension patterns.
    """

    supports_close_lookup_by_client_id = False

    def __init__(self, config: dict):
        super().__init__(config)
        self.quote = self.user_info.get("quote", "USDT")
        self._live_margin_modes = {}
        self._blocked_margin_symbols_warned = set()
        self._blocked_margin_symbols_evented = set()

    # ═══════════════════ ORDER WATCHING HOOKS ═══════════════════

    def can_watch_orders(self) -> bool:
        """Hook: Can this exchange watch orders in real-time?

        Default: Check CCXT's has['watchOrders']
        Override: Return True if implementing native WebSocket
        """
        if self.ccp is None:
            return False
        return bool(self.ccp.has.get("watchOrders"))

    async def _do_watch_orders(self) -> list:
        """Hook: Fetch the next batch of order updates.

        Default: Use CCXT's watchOrders()
        Override: Implement native WebSocket
        """
        return await self.ccp.watch_orders()

    def _normalize_order_update(self, order: dict) -> dict:
        """Hook: Transform raw order to passivbot format.

        Default: Handle CCXT unified format
        Override: Handle exchange-specific format
        """
        order["position_side"] = self._get_position_side_for_order(order)
        order["qty"] = order["amount"]
        if self._ws_order_update_has_fill_progress(order):
            order["_pb_order_update_requires_authoritative_refresh"] = True
        return order

    @staticmethod
    def _ws_order_update_has_fill_progress(order: dict) -> bool:
        """Return whether an order update proves that some quantity filled."""

        def _number(key: str) -> float | None:
            for source in (order, order.get("info", {})):
                if not isinstance(source, dict) or source.get(key) in (None, ""):
                    continue
                try:
                    value = float(source[key])
                except (TypeError, ValueError, OverflowError):
                    return None
                return value if math.isfinite(value) and value >= 0.0 else None
            return None

        filled = _number("filled")
        if filled is not None and filled > 0.0:
            return True
        amount = _number("amount")
        remaining = _number("remaining")
        if amount is None or remaining is None:
            return False
        tolerance = max(1e-12, amount * 1e-12)
        return remaining < amount - tolerance

    def _sparse_ws_order_has_emitted_identity(self, order: dict) -> bool:
        """Return whether a sparse WS row identifies an order emitted by this process.

        Every supplied exchange/client identity alias must agree with the same
        emitted record. A Passivbot type marker or an order-shape fingerprint
        is not ownership evidence because another bot process on the same
        account may emit the same type and shape.
        """
        if not isinstance(order, dict):
            return False
        try:
            now_ts = int(self.get_exchange_time())
            self._prune_emitted_order_custom_ids(now_ts)
            exchange_ids = self._sparse_ws_order_identity_aliases(
                order,
                ("id", "order_id", "orderId", "orderID", "ordId"),
            )
            custom_ids = {
                self._canonical_passivbot_custom_id(value)
                for value in self._sparse_ws_order_identity_aliases(
                    order,
                    (
                        "custom_id",
                        "customId",
                        "client_order_id",
                        "clientOrderId",
                        "client_oid",
                        "clientOid",
                        "order_link_id",
                        "orderLinkId",
                        "clOrdId",
                        "cloid",
                        "text",
                    ),
                )
            }
            custom_ids.discard("")
            if not exchange_ids and not custom_ids:
                return False
            for record in self._emitted_order_records():
                record_exchange_id = str(record.get("exchange_id") or "")
                record_custom_id = str(record.get("canonical_custom_id") or "")
                exchange_ids_match = not exchange_ids or bool(
                    record_exchange_id
                    and exchange_ids == {record_exchange_id}
                )
                custom_ids_match = not custom_ids or bool(
                    record_custom_id
                    and custom_ids == {record_custom_id}
                )
                if exchange_ids_match and custom_ids_match:
                    return True
        except (AttributeError, TypeError, ValueError, OverflowError):
            return False
        return False

    @staticmethod
    def _sparse_ws_order_identity_aliases(
        order: dict, candidates: tuple[str, ...]
    ) -> set[str]:
        """Collect every nonempty identity alias from unified and raw payloads."""
        values: set[str] = set()
        for source in (order, order.get("info", {})):
            if not isinstance(source, dict):
                continue
            for key in candidates:
                value = source.get(key)
                if value not in (None, ""):
                    values.add(str(value))
        return values

    def _get_position_side_for_order(self, order: dict) -> str:
        """Hook: Derive position_side from order data.

        Default: Use CCXT unified fields, fall back to custom_id derivation.
        Override: Exchange-specific logic when neither source is available.
        """
        return self._durable_order_position_side(order)

    def _durable_order_position_side(self, order: dict) -> str:
        """Return exchange/client metadata pside without action-side inference."""
        info = order.get("info", {}) or {}

        # 0. Already-normalized durable metadata
        normalized = str(order.get("position_side") or "").lower()
        if normalized in {"long", "short"}:
            return normalized

        # 1. Exchange provides positionSide directly
        for key in ("positionSide", "posSide"):
            pos_side = str(info.get(key) or "").lower()
            if pos_side in {"long", "short"}:
                return pos_side

        # 2. Derive from CCXT unified clientOrderId
        custom_id = (
            order.get("clientOrderId")
            or order.get("custom_id")
            or info.get("clientOrderId")
            or info.get("clientOid")
            or info.get("clOrdId")
            or ""
        )
        if custom_id and custom_id_has_explicit_passivbot_marker(custom_id):
            order_type = custom_id_to_snake(custom_id)
            if order_type.endswith("_long"):
                return "long"
            if order_type.endswith("_short"):
                return "short"

        return "both"

    @staticmethod
    def _strict_order_reduce_only_response(order: dict) -> bool | None:
        """Read only an explicit exchange/CCXT close-only boolean."""
        info = order.get("info")
        # Prefer the raw exchange payload. Some CCXT parsers materialize a
        # top-level ``reduceOnly=False`` when the native response omitted the
        # field; that default is not authoritative evidence.
        sources = (info,) if isinstance(info, dict) and info else (order,)
        for source in sources:
            for key in ("reduce_only", "reduceOnly", "is_reduce_only"):
                if key not in source:
                    continue
                value = source[key]
                if isinstance(value, bool):
                    return value
                if isinstance(value, str):
                    normalized = value.strip().lower()
                    if normalized in {"true", "1", "yes", "y"}:
                        return True
                    if normalized in {"false", "0", "no", "n"}:
                        return False
                    return None
                if isinstance(value, (int, float)) and value in {0, 1}:
                    return bool(value)
                return None
        return None

    def _canonical_open_order_reduce_only(self, order: dict) -> bool | None:
        """Return only an exchange-native close-only response for CCXT adapters."""
        return self._strict_order_reduce_only_response(order)

    def _derive_one_way_position_side(self, order: dict) -> str:
        """Map authoritative side plus close-only intent into PB's mandatory pside."""
        side = str(
            order.get("side") or (order.get("info") or {}).get("side") or ""
        ).lower()
        reduce_only = self._strict_order_reduce_only_response(order)
        if side not in {"buy", "sell"} or not isinstance(reduce_only, bool):
            raise ValueError(
                "one-way order lacks authoritative buy/sell plus reduceOnly semantics"
            )
        if reduce_only:
            return "short" if side == "buy" else "long"
        return "long" if side == "buy" else "short"

    def _normalize_one_way_position_side(self, order: dict) -> str:
        """Prefer durable PB metadata and verify it against venue action semantics."""
        metadata_side = self._durable_order_position_side(order)
        action_side = self._derive_one_way_position_side(order)
        if metadata_side in {"long", "short"} and metadata_side != action_side:
            raise ValueError(
                "one-way order position-side metadata contradicts side/reduceOnly semantics"
            )
        return metadata_side if metadata_side in {"long", "short"} else action_side

    # ═══════════════════ PNL FETCHING HOOKS ═══════════════════

    def _get_pnl_from_trade(self, trade: dict) -> float | None:
        """Extract explicit realized PnL, preserving unknown PnL as unavailable."""
        info = trade.get("info") or {}
        for field in ("realized_pnl", "realizedPnl", "pnl", "profit"):
            value = info.get(field)
            if value is not None:
                pnl = float(value)
                if isinstance(value, bool) or not math.isfinite(pnl):
                    raise ValueError("trade has invalid realized PnL")
                return pnl
        return None

    def _get_position_side_from_trade(self, trade: dict) -> str:
        """Require explicit position side. Realized PnL does not encode fill intent."""
        info = trade.get("info") or {}
        side = str(trade.get("position_side") or info.get("positionSide") or "").lower()
        if side not in {"long", "short"}:
            raise ValueError("trade lacks an explicit LONG/SHORT position side")
        return side

    def _build_ccxt_config(self) -> dict:
        """Build CCXT config by passing through all user_info fields.

        CCXT ignores unknown fields, so we pass everything except
        passivbot-specific fields. Users can use any CCXT-supported
        credential field directly in api-keys.json (apiKey, secret,
        password, walletAddress, privateKey, etc.).
        """
        # Fields used by passivbot, not CCXT
        passivbot_fields = {"exchange", "options", "quote"}

        config = {k: v for k, v in self.user_info.items() if k not in passivbot_fields}
        config["enableRateLimit"] = True
        config.setdefault("timeout", 30000)  # 30 s — CCXT default ~10 s is too tight on cold boot

        # Remap legacy credential field names to CCXT-native names for backwards compatibility
        legacy_mappings = {
            "key": "apiKey",
            "api_key": "apiKey",
            "wallet": "walletAddress",
            "private_key": "privateKey",
            "passphrase": "password",
            "wallet_address": "walletAddress",
        }
        deprecated_fields = []  # Collect for aggregated logging
        for old_name, new_name in legacy_mappings.items():
            if old_name in config and new_name not in config:
                deprecated_fields.append(f"{old_name}->{new_name}")
                config[new_name] = config.pop(old_name)

        # Log all deprecated fields in a single message (once per exchange)
        if deprecated_fields:
            cache_key = f"_deprecated_keys_warned_{self.exchange}"
            if not getattr(self, cache_key, False):
                setattr(self, cache_key, True)
                logging.info(
                    "[config] %s: deprecated api-keys.json fields remapped: %s (use CCXT-native names)",
                    self.exchange,
                    ", ".join(deprecated_fields),
                )

        return config

    def create_ccxt_sessions(self):
        """Initialize REST and WebSocket CCXT clients.

        The REST client (cca) is always created. The WebSocket client (ccp)
        is created only when ws_enabled=True; otherwise ccp is set to None
        and the bot falls back to REST polling for order updates.
        """
        ccxt_config = self._build_ccxt_config()
        user_options = self.user_info.get("options", {})

        # REST client — prefer futures-specific id (e.g. binanceusdm) over generic name
        ccxt_id = getattr(self, "exchange_ccxt_id", self.exchange)
        exchange_class = getattr(ccxt_async, ccxt_id)
        self.cca = exchange_class(ccxt_config)
        self.cca.options.update(self._build_ccxt_options())
        self._apply_exchange_market_options(self.cca, ccxt_id)
        self.cca.options.update(user_options)
        self.cca.options["defaultType"] = "swap"
        self._apply_endpoint_override(self.cca)

        # WebSocket client - optional, enables faster order updates
        if self.ws_enabled:
            ws_class = getattr(ccxt_pro, ccxt_id)
            self.ccp = ws_class(ccxt_config)
            self.ccp.options.update(self._build_ccxt_options())
            self._apply_exchange_market_options(self.ccp, ccxt_id)
            self.ccp.options.update(user_options)
            self.ccp.options["defaultType"] = "swap"
            self._apply_endpoint_override(self.ccp)
        else:
            self.ccp = None
            logging.info(f"{self.exchange}: WebSocket disabled, using REST polling")

    def _apply_exchange_market_options(self, client, ccxt_id: str) -> None:
        """Apply Passivbot's default market universe for CCXT market loading."""
        if ccxt_id == "okx":
            client.options["fetchMarkets"] = {"types": ["swap"]}

    async def validate_websocket_support(self):
        """Check WebSocket capabilities (informational, non-fatal).

        Logs whether watchOrders is available. Does not raise.
        Subclasses can override to set ws_orders_supported=True if
        implementing native WebSocket.
        """
        if self.ccp is None:
            logging.info(f"{self.exchange}: WebSocket client not initialized")
            return

        if self.ccp.has.get("watchOrders"):
            logging.info(f"{self.exchange}: watchOrders support confirmed")
        else:
            logging.info(f"{self.exchange}: watchOrders not supported in CCXT, using REST polling")

    async def fetch_balance(self) -> float:
        """Template method: Fetch account balance for quote currency.

        Uses hooks:
        - _do_fetch_balance(): Call exchange API
        - _get_balance(): Extract balance value

        Returns:
            float: Total balance in quote currency.

        Raises:
            Exception: On API errors or missing required balance fields
                (caller handles via restart_bot_on_too_many_errors).
        """
        fetched = await self._do_fetch_balance()
        return self._get_balance(fetched)

    async def capture_balance_snapshot(self) -> tuple[dict, float]:
        """Fetch balance once and derive normalized value from the same payload."""
        fetched = await self._do_fetch_balance()
        return fetched, self._get_balance(deepcopy(fetched))

    async def _do_fetch_balance(self) -> dict:
        """Hook: Call exchange API for balance.

        Default: Use CCXT's fetch_balance()
        Override: Custom API call or different endpoint
        """
        logging.debug(f"{self.exchange}: fetching balance via CCXT fetch_balance()")
        t0 = time.time()
        result = await self.cca.fetch_balance()
        elapsed_ms = (time.time() - t0) * 1000
        logging.debug(f"{self.exchange}: fetch_balance completed in {elapsed_ms:.1f}ms")
        return result

    def _get_balance(self, fetched: dict) -> float:
        """Hook: Extract balance value from response.

        Default: CCXT unified format total[quote]
        Override: Exchange-specific field paths (e.g., info.totalCrossWalletBalance)
        """
        total = fetched.get("total")
        if not isinstance(total, dict):
            raise KeyError(
                f"{self.exchange}: fetch_balance response missing 'total' mapping for quote {self.quote}"
            )
        if self.quote not in total:
            raise KeyError(
                f"{self.exchange}: fetch_balance response missing total[{self.quote!r}]"
            )
        return float(total[self.quote])

    async def fetch_positions(self) -> list:
        """Template method: Fetch all open positions.

        Uses hooks:
        - _do_fetch_positions(): Call exchange API
        - _normalize_positions(): Transform to passivbot format
        - _get_position_side(): Derive position_side per position

        Returns:
            list: List of position dicts with normalized fields.

        Raises:
            Exception: On API errors (caller handles via restart_bot_on_too_many_errors).
        """
        fetched = await self._do_fetch_positions()
        return self._normalize_positions(fetched)

    async def capture_positions_snapshot(self) -> tuple[list, list]:
        """Fetch positions once and derive normalized positions from the same payload."""
        fetched = await self._do_fetch_positions()
        return fetched, self._normalize_positions(deepcopy(fetched))

    async def _do_fetch_positions(self) -> list:
        """Hook: Call exchange API for positions.

        Default: Use CCXT's fetch_positions()
        Override: Custom API call
        """
        logging.debug(f"{self.exchange}: fetching positions via CCXT fetch_positions()")
        t0 = time.time()
        result = await self.cca.fetch_positions()
        if not isinstance(result, list):
            raise AuthoritativeSurfaceUnavailable("positions", "invalid_payload")
        elapsed_ms = (time.time() - t0) * 1000
        logging.debug(
            f"{self.exchange}: fetch_positions completed in {elapsed_ms:.1f}ms, {len(result)} raw positions"
        )
        return result

    def _normalize_positions(self, fetched: list) -> list:
        """Hook: Transform raw positions to passivbot format.

        Default: Use CCXT unified fields (contracts, entryPrice, side)
        Override: Exchange-specific field mappings
        """
        if not isinstance(fetched, list):
            raise AuthoritativeSurfaceUnavailable("positions", "invalid_payload")
        positions = []
        for row in fetched:
            position = self._normalize_position(row)
            if position is not None:
                positions.append(position)
        for position in positions:
            if "margin_mode" in position:
                self._record_live_margin_mode(position["symbol"], position["margin_mode"])
        return positions

    def _normalize_position(self, row: dict) -> dict | None:
        """Validate a single CCXT position without changing the margin-mode cache."""
        if not isinstance(row, dict):
            raise AuthoritativeSurfaceUnavailable("positions", "invalid_row")
        contracts = self._authoritative_position_number(row.get("contracts"), "contracts")
        if contracts == 0.0:
            return None
        entry_price = self._authoritative_position_number(row.get("entryPrice"), "entry_price")
        if entry_price <= 0.0:
            raise AuthoritativeSurfaceUnavailable("positions", "invalid_entry_price")
        symbol = row.get("symbol")
        if not isinstance(symbol, str) or not symbol:
            raise AuthoritativeSurfaceUnavailable("positions", "invalid_symbol")
        side = self._get_position_side(row)
        if side not in {"long", "short"}:
            raise AuthoritativeSurfaceUnavailable("positions", "invalid_position_side")
        normalized = {
            "symbol": symbol,
            "position_side": side,
            "size": contracts,
            "price": entry_price,
        }
        self._preserve_position_timing(row, normalized)
        margin_mode = self._extract_live_margin_mode(row)
        if margin_mode is not None:
            normalized["margin_mode"] = margin_mode
        return normalized

    @staticmethod
    def _authoritative_position_number(value, field: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise AuthoritativeSurfaceUnavailable("positions", f"invalid_{field}") from None
        if isinstance(value, bool) or not math.isfinite(number):
            raise AuthoritativeSurfaceUnavailable("positions", f"invalid_{field}")
        return number

    @staticmethod
    def _preserve_position_timing(source: dict, normalized: dict) -> None:
        """Preserve exchange position timing needed for trailing restart safety.

        CCXT's unified ``timestamp`` is not consistently a last-update time.  In
        particular, WEEX maps it to ``createdTime`` and exposes the authoritative
        ``updatedTime`` separately as ``lastUpdateTimestamp``.  Keep both the
        unified timing fields and the raw ``info`` payload so Passivbot can
        distinguish a latest-update timestamp from an open-time fallback.
        """
        for key in (
            "timestamp",
            "timestamp_ms",
            "lastUpdateTimestamp",
            "updateTime",
            "updatedTime",
            "uTime",
            "open_time",
            "openTime",
            "createdTime",
            "createTime",
            "cTime",
        ):
            if source.get(key) not in (None, ""):
                normalized[key] = source[key]
        if isinstance(source.get("info"), dict):
            normalized["info"] = deepcopy(source["info"])

    def _get_position_side(self, elm: dict) -> str:
        """Hook: Derive position_side from position data.

        Default: CCXT unified 'side' field
        Override: Exchange-specific logic (e.g., info.positionSide)
        """
        side = elm.get("side")
        return side.lower() if isinstance(side, str) else ""

    def _realized_close_exact_lookup_routes(self, symbol, exchange_order_id, client_order_id):
        """Yield connector-supported exact order lookups before history lookups."""
        if getattr(self.cca, "has", {}).get("fetchOrder") is not True:
            return
        if exchange_order_id:
            yield self.cca.fetch_order, (exchange_order_id, symbol), False
        elif self.supports_close_lookup_by_client_id:
            yield self.cca.fetch_order, (None, symbol, {"clientOrderId": client_order_id}), False

    def realized_close_lookup_routes(self, symbol, exchange_order_id, client_order_id, *, since_ms, limit):
        """Yield (async method, arguments, returns_many) without making requests."""
        yield from self._realized_close_exact_lookup_routes(
            symbol, exchange_order_id, client_order_id
        )
        for capability, method in (
            ("fetchOrders", "fetch_orders"),
            ("fetchCanceledOrders", "fetch_canceled_orders"),
            ("fetchClosedOrders", "fetch_closed_orders"),
        ):
            if getattr(self.cca, "has", {}).get(capability) is True:
                yield getattr(self.cca, method), (symbol, since_ms, limit), True

    async def _do_fetch_open_orders(self, symbol: str = None) -> list:
        """Hook: Call exchange API for open orders."""
        exchange = getattr(self, "exchange", "unknown")
        sym_str = symbol if symbol else "all symbols"
        logging.debug(f"{exchange}: fetching open orders for {sym_str}")
        t0 = time.time()
        fetched = await self.cca.fetch_open_orders(symbol=symbol)
        elapsed_ms = (time.time() - t0) * 1000
        logging.debug(
            f"{exchange}: fetch_open_orders completed in {elapsed_ms:.1f}ms, {len(fetched)} orders"
        )
        return fetched

    def _normalize_open_orders(self, fetched: list) -> list:
        """Hook: Transform raw open orders to passivbot format."""
        for elm in fetched:
            elm["position_side"] = self._get_position_side_for_order(elm)
            elm["qty"] = elm["amount"]
            self._record_live_margin_mode_from_payload(elm)
        return sorted(fetched, key=lambda x: x["timestamp"])

    async def fetch_open_orders(self, symbol: str = None) -> list:
        """Fetch open orders, optionally filtered by symbol.

        Args:
            symbol: Optional symbol to filter orders.

        Returns:
            list: Orders sorted by timestamp with normalized fields.

        Raises:
            Exception: On API errors (caller handles via restart_bot_on_too_many_errors).
        """
        fetched = await self._do_fetch_open_orders(symbol=symbol)
        return self._normalize_open_orders(fetched)

    async def capture_open_orders_snapshot(self, symbol: str = None) -> tuple[list, list]:
        """Fetch open orders once and derive normalized orders from the same payload."""
        fetched = await self._do_fetch_open_orders(symbol=symbol)
        return fetched, self._normalize_open_orders(deepcopy(fetched))

    async def watch_orders(self):
        """Template method: Watch for order updates.

        Uses hooks for customization:
        - can_watch_orders(): Check if watching is available
        - _do_watch_orders(): Get raw order updates
        - _normalize_order_update(): Transform to passivbot format

        If watching is not available, exits gracefully (polling handles updates).
        """
        if not self.can_watch_orders():
            logging.info(f"[ws] {self.exchange}: watch_orders not available, using REST polling")
            return

        logging.info(f"[ws] {self.exchange}: starting order watch")
        consecutive_failures = 0
        while True:
            try:
                if self.stop_websocket:
                    break
                raw_orders = await self._do_watch_orders()
                consecutive_failures = 0
                normalized = []
                untrusted = []
                for order in raw_orders:
                    try:
                        normalized.append(self._normalize_order_update(order))
                    except (KeyError, TypeError, ValueError) as exc:
                        untrusted.append((order, exc))
                if untrusted:
                    symbols = {
                        str(order.get("symbol") or "")
                        for order, _exc in untrusted
                        if isinstance(order, dict) and order.get("symbol")
                    }
                    now_monotonic = time.monotonic()
                    last_warning = float(
                        getattr(
                            self,
                            "_untrusted_order_ws_last_warning_monotonic",
                            float("-inf"),
                        )
                    )
                    if now_monotonic - last_warning >= 60.0:
                        logging.warning(
                            "[ws] %s order updates lacked authoritative order semantics; "
                            "discarding %d rows and requesting account-state refresh | symbols=%s",
                            self.exchange,
                            len(untrusted),
                            self._log_symbols(sorted(symbols), limit=8),
                        )
                        self._untrusted_order_ws_last_warning_monotonic = now_monotonic
                    self._mark_account_critical_state_dirty(
                        reason="order_ws_semantics_unavailable",
                        symbols=symbols,
                        source=f"{self.exchange}_order_ws",
                        level=logging.DEBUG,
                    )
                if normalized:
                    self.handle_order_update(normalized)
            except asyncio.CancelledError:
                break
            except Exception as e:
                consecutive_failures += 1
                self._health_ws_reconnects += 1
                clock_synced = await self._maybe_recover_exchange_time_sync(
                    e, source="watch_orders"
                )
                retry_delay_s = min(60.0, 2 ** max(0, consecutive_failures - 1))
                self._log_ws_reconnect(
                    reconnect_no=self._health_ws_reconnects,
                    retry_delay_s=retry_delay_s,
                    reason="time_sync" if clock_synced else "connection_lost",
                    exc=e,
                )
                await Passivbot._sleep_unless_shutdown(
                    self, retry_delay_s, stage="watch_orders_reconnect"
                )
                logging.debug("[ws] %s: reconnecting...", self.exchange)

    async def update_exchange_config(self):
        """Set exchange to hedge mode if supported.

        Uses capability check to determine if exchange supports position mode setting.
        Skips gracefully if not supported.

        Raises:
            Exception: On API errors (caller handles via restart_bot_on_too_many_errors).
        """
        if not self.cca.has.get("setPositionMode"):
            logging.debug("[config] %s does not support setPositionMode, skipping", self.exchange)
            return

        logging.debug(
            "[config] %s: setting position mode to hedge via CCXT set_position_mode(True)",
            self.exchange,
        )
        t0 = time.time()
        res = await self.cca.set_position_mode(True)
        elapsed_ms = (time.time() - t0) * 1000
        logging.debug("[config] %s: set_position_mode completed in %.1fms", self.exchange, elapsed_ms)
        logging.debug(
            "[config] set hedge mode response: %s", format_exchange_config_response(res)
        )

    def _should_set_margin_mode(self, symbol: str) -> bool:
        """Hook: Should we call set_margin_mode for this symbol?

        Default: Check CCXT's has['setMarginMode']
        Override: Return False if exchange doesn't support/need it
        """
        return self.cca.has.get("setMarginMode", False)

    def _get_margin_mode_preference(self) -> str:
        """Return normalized live.account.margin_mode_preference.

        Isolated-margin entry support is intentionally disabled for now. Existing live
        isolated positions/orders are still preserved and manageable after restart.
        """
        config = getattr(self, "config", {}) or {}
        raw = get_optional_live_value(config, "margin_mode_preference", "cross")
        pref = str(raw).strip().lower() if raw is not None else "cross"
        aliases = {
            "auto": "cross",
            "auto_cross": "cross",
            "auto_cross_preferred": "cross",
            "cross": "cross",
            "auto_isolated": "isolated_disabled",
            "auto_isolated_preferred": "isolated_disabled",
            "isolated": "isolated_disabled",
        }
        if pref in aliases:
            normalized = aliases[pref]
        else:
            normalized = "cross"
        if normalized == "isolated_disabled":
            if not getattr(self, "_margin_mode_preference_warned", False):
                logging.warning(
                    "live.account.margin_mode_preference=%r requested isolated margin, but isolated entry support is currently disabled; using cross-only behavior",
                    raw,
                )
                self._margin_mode_preference_warned = True
            return "cross"
        if normalized == "cross":
            return "cross"
        if not getattr(self, "_margin_mode_preference_warned", False):
            logging.warning(
                "Invalid live.account.margin_mode_preference=%r; using cross-only behavior",
                raw,
            )
            self._margin_mode_preference_warned = True
        return "cross"

    def _normalize_margin_mode(self, value) -> str | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return "isolated" if value else "cross"
        text = str(value).strip().lower()
        if not text:
            return None
        if text in {"0", "cross", "crossed", "cross_margin", "cross margin"}:
            return "cross"
        if text in {"1", "isolated", "isolate", "isolated_margin", "isolated margin"}:
            return "isolated"
        if "isol" in text:
            return "isolated"
        if "cross" in text:
            return "cross"
        return None

    def _extract_live_margin_mode(self, payload: dict | None) -> str | None:
        if not isinstance(payload, dict):
            return None
        candidates = [
            payload.get("margin_mode"),
            payload.get("marginMode"),
            payload.get("marginType"),
            payload.get("tradeMode"),
            payload.get("tdMode"),
            payload.get("mgnMode"),
        ]
        info = payload.get("info")
        if isinstance(info, dict):
            candidates.extend(
                [
                    info.get("margin_mode"),
                    info.get("marginMode"),
                    info.get("marginType"),
                    info.get("tradeMode"),
                    info.get("tdMode"),
                    info.get("mgnMode"),
                ]
            )
            position = info.get("position")
            if isinstance(position, dict):
                leverage = position.get("leverage")
                if isinstance(leverage, dict):
                    candidates.append(leverage.get("type"))
        for candidate in candidates:
            normalized = self._normalize_margin_mode(candidate)
            if normalized is not None:
                return normalized
        if payload.get("isolated") is not None:
            return self._normalize_margin_mode(bool(payload.get("isolated")))
        if isinstance(info, dict) and info.get("isolated") is not None:
            return self._normalize_margin_mode(bool(info.get("isolated")))
        return None

    def _record_live_margin_mode(self, symbol: str | None, margin_mode: str | None) -> None:
        if not symbol or not margin_mode:
            return
        normalized = self._normalize_margin_mode(margin_mode)
        if normalized in {"cross", "isolated"}:
            self._live_margin_modes[str(symbol)] = normalized

    def _record_live_margin_mode_from_payload(
        self, payload: dict | None, symbol: str | None = None
    ) -> None:
        if not isinstance(payload, dict):
            return
        target_symbol = symbol or payload.get("symbol")
        self._record_live_margin_mode(target_symbol, self._extract_live_margin_mode(payload))

    def _has_live_symbol_state(self, symbol: str) -> bool:
        pos = getattr(self, "positions", {}).get(symbol, {})
        if abs(float(pos.get("long", {}).get("size", 0.0) or 0.0)) > 0.0:
            return True
        if abs(float(pos.get("short", {}).get("size", 0.0) or 0.0)) > 0.0:
            return True
        if symbol in getattr(self, "open_orders", {}) and self.open_orders.get(symbol):
            return True
        return False

    def _get_margin_capability(self, symbol: str) -> str:
        """Return one of: both, cross_only, isolated_only."""
        if self._requires_isolated_margin(symbol):
            return "isolated_only"

        market = getattr(self, "markets_dict", {}).get(symbol, {})
        margin_modes = market.get("marginModes", {})
        if isinstance(margin_modes, dict):
            cross = margin_modes.get("cross")
            isolated = margin_modes.get("isolated")
            if cross is True and isolated is True:
                return "both"
            if cross is True and isolated is False:
                return "cross_only"
            if cross is False and isolated is True:
                return "isolated_only"
        return "both"

    def _resolve_margin_policy_for_symbol(self, symbol: str) -> dict:
        """Resolve actual mode to apply plus whether new entries must be blocked."""
        live_margin_mode = getattr(self, "_live_margin_modes", {}).get(symbol)
        if self._has_live_symbol_state(symbol) and live_margin_mode in {"cross", "isolated"}:
            capability = self._get_margin_capability(symbol)
            return {
                "mode": live_margin_mode,
                "blocked": False,
                "capability": capability,
                "live_margin_mode": live_margin_mode,
            }
        capability = self._get_margin_capability(symbol)
        preference = self._get_margin_mode_preference()
        if capability == "isolated_only":
            return {
                "mode": "isolated",
                "blocked": preference == "cross",
                "capability": capability,
            }
        return {"mode": "cross", "blocked": False, "capability": capability}

    def _requires_isolated_margin(self, symbol: str) -> bool:
        """Check if a symbol requires isolated margin mode.

        Override in subclasses to detect exchange-specific isolated-only markets.
        Examples: HIP-3 stock perps on Hyperliquid, certain leveraged tokens.

        Args:
            symbol: CCXT-style symbol

        Returns:
            True if this symbol requires isolated margin mode
        """
        # Default: check market info for common isolated-only flags
        market = getattr(self, "markets_dict", {}).get(symbol, {})
        info = market.get("info", {})

        # Check common flags across exchanges
        if info.get("onlyIsolated", False):
            return True
        if info.get("marginMode") == "isolated":
            return True
        if info.get("isolatedOnly", False):
            return True

        return False

    def _get_margin_mode_for_symbol(self, symbol: str) -> str:
        """Get the appropriate margin mode for a symbol.

        Args:
            symbol: CCXT-style symbol

        Returns:
            "isolated" or "cross"
        """
        return self._resolve_margin_policy_for_symbol(symbol)["mode"]

    def _calc_min_isolated_leverage(self) -> int:
        """Calculate minimum leverage required for isolated margin positions.

        For isolated margin, margin_required = exposure / leverage.
        To ensure margin requirements never exceed balance:
            margin_required <= balance
            (TWEL * balance) / leverage <= balance
            leverage >= TWEL

        Returns:
            Minimum leverage (ceiling of max TWEL across both sides)
        """
        long_twel = float(self.bot_value("long", "total_wallet_exposure_limit_ratio") or 0.0)
        short_twel = float(self.bot_value("short", "total_wallet_exposure_limit_ratio") or 0.0)
        max_twel = max(long_twel, short_twel)

        if max_twel <= 0:
            return 1

        # Ceiling ensures we always have enough margin
        return max(1, math.ceil(max_twel))

    def _calc_leverage_for_symbol(self, symbol: str) -> int:
        """Calculate the appropriate leverage for a symbol.

        For isolated margin symbols, ensures leverage is high enough to meet
        margin requirements given the configured TWEL.

        Args:
            symbol: CCXT-style symbol

        Returns:
            Leverage to use (capped by max_leverage for the symbol)
        """
        configured = int(
            self.config_get(["live", "account", "leverage"], symbol=symbol)
        )
        raw_max_lev = (getattr(self, "max_leverage", {}) or {}).get(symbol)
        if raw_max_lev is None:
            warned = getattr(self, "_missing_max_leverage_warned", set())
            if symbol not in warned:
                logging.warning(
                    "%s: max leverage unavailable from exchange metadata; using configured leverage %sx",
                    symbol,
                    configured,
                )
                warned.add(symbol)
                self._missing_max_leverage_warned = warned
            max_lev = configured
        else:
            try:
                max_lev_float = float(raw_max_lev)
            except (TypeError, ValueError, OverflowError) as e:
                raise ValueError(
                    f"{symbol}: invalid max leverage from exchange metadata: {raw_max_lev!r}"
                ) from e
            if not math.isfinite(max_lev_float) or max_lev_float <= 0.0:
                raise ValueError(
                    f"{symbol}: invalid max leverage from exchange metadata: {raw_max_lev!r}"
                )
            max_lev = int(max_lev_float)
            if max_lev <= 0:
                raise ValueError(
                    f"{symbol}: invalid max leverage from exchange metadata: {raw_max_lev!r}"
                )

        if self._get_margin_mode_for_symbol(symbol) == "isolated":
            min_lev = self._calc_min_isolated_leverage()
            leverage = max(configured, min_lev)

            if min_lev > max_lev:
                logging.warning(
                    f"{symbol}: TWEL requires {min_lev}x leverage for isolated margin, "
                    f"but max is {max_lev}x. Risk of insufficient margin errors."
                )

            leverage = min(leverage, max_lev)
            if leverage != configured:
                logging.info(
                    f"{symbol}: isolated margin requires min {min_lev}x leverage "
                    f"(configured: {configured}x, using: {leverage}x)"
                )
            return leverage

        return min(configured, max_lev)

    def _filter_approved_symbols(self, pside: str, symbols: set[str]) -> set[str]:
        symbols = super()._filter_approved_symbols(pside, symbols)
        kept = set()
        newly_unevented_blocked_symbols = set()
        for symbol in symbols:
            policy = self._resolve_margin_policy_for_symbol(symbol)
            if not policy["blocked"]:
                kept.add(symbol)
                continue
            warn_key = (pside, symbol, policy["capability"])
            event_key = (pside, symbol, policy["capability"])
            if (
                policy["capability"] == "isolated_only"
                and event_key not in self._blocked_margin_symbols_evented
            ):
                newly_unevented_blocked_symbols.add(symbol)
            if warn_key in self._blocked_margin_symbols_warned:
                continue
            self._blocked_margin_symbols_warned.add(warn_key)
            blocked_reason = (
                "isolated-only" if policy["capability"] == "isolated_only" else "cross-only"
            )
            logging.warning(
                "[margin] disabling %s %s for new entries: isolated margin support is currently disabled and this symbol is %s on %s. Existing positions/orders remain manageable.",
                pside,
                symbol,
                blocked_reason,
                getattr(self, "exchange", "this exchange"),
            )
        if newly_unevented_blocked_symbols:
            try:
                emitted = self._emit_isolated_only_market_blocked_event(
                    pside=pside,
                    blocked_symbols=newly_unevented_blocked_symbols,
                )
            except Exception as exc:
                logging.debug(
                    "[event] failed to emit isolated-only market compatibility event: %s",
                    type(exc).__name__,
                )
                emitted = False
            if emitted:
                self._blocked_margin_symbols_evented.update(
                    (pside, symbol, "isolated_only")
                    for symbol in newly_unevented_blocked_symbols
                )
        return kept

    async def update_exchange_config_by_symbols(self, symbols: list):
        """Set leverage and margin mode for each symbol.

        For isolated margin symbols, leverage is automatically adjusted to ensure
        margin requirements can be met given the configured TWEL.

        Args:
            symbols: List of symbols to configure.

        Raises:
            Exception: On API errors (caller handles via restart_bot_on_too_many_errors).
        """
        can_set_leverage = self.cca.has.get("setLeverage", False)

        for symbol in symbols:
            if can_set_leverage:
                leverage = self._calc_leverage_for_symbol(symbol)
                logging.debug(f"{self.exchange}: setting leverage for {symbol} to {leverage}x")
                t0 = time.time()
                await self.cca.set_leverage(leverage, symbol=symbol)
                elapsed_ms = (time.time() - t0) * 1000
                logging.debug(f"{self.exchange}: set_leverage completed in {elapsed_ms:.1f}ms")
                logging.info(f"{symbol}: set leverage to {leverage}x")

            if self._should_set_margin_mode(symbol):
                margin_mode = self._get_margin_mode_for_symbol(symbol)
                logging.debug(f"{self.exchange}: setting margin mode for {symbol} to {margin_mode}")
                t0 = time.time()
                await self.cca.set_margin_mode(margin_mode, symbol=symbol)
                elapsed_ms = (time.time() - t0) * 1000
                logging.debug(f"{self.exchange}: set_margin_mode completed in {elapsed_ms:.1f}ms")
                logging.info(f"{symbol}: set {margin_mode} margin mode")

    def set_market_specific_settings(self):
        """Extract market-specific settings from CCXT market info.

        Populates symbol_ids, min_costs, min_qtys, qty_steps, price_steps, and c_mults
        from CCXT's unified market structure.
        """
        super().set_market_specific_settings()
        for symbol in sorted(self.symbols_requiring_market_sizing()):
            market = self.markets_dict[symbol]
            self.symbol_ids[symbol] = market["id"]
            self.min_costs[symbol] = market["limits"]["cost"]["min"] or 0.1
            qty_step = market["precision"]["amount"]
            raw_min_qty = market["limits"]["amount"]["min"]
            if raw_min_qty is None:
                raw_min_qty = qty_step
            if raw_min_qty is None:
                raise ValueError(
                    f"{symbol}: missing min qty and qty step in exchange market metadata"
                )
            raw_min_qty = float(raw_min_qty)
            if not math.isfinite(raw_min_qty):
                raise ValueError(
                    f"{symbol}: invalid min qty in exchange market metadata: {raw_min_qty!r}"
                )
            if raw_min_qty <= 0.0 and qty_step is not None and qty_step > 0.0:
                raw_min_qty = qty_step
            if raw_min_qty <= 0.0:
                raise ValueError(
                    f"{symbol}: invalid min qty in exchange market metadata: {raw_min_qty!r}"
                )
            self.min_qtys[symbol] = raw_min_qty
            self.qty_steps[symbol] = qty_step
            self.price_steps[symbol] = market["precision"]["price"]
            self.c_mults[symbol] = market.get("contractSize", 1)

    async def fetch_tickers(self) -> dict:
        """Template method: Fetch current ticker data for all markets.

        Uses hooks:
        - _do_fetch_tickers(): Call exchange API
        - _normalize_tickers(): Transform to {symbol: {bid, ask, last}}

        Returns:
            dict: Ticker data keyed by symbol with bid/ask/last prices.

        Raises:
            Exception: On API errors (caller handles via restart_bot_on_too_many_errors).
        """
        fetched = await self._do_fetch_tickers()
        return self._normalize_tickers(fetched)

    async def _do_fetch_tickers(self) -> dict:
        """Hook: Call exchange API for tickers.

        Default: Use CCXT's fetch_tickers()
        Override: Custom API call or different endpoint
        """
        logging.debug(f"{self.exchange}: fetching tickers via CCXT fetch_tickers()")
        t0 = time.time()
        result = await self.cca.fetch_tickers()
        elapsed_ms = (time.time() - t0) * 1000
        logging.debug(
            f"{self.exchange}: fetch_tickers completed in {elapsed_ms:.1f}ms, {len(result)} tickers"
        )
        return result

    async def fetch_tickers_for_symbols(self, symbols: list[str]) -> dict:
        """Fetch current ticker data for a specific symbol set when supported cheaply."""
        fetched = await self._do_fetch_tickers_for_symbols(symbols)
        return self._normalize_tickers(fetched)

    async def _do_fetch_tickers_for_symbols(self, symbols: list[str]) -> dict:
        """Hook: call CCXT's fetch_tickers(symbols) for exchanges where bulk misses markets."""
        logging.debug(
            f"{self.exchange}: fetching tickers via CCXT fetch_tickers(symbols), n={len(symbols)}"
        )
        t0 = time.time()
        result = await self.cca.fetch_tickers(symbols)
        elapsed_ms = (time.time() - t0) * 1000
        logging.debug(
            f"{self.exchange}: fetch_tickers(symbols) completed in {elapsed_ms:.1f}ms, {len(result)} tickers"
        )
        return result

    def _supports_distinct_symbol_ticker_fallback(self) -> bool:
        """Return True when the adapter has a genuinely single-symbol ticker route."""
        cca = getattr(self, "cca", None)
        if cca is None or not callable(getattr(cca, "fetch_ticker", None)):
            return False
        has = getattr(cca, "has", None)
        return isinstance(has, dict) and has.get("fetchTicker") is True

    _EXCHANGE_NATIVE_TICKER_ID_KEYS: dict[str, tuple[str, ...]] = {
        "binance": ("symbol",),
        "bybit": ("symbol",),
        "bitget": ("symbol",),
        "okx": ("instId",),
        "gateio": ("contract", "currency_pair", "name"),
        "gate": ("contract", "currency_pair", "name"),
        "kucoin": ("symbol",),
        "kucoinfutures": ("symbol",),
    }

    def _fallback_ticker_matches_symbol(self, symbol: str, data: dict) -> bool:
        expected = {str(symbol)}
        sym_ids = getattr(self, "symbol_ids", None)
        if isinstance(sym_ids, dict) and sym_ids.get(symbol):
            expected.add(str(sym_ids[symbol]))
        mkt = self.markets_dict.get(symbol)
        if isinstance(mkt, dict):
            for field in ("id", "symbol"):
                val = mkt.get(field)
                if val:
                    expected.add(str(val))
        raw_symbol = data.get("symbol")
        if raw_symbol is not None and str(raw_symbol) not in expected:
            return False
        if "info" in data:
            info = data.get("info")
            exchange_key = str(getattr(self, "exchange", "") or "").lower()
            authoritative_keys = self._EXCHANGE_NATIVE_TICKER_ID_KEYS.get(exchange_key)
            if not isinstance(info, dict):
                return authoritative_keys is None
            if authoritative_keys is not None:
                matched_native = False
                for key in authoritative_keys:
                    if key in info:
                        val = info.get(key)
                        if val is None or str(val) not in expected:
                            return False
                        matched_native = True
                if not matched_native:
                    return False
            else:
                for key in ("symbol", "instId", "contract", "currency_pair", "market", "symbolName"):
                    if key in info:
                        val = info.get(key)
                        if val is None or str(val) not in expected:
                            return False
        return True

    def _normalize_fallback_tickers(
        self, fetched: dict[str, dict], received_ms_by_symbol: dict[str, int]
    ) -> dict:
        """Normalize unified CCXT ``fetch_ticker(symbol)`` responses with per-symbol receipt timestamps."""
        tickers = {}
        for symbol, data in fetched.items():
            if symbol not in self.markets_dict or not isinstance(data, dict):
                continue
            if not self._fallback_ticker_matches_symbol(symbol, data):
                continue
            bid = float(data.get("bid") or 0)
            ask = float(data.get("ask") or 0)
            last = float(data.get("last") or data.get("close") or data.get("bid") or 0)
            entry = {
                "bid": bid,
                "ask": ask,
                "last": last,
            }
            if data.get("timestamp") is not None:
                try:
                    entry["timestamp"] = int(data["timestamp"])
                except (TypeError, ValueError, OverflowError):
                    pass
            received_ms = received_ms_by_symbol.get(symbol)
            if received_ms is not None:
                entry["snapshot_received_ms"] = int(received_ms)
            tickers[symbol] = entry
        return tickers

    async def fetch_fallback_tickers_for_symbols(
        self,
        symbols: list[str],
        *,
        max_age_ms: int | None = None,
        on_retired_task=None,
    ) -> dict:
        """Fetch tickers using genuinely symbol-scoped ``fetch_ticker(symbol)`` calls.

        Used only as a bounded fallback when bulk ``fetch_tickers()`` fails or during
        targeted partition probes, so exchanges whose CCXT ``fetch_tickers(symbols)``
        still calls the bulk market-wide route (such as Bybit linear) actually hit a
        distinct single-symbol endpoint.
        """
        from ccxt.base.errors import InvalidNonce, NetworkError, NotSupported
        from live.market_snapshot import is_owner_directed_backoff
        from utils import utc_ms

        if not self._supports_distinct_symbol_ticker_fallback():
            raise NotSupported(f"{self.exchange}: single-symbol fetch_ticker fallback unsupported")
        ordered = list(dict.fromkeys(str(s) for s in (symbols or []) if s))
        if not ordered:
            return {}
        if len(ordered) > 25:
            raise NotSupported(
                f"{self.exchange}: refusing single-symbol fallback fan-out for {len(ordered)} symbols"
            )
        sem = asyncio.Semaphore(4)
        fetched: dict[str, dict] = {}
        received_ms_by_symbol: dict[str, int] = {}
        first_transient: Exception | None = None
        abort_exc: BaseException | None = None
        timed_out = False
        tasks: list[asyncio.Task] = []

        already_cancelled: set[asyncio.Task] = set()

        def _cancel_once(task: asyncio.Task) -> None:
            if not task.done() and task not in already_cancelled:
                already_cancelled.add(task)
                task.cancel()

        def _abort_all(exc: BaseException) -> None:
            nonlocal abort_exc
            if abort_exc is None:
                abort_exc = exc
            current = asyncio.current_task()
            for task in tasks:
                if task is not current:
                    _cancel_once(task)

        def _retire_fallback_task(task: asyncio.Task) -> None:
            if callable(on_retired_task):
                on_retired_task(task)
                return
            if task.done():
                if not task.cancelled():
                    try:
                        task.exception()
                    except Exception:
                        pass
                return
            retiring = getattr(self, "_retiring_fallback_tasks", None)
            if retiring is None:
                retiring = set()
                self._retiring_fallback_tasks = retiring
            retiring.add(task)

            def _on_done(done_task: asyncio.Task) -> None:
                retiring.discard(done_task)
                if not done_task.cancelled():
                    try:
                        done_task.exception()
                    except Exception:
                        pass

            task.add_done_callback(_on_done)

        batch_timeout_s = (
            (
                max(0.01, float(max_age_ms) / 3000.0)
                if max_age_ms is not None and float(max_age_ms) > 0.0
                else 5.0
            )
            if len(ordered) > 1
            else (
                max(0.05, float(max_age_ms) / 1000.0)
                if max_age_ms is not None and float(max_age_ms) > 0.0
                else 5.0
            )
        )
        batch_deadline_mono = time.monotonic() + batch_timeout_s

        def _batch_expired() -> bool:
            return timed_out or time.monotonic() >= batch_deadline_mono

        async def _fetch_one(symbol: str) -> None:
            nonlocal first_transient
            if abort_exc is not None or _batch_expired():
                return
            async with sem:
                if abort_exc is not None or _batch_expired():
                    return
                try:
                    raw = await self.cca.fetch_ticker(symbol)
                except asyncio.CancelledError:
                    if abort_exc is not None or timed_out:
                        return
                    raise
                except Exception as exc:
                    if is_owner_directed_backoff(exc):
                        _abort_all(exc)
                        raise
                    if isinstance(exc, (NetworkError, OSError)):
                        if first_transient is None:
                            first_transient = exc
                        return
                    _abort_all(exc)
                    raise
                if abort_exc is not None or timed_out:
                    return
                received_ms = int(utc_ms())
                if isinstance(raw, dict) and self._fallback_ticker_matches_symbol(symbol, raw):
                    fetched[symbol] = raw
                    received_ms_by_symbol[symbol] = received_ms

        for sym in ordered:
            tasks.append(asyncio.create_task(_fetch_one(sym)))
        try:
            done, pending = await asyncio.wait(tasks, timeout=batch_timeout_s)
            completed_fetched = dict(fetched)
            completed_received = dict(received_ms_by_symbol)
            if pending:
                timed_out = True
                for task in pending:
                    _cancel_once(task)
                done_after, still_pending = await asyncio.wait(pending, timeout=0.05)
                done = set(done) | set(done_after)
                for task in still_pending:
                    _retire_fallback_task(task)
        except asyncio.CancelledError:
            timed_out = True
            for task in tasks:
                _cancel_once(task)
            for task in tasks:
                _retire_fallback_task(task)
            raise
        failures: list[BaseException] = []
        seen_ids: set[int] = set()
        if abort_exc is not None:
            failures.append(abort_exc)
            seen_ids.add(id(abort_exc))
        for task in done:
            if not task.cancelled():
                exc = task.exception()
                if exc is not None and id(exc) not in seen_ids:
                    failures.append(exc)
                    seen_ids.add(id(exc))
        if failures:
            if len(failures) == 1:
                raise failures[0]
            backoffs = [e for e in failures if is_owner_directed_backoff(e)]
            structural = [e for e in failures if not is_owner_directed_backoff(e)]
            if backoffs and not structural:
                raise max(
                    backoffs,
                    key=lambda e: (
                        float(getattr(e, "retry_after_seconds", 0.0) or 0.0),
                        isinstance(e, InvalidNonce),
                    ),
                )
            raise ExceptionGroup(f"{self.exchange}: concurrent fallback ticker failures", failures)
        if not completed_fetched and first_transient is not None:
            raise first_transient
        if not completed_fetched and timed_out:
            raise TimeoutError(f"{self.exchange}: single-symbol fallback batch timed out")
        return self._normalize_fallback_tickers(completed_fetched, completed_received)

    def _normalize_tickers(self, fetched: dict) -> dict:
        """Hook: Transform to {symbol: {bid, ask, last}} format.

        Default: Use CCXT unified fields, filter to markets_dict
        Override: Exchange-specific field mappings
        """
        tickers = {}
        for symbol, data in fetched.items():
            if symbol in self.markets_dict:
                tickers[symbol] = {
                    "bid": float(data.get("bid") or 0),
                    "ask": float(data.get("ask") or 0),
                    "last": float(data.get("last") or data.get("bid") or 0),
                }
        return tickers

    async def fetch_ohlcv(self, symbol: str, timeframe: str = "1m") -> list:
        """Fetch OHLCV candlestick data.

        Args:
            symbol: Trading pair symbol.
            timeframe: Candle timeframe (default "1m").

        Returns:
            list: OHLCV data.

        Raises:
            Exception: On API errors (caller handles via restart_bot_on_too_many_errors).
        """
        logging.debug(f"{self.exchange}: fetching OHLCV for {symbol} ({timeframe})")
        t0 = time.time()
        result = await self.cca.fetch_ohlcv(symbol, timeframe=timeframe, limit=1000)
        elapsed_ms = (time.time() - t0) * 1000
        logging.debug(
            f"{self.exchange}: fetch_ohlcv completed in {elapsed_ms:.1f}ms, {len(result)} candles"
        )
        return result

    async def fetch_ohlcvs_1m(self, symbol: str, since: float = None, limit: int = None) -> list:
        """Fetch 1-minute OHLCV data with pagination support.

        Args:
            symbol: Trading pair symbol.
            since: Start timestamp in milliseconds.
            limit: Maximum number of candles per request.

        Returns:
            list: Sorted OHLCV candles by timestamp.

        Raises:
            Exception: On API errors (caller handles via restart_bot_on_too_many_errors).
        """
        n_limit = limit or 1000
        logging.debug(
            f"{self.exchange}: fetching 1m OHLCV for {symbol}, since={since}, limit={n_limit}"
        )
        t0 = time.time()

        if since is None:
            result = await self.cca.fetch_ohlcv(symbol, timeframe="1m", limit=n_limit)
            elapsed_ms = (time.time() - t0) * 1000
            logging.debug(
                f"{self.exchange}: fetch_ohlcvs_1m completed in {elapsed_ms:.1f}ms, {len(result)} candles"
            )
            return result

        since = int(since // 60000 * 60000)  # Round to minute
        all_candles = {}
        page_count = 0
        for _ in range(5):  # Max 5 paginated requests
            fetched = await self.cca.fetch_ohlcv(symbol, timeframe="1m", since=since, limit=n_limit)
            page_count += 1
            if not isinstance(fetched, list):
                raise AuthoritativeSurfaceUnavailable("ohlcv", "invalid_page")
            if fetched:
                newest = max(candle[0] for candle in fetched)
                if newest < since:
                    raise AuthoritativeSurfaceUnavailable("ohlcv", "pagination_did_not_advance")
                for candle in fetched:
                    if candle[0] >= since:
                        all_candles[candle[0]] = candle
                since = newest + 60_000
            if len(fetched) < n_limit:
                break
        else:
            raise AuthoritativeSurfaceUnavailable("ohlcv", "pagination_limit_exceeded")

        elapsed_ms = (time.time() - t0) * 1000
        logging.debug(
            f"{self.exchange}: fetch_ohlcvs_1m completed in {elapsed_ms:.1f}ms, {len(all_candles)} candles ({page_count} pages)"
        )
        return sorted(all_candles.values(), key=lambda x: x[0])

    async def fetch_pnls(self, start_time=None, end_time=None, limit=None) -> list:
        """Template method: Fetch trade history for PnL tracking.

        Uses hooks:
        - _do_fetch_pnls(): Call exchange API
        - _normalize_pnls(): Add pnl, position_side, qty to each trade
        - _get_pnl_from_trade(): Extract PnL value
        - _get_position_side_from_trade(): Derive position_side

        Args:
            start_time: Start timestamp in milliseconds.
            end_time: End timestamp in milliseconds.
            limit: Maximum number of trades to fetch.

        Returns:
            list: Trades sorted by timestamp with pnl, position_side, qty fields.

        Raises:
            Exception: On API errors (caller handles via restart_bot_on_too_many_errors).
        """
        trades = await self._do_fetch_pnls(start_time, end_time, limit)
        return self._normalize_pnls(trades)

    async def _do_fetch_pnls(self, start_time, end_time, limit) -> list:
        """Hook: Call exchange API for trades.

        Default: Use CCXT's fetch_my_trades()
        Override: Custom API call or different endpoint
        """
        logging.debug(
            f"{self.exchange}: fetching PnLs via CCXT fetch_my_trades(), "
            f"since={start_time}, end_time={end_time}, limit={limit}"
        )
        t0 = time.time()
        params = {}
        if end_time:
            params["until"] = int(end_time)
        result = await self.cca.fetch_my_trades(
            symbol=None,
            since=int(start_time) if start_time else None,
            limit=limit,
            params=params,
        )
        elapsed_ms = (time.time() - t0) * 1000
        logging.debug(
            f"{self.exchange}: fetch_my_trades completed in {elapsed_ms:.1f}ms, {len(result)} trades"
        )
        return result

    def _normalize_pnls(self, trades: list) -> list:
        """Hook: Add pnl, position_side, qty to each trade.

        Default: Use _get_pnl_from_trade and _get_position_side_from_trade
        Override: Exchange-specific normalization
        """
        for trade in trades:
            trade["qty"] = trade["amount"]
            trade["pnl"] = self._get_pnl_from_trade(trade)
            trade["position_side"] = self._get_position_side_from_trade(trade)
        return sorted(trades, key=lambda x: x["timestamp"])

    def _build_order_params(self, order: dict) -> dict:
        """Hook: Build execution parameters for CCXT order creation.

        Default: Handle positionSide, clientOrderId, postOnly/timeInForce
        Override: Exchange-specific parameter requirements

        Args:
            order: Order dict with type, position_side, custom_id, etc.

        Returns:
            dict: Parameters for CCXT create_order.
        """
        params = {}

        if order.get("position_side"):
            params["positionSide"] = order["position_side"].upper()

        if order.get("custom_id"):
            params["clientOrderId"] = order["custom_id"]

        if order.get("type") == "limit":
            tif = require_live_value(self.config, "time_in_force")
            if tif == "post_only":
                params["postOnly"] = True
            else:
                params["timeInForce"] = "GTC"

        return params

    async def execute_orders(self, orders: list[dict]) -> list[dict]:
        """Execute order creations in parallel using asyncio.gather.

        Unlike the base class sequential approach, this fires all orders
        concurrently for better latency on exchanges with good rate limits.
        """
        if not orders:
            return []

        tasks = [self.execute_order(order) for order in orders]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Check for exceptions and trigger error handling if needed
        failures = [
            ("create", orders[i], result)
            for i, result in enumerate(results)
            if isinstance(result, Exception)
        ]
        await self._handle_order_write_failures(failures)

        return results

    async def execute_cancellations(self, orders: list[dict]) -> list[dict]:
        """Execute order cancellations in parallel using asyncio.gather."""
        if not orders:
            return []

        tasks = [self.execute_cancellation(order) for order in orders]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        failures = [
            ("cancel", orders[i], result)
            for i, result in enumerate(results)
            if isinstance(result, Exception)
        ]
        await self._handle_order_write_failures(failures)

        return results
