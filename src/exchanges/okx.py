from exchanges.ccxt_bot import CCXTBot, format_exchange_config_response
from live.balance_composition import normalize_okx_balance_composition
from live.diagnostic_safety import bounded_exception_type, bounded_exchange_error_context
from live.state_refresh import AuthoritativeSurfaceUnavailable
from passivbot import logging
from live import hsl_live
from live.order_cap import trim_to_order_cap

from decimal import Decimal, InvalidOperation
import math
from ccxt.base.errors import MarginModeAlreadySet
from urllib.parse import urlsplit, urlunsplit
from utils import symbol_to_coin, ts_to_date, utc_ms
from config.access import require_live_value



class OKXBot(CCXTBot):
    supports_close_lookup_by_client_id = True

    def __init__(self, config: dict):
        super().__init__(config)
        self.order_side_map = {
            "buy": {"long": "open_long", "short": "close_short"},
            "sell": {"long": "close_long", "short": "open_short"},
        }
        self.custom_id_max_length = 32
        # Track whether dual-side/hedge mode is available; default to True.
        self.okx_dual_side = True
        self.okx_pm_account = False

    def _apply_exchange_market_options(self, client, ccxt_id: str) -> None:
        super()._apply_exchange_market_options(client, ccxt_id)
        if ccxt_id != "okx":
            return
        # Pinned CCXT still uses the retired 8443 endpoints. Update official
        # production/demo URLs before user endpoint overrides are applied.
        for group in ("api", "test"):
            urls = client.urls.get(group)
            if not isinstance(urls, dict):
                continue
            url = urls.get("ws")
            if not isinstance(url, str):
                continue
            parsed = urlsplit(url)
            if (parsed.scheme == "wss" and parsed.port == 8443
                    and parsed.hostname in {
                        "ws.okx.com", "wspap.okx.com", "wseea.okx.com",
                        "wseeapap.okx.com", "wsus.okx.com", "wsuspap.okx.com",
                    }):
                urls["ws"] = urlunsplit(parsed._replace(netloc=parsed.hostname + ":443"))

    async def _detect_account_config(self):
        """
        Inspect account configuration to detect portfolio margin (PM) and position mode.
        Startup must know whether OKX is in dual-side or net mode before building orders.
        """
        self.okx_dual_side = False
        try:
            cfg = await self.cca.private_get_account_config()
            data = cfg.get("data")
            if (
                not isinstance(data, list)
                or len(data) != 1
                or not isinstance(data[0], dict)
            ):
                raise ValueError(
                    "OKX account configuration requires one explicit mode row"
                )
            data0 = data[0]
            pos_mode = str(
                data0.get("posMode", "")
            ).lower()  # "long_short_mode" or "net_mode"
            acct_lv = str(data0.get("acctLv", "")).lower()
            if pos_mode == "net_mode":
                self.okx_dual_side = False
                self.hedge_mode = False
                raise RuntimeError(
                    "OKX account is in net (one-way) mode; Passivbot requires "
                    "dual-side/hedge mode for live order side safety"
                )
            elif pos_mode == "long_short_mode":
                self.okx_dual_side = True
                self.hedge_mode = True
            else:
                raise ValueError(
                    "OKX account configuration missing explicit position mode"
                )
            self.okx_pm_account = acct_lv in {"4", "pm"}
            if self.okx_pm_account:
                logging.info(
                    "OKX account detected as Portfolio Margin (PM); mode/leverage changes may be restricted."
                )
        except Exception as e:
            if isinstance(
                e, RuntimeError
            ) and "Passivbot requires dual-side/hedge mode" in str(e):
                raise
            raise RuntimeError(
                "Unable to detect OKX account configuration before live order setup"
            ) from e

    # ═══════════════════ HOOK OVERRIDES ═══════════════════

    async def _do_fetch_open_orders(self, symbol: str = None) -> list:
        """Read every pending-order page before exposing an account snapshot."""
        orders = {}
        cursor = None
        for _ in range(1000):
            params = {"paginate": False}
            if cursor is not None:
                params["after"] = str(cursor)
            page = await self.cca.fetch_open_orders(
                symbol=symbol, limit=100, params=params
            )
            if not isinstance(page, list) or len(page) > 100:
                raise ValueError("OKX returned an invalid open-order page")
            page_ids = []
            for order in page:
                order_id = order.get("id") if isinstance(order, dict) else None
                if not isinstance(order_id, str) or not order_id.isdecimal():
                    raise ValueError("OKX open order missing a numeric pagination ID")
                page_ids.append(int(order_id))
                orders.setdefault(order_id, order)
            # CCXT sorts parsed orders by timestamp, so list position does not
            # identify the oldest order. OKX's `after` cursor uses order IDs.
            if page_ids:
                next_cursor = min(page_ids)
                if cursor is not None and next_cursor >= cursor:
                    raise RuntimeError("OKX open-order pagination did not advance")
                cursor = next_cursor
            if len(page) < 100:
                return list(orders.values())
        raise RuntimeError("OKX open-order pagination exhausted before completion")

    def _okx_hedge_orders(self) -> bool:
        return getattr(self, "hedge_mode", getattr(self, "okx_dual_side", True))

    def _get_position_side_for_order(self, order: dict) -> str:
        """OKX provides posSide in info."""
        info = order.get("info") or {}
        position_side = str(
            order.get("position_side") or info.get("posSide") or ""
        ).lower()
        if not self._okx_hedge_orders():
            return self._normalize_one_way_position_side(order)
        if position_side in {"long", "short"}:
            return position_side
        if position_side == "net":
            return self._normalize_one_way_position_side(order)
        raise ValueError("OKX order missing authoritative position-side semantics")

    def _canonical_open_order_reduce_only(self, order: dict) -> bool:
        """Normalize OKX long/short-mode action tuples to close-only effect."""
        info = order.get("info") or {}
        raw_position_side = str(info.get("posSide") or "").lower()
        if self._okx_hedge_orders() and raw_position_side in {"long", "short"}:
            side = str(order.get("side") or info.get("side") or "").lower()
            if side not in {"buy", "sell"}:
                raise ValueError("OKX hedge order missing explicit buy/sell side")
            return (raw_position_side == "long" and side == "sell") or (
                raw_position_side == "short" and side == "buy"
            )
        reduce_only = self._strict_order_reduce_only_response(order)
        if not isinstance(reduce_only, bool):
            raise ValueError("OKX one-way order missing authoritative reduceOnly")
        return reduce_only

    # ═══════════════════ OKX-SPECIFIC METHODS ═══════════════════

    @staticmethod
    def _balance_number(value, field: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise AuthoritativeSurfaceUnavailable("balance", f"invalid_okx_{field}") from None
        if isinstance(value, bool) or not math.isfinite(number):
            raise AuthoritativeSurfaceUnavailable("balance", f"invalid_okx_{field}")
        return number

    def _get_balance(self, fetched: dict) -> float:
        """Remove unrealized PnL from the full trading account's USD equity."""
        info = fetched.get("info") if isinstance(fetched, dict) else None
        data = info.get("data") if isinstance(info, dict) else None
        if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
            raise AuthoritativeSurfaceUnavailable("balance", "invalid_okx_account")
        account = data[0]
        total_equity_usd = self._balance_number(account.get("totalEq"), "total_equity")
        details = account.get("details")
        if not isinstance(details, list):
            raise AuthoritativeSurfaceUnavailable("balance", "invalid_okx_details")
        if not details:
            # OKX can omit currencies with zero cash balance and equity. A
            # zero account value alone does not prove there are no positions.
            notional_usd = self._balance_number(account.get("notionalUsd"), "notional")
            if total_equity_usd != 0.0 or notional_usd != 0.0:
                raise AuthoritativeSurfaceUnavailable("balance", "invalid_okx_details")
            for field in ("isoEq", "upl"):
                value = account.get(field)
                if value not in (None, "") and self._balance_number(value, "exposure") != 0.0:
                    raise AuthoritativeSurfaceUnavailable("balance", "invalid_okx_details")
            return 0.0

        currencies = set()
        upl_usd = []
        for detail in details:
            currency = detail.get("ccy") if isinstance(detail, dict) else None
            if not isinstance(currency, str) or not currency or currency.strip() != currency:
                raise AuthoritativeSurfaceUnavailable("balance", "invalid_okx_currency")
            currency_key = currency.upper()
            if currency_key in currencies:
                raise AuthoritativeSurfaceUnavailable("balance", "invalid_okx_currency")
            currencies.add(currency_key)

            # Per-currency UPL includes cross and isolated positions. The
            # account-level UPL is cross only and has a different unit.
            upl = self._balance_number(detail.get("upl"), "unrealized_pnl")
            if upl == 0.0:
                continue
            equity = self._balance_number(detail.get("eq"), "currency_equity")
            equity_usd = self._balance_number(detail.get("eqUsd"), "currency_equity_usd")
            if equity == 0.0:
                raise AuthoritativeSurfaceUnavailable("balance", "unproven_okx_usd_conversion")
            usd_per_currency = equity_usd / equity
            if not math.isfinite(usd_per_currency) or usd_per_currency <= 0.0:
                raise AuthoritativeSurfaceUnavailable("balance", "unproven_okx_usd_conversion")
            upl_usd.append(self._balance_number(upl * usd_per_currency, "unrealized_pnl_usd"))

        try:
            balance = total_equity_usd - math.fsum(upl_usd)
        except OverflowError:
            raise AuthoritativeSurfaceUnavailable("balance", "invalid_okx_wallet_balance") from None
        return self._balance_number(balance, "wallet_balance")

    def _normalize_balance_diagnostics(self, fetched: object) -> dict:
        """Expose only bounded documented OKX account-detail diagnostics."""
        return normalize_okx_balance_composition(fetched)

    async def fetch_pnls(
        self, start_time: int = None, end_time: int = None, limit=None
    ):
        if limit is None:
            limit = 100
        if start_time is None and end_time is None:
            return await self.fetch_pnl()
        all_fetched = {}
        while True:
            fetched = await self.fetch_pnl(start_time=start_time, end_time=end_time)
            if fetched == []:
                break
            for elm in fetched:
                all_fetched[elm["id"]] = elm
            if len(fetched) < limit:
                break
            logging.debug(f"fetching income {ts_to_date(fetched[-1]['timestamp'])}")
            end_time = fetched[0]["timestamp"]
        return sorted(all_fetched.values(), key=lambda x: x["timestamp"])

    async def gather_fill_events(self, start_time=None, end_time=None, limit=None):
        """Return canonical fill events for OKX."""
        events = []
        fills = await self.fetch_pnls(
            start_time=start_time, end_time=end_time, limit=limit
        )
        for fill in fills:
            events.append(
                {
                    "id": fill.get("id"),
                    "timestamp": fill.get("timestamp"),
                    "symbol": fill.get("symbol"),
                    "side": fill.get("side"),
                    "position_side": fill.get("position_side"),
                    "qty": fill.get("amount"),
                    "price": fill.get("price"),
                    "pnl": fill.get("pnl"),
                    "fee": fill.get("fee"),
                    "info": fill.get("info"),
                }
            )
        return events

    async def fetch_pnl(
        self,
        start_time: int = None,
        end_time: int = None,
    ):
        """Fetch trades from OKX. If there are more than 100 fills, fetches latest."""
        if end_time is None:
            end_time = utc_ms() + 1000 * 60 * 60 * 24
        if start_time is None:
            start_time = end_time - 1000 * 60 * 60 * 24 * 7
        fetched = await self.cca.fetch_my_trades(
            since=int(start_time), params={"until": int(end_time)}
        )
        for i in range(len(fetched)):
            fetched[i]["pnl"] = float(fetched[i]["info"]["fillPnl"])
            fetched[i]["position_side"] = fetched[i]["info"]["posSide"]
        return sorted(fetched, key=lambda x: x["timestamp"])

    @hsl_live.connector_write("cancel")
    async def execute_cancellation(self, order: dict) -> dict:
        """OKX: Cancel order with special handling for 51400 (already cancelled/filled)."""
        try:
            self._emit_execution_connector_call_started_event(
                order=order,
                action="cancel",
                connector_route="okx",
            )
            return await self.cca.cancel_order(order["id"], symbol=order["symbol"])
        except Exception as e:
            # 51400 = order already cancelled or filled - not an error
            if '"sCode":"51400"' in str(e):
                logging.info(
                    "[order] cancel skipped: %s - order already cancelled or filled | error_type=%s",
                    self._log_symbol(order.get("symbol")),
                    type(e).__name__,
                )
                return self._ambiguous_cancel_success_result(order)
            raise

    def _build_order_params(self, order: dict) -> dict:
        if not bool(getattr(self, "okx_dual_side", True)):
            raise RuntimeError(
                "OKX order construction requires dual-side/hedge mode; "
                "refusing to build net-mode order params"
            )
        margin_mode = self._get_margin_mode_for_symbol(order["symbol"])
        params = {}
        if order.get("type", "limit") == "limit":
            params["postOnly"] = require_live_value(self.config, "time_in_force") == "post_only"
        params["reduceOnly"] = order["reduce_only"]
        params["hedged"] = True
        params["tag"] = self.broker_code
        params["clOrdId"] = order["custom_id"]
        params["marginMode"] = margin_mode
        params["positionSide"] = order["position_side"]
        return params

    def _emit_exchange_config_outcome_event(
        self,
        *,
        symbol: str,
        status: str,
        outcome: str,
        level: str,
        response_code: str | None = None,
        error: BaseException | None = None,
    ) -> None:
        try:
            self._emit_exchange_config_refresh_event(
                context="update_exchange_config_by_symbols",
                operation="set_margin_mode",
                status=status,
                symbol=symbol,
                outcome=outcome,
                response_code=response_code,
                error=error,
                level=level,
            )
        except Exception as exc:
            logging.debug(
                "[event] failed to emit OKX exchange config-refresh outcome | error_type=%s",
                bounded_exception_type(exc),
            )

    @staticmethod
    def _parse_exact_leverage_decimal(value: object) -> Decimal | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, Decimal):
            parsed = value
        elif isinstance(value, int):
            parsed = Decimal(value)
        elif isinstance(value, float):
            if not math.isfinite(value):
                return None
            parsed = Decimal(value)
        elif isinstance(value, str):
            if not value or not value.isascii() or value.strip() != value or "_" in value:
                return None
            try:
                parsed = Decimal(value)
            except InvalidOperation:
                return None
        else:
            return None
        return parsed if parsed.is_finite() else None

    async def _configured_leverage_matches(self, symbol: str, margin_mode: str, leverage: int) -> bool:
        try:
            expected_leverage = self._parse_exact_leverage_decimal(leverage)
            if expected_leverage is None:
                return False
            hedge_orders = bool(self._okx_hedge_orders())
            if margin_mode == "cross":
                allowed_side_sets = (
                    ({""}, {"long", "short"}) if hedge_orders else ({"net"}, {""})
                )
            elif margin_mode == "isolated":
                allowed_side_sets = ({"long", "short"},) if hedge_orders else ({"net"},)
            else:
                return False

            fetched = await self.cca.fetch_leverage(symbol, params={"marginMode": margin_mode})
            market = self.cca.market(symbol)
            market_id = market.get("id") if isinstance(market, dict) else None
            if not isinstance(market_id, str) or not market_id:
                return False
            rows = fetched.get("info") if isinstance(fetched, dict) else None
            if not isinstance(rows, list) or not rows:
                return False

            pos_sides = []
            for row in rows:
                if not isinstance(row, dict):
                    return False
                if row.get("instId") != market_id or row.get("mgnMode") != margin_mode:
                    return False
                parsed_lever = self._parse_exact_leverage_decimal(row.get("lever"))
                if parsed_lever is None or parsed_lever != expected_leverage:
                    return False
                pos_side = row.get("posSide")
                if not isinstance(pos_side, str):
                    return False
                pos_sides.append(pos_side)

            unique_sides = set(pos_sides)
            return len(unique_sides) == len(pos_sides) and any(
                unique_sides == expected for expected in allowed_side_sets
            )
        except Exception as exc:
            logging.debug(
                "[config] OKX leverage readback failed | error_type=%s",
                bounded_exception_type(exc),
            )
            return False

    async def update_exchange_config_by_symbols(self, symbols: list[str]):
        for symbol in symbols:
            margin_mode = self._get_margin_mode_for_symbol(symbol)
            leverage = self._calc_leverage_for_symbol(symbol)
            log_symbol = symbol_to_coin(symbol, verbose=False) or symbol
            try:
                response = await self.cca.set_margin_mode(
                    margin_mode, symbol=symbol, params={"lever": leverage}
                )
            except Exception as e:
                response_code = bounded_exchange_error_context(e).get("error_code")
                # 59107 means pending cross orders prevented the write. A read
                # must prove the requested settings before treating it as unchanged.
                if (response_code == "59107" or isinstance(e, MarginModeAlreadySet)) and (
                    await self._configured_leverage_matches(symbol, margin_mode, leverage)
                ):
                    self._emit_exchange_config_outcome_event(
                        symbol=symbol,
                        status="succeeded",
                        outcome="unchanged",
                        response_code=response_code,
                        level="debug",
                    )
                    logging.debug("%s: margin=ok (unchanged)", log_symbol)
                    continue

                if (
                    response_code == "51039"
                    and margin_mode == "cross"
                    and self.okx_pm_account
                ):
                    self._emit_exchange_config_outcome_event(
                        symbol=symbol,
                        status="degraded",
                        outcome="portfolio_margin_noop",
                        response_code=response_code,
                        level="warning",
                    )
                    logging.warning(
                        "[config] %s: OKX Portfolio Margin governs cross leverage; "
                        "skipping per-symbol leverage setup | code=51039",
                        log_symbol,
                    )
                    continue

                if response_code == "51039":
                    logging.warning(
                        "%s: unable to adjust margin mode/leverage | code=51039",
                        log_symbol,
                    )
                else:
                    logging.error(
                        "[config] %s %s-margin update failed | %s",
                        log_symbol,
                        margin_mode,
                        self._format_exchange_config_error(e),
                    )
                self._emit_exchange_config_outcome_event(
                    symbol=symbol,
                    status="failed",
                    outcome="failed",
                    response_code=response_code,
                    error=e,
                    level="warning" if response_code == "51039" else "error",
                )
                raise

            self._emit_exchange_config_outcome_event(
                symbol=symbol,
                status="succeeded",
                outcome="confirmed",
                level="info",
            )
            logging.info("%s: margin=%s", log_symbol, format_exchange_config_response(response))

    async def _prepare_protective_account(self):
        await self._detect_account_config()
        if not self.okx_dual_side:
            raise RuntimeError(
                "OKX protective startup requires existing hedge position mode"
            )

    async def update_exchange_config(self):
        # Detect current account mode; adjust expectations before attempting changes.
        await self._detect_account_config()
        if not self.okx_dual_side:
            raise RuntimeError(
                "OKX account is not in dual-side/hedge mode; Passivbot refuses "
                "to continue in net mode"
            )
        try:
            res = await self.cca.set_position_mode(True)
            logging.debug(
                "[config] set hedge mode response: %s",
                format_exchange_config_response(res),
            )
        except Exception as e:
            err_str = str(e)
            if '"code":"59000"' in err_str:
                logging.info("[config] hedge mode update skipped | code=59000")
            elif '"code":"51039"' in err_str or '"code":"51000"' in err_str:
                # Cannot switch to dual/hedge (often due to PM or open orders/positions).
                self.okx_dual_side = False
                self.hedge_mode = False
                raise RuntimeError(
                    "OKX rejected hedge/dual-side switch (51039/51000); "
                    "Passivbot refuses to continue in net mode"
                ) from e
            else:
                raise

    async def _finalize_exchange_ideal_orders(self, ideal_orders, *, market_prices=None):
        if market_prices is None:
            market_prices = await self._get_live_last_prices(
                ideal_orders.keys(),
                max_age_ms=10_000,
                context="okx_order_cap_sort",
                allow_completed_candle_fallback=True,
            )
        return trim_to_order_cap(ideal_orders, market_prices, self.active_symbols, 100)

    def format_custom_id_single(self, order_type_id: int) -> str:
        formatted = super().format_custom_id_single(order_type_id)
        return (self.broker_code + formatted)[: self.custom_id_max_length]
