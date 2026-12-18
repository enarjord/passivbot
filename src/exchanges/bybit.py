from exchanges.ccxt_bot import format_exchange_config_response
from exchanges.entry_margin import EntryMarginBackoffBot
from passivbot import logging, clip_by_timestamp
from uuid import uuid4
import asyncio
import math
import ccxt
from collections import defaultdict
from utils import symbol_to_coin, ts_to_date, utc_ms
from config.access import require_live_value
from passivbot_exceptions import FatalBotException
from live.diagnostic_safety import exchange_error_payload_code
from live.state_refresh import AuthoritativeSurfaceUnavailable
from pure_funcs import (
    floatify,
    calc_hash,
    determine_pos_side_ccxt,
    flatten,
)


class BybitBot(EntryMarginBackoffBot):
    def _entry_margin_rejection_code(self, error: Exception) -> str | None:
        if isinstance(error, ccxt.InsufficientFunds):
            code = exchange_error_payload_code(error, "retCode")
            if code == "110007":
                return code
        return None

    def create_ccxt_sessions(self):
        """Bybit: set Passivbot broker id so CCXT signs POST requests with Referer."""
        super().create_ccxt_sessions()
        if not isinstance(self.broker_code, str) or not self.broker_code:
            raise ValueError("Bybit broker code must be a non-empty string")
        for client in [self.cca, self.ccp]:
            if client is not None:
                client.options["brokerId"] = self.broker_code

    # ═══════════════════ HOOK OVERRIDES ═══════════════════

    def _realized_close_exact_lookup_routes(self, symbol, exchange_order_id, client_order_id):
        if getattr(self.cca, "has", {}).get("fetchCanceledAndClosedOrders") is True:
            identity = (
                {"orderId": exchange_order_id}
                if exchange_order_id else {"orderLinkId": client_order_id}
            )
            yield self.cca.fetch_canceled_and_closed_orders, (symbol, None, 2, identity), True

    @staticmethod
    def _strict_position_idx(raw_position_idx) -> int:
        if isinstance(raw_position_idx, bool):
            raise ValueError("bybit positionIdx must be an integer")
        try:
            parsed = float(raw_position_idx)
        except (TypeError, ValueError) as exc:
            raise ValueError("bybit positionIdx must be an integer") from exc
        if not math.isfinite(parsed) or not parsed.is_integer():
            raise ValueError("bybit positionIdx must be an integer")
        position_idx = int(parsed)
        if position_idx not in {0, 1, 2}:
            raise ValueError("bybit order has invalid positionIdx")
        return position_idx

    def _get_position_side_for_order(self, order: dict) -> str:
        """Bybit: require durable exchange positionIdx/position-side metadata."""
        info = order.get("info") or {}
        raw_position_idx = info.get("positionIdx")
        if raw_position_idx is not None:
            position_idx = self._strict_position_idx(raw_position_idx)
            if position_idx == 1:
                return "long"
            if position_idx == 2:
                return "short"
            if position_idx == 0:
                return self._normalize_one_way_position_side(order)
        normalized_side = str(
            order.get("position_side") or info.get("positionSide") or ""
        ).lower()
        if normalized_side in {"long", "short"}:
            return normalized_side
        raise ValueError("bybit order missing authoritative positionIdx/position side")

    def _canonical_open_order_reduce_only(self, order: dict) -> bool:
        """Normalize Bybit hedge action semantics from side plus positionIdx."""
        info = order.get("info") or {}
        raw_position_idx = info.get("positionIdx")
        if (
            raw_position_idx is not None
            and self._strict_position_idx(raw_position_idx) == 0
        ):
            reduce_only = self._strict_order_reduce_only_response(order)
            if not isinstance(reduce_only, bool):
                raise ValueError("bybit one-way order missing authoritative reduceOnly")
            return reduce_only
        position_side = self._get_position_side_for_order(order)
        side = str(order.get("side") or "").lower()
        if side not in {"buy", "sell"}:
            raise ValueError("bybit order missing explicit buy/sell side")
        return (position_side == "long" and side == "sell") or (
            position_side == "short" and side == "buy"
        )

    # ═══════════════════ BYBIT-SPECIFIC METHODS ═══════════════════

    @staticmethod
    def _require_open_order_id(order) -> str:
        if not isinstance(order, dict):
            raise AuthoritativeSurfaceUnavailable("open_orders", "invalid_order")
        order_id = order.get("id")
        if isinstance(order_id, str) and order_id.strip():
            return order_id
        raise AuthoritativeSurfaceUnavailable("open_orders", "invalid_order_id")

    @staticmethod
    def _open_order_page_cursor(orders: list):
        """Return the page's non-empty Bybit cursor, if it has one.

        CCXT copies ``nextPageCursor`` onto one raw order before sorting the
        parsed page, so the cursor may sit on an order already collected.
        """
        cursor = None
        for order in orders:
            info = order.get("info")
            if not isinstance(info, dict) or "nextPageCursor" not in info:
                continue
            raw_cursor = info.get("nextPageCursor")
            if raw_cursor in (None, ""):
                continue
            if not isinstance(raw_cursor, str) or not raw_cursor.strip():
                raise AuthoritativeSurfaceUnavailable(
                    "open_orders", "invalid_pagination_cursor"
                )
            if cursor is not None and raw_cursor != cursor:
                raise AuthoritativeSurfaceUnavailable(
                    "open_orders", "conflicting_pagination_cursors"
                )
            cursor = raw_cursor
        return cursor

    async def _do_fetch_open_orders(self, symbol: str = None) -> list:
        """Bybit: paginate open orders and fail closed on an incomplete snapshot."""
        open_orders = []
        seen_ids = set()
        seen_cursors = set()
        limit = 50
        params = {"paginate": False}

        for _ in range(1000):
            fetched = await self.cca.fetch_open_orders(
                symbol=symbol, limit=limit, params=params
            )
            if not isinstance(fetched, list):
                raise AuthoritativeSurfaceUnavailable("open_orders", "invalid_payload")
            if not fetched:
                break
            page_ids = [self._require_open_order_id(order) for order in fetched]
            # Read the cursor before skipping seen IDs. It is often attached to
            # the overlapping boundary order from the previous page.
            next_page_cursor = self._open_order_page_cursor(fetched)
            added = False
            for order, order_id in zip(fetched, page_ids):
                if order_id in seen_ids:
                    continue
                seen_ids.add(order_id)
                open_orders.append(order)
                added = True
            if next_page_cursor is None:
                break
            if next_page_cursor in seen_cursors:
                raise AuthoritativeSurfaceUnavailable(
                    "open_orders", "repeated_pagination_cursor"
                )
            # A cursor that adds no orders is incomplete. An overlapping page
            # with no cursor is the normal final page.
            if not added:
                raise AuthoritativeSurfaceUnavailable(
                    "open_orders", "pagination_did_not_advance"
                )
            seen_cursors.add(next_page_cursor)
            params = {"paginate": False, "cursor": next_page_cursor}
        else:
            raise AuthoritativeSurfaceUnavailable("open_orders", "pagination_exhausted")
        return open_orders

    def _normalize_open_orders(self, fetched: list) -> list:
        open_orders = {}
        for elm in fetched:
            elm["position_side"] = self._get_position_side_for_order(elm)
            elm["qty"] = elm["amount"]
            self._record_live_margin_mode_from_payload(elm)
            open_orders[elm["id"]] = elm
        return sorted(open_orders.values(), key=lambda x: x["timestamp"])

    async def fetch_open_orders(self, symbol: str = None) -> list:
        fetched = await self._do_fetch_open_orders(symbol=symbol)
        return self._normalize_open_orders(fetched)

    def _get_position_side(self, row: dict) -> str:
        side = super()._get_position_side(row)
        info = row.get("info")
        if isinstance(info, dict) and "positionIdx" in info:
            try:
                position_idx = self._strict_position_idx(info["positionIdx"])
            except (ValueError, OverflowError):
                return ""
            # CCXT may map an unknown nonzero positionIdx to short. A
            # provided native hedge index must agree with the normalized side.
            if (position_idx == 1 and side != "long") or (
                position_idx == 2 and side != "short"
            ):
                return ""
        return side

    async def fetch_positions(self) -> list:
        _, positions = await self.capture_positions_snapshot()
        return positions

    async def capture_positions_snapshot(self) -> tuple[list, list]:
        """Capture Bybit's paginated positions and validate rows before deduplication."""
        raw_positions = []
        positions = {}
        seen_cursors = set()
        params = {"limit": 200, "paginate": False}

        for _ in range(1000):
            fetched = await self.cca.fetch_positions(params=params)
            if not isinstance(fetched, list):
                raise AuthoritativeSurfaceUnavailable("positions", "invalid_payload")
            if not fetched:
                break
            for row in fetched:
                normalized = self._normalize_position(row)
                if normalized is None:
                    raw_positions.append(row)
                    continue
                key = (normalized["symbol"], normalized["position_side"])
                if key not in positions:
                    positions[key] = normalized
                    raw_positions.append(row)
            # CCXT attaches the page cursor to the first raw row. Position
            # filtering and deduplication cannot determine page completion.
            info = fetched[0].get("info")
            cursor = info.get("nextPageCursor") if isinstance(info, dict) else None
            if cursor in (None, ""):
                break
            if not isinstance(cursor, str) or not cursor.strip():
                raise AuthoritativeSurfaceUnavailable("positions", "invalid_pagination_cursor")
            if cursor in seen_cursors:
                raise AuthoritativeSurfaceUnavailable("positions", "repeated_pagination_cursor")
            seen_cursors.add(cursor)
            params = {**params, "cursor": cursor}
        else:
            raise AuthoritativeSurfaceUnavailable("positions", "pagination_exhausted")

        for position in positions.values():
            if "margin_mode" in position:
                self._record_live_margin_mode(position["symbol"], position["margin_mode"])
        return raw_positions, list(positions.values())

    def _get_balance(self, fetched_balance: dict) -> float:
        """Bybit UTA raw balance is account equity excluding perpetual UPNL."""
        balinfo = fetched_balance["info"]["result"]["list"][0]
        if balinfo["accountType"] == "UNIFIED":
            if "totalEquity" in balinfo and "totalPerpUPL" in balinfo:
                return float(balinfo["totalEquity"]) - float(balinfo["totalPerpUPL"])

            balance = 0.0
            used_collateral = False
            for elm in balinfo["coin"]:
                margin_collateral = str(elm["marginCollateral"]).lower() in {"true", "1"}
                collateral_switch = str(elm["collateralSwitch"]).lower() in {"true", "1"}
                if margin_collateral and collateral_switch:
                    used_collateral = True
                    balance += float(elm["usdValue"]) - float(elm["unrealisedPnl"])
            if not used_collateral:
                raise KeyError("bybit: UNIFIED balance response has no enabled collateral coins")
            return balance
        return super()._get_balance(fetched_balance)

    async def fetch_pnls_sub(
        self,
        start_time: int = None,
        end_time: int = None,
    ):
        if start_time is None:
            pnls = await self.fetch_pnl(start_time=start_time, end_time=end_time)
        else:
            week = 1000 * 60 * 60 * 24 * 7
            pnls = []
            if end_time is None:
                end_time = int(self.get_exchange_time() + 1000 * 60 * 60 * 24)
            # bybit has limit of 7 days per paginated fetch
            # fetch multiple times
            i = 1
            while i < 52:  # limit n fetches to 52 (one year)
                sts = end_time - week * i
                ets = sts + week
                sts = max(sts, start_time)
                fetched = await self.fetch_pnl(start_time=sts, end_time=ets)
                pnls.extend(fetched)
                if sts <= start_time:
                    break
                i += 1
                logging.info(f"fetched pnls for more than a week {ts_to_date(sts)}")
        return sorted(pnls, key=lambda x: x["timestamp"])

    async def fetch_pnl(
        self,
        start_time: int = None,
        end_time: int = None,
        limit: int = None,
    ):
        fetched = None
        all_pnls = []
        ids_seen = set()
        if limit is None:
            limit = 100
        params = {"category": "linear", "limit": limit}
        if start_time is not None:
            params["startTime"] = int(start_time)
        if end_time is not None:
            params["endTime"] = int(end_time)
        fetched = (await self.cca.private_get_v5_position_closed_pnl(params))["result"]
        while True:
            fetched["list"] = sorted(floatify(fetched["list"]), key=lambda x: float(x["updatedTime"]))
            for i in range(len(fetched["list"])):
                fetched["list"][i]["timestamp"] = float(fetched["list"][i]["updatedTime"])
                fetched["list"][i]["symbol"] = self.get_symbol_id_inv(fetched["list"][i]["symbol"])
                fetched["list"][i]["pnl"] = float(fetched["list"][i]["closedPnl"])
                fetched["list"][i]["side"] = fetched["list"][i]["side"].lower()
                fetched["list"][i]["position_side"] = (
                    "long" if fetched["list"][i]["side"] == "sell" else "short"
                )
            if fetched["list"] == []:
                break
            if (
                fetched["list"][0]["orderId"] in ids_seen
                and fetched["list"][-1]["orderId"] in ids_seen
            ):
                break
            all_pnls.extend(fetched["list"])
            for elm in fetched["list"]:
                ids_seen.add(elm["orderId"])
            if start_time is None:
                break
            if fetched["list"][0]["updatedTime"] <= start_time:
                break
            if not fetched["nextPageCursor"]:
                break
            if len(fetched["list"]) < limit:
                break
            logging.info(
                f"fetched pnls from {ts_to_date(fetched['list'][-1]['updatedTime'])} n pnls: {len(fetched['list'])}"
            )
            params["cursor"] = fetched["nextPageCursor"]
            fetched = (await self.cca.private_get_v5_position_closed_pnl(params))["result"]
        return sorted(all_pnls, key=lambda x: x["updatedTime"])

    async def fetch_fills(self, start_time, end_time, limit=None):
        if start_time is None:
            result = await self.cca.fetch_my_trades()
            return sorted(result, key=lambda x: x["timestamp"])
        if end_time is None:
            end_time = int(self.get_exchange_time() + 1000 * 60 * 60 * 4)
        all_fetched_fills = []
        prev_hash = ""
        for _ in range(100):
            fills = await self.cca.fetch_my_trades(
                limit=limit, params={"paginate": True, "endTime": int(end_time)}
            )
            if not fills:
                break
            fills.sort(key=lambda x: x["timestamp"])
            all_fetched_fills += fills
            if fills[0]["timestamp"] <= start_time:
                break
            new_hash = calc_hash([x["id"] for x in fills])
            if new_hash == prev_hash:
                break
            prev_hash = new_hash
            logging.info(
                f"fetched fills from {fills[0]['datetime']} to {fills[-1]['datetime']} n fills: {len(fills)}"
            )
            end_time = fills[0]["timestamp"]
            limit = 1000
        else:
            logging.error(f"more than 100 calls to ccxt fetch_my_trades")
        return sorted(all_fetched_fills, key=lambda x: x["timestamp"])

    async def fetch_pnls(self, start_time=None, end_time=None, limit=None):
        # fetch fills first, then pnls (bybit has them in separate endpoints)
        if start_time:
            if self.get_exchange_time() - start_time < 1000 * 60 * 60 * 4 and limit == 100:
                # set start time to None (fetch latest) if start time is recent
                start_time = None
        fills = await self.fetch_fills(start_time=start_time, end_time=end_time, limit=limit)
        if start_time:
            fills = [x for x in fills if x["timestamp"] >= start_time - 1000 * 60 * 60]
        if not fills:
            return []
        start_time = fills[0]["timestamp"]
        pnls = await self.fetch_pnls_sub(start_time=start_time, end_time=end_time)

        fillsd = defaultdict(list)
        for x in fills:
            x["orderId"] = x["info"]["orderId"]
            x["position_side"] = self.determine_pos_side(x)
            x["pnl"] = 0.0
            fillsd[x["orderId"]].append(x)
        pnls_ids = set()
        for x in pnls:
            pnls_ids.add(x["orderId"])
            if x["orderId"] in fillsd:
                fillsd[x["orderId"]][-1]["pnl"] = x["pnl"]
            else:
                # logging.info(f"debug missing order id in fills {x['orderId']} {x}")
                x["info"] = {"execId": uuid4().hex}
                x["id"] = x["orderId"]
                fillsd[x["orderId"]] = [x]
        joined = {x["info"]["execId"]: x for x in flatten(fillsd.values())}
        return sorted(joined.values(), key=lambda x: x["timestamp"])

    async def gather_fill_events(self, start_time=None, end_time=None, limit=None):
        """Return canonical fill events for equity reconstruction (draft implementation)."""

        def extract_fill_event_from_ph(elm):
            event = {
                "id": elm["info"]["orderId"],
                "timestamp": int(float(elm.get("lastUpdateTimestamp", elm.get("timestamp", 0.0)))),
                "symbol": elm["symbol"],
                "side": str(elm["info"].get("side", "")).lower(),
                "qty": float(elm.get("contracts", elm.get("qty", 0.0))),
                "price": float(elm.get("lastPrice", elm.get("price", 0.0))),
                "pnl": float(elm.get("realizedPnl", 0.0)),
                "fee": None,
                "custom_id": elm.get("info", {}).get("orderLinkId"),
                "position_side": None,
            }
            if event["side"] == "buy":
                event["position_side"] = "long" if event["pnl"] == 0.0 else "short"
            elif event["side"] == "sell":
                event["position_side"] = "short" if event["pnl"] == 0.0 else "long"
            else:
                raise Exception(f"malformed side {event['side']}")
            return event

        def extract_fill_event_from_mt(elm):
            event = {
                "id": elm["info"]["orderId"],
                "timestamp": elm["timestamp"],
                "symbol": elm["symbol"],
                "side": elm["side"],
                "qty": float(elm["amount"]),
                "price": float(elm["price"]),
                "pnl": None,
                "fee": elm.get("fee"),
                "custom_id": elm.get("info", {}).get("orderLinkId"),
                "position_side": None,
            }
            closed_size = float(elm["info"].get("closedSize", 0.0))
            if event["side"] == "buy":
                event["position_side"] = "long" if closed_size == 0.0 else "short"
                if closed_size == 0.0:
                    event["pnl"] = 0.0
            elif event["side"] == "sell":
                event["position_side"] = "short" if closed_size == 0.0 else "long"
                if closed_size == 0.0:
                    event["pnl"] = 0.0
            else:
                raise Exception(f"malformed side {event['side']}")
            return event

        def is_equal(x0, x1):
            for key in ["id", "symbol", "qty", "side", "position_side", "price"]:
                if x0[key] != x1[key]:
                    return False
            return True

        def merge_events(x0, x1):
            merged_list = []
            if is_equal(x0, x1):
                event = {}
                for key in x0:
                    event[key] = x0.get(key, x1.get(key))
                return [event]
            else:
                return [x0, x1]

        def get_dedup_key(event):
            return tuple(
                [event[k] for k in ["id", "symbol", "qty", "side", "position_side", "price"]]
            )

        if end_time is None:
            end_time = int(self.get_exchange_time() + 1000 * 60 * 60)
        if start_time is None:
            start_time = end_time - 1000 * 60 * 60 * 24 * 3

        # fetch concurrently
        my_trades, positions_history = await asyncio.gather(
            self.fetch_my_trades(start_time, end_time),
            self.fetch_positions_history(start_time, end_time),
        )

        # extract events
        mt_events = sorted(
            [extract_fill_event_from_mt(x) for x in my_trades], key=lambda x: x["timestamp"]
        )
        ph_events = sorted(
            [extract_fill_event_from_ph(x) for x in positions_history], key=lambda x: x["timestamp"]
        )
        mt_events = clip_by_timestamp(mt_events, start_time, end_time)
        ph_events = clip_by_timestamp(ph_events, start_time, end_time)

        pnls = defaultdict(float)
        for event in ph_events:
            pnls[event["id"]] += event["pnl"]
        unified = []
        for event in mt_events[::-1]:
            if event["id"] in pnls:
                event["pnl"] = pnls.pop(event["id"])
            unified.append(event)
        if len(pnls) > 0:
            logging.debug("positions_history events without corresponding my_trades")
        unified.sort(key=lambda x: x["timestamp"])
        return unified

    async def fetch_my_trades(self, start_time, end_time, limit=100):
        # wrapper for ccxt.fetch_my_trades
        # multiple fetches to find all fills inside given date range
        # limit is max 100
        # The time range between startTime and endTime cannot exceed 7 days
        # if start time is given without end time, will fetch fills closes to one week after start time
        # strategy: fetch backwards from end time to start time
        limit = min(limit, 100)
        max_n_fetches = 200
        week_with_buffer_ms = int(1000 * 60 * 60 * 24 * 6.5)
        end_time = int(utc_ms() + 3600000 if end_time is None else end_time)
        params = {"type": "swap", "subType": "linear", "limit": limit, "endTime": end_time}
        my_trades_all = []
        count = 0
        while True:
            count += 1
            my_trades = await self.cca.fetch_my_trades(params=params)
            my_trades_all.extend(my_trades)
            if len(my_trades) < limit:
                if start_time is None or params["endTime"] - start_time < week_with_buffer_ms:
                    logging.debug(f"broke loop fetch_my_trades on n my_trades {len(my_trades)}")
                    break
                else:
                    params["endTime"] = int(
                        my_trades[0]["timestamp"] + 1
                        if my_trades
                        else params["endTime"] - week_with_buffer_ms
                    )
                    continue
            if start_time is None or my_trades[0]["timestamp"] < start_time:
                logging.debug(f"broke loop fetch_my_trades on start time exceeded")
                break
            if params["endTime"] == my_trades[0]["timestamp"]:
                logging.debug(f"broke loop fetch_my_trades on two successive identical endTimes")
                break
            params["endTime"] = int(my_trades[0]["timestamp"] + 1)
            if count > 1:
                logging.info(
                    f"fetched {len(my_trades)} fills from {my_trades[0]['datetime'][:19]} to {my_trades[-1]['datetime'][:19]}"
                )
        return sorted(my_trades_all, key=lambda x: x["timestamp"])

    async def fetch_positions_history(self, start_time, end_time, limit=100):
        # wrapper for ccxt.fetch_positions_history
        # limit is max 100

        # The start timestamp (ms)
        # startTime and endTime are not passed, return 7 days by default
        # Only startTime is passed, return range between startTime and startTime+7 days
        # Only endTime is passed, return range between endTime-7 days and endTime
        # If both are passed, the rule is endTime - startTime <= 7 days

        # The time range between startTime and endTime cannot exceed 7 days
        # if start time is given without end time, will fetch positions closes to one week after start time
        # strategy: fetch backwards from end time to start time
        limit = min(limit, 100)
        max_n_fetches = 200
        week_with_buffer_ms = int(1000 * 60 * 60 * 24 * 6.5)
        end_time = int(utc_ms() + 3600000 if end_time is None else end_time)
        params = {"limit": limit, "endTime": end_time}
        positions_history_all = []
        count = 0
        while True:
            count += 1
            positions_history = await self.cca.fetch_positions_history(params=params)
            positions_history.sort(key=lambda x: x["timestamp"])
            positions_history_all.extend(positions_history)
            if len(positions_history) < limit:
                if start_time is None or params["endTime"] - start_time < week_with_buffer_ms:
                    logging.debug(f"broke loop fetch_positions_history on n {len(positions_history)}")
                    break
                else:
                    params["endTime"] = int(params["endTime"] - week_with_buffer_ms)
                    continue
            if start_time is None or positions_history[0]["timestamp"] < start_time:
                logging.debug("broke loop fetch_positions_history on start time exceeded")
                break
            if params["endTime"] == positions_history[0]["timestamp"]:
                logging.debug(
                    "broke loop fetch_positions_history on two successive identical endTimes"
                )
                break
            params["endTime"] = int(positions_history[0]["timestamp"])
            if count > 1:
                logging.info(
                    f"fetched {len(positions_history)} positions_history from {positions_history[0]['datetime'][:19]} to {positions_history[-1]['datetime'][:19]}"
                )
        return sorted(positions_history_all, key=lambda x: x["timestamp"])

    def determine_pos_side(self, x):
        if x["side"] == "buy":
            return "short" if float(x["info"]["closedSize"]) != 0.0 else "long"
        return "long" if float(x["info"]["closedSize"]) != 0.0 else "short"

    def _build_order_params(self, order: dict) -> dict:
        params = {
            "positionIdx": 1 if order["position_side"] == "long" else 2,
        }
        if order.get("type", "limit") == "limit":
            params["timeInForce"] = (
                "postOnly"
                if require_live_value(self.config, "time_in_force") == "post_only"
                else "GTC"
            )
        params["orderLinkId"] = order["custom_id"]
        return params

    async def update_exchange_config_by_symbols(self, symbols):
        for symbol in symbols:
            log_symbol = symbol_to_coin(symbol, verbose=False) or symbol
            to_print = ""
            leverage = self._calc_leverage_for_symbol(symbol)
            margin_mode = self._get_margin_mode_for_symbol(symbol)
            try:
                res = await self.cca.set_margin_mode(
                    margin_mode,
                    symbol=symbol,
                    params={"leverage": leverage},
                )
                to_print += f"margin={format_exchange_config_response(res)} "
            except ccxt.BadRequest as e:
                err_str = str(e).lower()
                if "110026" in err_str or "not modified" in err_str:
                    logging.debug(f"{log_symbol}: margin mode already set (not modified)")
                else:
                    raise
            try:
                res = await self.cca.set_leverage(leverage, symbol=symbol)
                to_print += f"leverage={format_exchange_config_response(res)}"
            except ccxt.BadRequest as e:
                err_str = str(e).lower()
                if "110043" in err_str or "not modified" in err_str:
                    logging.debug(f"{log_symbol}: leverage already set (not modified)")
                else:
                    raise
            if to_print:
                logging.debug(f"{log_symbol}: {to_print.strip()}")

    def _validate_protective_position_snapshot(self, positions):
        # Mode is per symbol. Validate the positions actually used for this wave,
        # including exposure opened after a flat startup observation.
        for position in positions:
            if float(position["size"]) != 0.0:
                if self._strict_position_idx(position["info"]["positionIdx"]) not in {1, 2}:
                    raise FatalBotException("Bybit protective execution requires existing hedge position mode")

    async def update_exchange_config(self):
        try:
            res = await self.cca.set_position_mode(True)
        except ccxt.BadRequest as e:
            err_str = str(e).lower()
            if "110025" in err_str or "not modified" in err_str:
                logging.debug("[config] hedge mode already set (not modified)")
                return
            raise
        logging.debug(
            "[config] set hedge mode response: %s", format_exchange_config_response(res)
        )
