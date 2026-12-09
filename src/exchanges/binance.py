from exchanges.ccxt_bot import CCXTBot, format_exchange_config_response
from live.balance_composition import (
    normalize_ccxt_balance_composition,
)
from live.state_refresh import DeferredAuthoritativeSurface
from passivbot import logging
from passivbot_exceptions import FatalBotException

import asyncio
import math
import re
import time
from contextvars import ContextVar
from ccxt.base.errors import MarginModeAlreadySet
from utils import cancel_tasks_on_error, symbol_to_coin, ts_to_date, utc_ms
from pure_funcs import flatten
from procedures import load_broker_code
from config.access import require_live_value


class BinanceBot(CCXTBot):
    supports_close_lookup_by_client_id = True
    _staged_fill_symbols: ContextVar[asyncio.Future[set[str]] | None] = ContextVar(
        "binance_staged_fill_symbols", default=None
    )

    def __init__(self, config: dict):
        super().__init__(config)
        self.custom_id_max_length = 36
        # Binance fill refresh can take ~15s; wait long enough to avoid closing CCXT mid-request.
        self._shutdown_execution_grace_seconds = 20.0

    def create_ccxt_sessions(self):
        """Binance: Add broker codes after standard setup."""
        self.broker_code_spot = load_broker_code("binance_spot")
        super().create_ccxt_sessions()
        for client in [self.cca, self.ccp]:
            if client is None:
                continue
            if self.broker_code:
                for key in ["future", "delivery", "swap", "option"]:
                    client.options["broker"][key] = "x-" + self.broker_code
            if self.broker_code_spot:
                for key in ["spot", "margin"]:
                    client.options["broker"][key] = "x-" + self.broker_code_spot

    async def print_new_user_suggestion(self):
        between_print_wait_ms = 1000 * 60 * 60 * 4
        if hasattr(self, "previous_user_suggestion_print_ts"):
            if utc_ms() - self.previous_user_suggestion_print_ts < between_print_wait_ms:
                return
        self.previous_user_suggestion_print_ts = utc_ms()

        try:
            res = await self.cca.fapiprivate_get_apireferral_ifnewuser(
                params={"brokerid": self.broker_code}
            )
        except Exception as e:
            # This endpoint may not be available on all accounts - expected failure
            logging.debug(f"fapiprivate_get_apireferral_ifnewuser not available: {e}")
            return
        if res["ifNewUser"] and res["rebateWorking"]:
            return
        import json

        lines = [
            "To support continued Passivbot development, please use a Binance account which",
            "1) was created after 2024-09-21 and",
            "2) either:",
            "  a) was created without a referral link, or",
            '  b) was created with referral ID: "TII4B07C".',
            " ",
            "Passivbot receives commissions from trades only for accounts meeting these criteria.",
            " ",
            json.dumps(res),
        ]
        front_pad = " " * 8 + "##"
        back_pad = "##"
        max_len = max([len(line) for line in lines])
        print("\n\n")
        print(front_pad + "#" * (max_len + 2) + back_pad)
        for line in lines:
            print(front_pad + " " + line + " " * (max_len - len(line) + 1) + back_pad)
        print(front_pad + "#" * (max_len + 2) + back_pad)
        print("\n\n")

    async def execute_to_exchange(self, *, prepare_cycle: bool = True):
        res = await super().execute_to_exchange(prepare_cycle=prepare_cycle)
        await self.print_new_user_suggestion()
        return res

    # ═══════════════════ HOOK OVERRIDES ═══════════════════

    def _get_position_side_for_order(self, order: dict) -> str:
        """Binance provides ps (positionSide) in info."""
        info = order.get("info") or {}
        exchange_position_side = str(
            info.get("positionSide") or info.get("ps") or ""
        ).lower()
        if not bool(getattr(self, "hedge_mode", True)):
            return self._normalize_one_way_position_side(order)
        if exchange_position_side in {"long", "short"}:
            return exchange_position_side
        if exchange_position_side == "both":
            return self._normalize_one_way_position_side(order)
        normalized_side = str(order.get("position_side") or "").lower()
        if normalized_side in {"long", "short"}:
            return normalized_side
        raise ValueError("binance order missing authoritative position-side semantics")

    def _normalize_order_update(self, order: dict) -> dict:
        """Recover owned hedge-mode websocket rows with sparse pside metadata."""
        try:
            return super()._normalize_order_update(order)
        except ValueError:
            if not bool(getattr(self, "hedge_mode", True)):
                raise
            info = order.get("info") or {}
            if any(
                value not in (None, "")
                for value in (
                    order.get("position_side"),
                    order.get("positionSide"),
                    info.get("positionSide"),
                    info.get("ps"),
                )
            ):
                raise
            if not self._sparse_ws_order_has_emitted_identity(order):
                raise
            position_side = self._durable_order_position_side(order)
            if position_side not in {"long", "short"}:
                raise
            order["position_side"] = position_side
            order["qty"] = order["amount"]
            order["_pb_order_update_requires_authoritative_refresh"] = True
            return order

    def _canonical_open_order_reduce_only(self, order: dict) -> bool:
        """Normalize Binance hedge action semantics; reduceOnly is not submitted in hedge mode."""
        info = order.get("info") or {}
        exchange_position_side = str(
            info.get("positionSide") or info.get("ps") or ""
        ).lower()
        if exchange_position_side == "both" or not bool(
            getattr(self, "hedge_mode", True)
        ):
            reduce_only = self._strict_order_reduce_only_response(order)
            if not isinstance(reduce_only, bool):
                raise ValueError("binance one-way order missing authoritative reduceOnly")
            return reduce_only
        position_side = self._get_position_side_for_order(order)
        side = str(order.get("side") or "").lower()
        if side not in {"buy", "sell"}:
            raise ValueError("binance order missing explicit buy/sell side")
        return (position_side == "long" and side == "sell") or (
            position_side == "short" and side == "buy"
        )

    async def _do_fetch_positions(self) -> list:
        """Binance: Use fapiprivatev3_get_positionrisk endpoint."""
        return await self.cca.fapiprivatev3_get_positionrisk()

    def _normalize_positions(self, fetched: list) -> list:
        """Binance: Parse positionrisk response format."""
        positions = []
        for elm in fetched:
            size = float(elm["positionAmt"])
            if size != 0.0:
                raw_symbol = str(elm["symbol"])
                if self._raw_symbol_is_dated_future(raw_symbol):
                    raise FatalBotException(
                        "Unsupported dated futures position detected on Binance: "
                        f"{raw_symbol}. Passivbot live supports perpetual swaps; close this "
                        "dated futures position before starting the bot."
                    )
                normalized = {
                    "symbol": self.get_symbol_id_inv(raw_symbol),
                    "position_side": elm["positionSide"].lower(),
                    "size": size,
                    "price": float(elm["entryPrice"]),
                }
                self._preserve_position_timing(elm, normalized)
                margin_mode = self._extract_live_margin_mode(elm)
                if margin_mode is not None:
                    normalized["margin_mode"] = margin_mode
                    self._record_live_margin_mode(normalized["symbol"], margin_mode)
                positions.append(normalized)
        return positions

    def _raw_symbol_is_dated_future(self, raw_symbol: str) -> bool:
        for market in (getattr(self, "markets_dict", {}) or {}).values():
            if str(market.get("id") or "") == raw_symbol:
                return self._market_has_settlement_date(market)
        return bool(re.search(r"_\d{6}$", raw_symbol))

    def _get_balance(self, fetched: dict) -> float:
        """Binance uses totalCrossWalletBalance in info."""
        return float(fetched["info"]["totalCrossWalletBalance"])

    # ═══════════════════ BINANCE-SPECIFIC METHODS ═══════════════════

    async def _do_fetch_open_orders(self, symbol: str = None, all=False) -> list:
        """Binance: Parallel fetch per-symbol to avoid expensive all-symbols query."""
        if all:
            options = getattr(self.cca, "options", None)
            previous_warn_option = None
            had_warn_option = False
            if isinstance(options, dict):
                had_warn_option = "warnOnFetchOpenOrdersWithoutSymbol" in options
                previous_warn_option = options.get("warnOnFetchOpenOrdersWithoutSymbol")
                options["warnOnFetchOpenOrdersWithoutSymbol"] = False
            logging.info("fetching all open orders for binance")
            try:
                fetched = await self.cca.fetch_open_orders()
            finally:
                if isinstance(options, dict):
                    if had_warn_option:
                        options["warnOnFetchOpenOrdersWithoutSymbol"] = previous_warn_option
                    else:
                        options.pop("warnOnFetchOpenOrdersWithoutSymbol", None)
        else:
            symbols_ = {symbol} if symbol is not None else self._select_open_order_symbols()
            fetched = await self._do_fetch_open_orders_for_symbols(symbols_)
        return fetched

    def _select_open_order_symbols(
        self,
        extra_symbols: set[str] | list[str] | tuple[str, ...] | None = None,
        *,
        include_approved_if_unseeded: bool = False,
    ) -> set[str]:
        symbols_ = set()
        symbols_.update([s for s in self.open_orders if self.open_orders[s]])
        symbols_.update([s for s in self.get_symbols_with_pos()])
        if hasattr(self, "active_symbols") and self.active_symbols:
            symbols_.update(list(self.active_symbols))
        if extra_symbols:
            symbols_.update(extra_symbols)
        if include_approved_if_unseeded and not symbols_:
            for side_symbols in getattr(self, "approved_coins_minus_ignored_coins", {}).values():
                symbols_.update(side_symbols)
        markets = getattr(self, "markets_dict", {}) or {}
        if markets:
            symbols_ = {s for s in symbols_ if s in markets}
        return symbols_

    async def _do_fetch_open_orders_for_symbols(self, symbols: set[str]) -> list:
        if not symbols:
            return []
        tasks = [
            asyncio.create_task(self.cca.fetch_open_orders(symbol=s)) for s in sorted(symbols)
        ]
        async with cancel_tasks_on_error(tasks):
            results = await asyncio.gather(*tasks)
        return [x for sublist in results for x in sublist]

    def _normalize_open_orders(self, fetched: list) -> list:
        open_orders = {}
        for elm in fetched:
            raw_symbol = str(elm.get("info", {}).get("symbol") or "")
            if raw_symbol and self._raw_symbol_is_dated_future(raw_symbol):
                raise FatalBotException(
                    "Unsupported dated futures open order detected on Binance: "
                    f"{raw_symbol}. Passivbot live supports perpetual swaps; cancel this "
                    "dated futures order before starting the bot."
                )
            elm["position_side"] = self._get_position_side_for_order(elm)
            elm["qty"] = elm["amount"]
            self._record_live_margin_mode_from_payload(elm)
            open_orders[elm["id"]] = elm
        return sorted(open_orders.values(), key=lambda x: x["timestamp"])

    async def fetch_open_orders(self, symbol: str = None, all=False) -> list:
        fetched = await self._do_fetch_open_orders(symbol=symbol, all=all)
        return self._normalize_open_orders(fetched)

    async def capture_authoritative_state_staged_snapshot(
        self, plan: set[str], timings_ms: dict[str, int]
    ) -> dict | None:
        """Seed order discovery in sequence, then overlap reads for known symbols."""
        if "open_orders" not in plan or "positions" not in plan:
            return None

        seeded = getattr(self, "_binance_open_orders_all_symbols_swept", False)
        known_symbols = (
            self._select_open_order_symbols(include_approved_if_unseeded=True)
            if seeded
            else set()
        )
        out = {"plan": set(plan), "pnls_ok": True}
        fill_symbols = asyncio.get_running_loop().create_future()

        async def capture_open_orders(positions_task):
            if not seeded:
                _raw, positions = await positions_task
                symbols = self._select_open_order_symbols(
                    [position["symbol"] for position in positions],
                    include_approved_if_unseeded=True,
                )
                return await self._timed_authoritative_fetch(
                    "open_orders", self._fetch_open_orders_for_staged_symbols(symbols), timings_ms
                )

            async def fetch_seeded_orders():
                orders = await self._fetch_open_orders_for_staged_symbols(known_symbols)
                _raw, positions = await positions_task
                position_symbols = {position["symbol"] for position in positions}
                delta_symbols = self._select_open_order_symbols(position_symbols) - known_symbols
                if not delta_symbols:
                    return orders
                delta_orders = await self._fetch_open_orders_for_staged_symbols(delta_symbols)
                return sorted(
                    self._merge_open_order_fetch_batches(orders, delta_orders),
                    key=lambda order: order["timestamp"],
                )

            # The packet spans both batches and is only complete once positions confirm its scope.
            return await self._timed_authoritative_fetch(
                "open_orders", fetch_seeded_orders(), timings_ms
            )

        async def capture_account():
            positions_task = asyncio.create_task(
                self._timed_authoritative_fetch(
                    "positions", self.capture_positions_snapshot(), timings_ms
                )
            )
            orders_task = asyncio.create_task(capture_open_orders(positions_task))
            tasks = [positions_task, orders_task]
            balance_task = None
            if "balance" in plan:
                balance_task = asyncio.create_task(
                    self._timed_authoritative_fetch(
                        "balance", self._capture_balance_staged_snapshot(), timings_ms
                    )
                )
                tasks.append(balance_task)
            async with cancel_tasks_on_error(tasks):
                await asyncio.gather(*tasks)
            _raw, positions = positions_task.result()
            orders = orders_task.result()
            out["positions"] = positions
            out["open_orders"] = orders
            if balance_task is not None:
                _raw_balance, balance_composition, balance = balance_task.result()
                out["balance"] = balance
                out["balance_composition"] = balance_composition
            if "fills" in plan:
                fill_symbols.set_result({row["symbol"] for row in positions + orders})

        async def capture_fills():
            # The fill manager's lock can be held by a routine refresh. Keep this
            # cohort's scope local to the task, even while waiting for that lock.
            token = self._staged_fill_symbols.set(fill_symbols)
            try:
                out["pnls_ok"] = await self._timed_authoritative_fetch(
                    "fills", self.update_pnls(source="staged_blocking"), timings_ms
                )
            finally:
                self._staged_fill_symbols.reset(token)

        if seeded and "fills" in plan:
            tasks = [asyncio.create_task(capture_account()), asyncio.create_task(capture_fills())]
            async with cancel_tasks_on_error(tasks):
                await asyncio.gather(*tasks)
        else:
            await capture_account()
            if "fills" in plan:
                await capture_fills()
        if (
            not seeded
            and out["pnls_ok"]
            and not isinstance(out.get("balance"), DeferredAuthoritativeSurface)
        ):
            self._binance_open_orders_all_symbols_swept = True
        return out

    @classmethod
    async def _await_staged_fill_symbols(cls) -> set[str]:
        scope = cls._staged_fill_symbols.get()
        return set() if scope is None else await asyncio.shield(scope)

    def _normalize_balance_diagnostics(self, fetched: object) -> dict:
        """Expose only CCXT's bounded unified Binance balance maps."""
        return normalize_ccxt_balance_composition(fetched)

    async def _fetch_open_orders_for_staged_symbols(self, symbols: set[str]) -> list:
        scoped = await self._do_fetch_open_orders_for_symbols(symbols)
        if not bool(getattr(self, "_binance_open_orders_all_symbols_swept", False)):
            broad = await self._do_fetch_open_orders(all=True)
            fetched = self._merge_open_order_fetch_batches(scoped, broad)
            scoped_ids = {str(order.get("id") or "") for order in scoped if order.get("id")}
            extra = sum(
                1
                for order in broad
                if str(order.get("id") or "") not in scoped_ids
            )
            logging.info(
                "[state] binance all-symbol open-order sweep complete | scoped_symbols=%d scoped_orders=%d broad_orders=%d extra_orders=%d",
                len(symbols),
                len(scoped),
                len(broad),
                extra,
            )
            return self._normalize_open_orders(fetched)
        return self._normalize_open_orders(scoped)

    @staticmethod
    def _merge_open_order_fetch_batches(*batches: list[dict]) -> list[dict]:
        merged = {}
        for batch in batches:
            for order in batch or []:
                key = str(order.get("id") or "")
                if not key:
                    key = repr(
                        (
                            order.get("symbol"),
                            order.get("timestamp"),
                            order.get("side"),
                            order.get("price"),
                            order.get("amount"),
                        )
                    )
                merged[key] = order
        return list(merged.values())

    async def fetch_tickers(self) -> dict:
        """Binance: Use bookticker endpoint for efficiency."""
        fetched = await self.cca.fapipublic_get_ticker_bookticker()
        tickers = {}
        for elm in fetched:
            raw_symbol = str(elm["symbol"])
            if self._raw_symbol_is_dated_future(raw_symbol):
                continue
            symbol = self.get_symbol_id_inv(raw_symbol)
            if symbol in self.markets_dict:
                bid = float(elm["bidPrice"])
                ask = float(elm["askPrice"])
                if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0 and ask > 0):
                    continue
                tickers[symbol] = {"bid": bid, "ask": ask, "last": 0.5 * bid + 0.5 * ask}
        return tickers

    def _supports_distinct_symbol_ticker_fallback(self) -> bool:
        """Binance USD-M futures uses symbol-scoped bookTicker (24h fetch_ticker omits bid/ask)."""
        cca = getattr(self, "cca", None)
        return bool(
            cca is not None
            and callable(getattr(cca, "fapipublic_get_ticker_bookticker", None))
        )

    async def fetch_fallback_tickers_for_symbols(
        self,
        symbols: list[str],
        *,
        max_age_ms: int | None = None,
        on_retired_task=None,
    ) -> dict:
        """Fetch per-symbol bookTicker quotes when bulk bookTicker fails transiently."""
        from ccxt.base.errors import InvalidNonce, NetworkError, NotSupported
        from live.market_snapshot import is_owner_directed_backoff

        if not self._supports_distinct_symbol_ticker_fallback():
            raise NotSupported("binance: single-symbol bookTicker fallback unsupported")
        ordered = list(dict.fromkeys(str(s) for s in (symbols or []) if s))
        if not ordered:
            return {}
        if len(ordered) > 25:
            raise NotSupported(
                f"binance: refusing single-symbol bookTicker fan-out for {len(ordered)} symbols"
            )
        sem = asyncio.Semaphore(4)
        tickers: dict[str, dict] = {}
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
            if abort_exc is not None or _batch_expired() or symbol not in self.markets_dict:
                return
            market_id = self.symbol_ids.get(symbol)
            if not market_id:
                return
            async with sem:
                if abort_exc is not None or _batch_expired():
                    return
                try:
                    raw = await self.cca.fapipublic_get_ticker_bookticker(
                        {"symbol": market_id}
                    )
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
                if isinstance(raw, list):
                    if len(raw) != 1:
                        return
                    raw = raw[0]
                if not isinstance(raw, dict):
                    return
                if str(raw.get("symbol") or "") != str(market_id):
                    return
                try:
                    bid = float(raw["bidPrice"])
                    ask = float(raw["askPrice"])
                except (KeyError, TypeError, ValueError, OverflowError):
                    return
                if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0 and ask > 0):
                    return
                entry = {
                    "bid": bid,
                    "ask": ask,
                    "last": 0.5 * bid + 0.5 * ask,
                    "snapshot_received_ms": received_ms,
                }
                if raw.get("time") is not None:
                    try:
                        entry["timestamp"] = int(raw["time"])
                    except (TypeError, ValueError, OverflowError):
                        pass
                tickers[symbol] = entry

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

        for sym in ordered:
            tasks.append(asyncio.create_task(_fetch_one(sym)))
        try:
            done, pending = await asyncio.wait(tasks, timeout=batch_timeout_s)
            completed_tickers = dict(tickers)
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
            raise ExceptionGroup("binance: concurrent fallback ticker failures", failures)
        if not completed_tickers and first_transient is not None:
            raise first_transient
        if not completed_tickers and timed_out:
            raise TimeoutError("binance: single-symbol bookTicker fallback batch timed out")
        return completed_tickers

    async def fetch_pnls(
        self,
        start_time: int = None,
        end_time: int = None,
        limit: int = None,
    ):
        pnls = await self.fetch_pnls_sub(start_time, end_time, limit)
        symbols = sorted(set(self.positions) | set([x["symbol"] for x in pnls]))
        tasks = {}
        for symbol in symbols:
            tasks[symbol] = asyncio.create_task(
                self.fetch_fills_sub(symbol, start_time, end_time, limit)
            )
        fills = {}
        for symbol in tasks:
            fills[symbol] = await tasks[symbol]
        fills = flatten(fills.values())
        if start_time:
            pnls = [x for x in pnls if x["timestamp"] >= start_time]
            fills = [x for x in fills if x["timestamp"] >= start_time]
        unified = {x["id"]: x for x in pnls}
        for x in fills:
            if x["id"] in unified:
                unified[x["id"]].update(x)
            else:
                unified[x["id"]] = x
        result = []
        for x in sorted(unified.values(), key=lambda x: x["timestamp"]):
            if "position_side" not in x:
                logging.info(f"debug: pnl without corresponding fill {x}")
                x["position_side"] = "unknown"
            result.append(x)
        return result

    async def fetch_pnls_sub(
        self,
        start_time: int = None,
        end_time: int = None,
        limit: int = None,
    ):
        # binance needs symbol specified for fetch fills
        # but can fetch pnls for all symbols
        # fetch fills for all symbols with pos
        # fetch pnls for all symbols
        # binance returns at most 7 days worth of pnls per fetch unless both start_time and end_time are given
        if limit is None:
            limit = 1000
        else:
            limit = min(limit, 1000)
        if end_time is None:
            if start_time is None:
                return await self.fetch_pnl(limit=limit)
            end_time = self.get_exchange_time() + 1000 * 60 * 60
        all_fetched = {}
        week = 1000 * 60 * 60 * 24 * 7
        while True:
            fetched = await self.fetch_pnl(start_time, end_time, limit)
            if fetched == []:
                break
            if fetched[0]["tradeId"] in all_fetched and fetched[-1]["tradeId"] in all_fetched:
                break
            for elm in fetched:
                all_fetched[elm["tradeId"]] = elm
            if len(fetched) < limit:
                if start_time:
                    if end_time:
                        if end_time - start_time < week:
                            break
                    else:
                        if self.get_exchange_time() - start_time < week:
                            break
            logging.info(
                f"fetched {len(fetched)} pnls from {ts_to_date(fetched[0]['timestamp'])[:19]} until {ts_to_date(fetched[-1]['timestamp'])[:19]}"
            )
            start_time = fetched[-1]["timestamp"]
        return sorted(all_fetched.values(), key=lambda x: x["timestamp"])

    async def gather_fill_events(self, start_time=None, end_time=None, limit=None):
        """Return canonical fill events for Binance."""
        events = []
        fills = await self.fetch_pnls(start_time=start_time, end_time=end_time, limit=limit)
        for fill in fills:
            events.append(
                {
                    "id": fill.get("id") or fill.get("tradeId"),
                    "timestamp": fill.get("timestamp"),
                    "symbol": fill.get("symbol"),
                    "side": fill.get("side"),
                    "position_side": fill.get("position_side", fill.get("pside")),
                    "qty": fill.get("qty") or fill.get("amount"),
                    "price": fill.get("price"),
                    "pnl": fill.get("pnl"),
                    "fee": fill.get("fee"),
                    "info": fill.get("info"),
                }
            )
        return events

    async def fetch_fills_sub(self, symbol, start_time=None, end_time=None, limit=None):
        if symbol not in self.markets_dict:
            return []
        # limit is max 1000
        # fetches at most 7 days worth
        max_limit = 1000
        limit = min(max_limit, limit) if limit else max_limit
        if start_time is None and end_time is None:
            fills = await self.cca.fetch_my_trades(symbol, limit=limit)
            all_fills = {x["id"]: x for x in fills}
        elif start_time is None:
            fills = await self.cca.fetch_my_trades(
                symbol, limit=limit, params={"endTime": int(end_time)}
            )
            all_fills = {x["id"]: x for x in fills}
        else:
            if end_time is None:
                end_time = self.get_exchange_time() + 1000 * 60 * 60
            all_fills = {}
            week = 1000 * 60 * 60 * 24 * 7.0
            start_time_sub = start_time
            while True:
                param_start_time = int(min(start_time_sub, self.get_exchange_time() - 1000 * 60))
                param_end_time = max(
                    param_start_time, int(min(end_time, start_time_sub + week * 0.999))
                )
                fills = await self.cca.fetch_my_trades(
                    symbol,
                    limit=limit,
                    params={
                        "startTime": param_start_time,
                        "endTime": param_end_time,
                    },
                )
                if not fills:
                    if end_time - start_time_sub < week * 0.9:
                        self.debug_print("debug fetch_fills_sub a", symbol)
                        break
                    else:
                        logging.info(
                            f"fetched 0 fills for {symbol} between {ts_to_date(start_time_sub)[:19]} and {ts_to_date(end_time)[:19]}"
                        )
                        start_time_sub += week
                        continue
                if fills[0]["id"] in all_fills and fills[-1]["id"] in all_fills:
                    if end_time - start_time_sub < week * 0.9:
                        self.debug_print("debug fetch_fills_sub b", symbol)
                        break
                    else:
                        logging.info(
                            f"fetched 0 new fills for {symbol} between {ts_to_date(start_time_sub)[:19]} and {ts_to_date(end_time)[:19]}"
                        )
                        start_time_sub += week
                        continue
                else:
                    for x in fills:
                        all_fills[x["id"]] = x
                if end_time - start_time_sub < week * 0.9 and len(fills) < limit:
                    self.debug_print("debug fetch_fills_sub c", symbol)
                    break
                start_time_sub = fills[-1]["timestamp"]
                logging.info(
                    f"fetched {len(fills)} fill{'s' if len(fills) > 1 else ''} for {symbol} {ts_to_date(fills[0]['timestamp'])[:19]}"
                )
        all_fills = sorted(all_fills.values(), key=lambda x: x["timestamp"])
        for i in range(len(all_fills)):
            all_fills[i]["pnl"] = float(all_fills[i]["info"]["realizedPnl"])
            all_fills[i]["position_side"] = all_fills[i]["info"]["positionSide"].lower()
        return all_fills

    async def fetch_pnl(
        self,
        start_time: int = None,
        end_time: int = None,
        limit: int = None,
    ):
        # will fetch from start_time until end_time, earliest first
        # if start_time is None and end_time is None, will only fetch for last 7 days
        # if end_time is None, will fetch for more than 7 days
        # if start_time is None, will only fetch for last 7 days
        max_limit = 1000
        if limit is None:
            limit = max_limit
        params = {"incomeType": "REALIZED_PNL", "limit": min(max_limit, limit)}
        if start_time is not None:
            params["startTime"] = int(start_time)
        if end_time is not None:
            params["endTime"] = int(end_time)
        fetched = await self.cca.fapiprivate_get_income(params=params)
        for i in range(len(fetched)):
            fetched[i]["symbol"] = self.get_symbol_id_inv(fetched[i]["symbol"])
            fetched[i]["pnl"] = float(fetched[i]["income"])
            fetched[i]["timestamp"] = float(fetched[i]["time"])
            fetched[i]["id"] = fetched[i]["tradeId"]
        return sorted(fetched, key=lambda x: x["timestamp"])

    def _build_order_params(self, order: dict) -> dict:
        order_type = order.get("type", "limit")
        params = {
            "positionSide": order["position_side"].upper(),
            "newClientOrderId": order["custom_id"],
        }
        if order_type == "limit":
            tif = require_live_value(self.config, "time_in_force")
            params["timeInForce"] = "GTX" if tif == "post_only" else "GTC"
        return params

    async def update_exchange_config_by_symbols(self, symbols):
        for symbol in symbols:
            margin_mode = self._get_margin_mode_for_symbol(symbol)
            leverage = self._calc_leverage_for_symbol(symbol)
            log_symbol = symbol_to_coin(symbol, verbose=False) or symbol
            try:
                margin = await self.cca.set_margin_mode(margin_mode, symbol=symbol)
                margin_result = format_exchange_config_response(margin)
            except MarginModeAlreadySet:
                margin_result = "ok (unchanged)"
                logging.debug(
                    "[config] %s margin mode unchanged | error_type=MarginModeAlreadySet",
                    log_symbol,
                )
            except Exception as e:
                logging.error(
                    "[config] %s %s-margin update failed | %s",
                    log_symbol,
                    margin_mode,
                    self._format_exchange_config_error(e),
                )
                raise
            try:
                response = await self.cca.set_leverage(leverage, symbol=symbol)
            except Exception as e:
                logging.error(
                    "[config] %s leverage update failed | %s",
                    log_symbol,
                    self._format_exchange_config_error(e),
                )
                raise
            logging.info(
                "%s: %s margin=%s",
                log_symbol,
                format_exchange_config_response(response),
                margin_result,
            )

    async def _prepare_protective_account(self):
        current = await self.cca.fetch_position_mode()
        if current.get("hedged") is not True:
            raise RuntimeError("Binance protective startup requires existing hedge position mode")

    async def update_exchange_config(self):
        try:
            res = await self.cca.set_position_mode(True)
            logging.debug(
                "[config] set hedge mode response: %s", format_exchange_config_response(res)
            )
        except Exception as e:
            if '"code":-4059' in str(e):
                logging.debug("[config] hedge mode unchanged | code=-4059")
            else:
                logging.error(
                    "[config] hedge mode update failed | %s",
                    self._format_exchange_config_error(e),
                )
                raise

    def format_custom_id_single(self, order_type_id: int) -> str:
        formatted = super().format_custom_id_single(order_type_id)
        return ("x-" + self.broker_code + formatted)[: self.custom_id_max_length]
