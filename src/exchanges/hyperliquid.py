import asyncio
import json
import math
import random
import re
import time
from copy import deepcopy
from urllib.parse import urlsplit

import ccxt.pro as ccxt_pro
import ccxt.async_support as ccxt_async
import passivbot_rust as pbr
from ccxt.base.errors import RateLimitExceeded

from exchanges.ccxt_bot import CCXTBot, format_exchange_config_response
from live.balance_composition import (
    malformed_balance_composition,
    normalize_hyperliquid_unified_balance_composition,
)
from passivbot import logging
from live import hsl_live
from live.diagnostic_safety import bounded_exception_type
from live.event_bus import (
    ReasonCodes,
    format_market_quote_diagnostic_console,
    format_min_cost_attribution_console,
)
from live.event_emitters import current_live_event_cycle_id
from live.state_refresh import AuthoritativeSurfaceUnavailable
from passivbot_exceptions import FatalBotException
from utils import MarketIdentifierResolutionError, symbol_to_coin, ts_to_date, utc_ms
from config.access import require_live_value
from pure_funcs import calc_hash
from procedures import assert_correct_ccxt_version

round_ = pbr.round_
round_dynamic = pbr.round_dynamic
round_dynamic_up = pbr.round_dynamic_up
round_dynamic_dn = pbr.round_dynamic_dn


def hyperliquid_executable_price(
    price, side, *, decimal_places, significant_figures, price_step
):
    """Round a limit to the price Hyperliquid will accept.

    Sells round up and buys round down on the significant-figure ladder, then
    to the price step. The same price is used for realized-close allocation.
    """
    decimals = round(price, decimal_places)
    if side == "sell":
        rounded = round_dynamic_up(decimals, significant_figures)
    elif side == "buy":
        rounded = round_dynamic_dn(decimals, significant_figures)
    else:
        rounded = round_dynamic(decimals, significant_figures)
    return round_(rounded, price_step)

assert_correct_ccxt_version(ccxt=ccxt_async)

# Hyperliquid reports USDC wallet totals with up to 8 decimals and perp uPNL with
# fewer. The derived balance is therefore an exact decimal at this precision.
_HL_BALANCE_DECIMALS = 8

# Hyperliquid /exchange actions that are CCXT preflight/account-setup calls rather
# than order mutations. Unknown /exchange actions fail safe to write=True.
_HL_NON_ORDER_EXCHANGE_ACTION_TYPES = frozenset({"approveBuilderFee", "setReferrer"})
_HL_DIAGNOSTIC_SYMBOL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}")


def _hl_safe_diagnostic_symbol(symbol: object) -> str | None:
    if not isinstance(symbol, str):
        return None
    cleaned = symbol.strip()
    if "://" in cleaned or not _HL_DIAGNOSTIC_SYMBOL_RE.fullmatch(cleaned):
        return None
    return cleaned


def _hl_structured_console_available(bot: object, emitter_attr: str) -> bool:
    if bot is None:
        return False
    pipeline = getattr(bot, "_live_event_pipeline", None)
    return bool(
        callable(getattr(bot, emitter_attr, None))
        and getattr(bot, "live_event_console_enabled", False)
        and callable(getattr(pipeline, "emit", None))
        and getattr(pipeline, "console_sink", None) is not None
    )


class _OptionalBotMethod:
    """Bind instance as ``bot`` while keeping ``Class.method(...)`` callable statically."""

    def __init__(self, func):
        self._func = func

    def __get__(self, instance, owner=None):
        if instance is None:
            return self._func

        def _bound(*args, **kwargs):
            kwargs.setdefault("bot", instance)
            return self._func(*args, **kwargs)

        return _bound


class HyperliquidBot(CCXTBot):
    supports_close_lookup_by_client_id = True

    # HIP-3 stock perps have a max leverage of 10x
    HIP3_MAX_LEVERAGE = 10
    # HIP-3 symbols use "xyz:" prefix (TradeXYZ builder)
    HIP3_PREFIX = "xyz:"
    HIP3_ALT_PREFIXES = ("XYZ-", "XYZ:")
    HIP3_ISOLATED_SUPPORTED = False
    # Full HIP-3 dex sweeps are safety sweeps. Startup and unknown-dex WS events still force
    # immediate full coverage, but steady-state refreshes should prefer active dexes.
    HIP3_FULL_DEX_SWEEP_INTERVAL_MS = 30 * 60_000
    ORDER_WS_CREATE_ACK_GRACE_SECONDS = 1.0
    ORDER_WS_SUBMITTED_LOOKBACK_MS = 5_000
    ORDER_WS_OPEN_SNAPSHOT_SEMANTICS_TTL_MS = 5 * 60_000

    def __init__(self, config: dict):
        super().__init__(config)
        self.quote = "USDC"
        self.hedge_mode = False
        self.significant_digits = {}
        self._hl_live_margin_modes = {}
        self._hl_force_full_dex_sweep_surfaces = set()
        self._hl_last_full_dex_sweep_ms_by_surface = {}
        self._hl_last_dex_scope_by_surface = {}
        if "is_vault" not in self.user_info or self.user_info["is_vault"] == "":
            logging.info(
                f"parameter 'is_vault' missing from api-keys.json for user {self.user}. Setting to false"
            )
            self.user_info["is_vault"] = False
        self.max_n_concurrent_ohlcvs_1m_updates = 2
        self.custom_id_max_length = 34
        self._hl_fetch_lock = asyncio.Lock()
        self._hl_cache_generation = 0
        self._hl_user_abstraction = "unknown"
        self._hl_unified_enabled = False

    def _hl_state_fetch_concurrency(self) -> int:
        """Bound internal Hyperliquid account-state fanout to avoid rate-limit spikes."""
        return 4

    async def _hl_gather_limited(self, coros: list):
        """Run coroutines with bounded concurrency, preserving input order."""
        if not coros:
            return []
        semaphore = asyncio.Semaphore(max(1, int(self._hl_state_fetch_concurrency())))

        async def _run(coro):
            async with semaphore:
                return await coro

        return await asyncio.gather(*[_run(coro) for coro in coros])

    def _log_hl_fetch_breakdown(
        self,
        label: str,
        *,
        wall_ms: int,
        timings_ms: dict[str, int],
        extra_parts: list[str] | None = None,
    ) -> None:
        """Emit throttled INFO diagnostics for slow Hyperliquid account-state fetches."""
        if wall_ms < 5_000:
            return
        now_ms = utc_ms()
        if not hasattr(self, "_hl_fetch_breakdown_last_log_ms"):
            self._hl_fetch_breakdown_last_log_ms = {}
        last_ms = int(self._hl_fetch_breakdown_last_log_ms.get(label, 0) or 0)
        if now_ms - last_ms < 30_000:
            return
        self._hl_fetch_breakdown_last_log_ms[label] = now_ms
        parts = list(extra_parts or [])
        parts.extend(f"{key}={int(timings_ms[key])}ms" for key in sorted(timings_ms))
        log_level = logging.INFO if wall_ms >= 10_000 else logging.DEBUG
        logging.log(
            log_level,
            "[state] hyperliquid %s timings | wall=%dms | %s",
            label,
            wall_ms,
            " ".join(parts),
        )

    def _hl_info_url(self) -> str:
        """Derive the Hyperliquid /info endpoint from the CCXT session URL config."""
        base = self.cca.urls.get("api", {}).get("public", "https://api.hyperliquid.xyz")
        hostname = getattr(self.cca, "hostname", "hyperliquid.xyz")
        return base.replace("{hostname}", hostname).rstrip("/") + "/info"

    def _normalize_hl_user_abstraction(self, raw) -> str:
        """Normalize Hyperliquid userAbstraction response into a stable string."""
        if raw is None:
            return "unknown"
        text = str(raw).strip()
        if len(text) >= 2 and text[0] == text[-1] == '"':
            text = text[1:-1]
        return text or "unknown"

    def _hl_abstraction_is_unified_like(self, abstraction: str) -> bool:
        """Return True for Hyperliquid account modes with shared collateral semantics."""
        return str(abstraction) in {"unifiedAccount", "portfolioMargin"}

    async def fetch_user_abstraction_state(self) -> str:
        """Fetch and cache the Hyperliquid account abstraction mode."""
        wallet_address = str(self.user_info.get("wallet_address") or "")
        if not wallet_address:
            raise ValueError(
                f"user {self.user!r} missing wallet_address for Hyperliquid abstraction"
            )
        raw = await self.cca.publicPostInfo(
            {"type": "userAbstraction", "user": wallet_address}
        )
        abstraction = self._normalize_hl_user_abstraction(raw)
        self._hl_user_abstraction = abstraction
        self._hl_unified_enabled = self._hl_abstraction_is_unified_like(abstraction)
        if hasattr(self, "cca") and getattr(self, "cca", None) is not None:
            self.cca.options["enableUnifiedMargin"] = bool(self._hl_unified_enabled)
        if hasattr(self, "ccp") and getattr(self, "ccp", None) is not None:
            self.ccp.options["enableUnifiedMargin"] = bool(self._hl_unified_enabled)
        return abstraction

    async def refresh_and_log_user_abstraction_state(self) -> str:
        """Refresh Hyperliquid account abstraction mode and log first sighting or changes."""
        abstraction = await self.fetch_user_abstraction_state()
        previous = getattr(self, "_hl_last_logged_user_abstraction", None)
        if previous is None:
            logging.info(
                "[account] Hyperliquid abstraction=%s | unified=%s",
                abstraction,
                "yes" if self._hl_abstraction_is_unified_like(abstraction) else "no",
            )
        elif previous != abstraction:
            logging.warning(
                "[account] Hyperliquid abstraction changed %s -> %s | unified=%s",
                previous,
                abstraction,
                "yes" if self._hl_abstraction_is_unified_like(abstraction) else "no",
            )
        self._hl_last_logged_user_abstraction = abstraction
        return abstraction

    def create_ccxt_sessions(self):
        creds = {
            "walletAddress": self.user_info["wallet_address"],
            "privateKey": self.user_info["private_key"],
        }
        # Configure fetchMarkets to include HIP-3 stock perps from TradeXYZ
        fetch_markets_config = {
            "types": ["swap", "hip3"],  # Include HIP-3 markets
            "hip3": {
                "dex": ["xyz"],  # TradeXYZ DEX for stock perps (TSLA, NVDA, etc.)
            },
        }
        if self.ws_enabled:
            self.ccp = getattr(ccxt_pro, self.exchange)(creds)
            self.ccp.options.update(self._build_ccxt_options())
            self.ccp.options["defaultType"] = "swap"
            self.ccp.options["fetchMarkets"] = fetch_markets_config
            self._apply_endpoint_override(self.ccp)
        elif self.endpoint_override:
            logging.info(
                "Skipping Hyperliquid websocket session due to custom endpoint override."
            )
        self.cca = getattr(ccxt_async, self.exchange)(creds)
        self.cca.options.update(self._build_ccxt_options())
        self.cca.options["defaultType"] = "swap"
        self.cca.options["fetchMarkets"] = fetch_markets_config
        self._apply_endpoint_override(self.cca)

    def _is_transport_write_request(
        self, *, url=None, method="GET", headers=None, body=None
    ) -> bool:
        """Classify whether a Hyperliquid HTTP request is an order-mutating write.

        Hyperliquid routes read-only /info queries and CCXT preflight /exchange
        actions (approveBuilderFee, setReferrer) over POST. Only order-mutating
        /exchange actions—and any unknown or unparseable POSTs (fail-safe)—count
        as transport writes for submission/admission bookkeeping.
        """
        if str(method or "GET").upper() == "GET":
            return False
        try:
            path = urlsplit(str(url or "")).path.rstrip("/").lower()
        except ValueError:
            return True
        endpoint = path.rsplit("/", 1)[-1] if path else ""
        if endpoint == "info":
            return False
        if endpoint == "exchange":
            if isinstance(body, dict):
                payload = body
            elif isinstance(body, (str, bytes, bytearray)):
                try:
                    payload = json.loads(body)
                except (ValueError, TypeError):
                    return True
            else:
                return True
            if not isinstance(payload, dict):
                return True
            action = payload.get("action")
            if not isinstance(action, dict):
                return True
            action_type = action.get("type")
            if (
                isinstance(action_type, str)
                and action_type in _HL_NON_ORDER_EXCHANGE_ACTION_TYPES
            ):
                return False
            return True
        return True

    def set_market_specific_settings(self):
        super().set_market_specific_settings()
        isolated_count = 0
        for symbol in self.markets_dict:
            elm = self.markets_dict[symbol]
            self.symbol_ids[symbol] = elm["id"]
            self.min_costs[symbol] = (
                10.0
                if elm["limits"]["cost"]["min"] is None
                else elm["limits"]["cost"]["min"]
            )
            self.min_costs[symbol] = pbr.round_(self.min_costs[symbol] * 1.01, 0.01)
            self.qty_steps[symbol] = elm["precision"]["amount"]
            self.min_qtys[symbol] = (
                self.qty_steps[symbol]
                if elm["limits"]["amount"]["min"] is None
                else elm["limits"]["amount"]["min"]
            )
            self.price_steps[symbol] = elm["precision"]["price"]
            self.c_mults[symbol] = elm["contractSize"]

            # For isolated-only markets (HIP-3), cap at 10x leverage
            if self._requires_isolated_margin(symbol):
                isolated_count += 1
                self.max_leverage[symbol] = min(
                    self.HIP3_MAX_LEVERAGE,
                    (
                        int(elm["info"]["maxLeverage"])
                        if "maxLeverage" in elm["info"]
                        else self.HIP3_MAX_LEVERAGE
                    ),
                )
            else:
                self.max_leverage[symbol] = (
                    int(elm["info"]["maxLeverage"])
                    if "maxLeverage" in elm["info"]
                    else 0
                )
        self.n_decimal_places = 6
        self.n_significant_figures = 5
        if isolated_count:
            logging.debug(
                f"Detected {isolated_count} isolated-margin-only symbols (HIP-3/stock perps)"
            )

    def _hip3_margin_metadata(self, symbol: str) -> dict:
        market = getattr(self, "markets_dict", {}).get(symbol, {})
        info = market.get("info", {})
        margin_modes = market.get("marginModes", {})
        raw_mode = str(info.get("marginMode") or "").strip()
        raw_mode_l = raw_mode.lower()
        only_isolated = bool(info.get("onlyIsolated") or info.get("isolatedOnly"))
        cross_capable = not only_isolated and raw_mode_l not in {
            "strictisolated",
            "nocross",
        }
        if isinstance(margin_modes, dict) and margin_modes.get("cross") is False:
            cross_capable = False
        return {
            "cross_capable": cross_capable,
            "only_isolated": only_isolated,
        }

    def _effective_position_price_tick(
        self,
        symbol: str,
        price: float,
        comparison_price: float | None = None,
    ) -> float:
        """Account for Hyperliquid's decimal and significant-digit price ladder."""
        static_step = super()._effective_position_price_tick(
            symbol, price, comparison_price
        )
        prices = [abs(float(price))]
        if comparison_price is not None:
            prices.append(abs(float(comparison_price)))
        positive_prices = [
            candidate
            for candidate in prices
            if math.isfinite(candidate) and candidate > 0.0
        ]
        if not positive_prices:
            return static_step
        # The significant-digit ladder changes spacing at powers of ten. The
        # lower endpoint determines the interval crossing that boundary.
        ladder_price = min(positive_prices)
        decimal_places = max(0, int(getattr(self, "n_decimal_places", 6) or 6))
        significant_figures = max(
            1, int(getattr(self, "n_significant_figures", 5) or 5)
        )
        decimal_step = 10.0 ** (-decimal_places)
        significant_step = 10.0 ** (
            math.floor(math.log10(ladder_price)) - significant_figures + 1
        )
        return max(static_step, decimal_step, significant_step)

    def _requires_isolated_margin(self, symbol: str) -> bool:
        """Check if a symbol requires isolated margin mode.

        On Hyperliquid, this includes:
        1. HIP-3 markets that are actually isolated-only by metadata
        2. Other markets with onlyIsolated=True flag

        Args:
            symbol: CCXT-style symbol (e.g., "xyz:TSLA/USDC:USDC")

        Returns:
            True if this symbol requires isolated margin mode
        """
        prefixes = (self.HIP3_PREFIX,) + tuple(self.HIP3_ALT_PREFIXES)
        base = symbol.split("/")[0] if "/" in symbol else symbol
        if (
            self._get_hl_dex_for_symbol(symbol)
            or symbol.startswith(prefixes)
            or base.startswith(prefixes)
        ):
            return not self._hip3_margin_metadata(symbol)["cross_capable"]

        # Fall back to base class check (onlyIsolated flag, etc.)
        return super()._requires_isolated_margin(symbol)

    def _record_hl_live_margin_mode(self, symbol: str, margin_mode: str | None) -> None:
        if not symbol or not margin_mode:
            return
        normalized = str(margin_mode).lower()
        if normalized in {"cross", "isolated"}:
            self._hl_live_margin_modes[symbol] = normalized

    def _get_hl_dex_for_symbol(self, symbol: str) -> str | None:
        """Return HIP-3 dex name for a symbol if available."""
        market = getattr(self, "markets_dict", {}).get(symbol, {})
        base_name = market.get("baseName") or market.get("info", {}).get("baseName", "")
        if isinstance(base_name, str) and ":" in base_name:
            dex_name = base_name.split(":", 1)[0]
            if dex_name:
                return dex_name
        return None

    def _get_hl_hip3_state_symbols(self) -> list[str]:
        """Return tracked HIP-3 symbols that need dex-scoped state queries."""
        tracked = set(getattr(self, "active_symbols", []) or [])
        tracked.update(getattr(self, "open_orders", {}).keys())
        tracked.update(getattr(self, "positions", {}).keys())
        return sorted(
            symbol
            for symbol in tracked
            if symbol in getattr(self, "markets_dict", {})
            and self._get_hl_dex_for_symbol(symbol)
        )

    def _get_hl_hip3_dex_names(self) -> list[str]:
        dexes = set()
        for symbol in getattr(self, "markets_dict", {}) or {}:
            dex_name = self._get_hl_dex_for_symbol(symbol)
            if dex_name:
                dexes.add(dex_name)
        return sorted(dexes)

    def _get_hl_active_dex_names(self) -> list[str]:
        """Return HIP-3 dexes currently relevant to tracked live state."""
        dexes = set()
        for symbol in self._get_hl_hip3_state_symbols():
            dex_name = self._get_hl_dex_for_symbol(symbol)
            if dex_name:
                dexes.add(dex_name)
        return sorted(dexes)

    def _hl_should_force_full_dex_sweep(self, surface: str) -> bool:
        """Return True when the next HIP-3 refresh for a surface should sweep every dex."""
        if bool(getattr(self, "_hl_force_full_dex_sweep", False)):
            return True
        if surface in set(
            getattr(self, "_hl_force_full_dex_sweep_surfaces", set()) or set()
        ):
            return True
        last_full_map = getattr(self, "_hl_last_full_dex_sweep_ms_by_surface", {}) or {}
        last_full = int(last_full_map.get(surface, 0) or 0)
        if last_full <= 0:
            return True
        return utc_ms() - last_full >= int(self.HIP3_FULL_DEX_SWEEP_INTERVAL_MS)

    def _hl_select_dex_names_for_state(self, surface: str) -> tuple[list[str], bool]:
        """Choose HIP-3 dexes for the next authoritative state query for one surface."""
        full_sweep = self._hl_should_force_full_dex_sweep(surface)
        dexes = (
            self._get_hl_hip3_dex_names()
            if full_sweep
            else self._get_hl_active_dex_names()
        )
        if not hasattr(self, "_hl_last_dex_scope_by_surface"):
            self._hl_last_dex_scope_by_surface = {}
        self._hl_last_dex_scope_by_surface[surface] = {
            "dexes": tuple(dexes),
            "full_sweep": bool(full_sweep),
        }
        if not dexes and full_sweep:
            if not hasattr(self, "_hl_last_full_dex_sweep_ms_by_surface"):
                self._hl_last_full_dex_sweep_ms_by_surface = {}
            if not hasattr(self, "_hl_force_full_dex_sweep_surfaces"):
                self._hl_force_full_dex_sweep_surfaces = set()
            self._hl_last_full_dex_sweep_ms_by_surface[surface] = utc_ms()
            self._hl_force_full_dex_sweep = False
            self._hl_force_full_dex_sweep_surfaces.discard(surface)
        return dexes, full_sweep

    def _hl_last_dex_scope_summary(self, surface: str) -> str:
        scope = (getattr(self, "_hl_last_dex_scope_by_surface", {}) or {}).get(
            surface
        ) or {}
        dexes = tuple(scope.get("dexes") or ())
        label = "full" if bool(scope.get("full_sweep", False)) else "active"
        return f"{surface}_scope={label} {surface}_dexes={len(dexes)}"

    def _hl_mark_dex_scope_consumed(self, surface: str, *, full_sweep: bool) -> None:
        """Update dex-sweep bookkeeping after a successful scoped/full HIP-3 query."""
        if full_sweep:
            if not hasattr(self, "_hl_last_full_dex_sweep_ms_by_surface"):
                self._hl_last_full_dex_sweep_ms_by_surface = {}
            if not hasattr(self, "_hl_force_full_dex_sweep_surfaces"):
                self._hl_force_full_dex_sweep_surfaces = set()
            self._hl_last_full_dex_sweep_ms_by_surface[surface] = utc_ms()
            self._hl_force_full_dex_sweep = False
            self._hl_force_full_dex_sweep_surfaces.discard(surface)

    def _hl_note_ws_symbols_for_dex_scope(self, upd_list: list[dict]) -> None:
        """Force a full HIP-3 sweep if WS mentions a dex outside the active tracked scope."""
        if not hasattr(self, "_hl_force_full_dex_sweep_surfaces"):
            self._hl_force_full_dex_sweep_surfaces = set()
        active_dexes = set(self._get_hl_active_dex_names())
        unknown = set()
        for order in upd_list or []:
            if not isinstance(order, dict):
                continue
            symbol = str(order.get("symbol") or "")
            dex_name = self._get_hl_dex_for_symbol(symbol)
            if dex_name and dex_name not in active_dexes:
                unknown.add(dex_name)
        if unknown:
            self._hl_force_full_dex_sweep_surfaces.update({"open_orders", "positions"})
            logging.info(
                "[ws] unknown hip3 dex activity detected | dexes=%s | forcing full hip3 sweep",
                ",".join(sorted(unknown)),
            )

    def _normalize_ccxt_position(self, position: dict) -> dict | None:
        normalized = self._normalize_position(position)
        if normalized is None:
            return None
        if normalized["size"] < 0.0:
            raise AuthoritativeSurfaceUnavailable("positions", "invalid_contracts")
        if normalized["position_side"] == "short":
            normalized["size"] = -normalized["size"]

        info = position.get("info")
        info_position = info.get("position") if isinstance(info, dict) else None
        if not isinstance(info_position, dict):
            info_position = {}
        normalized.setdefault("margin_mode", None)
        normalized["margin_used"] = float(
            position.get("initialMargin")
            or position.get("margin")
            or info_position.get("marginUsed")
            or 0.0
        )
        return normalized

    @staticmethod
    def _store_hl_position(positions: dict, position: dict) -> None:
        key = (position["symbol"], position["position_side"])
        if key in positions:
            raise AuthoritativeSurfaceUnavailable("positions", "duplicate_hyperliquid_position")
        positions[key] = position

    async def _fetch_hip3_positions(self, *, include_raw: bool = False):
        """Fetch HIP-3 positions, deferring scope consumption for combined reads."""
        positions_by_key = {}
        raw_payloads = []
        dex_names, full_sweep = self._hl_select_dex_names_for_state("positions")
        fetch_specs = [{"params": {"dex": dex_name}} for dex_name in dex_names]
        started = utc_ms()
        coros = [self.cca.fetch_positions(**fetch_spec) for fetch_spec in fetch_specs]
        fetched_batches = await self._hl_gather_limited(coros)
        wall_ms = int(max(0, utc_ms() - started))
        if fetch_specs:
            self._log_hl_fetch_breakdown(
                "hip3_positions",
                wall_ms=wall_ms,
                timings_ms={},
                extra_parts=[
                    f"dex_queries={len(fetch_specs)}",
                    f"scope={'full' if full_sweep else 'active'}",
                    f"concurrency={self._hl_state_fetch_concurrency()}",
                ],
            )
        for fetch_spec, fetched in zip(fetch_specs, fetched_batches):
            if not isinstance(fetched, list):
                raise AuthoritativeSurfaceUnavailable("positions", "invalid_payload")
            if include_raw:
                raw_payloads.append(
                    {"fetch_spec": deepcopy(fetch_spec), "response": deepcopy(fetched)}
                )
            for position in fetched:
                normalized = self._normalize_ccxt_position(position)
                if normalized is None or not self._get_hl_dex_for_symbol(normalized["symbol"]):
                    continue
                self._store_hl_position(positions_by_key, normalized)
        normalized_positions = list(positions_by_key.values())
        if include_raw:
            return raw_payloads, normalized_positions, full_sweep
        for position in normalized_positions:
            self._record_hl_live_margin_mode(position["symbol"], position["margin_mode"])
        self._hl_mark_dex_scope_consumed("positions", full_sweep=full_sweep)
        return normalized_positions

    def _filter_approved_symbols(self, pside: str, symbols: set[str]) -> set[str]:
        del pside
        return symbols

    def _hl_supports_hip3_live_trading(self) -> bool:
        return bool(getattr(self, "_hl_unified_enabled", False))

    def _assert_supported_live_state(self) -> None:
        super()._assert_supported_live_state()
        if self.HIP3_ISOLATED_SUPPORTED or self._hl_supports_hip3_live_trading():
            return
        unsupported = []
        position_symbols = set()
        open_order_symbols = set()
        isolated_only_symbols = set()
        live_isolated_symbols = set()
        approved = set()
        for syms in getattr(self, "approved_coins_minus_ignored_coins", {}).values():
            approved.update(syms)
        approved_hip3 = sorted(
            symbol for symbol in approved if self._get_hl_dex_for_symbol(symbol)
        )
        if approved_hip3:
            unsupported.append(
                "approved_coins="
                + ",".join(
                    sorted(
                        {
                            symbol.split("/")[0] if "/" in symbol else symbol
                            for symbol in approved_hip3
                        }
                    )
                )
            )
        for symbol in sorted(
            set(getattr(self, "positions", {})) | set(getattr(self, "open_orders", {}))
        ):
            if not self._get_hl_dex_for_symbol(symbol):
                continue
            has_pos = False
            pos = getattr(self, "positions", {}).get(symbol, {})
            for pside in ("long", "short"):
                if abs(float(pos.get(pside, {}).get("size", 0.0) or 0.0)) > 0.0:
                    has_pos = True
                    break
            has_orders = bool(getattr(self, "open_orders", {}).get(symbol))
            if not (has_pos or has_orders):
                continue
            if has_pos:
                position_symbols.add(symbol)
            if has_orders:
                open_order_symbols.add(symbol)
            isolated_live_mode = (
                getattr(self, "_hl_live_margin_modes", {}).get(symbol) == "isolated"
            )
            isolated_only = self._requires_isolated_margin(symbol)
            if isolated_only:
                isolated_only_symbols.add(symbol)
            if isolated_live_mode:
                live_isolated_symbols.add(symbol)
            reasons = []
            if isolated_only:
                reasons.append("isolated-only market")
            if isolated_live_mode:
                reasons.append("live isolated margin state")
            if not reasons:
                reasons.append("hip3 live state")
            state_bits = []
            if has_pos:
                state_bits.append("position")
            if has_orders:
                state_bits.append("open_orders")
            unsupported.append(
                f"{symbol_to_coin(symbol, verbose=False) or symbol} "
                f"({'/'.join(state_bits)}; {', '.join(reasons)})"
            )
        if unsupported:
            self._emit_hip3_account_mode_unsupported_event(
                account_abstraction=getattr(self, "_hl_user_abstraction", "unknown"),
                action="fatal_live_state_rejected",
                approved_symbols=approved_hip3,
                position_symbols=position_symbols,
                open_order_symbols=open_order_symbols,
                isolated_only_symbols=isolated_only_symbols,
                live_isolated_symbols=live_isolated_symbols,
            )
            raise FatalBotException(
                "Hyperliquid HIP-3/non-standard perps require unifiedAccount or portfolioMargin "
                "mode in Passivbot. "
                f"Current abstraction={getattr(self, '_hl_user_abstraction', 'unknown')}. "
                f"Unsupported HIP-3 state detected: {'; '.join(unsupported)}. "
                "Upgrade the Hyperliquid account to unifiedAccount/portfolioMargin or remove all "
                "HIP-3 symbols, positions, and open orders before running the bot."
            )

    async def watch_orders(self):
        res = None
        _ws_consecutive_rate_limits = 0
        while True:
            try:
                if self.stop_websocket:
                    break
                res = await self.ccp.watch_orders()
                _ws_consecutive_rate_limits = 0  # reset on success
                self._hl_note_ws_symbols_for_dex_scope(res)
                normalized = []
                untrusted = []
                for order in res:
                    try:
                        order["position_side"] = self.determine_pos_side(order)
                    except (KeyError, TypeError, ValueError) as exc:
                        recovered = self._hl_recover_ws_order_semantics(order)
                        if recovered is None:
                            untrusted.append((order, exc))
                            continue
                        position_side, reduce_only, semantics_source = recovered
                        order["position_side"] = position_side
                        order["reduceOnly"] = reduce_only
                        order["_pb_order_semantics_source"] = semantics_source
                        if (
                            semantics_source == "authoritative_open_order_snapshot"
                            or self._hl_ws_order_has_fill_progress(order)
                        ):
                            order["_pb_order_update_requires_authoritative_refresh"] = (
                                True
                            )
                    try:
                        order["qty"] = order["amount"]
                    except (KeyError, TypeError, ValueError) as exc:
                        untrusted.append((order, exc))
                        continue
                    normalized.append(order)
                if untrusted and self._hl_recent_create_ack_pending():
                    # Hyperliquid may publish the private WS open event before
                    # the concurrent create request returns its exchange ID.
                    # Yield briefly, then require the same exact acknowledged
                    # ID contract as every other sparse update. Shape alone is
                    # never used to attribute ownership or trading semantics.
                    await asyncio.sleep(self.ORDER_WS_CREATE_ACK_GRACE_SECONDS)
                    still_untrusted = []
                    for order, exc in untrusted:
                        recovered = self._hl_recover_ws_order_semantics(order)
                        if recovered is None:
                            still_untrusted.append((order, exc))
                            continue
                        position_side, reduce_only, semantics_source = recovered
                        order["position_side"] = position_side
                        order["reduceOnly"] = reduce_only
                        order["_pb_order_semantics_source"] = semantics_source
                        if (
                            semantics_source == "authoritative_open_order_snapshot"
                            or self._hl_ws_order_has_fill_progress(order)
                        ):
                            order["_pb_order_update_requires_authoritative_refresh"] = (
                                True
                            )
                        try:
                            order["qty"] = order["amount"]
                        except (KeyError, TypeError, ValueError) as retry_exc:
                            still_untrusted.append((order, retry_exc))
                            continue
                        normalized.append(order)
                    untrusted = still_untrusted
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
                            "_hl_untrusted_order_ws_last_warning_monotonic",
                            float("-inf"),
                        )
                    )
                    if now_monotonic - last_warning >= 60.0:
                        logging.warning(
                            "[ws] hyperliquid order updates lacked authoritative order semantics; "
                            "discarding %d rows and requesting account-state refresh | symbols=%s",
                            len(untrusted),
                            self._log_symbols(sorted(symbols), limit=8),
                        )
                        self._hl_untrusted_order_ws_last_warning_monotonic = (
                            now_monotonic
                        )
                    self._mark_account_critical_state_dirty(
                        reason="order_ws_semantics_unavailable",
                        symbols=symbols,
                        source="hyperliquid_order_ws",
                        level=logging.DEBUG,
                    )
                if normalized:
                    for order in normalized:
                        if self._hl_ws_order_has_fill_progress(order):
                            order["_pb_order_update_requires_authoritative_refresh"] = (
                                True
                            )
                    self.handle_order_update(normalized)
            except asyncio.CancelledError:
                break
            except RateLimitExceeded:
                self._health_ws_reconnects += 1
                self._health_rate_limits += 1
                _ws_consecutive_rate_limits += 1
                backoff = min(30, 2**_ws_consecutive_rate_limits) + random.uniform(0, 1)
                self._log_ws_reconnect(
                    reconnect_no=self._health_ws_reconnects,
                    retry_delay_s=backoff,
                    reason="rate_limited",
                    rate_limited=True,
                )
                await asyncio.sleep(backoff)
                logging.debug(
                    "[ws] %s: reconnecting after rate limit...", self.exchange
                )
            except Exception as e:
                self._health_ws_reconnects += 1
                _ws_consecutive_rate_limits = 0
                self._log_ws_reconnect(
                    reconnect_no=self._health_ws_reconnects,
                    retry_delay_s=1.0,
                    reason="connection_lost",
                    exc=e,
                )
                await asyncio.sleep(1)
                logging.debug("[ws] %s: reconnecting...", self.exchange)

    def _hl_recent_create_ack_pending(self) -> bool:
        """Return whether a just-submitted create may still acquire its exchange ID."""
        now_ms = (
            int(self.get_exchange_time())
            if callable(getattr(self, "get_exchange_time", None))
            else utc_ms()
        )
        return any(
            str(record.get("status") or "") == "submitted"
            and 0
            <= now_ms - int(record.get("timestamp", 0) or 0)
            <= self.ORDER_WS_SUBMITTED_LOOKBACK_MS
            for record in self._emitted_order_records()
            if isinstance(record, dict)
        )

    def _hl_acknowledged_ws_order_semantics(
        self, order: dict
    ) -> tuple[str, bool] | None:
        """Recover missing WS semantics from an exact acknowledged-order id.

        Hyperliquid websocket order updates commonly omit ``reduceOnly`` and
        client metadata.  Passivbot's acknowledged create records retain those
        semantics together with the exchange-assigned order id.  An exact id
        match is strong enough for websocket hint attribution; ambiguous,
        malformed, contradictory, or foreign updates remain untrusted and
        trigger the authoritative account-state refresh path.
        """
        if not isinstance(order, dict):
            return None
        raw_sources = self._hl_ws_order_raw_sources(order)
        exchange_ids = self._hl_ws_order_exchange_ids(order, raw_sources)
        if len(exchange_ids) != 1:
            return None
        exchange_id = next(iter(exchange_ids))
        side = str(order.get("side") or "").lower()
        if not exchange_id or side not in {"buy", "sell"}:
            return None
        matches = [
            record
            for record in self._emitted_order_records()
            if str(record.get("exchange_id") or "") == exchange_id
        ]
        if len(matches) != 1:
            return None
        record = matches[0]
        client_ids = self._hl_ws_order_client_ids(order, raw_sources)
        record_client_id = str(record.get("canonical_custom_id") or "")
        if client_ids and (
            not record_client_id
            or len(client_ids) != 1
            or next(iter(client_ids)) != record_client_id
        ):
            return None
        record_side = str(record.get("side") or "").lower()
        position_side = str(record.get("position_side") or "").lower()
        reduce_only = record.get("reduce_only")
        if (
            record.get("status") != "acknowledged"
            or record_side != side
            or position_side not in {"long", "short"}
            or not isinstance(reduce_only, bool)
        ):
            return None
        action_side = self._derive_one_way_position_side(
            {"side": side, "reduceOnly": reduce_only}
        )
        if action_side != position_side:
            return None
        return self._hl_validate_recovered_ws_order_semantics(
            order,
            raw_sources=raw_sources,
            position_side=position_side,
            reduce_only=reduce_only,
        )

    def _hl_recover_ws_order_semantics(
        self, order: dict
    ) -> tuple[str, bool, str] | None:
        """Recover sparse semantics from exchange truth, then local create acknowledgement."""
        snapshot_state, recovered = self._hl_open_snapshot_ws_order_semantics_evidence(
            order
        )
        if recovered is not None:
            return (*recovered, "authoritative_open_order_snapshot")
        if snapshot_state == "invalid":
            return None
        recovered = self._hl_acknowledged_ws_order_semantics(order)
        if recovered is not None:
            return (*recovered, "acknowledged_exchange_order_id")
        return None

    @staticmethod
    def _hl_ws_order_raw_sources(order: dict) -> tuple[dict, ...]:
        """Return distinct native websocket payload wrappers for validation."""
        info = order.get("info")
        info_wrapper = info if isinstance(info, dict) else {}
        nested_order = info_wrapper.get("order")
        raw_info = nested_order if isinstance(nested_order, dict) else info_wrapper
        raw_source_candidates = (info_wrapper, raw_info)
        return tuple(
            source
            for index, source in enumerate(raw_source_candidates)
            if source
            and all(source is not prior for prior in raw_source_candidates[:index])
        )

    @staticmethod
    def _hl_ws_order_exchange_ids(
        order: dict, raw_sources: tuple[dict, ...]
    ) -> set[str]:
        exchange_id_keys = ("id", "order_id", "orderId", "orderID", "ordId", "oid")
        return {
            str(source.get(key))
            for source in (order, *raw_sources)
            for key in exchange_id_keys
            if source.get(key) not in (None, "")
        }

    def _hl_ws_order_client_ids(
        self, order: dict, raw_sources: tuple[dict, ...]
    ) -> set[str]:
        client_id_keys = (
            "custom_id",
            "customId",
            "client_order_id",
            "clientOrderId",
            "client_oid",
            "clientOid",
            "clOrdId",
            "cloid",
        )
        return {
            self._canonical_passivbot_custom_id(str(source.get(key)))
            for source in (order, *raw_sources)
            for key in client_id_keys
            if source.get(key) not in (None, "")
        }

    def _hl_open_snapshot_ws_order_semantics(
        self, order: dict
    ) -> tuple[str, bool] | None:
        """Compatibility wrapper returning only valid snapshot semantics."""
        _snapshot_state, recovered = self._hl_open_snapshot_ws_order_semantics_evidence(
            order
        )
        return recovered

    def _hl_open_snapshot_ws_order_semantics_evidence(
        self, order: dict
    ) -> tuple[str, tuple[str, bool] | None]:
        """Recover sparse WS semantics from the exact authoritative REST order.

        The in-memory ``open_orders`` view is refreshed from exchange state and
        survives no process-local provenance assumptions.  This makes recovery
        reproducible after restart while still requiring one exact exchange ID
        and rejecting ambiguous or contradictory payloads. The returned state
        distinguishes absent evidence from invalid authoritative evidence so a
        local acknowledgement can never override a snapshot contradiction.
        """
        if not isinstance(order, dict):
            return "invalid", None
        raw_sources = self._hl_ws_order_raw_sources(order)
        exchange_ids = self._hl_ws_order_exchange_ids(order, raw_sources)
        if len(exchange_ids) != 1:
            return "invalid", None
        exchange_id = next(iter(exchange_ids))
        matches = []
        for orders in (getattr(self, "open_orders", {}) or {}).values():
            if not isinstance(orders, list):
                continue
            for existing in orders:
                if not isinstance(existing, dict):
                    continue
                existing_exchange_ids = self._hl_ws_order_exchange_ids(
                    existing, self._hl_ws_order_raw_sources(existing)
                )
                if exchange_id not in existing_exchange_ids:
                    continue
                if existing_exchange_ids != {exchange_id}:
                    return "invalid", None
                matches.append(existing)
        if len(matches) > 1:
            return "invalid", None
        if len(matches) == 1:
            existing = matches[0]
            side = str(existing.get("side") or "").lower()
            position_side = str(existing.get("position_side") or "").lower()
            reduce_only = self._canonical_open_order_reduce_only(existing)
            existing_client_ids = self._hl_ws_order_client_ids(
                existing, self._hl_ws_order_raw_sources(existing)
            )
            if len(existing_client_ids) > 1:
                return "invalid", None
            client_id = next(iter(existing_client_ids), "")
        else:
            now_ms = utc_ms()
            semantics_cache = getattr(
                self, "_hl_open_order_semantics_by_exchange_id", {}
            )
            if not isinstance(semantics_cache, dict):
                semantics_cache = {}
            cutoff_ms = now_ms - self.ORDER_WS_OPEN_SNAPSHOT_SEMANTICS_TTL_MS
            semantics_cache = {
                key: value
                for key, value in semantics_cache.items()
                if isinstance(value, dict)
                and int(value.get("last_seen_ms", 0) or 0) >= cutoff_ms
            }
            self._hl_open_order_semantics_by_exchange_id = semantics_cache
            existing = semantics_cache.get(exchange_id)
            if not isinstance(existing, dict):
                return "absent", None
            side = str(existing.get("side") or "").lower()
            position_side = str(existing.get("position_side") or "").lower()
            reduce_only = existing.get("reduce_only")
            client_id = str(existing.get("client_id") or "")
        if (
            side not in {"buy", "sell"}
            or position_side not in {"long", "short"}
            or not isinstance(reduce_only, bool)
        ):
            return "invalid", None
        if str(order.get("side") or "").lower() != side:
            return "invalid", None
        websocket_client_ids = self._hl_ws_order_client_ids(order, raw_sources)
        if websocket_client_ids and (
            not client_id
            or len(websocket_client_ids) != 1
            or next(iter(websocket_client_ids)) != client_id
        ):
            return "invalid", None
        action_side = self._derive_one_way_position_side(
            {"side": side, "reduceOnly": reduce_only}
        )
        if action_side != position_side:
            return "invalid", None
        recovered = self._hl_validate_recovered_ws_order_semantics(
            order,
            raw_sources=raw_sources,
            position_side=position_side,
            reduce_only=reduce_only,
        )
        return ("valid", recovered) if recovered is not None else ("invalid", None)

    def _hl_validate_recovered_ws_order_semantics(
        self,
        order: dict,
        *,
        raw_sources: tuple[dict, ...],
        position_side: str,
        reduce_only: bool,
    ) -> tuple[str, bool] | None:
        """Reject any websocket field contradicting recovered semantics."""
        side = str(order.get("side") or "").lower()
        raw_side_values = [
            source.get("side")
            for source in raw_sources
            if source.get("side") not in (None, "")
        ]
        for raw_side_value in raw_side_values:
            raw_side = {
                "a": "sell",
                "ask": "sell",
                "b": "buy",
                "bid": "buy",
                "buy": "buy",
                "sell": "sell",
            }.get(str(raw_side_value).strip().lower())
            if raw_side is None or raw_side != side:
                return None
        raw_status_values = [
            source.get("status")
            for source in raw_sources
            if source.get("status") not in (None, "")
        ]
        for raw_status_value in raw_status_values:
            normalized_status = {
                "open": "open",
                "opened": "open",
                "resting": "open",
                "filled": "closed",
                "closed": "closed",
                "canceled": "canceled",
                "cancelled": "canceled",
                "rejected": "rejected",
                "expired": "expired",
            }.get(str(raw_status_value).strip().lower())
            top_status = {
                "open": "open",
                "opened": "open",
                "closed": "closed",
                "filled": "closed",
                "canceled": "canceled",
                "cancelled": "canceled",
                "rejected": "rejected",
                "expired": "expired",
            }.get(str(order.get("status") or "").strip().lower())
            if normalized_status is None or (
                top_status is not None and normalized_status != top_status
            ):
                return None
        explicit_position_sides = [
            value
            for source in (order, *raw_sources)
            for value in (source.get("position_side"), source.get("positionSide"))
            if value not in (None, "")
        ]
        if any(
            str(value).lower() != position_side for value in explicit_position_sides
        ):
            return None
        durable_position_side = self._durable_order_position_side(order)
        if (
            durable_position_side in {"long", "short"}
            and durable_position_side != position_side
        ):
            return None
        authoritative_reduce_sources = raw_sources if raw_sources else (order,)
        reduce_only_keys = ("reduce_only", "reduceOnly", "is_reduce_only")
        raw_has_explicit_reduce_only = False
        for source in authoritative_reduce_sources:
            for key in reduce_only_keys:
                if key not in source:
                    continue
                raw_has_explicit_reduce_only = True
                websocket_reduce_only = self._strict_order_reduce_only_response(
                    {"info": {key: source[key]}}
                )
                if (
                    not isinstance(websocket_reduce_only, bool)
                    or websocket_reduce_only != reduce_only
                ):
                    return None
        if raw_sources:
            for key in reduce_only_keys:
                if key not in order:
                    continue
                value = order[key]
                # CCXT may synthesize a unified False or None when the native
                # payload omits reduceOnly. Preserve those placeholders, but
                # never discard a supplied True or contradict native semantics.
                if value in (False, None) and not raw_has_explicit_reduce_only:
                    continue
                websocket_reduce_only = self._strict_order_reduce_only_response(
                    {"info": {key: value}}
                )
                if (
                    not isinstance(websocket_reduce_only, bool)
                    or websocket_reduce_only != reduce_only
                ):
                    return None
        return position_side, reduce_only

    def _hl_ws_order_has_fill_progress(self, order: dict) -> bool:
        """Compatibility wrapper for the shared CCXT fill-progress contract."""
        return self._ws_order_update_has_fill_progress(order)

    def determine_pos_side(self, order):
        # Hyperliquid is one-way, but current position state must never label a
        # resting order: fills may change it after placement.
        return self._normalize_one_way_position_side(order)

    def _get_position_side_for_order(self, order: dict) -> str:
        """Hook: Derive position_side from order data for Hyperliquid (one-way mode)."""
        return self.determine_pos_side(order)

    async def _do_fetch_open_orders(self, symbol: str = None):
        fetched = []
        seen_ids = set()
        query_symbols = [symbol] if symbol is not None else []
        if symbol is None:
            query_dexes, full_sweep = self._hl_select_dex_names_for_state("open_orders")
        else:
            query_dexes, full_sweep = ([], False)
        fetch_specs = []

        # Default route covers core perps; HIP-3 symbols need dex-scoped queries.
        if symbol is None or not self._get_hl_dex_for_symbol(symbol):
            fetch_specs.append(("core", {"symbol": symbol}))

        if symbol is not None and self._get_hl_dex_for_symbol(symbol):
            hip3_symbols = query_symbols
        else:
            hip3_symbols = []

        for hip3_symbol in hip3_symbols:
            fetch_specs.append((f"symbol:{hip3_symbol}", {"symbol": hip3_symbol}))

        for dex_name in query_dexes:
            fetch_specs.append((f"dex:{dex_name}", {"params": {"dex": dex_name}}))

        started = utc_ms()
        fetched_batches = await self._hl_gather_limited(
            [self.cca.fetch_open_orders(**kwargs) for _label, kwargs in fetch_specs]
        )
        wall_ms = int(max(0, utc_ms() - started))
        if fetch_specs:
            self._log_hl_fetch_breakdown(
                "open_orders",
                wall_ms=wall_ms,
                timings_ms={},
                extra_parts=[
                    f"queries={len(fetch_specs)}",
                    f"scope={'full' if full_sweep else 'active'}",
                    f"concurrency={self._hl_state_fetch_concurrency()}",
                ],
            )
        if symbol is None:
            self._hl_mark_dex_scope_consumed("open_orders", full_sweep=full_sweep)

        for (_label, _kwargs), batch in zip(fetch_specs, fetched_batches):
            for order in batch:
                if order["id"] in seen_ids:
                    continue
                seen_ids.add(order["id"])
                fetched.append(order)
        return fetched

    def _normalize_open_orders(self, fetched: list) -> list:
        for elm in fetched:
            elm["position_side"] = self.determine_pos_side(elm)
            elm["qty"] = elm["amount"]
        normalized = sorted(fetched, key=lambda x: x["timestamp"])
        self._hl_note_authoritative_open_order_semantics(normalized)
        return normalized

    def _hl_note_authoritative_open_order_semantics(self, orders: list[dict]) -> None:
        """Retain a bounded exact-ID semantic hint for terminal WS updates.

        Reconciliation may remove a canceled or filled order from ``open_orders``
        before its sparse websocket update arrives. This cache retains only
        semantics already proven by a REST open-order snapshot and is rebuilt
        after every process restart.
        """
        now_ms = utc_ms()
        cutoff_ms = now_ms - self.ORDER_WS_OPEN_SNAPSHOT_SEMANTICS_TTL_MS
        cache = getattr(self, "_hl_open_order_semantics_by_exchange_id", {})
        if not isinstance(cache, dict):
            cache = {}
        cache = {
            key: value
            for key, value in cache.items()
            if isinstance(value, dict)
            and int(value.get("last_seen_ms", 0) or 0) >= cutoff_ms
        }
        for order in orders:
            exchange_ids = self._hl_ws_order_exchange_ids(
                order, self._hl_ws_order_raw_sources(order)
            )
            if len(exchange_ids) != 1:
                for exchange_id in exchange_ids:
                    cache.pop(exchange_id, None)
                continue
            exchange_id = next(iter(exchange_ids))
            side = str(order.get("side") or "").lower()
            position_side = str(order.get("position_side") or "").lower()
            reduce_only = self._canonical_open_order_reduce_only(order)
            client_ids = self._hl_ws_order_client_ids(
                order, self._hl_ws_order_raw_sources(order)
            )
            if (
                not exchange_id
                or side not in {"buy", "sell"}
                or position_side not in {"long", "short"}
                or not isinstance(reduce_only, bool)
                or len(client_ids) > 1
            ):
                cache.pop(exchange_id, None)
                continue
            cache[exchange_id] = {
                "side": side,
                "position_side": position_side,
                "reduce_only": reduce_only,
                "client_id": next(iter(client_ids), ""),
                "last_seen_ms": now_ms,
            }
        self._hl_open_order_semantics_by_exchange_id = cache

    async def fetch_open_orders(self, symbol: str = None):
        fetched = await self._do_fetch_open_orders(symbol=symbol)
        return self._normalize_open_orders(fetched)

    def _hl_balance_payload_is_unified(self, balance_payload: dict) -> bool:
        info = (
            balance_payload.get("info", {}) if isinstance(balance_payload, dict) else {}
        )
        return isinstance(info, dict) and isinstance(info.get("balances"), list)

    def _hl_extract_unified_total(self, balance_payload: dict) -> float:
        def _validate_total(raw_total):
            total = float(raw_total)
            if not math.isfinite(total) or total < 0.0:
                raise ValueError(
                    f"unified Hyperliquid balance payload has invalid total for {self.quote}: {raw_total!r}"
                )
            return total

        total = (
            balance_payload.get("total", {})
            if isinstance(balance_payload, dict)
            else {}
        )
        if isinstance(total, dict) and total.get(self.quote) is not None:
            return _validate_total(total[self.quote])
        info = (
            balance_payload.get("info", {}) if isinstance(balance_payload, dict) else {}
        )
        balances = info.get("balances", []) if isinstance(info, dict) else []
        for row in balances or []:
            if str(row.get("coin") or "") == self.quote:
                return _validate_total(row.get("total"))
        raise KeyError(
            f"unified Hyperliquid balance payload missing total for {self.quote}"
        )

    def _normalize_balance_diagnostics(self, fetched: object) -> dict:
        """Expose only bounded totals from a proven unified balance payload."""
        return normalize_hyperliquid_unified_balance_composition(fetched)

    def _hl_position_unrealized_pnl(self, position: dict) -> float:
        """Require finite exchange-reported uPNL for unified wallet derivation."""
        raw = position.get("unrealizedPnl")
        if raw is None:
            info = position.get("info")
            nested_position = info.get("position") if isinstance(info, dict) else None
            if isinstance(nested_position, dict):
                raw = nested_position.get("unrealizedPnl")
        return self._authoritative_position_number(raw, "unrealized_pnl")

    @staticmethod
    def _hl_normalize_derived_balance(balance: float) -> float:
        """Remove binary floating-point residue from the derived balance.

        The balance is equity minus the sum of per-position uPNL, each an exchange
        decimal with at most ``_HL_BALANCE_DECIMALS`` places. Subtracting them in
        binary floating point leaves residue near one ULP, so two reads of an
        unchanged exact decimal balance can differ by about 1e-11. Exact raw-balance
        admission would treat that residue as an account change. Rounding to the
        input precision recovers the exact decimal; it never moves a value by more
        than half of the smallest unit the exchange reports.
        """
        return round(balance, _HL_BALANCE_DECIMALS)

    async def _fetch_positions_and_balance(self):
        timings_ms = {}
        started = utc_ms()
        balance_task = asyncio.create_task(
            self._timed_authoritative_fetch(
                "balance", self.cca.fetch_balance(), timings_ms
            )
        )
        hip3_positions_task = asyncio.create_task(
            self._timed_authoritative_fetch(
                "hip3_positions",
                self._fetch_hip3_positions(include_raw=True),
                timings_ms,
            )
        )
        speculative_core_positions_task = None
        if bool(getattr(self, "_hl_unified_enabled", False)):
            speculative_core_positions_task = asyncio.create_task(
                self._timed_authoritative_fetch(
                    "core_positions", self.cca.fetch_positions(), timings_ms
                )
            )
        try:
            info = await balance_task
            positions = {}
            raw_core_positions = None
            unified_total = None
            unified_core_upnl = 0.0
            if self._hl_balance_payload_is_unified(info):
                self._hl_balance_payload_mode = "unified_total"
                if speculative_core_positions_task is not None:
                    raw_core_positions = await speculative_core_positions_task
                else:
                    raw_core_positions = await self._timed_authoritative_fetch(
                        "core_positions", self.cca.fetch_positions(), timings_ms
                    )
                if not isinstance(raw_core_positions, list):
                    raise AuthoritativeSurfaceUnavailable("positions", "invalid_payload")
                for position in raw_core_positions:
                    normalized = self._normalize_ccxt_position(position)
                    symbol = position.get("symbol")
                    if isinstance(symbol, str) and self._get_hl_dex_for_symbol(symbol):
                        continue
                    unified_core_upnl += self._hl_position_unrealized_pnl(position)
                    if normalized is not None:
                        self._store_hl_position(positions, normalized)
                # Unified `total[USDC]` is the cross-margined account equity: it already
                # includes perp uPNL for core *and* every HIP-3 dex (all perp margin is held
                # in the unified USDC wallet). Passivbot balance is equity minus uPNL, so core
                # uPNL is captured here and HIP-3 uPNL is subtracted below once the dex-scoped
                # positions are fetched. `balance` is finalized after the HIP-3 fetch.
                unified_total = self._hl_extract_unified_total(info)
            else:
                self._hl_balance_payload_mode = "perp_account_value"
                raw_core_positions = deepcopy(info["info"].get("assetPositions", []))
                for x in raw_core_positions:
                    symbol = self.coin_to_symbol(x["position"]["coin"])
                    leverage = x["position"].get("leverage", {})
                    size = float(x["position"]["szi"])
                    elm = {
                        "symbol": symbol,
                        "position_side": ("long" if size > 0.0 else "short"),
                        "size": size,
                        "price": float(x["position"]["entryPx"]),
                        "margin_mode": (
                            str(leverage.get("type")).lower()
                            if isinstance(leverage, dict) and leverage.get("type")
                            else None
                        ),
                        "margin_used": float(x["position"].get("marginUsed") or 0.0),
                    }
                    self._store_hl_position(positions, elm)
                balance = float(info["info"]["marginSummary"]["accountValue"]) - sum(
                    [float(x["position"]["unrealizedPnl"]) for x in raw_core_positions]
                )
                if speculative_core_positions_task is not None:
                    if not speculative_core_positions_task.done():
                        speculative_core_positions_task.cancel()
                    await asyncio.gather(
                        speculative_core_positions_task, return_exceptions=True
                    )
            hip3_raw, hip3_positions, hip3_full_sweep = await hip3_positions_task
            for position in hip3_positions:
                self._store_hl_position(positions, position)
            if self._hl_balance_payload_mode == "unified_total":
                unified_hip3_upnl = 0.0
                for hip3_payload in hip3_raw or []:
                    for raw_position in hip3_payload.get("response") or []:
                        if not self._get_hl_dex_for_symbol(raw_position.get("symbol")):
                            continue
                        unified_hip3_upnl += self._hl_position_unrealized_pnl(
                            raw_position
                        )
                balance = unified_total - unified_core_upnl - unified_hip3_upnl
            balance = self._hl_normalize_derived_balance(balance)
            for position in positions.values():
                self._record_hl_live_margin_mode(position["symbol"], position["margin_mode"])
            self._hl_mark_dex_scope_consumed("positions", full_sweep=hip3_full_sweep)
            raw_snapshot = {
                "balance": deepcopy(info),
                "positions": {
                    "core": deepcopy(raw_core_positions),
                    "hip3": hip3_raw,
                },
                "balance_mode": str(getattr(self, "_hl_balance_payload_mode", "")),
            }
            wall_ms = int(max(0, utc_ms() - started))
            self._log_hl_fetch_breakdown(
                "positions_balance",
                wall_ms=wall_ms,
                timings_ms=timings_ms,
                extra_parts=[
                    f"unified={'yes' if self._hl_balance_payload_mode == 'unified_total' else 'no'}",
                    self._hl_last_dex_scope_summary("positions"),
                ],
            )
            return raw_snapshot, list(positions.values()), balance
        except Exception:
            for task in (
                speculative_core_positions_task,
                hip3_positions_task,
                balance_task,
            ):
                if task is not None and not task.done():
                    task.cancel()
            await asyncio.gather(
                *[
                    task
                    for task in (
                        speculative_core_positions_task,
                        hip3_positions_task,
                        balance_task,
                    )
                    if task is not None
                ],
                return_exceptions=True,
            )
            raise

    async def _get_positions_and_balance_cached(self, my_gen: int = 0):
        """Fetch positions+balance with dedup: concurrent callers share one API call.

        my_gen is the caller's snapshot of _hl_cache_generation taken *before*
        acquiring the lock.  If another caller completed a fetch in the
        meantime (cache_generation advanced), we return the cached result
        (or re-raise the cached exception if the fetch failed).
        """
        async with self._hl_fetch_lock:
            cached_gen = self._hl_cache_generation
            if cached_gen > my_gen and hasattr(self, "_hl_cached_result"):
                if isinstance(self._hl_cached_result, Exception):
                    raise self._hl_cached_result
                return self._hl_cached_result
            try:
                result = await self._fetch_positions_and_balance()
            except Exception as e:
                self._hl_cached_result = e
                self._hl_cache_generation = cached_gen + 1
                raise
            self._hl_cached_result = result
            self._hl_cache_generation = cached_gen + 1
            return result

    async def fetch_positions(self):
        # Snapshot generation *before* lock so each caller tracks its own view.
        my_gen = self._hl_cache_generation
        _, positions, balance = await self._get_positions_and_balance_cached(my_gen)
        self._last_hl_balance = balance
        self._hl_balance_consumed = False
        return positions

    async def capture_positions_snapshot(self) -> tuple[list, list]:
        my_gen = self._hl_cache_generation
        raw_snapshot, positions, balance = await self._get_positions_and_balance_cached(
            my_gen
        )
        self._last_hl_balance = balance
        self._hl_balance_consumed = False
        return deepcopy(raw_snapshot["positions"]), deepcopy(positions)

    async def fetch_balance(self):
        # Check if fetch_positions already got us a fresh balance
        if getattr(self, "_last_hl_balance", None) is not None and not getattr(
            self, "_hl_balance_consumed", True
        ):
            self._hl_balance_consumed = True
            return self._last_hl_balance
        # Snapshot generation *before* lock so each caller tracks its own view.
        my_gen = self._hl_cache_generation
        _, positions, balance = await self._get_positions_and_balance_cached(my_gen)
        return balance

    async def capture_balance_snapshot(self) -> tuple[dict, float]:
        my_gen = self._hl_cache_generation
        raw_snapshot, positions, balance = await self._get_positions_and_balance_cached(
            my_gen
        )
        return deepcopy(raw_snapshot["balance"]), float(balance)

    async def _capture_positions_balance_staged_snapshot(
        self,
    ) -> tuple[dict, list, float]:
        """Fetch Hyperliquid positions+balance once for staged authoritative refresh."""
        my_gen = self._hl_cache_generation
        raw_snapshot, positions, balance = await self._get_positions_and_balance_cached(
            my_gen
        )
        self._last_hl_balance = balance
        self._hl_balance_consumed = False
        return deepcopy(raw_snapshot), deepcopy(positions), float(balance)

    async def _fetch_protective_positions(self) -> list:
        """Read core and HIP-3 exposure without consuming account balance/equity."""
        tasks = [
            asyncio.create_task(self.cca.fetch_positions()),
            asyncio.create_task(self._fetch_hip3_positions()),
        ]
        try:
            core, hip3 = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        if not isinstance(core, list):
            raise AuthoritativeSurfaceUnavailable("positions", "invalid_payload")
        positions = {}
        for raw in core:
            normalized = self._normalize_ccxt_position(raw)
            if normalized is None or self._get_hl_dex_for_symbol(normalized["symbol"]):
                continue
            self._store_hl_position(positions, normalized)
        for normalized in hip3:
            self._store_hl_position(positions, normalized)
        for position in positions.values():
            self._record_hl_live_margin_mode(position["symbol"], position.get("margin_mode"))
        return list(positions.values())

    async def capture_authoritative_state_staged_snapshot(
        self, plan: set[str], timings_ms: dict[str, int]
    ) -> dict | None:
        """Fetch Hyperliquid authoritative staged surfaces using coherent account cohorts."""
        out = {"plan": set(plan), "pnls_ok": True}
        tasks = {}
        if "balance" in plan:
            tasks["positions_balance"] = asyncio.create_task(
                self._timed_authoritative_fetch(
                    "positions_balance",
                    self._capture_positions_balance_staged_snapshot(),
                    timings_ms,
                )
            )
        elif "positions" in plan:
            tasks["positions"] = asyncio.create_task(
                self._timed_authoritative_fetch(
                    "positions",
                    self._fetch_protective_positions(),
                    timings_ms,
                )
            )
        if "open_orders" in plan:
            tasks["open_orders"] = asyncio.create_task(
                self._timed_authoritative_fetch(
                    "open_orders", self.fetch_open_orders(), timings_ms
                )
            )
        if "fills" in plan:
            tasks["fills"] = asyncio.create_task(
                self._timed_authoritative_fetch(
                    "fills", self.update_pnls(source="staged_blocking"), timings_ms
                )
            )
        try:
            keys = list(tasks)
            results = await asyncio.gather(*[tasks[key] for key in keys])
        except Exception:
            for task in tasks.values():
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            raise
        for key, result in zip(keys, results):
            if key == "positions_balance":
                _raw_snapshot, positions, balance = result
                if "positions" in plan:
                    out["positions"] = positions
                if "balance" in plan:
                    out["balance"] = balance
                    try:
                        out["balance_composition"] = (
                            self._normalize_balance_diagnostics(
                                _raw_snapshot["balance"]
                            )
                        )
                    except Exception:
                        out["balance_composition"] = malformed_balance_composition(
                            source="normalizer", reason="normalizer_error"
                        )
            elif key == "positions":
                out["positions"] = result
            elif key == "open_orders":
                out["open_orders"] = result
            elif key == "fills":
                out["pnls_ok"] = result
        return out

    async def fetch_tickers(self):
        fetched = await self.cca.fetch(
            self._hl_info_url(),
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"type": "allMids"}),
        )
        tickers = {}
        for coin, price_raw in fetched.items():
            symbol = self.symbol_ids_inv.get(coin)
            if symbol is None:
                try:
                    symbol = self.coin_to_symbol(coin, verbose=False)
                except MarketIdentifierResolutionError:
                    # allMids includes spot and unloaded DEX rows outside this
                    # bot's derivatives market universe. Requested-market
                    # completeness is enforced by the snapshot caller.
                    continue
            if symbol not in self.markets_dict:
                continue
            price = float(price_raw)
            tickers[symbol] = {
                "bid": price,
                "ask": price,
                "last": price,
                "source": "hyperliquid_all_mids",
            }
        return tickers

    async def fetch_tickers_for_symbols(self, symbols: list[str]) -> dict:
        """Fetch current tickers for specific symbols, including HIP-3 markets.

        Hyperliquid's cheap allMids endpoint does not reliably expose builder
        deployed HIP-3 markets with CCXT unified symbols. For those, use the
        per-dex metaAndAssetCtxs endpoint and derive bid/ask/last from the
        current asset context.
        """
        requested = [s for s in dict.fromkeys(symbols or []) if s in self.markets_dict]
        if not requested:
            return {}
        out = {}
        vanilla_symbols = []
        hip3_by_dex = {}
        for symbol in requested:
            info = self.markets_dict.get(symbol, {}).get("info", {})
            dex = self._get_hl_dex_for_symbol(symbol)
            if dex or info.get("hip3"):
                dex = str(dex or info.get("dex") or "").strip()
                if not dex:
                    raise ValueError(
                        f"Hyperliquid HIP-3 symbol {symbol} missing dex metadata"
                    )
                hip3_by_dex.setdefault(dex, []).append(symbol)
            else:
                vanilla_symbols.append(symbol)
        if vanilla_symbols:
            bulk = await self.fetch_tickers()
            out.update(
                {symbol: bulk[symbol] for symbol in vanilla_symbols if symbol in bulk}
            )
        for dex, dex_symbols in hip3_by_dex.items():
            out.update(await self._fetch_hip3_tickers_for_symbols(dex, dex_symbols))
        return out

    async def _fetch_hip3_tickers_for_symbols(
        self, dex: str, symbols: list[str]
    ) -> dict:
        response = await self.cca.fetch(
            self._hl_info_url(),
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"type": "metaAndAssetCtxs", "dex": dex}),
        )
        if not isinstance(response, list) or len(response) < 2:
            raise ValueError(
                f"unexpected Hyperliquid HIP-3 meta response for dex={dex}"
            )
        universe = (
            response[0].get("universe", []) if isinstance(response[0], dict) else []
        )
        asset_ctxs = response[1] if isinstance(response[1], list) else []
        name_to_symbol = {}
        for symbol in symbols:
            market = self.markets_dict.get(symbol, {})
            info = market.get("info", {})
            names = set()
            for name in (info.get("name"), market.get("baseName"), market.get("base")):
                if name:
                    raw_name = str(name)
                    names.add(raw_name)
                    if ":" in raw_name:
                        names.add(raw_name.split(":", 1)[1])
                    if "-" in raw_name:
                        names.add(raw_name.split("-", 1)[1])
            for name in names:
                name_to_symbol[name] = symbol
        out = {}
        for idx, asset in enumerate(universe):
            if not isinstance(asset, dict):
                continue
            symbol = name_to_symbol.get(str(asset.get("name") or ""))
            if symbol is None:
                continue
            ctx = (
                asset_ctxs[idx]
                if idx < len(asset_ctxs) and isinstance(asset_ctxs[idx], dict)
                else {}
            )
            ticker = self._hip3_ticker_from_asset_ctx(symbol, ctx)
            if ticker is not None:
                out[symbol] = ticker
        return out

    @_OptionalBotMethod
    def _hip3_ticker_from_asset_ctx(
        symbol: str, ctx: dict, *, bot: object = None
    ) -> dict | None:
        def _parse_optional_positive(value) -> tuple[bool, float | None]:
            if value is None or (isinstance(value, str) and not value.strip()):
                return True, None
            if isinstance(value, bool):
                return False, None
            try:
                out = float(value)
            except (TypeError, ValueError):
                return False, None
            if not math.isfinite(out) or out < 0.0:
                return False, None
            return True, (out if out > 0.0 else None)

        safe_symbol = _hl_safe_diagnostic_symbol(symbol)
        display_symbol = (
            (symbol_to_coin(safe_symbol, verbose=False) or safe_symbol)
            if safe_symbol is not None
            else "unknown"
        )

        def _emit_quote_diagnostic(
            reason_code: str,
            *,
            status: str = "skipped",
            skipped_fields: list[str] | None = None,
            selected_field: str | None = None,
        ) -> None:
            emit_fn = (
                getattr(bot, "_emit_market_quote_diagnostic_event", None)
                if bot is not None
                else None
            )
            structured_console = _hl_structured_console_available(
                bot, "_emit_market_quote_diagnostic_event"
            )
            emitted = False
            if callable(emit_fn):
                try:
                    emitted = bool(
                        emit_fn(
                            symbol=safe_symbol,
                            display_symbol=display_symbol,
                            reason_code=reason_code,
                            status=status,
                            venue="hyperliquid",
                            skipped_fields=skipped_fields,
                            selected_field=selected_field,
                        )
                    )
                except Exception as exc:
                    logging.debug(
                        "[event] failed to emit Hyperliquid quote diagnostic | error_type=%s",
                        bounded_exception_type(exc),
                    )
            if not (emitted and structured_console):
                logging.debug(
                    "%s",
                    format_market_quote_diagnostic_console(
                        symbol=display_symbol,
                        status=status,
                        reason_code=reason_code,
                        venue="hyperliquid",
                        skipped_fields=skipped_fields,
                        selected_field=selected_field,
                        cycle_id=(
                            current_live_event_cycle_id(bot)
                            if bot is not None
                            else None
                        ),
                    ),
                )

        def _reject_quote(
            reason_code: str, *, skipped_fields: list[str] | None = None
        ):
            _emit_quote_diagnostic(
                reason_code,
                status="skipped",
                skipped_fields=skipped_fields,
            )
            return None

        if not isinstance(ctx, dict):
            return _reject_quote(ReasonCodes.HIP3_QUOTE_INVALID_CONTEXT)

        impact = ctx.get("impactPxs")
        bid = ask = None
        if impact is not None:
            if not isinstance(impact, list) or len(impact) not in (0, 2):
                return _reject_quote(ReasonCodes.HIP3_QUOTE_MALFORMED_IMPACT_PXS)
            if len(impact) == 2:
                ok_bid, bid = _parse_optional_positive(impact[0])
                ok_ask, ask = _parse_optional_positive(impact[1])
                if not ok_bid or not ok_ask:
                    return _reject_quote(ReasonCodes.HIP3_QUOTE_INVALID_IMPACT_PXS)
                if bid is not None and ask is not None and bid > ask:
                    return _reject_quote(ReasonCodes.HIP3_QUOTE_CROSSED_IMPACT_PXS)

        last = None
        selected_field = None
        skipped_invalid_refs: list[str] = []
        for ref_field in ("midPx", "markPx", "oraclePx"):
            ok_ref, ref_px = _parse_optional_positive(ctx.get(ref_field))
            if not ok_ref:
                skipped_invalid_refs.append(ref_field)
                continue
            if ref_px is not None:
                last = ref_px
                selected_field = ref_field
                break

        if last is None:
            if skipped_invalid_refs:
                return _reject_quote(
                    ReasonCodes.HIP3_QUOTE_INVALID_REFERENCE_PRICE,
                    skipped_fields=skipped_invalid_refs,
                )
            return _reject_quote(ReasonCodes.HIP3_QUOTE_MISSING_USABLE_PRICE)

        if skipped_invalid_refs:
            _emit_quote_diagnostic(
                ReasonCodes.HIP3_QUOTE_INVALID_REFERENCE_SKIPPED,
                status="degraded",
                skipped_fields=skipped_invalid_refs,
                selected_field=selected_field,
            )

        bid_from_fallback = bid is None
        ask_from_fallback = ask is None
        source = "hyperliquid_hip3_asset_ctx"
        if bid_from_fallback:
            bid = last
            source = "hyperliquid_hip3_mid_fallback"
        if ask_from_fallback:
            ask = last
            source = "hyperliquid_hip3_mid_fallback"
        if bid is None or ask is None:
            return _reject_quote(ReasonCodes.HIP3_QUOTE_MISSING_USABLE_PRICE)
        if bid > ask:
            if bid_from_fallback and not ask_from_fallback:
                bid = ask
            elif ask_from_fallback and not bid_from_fallback:
                ask = bid
            else:
                return _reject_quote(ReasonCodes.HIP3_QUOTE_CROSSED_IMPACT_PXS)
        return {"bid": bid, "ask": ask, "last": last, "source": source}

    async def fetch_ohlcv(self, symbol: str, timeframe="1m"):
        # intervals: 1,3,5,15,30,60,120,240,360,720,D,M,W
        # fetches latest ohlcvs
        str2int = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 60 * 4}
        n_candles = 480
        since = int(utc_ms() - 1000 * 60 * str2int[timeframe] * n_candles)
        return await self.cca.fetch_ohlcv(symbol, timeframe=timeframe, since=since)

    async def fetch_ohlcvs_1m(self, symbol: str, since: float = None, limit=None):
        n_candles_limit = 5000 if limit is None else limit
        result = await self.cca.fetch_ohlcv(
            symbol,
            timeframe="1m",
            limit=n_candles_limit,
            since=int(self.get_exchange_time() - 1000 * 60 * n_candles_limit * 0.95),
        )
        return result

    async def fetch_pnls(
        self,
        start_time: int = None,
        end_time: int = None,
        limit=None,
    ):
        # hyperliquid fetches from past to future
        if limit is None:
            limit = 2000
        if start_time is None:
            # hyperliquid returns latest trades if no time frame is passed
            return await self.fetch_pnl(limit=limit)
        all_fetched = {}
        prev_hash = ""
        while True:
            fetched = await self.fetch_pnl(start_time=start_time, limit=limit)
            if fetched == []:
                break
            for elm in fetched:
                all_fetched[elm["id"]] = elm
            if len(fetched) < limit:
                break
            if end_time and fetched[-1]["timestamp"] >= end_time:
                break
            new_hash = calc_hash(fetched)
            if prev_hash == new_hash:
                logging.debug(f"pnls hash unchanged: {prev_hash}")
                break
            prev_hash = new_hash
            logging.info(
                f"debug fetching pnls {ts_to_date(fetched[-1]['timestamp'])} len {len(fetched)}"
            )
            start_time = fetched[-1]["timestamp"] - 1000
            limit = 2000
        return sorted(all_fetched.values(), key=lambda x: x["timestamp"])

    async def gather_fill_events(self, start_time=None, end_time=None, limit=None):
        """Return canonical fill events for Hyperliquid (draft placeholder)."""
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
        limit=None,
    ):
        if start_time is None:
            fetched = await self.cca.fetch_my_trades(limit=limit)
        else:
            fetched = await self.cca.fetch_my_trades(
                since=max(1, int(start_time)), limit=limit
            )
        for elm in fetched:
            elm["pnl"] = float(elm["info"]["closedPnl"])
            elm["position_side"] = (
                "long" if "long" in elm["info"]["dir"].lower() else "short"
            )
        return sorted(fetched, key=lambda x: x["timestamp"])

    @hsl_live.connector_write("cancel")
    async def execute_cancellation(self, order: dict) -> dict:
        """Hyperliquid: Cancel order with vault support."""
        params = (
            {"vaultAddress": self.user_info["wallet_address"]}
            if self.user_info["is_vault"]
            else {}
        )

        def _is_already_gone(payload) -> bool:
            try:
                text = str(payload)
            except Exception:
                text = ""
            text_l = text.lower()
            if (
                "order was never placed" in text_l
                or "already canceled" in text_l
                or "already cancelled" in text_l
            ):
                return True
            return False

        try:
            self._emit_execution_connector_call_started_event(
                order=order,
                action="cancel",
                connector_route="hyperliquid",
            )
            res = await self.cca.cancel_order(
                order["id"], symbol=order["symbol"], params=params
            )
            # Sometimes hyperliquid returns an "ok" wrapper with an embedded error; treat as non-fatal.
            if _is_already_gone(res):
                logging.info(
                    "Order already canceled/filled on exchange; treating as success."
                )
                return {
                    "status": "success",
                    "_passivbot_cancel_requires_full_authoritative_confirmation": True,
                }
            return res
        except Exception as e:
            if _is_already_gone(e):
                logging.info(
                    "Order already canceled/filled on exchange; treating as success."
                )
                return {
                    "status": "success",
                    "_passivbot_cancel_requires_full_authoritative_confirmation": True,
                }
            raise

    def did_cancel_order(self, executed, order=None) -> bool:
        if isinstance(executed, list) and len(executed) == 1:
            return self.did_cancel_order(executed[0], order)
        try:
            return "status" in executed and executed["status"] == "success"
        except (TypeError, KeyError):
            return False

    def _build_order_params(self, order: dict) -> dict:
        params = {
            "reduceOnly": order["reduce_only"],
        }
        if order.get("type", "limit") == "limit":
            params["timeInForce"] = (
                "Alo"
                if require_live_value(self.config, "time_in_force") == "post_only"
                else "Gtc"
            )
        params["clientOrderId"] = order["custom_id"]
        if self.user_info["is_vault"]:
            params["vaultAddress"] = self.user_info["wallet_address"]
        return params

    async def execute_order(self, order: dict) -> dict:
        """Hyperliquid: Execute order with min_cost auto-adjustment on specific errors."""
        try:
            return await super().execute_order(order)
        except Exception as e:
            # Adjust the next plan while preserving this submission's failure.
            try:
                self.adjust_min_cost_on_error(e, order)
            except Exception as adjustment_error:
                logging.error(
                    "[order] minimum-cost adjustment failed | error_type=%s",
                    bounded_exception_type(adjustment_error),
                )
            raise

    async def _execute_order_and_record_ack(self, order: dict) -> dict:
        """Publish each create acknowledgement before sibling batch tasks finish."""
        executed = await self.execute_order(order)
        if self.did_create_order(executed):
            acknowledged = dict(executed)
            for key, value in order.items():
                if acknowledged.get(key) is None:
                    acknowledged[key] = value
            self._record_emitted_order_custom_id(acknowledged)
        return executed

    async def execute_orders(self, orders: [dict]) -> [dict]:
        return await self.execute_multiple(orders, "_execute_order_and_record_ack")

    def did_create_order(self, executed) -> bool:
        did_create = super().did_create_order(executed)
        try:
            return did_create and (
                "info" in executed
                and ("filled" in executed["info"] or "resting" in executed["info"])
            )
        except (TypeError, KeyError):
            return False

    def adjust_min_cost_on_error(self, error, order=None):
        def _parse_base_id(mkt):
            info = (mkt.get("info") if isinstance(mkt, dict) else None) or {}
            base_id = info.get("baseId") if isinstance(info, dict) else None
            if base_id is None or isinstance(base_id, bool):
                return None
            if isinstance(base_id, int):
                return base_id if base_id >= 0 else None
            if isinstance(base_id, str):
                s = base_id.strip()
                if s.isascii() and s.isdigit():
                    return int(s)
            return None

        def _parse_asset_tags(err_text: str) -> tuple[str, int | None]:
            raw_tokens = re.findall(
                r"(?<![A-Za-z0-9_])asset=([^\s,;)\]]*)", err_text
            )
            if not raw_tokens:
                return "untagged", None
            parsed_ids: set[int] = set()
            for raw_token in raw_tokens:
                token = raw_token[:-1] if raw_token.endswith(".") else raw_token
                if token and token.isascii() and token.isdigit():
                    parsed_ids.add(int(token))
                else:
                    return "malformed", None
            if len(parsed_ids) > 1:
                return "conflicting", None
            return "valid", next(iter(parsed_ids))

        def _emit_min_cost_diagnostic(
            *,
            reason_code: str,
            status: str,
            symbol: object = None,
            attribution: str | None = None,
            old_min_cost: float | None = None,
            new_min_cost: float | None = None,
            expected_asset_id: int | None = None,
            reported_asset_id: int | None = None,
            status_count: int | None = None,
        ) -> None:
            safe_symbol = _hl_safe_diagnostic_symbol(symbol)
            display_symbol = (
                self._log_symbol(safe_symbol)
                if safe_symbol is not None
                else ("unknown" if symbol is not None else None)
            )
            emit_fn = getattr(
                self, "_emit_execution_min_cost_attribution_event", None
            )
            structured_console = _hl_structured_console_available(
                self, "_emit_execution_min_cost_attribution_event"
            )
            emitted = False
            if callable(emit_fn):
                try:
                    emitted = bool(
                        emit_fn(
                            reason_code=reason_code,
                            status=status,
                            symbol=safe_symbol,
                            display_symbol=display_symbol,
                            venue="hyperliquid",
                            attribution=attribution,
                            old_min_cost=old_min_cost,
                            new_min_cost=new_min_cost,
                            expected_asset_id=expected_asset_id,
                            reported_asset_id=reported_asset_id,
                            status_count=status_count,
                        )
                    )
                except Exception as exc:
                    logging.debug(
                        "[event] failed to emit Hyperliquid min-cost diagnostic | error_type=%s",
                        bounded_exception_type(exc),
                    )
            if not (emitted and structured_console):
                projected = format_min_cost_attribution_console(
                    status=status,
                    reason_code=reason_code,
                    symbol=display_symbol,
                    attribution=attribution,
                    old_min_cost=old_min_cost,
                    new_min_cost=new_min_cost,
                    expected_asset_id=expected_asset_id,
                    reported_asset_id=reported_asset_id,
                    status_count=status_count,
                    cycle_id=current_live_event_cycle_id(self),
                )
                if status == "succeeded":
                    logging.info("%s", projected)
                else:
                    logging.warning("%s", projected)

        any_adjusted = False
        str_e = str(error)
        brace_idx = str_e.find("{")
        if brace_idx == -1:
            return False
        try:
            error_json = json.loads(str_e[brace_idx:])
        except json.JSONDecodeError:
            return False
        if not isinstance(error_json, dict):
            return False
        resp = error_json.get("response")
        data = resp.get("data") if isinstance(resp, dict) else None
        statuses = data.get("statuses") if isinstance(data, dict) else None
        if not isinstance(statuses, list):
            return False

        has_order_ctx = isinstance(order, dict)
        order_symbol = order.get("symbol") if has_order_ctx else None
        order_mkt = (
            self.markets_dict.get(order_symbol)
            if isinstance(order_symbol, str) and order_symbol in self.markets_dict
            else None
        )
        order_base_id = _parse_base_id(order_mkt) if order_mkt is not None else None
        adjusted_symbols: set[str] = set()
        emitted_skip_keys: set[tuple] = set()

        def _emit_skip_once(
            reason_code: str,
            *,
            symbol: object = None,
            expected_asset_id: int | None = None,
            reported_asset_id: int | None = None,
            status_count: int | None = None,
        ) -> None:
            skip_key = (
                reason_code,
                symbol if isinstance(symbol, str) else None,
                expected_asset_id,
                reported_asset_id,
                status_count,
            )
            if skip_key in emitted_skip_keys:
                return
            emitted_skip_keys.add(skip_key)
            _emit_min_cost_diagnostic(
                reason_code=reason_code,
                status="skipped",
                symbol=symbol,
                expected_asset_id=expected_asset_id,
                reported_asset_id=reported_asset_id,
                status_count=status_count,
            )

        for elm in statuses:
            if not isinstance(elm, dict) or not isinstance(elm.get("error"), str):
                continue
            err_msg = elm["error"]
            if "Order must have minimum value of $10" not in err_msg:
                continue

            tag_state, asset_id = _parse_asset_tags(err_msg)
            symbol = None
            attribution = None
            if tag_state == "malformed":
                _emit_skip_once(
                    ReasonCodes.MIN_COST_MALFORMED_ASSET_TAG,
                    symbol=order_symbol,
                )
                continue
            if tag_state == "conflicting":
                _emit_skip_once(
                    ReasonCodes.MIN_COST_CONFLICTING_ASSET_TAGS,
                    symbol=order_symbol,
                )
                continue
            if tag_state == "valid":
                if has_order_ctx:
                    if (
                        order_base_id is None
                        or asset_id != order_base_id
                        or order_symbol not in self.min_costs
                    ):
                        _emit_skip_once(
                            ReasonCodes.MIN_COST_ASSET_ID_MISMATCH,
                            symbol=order_symbol,
                            expected_asset_id=order_base_id,
                            reported_asset_id=asset_id,
                        )
                        continue
                    symbol = order_symbol
                    attribution = "explicit_asset_tag"
                else:
                    matched_symbol = next(
                        (
                            cand
                            for cand, mkt in self.markets_dict.items()
                            if _parse_base_id(mkt) == asset_id
                        ),
                        None,
                    )
                    if matched_symbol is None or matched_symbol not in self.min_costs:
                        _emit_skip_once(
                            ReasonCodes.MIN_COST_UNKNOWN_ASSET_ID,
                            reported_asset_id=asset_id,
                        )
                        continue
                    symbol = matched_symbol
                    attribution = "explicit_asset_tag"
            else:
                if (
                    has_order_ctx
                    and len(statuses) == 1
                    and order_mkt is not None
                    and order_symbol in self.min_costs
                ):
                    symbol = order_symbol
                    attribution = "single_untagged_order"
                elif len(statuses) != 1:
                    _emit_skip_once(
                        ReasonCodes.MIN_COST_AMBIGUOUS_UNTAGGED_MULTI_STATUS,
                        symbol=order_symbol,
                        status_count=len(statuses),
                    )
                    continue
                else:
                    _emit_skip_once(
                        ReasonCodes.MIN_COST_UNATTRIBUTED_UNTAGGED,
                        symbol=order_symbol,
                    )
                    continue

            if symbol in adjusted_symbols:
                continue
            adjusted_symbols.add(symbol)
            old_min_cost = self.min_costs[symbol]
            new_min_cost = pbr.round_(old_min_cost * 1.1, 0.1)
            self.min_costs[symbol] = new_min_cost
            any_adjusted = True
            _emit_min_cost_diagnostic(
                reason_code=ReasonCodes.EXCHANGE_MIN_COST_ADJUSTED,
                status="succeeded",
                symbol=symbol,
                attribution=attribution,
                old_min_cost=old_min_cost,
                new_min_cost=new_min_cost,
                reported_asset_id=asset_id,
            )
        return any_adjusted

    def symbol_is_eligible(self, symbol):
        """Check if a symbol is eligible for trading.

        HIP-3 stock perps remain discoverable, but isolated-only live trading is
        currently disabled elsewhere via symbol filtering/startup validation.
        """
        try:
            market_info = self.markets_dict[symbol]["info"]

            # Zero open interest means market is inactive
            if float(market_info.get("openInterest", 0)) == 0.0:
                return False
        except Exception as e:
            logging.error(
                "error with symbol_is_eligible %s %s",
                e,
                symbol_to_coin(symbol, verbose=False) or symbol,
            )
            return False
        return True

    async def update_exchange_config_by_symbols(self, symbols):
        """Set leverage and margin mode for Hyperliquid symbols.

        Uses base class methods for isolated margin detection and leverage calculation.
        Adds Hyperliquid-specific vault address handling.
        Calls are made sequentially with a small delay to avoid rate-limit bursts.
        """
        for symbol in symbols:
            to_print = ""
            try:
                leverage = self._calc_leverage_for_symbol(symbol)
                margin_mode = self._get_margin_mode_for_symbol(symbol)

                params = {"leverage": leverage}
                if self.user_info["is_vault"]:
                    params["vaultAddress"] = self.user_info["wallet_address"]

                try:
                    res = await self.cca.set_margin_mode(
                        margin_mode, symbol=symbol, params=params
                    )
                    if not (
                        isinstance(res, dict)
                        and str(res.get("status") or "").lower() == "ok"
                        and isinstance(res.get("response"), dict)
                        and str(res["response"].get("type") or "").lower() == "default"
                    ):
                        raise RuntimeError(
                            "Hyperliquid margin-mode response was not an authoritative success"
                        )
                    to_print = (
                        f"margin={format_exchange_config_response(res)} ({margin_mode})"
                    )
                except Exception as e:
                    if '"code":"59107"' in str(e):
                        to_print = f"margin=ok (unchanged, {margin_mode})"
                    else:
                        raise
            except Exception as e:
                log_symbol = symbol_to_coin(symbol, verbose=False) or symbol
                logging.error(
                    "[config] %s margin/leverage preparation failed | %s",
                    log_symbol,
                    self._format_exchange_config_error(e),
                )
                raise
            if to_print:
                log_symbol = symbol_to_coin(symbol, verbose=False) or symbol
                logging.debug(f"{log_symbol}: {to_print}")
            # Small delay between margin-mode API calls to avoid rate-limit bursts
            await asyncio.sleep(0.2)

    async def update_exchange_config(self):
        pass

    def _venue_executable_price(self, symbol, side, price):
        return hyperliquid_executable_price(
            price,
            side,
            decimal_places=self.n_decimal_places,
            significant_figures=self.n_significant_figures,
            price_step=self.price_steps[symbol],
        )

    async def _finalize_exchange_ideal_orders(self, ideal_orders, *, market_prices=None):
        # hyperliquid needs custom price rounding
        for sym, orders in ideal_orders.items():
            for order in orders:
                if "keep_order_ref" in order:
                    continue  # The order already has an exchange price.
                order["price"] = hyperliquid_executable_price(
                    order["price"],
                    order["side"],
                    decimal_places=self.n_decimal_places,
                    significant_figures=self.n_significant_figures,
                    price_step=self.price_steps[sym],
                )
        return ideal_orders

    def format_custom_id_single(self, order_type_id: int) -> str:
        formatted = super().format_custom_id_single(order_type_id)
        return (formatted)[: self.custom_id_max_length]
