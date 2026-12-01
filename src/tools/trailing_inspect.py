from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from copy import deepcopy
from typing import Any, Mapping, Sequence


STRATEGY_KIND = "trailing_martingale"

DEFAULT_LOG_RANGE_SCENARIOS = (
    ("quiet", 0.001, 0.0005),
    ("normal", 0.005, 0.0025),
    ("high", 0.015, 0.0075),
)
DEFAULT_EXPOSURE_RATIOS = (0.0, 0.5, 0.9)


class _HelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter,
    argparse.RawDescriptionHelpFormatter,
):
    pass

PARAMETER_FLAGS = {
    "entry_threshold_base_fraction": ("entry", "threshold_base_fraction"),
    "entry_threshold_exposure_ratio_slope": ("entry", "threshold_exposure_ratio_slope"),
    "entry_threshold_log_range_1h_slope": (
        "entry",
        "threshold_log_range_1h_slope",
    ),
    "entry_threshold_log_range_1m_slope": (
        "entry",
        "threshold_log_range_1m_slope",
    ),
    "entry_retracement_base_fraction": ("entry", "retracement_base_fraction"),
    "entry_retracement_exposure_ratio_slope": ("entry", "retracement_exposure_ratio_slope"),
    "entry_retracement_log_range_1h_slope": (
        "entry",
        "retracement_log_range_1h_slope",
    ),
    "entry_retracement_log_range_1m_slope": (
        "entry",
        "retracement_log_range_1m_slope",
    ),
    "close_threshold_base_fraction": ("close", "threshold_base_fraction"),
    "close_threshold_exposure_ratio_slope": ("close", "threshold_exposure_ratio_slope"),
    "close_threshold_log_range_1h_slope": (
        "close",
        "threshold_log_range_1h_slope",
    ),
    "close_threshold_log_range_1m_slope": (
        "close",
        "threshold_log_range_1m_slope",
    ),
    "close_retracement_base_fraction": ("close", "retracement_base_fraction"),
    "close_retracement_log_range_1h_slope": (
        "close",
        "retracement_log_range_1h_slope",
    ),
    "close_retracement_log_range_1m_slope": (
        "close",
        "retracement_log_range_1m_slope",
    ),
}


def _finite_float(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"missing or invalid {path}")
    return value


def _validate_derived_finite(value: Any, path: str = "result") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _validate_derived_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_derived_finite(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(
            f"derived value {path} is not finite; reduce scenario inputs or parameter weights"
        )


def _extract_strategy_params(config: Mapping[str, Any], pside: str) -> dict[str, Any]:
    portfolio_policy = _require_mapping(config.get("bot", {}).get("portfolio"), "bot.portfolio")
    strategy_kind = str(portfolio_policy.get("strategy_kind") or STRATEGY_KIND).strip().lower()
    if strategy_kind != STRATEGY_KIND:
        raise ValueError(
            f"config uses bot.portfolio.strategy_kind={strategy_kind!r}; this inspector supports "
            f"only {STRATEGY_KIND!r}"
        )
    bot = _require_mapping(config.get("bot"), "bot")
    side = _require_mapping(bot.get(pside), f"bot.{pside}")
    strategies = _require_mapping(side.get("strategy"), f"bot.{pside}.strategy")
    params = _require_mapping(
        strategies.get(STRATEGY_KIND),
        f"bot.{pside}.strategy.{STRATEGY_KIND}",
    )
    entry = _require_mapping(params.get("entry"), f"bot.{pside}.strategy.{STRATEGY_KIND}.entry")
    close = _require_mapping(params.get("close"), f"bot.{pside}.strategy.{STRATEGY_KIND}.close")
    return deepcopy({
        "entry": dict(entry), "close": dict(close),
        **{key: params[key] for key in ("log_range_ema_span_minutes", "log_range_ema_span_1h_candles")
           if key in params},
    })


def load_parameter_source(config_path: str | None, pside: str) -> tuple[dict[str, Any], str]:
    if config_path:
        from config import load_prepared_config

        config = load_prepared_config(
            config_path,
            live_only=True,
            verbose=False,
            target="canonical",
            log_info=False,
        )
        return _extract_strategy_params(config, pside), f"config {config_path} ({pside})"

    from config.strategy_spec import get_strategy_defaults

    defaults = get_strategy_defaults(STRATEGY_KIND)
    return _extract_strategy_params(
        {
            "bot": {
                "portfolio": {"strategy_kind": STRATEGY_KIND},
                pside: {
                    "strategy": {STRATEGY_KIND: defaults[pside]},
                }
            },
        },
        pside,
    ), f"Rust-owned {STRATEGY_KIND} defaults ({pside})"


def _extract_side_context(config: Mapping[str, Any], pside: str) -> dict[str, Any]:
    from config.risk_memory import require_loss_realization_policy
    from config_utils import expand_PB_mode

    live = _require_mapping(config.get("live"), "live")
    bot = _require_mapping(config.get("bot"), "bot")
    side = _require_mapping(bot.get(pside), f"bot.{pside}")
    portfolio = _require_mapping(bot.get("portfolio"), "bot.portfolio")
    hsl_policy = portfolio["risk"]["hsl"]
    hsl_scope = hsl_policy["scope"]
    risk = _require_mapping(side.get("risk"), f"bot.{pside}.risk")
    hsl = hsl_policy if hsl_scope == "portfolio" else risk["hsl"]
    _, loss_gate_enabled, loss_gate_cap = require_loss_realization_policy(config)
    unstuck = risk["unstuck"]
    strategies = _require_mapping(side.get("strategy"), f"bot.{pside}.strategy")
    strategy = _require_mapping(
        strategies.get(STRATEGY_KIND),
        f"bot.{pside}.strategy.{STRATEGY_KIND}",
    )
    strategy = deepcopy(strategy)
    entry = _require_mapping(strategy.get("entry"), "strategy.entry")
    close = _require_mapping(strategy.get("close"), "strategy.close")
    total_wallet_exposure_limit_ratio = _finite_float(
        risk.get("total_wallet_exposure_limit_ratio"),
        f"bot.{pside}.risk.total_wallet_exposure_limit_ratio",
    )
    max_positions = int(_finite_float(risk.get("max_positions"), f"bot.{pside}.risk.max_positions"))
    forced_mode_raw = str(live.get("modes", {}).get(pside, "") or "").strip()
    try:
        forced_mode = expand_PB_mode(forced_mode_raw) if forced_mode_raw else "normal"
    except Exception as exc:
        raise ValueError(
            f"invalid live.modes.{pside}={forced_mode_raw!r}: {exc}"
        ) from exc
    coin_overrides = _require_mapping(config.get("coin_overrides", {}), "coin_overrides")
    coin_strategy_override_symbols: list[str] = []
    coin_context_override_descriptions: list[str] = []
    hsl_enabled_override_symbols: list[str] = []
    for symbol, raw_override in coin_overrides.items():
        override = _require_mapping(raw_override, f"coin_overrides.{symbol}")
        context_paths: list[str] = []
        override_live = override.get("live", {})
        if isinstance(override_live, Mapping) and pside in override_live.get(
            "modes", {}
        ):
            context_paths.append(f"live.modes.{pside}")
        override_bot = override.get("bot", {})
        if not isinstance(override_bot, Mapping):
            continue
        override_side = override_bot.get(pside, {})
        if not isinstance(override_side, Mapping):
            continue
        for group, value in override_side.items():
            if group == "strategy" or value is None or value == {}:
                continue
            context_paths.append(f"bot.{pside}.{group}")
        override_strategies = override_side.get("strategy", {})
        if isinstance(override_strategies, Mapping):
            strategy_override = override_strategies.get(STRATEGY_KIND, {})
            if isinstance(strategy_override, Mapping) and strategy_override:
                coin_strategy_override_symbols.append(str(symbol))
        hsl_override = override_side.get("risk", {}).get("hsl", {})
        if (
            isinstance(hsl_override, Mapping)
            and hsl_override
            and bool(hsl_override.get("enabled", hsl.get("enabled", False)))
        ):
            hsl_enabled_override_symbols.append(str(symbol))
        if context_paths:
            coin_context_override_descriptions.append(
                f"{symbol} ({', '.join(sorted(context_paths))})"
            )
    hsl_enabled_global = bool(hsl.get("enabled", False))
    cooldown = side["entry_cooldown"]
    base = cooldown["base_duration_minutes"]
    floor = cooldown["min_duration_minutes"]
    ceiling = cooldown["max_duration_minutes"]
    weights = cooldown["weights_minutes"]
    clamped_base = max(base, floor)
    if ceiling is not None:
        clamped_base = min(clamped_base, ceiling)
    state_dependent = any(weight > 0.0 for weight in weights.values()) and (
        ceiling is None or clamped_base < ceiling
    )
    return {
        "active": total_wallet_exposure_limit_ratio > 0.0 and max_positions > 0,
        "total_wallet_exposure_limit_ratio": total_wallet_exposure_limit_ratio,
        "max_positions": max_positions,
        "forced_mode": forced_mode,
        "hsl_enabled": hsl_enabled_global or bool(hsl_enabled_override_symbols),
        "hsl_enabled_global": hsl_enabled_global,
        "hsl_enabled_override_symbols": sorted(hsl_enabled_override_symbols),
        "hsl_scope": hsl_scope,
        "hedge_mode": portfolio["hedge_mode"],
        "coin_strategy_override_symbols": sorted(coin_strategy_override_symbols),
        "coin_context_override_descriptions": sorted(coin_context_override_descriptions),
        "loss_gate_enabled": loss_gate_enabled,
        "loss_gate_max_drawdown_fraction": loss_gate_cap,
        "position_exposure_enforcer_enabled": bool(
            risk.get('position_exposure_enforcer', {}).get('enabled', False)
        ),
        "position_exposure_enforcer_threshold_ratio": _finite_float(
            risk.get('position_exposure_enforcer', {}).get('threshold_ratio', 0.0),
            f"bot.{pside}.risk.position_exposure_enforcer.threshold_ratio",
        ),
        "total_exposure_enforcer_enabled": bool(
            risk.get('total_exposure_enforcer', {}).get('enabled', False)
        ),
        "total_exposure_enforcer_threshold_ratio": _finite_float(
            risk.get('total_exposure_enforcer', {}).get('threshold_ratio', 0.0),
            f"bot.{pside}.risk.total_exposure_enforcer.threshold_ratio",
        ),
        "total_exposure_enforcer_policy": str(
            risk.get('total_exposure_enforcer', {}).get('policy', 'unknown')
        ),
        "unstuck_enabled": bool(unstuck.get("enabled", False)),
        "unstuck_loss_allowance_fraction": _finite_float(
            unstuck.get("loss_allowance_fraction", 0.0),
            f"bot.{pside}.risk.unstuck.loss_allowance_fraction",
        ),
        "unstuck_ema_gating_enabled": bool(
            unstuck.get("ema_gating_enabled", False)
        ),
        "unstuck_exposure_trigger_ratio": _finite_float(
            unstuck.get("exposure_trigger_ratio", 0.0), f"bot.{pside}.risk.unstuck.exposure_trigger_ratio"
        ),
        "entry_cooldown_minutes": None if state_dependent else clamped_base,
        "entry_cooldown": deepcopy(cooldown),
        "entry_ema_gate_mode": str(entry.get("ema_gate_mode", "unknown")),
        "entry_initial_ema_distance_fraction": _finite_float(
            entry.get("initial_ema_distance_fraction", 0.0), "entry.initial_ema_distance_fraction"
        ),
        "entry_initial_qty_fraction": _finite_float(
            entry.get("initial_qty_fraction", 0.0), "entry.initial_qty_fraction"
        ),
        "entry_reentry_qty_multiplier": _finite_float(
            entry.get("reentry_qty_multiplier", 0.0), "entry.reentry_qty_multiplier"
        ),
        "close_qty_fraction": _finite_float(close.get("qty_fraction", 0.0), "close.qty_fraction"),
        "log_range_ema_span_minutes": _finite_float(
            strategy.get("log_range_ema_span_minutes", 0.0),
            f"bot.{pside}.strategy.{STRATEGY_KIND}.log_range_ema_span_minutes"
        ),
        "log_range_ema_span_1h_candles": _finite_float(
            strategy.get("log_range_ema_span_1h_candles", 0.0),
            f"bot.{pside}.strategy.{STRATEGY_KIND}.log_range_ema_span_1h_candles"
        ),
    }


def load_overview_sources(
    config_path: str | None, psides: Sequence[str]
) -> tuple[dict[str, dict[str, Any]], str]:
    if config_path:
        from config import load_prepared_config

        config = load_prepared_config(
            config_path,
            live_only=True,
            verbose=False,
            target="canonical",
            log_info=False,
        )
        sources = {
            pside: {
                "params": _extract_strategy_params(config, pside),
                "context": _extract_side_context(config, pside),
            }
            for pside in psides
        }
        return sources, f"config {config_path}"

    sources = {}
    for pside in psides:
        params, _ = load_parameter_source(None, pside)
        sources[pside] = {"params": params, "context": None}
    return sources, f"Rust-owned {STRATEGY_KIND} defaults"


def apply_parameter_overrides(params: dict[str, Any], args: argparse.Namespace) -> list[str]:
    changed: list[str] = []
    for dest, (section, name) in PARAMETER_FLAGS.items():
        value = getattr(args, dest, None)
        if value is None:
            continue
        params[section][name] = _finite_float(value, dest)
        changed.append(f"{section}.{name}")
    return changed


def _distance_adjustment(
    *,
    log_range_ema_1m: float,
    log_range_ema_1h: float,
    log_range_1m_slope: float,
    log_range_1h_slope: float,
    wallet_exposure_ratio: float | None,
    weight_wallet_exposure: float,
) -> dict[str, float]:
    log_range_1h_term = log_range_ema_1h * log_range_1h_slope
    log_range_1m_term = log_range_ema_1m * log_range_1m_slope
    wallet_exposure_term = (wallet_exposure_ratio or 0.0) * weight_wallet_exposure
    raw = log_range_1h_term + log_range_1m_term + wallet_exposure_term
    return {
        "log_range_1h_term": log_range_1h_term,
        "log_range_1m_term": log_range_1m_term,
        "wallet_exposure_term": wallet_exposure_term,
        "raw": raw,
        "effective": max(0.0, raw),
    }


def _geometry(
    *,
    kind: str,
    pside: str,
    position_price: float,
    threshold_fraction: float,
    retracement_fraction: float,
) -> dict[str, Any]:
    threshold_direction = -1.0 if (kind, pside) in {("entry", "long"), ("close", "short")} else 1.0
    retracement_direction = -threshold_direction
    threshold_gate_active = threshold_fraction > 0.0
    passive_reference_price = position_price * (1.0 + threshold_direction * threshold_fraction)
    threshold_price = (
        passive_reference_price if threshold_gate_active else None
    )
    nominal_confirmation_price = (
        threshold_price * (1.0 + retracement_direction * retracement_fraction)
        if threshold_price is not None and retracement_fraction > 0.0
        else None
    )
    order_reference_price = (
        position_price
        * (1.0 + threshold_direction * threshold_fraction + retracement_direction * retracement_fraction)
        if threshold_gate_active and retracement_fraction > 0.0
        else None
    )
    return {
        "threshold_gate_active": threshold_gate_active,
        "threshold_direction": "below" if threshold_direction < 0.0 else "above",
        "threshold_price": threshold_price,
        "passive_reference_price": passive_reference_price,
        "retracement_direction": "above" if retracement_direction > 0.0 else "below",
        "nominal_confirmation_price": nominal_confirmation_price,
        "nominal_confirmation_pct_from_position": (
            nominal_confirmation_price / position_price - 1.0
            if nominal_confirmation_price is not None
            else None
        ),
        "order_reference_price": order_reference_price,
        "order_reference_pct_from_position": (
            order_reference_price / position_price - 1.0
            if order_reference_price is not None
            else None
        ),
    }


def inspect_trailing(
    *,
    symbol: str,
    pside: str,
    position_price: float,
    position_size: float | None,
    wallet_exposure: float,
    effective_wallet_exposure_limit_ratio: float,
    log_range_ema_1m: float,
    log_range_ema_1h: float,
    params: Mapping[str, Any],
    parameter_source: str,
    overridden_parameters: Sequence[str] = (),
) -> dict[str, Any]:
    if pside not in {"long", "short"}:
        raise ValueError("pside must be 'long' or 'short'")
    position_price = _finite_float(position_price, "position_price")
    if position_size is not None:
        position_size = _finite_float(position_size, "position_size")
    wallet_exposure = _finite_float(wallet_exposure, "wallet_exposure")
    effective_wallet_exposure_limit_ratio = _finite_float(
        effective_wallet_exposure_limit_ratio,
        "effective_wallet_exposure_limit_ratio",
    )
    log_range_ema_1m = _finite_float(log_range_ema_1m, "log_range_ema_1m")
    log_range_ema_1h = _finite_float(log_range_ema_1h, "log_range_ema_1h")
    if position_price <= 0.0:
        raise ValueError("position_price must be greater than zero")
    if wallet_exposure < 0.0:
        raise ValueError("wallet_exposure must not be negative")
    if effective_wallet_exposure_limit_ratio <= 0.0:
        raise ValueError("effective_wallet_exposure_limit_ratio must be greater than zero")
    if log_range_ema_1m < 0.0 or log_range_ema_1h < 0.0:
        raise ValueError("log-range EMAs must not be negative")

    if "log_range_ema_span_minutes" in params and _finite_float(
        params["log_range_ema_span_minutes"], "log_range_ema_span_minutes"
    ) <= 0.0:
        log_range_ema_1m = 0.0
    if "log_range_ema_span_1h_candles" in params and _finite_float(
        params["log_range_ema_span_1h_candles"], "log_range_ema_span_1h_candles"
    ) <= 0.0:
        log_range_ema_1h = 0.0
    entry = _require_mapping(params.get("entry"), "params.entry")
    close = _require_mapping(params.get("close"), "params.close")
    wallet_exposure_ratio = wallet_exposure / effective_wallet_exposure_limit_ratio

    entry_threshold_adjustment = _distance_adjustment(
        log_range_ema_1m=log_range_ema_1m,
        log_range_ema_1h=log_range_ema_1h,
        log_range_1m_slope=_finite_float(
            entry.get("threshold_log_range_1m_slope", 0.0),
            "entry.threshold_log_range_1m_slope",
        ),
        log_range_1h_slope=_finite_float(
            entry.get("threshold_log_range_1h_slope", 0.0),
            "entry.threshold_log_range_1h_slope",
        ),
        wallet_exposure_ratio=wallet_exposure_ratio,
        weight_wallet_exposure=_finite_float(
            entry.get("threshold_exposure_ratio_slope", 0.0),
            "entry.threshold_exposure_ratio_slope",
        ),
    )
    entry_retracement_adjustment = _distance_adjustment(
        log_range_ema_1m=log_range_ema_1m,
        log_range_ema_1h=log_range_ema_1h,
        log_range_1m_slope=_finite_float(
            entry.get("retracement_log_range_1m_slope", 0.0),
            "entry.retracement_log_range_1m_slope",
        ),
        log_range_1h_slope=_finite_float(
            entry.get("retracement_log_range_1h_slope", 0.0),
            "entry.retracement_log_range_1h_slope",
        ),
        wallet_exposure_ratio=wallet_exposure_ratio,
        weight_wallet_exposure=_finite_float(
            entry.get("retracement_exposure_ratio_slope", 0.0),
            "entry.retracement_exposure_ratio_slope",
        ),
    )
    entry_threshold_base_configured = _finite_float(
        entry.get("threshold_base_fraction", 0.0),
        "entry.threshold_base_fraction",
    )
    entry_retracement_base = _finite_float(
        entry.get("retracement_base_fraction", 0.0),
        "entry.retracement_base_fraction",
    )
    entry_retracement_fraction = entry_retracement_base + entry_retracement_adjustment["effective"]
    entry_trailing_enabled = entry_retracement_fraction > 0.0
    entry_threshold_base = entry_threshold_base_configured
    entry_threshold_fraction = entry_threshold_base + entry_threshold_adjustment["effective"]
    close_threshold_base = _finite_float(
        close.get("threshold_base_fraction", 0.0),
        "close.threshold_base_fraction",
    )
    close_threshold_terms = {
        "base": close_threshold_base,
        "wallet_exposure_term": wallet_exposure_ratio
        * _finite_float(close.get("threshold_exposure_ratio_slope", 0.0), "close.threshold_exposure_ratio_slope"),
        "log_range_1h_term": log_range_ema_1h
        * _finite_float(
            close.get("threshold_log_range_1h_slope", 0.0),
            "close.threshold_log_range_1h_slope",
        ),
        "log_range_1m_term": log_range_ema_1m
        * _finite_float(
            close.get("threshold_log_range_1m_slope", 0.0),
            "close.threshold_log_range_1m_slope",
        ),
    }
    close_threshold_fraction = sum(close_threshold_terms.values())
    close_retracement_adjustment = _distance_adjustment(
        log_range_ema_1m=log_range_ema_1m,
        log_range_ema_1h=log_range_ema_1h,
        log_range_1m_slope=_finite_float(
            close.get("retracement_log_range_1m_slope", 0.0),
            "close.retracement_log_range_1m_slope",
        ),
        log_range_1h_slope=_finite_float(
            close.get("retracement_log_range_1h_slope", 0.0),
            "close.retracement_log_range_1h_slope",
        ),
        wallet_exposure_ratio=None,
        weight_wallet_exposure=0.0,
    )
    close_retracement_base = _finite_float(
        close.get("retracement_base_fraction", 0.0),
        "close.retracement_base_fraction",
    )
    close_retracement_fraction = close_retracement_base + close_retracement_adjustment["effective"]

    def zero_range_deferral(section, prefix, base, distance):
        if base > 0.0 or distance > 0.0:
            return False
        terms = (
            ("1m", "log_range_ema_span_minutes", log_range_ema_1m),
            ("1h", "log_range_ema_span_1h_candles", log_range_ema_1h),
        )
        active = [
            ema_val
            for horizon, span, ema_val in terms
            if float(section.get(f"{prefix}_log_range_{horizon}_slope", 0.0)) > 0.0
            and float(params.get(span, 1.0)) > 0.0
        ]
        return bool(active) and all(ema_val <= 0.0 for ema_val in active)

    result = {
        "symbol": symbol,
        "pside": pside,
        "position": {"size": position_size, "price": position_price},
        "wallet_exposure": wallet_exposure,
        "effective_wallet_exposure_limit_ratio": effective_wallet_exposure_limit_ratio,
        "wallet_exposure_ratio": wallet_exposure_ratio,
        "log_range_ema_1m": log_range_ema_1m,
        "log_range_ema_1h": log_range_ema_1h,
        "parameter_source": parameter_source,
        "overridden_parameters": list(overridden_parameters),
        "entry": {
            "trailing_enabled": entry_trailing_enabled,
            "distance_deferred": (
                zero_range_deferral(entry, "threshold", entry_threshold_base, entry_threshold_fraction)
                or zero_range_deferral(entry, "retracement", entry_retracement_base, entry_retracement_fraction)
            ),
            "threshold_base_fraction": entry_threshold_base,
            "threshold_adjustment": entry_threshold_adjustment,
            "threshold_fraction": entry_threshold_fraction,
            "retracement_base_fraction": max(0.0, entry_retracement_base),
            "retracement_adjustment": entry_retracement_adjustment,
            "retracement_fraction": entry_retracement_fraction,
            "geometry": _geometry(
                kind="entry",
                pside=pside,
                position_price=position_price,
                threshold_fraction=entry_threshold_fraction,
                retracement_fraction=entry_retracement_fraction,
            ),
        },
        "close": {
            "trailing_enabled": close_retracement_fraction > 0.0,
            "distance_deferred": zero_range_deferral(
                close, "retracement", close_retracement_base, close_retracement_fraction,
            ),
            "threshold_terms": close_threshold_terms,
            "threshold_fraction": close_threshold_fraction,
            "retracement_base_fraction": max(0.0, close_retracement_base),
            "retracement_adjustment": close_retracement_adjustment,
            "retracement_fraction": close_retracement_fraction,
            "geometry": _geometry(
                kind="close",
                pside=pside,
                position_price=position_price,
                threshold_fraction=close_threshold_fraction,
                retracement_fraction=close_retracement_fraction,
            ),
        },
    }
    _validate_derived_finite(result)
    return result


def _threshold_style(kind: str, threshold_fraction: float, *, trailing_enabled: bool) -> str:
    if not trailing_enabled:
        if threshold_fraction == 0.0:
            return "passive at-position"
        return f"passive {_threshold_style(kind, abs(threshold_fraction), trailing_enabled=True)}"
    if threshold_fraction <= 0.0:
        return "immediate (no threshold gate)"
    cutoffs = (
        ((0.005 if kind == "entry" else 0.003), "aggressive/near"),
        ((0.02 if kind == "entry" else 0.01), "moderate"),
        ((0.05 if kind == "entry" else 0.03), "patient/deep"),
    )
    for cutoff, label in cutoffs:
        if threshold_fraction <= cutoff:
            return label
    return "very deep"


def _retracement_style(retracement_fraction: float) -> str:
    if retracement_fraction <= 0.0:
        return "disabled"
    if retracement_fraction <= 0.001:
        return "tight"
    if retracement_fraction <= 0.005:
        return "modest"
    if retracement_fraction <= 0.015:
        return "selective"
    return "deep"


def _sensitivity_style(scenario_values: Sequence[Sequence[float]]) -> str:
    relative_change = max(
        (max(component_values) - min(component_values))
        / max(min(abs(value) for value in component_values), 0.001)
        for component_values in zip(*scenario_values, strict=True)
    )
    if relative_change < 0.1:
        return "low effective log-range sensitivity"
    if relative_change < 0.35:
        return "light log-range sensitivity"
    if relative_change < 0.75:
        return "strong log-range sensitivity"
    return "very strong log-range sensitivity"


def _movement_description(
    low_value: float,
    high_value: float,
    subject: str,
    low_exposure_ratio: float,
    high_exposure_ratio: float,
    log_range_label: str,
    *,
    compare_absolute_distance: bool = False,
) -> str:
    if low_exposure_ratio == high_exposure_ratio:
        return f"Only one exposure ratio is shown, so {subject} exposure sensitivity is not compared."
    signed_delta = high_value - low_value
    delta = abs(high_value) - abs(low_value) if compare_absolute_distance else signed_delta
    if abs(delta) < 0.00005:
        if compare_absolute_distance and abs(signed_delta) >= 0.00005:
            return (
                f"Moving from {low_exposure_ratio * 100.0:g}% to "
                f"{high_exposure_ratio * 100.0:g}% of the exposure limit changes the signed "
                f"{subject} from {_fmt_pct(low_value, signed=True)} to "
                f"{_fmt_pct(high_value, signed=True)}, while its absolute distance is nearly unchanged."
            )
        return f"Exposure has almost no effect on the {subject}."
    verb = "widens" if delta > 0.0 else "narrows"
    distance_qualifier = "absolute " if compare_absolute_distance else ""
    endpoints = (
        f" from {_fmt_pct(abs(low_value))} to {_fmt_pct(abs(high_value))}"
        if compare_absolute_distance
        else ""
    )
    return (
        f"Moving from {low_exposure_ratio * 100.0:g}% to {high_exposure_ratio * 100.0:g}% "
        f"of the exposure limit {verb} the {distance_qualifier}{subject} distance{endpoints} by "
        f"{abs(delta) * 100.0:.4f} percentage points in the "
        f"{log_range_label!r} log-range example."
    )


def _unstuck_active(context: Mapping[str, Any] | None) -> bool:
    return bool(
        context
        and context.get("unstuck_enabled", False)
        and context.get("unstuck_loss_allowance_fraction", 0.0) > 0.0
        and context.get("unstuck_exposure_trigger_ratio", 0.0) > 0.0
    )


def _classify_side(
    *,
    pside: str,
    context: Mapping[str, Any] | None,
    representative: Mapping[str, Any],
) -> dict[str, Any]:
    normal = representative["normal"]
    log_range_results = representative["log_range_results"]
    exposure_low = representative["exposure_low"]
    exposure_high = representative["exposure_high"]
    entry = normal["entry"]
    close = normal["close"]
    entry_trailing = entry["trailing_enabled"]
    close_trailing = close["trailing_enabled"]

    log_range_style = (
        "one log-range scenario shown"
        if representative["log_range_scenario_count"] == 1
        else _sensitivity_style(
            tuple(
                (result["entry"]["threshold_fraction"], result["entry"]["retracement_fraction"])
                for result in log_range_results
            )
        )
    )
    close_log_range_style = (
        "one log-range scenario shown"
        if representative["log_range_scenario_count"] == 1
        else _sensitivity_style(
            tuple(
                (result["close"]["threshold_fraction"], result["close"]["retracement_fraction"])
                for result in log_range_results
            )
        )
    )
    entry_headline = (
        f"{log_range_style}; "
        f"{_threshold_style('entry', entry['threshold_fraction'], trailing_enabled=entry_trailing)} "
        "entry threshold with "
        f"{_retracement_style(entry['retracement_fraction'])} retracement"
    )
    close_headline = (
        f"{close_log_range_style}; "
        f"{_threshold_style('close', close['threshold_fraction'], trailing_enabled=close_trailing)} "
        "close threshold with "
        f"{_retracement_style(close['retracement_fraction'])} retracement"
    )

    entry_comments: list[str] = []
    close_comments: list[str] = []
    cooldown = context["entry_cooldown_minutes"] if context else None
    if not entry_trailing:
        if cooldown == 0.0:
            if entry["threshold_fraction"] == 0.0:
                entry_comments.append(
                    "Trailing entries are disabled, entry cooldown is zero, and the passive threshold "
                    "is zero. Rust clamps the first add to bid/ask when market touch is more adverse "
                    "than the position-price reference, and an enabled re-entry EMA gate may push it "
                    "farther away; recursive simulation then duplicates that price, so one touch/EMA-clamped "
                    "rung is emitted. The overview has no current market or EMA state, so its exact price "
                    "cannot be inferred."
                )
            elif entry["threshold_fraction"] < 0.0:
                entry_comments.append(
                    "Trailing entries are disabled, entry cooldown is zero, and the passive threshold "
                    "is negative. Rust emits only one market-touch rung when min(reference, bid) for a "
                    "long or max(reference, ask) for a short clamps the first add to the current touch; "
                    "if that clamp does not bind, recursive simulation may produce distinct ladder rungs. "
                    "The overview has no current bid/ask, so it cannot know which case applies."
                )
            else:
                entry_comments.append(
                    "Trailing entries are disabled and entry cooldown is zero: Rust may expose the "
                    "full recursive entry ladder simultaneously."
                )
        elif cooldown is not None:
            entry_comments.append(
                "Trailing entries are disabled, but the entry cooldown is positive: the bot does "
                "not wait for a reversal; it stages only the next rung and waits "
                f"{cooldown:g} minutes after an entry fill before another add."
            )
        else:
            entry_comments.append(
                "Trailing entries are disabled: re-entries use passive recursive limit prices."
            )
    else:
        entry_comments.append(
            "Only the next add is staged. Price must first cross the adverse threshold, then "
            "reverse by the retracement distance from the running extreme."
        )
        if cooldown and cooldown > 0.0:
            entry_comments.append(
                f"After an entry fill, the {cooldown:g}-minute cooldown blocks the next add even "
                "if its trailing conditions are already satisfied."
            )
    if context and cooldown is None:
        policy = context["entry_cooldown"]
        ceiling = policy["max_duration_minutes"]
        ceiling_text = "unbounded" if ceiling is None else f"{ceiling:g} minutes"
        weights = policy["weights_minutes"]
        entry_comments.append(
            "The effective entry cooldown is state-dependent: "
            f"base {policy['base_duration_minutes']:g} minutes + "
            f"{weights['exposure_ratio']:g} × exposure ratio + "
            f"{weights['adverse_directionality']:g} × adverse directionality, "
            f"with floor {policy['min_duration_minutes']:g} minutes and ceiling {ceiling_text}. "
            "The overview has no current exposure or directionality input. A positive effective "
            "duration stages only the next add and delays it relative to the latest entry fill; "
            "a zero effective duration permits the passive recursive ladder when trailing is disabled."
        )
    if entry["threshold_fraction"] <= 0.0 and entry_trailing:
        entry_comments.append(
            "The threshold gate is immediate, so reversal tracking begins as soon as the position changes."
        )
    entry_comments.append(
        _movement_description(
            exposure_low["entry"]["threshold_fraction"],
            exposure_high["entry"]["threshold_fraction"],
            "entry threshold",
            representative["exposure_low_ratio"],
            representative["exposure_high_ratio"],
            representative["normal_label"],
            compare_absolute_distance=True,
        )
    )
    entry_comments.append(
        _movement_description(
            exposure_low["entry"]["retracement_fraction"],
            exposure_high["entry"]["retracement_fraction"],
            "entry retracement",
            representative["exposure_low_ratio"],
            representative["exposure_high_ratio"],
            representative["normal_label"],
        )
    )

    close_params = representative["params"]["close"]
    if not close_trailing:
        if _finite_float(close_params.get("threshold_exposure_ratio_slope", 0.0), "threshold_exposure_ratio_slope") == 0.0:
            close_comments.append(
                "Trailing closes are disabled and the threshold has no exposure weight: Rust emits "
                "one full-position passive close instead of duplicate same-price slices."
            )
        else:
            close_comments.append(
                "Trailing closes are disabled: Rust builds passive recursive close slices and "
                "recomputes the exposure-weighted threshold after each hypothetical slice."
            )
    else:
        close_comments.append(
            "The close arms after favorable movement reaches the threshold, then confirms only "
            "after price reverses from the running favorable extreme."
        )
    if close["threshold_fraction"] <= 0.0 and close_trailing:
        close_comments.append(
            "At this scenario the close threshold is non-positive, so the close behaves like an "
            "immediately armed trailing stop rather than waiting for profit first."
        )
    close_comments.append(
        _movement_description(
            exposure_low["close"]["threshold_fraction"],
            exposure_high["close"]["threshold_fraction"],
            "close threshold",
            representative["exposure_low_ratio"],
            representative["exposure_high_ratio"],
            representative["normal_label"],
            compare_absolute_distance=True,
        )
    )
    close_comments.append(
        "Close retracement has no exposure term in Rust; only log-range changes it."
    )

    overall: list[str] = []
    if context:
        forced_mode = context.get("forced_mode", "normal")
        if not context["active"]:
            forced_mode_note = (
                f" Global forced mode is {forced_mode!r}, but it cannot reactivate a disabled side."
                if forced_mode != "normal"
                else ""
            )
            overall.append(
                f"{pside.capitalize()} is disabled by its zero exposure limit or position count. "
                "The tables below describe dormant parameters, not orders the current config will place."
                + forced_mode_note
            )
        elif forced_mode == "normal":
            overall.append(
                f"{pside.capitalize()} is enabled: total exposure limit "
                f"{context['total_wallet_exposure_limit_ratio'] * 100.0:.2f}% across "
                f"{context['max_positions']} configured position slot(s)."
            )
        elif context.get("hsl_enabled", False):
            overall.append(
                f"Global forced mode {forced_mode!r} is the fallback for this config, but HSL runtime "
                "state has precedence. RED may require panic closing and a qualified flattening may "
                "hold new exposure through finite cooldown, so the table paths remain HSL-dependent rather than wholly "
                "dormant."
            )
        elif forced_mode == "panic":
            overall.append(
                "Global forced mode 'panic' supersedes trailing_martingale: Rust emits an "
                "immediate panic close for a held position and no strategy entries or closes; "
                "if flat, it emits no order. Both tables below are dormant while this mode applies."
            )
        elif forced_mode == "manual":
            overall.append(
                "Global forced mode 'manual' supersedes trailing_martingale: Rust emits no "
                "strategy orders and ignores any held position. Both tables below are dormant "
                "while this mode applies."
            )
        elif forced_mode == "tp_only":
            overall.append(
                "Global forced mode 'tp_only' blocks all entries. For a held position Rust still "
                "uses strategy close orders, so the RE-ENTRY / ADD table is dormant and the CLOSE "
                "table applies."
            )
        elif forced_mode == "graceful_stop":
            overall.append(
                "Global forced mode 'graceful_stop' blocks a new initial entry while flat. With a "
                "held position Rust manages the strategy normally, so re-entries and closes use "
                "the tables until the position is flat."
            )
        ema_gate_mode = context["entry_ema_gate_mode"]
        if ema_gate_mode in {"all", "reentry"}:
            overall.append(
                f"Entry EMA gate mode is {ema_gate_mode!r}; trailing re-entry prices may be pushed "
                "farther from market by the EMA gate before exchange rounding."
            )
        elif ema_gate_mode == "initial":
            overall.append(
                "Entry EMA gate mode is 'initial': initial entries are EMA-gated, but trailing "
                "re-entry prices are not."
            )
        else:
            overall.append(
                f"Entry EMA gate mode is {ema_gate_mode!r}; strategy entry prices are not EMA-gated."
            )
        overall.append(
            "Each add starts from the greater of current absolute position size × "
            f"{context['entry_reentry_qty_multiplier']:.4g} or the configured initial exposure slice "
            "converted to quantity at the re-entry order price, before minimum-quantity, rounding, "
            "and exposure-cropping rules. A lower re-entry price therefore produces a larger quantity "
            "floor for the same exposure slice."
        )
        passive_full_close = (
            not close_trailing
            and _finite_float(
                close_params.get("threshold_exposure_ratio_slope", 0.0), "threshold_exposure_ratio_slope"
            )
            == 0.0
        )
        if passive_full_close:
            overall.append(
                "This passive close path ignores the configured close quantity percentage and "
                "targets the full remaining position because its threshold has no exposure weight."
            )
        else:
            overall.append(
                "Each strategy close starts from the allowed full-position size × "
                f"{context['close_qty_fraction'] * 100.0:.2f}%, adds any current position size above "
                "that allowed full size, then caps at the remaining position and applies "
                "minimum-quantity, rounding, and dust-remainder rules."
            )
        if context.get("position_exposure_enforcer_enabled", False):
            enforcer_threshold = context.get("position_exposure_enforcer_threshold_ratio", 0.0)
            if context["active"] and (
                forced_mode not in {"panic", "manual"}
                or context.get("hsl_enabled", False)
            ):
                overall.append(
                    "Position-exposure enforcement is enabled at "
                    f"{enforcer_threshold * 100.0:g}% WE / effective WEL. CLOSE rows above that "
                    "ratio are marked 'WEL-first': the next-close path returns a market-side "
                    "reducer before strategy close logic, including in 'tp_only' mode. Expanded close "
                    "generation simulates that reduction and may then add strategy closes recomputed at "
                    "the lower exposure. Post-reduction prices require runtime sizing and exchange inputs."
                )
            else:
                overall.append(
                    "Position-exposure enforcement is configured, but the disabled side or current "
                    "forced mode keeps that close path dormant."
                )
        overall.append(
                "The side total-exposure entry cap applies unconditionally. Eligible RE-ENTRY / ADD "
                "rows are marked 'portfolio-dependent': after strategy calculation, the orchestrator "
                "may crop or remove the order based on exposure consumed by all positions on this side."
            )
        if context.get("total_exposure_enforcer_enabled", False):
            twel_threshold = context.get("total_exposure_enforcer_threshold_ratio", 0.0)
            twel_policy = context.get("total_exposure_enforcer_policy", "unknown")
            if context["active"] and (
                forced_mode not in {"panic", "manual"}
                or context.get("hsl_enabled", False)
            ):
                overall.append(
                    "The account-wide total-exposure enforcer is enabled at "
                    f"{twel_threshold * 100.0:g}% of side TWEL with policy {twel_policy!r}. CLOSE "
                    "rows are account-dependent: Rust may contribute a TWEL repair candidate for the "
                    "selected position alongside its strategy close, based on the full same-side portfolio."
                )
            else:
                overall.append(
                    "The account-wide total-exposure enforcer is configured, but the disabled side or "
                    "current forced mode keeps that repair path dormant."
                )
        if _unstuck_active(context):
            unstuck_ema_note = (
                "EMA gating is enabled, so EMA trigger and readiness also constrain the candidate."
                if context.get("unstuck_ema_gating_enabled", False)
                else "EMA gating is disabled, so EMA trigger and readiness do not constrain the candidate."
            )
            overall.append(
                "Auto-unstuck sizes eligible closes toward the exposure trigger, with loss allowance "
                f"{context['unstuck_loss_allowance_fraction'] * 100.0:g}%, and position threshold "
                f"{context['unstuck_exposure_trigger_ratio'] * 100.0:g}%. Eligible CLOSE rows strictly above that "
                "WE / effective WEL threshold are marked unstuck-dependent: "
                "Rust may contribute a globally selected unstuck candidate based on realized PnL and "
                f"portfolio/position state. {unstuck_ema_note}"
            )
        elif context.get("unstuck_enabled", False):
            overall.append(
                "Auto-unstuck is enabled but inactive because its loss allowance "
                "or position threshold is non-positive."
            )
        if context["loss_gate_enabled"]:
            overall.append(
                "The realized-loss gate is active at "
                f"a maximum remembered drawdown ratio of {context['loss_gate_max_drawdown_fraction'] * 100.0:g}%. CLOSE rows are "
                "PnL-gated: Rust may resize or block losing non-panic strategy closes or protective reducers after "
                "evaluating projected batch PnL, fees, and account-wide realized-loss allowance."
            )
        if context.get("hsl_enabled", False):
            hsl_scope = (
                ("for the portfolio" if context.get("hsl_scope") == "portfolio" else "globally for this side")
                if context.get("hsl_enabled_global", False)
                else "through coin overrides for "
                + ", ".join(context.get("hsl_enabled_override_symbols", ()))
            )
            overall.append(
                f"Equity hard stop loss is enabled {hsl_scope} with scope "
                f"{context.get('hsl_scope', 'unknown')!r}. Active rows are HSL-dependent: "
                "current RED permission may block entries and require panic closes; "
                "a qualified flattening may hold new exposure through finite cooldown. "
                "An offline config report cannot know the current HSL permission or cooldown."
            )
        if (
            context.get("position_exposure_enforcer_enabled", False)
            or context.get("total_exposure_enforcer_enabled", False)
            or _unstuck_active(context)
        ):
            overall.append(
                "Protective close paths are candidates, not additive orders: finalization retains at "
                "most one protective reducer per coin and position side. Panic has precedence; otherwise "
                "Rust selects the largest loss-admissible candidate, which may coexist with ordinary "
                "strategy closes after aggregate close quantity is capped."
            )
        if not context.get("hedge_mode", False):
            overall.append(
                "One-way mode is configured. When both sides are flat and eligible for the same coin, "
                "Rust permits only one initial side, selected by relative EMA-band trigger distance "
                "with a long-side tie break; the other initial entry is blocked."
            )
        else:
            overall.append(
                "Hedge mode is requested by the config, but effective hedge mode also requires exchange "
                "support. A one-way-only connector still activates the initial-side arbitration described "
                "below."
            )
        coin_strategy_override_symbols = context.get("coin_strategy_override_symbols", ())
        if coin_strategy_override_symbols:
            overall.append(
                "Coin-specific trailing_martingale strategy overrides are configured for "
                + ", ".join(coin_strategy_override_symbols)
                + ". They are explicitly omitted from these tables, which show only the global "
                "bot-side parameters; the listed coins may have different effective thresholds, "
                "retracements, and prices at runtime."
            )
        coin_context_override_descriptions = context.get(
            "coin_context_override_descriptions", ()
        )
        if coin_context_override_descriptions:
            overall.append(
                "Coin-specific non-strategy runtime overrides are also omitted from the global table "
                "context: "
                + "; ".join(coin_context_override_descriptions)
                + ". Those coins may therefore use different forced modes, cooldowns, risk enforcement, "
                "exposure limits, or unstuck behavior than the runtime-path labels shown here."
            )
    else:
        overall.append(
            "No config was supplied, so only strategy defaults are known. Side enablement, forced "
            "mode, cooldowns, risk enforcement, auto-unstuck, and realized-PnL gates are unknown; "
            "runtime-path labels are intentionally marked 'context unknown'."
        )
    if representative["log_range_scenario_count"] == 1:
        basis = (
            f"Headlines use {representative['normal_label']!r} log-range at "
            f"{representative['middle_ratio'] * 100.0:g}% WE/WEL."
        )
    else:
        basis = (
            f"Threshold/retracement style uses {representative['normal_label']!r} log-range at "
            f"{representative['middle_ratio'] * 100.0:g}% WE/WEL; log-range sensitivity spans "
            f"all {representative['log_range_scenario_count']} displayed scenarios at that exposure."
        )
    return {
        "entry_headline": entry_headline,
        "entry_comments": entry_comments,
        "close_headline": close_headline,
        "close_comments": close_comments,
        "overall_comments": overall,
        "basis": basis,
    }


def build_overview(
    *,
    sources: Mapping[str, Mapping[str, Any]],
    parameter_source: str,
    price_anchor: float,
    log_range_scenarios: Sequence[tuple[str, float, float]] = DEFAULT_LOG_RANGE_SCENARIOS,
    exposure_ratios: Sequence[float] = DEFAULT_EXPOSURE_RATIOS,
    overridden_parameters: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    price_anchor = _finite_float(price_anchor, "price_anchor")
    if price_anchor <= 0.0:
        raise ValueError("price_anchor must be greater than zero")
    if not log_range_scenarios:
        raise ValueError("at least one log-range scenario is required")
    if not exposure_ratios:
        raise ValueError("at least one exposure ratio is required")
    checked_scenarios = []
    for label, log_range_ema_1m, log_range_ema_1h in log_range_scenarios:
        vol_1m = _finite_float(log_range_ema_1m, f"{label} log_range_ema_1m")
        vol_1h = _finite_float(log_range_ema_1h, f"{label} log_range_ema_1h")
        if vol_1m < 0.0 or vol_1h < 0.0:
            raise ValueError("log-range scenario values must not be negative")
        checked_scenarios.append((str(label), vol_1m, vol_1h))
    scenario_labels = [item[0] for item in checked_scenarios]
    duplicate_labels = sorted(
        label for label in set(scenario_labels) if scenario_labels.count(label) > 1
    )
    if duplicate_labels:
        raise ValueError(
            "duplicate log-range scenario label(s): " + ", ".join(duplicate_labels)
        )
    checked_ratios = [_finite_float(value, "exposure_ratio") for value in exposure_ratios]
    if any(value < 0.0 for value in checked_ratios):
        raise ValueError("exposure ratios must not be negative")

    sides: dict[str, Any] = {}
    for pside, source in sources.items():
        params = _require_mapping(source.get("params"), f"source.{pside}.params")
        context = source.get("context")
        rows = []
        scenario_results: dict[tuple[str, float], Mapping[str, Any]] = {}
        for label, log_range_ema_1m, log_range_ema_1h in checked_scenarios:
            for exposure_ratio in checked_ratios:
                result = inspect_trailing(
                    symbol="ANCHOR",
                    pside=pside,
                    position_price=price_anchor,
                    position_size=None,
                    wallet_exposure=exposure_ratio,
                    effective_wallet_exposure_limit_ratio=1.0,
                    log_range_ema_1m=log_range_ema_1m,
                    log_range_ema_1h=log_range_ema_1h,
                    params=params,
                    parameter_source=parameter_source,
                    overridden_parameters=(overridden_parameters or {}).get(pside, ()),
                )
                scenario_results[(label, exposure_ratio)] = result
                entry_payload = deepcopy(result["entry"])
                close_payload = deepcopy(result["close"])
                entry_exposure_capped = (
                    exposure_ratio > 0.999
                    if entry_payload["trailing_enabled"]
                    else exposure_ratio >= 0.999
                )
                entry_payload["inactive_reason"] = (
                    "unreachable_long_threshold"
                    if pside == "long" and entry_payload["threshold_fraction"] >= 1.0
                    else (
                        "unreachable_short_retracement"
                        if pside == "short" and entry_payload["retracement_fraction"] >= 1.0
                        else ("exposure_cap" if entry_exposure_capped else None)
                    )
                )
                enforcer_enabled = bool(
                    context
                    and context["active"]
                    and (
                        context.get("forced_mode", "normal") not in {"panic", "manual"}
                        or context.get("hsl_enabled", False)
                    )
                    and context.get("position_exposure_enforcer_enabled", False)
                )
                enforcer_threshold = (
                    _finite_float(
                        context.get("position_exposure_enforcer_threshold_ratio", 0.0),
                        "position_exposure_enforcer_threshold_ratio",
                    )
                    if context
                    else 0.0
                )
                close_payload["preceded_by"] = (
                    "position_exposure_enforcer"
                    if enforcer_enabled and exposure_ratio > enforcer_threshold
                    else None
                )
                close_payload["inactive_reason"] = (
                    "unreachable_short_threshold"
                    if pside == "short" and close_payload["threshold_fraction"] >= 1.0
                    else (
                        "unreachable_long_retracement"
                        if pside == "long" and close_payload["retracement_fraction"] >= 1.0
                        else None
                    )
                )
                close_payload["post_reduction_geometry"] = (
                    "requires_runtime_sizing_inputs"
                    if close_payload["preceded_by"] == "position_exposure_enforcer"
                    else None
                )
                rows.append(
                    {
                        "log_range_label": label,
                        "log_range_ema_1m": log_range_ema_1m,
                        "log_range_ema_1h": log_range_ema_1h,
                        "exposure_ratio": exposure_ratio,
                        "entry": entry_payload,
                        "close": close_payload,
                    }
                )

        normal_label = min(
            checked_scenarios,
            key=lambda item: abs(item[1] - 0.005) + abs(item[2] - 0.0025),
        )[0]
        middle_ratio = min(checked_ratios, key=lambda value: abs(value - 0.5))
        low_ratio = min(checked_ratios)
        high_ratio = max(checked_ratios)
        representative = {
            "normal": scenario_results[(normal_label, middle_ratio)],
            "log_range_results": [
                scenario_results[(label, middle_ratio)]
                for label, _log_range_ema_1m, _log_range_ema_1h in checked_scenarios
            ],
            "exposure_low": scenario_results[(normal_label, low_ratio)],
            "exposure_high": scenario_results[(normal_label, high_ratio)],
            "exposure_low_ratio": low_ratio,
            "exposure_high_ratio": high_ratio,
            "middle_ratio": middle_ratio,
            "normal_label": normal_label,
            "log_range_scenario_count": len(checked_scenarios),
            "params": params,
        }
        sides[pside] = {
            "context": context,
            "parameters": deepcopy(dict(params)),
            "overridden_parameters": list((overridden_parameters or {}).get(pside, ())),
            "classification": _classify_side(
                pside=pside,
                context=context,
                representative=representative,
            ),
            "scenarios": rows,
        }
    return {
        "mode": "overview",
        "parameter_source": parameter_source,
        "price_anchor": price_anchor,
        "log_range_scenarios": [
            {"label": label, "log_range_ema_1m": vol_1m, "log_range_ema_1h": vol_1h}
            for label, vol_1m, vol_1h in checked_scenarios
        ],
        "exposure_ratios": checked_ratios,
        "sides": sides,
    }


def _fmt_number(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.10g}"


def _fmt_pct(value: float, *, signed: bool = False) -> str:
    sign = "+" if signed else ""
    return f"{value * 100.0:{sign}.4f}%"


def _format_adjustment(label: str, adjustment: Mapping[str, float]) -> list[str]:
    named_terms = [
        ("1h", adjustment["log_range_1h_term"]),
        ("1m", adjustment["log_range_1m_term"]),
    ]
    if adjustment["wallet_exposure_term"] != 0.0:
        named_terms.append(("WE", adjustment["wallet_exposure_term"]))
    expression = "0"
    for term_label, value in named_terms:
        operator = "+" if value >= 0.0 else "-"
        expression += f" {operator} {_fmt_pct(abs(value))} [{term_label}]"
    return [
        f"  {label} adjustment: {_fmt_pct(adjustment['effective'])} "
        f"(max(0, {expression}))"
    ]


def _format_geometry(kind: str, payload: Mapping[str, Any]) -> list[str]:
    geometry = payload["geometry"]
    lines: list[str] = []
    if payload["distance_deferred"]:
        return ["  Strategy order deferred until the volatility-dependent distance is positive."]
    if not payload["trailing_enabled"]:
        lines.append("  Mode: trailing disabled (effective retracement <= 0); passive recursive orders")
        lines.append(
            "  Passive analytical reference from position price and signed threshold "
            f"{_fmt_pct(payload['threshold_fraction'], signed=True)} -> "
            f"{_fmt_number(geometry['passive_reference_price'])}"
        )
        lines.append("  Rust then clamps this reference against the current bid/ask before rounding.")
    elif geometry["threshold_gate_active"]:
        lines.append(
            f"  Threshold: {_fmt_pct(payload['threshold_fraction'])} {geometry['threshold_direction']} "
            f"position price -> {_fmt_number(geometry['threshold_price'])}"
        )
        lines.append(
            f"  Retracement: {_fmt_pct(payload['retracement_fraction'])} "
            f"{geometry['retracement_direction']} the running extreme"
        )
        lines.append(
            "  If reversal starts exactly at the threshold: confirmation -> "
            f"{_fmt_number(geometry['nominal_confirmation_price'])} "
            f"({_fmt_pct(geometry['nominal_confirmation_pct_from_position'], signed=True)} vs position)"
        )
        lines.append(
            "  Emitted-order reference after both conditions: "
            f"{_fmt_number(geometry['order_reference_price'])} "
            f"({_fmt_pct(geometry['order_reference_pct_from_position'], signed=True)} vs position)"
        )
    else:
        lines.append(
            f"  Threshold: {_fmt_pct(payload['threshold_fraction'], signed=True)}; gate is active immediately"
        )
        lines.append(
            f"  Retracement: {_fmt_pct(payload['retracement_fraction'])} "
            f"{geometry['retracement_direction']} the running extreme; no fixed target price"
        )
    if payload["trailing_enabled"]:
        lines.append("  Actual confirmation follows the running low/high, not a permanently fixed threshold target.")
    return lines


def render_report(result: Mapping[str, Any]) -> str:
    position = result["position"]
    size_text = f"{_fmt_number(position['size'])} @ " if position["size"] is not None else ""
    lines = [
        f"Trailing inspection: {result['symbol']} {result['pside']}",
        f"Position: {size_text}{_fmt_number(position['price'])}",
        (
            f"Wallet exposure: {_fmt_pct(result['wallet_exposure'])} / effective limit "
            f"{_fmt_pct(result['effective_wallet_exposure_limit_ratio'])} "
            f"(ratio {_fmt_pct(result['wallet_exposure_ratio'])})"
        ),
        (
            f"Log-range EMA: 1m {_fmt_pct(result['log_range_ema_1m'])}, "
            f"1h {_fmt_pct(result['log_range_ema_1h'])}"
        ),
        f"Parameters: {result['parameter_source']}",
    ]
    if result["overridden_parameters"]:
        lines.extend(
            textwrap.wrap(
                ", ".join(result["overridden_parameters"]),
                width=100,
                initial_indent="Overrides: ",
                subsequent_indent="           ",
            )
        )

    entry = result["entry"]
    lines.extend(["", "ENTRY"])
    lines.extend(_format_adjustment("Threshold", entry["threshold_adjustment"]))
    lines.append(
        f"  Effective threshold: {_fmt_pct(entry['threshold_base_fraction'])} + "
        f"{_fmt_pct(entry['threshold_adjustment']['effective'])} = {_fmt_pct(entry['threshold_fraction'])}"
    )
    lines.extend(_format_adjustment("Retracement", entry["retracement_adjustment"]))
    lines.append(
        f"  Effective retracement: {_fmt_pct(entry['retracement_base_fraction'])} + "
        f"{_fmt_pct(entry['retracement_adjustment']['effective'])} = {_fmt_pct(entry['retracement_fraction'])}"
    )
    lines.extend(_format_geometry("entry", entry))

    close = result["close"]
    close_terms = close["threshold_terms"]
    lines.extend(["", "CLOSE"])
    lines.append(
        "  Threshold (additive): "
        f"base {_fmt_pct(close_terms['base'], signed=True)} "
        f"+ WE {_fmt_pct(close_terms['wallet_exposure_term'], signed=True)} "
        f"+ 1h {_fmt_pct(close_terms['log_range_1h_term'], signed=True)} "
        f"+ 1m {_fmt_pct(close_terms['log_range_1m_term'], signed=True)} "
        f"= {_fmt_pct(close['threshold_fraction'], signed=True)}"
    )
    lines.extend(_format_adjustment("Retracement", close["retracement_adjustment"]))
    lines.append(
        f"  Effective retracement: {_fmt_pct(close['retracement_base_fraction'])} + "
        f"{_fmt_pct(close['retracement_adjustment']['effective'])} = {_fmt_pct(close['retracement_fraction'])}"
    )
    lines.extend(_format_geometry("close", close))
    lines.extend(
        [
            "",
            "Percent inputs use config ratios: 0.01 = 1%.",
            "Prices are analytical trigger/reference prices before tick rounding, bid/ask limits, or EMA gating.",
        ]
    )
    return "\n".join(lines)


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    rendered = [
        "  " + "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)),
        "  " + "  ".join("-" * width for width in widths),
    ]
    for row in rows:
        rendered.append(
            "  "
            + "  ".join(
                value.ljust(widths[index]) if index == 0 else value.rjust(widths[index])
                for index, value in enumerate(row)
            )
        )
    return rendered


def _scenario_price(value: float | None, *, fallback: str = "-") -> str:
    if value is None:
        return fallback
    if value == 0.0:
        return "0.0000"
    magnitude = math.floor(math.log10(abs(value)))
    if magnitude >= -3:
        return f"{value:.4f}"
    if magnitude >= -8:
        return f"{value:.{-magnitude + 4}f}"
    return f"{value:.6g}"


def _scenario_input_pct(value: float) -> str:
    return f"{value * 100.0:.10g}"


def _scenario_runtime_path(
    side: Mapping[str, Any],
    kind: str,
    payload: Mapping[str, Any],
    exposure_ratio: float,
) -> str:
    context = side.get("context")
    if context:
        if not context["active"]:
            return "side disabled"
        forced_mode = context.get("forced_mode", "normal")
        hsl_enabled = context.get("hsl_enabled", False)
        if forced_mode in {"panic", "manual"} and not hsl_enabled:
            return f"{forced_mode} dormant"
        if kind == "entry" and forced_mode == "tp_only" and not hsl_enabled:
            return "tp_only blocked"
    if payload["distance_deferred"]:
        return "zero distance deferred"
    if kind == "entry":
        if payload.get("inactive_reason") in {
            "unreachable_long_threshold",
            "unreachable_short_retracement",
        }:
            return "unreachable"
        if payload.get("inactive_reason") == "exposure_cap":
            return "exposure-capped"
        if context is None:
            return "context unknown"
        qualifiers = []
        if context.get("hsl_enabled", False):
            qualifiers.append("HSL-dependent")
            if context.get("forced_mode", "normal") != "normal":
                forced_mode = context["forced_mode"]
                qualifiers.append(
                    f"{forced_mode} fallback blocks entry"
                    if forced_mode in {"panic", "manual", "tp_only"}
                    else f"{forced_mode} fallback"
                )
        qualifiers.append("portfolio-dependent")
        return " / ".join(qualifiers) if qualifiers else "re-entry"
    if context is None:
        return "context unknown"
    qualifiers = []
    if payload.get("preceded_by") == "position_exposure_enforcer":
        qualifiers.append("WEL-first")
    if context.get("hsl_enabled", False):
        qualifiers.append("HSL-dependent")
        if context.get("forced_mode", "normal") != "normal":
            qualifiers.append(f"{context['forced_mode']} fallback")
    if context.get("total_exposure_enforcer_enabled", False):
        qualifiers.append("TWEL-dependent")
    if _unstuck_active(context) and exposure_ratio > context.get("unstuck_exposure_trigger_ratio", 0.0):
        qualifiers.append("unstuck-dependent")
    if context["loss_gate_enabled"]:
        qualifiers.append("PnL-gated")
    if payload.get("inactive_reason") in {
        "unreachable_short_threshold",
        "unreachable_long_retracement",
    }:
        qualifiers.append("strategy unreachable")
    return " / ".join(qualifiers) if qualifiers else "strategy close"


def _scenario_rows(side: Mapping[str, Any], kind: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for scenario in side["scenarios"]:
        payload = scenario[kind]
        geometry = payload["geometry"]
        runtime_path = _scenario_runtime_path(
            side, kind, payload, scenario["exposure_ratio"]
        )
        if payload.get("post_reduction_geometry") == "requires_runtime_sizing_inputs":
            confirmation = "post-WE varies"
            threshold_price = "post-WE varies"
            order_reference = "post-WE varies"
        elif payload.get("inactive_reason") in {
            "unreachable_long_threshold",
            "unreachable_short_threshold",
            "unreachable_short_retracement",
            "unreachable_long_retracement",
        }:
            confirmation = "n/a"
            threshold_price = "unreachable"
            order_reference = "n/a"
        elif payload["distance_deferred"]:
            confirmation = threshold_price = order_reference = "deferred"
        elif not payload["trailing_enabled"]:
            confirmation = "passive"
            threshold_price = "n/a"
            order_reference = _scenario_price(geometry["passive_reference_price"])
        elif not geometry["threshold_gate_active"]:
            confirmation = "extreme-based"
            threshold_price = "immediate"
            order_reference = "market"
        else:
            confirmation = _scenario_price(geometry["nominal_confirmation_price"])
            threshold_price = _scenario_price(geometry["threshold_price"])
            order_reference = _scenario_price(geometry["order_reference_price"])
        rows.append(
            [
                scenario["log_range_label"],
                f"{_scenario_input_pct(scenario['log_range_ema_1m'])}/"
                f"{_scenario_input_pct(scenario['log_range_ema_1h'])}%",
                f"{_scenario_input_pct(scenario['exposure_ratio'])}%",
                _fmt_pct(payload["threshold_fraction"], signed=kind == "close"),
                threshold_price,
                _fmt_pct(payload["retracement_fraction"]),
                confirmation,
                order_reference,
                runtime_path,
            ]
        )
    return rows


def _parameter_summary(side: Mapping[str, Any], kind: str) -> list[str]:
    params = side["parameters"][kind]
    threshold = (
        f"base {_fmt_pct(_finite_float(params.get('threshold_base_fraction', 0.0), 'threshold base'), signed=kind == 'close')}, "
        f"slopes WE {_finite_float(params.get('threshold_exposure_ratio_slope', 0.0), 'threshold WE'):g}, "
        f"1m {_finite_float(params.get('threshold_log_range_1m_slope', 0.0), 'threshold 1m'):g}, "
        f"1h {_finite_float(params.get('threshold_log_range_1h_slope', 0.0), 'threshold 1h'):g}"
    )
    retracement_parts = [
        f"base {_fmt_pct(_finite_float(params.get('retracement_base_fraction', 0.0), 'retracement base'))}"
    ]
    if kind == "entry":
        retracement_parts.append(
            f"WE {_finite_float(params.get('retracement_exposure_ratio_slope', 0.0), 'retracement WE'):g}"
        )
    retracement_parts.extend(
        [
            f"1m {_finite_float(params.get('retracement_log_range_1m_slope', 0.0), 'retracement 1m'):g}",
            f"1h {_finite_float(params.get('retracement_log_range_1h_slope', 0.0), 'retracement 1h'):g}",
        ]
    )
    return [f"  Threshold params: {threshold}", f"  Retracement params: {', '.join(retracement_parts)}"]


def render_overview(result: Mapping[str, Any]) -> str:
    lines = [
        "Trailing behavior overview",
        f"Parameters: {result['parameter_source']}",
        f"Price anchor (average position price): {_fmt_number(result['price_anchor'])}",
        "Scenario cells use log-range EMA values as 1m/1h percentages and exposure as WE / effective WEL.",
        "Entry distance = base + max(0, 1m term + 1h term + exposure term).",
        "Close threshold = base + 1m term + 1h term + exposure term; close retracement has no exposure term.",
    ]
    headers = (
        "Vol",
        "1m/1h",
        "WE/WEL",
        "Threshold",
        "T price",
        "Retrace",
        "R confirm*",
        "Order ref*",
        "Runtime path",
    )
    for pside, side in result["sides"].items():
        classification = side["classification"]
        context = side["context"]
        lines.extend(["", f"{pside.upper()} — BEHAVIOR"])
        lines.append(f"  {classification['basis']}")
        lines.extend(f"  {comment}" for comment in classification["overall_comments"])
        if context:
            lines.append(
                "  Log-range EMA spans: "
                f"{context['log_range_ema_span_minutes']:g} minutes, "
                f"{context['log_range_ema_span_1h_candles']:g} one-hour candles."
            )
        if side["overridden_parameters"]:
            lines.append("  Overrides: " + ", ".join(side["overridden_parameters"]))

        lines.extend(["", f"  RE-ENTRY / ADD — {classification['entry_headline']}"])
        lines.extend(_parameter_summary(side, "entry"))
        lines.extend(f"  • {comment}" for comment in classification["entry_comments"])
        lines.extend(_format_table(headers, _scenario_rows(side, "entry")))

        lines.extend(["", f"  CLOSE — {classification['close_headline']}"])
        lines.extend(_parameter_summary(side, "close"))
        lines.extend(f"  • {comment}" for comment in classification["close_comments"])
        lines.extend(_format_table(headers, _scenario_rows(side, "close")))

    lines.extend(
        [
            "",
            "* R confirm is the nominal price if reversal starts exactly at T price. In reality, "
            "confirmation follows the running low/high, so a farther extreme moves the trigger.",
            "* Order ref is Rust's analytical emitted-order reference after both conditions pass; "
            "the live price is also constrained by bid/ask, tick rounding, sizing, exposure caps, and EMA gating.",
            "* Re-entry/add rows apply only after the position reaches at least 80% of the calculated "
            "initial-entry quantity. While flat, an eligible side may submit the normal initial entry; "
            "below that 80% boundary, it submits a partial initial entry. In one-way mode, if both sides "
            "are flat and eligible for the same coin, Rust uses EMA-band distance to permit only one "
            "initial side. Both initial paths bypass trailing "
            "threshold/retracement and use the initial bid/ask price, optionally pushed farther from "
            "market by the configured initial-entry EMA gate.",
            "* A RE-ENTRY / ADD row marked 'exposure-capped' emits no entry: passive entries stop at "
            "99.9% of effective WEL, while trailing entries stop only when strictly above 99.9%.",
            "* A CLOSE runtime path containing 'WEL-first' remains relevant: a next-close request returns "
            "the reducer first, while expanded ideal-order generation simulates its fill and may then "
            "include strategy closes whose WE-weighted threshold is recomputed after reduction. The "
            "threshold/retracement percentages shown are pre-reducer examples; post-reduction prices "
            "cannot be inferred without balance, position, exchange-step, and minimum-quantity inputs.",
            "* A RE-ENTRY / ADD row marked 'portfolio-dependent' passed the per-position calculation, "
            "but the account-wide total-exposure gate may crop or remove it using all positions on that side.",
            "* A long RE-ENTRY / ADD row marked 'unreachable' has a threshold of at least 100%: "
            "the passive price is non-positive, and a positive market cannot cross the trailing target.",
            "* A short CLOSE row marked 'unreachable' has a threshold of at least 100%: its target "
            "price is non-positive, so a positive market cannot satisfy the trailing threshold.",
            "* A short RE-ENTRY / ADD or long CLOSE row marked 'unreachable' has retracement of at "
            "least 100%: Rust requires a positive trailing low below a non-positive fraction of the "
            "running high, which a positive-priced market cannot satisfy.",
            "* 'HSL-dependent' means the configured equity hard stop may block entries or replace "
            "strategy closes according to live drawdown state that this offline report cannot observe.",
            "* WEL, TWEL, unstuck, and panic protective paths are competing reducer candidates. "
            "Finalization keeps at most one per coin and position side rather than summing their "
            "quantities; panic wins, otherwise the largest loss-admissible candidate is selected.",
            "* A CLOSE runtime path containing 'TWEL-dependent' may coexist with an account-wide "
            "repair close. Which position is reduced and by how much requires full same-side portfolio state.",
            "* 'unstuck-dependent' means auto-unstuck may become the selected protective reducer when "
            "its realized-PnL allowance, position conditions, and any enabled EMA gate pass.",
            "* 'PnL-gated' means the realized-loss batch gate may remove losing strategy or protective "
            "closes after projected PnL and fees are evaluated against account-wide allowance.",
            "* 'context unknown' is used for strategy-default reports without a config; no claim is "
            "made about live side enablement or orchestration/risk paths.",
            "* With close trailing enabled, a non-positive threshold is immediate: trailing is "
            "armed from position open. With close trailing disabled, the row is passive and no "
            "extrema or reversal confirmation participate.",
            "* Trailing extrema reset after every fill for the same coin and position side.",
            "* Categories are descriptive heuristics for intuition, not trading-quality judgments.",
            "Percent inputs use config ratios: 0.01 = 1%.",
        ]
    )
    return "\n".join(lines)


def _parse_exposure_ratios(value: str) -> tuple[float, ...]:
    try:
        ratios = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated ratios, e.g. 0,0.5,0.9") from exc
    if not ratios or any(not math.isfinite(item) or item < 0.0 for item in ratios):
        raise argparse.ArgumentTypeError("exposure ratios must be finite and non-negative")
    return ratios


def _parse_log_range_scenarios(value: str) -> tuple[tuple[str, float, float], ...]:
    scenarios = []
    try:
        for raw_scenario in value.split(","):
            label, vol_1m, vol_1h = (item.strip() for item in raw_scenario.split(":"))
            if not label:
                raise ValueError
            values = float(vol_1m), float(vol_1h)
            if any(not math.isfinite(item) or item < 0.0 for item in values):
                raise ValueError
            scenarios.append((label, *values))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected label:1m:1h scenarios, e.g. quiet:0.001:0.0005,high:0.015:0.0075"
        ) from exc
    if not scenarios:
        raise argparse.ArgumentTypeError("at least one log-range scenario is required")
    return tuple(scenarios)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="passivbot tool trailing-inspect",
        allow_abbrev=False,
        description=(
            "Inspect trailing_martingale entry and close thresholds without starting a bot. "
            "Percent inputs use config ratios (0.01 = 1%)."
        ),
        formatter_class=_HelpFormatter,
        epilog=(
            "Example:\n"
            "  passivbot tool trailing-inspect path/to/config.json\n"
            "  passivbot tool trailing-inspect path/to/config.json --price-anchor 250\n\n"
            "Detailed single-scenario mode (backward compatible):\n"
            "  passivbot tool trailing-inspect --symbol COIN --side long "
            "--position-size 150 --position-price 20 --wallet-exposure 0.6 "
            "--effective-wallet-exposure-limit-ratio 0.9 --log-range-ema-1m 0.007 "
            "--log-range-ema-1h 0.0033\n\n"
            "A positional config path is preferred; --config remains available for compatibility. "
            "Any parameter flag below overrides the config/default value."
        ),
    )
    parser.add_argument(
        "config_path",
        nargs="?",
        help="Canonical config to inspect; omit to inspect Rust-owned defaults",
    )
    state = parser.add_argument_group("position and market state")
    state.add_argument("--symbol", default="COIN", help="Display label only")
    state.add_argument(
        "--side",
        choices=("long", "short", "both"),
        default=None,
        help="Overview defaults to both sides; detailed mode defaults to long",
    )
    state.add_argument("--position-size", type=float, default=None, help="Display-only position size")
    state.add_argument(
        "--price-anchor",
        "--position-price",
        dest="price_anchor",
        type=float,
        default=None,
        help="Average position price used for example trigger geometry (overview default: 100)",
    )
    state.add_argument("--wallet-exposure", type=float, default=None, help="Current WE ratio")
    state.add_argument(
        "--effective-wallet-exposure-limit-ratio",
        type=float,
        default=None,
        help="Effective per-position WEL used by the strategy",
    )
    state.add_argument("--log-range-ema-1m", type=float, default=None)
    state.add_argument("--log-range-ema-1h", type=float, default=None)
    state.add_argument(
        "--config",
        default=None,
        help="Legacy alternative to the positional config path",
    )
    state.add_argument(
        "--exposure-ratios",
        type=_parse_exposure_ratios,
        default=DEFAULT_EXPOSURE_RATIOS,
        help="Overview WE/WEL examples as comma-separated ratios",
    )
    state.add_argument(
        "--log-range-scenarios",
        type=_parse_log_range_scenarios,
        default=DEFAULT_LOG_RANGE_SCENARIOS,
        help="Overview examples as comma-separated label:1m:1h triples",
    )
    state.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    entry_threshold = parser.add_argument_group("entry threshold overrides")
    entry_threshold.add_argument("--entry-threshold-base-fraction", dest="entry_threshold_base_fraction", type=float)
    entry_threshold.add_argument("--entry-threshold-exposure-ratio-slope", type=float)
    entry_threshold.add_argument("--entry-threshold-log-range-1h-slope", type=float)
    entry_threshold.add_argument("--entry-threshold-log-range-1m-slope", type=float)
    entry_retracement = parser.add_argument_group("entry retracement overrides")
    entry_retracement.add_argument("--entry-retracement-base-fraction", dest="entry_retracement_base_fraction", type=float)
    entry_retracement.add_argument("--entry-retracement-exposure-ratio-slope", type=float)
    entry_retracement.add_argument("--entry-retracement-log-range-1h-slope", type=float)
    entry_retracement.add_argument("--entry-retracement-log-range-1m-slope", type=float)
    close_threshold = parser.add_argument_group("close threshold overrides")
    close_threshold.add_argument("--close-threshold-base-fraction", dest="close_threshold_base_fraction", type=float)
    close_threshold.add_argument("--close-threshold-exposure-ratio-slope", type=float)
    close_threshold.add_argument("--close-threshold-log-range-1h-slope", type=float)
    close_threshold.add_argument("--close-threshold-log-range-1m-slope", type=float)
    close_retracement = parser.add_argument_group("close retracement overrides")
    close_retracement.add_argument("--close-retracement-base-fraction", dest="close_retracement_base_fraction", type=float)
    close_retracement.add_argument("--close-retracement-log-range-1h-slope", type=float)
    close_retracement.add_argument("--close-retracement-log-range-1m-slope", type=float)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.config_path and args.config and args.config_path != args.config:
            raise ValueError("positional config path and --config name different files")
        config_path = args.config_path or args.config
        detailed_mode = any(
            value is not None
            for value in (
                args.position_size,
                args.wallet_exposure,
                args.effective_wallet_exposure_limit_ratio,
                args.log_range_ema_1m,
                args.log_range_ema_1h,
            )
        )
        if detailed_mode:
            if args.side == "both":
                raise ValueError("detailed single-scenario mode requires --side long or --side short")
            if (
                args.wallet_exposure is None
                or args.effective_wallet_exposure_limit_ratio is None
            ):
                raise ValueError(
                    "detailed single-scenario mode requires both --wallet-exposure and "
                    "--effective-wallet-exposure-limit-ratio"
                )
            if args.price_anchor is None:
                raise ValueError(
                    "detailed single-scenario mode requires an explicit --position-price"
                )
            pside = args.side or "long"
            params, source = load_parameter_source(config_path, pside)
            overridden = apply_parameter_overrides(params, args)
            result = inspect_trailing(
                symbol=args.symbol,
                pside=pside,
                position_price=args.price_anchor,
                position_size=args.position_size,
                wallet_exposure=args.wallet_exposure,
                effective_wallet_exposure_limit_ratio=args.effective_wallet_exposure_limit_ratio,
                log_range_ema_1m=(
                    args.log_range_ema_1m if args.log_range_ema_1m is not None else 0.0
                ),
                log_range_ema_1h=(
                    args.log_range_ema_1h if args.log_range_ema_1h is not None else 0.0
                ),
                params=params,
                parameter_source=source,
                overridden_parameters=overridden,
            )
        else:
            psides = (args.side,) if args.side in {"long", "short"} else ("long", "short")
            sources, source = load_overview_sources(config_path, psides)
            overridden_by_side = {}
            for pside in psides:
                overridden_by_side[pside] = apply_parameter_overrides(
                    sources[pside]["params"], args
                )
            result = build_overview(
                sources=sources,
                parameter_source=source,
                price_anchor=args.price_anchor if args.price_anchor is not None else 100.0,
                log_range_scenarios=args.log_range_scenarios,
                exposure_ratios=args.exposure_ratios,
                overridden_parameters=overridden_by_side,
            )
        if args.json:
            output = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
        elif result.get("mode") == "overview":
            output = render_overview(result)
        else:
            output = render_report(result)
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
