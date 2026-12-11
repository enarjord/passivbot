from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from typing import Any

import passivbot_rust as pbr



BOT_POSITION_SIDES = ("long", "short")
DEFAULT_STRATEGY_KIND = "trailing_martingale"
EMA_ANCHOR_STRATEGY_KIND = "ema_anchor"


def _strategy_metadata_error(exc: Exception) -> RuntimeError:
    return RuntimeError(
        "Rust strategy metadata is unavailable or stale. Rebuild the Rust extension with "
        "`cd passivbot-rust && maturin develop --release && cd ..`, then retry."
    )


def _set_path(mapping: dict, path: tuple[str, ...], value: Any) -> None:
    current = mapping
    for part in path[:-1]:
        next_value = current.get(part)
        if not isinstance(next_value, dict):
            next_value = {}
            current[part] = next_value
        current = next_value
    current[path[-1]] = deepcopy(value)


@lru_cache(maxsize=1)
def get_supported_strategy_kinds() -> tuple[str, ...]:
    try:
        kinds = pbr.get_strategy_kinds()
    except AttributeError as exc:
        raise _strategy_metadata_error(exc) from exc
    except Exception as exc:
        raise _strategy_metadata_error(exc) from exc
    normalized = tuple(str(kind).strip().lower() for kind in kinds if str(kind).strip())
    if not normalized:
        raise RuntimeError("Rust strategy metadata returned no supported strategy kinds")
    return normalized


def normalize_strategy_kind(value) -> str:
    kind = str(value or DEFAULT_STRATEGY_KIND).strip().lower()
    normalized = kind or DEFAULT_STRATEGY_KIND
    supported = get_supported_strategy_kinds()
    if normalized not in supported:
        allowed = ", ".join(sorted(supported))
        raise ValueError(f"unsupported strategy kind {normalized!r}; expected one of {{{allowed}}}")
    return normalized


@lru_cache(maxsize=None)
def get_strategy_spec(strategy_kind: str = DEFAULT_STRATEGY_KIND) -> dict:
    normalized_kind = normalize_strategy_kind(strategy_kind)
    try:
        spec = pbr.get_strategy_spec(normalized_kind)
    except AttributeError as exc:
        raise _strategy_metadata_error(exc) from exc
    except ValueError:
        raise
    except Exception as exc:
        raise _strategy_metadata_error(exc) from exc
    if not isinstance(spec, dict):
        raise RuntimeError(
            f"Rust strategy metadata for {normalized_kind!r} must be a dict; "
            f"got {type(spec).__name__}"
        )
    spec = deepcopy(spec)
    paths = set()
    for parameter in [*spec.get("parameters", []), *spec.get("fixed_parameters", [])]:
        path = tuple(parameter.get("config_path", ()))
        if len(path) >= 3 and path[0] == "strategy":
            if path in paths:
                raise ValueError(f"conflicting strategy metadata path {'.'.join(path)}")
            paths.add(path)
    return spec


def _strategy_leaf_path(param: dict) -> tuple[str, ...] | None:
    config_path = tuple(param.get("config_path", ()))
    if len(config_path) < 3 or config_path[0] != "strategy" or config_path[1] not in BOT_POSITION_SIDES:
        return None
    return tuple(str(part) for part in config_path[2:])


# Tables derived from the cached native spec. Each entry keeps the spec it was
# derived from, so clearing or replacing that spec cache rebuilds the table.
_param_keys_cache: dict[str, tuple[dict, tuple[str, ...]]] = {}
_defaults_cache: dict[str, tuple[dict, dict]] = {}


def get_strategy_param_keys(strategy_kind: str) -> tuple[str, ...]:
    normalized_kind = normalize_strategy_kind(strategy_kind)
    spec = get_strategy_spec(normalized_kind)
    cached = _param_keys_cache.get(normalized_kind)
    if cached is not None and cached[0] is spec:
        return cached[1]
    keys: list[str] = []
    for param in [*spec.get("parameters", []), *spec.get("fixed_parameters", [])]:
        if not isinstance(param, dict):
            continue
        leaf_path = _strategy_leaf_path(param)
        if leaf_path is not None:
            keys.append(".".join(leaf_path))
    result = tuple(dict.fromkeys(keys))
    _param_keys_cache[normalized_kind] = (spec, result)
    return result


def get_strategy_defaults(strategy_kind: str) -> dict:
    return deepcopy(strategy_defaults_view(strategy_kind))


def strategy_defaults_view(strategy_kind: str) -> dict:
    """Return the shared per-side default tree; callers must copy before mutating."""
    normalized_kind = normalize_strategy_kind(strategy_kind)
    spec = get_strategy_spec(normalized_kind)
    cached = _defaults_cache.get(normalized_kind)
    if cached is not None and cached[0] is spec:
        return cached[1]
    result = {pside: {} for pside in BOT_POSITION_SIDES}
    for param in [*spec.get("parameters", []), *spec.get("fixed_parameters", [])]:
        if not isinstance(param, dict):
            continue
        pside = param.get("side")
        leaf_path = _strategy_leaf_path(param)
        if pside not in BOT_POSITION_SIDES or leaf_path is None:
            continue
        if "default" not in param:
            raise RuntimeError(
                f"Rust strategy metadata for {normalized_kind!r} is missing default for "
                f"{param.get('optimize_key')!r}"
            )
        _set_path(result[pside], leaf_path, param["default"])
    _defaults_cache[normalized_kind] = (spec, result)
    return result


def get_all_strategy_defaults() -> dict:
    defaults_by_kind = {
        kind: get_strategy_defaults(kind)
        for kind in get_supported_strategy_kinds()
    }
    return {
        pside: {kind: deepcopy(defaults[pside]) for kind, defaults in defaults_by_kind.items()}
        for pside in BOT_POSITION_SIDES
    }


def get_common_strategy_defaults() -> dict:
    """Read the deliberately common native metadata, never choose a profile.

    Metadata still supplies directional records for stable native IDs. Their
    common defaults must agree before one authored global profile is emitted.
    """
    result = {}
    for kind in get_supported_strategy_kinds():
        defaults = get_strategy_defaults(kind)
        if defaults["long"] != defaults["short"]:
            raise RuntimeError(f"{kind} metadata must declare identical common side defaults")
        result[kind] = deepcopy(defaults["long"])
    return result


def get_strategy_optimize_bounds(strategy_kind: str) -> dict:
    normalized_kind = normalize_strategy_kind(strategy_kind)
    spec = get_strategy_spec(normalized_kind)
    result = {pside: {} for pside in BOT_POSITION_SIDES}
    for param in spec.get("parameters", []):
        if not isinstance(param, dict):
            continue
        pside = param.get("side")
        leaf_path = _strategy_leaf_path(param)
        if pside not in BOT_POSITION_SIDES or leaf_path is None:
            continue
        if "bounds" not in param:
            raise RuntimeError(
                f"Rust strategy metadata for {normalized_kind!r} is missing bounds for "
                f"{param.get('optimize_key')!r}"
            )
        _set_path(result[pside], leaf_path, list(param["bounds"]))
    return result


def get_all_strategy_optimize_bounds() -> dict:
    bounds_by_kind = {
        kind: get_strategy_optimize_bounds(kind)
        for kind in get_supported_strategy_kinds()
    }
    return {
        pside: {kind: deepcopy(bounds[pside]) for kind, bounds in bounds_by_kind.items()}
        for pside in BOT_POSITION_SIDES
    }


_optimize_path_cache = {}


def strategy_optimize_key_path_map(strategy_kind: str) -> dict[str, tuple[str, ...]]:
    normalized_kind = normalize_strategy_kind(strategy_kind)
    spec = get_strategy_spec(normalized_kind)
    cached = _optimize_path_cache.get(normalized_kind)
    if cached is not None and cached[0] is spec:
        return dict(cached[1])
    mapping: dict[str, tuple[str, ...]] = {}
    for param in spec.get("parameters", []):
        if not isinstance(param, dict):
            continue
        optimize_key = param.get("optimize_key")
        config_path = tuple(param.get("config_path", ()))
        if not isinstance(optimize_key, str):
            continue
        if len(config_path) >= 3 and config_path[0] == "strategy" and config_path[1] in BOT_POSITION_SIDES:
            mapping[optimize_key] = (
                "bot",
                str(config_path[1]),
                "strategy",
                normalized_kind,
                *(str(part) for part in config_path[2:]),
            )
    # Immutable paths may be reused; callers still own each returned mapping.
    _optimize_path_cache[normalized_kind] = (spec, tuple(mapping.items()))
    return mapping


def strategy_field_names_by_side(strategy_kind: str) -> dict[str, set[str]]:
    spec = get_strategy_spec(strategy_kind)
    fields = {pside: set() for pside in BOT_POSITION_SIDES}
    for param in [*spec.get("parameters", []), *spec.get("fixed_parameters", [])]:
        if not isinstance(param, dict):
            continue
        side = param.get("side")
        name = param.get("name")
        if side in fields and isinstance(name, str):
            fields[side].add(name)
    return fields
