"""Pure migration from the pre-additive v9 volatility-distance parameterization."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Distance:
    section: tuple
    prefix: str
    base_default: float
    coefficients: tuple
    signed: bool = False

    @property
    def base(self):
        return self.prefix + ("_fraction" if self.prefix == "offset" else "_base_fraction")

    def defaults(self):
        terms = ("log_range_1h", "log_range_1m", "exposure_ratio")
        return {
            self.base: self.base_default,
            **{f"{self.prefix}_{term}_coefficient": value
               for term, value in zip(terms, self.coefficients)},
        }


# Frozen from the pre-change strategy parameter seeds. Sparse old configs must
# keep their historical meaning after the runtime switches to additive defaults.
TM = ("trailing_martingale",)
DISTANCES = (
    Distance(TM + ("entry",), "threshold", .037889696, (5.2149163, 18.159537, 2.1248844)),
    Distance(TM + ("entry",), "retracement", .00087551751, (23.252683, 33.653735, .32397689)),
    Distance(TM + ("close",), "threshold", -.0023059504, (.48374635, 4.8845369, -.00059250011), True),
    Distance(TM + ("close",), "retracement", .0057398883, (21.225923, 56.269795)),
    Distance(("ema_anchor",), "offset", .002, (0., 0.)),
)


def _new(name):
    if name == "offset_fraction":
        return "offset_base"
    if name.endswith("_base_fraction"):
        return name.removesuffix("_fraction")
    return name.removesuffix("_coefficient") + "_slope" if name.endswith("_coefficient") else name


_FIELDS = {}
_FLAT = {}
for group in DISTANCES:
    for old in group.defaults():
        for name in (old, _new(old)):
            _FIELDS[("strategy", *group.section, name)] = (group, name)
            _FLAT["_".join((*group.section[1:], name))] = (group, name)


def _match(parts, optimizer):
    """Return canonical layer, distance and field independent of authoring syntax."""
    coin = None
    if parts[:1] == ("coin_overrides",) and len(parts) >= 3:
        coin, parts = parts[1], parts[2:]
    if parts[:1] == ("bot",):
        parts = parts[1:]
    elif not optimizer:
        return
    if not parts:
        return
    if optimizer and len(parts) == 1:
        side, _, flat = parts[0].partition("_")
        field = _FLAT.get(flat)
    else:
        side = parts[0]
        field = _FIELDS.get(parts[1:])
    if side in ("global", "long", "short") and field:
        return (coin, side), *field


@dataclass
class Field:
    parent: dict
    key: str
    path: str
    value: object


def _leaves(node, parts=(), path="", *, optimizer=False):
    if isinstance(node, dict):
        for key, value in node.items():
            if not isinstance(key, str):
                continue
            current = f"{path}.{key}" if path else key
            full = parts + tuple(key.split("."))
            if not parts and not optimizer and full[0] not in ("bot", "coin_overrides"):
                continue
            if isinstance(value, dict):
                yield from _leaves(value, full, current, optimizer=optimizer)
            else:
                yield full, Field(node, key, current, value)


def _collect(node, path="", optimizer=False):
    index = defaultdict(dict)
    for parts, ref in _leaves(node, path=path, optimizer=optimizer):
        match = _match(parts, optimizer)
        if match:
            layer, group, name = match
            previous = index[layer, group].get(name)
            if previous:
                raise ValueError(f"Duplicate volatility field: {previous.path} and {ref.path}")
            index[layer, group][name] = ref
    return index


def _contexts(config):
    if not isinstance(config, dict):
        return
    yield "", config, False
    opt = config.get("optimize", {})
    if isinstance(opt, dict):
        for key in ("fixed_runtime_overrides", "bounds"):
            yield "optimize." + key, opt.get(key, {}), key == "bounds"
    bt = config.get("backtest", {})
    if not isinstance(bt, dict):
        return
    for prefix, section in (("backtest", bt), ("backtest.suite", bt.get("suite", {}))):
        if not isinstance(section, dict) or not isinstance(section.get("scenarios"), list):
            continue
        for i, scenario in enumerate(section["scenarios"]):
            if isinstance(scenario, dict):
                yield f"{prefix}.scenarios[{i}].overrides", scenario.get("overrides", {}), False


def _selectors(config):
    opt = config.get("optimize")
    if not isinstance(opt, dict) or not isinstance(opt.get("fixed_params"), list):
        return
    items = opt["fixed_params"]
    for i, item in enumerate(items):
        if isinstance(item, str):
            parts = tuple(item.split("."))
            match = _match(parts, True)
            if match:
                yield i, item, [match]
                continue
            # Fixed selectors also allow suffixes and one-segment wildcards.
            matches = []
            for field, (group, name) in _FIELDS.items():
                if parts[-1] != name:
                    continue
                for side in ("global", "long", "short"):
                    target = ("bot", side, *field)
                    if len(parts) <= len(target) and all(
                        a in ("*", b) for a, b in zip(reversed(parts), reversed(target))
                    ):
                        matches.append(((None, side), group, name))
            if matches:
                yield i, item, matches


def find_pre_additive_volatility_paths(config, *, additional_inputs=()) -> list[str]:
    paths = set()
    for source in (config, *additional_inputs):
        if not isinstance(source, dict):
            continue
        for path, node, optimizer in _contexts(source):
            for parts, ref in _leaves(node, path=path, optimizer=optimizer):
                match = _match(parts, optimizer)
                if match and match[2] != _new(match[2]):
                    paths.add(ref.path)
        for i, item, matches in _selectors(source):
            name = matches[0][2]
            if name != _new(name):
                paths.add(f"optimize.fixed_params[{i}] ({item})")
    return sorted(paths)


def format_pre_additive_volatility_error(paths, *, resume=False) -> str:
    message = (
        f"Pre-change fields: {', '.join(paths)}. The volatility-scaling formula changed "
        "from multiplicative coefficients to additive slopes. Run "
        "passivbot tool migrate-config-v9 <input.json> <output.json> "
        "and backtest the converted config before live use."
    )
    if resume:
        message += " Resuming across this formula change is unsupported. Start a fresh optimization."
    return message


def reject_pre_additive_volatility_fields(config, *, additional_inputs=(), resume=False) -> None:
    paths = find_pre_additive_volatility_paths(config, additional_inputs=additional_inputs)
    if paths:
        raise ValueError(format_pre_additive_volatility_error(paths, resume=resume))


def nest_converted_volatility_bounds(config, changes):
    """Project converted flat optimizer IDs into the authored v9 bounds tree."""
    bounds = config.get("optimize", {}).get("bounds", {})
    for key in list(bounds):
        match = _match((key,), optimizer=True)
        if not match:
            continue
        (_, side), group, name = match
        path = (side, "strategy", *group.section, name)
        target = bounds
        for part in path[:-1]:
            target = target.setdefault(part, {})
        value = bounds.pop(key)
        if name in target:
            raise ValueError(f"optimize.bounds.{key} duplicates optimize.bounds.{'.'.join(path)}")
        target[name] = value
        changes.append(dict(path=f"optimize.bounds.{key}", old=value,
                            new={".".join(path): value}, reason="canonical v9 volatility bound path"))


def _check_mix(group, paths):
    old = [p for k, p in paths.items() if k != _new(k)]
    new = [p for k, p in paths.items() if k not in group.defaults()]
    if old and new:
        raise ValueError(f"Mixed volatility field names: {old[0]} and {new[0]}")


def _ancestors(layer):
    coin, side = layer
    yield None, "global"
    if side != "global":
        yield None, side
    if coin is not None:
        yield coin, "global"
        if side != "global":
            yield coin, side


def _num(value, path, *, nonnegative=False):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{path}: expected a finite numeric volatility parameter, got {value!r}")
    if nonnegative and value < 0:
        raise ValueError(f"{path}: expected a finite nonnegative distance base")
    return value


def _effective(group, layer, *indices):
    """Overlay each patch at its own layer before applying more specific layers."""
    result = group.defaults()
    paths = {k: k for k in result}
    for ancestor in _ancestors(layer):
        for index in indices:
            for name, ref in index.get((ancestor, group), {}).items():
                if name != _new(name):
                    result.pop(_new(name), None)
                    paths.pop(_new(name), None)
                result[name] = ref.value
                paths[name] = ref.path
    return result, paths


def _lookup_ancestor_ref(index, layer, group, name):
    found = None
    alt = _new(name)
    for ancestor in _ancestors(layer):
        fields = index.get((ancestor, group), {})
        if alt in fields:
            found = fields[alt]
        if name in fields:
            found = fields[name]
    return found


def _values(group, effective, paths, fallback_path):
    base_key = _new(group.base) if _new(group.base) in effective else group.base
    base_raw = effective[base_key]
    base_path = paths.get(base_key, fallback_path)
    if not group.signed:
        if group.prefix == "retracement":
            base = _num(base_raw, base_path)
            if base < 0:
                # Validate every authored coefficient before normalizing to grid mode.
                for name in group.defaults():
                    if name == group.base:
                        continue
                    target = _new(name)
                    key = target if target in effective else name
                    _num(effective[key], paths.get(key, fallback_path))
                # Pre-change runtime clamped retracement bases with .max(0) and took the
                # grid branch when <= 0; base=0 with zero slopes is exact.
                return {_new(name): 0.0 for name in group.defaults()}, True
        else:
            base = _num(base_raw, base_path, nonnegative=True)
    else:
        base = _num(base_raw, base_path)
    result = {}
    for name in group.defaults():
        target = _new(name)
        if target in effective:
            result[target] = _num(effective[target], paths.get(target, fallback_path))
        elif name == group.base or group.signed:
            result[target] = _num(effective[name], paths.get(name, fallback_path))
        else:
            coeff = _num(effective[name], paths.get(name, fallback_path))
            result[target] = base * coeff
    return result, False


def _bound(value, path, *, base=False):
    if type(value) in (int, float):
        v = _num(value, path, nonnegative=base)
        return v, v, None
    if not isinstance(value, (list, tuple)) or len(value) not in (1, 2, 3):
        raise ValueError(f"{path}: invalid volatility bound {value!r}")
    if len(value) == 1:
        v = _num(value[0], path, nonnegative=base)
        return v, v, None
    lo_raw, hi_raw = value[0], value[1]
    if type(lo_raw) not in (int, float) or type(hi_raw) not in (int, float):
        raise ValueError(f"{path}: invalid volatility bound {value!r}")
    if not isfinite(lo_raw) or not isfinite(hi_raw) or lo_raw > hi_raw or (base and lo_raw < 0):
        raise ValueError(f"{path}: invalid volatility bound {value!r}")
    step = None
    if len(value) == 3 and value[2] is not None:
        if type(value[2]) not in (int, float) or not isfinite(value[2]) or value[2] < 0:
            raise ValueError(f"{path}: invalid volatility bound {value!r}")
        step = value[2]
    return lo_raw, hi_raw, step


def _bound_for_side(bounds_idx, side, group, name):
    return _lookup_ancestor_ref(bounds_idx, (None, side), group, name)


def _bound_is_varying(bounds_idx, fixed_override_idx, layer, group, name):
    if _lookup_ancestor_ref(fixed_override_idx, layer, group, name) is not None:
        return False
    ref = _bound_for_side(bounds_idx, layer[1], group, name)
    if ref is None:
        return False
    lo, hi, _ = _bound(ref.value, ref.path, base=(name == group.base))
    return lo < hi


def _optimizer_effective_base_range(group, layer, root_idx, fixed_override_idx, bounds_idx):
    values, paths = _effective(group, layer, root_idx, fixed_override_idx)
    base = group.base
    stored_key = _new(base) if _new(base) in values else base
    stored_raw = _num(
        values[stored_key], paths.get(stored_key, base),
        nonnegative=(not group.signed and group.prefix != "retracement"),
    )
    stored = 0.0 if (not group.signed and group.prefix == "retracement" and stored_raw < 0) else stored_raw
    pinned = _lookup_ancestor_ref(fixed_override_idx, layer, group, base)
    if pinned is not None:
        p_raw = _num(
            pinned.value, pinned.path,
            nonnegative=(not group.signed and group.prefix != "retracement"),
        )
        p = 0.0 if (not group.signed and group.prefix == "retracement" and p_raw < 0) else p_raw
        return p, p, stored, pinned, _bound_for_side(bounds_idx, layer[1], group, base)
    base_ref = _bound_for_side(bounds_idx, layer[1], group, base)
    if base_ref is not None:
        lo, hi, _ = _bound(base_ref.value, base_ref.path, base=(not group.signed))
        return lo, hi, stored, None, base_ref
    return stored, stored, stored, None, None


def _bounds(group, layer, index, root_idx, fixed_override_idx):
    values, paths = _effective(group, layer, root_idx, fixed_override_idx)
    bounds = {}
    for ancestor in _ancestors(layer):
        for name, ref in index.get((ancestor, group), {}).items():
            if name != _new(name):
                bounds.pop(_new(name), None)
            bounds[name] = ref
    base = group.base
    base_ref = bounds.get(_new(base), bounds.get(base))
    output = {}
    approximate = {}
    if base_ref:
        _bound(base_ref.value, base_ref.path, base=(not group.signed))
        output[_new(base)] = base_ref.value
    if group.signed:
        for k, ref in bounds.items():
            _bound(ref.value, ref.path)
        return {_new(k): ref.value for k, ref in bounds.items()}, approximate
    lo, hi, stored_base, pinned_base, _ = _optimizer_effective_base_range(
        group, layer, root_idx, fixed_override_idx, index
    )
    for coeff in group.defaults():
        if coeff == base:
            continue
        slope = _new(coeff)
        if slope in bounds:
            _bound(bounds[slope].value, bounds[slope].path)
            output[slope] = bounds[slope].value
            continue
        ref = bounds.get(coeff)
        pinned_coeff = _lookup_ancestor_ref(fixed_override_idx, layer, group, coeff)
        if not ref:
            if slope in values or pinned_coeff is not None:
                continue
            c_val = _num(values[coeff], paths.get(coeff, coeff))
            if c_val == 0 or (not base_ref and pinned_base is None) or (lo == hi and lo == stored_base):
                continue
            c_lo, c_hi, c_step = c_val, c_val, None
        else:
            c_lo, c_hi, c_step = _bound(ref.value, ref.path)
        corners = [b * c for b in (lo, hi) for c in (c_lo, c_hi)]
        result = [min(corners), max(corners)]
        if lo != hi:
            approximate[slope] = "best_effort_bounds product-envelope approximation"
        elif c_step is not None and result[0] < result[1] and lo > 0:
            result.append(c_step * lo)
        output[slope] = result
    return output, approximate


def _store(name, value, *, fields, group, layer, node, path, optimizer, effective):
    old = next(k for k in group.defaults() if _new(k) == name)
    authored = name if name in fields else old
    if fields:
        # Keep the original syntax, including partially dotted keys and flat bounds.
        anchor = authored if authored in fields else next(iter(fields))
        ref = fields[anchor]
        parent = ref.parent
        key = ref.key.removesuffix(anchor) + name
        location = ref.path.removesuffix(anchor) + name
        if anchor == old and old != name:
            del parent[ref.key]
    else:
        # An independently inherited base or coefficient needs a side-specific slope.
        coin, side = layer
        parts = (["coin_overrides", coin] if coin else []) + ([] if optimizer else ["bot"])
        parts += [side, "strategy", *group.section, name]
        location = ".".join(([path] if path else []) + parts)
        parent = node
        if optimizer and any(k.startswith(("global_", "long_", "short_")) for k in node):
            key = "_".join([side, *group.section[1:], name])
            location = f"{path}.{key}"
        elif any("." in k for k in node):
            key = ".".join(parts)
        else:
            for part in parts[:-1]:
                parent = parent.setdefault(part, {})
            key = name
    previous = fields[authored].value if authored in fields else effective[old]
    parent[key] = value
    return dict(path=location, old=previous, new=value, reason=f"convert effective {old} to {name}")


def _check_all_mixes(root_idx, fixed_idx, bounds_idx, scenario_idxs, selector_groups):
    chains = [
        (root_idx,),
        (root_idx, fixed_idx),
        (root_idx, fixed_idx, bounds_idx),
        *((root_idx, fixed_idx, bounds_idx, s_idx) for _, _, s_idx in scenario_idxs),
    ]
    for chain in chains:
        keys = set()
        for idx in chain:
            keys.update(idx.keys())
        for layer, group in keys:
            merged = {}
            for ancestor in _ancestors(layer):
                for idx in chain:
                    for name, ref in idx.get((ancestor, group), {}).items():
                        merged[name] = ref.path
            _check_mix(group, merged)
    for (layer, group), s_paths in selector_groups.items():
        merged = dict(s_paths)
        for ancestor in _ancestors(layer):
            for idx in (root_idx, bounds_idx):
                for name, ref in idx.get((ancestor, group), {}).items():
                    merged.setdefault(name, ref.path)
        _check_mix(group, merged)


def _convert_context(
    path, node, optimizer, *, root_idx, fixed_override_idx, bounds_idx,
    root_output, fixed_override_output, changes,
):
    index = _collect(node, path, optimizer)
    is_root = path == ""
    is_fixed_overlay = path == "optimize.fixed_runtime_overrides"
    is_scenario = not is_root and not optimizer and not is_fixed_overlay
    output = {}
    approximation = False
    coins = set() if optimizer else {
        layer[0] for layer, _ in (*root_idx, *fixed_override_idx, *index) if layer[0] is not None
    }
    replaced_coins = (
        {coin for coin in coins if isinstance(node.get(f"coin_overrides.{coin}"), dict)}
        if is_scenario and isinstance(node, dict)
        else set()
    )
    eff_root_idx = (
        {k: v for k, v in root_idx.items() if k[0][0] not in replaced_coins}
        if replaced_coins
        else root_idx
    )
    eff_root_output = (
        {k: v for k, v in root_output.items() if k[0][0] not in replaced_coins}
        if replaced_coins
        else root_output
    )
    layers = [(coin, side) for coin in (None, *sorted(coins)) for side in ("global", "long", "short")]
    for group in DISTANCES:
        if not any(g == group for _, g in index):
            continue
        for layer in layers:
            fields = index.get((layer, group), {})
            ancestors = list(_ancestors(layer))
            base_ref = fields.get(_new(group.base), fields.get(group.base))
            base_path = base_ref.path if base_ref else group.base
            approx = {}
            neg_retracement = False
            if optimizer:
                effective, _ = _effective(group, layer, root_idx, fixed_override_idx, index)
                desired, approx = _bounds(group, layer, index, root_idx, fixed_override_idx)
                inherited = {}
            elif is_scenario:
                eff_standalone, paths_standalone = _effective(group, layer, eff_root_idx, index)
                desired_standalone, neg_standalone = _values(group, eff_standalone, paths_standalone, base_path)
                eff_opt, paths_opt = _effective(group, layer, eff_root_idx, fixed_override_idx, index)
                desired_opt, neg_opt = _values(group, eff_opt, paths_opt, base_path)
                effective = eff_standalone
                desired = desired_standalone
                neg_retracement = neg_standalone or neg_opt
                inherited, _ = _values(group, group.defaults(), {}, base_path)
                # Detect standalone vs optimizer fixed_runtime_overrides disagreement.
                if not group.signed:
                    has_fixed_for_layer = any(
                        fixed_override_idx.get((anc, group)) for anc in ancestors
                    )
                    has_scen_for_layer = any(
                        index.get((anc, group)) for anc in ancestors
                    )
                    if has_fixed_for_layer and has_scen_for_layer:
                        for name in group.defaults():
                            if name == group.base:
                                continue
                            slope = _new(name)
                            if desired_standalone[slope] != desired_opt[slope]:
                                fixed_ref = next(
                                    (
                                        next(iter(fixed_override_idx[anc, group].values()))
                                        for anc in reversed(ancestors)
                                        if fixed_override_idx.get((anc, group))
                                    ),
                                    None,
                                )
                                scen_ref = next(
                                    (
                                        next(iter(index[anc, group].values()))
                                        for anc in reversed(ancestors)
                                        if index.get((anc, group))
                                    ),
                                    None,
                                )
                                raise ValueError(
                                    f"Conflicting scenario conversion at "
                                    f"{scen_ref.path if scen_ref else path} and "
                                    f"{fixed_ref.path if fixed_ref else 'optimize.fixed_runtime_overrides'}: "
                                    f"standalone requires {slope}={desired_standalone[slope]!r} while "
                                    f"optimizer fixed_runtime_overrides requires {slope}={desired_opt[slope]!r}"
                                )
                    # Warn when a scenario base pin writes static slopes for a searched coefficient.
                    if (group.base in fields or _new(group.base) in fields):
                        scen_base = desired[_new(group.base)]
                        opt_lo, opt_hi, _, _, _ = _optimizer_effective_base_range(
                            group, layer, root_idx, fixed_override_idx, bounds_idx
                        )
                        for coeff in group.defaults():
                            if coeff == group.base:
                                continue
                            if coeff in fields or _new(coeff) in fields:
                                continue
                            if _bound_is_varying(bounds_idx, fixed_override_idx, layer, group, coeff):
                                if opt_lo != opt_hi or scen_base != opt_lo:
                                    approx[_new(coeff)] = (
                                        "best_effort_bounds scenario static slope overrides searched "
                                        "coefficient during optimizer suite evaluation"
                                    )
            elif is_fixed_overlay:
                effective, eff_paths = _effective(group, layer, root_idx, index)
                # If optimize.bounds fixes base to an equal-endpoint value and
                # fixed_runtime_overrides did not pin base, scale fixed coeffs against that base.
                if not group.signed and _lookup_ancestor_ref(index, layer, group, group.base) is None:
                    b_ref = _bound_for_side(bounds_idx, layer[1], group, group.base)
                    if b_ref is not None:
                        b_lo, b_hi, _ = _bound(b_ref.value, b_ref.path, base=True)
                        if b_lo == b_hi:
                            effective = dict(effective)
                            effective[group.base] = b_lo
                            eff_paths = dict(eff_paths)
                            eff_paths[group.base] = b_ref.path
                desired, neg_retracement = _values(group, effective, eff_paths, base_path)
                inherited, _ = _values(group, group.defaults(), {}, base_path)
            else:
                effective, eff_paths = _effective(group, layer, root_idx, index)
                desired, neg_retracement = _values(group, effective, eff_paths, base_path)
                inherited, _ = _values(group, group.defaults(), {}, base_path)

            for ancestor in ancestors:
                if not optimizer:
                    inherited.update(eff_root_output.get((ancestor, group), {}))
                inherited.update(output.get((ancestor, group), {}))
            if optimizer:
                # A child fixed value may collapse a synthesized parent envelope.
                for slope in inherited.keys() - desired.keys():
                    old = slope.removesuffix("_slope") + "_coefficient"
                    fixed_vals, fixed_paths = _effective(group, layer, root_idx, fixed_override_idx)
                    c_val = _num(fixed_vals[old], fixed_paths.get(old, old))
                    lo, _, _, _, _ = _optimizer_effective_base_range(
                        group, layer, root_idx, fixed_override_idx, index
                    )
                    desired[slope] = [c_val * lo] * 2

            explicit = {_new(k) for k in fields}
            if is_root:
                if (
                    layer == (None, "global")
                    and fields
                    and not group.signed
                    and all(k in group.defaults() for k in fields)
                ):
                    explicit.update(desired)
                writes = {k: v for k, v in desired.items() if k in explicit or v != inherited.get(k)}
                # Warn when a coin override statically pins a slope whose coefficient is searched.
                if layer[0] is not None and not group.signed:
                    for coeff in group.defaults():
                        if coeff == group.base:
                            continue
                        slope = _new(coeff)
                        if slope in writes and coeff not in fields and slope not in fields:
                            if _bound_is_varying(bounds_idx, fixed_override_idx, (None, layer[1]), group, coeff):
                                approx[slope] = "best_effort_bounds static coin slope overrides searched coefficient"
            elif is_fixed_overlay or is_scenario:
                writes = {}
                base_new = _new(group.base)
                if base_new in explicit or (neg_retracement and base_new in desired and desired[base_new] != inherited.get(base_new)):
                    writes[base_new] = desired[base_new]
                for coeff in group.defaults():
                    if coeff == group.base:
                        continue
                    slope = _new(coeff)
                    if slope in explicit:
                        writes[slope] = desired[slope]
                        if (
                            not group.signed
                            and _lookup_ancestor_ref(index, layer, group, group.base) is None
                            and _bound_is_varying(bounds_idx, fixed_override_idx, layer, group, group.base)
                        ):
                            tag = "pinned" if is_fixed_overlay else "scenario"
                            approx[slope] = f"best_effort_bounds {tag} coefficient converted against static base while base is searched"
                    elif not group.signed and desired[slope] != inherited.get(slope):
                        # In fixed_runtime_overrides, never pin an unauthored slope that is
                        # bounded/searched in optimize.bounds (fixed overrides overwrite candidate genes).
                        if (
                            is_fixed_overlay
                            and layer[0] is None
                            and _bound_for_side(bounds_idx, layer[1], group, coeff) is not None
                        ):
                            continue
                        writes[slope] = desired[slope]
            else:
                writes = {k: v for k, v in desired.items() if k in explicit or v != inherited.get(k)}
                # Detect shared global coefficient bound split into side-specific slope bounds.
                if layer[1] != "global" and not group.signed:
                    for coeff in group.defaults():
                        if coeff == group.base:
                            continue
                        slope = _new(coeff)
                        if (
                            slope in writes
                            and slope not in approx
                            and coeff not in fields
                            and slope not in fields
                            and _bound_for_side(index, "global", group, coeff) is not None
                        ):
                            g_ref = _bound_for_side(index, "global", group, coeff)
                            g_lo, g_hi, _ = _bound(g_ref.value, g_ref.path)
                            if g_lo < g_hi:
                                approx[slope] = (
                                    "best_effort_bounds split shared global coefficient bound "
                                    "across differing side bases"
                                )

            if not writes:
                continue
            output[layer, group] = writes
            for name, value in writes.items():
                row = _store(name, value, fields=fields, group=group, layer=layer, node=node,
                             path=path, optimizer=optimizer, effective=effective)
                if neg_retracement and not group.signed and group.prefix == "retracement":
                    row["reason"] += " (negative retracement base normalized to disabled grid mode 0.0)"
                if name in approx:
                    approximation = True
                    row["reason"] += f" ({approx[name]})"
                changes.append(row)
    return index, output, approximation


def convert_pre_additive_volatility_config(config: dict, *, changes: list[dict] | None = None,
                                           warnings: list[str] | None = None, from_v8: bool = False
                                           ) -> tuple[dict, list[dict], list[str], bool]:
    """Convert on a private copy and append report entries only after validation."""
    converted = deepcopy(config)
    changes = [] if changes is None else changes
    warnings = [] if warnings is None else warnings
    if not from_v8 and not find_pre_additive_volatility_paths(config):
        return converted, changes, warnings, False

    rows = []
    selector_entries = list(_selectors(converted))
    selector_groups = defaultdict(dict)
    for i, selector, matches in selector_entries:
        path = f"optimize.fixed_params[{i}]"
        for layer, group, name in matches:
            selector_groups[layer, group][name] = f"{path} ({selector})"

    # Pre-collect every context before mutating so validation and cross-context
    # checks (fixed_runtime_overrides, bounds, scenarios) see the exact source.
    contexts = list(_contexts(converted))
    root_idx = {}
    fixed_override_idx = {}
    bounds_idx = {}
    scenario_idxs = []
    for path, node, optimizer in contexts:
        idx = _collect(node, path, optimizer)
        if path == "":
            root_idx = idx
        elif path == "optimize.fixed_runtime_overrides":
            fixed_override_idx = idx
        elif optimizer:
            bounds_idx = idx
        else:
            scenario_idxs.append((path, node, idx))

    _check_all_mixes(root_idx, fixed_override_idx, bounds_idx, scenario_idxs, selector_groups)

    approximation = False
    for i, selector, matches in selector_entries:
        path = f"optimize.fixed_params[{i}]"
        name = matches[0][2]
        replacement = selector.removesuffix(name) + _new(name)
        if replacement != selector:
            converted["optimize"]["fixed_params"][i] = replacement
            reason = "rename volatility field selector"
            if any(
                not group.signed
                and name != group.base
                and _bound_is_varying(bounds_idx, fixed_override_idx, layer, group, group.base)
                for layer, group, _ in matches
            ):
                approximation = True
                reason += " (best_effort_bounds fixed slope no longer scales with searched base)"
            rows.append(dict(path=path, old=selector, new=replacement, reason=reason))

    root_output = {}
    fixed_override_output = {}
    overlay_outputs = []
    for path, node, optimizer in contexts:
        if from_v8 and not optimizer:
            # Released short entries use -0.01 as their disabled retracement
            # sentinel. The released order engine clamped it to zero.
            for (layer, group), fields in _collect(node, path, optimizer).items():
                if layer[1] == "short" and group.section == ("trailing_martingale", "entry"):
                    ref = fields.get("retracement_base_fraction")
                    if ref and ref.value == -0.01:
                        ref.parent[ref.key] = 0.0
                        rows.append(dict(path=ref.path, old=-0.01, new=0.0,
                                         reason="preserve released v8 disabled short retracement"))
            # Refresh snapshot after in-place v8 sentinel rewrite.
            if path == "":
                root_idx = _collect(node, path, optimizer)
            elif path == "optimize.fixed_runtime_overrides":
                fixed_override_idx = _collect(node, path, optimizer)
        overlay_idx, output, approx = _convert_context(
            path, node, optimizer,
            root_idx=root_idx,
            fixed_override_idx=fixed_override_idx,
            bounds_idx=bounds_idx,
            root_output=root_output,
            fixed_override_output=fixed_override_output,
            changes=rows,
        )
        approximation |= approx
        if path == "":
            root_output = output
        elif path == "optimize.fixed_runtime_overrides":
            fixed_override_output = output
            overlay_outputs.append((node, overlay_idx, output))
        elif not optimizer:
            overlay_outputs.append((node, overlay_idx, output))
    # Runtime fixed/scenario override application requires target leaf paths to exist in the
    # prepared config. bot.* layers are expanded by prepare_config, while coin_overrides stays
    # sparse; backfill only synthesized coin-layer slopes for existing root coin_overrides.
    root_coins = converted.get("coin_overrides")
    if isinstance(root_coins, dict):
        for overlay_node, overlay_idx, output in overlay_outputs:
            for (layer, group), writes in output.items():
                if layer[0] is None or layer[0] not in root_coins or group.signed:
                    continue
                if isinstance(overlay_node, dict) and (
                    isinstance(overlay_node.get("coin_overrides"), dict)
                    or isinstance(overlay_node.get(f"coin_overrides.{layer[0]}"), dict)
                ):
                    continue
                base_new = _new(group.base)
                root_written = root_output.setdefault((layer, group), {})
                overlay_fields = overlay_idx.get((layer, group), {})
                missing = []
                for name in writes:
                    if name == base_new or name in root_written:
                        continue
                    coeff = next(k for k in group.defaults() if _new(k) == name)
                    if coeff in overlay_fields or name in overlay_fields:
                        continue
                    missing.append((name, coeff))
                if not missing:
                    continue
                root_effective, root_paths = _effective(group, layer, root_idx)
                root_desired, _ = _values(group, root_effective, root_paths, group.base)
                for name, coeff in missing:
                    value = root_desired[name]
                    root_written[name] = value
                    row = _store(
                        name, value, fields={}, group=group, layer=layer,
                        node=converted, path="", optimizer=False, effective=root_effective,
                    )
                    if _bound_is_varying(bounds_idx, fixed_override_idx, (None, layer[1]), group, coeff):
                        approximation = True
                        row["reason"] += " (best_effort_bounds static coin slope overrides searched coefficient)"
                    rows.append(row)
    if approximation:
        warnings.append("best_effort_bounds: slope bounds are a product-envelope approximation. "
                        "Review before optimizing.")
    warnings.append("Bias-correction changes the 1h and 1m log-range EMAs during warmup. "
                    "Run fresh backtests before live use.")
    changes.extend(rows)
    return converted, changes, warnings, True
