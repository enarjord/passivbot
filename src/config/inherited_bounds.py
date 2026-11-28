"""One optimizer coordinate per authored owner, with explicit effective fanout.

This pure plan is built before bound/value hydration. Recommended search ranges
never supply missing authoring authority. Native parameter identifiers remain
the registry's existing identifiers, not new public config aliases.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import math
from typing import Mapping, Sequence

from optimization.bounds import Bound
from .bot_inheritance import (ABSENT, SIDES, BotPolicy, Path, _get, _set, _freeze, _thaw, _intersects,
                              apply_bot_policy_patch, install_bot_policy, reconciled_bot_policy, _deepcopy_frozen_value)
from .field_spec import FieldType
from .risk_memory import (LOSS_GATE_CAP_PATH, LOSS_REALIZATION_PATH, normalize_loss_gate_cap,
                          normalize_memory_ema_span_minutes, optimizer_loss_gate_policies)


@dataclass(frozen=True)
class GeneBinding:
    authoring_path: Path
    bound_path: Path
    bound: Bound
    effective_targets: tuple[Path, ...]
    native_ids: tuple[str, ...]
    source: str
    # An omitted side range is fixed only while its authored value pin exists.
    # Explicit side ranges own their coordinate regardless of value presence.
    requires_side_pin: bool = False

    @property
    def key(self):
        return ".".join(self.authoring_path)


def _remove(node, path):
    for part in path[:-1]:
        if not isinstance(node, dict) or part not in node:
            return
        node = node[part]
    if isinstance(node, dict):
        node.pop(path[-1], None)


def _without_empty_objects(node):
    if isinstance(node, dict):
        return {key: selected for key, value in node.items()
                if (selected := _without_empty_objects(value)) != {}}
    return node


def _signature_fixed_value(policy, effective, path):
    value = _get(effective, path[1:])
    field = (next((spec for spec in policy.catalog.portfolio_fields if spec.path == path), None)
             if path[1] == "portfolio" else policy.catalog.find(path[2:]))
    # FLOAT fields accept integral authored literals, but their effective value
    # is always a float. Keep preparation and finalized-candidate signatures
    # identical without changing integer, null, boolean or source authority.
    if field is not None and FieldType.FLOAT in field.types and type(value) in (int, float):
        return float(value)
    return value


def _logical_fixed_view(policy):
    """Normalize fixed source inputs independently of candidate transforms."""
    derived = tuple(entry.path for entry in policy._derived)
    normalized = tuple(entry for entry in policy._normalized if not any(
        _intersects(entry.path[:4] if entry.path[2:4] == ("forager", "score_weights")
                    else entry.path, path) for path in derived
    ))
    effective = replace(policy, _derived=(), _normalized=normalized).effective_view()
    weights = {path[:4] for path in derived if path[2:4] == ("forager", "score_weights")}
    if weights:
        from .bot import normalize_bot_forager_config

        logical = replace(policy, _derived=(), _normalized=()).effective_view()
        normalize_bot_forager_config({"bot": logical}, verbose=False)
        for path in weights:
            _set(effective, path[1:], deepcopy(_get(logical, path[1:])))
    for path in derived:
        if path[2:] == ("risk", "max_positions"):
            from .bot import normalize_position_count

            _set(effective, path[1:], normalize_position_count(
                _get(effective, path[1:]), path=".".join(path),
            ))
    return effective


def _source_signature(policy, bindings):
    source = policy.source_view(include_defaults=True)
    effective = _logical_fixed_view(policy)
    required_side_pins = [
        (binding.authoring_path, _get(source, binding.authoring_path[1:]) is not ABSENT)
        for binding in bindings if binding.requires_side_pin
    ]
    for binding in bindings:
        _remove(source, binding.authoring_path[1:])
    return json.dumps({
        "policy": _without_empty_objects(source),
        "prepared_membership": [
            (entry.path, entry.members, entry.acquired_members, entry.source_present,
             None if entry.market_aliases is None else entry.market_aliases.fingerprint)
            for entry in sorted(policy._prepared, key=lambda entry: entry.path)
        ],
        "omitted_fixed_values": [
            (binding.authoring_path, _signature_fixed_value(policy, effective, binding.authoring_path))
            for binding in bindings if binding.source.startswith("omitted_fixed_")
            or binding.source == "fixed_selector"
        ],
        "required_side_pins": required_side_pins,
    }, sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class BoundPlan:
    bindings: tuple[GeneBinding, ...]
    unused_bounds: tuple[Path, ...]
    source_signature: str
    strategy_kind: str
    hsl_scope: str

    def __deepcopy__(self, memo):
        """Share exact immutable bindings; preserve foreign copy semantics."""
        def path(value):
            return type(value) is tuple and all(type(item) is str for item in value)
        def binding(value):
            return (type(value) is GeneBinding and value.__dict__.keys() == {
                    "authoring_path", "bound_path", "bound", "effective_targets",
                    "native_ids", "source", "requires_side_pin"}
                    and path(value.authoring_path) and path(value.bound_path)
                    and type(value.bound) is Bound
                    and all(type(x) in (int, float) for x in (value.bound.low, value.bound.high))
                    and (value.bound.step is None or type(value.bound.step) in (int, float))
                    and type(value.effective_targets) is tuple and all(path(x) for x in value.effective_targets)
                    and path(value.native_ids) and type(value.source) is str
                    and type(value.requires_side_pin) is bool)
        if (type(self) is BoundPlan and self.__dict__.keys() == {
                "bindings", "unused_bounds", "source_signature", "strategy_kind", "hsl_scope"}
                and type(self.bindings) is tuple and all(binding(x) for x in self.bindings)
                and type(self.unused_bounds) is tuple and all(path(x) for x in self.unused_bounds)
                and all(type(x) is str for x in (self.source_signature, self.strategy_kind, self.hsl_scope))):
            memo[id(self)] = self
            return self
        return _deepcopy_frozen_value(self, memo)

    def identity(self):
        """Capture coupling/pin authority even when current values are equal."""
        payload = {
            "strategy_kind": self.strategy_kind,
            "hsl_scope": self.hsl_scope,
            "source": self.source_signature,
            "bindings": [
                (binding.authoring_path, binding.bound_path,
                 (binding.bound.low, binding.bound.high, binding.bound.step),
                 binding.effective_targets, binding.native_ids, binding.source)
                for binding in self.bindings
            ],
            "unused_bounds": self.unused_bounds,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def apply_vector(self, policy: BotPolicy, vector: Sequence[float]):
        if len(vector) != len(self.bindings):
            raise ValueError("optimizer vector length differs from its inheritance plan")
        return self.apply_values(policy, {binding.key: value for binding, value in zip(self.bindings, vector)})

    def apply_values(self, policy: BotPolicy, values: Mapping[str, float]):
        """Apply an explicit subspace, leaving coupled/dead coordinates untouched."""
        if type(policy) is not BotPolicy:
            raise TypeError("a typed BotPolicy is required")
        if _source_signature(policy, self.bindings) != self.source_signature:
            raise ValueError("optimizer binding plan does not match source authority")
        bindings = {binding.key: binding for binding in self.bindings}
        if set(values) - set(bindings):
            raise ValueError("optimizer values contain an unknown binding coordinate")
        for key, value in values.items():
            binding = bindings[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise TypeError(f"{binding.key} optimizer value must be finite numeric")
            if not binding.bound.low <= value <= binding.bound.high:
                raise ValueError(f"{binding.key} optimizer value is outside its declared bound")
        return apply_bot_policy_patch(policy, values, channel="gene")


class PreparedOptimizationBounds(dict):
    """Expanded runtime domains with one immutable authored search plan.

    JSON contains only ordinary ranges. It cannot reconstruct this trusted
    binding authority; reload always rebuilds the plan from authored bounds.
    """

    def __init__(self, runtime, authored, plan):
        if type(plan) is not BoundPlan:
            raise TypeError("a typed BoundPlan is required")
        super().__init__(deepcopy(runtime))
        self._authored_bounds = _freeze(authored)
        self._bound_plan = plan
        self._runtime_baseline = _freeze(runtime)

    def source_view(self):
        return _thaw(self._authored_bounds)


def get_bound_plan(config) -> BoundPlan | None:
    optimize = config.get("optimize", {})
    if not isinstance(optimize, dict):
        raise TypeError("config.optimize must be an object")
    bounds = optimize.get("bounds")
    if type(bounds) is not PreparedOptimizationBounds:
        return None
    if type(bounds._bound_plan) is not BoundPlan:
        raise TypeError("prepared optimizer bounds have invalid binding authority")
    if _freeze(bounds) != bounds._runtime_baseline:
        raise ValueError("prepared optimizer bounds changed; rebuild their authored binding plan")
    return bounds._bound_plan


def optimize_bounds_source_view(config):
    """Restore canonical authored domains before reloadable serialization."""
    plan = get_bound_plan(config)
    result = deepcopy(dict(config))
    if plan is not None:
        result["optimize"]["bounds"] = config["optimize"]["bounds"].source_view()
    return result


def apply_inherited_bounds_patch(config, validated_overrides, *, source_bounds=None):
    """Apply declared range replacements to authored authority, never its projection.

    The validated patch owner calls this before mutating optimizer containers.
    A range assigned at an effective side path explicitly creates that side's
    independent coordinate, even when it equals the common range.
    """
    current = config.get("optimize", {}).get("bounds") if source_bounds is None else source_bounds
    if source_bounds is not None and type(source_bounds) is not PreparedOptimizationBounds:
        raise TypeError("declared range replacements require exact prepared bounds authority")
    if type(current) is not PreparedOptimizationBounds:
        return False
    authored = current.source_view()
    changed = False
    for selector, value in validated_overrides.items():
        path = tuple(selector.split("."))
        if path == ("optimize",):
            authored = deepcopy(value.get("bounds", {}))
        elif path[:2] == ("optimize", "bounds"):
            if len(path) == 2:
                authored = deepcopy(value)
            else:
                _set(authored, path[2:], deepcopy(value))
        else:
            continue
        changed = True
    if changed:
        temporary = deepcopy(config)
        prepare_bound_plan(temporary, authored_bounds=authored)
        config["bot"] = temporary["bot"]
        config["optimize"]["bounds"] = temporary["optimize"]["bounds"]
    return changed


def prepare_bound_plan(config, *, authored_bounds=None):
    """Build genotype authority before range hydration; keep native domains separate."""
    policy = reconciled_bot_policy(config)
    if policy is None:
        raise TypeError("optimizer binding preparation requires a typed BotPolicy")
    current = config.get("optimize", {}).get("bounds", {})
    if authored_bounds is None:
        get_bound_plan(config)  # Reject edits to a prepared runtime projection.
        authored_bounds = current.source_view() if type(current) is PreparedOptimizationBounds else current
    authored = deepcopy(authored_bounds)
    portfolio = config["bot"]["portfolio"]
    gate_used = any(spec.path == LOSS_GATE_CAP_PATH for spec in policy.catalog.portfolio_fields) and any(
        gate["enabled"] for gate in optimizer_loss_gate_policies(config)
    )
    plan = build_bound_plan(policy, authored, strategy_kind=portfolio["strategy_kind"],
                            hsl_scope=portfolio["risk"]["hsl"]["scope"], loss_gate_used=gate_used)
    fixed = resolve_plan_selectors(config, config.get("optimize", {}).get("fixed_params", []) or [], plan=plan)
    if fixed:
        effective = _logical_fixed_view(policy)
        bindings = []
        for binding in plan.bindings:
            if binding.key in fixed:
                value = _get(effective, binding.authoring_path[1:])
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise TypeError(f"fixed selector {binding.key} requires a finite configured value")
                binding = replace(binding, bound=Bound(float(value), float(value), binding.bound.step),
                                  source="fixed_selector")
            bindings.append(binding)
        plan = replace(plan, bindings=tuple(bindings), source_signature=_source_signature(policy, bindings))
    runtime = {}
    for binding in plan.bindings:
        bound = [binding.bound.low, binding.bound.high]
        if binding.bound.step is not None:
            bound.append(binding.bound.step)
        for target in binding.effective_targets:
            _set(runtime, target[1:], bound)
    config.setdefault("optimize", {})["bounds"] = PreparedOptimizationBounds(runtime, authored, plan)
    # Retain the same reconciled authority used to build the plan's signature.
    install_bot_policy(config, policy)
    return plan


def resolve_plan_selectors(config, selectors, *, plan=None):
    """Match authored owners or effective/native targets without splitting a gene."""
    from .migrations.v9 import reject_retired_risk_path
    from .param_paths import bound_path_matches_selector, resolve_dotted_config_path

    plan = get_bound_plan(config) if plan is None else plan
    if plan is None:
        raise TypeError("a prepared optimizer binding plan is required")
    result = {}
    for selector in selectors:
        if not isinstance(selector, str) or not selector.strip():
            raise TypeError("optimizer selectors must be nonempty strings")
        selector = selector.strip()
        reject_retired_risk_path(selector)
        if selector.startswith("optimize.bounds."):
            selector = "bot." + selector.removeprefix("optimize.bounds.")
        if selector.split(".", 1)[0] in {"global", "portfolio"}:
            selector = "bot." + selector
        path = resolve_dotted_config_path(config, selector)
        for binding in plan.bindings:
            if (selector in binding.native_ids or selector == binding.key or
                    path is not None and any(bound_path_matches_selector(target, path)
                                             for target in (binding.authoring_path, *binding.effective_targets))):
                result[binding.key] = binding.authoring_path
    return result


def _bound(value, path):
    values = value if isinstance(value, (tuple, list)) else (value,)
    if not values or any(isinstance(number, bool) or not isinstance(number, (int, float))
                         or not math.isfinite(number) for number in values if number is not None):
        raise TypeError(f"{'.'.join(path)} requires finite numeric bound values")
    if any(number is None for number in values[:2]):
        raise TypeError(f"{'.'.join(path)} bound endpoints cannot be null")
    return Bound.from_config(".".join(path), value)


def build_bound_plan(
    policy: BotPolicy, authored_bounds: Mapping, *, strategy_kind: str, hsl_scope: str,
    loss_gate_used: bool = False,
) -> BoundPlan:
    if type(policy) is not BotPolicy:
        raise TypeError("a typed BotPolicy is required")
    if not isinstance(authored_bounds, Mapping) or set(authored_bounds) - {"global", "portfolio", *SIDES}:
        raise ValueError("optimizer bounds accept only portfolio/global/long/short scopes")
    if hsl_scope not in {"coin", "position_side", "portfolio"}:
        raise ValueError("an explicit canonical HSL scope is required")
    fields = {field.suffix: field for field in policy.catalog.fields}
    portfolio = {spec.path[2:]: spec for spec in policy.catalog.portfolio_fields}

    def active_hsl(scope, suffix):
        return suffix[:2] != ("risk", "hsl") or (scope == "portfolio") == (hsl_scope == "portfolio")

    def check(node, prefix):
        if not isinstance(node, Mapping):
            raise TypeError(f"{'.'.join(prefix)} must be an object")
        def visit(value, suffix):
            field = (portfolio if prefix[-1] == "portfolio" else fields).get(suffix)
            if field is not None:
                if not active_hsl(prefix[-1], suffix):
                    raise ValueError(f"{'.'.join((*prefix, *suffix))} is inactive in {hsl_scope} HSL scope")
                numeric = FieldType.FLOAT in field.types or FieldType.INTEGER in field.types
                if not numeric or not field.optimizable:
                    raise ValueError(f"{'.'.join((*prefix, *suffix))} is not optimizer eligible")
                bound_path = (*prefix, *suffix)
                bound = _bound(value, bound_path)
                if prefix[-1] == "portfolio":
                    validator = {
                        LOSS_GATE_CAP_PATH[2:]: normalize_loss_gate_cap,
                        (*LOSS_REALIZATION_PATH[2:], "memory_ema_span_minutes"): normalize_memory_ema_span_minutes,
                    }.get(suffix)
                    if validator is not None:
                        for endpoint in (bound.low, bound.high):
                            validator(endpoint, field=".".join(bound_path))
                return
            if not isinstance(value, Mapping) or not any(
                path[:len(suffix)] == suffix for path in (portfolio if prefix[-1] == "portfolio" else fields)
            ):
                raise ValueError(f"unknown optimizer field: {'.'.join((*prefix, *suffix))}")
            for key, child in value.items():
                visit(child, (*suffix, key))
        for key, value in node.items():
            visit(value, (key,))
    for scope, values in authored_bounds.items():
        check(values, ("optimize", "bounds", scope))

    # Transforms own an effective overlay, not the authored fixed values or
    # search authority from which this plan is built.
    effective = _logical_fixed_view(policy)
    bindings, unused = [], []
    for field in policy.catalog.fields:
        if (not field.optimizable or not active_hsl("global", field.suffix)
                or field.suffix[:1] == ("strategy",) and field.suffix[1] != strategy_kind):
            continue
        shared_bound_path = ("optimize", "bounds", "global", *field.suffix)
        shared_bound = _get(authored_bounds.get("global", {}), field.suffix)
        inherited = []
        for side in SIDES:
            side_bound = _get(authored_bounds.get(side, {}), field.suffix)
            target = ("bot", side, *field.suffix)
            if side_bound is not ABSENT:
                bound = _bound(side_bound, ("optimize", "bounds", side, *field.suffix))
                owner = "authored_side_bound"
            elif policy.has_side_pin(side, field.suffix):
                value = _get(effective[side], field.suffix)
                if value is None:
                    continue  # Nullable policy joins a numeric genome only with an explicit domain.
                bound = _bound(value, target)
                owner = "omitted_fixed_side_pin"
            else:
                inherited.append(side)
                continue
            native_id = field.native_key(side)
            if native_id is None:
                raise ValueError(f"missing native optimizer binding for {target}")
            bindings.append(GeneBinding(target, ("optimize", "bounds", side, *field.suffix),
                                        bound, (target,), (native_id,), owner,
                                        requires_side_pin=owner == "omitted_fixed_side_pin"))
        if inherited:
            value = _get(effective["global"], field.suffix)
            if shared_bound is ABSENT and value is None:
                continue
            bound = _bound(value if shared_bound is ABSENT else shared_bound, shared_bound_path)
            ids = tuple(field.native_key(side) for side in inherited)
            if None in ids:
                raise ValueError(f"missing native optimizer binding for {field.suffix}")
            bindings.append(GeneBinding(("bot", "global", *field.suffix), shared_bound_path, bound,
                                        tuple(("bot", side, *field.suffix) for side in inherited), ids,
                                        "omitted_fixed_global" if shared_bound is ABSENT else "authored_global_bound"))
        elif shared_bound is not ABSENT:
            unused.append(shared_bound_path)
    for suffix, spec in portfolio.items():
        if not spec.optimizable or not active_hsl("portfolio", suffix):
            continue
        value = _get(authored_bounds.get("portfolio", {}), suffix)
        bound_path = ("optimize", "bounds", "portfolio", *suffix)
        if spec.path == LOSS_GATE_CAP_PATH and (not loss_gate_used or value is ABSENT):
            continue
        if value is ABSENT:
            value = _get(effective["portfolio"], suffix)
            if value is ABSENT or value is None:
                continue
            owner = "omitted_fixed_portfolio"
        else:
            owner = "authored_portfolio_bound"
        if spec.optimize_key is None:
            raise ValueError(f"missing native optimizer binding for {spec.path}")
        bindings.append(GeneBinding(spec.path, bound_path, _bound(value, bound_path),
                                    (spec.path,), (spec.optimize_key,), owner))
    bindings = tuple(sorted(bindings, key=lambda binding: binding.authoring_path))
    return BoundPlan(
        bindings, tuple(sorted(unused)), _source_signature(policy, bindings),
        strategy_kind, hsl_scope,
    )
