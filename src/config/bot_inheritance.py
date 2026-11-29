"""Pure, presence-aware bot policy resolution.

Authored policy and effective values are separate projections.  The immutable
internal objects here are not configuration metadata and cannot be constructed
by loading JSON.  Source resolution, field-domain validation and trading remain
with their existing owners; this module never opens a source file.
"""

from __future__ import annotations

from copy import Error, deepcopy
from copyreg import dispatch_table
from dataclasses import dataclass, field, replace
from enum import Enum
import math
from types import MappingProxyType
from typing import Any, Mapping

from .field_spec import FieldRegistry, FieldSpec, FieldType, NO_DEFAULT
from .universe import ResolvedCoinList


SIDES = ("long", "short")
SOURCE_FIELDS = (("universe", "approved_coins"), ("universe", "ignored_coins"))
Path = tuple[str, ...]


class _Absent(Enum):
    VALUE = "absent"


ABSENT = _Absent.VALUE


def _immutable_frozen_value(value, active=None):
    kind = type(value)
    if (kind is type(None) or kind is bool or kind is int
            or kind is float or kind is str):
        return True
    if (kind is not _Object and kind is not _Array) or value.__dict__.keys() != {"items"}:
        return False
    if type(value.items) is not tuple:
        return False
    active = set() if active is None else active
    identity = id(value)
    if identity in active:
        return False
    active.add(identity)
    try:
        if kind is _Object:
            return all(type(pair) is tuple and len(pair) == 2 and type(pair[0]) is str
                       and _immutable_frozen_value(pair[1], active) for pair in value.items)
        return all(_immutable_frozen_value(child, active) for child in value.items)
    finally:
        active.remove(identity)


def _deepcopy_frozen_value(value, memo):
    # Only the owned immutable representation is shareable. Direct construction
    # can contain mutable values or subclasses, which still need ordinary copies.
    if _immutable_frozen_value(value):
        memo[id(value)] = value
        return value
    reductor = dispatch_table.get(type(value))
    if reductor:
        reduced = reductor(value)
    else:
        reductor = getattr(value, "__reduce_ex__", None)
        if reductor is not None:
            reduced = reductor(4)
        else:
            reductor = getattr(value, "__reduce__", None)
            if not reductor:
                raise Error(f"un(deep)copyable object of type {type(value)}")
            reduced = reductor()
    if isinstance(reduced, str):
        return value
    return _reconstruct_frozen_copy(value, memo, *reduced)


def _reconstruct_frozen_copy(value, memo, factory, args, state=None, items=None, pairs=None):
    # Preserve the ordinary deepcopy reduction protocol for foreign payloads,
    # including subclass constructors, custom state, slots, aliases and cycles.
    if args:
        args = (deepcopy(arg, memo) for arg in args)
    result = factory(*args)
    memo[id(value)] = result
    if state is not None:
        state = deepcopy(state, memo)
        if hasattr(result, "__setstate__"):
            result.__setstate__(state)
        else:
            slots = None
            if isinstance(state, tuple) and len(state) == 2:
                state, slots = state
            if state is not None:
                result.__dict__.update(state)
            if slots is not None:
                for name, item in slots.items():
                    setattr(result, name, item)
    if items is not None:
        for item in items:
            result.append(deepcopy(item, memo))
    if pairs is not None:
        for key, item in pairs:
            copied_key = deepcopy(key, memo)
            result[copied_key] = deepcopy(item, memo)
    return result


@dataclass(frozen=True)
class _Object:
    items: tuple[tuple[str, Any], ...]

    __deepcopy__ = _deepcopy_frozen_value


@dataclass(frozen=True)
class _Array:
    items: tuple[Any, ...]

    __deepcopy__ = _deepcopy_frozen_value


def _freeze(value):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("bot policy object keys must be strings")
        return _Object(tuple((key, _freeze(child)) for key, child in value.items()))
    if isinstance(value, (list, tuple)):
        return _Array(tuple(_freeze(child) for child in value))
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"unsupported bot policy value: {type(value).__name__}")


def _thaw(value):
    if isinstance(value, _Object):
        return {key: _thaw(child) for key, child in value.items}
    if isinstance(value, _Array):
        return [_thaw(child) for child in value.items]
    return value


def _get(node, path, default=ABSENT):
    for part in path:
        if (type(node) is not dict and not isinstance(node, Mapping)) or part not in node:
            return default
        node = node[part]
    return node


def _set(node, path, value):
    for part in path[:-1]:
        node = node.setdefault(part, {})
    node[path[-1]] = value


def _intersects(left, right):
    return left[:len(right)] == right or right[:len(left)] == left


@dataclass(frozen=True)
class SideField:
    suffix: Path
    types: tuple[FieldType, ...]
    nullable: bool
    default: Any
    native_keys: tuple[str | None, str | None]
    optimizable: bool
    inheritable: bool = True

    def __deepcopy__(self, memo):
        """Share exact immutable declarations; retain foreign copy semantics."""
        if (type(self) is SideField and self.__dict__.keys() == {
                "suffix", "types", "nullable", "default", "native_keys", "optimizable", "inheritable"}
                and type(self.suffix) is tuple and all(type(x) is str for x in self.suffix)
                and type(self.types) is tuple and all(type(x) is FieldType for x in self.types)
                and type(self.nullable) is bool and type(self.optimizable) is bool
                and type(self.inheritable) is bool and type(self.native_keys) is tuple
                and all(x is None or type(x) is str for x in self.native_keys)
                and _immutable_frozen_value(self.default)):
            memo[id(self)] = self
            return self
        return _deepcopy_frozen_value(self, memo)

    def default_value(self):
        return _thaw(self.default)

    def native_key(self, side):
        return self.native_keys[SIDES.index(side)]


@dataclass(frozen=True)
class _SideFieldLookup:
    """Immutable structural indexes, independent of field values and defaults."""
    suffixes: tuple[Path, ...]
    positions: Mapping = field(init=False, repr=False, compare=False)
    prefixes: frozenset[Path] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        positions = {}
        for index, suffix in enumerate(self.suffixes):
            positions.setdefault(suffix, index)  # Preserve first-match ordering.
        object.__setattr__(self, "positions", MappingProxyType(positions))
        object.__setattr__(self, "prefixes", frozenset(
            suffix[:depth] for suffix in self.suffixes for depth in range(len(suffix) + 1)
        ))

    def __deepcopy__(self, memo):
        return self  # Contains only immutable paths, positions and prefixes.

    def __reduce__(self):
        return (type(self), (self.suffixes,))


@dataclass(frozen=True)
class SideFieldCatalog:
    fields: tuple[SideField, ...]
    portfolio_fields: tuple[FieldSpec, ...] = ()
    _lookup: _SideFieldLookup | None = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self):
        # Direct construction historically accepts mutable/foreign declarations.
        # Only exact, immutable suffix declarations can retain a reusable index.
        if type(self.fields) is tuple and all(
            type(entry) is SideField and type(entry.suffix) is tuple
            and all(type(part) is str for part in entry.suffix)
            for entry in self.fields
        ):
            object.__setattr__(self, "_lookup", _SideFieldLookup(
                tuple(entry.suffix for entry in self.fields)
            ))

    @classmethod
    def from_registry(cls, registry: FieldRegistry, *, common_defaults: Mapping):
        """Require deliberately supplied common defaults, never choose a side.

        Paired registry paths determine side capability. Activation is side-only;
        all other paired leaves support shared defaults.  Coin-override permissions do
        not affect this catalog.  Asymmetric native/schema defaults remain the
        released converter's concern, rather than an implicit merge rule.
        """
        by_side = {side: {} for side in SIDES}
        portfolio = []
        for spec in registry:
            if "*" in spec.path or spec.path[:1] != ("bot",):
                continue
            if spec.path[1] in SIDES:
                by_side[spec.path[1]][spec.path[2:]] = spec
            elif spec.path[1] == "portfolio":
                portfolio.append(spec)
        if set(by_side["long"]) != set(by_side["short"]):
            raise ValueError("side-capable registry paths must exist for both sides")
        fields = []
        for suffix, long in sorted(by_side["long"].items()):
            short = by_side["short"][suffix]
            if (long.types, long.nullable) != (short.types, short.nullable):
                raise ValueError(f"incompatible side declarations for {'.'.join(suffix)}")
            inheritable = suffix != ("enabled",)
            default = _get(common_defaults, suffix) if inheritable else False
            if default is ABSENT:
                raise ValueError(f"missing explicit common default: {'.'.join(suffix)}")
            field = SideField(suffix, long.types, long.nullable, _freeze(default),
                              (long.optimize_key, short.optimize_key),
                              bool(long.optimizable and short.optimizable), inheritable)
            _validate_value(field, default, ("bot", "global" if inheritable else "long", *suffix), shared=inheritable)
            fields.append(field)
        result = cls(tuple(fields), tuple(portfolio))
        result.validate_tree(common_defaults, ("bot", "global"))
        return result

    def find(self, suffix):
        if self._lookup is not None and type(suffix) in (tuple, list) and all(
            type(part) is str for part in suffix
        ):
            index = self._lookup.positions.get(tuple(suffix))
            return None if index is None else self.fields[index]
        return next((field for field in self.fields if field.suffix == tuple(suffix)), None)

    def validate_tree(self, node, prefix):
        if not isinstance(node, Mapping):
            raise TypeError(f"{'.'.join(prefix)} must be an object")
        def visit(value, suffix):
            field = self.find(suffix)
            if field is not None:
                if prefix[1] == "global" and not field.inheritable:
                    from .activation import GLOBAL_ACTIVATION_ERROR
                    raise ValueError(GLOBAL_ACTIVATION_ERROR)
                _validate_value(field, value, (*prefix, *suffix), shared=prefix[1] == "global")
                return
            if self._lookup is not None and all(type(part) is str for part in suffix):
                has_children = suffix in self._lookup.prefixes
            else:
                has_children = bool([field for field in self.fields
                                     if field.suffix[:len(suffix)] == suffix])
            if not has_children:
                raise ValueError(f"unknown inherited bot field: {'.'.join((*prefix, *suffix))}")
            if not isinstance(value, Mapping):
                raise TypeError(f"{'.'.join((*prefix, *suffix))} must be an object")
            for name, child in value.items():
                if not isinstance(name, str):
                    raise TypeError("bot policy keys must be strings")
                visit(child, (*suffix, name))
        for name, child in node.items():
            visit(child, (name,))


def _validate_value(field, value, path, *, shared=False):
    name = ".".join(path)
    if (type(value) in (int, float) and not math.isfinite(value)
            and any(kind in field.types for kind in (FieldType.FLOAT, FieldType.INTEGER))):
        raise ValueError(f"{name} must be finite")
    if value is None:
        if not field.nullable or shared and field.suffix == ("universe", "approved_coins"):
            raise TypeError(f"{name} does not accept null")
        return
    valid = (
        FieldType.BOOLEAN in field.types and type(value) is bool
        or FieldType.FLOAT in field.types and type(value) in (int, float) and math.isfinite(value)
        # Existing schema/native defaults may spell an integral value as 7.0.
        # Export typing remains the serialization owner's responsibility.
        or FieldType.INTEGER in field.types and type(value) in (int, float)
        and math.isfinite(value) and float(value).is_integer()
        or FieldType.STRING in field.types and isinstance(value, str)
        or FieldType.ARRAY in field.types and isinstance(value, list)
        or FieldType.OBJECT in field.types and isinstance(value, Mapping)
    )
    if not valid:
        raise TypeError(f"{name} does not match its declared serialization type")
    if field.suffix in SOURCE_FIELDS or field.suffix == ("forager", "always_include"):
        if isinstance(value, list) and any(not isinstance(item, str) for item in value):
            raise TypeError(f"{name} must contain coin identifiers")


@dataclass(frozen=True)
class LeafOrigin:
    target: Path
    source: Path | None
    kind: str
    declaration: Path | None = None


@dataclass(frozen=True)
class _PreparedSource:
    path: Path
    members: tuple[str, ...]
    source: Any
    shared_source: Any
    acquired_members: tuple[str, ...]
    market_aliases: Any
    available_members: tuple[str, ...] | None
    source_present: bool = True


@dataclass(frozen=True)
class _DerivedValue:
    path: Path
    value: Any
    owner: str


@dataclass(frozen=True)
class BotPolicy:
    """Trusted internal policy; each public projection is an independent copy."""
    catalog: SideFieldCatalog
    _source: _Object
    _prepared: tuple[_PreparedSource, ...] = ()
    _derived: tuple[_DerivedValue, ...] = ()
    _genes: frozenset[Path] = frozenset()
    _normalized: tuple[_DerivedValue, ...] = ()

    def source_view(self, *, include_defaults=False):
        result = _thaw(self._source)
        if include_defaults:
            common = {}
            for field in self.catalog.fields:
                if field.inheritable:
                    _set(common, field.suffix, field.default_value())
            authored = result.get("global", {})
            for field in self.catalog.fields:
                value = _get(authored, field.suffix)
                if value is not ABSENT:
                    _set(common, field.suffix, deepcopy(value))
            result["global"] = common
            portfolio = self._portfolio_view(result.get("portfolio", {}))
            result["portfolio"] = portfolio
            # Complete defaults describe the selected engine. Explicit inactive
            # declarations remain source pins rather than being erased for size.
            selected = portfolio.get("strategy_kind")
            selected = selected.strip().lower() if isinstance(selected, str) else selected
            declared = authored.get("strategy", {})
            for kind in tuple(common.get("strategy", {})):
                if kind != selected and kind not in declared:
                    common["strategy"].pop(kind)
        return result

    def _portfolio_view(self, authored):
        """Materialize portfolio defaults without building discarded side defaults."""
        portfolio = {}
        for field in self.catalog.portfolio_fields:
            if field.default is not NO_DEFAULT:
                _set(portfolio, field.path[2:], deepcopy(field.default))
        def overlay(target, values):
            for key, value in values.items():
                if isinstance(value, Mapping) and isinstance(target.get(key), dict):
                    overlay(target[key], value)
                else:
                    target[key] = deepcopy(value)
        overlay(portfolio, authored)
        return portfolio

    def has_side_pin(self, side, suffix):
        value = _get(self.source_view(), (side, *suffix))
        return value is not ABSENT and not (suffix == ("universe", "approved_coins") and value is None)

    def resolve(self, *, _include_origins=True):
        source = self.source_view()
        common = source.get("global", {})
        result = {"portfolio": self._portfolio_view(source.get("portfolio", {})), "global": {}, "long": {}, "short": {}}
        origins = []
        for field in self.catalog.fields:
            shared = _get(common, field.suffix)
            shared_path = ("bot", "global", *field.suffix)
            shared_kind = "schema_default" if shared is ABSENT else "global"
            if shared is ABSENT:
                shared = field.default_value()
            elif field.suffix == ("universe", "ignored_coins") and shared is None:
                shared = []
            if field.inheritable:
                _set(result["global"], field.suffix, deepcopy(shared))
            for side in SIDES:
                path = ("bot", side, *field.suffix)
                value = _get(source.get(side, {}), field.suffix)
                declaration = path if value is not ABSENT else None
                inherited = value is ABSENT or field.suffix == ("universe", "approved_coins") and value is None
                owner = shared_path if inherited and shared_kind != "schema_default" else None if inherited else path
                kind = shared_kind if inherited else "side"
                if inherited:
                    value = deepcopy(shared)
                elif field.suffix == ("universe", "ignored_coins") and value is None:
                    value = []
                for prepared in self._prepared:
                    if prepared.path != path:
                        continue
                    authored = _get(source, (side, *field.suffix))
                    expected = _thaw(prepared.source) if prepared.source_present else ABSENT
                    if authored == expected and (not inherited or shared == _thaw(prepared.shared_source)):
                        value = ResolvedCoinList(
                            prepared.members, _thaw(prepared.source), _thaw(prepared.shared_source),
                            source_present=prepared.source_present,
                            acquired_members=prepared.acquired_members,
                            market_aliases=prepared.market_aliases,
                            available_members=prepared.available_members,
                        )
                _set(result[side], field.suffix, value)
                if _include_origins:
                    origins.append(LeafOrigin(path, owner, "gene" if owner in self._genes else kind, declaration))
        for derived in self._derived:
            _set(result, derived.path[1:], _thaw(derived.value))
            if _include_origins:
                origins = [origin for origin in origins if origin.target != derived.path]
                origins.append(LeafOrigin(derived.path, None, derived.owner))
        # Formatting follows the transform without changing its origin.
        # A fresh derived write clears intersecting stale formatter entries.
        for normalized in self._normalized:
            _set(result, normalized.path[1:], _thaw(normalized.value))
        return result, tuple(origins)

    def effective_view(self):
        resolver = self.resolve
        owned = (type(self) is BotPolicy
                 and getattr(resolver, "__func__", None) is _DEFAULT_POLICY_RESOLVE
                 and self.__dict__.keys() == {"catalog", "_source", "_prepared", "_derived", "_genes", "_normalized"}
                 and type(self.catalog) is SideFieldCatalog and type(self.catalog.fields) is tuple
                 and all(type(entry) is SideField and type(entry.suffix) is tuple
                         and all(type(part) is str for part in entry.suffix) for entry in self.catalog.fields)
                 and type(self._genes) is frozenset
                 and all(type(path) is tuple and all(type(part) is str for part in path) for path in self._genes)
                 and type(self._derived) is tuple
                 and all(type(entry) is _DerivedValue and type(entry.owner) is str
                         and type(entry.path) is tuple and all(type(part) is str for part in entry.path)
                         for entry in self._derived))
        return resolver(_include_origins=False)[0] if owned else resolver()[0]

    def candidate_view(self):
        """Materialize only derived result leaves needed by ordinary replay.

        These explicit result pins are a candidate snapshot, not the original
        authored mask. Resume owners retain source and validated bindings apart.
        """
        result = self.source_view(include_defaults=True)
        for derived in self._derived:
            _set(result, derived.path[1:], _thaw(derived.value))
        return result


_DEFAULT_POLICY_RESOLVE = BotPolicy.resolve
_DEFAULT_POLICY_EFFECTIVE_VIEW = BotPolicy.effective_view


def resolve_bot_policy(source: Mapping, catalog: SideFieldCatalog) -> BotPolicy:
    if not isinstance(source, Mapping) or set(source) - {"portfolio", "global", *SIDES}:
        raise ValueError("bot policy accepts only portfolio/global/long/short scopes")
    source = deepcopy(source)
    if "portfolio" in source and not isinstance(source["portfolio"], Mapping):
        raise TypeError("bot.portfolio must be an object")
    prepared = []
    for scope in ("global", *SIDES):
        values = source.get(scope, {})
        catalog.validate_tree(values, ("bot", scope))
        for suffix in SOURCE_FIELDS:
            value = _get(values, suffix)
            if type(value) is ResolvedCoinList:
                if scope == "global":
                    raise TypeError("prepared source membership belongs to a side")
                if type(value.source_present) is not bool:
                    raise TypeError("prepared source presence must be an exact boolean")
                if not value.source_present and value.source is not None:
                    raise ValueError("an omitted prepared source cannot carry an authored value")
                prepared.append(_PreparedSource(
                    ("bot", scope, *suffix), tuple(value), _freeze(value.source),
                    _freeze(value.shared_source), value.acquired_members, value.market_aliases,
                    value.available_members, value.source_present,
                ))
                if value.source_present:
                    _set(values, suffix, deepcopy(value.source))
                else:
                    values[suffix[0]].pop(suffix[1])
    return BotPolicy(catalog, _freeze(source), tuple(sorted(prepared, key=lambda entry: entry.path)))


class PreparedBotPolicy(dict):
    """Runtime bot view carrying one non-JSON, typed source authority."""

    def __init__(self, values: Mapping, policy: BotPolicy, *, runtime_aliases=frozenset()):
        if type(policy) is not BotPolicy:
            raise TypeError("a typed BotPolicy is required")
        super().__init__(deepcopy(values))
        self._bot_policy = policy
        if (type(runtime_aliases) is not frozenset or any(
            type(path) is not tuple or len(path) != 2 or path[0] not in SIDES
            or not isinstance(path[1], str) or _get(values, path) is ABSENT
            for path in runtime_aliases
        )):
            raise TypeError("compiled aliases require exact owned directional paths")
        self._runtime_aliases = runtime_aliases
        # A detached value projection detects direct changed-value edits. It
        # never supplies source presence or source membership authority.
        self._effective_baseline = _freeze(values)


def get_bot_policy(config: Mapping) -> BotPolicy | None:
    bot = config.get("bot")
    if type(bot) is not PreparedBotPolicy:
        return None
    policy = getattr(bot, "_bot_policy", None)
    if type(policy) is not BotPolicy:
        raise TypeError("prepared bot policy has invalid source authority")
    return policy


def install_bot_policy(config: dict, policy: BotPolicy, *, effective_bot=None,
                       runtime_aliases=frozenset()) -> None:
    """Install a defensive runtime projection after its owning preparation."""
    if type(policy) is not BotPolicy:
        raise TypeError("a typed BotPolicy is required")
    if effective_bot is None:
        values = policy.effective_view()
    else:
        # Install values only. Copying the previous prepared owner would also
        # traverse its discarded catalog, provenance and reconciliation baseline.
        values = deepcopy(dict(effective_bot) if type(effective_bot) is PreparedBotPolicy else effective_bot)
    if effective_bot is None and (
        getattr(policy.resolve, "__func__", None) is not _DEFAULT_POLICY_RESOLVE
        or getattr(policy.effective_view, "__func__", None) is not _DEFAULT_POLICY_EFFECTIVE_VIEW
    ):
        # Foreign resolvers may retain their returned mapping; pruning below
        # must not mutate that caller-owned view.
        values = deepcopy(values)
    # The catalog retains all registered engines; execution exposes only the
    # selected engine. Inactive authored declarations remain in policy._source.
    active = values.get("portfolio", {}).get("strategy_kind")
    active = active.strip().lower() if isinstance(active, str) else None
    known = {field.suffix[1] for field in policy.catalog.fields
             if field.suffix[:1] == ("strategy",)}
    if active in known:
        for side in SIDES:
            strategies = values.get(side, {}).get("strategy", {})
            for kind in tuple(strategies):
                if kind != active:
                    strategies.pop(kind)
    config["bot"] = PreparedBotPolicy(
        values, policy,
        runtime_aliases=runtime_aliases,
    )


def bot_policy_source_view(config: Mapping, *, include_defaults=False, candidate=False):
    """Project trusted source, or the explicitly materialized candidate output.

    Callers apply declared changes through ``apply_bot_policy_patch`` before
    exporting. Plain JSON fields never become a retained internal snapshot.
    """
    from .inherited_bounds import optimize_bounds_source_view
    # Bounds are validated first. The prepared bot's mutable execution tree
    # and catalog will be replaced by a fresh source projection below.
    values = {**config, "bot": {}} if type(config.get("bot")) is PreparedBotPolicy else config
    result = optimize_bounds_source_view(values)
    policy = reconciled_bot_policy(config)
    if policy is not None:
        result["bot"] = (policy.candidate_view() if candidate else
                         policy.source_view(include_defaults=include_defaults))
    return result


def reconciled_bot_policy(config: Mapping) -> BotPolicy | None:
    """Adopt direct changed values without guessing equal-valued declarations.

    Structured patch owners record equal/parent declarations explicitly. Gene
    and derived writers use their channels before installation, so their owned
    values match the baseline and cannot become authored pins here.
    """
    policy = get_bot_policy(config)
    if policy is None:
        return None
    bot = config["bot"]
    baseline = _thaw(bot._effective_baseline)
    expected = policy.effective_view()
    patches = {}
    for scope in ("global", *SIDES):
        registered_view = dict(bot.get(scope, {}))
        for alias in bot._runtime_aliases:
            if alias[0] != scope:
                continue
            current = _get(bot, alias)
            previous = _get(baseline, alias)
            if current != previous or type(current) is not type(previous):
                raise ValueError("compiled native aliases cannot grant authored policy")
            registered_view.pop(alias[1])
        policy.catalog.validate_tree(registered_view, ("bot", scope))
        for field in policy.catalog.fields:
            if scope == "global" and not field.inheritable:
                continue
            path = (scope, *field.suffix)
            current = _get(bot, path)
            previous = _get(baseline, path)
            if current is ABSENT:
                continue  # Deletion/replacement declarations use the patch API.
            if type(current) is ResolvedCoinList:
                frozen = _get(expected, path)
                if (type(frozen) is not ResolvedCoinList or current != previous
                        or current.source != frozen.source
                        or current.shared_source != frozen.shared_source
                        or type(current.acquired_members) is not tuple
                        or current.acquired_members != frozen.acquired_members
                        or current.market_aliases is not frozen.market_aliases
                        or type(current.available_members) is not type(frozen.available_members)
                        or current.available_members != frozen.available_members
                        or type(current.source_present) is not bool
                        or current.source_present != frozen.source_present):
                    raise ValueError("prepared membership edits must pass through the universe source owner")
            elif current != previous or (
                field.suffix in SOURCE_FIELDS and type(_get(expected, path)) is ResolvedCoinList
            ):
                # Replacing a trusted membership wrapper with a plain source
                # is an explicit declaration even when the members are equal.
                # Mutating the wrapper itself remains forbidden above.
                patches[".".join(("bot", *path))] = deepcopy(current)
    for spec in policy.catalog.portfolio_fields:
        path = spec.path[1:]
        current = _get(bot, path)
        if current is not ABSENT and current != _get(baseline, path):
            patches[".".join(spec.path)] = deepcopy(current)
    return apply_bot_policy_patch(policy, patches) if patches else policy


def with_prepared_bot_sources(policy: BotPolicy, prepared_bot: Mapping) -> BotPolicy:
    """Capture only exact prepared source objects, preserving raw omission.

    The universe owner resolves each field's shared binding before this call.
    In particular an inherited ignored list uses the ignored shared source,
    rather than the approved source. No file or metadata value is consulted.
    """
    if type(policy) is not BotPolicy:
        raise TypeError("a typed BotPolicy is required")
    source = policy.source_view()
    prepared = {entry.path: entry for entry in policy._prepared}
    for side in SIDES:
        for suffix in SOURCE_FIELDS:
            path = ("bot", side, *suffix)
            prepared.pop(path, None)
            value = _get(prepared_bot, (side, *suffix))
            if type(value) is not ResolvedCoinList:
                continue
            raw = _get(source, (side, *suffix))
            present = raw is not ABSENT
            inherited = not present or suffix[-1] == "approved_coins" and raw is None
            expected_source = raw if present else None
            field = policy.catalog.find(suffix)
            shared = _get(source, ("global", *suffix), field.default_value())
            if suffix[-1] == "ignored_coins" and shared is None:
                shared = []
            if (type(value.source_present) is not bool or value.source_present != present
                    or value.source != expected_source or inherited and value.shared_source != shared):
                raise ValueError(f"prepared membership does not match {'.'.join(('bot', side, *suffix))} source")
            prepared[path] = _PreparedSource(
                path, tuple(value), _freeze(expected_source),
                _freeze(shared if inherited else value.shared_source), value.acquired_members,
                value.market_aliases, value.available_members, present,
            )
    return replace(policy, _prepared=tuple(prepared[path] for path in sorted(prepared)))


def apply_bot_policy_patch(policy: BotPolicy, replacements: Mapping[str, Any], *, channel="authored") -> BotPolicy:
    """Apply declared replacements, retaining atomic object replacement semantics.

    Gene writes occur at the binding's authoring path. Derived writes affect
    only effective values and never create authored side pins or search axes.
    """
    if type(policy) is not BotPolicy:
        raise TypeError("a typed BotPolicy is required")
    if channel not in {"authored", "gene", "derived"}:
        raise ValueError("unknown bot policy patch channel")
    paths = {}
    for selector, value in replacements.items():
        if not isinstance(selector, str):
            raise TypeError("bot policy selectors must be dotted strings")
        path = tuple(selector.split("."))
        if len(path) < 2 or path[0] != "bot" or path[1] not in {"portfolio", "global", *SIDES} or any(not part for part in path):
            raise ValueError(f"unsupported bot policy selector: {selector}")
        if any(_intersects(path, other) for other in paths):
            raise ValueError("overlapping bot policy replacements")
        if path == ("bot", "global", "enabled"):
            from .activation import GLOBAL_ACTIVATION_ERROR
            raise ValueError(GLOBAL_ACTIVATION_ERROR)
        paths[path] = value
    source = policy.source_view()
    prepared = policy._prepared
    # Coin source replacements invalidate inherited membership without changing
    # numeric transforms. Other authored and gene edits can affect both.
    coin_sources_only = channel == "authored" and bool(paths) and all(
        path[2:] in SOURCE_FIELDS for path in paths
    )
    derived = list(policy._derived) if channel == "derived" or coin_sources_only else []
    genes = set(policy._genes)
    for path, value in paths.items():
        if path[1] == "portfolio":
            spec = next((spec for spec in policy.catalog.portfolio_fields if spec.path == path), None)
            field = None if spec is None else SideField(spec.path[2:], spec.types, spec.nullable,
                                                        None, (None, None), bool(spec.optimizable))
        else:
            field = policy.catalog.find(path[2:])
        if channel in {"gene", "derived"} and field is None:
            raise ValueError("gene and derived writes must target registered leaves")
        if channel == "gene" and (not field.optimizable or not any(
            kind in field.types for kind in (FieldType.FLOAT, FieldType.INTEGER)
        )):
            raise ValueError("gene writes must target optimizer-eligible numeric leaves")
        if channel == "derived":
            if path[1] not in SIDES or field.suffix in SOURCE_FIELDS:
                raise ValueError("derived writes cannot replace source authority")
            _validate_value(field, value, path)
            derived = [entry for entry in derived if entry.path != path]
            derived.append(_DerivedValue(path, _freeze(value), "derived"))
            continue
        if field is None:
            if path[1] == "portfolio":
                raise ValueError("portfolio object replacements belong to their owning validator")
            children = [entry for entry in policy.catalog.fields if entry.suffix[:len(path[2:])] == path[2:]]
            if not children:
                raise ValueError(f"unknown bot policy selector: {'.'.join(path)}")
            # General parent validation stays with the existing patch owner;
            # do not require unrelated/inactive registry descendants here.
            # Weight objects already have an atomic completeness contract.
            weights_path = ("forager", "score_weights")
            if weights_path[:len(path[2:])] == path[2:]:
                weights = _get(value, weights_path[len(path[2:]):])
                if weights is not ABSENT:
                    from .bot import normalize_forager_score_weights
                    normalize_forager_score_weights(
                        weights, path=".".join(("bot", path[1], *weights_path)),
                    )
        if channel == "gene" and FieldType.INTEGER in field.types:
            if field.suffix != ("risk", "max_positions"):
                raise ValueError("integer gene requires an owning canonical adapter")
            from .bot import normalize_position_count
            value = normalize_position_count(value, path=".".join(path))
        _set(source, path[1:], deepcopy(value))
        from .universe import raw_side_universe_sources, source_inherits_shared
        # Common changes invalidate only inheriting sides. Explicit file pins
        # and ignored-null clears retain their unchanged acquired facts.
        prepared = tuple(entry for entry in prepared if not _intersects(path, entry.path)
                         and not (path[:2] == ("bot", "global") and _intersects(path[2:], entry.path[2:])
                                  and source_inherits_shared(
                                      entry.path[-1], raw_side_universe_sources({"bot": source}, entry.path[-1]),
                                      entry.path[1])))
        derived = [entry for entry in derived if not _intersects(path, entry.path)]
        if channel == "gene":
            genes.add(path)
        else:
            genes = {entry for entry in genes if not _intersects(path, entry)}
    result = resolve_bot_policy(source, policy.catalog)
    normalized = ()
    if coin_sources_only:
        normalized = policy._normalized
    elif channel == "derived":
        # A derived write does not reopen unrelated formatter representations.
        normalized = tuple(entry for entry in policy._normalized
                           if not any(_intersects(path, entry.path) for path in paths))
    return replace(result, _prepared=prepared, _derived=tuple(derived),
                   _genes=frozenset(genes), _normalized=normalized)


def resolve_coin_bot_policy(policy: BotPolicy, patch: Mapping, *, coin: str,
                            strategy_kind: str, hsl_signal_mode="coin"):
    """Apply only permissions granted by the existing coin-patch owner.

    File materialization precedes this operation. Operational live patches have
    their own consumer; this function projects only the bot policy and origins.
    """
    if type(policy) is not BotPolicy:
        raise TypeError("a typed BotPolicy is required")
    if patch.get("override_config_path"):
        raise ValueError("coin bot resolution requires materialized override files")
    from .overrides import _extract_allowed_patch, nested_update
    allowed = _extract_allowed_patch(
        patch, coin=coin, source=f"coin_overrides.{coin}", strict=True,
        strategy_kind=strategy_kind, hsl_signal_mode=hsl_signal_mode,
    )
    effective, origins = policy.resolve()
    origins = list(origins)
    for side, values in allowed.get("bot", {}).items():
        if side not in SIDES:
            continue
        def visit(node, suffix=()):
            for key, value in node.items():
                path = (*suffix, key)
                if isinstance(value, Mapping):
                    visit(value, path)
                else:
                    field = policy.catalog.find(path)
                    target = ("bot", side, *path)
                    if field is not None:
                        _validate_value(field, value, target)
                    origins[:] = [origin for origin in origins if origin.target != target]
                    origins.append(LeafOrigin(target, ("coin_overrides", coin, *target), "coin"))
        visit(values)
        nested_update(effective[side], deepcopy(values))
    return effective, tuple(origins)


def get_side_field_catalog():
    """Build the canonical directional catalog without consulting authored data."""
    from .field_registry import get_field_registry
    from .bot_defaults import get_common_bot_defaults

    return SideFieldCatalog.from_registry(get_field_registry(), common_defaults=get_common_bot_defaults())


def with_normalized_bot_values(policy, effective_bot):
    """Retain owning formatter output without changing source or result pins.

    Normalized weights and integral coercions are effective values. Reusable
    source exports keep the original declarations; candidate exports materialize
    only explicit optimizer-derived overlays.
    """
    raw = replace(policy, _normalized=()).effective_view()
    entries = []
    for scope in ("global", *SIDES):
        for field in policy.catalog.fields:
            if scope == "global" and not field.inheritable:
                continue
            if field.suffix in SOURCE_FIELDS:
                continue
            path = (scope, *field.suffix)
            value = _get(effective_bot, path)
            if value is not ABSENT and (value != _get(raw, path) or type(value) is not type(_get(raw, path))):
                entries.append(_DerivedValue(("bot", *path), _freeze(value), "normalization"))
    for spec in policy.catalog.portfolio_fields:
        path = spec.path[1:]
        value = _get(effective_bot, path)
        if value is not ABSENT and (value != _get(raw, path) or type(value) is not type(_get(raw, path))):
            entries.append(_DerivedValue(spec.path, _freeze(value), "normalization"))
    return replace(policy, _normalized=tuple(entries))


def apply_bot_config_patch(config, overrides, *, channel="authored", policy_source=None, bounds_source=None):
    """Record canonical declarations after their existing validated patch owner.

    Non-bot selectors keep their owning behavior. This facade never interprets
    serialized metadata and never resolves source files. Equal declarations and
    parent replacements retain presence through the same typed source API.
    """
    from .migrations.v9 import reject_retired_risk_path

    for selector in overrides:
        if isinstance(selector, str):
            reject_retired_risk_path(selector)
    if policy_source is not None and type(policy_source) is not BotPolicy:
        raise TypeError("patch source must be an exact BotPolicy")
    policy = (policy_source if policy_source is not None else
              reconciled_bot_policy(config) if channel == "authored" else get_bot_policy(config))
    if policy is None:
        return False
    selected = {key: value for key, value in overrides.items()
                if isinstance(key, str) and (key == "bot" or key.startswith("bot."))}
    if channel == "authored" and any(
        key in {"bot", "bot.portfolio"} or key.startswith("bot.portfolio.") for key in selected
    ):
        from .authored import validate_authored_config
        from .risk_memory import validate_loss_gate_replacement
        from .schema import get_expanded_config_prototype
        if "bot" in selected:
            # Source documents flatten a bare bot key into leaf patches.
            # This runtime API receives normalized, atomic selectors.
            validate_loss_gate_replacement(("bot",), selected["bot"])
        # Portfolio/root replacements use the canonical authored owner. The
        # side catalog alone cannot authorize unknown account-wide children.
        validate_authored_config(
            {"optimize": {"fixed_runtime_overrides": selected}},
            get_expanded_config_prototype(), policy_context=config,
        )
    for selector, value in selected.items():
        path = tuple(selector.split("."))
        if channel == "authored" and (path == ("bot",) or path[:2] == ("bot", "portfolio")
                                      and policy.catalog.find(path[2:]) is None):
            source = policy.source_view()
            if path == ("bot",):
                source = deepcopy(value)
            else:
                _set(source, path[1:], deepcopy(value))
            updated = resolve_bot_policy(source, policy.catalog)
            policy = replace(updated, _prepared=tuple(
                entry for entry in policy._prepared if not _intersects(path, entry.path)))
        else:
            policy = apply_bot_policy_patch(policy, {selector: value}, channel=channel)
    if selected:
        install_bot_policy(config, policy)
    if any(key == "optimize" or key == "optimize.bounds" or key.startswith("optimize.bounds.")
           for key in overrides):
        from .inherited_bounds import apply_inherited_bounds_patch
        bound_options = {} if bounds_source is None else {"source_bounds": bounds_source}
        apply_inherited_bounds_patch(config, overrides, **bound_options)
    return True
