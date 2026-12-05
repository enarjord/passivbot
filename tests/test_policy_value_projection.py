"""Value-only policy projection preserves ordinary source and reporting semantics."""
from dataclasses import replace
import pytest
import config.bot_inheritance as inheritance
from config.bot_inheritance import BotPolicy, apply_bot_policy_patch, resolve_bot_policy, with_prepared_bot_sources
from config.universe import ResolvedCoinList
from test_bot_inheritance import catalog


@pytest.mark.parametrize('channel', ['authored', 'gene', 'derived'])
def test_effective_values_equal_full_origin_resolution(channel):
    """Every write channel returns the same detached values and full origins."""
    base = resolve_bot_policy({'global': {'risk': {'capacity': 2.0}}}, catalog())
    policy = apply_bot_policy_patch(base, {'bot.short.risk.capacity': 3.0}, channel=channel)
    expected, origins = policy.resolve()
    actual = policy.effective_view()
    assert actual == expected and policy.resolve()[1] == origins
    actual['short']['risk']['capacity'] = 99
    assert policy.effective_view() == expected


def test_value_projection_does_not_construct_unused_origins(monkeypatch):
    """Avoid discarded reporting work without suppressing requested reporting."""
    policy = resolve_bot_policy({}, catalog())
    original = inheritance.LeafOrigin
    calls = []

    def origin(*args):
        """Count reporting allocations without changing their values."""
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(inheritance, 'LeafOrigin', origin)
    value = policy.effective_view()
    assert not calls
    full, origins = policy.resolve()
    assert value == full and calls and origins


def test_prepared_membership_retains_its_type_and_source_authority():
    """Value-only projection must preserve rich prepared coin-list metadata."""
    policy = resolve_bot_policy({}, catalog())
    effective = policy.effective_view()
    effective['long']['universe']['approved_coins'] = ResolvedCoinList(
        ['AAA'], None, ['AAA'], source_present=False,
    )
    policy = with_prepared_bot_sources(policy, effective)
    full, origins = policy.resolve()
    actual = policy.effective_view()
    expected = full['long']['universe']['approved_coins']
    members = actual['long']['universe']['approved_coins']
    assert type(members) is ResolvedCoinList and members == expected
    assert vars(members) == vars(expected)
    members.append('OTHER')
    assert policy.effective_view()['long']['universe']['approved_coins'] == expected
    assert policy.resolve()[1] == origins


@pytest.mark.parametrize('scope', ['instance', 'class', 'subclass'])
def test_foreign_resolve_protocol_is_retained(monkeypatch, scope):
    """Existing resolvers which accept no new keyword still work unchanged."""
    policy = resolve_bot_policy({}, catalog())
    sentinel = {'custom': scope}
    if scope == 'instance':
        object.__setattr__(policy, 'resolve', lambda: (sentinel, ()))
    elif scope == 'class':
        monkeypatch.setattr(BotPolicy, 'resolve', lambda self: (sentinel, ()))
    else:
        class Foreign(BotPolicy):
            """A pre-existing consumer override without private keyword support."""
            def resolve(self):
                """Return the override's custom effective view."""
                return sentinel, ()
        policy = Foreign(policy.catalog, policy._source)
    assert policy.effective_view() is sentinel


def test_invalid_foreign_gene_metadata_is_not_silently_accepted():
    """Retain original errors for unsupported direct policy construction."""
    policy = replace(resolve_bot_policy({}, catalog()), _genes=None)
    with pytest.raises(TypeError):
        policy.resolve()
    with pytest.raises(TypeError):
        policy.effective_view()


def test_derived_origin_filter_and_private_projection_contract():
    """Removing discarded origins never changes requested overwrite provenance."""
    policy = resolve_bot_policy({'short': {'risk': {'capacity': 2.0}}}, catalog())
    policy = apply_bot_policy_patch(policy, {'bot.short.risk.capacity': 4.0}, channel='derived')
    value, origins = policy.resolve()
    assert policy.resolve(_include_origins=False) == (value, ())
    selected = [origin for origin in origins if origin.target == ('bot', 'short', 'risk', 'capacity')]
    assert [(x.source, x.kind, x.declaration) for x in selected] == [(None, 'derived', None)]


def test_normalization_and_prepared_membership_share_no_mutable_views():
    """Formatting overlays retain prepared-source authority and fresh values."""
    policy = resolve_bot_policy({}, catalog())
    effective = policy.effective_view()
    effective['long']['universe']['approved_coins'] = ResolvedCoinList(
        ['AAA'], None, ['AAA'], source_present=False,
    )
    policy = with_prepared_bot_sources(policy, effective)
    normalized = policy.effective_view()
    normalized['short']['risk']['capacity'] = 3.0
    policy = inheritance.with_normalized_bot_values(policy, normalized)
    actual = policy.effective_view()
    assert actual == policy.resolve()[0] and actual['short']['risk']['capacity'] == 3.0
    assert vars(actual['long']['universe']['approved_coins']) == vars(
        policy.resolve()[0]['long']['universe']['approved_coins'])
    actual['long']['universe']['approved_coins'].append('OTHER')
    assert policy.effective_view()['long']['universe']['approved_coins'] == ['AAA']


@pytest.mark.parametrize('scope', ['instance', 'class', 'instance_effective_view'])
def test_install_detaches_foreign_resolver_before_strategy_pruning(monkeypatch, scope):
    """Installing an override never removes engines from its caller-owned view."""
    from copy import deepcopy
    from types import SimpleNamespace
    policy = resolve_bot_policy({}, catalog())
    fields = policy.catalog.fields + (SimpleNamespace(suffix=('strategy', 'inactive')),)
    object.__setattr__(policy, 'catalog', SimpleNamespace(fields=fields))
    values = {'portfolio': {'strategy_kind': 'active'},
              'long': {'strategy': {'active': {}, 'inactive': {'value': 1}}},
              'short': {'strategy': {'active': {}, 'inactive': {'value': 2}}}}
    # Include both names so installation recognizes the active strategy.
    policy.catalog.fields += (SimpleNamespace(suffix=('strategy', 'active')),)
    original = deepcopy(values)
    if scope == 'instance':
        object.__setattr__(policy, 'resolve', lambda: (values, ()))
    elif scope == 'instance_effective_view':
        object.__setattr__(policy, 'effective_view', lambda: values)
    else:
        monkeypatch.setattr(BotPolicy, 'resolve', lambda self: (values, ()))
    config = {}
    inheritance.install_bot_policy(config, policy)
    assert values == original
    assert 'inactive' not in config['bot']['long']['strategy']
    assert 'inactive' not in config['bot']['short']['strategy']
