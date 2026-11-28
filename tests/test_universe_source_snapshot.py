"""Operation-local source projection preserves authority without retaining a cache."""
from copy import deepcopy
import pytest
import config.bot_inheritance as inheritance
from config.universe import (get_side_universe_sources, materialize_side_universe_sources,
                             raw_side_universe_sources, shared_universe_source,
                             source_inherits_shared, universe_source_view)
from test_universe_inherited_sources import policy_config


@pytest.mark.parametrize('field', ['approved_coins', 'ignored_coins'])
@pytest.mark.parametrize('source', [{}, {'global': {'universe': {'approved_coins': ['BTC'], 'ignored_coins': ['ETH']}}},
    {'global': {'universe': {'approved_coins': ['BTC']}}, 'long': {'universe': {'approved_coins': [], 'ignored_coins': None}},
     'short': {'universe': {'approved_coins': None, 'ignored_coins': ['ETH']}}}])
def test_one_read_keeps_source_presence_and_copy_isolation(field, source):
    """Explicit empties, inheritance and null retain existing public semantics."""
    config = policy_config(source)
    common = shared_universe_source(config, field)
    authored = raw_side_universe_sources(config, field)
    expected = {side: deepcopy(common if source_inherits_shared(field, authored, side) else authored[side])
                for side in ('long', 'short')}
    if field == 'ignored_coins':
        expected = {side: [] if value is None else value for side, value in expected.items()}
    actual = get_side_universe_sources(config, field)
    assert actual == expected
    actual['long'] = ['MUTATED']
    assert get_side_universe_sources(config, field) == expected
    assert universe_source_view(config)['bot'] == source


def test_combined_read_reconciles_once_and_does_not_cache(monkeypatch):
    """A following direct edit must be observed, despite sharing within one read."""
    config = policy_config({'global': {'universe': {'approved_coins': ['BTC']}}})
    original = inheritance.reconciled_bot_policy
    calls = []
    def reconciled(value):
        """Observe authority checks without replacing their implementation."""
        calls.append(value)
        return original(value)
    monkeypatch.setattr(inheritance, 'reconciled_bot_policy', reconciled)
    assert get_side_universe_sources(config, 'approved_coins') == {'long': ['BTC'], 'short': ['BTC']}
    assert len(calls) == 1
    config['bot']['global']['universe']['approved_coins'] = ['ETH']
    assert get_side_universe_sources(config, 'approved_coins') == {'long': ['ETH'], 'short': ['ETH']}
    assert len(calls) == 2


def test_materialized_membership_is_checked_before_replacement():
    """Tampering cannot disappear when a writer installs a new prepared source."""
    config = policy_config({'global': {'universe': {'approved_coins': ['BTC']}}})
    materialize_side_universe_sources(config, 'approved_coins', {'long': ['BTC'], 'short': ['BTC']})
    config['bot']['long']['universe']['approved_coins'].source_present = True
    with pytest.raises(ValueError, match='prepared membership edits'):
        materialize_side_universe_sources(config, 'approved_coins', {'long': ['ETH'], 'short': ['ETH']})


@pytest.mark.parametrize('operation', [get_side_universe_sources, shared_universe_source, raw_side_universe_sources])
def test_invalid_field_still_fails(operation):
    """Unknown source fields cannot enter the internal projection helpers."""
    with pytest.raises(KeyError):
        operation(policy_config({}), 'not-a-source')


def test_materialization_preserves_error_order_and_explicit_sources(monkeypatch):
    """Check once before replacement; explicit source claims cannot grant pins."""
    config = policy_config({'global': {'universe': {'approved_coins': ['BTC']}},
                            'long': {'universe': {'approved_coins': ['ETH']}}})
    original = inheritance.reconciled_bot_policy
    calls = []
    def reconciled(value):
        """Retain all authority checks while counting this writer's work."""
        calls.append(value)
        return original(value)
    monkeypatch.setattr(inheritance, 'reconciled_bot_policy', reconciled)
    materialize_side_universe_sources(config, 'approved_coins', {'long': ['ETH'], 'short': ['BTC']},
                                     sources={'long': ['ETH']})
    assert len(calls) == 1
    assert config['bot']['short']['universe']['approved_coins'].shared_source == ['BTC']
    with pytest.raises(ValueError, match='prepared membership does not match'):
        materialize_side_universe_sources(deepcopy(config), 'approved_coins', {'long': ['SOL']},
                                         sources={'long': ['SOL']})
    with pytest.raises(KeyError):
        materialize_side_universe_sources(config, 'unknown', {})
    config['bot']['long']['universe']['approved_coins'].source_present = False
    # The original writer reconciles first too: preserve its tampering error.
    with pytest.raises(ValueError, match='prepared membership edits'):
        materialize_side_universe_sources(config, 'unknown', {})
