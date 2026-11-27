"""Copy isolation and projection regressions for planner preparation."""
from copy import deepcopy
import pytest
from config.bot_inheritance import SideField, resolve_bot_policy, _freeze
from config.field_spec import FieldType


def declaration(default):
    """Build an exact internal declaration."""
    return SideField(('risk','value'), (FieldType.FLOAT,), False, default, (None,None), False)


@pytest.mark.parametrize('value', [None, 1, 0.5, 'x', True, {'a':[1,2]}])
def test_owned_immutable_declaration_is_shareable(value):
    """A frozen declaration remains equal when copied and has no mutable leaf."""
    field=declaration(_freeze(value))
    assert deepcopy(field) is field


def test_foreign_mutable_declaration_is_detached():
    """Direct construction must not share a mutable payload."""
    field=declaration({'items':[]})
    copied=deepcopy(field)
    assert copied is not field
    copied.default['items'].append(1)
    assert field.default=={'items':[]}


def test_subclass_and_extra_state_keep_deepcopy():
    """A frozen base does not make foreign state immutable."""
    class Foreign(SideField):
        pass
    field=Foreign(('x',),(FieldType.FLOAT,),False,1,(None,None),False)
    object.__setattr__(field,'extra',[])
    copied=deepcopy(field)
    assert copied is not field
    copied.extra.append(2)
    assert field.extra==[]
    own=declaration(1)
    object.__setattr__(own,'extra',[])
    assert deepcopy(own) is not own


def test_resolve_keeps_independent_mutable_projections():
    """Repeated resolution cannot expose one caller's edits to the next."""
    from test_bot_inheritance import catalog
    policy=resolve_bot_policy({'global':{'risk':{'capacity':2.0}}},catalog())
    first,origins=policy.resolve()
    first['long']['risk']['capacity']=99
    first['global']['universe']['approved_coins'].append('X')
    second,other=policy.resolve()
    assert second['long']['risk']['capacity']==2.0
    assert second['global']['universe']['approved_coins']==['AAA']
    assert origins==other
