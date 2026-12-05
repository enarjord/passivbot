"""Copy safety for exact immutable optimizer binding declarations."""
import sys
from pathlib import Path
from copy import deepcopy
from dataclasses import replace
import pytest
sys.path.insert(0,str(Path(__file__).parent/'optimization'))
from test_native_planning import inputs
from config.inherited_bounds import BoundPlan,get_bound_plan
from optimization.bounds import Bound


def plan():
    """Return a trusted synthetic native binding plan."""
    planner,_=inputs()
    return get_bound_plan(planner.base.config)


def test_owned_binding_plan_is_shared():
    """Exact immutable authority remains identical through config copies."""
    original=plan();assert deepcopy(original) is original


@pytest.mark.parametrize('field,value',[('bindings',[]),('unused_bounds',[]),('source_signature',[])])
def test_foreign_mutable_plan_fields_are_detached(field,value):
    """Directly constructed mutable payloads retain ordinary copy semantics."""
    original=replace(plan(),**{field:value});copied=deepcopy(original)
    assert copied is not original and getattr(copied,field) is not value


def test_mutable_binding_and_bound_payloads_are_detached():
    """An immutable shell must not hide mutable gene metadata or bounds."""
    original=plan();binding=replace(original.bindings[0],bound=Bound([1],2),authoring_path=['bot'])
    original=replace(original,bindings=(binding,));copied=deepcopy(original)
    assert copied.bindings[0].bound.low is not binding.bound.low
    assert copied.bindings[0].authoring_path is not binding.authoring_path


def test_extended_plan_preserves_cycles():
    """Fallback copies extra state, including a cycle to its owning plan."""
    original=plan();extra=[original];object.__setattr__(original,'extension',extra)
    copied=deepcopy(original)
    assert copied is not original and copied.extension is not extra and copied.extension[0] is copied


def test_subclass_copy_retains_type_and_detaches_state():
    """Foreign subclass constructors retain the standard copy protocol."""
    class Derived(BoundPlan):
        """Foreign extension of the trusted binding declaration."""
    original=plan();foreign=Derived(original.bindings,original.unused_bounds,original.source_signature,original.strategy_kind,original.hsl_scope)
    object.__setattr__(foreign,'extension',[]);copied=deepcopy(foreign)
    assert type(copied) is Derived and copied is not foreign and copied.extension is not foreign.extension


@pytest.mark.parametrize('kind',['none_id','numpy_low','extra_binding'])
def test_foreign_binding_metadata_retains_fallback(kind):
    """Nonstandard immutable scalars and injected metadata remain conservative."""
    import numpy as np
    original=plan();entry=original.bindings[0]
    if kind=='none_id':entry=replace(entry,native_ids=(None,))
    elif kind=='numpy_low':entry=replace(entry,bound=Bound(np.float64(entry.bound.low),entry.bound.high))
    else:object.__setattr__(entry,'extension',[])
    original=replace(original,bindings=(entry,));copied=deepcopy(original)
    assert copied is not original and copied==original
    if kind=='extra_binding':assert copied.bindings[0].extension is not entry.extension


def test_shared_plan_keeps_aliases_but_detaches_mutable_siblings():
    """Sharing declaration authority never shares mutable user containers."""
    original=plan();sibling=[];copied=deepcopy([original,original,sibling])
    assert copied[0] is original and copied[1] is original and copied[2] is not sibling
