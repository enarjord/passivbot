"""Canonical worker exports remain optional, ordered CPU-owned record hints."""
import json
import pickle
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
sys.path.insert(0,str(Path(__file__).parent/'optimization'))
from test_native_planning import inputs
from config_utils import new_config_cleaner
from optimization.callback import build_pymoo_record_entry, _prepare_record_source
from optimization.native_planner_workers import _with_record_source, _plan_parameters
import optimize


@pytest.fixture(scope='module')
def prepared():
    """One public fixture owns independent canonical source and metrics."""
    planner,vector=inputs(suite=True)
    plan=planner.prepare('record',vector)
    return planner,plan


def kwargs(prepared):
    """Build complete record inputs with actual template-owned provenance."""
    planner,plan=prepared
    return dict(vector=plan.vector,metrics={},template=planner.base.config,
                build_config_fn=optimize.individual_to_config,
                overrides_fn=optimize.optimizer_overrides,overrides_list=[],
                prepared_config=plan.record_config)


def test_worker_hint_matches_complete_record_and_retains_detachment(prepared):
    """Only source export moves: complete JSON and mutable ownership stay exact."""
    cleaner=new_config_cleaner();kw=kwargs(prepared);plan=prepared[1]
    hint=_prepare_record_source(plan.record_config,plan.vector,cleaner)
    expected=build_pymoo_record_entry(**kw,clean_config_fn=cleaner)
    actual=build_pymoo_record_entry(**kw,clean_config_fn=cleaner,prepared_source=hint)
    assert json.dumps(actual,sort_keys=True,allow_nan=False)==json.dumps(expected,sort_keys=True,allow_nan=False)
    before=deepcopy(hint.authored);actual['config']['bot']['global']['universe']['approved_coins'].append('changed')
    assert hint.authored==before


def test_successful_hint_avoids_export_but_preserves_metrics(prepared,monkeypatch):
    """The parent owns new GPU metrics and recorder work after pre-export."""
    import optimization.callback as callback
    cleaner=new_config_cleaner();kw=kwargs(prepared);plan=prepared[1]
    hint=_prepare_record_source(plan.record_config,plan.vector,cleaner)
    def forbidden(_):
        """A matched hint must not repeat canonical source export."""
        pytest.fail('canonical export repeated')
    forbidden._native_catalog_token=cleaner._native_catalog_token
    kw['metrics']={'constraint_violation':0.0}
    row=build_pymoo_record_entry(**kw,clean_config_fn=forbidden,prepared_source=hint)
    assert row['metrics']['constraint_violation']==0.0


@pytest.mark.parametrize('mismatch',['vector','owner','catalog','exporter','ordinary_cleaner'])
def test_mismatched_hint_uses_existing_parent_export(prepared,mismatch):
    """Stale vectors, owner identity, catalog or exporter never grant reuse."""
    cleaner=new_config_cleaner();kw=kwargs(prepared);plan=prepared[1]
    hint=_prepare_record_source(plan.record_config,plan.vector,cleaner)
    if mismatch=='vector':hint=replace(hint,vector=(*plan.vector,0.0))
    elif mismatch=='owner':hint=replace(hint,owner=deepcopy(plan.record_config))
    elif mismatch=='catalog':hint=replace(hint,catalog=object())
    elif mismatch=='exporter':hint=replace(hint,exporter=None)
    calls=[]
    def tracked(config):
        """Count the normal source cleaner without changing its contract."""
        calls.append(1);return cleaner(config)
    if mismatch!='ordinary_cleaner':tracked._native_catalog_token=cleaner._native_catalog_token
    actual=build_pymoo_record_entry(**kw,clean_config_fn=tracked,prepared_source=hint)
    assert calls==[1]
    assert actual==build_pymoo_record_entry(**kw,clean_config_fn=cleaner)


def test_wire_preserves_owner_alias_and_detaches_parent(prepared):
    """The trusted process wire retains identity while separating memory."""
    plan=prepared[1];hinted=_with_record_source(plan,new_config_cleaner())
    transported=pickle.loads(pickle.dumps(_plan_parameters(hinted,freeze=False)))
    assert transported.record_source.owner is transported.record_config
    assert transported.record_config is not plan.record_config
    assert transported.record_source.catalog==new_config_cleaner()._native_catalog_token
    assert transported.record_source.authored==hinted.record_source.authored


def test_failed_worker_hint_preserves_admission_and_original_error(prepared,monkeypatch):
    """Export failures fall back at record time with unchanged error details."""
    import optimization.callback as callback
    plan=prepared[1];original=callback._record_source
    def broken(*_args):
        """A canonical exporter fault is repeated at the original boundary."""
        raise ValueError('source export failure')
    monkeypatch.setattr(callback,'_record_source',broken)
    assert _with_record_source(plan,new_config_cleaner()) is plan
    with pytest.raises(ValueError,match='^source export failure$'):
        build_pymoo_record_entry(**kwargs(prepared),clean_config_fn=new_config_cleaner())


def test_screening_and_disabled_workers_do_not_export(prepared,monkeypatch):
    """Screened stages and ordinary pools keep their original behavior."""
    import optimization.callback as callback
    plan=prepared[1]
    def forbidden(*_args):
        """Partial work cannot create complete result records."""
        pytest.fail('unexpected source export')
    monkeypatch.setattr(callback,'_prepare_record_source',forbidden)
    assert _with_record_source(plan,None) is plan
    screened=replace(plan,stage='screening',record_config=None)
    assert _with_record_source(screened,new_config_cleaner()) is screened


def test_unserializable_hint_keeps_original_wire_and_parent_record(prepared,monkeypatch):
    """A hint transport fault cannot become a candidate preparation failure."""
    import optimization.callback as callback
    plan=prepared[1];cleaner=new_config_cleaner()
    hint=_prepare_record_source(plan.record_config,plan.vector,cleaner)
    assert type(hint.catalog) is str and len(hint.catalog)==64
    bad=replace(hint,authored={'unpicklable':lambda:None})
    monkeypatch.setattr(callback,'_prepare_record_source',lambda *_args:bad)
    assert _with_record_source(plan,cleaner) is plan
    assert pickle.loads(pickle.dumps(_plan_parameters(plan,freeze=False))).record_source is None
    assert build_pymoo_record_entry(**kwargs(prepared),clean_config_fn=cleaner)['config']


def test_catalog_identity_is_stable_in_another_process():
    """Spawned planners compare declaration values rather than object IDs."""
    import subprocess,os
    cleaner=new_config_cleaner();env=dict(os.environ)
    env['PYTHONPATH']=str(Path(__file__).parents[1]/'src')
    result=subprocess.run([sys.executable,'-c','from config_utils import new_config_cleaner; print(new_config_cleaner()._native_catalog_token)'],env=env,capture_output=True,text=True,timeout=20,check=True)
    assert result.stdout.strip().splitlines()[-1]==cleaner._native_catalog_token
