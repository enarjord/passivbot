"""Private compact transport must preserve complete canonical result records."""
import json,pickle
from copy import deepcopy
from dataclasses import replace
import pytest
from test_native_planning import inputs
import optimize
import optimization.callback as cb
from config_utils import new_config_cleaner
from optimization.evaluation_contract import recorded_evaluation_contract
from optimization.native_planner_workers import _with_record_source,_plan_parameters

@pytest.fixture(scope='module')
def owned():
    """Use a public two-window source and real canonical CPU helpers."""
    planner,vector=inputs(suite=True)
    plan=planner.prepare('owned',vector)
    return planner,plan

def setup_case(owned):
    """Own every mutable config, source hint and transport independently."""
    planner,base=owned;cleaner=new_config_cleaner()
    plan=replace(base,record_config=deepcopy(base.record_config))
    hinted=_with_record_source(plan,cleaner)
    token=cb._record_contract_fingerprint(recorded_evaluation_contract(planner.base.config))
    return planner,cleaner,hinted,token

def compact(plan,cleaner,token):
    """Exercise the real picklable process payload, not a direct shared object."""
    result=cb._compact_record_plan(_plan_parameters(plan,False),cleaner,token,())
    return pickle.loads(pickle.dumps(result,pickle.HIGHEST_PROTOCOL))

def kwargs(planner,plan,cleaner,source=None):
    """Parent payload owns observations; transport owns no fitness or metrics."""
    return dict(vector=plan.vector,metrics={'constraint_violation':0.0},template=planner.base.config,
                build_config_fn=optimize.individual_to_config,overrides_fn=optimize.optimizer_overrides,
                overrides_list=[],prepared_config=plan.record_config,prepared_source=source,
                clean_config_fn=cleaner)

@pytest.mark.parametrize('suite_metrics',[None,{}, {'window':{'cagr':0.1}}])
def test_complete_record_matches_original_hint(owned,suite_metrics):
    """Canonical configs, metrics, contract and suite provenance remain exact."""
    planner,cleaner,plan,token=setup_case(owned);small=compact(plan,cleaner,token)
    assert small.record_config is None and type(small.record_source) is cb._RecordEnvelope
    old=kwargs(planner,plan,cleaner,plan.record_source);new=kwargs(planner,small,cleaner,small.record_source)
    if suite_metrics is not None:
        old['metrics']['suite_metrics']=suite_metrics;new['metrics']['suite_metrics']=deepcopy(suite_metrics)
    a=cb.build_pymoo_record_entry(**old);b=cb.build_pymoo_record_entry(**new)
    expected_json= json.dumps(a,sort_keys=True,allow_nan=False)
    assert json.dumps(b,sort_keys=True,allow_nan=False)==expected_json

@pytest.mark.parametrize('coins',['absent',None,[],{}, {'bybit':['HYPE']}])
@pytest.mark.parametrize('anchor',[None,{}, {'kind':'unit','id':0}])
def test_runtime_provenance_presence_and_values(owned,coins,anchor):
    """Presence is distinct from null/empty; anchor uses exact non-None semantics."""
    planner,cleaner,plan,token=setup_case(owned)
    if coins=='absent':plan.record_config['backtest'].pop('coins',None)
    else:plan.record_config['backtest']['coins']=deepcopy(coins)
    if anchor is None:plan.record_config.pop('_optimizer_anchor',None)
    else:plan.record_config['_optimizer_anchor']=deepcopy(anchor)
    small=compact(plan,cleaner,token)
    old=cb.build_pymoo_record_entry(**kwargs(planner,plan,cleaner,plan.record_source))
    new=cb.build_pymoo_record_entry(**kwargs(planner,small,cleaner,small.record_source))
    assert new==old

@pytest.mark.parametrize('field,value',[
    ('vector',(123.0,)),('exporter',None),('catalog','stale'),('contract','0'*64),
    ('overrides',('mirror_short_from_long',)),('coins_present','yes'),('authored',None),
])
def test_guard_mismatch_rebuilds_completely(owned,field,value):
    """No partial provenance/source reuse survives a mismatched guard."""
    planner,cleaner,plan,token=setup_case(owned);small=compact(plan,cleaner,token)
    source=replace(small.record_source,**{field:value});calls=[]
    def tracked(config):
        calls.append(1);return cleaner(config)
    tracked._native_catalog_token=cleaner._native_catalog_token
    actual=cb.build_pymoo_record_entry(**kwargs(planner,small,tracked,source))
    expected=cb.build_pymoo_record_entry(**kwargs(planner,small,cleaner,None))
    assert calls==[1] and actual==expected

def test_detached_rows_and_outputs(owned):
    """Parent edits cannot mutate the worker hint or another emitted record."""
    planner,cleaner,plan,token=setup_case(owned);small=compact(plan,cleaner,token)
    source=small.record_source;before=deepcopy(source.authored)
    row=cb.build_pymoo_record_entry(**kwargs(planner,small,cleaner,source))
    row['config']['bot']['global']['universe']['approved_coins'].append('CHANGED')
    assert source.authored==before and source.authored is not plan.record_source.authored

def test_disabled_and_failed_compaction_keeps_original(owned,monkeypatch):
    """Optional compression never moves the original failure boundary."""
    planner,cleaner,plan,token=setup_case(owned)
    assert cb._compact_record_plan(plan,cleaner,None,()) is plan
    assert cb._compact_record_plan(replace(plan,record_source=None),cleaner,token,()).record_config is plan.record_config
    monkeypatch.setattr(pickle,'dumps',lambda *args,**kwargs:(_ for _ in ()).throw(ValueError('wire error')))
    assert cb._compact_record_plan(plan,cleaner,token,()) is plan

def test_prefilter_record_still_matches(owned):
    """A prefilter row compacts only after its own successful canonical export."""
    planner,cleaner,plan,token=setup_case(owned)
    plan=replace(plan,prefilter_payload={'metrics':{'evaluation_origin':'config_prefilter'}})
    small=compact(plan,cleaner,token)
    old=kwargs(planner,plan,cleaner,plan.record_source);new=kwargs(planner,small,cleaner,small.record_source)
    old['metrics']['evaluation_origin']='config_prefilter';new['metrics']['evaluation_origin']='config_prefilter'
    assert cb.build_pymoo_record_entry(**old)==cb.build_pymoo_record_entry(**new)

@pytest.mark.parametrize('mismatch',['builder','overrides_function','overrides_list','template_contract'])
def test_parent_context_change_rebuilds(owned,mismatch):
    """Run context, canonical builder and override ownership remain parent-owned."""
    from optimization.evaluation_contract import CONTRACT_CACHE_KEY
    planner,cleaner,plan,token=setup_case(owned);small=compact(plan,cleaner,token)
    kw=kwargs(planner,small,cleaner,small.record_source)
    if mismatch=='builder':
        def builder(*args,**kwargs):return optimize.individual_to_config(*args,**kwargs)
        kw['build_config_fn']=builder
    elif mismatch=='overrides_function':
        def overrides(*args,**kwargs):return optimize.optimizer_overrides(*args,**kwargs)
        kw['overrides_fn']=overrides
    elif mismatch=='overrides_list':kw['overrides_list']=['mirror_short_from_long']
    else:
        kw['template']=deepcopy(planner.base.config);kw['template'].pop(CONTRACT_CACHE_KEY,None)
        kw['template']['bot']['portfolio']['hedge_mode']=not kw['template']['bot']['portfolio'].get('hedge_mode',False)
    if mismatch=='template_contract':
        # This authored policy no longer owns the cached BoundPlan. Both paths
        # must raise the same original authority error, never reuse stale data.
        with pytest.raises(ValueError,match='binding plan does not match source authority'):
            cb.build_pymoo_record_entry(**dict(kw,prepared_source=None))
        with pytest.raises(ValueError,match='binding plan does not match source authority'):
            cb.build_pymoo_record_entry(**kw)
        return
    expected=cb.build_pymoo_record_entry(**dict(kw,prepared_source=None))
    assert cb.build_pymoo_record_entry(**kw)==expected

def test_actual_spawned_compact_wire_preserves_complete_record(owned):
    """A real CPU-only child returns the compact plan with detached canonical data."""
    import time
    from optimization.native_planner_workers import OrderedCandidateWorkers
    planner,cleaner,plan,token=setup_case(owned)
    with OrderedCandidateWorkers(planner,workers=1,max_pending=2,prepare_record_sources=True,compact_record_sources=True) as workers:
        workers.submit('spawned',plan.vector)
        deadline=time.monotonic()+20;small=None
        while small is None and time.monotonic()<deadline:small=workers.poll(timeout=.05)
        assert small is not None and small.record_config is None
        assert type(small.record_source) is cb._RecordEnvelope
        assert small.record_source.catalog==cleaner._native_catalog_token
        actual=cb.build_pymoo_record_entry(**kwargs(planner,small,cleaner,small.record_source))
        expected=cb.build_pymoo_record_entry(**kwargs(planner,plan,cleaner,plan.record_source))
        assert actual==expected

def test_matched_envelope_never_repeats_parent_export(owned):
    """Equal output alone cannot hide silently falling back on every record."""
    planner,cleaner,plan,token=setup_case(owned);small=compact(plan,cleaner,token)
    def forbidden(_config):pytest.fail('matched envelope repeated canonical export')
    forbidden._native_catalog_token=cleaner._native_catalog_token
    actual=cb.build_pymoo_record_entry(**kwargs(planner,small,forbidden,small.record_source))
    assert actual==cb.build_pymoo_record_entry(**kwargs(planner,plan,cleaner,plan.record_source))

def test_single_scenario_full_record_parity():
    """Non-suite records retain the original resolved-coin provenance."""
    planner,vector=inputs(suite=False);base=planner.prepare('single',vector)
    planner,cleaner,plan,token=setup_case((planner,base));small=compact(plan,cleaner,token)
    assert small.record_config is None
    assert cb.build_pymoo_record_entry(**kwargs(planner,small,cleaner,small.record_source))==cb.build_pymoo_record_entry(**kwargs(planner,plan,cleaner,plan.record_source))

def test_nan_vector_declines_even_when_tuple_identity_matches(owned):
    """Tuple's identity shortcut must not admit an unbounded NaN transport value."""
    planner,cleaner,plan,token=setup_case(owned);small=compact(plan,cleaner,token)
    vector=(float('nan'),);source=replace(small.record_source,vector=vector)
    assert not cb._envelope_context_matches(source,vector,cleaner,optimize.individual_to_config,optimize.optimizer_overrides,[])


def test_worker_compact_serialization_pickles_once_without_full_config_probe(owned,monkeypatch):
    """Compact worker transport serializes once on the happy path and falls back on pickle fault."""
    from optimization.native_planner_workers import _serialize_worker_plan
    planner,base=owned;cleaner=new_config_cleaner()
    plan=replace(base,record_config=deepcopy(base.record_config))
    token=cb._record_contract_fingerprint(recorded_evaluation_contract(planner.base.config))
    calls=[];real_dumps=pickle.dumps
    def counted(obj,protocol=None):
        data=real_dumps(obj,protocol=protocol);calls.append(len(data));return data
    monkeypatch.setattr(pickle,'dumps',counted)
    payload=_serialize_worker_plan(plan,cleaner,compact_records=True,record_contract=token,overrides=())
    assert len(calls)==1 and calls[0]==len(payload)
    restored=pickle.loads(payload)
    assert restored.record_config is None and type(restored.record_source) is cb._RecordEnvelope

    # An unpicklable hint falls back to the complete original wire without failing preparation.
    hint=cb._prepare_record_source(plan.record_config,plan.vector,cleaner)
    bad=replace(hint,authored={'unpicklable':lambda:None})
    monkeypatch.setattr(cb,'_prepare_record_source',lambda *_args:bad)
    fallback_payload=_serialize_worker_plan(plan,cleaner,compact_records=True,record_contract=token,overrides=())
    fallback=pickle.loads(fallback_payload)
    assert fallback.record_source is None and fallback.record_config is not None


def test_envelope_rejection_increments_counter_and_logs_once(owned,monkeypatch,caplog):
    """Envelope fallback increments the rejection counter and logs once at DEBUG."""
    import logging
    planner,cleaner,plan,token=setup_case(owned);small=compact(plan,cleaner,token)
    bad=replace(small.record_source,catalog='stale')
    monkeypatch.setattr(cb,'_ENVELOPE_REJECTIONS',0)
    with caplog.at_level(logging.DEBUG):
        cb.build_pymoo_record_entry(**kwargs(planner,small,cleaner,bad))
        cb.build_pymoo_record_entry(**kwargs(planner,small,cleaner,bad))
    assert cb._ENVELOPE_REJECTIONS==2
    msgs=[r.message for r in caplog.records if 'compact record envelope' in r.message]
    assert len(msgs)==1
