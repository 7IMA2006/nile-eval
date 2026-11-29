import copy
import math
import pytest
from nile_eval.evaluate import evaluate,ContractError,paired_interval,metrics


def fixture(n=100):
    labels=[dict(id=str(i),group='g'+str(i),label=i%2,slices=[]) for i in range(n)]
    base=[dict(id=r['id'],prediction=r['label']) for r in labels]
    split=dict(train=['train-only'],dev=['dev-only'],test=[r['group'] for r in labels])
    policy=dict(min_units=20,min_coverage=.9,max_regression=.02,min_global_gain=0,alpha=.05,bootstrap_samples=1000,seed=42,slices=[])
    return labels,base,copy.deepcopy(base),split,policy


def test_identical_predictions_paired_delta_zero_deterministic():
    args=fixture();a=evaluate(*args);b=evaluate(*args)
    assert a==b and a['checks'][0]['interval']==[0,0]
    assert a['decision']=='pass' # noninferiority=0, not proof of superiority


def test_certain_improvement_and_regression():
    y,b,c,s,p=fixture();b=[dict(id=r['id'],prediction=1-r['label']) for r in y]
    assert evaluate(y,b,c,s,p)['checks'][0]['interval']==[1,1]
    assert evaluate(y,c,b,s,p)['decision']=='fail'


def test_abstention_cannot_game_selective_accuracy():
    y,b,c,s,p=fixture()
    for r in c[5:]:r['prediction']=None
    result=evaluate(y,b,c,s,p)
    assert result['checks'][0]['candidate']['selective_accuracy']==1
    assert result['checks'][0]['candidate']['accuracy_all']==.05
    assert result['decision']=='fail'


def test_slice_regression_caught_despite_global_gain():
    y,b,c,s,p=fixture(200);p['slices']=['critical'];p['bootstrap_samples']=2000
    for i in range(200):
        y[i]['slices']=['critical'] if i<40 else []
        b[i]['prediction']=y[i]['label'] if i<40 else 1-y[i]['label']
        c[i]['prediction']=1-y[i]['label'] if i<40 else y[i]['label']
    result=evaluate(y,b,c,s,p)
    assert result['checks'][0]['accuracy_delta']>0
    assert result['checks'][1]['accuracy_delta']==-1
    assert result['decision']=='fail'


def test_missing_slice_inconclusive_not_ignored():
    y,b,c,s,p=fixture();p['slices']=['missing']
    result=evaluate(y,b,c,s,p)
    assert result['decision']=='inconclusive'
    assert result['checks'][1]['reasons']==['insufficient_units']


def test_interval_crossing_policy_boundary_inconclusive():
    y,b,c,s,p=fixture()
    for i in range(100):
        b[i]['prediction']=y[i]['label'] if i%2 else 1-y[i]['label']
        c[i]['prediction']=1-b[i]['prediction']
    result=evaluate(y,b,c,s,p)
    assert result['decision']=='inconclusive'
    assert result['checks'][0]['interval'][0]<0<result['checks'][0]['interval'][1]

@pytest.mark.parametrize('change',['missing','extra','duplicate'])
def test_misaligned_predictions_rejected(change):
    y,b,c,s,p=fixture()
    if change=='missing':c.pop()
    elif change=='extra':c.append(dict(id='extra',prediction=1))
    else:c.append(c[0])
    with pytest.raises(ContractError):evaluate(y,b,c,s,p)

@pytest.mark.parametrize('change',['overlap','group_duplicate','test_missing','undeclared','bad_label','bool_prediction'])
def test_bad_lineage_or_contract(change):
    y,b,c,s,p=fixture()
    if change=='overlap':s['train'].append(s['test'][0])
    elif change=='group_duplicate':y[1]['group']=y[0]['group']
    elif change=='test_missing':s['test'].pop()
    elif change=='undeclared':y[0]['slices']=['secret']
    elif change=='bad_label':y[0]['label']=2
    else:c[0]['prediction']=True
    with pytest.raises(ContractError):evaluate(y,b,c,s,p)

@pytest.mark.parametrize('value',[float('nan'),float('inf'),-1,True])
def test_invalid_policy(value):
    y,b,c,s,p=fixture();p['min_coverage']=value
    with pytest.raises(ContractError):evaluate(y,b,c,s,p)


def test_order_independent_input_provenance():
    y,b,c,s,p=fixture();a=evaluate(y,b,c,s,p)
    assert evaluate(list(reversed(y)),list(reversed(b)),list(reversed(c)),s,p)==a


def test_no_coverage_selective_accuracy_is_null():
    assert metrics([0,1],[None,None])['selective_accuracy'] is None


def test_independent_exhaustive_mean_support():
    # For paired deltas [-1,+1], two independent resamples have mean -1,0,+1.
    interval=paired_interval([-1,1],samples=1000,seed=7,alpha=.05)
    assert interval==[-1,1]
