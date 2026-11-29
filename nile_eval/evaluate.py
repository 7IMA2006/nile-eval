"""Deterministic paired bootstrap over aligned, independent evaluation units."""
import hashlib
import json
import math
import random

class ContractError(ValueError):pass


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def fingerprint(value):return hashlib.sha256(canonical(value).encode()).hexdigest()
def name(value):
    if not isinstance(value,str) or not value.strip() or len(value)>200:raise ContractError('names must be nonblank strings <=200 characters')
    return value


def binary(value,nullable=False):
    if nullable and value is None:return
    if type(value) is not int or value not in (0,1):raise ContractError('labels/predictions must be integer 0/1, prediction may be null')


def align(rows,label):
    if not isinstance(rows,list) or not 1<=len(rows)<=10000:raise ContractError('input rows must contain 1..10000 entries')
    output={}
    for row in rows:
        required={'id','group','label','slices'} if label else {'id','prediction'}
        if not isinstance(row,dict) or set(row)!=required:raise ContractError('unexpected row schema')
        rid=name(row['id'])
        if rid in output:raise ContractError('duplicate ID')
        if label:
            name(row['group']);binary(row['label'])
            if not isinstance(row['slices'],list) or len(row['slices'])>20:raise ContractError('slice list required, <=20')
            for item in row['slices']:name(item)
            if len(set(row['slices']))!=len(row['slices']):raise ContractError('duplicate slice')
        else:binary(row['prediction'],nullable=True)
        output[rid]=row
    return output


def validate_policy(policy):
    expected={'min_units','min_coverage','max_regression','min_global_gain','alpha','bootstrap_samples','seed','slices'}
    if not isinstance(policy,dict) or set(policy)!=expected:raise ContractError('policy must use the exact documented schema')
    for key,lo,hi in [('min_units',2,10000),('bootstrap_samples',1000,20000),('seed',0,2**32-1)]:
        if type(policy[key]) is not int or not lo<=policy[key]<=hi:raise ContractError('invalid '+key)
    for key in ['min_coverage','max_regression','min_global_gain','alpha']:
        value=policy[key]
        if type(value) not in (int,float) or not 0<=value<=1 or not math.isfinite(value):raise ContractError('invalid '+key)
    if not .01<=policy['alpha']<=.2:raise ContractError('alpha must be .01.. .2')
    slices=policy['slices']
    if not isinstance(slices,list) or len(slices)>10:raise ContractError('declare <=10 slices')
    for item in slices:name(item)
    if len(set(slices))!=len(slices) or 'all' in slices:raise ContractError('unique slice names, all reserved')
    return policy


def paired_interval(deltas,*,samples,seed,alpha):
    """Percentile bootstrap of paired mean differences; empirical/approximate."""
    rng=random.Random(seed);n=len(deltas)
    means=sorted(sum(deltas[rng.randrange(n)] for _ in range(n))/n for _ in range(samples))
    low=means[max(0,math.floor(samples*alpha/2))]
    high=means[min(samples-1,math.ceil(samples*(1-alpha/2))-1)]
    return [low,high]


def metrics(labels,predictions):
    n=len(labels);covered=sum(p is not None for p in predictions)
    correct=sum(p is not None and p==y for y,p in zip(labels,predictions))
    # Fixed denominator prevents high selective accuracy hiding abstention.
    return dict(units=n,coverage=covered/n,accuracy_all=correct/n,selective_accuracy=correct/covered if covered else None,
                confusion={str(y)+str(p):sum(a==y and b==p for a,b in zip(labels,predictions)) for y in [0,1] for p in [0,1]},abstentions=n-covered)


def evaluate(labels,baseline,candidate,split_manifest,policy):
    validate_policy(policy)
    y=align(labels,True);b=align(baseline,False);c=align(candidate,False)
    if y.keys()!=b.keys() or y.keys()!=c.keys():raise ContractError('prediction IDs must match labels exactly, no dropped or extra rows')
    if not isinstance(split_manifest,dict) or set(split_manifest)!={'train','dev','test'}:raise ContractError('train/dev/test group manifest required')
    groups={}
    for split,items in split_manifest.items():
        if not isinstance(items,list):raise ContractError('split groups must be lists')
        for item in items:name(item)
        if len(set(items))!=len(items):raise ContractError('duplicate split group')
        groups[split]=set(items)
    if groups['train']&groups['dev'] or groups['train']&groups['test'] or groups['dev']&groups['test']:raise ContractError('split group leakage')
    eval_groups=[r['group'] for r in y.values()]
    if len(set(eval_groups))!=len(eval_groups):raise ContractError('one evaluation row per independent group; aggregate or cluster externally')
    if set(eval_groups)!=groups['test']:raise ContractError('evaluation groups must exactly equal test manifest')
    declared=set(policy['slices'])
    if any(set(r['slices'])-declared for r in y.values()):raise ContractError('row contains undeclared slice')
    # Explicit CPU budget: implementation is an educational scalar bootstrap.
    work=sum(1+len(r['slices']) for r in y.values())*policy['bootstrap_samples']
    if work>20_000_000:raise ContractError('bootstrap work budget exceeded; reduce rows/slices/samples')
    family=1+len(declared);alpha=policy['alpha']/family
    if policy['bootstrap_samples']*alpha/2<5:raise ContractError('too few bootstrap tail draws for declared interval family')
    checks=[]
    for index,slice_name in enumerate(['all']+policy['slices']):
        ids=sorted(rid for rid,row in y.items() if slice_name=='all' or slice_name in row['slices'])
        if len(ids)<policy['min_units']:
            checks.append(dict(slice=slice_name,units=len(ids),decision='inconclusive',reasons=['insufficient_units']));continue
        truth=[y[i]['label'] for i in ids];bp=[b[i]['prediction'] for i in ids];cp=[c[i]['prediction'] for i in ids]
        bm=metrics(truth,bp);cm=metrics(truth,cp)
        deltas=[int(p is not None and p==v)-int(q is not None and q==v) for v,q,p in zip(truth,bp,cp)]
        delta=sum(deltas)/len(deltas)
        interval=paired_interval(deltas,samples=policy['bootstrap_samples'],seed=policy['seed']+index,alpha=alpha)
        reasons=[];decision='pass'
        if cm['coverage']<policy['min_coverage']:reasons.append('coverage_below_floor');decision='fail'
        boundary=policy['min_global_gain'] if slice_name=='all' else -policy['max_regression']
        if interval[1]<boundary:reasons.append('upper_bound_below_required_delta');decision='fail'
        elif interval[0]<boundary:
            reasons.append('uncertainty_crosses_required_delta')
            if decision!='fail':decision='inconclusive'
        checks.append(dict(slice=slice_name,units=len(ids),baseline=bm,candidate=cm,accuracy_delta=delta,interval=interval,required_delta=boundary,decision=decision,reasons=reasons))
    overall='fail' if any(x['decision']=='fail' for x in checks) else ('inconclusive' if any(x['decision']=='inconclusive' for x in checks) else 'pass')
    return dict(schema=1,decision=overall,checks=checks,policy=policy,
                interval_method='paired percentile bootstrap; Bonferroni-adjusted nominal alpha per predeclared check, approximate not a coverage guarantee',
                provenance={'labels_sha256':fingerprint(sorted(labels,key=lambda r:r['id'])),'baseline_sha256':fingerprint(sorted(baseline,key=lambda r:r['id'])),'candidate_sha256':fingerprint(sorted(candidate,key=lambda r:r['id'])),'splits_sha256':fingerprint({k:sorted(v) for k,v in split_manifest.items()}),'policy_sha256':fingerprint(policy)},
                limits=['caller-supplied labels/group lineage may be wrong','bootstrap independence assumed, not established','no model deployment or authority to promote'])
