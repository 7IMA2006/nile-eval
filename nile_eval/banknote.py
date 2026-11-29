"""Actual heldout model experiment; old benchmark, not real banknote security."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import time
from .evaluate import evaluate,ContractError,fingerprint

SOURCE_URL='https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt'
SOURCE_SHA256='d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9'


def load(path,expected_sha=SOURCE_SHA256):
    raw=Path(path).read_bytes()
    if expected_sha is not None and hashlib.sha256(raw).hexdigest()!=expected_sha:raise ContractError('source checksum mismatch')
    unique={};duplicates=0
    for row in csv.reader(raw.decode().splitlines()):
        if len(row)!=5:raise ContractError('expected four numeric features plus binary class')
        try:features=tuple(float(x) for x in row[:4]);label=int(row[4])
        except ValueError as exc:raise ContractError('invalid numeric/label') from exc
        if not all(math.isfinite(x) for x in features) or label not in (0,1):raise ContractError('invalid finite features/binary class')
        gid=fingerprint(features)
        if gid in unique:
            if unique[gid]['label']!=label:raise ContractError('conflicting duplicate feature labels')
            duplicates+=1;continue
        unique[gid]=dict(id=gid,group=gid,features=features,label=label)
    return sorted(unique.values(),key=lambda r:r['id']),dict(raw_rows=len(unique)+duplicates,unique_feature_rows=len(unique),duplicate_rows_removed=duplicates,source_sha256=hashlib.sha256(raw).hexdigest())


def split(rows):
    # Feature-hash assignment, independent of target labels and row order.
    parts={k:[] for k in ['train','dev','test']}
    for row in rows:
        bucket=int(hashlib.sha256(('split-v1:'+row['group']).encode()).hexdigest()[:8],16)%10
        parts['train' if bucket<6 else 'dev' if bucket<8 else 'test'].append(row)
    if any(len(part)<20 or {r['label'] for r in part}!={0,1} for part in parts.values()):raise ContractError('split too small or missing class')
    return parts


def validate_probabilities(labels, probabilities):
    if not isinstance(labels,list) or not isinstance(probabilities,list):raise ContractError('probability inputs must be lists')
    if not 1<=len(labels)<=10000 or len(labels)!=len(probabilities):raise ContractError('aligned 1..10000 probability rows required')
    if any(type(y) is not int or y not in (0,1) for y in labels):raise ContractError('binary labels required')
    if any(type(p) not in (int,float) or not 0<=p<=1 or not math.isfinite(p) for p in probabilities):raise ContractError('probabilities must be finite 0..1')


def probability_metrics(labels,probabilities,bins=10):
    validate_probabilities(labels,probabilities)
    if type(bins) is not int or not 1<=bins<=100:raise ContractError('bins must be integer 1..100')
    n=len(labels);brier=sum((p-y)**2 for y,p in zip(labels,probabilities))/n
    clipped=[min(1-1e-15,max(1e-15,p)) for p in probabilities]
    loss=-sum(y*math.log(p)+(1-y)*math.log(1-p) for y,p in zip(labels,clipped))/n
    reliability=[];ece=0
    for b in range(bins):
        values=[(y,p) for y,p in zip(labels,probabilities) if min(bins-1,int(p*bins))==b]
        if values:
            observed=sum(y for y,p in values)/len(values);mean=sum(p for y,p in values)/len(values)
            ece+=len(values)/n*abs(observed-mean)
            reliability.append(dict(bin=b,units=len(values),mean_probability=mean,positive_rate=observed))
    return dict(brier=brier,log_loss=loss,ece_equal_width=ece,bins=bins,reliability=reliability,scope='descriptive heldout probability diagnostics, not calibration guarantee')


def choose_threshold(labels,probs):
    validate_probabilities(labels,probs)
    # Tune only on dev, baseline and candidate use same grid/rule.
    grid=[.2,.3,.4,.5,.6,.7,.8]
    accuracy=lambda threshold:sum(int(p>=threshold)==y for y,p in zip(labels,probs))/len(labels)
    winner=max(grid,key=lambda t:(accuracy(t),-abs(t-.5),-t))
    return winner,dict(grid=grid,selected=winner,dev_accuracy=accuracy(winner),selection='max dev accuracy; tie nearest .5 then smaller threshold')


def run(path,output_dir,expected_sha=SOURCE_SHA256):
    import numpy as np
    import sklearn
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.dummy import DummyClassifier
    out=Path(output_dir)
    # Do not overwrite prior experiment; an interrupted directory needs review.
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();rows,quality=load(path,expected_sha);parts=split(rows)
    X=lambda k:np.asarray([r['features'] for r in parts[k]])
    Y=lambda k:np.asarray([r['label'] for r in parts[k]])
    # Mean-variance slice boundary learned ONLY from training features.
    boundary=float(np.median(X('train')[:,0]))
    models={'baseline':DummyClassifier(strategy='prior'),'candidate':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42))}
    predictions={};probabilities={};settings={};timings={}
    for name,model in models.items():
        start=time.monotonic();model.fit(X('train'),Y('train'));fit=time.monotonic()-start
        dev_probs=model.predict_proba(X('dev'))[:,list(model.classes_).index(1)].tolist()
        threshold,selection=choose_threshold(Y('dev').tolist(),dev_probs)
        start=time.monotonic();test_probs=model.predict_proba(X('test'))[:,list(model.classes_).index(1)].tolist();inference=time.monotonic()-start
        predictions[name]=[dict(id=r['id'],prediction=int(p>=threshold)) for r,p in zip(parts['test'],test_probs)]
        probabilities[name]=probability_metrics(Y('test').tolist(),test_probs)
        settings[name]=dict(type=type(model).__name__,threshold_selection=selection,parameters='prior classifier' if name=='baseline' else 'StandardScaler(train only) + LogisticRegression(C=1,max_iter=1000,random_state=42)')
        timings[name]=dict(fit_seconds=round(fit,6),test_predict_seconds=round(inference,6))
    labels=[dict(id=r['id'],group=r['group'],label=r['label'],slices=['low_variance' if r['features'][0]<=boundary else 'high_variance']) for r in parts['test']]
    manifest={k:[r['group'] for r in v] for k,v in parts.items()}
    # Fixed study policy, never adjusted in response to heldout outcome.
    policy=dict(min_units=30,min_coverage=1.,max_regression=.02,min_global_gain=0.,alpha=.05,bootstrap_samples=3000,seed=42,slices=['low_variance','high_variance'])
    report=evaluate(labels,predictions['baseline'],predictions['candidate'],manifest,policy)
    evidence=dict(scope='actual single deterministic heldout split on old UCI benchmark; no fraud/security deployment claim',dataset=quality,splits={k:dict(rows=len(v),class_counts={str(y):sum(r['label']==y for r in v) for y in (0,1)}) for k,v in parts.items()},slice_policy=dict(feature='variance',threshold=boundary,learned_from='train features only'),models=settings,probability_diagnostics=probabilities,release=report,timing=timings,total_seconds=round(time.monotonic()-started,3),environment=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__),attribution='Lohweg, V. (2012). Banknote Authentication. UCI Machine Learning Repository. DOI10.24432/C55P57. CC BY4.0; numeric deduplication/hash splitting/model predictions adapted here.')
    for name,obj in [('labels',labels),('baseline',predictions['baseline']),('candidate',predictions['candidate']),('splits',manifest),('policy',policy),('study',evidence)]:
        (out/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    # No raw feature vectors or serialized executable model are published.
    return evidence

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args()
    report=run(a.data,a.output_dir);print(json.dumps(dict(decision=report['release']['decision'],dataset=report['dataset'],splits=report['splits'],timing=report['timing']),indent=2))
