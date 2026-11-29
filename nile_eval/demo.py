"""Constructed candidate release diagnostics, not a trained-model benchmark."""
import argparse
import json
from pathlib import Path
from .evaluate import evaluate


def run():
    labels=[dict(id=str(i),group='unit-'+str(i),label=i%2,slices=['critical'] if i<40 else []) for i in range(200)]
    base=[dict(id=r['id'],prediction=r['label'] if i<40 else 1-r['label']) for i,r in enumerate(labels)]
    candidate=[dict(id=r['id'],prediction=1-r['label'] if i<40 else r['label']) for i,r in enumerate(labels)]
    splits=dict(train=['synthetic-train'],dev=['synthetic-dev'],test=[r['group'] for r in labels])
    policy=dict(min_units=20,min_coverage=.9,max_regression=.02,min_global_gain=0,alpha=.05,bootstrap_samples=2000,seed=42,slices=['critical'])
    sliced=evaluate(labels,base,candidate,splits,policy)
    abstain=[dict(id=r['id'],prediction=r['label'] if i<5 else None) for i,r in enumerate(labels)]
    coverage=evaluate(labels,base,abstain,splits,policy)
    return dict(scope='constructed synthetic binary predictions, no fitted model or observed failure prevalence',slice_regression=sliced,abstention_trap=coverage)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output');a=p.parse_args()
    result=run();text=json.dumps(result,indent=2)
    if a.output:Path(a.output).write_text(text+'\n')
    print(json.dumps({k:v['decision'] for k,v in result.items() if isinstance(v,dict)}))
    if result['slice_regression']['decision']!='fail' or result['abstention_trap']['decision']!='fail':raise SystemExit(1)
