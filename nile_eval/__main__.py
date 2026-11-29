"""Read aligned JSON arrays and a predeclared policy; emit a diagnostic only."""
import argparse
import json
from pathlib import Path
from .evaluate import evaluate,ContractError


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['labels','baseline','candidate','splits','policy','output']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    def read(path):
        path=Path(path)
        if path.stat().st_size>5_000_000:raise ContractError('input file exceeds 5 MB')
        return json.loads(path.read_text())
    result=evaluate(read(a.labels),read(a.baseline),read(a.candidate),read(a.splits),read(a.policy))
    with Path(a.output).open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({'decision':result['decision'],'output':a.output}))
    return {'pass':0,'fail':2,'inconclusive':3}[result['decision']]

if __name__=='__main__':raise SystemExit(main())
