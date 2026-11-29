"""Re-run a stored study's paired evaluation from original aligned inputs."""
import json
from pathlib import Path
from .evaluate import evaluate,ContractError


def verify_study(path):
    path=Path(path)
    def read(name):return json.loads((path/(name+'.json')).read_text())
    study=read('study');recomputed=evaluate(read('labels'),read('baseline'),read('candidate'),read('splits'),read('policy'))
    if recomputed!=study['release']:raise ContractError('stored release differs from recomputed inputs')
    return dict(decision=recomputed['decision'],checks=len(recomputed['checks']),provenance=recomputed['provenance'],scope='same-environment recomputation, not signature or dataset lineage proof')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory');a=p.parse_args();print(json.dumps(verify_study(a.directory),indent=2))
