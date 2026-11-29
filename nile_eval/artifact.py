"""Recompute release inputs, optionally refit the original-source experiment.

Neither mode authenticates the files. Refit uses the same experiment code and
can detect changed stored claims, not independently validate the methodology.
"""
import json
import math
from pathlib import Path
import tempfile
from .evaluate import evaluate, ContractError


def read_json(path):
    path = Path(path)
    if path.stat().st_size > 20_000_000:
        raise ContractError('study file exceeds local verification budget')
    try:
        return json.loads(path.read_text())
    except (ValueError, UnicodeError) as exc:
        raise ContractError('invalid study JSON') from exc


def verify_study(path):
    path = Path(path)
    def read(name):
        return read_json(path/(name+'.json'))
    study = read('study')
    if not isinstance(study, dict) or not isinstance(study.get('release'), dict):
        raise ContractError('study must contain a release object')
    recomputed = evaluate(read('labels'), read('baseline'), read('candidate'), read('splits'), read('policy'))
    if recomputed != study['release']:
        raise ContractError('stored release differs from recomputed inputs')
    return dict(decision=recomputed['decision'], checks=len(recomputed['checks']),
                provenance=recomputed['provenance'],
                scope='release inputs only; no refit, probability-diagnostic verification, signature or lineage proof')


def equivalent(a, b, tolerance=1e-12):
    """Exact structure/types; only finite float values allow numerical drift."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k], tolerance) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)
    return a == b


def refit_study(path, data, *, expected_sha='pinned'):
    from .banknote import run, SOURCE_SHA256
    path = Path(path)
    verified = verify_study(path)
    original = read_json(path/'study.json')
    with tempfile.TemporaryDirectory() as root:
        output = Path(root)/'refit'
        rebuilt = run(data, output, expected_sha=SOURCE_SHA256 if expected_sha == 'pinned' else expected_sha)
        # Every exported aligned model/policy/split input must reproduce exactly.
        for name in ['labels', 'baseline', 'candidate', 'splits', 'policy']:
            if read_json(path/(name+'.json')) != read_json(output/(name+'.json')):
                raise ContractError('source refit changed exported '+name)
        exact = ['scope', 'dataset', 'splits', 'slice_policy', 'models', 'release', 'attribution']
        for field in exact:
            if field not in original or original[field] != rebuilt[field]:
                raise ContractError('source refit changed study '+field)
        if not equivalent(original.get('probability_diagnostics'), rebuilt['probability_diagnostics']):
            raise ContractError('source refit changed probability diagnostics')
    return dict(**verified, source_refit_equal=True,
                float_tolerance=dict(relative=1e-12, absolute=1e-12),
                excluded_fields=['timing', 'total_seconds', 'environment'],
                refit_scope='same experiment code and current libraries; not independent validation or authenticated source truth')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory'); p.add_argument('--data', help='pinned original source, enables experiment refit')
    a = p.parse_args()
    result = refit_study(a.directory, a.data) if a.data else verify_study(a.directory)
    print(json.dumps(result, indent=2))
