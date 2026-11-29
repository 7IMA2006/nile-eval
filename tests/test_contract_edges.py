import json
import pytest
from nile_eval.banknote import probability_metrics, choose_threshold
from nile_eval.evaluate import ContractError, validate_policy
from nile_eval.artifact import verify_study, equivalent


@pytest.mark.parametrize('bins',[0,-1,True,1.5,101,None])
def test_bins_contract(bins):
    with pytest.raises(ContractError):probability_metrics([0],[.3],bins)


@pytest.mark.parametrize('labels,probs', [([],[]),([0],[.1,.2]),([0],[]),([True],[.2]),([0],[10**1000]),(None,[.2]),([0],None),([0],[float('nan')])])
def test_shared_probability_and_threshold_contract(labels,probs):
    for f in [choose_threshold,probability_metrics]:
        with pytest.raises(ContractError):f(labels,probs)


def test_policy_huge_integer_rejected_without_float_overflow():
    p=dict(min_units=20,min_coverage=10**1000,max_regression=.02,min_global_gain=0,alpha=.05,bootstrap_samples=1000,seed=42,slices=[])
    with pytest.raises(ContractError):validate_policy(p)


@pytest.mark.parametrize('study',[[],{},None,dict(release=[]),dict(release='pass')])
def test_malformed_study_contract(tmp_path,study):
    (tmp_path/'study.json').write_text(json.dumps(study))
    with pytest.raises(ContractError):verify_study(tmp_path)


def test_float_tolerance_never_hides_structure_or_nonfinite():
    assert equivalent({'x':[.1]}, {'x':[.1+1e-14]})
    assert not equivalent({'x':[.1]}, {'x':[.2]})
    assert not equivalent({'x':1}, {'x':True})
    assert not equivalent(float('nan'),float('nan'))
