import json
import math
import pytest
from nile_eval.banknote import load,split,probability_metrics,choose_threshold
from nile_eval.evaluate import ContractError


def test_source_dedup_and_conflict(tmp_path):
    path=tmp_path/'d.txt';path.write_text('1,2,3,4,0\n1,2,3,4,0\n2,3,4,5,1\n')
    rows,q=load(path,None)
    assert q['duplicate_rows_removed']==1 and len(rows)==2
    with pytest.raises(ContractError):load(path,'bad')
    path.write_text('1,2,3,4,0\n1,2,3,4,1\n')
    with pytest.raises(ContractError):load(path,None)


def test_probability_metrics_reference():
    result=probability_metrics([0,1],[.25,.75])
    assert result['brier']==pytest.approx(.0625)
    assert result['log_loss']==pytest.approx(-math.log(.75))
    assert result['ece_equal_width']==pytest.approx(.25)
    assert sum(r['units'] for r in result['reliability'])==2

@pytest.mark.parametrize('p',[float('nan'),float('inf'),-.1,1.1,True])
def test_invalid_probabilities(p):
    with pytest.raises(ContractError):probability_metrics([0],[p])


def test_threshold_ties_nearest_half():
    threshold,selection=choose_threshold([0,1],[.1,.9])
    assert threshold==.5


def test_split_is_deterministic_disjoint_and_order_independent():
    rows=[dict(id=str(i),group=str(i),features=(i,i,1,2),label=i%2) for i in range(1000)]
    a=split(rows);b=split(list(reversed(rows)))
    assert {k:{r['id'] for r in v} for k,v in a.items()}=={k:{r['id'] for r in v} for k,v in b.items()}
    assert sum(len(v) for v in a.values())==1000
    assert not {r['id'] for r in a['train']}&{r['id'] for r in a['test']}
