import json
from pathlib import Path
import subprocess
import sys
import pytest
from nile_eval.evaluate import evaluate,ContractError


def test_cli_pass_fail_inconclusive_and_overwrite(tmp_path):
    labels=[dict(id=str(i),group=str(i),label=1,slices=[]) for i in range(30)]
    predictions=[dict(id=str(i),prediction=1) for i in range(30)]
    split=dict(train=[],dev=[],test=[str(i) for i in range(30)])
    policy=dict(min_units=20,min_coverage=.9,max_regression=.02,min_global_gain=0,alpha=.05,bootstrap_samples=1000,seed=42,slices=[])
    for name,data in [('labels',labels),('baseline',predictions),('candidate',predictions),('splits',split),('policy',policy)]:
        (tmp_path/(name+'.json')).write_text(json.dumps(data))
    command=[sys.executable,'-m','nile_eval']
    for name in ['labels','baseline','candidate','splits','policy']:command+=['--'+name,str(tmp_path/(name+'.json'))]
    output=tmp_path/'output.json';command+=['--output',str(output)]
    assert subprocess.run(command,capture_output=True,timeout=10).returncode==0
    before=output.read_bytes()
    assert subprocess.run(command,capture_output=True,timeout=10).returncode!=0
    assert output.read_bytes()==before
    output.unlink()
    (tmp_path/'candidate.json').write_text(json.dumps([dict(id=str(i),prediction=None) for i in range(30)]))
    assert subprocess.run(command,capture_output=True,timeout=10).returncode==2
    output.unlink()
    policy['min_units']=100;(tmp_path/'policy.json').write_text(json.dumps(policy))
    assert subprocess.run(command,capture_output=True,timeout=10).returncode==3


def test_small_tail_simulation_budget_rejected():
    labels=[dict(id=str(i),group=str(i),label=1,slices=[]) for i in range(30)]
    preds=[dict(id=str(i),prediction=1) for i in range(30)]
    policy=dict(min_units=20,min_coverage=.9,max_regression=.02,min_global_gain=0,alpha=.01,bootstrap_samples=1000,seed=42,slices=['one','two'])
    with pytest.raises(ContractError,match='tail'):evaluate(labels,preds,preds,dict(train=[],dev=[],test=[str(i) for i in range(30)]),policy)
