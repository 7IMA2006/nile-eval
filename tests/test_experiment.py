import hashlib
import io
import json
import pytest
from nile_eval.banknote import run
from nile_eval.artifact import verify_study
from nile_eval.evaluate import ContractError
from nile_eval import download


def test_real_training_smoke_and_recompute(tmp_path):
    pytest.importorskip('sklearn')
    # Authored deterministic numeric fixture, NOT the public benchmark.
    data=tmp_path/'data.txt'
    data.write_text(''.join(f'{i/100},{i%17},{i%23},{i%31},{int(i%17>8)}\n' for i in range(500)))
    out=tmp_path/'study';report=run(data,out,expected_sha=None)
    result=verify_study(out)
    assert result['decision']==report['release']['decision']
    assert sum(x['rows'] for x in report['splits'].values())==500
    assert set(report['models'])=={'baseline','candidate'}
    rows=json.loads((out/'candidate.json').read_text());rows[0]['prediction']=1-rows[0]['prediction']
    (out/'candidate.json').write_text(json.dumps(rows))
    with pytest.raises(ContractError):verify_study(out)
    with pytest.raises(FileExistsError):run(data,out,expected_sha=None)


def test_pinned_download_and_bad_bytes(tmp_path,monkeypatch):
    raw=b'authored fixture';monkeypatch.setattr(download,'SOURCE_SHA256',hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(download.urllib.request,'urlopen',lambda *a,**kw:io.BytesIO(raw))
    path=download.download(tmp_path/'data.txt');assert path.read_bytes()==raw
    assert download.download(path)==path
    path.unlink();monkeypatch.setattr(download.urllib.request,'urlopen',lambda *a,**kw:io.BytesIO(b'bad'))
    with pytest.raises(ContractError):download.download(path)
    assert not path.exists() and not list(tmp_path.glob('.banknote-*'))
