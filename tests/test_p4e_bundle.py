import json
from pathlib import Path
import pytest
from tools import p4e_bundle as b


def test_disk_floor_and_stopped_matrix_never_release(tmp_path,monkeypatch):
    with pytest.raises(ValueError,match='60'):b.disk_gate(59*1024**3)
    b.disk_gate(60*1024**3)
    matrix=tmp_path/'matrix';matrix.mkdir();(matrix/'STOP.json').write_text('{}')
    output=tmp_path/'delivery'
    with pytest.raises(ValueError,match='STOP.*matrix'):b.delivery(matrix,output)
    assert not output.exists()


def test_notebook_cpu_dependency_policy_and_automatic_paths():
    n=b.notebook({'bytes':123,'sha256':'a'*64})
    assert n['nbformat']==4
    sources='\n'.join(c['source'] for c in n['cells'] if c['cell_type']=='code')
    for cell in n['cells']:
        if cell['cell_type']=='code':compile(cell['source'],'notebook','exec')
    assert 'p4e-bundle.zip' in sources and 'MarketMamba/p4e' in sources
    assert "'launch'" in sources and 'EXPECTED_ARCHIVE' in sources
    assert 'subprocess.Popen' in sources and 'flush=True' in sources
    assert "cwd=str(root/'source')" in sources
    assert 'pip check' not in sources and 'mamba-ssm' not in sources and 'causal-conv1d' not in sources
    assert 'pip' not in sources or 'requirements.lock.txt' in sources


def test_archive_reuses_guarded_extractor_and_rejects_unknown(tmp_path):
    api=b.archive_api();source=tmp_path/'x';source.write_text('fixture')
    archive=tmp_path/'fixture.zip'
    api.write_archive(archive,{'matrix/manifest.json':source},{'fixture':True})
    out=tmp_path/'unpack';api.extract(archive,out)
    assert (out/'matrix/manifest.json').read_text()=='fixture'
    with pytest.raises(ValueError):api.allowed_path('matrix/../../escape')
    with pytest.raises(ValueError):api.allowed_path('matrix/not_allowed.py')


def test_formal_launch_requires_verified_rehearsal(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(b,'output_dir',lambda _:tmp_path)
    monkeypatch.setattr(b,'rehearse',lambda *a,**k: (_ for _ in ()).throw(ValueError('STOP rehearsal')))
    monkeypatch.setattr(b,'formal',lambda *a,**k:calls.append(1))
    with pytest.raises(ValueError,match='rehearsal'):b.launch('matrix','output')
    assert calls==[]
    progress=json.loads((tmp_path/'progress/progress.json').read_text())
    assert progress['mode']=='REHEARSAL'


def test_rehearsal_rejects_missing_published_artifacts(tmp_path):
    names=('baseline/scores.npy','resumed/scores.npy','timing.json','baseline/evaluation.json','resumed/evaluation.json')
    files={}
    for name in names:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
        files[name]=b.pb.digest(p)
    (tmp_path/'REHEARSAL.json').write_text(json.dumps(dict(binding={},status='PASS',kill_restart_bitwise=True,files=files)))
    with pytest.raises((ValueError,FileNotFoundError),match='.*'):
        b.verify_rehearsal(tmp_path,{})


def test_rehearsal_marker_symlink_rejected(tmp_path,monkeypatch):
    from tools import p4e_train as tr
    monkeypatch.setattr(b,'rehearsal_inventory',lambda _:set())
    monkeypatch.setattr(tr,'validate_completed',lambda *a:None)
    marker=tmp_path/'elsewhere.json'
    marker.write_text(json.dumps(dict(binding={},status='PASS',kill_restart_bitwise=True,files={})))
    (tmp_path/'REHEARSAL.json').symlink_to(marker)
    for attempt in ('baseline','resumed'):
        path=tmp_path/attempt;path.mkdir()
        (path/'evaluation.json').write_text(json.dumps(dict(mode='REHEARSAL',status='PASS',research_metrics_computed=False)))
    with pytest.raises(ValueError,match='symlink'):b.verify_rehearsal(tmp_path,{})


def test_rehearsal_pointer_symlink_rejected(tmp_path):
    for attempt in ('baseline','resumed'):
        cp=tmp_path/attempt/'checkpoints';cp.mkdir(parents=True)
        (cp/'epoch.pt').write_bytes(b'fixture');ident=b.pb.digest(cp/'epoch.pt')
        payload={k:dict(file='epoch.pt',identity=ident,epoch=epoch) for k,epoch in [('latest',2),('previous',1),('best',1)]}
        target=cp/'elsewhere.json';target.write_text(json.dumps(payload))
        (cp/'checkpoint-pointer.json').symlink_to(target)
    with pytest.raises(ValueError,match='symlink'):b.rehearsal_inventory(tmp_path)
