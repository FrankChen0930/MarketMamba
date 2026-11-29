"""Small CPU fixture, no historical metrics. Check restart and fail-closed gates."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
from tools import p4e
from tools import p4e_train as tr


def data():
    rng=np.random.default_rng(42);t=np.repeat(np.arange(90),8);s=np.tile(np.arange(8),90)
    x=rng.normal(size=(len(t),53)).astype('float32')
    d=p4e.SequenceData(x[:,:48],x[:,48:],t,s,60,scaler=p4e.fit_scaler(x[:600]))
    d.labels=rng.normal(size=len(t));return d


def config():
    return dict(p4e.RECIPE,d_model=8,n_layers=1,epochs=2,steps_per_epoch=2,dates_per_batch=2,stocks_per_date=4,min_names=4)


def test_single_head_and_resume_bitwise(tmp_path):
    torch.set_num_threads(1);d=data();fit=np.arange(60*8,70*8);va=np.arange(80*8,85*8)
    target=np.linspace(-.5,.5,len(fit),dtype='float32');cfg=config()
    full,fs=tr.train(d,fit,va,target,cfg,17,'cpu',tmp_path/'full',{'matrix':'synthetic'},mode='REHEARSAL')
    def kill(state):
        if state['epoch']==1:raise InterruptedError('simulated process death after durable epoch')
    with pytest.raises(InterruptedError):
        tr.train(d,fit,va,target,cfg,17,'cpu',tmp_path/'resume',{'matrix':'synthetic'},mode='REHEARSAL',after_epoch=kill)
    resumed,rs=tr.train(d,fit,va,target,cfg,17,'cpu',tmp_path/'resume',{'matrix':'synthetic'},mode='REHEARSAL')
    assert all(torch.equal(v,resumed.state_dict()[k]) for k,v in full.state_dict().items())
    assert not any('head10' in k for k in full.state_dict())
    assert rs['epoch']==2 and rs['selected_epoch']==1
    assert fs['best']==rs['best']==0. # No real IC computed in REHEARSAL.
    assert tr.predict(full,d,va,'cpu').tobytes()==tr.predict(resumed,d,va,'cpu').tobytes()
    pointer=json.loads((tmp_path/'resume/checkpoint-pointer.json').read_text())
    assert pointer['best']['epoch']==1 and pointer['latest']['epoch']==2 and pointer['previous']['epoch']==1
    base=json.loads((tmp_path/'full/checkpoint-pointer.json').read_text())
    a=torch.load(tmp_path/'full'/base['latest']['file'],weights_only=False)
    b=torch.load(tmp_path/'resume'/pointer['latest']['file'],weights_only=False)
    assert all(torch.equal(v,b['model'][k]) for k,v in a['model'].items())
    assert a['sched']==b['sched'] and a['rng_state']==b['rng_state']
    assert torch.equal(a['torch_rng'],b['torch_rng'])


@pytest.mark.parametrize('mutation',['contract','matrix','seed','missing','corrupt','orphan'])
def test_resume_rejects_drift_corruption_and_orphans(tmp_path,mutation):
    torch.set_num_threads(1);d=data();fit=np.arange(60*8,65*8);va=np.arange(80*8,82*8)
    target=np.zeros(len(fit),'float32');cfg=config();root=tmp_path/'job';binding={'matrix':'a'};seed=17
    tr.train(d,fit,va,target,cfg,seed,'cpu',root,binding,mode='REHEARSAL')
    pointer=root/'checkpoint-pointer.json'
    if mutation=='contract':cfg=dict(cfg,lr=.0005)
    if mutation=='matrix':binding={'matrix':'b'}
    if mutation=='seed':seed=29
    if mutation in ('missing','orphan'):pointer.unlink()
    if mutation=='corrupt':
        p=json.loads(pointer.read_text());(root/p['latest']['file']).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checkpoint|orphan'):
        tr.train(d,fit,va,target,cfg,seed,'cpu',root,binding,mode='REHEARSAL')


def test_formal_recipe_cannot_be_rehearsal_config(tmp_path):
    d=data()
    with pytest.raises(ValueError,match='formal recipe'):
        tr.train(d,np.arange(480,500),np.arange(640,660),np.zeros(20),config(),17,'cpu',tmp_path,{},mode='FORMAL')


def test_actual_process_kill_restart_latest_state_matches(tmp_path):
    script=tmp_path/'child.py'
    script.write_text('''import os, signal, sys, runpy
from pathlib import Path
import numpy as np
import torch
from tools import p4e_train as tr
ns=runpy.run_path(sys.argv[1]);torch.set_num_threads(1)
d=ns['data']();fit=np.arange(480,560);va=np.arange(640,680)
target=np.linspace(-.5,.5,len(fit),dtype='float32')
def after(state):
    if sys.argv[3]=='kill' and state['epoch']==1:os.kill(os.getpid(),signal.SIGKILL)
model,state=tr.train(d,fit,va,target,ns['config'](),17,'cpu',Path(sys.argv[2]),{'matrix':'synthetic'},mode='REHEARSAL',after_epoch=after)
np.save(Path(sys.argv[2])/'scores.npy',tr.predict(model,d,va,'cpu'))
''')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(p4e.ROOT)+os.pathsep+str(p4e.ROOT/'V6'))
    def child(name,kill=False):
        result=subprocess.run([sys.executable,str(script),str(Path(__file__).resolve()),str(tmp_path/name),'kill' if kill else 'run'],env=env,capture_output=True,text=True)
        assert result.returncode==(-9 if kill else 0),result.stderr[-1000:]
    child('full');child('resumed',True);child('resumed')
    assert (tmp_path/'full/scores.npy').read_bytes()==(tmp_path/'resumed/scores.npy').read_bytes()
    def latest(name):
        root=tmp_path/name;p=json.loads((root/'checkpoint-pointer.json').read_text())
        return torch.load(root/p['latest']['file'],weights_only=False)
    a,b=latest('full'),latest('resumed')
    assert a['rng_state']==b['rng_state'] and a['sched']==b['sched']
    assert all(torch.equal(v,b['model'][k]) for k,v in a['model'].items())


def test_thermal_85_stops_without_retry(tmp_path,monkeypatch):
    from tools.p4d_train import Checkpoints,CpuLedger
    from research_lab import p4_colab
    monkeypatch.setattr(p4_colab,'telemetry',lambda:dict(temperature_c=85,clock_mhz=1000))
    observer=Checkpoints(tmp_path,{},CpuLedger(),selection='BEST')
    with pytest.raises(RuntimeError,match='85C'):observer.check()


def test_result_publication_death_before_pointer_recovers_hash_objects(tmp_path,monkeypatch):
    names=['scores.npy','keys.npy','labels.npy','BEST.pt','metrics.json','telemetry.json','environment.json']
    payloads={name:('synthetic '+name).encode() for name in names};original=tr.publish_bytes;calls=[]
    def die_after_copy(path,payload):
        result=original(path,payload);calls.append(path)
        if len(calls)==2:raise InterruptedError('death before commit pointer')
        return result
    monkeypatch.setattr(tr,'publish_bytes',die_after_copy)
    with pytest.raises(InterruptedError):tr.publish_result(tmp_path,{'identity':'fixture'},payloads)
    assert not (tmp_path/'completed.json').exists()
    monkeypatch.setattr(tr,'publish_bytes',original)
    done=tr.publish_result(tmp_path,{'identity':'fixture'},payloads)
    assert len(list((tmp_path/'objects').iterdir()))==len(names)
    assert tr.validate_completed(tmp_path,{'identity':'fixture'})==done
    path=tr.result_path(tmp_path,done,'scores.npy');path.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='hash'):tr.validate_completed(tmp_path,{'identity':'fixture'})


def test_progress_h20_heartbeat_and_seed_reset(tmp_path):
    progress=tr.Progress(tmp_path,interval=.01)
    with progress:
        progress.start_fit(dict(year=2015,seed=17),1,24,p4e.RECIPE)
        assert progress.snapshot()['window']==60 and progress.snapshot()['lr']==.0003
        assert '驗證 IC5' not in progress.render(progress.snapshot())
        progress.update(val_ic20=.2)
        assert progress.snapshot()['val_ic20']==.2
        progress.start_fit(dict(year=2015,seed=29),2,24,p4e.RECIPE)
        assert 'val_ic20' not in progress.snapshot()
        progress.write()
    value=json.loads((tmp_path/'progress.json').read_text())
    assert value['mode']=='FORMAL' and value['horizon']==20
    assert (tmp_path/'PROGRESS.txt').exists()


def test_result_objects_symlink_rejected_before_write(tmp_path):
    target=tmp_path/'outside';target.mkdir();root=tmp_path/'job';root.mkdir()
    (root/'objects').symlink_to(target,target_is_directory=True)
    with pytest.raises(ValueError,match='symlink'):tr.publish_result(root,{},dict(scores=b'synthetic'))
    assert not any(target.iterdir())
