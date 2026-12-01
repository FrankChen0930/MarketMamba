"""P4e delivery and mandatory CPU/Colab rehearsal gates; no implicit execution.

No deploy, scheduler, notification or Colab launch is performed by delivery.
An incomplete/STOP F-53 matrix cannot produce a launchable delivery.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types
import numpy as np
from tools import p4e
from research_lab import p4_bundle as pb
from research_lab.rolling_seq_scores import atomic_json

DELIVERY=p4e.MAIN/'deliveries/P4e-Colab-20261130'
EXTRA_SOURCE={*('source/tools/'+n for n in ('p4e.py','p4e_train.py','p4e_bundle.py','p4e_evaluate.py',
    'p4d.py','p4d_train.py','step3.py','step3_runner.py','step3_evaluation.py')),
    'source/tasks/p4e-contract-20261130.json','source/tasks/spec-p4e-gru-h20-ensemble-20261130.md',
    'source/tasks/decision-p4e-freeze-20261130.md'}
MATRIX_BASE={'X','monthly','date_idx','stock_idx','labels','calendar','dates','codes','ends'}


def archive_api():
    # Same isolated policy mechanism as P4d, retaining its audited extraction.
    api=types.ModuleType('p4e_archive');api.__file__=pb.__file__
    exec(compile(Path(pb.__file__).read_bytes(),pb.__file__,'exec'),api.__dict__)
    legacy=api.allowed_path
    def allowed(name):
        api.safe_name(name)
        if name in EXTRA_SOURCE or name=='matrix/manifest.json':return
        if name.startswith('matrix/'):
            leaf=name.removeprefix('matrix/')
            if leaf in {n+'.npy' for n in MATRIX_BASE}:return
            if re.fullmatch(r'(validation|eval)_(201[5-9]|202[0-6])\.npy',leaf):return
            if re.fullmatch(r'(fit|target)_(201[5-9]|202[0-6])_(17|29)\.npy',leaf):return
            raise ValueError('STOP unallowlisted P4e matrix file')
        return legacy(name)
    api.allowed_path=allowed;return api


def disk_gate(free=None):
    if free is None:
        result=subprocess.run(['df','-h','/mnt/d'],capture_output=True,text=True,check=True)
        print(result.stdout.strip(),flush=True)
        free=shutil.disk_usage('/mnt/d').free
    if free<60*1024**3:raise ValueError('STOP D drive free space <60GB')
    return free


def output_dir(path):
    """Local outputs fixed to main checkout; Colab outputs fixed to Drive P4e."""
    p=Path(path).absolute();colab=Path('/content/drive/MyDrive/MarketMamba/p4e')
    if p.is_relative_to(colab) and p!=colab and p.resolve()==p:
        p.mkdir(parents=True,exist_ok=True);return p
    return p4e.private_dir(p)


def source_identity():
    # Pin all shipped transitive Python sources, contracts and frozen decisions.
    paths=set(pb.source_paths()) | {p4e.ROOT/n.removeprefix('source/') for n in EXTRA_SOURCE}
    return {str(p.relative_to(p4e.ROOT)):pb.digest(p) for p in sorted(paths)}


def rehearsal_binding(matrix,device):
    import torch
    return dict(matrix_identity=p4e.validate_matrix(matrix)['identity'],contract_sha256=p4e.verify_contract()['contract_sha256'],
        source=source_identity(),device=device,torch=torch.__version__,numpy=np.__version__,mode='REHEARSAL')


def rehearsal_inventory(root):
    root=Path(root)
    names={'timing.json'}
    for attempt in ('baseline','resumed'):
        names.update(attempt+'/'+n for n in ('scores.npy','evaluation.json','timing.json','published/completed.json','checkpoints/checkpoint-pointer.json'))
        cp=root/attempt/'checkpoints'
        pointer_path=cp/'checkpoint-pointer.json'
        if pointer_path.resolve()!=pointer_path.absolute():raise ValueError('STOP rehearsal pointer symlink')
        pointer=json.loads(pointer_path.read_text())
        if set(pointer)!={'latest','previous','best'}:raise ValueError('STOP rehearsal pointer schema')
        if [pointer[k]['epoch'] for k in ('latest','previous','best')]!=[2,1,1]:raise ValueError('STOP rehearsal epoch/selection')
        for entry in pointer.values():
            if Path(entry['file']).name!=entry['file']:raise ValueError('STOP rehearsal checkpoint path')
            path=cp/entry['file']
            if path.is_symlink() or pb.digest(path)!=entry['identity']:raise ValueError('STOP rehearsal checkpoint hash')
            names.add(attempt+'/checkpoints/'+entry['file'])
    return names


def verify_rehearsal(root,binding):
    from tools.p4e_train import validate_completed
    root=Path(root);marker=root/'REHEARSAL.json'
    if marker.resolve()!=marker.absolute():raise ValueError('STOP rehearsal marker symlink')
    evidence=json.loads(marker.read_text())
    if set(evidence)!={'binding','status','kill_restart_bitwise','files'} or evidence['binding']!=binding or evidence['status']!='PASS' or evidence['kill_restart_bitwise'] is not True:
        raise ValueError('STOP rehearsal binding/result')
    names=rehearsal_inventory(root)
    if set(evidence['files'])!=names:raise ValueError('STOP rehearsal required outputs')
    for name,ident in evidence['files'].items():
        path=root/name
        if path.resolve()!=path.absolute() or path.is_symlink() or pb.digest(path)!=ident:
            raise ValueError('STOP rehearsal artifact hash')
    for attempt in ('baseline','resumed'):
        validate_completed(root/attempt/'published',binding)
        evaluation=json.loads((root/attempt/'evaluation.json').read_text())
        if evaluation.get('mode')!='REHEARSAL' or evaluation.get('status')!='PASS' or evaluation.get('research_metrics_computed') is not False:
            raise ValueError('STOP rehearsal evaluation')
    return evidence


def rehearsal_child(matrix,output,device,kill):
    """Separate process: deliberately dies after fsynced epoch, without real IC."""
    from tools import p4e_train as train
    import torch
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    mf=p4e.validate_matrix(matrix);d=train.load_data(matrix,mf);year=2015;seed=17;root=Path(matrix)
    d.scaler=mf['folds'][str(year)]['scaler'];all_fit=np.load(root/f'fit_{year}_{seed}.npy');all_target=np.load(root/f'target_{year}_{seed}.npy')
    dates=np.unique(d.date_idx[all_fit])[:8];mask=np.isin(d.date_idx[all_fit],dates);fit=all_fit[mask];target=all_target[mask]
    va=np.load(root/f'validation_{year}.npy');va=va[d.date_idx[va]==d.date_idx[va].min()]
    ev=np.load(root/f'eval_{year}.npy');ev=ev[d.date_idx[ev]==d.date_idx[ev].min()]
    cfg=dict(p4e.RECIPE,epochs=2,steps_per_epoch=1)
    out=output_dir(output)
    def after(state):
        if kill and state['epoch']==1:
            import signal
            os.kill(os.getpid(),signal.SIGKILL)
    model,state=train.train(d,fit,va,target,cfg,seed,device,out/'checkpoints',rehearsal_binding(matrix,device),mode='REHEARSAL',after_epoch=after)
    scores=train.predict(model,d,ev,device)
    if scores.shape!=(len(ev),) or not np.isfinite(scores).all():raise ValueError('STOP rehearsal score shape')
    np.save(out/'scores.npy',scores)
    from tools.p4e_evaluate import rehearsal_support
    keys=np.column_stack([d.date_idx[ev],d.stock_idx[ev]])
    evaluation=rehearsal_support(keys,d.labels[ev],scores,keys,d.labels[ev])
    atomic_json(out/'evaluation.json',evaluation)
    # Exercise the same immutable result publication and completed-fit verifier.
    import io
    payloads={}
    for name,value in dict(scores=scores,keys=keys,labels=d.labels[ev]).items():
        stream=io.BytesIO();np.save(stream,value,allow_pickle=False);payloads[name+'.npy']=stream.getvalue()
    stream=io.BytesIO();torch.save(dict(weights=model.state_dict(),scaler=d.scaler),stream)
    payloads['BEST.pt']=stream.getvalue()
    payloads.update({n+'.json':json.dumps(v).encode() for n,v in dict(metrics=evaluation,telemetry=state['telemetry_this_attempt'],environment={'device':device}).items()})
    train.publish_result(out/'published',rehearsal_binding(matrix,device),payloads)
    atomic_json(out/'timing.json',dict(mode='REHEARSAL',device=device,steps=len(state['step_seconds_this_attempt']),
        step_seconds=state['step_seconds_this_attempt'],score_rows=len(ev),research_metrics_computed=False))


def rehearse(matrix,output,device='cuda'):
    binding=rehearsal_binding(matrix,device);out=output_dir(output)
    if (out/'REHEARSAL.json').exists():return verify_rehearsal(out,binding)
    if (out/'REQUEST.json').exists():
        if json.loads((out/'REQUEST.json').read_text())!=binding:raise ValueError('STOP partial rehearsal identity')
    elif any(out.iterdir()):raise ValueError('STOP orphan rehearsal; preserve and review')
    else:atomic_json(out/'REQUEST.json',binding)
    def child(name,kill=False,expected=0):
        cmd=[sys.executable,'-u','-m','tools.p4e_bundle','rehearsal-child','--matrix',str(matrix),'--output',str(out/name),'--device',device]
        if kill:cmd+=['--kill']
        env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(p4e.ROOT),str(p4e.ROOT/'V6')]),CUBLAS_WORKSPACE_CONFIG=':4096:8')
        # Stream in the notebook, persist logs on Drive; never hide child failure.
        with (out/(name+'.log')).open('ab') as log:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
            for line in iter(proc.stdout.readline,b''):log.write(line);log.flush();print(line.decode(errors='replace'),end='',flush=True)
            code=proc.wait()
        if code!=expected:raise ValueError(f'STOP rehearsal {name}: exit {code}, expected {expected}')
    if not (out/'baseline/scores.npy').exists():child('baseline')
    if not (out/'resumed/checkpoints/checkpoint-pointer.json').exists():child('resumed',kill=True,expected=-9)
    child('resumed')
    if not np.array_equal(np.load(out/'baseline/scores.npy'),np.load(out/'resumed/scores.npy')):
        raise ValueError('STOP rehearsal restart scores differ')
    import torch
    def latest(name):
        path=out/name/'checkpoints';pointer=json.loads((path/'checkpoint-pointer.json').read_text())
        entry=pointer['latest'];p=path/entry['file']
        if pb.digest(p)!=entry['identity']:raise ValueError('STOP rehearsal checkpoint hash')
        return torch.load(p,map_location='cpu',weights_only=False)
    a,b=latest('baseline'),latest('resumed')
    def equal(left,right):
        if isinstance(left,torch.Tensor):return isinstance(right,torch.Tensor) and torch.equal(left,right)
        if isinstance(left,np.ndarray):return isinstance(right,np.ndarray) and np.array_equal(left,right)
        if isinstance(left,dict):return isinstance(right,dict) and left.keys()==right.keys() and all(equal(v,right[k]) for k,v in left.items())
        if isinstance(left,(tuple,list)):return type(left)==type(right) and len(left)==len(right) and all(equal(v,w) for v,w in zip(left,right))
        return left==right
    if not equal(a,b):raise ValueError('STOP rehearsal latest model/optimizer/scheduler/RNG differ')
    baseline=json.loads((out/'baseline/timing.json').read_text());resumed=json.loads((out/'resumed/timing.json').read_text())
    times=baseline['step_seconds']+resumed['step_seconds']
    mean=float(np.mean(times))
    atomic_json(out/'timing.json',dict(mode='REHEARSAL',device=device,measured_steps=len(times),mean_step_seconds=mean,
        full_training_compute_hours_same_device=mean*24*8*400/3600,
        gpu_hours_estimate=mean*24*8*400/3600*1.25 if device=='cuda' else None,
        excludes='setup, validation, full inference, checkpoint/Drive and idle; CPU cannot identify GPU throughput',
        research_metrics_computed=False,score_rows=baseline['score_rows']))
    files={name:pb.digest(out/name) for name in sorted(rehearsal_inventory(out))}
    atomic_json(out/'REHEARSAL.json',dict(binding=binding,status='PASS',kill_restart_bitwise=True,files=files))
    return verify_rehearsal(out,binding)


def formal(matrix,output):
    from tools.p4e_train import run
    return run(matrix,output)


def launch(matrix,output):
    # The live CUDA gate is mandatory on every new source/matrix/environment.
    from tools.p4e_train import Progress
    out=output_dir(output)
    with Progress(out/'progress',mode='REHEARSAL',interval=60.) as progress:
        progress.update(status='REHEARSAL：核對 matrix／來源／環境與 kill/restart；未啟動正式 queue');progress.write()
        evidence=rehearse(matrix,Path(output).parent/'REHEARSAL-cuda',device='cuda')
        if not evidence or evidence['status']!='PASS':raise ValueError('STOP missing rehearsal evidence')
    return formal(matrix,output)


def notebook(expected):
    original=pb.colab_notebook(expected_archive=expected);cells=[]
    def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s+'\n'))
    code("from pathlib import Path\nRUN_DIR='/content/drive/MyDrive/MarketMamba/p4e/P4e-Colab-20261130'\nEXPERIMENT_DIR=str(Path(RUN_DIR).parent)\nBUNDLE_NAME='p4e-bundle.zip'\nLOCAL_ROOT='/content/p4e-"+expected['sha256'][:16]+"'\nEXPECTED_ARCHIVE="+repr(expected))
    cells.append(dict(cell_type='markdown',metadata={},source='P4e F-53／24 GRU fits。將同批 zip 與本 ipynb 放入 MyDrive/MarketMamba/p4e/P4e-Colab-20261130，選 T4，再從上到下執行。矩陣內附，無需貼 hash／改路徑。先排練、再正式；85°C STOP；每60秒進度在 p4e/formal/progress/PROGRESS.txt。Colab 現場 UNVERIFIED；不是 Human acceptance。'))
    bootstrap=original['cells'][2]['source']
    extension="\nlegacy_allowed=p4.allowed_path\nEXTRA_SOURCE="+repr(sorted(EXTRA_SOURCE))+"\nimport re\ndef p4e_allowed(name):\n    p4.safe_name(name)\n    if name in EXTRA_SOURCE or name=='matrix/manifest.json':return\n    if name.startswith('matrix/'):\n        leaf=name.removeprefix('matrix/')\n        if leaf in "+repr(sorted(n+'.npy' for n in MATRIX_BASE))+":return\n        if re.fullmatch(r'(validation|eval)_(201[5-9]|202[0-6])\\.npy',leaf):return\n        if re.fullmatch(r'(fit|target)_(201[5-9]|202[0-6])_(17|29)\\.npy',leaf):return\n        raise ValueError('STOP matrix inventory')\n    return legacy_allowed(name)\np4.allowed_path=p4e_allowed\n"
    bootstrap=bootstrap.replace('spec.loader.exec_module(p4)','spec.loader.exec_module(p4)'+extension)
    code(bootstrap)
    code("""import os, sys, subprocess, importlib.metadata
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONPATH']=str(root/'source')+os.pathsep+str(root/'source/V6')
lock=root/'requirements.lock.txt'
missing=[]
for line in lock.read_text().splitlines():
    if not line.strip() or line.startswith('#'):continue
    name,version=line.split('==')
    try: installed=importlib.metadata.version(name).split('+')[0]
    except importlib.metadata.PackageNotFoundError: installed=None
    if installed!=version:missing.append(line)
if missing:subprocess.run([sys.executable,'-m','pip','install','--only-binary=:all:',*missing],check=True)
# Extracted matrix is already local SSD; formal checkpoints/progress are on Drive.
# A fresh process uses the exact installed lock even if Colab pre-imported numpy.
cmd=[sys.executable,'-u','-m','tools.p4e_bundle','launch','--matrix',str(root/'matrix'),'--output',str(Path(EXPERIMENT_DIR)/'formal')]
proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=os.environ.copy(),cwd=str(root/'source'))
for line in proc.stdout:print(line,end='',flush=True)
returncode=proc.wait()
if returncode:raise RuntimeError(f'STOP P4e runner exit {returncode}; check progress and preserve Drive artifacts')
""")
    code("""import json
status=Path(EXPERIMENT_DIR)/'formal/progress/PROGRESS.txt'
print(status.read_text() if status.exists() else 'UNKNOWN：尚無進度；請查前一格 STOP')
done=Path(EXPERIMENT_DIR)/'formal/completed.json'
if done.exists():
    print('24 fits 完成；研究評估需另行核准，未自動計算 IC 或報酬。')
else:print('尚未完整；保留 Drive 目錄，重新從上到下執行即可重驗並接續。')
""")
    for i,c in enumerate(cells):c['id']=f'p4e-{i:02d}'
    return dict(nbformat=4,nbformat_minor=5,metadata=original['metadata'],cells=cells)


def delivery(matrix,output=DELIVERY):
    root=Path(matrix)
    if (root/'STOP.json').exists() or not (root/'manifest.json').exists():raise ValueError('STOP incomplete F-53 matrix; no delivery')
    mf=p4e.validate_matrix(root);p4e.verify_contract()
    verify_rehearsal(p4e.OUTPUT/'REHEARSAL-cpu-delivery-20261130',rehearsal_binding(root,'cpu'))
    disk_gate()
    output=Path(output)
    if output!=DELIVERY or output.resolve()!=output:raise ValueError('STOP exact P4e delivery destination required')
    if output.exists() and any(output.iterdir()):raise ValueError('STOP delivery exists; never overwrite')
    api=archive_api();files={'source/'+p.relative_to(pb.ROOT).as_posix():p for p in pb.source_paths()}
    for name in EXTRA_SOURCE:files[name]=p4e.ROOT/name.removeprefix('source/')
    files.update({'matrix/'+p.name:p for p in root.iterdir() if p.is_file()})
    # Only GRU/runtime analysis dependencies; binary wheels, no mixer compilation.
    versions={n:importlib.metadata.version(n).split('+')[0] for n in ('torch','numpy','pandas','scipy')}
    import tempfile
    with tempfile.TemporaryDirectory(prefix='p4e-lock-') as tmp:
        lock=Path(tmp)/'requirements.lock.txt';lock.write_text(''.join(f'{n}=={v}\n' for n,v in versions.items()))
        files['requirements.lock.txt']=lock
        output.mkdir(parents=True,exist_ok=True);archive=output/'p4e-bundle.zip'
        api.write_archive(archive,files,dict(experiment='p4e',matrix_identity=mf['identity'],contract=p4e.contract(),
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=p4e.ROOT,text=True).strip(),
            source_status='UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED; exact working bytes pinned',
            environment=versions,source_compatibility='first source baseline; same bytes resume; changed numeric/source/environment STOP; no migration declaration yet'))
    (output/'p4e-colab.ipynb').write_text(json.dumps(notebook(api.digest(archive)),indent=2,ensure_ascii=False)+'\n')
    (output/'README.txt').write_text('將 p4e-bundle.zip 與 p4e-colab.ipynb 上傳 MyDrive/MarketMamba/p4e/P4e-Colab-20261130。\n用 Colab 開啟 notebook，選 T4，從上到下執行；斷線後同樣重跑，不需貼 hash 或修改路徑。\n')
    disk_gate()
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['delivery','rehearse','rehearsal-child','launch']);p.add_argument('--matrix',required=True)
    p.add_argument('--output',default=str(DELIVERY));p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--kill',action='store_true')
    a=p.parse_args()
    if a.action=='delivery':delivery(a.matrix,a.output)
    elif a.action=='launch':launch(a.matrix,a.output)
    elif a.action=='rehearse':rehearse(a.matrix,a.output,a.device)
    else:rehearsal_child(a.matrix,a.output,a.device,a.kill)


if __name__=='__main__':main()
