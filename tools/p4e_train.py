"""P4e single-head GRU, reusing P4d durable checkpoint and P4 sampling recipe.

FORMAL is gated on a complete F-53 matrix; REHEARSAL never computes an IC or
publishes a formal completed fit. Nothing launches at import.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from tools import p4e
from tools.p4d_train import Checkpoints, CpuLedger
from research_lab.seq_models import GRUSequence, RMSNorm
from research_lab.seq_runner import sample_batch, warmup_cosine
from research_lab.p4_colab import Progress as BaseProgress, publish_bytes, require_cuda, hashed
from research_lab.p4_bundle import digest
from research_lab.rolling_seq_scores import atomic_json


class Ranker(nn.Module):
    def __init__(self,width=256,layers=2):
        super().__init__();self.embed=nn.Linear(53,width);self.layers=GRUSequence(width,layers)
        self.norm=RMSNorm(width);self.head=nn.Linear(width,1)

    def forward(self,x):return self.head(self.norm(self.layers(self.embed(x)))[:,-1]).squeeze(-1)


class Progress(BaseProgress):
    """P4 heartbeat machinery, with explicit h20 metric name in private progress."""
    def __init__(self,*args,mode='FORMAL',**kwargs):
        self.mode=mode;super().__init__(*args,speed=(mode=='REHEARSAL'),**kwargs)

    def snapshot(self):return dict(super().snapshot(),mode=self.mode,horizon=20)

    def start_fit(self,*args,**kwargs):
        with self.lock:self.data.pop('val_ic20',None)
        cfg=args[3] if len(args)>3 else kwargs['cfg']
        self.update(window=cfg['window'],lr=cfg['lr'],queue='P4e')
        return super().start_fit(*args,**kwargs)

    def update(self,**values):
        metric=values.pop('val_ic20',None);super().update(**values)
        if metric is not None and not self.speed:
            with self.lock:self.data['val_ic20']=metric

    @staticmethod
    def render(data):
        parts=[p for p in BaseProgress.render(data).split(' | ') if not p.startswith('驗證 IC5:')]
        return ' | '.join(parts)+' | val_IC20='+str(data.get('val_ic20','UNKNOWN'))


def predict(model,data,rows,device,chunk=256):
    rows=np.asarray(rows);out=np.empty(len(rows),np.float32);model.eval()
    with torch.no_grad():
        for start in range(0,len(rows),chunk):
            x=torch.from_numpy(data.windows(rows[start:start+chunk])).to(device)
            out[start:start+chunk]=model(x).detach().cpu().numpy()
    if not np.isfinite(out).all():raise ValueError('STOP nonfinite score')
    return out


def validation_ic(data,rows,scores,min_names):
    from tools.step3_evaluation import _spearman
    values=[]
    for day in np.unique(data.date_idx[rows]):
        ix=np.flatnonzero(data.date_idx[rows]==day);y=data.labels[rows[ix]]
        if len(ix)<min_names or not np.isfinite(y).all():raise ValueError('STOP validation support')
        val=_spearman(scores[ix],y)
        if not np.isfinite(val):raise ValueError('STOP unknown validation IC20')
        values.append(val)
    if not values:raise ValueError('STOP no validation days')
    return float(np.mean(values))


def train(data,fit,validation,target,cfg,seed,device,root,binding,*,mode='FORMAL',progress=None,after_epoch=None):
    if mode not in ('FORMAL','REHEARSAL'):raise ValueError('STOP mode')
    if mode=='FORMAL' and cfg!=p4e.RECIPE:raise ValueError('STOP formal recipe drift')
    if mode=='FORMAL':
        p4e.verify_contract();require_cuda()
        if not str(device).startswith('cuda'):raise ValueError('STOP formal device')
    if seed not in (17,29):raise ValueError('STOP seed')
    fit=np.asarray(fit);validation=np.asarray(validation);target=np.asarray(target,np.float32)
    if not len(fit) or not len(validation) or target.shape!=fit.shape or not np.isfinite(target).all() or (np.diff(fit)<=0).any():raise ValueError('STOP train/target support')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if str(device).startswith('cuda'):
        if __import__('os').environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise ValueError('STOP deterministic CUDA environment')
        torch.cuda.manual_seed_all(seed);torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(seed);model=Ranker(cfg['d_model'],cfg['n_layers']).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:warmup_cosine(i,cfg['epochs']*cfg['steps_per_epoch']))
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    identity=dict(binding=binding,cfg=cfg,seed=seed,mode=mode,fit_sha=p4e.array_sha(fit),
        validation_sha=p4e.array_sha(validation),target_sha=p4e.array_sha(target),scaler=data.scaler)
    observer=Checkpoints(root,identity,CpuLedger(),device=device,progress=progress,selection='BEST')
    if device=='cpu':observer.check=lambda:None
    state=dict(epoch=0,best=-9.,bad=0,selected_epoch=None,mode=mode,history=[])
    best_sd=None;restored=observer.load_resume()
    if restored:
        model.load_state_dict(restored['model']);opt.load_state_dict(restored['opt']);sched.load_state_dict(restored['sched'])
        state=restored['state'];best_sd=restored['best_sd'];rng.bit_generator.state=restored['rng_state']
        np.random.set_state(restored['numpy_rng']);random.setstate(restored['python_rng']);torch.set_rng_state(restored['torch_rng'])
        if str(device).startswith('cuda'):torch.cuda.set_rng_state_all(restored['cuda_rng'])
    by_date={int(t):fit[data.date_idx[fit]==t] for t in np.unique(data.date_idx[fit])}
    by_date={t:r for t,r in by_date.items() if len(r)>=cfg['min_names']}
    if not by_date:raise ValueError('STOP no sampled training sessions')
    targets=torch.from_numpy(target).to(device)
    timings=[]
    while state['epoch']<cfg['epochs'] and state['bad']<cfg['patience']:
        model.train();losses=[]
        for step in range(cfg['steps_per_epoch']):
            started=time.monotonic();observer('step_start',None)
            flat=sample_batch(rng,by_date,sorted(by_date),cfg['dates_per_batch'],cfg['stocks_per_date']).ravel()
            x=torch.from_numpy(data.windows(flat)).to(device);ix=torch.from_numpy(np.searchsorted(fit,flat)).to(device)
            scores=model(x);loss=torch.mean((scores-targets[ix])**2)
            if not torch.isfinite(loss):raise ValueError('STOP nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('STOP nonfinite gradient')
            opt.step();sched.step();losses.append(float(loss.detach()));observer('step_end',None);timings.append(time.monotonic()-started)
            if progress and (step+1)%50==0:
                progress.update(epoch=state['epoch']+1,step=state['epoch']*cfg['steps_per_epoch']+step+1,loss=float(np.mean(losses)),lr=sched.get_last_lr()[0]);progress.emit()
        state['epoch']+=1
        # Shape-only rehearsal cannot be selected as a research result.
        val=validation_ic(data,validation,predict(model,data,validation,device),cfg['min_names']) if mode=='FORMAL' else 0.
        if val>state['best']:
            state['best']=val;state['bad']=0;state['selected_epoch']=state['epoch'];best_sd=deepcopy(model.state_dict())
        else:state['bad']+=1
        state['history'].append(dict(epoch=state['epoch'],loss=float(np.mean(losses)),lr=sched.get_last_lr()[0],val_ic20=val if mode=='FORMAL' else None))
        observer('epoch',dict(model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),state=state,
            best_sd=best_sd,rng_state=rng.bit_generator.state,numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else None))
        if progress:
            progress.update(epoch=state['epoch'],step=state['epoch']*cfg['steps_per_epoch'],loss=float(np.mean(losses)),lr=sched.get_last_lr()[0],val_ic20=val if mode=='FORMAL' else None)
            progress.emit();progress.write()
        if after_epoch:after_epoch(deepcopy(state))
    if best_sd is None:raise ValueError('STOP BEST absent')
    model.load_state_dict(best_sd);state=deepcopy(state)
    state['step_seconds_this_attempt']=timings;state['telemetry_this_attempt']=observer.records
    return model,state


def load_data(matrix,mf):
    root=Path(matrix);load=lambda n:np.load(root/(n+'.npy'),mmap_mode='r')
    d=p4e.SequenceData(load('X'),load('monthly'),load('date_idx'),load('stock_idx'))
    d.labels=load('labels');return d


def validate_completed(root,binding):
    root=Path(root);marker=root/'completed.json'
    if marker.resolve()!=marker.absolute():raise ValueError('STOP completed fit symlink')
    done=json.loads(marker.read_text())
    if done['binding']!=binding:raise ValueError('STOP completed fit binding')
    if not {'scores.npy','keys.npy','labels.npy','BEST.pt','metrics.json','telemetry.json','environment.json'}<=set(done['files']):raise ValueError('STOP completed fit schema')
    for name,info in done['files'].items():
        path=result_path(root,done,name)
        if digest(path)!=info['identity']:raise ValueError('STOP completed fit hash')
    return done


def result_path(root,done,name):
    root=Path(root);info=done['files'][name];rel=Path(info['file'])
    if Path(name).name!=name or len(rel.parts)!=2 or rel.parts[0]!='objects' or rel.name!=info['identity']['sha256']+'-'+name:
        raise ValueError('STOP result artifact path')
    path=root/rel
    if path.resolve()!=path.absolute() or not path.is_file():raise ValueError('STOP result artifact symlink/missing')
    return path


def publish_result(root,binding,payloads):
    """Content-addressed objects first; atomic completed pointer commits the fit.

    A death before the pointer leaves no completed fit. Re-execution re-verifies
    matching immutable objects, preserving conflicting/corrupt orphans as STOP.
    """
    root=Path(root);(root/'objects').mkdir(parents=True,exist_ok=True)
    if (root/'objects').resolve()!=(root/'objects').absolute():raise ValueError('STOP result object symlink')
    if (root/'completed.json').exists():return validate_completed(root,binding)
    files={}
    for name,payload in payloads.items():
        if Path(name).name!=name:raise ValueError('STOP result name')
        ident=dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
        rel=Path('objects')/(ident['sha256']+'-'+name);path=root/rel
        if path.exists():
            if path.is_symlink() or digest(path)!=ident:raise ValueError('STOP corrupt orphan result')
        elif publish_bytes(path,payload)!=ident:raise ValueError('STOP result copy hash')
        files[name]=dict(file=str(rel),identity=ident)
    atomic_json(root/'completed.json',dict(binding=binding,files=files))
    return validate_completed(root,binding)


def run(matrix,output):
    from tools.p4e_bundle import output_dir
    mf=p4e.validate_matrix(matrix);root=Path(matrix);out=output_dir(output);d=load_data(root,mf)
    require_cuda()
    import platform
    environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
        cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),
        packages={n:__import__('importlib.metadata',fromlist=['version']).version(n) for n in ('torch','numpy','pandas','scipy')})
    from tools.p4e_bundle import source_identity
    source=source_identity()
    run_binding=dict(matrix_identity=mf['identity'],contract_sha256=p4e.verify_contract()['contract_sha256'],environment=environment,source=source)
    if (out/'run.json').exists():
        if json.loads((out/'run.json').read_text())!=run_binding:raise ValueError('STOP run environment/source/contract changed')
    elif any(p.name!='progress' for p in out.iterdir()):raise ValueError('STOP orphan run directory')
    else:atomic_json(out/'run.json',run_binding)
    di=np.repeat(np.arange(len(np.load(root/'ends.npy'))),np.diff(np.load(root/'ends.npy'),prepend=0))
    with Progress(out/'progress',interval=60.) as progress:
        for index,job in enumerate(p4e.queue(),1):
            year,seed=job['year'],job['seed'];target=out/f'{year}-{seed}'
            binding=dict(matrix_identity=mf['identity'],contract_sha256=p4e.verify_contract()['contract_sha256'],year=year,seed=seed,mode='FORMAL')
            if (target/'completed.json').exists():
                validate_completed(target,binding);progress.start_fit(job,index,24,p4e.RECIPE,skipped=True);continue
            progress.start_fit(job,index,24,p4e.RECIPE)
            fit=np.load(root/f'fit_{year}_{seed}.npy');va=np.load(root/f'validation_{year}.npy');ev=np.load(root/f'eval_{year}.npy')
            targets=np.load(root/f'target_{year}_{seed}.npy');d.scaler=mf['folds'][str(year)]['scaler']
            model,state=train(d,fit,va,targets,p4e.RECIPE,seed,'cuda',target/'checkpoints',dict(binding,run_hash=hashed(run_binding)),progress=progress)
            scores=predict(model,d,ev,'cuda')
            payloads={}
            for name,value in dict(scores=scores,keys=np.column_stack([di[ev],d.stock_idx[ev]]),labels=d.labels[ev]).items():
                stream=io.BytesIO();np.save(stream,value,allow_pickle=False);payloads[name+'.npy']=stream.getvalue()
            stream=io.BytesIO();torch.save(dict(weights=model.state_dict(),scaler=d.scaler,binding=binding,selected_epoch=state['selected_epoch']),stream)
            payloads['BEST.pt']=stream.getvalue()
            for name,value in dict(metrics=state,telemetry=state['telemetry_this_attempt'],environment=environment).items():
                payloads[name+'.json']=json.dumps(value,sort_keys=True,allow_nan=False).encode()
            publish_result(target,binding,payloads)
            progress.finish_fit()
    atomic_json(out/'completed.json',dict(run_binding,fit_count=24,
        fits={f"{j['year']}-{j['seed']}":digest(out/f"{j['year']}-{j['seed']}"/'completed.json') for j in p4e.queue()}))


def main():
    p=argparse.ArgumentParser();p.add_argument('--matrix',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();run(a.matrix,a.output)


if __name__=='__main__':main()
