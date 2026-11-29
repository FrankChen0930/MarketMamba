"""Frozen P4e identities and F-53 sequence primitives. Research engineering only.

Reuses Step3 event replay, eligibility, h20 labels, outer splits and rank targets.
No scores, training or artifact writes occur at import.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from tools import step3
from tools.p4d import array_sha, FEATURE_SHA, rankgauss
from research_lab.p4_colab import hashed
from research_lab.p4_bundle import digest
from research_lab.rolling_seq_scores import atomic_json

ROOT=Path(__file__).resolve().parents[1]
MAIN=Path('/home/frank/projects/MarketMamba')
OUTPUT=MAIN/'.artifacts/p4e'
PARENT=MAIN/'.artifacts/step3/bundle-72/bundle.json'
PARENT_SHA='97a9d3e8f43bfde984455f2439b0ba9bb22561beb3a65088dfbde27a7ea14613'
BASELINE_SEAL=MAIN/'.artifacts/step3/evaluation/manifest.json'
BASELINE_SEAL_SHA='1e491c8fdc4fec13ad709efdf97f23e1323c444cda8de8a3f6e6f95dc873860e'
SPEC_SHA='6673e9cd5c6ff145c517f1967f283a8542f545c120f48af9c3093e85207ccf66'
RECIPE=dict(window=60,d_model=256,n_layers=2,lr=3e-4,weight_decay=.01,
    epochs=8,steps_per_epoch=400,patience=3,dates_per_batch=8,stocks_per_date=256,
    min_names=64,warmup_fraction=.15,gradient_clip=1.,loss='single-head-rank-MSE',listnet_w=0.)


def queue():
    return [dict(year=y,seed=s,arm='gru',width=256,layers=2) for y in step3.YEARS for s in (17,29)]


def contract():
    c=dict(version='p4e-h20-f53-v1',spec_sha256=SPEC_SHA,parent_bundle_sha256=PARENT_SHA,
        original_b190_seal_sha256=BASELINE_SEAL_SHA,
        seeds=[17,29],years=list(step3.YEARS),fit_count=24,queue_sha256=hashed(queue()),recipe=RECIPE,
        features=dict(base=48,monthly=step3.FEATURES,width=53,base_feature_order_sha256=FEATURE_SHA,
            clock='strictly after publication date, first session close; first-month values',
            base_transform='exact tools.p4d.rankgauss; daily first36 average rank-gauss; macro36:48 zero',
            missing='monthly5 only: fit-only column median; center mean; population std; no clipping',
            constant='monthly5 only: individual unobservable/constant column forced zero; STOP only if all five',
            coordinator_decision='tasks/decision-p4e-freeze-20261130.md coordinator ruling 2026-11-30',fit_support='union of W60 timesteps of full eligible fit endpoints'),
        split=dict(outer='Step3 t < origin - 21; t+21 < origin; 2013 onward; original warmup',
            validation_sessions=126,inner='last 126 eligible sessions in outer train; fit t+21 < validation first',
            sampling='original Step3 sampled endpoint/target list (at most 500000 per seed), intersect fit and W60; never rerank a batch'),
        selection='highest validation IC20; earliest epoch on ties; BEST never LAST',
        label='close(t+20)/open(t+1)-1; original Step3 maturity mask',
        evaluation=dict(periods=[[2015,2020],[2021,2026]],bootstrap=1000,block=20,seed=17,
            p='two-sided centered; +1 correction; tolerance 1e-15',holm_m=2,min_increment=.005,ci_lower_gt=0.,min_names=20),
        thermal_stop_c=85,progress_seconds=60,no_time_limit=True,
        evidence_class='EXPOSED_DESCRIPTIVE_ONLY / E2 RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED')
    return dict(c,contract_sha256=hashed(c))


def verify_contract(value=None):
    stored=value if value is not None else json.loads((ROOT/'tasks/p4e-contract-20261130.json').read_text())
    if stored!=contract():raise ValueError('STOP P4e contract mismatch')
    step3.verify_file(ROOT/'tasks/spec-p4e-gru-h20-ensemble-20261130.md',SPEC_SHA)
    return stored


def private_dir(path):
    p=Path(path).absolute()
    if not p.is_relative_to(OUTPUT) or p==OUTPUT or p.resolve()!=p:
        raise ValueError('STOP P4e absolute output namespace/symlink')
    p.mkdir(parents=True,exist_ok=True)
    return p


def replay_monthly(events,codes,session):
    """As-of lookup per original row, never broadcast endpoint values backwards."""
    codes=np.asarray(codes).astype(str);session=np.asarray(session)
    if len(codes)!=len(session):raise ValueError('STOP event alignment')
    if events.duplicated(['stock_id','session']).any():raise ValueError('STOP duplicate monthly event')
    out=np.full((len(codes),5),np.nan,np.float32)
    # Single sort avoids one full row scan per stock.
    order=np.argsort(codes,kind='stable');unique,starts=np.unique(codes[order],return_index=True)
    groups={str(k):g.sort_values('session') for k,g in events.groupby('stock_id',sort=False)}
    for code,lo,hi in zip(unique,starts,np.r_[starts[1:],len(order)]):
        g=groups.get(code)
        if g is None:continue
        rows=order[lo:hi];ix=np.searchsorted(g.session.to_numpy(),session[rows],side='right')-1
        ok=ix>=0;out[rows[ok]]=g[step3.FEATURES].to_numpy(np.float32)[ix[ok]]
    return out


class SupportStop(ValueError):
    def __init__(self,columns,details):
        self.columns=[int(c) for c in columns];self.details=details
        super().__init__('STOP F-53 unobservable/constant columns: '+str(self.columns))


def fit_scaler(values):
    """Base48 is already P4d rankgauss. Fit only monthly5 on W60 fit support."""
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=53 or not len(x) or np.isinf(x).any():raise ValueError('STOP scaler shape/infinity')
    count=np.isfinite(x).sum(axis=0)
    median=np.zeros(53);center=np.zeros(53);scale=np.ones(53);bad=[]
    for j in range(48,53):
        col=x[:,j];finite=col[np.isfinite(col)]
        if not len(finite) or finite.min()==finite.max():
            bad.append(j);continue
        median[j]=np.median(finite)
        imputed=np.where(np.isfinite(col),col,median[j]);center[j]=imputed.mean();scale[j]=imputed.std()
        if not np.isfinite(scale[j]) or scale[j]<=0:raise ValueError('STOP invalid monthly scale')
    details=dict(finite=count.tolist(),rows=len(x),constant_columns=bad)
    if len(bad)==5:raise SupportStop(bad,details)
    return dict(median=median.tolist(),center=center.tolist(),scale=scale.tolist(),**details)


def apply_scaler(x,scaler):
    x=np.asarray(x,np.float64)
    if np.isinf(x).any():raise ValueError('STOP infinite feature')
    z=(np.where(np.isfinite(x),x,scaler['median'])-scaler['center'])/scaler['scale']
    z[...,scaler['constant_columns']]=0
    if not np.isfinite(z).all():raise ValueError('STOP transformed feature')
    return z.astype(np.float32)


class SequenceData:
    def __init__(self,x,monthly,t,stock,window=60,scaler=None):
        self.X=x;self.monthly=monthly;self.date_idx=np.asarray(t);self.stock_idx=np.asarray(stock)
        self.window=window;self.scaler=scaler
        if x.shape!=(len(t),48) or monthly.shape!=(len(t),5) or len(stock)!=len(t):raise ValueError('STOP F-53 shape')
        if not len(t) or self.date_idx.dtype.kind not in 'iu' or self.stock_idx.dtype.kind not in 'iu' or (self.date_idx<0).any() or (self.stock_idx<0).any():
            raise ValueError('STOP sequence index')
        if len(np.unique(np.column_stack([t,stock]),axis=0))!=len(t):raise ValueError('STOP duplicate sequence keys')
        self.row_of=np.full((int(max(t))+1,int(max(stock))+1),-1,np.int64)
        self.row_of[t,stock]=np.arange(len(t))
        self.eligible=step3.w60_eligible(self.row_of>=0)[t,stock]

    def window_rows(self,rows):
        rows=np.asarray(rows,dtype=int);t=self.date_idx[rows];s=self.stock_idx[rows]
        if (t<self.window-1).any():raise ValueError('STOP incomplete window')
        ix=self.row_of[t[:,None]+np.arange(1-self.window,1),s[:,None]]
        if (ix<0).any():raise ValueError('STOP incomplete window')
        return ix

    def raw_windows(self,rows):
        ix=self.window_rows(rows)
        return np.concatenate([self.X[ix],self.monthly[ix]],axis=-1).astype(np.float32)

    def windows(self,rows):
        if self.scaler is None:raise ValueError('STOP missing fitted transform')
        return apply_scaler(self.raw_windows(rows),self.scaler)

    def transform_rows(self,endpoints):
        # Same union as gathering all W60 windows, without endpoint*60 RAM.
        chosen=np.zeros(self.row_of.shape,bool)
        for lag in range(self.window):
            chosen[self.date_idx[endpoints]-lag,self.stock_idx[endpoints]]=True
        return np.sort(self.row_of[chosen & (self.row_of>=0)])


def inner_split(outer,t,labels,validation_sessions=126,min_names=64):
    outer=np.asarray(outer,dtype=np.int64);t=np.asarray(t);labels=np.asarray(labels)
    rows=outer[np.isfinite(labels[outer])]
    days,counts=np.unique(t[rows],return_counts=True);eligible=days[counts>=min_names]
    if len(eligible)<=validation_sessions:raise ValueError('STOP insufficient validation sessions')
    va_days=eligible[-validation_sessions:]
    if np.any(np.diff(va_days)!=1):raise ValueError('STOP missing validation session')
    first=int(va_days[0]);fit=rows[t[rows]+21<first];va=rows[np.isin(t[rows],va_days)]
    if not len(fit) or not len(va):raise ValueError('STOP empty inner support')
    fd,fc=np.unique(t[fit],return_counts=True)
    if (fc<min_names).any() or np.any(np.diff(fd)!=1):raise ValueError('STOP missing fit session/support')
    return fit,va


def parent_manifest(path=PARENT,*,verify_all=True):
    step3.verify_file(path,PARENT_SHA)
    parent=json.loads(Path(path).read_text())
    if len(parent['jobs'])!=72:raise ValueError('STOP Step3 jobs')
    step3.validate_bundle_schema(parent)
    if verify_all:
        for info in parent['files'].values():step3.verify_file(info['path'],info['sha256'],info['bytes'])
    return parent


def load_source(parent):
    files=parent['files'];load=lambda k:np.load(files[k]['path'],mmap_mode='r')
    dates=load('matrix_dates');days=load('calendar');t=np.searchsorted(days,dates)
    if (t>=len(days)).any() or not np.array_equal(days[t],dates):raise ValueError('STOP calendar coverage')
    return dict(x=load('matrix'),monthly=load('features'),dates=dates,calendar=days,t=t,
        stock=load('stock_index'),codes=load('membership'),labels=load('labels'),warmup=load('base_warmup'),
        ends=load('matrix_ends'))


def build(output):
    """Build once, validate identities. STOP manifest is never a complete matrix."""
    verify_contract();out=private_dir(output)
    if (out/'manifest.json').exists():return validate_matrix(out)
    if any(out.iterdir()):raise ValueError('STOP partial build preserved; choose explicit fresh namespace')
    parent=parent_manifest();source=load_source(parent)
    names=json.loads(Path(parent['files']['feature_order']['path']).read_text())['feature_order']
    if hashlib.sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest()!=FEATURE_SHA:
        raise ValueError('STOP base feature order')
    events=pd.read_parquet(parent['files']['events']['path']);events.attrs={}
    monthly=replay_monthly(events,source['codes'],source['t'])
    if array_sha(monthly)!=array_sha(source['monthly']):raise ValueError('STOP Step3 revenue replay mismatch')
    base,base_manifest=rankgauss(source['x'],source['ends'],dict(parent_bundle_sha256=PARENT_SHA),feature_names=names)
    data=SequenceData(base,monthly,source['t'],source['stock'])
    jobs={};folds={};support={}
    matrix_day=np.repeat(np.arange(len(source['ends'])),np.diff(source['ends'],prepend=0))
    for year in step3.YEARS:
        _,er=step3.fold_rows(source['dates'],source['warmup'],year,np.isfinite(source['labels']),calendar=source['calendar'])
        er=er[data.eligible[er]];key=np.column_stack([matrix_day[er],source['stock'][er]])
        if not np.array_equal(key,np.load(parent['files'][f'keys_{year}']['path'])):
            raise ValueError('STOP Step3 W60 keys differ')
        if not np.array_equal(source['labels'][er],np.load(parent['files'][f'eval_labels_{year}']['path']),equal_nan=True):
            raise ValueError('STOP Step3 h20 maturity/labels differ')
        support[str(year)]=dict(expected_rows=len(er),keys_sha256=array_sha(key),
            labels_sha256=array_sha(source['labels'][er]),immature_rows=int((~np.isfinite(source['labels'][er])).sum()))
    # Support/constant gate precedes any matrix copy or release artifact.
    for year in step3.YEARS:
        tr,er=step3.fold_rows(source['dates'],source['warmup'],year,np.isfinite(source['labels']),calendar=source['calendar'])
        tr=tr[data.eligible[tr]];er=er[data.eligible[er]]
        fit,va=inner_split(tr,source['t'],source['labels'])
        transform_rows=data.transform_rows(fit)
        try:scaler=fit_scaler(np.column_stack([base[transform_rows],monthly[transform_rows]]))
        except SupportStop as exc:
            atomic_json(out/'STOP.json',dict(status='STOP',year=year,reason=str(exc),
                columns=[dict(index=j,name=(names+step3.FEATURES)[j]) for j in exc.columns],
                support=exc.details,fit_rows=len(fit),validation_rows=len(va),transform_rows=len(transform_rows),
                inference_support=support,implementation=digest(__file__),
                parent_files_verified=len(parent['files']),revenue_replay_bitwise=True,
                environment=dict(numpy=np.__version__,pandas=pd.__version__,python=__import__('platform').python_version()),
                parent_bundle_sha256=PARENT_SHA,contract_sha256=contract()['contract_sha256'],
                source_commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                evidence_class=contract()['evidence_class']))
            raise
        # Seal exact Step3 inference keys, including immature tail rows.
        key=np.column_stack([matrix_day[er],source['stock'][er]])
        original=np.load(parent['files'][f'keys_{year}']['path'])
        if not np.array_equal(key,original):raise ValueError('STOP Step3 W60 keys differ')
        folds[str(year)]=dict(scaler=scaler,transform_rows_sha256=array_sha(transform_rows),fit_rows=len(fit),validation_rows=len(va))
        np.save(out/f'validation_{year}.npy',va);np.save(out/f'eval_{year}.npy',er)
        for seed in (17,29):
            original_rows=np.load(parent['files'][f'sample_{year}_{seed}']['path'])
            original_target=np.load(parent['files'][f'target_{year}_{seed}']['path'])
            mask=np.isin(original_rows,fit);rows=original_rows[mask];target=original_target[mask]
            if not len(rows):raise ValueError('STOP empty original sampled fit endpoints')
            np.save(out/f'fit_{year}_{seed}.npy',rows);np.save(out/f'target_{year}_{seed}.npy',target)
            jobs[f'{year}-{seed}']=dict(year=year,seed=seed,fit_rows_sha256=array_sha(rows),target_sha256=array_sha(target),eval_keys_sha256=array_sha(key))
    # Portable self-contained matrix; source arrays are never modified.
    arrays=dict(X=base,monthly=monthly,date_idx=source['t'],stock_idx=source['stock'],
        labels=source['labels'],calendar=source['calendar'],dates=source['dates'],codes=source['codes'],ends=source['ends'])
    for name,a in arrays.items():np.save(out/(name+'.npy'),a)
    files={p.name:digest(p) for p in sorted(out.glob('*.npy'))}
    binding=dict(contract_sha256=contract()['contract_sha256'],parent_bundle_sha256=PARENT_SHA,
        feature_order=names+step3.FEATURES,files=files,folds=folds,jobs=jobs,
        base_preprocessing=base_manifest,inference_support=support,
        source_identities=parent['source_identities'],implementation=digest(__file__),
        source_commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        environment=dict(numpy=np.__version__,pandas=pd.__version__,python=__import__('platform').python_version()),
        evidence_class=contract()['evidence_class'])
    atomic_json(out/'manifest.json',dict(binding,identity=hashed(binding),status='COMPLETE'))
    return validate_matrix(out)


def validate_matrix(directory):
    root=Path(directory);m=json.loads((root/'manifest.json').read_text())
    binding={k:v for k,v in m.items() if k not in ('identity','status')}
    if m['status']!='COMPLETE' or hashed(binding)!=m['identity'] or m['contract_sha256']!=verify_contract()['contract_sha256']:
        raise ValueError('STOP matrix identity')
    for name,ident in m['files'].items():
        if Path(name).name!=name or (root/name).is_symlink() or digest(root/name)!=ident:raise ValueError('STOP matrix file hash')
    return m


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['contract','build']);p.add_argument('--output',default=str(OUTPUT/'matrix-20261130'))
    a=p.parse_args()
    if a.action=='contract':print(json.dumps(dict(contract_sha256=verify_contract()['contract_sha256'],queue_sha256=hashed(queue()),fits=len(queue()))))
    else:
        m=build(a.output);print(json.dumps(dict(status=m['status'],identity=m['identity'])))


if __name__=='__main__':main()
