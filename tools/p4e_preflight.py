"""Local CPU-only P4e engineering audits. Never reads research predictions/IC."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import numpy as np
import pandas as pd
from tools import p4e
from research_lab.p4_bundle import digest
from research_lab.rolling_seq_scores import atomic_json


def future_audit(matrix,output):
    mf=p4e.validate_matrix(matrix);out=p4e.private_dir(output)
    parent=p4e.parent_manifest(verify_all=False);source=p4e.load_source(parent)
    cut=int(np.searchsorted(source['calendar'],np.datetime64('2015-07-01')))
    last=cut+60;n=int(np.count_nonzero(source['t']<=last));ends=source['ends'][source['ends']<=n]
    raw=np.array(source['x'][:n]);changed=raw.copy();future=source['t'][:n]>cut
    # Perturb the actual frozen price-derived inputs on strictly later sessions.
    changed[future]=changed[future]*np.float32(-17)+np.float32(131)
    names=mf['feature_order'][:48]
    a,_=p4e.rankgauss(raw,ends,{'audit':True},feature_names=names)
    b,_=p4e.rankgauss(changed,ends,{'audit':True},feature_names=names)
    prefix=source['t'][:n]<=cut
    if a[prefix].tobytes()!=b[prefix].tobytes():raise ValueError('STOP future base perturbation')
    if not np.array_equal(a,np.load(Path(matrix)/'X.npy',mmap_mode='r')[:n]):raise ValueError('STOP stored P4d preprocessing differs')
    events=pd.read_parquet(parent['files']['events']['path']);events.attrs={};changed_events=events.copy()
    later=changed_events.session>cut
    changed_events.loc[later,p4e.step3.FEATURES]=changed_events.loc[later,p4e.step3.FEATURES]*-23+151
    am=p4e.replay_monthly(events,source['codes'][:n],source['t'][:n])
    bm=p4e.replay_monthly(changed_events,source['codes'][:n],source['t'][:n])
    if am[prefix].tobytes()!=bm[prefix].tobytes():raise ValueError('STOP future revenue perturbation')
    d=p4e.SequenceData(a,am,source['t'][:n],source['stock'][:n],scaler=mf['folds']['2015']['scaler'])
    z=p4e.SequenceData(b,bm,source['t'][:n],source['stock'][:n],scaler=d.scaler)
    rows=np.flatnonzero(prefix & d.eligible);h=hashlib.sha256();compared=0
    for start in range(0,len(rows),256):
        left=d.windows(rows[start:start+256]).tobytes();right=z.windows(rows[start:start+256]).tobytes()
        if left!=right:raise ValueError('STOP future transformed sequence differs')
        h.update(left);compared+=len(left)
    result=dict(status='PASS',mode='ENGINEERING_ONLY',matrix_identity=mf['identity'],
        contract_sha256=p4e.contract()['contract_sha256'],cut_session=cut,cut_date=str(source['calendar'][cut]),
        perturbed_price_derived_rows=int(future.sum()),perturbed_revenue_events=int(later.sum()),
        compared_endpoints=len(rows),compared_sequence_bytes=compared,sequence_sha256=h.hexdigest(),
        bitwise_equal=True,implementation=digest(__file__),research_metrics_computed=False,
        limitation='Frozen price-derived X perturbation plus real revenue replay; full raw-price source reconstruction not certified. Synthetic raw-price chain covered separately. Does not certify source PIT/universe/corporate actions.')
    atomic_json(out/'future-perturbation.json',result)
    return result


def raw_price_audit(matrix,output):
    """Small actual frozen-price replay, separate from the full frozen-X audit."""
    from V6.experimental.v7_integrated_train import RAW_SOURCES
    from tools.live_reference_features import replay_base
    from tools.leak_audit import perturb_future
    mf=p4e.validate_matrix(matrix);parent=p4e.parent_manifest(verify_all=False)
    info=parent['files']['prices'];p4e.step3.verify_file(info['path'],info['sha256'],info['bytes'])
    prices=pd.read_parquet(info['path'],columns=['Date','stock_id','Open','High','Low','Close','Volume'],
        filters=[('stock_id','in',['1101','2330','2412']),('Date','>=','2013-01-01'),('Date','<=','2015-09-30')])
    prices.Date=pd.to_datetime(prices.Date);cut=pd.Timestamp('2015-07-01')
    calendar=pd.DatetimeIndex(np.load(Path(matrix)/'calendar.npy'))
    calendar=calendar[(calendar>='2013-01-01')&(calendar<='2015-09-30')]
    frames={n:None for n in RAW_SOURCES};frames['prices']=prices
    left=replay_base(frames,calendar,cut)
    frames['prices']=perturb_future(prices,cut,17)
    right=replay_base(frames,calendar,cut)
    if not left[['Date','stock_id']].equals(right[['Date','stock_id']]):raise ValueError('STOP raw price replay keys')
    t=calendar.get_indexer(left.Date);codes=left.stock_id.to_numpy();_,stock=np.unique(codes,return_inverse=True)
    # rankgauss operates on the same small snapshot universe in both replays.
    ends=np.cumsum(np.unique(t,return_counts=True)[1]);names=mf['feature_order'][:48]
    a,_=p4e.rankgauss(left[names].to_numpy('float32'),ends,{'audit':'raw-price-three-stocks'},feature_names=names)
    b,_=p4e.rankgauss(right[names].to_numpy('float32'),ends,{'audit':'raw-price-three-stocks'},feature_names=names)
    full_calendar=np.load(Path(matrix)/'calendar.npy');full_t=np.searchsorted(full_calendar,left.Date.to_numpy())
    events=pd.read_parquet(parent['files']['events']['path']);events.attrs={};changed=events.copy()
    later=changed.session>np.searchsorted(full_calendar,cut.to_datetime64())
    changed.loc[later,p4e.step3.FEATURES]=changed.loc[later,p4e.step3.FEATURES]*37+191
    am=p4e.replay_monthly(events,codes,full_t);bm=p4e.replay_monthly(changed,codes,full_t)
    scaler=mf['folds']['2015']['scaler']
    d=p4e.SequenceData(a,am,t,stock,scaler=scaler);z=p4e.SequenceData(b,bm,t,stock,scaler=scaler)
    rows=np.flatnonzero(d.eligible);h=hashlib.sha256();size=0
    for start in range(0,len(rows),256):
        x=d.windows(rows[start:start+256]).tobytes();y=z.windows(rows[start:start+256]).tobytes()
        if x!=y:raise ValueError('STOP raw future price/revenue sequence differs')
        h.update(x);size+=len(x)
    if not len(rows) or not int((prices.Date>cut).sum()):raise ValueError('STOP raw audit support')
    result=dict(status='PASS',mode='ENGINEERING_ONLY',matrix_identity=mf['identity'],price_input=info,
        stocks=['1101','2330','2412'],cut_date=str(cut.date()),price_rows=len(prices),
        perturbed_future_price_rows=int((prices.Date>cut).sum()),perturbed_future_revenue_events=int(later.sum()),
        compared_endpoints=len(rows),sequence_bytes=size,sequence_sha256=h.hexdigest(),bitwise_equal=True,
        other_sources='None, explicit price-only replay; not full frozen48 reconstruction or cross-section equivalence',
        research_metrics_computed=False,implementation=digest(__file__))
    out=p4e.private_dir(output);atomic_json(out/'raw-price-perturbation.json',result);return result


def gpu_estimate(cpu_rehearsal,p4d_timing,output):
    cpu=json.loads((Path(cpu_rehearsal)/'timing.json').read_text());prior=json.loads(Path(p4d_timing).read_text())
    fits=prior['fits'];rates=[r['mean_step_seconds'] for r in fits]
    if len(fits)!=14 or any(r['gpu']!='Tesla T4' or r['steps']<=0 for r in fits):raise ValueError('STOP P4d timing support')
    # Full 8-epoch budget, independent of historical early-stopping selections.
    steps=24*8*400;compute=[steps*min(rates)/3600,steps*max(rates)/3600]
    # P4e removes P4d full-training-set IC every epoch, retains validation/inference.
    # Keep a broad planning interval for environment, Drive, deterministic kernels.
    result=dict(mode='ENGINEERING_ESTIMATE',cpu=cpu,p4d_timing=prior,
        same_shape='W60, d256x2, batch 8 dates x256 stocks; P4e F53/single head vs P4d F48/two heads',
        max_training_steps=steps,p4d_T4_seconds_per_step=dict(min=min(rates),median=statistics.median(rates),max=max(rates)),
        training_compute_hours=compute,planning_GPU_hours=[compute[0]*1.25,compute[1]*2.0],
        method='P4d observed T4 step times x 76800; planning multipliers 1.25..2 for validation/inference/checkpoint/Drive/setup. No CPU-to-GPU speed ratio assumed.',
        limitations='Planning estimate, not an upper bound. P4e exact Colab runtime, determinism and IO UNVERIFIED. Prior fit wall time includes full train IC absent in P4e; no IC values read.',
        research_metrics_computed=False)
    out=p4e.private_dir(output);atomic_json(out/'gpu-estimate.json',result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['future','raw-price','estimate'])
    parser.add_argument('--matrix');parser.add_argument('--output',required=True)
    parser.add_argument('--cpu-rehearsal');parser.add_argument('--p4d-timing');a=parser.parse_args()
    if a.action=='future':r=future_audit(a.matrix,a.output)
    elif a.action=='raw-price':r=raw_price_audit(a.matrix,a.output)
    else:r=gpu_estimate(a.cpu_rehearsal,a.p4d_timing,a.output)
    print(json.dumps({k:v for k,v in r.items() if k in ('status','compared_endpoints','compared_sequence_bytes','training_compute_hours','planning_GPU_hours')}))


if __name__=='__main__':main()
