"""P4e predeclared historical evaluator. Import and tests never read real scores.

Formal scores are only opened by explicit CLI invocation after complete 24-fit
admission. Synthetic REHEARSAL checks cannot produce selectable research results.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from tools import p4e
from tools.step3_evaluation import _spearman
from research_lab.p4_bundle import digest
from research_lab.rolling_seq_scores import atomic_json


def rehearsal_support(keys,labels,scores,expected_keys,expected_labels):
    """Exercise evaluator admission without computing historical IC or returns."""
    keys=np.asarray(keys);labels=np.asarray(labels);scores=np.asarray(scores)
    if keys.ndim!=2 or keys.shape[1]!=2 or len(np.unique(keys,axis=0))!=len(keys):
        raise ValueError('STOP rehearsal keys')
    if labels.shape!=(len(keys),) or scores.shape!=labels.shape or not np.isfinite(scores).all():
        raise ValueError('STOP rehearsal scores/labels')
    if not np.array_equal(keys,expected_keys) or not np.array_equal(labels,expected_labels,equal_nan=True):
        raise ValueError('STOP rehearsal expected support')
    return dict(mode='REHEARSAL',status='PASS',rows=len(keys),mature_rows=int(np.isfinite(labels).sum()),
        keys_sha256=p4e.array_sha(keys),labels_sha256=p4e.array_sha(labels),scores_sha256=p4e.array_sha(scores),
        research_metrics_computed=False)


def holm(p):
    p=np.asarray(p,float)
    if p.shape!=(2,) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('STOP Holm family m=2')
    order=np.argsort(p,kind='stable');adjusted=np.minimum(1,np.maximum.accumulate(p[order]*[2,1]))
    result=np.empty(2);result[order]=adjusted
    return result.tolist()


def bootstrap(difference):
    x=np.asarray(difference,float)
    if x.ndim!=2 or x.shape[1]!=2 or not len(x) or np.isinf(x).any() or not np.isfinite(x).any(axis=0).all():
        raise ValueError('STOP no paired evaluation days')
    # Hypotheses must share finite days; keep absent days on the full axis.
    if not np.array_equal(np.isfinite(x[:,0]),np.isfinite(x[:,1])):raise ValueError('STOP paired maturity differs')
    mean=np.nanmean(x,axis=0);rng=np.random.default_rng(17);means=[];n=len(x)
    for _ in range(1000):
        pick=((rng.integers(0,n,size=(n+19)//20)[:,None]+np.arange(20))%n).ravel()[:n]
        sample=x[pick]
        if not np.isfinite(sample).any(axis=0).all():raise ValueError('STOP empty bootstrap replicate')
        means.append(np.nanmean(sample,axis=0))
    means=np.asarray(means);ci=np.percentile(means,[2.5,97.5],axis=0).T
    raw=(1+np.count_nonzero(np.abs(means-mean)>=np.abs(mean)-1e-15,axis=0))/1001
    adjusted=holm(raw)
    return dict(hypotheses=['H-E1','H-E2'],mean=mean.tolist(),ci=ci.tolist(),raw_p=raw.tolist(),
        holm_adjusted_p=adjusted,valid_days=np.isfinite(x).sum(axis=0).tolist(),scheduled_days=n,
        candidate=[bool(m>=.005 and c[0]>0 and p<=.05) for m,c,p in zip(mean,ci,adjusted)])


def daily(keys,labels,scores,sessions):
    keys=np.asarray(keys);y=np.asarray(labels,float)
    if keys.ndim!=2 or keys.shape[1]!=2 or keys.dtype.kind not in 'iu' or len(np.unique(keys,axis=0))!=len(keys):
        raise ValueError('STOP duplicate/invalid keys')
    expected={('gru',s) for s in (17,29)}|{('b190',s) for s in (17,29,43)}
    if set(scores)!=expected:raise ValueError('STOP incomplete seed family')
    if y.shape!=(len(keys),) or np.isinf(y).any() or (keys[:,0]<0).any() or (keys[:,0]>=sessions).any():raise ValueError('STOP label/session support')
    for score in scores.values():
        if np.asarray(score).shape!=y.shape or not np.isfinite(score).all():raise ValueError('STOP finite score support')
    out={k:np.full(sessions,np.nan) for k in ('gru','b190','ensemble','correlation')}
    counts=np.zeros(sessions,int);mature=np.zeros(sessions,int);reason=np.full(sessions,'NO_EXPECTED_ROWS',dtype='U30')
    # Avoid quadratic scanning across a full historical axis.
    order=np.argsort(keys[:,0],kind='stable');days,starts=np.unique(keys[order,0],return_index=True)
    for t,lo,hi in zip(days,starts,np.r_[starts[1:],len(order)]):
        ix=order[lo:hi];counts[t]=len(ix);ix=ix[np.isfinite(y[ix])];mature[t]=len(ix)
        if len(ix)<20:reason[t]='FEWER_THAN_20_MATURE';continue
        def model(name,seeds):
            ranks=np.mean([rankdata(np.asarray(scores[name,s])[ix],method='average')/len(ix) for s in seeds],axis=0)
            return rankdata(ranks,method='average')/len(ix)
        g=model('gru',(17,29));b=model('b190',(17,29,43));ensemble=(g+b)/2
        vals=[_spearman(v,y[ix]) for v in (g,b,ensemble)];corr=_spearman(g,b)
        if not np.isfinite(vals+[corr]).all():reason[t]='CONSTANT_CROSS_SECTION';continue
        for k,v in zip(('gru','b190','ensemble','correlation'),vals+[corr]):out[k][t]=v
        reason[t]='VALID'
    return dict(out,scheduled=sessions,input_counts=counts,mature_counts=mature,reason=reason)


def summary(day,calendar):
    calendar=np.asarray(calendar,dtype='datetime64[D]')
    if len(calendar)!=day['scheduled'] or np.any(calendar[1:]<=calendar[:-1]):raise ValueError('STOP session calendar')
    years=calendar.astype('datetime64[Y]').astype(int)+1970;periods={};annual={}
    def coverage(mask):
        r=day['reason'][mask];reasons,count=np.unique(r,return_counts=True)
        inputs=day['input_counts'][mask];mature=day['mature_counts'][mask];corr=day['correlation'][mask];valid=corr[np.isfinite(corr)]
        return dict(scheduled=int(mask.sum()),valid_days=int(len(valid)),original_rows=int(inputs.sum()),
            intersection_rows=int(inputs.sum()),coverage=1. if inputs.sum() else None,
            mature_rows=int(mature.sum()),immature_rows=int((inputs-mature).sum()),reasons=dict(zip(reasons,count.tolist())),
            correlation=dict(mean=float(valid.mean()) if len(valid) else None,
                median=float(np.median(valid)) if len(valid) else None,
                quantiles=np.quantile(valid,[.05,.25,.75,.95]).tolist() if len(valid) else None))
    for year in range(2015,2027):annual[str(year)]=coverage(years==year)
    for first,last in ((2015,2020),(2021,2026)):
        ix=(years>=first)&(years<=last)
        diff=np.column_stack([day['gru'][ix]-day['b190'][ix],day['ensemble'][ix]-day['b190'][ix]])
        periods[f'{first}-{last}']=dict(coverage(ix),comparison=bootstrap(diff))
    return dict(periods=periods,annual=annual,h_e2_historical_candidate=all(p['comparison']['candidate'][1] for p in periods.values()),
        independent_confirmation=False,evidence_class=p4e.contract()['evidence_class'])


def evaluate(run,matrix,output):
    """Explicitly authorized later historical evaluation; not used by rehearsal."""
    mf=p4e.validate_matrix(matrix);root=Path(matrix);run=Path(run);parent=p4e.parent_manifest()
    sealed=baseline_seal()
    complete=json.loads((run/'completed.json').read_text())
    expected_fits={f"{j['year']}-{j['seed']}" for j in p4e.queue()}
    if complete.get('fit_count')!=24 or set(complete.get('fits',{}))!=expected_fits or complete.get('matrix_identity')!=mf['identity'] or complete.get('contract_sha256')!=p4e.contract()['contract_sha256']:
        raise ValueError('STOP incomplete 24-fit run')
    for job,ident in complete['fits'].items():
        if digest(run/job/'completed.json')!=ident:raise ValueError('STOP completed run hash')
    all_keys=[];all_y=[];all_scores={('gru',s):[] for s in (17,29)}
    all_scores.update({('b190',s):[] for s in (17,29,43)})
    bindings={}
    for year in range(2015,2027):
        keys=np.load(parent['files'][f'keys_{year}']['path']);y=np.load(parent['files'][f'eval_labels_{year}']['path'])
        all_keys.append(keys);all_y.append(y)
        for seed in (17,29):
            job=run/f'{year}-{seed}';done=json.loads((job/'completed.json').read_text())
            expected=dict(matrix_identity=mf['identity'],contract_sha256=p4e.verify_contract()['contract_sha256'],year=year,seed=seed,mode='FORMAL')
            from tools.p4e_train import validate_completed,result_path
            done=validate_completed(job,expected)
            if not np.array_equal(np.load(result_path(job,done,'keys.npy')),keys) or not np.array_equal(np.load(result_path(job,done,'labels.npy')),y,equal_nan=True):raise ValueError('STOP GRU keys/labels')
            all_scores['gru',seed].append(np.load(result_path(job,done,'scores.npy')));bindings[str(job)]=digest(job/'completed.json')
        for seed in (17,29,43):
            job=p4e.PARENT.parent/'fits'/f'fold{year}-B-seed{seed}'
            from tools.step3_runner import resume
            record=sealed[job.name]
            p4e.step3.verify_file(job/'manifest.json',record['sha256'])
            request=json.loads((job/'manifest.json').read_text())['request']
            if request!=record['request']:raise ValueError('STOP B190 original sealed request')
            if resume(job,request) is None:raise ValueError('STOP B190 incomplete original fit')
            # Original Step3 request is validated against frozen bundle below.
            from tools.step3 import job_id
            expected_job=parent['jobs'][job_id(year,seed,'B')]
            if request.get('input_identity')!=p4e.PARENT_SHA:raise ValueError('STOP B190 parent identity')
            for field in ('sample_sha256','target_sha256','keys_sha256','fit_sha256','eval_sha256'):
                if request.get(field)!=expected_job[field]:raise ValueError('STOP B190 frozen request')
            if not np.array_equal(np.load(job/'keys.npy'),keys):raise ValueError('STOP B190 keys')
            all_scores['b190',seed].append(np.load(job/'prediction.npy'));bindings[str(job)]=digest(job/'manifest.json')
    calendar=np.load(root/'calendar.npy');dates=np.load(root/'dates.npy');ends=np.load(root/'ends.npy')
    keys=np.concatenate(all_keys);keys[:,0]=np.searchsorted(calendar,dates[ends-1])[keys[:,0]]
    result=daily(keys,np.concatenate(all_y),{k:np.concatenate(v) for k,v in all_scores.items()},len(calendar))
    report=summary(result,calendar);out=p4e.private_dir(output)
    if any(out.iterdir()):raise ValueError('STOP evaluation output exists')
    np.savez(out/'daily.npz',**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    atomic_json(out/'report.json',report)
    atomic_json(out/'manifest.json',dict(matrix_identity=mf['identity'],inputs=bindings,
        outputs={p.name:digest(p) for p in out.iterdir()},evaluator=digest(__file__),contract_sha256=p4e.contract()['contract_sha256']))
    return report


def baseline_seal():
    """Original historical completion seal pins all 72 fits without reading IC."""
    p4e.step3.verify_file(p4e.BASELINE_SEAL,p4e.BASELINE_SEAL_SHA)
    m=json.loads(p4e.BASELINE_SEAL.read_text());records=m['job_manifests']
    if m['status']!='COMPLETE_HISTORICAL_ONLY' or len(records)!=72 or len({r['job'] for r in records})!=72:
        raise ValueError('STOP original B190 seal')
    return {r['job']:r for r in records}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--matrix',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();evaluate(a.run,a.matrix,a.output);print('Historical evaluation persisted privately; no metrics printed.')


if __name__=='__main__':main()
