"""Private CPU reference inference; public output is a strict field allowlist.

No acquisition, scheduler, git publication, brokerage or production authority.
Invoke with PYTHONPATH=.:V6 python -m tools.live_reference run --as-of auto.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

TAIPEI=ZoneInfo('Asia/Taipei')
DEFAULT_ROOT=Path('/home/frank/projects/MarketMamba/.artifacts/live-reference')


def _sync_dir(path):
    fd=os.open(path,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as stream:
            json.dump(value,stream,ensure_ascii=False,allow_nan=False,default=str,indent=2)
            stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,path);_sync_dir(path.parent)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


@contextmanager
def exclusive(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/'.run.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        yield


def is_late(generated_at, next_session):
    stamp=pd.Timestamp(generated_at)
    if stamp.tzinfo is None:raise ValueError('STOP generated_at requires timezone')
    deadline=pd.Timestamp(str(pd.Timestamp(next_session).date())+'T09:00:00',tz=TAIPEI)
    # Exactly at open is already too late for pre-open completion.
    return bool(stamp>=deadline)


def rank_scores(codes, predictions):
    p=np.asarray(predictions)
    if p.shape!=(len(codes),3) or not np.isfinite(p).all() or len(set(codes))!=len(codes):
        raise ValueError('STOP prediction shape/nonfinite/duplicate')
    ranks=pd.DataFrame(p).rank(method='average',pct=True).mean(axis=1).to_numpy()
    f=pd.DataFrame({'stock_id':list(map(str,codes)),'score':ranks})
    f=f.sort_values(['score','stock_id'],ascending=[False,True],kind='mergesort').reset_index(drop=True)
    f['rank']=np.arange(1,len(f)+1);f['percentile']=(len(f)-f['rank']+1)/len(f)
    return f


PUBLIC_FIELDS=('date','stock_id','name','rank','percentile','tradable','model_id','generated_at','late')


def validate_model_group(manifests, feature_order):
    from tools.step3 import PARAMS, SEEDS
    if tuple(m['seed'] for m in manifests)!=SEEDS:raise ValueError('STOP fixed seeds/order')
    for m in manifests:
        if m['params']!={**PARAMS,'random_state':m['seed']} or m['feature_order']!=feature_order:
            raise ValueError('STOP fixed model recipe/feature order')
    for field in ('matrix_manifest','source_data'):
        if len({m[field]['sha256'] for m in manifests})!=1:raise ValueError('STOP mixed model data versions')
    if len({m['cutoff'] for m in manifests})!=1:raise ValueError('STOP mixed training cutoffs')


def public_projection(payload):
    rows=[]
    for r in payload.get('rows',[]) if payload['status']=='OK' else []:
        combined={**payload,**r}
        rows.append({k:combined[k] for k in PUBLIC_FIELDS})
    # Status stays private. A blocked date has an empty public projection and
    # never replaces latest.json, so consumers cannot mistake it for success.
    return {'date':payload['date'],'rows':rows}


def publish_day(root, day, payload):
    parent=root/'daily';parent.mkdir(parents=True,exist_ok=True)
    final=parent/day
    if final.exists():
        existing=json.loads((final/'result.json').read_text())
        if existing['status']=='OK':return existing
        # A blocked attempt is immutable; successful retries occupy a new
        # attempt beneath the same date before replacing the date directory.
        archive=parent/f'.{day}.blocked.{datetime.now(TAIPEI).strftime("%Y%m%d%H%M%S%f")}'
        os.replace(final,archive)
    stage=Path(tempfile.mkdtemp(prefix='.'+day+'.',dir=parent))
    try:
        atomic_json(stage/'result.json',payload);_sync_dir(stage)
        os.replace(stage,final);_sync_dir(parent)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return payload


def run_days(root, days, produce):
    """Ordered backfill, recover complete day after public/state interruption.

    A blocked day halts the cursor; it cannot be hidden by a later success.
    Private day commit -> public day -> latest -> state. Rerun repairs each
    phase from the committed private payload, preserving generation time.
    """
    root=Path(root)
    if list(days)!=sorted(set(days)):raise ValueError('STOP days must be ordered and unique')
    with exclusive(root):
        state=json.loads((root/'state.json').read_text()) if (root/'state.json').exists() else {}
        completed=[]
        for day in days:
            if state.get('last_success','')>=day:continue
            path=root/'daily'/day/'result.json'
            old=json.loads(path.read_text()) if path.exists() else None
            payload=old if old and old['status']=='OK' else produce(day)
            payload={**payload,'date':day}
            payload=publish_day(root,day,payload)
            if payload['status']!='OK':
                atomic_json(root/'public'/f'{day}.json',public_projection(payload));break
            projection=public_projection(payload)
            atomic_json(root/'public'/f'{day}.json',projection)
            atomic_json(root/'public'/'latest.json',projection)
            state={'last_success':day,'model_id':payload.get('model_id'),'updated_at':datetime.now(TAIPEI).isoformat()}
            atomic_json(root/'state.json',state);completed.append(day)
        return completed


def reference_payload(predictor, day):
    """Feature/model failures are private BLOCKED results, never stale scores."""
    try:
        return predictor(day)
    except (ValueError, KeyError, FileNotFoundError) as error:
        return dict(status='BLOCKED',date=day,model_id=predictor.model_id,
                    generated_at=datetime.now(TAIPEI).isoformat(),late=None,rows=[],
                    reasons=['REFERENCE_PIPELINE_FAILED'],error_type=type(error).__name__,error=str(error),
                    evidence_class='REFERENCE_ONLY_CURRENT_VINTAGE_NOT_PIT_CERTIFIED')


def tradability(prices, day, codes):
    """Actual turnover/volume; adjusted Close is never a price fallback."""
    p=prices.copy();p['Date']=pd.to_datetime(p.Date);p['stock_id']=p.stock_id.astype(str)
    amount=next((c for c in ('Trading_money','Trading_Money','Turnover','Amount','Trading_value') if c in p),None)
    if amount is None:
        return {code:(False,'TURNOVER_OR_20_VALID_SESSIONS_UNKNOWN') for code in codes}
    result={}
    for code in codes:
        g=p[(p.stock_id==code)&(p.Date<=pd.Timestamp(day))].sort_values('Date').tail(21)
        valid=False;reason='TURNOVER_OR_20_VALID_SESSIONS_UNKNOWN'
        if amount is not None and len(g)==21:
            a=pd.to_numeric(g[amount],errors='coerce').to_numpy(float);v=pd.to_numeric(g.Volume,errors='coerce').to_numpy(float)
            ok=np.isfinite(a)&np.isfinite(v)&(a>=0)&(v>0)
            if ok.all() and g.Date.iloc[-1]==pd.Timestamp(day):
                average=a[-1]/v[-1]
                valid=bool(a[:-1].mean()>=10_000_000 and average>=10.)
                reason='PASS' if valid else 'BELOW_FROZEN_AMOUNT_OR_PRICE_THRESHOLD'
        result[code]=(valid,reason)
    return result


def current_matrix(root, reference):
    """Build/reuse a content-addressed feature cache after DataFetch changes.

    Reuses the training adapter, cohort and admitted TEJ contract; never fits a
    new model. Expensive complete CPU replay is explicit in the run log. Partial
    data caches cannot be consumed, and previous versions stay immutable.
    """
    import hashlib
    from tools.step3 import sha256
    from tools import live_reference_train as train
    training=Path(reference['matrix_dir']);sources=json.loads((training/'sources.json').read_text())
    current=[];same=True
    for record in sources['files']:
        if record.get('missing'):
            current.append({'name':record['name'],'missing':True});continue
        src=record['source'];digest=sha256(src['path'])
        current.append({'name':record['name'],'sha256':digest})
        same &= digest==src['sha256']
    if same:return training
    digest=hashlib.sha256(json.dumps(current,sort_keys=True).encode()).hexdigest()
    out=Path(root)/('inference-data-'+digest[:20])
    out.mkdir(parents=True,exist_ok=True)
    with exclusive(out):
        if not (out/'matrix_complete.json').exists():
            print('Current data changed; complete CPU feature rebuild:',str(out),flush=True)
            if not (out/'sources.json').exists():train.snapshot(out)
            if not (out/'axes.json').exists():train.prepare_axes(out)
            train.replay(out,4);train.matrix(out)
        sealed=json.loads((out/'sources.json').read_text())
        expected={r['name']:r.get('sha256') for r in current}
        for r in sealed['files']:
            if not r.get('missing') and expected[r['name']]!=r['snapshot']['sha256']:
                raise ValueError('STOP current source changed during refresh')
    return out


class ReferencePredictor:
    def __init__(self, root, matrix_dir, next_sessions=None):
        import lightgbm as lgb
        from tools import live_reference_features as live
        from tools.step3 import sha256
        self.root=Path(root);self.out=Path(matrix_dir)
        ref=json.loads((self.root/'reference_model.json').read_text())
        if ref.get('engineering_validation')!='COMPLETE':raise ValueError('STOP reference engineering acceptance incomplete')
        for r in ref['acceptance']:
            if sha256(r['path'])!=r['sha256']:raise ValueError('STOP reference acceptance identity')
        if ref['feature_order']!=live.feature_names():raise ValueError('STOP feature order')
        self.models=[];self.model_manifests=[];manifests=[]
        for model_id in ref['model_ids']:
            directory=self.root/'models'/model_id;m=json.loads((directory/'manifest.json').read_text())
            if m['feature_order']!=live.feature_names() or sha256(directory/'model.txt')!=m['model']['sha256']:raise ValueError('STOP model identity')
            self.models.append(lgb.Booster(model_file=str(directory/'model.txt')))
            self.model_manifests.append({'path':str(directory/'manifest.json'),'sha256':sha256(directory/'manifest.json')})
            manifests.append(m)
        validate_model_group(manifests,live.feature_names())
        if len(self.models)!=3:raise ValueError('STOP three seeds required')
        self.model_id='+'.join(ref['model_ids']);self.di=np.load(self.out/'date_idx.npy');self.si=np.load(self.out/'stock_idx.npy')
        self.days=pd.DatetimeIndex(np.load(self.out/'calendar.npy'));self.codes=np.load(self.out/'codes.npy')
        self.x=np.load(self.out/'B190.npy',mmap_mode='r');self.eligible=np.load(self.out/'eligible.npy')
        self.next_sessions=next_sessions or {}
        self.prices=pd.read_parquet(self.out/'source-snapshot/prices_raw.parquet')
        self.prices['Date']=pd.to_datetime(self.prices.Date)
        self.prices=self.prices.loc[self.prices.Date.isin(self.days)].copy()
        info_path=self.out/'source-snapshot/stock_info.parquet'
        self.names={}
        if info_path.exists():
            info=pd.read_parquet(info_path);name=next((c for c in ('stock_name','name','Name') if c in info),None)
            if name:self.names=dict(zip(info.stock_id.astype(str),info[name].astype(str)))

    def __call__(self, day):
        from tools import live_reference_features as live
        t=self.days.get_loc(pd.Timestamp(day));rows=np.flatnonzero((self.di==t)&self.eligible);codes=self.codes[self.si[rows]]
        generated=datetime.now(TAIPEI).isoformat()
        payload=dict(status='BLOCKED',date=day,model_id=self.model_id,generated_at=generated,late=None,rows=[],
                     evidence_class='REFERENCE_ONLY_CURRENT_VINTAGE_NOT_PIT_CERTIFIED',reasons=[])
        from tools.step3 import sha256
        payload['lineage']={'matrix_manifest':str(self.out/'matrix_complete.json'),
                            'matrix_manifest_sha256':sha256(self.out/'matrix_complete.json'),'models':self.model_manifests}
        calendar_evidence=self.out/'calendar_validation.json'
        if calendar_evidence.exists():
            payload['lineage']['calendar_validation']={'path':str(calendar_evidence),'sha256':sha256(calendar_evidence)}
        if not len(rows):payload['reasons']=['NO_W60_ROWS'];return payload
        # Daily payloads need t only. Weekly availability also needs the SAME
        # valid member history that the helper/matrix used; invalid quarantined
        # rows never bridge a gap for the holdings ffill check.
        frames=live.load_sources(self.out/'source-snapshot',codes,as_of_only=day)
        from V6.experimental.v7_integrated_train import RAW_SOURCES, _read_bounded_parquet
        for name in ('macro','fear_greed','business_indicator','fed_rate'):
            path=self.out/'source-snapshot'/RAW_SOURCES[name]
            frames[name]=_read_bounded_parquet(path,None,None,None) if path.exists() else None
        frames['holdings']=pd.read_parquet(self.out/'source-snapshot/holdings_raw.parquet',filters=[('stock_id','in',list(codes))])
        keys=pd.read_parquet(self.out/'keys.parquet',filters=[('stock_id','in',list(codes))])
        keys['observation_valid']=True
        # Preserve actual daily OHLCV payload for the non-US daily gate.
        today=self.prices[self.prices.Date.eq(pd.Timestamp(day))]
        frames['prices']=keys.merge(today,on=['Date','stock_id'],how='left')
        gate=live.source_gate(frames,day,codes,calendar=self.days)
        gate['reasons'] += [name+':MISSING_SOURCE' for name in live.REQUIRED_KEPT48_SOURCES if frames.get(name) is None]
        payload['gate']=gate;payload['reasons']=gate['reasons']
        next_day=str(self.days[t+1].date()) if t+1<len(self.days) else self.next_sessions.get(day)
        if next_day is None:payload['reasons'].append('NEXT_EXCHANGE_SESSION_UNKNOWN')
        if payload['reasons']:return payload
        prediction=np.column_stack([m.predict(self.x[rows],num_threads=4) for m in self.models])
        ranked=rank_scores(codes,prediction);flags=tradability(self.prices,day,codes)
        for r in ranked.to_dict('records'):
            original_position=int(np.flatnonzero(codes==r['stock_id'])[0])
            r['seed_scores']={str(seed):float(prediction[original_position,j]) for j,seed in enumerate((17,29,43))}
            r['name']=self.names.get(r['stock_id'],'');r['tradable'],r['tradability_reason']=flags[r['stock_id']]
            r['lineage']=dict(matrix_dir=str(self.out),base_row=int(rows[original_position]),lagus_source_session=gate['lagus_source_session'])
            payload['rows'].append(r)
        payload['generated_at']=datetime.now(TAIPEI).isoformat()
        payload['late']=is_late(payload['generated_at'],next_day)
        payload['status']='OK';return payload


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run');run.add_argument('--as-of',default='auto');run.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    run.add_argument('--next-sessions',type=Path,help='Explicit qualified date->next-session JSON; no weekday guesses')
    run.add_argument('--start',help='First date on initial run; default latest completed day')
    a=p.parse_args()
    os.environ.setdefault('MARKETMAMBA_DATA_ROOT','/tmp/marketmamba-live-reference-runtime')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    # Read success state BEFORE source hashing/feature refresh. A rerun with no
    # new completed day must not rebuild history merely because an input file
    # was rewritten or revised after that day's immutable successful output.
    state_path=a.root/'state.json'
    if state_path.exists():
        saved=json.loads(state_path.read_text())
        if a.as_of=='auto':
            from tools.live_reference_train import SOURCE
            from tools.live_reference_calendar import classify_prices
            raw=pd.read_parquet(SOURCE/'Data/processed_v6/prices_raw.parquet',columns=['Date','stock_id'])
            accepted,_,_=classify_prices(raw)
            observed=pd.DatetimeIndex(accepted.Date.unique()).sort_values()
            stamp=datetime.now(TAIPEI)
            observed=observed[(observed.date<stamp.date())|((observed.date==stamp.date())&(stamp.hour>=14))]
            cached_day=str(observed[-1].date()) if len(observed) else None
        else:cached_day=str(pd.Timestamp(a.as_of).date())
        if cached_day is not None and saved.get('last_success','')>=cached_day:
            cached_path=a.root/'daily'/cached_day/'result.json'
            if cached_path.exists() and json.loads(cached_path.read_text())['status']=='OK':
                print(json.dumps({'status':'OK','as_of':cached_day,'completed':[],'count':0}));return
    ref=json.loads((a.root/'reference_model.json').read_text())
    if ref.get('engineering_validation')!='COMPLETE':
        # An unaccepted model/data candidate still emits an auditable BLOCKED
        # day. It never loads weights, publishes scores or advances success.
        observed=pd.DatetimeIndex(np.load(Path(ref['matrix_dir'])/'raw_calendar.npy'))
        stamp=datetime.now(TAIPEI)
        observed=observed[(observed.date<stamp.date())|((observed.date==stamp.date())&(stamp.hour>=14))]
        end=observed[-1] if a.as_of=='auto' else pd.Timestamp(a.as_of)
        if end not in observed:raise ValueError('BLOCKED requested day not completed/observed')
        saved=json.loads(state_path.read_text()) if state_path.exists() else {}
        first=pd.Timestamp(saved.get('last_success',a.start or str(end.date())))
        pending=[str(d.date()) for d in observed if first<=d<=end]
        def blocked(day):
            return dict(status='BLOCKED',date=day,rows=[],late=None,generated_at=datetime.now(TAIPEI).isoformat(),
                model_id='+'.join(ref['model_ids']),reasons=ref.get('blockers') or ['ENGINEERING_ACCEPTANCE_INCOMPLETE'],
                evidence_class='REFERENCE_ONLY_CURRENT_VINTAGE_NOT_PIT_CERTIFIED',lineage={'matrix_dir':ref['matrix_dir'],'acceptance':ref.get('acceptance',[])})
        result=run_days(a.root,pending,blocked)
        print(json.dumps({'status':'BLOCKED','as_of':str(end.date()),'completed':result,'count':len(result)}))
        raise SystemExit(2)
    out=current_matrix(a.root,ref)
    # Verify same-vintage cached matrices before any score is emitted.
    from tools.step3 import sha256
    complete=json.loads((out/'matrix_complete.json').read_text())
    for record in complete['files']:
        if sha256(record['path'])!=record['sha256']:raise ValueError('STOP matrix file changed')
    next_sessions=json.loads(a.next_sessions.read_text()) if a.next_sessions else {}
    predictor=ReferencePredictor(a.root,out,next_sessions)
    now=datetime.now(TAIPEI)
    completed=predictor.days[(predictor.days.date<now.date())|((predictor.days.date==now.date())&(now.hour>=14))]
    if not len(completed):raise ValueError('BLOCKED no completed observed session')
    end=completed[-1] if a.as_of=='auto' else pd.Timestamp(a.as_of)
    if end not in completed:raise ValueError('BLOCKED requested day not completed/observed')
    state=json.loads((a.root/'state.json').read_text()) if (a.root/'state.json').exists() else {}
    start=pd.Timestamp(state.get('last_success',a.start or str(end.date())))
    days=[str(d.date()) for d in completed if start<=d<=end]
    result=run_days(a.root,days,lambda day:reference_payload(predictor,day))
    target=a.root/'daily'/str(end.date())/'result.json'
    status=json.loads(target.read_text())['status'] if target.exists() else 'BLOCKED'
    print(json.dumps({'status':status,'as_of':str(end.date()),'completed':result,'count':len(result)},ensure_ascii=False))
    if status!='OK':raise SystemExit(2)


if __name__=='__main__':main()
