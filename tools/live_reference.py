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
import re
from pathlib import Path
import shutil
import tempfile
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

TAIPEI=ZoneInfo('Asia/Taipei')
DEFAULT_ROOT=Path('/home/frank/projects/MarketMamba/.artifacts/live-reference')
TICKER_MAPPING=Path(__file__).resolve().parents[1]/'app/backend/ticker_mapping.json'
STOCK_INFO=Path('/home/frank/projects/MarketMamba/Data/processed_v6/stock_info.parquet')


def clean_stock_name(value):
    """Names are display-only metadata; never stringify null/NaN."""
    return value.strip() if isinstance(value,str) and value.strip().lower() not in ('nan','none','null') else ''


def load_stock_names(mapping_path=None, info_path=None):
    """Public repo mapping first, existing read-only stock_info second.

    Missing files are allowed. Corrupt sources raise rather than silently hide an
    operational error. Names do not establish historical membership or PIT.
    """
    mapping_path=Path(mapping_path) if mapping_path is not None else TICKER_MAPPING
    info_path=Path(info_path) if info_path is not None else STOCK_INFO
    names={}
    if mapping_path.exists():
        mapping=json.loads(mapping_path.read_text())
        for ticker,value in sorted(mapping.items()):
            code=re.sub(r'\.(TW|TWO)$','',ticker)
            name=clean_stock_name(value)
            if name:names.setdefault(code,name)
    if info_path.exists():
        # Read only public identifier/name/date columns, never rewrite Data.
        import pyarrow.parquet as pq
        columns=pq.read_schema(info_path).names
        name_column=next((c for c in ('stock_name','name','Name') if c in columns),None)
        if name_column and 'stock_id' in columns:
            selected=['stock_id',name_column]+(['date'] if 'date' in columns else [])
            info=pd.read_parquet(info_path,columns=selected)
            if 'date' in info:info=info.sort_values('date',kind='stable',na_position='first')
            fallback={}
            for code,value in zip(info.stock_id,info[name_column]):
                name=clean_stock_name(value)
                if name and isinstance(code,str):fallback[re.sub(r'\.(TW|TWO)$','',code)]=name
            for code,name in fallback.items():names.setdefault(code,name)
    return names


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


def write_json_changed(path,value):
    path=Path(path)
    if not path.exists() or json.loads(path.read_text())!=value:
        atomic_json(path,value)


def read_daily(root):
    """Only canonical date directories; blocked archives are private history."""
    result=[]
    for path in sorted((Path(root)/'daily').glob('*/result.json')):
        day=path.parent.name
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',day):continue
        if str(pd.Timestamp(day).date())!=day:raise ValueError('STOP daily directory date')
        payload=json.loads(path.read_text())
        if payload['date']!=day:raise ValueError('STOP daily payload/directory mismatch')
        result.append(payload)
    return result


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


PUBLIC_FIELDS=('date','stock_id','name','rank','percentile','tradable','model_id','generated_at','late','data_gaps')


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
        combined={'name':'','percentile':None,'data_gaps':0,**payload,**r}
        rows.append({k:combined[k] for k in PUBLIC_FIELDS})
    # Status stays private. A blocked date has an empty public projection and
    # never replaces latest.json, so consumers cannot mistake it for success.
    result={'date':payload['date'],'rows':rows}
    if 'amount_proxy' in payload:
        result['amount_proxy']='adjusted_close_x_volume'
    if 'calendar_source' in payload:
        source=payload['calendar_source']
        result['calendar_source']={k:source[k] for k in ('policy','supported_years') if k in source}
        result['calendar_source']['files']=[{'name':Path(r['name']).name,'sha256':r['sha256']} for r in source.get('files',[])]
    return result


def publish_day(root, day, payload):
    parent=root/'daily';parent.mkdir(parents=True,exist_ok=True)
    final=parent/day
    if final.exists():
        existing=json.loads((final/'result.json').read_text())
        if existing['status']=='OK':return existing
        if {k:v for k,v in existing.items() if k!='generated_at'}=={k:v for k,v in payload.items() if k!='generated_at'}:
            return existing  # unchanged BLOCKED evidence is also idempotent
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
                write_json_changed(root/'public'/f'{day}.json',public_projection(payload));break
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
    """Approved reference proxy; twenty valid observations ending at signal close."""
    p=prices.copy();p['Date']=pd.to_datetime(p.Date);p['stock_id']=p.stock_id.astype(str)
    p=p[(p.Date<=pd.Timestamp(day))&p.stock_id.isin(codes)].sort_values(['stock_id','Date'])
    grouped={str(code):g for code,g in p.groupby('stock_id',sort=False).tail(20).groupby('stock_id',sort=False)}
    result={}
    for code in codes:
        g=grouped.get(code,p.iloc[:0])
        valid=False;reason='TURNOVER_OR_20_VALID_SESSIONS_UNKNOWN'
        if len(g)==20 and g.Date.nunique()==20:
            close=pd.to_numeric(g.Close,errors='coerce').to_numpy(float);v=pd.to_numeric(g.Volume,errors='coerce').to_numpy(float)
            a=close*v
            ok=np.isfinite(a)&np.isfinite(close)&np.isfinite(v)&(close>0)&(v>0)
            if ok.all() and g.Date.iloc[-1]==pd.Timestamp(day):
                valid=bool(a.mean()>=10_000_000 and close[-1]>=10.)
                reason='PASS' if valid else 'BELOW_FROZEN_AMOUNT_OR_PRICE_THRESHOLD'
        result[code]=(valid,reason)
    return result


def reference_source_gate(frames, as_of, stocks=(), *, calendar, required=None):
    """Source rows, not per-stock admission; helper/materializer owns missing values.

    Twenty preceding sessions are mandatory. Periodic releases forward-fill row
    counts only; no feature values are synthesized here. Macro embedded columns
    take precedence over standalone fallback files exactly as _merge_macro does.
    """
    from tools.live_reference_features import REQUIRED_KEPT48_SOURCES, DAILY_SOURCES
    t=pd.Timestamp(as_of);days=pd.DatetimeIndex(calendar);previous=days[days<t][-20:]
    reasons=[];coverage={};gaps={str(c):[] for c in stocks}
    for name in required or REQUIRED_KEPT48_SOURCES:
        f=frames.get(name)
        embedded={'fear_greed':'CNN_FearGreed','business_indicator':'TW_Biz_Signal','fed_rate':'FED_Rate'}.get(name)
        macro=frames.get('macro')
        if embedded and macro is not None and embedded in macro:
            f=macro[['Date',embedded]]
        dc=next((c for c in ('Date','date','Week') if f is not None and c in f),None)
        if dc is None:
            reasons.append(name+':MISSING_SOURCE');continue
        f=f.copy();f[dc]=pd.to_datetime(f[dc]);f=f[f[dc]<=t]
        counts=f.groupby(dc).size().sort_index()
        periodic=name not in DAILY_SOURCES or bool(embedded)
        dates=previous.append(pd.DatetimeIndex([t]))
        values=counts.reindex(counts.index.union(dates)).sort_index().ffill().reindex(dates) if periodic else counts.reindex(dates,fill_value=0)
        count=float(values.iloc[-1]) if pd.notna(values.iloc[-1]) else 0
        history=values.iloc[:-1]
        median=float(history.median()) if len(history)==20 and history.notna().all() else None
        threshold=None if median is None else .8*median
        if count<=0 or threshold is None or count<threshold:
            reasons.append(name+':SOURCE_COVERAGE_BELOW_80_PERCENT_OR_HISTORY_UNKNOWN')
        effective=counts.index[-1] if len(counts) else None
        coverage[name]=dict(rows=int(count),previous_20_median=median,threshold=threshold,
                            effective_date=None if effective is None else str(effective.date()))
        if 'stock_id' in f:
            current=f[f[dc]==(effective if periodic else t)]
            have=set(current.stock_id.astype(str))
            for code in gaps:
                if code not in have:gaps[code].append(name)
    return dict(reasons=reasons,coverage=coverage,stock_gaps=gaps,
                lagus_source_session=str(previous[-1].date()) if len(previous) else None,
                policy='REFERENCE_SOURCE_ROWS_80_PERCENT_PREVIOUS_20_MEDIAN_HELPER_STOCK_GAPS')


def retain_inference_caches(root, completed, reference):
    """Best-effort GC after caller verifies the seal, while holding its lock.

    Only direct, real inference-data directories are eligible. Candidate locks
    stay held through deletion; a separate GC lock serializes retention passes.
    """
    def warn(error):
        print('WARNING cache_retention', str(error), flush=True)

    try:
        root = Path(root).resolve(strict=True)
        completed = Path(completed).resolve(strict=True)
        if completed.parent != root or json.loads((completed/'matrix_complete.json').read_text()).get('status') != 'COMPLETE':
            raise ValueError('verified COMPLETE cache required')
        keep = max(2, int(os.environ.get('LIVE_REFERENCE_KEEP_CACHES', '2')))
        protected = {Path(reference['matrix_dir']).resolve()}
        model = root/'reference_model.json'
        if model.exists():
            protected.add(Path(json.loads(model.read_text())['matrix_dir']).resolve())

        def training(path):
            return any(p == path or path in p.parents for p in protected)

        def audit(path, size, action, reason):
            event = dict(observed_at=datetime.now(TAIPEI).isoformat(),
                         directory=path.name, bytes=size, action=action, reason=reason)
            print('cache_retention', json.dumps(event, sort_keys=True), flush=True)
            try:
                with (root/'cache_retention.jsonl').open('a') as stream:
                    stream.write(json.dumps(event, sort_keys=True)+'\n')
            except OSError as error:
                warn(error)

        with (root/'.cache-retention.lock').open('a') as gc_lock:
            fcntl.flock(gc_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            candidates = [p for p in root.glob('inference-data-*')
                          if not p.is_symlink() and p.is_dir() and p.resolve().parent == root]
            complete = []
            for path in candidates:
                marker = path/'matrix_complete.json'
                if path != completed and not training(path) and marker.is_file():
                    # Unreadable/malformed seals abort GC, never infer safe deletion.
                    if json.loads(marker.read_text()).get('status') == 'COMPLETE':
                        complete.append(path)
            complete.sort(key=lambda p: (-(p/'matrix_complete.json').stat().st_mtime, p.name))
            retained = {completed, *complete[:keep-1]}
            for path in candidates:
                try:
                    size = sum((Path(base)/name).lstat().st_size
                               for base, _, names in os.walk(path, followlinks=False) for name in names)
                    if training(path) or path in retained:
                        audit(path, size, 'kept', 'training_matrix' if training(path) else 'retained_complete')
                        continue
                    marker = path/'matrix_complete.json'
                    if marker.exists() and path not in complete:
                        audit(path, size, 'kept', 'unknown_seal')
                        continue
                    if not marker.exists() and time.time()-path.stat().st_mtime < 6*3600:
                        audit(path, size, 'kept', 'recent_incomplete')
                        continue
                    # Do not follow a lock symlink, including one outside root.
                    lock_path = path/'.run.lock'
                    if lock_path.is_symlink():
                        audit(path, size, 'kept', 'unsafe_lock')
                        continue
                    directory_id = (path.stat().st_dev, path.stat().st_ino)
                    seal_before = marker.stat() if marker.exists() else None
                    with lock_path.open('a') as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            audit(path, size, 'kept', 'active_lock')
                            continue
                        seal_after = marker.stat() if marker.exists() else None
                        if (path.is_symlink() or (path.stat().st_dev, path.stat().st_ino) != directory_id
                                or seal_before != seal_after):
                            audit(path, size, 'kept', 'changed_during_scan')
                            continue
                        reason = 'excess_complete' if marker.exists() else 'stale_incomplete'
                        audit(path, size, 'delete_attempt', reason)
                        try:
                            shutil.rmtree(path)
                        except OSError as error:
                            audit(path, size, 'delete_failed', reason)
                            warn(error)
                        else:
                            audit(path, size, 'deleted', reason)
                except Exception as error:
                    warn(error)
    except Exception as error:
        warn(error)


def current_matrix(root, reference):
    """Build/reuse a content-addressed feature cache after DataFetch changes.

    Reuses the training adapter, cohort and admitted TEJ contract; never fits a
    new model. Expensive complete CPU replay is explicit in the run log. Partial
    data caches cannot be consumed. Verified caches use bounded retention.
    """
    import hashlib
    from tools.step3 import sha256
    from tools import live_reference_train as train
    training=Path(reference['matrix_dir']);sources=json.loads((training/'sources.json').read_text())
    started=time.monotonic()
    current=[];same=True
    for record in sources['files']:
        if record.get('missing'):
            from V6.experimental.v7_integrated_train import RAW_SOURCES
            candidate=train.SOURCE/'Data/processed_v6'/RAW_SOURCES[record['name']]
            if candidate.exists():
                current.append({'name':record['name'],'sha256':sha256(candidate)});same=False
            else:current.append({'name':record['name'],'missing':True})
            continue
        src=record['source'];digest=sha256(src['path'])
        current.append({'name':record['name'],'sha256':digest})
        same &= digest==src['sha256']
    if same:
        train.matrix(training)
        print('current_matrix reason EXACT_TRAINING_SOURCES seconds',round(time.monotonic()-started,3),flush=True)
        return training
    implementation={p:sha256(Path(__file__).resolve().parents[1]/p) for p in
        (*train.NUMERIC_IMPLEMENTATION,'tools/live_reference_incremental.py','tools/live_reference_train.py','tools/live_reference_calendar.py')}
    digest=hashlib.sha256(json.dumps(dict(sources=current,implementation=implementation,reference_sources=sha256(training/'sources.json')),sort_keys=True).encode()).hexdigest()
    out=Path(root)/('inference-data-'+digest[:20])
    out.mkdir(parents=True,exist_ok=True)
    expected={r['name']:r.get('sha256') for r in current}
    def verify_refresh_identity(stage):
        sealed=json.loads((out/'sources.json').read_text())
        actual={r['name']:(None if r.get('missing') else r['snapshot']['sha256']) for r in sealed['files']}
        if actual!=expected:raise ValueError('STOP current source changed during '+stage)
    with exclusive(out):
        if not (out/'matrix_complete.json').exists():
            print('Current data changed; sealed incremental CPU refresh:',str(out),flush=True)
            for stage,action,marker in (('snapshot',train.snapshot,'sources.json'),('axes',train.prepare_axes,'axes.json')):
                tick=time.monotonic()
                if not (out/marker).exists():action(out)
                print('stage',stage,'seconds',round(time.monotonic()-tick,3),flush=True)
                if stage=='snapshot':verify_refresh_identity('snapshot')
            # Only discover COMPLETE caches; never inspect partial contents.
            candidates=[p for p in Path(root).glob('inference-data-*') if p!=out and (p/'matrix_complete.json').is_file()]
            candidates.sort(key=lambda p:(-(p/'matrix_complete.json').stat().st_mtime,p.name))
            previous=candidates[0] if candidates else training
            print('incremental baseline candidate',str(previous),flush=True)
            tick=time.monotonic();train.replay(out,4,previous=previous)
            print('stage replay_with_plan seconds',round(time.monotonic()-tick,3),flush=True)
            tick=time.monotonic();train.matrix(out)
            train.matrix(out)  # Verify the newly written seal before any GC.
            print('stage matrix seconds',round(time.monotonic()-tick,3),flush=True)
        else:
            train.matrix(out)  # Reverify every sealed payload before consumption.
        verify_refresh_identity('refresh')
        retain_inference_caches(root, out, reference)
    elapsed=time.monotonic()-started
    print('stage current_matrix seconds',round(elapsed,3),'OVER_15_MIN' if elapsed>900 else 'WITHIN_15_MIN',flush=True)
    return out


class ReferencePredictor:
    def __init__(self, root, matrix_dir, next_sessions=None, backfill=False):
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
        from tools.live_reference_calendar import ReferenceCalendar
        self.calendar=ReferenceCalendar(self.days)
        for day,next_day in (next_sessions or {}).items():
            if self.calendar.next_session(day)!=next_day:
                raise ValueError('STOP supplied next-session assertion conflicts with reference policy')
        self.backfill=backfill
        self.prices=pd.read_parquet(self.out/'source-snapshot/prices_raw.parquet')
        self.prices['Date']=pd.to_datetime(self.prices.Date)
        self.prices=self.prices.loc[self.prices.Date.isin(self.days)].copy()
        self.names=load_stock_names()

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
        # Read source-wide rows: restricting to the model cohort would change
        # coverage whenever W60 eligibility changes. Features remain untouched.
        from V6.experimental.v7_integrated_train import RAW_SOURCES, _read_bounded_parquet
        frames={}
        for name in live.REQUIRED_KEPT48_SOURCES:
            path=self.out/'source-snapshot'/RAW_SOURCES[name]
            start=str(self.days[max(t-20,0)].date()) if name in live.DAILY_SOURCES else None
            frames[name]=_read_bounded_parquet(path,None,start,day) if path.exists() else None
        gate=reference_source_gate(frames,day,codes,calendar=self.days)
        payload['gate']=gate;payload['reasons']=gate['reasons']
        next_day=self.calendar.next_session(day)
        payload.update(next_session=next_day,calendar_source=self.calendar.source,amount_proxy='adjusted_close_x_volume')
        if payload['reasons']:return payload
        prediction=np.column_stack([m.predict(self.x[rows],num_threads=4) for m in self.models])
        ranked=rank_scores(codes,prediction);flags=tradability(self.prices,day,codes)
        for r in ranked.to_dict('records'):
            original_position=int(np.flatnonzero(codes==r['stock_id'])[0])
            r['seed_scores']={str(seed):float(prediction[original_position,j]) for j,seed in enumerate((17,29,43))}
            r['name']=self.names.get(r['stock_id'],'');r['tradable'],r['tradability_reason']=flags[r['stock_id']]
            r['missing_sources']=gate['stock_gaps'].get(r['stock_id'],[])
            r['data_gaps']=len(r['missing_sources'])
            r['lineage']=dict(matrix_dir=str(self.out),base_row=int(rows[original_position]),lagus_source_session=gate['lagus_source_session'])
            payload['rows'].append(r)
        payload['missing_name_count']=sum(not r['name'] for r in payload['rows'])
        payload['generated_at']=datetime.now(TAIPEI).isoformat()
        payload['late']=self.backfill or is_late(payload['generated_at'],next_day)
        payload['backfill']=self.backfill
        payload['requested_execution_session']=max(next_day,self.calendar.first_unopened(payload['generated_at']))
        payload['status']='OK';return payload


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run');run.add_argument('--as-of',default='auto');run.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    run.add_argument('--next-sessions',type=Path,help='Optional date->next-session assertions; must match approved reference policy')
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
    predictor=ReferencePredictor(a.root,out,next_sessions,backfill=bool(a.start and not state_path.exists()))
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
