"""Offline revision-repair oracle; outputs only to explicit development roots.

Uses two immutable COMPLETE caches. No fetch, training, scheduling or retention.
This tests the repair algorithm separately from baseline adapter admission:
an older adapter still requires the existing one-time full rebuild gate.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from tools import live_reference_features as live
from tools import live_reference_incremental as inc
from tools import live_reference_train as train

SOURCE = Path('/home/frank/projects/MarketMamba')
OUTPUT = SOURCE/'.artifacts/live-reference/incremental-macro-dev-20261203'
STOCK_OUTPUT = SOURCE/'.artifacts/live-reference/incremental-stock-dev-20261208'


def dump(root, name, value):
    train.write_json(root/name, value)


def diagnose(old, new, out, *, stock_repair=False):
    records = {}
    for label, root in [('old', old), ('new', new)]:
        seal = json.loads((root/'matrix_complete.json').read_text())
        if seal['status'] != 'COMPLETE': raise ValueError('STOP incomplete oracle')
        inc.verify_record(seal['sources'])
        for r in seal['files']: inc.verify_record(r)
        for rel in train.NUMERIC_IMPLEMENTATION:
            r = next(r for r in seal['implementation'] if r['path'].endswith('/'+rel))
            if train.sha256(Path(__file__).resolve().parents[1]/rel) != r['sha256']:
                raise ValueError('STOP oracle numerical implementation '+rel)
        source = json.loads((root/'sources.json').read_text())
        records[label] = {r['name']: r.get('snapshot') for r in source['files']}
        for r in records[label].values():
            if r: inc.verify_record(r)
    days = pd.DatetimeIndex(np.load(new/'raw_calendar.npy'))
    before = pd.DatetimeIndex(np.load(old/'raw_calendar.npy'))
    if not np.array_equal(before, days[days <= before[-1]]): raise ValueError('STOP calendar prefix')
    codes = np.load(new/'codes.npy').astype(str)
    reasons = {c: [] for c in codes}; starts = []; stock_starts = {}; details = {}; cells = []
    floor = before[max(0,len(before)-inc.STOCK_REPAIR_SESSIONS)]
    for name in sorted(set(records['old']) | set(records['new'])):
        a, b = (records[k].get(name) for k in ('old', 'new'))
        if a and b and a['sha256'] == b['sha256']:
            details[name] = dict(status='FILE_IDENTICAL'); continue
        if name in inc.STOCK_SOURCES and a and b:
            import pyarrow.parquet as pq
            if all('stock_id' in pq.read_schema(r['path']).names for r in (a,b)):
                affected=[]
                for start in range(0,len(codes),64):
                    chunk=list(map(str,codes[start:start+64]))
                    pair=[pd.read_parquet(r['path'],filters=[('stock_id','in',chunk)]) for r in (a,b)]
                    changed=inc.compare_frames({name:pair[0]},{name:pair[1]},before[-1],chunk,
                        stock_revision_starts=stock_starts if stock_repair else None, repair_floor=floor)
                    for c in chunk:
                        rs=[r for r in changed[c] if r!='NEW_STOCK']
                        reasons[c].extend(rs)
                        if rs:affected.append(c)
                    del pair,changed
                details[name]=dict(status='FILE_CHANGED',full_stocks=len(affected))
                print('SOURCE',name,'full_stocks',len(affected),flush=True)
                continue
        x, y = [pd.read_parquet(r['path']) if r else None for r in (a,b)]
        changed = inc.compare_frames({name:x}, {name:y}, before[-1], codes, revision_starts=starts)
        affected = [c for c in codes if any(r!='NEW_STOCK' for r in changed[c])]
        for c in codes: reasons[c].extend(r for r in changed[c] if r!='NEW_STOCK')
        details[name] = dict(status='FILE_CHANGED', full_stocks=len(affected))
        if name not in inc.STOCK_SOURCES and x is not None and y is not None:
            dc = next((c for c in ('Date','date','Week') if c in x and c in y), None)
            if dc:
                x=x.loc[pd.to_datetime(x[dc])<=before[-1]].reset_index(drop=True)
                y=y.loc[pd.to_datetime(y[dc])<=before[-1]].reset_index(drop=True)
            details[name].update(old_rows=len(x), new_rows=len(y), dtype_equal=x.dtypes.equals(y.dtypes),
                                 historical_exact=inc.exact_rows(x,y))
            if dc and not x[dc].duplicated().any() and not y[dc].duplicated().any() and set(x)==set(y):
                xa=x.set_index(dc);ya=y.set_index(dc).reindex(xa.index)
                fields={}
                for c in xa:
                    mask=~(xa[c].eq(ya[c]) | (xa[c].isna() & ya[c].isna()))
                    dates=xa.index[mask]
                    fields[c]=dict(changed=int(mask.sum()), first=str(dates.min()), last=str(dates.max()))
                    for d in dates:
                        cells.append(dict(source=name,column=c,date=str(d),old=str(xa.at[d,c]),new=str(ya.at[d,c])))
                details[name]['fields']=fields
        print('SOURCE',name,'full_stocks',len(affected),flush=True)
    for c in codes:
        if c not in set(np.load(old/'codes.npy').astype(str)): reasons[c].append('NEW_STOCK')
    proof = dict(status='COMPLETE_ALGORITHM_TEST_ONLY', old=str(old), new=str(new), cutoff=str(before[-1].date()),
                 required_from=min(starts) if starts else None, reasons=reasons,
                 stock_required_from={c:d for c,d in stock_starts.items() if not reasons[c]},
                 stock_repair_sessions=inc.STOCK_REPAIR_SESSIONS,stock_repair_floor=str(floor.date()),
                 full=sum(bool(r) for r in reasons.values()), tail=sum(not r for r in reasons.values()),
                 reason_counts=dict(Counter(r for rs in reasons.values() for r in rs)), sources=details,
                 oracle_seals=[train.identity(p/'matrix_complete.json') for p in (old,new)],
                 source_commit=train.source_commit(), implementation=[train.identity(Path(__file__).resolve()),
                 train.identity(Path(inc.__file__)),train.identity(Path(train.__file__))],
                 environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                                  data_root=os.environ.get('MARKETMAMBA_DATA_ROOT'),gpu='DISABLED'),
                 evidence_class='DEVELOPMENT_ENGINEERING_ONLY_REFERENCE_ONLY',
                 admission='Legacy adapter gate unchanged; algorithm oracle does not authorize baseline migration')
    dump(out,'diagnosis.json',proof)
    pd.DataFrame(cells).to_csv(out/'global_changed_cells.csv',index=False)
    print('DIAGNOSIS', {k:proof[k] for k in ('required_from','full','tail','reason_counts')},flush=True)
    return proof


def worker(old, new, out, proof, begin, selected):
    started=time.monotonic(); old=Path(old);new=Path(new);out=Path(out)
    codes=np.load(new/'codes.npy').astype(str)[begin:begin+32]
    frames=train.replay_sources(new,codes)
    days=pd.DatetimeIndex(np.load(new/'raw_calendar.npy'))
    # Same sealed prefix loader as the runtime; it verifies batch marker/payload.
    prefix=inc.prefix_for(dict(previous=str(old),baseline=train.identity(old/'matrix_complete.json'),
        replay=train.identity(old/'replay_complete.json'),implementation=train.identity(Path(inc.__file__))), codes)
    member=pd.read_parquet(new/'membership.parquet',filters=[('stock_id','in',list(codes))])
    reasons={c:list(proof['reasons'][c]) for c in codes}
    result=inc.rebuild(frames,days,member,prefix,proof['cutoff'],reasons,required_from=proof['required_from'],
        stock_required_from={c:proof.get('stock_required_from',{})[c] for c in codes if c in proof.get('stock_required_from',{})})
    path=out/f'batch-{begin:04d}.parquet';result.to_parquet(path,index=False)
    elapsed=time.monotonic()-started
    chosen=[c for c in codes if c in selected]
    oracle=None
    if chosen:
        start=time.monotonic()
        # Independent FULL original builder, no kept_build or incremental prefix.
        full=live.replay_base(train.replay_sources(new,chosen),days,days[-1])
        mm=member.loc[member.stock_id.astype(str).isin(chosen)].rename(columns={'Date':'session'})
        fm=live.materialize_base(full,mm)
        actual=result.loc[result.stock_id.astype(str).isin(chosen)]
        if not np.array_equal(actual.Date.to_numpy().astype('datetime64[ns]'),fm['dates'].astype('datetime64[ns]')):
            raise ValueError('STOP fresh full oracle dates')
        if not np.array_equal(actual.stock_id.to_numpy(),fm['stock_ids']):raise ValueError('STOP fresh full oracle stocks')
        x=actual[live.feature_names()[:48]].to_numpy(np.float32)
        mismatch=int(np.count_nonzero(x.view(np.uint32)!=fm['X'].view(np.uint32)))
        oracle=dict(stocks=len(chosen),rows=len(actual),columns=48,mismatched_cells=mismatch,seconds=time.monotonic()-start)
        if mismatch:raise ValueError('STOP fresh raw48 byte mismatch '+str(oracle))
    record=dict(begin=begin,file=train.identity(path),seconds=elapsed,reasons=reasons,oracle=oracle)
    dump(out,f'batch-{begin:04d}.json',record)
    return record


def validate(old, new, out, workers, *, stock_repair=False):
    started=time.monotonic();proof=diagnose(old,new,out,stock_repair=stock_repair)
    codes=np.load(new/'codes.npy').astype(str)
    # Evenly spaced deterministic sample across the entire stock axis.
    selected=set(codes[np.linspace(0,len(codes)-1,50,dtype=int)])
    records=[]; replay_start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,str(old),str(new),str(out),proof,i,selected) for i in range(0,len(codes),32)]
        for f in as_completed(futures):
            r=f.result();records.append(r)
            print('BATCH',r['begin'],'seconds',round(r['seconds'],2),'complete',len(records),'/',len(futures),flush=True)
    replay_seconds=time.monotonic()-replay_start
    di=np.load(new/'date_idx.npy');si=np.load(new/'stock_idx.npy')
    calendar=pd.DatetimeIndex(np.load(new/'calendar.npy'))
    linear=di*len(codes)+si
    path=out/'incremental-base48.npy'
    x=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(di),48))
    for r in records:
        inc.verify_record(r['file']);f=pd.read_parquet(r['file']['path'])
        keys=calendar.get_indexer(f.Date)*len(codes)+np.searchsorted(codes,f.stock_id)
        rows=np.searchsorted(linear,keys)
        if len(rows)!=len(np.unique(rows)) or not np.array_equal(linear[rows],keys):raise ValueError('STOP assembly keys')
        x[rows]=f[live.feature_names()[:48]].to_numpy(np.float32)
    if sum(r['oracle']['stocks'] for r in records if r['oracle'])!=50:raise ValueError('STOP oracle sample incomplete')
    if sum(len(pd.read_parquet(r['file']['path'],columns=['Date'])) for r in records)!=len(x):raise ValueError('STOP coverage')
    live.lag_us_features(x,di,calendar,out=x);x.flush()
    full=np.load(new/'base48.npy',mmap_mode='r');bad=np.zeros(48,np.int64);recent=np.zeros(48,np.int64)
    for start in range(0,len(x),100_000):
        end=min(start+100_000,len(x));diff=x[start:end].view(np.uint32)!=full[start:end].view(np.uint32)
        bad+=diff.sum(axis=0);recent+=diff[di[start:end]>=len(calendar)-20].sum(axis=0)
    result=dict(status='STOP' if bad.any() else 'PASS',sample_codes=sorted(selected),
                replay_wall_seconds=replay_seconds,workers=workers,base48_rows=len(x),base48_columns=48,
                base48_mismatch_by_column=bad.tolist(),recent20_mismatch_by_column=recent.tolist(),
                recent20_rows=int(np.count_nonzero(di>=len(calendar)-20)),
                fresh_full_oracles=[r['oracle'] for r in records if r['oracle']],
                diagnosis=train.identity(out/'diagnosis.json'),incremental_base48=train.identity(path))
    dump(out,'validation.json',result)
    if bad.any():raise ValueError('STOP base48 bytes differ')
    rows=np.flatnonzero(np.isin(si,np.flatnonzero(np.isin(codes,list(selected)))))
    monthly=np.load(new/'monthly.npy',mmap_mode='r')
    values,names=live.build_matrix(x,di,si,calendar,codes,rows,monthly)
    oracle=np.load(new/'B190.npy',mmap_mode='r')
    diff=values.view(np.uint32)!=np.asarray(oracle[rows]).view(np.uint32)
    result.update(b190_rows=len(rows),b190_columns=len(names),b190_mismatch_by_column=diff.sum(axis=0).tolist(),
                  seconds=time.monotonic()-started,status='STOP' if diff.any() else 'PASS')
    np.save(out/'sample-B190.npy',values)
    result['sample_b190']=train.identity(out/'sample-B190.npy')
    dump(out,'validation.json',result)
    if diff.any():raise ValueError('STOP B190 bytes differ')
    print('PASS', {k:result[k] for k in ('base48_rows','recent20_rows','b190_rows','seconds')},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True)
    p.add_argument('--out',type=Path,default=OUTPUT);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--stock-repair',action='store_true')
    args=p.parse_args()
    allowed = STOCK_OUTPUT if args.stock_repair else OUTPUT
    if args.out.resolve()!=allowed or args.out.is_symlink():raise ValueError('STOP output namespace')
    if (args.out/'diagnosis.json').exists():raise ValueError('STOP validation output already exists; preserve evidence')
    args.out.mkdir(parents=True,exist_ok=True)
    validate(args.old,args.new,args.out,args.workers,stock_repair=args.stock_repair)


if __name__=='__main__': main()
