"""CPU-only current-vintage B190 rebuild and fixed reference/sanity fits.

Private generated evidence only; never changes frozen Step3 artifacts or Data.
Explicit stages permit resumption without treating partial arrays as complete.
"""
from __future__ import annotations
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import logging
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from tools import live_reference_features as live
from tools.step3 import PARAMS, SEEDS, h20_labels, sample_training, sha256, w60_eligible

SOURCE = Path('/home/frank/projects/MarketMamba')
F2 = SOURCE/'.artifacts/live-reference/f2-20261128-builder'
BUNDLE = SOURCE/'.artifacts/step3/bundle-72'
SHARED = Path('/home/frank/projects/p4-bundles/prepared/shared')
DEFAULT_ROOT = SOURCE/'.artifacts/live-reference'
PREVIOUS_F3 = DEFAULT_ROOT/'f3-20261129-builder'
NUMERIC_IMPLEMENTATION = ('tools/live_reference_features.py','tools/step3.py','tools/step3_runner.py',
    'V6/research_lab/c0plus.py','V6/experimental/v7_integrated_train.py',
    'V6/experimental/v7_integrated_data_quality.py','V6/experimental/v7_integrated_point_in_time.py',
    'V6/experimental/v7_corrected_e5_matrix.py','V6/marketmamba/data/feature_engineer.py')


def write_json(path, value):
    from tools.live_reference import atomic_json
    atomic_json(Path(path), value)


def identity(path):
    p=Path(path)
    return dict(path=str(p.absolute()),realpath=str(p.resolve()),bytes=p.stat().st_size,sha256=sha256(p))


def finite_number(value):
    return float(value) if value is not None and np.isfinite(value) else None


def finite_prediction_support(values):
    p=np.asarray(values)
    return bool(p.ndim==2 and p.shape[1]==3 and len(p)>0 and np.isfinite(p).all())


def source_commit():
    repo=Path(__file__).resolve().parents[1]
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    declared=os.environ.get('F3_SOURCE_COMMIT')
    if declared and declared!=actual:raise ValueError('STOP declared source commit differs from checkout')
    return actual


def snapshot(out):
    """Freeze CURRENT inputs; old F2 sources may only be reused if hashes agree."""
    from V6.experimental.v7_integrated_train import RAW_SOURCES
    if (out/'sources.json').exists():
        saved=json.loads((out/'sources.json').read_text())
        for r in saved['files']:
            if r.get('missing'):
                if (SOURCE/'Data/processed_v6'/RAW_SOURCES[r['name']]).exists():raise ValueError('STOP source set changed; new attempt required')
            elif sha256(r['source']['path'])!=r['snapshot']['sha256'] or sha256(r['snapshot']['path'])!=r['snapshot']['sha256']:
                raise ValueError('STOP source identity changed; new attempt required')
        print('snapshot verified existing immutable source set',flush=True);return
    dest=out/'source-snapshot';dest.mkdir(parents=True,exist_ok=True)
    records=[]
    for name, filename in RAW_SOURCES.items():
        src=SOURCE/'Data/processed_v6'/filename
        if not src.exists():
            records.append(dict(name=name,missing=True));continue
        digest=sha256(src);target=dest/filename
        if not target.exists():shutil.copyfile(src,target)
        if sha256(target)!=digest or sha256(src)!=digest:raise ValueError('STOP source changed '+filename)
        records.append(dict(name=name,source=identity(src),snapshot=identity(target)))
    for r in records:
        if not r.get('missing') and sha256(r['source']['path'])!=r['snapshot']['sha256']:
            raise ValueError('STOP source set changed during snapshot')
    extras={}
    bundle=json.loads((BUNDLE/'bundle.json').read_text())
    for name in ('membership','matrix_dates','matrix_ends','stock_index','source_4','cross_source_pairs'):
        r=bundle['files'][name]
        if sha256(r['path'])!=r['sha256']:raise ValueError('STOP frozen input '+name)
        extras[name]=identity(r['path'])
    write_json(out/'sources.json',dict(status='COMPLETE',files=records,frozen=extras,
               source_commit=source_commit(),data_root=str((SOURCE/'Data/processed_v6').resolve())))
    print('snapshot files',len(records),'complete',flush=True)


def prepare_axes(out):
    from tools.live_reference_calendar import classify_prices, frozen_comparison
    raw=out/'source-snapshot'
    prices=pd.read_parquet(raw/'prices_raw.parquet')
    prices['Date']=pd.to_datetime(prices.Date);prices['stock_id']=prices.stock_id.astype(str)
    if prices.duplicated(['Date','stock_id']).any():raise ValueError('STOP duplicate prices')
    prices,quarantine,lineage=classify_prices(prices,pd.read_parquet(raw/'macro_raw.parquet'))
    quarantine.to_parquet(out/'calendar_quarantine.parquet',index=False)
    lineage.to_parquet(out/'calendar_lineage.parquet',index=False)
    days=pd.DatetimeIndex(sorted(prices.Date.unique()))
    frozen=json.loads((out/'sources.json').read_text())['frozen']['matrix_dates']
    if sha256(frozen['path'])!=frozen['sha256']:raise ValueError('STOP frozen calendar identity')
    comparison=frozen_comparison(days,np.load(frozen['path'],mmap_mode='r'))
    write_json(out/'calendar_validation.json',dict(**comparison,frozen=identity(frozen['path']),
        rule='stock count >= 50% median of previous 20 accepted sessions; expanding warmup; first observed day seeds history',
        evidence_class='COVERAGE_CALENDAR_RESEARCH_ONLY_NOT_EXCHANGE_CERTIFIED',
        quarantine_rows=len(quarantine),quarantine=identity(out/'calendar_quarantine.parquet'),
        lineage=identity(out/'calendar_lineage.parquet'),implementation=identity(Path(__file__).with_name('live_reference_calendar.py'))))
    if comparison['status']!='PASS':raise ValueError('STOP calendar differs from frozen sessions; see calendar_validation.json')
    old_si=np.load(SHARED/'stock_idx.npy',mmap_mode='r');ids=np.load(SHARED/'stock_ids.npy',mmap_mode='r')
    unique,first=np.unique(old_si,return_index=True);codes=np.asarray(ids[first]).astype(str)
    if not np.array_equal(unique,np.arange(len(codes))) or not np.array_equal(codes,np.sort(codes)):raise ValueError('STOP stock axis')
    old_dates=np.load(SHARED/'dates.npy',mmap_mode='r').astype('datetime64[ns]')
    old_keys=pd.DataFrame({'Date':old_dates,'stock_id':codes[old_si]})
    last=pd.Timestamp(old_dates.max())
    tail=prices.loc[(prices.Date>last)&prices.stock_id.isin(codes),['Date','stock_id']]
    member=pd.concat([old_keys,tail],ignore_index=True).sort_values(['Date','stock_id']).reset_index(drop=True)
    member.to_parquet(out/'membership.parquet',index=False)
    np.save(out/'calendar.npy',days.to_numpy());np.save(out/'raw_calendar.npy',days.to_numpy());np.save(out/'codes.npy',codes)
    # Raw adjusted prices; exact original h20 validity policy and maturity.
    checked=live.numeric_prices(prices[prices.stock_id.isin(codes)],days)
    def panel(c):return checked.pivot(index='Date',columns='stock_id',values=c).reindex(index=days,columns=codes)
    labels=h20_labels(panel('Open').to_numpy(),panel('Close').to_numpy(),panel('observation_valid').eq(True).to_numpy())
    np.save(out/'label_panel.npy',labels)
    write_json(out/'axes.json',dict(status='COMPLETE',old_member_end=str(last.date()),latest=str(days[-1].date()),
        codes=len(codes),sessions=len(days),membership_rows=len(member),tail_rows=len(tail),
        extension='Frozen Step3 research code cohort, coverage-calendar accepted price keys after frozen end; helper quarantines invalid prices; W60 requires 60 consecutive member/valid observations. No new code admission or exchange lifecycle certification.',
        maturity_cutoff=str(days[-21].date()),membership=identity(out/'membership.parquet')))
    print('axes',len(member),len(codes),'latest',str(days[-1].date()),flush=True)


def replay_sources(out, codes):
    """Keep immutable raw snapshots intact; isolate rejected rows before helpers."""
    frames=live.load_sources(out/'source-snapshot',codes)
    days=pd.DatetimeIndex(np.load(out/'raw_calendar.npy'))
    frames['prices']=frames['prices'].loc[pd.to_datetime(frames['prices'].Date).isin(days)].copy()
    return frames


def verify_f3_prefix(out):
    """Certify the old raw prefix only; never reuse its contaminated tail."""
    previous=PREVIOUS_F3
    if not (previous/'matrix_complete.json').exists():return False
    old_sources=json.loads((previous/'sources.json').read_text())
    current=json.loads((out/'sources.json').read_text())
    def content(document):
        return {r['name']:None if r.get('missing') else r['snapshot']['sha256'] for r in document['files']}
    if content(old_sources)!=content(current):
        if (out/'f3_prefix_reuse.json').exists():raise ValueError('STOP F3 prefix source vintage changed after reuse')
        return False
    complete=json.loads((previous/'matrix_complete.json').read_text())
    if complete['status']!='COMPLETE' or sha256(previous/'sources.json')!=complete['sources']['sha256']:
        raise ValueError('STOP F3 prefix source seal')
    repo=Path(__file__).resolve().parents[1];checked=[]
    for relative in NUMERIC_IMPLEMENTATION:
        record=next(r for r in complete['implementation'] if r['path'].endswith('/'+relative))
        if sha256(repo/relative)!=record['sha256']:raise ValueError('STOP F3 prefix numeric implementation '+relative)
        checked.append(identity(repo/relative))
    old_axis=next(r for r in complete['files'] if Path(r['path']).name=='raw_calendar.npy')
    if sha256(previous/'raw_calendar.npy')!=old_axis['sha256']:raise ValueError('STOP F3 prefix calendar identity')
    audit=json.loads((out/'calendar_validation.json').read_text())
    if audit['status']!='PASS' or audit['difference_days']!=0:raise ValueError('STOP F3 prefix calendar gate')
    cutoff=pd.Timestamp(audit['last']);old_days=np.load(previous/'raw_calendar.npy');new_days=np.load(out/'raw_calendar.npy')
    if not np.array_equal(old_days[old_days<=cutoff.to_datetime64()],new_days[new_days<=cutoff.to_datetime64()]):
        raise ValueError('STOP F3 prefix calendar mismatch')
    proof=dict(status='EXACT_SOURCES_HELPERS_AND_PREFIX_CALENDAR',cutoff=str(cutoff.date()),
        previous=str(previous),sources=identity(previous/'sources.json'),matrix=identity(previous/'matrix_complete.json'),
        replay=identity(previous/'replay_complete.json'),calendar_validation=identity(out/'calendar_validation.json'),
        implementation=checked)
    write_json(out/'f3_prefix_reuse.json',proof)
    return True


def f3_prefix(out, begin, codes):
    proof=json.loads((out/'f3_prefix_reuse.json').read_text())
    if sha256(proof['replay']['path'])!=proof['replay']['sha256']:raise ValueError('STOP F3 prefix replay seal')
    records=json.loads(Path(proof['replay']['path']).read_text())['batches']
    record=next(r for r in records if Path(r['path']).stem==f'{begin:04d}')
    if sha256(record['path'])!=record['sha256']:raise ValueError('STOP F3 prefix batch marker')
    marker=json.loads(Path(record['path']).read_text());payload=marker['file']
    if marker['source_identity']!=proof['sources']['sha256'] or sha256(payload['path'])!=payload['sha256']:
        raise ValueError('STOP F3 prefix payload identity')
    frame=pd.read_parquet(payload['path']);frame['Date']=pd.to_datetime(frame.Date).astype('datetime64[ns]')
    frame=frame.loc[frame.Date<=pd.Timestamp(proof['cutoff'])].reset_index(drop=True)
    member=pd.read_parquet(out/'membership.parquet',filters=[('stock_id','in',list(codes)),('Date','<=',pd.Timestamp(proof['cutoff']))])
    member['Date']=pd.to_datetime(member.Date).astype('datetime64[ns]')
    if not frame[['Date','stock_id']].equals(member[['Date','stock_id']].reset_index(drop=True)):
        raise ValueError('STOP F3 prefix membership mismatch')
    return frame,dict(marker=record,payload=payload,cutoff=proof['cutoff'])


def replay_worker(out_string, begin, count=32):
    """Persist a complete stock batch; interrupted batches never become inputs."""
    out=Path(out_string);logging.disable(logging.CRITICAL);started=time.monotonic()
    from tools.live_reference import atomic_json
    codes=np.load(out/'codes.npy')[begin:begin+count]
    days=np.load(out/('raw_calendar.npy' if (out/'raw_calendar.npy').exists() else 'calendar.npy'))
    directory=out/'batches';directory.mkdir(exist_ok=True)
    target=directory/f'{begin:04d}.parquet';marker=target.with_suffix('.json')
    request=sha256(out/'sources.json')
    if (out/'incremental_plan.json').exists():
        from tools import live_reference_incremental as inc
        proof=json.loads((out/'incremental_plan.json').read_text())
        inc.verify_record(proof['sources']);inc.verify_record(proof['implementation'])
        for record in proof['inputs']:inc.verify_record(record)
        plan_identity=sha256(out/'incremental_plan.json')
        if marker.exists():
            m=json.loads(marker.read_text())
            if (m['source_identity']!=request or m.get('incremental_identity')!=plan_identity
                    or m.get('status')!='COMPLETE' or m.get('codes')!=list(map(str,codes))
                    or m.get('begin')!=begin or sha256(target)!=m['file']['sha256']):
                raise ValueError('STOP incremental batch identity')
            return begin,m['rows'],0.
        reasons={str(c):proof['reasons'][str(c)] for c in codes}
        tail=[str(c) for c in codes if not reasons[str(c)]]
        prefix=inc.prefix_for(proof,tail) if tail else pd.DataFrame(columns=['Date','stock_id']+live.feature_names()[:48])
        member=pd.read_parquet(out/'membership.parquet',filters=[('stock_id','in',list(codes))])
        result=inc.rebuild(replay_sources(out,codes),days,member,prefix,proof['cutoff'],reasons,
                           required_from=proof.get('required_from'),
                           stock_required_from={str(c):proof.get('stock_required_from',{}).get(str(c))
                               for c in codes if proof.get('stock_required_from',{}).get(str(c))})
        tail=[str(c) for c in codes if not reasons[str(c)]]
        tmp=target.with_suffix('.partial');result.to_parquet(tmp,index=False)
        with tmp.open('rb') as stream:os.fsync(stream.fileno())
        os.replace(tmp,target)
        atomic_json(marker,dict(status='COMPLETE',source_identity=request,incremental_identity=plan_identity,reasons=reasons,
                    begin=begin,codes=list(map(str,codes)),
                    file=identity(target),rows=len(result),seconds=time.monotonic()-started,
                    tail_stocks=len(tail),full_stocks=len(codes)-len(tail)))
        return begin,len(result),round(time.monotonic()-started,1)
    if marker.exists():
        m=json.loads(marker.read_text())
        if m['source_identity']!=request or sha256(target)!=m['file']['sha256']:raise ValueError('STOP batch identity')
        return begin,m['rows'],0.
    # Reuse sealed same-vintage raw prefixes only. F3 is restricted to the
    # unchanged frozen calendar; F2 remains a verified fallback. Never use
    # partial/context arrays. Tail replay retains full intersecting segments.
    reuse=None
    old_inventory=json.loads((F2/'reusable_batches.json').read_text())
    record=next((r for r in old_inventory['batches'] if r['start']==begin and r['stocks']==len(codes)),None)
    if (out/'f3_prefix_reuse.json').exists():
        reuse,record=f3_prefix(out,begin,codes)
    elif record is not None:
        current=json.loads((out/'sources.json').read_text())['files']
        old={Path(r['path']).name:r['sha256'] for r in json.loads((F2/'source_snapshot.json').read_text())['files']}
        same=all(r.get('missing') or old.get(Path(r['snapshot']['path']).name)==r['snapshot']['sha256'] for r in current)
        if same:
            from tools.live_reference_f2_audit import raw_batch_identity
            old_si=np.load(SHARED/'stock_idx.npy',mmap_mode='r');old_dates=np.load(SHARED/'dates.npy',mmap_mode='r')
            loc=np.flatnonzero((old_si>=begin)&(old_si<begin+len(codes)))
            oldx=np.asarray(np.load(F2/'recomputed_base48.npy',mmap_mode='r')[loc])
            oldm=np.asarray(np.load(F2/'base_observed.npy',mmap_mode='r')[loc])
            checked=raw_batch_identity(oldx,oldm)
            if any(checked[k]!=record[k] for k in checked):raise ValueError('STOP F2 reused batch payload identity')
            all_codes=np.load(out/'codes.npy')
            reuse=pd.DataFrame(oldx,columns=live.feature_names()[:48]);reuse.insert(0,'stock_id',all_codes[old_si[loc]])
            reuse.insert(0,'Date',pd.to_datetime(old_dates[loc]));del oldx,oldm
    frames=replay_sources(out,codes)
    required_from=None if reuse is None else pd.Timestamp(reuse.Date.max())+pd.Timedelta(days=1)
    base=live.replay_base(frames,days,days[-1],required_from=required_from)
    member=pd.read_parquet(out/'membership.parquet',filters=[('stock_id','in',list(codes))]).rename(columns={'Date':'session'})
    mat=live.materialize_base(base,member)
    result=pd.DataFrame(mat['X'],columns=live.feature_names()[:48])
    result.insert(0,'stock_id',mat['stock_ids']);result.insert(0,'Date',pd.to_datetime(mat['dates']))
    if reuse is not None:
        result=pd.concat([reuse,result],ignore_index=True).sort_values(['Date','stock_id']).reset_index(drop=True)
    tmp=target.with_suffix('.partial');result.to_parquet(tmp,index=False);os.replace(tmp,target)
    atomic_json(marker,dict(status='COMPLETE',source_identity=request,file=identity(target),rows=len(result),seconds=time.monotonic()-started,
                           f2_reuse=record if reuse is not None and not (out/'f3_prefix_reuse.json').exists() else None,
                           f3_reuse=record if reuse is not None and (out/'f3_prefix_reuse.json').exists() else None))
    return begin,len(result),round(time.monotonic()-started,1)


def replay(out, workers, previous=None):
    started=time.monotonic()
    if previous is not None:
        from tools import live_reference_incremental as inc
        inc.prepare_plan(out,previous)
    elif not (out/'incremental_plan.json').exists():
        verify_f3_prefix(out)
    codes=np.load(out/'codes.npy')
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(replay_worker,str(out),b) for b in range(0,len(codes),32)]
        for n,f in enumerate(as_completed(futures),1):
            begin,rows,seconds=f.result()
            elapsed=time.monotonic()-started;estimate=elapsed*len(futures)/n
            print('replay timing elapsed_seconds',round(elapsed,1),'estimated_total_seconds',round(estimate,1),
                  'OVER_15_MIN' if estimate>900 else 'WITHIN_ESTIMATE',flush=True)
            print('replay',n,'/',len(futures),'begin',begin,'rows',rows,'seconds',seconds,flush=True)
    print('stage replay seconds',round(time.monotonic()-started,3),flush=True)
    markers=[out/'batches'/f'{b:04d}.json' for b in range(0,len(codes),32)]
    write_json(out/'replay_complete.json',dict(status='COMPLETE',batches=[identity(p) for p in markers]))


def recent_worker(out_string, begin):
    """Independent raw-helper replay of 21 sessions, full segment warmup kept."""
    logging.disable(logging.CRITICAL);out=Path(out_string);started=time.monotonic()
    codes=np.load(out/'codes.npy')[begin:begin+32]
    days=np.load(out/('raw_calendar.npy' if (out/'raw_calendar.npy').exists() else 'calendar.npy'))
    first=pd.Timestamp(days[-21]);folder=out/'recent-batches';folder.mkdir(exist_ok=True)
    path=folder/f'{begin:04d}.parquet';marker=path.with_suffix('.json');request=sha256(out/'sources.json')
    if marker.exists():
        m=json.loads(marker.read_text())
        if m['source_identity']!=request or sha256(path)!=m['file']['sha256']:raise ValueError('STOP recent batch identity')
        return begin,m['rows'],0.
    frames=replay_sources(out,codes)
    base=live.replay_base(frames,days,days[-1],required_from=first)
    member=pd.read_parquet(out/'membership.parquet',filters=[('stock_id','in',list(codes)),('Date','>=',first)])
    mat=live.materialize_base(base,member.rename(columns={'Date':'session'}))
    frame=pd.DataFrame(mat['X'],columns=live.feature_names()[:48])
    frame.insert(0,'stock_id',mat['stock_ids']);frame.insert(0,'Date',pd.to_datetime(mat['dates']))
    tmp=path.with_suffix('.partial');frame.to_parquet(tmp,index=False);os.replace(tmp,path)
    write_json(marker,dict(status='COMPLETE',source_identity=request,first=str(first.date()),rows=len(frame),file=identity(path)))
    return begin,len(frame),round(time.monotonic()-started,1)


def replay_recent(out,workers):
    codes=np.load(out/'codes.npy')
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(recent_worker,str(out),b) for b in range(0,len(codes),32)]
        for n,f in enumerate(as_completed(futures),1):print('recent replay',n,'/61',f.result(),flush=True)
    write_json(out/'recent_replay_complete.json',dict(status='COMPLETE',batches=[identity(out/'recent-batches'/f'{b:04d}.json') for b in range(0,len(codes),32)]))


def load_data(out):
    return SimpleNamespace(X=np.load(out/'base48.npy',mmap_mode='r'),date_idx=np.load(out/'date_idx.npy'),
        stock_idx=np.load(out/'stock_idx.npy'),ends=np.arange(len(np.load(out/'calendar.npy'))),
        n_stocks=len(np.load(out/'codes.npy')),feature_names=live.feature_names()[:48])


def matrix(out):
    from tools.step3_prepare import admitted_events
    if (out/'matrix_complete.json').exists():
        saved=json.loads((out/'matrix_complete.json').read_text())
        if saved['status']!='COMPLETE' or sha256(out/'sources.json')!=saved['sources']['sha256']:
            raise ValueError('STOP sealed matrix source identity')
        for r in saved['files']:
            if sha256(r['path'])!=r['sha256']:raise ValueError('STOP sealed matrix file identity')
        print('matrix verified existing immutable',saved['shape'],flush=True);return
    if not (out/'replay_complete.json').exists():raise ValueError('STOP incomplete replay')
    if (out/'incremental_plan.json').exists():
        from tools import live_reference_incremental as inc
        for record in json.loads((out/'incremental_plan.json').read_text())['inputs']:inc.verify_record(record)
    # Independent implementation identity gate for the reused F2 prefix. The
    # approved gate edits do not alter replay/materialization numeric bodies.
    repo=Path(__file__).resolve().parents[1]
    previous=json.loads((F2/'manifest.json').read_text())['code'];checked=[]
    for r in previous:
        relative=r['path'].split('/builder_live_f2/')[-1]
        if relative.startswith('V6/') or relative=='tools/step3.py':
            if sha256(repo/relative)!=r['sha256']:raise ValueError('STOP F2 helper implementation changed '+relative)
            checked.append(identity(repo/relative))
    adapter_ref=next(r for r in previous if r['path'].endswith('tools/live_reference_features.py'))
    adapter_git_ref='51ddaa5f8237b210ca60d1da6b42bc9bf4ffa354:tools/live_reference_features.py'
    old_adapter=subprocess.check_output(['git','show',adapter_git_ref],cwd=repo)
    import hashlib
    if hashlib.sha256(old_adapter).hexdigest()!=adapter_ref['sha256']:raise ValueError('STOP F2 adapter baseline identity')
    def bodies(source):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
    old,new=bodies(old_adapter),bodies((repo/'tools/live_reference_features.py').read_text())
    for name in ('replay_base','materialize_base','numeric_prices','clip_sources'):
        if old[name]!=new[name]:raise ValueError('STOP reused raw replay function changed '+name)
    write_json(out/'f2_reuse_implementation.json',dict(status='EXACT_HELPERS_AND_RAW_REPLAY_AST',helpers=checked,
               adapter_baseline=adapter_ref,adapter_git_ref=adapter_git_ref,unchanged_functions=['replay_base','materialize_base','numeric_prices','clip_sources']))
    records=json.loads((out/'replay_complete.json').read_text())['batches']
    pieces=[]
    for r in records:
        if sha256(r['path'])!=r['sha256']:raise ValueError('STOP marker hash')
        m=json.loads(Path(r['path']).read_text());p=m['file']
        if m.get('status')!='COMPLETE' or m['source_identity']!=sha256(out/'sources.json') or sha256(p['path'])!=p['sha256']:raise ValueError('STOP batch hash')
        if (out/'incremental_plan.json').exists() and m.get('incremental_identity')!=sha256(out/'incremental_plan.json'):
            raise ValueError('STOP incremental matrix batch plan')
        pieces.append(pd.read_parquet(p['path']))
    base=pd.concat(pieces,ignore_index=True).sort_values(['Date','stock_id']).reset_index(drop=True);del pieces;gc.collect()
    if base.duplicated(['Date','stock_id']).any():raise ValueError('STOP duplicate base')
    days=pd.DatetimeIndex(np.load(out/('raw_calendar.npy' if (out/'raw_calendar.npy').exists() else 'calendar.npy')));codes=np.load(out/'codes.npy')
    # c0plus session axis is the matrix's OBSERVED sessions, not union raw dates.
    observed=pd.DatetimeIndex(sorted(base.Date.unique()))
    from V6.experimental.v7_corrected_e5_matrix import _atomic_numpy
    if not (out/'raw_calendar.npy').exists():_atomic_numpy(out/'raw_calendar.npy',days.to_numpy())
    _atomic_numpy(out/'calendar.npy',observed.to_numpy())
    di=observed.get_indexer(base.Date);si=np.searchsorted(codes,base.stock_id)
    x=live.lag_us_features(base[live.feature_names()[:48]].to_numpy(np.float32),di,observed)
    np.save(out/'base48.npy',x);np.save(out/'date_idx.npy',di);np.save(out/'stock_idx.npy',si)
    base[['Date','stock_id']].to_parquet(out/'keys.parquet',index=False)
    rawdays=days;labels=np.load(out/'label_panel.npy',mmap_mode='r')[rawdays.get_indexer(base.Date),si]
    np.save(out/'labels.npy',labels)
    present=np.zeros((len(observed),len(codes)),bool);present[di,si]=True
    eligible=w60_eligible(present)[di,si];np.save(out/'eligible.npy',eligible)
    sources=json.loads((out/'sources.json').read_text())['frozen']
    events=admitted_events(pd.read_parquet(sources['source_4']['path']),pd.read_parquet(sources['cross_source_pairs']['path']))
    events.to_parquet(out/'admitted_events.parquet',index=False)
    monthly,ev,meta=live.align_monthly(events,rawdays,base.Date,base.stock_id)
    np.save(out/'monthly.npy',monthly);write_json(out/'monthly_reasons.json',meta)
    del base,x,monthly;gc.collect()
    data=load_data(out);monthly=np.load(out/'monthly.npy',mmap_mode='r')
    # Column blocks avoid a 7-million x 190 heap allocation. Calls are original
    # build_arms; every output is float32 with the original NaN semantics.
    path=out/'B190.npy';target=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(di),190))
    for start in range(0,len(di),1_000_000):
        rows=np.arange(start,min(start+1_000_000,len(di)))
        _,values,names=__import__('tools.step3_runner',fromlist=['build_arms']).build_arms(data,rows,monthly)
        target[rows]=values;target.flush();print('matrix rows',int(rows[-1])+1,'/',len(di),flush=True)
    implementation=[identity(repo/p) for p in ('tools/live_reference_features.py','tools/step3.py','tools/step3_runner.py',
        'V6/research_lab/c0plus.py','V6/experimental/v7_integrated_train.py','V6/experimental/v7_integrated_data_quality.py',
        'V6/experimental/v7_integrated_point_in_time.py','V6/experimental/v7_corrected_e5_matrix.py','V6/marketmamba/data/feature_engineer.py')]
    write_json(out/'matrix_complete.json',dict(status='COMPLETE',shape=list(target.shape),feature_order=names,implementation=implementation+[identity(repo/'tools/live_reference_incremental.py')],
         sources=identity(out/'sources.json'),files=[identity(out/p) for p in ('B190.npy','base48.npy','labels.npy','keys.parquet','eligible.npy','calendar.npy','raw_calendar.npy','codes.npy','date_idx.npy','stock_idx.npy','monthly.npy','membership.parquet','axes.json','calendar_validation.json','calendar_lineage.parquet','calendar_quarantine.parquet')]
         +[identity(out/'replay_complete.json')]
         +([identity(out/'incremental_plan.json')] if (out/'incremental_plan.json').exists() else [])
         +([identity(out/'f3_prefix_reuse.json')] if (out/'f3_prefix_reuse.json').exists() else [])))


def fit(out, root):
    import importlib.metadata
    import lightgbm as lgb
    from tools.live_reference import rank_scores
    complete=json.loads((out/'matrix_complete.json').read_text())
    for r in complete['files']:
        if sha256(r['path'])!=r['sha256']:raise ValueError('STOP matrix identity')
    x=np.load(out/'B190.npy',mmap_mode='r');y=np.load(out/'labels.npy');di=np.load(out/'date_idx.npy');si=np.load(out/'stock_idx.npy')
    days=np.load(out/'calendar.npy');rawdays=np.load(out/'raw_calendar.npy');eligible=np.load(out/'eligible.npy')
    dates=days[di];mature_cut=rawdays[-21]
    summary={}
    for kind,cut in [('reference',mature_cut),('sanity',np.datetime64('2025-12-01'))]:
        # Sanity training labels must have become known BY the cutoff; merely
        # restricting t would leak December 2025 outcomes into its model.
        cutoff_pos=len(rawdays)-1 if kind=='reference' else np.searchsorted(rawdays,cut,side='right')-1
        tpos=np.searchsorted(rawdays,dates)
        tr=np.flatnonzero((dates>=np.datetime64('2013-01-01'))&(dates<=cut)&(tpos+20<=cutoff_pos)&np.isfinite(y))
        ev=np.flatnonzero((dates>=np.datetime64('2026-01-01'))&(dates<=mature_cut)&eligible&np.isfinite(y))
        latest=np.flatnonzero((di==len(days)-1)&eligible)
        predictions=[];latest_predictions=[];models=[]
        for seed in SEEDS:
            rows,target=sample_training(tr,y,di,seed)
            model_id=f'b190-{kind}-{str(pd.Timestamp(cut).date())}-s{seed}-{sha256(out/"matrix_complete.json")[:12]}'
            dest=root/'models'/model_id;dest.mkdir(parents=True,exist_ok=True)
            if (dest/'manifest.json').exists():
                m=json.loads((dest/'manifest.json').read_text())
                if m['matrix_manifest']['sha256']!=sha256(out/'matrix_complete.json') or m['model']['sha256']!=sha256(dest/'model.txt'):raise ValueError('STOP model identity')
                booster=lgb.Booster(model_file=str(dest/'model.txt'))
            else:
                began=time.monotonic();reg=lgb.LGBMRegressor(**PARAMS,random_state=seed).fit(np.asarray(x[rows]),target)
                booster=reg.booster_;booster.save_model(str(dest/'model.txt'))
                np.save(dest/'sample.npy',rows);np.save(dest/'target.npy',target)
                m=dict(model_id=model_id,status='RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED',seed=seed,
                    cutoff=str(pd.Timestamp(cut).date()),last_training_signal=str(pd.Timestamp(dates[tr[-1]]).date()),
                    eligible_training_rows=len(tr),sample_rows=len(rows),feature_order=live.feature_names(),params={**PARAMS,'random_state':seed},
                    formula='adjusted close(t+20)/adjusted open(t+1)-1; contiguous valid 21-session support',
                    price_basis='Existing processed_v6 prices_raw: yfinance auto_adjust preferred; exchange/FinMind fallbacks may mix unadjusted prices. Per-row adjusted certification UNKNOWN; reference diagnostic labels only.',
                    target='original Step3 per-session centered percentile rank BEFORE seed sampling',
                    matrix_manifest=identity(out/'matrix_complete.json'),source_data=identity(out/'sources.json'),
                    model=identity(dest/'model.txt'),actual_trees=booster.num_trees(),sample=identity(dest/'sample.npy'),target_file=identity(dest/'target.npy'),
                    environment=dict(python=platform.python_version(),packages={p:importlib.metadata.version(p) for p in ('numpy','pandas','lightgbm','pyarrow')}),
                    source_commit=source_commit(),training_driver=identity(__file__),
                    decision=identity(Path(__file__).resolve().parents[1]/'tasks/decision-live-reference-20261128.md'),seconds=time.monotonic()-began)
                write_json(dest/'manifest.json',m)
            predictions.append(booster.predict(x[ev],num_threads=4));latest_predictions.append(booster.predict(x[latest],num_threads=4));models.append(model_id)
            print('fit',kind,seed,'sample',len(rows),'eval',len(ev),'latest',len(latest),flush=True)
        np.save(out/f'{kind}_eval_rows.npy',ev);np.save(out/f'{kind}_predictions.npy',np.column_stack(predictions))
        np.save(out/f'{kind}_latest_predictions.npy',np.column_stack(latest_predictions))
        summary[kind]=dict(models=models,training_rows=len(tr),sample_rows=min(len(tr),500000),last_signal=str(pd.Timestamp(dates[tr[-1]]).date()),eval_rows=len(ev),latest_rows=len(latest),latest_finite=finite_prediction_support(np.column_stack(latest_predictions)))
    write_json(out/'fit_complete.json',summary)
    name_source=SOURCE/'Data/processed_v6/stock_info.parquet'
    if name_source.exists():
        target=out/'source-snapshot/stock_info.parquet'
        shutil.copyfile(name_source,target)
        if sha256(name_source)!=sha256(target):raise ValueError('STOP name source changed')
        write_json(out/'names_identity.json',dict(source=identity(name_source),snapshot=identity(target)))
    write_json(root/'reference_model.json',dict(model_ids=summary['reference']['models'],matrix_dir=str(out),feature_order=live.feature_names(),
        engineering_validation='PENDING',evidence_class='REFERENCE_ONLY_CURRENT_VINTAGE_NOT_PIT_CERTIFIED'))


def session_keys_equal(left, right):
    """Compare ordered keys exactly, independent of Parquet datetime precision."""
    return (np.array_equal(pd.to_datetime(left.Date).to_numpy(dtype='datetime64[ns]'),
                           pd.to_datetime(right.Date).to_numpy(dtype='datetime64[ns]'))
            and np.array_equal(left.stock_id.to_numpy(),right.stock_id.to_numpy()))


def acceptance(out):
    from scipy.stats import rankdata
    from tools.step3_evaluation import _spearman
    from tools.live_reference import rank_scores
    data=load_data(out);di=data.date_idx;si=data.stock_idx
    days=pd.DatetimeIndex(np.load(out/'calendar.npy'));codes=np.load(out/'codes.npy')
    keys=pd.read_parquet(out/'keys.parquet');selected=np.flatnonzero(di>=len(days)-20)
    # Independently replayed latest raw sessions replace the hash-verified
    # historical prefix. All 190 outputs then go through the daily adapter.
    if not (out/'recent_replay_complete.json').exists():raise ValueError('STOP independent recent raw replay incomplete')
    frames=[]
    for p in sorted((out/'batches').glob('*.parquet')):frames.append(pd.read_parquet(p))
    base=pd.concat(frames,ignore_index=True).sort_values(['Date','stock_id']).reset_index(drop=True);del frames
    if not session_keys_equal(keys,base[['Date','stock_id']]):raise ValueError('STOP independent adapter row alignment')
    unlagged=base[live.feature_names()[:48]].to_numpy(np.float32,copy=True)
    recent_records=json.loads((out/'recent_replay_complete.json').read_text())['batches'];recent_frames=[]
    for r in recent_records:
        if sha256(r['path'])!=r['sha256']:raise ValueError('STOP independent recent marker hash')
        m=json.loads(Path(r['path']).read_text());p=m['file']
        if m['source_identity']!=sha256(out/'sources.json') or sha256(p['path'])!=p['sha256']:raise ValueError('STOP independent recent payload hash')
        recent_frames.append(pd.read_parquet(p['path']))
    recent=pd.concat(recent_frames,ignore_index=True).sort_values(['Date','stock_id']).reset_index(drop=True)
    first=pd.Timestamp(np.load(out/'raw_calendar.npy')[-21]);recent_rows=np.flatnonzero(base.Date>=first)
    if not session_keys_equal(base.loc[recent_rows,['Date','stock_id']],recent[['Date','stock_id']]):
        raise ValueError('STOP independent recent raw key coverage')
    fresh=recent[live.feature_names()[:48]].to_numpy(np.float32)
    raw_difference=int((fresh.view(np.uint32)!=unlagged[recent_rows].view(np.uint32)).sum())
    unlagged[recent_rows]=fresh
    del recent,recent_frames,fresh
    x=live.lag_us_features(unlagged,di,days)
    from tools.step3_prepare import admitted_events
    frozen=json.loads((out/'sources.json').read_text())['frozen']
    events=admitted_events(pd.read_parquet(frozen['source_4']['path']),pd.read_parquet(frozen['cross_source_pairs']['path']))
    monthly,_,_=live.align_monthly(events,np.load(out/'raw_calendar.npy'),base.Date,base.stock_id)
    rebuilt,names=live.build_matrix(x,di,si,days,codes,selected,monthly)
    original=np.load(out/'B190.npy',mmap_mode='r')[selected]
    mismatch=(rebuilt.view(np.uint32)!=original.view(np.uint32)).sum(axis=0)
    pd.DataFrame({'feature':names,'bitwise_mismatch':mismatch}).to_csv(out/'acceptance_columns.csv',index=False)
    np.save(out/'acceptance_rows.npy',selected)
    write_json(out/'consistency.json',dict(status='PASS' if not mismatch.any() and raw_difference==0 else 'STOP',sessions=20,rows=len(selected),columns=190,
        bitwise_mismatch=int(mismatch.sum()),raw_base48_bitwise_mismatch=raw_difference,independent_raw_sessions=21,
        per_column=identity(out/'acceptance_columns.csv'),
        limitation='Latest 21 sessions independently replayed from raw, full per-segment helper warmup retained. Earlier same-vintage hash-verified raw prefix reused for exact rolling cumsum support. Original primitives reused by design.'))
    del base,x,unlagged,monthly,rebuilt,original;gc.collect()
    # OOT sanity only; reference model is deliberately never evaluated in-sample.
    ev=np.load(out/'sanity_eval_rows.npy');pred=np.load(out/'sanity_predictions.npy');labels=np.load(out/'labels.npy')[ev]
    ev_di=di[ev];new=[]
    mature_cut=np.load(out/'raw_calendar.npy')[-21]
    for t in np.flatnonzero((days>=pd.Timestamp('2026-01-01'))&(days<=pd.Timestamp(mature_cut))):
        loc=np.flatnonzero(ev_di==t)
        if len(loc)>=20:
            score=np.mean([rankdata(pred[loc,j],method='average')/len(loc) for j in range(3)],axis=0)
            ic=_spearman(score,labels[loc])
        else:ic=np.nan
        new.append(dict(session=str(days[t].date()),ic_new=finite_number(ic),names=len(loc)))
    current=pd.DataFrame(new)
    evaluation=SOURCE/'.artifacts/step3/evaluation'
    baseline_manifest=json.loads((evaluation/'manifest.json').read_text())
    if sha256(evaluation/'daily_ic.csv')!=baseline_manifest['outputs']['daily_ic.csv']['sha256']:
        raise ValueError('STOP original daily IC identity')
    original_ic=pd.read_csv(evaluation/'daily_ic.csv')
    original_ic=original_ic[original_ic.session.str.startswith('2026')][['session','ic_b']]
    paired=current.merge(original_ic,on='session',how='inner').dropna(subset=['ic_new','ic_b'])
    full=current.merge(original_ic,on='session',how='outer').sort_values('session')
    full.to_csv(out/'sanity_daily_ic.csv',index=False)
    difference=float((paired.ic_new-paired.ic_b).mean()) if len(paired) else None
    write_json(out/'sanity.json',dict(status='INVESTIGATE' if difference is None or abs(difference)>.02 else 'PASS_MAGNITUDE_ONLY',
        cutoff='2025-12-01',maturity='t+20 <= 2025-12-01 at training; 2026 evaluation labels mature at source latest',
        evaluation_first=str(current.session.min()),evaluation_last=str(current.session.max()),new_valid_days=int(current.ic_new.notna().sum()),
        new_mean_ic=finite_number(current.ic_new.dropna().mean()),original_valid_days=int(original_ic.ic_b.notna().sum()),
        paired_days=len(paired),paired_new_ic=float(paired.ic_new.mean()) if len(paired) else None,
        paired_original_ic=float(paired.ic_b.mean()) if len(paired) else None,paired_difference=difference,threshold=.02,
        source_baseline=identity(SOURCE/'.artifacts/step3/evaluation/daily_ic.csv'),daily=identity(out/'sanity_daily_ic.csv'),
        limitations=['New labels, coverage and source vintage differ. Same-session IC paired; same-key support attribution required if gap >0.02.',
                    'Frozen research universe is exposed and survivor-biased; this is sanity magnitude, not confirmatory or trading evidence.']))
    if difference is None or abs(difference)>.02:
        sanity_attribution(out)
    fit_summary=json.loads((out/'fit_complete.json').read_text())
    latest=np.load(out/'reference_latest_predictions.npy');r=np.flatnonzero((di==len(days)-1)&np.load(out/'eligible.npy'))
    import lightgbm as lgb
    models=[lgb.Booster(model_file=str(out.parent/'models'/mid/'model.txt')) for mid in fit_summary['reference']['models']]
    all_x=np.load(out/'B190.npy',mmap_mode='r')
    probe=np.load(out/'reference_eval_rows.npy')[-1000:]
    cached=np.load(out/'reference_predictions.npy')[-1000:]
    reloaded=np.column_stack([m.predict(all_x[probe],num_threads=4) for m in models])
    reload_difference=float(np.max(np.abs(reloaded-cached)))
    if reload_difference!=0:raise ValueError('STOP saved model round-trip prediction mismatch')
    diagnostic_rows=np.flatnonzero(di==len(days)-1)
    diagnostic=np.column_stack([m.predict(all_x[diagnostic_rows],num_threads=4) for m in models])
    ranked=rank_scores(codes[si[diagnostic_rows]],diagnostic)
    ranked['w60_eligible']=np.load(out/'eligible.npy')[diagnostic_rows]
    ranked.to_parquet(out/'latest_diagnostic_scores.parquet',index=False)
    latest_prices=pd.read_parquet(out/'source-snapshot/prices_raw.parquet',columns=['Date','stock_id'])
    latest_prices=latest_prices[pd.to_datetime(latest_prices.Date).eq(days[-1])]
    cohort_prices=int(latest_prices.stock_id.astype(str).isin(codes).sum());valid_rows=int((di==len(days)-1).sum())
    supported=finite_prediction_support(latest)
    counts=np.bincount(di,minlength=len(days))
    sparse=[{'session':str(days[t].date()),'rows':int(counts[t])} for t in range(max(0,len(days)-75),len(days)) if counts[t]<1000]
    write_json(out/'latest_coverage.json',dict(status='PASS' if supported else 'BLOCKED',as_of=str(days[-1].date()),rows=len(r),finite=supported,
        diagnostic_rows=len(ranked),diagnostic_finite=finite_prediction_support(diagnostic),diagnostic_evidence='ALL_MATRIX_ROWS_DIAGNOSTIC_NOT_FOR_SERVING',tail_sparse_days_diagnostic_only=sparse,
        raw_price_rows=len(latest_prices),current_cohort_price_rows=cohort_prices,valid_cohort_matrix_rows=valid_rows,
        outside_frozen_cohort=len(latest_prices)-cohort_prices,quarantined_or_missing_rows=cohort_prices-valid_rows,w60_excluded_rows=valid_rows-len(r),
        frozen_codes=len(codes),w60_rows=len(r),model_ids=fit_summary['reference']['models'],saved_model_roundtrip_max_abs_difference=reload_difference,
        note='Coverage calendar is separately validated in calendar_validation.json. Sparse matrix-day counts are diagnostic only and never relax W60. Zero W60 support fails closed. Numeric ineligible scores never enter daily/public outputs. Round-trip uses fixed final 1000 stored evaluation rows, not predictive validation.'))
    if mismatch.any() or raw_difference:raise ValueError('STOP independent adapter bitwise mismatch')
    pointer=out.parent/'reference_model.json';profile=json.loads(pointer.read_text())
    profile['engineering_validation']='COMPLETE' if supported else 'BLOCKED'
    profile['blockers']=[] if supported else ['NO_W60_ELIGIBLE_LATEST_ROWS_CALENDAR_REQUIRES_QUALIFIED_REPAIR']
    profile['acceptance']=[identity(out/name) for name in ('consistency.json','sanity.json','latest_coverage.json')]
    write_json(pointer,profile)
    print('acceptance bitwise',int(mismatch.sum()),'rows',len(selected),'sanity paired days',len(paired),'IC gap',difference,'latest',len(ranked),flush=True)
    if not supported:raise SystemExit(2)


def sanity_attribution(out):
    """Separate support/target vintage from feature/model changes, no new fits."""
    import lightgbm as lgb
    from scipy.stats import rankdata
    from tools.step3_evaluation import _spearman
    summary=json.loads((out/'fit_complete.json').read_text())
    days=pd.DatetimeIndex(np.load(out/'calendar.npy'));di=np.load(out/'date_idx.npy');si=np.load(out/'stock_idx.npy')
    n=len(np.load(out/'codes.npy'));encoded=di.astype(np.int64)*n+si
    bundle=json.loads((BUNDLE/'bundle.json').read_text())
    for role in ('keys_2026','eval_labels_2026','eval_2026_B'):
        r=bundle['files'][role]
        if sha256(r['path'])!=r['sha256']:raise ValueError('STOP original evaluation identity '+role)
    report=json.loads((Path(__file__).resolve().parents[1]/'reports/step3_results_20261126.json').read_text())
    oldkeys=np.load(BUNDLE/'keys_2026.npy');oldy=np.load(BUNDLE/'eval_labels_2026.npy')
    ends=np.load(SHARED/'end_indices.npy');olddays=pd.DatetimeIndex(np.load(SHARED/'dates.npy',mmap_mode='r')[ends-1])
    translated=days.get_indexer(olddays[oldkeys[:,0]])*n+oldkeys[:,1]
    loc=np.searchsorted(encoded,translated);have=loc<len(encoded);have[have] &= encoded[loc[have]]==translated[have]
    pos=np.flatnonzero(have);rows=loc[have];newy=np.load(out/'labels.npy')[rows]
    x=np.load(out/'B190.npy',mmap_mode='r')[rows];oldx=np.load(BUNDLE/'eval_2026_B.npy',mmap_mode='r')[pos]
    newpred=[];oldpred=[];new_on_old=[];old_on_new=[];inputs=[]
    for seed,mid in zip(SEEDS,summary['sanity']['models']):
        olddir=BUNDLE/'fits'/f'fold2026-B-seed{seed}';manifest=json.loads((olddir/'manifest.json').read_text())
        if sha256(olddir/'manifest.json')!=report['job_manifest_sha256'][olddir.name]:raise ValueError('STOP original manifest identity')
        for f in ('model.txt','prediction.npy','keys.npy'):
            if sha256(olddir/f)!=manifest['files'][f]['sha256']:raise ValueError('STOP original fit '+f)
        inputs.append(identity(olddir/'manifest.json'))
        newmodel=lgb.Booster(model_file=str(out.parent/'models'/mid/'model.txt'))
        oldmodel=lgb.Booster(model_file=str(olddir/'model.txt'))
        newpred.append(newmodel.predict(x,num_threads=4));new_on_old.append(newmodel.predict(oldx,num_threads=4))
        oldpred.append(np.load(olddir/'prediction.npy')[pos]);old_on_new.append(oldmodel.predict(x,num_threads=4))
    scenarios={'old_model_old_X_old_y':(oldpred,oldy[pos]),'old_model_old_X_new_y':(oldpred,newy),
               'old_model_new_X_new_y':(old_on_new,newy),'new_model_old_X_old_y':(new_on_old,oldy[pos]),
               'new_model_new_X_old_y':(newpred,oldy[pos]),'new_model_new_X_new_y':(newpred,newy)}
    records=[]
    # Identical stock keys and identical finite-label support for every scenario.
    common=np.isfinite(oldy[pos])&np.isfinite(newy)
    for t in np.unique(oldkeys[pos,0]):
        group=np.flatnonzero((oldkeys[pos,0]==t)&common)
        if len(group)<20:continue
        record={'session':str(olddays[t].date()),'common_names':len(group)}
        for name,(pred,y) in scenarios.items():
            score=np.mean([rankdata(p[group],method='average')/len(group) for p in pred],axis=0)
            record[name]=_spearman(score,y[group])
        records.append(record)
    table=pd.DataFrame(records);table.to_csv(out/'sanity_attribution_daily.csv',index=False)
    col=(x.view(np.uint32)!=np.asarray(oldx).view(np.uint32)).sum(axis=0)
    pd.DataFrame({'feature':live.feature_names(),'bitwise_difference':col}).to_csv(out/'sanity_vintage_columns.csv',index=False)
    write_json(out/'sanity_attribution.json',dict(status='DIAGNOSTIC_ONLY_NO_THRESHOLD_RELAXATION',original_keys=len(oldkeys),
        matched_current_keys=len(rows),common_mature_keys=int(common.sum()),common_days=len(table),
        label_changed=int((np.abs(oldy[pos][common]-newy[common])>1e-12).sum()),
        mean_ic={k:finite_number(table[k].mean()) for k in scenarios} if len(table) else {},
        changed_feature_columns=int((col>0).sum()),inputs=inputs,
        interpretation='Paired same-key/same-label-support decomposition. New model uses current training vintage and later mature 2025 labels per specified cutoff. Fixed original models/features distinguish source feature drift, target drift and model/training-window changes; not causal isolation of every upstream revision.'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['snapshot','axes','replay','replay_recent','matrix','fit','acceptance'])
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT);p.add_argument('--attempt',default='f3-20261129-builder');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();out=a.root/a.attempt;out.mkdir(parents=True,exist_ok=True)
    if a.stage=='snapshot':snapshot(out)
    elif a.stage=='axes':prepare_axes(out)
    elif a.stage=='replay':replay(out,a.workers)
    elif a.stage=='replay_recent':replay_recent(out,a.workers)
    elif a.stage=='matrix':matrix(out)
    elif a.stage=='fit':fit(out,a.root)
    else:acceptance(out)


if __name__=='__main__':main()
