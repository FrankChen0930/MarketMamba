"""Explicit CPU-only F2 historical replay driver; no training or publication.

Large artifacts live in a new private attempt. Partial replay cannot be reused
as complete: comparison requires every stock batch and complete pointer.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import hashlib
import subprocess
import re
import sys
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tools import live_reference_features as live
from tools.step3 import sha256

SOURCE = Path('/home/frank/projects/MarketMamba')
SHARED = Path('/home/frank/projects/p4-bundles/prepared/shared')
BUNDLE = SOURCE / '.artifacts/step3/bundle-72'
RAW = SOURCE / 'Data/processed_v6'


def write(path, value):
    def clean(v):
        if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)): return [clean(x) for x in v]
        if isinstance(v, (float, np.floating)) and not np.isfinite(v): return None
        if isinstance(v, np.integer): return int(v)
        return v
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, default=str, allow_nan=False))
    os.replace(tmp, path)


def identity(path):
    path = Path(path)
    return dict(path=str(path.absolute()), realpath=str(path.resolve()), bytes=path.stat().st_size,
                sha256=sha256(path))


def raw_batch_identity(x,mask):
    """Reject partial/corrupt raw48 blocks before deterministic matrix reuse."""
    if x.ndim!=2 or x.shape[1]!=48 or x.dtype!=np.float32 or mask.shape!=x.shape or mask.dtype!=bool:
        raise ValueError('STOP raw batch schema')
    if not np.isfinite(x).all():raise ValueError('STOP partial/nonfinite raw batch')
    if np.any(x[~mask].view(np.uint32)!=0):raise ValueError('STOP mask/zero contract')
    return dict(rows=len(x),X_payload_sha256=hashlib.sha256(x.tobytes(order='C')).hexdigest(),
                mask_payload_sha256=hashlib.sha256(mask.tobytes(order='C')).hexdigest())


def freeze_batches(out):
    """Explicit, post-stop inventory; never discover/recover an orphan implicitly."""
    if (out/'reusable_batches.json').exists():raise ValueError('STOP reuse inventory exists')
    for item in json.loads((out/'source_snapshot.json').read_text())['files']:
        if sha256(item['path'])!=item['sha256']:raise ValueError('STOP snapshot changed')
    text=Path('/tmp/marketmamba-f2-replay.log').read_text()
    (out/'engineering_full_replay_stopped.log').write_text(text)
    dates,si,codes,di,days=axes()
    x=np.load(out/'recomputed_base48.npy',mmap_mode='r');mask=np.load(out/'base_observed.npy',mmap_mode='r')
    if x.shape!=(len(dates),48) or mask.shape!=x.shape:raise ValueError('STOP stopped matrix axes')
    records=[];seen=set()
    for match in re.finditer(r'replay batches (\d+) /61 stock_end (\d+) rows (\d+) missing (\d+) seconds ([0-9.]+)',text):
        _,end,count,missing,seconds=match.groups();end=int(end);start=end-32
        if start in seen or start<0 or end>len(codes) or int(missing)!=0:raise ValueError('STOP batch marker')
        rows=np.flatnonzero((si>=start)&(si<end))
        if len(rows)!=int(count):raise ValueError('STOP batch key coverage')
        info=raw_batch_identity(np.asarray(x[rows]),np.asarray(mask[rows]))
        records.append(dict(start=start,stocks=32,seconds=float(seconds),**info));seen.add(start)
    if not records:raise ValueError('STOP no verified complete batches')
    for name in ('recomputed_base48.npy','base_observed.npy'):
        with (out/name).open('rb') as handle:os.fsync(handle.fileno())
    write(out/'reusable_batches.json',dict(status='VERIFIED_COMPLETE_BATCHES_ONLY_NOT_COMPLETE_MATRIX',
        snapshot=identity(out/'source_snapshot.json'),files=[identity(out/n) for n in ('recomputed_base48.npy','base_observed.npy')],
        completion_markers=identity(out/'engineering_full_replay_stopped.log'),batches=records,
        validation='post-stop expected key counts, float32/bool, finite payload, exact masked-zero bytes, per-block SHA'))
    print('verified reusable complete batches',len(records),'/',61,'whole old matrix remains PARTIAL',flush=True)


def axes():
    dates = np.load(SHARED/'dates.npy', mmap_mode='r')
    si = np.load(SHARED/'stock_idx.npy', mmap_mode='r')
    ends = np.load(SHARED/'end_indices.npy')
    # Derive the declared code for each integer stock index without sorting
    # 950 MB of repeated U32 strings on every read-only validation stage.
    ids=np.load(SHARED/'stock_ids.npy',mmap_mode='r')
    unique,first=np.unique(si,return_index=True)
    codes=np.asarray(ids[first])
    if not np.array_equal(unique,np.arange(len(unique))) or not np.array_equal(np.sort(codes),codes) or len(np.unique(codes))!=len(codes):
        raise ValueError('STOP shared stock-axis mapping')
    di = np.repeat(np.arange(len(ends), dtype=np.int32), np.diff(ends, prepend=0))
    days = dates[ends-1]
    return dates, si, codes, di, days


def inventory(out):
    if (out/'source_inventory.json').exists():raise ValueError('STOP inventory exists; use a new attempt')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'V6/experimental'))
    from v7_integrated_train import RAW_SOURCES
    frozen = json.loads((SOURCE/'Data/v7_prepared_20260911/.prepare-cache/identity.json').read_text())['identity']
    records = []
    frames = {}
    for name, filename in RAW_SOURCES.items():
        p = RAW/filename
        if not p.exists():
            records.append(dict(name=name, file=filename, mapping='缺')); continue
        schema = pq.read_schema(p).names
        dc = next((c for c in ('Date', 'date', 'Week') if c in schema), None)
        f = pd.read_parquet(p, columns=[dc]) if dc else pd.DataFrame()
        d = pd.to_datetime(f[dc], errors='coerce') if dc else pd.Series(dtype='datetime64[ns]')
        rec = dict(name=name, file=filename, **identity(p), columns=schema,
                   rows=pq.ParquetFile(p).metadata.num_rows, min_date=str(d.min()), max_date=str(d.max()),
                   mtime=pd.Timestamp(p.stat().st_mtime, unit='s', tz='UTC').isoformat(),
                   matches_prepared_source=sha256(p)==frozen['sources'].get(filename),
                   mapping='接得上（既有helper schema）；PIT/receipt 未驗證')
        records.append(rec)
        frames[name] = pd.read_parquet(p) if name == 'macro' else pd.DataFrame({'Date': d})
    latest = max(pd.to_datetime(frames['prices'].Date.dropna()))
    reasons = live.source_reasons(live.load_sources(RAW,as_of_only=latest), latest)
    # Daily dates in stored files are necessary, not sufficient for qualified
    # calendar, universe, receipt and the separately supplied TEJ event feed.
    reasons += ['CALENDAR_EXCHANGE_AUTHORITY_UNKNOWN', 'LATEST_UNIVERSE_NOT_QUALIFIED',
                'SOURCE_RECEIPT_AND_UPSTREAM_FORWARD_FILL_UNKNOWN', 'TEJ_DAILY_EVENT_FEED_NOT_CONNECTED']
    coverage = pd.read_parquet(RAW/'prices_raw.parquet', columns=['Date', 'stock_id'])
    coverage = coverage[pd.to_datetime(coverage.Date).eq(latest)]
    write(out/'source_inventory.json', records)
    write(out/'latest.json', dict(status='BLOCKED', as_of=str(latest.date()),
                                stored_price_stocks=int(coverage.stock_id.nunique()), output_rows=0, reasons=reasons,
                                observed_at=pd.Timestamp.now(tz='Asia/Taipei').isoformat()))
    print('inventory', len(records), 'latest', str(latest.date()), 'stocks', coverage.stock_id.nunique(), flush=True)


def snapshot(out):
    """Freeze existing bytes; no acquisition and no writes to source Data."""
    root = out/'source-snapshot'
    root.mkdir(exist_ok=False)
    records = json.loads((out/'source_inventory.json').read_text())
    copied = []
    for record in records:
        source = Path(record['path']); destination = root/record['file']
        shutil.copyfile(source, destination)
        info = identity(destination)
        if info['sha256'] != record['sha256'] or sha256(source) != record['sha256']:
            raise ValueError('STOP source changed during snapshot: '+record['file'])
        copied.append(info)
    write(out/'source_snapshot.json', dict(status='COMPLETE_VERIFIED', files=copied,
          observed_at=pd.Timestamp.now(tz='Asia/Taipei').isoformat(), classification='GENERATED_PRIVATE_INPUT_SNAPSHOT'))
    print('snapshot files',len(copied),'bytes',sum(v['bytes'] for v in copied),flush=True)


def latest(out):
    """Inspect the fixed latest-day snapshot, without producing any ranking."""
    import pyarrow as pa
    report = json.loads((out/'latest.json').read_text())
    t = pd.Timestamp(report['as_of'])
    fields = {}; daily_frames = {}
    for record in json.loads((out/'source_inventory.json').read_text()):
        p = out/'source-snapshot'/record['file']
        schema = pq.read_schema(p)
        dc = next((c for c in ('Date','date','Week') if c in schema.names),None)
        if record['name'] not in live.DAILY_SOURCES or dc is None:continue
        typ = schema.field(dc).type
        key = str(t.date()) if pa.types.is_string(typ) or pa.types.is_large_string(typ) else t.to_pydatetime()
        f = pd.read_parquet(p,filters=[(dc,'==',key)])
        daily_frames[record['name']] = f
        fields[record['name']] = dict(rows=len(f), stocks=int(f.stock_id.nunique()) if 'stock_id' in f else None,
            finite={c:int(np.isfinite(pd.to_numeric(f[c],errors='coerce')).sum()) for c in f if c!=dc and c!='stock_id' and pd.api.types.is_numeric_dtype(f[c])})
    macro = pd.read_parquet(out/'source-snapshot/macro_raw.parquet')
    macro['Date'] = pd.to_datetime(macro.Date)
    report['macro_field_last_finite'] = {c:str(macro.loc[np.isfinite(pd.to_numeric(macro[c],errors='coerce')),'Date'].max()) for c in macro if c!='Date'}
    report['daily_stored_coverage'] = fields
    qualifiers = [r for r in report['reasons'] if r in ('CALENDAR_EXCHANGE_AUTHORITY_UNKNOWN','LATEST_UNIVERSE_NOT_QUALIFIED',
                  'SOURCE_RECEIPT_AND_UPSTREAM_FORWARD_FILL_UNKNOWN','TEJ_DAILY_EVENT_FEED_NOT_CONNECTED')]
    report['reasons'] = qualifiers + live.source_reasons(daily_frames,t)
    # Frozen 48 needs these macro values; presence of a Date row alone cannot
    # compensate a missing payload. Stale defaults must remain blocked.
    latest_macro = macro[macro.Date.eq(t)]
    for column in ('TWII_Close','SPX','VIX','TNX','Gold','Oil','USD_TWD'):
        if column not in latest_macro or not np.isfinite(pd.to_numeric(latest_macro[column],errors='coerce')).all():
            if 'macro:'+column+':MISSING_T_VALUE' not in report['reasons']:
                report['reasons'].append('macro:'+column+':MISSING_T_VALUE')
    report['source_snapshot'] = identity(out/'source_snapshot.json')
    write(out/'latest.json',report)
    print('latest',report['as_of'],'status',report['status'],'reasons',len(report['reasons']),flush=True)


def replay_batch(root, subset, calendar, as_of, wanted_dates, wanted_codes, required_from=None,core_context_before=None):
    """CPU data processing only; independent disjoint stock batches."""
    logging.disable(logging.WARNING)
    began = time.monotonic()
    frames = live.load_sources(root, subset)
    base = live.replay_base(frames, calendar, as_of,required_from=required_from,core_context_before=core_context_before)
    membership = pd.DataFrame(dict(session=wanted_dates, stock_id=wanted_codes))
    mat = live.materialize_base(base, membership)
    return {k:mat[k] for k in ('dates','stock_ids','X','masks')}, time.monotonic()-began


def replay(out,*,support=False,core_context=False):
    dates, si, codes, di, days = axes()
    first,start=support_start(days,di) if support else (0,0)
    scope_start_row=start
    dates=dates[start:];si=si[start:];di=di[start:]-first;days=days[first:]
    prefix='context_' if core_context else 'support_' if support else ''
    context_before=None
    if core_context:
        evidence=json.loads((out/'context_equivalence.json').read_text())
        expected_day=days[support_start(days,di)[0]]
        if evidence['status']!='EXACT' or evidence['core_context_before']!=str(expected_day):raise ValueError('STOP CORE context equivalence')
        context_before=expected_day
    if support:
        evidence=json.loads((out/'support_equivalence.json').read_text())
        if evidence['status']!='EXACT' or evidence['start_row']!=start:raise ValueError('STOP support equivalence')
    calendar = np.load(BUNDLE/'calendar.npy')
    if not (out/'source_snapshot.json').exists(): raise ValueError('STOP no verified source snapshot')
    names = live.feature_names()[:48]
    x = np.lib.format.open_memmap(out/(prefix+'recomputed_base48.npy'), mode='w+', dtype=np.float32, shape=(len(dates), 48))
    x[:] = np.nan
    masks = np.lib.format.open_memmap(out/(prefix+'base_observed.npy'), mode='w+', dtype=bool, shape=x.shape)
    masks[:] = False
    present = np.zeros(len(dates), bool)
    encoded = di.astype(np.int64)*len(codes)+si
    batch_records = []
    reused=set()
    if core_context and (out/'reusable_batches.json').exists():
        inventory=json.loads((out/'reusable_batches.json').read_text())
        if inventory['snapshot']['sha256']!=sha256(out/'source_snapshot.json'):raise ValueError('STOP reuse source identity')
        for info in inventory['files']:
            if sha256(info['path'])!=info['sha256']:raise ValueError('STOP reused matrix changed')
        old_x=np.load(out/'recomputed_base48.npy',mmap_mode='r');old_mask=np.load(out/'base_observed.npy',mmap_mode='r')
        for record in inventory['batches']:
            begin=record['start'];want=np.flatnonzero((si>=begin)&(si<begin+record['stocks']))
            payload=np.asarray(old_x[want]);observed=np.asarray(old_mask[want])
            checked=raw_batch_identity(payload,observed)
            if any(checked[k]!=record[k] for k in checked):raise ValueError('STOP reused batch payload')
            x[want]=payload;masks[want]=observed;present[want]=True
            reused.add(begin);batch_records.append(dict(start=begin,stocks=record['stocks'],rows=len(want),missing_rows=0,seconds=0.,stage='REUSED_VERIFIED_COMPLETE_BATCH'))
        print('reused verified batches',len(reused),'remaining',61-len(reused),flush=True)
    starts = iter(start for start in range(0,len(codes),32) if start not in reused)
    pending = {}
    workers=6 if core_context else 4 if support else 3
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        def submit():
            start = next(starts, None)
            if start is None:return
            subset = codes[start:start+32]
            want = np.flatnonzero((si>=start)&(si<start+len(subset)))
            future = pool.submit(replay_batch, out/'source-snapshot', list(subset), calendar, days[-1], dates[want], codes[si[want]],days[0] if support else None,context_before)
            pending[future]=(start,len(subset),len(want))
        for _ in range(workers):submit()
        while pending:
            done,_ = wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                start,nstocks,nwanted = pending.pop(future)
                mat, seconds = future.result()
                tid = pd.DatetimeIndex(days).get_indexer(pd.DatetimeIndex(mat['dates']))
                sid = np.searchsorted(codes, mat['stock_ids'])
                loc = np.searchsorted(encoded, tid.astype(np.int64)*len(codes)+sid)
                if not np.array_equal(encoded[loc], tid.astype(np.int64)*len(codes)+sid):
                    raise ValueError('STOP replay membership key')
                x[loc]=mat['X'];masks[loc]=mat['masks'];present[loc]=True
                record=dict(start=start,stocks=nstocks,rows=len(loc),missing_rows=nwanted-len(loc),seconds=seconds)
                batch_records.append(record)
                print('replay batches',len(batch_records),'/61','stock_end',start+nstocks,'rows',len(loc),'missing',record['missing_rows'],'seconds',round(seconds,1),flush=True)
                del mat;gc.collect();submit()
    x.flush(); masks.flush(); np.save(out/(prefix+'base_present.npy'), present)
    write(out/(prefix+'replay_complete.json'), dict(status='COMPLETE_DIAGNOSTIC_REPLAY', rows=len(dates),
          start_row=scope_start_row,start_day=first,scope='FULL_CORE_HISTORY_AND_REQUIRED_BASE48' if core_context else 'REQUIRED_DATES_PLUS_61_SESSIONS' if support else 'FULL_HISTORY',
          file_prefix=prefix,core_context_before=str(context_before) if context_before is not None else None,
          unknown_context_columns=['Holdings_Large_Pct','Holdings_Large_Change','Securities_Balance','Foreign_Holding_Pct'] if core_context else [],
          present=int(present.sum()), missing=int((~present).sum()), batches=sorted(batch_records,key=lambda r:r['start']), cpu_processes=workers,
          files=[identity(out/(prefix+f)) for f in ('recomputed_base48.npy', 'base_observed.npy', 'base_present.npy')]))


def replay_support(out):
    replay(out,support=True)


def replay_context(out):
    replay(out,core_context=True)


def price_batch(root,subset,calendar,as_of,wanted_dates,wanted_codes):
    """Original price-only pure function; all original gap boundaries retained."""
    from marketmamba.data.feature_engineer import _add_price_momentum_features
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'V6/experimental'))
    from v7_integrated_train import RAW_SOURCES,_read_bounded_parquet,gap_safe_features
    p=_read_bounded_parquet(root/'prices_raw.parquet',list(subset),None,str(as_of))
    calendar=pd.DatetimeIndex(calendar);calendar=calendar[calendar<=pd.Timestamp(as_of)]
    p=live.numeric_prices(p,calendar)
    def build(**kwargs):
        f=kwargs['df_price'].copy().sort_values(['stock_id','Date']).reset_index(drop=True)
        f=_add_price_momentum_features(f)
        return f[['Date','stock_id','Return_5d','Return_20d','Volatility_20d']]
    f=gap_safe_features(p,{name:None for name in RAW_SOURCES},calendar,build)
    for c in live.feature_names()[:48]:
        if c not in f:f[c]=np.nan
    m=live.materialize_base(f,pd.DataFrame(dict(session=wanted_dates,stock_id=wanted_codes)))
    cols=[live.feature_names().index(c) for c in ('Return_5d','Return_20d','Volatility_20d')]
    return dict(dates=m['dates'],stock_ids=m['stock_ids'],X=m['X'][:,cols],masks=m['masks'][:,cols])


def partial_diagnostic(out):
    """Budget-bounded fixed stock cohort, with genuine full-market price inputs."""
    dates,si,codes,di,days=axes();limit=1408
    raw=np.load(out/'context_recomputed_base48.npy',mmap_mode='r')
    masks=np.load(out/'context_base_observed.npy',mmap_mode='r')
    wanted=np.flatnonzero(si<limit)
    # Must be completed original blocks, not merely preallocated file existence.
    log=Path('/tmp/marketmamba-f2-context-replay.log').read_text()
    known={r['start'] for r in json.loads((out/'reusable_batches.json').read_text())['batches']}
    for match in re.finditer(r'stock_end (\d+) rows (\d+) missing 0',log):known.add(int(match.group(1))-32)
    if not set(range(0,limit,32))<=known:raise ValueError('STOP partial cohort not complete')
    for begin in range(0,limit,32):
        rows=np.flatnonzero((si>=begin)&(si<begin+32));raw_batch_identity(np.asarray(raw[rows]),np.asarray(masks[rows]))
    cols=[live.feature_names().index(c) for c in ('Return_5d','Return_20d','Volatility_20d')]
    market=np.lib.format.open_memmap(out/'full_market_price3.npy',mode='w+',dtype=np.float32,shape=(len(dates),3));market[:]=np.nan
    observed=np.lib.format.open_memmap(out/'full_market_price3_mask.npy',mode='w+',dtype=bool,shape=market.shape);observed[:]=False
    for begin in sorted(known):
        rows=np.flatnonzero((si>=begin)&(si<begin+32))
        if not len(rows):continue
        raw_batch_identity(np.asarray(raw[rows]),np.asarray(masks[rows]))
        market[rows]=raw[rows][:,cols];observed[rows]=masks[rows][:,cols]
    # Independently prove price-only path against a complete original batch.
    test=np.flatnonzero((si>=128)&(si<160))
    result=price_batch(out/'source-snapshot',codes[128:160],np.load(BUNDLE/'calendar.npy'),days[-1],dates[test],codes[si[test]])
    if not np.array_equal(result['X'].view(np.uint32),np.asarray(market[test]).view(np.uint32)):
        raise ValueError('STOP price-only helper equivalence')
    write(out/'price_only_equivalence.json',dict(rows=len(test),columns=3,bitwise_mismatch=0))
    encoded=di.astype(np.int64)*len(codes)+si
    pending={};starts=iter(begin for begin in range(0,len(codes),32) if begin not in known)
    with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
        def submit():
            begin=next(starts,None)
            if begin is None:return
            rows=np.flatnonzero((si>=begin)&(si<begin+32))
            future=pool.submit(price_batch,out/'source-snapshot',codes[begin:begin+32],np.load(BUNDLE/'calendar.npy'),days[-1],dates[rows],codes[si[rows]])
            pending[future]=(begin,rows)
        for _ in range(6):submit()
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                begin,rows=pending.pop(future);m=future.result()
                t=pd.DatetimeIndex(days).get_indexer(pd.DatetimeIndex(m['dates']));s=np.searchsorted(codes,m['stock_ids'])
                loc=np.searchsorted(encoded,t.astype(np.int64)*len(codes)+s)
                if not np.array_equal(loc,rows):raise ValueError('STOP full-market price support missing keys')
                market[loc]=m['X'];observed[loc]=m['masks'];known.add(begin)
                print('full-market price batches',len(known),'/61',flush=True);submit()
    market.flush();observed.flush()
    if not np.isfinite(market).all():raise ValueError('STOP incomplete full-market price matrix')
    x=np.lib.format.open_memmap(out/'diagnostic_recomputed_base48.npy',mode='w+',dtype=np.float32,shape=raw.shape);x[:]=raw
    om=np.lib.format.open_memmap(out/'diagnostic_base_observed.npy',mode='w+',dtype=bool,shape=masks.shape);om[:]=masks
    x[:,cols]=market;om[:,cols]=observed
    # These seven fields are actual same-date global source values, not oracle
    # fills. Broadcast observed cohort values, after checking session constancy.
    us=[live.feature_names().index(c) for c in live.LAG_US]
    starts_day=np.r_[0,np.load(SHARED/'end_indices.npy')[:-1]];ends=np.load(SHARED/'end_indices.npy')
    for start,end in zip(starts_day,ends):
        loc=np.arange(start,end);valid=loc[si[loc]<limit]
        if not len(valid):raise ValueError('STOP no global macro witness')
        values=np.asarray(raw[valid][:,us]);first=values[0]
        if not np.array_equal(values,np.broadcast_to(first,values.shape),equal_nan=True):raise ValueError('STOP macro witness not constant')
        x[start:end,us]=first;om[start:end,us]=masks[valid[0],us]
    x.flush();om.flush();present=si<limit;np.save(out/'diagnostic_base_present.npy',present)
    write(out/'diagnostic_scope.json',dict(status='PARTIAL_UNIVERSE_STOP',stock_index_limit=limit,stocks=limit,total_stocks=len(codes),
        start_row=0,start_day=0,file_prefix='diagnostic_',scope='FIXED_LEXICAL_COHORT_WITH_FULL_ORIGINAL_MARKET',
        full_market_price_complete=True,whole_universe_admitted=False,
        files=[identity(out/n) for n in ('diagnostic_recomputed_base48.npy','diagnostic_base_observed.npy','diagnostic_base_present.npy')]))
    print('PARTIAL valid cohort',limit,'full market price support',len(dates),flush=True)


def metrics(a, b, names):
    records = []
    for j, name in enumerate(names):
        x, y = a[:, j], b[:, j]
        both = np.isfinite(x) & np.isfinite(y)
        same = (x == y) | (np.isnan(x) & np.isnan(y))
        bits=(x.view(np.uint32)==y.view(np.uint32)) if x.dtype==np.float32 and y.dtype==np.float32 else same
        corr = np.corrcoef(x[both].astype(float), y[both].astype(float))[0, 1] if both.sum()>1 and np.std(x[both])>0 and np.std(y[both])>0 else np.nan
        records.append(dict(feature=name, rows=len(x), exact_ratio=float(same.mean()), mismatch=int((~same).sum()),
                            bitwise_ratio=float(bits.mean()),bitwise_mismatch=int((~bits).sum()),
                            max_abs_delta=float(np.max(np.abs(x[both].astype(float)-y[both].astype(float)))) if both.any() else np.nan,
                            correlation=float(corr), missing_pattern_difference=int((np.isnan(x)!=np.isnan(y)).sum())))
    return records


def selected_sessions(days):
    rng=np.random.default_rng(17)
    chosen=list(days[-20:])
    for year in (2023,2024):
        candidates=days[days.astype('datetime64[Y]')==np.datetime64(str(year),'Y')]
        chosen.extend(rng.choice(candidates,size=5,replace=False))
    return np.array(sorted(set(chosen)),dtype='datetime64[D]')


def support_start(days,di):
    first=max(0,int(np.searchsorted(days,selected_sessions(days)[0]))-61)
    return first,int(np.searchsorted(di,first,side='left'))


def support_probe(out):
    """Prove optimization exactness before using it for required-date replay."""
    dates,si,codes,di,days=axes();first,start=support_start(days,di)
    selected=np.flatnonzero(np.isin(dates,selected_sessions(days)))
    # This stock batch finished in the full-history run before the probe.
    subset=codes[128:160];wanted=np.flatnonzero((si>=128)&(si<160)&(np.arange(len(si))>=start))
    began=time.monotonic();frames=live.load_sources(out/'source-snapshot',subset)
    base=live.replay_base(frames,np.load(BUNDLE/'calendar.npy'),days[-1],required_from=days[first])
    materialized=live.materialize_base(base,pd.DataFrame(dict(session=dates[wanted],stock_id=codes[si[wanted]])))
    if not np.array_equal(materialized['dates'],dates[wanted]):raise ValueError('STOP support probe keys')
    original=np.load(out/'recomputed_base48.npy',mmap_mode='r')[wanted]
    raw_metrics=metrics(materialized['X'],original,live.feature_names()[:48])
    if any(r['mismatch'] for r in raw_metrics):raise ValueError('STOP support/raw full-history mismatch')
    bundle=json.loads((BUNDLE/'bundle.json').read_text())
    x=np.load(SHARED/'X.npy',mmap_mode='r');monthly=np.load(bundle['files']['features']['path'],mmap_mode='r')
    full,_=live.build_matrix(x,di,si,days,codes,selected,monthly)
    window,_=live.build_matrix(x[start:],di[start:]-first,si[start:],days[first:],codes,selected-start,monthly[start:])
    comparison=metrics(window,full,live.feature_names())
    exact=not any(r['mismatch'] for r in comparison)
    write(out/'support_equivalence.json',dict(status='EXACT' if exact else 'STOP',start_day=first,start_row=start,
        required_from=str(days[first]),first_signal=str(selected_sessions(days)[0]),raw_rows=len(wanted),stocks=list(map(str,subset)),
        raw48=raw_metrics,B190=comparison,seconds=time.monotonic()-began,continuous_segments_keep_full_history=True))
    if not exact:raise ValueError('STOP support/full-history B190 mismatch')
    print('support probe raw rows',len(wanted),'raw mismatches',sum(r['mismatch'] for r in raw_metrics),
          'B190 mismatches',sum(r['mismatch'] for r in comparison),'seconds',round(time.monotonic()-began,1),flush=True)


def context_probe(out):
    """Full CORE history must survive the cheaper irrelevant-source path."""
    from research_lab.c0plus import CORE
    dates,si,codes,di,days=axes();first,start=support_start(days,di)
    subset=codes[128:160];wanted=np.flatnonzero((si>=128)&(si<160))
    began=time.monotonic();frames=live.load_sources(out/'source-snapshot',subset)
    base=live.replay_base(frames,np.load(BUNDLE/'calendar.npy'),days[-1],core_context_before=days[first])
    mat=live.materialize_base(base,pd.DataFrame(dict(session=dates[wanted],stock_id=codes[si[wanted]])))
    if not np.array_equal(mat['dates'],dates[wanted]):raise ValueError('STOP context probe keys')
    full=np.array(np.load(out/'recomputed_base48.npy',mmap_mode='r')[wanted])
    names=live.feature_names()[:48];needed=list(dict.fromkeys(CORE+list(live.LAG_US)))
    cols=[names.index(c) for c in needed]
    core_metrics=metrics(mat['X'][:,cols],full[:,cols],needed)
    selected=np.flatnonzero(np.isin(dates[wanted],selected_sessions(days)))
    selected_metrics=metrics(mat['X'][selected],full[selected],names)
    monthly=np.full((len(wanted),5),np.nan,np.float32)
    a,_=live.build_matrix(full,di[wanted],si[wanted]-128,days,subset,selected,monthly)
    b,_=live.build_matrix(mat['X'],di[wanted],si[wanted]-128,days,subset,selected,monthly)
    output_metrics=metrics(b,a,live.feature_names())
    exact=not any(r['bitwise_mismatch'] for r in core_metrics+selected_metrics+output_metrics)
    write(out/'context_equivalence.json',dict(status='EXACT' if exact else 'STOP',core_context_before=str(days[first]),
        raw_rows=len(wanted),selected_rows=len(selected),stocks=list(map(str,subset)),core_history=core_metrics,
        selected48=selected_metrics,B190=output_metrics,seconds=time.monotonic()-began,
        retains_full_calendar_and_cumsum_prefix=True))
    if not exact:raise ValueError('STOP full CORE context equivalence')
    print('context probe raw rows',len(wanted),'selected',len(selected),'all comparisons bit exact',exact,
          'seconds',round(time.monotonic()-began,1),flush=True)


def prepare_monthly(out):
    from tools.step3_prepare import admitted_events
    dates,si,codes,di,days=axes();b=json.loads((BUNDLE/'bundle.json').read_text())
    inputs=[]
    for ref in ('source_4','cross_source_pairs','calendar','features','matrix_dates','stock_index','membership'):
        info=identity(b['files'][ref]['path'])
        if info['sha256']!=b['files'][ref]['sha256']:raise ValueError('STOP monthly source hash '+ref)
        inputs.append(dict(role=ref,**info))
    path=out/'admitted_tej_events.parquet'
    if path.exists():events=pd.read_parquet(path)
    else:
        events=admitted_events(pd.read_parquet(b['files']['source_4']['path']),pd.read_parquet(b['files']['cross_source_pairs']['path']))
        events.to_parquet(path,index=False)
    calendar=np.load(BUNDLE/'calendar.npy')
    monthly,ev,meta=live.align_monthly(events,calendar,dates,codes.astype(object)[si])
    np.save(out/'recomputed_monthly.npy',monthly);ev.to_parquet(out/'recomputed_monthly_events.parquet',index=False)
    write(out/'monthly_reasons.json',meta)
    reference=np.load(b['files']['features']['path'],mmap_mode='r')
    differences=int((monthly.view(np.uint32)!=reference.view(np.uint32)).sum())
    write(out/'monthly_complete.json',dict(status='COMPLETE_RECOMPUTED',rows=len(dates),columns=5,bitwise_mismatch=differences,
        inputs=inputs,admitted_input=identity(path),files=[identity(out/name) for name in
        ('recomputed_monthly.npy','recomputed_monthly_events.parquet','monthly_reasons.json')]))
    print('monthly rows',len(dates),'columns',5,'bitwise mismatches',differences,flush=True)


def compare(out):
    import lightgbm as lgb
    from scipy.stats import spearmanr
    from tools.step3_prepare import admitted_events
    replay_path=next((out/f for f in ('context_replay_complete.json','support_replay_complete.json','replay_complete.json','diagnostic_scope.json') if (out/f).exists()),out/'replay_complete.json')
    if not replay_path.exists(): raise ValueError('STOP partial replay')
    replay_info=json.loads(replay_path.read_text());start=replay_info.get('start_row',0);first=replay_info.get('start_day',0)
    prefix=replay_info.get('file_prefix','support_' if start else '')
    dates, si, codes, di, days = axes()
    names = live.feature_names()
    b = json.loads((BUNDLE/'bundle.json').read_text())
    if json.loads((SHARED/'manifest.json').read_text())['feature_order']!=names[:48]:
        raise ValueError('STOP shared feature order')
    checked_inputs = []
    for ref in ('matrix','membership','matrix_dates','matrix_ends','stock_index','feature_order','calendar','features','source_4','cross_source_pairs',
                'keys_2023','keys_2024','keys_2026','eval_2023_B','eval_2024_B','eval_2026_B'):
        record=b['files'][ref]
        info=identity(record['path'])
        if info['sha256']!=record['sha256'] or ('bytes' in record and info['bytes']!=record['bytes']):
            raise ValueError('STOP frozen input hash: '+ref)
        checked_inputs.append(dict(role=ref,**info))
    selected_days = selected_sessions(days)
    rows = np.flatnonzero(np.isin(dates, selected_days))
    limit=replay_info.get('stock_index_limit',len(codes));rows=rows[si[rows]<limit]
    calendar = np.load(BUNDLE/'calendar.npy')
    if not (out/'monthly_complete.json').exists():prepare_monthly(out)
    monthly_info=json.loads((out/'monthly_complete.json').read_text())
    for info in monthly_info['files']+[monthly_info['admitted_input']]:
        if sha256(info['path'])!=info['sha256']:raise ValueError('STOP monthly output identity')
    monthly=np.load(out/'recomputed_monthly.npy',mmap_mode='r')[start:]
    ev=pd.read_parquet(out/'recomputed_monthly_events.parquet');meta=json.loads((out/'monthly_reasons.json').read_text())
    raw_x=np.load(out/(prefix+'recomputed_base48.npy'),mmap_mode='r')
    x=np.lib.format.open_memmap(out/'recomputed_base48_lagus.npy',mode='w+',dtype=np.float32,shape=raw_x.shape)
    live.lag_us_features(raw_x,di[start:]-first,days[first:],out=x);x.flush()
    raw_observed=np.load(out/(prefix+'base_observed.npy'),mmap_mode='r')
    observed=np.lib.format.open_memmap(out/'base_observed_lagus.npy',mode='w+',dtype=bool,shape=raw_observed.shape)
    live.lag_us_features(raw_observed,di[start:]-first,days[first:],out=observed);observed.flush()
    actual, order = live.build_matrix(x, di[start:]-first, si[start:], days[first:], codes, rows-start, monthly)
    expected, _ = live.build_matrix(np.load(SHARED/'X.npy', mmap_mode='r'), di, si, days, codes, rows,
                                   np.load(b['files']['features']['path'], mmap_mode='r'))
    np.save(out/'selected_rows.npy', rows); np.save(out/'B190_recomputed.npy', actual)
    np.save(out/'B190_expected.npy', expected)
    columns = metrics(actual, expected, names)
    pd.DataFrame(columns).to_csv(out/'column_comparison.csv', index=False)
    base_metrics = metrics(x[rows-start], np.load(SHARED/'X.npy', mmap_mode='r')[rows], names[:48])
    pd.DataFrame(base_metrics).to_csv(out/'shared48_comparison.csv', index=False)
    # Compare to original Step3 eval files on their original W60 keys too.
    encoded = di.astype(np.int64)*len(codes)+si
    golden = []; reference_golden = []; eval_counts = []; eval_mapping = {}
    for year in (2023, 2024, 2026):
        keys = np.load(b['files'][f'keys_{year}']['path'])
        loc = np.searchsorted(encoded, keys[:,0].astype(np.int64)*len(codes)+keys[:,1])
        if not np.array_equal(encoded[loc], keys[:,0].astype(np.int64)*len(codes)+keys[:,1]): raise ValueError('STOP eval keys')
        keep = np.isin(dates[loc], selected_days)&(si[loc]<limit)
        ix = np.searchsorted(rows, loc[keep])
        original = np.load(b['files'][f'eval_{year}_B']['path'], mmap_mode='r')[keep]
        golden.append((actual[ix], original))
        reference_golden.append((expected[ix], original))
        eval_mapping[year]=(loc,keep,ix)
        eval_counts.append(dict(year=year, rows=int(keep.sum())))
    pd.DataFrame(metrics(np.concatenate([v[0] for v in golden]), np.concatenate([v[1] for v in golden]), names)).to_csv(out/'eval190_comparison.csv', index=False)
    reference_metrics=metrics(np.concatenate([v[0] for v in reference_golden]),np.concatenate([v[1] for v in reference_golden]),names)
    pd.DataFrame(reference_metrics).to_csv(out/'reference_rebuild_to_eval.csv',index=False)
    scores = []; identities = []
    for seed in (17, 29, 43):
        folder = BUNDLE/'fits'/f'fold2026-B-seed{seed}'
        manifest=json.loads((folder/'manifest.json').read_text())
        if manifest['state']!='COMPLETE':raise ValueError('STOP model not COMPLETE')
        for filename,info in manifest['files'].items():
            if sha256(folder/filename)!=info['sha256'] or (folder/filename).stat().st_size!=info['bytes']:
                raise ValueError('STOP original fit hash: '+str(seed)+' '+filename)
        model = lgb.Booster(model_file=str(folder/'model.txt'))
        if model.num_feature()!=190: raise ValueError('STOP model width')
        identities += [identity(folder/'model.txt'), identity(folder/'manifest.json')]
        p = model.predict(actual, num_threads=2)
        q = model.predict(expected, num_threads=2)
        scores.append((p,q))
    np.save(out/'scores_recomputed.npy',np.column_stack([p for p,q in scores]))
    np.save(out/'scores_reference.npy',np.column_stack([q for p,q in scores]))
    eval_positions=np.unique(np.concatenate([v[2] for v in eval_mapping.values()]))
    np.save(out/'model_eval_positions.npy',eval_positions)
    common=np.zeros(len(rows),bool);common[eval_positions]=True
    daily = []
    for day in selected_days:
        mask = (dates[rows]==day)&common
        ar = np.mean([pd.Series(p[mask]).rank(method='average',pct=True).to_numpy() for p,q in scores], axis=0)
        br = np.mean([pd.Series(q[mask]).rank(method='average',pct=True).to_numpy() for p,q in scores], axis=0)
        daily.append(dict(session=str(day), rows=int(mask.sum()), spearman=float(spearmanr(ar,br).statistic),
                          **{f'seed{seed}':float(spearmanr(scores[k][0][mask],scores[k][1][mask]).statistic) for k,seed in enumerate((17,29,43))}))
    pd.DataFrame(daily).to_csv(out/'daily_spearman.csv', index=False)
    # Literal stored eval scores in 2023/2024 came from fold2023/fold2024,
    # whereas Human selected fold2026 for this adapter. Report both comparisons
    # so a model change is never mislabeled as a feature-pipeline difference.
    stored_daily=[];stored_prediction_identities=[]
    for year,(loc,keep,ix) in eval_mapping.items():
        original_scores=[]
        for seed in (17,29,43):
            folder=BUNDLE/'fits'/f'fold{year}-B-seed{seed}'
            m=json.loads((folder/'manifest.json').read_text())
            info=identity(folder/'prediction.npy')
            if m['state']!='COMPLETE' or info['sha256']!=m['files']['prediction.npy']['sha256']:
                raise ValueError('STOP original stored score hash')
            stored_prediction_identities.append(info)
            original_scores.append(np.load(folder/'prediction.npy',mmap_mode='r')[keep])
        keyed_days=dates[loc[keep]]
        for day in np.unique(keyed_days):
            mask=keyed_days==day
            a=np.mean([pd.Series(p[ix[mask]]).rank(method='average',pct=True).to_numpy() for p,q in scores],axis=0)
            z=np.mean([pd.Series(v[mask]).rank(method='average',pct=True).to_numpy() for v in original_scores],axis=0)
            stored_daily.append(dict(session=str(day),rows=int(mask.sum()),candidate_fold=2026,reference_fold=year,
                                     same_weights=year==2026,spearman=float(spearmanr(a,z).statistic)))
    pd.DataFrame(stored_daily).to_csv(out/'daily_vs_stored_eval.csv',index=False)
    # Original stored 2026 eval scores verify same-weight/runtime replay exactly.
    original_score_checks = []
    keys = np.load(b['files']['keys_2026']['path'])
    loc = np.searchsorted(encoded, keys[:,0].astype(np.int64)*len(codes)+keys[:,1])
    keep = np.isin(dates[loc], selected_days)&(si[loc]<limit); ix = np.searchsorted(rows, loc[keep])
    for k, seed in enumerate((17,29,43)):
        stored = np.load(BUNDLE/'fits'/f'fold2026-B-seed{seed}'/'prediction.npy')[keep]
        original_score_checks.append(dict(seed=seed, rows=len(stored), max_abs_delta=float(np.max(np.abs(scores[k][1][ix]-stored)))))
    base_present = np.load(out/(prefix+'base_present.npy'),mmap_mode='r')
    base_observed = np.load(out/'base_observed_lagus.npy',mmap_mode='r')
    lineage=pd.DataFrame([dict(row=int(row), session=str(dates[row]), stock_id=str(codes[si[row]]),
        base_present=bool(base_present[row-start]),
        missing_base=json.dumps([names[j] for j in np.flatnonzero(~base_observed[row-start])]),
        missing_features=json.dumps([names[j] for j in np.flatnonzero(~np.isfinite(actual[k]))]),
        source_manifest='source_snapshot.json', monthly_input='admitted_tej_events.parquet',
        lagus_source_session=str(days[max(int(di[row])-1,0)]),
        helper_imputation_provenance='UNKNOWN_WHERE_LEGACY_HELPER_ALREADY_FILLED_VALUES') for k,row in enumerate(rows)])
    monthly_session=np.full(len(rows),-1,dtype=np.int32)
    ti=pd.DatetimeIndex(calendar).get_indexer(pd.DatetimeIndex(dates[rows]))
    for code,g in ev.groupby('stock_id',sort=False):
        loc=np.flatnonzero(lineage.stock_id.eq(str(code)))
        ix=np.searchsorted(g.session.to_numpy(),ti[loc],side='right')-1
        ok=ix>=0;monthly_session[loc[ok]]=g.session.to_numpy()[ix[ok]]
    lineage['monthly_effective_session']=monthly_session
    monthly_reasons={(str(r['stock_id']),int(r['session'])):r['reasons'] for r in meta.get('missing_reasons',[])}
    lineage['monthly_missing_reasons']=[json.dumps(monthly_reasons.get((str(code),int(session)),
        {'all':'NO_EFFECTIVE_EVENT'} if session<0 else {})) for code,session in zip(lineage.stock_id,monthly_session)]
    lineage.to_parquet(out/'row_lineage.parquet',index=False)
    write(out/'comparison.json', dict(status='PARTIAL_UNIVERSE_STOP' if limit<len(codes) else 'STOP' if any(c['bitwise_mismatch'] for c in columns) else 'EXACT_HISTORICAL_ONLY',
         stocks=limit,total_stocks=len(codes),whole_universe_admitted=limit==len(codes),
         rows=len(rows), dates=[str(d) for d in selected_days], columns=190,replay=identity(replay_path),start_row=start,
         mismatching_columns=[r['feature'] for r in columns if r['mismatch']],
         daily_spearman_min=min(r['spearman'] for r in daily), daily_spearman_mean=float(np.mean([r['spearman'] for r in daily])),
         threshold=.99, threshold_pass=all(r['spearman']>=.99 for r in daily),
         stored_eval_spearman_min=min(r['spearman'] for r in stored_daily),
         stored_eval_spearman_mean=float(np.mean([r['spearman'] for r in stored_daily])),
         stored_eval_threshold_pass=all(r['spearman']>=.99 for r in stored_daily),
         stored_prediction_identities=stored_prediction_identities,
         eval_counts=eval_counts, original_score_checks=original_score_checks,
         checked_inputs=checked_inputs, bundle=identity(BUNDLE/'bundle.json'),
         reference_rebuild_eval_mismatches=sum(r['mismatch'] for r in reference_metrics),
         model_identities=identities, feature_order=order, runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,lightgbm=lgb.__version__)))
    print('comparison rows',len(rows),'mismatching columns',sum(r['mismatch']>0 for r in columns),'min rho',min(r['spearman'] for r in daily),flush=True)


def helper_check(out):
    """Hold raw fixed, swap only the exact old helper from Git history."""
    names = live.feature_names()[:48]
    cache = SOURCE/'Data/v7_prepared_20260911/.prepare-cache'
    # Recover exactly the prepared helper bytes, without checking out or changing
    # repository source. Compare one variable (helper) at fixed current raw.
    old_commit = '55e5ac25bd4bd4fdc7f563dfefe9f63c2e522161'
    raw = subprocess.check_output(['git','show',old_commit+':V6/marketmamba/data/feature_engineer.py'])
    expected_hash = json.loads((cache/'identity.json').read_text())['identity']['helpers']['feature_engineer.py']
    if hashlib.sha256(raw).hexdigest()!=expected_hash: raise ValueError('STOP old helper identity')
    namespace = {'__name__':'f2_frozen_feature_helper'}
    exec(compile(raw,'<prepared-feature-helper>','exec'), namespace)
    specimens = ['1101','2330','2454','2603','2881']
    frames = live.load_sources(out/'source-snapshot', specimens)
    calendar = np.load(BUNDLE/'calendar.npy')
    as_of=np.load(SHARED/'dates.npy',mmap_mode='r')[-1]
    old = live.replay_base(frames,calendar,as_of,build_function=namespace['build_features'])
    new = live.replay_base(frames,calendar,as_of)
    if not old[['Date','stock_id']].equals(new[['Date','stock_id']]):raise ValueError('STOP helper key mismatch')
    helper_comparison = metrics(old[names].to_numpy(np.float32),new[names].to_numpy(np.float32),names)
    write(out/'helper_equivalence.json',dict(old_helper_commit=old_commit,old_helper_sha256=expected_hash,
        current_helper=identity(Path(__file__).resolve().parents[1]/'V6/marketmamba/data/feature_engineer.py'),
        specimens=specimens,rows=len(old),columns=48,comparison=helper_comparison,
        mismatches=sum(r['mismatch'] for r in helper_comparison)))
    print('helper check rows',len(old),'mismatches',sum(r['mismatch'] for r in helper_comparison),flush=True)


def macro_probe(out):
    """One-variable source probe, never a stale-source production fallback."""
    names=live.feature_names()[:48]
    prepared=SOURCE/'Data/v7_prepared_20260911/.prepare-cache'
    frozen=json.loads((prepared/'identity.json').read_text())['identity']
    path=SOURCE/'Data/v7_through_20260911/processed_v6/macro_raw.parquet'
    if sha256(path)!=frozen['sources']['macro_raw.parquet']:raise ValueError('STOP old macro identity')
    calendar=np.load(BUNDLE/'calendar.npy')
    dates=np.load(SHARED/'dates.npy',mmap_mode='r');si=np.load(SHARED/'stock_idx.npy',mmap_mode='r')
    loc=np.flatnonzero(si==0)
    frames=live.load_sources(out/'source-snapshot',['1101'])
    current=live.replay_base(frames,calendar,dates[-1])
    frames['macro']=pd.read_parquet(path)
    restored=live.replay_base(frames,calendar,dates[-1])
    member=pd.DataFrame(dict(session=dates[loc],stock_id='1101'))
    a=live.materialize_base(current,member);b=live.materialize_base(restored,member)
    oracle=np.load('/home/frank/projects/ruflo-evaluation/pilot09/marketmamba/.local-data/matrices/E5/X.npy',mmap_mode='r')[loc]
    if not np.array_equal(a['dates'],dates[loc]) or not np.array_equal(b['dates'],dates[loc]):raise ValueError('STOP macro probe keys')
    records=[]
    for group,folder in [('code','V6/experimental'),('helpers','V6/marketmamba/data')]:
        for filename,digest in frozen[group].items():
            p=Path(__file__).resolve().parents[1]/folder/filename
            if p.exists():records.append(dict(group=group,name=filename,**identity(p),matches_prepared=sha256(p)==digest))
    write(out/'macro_source_probe_unlagged_reference.json',dict(classification='DIAGNOSTIC_ONLY_NOT_SOURCE_SELECTION',stock_id='1101',rows=len(loc),
        frozen_macro=identity(path),current_macro=identity(out/'source-snapshot/macro_raw.parquet'),
        current_to_unlagged_e5=metrics(a['X'],oracle,names),restored_macro_to_unlagged_e5=metrics(b['X'],oracle,names),
        changed_by_macro=metrics(a['X'],b['X'],names),code_identity_comparison=records))
    print('macro probe rows',len(loc),'current mismatches',sum(r['mismatch'] for r in metrics(a['X'],oracle,names)),
          'old macro mismatches',sum(r['mismatch'] for r in metrics(b['X'],oracle,names)),flush=True)


def lagus_check(out):
    """Independently reproduce the frozen full X from its unlagged E5 matrix."""
    base=Path('/home/frank/projects/ruflo-evaluation/pilot09/marketmamba/.local-data/matrices/E5')
    info=identity(base/'X.npy')
    if info['sha256']!='67358805f50b0dafaf70c29971def766191f537042cd1dc48518e2f45df18aed':
        raise ValueError('STOP original unlagged E5 identity')
    axes_info=[]
    for name in ('dates.npy','stock_ids.npy','end_indices.npy'):
        a,b=identity(base/name),identity(SHARED/name)
        if a['sha256']!=b['sha256']:raise ValueError('STOP E5/shared axis '+name)
        axes_info.extend([a,b])
    ends=np.load(SHARED/'end_indices.npy');di=np.repeat(np.arange(len(ends)),np.diff(ends,prepend=0))
    days=np.load(SHARED/'dates.npy',mmap_mode='r')[ends-1]
    values=np.load(base/'X.npy',mmap_mode='r')
    target=np.lib.format.open_memmap(out/'lagus_oracle_rebuilt.npy',mode='w+',dtype=np.float32,shape=values.shape)
    live.lag_us_features(values,di,days,out=target);target.flush()
    rebuilt=identity(out/'lagus_oracle_rebuilt.npy');reference=identity(SHARED/'X.npy')
    exact=rebuilt['sha256']==reference['sha256']
    write(out/'lagus_validation.json',dict(status='EXACT_FULL_X' if exact else 'STOP',rows=len(values),columns=48,
        source=info,target=reference,output=rebuilt,axes=axes_info,original_script_recovered=False,
        source_authority='Frozen shared X byte oracle; original script provenance remains STOP'))
    if not exact:raise ValueError('STOP lagus full-X byte mismatch')
    print('lagus full X byte exact',exact,'rows',len(values),'columns',48,flush=True)


def cache_check(out):
    """Validate the original cache stage independently of live raw replay."""
    dates, si, codes, di, days = axes()
    rows = np.flatnonzero(np.isin(dates,selected_sessions(days)))
    names = live.feature_names()[:48]
    cache = SOURCE/'Data/v7_prepared_20260911/.prepare-cache'
    cached = np.full((len(rows), 48), np.nan, np.float32)
    files = []
    for sid in np.unique(si[rows]):
        code = str(codes[sid]); path = cache/(hashlib.sha256(code.encode()).hexdigest()+'.parquet')
        loc = np.flatnonzero(si[rows]==sid)
        if not path.exists(): continue
        f = pd.read_parquet(path,columns=['Date','stock_id']+names)
        f['Date'] = pd.to_datetime(f.Date)
        wanted = dates[rows[loc]]
        f = f.loc[f.Date.isin(pd.DatetimeIndex(wanted))]
        m = live.materialize_base(f, pd.DataFrame(dict(session=wanted,stock_id=code)))
        ix = np.searchsorted(wanted, m['dates'])
        cached[loc[ix]] = m['X']
        info=identity(path)
        record=json.loads(path.with_suffix('.json').read_text())
        if info['sha256']!=record['sha256']:raise ValueError('STOP original stock cache hash')
        files.extend([info,identity(path.with_suffix('.json'))])
    unlagged=Path('/home/frank/projects/ruflo-evaluation/pilot09/marketmamba/.local-data/matrices/E5/X.npy')
    expected = np.load(unlagged, mmap_mode='r')[rows]
    pd.DataFrame(metrics(cached, expected, names)).to_csv(out/'prepared_to_unlagged_e5.csv',index=False)
    np.save(out/'cached_base48_selected.npy',cached);np.save(out/'cache_selected_rows.npy',rows)
    write(out/'cache_validation.json',dict(cache_files=files,unlagged_e5=identity(unlagged),rows=len(rows),
          mismatches=sum(r['mismatch'] for r in metrics(cached,expected,names))))
    print('cache rows',len(rows),'unlagged E5 mismatches',sum(r['mismatch'] for r in metrics(cached,expected,names)),flush=True)


def attribution(out):
    """Separate frozen-cache identity from raw/helper replay drift."""
    rows=np.load(out/'selected_rows.npy');cache_rows=np.load(out/'cache_selected_rows.npy')
    ix=np.searchsorted(cache_rows,rows)
    if np.any(ix>=len(cache_rows)) or not np.array_equal(rows,cache_rows[ix]):raise ValueError('STOP attribution cache keys')
    names=live.feature_names()[:48]
    cache=SOURCE/'Data/v7_prepared_20260911/.prepare-cache'
    cached=np.load(out/'cached_base48_selected.npy')[ix]
    validation=json.loads((out/'cache_validation.json').read_text())
    files=validation['cache_files'];unlagged=Path(validation['unlagged_e5']['path'])
    expected=np.load(unlagged,mmap_mode='r')[rows]
    result=json.loads((out/'comparison.json').read_text());start=result.get('start_row',0)
    replay_info=json.loads(Path(result['replay']['path']).read_text())
    prefix=replay_info.get('file_prefix','support_' if start else '')
    current = np.load(out/(prefix+'recomputed_base48.npy'), mmap_mode='r')[rows-start]
    pd.DataFrame(metrics(current, cached, names)).to_csv(out/'raw_to_prepared.csv',index=False)
    helper=json.loads((out/'helper_equivalence.json').read_text())
    historical_root=SOURCE/'Data/v7_through_20260911/processed_v6'
    frozen=json.loads((cache/'identity.json').read_text())['identity']['sources']
    historical_sources=[]
    for record in json.loads((out/'source_inventory.json').read_text()):
        path=historical_root/record['file']
        if path.exists():
            info=identity(path)
            historical_sources.append(dict(**info,matches_prepared=info['sha256']==frozen.get(path.name),
                                           matches_operational_snapshot=info['sha256']==record['sha256']))
    write(out/'attribution.json',dict(cache_files=files, helper_equivalence=identity(out/'helper_equivalence.json'),
        historical_t2_root=str(historical_root),historical_t2_sources=historical_sources,
        unlagged_e5=identity(unlagged),prepared_unlagged_e5_mismatches=int(sum(r['mismatch'] for r in metrics(cached,expected,names))),
        raw_prepared_mismatches=int(sum(r['mismatch'] for r in metrics(current,cached,names)))))
    print('attribution cache/unlagged-E5 mismatches',sum(r['mismatch'] for r in metrics(cached,expected,names)),
          'helper mismatches',helper['mismatches'],flush=True)


def verify(out):
    """Re-read final outputs and verify the private artifact identities."""
    from scipy.stats import spearmanr
    snap=json.loads((out/'source_snapshot.json').read_text())
    result=json.loads((out/'comparison.json').read_text())
    replay_info=json.loads(Path(result['replay']['path']).read_text())
    checked=[]
    for record in snap['files']+replay_info['files']+result['checked_inputs']+result['model_identities']+result['stored_prediction_identities']:
        p=Path(record['path'])
        if sha256(p)!=record['sha256'] or p.stat().st_size!=record['bytes']:
            raise ValueError('STOP changed artifact: '+str(p))
        checked.append(record['path'])
    actual=np.load(out/'B190_recomputed.npy',mmap_mode='r')
    expected=np.load(out/'B190_expected.npy',mmap_mode='r')
    if actual.shape!=expected.shape or actual.shape[1]!=190:raise ValueError('STOP output shape')
    columns=metrics(actual,expected,result['feature_order'])
    stored=pd.read_csv(out/'column_comparison.csv',float_precision='round_trip')
    for j,row in enumerate(columns):
        for key in ('mismatch','exact_ratio','max_abs_delta','missing_pattern_difference'):
            a,b=row[key],stored.iloc[j][key]
            if not (a==b or (pd.isna(a) and pd.isna(b))):raise ValueError('STOP column report '+key)
    rows=np.load(out/'selected_rows.npy')
    dates=np.load(SHARED/'dates.npy',mmap_mode='r')[rows]
    p=np.load(out/'scores_recomputed.npy');q=np.load(out/'scores_reference.npy')
    daily=pd.read_csv(out/'daily_spearman.csv',float_precision='round_trip')
    if p.shape!=q.shape or p.shape!=(len(rows),3) or len(daily)!=30:raise ValueError('STOP score axes')
    common=np.zeros(len(rows),bool);common[np.load(out/'model_eval_positions.npy')]=True
    for _,row in daily.iterrows():
        keep=(dates==np.datetime64(row.session,'D'))&common
        a=np.mean([pd.Series(p[keep,j]).rank(method='average',pct=True).to_numpy() for j in range(3)],axis=0)
        b=np.mean([pd.Series(q[keep,j]).rank(method='average',pct=True).to_numpy() for j in range(3)],axis=0)
        rho=float(spearmanr(a,b).statistic)
        if rho!=row.spearman:raise ValueError('STOP daily Spearman report')
    if (out/'manifest.json').exists():
        sealed=json.loads((out/'manifest.json').read_text())
        for record in sealed['artifacts']+[sealed['validation']]:
            if sha256(record['path'])!=record['sha256']:raise ValueError('STOP sealed artifact changed')
        print('sealed attempt reverified read-only',len(actual),'rows',flush=True)
        return
    artifacts=[]
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name not in ('manifest.json','validation.json'):
            artifacts.append(identity(path))
    root=Path(__file__).resolve().parents[1]
    write(out/'validation.json',dict(status='VERIFIED_DIAGNOSTIC_ONLY',checked_references=len(checked),
          output_rows=len(actual),columns=190,days=30,column_metrics_recomputed=190,daily_correlations_recomputed=30,
          latest=json.loads((out/'latest.json').read_text())['status'],acceptance=False,
          stocks=result.get('stocks'),total_stocks=result.get('total_stocks'),whole_universe_admitted=result.get('whole_universe_admitted',False)))
    write(out/'manifest.json',dict(classification='GENERATED',evidence_class='EXPOSED_HISTORICAL_DIAGNOSTIC_ONLY / RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED',
          source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          worktree=str(root),data_realpath=str(RAW.resolve()),runtime_data_root=os.environ.get('MARKETMAMBA_DATA_ROOT'),
          observed_at=pd.Timestamp.now(tz='Asia/Taipei').isoformat(),
          contract=identity(root/'tasks/spec-step3-monthly-revenue-h20-20261126.md'),
          decision=identity(root/'tasks/decision-live-reference-20261128.md'),
          code=[identity(root/f) for f in ('tools/live_reference_features.py','tools/live_reference_f2_audit.py','tests/test_live_reference_features.py',
               'V6/research_lab/c0plus.py','tools/step3.py','tools/step3_prepare.py','tools/step3_runner.py','V6/experimental/v7_integrated_train.py',
               'V6/experimental/v7_integrated_data_quality.py','V6/experimental/v7_integrated_point_in_time.py','V6/experimental/v7_corrected_e5_matrix.py','V6/marketmamba/data/feature_engineer.py')],
          artifacts=artifacts,validation=identity(out/'validation.json'),model_identities=result['model_identities'],
          acceptance=False,strict_pit='STOP',production='NOT_DEPLOYED',cpu_only=True,no_training=True))
    print('verified references',len(checked),'rows',len(actual),'columns',190,'days',30,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['inventory','snapshot','latest','replay','replay_support','support_probe','replay_context','context_probe','freeze_batches','prepare_monthly','partial_diagnostic','compare','helper_check','macro_probe','lagus_check','cache_check','attribution','verify']);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();logging.disable(logging.WARNING)
    private = SOURCE/'.artifacts/live-reference'
    if not a.out.absolute().is_relative_to(private) or a.out.resolve()!=a.out.absolute() or a.out.absolute()==private:
        raise ValueError('STOP private output namespace/symlink')
    if (a.out/'manifest.json').exists() and a.stage!='verify':raise ValueError('STOP sealed attempt is immutable')
    a.out.mkdir(parents=True,exist_ok=True)
    globals()[a.stage](a.out)


if __name__=='__main__':main()
