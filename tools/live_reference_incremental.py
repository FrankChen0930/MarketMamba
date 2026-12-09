"""Sealed raw-prefix reuse for reference-only CPU replay; no runtime mutation.

CORE's recursive EWM and cumulative/rolling floating-point state require the
entire intersecting price segment. Never substitute a finite lookback for it.
The narrow builder omits only excluded financial outputs, using original helpers.
"""
from __future__ import annotations
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from tools import live_reference_features as live
from tools.step3 import sha256

# Explicit source semantics: a global feed stays global even if its vendor
# schema happens to contain a stock_id column. Unknown feeds fail globally.
STOCK_SOURCES=frozenset(('prices','inst','margin','per','securities','market_value',
    'daytrade','holdings','revenue','financials','balance_sheet','cashflow',
    'dividend','foreign_shareholding'))

# These sources are still hashed, date-validated and compared for invalidation.
# None of their outputs enter the frozen 48; avoid per-segment context copies.
EXCLUDED_CONTEXT_SOURCES=frozenset(('per','revenue','financials','balance_sheet','cashflow','dividend'))
STOCK_REPAIR_SESSIONS = 20


def exact_rows(a, b):
    """Preserve row order/schema/nulls, including signed zero and NaN payloads."""
    a=a.reset_index(drop=True);b=b.reset_index(drop=True)
    if not a.equals(b) or not a.dtypes.equals(b.dtypes):return False
    for c in a:
        if a[c].dtype.kind in 'fciuMmb' and a[c].to_numpy().tobytes()!=b[c].to_numpy().tobytes():return False
    return True


def macro_history(a, b):
    """Certify macro's causal row axis; column order/NaN payloads are unused.

    Do NOT sort rows: the frozen helper calls pct_change before its merge.
    Dtype changes and duplicate/nonmonotonic dates remain unproven (full).
    """
    if set(a.columns)!=set(b.columns) or 'Date' not in a:return None
    a=a.reindex(columns=sorted(a.columns)).reset_index(drop=True).copy()
    b=b.reindex(columns=sorted(b.columns)).reset_index(drop=True).copy()
    if not a.dtypes.equals(b.dtypes):return None
    for f in (a,b):
        if f.Date.isna().any() or f.Date.duplicated().any() or not f.Date.is_monotonic_increasing:return None
        if not pd.api.types.is_datetime64_any_dtype(f.Date):return None
        for c in f:
            if f[c].dtype.kind=='f':f.loc[f[c].isna(),c]=np.nan
    if not a.Date.equals(b.Date):return None
    return a,b


def stock_revision_start(a, b):
    """Earliest changed key/value on a certified per-stock causal date axis.

    Duplicate dates (e.g. unproven long-form sources), dtype/schema drift and
    row permutation stay full. Compare primitive bits without dtype promotion.
    """
    if list(a.columns) != list(b.columns) or not a.dtypes.equals(b.dtypes):
        return None
    dc = next((c for c in ('Date', 'date', 'Week') if c in a), None)
    if dc is None:
        return None
    axes = []
    for frame in (a, b):
        if not pd.api.types.is_datetime64_any_dtype(frame[dc]):
            return None
        axis = pd.DatetimeIndex(frame[dc])
        if axis.hasnans or axis.has_duplicates or not axis.is_monotonic_increasing:
            return None
        axes.append(axis)
    x, y = axes
    changed_dates = x.symmetric_difference(y)
    common = x.intersection(y, sort=False)
    if len(common):
        ai, bi = x.get_indexer(common), y.get_indexer(common)
        changed = np.zeros(len(common), dtype=bool)
        for c in a:
            av = a[c].iloc[ai].reset_index(drop=True)
            bv = b[c].iloc[bi].reset_index(drop=True)
            if av.dtype.kind in 'fciuMmb':
                ab = av.to_numpy().view(np.uint8).reshape(len(common), -1)
                bb = bv.to_numpy().view(np.uint8).reshape(len(common), -1)
                changed |= np.any(ab != bb, axis=1)
            else:
                changed |= ~(av.eq(bv) | (av.isna() & bv.isna())).fillna(False).to_numpy(dtype=bool)
        changed_dates = changed_dates.union(common[changed])
    return changed_dates.min() if len(changed_dates) else None


def compare_frames(old, new, cutoff, codes, *, revision_starts=None,
                   stock_revision_starts=None, repair_floor=None):
    reasons={str(c):[] for c in codes}
    for name in sorted(set(old)|set(new)):
        a=old.get(name);b=new.get(name)
        if a is None and b is None:continue
        if a is None or b is None:
            for r in reasons.values():r.append(name+':SOURCE_SET_CHANGED')
            continue
        def historical(f):
            dc=next((c for c in ('Date','date','Week') if c in f),None)
            return f if dc is None else f.loc[pd.to_datetime(f[dc])<=pd.Timestamp(cutoff)]
        a=historical(a);b=historical(b)
        if name in STOCK_SOURCES and 'stock_id' in a and 'stock_id' in b:
            ai=a.groupby(a.stock_id.astype(str),sort=False).indices
            bi=b.groupby(b.stock_id.astype(str),sort=False).indices
            for c in reasons:
                x,y=a.iloc[ai.get(c,[])],b.iloc[bi.get(c,[])]
                if not exact_rows(x,y):
                    first = stock_revision_start(x,y) if stock_revision_starts is not None and repair_floor is not None else None
                    if first is not None and first >= pd.Timestamp(repair_floor):
                        first = str(first.date())
                        stock_revision_starts[c] = min(first, stock_revision_starts.get(c,first))
                    else:
                        reasons[c].append(name+':STOCK_HISTORY_CHANGED')
        elif name=='macro' and revision_starts is not None and (pair:=macro_history(a,b)) is not None:
            a,b=pair
            if not exact_rows(a,b):
                # Find the FIRST semantic row, including signed zero. All
                # dependent columns are causal except segment-local fallback
                # selection, which rebuild's prefix guard independently checks.
                changed=np.zeros(len(a),bool)
                for c in a:
                    x=a[c].to_numpy();y=b[c].to_numpy()
                    if x.dtype.kind in 'fciuMmb':
                        changed |= np.any(x.view(np.uint8).reshape(len(x),-1)!=y.view(np.uint8).reshape(len(y),-1),axis=1)
                    else:
                        changed |= ~(a[c].eq(b[c]) | (a[c].isna() & b[c].isna())).to_numpy()
                revision_starts.append(str(pd.Timestamp(a.loc[changed,'Date'].min()).date()))
        elif not exact_rows(a,b):
            for r in reasons.values():r.append(name+':GLOBAL_HISTORY_CHANGED')
    # A new member has no certified raw prefix, irrespective of other sources.
    stocks=set() if old.get('prices') is None else set(old['prices'].stock_id.astype(str))
    if 'prices' in old or 'prices' in new:
        for c in reasons:
            if c not in stocks:reasons[c].append('NEW_STOCK')
    return reasons


def kept_build(**kw):
    """Exact retained-48 path; keep recursive state, skip excluded Group C.

    Market_Cap_Log is overwritten by replay_base's original PIT aligner.
    No financial output feeds the retained technical/macro columns.
    """
    from marketmamba.data import feature_engineer as fe
    f=kw['df_price'].copy();f['Date']=pd.to_datetime(f.Date)
    f=f.sort_values(['stock_id','Date']).reset_index(drop=True)
    f=fe._add_price_momentum_features(f)
    f=fe._merge_institutional(f,kw.get('df_inst'))
    f=fe._merge_margin(f,kw.get('df_margin'))
    f=fe._add_technical_b_features(f)
    f=fe._merge_daytrade(f,kw.get('df_daytrade'))
    f=fe._merge_holdings(f,kw.get('df_holdings'))
    f=fe._merge_securities(f,kw.get('df_securities'))
    f=fe._merge_foreign_shareholding(f,kw.get('df_foreign_shareholding'))
    f=fe._merge_macro(f,kw.get('df_macro'),kw.get('df_fear_greed'),kw.get('df_business_indicator'),
                     kw.get('df_fed_rate'),kw.get('df_futures_inst'),kw.get('df_options_inst'))
    f=fe._add_rs_features(f)
    f['Market_Cap_Log']=np.nan
    return f[['Date','stock_id']+live.feature_names()[:48]]


def tail_context(frames, days, required_from):
    """Drop expired price segments before gap_safe_features builds source context.

    Use the original quarantine and raw calendar to find boundaries. Retain
    every row of every intersecting valid segment; never trim a continuous
    segment to a finite lookback. All non-price source history stays intact.
    """
    result=live.clip_sources(frames,days[-1])
    price=live.numeric_prices(result['prices'],days)
    pieces=[];axis=pd.DatetimeIndex(days)
    for _,group in price.loc[price.observation_valid].groupby('stock_id',sort=False):
        group=group.sort_values('Date');positions=axis.get_indexer(group.Date)
        if (positions<0).any():raise ValueError('STOP tail context calendar')
        boundaries=np.r_[0,np.flatnonzero(np.diff(positions)!=1)+1,len(group)]
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            segment=group.iloc[a:b]
            if len(segment) and segment.Date.max()>=pd.Timestamp(required_from):pieces.append(segment)
    result['prices']=pd.concat(pieces,ignore_index=True) if pieces else price.iloc[:0].copy()
    return result


def rebuild(frames, days, membership, prefix, cutoff, reasons, *, required_from=None,
            stock_required_from=None):
    """Replay from a proven causal revision boundary, with whole segments.

    Deep/unproven stock revisions and unproven global feeds rebuild fully. EWM is
    price-only, but retains its complete intersecting segment even on repairs.
    """
    if stock_required_from:
        # Group by causal boundary; each stock keeps its own sealed prefix.
        # The existing path still rebuilds whole intersecting price segments
        # and guards actual prefix bytes, including noncausal helper fallbacks.
        groups = {}
        for code in membership.stock_id.astype(str).unique():
            boundary = stock_required_from.get(code) if not reasons[code] else None
            if required_from is not None:
                boundary = min(str(pd.Timestamp(required_from).date()), boundary) if boundary else required_from
            groups.setdefault(boundary, []).append(code)
        chunks = []
        for boundary, codes in groups.items():
            subset = {k:(v.loc[v.stock_id.astype(str).isin(codes)].copy()
                         if v is not None and 'stock_id' in v else v) for k,v in frames.items()}
            chunks.append(rebuild(subset, days, membership.loc[membership.stock_id.astype(str).isin(codes)],
                prefix.loc[prefix.stock_id.astype(str).isin(codes)], cutoff,
                {c:reasons[c] for c in codes}, required_from=boundary))
        return pd.concat(chunks,ignore_index=True).sort_values(['Date','stock_id']).reset_index(drop=True)
    if required_from is not None:
        cutoff=min(pd.Timestamp(cutoff),pd.Timestamp(required_from)-pd.Timedelta(days=1))
    membership=membership.copy();membership['Date']=pd.to_datetime(membership.Date).astype('datetime64[ns]')
    prefix=prefix.copy();prefix['Date']=pd.to_datetime(prefix.Date).astype('datetime64[ns]')
    if membership.duplicated(['Date','stock_id']).any():raise ValueError('STOP duplicate incremental membership')
    # build_arrays uses an INNER join: quarantined/missing price observations
    # are absent rows, not synthetic zero vectors. Certify exactly that key set.
    prices=live.numeric_prices(live.clip_sources(frames,days[-1])['prices'],days)
    valid=prices.loc[prices.observation_valid,['Date','stock_id']].copy()
    valid['Date']=pd.to_datetime(valid.Date).astype('datetime64[ns]')
    membership=membership.merge(valid,on=['Date','stock_id'],how='inner',validate='one_to_one').sort_values(['Date','stock_id']).reset_index(drop=True)
    codes=membership.stock_id.astype(str).unique()
    if membership.empty:raise ValueError('BLOCK no valid price segments')
    chunks=[]
    for full in (True,False):
        selected=[c for c in codes if bool(reasons[str(c)])==full]
        if not selected:continue
        sub={k:(None if k in EXCLUDED_CONTEXT_SOURCES else
                v.loc[v.stock_id.astype(str).isin(selected)].copy() if v is not None and 'stock_id' in v else v)
             for k,v in frames.items()}
        member=membership.loc[membership.stock_id.astype(str).isin(selected)]
        if not full:
            reused=prefix.loc[(prefix.Date<=pd.Timestamp(cutoff)) & prefix.stock_id.astype(str).isin(selected)].reset_index(drop=True)
            expected=member.loc[member.Date<=pd.Timestamp(cutoff),['Date','stock_id']].reset_index(drop=True)
            if not reused[['Date','stock_id']].equals(expected):raise ValueError('STOP incremental prefix membership')
            chunks.append(reused)
            member=member.loc[member.Date>pd.Timestamp(cutoff)]
            if member.empty:continue
        required=None if full else pd.Timestamp(cutoff)+pd.Timedelta(days=1)
        unsafe=set()
        def guarded_build(**kwargs):
            f=kept_build(**kwargs)
            before=f.loc[f.Date<=pd.Timestamp(cutoff)].copy()
            before['Date']=pd.to_datetime(before.Date).astype('datetime64[ns]')
            if len(before):
                cols=[c for c in live.feature_names()[:48] if c!='Market_Cap_Log']
                # Original helper contains data-dependent fallback choices.
                # Certify its actual extended segment prefix before reuse,
                # rather than assuming an appended row cannot change a branch.
                joined=before.merge(prefix,on=['Date','stock_id'],suffixes=('_new','_old'),validate='one_to_one')
                x=joined[[c+'_new' for c in cols]].to_numpy(np.float32,copy=True)
                x[~np.isfinite(x)]=0.
                y=joined[[c+'_old' for c in cols]].to_numpy(np.float32)
                bad=np.any(x.view(np.uint32)!=y.view(np.uint32),axis=1)
                unsafe.update(joined.loc[bad,'stock_id'].astype(str))
            return f
        if not full:sub=tail_context(sub,days,required)
        base=(live.replay_base(sub,days,days[-1],required_from=required,build_function=kept_build if full else guarded_build)
              if full or len(sub['prices']) else pd.DataFrame(columns=['Date','stock_id']+live.feature_names()[:48]))
        if unsafe:
            for c in unsafe:reasons[c].append('NONCAUSAL_HELPER_PREFIX_CHANGED')
            print('FULL STOCK REBUILD reason NONCAUSAL_HELPER_PREFIX_CHANGED count',len(unsafe),flush=True)
            return rebuild(frames,days,membership,prefix,cutoff,reasons)
        mat=live.materialize_base(base,member.rename(columns={'Date':'session'}))
        f=pd.DataFrame(mat['X'],columns=live.feature_names()[:48])
        f.insert(0,'stock_id',mat['stock_ids']);f.insert(0,'Date',pd.to_datetime(mat['dates']))
        chunks.append(f)
    result=pd.concat(chunks,ignore_index=True).sort_values(['Date','stock_id']).reset_index(drop=True)
    result['Date']=pd.to_datetime(result.Date).astype('datetime64[ns]')
    if not result[['Date','stock_id']].equals(membership[['Date','stock_id']].reset_index(drop=True)):
        raise ValueError('STOP incremental output membership')
    return result


def verify_record(record):
    if sha256(record['path'])!=record['sha256']:raise ValueError('STOP incremental sealed identity '+record['path'])


def plan(out, previous):
    """Only a fully sealed baseline may establish reusable raw prefixes."""
    from tools import live_reference_train as train
    started=time.monotonic();out=Path(out);previous=Path(previous)
    complete=json.loads((previous/'matrix_complete.json').read_text())
    if complete['status']!='COMPLETE':raise ValueError('STOP incremental incomplete baseline')
    verify_record(complete['sources'])
    for r in complete['files']:verify_record(r)
    for name in ('raw_calendar.npy','codes.npy','base48.npy','B190.npy','keys.parquet'):
        record=next(r for r in complete['files'] if Path(r['path']).name==name)
        if Path(record['path']).resolve()!=(previous/name).resolve():raise ValueError('STOP baseline payload path')
    repo=Path(__file__).resolve().parents[1]
    for rel in train.NUMERIC_IMPLEMENTATION:
        record=next(r for r in complete['implementation'] if r['path'].endswith('/'+rel))
        if sha256(repo/rel)!=record['sha256']:raise ValueError('STOP incremental numeric implementation '+rel)
    # New baselines additionally seal this adapter; legacy baseline semantics
    # are certified by the complete original numerical implementation above.
    for r in complete['implementation']:
        if r['path'].endswith('/tools/live_reference_incremental.py') and sha256(__file__)!=r['sha256']:
            raise ValueError('STOP incremental adapter implementation')
    old_days=np.load(previous/'raw_calendar.npy');days=np.load(out/'raw_calendar.npy')
    cutoff=pd.Timestamp(old_days[-1]);codes=np.load(out/'codes.npy').astype(str)
    if not np.array_equal(old_days,days[days<=cutoff.to_datetime64()]):raise ValueError('STOP incremental calendar prefix')
    a=json.loads((previous/'sources.json').read_text());b=json.loads((out/'sources.json').read_text())
    old={r['name']:r for r in a['files']};new={r['name']:r for r in b['files']}
    reasons={c:[] for c in codes};revision_starts=[];stock_starts={}
    calendar=pd.DatetimeIndex(np.load(out/'raw_calendar.npy'))
    history=calendar[calendar<=cutoff]
    if not len(history):raise ValueError('STOP missing stock repair calendar')
    repair_floor=history[max(0,len(history)-STOCK_REPAIR_SESSIONS)]
    for name in sorted(set(old)|set(new)):
        x=old.get(name,{}).get('snapshot');y=new.get(name,{}).get('snapshot')
        if x:verify_record(x)
        if y:verify_record(y)
        if x and y and x['sha256']==y['sha256']:continue
        frames=[pd.read_parquet(r['path']) if r else None for r in (x,y)]
        changed=compare_frames({name:frames[0]},{name:frames[1]},cutoff,codes,revision_starts=revision_starts,
            stock_revision_starts=stock_starts,repair_floor=repair_floor)
        for c in codes:reasons[c].extend(r for r in changed[c] if r!='NEW_STOCK')
    # The axes, rather than source presence, define admission; no new cohort.
    old_codes=set(np.load(previous/'codes.npy').astype(str))
    for c in codes:
        if c not in old_codes:reasons[c].append('NEW_STOCK')
    # Non-causal generic holdings fallback can choose its column from a future
    # nonzero observation. Recompute rather than certify this unknown branch.
    h=new.get('holdings',{}).get('snapshot')
    if h:
        import pyarrow.parquet as pq
        if 'Retail_Hold_Ratio' not in pq.read_schema(h['path']).names:
            for r in reasons.values():r.append('holdings:UNPROVEN_FALLBACK')
    replay=previous/'replay_complete.json'
    sealed=json.loads(replay.read_text())
    if sealed['status']!='COMPLETE':raise ValueError('STOP incremental incomplete replay')
    proof=dict(status='COMPLETE',previous=str(previous),cutoff=str(cutoff.date()),
               sources=train.identity(out/'sources.json'),baseline=train.identity(previous/'matrix_complete.json'),
               replay=train.identity(replay),implementation=train.identity(Path(__file__)),reasons=reasons,
               required_from=min(revision_starts) if revision_starts else None,
               stock_required_from={c:d for c,d in stock_starts.items() if not reasons[c]},
               stock_repair_sessions=STOCK_REPAIR_SESSIONS,stock_repair_floor=str(repair_floor.date()),
               inputs=[train.identity(out/p) for p in ('axes.json','raw_calendar.npy','codes.npy','membership.parquet')],
               seconds=round(time.monotonic()-started,3))
    train.write_json(out/'incremental_plan.json',proof)
    full=sum(bool(r) for r in reasons.values())
    print('incremental plan',json.dumps(dict(full=full,tail=len(codes)-full,seconds=proof['seconds'],
          required_from=proof['required_from'],reasons=sorted(set(r for rs in reasons.values() for r in rs)))),flush=True)
    return proof


def prefix_for(proof, codes):
    verify_record(proof['baseline']);verify_record(proof['replay']);verify_record(proof['implementation'])
    records=json.loads(Path(proof['replay']['path']).read_text())['batches']
    previous=Path(proof['previous']);old_codes=np.load(previous/'codes.npy').astype(str)
    wanted=set(codes);frames=[]
    if len(records)!=len(range(0,len(old_codes),32)):raise ValueError('STOP incremental batch inventory')
    for begin,r in zip(range(0,len(old_codes),32),records):
        if Path(r['path']).stem!=f'{begin:04d}':raise ValueError('STOP incremental batch order')
        selected=wanted & set(old_codes[begin:begin+32])
        if not selected:continue
        verify_record(r);marker=json.loads(Path(r['path']).read_text())
        if marker['status']!='COMPLETE' or marker['source_identity']!=sha256(previous/'sources.json'):
            raise ValueError('STOP incremental batch identity')
        verify_record(marker['file'])
        f=pd.read_parquet(marker['file']['path'])
        frames.append(f.loc[f.stock_id.astype(str).isin(selected)])
    if not frames:return pd.DataFrame(columns=['Date','stock_id']+live.feature_names()[:48])
    f=pd.concat(frames,ignore_index=True);f['Date']=pd.to_datetime(f.Date).astype('datetime64[ns]')
    return f.sort_values(['Date','stock_id']).reset_index(drop=True)


def prepare_plan(out, previous):
    """Immutable plan is part of every resumed batch's identity."""
    from tools import live_reference_train as train
    out=Path(out);path=out/'incremental_plan.json'
    # Invalid NEW inputs must STOP, never become a 'bad baseline' full fallback.
    current=json.loads((out/'sources.json').read_text())
    if current.get('status')!='COMPLETE':raise ValueError('STOP incomplete current sources')
    for record in current['files']:
        if not record.get('missing'):verify_record(record['snapshot'])
    axes=json.loads((out/'axes.json').read_text())
    if axes.get('status')!='COMPLETE':raise ValueError('STOP incomplete current axes')
    if Path(axes['membership']['path']).resolve()!=(out/'membership.parquet').resolve():
        raise ValueError('STOP current membership path')
    verify_record(axes['membership'])
    if path.exists():
        proof=json.loads(path.read_text())
        if proof['status']!='COMPLETE':raise ValueError('STOP incomplete incremental plan')
        verify_record(proof['sources']);verify_record(proof['implementation'])
        if proof.get('baseline'):verify_record(proof['baseline'])
        for record in proof['inputs']:verify_record(record)
        print('incremental plan resumed',str(path),flush=True)
        return proof
    if list((out/'batches').glob('*.json')):
        raise ValueError('STOP existing batches without incremental plan; new cache identity required')
    try:
        return plan(out,previous)
    except (ValueError,KeyError,StopIteration,FileNotFoundError,IndexError) as error:
        reason='BASELINE_UNAVAILABLE_OR_INCOMPATIBLE: '+str(error)
        print('FULL REBUILD reason',reason,'OVER_15_MIN_RISK',flush=True)
        proof=dict(status='COMPLETE',previous=None,cutoff=str(pd.Timestamp(np.load(out/'raw_calendar.npy')[-1]).date()),
                   sources=train.identity(out/'sources.json'),baseline=None,implementation=train.identity(Path(__file__)),
                   reasons={str(c):[reason] for c in np.load(out/'codes.npy')},
                   inputs=[train.identity(out/p) for p in ('axes.json','raw_calendar.npy','codes.npy','membership.parquet')])
        train.write_json(path,proof)
        return proof
