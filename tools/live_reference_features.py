"""F2 offline adapter. Exposed historical diagnostics, never production admission.

No fetch, fit, scheduler, publication or import-time data writes. Callers supply
calendar and research membership explicitly. Raw replay and the 185+5 builder
remain owned by their original implementations.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from tools.leak_audit import feature_names
from tools.step3 import FEATURES, monthly_events
from tools.step3_runner import build_arms

# Daily inputs consumed by the frozen 48 path. Weekly/monthly/event sources are
# checked for existence/history, never required to publish on every session.
DAILY_SOURCES = ('prices', 'inst', 'margin', 'securities', 'market_value',
                 'daytrade', 'foreign_shareholding', 'macro', 'futures_inst', 'options_inst')
REQUIRED_KEPT48_SOURCES=DAILY_SOURCES+('holdings','fear_greed','business_indicator','fed_rate')
DAILY_PAYLOADS = {
    'prices': ('Open','High','Low','Close','Volume'),
    'inst': ('Foreign_Buy','Foreign_Sell','Foreign_Net','Investment_Trust_Net','Dealer_Net'),
    'margin': ('Margin_Purchase','Margin_Repay','Short_Sale','Short_Cover','Margin_Balance','Short_Balance'),
    'securities': ('Securities_Lending',), 'market_value': ('market_value',),
    'daytrade': ('Day_Trade_Volume',), 'foreign_shareholding': ('ForeignInvestmentSharesRatio',),
    'macro': ('TWII_Close','SPX','VIX','TNX','Gold','Oil','USD_TWD'),
    'futures_inst': ('long_open_interest_balance_volume','short_open_interest_balance_volume'),
    'options_inst': ('long_deal_volume',),
}
LAG_US = ('SPX_Return','VIX','TNX','Gold_Return','Oil_Return','USD_TWD','Fear_Greed')


def lag_us_features(values, date_idx, calendar, *, out=None):
    """Frozen shared-X lagus semantics, using c0plus's original lag primitive.

    Seven session constants broadcast the previous observed session; the first
    session retains its source value, as independently byte-verified in WP3.
    This reproduces numbers, not missing original-script provenance/PIT.
    Works for both float32 values and their independently observed bool mask.
    """
    from research_lab.c0plus import lagged
    names=feature_names()[:48]
    cols=[names.index(c) for c in LAG_US]
    di=np.asarray(date_idx)
    if values.ndim!=2 or values.shape[1]!=48 or len(di)!=len(values) or not len(calendar):
        raise ValueError('STOP lagus axes')
    if np.any(di[1:]<di[:-1]) or di.min()!=0 or di.max()!=len(calendar)-1:
        raise ValueError('STOP lagus session coverage/order')
    starts=np.searchsorted(di,np.arange(len(calendar)),side='left')
    ends=np.searchsorted(di,np.arange(len(calendar)),side='right')
    if np.any(starts==ends):raise ValueError('STOP lagus missing entire session')
    series=np.empty((len(calendar),len(cols)),dtype=values.dtype)
    for t,(start,end) in enumerate(zip(starts,ends)):
        chunk=values[start:end,cols]
        if not np.array_equal(chunk,np.broadcast_to(chunk[0],chunk.shape),equal_nan=True):
            raise ValueError('STOP lagus macro not session-constant')
        series[t]=chunk[0]
    result=np.array(values,copy=True) if out is None else out
    if out is not None:result[:]=values
    t=np.arange(len(calendar));s=np.zeros(len(t),dtype=int)
    for j,col in enumerate(cols):
        shifted=lagged(series[:,j:j+1],t,s,1)
        shifted[0]=series[0,j]
        result[:,col]=shifted[di]
    return result


def source_reasons(frames, as_of, stocks=None, *, calendar=None):
    """Use session-aware gate when calendar is supplied (all inference paths).

    Without a calendar this retains F2's raw same-day inventory diagnostic,
    which cannot certify lagus. It must not be used for inference admission.
    Stored observations never certify receipt/vintage provenance.
    """
    if calendar is not None:
        return source_gate(frames, as_of, stocks, calendar=calendar)['reasons']
    reasons = []
    for name in DAILY_SOURCES:
        f = frames.get(name)
        dc = next((c for c in ('Date', 'date') if f is not None and c in f), None)
        if dc is None or not pd.to_datetime(f[dc]).eq(pd.Timestamp(as_of)).any():
            reasons.append(name + ':MISSING_T')
        elif stocks is not None and 'stock_id' in f:
            have = set(f.loc[pd.to_datetime(f[dc]).eq(pd.Timestamp(as_of)), 'stock_id'].astype(str))
            missing = sorted(set(map(str, stocks))-have)
            if missing:
                reasons.append(name + ':MISSING_T_STOCKS:' + ','.join(missing))
        if dc is not None and f is not None:
            today = f.loc[pd.to_datetime(f[dc]).eq(pd.Timestamp(as_of))]
            for column in DAILY_PAYLOADS.get(name, ()):
                if column not in today or today.empty or not np.isfinite(pd.to_numeric(today[column], errors='coerce')).all():
                    reasons.append(name + ':' + column + ':MISSING_T_VALUE')
    return reasons


def source_gate(frames, as_of, stocks=None, *, calendar):
    """Reference numeric gate. Does not certify receipt, PIT or executability.

    US values are evaluated by the ORIGINAL merge helper then lagus primitive.
    No alternative holiday calendar, extra ffill or hand-coded default exists.
    Daily Taiwan payload checks retain F2's rules. Weekly holdings require an
    observation on a price session in the current contiguous stock segment.
    """
    from marketmamba.data.feature_engineer import _merge_macro, _merge_holdings
    t = pd.Timestamp(as_of)
    days = pd.DatetimeIndex(calendar)
    if not days.is_unique or not days.is_monotonic_increasing or t not in days:
        raise ValueError('STOP gate calendar')
    days = days[days <= t]
    clipped = clip_sources(frames, t)
    # Keep every non-US daily rule unchanged; macro needs TWII today only.
    shim = dict(clipped)
    macro = shim.get('macro')
    if macro is not None:
        shim['macro'] = macro.copy()
        for c in DAILY_PAYLOADS['macro'][1:]:
            shim['macro'][c] = 1.  # removed from this daily-only validation
    reasons = source_reasons(shim, t, stocks)
    values = {}
    if macro is None or macro.empty:
        reasons.append('macro:NO_HISTORY_FOR_LAGUS')
    else:
        # At least one finite source observation is necessary. Missing holiday
        # payloads themselves follow the frozen helper, including its defaults.
        aliases = {'SPX':('SPX','US_QQQ'), 'VIX':('VIX','US_VIX'), 'TNX':('TNX','US_TNX'),
                   'Gold':('Gold',), 'Oil':('Oil',), 'USD_TWD':('USD_TWD',)}
        previous = days[max(len(days)-2, 0)]
        history = macro[pd.to_datetime(macro.Date) <= previous]
        for c, candidates in aliases.items():
            cols = [v for v in candidates if v in history]
            if not cols or not np.isfinite(history[cols].apply(pd.to_numeric, errors='coerce').to_numpy(float)).any():
                reasons.append('macro:'+c+':NO_LAGUS_HISTORY')
        grid = pd.DataFrame({'Date':days})
        merged = _merge_macro(grid, macro, clipped.get('fear_greed'), clipped.get('business_indicator'),
                              clipped.get('fed_rate'), clipped.get('futures_inst'), clipped.get('options_inst'))
        x = np.zeros((len(days),48),np.float32)
        for c in LAG_US:
            x[:,feature_names().index(c)] = merged[c].to_numpy(np.float32)
        shifted = lag_us_features(x, np.arange(len(days)), days)
        values = {c:float(shifted[-1,feature_names().index(c)]) for c in LAG_US}
        if not np.isfinite(list(values.values())).all():
            reasons.append('macro:NONFINITE_AFTER_HELPER_LAGUS')
            values={c:v if np.isfinite(v) else None for c,v in values.items()}
    holdings = clipped.get('holdings')
    prices = clipped.get('prices')
    if holdings is None or holdings.empty:
        reasons.append('holdings:NO_FFILL_OBSERVATION')
    else:
        wanted = list(map(str, stocks)) if stocks is not None else sorted(holdings.stock_id.astype(str).unique())
        price_groups=prices.groupby(prices.stock_id.astype(str),sort=False).indices if prices is not None and 'stock_id' in prices else None
        holding_groups=holdings.groupby(holdings.stock_id.astype(str),sort=False).indices
        # Replay helper availability before fillna(0), using actual price dates
        # and the last contiguous segment, as gap_safe_features does.
        for code in wanted:
            if price_groups is not None:
                segment=prices.iloc[price_groups.get(code,np.empty(0,dtype=int))]
                if 'observation_valid' in segment:segment=segment[segment.observation_valid.eq(True)]
                ds = pd.DatetimeIndex(segment.Date).sort_values().unique()
                ds = ds[ds.isin(days)]
                pos = days.get_indexer(ds)
                cuts = np.flatnonzero(np.diff(pos)!=1)+1
                if len(cuts):ds=ds[cuts[-1]:]
            else:
                ds = days
            h = holdings.iloc[holding_groups.get(code,np.empty(0,dtype=int))]
            result = _merge_holdings(pd.DataFrame({'Date':ds,'stock_id':code}),h,availability_flags=True)
            if result.empty or not bool(result['Avail_Holdings'].iloc[-1]):
                reasons.append('holdings:NO_FFILL_OBSERVATION'+(':'+code if stocks is not None else ''))
    return dict(reasons=list(dict.fromkeys(reasons)), lagus_source_session=str(days[max(len(days)-2,0)].date()),
                lagus_values=values, rules={'daily':'F2 same-day payload/stock coverage except lagus US',
                'US':'original _merge_macro then lag_us_features; helper defaults preserved',
                'weekly':'original _merge_holdings availability before fillna, contiguous price segment',
                'monthly':'original monthly_events effective_session and as-of ffill; no daily publication required'})


def clip_sources(frames, as_of):
    out = {}
    for name, f in frames.items():
        if f is None:
            out[name] = None
            continue
        dc = next((c for c in ('Date', 'date', 'Week') if c in f), None)
        out[name] = f.loc[pd.to_datetime(f[dc]) <= pd.Timestamp(as_of)].copy() if dc else f.copy()
        if dc:
            out[name][dc] = pd.to_datetime(out[name][dc])
    return out


def numeric_prices(prices, calendar):
    """Use original numeric quarantine; synthetic context confers no authority.

    Coverage/lifecycle is checked separately against caller evidence. This
    harness only extracts assess_prices' original observation_valid mask; its
    report (often BLOCK for pre-listing dates) is never treated as admission.
    """
    from V6.experimental.v7_integrated_data_quality import assess_prices
    days = [str(pd.Timestamp(d).date()) for d in calendar]
    stocks = sorted(set(prices.stock_id.astype(str)))
    document = dict(trading_calendar=days, provenance='F2_CALLER_AXIS_RESEARCH_ONLY_NOT_EXCHANGE_CERTIFIED',
                    universe_provenance='F2_NUMERIC_MASK_HARNESS_NOT_MEMBERSHIP_EVIDENCE',
                    expected_universe={day: stocks for day in days})
    frame, _ = assess_prices(prices, document)
    return frame


def replay_base(frames, calendar, as_of, *, build_function=None, required_from=None, core_context_before=None):
    """Replay actual raw chain, retaining pre-materialization missingness.

    Revenue_MoM/YoY are absent from the kept 48; pass None to the PIT override
    for those excluded columns, exactly as the T2 diagnostic. The five B revenue
    columns are independently reconstructed with Step3's TEJ event function.
    """
    from marketmamba.data.feature_engineer import build_features
    if build_function is not None:
        build_features = build_function
    experimental = Path(__file__).resolve().parents[1] / 'V6/experimental'
    if str(experimental) not in sys.path:
        sys.path.insert(0, str(experimental))
    from v7_integrated_train import gap_safe_features
    from v7_integrated_point_in_time import align_point_in_time_features
    frames = clip_sources(frames, as_of)
    prices = frames['prices'].copy()
    prices['Date'] = pd.to_datetime(prices.Date)
    if prices.duplicated(['Date', 'stock_id']).any():
        raise ValueError('STOP duplicate price key')
    days = pd.DatetimeIndex(calendar)
    days = days[days <= pd.Timestamp(as_of)]
    prices = numeric_prices(prices, days)
    empty=prices[['Date','stock_id']].iloc[:0].copy()
    for c in feature_names()[:48]:empty[c]=pd.Series(dtype=np.float32)
    def needed_segment(**kwargs):
        price=kwargs['df_price']
        if required_from is not None and price.Date.max()<pd.Timestamp(required_from):
            return empty
        if core_context_before is not None and price.Date.max()<pd.Timestamp(core_context_before):
            # Full CORE and global macro history remains exact, including the
            # original cumsum prefix. Only sources that cannot affect CORE are
            # omitted in old segments; their dependent outputs remain unknown.
            for name in ('df_per','df_securities','df_market_value','df_holdings','df_rev','df_fin',
                         'df_balance_sheet','df_cashflow','df_dividend','df_foreign_shareholding'):
                kwargs[name]=None
            old=build_features(**kwargs)
            old[['Holdings_Large_Pct','Holdings_Large_Change','Securities_Balance','Foreign_Holding_Pct']]=np.nan
            return old
        return build_features(**kwargs)
    f = gap_safe_features(prices, frames, days, needed_segment)
    f, _ = align_point_in_time_features(f, None, frames.get('market_value'), days)
    if required_from is not None:f=f[f.Date>=pd.Timestamp(required_from)]
    return f[['Date', 'stock_id'] + feature_names()[:48]].sort_values(['Date', 'stock_id']).reset_index(drop=True)


def materialize_base(base, membership):
    """Reuse the original matrix join / float32 / missingness normalization.

    Labels are deliberately absent: dummy NaN label columns only satisfy the
    original materializer interface and never enter features or evaluation.
    """
    from V6.experimental.v7_corrected_e5_matrix import build_arrays
    labels = pd.DataFrame(columns=['Date', 'stock_id', 'Alpha_5d', 'Alpha_10d'])
    return build_arrays(base, membership, labels, SimpleNamespace(feature_order=feature_names()[:48]))


def align_monthly(events, calendar, dates, stock_ids):
    days = pd.DatetimeIndex(calendar)
    t = pd.Timestamp(max(dates))
    ev = events.loc[pd.to_datetime(events.available_date) <= t].copy()
    monthly = monthly_events(ev, days)
    metadata = monthly.attrs.copy(); monthly.attrs = {}
    mv = np.full((len(dates), 5), np.nan, np.float32)
    ti = days.get_indexer(pd.DatetimeIndex(dates))
    if (ti < 0).any():
        raise ValueError('STOP monthly calendar mismatch')
    ids = np.asarray(stock_ids)
    groups = pd.Series(np.arange(len(ids))).groupby(ids, sort=False).indices
    for code, g in monthly.groupby('stock_id', sort=False):
        loc = groups.get(str(code), np.empty(0, dtype=np.int64))
        ix = np.searchsorted(g.session.to_numpy(), ti[loc], side='right') - 1
        valid = ix >= 0
        mv[loc[valid]] = g[FEATURES].to_numpy(np.float32)[ix[valid]]
    return mv, monthly, metadata


def build_matrix(x, date_idx, stock_idx, temporal_days, codes, rows, monthly):
    data = SimpleNamespace(X=x, date_idx=date_idx, stock_idx=stock_idx,
                           ends=np.arange(len(temporal_days)), n_stocks=len(codes),
                           feature_names=feature_names()[:48])
    _, values, order = build_arms(data, np.asarray(rows), monthly)
    if order != feature_names():
        raise ValueError('STOP B feature order mismatch')
    return values, order


def assemble(base, as_of, calendar, stocks, events, reasons, *, rows=None, temporal_days=None):
    """Build t's B190 rows from replayed base history and admitted TEJ events.

    `base` must already be restricted to the frozen research membership for
    historical comparison. Missing source days BLOCK before legacy imputation.
    `rows` optionally selects explicit history keys for diagnostic warmup output.
    """
    names = feature_names()
    result = dict(status='BLOCKED', reasons=list(reasons), feature_order=names,
                  matrix=np.empty((0, len(names)), np.float32), lineage=[])
    days = pd.DatetimeIndex(calendar)
    t = pd.Timestamp(as_of)
    if not days.is_unique or not days.is_monotonic_increasing or t not in days:
        result['reasons'].append('CALENDAR_INVALID_OR_MISSING_T')
        return result
    if result['reasons']:
        return result
    b = base.loc[pd.to_datetime(base.Date) <= t].copy()
    b['Date'] = pd.to_datetime(b.Date)
    b['stock_id'] = b.stock_id.astype(str)
    if b.duplicated(['Date', 'stock_id']).any():
        raise ValueError('STOP duplicate base key')
    b = b.sort_values(['Date', 'stock_id']).reset_index(drop=True)
    codes = np.asarray(sorted(set(map(str, stocks))))
    if not set(b.stock_id) <= set(codes):
        raise ValueError('STOP base stock outside declared universe')
    axis = pd.DatetimeIndex(sorted(b.Date.unique())) if temporal_days is None else pd.DatetimeIndex(temporal_days)
    axis = axis[axis <= t]
    di = axis.get_indexer(b.Date)
    if (di < 0).any():
        raise ValueError('STOP temporal calendar mismatch')
    si = np.searchsorted(codes, b.stock_id)
    # This is the original matrix materializer's float32 / nonfinite->0 rule.
    # Only historical diagnostic base values are normalized; source-day gate
    # has already run. Missing whole rows are never synthesized here.
    raw = b[names[:48]].to_numpy(np.float32)
    observed = np.isfinite(raw)
    materialized = materialize_base(b, b[['Date', 'stock_id']].rename(columns={'Date': 'session'}))
    x = lag_us_features(materialized['X'],di,axis)
    observed = lag_us_features(materialized['masks'],di,axis)
    selected = np.flatnonzero(b.Date.eq(t)) if rows is None else np.asarray(rows)
    if set(b.loc[b.Date.eq(t), 'stock_id']) != set(codes):
        result['reasons'].append('MISSING_T_STOCK_ROWS')
        return result
    mv, monthly, metadata = align_monthly(events, days, b.Date, b.stock_id)
    ti = days.get_indexer(b.Date)
    if (ti < 0).any():
        raise ValueError('STOP monthly calendar mismatch')
    values, order = build_matrix(x, di, si, axis, codes, selected, mv)
    if order != names:
        raise ValueError('STOP B feature order mismatch')
    lineage = []
    missing_meta = {(r['stock_id'], r['session']): r['reasons'] for r in metadata.get('missing_reasons', [])}
    for k, row in enumerate(selected):
        code = str(b.stock_id.iloc[row]); g = monthly[monthly.stock_id.astype(str).eq(code)]
        g = g[g.session <= ti[row]]
        session = int(g.session.iloc[-1]) if len(g) else None
        missing = {names[j]: 'RAW_NONFINITE_LEGACY_MATRIX_ZERO' for j in np.flatnonzero(~observed[row])}
        missing.update({order[j]: 'TEMPORAL_SUPPORT_OR_MONTHLY_HISTORY_MISSING' for j in np.flatnonzero(~np.isfinite(values[k]))})
        missing.update(missing_meta.get((code, session), {}))
        lineage.append(dict(stock_id=code, session=str(b.Date.iloc[row].date()), base_row=int(row),
                            monthly_effective_session=session, missing_reasons=missing,
                            lagus_source_session=str(axis[max(int(di[row])-1,0)].date())))
    return dict(status='DIAGNOSTIC_ONLY', reasons=[], feature_order=order, matrix=values,
                lineage=lineage, monthly_metadata=metadata)


def load_sources(root, stocks=None, *, as_of_only=None):
    experimental = Path(__file__).resolve().parents[1] / 'V6/experimental'
    if str(experimental) not in sys.path:
        sys.path.insert(0, str(experimental))
    from v7_integrated_train import RAW_SOURCES, _read_bounded_parquet
    frames = {}
    for name, filename in RAW_SOURCES.items():
        path = Path(root) / filename
        if not path.exists():
            frames[name] = None
            continue
        bound = None if as_of_only is None else str(pd.Timestamp(as_of_only).date())
        frames[name] = _read_bounded_parquet(path, None if stocks is None else list(stocks), bound, bound)
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--as-of', required=True)
    p.add_argument('--data-root', type=Path, required=True, help='processed_v6 directory')
    p.add_argument('--calendar', type=Path, required=True, help='explicit ordered .npy sessions')
    p.add_argument('--universe', type=Path, required=True, help='JSON list of stock IDs, externally qualified')
    p.add_argument('--events', type=Path, required=True, help='admitted Step3 TEJ event input, before monthly_events')
    p.add_argument('--warmup-sessions', type=int, default=60, help='also export B190 for preceding context sessions')
    p.add_argument('--out', type=Path, required=True, help='new private attempt directory')
    a = p.parse_args()
    if a.warmup_sessions < 0:
        p.error('warmup-sessions must be nonnegative')
    private_root = Path('/home/frank/projects/MarketMamba/.artifacts/live-reference')
    if not a.out.absolute().is_relative_to(private_root) or a.out.resolve() != a.out.absolute() or a.out.absolute() == private_root:
        raise ValueError('STOP private output namespace/symlink')
    if a.out.exists():
        raise ValueError('STOP output attempt already exists')
    stocks = json.loads(a.universe.read_text()); days = np.load(a.calendar)
    frames = load_sources(a.data_root, stocks)
    reasons = source_reasons(frames, a.as_of, stocks, calendar=days)
    reasons += [name + ':MISSING_SOURCE' for name in REQUIRED_KEPT48_SOURCES if frames.get(name) is None]
    base = replay_base(frames, days, a.as_of) if not reasons else None
    result = assemble(base, a.as_of, days, stocks, pd.read_parquet(a.events), reasons)
    a.out.mkdir(parents=True, exist_ok=False)
    values = result.pop('matrix')
    np.save(a.out / 'B190.npy', values)
    if base is not None:
        base.to_parquet(a.out / 'base_history.parquet', index=False)
        history_days = sorted(pd.to_datetime(base.Date).unique())[-(a.warmup_sessions+1):]
        warm_rows = np.flatnonzero(pd.to_datetime(base.Date).isin(history_days))
        warm = assemble(base, a.as_of, days, stocks, pd.read_parquet(a.events), reasons, rows=warm_rows)
        np.save(a.out / 'B190_context.npy', warm['matrix'])
        (a.out / 'context_lineage.json').write_text(json.dumps(warm['lineage'], ensure_ascii=False, indent=2, default=str))
    from tools.step3 import sha256
    from v7_integrated_train import RAW_SOURCES
    def identity(path):
        path = Path(path)
        return dict(path=str(path.absolute()), realpath=str(path.resolve()), bytes=path.stat().st_size, sha256=sha256(path))
    result['identity'] = dict(calendar=identity(a.calendar), universe=identity(a.universe), events=identity(a.events),
        sources={name: identity(a.data_root/file) for name, file in RAW_SOURCES.items() if (a.data_root/file).exists()},
        implementation=identity(__file__), output=identity(a.out/'B190.npy'), shape=list(values.shape), dtype=str(values.dtype))
    result['evidence_class'] = 'RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED'
    result['as_of'] = a.as_of
    import os
    import platform
    import subprocess
    root = Path(__file__).resolve().parents[1]
    result['source_commit'] = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    result['runtime'] = dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                             runtime_data_root=os.environ.get('MARKETMAMBA_DATA_ROOT'))
    result['contract'] = identity(root/'tasks/spec-step3-monthly-revenue-h20-20261126.md')
    result['code'] = [identity(root/file) for file in ('research/v7/corrected-baseline-v1/policy.json','V6/research_lab/c0plus.py',
        'tools/step3.py','tools/step3_runner.py','V6/experimental/v7_integrated_train.py',
        'V6/experimental/v7_integrated_data_quality.py','V6/experimental/v7_integrated_point_in_time.py',
        'V6/experimental/v7_corrected_e5_matrix.py','V6/marketmamba/data/feature_engineer.py')]
    result['limitations'] = ['Stored source dates do not certify receipt, first publication, historical vintage or tradability.',
                            'DIAGNOSTIC_ONLY never authorizes downstream publication or trading.']
    (a.out / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    print(json.dumps(dict(status=result['status'], rows=len(result['lineage']), reasons=result['reasons'])))


if __name__ == '__main__':
    main()
