"""Incremental engineering evidence: exact bytes, never trading admission."""
import numpy as np
import pandas as pd
import pytest
from tools import live_reference_features as live
from tools import live_reference_incremental as inc


def fixture():
    days = pd.bdate_range('2025-01-02', periods=130)
    prices = pd.MultiIndex.from_product([days, ['1101', '2330']], names=['Date','stock_id']).to_frame(index=False)
    v = np.arange(len(prices), dtype=float)
    close = 30 + np.sin(v / 9) + v / 100
    prices = prices.assign(Open=close, High=close+1, Low=close-1, Close=close, Volume=1000+v)
    from V6.experimental.v7_integrated_train import RAW_SOURCES
    frames = dict.fromkeys(RAW_SOURCES)
    frames.update(prices=prices, macro=pd.DataFrame(dict(Date=days, TWII_Close=10000+np.arange(len(days))*3., US_QQQ=100+np.arange(len(days))*.1)))
    frames['market_value'] = prices[['Date','stock_id']].assign(market_value=1e9+v)
    frames['holdings'] = prices[['Date','stock_id']].rename(columns={'Date':'Week'}).assign(Retail_Hold_Ratio=30+np.sin(v))
    frames['securities'] = prices[['Date','stock_id']].assign(Balance=v+100)
    frames['foreign_shareholding'] = prices[['Date','stock_id']].assign(ForeignInvestmentSharesRatio=20+np.sin(v))
    return days, frames


def bits(a, b):
    assert list(a.columns) == list(b.columns)
    pd.testing.assert_frame_equal(a[['Date','stock_id']],b[['Date','stock_id']],check_dtype=False)
    assert a[live.feature_names()[:48]].to_numpy(np.float32).tobytes() == b[live.feature_names()[:48]].to_numpy(np.float32).tobytes()


@pytest.mark.parametrize('scenario', ['weekly_late', 'weekly_revision', 'deep', 'price_deep', 'deleted', 'reordered'])
def test_stock_revision_repair_matches_full(scenario):
    days, new = fixture()
    new['holdings'] = new['holdings'].loc[new['holdings'].Week.isin(days[1::5])].copy()
    old = live.clip_sources(new, days[-2])
    date = days[-4]
    mask = (new['holdings'].Week == date) & (new['holdings'].stock_id == '1101')
    if scenario == 'weekly_late':
        old['holdings'] = old['holdings'].loc[~mask].copy()
    elif scenario == 'weekly_revision':
        new['holdings'].loc[mask, 'Retail_Hold_Ratio'] += 5
    elif scenario == 'deleted':
        new['holdings'] = new['holdings'].loc[~mask].copy()
    elif scenario == 'reordered':
        new['holdings'] = new['holdings'].iloc[::-1].reset_index(drop=True)
    elif scenario == 'price_deep':
        new['prices'].loc[new['prices'].stock_id == '1101', 'Close'] *= .9
    else:
        date = days[6]
        new['holdings'].loc[(new['holdings'].Week == date) & (new['holdings'].stock_id == '1101'), 'Retail_Hold_Ratio'] += 5
    starts = {}
    reasons = inc.compare_frames(old, new, days[-2], ['1101','2330'],
        stock_revision_starts=starts, repair_floor=days[-21])
    if scenario in ('weekly_late', 'weekly_revision', 'deleted'):
        assert not any(reasons.values())
        assert starts == {'1101': str(date.date())}
    else:
        assert reasons['1101'] and not starts
    prefix_base = live.replay_base(old, days[:-1], days[-2])
    old_member = old['prices'][['Date','stock_id']]
    prefix = _materialized(prefix_base, old_member)
    member = new['prices'][['Date','stock_id']]
    actual = inc.rebuild(new, days, member, prefix, days[-2], reasons, stock_required_from=starts)
    expected = _materialized(live.replay_base(new, days, days[-1]), member)
    bits(actual, expected)
    events=pd.DataFrame(columns=['stock_id','period','available_date','revenue','scope','currency','unit','comparability_id','version','source_row'])
    a=live.assemble(actual,days[-1],days,['1101','2330'],events,[],rows=np.arange(len(actual)))
    b=live.assemble(expected,days[-1],days,['1101','2330'],events,[],rows=np.arange(len(expected)))
    assert a['matrix'].shape[1] == 190
    assert a['matrix'].tobytes() == b['matrix'].tobytes()


def _materialized(base, member):
    m = live.materialize_base(base, member.rename(columns={'Date':'session'}))
    result = pd.DataFrame(m['X'], columns=live.feature_names()[:48])
    result.insert(0, 'stock_id', m['stock_ids'])
    result.insert(0, 'Date', pd.to_datetime(m['dates']))
    return result


@pytest.mark.parametrize('change', ['dtype', 'duplicate', 'missing_date', 'schema', 'signed_zero'])
def test_stock_revision_unproven_axis_and_exact_bits(change):
    days, new = fixture(); old = live.clip_sources(new, days[-2])
    frame = new['holdings'].copy()
    if change == 'dtype':
        frame['Retail_Hold_Ratio'] = frame.Retail_Hold_Ratio.astype(np.float32)
    elif change == 'duplicate':
        frame = pd.concat([frame,frame.iloc[-4:-3]],ignore_index=True)
    elif change == 'missing_date':
        frame.loc[frame.index[-4], 'Week'] = pd.NaT
    elif change == 'schema':
        frame['unknown'] = 1
    else:
        mask=(frame.Week==days[-4]) & (frame.stock_id=='1101')
        old['holdings'].loc[mask,'Retail_Hold_Ratio'] = 0.
        frame.loc[mask,'Retail_Hold_Ratio'] = -0.
    new['holdings'] = frame
    starts = {}
    if change == 'missing_date':
        # A null date must not disappear silently through historical clipping.
        assert inc.stock_revision_start(old['holdings'], frame) is None
        return
    reasons = inc.compare_frames(old,new,days[-2],['1101','2330'],
        stock_revision_starts=starts,repair_floor=days[-21])
    if change == 'signed_zero':
        assert starts == {'1101':str(days[-4].date())} and not any(reasons.values())
    else:
        assert reasons['1101'] and not starts


@pytest.mark.parametrize('scenario', ['recent3', 'remote', 'columns', 'rows', 'split'])
def test_macro_revision_boundary_matches_full(scenario):
    days, new = fixture()
    old = live.clip_sources(new, days[-2])
    if scenario in ('recent3', 'remote'):
        start = days[-4] if scenario == 'recent3' else days[10]
        new['macro'].loc[new['macro'].Date.between(start, days[-2]), 'TWII_Close'] *= .95
    elif scenario == 'columns':
        new['macro'] = new['macro'][list(reversed(new['macro'].columns))]
    elif scenario == 'rows':
        # pct_change precedes sorting in the frozen helper: row permutation
        # IS semantic and must never be certified by sorting the raw input.
        new['macro'] = new['macro'].iloc[::-1].reset_index(drop=True)
    else:
        new['prices'].loc[new['prices'].stock_id == '1101', ['Open','High','Low','Close']] *= .85
    starts = []
    reasons = inc.compare_frames(old, new, days[-2], ['1101','2330'], revision_starts=starts)
    if scenario in ('recent3', 'remote'):
        assert starts == [str(start.date())]
        assert not any(reasons.values())
    elif scenario == 'columns':
        assert not starts and not any(reasons.values())
    elif scenario == 'rows':
        assert all(reasons.values()) and not starts
    else:
        assert bool(reasons['1101']) and not reasons['2330']
    prefix = live.replay_base(old, days[:-1], days[-2])
    pm = live.materialize_base(prefix, old['prices'][['Date','stock_id']].rename(columns={'Date':'session'}))
    prefix = pd.DataFrame(pm['X'], columns=live.feature_names()[:48])
    prefix.insert(0, 'stock_id', pm['stock_ids']); prefix.insert(0, 'Date', pd.to_datetime(pm['dates']))
    member = new['prices'][['Date','stock_id']].sort_values(['Date','stock_id']).reset_index(drop=True)
    actual = inc.rebuild(new, days, member, prefix, days[-2], reasons, required_from=min(starts) if starts else None)
    full = live.replay_base(new, days, days[-1])
    fm = live.materialize_base(full, member.rename(columns={'Date':'session'}))
    expected = pd.DataFrame(fm['X'], columns=live.feature_names()[:48])
    expected.insert(0,'stock_id',fm['stock_ids']); expected.insert(0,'Date',pd.to_datetime(fm['dates']))
    bits(actual, expected)
    events=pd.DataFrame(columns=['stock_id','period','available_date','revenue','scope','currency','unit','comparability_id','version','source_row'])
    a=live.assemble(actual,days[-1],days,['1101','2330'],events,[],rows=np.arange(len(actual)))
    b=live.assemble(expected,days[-1],days,['1101','2330'],events,[],rows=np.arange(len(expected)))
    assert a['matrix'].tobytes()==b['matrix'].tobytes()


def test_recent_macro_revision_changing_fallback_rebuilds_whole_stock():
    days,new=fixture()
    new['macro']['TW_Biz_Signal']=23.
    new['business_indicator']=pd.DataFrame({'Date':[days[0]],'score':[99.]})
    old=live.clip_sources(new,days[-2])
    new['macro'].loc[new['macro'].Date==days[-3],'TW_Biz_Signal']=24.
    starts=[]
    reasons=inc.compare_frames(old,new,days[-2],['1101','2330'],revision_starts=starts)
    assert not any(reasons.values()) and starts==[str(days[-3].date())]
    pm=live.materialize_base(live.replay_base(old,days[:-1],days[-2]),
        old['prices'][['Date','stock_id']].rename(columns={'Date':'session'}))
    prefix=pd.DataFrame(pm['X'],columns=live.feature_names()[:48])
    prefix.insert(0,'stock_id',pm['stock_ids']);prefix.insert(0,'Date',pd.to_datetime(pm['dates']))
    member=new['prices'][['Date','stock_id']].sort_values(['Date','stock_id']).reset_index(drop=True)
    actual=inc.rebuild(new,days,member,prefix,days[-2],reasons,required_from=starts[0])
    assert all('NONCAUSAL_HELPER_PREFIX_CHANGED' in rs for rs in reasons.values())
    full=live.materialize_base(live.replay_base(new,days,days[-1]),member.rename(columns={'Date':'session'}))
    assert actual[live.feature_names()[:48]].to_numpy(np.float32).tobytes()==full['X'].tobytes()


@pytest.mark.parametrize('scenario', ['append', 'rewrite', 'listing', 'global'])
def test_incremental_matches_full_bitwise(scenario):
    days, new = fixture()
    old = live.clip_sources(new, days[-2])
    if scenario == 'rewrite':
        new['prices'].loc[(new['prices'].stock_id=='1101') & (new['prices'].Date<days[80]), ['Open','High','Low','Close']] *= .85
    if scenario == 'listing':
        row = new['prices'].iloc[-1:].assign(stock_id='9999')
        new['prices'] = pd.concat([new['prices'],row],ignore_index=True)
    if scenario == 'global':
        new['macro'].loc[0,'TWII_Close'] *= .95
    codes = sorted(new['prices'].stock_id.unique())
    reasons = inc.compare_frames(old, new, days[-2], codes)
    expected_full = {'append':set(), 'rewrite':{'1101'}, 'listing':{'9999'}, 'global':set(codes)}[scenario]
    assert {c for c in codes if reasons[c]} == expected_full
    prefix = live.replay_base(old, days[:-1], days[-2])
    pm=live.materialize_base(prefix,old['prices'][['Date','stock_id']].rename(columns={'Date':'session'}))
    prefix=pd.DataFrame(pm['X'],columns=live.feature_names()[:48]).assign(Date=pd.to_datetime(pm['dates']),stock_id=pm['stock_ids'])
    prefix=prefix[['Date','stock_id']+live.feature_names()[:48]]
    member = new['prices'][['Date','stock_id']].sort_values(['Date','stock_id']).reset_index(drop=True)
    actual = inc.rebuild(new, days, member, prefix, days[-2], reasons)
    full = live.replay_base(new, days, days[-1])
    mat = live.materialize_base(full,member.rename(columns={'Date':'session'}))
    full = pd.DataFrame(mat['X'],columns=live.feature_names()[:48]).assign(Date=pd.to_datetime(mat['dates']),stock_id=mat['stock_ids'])
    full = full[['Date','stock_id']+live.feature_names()[:48]]
    bits(actual, full)
    # Compare all 190 columns, including global cross-sectional aggregates.
    events = pd.DataFrame(columns=['stock_id','period','available_date','revenue','scope','currency','unit','comparability_id','version','source_row'])
    a=live.assemble(actual, days[-1], days, codes, events, [], rows=np.arange(len(actual)))
    b=live.assemble(full, days[-1], days, codes, events, [], rows=np.arange(len(actual)))
    assert a['matrix'].tobytes() == b['matrix'].tobytes()


def test_signed_zero_and_undated_source_fail_closed():
    days, new = fixture(); old=live.clip_sources(new,days[-2])
    old['prices'].loc[0,'Volume'] = 0.; new['prices'].loc[0,'Volume'] = -0.
    assert inc.compare_frames(old,new,days[-2],['1101','2330'])['1101']
    old['financials']=pd.DataFrame({'stock_id':['2330'],'value':[1.]})
    new['financials']=pd.DataFrame({'stock_id':['2330'],'value':[2.]})
    assert inc.compare_frames(old,new,days[-2],['1101','2330'])['2330']


def sealed_fixture(tmp_path):
    import json
    from tools import live_reference_train as train
    old=tmp_path/'old';out=tmp_path/'out';old.mkdir();out.mkdir()
    days,frames=fixture()
    from V6.experimental.v7_integrated_train import RAW_SOURCES
    for directory,axis in ((old,days[:-1]),(out,days)):
        (directory/'source-snapshot').mkdir()
        records=[]
        for name,frame in live.clip_sources(frames,axis[-1]).items():
            if frame is None:records.append(dict(name=name,missing=True));continue
            path=directory/'source-snapshot'/RAW_SOURCES[name];frame.to_parquet(path,index=False)
            records.append(dict(name=name,snapshot=train.identity(path)))
        train.write_json(directory/'sources.json',dict(status='COMPLETE',files=records))
        np.save(directory/'codes.npy',np.array(['1101','2330']))
        np.save(directory/'raw_calendar.npy',axis.to_numpy())
        keys=frames['prices'].loc[frames['prices'].Date<=axis[-1],['Date','stock_id']].sort_values(['Date','stock_id']).reset_index(drop=True)
        keys.to_parquet(directory/'membership.parquet',index=False)
        train.write_json(directory/'axes.json',dict(status='COMPLETE',membership=train.identity(directory/'membership.parquet')))
    base=live.replay_base(live.clip_sources(frames,days[-2]),days[:-1],days[-2])
    member=base[['Date','stock_id']]
    mat=live.materialize_base(base,member.rename(columns={'Date':'session'}))
    prefix=pd.DataFrame(mat['X'],columns=live.feature_names()[:48]).assign(Date=pd.to_datetime(mat['dates']),stock_id=mat['stock_ids'])
    prefix=prefix[['Date','stock_id']+live.feature_names()[:48]]
    (old/'batches').mkdir();prefix.to_parquet(old/'batches/0000.parquet',index=False)
    train.write_json(old/'batches/0000.json',dict(status='COMPLETE',source_identity=train.sha256(old/'sources.json'),file=train.identity(old/'batches/0000.parquet')))
    train.write_json(old/'replay_complete.json',dict(status='COMPLETE',batches=[train.identity(old/'batches/0000.json')]))
    np.save(old/'base48.npy',mat['X']);np.save(old/'B190.npy',np.zeros((len(base),190),np.float32))
    member.to_parquet(old/'keys.parquet',index=False)
    repo=train.Path(__file__).resolve().parents[1]
    train.write_json(old/'matrix_complete.json',dict(status='COMPLETE',sources=train.identity(old/'sources.json'),
        files=[train.identity(old/p) for p in ('raw_calendar.npy','codes.npy','base48.npy','B190.npy','keys.parquet')],
        implementation=[train.identity(repo/p) for p in train.NUMERIC_IMPLEMENTATION]))
    return old,out,days,frames


def test_sealed_plan_and_batch_resume_corruption(tmp_path):
    from tools import live_reference_train as train
    old,out,days,frames=sealed_fixture(tmp_path)
    proof=inc.prepare_plan(out,old)
    assert not any(proof['reasons'].values())
    prefix=inc.prefix_for(proof,['1101','2330'])
    assert len(prefix)==258
    member=frames['prices'][['Date','stock_id']].sort_values(['Date','stock_id']).reset_index(drop=True)
    member.to_parquet(out/'membership.parquet',index=False)
    first=train.replay_worker(str(out),0)
    assert first[1]==260
    assert train.replay_worker(str(out),0)[2]==0.
    # An interrupted partial has no marker, and is overwritten safely.
    (out/'batches/0000.json').unlink();(out/'batches/0000.partial').write_bytes(b'interrupted')
    train.replay_worker(str(out),0)
    (out/'batches/0000.parquet').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='batch identity'):train.replay_worker(str(out),0)
    (old/'batches/0000.parquet').write_bytes(b'corrupt baseline')
    with pytest.raises(ValueError,match='sealed identity'):inc.prefix_for(proof,['1101'])


def test_macro_repair_plan_worker_and_resume(tmp_path):
    from tools import live_reference_train as train
    import json
    old,out,days,frames=sealed_fixture(tmp_path)
    path=out/'source-snapshot/macro_raw.parquet'
    frame=pd.read_parquet(path)
    frame.loc[frame.Date==days[-4],'TWII_Close'] *= .9
    frame.to_parquet(path,index=False)
    document=json.loads((out/'sources.json').read_text())
    next(r for r in document['files'] if r['name']=='macro')['snapshot']=train.identity(path)
    train.write_json(out/'sources.json',document)
    proof=inc.prepare_plan(out,old)
    assert proof['required_from']==str(days[-4].date()) and not any(proof['reasons'].values())
    train.replay_worker(str(out),0)
    actual=pd.read_parquet(out/'batches/0000.parquet')
    frames['macro']=frame
    base=live.replay_base(frames,days,days[-1])
    full=live.materialize_base(base,frames['prices'][['Date','stock_id']].rename(columns={'Date':'session'}))
    assert actual[live.feature_names()[:48]].to_numpy(np.float32).tobytes()==full['X'].tobytes()
    assert train.replay_worker(str(out),0)[2]==0.
    proof['required_from']=str(days[-3].date())
    train.write_json(out/'incremental_plan.json',proof)
    with pytest.raises(ValueError,match='batch identity'):train.replay_worker(str(out),0)


def test_stock_repair_plan_worker_and_resume(tmp_path):
    from tools import live_reference_train as train
    import json
    old,out,days,frames=sealed_fixture(tmp_path)
    path=out/'source-snapshot/holdings_raw.parquet'
    frame=pd.read_parquet(path)
    mask=(frame.Week==days[-4]) & (frame.stock_id=='1101')
    frame.loc[mask,'Retail_Hold_Ratio'] += 5.
    frame.to_parquet(path,index=False)
    document=json.loads((out/'sources.json').read_text())
    next(r for r in document['files'] if r['name']=='holdings')['snapshot']=train.identity(path)
    train.write_json(out/'sources.json',document)
    proof=inc.prepare_plan(out,old)
    assert proof['stock_required_from']=={'1101':str(days[-4].date())}
    assert proof['stock_repair_sessions']==20 and not any(proof['reasons'].values())
    train.replay_worker(str(out),0)
    actual=pd.read_parquet(out/'batches/0000.parquet')
    frames['holdings']=frame
    full=_materialized(live.replay_base(frames,days,days[-1]),frames['prices'][['Date','stock_id']])
    bits(actual, full)
    assert train.replay_worker(str(out),0)[2]==0.
    proof['stock_required_from']['1101']=str(days[-3].date())
    train.write_json(out/'incremental_plan.json',proof)
    with pytest.raises(ValueError,match='batch identity'):
        train.replay_worker(str(out),0)


@pytest.mark.parametrize('change', ['dtype', 'duplicate', 'missing_date', 'unknown_global'])
def test_unproven_macro_revisions_stay_full(change):
    days,new=fixture();old=live.clip_sources(new,days[-2]);starts=[]
    if change=='dtype':new['macro']['TWII_Close']=new['macro']['TWII_Close'].astype(np.float32)
    elif change=='duplicate':new['macro']=pd.concat([new['macro'],new['macro'].iloc[-3:-2]],ignore_index=True)
    elif change=='missing_date':new['macro']=new['macro'].drop(index=10)
    else:
        old={'unknown_global':old['macro']};new={'unknown_global':new['macro'].assign(TWII_Close=1.)}
    reasons=inc.compare_frames(old,new,days[-2],['1101','2330'],revision_starts=starts)
    assert all(reasons.values()) and not starts


def test_macro_nan_payload_is_unused_but_signed_zero_is_retained():
    days,new=fixture();new['macro'].loc[10,'TWII_Close']=np.nan
    old=live.clip_sources(new,days[-2])
    values=new['macro']['TWII_Close'].to_numpy(copy=True)
    values.view(np.uint64)[10]=0x7ff8000000000001
    new['macro']['TWII_Close']=values
    starts=[]
    assert not any(inc.compare_frames(old,new,days[-2],['1101'],revision_starts=starts).values())
    assert not starts
    old['macro'].loc[11,'TWII_Close']=0.
    new['macro'].loc[11,'TWII_Close']=-0.
    inc.compare_frames(old,new,days[-2],['1101'],revision_starts=starts)
    assert starts==[str(days[11].date())]


def test_partial_baseline_full_fallback_and_plan_mismatch(tmp_path):
    from tools import live_reference_train as train
    old,out,days,frames=sealed_fixture(tmp_path)
    (old/'matrix_complete.json').unlink()
    proof=inc.prepare_plan(out,old)
    assert all(proof['reasons'].values()) and proof['baseline'] is None
    assert inc.prepare_plan(out,old)==proof
    (out/'sources.json').write_text('{}')
    with pytest.raises(ValueError,match='incomplete current sources'):inc.prepare_plan(out,old)


def test_missing_prefix_membership_never_consumed():
    days,frames=fixture();old=live.clip_sources(frames,days[-2])
    prefix=live.replay_base(old,days[:-1],days[-2]).iloc[:-1]
    member=frames['prices'][['Date','stock_id']].sort_values(['Date','stock_id']).reset_index(drop=True)
    with pytest.raises(ValueError,match='prefix membership'):
        inc.rebuild(frames,days,member,prefix,days[-2],{'1101':[],'2330':[]})


def test_appended_macro_can_change_fallback_and_requires_full_stock_replay():
    days,new=fixture()
    new['macro']['TW_Biz_Signal']=23.
    new['business_indicator']=pd.DataFrame({'Date':[days[0]-pd.DateOffset(months=3)],'score':[7.]})
    old=live.clip_sources(new,days[-2])
    new['macro'].loc[len(days)-1,'TW_Biz_Signal']=10.
    prefix=live.replay_base(old,days[:-1],days[-2])
    member=prefix[['Date','stock_id']]
    mat=live.materialize_base(prefix,member.rename(columns={'Date':'session'}))
    prefix=pd.DataFrame(mat['X'],columns=live.feature_names()[:48]).assign(Date=pd.to_datetime(mat['dates']),stock_id=mat['stock_ids'])
    prefix=prefix[['Date','stock_id']+live.feature_names()[:48]]
    reasons=inc.compare_frames(old,new,days[-2],['1101','2330'])
    assert not any(reasons.values())
    member=new['prices'][['Date','stock_id']].sort_values(['Date','stock_id']).reset_index(drop=True)
    actual=inc.rebuild(new,days,member,prefix,days[-2],reasons)
    assert all('NONCAUSAL_HELPER_PREFIX_CHANGED' in r for r in reasons.values())
    full=live.replay_base(new,days,days[-1])
    mat=live.materialize_base(full,member.rename(columns={'Date':'session'}))
    full=pd.DataFrame(mat['X'],columns=live.feature_names()[:48]).assign(Date=pd.to_datetime(mat['dates']),stock_id=mat['stock_ids'])
    bits(actual,full[['Date','stock_id']+live.feature_names()[:48]])


def test_current_matrix_discovers_only_complete_baseline_and_resumes(tmp_path,monkeypatch):
    import json
    from tools import live_reference as runtime
    from tools import live_reference_train as train
    training=tmp_path/'training';training.mkdir();source=tmp_path/'prices.parquet';source.write_bytes(b'updated')
    train.write_json(training/'sources.json',dict(files=[dict(name='prices',source=dict(path=str(source),sha256='old'))]))
    root=tmp_path/'root';root.mkdir()
    partial=root/'inference-data-partial';partial.mkdir()
    complete=root/'inference-data-sealed';complete.mkdir();(complete/'matrix_complete.json').write_text('{}')
    calls=[]
    def snapshot(out):
        train.write_json(out/'sources.json',dict(files=[dict(name='prices',snapshot=train.identity(source))]))
    def axes(out):train.write_json(out/'axes.json',dict(status='COMPLETE'))
    def replay(out,workers,previous=None):calls.append(previous)
    def matrix(out):
        if (out/'matrix_complete.json').exists():calls.append('verified')
        else:train.write_json(out/'matrix_complete.json',dict(status='COMPLETE'))
    monkeypatch.setattr(train,'snapshot',snapshot);monkeypatch.setattr(train,'prepare_axes',axes)
    monkeypatch.setattr(train,'replay',replay);monkeypatch.setattr(train,'matrix',matrix)
    out=runtime.current_matrix(root,dict(matrix_dir=str(training)))
    assert calls==[complete,'verified'] and out not in (complete,partial)
    assert runtime.current_matrix(root,dict(matrix_dir=str(training)))==out
    assert calls==[complete,'verified','verified']


@pytest.mark.parametrize('source', ['market_value','securities','holdings'])
def test_each_stock_source_revision_is_local(source):
    days,new=fixture();old=live.clip_sources(new,days[-2])
    c={'market_value':'market_value','securities':'Balance','holdings':'Retail_Hold_Ratio'}[source]
    new[source].loc[0,c] *= .9
    reasons=inc.compare_frames(old,new,days[-2],['1101','2330'])
    assert reasons['1101'] and not reasons['2330']


def test_snapshot_and_numeric_implementation_mismatch_fail_closed(tmp_path):
    import json
    from tools import live_reference_train as train
    old,out,days,frames=sealed_fixture(tmp_path)
    marker=old/'matrix_complete.json';document=json.loads(marker.read_text())
    document['implementation'][0]['sha256']='wrong'
    train.write_json(marker,document)
    proof=inc.prepare_plan(out,old)
    assert proof['baseline'] is None and all(proof['reasons'].values())
    (out/'source-snapshot/prices_raw.parquet').write_bytes(b'corrupt snapshot')
    with pytest.raises(ValueError,match='sealed identity'):inc.prepare_plan(out,old)


def test_calendar_revision_forces_full_rebuild(tmp_path):
    from tools import live_reference_train as train
    old,out,days,frames=sealed_fixture(tmp_path)
    np.save(out/'raw_calendar.npy',np.delete(days.to_numpy(),2))
    proof=inc.prepare_plan(out,old)
    assert proof['baseline'] is None
    assert all('calendar prefix' in r[0] for r in proof['reasons'].values())


@pytest.mark.parametrize('invalid_tail',[False,True])
def test_gap_context_keeps_whole_current_segment_and_excludes_invalid_tail(invalid_tail):
    days,new=fixture()
    # An invalid quote breaks the numeric segment even though its date exists.
    new['prices'].loc[new['prices'].Date==days[100],'Close']=-1.
    if invalid_tail:new['prices'].loc[new['prices'].Date==days[-1],'Close']=-1.
    old=live.clip_sources(new,days[-2]);prefix=live.replay_base(old,days[:-1],days[-2])
    pm=live.materialize_base(prefix,old['prices'][['Date','stock_id']].rename(columns={'Date':'session'}))
    prefix=pd.DataFrame(pm['X'],columns=live.feature_names()[:48]).assign(Date=pd.to_datetime(pm['dates']),stock_id=pm['stock_ids'])
    prefix=prefix[['Date','stock_id']+live.feature_names()[:48]]
    trimmed=inc.tail_context(new,days,days[-1])
    assert (len(trimmed['prices'])==0 if invalid_tail else trimmed['prices'].Date.min()==days[101])
    # Continuous stock would retain all 130 sessions, not an approximate 60.
    clean_days,clean=fixture()
    assert len(inc.tail_context(clean,clean_days,clean_days[-1])['prices'])==260
    member=new['prices'][['Date','stock_id']].sort_values(['Date','stock_id']).reset_index(drop=True)
    actual=inc.rebuild(new,days,member,prefix,days[-2],{'1101':[],'2330':[]})
    full=live.replay_base(new,days,days[-1]);fm=live.materialize_base(full,member.rename(columns={'Date':'session'}))
    full=pd.DataFrame(fm['X'],columns=live.feature_names()[:48]).assign(Date=pd.to_datetime(fm['dates']),stock_id=fm['stock_ids'])
    bits(actual,full[['Date','stock_id']+live.feature_names()[:48]])


def test_global_and_unknown_feed_cannot_be_misclassified_by_stock_id_column():
    days,_=fixture()
    a=pd.DataFrame({'Date':[days[0]],'stock_id':['GLOBAL'],'value':[1.]})
    b=a.assign(value=2.)
    for name in ('macro','futures_inst','unknown_vendor_source'):
        reasons=inc.compare_frames({name:a},{name:b},days[-2],['1101','2330'])
        assert all(r==[name+':GLOBAL_HISTORY_CHANGED'] for r in reasons.values())


def test_corrupt_current_snapshot_never_downgrades_to_full_fallback(tmp_path):
    old,out,days,frames=sealed_fixture(tmp_path)
    (out/'source-snapshot/prices_raw.parquet').write_bytes(b'corrupt current input')
    with pytest.raises(ValueError,match='sealed identity'):inc.prepare_plan(out,old)
    assert not (out/'incremental_plan.json').exists()


def test_plan_binds_current_axes_and_membership(tmp_path):
    old,out,days,frames=sealed_fixture(tmp_path)
    inc.prepare_plan(out,old)
    (out/'membership.parquet').write_bytes(b'changed membership')
    with pytest.raises(ValueError,match='sealed identity'):inc.prepare_plan(out,old)


def test_resumed_batch_must_match_requested_stock_partition(tmp_path):
    from tools import live_reference_train as train
    old,out,days,frames=sealed_fixture(tmp_path)
    inc.prepare_plan(out,old)
    train.replay_worker(str(out),0)
    with pytest.raises(ValueError,match='batch identity'):
        train.replay_worker(str(out),0,count=1)


@pytest.mark.parametrize('race',['rewrite','disappear'])
def test_snapshot_source_race_rejected_before_axes_or_matrix(tmp_path,monkeypatch,race):
    from tools import live_reference as runtime
    from tools import live_reference_train as train
    training=tmp_path/'training';training.mkdir();source=tmp_path/'source.parquet';source.write_bytes(b'vintage A')
    train.write_json(training/'sources.json',dict(files=[dict(name='prices',source=dict(path=str(source),sha256='training vintage'))]))
    def snapshot(out):
        if race=='rewrite':
            source.write_bytes(b'vintage B')
            record=dict(name='prices',snapshot=train.identity(source))
        else:record=dict(name='prices',missing=True)
        train.write_json(out/'sources.json',dict(status='COMPLETE',files=[record]))
    monkeypatch.setattr(train,'snapshot',snapshot)
    monkeypatch.setattr(train,'prepare_axes',lambda *_:pytest.fail('source identity race must stop before axes'))
    monkeypatch.setattr(train,'matrix',lambda *_:pytest.fail('source identity race must never seal a matrix'))
    with pytest.raises(ValueError,match='source changed during snapshot'):
        runtime.current_matrix(tmp_path/'root',dict(matrix_dir=str(training)))
    assert not list((tmp_path/'root').glob('*/matrix_complete.json'))
