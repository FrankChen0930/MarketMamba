"""Reference-only policy tests; no production or PIT qualification."""
import json
from pathlib import Path
import pandas as pd
import pytest

from tools import live_reference as live
from tools import live_reference_calendar as calendar


def test_source_level_threshold_and_private_gaps():
    days = pd.bdate_range('2026-10-01', periods=21)
    f = pd.DataFrame([(d, str(c)) for d in days for c in range(10)], columns=['Date','stock_id'])
    f = f.drop(f[(f.Date == days[-1]) & f.stock_id.isin(['8','9'])].index)
    result = live.reference_source_gate({'prices': f}, days[-1], list(map(str,range(10))), calendar=days, required=('prices',))
    assert result['reasons'] == []
    assert result['coverage']['prices']['threshold'] == 8
    assert result['stock_gaps']['9'] == ['prices']
    f = f.drop(f[(f.Date == days[-1]) & (f.stock_id == '7')].index)
    assert live.reference_source_gate({'prices':f}, days[-1], calendar=days, required=('prices',))['reasons']


def test_periodic_gate_uses_latest_release_without_future():
    days = pd.bdate_range('2026-10-01', periods=21)
    f = pd.DataFrame({'Week':[days[0],days[-1]+pd.Timedelta(days=5)], 'stock_id':['a','b']})
    r = live.reference_source_gate({'holdings':f}, days[-1], ['a','b'],calendar=days, required=('holdings',))
    assert not r['reasons'] and r['stock_gaps']['b'] == ['holdings']


def test_calendar_2026_2027_official_and_unknown_year():
    c = calendar.ReferenceCalendar()
    assert c.next_session('2026-11-27') == '2026-11-30'
    assert c.next_session('2026-12-31') == '2027-01-04'
    assert c.next_session('2027-01-29') == '2027-02-01'  # last trading day
    assert c.next_session('2027-02-01') == '2027-02-11'  # start trading day
    assert c.next_session('2027-02-26') == '2027-03-02'
    with pytest.raises(ValueError,match='year'):
        c.next_session('2027-12-31')


def test_proxy_and_public_gap_allowlist():
    ds=pd.bdate_range('2026-10-01',periods=20)
    p=pd.DataFrame({'Date':ds,'stock_id':'a','Close':10.,'Volume':1_000_000.})
    assert live.tradability(p,ds[-1],['a'])['a'][0]
    payload=dict(date='2026-11-27',status='OK',model_id='m',generated_at='2026-11-29T12:00:00+08:00',late=True,
                 rows=[dict(stock_id='a',name='A',rank=1,percentile=1.,tradable=True,data_gaps=2,missing_sources=['inst'],features=[42],TEJ='secret')])
    row=live.public_projection(payload)['rows'][0]
    assert row['data_gaps']==2
    assert 'TEJ' not in json.dumps(row) and 'missing_sources' not in row


def signal(day='2026-11-23', generated='2026-11-24T08:00:00+08:00', late=False):
    return dict(date=day,status='OK',generated_at=generated,late=late,model_id='fixture',
                rows=[dict(stock_id='a',rank=1,tradable=True),dict(stock_id='b',rank=2,tradable=True)])


def test_paper_timing_no_retroactive_backfill():
    from tools.live_reference_paper import execution_session
    c=calendar.ReferenceCalendar()
    assert execution_session(signal(),c)=='2026-11-24'
    assert execution_session(signal(generated='2026-11-24T09:00:00+08:00',late=True),c)=='2026-11-25'
    assert execution_session(signal(generated='2026-11-29T12:00:00+08:00',late=True),c)=='2026-11-30'


def price_fixture():
    ds=pd.bdate_range('2026-11-23',periods=25)
    return pd.DataFrame([(d,c,10.,11.) for d in ds for c in ('a','b')],columns=['Date','stock_id','Open','Close'])


def test_paper_costs_missing_marks_rebuild_and_idempotence(tmp_path):
    from tools.live_reference_paper import simulate, run_paper
    p=price_fixture();c=calendar.ReferenceCalendar();signals=[signal()]
    result=simulate(signals,p,'2026-11-24',c)
    assert result['status']=='ACTIVE' and len(result['trades'])==4  # strategy + benchmark
    expected_shares=500000/(10*1.001*1.001425)
    assert result['holdings'][0]['shares']==pytest.approx(expected_shares)
    assert result['nav'][-1]['nav']==pytest.approx(expected_shares*11*2)
    # Missing open never invents an entry; missing held close follows T6 last_close.
    missing=p.copy();missing.loc[(missing.Date==pd.Timestamp('2026-11-24'))&(missing.stock_id=='b'),'Open']=float('nan')
    assert len(simulate(signals,missing,'2026-11-24',c)['holdings'])==2  # one per book
    missing=p[p.Date!=pd.Timestamp('2026-11-25')].copy()  # whole market closure rolls, no invented NAV
    r=simulate(signals,missing,'2026-11-26',c)
    assert all(x['date']!='2026-11-25' for x in r['nav'])
    missing=p.copy();missing.loc[(missing.Date>=pd.Timestamp('2026-11-25'))&(missing.stock_id=='a'),'Close']=float('nan')
    r=simulate(signals,missing,'2026-11-26',c)
    assert any(t['reason']=='T6_LAST_CLOSE' for t in r['trades'])
    final=run_paper(tmp_path,signals,p,'2026-11-27',c)
    before={x.name:x.read_bytes() for x in (tmp_path/'paper').glob('*.json')}
    assert run_paper(tmp_path,signals,p,'2026-11-27',c)==final
    assert before=={x.name:x.read_bytes() for x in (tmp_path/'paper').glob('*.json')}
    for d in ['2026-11-24','2026-11-25','2026-11-26','2026-11-27']:
        assert simulate(signals,p,d,c)['nav']==[n for n in final['nav'] if n['date']<=d]


def test_paper_future_pending_and_twenty_session_rebalance():
    from tools.live_reference_paper import simulate
    c=calendar.ReferenceCalendar();p=price_fixture()
    pending=simulate([signal(generated='2026-11-29T12:00:00+08:00',late=True)],p,'2026-11-27',c)
    assert pending['status']=='PENDING_OPEN' and pending['pending_open']=='2026-11-30'
    assert pending['trades']==[] and pending['nav']==[]
    signals=[signal(str(d.date()),str(d.date())+'T15:00:00+08:00') for d in p.Date.unique()]
    r=simulate(signals,p,str(p.Date.max().date()),c)
    buy_dates=sorted({t['date'] for t in r['trades'] if t['side']=='BUY'})
    assert buy_dates==['2026-11-24','2026-12-22']


def test_publish_reprojects_every_field_and_no_private_paths(tmp_path):
    from tools.live_reference_publish import build_package
    root=tmp_path/'private';(root/'daily/2026-11-23').mkdir(parents=True)
    payload=signal();payload['private_path']='/secret/TEJ';payload['rows'][0]['features']=[42]
    (root/'daily/2026-11-23/result.json').write_text(json.dumps(payload))
    out=tmp_path/'publish'
    build_package(root,out)
    assert (out/'data/reference/latest.json').exists()
    text=''.join(p.read_text() for p in out.rglob('*.json'))
    assert '/secret' not in text and 'features' not in text and 'TEJ' not in text
    assert json.loads((out/'data/reference/status.json').read_text())['paper_status']=='BLOCKED_NO_LEDGER'


def test_paper_top30_benchmark_full_universe_and_sell_costs():
    from tools.live_reference_paper import simulate
    c=calendar.ReferenceCalendar();ds=pd.bdate_range('2026-11-23',periods=24)
    codes=[f'{i:04}' for i in range(35)]
    p=pd.DataFrame([(d,code,10.,10.) for d in ds for code in codes],columns=['Date','stock_id','Open','Close'])
    signals=[]
    for d in ds:
        s=signal(str(d.date()),str(d.date())+'T15:00:00+08:00')
        s['rows']=[dict(stock_id=code,rank=i+1,tradable=True) for i,code in enumerate(codes)]
        signals.append(s)
    r=simulate(signals,p,str(ds[-1].date()),c)
    assert sum(h['book']=='strategy' for h in r['holdings'])==30
    assert sum(h['book']=='benchmark' for h in r['holdings'])==35
    sells=[t for t in r['trades'] if t['side']=='SELL']
    assert len(sells)==65
    assert sells[0]['price']==pytest.approx(9.99)
    assert sells[0]['commission']==pytest.approx(sells[0]['notional']*.001425)
    assert sells[0]['tax']==pytest.approx(sells[0]['notional']*.003)
    assert r['nav'][-1]['nav']==pytest.approx(r['nav'][-1]['benchmark_nav'])


def test_blocked_retry_no_new_files_or_writes(tmp_path):
    payload=dict(status='BLOCKED',rows=[],reasons=['MODEL_DEPENDENCY'],generated_at='2026-11-29T12:00:00+08:00')
    live.run_days(tmp_path,['2026-11-02'],lambda d:payload)
    before={str(p): (p.stat().st_mtime_ns,p.read_bytes()) for p in tmp_path.rglob('*') if p.is_file()}
    live.run_days(tmp_path,['2026-11-02'],lambda d:{**payload,'generated_at':'2026-11-29T13:00:00+08:00'})
    assert before=={str(p): (p.stat().st_mtime_ns,p.read_bytes()) for p in tmp_path.rglob('*') if p.is_file()}


def test_public_package_schema_and_incremental_economics(tmp_path):
    import jsonschema
    from tools.live_reference_paper import run_paper
    from tools.live_reference_publish import build_package
    root=tmp_path/'root';(root/'daily/2026-11-23').mkdir(parents=True)
    s=signal();(root/'daily/2026-11-23/result.json').write_text(json.dumps(s))
    prices=price_fixture();c=calendar.ReferenceCalendar()
    for d in pd.bdate_range('2026-11-24',periods=4):
        incremental=run_paper(root,[s],prices,str(d.date()),c)
    rebuilt=run_paper(tmp_path/'rebuilt',[s],prices,'2026-11-27',c)
    assert incremental==rebuilt
    out=tmp_path/'package';build_package(root,out)
    public_holdings=json.loads((out/'data/reference/paper/holdings.json').read_text())['rows']
    assert public_holdings and all('last_close' not in h and 'market_value' in h for h in public_holdings)
    doc=Path('docs/operations/live-reference-data-contract.md').read_text()
    schema=json.loads(doc.split('```json\n')[1].split('```')[0])
    jsonschema.Draft202012Validator.check_schema(schema)
    for path in out.rglob('*.json'):
        name=('stock_index' if path.stem=='index' else 'stock') if path.parent.name=='stocks' else path.stem if path.parent.name=='paper' or path.stem in ('status','latest') else 'daily'
        validator=jsonschema.Draft202012Validator({**schema,'$ref':'#/$defs/'+name},format_checker=jsonschema.FormatChecker())
        validator.validate(json.loads(path.read_text()))
    before={str(p): (p.stat().st_mtime_ns,p.read_bytes()) for p in out.rglob('*') if p.is_file()}
    build_package(root,out)
    assert before=={str(p): (p.stat().st_mtime_ns,p.read_bytes()) for p in out.rglob('*') if p.is_file()}


def test_paper_missing_all_selected_open_defers_start():
    from tools.live_reference_paper import simulate
    p=price_fixture();c=calendar.ReferenceCalendar()
    p.loc[p.Date==pd.Timestamp('2026-11-24'),'Open']=float('nan')
    r=simulate([signal()],p,'2026-11-24',c)
    assert r['status']=='PENDING_OPEN' and not r['nav'] and not r['trades']
    assert r['pending_open']=='2026-11-25'
    r=simulate([signal()],p,'2026-11-25',c)
    assert r['start_date']=='2026-11-25'
    assert next(e for e in r['events'] if e['reason']=='REBALANCE')['delay_sessions']==1


def test_paper_ignores_pre_signal_calendar_years_and_archived_attempts(tmp_path):
    from tools.live_reference_paper import simulate
    p=price_fixture()
    old=pd.DataFrame({'Date':[pd.Timestamp('2005-01-03')],'stock_id':['a'],'Open':[1.],'Close':[1.]})
    r=simulate([signal()],pd.concat([old,p]),'2026-11-24',calendar.ReferenceCalendar())
    assert r['start_date']=='2026-11-24'
    root=tmp_path/'daily'
    for directory,payload in [('2026-11-23',signal()),('.2026-11-23.blocked.old',dict(status='BLOCKED'))]:
        d=root/directory;d.mkdir(parents=True);(d/'result.json').write_text(json.dumps(payload))
    assert live.read_daily(tmp_path)==[signal()]
    (root/'2026-11-23/result.json').write_text(json.dumps({**signal(),'date':'../../secret'}))
    with pytest.raises(ValueError,match='mismatch'):
        live.read_daily(tmp_path)


def test_predictor_source_wide_admission_retains_gapped_stock_and_late_backfill(tmp_path):
    import numpy as np
    from V6.experimental.v7_integrated_train import RAW_SOURCES
    from tools.live_reference_features import REQUIRED_KEPT48_SOURCES
    days=pd.bdate_range('2026-10-01',periods=21)
    source=tmp_path/'source-snapshot';source.mkdir()
    f=pd.DataFrame([(d,str(c)) for d in days for c in range(10)],columns=['Date','stock_id'])
    for name in REQUIRED_KEPT48_SOURCES:
        frame=f.copy()
        if name=='inst':
            frame=frame[~((frame.Date==days[-1])&frame.stock_id.isin(['1','9']))]
        if name=='holdings':frame=frame.rename(columns={'Date':'Week'})
        frame.to_parquet(source/RAW_SOURCES[name],index=False)
    (tmp_path/'matrix_complete.json').write_text('{}')
    class Booster:
        def predict(self,x,**kwargs):return np.arange(len(x),dtype=float)
    predictor=live.ReferencePredictor.__new__(live.ReferencePredictor)
    predictor.days=days;predictor.di=np.array([20,20]);predictor.si=np.array([0,1])
    predictor.codes=np.array(['0','1']);predictor.eligible=np.ones(2,bool);predictor.x=np.zeros((2,190))
    predictor.model_id='synthetic';predictor.model_manifests=[];predictor.models=[Booster() for _ in range(3)]
    predictor.out=tmp_path;predictor.calendar=calendar.ReferenceCalendar(days);predictor.backfill=True;predictor.names={}
    predictor.prices=f.assign(Close=10.,Volume=1_000_000.)
    r=predictor(str(days[-1].date()))
    assert r['status']=='OK' and r['late'] is True and len(r['rows'])==2
    gap=next(row for row in r['rows'] if row['stock_id']=='1')
    assert gap['missing_sources']==['inst'] and gap['data_gaps']==1
    assert r['gate']['coverage']['inst']['rows']==8
    assert predictor.calendar.first_unopened(r['generated_at'])<=r['requested_execution_session']
