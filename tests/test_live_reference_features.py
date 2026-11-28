"""F2 focused tests; synthetic evidence does not admit live sources."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tools import live_reference_features as live


def fixture():
    days = pd.bdate_range('2023-01-02', periods=85)
    names = live.feature_names()[:48]
    keys = pd.MultiIndex.from_product([days, ['1101', '2330']], names=['Date', 'stock_id']).to_frame(index=False)
    rng = np.random.default_rng(17)
    base = keys.join(pd.DataFrame(rng.normal(size=(len(keys), 48)).astype('float32'), columns=names))
    for c in live.LAG_US:
        base[c]=np.repeat(rng.normal(size=len(days)).astype('float32'),2)
    events = pd.DataFrame(columns=['stock_id', 'period', 'available_date', 'revenue', 'scope', 'currency', 'unit', 'comparability_id', 'version', 'source_row'])
    return days, base, events


def test_order_and_columnwise_fixture():
    from tools.step3_runner import build_arms
    days, base, events = fixture()
    result = live.assemble(base, days[-1], days, ['1101', '2330'], events, [])
    oracle=base[live.feature_names()[:48]].to_numpy(copy=True)
    for c in live.LAG_US:
        j=live.feature_names().index(c)
        oracle[2:,j]=base[live.feature_names()[:48]].to_numpy()[:-2,j]
    data = SimpleNamespace(X=oracle, date_idx=np.repeat(np.arange(len(days)), 2),
                           stock_idx=np.tile(np.arange(2), len(days)), ends=np.arange(2, len(base)+1, 2), n_stocks=2,
                           feature_names=live.feature_names()[:48])
    _, expected, order = build_arms(data, np.array([len(base)-2, len(base)-1]), np.full((len(base), 5), np.nan))
    assert result['feature_order'] == order == live.feature_names()
    np.testing.assert_array_equal(result['matrix'], expected)
    assert result['matrix'].dtype == np.float32
    assert len(result['lineage']) == 2


def test_blocked_never_returns_previous_day():
    days, base, events = fixture()
    result = live.assemble(base, days[-1], days, ['1101', '2330'], events, ['margin:MISSING_T'])
    assert result['status'] == 'BLOCKED'
    assert result['matrix'].shape == (0, 190)
    assert result['reasons'] == ['margin:MISSING_T']


def test_future_values_and_missingness_do_not_change_prefix():
    days, base, events = fixture()
    t = days[70]
    expected = live.assemble(base, t, days, ['1101', '2330'], events, [])
    base.loc[base.Date > t, live.feature_names()[:48]] = np.nan
    actual = live.assemble(base, t, days, ['1101', '2330'], events, [])
    np.testing.assert_array_equal(actual['matrix'], expected['matrix'])


def test_missing_key_and_duplicate_key_fail_closed():
    days, base, events = fixture()
    assert live.assemble(base.iloc[:-1], days[-1], days, ['1101', '2330'], events, [])['status'] == 'BLOCKED'
    with pytest.raises(ValueError, match='duplicate'):
        live.assemble(pd.concat([base, base.iloc[-1:]]), days[-1], days, ['1101', '2330'], events, [])


def test_source_gate_requires_exact_date_not_latest():
    t = pd.Timestamp('2024-01-03')
    frames = {name: pd.DataFrame({'Date': [t-pd.Timedelta(days=1)]}) for name in live.DAILY_SOURCES}
    assert all('MISSING_T' in r for r in live.source_reasons(frames, t))
    for f in frames.values():
        f.loc[0, 'Date'] = t
    for name, columns in live.DAILY_PAYLOADS.items():
        for c in columns:
            frames[name][c] = 1.
    assert live.source_reasons(frames, t) == []


def test_macro_date_without_payload_is_blocked():
    t = pd.Timestamp('2024-01-03')
    frames = {name: pd.DataFrame({'Date': [t]}) for name in live.DAILY_SOURCES}
    reasons = live.source_reasons(frames, t)
    assert 'macro:VIX:MISSING_T_VALUE' in reasons


def test_clip_normalizes_string_dates_for_original_gap_builder():
    frame = pd.DataFrame({'Date': ['2024-01-02', '2024-01-04'], 'value': [1, 9]})
    out = live.clip_sources({'macro': frame}, '2024-01-03')['macro']
    assert pd.api.types.is_datetime64_any_dtype(out.Date)
    assert len(out) == 1


def test_raw_future_perturbation_and_missingness():
    from V6.experimental.v7_integrated_train import RAW_SOURCES
    days = pd.bdate_range('2023-01-02', periods=100)
    t = days[79]
    prices = pd.DataFrame({'Date': days, 'stock_id': '1101', 'Open': np.arange(100)+10.,
                           'High': np.arange(100)+12., 'Low': np.arange(100)+9.,
                           'Close': np.arange(100)+11., 'Volume': 10000.})
    frames = {name: None for name in RAW_SOURCES}
    frames['prices'] = prices
    expected = live.replay_base(frames, days, t)
    changed = prices.copy()
    changed.loc[changed.Date > t, ['Open', 'High', 'Low', 'Close']] = 99999.
    changed.loc[changed.Date > t, 'Volume'] = np.nan
    frames['prices'] = changed
    actual = live.replay_base(frames, days, t)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_revenue_release_day_is_not_effective_and_future_event_is_clipped():
    days, base, _ = fixture()
    periods = pd.date_range('2022-01-01', periods=15, freq='MS')
    # A deterministic admitted TEJ-style event fixture. Release-day event must
    # not overwrite the previously effective month on that same session.
    events = pd.DataFrame(dict(stock_id='1101', period=periods,
        available_date=periods+pd.offsets.MonthEnd(0)+pd.Timedelta(days=10),
        revenue=np.arange(15)*10.+100, scope='consolidated', currency='NTD', unit='yuan',
        comparability_id='fixture', version=0, source_row=np.arange(15)))
    a = live.assemble(base, days[50], days, ['1101', '2330'], events, [])
    events.loc[pd.to_datetime(events.available_date)>days[50], 'revenue'] = 999999.
    b = live.assemble(base, days[50], days, ['1101', '2330'], events, [])
    np.testing.assert_array_equal(a['matrix'], b['matrix'])
    from tools.step3 import effective_session
    assert effective_session(days[50], days) == 51


def test_original_ohlc_admission_quarantines_contradiction():
    p = pd.DataFrame(dict(Date=pd.to_datetime(['2023-01-02','2023-01-03']), stock_id='1101',
                          Open=[10.,10.], High=[12.,9.], Low=[9.,9.], Close=[11.,11.], Volume=100.))
    result = live.numeric_prices(p, p.Date)
    assert result.observation_valid.tolist() == [True, False]


def test_missing_single_stock_source_is_not_hidden_by_other_stocks():
    t = pd.Timestamp('2024-01-03')
    frames = {name: pd.DataFrame({'Date':[t], 'stock_id':['1101']}) for name in live.DAILY_SOURCES}
    assert 'margin:MISSING_T_STOCKS:2330' in live.source_reasons(frames,t,['1101','2330'])


def test_legacy_internal_nan_zero_keeps_missing_reason():
    days, base, events = fixture()
    base.loc[len(base)-2,'RS_60d'] = np.nan
    result = live.assemble(base,days[-1],days,['1101','2330'],events,[])
    assert result['matrix'][0,result['feature_order'].index('RS_60d')] == 0
    assert result['lineage'][0]['missing_reasons']['RS_60d'] == 'RAW_NONFINITE_LEGACY_MATRIX_ZERO'


def test_original_reader_accepts_numpy_stock_axis_and_exact_day(tmp_path):
    pd.DataFrame(dict(Date=['2024-01-02','2024-01-03','2024-01-03'],
                      stock_id=['1101','1101','2330'])).to_parquet(tmp_path/'prices_raw.parquet',index=False)
    loaded = live.load_sources(tmp_path,np.array(['1101']),as_of_only='2024-01-03')
    assert loaded['prices'].stock_id.tolist() == ['1101']
    assert loaded['prices'].Date.tolist() == [pd.Timestamp('2024-01-03')]
    assert loaded['margin'] is None


def test_unordered_calendar_is_blocked():
    days, base, events = fixture()
    result = live.assemble(base,days[-1],days[::-1],['1101','2330'],events,[])
    assert result['status'] == 'BLOCKED'
    assert result['reasons'] == ['CALENDAR_INVALID_OR_MISSING_T']


def test_gate_uses_actual_futures_volume_and_options_deal_schema():
    t = pd.Timestamp('2024-01-03')
    frames = {name:pd.DataFrame({'Date':[t]}) for name in live.DAILY_SOURCES}
    for name,columns in live.DAILY_PAYLOADS.items():
        for c in columns:frames[name][c]=1.
    frames['futures_inst']=pd.DataFrame(dict(Date=[t],institutional_investors=['Foreign_Investor'],
        long_open_interest_balance_volume=[100.],short_open_interest_balance_volume=[50.]))
    frames['options_inst']=pd.DataFrame(dict(Date=[t,t],call_put=['call','put'],long_deal_volume=[100.,80.]))
    assert not [r for r in live.source_reasons(frames,t) if r.startswith(('futures_inst:','options_inst:'))]


def test_lagus_uses_previous_observed_session_and_retains_first():
    days=pd.to_datetime(['2023-01-06','2023-01-09','2023-01-10'])
    x=np.zeros((6,48),np.float32)
    cols=[live.feature_names().index(c) for c in live.LAG_US]
    x[:,cols]=np.repeat([10.,20.,30.],2)[:,None]
    expected=x.copy();expected[2:,cols]=x[:-2,cols]
    np.testing.assert_array_equal(live.lag_us_features(x,np.repeat(np.arange(3),2),days),expected)
    x[1,cols[0]]=11.
    with pytest.raises(ValueError,match='session-constant'):
        live.lag_us_features(x,np.repeat(np.arange(3),2),days)


def test_support_replay_retains_entire_needed_segment_history():
    from V6.experimental.v7_integrated_train import RAW_SOURCES
    days=pd.bdate_range('2023-01-02',periods=160)
    # Two segments; the second starts before required_from. Its RSI/EMA
    # warmup must still start at the real segment boundary, never at the export.
    ix=np.r_[np.arange(40),np.arange(60,160)]
    rng=np.random.default_rng(17);close=20+np.cumsum(rng.normal(0,.1,len(ix)))
    prices=pd.DataFrame(dict(Date=days[ix],stock_id='1101',Open=close,High=close+1,Low=close-1,Close=close,Volume=100.))
    frames={name:None for name in RAW_SOURCES};frames['prices']=prices
    full=live.replay_base(frames,days,days[-1])
    support=live.replay_base(frames,days,days[-1],required_from=days[100])
    pd.testing.assert_frame_equal(support.reset_index(drop=True),full[full.Date>=days[100]].reset_index(drop=True),check_exact=True)
    context=live.replay_base(frames,days,days[-1],core_context_before=days[100])
    from research_lab.c0plus import CORE
    columns=['Date','stock_id']+CORE+list(live.LAG_US)
    pd.testing.assert_frame_equal(context[columns],full[columns],check_exact=True)
    pd.testing.assert_frame_equal(context[context.Date>=days[100]].reset_index(drop=True),full[full.Date>=days[100]].reset_index(drop=True),check_exact=True)


def test_column_metrics_keep_signed_zero_byte_difference_and_unknown_corr():
    from tools.live_reference_f2_audit import metrics
    a=np.array([[0.],[np.nan],[1.]],np.float32)
    b=np.array([[-0.],[np.nan],[2.]],np.float32)
    row=metrics(a,b,['x'])[0]
    assert row['mismatch']==1 and row['bitwise_mismatch']==2
    assert row['max_abs_delta']==1 and row['missing_pattern_difference']==0
    constant=metrics(np.ones((3,1),np.float32),np.ones((3,1),np.float32),['x'])[0]
    assert np.isnan(constant['correlation'])


def test_complete_raw_batch_roundtrip_preserves_payload_identity(tmp_path):
    from tools.live_reference_f2_audit import raw_batch_identity
    x=np.ones((4,48),np.float32);mask=np.ones(x.shape,bool);x[0,0]=0.;mask[0,0]=False
    expected=raw_batch_identity(x,mask)
    np.save(tmp_path/'x.npy',x);np.save(tmp_path/'mask.npy',mask)
    assert raw_batch_identity(np.load(tmp_path/'x.npy',mmap_mode='r'),np.load(tmp_path/'mask.npy',mmap_mode='r')) == expected


def test_partial_corrupt_and_wrong_shape_batches_are_rejected():
    from tools.live_reference_f2_audit import raw_batch_identity
    x=np.ones((4,48),np.float32);mask=np.ones(x.shape,bool)
    x[0,0]=np.nan
    with pytest.raises(ValueError,match='partial'):raw_batch_identity(x,mask)
    x[0,0]=1.;mask[0,0]=False
    with pytest.raises(ValueError,match='mask/zero'):raw_batch_identity(x,mask)
    with pytest.raises(ValueError,match='schema'):raw_batch_identity(x[:,:47],mask[:,:47])


def test_dropped_per_is_not_a_required_B190_daily_input():
    t=pd.Timestamp('2024-01-03')
    frames={name:pd.DataFrame({'Date':[t]}) for name in live.DAILY_SOURCES}
    for name,cols in live.DAILY_PAYLOADS.items():
        for c in cols:frames[name][c]=1.
    frames['per']=None
    assert live.source_reasons(frames,t)==[]
    assert 'per' not in live.REQUIRED_KEPT48_SOURCES
