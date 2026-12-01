"""P4e synthetic engineering evidence; never loads historical predictions."""
import json
import numpy as np
import pandas as pd
import pytest
from tools import p4e as e
from tools import step3


def test_contract_queue_and_drift():
    c=e.verify_contract()
    assert len(e.queue())==24 and c['seeds']==[17,29]
    assert c['recipe']['d_model']==256 and c['recipe']['n_layers']==2
    bad=dict(c,queue_sha256='bad')
    with pytest.raises(ValueError,match='contract'):e.verify_contract(bad)


def test_monthly_each_timestep_and_future_perturbation():
    days=pd.bdate_range('2013-01-01','2016-03-01')
    periods=pd.date_range('2013-01-01',periods=36,freq='MS')
    f=pd.DataFrame(dict(stock_id='X',period=periods,available_date=periods+pd.offsets.MonthBegin(1),
        revenue=np.arange(100.,136.),scope='C',currency='TWD',unit='yuan',
        comparability_id='fixture',version=0,source_row=np.arange(36)))
    codes=np.repeat('X',len(days));t=np.arange(len(days))
    a=e.replay_monthly(step3.monthly_events(f,days),codes,t)
    cut=days.searchsorted('2015-05-15');g=f.copy()
    g.loc[g.available_date>days[cut],'revenue']*=100
    b=e.replay_monthly(step3.monthly_events(g,days),codes,t)
    assert a[:cut+1].tobytes()==b[:cut+1].tobytes()
    release=days.searchsorted('2015-05-01');assert np.array_equal(a[release],a[release-1],equal_nan=True)
    assert not np.array_equal(a[release],a[release+1],equal_nan=True)
    x=np.random.default_rng(3).normal(size=(len(days),48)).astype('float32')
    changed=x.copy();changed[cut+1:]*=99  # arbitrary future price-derived fields
    d=e.SequenceData(x,a,t,np.zeros(len(t),int),60)
    z=e.SequenceData(changed,b,t,np.zeros(len(t),int),60)
    rows=np.arange(59,cut+1)
    assert d.raw_windows(rows).tobytes()==z.raw_windows(rows).tobytes()
    assert not np.array_equal(d.raw_windows([release+10])[0,0,48:],a[release+10],equal_nan=True)


def test_scaler_monthly_only_and_coordinator_constant_policy():
    rng=np.random.default_rng(5);x=rng.normal(size=(80,53));x[0,49]=np.nan
    x[:,7]=0; x[:,43:48]=0
    a=e.fit_scaler(x[:60]);future=x.copy();future[60:]*=100
    assert a==e.fit_scaler(future[:60])
    y=e.apply_scaler(x,a)
    assert y[:,:48].tobytes()==x[:,:48].astype('float32').tobytes()
    assert y[0,49]==pytest.approx((a['median'][49]-a['center'][49])/a['scale'][49])
    x[:,48]=.1; x[:,50]=np.nan
    a=e.fit_scaler(x)
    assert a['constant_columns']==[48,50]
    future=x.copy();future[:,48]=999;future[:,50]=888
    assert (e.apply_scaler(future,a)[:,[48,50]]==0).all()
    x[:,48:]=0
    with pytest.raises(e.SupportStop) as ex:e.fit_scaler(x)
    assert ex.value.columns==list(range(48,53))


def test_base_preprocessing_exact_p4d_and_transformed_future_invariance():
    from tools.p4d import rankgauss
    rng=np.random.default_rng(8);t=np.repeat(np.arange(80),4);stock=np.tile(np.arange(4),80)
    x=rng.normal(size=(len(t),48)).astype('float32');x[:,31]=0
    monthly=rng.normal(size=(len(t),5)).astype('float32');cut=70
    changed=x.copy();changed[t>cut]*=91
    a,_=rankgauss(x,np.arange(4,len(t)+1,4),{'test':True})
    b,_=rankgauss(changed,np.arange(4,len(t)+1,4),{'test':True})
    scaler=e.fit_scaler(np.column_stack([a[t<65],monthly[t<65]]))
    later=monthly.copy();later[t>cut]*=83
    d=e.SequenceData(a,monthly,t,stock,scaler=scaler)
    z=e.SequenceData(b,later,t,stock,scaler=scaler)
    rows=np.flatnonzero((t>=59)&(t<=cut))
    assert d.windows(rows).tobytes()==z.windows(rows).tobytes()
    assert (a[:,36:]==0).all()


def test_split_full_calendar_h20_and_validation_support():
    t=np.repeat(np.arange(700),25);rows=np.arange(len(t));y=np.sin(rows*.1)
    tr,va=e.inner_split(rows,t,y,126,min_names=20)
    assert len(np.unique(t[va]))==126
    assert t[tr].max()+21<t[va].min()
    # Removing a full calendar day must STOP rather than compress time.
    with pytest.raises(ValueError,match='session'):e.inner_split(rows[t!=600],t,y,126,min_names=20)


def test_windows_reject_gap_and_stock_crossing():
    t=np.repeat(np.arange(70),2);s=np.tile(np.arange(2),70)
    x=np.repeat(s[:,None],48,axis=1).astype('float32');m=np.zeros((len(t),5),'float32')
    d=e.SequenceData(x,m,t,s,60)
    assert d.raw_windows([130])[0,:,0].tolist()==[0]*60
    keep=np.arange(len(t))!=40
    bad=e.SequenceData(x[keep],m[keep],t[keep],s[keep],60)
    with pytest.raises(ValueError,match='window'):bad.raw_windows([129])


def test_raw_price_and_revenue_perturbation_through_existing_builder():
    """Synthetic raw chain, not a claim that frozen shared X is source-PIT."""
    from V6.experimental.v7_integrated_train import RAW_SOURCES
    from tools.live_reference_features import replay_base
    from tools.leak_audit import perturb_future
    days=pd.bdate_range('2013-01-01',periods=750);cut=days[680]
    prices=pd.DataFrame(dict(Date=days,stock_id='1101',Open=np.arange(len(days))+10.,
        High=np.arange(len(days))+12.,Low=np.arange(len(days))+9.,Close=np.arange(len(days))+11.,Volume=10000.))
    frames={n:None for n in RAW_SOURCES};frames['prices']=prices
    a=replay_base(frames,days,cut)
    frames['prices']=perturb_future(prices,cut,17)
    b=replay_base(frames,days,cut)
    names=__import__('tools.leak_audit',fromlist=['feature_names']).feature_names()[:48]
    ax=a[names].to_numpy('float32');bx=b[names].to_numpy('float32')
    t=days.get_indexer(a.Date);codes=a.stock_id.to_numpy()
    periods=pd.date_range('2013-01-01',periods=34,freq='MS')
    f=pd.DataFrame(dict(stock_id='1101',period=periods,available_date=periods+pd.offsets.MonthBegin(1),
        revenue=np.arange(100.,134.),scope='C',currency='TWD',unit='yuan',comparability_id='fixture',version=0,source_row=np.arange(34)))
    g=f.copy();g.loc[g.available_date>cut,'revenue']*=33
    am=e.replay_monthly(step3.monthly_events(f,days),codes,t)
    bm=e.replay_monthly(step3.monthly_events(g,days),codes,t)
    ad=e.SequenceData(ax,am,t,np.zeros(len(t),int));bd=e.SequenceData(bx,bm,t,np.zeros(len(t),int))
    rows=np.flatnonzero(ad.eligible)
    assert len(rows)>500
    assert ad.raw_windows(rows).tobytes()==bd.raw_windows(rows).tobytes()
