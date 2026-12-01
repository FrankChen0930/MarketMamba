"""Deterministic CPU reference simulation, never executable trading evidence.

Every invocation replays immutable signals from inception through --as-of.
This deliberately avoids a mutable checkpoint becoming accounting authority.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np
from tools.live_reference import DEFAULT_ROOT, atomic_json, exclusive, read_daily
from tools.live_reference_calendar import ReferenceCalendar, classify_prices

CAPITAL=1_000_000.
COMMISSION=.001425
TAX=.003
SLIPPAGE=.001


def execution_session(signal, calendar):
    nominal=calendar.next_session(signal['date'])
    return max(nominal,calendar.first_unopened(signal['generated_at']))


def _write_changed(path, value):
    path=Path(path)
    if path.exists() and json.loads(path.read_text())==value:
        return
    atomic_json(path,value)


def simulate(signals, prices, as_of, calendar):
    end=str(pd.Timestamp(as_of).date())
    signals=sorted((s for s in signals if s['status']=='OK'),key=lambda s:s['date'])
    if len({s['date'] for s in signals})!=len(signals):
        raise ValueError('STOP duplicate signal date')
    p=prices.copy();p['Date']=pd.to_datetime(p.Date);p['stock_id']=p.stock_id.astype(str)
    # Only signal-day marks and later prices are relevant to this account.
    # Earlier history remains in the source manifest, not in every ledger replay.
    begin=min((s['date'] for s in signals),default=end)
    p=p[(p.Date>=pd.Timestamp(begin))&(p.Date<=pd.Timestamp(end))]
    if p.duplicated(['Date','stock_id']).any():
        raise ValueError('STOP duplicate price keys')
    lookup={(str(r.Date.date()),r.stock_id):r for r in p.itertuples(index=False)}
    days=sorted(str(d.date()) for d in p.Date.unique() if calendar.is_session(d))
    scheduled=[(execution_session(s,calendar),s) for s in signals]
    timing=[]
    for requested,s in scheduled:
        nominal=calendar.next_session(s['date']);d=nominal;delay=0
        while d<requested:
            delay+=1;d=calendar.next_session(d)
        timing.append(dict(signal_date=s['date'],generated_at=s['generated_at'],nominal_open=nominal,
                           requested_open=requested,delay_sessions=delay,late=bool(s.get('late')) or requested>nominal))
    pending=min((d for d,s in scheduled),default=None)
    policy=dict(initial_capital=CAPITAL,top_n=30,rebalance_sessions=20,fractional_shares=True,
                commission=COMMISSION,sell_tax=TAX,slippage=SLIPPAGE,
                amount_proxy='adjusted_close_x_volume',missing_price_policy='T6_LAST_CLOSE_FIRST_UNAVAILABLE_CLOSE',
                evidence_class='REFERENCE_PAPER_CURRENT_VINTAGE_NOT_EXECUTABLE_NOT_PIT_CERTIFIED')
    accounts={book:dict(cash=CAPITAL,holdings={}) for book in ('strategy','benchmark')}
    trades=[];nav=[];events=[];first=None;last_rebalance=None

    def price(day,code,field):
        r=lookup.get((day,code));v=getattr(r,field,None)
        return float(v) if v is not None and np.isfinite(v) and v>0 else None

    def sell(book,day,code,mark,reason,signal_date):
        account=accounts[book];holding=account['holdings'].pop(code)
        fill=mark*(1-SLIPPAGE);gross=holding['shares']*fill
        fee=gross*COMMISSION;tax=gross*TAX
        account['cash']+=gross-fee-tax
        trades.append(dict(book=book,date=day,stock_id=code,side='SELL',shares=holding['shares'],
                           price=fill,notional=gross,commission=fee,tax=tax,reason=reason,signal_date=signal_date))

    for i,day in enumerate(days):
        available=[s for d,s in scheduled if d<=day]
        if not available:
            continue
        signal=max(available,key=lambda s:s['date'])
        if last_rebalance is None or i-last_rebalance>=20:
            nominal=calendar.next_session(signal['date']);requested=execution_session(signal,calendar)
            selections=sorted((r for r in signal['rows'] if r['tradable']),key=lambda r:(r['rank'],r['stock_id']))
            if not selections:
                events.append(dict(date=day,reason='NO_TRADABLE_SELECTION',signal_date=signal['date']))
                continue
            if first is None and not any(price(day,r['stock_id'],'Open') is not None for r in selections[:30]):
                events.append(dict(date=day,reason='NO_SELECTED_OPEN_DEFER_INITIAL_ENTRY',signal_date=signal['date']))
                continue
            for book,selected in [('strategy',selections[:30]),('benchmark',selections)]:
                account=accounts[book]
                for code in sorted(list(account['holdings'])):
                    opening=price(day,code,'Open')
                    if opening is not None:
                        sell(book,day,code,opening,'REBALANCE',signal['date'])
                    else:
                        events.append(dict(date=day,book=book,stock_id=code,reason='MISSING_OPEN_HOLD'))
                budget=account['cash']/len(selected)
                for row in selected:
                    code=row['stock_id'];opening=price(day,code,'Open')
                    if code in account['holdings'] or opening is None:
                        events.append(dict(date=day,book=book,stock_id=code,reason='MISSING_OPEN_OR_RETAINED_NO_BUY'))
                        continue
                    fill=opening*(1+SLIPPAGE);gross=budget/(1+COMMISSION);shares=gross/fill
                    fee=gross*COMMISSION;account['cash']-=gross+fee
                    previous=p[(p.stock_id==code)&(p.Date<pd.Timestamp(day))].sort_values('Date').tail(1)
                    prior=float(previous.Close.iloc[0]) if len(previous) and np.isfinite(previous.Close.iloc[0]) and previous.Close.iloc[0]>0 else None
                    account['holdings'][code]=dict(shares=shares,last_close=prior)
                    trades.append(dict(book=book,date=day,stock_id=code,side='BUY',shares=shares,price=fill,
                                       notional=gross,commission=fee,tax=0.,reason='REBALANCE',signal_date=signal['date']))
            first=first or day;last_rebalance=i
            events.append(dict(date=day,reason='REBALANCE',signal_date=signal['date'],
                               nominal_open=nominal,requested_open=requested,
                               late=bool(signal.get('late')) or requested>nominal,
                               delay_sessions=sum(1 for d in days if nominal<=d<day),
                               calendar_roll=day>requested))
        values={}
        for book,account in accounts.items():
            for code in sorted(list(account['holdings'])):
                holding=account['holdings'][code];mark=price(day,code,'Close')
                if mark is None:
                    # Exact T6 convention: last observed close, permanent exit.
                    # This is a conservative simulated sale, not a fill claim.
                    if holding['last_close'] is None:
                        raise ValueError('STOP T6 preceding close unknown')
                    sell(book,day,code,holding['last_close'],'T6_LAST_CLOSE',None)
                else:
                    holding['last_close']=mark
            value=account['cash']+sum(h['shares']*h['last_close'] for h in account['holdings'].values())
            values[book]=float(value)
        nav.append(dict(date=day,nav=values['strategy'],benchmark_nav=values['benchmark'],
                        return_since_inception=values['strategy']/CAPITAL-1,
                        benchmark_return_since_inception=values['benchmark']/CAPITAL-1))
    holdings=[dict(book=book,stock_id=code,**h) for book,a in accounts.items() for code,h in sorted(a['holdings'].items())]
    if first is None and pending is not None and pending<=end:
        pending=calendar.next_session(end)
    return dict(status='ACTIVE' if first else ('PENDING_OPEN' if scheduled else 'BLOCKED_NO_SIGNALS'),
                as_of=end,start_date=first,pending_open=None if first else pending,policy=policy,
                cash={k:float(a['cash']) for k,a in accounts.items()},nav=nav,holdings=holdings,trades=trades,events=events,
                calendar_source=calendar.source,signal_timing=timing)


def run_paper(root, signals, prices, as_of, calendar):
    root=Path(root)
    with exclusive(root):
        result=simulate(signals,prices,as_of,calendar)
        # Input identity is private; public package reprojects explicit fields.
        result['signal_sha256']=hashlib.sha256(json.dumps(signals,sort_keys=True).encode()).hexdigest()
        result['price_sha256']=hashlib.sha256(pd.util.hash_pandas_object(prices,index=True).values.tobytes()).hexdigest()
        _write_changed(root/'paper/ledger.json',result)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--prices',type=Path,required=True)
    parser.add_argument('--as-of',required=True)
    a=parser.parse_args()
    signals=read_daily(a.root)
    if any(s['status']=='OK' for s in signals):
        prices,_,_=classify_prices(pd.read_parquet(a.prices))
    else:
        prices=pd.DataFrame(columns=['Date','stock_id','Open','Close'])
    c=ReferenceCalendar(prices.Date.unique())
    r=run_paper(a.root,signals,prices,a.as_of,c)
    print(json.dumps({k:r[k] for k in ('status','as_of','start_date','pending_open')}))


if __name__=='__main__':main()
