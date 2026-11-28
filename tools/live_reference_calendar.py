"""Approved F3b coverage calendar, independent of weekday or index presence.

The first observed date seeds the history. Until twenty accepted dates exist,
use all preceding accepted dates (expanding warmup). Never use future counts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def holiday_closures(document):
    """TWSE annual tables, including ROC OpenAPI dates. Trading markers stay open."""
    rows = document if isinstance(document, list) else [
        dict(Date=r[0], Name=r[1], Description=r[2]) for r in document['data']]
    closures = set()
    for row in rows:
        name, description = row['Name'], row.get('Description', '')
        if '開始交易' in name or '最後交易' in name:
            continue  # descriptions may mention adjacent closures, not this row
        if not ('市場無交易' in name or '放假' in description or '補假' in description):
            raise ValueError('STOP unknown holiday row semantics')
        raw = row['Date']
        if len(raw) == 7 and raw.isdigit():
            raw = f'{int(raw[:3])+1911}-{raw[3:5]}-{raw[5:7]}'
        closures.add(str(pd.Timestamp(raw).date()))
    return closures


class ReferenceCalendar:
    """Bounded engineering calendar. Does not certify strict exchange execution."""
    def __init__(self, observed=(), root=None):
        import hashlib
        import json
        from pathlib import Path
        repo = Path(__file__).resolve().parents[1]
        root = Path(root or '/home/frank/projects/MarketMamba')
        paths = [repo/'research/v7/window34-calendar.json',
                 root/'.artifacts/window17-official-documents/w17-holidays.json',
                 root/'.artifacts/calendar/twse_holidaySchedule_roc116_fetched20261129.json']
        documents = [json.loads(p.read_text()) for p in paths]
        self.closures = {r['session'] for r in documents[0]['known_closures']}
        self.closures |= holiday_closures(documents[1]) | holiday_closures(documents[2])
        self.observed = {str(pd.Timestamp(d).date()) for d in observed}
        self.source = {'policy':'weekday_minus_official_closures_observed_makeup',
                       'files':[{'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
                       'supported_years':[2026,2027]}

    def is_session(self, day):
        t = pd.Timestamp(day)
        if t.year not in (2026,2027):
            raise ValueError('STOP calendar year not covered')
        d = str(t.date())
        return d in self.observed or (t.weekday() < 5 and d not in self.closures)

    def next_session(self, day):
        t = pd.Timestamp(day) + pd.Timedelta(days=1)
        while not self.is_session(t):
            t += pd.Timedelta(days=1)
        return str(t.date())

    def first_unopened(self, generated_at):
        stamp=pd.Timestamp(generated_at)
        if stamp.tzinfo is None:
            raise ValueError('STOP generated_at requires timezone')
        stamp=stamp.tz_convert('Asia/Taipei');day=str(stamp.date())
        if not self.is_session(day) or stamp>=pd.Timestamp(day+'T09:00:00',tz='Asia/Taipei'):
            return self.next_session(day)
        return day


def classify_prices(prices, macro=None):
    frame = prices.copy()
    frame['Date'] = pd.to_datetime(frame.Date)
    frame['stock_id'] = frame.stock_id.astype(str)
    if frame.duplicated(['Date', 'stock_id']).any():
        raise ValueError('STOP duplicate price keys')
    counts = frame.groupby('Date').stock_id.nunique().sort_index()
    if counts.empty:
        raise ValueError('STOP empty price calendar')
    twii = set()
    if macro is not None and 'TWII_Close' in macro:
        twii = set(pd.to_datetime(macro.loc[pd.to_numeric(macro.TWII_Close, errors='coerce').notna(), 'Date']))
    history, records, days = [], [], []
    for day, count in counts.items():
        previous = history[-20:]
        median = float(np.median(previous)) if previous else None
        accepted = median is None or count >= .5 * median
        records.append(dict(Date=day, price_stocks=int(count), previous_accepted_count=len(previous),
                            previous_median=median, threshold=None if median is None else .5 * median,
                            twii_present=day in twii, accepted=accepted,
                            reason='ACCEPTED' if accepted else 'BELOW_HALF_PREVIOUS_20_ACCEPTED_MEDIAN'))
        if accepted:
            history.append(int(count))
            days.append(day)
    mask = frame.Date.isin(days)
    quarantine = frame.loc[~mask].copy()
    quarantine['reason'] = 'BELOW_HALF_PREVIOUS_20_ACCEPTED_MEDIAN'
    return frame.loc[mask].copy(), quarantine, pd.DataFrame(records)


def frozen_comparison(accepted, frozen):
    accepted = pd.DatetimeIndex(accepted).unique().sort_values()
    frozen = pd.DatetimeIndex(frozen).unique().sort_values()
    if not len(frozen):
        raise ValueError('STOP empty frozen calendar')
    within = accepted[(accepted >= frozen.min()) & (accepted <= frozen.max())]
    extra, missing = within.difference(frozen), frozen.difference(within)
    return dict(status='PASS' if not len(extra) + len(missing) else 'STOP',
                first=str(frozen.min().date()), last=str(frozen.max().date()), frozen_sessions=len(frozen),
                compared_days=len(pd.date_range(frozen.min(), frozen.max())),
                difference_days=len(extra) + len(missing),
                extra=extra.strftime('%Y-%m-%d').tolist(), missing=missing.strftime('%Y-%m-%d').tolist())
