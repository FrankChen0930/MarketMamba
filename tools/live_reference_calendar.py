"""Approved F3b coverage calendar, independent of weekday or index presence.

The first observed date seeds the history. Until twenty accepted dates exist,
use all preceding accepted dates (expanding warmup). Never use future counts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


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
