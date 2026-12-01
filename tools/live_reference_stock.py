"""Read-only public-source display projection; never imports a writing fetcher.

Existing publisher owns output lifecycle. Only explicit columns from latest-session FinMind
prices and public PER/institutional/margin tables are admitted. No revenue input.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_DATA = Path('/home/frank/projects/MarketMamba/Data/processed_v6')


def finite(value, positive=False):
    try:
        number = float(value)
        return number if math.isfinite(number) and (not positive or number > 0) else None
    except (TypeError, ValueError):
        return None


class PublicStockData:
    def __init__(self, root, start, end, codes):
        self.root = Path(root)
        self.start, self.end = start, end
        self.codes = sorted(codes)
        path = self.root / 'prices_raw.parquet'
        # Compute the GLOBAL maximum before applying date/code filters. Historical
        # backfills must never relabel adjusted history as an original quote.
        dates = pd.read_parquet(path, columns=['Date']) if path.exists() else pd.DataFrame(columns=['Date'])
        latest = pd.to_datetime(dates.Date).max()
        self.latest_date = latest.strftime('%Y-%m-%d') if pd.notna(latest) else None
        self.raw = self._raw()
        self.lookup = {(r.Date, r.stock_id): r for r in self.raw.itertuples(index=False)}

    def table(self, path, columns, start=None, end=None):
        path = Path(path)
        if not path.exists() or not self.codes:
            return pd.DataFrame(columns=columns)
        schema = pq.read_schema(path)
        if not set(columns) <= set(schema.names):
            return pd.DataFrame(columns=columns)
        date_type = schema.field('Date').type
        lo, hi = start or self.start, end or self.end
        if pa.types.is_timestamp(date_type) or pa.types.is_date(date_type):
            lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
        filters = [('Date', '>=', lo), ('Date', '<=', hi), ('stock_id', 'in', self.codes)]
        frame = pd.read_parquet(path, columns=columns, filters=filters)
        frame['Date'] = pd.to_datetime(frame.Date).dt.strftime('%Y-%m-%d')
        frame['stock_id'] = frame.stock_id.astype(str)
        # Conflicting duplicate public observations are unknown, never arbitrary.
        frame = frame.drop_duplicates()
        frame = frame[~frame.duplicated(['Date','stock_id'], keep=False)]
        return frame.sort_values(['Date','stock_id'])

    def _raw(self):
        columns = ['Date','stock_id','Open','High','Low','Close','Volume']
        frame = self.table(self.root / 'prices_raw.parquet', columns,
                           start=self.latest_date, end=self.latest_date) if self.latest_date else pd.DataFrame(columns=columns)
        if frame.empty:
            return frame
        values = ['Open','High','Low','Close','Volume']
        frame[values] = frame[values].apply(pd.to_numeric,errors='coerce')
        valid = np.isfinite(frame[values]).all(axis=1) & (frame.Volume >= 0)
        valid &= (frame.Low > 0) & (frame.Low <= frame[['Open','Close']].min(axis=1))
        valid &= frame.High >= frame[['Open','Close']].max(axis=1)
        return frame[valid]

    def close(self, date, code):
        if date != self.latest_date:
            return None
        row = self.lookup.get((date, code))
        return finite(getattr(row, 'Close', None), True)

    def holding(self, row, ledger):
        code = row['stock_id']
        # The paper simulator fully exits a lot before buying again. Reject an
        # incomplete/mismatched lot rather than inventing an average cost.
        lots = [t for t in ledger.get('trades', []) if t['book'] == row['book'] and t['stock_id'] == code]
        last = lots[-1] if lots else None
        cost = None
        if last and last['side'] == 'BUY' and math.isclose(last['shares'], row['shares']):
            cost = finite(last.get('price'), True)
        price = self.close(self.latest_date, code)
        # Return follows the simulator's existing valuation and recorded cost,
        # never recompute NAV/holdings with a revised price vintage.
        value = finite(row.get('market_value'), True)
        shares = finite(row.get('shares'), True)
        return dict(cost_price=cost, last_price=price,
                    last_price_date=self.latest_date if price is not None else None,
                    unrealized_return=value/(shares*cost)-1 if value and shares and cost else None,
                    price_basis='signal_session_close', market_value_basis='adjusted_ledger',
                    cost_basis_note='成本採模擬帳本成交價（含成交滑價）；若後續除權息造成歷史還原價修訂，成本保留成交時版本，未實現依帳本市值與成本計算，非含息總報酬。')

    def snapshots(self, selected, days, names):
        valuation = self.table(self.root / 'per_raw.parquet', ['Date','stock_id','PER','PBR','DY'])
        inst = self.table(self.root / 'institutional_raw.parquet', ['Date','stock_id','Foreign_Net','Investment_Trust_Net'])
        margin = self.table(self.root / 'margin_raw.parquet', ['Date','stock_id','Margin_Balance'])
        info_path = self.root / 'stock_info.parquet'
        info = pd.read_parquet(info_path, columns=['stock_id','type']) if info_path.exists() else pd.DataFrame(columns=['stock_id','type'])
        per_groups=dict(tuple(valuation.groupby('stock_id')))
        inst_groups=dict(tuple(inst.groupby('stock_id')))
        margin_groups=dict(tuple(margin.groupby('stock_id')))
        expected_inst=set(inst.Date.drop_duplicates().tail(20))
        expected_margin=set(margin.Date.drop_duplicates().tail(21))
        histories={}
        for day in days:
            if day['status']!='OK':continue
            for row in day.get('rows',[]):
                histories.setdefault(row['stock_id'],[]).append(dict(date=day['date'],rank=row['rank'],
                    percentile=round(row['percentile'],4) if row.get('percentile') is not None else None))
        for code in sorted(selected):
            per = per_groups.get(code,valuation.iloc[:0]).tail(1)
            chips = inst_groups.get(code,inst.iloc[:0]).tail(20)
            balances = margin_groups.get(code,margin.iloc[:0]).tail(21)
            def net(column):
                vals = [finite(v) for v in chips[column]]
                return sum(vals) if len(vals) == 20 and set(chips.Date)==expected_inst and all(v is not None for v in vals) else None
            balance = [finite(v) for v in balances.Margin_Balance]
            markets = set(info[info.stock_id.astype(str) == code]['type'].str.lower())
            market = 'TPEX' if markets == {'tpex'} else 'TWSE' if markets == {'twse'} else None
            history = histories.get(code,[])
            yield code, dict(schema_version=2, stock_id=code, name=names.get(code,''), as_of=self.end,
                market=market,
                fundamentals=dict(date=per.iloc[0].Date if len(per) else None,
                    **{k:finite(per.iloc[0][c]) if len(per) else None for k,c in [('pe','PER'),('pb','PBR'),('dividend_yield','DY')]}),
                chips=dict(date=chips.iloc[-1].Date if len(chips) else None, sessions=len(set(chips.Date)&expected_inst),
                    foreign_net_20d=net('Foreign_Net'), trust_net_20d=net('Investment_Trust_Net'),
                    margin_date=balances.iloc[-1].Date if len(balances) else None,
                    margin_sessions=max(0,len(set(balances.Date)&expected_margin)-1),
                    margin_change_20d=balance[-1]-balance[0] if len(balance)==21 and set(balances.Date)==expected_margin and all(v is not None for v in balance) else None),
                rank_history=history, public_sources=['TWSE','TPEx','FinMind'])
