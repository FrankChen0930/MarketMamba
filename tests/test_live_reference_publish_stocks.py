"""Public stock snapshots never publish private features or adjusted quotes."""
import json
import pandas as pd
import pytest
from tools import live_reference_publish as pub


def fixture(tmp_path):
    root = tmp_path / 'private'
    day = root / 'daily/2026-11-30'
    day.mkdir(parents=True)
    (day / 'result.json').write_text(json.dumps(dict(date='2026-11-30', status='OK', model_id='test',
        generated_at='2026-12-01T08:00:00+08:00', late=False,
        rows=[dict(stock_id='2330', name='台積電', rank=1, percentile=1, tradable=True, data_gaps=0,
                   TEJ_revenue=999, revenue=888)])))
    (root / 'paper').mkdir()
    (root / 'paper/ledger.json').write_text(json.dumps(dict(as_of='2026-11-30',
        holdings=[dict(book='strategy', stock_id='2330', shares=2, last_close=60)],
        trades=[dict(book='strategy', stock_id='2330', date='2026-11-27', side='BUY', shares=2,
                     price=50.05, notional=100.1, commission=.1, tax=0, reason='REBALANCE', signal_date='2026-11-26')],
        policy={'slippage': .001})))
    data = tmp_path / 'data'
    (data / '_raw_prices').mkdir(parents=True)
    prices = pd.DataFrame([dict(Date=d, stock_id='2330', Open=o, High=c+1, Low=o-1, Close=c, Volume=1000)
                           for d,o,c in [('2026-11-27',100,101),('2026-11-30',110,120)]])
    prices.to_parquet(data / '_raw_prices/raw_2026.parquet')
    adjusted = prices.copy(); adjusted[['Open','High','Low','Close']] /= 2
    adjusted.to_parquet(data / 'prices_raw.parquet')
    pd.DataFrame([dict(Date='2026-11-30', stock_id='2330', PER=20, PBR=3, DY=2,
                       TEJ_secret=123, revenue=999)]).to_parquet(data / 'per_raw.parquet')
    return root, data


def test_raw_close_holdings_stocks_cleanup_and_privacy(tmp_path):
    root, data = fixture(tmp_path)
    out = tmp_path / 'public'
    pub.build_package(root, out, names={}, data_root=data)
    read = lambda p: json.loads((out / 'data/reference' / p).read_text())
    assert read('latest.json')['rows']['close'] == [60]
    h = read('paper/holdings.json')['rows'][0]
    assert h['cost_price'] == pytest.approx(50.05)
    assert h['last_price'] == 60
    assert h['unrealized_return'] == pytest.approx(120/100.1-1)
    assert h['market_value'] == 120  # original ledger valuation stays adjusted
    assert h['price_basis'] == 'signal_session_close'
    s = read('stocks/2330.json')
    assert 'candles' not in s and 'price_as_of' not in s
    assert h['cost_basis_note']
    assert s['rank_history'][0]['rank'] == 1
    assert s['fundamentals']['pe'] == 20
    assert 'TEJ' not in json.dumps(s) and 'revenue' not in json.dumps(s)
    (out / 'data/reference/stocks/9999.json').write_text('{}')
    pub.build_package(root, out, names={}, data_root=data)
    assert not (out / 'data/reference/stocks/9999.json').exists()
    pub.validate_package(out)


def test_missing_prices_keeps_ledger_cost_and_return(tmp_path):
    root, data = fixture(tmp_path)
    (data / 'prices_raw.parquet').unlink()
    out = tmp_path / 'public'
    pub.build_package(root, out, names={}, data_root=data)
    v = json.loads((out / 'data/reference/latest.json').read_text())
    assert v['rows']['close'] == [None]
    h = json.loads((out / 'data/reference/paper/holdings.json').read_text())['rows'][0]
    assert h['last_price'] is None
    assert h['cost_price'] == pytest.approx(50.05)
    assert h['unrealized_return'] == pytest.approx(120/100.1-1)


def test_snapshot_universe_top100_plus_all_books_and_strict_allowlist(tmp_path):
    root, data = fixture(tmp_path)
    path = root / 'daily/2026-11-30/result.json'
    p = json.loads(path.read_text())
    p['rows'] = [dict(stock_id=f'{i:04}', name='', rank=i+1, percentile=1-i/102,
                      tradable=False, data_gaps=1) for i in range(102)]
    path.write_text(json.dumps(p))
    out = tmp_path / 'out'
    pub.build_package(root, out, names={}, data_root=data)
    index = json.loads((out / 'data/reference/stocks/index.json').read_text())
    assert len(index['codes']) == 101 and '2330' in index['codes']
    assert '0099' in index['codes'] and '0100' not in index['codes']
    pub.validate_package(out)
    stock = out / 'data/reference/stocks/2330.json'
    v = json.loads(stock.read_text()); v['TEJ_monthly_revenue'] = 1
    stock.write_text(json.dumps(v))
    with pytest.raises(Exception, match='Additional properties'):
        pub.validate_package(out)


def test_public_source_summaries_require_twenty_complete_sessions_and_no_future(tmp_path):
    root, data = fixture(tmp_path)
    dates = pd.bdate_range(end='2026-11-30', periods=21).strftime('%Y-%m-%d')
    pd.DataFrame([dict(Date=d, stock_id='2330', Foreign_Net=100, Investment_Trust_Net=-10)
                  for d in dates]).to_parquet(data / 'institutional_raw.parquet')
    pd.DataFrame([dict(Date=d, stock_id='2330', Margin_Balance=i) for i,d in enumerate(dates)]).to_parquet(data / 'margin_raw.parquet')
    out = tmp_path / 'out'
    pub.build_package(root, out, names={}, data_root=data)
    path = out / 'data/reference/stocks/2330.json'
    chips = json.loads(path.read_text())['chips']
    assert chips['foreign_net_20d'] == 2000
    assert chips['trust_net_20d'] == -200
    assert chips['margin_change_20d'] == 20
    # A conflicting duplicate observation must fail closed, never pick a row.
    rows = pd.read_parquet(data / 'prices_raw.parquet')
    dup = rows.iloc[[-1]].copy(); dup['Close'] = 999
    future = rows.iloc[[-1]].copy(); future['Date'] = '2026-12-02'
    pd.concat([rows,dup,future]).to_parquet(data / 'prices_raw.parquet')
    pub.build_package(root, out, names={}, data_root=data)
    latest = json.loads((out / 'data/reference/latest.json').read_text())
    assert latest['rows']['close'] == [None]
    assert 'candles' not in json.loads(path.read_text())


def test_cost_uses_ledger_fill_not_revised_adjusted_vintage(tmp_path):
    root, data = fixture(tmp_path)
    adjusted = pd.read_parquet(data / 'prices_raw.parquet')
    adjusted['Open'] /= 2  # a revised adjustment vintage must not double raw cost
    adjusted.to_parquet(data / 'prices_raw.parquet')
    out = tmp_path / 'out'
    pub.build_package(root, out, names={}, data_root=data)
    h = json.loads((out / 'data/reference/paper/holdings.json').read_text())['rows'][0]
    assert h['cost_price'] == pytest.approx(50.05)


def test_self_validation_rejects_history_or_stock_inventory_mismatch(tmp_path):
    root, data = fixture(tmp_path)
    out = tmp_path / 'out'
    pub.build_package(root, out, names={}, data_root=data)
    path = out / 'data/reference/stocks/2330.json'
    v = json.loads(path.read_text()); v['rank_history'][0]['rank'] = 2
    path.write_text(json.dumps(v))
    with pytest.raises(ValueError, match='history mismatch'):
        pub.validate_package(out)
    path.unlink()
    with pytest.raises(ValueError, match='universe mismatch'):
        pub.validate_package(out)


def test_older_v2_without_raw_fields_still_validates(tmp_path):
    root, data = fixture(tmp_path)
    out = tmp_path / 'out'
    pub.build_package(root, out, names={}, data_root=data)
    for p in [out / 'data/reference/latest.json', out / 'data/reference/daily/2026-11-30.json']:
        v = json.loads(p.read_text()); del v['rows']['close']; del v['price_basis']
        p.write_text(json.dumps(v))
    pub.validate_package(out)


def test_invalid_raw_ohlc_cannot_be_presented_as_a_valid_close(tmp_path):
    root, data = fixture(tmp_path)
    path = data / 'prices_raw.parquet'
    rows = pd.read_parquet(path); rows.loc[1,'Close'] = 999
    rows.to_parquet(path)
    out = tmp_path / 'out'
    pub.build_package(root, out, names={}, data_root=data)
    latest = json.loads((out / 'data/reference/latest.json').read_text())
    assert latest['rows']['close'] == [None]


def test_backward_adjusted_history_only_latest_session_is_raw(tmp_path):
    from tools.live_reference_stock import PublicStockData
    root, data = fixture(tmp_path)
    path = data / 'prices_raw.parquet'
    prices = pd.read_parquet(path)
    prices.loc[0, ['Open', 'High', 'Low', 'Close']] *= .8  # dividend revises history
    prices.to_parquet(path)
    view = PublicStockData(data, '2026-11-01', '2026-11-30', {'2330'})
    assert view.close('2026-11-27', '2330') is None
    assert view.close('2026-11-30', '2330') == 60
    # Historical backfill cannot redefine the global maximum using its end filter.
    backfill = PublicStockData(data, '2026-11-01', '2026-11-27', {'2330'})
    assert backfill.close('2026-11-27', '2330') is None
    assert backfill.close('2026-11-30', 'missing') is None
