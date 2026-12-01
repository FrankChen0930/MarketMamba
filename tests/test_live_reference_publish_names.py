"""Company names are display metadata; no signal or ledger is mutated."""
import json

import pandas as pd
import pytest

from tools import live_reference as live
from tools import live_reference_publish as pub


def test_name_sources_priority_normalization_and_unknown(tmp_path):
    mapping = tmp_path / 'mapping.json'
    mapping.write_text(json.dumps({'2330.TW': '台積電', '6488.TWO': '環球晶', '9999.TW': '',
                                   'EMPTY.TW': None, 'NAN.TW': 'nan', '0050.TW': '元大台灣50'}))
    info = tmp_path / 'info.parquet'
    pd.DataFrame({'stock_id': ['2330', '1234', '1234', '9999'],
                  'stock_name': ['不採用', '舊名', '新名', None],
                  'date': ['2025-01-01', '2025-01-01', '2026-01-01', '2026-01-01']}).to_parquet(info)
    names = live.load_stock_names(mapping, info)
    assert names == {'2330': '台積電', '6488': '環球晶', '1234': '新名', '0050': '元大台灣50'}
    assert live.load_stock_names(mapping, tmp_path / 'absent.parquet')['2330'] == '台積電'
    assert live.load_stock_names(tmp_path / 'absent.json', tmp_path / 'absent.parquet') == {}


def test_publish_enriches_all_projections_counts_missing_without_private_mutation(tmp_path):
    root = tmp_path / 'private'
    day = root / 'daily/2026-11-30'
    day.mkdir(parents=True)
    payload = dict(date='2026-11-30', status='OK', model_id='fixture',
                   generated_at='2026-12-01T08:00:00+08:00', late=False,
                   rows=[dict(stock_id=code, name='', rank=i+1, percentile=1-i/2,
                              tradable=True, data_gaps=0) for i, code in enumerate(['2330', 'UNKNOWN'])])
    private = day / 'result.json'
    private.write_text(json.dumps(payload))
    original = private.read_bytes()
    ledger = dict(status='ACTIVE', as_of='2026-11-30', start_date='2026-11-30',
                  holdings=[dict(book='strategy', stock_id='2330', shares=1, last_close=100)],
                  trades=[dict(book='strategy', stock_id='UNKNOWN', date='2026-11-30',
                               side='BUY', shares=1, price=100, notional=100,
                               commission=1, tax=0, reason='REBALANCE', signal_date='2026-11-27')],
                  events=[dict(date='2026-11-30', reason='REBALANCE', secret='never public')])
    (root / 'paper').mkdir()
    (root / 'paper/ledger.json').write_text(json.dumps(ledger))
    out = tmp_path / 'public'
    pub.build_package(root, out, names={'2330': '台積電'})
    def read(path):
        return json.loads((out / 'data/reference' / path).read_text())
    for path in ['latest.json', 'daily/2026-11-30.json']:
        assert read(path)['rows']['name'] == ['台積電', '']
        assert read(path)['missing_name_count'] == 1
    assert read('latest.json')['top30'][0]['name'] == '台積電'
    assert read('paper/holdings.json')['rows'][0]['name'] == '台積電'
    assert read('paper/holdings.json')['missing_name_count'] == 0
    assert read('paper/trades.json')['rows'][0]['name'] == ''
    assert read('paper/trades.json')['missing_name_count'] == 1
    assert read('status.json')['last_rebalance_date'] == '2026-11-30'
    assert private.read_bytes() == original
    assert 'secret' not in (out / 'data/reference/status.json').read_text()
    pub.validate_package(out)
    broken = read('latest.json')
    broken['missing_name_count'] = 0
    (out / 'data/reference/latest.json').write_text(json.dumps(broken))
    with pytest.raises(ValueError, match='name count'):
        pub.validate_package(out)
