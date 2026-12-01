"""Offline regression against the production working-tree copy, never formal Data."""
import importlib.util
import logging
from pathlib import Path
import sys
import types

import pandas as pd
import pytest

ROOT = Path('/home/frank/projects/MarketMamba')
SOURCE = ROOT / '.artifacts/fetcher-fix-20261201/src'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def modules(tmp_path, monkeypatch):
    config = types.ModuleType('marketmamba.config')
    for key in ('DATA_END_DATE', 'DATA_SOURCE_PRIORITY', 'DATA_START_DATE',
                'FINMIND_TOKEN', 'MARGIN_FORWARD_FILL', 'TPEX_INSTITUTIONAL_URL',
                'TWSE_INSTITUTIONAL_URL'):
        setattr(config, key, '')
    config.DATA_DIR = config.PROCESSED_DIR = tmp_path
    monkeypatch.setitem(sys.modules, 'marketmamba.config', config)
    requests = types.ModuleType('requests')
    def blocked(*args, **kwargs):
        raise AssertionError('Network forbidden in partial-day tests')
    requests.get = requests.post = blocked
    monkeypatch.setitem(sys.modules, 'requests', requests)
    monkeypatch.setitem(sys.modules, 'yfinance', types.ModuleType('yfinance'))
    f = load('partial_fetcher', SOURCE / 'V6/marketmamba/data/fetcher.py')
    monkeypatch.setattr(f, 'PROCESSED_DIR', tmp_path)
    monkeypatch.setattr(f.time, 'sleep', lambda *_: None)
    monkeypatch.setitem(sys.modules, 'marketmamba.data.fetcher', f)
    daily = load('partial_daily', SOURCE / 'V6/run_v62_daily.py')
    hygiene = types.ModuleType('marketmamba.data.hygiene')
    def max_date(path):
        df = pd.read_parquet(path)
        col = 'Date' if 'Date' in df else 'date'
        return pd.to_datetime(df[col]).max()
    hygiene._max_date = max_date
    monkeypatch.setitem(sys.modules, 'marketmamba.data.hygiene', hygiene)
    return f, daily


def history(n=20, date_col='Date', size=26):
    days = pd.bdate_range('2026-10-20', periods=size)
    # A weekday closure is absent; it must not become a partial-day candidate.
    days = days.delete(8)
    frame = pd.DataFrame([(d, str(i), .1) for d in days for i in range(n)],
                         columns=[date_col, 'stock_id', 'Day_Trade_Volume'])
    return frame, days[-1].strftime('%Y-%m-%d')


def fetch_frame(day, n=20, col='Date'):
    return pd.DataFrame({col: [pd.Timestamp(day)] * n,
                         'stock_id': [str(i) for i in range(n)],
                         'Day_Trade_Volume': [.2] * n})


def call(f, monkeypatch, kind, today, fetch):
    if kind == 'margin_raw':
        monkeypatch.setattr(f, 'fetch_margin_direct', fetch)
        return f._catch_up_margin(today)
    if kind == 'daytrade_raw':
        monkeypatch.setattr(f, 'fetch_daytrade_direct', fetch)
        monkeypatch.setattr(f, 'daytrade_shares_to_ratio', lambda df: df)
        return f._catch_up_daytrade(today)
    return f._catch_up_generic(kind, fetch, today,
                              date_col='date' if kind == 'foreign_shareholding_raw' else 'Date')


KINDS = ['margin_raw', 'daytrade_raw', 'foreign_shareholding_raw',
         'institutional_raw', 'per_raw', 'securities_raw']


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('partial', [False, True])
def test_existing_full_or_partial_day(modules, tmp_path, monkeypatch, kind, partial):
    f, _ = modules
    col = 'date' if kind == 'foreign_shareholding_raw' else 'Date'
    df, today = history(date_col=col)
    if partial:
        df = df[~((df[col] == pd.Timestamp(today)) & (df.stock_id.astype(int) >= 8))]
    path = tmp_path / f'{kind}.parquet'
    df.to_parquet(path, index=False)
    seen = []
    def fetch(day):
        seen.append(day)
        return fetch_frame(day, col=col)
    count, done = call(f, monkeypatch, kind, today, fetch)
    assert seen == ([today] if partial else [])
    assert done == seen
    assert count == (20 if partial else 0)
    out = pd.read_parquet(path)
    newest = out[out[col] == pd.Timestamp(today)]
    assert len(newest) == 20
    assert not out.duplicated([col, 'stock_id']).any()
    assert set(newest.Day_Trade_Volume) == ({.2} if partial else {.1})


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('result', ['small', 'none', 'exception'])
def test_retry_still_partial_warns(modules, tmp_path, monkeypatch, caplog, kind, result):
    f, _ = modules
    col = 'date' if kind == 'foreign_shareholding_raw' else 'Date'
    df, today = history(date_col=col)
    df = df[~((df[col] == pd.Timestamp(today)) & (df.stock_id.astype(int) >= 8))]
    df.to_parquet(tmp_path / f'{kind}.parquet', index=False)
    def fetch(day):
        if result == 'exception':
            raise TimeoutError('synthetic timeout')
        return None if result == 'none' else fetch_frame(day, 7, col)
    with caplog.at_level(logging.WARNING):
        call(f, monkeypatch, kind, today, fetch)
    assert any(kind in r.message and 'partial' in r.message.lower()
               for r in caplog.records if r.levelno >= logging.WARNING)


def test_holiday_and_old_partial_not_retried(modules, tmp_path, monkeypatch):
    f, _ = modules
    df, today = history(size=35)
    old = sorted(df.Date.unique())[-6]
    df = df[~((df.Date == old) & (df.stock_id.astype(int) >= 8))]
    df.to_parquet(tmp_path / 'margin_raw.parquet', index=False)
    def forbidden(day):
        pytest.fail(f'unexpected retry: {day}')
    assert call(f, monkeypatch, 'margin_raw', today, forbidden) == (0, [])


def test_freshness_flags_partial_and_missing(modules, tmp_path, monkeypatch, caplog):
    _, daily = modules
    df, today = history()
    df.to_parquet(tmp_path / 'prices_raw.parquet', index=False)
    df = df[~((df.Date == pd.Timestamp(today)) & (df.stock_id.astype(int) >= 8))]
    df.to_parquet(tmp_path / 'margin_raw.parquet', index=False)
    monkeypatch.setattr(daily, 'DAILY_SOURCES', ['margin_raw'])
    with caplog.at_level(logging.INFO):
        complete, missing = daily.check_freshness()
    assert complete == {'margin_raw': False}
    assert len(missing) == 1 and '部分' in missing[0]
    assert '❌ 部分 40%' in caplog.text


@pytest.mark.parametrize('kind', ['margin', 'daytrade', 'foreign_shareholding', 'institutional'])
@pytest.mark.parametrize('bad', ['TWSE', 'TPEx'])
@pytest.mark.parametrize('mode', ['none', 'empty', 'exception'])
def test_market_warning_and_other_market_survives(modules, monkeypatch, caplog, kind, bad, mode):
    f, _ = modules
    for market in ['TWSE', 'TPEx']:
        name = (f'fetch_institutional_{market.lower()}' if kind == 'institutional'
                else f'fetch_{kind}_{market.lower()}_direct')
        def fetch(day, market=market):
            if market == bad:
                if mode == 'exception':
                    raise TimeoutError('synthetic timeout')
                return pd.DataFrame() if mode == 'empty' else None
            return fetch_frame(day, col='date' if kind == 'foreign_shareholding' else 'Date')
        monkeypatch.setattr(f, name, fetch)
    with caplog.at_level(logging.WARNING):
        out = getattr(f, f'fetch_{kind}_direct')('2026-11-30')
    assert len(out) == 20
    assert any(bad in r.message for r in caplog.records if r.levelno >= logging.WARNING)


def test_institutional_endpoints_have_no_date(modules, monkeypatch):
    f, _ = modules
    frame = fetch_frame('2026-11-30').drop(columns='Date')
    monkeypatch.setattr(f, 'fetch_institutional_twse', lambda d: frame)
    monkeypatch.setattr(f, 'fetch_institutional_tpex', lambda d: None)
    out = f.fetch_institutional_direct('2026-11-30')
    assert set(pd.to_datetime(out.Date)) == {pd.Timestamp('2026-11-30')}
    assert len(out) == 20


def test_partial_triggers_existing_retry_once(modules, tmp_path, monkeypatch, caplog):
    f, daily = modules
    df, today = history()
    df.to_parquet(tmp_path / 'prices_raw.parquet', index=False)
    df = df[~((df.Date == pd.Timestamp(today)) & (df.stock_id.astype(int) >= 8))]
    df.to_parquet(tmp_path / 'margin_raw.parquet', index=False)
    calls, sleeps = [], []
    monkeypatch.setattr(daily, 'DAILY_SOURCES', ['margin_raw'])
    def update():
        calls.append(1)
        return {}
    monkeypatch.setattr(f, 'run_daily_update', update)
    monkeypatch.setattr(f.time, 'sleep', sleeps.append)
    with caplog.at_level(logging.WARNING):
        complete, missing = daily.fetch_data()
    assert len(calls) == 2 and sleeps == [600]
    assert not complete['margin_raw'] and len(missing) == 1
    assert '仍缺 1 個源，10 分後重試一次' in caplog.text


def test_daytrade_post_conversion_shortfall(modules, tmp_path, monkeypatch, caplog):
    f, _ = modules
    df, today = history()
    df = df[~((df.Date == pd.Timestamp(today)) & (df.stock_id.astype(int) >= 8))]
    df.to_parquet(tmp_path / 'daytrade_raw.parquet', index=False)
    prices = fetch_frame(today, 7).drop(columns='Day_Trade_Volume').assign(Volume=100)
    prices.to_parquet(tmp_path / 'prices_raw.parquet', index=False)
    shares = fetch_frame(today).drop(columns='Day_Trade_Volume').assign(DayTrade_Shares=20)
    monkeypatch.setattr(f, 'fetch_daytrade_direct', lambda d: shares)
    with caplog.at_level(logging.WARNING):
        count, done = f._catch_up_daytrade(today)
    assert count == 7 and done == [today]
    assert 'partial after refetch: 7 rows' in caplog.text


@pytest.mark.parametrize('rows,expected', [(16, True), (15, False)])
def test_exact_threshold_excludes_current_day(modules, tmp_path, monkeypatch, rows, expected):
    f, daily = modules
    df, today = history()
    df.to_parquet(tmp_path / 'prices_raw.parquet', index=False)
    df = df[~((df.Date == pd.Timestamp(today)) & (df.stock_id.astype(int) >= rows))]
    df.to_parquet(tmp_path / 'margin_raw.parquet', index=False)
    monkeypatch.setattr(daily, 'DAILY_SOURCES', ['margin_raw'])
    complete, _ = daily.check_freshness()
    assert complete['margin_raw'] is expected


def test_insufficient_baseline_is_unknown(modules):
    f, _ = modules
    df, today = history(size=20)
    stats = f.daily_row_coverage(df.Date)
    assert pd.isna(stats.iloc[-1]['ratio'])
    assert f._recent_partial_days(df.Date, today) == {}


@pytest.mark.parametrize('offset', [1, 4, 5])
def test_retry_window_last_five_existing_sessions(modules, tmp_path, monkeypatch, offset):
    f, _ = modules
    df, today = history(size=35)
    target = sorted(df.Date.unique())[-offset]
    df = df[~((df.Date == target) & (df.stock_id.astype(int) >= 8))]
    df.to_parquet(tmp_path / 'margin_raw.parquet', index=False)
    seen = []
    def fetch(day):
        seen.append(day)
        return fetch_frame(day)
    call(f, monkeypatch, 'margin_raw', today, fetch)
    assert seen == [pd.Timestamp(target).strftime('%Y-%m-%d')]


def test_holiday_summary_uses_latest_price_session(modules, tmp_path, monkeypatch):
    _, daily = modules
    df, today = history()
    df.to_parquet(tmp_path / 'prices_raw.parquet', index=False)
    df.to_parquet(tmp_path / 'margin_raw.parquet', index=False)
    monkeypatch.setattr(daily, 'DAILY_SOURCES', ['margin_raw'])
    # A later wall-clock holiday adds no rows; the reference remains prices' session.
    complete, missing = daily.check_freshness()
    assert complete == {'margin_raw': True} and missing == []


@pytest.mark.parametrize('missing', [False, True])
def test_fetch_only_exit_stays_before_inference(modules, monkeypatch, missing):
    import builtins
    _, daily = modules
    monkeypatch.setattr(sys, 'argv', ['run_v62_daily.py', '--fetch-only'])
    monkeypatch.setattr(daily, 'fetch_data', lambda: ({'margin_raw': not missing},
                        ['margin_raw（部分 40%）'] if missing else []))
    notifications = []
    monkeypatch.setattr(daily, 'notify', lambda *args: notifications.append(args))
    original_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        assert name not in {'run_v62_inference', 'v62_portfolio', 'progress_window'}
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert daily.main() == (1 if missing else 0)
    assert len(notifications) == int(missing)


def test_empty_source_fails_closed(modules, tmp_path, monkeypatch):
    _, daily = modules
    df, _ = history()
    df.to_parquet(tmp_path / 'prices_raw.parquet', index=False)
    df.iloc[:0].to_parquet(tmp_path / 'margin_raw.parquet', index=False)
    monkeypatch.setattr(daily, 'DAILY_SOURCES', ['margin_raw'])
    complete, missing = daily.check_freshness()
    assert not complete['margin_raw'] and len(missing) == 1


# Schema-only access to production: no formal rows are ever loaded.
import pyarrow as pa
import pyarrow.parquet as pq


def schema_case(modules, tmp_path, monkeypatch, kind, schema):
    f, _ = modules
    col = 'date' if kind == 'foreign_shareholding_raw' else 'Date'
    days = pd.bdate_range('2026-10-20', periods=26)
    today = days[-1].strftime('%Y-%m-%d')
    rows = [(d, str(i)) for d in days for i in range(20)
            if d != days[-1] or i < 8]
    arrays = []
    for field in schema:
        if field.name == col:
            vals = [d.strftime('%Y-%m-%d') if pa.types.is_string(field.type)
                    or pa.types.is_large_string(field.type) else d for d, _ in rows]
        elif field.name == 'stock_id':
            vals = [i for _, i in rows]
        elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            vals = ['unchanged' for _ in rows]
        else:
            vals = [None if i % 7 == 0 else (2**53 + 1 if pa.types.is_integer(field.type)
                    else -0.0 if i % 3 == 0 else 1) for i in range(len(rows))]
        arrays.append(pa.array(vals, type=field.type))
    before = pa.Table.from_arrays(arrays, schema=schema)
    path = tmp_path / f'{kind}.parquet'
    pq.write_table(before, path)
    original_schema = pq.read_schema(path)
    def fetch(day):
        data = {}
        for field in schema:
            if field.name == col:
                data[field.name] = [pd.Timestamp(day)] * 20
            elif field.name == 'stock_id':
                data[field.name] = [str(i) for i in range(20)]
            elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                data[field.name] = ['replacement'] * 20
            else:
                data[field.name] = [0.25 if field.name == 'Day_Trade_Volume' else 2] * 20
        return pd.DataFrame(data)
    assert call(f, monkeypatch, kind, today, fetch) == (20, [today])
    after = pq.read_table(path)
    assert after.schema.equals(original_schema, check_metadata=True)
    # Compare retained rows value-for-value AND serialized logical bytes; parquet
    # container bytes necessarily change when replacing a day.
    old = before.slice(0, 25 * 20).combine_chunks()
    mask = pa.compute.not_equal(after[col], pa.scalar(
        today if pa.types.is_large_string(schema.field(col).type)
        or pa.types.is_string(schema.field(col).type) else days[-1],
        type=schema.field(col).type))
    retained = after.filter(mask).sort_by([('stock_id', 'ascending'), (col, 'ascending')]).combine_chunks()
    old = old.sort_by([('stock_id', 'ascending'), (col, 'ascending')]).combine_chunks()
    assert retained.equals(old, check_metadata=True)
    def logical_bytes(table):
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        return sink.getvalue().to_pybytes()
    assert logical_bytes(retained) == logical_bytes(old)
    frame = after.to_pandas()
    assert not frame.duplicated([col, 'stock_id']).any()
    latest = frame[pd.to_datetime(frame[col]) == pd.Timestamp(today)]
    assert len(latest) == 20
    metric = next(x.name for x in schema if x.name not in (col, 'stock_id')
                  and pa.types.is_floating(x.type))
    assert set(latest[metric]) == ({0.25} if metric == 'Day_Trade_Volume' else {2})


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('date_type', [pa.large_string(), pa.timestamp('ns')])
def test_exact_schema_and_retained_bytes(modules, tmp_path, monkeypatch, kind, date_type):
    col = 'date' if kind == 'foreign_shareholding_raw' else 'Date'
    schema = pa.schema([(col, date_type), ('stock_id', pa.large_string()),
                        ('Day_Trade_Volume', pa.float64()), ('Foreign_Buy', pa.int64())],
                       metadata={b'identity': b'preserve-me'})
    schema_case(modules, tmp_path, monkeypatch, kind, schema)


@pytest.mark.parametrize('kind', KINDS)
def test_formal_schema_template_read_only(modules, tmp_path, monkeypatch, kind):
    formal = Path('/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6')
    schema = pq.read_schema(formal / f'{kind}.parquet')
    schema_case(modules, tmp_path, monkeypatch, kind, schema)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('bad', ['fraction', 'overflow', 'intraday'])
def test_lossy_day_skipped_unchanged_file(modules, tmp_path, monkeypatch, caplog, kind, bad):
    f, _ = modules
    col = 'date' if kind == 'foreign_shareholding_raw' else 'Date'
    df, today = history(date_col=col)
    df = df[~((df[col] == pd.Timestamp(today)) & (df.stock_id.astype(int) >= 8))]
    df[col] = df[col].dt.strftime('%Y-%m-%d')
    df['Foreign_Buy'] = 1
    path = tmp_path / f'{kind}.parquet'
    df.to_parquet(path, index=False)
    before = path.read_bytes()
    def fetch(day):
        new = fetch_frame(day, col=col)
        new['Foreign_Buy'] = .5 if bad == 'fraction' else 2**64 if bad == 'overflow' else 2
        if bad == 'intraday':
            new[col] += pd.Timedelta(hours=1)
        if bad == 'missing':
            new = new.drop(columns='Foreign_Buy')
        return new
    with caplog.at_level(logging.WARNING):
        assert call(f, monkeypatch, kind, today, fetch) == (0, [])
    assert path.read_bytes() == before
    assert any('schema' in r.message.lower() and r.levelno >= logging.WARNING for r in caplog.records)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('date_type', [pa.large_string(), pa.timestamp('ns')])
def test_invalid_day_does_not_block_next_day(modules, tmp_path, monkeypatch, caplog, kind, date_type):
    f, _ = modules
    col = 'date' if kind == 'foreign_shareholding_raw' else 'Date'
    df, partial_day = history(date_col=col)
    df = df[~((df[col] == pd.Timestamp(partial_day)) & (df.stock_id.astype(int) >= 8))]
    df['Foreign_Buy'] = 1
    if pa.types.is_large_string(date_type):
        df[col] = df[col].dt.strftime('%Y-%m-%d')
    path = tmp_path / f'{kind}.parquet'
    schema = pa.schema([(col, date_type), ('stock_id', pa.large_string()),
                        ('Day_Trade_Volume', pa.float64()), ('Foreign_Buy', pa.int64())])
    pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), path)
    original_schema = pq.read_schema(path)
    before = pq.read_table(path)
    today = (pd.Timestamp(partial_day) + pd.offsets.BDay(1)).strftime('%Y-%m-%d')
    def fetch(day):
        new = fetch_frame(day, col=col)
        # Mixing these before casting could round the good integer to 2**53.
        new['Foreign_Buy'] = .5 if day == partial_day else 2**53 + 1
        return new
    with caplog.at_level(logging.WARNING):
        assert call(f, monkeypatch, kind, today, fetch) == (20, [today])
    after = pq.read_table(path)
    assert after.schema.equals(original_schema, check_metadata=True)
    assert after.slice(0, len(before)).equals(before, check_metadata=True)
    latest = after.to_pandas().iloc[-20:]
    assert set(latest.Foreign_Buy) == {2**53 + 1}
    assert not after.to_pandas().duplicated([col, 'stock_id']).any()
    assert any('schema' in r.message.lower() for r in caplog.records)


def test_float_narrowing_skips_day(modules, tmp_path, monkeypatch, caplog):
    f, _ = modules
    df, today = history()
    df = df[~((df.Date == pd.Timestamp(today)) & (df.stock_id.astype(int) >= 8))]
    schema = pa.schema([('Date', pa.timestamp('ns')), ('stock_id', pa.large_string()),
                        ('Day_Trade_Volume', pa.float32())])
    path = tmp_path / 'per_raw.parquet'
    pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), path)
    before = path.read_bytes()
    with caplog.at_level(logging.WARNING):
        assert call(f, monkeypatch, 'per_raw', today, fetch_frame) == (0, [])
    assert before == path.read_bytes()
    assert any('lossy conversion' in r.message for r in caplog.records)


@pytest.mark.parametrize('kind', KINDS)
def test_absent_nullable_column_is_null_filled(modules, tmp_path, monkeypatch, caplog, kind):
    """2026-12-01 hotfix: a legacy nullable column absent from the source is
    stored as null (historical _append_to_parquet behaviour), never 0, and the
    file schema is unchanged."""
    f, _ = modules
    col = 'date' if kind == 'foreign_shareholding_raw' else 'Date'
    df, today = history(date_col=col)
    df = df[~((df[col] == pd.Timestamp(today)) & (df.stock_id.astype(int) >= 8))]
    df[col] = df[col].dt.strftime('%Y-%m-%d')
    df['Foreign_Buy'] = 1
    path = tmp_path / f'{kind}.parquet'
    df.to_parquet(path, index=False)
    schema_before = pq.read_schema(path)
    def fetch(day):
        return fetch_frame(day, col=col).drop(columns='Foreign_Buy', errors='ignore')
    with caplog.at_level(logging.INFO):
        n, days = call(f, monkeypatch, kind, today, fetch)
    assert days == [today] and n > 0
    out = pd.read_parquet(path)
    assert pq.read_schema(path).equals(schema_before, check_metadata=False)
    day_rows = out[out[col] == today]
    assert day_rows['Foreign_Buy'].isna().all()
    assert (out[out[col] != today]['Foreign_Buy'] == 1).all()
    assert any('stored as null' in r.message for r in caplog.records)
