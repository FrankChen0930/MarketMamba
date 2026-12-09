"""Offline shadow date/baseline contract; no operational imports or fetching."""
from pathlib import Path
import ast
import logging
import sys
import types

import pandas as pd
import pytest

from tools import datafetch_shadow_runner as runner


@pytest.mark.parametrize('column', ['Date', 'date', 'Week'])
def test_baseline_recopied_and_trimmed(tmp_path, column):
    source, dest = tmp_path / 'formal.parquet', tmp_path / 'shadow.parquet'
    pd.DataFrame({column: ['2026-12-03', '2026-12-04', '2026-12-05'],
                  'x': [1., 2., 3.]}).to_parquet(source, index=False)
    before = runner.digest(source)
    for _ in range(2):
        dest.write_text('stale shadow')
        evidence = runner.copy_baseline(source, dest, '2026-12-04', trim=True)
        assert pd.read_parquet(dest)[column].tolist() == ['2026-12-03']
        assert evidence['baseline_rows'] == 1
        assert evidence['removed_rows'] == 2
        assert evidence['baseline_sha256'] == runner.digest(dest)
        assert evidence['sha256'] == before == runner.digest(source)


def test_invalid_date_fails_closed(tmp_path):
    src = tmp_path / 'bad.parquet'
    pd.DataFrame({'Date': ['None']}).to_parquet(src)
    with pytest.raises(ValueError):
        runner.copy_baseline(src, tmp_path / 'dest', '2026-12-04', trim=True)


def test_date_injection_fetch_and_freshness():
    calls = []
    fetcher = types.SimpleNamespace(run_daily_update=lambda target_date=None: calls.append(target_date))
    ns = {}
    exec('def check_freshness():\n    ref = _max_date(Path(PROCESSED_DIR) / "prices_raw.parquet")\n    return ref\n', ns)
    source = 'def check_freshness():\n    ref = _max_date(Path(PROCESSED_DIR) / "prices_raw.parquet")\n    return ref\n'
    runner.inject_target_date(ns, fetcher, source, '2026-12-04')
    fetcher.run_daily_update()
    assert calls == ['2026-12-04']
    assert ns['check_freshness']() == pd.Timestamp('2026-12-04')


def test_freshness_contract_drift_stops():
    with pytest.raises(RuntimeError, match='freshness'):
        runner.inject_target_date({}, types.SimpleNamespace(), 'def check_freshness():\n    return None\n', '2026-12-04')


def test_real_freshness_rejects_yesterday(monkeypatch, tmp_path):
    source = (Path(__file__).resolve().parents[1] / 'V6/run_v62_daily.py').read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'check_freshness')
    isolated = ast.unparse(fn)
    (tmp_path / 'prices_raw.parquet').touch()
    config = types.ModuleType('marketmamba.config')
    config.PROCESSED_DIR = tmp_path
    hygiene = types.ModuleType('marketmamba.data.hygiene')
    hygiene._max_date = lambda _: pd.Timestamp('2026-12-03')
    monkeypatch.setitem(sys.modules, config.__name__, config)
    monkeypatch.setitem(sys.modules, hygiene.__name__, hygiene)
    ns = dict(Path=Path, logger=logging.getLogger('offline-shadow'), DAILY_SOURCES=['prices_raw'])
    exec(isolated, ns)
    assert ns['check_freshness']()[0]['prices_raw']  # old max-prices reference accepted yesterday
    runner.inject_target_date(ns, types.SimpleNamespace(run_daily_update=lambda **kw: None), isolated, '2026-12-04')
    complete, missing = ns['check_freshness']()
    assert complete == {'prices_raw': False}
    assert len(missing) == 1
