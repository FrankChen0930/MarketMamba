"""F3b calendar policy; no exchange/PIT certification is implied."""
import numpy as np
import pandas as pd
import pytest

from tools.live_reference_calendar import classify_prices, frozen_comparison


def prices(counts):
    return pd.DataFrame([(d, str(i), 10.) for d, n in counts for i in range(n)],
                        columns=['Date', 'stock_id', 'Close'])


def test_sparse_sunday_quarantined_without_mutating_input():
    frame = prices([('2026-09-18', 100), ('2026-09-20', 2), ('2026-09-21', 50)])
    original = frame.copy(deep=True)
    accepted, quarantine, lineage = classify_prices(frame)
    assert accepted.Date.nunique() == 2
    assert len(quarantine) == 2
    assert quarantine.reason.unique().tolist() == ['BELOW_HALF_PREVIOUS_20_ACCEPTED_MEDIAN']
    assert lineage.price_stocks.tolist() == [100, 2, 50]
    assert lineage.accepted.tolist() == [True, False, True]
    pd.testing.assert_frame_equal(frame, original)


def test_previous_twenty_accepted_only_and_weekend_not_vetoed():
    dates = pd.date_range('2026-01-01', periods=24)
    frame = prices([(d, 100 if j < 21 else (2 if j < 23 else 50)) for j, d in enumerate(dates)])
    macro = pd.DataFrame({'Date': dates, 'TWII_Close': np.nan})
    macro.loc[21, 'TWII_Close'] = 10000.
    accepted, _, lineage = classify_prices(frame, macro)
    assert len(lineage) == 24
    assert lineage.accepted.tolist() == [True] * 21 + [False, False, True]
    assert lineage.iloc[-1].previous_accepted_count == 20
    assert not lineage.iloc[21].accepted and lineage.iloc[21].twii_present
    assert pd.Timestamp('2026-01-03') in set(accepted.Date)


def test_frozen_comparison_checks_missing_and_extra_dates():
    result = frozen_comparison(pd.to_datetime(['2024-01-01', '2024-01-03', '2024-01-05']),
                               pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-04']))
    assert result['status'] == 'STOP'
    assert result['extra'] == ['2024-01-03']
    assert result['missing'] == ['2024-01-02', '2024-01-04']
    assert result['difference_days'] == 3
    assert frozen_comparison(pd.date_range('2024-01-01', periods=5),
                             pd.date_range('2024-01-01', periods=4))['status'] == 'PASS'


def test_duplicate_keys_fail_closed():
    frame = prices([('2024-01-01', 2)])
    with pytest.raises(ValueError, match='duplicate'):
        classify_prices(pd.concat([frame, frame]))


def test_old_counts_leave_twenty_session_window():
    dates = pd.date_range('2026-01-01', periods=41)
    frame = prices([(d, 100 if j < 20 else 200 if j < 40 else 90) for j, d in enumerate(dates)])
    _, _, lineage = classify_prices(frame)
    assert lineage.iloc[-1].previous_median == 200
    assert lineage.iloc[-1].threshold == 100
    assert not lineage.iloc[-1].accepted


def test_replay_sources_cannot_reintroduce_quarantined_rows(tmp_path, monkeypatch):
    from tools import live_reference_train as train
    frame = prices([('2026-09-18', 100), ('2026-09-20', 2), ('2026-09-21', 100)])
    accepted, _, _ = classify_prices(frame)
    np.save(tmp_path / 'raw_calendar.npy', accepted.Date.unique())
    monkeypatch.setattr(train.live, 'load_sources', lambda *args: {'prices': frame})
    result = train.replay_sources(tmp_path, ['0', '1'])
    assert len(result['prices']) == 200
    assert pd.Timestamp('2026-09-20') not in set(result['prices'].Date)
    assert len(frame) == 202


def test_prepare_axes_stops_before_matrix_on_frozen_disagreement(tmp_path, monkeypatch):
    import json
    from tools import live_reference_train as train
    raw = tmp_path / 'source-snapshot'
    raw.mkdir()
    prices([('2024-01-01', 100), ('2024-01-02', 2)]).to_parquet(raw / 'prices_raw.parquet')
    pd.DataFrame({'Date': ['2024-01-01'], 'TWII_Close': [100.]}).to_parquet(raw / 'macro_raw.parquet')
    frozen = tmp_path / 'frozen.npy'
    np.save(frozen, pd.to_datetime(['2024-01-01', '2024-01-02']).to_numpy())
    (tmp_path / 'sources.json').write_text(json.dumps({'frozen': {'matrix_dates': train.identity(frozen)}}))
    with pytest.raises(ValueError, match='STOP calendar differs'):
        train.prepare_axes(tmp_path)
    audit = json.loads((tmp_path / 'calendar_validation.json').read_text())
    assert audit['difference_days'] == 1
    assert audit['missing'] == ['2024-01-02']
    assert not (tmp_path / 'axes.json').exists()


def test_cli_auto_noop_ignores_sparse_non_session(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from tools import live_reference as live, live_reference_train as train
    root = tmp_path / 'run'
    live.run_days(root, ['2026-11-23'], lambda _: {'status': 'OK', 'rows': []})
    raw = tmp_path / 'Data/processed_v6'
    raw.mkdir(parents=True)
    prices([('2026-11-23', 100), ('2026-11-24', 2)]).to_parquet(raw / 'prices_raw.parquet')
    monkeypatch.setattr(train, 'SOURCE', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['live_reference', 'run', '--root', str(root)])
    live.main()
    assert json.loads(capsys.readouterr().out)['count'] == 0


def test_f3_prefix_never_reuses_contaminated_tail_and_rejects_corruption(tmp_path):
    import json
    from tools import live_reference_train as train
    previous = tmp_path / 'previous'
    previous.mkdir()
    frame = prices([('2026-09-11', 2), ('2026-09-20', 2), ('2026-09-21', 2)])
    frame['Date'] = pd.to_datetime(frame.Date).astype('datetime64[ms]')
    payload = previous / '0000.parquet'
    frame.to_parquet(payload, index=False)
    source = previous / 'sources.json'
    source.write_text('{}')
    marker = previous / '0000.json'
    marker.write_text(json.dumps({'source_identity': train.identity(source)['sha256'], 'file': train.identity(payload)}))
    replay = previous / 'replay_complete.json'
    replay.write_text(json.dumps({'batches': [train.identity(marker)]}))
    proof = dict(replay=train.identity(replay), sources=train.identity(source), cutoff='2026-09-11')
    (tmp_path / 'f3_prefix_reuse.json').write_text(json.dumps(proof))
    member = frame[['Date', 'stock_id']].copy()
    member['Date'] = member.Date.astype('datetime64[ns]')
    member.to_parquet(tmp_path / 'membership.parquet', index=False)
    result, record = train.f3_prefix(tmp_path, 0, np.array(['0', '1']))
    assert len(result) == 2 and result.Date.max() == pd.Timestamp('2026-09-11')
    assert record['cutoff'] == '2026-09-11'
    payload.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='payload identity'):
        train.f3_prefix(tmp_path, 0, np.array(['0', '1']))


def test_f3_prefix_source_vintage_change_cannot_reuse_existing_proof(tmp_path, monkeypatch):
    import json
    from tools import live_reference_train as train
    previous = tmp_path / 'previous'
    previous.mkdir()
    (previous / 'matrix_complete.json').write_text('{}')
    (previous / 'sources.json').write_text(json.dumps({'files': []}))
    (tmp_path / 'sources.json').write_text(json.dumps({'files': [{'name': 'prices', 'snapshot': {'sha256': 'changed'}}]}))
    monkeypatch.setattr(train, 'PREVIOUS_F3', previous)
    assert train.verify_f3_prefix(tmp_path) is False
    (tmp_path / 'f3_prefix_reuse.json').write_text('{}')
    with pytest.raises(ValueError, match='vintage changed after reuse'):
        train.verify_f3_prefix(tmp_path)


def test_acceptance_key_comparison_normalizes_precision_without_relaxing_order():
    from tools import live_reference_train as train
    left = prices([('2026-11-02', 2), ('2026-11-03', 2)])[['Date', 'stock_id']]
    left['Date'] = pd.to_datetime(left.Date).astype('datetime64[ns]')
    right = left.copy()
    right['Date'] = right.Date.astype('datetime64[ms]')
    assert train.session_keys_equal(left, right)
    assert not train.session_keys_equal(left, right.iloc[::-1])
    changed = right.copy()
    changed.loc[0, 'stock_id'] = 'changed'
    assert not train.session_keys_equal(left, changed)
    assert not train.session_keys_equal(left, right.iloc[:-1])
