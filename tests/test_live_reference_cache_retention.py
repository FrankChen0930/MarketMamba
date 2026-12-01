"""Synthetic caches only: retention never touches the operational cache tree."""
import fcntl
import json
import os
import time
from unittest.mock import patch

import pytest
from tools import live_reference as live


def cache(root, name, complete=True, age=30000):
    path = root / ('inference-data-' + name)
    path.mkdir()
    (path / 'payload').write_bytes(b'12345')
    if complete:
        marker = path / 'matrix_complete.json'
        marker.write_text('{"status":"COMPLETE"}')
        os.utime(marker, (time.time()-age,)*2)
    os.utime(path, (time.time()-age,)*2)
    return path


def test_retention_protects_baseline_training_partial_locks_and_outside(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    current = cache(root, 'current', age=0)
    previous = cache(root, 'previous', age=100)
    old = cache(root, 'old')
    stale = cache(root, 'stale', complete=False)
    recent = cache(root, 'recent', complete=False, age=1)
    training = cache(root, 'training')
    rebuild = root / 'rebuild'
    rebuild.mkdir()
    (root / 'reference_model.json').write_text(json.dumps({'matrix_dir': str(training)}))
    outside = cache(tmp_path, 'outside')
    (root / 'inference-data-link').symlink_to(outside, target_is_directory=True)
    locked = cache(root, 'locked', complete=False)
    with (locked / '.run.lock').open('a') as lock:
        os.utime(locked, (time.time()-30000,)*2)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        live.retain_inference_caches(root, current, {'matrix_dir': str(rebuild)})
    assert not old.exists() and not stale.exists()
    assert all(p.exists() for p in (current, previous, recent, training, rebuild, locked, outside))
    events = [json.loads(line) for line in (root / 'cache_retention.jsonl').read_text().splitlines()]
    assert {e['directory'] for e in events if e['action'] == 'deleted'} == {old.name, stale.name}
    assert all('bytes' in e and 'reason' in e for e in events)


@pytest.mark.parametrize('setting,expected', [('3', 3), ('1', 2), ('broken', 4)])
def test_keep_setting(tmp_path, monkeypatch, setting, expected):
    caches = [cache(tmp_path, str(i), age=i*100) for i in range(4)]
    monkeypatch.setenv('LIVE_REFERENCE_KEEP_CACHES', setting)
    live.retain_inference_caches(tmp_path, caches[0], {'matrix_dir': str(tmp_path/'rebuild')})
    assert sum(p.exists() for p in caches) == expected


def test_delete_failure_only_warns(tmp_path, capsys):
    caches = [cache(tmp_path, str(i), age=i*100) for i in range(3)]
    with patch.object(live.shutil, 'rmtree', side_effect=OSError('denied')):
        assert live.retain_inference_caches(tmp_path, caches[0], {'matrix_dir': str(tmp_path/'rebuild')}) is None
    assert all(p.exists() for p in caches)
    assert 'WARNING' in capsys.readouterr().out
    assert 'delete_failed' in (tmp_path/'cache_retention.jsonl').read_text()


def test_no_cleanup_before_seal(tmp_path):
    current = cache(tmp_path, 'current', complete=False)
    old = cache(tmp_path, 'old')
    live.retain_inference_caches(tmp_path, current, {'matrix_dir': str(tmp_path/'rebuild')})
    assert old.exists()


@pytest.mark.parametrize('fail_verify,fail_cleanup', [(False, False), (True, False), (False, True)])
def test_current_matrix_verifies_before_retention(tmp_path, monkeypatch, fail_verify, fail_cleanup):
    from tools import live_reference_train as train
    from tools.step3 import sha256
    source = tmp_path/'source'
    source.write_text('changed')
    training = tmp_path/'rebuild'
    training.mkdir()
    (training/'sources.json').write_text(json.dumps({'files': [
        {'name': 'prices', 'source': {'path': str(source), 'sha256': 'old'}}]}))
    monkeypatch.setattr(train, 'NUMERIC_IMPLEMENTATION', ())
    monkeypatch.setattr(train, 'snapshot', lambda out: (out/'sources.json').write_text(
        json.dumps({'files': [{'name': 'prices', 'snapshot': {'sha256': sha256(source)}}]})))
    monkeypatch.setattr(train, 'prepare_axes', lambda out: None)
    monkeypatch.setattr(train, 'replay', lambda *a, **kw: None)
    calls = []

    def matrix(out):
        calls.append('verify' if (out/'matrix_complete.json').exists() else 'seal')
        if fail_verify and calls[-1] == 'verify':
            raise ValueError('bad payload')
        (out/'matrix_complete.json').write_text('{"status":"COMPLETE"}')

    real_retention = live.retain_inference_caches

    def retention(*args):
        assert calls == ['seal', 'verify']
        calls.append('retention')
        if fail_cleanup:
            real_retention(*args)

    monkeypatch.setattr(train, 'matrix', matrix)
    monkeypatch.setattr(live, 'retain_inference_caches', retention)
    if fail_cleanup:
        cache(tmp_path, 'previous')
        old = cache(tmp_path, 'old', age=40000)
        def fail_delete(path):
            raise OSError('simulated cleanup failure')
        monkeypatch.setattr(live.shutil, 'rmtree', fail_delete)
    if fail_verify:
        with pytest.raises(ValueError, match='bad payload'):
            live.current_matrix(tmp_path, {'matrix_dir': str(training)})
        assert calls == ['seal', 'verify']
    else:
        result = live.current_matrix(tmp_path, {'matrix_dir': str(training)})
        assert result.name.startswith('inference-data-')
        assert calls == ['seal', 'verify', 'retention']
        if fail_cleanup:
            assert old.exists()
            assert 'delete_failed' in (tmp_path/'cache_retention.jsonl').read_text()


def test_complete_active_lock_and_audit_failure(tmp_path, monkeypatch, capsys):
    current = cache(tmp_path, 'current', age=0)
    cache(tmp_path, 'previous', age=10)
    locked = cache(tmp_path, 'old')
    # A directory at the audit filename simulates an unwritable log.
    (tmp_path/'cache_retention.jsonl').mkdir()
    with (locked/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        live.retain_inference_caches(tmp_path, current, {'matrix_dir': str(tmp_path/'rebuild')})
    assert locked.exists()
    assert 'WARNING' in capsys.readouterr().out


def test_current_is_kept_even_if_older_than_previous(tmp_path):
    current = cache(tmp_path, 'current', age=40000)
    newest = cache(tmp_path, 'newest', age=10)
    obsolete = cache(tmp_path, 'obsolete', age=20000)
    live.retain_inference_caches(tmp_path, current, {'matrix_dir': str(tmp_path/'rebuild')})
    assert current.exists() and newest.exists() and not obsolete.exists()


def test_invalid_reference_metadata_fails_closed(tmp_path, capsys):
    current = cache(tmp_path, 'current', age=0)
    caches = [cache(tmp_path, str(i)) for i in range(3)]
    (tmp_path/'reference_model.json').write_text('invalid')
    live.retain_inference_caches(tmp_path, current, {'matrix_dir': str(tmp_path/'rebuild')})
    assert all(p.exists() for p in caches)
    assert 'WARNING' in capsys.readouterr().out


def test_partial_completed_between_scan_and_lock_is_preserved(tmp_path, monkeypatch):
    current = cache(tmp_path, 'current', age=0)
    cache(tmp_path, 'previous', age=10)
    partial = cache(tmp_path, 'partial', complete=False)
    real_flock = live.fcntl.flock

    def complete_before_lock(fd, operation):
        if os.readlink('/proc/self/fd/'+str(fd.fileno())).endswith('inference-data-partial/.run.lock'):
            (partial/'matrix_complete.json').write_text('{"status":"COMPLETE"}')
        return real_flock(fd, operation)

    monkeypatch.setattr(live.fcntl, 'flock', complete_before_lock)
    live.retain_inference_caches(tmp_path, current, {'matrix_dir': str(tmp_path/'rebuild')})
    assert partial.exists()
    assert 'changed_during_scan' in (tmp_path/'cache_retention.jsonl').read_text()
