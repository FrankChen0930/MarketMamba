"""Public v2 and offline nightly release safety tests."""
import json
import os
from pathlib import Path
import subprocess

import pytest
from tools import live_reference_publish as pub


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def source(root, *, blocked=False, count=2000):
    directory = root / 'daily/2026-11-27'
    directory.mkdir(parents=True)
    payload = dict(date='2026-11-27', status='BLOCKED' if blocked else 'OK',
                   model_id='fixture', generated_at='2026-11-29T08:00:00+08:00', late=True,
                   reasons=['prices:MISSING_SOURCE', '/private/TEJ/file'],
                   rows=[] if blocked else [dict(stock_id=f'{i:04}', name='台灣測試',
                        rank=i+1, percentile=1-i/count, tradable=i%2==0, data_gaps=1,
                        secret='TEJ') for i in range(count)])
    (directory/'result.json').write_text(json.dumps(payload))
    return payload


def test_columns_size_roundtrip_and_top30(tmp_path):
    root=tmp_path/'private'; original=source(root)
    out=tmp_path/'out'; pub.build_package(root,out,names={})
    daily=out/'data/reference/daily/2026-11-27.json'
    value=json.loads(daily.read_text())
    assert daily.stat().st_size <= 150_000
    assert value['schema_version']==2
    assert set(value['rows'])=={'stock_id','name','rank','percentile','tradable','data_gaps','close'}
    recovered=[dict(zip(value['rows'], row)) for row in zip(*value['rows'].values())]
    assert len(recovered)==2000
    for row, old in zip(recovered,original['rows']):
        assert row=={k: round(old[k],4) if k=='percentile' else old.get(k) for k in value['rows']}
    latest=json.loads((out/'data/reference/latest.json').read_text())
    assert latest['top30']==[dict(stock_id=f'{i:04}',name='台灣測試',rank=i+1) for i in range(0,60,2)]
    assert 'secret' not in daily.read_text()


def test_blocked_public_reasons_are_sanitized(tmp_path):
    root=tmp_path/'private'; source(root,blocked=True)
    out=tmp_path/'out'; status=pub.build_package(root,out)
    assert status['reference_status']=='BLOCKED'
    assert status['reasons']==['prices:MISSING_SOURCE','REFERENCE_PIPELINE_FAILED']
    assert '/private' not in (out/'data/reference/status.json').read_text()


def test_release_orphan_change_only_commit_and_failed_push_retry(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();git(repo,'init','-q')
    git(repo,'config','user.email','test@example.invalid');git(repo,'config','user.name','test')
    (repo/'private.txt').write_text('must not leak');git(repo,'add','private.txt');git(repo,'commit','-qm','initial')
    root=tmp_path/'private';source(root,blocked=True)
    package=tmp_path/'package';pub.build_package(root,package)
    wt=tmp_path/'results'
    result=pub.release_package(package,repo,wt,no_push=True)
    assert result['committed']
    head=git(wt,'rev-parse','HEAD')
    assert not (wt/'private.txt').exists()
    assert '2026-11-27' in git(wt,'log','-1','--format=%s')
    assert not pub.release_package(package,repo,wt,no_push=True)['committed']
    assert git(wt,'rev-parse','HEAD')==head
    with pytest.raises(subprocess.CalledProcessError):
        pub.release_package(package,repo,wt)
    assert git(wt,'rev-parse','HEAD')==head
    calls=[];real=pub.subprocess.run
    def capture(args,**kwargs):
        if args[-3:]==['push','origin','live-results']:
            calls.append(args);return subprocess.CompletedProcess(args,0,stdout='')
        return real(args,**kwargs)
    monkeypatch.setattr(pub.subprocess,'run',capture)
    pub.release_package(package,repo,wt)
    assert len(calls)==1
    # dry-run does not even initialize the missing target worktree.
    other=tmp_path/'absent'
    pub.release_package(package,repo,other,dry_run=True)
    assert not other.exists()


def nightly_env(tmp_path):
    env=os.environ.copy()
    env.update(LIVE_REFERENCE_NOTIFY='0', LIVE_REFERENCE_CHECKOUT=str(Path.cwd()), LIVE_REFERENCE_PYTHON='/bin/false',
               LIVE_REFERENCE_LOG=str(tmp_path/'nightly.log'), LIVE_REFERENCE_ROOT=str(tmp_path/'root'),
               LIVE_REFERENCE_LOCK=str(tmp_path/'nightly.lock'))
    return env


def test_nightly_flock_and_failure_prevents_release(tmp_path):
    import fcntl
    env=nightly_env(tmp_path)
    with open(env['LIVE_REFERENCE_LOCK'],'w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=subprocess.run(['bash','tools/live_reference_nightly.sh','--dry-run'],env=env,capture_output=True)
        assert result.returncode==75
    result=subprocess.run(['bash','tools/live_reference_nightly.sh','--dry-run'],env=env,capture_output=True)
    assert result.returncode!=0
    log=Path(env['LIVE_REFERENCE_LOG']).read_text()
    assert 'step=run' in log and 'step=release' not in log


@pytest.mark.parametrize('failure', ['blocked', 'paper', 'unverified'])
def test_nightly_verified_blocked_release_and_step_failures(tmp_path, failure):
    env=nightly_env(tmp_path)
    source(Path(env['LIVE_REFERENCE_ROOT']),blocked=True)
    repo=tmp_path/'repo';repo.mkdir();git(repo,'init','-q')
    git(repo,'config','user.email','test@example.invalid');git(repo,'config','user.name','test')
    (repo/'private').write_text('private');git(repo,'add','private');git(repo,'commit','-qm','initial')
    env.update(LIVE_REFERENCE_REPOSITORY=str(repo), LIVE_REFERENCE_WORKTREE=str(tmp_path/'results'),
               LIVE_REFERENCE_PUBLISH=str(tmp_path/'public'))
    runner=tmp_path/'python'
    real_python=__import__('sys').executable
    runner.write_text('#!/usr/bin/env python3\n'+f"REAL={real_python!r}\nFAILURE={failure!r}\n"+"""
import os,sys
args=sys.argv[1:]
if args[:2]==['-m','tools.live_reference']:
    if FAILURE!='unverified':print('{"status":"BLOCKED","as_of":"2026-11-27"}')
    sys.exit(2)
if args[:2]==['-m','tools.live_reference_paper']:
    sys.exit(1 if FAILURE=='paper' else 0)
os.execv(REAL,[REAL,*args])
""")
    runner.chmod(0o755);env['LIVE_REFERENCE_PYTHON']=str(runner)
    result=subprocess.run(['bash','tools/live_reference_nightly.sh','--no-push'],env=env,capture_output=True)
    wt=Path(env['LIVE_REFERENCE_WORKTREE'])
    if failure=='blocked':
        assert result.returncode==2
        status=json.loads((wt/'data/reference/status.json').read_text())
        assert status['reference_status']=='BLOCKED' and status['reasons']
        assert '2026-11-27' in git(wt,'log','-1','--format=%s')
    else:
        assert result.returncode!=0
        assert not wt.exists()


def test_bad_package_and_dirty_worktree_fail_closed(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();git(repo,'init','-q')
    git(repo,'config','user.email','test@example.invalid');git(repo,'config','user.name','test')
    (repo/'private').write_text('x');git(repo,'add','private');git(repo,'commit','-qm','init')
    root=tmp_path/'root';source(root,count=1)
    out=tmp_path/'public';pub.build_package(root,out);wt=tmp_path/'results'
    pub.release_package(out,repo,wt,no_push=True)
    head=git(wt,'rev-parse','HEAD')
    (wt/'unexpected').write_text('do not erase')
    with pytest.raises(ValueError,match='dirty'):
        pub.release_package(out,repo,wt,no_push=True)
    assert git(wt,'rev-parse','HEAD')==head
    (out/'secret.env').write_text('PRIVATE')
    with pytest.raises(ValueError,match='non-public'):
        pub.release_package(out,repo,wt,no_push=True)
    assert git(wt,'rev-parse','HEAD')==head


def test_oversized_day_stops_without_truncating(tmp_path):
    source(tmp_path/'private',count=10_000)
    with pytest.raises(ValueError,match='exceeds'):
        pub.build_package(tmp_path/'private',tmp_path/'package')


def test_release_rejects_source_branch_history(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();git(repo,'init','-q')
    git(repo,'config','user.email','test@example.invalid');git(repo,'config','user.name','test')
    (repo/'private').write_text('secret');git(repo,'add','private');git(repo,'commit','-qm','initial')
    git(repo,'branch','live-results')
    source(tmp_path/'root',count=1);pub.build_package(tmp_path/'root',tmp_path/'package')
    with pytest.raises(ValueError,match='non-public publication history'):
        pub.release_package(tmp_path/'package',repo,tmp_path/'worktree',no_push=True)
