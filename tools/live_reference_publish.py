"""Build the public-only live-results directory. Git/network publication is explicit and optional."""
from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from tools.live_reference import DEFAULT_ROOT, public_projection, exclusive, read_daily, load_stock_names, clean_stock_name
from tools.live_reference_paper import _write_changed

PUBLISH_ROOT=DEFAULT_ROOT/'publish'
COLUMNS=('stock_id','name','rank','percentile','tradable','data_gaps')
DAILY_LIMIT=150_000
NAV_FIELDS=('date','nav','benchmark_nav','return_since_inception','benchmark_return_since_inception')
HOLDING_FIELDS=('book','stock_id','name','shares')
TRADE_FIELDS=('book','date','stock_id','name','side','shares','price','notional','commission','tax','reason','signal_date')
POLICY_FIELDS=('initial_capital','top_n','rebalance_sessions','fractional_shares','commission','sell_tax','slippage',
               'amount_proxy','missing_price_policy','evidence_class')


def project(value, fields):
    return {key:value[key] for key in fields if key in value}


def named_row(row, names):
    return {**row,'name':clean_stock_name(names.get(row['stock_id'])) or clean_stock_name(row.get('name'))}


def compact_projection(payload, *, latest=False, names=None):
    """V2 public format; private daily/v1 projections remain unchanged."""
    value=public_projection(payload) if payload else {}
    rows=[named_row(row,names or {}) for row in value.get('rows',[])]
    rows=sorted(rows,key=lambda r:(r['rank'],r['stock_id']))
    result=dict(schema_version=2,
                date=payload['date'] if payload else None,
                model_id=payload.get('model_id') if payload else None,
                generated_at=payload.get('generated_at') if payload else None,
                late=payload.get('late') if payload else None,
                amount_proxy='adjusted_close_x_volume',
                calendar_source=value.get('calendar_source'),
                missing_name_count=sum(not r['name'] for r in rows),
                rows={key:[round(r[key],4) if key=='percentile' and r[key] is not None else r[key]
                           for r in rows] for key in COLUMNS})
    if latest:
        result['top30']=[project(r,('stock_id','name','rank')) for r in rows if r['tradable']][:30]
    return result


def public_reasons(payload):
    # Never publish free-form exceptions, paths or source records.
    allowed={'REFERENCE_PIPELINE_FAILED','NO_W60_ROWS','ENGINEERING_ACCEPTANCE_INCOMPLETE'}
    suffixes={'MISSING_SOURCE','SOURCE_COVERAGE_BELOW_80_PERCENT_OR_HISTORY_UNKNOWN'}
    sources={'prices','inst','margin','securities','daytrade','holdings','revenue','financials',
             'macro','futures','options','valuation','index','stock_info'}
    result=[]
    for reason in payload.get('reasons',[]):
        parts=str(reason).split(':')
        safe=reason in allowed or (len(parts)==2 and parts[0] in sources and parts[1] in suffixes)
        code=reason if safe else 'REFERENCE_PIPELINE_FAILED'
        if code not in result:result.append(code)
    return result or ['REFERENCE_PIPELINE_FAILED']


def write_compact(path, value):
    path=Path(path)
    data=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if path.parent.name=='daily' and len(data)>DAILY_LIMIT:
        raise ValueError(f'STOP daily exceeds {DAILY_LIMIT} bytes: {len(data)}')
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_bytes()==data:return
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def build_package(root, out, *, names=None):
    root=Path(root);out=Path(out)
    names=load_stock_names() if names is None else names
    with exclusive(root):
        days=read_daily(root)
        successful=[d for d in days if d['status']=='OK']
        directory=out/'data/reference'
        for payload in days:
            write_compact(directory/'daily'/f"{payload['date']}.json",compact_projection(payload,names=names))
        latest=compact_projection(successful[-1] if successful else None, latest=True,names=names)
        write_compact(directory/'latest.json',latest)
        ledger_path=root/'paper/ledger.json'
        ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
        for name,fields in [('nav',NAV_FIELDS),('holdings',HOLDING_FIELDS),('trades',TRADE_FIELDS)]:
            rows=[project(named_row(r,names) if name!='nav' else r,fields) for r in ledger.get(name,[])]
            if name=='holdings':
                for row,private in zip(rows,ledger.get(name,[])):
                    row['market_value']=private['shares']*private['last_close']
            wrapper={'schema_version':2,'rows':rows}
            if name!='nav':wrapper['missing_name_count']=sum(not r['name'] for r in rows)
            _write_changed(directory/'paper'/f'{name}.json',wrapper)
        status=dict(schema_version=2,reference_status=days[-1]['status'] if days else 'BLOCKED',
                    reasons=public_reasons(days[-1]) if days and days[-1]['status']=='BLOCKED' else ([] if days else ['NO_SIGNALS']),
                    latest_signal_date=successful[-1]['date'] if successful else None,
                    paper_status=ledger.get('status','BLOCKED_NO_LEDGER'),
                    paper_as_of=ledger.get('as_of'),paper_start_date=ledger.get('start_date'),
                    pending_open=ledger.get('pending_open'),signal_count=len(successful),
                    last_rebalance_date=max((r['date'] for r in ledger.get('events',[]) if r.get('reason')=='REBALANCE'),default=None),
                    late_signal_count=sum(bool(s.get('late')) for s in successful),
                    evidence_class='REFERENCE_ONLY_CURRENT_VINTAGE_NOT_PIT_CERTIFIED',
                    amount_proxy='adjusted_close_x_volume',
                    policy=project(ledger.get('policy',{}),POLICY_FIELDS),
                    disclaimer='僅供研究與模擬參考，非投資建議。')
        _write_changed(directory/'status.json',status)
        readme=out/'README.md';readme.parent.mkdir(parents=True,exist_ok=True)
        text='''# 每日參考線公開資料包

僅供研究與模擬參考，非投資建議。不代表可成交、PIT 認證或經驗證交易績效。

- `data/reference/latest.json`：最新成功訊號；`daily/<date>.json`：不可變每日結果。
- schema_version 2：共用欄位在檔頭，rows 為等長欄式陣列 stock_id、name、rank、percentile（四位小數精度）、tradable、data_gaps。與 v1 逐列格式不相容。latest 另含可交易前30名 top30。
- `calendar_source` 只有政策與日曆檔名／SHA、適用年度，沒有本機路徑。
- `paper/nav.json`：日期、收盤 NAV、同可交易宇宙等權基準 NAV 及各自起始報酬。
- `paper/holdings.json`：策略／基準、代號、零股股數、最後收盤估值；`paper/trades.json`：模擬買賣、價、金額、費、稅及理由。
- `status.json`：訊號與模擬狀態、開始日、待成交日、遲到數、成本政策。沒有訊號時不推定建倉。

以還原收盤×股數代理成交金額，除息股可能低估。個股缺列沿用原訓練 helper；data_gaps 不是補值品質保證。
補跑訊號全部標遲到，只能在實際產生後第一個尚未開盤交易日成交，禁止歷史回填。
初始本金 100 萬，前 30 檔等權，允許零股，每 20 實際交易日換股；基準為同可交易宇宙等權，同成本。
手續費雙邊 0.1425%、賣方證交稅 0.3%、滑價每邊 0.1%。缺開盤價不買／不賣；全市場缺日順延。
T6 last_close 在第一個缺收盤價時按最後觀測收盤模擬永久退出並計成本；不宣稱真實可成交。
現行資料含還原價、來源修訂與存續偏差，沒有正式 lifecycle／execution 證據，不得用來調整前瞻家族。
不含特徵值、營收數值、TEJ 欄位或私有路徑；本工具不推送 Git。
'''
        if not readme.exists() or readme.read_text()!=text:
            readme.write_text(text)
        return status


def validate_package(package):
    """Require a complete allowlisted package before any branch mutation."""
    import jsonschema
    package=Path(package)
    contract=Path(__file__).resolve().parents[1]/'docs/operations/live-reference-data-contract.md'
    schema=json.loads(contract.read_text().split('```json\n')[1].split('```')[0])
    required={'README.md','data/reference/latest.json','data/reference/status.json',
              *('data/reference/paper/'+n+'.json' for n in ('nav','holdings','trades'))}
    files={p.relative_to(package).as_posix() for p in package.rglob('*') if p.is_file()}
    if not required<=files:raise ValueError('STOP incomplete public package')
    for p in package.rglob('*'):
        if p.is_symlink():raise ValueError('STOP public symlink')
        if not p.is_file():continue
        relative=p.relative_to(package).as_posix()
        if relative=='README.md':continue
        daily=bool(re.fullmatch(r'data/reference/daily/\d{4}-\d{2}-\d{2}\.json',relative))
        if relative not in required and not daily:raise ValueError('STOP non-public file')
        kind='daily' if daily else p.stem
        value=json.loads(p.read_text())
        jsonschema.Draft202012Validator({**schema,'$ref':'#/$defs/'+kind},
                                       format_checker=jsonschema.FormatChecker()).validate(value)
        if 'missing_name_count' in value:
            names=value['rows']['name'] if daily or kind=='latest' else [r.get('name','') for r in value['rows']]
            if value['missing_name_count']!=sum(not clean_stock_name(n) for n in names):
                raise ValueError('STOP missing name count mismatch')
        if daily or kind=='latest':
            if len({len(a) for a in value['rows'].values()})!=1:raise ValueError('STOP column lengths')
            if daily and p.stat().st_size>DAILY_LIMIT:raise ValueError('STOP daily size')
            rows=[dict(zip(COLUMNS,r)) for r in zip(*(value['rows'][k] for k in COLUMNS))]
            if kind=='latest' and value['top30']!=[project(r,('stock_id','name','rank')) for r in rows if r['tradable']][:30]:
                raise ValueError('STOP top30 mismatch')
    return json.loads((package/'data/reference/status.json').read_text())


def release_package(package, repository, worktree, *, dry_run=False, no_push=False):
    package=Path(package).resolve();repository=Path(repository).resolve();worktree=Path(worktree).resolve()
    status=validate_package(package)
    def git(*args, cwd=repository):
        return subprocess.run(['git','-C',str(cwd),*args],check=True,text=True,stdout=subprocess.PIPE).stdout.strip()
    if worktree==repository or package==worktree or repository in worktree.parents and '.worktrees' not in worktree.parts:
        raise ValueError('STOP unsafe worktree')
    if git('rev-parse','--show-toplevel')!=str(repository):raise ValueError('STOP repository root')
    if dry_run:
        if worktree.exists():
            if git('symbolic-ref','--short','HEAD',cwd=worktree)!='live-results' or git('status','--porcelain',cwd=worktree):
                raise ValueError('STOP dry-run publication worktree branch/dirty')
        return dict(dry_run=True,committed=False,pushed=False,latest_signal_date=status['latest_signal_date'],
                    worktree_exists=worktree.exists())
    if not worktree.exists():
        branch=git('branch','--list','live-results')
        if branch:git('worktree','add',str(worktree),'live-results')
        else:
            git('worktree','add','--detach',str(worktree),'HEAD')
            git('switch','--orphan','live-results',cwd=worktree)
    if git('rev-parse','--show-toplevel',cwd=worktree)!=str(worktree) or git('symbolic-ref','--short','HEAD',cwd=worktree)!='live-results':
        raise ValueError('STOP wrong publication worktree/branch')
    if git('rev-parse','--path-format=absolute','--git-common-dir',cwd=worktree)!=git('rev-parse','--path-format=absolute','--git-common-dir'):
        raise ValueError('STOP unrelated publication repository')
    head=subprocess.run(['git','-C',str(worktree),'rev-parse','--verify','HEAD'],
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
    if head:
        tracked=set(git('log','--format=','--name-only','HEAD',cwd=worktree).splitlines())
        if any(p and p!='README.md' and not p.startswith('data/reference/') for p in tracked):
            raise ValueError('STOP non-public publication history')
    if git('status','--porcelain',cwd=worktree):raise ValueError('STOP dirty publication worktree; inspect before retry')
    subprocess.run(['rsync','-a','--delete','--exclude=.git',str(package)+'/',str(worktree)+'/'],check=True)
    git('add','--','README.md','data/reference',cwd=worktree)
    changed=bool(git('diff','--cached','--name-only',cwd=worktree))
    if changed:
        latest_attempt=max((p.stem for p in (package/'data/reference/daily').glob('*.json')),default='no-signal')
        git('commit','-m',f"reference {latest_attempt} {status['reference_status']}",cwd=worktree)
    # Retry an unpushed commit even when the public files did not change.
    if not no_push:git('push','origin','live-results',cwd=worktree)
    return dict(committed=changed,pushed=not no_push,latest_signal_date=status['latest_signal_date'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--out',type=Path,default=PUBLISH_ROOT)
    p.add_argument('--release-package',type=Path)
    p.add_argument('--repository',type=Path,default=Path('/home/frank/projects/MarketMamba'))
    p.add_argument('--worktree',type=Path,default=Path('/home/frank/projects/MarketMamba/.worktrees/live-results'))
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--no-push',action='store_true')
    a=p.parse_args()
    if a.release_package:
        result=release_package(a.release_package,a.repository,a.worktree,dry_run=a.dry_run,no_push=a.no_push)
    else:
        result=build_package(a.root,a.out)
        validate_package(a.out)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
