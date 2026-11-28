"""Build the public-only live-results directory. Never invokes git or network."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from tools.live_reference import DEFAULT_ROOT, public_projection, exclusive, read_daily
from tools.live_reference_paper import _write_changed

PUBLISH_ROOT=DEFAULT_ROOT/'publish'
NAV_FIELDS=('date','nav','benchmark_nav','return_since_inception','benchmark_return_since_inception')
HOLDING_FIELDS=('book','stock_id','shares')
TRADE_FIELDS=('book','date','stock_id','side','shares','price','notional','commission','tax','reason','signal_date')
POLICY_FIELDS=('initial_capital','top_n','rebalance_sessions','fractional_shares','commission','sell_tax','slippage',
               'amount_proxy','missing_price_policy','evidence_class')


def project(value, fields):
    return {key:value[key] for key in fields if key in value}


def build_package(root, out):
    root=Path(root);out=Path(out)
    with exclusive(root):
        days=read_daily(root)
        successful=[d for d in days if d['status']=='OK']
        directory=out/'data/reference'
        for payload in days:
            _write_changed(directory/'daily'/f"{payload['date']}.json",public_projection(payload))
        latest=public_projection(successful[-1]) if successful else {'date':None,'rows':[]}
        _write_changed(directory/'latest.json',latest)
        ledger_path=root/'paper/ledger.json'
        ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
        for name,fields in [('nav',NAV_FIELDS),('holdings',HOLDING_FIELDS),('trades',TRADE_FIELDS)]:
            rows=[project(r,fields) for r in ledger.get(name,[])]
            if name=='holdings':
                for row,private in zip(rows,ledger.get(name,[])):
                    row['market_value']=private['shares']*private['last_close']
            _write_changed(directory/'paper'/f'{name}.json',{'schema_version':1,'rows':rows})
        status=dict(schema_version=1,reference_status=days[-1]['status'] if days else 'BLOCKED_NO_SIGNALS',
                    latest_signal_date=successful[-1]['date'] if successful else None,
                    paper_status=ledger.get('status','BLOCKED_NO_LEDGER'),
                    paper_as_of=ledger.get('as_of'),paper_start_date=ledger.get('start_date'),
                    pending_open=ledger.get('pending_open'),signal_count=len(successful),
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
- 每列：date 日期、stock_id 代號、name 名稱、rank 名次、percentile 百分位、tradable 代理篩選結果、model_id 模型、generated_at 產生時間、late 遲到、data_gaps 缺來源種類數。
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    a=p.parse_args()
    # Fixed Human-authorized destination; callers cannot publish elsewhere.
    print(json.dumps(build_package(a.root,PUBLISH_ROOT),ensure_ascii=False))


if __name__=='__main__':main()
