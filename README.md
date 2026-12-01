# 每日參考線公開資料包

僅供研究與模擬參考，非投資建議。不代表可成交、PIT 認證或經驗證交易績效。

- `data/reference/latest.json`：最新成功訊號；`daily/<date>.json`：不可變私人每日結果的公開投影。
- schema_version 2：共用欄位在檔頭，rows 為等長欄式陣列 stock_id、name、rank、percentile（四位小數精度）、tradable、data_gaps、close（訊號日原始價，缺值為 null）。latest 另含可交易前30名 top30。
- `calendar_source` 只有政策與日曆檔名／SHA、適用年度，沒有本機路徑。
- `paper/nav.json`：日期、收盤 NAV、同可交易宇宙等權基準 NAV 及各自起始報酬。
- `paper/holdings.json`：策略／基準、代號、零股股數、最後收盤估值；`paper/trades.json`：模擬買賣、價、金額、費、稅及理由。
- `status.json`：訊號與模擬狀態、開始日、待成交日、遲到數、成本政策。沒有訊號時不推定建倉。
- `stocks/<code>.json`：當次前100名與兩帳本持股聯集，原始日K、公開估值／籌碼摘要及排名歷史；只保留當次代號檔。index 提供代號與成功daily日期。每段均以資料日期為準，不冒充即時行情。
- 持股 cost_price／last_price／unrealized_return 是原始價比較；原始買入開盤×(1+凍結滑價)重建成本，不含佣金、稅、股利與公司行動。market_value／shares／NAV 仍為還原價帳本，兩者不可混算。交易 price 也是帳本口徑。

以還原收盤×股數代理成交金額，除息股可能低估。個股缺列沿用原訓練 helper；data_gaps 不是補值品質保證。
補跑訊號全部標遲到，只能在實際產生後第一個尚未開盤交易日成交，禁止歷史回填。
初始本金 100 萬，前 30 檔等權，允許零股，每 20 實際交易日換股；基準為同可交易宇宙等權，同成本。
手續費雙邊 0.1425%、賣方證交稅 0.3%、滑價每邊 0.1%。缺開盤價不買／不賣；全市場缺日順延。
T6 last_close 在第一個缺收盤價時按最後觀測收盤模擬永久退出並計成本；不宣稱真實可成交。
現行資料含還原價、來源修訂與存續偏差，沒有正式 lifecycle／execution 證據，不得用來調整前瞻家族。
不含特徵值、營收數值、TEJ 欄位或私有路徑；本工具不推送 Git。
