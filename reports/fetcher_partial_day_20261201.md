# DataFetch 部分日事故與 schema 保留修補候選 — 2026-12-01

狀態：`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。完成工程交付不代表 Human acceptance。

## 事故、審查與來源邊界

11/30 部分市場資料事故與人工補抓來自 Human 任務描述，本輪不讀正式資料列重驗。初輪候選最近5個已有日對前20日列數中位數80%檢查、TWSE／TPEx warning、新鮮度部分日與既有一次重試不變。協調者審查指出 generic 會將既有 Date 轉 datetime 後寫回，與 institutional_raw 的 large_string Date 衝突；這會重新引入本專案2026-07-27價格日期混型的風險。本輪已用修正前12個 schema 測試全部失敗重現，非以初輪69測試通過推定安全。

正式 clone `/mnt/d/Desktop/work/ProjectForMe/MarketMamba` 的 main@8b82a681e43148ff5ee6389c8cb4f6394f5360e5 含三個 Human 修改（fetcher.py、feature_engineer.py、run_v62_daily.py）。patch 仍以 baseline-identity.json 所綁兩個 working-tree 原始檔為基準；兩檔與 formal bytes hash 相同，不以 HEAD 覆蓋 Human 修改，不包含 feature_engineer.py。本輪三檔開始／結束 source hash 保持一致。正式目錄不寫入，只做讀來源、讀六份 parquet schema 與 apply --check。

主 checkout `/home/frank/projects/MarketMamba` 與指派 detached worktree 均為0b63074f2fabe27f7243b6e2d33437efafbb3c0c；初輪記錄的8175b1e是歷史來源狀態。本輪沿用既有 .artifacts／tests／reports／knowledge，所有可交付輸出均在主 checkout；沒有新 worktree 或 replacement production tree。重建檢驗只使用可重建的 /tmp 隔離暫存目錄，結束即移除。

## Schema 寫回契約

margin、daytrade、generic 的 institutional／foreign_shareholding／per／securities 共六個使用者，統一透過 `_write_catch_up_days` 寫入：

- 既有 parquet 以 Arrow table 讀入，舊列不轉 pandas 後重建；只為日期比較產生臨時 datetime key。欄位順序、Arrow 型別、nullable、schema metadata 完整保持。
- 新抓資料逐日依既有 schema 安全轉換；字串 Date/date 用 YYYY-MM-DD，timestamp 保留既有精度（正式五份皆ns）。檢查 midnight／請求日一致、必要欄位、nullability、fraction／overflow及浮點縮窄。無法無損轉換就 WARNING、跳過該日並保留原日；其他合格日繼續。
- 當沖逐日比率換算與 >1 過濾後才驗 schema／合併，防止跨日 concat 先把 int64 升為 float64 而捨入。三種路徑均將成功日整日替換，移除該日所有舊列；新日內重複鍵 deterministic keep-last。generic 初輪只 keep-last 的行為已改為整日替換，避免留下該日不在新回應的舊鍵。
- 舊列順序保留，新列以 stock_id／日期排序後附加；不為排序而重建舊列。新寫暫存 parquet 必須 schema.equals(check_metadata=True) 後才 atomic replace，失敗保留原檔。缺檔首次建立沒有「寫入前 schema」，margin／daytrade 才可建立新 schema；generic 缺檔仍不寫入，法人 bootstrap 沿用原行為。

正式只讀 schema 發現 institutional_raw Date=large_string，Foreign_Buy等為int64、部分欄double；margin／daytrade／foreign_shareholding／per／securities 的日期為timestamp[ns]。完整欄位、序列化schema hash與 observed_at 見 `/home/frank/projects/MarketMamba/.artifacts/fetcher-fix-20261201/schema-templates.json`，不對正式 parquet 做檔案內容 hash、不讀row data、不寫入。

## 驗證與交付身份

交付根目錄：`/home/frank/projects/MarketMamba/.artifacts/fetcher-fix-20261201/`。production.patch、baseline／src兩檔、README、manifest、schema-templates.json、schema-validation.json／validation.json 綁本輪來源與結果。`/home/frank/projects/MarketMamba/tests/test_fetcher_partial_day.py` importlib只載隔離src；config／requests／yfinance隔離、測試資料全在tmp_path，網路呼叫明確禁止。正式schema模板測試只有pq.read_schema，不載正式設定或資料列。

124項測試、0失敗；其中新增55項：12個路徑×日期型別、6個正式schema模板、24個無損轉換拒絕、12個壞日不阻塞下一日（含2**53+1大整數）及1個float64→float32縮窄拒絕。保留列含null、負零與大整數，逐值相等且排序後Arrow IPC邏輯bytes一致；整個parquet容器bytes不可能在替換資料後不變。被拒日則直接比對檔案bytes完全不變。成功日替換、20列完整與(Date/date, stock_id)無重複均有驗證。12個既有dayofweek Pandas4Warning列入限制，未放寬gate。

修正前12個schema測試失敗見schema-tests-red.log；最新124測試見schema-tests-final.log。正式git apply --check --whitespace=error-all exit=0，僅在/tmp套用baseline後與src逐檔hash完全一致；沒有在正式clone實際apply。語法compile、baseline身份、diff --check、knowledge-impact與knowledge_health --ci結果見schema-validation.json／validation.json，原tests-*.log保留初輪歷史。manifest重新綁各產物hash，不以舊69通過作最新證據。

## Knowledge-impact Gate 與限制

Semantics=YES（schema-safe整日替換）、Correctness gate=YES（無損轉換才寫入）、Major blocker／next decision=YES（schema漂移已修成待複審候選）；Authority、Subsystem boundary、Active runtime、canonical artifact supersession、deprecation=NO。已同步Current State、Authority Map與Data／Production／Operations；不更新machine authority、scheduler observed_at或production pin。

未讀MarketMamba-blind；未取得資料、跑DataFetch、用GPU、改排程、寫Data／V6/models、commit／push／merge或部署。既有列數啟發式不能證明完整市場／股票集合、source provenance／publication／PIT、universe或tradability；未滿20日仍UNKNOWN，超過最近5日仍不自動修復。本輪只有離線工程與schema metadata證據，非正式內容或交易驗收。正式採用需後續獨立審查、Human acceptance與另案授權。

## 固定交接

- Completed：schema保留修訂、六路徑測試、patch重建與正式唯讀套用檢查。
- Changed：主checkout的上述artifact namespace、tests/test_fetcher_partial_day.py、reports/fetcher_partial_day_20261201.md、knowledge/00_Project_Map/Current_State.md、Authority_Map.md與knowledge/01_Domains/{Data,Production,Operations}.md；精確hash見manifest。
- Decisions：既有Arrow schema為寫回契約，無損失敗逐日fail closed；generic改整日替換；production authority不變。
- Evidence：124 passed／0 failed、6份正式schema模板、12個RED、正式apply --check、baseline+patch重建、語法／hash／diff／knowledge checks；精確exit與限制見validation。
- Remaining：獨立審查、Human acceptance、正式套用與資料／runtime驗收；未跑全域研究測試。
- Blockers：無工程交付阻塞；既有knowledge WARNING及Pandas deprecation非新的通過證明。
- Next recommended action：審查新schema helper、測試與manifest；正式baseline未漂移後才由後續授權操作者決定套用。
- Project memory updated：YES，Current State及Data／Production／Operations。
- Authority map updated：YES，僅候選工程證據與schema-only存取邊界。
- Git status：主checkout開工乾淨，本輪指定檔保持unstaged dirty；指派worktree開工／交接clean，detached HEAD；正式三個Human修改保留，無staged變更。
- Commit：N/A（禁止）。
- Push：N/A（禁止）。
- Worktree：`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx3ktuoh-90a037/builder_fetcher_schema`，detached 0b63074。
- Runtime/environment：WSL CPU-only；`/home/frank/.venvs/marketmamba-gpu/bin/python`，Python3.12.3／pandas3.1.1／pyarrow26.0.1／pytest9.2.0；CUDA_VISIBLE_DEVICES空、MARKETMAMBA_DATA_ROOT未設定；主Data realpath `/home/frank/projects/MarketMamba/Data`，正式schema root `/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6`；所有測試寫入tmp_path。

## 正式套用紀錄（2026-12-01 02:15，協調者，依 Human「也修 fetcher」）

- 套用前，正式 working tree 兩個檔案的 SHA 與 `baseline-identity.json` 相符（6700d5d2…／d5cc8721…）。
- 原檔已備份到 `MarketMamba-ops/backup-fetcher-20261201/`。
- `git apply` 成功。套用後的 SHA 等於審查過的 `src/` 版本：fetcher 5ed5fcde…，run_v62_daily c0ae5ff9…。py_compile 通過。
- Human 原有的未提交修改都保留。
- 回滾方式見 `.artifacts/fetcher-fix-20261201/README.md`（`git apply -R`）。
- 實機驗收以 2026-12-01 晚上 DataFetch 的日誌為準。

## 事故與熱修（2026-12-01 23:45，協調者）

- **事故**：套用後第一次 DataFetch，institutional_raw 的 12/1 被 schema 轉換整天拒收，日誌為 `missing column: buy_Dealer`。這兩個 Dealer 舊欄位在既有檔案中本來就是全空值；舊的 `_append_to_parquet` 會補空值寫入，修補版卻改成直接拒絕，造成**行為退步**。
- **熱修**：欄位缺漏且該欄可為空值時，以 null 寫入，並記一行 INFO；不可為空值的欄位仍然拒絕。熱修前的版本備份為 `MarketMamba-ops/backup-fetcher-20261201/fetcher.after-patch.py`。熱修後 fetcher SHA 為 377da8d4a399c03b…，已同步到 `.artifacts/fetcher-fix-20261201/src/`。
- **補資料**：原檔先備份到 `Data/processed_v6/_backup_before_refetch_20261201/`，再以 `_catch_up_generic` 補 12/1 法人共 1,867 筆，schema 與原檔相同，Date 仍是字串。
- **參考線**：23:00 那一輪用的快照缺 12/1 法人，已停止；23:47 手動重跑。
- **待辦**：補上「既有 schema 有、來源缺欄」的測試。
