# DataFetch 環境遷移工程報告 — 2026-12-04

狀態：UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED。這是 Human 已核准之準備與單次影子工作，不是正式切換驗收。

## Completed / Changed

- 於主 checkout 新增 `tools/datafetch_shadow.sh`、隔離 helper `tools/datafetch_shadow_runner.py`、唯讀比對器 `tools/datafetch_shadow_compare.py`、`tests/test_datafetch_shadow_compare.py` 與 `docs/operations/datafetch-wsl-migration.md`；更新 Current_State／Authority_Map／knowledge/01_Domains/Operations.md。
- 新增 helper 是為了在正式 config 的 import mkdir 之前安全覆寫路徑，避免修改正式原始碼。沿用現有 tools／tests／reports／operations／knowledge 結構；僅使用 Human 指定 artifact namespace，不建立 worktree artifact。
- 鎖、環境、logs／manifests／hash／測試證據位於 `/home/frank/projects/MarketMamba/.artifacts/datafetch-migration-20261204/`，類別 GENERATED。此路徑是唯一交付 namespace，不是 production authority。

## Decisions

依正式 Windows clone 的原始碼追蹤 `run_v62_daily --fetch-only`。`marketmamba.data.__init__` 也會 import feature_engineer／feature_spec，但它們只有 numpy／pandas 等依賴，無 torch／mamba_ssm。daily 的 fetch-only 會在模型 import 前返回。fetcher 實際包含每日源、月季財報、MOPS、TDCC、TAIFEX、macro；不能只鎖十個 freshness source 的依賴。

runtime root packages：numpy、pandas、pyarrow、requests、yfinance、python-dotenv、httpx、lxml。`notify` 的 httpx 是條件依賴，影子抑制通知仍予鎖定。34 個完整 runtime dependency closure 版本與舊 freeze 全部相同；新的完整 pip freeze 包含 38 個套件（含測試工具／packaging），其已列套件版本差異也是 0。刻意省略舊環境推論／訓練套件，不以舊 freeze 的總套件數相等為目標。pip／seed build 工具並非 runtime parity 宣告範圍。見 `version-comparison.json`、`import-chain.json`、`requirements-fetch.lock.txt`、`fetch-pip-freeze.txt`。

指定 venv 原是 Python 3.12.3、521 MiB；先盤點 freeze，再將完整原目錄保留於 `/home/frank/.venvs/marketmamba-fetch-py312-preserved-20261204`，於原路徑建立 Python 3.11.15。venv 是依路徑建立；保留副本須還原原路徑才保證 shebang 正確，未刪除舊環境。未進入 Ubuntu／Ubuntu-22.04；舊 conda identity 僅使用協調者已匯出的檔案。

## Evidence — 環境與測試

- Ubuntu 24.04.4 LTS，主 checkout／worker base `69cde1b60630051d6dd335bb3d48720f2f3e0d2d`；正式唯讀 clone HEAD `8b82a681e43148ff5ee6389c8cb4f6394f5360e5`。精確平台／Data realpath／觀測時間／bat hash 見 `environment-identity.json`。兩個 checkout 不視為等價。正式 clone 的 feature_engineer.py、fetcher.py、run_v62_daily.py 有三個 tracked 修改，本輪只讀／保留；實際執行身份以 run manifest 的逐檔 hash 為準，不宣稱 HEAD 原樣執行。
- 新 executable：`/home/frank/.venvs/marketmamba-fetch/bin/python`，Python 3.11.15。以舊版本 constraints 安裝，再從 metadata 遞迴選出 runtime lock，最後依 lock 驗安裝 34 套件。
- 複製前檢查 `/` 761 GiB 可用、`/mnt/d` 106 GiB 可用；實際影子 input 20 檔共 727,153,382 bytes：18 可寫 processed parquet，加 stock_info 和 ticker cache 唯讀依賴。沒有複製歷史 backup 或模型。清單含逐檔 hash；既有影子檔後續不重覆蓋。
- 先執行合成測試，因比對模組不存在而 RED，再實作。最終 11 passed，覆蓋最新日期範圍、列數／鍵／值、NaN、缺檔、毀損、重複鍵、週頻、長表原生鍵、schema、null key 與 guard 拒寫／禁止子程序。
- pip check 無 broken requirements；bash -n、Python compile、git diff --check 通過。實際退出碼／日誌見 `verification.json` 與對應 log。最終 knowledge_health.py --ci exit 0、Overall WARNING；Project Map／Agent Guides／Domains／Runtime Freshness／Generated Index PASS，Governance／Authority Drift 的 AUTHORITY_REPIN_CANDIDATE 與 Legacy Docs 為 WARNING。未修改 worker 基線是相同 component statuses，無新增 structural FAIL；未在本輪 repin authority 或修 legacy 文件。比對採先讀日期再精確 parquet filter，避免在 11 GiB 主機同時展開兩份完整歷史。

## Evidence — 單次影子

<!-- SHADOW_RESULT_START -->
單次 shell 執行（含原程式兩次嘗試及中間 10 分鐘等待）：2026-12-04T16:13:25.446012+08:00 → 2026-12-04T16:39:57.893858+08:00。**fetch exit=1、freshness 最終 6/10、compare exit=1**。不算通過；通知已抑制為本地日誌，未發 Telegram。實際第三方 module roots 28 個，沒有 torch／mamba_ssm，沒有 ModuleNotFoundError 或 shadow write denied 紀錄。

缺漏四源：margin_raw、daytrade_raw、foreign_shareholding_raw 均停於 2026-12-03；market_value_raw 停於 2026-12-04 但覆蓋率 70%。第二次價格覆蓋已恢復至 gate 可接受範圍，整體仍 FAILED；Yahoo 限流／無資料與當日尚未公布警告均保留，沒有額外重跑或放寬 thresholds。

20 份正式輸入與 9 份正式程式的前後 SHA-256 **全部相同**；範圍是 run inventory／source_hashes，不宣稱對整個正式 Data 做全樹 hash。來源三個 tracked 修改仍保留。原始 source／input 身份見 `run-20261204T161325+0800.json`，真正執行的是這些 hashes，而不是乾淨 HEAD 的假定。

最終比對 `compare-20261204T084001Z.json`：18 個可寫 parquet 均成功比較且 schema 一致，最近五個 distinct dates 聯集內僅影子鍵共 7,964、僅正式鍵共 0、共同鍵異動共 83 cells。這是更新觀察，非 OS 等價或 production readiness 證明。全檔總列數、逐日列數、key／value 差異計數、每類最多五個例子及 numeric max absolute delta 均在 JSON；不是全歷史逐值比較。

| parquet | 正式最近 N 日列數 | 影子列數 | 僅正式鍵 | 僅影子鍵 | 共同鍵異動 cells |
|---|---:|---:|---:|---:|---:|
| balance_sheet_raw.parquet | 416,651 | 416,651 | 0 | 0 | 0 |
| cashflow_raw.parquet | 133,635 | 133,635 | 0 | 0 | 0 |
| daytrade_raw.parquet | 8,652 | 8,652 | 0 | 0 | 0 |
| dividend_raw.parquet | 41 | 41 | 0 | 0 | 0 |
| financials_raw.parquet | 157,027 | 157,044 | 0 | 17 | 32 |
| foreign_shareholding_raw.parquet | 9,998 | 9,998 | 0 | 0 | 0 |
| futures_institutional_raw.parquet | 12 | 15 | 0 | 3 | 0 |
| holdings_raw.parquet | 14,935 | 14,935 | 0 | 0 | 0 |
| institutional_raw.parquet | 7,437 | 9,280 | 0 | 1,843 | 0 |
| macro_raw.parquet | 4 | 5 | 0 | 1 | 6 |
| margin_raw.parquet | 9,393 | 9,393 | 0 | 0 | 0 |
| market_value_raw.parquet | 7,767 | 9,121 | 0 | 1,354 | 0 |
| options_institutional_raw.parquet | 24 | 30 | 0 | 6 | 0 |
| per_raw.parquet | 4,351 | 5,438 | 0 | 1,087 | 0 |
| prices_raw.parquet | 7,797 | 9,666 | 0 | 1,869 | 17 |
| revenue_raw.parquet | 7,907 | 7,913 | 0 | 6 | 28 |
| securities_raw.parquet | 7,074 | 8,843 | 0 | 1,769 | 0 |
| trading_status_raw.parquet | 214 | 223 | 0 | 9 | 0 |

compare exit=1 的原因是額外唯讀依賴 stock_info.parquet 的日期欄含字串 `"None"`，無法做有效日期軸比較，工具如實報 ValueError；18 個可寫檔沒有 comparison error／duplicate-key ambiguity。其餘 15 個 missing_shadow 是正式目錄內未複製的歷史備份／非本次可寫來源，不算相等，也不把它們加入影子；完整名單在 JSON。

**不可默認可接受的差異**：prices 的 17 個共同鍵 Volume 值改變（第一輪為 7 個），包含 2026-12-03／1525：4,020 → 1。已直接讀兩份 parquet 驗證這個例子；缺少原始 API 回應，原因 UNKNOWN，不能宣稱單純上游修訂或環境造成。financials 有 origin_name 18 cells、value 14 cells 改變（例 0.7599999999999998 → 0.76），revenue 有 create_time 27 cells／revenue 1 cell，macro 有六欄 NaN 回補且新增一日期鍵。來源程式／當次外部結果可能造成差異，但無原始 receipt 不作確定歸因。正式切換前需另行釐清，這輪不修正式 fetcher 或 Data。

第一輪靜止等待期比對另存 compare-first-pass.json，只供診斷，不取代最終結果。環境依賴準備完成；來源完整性與正式切換驗收為 **STOP／NOT_ACCEPTED**。
<!-- SHADOW_RESULT_END -->

## Remaining / Blockers / Next recommended action

本輪不做 2–3 個交易日連續影子，不做正式切換，也未驗 Windows bat／排程。新 runtime source identity 與版本相同仍不能證明 OS／native binary／TLS 完全等價。Blockers：四源未通過 freshness、17 個歷史 Volume 異動尚未歸因，以及 stock_info 無效日期無法完成其日期比對。來源未公布／限流／歷史重複鍵須獨立診斷；不放寬 freshness 或數值 gate。下一步由協調者獨立審查，於正式抓取結束後手動收集多日結果，再由 Human 作正式切換決定。操作方式、只對 fetch-only 分支的 bat 建議 diff、備份／回滾與舊 distro 至少保留 14 天見操作文件。

已依 ml-leakage-audit 檢查本輪證據邊界：沒有新 publication receipt／source PIT 證明，缺漏仍 UNKNOWN／STOP；原宇宙與來源程式沿用，stock_info／ticker cache 複製身份可追，不能把抓到的修訂值解讀成歷史當時可知資料。labels／split／purge／模型評估 N/A。未啟動 GPU／Colab、未做訓練／交易；不改 PIT／universe／label horizon／來源 provenance 語義。通知僅抑制於影子；正式 success decision 保留。Python audit 無法完整攔截 native extension I/O，故以 config 路徑隔離、cache 定向、禁止 bytecode 與正式檔案前後 hash 交叉驗證，不宣稱 OS sandbox。

## Project memory updated / Authority map updated

Knowledge-impact 八項判斷：Semantics YES（新增工程比對介面，正式資料語義不變）；Authority NO；Subsystem boundary NO；Active runtime YES（僅開發 venv）；Correctness gate YES（新增影子診斷，正式 gate 不變）；新增／supersede canonical artifact NO（本輪是 GENERATED 候選證據）；Deprecate NO；Major blocker／next decision YES。

knowledge_update: required。此任務新增開發 runtime 與候選工具／下一步，需在 Current_State、Authority_Map 記錄 SHADOW_ENGINEERING_ONLY 及 UNMERGED／NOT_DEPLOYED 邊界。沒有刷新外部 scheduler runtime observation、沒有升格 production 或 trading authority。

## Git status / Commit / Push / Worktree / Runtime/environment

- 交付主 checkout：`/home/frank/projects/MarketMamba`，分支 `research/v7-p3-mamba-portfolio`；本輪新增／修改保持 unstaged。因 Human 禁止 commit，無法使交付主 checkout clean。
- 指派 worker：`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx8pabul-66b015/builder_datafetch_migration`，detached HEAD；未寫入 .artifacts。
- Commit: NONE。Push: NONE。Merge／deployment／scheduler／wakeups: NONE。
- 正式程式／Data／V6/models／bat 均唯讀；本輪沒有碰其他 distro、沒有讀 MarketMamba-blind。Environment identity 與實際驗證依 artifact 為準。

Completed 是工程交付，不等於 Human acceptance。

## 2026-12-08 指定日期候選（A）

12/4 晚間影子延至 12/5 00:11 啟動，系統日為週六，原 fetch-only 跳過寫入，因此該次不能作為抓取一致性證據。本輪依 Human 核准只修影子 helper，不修改正式程式。

- shell／runner 支援 `--target-date YYYY-MM-DD`；直接包裝正式 `run_daily_update(target_date=...)`，原 freshness 的 ref 在隔離 AST 中固定為目標日。保留 coverage／重試／失敗 decision；若 freshness AST 不符既有契約則 STOP。
- 每次從正式 Data 重新複製 18 個可寫檔並只保留 `< target_date` 的列；唯讀依賴亦重複製但不裁切。記錄來源 hash、baseline hash、保留／移除列數，避免正式已含目標日導致影子無事可做。
- 比對限可寫檔與目標日往前五個日曆日（含當日）；`--days 1` 為當日。這不是歷史全檔驗收。
- 離線日期注入、實際 freshness 拒絕前日資料、三種日期欄裁切／重新覆蓋、hash／來源不變、非法日期與固定窗口測試：19 passed（Python 3.11.15 fetch venv）。初始缺 helper 測試失敗後才實作。後續最終驗證見本輪交接。
- 未執行真實影子／網路 fetch；Volume 異動原因仍 UNKNOWN，production acceptance 仍未成立。狀態 `UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED / SHADOW_ENGINEERING_ONLY`。

A 最終驗證：fetch venv 19 passed／2.36秒，整輪相關回歸127 passed／62.71秒；AST／bash語法／diff whitespace／引用已檢查。未跑真實影子。完整本輪18檔路徑、runtime與固定交接欄位見[個股增量同輪報告](live_reference_incremental_stock_20261208.md)，機器紀錄統一位於主checkout `incremental-stock-dev-20261208` namespace。
