# DataFetch WSL Python 環境遷移計畫（2026-12-04）

狀態：UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED。此文件是已核准有界準備工作的交付，不授權正式切換。既有 DataFetch／production authority 維持原狀；未查詢或操作 Ubuntu、Ubuntu-22.04 distro。

## 身份與範圍

- 主 checkout：`/home/frank/projects/MarketMamba`；正式程式唯讀來源：`/mnt/d/Desktop/work/ProjectForMe/MarketMamba`。
- 新 runtime：Ubuntu-24.04，`/home/frank/.venvs/marketmamba-fetch/bin/python`，CPython 3.11.15。
- 舊環境版本證據是協調者提供的 export／pip freeze，沒有重新進入舊 distro。34 個 fetch-only runtime distributions 逐版相同，完整依賴閉包見 `/home/frank/projects/MarketMamba/.artifacts/datafetch-migration-20261204/requirements-fetch.lock.txt`。pytest／seed build tools 不屬 runtime 鎖；完整新 freeze 另存。
- `marketmamba.data.__init__` 仍會 import feature_engineer／feature_spec，但不執行特徵建構；它們只增加 numpy／pandas 等既有依賴。fetch-only 不 import torch、mamba_ssm 或模型模組。直接第三方入口：numpy、pandas、requests、yfinance、pyarrow、dotenv；macro_sync 使用 yfinance，pandas.read_html 需要 lxml。httpx 是正式失敗通知路徑的條件 import，雖影子抑制通知，仍鎖定供切換使用。
- 既有指定 venv 是 Python 3.12.3，盤點後保留於 `/home/frank/.venvs/marketmamba-fetch-py312-preserved-20261204`；不可依名稱推定可刪。其 freeze 在 artifact 的 `preexisting-py312.freeze.txt`。此保留有唯一環境身份及還原用途，不是新的研究／備份樹。

## 影子方法與限制

沿用既有 tools、tests、reports、docs/operations、knowledge 與 Human 指定 artifact namespace；無需建立新頂層樹。新增 runner 的原因是正式 config 沒有資料路徑覆寫入口，且 import 時會 mkdir。runner 在執行 config 前只轉換 DATA_DIR、PROCESSED_DIR、MODELS_DIR、RESULTS_DIR 路徑賦值，不修改正式原始碼；dotenv 仍只由程式讀取，沒有複製 V6/.env。

執行入口：`/home/frank/projects/MarketMamba/tools/datafetch_shadow.sh --target-date 2026-12-04`（例）。未指定時取 Asia/Taipei 當日；跨午夜補跑須指定資料日期。它以新 venv、正式 clone 工作目錄，runpy 載入原 `V6/run_v62_daily.py` 並呼叫原 main，argv 為 `--fetch-only`。runner 在隔離記憶體內轉傳正式 `run_daily_update(target_date=...)`，並將原 freshness 唯一 `ref = _max_date(...)` 賦值換成目標日；契約變動則 STOP。通知改成本地日誌，原 coverage、重試與 exit decision 保留。這是隔離執行，不是逐字 CLI 的 production 驗收。

每次執行前重新複製 18 個可寫 parquet：balance_sheet、cashflow、daytrade、dividend、financials、foreign_shareholding、futures_institutional、holdings、institutional、macro、margin、market_value、options_institutional、per、prices、revenue、securities、trading_status（均 `_raw.parquet`）。以 Date／date／Week 嚴格只保留 `< target_date` 列，日期無效即 STOP。另重新複製唯讀依賴 stock_info 與 ticker_universe cache，以保留宇宙語義並避免多餘抓取。唯讀依賴不裁切。每次覆蓋舊影子基準；manifest 記錄 target_date、來源及裁切後 SHA-256、保留／移除列數。原始 input inventory 含 size/SHA-256、copy identity 與 source code hashes；不複製其他 backup、prices_adj、模型或歷史 artifact。

所有資料、暫存、yfinance cache、模型／results 虛擬路徑及 log 都在 `/home/frank/projects/MarketMamba/.artifacts/datafetch-migration-20261204/shadow-data/`。Python audit guard 拒絕區外寫入與子程序；原生 extension 的全部 I/O 不由 Python audit 完整攔截，因此同時以 config 路徑隔離、cache 定向、禁止 bytecode 及正式 input/source 前後 hash 交叉驗證，不宣稱 OS 級唯讀 sandbox。Python log/print 會遮蔽載入的 token／secret 環境值，且通知只寫本地。

每次先檢查磁碟（WSL / 與 /mnt/d），影子需複製量四倍加 1 GiB 餘裕。腳本持有 flock，22:30–23:00 Asia/Taipei 一律 STOP；發現本 distro 的其他 fetch-only process 也 STOP。其他 distro／Windows task 未被重新查詢，不能以本機 process list 證明它們未跑；因此每日應在已確認正式抓取結束後手動執行。若正式工作異常延長，先等協調者確認，不可併跑。

## 連續 2–3 個交易日人工檢查

1. 不新增排程／wakeups。每日在 23:00 後、正式 fetch 已完成且沒有重疊時手動執行 shell 入口；先看 `df -h / /mnt/d`。不對來源大量額外重試，沿用正式 TWSE／FinMind sleep／quota 行為。
2. 查看該次 `shadow-data/logs/fetch-*.log` 與 `shadow-data/run-*.json`。exit code、十個 DAILY_SOURCES freshness、來源 warnings、正式 Data/source unchanged 必須分別呈現。copy manifest 與 run status 不能替代來源完整性。
3. `compare-*.json` 僅比對 18 個可寫檔，在 target_date 往前五個日曆日（含當日）的日期聯集：全檔列數／schema、逐日列數、鍵集合、共同鍵逐欄精確數值、numeric max absolute delta。Date/stock_id 為股票基本鍵；長表追加 type、期權或交易狀態原生維度；macro 為 Date、holdings 以 Week 日期正規化。合法多維鍵不壓縮；未能證明唯一時報 ambiguous，缺檔／錯誤不視為相等。
4. 即時上游變化可以造成新增鍵／修訂值；報告容許不相等但必須逐項說明來源／日期。NaN 與 NaN 視為相等；不以 tolerance 隱藏小數差異。新增／少欄、型態變更、歷史非預期修改、重複鍵、缺少 parquet 或原始正式 hash 變化均需先診斷，不自行放寬 gate。
5. 同一新環境連續 2–3 個交易日於資料公布後正常完成、無 import／依賴錯誤，且差異可歸因於即時來源後，提交 Human 驗收及正式切換決定。日間提早執行的來源未公布缺漏不算夜間驗收通過。不得把影子資料回寫正式 Data。

## 待核准的正式切換（本輪不執行）

先由操作方確認 Windows 任務 `MarketMamba_DataFetch` 的 action／arguments 仍為既有 bat `--fetch-only`，帶 observed_at 保存 task XML 及 bat 原內容／hash。於無任務執行時，在原正式 bat 同目錄建立唯一帶日期的原檔副本（例如 `v62_daily.bat.pre-ubuntu2404-YYYYMMDDHHMMSS`），驗證 hash 與 ACL；勿改排程時間、Data 或模型。以下是「建議差異」，尚未套用；必須限於 fetch-only，因精簡環境不能供 inference 使用：

```diff
+IF /I "%EXTRA_ARGS%"=="--fetch-only" GOTO FETCH_UBUNTU2404
 wsl -d Ubuntu -- bash -lc ^
   "source /home/frank/miniconda3/etc/profile.d/conda.sh && conda activate mamba_env && cd /mnt/d/Desktop/work/ProjectForMe/MarketMamba && python V6/run_v62_daily.py %EXTRA_ARGS% 2>&1 | tee -a V6/logs/v62_daily.log; exit ${PIPESTATUS[0]}"
+SET PYTHON_EXIT=%ERRORLEVEL%
+GOTO FETCH_DONE
+
+:FETCH_UBUNTU2404
+wsl -d Ubuntu-24.04 -- bash -lc ^
+  "cd /mnt/d/Desktop/work/ProjectForMe/MarketMamba && /home/frank/.venvs/marketmamba-fetch/bin/python V6/run_v62_daily.py --fetch-only 2>&1 | tee -a V6/logs/v62_daily.log; exit ${PIPESTATUS[0]}"

 SET PYTHON_EXIT=%ERRORLEVEL%
+:FETCH_DONE
```

每條 wsl 呼叫後立即保存 exit status；共同 FETCH_DONE 不重新捕獲，以免後續命令覆蓋結果。原有 IF／exit 區塊繼續使用 PYTHON_EXIT。此 diff 尚未在 Windows 執行。

由具權限操作方在 Windows 驗 bat 語法、--fetch-only 路由與錯誤退出碼傳遞，確認相同掛載可讀 .env／寫正式 Data、正確 Python、task identity 後，再按核准內容切換；保留原 log、source 和 Data provenance。不以 Linux shell 測試宣稱 Windows bat 已通過。

回滾：若 import／API／freshness 出現新的不可解差異，先停止重複手動啟動，確認無 writer，驗備份 hash 後原位還原 bat，保留失敗 log／新環境／影子 artifact。原任務 action 與排程保持原值；不得用影子資料覆蓋正式資料。若只是 source 尚未公布，仍須回報失敗，不改 success decision。

舊 Ubuntu distro 與 mamba_env 至少保留正式切換後 14 天，並且涵蓋至少三個成功交易日及 Human 確認；到期不自動刪除。原有 Python 3.12 venv 的保留／還原與舊 distro 是不同身份。保留期後任何清理另作 inventory、唯一副本／references 檢查及明確授權。

## 證據與不涵蓋事項

工程報告：`/home/frank/projects/MarketMamba/reports/datafetch_migration_20261204.md`。主 artifact 類別 GENERATED；舊 export 為協調者提供的環境證據。此工作無訓練／推論／交易證據，不改 PIT、publication time、universe、label horizon 或 provenance 規則；精簡 runtime 版本一致也不能證明 native binary／TLS／OS 行為完全等價。尚待多日影子、Windows task／bat 真實驗收及 Human acceptance。

2026-12-08 候選：比對限定 18 個可寫檔，在 `[target_date - 4 calendar days, target_date]` 內比較（`--days 1` 可只看當日），排除未來與更早歷史。未執行真實影子；待協調者審查並於今晚手動試跑，不代表 Volume 異動已釐清或正式切換通過。
