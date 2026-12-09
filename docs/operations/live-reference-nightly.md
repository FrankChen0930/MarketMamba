# 個股來源最早修訂日增量候選 — 2026-12-08

`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。[工程報告](../../reports/live_reference_incremental_stock_20261208.md)記本輪兩份 COMPLETE 的 holdings／revenue 先行診斷及位元 oracle。這是 builder 候選，nightly／scheduler 尚未採用。

個股歷史變動不再一律 full：只有每股唯一遞增 datetime 日期軸、相同 schema／dtype 可證明時，取新增／刪除鍵與逐欄 primitive bits 的最早差異日。舊 cutoff 前最近20個 observed sessions 為repair floor；晚近變動記每股 `stock_required_from`，深層改寫與未知仍 full。財報等長表的重複日期尚未認證，仍full。每股 boundary 與macro `required_from` 取較早者；保留更早sealed rows，完整重算相交price segment，不用K日近似遞迴狀態。原prefix byte guard／fallback full不變。

plan／batch identity綁每股boundary；修改plan後不得重用舊batch。舊cache的adapter implementation admission未放寬，首次整合仍須full一次。同類夜間暫估20–35分鐘，本輪離線oracle含診斷／額外50股完整builder共16.18分鐘，全市場7,531,474×48、最近20日38,379×48及50股182,229×190位元差異0。完整nightly尚未實測，不是SLA；深層價格全歷史改寫仍可能耗時80–100分鐘以上。

離線oracle沿用 `tools/live_reference_macro_validation.py --stock-repair --old <old COMPLETE> --new <new COMPLETE> --out /home/frank/projects/MarketMamba/.artifacts/live-reference/incremental-stock-dev-20261208 --workers 3`。它只讀current caches，輸出固定隔離namespace；已有diagnosis即STOP以保護證據，不可刪掉current既有目錄重跑。不呼叫fetch／training／publish／retention；任何base48或B190位元差異STOP。最終通過數值及實測耗時見報告與validation.json，不以這段操作說明取代驗收。

# Macro 修訂邊界增量候選 — 2026-12-03

`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。本段只描述 `builder_macro_incremental` 的候選，不表示 nightly 已採用；沒有改動排程、production 或既有 cache。[工程報告](../../reports/live_reference_incremental_macro_20261203.md)記錄真實兩 vintage 的診斷、位元驗證與耗時限制。

macro 在舊 cutoff 前若有修訂，只有欄集合／dtype／唯一遞增 Date 軸一致時，plan 才記錄最早差異日 `required_from`。每股重用該日以前的封存 raw48，從該日起重播；價格 context 保留每個完整相交有效 segment，沒有固定 K 日截斷 EWM。所有 48 欄一起重算相交 segment，再由原 lagus／B190 builders 建矩陣，沒有近似遞迴狀態。macro 的欄位順序與 NaN payload 可正規化；signed zero 不忽略。**列順序不可正規化**：原 helper 先算 pct_change 才 merge，因此列重排、重複／缺日期、dtype／schema 變更仍全量。其他全域來源仍採原保守規則，逐股歷史修訂仍整股重算。

相交 segment 的實際 retained prefix 仍逐欄位元驗證；Business／FED 等 fallback 如受後來 macro 值影響，轉整股重算並記 `NONCAUSAL_HELPER_PREFIX_CHANGED`。`required_from` 寫入既有 plan，受每批 plan SHA／resume 與 matrix seal 保護；缺／壞 prefix 仍 STOP。

既有 adapter implementation hash gate **不放寬**。首次整合後，舊 adapter 的 cache 會以 `incremental adapter implementation` 不相容全量一次；只有同新版 implementation 的 COMPLETE baseline 才可正式重用。離線兩 vintage oracle 直接測修訂演算法，不將舊歷史 cache 改標為新版 baseline，也不授權 migration。

專用離線產物只在 `/home/frank/projects/MarketMamba/.artifacts/live-reference/incremental-macro-dev-20261203/`；`tools/live_reference_macro_validation.py` 驗 sources／payload／numeric implementation seals，以兩份 COMPLETE 原 cache 為 oracle，分批診斷並驗全市場 base48 與 50 股 B190。不得把它指向 current 作輸出；驗證程序不呼叫 snapshot／fetch／retention／training／publish。

本輪實際 44 full／1,908 repair；完整市場7,527,666×48、最近20日38,427×48、50股全歷史182,135×190及另跑原完整builder raw48，位元差異均0。96相關tests passed。含診斷與額外oracle的整輪22.59分鐘；同類修訂夜間估20–35分鐘，但未做完整nightly／publish實測，不是≤15分鐘驗收或SLA。較早修訂／較多除權息仍可接近full，首次新版仍因上述hash gate full一次。

# Inference cache 保留策略候選 — 2026-12-01

`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`：指派 `builder_cache_retention` worktree 的候選，base `a16abef`。沒有清理現存 operational cache，亦未變更排程、正式 Data、模型或 production authority。

`current_matrix()` 在新 matrix seal 寫入後再呼叫既有 `train.matrix()` 驗讀來源與所有封存 payload；refresh identity 驗證通過後才執行 retention。重用既有 cache 同樣先驗證。訓練來源完全相同而直接回傳訓練矩陣時不清理。

預設保留剛完成的 inference cache 與另一份 COMPLETE（按 `matrix_complete.json` mtime 最新、同時以目錄名排序）；`LIVE_REFERENCE_KEEP_CACHES` 可指定整數，最小為 2。非法數值只 WARNING 並跳過清理。訓練矩陣由傳入 reference 與 root 的 `reference_model.json` 共同保護，不計入可回收的 COMPLETE 名額；缺損 reference metadata 會保守跳過。`rebuild/` 不在清理 namespace。

僅清理同 root 的直接 `inference-data-*` 實體目錄，略過 symlink、活躍 `.run.lock`、不明 seal，以及沒有 seal 且目錄 mtime 在六小時內的 partial。較舊且未上鎖 partial 可回收；COMPLETE 活躍鎖也保護。GC 有獨立 nonblocking `.cache-retention.lock`，且候選目錄從取得 nonblocking exclusive lock 至刪除完成始終持鎖，不等待正在建置的快取。

nightly stdout 記錄每個候選的目錄名、檔案 bytes（邏輯大小）、理由與動作；刪除前 `delete_attempt`，刪除後 `deleted` 或 `delete_failed`。每個事件另 append 一行 JSON 到同 root 的 `cache_retention.jsonl`，含 `observed_at`。清理或 audit 寫入失敗僅 WARNING，不改當晚矩陣回傳或來源 gate。受保護／刪除失敗的目錄可能使實際份數超過設定值；不是硬磁碟配額。

取得候選鎖後再次比對目錄 identity 與 seal；掃描期間剛完成或換掉的目錄保守跳過。此政策只回收可重建的 inference cache（GENERATED）與過期 partial（TEMPORARY），不清理歷史報告、manifest authority、正式 predictions、模型、訓練矩陣或 retention audit；`cache_retention.jsonl` 是保留的清理事件紀錄。

離線驗證為 `tests/test_live_reference_cache_retention.py` 的 13 項合成 tmp 測試，加上 runtime／incremental／F3C／F4 相關回歸，共 **76 passed、425 warnings（pandas deprecation）、17.09 秒**。AST 3 檔與 `git diff --check` 通過；knowledge impact 提醒 canonical knowledge 需 review，已同改 Current State／Authority Map；不改 GOVERNANCE 既有分類與 authority 規則。不讀寫主 checkout `/home/frank/projects/MarketMamba/.artifacts/live-reference/` 的實際 caches。完成工程不代表 Human acceptance 或已部署。

# 增量 cache 工程候選 — 2026-12-01

本節是指派 builder 的未整合 patch：`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。不代表正在執行的 nightly 已採用，不改排程／timeout／模型／production authority。[工程報告](../../reports/live_reference_incremental_20261201.md)記實驗及限制；完成工程不等於 Human acceptance。

`current_matrix()` 在來源更新後建立新的內容定址 cache，identity 包含來源、reference sources 及 numerical／incremental implementation hashes。持有原 exclusive lock，依序 snapshot、axes、incremental plan、replay、matrix seal；舊目錄不寫入。僅從已有 COMPLETE marker 的 inference cache 選基底，沒有則用 reference model 的訓練 matrix；驗完整來源／檔案／implementation／日曆後才准重用。不相容時全量並記原因；缺 marker 的 partial cache 不可消費。

來源角色採明確對照，未知來源採全域失效，不因供應商增加 stock_id 欄就改判逐股。逐股來源在前版日期範圍逐列精確比較（含價格、市值、其他來源、schema／dtype／null／signed zero）；舊列相同則重用封存 prefix，只 materialize 新日期，該股歷史改寫則重算其全部保留歷史；全域歷史變動全量。新股票不重用舊 prefix，但 cohort 仍由原 frozen membership 決定，沒有新 admission。原 quarantine 的缺價／無效列維持缺列，不新增零向量。

RSI／ATR／KD／OBV 的歷史狀態不可用固定 lookback 近似；尾端只刪去完全不相交的舊價格區段，相交區段完整保留，沿用 `replay_base(required_from=...)`。新 retained-48 builder 使用原 helpers，略過凍結規格早已排除的財報／targets，市值仍交原 PIT aligner；已排除財報來源仍驗 SHA／歷史／日期，但不在每段價格重複切片。macro 等 data-dependent fallback 可能讓 append 改變舊輸出，因此相交區段會先核對實際 prefix，差異轉為整股重算並記 `NONCAUSAL_HELPER_PREFIX_CHANGED`。

`incremental_plan.json` 是每批 identity 的一部分；marker 綁 source／plan／parquet SHA 及 begin／股票分組。plan 亦綁當次 axes／raw calendar／codes／membership；新輸入壞 seal 直接 STOP，不降級成基底不相容的全量 fallback。部分 parquet 不代表完成；完整 matrix seal 加綁 replay inventory 及 plan。中斷後只在同 identity 下續批，壞 seal／prefix key 不吻合則 STOP。

原 nightly stdout log 新增：snapshot／axes／plan／replay／matrix／總秒數、full／tail 股數與原因、逐批 elapsed／estimated_total_seconds。估計超過 900 秒標 `OVER_15_MIN`／`OVER_15_MIN_RISK`，不因超時放寬 gate。**全市場 ≤15 分鐘仍須實測，單股／抽樣不能當作 SLA 驗收。** 本輪只在 `/home/frank/projects/MarketMamba/.artifacts/live-reference/incremental-dev-20261201/` 寫私有工程證據，未碰 `current/` 的既有目錄。

---

以下保留 2026-11-29 的 F4 工程交接；「未啟用」是當時狀態，不作 2026-12-01 的外部 runtime 觀測。Human 本輪指出既有 nightly 正在處理新 cache；本候選沒有操作該流程，也不刷新 Scheduler observation。

# 每晚參考線編排（F4，待整合、未啟用）

這套工具把「本機補算 → 模擬帳本 → 公開資料包 → live-results」串起來。現在只有程式、離線測試與 dry-run，**沒有註冊排程、沒有發布**，也不是 Human acceptance。工程狀態 `UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。資料語義仍依 [決定](../../tasks/decision-live-reference-20261128.md)及 [v2 公開契約](live-reference-data-contract.md)，不能用此參考線調整前瞻家族。

## 固定路徑與前提

- 主 checkout：`/home/frank/projects/MarketMamba`。程式整合後，入口為 `/home/frank/projects/MarketMamba/tools/live_reference_nightly.sh` 與 `/home/frank/projects/MarketMamba/tools/live_reference_nightly.ps1`。
- CPU Python：`/home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python`；需要既有 Python 套件（含 jsonschema）、git、rsync、flock；不安裝、不抓資料、不訓練。
- 預設私有 root：`/home/frank/projects/MarketMamba/.artifacts/live-reference/f3d-20261129-builder`。這是 F3d 可得模型的新 identity，**不是**舊共用 root 的失效 pointer。變更 root 需先核對 manifests／model identity，不可只改名稱。
- `MARKETMAMBA_DATA_ROOT` 預設 `/tmp/marketmamba-live-reference-runtime`，沿用已驗證 runtime。價格預設 `/home/frank/projects/MarketMamba/Data/processed_v6/prices_raw.parquet`，實際來源位於 `/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6`，唯讀。重開機後先確認 runtime、symlinks、資料 realpath 與 manifests；不要把 worktree 的範例 Data 當正式資料。
- log：`/home/frank/projects/MarketMamba/.artifacts/live-reference/nightly.log`；全域鎖：`/home/frank/projects/MarketMamba/.artifacts/live-reference/.nightly.lock`。每步記起訖時間、exit code 與工具輸出；整條鏈持有 flock，重入 exit 75。
- 正常本機包：`/home/frank/projects/MarketMamba/.artifacts/live-reference/publish`；專用 worktree：`/home/frank/projects/MarketMamba/.worktrees/live-results`。只同步 README 與 data/reference；不得把 source、模型、原始資料或私有 artifacts 放進該分支。

## 執行模式與手動補跑

以下命令是整合後的操作方式，這份文件不代表核准實際 push。

```bash
bash /home/frank/projects/MarketMamba/tools/live_reference_nightly.sh --dry-run
bash /home/frank/projects/MarketMamba/tools/live_reference_nightly.sh --no-push
# 僅在協調者取得發布授權後：
bash /home/frank/projects/MarketMamba/tools/live_reference_nightly.sh
```

`--dry-run` 跑真實 run／paper／publish 與全包驗證，更新私有衍生帳本並寫 log；輸出到私有 root 下 nightly-dry-run/publish，不覆寫共用 publish，不建 live-results worktree、不 commit、不 push。`--no-push` 會在專用分支建立本機 commit，但不連遠端。兩旗標同時存在時以 dry-run 為準。一般模式最後才 push。

本次 F4 dry-run 使用 `LIVE_REFERENCE_CHECKOUT` 指向指派工作樹，`LIVE_REFERENCE_DRY_OUTPUT=/home/frank/projects/MarketMamba/.artifacts/live-reference/f4-20261129-builder/publish`，以便驗證尚未整合的程式；詳見 [實跑報告](../../reports/live_reference_f4_20261129.md)。

預設 `run --as-of auto` 補上自上次成功日起缺的交易日，已成功日不改寫；遲到只於產生後尚未開盤的交易日模擬成交。無人工限時、無 GPU、無資料取得。若第一次建立不同 root 而需指定起日，應先獨立用既有 live_reference CLI 的 `--start`，驗完 identity 再交夜間鏈；不要改既有每日證據。

有界測試／隔離操作可覆寫 `LIVE_REFERENCE_CHECKOUT`、`LIVE_REFERENCE_PYTHON`、`LIVE_REFERENCE_ROOT`、`LIVE_REFERENCE_PRICES`、`LIVE_REFERENCE_LOG`、`LIVE_REFERENCE_LOCK`、`LIVE_REFERENCE_REPOSITORY`、`LIVE_REFERENCE_WORKTREE`、`LIVE_REFERENCE_PUBLISH`、`LIVE_REFERENCE_DRY_OUTPUT`；正式操作維持同一把全域鎖，不可為避開鎖而另開 namespace。

## Windows 包裝與建議排程（未註冊）

Windows 包裝仿 [PIT ledger](pit-ledger-task.md)，先查 `\MarketMamba_DataFetch`：**只在 DataFetch 正在執行時跳過**（記 SKIP、exit 75），避免讀到寫到一半的檔案。上次抓取失敗或時間較舊時只記 WARN，仍照常執行補跑，因為每個交易日的資料是否齊全，由 live_reference 的來源層級 gate 逐日判斷。這是協調者在 2026-11-29 修改的：原本 6 小時新鮮度的限制，會讓 08:00、登入時、每小時這幾個補跑觸發全部失效。通過檢查後才進入 Ubuntu-24.04，以主 checkout、pilot09 venv、`CUDA_VISIBLE_DEVICES=''` 執行 bash。根目錄改用穩定的 symlink `.artifacts/live-reference/current`。

建議由協調者另行核准並設定獨立 task `MarketMamba_LiveReference`：

1. 事件觸發：TaskScheduler Operational EventID 102、TaskName=`\MarketMamba_DataFetch`，可延遲2分鐘。102只代表完成，成功仍由包裝內 guard 確認。
2. 另加每日08:00及使用者登入時觸發；`StartWhenAvailable`；互動登入帳號；不喚醒電腦（WakeToRun=false）。
3. 多重實例 `IgnoreNew`；另有 bash flock 保護手動與排程競爭。不設任意訓練／推論時間上限。
4. 失敗每1小時重試，重試窗口涵蓋當日（例如24次）；當次成功 exit 0 後停止失敗重試。下一次 DataFetch 成功事件或翌日仍會觸發。BLOCKED exit 2 即使已發布狀態也保持重試資格；DataFetch 過期時不越過 guard，等待下一個成功事件。這不建立任何自動任務。
5. Action 是已審查的 PowerShell wrapper 絕對路徑，可由協調者複製到既有 `D:\Desktop\work\ProjectForMe\MarketMamba-ops\live_reference_nightly.ps1`；設 `-NoProfile -File`，正式模式不傳 DryRun。驗收前先傳 `-DryRun`。

Windows fallback log 為 `D:\Desktop\work\ProjectForMe\MarketMamba-ops\live_reference_nightly.log`；wrapper 亦將 SKIP／起訖以 stdin 寫入上述 WSL nightly.log，避免將訊息插入 shell 程式。WSL 不可用時保留 Windows fallback 並記錄失敗。此環境沒有 PowerShell／Windows Task Scheduler，不能宣稱 guard 已在 Windows 實機驗收，也未刷新任何 scheduler observed_at。

## 原子發布與復原

每輪先在私有 root 的臨時 staging 建完整包，驗 schema、必要檔案、欄長、每日150,000 bytes、top30及檔案白名單；任何 run／paper／publish／驗證錯誤皆不進入 release。只有 run exit 2 且 CLI JSON 的日期／BLOCKED 與 durable result.json 完全吻合，才當作可發布的 BLOCKED 日。BLOCKED daily 空陣列，status 帶受限原因碼；latest 仍是最後成功日，網頁須優先讀 status，不能拿舊排名當今日通過。

首次啟用前，協調者需依 `/home/frank/projects/MarketMamba/knowledge/GOVERNANCE.md`，在 Worktree Register 記錄專用worktree的purpose、branch、base（orphan）、owner／task、建立時間、authority、artifact dependency及safe-removal條件；本次未建立正式worktree。

新專用 worktree 沒有本機 live-results 分支時，先 detach 建 worktree 再 switch --orphan；首次 commit 沒有 source 歷史。既有分支只可含公開檔案歷史，且必須 clean、同一 Git repository、分支名稱正確。rsync --delete 同步整包但排除 .git；只有 staged diff 非空才 commit，訊息含最新嘗試訊號日。無變更仍嘗試 push，因為前次可能已 commit 但 push 失敗。

push 失敗會保留本機 commit 與 exit 非0；恢復連線／權限後重跑，無新資料也會重推。**不 force-push、不自動改寫歷史、不自動拉取／合併遠端**。遠端已存在不相容歷史或 non-fast-forward 時，協調者先查明差異與 authority 再決定。

若 rsync／stage／commit 中斷造成 dirty 專用 worktree，下輪 STOP；先 inventory、保存差異並比對來源包及 HEAD，再由協調者修復，禁止直接 reset／清空以掩蓋問題。不可用舊成功狀態掩蓋中途錯誤；只有完整的新包才會推送。staging 在正常退出／失敗時清除；SIGKILL 遺留目錄須先確認無執行中程序及 manifest reference 才清理。log 尚未自動輪替，保留稽核證據並另行規劃容量。

## 停用

尚未啟用時無需操作。日後若已註冊，協調者只停用獨立 `MarketMamba_LiveReference` task，或從 action 暫時改用 DryRun；不更改或停止 DataFetch／PIT ledger。移除本工具不等於刪除 live-results 歷史或私有 artifacts。不要新增 wakeup、通知或其他 recurring jobs。

## 已註冊（2026-11-29 06:3x Asia/Taipei，協調者依 Human「剩下的就交給你了」授權）

- Windows 排程 `\MarketMamba_LiveReference`，註冊腳本是 [register_live_reference_task.ps1](register_live_reference_task.ps1)，包裝腳本另存一份在 `D:\Desktop\work\ProjectForMe\MarketMamba-ops\live_reference_nightly.ps1`。
- 觸發條件：
  - `\MarketMamba_DataFetch` 完成時（EventID 102），延遲 5 分鐘；
  - 每天 08:00 起每小時一次；
  - 使用者登入後 10 分鐘。
- 執行設定：StartWhenAvailable、IgnoreNew（不重疊執行）、時間上限 2 小時、不喚醒電腦。
- 首次手動觸發 exit 0，沒有新資料時約 20 秒結束。`live-results` 分支首次推送是 `5a6793d`。
- 公開網址：`https://raw.githubusercontent.com/FrankChen0930/MarketMamba/live-results/data/reference/{status,latest}.json`
- 停用：`Disable-ScheduledTask -TaskName MarketMamba_LiveReference`；移除：`Unregister-ScheduledTask -TaskName MarketMamba_LiveReference -Confirm:$false`。這兩個指令都不影響 DataFetch 與 PIT ledger。

## Discord 失敗通知（2026-11-29）

- 程式是 `tools/live_reference_notify.py`。每晚的腳本會在任一步失敗時，以及每次結束時呼叫它；dry-run 不發送通知。
- 設定檔放在本機 `~/.config/marketmamba/discord.env`（WSL Ubuntu-24.04 內，權限 600），**不進 git**。擇一設定：
  - `DISCORD_WEBHOOK_URL=...`
  - `DISCORD_BOT_TOKEN=...` 加上 `DISCORD_CHANNEL_ID=...`
- 沒有設定檔時不發送，只在 log 記 `NO_CONFIG`。
- 通知種類：
  - 步驟失敗：`fail:<step>:<日期>`；
  - 參考線狀態 BLOCKED：`blocked:<日期>`；
  - 應已產出的交易日訊號尚未產生：`stale:<交易日>`。以台北時間 23:30 作為當日資料就緒的時點，並排除週末與官方休市日。
- 同一個 key 只發一次，紀錄在 `<root>/notify_sent.json`，所以每小時的補跑不會重複洗版。
- 發送測試：`PYTHONPATH=.:V6 python -m tools.live_reference_notify --test`。
