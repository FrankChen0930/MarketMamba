# F3：現行資料 B190 參考線、重訓與每日輸出

## F3b — 2026-11-29：日曆及模型驗收通過，每日鏈仍 BLOCKED

白話結論：**9/20 的日曆問題已解決，完整 B190、六模型與 F3(a)(b)(c)均通過；每日補跑仍被原來源 gate 擋住，沒有成功日或 latest.json。** 11/2 首日已有四類來源缺股票列，11/27 亦缺列及合格下一交易日；第二次執行會新增 BLOCKED 封存，未達「無新產出」驗收。不補零、不縮小股票池或放寬 gate。本工作包完成了日曆／模型工程修正與失敗驗證，**未完成每日 OK 驗收，不是 Human acceptance**。

- 本輪 Human 指派為 `EXECUTE_APPROVED / builder_live_f3b`，detached `95ae67393b0f5ee3806582ed3cf7a8abc873cd87`；`RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。無 commit／push／merge、其他 agents、網路、資料取得、GPU、排程或部署。
- 工作樹：`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx0qxz0g-906fbf/builder_live_f3b`。沿用既有 `.artifacts/live-reference/` 結構，本輪獨立 namespace 為工作樹內 `f3b-20261129-builder/`，models／daily／public 與舊 F3 隔離。新日曆改變矩陣及標籤 identity，舊 attempt 不可覆寫或直接充作新 complete。
- 正式 Data 及第三步凍結 bundle 唯讀；來源／快照的 realpath、size、SHA 與凍結輸入 identity 記於新 attempt 的 `sources.json`。原始價格快照不刪列；`calendar_quarantine.parquet` 保存被隔離的完整兩列與原因。
- 規則：全來源當日價格股票數 ≥ 前 20 個**已接受交易日**股票數中位數的 50%；初始不足 20 日採既有 accepted 歷史，首個 observed 日作 warmup seed。不以星期或 TWII 決定交易日；TWII 是否有值另記 `calendar_lineage.parquet`。
- 凍結驗收：`2005-01-03～2026-09-11` 共 **7,922 曆日、5,334 個凍結交易日，extra=0、missing=0**。凍結 dates 檔 SHA 為 `b0632562242f107855770742762f15fa1f82b6d8e012dce8e4cfd1d68c641016`；不一致時 axes 階段先落差異報告並 STOP，不進矩陣。
- 全史 observed 5,385 日 → accepted **5,384 日**；保留 **23 個週末交易日**。唯一隔離日期 `2026-09-20`，股票 `5276／5878`，股票數 2、前 20 日中位數 1,945.5、門檻 972.75、TWII 無值；原因 `BELOW_HALF_PREVIOUS_20_ACCEPTED_MEDIAN`。不設單日特例。
- 已驗：最終新增與相關 reference／Step3 測試合計 **53 passed、80 個既有 pandas deprecation warnings**，未跑全套。涵蓋 h20／purge／rank sampling／W60／calendar origin。RED 包括缺少日曆實作、auto 冪等入口錯把零星最新日期視作新 session、來源換版沿用舊 proof，以及日期 ms／ns 的鍵比較；最後治理與完整性檢查見本節末段。
- 成本控制：F2 僅有28個全史 raw 批次可重用；首輪完成28批後主動中斷昂貴的剩餘全史 fallback（exit130），保留完成批次，改以完整 F3 的**凍結日前** raw 前綴補足。`f3_prefix_reuse.json` 逐一核對20檔來源 content identity、原matrix／replay seals、九個numeric helper hashes、凍結日前calendar完全相同；逐batch再驗marker／payload hash與membership鍵順序。只重用≤2026-09-11，9/20污染尾段絕不重用；新尾段與近21日仍獨立raw重播，完整segment暖身保留。ms／ns差異只統一日期表示，首失敗批106,395鍵的集合與順序原已完全相同；未放寬鍵比對。
- CPU Python 沿用 `/home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python`，`PYTHONPATH=.:V6`、`CUDA_VISIBLE_DEVICES=''`、`MARKETMAMBA_DATA_ROOT=/tmp/marketmamba-live-reference-runtime`，實際來源顯式傳入；BLAS／OMP 各 1 thread，LightGBM 固定配方 n_jobs=4。開工 `/mnt/d` 可用 127GB，後續 126GB，均 ≥60GB；不使用 Colab。
- 既有邊界：覆蓋日曆不是交易所認證；原 cohort 存活者偏誤、逐列還原價、publication／receipt／PIT／lifecycle 與 strict execution 未獲補證。沒有實際成交金額就維持 tradable=false。最新日缺 qualified 下一交易日時，現有 CLI 仍須 BLOCKED，不能以 weekday 猜測。

### F3b 重建、六模型與 F3(a)(b)(c)

- 新矩陣 **7,519,990×190**，17個檔案 identities 封存於 `matrix_complete.json`；raw與matrix日曆均 **5,384 sessions**，逐值相同。原F3是7,519,992列；兩列日曆污染被隔離，其他OHLCV numeric quarantine規則保留。矩陣階段實際exit0、445.7秒。
- 六個全新identity均使用suffix **`911af063f990`**：`b190-reference-2026-10-30-s{17,29,43}-911af063f990` 與 `b190-sanity-2025-12-01-s{17,29,43}-911af063f990`。每個fit實際500,000 samples／200 trees，參數、抽樣方式、feature order及seeds皆與F3相同；六fits合計240.5秒、exit0。

| 類別 | 合格訓練pool列數 | 最後signal | 標籤成熟邊界 | 三seed各eval列數 |
|---|---:|---|---|---:|
| reference | 5,157,969 | 2026-10-30 | source截至2026-11-27 | 347,328 |
| sanity／OOT | 4,718,893 | 2025-11-03 | t+20≤2025-12-01 | 347,328 |

- **(a) PASS**：11/2～11/27共20日、**38,439×190＝7,303,410 cells，190欄bitwise差異0**。另從raw獨立重播近21日 **40,360×48，差異0**，保留完整segment暖身與原rolling前綴。證據 `consistency.json`、`acceptance_columns.csv`、`recent_replay_complete.json`。
- **(b) PASS_MAGNITUDE_ONLY**：2026-01-02～10/30新有效198日，完整新均IC **0.1117413331**；新舊共同153日，新 **0.1044329865**、原B **0.0991560359**、配對差 **+0.0052769506**，未超過固定0.02。完整198日均值不可與原153日均值直接相減。原baseline CSV SHA已核；不做額外fits或依結果選seed。
- **(c) PASS（數值／W60，不是每日服務驗收）**：11/27 raw 1,941檔、cohort／有效matrix各1,910，cohort外31；W60合格 **1,687**、排除223。合格三seed分數全finite；全1,910列另作私有diagnostic，223個不合格列不公開。保存模型重載對固定1,000個eval rows的最大差 **0**。證據 `latest_coverage.json`、保存模型與private prediction arrays。
- OOT三seed的sample／target與舊F3皆相同，各500,000×190訓練輸入 **bitwise差異0**；權重檔僅seed29逐bytes相同，seed17／43不同，未歸因其原因，未切換deterministic參數或重挑fit。`oot_training_identity.json`記實測結果。這不等於跨fit bitwise保證；native重載round-trip仍為0差異。
- `supersession.json`把舊F3六identity記為 **SUPERSEDED（僅參考候選lineage）**，保留舊matrix／manifest／權重與原pointer，不改第三步或production authority。
- 首次acceptance exit1，是Date `ns`／`ms`使DataFrame dtype比對失敗；40,360個日期／股票鍵集合與順序均完全相同。新增 `session_keys_equal`只統一日期比較精度，改股號、少列或改順序仍STOP。重試exit0、113.3秒；沒有重訓。六models實際fit driver在修改前完整保存為 `model_training_driver_source.py`，SHA與六manifest記錄完全相同；驗收driver另記identity，沒有改寫完成的models。
- 成交金額缺欄時維持同一false／UNKNOWN原因，加入純效能快速返回；實際8,885,540列快照、16檔測量由 **1.270秒→0.109秒**，旗標完全相同，既有有／無實際金額測試通過。沒有以還原Close×Volume推算金額。

### F3b 真 CLI 與每日覆蓋：STOP

真命令為 `python -m tools.live_reference run --root <本worktree的.artifacts/live-reference> --start 2026-11-02 --as-of auto`，兩次均exit2。第一次61.5秒，在最早11/2停；第二次70.2秒，同樣停於11/2，新增1個BLOCKED封存並改寫1個當日失敗payload。`completed=[] / count=0`只代表沒有成功日，**不是無新產出**。主namespace只有11/2的BLOCKED，沒有state／latest；未跳過失敗日推進游標，無法實證多日成功排序或成功補跑冪等。

11/2缺inst30、margin28、securities108、daytrade119檔，四類缺列聯集142檔。為不越過主游標，另用attempt內 `latest-cli-audit/`（只讀同一組models／matrix，獨立daily／public／state）實跑11/27，85.1秒、exit2：缺inst29、margin24、securities90、daytrade122，聯集147，另有 **NEXT_EXCHANGE_SESSION_UNKNOWN**。隔離namespace同樣沒有state／latest。兩個公開day JSON皆空rows，沒有發布不合格分數。

以下為 `daily_coverage.csv` 的**私有診斷覆蓋**，不是20個成功補跑結果。四類缺列聯集已足以讓20日全數fail closed；未宣稱這涵蓋所有來源問題，其他gate只在實際兩個CLI日期完整觀測。金額schema無任何合格amount欄，因此篩選通過數各日均0，UNKNOWN金額沒有填成0。主補跑11/2的late=null，其餘主日期未執行；隔離11/27亦late=null。歷史19日以已觀測next session可判deadline已過，只記於診斷欄，**沒有把它當成成功payload的遲到旗標**；最新next session仍UNKNOWN。遲到與latest OK驗收未通過。

| 日期 | raw市場 | 有效matrix | W60 | 四來源缺列聯集 | 交易篩選通過 |
|---|---:|---:|---:|---:|---:|
| 11/02 | 1,940 | 1,909 | 1,684 | 142 | 0 |
| 11/03 | 1,949 | 1,918 | 1,686 | 136 | 0 |
| 11/04 | 1,963 | 1,932 | 1,688 | 134 | 0 |
| 11/05 | 1,961 | 1,929 | 1,686 | 130 | 0 |
| 11/06 | 1,954 | 1,923 | 1,691 | 129 | 0 |
| 11/09 | 1,964 | 1,933 | 1,691 | 132 | 0 |
| 11/10 | 1,947 | 1,916 | 1,691 | 137 | 0 |
| 11/11 | 1,950 | 1,919 | 1,693 | 139 | 0 |
| 11/12 | 1,946 | 1,915 | 1,687 | 133 | 0 |
| 11/13 | 1,954 | 1,923 | 1,684 | 130 | 0 |
| 11/16 | 1,955 | 1,924 | 1,686 | 121 | 0 |
| 11/17 | 1,945 | 1,914 | 1,684 | 128 | 0 |
| 11/18 | 1,949 | 1,918 | 1,686 | 124 | 0 |
| 11/19 | 1,954 | 1,923 | 1,685 | 119 | 0 |
| 11/20 | 1,962 | 1,931 | 1,687 | 120 | 0 |
| 11/23 | 1,953 | 1,922 | 1,687 | 124 | 0 |
| 11/24 | 1,969 | 1,938 | 1,689 | 139 | 0 |
| 11/25 | 1,945 | 1,914 | 1,688 | 138 | 0 |
| 11/26 | 1,959 | 1,928 | 1,687 | 144 | 0 |
| 11/27 | 1,941 | 1,910 | 1,687 | 147 | 0 |

需下一個有界工作包處理四類來源的完整鍵／可證明的absence語義及qualified下一交易日；不可把缺列自行當零、刪除缺列股票來改universe，或以weekday猜11/30。實際金額、PIT／lifecycle／逐列還原價及strict execution仍未獲證；不因IC或finite scores解除。`engineering_validation=COMPLETE`只指(a)(b)(c)，每日狀態仍STOP。

### F3b 變更與交接檢查

指定變更：`tools/live_reference_calendar.py`、`tools/live_reference_train.py`、`tools/live_reference.py`、`tests/test_live_reference_calendar.py`、本報告、`tasks/decision-live-reference-20261128.md`、`knowledge/00_Project_Map/Current_State.md`、`knowledge/00_Project_Map/Authority_Map.md`、`knowledge/01_Domains/Data.md`；另有本worktree內私有GENERATED artifacts。初始clean，依指示不stage／commit／push，最後保留dirty patch與完整產物，不可直接移除worktree。

Knowledge-impact gate：semantics／新generated artifacts／major blocker為YES，已更新上述三份knowledge；GOVERNANCE政策本身不變，僅人工覆核其artifact／worktree／authority邊界，不repin machine authority-map。完整性、health、patch及最後git status的實測結果於本輪私有 `handoff_manifest.json` 記錄；完成不是Human acceptance。

終局檢查：內容完整性 **476次hash核對PASS**，另 **22次lineage／acceptance／supersession連結hash核對PASS**；20來源的原檔與snapshot內容一致，新舊矩陣／批次與新舊六模型保留，六組實際500,000樣本的成熟邊界違規均0。Knowledge health `--ci --json` **exit0、0 FAIL、5 PASS／3 WARNING components**；WARNING為Governance、Authority Drift、Legacy Docs，未自動repin或修無關legacy文件。最後 `/mnt/d` **119GB可用**，未觸及60GB停線。Source patch保存在本attempt的 `handoff.patch`，不含Data／模型權重；交接仍為7 modified＋2 untracked、未stage／commit／push，不宣稱clean或Human接受。

### 以下為原 F3 歷史紀錄

白話結論：**gate 已修、完整 B190 與六個固定模型已完成，最近20日190欄逐位元0差異，時間外IC量級也通過；但最新每日輸出仍必須 BLOCKED。** 原價格在2026-09-20（週日）有2列，進入 observed calendar 後，原W60規則讓最新1,910檔全部不合格。沒有刪正式資料、猜日曆、放寬W60或公開不合格分數。本工作包是有明確阻擋的部分完成，不是每日鏈READY或Human acceptance。

狀態：`RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。本報告不改寫 F2／第三步歷史 artifacts；11/29 Human 決定取代參考模型與執行時點，沒有 supersede 第三步凍結研究規格或 production authority。

## 範圍與身分

- 指派工作樹：`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx0lwri3-da514e/builder_live_f3`；detached HEAD `51ddaa5f8237b210ca60d1da6b42bc9bf4ffa354`，開工 clean。禁止 commit／push，交接保留指定 dirty patch。
- 依據：[決定含 11/29 補充](../tasks/decision-live-reference-20261128.md)、[原規劃](../tasks/plan-live-reference-20261128.md)、[F2 報告](live_reference_f2_20261128.md)、第三步 `bundle-72/bundle.json`、`tools/step3.py`、`step3_runner.py`、原 helper 與 c0plus。
- 沿用現有 `tools/`、`tests/`、`reports/`、knowledge 導航與 `.artifacts/live-reference/`，不另建報告樹。新 `f3-20261129-builder/` 是有獨立資料版本 identity 的 GENERATED attempt，F2 是不同工作包且不完整，不能覆寫或冒用其 complete 狀態。新 `models/<model_id>/`、`daily/<date>/`、`public/` 是本工作包明示要求的產物責任邊界。
- 私有產物根：`/home/frank/projects/MarketMamba/.artifacts/live-reference/`；本次資料／檢查在 `f3-20261129-builder/`。正式 `Data/processed_v6` 僅唯讀，逐檔 realpath／size／SHA 在 `sources.json`；固定複本位於該 attempt 的 `source-snapshot/`。檔案身份與數值結果只存在私有 artifacts，不公開逐列特徵／營收／TEJ 欄。
- Runtime：WSL Linux，本機 CPU；`/home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python`，`CUDA_VISIBLE_DEVICES=''`；`MARKETMAMBA_DATA_ROOT=/tmp/marketmamba-live-reference-runtime` 為 helper 初始化環境，實際來源顯式傳入。worktree `Data` 為普通目錄，與主 checkout 的 Windows processed_v6 realpath 不混同。
- 開工 `/mnt/d` 可用 134GB，後續觀測 133GB，均 ≥60GB。沒有網路、取得資料、GPU、blind、付費資源、正式權重、排程、Windows 工作、production、wakeup、recurring job、其他 agents、git commit／push／merge 或部署。

## 每條 gate 的依據

[adapter](../tools/live_reference_features.py) 的 `source_gate` 是參考數值 gate；`source_reasons(..., calendar=...)` 與 CLI 都走此路。沒有 calendar 的舊介面只保留 F2 原始日期 inventory 診斷，不能作 lagus 推論准入。

| 來源／輸出 | gate 與實作依據 |
|---|---|
| 價格 | 保留 t 的 OHLCV finite／指定股票覆蓋；實際重播仍走 `assess_prices` 的 OHLC quarantine，未改門檻。 |
| 法人 | t 有列、Foreign_Buy／Sell／Net、Investment_Trust_Net、Dealer_Net 有限；指定股票須有列，沿用 F2。 |
| 融資融券 | t 有列、六個原 payload 有限，指定股票覆蓋，沿用 F2。 |
| 借券 | t Securities_Lending 有限及股票覆蓋，沿用 F2；不自行把其名稱認證成期末餘額。 |
| 市值 | t market_value 有限及股票覆蓋，沿用 F2；實作仍用原 PIT alignment。 |
| 當沖 | t Day_Trade_Volume 有限及股票覆蓋，沿用 F2。 |
| 外資持股 | t ForeignInvestmentSharesRatio 有限及股票覆蓋，沿用 F2。 |
| 台股 macro | t 的 TWII_Close 有限，沿用 F2。 |
| 美股／商品／匯率／Fear_Greed | 原 `_merge_macro` → 原 `lag_us_features`／c0plus `lagged`，t 使用前一 observed matrix session；第一 session 保留自身值。美國假日 NaN 的報酬、常數預設等完全由原 helper 決定，不另寫 ffill、假日日曆或預設值。六個原來源欄仍須在所需 session 以前有有限歷史，整段來源消失不可因預設常數通過。 |
| 期貨／選擇權 | t 的原期貨 long／short OI 與 options long_deal_volume 有限，沿用 F2 欄名與日期規則。 |
| 週頻集保 | 用原 `_merge_holdings(..., availability_flags=True)` 檢查 fillna(0) **之前**的可觀測性；僅在價格日可左合併的 Week 觀測，於每檔當前連續有效價格 segment ffill。不是公布日不會單獨 BLOCK；無任何可前填觀測仍 BLOCK。 |
| 月頻 TEJ 五欄 | 原 admitted_events、monthly_events、available_date 後首 session 生效與 as-of ffill；不要求每日公告。原 unit／comparability／暖身不足保留 NaN，由 LightGBM 原生處理，不改成零。來源更新若不符合 frozen admission 則停止，不自動替換。 |
| W60 | 原 `w60_eligible` 的 60 個連續 matrix session presence。與第三步一致，訓練取成熟且標籤有效列；W60 用於推論支援，不偷偷改原訓練抽樣口徑。 |
| 分數 | 三 seed 均須成功且分數 finite，才作每日 percentile rank 平均；同分以股票代碼升序決定名次。 |
| 遲到 | 必須知道下一交易日；台北下一 session 09:00 起屬遲到。不以 weekday 猜交易所假日；最新下一 session 缺證據則 BLOCKED，支援 `--next-sessions` 明示對照。 |
| 可交易篩選 | 前 20 個有效觀測日實際成交金額均值 ≥1,000 萬，t 的實際金額／成交股數 ≥10；缺任何必要證據旗標 false。現行 processed 價格沒有成交金額，不能用 adjusted Close×Volume 補。 |
| receipt／PIT／lifecycle／execution | 本次沒有新增合格 evidence，仍 UNKNOWN／STOP。數值參考的 OK 不等於嚴格交易准入。 |

下一交易日也已查現有 canonical W34 日曆：`research/v7/window34-calendar.json` 的 coverage 僅到 2026-10-22；其官方2026年休市原件只認證已列 closure，combined contract 明說不認證所有非列出日期與臨時休市。因此不能拿年度休市表直接把11/30升格為已核下一session；沒有網路補查或改日曆 authority。

F2 完整 byte oracle 已在新 `lagus-oracle/` 重新執行：**7,423,927×48** 的完整 `.npy` SHA 與 frozen shared X 完全相同，`EXACT_FULL_X`。原 lagus 腳本 provenance 未恢復；數值相同不能解除該限制。

## 成員、標籤與固定配方

`axes.json`：原 shared 成員截至 2026-09-11，固定研究代碼 1,952 個；保留此前原 member keys，之後只接同一 cohort 的當前價格觀測 keys，共新增 96,066 列、合計 7,519,993 個候選 keys。沒有新增研究代碼。重播時價格 quarantine 與 inner join 決定真正存在的 matrix 列，推論另外檢查連續 W60。這是研究 cohort 延伸，**不是**交易所 lifecycle universe 認證；新增上市但不在 frozen cohort 的代碼不納入。

最新 raw observed session：2026-11-27；t+20 成熟截止：2026-10-30。標籤用原 `h20_labels`，`close(t+20)/open(t+1)-1`，原連續 21 日有效價格要求不變。來源是現行 `prices_raw`；fetcher 的 yfinance `auto_adjust=True` 為優先，直接交易所／FinMind fallback 可能混合未還原價，逐列還原基準與公司行動完整性仍 UNKNOWN。本次沒有取得新來源或把既有價格混合問題說成已修復，模型 manifest 明列此限制；不得稱為認證過的還原收益或 verified trading evidence。

原 `sample_training` 先在完整訓練日計算 average-tie centered percentile rank，再依各 seed 17／29／43 抽樣最多 500,000 列。固定 LightGBM：200 棵、31 葉、learning_rate .05、min_child_samples 200、subsample .8／freq1、colsample_bytree .8、reg_lambda 10、n_jobs4。無 early stopping、調參、挑 seed。

reference 三模型使用截至當前最新日已成熟的全部標籤；sanity 三模型只使用 2025-12-01 當時已成熟的標籤，不把其後 20 日收益帶入。各 `models/<model_id>/manifest.json` 保存實際最後訊號日、sample／target hash、資料／矩陣／模型 identity、欄序、參數、套件版本、source commit 與未提交 driver identity。

## 驗收結果

實際結果如下，完整61批、SHA、原helper身份與complete markers均已核對；不是以預配置檔案存在判完成。

- (a) **PASS**：最近20日 **38,439×190＝7,303,410 cells，bitwise差異0**，190欄全部0。另從原始快照獨立重播最近21日（含首驗證日的lagus前一日），raw base48差異0；每個相交segment保留完整helper暖身。更早同版、已驗hash的raw前綴重用，以維持原rolling cumsum位元。月資料也重新admit／align；未用同一份B190直接自比。證據：`consistency.json`、`acceptance_columns.csv`、`recent_replay_complete.json`。
- (b) **PASS_MAGNITUDE_ONLY**：排程窗2026-01-02～10-30，完整日軸保留缺失IC，不記0；新舊共同 **153有效日**。新sanity平均IC **0.1044329865**，原B **0.0991560359**，同日平均差 **+0.0052769506**，絕對值未超過固定0.02，因此不觸發額外模型／特徵／標籤分解。153有效日僅至8/21；9/20污染同時影響跨該日的label完整性及其後W60，不能把有效日平均說成整段皆可評。未計算reference的in-sample IC，也未依結果改配方或選seed。證據：`sanity.json`、`sanity_daily_ic.csv`、已核原evaluation manifest的daily IC SHA。
- (c) **BLOCKED／未通過**：最新2026-11-27原價格1,941列，frozen cohort內1,910列，當日有效矩陣1,910列，外部cohort31列；當日quarantine差0，但 **W60排除1,910、合格0**。只作私有、不合格診斷的1,910列三seed分數皆finite；`latest_diagnostic_scores.parquet`全部標明w60不合格，沒有送進daily/public。保存模型以固定最後1,000個既存eval rows做load→predict round-trip，最大差0；這是序列化檢查，不是預測能力驗收。

完整矩陣 **7,519,992×190 float32**，比候選keys少1列，保留原價格quarantine。reference可用訓練列 **5,122,256**，最後signal **2026-10-30**；sanity **4,718,893**，最後signal **2025-11-03**，其label終點不晚於12/1。六模型均各抽 **500,000** 列、實際 **200 trees**，seeds17／29／43全保留。環境：Python3.12.3、NumPy2.5.4、Pandas3.1.1、LightGBM4.7.0、PyArrow26.0.1，CPU n_jobs4。模型id／SHA／sample／target／feature order／params見各模型manifest與`fit_complete.json`。

**日曆阻擋追因**：9/20原價格只有 **5276、5878** 兩個代碼，當日法人0列、融資融券0列、市值2列；它成為額外observed session，其他股票在這一格缺席，至最新日仍不足原60個連續session。最後有W60支援的日期為9/18。frozen shared本身另有23個週末session，不能藉「全刪週末」改寫舊研究口徑；既有forward日曆明定正向session名單，不從weekday猜。需要合格日曆／來源修復與新artifact identity，不能為9/20加單一排除特例，本輪亦不改formal Data或frozen bundle。

保留擬合當時`model_fit_driver_source.py`，因其後只修驗收CoW buffer／空支援呈現，供manifest的實際fit driver SHA重建。既有`fit_complete.json`的空陣列`latest_finite`是舊版`all()`的vacuous true，**不可作驗收**；最終`latest_coverage.json`強制rows>0，為`finite=false / BLOCKED`，模型指標也為BLOCKED。未改寫該既有擬合記錄或權重。

## 每日 CLI 與原子性

[每日 CLI](../tools/live_reference.py)：`PYTHONPATH=.:V6 <cpu-python> -m tools.live_reference run --as-of auto`；日期也可明示。初次預設從最新已完成日開始，可用 `--start` 指定初始補跑起點；後續根據 `state.json.last_success` 對所有未輸出完成日依序執行。auto 僅取 observed 價格日，當日須台北 14:00 後才視為已完成；沒有 receipt 認證，因此不冒稱此時間代表 DataFetch 成功。

資料來源 hash 不變時重用 sealed B190；來源改變時建立 content-addressed `inference-data-<identity>/`，沿用同 adapter、cohort 與 admitted TEJ 做完整 CPU 特徵重建，**不重新擬合模型**。目前需要完整重播，首次新 vintage 可能耗時較久；尚未實作低延遲增量服務。partial batch／缺 complete marker／hash 不合不能推論。來源在刷新中改變也會停止。

每日私有 `daily/<date>/result.json` 保存狀態、原因、分數、名次、lineage、model id、產生時間與 late；暫存目錄內 fsync，再 rename 提交整日。跨日期採 flock 排他。順序是私有整日 → 公開日期 JSON → latest → state；只有 OK 才推進 state，BLOCKED 停在該日。公開／state 中斷後從既存已完成私有日恢復，不重算或改原產生時間。BLOCKED 重試保留原 attempt，不覆寫歷史結果。多個路徑不能一次跨檔原子提交，所以狀態永遠最後寫，以可恢復次序處理。

公開 `public/<date>.json` 與 `latest.json` 使用固定 allowlist：日期、代碼、名稱、名次、百分位、tradable、model id、產生時間、late；不含 score、特徵、營收數字、TEJ 欄或私有 lineage。BLOCKED 日期只產生空投影，latest 保持最後成功日，CLI 回傳 exit 2，不能當成功；不推 git、不接網頁、不改排程。

## 檢查與交接

- RED：最初6個測試實際失敗後通過；非有限macro的JSON、已完成矩陣不覆寫、CLI空補跑不刷新來源也各做實際RED→GREEN。新增＋F2＋第三步相關測試目前 **43 passed / 43 deselected**，未跑全套（依指派交協調者）。涵蓋美國假日、週頻ffill、補跑順序、private/public/state中斷、孤兒暫存、遲到、公開allowlist、固定三seed與零支援拒絕。
- 真資料CLI `run --as-of auto`：**exit2 / BLOCKED / as_of=2026-11-27 / completed=[]**；保存`daily/2026-11-27/result.json`與空`public/2026-11-27.json`；無成功state、無latest公開檔，不偽造最後成功。OK路徑的真資料補跑未通過，僅合成測試證明實作契約。
- 首次驗收因Pandas CoW唯讀buffer停止，保留錯誤log；僅改驗證副本`copy=True`後重跑，差異0，最後exit2代表W60阻擋，沒有重訓或改資料。
- 終局：`py_compile` PASS；新增／相關 **43 passed / 43 deselected**；20來源複本及當前原檔、完整矩陣、六模型／sample／target SHA均核對；實際公開JSON為空allowlist投影、state與latest均不存在。knowledge-impact為WARNING，已人工更新六份導航；`knowledge_health.py --ci` exit0／WARNING，Project Map／Agent Guides／Domains／Runtime Freshness／Generated Index PASS，既有Governance／Authority Drift／Legacy Docs WARNING，沒有structural FAIL。`git diff --check` PASS，Data／V6/models無diff，staged0；依禁commit保留11個指定dirty/untracked paths。
- 獨立審查與 Human acceptance：未做，不由 builder 完成取代。

| Handoff欄位 | 終局 |
|---|---|
| Completed | gate修正、完整矩陣／六fits、獨立bitwise與OOT量級、CLI／tests；(c)及每日OK驗收未通過。 |
| Changed | tools/live_reference_features.py、tools/live_reference_train.py、tools/live_reference.py、tests/test_live_reference.py、本報告、Current_State／Authority_Map／Worktree_Register、Data／Features／Training導航。 |
| Decisions | 不移除9/20、不放寬W60、不推論可交易；零列不能以finite all()當通過；未挑seed／調參。 |
| Evidence | 上述實際數值、模型manifests、consistency／sanity／coverage、CLI／tests／hash logs。 |
| Remaining | 最新合格覆蓋／OK補跑、合格次日曆、實際金額來源、逐列還原價／PIT／lifecycle；獨立review與Human acceptance。 |
| Blockers | 9/20兩列導致最新W60=0；資料資格缺證據，strict STOP保留。 |
| Next recommended action | 協調者先核合格正向session及污染來源；另案以新資料／calendar identity重建受影響暖身、labels、W60及固定六模型，再驗F3(c)，不改原歷史artifacts。 |
| Project memory updated | YES，本地未提交導航；semantics／correctness gate／blocker改變。 |
| Authority map updated | YES，僅導航與界線；無machine repin、production或前瞻supersession。 |
| Git status | 起始clean；終局僅指定7 tracked modified＋4 untracked，staged0，依禁commit保留dirty。 |
| Commit／Push | 均未執行，merge／deploy亦未執行。 |
| Worktree | 本指派detached 51ddaa5，未新增／移除；patch與唯一artifacts保存前不可移除。 |
| Runtime/environment | 上述WSL本機CPU／既有venv，no GPU／network／acquisition／scheduler／agents；formal Data與V6/models未寫入。 |
