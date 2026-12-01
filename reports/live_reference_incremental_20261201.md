# 參考線增量重建工程候選（2026-12-01）

這次修的是「每天多一天資料，卻把整份歷史重新做一遍」的問題。新流程先查每一股的舊資料有沒有變；沒變就保留已封存的舊列，只接上新日期，除權息改寫歷史則整股重算，全域歷史改變則全量重算。遞迴指標仍保留完整價格區段，沒有用有限 lookback 近似。**目前是分支內工程候選，不能把抽樣一致性或單股速度當成全市場每晚 ≤15 分鐘的驗收。**

`REFERENCE_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。無訓練、GPU、取得資料、排程、production、push／merge／deploy，也沒有讀盲區。Human 本輪禁止 commit，patch 留在指派 worktree。

## 範圍、身份與既有結構

- Base：`8175b1e069f9cd638aae23ee9a4d787cc0acfa31`，detached builder；啟動時工作樹 clean。
- Worktree：`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx3gmubz-39d1b8/builder_live_incremental`。
- Runtime：`/home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python`，Python 3.12.3／NumPy 2.5.4／pandas 3.1.1／PyArrow 26.0.1，CPU，`PYTHONPATH=.:V6`，`CUDA_VISIBLE_DEVICES=''`。
- 正式來源 realpath：`/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6`，唯讀；不搬資料、不改正式 Data。實驗只讀 COMPLETE baseline 的 source-snapshot；不設定或搬動 MARKETMAMBA_DATA_ROOT，既有 `/tmp/marketmamba-live-reference-runtime` 不變。
- GENERATED 私有工程產物唯一 root：`/home/frank/projects/MarketMamba/.artifacts/live-reference/incremental-dev-20261201/`。既有 `current/` 不適合承載測試，因其內容定址目錄不可變且夜間流程正在執行；沿用 `.artifacts/live-reference/` namespace，不新建 top-level／backup／experiment tree，worktree 沒有 `.artifacts`。
- 新 helper `tools/live_reference_incremental.py` 隔離來源比較、基底證明與保留欄位計算；沿用既有 train 的 snapshot／axes／批次／matrix 封存及 live 的 exclusive lock，避免把新語義塞入原凍結數值函式。原 `replay_base`、`materialize_base`、numeric quarantine、PIT aligner、B190 builder 均不修改。

## 決策與安全邊界

1. 只有已有 `matrix_complete.json` 且 `status=COMPLETE`、sources／payload hashes／必要 axes／原數值 implementation 均可驗證的版本可作基底；不讀 partial matrix。優先最新 COMPLETE inference cache，沒有則用 reference model 指定的訓練矩陣；不相容時明確記全量原因。
2. source-snapshot 逐檔先驗 SHA；相同檔案直接證明相同。變更檔案在前版 raw calendar 最後一天以前，逐股比較完整列、順序、schema、dtype、null 與數值 bytes，包含 signed zero。`Date/date/Week` 都支援；無日期欄則保守比較全表。所有逐股來源都納入，非只有價格／市值；全域來源依明確角色判定，供應商增加 stock_id 欄也不能誤判逐股；未知來源保守全域失效。全域歷史異動使所有股重算。
3. 股票來源歷史變動只使該股完整重算；新 code 也不重用 prefix。**production cohort 仍由原 prepare_axes 的凍結 Step3 membership 決定，不因此准入新股票。** 合成新上市情境只證明新 member 有資料時不偷用不存在的 prefix。
4. `required_from` 只略過不相交的價格區段，保留完整相交區段，因 RSI／ATR／KD 的 EWM 與 OBV／rolling 浮點狀態不能由固定 60 日近似。保留欄位 builder 使用原 feature_engineer 的原 helpers／原順序，略過凍結 48 欄已排除的財報及 targets，也不在每個價格區段重複切片這些未使用來源；來源 SHA、歷史比較與初始日期驗證仍全數執行，Market_Cap_Log 仍交原 PIT aligner；重算股／全量也完整計算其全部保留歷史。
5. 原 macro helper 的「整段是否全為預設值」fallback 具有非因果的分支選擇風險；即使來源舊列相同，新尾列仍可能改變舊特徵。因此重用前額外比較相交區段實際計算的舊 prefix（47 欄，Market_Cap_Log 由已驗相同的市值／日曆及 PIT aligner 決定），不一致就將該股改全量，日誌記 `NONCAUSAL_HELPER_PREFIX_CHANGED`。沒有 Retail_Hold_Ratio 的不確定 holdings fallback 保守全量。
6. 新 cache identity 納入來源、reference sources 與 implementation hashes，不混入原版 partial batches。不可變 `incremental_plan.json` 綁來源／基底／實作／原因；plan 另綁當次 axes／raw calendar／codes／membership；新快照壞 seal 直接 STOP，不能降級成全量 fallback；快照完成後立即核對完整來源集合與 namespace 的預期 SHA，來源競態在 axes／matrix 封存前拒絕，缺檔也不能被漏過。每批 marker 綁 plan SHA、source SHA、payload SHA 與 begin／股票分組，部分 parquet 不是輸入。完成前 local fsync、atomic replace，再封存 marker。原版與前版不改寫。
7. matrix_complete 另外封存 replay_complete 與 incremental_plan；matrix 消費每批時重驗 plan identity。完成 cache 再次使用前驗 sealed files；exclusive lock 包含完整 snapshot → axes → plan → replay → matrix 流程。
8. snapshot、axes、plan、replay、matrix 與總耗時會進 nightly 的原 stdout log；plan 記全量／尾端股數及原因，批次計入耗時與總 replay 估時，超過 900 秒顯示 `OVER_15_MIN`／`OVER_15_MIN_RISK`。估時是監測，不能放寬 gate 或強行採用 partial。

## 驗證

先建立會失敗的測試再實作；source race 亦先重現兩個失敗反例，再修正為 axes 前 STOP。最終只跑相關 tests：

`PYTHONPATH=.:V6 CUDA_VISIBLE_DEVICES='' /home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python -m pytest -q tests/test_live_reference*.py --disable-warnings`

**100 passed，439 warnings，48.06 秒，exit 0**。warnings 來自既有 V6 helper 的 pandas deprecation；本輪不修改其原碼。

- 合成四情境：新增一日、單股除權息歷史改寫、新上市 member、全域來源歷史改寫；全日期 keys／48 欄 float32／190 欄 uint32 bytes 差異 0，含完整合成池的 market aggregates。
- 另測市值／借券／持股歷史修訂隔離、signed zero、無日期來源、macro fallback 尾列改變舊輸出、global feed 帶 stock_id 也不得誤判逐股、unknown source 保守全域、calendar／implementation／partition mismatch、缺 COMPLETE／prefix、壞 snapshot／batch、partial 覆寫、同 identity resume、current_matrix 只選 COMPLETE、快照 rewrite／disappear 在 axes 前拒絕。
- 最初所有對指定 cache 的操作只檢查 marker；`PENDING matrix_complete; no partial baseline read`／exit 75 有保存。**2026-12-01 01:10:29+08:00** 首次實際觀測到 `inference-data-83fe04ed92d690621611/matrix_complete.json` 後才讀取並驗全部 seal；這是 artifact 完成觀測，不刷新 Scheduler／production observation。

### 最終真實證據

所有下列檔案都在主 checkout 絕對 root：`/home/frank/projects/MarketMamba/.artifacts/live-reference/incremental-dev-20261201/`。最終程式 identity 對應 `retained_context_`；前期預演及失敗紀錄保留，沒有改寫既有 cache。

| 檢查 | 實際結果 | Artifact |
| --- | --- | --- |
| 指定 COMPLETE 基底＋原 helper 全新重建 | 1101／2330／3130／9962，20,780 列，48／190 欄位元差異 0。增量 5.226 秒、原完整 14.096 秒、B190 成對 0.635 秒。 | `retained_context_real_audit.json`、paired npy＋keys |
| 原生 plan／worker／resume | full 0／tail 4；批次與 sealed 基底全列差異 0，同 identity resume 0 秒。此 worker-only 目錄沒有 matrix admission。 | `retained_context_controller-smoke.json` |
| 真實兩 vintage：F3d → 指定新版本 | 同 4 股／20,780 列，48／190 差異 0。每股實際偵測 `holdings:STOCK_HISTORY_CHANGED` 與 `macro:GLOBAL_HISTORY_CHANGED`，full 4／tail 0；完整保留欄位重建 10.095 秒。 | `retained_context_vintage_transition_audit.json` |
| 指定基底 32 股實際批次 | 150,274 列×48，與已封存原完整 raw batches 的位元差異 0；prefix 0.253 秒、source read 8.994 秒、rebuild 14.316 秒，worker-equivalent 23.564 秒。 | `retained_context_batch32_audit.json` |
| 實際 train.matrix 封存 | 20,780×190 差異 0；714 個 label NaN 保持 NaN，labels bytes 與原 sealed vector 相同。未完成 replay 先拒絕；完成後 18 個檔案 seal 包含 incremental_plan／replay_complete，逐檔 SHA 通過；重驗不改 matrix marker。matrix 67.291 秒。 | `matrix-seal-smoke.json`、`matrix-seal-smoke/matrix_complete.json` |

指定基底的新增日實驗把其 penultimate session 前的封存 raw prefix 當作前一晚，接上最後一個真實交易日；沒有捏造價格。這一組是同 vintage 模擬。另有上表 F3d → 新版本的**真實跨 vintage** 檢查，實際驗到歷史修訂及全域失效，不把同 vintage 模擬冒稱舊採集版本。

32 股單次 worker-equivalent 對 61 批／4 workers 的 raw replay 估計為 **359.348 秒**，**未含 snapshot／axes／plan／全 cohort matrix，也未隔離既有 nightly 與 filesystem cache 的影響**。這不是全流程 ≤15 分鐘的實測／SLA。實測 67.291 秒的 matrix 僅 4 股，雖月營收使用完整 frozen events，不能當成全市場 matrix 耗時。

只抽樣的原因：原完整 CPU replay 已實測約 2.5 小時，超過本輪 120 分鐘；另開完整 cohort 原 replay 亦會競爭既有 nightly 資源。全 cohort cross-sectional aggregates 沒有新跑一次全量數值比對；四股 B190 是同一抽樣 universe，合成 B190 則涵蓋完整合成池。所有比對使用完整有效 keys，不以交集裁掉失敗列。

前期 F3d 預演有單股 2330 5,384×48 差異 0，以及四股 20,620 列全 48／190 差異 0，另有 32 股 153,500 列 raw48 差異 0；它們保留各自 source/config/hash，不取代以上指定版本最終證據。稽核工具曾將 `assemble()` 的 `DIAGNOSTIC_ONLY` 誤期待為 `OK`，該次 exit 1 未列通過；修正為原 build_matrix API 比較全列後才封存 PASS，失敗 script／log／中斷 log 均保留。早期未 commit helper 的前一版也以匹配 audit SHA 的 source snapshot 保留，不修改歷史 artifact。

最後另以獨立載入 npy 重算 bit differences、驗 artifact SHA／source identity，結果記 `independent-array-check.json`／`final_checks.json`；交接 `handoff.patch` 只含九個任務檔案。

## Leakage 與 knowledge impact

只改工程計算及 cache reuse；保留 current-vintage／coverage calendar／還原價代理／source publication 與 lifecycle 既有限制。沒有把歷史修訂當 PIT 證據、沒有更動 label horizon／split／purge／maturity／threshold、沒有重選模型或評估窗口。未知值仍依原 materializer／gate 語義處理，不增加可交易性假設；測試不等於 strict execution readiness。

Knowledge gate：cache correctness gate／branch-local implementation 導航／active next action 改變，需更新 Current_State、Authority_Map 與 Data domain；production authority／active runtime／scheduler observation 不變，machine authority-map 不 repin，runtime observed_at 不刷新。治理 checker 只作結構檢查，不替代數值證明。

### Leakage audit 逐項判定

下表是工程自查；沒有因本表另跑非本任務的 P4／訓練測試。

| 項目 | 實際判定／界線 |
| --- | --- |
| 1 可知時間 | 使用 source-snapshot／cutoff，不改原 PIT aligner；來源 publication／strict PIT 仍 UNKNOWN，嚴格可交易宣稱 STOP。 |
| 2 horizon／purge | N/A：未訓練、未改 label／split／purge／maturity；原 helper hashes 未變。 |
| 3 未成熟 NaN | N/A：增量 raw replay 不消費 labels，materializer 原 dummy NaN labels 不作報酬；沒有以 0 代替未知標籤。 |
| 4 scaler | N/A：沒有新 fit／rank-gauss／scaler；比較原 raw48／B190。 |
| 5 跨股時點 | 四合成情境全日期、全池 B190 位元差異 0；真實四股共用日曆／股票集合，不能冒稱全 cohort 市場聚合實跑。 |
| 6 universe | 凍結 cohort 不變，新 member 測試不准入 production；delisting／lifecycle／survivorship 證據仍 UNKNOWN。 |
| 7 還原價／市值 | FinMind 歷史改寫測試只失效該股；市值修改亦測逐股失效。未換來源、未把 current-vintage 市值升格 PIT。 |
| 8 common_rows | 直接核對完整有效 keys，不取兩路交集裁掉失敗列；F3d 預演 20,620 列、指定版本 20,780 列×48／190 位元差異 0，output keys 與 hashes 封存。 |
| 9 seed ranking | N/A：未產生／修改三 seed scores、排名或模型；原 deterministic tie-break 不變。 |
| 10 凍結／曝光 | 不改凍結 spec、hypothesis、seeds、family／Holm 或 threshold；沒有新投資績效結論。 |
| 11 獨立性 | builder 同 session 自查，未派其他 agents，獨立 reviewer／Human acceptance 尚未執行。 |
| 12 壞形狀 | 新上市短歷史、session gap、無效 OHLC、缺列、signed zero、無日期來源、錯 calendar／implementation／stock partition、partial／損壞檔都測；相關既有 nonfinite／空支援 gate 亦在 100 項回歸內。GPU／全市場推論未驗證。 |

輸出紀律偏差：最初一組偵察 shell 的 head 只套到最後讀檔；其後改用整組 `{ ...; } 2>&1 | head -c 3000`，不列完整 diff／陣列。這項偏差不作為數值驗證證據。

### 治理與交接驗證

最終 `check_knowledge_impact.py` exit 0／WARNING：canonical knowledge 更新使 `knowledge/GOVERNANCE.md` 需人工 review；已確認本輪沒有更動治理規則／門檻／authority hierarchy，不需改該穩定契約，相關 Current_State／Authority_Map／Data 已同 change 更新，沒有以 acknowledgment 略過 FAIL。

`knowledge_health.py --ci` exit 0／WARNING；Project Map、Agent Guides、Domains、Runtime Freshness、Generated Index PASS，Governance／Authority Drift／Legacy Docs WARNING。Project Map broken links 0；未 repin authority 或刷新 Scheduler 以消除警告。最後 syntax、diff／SHA／獨立 npy 比對及工作樹清單以 `final_checks.json` 為準。

## 固定交接

- Completed：安全增量工程候選、100 項相關 tests、指定 COMPLETE cache 的真實四股 48／190 比對、真實跨 vintage 修訂、32 股 batch 與實際 sampled matrix seal；完成不是 Human acceptance。
- Changed：`tools/live_reference.py`、`tools/live_reference_train.py`、`tools/live_reference_incremental.py`、`tests/test_live_reference_incremental.py`、`docs/operations/live-reference-nightly.md`、本報告、`knowledge/00_Project_Map/Current_State.md`、`knowledge/00_Project_Map/Authority_Map.md`、`knowledge/01_Domains/Data.md`。
- Decisions：逐股歷史精確比較、修訂整股／全域失效、完整相交遞迴 context、原 retained helpers、prefix 實際核對、source race 在 seal 前 STOP；不改凍結 spec／cohort／門檻。
- Evidence：上述主 checkout root 的 audits／paired npy／keys／完整 logs／`final_checks.json`／`handoff.patch`；`GENERATED / ENGINEERING_ONLY / NOT_ACCEPTED`。
- Remaining：完整市場 end-to-end ≤15 分鐘實測、獨立 reviewer、Human acceptance；未做全 cohort 新完整重建及 B190 比對。
- Blockers：N/A；指定 cache 已 COMPLETE 且完成核對。strict PIT／lifecycle／execution 既有 UNKNOWN／STOP 不因此解除。
- Next recommended action：獨立審查 patch／machine artifacts，再依另行授權整合及觀測完整 nightly；本輪不執行部署或排程動作。
- Project memory updated：Current_State、Data domain。
- Authority map updated：branch-local 工程導航／界線；不 repin machine authority-map，不刷新 Scheduler observation。
- Git status：啟動 clean；現在九個指定檔案 unstaged／untracked，staged 空；dirty patch 是 Human no-commit 指示的預期交付，無 worktree `.artifacts`。
- Commit：未執行（Human 禁止）。Push：未執行。Merge／deploy／排程：未執行。
- Worktree：沿用指派 detached `builder_live_incremental@8175b1e`，未新增／刪除；完整路徑見前文。
- Runtime/environment：上述 WSL CPU Python／package identity，MARKETMAMBA_DATA_ROOT 未設定；只讀已 COMPLETE snapshot／sealed vectors，所有產物在指定主 checkout scratch，未動正式 Data／V6/models／盲區／既有 current 目錄。
