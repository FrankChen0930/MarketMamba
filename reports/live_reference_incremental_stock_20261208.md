# 個股來源修訂感知增量候選（2026-12-08）

每晚預估耗時：**以本輪「新增一週 holdings＋少量晚到 revenue」為主時，預估本機 20–35 分鐘；完整 nightly 尚未實測，不能作 SLA。首次整合仍因 implementation hash admission 全量一次，可能維持約 80–100 分鐘。** 深層價格改寫或大量未知來源仍可能接近 full 成本，不因估時放寬 correctness gate。

`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED / DEVELOPMENT_ENGINEERING_ONLY / REFERENCE_ONLY`。本輪演算法工程驗證通過；完成不等於 Human acceptance。

## 身份與先行唯讀診斷

- Worktree：`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mxekyzfv-9beace/builder_shadow_date_and_stock_incremental`；detached HEAD／base `f0b67fe1afa4ec38fcef1a1a554b7513d2f3b141`；起始 clean。未新增／移除 worktree。
- 唯讀舊 COMPLETE：`/home/frank/projects/MarketMamba/.artifacts/live-reference/current/inference-data-c789c440187dd8bccf1c/`，raw cutoff 2026-12-04，matrix 7,529,571×190。
- 唯讀新 COMPLETE：`/home/frank/projects/MarketMamba/.artifacts/live-reference/current/inference-data-b8df292d8ed0edd63f98/`，raw cutoff 2026-12-07，matrix 7,531,474×190。current 真實路徑為主 checkout `.artifacts/live-reference/f3d-20261129-builder/`；兩份 cache 未改寫／改標。
- 個股來源診斷在 B 實作前完成，先驗 COMPLETE 與來源 SHA-256。holdings 904,704→907,699 列，新增 2026-12-04 的 2,995 股兩個比率欄（Whale_Hold_Ratio、Retail_Hold_Ratio）；既有鍵 0 格變動、0 列刪除。這是晚到週資料，並非全歷史修訂。
- revenue 459,125→459,138 列，新增 2026-12-01 的 13 列；唯一共同鍵差異為 6164／2026-11-01／create_time，由空字串變成 `2026-11-04`。實際 old／new 值及所有新增欄位值在 `revenue-changed-cells.csv`；沒有因這是 metadata 而忽略它。這是 cache 間差異，未取得 fetch receipt，供應商內部原因 UNKNOWN。
- 完整原始診斷為主 checkout `/home/frank/projects/MarketMamba/.artifacts/live-reference/incremental-stock-dev-20261208/stock-source-diagnosis.json`、`holdings-changed-cells.csv`、`revenue-changed-cells.csv`；新 namespace 用來隔離本輪 oracle，不覆蓋既有 macro 工程產物或 current caches。分類 GENERATED、可由唯讀 cache 與版本化 helpers 重建，無 production authority。

## 實作決策

`stock_revision_start` 只在每股 Date／date／Week 軸為合法 datetime、唯一遞增、schema／dtype／欄序相同時，從新增／刪除鍵及逐欄 primitive bits 找最早修訂日。signed zero／NaN payload 不以 tolerance 吞掉；未知 schema、重排、重複日期、無法證明安全者仍 full。長表重複日期尚未新增維度認證，保守 full。

plan 使用舊 cutoff 以前最近 **20 個 observed sessions** 的第一日作 repair floor；本輪為 2026-11-09。最早修訂日早於 floor 時 full，否則記每股 `stock_required_from`。worker 依每股與 macro 修訂日的較早者分組，重播完整相交價格 segment，保留更早 sealed prefix。沒有以 K 日 lookback 截斷 EWM／KD／OBV 狀態；原實際 prefix byte guard、noncausal fallback full 與 matrix materializer 保留。

本輪 plan：**1 full／1,951 tail／repair**；其中 1,939 股個股修訂日 12/4、11 股 12/1，另有僅受 macro／append 影響的 reusable 股。macro 全域下界為 12/4。唯一 full 是 6164 的 11/1 revenue metadata 修訂。原流程 1,951 full／1 tail 的約 98 分鐘是 Human 提供的 runtime evidence；本輪不將演算法 oracle 耗時冒充整個 nightly。

plan identity 綁 per-stock boundary；resume 只在相同 sources／plan／implementation／batch identity 下重用。**舊 adapter implementation hash gate 未放寬**，離線直接演算法 oracle 不證明舊 cache 可以成為新版正式 baseline，也不改 production authority。

## 驗證與限制

最終 `validation.json` **PASS，程序 exit 0**；整輪 **970.57秒／16.18分鐘**（含來源診斷、額外50股完整oracle）。使用既有 `tools/live_reference_macro_validation.py --stock-repair`，三個 CPU workers，驗兩份 COMPLETE 的 sources／payload／numeric implementation seals；61 批完整市場重播，固定等距抽樣 50 股額外跑原始完整 builder。全部 raw48 組回同一市場鍵軸，套原 lagus，再驗全市場 base48、最近20日及50股全部190欄。任何非零直接 STOP。

合成測試涵蓋真週頻晚到／最近一週修訂／深層改寫／深層價格調整／刪除週列／重排、dtype／schema／duplicate／signed zero，以及plan→worker日期傳遞與resume mismatch。最終限定回歸 **127 passed、840 warnings（pandas既有deprecation）、62.71秒，exit 0**；另fetch venv A專項 **19 passed、2.36秒，exit 0**。AST 8檔、bash語法與git diff --check通過，本輪修改Markdown的1,122個本地引用無缺失。測試日誌為`final-tests-rooted.log`與`shadow-tests.log`。執行紀律偏差：初期一則唯讀偵察誤用12,500字元上限，隨後修正為每個shell統一3,000上限；未輸出完整diff或資料陣列。初期探索測試曾使用pytest系統`/tmp` scratch；交付驗證明確以主checkout絕對`--basetemp`存放fixtures，所有持久工程產物均在主checkout，worktree沒有.artifacts。

| 檢查 | 支援 | 逐欄位元差異 |
| --- | --- | --- |
| 全市場 base48 全歷史 | 7,531,474列 ×48欄 | 48欄各0，總0 |
| 全市場最近20 observed sessions base48 | 38,379列 ×48欄 | 48欄各0，總0 |
| 50股獨立原始完整builder raw48 | 182,229列 ×48欄 | 0 |
| 同50股全歷史B190 | 182,229列 ×190欄 | 190欄各0，總0 |

實際仍為1 full／1,951 tail／repair，無額外NONCAUSAL_HELPER_PREFIX_CHANGED fallback。固定等距50股名單、每欄差異向量與61批payload identity在validation／batch JSON，不以tolerance比較。候選重播wall614.36秒（10.24分鐘），worker總工時1,167.75秒、median19.67秒／批、max23.60秒／批；額外完整oracle658.54 worker-seconds。新COMPLETE原full重播61批總17,879.03 worker-seconds、median307.61秒、max763.84秒；候選重播worker工時約6.53%。這不是整個nightly的加速倍率；本輪未執行全市場190欄寫入／seal／prediction／publish，20–35分鐘估時保留這些成本。

數值 authority 仍是原 replay_base／numeric quarantine／PIT size aligner／materializer／lagus／B190 builders；沒有修改 numerical implementation、monthly source、labels、split、ranking 或 universe。50 股 B190 使用完整市場截面與原 monthly.npy，沒有只拿50股建立市場聚合。本輪不訓練、不評估交易績效、不取得新資料。

依 ml-leakage-audit：來源可知時間／歷史修訂 PIT／存活者偏誤仍受原 reference-only 證據限制；矩陣零差異只證明與既有完整 builder 同義，不證明來源正確或可交易。label horizon、purge、fit-only scaling、seed rank 與 evaluation window 未改，未執行其研究實驗；沒有把未知風險填零或改 gate。既有 macro 缺值／fallback 的 warnings 保留，未修供應來源。正式plan仍沿用既有全表來源載入與逐股比較，institutional大表的記憶體壓力未在本輪重構；離線診斷採分批讀取，不能冒充完整nightly的記憶體驗收。

Knowledge-impact逐項判斷：Semantics YES（來源修訂full／repair路由）；Authority NO（production與numeric authority不變）；Subsystem boundary NO；Active runtime state NO；Correctness gate NO（零差異／baseline admission不變）；新增canonical artifact NO（只新增GENERATED工程證據）；Deprecation NO；Blocker／next decision YES（工程一致性已補證，待獨立審查與Human acceptance）。已同步Current_State／Authority_Map／Worktree_Register／Data／Features，不需NO_KNOWLEDGE_CHANGE_REQUIRED acknowledgment。impact對18路徑回報WARNING／exit0，提醒5份canonical文件review；已同change更新。health最終CI為WARNING／exit0：Project Map／Agent Guides／Domains／Runtime Freshness／Generated Index PASS；Governance／Authority Drift／Legacy Docs WARNING，沒有structural FAIL，沒有擅自repin authority。

## 交接

- Completed：A 指定日期離線候選與B真實cache修訂repair工程驗證均完成；非Human acceptance。
- Changed：shadow shell／runner／compare、incremental／train／offline oracle、相關 tests、A既有報告、此報告、operations文件及canonical knowledge。
- Decisions：最近20 observed sessions只決定repair或full，所有repair仍用完整相交segment；深層／未知full；不改舊baseline admission。
- Evidence：主checkout的隔離stock工程namespace，見上述來源診斷與後續 validation／tests／manifest。
- Remaining：協調者獨立審查、A今晚手動影子、Human acceptance與另行整合；完整nightly wall time待觀測。
- Blockers：工程驗證無阻塞；A原Volume異動仍UNKNOWN，正式切換仍不得視為通過。
- Next recommended action：協調者獨立審查本輪未提交patch及hash／oracle，另行整合後觀測首次full與後續repair的nightly wall time；A今晚手動指定日期影子。未授權任何正式切換。
- Project memory updated：Current_State／Worktree_Register／Data／Features依本輪最終狀態更新。
- Authority map updated：僅記候選邊界，不repin machine authority或刷新scheduler observed_at。
- Git status：18個本輪指定路徑dirty未提交（16 modified、2 untracked），未stage；起始clean。這是Human no-commit下的交接狀態，不宣稱clean。
- Commit／Push：均未執行（Human禁止）；merge／deploy／scheduler／GPU／資料取得亦未執行。
- Worktree：沿用本輪既有隔離worktree，不能移除唯一未提交patch。
- Runtime/environment：CPU Python `/home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python`；`PYTHONPATH=.:V6`、`CUDA_VISIBLE_DEVICES=''`、`PYTHONDONTWRITEBYTECODE=1`。A另以fetch venv Python3.11.15驗19tests。`MARKETMAMBA_DATA_ROOT`未設定，worktree無.artifacts；worktree的Data realpath為其本身（既有受版控樣本，非正式資料symlink），module import建立的processed_v6／cache_v6／raw_v6均為空目錄；沒有更改追蹤樣本。正式Windows Data realpath維持`/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data`，與主checkout Data不推定等價；cache current解析為主checkout的f3d-20261129-builder。來源與輸出identity另見manifest。

## 完整變更路徑

- `tools/datafetch_shadow.sh`
- `tools/datafetch_shadow_runner.py`
- `tools/datafetch_shadow_compare.py`
- `tools/live_reference_incremental.py`
- `tools/live_reference_train.py`
- `tools/live_reference_macro_validation.py`
- `tests/test_datafetch_shadow_runner.py`（新增）
- `tests/test_datafetch_shadow_compare.py`
- `tests/test_live_reference_incremental.py`
- `docs/operations/datafetch-wsl-migration.md`
- `docs/operations/live-reference-nightly.md`
- `reports/datafetch_migration_20261204.md`
- `reports/live_reference_incremental_stock_20261208.md`（新增）
- `knowledge/00_Project_Map/Current_State.md`
- `knowledge/00_Project_Map/Authority_Map.md`
- `knowledge/00_Project_Map/Worktree_Register.md`
- `knowledge/01_Domains/Data.md`
- `knowledge/01_Domains/Features.md`
