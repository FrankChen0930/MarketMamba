# 參考線 macro 修訂增量候選（2026-12-03）

每晚預估耗時：**同樣以晚近 macro 回補為主、少量個股歷史修訂時，本機約 20–35 分鐘，尚非 nightly 全流程實測或 SLA；不能承諾 15 分鐘。首次整合因既有 implementation gate 仍會全量一次（過去觀察約 80–100 分鐘）。** 本次完整診斷、全市場重播及額外 50 股完整 oracle 共實測 **22.59 分鐘**。問題並非每晚全部 macro 歷史改寫；這次兩份 cache 只有前一天六個缺值回補，原計畫把一日修訂升成 1,952 股全量。本候選保留修訂日以前的封存列，完整重算相交價格區段，不用有限 lookback 近似 EWM。

`REFERENCE_ONLY / DEVELOPMENT_ENGINEERING_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。工程完成不等於 Human acceptance。

## 身份與診斷

- Worktree：`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx8mz1ed-f38794/builder_macro_incremental`；detached HEAD／base `f5b949382ef235ff35e3c54be7fcbf99cb193027`，起始 clean，Human 禁止 commit／push／merge。
- 唯讀舊 COMPLETE：`/home/frank/projects/MarketMamba/.artifacts/live-reference/current/inference-data-080dcf73b543502d4daa/`，raw cutoff 2026-12-02；新 COMPLETE：`/home/frank/projects/MarketMamba/.artifacts/live-reference/current/inference-data-012370103af852f64fef/`，raw cutoff 2026-12-03。
- macro 原表 5,395 → 5,396 列，8 欄。共同歷史只有 2026-12-02 的 VIX、SPX、Gold、Oil、TNX、USD_TWD 從 NaN 回補；分別為 18.3799991607666、7401.259765625、3679.5、86.98999786376953、5.076000213623047、32.9010009765625。TWII_Close 沒變。schema、dtype、日期順序相同；不是全歷史浮點差異。這是快照間差異，沒有 fetch receipt，不能斷言供應商回補的內部原因。
- macro 以前只改一天，舊演算法卻讓兩晚的 1,952 股全部 full；新診斷為 **44 full／1,908 tail**，其中 prices 歷史修訂 10 股、revenue 歷史修訂 34 股，兩組不重疊。其他逐股源沒有共同歷史差異；futures／options 只有新日期追加，其餘全域檔案 SHA 相同。新 plan 的 `required_from=2026-12-02` 是 raw 修訂日，原 lagus 仍在組裝矩陣時作用於前一 observed session，不能只補 12-03 新 raw 列而漏掉 12-02。
- 全域來源的完整差異、逐股失效統計與 hashes 由專用 namespace 的 `diagnosis.json`／`global_changed_cells.csv` 保存。另以 `macro-bit-diff.json` 驗 5,395 列 raw primitive bits：六欄各只有 1 列 bit difference，恰為六筆語義回補；Date／TWII_Close 均 0，非語義 bit differences 全部 0。原始快照不改寫、不改標。
- CPU runtime：`/home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python`，Python 3.12.3／NumPy 2.5.4／pandas 3.1.1；`PYTHONPATH=.:V6`、`CUDA_VISIBLE_DEVICES=''`。`MARKETMAMBA_DATA_ROOT` 未設定；worktree 沒有 Data；正式來源與快照的實際路徑另由 manifests 記錄，不推定 Windows／WSL checkout 等價。
- 兩份 current 路徑均經 symlink 指向主 checkout `.artifacts/live-reference/f3d-20261129-builder/inference-data-*`，未搬動。prices 原 source realpath 為 `/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6/prices_raw.parquet`；本輪只讀 sealed source-snapshot。主機 6 logical CPUs、約 12GB RAM；oracle 使用 3 workers，`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`。來源 institutional 有 33,001,393 列，故診斷工具採每批 64 股，避免全表多份 pandas copy。
- GENERATED 工程產物唯一根目錄：`/home/frank/projects/MarketMamba/.artifacts/live-reference/incremental-macro-dev-20261203/`。沿用既有 live-reference namespace；current 是唯讀 immutable oracle，不能承載測試。新增驗證工具因既有測試沒有兩 vintage 全市場比對的可重跑入口；不另建 top-level／backup／worktree／`.artifacts`。

## 實作與依賴證明

`tools/live_reference_incremental.py` 的 `macro_history` 只在欄集合／dtype 與唯一遞增 Date 軸相同時證明逐列語義，忽略原 helper 不消費的欄位排列／NaN payload；signed zero 保留。row permutation 不能視為非語義，因 `_merge_macro` 在 merge 前按輸入列序做 pct_change。dtype 改變可能改變計算精度，仍全量；不為數值相近設定 tolerance。

plan 新增 `required_from=min(changed Date)`，不設定任意 K。每股源有歷史變動或未知全域源變動仍 full；可重用股票只保留 `Date < required_from` 的 sealed prefix。原 `tail_context`／`replay_base(required_from=...)` 保留全部相交有效 segment，numeric quarantine、PIT size aligner、membership、lagus、B190 皆沿用原實作。train worker 明確傳遞該邊界；既有 plan hash 保護中斷接續，plan 改動使 batch identity 不相容。

依原 feature_engineer 執行順序：價格 momentum／RSI／ATR／KD／OBV 等遞迴狀態在 `_merge_macro` 之前建立，只依價格及各自逐股來源；macro 不回饋那些欄。macro 的 12 欄輸出（TWII_Return、SPX_Return、VIX、TNX、Gold_Return、Oil_Return、USD_TWD、Futures_OI_Foreign、Options_PC_Ratio、Fear_Greed、Business_Signal、FED_Rate）與後續 RS_5d／20d／60d 會受全域源影響。RS 使用價格 Return_5d／20d／60d 與 macro TWII pct_change；沒有 macro EWM。**本實作沒有拆欄位重算**：相交價格 segment 的全部 48 欄照原 helper 算，所以無需序列化 EWM 或近似 rolling／cumsum 狀態。

唯一非局部風險是 segment-dependent Business／FED fallback 選擇；既有 guard 比較實際 retained prefix 全部 47 欄（Market_Cap_Log 由 PIT 獨立控制），有差異就整股重算。修訂日以前已結束的 segment 不會看見修訂，因 gap_safe_features 將來源裁到 segment.max；相交 segment 不截頭且會驗證 prefix。遠期修訂可能涵蓋大部分歷史，耗時也會接近 full，不能放寬 gate。

adapter hash gate 保持原狀；首個新 implementation cache 仍須全量。真實 oracle 是對新演算法的獨立工程驗證，不是通過舊 cache 的正式 admission。沒有 repin source／model／machine authority。

## 驗證與限制

初始新增 5 案 RED 為未實作 API 的 TypeError；修正後既有與新增增量測試通過。相關回歸曾在大型診斷同時占約 10GB RAM 時得到 93 passed／1 failed，該 nightly 發布 fixture 的 log 明示 `Cannot allocate memory`；停止該診斷、分開執行後 95 passed／607 warnings／35.62 秒。保留失敗與中斷 log；沒有為通過測試改 nightly／publisher。真實驗證工具改分批讀取逐股來源，數值口徑不變。

**最終相關回歸：96 passed／653 warnings／37.58 秒，pytest exit 0**。範圍為 `test_live_reference_incremental.py`（35 cases）、`test_live_reference_features.py`、`test_live_reference_f3c.py`、`test_live_reference_f4.py`、`test_live_reference.py`；未跑全專案。新合成案例包含近三日／遠期 macro 修訂、macro 欄重排、具語義的列重排、除權息、dtype／duplicate／missing-date／未知全域 fail-closed、NaN payload／signed zero、修訂觸發 fallback 的整股 full，以及 plan 邊界傳遞／resume identity mismatch。五種主情境都比對全部 190 欄 bytes；fallback 案再驗 raw48 原完整 oracle。最終 log／exit code 為 `focused-tests-final.log`／`.exit`。

### 真實兩 cache 的逐欄位元 oracle

先驗兩份 COMPLETE 的 sources／所有 matrix payload hashes 與原 numeric implementation hashes，再用舊 cache 的 sealed raw batches 作 prefix。此步直接測演算法，**不代表已通過正式 `prepare_plan` 的 adapter admission**，也沒有重封舊 cache。全部 61 批完成後才組裝同一完整市場 key 軸，套用原 lagus，依 uint32 bits 比對（含 NaN payload、signed zero），沒有 tolerance。

| 檢查 | 支援 | 位元差異 |
| --- | --- | --- |
| 全市場 base48、全部歷史 | 7,527,666 列 × 48 欄 | 48 欄各 0；共 0 |
| 全市場 base48、最近 20 observed sessions | 38,427 列 × 48 欄 | 48 欄各 0；共 0 |
| 50 股獨立完整原始 builder raw48 | 182,135 列 × 48 欄 | 0 |
| 同 50 股全部歷史 B190 | 182,135 列 × 190 欄 | 190 欄各 0；共 0 |

50 股按完整 1,952 股軸等距抽樣，名單存在 `validation.json`。獨立 raw48 oracle 使用原 `live.replay_base` 預設完整 builder，不用 kept_build／prefix；B190 從候選完整市場 raw48 建構，保留全部股票的市場截面及原 monthly.npy，和新 COMPLETE 的完整 B190 對照，沒有只用 50 股建市場聚合。monthly 為原獨立凍結 TEJ 表示，檔案與 helper identity 均已驗，不改或重新選來源。

`validation.json` status=PASS；實際仍為 44 full／1,908 repair，沒有額外 fallback full。各欄差異向量、61 批 payload hashes、50 股 fresh oracle 與 source/code identity 都在專用 namespace，任何非零會寫 STOP 並失敗，不修 acceptance threshold。

### 耗時與估算依據

- 全輪（含分批來源診斷、50 股額外完整 oracle 與矩陣比對）：1,355.396 秒，22.59 分鐘。
- 重播 wall：871.188 秒，14.52 分鐘，3 workers；其中獨立完整 oracle 額外消耗 846.614 worker-seconds，正式 nightly 不跑此 oracle。
- 候選實際重播：61 批合計 1,725.389 worker-seconds，median 23.345 秒、max 125.846 秒／批。較新 COMPLETE cache 的原 full telemetry 合計 18,939.000 worker-seconds、median 326.950 秒、max 811.590 秒；原 nightly 4 workers 的理想分攤約 78.91 分鐘。候選 worker 總工時約為原 full 的 9.1%，不是 nightly wall-time 的承諾。
- 20–35 分鐘估算另保留 snapshot／axes／plan、全市場全部 B190 寫入與 seal 的成本。本輪只生成 50 股 B190 比對，沒有在 production 做完整 nightly／publish，所以尚未實測那些階段的合併 wall time。原正式 plan 仍全表比較逐股來源，3,300 萬列 institutional 的記憶體壓力也未在本次改寫；分批只用於獨立診斷工具。
- 遠期 macro 修訂、較多除權息或未知來源仍可能接近 80–100 分鐘以上；不設定任意 K 或放寬 gate 來滿足估時。詳見 `performance-summary.json` 與原 COMPLETE batch markers。

Knowledge-impact 工具初次對 Python 路徑回報 DEFAULT／PASS；最終納入全部 11 檔時為 WARNING／exit 0，要求人工檢查 knowledge，記錄見 `knowledge-impact-final.json`。人工 gate 判斷 **Semantics=YES、Correctness gate=YES、Next decision=YES**：改變來源失效規劃，已同步更新 Current State、Authority Map、Data、Features 與既有 Worktree Register。Production authority／subsystem boundary／active runtime／canonical artifact supersession／deprecation 均 NO；原 helpers 與舊 cache admission gate 不改。不是以工具 DEFAULT 略過人工更新。

最終 AST 4 檔、frozen spec SHA、190 欄序及 `git diff --check` 通過；`final-integrity.json` 重驗 **142 筆 artifact records**（兩份 cache 的 sources／matrix payloads、候選輸出及61批 payloads），全部 PASS。執行中使用的 helper／train／驗證工具 hashes 與最終實作一致。worktree 無 `.artifacts`；11 檔 dirty、0 staged 為 Human no-commit 的預期交付狀態，沒有冒稱 clean。

`knowledge_health.py --ci` 最終 exit 0，整體 WARNING；Project Map／Agent Guides／Domains／Runtime Freshness／Generated Index PASS，Governance／Authority Drift／Legacy Docs WARNING，包含 authority repin candidates 與既有 legacy prose。沒有擅自 repin machine authority 或把 WARNING 寫成全綠。交接 patch 與 `manifest.json` 保存於上述工程 namespace；manifest 綁 base HEAD、全部 11 檔及 patch／結果 identities，不是正式 inference cache seal。

## 洩漏與範圍自查

只重播 current-vintage 來源；歷史修訂不等於當時已知，source publication／strict PIT／execution／tradability 仍 UNKNOWN／STOP。未改 label horizon、purge、split、universe／cohort、model selection、rank、scaler、evaluation window 或 thresholds，沒有模型訓練、GPU、資料取得、盲區讀取、正式 Data／V6/models／排程／production 修改、網路、通知、push／merge／deploy 或額外 agents。完整交集與市場截面由原 builders 計算，不能將 byte oracle 升格為交易證據。

## 交接欄位

- Completed：兩份 COMPLETE 診斷、修訂日增量候選與指定真實位元 oracle 完成；工程完成不等於 Human acceptance。
- Changed：`tools/live_reference_incremental.py`、`tools/live_reference_train.py`、新增 `tools/live_reference_macro_validation.py`、`tests/test_live_reference_incremental.py`、本報告、`docs/operations/live-reference-nightly.md`、`knowledge/00_Project_Map/{Current_State,Authority_Map,Worktree_Register}.md`、`knowledge/01_Domains/{Data,Features}.md`，共 11 檔。
- Decisions：按最早 raw 修訂日重播完整相交 segment，不近似 EWM、不拆欄狀態、不放寬 dtype／row-order／baseline hash／source gate；價格／營收歷史修訂維持整股 full。
- Evidence：專用 namespace 的 diagnosis／macro-bit-diff／global_changed_cells／validation／61批 markers／performance-summary／tests／health／final-integrity／manifest 及 handoff.patch；所有指定 bit comparisons 為0，96tests passed，142artifact identities PASS。
- Remaining：首個新版 baseline 的一次 full、實際 nightly 全流程時間、獨立審查及 Human acceptance；本輪不執行 production／scheduler 整合。
- Blockers：工程 byte oracle 無 blocker；source PIT／receipt／execution 限制不因工程比較解除，nightly 全流程估時待實測。
- Next recommended action：由協調者審查 patch 與 machine evidence，Human acceptance 後依另行授權整合，觀測首次 full 與後續同版增量時間。
- Project memory updated：YES，Current State／Data／Features／Worktree Register 同改。
- Authority map updated：YES，僅說明候選與數值／production 界線；machine pins 不變。
- Git status：起始 clean；最終保留 9 modified＋2 untracked，共11檔未提交 patch，0 staged；HEAD 未變。Human 禁止 commit，不能把 dirty patch 清除以冒稱 clean。
- Commit：NONE；HEAD 仍 `f5b949382ef235ff35e3c54be7fcbf99cb193027`。
- Push：NONE；merge／deploy 亦 NONE。
- Worktree：上列既有指派 worktree，不新增、不移除；保留 patch 與 artifacts 後才能另議 retirement。
- Runtime/environment：本機 CPU，2026-12-04（Asia/Taipei）執行；未改環境／Data realpath／排程，不刷新外部 runtime observation。
