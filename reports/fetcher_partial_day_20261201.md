# DataFetch 部分日事故與修補候選 — 2026-12-01

狀態：`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`；工程完成不代表 Human acceptance。

## 事故與根因

依本次 Human 任務描述（未重新檢驗正式資料），2026-11-30 22:30 DataFetch 遇 TWSE 逾時，margin／daytrade／foreign_shareholding 只寫 TPEx 807／722／899 列，正常約 1,877／1,715／1,999 列。最大日期仍是 11/30，舊摘要顯示當日；catch-up 用日期存在判定完成，缺失上市資料沒有自動修復。下游 80% 覆蓋 gate 擋住參考線。協調者已人工補抓；既有備份位置是 `/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6/_backup_before_refetch_20261130/`。本輪不讀寫該備份或 formal Data。

正式 clone `main@8b82a681e43148ff5ee6389c8cb4f6394f5360e5` 有 Human 未提交的 fetcher.py、feature_engineer.py、run_v62_daily.py 修改。以當時 working-tree bytes 為 baseline，不以 HEAD 還原；只讀正式 clone。主 checkout 是 `research/v7-p3-mamba-portfolio@8175b1e069f9cd638aae23ee9a4d787cc0acfa31`，與正式版不同。本任務指派的 detached worktree 同為 8175b1e，維持乾淨，交付全部放主 checkout。

## 交付與修正

- Patch：`/home/frank/projects/MarketMamba/.artifacts/fetcher-fix-20261201/production.patch`（14,328 bytes，只修改兩個正式相對路徑）。
- 操作說明：`/home/frank/projects/MarketMamba/.artifacts/fetcher-fix-20261201/README.md`，含 apply/check 與反向 patch 回滾；不使用 reset，保留 Human 修改。
- 原始 working-tree 副本：同 namespace `baseline/`；修改且實際重套 patch 的副本：`src/`。`baseline-identity.json` 綁 source HEAD 與檔案 bytes，`manifest.json` 綁產物／環境。
- 回歸測試：`/home/frank/projects/MarketMamba/tests/test_fetcher_partial_day.py`；importlib 從主 checkout 的上述副本載入，不載 formal config、不讀 formal Data、不打網路。

沿用既有 `.artifacts/`、`tests/`、`reports/`、knowledge 結構。需要此專用 namespace 的理由是正式 clone 禁寫、兩個 checkout 程式不同，必須以精確 working-tree snapshot 重現和交付；不另建 top-level 或 replacement production tree。

margin／daytrade／generic 對最近 5 個已有資料的平日做檢查；每一日列數與該日前 20 個已有日中位數比較，低於 80% 納入 bounded retry。當日不參與自己的 baseline；不足 20 日比例未知、摘要顯示 N/A。只檢查已有日期，不把沒有資料的週末／休市日當成部分日；原本補新日期的平日枚舉保留。舊異常超過 5 個已有日會離開修補窗口。

融資／當沖保留同日新資料替換；generic 保留 Date/date + stock_id concat/keep-last，含 foreign_shareholding_raw、institutional_raw、per_raw、securities_raw。法人原本只合併今日，現在已有快取也走 generic；保留首次建立快取與日期綁定。任一市場 None／空表／例外都寫明 TWSE 或 TPEx，另一市場仍能回傳。重抓仍不足（包含當沖成交量合併／比率篩選後的不足）記 WARNING；抓取例外隔離到單一日期，不阻斷其他日期／來源。

新鮮度用 prices 最新 session 作參考，除日期外顯示最新日／前20日中位數比例；不足 80% 顯示 `❌ 部分 40%`、加入 missing，因此既有 `fetch_data()` 會等 600 秒後最多再試一次。沒有改 scheduler、網路端點、模型、特徵、下游 gate 或 production authority。

## 測試與工程證據

1. 原始 working-tree 副本：初始 56 個 cases 中 **49 failed / 7 passed**，重現日期已存在跳過與市場錯誤不可見。
2. 擴充真實法人 schema 的測試揭露新 wrapper 漏補 Date（1 failed / 61 passed），已修正；這個 RED log 保留，不以早先 fixture 通過掩蓋。
3. 最終 **69 passed / 0 failed**，重建 src 後再跑為 5.71 秒；CPU-only，未初始化 GPU、未取得資料。覆蓋六源完整／部分日、同日替換且無重複鍵、重抓小表／空回應／例外、休市與最近 1／4／5／6 日窗口、四類雙市場 None／空表／例外、法人不帶 Date、當沖真實股數轉比率、摘要、80% 邊界、baseline 不足、空來源 fail-closed、重試次數／600 秒及 fetch-only exit=0/1／不載推論模組。
4. Delivered patch 已實際套到從 baseline 重建的隔離 src，兩個檔案 hash 與修改候選一致。對正式 clone 僅 `git apply --check`，exit=0；未實際 apply。
5. 最終 syntax／AST、來源 hash 不變、patch whitespace、link/reference 與 knowledge health 結果見 namespace 內 validation 紀錄。Knowledge impact checker 為 WARNING，要求 Production／Current State／Operations 審查；已同步更新並額外標記 Authority Map 與 Data 的候選邊界。健康檢查開始前已是 WARNING（Governance／Authority Drift／Legacy Docs），非本輪新建失敗；不修改或刷新外部 observed_at。

## 限制、風險與後續

列數比例只是異常偵測；無法證明全股票集合、真實交易性、source publication/PIT 或歷史研究／交易結果。generic 保留 concat/keep-last，舊資料中此次沒有回傳的鍵仍在，不能用合併後列數掩蓋單次來源部分回應；本輪對原 flagged 日以新回傳框架獨立記 warning。若連續多個日都缺同一市場，中位數可能逐漸下降，需獨立來源監控；超過5日與未滿20日不自動判部分。新資料日原來的平日枚舉可能查詢真正休市日，但空回應不會建立部分日或來源完整證據。

沒有正式資料回填／DataFetch 實跑、網路整合、TWSE／TPEx 線上驗證、GPU、部署、排程、push、merge、commit 或附加 agents。正式環境仍使用原程式；後續先由獨立 reviewer／Human 審查 patch，另行授權套用與實機驗收。不將此次合成測試升格為 production、PIT 或 trading evidence。

## 固定交接

- Completed：已產 patch、README、離線測試、報告與 knowledge 候選記錄；完成不代表 Human acceptance。
- Changed：兩個 artifact src 副本、production.patch、README、manifest／驗證紀錄；主 checkout 新增 tests 與本報告，更新 Current State／Authority Map／Data／Production／Operations。
- Decisions：最近5個已有日、前20日中位數、嚴格低於80%；保留既有替換／generic去重及重試語義；未知baseline明示N/A。
- Evidence：69 tests、正式 apply --check exit=0、來源與重建 hash、語法／knowledge／diff checks；精確紀錄見 artifacts。
- Remaining：獨立審查、Human acceptance、正式套用／資料驗收；未執行專案全域研究測試（與此次兩檔修補不相稱）。
- Blockers：無交付阻塞；正式採用待後續授權。既有 knowledge WARNING 不升格為 PASS。
- Next recommended action：審查 production.patch 與 baseline identity；確認正式檔未漂移後，由授權操作者套用、觀察一次 DataFetch。
- Project memory updated：YES，Current State 與 Data／Production／Operations。
- Authority map updated：YES，只登錄候選來源與未部署邊界；未改 machine authority 或 runtime observation。
- Git status：主 checkout 原始乾淨；本輪允許的文件／測試保持 dirty／untracked。指派 worktree 原始乾淨，交接仍乾淨。正式 clone 原有三個 Human 修改保留。
- Commit：N/A（禁止）。
- Push：N/A（禁止）。
- Worktree：`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx3kee6a-ff1214/builder_fetcher_partial`，detached 8175b1e；沒有新 worktree。
- Runtime/environment：WSL Linux，`/home/frank/.venvs/marketmamba-gpu/bin/python`（名稱含gpu但本輪CPU-only），Python 3.12；pandas 3.1.1／pyarrow 26.0.1／pytest 9.2.0。MARKETMAMBA_DATA_ROOT 原始未設定；主 Data realpath `/home/frank/projects/MarketMamba/Data`；測試 config.DATA_DIR／PROCESSED_DIR 全為 tmp_path。正式 Data 未讀寫。
