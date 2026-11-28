# F3：現行資料 B190 參考線、重訓與每日輸出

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
