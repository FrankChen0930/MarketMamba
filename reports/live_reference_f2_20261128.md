# F2：既有 DataFetch → 第三步 B190 特徵重播

白話結論：**檔案與既有特徵函式的 schema 接得上，但每日參考線目前必須 BLOCKED。** 最新存量交易日 2026-11-27 有 1,941 檔價格；macro 有該日期卻缺 SPX、VIX、TNX、Gold、Oil、USD_TWD 當日值，不能以前值代填。固定前 **1,408/1,952 檔**、30 日 **41,450×190** 的 PARTIAL 診斷有 **22 欄不一致、168 欄完全相同**；五欄 TEJ 月營收一致。同一 fold2026 三 seed 的每日 Spearman 最低 **0.910294**、平均 **0.963798**，**未達 0.99**。全股票尚未完成，不能外推。

狀態：`EXPOSED_HISTORICAL_DIAGNOSTIC_ONLY / RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。本工作完成不等於 Human acceptance，strict PIT／execution／前瞻 STOP 不變。

## 身分、範圍與輸出

- 指派工作樹：`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx0gxf4n-628526/builder_live_f2`；detached HEAD `4eb2f9fa425d02ef091203ef49a4ed0572cdccb5`，開工 clean。
- [決定](../tasks/decision-live-reference-20261128.md)、[計畫 B1／C／F2](../tasks/plan-live-reference-20261128.md)及原第三步契約／bundle／模型仍是既定 authority；不修改規格、原 bundle、formal Data、V6/models、排程、Windows 工作、production authority 或前瞻家族。
- [薄 adapter](../tools/live_reference_features.py)、[有界 CPU 驗證 driver](../tools/live_reference_f2_audit.py)、[新增測試](../tests/test_live_reference_features.py)分開：既有 `leak_audit_run.py` 含其他稽核／擬合責任，不能用它覆寫前次 artifact 或代替 F2 的 30 日完整 190 欄驗證。
- 私有輸出唯一 namespace：主 checkout 絕對路徑 `/home/frank/projects/MarketMamba/.artifacts/live-reference/f2-20261128-builder/`，下文 artifact 名稱皆相對此處。分類 `GENERATED`，不取代 frozen canonical evidence；沒有另建 report／backup／replacement tree。
- runtime：`/home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python`，CPU，`CUDA_VISIBLE_DEVICES=''`；依既有 WP3 導航唯讀該 repo 明示的原 E5 中間矩陣，僅作固定轉換的 byte oracle，不引用其研究績效。helper 初始化使用 `MARKETMAMBA_DATA_ROOT=/tmp/marketmamba-live-reference-runtime`，實際讀資料根目錄顯式傳入。沒有網路、資料取得、GPU、訓練、blind、公開排名、commit、push、merge、deploy、wakeup 或 recurring job。
- 開工 `/mnt/d` 可用 140GB，符合 60GB gate；WSL 根檔案系統可用 802GB。固定輸入快照 20 檔、723,618,848 bytes，複製後逐檔 hash 同時比對來源與複本；正式 Data 未寫入。

## DataFetch 寫入鏈與觀測邊界

既有 scheduler observation `knowledge/runtime-observations/scheduler-20260922T132135+0800.json` 的 `observed_at=2026-09-22T13:21:35+08:00`，已超過 7 日 freshness，僅作 stale 導航。本次未查 Windows Task Scheduler，不能更新 enabled／Ready／last-run。磁碟存量檔的唯讀觀測時間與 mtime、每檔 realpath、欄名、列數、最早／最後資料日期及 SHA 記在 `source_inventory.json`，不能將檔案日期當成 scheduler 成功或 receipt 證據。

靜態呼叫鏈為 `MarketMamba_DataFetch` → `run_hidden.vbs` → `V6/scripts/v62_daily.bat --fetch-only` → WSL `mamba_env` → Windows checkout `V6/run_v62_daily.py` → `marketmamba.data.fetcher.run_daily_update`。輸出位於 Windows `D:\Desktop\work\ProjectForMe\MarketMamba\Data\processed_v6`。本次主 checkout 的 20 個對應檔 realpath **全部**落在 `/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6/`；不是只憑兩個 checkout 名稱推定相同。

`run_daily_update` 的介面仍有 `allow_forward_fill=True`，而目前 margin 主要走 `_catch_up_margin`。必須區分介面／舊 helper 與當前 catch-up 路徑，不能單憑預設參數宣稱本次 margin 已被前值代填。下游 feature helper 的 ffill／預設值及來源 receipt 仍需另驗；F2 外層 gate 不允許以昨日列滿足當日來源。

`tools/pit_ledger.py` 的 `SOURCE` 亦指向上述 Windows processed_v6，監看 revenue／financials／balance_sheet／cashflow 四表的首次看見／修訂。它可保存往後看到的版本，不能替歷史缺失補發公司公告、scope、單位或首次公告證據；其 `arrival_audit` 也明示 `create_time` 不是認證的 publication／local receipt。本次不執行 ledger snapshot、不改任何排程。

盤點對象是 20 個特徵消費檔，不代表每次 DataFetch 都重寫全部 20 檔。Schema 接得上只表示可由原 helper 消費，並非來源合格。實際 mtime（UTC）與資料尾端分列，不能混為發布／收到時點。

| 消費檔 | 尾端資料日期 | 檔案 mtime（UTC） | 接法／缺口 | prepared hash |
|---|---|---|---|---|
| `prices_raw.parquet` | 2026-11-27 | 2026-11-27T14:33:21 | OHLCV、報酬、技術指標、RS；來源 vintage 未認證 | 不同 |
| `institutional_raw.parquet` | 2026-11-27 | 2026-11-27T14:34:23 | 外資買／賣／淨額、投信／自營淨額 | 不同 |
| `margin_raw.parquet` | 2026-11-27 | 2026-11-27T14:34:43 | 融資／券買賣、償還、餘額 | 不同 |
| `per_raw.parquet` | 2026-11-27 | 2026-11-27T14:35:11 | 原 helper context；PER／PBR 不在 kept48 | 不同 |
| `securities_raw.parquet` | 2026-11-27 | 2026-11-27T14:35:13 | Securities_Lending → Securities_Balance 名稱不同但沿用原 helper | 不同 |
| `market_value_raw.parquet` | 2026-11-27 | 2026-11-27T14:35:31 | Market_Cap_Log 的獨立 PIT override | 不同 |
| `daytrade_raw.parquet` | 2026-11-27 | 2026-11-27T14:34:57 | Day_Trade_Volume | 不同 |
| `holdings_raw.parquet` | 2026-11-20 | 2026-11-27T14:35:48 | Holdings_Large_Pct／Change；週頻，公布日 UNKNOWN | 不同 |
| `revenue_raw.parquet` | 2026-11-01 | 2026-11-27T14:37:45 | 格式不同：MoM／YoY 已排除；不能替代 B 的 TEJ 五欄事件 | 不同 |
| `financials_raw.parquet` | 2026-09-30 | 2026-11-27T14:38:38 | 原 helper context；依賴財報的欄已排除於 kept48 | 不同 |
| `balance_sheet_raw.parquet` | 2026-09-30 | 2026-11-17T14:38:23 | 同上；季末 Date 不是 publication | 不同 |
| `cashflow_raw.parquet` | 2026-09-30 | 2026-11-17T14:38:36 | 同上；Free_Cash_Flow 已排除 | 不同 |
| `macro_raw.parquet` | 2026-11-27 | 2026-11-27T14:38:40 | TWII／SPX／VIX／TNX／Gold／Oil／USD_TWD；最新六欄缺值 | 不同 |
| `futures_institutional_raw.parquet` | 2026-11-27 | 2026-11-27T14:35:45 | 外資 OI；使用 long/short_open_interest_balance_volume | 不同 |
| `options_institutional_raw.parquet` | 2026-11-27 | 2026-11-27T14:35:47 | Put/Call；使用 long_deal_volume 與 call_put | 不同 |
| `dividend_raw.parquet` | 2026-11-13 | 2026-11-27T14:35:50 | 原 context；Dividend_Yield_Fwd 已排除 | 不同 |
| `foreign_shareholding_raw.parquet` | 2026-11-27 | 2026-11-27T14:35:43 | ForeignInvestmentSharesRatio → Foreign_Holding_Pct | 不同 |
| `fear_greed.parquet` | 2026-04-24 | 2026-04-25T09:47:51 | Fear_Greed fallback；尾端過舊 | 相同 |
| `business_indicator.parquet` | 2026-02-01 | 2026-04-25T09:47:49 | Business_Signal fallback；兩個月 availability 代理，非公告證據 | 相同 |
| `fed_rate.parquet` | 2004-01-01 | 2026-04-25T09:47:50 | FED_Rate fallback；只有 2004-01-01 八列，原 helper 可能採常數 | 相同 |

全 20 檔均存在，沒有整檔缺失；TEJ monthly event schema／receipt／版本及最新六個 macro payload 是實際接線缺口。三個 standalone macro 檔的 stale 存量不能視為日更成功。

完整實存欄位（metadata，無逐列 TEJ 數值）：

- `prices_raw.parquet`：`Date / stock_id / Open / High / Low / Close / Volume`。
- `institutional_raw.parquet`：`Date / stock_id / buy_Dealer / Foreign_Buy / Investment_Trust_Buy / Dealer_Net / Foreign_Net / Investment_Trust_Net / sell_Dealer / Foreign_Sell / Investment_Trust_Sell`。
- `margin_raw.parquet`：`Date / stock_id / Margin_Balance / Short_Balance / Margin_Purchase / Margin_Repay / Short_Cover / Short_Sale`。
- `per_raw.parquet`：`Date / stock_id / PER / PBR / DY`。
- `securities_raw.parquet`：`Date / stock_id / Securities_Lending`。
- `market_value_raw.parquet`：`Date / stock_id / market_value`。
- `daytrade_raw.parquet`：`Date / stock_id / Day_Trade_Volume`。
- `holdings_raw.parquet`：`Week / stock_id / Whale_Hold_Ratio / Retail_Hold_Ratio`。
- `revenue_raw.parquet`：`Date / stock_id / country / revenue / revenue_month / revenue_year / create_time / first_observed_at`。
- `financials_raw.parquet`：`Date / stock_id / type / value / origin_name`。
- `balance_sheet_raw.parquet`：`Date / stock_id / type / value / origin_name`。
- `cashflow_raw.parquet`：`Date / stock_id / type / value / origin_name`。
- `macro_raw.parquet`：`Date / VIX / SPX / TWII_Close / Gold / Oil / TNX / USD_TWD`。
- `futures_institutional_raw.parquet`：`futures_id / Date / institutional_investors / long_deal_volume / long_deal_amount / short_deal_volume / short_deal_amount / long_open_interest_balance_volume / long_open_interest_balance_amount / short_open_interest_balance_volume / short_open_interest_balance_amount`。
- `options_institutional_raw.parquet`：`option_id / Date / call_put / institutional_investors / long_deal_volume / long_deal_amount / short_deal_volume / short_deal_amount / long_open_interest_balance_volume / long_open_interest_balance_amount / short_open_interest_balance_volume / short_open_interest_balance_amount`。
- `dividend_raw.parquet`：`date / stock_id / year / StockEarningsDistribution / StockStatutorySurplus / StockExDividendTradingDate / TotalEmployeeStockDividend / TotalEmployeeStockDividendAmount / RatioOfEmployeeStockDividendOfTotal / RatioOfEmployeeStockDividend / CashEarningsDistribution / CashStatutorySurplus / CashExDividendTradingDate / CashDividendPaymentDate / TotalEmployeeCashDividend / TotalNumberOfCashCapitalIncrease / CashIncreaseSubscriptionRate / CashIncreaseSubscriptionpRrice / RemunerationOfDirectorsAndSupervisors / ParticipateDistributionOfTotalShares / AnnouncementDate / AnnouncementTime`。
- `foreign_shareholding_raw.parquet`：`date / stock_id / stock_name / InternationalCode / ForeignInvestmentRemainingShares / ForeignInvestmentShares / ForeignInvestmentRemainRatio / ForeignInvestmentSharesRatio / ForeignInvestmentUpperLimitRatio / ChineseInvestmentUpperLimitRatio / NumberOfSharesIssued / RecentlyDeclareDate / note`。
- `fear_greed.parquet`：`Date / fear_greed / fear_greed_emotion`。
- `business_indicator.parquet`：`Date / leading / leading_notrend / coincident / coincident_notrend / lagging / lagging_notrend / monitoring / monitoring_color`。
- `fed_rate.parquet`：`country / Date / full_country_name / interest_rate`。

第三步 B 五欄另外讀 frozen TEJ `monthly_revenue.parquet` ＋ `cross_source_pairs.parquet`，不是上述 `revenue_raw` 的 Date 直接 join；事件必需 stock_id／period／available_date／revenue／scope／currency／unit／comparability_id／version／source_row。DataFetch 未連到這個完整事件契約。


## Adapter 計算、缺值及 lineage

原 shared：7,423,927 列 × 48 欄，1,952 個研究股票鍵，5,334 個 session，2005-01-03～2026-09-11。第三步 bundle 的完整價格日曆在此終日截斷後與 shared 的 session **逐一相同**；其餘日期在 shared 尾端之後，不是本次自行插入交易日。

重用原函式，不複製技術指標、rolling、月營收或 rank 邏輯：

1. `v7_integrated_train._read_bounded_parquet`：保留原 stock key 檢查，正規化 Date／date／Week。所有來源先截到 as_of；不以固定 60 raw 列替代全歷史。
2. `v7_integrated_data_quality.assess_prices`：重用原 finite／正數／OHLC contradiction 的 observation mask，再交 `gap_safe_features` → `feature_engineer.build_features`。用於數值 quarantine 的研究日曆／股票集合 harness **不授予** calendar／membership／coverage authority，coverage 仍未知。
3. `align_point_in_time_features`：保留獨立 Market_Cap_Log override。Revenue_MoM／YoY 不在 kept48，因此同 T2 僅將該兩個已排除欄的 override 輸入設 None，避開現裝 pandas 不相容的舊 PeriodIndex 建構；第三步 B 的五欄營收另走原 TEJ `monthly_events`，沒有用舊營收函式偷代。
4. `v7_corrected_e5_matrix.build_arrays`：重用原 research membership join、排序、float32、非有限 base48→0 規則。傳入的空 NaN label 介面只為共用原 materializer；不讀、計算或使用標籤來建立特徵。原 helper 已經預填的值，其更早的缺值 provenance 不能由數值倒推，標為 UNKNOWN。
5. `step3_prepare.admitted_events` + 原 frozen cross_source_pairs → `step3.monthly_events`：重算五欄，不複製 `monthly.npy`。保留 2013 起、可比性、單位未知 NaN、版本碰撞 STOP、發布日之後首個 session 生效的原規則。
6. `step3_runner.build_arms` → `c0plus.build_features`：185＋5，保留原 CORE／lag1/2/5/10/20／mean5/20/60／MARKET 順序；市場截面為完整 frozen research membership，未先做交易篩選／TopN。共享 X 僅作 oracle，不拿它的 base48 充當重算輸入。

**上述第 4 步之後、建 185 欄之前，還有原來源鏈漏列的既有 lagus 轉換。** 七欄 `SPX_Return/VIX/TNX/Gold_Return/Oil_Return/USD_TWD/Fear_Greed` 採前一 observed session，第一個 session 保留原值。adapter 重用 `c0plus.lagged` 做數值與 observation mask 同步對齊，先檢查同日各股票值為常數。這是既有 shared X 的數值語義，不是新增另一個 lag-US 家族，也不是缺源時改拿昨日結果。

獨立完整 byte oracle：讀原 E5 unlagged X（SHA `67358805…aed`），日期／股鍵／end_indices 分別與 shared hash 核對後，用 adapter 的轉換重建 **7,423,927×48**，輸出 SHA 精確等於第三步 shared X `9778392d…b55363`；證據 `lagus_validation.json`。此處沒有使用 shared 值填入重算矩陣。原 lagus 腳本未恢復，數值重現不解除 provenance／PIT STOP，與 [WP3 既有界線](forward_wp3_mask_20261126.md)一致。

這也更正前次 T1/T2 來源鏈對實際 shared 的不完整解讀：同曆日美國值的指控適用於 unlagged raw／prepared 欄，不能直接套用到已 lagus 的第三步 X。前次歷史報告不改寫；本次將這項有 byte 證據的補充放在 F2 及 knowledge 導航，原 frozen matrix／模型／strict gate 不變。

CLI 輸入 as_of、processed_v6 根目錄、明示日曆、股票集合、已 admit 的 TEJ 事件輸入與全新私有 attempt。先讀當日必要來源與 payload gate；缺日期、必要欄值、指定股票來源列時輸出 `BLOCKED` 及空 `(0,190)` 矩陣，不輸出昨日結果。週／月／季頻來源不被要求每天公告；其 publication／receipt／版本資格不因此獲准。完整來源檢查後的列仍只標 `DIAGNOSTIC_ONLY`，不是對外發布准入。

成功的研究計算輸出 `B190.npy`、欄序、逐列 lineage／缺值原因、完整 base history，以及預設 t 前 60 個 context sessions 的 `B190_context.npy`／context lineage。暖身實際保留完整 raw 歷史，context export 的 60 日不是截短 EMA／RS／營收歷史。manifest 記輸入、程式、契約、source commit、runtime 與產物 hash；只允許新私有 attempt，拒絕覆寫及 symlink namespace。

30 日完整驗證另保存 `row_lineage.parquet`：原 shared row、session、stock_id、raw base 是否重播到、非有限 base 欄、190 欄缺值、月營收 effective session／精確缺值理由與共同 input manifest。helper 已預填的來源 provenance 明示 UNKNOWN，不把補零後的 finite 當成原始觀測。

## 歷史一致性、模型分數與歸因

固定前 **1,408/1,952 檔**、30 日 **41,450×190** 的 PARTIAL 診斷有 **22 欄不一致、168 欄完全相同**；五欄 TEJ 月營收一致。同一 fold2026 三 seed 的每日 Spearman 最低 **0.910294**、平均 **0.963798**，**未達 0.99**。全股票尚未完成，不能外推。 驗收門檻固定為每日 Spearman ≥0.99，沒有降低、調參或重訓。

凍結 shared＋原 TEJ 重建的 B190 與原 eval 在共同 W60 鍵有 **0 個 cell 差異**；三個 fold2026 seed 對原 eval 的 score 最大絕對差皆 **0**（各 25,501 列），模型 hash／COMPLETE manifest 均核對。原 prepared cache 對 unlagged E5 在子集合及完整指定 56,203 列皆 0 差異。這排除原 eval 欄序／模型載入／既有 lagus 的數值路徑錯配，不能排除未完成股票或原 helper upstream imputation。

22 欄分成：六個 US／商品／匯率 macro 欄；RS_60d 與 13 個 RS 歷史衍生欄；兩個 Holdings 欄。對齊 lagus 後仍存在，屬現行 raw 與原 prepared 的數值漂移，不是省略 lagus。RS 使用 TWII 多期報酬，歷史 macro 變動會沿 lag／rolling 傳播；Holdings 由 holdings 原始比例及五列差分形成。舊／新 helper 在相同 raw 的 26,659×48 對照全相同，不能把這次差異歸咎於其記錄訊息改動。現行 macro 與舊 prepared 原 macro hash 不同；單一舊 macro 替換 probe 亦只能減少、不能消除差異（見 macro_source_probe_unlagged_reference.json），所以不宣稱全部歷史 vintage 已唯一定位。Holdings／RS 每個差異 cell 的原始 vintage／upstream receipt 仍待接續追查，**UNKNOWN**，不另造來源填補。

全部 190 欄 missing-pattern 差異為 **0**；這只比較原 materializer／rolling 後的 missingness，不能把原 helper 補零誤當 raw 來源完備。逐列 lineage 保留此限制。

分數對照以相同 fold2026 權重為特徵一致性指標。另與原存檔 eval 分數直接比：2023 最低 0.838092／平均 0.893252，2024 最低 0.895644／平均 0.942934，2026 最低 0.910294／平均 0.945698；2023／2024 原存檔權重分別是 fold2023／fold2024，混含模型更換，不拿來單獨歸因特徵。fold2026 對 2023／2024 是已曝光且可能 in-sample 的工程比對，沒有績效／前瞻主張。

已完成的一變因 helper 檢查：由 Git `55e5ac25bd4bd4fdc7f563dfefe9f63c2e522161` 取出與 prepared identity 逐 hash 相同的舊 feature_engineer（只在記憶體編譯，未 checkout 或修改舊檔），固定現存 raw、原 OHLC quarantine、calendar、PIT override，對 1101／2330／2454／2603／2881 共 **26,659 列 × 48 欄，0 個差異 cell**。原／新 helper 的可見差異是 macro 品質告警／紀錄；這個結果不能外推為所有 raw 與歷史 vintage 相同。證據 `helper_equivalence.json`。

來源身分須分開：T2 的 14/20 不同針對 `Data/v7_through_20260911/processed_v6`；本次 DataFetch 路徑 `Data/processed_v6` 有 **17/20** 個整檔 hash 與 prepared 不同。整檔不同可能只是附加尾端，也可能改過歷史，必須由逐欄／逐鍵實際比較歸因，不能只看 hash 或漂亮的 rho。

診斷時發現 T2 簡化 observation mask 與原 prepared 的 OHLC quarantine 不等價：整個現存價格快照 8,885,542 列，簡化 mask 全部通過，原 OHLC 合理性 mask 有效 8,709,571 列，差 **175,971 列**。正式 F2 重播已改用原 `assess_prices`，未放寬 gate；未完成的工程試跑沒有 complete pointer，不作證據。此數字包含完整存量範圍，不宣稱全都位於本次 shared membership 或 30 日比較列。

## 最新存量交易日

2026-11-27，價格 **1,941 檔**，OHLCV 五個原欄當日皆有 1,941 個有限值；輸出 **BLOCKED／0 列**。實際採用的 adapter attempt 為 `latest-20261127-attempt-004/`，11 項來源 gate 原因；觀測日曆／股票清單只作這次 blocked smoke，不升格為合格 exchange calendar／universe。前兩個 `latest-adapter*` 目錄僅為工程試跑；其中一輪曾因期貨／選擇權 gate 使用錯欄名多出四項誤報，已用失敗回歸測試確認並修正，不採用那四項理由。

當日其他存量股票覆蓋：institutional 1,849、margin 1,877、PER/PBR 1,088（PER 有限 876）、securities 1,768、market value 1,933、daytrade 1,715。未假定差集都是錯誤或都可交易，對指定集合缺必要列時 fail closed。完整細項見 `latest.json`、該 attempt 的 manifest。

macro 最後有限日：TWII_Close 11/27、VIX／USD_TWD 11/26、SPX／TNX／Gold／Oil 11/25；11/27 除 TWII_Close 外六欄皆 NaN。即使來源有當日 Date，也不能以 helper 預設值／ffill 繼續。另有合格日曆、最新 membership／lifecycle、receipt／upstream 補值證據及 TEJ 日更接線 UNKNOWN。沒有輸出當日排名到公開位置。

## 公開月營收接法評估（未實作、未連網）

repo 已有 `fetcher.fetch_revenue_mops_direct(year,month)`：讀 MOPS 上市／上櫃 `nas/t21/{sii,otc}/t21sc03_{民國年}_{月}_0.html`，Big5、多個產業表 concat，`當月營收` 千元×1000，輸出 FinMind-compatible `revenue_raw`。本次只讀程式，沒有發出請求；TWSE 開放資料的現行線上 schema 未獲離線證據，不猜為已驗證接口。

| 第三步事件欄 | 可沿用的公開來源接法 | 尚缺／不能推定 |
|---|---|---|
| stock_id | 公司代號，保留字串與明示 market | 不能把現況四碼清單當歷史 membership |
| period | 營收年度／月份→該月月初，民國年明示轉換 | `revenue_raw.Date` 是次月 1 日，不是公告或 period |
| revenue / unit | 當月營收，保留原單位；有文件後千元→元 | 不讀去年／累計捷徑；不能從 country 推定單位或幣別 |
| available_date | 公司實際公告與可驗 receipt，按原時鐘生效 | 現 parser `create_time=''`；次月 10／13 日 catch-up 代理不是公告證據 |
| scope / currency | 保留合併／個體與幣別的原始 evidence | 現 revenue_raw schema 已丟失，不能直接硬填 TEJ scope |
| comparability_id | 有文件支持的口徑／幣別／單位／版本身分 | 不因數值相近就當作相容；未知保持 NaN |
| version / source_row | immutable response hash、逐列身分、first_seen／revision ledger | 現 MOPS catch-up keep-last 覆寫不能恢復首次公告版本 |

建議延用同一 `monthly_events` 計算器，另建立可證明 publication／receipt／scope／currency／unit／版本的事件 adapter，再用固定共同月／共同股票與 TEJ 五欄逐欄驗證。需保留自 2013 起可比較歷史；surprise 需要可用的過去 YoY，缺月不能用固定 15 個月保證足夠。未達同義／時間／版本 gate 前，公開源只能維持獨立研究候選，不能改第三步已凍結 TEJ 配方或以漂亮 IC 替代來源驗收。

## 驗證與交接

新增測試最終 **21/21 通過**（3.54 秒）；含欄序與原純函式小 fixture 逐欄一致、lagus 前 observed session／首日保留／非同日常數拒絕、缺來源日不回填、同日來源缺股票／payload、未來 raw 值／missingness 與營收事件不影響 prefix、OHLC quarantine、重複股鍵、日曆順序、原 reader 的 numpy 股軸／日期正規化、實際期貨／選擇權 schema 及 internal NaN→0 仍保留理由。省略 lagus 的 mutant 會使逐欄 fixture 明確 assertion fail（1 failed）。只跑本檔，沒有全套；14 個 warnings 為原 helper 的 pandas inplace deprecation。

時間上限內全欄 raw 重播完成 49/61 個股票區塊，沒有寫入全宇宙 complete pointer。固定採用原股軸前 1,408/1,952 檔作 PARTIAL 診斷（非依結果選股）；全市場 Return_5d／Return_20d／Volatility_20d 支援仍從全部 7,423,927 列 raw 重算，未用 shared oracle 補輸入。其餘未完成股票不列入逐欄及模型比較。`diagnostic_scope.json` 明記 `whole_universe_admitted=false`。完整歷史 CORE／cumsum prefix 保留：縮短歷史試驗曾出現 7 個 float32 cell 差異，最大 3.725e-9，已拒絕，沒有加 epsilon；最終完整 context probe 134,165 raw 列／915 selected 列逐 bit 相同。未 commit／push，新增檔為未追蹤候選；必須保留給協調者獨立檢查，不以工作樹 dirty 強行 commit。


- Completed：來源盤點、唯讀快照、adapter／測試、五欄月營收完整重建、cache／lagus／helper／context 數值補證及最新日 blocked smoke。
- Changed：兩個 tools、一個 tests、一份 report；Current_State／Authority_Map／Data／Features 四份導航。
- Decisions：不改凍結規格、不降低 0.99；全市場未完成維持 PARTIAL；原 lagus provenance 與 strict PIT STOP。
- Evidence：最終私有 manifest／validation 已建立，重驗 54 個來源／契約／模型參照、41,450×190 逐欄及 30 日 Spearman；狀態 VERIFIED_DIAGNOSTIC_ONLY、whole_universe_admitted=false、acceptance=false。21 tests passed／14 原 helper warnings；py_compile、git diff --check 通過；knowledge impact=WARNING（已檢查並更新四份導航）；knowledge health --ci exit 0、Overall WARNING（Governance／Authority Drift／Legacy Docs 既有警告；其餘 PASS）。
- Remaining：全 1,952 檔當前 raw 重播及完整 30 日驗收；最新日來源、日曆／universe／receipt／TEJ 日更資格。全套測試由協調者執行。
- Blockers：120 分鐘上限；macro 六欄當日缺值；原 lagus 腳本 provenance 未恢復。
- Next recommended action：依私有 manifest／完成區塊 inventory 接續剩餘 raw 重播，全宇宙完成後重新執行 compare／attribution／verify（本次 partial 已完成並封存，禁止覆寫此 attempt），獨立複核後交 Human 驗收；不可把 partial 或高 rho 升格可上線。
- Project memory updated：YES（Current_State／Data／Features）；Authority map updated：YES（prose 補證，無 machine authority 變更）。
- Git status：detached HEAD；4 modified knowledge＋4 untracked candidate files，保留待協調者審查。Commit：N/A（禁止）；Push：N/A（禁止）。
- Worktree：builder_live_f2，base／HEAD `4eb2f9fa425d02ef091203ef49a4ed0572cdccb5`；UNMERGED／NOT_DEPLOYED。
- Runtime/environment：WSL 本機 CPU、指定 pilot09 venv、CUDA disabled；20 檔固定快照；原正式 Data 唯讀；私有產物絕對路徑見上。


## 逐欄數值（固定 PARTIAL 子集合）

每欄完整比對與相關係數如下；NaN／常數的相關係數不強行填 0。機器原檔為私有 column_comparison.csv、shared48_comparison.csv、eval190_comparison.csv；本表 exact 為含同位置 NaN 的逐值相同，另存 bitwise_ratio。

| 欄位 | 完全相同比例 | 最大絕對差 | 相關係數 | 缺值型態差異 |
|---|---:|---:|---:|---:|
| Open | 1.000000000 | 0 | 1 | 0 |
| High | 1.000000000 | 0 | 1 | 0 |
| Low | 1.000000000 | 0 | 1 | 0 |
| Close | 1.000000000 | 0 | 1 | 0 |
| Volume | 1.000000000 | 0 | 1 | 0 |
| Return_1d | 1.000000000 | 0 | 1 | 0 |
| Return_5d | 1.000000000 | 0 | 1 | 0 |
| Return_20d | 1.000000000 | 0 | 1 | 0 |
| MA_20 | 1.000000000 | 0 | 1 | 0 |
| MA_60 | 1.000000000 | 0 | 1 | 0 |
| RSI_14 | 1.000000000 | 0 | 1 | 0 |
| ATR_14 | 1.000000000 | 0 | 1 | 0 |
| RS_5d | 1.000000000 | 0 | 1 | 0 |
| RS_20d | 1.000000000 | 0 | 1 | 0 |
| RS_60d | 0.384873341 | 0.0578124523 | 0.993881872 | 0 |
| Foreign_Buy | 1.000000000 | 0 | 1 | 0 |
| Foreign_Sell | 1.000000000 | 0 | 1 | 0 |
| Foreign_Net | 1.000000000 | 0 | 1 | 0 |
| Investment_Trust_Net | 1.000000000 | 0 | 1 | 0 |
| Dealer_Net | 1.000000000 | 0 | 1 | 0 |
| Margin_Purchase | 1.000000000 | 0 | 1 | 0 |
| Margin_Repay | 1.000000000 | 0 | 1 | 0 |
| Short_Sale | 1.000000000 | 0 | 1 | 0 |
| Short_Cover | 1.000000000 | 0 | 1 | 0 |
| Margin_Balance | 1.000000000 | 0 | 1 | 0 |
| Short_Balance | 1.000000000 | 0 | 1 | 0 |
| Day_Trade_Volume | 1.000000000 | 0 | 1 | 0 |
| KD_K | 1.000000000 | 0 | 1 | 0 |
| KD_D | 1.000000000 | 0 | 1 | 0 |
| OBV | 1.000000000 | 0 | 1 | 0 |
| Volatility_20d | 1.000000000 | 0 | 1 | 0 |
| Holdings_Large_Pct | 0.987285887 | 0.999899983 | 0.964246836 | 0 |
| Holdings_Large_Change | 0.987961399 | 0.00639999984 | 0.999999322 | 0 |
| Securities_Balance | 1.000000000 | 0 | 1 | 0 |
| Foreign_Holding_Pct | 1.000000000 | 0 | 1 | 0 |
| Market_Cap_Log | 1.000000000 | 0 | 1 | 0 |
| TWII_Return | 1.000000000 | 0 | 1 | 0 |
| SPX_Return | 0.363956574 | 0.0105796391 | 0.772353244 | 0 |
| VIX | 0.330349819 | 5.75 | 0.636590318 | 0 |
| TNX | 0.363932449 | 0.943999767 | 0.0610530407 | 0 |
| Gold_Return | 0.363956574 | 0.0287521649 | 0.516907401 | 0 |
| Oil_Return | 0.363956574 | 0.0669443011 | 0.520687616 | 0 |
| USD_TWD | 0.330349819 | 2.12409973 | 0.430335549 | 0 |
| Futures_OI_Foreign | 1.000000000 | 0 | 1 | 0 |
| Options_PC_Ratio | 1.000000000 | 0 | 1 | 0 |
| Fear_Greed | 1.000000000 | 0 | 1 | 0 |
| Business_Signal | 1.000000000 | 0 | 1 | 0 |
| FED_Rate | 1.000000000 | 0 | nan | 0 |
| Return_1d_lag1 | 1.000000000 | 0 | 1 | 0 |
| Return_1d_lag2 | 1.000000000 | 0 | 1 | 0 |
| Return_1d_lag5 | 1.000000000 | 0 | 1 | 0 |
| Return_1d_lag10 | 1.000000000 | 0 | 1 | 0 |
| Return_1d_lag20 | 1.000000000 | 0 | 1 | 0 |
| Return_1d_mean5 | 1.000000000 | 0 | 1 | 0 |
| Return_1d_mean20 | 1.000000000 | 0 | 1 | 0 |
| Return_1d_mean60 | 1.000000000 | 0 | 1 | 0 |
| Return_5d_lag1 | 1.000000000 | 0 | 1 | 0 |
| Return_5d_lag2 | 1.000000000 | 0 | 1 | 0 |
| Return_5d_lag5 | 1.000000000 | 0 | 1 | 0 |
| Return_5d_lag10 | 1.000000000 | 0 | 1 | 0 |
| Return_5d_lag20 | 1.000000000 | 0 | 1 | 0 |
| Return_5d_mean5 | 1.000000000 | 0 | 1 | 0 |
| Return_5d_mean20 | 1.000000000 | 0 | 1 | 0 |
| Return_5d_mean60 | 1.000000000 | 0 | 1 | 0 |
| Return_20d_lag1 | 1.000000000 | 0 | 1 | 0 |
| Return_20d_lag2 | 1.000000000 | 0 | 1 | 0 |
| Return_20d_lag5 | 1.000000000 | 0 | 1 | 0 |
| Return_20d_lag10 | 1.000000000 | 0 | 1 | 0 |
| Return_20d_lag20 | 1.000000000 | 0 | 1 | 0 |
| Return_20d_mean5 | 1.000000000 | 0 | 1 | 0 |
| Return_20d_mean20 | 1.000000000 | 0 | 1 | 0 |
| Return_20d_mean60 | 1.000000000 | 0 | 1 | 0 |
| RS_5d_lag1 | 1.000000000 | 0 | 1 | 0 |
| RS_5d_lag2 | 1.000000000 | 0 | 1 | 0 |
| RS_5d_lag5 | 1.000000000 | 0 | 1 | 0 |
| RS_5d_lag10 | 1.000000000 | 0 | 1 | 0 |
| RS_5d_lag20 | 1.000000000 | 0 | 1 | 0 |
| RS_5d_mean5 | 1.000000000 | 0 | 1 | 0 |
| RS_5d_mean20 | 1.000000000 | 0 | 1 | 0 |
| RS_5d_mean60 | 0.332303981 | 0.00309763104 | 0.99925146 | 0 |
| RS_20d_lag1 | 1.000000000 | 0 | 1 | 0 |
| RS_20d_lag2 | 1.000000000 | 0 | 1 | 0 |
| RS_20d_lag5 | 1.000000000 | 0 | 1 | 0 |
| RS_20d_lag10 | 0.841688782 | 0.0248861313 | 0.998785085 | 0 |
| RS_20d_lag20 | 0.522846803 | 0.0356471539 | 0.994863082 | 0 |
| RS_20d_mean5 | 1.000000000 | 0 | 1 | 0 |
| RS_20d_mean20 | 0.552641737 | 0.00448786095 | 0.999916047 | 0 |
| RS_20d_mean60 | 0.340120627 | 0.00541138649 | 0.999871579 | 0 |
| RS_60d_lag1 | 0.384969843 | 0.0608562231 | 0.992927353 | 0 |
| RS_60d_lag2 | 0.384607961 | 0.0608562231 | 0.992841384 | 0 |
| RS_60d_lag5 | 0.383401689 | 0.0608562231 | 0.99321052 | 0 |
| RS_60d_lag10 | 0.381471653 | 0.0608562231 | 0.995038232 | 0 |
| RS_60d_lag20 | 0.377901086 | 0.104578257 | 0.992387581 | 0 |
| RS_60d_mean5 | 0.383522316 | 0.0393679142 | 0.996987701 | 0 |
| RS_60d_mean20 | 0.374137515 | 0.0224238336 | 0.999473803 | 0 |
| RS_60d_mean60 | 0.353075995 | 0.0178968757 | 0.999583083 | 0 |
| RSI_14_lag1 | 1.000000000 | 0 | 1 | 0 |
| RSI_14_lag2 | 1.000000000 | 0 | 1 | 0 |
| RSI_14_lag5 | 1.000000000 | 0 | 1 | 0 |
| RSI_14_lag10 | 1.000000000 | 0 | 1 | 0 |
| RSI_14_lag20 | 1.000000000 | 0 | 1 | 0 |
| RSI_14_mean5 | 1.000000000 | 0 | 1 | 0 |
| RSI_14_mean20 | 1.000000000 | 0 | 1 | 0 |
| RSI_14_mean60 | 1.000000000 | 0 | 1 | 0 |
| ATR_14_lag1 | 1.000000000 | 0 | 1 | 0 |
| ATR_14_lag2 | 1.000000000 | 0 | 1 | 0 |
| ATR_14_lag5 | 1.000000000 | 0 | 1 | 0 |
| ATR_14_lag10 | 1.000000000 | 0 | 1 | 0 |
| ATR_14_lag20 | 1.000000000 | 0 | 1 | 0 |
| ATR_14_mean5 | 1.000000000 | 0 | 1 | 0 |
| ATR_14_mean20 | 1.000000000 | 0 | 1 | 0 |
| ATR_14_mean60 | 1.000000000 | 0 | 1 | 0 |
| Volatility_20d_lag1 | 1.000000000 | 0 | 1 | 0 |
| Volatility_20d_lag2 | 1.000000000 | 0 | 1 | 0 |
| Volatility_20d_lag5 | 1.000000000 | 0 | 1 | 0 |
| Volatility_20d_lag10 | 1.000000000 | 0 | 1 | 0 |
| Volatility_20d_lag20 | 1.000000000 | 0 | 1 | 0 |
| Volatility_20d_mean5 | 1.000000000 | 0 | 1 | 0 |
| Volatility_20d_mean20 | 1.000000000 | 0 | 1 | 0 |
| Volatility_20d_mean60 | 1.000000000 | 0 | 1 | 0 |
| Volume_lag1 | 1.000000000 | 0 | 1 | 0 |
| Volume_lag2 | 1.000000000 | 0 | 1 | 0 |
| Volume_lag5 | 1.000000000 | 0 | 1 | 0 |
| Volume_lag10 | 1.000000000 | 0 | 1 | 0 |
| Volume_lag20 | 1.000000000 | 0 | 1 | 0 |
| Volume_mean5 | 1.000000000 | 0 | 1 | 0 |
| Volume_mean20 | 1.000000000 | 0 | 1 | 0 |
| Volume_mean60 | 1.000000000 | 0 | 1 | 0 |
| Foreign_Net_lag1 | 1.000000000 | 0 | 1 | 0 |
| Foreign_Net_lag2 | 1.000000000 | 0 | 1 | 0 |
| Foreign_Net_lag5 | 1.000000000 | 0 | 1 | 0 |
| Foreign_Net_lag10 | 1.000000000 | 0 | 1 | 0 |
| Foreign_Net_lag20 | 1.000000000 | 0 | 1 | 0 |
| Foreign_Net_mean5 | 1.000000000 | 0 | 1 | 0 |
| Foreign_Net_mean20 | 1.000000000 | 0 | 1 | 0 |
| Foreign_Net_mean60 | 1.000000000 | 0 | 1 | 0 |
| Investment_Trust_Net_lag1 | 1.000000000 | 0 | 1 | 0 |
| Investment_Trust_Net_lag2 | 1.000000000 | 0 | 1 | 0 |
| Investment_Trust_Net_lag5 | 1.000000000 | 0 | 1 | 0 |
| Investment_Trust_Net_lag10 | 1.000000000 | 0 | 1 | 0 |
| Investment_Trust_Net_lag20 | 1.000000000 | 0 | 1 | 0 |
| Investment_Trust_Net_mean5 | 1.000000000 | 0 | 1 | 0 |
| Investment_Trust_Net_mean20 | 1.000000000 | 0 | 1 | 0 |
| Investment_Trust_Net_mean60 | 1.000000000 | 0 | 1 | 0 |
| Dealer_Net_lag1 | 1.000000000 | 0 | 1 | 0 |
| Dealer_Net_lag2 | 1.000000000 | 0 | 1 | 0 |
| Dealer_Net_lag5 | 1.000000000 | 0 | 1 | 0 |
| Dealer_Net_lag10 | 1.000000000 | 0 | 1 | 0 |
| Dealer_Net_lag20 | 1.000000000 | 0 | 1 | 0 |
| Dealer_Net_mean5 | 1.000000000 | 0 | 1 | 0 |
| Dealer_Net_mean20 | 1.000000000 | 0 | 1 | 0 |
| Dealer_Net_mean60 | 1.000000000 | 0 | 1 | 0 |
| Margin_Balance_lag1 | 1.000000000 | 0 | 1 | 0 |
| Margin_Balance_lag2 | 1.000000000 | 0 | 1 | 0 |
| Margin_Balance_lag5 | 1.000000000 | 0 | 1 | 0 |
| Margin_Balance_lag10 | 1.000000000 | 0 | 1 | 0 |
| Margin_Balance_lag20 | 1.000000000 | 0 | 1 | 0 |
| Margin_Balance_mean5 | 1.000000000 | 0 | 1 | 0 |
| Margin_Balance_mean20 | 1.000000000 | 0 | 1 | 0 |
| Margin_Balance_mean60 | 1.000000000 | 0 | 1 | 0 |
| Short_Balance_lag1 | 1.000000000 | 0 | 1 | 0 |
| Short_Balance_lag2 | 1.000000000 | 0 | 1 | 0 |
| Short_Balance_lag5 | 1.000000000 | 0 | 1 | 0 |
| Short_Balance_lag10 | 1.000000000 | 0 | 1 | 0 |
| Short_Balance_lag20 | 1.000000000 | 0 | 1 | 0 |
| Short_Balance_mean5 | 1.000000000 | 0 | 1 | 0 |
| Short_Balance_mean20 | 1.000000000 | 0 | 1 | 0 |
| Short_Balance_mean60 | 1.000000000 | 0 | 1 | 0 |
| Day_Trade_Volume_lag1 | 1.000000000 | 0 | 1 | 0 |
| Day_Trade_Volume_lag2 | 1.000000000 | 0 | 1 | 0 |
| Day_Trade_Volume_lag5 | 1.000000000 | 0 | 1 | 0 |
| Day_Trade_Volume_lag10 | 1.000000000 | 0 | 1 | 0 |
| Day_Trade_Volume_lag20 | 1.000000000 | 0 | 1 | 0 |
| Day_Trade_Volume_mean5 | 1.000000000 | 0 | 1 | 0 |
| Day_Trade_Volume_mean20 | 1.000000000 | 0 | 1 | 0 |
| Day_Trade_Volume_mean60 | 1.000000000 | 0 | 1 | 0 |
| mkt_Return_5d_mean | 1.000000000 | 0 | 1 | 0 |
| mkt_Return_5d_std | 1.000000000 | 0 | 1 | 0 |
| mkt_Return_5d_pos | 1.000000000 | 0 | 1 | 0 |
| mkt_Return_20d_mean | 1.000000000 | 0 | 1 | 0 |
| mkt_Return_20d_std | 1.000000000 | 0 | 1 | 0 |
| mkt_Return_20d_pos | 1.000000000 | 0 | 1 | 0 |
| mkt_Volatility_20d_mean | 1.000000000 | 0 | 1 | 0 |
| mkt_Volatility_20d_std | 1.000000000 | 0 | 1 | 0 |
| mkt_Volatility_20d_pos | 1.000000000 | 0 | 1 | 0 |
| monthly_yoy | 1.000000000 | 0 | 1 | 0 |
| monthly_mom | 1.000000000 | 0 | 1 | 0 |
| monthly_cumulative_yoy | 1.000000000 | 0 | 1 | 0 |
| monthly_high12 | 1.000000000 | 0 | 1 | 0 |
| monthly_surprise | 1.000000000 | 0 | 1 | 0 |

## 每日模型秩相關（同 fold2026 三 seed，PARTIAL）

| 日 | 共同 W60 列 | ensemble Spearman | seed17 | seed29 | seed43 |
|---|---:|---:|---:|---:|---:|
| 2023-02-17 | 1271 | 1.000000000 | 1.000000000 | 1.000000000 | 1.000000000 |
| 2023-03-10 | 1279 | 1.000000000 | 1.000000000 | 1.000000000 | 1.000000000 |
| 2023-06-27 | 1301 | 1.000000000 | 1.000000000 | 1.000000000 | 1.000000000 |
| 2023-09-27 | 1278 | 1.000000000 | 1.000000000 | 1.000000000 | 1.000000000 |
| 2023-11-06 | 1264 | 1.000000000 | 1.000000000 | 1.000000000 | 1.000000000 |
| 2024-03-25 | 1326 | 1.000000000 | 1.000000000 | 1.000000000 | 1.000000000 |
| 2024-05-24 | 1344 | 1.000000000 | 1.000000000 | 1.000000000 | 1.000000000 |
| 2024-06-11 | 1344 | 1.000000000 | 1.000000000 | 1.000000000 | 1.000000000 |
| 2024-06-19 | 1347 | 1.000000000 | 1.000000000 | 1.000000000 | 1.000000000 |
| 2024-12-02 | 1318 | 0.999987273 | 0.999999969 | 0.999972106 | 0.999933378 |
| 2026-08-17 | 1285 | 0.940907570 | 0.895460743 | 0.959101309 | 0.921679465 |
| 2026-08-18 | 1285 | 0.951455934 | 0.937223794 | 0.956927369 | 0.926718410 |
| 2026-08-19 | 1282 | 0.950747231 | 0.934658615 | 0.959229422 | 0.929292613 |
| 2026-08-20 | 1281 | 0.951511598 | 0.925487611 | 0.963437699 | 0.937716039 |
| 2026-08-21 | 1281 | 0.940236387 | 0.913638655 | 0.960477068 | 0.920613769 |
| 2026-08-24 | 1281 | 0.936540547 | 0.909401671 | 0.952584504 | 0.918080546 |
| 2026-08-25 | 1279 | 0.931303105 | 0.904574500 | 0.951887484 | 0.916027791 |
| 2026-08-26 | 1279 | 0.943401442 | 0.903268513 | 0.962578783 | 0.936709209 |
| 2026-08-27 | 1277 | 0.950317381 | 0.923105223 | 0.952671625 | 0.949937972 |
| 2026-08-28 | 1277 | 0.956109545 | 0.924294540 | 0.959790312 | 0.951231941 |
| 2026-08-31 | 1275 | 0.967880046 | 0.939770516 | 0.965690762 | 0.965686849 |
| 2026-09-01 | 1274 | 0.961675136 | 0.925116482 | 0.964313207 | 0.954549775 |
| 2026-09-02 | 1274 | 0.954295227 | 0.925585752 | 0.964107701 | 0.936870936 |
| 2026-09-03 | 1270 | 0.952090674 | 0.925821266 | 0.963534250 | 0.923368373 |
| 2026-09-04 | 1269 | 0.941261745 | 0.897820278 | 0.959634828 | 0.920884871 |
| 2026-09-07 | 1269 | 0.946359216 | 0.902461203 | 0.955782373 | 0.930752702 |
| 2026-09-08 | 1268 | 0.980968614 | 0.974473596 | 0.979072618 | 0.973035487 |
| 2026-09-09 | 1267 | 0.930199826 | 0.893208715 | 0.957469653 | 0.899031833 |
| 2026-09-10 | 1264 | 0.916400517 | 0.880768242 | 0.943030482 | 0.891228372 |
| 2026-09-11 | 1264 | 0.910293752 | 0.875294535 | 0.931320222 | 0.888962249 |
