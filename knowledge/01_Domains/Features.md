## 個股修訂重播的數值邊界 — 2026-12-08

[個股修訂報告](../../reports/live_reference_incremental_stock_20261208.md)記每股repair boundary與macro boundary取較早者，保留更早sealed prefix，完整重算相交price segment；最近20個observed sessions是full／repair政策，不是EWM／KD／OBV的lookback。實際prefix byte guard發現非因果fallback改動則整股full，原PIT size override、lagus、完整市場截面B190與monthly表示不改。位元oracle必須同key軸／feature order／monthly identity，任何差異STOP；工程一致性不能升格source PIT或交易readiness。`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。

## Macro 修訂邊界的數值依賴 — 2026-12-03

[增量 macro 報告](../../reports/live_reference_incremental_macro_20261203.md)沿原 feature_engineer 證明：價格 EWM／KD／OBV 等在 `_merge_macro` 之前計算；macro 影響其 12 欄輸出及後續 RS_5d／20d／60d，不回饋價格遞迴狀態。候選沒有拆欄近似，而是由修訂日決定所需 segment，保留該完整 segment 重算全部 raw48，保留更早的 sealed rows。原 PIT size、lagus 與完整市場截面 B190 不改。Business／FED fallback 如改變更早 prefix，實際 byte guard 轉整股 full。這是工程候選 `UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`，不提升 source PIT／execution 證據。

## P4e F-53 裁定前處理 — 2026-11-30

[協調者裁定](../../tasks/decision-p4e-freeze-20261130.md)明定base48完全重用P4d rankgauss，含macro36:48歸零；monthly5才做fit-only median／center／population std，單欄常數整折設0並列名、五欄全常數STOP。候選[contract](../../tasks/p4e-contract-20261130.json) SHA `97a59fb0…`與[工程報告](../../reports/p4e_engineering_20261130.md)記12折無營收常數、complete matrix `73d2682d…`、真frozen輸入及小型真價格重播擾動。凍結spec不變，舊base48常數STOP僅歷史診斷；不把因果重播認證為完整raw48／publication receipt／source PIT／universe證據。`ENGINEERING_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。

## 每日參考 B190 與既有 lagus 補證 — 2026-11-28

[F2 adapter](../../tools/live_reference_features.py)沿用原 raw reader／OHLC quarantine／gap_safe_features／PIT size override／matrix materializer／c0plus／TEJ monthly_events。原 shared X 還含七個 US／商品／匯率／Fear_Greed 欄的前 observed session 轉換；從 unlagged E5 重建全 7,423,927×48 後檔案 SHA 精確等於凍結 shared。此前 T1/T2 同曆日解讀限 raw／prepared，不能用來認定實際已 lagus 的第三步 X 同日讀入美國值。原 lagus 腳本 provenance 仍 STOP，沒有放寬 strict PIT 或另開 lag-US 家族。

[F2 報告](../../reports/live_reference_f2_20261128.md)把現行 raw 來源差異、缺值、既有 lagus 接線與模型版本分開。當日來源缺日期／payload／必要股鍵即 BLOCKED，既有 lag 不是缺源替代；internal base48 非有限值的原補零規則另保留 lineage。原 185＋5 欄序、全部股票市場截面與月營收事件時鐘不變，候選 `UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`，全欄 raw 僅完成 49/61 區塊，1,408/1,952 檔診斷為 PARTIAL；市場價格聚合仍使用全部股票 raw 重算。完整現行來源驗收仍待完成。

F2 固定子集合 30 日 41,450×190：168 欄相同、22 欄不同；同 fold2026 三 seed 每日 Spearman 最低 0.910294／平均 0.963798，未達固定 0.99。原 shared 重建 B190 對 eval 0 差異、原 2026 分數重現差 0；現行來源漂移仍待完整 universe／vintage 追查，NOT_ACCEPTED。

## 第三步價格水準與來源時鐘稽核 — 2026-11-28

36個 matched CPU refits 依固定門檻為早期MINOR（IC下降0.007036）、後期NOT_MATERIAL（下降−0.002744），未達material≥0.02。指定15欄無尺度化不能解釋原IC的大部分；不因此推定其他來源無洩漏。原shared端到端擾動仍未重現，僅現存來源48欄子建構15/15 bitwise通過；14/20來源整檔及helper hashes與舊prepared identity不同。

[稽核報告](../../reports/leak_audit_20261128.md)逐欄追 shared 48 欄：實際由未縮放 prepared cache 經 `build_arrays` 取欄／join／float32／補零，X 保留還原價水準；manifest 的 causal scaling 文字不能單獨證明實際縮放。Open／High／Low／Close／MA_20／MA_60／ATR_14 及 ATR 的 lag／mean 共15欄存在價格量綱。稽核無尺度臂以當日還原 Close 除該15欄，保留其他欄並新增實際成交均價 log，僅新 artifact；原48欄與第三步 bundle bytes 不變。

同曆日 SPX／VIX／TNX 晚於台股 t 收盤；若改採翌日開盤前計算，仍需收到時間證據。Holdings 以 Week 同日 join，沒有真正公布日 lag；Business 本來源走月初＋2月 fallback，非 primary publication date；外資／投信／融資融券與 Fear_Greed／其他 macro receipt 仍未認證。固定快照因果擾動不會消除來源已含的未來公司行動。詳見報告 T1–T3，不更改既有 frozen 配方或 strict PIT gate。`RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。

## 第四步 4a 模型欄序與 UNKNOWN 家數 — 2026-11-27

[凍結契約](../../tools/step4.py)及[工程報告](../../reports/step4_engineering_20261127.md)將第三步B 190欄作A，依序獨立追加1a `peer_return/return_peer_count/market_return`或1b `revenue_spillover/revenue_peer_count`，不加入audit欄。peer-v3來源唯讀、按日股鍵左接；分類／研究在市未知及缺join的家數為NaN，已知集合不足三家仍保留實際數，目標營收可用後僅spillover回NaN。不以NaN刪共同鍵，不重抽樣、不計IC。

每折每seed fit／eval新增欄至少兩個有限且具變異，1b無額外覆蓋率門檻；無支援STOP。Q-A不建歷史季報矩陣；190欄基線／5新欄以components共用，避免逐臂複製。本輪為**UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED**工程候選，來源known_at UNKNOWN、strict PIT STOP、6161排除及v3研究在市限制不變，不改第三步／正式48欄或production authority。

## 同業代理 v3 聯集在市研究候選 — 2026-11-27

[v3報告](../../reports/peer_proxies_data_v3_20261127.md)／[彙總](../../reports/peer_proxies_data_v3_20261127.json)記Human核准的協調者研究設計：明示TSE／OTC上市日取最早者（當日含）至下市日前（當日不含），不分交易所，v3不用任何市場變更欄。ROTC／GISA／首次掛牌名稱或日期本身不建立資格；保留日期／snapshot衝突fail closed。此段更新下方同業v1／v2的目前研究市場規則；舊結果仍為歷史紀錄，不改WP1或正式universe／48欄／P4d／其他bundle authority。

同一5,805,094候選日股，1a=5,260,246、1b=299,486，TEJ未知9,415；原始在市缺價1.2323%、有價不在市5.0050%，缺價原因UNKNOWN，不以缺價排除成員或推定下市。OTC→TSE十家五十觀測連續在市，v2規則與代理逐列留對照。產業啟用日／≥3家／排除自身、價格與營收可用時鐘不變。**RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED；known_at UNKNOWN、strict PIT STOP**。逐列僅本worktree `.artifacts/peer/`；價格日期聯集、來源版本／publication／公司行動／完整universe仍未認證，沒有標籤／blind／IC。驗證見報告，待獨立review與Human acceptance。

## WP3 同版本 mask 重建補證候選 — 2026-11-26

[報告](../../reports/forward_wp3_mask_20261126.md)：同一份prepared cache／universe tree重呼原`build_arrays`在補0前取finite mask；roadmap七欄lag配方重現之X與P1實際9778392d…完整file bytes一致，重建mask含2,453,171 false cells且F-layout SHA精確符合舊manifest004771dd…。mask不是舊檔複用、全1或zero-filled X推回；原轉換腳本仍缺，故只為provenance-limited候選，不賦予上游預設值／raw observation／strict PIT真實性。

原C0+ dense／lagged／rolling helpers與相同market expressions完整axis逐欄寫F memmap，建立7,423,927×185 immutable工程reference；3種合成chunk全bytes／NaN相同、256真實列全185欄重查及全部snapshot hashes通過。fold_2026 splits與原W60 eligibility保留，既有P1 scores原樣opaque封存，未載入y5／y10陣列或用成熟labels篩features。UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED、forward_admitted=false；未驗真實每日append／score鍵與model語義，不變更48欄、任何歷史artifact／來源／production authority。獨立review與Human acceptance待辦；舊WP3缺mask描述保留為當時歷史觀測。

## P2 WP3 immutable feature-only候選 — 2026-11-26

[工具](../../tools/forward_wp3.py)／[測試](../../tests/test_forward_wp3.py)只消費已causal prepared的frozen48欄，重用原C0+完整prefix建185欄；固定calendar／roster reduction axis，不用尾60日重設cumsum。追加前完整重驗父／delta identity，舊keys／X／mask／dtype／splits／eligibility／185欄與opaque既有scores bytes必須一致；labels另版，不讀未來labels或用label成熟篩日列。partial／重複／錯identity拒絕，未實作daily raw→prepared來源或WP4 pointer／recovery。CPU_ENGINEERING_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED，152項合成／相關測試與2 source mutations屬作者自查。

真實完整reference **STOP**：prepared缺原始masks.npy，zero-filled X無法反推；X實測identity符合外層P4 dataset inventory，內層舊manifest另列不同版本。一次唯讀hash／RSS evidence見[報告](../../reports/forward_wp3_20261126.md)；真實185欄與daily延伸未驗，不能推定PIT／來源准入或放寬舊bytes gate。沒有修改正式48欄schema、歷史artifact、Data、P4d或第三步bundle。

## 同業代理工作包3／歷史分類 v2 — 2026-11-27 交付名

[v2報告](../../reports/peer_proxies_data_v2_20261127.md)／[彙總](../../reports/peer_proxies_data_v2_20261127.json)／[實作](../../tools/peer_proxies.py)是no-commit **UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED** 候選；[v1](../../reports/peer_proxies_data_20261126.md)保留歷史紀錄。Human確認TEJ／TSE產業變更欄是新分類、前一次最近、日期為啟用日，從首次分類分段重建；最新值／時序／完整性／文件範例衝突留缺，不倒填現況。TEJ變更者1024檔最新值皆相符；23檔變更早於首次掛牌、87檔初始／現況不明、6161文件核對5項不符留缺。市場1591檔有131最新值不一致，方向仍UNKNOWN，有市場變更者不推定市場資格；入口只認TSE／OTC上市日，下市當日保守排除。

1a仍以t當期同業排除本股，聚合t−1／t−2完整session raw收盤價差，至少3家；市場等權另存。1b僅上一完整曆月，首次單月值配去年同月，兩期發布日之後首session收盤才可用，目標可用即回缺，至少3家；跨2013/01口徑NaN。3392 sessions／5,805,094候選日股鍵，1a=1,386,995、1b=56,481；市場已知2,043,542不變，條件式覆蓋不等於全市場完整。逐列與原因只存私有 `.artifacts/peer/`，不改48欄、正式Data／P4d／其他bundle。**known_at UNKNOWN、研究歷史分類、strict PIT STOP**；日曆、raw公司行動、營收歷史版本及市場來源限制仍保留，無標籤／blind／IC，待獨立review及Human acceptance。

## Step3c 來源待 Human 決定／完整性修補 — 2026-11-26

[Step3c報告](../../reports/step3_engineering_20261126.md)取代下方Step3b目前PASS主張。歷史版本gate為HUMAN_DECISION_REQUIRED，strict前瞻仍STOP；無Human接受、fits或IC／績效。跨來源291,847配對中291,360差<0.1%，446差>1%，只證明數值／單位一致而非首次版本或publication PIT。adapter一致列標NTD_BY_CROSS_SOURCE_AGREEMENT，其餘UNIT_UNVERIFIED／NaN；版本0只是匯出重播序，不是首次版認證，合併可比性仍是待Human接受的假設。完整72-job schema、原始來源manifest SHA、job陣列身分、prediction必備與凍結labels／keys／session驗證皆屬UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED工程候選；實際驗證及限制見報告，不改正式Data或既有48欄。下一步為獨立重審及Human明確選擇，不能自動啟動研究。

## Step3b 協調者裁定與歷史bundle候選 — 2026-11-26

[報告Step3b](../../reports/step3_engineering_20261126.md)記錄Claude A–D裁定（待獨立審查）：pin TEJ原始欄位文件，限2013/01起首次單月與發布日，NTD千元轉元，跨2012比較／非NTD為NaN且禁用去年／累計匯出欄。逐列h20、五欄、48欄原矩陣、日曆／價格／成員、185/190共用列、抽樣及版本／程式身分只在指派worktree `.artifacts/step3/` 凍結；runner bundle不符STOP。這是歷史完整價格研究股票之CPU工程准入候選；strict前瞻仍STOP，UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED，不改既有48欄或正式Data，不執行或查看IC／績效。下方Step3a source STOP及未materialize為當時歷史觀測，本輪實跑結果以報告為準。

## Step3 五欄工程候選 — 2026-11-26

[Step3 工程報告](../../reports/step3_engineering_20261126.md)與[合成測試](../../tests/test_step3.py)涵蓋首次單月值重建 YTD、發布日後首 session 收盤、同 session 穩定重播、舊月晚到、版本碰撞 STOP、缺月及跨年起點。`tools/step3_runner.py` 重用原 `c0plus.build_features`，185／190 欄共同部分逐鍵逐值核對；缺值原因與去重來源鏈另存 metadata，不加研究特徵。候選 UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED；沒有正式營收特徵 materialization 或 source admission，版本／幣別／合併口徑 gate 仍 STOP，不改既有48欄。

# Features

## Metadata

- Status: `CANONICAL_DOMAIN_NOTE`
- Owner: MarketMamba maintainers
- Last reviewed: 2026-09-20
- Authority topics: corrected feature contract, ordering, scaling, graph/industry policy
- Update triggers: feature manifest or scaling-policy change

## Purpose

Describe the current corrected feature boundary and distinguish it from legacy V6 and experimental feature sets.

## Current Boundary

The corrected V7 baseline is `E5-PIT-Clean-v1` with exactly 48 ordered features. The feature-order SHA-256 is `7d75d4a74c7802e70e9ca88c13f7c2169a4b4fb974847d907c774e82a9da9696`. Group dimensions are `[15, 20, 1, 12]`.

## Authority

The feature manifest and corrected policy at `fix/v7-historical-pit-reconstruction@e3bce91` are authoritative. Model contracts consume that exact order; prose and old notebooks do not redefine it.

## Inputs

Canonical market, macro, flow, and eligible company data whose PIT status satisfies the data policy.

## Outputs

An ordered 48-column feature matrix plus matrix/contract identities used by training and resume validation.

## Current Implementation

- Explicit graph features: disabled.
- Current-industry backfill: disabled.
- Industry neutralization: disabled.
- Macro scaling: causal expanding z-score.
- Cross-sectional features: per-session scaling.
- Financial fields without adequate publication-time coverage were removed.
- `Market_Cap_Log` remains admitted under the corrected policy.

The dropped financial set includes `PER`, `PBR`, `Revenue_MoM`, `Revenue_YoY`, `EPS`, `EPS_Surprise`, `Gross_Margin`, `ROE`, `Book_Value`, `Dividend_Yield_Fwd`, and `Free_Cash_Flow`.

## Evidence Classes

- Manifest order/hash: binding machine contract.
- Matrix identity: completed materialization evidence.
- Feature analysis report: diagnostic only unless incorporated into a manifest.

## Current vs Legacy / Research

Legacy counts of 56 (V6.1), 59 (V6.2 tracked runtime), and 66 (isolated baselines) describe different contracts. They must not be compared as though column membership and preprocessing were unchanged.

## Invariants

- Exact names, order, transforms, and missing-value behavior travel together.
- Reuse a persisted matrix only when data and feature identities match.
- No graph or industry feature may silently re-enter through preprocessing.
- Downstream admission must fail closed on contract mismatch.

## Known Limitations

The manifest records `value_table_status=NOT_EMITTED_DOWNSTREAM_ADMISSION_BLOCKED`; downstream use still depends on the appropriate admission gate and completed artifact identity.

## Do Not Use / Do Not Mix

- Do not substitute a legacy 56/59/66-column matrix.
- Do not infer current membership from similarly named columns.
- Do not rebuild an unchanged matrix merely because a Colab runtime restarted.

## Important Paths

- `fix/v7-historical-pit-reconstruction@e3bce91:research/v7/corrected-baseline-v1/feature-manifest.json`
- `fix/v7-historical-pit-reconstruction@e3bce91:research/v7/corrected-baseline-v1/policy.json`
- Replication contract: `feature/v7-e1-rolling-origin-refresh@044eef7:research/v7/corrected-e5-replication-v1/incumbent-contract.json`

## Related Domains

[Data](Data.md), [Models](Models.md), [Training](Training.md), [Research](Research.md)

## Update Triggers

Update whenever feature membership/order, transforms, graph policy, industry treatment, or matrix identity rules change.

**2026-09-22 source identity:** The frozen 48-feature manifest is copied byte-identically into development main for research-source tests; the original branch/commit and blob are recorded in `research/v7/source-adoption-register-20260922.json`. Feature order and semantics are unchanged.

## Window05 source integrity audit — 2026-10-23

Branch-local source audit finds unresolved release-time/vintage/missing-default
risks; exact48membership/scaling contract stays frozen. VERIFIED0/CONDITIONAL21/
UNKNOWN27/INVALID0 refers to end-to-end audit certainty, not new formal feature
admission or historical result reclassification. Empirical payload quality UNKNOWN.
Unverified date-only macro availability blocks dependent real-data factor analysis.
[Report](../../reports/v7_window05_feature_integrity.md),
[matrix](../../research/v7/window05-feature-integrity.json). UNMERGED/NOT_DEPLOYED.

Window05 F1 shortlist is PROPOSED: Abnormal Volume and conditional Foreign Flow
Intensity. Research-only timestamp-gated formulas and9synthetic tests provide no
RankIC/admission evidence. Existing RS20 and reversal of Return1d are redundant
under equal raw-data conventions. Real diagnostics remain BLOCKED by F0 evidence.
[Report](../../reports/v7_window05_market_candidates.md).
## F3 lagus 與週頻 gate — 2026-11-29

終局：獨立raw近21日、最近20日38,439×190皆bitwise差異0；但9/20兩列污染observed calendar令最新W60=0，不能由數值一致推定合格日曆或可服務。保留原60-session gate，未公開不合格診斷分數，詳F3報告。

[adapter](../../tools/live_reference_features.py)的 session-aware `source_gate`先用原 `_merge_macro`，再用原 lagus primitive取前 observed session，保留美國假日／NaN的原helper數值行為；其餘台灣daily payload規則保留。週頻集保直接驗原 `_merge_holdings` fillna(0)之前的availability，僅在當前連續有效價格segment前填；月頻沿用原TEJ event生效與ffill，不要求每日公告。沒有calendar的舊source_reasons只供raw inventory，不能作推論准入。

[F3報告](../../reports/live_reference_f3_20261129.md)記錄完整7,423,927×48 byte oracle重跑相同；原helper預設值不認證receipt或PIT。新資料B190最近20日一致性與模型驗收以私有complete artifacts為準，候選 `UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`，不取代原研究欄序或spec。
## P4e derived F-53 序列與常數欄 STOP — 2026-11-30

[凍結規格](../../tasks/spec-p4e-gru-h20-ensemble-20261130.md)、[machine contract](../../tasks/p4e-contract-20261130.json)、[工程報告](../../reports/p4e_engineering_20261130.md)：48個frozen原值加Step3五欄營收，每個W60 timestep用當日as-of值，嚴格晚於發布日首session收盤才可用，不把終點值回填。fit終點W60聯集擬合median／mean／population std，不套P4d macro歸零；整欄無觀測變異STOP。250份parent檔與12折keys／labels-mask、營收回放已核驗，2015聯集473,024列六個基礎欄無變異，沒有complete F-53 identity。合成未來價格／營收擾動的prefix bitwise不替代既有F2／F3完整shared lagus byte oracle，也不認證strict PIT；不以較舊規格文字推翻實際已lagus補證。舊零值、publication／receipt、市值、universe與execution限制保留；只新增未提交研究工程候選，不改既有來源或production authority。
