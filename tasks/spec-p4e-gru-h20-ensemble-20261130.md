# P4e：GRU h20 與不同類型模型的整合排名

**FROZEN 2026-11-30（Human：「P4e 照建議」）；選項見 `tasks/decision-p4e-freeze-20261130.md`。不是上線授權。** 文件身分 `p4e-gru-h20-ensemble-20261130`，2026-11-30。`EXPOSED_DESCRIPTIVE_ONLY / E2 RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。起草完成不等於 Human acceptance。本輪只寫規格與 knowledge 導航，不計算 IC／報酬，不讀新分數、blind 或正式 Data，不啟動 GPU、Colab、網路、排程或其他 agent，不 commit／push／merge。

## 1. 問題、來源與建立前盤點

Human 有兩個目的：(1) 了解目前未知的神經網路 h20 表現；(2) 為 B190 參考線加入不同類型模型，檢驗多模型整合排名是否值得維護。**H-E2（整合相對 B190 的增量）是產品問題；H-E1（GRU 單模型相對 B190）協助解釋。GRU 不必單獨勝出才可能有互補性，模型類型不同也不保證有多樣性。** 本案不評交易獲利。

依序核對 Current State、Authority Map、CLAUDE.md、Training／Research／Models／Features／Labels domain，以及 leakage／Colab 清單。沿用既有 `tasks/` 存規格，兩份 project map 存導航；P4d 是 h5 容量／種子研究，第三步是樹模型營收比較，均不能改寫成 GRU h20 契約，所以新增獨立文件，不建新目錄、程式、產物樹或 worktree。

主要來源（數字僅引用既有報告）：

- [P4d stage1 報告](../reports/p4d_stage1_results_20261130.md) §A／B、資源診斷：[P4d 規格](spec-p4d-equal-tuning-20261125.md)與 [stage1 machine contract](p4d-stage1-contract-20261125.json)。加寬改善 IC5，d256×2 是已測容量中最佳且曲線尚未顯示飽和；加深較差，種子效益小且非單調。這不是 h20 證據，d512 的收益未知，完整 P4d 家族仍 DEFERRED。
- [第三步凍結規格](spec-step3-monthly-revenue-h20-20261126.md)與[結果](../reports/step3_results_20261126.md)：B190 平均 IC20 為 2015–2020 的 **0.16291603**、2021–2026 的 **0.15198103**。這是有來源／選樣限制的已曝光歷史，不作本案預期績效或驗收保證。
- [參考線決定](decision-live-reference-20261128.md)、[參考線計畫 §D](plan-live-reference-20261128.md#d-多模型獨立排序與整合排名)：同 horizon、target、時鐘，seed 層先合成，模型層再等權；不可把同一基線重 fit 當成新模型一票。
- [洩漏稽核](../reports/leak_audit_20261128.md)、[F3c／F3d 報告](../reports/live_reference_f3c_20261129.md)：歷史 frozen 與現行來源另立身分，不推定重播相等。
- [Human Colab 需求](../docs/operations/colab-human-requirements.md)、[colab-p4 操作指南](../docs/operations/colab-p4.md)：交付、進度與續跑的既有契約。

本 worker 起始 HEAD `7b37c6b42c28281a72e21ea4f2045c7da1e1e6ab`，detached、clean，沿用指派 worktree `builder_p4e_spec`；owner/task 為本次 builder／P4e 草稿，memory namespace `job-run-mx263vle-a02338`。WSL 本機 `/usr/bin/python3` 3.12.3；`python` 不存在，`MARKETMAMBA_DATA_ROOT` unset，Data realpath 是本 worktree 的 `Data`，未驗證為正式資料映射、未讀其內容。不刷新任何外部 runtime observed_at；保留文件供協調者審查，本輪不移除 worktree。

## 2. 特徵比較：建議先 F-53；F-48 是另案公平性診斷

| 選項 | 定義與用途 | 利弊及建議 |
|---|---|---|
| F-53 | GRU 每個 W60 timestep 使用 frozen 48 基礎欄＋第三步五欄月營收；主對照仍為第三步 LGBM B190（三 seeds 17/29/43） | 直接回答現行參考線是否受益於序列模型，能沿用 B190 歷史基線。B190＝185 工程欄＋5 營收，GRU＝53 欄序列，**不是相同設計矩陣或純架構消融**；W60 與樹模型 lags／means 的資訊表示也不同。建議主案。 |
| F-48 | GRU 只用 48 欄 W60，另訓 LightGBM「僅48欄」h20 基線，沿第三步固定樹配方／三 seeds | 原始欄位一致、無月營收差異，但序列與單日48欄仍不同，不能聲稱完全相同資訊集；且偏離 B190 實用目標、增加36 CPU fits。建議延後，若採用只作預先固定診斷。 |

F-48 的 GRU−LGBM48 與兩者整合−LGBM48 不能偷換 H-E1／H-E2 的 B190 對照，也不另設「通過」宣稱；若要成為額外主問題，Human 必須在本案凍結前擴大家族及預算，不能維持 m=2 卻擇優報告。兩選項一起跑需額外24 GRU fits，不是只付36個樹 fits。

F-53 每個 timestep 的月營收都必須按該日可知資訊建構，不得把訊號末日的五欄往回複製60天。依第三步「嚴格晚於發布日的首 session 收盤才可用」及首次單月值定義；窗口不跨股票、日期鍵對齊、不讀未來。五欄缺值不能裁掉原共同列或當成已核驗0。建議 GRU 用**只由當折訓練區擬合的逐欄中心／尺度及中位數補值**，不增加五個缺值指標；若整欄無可觀測變異則 STOP。完整 mask、補值／轉換參數、有效支援與原因留私有。48欄的 frozen 原值／既有補零語義須如實記錄，不把舊零聲稱為已驗證觀測；GRU 的數值轉換屬新版本，不能沿 P4d 的 macro 歸零規則而仍稱 F-53 同資訊。缺值處理差異是模型管線比較的限制。

## 3. h20 標籤、十二折與固定配方提案

標籤沿第三步：訊號 t 收盤，`y20 = close(t+20)/open(t+1) − 1`，不是 close-to-close，也不是 h5／h10 head 改名。以完整合格訓練日截面算 average-tie rank/N，再減 `(N+1)/(2N)` 為 rank target；不得在 batch 子集內重新定義 target。LGBM 仍沿第三步抽樣、樹配方與三 seeds。GRU 建議單一 h20 head、對該 rank target 用 MSE，不保留 y5／y10 多頭損失或 ListNet；target 相同不代表優化器及模型輸入完全公平。

2013–2014 暖身與累積歷史；2015–2020、2021–2026 各六個年度 expanding folds，共12折，不把2026當完整年度。對每年首 session 索引 o，沿第三步外層完整候選切分 `t < o−21`、最後訊號至多 o−22，且 `t+21 < o`；只用截點前成熟且已取得的 h20。逐折驗最大訓練出口、首評估日及原 warmup，不套用 P4d 最少四年歷史造成2015折消失。評估末日、排定／有效日與未成熟 NaN 遮罩必須由第三步凍結 bundle 明示，不延長至現行資料。

建議 GRU 固定 d256×2、W60、seeds **17/29**；其餘優化參數沿 P4d：AdamW lr3e-4、weight_decay .01、最多8 epochs×400 steps、8日×256股、15% warm-up＋cosine、clip1、patience3、ListNet權重0。訓練資格與每日目標先封存；若沿第三步每 seed 至多500,000列無放回抽樣，GRU sampler只能從該清單取終點、再取各自W60，不得改用全資料而稱同一抽樣預算。此為固定小配方，**零超參搜尋**；GRU steps 的重複抽樣與樹一次擬合的成本仍不同。

GRU 每折只在該折外層訓練區內，保留最後126個合格 sessions 作 validation；fit／validation 邊界另驗同等 h20 maturity／purge，任何 fit label 不得跨入 validation。只在 fit 區擬合轉換參數，依 validation IC20 選 BEST（相同值取最早 epoch），評估折只推論一次；支援不足 STOP，不縮窗或借後期資料。**不能沿 P4d BEST_pre2021 的 anchor 回頭決定2015–2020訓練長度。** 凍結前須把這一新 h20 配方及內層切分寫成 machine contract／可失敗測試；不能直接宣稱現有 P4d runner 已支援。

可選 d512×2 是唯一容量延伸格，同 seeds、target、切分及預算，只作容量／資源診斷，不能看外折結果後取代主 d256。寬度加倍使 recurrent 參數／計算有近二次成長部分；成本與 OOM 風險增加，h5 未飽和不保證 h20 受益。建議本輪不加；若 Human 要探索，凍結時一次列入佇列。

四 seeds 選項固定17/29/43/59，不能挑好 seeds。P4d 的 d64 B曲線非單調且 seeds 高相關（例如2021之28對平均相關0.896320551），只是 h5／d64 證據，不能當 d256 h20 的效益估計；建議先兩 seeds，四 seeds 成本約加倍、收益未知。不得結果出來後只對好折加 seeds。

## 4. 兩個預登記歷史比較與多樣性

以下是**在 P4e 新結果前固定的描述／候選比較**，不是對已曝光歷史重新取得確認性。主模型固定為 F-53 d256×2 seed17/29，基線固定第三步 B190 三 seeds，不以種子數相同冒充公平投入。

- **H-E1**：每日 `IC20(GRU) − IC20(LGBM B190)`。
- **H-E2**：每日 `IC20(E) − IC20(LGBM B190)`；E 為同日兩個模型百分位排名的等權平均，是是否值得整合的關鍵。

先封存每折／日／股的全部應打分鍵；兩模型必須覆蓋第三步共同W60資格鍵且分數有限，少 seed、重複鍵、非預期缺分數即 STOP，不能先悄悄縮成較容易交集。對合法共同截面，每個 seed 算 average-tie rank/N，模型內 seeds 等權，**再把模型內合成值轉成同日百分位**，最後 `E = 0.5*p_LGBM + 0.5*p_GRU`。模型內種子均值是否再rank會改 E，這裡明確採再rank；B190 單臂 Spearman 不受單調再rank影響。不能直接平均 raw 樹分數與神經輸出，不能讓三 seed 的樹佔三票。展示／Top-N 同分以 stock_id 字串升冪。

IC20 僅在共同成熟標籤列計算，各模型及E均按該共同成熟截面重做上述排名；每日至少20股、兩側非恆定，否則同日全部NA並保留原因。未成熟標籤不影響原應打分資格。年度、兩期間均報排定日／有效日、原股數／交集股數／覆蓋率、各原因及尾端NaN；不以樣本數加權。

沿第三步 bootstrap：兩期間**分開**在完整session軸做 circular block20、1000次、seed17，同抽所有模型／差值、保留缺日位置、抽至原長截尾；報等日平均差與雙側95% percentile CI。每期間分別做 Holm **m=2**（H-E1／H-E2），家族不因缺臂縮小。第三步原來只有CI門檻、沒有本案Holm p值算法；建議新增明示雙側 centered bootstrap `p=(1+count(|d_boot−d_mean| >= |d_mean|))/(1000+1)`，容差1e-15，Holm排序後第一項須p≤.025、第二項須p≤.05，依序檢查並報 adjusted p。這是待 Human 凍結的新規則，不冒稱第三步已有。

各期間候選「達門檻對照」須同時：**增量≥0.005、CI下界>0、Holm adjusted p≤.05**；下界正但增量不足記「正向但不足」，其餘「未證實」，不主張等效。兩期間不合併、不投票；每期間m=2也不是跨兩期間的整體確認性保證。建議進入參考線整合工程的歷史候選條件為 H-E2 兩段均達上述門檻，再由Human決定，仍不能稱正式成功；只有一段達標須如實保留歧異，不能挑期間。

另報每日 `Spearman(p_LGBM,p_GRU)` 的兩期間均值、中位數及分位數與有效日，衡量**排名相關／多樣性**；可列年度描述，不以其最低值挑容量或權重。低相關不是有效預測證據，高相關也不能單獨否決整合。d512／F-48／四 seeds 若核准，須完整報所有固定格、標為描述，不能冒用主家族m=2宣稱新增勝者。

## 5. 資料版本、可比性與限制

歷史主比較只用第三步 frozen bundle，報告所載 bundle SHA `97a9d3e8f43bfde984455f2439b0ba9bb22561beb3a65088dfbde27a7ea14613`、規格SHA `9cd7cb8681e3d881193efa3c6fa3c72bd74fba84a96f6a16e6da3a85398eaf34`；私有來源導航 `.artifacts/step3/bundle-72`。這是既有報告引用，**本輪沒有讀取／重驗 bundle bytes 或 scores**。實作准入前須由原 manifest 重驗來源、逐檔size/SHA、欄序、keys、labels／mask與已封存B190身分。找不到合格B190原始分數／權重就 STOP，由Human另批固定版本重跑，不取現行分數替代。從 frozen 48與營收生成新53序列須記為derived matrix、保留parent identity，build-once/reuse，不改原bundle。

沿漏洩稽核明示：存活者偏差（159個當年下市事件群未入當年研究池）、還原價格水準與版本、publication／收件時間未知、Market_Cap_Log 等PIT風險、原shared完整重播未證實、約23%營收單位未核驗及公司更正鏈未知均保留。美國同曆日SPX／VIX在台股t收盤不可知；**lagus** 是時鐘修正版本，不是本輪已驗證的歷史資料。不得只對GRU做lagus而把差異全解讀成架構差；主歷史比較沿frozen來源並揭露風險，不因此解除strict PIT／execution STOP。若另做lagus敏感度，須兩臂同版重訓、另案預算及描述身分，本案不跑。

若H-E2達歷史候選條件且Human核准，參考線依F3方法用**現行資料版本另訓**：B190與GRU必須同來源政策、同決策時鐘、同target及訓練截點，另立model／matrix／run identity。現行來源修正不回寫歷史frozen結果，也不把兩版IC拼接。資料／特徵／模型／契約／環境／split／support／輸出hash完整封存；不能用舊B190加新GRU混版本整合。

一致性驗收分兩類：同一版本下離線與每日feature adapter對已曝光golden鍵逐欄／mask／rank／load→predict一致（精度與容差須在實作契約凍結，未定即STOP）；歷史對現行版則提供來源差異、欄序、available_at、universe／W60、缺值、支援及轉換參數對照，**不要求修正後數值假裝相等**。依F3驗非干擾、冪等、缺件fail closed、模型完整seed與回滾pointer；單版本重播通過仍不是strict PIT／tradability認證。

## 6. Fits、GPU估時與Colab交付（未執行）

| 凍結選項 | 新增歷史fits | 資源含義 |
|---|---:|---|
| 建議：F-53 d256×2、2 seeds | 12×2＝24 GRU；B190合格原產物重用為0新增fits | 最小可回答兩個問題的主案；內層驗證含在fit內，不另算搜尋fit。 |
| 加d512×2，同2 seeds | +24 GRU，合計48 | 只診斷，不事後換主模型。 |
| 主案改4 seeds | 12×4＝48 GRU | 約兩倍主案成本；若容量亦4 seeds，兩容量共96。 |
| 主案外加F-48、2 seeds | +24 GRU＋12×3＝36 CPU LGBM | 共48 GRU＋36樹；若只選F-48，則24 GRU＋36樹，但不能完整回答B190主案。 |

現行版參考線另訓不含在上述歷史預算；單一最新訓練截點至少2個GRU＋3個B190 fits（選4 seeds則4＋3），以及非績效驗收，需另批。不暗含多次重訓、失敗重試或前瞻fit授權。

估時錨點只引用[P4d報告資源表](../reports/p4d_stage1_results_20261130.md)：d256×2 anchor seed17／29當次fit wall **2607.422924321／2195.451875053秒**；2026為 **3623.933470722／3020.358595359秒**，802,818參數、2026 peak **3,253,532,672 bytes**。全126 GRU fits當次wall合計65.672980小時不是本案d256專屬估時。這些是舊runtime當次wall，不含未知中斷、編譯、資料準備與provider計費，不能當筆電或新Colab保證。

僅作容量規劃算術：以約0.61–1.01 GPU小時/fit外推24 fits，約 **15–25小時**；為h20／早期小資料／新前處理與驗證差異，建議規劃 **18–36 GPU小時**，不是新增實測、精確ETA或時間上限。4 seeds約36–72小時。d512無實測，粗估每fit為d256的2–4倍，額外約30–100小時、主案含d512約45–125小時（未含不可估中斷），不以此保證可跑或核准成本。應先本機CPU工程排練與RTX3060最小效能／記憶體測試；只有本機實際無法完成的完整資料大型訓練才另請Human核准Colab費用。此輪不做任何測速。

未來交付沿Human契約：**一個zip＋一個ipynb**（另兩行README.txt），不要求Human貼hash、改路徑或參數；矩陣一次建立上傳、identity不變就重用。實驗專用budget／progress namespace，不能沿P4d帳本。zip self-contained、safe-extract、逐檔size/SHA與exact環境lock；只列GRU需要的依賴，不因P4範本無條件編譯Mamba。凍結前補齊source commit、批准紀錄、contract／queue／matrix／model identity與全部輸出清單。

每epoch保存model／optimizer／scheduler／BEST／RNG，先local serialize→fsync→hash，再Drive durable copy→reverify→atomic pointer；保留latest／previous／best。resume檢查contract／matrix／seed／環境，完成fit驗outputs才跳過；validated orphan只能依凍結policy恢復latest，不能升格best。須測round-trip、kill/restart、corrupt／missing pointer、orphan、contract／matrix mismatch與seed isolation；受控環境下續跑應逐位元一致，未證明即UNVERIFIED，不降gate。

notebook串流flush顯示fit／fold／seed、epoch／step、loss／val IC20、耗時／ETA、GPU溫度與checkpoint時間；Drive約每60秒寫`PROGRESS.txt`＋JSON（有observed_at，不含私有逐列資料）。不設時間／CU上限，不自動關機、不增加通知或喚醒工作；85°C硬體STOP保留。**本機D槽可用空間<60GB即STOP**，打包／下載／解壓前及過程定期檢查；WSL／Drive另核容量，不能用另一磁碟空間替代D槽gate。無法觀測D槽即UNKNOWN／STOP，不自動刪舊bundle解圍。本輪未量測磁碟，交付Colab與持久性現場驗收均UNVERIFIED。

## 7. 參考線第二階段與失敗語義

H-E2達候選條件只支持Human考慮整合，不自動接線、發布或改排程。另案驗收現行版後，每晚GRU在Human有GPU的筆電推論；CPU不保證時效。沿參考線t+1台北08:00產生、08:30驗收、09:00開盤界線；可在上游完成後提前準備W60，但不假定晚間新來源已齊。舊P4d d256約14,000–15,000 rows/s不是筆電逐日端到端延遲；載入、feature、資料檢查、2 seeds與發布均須在筆電實測。建議驗收端到端p95≤10分鐘且能在08:30前完成；超時就BLOCKED，此為待定操作SLO，不是本輪量測。

筆電未開、GPU缺失、模型／來源／keys不合、任一GRU seed失敗或逾時：**當日整合排名停更／unavailable；LGBM單模型沿原驗收照常**。顯示各自日期與原因，最後成功整合只作stale歷史，不冒充當日；不能靜默退成100%樹權重、沿用昨日GRU、補零或回填虛擬成交。補算、late與paper規則沿既有決定；本案不設新排程。未來整合paper若另獲批准，須與LGBM獨立帳本／本金，不改既有success decision。

若H-E2未證實，Human可選：(A) 只保留研究報告，不加每日GPU負擔（**預設建議**）；(B) 在來源、時效、完整性與展示驗收後，GRU作「獨立顯示」第二模型，標`EXPOSED_DESCRIPTIVE_ONLY／未證實增益`，不加入整合或既有paper決策；(C) 暫緩，另立新假設及預算。若Human首要目的是看不同類型模型，B有觀察價值，但需接受每日GPU成本與高相關／弱排序的可能性。獨立顯示不是H-E2通過的替代說法，也不能由網頁觀察調前瞻家族或挑模型。

## 8. 前瞻邊界

本案**不加入既有前瞻家族、不改m、T0、開盲、停止或延長規則**，不讀MarketMamba-blind。歷史H-E1／H-E2的m=2與現有前瞻家族分開，不互相代用。若Human想加GRU／整合，必須在適用前瞻T0之前另行補充登記：凍結component／seed／權重、target、資料版本、共同支援、主次對比、m與Holm／其他校正、樣本數／有效日、成本／重訓、事故／GPU缺失／缺日及唯一開盲規則，再經獨立審查。新增比較提高多重檢定門檻、降低檢出力，可能需更長新未曝光觀測與持續GPU維護；不得為了功效縮m或借已曝光歷史充樣本。若T0已過或新模型觀察已污染相關期間，不能回溯加入原家族，須另開獨立前瞻起點與封存。

## 9. Human待決清單（均未批准）

| 決定 | 建議 |
|---|---|
| 主特徵與對照 | F-53對B190；明認是實用管線比較。F-48延後。 |
| 容量與seeds | d256×2、17/29；不加d512、不加4 seeds、不搜尋。 |
| 新h20訓練細節 | 單head rank-MSE、訓練區轉換／缺值處理、每折內層126 sessions＋purge／BEST；先完成machine contract與支援驗證。 |
| 歷史H-E1／H-E2規則 | 採§4兩期間分報、block20／1000／seed17、Holm m=2及明示p算法；H-E2兩段達門檻才列整合候選，不稱確認成功。 |
| 資料版本與lagus | 歷史frozen可比；現行版另訓兩模型且獨立驗收；不把來源修正與架構效果混算。 |
| 資源與交付 | 先本機能力驗證；24 GRU fits、18–36小時規劃量。Colab費用、交付實作與現行重訓另批；D槽<60GB STOP。 |
| 整合上線與推論時效 | 歷史候選≠上線；現行驗收後才另案，筆電GPU、p95≤10分鐘提案、每晚 DataFetch 後執行（依 2026-11-29 參考線決定），t+1 09:00 前完成為準時；GRU失敗只停整合。 |
| H-E2不過時 | 預設研究結案；若目的偏向觀察異類模型，可另批獨立顯示，不宣稱增益。 |
| 前瞻 | 本案不加入；若要加入，T0前另登記，接受m／功效／新起點與成本代價。 |

## 10. 本輪交接與knowledge impact

- Completed：P4e DRAFT與導航，待Human／獨立審查，無實作或新實驗。
- Changed：本文件、Current_State.md、Authority_Map.md。
- Decisions：僅列建議；未凍結、不取代第三步／P4d／參考線既有authority。
- Evidence：只引用§1既有報告／契約；資源外推不是新實測。文件連結、需求與knowledge checks由本輪handoff列實際結果。
- Remaining：Human選項、獨立審查、machine contract／測試、CPU排練、本機測速、成本核准、打包與Colab現場驗收、現行版另訓及每日接線全未做。
- Blockers：執行契約與新費用未核准；既有來源／PIT／universe／execution限制保留，不能因本草稿解除。
- Next recommended action：Human先決定§9，再另案實作與獨立驗證；本輪不要求再次批准已授權的起草工作。
- Project memory updated：YES，僅DRAFT導航與next decision；Authority map updated：YES，僅候選邊界，不repin machine authority-map。
- Knowledge gate：active objective／next decision新增草稿導航為YES；實作semantics、production authority、subsystem、runtime、correctness gate、canonical artifact supersession與deprecation均NO；沒有新結果升格。
- Git status：起始clean；結束保留本輪3個文件變更供審查（依指示不commit，不能宣稱clean）。Commit：N/A；Push：未執行；Worktree／Runtime/environment：見§1，沒有GPU／外部runtime觀測。
