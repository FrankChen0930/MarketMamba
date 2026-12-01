# F3c：參考線來源政策、模擬帳本與公開資料包

## F3d 實跑 — 2026-11-29

白話結論：**每日鏈已全通，11/2～11/27 共20日全部 OK；第二次執行沒有新增或改寫產物。** paper 尚未建倉，等待 **2026-11-30 開盤**首次模擬建倉；20筆補跑訊號皆 late，不回填歷史成交。公開資料包已寫到 `/home/frank/projects/MarketMamba/.artifacts/live-reference/publish/`，只是在本機產生，沒有發布。這是 builder 工程完成，**不是 Human acceptance，也不是 strict PIT 或實際交易證據**。以下 F3c 原實跑保留為歷史，模型產物缺口已由本段新證據解除。

### 範圍、位置與 identity

- 明示有界授權 `EXECUTE_APPROVED / builder_live_f3d`；工作樹 `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx0w28kh-d48b10/builder_live_f3d`，detached HEAD `3b9e696b101705cb8d14f0893fea3d77cb9d0b1f`，初始 clean。**未改程式／測試／配方**，只更新本報告及 Current State／Authority Map／Data domain。無其他 agents、網路、GPU、資料取得、blind讀取、排程、production、commit／push／merge／部署。
- 沿用既有主 checkout `.artifacts/live-reference/`，新增隔離 namespace **`/home/frank/projects/MarketMamba/.artifacts/live-reference/f3d-20261129-builder/`**；以下稱私有 root。既有 F3、F2、共用舊 pointer 與凍結研究產物保留。本 namespace 用於此次重新執行的 GENERATED 證據，避免覆寫歷史身份；沒有新 top-level tree。`rebuild/` 保存來源、日曆、raw、B190及acceptance，`models/`保存六模型，root 的 `reference_model.json`僅服務本次每日鏈。
- source commit 與 runtime identity 由新 manifests 記錄。CPU Python `/home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python`；`PYTHONPATH=.:V6`、`PYTHONDONTWRITEBYTECODE=1`、`CUDA_VISIBLE_DEVICES=''`、`MARKETMAMBA_DATA_ROOT=/tmp/marketmamba-live-reference-runtime`、OMP／OpenBLAS／MKL各1 thread，LightGBM n_jobs=4。真正唯讀來源為主 checkout `Data/processed_v6`，realpath `/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6`，不是此 worktree 的示例 `Data/`。20項來源與凍結輸入均在 `rebuild/sources.json` 留size／SHA／realpath。
- 新六模型 suffix **`dc7a22309c90`**，live identity `b190-reference-2026-10-30-s{17,29,43}-dc7a22309c90`，OOT identity `b190-sanity-2025-12-01-s{17,29,43}-dc7a22309c90`。新 suffix 由新 matrix manifest identity 產生，不能把缺失 F3b 的 `911af063f990` 權重身份沿用到本輪。舊F3原候選仍是歷史／SUPERSEDED用途，不改其檔案或共用pointer，也不repin machine authority。

### F3b 重建與數值驗收

- 日曆 PASS：凍結2005-01-03～2026-09-11，7,922曆日／5,334 sessions，**difference=0、extra=0、missing=0**；全史5,384 sessions，只隔離9/20兩列，保留既有週末交易日。原始來源及snapshot不刪列。
- 最終 B190 **7,519,990×190**；axes membership 為7,519,991，仍依既有 numeric quarantine產生最終矩陣，沒有調整規則。六模型全部fit完成，各500,000 samples／200 trees；live pool5,157,969，OOT pool4,718,893，三seed各eval347,328。
- **(a) PASS**：最近20日38,439×190＝7,303,410 cells，bitwise差異0；獨立raw近21日40,360×48亦差異0。前綴只重用來源／helper／calendar／payload hash與鍵順序合格且≤9/11的舊F3 raw，尾段及近21日獨立重播，完整segment暖身保留。
- **(b) PASS_MAGNITUDE_ONLY**：新198有效日IC均值0.11174133313698922；共同153日新0.10443298646299166、原0.09915603590174443，**配對差+0.005276950561247245**，低於固定0.02，與F3b報告一致。不同support的全期均值不直接相減，不是新績效研究或確認性證據。
- **(c) PASS**：11/27 raw1,941、同cohort／有效matrix各1,910、cohort外31；W60 **1,687**、排除223；三seed全finite，保存模型重載對固定1,000 eval rows最大差0。1,910全列diagnostic不能公開代替W60合格池。
- 與可得舊F3核對OOT：三seed各500,000抽樣及target完全相同，各95,000,000個訓練cells bitwise差0；權重只有seed29逐bytes相同，seed17／43不同，與F3b記載相同現象，根因仍未歸因，不重挑fit或更改deterministic參數。缺失F3b權重無法逐bytes比較；本輪尺寸與報告數值一致不代表模型identity相同。

### 每日鏈、排名與 paper

第一輪真CLI `run --root <私有root> --start 2026-11-02 --as-of auto` exit0，完成20日，最新11/27。第二輪相同CLI exit0、count=0；比對前後檔名集合、size、SHA與mtime，除第二輪執行log本身外，**新增0、改寫0**。`daily_validation.json`保存檢查與逐日摘要，原始CLI輸出另存 `daily-first.log`／`daily-second.log`。

| 訊號日 | W60排名股數 | 其中代理可交易 | late |
| --- | ---: | ---: | --- |
| 11/02 | 1,684 | 1,000 | true |
| 11/03 | 1,686 | 1,006 | true |
| 11/04 | 1,688 | 1,006 | true |
| 11/05 | 1,686 | 999 | true |
| 11/06 | 1,691 | 1,009 | true |
| 11/09 | 1,691 | 1,006 | true |
| 11/10 | 1,691 | 1,001 | true |
| 11/11 | 1,693 | 996 | true |
| 11/12 | 1,687 | 992 | true |
| 11/13 | 1,684 | 995 | true |
| 11/16 | 1,686 | 994 | true |
| 11/17 | 1,684 | 995 | true |
| 11/18 | 1,686 | 996 | true |
| 11/19 | 1,685 | 996 | true |
| 11/20 | 1,687 | 997 | true |
| 11/23 | 1,687 | 998 | true |
| 11/24 | 1,689 | 1,000 | true |
| 11/25 | 1,688 | 999 | true |
| 11/26 | 1,687 | 1,001 | true |
| 11/27 | 1,687 | 1,000 | true |

**11/27公開排名前10代碼，依rank順序：3363、8358、6531、6683、3081、8028、3532、4971、2455、6274。** 這是完整排名前10，並非另套可交易篩選的前10。最新排名中147檔有非零data_gaps，仍按核准helper語義處理。可交易1,000是W60排名池內股數，與原F3c全來源代理可交易1,037的母體不同。

paper以實際11/29產生時間重播，`as_of=2026-11-29`、`PENDING_OPEN`、`pending_open=2026-11-30`、`start_date=null`，**NAV／持股／成交均0筆**。20筆訊號都標補跑late；第一筆可模擬成交需等待11/30真實可得開盤，不能現在先寫入成交，也不能補回11月歷史開盤。公開包25個JSON通過契約schema／欄位及私有路徑檢查，公開latest日為11/27、signal_count=20、late_signal_count=20；沒有網路發布。

### 耗時、驗證與界線

| 階段 | exit | 秒 |
| --- | ---: | ---: |
| axes／calendar | 0 | 73.32 |
| 完整raw重播61批 | 0 | 1,171.58 |
| 獨立近21日raw重播61批 | 0 | 1,141.82 |
| B190矩陣 | 0 | 407.79 |
| 六模型fit | 0 | 231.45 |
| (a)(b)(c) | 0 | 101.54 |
| 每日第一輪 | 0 | 187.12 |
| 每日第二輪 | 0 | 7.81 |
| paper | 0 | 11.36 |
| publish | 0 | 1.52 |

核心重建52分7.50秒；加每日兩輪／paper／publish共 **55分35.31秒**，不含快照、獨立hash盤點、測試、等待及文件整理。未達120分鐘上限。`/mnt/d`可用空間開工127GB、核心完成119GB，持續高於60GB。開工與結束皆查主checkout live-reference目錄及本worktree `.artifacts`，本worktree不得有新artifact。

已實測：參考線62 tests＋Step3 49 tests＝**111 passed**，80個既有pandas warnings；無程式修改，無新增測試。獨立 `integrity.json`驗469個identity的size／SHA、6模型manifest、矩陣shape及worktree artifacts不存在。`oot_training_identity.json`記sample／target／輸入與權重比對；`execution.json`、各stage logs與`daily_validation.json`保留實際數值。

終局：knowledge impact exit0／WARNING，已閱讀GOVERNANCE並更新受影響導航／狀態，未更改治理規則；knowledge health `--ci` exit0／WARNING，Project Map／Agent Guides／Domains／Runtime Freshness／Generated Index PASS，Governance／Authority Drift／Legacy Docs WARNING，**無structural FAIL**，警告不升格成PASS。6個相關Python入口AST語法通過、partial檔0、`git diff --check`通過，git恰有本輪4個文件unstaged變更、無staged或新untracked；依明示禁令不commit，故目標worktree並非clean。上述結果保存`final_checks.json`／`final-checks.log`。知識gate中本輪改變的是major blocker／next decision與worktree責任／可得證據狀態；不改semantics、authority、subsystem boundary、外部runtime、correctness gate，不新增canonical authority artifact或deprecate能力。主checkout私有root另保存`handoff.patch`及檔案identity供協調者保留本輪未提交文件；沒有新增備份目錄。

限制：來源publication／receipt／strict PIT、逐列還原價認證、universe lifecycle及存活者偏誤仍未補證；成交金額是adjusted_close_x_volume代理。參考日曆不是交易所／production權威。此次只恢復參考線工程運作；沒有實際成交、前瞻strict解鎖或Human接受。未來11/30是否有合格開盤及實際首次建倉仍待觀測，沒有建立排程或未來工作。

### F3d 固定交接

- Completed：日曆、B190、六模型、(a)(b)(c)、20日補跑、冪等、paper與公開包；completion不是Human acceptance。
- Changed：本報告、Current State、Authority Map、Data domain；GENERATED產物在主checkout私有root／指定publish。
- Decisions：沿用核准F3b／F3c政策，不改gate／配方／machine authority。
- Evidence：source commit `3b9e696b101705cb8d14f0893fea3d77cb9d0b1f`與上述私有manifests／logs；`REFERENCE_ONLY_CURRENT_VINTAGE_NOT_PIT_CERTIFIED / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。
- Remaining：11/30首次開盤與建倉觀測、獨立審查及Human acceptance；本包不執行未來工作。
- Blockers：本次工程鏈無；strict PIT／lifecycle／execution證據限制保留。
- Next recommended action：協調者逐檔核對新root與公開包，獨立審查後再交Human驗收。
- Project memory updated：YES，Current State及Data domain。
- Authority map updated：YES，僅更新證據導航／邊界；machine authority-map不改。
- Git status：初始clean；結束保留上述4個文件dirty，沒有stage；依禁令不為clean而commit。
- Commit：NONE。Push：NONE。
- Worktree：本段所列隔離worktree；owner/task=builder／F3d，2026-11-29本輪使用，base=HEAD上述commit；保留待交接，retired=N/A，不移除。移除前須由協調者保存dirty patch；主checkout artifact為外部依賴，不能隨worktree清除。
- Runtime/environment：上述CPU Python／env／來源realpath；不改外部scheduler或production runtime observation。

## F3c 原實跑（歷史）

白話結論：程式已完成接線及相關測試，20 日來源診斷全通過；但這次沒有產生成功排名，也沒有模擬建倉。F3b 報告所述模型產物沒有留在目前可讀位置，主目錄可用的仍是舊 F3 BLOCKED pointer。不能把報告裡的通過當成已拿到模型，更不能補填過去開盤成交。公開包已產生為 BLOCKED 狀態；尚未完成「成功補跑到11/27、待11/30開盤」驗收，builder完成不是Human acceptance。

## 範圍與決定

本包以 `tasks/decision-live-reference-20261128.md` 最後「參考線工程政策」為準，取代舊 F3b 過嚴的逐股 gate；不改前瞻 strict PIT／lifecycle／execution。`RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。不 commit／push／merge，不用GPU、網路、其他agents、資料取得、排程或部署；未讀blind、未改正式Data／V6/models／凍結研究bundle。沿用既有 tools／tests／docs/operations／reports／knowledge；paper及publish先前沒有同用途的參考線入口，因此在既有tools中新增兩個模組，沒有新top-level目錄或替代版本樹。新私有namespace隔離本包結果，不覆寫共用daily／歷史模型。

## 變更

- `tools/live_reference.py`：來源全體當日列數 ≥ 前20交易日中位數80%，不足歷史／缺整源即BLOCKED；週／月頻按訓練helper最新期，macro內嵌欄位優先。個股不刪除、不新補值，仍讀原B190，private記missing_sources，public只給data_gaps計數。F2舊strict診斷函式保留，不改歷史語義。
- `tools/live_reference_calendar.py`：新增參考線未來日曆，2026 known_closures＋官方快取年度表、2027 TWSE roc116快取；開始／最後交易日保持開市，年度外STOP，記calendar_source檔名與SHA。觀測補班日保留。金額篩選改為20個有效價格日平均還原收盤×成交量≥1,000萬、當日還原收盤≥10；標amount_proxy=adjusted_close_x_volume，除息股可能低估。不是正式成交金額或原始可成交價認證。
- `tools/live_reference_paper.py`：本金100萬、前30等權／零股、每20實際交易日全賣再買；基準同可交易宇宙等權，同佣金0.1425%／雙邊滑價0.1%／賣方稅0.3%。買入預算含佣金，每日收盤NAV。準時用t+1開盤，遲到／補跑僅可在真實產生後首個尚未開盤日成交；同開盤多訊號取最新。記nominal/requested open、delay_sessions、calendar_roll、late；禁止歷史回填。
- 缺開盤價不買／不賣，原持股保留、未買預算留現金；全市場缺日順延。收盤缺價採既有tradability T6 last_close的保守敏感度約定：第一個缺收盤日按最後觀測收盤估值並永久模擬退出，含成本；記在發現缺價日，避免改寫前日NAV。沒有最後合格價即STOP。這不是可執行成交、公司行動或完整下市狀態證據。
- 帳本每次由不可變daily重播至指定as-of；相同內容不寫檔。private daily→public→state的原中斷恢復保留；相同BLOCKED證據亦不再新增封存。日期目錄與payload需一致，忽略私有blocked歷史目錄。
- `tools/live_reference_publish.py`與`docs/operations/live-reference-data-contract.md`：逐欄投影、嵌入JSON Schema。固定只交付主checkout `.artifacts/live-reference/publish/`；latest、daily、paper/nav／holdings／trades、status、README。持股公開market_value而不公開來源last_close；不含特徵、營收、TEJ值、私有路徑；含非投資建議。工具不呼叫Git或網路。

## 真實執行與依賴缺口

私有根目錄為本worktree `.artifacts/live-reference/f3c-20261129-builder/`。初始worktree clean，HEAD `8788f83701606ed158e3f50921356f13ef52110a`（detached）。從主checkout唯讀複製的reference_model.json SHA `5506714e3c6ed1dd1f2ec38350b6a3a39d57547d1a1b1c63219b6dd2854ecead`，指向主checkout `.artifacts/live-reference/f3-20261129-builder`，其engineering_validation=BLOCKED。F3b報告所列 `.worktrees/ruflo-workers/run-mx0qxz0g-906fbf/builder_live_f3b` 及模型suffix `911af063f990` 不在可得檔案系統；未把pointer改為COMPLETE、未重訓或改模型配方救結果。

真命令：`PYTHONPATH=.:V6 CUDA_VISIBLE_DEVICES='' MARKETMAMBA_DATA_ROOT=/tmp/marketmamba-live-reference-runtime <cpu-python> -m tools.live_reference run --root <私有根目錄> --start 2026-11-02 --as-of auto`。兩次皆exit2、as_of=2026-11-27、completed=[]；首次只寫11/2 BLOCKED與空public projection。第二次新增0檔、改寫0檔（內容SHA及mtime均比較），沒有state／成功latest。`cli_runs.json`及兩份log為證。

paper真CLI以來源快照prices及as-of11/27執行，最終exit0，`BLOCKED_NO_SIGNALS`、start_date=null、pending_open=null、NAV／持股／成交皆0。最初舊載入版本曾因讀入2005年價格進2026/2027未來日曆而exit1，保留paper-run.log；已把帳戶價格限制於訊號日以後、無成功訊號不載入大價格檔，重跑證據paper_run_current.json。這是技術入口完成，不能稱待成交。

公開CLI已在核准的精確輸出路徑產生BLOCKED資料包；signal_count=0、late_signal_count=0、latest_signal_date=null。遲到並未實際產生，因此每日late是null，不能填true假裝完成補跑。合成測試證明11/29補跑的首個可成交日是11/30；實際訊號仍須恢復模型後重新產生。

## 每日來源診斷（非成功推論）

下表使用可得F3來源快照獨立檢查來源gate。全部14個必要來源逐日的rows／previous_20_median／threshold／effective_date見private `daily_source_audit.json`；逐股來源缺列另有private審計檔。最小覆蓋比＝各來源當日列數／前20日中位數的最小值，門檻0.8。代理可交易數是當日**來源全集**，不是缺失F3b模型的W60排名池；排名股數與逐日推論late未能計算。

| 日期 | 有價格股票 | 最小來源覆蓋比 | 來源gate | 來源全集代理可交易 | 有來源缺列股票 | 推論／late |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| 2026-11-02 | 1940 | 0.990894 | PASS | 1029 | 297 | 未推論／null |
| 2026-11-03 | 1949 | 1.000000 | PASS | 1038 | 283 | 未推論／null |
| 2026-11-04 | 1963 | 1.000000 | PASS | 1038 | 291 | 未推論／null |
| 2026-11-05 | 1961 | 1.000000 | PASS | 1031 | 291 | 未推論／null |
| 2026-11-06 | 1954 | 1.000000 | PASS | 1040 | 276 | 未推論／null |
| 2026-11-09 | 1964 | 1.000000 | PASS | 1037 | 290 | 未推論／null |
| 2026-11-10 | 1947 | 0.998712 | PASS | 1034 | 288 | 未推論／null |
| 2026-11-11 | 1950 | 1.000000 | PASS | 1029 | 289 | 未推論／null |
| 2026-11-12 | 1946 | 0.998125 | PASS | 1024 | 284 | 未推論／null |
| 2026-11-13 | 1954 | 0.999196 | PASS | 1028 | 288 | 未推論／null |
| 2026-11-16 | 1955 | 1.000000 | PASS | 1030 | 274 | 未推論／null |
| 2026-11-17 | 1945 | 0.997682 | PASS | 1032 | 271 | 未推論／null |
| 2026-11-18 | 1949 | 0.999742 | PASS | 1034 | 277 | 未推論／null |
| 2026-11-19 | 1954 | 1.000000 | PASS | 1035 | 265 | 未推論／null |
| 2026-11-20 | 1962 | 1.000000 | PASS | 1035 | 274 | 未推論／null |
| 2026-11-23 | 1953 | 1.000000 | PASS | 1038 | 271 | 未推論／null |
| 2026-11-24 | 1969 | 1.000000 | PASS | 1040 | 298 | 未推論／null |
| 2026-11-25 | 1945 | 0.992472 | PASS | 1036 | 287 | 未推論／null |
| 2026-11-26 | 1959 | 0.993346 | PASS | 1039 | 305 | 未推論／null |
| 2026-11-27 | 1941 | 0.984296 | PASS | 1037 | 293 | 未推論／null |

最新11/27下一session依官方日曆是11/30。2027表SHA `df6e0f8fac14030c1cd2d7fd49ee915f9365d49b9d833c588d121567d49c0281`；2026年度表SHA `7fefe785ea7155a5004a2eb74486ad865ea5c4b5f02ee0cffbbdacb1ca2ea390`。只代表參考工程日曆，不是strict execution證據。來源仍可能有還原價、publication／receipt、PIT、存續與selection bias；不以漂亮的覆蓋／模擬結果升格前瞻或正式交易證據。

## 驗證與knowledge

新增測試先RED（8個失敗），再GREEN；涵蓋來源80%邊界／前20日／個股缺列、週期ffill與future clipping、2026跨年／2027最後交易與開始交易／休市解析、金額代理、準時／09:00邊界／遲到不回填、缺開盤／缺收盤T6、Top30與全宇宙基準成本、20日換股、任意日與逐日重播、同輸入檔案mtime冪等、BLOCKED重試、公開白名單與JSON Schema。另以合成predictor驗來源全體80%通過時保留有個股缺列的排名。舊測試的逐股strict函式仍通過；只有本參考線public data_gaps與代理政策的舊斷言按新決定更新。

最終 focused tests：`tests/test_live_reference_f3c.py`、`test_live_reference.py`、`test_live_reference_calendar.py`、`test_live_reference_features.py`、`test_tradability_diagnostic.py`，**79 passed、80個既有pandas deprecation warnings，exit0**，不跑全套。6個Python變更檔syntax通過；公開6個JSON皆通過draft2020-12 schema／format及遞迴欄位白名單／私有路徑檢查；改動Markdown中的1,030個本地連結0失效；14/14必要來源snapshot SHA符合原manifest，另封存calendar／sources identity。paper與publish最終第二次均exit0、無新增／改寫（SHA及mtime比較）。`check_knowledge_impact.py` exit0並人工更新相關knowledge；`knowledge_health.py --ci` exit0、Overall WARNING，Project Map／Agent Guides／Domains／Runtime Freshness／Generated Index均PASS，Governance／Authority Drift／Legacy Docs仍WARNING，未藉此repin authority或改歷史文件。`git diff --check`修正兩份knowledge尾端空白後通過；保留13個指定dirty／untracked檔，沒有stage／commit。完整輸出及產物identity記於private handoff_manifest.json。

Knowledge-impact：semantics=YES、authority scoped reference policy=YES、subsystem boundary=YES、active production runtime=NO、correctness gate reference-only=YES、新generated artifacts=YES、deprecate production=NO、major blocker／next decision=YES。已檢查並更新Current_State、Authority_Map、Data、Portfolio、Worktree_Register；不repin machine authority-map或凍結研究authority。

## 固定交接欄位

- Completed：來源政策、paper、公開契約與工具；相關CPU測試；真入口與獨立20日診斷；非Human acceptance。
- Changed：上述tools、兩份tests、資料契約、本報告及五份knowledge；私有GENERATED artifacts與指定公開包。
- Decisions：來源層級政策只限參考；缺模型fail closed；不重訓、不改舊acceptance、不回填成交。
- Evidence：cli_runs.json、daily_source_audit.json、stock_gap_audit.json、runtime_identity.json、paper/ledger.json、paper_run_current.json、handoff_manifest.json及公開包。
- Remaining：成功20日推論、排名池可交易數、真實late輸出、實際PENDING_OPEN及可發布成功包未完成；獨立複核／Human acceptance待辦。
- Blockers：F3b COMPLETE模型／矩陣／acceptance identities缺失，可得pointer仍BLOCKED。
- Next recommended action：協調者恢復並逐檔驗F3b產物，將私有root接到合格pointer／models後，以同CLI實際重新產生；成交日依重跑時鐘，不能固定回填11/30。
- Project memory updated：YES（Current_State、Data、Portfolio、Worktree_Register）。
- Authority map updated：YES（參考線局部工程界線；正式machine authority未變）。
- Git status：初始clean；結束保留指定dirty／untracked變更，未stage；不是clean完成狀態，因本包明示禁止commit。
- Commit：N/A（禁止）。
- Push：N/A（禁止）；Merge／Deployment／Scheduler：N/A（未執行）。
- Worktree：`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx0ulspf-5054f4/builder_live_f3c`，owner/task=本次Codex builder；保留patch及唯一產物後才可另行評估移除。
- Runtime/environment：WSL Linux CPU，`/home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python` 3.12.3，PYTHONPATH=.:V6，CUDA_VISIBLE_DEVICES空，MARKETMAMBA_DATA_ROOT=/tmp/marketmamba-live-reference-runtime；推論來源顯式指向私有快照。正式Data realpath=`/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6`唯讀，worktree Data是另一個普通目錄。開工/mnt/d可用127GB≥60GB；未用Colab。
