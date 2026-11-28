# F3c：參考線來源政策、模擬帳本與公開資料包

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
