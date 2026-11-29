# P4e 工程交付候選：完整 F-53 矩陣與 CPU 續跑

交付候選在 **`/home/frank/projects/MarketMamba/deliveries/P4e-Colab-20261130/`**：`p4e-bundle.zip`（含完整矩陣）、`p4e-colab.ipynb`、兩行 `README.txt`。Human 將 zip 與 ipynb 上傳至 **`MyDrive/MarketMamba/p4e/P4e-Colab-20261130`**，用 Colab 開啟 notebook、選 T4，由上而下執行；斷線後使用同批兩檔重新由上而下執行。不需貼 hash、改參數或另傳矩陣。候選仍待獨立審查／Human acceptance；本機模擬結果見本報告驗收補記，Colab 現場一律 UNVERIFIED。

**24 fits 規劃約 8.6–15.5 GPU 小時**；其中純訓練估 6.84–7.77 小時，不是耗時上界。真矩陣 CPU 排練以 2015 折／seed17、8 個 fit 日期、d256×2／W60，最終觀測平均 **4.913 秒／step**；SIGKILL 後新程序繼續訓練，scores、model／optimizer／scheduler／RNG 位元一致。排練不計 IC 或報酬。已知限制：T4／Drive、完整24 fits／全量推論現場、跨版本相容認證、完整 raw48 來源與 PIT／universe／execution 未驗；工程完成不是 Human acceptance。

`ENGINEERING_ONLY / EXPOSED_DESCRIPTIVE_ONLY / E2 RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。

## 裁定、來源與 artifact identity

沿用 `tools/`、`tests/`、`tasks/`、`reports/`、project map 與原 P4e 私有根；不新建頂層流程／worktree。原 `matrix-20261130`、`matrix-admission-20261130` 是舊53欄常數 gate 的 STOP，不能覆寫成 complete；因此在同一既有 P4e 根新增 `matrix-coordinator-20261130`，以新 contract/hash 區隔。各 CPU namespace 代表不同來源 gate 的工程證據，不是研究版本或可選結果。

[協調者裁定](../tasks/decision-p4e-freeze-20261130.md)在研究結果前作出：48 基礎欄**完全直接呼叫原 `tools/p4d.rankgauss`**，前36按 session average rank-gauss、macro36:48依P4d歸零。常數基礎欄合法；月營收5欄才在 full fit endpoints 的 W60 timestep 聯集擬合 median／mean／population std。單欄無觀測或常數整折設0並記錄，5欄全部無變異才STOP；未刪欄、未加噪音、未放寬其他門檻。

- 凍結規格 SHA：`6673e9cd5c6ff145c517f1967f283a8542f545c120f48af9c3093e85207ccf66`，未改規格／decision。
- machine contract 由 `1e3f854ace444b84d522afc5d0237f274b8e0cc24539e271ac9e5563000b983c` 改為 **`97a59fb00619ffb2ad0985663adbd82185543fce8629a97c8909c356681fc46f`**，僅因上述裁定修正前處理語義；24-fit queue、配方、label、split、BEST、Holm2／門檻不變。
- parent：`/home/frank/projects/MarketMamba/.artifacts/step3/bundle-72/bundle.json`，SHA `97a9d3e8f43bfde984455f2439b0ba9bb22561beb3a65088dfbde27a7ea14613`；250份宣告檔逐一 size／SHA核驗，未讀其 prediction 值。
- B190原seal SHA `1e491c8fdc4fec13ad709efdf97f23e1323c444cda8de8a3f6e6f95dc873860e` 不變；本輪未執行研究評估器讀取真分數。
- complete matrix：`/home/frank/projects/MarketMamba/.artifacts/p4e/matrix-coordinator-20261130/manifest.json`，identity **`73d2682d2ba1f8e0683d707d43d86fc46b83ab39d46dfcf34054694b91829181`**；81份npy、2,904,135,040 bytes，source/preprocessing/schema/environment/folds/jobs與逐檔size/SHA都在manifest，非只看存在性。
- 原X輸入：`/home/frank/projects/p4-bundles/prepared/shared/X.npy`，7,423,927×48；新矩陣X是P4d轉換結果，原X／bundle完全不改。營收逐列 as-of replay與 frozen `monthly.npy`含NaN bytes相同。

| 交付檔 | bytes | SHA-256（自動核對，不需Human手貼） |
|---|---:|---|
| p4e-bundle.zip | 661,537,394 | `596656058e6adda0b7043cca576e86c2bd831f52a6d0d1b068ab3b1810745537` |
| p4e-colab.ipynb | 9,165 | `a997a3cf2aad502c85c1073775fae7b0cc8ec4a9f2271b510b78fb92ba250c43` |
| README.txt | 208 | `d7fce45aba50fa83d226cb513603d1f6e4b24d5ee91951e0193f27aee6b905a7` |

ZIP逐檔size/SHA與safe-extract、allowlist／symlink／path traversal／解壓上限沿用原P4核心；矩陣內附，壓縮約0.66GB，無需額外Drive上傳方法。打包兩次各前後`df -h /mnt/d`均高於60GB；最終候選打包前／後均顯示108GB。未刪資料或舊bundle。

## 十二折准入

完整4,294,004個推論鍵、原h20值／NaN mask逐折一致；保留82,104個未成熟標籤列，不因缺label裁推論列。inner126 sessions、fit `t+21 < validation_first`；transform支援取未抽樣full eligible fit W60聯集，再交集原Step3 sampled endpoints／原rank targets，不在batch重排名。2015聯集473,024 timesteps。每折五欄營收都可變，沒有設零欄。

| 折 | full fit endpoints | validation rows | inference keys | 營收設零欄 |
|---|---:|---:|---:|---|
| 2015 | 389,834 | 158,828 | 312,782 | 無 |
| 2016 | 698,394 | 158,834 | 313,060 | 無 |
| 2017 | 1,005,563 | 159,633 | 332,634 | 無 |
| 2018 | 1,322,000 | 168,161 | 336,574 | 無 |
| 2019 | 1,654,022 | 166,514 | 337,437 | 無 |
| 2020 | 1,974,521 | 174,528 | 360,897 | 無 |
| 2021 | 2,317,056 | 185,191 | 378,547 | 無 |
| 2022 | 2,680,174 | 192,693 | 385,419 | 無 |
| 2023 | 3,058,236 | 194,791 | 390,606 | 無 |
| 2024 | 3,431,964 | 204,943 | 418,138 | 無 |
| 2025 | 3,830,232 | 217,829 | 425,682 | 無 |
| 2026 | 4,250,545 | 217,891 | 302,228 | 無 |

Manifest綁12折／24 jobs與P4d preprocessing identity；再次使用`validate_matrix`重驗全部81檔hash。partial／STOP沒有complete manifest，不准交付。

## 未來擾動與 leakage 邊界

1. **真實 frozen 輸入完整前綴**：截止2015-07-01（session2600）；改83,574列未來價格衍生X及299,669筆未來營收事件，再跑P4d rankgauss／real revenue as-of／stored fit scaler／F53 W60。2,616,992 endpoints、33,288,138,240 bytes位元相同；序列SHA `aef3688cd34b765adb7adc28908d80aaab9b91fad07a754d7f11523e04b1cfac`。證據 `preflight-20261130/future-perturbation.json`，當時exact source已按記錄SHA保存在同目錄。
2. **真實價格快照小型 raw chain**：parent凍結價格檔SHA `294338229d04e20a2708d00ef1a3c37a34f67d173c0b21f441adbc1fe48d9f42`；1101／2330／2412共2,019列，擾動cut後186列價格及同批未來營收事件，重用`replay_base`／原feature builder→P4d rankgauss→F53 W60，1,656 endpoints／21,064,320 bytes位元一致。其他raw sources明確設None，這是**三股price-only重播，不是全市場raw48重建oracle**；證據 `raw-price-perturbation.json`。
3. 新增／既有synthetic tests另驗publication當日排除、逐timestep營收、跨股／缺session、常數／NaN／infinity、fit-only尺度、126-session inner purge、label maturity、完整seed family及失敗gate。

依ml-leakage-audit逐項：look-ahead工程時鐘／h20 purge／train-only擬合有上述證據；同日截面沿P4d，無跨未來session擬合；frozen keys／labels與原universe支援一致，**不等於**生命週期／下市原因已驗；比較器共同支援、rank-after-intersection、Holm m=2為合成回歸，本輪無真研究比較。來源publication receipt／更正鏈、部分營收單位、市值PIT、execution／tradability仍UNKNOWN／原STOP。美股frozen X已有lagus與原raw時鐘問題分開，原provenance限制不消失；調整價與公司行動認證限制不變。Builder自查不是不同session的獨立驗證。

## CPU 排練與GPU估時

最終證據：`/home/frank/projects/MarketMamba/.artifacts/p4e/REHEARSAL-cpu-delivery-20261130/REHEARSAL.json`。使用正式相同Ranker、sampler、train／predict、Checkpoints及immutable result publish／verify路徑。縮小至2015／17前8個fit日期、1個validation日、1個inference日（1,259列），每epoch 1 step；先跑1 epoch、durable checkpoint後SIGKILL，再新程序跑第2個1-step epoch，以驗證**確實繼續更新**而非只載入完成模型。總2個極短epoch，不是正式8×400或完整一epoch資料掃描；為了續跑多補一個step，未改FORMAL配方。

無中斷baseline與resumed的latest model／optimizer／scheduler／NumPy／Python／torch RNG逐值／位元相同，scores bytes相同。latest=2、previous=1、BEST=1；REHEARSAL固定工程選擇、history `val_ic20=null`，未取真IC。evaluator僅核keys／scores／labels support、shape、finite與hash；完成物標REHEARSAL，不宣稱正式研究evaluate已跑。15個必要產物含checkpoint pointers／objects封存，verify重驗immutable發布物及metadata，拒symlink、missing／corrupt／orphan／identity／seed drift。

最終每step 4.913331s（baseline兩步＋resumed本次一步，共3個計時觀測），同CPU最大steps計算約104.82h，**不以此除倍率猜GPU**。早期與擾動並跑的7.95s/step及不同gate/source的排練保留原namespace，不作最終交付gate。

估時只開P4d d256×2的14份**計時欄位**，未讀／印其IC／scores／報酬：T4每step0.320750–0.364010秒，median見`gpu-estimate.json`；W60、d256×2、8 dates×256 stocks相同，P4e F53／單head相對P4d F48／雙head有差異。24×8×400=76,800 steps→6.84–7.77h；加25%到100%工程規劃餘裕→8.55–15.53h。P4d舊fit牆鐘含P4e不做的每epoch全train IC，不能整段乘24當本輪工時。環境／Drive／驗證／setup／閒置、T4熱與重試可超估計；不設time/CU上限。計時來源zip size/SHA及逐member SHA在`p4d-d256-timing-only.json`。

## Colab-preflight逐項驗收

| 項目 | 本輪實際結果與範圍 |
|---|---|
| 1 同正式路徑真資料排練 | 單一GRU d256×2／W60 queue，真CPU小子集通過；現場CUDA mandatory gate在launch，失敗不dispatch formal |
| 2 全類型／長窗／診斷 | P4e只有上述一型；P4a Q3 W120/W250、Q5不在P4e凍結queue，N/A，不是略過P4e gate |
| 3 不只看exit0 | 比baseline/resume模型／opt／sched／RNG／scores，驗support、checkpoint／published artifacts；缺件與錯hash STOP |
| 4 成功schema與支援 | exact marker schema、15份封存檔案、12折matrix/24 jobs身份；symlink marker／pointer與錯mode／epoch拒絕 |
| 5 來源相容 | 全238個交付來源／contract／decision pinned；同bytes續跑。**P4e跨版數值中立升級未認證**，更換source／環境STOP；原P4相容工具保留但不是P4e通行證 |
| 6 完成fit採用 | P4e新run無舊formal fits；每次skip仍驗completed binding／all objects；B190舊結果本輪未開prediction |
| 7 執行中不換碼 | 每次source修正等CPU程序退出後才改，再用新namespace完整排練；不commit、不改執行中kernel |
| 8 進度與餘裕 | notebook逐行flush；60秒PROGRESS.txt＋progress.json到Drive `p4e/formal/progress/`；epoch／step／loss／IC20（FORMAL才算）／窗／LR／temp／clock／checkpoint與unknown ETA；85°C STOP，無time/CU上限；CPU測與現場區分 |
| 9 主動驗完成 | 本機檢查artifact/hash/manifest；未有權存取或執行Drive，本輪無formal完成可宣稱；不加通知／喚醒／常駐監看 |

原notebook首格與bootstrap／runner／摘要格本機連續跑首次＋續跑；ZIP安全解壓、逐檔size/SHA與exact lock檢查實際執行，不安裝套件／不連網；Drive mount與CUDA用CPU替身，formal dispatch只驗證不啟動。最終結果與evidence路徑見下方補記，**不能稱Colab／Drive現場PASS**。

只pin torch／numpy／pandas／scipy四個GRU依賴，binary-only install，不裝或編譯mamba-ssm／causal-conv1d／LightGBM。local lock是本機版本，與P4d已觀測Colab Python3.13.16／torch2.14.1+cu130等不同；新runtime wheel取得／ABI與GPU行為仍UNVERIFIED，無網路驗證。缺binary或身份不符STOP，Human不改參數。

已攔阻並修正：成功標記漏驗published/checkpoints、marker/pointer symlink、notebook子程序cwd可能先取worktree來源、進度舊IC5／窗與LR缺欄。首次bootstrap失敗候選完整三檔與hash原bytes保留 `delivery-bootstrap-STOP-20261130/`；不是最終交付。系統Python缺pytest的封存harness STOP log保留，改用核准venv後通過，非產品測試失敗；沒有放寬gate。

## Runtime、驗證與knowledge影響

- worker HEAD/base `9396f64b79f992b84e19b879d3c26d1a75eb7328`，detached，起始clean；source是本worktree working bytes，ZIP pin逐檔；不是main已merge版本。
- runtime `3.12.3`／torch `2.10.0+cu128`／NumPy `2.5.4`／pandas `3.1.1`／SciPy `1.18.1`；CPU、CUDA_VISIBLE_DEVICES空，既有 `/home/frank/.venvs/marketmamba-gpu/bin/python`。
- `MARKETMAMBA_DATA_ROOT`未設定；worker Data realpath `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx28w16l-157cd9/builder_p4e_impl2/Data`，非symlink，不把它當矩陣來源。主Data realpath `/home/frank/projects/MarketMamba/Data`，未寫入；實際研究輸入由parent絕對path／hash決定。不推定Windows／Colab等價。
- focused tests及29項相關regression／syntax／contract／ZIP／link／diff／knowledge結果在下方最終補記；原feature builder pandas deprecation warnings保留，未順手改來源。
- Knowledge-impact人工判定：Semantics YES（裁定前處理）；production Authority NO；subsystem boundary NO；active external runtime NO；correctness gate YES（按裁定正確化／封存核驗）；new canonical artifact NO（GENERATED候選）；deprecation NO；major blocker/next decision YES（舊base48 STOP解除，轉獨立審查／現場驗收）。因此更新Current_State／Authority_Map／Worktree_Register／Features／Training；不repin authority-map.json，不refresh observed_at。工具map雖PASS／DEFAULT，不能取代人工判定。

## 先前STOP歷史（保留，不作目前blocker）

原2015 fit的473,024 timesteps在base48六欄常數：31/32/34/43/44/47。舊全53常數gate造成STOP；`matrix-admission-20261130/STOP.json` SHA `d6a24f7b0c7284b10b4f32c06a698fb2f48059befbdfc238bcaa3d5ef0ae084d`及更早`matrix-20261130/STOP.json`未改。協調者裁定在研究分數產生前取代該gate解讀，不重標歷史artifacts。

## 固定交接

- Completed：裁定前處理／contract；12折complete matrix；兩層真資料擾動；真CPU kill/restart／scores／無IC support evaluate；三檔候選及本機notebook驗收（最終補記為準）。
- Changed：tools/p4e*.py、tasks/p4e-contract-20261130.json、tests/test_p4e*.py、本報告及上述knowledge；大檔只在主checkout指定私有根／delivery。
- Decisions：不改凍結spec／decision；不刪基礎常數欄；僅monthly5 gate；新namespace不覆寫STOP／舊bundle；builder完成非Human acceptance。
- Evidence：完整manifest／hash、future／raw-price JSON、REHEARSAL、gpu-estimate、tests logs／checks、notebook模擬及最終治理補記。
- Remaining：formal24 fits、新研究IC／報酬、完整raw48 source oracle、Colab/T4/Drive現場及全量推論、跨版來源相容認證、獨立審查／Human acceptance。
- Blockers：跨版升級與現場ready宣稱未通過；來源PIT／universe／execution原限制不解除。無GPU／網路，無法認證Colab binary install／熱／持久性。
- Next recommended action：獨立review此patch、contract／manifest及preflight；Human acceptance後自行上傳同批兩檔並過現場mandatory gate，不直接接production。
- Project memory updated：YES（Current_State、Worktree_Register、Features、Training）。
- Authority map updated：YES，Markdown候選邊界；authority-map.json未repin。
- Git status：detached HEAD，指定dirty/untracked patch保留、無staged；禁止commit故不可能clean，最後status另列；worktree無.artifacts。
- Commit：N/A，Human禁止。Push：N/A。Merge／deploy：N/A。
- Worktree：既有builder_p4e_impl2，未新增／移除。
- Runtime/environment：上述WSL CPU／venv；無GPU、網路、資料取得、blind、正式Data／V6/models改寫、production／scheduler、wakeup／recurring job或額外agent。


## 最終驗證補記（2026-11-30）

- 原交付 notebook 首格、bootstrap、runner及摘要格，首次＋續跑 **2次 PASS**；證據 `/home/frank/projects/MarketMamba/.artifacts/p4e/notebook-isolated-source-20261130/NOTEBOOK_SIMULATION.json`。實際從已驗zip解壓來源執行CPU train→SIGKILL/restart→scores→support evaluate/publish；Drive mount／CUDA與formal dispatch為替身，`formal_started=false`，不宣稱Colab現場通過。
- 最終交付來源 focused tests **35 passed**（4個既有pandas deprecation warnings，21.22s）；直接相關 regression **29 passed／71 deselected**（12.34s）。命令／返回碼／log SHA：`preflight-20261130/checks-delivery-source.json`；不跑無關完整研究套件。
- 10份本輪Python來源／測試 AST、4個notebook程式格 compile、JSON／contract/spec hash與queue漂移驗證PASS；完整來源／矩陣／交付hash核驗見 `final-artifact-verification.json`。Notebook自動綁ZIP identity，README恰2行，zip只有四個GRU依賴lock，無mixer安裝。
- Knowledge-impact工具PASS，人工已按前述YES項更新5份knowledge。`knowledge_health.py --ci` **exit0／WARNING**，Project Map／Agent Guides／Domains／Runtime Freshness／Generated Index PASS；Governance／Authority Drift只列既有`AUTHORITY_REPIN_CANDIDATE`，Legacy Docs為既有舊文漂移，無structural FAIL；本輪不自動repin或修改外部runtime。
- `git diff --check` PASS；worker起始clean，本輪依Human no-commit指示保留 **17個指定modified／untracked檔、0 staged**，不宣稱clean；無`.artifacts`目錄、無Data／V6/models變更，未commit／push／merge／deploy。
- 更新路徑：`tools/p4e.py`、`tools/p4e_train.py`、`tools/p4e_bundle.py`、`tools/p4e_evaluate.py`、新增`tools/p4e_preflight.py`；`tests/test_p4e.py`、`tests/test_p4e_train.py`、`tests/test_p4e_bundle.py`、`tests/test_p4e_evaluate.py`、新增`tests/test_p4e_preflight.py`；`tasks/p4e-contract-20261130.json`；本報告；`knowledge/00_Project_Map/Current_State.md`、`Authority_Map.md`、`Worktree_Register.md`、`knowledge/01_Domains/Features.md`、`Training.md`。

交付物與上述測試都屬工程候選；跨版相容認證／獨立審查／Colab現場／Human acceptance未完成。正式24 fits與新研究IC／績效從未在本輪執行。
