# P4e 工程交接：F-53 准入 STOP

**目前沒有可上傳的 zip／ipynb，Human 無需操作。** 預定交付位置是 `/home/frank/projects/MarketMamba/deliveries/P4e-Colab-20261130/`，本輪沒有建立該交付目錄。真實矩陣在第一折觸發凍結的「整欄無變異 STOP」，因此沒有完整矩陣、真實小子集訓練或可採用的 GPU 時數估計。不能用合成 CPU 測試速度代替 GPU 估時。

解除資料／契約衝突並完成驗收後，既定操作才是：將同批 `p4e-bundle.zip`、`p4e-colab.ipynb` 放到 `MyDrive/MarketMamba/p4e/P4e-Colab-20261130`，選 T4，由上而下執行；不貼 hash、不改路徑。這是產生器預設流程，**本輪未產出或現場驗證交付物**。

`ENGINEERING_ONLY / EXPOSED_DESCRIPTIVE_ONLY / E2 RESEARCH_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。實作存在與合成測試通過不是 Human acceptance。

## 已執行的真實資料准入

依指定順序讀 project map、CLAUDE、凍結規格／decision、兩份專案 leakage／Colab skill 與 Human 交付條件。沿用現有 `tools/`、`tests/`、`tasks/`、`reports/` 與 knowledge；P4d 是 h5／雙 head，不能當 h20 runner，故只新增獨立 `p4e*.py` 入口。新私有 namespace 用於 derived F-53／工程診斷，不修改原 bundle 或共用輸出。未建立新 worktree、額外 agent、排程或外部工作。

來源規格 SHA：`6673e9cd5c6ff145c517f1967f283a8542f545c120f48af9c3093e85207ccf66`，沒有修改。

| 核對項 | 實際結果 |
|---|---|
| parent bundle | `/home/frank/projects/MarketMamba/.artifacts/step3/bundle-72/bundle.json` |
| parent SHA | `97a9d3e8f43bfde984455f2439b0ba9bb22561beb3a65088dfbde27a7ea14613` |
| parent schema／檔案 | 72 jobs，250 份原 manifest 宣告檔案逐一 size／SHA 通過；未讀原 prediction 值 |
| shared X | 7,423,927 × 48；保留 frozen 值與原補零限制，不套 P4d macro 歸零 |
| 營收 | 原 frozen events 按每列當日 as-of 回放；與原 `monthly.npy` 含 NaN bytes 一致 |
| 十二折 inference | 全部 keys、W60、h20 值／NaN mask 與 frozen bundle 相等 |
| 應打分鍵 | 4,294,004；其中未成熟標籤 82,104，未裁掉 |
| 2015 inner fit | 389,834 個完整 W60 終點 |
| 2015 validation | 158,828 列、126 sessions；fit `t+21 < validation_first` |
| scaler 實際支援 | fit 終點的 W60 timestep 聯集 473,024 列，尚未抽樣 |
| 結果 | 六個 frozen 基礎欄無變異，STOP；沒有 `manifest.json`／complete matrix identity |

六欄為 index 31 `Holdings_Large_Pct`、32 `Holdings_Large_Change`、34 `Foreign_Holding_Pct`、43 `Futures_OI_Foreign`、44 `Options_PC_Ratio`、47 `FED_Rate`。不刪欄、不把尺度設 1、不加噪音、不改 gate。

正式診斷位於 `/home/frank/projects/MarketMamba/.artifacts/p4e/matrix-admission-20261130/STOP.json`，5,290 bytes，SHA `d6a24f7b0c7284b10b4f32c06a698fb2f48059befbdfc238bcaa3d5ef0ae084d`。首輪 `/home/frank/projects/MarketMamba/.artifacts/p4e/matrix-20261130/STOP.json` 保留；第二次准入補入最終 contract、12 折支援、working implementation hash 與環境，未覆寫首輪證據。兩者均是 GENERATED／停止診斷，不是研究矩陣或結果 authority。

## 實作範圍與重用

- [p4e.py](../tools/p4e.py)：Step3 event replay 的逐列 as-of adapter、W60 windows、訓練區逐欄 median／mean／population std、常數／全缺值 STOP、inner split、parent schema/hash、portable matrix manifest。保留原 Step3 sampled endpoint／rank target 清單，只交集 fit／W60；不在 batch 重排名。
- [machine contract](../tasks/p4e-contract-20261130.json)：d256×2、單 head rank-MSE、W60、17/29、12 折、24 fits；其餘 AdamW／warmup cosine／patience／batch recipe 沿 P4d。queue SHA `9c799463657b4d376a37dcea83e889568575245149569729bdb6330ce139a569`；contract payload hash `1e3f854ace444b84d522afc5d0237f274b8e0cc24539e271ac9e5563000b983c`（不是 JSON 檔案 bytes hash）。
- [p4e_train.py](../tools/p4e_train.py)：沿用 `GRUSequence`、`RMSNorm`、`sample_batch`、`warmup_cosine`、P4d `Checkpoints` 與 P4 heartbeat；只有一個 h20 head，以 validation IC20 選 BEST，同值保留較早 epoch。checkpoint 沿用 local serialize／fsync／hash、durable copy／reverify、atomic latest／previous／best pointer 與 RNG／optimizer／scheduler 接續。corrupt／missing pointer／orphan 與 identity mismatch 均 STOP，沒有自動升格 orphan best。結果先寫 immutable hash objects，最後原子 commit completed pointer。
- [p4e_evaluate.py](../tools/p4e_evaluate.py)：完整 24-fit completion gate；讀第三步原 B190 三 seed，原 72-fit completion seal SHA 固定為 `1e491c8fdc4fec13ad709efdf97f23e1323c444cda8de8a3f6e6f95dc873860e`。只查 seal／request metadata 與 hashes，**本輪未讀其真實分數**。兩模型 seed ranks 平均後再 rank；成熟截面重算；少 seed／少鍵／重複／不有限 STOP。H-E1／H-E2、兩期間、block20／1000／seed17、centered two-sided p、Holm m=2、0.005／CI lower>0 門檻固定。報年度／期間覆蓋及每日排名相關，不自動執行歷史評估。
- [p4e_bundle.py](../tools/p4e_bundle.py)：重用 P4 安全 ZIP 解壓與 manifest，獨立 allowlist；精確四個 GRU 相關套件 lock，不編譯 mixer；自動路徑、同 bytes resume、每60秒 TXT／JSON、85°C STOP；打包前 `df -h /mnt/d` 與 60GiB 保守下限。complete matrix＋CPU rehearsal 是交付前置條件；Colab formal 前再跑獨立程序 kill/restart gate。**尚未以真矩陣／Colab 驗證，不是 ready-to-launch 宣告**。

跨版本接續：目前只支援相同 source／contract／matrix／environment；原 P4 source compatibility 工具保留於 bundle source inventory，但尚未建立 P4e 數值中立升級認證與宣告。因此 source 改變時 STOP，不可宣稱已達 Human 跨版本交付驗收。

## 實際驗證與限制

使用既有 `/home/frank/.venvs/marketmamba-gpu/bin/python`，`PYTHONPATH=.:V6 CUDA_VISIBLE_DEVICES=''`；Python 3.12.3、torch 2.10.0+cu128、NumPy 2.5.4、pandas 3.1.1、SciPy 1.18.1。torch 套件帶 CUDA 並不代表使用 GPU。本輪只跑 CPU，無網路／資料取得、Colab、GPU 或新研究績效。

新增 `tests/test_p4e*.py` 覆蓋：逐 timestep revenue PIT、發布當日排除、未來擾動、跨股／缺日 window、fit-only transform、任意非零常數 STOP、126-session inner purge、queue／contract drift、單 head、BEST、實際 SIGKILL→新程序接續、latest weights／RNG／scheduler 位元一致、seed／matrix isolation、corrupt／missing pointer／orphan STOP、結果發布中斷恢復、85°C、heartbeat、ZIP safety／容量／STOP 不交付，以及完整合成 24-fit＋原 B190 格式 reader 與統計公式。

raw 價格擾動測試重用原 `replay_base`／feature builder 及 `leak_audit.perturb_future`，再走 F-53 windows；未來營收事件與價格擾動後，截止日及以前的序列 bytes 相等。這是**合成來源與序列工程證據**，不替代既有 F2／F3 的全 shared X byte oracle，也不證明 strict source PIT。依 [Features 現行補證](../knowledge/01_Domains/Features.md)，第三步 frozen X 已含七欄前 observed session 的 lagus，既有完整 7,423,927×48 重建 SHA 相等；不把規格內較舊的同曆日／未重播文字當成推翻該 machine evidence。本輪沒有另做 lag-US 修正或重跑其全史 oracle。

驗證數值及最終治理檢查補記於本報告末段。既有 feature builder 的 pandas deprecated `inplace` warnings 保留，不順手改舊來源。

未處理：完整 F-53 matrix、正式24 fits、真實 matrix CPU train→kill/restart→scores 排練、GPU 時數估算、可上傳三檔、Colab／Drive 持久性與完整推論現場驗證、P4e 跨版本相容認證、獨立審查與 Human acceptance。真實排練不是用合成測試替代後宣告完成。

來源／證據限制保留：已曝光歷史、survivor／universe bias、價格版本／還原價被標 raw、publication／收件時間／更正鏈未知、部分營收單位未知、市值 PIT、execution／tradability。美股原來源同曆日時鐘與 frozen X 已有 lagus 分開表達；既有 lagus byte oracle 不認證 receipt／PIT 或原腳本 provenance。歷史候選與 strict trading readiness 分開；本輪不碰前瞻家族、現行重訓或參考線接線。

## 固定交接

- Completed：凍結 machine contract、四個 P4e 入口與合成工程驗證；真實准入診斷。
- Changed：上述 source／contract／tests、本報告及相關 knowledge。
- Decisions：遵守六個常數欄 STOP；不放寬規格，不產生可選研究結果。
- Evidence：主 checkout 的兩份 STOP；正式數值與最終 tests／governance 見下方補記。
- Remaining：前節列出之矩陣、真資料排練、交付與現場驗收。
- Blockers：F-53 frozen 基礎欄與整欄無變異 gate 在 2015 fit 支援上衝突。
- Next recommended action：協調者／獨立審查先裁定此衝突；維持凍結契約即維持 STOP。任何欄位或 gate 改變須另案明示，不由 builder 靜默修正。
- Project memory updated：Current State、Training、Features 已更新本次 STOP 與實作邊界；不刷新外部 runtime observation。
- Authority map updated：僅 Markdown 導航；不 repin machine authority-map，不升格 production。
- Git status：起始 clean；完成為指定新增／修改檔，未 stage，依本次明令不 commit，因此不宣稱 clean。
- Commit：N/A（禁止）。Push：N/A（禁止）；無 merge／deploy。
- Worktree：指派的 `builder_p4e_impl`，detached HEAD／base `1f3cc33f5ec7c9bf46c17d540dbfd1981bf120df`；owner 本次 builder，task P4e 工程；created date UNKNOWN，retired N/A。移除前須由協調者收存全部 diff／未追蹤檔，不可直接刪。
- Runtime/environment：WSL CPU；`MARKETMAMBA_DATA_ROOT` 未設；worker 與主 checkout `Data` 各自 resolve 至其本身，未讀其資料內容。實際輸入為 `/home/frank/projects/p4-bundles/prepared/shared/` 與主 checkout 的 frozen `.artifacts/step3/`，不是假設兩個 checkout 等價。worker 內無 `.artifacts`。

## 最終驗證補記

- 新增測試：`python -m pytest -q tests/test_p4e*.py`，**29 passed、4個既有pandas warnings，21.46秒**；完整log在主checkout `.artifacts/p4e/tests-20261130.log`。之後僅調整notebook為新子程序執行精確lock與串流，相關 `tests/test_p4e_bundle.py` 再驗 **4 passed、1.89秒**。
- 相關regression：`tests/test_step3.py tests/test_run_step3_evaluation.py V6/research_lab/tests/test_p4d.py V6/research_lab/tests/test_p4_progress.py`，**112 passed、94.48秒**。未跑repo全套，由協調者處理。
- Knowledge-impact checker：14個指定變更，WARNING；`knowledge/GOVERNANCE.md`為REVIEW_REQUIRED、history README為NO_KNOWLEDGE_IMPACT。已依既有CANONICAL source／contract、GENERATED診斷與私有主checkout namespace規則人工檢視；沒有新增分類或production authority，故不修改GOVERNANCE本文。語義、blocker與候選入口已更新四份knowledge，不使用NO_KNOWLEDGE_CHANGE_REQUIRED略過。
- 首次 `git diff --check` 找到兩個domain note末尾多一空行，已移除；不改其語義。
- 最終AST syntax（8個新增Python檔）、contract／queue／spec、STOP binding／hash、Markdown references與`git diff --check`通過；worker `.artifacts`不存在、預定delivery目錄不存在，原B190 seal核對72 jobs且未讀prediction值。
- `knowledge_health.py --ci --json`：**exit 0／overall WARNING**。Project Map、Agent Guides、Domains、Runtime Freshness、Generated Index為PASS；Governance、Authority Drift、Legacy Docs為WARNING，沒有structural FAIL。完整JSON在主checkout `.artifacts/p4e/knowledge-health-20261130.json`，impact JSON同root的`knowledge-impact-20261130.json`。沒有更新／刷新runtime observation。
