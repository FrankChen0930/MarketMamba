# P4d stage1 結果接收核對 — 2026-11-30

**STOP：目前無法判定 GRU 加容量或增加種子是否優於基線，也不能據此推薦前瞻或參考線。** 結果包與正式 140 fits 的完整性核對通過，但找不到已登記且符合 P4d 規格的價格 snapshot；唯一相關 P4b 快照缺少評估器要求的 `source_provenance`，CPU 預檢實際拒絕。依任務「找不到就 STOP」停止，沒有略過組合評估產生局部 IC 結論。

證據等級：已曝光歷史／E2 RESEARCH_ONLY；非確認、非交易就緒。UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED。builder 完成接收核對不等於 Human acceptance。

## 實際核對

沿用既有 reports、project map 與指定 `.artifacts/p4d/results-20261130/`，不新增替代流程或 worktree。所有持久輸出均在主 checkout。主 checkout 與指派工作樹起始皆 clean，HEAD `6ae0d78905c0c2e839b91dfd8f582fa9f9a0d388`；主分支 research/v7-p3-mamba-portfolio，worker detached。CPU Python 3.12.3；CUDA_VISIBLE_DEVICES 空字串、MARKETMAMBA_DATA_ROOT unset；兩 checkout 的 Data realpath 各自為其 Data，未讀正式 Data、blind、GPU、網路或 scheduler。

| 核對 | 實際結果 |
|---|---|
| `/mnt/d` 開始可用空間 | 114 GB，通過 ≥60 GB |
| ZIP | 2,240,619,713 bytes；SHA-256 `b6e62ea879d9293023a500d637b3b9bda382fb30eeb109f3b48a930f1683b7b7` |
| 安全解壓 | 3,080 檔；2,581,430,496 bytes；拒絕絕對路徑、..、反斜線、drive prefix、symlink、special file、重名與覆寫 |
| 全檔 round-trip | 3080/3080，ZIP 內容與 extracted 逐檔 size/SHA 相同；讀取同時驗 CRC |
| bundle 身分 | provenance manifest 與 `/home/frank/projects/p4-bundles/delivery-p4d-stage1/p4d-bundle.zip` manifest 逐 bytes 相同 |
| manifest | 55,220 bytes；SHA `e4fd8fcfc600dabd4b8ff2b5e9d96106c63775b59eae28c63e5c337caf0f1f83` |
| bundle 檔案 | 236/236 逐檔 size/SHA 符合 manifest；235/235 source 與目前主 checkout 相同，含 P4d 程式、規格及契約 |
| queue | 140/140；SHA `32506a22ecc1154096ca5c616ef0f33dc565d1f14a45a412cea5c8f620d8892f` |
| contract canonical hash | `caf9c46ebc6b88612c385921120eb9f74a091ba486edf28fc4743a6960494cb1`；verify_contract 通過 |
| run | `run-01ed968d8f15b902ccf5df953564169cbc22c1d5d8dea728fe2db96a377f2356`，目錄名與 binding hash 相符 |
| prepared 對照 | split manifests 與 matrix identity 均等於 repo 登記盤點；未重新讀取或雜湊大型 matrix |
| 正式 complete／lineage | 140/140；completed 的鍵集合及 complete hash、job/run binding、輸出 hash、scores 鍵與支援列數、模型 binding、latest/previous/best pointer、selected weights/history/epoch 通過 validate_complete |
| 排練 | ZIP 另含 6 份 complete；未算入正式 140 fits，未升格研究結果 |
| 價格預檢 | 真實子程序 returncode=1，`ValueError: STOP: source provenance missing` |

provenance/bundle-manifest 是來源 bundle inventory，並非所有結果檔的總 manifest；結果的正式輸出依 completed→complete→outputs 鏈驗證，其餘檔以 ZIP round-trip inventory 保存。來源完全吻合現有交付包與 repo，不等於補發 Human acceptance、外部來源證明或 production authority。

## 規格逐項狀態

| 項目 | 本輪狀態／凍結規則 |
|---|---|
| 主要 H-D1 GRU−C0+／H-D2 Mamba2−C0+ | NOT_EVALUATED；主要 2021–2023 pool，不能改用較佳年份 |
| Holm 家族 | m=2 維持；Mamba2 未核准／未執行，stage1 不具完整家族，不縮成 m=1 |
| 95% bootstrap CI／門檻 | NOT_EVALUATED；20-session circular block、1000 次、seed20261125、雙邊 centered p；CI 下界>0 且 Holm p<.05 仍只屬已曝光歷史 |
| 增量／核心等額 tuning | NOT_EVALUATED；核心 N12、D、Mamba2 均 deferred，不把 A/B 當成完整調參比較 |
| GRU A 六格 | fits 完整，曲線未計算；32/64/128/256×2層、64×1/4層；不挑勝者、不外插 |
| GRU B K1/2/4/8 與八單 seed | fits 完整，曲線未計算；依 17,29,43,59,71,89,101,113 固定前綴 |
| C0+ 新兩 seed 對照 | fits 完整，配對未計算；不使用 P1/P4a scores 取代 |
| 各折、2024–2026、全六折池／資源曲線 | NOT_EVALUATED；不將描述池改列主要結果 |
| 組合收益／成本／可交易支援 | STOP_PRICE_PROVENANCE；raw/top50/20 sessions/buffer100 等原門檻維持 |
| 獨立 IC 重算、平均 IC 與配對差誤差≤1e-9 | NOT_RUN；未執行評估器，沒有輸出可比較，不虛列0或PASS |

價格候選：`/home/frank/projects/MarketMamba/.artifacts/p4b/snapshot-manifest-20261125.json`；primary_config 與 volume evidence 存在，缺 `source_provenance`。已檢查 P4/P4b/P4d 的相關 snapshot/manifest 登記與規格、工程／操作說明，未找到合格 P4d 替代。沒有從每日 cache 補價格、沒有修改舊 manifest，沒有執行完整 `p4d_evaluate.py --run ... --output ...`，指定 evaluation namespace 尚未建立。評估器支援 CPU scores 評估；本次 STOP 並非需要 GPU。

## 保留與清理候選

精確 inventory：`/home/frank/projects/MarketMamba/.artifacts/p4d/results-20261130/extracted-inventory.json`（每檔路徑／size／SHA／分類），摘要見 stop.json。所有檔案本輪均保留，ZIP 不刪。

可回收的**候選副本**：extracted 中 832 份 `.pt`，共 1,816,829,810 bytes（1.692 GiB），均有 ZIP 的逐檔相同副本。包含 model.pt 與 epoch checkpoint，不能只依副檔名直接刪；移除將破壞目前 complete/pointer 的實體參照。只可在後續評估／獨立複核完成、無 active reader、可從保留 ZIP 安全還原且復驗後，再處理可重建副本。本輪沒有宣告必要 checkpoint 可永久刪除。

必須保留：原 ZIP、provenance、run_identity、completed、每 fit complete／metrics／scores／模型與必要 checkpoint、selected-epochs／split／ledger／logs／progress 與其原始 ZIP 副本；audit、inventory、stop、預檢及治理 logs、此報告、凍結規格與 source/history。私有 scores 與逐日 IC 不公開逐列；本輪未產生逐日 IC。

## 終局驗證與知識影響

正常治理測試 23/23 通過（0.093秒）；check_knowledge_impact exit0／WARNING，要求人工檢查 GOVERNANCE.md。本輪已閱讀其 artifact／worktree／知識規則，未改治理政策，故不修改 GOVERNANCE.md；Current State 與 Authority Map 已同步記錄新阻塞。knowledge_health --ci exit0／WARNING：Project Map、Agent Guides、Domains、Runtime Freshness、Generated Index PASS；Governance、Authority Drift、Legacy Docs WARNING，無 structural FAIL。git diff --check exit0。

Knowledge-impact gate：研究／交易語義、authority、subsystem boundary、active runtime、correctness gate 均未改；新增接收 audit／inventory（GENERATED，非 canonical supersession），沒有 deprecate 能力；**major blocker／next action 改變**，因此更新兩份 project map。沒有更新外部 scheduler／deployment observation。最終保護檔 hash、腳本 AST、引用與 Git 狀態核對見 validation.json；各命令實際 returncode 由 Python subprocess 記錄，避免 shell 的 head pipeline 掩蓋子程序非零狀態。

## 交接

- Completed：安全解壓、來源及正式 140-fit 完整性核對；價格 fail-closed 預檢。
- Changed：本報告、Current_State.md、Authority_Map.md；主 checkout 私有 audit/inventory/stop 與 logs；不改程式／凍結契約。
- Decisions：STOP_PRICE_PROVENANCE；不產生部分結果、不縮 Holm、不補造 provenance。
- Evidence：主 checkout `.artifacts/p4d/results-20261130/` 的 audit.json、extracted-inventory.json、stop.json、price-preflight.log；實際治理驗證另記 validation.json。
- Remaining：完整評估、公開完整數值表、獨立 IC 重算均未執行。
- Blockers：合格且已凍結的價格 source provenance／snapshot identity 缺失。
- Next recommended action：協調者確認已存在的合格價格快照或另案補足來源證據及凍結身分，再續原命令；本報告不授新資料取得。
- Project memory updated：Current_State.md，記接收 PASS／評估 STOP。
- Authority map updated：Authority_Map.md，僅導航及限制，不改 machine authority-map.json。
- Git status：主 checkout 預期3份文件 unstaged（報告為 untracked），worker clean；以 validation.json 終局核對為準。
- Commit：未執行（禁止）。
- Push：未執行（禁止）；merge/deploy/scheduler/GPU/網路/額外agents皆未執行。
- Worktree：沿用 builder_p4d_eval；所有持久輸出在主 checkout 絕對路徑，未建新 worktree。
- Runtime/environment：WSL／Python 3.12.3／CPU；正式 Data 與 V6/models 未修改；沒有 runtime observed_at 更新。
